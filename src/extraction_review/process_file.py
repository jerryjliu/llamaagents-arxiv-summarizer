import asyncio
import hashlib
import logging
import os
import tempfile
from pathlib import Path
from typing import Annotated, Literal

import httpx
from llama_cloud import AsyncLlamaCloud
from llama_cloud.types.beta.extracted_data import ExtractedData
from llama_index.llms.openai import OpenAI
from pydantic import BaseModel
from workflows import Context, Workflow, step
from workflows.events import Event, StartEvent, StopEvent
from workflows.resource import Resource, ResourceConfig

from .clients import agent_name, get_llama_cloud_client, get_llm, project_id
from .config import (
    EXTRACTED_DATA_COLLECTION,
    ExtractConfig,
    ParseConfig,
    get_extraction_schema,
)

logger = logging.getLogger(__name__)


class FileEvent(StartEvent):
    file_id: str


class Status(Event):
    level: Literal["info", "warning", "error"]
    message: str


class ParseJobStartedEvent(Event):
    pass


class SummarizedEvent(Event):
    data: ExtractedData


class ProcessingState(BaseModel):
    file_id: str | None = None
    file_path: str | None = None
    filename: str | None = None
    file_hash: str | None = None
    parse_job_id: str | None = None


class ProcessFileWorkflow(Workflow):
    """Parse an arXiv paper and generate a structured summary."""

    @step()
    async def start_parsing(
        self,
        event: FileEvent,
        ctx: Context[ProcessingState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
        parse_config: Annotated[
            ParseConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="parse",
                label="Parsing Settings",
                description="Configuration for document parsing quality",
            ),
        ],
    ) -> ParseJobStartedEvent:
        """Download document and start parsing job."""
        file_id = event.file_id
        logger.info(f"Running file {file_id}")

        # Download file from cloud storage
        file_list = await llama_cloud_client.files.list(file_ids=[file_id])
        file_metadata = file_list.items[0]
        presigned_url = await llama_cloud_client.files.get(file_id=file_id)

        temp_dir = tempfile.gettempdir()
        filename = file_metadata.name
        file_path = os.path.join(temp_dir, filename)
        client = httpx.AsyncClient()
        logger.info(f"Downloading file {presigned_url.url} to {file_path}")

        async with client.stream("GET", presigned_url.url) as response:
            with open(file_path, "wb") as f:
                async for chunk in response.aiter_bytes():
                    f.write(chunk)
        logger.info(f"Downloaded file {presigned_url.url} to {file_path}")

        # Start parse job
        file_content = Path(file_path).read_bytes()
        logger.info(f"Parsing paper: {filename}")
        ctx.write_event_to_stream(
            Status(level="info", message=f"Parsing paper: {filename}")
        )

        parse_job = await llama_cloud_client.parsing.create(
            file_id=file_id,
            tier=parse_config.settings.tier,
            version=parse_config.settings.version,
            project_id=project_id,
        )

        # Save state (mutation at end of step)
        async with ctx.store.edit_state() as state:
            state.file_id = file_id
            state.file_path = file_path
            state.filename = filename
            state.file_hash = hashlib.sha256(file_content).hexdigest()
            state.parse_job_id = parse_job.id

        return ParseJobStartedEvent()

    @step()
    async def complete_summarization(
        self,
        event: ParseJobStartedEvent,
        ctx: Context[ProcessingState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
        llm: Annotated[OpenAI, Resource(get_llm)],
        extract_config: Annotated[
            ExtractConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="extract",
                label="Summary Schema",
                description="Schema defining the structure of paper summaries",
            ),
        ],
    ) -> StopEvent:
        """Wait for parsing to complete, then generate summary using LLM."""
        state = await ctx.store.get_state()
        if state.parse_job_id is None:
            raise ValueError("Parse job ID cannot be null when waiting for completion")

        # Wait for parse job to complete
        await llama_cloud_client.parsing.wait_for_completion(state.parse_job_id)

        # Get parsed content
        parse_result = await llama_cloud_client.parsing.get(
            state.parse_job_id,
            expand=["markdown"],
        )

        # Combine all pages into a single text
        paper_text = ""
        if parse_result.markdown is not None:
            for page in parse_result.markdown.pages:
                if hasattr(page, "markdown") and page.markdown:
                    paper_text += page.markdown + "\n\n"

        logger.info(f"Parsed {len(paper_text)} characters from {state.filename}")
        ctx.write_event_to_stream(
            Status(level="info", message=f"Generating summary for {state.filename}")
        )

        # Generate structured summary using LLM
        schema_class = get_extraction_schema(extract_config.json_schema)
        structured_llm = llm.as_structured_llm(schema_class)

        prompt = f"""Analyze the following research paper and extract the requested information.
Be thorough but concise. Focus on the most important aspects of the research.

PAPER CONTENT:
{paper_text}
"""

        response = await structured_llm.acomplete(prompt)
        summary_data = response.raw

        # Create ExtractedData for storage
        extracted_data = ExtractedData.create(
            data=summary_data,
            file_id=state.file_id,
            file_name=state.filename,
            file_hash=state.file_hash,
        )

        # Stream the result to client
        ctx.write_event_to_stream(SummarizedEvent(data=extracted_data))

        # Remove past data when reprocessing the same file
        if extracted_data.file_hash is not None:
            await llama_cloud_client.beta.agent_data.delete_by_query(
                deployment_name=agent_name or "_public",
                collection=EXTRACTED_DATA_COLLECTION,
                filter={
                    "file_hash": {
                        "eq": extracted_data.file_hash,
                    },
                },
            )
        logger.info(
            f"Removing past data for file {extracted_data.file_name} with hash {extracted_data.file_hash}"
        )

        # Save the new data
        data_dict = extracted_data.model_dump()
        item = await llama_cloud_client.beta.agent_data.agent_data(
            data=data_dict,
            deployment_name=agent_name or "_public",
            collection=EXTRACTED_DATA_COLLECTION,
        )
        logger.info(f"Recorded summary for paper: {extracted_data.file_name or ''}")
        ctx.write_event_to_stream(
            Status(
                level="info",
                message=f"Summary complete for: {extracted_data.file_name or ''}",
            )
        )
        return StopEvent(result=item.id)


workflow = ProcessFileWorkflow(timeout=None)

if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.INFO)

    async def main():
        file = await get_llama_cloud_client().files.create(
            file=Path("test.pdf").open("rb"),
            purpose="parse",
        )
        await workflow.run(start_event=FileEvent(file_id=file.id))

    asyncio.run(main())
