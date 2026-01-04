import hashlib
import logging
import os
import tempfile
from typing import Annotated, Literal

import httpx
from llama_cloud.client import AsyncLlamaCloud
from llama_cloud_services import LlamaParse
from llama_cloud_services.beta.agent_data import (
    AsyncAgentDataClient,
    ExtractedData,
)
from llama_index.core.schema import Document
from llama_index.llms.openai import OpenAI
from pydantic import BaseModel
from workflows import Context, Workflow, step
from workflows.events import Event, StartEvent, StopEvent
from workflows.resource import Resource

from .clients import get_data_client, get_llama_cloud_client, get_llama_parse, get_llm
from .config import PaperSummary

logger = logging.getLogger(__name__)

SUMMARIZATION_PROMPT = """You are an expert academic paper analyst. Given the following paper content,
extract a structured summary including the title, authors, abstract, main contribution,
methodology, key findings, limitations, and relevant keywords.

Be concise but comprehensive. Focus on the most important information.

Paper content:
{paper_content}
"""


class FileEvent(StartEvent):
    file_id: str


class DownloadFileEvent(Event):
    pass


class FileDownloadedEvent(Event):
    pass


class ParsedEvent(Event):
    markdown_content: str


class SummarizedEvent(Event):
    summary: PaperSummary


class Status(Event):
    level: Literal["info", "warning", "error"]
    message: str


class ProcessingState(BaseModel):
    file_id: str | None = None
    file_path: str | None = None
    filename: str | None = None
    file_hash: str | None = None


async def download_file_content(url: str, file_path: str) -> None:
    """Download file content from URL to local path."""
    async with httpx.AsyncClient() as client:
        async with client.stream("GET", url) as response:
            with open(file_path, "wb") as f:
                async for chunk in response.aiter_bytes():
                    f.write(chunk)


async def parse_document(parser: LlamaParse, file_path: str) -> list[Document]:
    """Parse a document using LlamaParse and return markdown documents."""
    result = await parser.aparse(file_path)
    return await result.aget_markdown_documents()


async def generate_summary(llm: OpenAI, content: str) -> PaperSummary:
    """Generate a structured summary using the LLM."""
    structured_llm = llm.as_structured_llm(PaperSummary)
    prompt = SUMMARIZATION_PROMPT.format(paper_content=content)
    response = await structured_llm.acomplete(prompt)
    return response.raw


class ProcessFileWorkflow(Workflow):
    """
    Parses an academic paper and generates a structured summary.
    """

    @step()
    async def start(self, event: FileEvent, ctx: Context[ProcessingState]) -> DownloadFileEvent:
        logger.info(f"Processing paper: {event.file_id}")
        async with ctx.store.edit_state() as state:
            state.file_id = event.file_id
        return DownloadFileEvent()

    @step()
    async def download_file(
        self,
        event: DownloadFileEvent,
        ctx: Context[ProcessingState],
        llama_cloud_client: Annotated[AsyncLlamaCloud, Resource(get_llama_cloud_client)],
    ) -> FileDownloadedEvent:
        """Download the file from cloud storage."""
        state = await ctx.store.get_state()
        if state.file_id is None:
            raise ValueError("File ID is not set")

        file_metadata = await llama_cloud_client.files.get_file(id=state.file_id)
        file_url = await llama_cloud_client.files.read_file_content(state.file_id)

        temp_dir = tempfile.gettempdir()
        filename = file_metadata.name
        file_path = os.path.join(temp_dir, filename)

        logger.info(f"Downloading {filename}")
        ctx.write_event_to_stream(Status(level="info", message=f"Downloading {filename}"))

        await download_file_content(file_url.url, file_path)

        # Compute file hash for deduplication
        with open(file_path, "rb") as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()

        async with ctx.store.edit_state() as state:
            state.file_path = file_path
            state.filename = filename
            state.file_hash = file_hash

        return FileDownloadedEvent()

    @step()
    async def parse_paper(
        self,
        event: FileDownloadedEvent,
        ctx: Context[ProcessingState],
        parser: Annotated[LlamaParse, Resource(get_llama_parse)],
    ) -> ParsedEvent:
        """Parse the paper PDF into markdown."""
        state = await ctx.store.get_state()
        if state.file_path is None:
            raise ValueError("File path is not set")

        logger.info(f"Parsing paper: {state.filename}")
        ctx.write_event_to_stream(Status(level="info", message=f"Parsing paper: {state.filename}"))

        documents = await parse_document(parser, state.file_path)
        markdown_content = "\n\n".join(doc.text for doc in documents)

        return ParsedEvent(markdown_content=markdown_content)

    @step()
    async def summarize_paper(
        self,
        event: ParsedEvent,
        ctx: Context[ProcessingState],
        llm: Annotated[OpenAI, Resource(get_llm)],
    ) -> SummarizedEvent:
        """Generate a structured summary of the paper."""
        state = await ctx.store.get_state()

        logger.info(f"Summarizing paper: {state.filename}")
        ctx.write_event_to_stream(Status(level="info", message=f"Summarizing paper: {state.filename}"))

        summary = await generate_summary(llm, event.markdown_content)

        return SummarizedEvent(summary=summary)

    @step()
    async def save_summary(
        self,
        event: SummarizedEvent,
        ctx: Context[ProcessingState],
        data_client: Annotated[AsyncAgentDataClient, Resource(get_data_client)],
    ) -> StopEvent:
        """Save the summary to agent data storage."""
        state = await ctx.store.get_state()

        logger.info(f"Saving summary for: {state.filename}")
        ctx.write_event_to_stream(Status(level="info", message=f"Saving summary for: {state.filename}"))

        # Remove existing data for this file if reprocessing
        if state.file_hash:
            await data_client.delete(filter={"file_hash": {"eq": state.file_hash}})

        # Create the extracted data record
        data = ExtractedData.create(
            data=event.summary,
            file_id=state.file_id,
            file_name=state.filename,
        )

        item = await data_client.create_item(data)

        return StopEvent(result=item.id)


workflow = ProcessFileWorkflow(timeout=None)
