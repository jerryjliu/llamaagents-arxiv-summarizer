import hashlib
import logging
import os
import tempfile
from typing import Annotated, Literal

import httpx
from llama_cloud.client import AsyncLlamaCloud
from llama_cloud_services.beta.agent_data import AsyncAgentDataClient, ExtractedData
from pydantic import BaseModel
from workflows import Context, Workflow, step
from workflows.events import Event, StartEvent, StopEvent
from workflows.resource import Resource

from .clients import get_data_client, get_llama_cloud_client, get_llama_parse, get_llm
from .config import PaperSummarySchema

logger = logging.getLogger(__name__)

SUMMARIZATION_PROMPT = """You are an expert research paper analyst. Analyze the following academic paper and extract a structured summary.

Focus on:
- Identifying the main title and authors
- Extracting or summarizing the abstract
- Identifying the key contributions and novel findings
- Understanding the methodology used
- Extracting the main results and conclusions
- Noting any limitations or future work mentioned
- Identifying important keywords and concepts
- Extracting all figures with their numbers and captions (e.g., "Figure 1: Architecture diagram...")

Paper content:
{paper_text}

Provide a comprehensive but concise summary, including a complete list of all figures mentioned in the paper."""


class FileEvent(StartEvent):
    """Input event containing the file ID to process."""

    file_id: str


class DownloadFileEvent(Event):
    """Signals that file download should begin."""

    pass


class FileDownloadedEvent(Event):
    """Signals that file has been downloaded."""

    pass


class ParsedEvent(Event):
    """Contains the parsed paper text."""

    text: str


class SummarizedEvent(Event):
    """Contains the summarized paper data."""

    data: ExtractedData[PaperSummarySchema]


class Status(Event):
    """Status update for the UI."""

    level: Literal["info", "warning", "error"]
    message: str


class ProcessingState(BaseModel):
    """Workflow state for tracking file processing."""

    file_id: str | None = None
    file_path: str | None = None
    filename: str | None = None
    file_hash: str | None = None


class ProcessFileWorkflow(Workflow):
    """
    Parses an arXiv paper PDF and generates a structured summary.
    """

    @step()
    async def start(self, event: FileEvent, ctx: Context[ProcessingState]) -> DownloadFileEvent:
        """Initialize processing with the file ID."""
        logger.info(f"Starting paper processing for file {event.file_id}")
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
        """Download the file from LlamaCloud storage."""
        state = await ctx.store.get_state()
        if state.file_id is None:
            raise ValueError("File ID is not set")

        file_metadata = await llama_cloud_client.files.get_file(id=state.file_id)
        file_url = await llama_cloud_client.files.read_file_content(state.file_id)

        temp_dir = tempfile.gettempdir()
        filename = file_metadata.name
        file_path = os.path.join(temp_dir, filename)

        ctx.write_event_to_stream(Status(level="info", message=f"Downloading {filename}"))
        logger.info(f"Downloading file to {file_path}")

        async with httpx.AsyncClient() as client:
            async with client.stream("GET", file_url.url) as response:
                with open(file_path, "wb") as f:
                    async for chunk in response.aiter_bytes():
                        f.write(chunk)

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
    ) -> ParsedEvent:
        """Parse the PDF to extract text content."""
        state = await ctx.store.get_state()
        if state.file_path is None:
            raise ValueError("File path is not set")

        ctx.write_event_to_stream(Status(level="info", message="Parsing paper content"))
        logger.info(f"Parsing file {state.filename}")

        parser = get_llama_parse()
        result = await parser.aparse(state.file_path)
        documents = result.get_markdown_documents(split_by_page=False)

        # Combine all document text
        paper_text = "\n\n".join(doc.text for doc in documents)
        logger.info(f"Parsed {len(documents)} document(s), total length: {len(paper_text)}")

        return ParsedEvent(text=paper_text)

    @step()
    async def summarize_paper(
        self,
        event: ParsedEvent,
        ctx: Context[ProcessingState],
    ) -> SummarizedEvent:
        """Generate a structured summary using the LLM."""
        state = await ctx.store.get_state()

        ctx.write_event_to_stream(Status(level="info", message="Generating summary"))
        logger.info("Generating paper summary")

        llm = get_llm()
        structured_llm = llm.as_structured_llm(PaperSummarySchema)
        prompt = SUMMARIZATION_PROMPT.format(paper_text=event.text)
        response = await structured_llm.acomplete(prompt)

        summary: PaperSummarySchema = response.raw

        # Create ExtractedData wrapper
        data = ExtractedData.create(
            data=summary,
            file_id=state.file_id,
            file_name=state.filename,
            file_hash=state.file_hash,
        )

        return SummarizedEvent(data=data)

    @step()
    async def save_summary(
        self,
        event: SummarizedEvent,
        ctx: Context[ProcessingState],
        data_client: Annotated[AsyncAgentDataClient, Resource(get_data_client)],
    ) -> StopEvent:
        """Save the summary to Agent Data storage."""
        # Remove past data for the same file
        if event.data.file_hash:
            await data_client.delete(filter={"file_hash": {"eq": event.data.file_hash}})
            logger.info(f"Removed previous data for file hash {event.data.file_hash}")

        # Save the new summary
        item = await data_client.create_item(event.data)

        ctx.write_event_to_stream(
            Status(level="info", message=f"Summary saved for {event.data.file_name}")
        )
        logger.info(f"Saved summary with ID {item.id}")

        return StopEvent(result=item.id)


workflow = ProcessFileWorkflow(timeout=None)
