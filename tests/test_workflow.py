import uuid
from unittest.mock import AsyncMock, patch

import pytest
from llama_index.core.schema import Document
from workflows.events import StartEvent

from extraction_review.config import EXTRACTED_DATA_COLLECTION, PaperSummary
from extraction_review.metadata_workflow import MetadataResponse
from extraction_review.metadata_workflow import workflow as metadata_workflow
from extraction_review.process_file import FileEvent
from extraction_review.process_file import workflow as process_file_workflow


@pytest.fixture
def mock_paper_summary():
    """Create a mock paper summary."""
    return PaperSummary(
        title="Test Paper Title",
        authors=["Author One", "Author Two"],
        abstract="This is a test abstract for the paper.",
        main_contribution="The main contribution is testing the workflow.",
        methodology="We used unit testing methodology.",
        key_findings=["Finding 1", "Finding 2", "Finding 3"],
        limitations=["Limitation 1"],
        keywords=["testing", "workflow", "llama"],
    )


@pytest.fixture
def mock_documents():
    """Create mock parsed documents."""
    return [Document(text="# Test Paper\n\nThis is test content about machine learning.")]


@pytest.mark.asyncio
async def test_metadata_workflow() -> None:
    """Test the metadata workflow returns the correct schema."""
    result = await metadata_workflow.run(start_event=StartEvent())

    assert isinstance(result, MetadataResponse)
    assert result.extracted_data_collection == EXTRACTED_DATA_COLLECTION
    assert result.json_schema == PaperSummary.model_json_schema()


@pytest.mark.asyncio
@pytest.mark.skip(reason="Resource injection requires integration test environment")
async def test_process_file_workflow(mock_paper_summary, mock_documents) -> None:
    """Test the paper summarization workflow end-to-end."""
    file_id = str(uuid.uuid4())

    async def mock_download(url: str, file_path: str) -> None:
        """Mock download that writes test content to file."""
        with open(file_path, "wb") as f:
            f.write(b"test pdf content")

    with (
        patch(
            "extraction_review.process_file.download_file_content",
            side_effect=mock_download,
        ),
        patch(
            "extraction_review.process_file.parse_document",
            new_callable=AsyncMock,
            return_value=mock_documents,
        ),
        patch(
            "extraction_review.process_file.generate_summary",
            new_callable=AsyncMock,
            return_value=mock_paper_summary,
        ),
    ):
        result = await process_file_workflow.run(start_event=FileEvent(file_id=file_id))

    assert result is not None
    assert isinstance(result, str)
    assert len(result) == 7  # Agent data IDs are 7-character alphanumeric strings
