import pytest
import warnings
from unittest.mock import AsyncMock, MagicMock

from extraction_review.clients import fake
from extraction_review.config import PaperSummarySchema, EXTRACTED_DATA_COLLECTION
from extraction_review.process_file import workflow as process_file_workflow
from extraction_review.process_file import FileEvent
from workflows.events import StartEvent
from extraction_review.metadata_workflow import workflow as metadata_workflow
from extraction_review.metadata_workflow import MetadataResponse
import extraction_review.process_file as process_file_module


def create_mock_llm(summary: PaperSummarySchema) -> MagicMock:
    """Create a mock OpenAI LLM that returns the given summary."""
    mock_response = MagicMock()
    mock_response.raw = summary

    mock_structured_llm = MagicMock()
    mock_structured_llm.acomplete = AsyncMock(return_value=mock_response)

    mock_llm = MagicMock()
    mock_llm.as_structured_llm = MagicMock(return_value=mock_structured_llm)
    return mock_llm


def create_mock_parser() -> MagicMock:
    """Create a mock LlamaParse parser."""
    mock_doc = MagicMock()
    mock_doc.text = "This is a test paper about machine learning."

    mock_result = MagicMock()
    mock_result.get_markdown_documents = MagicMock(return_value=[mock_doc])

    mock_parser = MagicMock()
    mock_parser.aparse = AsyncMock(return_value=mock_result)
    return mock_parser


@pytest.mark.asyncio
async def test_process_file_workflow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "fake-api-key")
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")

    if fake is not None:
        file_id = fake.files.preload(path="tests/files/test.pdf")
    else:
        warnings.warn(
            "Skipping test because it cannot be mocked. "
            "Set `FAKE_LLAMA_CLOUD=true` in your environment to enable this test..."
        )
        return

    mock_summary = PaperSummarySchema(
        title="Test Paper Title",
        authors=["Author One", "Author Two"],
        abstract="This is a test abstract.",
        main_contributions=["Contribution 1", "Contribution 2"],
        methodology="Test methodology description.",
        key_results=["Result 1", "Result 2"],
        limitations=["Limitation 1"],
        keywords=["keyword1", "keyword2"],
        figures=[],
    )

    mock_llm = create_mock_llm(mock_summary)
    mock_parser = create_mock_parser()

    # Patch where the functions are imported, not where they're defined
    monkeypatch.setattr(process_file_module, "get_llm", lambda: mock_llm)
    monkeypatch.setattr(process_file_module, "get_llama_parse", lambda: mock_parser)

    result = await process_file_workflow.run(start_event=FileEvent(file_id=file_id))

    assert result is not None
    assert isinstance(result, str)
    assert len(result) == 7


@pytest.mark.asyncio
async def test_metadata_workflow() -> None:
    result = await metadata_workflow.run(start_event=StartEvent())

    assert isinstance(result, MetadataResponse)
    assert result.extracted_data_collection == EXTRACTED_DATA_COLLECTION
    # Schema should contain the expected fields
    assert "title" in result.json_schema["properties"]
    assert "figures" in result.json_schema["properties"]
