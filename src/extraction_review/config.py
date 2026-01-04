"""
Configuration for the arXiv paper summarization application.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


# The name of the collection to use for storing paper summaries
EXTRACTED_DATA_COLLECTION: str = "paper-summaries"


class PaperSummary(BaseModel):
    """Structured summary of an academic paper."""

    title: str | None = Field(
        default=None,
        description="The title of the paper",
    )
    authors: list[str] | None = Field(
        default=None,
        description="List of author names",
    )
    abstract: str | None = Field(
        default=None,
        description="The paper's abstract or a brief description if not available",
    )
    main_contribution: str | None = Field(
        default=None,
        description="The primary contribution or finding of the paper in 2-3 sentences",
    )
    methodology: str | None = Field(
        default=None,
        description="Brief description of the research methodology or approach used",
    )
    key_findings: list[str] | None = Field(
        default=None,
        description="List of 3-5 key findings or results from the paper",
    )
    limitations: list[str] | None = Field(
        default=None,
        description="Any limitations or future work mentioned by the authors",
    )
    keywords: list[str] | None = Field(
        default=None,
        description="Key topics, techniques, or domains covered in the paper",
    )


# Alias for compatibility with the metadata workflow
ExtractionSchema = PaperSummary
