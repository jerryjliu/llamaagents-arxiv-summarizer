"""
Configuration for the arXiv paper summarizer.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


# Collection name for storing paper summaries
EXTRACTED_DATA_COLLECTION: str = "arxiv-paper-summaries"


class PaperSection(BaseModel):
    """A section from the paper."""

    title: str | None = Field(default=None, description="The section heading")
    summary: str | None = Field(
        default=None, description="A brief summary of what this section covers"
    )


class FigureInfo(BaseModel):
    """Information about a figure in the paper."""

    figure_number: str | None = Field(
        default=None, description="The figure number (e.g., 'Figure 1', 'Fig. 2a')"
    )
    caption: str | None = Field(
        default=None, description="The full caption text for the figure"
    )
    description: str | None = Field(
        default=None,
        description="Brief description of what the figure shows or illustrates",
    )


class PaperSummarySchema(BaseModel):
    """Structured summary of an arXiv paper."""

    title: str | None = Field(default=None, description="The title of the paper")
    authors: list[str] | None = Field(
        default=None, description="List of author names"
    )
    abstract: str | None = Field(
        default=None, description="The paper's abstract or a concise summary if abstract is not available"
    )
    main_contributions: list[str] | None = Field(
        default=None,
        description="The key contributions or novel findings of this paper (3-5 bullet points)",
    )
    methodology: str | None = Field(
        default=None,
        description="A brief description of the methods or approach used",
    )
    key_results: list[str] | None = Field(
        default=None,
        description="The main results or conclusions (3-5 bullet points)",
    )
    limitations: list[str] | None = Field(
        default=None,
        description="Any limitations or future work mentioned by the authors",
    )
    keywords: list[str] | None = Field(
        default=None, description="Key terms and concepts from the paper"
    )
    figures: list[FigureInfo] | None = Field(
        default=None,
        description="List of figures in the paper with their numbers and captions",
    )


# Alias for compatibility with the template
ExtractionSchema = PaperSummarySchema
