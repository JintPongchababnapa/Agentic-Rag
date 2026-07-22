"""Pydantic schemas shared across the retrieval tool and the agent handoff.

These are the structured data contracts that let the Data Retriever agent hand
raw, relevant knowledge-base chunks to the Report Generator agent without the
information having to survive a lossy round-trip through free-form chat text.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Snippet(BaseModel):
    """A single retrieved chunk from the knowledge base."""

    text: str = Field(..., description="The raw chunk text from knowledge_base.txt.")
    score: float = Field(..., description="Cosine similarity score in [-1, 1] (higher = more relevant).")
    source_line: int = Field(..., description="1-based line number in knowledge_base.txt where this chunk starts.")
    section: str = Field(..., description="The section heading this chunk belongs to.")


class RetrievalResult(BaseModel):
    """The structured payload the Data Retriever hands off to the Report Generator.

    This is passed as the `input_type` of the OpenAI Agents SDK `handoff()`, so the
    model is forced to emit a validated, structured object (not prose) when it
    transfers control -- the snippets travel as data, not as a paraphrase.
    """

    query: str = Field(..., description="The (possibly reformulated) query that produced these snippets.")
    snippets: list[Snippet] = Field(default_factory=list, description="Relevant, deduplicated snippets to synthesize an answer from.")
    notes: str = Field(
        default="",
        description="Optional short note from the retriever, e.g. why a query was reformulated or if coverage is partial.",
    )
