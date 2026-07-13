from __future__ import annotations

from pydantic import BaseModel, Field


class GeneratedCitation(BaseModel):
    source_file: str
    page_numbers: list[int] = Field(default_factory=list)
    chunk_id: str
    claim: str


class GroundedAnswer(BaseModel):
    answer: str = Field(
        description=(
            "Answer based only on the supplied document context."
        )
    )

    citations: list[GeneratedCitation] = Field(
        default_factory=list
    )

    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )

    insufficient_evidence: bool = False