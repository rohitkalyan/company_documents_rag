from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class RetrievalChunk:
    chunk_id: str
    document_id: str
    chunk_index: int

    source_file: str
    source_absolute_path: str
    source_relative_path: str
    source_sha256: str

    page_numbers: list[int]
    headings: list[str]
    captions: list[str]
    content_types: list[str]
    doc_item_refs: list[str]

    raw_text: str
    embedding_text: str

    token_count: int
    raw_token_count: int
    character_count: int
    word_count: int

    chunking_version: str
    tokenizer_encoding: str
    max_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentChunkingResult:
    document_id: str
    source_file: str
    source_relative_path: str
    source_sha256: str
    docling_json_path: str

    status: str
    error_message: str | None
    attempts: int

    chunk_count: int
    table_chunk_count: int
    chunks_with_page_numbers: int

    minimum_tokens: int
    maximum_tokens: int
    average_tokens: float
    total_tokens: int

    started_at: str | None
    completed_at: str | None
    processing_seconds: float | None

    chunks_jsonl_path: str | None
    summary_json_path: str | None

    configuration_signature: str
    chunking_version: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(
        cls,
        value: dict[str, Any],
    ) -> "DocumentChunkingResult":
        return cls(**value)