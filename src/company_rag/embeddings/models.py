from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class VectorIndexRecord:
    chunk_id: str
    document_id: str
    source_sha256: str
    content_hash: str

    embedding_model: str
    embedding_dimensions: int
    embedding_signature: str

    status: str
    attempts: int
    error_message: str | None

    indexed_at: str | None
    updated_at: str | None

    source_file: str
    source_relative_path: str
    chunk_index: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(
        cls,
        value: dict[str, Any],
    ) -> "VectorIndexRecord":
        return cls(**value)


@dataclass
class IndexRunResult:
    selected_chunks: int
    successfully_indexed: int
    failed_chunks: int
    skipped_chunks: int
    deleted_stale_chunks: int
    collection_count: int