from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class SourceDocument:
    absolute_path: str
    relative_path: str
    file_name: str
    extension: str
    size_bytes: int
    modified_at_ns: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ConversionRecord:
    document_id: str
    absolute_path: str
    relative_path: str
    file_name: str

    source_sha256: str
    source_size_bytes: int
    source_modified_at_ns: int

    status: str
    attempts: int
    error_message: str | None

    conversion_started_at: str | None
    conversion_completed_at: str | None
    conversion_seconds: float | None

    source_page_count: int | None
    docling_page_count: int | None
    word_count: int | None
    markdown_character_count: int | None
    text_character_count: int | None
    table_count: int | None
    picture_count: int | None

    markdown_path: str | None
    json_path: str | None
    text_path: str | None
    metadata_path: str | None

    docling_status: str | None
    pipeline_version: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(
        cls,
        value: dict[str, Any],
    ) -> "ConversionRecord":
        return cls(**value)


@dataclass
class ConversionDecision:
    should_convert: bool
    reason: str