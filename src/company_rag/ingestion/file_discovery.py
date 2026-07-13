from __future__ import annotations

import hashlib
from pathlib import Path

from company_rag.ingestion.models import SourceDocument


def calculate_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()

    with file_path.open("rb") as file_handle:
        while chunk := file_handle.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def discover_source_documents(
    document_root: Path,
    extension: str = ".pdf",
) -> list[SourceDocument]:
    normalized_extension = extension.lower()

    matching_files = sorted(
        (
            path
            for path in document_root.rglob("*")
            if path.is_file()
            and path.suffix.lower() == normalized_extension
        ),
        key=lambda path: str(path).lower(),
    )

    documents: list[SourceDocument] = []

    for file_path in matching_files:
        file_stats = file_path.stat()
        relative_path = file_path.relative_to(document_root)

        documents.append(
            SourceDocument(
                absolute_path=str(file_path.resolve()),
                relative_path=relative_path.as_posix(),
                file_name=file_path.name,
                extension=file_path.suffix.lower(),
                size_bytes=file_stats.st_size,
                modified_at_ns=file_stats.st_mtime_ns,
                sha256=calculate_sha256(file_path),
            )
        )

    return documents