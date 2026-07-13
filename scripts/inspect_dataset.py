from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

# Make the src folder importable when this script is executed directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"

if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from company_rag.config.settings import settings  # noqa: E402


console = Console()


@dataclass
class DocumentInspection:
    absolute_path: str
    relative_path: str
    parent_folder: str
    file_name: str
    extension: str
    size_bytes: int
    size_mb: float
    modified_at: str
    sha256: str | None

    status: str
    error_message: str | None

    page_count: int | None
    encrypted: bool | None
    needs_password: bool | None

    pages_with_text: int | None
    pages_with_little_text: int | None
    empty_pages: int | None

    extracted_character_count: int | None
    average_characters_per_page: float | None
    low_text_page_ratio: float | None

    likely_scanned: bool | None
    likely_text_pdf: bool | None


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def format_file_timestamp(timestamp: float) -> str:
    return datetime.fromtimestamp(
        timestamp,
        timezone.utc,
    ).isoformat()


def calculate_sha256(file_path: Path) -> str:
    """
    Calculate the SHA-256 hash without loading the complete PDF into memory.
    """

    digest = hashlib.sha256()

    with file_path.open("rb") as file_handle:
        while chunk := file_handle.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def discover_pdf_files(document_root: Path) -> list[Path]:
    """
    Recursively find PDFs under all folders and subfolders.

    Path.rglob searches the complete directory tree.
    Extension comparison is case-insensitive, so .PDF and .pdf are included.
    """

    expected_extension = settings.pdf_extension.lower()

    files = [
        file_path
        for file_path in document_root.rglob("*")
        if file_path.is_file()
        and file_path.suffix.lower() == expected_extension
    ]

    return sorted(
        files,
        key=lambda path: str(path).lower(),
    )


def inspect_pdf(file_path: Path) -> DocumentInspection:
    relative_path = file_path.relative_to(settings.document_root)
    file_stats = file_path.stat()

    sha256: str | None = None

    try:
        if settings.calculate_file_hashes:
            sha256 = calculate_sha256(file_path)
    except OSError as exc:
        return DocumentInspection(
            absolute_path=str(file_path),
            relative_path=str(relative_path),
            parent_folder=str(relative_path.parent),
            file_name=file_path.name,
            extension=file_path.suffix.lower(),
            size_bytes=file_stats.st_size,
            size_mb=round(file_stats.st_size / (1024 * 1024), 3),
            modified_at=format_file_timestamp(file_stats.st_mtime),
            sha256=None,
            status="hash_error",
            error_message=str(exc)[: settings.max_error_message_length],
            page_count=None,
            encrypted=None,
            needs_password=None,
            pages_with_text=None,
            pages_with_little_text=None,
            empty_pages=None,
            extracted_character_count=None,
            average_characters_per_page=None,
            low_text_page_ratio=None,
            likely_scanned=None,
            likely_text_pdf=None,
        )

    try:
        with fitz.open(file_path) as document:
            page_count = document.page_count
            encrypted = bool(document.is_encrypted)
            needs_password = bool(document.needs_pass)

            # Password-protected PDFs cannot be inspected without a password.
            if needs_password:
                return DocumentInspection(
                    absolute_path=str(file_path),
                    relative_path=str(relative_path),
                    parent_folder=str(relative_path.parent),
                    file_name=file_path.name,
                    extension=file_path.suffix.lower(),
                    size_bytes=file_stats.st_size,
                    size_mb=round(file_stats.st_size / (1024 * 1024), 3),
                    modified_at=format_file_timestamp(file_stats.st_mtime),
                    sha256=sha256,
                    status="password_protected",
                    error_message="PDF requires a password.",
                    page_count=page_count,
                    encrypted=encrypted,
                    needs_password=needs_password,
                    pages_with_text=None,
                    pages_with_little_text=None,
                    empty_pages=None,
                    extracted_character_count=None,
                    average_characters_per_page=None,
                    low_text_page_ratio=None,
                    likely_scanned=None,
                    likely_text_pdf=None,
                )

            pages_with_text = 0
            pages_with_little_text = 0
            empty_pages = 0
            extracted_character_count = 0

            for page in document:
                text = page.get_text("text").strip()
                character_count = len(text)

                extracted_character_count += character_count

                if character_count == 0:
                    empty_pages += 1

                if character_count > 0:
                    pages_with_text += 1

                if character_count < settings.scanned_page_text_threshold:
                    pages_with_little_text += 1

            if page_count > 0:
                average_characters_per_page = (
                    extracted_character_count / page_count
                )
                low_text_page_ratio = (
                    pages_with_little_text / page_count
                )
            else:
                average_characters_per_page = 0.0
                low_text_page_ratio = 1.0

            likely_scanned = (
                low_text_page_ratio
                >= settings.scanned_document_ratio_threshold
            )

            likely_text_pdf = (
                page_count > 0
                and not likely_scanned
                and extracted_character_count > 0
            )

            status = "ok"

            if page_count == 0:
                status = "empty_pdf"

            return DocumentInspection(
                absolute_path=str(file_path),
                relative_path=str(relative_path),
                parent_folder=str(relative_path.parent),
                file_name=file_path.name,
                extension=file_path.suffix.lower(),
                size_bytes=file_stats.st_size,
                size_mb=round(file_stats.st_size / (1024 * 1024), 3),
                modified_at=format_file_timestamp(file_stats.st_mtime),
                sha256=sha256,
                status=status,
                error_message=None,
                page_count=page_count,
                encrypted=encrypted,
                needs_password=needs_password,
                pages_with_text=pages_with_text,
                pages_with_little_text=pages_with_little_text,
                empty_pages=empty_pages,
                extracted_character_count=extracted_character_count,
                average_characters_per_page=round(
                    average_characters_per_page,
                    2,
                ),
                low_text_page_ratio=round(
                    low_text_page_ratio,
                    4,
                ),
                likely_scanned=likely_scanned,
                likely_text_pdf=likely_text_pdf,
            )

    except Exception as exc:
        return DocumentInspection(
            absolute_path=str(file_path),
            relative_path=str(relative_path),
            parent_folder=str(relative_path.parent),
            file_name=file_path.name,
            extension=file_path.suffix.lower(),
            size_bytes=file_stats.st_size,
            size_mb=round(file_stats.st_size / (1024 * 1024), 3),
            modified_at=format_file_timestamp(file_stats.st_mtime),
            sha256=sha256,
            status="read_error",
            error_message=(
                f"{type(exc).__name__}: {exc}"
            )[: settings.max_error_message_length],
            page_count=None,
            encrypted=None,
            needs_password=None,
            pages_with_text=None,
            pages_with_little_text=None,
            empty_pages=None,
            extracted_character_count=None,
            average_characters_per_page=None,
            low_text_page_ratio=None,
            likely_scanned=None,
            likely_text_pdf=None,
        )


def find_duplicates(
    documents: list[DocumentInspection],
) -> dict[str, list[DocumentInspection]]:
    by_hash: dict[str, list[DocumentInspection]] = defaultdict(list)

    for document in documents:
        if document.sha256:
            by_hash[document.sha256].append(document)

    return {
        file_hash: matching_documents
        for file_hash, matching_documents in by_hash.items()
        if len(matching_documents) > 1
    }


def create_summary(
    documents: list[DocumentInspection],
    duplicate_groups: dict[str, list[DocumentInspection]],
) -> dict[str, Any]:
    successful_documents = [
        document
        for document in documents
        if document.status in {"ok", "empty_pdf"}
    ]

    total_pages = sum(
        document.page_count or 0
        for document in successful_documents
    )

    total_size_bytes = sum(
        document.size_bytes
        for document in documents
    )

    scanned_count = sum(
        1
        for document in documents
        if document.likely_scanned is True
    )

    text_pdf_count = sum(
        1
        for document in documents
        if document.likely_text_pdf is True
    )

    error_count = sum(
        1
        for document in documents
        if document.status not in {"ok", "empty_pdf"}
    )

    password_protected_count = sum(
        1
        for document in documents
        if document.status == "password_protected"
    )

    empty_pdf_count = sum(
        1
        for document in documents
        if document.status == "empty_pdf"
    )

    duplicate_file_count = sum(
        len(group) - 1
        for group in duplicate_groups.values()
    )

    folder_counts = Counter(
        document.parent_folder
        for document in documents
    )

    status_counts = Counter(
        document.status
        for document in documents
    )

    largest_documents = sorted(
        documents,
        key=lambda document: document.size_bytes,
        reverse=True,
    )[:10]

    longest_documents = sorted(
        [
            document
            for document in documents
            if document.page_count is not None
        ],
        key=lambda document: document.page_count or 0,
        reverse=True,
    )[:10]

    return {
        "generated_at": utc_timestamp(),
        "document_root": str(settings.document_root),
        "report_directory": str(
            settings.report_directory.resolve()
        ),
        "configuration": {
            "pdf_extension": settings.pdf_extension,
            "scanned_page_text_threshold": (
                settings.scanned_page_text_threshold
            ),
            "scanned_document_ratio_threshold": (
                settings.scanned_document_ratio_threshold
            ),
            "calculate_file_hashes": (
                settings.calculate_file_hashes
            ),
        },
        "summary": {
            "total_pdf_files": len(documents),
            "total_size_bytes": total_size_bytes,
            "total_size_mb": round(
                total_size_bytes / (1024 * 1024),
                2,
            ),
            "total_size_gb": round(
                total_size_bytes / (1024 * 1024 * 1024),
                3,
            ),
            "total_pages": total_pages,
            "likely_text_pdfs": text_pdf_count,
            "likely_scanned_pdfs": scanned_count,
            "password_protected_pdfs": password_protected_count,
            "empty_pdfs": empty_pdf_count,
            "documents_with_errors": error_count,
            "duplicate_groups": len(duplicate_groups),
            "duplicate_file_copies": duplicate_file_count,
            "unique_parent_folders": len(folder_counts),
        },
        "status_counts": dict(status_counts),
        "folder_counts": dict(
            sorted(
                folder_counts.items(),
                key=lambda item: item[0].lower(),
            )
        ),
        "largest_documents": [
            {
                "relative_path": document.relative_path,
                "size_mb": document.size_mb,
                "page_count": document.page_count,
            }
            for document in largest_documents
        ],
        "longest_documents": [
            {
                "relative_path": document.relative_path,
                "page_count": document.page_count,
                "size_mb": document.size_mb,
            }
            for document in longest_documents
        ],
    }


def write_csv(
    output_path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str] | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        if fieldnames:
            with output_path.open(
                "w",
                encoding="utf-8-sig",
                newline="",
            ) as file_handle:
                writer = csv.DictWriter(
                    file_handle,
                    fieldnames=fieldnames,
                )
                writer.writeheader()

        return

    resolved_fieldnames = fieldnames or list(rows[0].keys())

    with output_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file_handle:
        writer = csv.DictWriter(
            file_handle,
            fieldnames=resolved_fieldnames,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(rows)


def write_reports(
    documents: list[DocumentInspection],
    duplicate_groups: dict[str, list[DocumentInspection]],
    report: dict[str, Any],
) -> None:
    report_directory = settings.report_directory.resolve()
    report_directory.mkdir(parents=True, exist_ok=True)

    report_json_path = report_directory / "dataset_report.json"
    documents_csv_path = report_directory / "documents.csv"
    duplicates_csv_path = report_directory / "duplicates.csv"
    failures_csv_path = report_directory / "failures.csv"

    with report_json_path.open(
        "w",
        encoding="utf-8",
    ) as file_handle:
        json.dump(
            report,
            file_handle,
            indent=2,
            ensure_ascii=False,
        )

    document_rows = [
        asdict(document)
        for document in documents
    ]

    write_csv(
        documents_csv_path,
        document_rows,
        fieldnames=list(DocumentInspection.__dataclass_fields__.keys()),
    )

    duplicate_rows: list[dict[str, Any]] = []

    for duplicate_hash, matching_documents in duplicate_groups.items():
        for group_index, document in enumerate(
            matching_documents,
            start=1,
        ):
            duplicate_rows.append(
                {
                    "sha256": duplicate_hash,
                    "group_position": group_index,
                    "group_size": len(matching_documents),
                    "relative_path": document.relative_path,
                    "absolute_path": document.absolute_path,
                    "size_bytes": document.size_bytes,
                    "size_mb": document.size_mb,
                }
            )

    write_csv(
        duplicates_csv_path,
        duplicate_rows,
        fieldnames=[
            "sha256",
            "group_position",
            "group_size",
            "relative_path",
            "absolute_path",
            "size_bytes",
            "size_mb",
        ],
    )

    failure_rows = [
        asdict(document)
        for document in documents
        if document.status not in {"ok", "empty_pdf"}
    ]

    write_csv(
        failures_csv_path,
        failure_rows,
        fieldnames=list(DocumentInspection.__dataclass_fields__.keys()),
    )


def display_summary(report: dict[str, Any]) -> None:
    summary = report["summary"]

    table = Table(
        title="Company Documents Dataset Inspection",
        show_header=True,
        header_style="bold",
    )

    table.add_column("Metric")
    table.add_column("Value", justify="right")

    table.add_row(
        "Document root",
        report["document_root"],
    )
    table.add_row(
        "Total PDFs",
        str(summary["total_pdf_files"]),
    )
    table.add_row(
        "Total size",
        f'{summary["total_size_gb"]} GB',
    )
    table.add_row(
        "Total pages",
        f'{summary["total_pages"]:,}',
    )
    table.add_row(
        "Likely text PDFs",
        str(summary["likely_text_pdfs"]),
    )
    table.add_row(
        "Likely scanned PDFs",
        str(summary["likely_scanned_pdfs"]),
    )
    table.add_row(
        "Password protected",
        str(summary["password_protected_pdfs"]),
    )
    table.add_row(
        "Empty PDFs",
        str(summary["empty_pdfs"]),
    )
    table.add_row(
        "Documents with errors",
        str(summary["documents_with_errors"]),
    )
    table.add_row(
        "Duplicate groups",
        str(summary["duplicate_groups"]),
    )
    table.add_row(
        "Extra duplicate copies",
        str(summary["duplicate_file_copies"]),
    )
    table.add_row(
        "Unique folders",
        str(summary["unique_parent_folders"]),
    )

    console.print()
    console.print(table)
    console.print()


def main() -> None:
    console.print(
        f"\n[bold]Scanning recursively:[/bold] "
        f"{settings.document_root}"
    )

    pdf_files = discover_pdf_files(settings.document_root)

    if not pdf_files:
        console.print(
            "[bold red]No PDF files were found.[/bold red]"
        )
        console.print(
            "Check DOCUMENT_ROOT in the .env file."
        )
        raise SystemExit(1)

    console.print(
        f"Found [bold]{len(pdf_files)}[/bold] PDF files."
    )

    inspected_documents: list[DocumentInspection] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(
            "Inspecting PDFs",
            total=len(pdf_files),
        )

        for file_path in pdf_files:
            progress.update(
                task_id,
                description=f"Inspecting {file_path.name[:55]}",
            )

            inspected_documents.append(
                inspect_pdf(file_path)
            )

            progress.advance(task_id)

    duplicate_groups = find_duplicates(inspected_documents)

    report = create_summary(
        inspected_documents,
        duplicate_groups,
    )

    write_reports(
        inspected_documents,
        duplicate_groups,
        report,
    )

    display_summary(report)

    report_directory = settings.report_directory.resolve()

    console.print("[bold green]Inspection completed.[/bold green]")
    console.print(f"Reports saved in: {report_directory}")
    console.print(
        f"Main report: {report_directory / 'dataset_report.json'}"
    )
    console.print(
        f"All documents: {report_directory / 'documents.csv'}"
    )
    console.print(
        f"Duplicates: {report_directory / 'duplicates.csv'}"
    )
    console.print(
        f"Failures: {report_directory / 'failures.csv'}"
    )


if __name__ == "__main__":
    main()