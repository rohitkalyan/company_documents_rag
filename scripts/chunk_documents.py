from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import typer
from dotenv import load_dotenv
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


# ---------------------------------------------------------------------
# Project paths and environment loading
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"
SRC_DIRECTORY = PROJECT_ROOT / "src"

load_dotenv(dotenv_path=ENV_FILE)

if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))


# ---------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------

from company_rag.chunking.chunk_registry import ChunkRegistry  # noqa: E402
from company_rag.chunking.docling_chunker import (  # noqa: E402
    DoclingStructureChunker,
)
from company_rag.chunking.models import (  # noqa: E402
    DocumentChunkingResult,
)
from company_rag.config.settings import settings  # noqa: E402
from company_rag.ingestion.document_registry import (  # noqa: E402
    DocumentRegistry,
)


console = Console()
app = typer.Typer(add_completion=False)


def utc_now() -> str:
    """
    Return the current UTC timestamp in ISO-8601 format.
    """

    return datetime.now(timezone.utc).isoformat()


def source_record_to_dict(record: Any) -> dict[str, Any]:
    """
    Convert a successful Milestone 3 registry record into the dictionary
    expected by DoclingStructureChunker.
    """

    return {
        "document_id": record.document_id,
        "absolute_path": record.absolute_path,
        "relative_path": record.relative_path,
        "file_name": record.file_name,
        "source_sha256": record.source_sha256,
        "json_path": record.json_path,
    }


def write_csv(
    output_path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
) -> None:
    """
    Write rows to a UTF-8 CSV file.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file_handle:
        writer = csv.DictWriter(
            file_handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )

        writer.writeheader()

        if rows:
            writer.writerows(rows)


def rebuild_combined_jsonl(
    successful_results: list[DocumentChunkingResult],
) -> tuple[Path, int]:
    """
    Combine all successful per-document chunk JSONL files into one
    all_chunks.jsonl file.

    This is the main input for Milestone 5.
    """

    combined_path = (
        settings.chunk_output_directory
        / "all_chunks.jsonl"
    )

    combined_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = combined_path.with_suffix(
        ".jsonl.tmp"
    )

    total_chunks = 0

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as output_handle:
        for result in sorted(
            successful_results,
            key=lambda item: item.source_relative_path.lower(),
        ):
            if not result.chunks_jsonl_path:
                continue

            source_path = Path(
                result.chunks_jsonl_path
            )

            if not source_path.exists():
                console.print(
                    "[yellow]Missing chunk file:[/yellow] "
                    f"{source_path}"
                )
                continue

            with source_path.open(
                "r",
                encoding="utf-8",
            ) as input_handle:
                for line in input_handle:
                    stripped = line.strip()

                    if not stripped:
                        continue

                    output_handle.write(stripped)
                    output_handle.write("\n")
                    total_chunks += 1

    temporary_path.replace(combined_path)

    return combined_path, total_chunks


def write_reports(
    registry: ChunkRegistry,
    skipped_reasons: Counter[str],
) -> None:
    """
    Write CSV and JSON reports and rebuild all_chunks.jsonl.
    """

    report_directory = (
        settings.chunk_report_directory
    )

    report_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = registry.all_records()
    rows = [
        asdict(record)
        for record in records
    ]

    fieldnames = list(
        DocumentChunkingResult.__dataclass_fields__.keys()
    )

    write_csv(
        report_directory / "chunking_report.csv",
        rows,
        fieldnames,
    )

    failed_rows = [
        row
        for row in rows
        if row["status"] == "failed"
    ]

    write_csv(
        report_directory / "failed_chunking.csv",
        failed_rows,
        fieldnames,
    )

    successful_results = [
        record
        for record in records
        if record.status == "success"
    ]

    combined_path, combined_chunk_count = (
        rebuild_combined_jsonl(
            successful_results
        )
    )

    status_counts = Counter(
        record.status
        for record in records
    )

    report_payload = {
        "generated_at": utc_now(),
        "status_counts": dict(status_counts),
        "skipped_reasons": dict(skipped_reasons),
        "summary": {
            "documents_in_registry": len(records),
            "successful_documents": status_counts.get(
                "success",
                0,
            ),
            "failed_documents": status_counts.get(
                "failed",
                0,
            ),
            "processing_documents": status_counts.get(
                "processing",
                0,
            ),
            "total_chunks": sum(
                record.chunk_count
                for record in successful_results
            ),
            "combined_jsonl_chunks": combined_chunk_count,
            "total_tokens": sum(
                record.total_tokens
                for record in successful_results
            ),
            "table_chunks": sum(
                record.table_chunk_count
                for record in successful_results
            ),
            "combined_jsonl_path": str(
                combined_path
            ),
        },
        "configuration": {
            "tokenizer_encoding": (
                settings.chunk_tokenizer_encoding
            ),
            "max_tokens": (
                settings.chunk_max_tokens
            ),
            "merge_peers": (
                settings.chunk_merge_peers
            ),
            "repeat_table_header": (
                settings.chunk_repeat_table_header
            ),
            "omit_header_on_overflow": (
                settings.chunk_omit_header_on_overflow
            ),
            "minimum_characters": (
                settings.chunk_min_characters
            ),
        },
        "records": rows,
    }

    report_path = (
        report_directory
        / "chunking_report.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file_handle:
        json.dump(
            report_payload,
            file_handle,
            indent=2,
            ensure_ascii=False,
        )


def display_summary(
    discovered: int,
    selected: int,
    registry: ChunkRegistry,
    skipped_reasons: Counter[str],
) -> None:
    """
    Display the final chunking summary.
    """

    records = registry.all_records()

    successful = [
        record
        for record in records
        if record.status == "success"
    ]

    failed = [
        record
        for record in records
        if record.status == "failed"
    ]

    processing = [
        record
        for record in records
        if record.status == "processing"
    ]

    table = Table(
        title="Milestone 4 Chunking Summary"
    )

    table.add_column("Metric")
    table.add_column(
        "Value",
        justify="right",
    )

    table.add_row(
        "Successful Docling documents",
        str(discovered),
    )

    table.add_row(
        "Selected this run",
        str(selected),
    )

    table.add_row(
        "Chunked successfully",
        str(len(successful)),
    )

    table.add_row(
        "Chunking failures",
        str(len(failed)),
    )

    table.add_row(
        "Interrupted/processing",
        str(len(processing)),
    )

    table.add_row(
        "Total chunks",
        f"{sum(record.chunk_count for record in successful):,}",
    )

    table.add_row(
        "Total chunk tokens",
        f"{sum(record.total_tokens for record in successful):,}",
    )

    table.add_row(
        "Table chunks",
        f"{sum(record.table_chunk_count for record in successful):,}",
    )

    table.add_row(
        "Skipped unchanged",
        str(
            skipped_reasons.get(
                "unchanged",
                0,
            )
        ),
    )

    table.add_row(
        "Skipped previously failed",
        str(
            skipped_reasons.get(
                "previously_failed",
                0,
            )
        ),
    )

    console.print()
    console.print(table)
    console.print()


@app.command()
def main(
    limit: int | None = typer.Option(
        None,
        "--limit",
        min=1,
        help=(
            "Chunk only the first N eligible documents."
        ),
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help=(
            "Recreate chunks even when the source and "
            "configuration are unchanged."
        ),
    ),
    retry_failed: bool = typer.Option(
        False,
        "--retry-failed",
        help=(
            "Retry documents whose previous chunking "
            "attempt failed."
        ),
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help=(
            "Show documents that would be chunked "
            "without processing them."
        ),
    ),
) -> None:
    """
    Convert successful Docling JSON documents into structure-aware chunks.
    """

    console.print(
        f"\n[bold]Project root:[/bold] "
        f"{PROJECT_ROOT}"
    )

    console.print(
        f"[bold]Document registry:[/bold] "
        f"{settings.document_registry_path}"
    )

    console.print(
        f"[bold]Chunk registry:[/bold] "
        f"{settings.chunk_registry_path}"
    )

    console.print(
        f"[bold]Chunk output:[/bold] "
        f"{settings.chunk_output_directory}"
    )

    document_registry = DocumentRegistry(
        settings.document_registry_path
    )

    chunk_registry = ChunkRegistry(
        settings.chunk_registry_path
    )

    chunker = DoclingStructureChunker(
        output_directory=(
            settings.chunk_output_directory
        ),
        registry=chunk_registry,
        tokenizer_encoding=(
            settings.chunk_tokenizer_encoding
        ),
        max_tokens=(
            settings.chunk_max_tokens
        ),
        merge_peers=(
            settings.chunk_merge_peers
        ),
        repeat_table_header=(
            settings.chunk_repeat_table_header
        ),
        omit_header_on_overflow=(
            settings.chunk_omit_header_on_overflow
        ),
        minimum_characters=(
            settings.chunk_min_characters
        ),
    )

    all_document_records = (
        document_registry.all_records()
    )

    successful_registry_records = [
        record
        for record in all_document_records
        if record.status == "success"
    ]

    missing_json_records = [
        record
        for record in successful_registry_records
        if not record.json_path
        or not Path(record.json_path).exists()
    ]

    source_records = [
        record
        for record in successful_registry_records
        if record.json_path
        and Path(record.json_path).exists()
    ]

    console.print(
        f"\nRegistry records: "
        f"[bold]{len(all_document_records)}[/bold]"
    )

    console.print(
        f"Successful Docling records: "
        f"[bold]{len(successful_registry_records)}[/bold]"
    )

    console.print(
        f"Successful records with valid JSON: "
        f"[bold]{len(source_records)}[/bold]"
    )

    if missing_json_records:
        console.print(
            f"[yellow]Successful records with missing JSON: "
            f"{len(missing_json_records)}[/yellow]"
        )

    if not source_records:
        console.print(
            "\n[bold red]No successful Docling JSON files "
            "were found.[/bold red]"
        )

        console.print(
            "Check the Milestone 3 registry and JSON output paths."
        )

        raise typer.Exit(code=1)

    configuration_signature = (
        chunker.configuration_signature()
    )

    selected: list[
        tuple[dict[str, Any], str]
    ] = []

    skipped_reasons: Counter[str] = Counter()

    for source_record in source_records:
        should_process, reason = (
            chunk_registry.should_process(
                document_id=(
                    source_record.document_id
                ),
                source_sha256=(
                    source_record.source_sha256
                ),
                configuration_signature=(
                    configuration_signature
                ),
                force=force,
                retry_failed=retry_failed,
            )
        )

        if should_process:
            selected.append(
                (
                    source_record_to_dict(
                        source_record
                    ),
                    reason,
                )
            )
        else:
            skipped_reasons[reason] += 1

    if limit is not None:
        selected = selected[:limit]

    console.print(
        f"\nSelected for chunking: "
        f"[bold]{len(selected)}[/bold]"
    )

    selected_reason_counts = Counter(
        reason
        for _, reason in selected
    )

    if selected_reason_counts:
        console.print(
            f"Selection reasons: "
            f"{dict(selected_reason_counts)}"
        )

    if skipped_reasons:
        console.print(
            f"Skip reasons: "
            f"{dict(skipped_reasons)}"
        )

    if dry_run:
        preview = Table(
            title="Milestone 4 Chunking Dry Run"
        )

        preview.add_column("Reason")
        preview.add_column("Document")
        preview.add_column("Docling JSON")

        for source_record, reason in selected[:100]:
            preview.add_row(
                reason,
                source_record["relative_path"],
                source_record["json_path"],
            )

        console.print()
        console.print(preview)

        if len(selected) > 100:
            console.print(
                f"Showing the first 100 of "
                f"{len(selected)} selected documents."
            )

        raise typer.Exit(code=0)

    if not selected:
        console.print(
            "\n[green]No documents require chunking."
            "[/green]"
        )

        write_reports(
            registry=chunk_registry,
            skipped_reasons=skipped_reasons,
        )

        combined_path = (
            settings.chunk_output_directory
            / "all_chunks.jsonl"
        )

        console.print(
            f"Combined chunk file: {combined_path}"
        )

        raise typer.Exit(code=0)

    with Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(
            "Chunking documents",
            total=len(selected),
        )

        for source_record, reason in selected:
            progress.update(
                task_id,
                description=(
                    f"{reason}: "
                    f"{source_record['file_name'][:50]}"
                ),
            )

            result = chunker.process_document(
                source_record
            )

            if result.status == "failed":
                console.print(
                    f"\n[red]Failed:[/red] "
                    f"{result.source_relative_path}"
                )

                console.print(
                    f"[red]{result.error_message}[/red]"
                )

            progress.advance(task_id)

    write_reports(
        registry=chunk_registry,
        skipped_reasons=skipped_reasons,
    )

    display_summary(
        discovered=len(source_records),
        selected=len(selected),
        registry=chunk_registry,
        skipped_reasons=skipped_reasons,
    )

    combined_path = (
        settings.chunk_output_directory
        / "all_chunks.jsonl"
    )

    console.print(
        "[bold green]Milestone 4 chunking run "
        "completed.[/bold green]"
    )

    console.print(
        f"Combined chunks: {combined_path}"
    )

    console.print(
        f"Chunking report: "
        f"{settings.chunk_report_directory / 'chunking_report.json'}"
    )


if __name__ == "__main__":
    app()