from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# This must happen before importing Docling/Hugging Face.
load_dotenv()

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
import typer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"

if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from company_rag.config.settings import settings  # noqa: E402
from company_rag.ingestion.batch_converter import (  # noqa: E402
    BatchDoclingConverter,
)
from company_rag.ingestion.document_registry import (  # noqa: E402
    DocumentRegistry,
)
from company_rag.ingestion.file_discovery import (  # noqa: E402
    discover_source_documents,
)
from company_rag.ingestion.models import (  # noqa: E402
    ConversionRecord,
)


console = Console()
app = typer.Typer(add_completion=False)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_csv(
    output_path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
) -> None:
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


def write_reports(
    records: list[ConversionRecord],
    skipped_reasons: Counter[str],
    discovered_count: int,
) -> None:
    report_directory = (
        settings.batch_report_directory.resolve()
    )

    report_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_rows = [asdict(record) for record in records]

    fieldnames = list(
        ConversionRecord.__dataclass_fields__.keys()
    )

    write_csv(
        report_directory / "batch_conversion_report.csv",
        all_rows,
        fieldnames,
    )

    failed_rows = [
        row
        for row in all_rows
        if row["status"] == "failed"
    ]

    write_csv(
        report_directory / "failed_documents.csv",
        failed_rows,
        fieldnames,
    )

    status_counts = Counter(
        record.status for record in records
    )

    json_report = {
        "generated_at": utc_now(),
        "document_root": str(settings.document_root),
        "discovered_documents": discovered_count,
        "registry_documents": len(records),
        "status_counts": dict(status_counts),
        "skipped_reasons": dict(skipped_reasons),
        "summary": {
            "successful": status_counts.get("success", 0),
            "failed": status_counts.get("failed", 0),
            "processing": status_counts.get("processing", 0),
            "total_conversion_seconds": round(
                sum(
                    record.conversion_seconds or 0
                    for record in records
                ),
                3,
            ),
            "total_words": sum(
                record.word_count or 0
                for record in records
            ),
            "total_tables": sum(
                record.table_count or 0
                for record in records
            ),
            "total_pictures": sum(
                record.picture_count or 0
                for record in records
            ),
        },
        "records": all_rows,
    }

    with (
        report_directory / "batch_conversion_report.json"
    ).open("w", encoding="utf-8") as file_handle:
        json.dump(
            json_report,
            file_handle,
            indent=2,
            ensure_ascii=False,
        )


def display_summary(
    discovered_count: int,
    selected_count: int,
    converted_count: int,
    skipped_reasons: Counter[str],
    registry: DocumentRegistry,
) -> None:
    records = registry.all_records()

    successful = sum(
        record.status == "success"
        for record in records
    )

    failed = sum(
        record.status == "failed"
        for record in records
    )

    table = Table(title="Docling Batch Conversion Summary")

    table.add_column("Metric")
    table.add_column("Value", justify="right")

    table.add_row(
        "Source PDFs discovered",
        str(discovered_count),
    )
    table.add_row(
        "Documents selected this run",
        str(selected_count),
    )
    table.add_row(
        "Documents converted this run",
        str(converted_count),
    )
    table.add_row(
        "Registry successes",
        str(successful),
    )
    table.add_row(
        "Registry failures",
        str(failed),
    )
    table.add_row(
        "Skipped unchanged",
        str(skipped_reasons.get("unchanged", 0)),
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
        help="Process only the first N eligible documents.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Reconvert documents even if unchanged.",
    ),
    retry_failed: bool = typer.Option(
        False,
        "--retry-failed",
        help="Retry documents currently marked as failed.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Show what would be converted without converting.",
    ),
) -> None:
    console.print(
        f"\n[bold]Document root:[/bold] "
        f"{settings.document_root}"
    )

    console.print(
        f"[bold]Output root:[/bold] "
        f"{settings.docling_output_directory.resolve()}"
    )

    console.print(
        f"[bold]Registry:[/bold] "
        f"{settings.document_registry_path.resolve()}"
    )

    console.print(
        f"[bold]Hugging Face cache:[/bold] "
        f"{os.environ.get('HF_HOME', 'default')}\n"
    )

    registry = DocumentRegistry(
        settings.document_registry_path
    )

    console.print("Discovering and hashing PDFs...")

    sources = discover_source_documents(
        document_root=settings.document_root,
        extension=settings.pdf_extension,
    )

    selected: list[tuple[Any, str]] = []
    skipped_reasons: Counter[str] = Counter()

    for source in sources:
        decision = registry.decide(
            source=source,
            force=force,
            retry_failed=retry_failed,
        )

        if decision.should_convert:
            selected.append(
                (source, decision.reason)
            )
        else:
            skipped_reasons[decision.reason] += 1

    if limit is not None:
        selected = selected[:limit]

    console.print(
        f"Discovered: [bold]{len(sources)}[/bold]"
    )
    console.print(
        f"Selected for conversion: "
        f"[bold]{len(selected)}[/bold]"
    )

    reason_counts = Counter(
        reason for _, reason in selected
    )

    if reason_counts:
        console.print(
            f"Reasons: {dict(reason_counts)}"
        )

    if dry_run:
        preview_table = Table(title="Dry Run")

        preview_table.add_column("Reason")
        preview_table.add_column("Relative path")

        for source, reason in selected[:100]:
            preview_table.add_row(
                reason,
                source.relative_path,
            )

        console.print(preview_table)

        if len(selected) > 100:
            console.print(
                f"Showing first 100 of {len(selected)}."
            )

        raise typer.Exit(code=0)

    if not selected:
        console.print(
            "[green]No documents require conversion.[/green]"
        )

        write_reports(
            records=registry.all_records(),
            skipped_reasons=skipped_reasons,
            discovered_count=len(sources),
        )

        raise typer.Exit(code=0)

    converter = BatchDoclingConverter(
        output_directory=settings.docling_output_directory,
        registry=registry,
        do_ocr=settings.docling_do_ocr,
        do_table_structure=(
            settings.docling_do_table_structure
        ),
        generate_page_images=(
            settings.docling_generate_page_images
        ),
        generate_picture_images=(
            settings.docling_generate_picture_images
        ),
        max_num_pages=settings.docling_max_num_pages,
        max_file_size_mb=(
            settings.docling_max_file_size_mb
        ),
    )

    converted_this_run = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(
            "Converting PDFs",
            total=len(selected),
        )

        for source, reason in selected:
            progress.update(
                task_id,
                description=(
                    f"{reason}: {source.file_name[:45]}"
                ),
            )

            result = converter.convert(source)
            converted_this_run += 1

            if result.status == "failed":
                console.print(
                    f"\n[red]Failed:[/red] "
                    f"{source.relative_path}"
                )
                console.print(
                    f"[red]{result.error_message}[/red]"
                )

            progress.advance(task_id)

    write_reports(
        records=registry.all_records(),
        skipped_reasons=skipped_reasons,
        discovered_count=len(sources),
    )

    display_summary(
        discovered_count=len(sources),
        selected_count=len(selected),
        converted_count=converted_this_run,
        skipped_reasons=skipped_reasons,
        registry=registry,
    )

    console.print(
        "[bold green]Batch conversion run completed."
        "[/bold green]"
    )


if __name__ == "__main__":
    app()