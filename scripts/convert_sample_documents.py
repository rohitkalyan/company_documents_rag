from __future__ import annotations

import csv
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"

if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from company_rag.config.settings import settings  # noqa: E402
from company_rag.ingestion.docling_converter import (  # noqa: E402
    ConversionMetrics,
    DoclingSampleConverter,
)


console = Console()


def load_manifest() -> dict[str, Any]:
    manifest_path = settings.sample_manifest_path.resolve()

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Sample manifest not found: {manifest_path}\n"
            "Run: python scripts\\select_sample_documents.py"
        )

    with manifest_path.open(
        "r",
        encoding="utf-8",
    ) as file_handle:
        return json.load(file_handle)


def write_csv_report(
    report_path: Path,
    results: list[ConversionMetrics],
) -> None:
    rows = [asdict(result) for result in results]

    if not rows:
        return

    report_path.parent.mkdir(parents=True, exist_ok=True)

    with report_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file_handle:
        writer = csv.DictWriter(
            file_handle,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def write_json_report(
    report_path: Path,
    manifest: dict[str, Any],
    results: list[ConversionMetrics],
) -> None:
    successful = sum(
        result.status == "success"
        for result in results
    )

    failed = sum(
        result.status == "failed"
        for result in results
    )

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "configuration": {
            "do_ocr": settings.docling_do_ocr,
            "do_table_structure": (
                settings.docling_do_table_structure
            ),
            "generate_page_images": (
                settings.docling_generate_page_images
            ),
            "generate_picture_images": (
                settings.docling_generate_picture_images
            ),
        },
        "manifest": manifest,
        "summary": {
            "total_documents": len(results),
            "successful": successful,
            "failed": failed,
            "total_conversion_seconds": round(
                sum(
                    result.conversion_seconds
                    for result in results
                ),
                3,
            ),
            "total_tables_detected": sum(
                result.table_count for result in results
            ),
            "total_pictures_detected": sum(
                result.picture_count for result in results
            ),
            "total_words_extracted": sum(
                result.word_count for result in results
            ),
        },
        "results": [
            asdict(result)
            for result in results
        ],
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file_handle:
        json.dump(
            report,
            file_handle,
            indent=2,
            ensure_ascii=False,
        )


def display_results(
    results: list[ConversionMetrics],
) -> None:
    table = Table(title="Docling Sample Conversion Results")

    table.add_column("Type")
    table.add_column("File")
    table.add_column("Status")
    table.add_column("Seconds", justify="right")
    table.add_column("Pages", justify="right")
    table.add_column("Words", justify="right")
    table.add_column("Tables", justify="right")
    table.add_column("Pictures", justify="right")

    for result in results:
        status = (
            "[green]success[/green]"
            if result.status == "success"
            else "[red]failed[/red]"
        )

        table.add_row(
            result.sample_type,
            result.source_file,
            status,
            str(result.conversion_seconds),
            str(result.docling_page_count),
            f"{result.word_count:,}",
            str(result.table_count),
            str(result.picture_count),
        )

    console.print()
    console.print(table)
    console.print()


def main() -> None:
    manifest = load_manifest()
    samples = manifest.get("samples", [])

    if not samples:
        raise RuntimeError(
            "The sample manifest contains no documents."
        )

    console.print(
        f"\n[bold]Converting {len(samples)} sample PDFs "
        "with Docling...[/bold]"
    )

    converter = DoclingSampleConverter(
        output_directory=(
            settings.docling_sample_output_directory
        ),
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
    )

    results: list[ConversionMetrics] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(
            "Converting documents",
            total=len(samples),
        )

        for sample in samples:
            progress.update(
                task_id,
                description=(
                    f"Converting {sample['file_name'][:55]}"
                ),
            )

            result = converter.convert(sample)
            results.append(result)

            progress.advance(task_id)

    report_directory = (
        settings.docling_report_directory.resolve()
    )

    csv_report_path = (
        report_directory / "conversion_report.csv"
    )
    json_report_path = (
        report_directory / "conversion_report.json"
    )

    write_csv_report(csv_report_path, results)
    write_json_report(
        json_report_path,
        manifest,
        results,
    )

    display_results(results)

    console.print(
        "[bold green]Docling sample conversion finished."
        "[/bold green]"
    )
    console.print(
        f"Converted files: "
        f"{settings.docling_sample_output_directory.resolve()}"
    )
    console.print(f"CSV report: {csv_report_path}")
    console.print(f"JSON report: {json_report_path}")

    failed_results = [
        result
        for result in results
        if result.status == "failed"
    ]

    if failed_results:
        console.print(
            "\n[bold red]Some documents failed:[/bold red]"
        )

        for result in failed_results:
            console.print(
                f"- {result.source_file}: "
                f"{result.error_message}"
            )

        raise SystemExit(1)


if __name__ == "__main__":
    main()