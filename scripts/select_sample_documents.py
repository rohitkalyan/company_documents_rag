from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"

if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from company_rag.config.settings import settings  # noqa: E402


console = Console()


def parse_bool(value: str | None) -> bool | None:
    if value is None or value == "":
        return None

    normalized = value.strip().lower()

    if normalized in {"true", "1", "yes"}:
        return True

    if normalized in {"false", "0", "no"}:
        return False

    return None


def parse_int(value: str | None) -> int | None:
    if value is None or value == "":
        return None

    try:
        return int(value)
    except ValueError:
        return None


def parse_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None

    try:
        return float(value)
    except ValueError:
        return None


def load_documents_report() -> list[dict[str, Any]]:
    documents_path = settings.report_directory.resolve() / "documents.csv"

    if not documents_path.exists():
        raise FileNotFoundError(
            f"Milestone 1 report not found: {documents_path}\n"
            "Run: python scripts\\inspect_dataset.py"
        )

    documents: list[dict[str, Any]] = []

    with documents_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file_handle:
        reader = csv.DictReader(file_handle)

        for row in reader:
            row["page_count_parsed"] = parse_int(row.get("page_count"))
            row["size_mb_parsed"] = parse_float(row.get("size_mb"))
            row["likely_scanned_parsed"] = parse_bool(
                row.get("likely_scanned")
            )
            row["likely_text_pdf_parsed"] = parse_bool(
                row.get("likely_text_pdf")
            )
            row["low_text_page_ratio_parsed"] = parse_float(
                row.get("low_text_page_ratio")
            )

            documents.append(row)

    return documents


def is_eligible(document: dict[str, Any]) -> bool:
    absolute_path = Path(document["absolute_path"])

    return (
        document.get("status") == "ok"
        and absolute_path.exists()
        and absolute_path.is_file()
        and (document.get("page_count_parsed") or 0) > 0
    )


def choose_normal_pdf(
    documents: list[dict[str, Any]],
) -> dict[str, Any] | None:
    candidates = [
        document
        for document in documents
        if is_eligible(document)
        and document.get("likely_text_pdf_parsed") is True
        and 3 <= (document.get("page_count_parsed") or 0) <= 40
    ]

    if not candidates:
        candidates = [
            document
            for document in documents
            if is_eligible(document)
            and document.get("likely_text_pdf_parsed") is True
        ]

    if not candidates:
        return None

    # Select close to 15 pages, which is manageable for a first test.
    return min(
        candidates,
        key=lambda document: abs(
            (document.get("page_count_parsed") or 0) - 15
        ),
    )


def choose_large_pdf(
    documents: list[dict[str, Any]],
    excluded_paths: set[str],
) -> dict[str, Any] | None:
    candidates = [
        document
        for document in documents
        if is_eligible(document)
        and document["absolute_path"] not in excluded_paths
        and document.get("likely_text_pdf_parsed") is True
    ]

    if not candidates:
        return None

    return max(
        candidates,
        key=lambda document: (
            document.get("page_count_parsed") or 0,
            document.get("size_mb_parsed") or 0,
        ),
    )


def choose_scanned_pdf(
    documents: list[dict[str, Any]],
    excluded_paths: set[str],
) -> dict[str, Any] | None:
    candidates = [
        document
        for document in documents
        if is_eligible(document)
        and document["absolute_path"] not in excluded_paths
        and document.get("likely_scanned_parsed") is True
    ]

    if not candidates:
        return None

    # Prefer a smaller scanned document for the first OCR test.
    return min(
        candidates,
        key=lambda document: (
            document.get("page_count_parsed") or 0,
            document.get("size_mb_parsed") or 0,
        ),
    )


def choose_fallback_pdf(
    documents: list[dict[str, Any]],
    excluded_paths: set[str],
) -> dict[str, Any] | None:
    candidates = [
        document
        for document in documents
        if is_eligible(document)
        and document["absolute_path"] not in excluded_paths
    ]

    if not candidates:
        return None

    return min(
        candidates,
        key=lambda document: (
            document.get("page_count_parsed") or 0,
            document.get("size_mb_parsed") or 0,
        ),
    )


def to_manifest_entry(
    sample_type: str,
    document: dict[str, Any],
    description: str,
) -> dict[str, Any]:
    return {
        "sample_type": sample_type,
        "description": description,
        "absolute_path": document["absolute_path"],
        "relative_path": document["relative_path"],
        "file_name": document["file_name"],
        "page_count": document.get("page_count_parsed"),
        "size_mb": document.get("size_mb_parsed"),
        "likely_scanned": document.get("likely_scanned_parsed"),
        "likely_text_pdf": document.get("likely_text_pdf_parsed"),
        "low_text_page_ratio": document.get(
            "low_text_page_ratio_parsed"
        ),
        "sha256": document.get("sha256"),
    }


def display_samples(samples: list[dict[str, Any]]) -> None:
    table = Table(title="Selected Docling Proof-of-Concept Documents")

    table.add_column("Type")
    table.add_column("File")
    table.add_column("Pages", justify="right")
    table.add_column("Size MB", justify="right")
    table.add_column("Scanned candidate")

    for sample in samples:
        table.add_row(
            sample["sample_type"],
            sample["relative_path"],
            str(sample["page_count"]),
            str(sample["size_mb"]),
            str(sample["likely_scanned"]),
        )

    console.print()
    console.print(table)
    console.print()


def main() -> None:
    documents = load_documents_report()
    eligible_documents = [
        document for document in documents if is_eligible(document)
    ]

    if not eligible_documents:
        raise RuntimeError(
            "No eligible PDFs were found in the Milestone 1 report."
        )

    selected: list[dict[str, Any]] = []
    excluded_paths: set[str] = set()

    normal = choose_normal_pdf(eligible_documents)

    if normal:
        selected.append(
            to_manifest_entry(
                sample_type="normal_text",
                document=normal,
                description=(
                    "A normal text-based PDF of manageable size."
                ),
            )
        )
        excluded_paths.add(normal["absolute_path"])

    large = choose_large_pdf(
        eligible_documents,
        excluded_paths,
    )

    if large:
        selected.append(
            to_manifest_entry(
                sample_type="large_or_complex",
                document=large,
                description=(
                    "A large PDF selected to test layout and "
                    "table-processing behavior."
                ),
            )
        )
        excluded_paths.add(large["absolute_path"])

    scanned = choose_scanned_pdf(
        eligible_documents,
        excluded_paths,
    )

    if scanned:
        selected.append(
            to_manifest_entry(
                sample_type="likely_scanned",
                document=scanned,
                description=(
                    "A low-text PDF selected to test OCR."
                ),
            )
        )
        excluded_paths.add(scanned["absolute_path"])

    # The dataset may not contain a likely scanned PDF.
    while len(selected) < 3:
        fallback = choose_fallback_pdf(
            eligible_documents,
            excluded_paths,
        )

        if fallback is None:
            break

        selected.append(
            to_manifest_entry(
                sample_type=f"fallback_{len(selected) + 1}",
                document=fallback,
                description=(
                    "Fallback document because no additional "
                    "representative category was available."
                ),
            )
        )
        excluded_paths.add(fallback["absolute_path"])

    manifest = {
        "document_root": str(settings.document_root),
        "selection_method": (
            "Automatically selected from Milestone 1 documents.csv"
        ),
        "sample_count": len(selected),
        "samples": selected,
    }

    output_path = settings.sample_manifest_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file_handle:
        json.dump(
            manifest,
            file_handle,
            indent=2,
            ensure_ascii=False,
        )

    display_samples(selected)

    console.print(
        f"[bold green]Sample manifest created:[/bold green] "
        f"{output_path}"
    )

    if not any(
        sample["sample_type"] == "likely_scanned"
        for sample in selected
    ):
        console.print(
            "[yellow]No likely scanned PDF was found. "
            "A fallback PDF was selected instead.[/yellow]"
        )


if __name__ == "__main__":
    main()