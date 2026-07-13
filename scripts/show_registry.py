from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from rich.console import Console
from rich.table import Table


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"

if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from company_rag.config.settings import settings  # noqa: E402
from company_rag.ingestion.document_registry import (  # noqa: E402
    DocumentRegistry,
)


console = Console()


def main() -> None:
    registry = DocumentRegistry(
        settings.document_registry_path
    )

    records = registry.all_records()
    status_counts = Counter(
        record.status for record in records
    )

    summary = Table(title="Document Registry")

    summary.add_column("Metric")
    summary.add_column("Value", justify="right")

    summary.add_row(
        "Total documents",
        str(len(records)),
    )
    summary.add_row(
        "Successful",
        str(status_counts.get("success", 0)),
    )
    summary.add_row(
        "Failed",
        str(status_counts.get("failed", 0)),
    )
    summary.add_row(
        "Processing/interrupted",
        str(status_counts.get("processing", 0)),
    )

    console.print(summary)

    failed_records = [
        record
        for record in records
        if record.status == "failed"
    ]

    if failed_records:
        failures = Table(title="Failed Documents")

        failures.add_column("Attempts", justify="right")
        failures.add_column("Relative path")
        failures.add_column("Error")

        for record in failed_records:
            failures.add_row(
                str(record.attempts),
                record.relative_path,
                (record.error_message or "")[:120],
            )

        console.print()
        console.print(failures)


if __name__ == "__main__":
    main()