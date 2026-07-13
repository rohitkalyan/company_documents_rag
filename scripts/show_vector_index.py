from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_FILE)

SRC_DIRECTORY = PROJECT_ROOT / "src"

if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from company_rag.config.settings import settings  # noqa: E402
from company_rag.embeddings.vector_registry import (  # noqa: E402
    VectorIndexRegistry,
)


console = Console()


def main() -> None:
    registry = VectorIndexRegistry(
        settings.vector_index_registry_path
    )

    records = registry.all_records()

    status_counts = Counter(
        record.status for record in records
    )

    client = chromadb.PersistentClient(
        path=str(settings.chroma_directory)
    )

    collection_count = 0

    try:
        collection = client.get_collection(
            settings.chroma_collection_name
        )
        collection_count = collection.count()
    except Exception:
        collection_count = 0

    table = Table(title="Vector Index Status")

    table.add_column("Metric")
    table.add_column("Value", justify="right")

    table.add_row(
        "Registry records",
        f"{len(records):,}",
    )
    table.add_row(
        "Successful",
        f"{status_counts.get('success', 0):,}",
    )
    table.add_row(
        "Failed",
        f"{status_counts.get('failed', 0):,}",
    )
    table.add_row(
        "Chroma collection count",
        f"{collection_count:,}",
    )
    table.add_row(
        "Embedding model",
        settings.openai_embedding_model,
    )
    table.add_row(
        "Embedding dimensions",
        str(settings.openai_embedding_dimensions),
    )

    console.print(table)

    failed = [
        record
        for record in records
        if record.status == "failed"
    ]

    if failed:
        failure_table = Table(
            title="Failed Embedding Records"
        )

        failure_table.add_column("File")
        failure_table.add_column(
            "Chunk",
            justify="right",
        )
        failure_table.add_column("Attempts")
        failure_table.add_column("Error")

        for record in failed[:50]:
            failure_table.add_row(
                record.source_file,
                str(record.chunk_index),
                str(record.attempts),
                (record.error_message or "")[:100],
            )

        console.print()
        console.print(failure_table)


if __name__ == "__main__":
    main()