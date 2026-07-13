from __future__ import annotations

import sys
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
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

from company_rag.config.settings import settings  # noqa: E402
from company_rag.embeddings.chroma_indexer import (  # noqa: E402
    ChromaChunkIndexer,
)
from company_rag.embeddings.vector_registry import (  # noqa: E402
    VectorIndexRegistry,
)


console = Console()
app = typer.Typer(add_completion=False)


@app.command()
def main(
    limit: int | None = typer.Option(
        None,
        "--limit",
        min=1,
        help="Index only the first N eligible chunks.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Re-embed and upsert all chunks.",
    ),
    retry_failed: bool = typer.Option(
        False,
        "--retry-failed",
        help="Retry chunks whose previous embedding attempt failed.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Show how many chunks require indexing without calling OpenAI.",
    ),
) -> None:
    """
    Index Milestone 4 chunks into a persistent Chroma collection.
    """

    chunks_path = (
        settings.chunk_output_directory
        / "all_chunks.jsonl"
    )

    console.print(
        f"\n[bold]Project root:[/bold] "
        f"{PROJECT_ROOT}"
    )

    console.print(
        f"[bold]Chunks file:[/bold] "
        f"{chunks_path}"
    )

    console.print(
        f"[bold]Chroma directory:[/bold] "
        f"{settings.chroma_directory}"
    )

    console.print(
        f"[bold]Collection:[/bold] "
        f"{settings.chroma_collection_name}"
    )

    console.print(
        f"[bold]Embedding model:[/bold] "
        f"{settings.openai_embedding_model}"
    )

    console.print(
        f"[bold]Embedding dimensions:[/bold] "
        f"{settings.openai_embedding_dimensions}"
    )

    if not chunks_path.exists():
        console.print(
            "\n[bold red]Chunk file not found.[/bold red]"
        )

        console.print(
            "Run Milestone 4 first:"
        )

        console.print(
            "python scripts\\chunk_documents.py --limit 2"
        )

        raise typer.Exit(code=1)

    registry = VectorIndexRegistry(
        settings.vector_index_registry_path
    )

    indexer = ChromaChunkIndexer(
        chunks_jsonl_path=chunks_path,
        chroma_directory=settings.chroma_directory,
        collection_name=settings.chroma_collection_name,
        registry=registry,
        openai_api_key=settings.openai_api_key,
        embedding_model=settings.openai_embedding_model,
        embedding_dimensions=(
            settings.openai_embedding_dimensions
        ),
        batch_size=settings.openai_embedding_batch_size,
        max_retries=settings.openai_embedding_max_retries,
    )

    result = indexer.index(
        force=force,
        retry_failed=retry_failed,
        limit=limit,
        dry_run=dry_run,
    )

    title = (
        "Milestone 5 Vector Index Dry Run"
        if dry_run
        else "Milestone 5 Vector Index Result"
    )

    table = Table(title=title)

    table.add_column("Metric")
    table.add_column(
        "Value",
        justify="right",
    )

    table.add_row(
        "Selected chunks",
        f"{result.selected_chunks:,}",
    )

    table.add_row(
        "Successfully indexed",
        f"{result.successfully_indexed:,}",
    )

    table.add_row(
        "Failed chunks",
        f"{result.failed_chunks:,}",
    )

    table.add_row(
        "Skipped unchanged",
        f"{result.skipped_chunks:,}",
    )

    table.add_row(
        "Deleted stale chunks",
        f"{result.deleted_stale_chunks:,}",
    )

    table.add_row(
        "Chroma collection count",
        f"{result.collection_count:,}",
    )

    console.print()
    console.print(table)

    console.print(
        f"\nVector registry: "
        f"{settings.vector_index_registry_path}"
    )

    console.print(
        f"Persistent Chroma path: "
        f"{settings.chroma_directory}"
    )

    if dry_run:
        console.print(
            "\n[green]Dry run completed. "
            "No OpenAI embedding request was made.[/green]"
        )
    elif result.failed_chunks > 0:
        console.print(
            "\n[yellow]Some chunks failed. Retry with:[/yellow]"
        )

        console.print(
            "python scripts\\index_chunks.py --retry-failed"
        )
    else:
        console.print(
            "\n[bold green]Vector indexing completed."
            "[/bold green]"
        )


if __name__ == "__main__":
    app()