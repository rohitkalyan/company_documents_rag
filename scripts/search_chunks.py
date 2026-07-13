from __future__ import annotations

import sys
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_FILE)

SRC_DIRECTORY = PROJECT_ROOT / "src"

if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from company_rag.config.settings import settings  # noqa: E402
from company_rag.retrieval.semantic_search import (  # noqa: E402
    SemanticSearcher,
)


console = Console()
app = typer.Typer(add_completion=False)


@app.command()
def main(
    query: str = typer.Argument(
        ...,
        help="Natural-language search question.",
    ),
    top_k: int = typer.Option(
        None,
        "--top-k",
        min=1,
        max=50,
        help="Number of chunks to retrieve.",
    ),
    source_file: str | None = typer.Option(
        None,
        "--source-file",
        help=(
            "Optional exact source filename filter, "
            "such as invoice_11077.pdf."
        ),
    ),
) -> None:
    resolved_top_k = (
        top_k
        if top_k is not None
        else settings.semantic_search_top_k
    )

    searcher = SemanticSearcher(
        chroma_directory=settings.chroma_directory,
        collection_name=(
            settings.chroma_collection_name
        ),
        openai_api_key=settings.openai_api_key,
        embedding_model=(
            settings.openai_embedding_model
        ),
        embedding_dimensions=(
            settings.openai_embedding_dimensions
        ),
        max_retries=(
            settings.openai_embedding_max_retries
        ),
    )

    results = searcher.search(
        query=query,
        top_k=resolved_top_k,
        source_file=source_file,
    )

    summary = Table(
        title="Semantic Search Results"
    )

    summary.add_column("Rank", justify="right")
    summary.add_column("Similarity", justify="right")
    summary.add_column("File")
    summary.add_column("Pages")
    summary.add_column("Types")

    for result in results:
        summary.add_row(
            str(result.rank),
            f"{result.similarity:.4f}",
            result.source_file,
            str(result.page_numbers),
            ", ".join(result.content_types),
        )

    console.print()
    console.print(
        f"[bold]Query:[/bold] {query}"
    )
    console.print(summary)

    for result in results:
        title = (
            f"#{result.rank} | "
            f"{result.source_file} | "
            f"similarity={result.similarity:.4f}"
        )

        subtitle = (
            f"Pages: {result.page_numbers} | "
            f"Chunk: {result.chunk_index} | "
            f"Headings: {result.headings}"
        )

        console.print()
        console.print(
            Panel(
                result.document,
                title=title,
                subtitle=subtitle,
            )
        )


if __name__ == "__main__":
    app()