from __future__ import annotations

import sys
import uuid
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"
SRC_DIRECTORY = PROJECT_ROOT / "src"

load_dotenv(dotenv_path=ENV_FILE)

if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))


from company_rag.config.settings import settings  # noqa: E402
from company_rag.graph.workflow import (  # noqa: E402
    CompanyRAGWorkflow,
)


console = Console()
app = typer.Typer(add_completion=False)


@app.command()
def main(
    question: str = typer.Argument(
        ...,
        help="Question to answer from indexed documents.",
    ),
    thread_id: str | None = typer.Option(
        None,
        "--thread-id",
        help=(
            "Conversation thread ID. Reuse the same ID "
            "for related questions in one running process."
        ),
    ),
    show_context: bool = typer.Option(
        False,
        "--show-context",
        help="Display the chunks used to answer.",
    ),
) -> None:
    resolved_thread_id = (
        thread_id or str(uuid.uuid4())
    )

    console.print(
        f"\n[bold]Thread:[/bold] {resolved_thread_id}"
    )

    console.print(
        f"[bold]Question:[/bold] {question}"
    )

    workflow = CompanyRAGWorkflow(
        settings=settings
    )

    result = workflow.ask(
        question=question,
        thread_id=resolved_thread_id,
    )

    console.print()
    console.print(
        Panel(
            result.get(
                "answer",
                "No answer generated.",
            ),
            title="Grounded Answer",
        )
    )

    confidence = float(
        result.get("confidence", 0.0)
    )

    console.print(
        f"[bold]Confidence:[/bold] "
        f"{confidence:.2f}"
    )

    citations = result.get("citations", [])

    if citations:
        citation_table = Table(
            title="Citations"
        )

        citation_table.add_column(
            "#",
            justify="right",
        )
        citation_table.add_column("File")
        citation_table.add_column("Pages")
        citation_table.add_column("Supporting claim")

        for index, citation in enumerate(
            citations,
            start=1,
        ):
            citation_table.add_row(
                str(index),
                str(
                    citation.get(
                        "source_file",
                        "",
                    )
                ),
                str(
                    citation.get(
                        "page_numbers",
                        [],
                    )
                ),
                str(
                    citation.get(
                        "claim",
                        "",
                    )
                ),
            )

        console.print()
        console.print(citation_table)
    else:
        console.print(
            "\n[yellow]No validated citations were "
            "returned.[/yellow]"
        )

    if show_context:
        chunks = result.get(
            "retrieved_chunks",
            [],
        )

        for chunk in chunks:
            console.print()
            console.print(
                Panel(
                    chunk["document"],
                    title=(
                        f"{chunk['source_file']} | "
                        f"pages {chunk['page_numbers']} | "
                        f"similarity "
                        f"{chunk['similarity']:.4f}"
                    ),
                    subtitle=chunk["chunk_id"],
                )
            )

    error_message = result.get(
        "error_message"
    )

    if error_message:
        console.print(
            f"\n[red]Internal error:[/red] "
            f"{error_message}"
        )


if __name__ == "__main__":
    app()