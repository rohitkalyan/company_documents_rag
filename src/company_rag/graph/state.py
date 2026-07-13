from __future__ import annotations

from typing import Any, TypedDict


class RAGState(TypedDict, total=False):
    """
    Shared state passed between LangGraph nodes.
    """

    question: str
    original_question: str
    rewritten_question: str

    thread_id: str

    retrieved_chunks: list[dict[str, Any]]
    context_text: str

    retrieval_attempts: int
    best_similarity: float
    average_similarity: float
    context_is_sufficient: bool

    answer: str
    citations: list[dict[str, Any]]
    confidence: float

    route: str
    error_message: str | None