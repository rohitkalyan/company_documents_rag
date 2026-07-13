from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from company_rag.config.settings import Settings
from company_rag.generation.prompts import (
    QUERY_REWRITE_PROMPT,
    RAG_SYSTEM_PROMPT,
)
from company_rag.graph.models import GroundedAnswer
from company_rag.graph.state import RAGState
from company_rag.retrieval.semantic_search import (
    SemanticSearcher,
)


class RAGNodes:
    def __init__(
        self,
        settings: Settings,
        searcher: SemanticSearcher,
    ) -> None:
        self.settings = settings
        self.searcher = searcher

        self.llm = ChatOpenAI(
            api_key=settings.openai_api_key,
            model=settings.openai_chat_model,
            temperature=settings.openai_chat_temperature,
            max_retries=settings.openai_chat_max_retries,
        )

        self.structured_llm = self.llm.with_structured_output(
            GroundedAnswer
        )

    def normalize_question(
        self,
        state: RAGState,
    ) -> dict[str, Any]:
        question = state.get("question", "").strip()

        if not question:
            return {
                "error_message": "Question cannot be empty.",
                "route": "error",
            }

        return {
            "question": question,
            "original_question": state.get(
                "original_question",
                question,
            ),
            "retrieval_attempts": state.get(
                "retrieval_attempts",
                0,
            ),
            "error_message": None,
            "route": "retrieve",
        }

    def retrieve(
        self,
        state: RAGState,
    ) -> dict[str, Any]:
        question = (
            state.get("rewritten_question")
            or state["question"]
        )

        try:
            results = self.searcher.search(
                query=question,
                top_k=self.settings.rag_retrieval_top_k,
            )

            chunks = [
                result.to_dict()
                for result in results
            ]

            similarities = [
                float(chunk["similarity"])
                for chunk in chunks
            ]

            return {
                "retrieved_chunks": chunks,
                "retrieval_attempts": (
                    state.get("retrieval_attempts", 0)
                    + 1
                ),
                "best_similarity": (
                    max(similarities)
                    if similarities
                    else -1.0
                ),
                "average_similarity": (
                    sum(similarities) / len(similarities)
                    if similarities
                    else -1.0
                ),
                "error_message": None,
            }

        except Exception as exc:
            return {
                "retrieved_chunks": [],
                "best_similarity": -1.0,
                "average_similarity": -1.0,
                "error_message": (
                    f"{type(exc).__name__}: {exc}"
                ),
            }

    def grade_context(
        self,
        state: RAGState,
    ) -> dict[str, Any]:
        chunks = state.get("retrieved_chunks", [])

        if not chunks:
            return {
                "context_is_sufficient": False,
                "route": "rewrite_or_abstain",
            }

        relevant_chunks = [
            chunk
            for chunk in chunks
            if float(chunk["similarity"])
            >= self.settings.rag_minimum_similarity
        ]

        sufficient = bool(relevant_chunks)

        return {
            "retrieved_chunks": relevant_chunks,
            "context_is_sufficient": sufficient,
            "route": (
                "generate"
                if sufficient
                else "rewrite_or_abstain"
            ),
        }

    def rewrite_query(
        self,
        state: RAGState,
    ) -> dict[str, Any]:
        prompt = QUERY_REWRITE_PROMPT.format(
            question=state["original_question"]
        )

        response = self.llm.invoke(
            [HumanMessage(content=prompt)]
        )

        rewritten = str(response.content).strip()

        if not rewritten:
            rewritten = state["original_question"]

        return {
            "question": rewritten,
            "rewritten_question": rewritten,
            "route": "retrieve",
        }

    def build_context(
        self,
        state: RAGState,
    ) -> dict[str, Any]:
        chunks = state.get(
            "retrieved_chunks",
            [],
        )[: self.settings.rag_final_context_limit]

        context_parts: list[str] = []
        characters_used = 0

        for chunk in chunks:
            block = (
                "\n--- DOCUMENT CHUNK ---\n"
                f"CHUNK_ID: {chunk['chunk_id']}\n"
                f"SOURCE_FILE: {chunk['source_file']}\n"
                f"SOURCE_PATH: "
                f"{chunk['source_relative_path']}\n"
                f"PAGES: {chunk['page_numbers']}\n"
                f"HEADINGS: {chunk['headings']}\n"
                f"CONTENT_TYPES: "
                f"{chunk['content_types']}\n"
                f"SIMILARITY: {chunk['similarity']}\n"
                "CONTENT:\n"
                f"{chunk['document']}\n"
            )

            remaining = (
                self.settings.rag_max_context_characters
                - characters_used
            )

            if remaining <= 0:
                break

            if len(block) > remaining:
                block = block[:remaining]

            context_parts.append(block)
            characters_used += len(block)

        return {
            "context_text": "".join(context_parts)
        }

    def generate_answer(
        self,
        state: RAGState,
    ) -> dict[str, Any]:
        question = state["original_question"]
        context = state.get("context_text", "")

        user_prompt = f"""
USER QUESTION:
{question}

DOCUMENT CONTEXT:
{context}
"""

        try:
            result = self.structured_llm.invoke(
                [
                    SystemMessage(
                        content=RAG_SYSTEM_PROMPT
                    ),
                    HumanMessage(
                        content=user_prompt
                    ),
                ]
            )

            answer = result.answer.strip()

            citations = [
                citation.model_dump()
                for citation in result.citations
            ]

            if result.insufficient_evidence:
                answer = (
                    answer
                    or "The indexed documents do not contain "
                    "enough evidence to answer this question."
                )

            return {
                "answer": answer,
                "citations": citations,
                "confidence": result.confidence,
                "route": "validate",
                "error_message": None,
            }

        except Exception as exc:
            return {
                "answer": (
                    "The answer could not be generated because "
                    "the language-model request failed."
                ),
                "citations": [],
                "confidence": 0.0,
                "route": "error",
                "error_message": (
                    f"{type(exc).__name__}: {exc}"
                ),
            }

    def validate_citations(
        self,
        state: RAGState,
    ) -> dict[str, Any]:
        valid_chunk_ids = {
            chunk["chunk_id"]
            for chunk in state.get(
                "retrieved_chunks",
                [],
            )
        }

        valid_citations = [
            citation
            for citation in state.get(
                "citations",
                [],
            )
            if citation.get("chunk_id")
            in valid_chunk_ids
        ]

        answer = state.get("answer", "").strip()

        if not answer:
            answer = (
                "The indexed documents do not contain "
                "enough evidence to answer this question."
            )

        if not valid_citations:
            return {
                "answer": answer,
                "citations": [],
                "confidence": min(
                    state.get("confidence", 0.0),
                    0.35,
                ),
                "route": "complete",
            }

        return {
            "citations": valid_citations,
            "route": "complete",
        }

    def insufficient_evidence(
        self,
        state: RAGState,
    ) -> dict[str, Any]:
        return {
            "answer": (
                "I could not find sufficient evidence in the "
                "indexed documents to answer this question. "
                "Try including an invoice number, order number, "
                "company name, date, product, or exact document term."
            ),
            "citations": [],
            "confidence": 0.0,
            "route": "complete",
        }

    def error_response(
        self,
        state: RAGState,
    ) -> dict[str, Any]:
        return {
            "answer": (
                "The RAG workflow encountered an error and "
                "could not answer the question."
            ),
            "citations": [],
            "confidence": 0.0,
            "route": "complete",
        }

    def should_rewrite_or_abstain(
        self,
        state: RAGState,
    ) -> str:
        attempts = state.get(
            "retrieval_attempts",
            0,
        )

        if (
            attempts
            <= self.settings.rag_max_rewrite_attempts
        ):
            return "rewrite"

        return "abstain"

    @staticmethod
    def route_after_normalization(
        state: RAGState,
    ) -> str:
        if state.get("error_message"):
            return "error"

        return "retrieve"

    @staticmethod
    def route_after_generation(
        state: RAGState,
    ) -> str:
        if state.get("error_message"):
            return "error"

        return "validate"