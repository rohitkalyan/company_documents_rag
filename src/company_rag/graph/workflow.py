from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from company_rag.config.settings import Settings
from company_rag.graph.nodes import RAGNodes
from company_rag.graph.state import RAGState
from company_rag.retrieval.semantic_search import (
    SemanticSearcher,
)


class CompanyRAGWorkflow:
    def __init__(
        self,
        settings: Settings,
    ) -> None:
        self.settings = settings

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

        self.nodes = RAGNodes(
            settings=settings,
            searcher=searcher,
        )

        self.checkpointer = InMemorySaver()
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(RAGState)

        builder.add_node(
            "normalize",
            self.nodes.normalize_question,
        )

        builder.add_node(
            "retrieve",
            self.nodes.retrieve,
        )

        builder.add_node(
            "grade",
            self.nodes.grade_context,
        )

        builder.add_node(
            "rewrite",
            self.nodes.rewrite_query,
        )

        builder.add_node(
            "build_context",
            self.nodes.build_context,
        )

        builder.add_node(
            "generate",
            self.nodes.generate_answer,
        )

        builder.add_node(
            "validate",
            self.nodes.validate_citations,
        )

        builder.add_node(
            "abstain",
            self.nodes.insufficient_evidence,
        )

        builder.add_node(
            "error",
            self.nodes.error_response,
        )

        builder.add_edge(
            START,
            "normalize",
        )

        builder.add_conditional_edges(
            "normalize",
            self.nodes.route_after_normalization,
            {
                "retrieve": "retrieve",
                "error": "error",
            },
        )

        builder.add_edge(
            "retrieve",
            "grade",
        )

        builder.add_conditional_edges(
            "grade",
            lambda state: (
                "generate"
                if state.get(
                    "context_is_sufficient",
                    False,
                )
                else "rewrite_or_abstain"
            ),
            {
                "generate": "build_context",
                "rewrite_or_abstain": (
                    "rewrite_decision"
                ),
            },
        )

        builder.add_node(
            "rewrite_decision",
            lambda state: {},
        )

        builder.add_conditional_edges(
            "rewrite_decision",
            self.nodes.should_rewrite_or_abstain,
            {
                "rewrite": "rewrite",
                "abstain": "abstain",
            },
        )

        builder.add_edge(
            "rewrite",
            "retrieve",
        )

        builder.add_edge(
            "build_context",
            "generate",
        )

        builder.add_conditional_edges(
            "generate",
            self.nodes.route_after_generation,
            {
                "validate": "validate",
                "error": "error",
            },
        )

        builder.add_edge(
            "validate",
            END,
        )

        builder.add_edge(
            "abstain",
            END,
        )

        builder.add_edge(
            "error",
            END,
        )

        return builder.compile(
            checkpointer=self.checkpointer
        )

    def ask(
        self,
        question: str,
        thread_id: str,
    ) -> RAGState:
        initial_state: RAGState = {
            "question": question,
            "original_question": question,
            "thread_id": thread_id,
            "retrieval_attempts": 0,
            "retrieved_chunks": [],
            "citations": [],
            "confidence": 0.0,
            "error_message": None,
        }

        result = self.graph.invoke(
            initial_state,
            config={
                "configurable": {
                    "thread_id": thread_id,
                },
                "tags": [
                    "company-documents-rag",
                    "milestone-7",
                ],
                "metadata": {
                    "thread_id": thread_id,
                },
            },
        )

        return result