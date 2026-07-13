from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import chromadb
from langchain_openai import OpenAIEmbeddings


@dataclass
class SearchResult:
    rank: int
    chunk_id: str
    distance: float
    similarity: float

    document: str
    source_file: str
    source_relative_path: str
    chunk_index: int

    page_numbers: list[int]
    headings: list[str]
    content_types: list[str]
    token_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SemanticSearcher:
    def __init__(
        self,
        chroma_directory: Path,
        collection_name: str,
        openai_api_key: str,
        embedding_model: str,
        embedding_dimensions: int,
        max_retries: int,
    ) -> None:
        self.client = chromadb.PersistentClient(
            path=str(chroma_directory.resolve())
        )

        self.collection = self.client.get_collection(
            name=collection_name
        )

        self.embeddings = OpenAIEmbeddings(
            api_key=openai_api_key,
            model=embedding_model,
            dimensions=embedding_dimensions,
            max_retries=max_retries,
        )

    @staticmethod
    def parse_json_list(
        metadata: dict[str, Any],
        key: str,
    ) -> list[Any]:
        raw_value = metadata.get(key, "[]")

        if raw_value in (None, ""):
            return []

        try:
            parsed = json.loads(str(raw_value))
            return parsed if isinstance(parsed, list) else []
        except (json.JSONDecodeError, TypeError):
            return []

    def search(
        self,
        query: str,
        top_k: int,
        source_file: str | None = None,
    ) -> list[SearchResult]:
        cleaned_query = query.strip()

        if not cleaned_query:
            raise ValueError("Search query cannot be empty.")

        query_vector = self.embeddings.embed_query(
            cleaned_query
        )

        arguments: dict[str, Any] = {
            "query_embeddings": [query_vector],
            "n_results": top_k,
            "include": [
                "documents",
                "metadatas",
                "distances",
            ],
        }

        if source_file:
            arguments["where"] = {
                "source_file": source_file
            }

        response = self.collection.query(**arguments)

        ids = response.get("ids", [[]])[0]
        documents = response.get("documents", [[]])[0]
        metadatas = response.get("metadatas", [[]])[0]
        distances = response.get("distances", [[]])[0]

        results: list[SearchResult] = []

        for position, chunk_id in enumerate(ids):
            metadata = metadatas[position] or {}
            distance = float(distances[position])
            similarity = 1.0 - distance

            results.append(
                SearchResult(
                    rank=position + 1,
                    chunk_id=str(chunk_id),
                    distance=round(distance, 6),
                    similarity=round(similarity, 6),
                    document=str(documents[position]),
                    source_file=str(
                        metadata.get("source_file", "")
                    ),
                    source_relative_path=str(
                        metadata.get(
                            "source_relative_path",
                            "",
                        )
                    ),
                    chunk_index=int(
                        metadata.get("chunk_index", 0)
                    ),
                    page_numbers=self.parse_json_list(
                        metadata,
                        "page_numbers_json",
                    ),
                    headings=self.parse_json_list(
                        metadata,
                        "headings_json",
                    ),
                    content_types=self.parse_json_list(
                        metadata,
                        "content_types_json",
                    ),
                    token_count=int(
                        metadata.get("token_count", 0)
                    ),
                )
            )

        return results