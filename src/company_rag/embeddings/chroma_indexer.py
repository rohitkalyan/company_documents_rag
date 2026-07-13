from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import chromadb
from chromadb.api.models.Collection import Collection
from langchain_openai import OpenAIEmbeddings

from company_rag.embeddings.models import (
    IndexRunResult,
    VectorIndexRecord,
)
from company_rag.embeddings.vector_registry import (
    VectorIndexRegistry,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def batched(
    values: list[dict[str, Any]],
    batch_size: int,
) -> Iterator[list[dict[str, Any]]]:
    for start in range(0, len(values), batch_size):
        yield values[start : start + batch_size]


class ChromaChunkIndexer:
    def __init__(
        self,
        chunks_jsonl_path: Path,
        chroma_directory: Path,
        collection_name: str,
        registry: VectorIndexRegistry,
        openai_api_key: str,
        embedding_model: str,
        embedding_dimensions: int,
        batch_size: int,
        max_retries: int,
    ) -> None:
        self.chunks_jsonl_path = (
            chunks_jsonl_path.resolve()
        )

        self.chroma_directory = (
            chroma_directory.resolve()
        )

        self.chroma_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.collection_name = collection_name
        self.registry = registry

        self.embedding_model = embedding_model
        self.embedding_dimensions = (
            embedding_dimensions
        )

        self.batch_size = batch_size
        self.max_retries = max_retries

        self.embeddings = OpenAIEmbeddings(
            api_key=openai_api_key,
            model=embedding_model,
            dimensions=embedding_dimensions,
            max_retries=max_retries,
            chunk_size=batch_size,
        )

        self.client = chromadb.PersistentClient(
            path=str(self.chroma_directory)
        )

        self.collection: Collection = (
            self.client.get_or_create_collection(
                name=collection_name,
                metadata={
                    "description": (
                        "Docling company document chunks"
                    ),
                    "embedding_model": embedding_model,
                    "embedding_dimensions": (
                        embedding_dimensions
                    ),
                    "hnsw:space": "cosine",
                },
            )
        )

    def embedding_signature(self) -> str:
        payload = {
            "provider": "openai",
            "model": self.embedding_model,
            "dimensions": self.embedding_dimensions,
        }

        return hashlib.sha256(
            json.dumps(
                payload,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

    @staticmethod
    def content_hash(chunk: dict[str, Any]) -> str:
        return hashlib.sha256(
            chunk["embedding_text"].encode("utf-8")
        ).hexdigest()

    def load_chunks(self) -> list[dict[str, Any]]:
        if not self.chunks_jsonl_path.exists():
            raise FileNotFoundError(
                "Combined chunk file was not found: "
                f"{self.chunks_jsonl_path}"
            )

        chunks: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        with self.chunks_jsonl_path.open(
            "r",
            encoding="utf-8",
        ) as file_handle:
            for line_number, line in enumerate(
                file_handle,
                start=1,
            ):
                stripped = line.strip()

                if not stripped:
                    continue

                try:
                    chunk = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        "Invalid JSON at "
                        f"{self.chunks_jsonl_path}:"
                        f"{line_number}: {exc}"
                    ) from exc

                chunk_id = chunk.get("chunk_id")
                embedding_text = chunk.get(
                    "embedding_text"
                )

                if not chunk_id:
                    raise ValueError(
                        f"Chunk at line {line_number} "
                        "does not contain chunk_id."
                    )

                if not embedding_text:
                    raise ValueError(
                        f"Chunk {chunk_id} does not "
                        "contain embedding_text."
                    )

                if chunk_id in seen_ids:
                    raise ValueError(
                        f"Duplicate chunk_id found: "
                        f"{chunk_id}"
                    )

                seen_ids.add(chunk_id)
                chunks.append(chunk)

        return chunks

    @staticmethod
    def chroma_metadata(
        chunk: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Chroma metadata values must be scalar values.

        Lists are stored as JSON strings.
        """

        return {
            "document_id": chunk["document_id"],
            "chunk_index": int(
                chunk["chunk_index"]
            ),
            "source_file": chunk["source_file"],
            "source_relative_path": chunk[
                "source_relative_path"
            ],
            "source_absolute_path": chunk[
                "source_absolute_path"
            ],
            "source_sha256": chunk["source_sha256"],
            "page_numbers_json": json.dumps(
                chunk.get("page_numbers", [])
            ),
            "headings_json": json.dumps(
                chunk.get("headings", []),
                ensure_ascii=False,
            ),
            "captions_json": json.dumps(
                chunk.get("captions", []),
                ensure_ascii=False,
            ),
            "content_types_json": json.dumps(
                chunk.get("content_types", []),
                ensure_ascii=False,
            ),
            "doc_item_refs_json": json.dumps(
                chunk.get("doc_item_refs", []),
                ensure_ascii=False,
            ),
            "token_count": int(
                chunk.get("token_count", 0)
            ),
            "character_count": int(
                chunk.get("character_count", 0)
            ),
            "chunking_version": chunk.get(
                "chunking_version",
                "",
            ),
        }

    def needs_indexing(
        self,
        chunk: dict[str, Any],
        force: bool,
        retry_failed: bool,
    ) -> tuple[bool, str]:
        if force:
            return True, "force_requested"

        chunk_id = chunk["chunk_id"]
        existing = self.registry.get(chunk_id)

        if existing is None:
            return True, "new_chunk"

        current_content_hash = self.content_hash(chunk)
        current_signature = self.embedding_signature()

        if existing.content_hash != current_content_hash:
            return True, "content_changed"

        if (
            existing.embedding_signature
            != current_signature
        ):
            return True, "embedding_configuration_changed"

        if existing.status == "failed":
            if retry_failed:
                return True, "retry_failed_requested"

            return False, "previously_failed"

        if existing.status == "success":
            return False, "unchanged"

        return True, "unknown_state"

    def remove_stale_chunks(
        self,
        current_chunk_ids: set[str],
    ) -> int:
        registered_ids = self.registry.all_chunk_ids()

        stale_ids = sorted(
            registered_ids - current_chunk_ids
        )

        if not stale_ids:
            return 0

        for batch_start in range(
            0,
            len(stale_ids),
            500,
        ):
            batch_ids = stale_ids[
                batch_start : batch_start + 500
            ]

            self.collection.delete(ids=batch_ids)

            for chunk_id in batch_ids:
                self.registry.remove(chunk_id)

            self.registry.save()

        return len(stale_ids)

    def index(
        self,
        force: bool = False,
        retry_failed: bool = False,
        limit: int | None = None,
        dry_run: bool = False,
    ) -> IndexRunResult:
        chunks = self.load_chunks()

        current_chunk_ids = {
            chunk["chunk_id"]
            for chunk in chunks
        }

        stale_count = 0

        if not dry_run:
            stale_count = self.remove_stale_chunks(
                current_chunk_ids
            )

        selected: list[dict[str, Any]] = []
        skipped = 0

        for chunk in chunks:
            should_index, _ = self.needs_indexing(
                chunk=chunk,
                force=force,
                retry_failed=retry_failed,
            )

            if should_index:
                selected.append(chunk)
            else:
                skipped += 1

        if limit is not None:
            selected = selected[:limit]

        if dry_run:
            return IndexRunResult(
                selected_chunks=len(selected),
                successfully_indexed=0,
                failed_chunks=0,
                skipped_chunks=skipped,
                deleted_stale_chunks=0,
                collection_count=self.collection.count(),
            )

        successful = 0
        failed = 0
        embedding_signature = (
            self.embedding_signature()
        )

        for batch in batched(
            selected,
            self.batch_size,
        ):
            texts = [
                chunk["embedding_text"]
                for chunk in batch
            ]

            try:
                vectors = self.embeddings.embed_documents(
                    texts
                )

                ids = [
                    chunk["chunk_id"]
                    for chunk in batch
                ]

                documents = texts

                metadatas = [
                    self.chroma_metadata(chunk)
                    for chunk in batch
                ]

                self.collection.upsert(
                    ids=ids,
                    embeddings=vectors,
                    documents=documents,
                    metadatas=metadatas,
                )

                now = utc_now()

                for chunk in batch:
                    existing = self.registry.get(
                        chunk["chunk_id"]
                    )

                    self.registry.upsert(
                        VectorIndexRecord(
                            chunk_id=chunk["chunk_id"],
                            document_id=chunk[
                                "document_id"
                            ],
                            source_sha256=chunk[
                                "source_sha256"
                            ],
                            content_hash=(
                                self.content_hash(chunk)
                            ),
                            embedding_model=(
                                self.embedding_model
                            ),
                            embedding_dimensions=(
                                self.embedding_dimensions
                            ),
                            embedding_signature=(
                                embedding_signature
                            ),
                            status="success",
                            attempts=(
                                existing.attempts + 1
                                if existing
                                else 1
                            ),
                            error_message=None,
                            indexed_at=(
                                existing.indexed_at
                                if existing
                                and existing.indexed_at
                                else now
                            ),
                            updated_at=now,
                            source_file=chunk[
                                "source_file"
                            ],
                            source_relative_path=chunk[
                                "source_relative_path"
                            ],
                            chunk_index=int(
                                chunk["chunk_index"]
                            ),
                        )
                    )

                self.registry.save()
                successful += len(batch)

            except Exception as exc:
                failed += len(batch)
                now = utc_now()

                for chunk in batch:
                    existing = self.registry.get(
                        chunk["chunk_id"]
                    )

                    self.registry.upsert(
                        VectorIndexRecord(
                            chunk_id=chunk["chunk_id"],
                            document_id=chunk[
                                "document_id"
                            ],
                            source_sha256=chunk[
                                "source_sha256"
                            ],
                            content_hash=(
                                self.content_hash(chunk)
                            ),
                            embedding_model=(
                                self.embedding_model
                            ),
                            embedding_dimensions=(
                                self.embedding_dimensions
                            ),
                            embedding_signature=(
                                embedding_signature
                            ),
                            status="failed",
                            attempts=(
                                existing.attempts + 1
                                if existing
                                else 1
                            ),
                            error_message=(
                                f"{type(exc).__name__}: "
                                f"{exc}"
                            ),
                            indexed_at=(
                                existing.indexed_at
                                if existing
                                else None
                            ),
                            updated_at=now,
                            source_file=chunk[
                                "source_file"
                            ],
                            source_relative_path=chunk[
                                "source_relative_path"
                            ],
                            chunk_index=int(
                                chunk["chunk_index"]
                            ),
                        )
                    )

                self.registry.save()

                # Avoid immediately hammering the API again.
                time.sleep(2)

        return IndexRunResult(
            selected_chunks=len(selected),
            successfully_indexed=successful,
            failed_chunks=failed,
            skipped_chunks=skipped,
            deleted_stale_chunks=stale_count,
            collection_count=self.collection.count(),
        )