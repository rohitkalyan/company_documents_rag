from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import tiktoken
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.openai import (
    OpenAITokenizer,
)
from docling_core.types.doc.document import (
    DoclingDocument,
)

from company_rag.chunking.chunk_registry import (
    CHUNKING_VERSION,
    ChunkRegistry,
)
from company_rag.chunking.models import (
    DocumentChunkingResult,
    RetrievalChunk,
)


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


class DoclingStructureChunker:
    def __init__(
        self,
        output_directory: Path,
        registry: ChunkRegistry,
        tokenizer_encoding: str,
        max_tokens: int,
        merge_peers: bool,
        repeat_table_header: bool,
        omit_header_on_overflow: bool,
        minimum_characters: int,
    ) -> None:
        self.output_directory = (
            output_directory.resolve()
        )

        self.registry = registry

        self.documents_directory = (
            self.output_directory
            / "documents"
        )

        self.metadata_directory = (
            self.output_directory
            / "metadata"
        )

        self.documents_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.metadata_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.tokenizer_encoding = (
            tokenizer_encoding
        )

        self.max_tokens = max_tokens
        self.merge_peers = merge_peers

        self.repeat_table_header = (
            repeat_table_header
        )

        self.omit_header_on_overflow = (
            omit_header_on_overflow
        )

        self.minimum_characters = (
            minimum_characters
        )

        encoding = tiktoken.get_encoding(
            tokenizer_encoding
        )

        self.tokenizer = OpenAITokenizer(
            tokenizer=encoding,
            max_tokens=max_tokens,
        )

        self.chunker = HybridChunker(
            tokenizer=self.tokenizer,
            merge_peers=merge_peers,
            repeat_table_header=(
                repeat_table_header
            ),
            omit_header_on_overflow=(
                omit_header_on_overflow
            ),
        )

    def configuration_signature(
        self,
    ) -> str:
        configuration = {
            "tokenizer_encoding": (
                self.tokenizer_encoding
            ),
            "max_tokens": (
                self.max_tokens
            ),
            "merge_peers": (
                self.merge_peers
            ),
            "repeat_table_header": (
                self.repeat_table_header
            ),
            "omit_header_on_overflow": (
                self.omit_header_on_overflow
            ),
            "minimum_characters": (
                self.minimum_characters
            ),
            "chunking_version": (
                CHUNKING_VERSION
            ),
        }

        serialized = json.dumps(
            configuration,
            sort_keys=True,
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def safe_component(
        value: str,
    ) -> str:
        cleaned = re.sub(
            r'[<>:"/\\|?*\x00-\x1f]',
            "_",
            value,
        )

        cleaned = re.sub(
            r"\s+",
            "_",
            cleaned,
        ).strip("._")

        return cleaned or "document"

    def output_paths(
        self,
        source_relative_path: str,
    ) -> tuple[Path, Path]:
        relative_path = Path(
            source_relative_path
        )

        relative_parent = (
            relative_path.parent
        )

        safe_stem = self.safe_component(
            relative_path.stem
        )

        chunks_path = (
            self.documents_directory
            / relative_parent
            / f"{safe_stem}.chunks.jsonl"
        )

        summary_path = (
            self.metadata_directory
            / relative_parent
            / f"{safe_stem}.chunking.json"
        )

        chunks_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        summary_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        return (
            chunks_path.resolve(),
            summary_path.resolve(),
        )

    @staticmethod
    def normalize_strings(
        values: Any,
    ) -> list[str]:
        if values is None:
            return []

        if isinstance(values, str):
            normalized = values.strip()

            return (
                [normalized]
                if normalized
                else []
            )

        normalized_values: list[str] = []

        try:
            iterator = iter(values)
        except TypeError:
            normalized = str(
                values
            ).strip()

            return (
                [normalized]
                if normalized
                else []
            )

        for item in iterator:
            normalized = str(
                item
            ).strip()

            if (
                normalized
                and normalized
                not in normalized_values
            ):
                normalized_values.append(
                    normalized
                )

        return normalized_values

    @staticmethod
    def extract_metadata(
        chunk: Any,
    ) -> dict[str, list[Any]]:
        metadata = getattr(
            chunk,
            "meta",
            None,
        )

        headings = (
            DoclingStructureChunker
            .normalize_strings(
                getattr(
                    metadata,
                    "headings",
                    None,
                )
            )
        )

        captions = (
            DoclingStructureChunker
            .normalize_strings(
                getattr(
                    metadata,
                    "captions",
                    None,
                )
            )
        )

        page_numbers: list[int] = []
        content_types: list[str] = []
        doc_item_refs: list[str] = []

        doc_items = getattr(
            metadata,
            "doc_items",
            [],
        ) or []

        for item in doc_items:
            self_ref = getattr(
                item,
                "self_ref",
                None,
            )

            if self_ref:
                reference = str(
                    self_ref
                )

                if (
                    reference
                    not in doc_item_refs
                ):
                    doc_item_refs.append(
                        reference
                    )

            label = getattr(
                item,
                "label",
                None,
            )

            if label is not None:
                label_value = getattr(
                    label,
                    "value",
                    str(label),
                )

                label_text = str(
                    label_value
                )

                if (
                    label_text
                    not in content_types
                ):
                    content_types.append(
                        label_text
                    )

            provenance_items = getattr(
                item,
                "prov",
                [],
            ) or []

            for provenance in provenance_items:
                page_number = getattr(
                    provenance,
                    "page_no",
                    None,
                )

                if (
                    isinstance(
                        page_number,
                        int,
                    )
                    and page_number
                    not in page_numbers
                ):
                    page_numbers.append(
                        page_number
                    )

        return {
            "headings": headings,
            "captions": captions,
            "page_numbers": sorted(
                page_numbers
            ),
            "content_types": (
                content_types
            ),
            "doc_item_refs": (
                doc_item_refs
            ),
        }

    @staticmethod
    def create_chunk_id(
        document_id: str,
        chunk_index: int,
        embedding_text: str,
    ) -> str:
        identity = (
            f"{document_id}:"
            f"{chunk_index}:"
            f"{embedding_text}"
        )

        return hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def write_json(
        path: Path,
        payload: Any,
    ) -> None:
        temporary_path = path.with_suffix(
            path.suffix + ".tmp"
        )

        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file_handle:
            json.dump(
                payload,
                file_handle,
                indent=2,
                ensure_ascii=False,
                default=str,
            )

        temporary_path.replace(
            path
        )

    @staticmethod
    def write_jsonl(
        path: Path,
        chunks: list[RetrievalChunk],
    ) -> None:
        temporary_path = path.with_suffix(
            path.suffix + ".tmp"
        )

        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file_handle:
            for chunk in chunks:
                json.dump(
                    chunk.to_dict(),
                    file_handle,
                    ensure_ascii=False,
                    default=str,
                )

                file_handle.write("\n")

        temporary_path.replace(
            path
        )

    def mark_processing(
        self,
        source_record: dict[str, Any],
        configuration_signature: str,
    ) -> DocumentChunkingResult:
        document_id = source_record[
            "document_id"
        ]

        existing = self.registry.get(
            document_id
        )

        attempts = (
            existing.attempts + 1
            if existing
            else 1
        )

        processing_record = (
            DocumentChunkingResult(
                document_id=document_id,
                source_file=source_record[
                    "file_name"
                ],
                source_relative_path=(
                    source_record[
                        "relative_path"
                    ]
                ),
                source_sha256=source_record[
                    "source_sha256"
                ],
                docling_json_path=(
                    source_record[
                        "json_path"
                    ]
                ),
                status="processing",
                error_message=None,
                attempts=attempts,
                chunk_count=0,
                table_chunk_count=0,
                chunks_with_page_numbers=0,
                minimum_tokens=0,
                maximum_tokens=0,
                average_tokens=0.0,
                total_tokens=0,
                started_at=utc_now(),
                completed_at=None,
                processing_seconds=None,
                chunks_jsonl_path=None,
                summary_json_path=None,
                configuration_signature=(
                    configuration_signature
                ),
                chunking_version=(
                    CHUNKING_VERSION
                ),
            )
        )

        self.registry.upsert(
            processing_record
        )

        self.registry.save()

        return processing_record

    def process_document(
        self,
        source_record: dict[str, Any],
    ) -> DocumentChunkingResult:
        configuration_signature = (
            self.configuration_signature()
        )

        processing_record = (
            self.mark_processing(
                source_record=source_record,
                configuration_signature=(
                    configuration_signature
                ),
            )
        )

        started = time.perf_counter()

        document_id = source_record[
            "document_id"
        ]

        json_path = Path(
            source_record[
                "json_path"
            ]
        ).resolve()

        try:
            if not json_path.exists():
                raise FileNotFoundError(
                    "Docling JSON does not exist: "
                    f"{json_path}"
                )

            docling_document = (
                DoclingDocument
                .load_from_json(
                    json_path
                )
            )

            generated_chunks: list[
                RetrievalChunk
            ] = []

            chunk_iterator = (
                self.chunker.chunk(
                    dl_doc=docling_document
                )
            )

            generated_index = 0

            for chunk in chunk_iterator:
                raw_text = (
                    getattr(
                        chunk,
                        "text",
                        "",
                    )
                    or ""
                ).strip()

                embedding_text = (
                    self.chunker.contextualize(
                        chunk=chunk
                    )
                    or ""
                ).strip()

                if (
                    len(embedding_text)
                    < self.minimum_characters
                ):
                    continue

                metadata = (
                    self.extract_metadata(
                        chunk
                    )
                )

                raw_token_count = (
                    self.tokenizer
                    .count_tokens(
                        text=raw_text
                    )
                )

                token_count = (
                    self.tokenizer
                    .count_tokens(
                        text=embedding_text
                    )
                )

                retrieval_chunk = (
                    RetrievalChunk(
                        chunk_id=(
                            self.create_chunk_id(
                                document_id=(
                                    document_id
                                ),
                                chunk_index=(
                                    generated_index
                                ),
                                embedding_text=(
                                    embedding_text
                                ),
                            )
                        ),
                        document_id=(
                            document_id
                        ),
                        chunk_index=(
                            generated_index
                        ),
                        source_file=(
                            source_record[
                                "file_name"
                            ]
                        ),
                        source_absolute_path=(
                            source_record[
                                "absolute_path"
                            ]
                        ),
                        source_relative_path=(
                            source_record[
                                "relative_path"
                            ]
                        ),
                        source_sha256=(
                            source_record[
                                "source_sha256"
                            ]
                        ),
                        page_numbers=(
                            metadata[
                                "page_numbers"
                            ]
                        ),
                        headings=(
                            metadata[
                                "headings"
                            ]
                        ),
                        captions=(
                            metadata[
                                "captions"
                            ]
                        ),
                        content_types=(
                            metadata[
                                "content_types"
                            ]
                        ),
                        doc_item_refs=(
                            metadata[
                                "doc_item_refs"
                            ]
                        ),
                        raw_text=raw_text,
                        embedding_text=(
                            embedding_text
                        ),
                        token_count=(
                            token_count
                        ),
                        raw_token_count=(
                            raw_token_count
                        ),
                        character_count=len(
                            embedding_text
                        ),
                        word_count=len(
                            embedding_text.split()
                        ),
                        chunking_version=(
                            CHUNKING_VERSION
                        ),
                        tokenizer_encoding=(
                            self.tokenizer_encoding
                        ),
                        max_tokens=(
                            self.max_tokens
                        ),
                    )
                )

                generated_chunks.append(
                    retrieval_chunk
                )

                generated_index += 1

            if not generated_chunks:
                raise ValueError(
                    "Docling produced no usable chunks."
                )

            chunks_path, summary_path = (
                self.output_paths(
                    source_record[
                        "relative_path"
                    ]
                )
            )

            token_counts = [
                chunk.token_count
                for chunk in generated_chunks
            ]

            table_chunk_count = sum(
                any(
                    str(
                        content_type
                    ).lower()
                    == "table"
                    for content_type
                    in chunk.content_types
                )
                for chunk in generated_chunks
            )

            chunks_with_pages = sum(
                bool(
                    chunk.page_numbers
                )
                for chunk in generated_chunks
            )

            elapsed = round(
                time.perf_counter()
                - started,
                3,
            )

            result = (
                DocumentChunkingResult(
                    document_id=(
                        document_id
                    ),
                    source_file=(
                        source_record[
                            "file_name"
                        ]
                    ),
                    source_relative_path=(
                        source_record[
                            "relative_path"
                        ]
                    ),
                    source_sha256=(
                        source_record[
                            "source_sha256"
                        ]
                    ),
                    docling_json_path=str(
                        json_path
                    ),
                    status="success",
                    error_message=None,
                    attempts=(
                        processing_record
                        .attempts
                    ),
                    chunk_count=len(
                        generated_chunks
                    ),
                    table_chunk_count=(
                        table_chunk_count
                    ),
                    chunks_with_page_numbers=(
                        chunks_with_pages
                    ),
                    minimum_tokens=min(
                        token_counts
                    ),
                    maximum_tokens=max(
                        token_counts
                    ),
                    average_tokens=round(
                        sum(token_counts)
                        / len(token_counts),
                        2,
                    ),
                    total_tokens=sum(
                        token_counts
                    ),
                    started_at=(
                        processing_record
                        .started_at
                    ),
                    completed_at=utc_now(),
                    processing_seconds=(
                        elapsed
                    ),
                    chunks_jsonl_path=str(
                        chunks_path
                    ),
                    summary_json_path=str(
                        summary_path
                    ),
                    configuration_signature=(
                        configuration_signature
                    ),
                    chunking_version=(
                        CHUNKING_VERSION
                    ),
                )
            )

            self.write_jsonl(
                chunks_path,
                generated_chunks,
            )

            self.write_json(
                summary_path,
                {
                    "document": (
                        result.to_dict()
                    ),
                    "configuration": {
                        "tokenizer_encoding": (
                            self.tokenizer_encoding
                        ),
                        "max_tokens": (
                            self.max_tokens
                        ),
                        "merge_peers": (
                            self.merge_peers
                        ),
                        "repeat_table_header": (
                            self.repeat_table_header
                        ),
                        "omit_header_on_overflow": (
                            self.omit_header_on_overflow
                        ),
                        "minimum_characters": (
                            self.minimum_characters
                        ),
                    },
                    "chunk_ids": [
                        chunk.chunk_id
                        for chunk
                        in generated_chunks
                    ],
                },
            )

            self.registry.upsert(
                result
            )

            self.registry.save()

            return result

        except Exception as exc:
            elapsed = round(
                time.perf_counter()
                - started,
                3,
            )

            failed_result = (
                DocumentChunkingResult(
                    document_id=(
                        document_id
                    ),
                    source_file=(
                        source_record[
                            "file_name"
                        ]
                    ),
                    source_relative_path=(
                        source_record[
                            "relative_path"
                        ]
                    ),
                    source_sha256=(
                        source_record[
                            "source_sha256"
                        ]
                    ),
                    docling_json_path=str(
                        json_path
                    ),
                    status="failed",
                    error_message=(
                        f"{type(exc).__name__}: "
                        f"{exc}"
                    ),
                    attempts=(
                        processing_record
                        .attempts
                    ),
                    chunk_count=0,
                    table_chunk_count=0,
                    chunks_with_page_numbers=0,
                    minimum_tokens=0,
                    maximum_tokens=0,
                    average_tokens=0.0,
                    total_tokens=0,
                    started_at=(
                        processing_record
                        .started_at
                    ),
                    completed_at=utc_now(),
                    processing_seconds=(
                        elapsed
                    ),
                    chunks_jsonl_path=None,
                    summary_json_path=None,
                    configuration_signature=(
                        configuration_signature
                    ),
                    chunking_version=(
                        CHUNKING_VERSION
                    ),
                )
            )

            self.registry.upsert(
                failed_result
            )

            self.registry.save()

            return failed_result