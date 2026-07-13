from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from company_rag.chunking.models import DocumentChunkingResult


CHUNKING_VERSION = "milestone-4-v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ChunkRegistry:
    def __init__(self, registry_path: Path) -> None:
        self.registry_path = registry_path.resolve()

        self.registry_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.created_at = utc_now()
        self.updated_at = utc_now()

        self._records: dict[
            str,
            DocumentChunkingResult,
        ] = {}

        self.load()

    def load(self) -> None:
        if not self.registry_path.exists():
            return

        try:
            with self.registry_path.open(
                "r",
                encoding="utf-8",
            ) as file_handle:
                payload = json.load(file_handle)

            self.created_at = payload.get(
                "created_at",
                self.created_at,
            )

            self.updated_at = payload.get(
                "updated_at",
                self.updated_at,
            )

            records = payload.get(
                "documents",
                {},
            )

            self._records = {
                document_id: DocumentChunkingResult.from_dict(
                    record
                )
                for document_id, record in records.items()
            }

        except Exception as exc:
            timestamp = int(
                datetime.now(timezone.utc).timestamp()
            )

            backup_path = self.registry_path.with_name(
                f"{self.registry_path.stem}"
                f".corrupted.{timestamp}.json"
            )

            self.registry_path.replace(backup_path)

            raise RuntimeError(
                "Chunk registry was invalid and was moved to "
                f"{backup_path}. Error: {exc}"
            ) from exc

    def save(self) -> None:
        self.updated_at = utc_now()

        payload: dict[str, Any] = {
            "registry_version": 1,
            "chunking_version": CHUNKING_VERSION,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "document_count": len(self._records),
            "documents": {
                document_id: record.to_dict()
                for document_id, record
                in self._records.items()
            },
        }

        temporary_path = self.registry_path.with_suffix(
            ".tmp"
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
            )

            file_handle.flush()
            os.fsync(file_handle.fileno())

        temporary_path.replace(
            self.registry_path
        )

    def get(
        self,
        document_id: str,
    ) -> DocumentChunkingResult | None:
        return self._records.get(
            document_id
        )

    def upsert(
        self,
        record: DocumentChunkingResult,
    ) -> None:
        self._records[
            record.document_id
        ] = record

    def remove(
        self,
        document_id: str,
    ) -> None:
        self._records.pop(
            document_id,
            None,
        )

    def all_records(
        self,
    ) -> list[DocumentChunkingResult]:
        return list(
            self._records.values()
        )

    def should_process(
        self,
        document_id: str,
        source_sha256: str,
        configuration_signature: str,
        force: bool,
        retry_failed: bool,
    ) -> tuple[bool, str]:
        if force:
            return True, "force_requested"

        existing = self.get(
            document_id
        )

        if existing is None:
            return True, "new_document"

        if (
            existing.source_sha256
            != source_sha256
        ):
            return True, "source_changed"

        if (
            existing.configuration_signature
            != configuration_signature
        ):
            return (
                True,
                "chunk_configuration_changed",
            )

        if (
            existing.chunking_version
            != CHUNKING_VERSION
        ):
            return (
                True,
                "chunking_version_changed",
            )

        if existing.status == "processing":
            return (
                True,
                "resume_interrupted",
            )

        if existing.status == "failed":
            if retry_failed:
                return (
                    True,
                    "retry_failed_requested",
                )

            return (
                False,
                "previously_failed",
            )

        if existing.status == "success":
            required_paths = [
                existing.chunks_jsonl_path,
                existing.summary_json_path,
            ]

            all_outputs_exist = all(
                path
                and Path(path).exists()
                for path in required_paths
            )

            if not all_outputs_exist:
                return (
                    True,
                    "chunk_output_missing",
                )

            return False, "unchanged"

        return True, "unknown_state"