from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from company_rag.ingestion.models import (
    ConversionDecision,
    ConversionRecord,
    SourceDocument,
)


PIPELINE_VERSION = "milestone-3-v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DocumentRegistry:
    def __init__(self, registry_path: Path) -> None:
        self.registry_path = registry_path.resolve()
        self.registry_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._records: dict[str, ConversionRecord] = {}
        self.created_at = utc_now()
        self.updated_at = utc_now()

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

            records = payload.get("documents", {})

            self._records = {
                document_id: ConversionRecord.from_dict(record)
                for document_id, record in records.items()
            }

        except (json.JSONDecodeError, TypeError, KeyError) as exc:
            backup_path = self.registry_path.with_suffix(
                f".corrupted.{int(datetime.now().timestamp())}.json"
            )

            self.registry_path.replace(backup_path)

            raise RuntimeError(
                "The registry was invalid and was moved to "
                f"{backup_path}. Original error: {exc}"
            ) from exc

    def save(self) -> None:
        self.updated_at = utc_now()

        payload: dict[str, Any] = {
            "registry_version": 1,
            "pipeline_version": PIPELINE_VERSION,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "document_count": len(self._records),
            "documents": {
                document_id: record.to_dict()
                for document_id, record in self._records.items()
            },
        }

        temporary_path = self.registry_path.with_suffix(".tmp")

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

        temporary_path.replace(self.registry_path)

    @staticmethod
    def document_id(source: SourceDocument) -> str:
        # Relative path identifies the logical document.
        # Hash changes are handled separately as document modifications.
        import hashlib

        return hashlib.sha256(
            source.relative_path.lower().encode("utf-8")
        ).hexdigest()

    def get(
        self,
        document_id: str,
    ) -> ConversionRecord | None:
        return self._records.get(document_id)

    def upsert(self, record: ConversionRecord) -> None:
        self._records[record.document_id] = record

    def all_records(self) -> list[ConversionRecord]:
        return list(self._records.values())

    def decide(
        self,
        source: SourceDocument,
        force: bool,
        retry_failed: bool,
    ) -> ConversionDecision:
        document_id = self.document_id(source)
        existing = self.get(document_id)

        if force:
            return ConversionDecision(
                should_convert=True,
                reason="force_requested",
            )

        if existing is None:
            return ConversionDecision(
                should_convert=True,
                reason="new_document",
            )

        if existing.source_sha256 != source.sha256:
            return ConversionDecision(
                should_convert=True,
                reason="source_content_changed",
            )

        if existing.pipeline_version != PIPELINE_VERSION:
            return ConversionDecision(
                should_convert=True,
                reason="pipeline_version_changed",
            )

        if existing.status == "failed":
            if retry_failed:
                return ConversionDecision(
                    should_convert=True,
                    reason="retry_failed_requested",
                )

            return ConversionDecision(
                should_convert=False,
                reason="previously_failed",
            )

        if existing.status == "processing":
            return ConversionDecision(
                should_convert=True,
                reason="resume_interrupted_document",
            )

        if existing.status == "success":
            required_paths = [
                existing.markdown_path,
                existing.json_path,
                existing.text_path,
                existing.metadata_path,
            ]

            if not all(
                path and Path(path).exists()
                for path in required_paths
            ):
                return ConversionDecision(
                    should_convert=True,
                    reason="output_missing",
                )

            return ConversionDecision(
                should_convert=False,
                reason="unchanged",
            )

        return ConversionDecision(
            should_convert=True,
            reason="unknown_previous_state",
        )