from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from company_rag.embeddings.models import (
    VectorIndexRecord,
)


REGISTRY_VERSION = 1


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class VectorIndexRegistry:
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
            VectorIndexRecord,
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

            records = payload.get("chunks", {})

            self._records = {
                chunk_id: VectorIndexRecord.from_dict(
                    record
                )
                for chunk_id, record in records.items()
            }

        except Exception as exc:
            backup_path = self.registry_path.with_suffix(
                ".corrupted.json"
            )

            self.registry_path.replace(backup_path)

            raise RuntimeError(
                "Vector registry was invalid and moved to "
                f"{backup_path}. Error: {exc}"
            ) from exc

    def save(self) -> None:
        self.updated_at = utc_now()

        payload: dict[str, Any] = {
            "registry_version": REGISTRY_VERSION,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "chunk_count": len(self._records),
            "chunks": {
                chunk_id: record.to_dict()
                for chunk_id, record in self._records.items()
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

        temporary_path.replace(self.registry_path)

    def get(
        self,
        chunk_id: str,
    ) -> VectorIndexRecord | None:
        return self._records.get(chunk_id)

    def upsert(
        self,
        record: VectorIndexRecord,
    ) -> None:
        self._records[record.chunk_id] = record

    def remove(self, chunk_id: str) -> None:
        self._records.pop(chunk_id, None)

    def all_records(
        self,
    ) -> list[VectorIndexRecord]:
        return list(self._records.values())

    def all_chunk_ids(self) -> set[str]:
        return set(self._records.keys())