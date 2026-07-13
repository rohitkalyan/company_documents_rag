from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption,
)

from company_rag.ingestion.document_registry import (
    PIPELINE_VERSION,
    DocumentRegistry,
)
from company_rag.ingestion.models import (
    ConversionRecord,
    SourceDocument,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class BatchDoclingConverter:
    def __init__(
        self,
        output_directory: Path,
        registry: DocumentRegistry,
        do_ocr: bool,
        do_table_structure: bool,
        generate_page_images: bool,
        generate_picture_images: bool,
        max_num_pages: int,
        max_file_size_mb: int,
    ) -> None:
        self.output_directory = output_directory.resolve()
        self.registry = registry
        self.max_num_pages = max_num_pages
        self.max_file_size_bytes = (
            max_file_size_mb * 1024 * 1024
        )

        self.markdown_directory = (
            self.output_directory / "markdown"
        )
        self.json_directory = self.output_directory / "json"
        self.text_directory = self.output_directory / "text"
        self.metadata_directory = (
            self.output_directory / "metadata"
        )

        for directory in (
            self.markdown_directory,
            self.json_directory,
            self.text_directory,
            self.metadata_directory,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = do_ocr
        pipeline_options.do_table_structure = (
            do_table_structure
        )
        pipeline_options.generate_page_images = (
            generate_page_images
        )
        pipeline_options.generate_picture_images = (
            generate_picture_images
        )

        self.converter = DocumentConverter(
            allowed_formats=[InputFormat.PDF],
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options
                )
            },
        )

    @staticmethod
    def get_source_page_count(source_path: Path) -> int | None:
        try:
            with fitz.open(source_path) as document:
                return document.page_count
        except Exception:
            return None

    @staticmethod
    def count_collection(
        document: Any,
        attribute_name: str,
    ) -> int:
        value = getattr(document, attribute_name, None)

        if value is None:
            return 0

        try:
            return len(value)
        except TypeError:
            return 0

    @staticmethod
    def safe_component(value: str) -> str:
        value = re.sub(
            r'[<>:"/\\|?*\x00-\x1f]',
            "_",
            value,
        )

        value = re.sub(r"\s+", "_", value).strip("._")

        return value or "document"

    def build_output_paths(
        self,
        source: SourceDocument,
    ) -> dict[str, Path]:
        relative_path = Path(source.relative_path)
        relative_parent = relative_path.parent

        safe_stem = self.safe_component(relative_path.stem)

        markdown_path = (
            self.markdown_directory
            / relative_parent
            / f"{safe_stem}.md"
        )

        json_path = (
            self.json_directory
            / relative_parent
            / f"{safe_stem}.json"
        )

        text_path = (
            self.text_directory
            / relative_parent
            / f"{safe_stem}.txt"
        )

        metadata_path = (
            self.metadata_directory
            / relative_parent
            / f"{safe_stem}.metadata.json"
        )

        for path in (
            markdown_path,
            json_path,
            text_path,
            metadata_path,
        ):
            path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

        return {
            "markdown": markdown_path.resolve(),
            "json": json_path.resolve(),
            "text": text_path.resolve(),
            "metadata": metadata_path.resolve(),
        }

    @staticmethod
    def write_text(path: Path, content: str) -> None:
        temporary_path = path.with_suffix(
            path.suffix + ".tmp"
        )

        temporary_path.write_text(
            content,
            encoding="utf-8",
        )

        temporary_path.replace(path)

    @staticmethod
    def write_json(path: Path, payload: Any) -> None:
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

        temporary_path.replace(path)

    def mark_processing(
        self,
        source: SourceDocument,
        previous_attempts: int,
    ) -> ConversionRecord:
        document_id = self.registry.document_id(source)

        record = ConversionRecord(
            document_id=document_id,
            absolute_path=source.absolute_path,
            relative_path=source.relative_path,
            file_name=source.file_name,
            source_sha256=source.sha256,
            source_size_bytes=source.size_bytes,
            source_modified_at_ns=source.modified_at_ns,
            status="processing",
            attempts=previous_attempts + 1,
            error_message=None,
            conversion_started_at=utc_now(),
            conversion_completed_at=None,
            conversion_seconds=None,
            source_page_count=None,
            docling_page_count=None,
            word_count=None,
            markdown_character_count=None,
            text_character_count=None,
            table_count=None,
            picture_count=None,
            markdown_path=None,
            json_path=None,
            text_path=None,
            metadata_path=None,
            docling_status=None,
            pipeline_version=PIPELINE_VERSION,
        )

        self.registry.upsert(record)
        self.registry.save()

        return record

    def convert(
        self,
        source: SourceDocument,
    ) -> ConversionRecord:
        document_id = self.registry.document_id(source)
        existing = self.registry.get(document_id)

        previous_attempts = existing.attempts if existing else 0

        record = self.mark_processing(
            source,
            previous_attempts,
        )

        start_time = time.perf_counter()
        source_path = Path(source.absolute_path)
        source_page_count = self.get_source_page_count(
            source_path
        )

        try:
            if source.size_bytes > self.max_file_size_bytes:
                raise ValueError(
                    "PDF exceeds configured maximum file size: "
                    f"{source.size_bytes / (1024 * 1024):.2f} MB"
                )

            if (
                source_page_count is not None
                and source_page_count > self.max_num_pages
            ):
                raise ValueError(
                    "PDF exceeds configured maximum page count: "
                    f"{source_page_count} pages"
                )

            result = self.converter.convert(
                source_path,
                max_num_pages=self.max_num_pages,
                max_file_size=self.max_file_size_bytes,
                raises_on_error=True,
            )

            document = result.document

            markdown = document.export_to_markdown()
            plain_text = document.export_to_text()
            document_dict = document.export_to_dict()

            output_paths = self.build_output_paths(source)

            docling_page_count = self.count_collection(
                document,
                "pages",
            )

            table_count = self.count_collection(
                document,
                "tables",
            )

            picture_count = self.count_collection(
                document,
                "pictures",
            )

            elapsed = round(
                time.perf_counter() - start_time,
                3,
            )

            completed_record = ConversionRecord(
                document_id=document_id,
                absolute_path=source.absolute_path,
                relative_path=source.relative_path,
                file_name=source.file_name,
                source_sha256=source.sha256,
                source_size_bytes=source.size_bytes,
                source_modified_at_ns=source.modified_at_ns,
                status="success",
                attempts=record.attempts,
                error_message=None,
                conversion_started_at=record.conversion_started_at,
                conversion_completed_at=utc_now(),
                conversion_seconds=elapsed,
                source_page_count=source_page_count,
                docling_page_count=docling_page_count,
                word_count=len(plain_text.split()),
                markdown_character_count=len(markdown),
                text_character_count=len(plain_text),
                table_count=table_count,
                picture_count=picture_count,
                markdown_path=str(output_paths["markdown"]),
                json_path=str(output_paths["json"]),
                text_path=str(output_paths["text"]),
                metadata_path=str(output_paths["metadata"]),
                docling_status=str(
                    getattr(result, "status", "unknown")
                ),
                pipeline_version=PIPELINE_VERSION,
            )

            metadata_payload = {
                "source": source.to_dict(),
                "conversion": completed_record.to_dict(),
            }

            self.write_text(
                output_paths["markdown"],
                markdown,
            )

            self.write_json(
                output_paths["json"],
                document_dict,
            )

            self.write_text(
                output_paths["text"],
                plain_text,
            )

            self.write_json(
                output_paths["metadata"],
                metadata_payload,
            )

            self.registry.upsert(completed_record)
            self.registry.save()

            return completed_record

        except Exception as exc:
            elapsed = round(
                time.perf_counter() - start_time,
                3,
            )

            failed_record = ConversionRecord(
                document_id=document_id,
                absolute_path=source.absolute_path,
                relative_path=source.relative_path,
                file_name=source.file_name,
                source_sha256=source.sha256,
                source_size_bytes=source.size_bytes,
                source_modified_at_ns=source.modified_at_ns,
                status="failed",
                attempts=record.attempts,
                error_message=(
                    f"{type(exc).__name__}: {exc}"
                ),
                conversion_started_at=record.conversion_started_at,
                conversion_completed_at=utc_now(),
                conversion_seconds=elapsed,
                source_page_count=source_page_count,
                docling_page_count=None,
                word_count=None,
                markdown_character_count=None,
                text_character_count=None,
                table_count=None,
                picture_count=None,
                markdown_path=None,
                json_path=None,
                text_path=None,
                metadata_path=None,
                docling_status=None,
                pipeline_version=PIPELINE_VERSION,
            )

            self.registry.upsert(failed_record)
            self.registry.save()

            return failed_record