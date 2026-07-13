from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption,
)


@dataclass
class ConversionMetrics:
    sample_type: str
    source_file: str
    source_path: str
    status: str
    error_message: str | None

    conversion_seconds: float
    source_size_mb: float
    source_page_count: int | None

    docling_page_count: int
    text_character_count: int
    markdown_character_count: int
    word_count: int

    table_count: int
    picture_count: int

    markdown_path: str | None
    json_path: str | None
    text_path: str | None
    metadata_path: str | None


class DoclingSampleConverter:
    """
    Convert representative PDFs using Docling and export reusable artifacts.
    """

    def __init__(
        self,
        output_directory: Path,
        do_ocr: bool = True,
        do_table_structure: bool = True,
        generate_page_images: bool = False,
        generate_picture_images: bool = False,
    ) -> None:
        self.output_directory = output_directory.resolve()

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
        pipeline_options.do_table_structure = do_table_structure
        pipeline_options.generate_page_images = generate_page_images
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
    def safe_file_stem(file_path: Path) -> str:
        """
        Create a Windows-safe output filename.
        """

        safe_name = re.sub(
            r"[^A-Za-z0-9._-]+",
            "_",
            file_path.stem,
        ).strip("._")

        return safe_name or "document"

    @staticmethod
    def count_collection(document: Any, attribute: str) -> int:
        value = getattr(document, attribute, None)

        if value is None:
            return 0

        try:
            return len(value)
        except TypeError:
            return 0

    @staticmethod
    def write_text(path: Path, content: str) -> None:
        path.write_text(
            content,
            encoding="utf-8",
        )

    @staticmethod
    def write_json(path: Path, content: Any) -> None:
        with path.open("w", encoding="utf-8") as file_handle:
            json.dump(
                content,
                file_handle,
                indent=2,
                ensure_ascii=False,
                default=str,
            )

    def convert(
        self,
        sample: dict[str, Any],
    ) -> ConversionMetrics:
        source_path = Path(sample["absolute_path"]).resolve()
        sample_type = sample["sample_type"]

        start_time = time.perf_counter()

        if not source_path.exists():
            return ConversionMetrics(
                sample_type=sample_type,
                source_file=source_path.name,
                source_path=str(source_path),
                status="failed",
                error_message="Source PDF does not exist.",
                conversion_seconds=0.0,
                source_size_mb=0.0,
                source_page_count=sample.get("page_count"),
                docling_page_count=0,
                text_character_count=0,
                markdown_character_count=0,
                word_count=0,
                table_count=0,
                picture_count=0,
                markdown_path=None,
                json_path=None,
                text_path=None,
                metadata_path=None,
            )

        source_size_mb = source_path.stat().st_size / (
            1024 * 1024
        )

        try:
            result = self.converter.convert(source_path)
            document = result.document

            markdown = document.export_to_markdown()
            plain_text = document.export_to_text()
            document_dict = document.export_to_dict()

            safe_stem = self.safe_file_stem(source_path)
            output_stem = f"{sample_type}__{safe_stem}"

            markdown_path = (
                self.markdown_directory / f"{output_stem}.md"
            )
            json_path = (
                self.json_directory / f"{output_stem}.json"
            )
            text_path = (
                self.text_directory / f"{output_stem}.txt"
            )
            metadata_path = (
                self.metadata_directory
                / f"{output_stem}.metadata.json"
            )

            self.write_text(markdown_path, markdown)
            self.write_json(json_path, document_dict)
            self.write_text(text_path, plain_text)

            elapsed = time.perf_counter() - start_time

            page_count = self.count_collection(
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

            metrics = ConversionMetrics(
                sample_type=sample_type,
                source_file=source_path.name,
                source_path=str(source_path),
                status="success",
                error_message=None,
                conversion_seconds=round(elapsed, 3),
                source_size_mb=round(source_size_mb, 3),
                source_page_count=sample.get("page_count"),
                docling_page_count=page_count,
                text_character_count=len(plain_text),
                markdown_character_count=len(markdown),
                word_count=len(plain_text.split()),
                table_count=table_count,
                picture_count=picture_count,
                markdown_path=str(markdown_path),
                json_path=str(json_path),
                text_path=str(text_path),
                metadata_path=str(metadata_path),
            )

            metadata = {
                "sample": sample,
                "conversion": asdict(metrics),
                "docling_result_status": str(
                    getattr(result, "status", "unknown")
                ),
            }

            self.write_json(metadata_path, metadata)

            return metrics

        except Exception as exc:
            elapsed = time.perf_counter() - start_time

            return ConversionMetrics(
                sample_type=sample_type,
                source_file=source_path.name,
                source_path=str(source_path),
                status="failed",
                error_message=f"{type(exc).__name__}: {exc}",
                conversion_seconds=round(elapsed, 3),
                source_size_mb=round(source_size_mb, 3),
                source_page_count=sample.get("page_count"),
                docling_page_count=0,
                text_character_count=0,
                markdown_character_count=0,
                word_count=0,
                table_count=0,
                picture_count=0,
                markdown_path=None,
                json_path=None,
                text_path=None,
                metadata_path=None,
            )