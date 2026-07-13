from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """
    Central configuration for all project milestones.

    Values are loaded from:
        <project-root>/.env

    Relative paths are resolved against the project root, not against
    the directory from which a script is executed.
    """

    # ------------------------------------------------------------------
    # Milestone 1: Dataset inspection
    # ------------------------------------------------------------------

    document_root: Path = Field(
        description="Root directory containing source PDFs."
    )

    pdf_extension: str = ".pdf"

    report_directory: Path = Path(
        "data/reports"
    )

    scanned_page_text_threshold: int = Field(
        default=50,
        ge=0,
    )

    scanned_document_ratio_threshold: float = Field(
        default=0.80,
        ge=0.0,
        le=1.0,
    )

    calculate_file_hashes: bool = True

    max_error_message_length: int = Field(
        default=2000,
        ge=100,
    )

    # ------------------------------------------------------------------
    # Milestone 2: Sample Docling conversion
    # ------------------------------------------------------------------

    sample_manifest_path: Path = Path(
        "data/samples/selected_samples.json"
    )

    docling_sample_output_directory: Path = Path(
        "data/converted/samples"
    )

    docling_report_directory: Path = Path(
        "data/reports/docling"
    )

    # ------------------------------------------------------------------
    # Milestone 3: Full incremental Docling conversion
    # ------------------------------------------------------------------

    docling_output_directory: Path = Path(
        "data/converted"
    )

    document_registry_path: Path = Path(
        "storage/registry/document_registry.json"
    )

    batch_report_directory: Path = Path(
        "data/reports/docling"
    )

    docling_do_ocr: bool = True
    docling_do_table_structure: bool = True
    docling_generate_page_images: bool = False
    docling_generate_picture_images: bool = False

    docling_max_num_pages: int = Field(
        default=1000,
        ge=1,
    )

    docling_max_file_size_mb: int = Field(
        default=500,
        ge=1,
    )

    # ------------------------------------------------------------------
    # Milestone 4: Structure-aware chunking
    # ------------------------------------------------------------------

    chunk_output_directory: Path = Path(
        "data/processed/chunks"
    )

    chunk_report_directory: Path = Path(
        "data/reports/chunking"
    )

    chunk_registry_path: Path = Path(
        "storage/chunking/chunk_registry.json"
    )

    chunk_tokenizer_encoding: str = "cl100k_base"

    chunk_max_tokens: int = Field(
        default=800,
        ge=100,
    )

    chunk_merge_peers: bool = True
    chunk_repeat_table_header: bool = True
    chunk_omit_header_on_overflow: bool = False

    chunk_min_characters: int = Field(
        default=20,
        ge=1,
    )

    # ------------------------------------------------------------------
    # Pydantic settings configuration
    # ------------------------------------------------------------------

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------

    @field_validator("document_root")
    @classmethod
    def validate_document_root(
        cls,
        value: Path,
    ) -> Path:
        resolved_path = value.expanduser().resolve()

        if not resolved_path.exists():
            raise ValueError(
                f"DOCUMENT_ROOT does not exist: {resolved_path}"
            )

        if not resolved_path.is_dir():
            raise ValueError(
                f"DOCUMENT_ROOT is not a directory: {resolved_path}"
            )

        return resolved_path

    @field_validator("pdf_extension")
    @classmethod
    def normalize_pdf_extension(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip().lower()

        if not normalized.startswith("."):
            normalized = f".{normalized}"

        return normalized

    @field_validator(
        "report_directory",
        "sample_manifest_path",
        "docling_sample_output_directory",
        "docling_report_directory",
        "docling_output_directory",
        "document_registry_path",
        "batch_report_directory",
        "chunk_output_directory",
        "chunk_report_directory",
        "chunk_registry_path",
        "chroma_directory",
        "vector_index_registry_path",
        mode="after",
    )
    @classmethod
    def resolve_project_relative_paths(
        cls,
        value: Path,
    ) -> Path:
        """
        Convert project-relative paths such as data/reports into absolute
        paths based on PROJECT_ROOT.

        Absolute paths such as DOCUMENT_ROOT remain unchanged.
        """

        expanded_path = value.expanduser()

        if expanded_path.is_absolute():
            return expanded_path.resolve()

        return (
            PROJECT_ROOT / expanded_path
        ).resolve()

    
    # ------------------------------------------------------------------
    # Milestone 5: OpenAI embeddings and Chroma
    # ------------------------------------------------------------------

    openai_api_key: str = Field(
        min_length=1,
        description="OpenAI API key used for embeddings.",
    )

    openai_embedding_model: str = "text-embedding-3-small"

    openai_embedding_dimensions: int = Field(
        default=1536,
        ge=1,
    )

    openai_embedding_batch_size: int = Field(
        default=100,
        ge=1,
        le=2048,
    )

    openai_embedding_max_retries: int = Field(
        default=6,
        ge=0,
    )

    chroma_directory: Path = Path(
        "storage/chroma"
    )

    chroma_collection_name: str = (
        "company_documents"
    )

    vector_index_registry_path: Path = Path(
        "storage/indexing/vector_index_registry.json"
    )

    semantic_search_top_k: int = Field(
        default=5,
        ge=1,
        le=100,
    )

        # ------------------------------------------------------------------
    # Milestone 7: Grounded LangGraph RAG
    # ------------------------------------------------------------------

    openai_chat_model: str = "gpt-4.1-mini"

    openai_chat_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
    )

    openai_chat_max_retries: int = Field(
        default=4,
        ge=0,
    )

    rag_retrieval_top_k: int = Field(
        default=8,
        ge=1,
        le=50,
    )

    rag_final_context_limit: int = Field(
        default=6,
        ge=1,
        le=20,
    )

    rag_minimum_similarity: float = Field(
        default=0.20,
        ge=-1.0,
        le=1.0,
    )

    rag_max_context_characters: int = Field(
        default=24000,
        ge=1000,
    )

    rag_max_rewrite_attempts: int = Field(
        default=1,
        ge=0,
        le=3,
    )

    @field_validator("chroma_collection_name")
    @classmethod
    def validate_chroma_collection_name(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip().lower()

        if len(normalized) < 3:
            raise ValueError(
                "CHROMA_COLLECTION_NAME must contain "
                "at least 3 characters."
            )

        return normalized


settings = Settings()