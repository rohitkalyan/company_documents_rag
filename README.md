# Company Documents RAG

A Retrieval-Augmented Generation (RAG) system for asking grounded, cite-backed questions over internal company PDF documents.

The pipeline ingests PDFs, converts them into structured text with **Docling**, splits them into structure-aware chunks, embeds those chunks with **OpenAI**, stores them in a local **ChromaDB** vector database, and answers natural-language questions through a **LangGraph** workflow that validates the retrieved context before generating an answer with citations.

---

## What I'm Building

Most companies have large libraries of PDF reports, invoices, policies, contracts, and manuals. Finding answers inside them is slow and error-prone.

This project turns that document pile into a **searchable knowledge base** you can ask questions against. Instead of returning raw text, the system:

- Converts and normalizes PDFs into structured content.
- Splits them into clean, structure-aware chunks (respecting headings and tables).
- Embeds and indexes chunks so they can be retrieved semantically.
- Uses a multi-step graph workflow to **retrieve**, **grade relevance**, optionally **rewrite the query**, and **generate a grounded answer**.
- Returns **citations** (source file + page numbers) and a confidence score so answers are auditable.

---

## Tech Stack and Why

| Tool | Purpose | Why it was chosen |
|------|---------|-------------------|
| [Python](https://www.python.org/) | Core language | First-class AI/data ecosystem and easy CLI scripting. |
| [Docling](https://docling-project.github.io/docling/) | PDF/document conversion | Produces clean, structured output (headings, tables, pages) far better than naive text extraction. |
| [PyMuPDF](https://pymupdf.readthedocs.io/) | PDF inspection | Fast PDF parsing for dataset checks and scanned-document detection. |
| [tiktoken](https://github.com/openai/tiktoken) | Token counting | Makes chunk sizes token-accurate for embedding and LLM context limits. |
| [OpenAI](https://platform.openai.com/docs/api-reference) | Embeddings + chat generation | High-quality embeddings (`text-embedding-3-small`) and chat models (`gpt-4.1-mini`). |
| [LangChain](https://python.langchain.com/) | LLM abstraction | Standard interface for prompts, models, and output parsing. |
| [LangGraph](https://langchain-ai.github.io/langgraph/) | RAG workflow orchestration | Lets the pipeline model retrieval, grading, rewriting, generation, and validation as a graph. |
| [LangSmith](https://docs.smith.langchain.com/) | Observability | Optional tracing/telemetry for the graph runs. |
| [ChromaDB](https://www.trychroma.com/) | Vector database | Lightweight, local persistent vector store—no server required. |
| [Pydantic Settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/) + [python-dotenv](https://github.com/theskumar/python-dotenv) | Configuration | Type-safe settings loaded from `.env`. |
| [Typer](https://typer.tiangolo.com/) + [Rich](https://rich.readthedocs.io/) | CLI + terminal UI | Clean, documented, colorful command-line scripts with tables and progress bars. |

---

## How It Works (Pipeline)

```
PDFs
  │
  ▼
1. Convert documents (Docling)   ──► data/converted/*.json
  │
  ▼
2. Chunk documents               ──► data/processed/chunks/*.jsonl
  │
  ▼
3. Embed & index chunks (OpenAI) ──► storage/chroma
  │
  ▼
4. Ask questions (LangGraph)     ──► grounded answer + citations
```

The RAG workflow in `src/company_rag/graph/workflow.py` is:

```
START → normalize → retrieve → grade ─┬─► build_context → generate → validate → END
                       ▲               │
                       └── rewrite ◄───┴─► abstain → END   (if context is insufficient)
```

---

## Project Structure

```
company-documents-rag/
├── data/                # Source PDFs, converted JSON, chunks, reports
├── scripts/             # CLI entry points (convert, chunk, index, search, ask)
├── src/company_rag/     # Core library code
│   ├── config/          # Settings loaded from .env
│   ├── ingestion/       # Docling-based PDF conversion + registries
│   ├── chunking/        # Structure-aware chunking
│   ├── embeddings/      # OpenAI embeddings + Chroma indexing
│   ├── retrieval/       # Semantic search over Chroma
│   ├── generation/      # Prompts for answer generation
│   └── graph/           # LangGraph RAG workflow, state, nodes
├── storage/             # Registries + persistent Chroma database
├── tests/               # Test suite
├── requirements.txt     # Python dependencies
└── .env.example         # Template for environment variables
```

---

## Getting Started

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd company-documents-rag
```

> Replace `<your-repository-url>` with the actual Git URL of this project.

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Activate it:

- **Windows (cmd):**
  ```cmd
  .venv\Scripts\activate
  ```
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **macOS/Linux:**
  ```bash
  source .venv/bin/activate
  ```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy the example file and fill in your values:

```bash
cp .env.example .env
```

Minimum required settings in `.env`:

```dotenv
# Folder that contains your source PDF files (absolute or project-relative)
DOCUMENT_ROOT=/absolute/path/to/your/pdfs

# OpenAI API key (required for embeddings + chat)
OPENAI_API_KEY=sk-your-openai-key-here
```

Optional tuning knobs (defaults already exist in `src/company_rag/config/settings.py`) include:

```dotenv
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_EMBEDDING_DIMENSIONS=1536
OPENAI_CHAT_MODEL=gpt-4.1-mini
CHROMA_COLLECTION_NAME=company_documents
SEMANTIC_SEARCH_TOP_K=5
RAG_RETRIEVAL_TOP_K=8
RAG_FINAL_CONTEXT_LIMIT=6
RAG_MINIMUM_SIMILARITY=0.20
CHUNK_MAX_TOKENS=800
```

---

## How to Run

Run each step from the project root. The pipeline is sequential—complete each step before the next.

### Step 1 — Convert PDFs with Docling

Converts source PDFs into structured JSON files and maintains a registry.

```bash
python scripts/convert_all_documents.py
```

Useful options:

```bash
python scripts/convert_all_documents.py --limit 5      # convert first 5 only
python scripts/convert_all_documents.py --dry-run      # preview without converting
python scripts/convert_all_documents.py --force        # reconvert even if unchanged
python scripts/convert_all_documents.py --retry-failed # retry failed documents
```

### Step 2 — Chunk the converted documents

Splits Docling JSON into token-aware, structure-aware chunks and writes `data/processed/chunks/all_chunks.jsonl`.

```bash
python scripts/chunk_documents.py
```

Options:

```bash
python scripts/chunk_documents.py --limit 5
python scripts/chunk_documents.py --dry-run
python scripts/chunk_documents.py --force
python scripts/chunk_documents.py --retry-failed
```

### Step 3 — Embed and index chunks into Chroma

Embeds chunks with OpenAI and stores them in the persistent Chroma collection.

```bash
python scripts/index_chunks.py
```

Options:

```bash
python scripts/index_chunks.py --limit 100
python scripts/index_chunks.py --dry-run
python scripts/index_chunks.py --force
python scripts/index_chunks.py --retry-failed
```

### Step 4 — (Optional) Semantic search

Test retrieval directly against Chroma without the full RAG graph.

```bash
python scripts/search_chunks.py "What is the maternity leave policy?"
```

Options:

```bash
python scripts/search_chunks.py "invoice totals" --top-k 10
python scripts/search_chunks.py "policy" --source-file employee_handbook.pdf
```

### Step 5 — Ask grounded questions

Runs the full LangGraph RAG workflow and returns an answer, confidence, and citations.

```bash
python scripts/ask_rag.py "What is the company remote work policy?"
```

Options:

```bash
python scripts/ask_rag.py "Who approves travel expenses?" --show-context
python scripts/ask_rag.py "Summarize the 401k match" --thread-id my-conversation
```

---

## Useful Links

- [Python](https://www.python.org/)
- [Docling](https://docling-project.github.io/docling/)
- [PyMuPDF](https://pymupdf.readthedocs.io/)
- [OpenAI API](https://platform.openai.com/docs/api-reference)
- [LangChain](https://python.langchain.com/)
- [LangGraph](https://langchain-ai.github.io/langgraph/)
- [LangSmith](https://docs.smith.langchain.com/)
- [ChromaDB](https://docs.trychroma.com/)
- [Typer](https://typer.tiangolo.com/)
- [Rich](https://rich.readthedocs.io/)
- [Pydantic Settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/)
- [tiktoken](https://github.com/openai/tiktoken)

---

## Troubleshooting

- **`DOCUMENT_ROOT does not exist`** — Set `DOCUMENT_ROOT` in `.env` to a real folder containing PDFs.
- **`Chunk file not found`** — Run `scripts/chunk_documents.py` before `scripts/index_chunks.py`.
- **Embedding/indexing failures** — Retry with `python scripts/index_chunks.py --retry-failed`.
- **OpenAI errors** — Confirm `OPENAI_API_KEY` is valid and has quota.
- **Slow first run** — Docling downloads model weights on first use; subsequent runs are cached.

---

## Notes

- All persistent state lives under `storage/` (document registry, chunk registry, vector index registry, Chroma DB). Delete it to start fresh.
- Conversion and chunking are **incremental**—unchanged documents are skipped unless you pass `--force`.
- The RAG workflow will **abstain** (rather than hallucinate) when retrieved context is not relevant or sufficient.