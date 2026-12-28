# DAVIET RAG V2

A retrieval-augmented generation (RAG) project for asking questions about DAVIET academic documents, including AIML and CSE syllabus material. It loads document content, splits it into chunks, stores dense and sparse representations in Qdrant, retrieves relevant passages, and uses a routed chat model to answer questions from that context.

> **Current scope:** This repository contains command-line RAG experiments and an ingestion pipeline. Although FastAPI is listed as a dependency, the current `main.py` is only a placeholder; a production API/UI is not yet implemented.

## Contents

- [Architecture](#architecture)
- [Repository layout](#repository-layout)
- [Requirements](#requirements)
- [Configuration](#configuration)
- [Setup](#setup)
- [Ingest documents](#ingest-documents)
- [Ask questions](#ask-questions)
- [How retrieval works](#how-retrieval-works)
- [Known limitations and next steps](#known-limitations-and-next-steps)
- [Security](#security)

## Architecture

```mermaid
flowchart TD
    A[PDF syllabus files] --> B[PyMuPDF page loader]
    C[processed_documents.json] --> D[Document conversion]
    B --> E[Text cleaning + page metadata]
    D --> F[LangChain Documents]
    E --> G[Recursive character chunking]
    F --> G
    G --> H[OpenAI-compatible embedding provider]
    G --> I[FastEmbed BM25 sparse vectors]
    H --> J[(Qdrant collection)]
    I --> J

    U[User question] --> R[Model tier router]
    R --> M[Selected chat model]
    U --> Q[Retriever / vector_store tool]
    J --> Q
    Q --> X[Retrieved text context]
    X --> M
    M --> O[Answer]
```

The code has three query examples:

- `RAG/simple_rag.py` runs one retrieval step, builds a prompt with the returned passages, and calls a model.
- `RAG/Manual_React_agent.py` uses a LangGraph agent/tool loop.
- `RAG/Create_react_agent.py` uses LangChain's `create_agent` inside a LangGraph node.

The two agent examples expose a `vector_store` tool. The model router in `models/jev_model_routing.py` selects a chat model tier based on the question. Qdrant is configured with dense and sparse vector fields; verify the selected retrieval mode against your installed dependency versions before relying on hybrid retrieval in production.

## Repository layout

```text
.
├── Ingestion/
│   ├── chunking.py          # Recursive character chunking
│   ├── data_processing.py   # Convert processed JSON records to Documents
│   ├── ingestion.py         # Combine, chunk, and write documents to Qdrant
│   └── pdf_data.py          # Load and clean PDF pages
├── RAG/
│   ├── simple_rag.py        # Single-pass retrieval and answer chain
│   ├── Manual_React_agent.py# Explicit LangGraph tool loop
│   └── Create_react_agent.py# LangChain agent wrapped in LangGraph
├── VectorDB/
│   ├── embeddings.py        # OpenAI-compatible embedding client
│   └── qdrantdb.py          # Qdrant collection and vector-store setup
├── models/
│   ├── jev_model_routing.py # Question-based model tier routing
│   └── routing_model.py     # Separate LiteLLM example (experimental)
├── AIML_syllabus.pdf
├── CSE_syllabus.pdf
├── processed_documents.json
├── main.py                  # Placeholder entry point
├── pyproject.toml
└── requirements.txt
```

## Requirements

- Python **3.13 or newer** (as declared in `pyproject.toml`).
- A reachable Qdrant instance and a collection name.
- Provider credentials for the model-routing, chat, and embedding calls used by your selected code path.
- Internet access for hosted model APIs. The BM25 sparse embedding model may also need to be downloaded on first use.

Dependencies are declared in `pyproject.toml` and `requirements.txt`. The project includes LangChain/LangGraph, Qdrant, FastEmbed, PyMuPDF, and several provider integrations. `uv.lock` records a resolved environment for `uv`; prefer using the lockfile for repeatable installs.

## Configuration

The repository reads configuration from environment variables (and calls `load_dotenv()` in several modules). Create a local `.env` file in the project root; do not commit it.

The code directly expects these names:

| Variable | Used for |
|---|---|
| `QDRANT_URL` | Qdrant endpoint URL |
| `COLLECTION_NAME` | Qdrant collection to use |
| `OPENROUTER_API_KEY` | OpenRouter routing/model and embedding calls |
| `OPENROUTER_API_BASE_URL` | OpenAI-compatible embedding API base URL |
| `SECONDARY_EMBEDDING_MODEL` | Embedding model identifier accepted by the configured provider |
| `GROQ_API_KEY` | Needed if the selected `ChatGroq` model requires Groq credentials |

Example (replace placeholders locally):

```dotenv
QDRANT_URL=https://your-qdrant-host.example
COLLECTION_NAME=daviet_syllabus
OPENROUTER_API_KEY=your_openrouter_key
OPENROUTER_API_BASE_URL=https://openrouter.ai/api/v1
SECONDARY_EMBEDDING_MODEL=your-embedding-model
GROQ_API_KEY=your_groq_key
```

The exact provider/model requirements depend on the tier selected by `models/jev_model_routing.py`. Check the provider’s current model catalog and your account access; model names can change. Never paste actual secrets into this README, source control, logs, or issue reports.

### Important PDF path note

`Ingestion/pdf_data.py` currently hard-codes PDF paths under `C:\Users\soodm\Desktop\DAVIET RAG-V2`. That path is machine-specific. On another machine, ingestion will fail unless you update those paths in code. The PDFs are present in the repository root; a recommended follow-up is to resolve them relative to the project root or accept paths from configuration.

## Setup

From the repository root, create and activate a virtual environment, then install dependencies. Example with `uv`:

```bash
uv sync
```

Or with pip:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Add the environment variables above to `.env`, then make sure Qdrant is running and accessible. The repository does not currently provide a Docker Compose file or provision Qdrant automatically.

## Ingest documents

From the repository root:

```bash
python -m Ingestion.ingestion
```

This loads the JSON-derived documents and PDF pages, chunks them, and calls Qdrant `add_documents`. The current ingestion implementation has machine-specific PDF paths and does not define a stable-ID/upsert strategy. Re-running ingestion may create duplicate records depending on the vector-store behavior. Validate the collection and record counts before rerunning against valuable data.

## Ask questions

Run one of the examples from the repository root:

```bash
python -m RAG.simple_rag
```

or:

```bash
python -m RAG.Manual_React_agent
```

`simple_rag.py` prompts for one question. `Manual_React_agent.py` starts an interactive loop. `Create_react_agent.py` currently contains a sample query in its `__main__` block:

```bash
python -m RAG.Create_react_agent
```

The agents use an in-memory checkpointer in the examples. That is not durable storage and should not be treated as a production conversation store. The simple RAG path does not provide conversational memory.

## How retrieval works

1. Documents are loaded from `processed_documents.json` and the configured syllabus PDFs.
2. PDF text is cleaned, then source metadata is attached to page documents.
3. `RecursiveCharacterTextSplitter` uses a default chunk size of 3,500 characters and 300 characters of overlap.
4. The embedding client creates dense vectors; `FastEmbedSparse` provides BM25 sparse vectors.
5. The Qdrant-backed LangChain vector store is initialized with hybrid capability and dense/sparse vector names.
6. Query code requests up to five similar documents and supplies their text to a chat model.
7. The chat model is asked to answer from the provided context and say when the context does not contain the answer.

Retrieved context is currently concatenated as plain text in the query examples, so source/page citations are not reliably preserved in the final answer. Treat generated answers as assistance, and verify important academic requirements against the original syllabus.

## Known limitations and next steps

- Make PDF paths portable and configurable.
- Validate required environment variables and Qdrant vector dimensions at startup. `qdrantdb.py` currently passes the dense vector size as the string `'1536'`; Qdrant expects an integer, and the correct size must match the selected embedding model.
- Confirm that query-time retrieval actually uses the intended hybrid mode; the current query paths request `search_type="similarity"` while the store is configured for hybrid retrieval.
- Use stable chunk IDs and an explicit upsert/replacement strategy to make ingestion idempotent.
- Preserve source, page, and chunk metadata in tool results and show citations in answers.
- Distinguish “no relevant documents” from backend errors rather than passing error text as evidence to the model.
- Add a retrieval/answer evaluation set and tests before tuning chunk size, overlap, top-k, or relevance thresholds.
- Add timeouts, status checks, response validation, and a fallback model path to the model router.
- `main.py` is currently a placeholder; no web/API behavior is wired up despite FastAPI being a dependency.
- `models/routing_model.py` is experimental and makes a model request at import time; avoid importing it in normal application startup until refactored.
- Consolidate the overlapping RAG examples into a clearly supported application entry point.

## Security

- Keep `.env` out of version control; use least-privilege API keys and rotate any key accidentally exposed.
- Do not ingest confidential student or institutional records unless you have authorization and a data-handling policy.
- Consider the privacy, retention, and access-control settings of hosted model and vector-database providers before sending document content.
- Retrieved documents are untrusted input. Keep system instructions separate from retrieved text and test against prompt-injection content embedded in documents.
- Validate and monitor provider usage, costs, and rate limits.
