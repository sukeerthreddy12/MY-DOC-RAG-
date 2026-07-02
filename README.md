# RAG Application

A local Retrieval-Augmented Generation (RAG) app that lets you upload PDFs, store embeddings in Qdrant, and ask questions answered by a local LLM via Ollama.

## Architecture

```text
Streamlit (UI)  →  Inngest (job orchestration)  →  FastAPI (workers)
                                                        ↓
                                              Ollama (embed + chat)
                                                        ↓
                                              Qdrant (vector search)
```

| Component | Role |
|-----------|------|
| **Streamlit** | Upload PDFs, ask questions, show answers |
| **Inngest** | Runs ingest and query jobs in the background |
| **FastAPI** | Inngest functions: chunk/embed/store and search/generate |
| **Ollama** | `nomic-embed-text` for embeddings, `llama3.2:1b` for chat |
| **Qdrant** | Vector database for semantic search |

## Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/)
- [Node.js](https://nodejs.org/) (for Inngest dev server)
- Python 3.11+ (optional, for local dev outside Docker)

## Quick Start

### 1. Clone and configure

```bash
git clone https://github.com/YOUR_USERNAME/rag-application.git
cd rag-application
copy .env.example .env   # Windows
# cp .env.example .env   # macOS/Linux
```

### 2. Start Docker services

```bash
docker compose up -d --build
```

This starts four containers:

| Service | URL |
|---------|-----|
| Qdrant | http://127.0.0.1:6333 |
| Ollama | http://127.0.0.1:11434 |
| FastAPI | http://127.0.0.1:8000/docs |
| Streamlit | http://127.0.0.1:8501 |

**First run:** Ollama pulls models on startup (`nomic-embed-text` + `llama3.2:1b`). This can take several minutes.

### 3. Start Inngest dev server

In a separate terminal:

```bash
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest --no-discovery
```

Open http://127.0.0.1:8288 and confirm both functions show as **Synced**:

- `RAG: Ingest-pdf`
- `RAG: Query PDF`

### 4. Use the app

Open http://127.0.0.1:8501

- **Upload a PDF** (optional) — ingests chunks into Qdrant
- **Ask a question** — searches Qdrant and generates an answer with Ollama

You can ask questions even without uploading, as long as Qdrant already has data.

## Environment Variables

Copy `.env.example` to `.env`:

| Variable | Description | Default |
|----------|-------------|---------|
| `OLLAMA_BASE_URL` | Ollama API URL | `http://localhost:11434` |
| `OLLAMA_EMBED_MODEL` | Embedding model | `nomic-embed-text` |
| `OLLAMA_CHAT_MODEL` | Chat model | `llama3.2:1b` |
| `EMBED_DIM` | Vector dimension | `768` |
| `QDRANT_URL` | Qdrant API URL | `http://localhost:6333` |
| `QDRANT_COLLECTION` | Collection name | `docs` |

Inside Docker, `docker-compose.yaml` overrides Ollama/Qdrant URLs to use container hostnames.

## Project Structure

```text
rag-application/
├── main.py              # FastAPI + Inngest functions
├── streamlit_app.py     # Streamlit UI
├── data_loader.py       # PDF loading, chunking, Ollama embed/chat
├── vector_db.py         # Qdrant storage and search
├── custom_types.py      # Pydantic types for Inngest steps
├── docker-compose.yaml  # Qdrant, Ollama, API, Streamlit
├── Dockerfile           # API / Streamlit image
├── ollama/              # Ollama container (auto-pull models on start)
├── pyproject.toml       # Python dependencies
└── .env.example         # Environment template
```

## Development

Code is bind-mounted into the API and Streamlit containers for hot reload:

- **FastAPI** — uvicorn `--reload`
- **Streamlit** — file watcher with poll mode (works on Windows + Docker)

After changing Python files, save and the containers pick up changes automatically. Rebuild only when dependencies change:

```bash
docker compose up -d --build api streamlit
```

## Useful Commands

```bash
# View logs
docker compose logs -f

# Stop all containers
docker compose down

# Restart a single service
docker compose restart api
```

## How It Works

### Ingest (`rag/ingest_pdf`)

1. Load and chunk PDF with LlamaIndex
2. Embed chunks with Ollama (`nomic-embed-text`)
3. Upsert vectors + metadata into Qdrant

### Query (`rag/query_pdf_ai`)

1. Embed the user question
2. Search Qdrant for top-k similar chunks
3. Send context + question to Ollama (`llama3.2:1b`)
4. Return answer and source document name

## Notes

- **Inngest** runs on the host (not in Docker) because the API container registers with it via `host.docker.internal:8288`.
- Ollama models require ~2 GB RAM. A machine with 16 GB RAM is recommended.

## License

MIT
