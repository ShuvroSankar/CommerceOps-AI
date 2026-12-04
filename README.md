# CommerceOps AI

An AI-powered e-commerce operations platform combining business analytics, document intelligence, and retrieval-augmented generation (RAG).

The current implementation focuses on document ingestion, semantic retrieval, and grounded answers to e-commerce customer questions.

## Technology Stack

- **Backend:** Python, FastAPI
- **Database:** PostgreSQL, pgvector
- **Embeddings:** Sentence Transformers (`all-MiniLM-L6-v2`)
- **LLM:** Ollama (`qwen2.5:3b`)
- **Infrastructure:** Docker, Docker Compose
- **Frontend:** Next.js (planned)

## Current Development Status

### Milestone 1 — Infrastructure Foundation
- [x] Project structure
- [x] Docker configuration
- [x] PostgreSQL with pgvector
- [x] Initial document schema
- [x] FastAPI health endpoints

### Milestone 2 — Document Ingestion and Semantic Retrieval
- [x] Document ingestion and text processing
- [x] Section-aware document chunking
- [x] Embedding generation with Sentence Transformers
- [x] Vector storage in PostgreSQL using pgvector
- [x] Semantic similarity search endpoint
- [x] Tests for ingestion, chunking, and embedding utilities

### Milestone 3 — Retrieval-Augmented Answer Generation
- [x] RAG pipeline connecting retrieval and generation
- [x] Ollama LLM provider integration
- [x] Grounded prompts using retrieved document context
- [x] Source metadata returned with generated answers
- [x] Insufficient-evidence fallback
- [x] Configurable minimum retrieval relevance threshold
- [x] Unit tests for RAG pipeline behavior

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Basic application status |
| GET | `/health` | API health check |
| GET | `/health/db` | Database and pgvector health check |
| GET | `/search?q=...&k=5` | Semantic document search |
| POST | `/chat` | Generate an answer using retrieved document context |

The `/chat` endpoint accepts a JSON request:

```json
{
  "question": "How long does delivery take outside Dhaka?",
  "k": 5
}
```
