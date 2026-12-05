# CommerceOps AI

An AI-powered e-commerce operations platform combining business analytics, document intelligence, and retrieval-augmented generation (RAG).

The current implementation focuses on document ingestion, semantic and keyword retrieval, retrieval evaluation, and grounded answers to e-commerce customer questions.

## Technology Stack

- **Backend:** Python, FastAPI
- **Database:** PostgreSQL, pgvector
- **Embeddings:** Sentence Transformers (`all-MiniLM-L6-v2`)
- **Full-text Search:** PostgreSQL Full-Text Search
- **LLM:** Ollama (`qwen2.5:3b`)
- **Infrastructure:** Docker, Docker Compose
- **Frontend:** Next.js (planned)

## Development Status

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

### Milestone 4 — Retrieval Evaluation and Hybrid Search

- [x] PostgreSQL full-text search using generated `tsvector` columns
- [x] GIN index for keyword retrieval
- [x] Independent keyword retrieval implementation
- [x] Reciprocal Rank Fusion (RRF) hybrid retrieval
- [x] Retrieval metrics: Precision@K, Recall@K, and MRR
- [x] Evaluation dataset containing 14 test questions
- [x] Semantic baseline evaluation
- [x] Semantic versus hybrid retrieval comparison
- [x] Unit tests for keyword and hybrid retrieval

**Evaluation configuration**

- Evaluation questions: 14
- Questions with relevant chunk labels: 12
- Final retrieval depth: K = 5
- Candidate depth for comparison: 10 per retrieval method

**Semantic versus hybrid results**

| Metric | Semantic | Hybrid |
|---|---:|---:|
| Precision@5 | 0.3167 | 0.3167 |
| Recall@5 | 1.0000 | 1.0000 |
| MRR | 0.9375 | 0.9375 |

The current evaluation shows no measurable improvement from hybrid retrieval over semantic retrieval on this dataset. Semantic retrieval therefore remains the production retrieval method used by the RAG pipeline. Hybrid retrieval is retained as an independently implemented and evaluated alternative.

**Known limitation**

Semantic and hybrid retrieval can return irrelevant chunks for unsupported questions. The production pipeline now uses a separate evidence sufficiency assessment to distinguish supported, partially supported, and unsupported questions before answer generation. Further evaluation on a larger and more diverse dataset is still needed.

### Milestone 5 — Evidence Sufficiency Assessment and Production Integration

- [x] Evidence sufficiency evaluator using Ollama JSON responses
- [x] Three evidence verdicts: sufficient, partial, and insufficient
- [x] Structured response validation and assessment error handling
- [x] Qualified answer generation for partially supported questions
- [x] Abstention when retrieved context is insufficient
- [x] Evidence evaluation dataset with 14 questions
- [x] Evidence assessment evaluation with per-class metrics
- [x] Production integration into the RAG pipeline
- [x] Separate evidence assessment and answer generation providers
- [x] Pipeline and API-level tests
- [x] Real API integration tests with PostgreSQL and Ollama

**Evidence evaluation results**

- Evaluation questions: 14
- Accuracy: 1.0000
- False acceptance: 0
- False rejection: 0

These results are from a small, curated evaluation dataset and should not be interpreted as evidence of general reliability across unseen questions.

**Production behavior**

- Sufficient evidence: Generate a grounded answer.
- Partial evidence: Generate a qualified answer and explicitly identify missing information.
- Insufficient evidence: Return an abstention response without unsupported sources.

**Verification**

- Automated test suite: 57 passed
- Real API scenarios verified: supported, partially supported, and unsupported questions

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Basic application status |
| GET | `/health` | API health check |
| GET | `/health/db` | Database and pgvector health check |
| GET | `/search?q=...&k=5` | Semantic document search |
| POST | `/chat` | Generate an answer using retrieved document context |

### Chat Request

The `/chat` endpoint accepts a JSON request:

```json
{
  "question": "How long does delivery take outside Dhaka?",
  "k": 5
}
```

### Example cURL Request

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How long does delivery take outside Dhaka?",
    "k": 5
  }'
```

## Retrieval Evaluation

Run the test suite:

```bash
docker compose exec api pytest -q
```

Run the semantic retrieval evaluation:

```bash
docker compose exec api python -m app.evaluation.run_evaluation
```

Compare semantic and hybrid retrieval:

```bash
docker compose exec api python -m app.evaluation.compare_retrieval
```

The evaluation dataset is stored at:

```text
data/evaluation/retrieval_eval.json
```

Generated evaluation reports are written inside the API container under `/data/evaluation/` and are excluded from version control.

## Database Migration

The full-text search implementation requires the migration:

```text
backend/database/migrations/001_add_full_text_search.sql
```

For an existing database, apply it with:

```bash
docker compose exec -T db psql \
  -U commerceops \
  -d commerceops \
  < backend/database/migrations/001_add_full_text_search.sql
```

New database initialization also includes the full-text search column and GIN index in `backend/database/init.sql`.

## Planned Work

- Expand evidence evaluation with more diverse and challenging questions
- Improve evidence assessment robustness on unseen questions
- Evaluate retrieval and evidence assessment together on a larger benchmark
- Document ingestion API
- Next.js frontend and operations dashboard
- Business analytics and reporting
- Additional operational intelligence features
