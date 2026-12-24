# CommerceOps AI

An AI-powered e-commerce operations platform combining business analytics, document intelligence, and retrieval-augmented generation (RAG).

The current implementation focuses on document ingestion, semantic and keyword retrieval, retrieval evaluation, and grounded answers to e-commerce customer questions.

## Technology Stack

- **Backend:** Python, FastAPI
- **Database:** PostgreSQL, pgvector
- **Embeddings:** Configurable Sentence Transformers or ONNX Runtime (`all-MiniLM-L6-v2`, 384 dimensions)
- **Full-text Search:** PostgreSQL Full-Text Search
- **LLM:** Ollama (`qwen2.5:3b`)
- **Infrastructure:** Docker, Docker Compose
- **Frontend:** Next.js, React, TypeScript

## Embedding Runtime

The application supports two embedding backends, selected with `EMBEDDING_BACKEND`:

- `sentence-transformers` (default): uses Sentence Transformers and is intended for development and reference evaluation.
- `onnx`: uses ONNX Runtime with the bundled ONNX model and tokenizer for CPU inference without installing PyTorch or Sentence Transformers in the production image.

Both backends produce normalized 384-dimensional embeddings. This dimension must remain consistent with the PostgreSQL `VECTOR(384)` schema. Configure the backend before starting the API process.

The production image sets `EMBEDDING_BACKEND=onnx`, `ONNX_MODEL_PATH=/model/model.onnx`, and `ONNX_TOKENIZER_PATH=/model/tokenizer.json`. The model and tokenizer assets are copied into the image during the build.

### ONNX Parity Verification

The ONNX runtime was compared against Sentence Transformers using 50 benchmark questions:

| Check | Result |
|---|---:|
| Tokenizer input parity | 50/50 identical |
| Minimum embedding cosine similarity | 0.99999994 |
| Maximum absolute embedding difference | 1.94e-7 |
| Top-5 retrieval rankings | 50/50 identical |

These results establish parity on this benchmark, not general retrieval accuracy or production reliability on unseen data.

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


### Milestone 6 — Evidence Evaluation Robustness

- [x] Expanded evidence evaluation dataset from 14 to 50 questions
- [x] Added supported, partially supported, and unsupported scenarios
- [x] Improved evidence assessment prompt with classification rules and examples
- [x] Added robust evaluation metrics and confusion matrix
- [x] Added per-class precision, recall, and F1 scores
- [x] Added false acceptance and false rejection measurements
- [x] Added assessment error handling and evaluation coverage
- [x] Added automated tests for evidence evaluation

**Evaluation configuration**

- Evaluation questions: 50
- Supported: 20
- Partially supported: 13
- Unsupported: 17

**Evidence evaluation results**

| Metric | Result |
|---|---:|
| Successfully evaluated | 50/50 |
| Evaluation coverage | 100% |
| Classification accuracy | 100% |
| Assessment errors | 0 |
| False acceptance | 0 |
| False rejection | 0 |

**Verification**

- Automated test suite: 62 passed

These results are from a curated benchmark. They demonstrate performance on the included scenarios, not guaranteed reliability on unseen questions. A larger held-out evaluation is still needed.

### Milestone 7 — Answer Quality Evaluation

- [x] 12-case answer-quality benchmark
- [x] Coverage of supported, partially supported, and unsupported questions
- [x] LLM-based evaluation of correctness, groundedness, and completeness
- [x] Abstention quality evaluation
- [x] Expected-source coverage measurement
- [x] Evaluation reporting and automated tests
- [x] Manual-review candidates for potentially unsupported claims

**Run the benchmark**

```bash
docker compose exec api python -m app.evaluation.evaluate_answer_quality
```

**Latest benchmark results**

| Metric | Result |
|---|---:|
| Questions evaluated | 12/12 |
| Evaluation coverage | 100% |
| Evidence-verdict outcome accuracy | 100% |
| Correctness | 1.50/2 |
| Groundedness | 1.58/2 |
| Completeness | 1.42/2 |
| Abstention quality | 2.00/2 |
| Average source coverage | 2.00/2 |

**Limitations**

This is a small, curated benchmark, not a measure of general reliability on unseen questions. The answer generator and LLM judge both currently use `qwen2.5:3b`, so the evaluation is not independent. Potentially forbidden claims are recorded as manual-review candidates, not automatically confirmed. Judge-reported unsupported claims also require review.

Outcome accuracy measures whether the pipeline selected the expected answer, qualified-answer, or abstention outcome; it does not independently measure the factual accuracy of every generated answer.
### Milestone 8 — Source Attribution Safeguards and Exploratory Generalization Evaluation

- [x] Validate evidence-assessment structure before answer generation
- [x] Require exact evidence quotes for supported and partially supported requirements
- [x] Reject unsupported requirements that contain an evidence quote
- [x] Attribute returned sources only to retrieved chunks containing validated evidence quotes
- [x] Abstain when evidence cannot be attributed to retrieved sources
- [x] Add regression tests for malformed assessments and duplicate matching evidence
- [x] Verify the backend test suite after integration

**Implementation verification**

- Commit: `a38390e` — `Add evidence-backed source attribution safeguards`
- Automated backend tests: 159 passed
- Changed implementation files: `backend/app/rag/pipeline.py` and `backend/tests/test_rag_pipeline.py`

The safeguard filters returned source metadata using exact quote matches against retrieved chunks. It does not independently prove that a quote semantically supports a claim; that judgment still depends on the evidence assessor. The answer generator continues to receive the retrieved context, while returned source metadata is restricted to matching evidence.

**Exploratory generalization evaluation**

A frozen 60-question Morrow Market benchmark was used to compare evidence-assessment architectures. It contains 20 supported, 20 partially supported, and 20 unsupported questions, using the same frozen retrieval results for the compared experiments. The two-pass selective assessor underwent multiple prompt and label iterations against this same 60-case benchmark. These results are tuned exploratory results, not independent validation.

| Metric | Two-stage | Two-pass selective (exploratory) |
|---|---:|---:|
| Evaluation coverage | 78.33% | 100% |
| All-case accuracy | 70.00% | 86.67% |
| False acceptance / 40 non-sufficient cases | 7.50% | 0% |
| Unsupported false acceptance / 20 | 0% | 0% |
| False rejection / 20 supported cases | 10.00% | 25.00% |
| Exact quote integrity | 100% | 100% |
| Mean latency | 4.29 s | 8.37 s |

The two-stage assessment produced valid results for 47 of 60 cases; 13 cases (21.7%) produced assessment errors. In the production-integrated pipeline, assessment failures are converted into abstentions. Retry behavior has not been evaluated; the fixed temperature and seed do not establish whether retries would reproduce the same failures.

The two-stage architecture remains the production-integrated approach. The two-pass selective result is exploratory: despite its higher measured accuracy and zero false acceptance in this benchmark, its false-rejection rate was higher. Its dedicated offline integrity audit checked 80 requirements and 240 quotes, finding zero integrity errors and 100% exact quote validity. This verifies candidate ID mapping and exact source quotation integrity, not semantic relevance, entailment, or classification correctness.

**Evaluation limitations**

These architecture results evaluate evidence assessment against frozen retrieved context; they are not an end-to-end evaluation of the complete `generate_answer` pipeline or the source-attribution change in commit `a38390e`. The existing 12-question answer-quality report predates that commit and must not be treated as validation of the new safeguard.

The benchmark is limited in size and domain. Its results do not establish production reliability on unseen customer questions. No additional LLM experiments are included in this milestone.

---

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
  -H "X-API-Key: $API_KEY" \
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

## Production ONNX Docker Image

Build the production API image from the repository root:

```bash
docker build -f backend/Dockerfile.production -t commerceops-api:onnx .
```

Run the image against an existing PostgreSQL database with the required schema and pgvector extension:

```bash
docker run -d --name commerceops-production -p 8002:8000 -e DATABASE_URL="$DATABASE_URL" -e API_KEY="$API_KEY" -e ENABLE_CHAT=false commerceops-api:onnx
```


`DATABASE_URL` must point to a reachable PostgreSQL database with the required schema and pgvector extension. Set `API_KEY` to a strong deployment-specific secret. Never commit secrets or bake them into the image.

Chat is disabled in this example. Enable it only after configuring and verifying the Ollama provider and access controls.

The image runs as a non-root user and includes a Docker health check for `/health`. This checks API availability, not database readiness.

Verify the API:

```bash
curl http://localhost:8002/health
```

Protected endpoints require `-H "X-API-Key: $API_KEY"`.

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
- Prepare the controlled public demo and document deployment requirements
- Business analytics and reporting
- Additional operational intelligence features

## Current Implementation and Local Setup

This section supplements the milestone history above with current operational instructions.

### Local development

Requirements:
- Docker and Docker Compose
- Node.js and npm
- Ollama running locally with `qwen2.5:3b` available

From the repository root:

    cp .env.example .env
    docker compose up --build -d
    docker compose ps
    curl -fsS http://localhost:8000/health

Ensure Ollama is running locally and the `qwen2.5:3b` model is available.

### Backend tests

Focused V6 tests:

    docker compose exec -T api pytest -q tests/test_evidence_two_pass_v6.py

Full backend suite:

    docker compose exec -T -e RAG_EVIDENCE_ASSESSOR=legacy api pytest -q

### Frontend

See `frontend/README.md` for frontend setup instructions.
