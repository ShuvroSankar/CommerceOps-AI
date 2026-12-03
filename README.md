
# CommerceOps AI

An AI-powered e-commerce operations platform
combining business analytics, document intelligence,
and retrieval-augmented generation.

## Technology Stack

- Next.js
- Python / FastAPI
- PostgreSQL
- pgvector
- Sentence Transformers
- Ollama
- Docker

## Current Development Status

Milestone 1: Infrastructure foundation

- [x] Project structure
- [x] Docker configuration
- [x] PostgreSQL with pgvector
- [x] Initial document schema
- [x] FastAPI health endpoints

## Getting Started

Start the services:

```bash
docker compose up --build -d
```

API documentation:

http://localhost:8000/docs

API health:

http://localhost:8000/health

Database health:

http://localhost:8000/health/db

## Project Goals

1. Document ingestion
2. Embedding generation
3. Semantic and hybrid retrieval
4. Grounded LLM responses
5. Retrieval evaluation
6. Full-stack dashboard

# CommerceOps-AI
