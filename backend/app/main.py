
import os

import psycopg
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException, Query

from app.embeddings.model import embed_query
from app.rag.pipeline import generate_answer
from app.llm.ollama import LLMProviderError
from app.retrieval.search import search_chunks

app = FastAPI(
    title="CommerceOps AI",
    description="AI-powered e-commerce operations platform",
    version="0.1.0",
)

DATABASE_URL = os.getenv("DATABASE_URL")


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=20)


@app.get("/")
def root():
    return {
        "application": "CommerceOps AI",
        "version": "0.1.0",
        "status": "running",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "api",
    }


@app.get("/health/db")
def database_health():
    try:
        with psycopg.connect(DATABASE_URL) as connection:
            with connection.cursor() as cursor:
                cursor.execute("""
                    SELECT
                        version(),
                        extversion
                    FROM pg_extension
                    WHERE extname = 'vector';
                """)
                result = cursor.fetchone()

                if result is None:
                    raise HTTPException(
                        status_code=503,
                        detail="pgvector extension is not enabled",
                    )

                return {
                    "status": "healthy",
                    "database": "connected",
                    "pgvector": "enabled",
                    "pgvector_version": result[1],
                }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=f"Database connection failed: {str(error)}",
        )


@app.get("/search")
def search(
    q: str = Query(..., min_length=1, max_length=500),
    k: int = Query(5, ge=1, le=20),
):
    try:
        query_vector = embed_query(q)

        with psycopg.connect(DATABASE_URL) as connection:
            results = search_chunks(connection, query_vector, k)

    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=f"Search failed: {str(error)}",
        )

    return {
        "query": q,
        "k": k,
        "results": results,
    }


@app.post("/chat")
def chat(request: ChatRequest):
    try:
        with psycopg.connect(DATABASE_URL) as connection:
            result = generate_answer(
                connection=connection,
                question=request.question,
                k=request.k,
            )

        return {
            "question": request.question,
            **result,
        }

    except LLMProviderError as error:
        raise HTTPException(
            status_code=503,
            detail=f"Language model unavailable: {str(error)}",
        )

    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=f"Chat request failed: {str(error)}",
        )

