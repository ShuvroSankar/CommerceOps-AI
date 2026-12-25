
import os
import secrets
import logging

import psycopg
from pydantic import BaseModel, Field
from fastapi import Depends, FastAPI, Header, HTTPException, Query

from app.embeddings.model import embed_query
from app.rag.pipeline import generate_answer
from app.llm.ollama import LLMProviderError
from app.retrieval.search import search_chunks
from app.rbac import DemoContext, get_demo_context, require_permission

logger = logging.getLogger(__name__)

app = FastAPI(
    title="CommerceOps AI",
    description="AI-powered e-commerce operations platform",
    version="0.1.0",
)

DATABASE_URL = os.getenv("DATABASE_URL")


def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")):
    configured_key = os.getenv("API_KEY")

    if not configured_key:
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured.",
        )

    if not x_api_key or not secrets.compare_digest(x_api_key.encode('utf-8'), configured_key.encode('utf-8')):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key.",
        )


def require_chat_enabled():
    if os.getenv("ENABLE_CHAT", "false").strip().lower() not in {"1", "true", "yes", "on"}:
        raise HTTPException(
            status_code=403,
            detail="Chat is disabled.",
        )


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


@app.get("/health/db", dependencies=[Depends(require_api_key)])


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
    except Exception:
        logger.exception("Database health check failed")
        raise HTTPException(
            status_code=503,
            detail="Database connection is currently unavailable.",
        )


@app.get("/documents", dependencies=[Depends(require_api_key)])
def list_documents(context: DemoContext = Depends(require_permission("documents:search"))):
    try:
        with psycopg.connect(DATABASE_URL) as connection:
            rows = connection.execute("""
                SELECT
                    d.filename,
                    d.content_type,
                    COUNT(dc.id) AS chunk_count,
                    d.created_at,
                    d.metadata ->> 'embedding_model' AS embedding_model,
                    d.visibility
                FROM documents AS d
                LEFT JOIN document_chunks AS dc
                    ON dc.document_id = d.id
                WHERE d.visibility = ANY(%s)
                GROUP BY d.id
                ORDER BY d.filename;
            """, (list(context.allowed_visibility),)).fetchall()

        return {
            "total_documents": len(rows),
            "total_chunks": sum(row[2] for row in rows),
            "documents": [
                {
                    "filename": row[0],
                    "content_type": row[1],
                    "chunk_count": row[2],
                    "created_at": row[3].isoformat() if row[3] else None,
                    "embedding_model": row[4],
                    "visibility": row[5],
                    "status": "indexed",
                }
                for row in rows
            ],
        }
    except Exception:
        logger.exception("Document inventory request failed")
        raise HTTPException(
            status_code=503,
            detail="Document inventory is currently unavailable.",
        )


@app.get("/search", dependencies=[Depends(require_api_key)])
def search(
    q: str = Query(..., min_length=1, max_length=500),
    k: int = Query(5, ge=1, le=20),
    context: DemoContext = Depends(require_permission("documents:search")),
):
    try:
        query_vector = embed_query(q)

        with psycopg.connect(DATABASE_URL) as connection:
            if context.allowed_visibility == ("public",):
                results = search_chunks(connection, query_vector, k)
            else:
                results = search_chunks(connection, query_vector, k, allowed_visibility=context.allowed_visibility)

    except Exception:
        logger.exception("Search request failed")
        raise HTTPException(
            status_code=503,
            detail="Search is currently unavailable.",
        )

    return {
        "query": q,
        "k": k,
        "results": results,
    }


@app.post("/chat", dependencies=[Depends(require_api_key), Depends(require_chat_enabled)])
def chat(request: ChatRequest, context: DemoContext = Depends(require_permission("chat:ask"))):
    try:
        with psycopg.connect(DATABASE_URL) as connection:
            result = generate_answer(
                connection=connection,
                question=request.question,
                k=request.k,
                allowed_visibility=context.allowed_visibility,
            )

        return {
            "question": request.question,
            **result,
        }

    except LLMProviderError:
        logger.exception("Language model request failed")
        raise HTTPException(
            status_code=503,
            detail="Language model is currently unavailable.",
        )

    except Exception:
        logger.exception("Chat request failed")
        raise HTTPException(
            status_code=503,
            detail="Chat service is currently unavailable.",
        )



@app.get("/rbac/me", dependencies=[Depends(require_api_key)])
def rbac_me(context: DemoContext = Depends(get_demo_context)):
    return {
        "role": context.role,
        "permissions": sorted(context.permissions),
        "allowed_visibility": list(context.allowed_visibility),
        "is_demo": True,
        "notice": "Demo role selection is not authentication.",
    }


@app.get("/rbac/check", dependencies=[Depends(require_api_key)])
def rbac_check(
    permission: str = Query(..., min_length=1, max_length=64),
    context: DemoContext = Depends(get_demo_context),
):
    from app.rbac import ALL_PERMISSIONS
    if permission not in ALL_PERMISSIONS:
        raise HTTPException(status_code=400, detail="Unknown permission.")
    return {"role": context.role, "permission": permission, "allowed": permission in context.permissions}
