
import os

import psycopg
from fastapi import FastAPI, HTTPException

app = FastAPI(
    title="CommerceOps AI",
    description="AI-powered e-commerce operations platform",
    version="0.1.0",
)

DATABASE_URL = os.getenv("DATABASE_URL")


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

