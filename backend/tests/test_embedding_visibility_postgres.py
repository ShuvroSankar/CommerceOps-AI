"""Opt-in PostgreSQL integration tests for document visibility preservation.

Requires TEST_DATABASE_URL pointing to a dedicated database whose name
contains "test". All test DDL and data are rolled back.
"""

import os
import uuid
from urllib.parse import urlsplit

import psycopg
import pytest
from psycopg import sql
from psycopg.types.json import Json

from app.embeddings.embed import store_document


def _test_database_url():
    value = os.getenv("TEST_DATABASE_URL")
    if not value:
        pytest.skip("Set TEST_DATABASE_URL to run PostgreSQL integration tests.")

    test_url = urlsplit(value)
    app_url = urlsplit(os.getenv("DATABASE_URL", ""))

    database_name = test_url.path.strip("/").split("/")[-1]

    if "test" not in database_name.lower():
        pytest.fail(
            "Safety check: TEST_DATABASE_URL database name must contain 'test'."
        )

    if (
        test_url.hostname,
        test_url.port,
        test_url.path,
    ) == (
        app_url.hostname,
        app_url.port,
        app_url.path,
    ):
        pytest.fail(
            "Safety check: TEST_DATABASE_URL must not point to DATABASE_URL."
        )

    return value


@pytest.fixture
def isolated_postgres():
    database_url = _test_database_url()
    connection = psycopg.connect(database_url)
    schema = "visibility_test_" + uuid.uuid4().hex

    try:
        connection.execute("BEGIN")
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
        connection.execute(
            sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema))
        )
        connection.execute(
            sql.SQL("SET LOCAL search_path TO {}, public").format(
                sql.Identifier(schema)
            )
        )

        connection.execute("""
            CREATE TABLE documents (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                filename VARCHAR(255) NOT NULL,
                content_type VARCHAR(100),
                sha256 CHAR(64) UNIQUE,
                metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                visibility TEXT NOT NULL DEFAULT 'public'
                    CHECK (visibility IN ('public', 'internal', 'restricted')),
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)

        connection.execute("""
            CREATE TABLE document_chunks (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                document_id UUID NOT NULL REFERENCES documents(id)
                    ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                embedding VECTOR(3),
                metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                UNIQUE(document_id, chunk_index)
            )
        """)

        yield connection

    finally:
        connection.rollback()
        connection.close()


def seed_document(connection, filename, sha256, visibility):
    return connection.execute(
        """
        INSERT INTO documents (filename, sha256, visibility, metadata)
        VALUES (%s, %s, %s, %s)
        RETURNING id
        """,
        (filename, sha256, visibility, Json({})),
    ).fetchone()[0]


def test_postgres_reindex_preserves_restricted_visibility(isolated_postgres):
    connection = isolated_postgres
    filename = "policies/restricted.txt"

    old_id = seed_document(
        connection, filename, "1" * 64, "restricted"
    )
    connection.execute(
        """
        INSERT INTO document_chunks
            (document_id, chunk_index, content, embedding, metadata)
        VALUES (%s, 0, %s, %s::vector, %s)
        """,
        (old_id, "Old restricted content", "[0.1,0.2,0.3]", Json({})),
    )

    store_document(
        connection,
        filename,
        [{
            "document_sha256": "2" * 64,
            "chunk_index": 0,
            "content": "Updated restricted content",
        }],
        [[0.1, 0.2, 0.3]],
    )

    documents = connection.execute(
        "SELECT sha256, visibility FROM documents WHERE filename = %s",
        (filename,),
    ).fetchall()

    assert len(documents) == 1
    assert documents[0][0].strip() == "2" * 64
    assert documents[0][1] == "restricted"

    chunks = connection.execute(
        """
        SELECT c.content
        FROM document_chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE d.filename = %s
        """,
        (filename,),
    ).fetchall()

    assert chunks == [("Updated restricted content",)]


def test_postgres_reindex_uses_most_restrictive_duplicate(isolated_postgres):
    connection = isolated_postgres
    filename = "policies/duplicate.txt"

    seed_document(connection, filename, "3" * 64, "public")
    seed_document(connection, filename, "4" * 64, "internal")
    seed_document(connection, filename, "5" * 64, "restricted")

    store_document(
        connection,
        filename,
        [{
            "document_sha256": "6" * 64,
            "chunk_index": 0,
            "content": "Replacement content",
        }],
        [[0.1, 0.2, 0.3]],
    )

    rows = connection.execute(
        "SELECT sha256, visibility FROM documents WHERE filename = %s",
        (filename,),
    ).fetchall()

    assert len(rows) == 1
    assert rows[0][0].strip() == "6" * 64
    assert rows[0][1] == "restricted"


def test_postgres_new_document_defaults_to_public(isolated_postgres):
    connection = isolated_postgres

    store_document(
        connection,
        "policies/new.txt",
        [{
            "document_sha256": "7" * 64,
            "chunk_index": 0,
            "content": "New public document",
        }],
        [[0.1, 0.2, 0.3]],
    )

    row = connection.execute(
        "SELECT visibility FROM documents WHERE filename = %s",
        ("policies/new.txt",),
    ).fetchone()

    assert row == ("public",)
