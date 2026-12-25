import json
import os
from collections import defaultdict
from pathlib import Path

import psycopg
from psycopg.types.json import Json

from app.embeddings.model import MODEL_NAME, embed_texts, to_vector_literal

CHUNKS_PATH = Path(
    os.getenv("DATA_PROCESSED_DIR", "/data/processed")
) / "chunks.json"

CONTENT_TYPES = {
    ".txt": "text/plain",
    ".pdf": "application/pdf",
}

INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON document_chunks
    USING hnsw (embedding vector_cosine_ops);
"""


def load_chunks(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def group_by_source(chunks: list[dict]) -> dict[str, list[dict]]:
    """Group chunks by source file, ordered by chunk_index."""
    groups: dict[str, list[dict]] = defaultdict(list)

    for chunk in chunks:
        groups[chunk["source"]].append(chunk)

    return {
        source: sorted(items, key=lambda item: item["chunk_index"])
        for source, items in groups.items()
    }


def content_type_for(source: str) -> str:
    return CONTENT_TYPES.get(Path(source).suffix.lower(), "application/octet-stream")


def store_document(
    connection: psycopg.Connection,
    source: str,
    chunks: list[dict],
    vectors: list[list[float]],
) -> None:
    """
    Replace one document and its chunks.

    Safe to re-run: unchanged files are updated in place, and a file whose
    content changed (new sha256) replaces its old row so that stale chunks
    never show up in search.
    """
    sha256 = chunks[0]["document_sha256"]

    # Preserve the most restrictive existing visibility when replacing a file.
    # This also handles any legacy duplicate rows for the same filename safely.
    existing = connection.execute(
        """
        SELECT visibility
        FROM documents
        WHERE filename = %s
        ORDER BY CASE visibility
            WHEN 'restricted' THEN 3
            WHEN 'internal' THEN 2
            ELSE 1
        END DESC
        LIMIT 1
        """,
        (source,),
    ).fetchone()

    visibility = existing[0] if existing else "public"

    # Same filename, different content: drop the outdated version.
    connection.execute(
        "DELETE FROM documents WHERE filename = %s AND sha256 <> %s",
        (source, sha256),
    )

    document_id = connection.execute(
        """
        INSERT INTO documents
            (filename, content_type, sha256, metadata, visibility)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (sha256) DO UPDATE
            SET filename = EXCLUDED.filename,
                content_type = EXCLUDED.content_type,
                metadata = EXCLUDED.metadata
        RETURNING id
        """,
        (
            source,
            content_type_for(source),
            sha256,
            Json({"embedding_model": MODEL_NAME}),
            visibility,
        ),
    ).fetchone()[0]

    connection.execute(
        "DELETE FROM document_chunks WHERE document_id = %s",
        (document_id,),
    )

    rows = [
        (
            document_id,
            chunk["chunk_index"],
            chunk["content"],
            to_vector_literal(vector),
            Json({"source": source, "section": chunk.get("section")}),
        )
        for chunk, vector in zip(chunks, vectors)
    ]

    with connection.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO document_chunks
                (document_id, chunk_index, content, embedding, metadata)
            VALUES (%s, %s, %s, %s::vector, %s)
            """,
            rows,
        )


def run_embedding(
    chunks_path: Path = CHUNKS_PATH,
    database_url: str | None = None,
) -> int:
    database_url = database_url or os.getenv("DATABASE_URL")

    if not database_url:
        raise RuntimeError("DATABASE_URL is not set")

    if not chunks_path.exists():
        raise FileNotFoundError(
            f"{chunks_path} not found. Run: python -m app.ingestion.run"
        )

    chunks = load_chunks(chunks_path)

    if not chunks:
        print("No chunks to embed.")
        return 0

    groups = group_by_source(chunks)

    # Embed everything first, then write in a single transaction.
    ordered = [chunk for items in groups.values() for chunk in items]
    vectors = embed_texts([chunk["content"] for chunk in ordered])

    vectors_by_source: dict[str, list[list[float]]] = {}
    position = 0

    for source, items in groups.items():
        vectors_by_source[source] = vectors[position:position + len(items)]
        position += len(items)

    with psycopg.connect(database_url) as connection:
        for source, items in groups.items():
            store_document(connection, source, items, vectors_by_source[source])
            print(f"{source}: {len(items)} chunks embedded")

        connection.execute(INDEX_SQL)

    print(f"\nTotal chunks stored: {len(ordered)}")
    return len(ordered)


if __name__ == "__main__":
    run_embedding()
