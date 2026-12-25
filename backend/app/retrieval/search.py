import psycopg

from app.embeddings.model import to_vector_literal

SEARCH_SQL = """
SELECT
    d.filename,
    c.chunk_index,
    c.metadata ->> 'section' AS section,
    c.content,
    1 - (c.embedding <=> %(vector)s::vector) AS score
FROM document_chunks AS c
JOIN documents AS d ON d.id = c.document_id
WHERE c.embedding IS NOT NULL
  AND d.visibility = ANY(ARRAY['public']::text[])
ORDER BY c.embedding <=> %(vector)s::vector
LIMIT %(k)s
"""


def search_chunks(
    connection: psycopg.Connection,
    query_vector: list[float],
    k: int = 5,
    allowed_visibility: tuple[str, ...] = ('public',),
) -> list[dict]:
    """Return the k chunks closest to the query by cosine similarity."""
    sql = SEARCH_SQL
    params = {"vector": to_vector_literal(query_vector), "k": k}
    if tuple(allowed_visibility) != ("public",):
        sql = sql.replace("d.visibility = ANY(ARRAY['public']::text[])", "d.visibility = ANY(%(allowed_visibility)s)", 1)
        params["allowed_visibility"] = list(allowed_visibility)
    rows = connection.execute(sql, params).fetchall()

    return [
        {
            "source": filename,
            "chunk_index": chunk_index,
            "section": section,
            "content": content,
            "score": round(float(score), 4),
        }
        for filename, chunk_index, section, content, score in rows
    ]
