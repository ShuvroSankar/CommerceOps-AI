
import psycopg


KEYWORD_SEARCH_SQL = """
SELECT
    d.filename,
    c.chunk_index,
    c.metadata ->> 'section' AS section,
    c.content,
    ts_rank_cd(
        c.search_vector,
        websearch_to_tsquery('english', %(query)s)
    ) AS score
FROM document_chunks AS c
JOIN documents AS d ON d.id = c.document_id
WHERE c.search_vector @@ websearch_to_tsquery('english', %(query)s)
  AND d.visibility = ANY(ARRAY['public']::text[])
ORDER BY score DESC, d.filename, c.chunk_index
LIMIT %(k)s
"""


def search_chunks_keyword(
    connection: psycopg.Connection,
    query: str,
    k: int = 5,
    allowed_visibility: tuple[str, ...] = ('public',),
) -> list[dict]:
    """Return chunks ranked by PostgreSQL full-text keyword relevance."""

    if not query or not query.strip():
        return []

    if k < 1:
        raise ValueError("k must be at least 1.")

    sql = KEYWORD_SEARCH_SQL
    params = {"query": query, "k": k}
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
