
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
ORDER BY score DESC, d.filename, c.chunk_index
LIMIT %(k)s
"""


def search_chunks_keyword(
    connection: psycopg.Connection,
    query: str,
    k: int = 5,
) -> list[dict]:
    """Return chunks ranked by PostgreSQL full-text keyword relevance."""

    if not query or not query.strip():
        return []

    if k < 1:
        raise ValueError("k must be at least 1.")

    rows = connection.execute(
        KEYWORD_SEARCH_SQL,
        {"query": query, "k": k},
    ).fetchall()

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
