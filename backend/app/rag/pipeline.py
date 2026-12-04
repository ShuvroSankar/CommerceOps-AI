
import os

from app.embeddings.model import embed_query
from app.llm.ollama import OllamaProvider
from app.rag.prompt import SYSTEM_PROMPT, build_user_prompt
from app.retrieval.search import search_chunks


INSUFFICIENT_EVIDENCE = (
    "I couldn't find enough information in the available documents "
    "to answer that question reliably."
)

MIN_RELEVANCE_SCORE = float(
    os.getenv("RAG_MIN_RELEVANCE_SCORE", "0.35")
)


def generate_answer(
    connection,
    question: str,
    provider=None,
    k: int = 5,
) -> dict:
    query_vector = embed_query(question)
    results = search_chunks(connection, query_vector, k)

    if not results:
        return {
            "answer": INSUFFICIENT_EVIDENCE,
            "sources": [],
        }

    # Reject retrieval results whose best match is too weak.
    if results[0]["score"] < MIN_RELEVANCE_SCORE:
        return {
            "answer": INSUFFICIENT_EVIDENCE,
            "sources": [],
        }

    user_prompt = build_user_prompt(question, results)
    llm = provider or OllamaProvider()

    answer = llm.generate(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
    )

    sources = [
        {
            "source": result["source"],
            "section": result.get("section"),
            "chunk_index": result["chunk_index"],
            "score": result["score"],
        }
        for result in results
    ]

    return {
        "answer": answer,
        "sources": sources,
    }

