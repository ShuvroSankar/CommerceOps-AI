
import os

from app.embeddings.model import embed_query
from app.llm.ollama import OllamaProvider
from app.rag.evidence import assess_evidence
from app.rag.prompt import SYSTEM_PROMPT, build_user_prompt
from app.retrieval.search import search_chunks


INSUFFICIENT_EVIDENCE = (
    "I couldn't find enough information in the available documents "
    "to answer that question reliably."
)

MIN_RELEVANCE_SCORE = float(
    os.getenv("RAG_MIN_RELEVANCE_SCORE", "0.35")
)

PARTIAL_SYSTEM_PROMPT = SYSTEM_PROMPT + """

Additional rules for partially supported questions:

- Clearly state the facts that are explicitly supported by the context.
- Explicitly identify the material information that the context does not establish.
- Do not guess, estimate, or fill in missing information.
- Do not present a partial answer as a complete answer.
- Be clear about the limits of the available documentation.
"""


def generate_answer(
    connection,
    question: str,
    provider=None,
    k: int = 5,
    evidence_provider=None,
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

    # Assess the complete retrieved context before generating an answer.
    assessment = assess_evidence(
        question=question,
        results=results,
        provider=evidence_provider,
    )

    verdict = assessment["verdict"]

    if verdict == "insufficient":
        return {
            "answer": INSUFFICIENT_EVIDENCE,
            "sources": [],
        }

    user_prompt = build_user_prompt(question, results)

    if verdict == "partial":
        user_prompt += (
            "\nEvidence assessment:\n"
            f"{assessment['reason']}\n\n"
            "Provide only the information supported by the reference "
            "context. Explicitly explain what remains unspecified."
        )

        system_prompt = PARTIAL_SYSTEM_PROMPT

    else:
        system_prompt = SYSTEM_PROMPT

    # Generate the customer-facing answer independently of assessment.
    llm = provider or OllamaProvider()

    answer = llm.generate(
        system_prompt=system_prompt,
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

