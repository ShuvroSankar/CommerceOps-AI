
import logging
import os

from app.embeddings.model import embed_query
from app.llm.ollama import OllamaProvider
from app.rag.evidence import EvidenceAssessmentError, assess_evidence
from app.rag.prompt import SYSTEM_PROMPT, build_user_prompt
from app.retrieval.search import search_chunks

logger = logging.getLogger(__name__)

# One initial attempt plus exactly one retry.
MAX_ASSESSMENT_ATTEMPTS = 2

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
def _select_evidence_sources(results, assessment):
    """Return only chunks containing validated evidence quotes."""
    if not isinstance(assessment, dict):
        raise EvidenceAssessmentError("Assessment must be an object.")

    requirements = assessment.get("requirements")
    if not isinstance(requirements, list) or not requirements:
        raise EvidenceAssessmentError("Missing assessed requirements.")

    quotes = []
    for item in requirements:
        if not isinstance(item, dict):
            raise EvidenceAssessmentError("Invalid assessed requirement.")

        status = item.get("status")
        quote = item.get("evidence_quote")

        if status == "unsupported":
            if quote is not None:
                raise EvidenceAssessmentError(
                    "Unsupported requirements must not contain quotes."
                )
            continue

        if status not in {"supported", "partial", "contradicted"}:
            raise EvidenceAssessmentError("Invalid requirement status.")

        if not isinstance(quote, str) or not quote.strip():
            raise EvidenceAssessmentError("Missing evidence quote.")

        quotes.append(quote.strip())

    if not quotes:
        raise EvidenceAssessmentError("No attributable evidence quotes.")

    sources = []
    for result in results:
        content = result.get("content", "")
        if isinstance(content, str) and any(q in content for q in quotes):
            sources.append({
                "source": result["source"],
                "section": result.get("section"),
                "chunk_index": result["chunk_index"],
                "score": result["score"],
            })

    if not sources:
        raise EvidenceAssessmentError("No retrieved source matches the quotes.")

    return sources


def _assess_with_retry(question, results, provider):
    """Run the evidence assessor, retrying once on a validation failure.

    Returns (assessment, attempts). The assessment is None when every
    attempt failed validation. Provider errors (timeouts, connection
    failures) are not retried and propagate to the caller.
    """
    for attempt in range(1, MAX_ASSESSMENT_ATTEMPTS + 1):
        try:
            assessment = assess_evidence(
                question=question,
                results=results,
                provider=provider,
            )
            return assessment, attempt
        except EvidenceAssessmentError as error:
            logger.warning(
                "Evidence assessment attempt %d/%d failed: %s",
                attempt,
                MAX_ASSESSMENT_ATTEMPTS,
                error,
            )

    return None, MAX_ASSESSMENT_ATTEMPTS

def generate_answer(
    connection,
    question: str,
    provider=None,
    k: int = 5,
    evidence_provider=None,
    include_evaluation_trace: bool = False,
) -> dict:
    """
    Generate an answer grounded in retrieved documents.

    By default, returns only the customer-facing answer and sources.
    When include_evaluation_trace=True, also returns internal retrieval
    context and evidence-assessment information for benchmark evaluation.
    """

    def build_result(answer, sources, results, verdict, attempts=0):
        response = {
            "answer": answer,
            "sources": sources,
        }

        if include_evaluation_trace:
            response["evaluation_trace"] = {
                "evidence_verdict": verdict,
                "assessment_attempts": attempts,
                "retrieved_context": [
                    {
                        "source": result["source"],
                        "section": result.get("section"),
                        "content": result["content"],
                        "score": result["score"],
                    }
                    for result in results
                ],
            }

        return response

    # Embed the question and retrieve relevant document chunks.
    query_vector = embed_query(question)
    results = search_chunks(connection, query_vector, k)

    # No retrieved evidence.
    if not results:
        return build_result(
            INSUFFICIENT_EVIDENCE,
            [],
            results,
            "no_results",
        )

    # Reject retrieval results whose best match is too weak.
    if results[0]["score"] < MIN_RELEVANCE_SCORE:
        return build_result(
            INSUFFICIENT_EVIDENCE,
            [],
            results,
            "low_relevance",
        )

    # Assess the complete retrieved context before generating an answer.
    assessment, attempts = _assess_with_retry(
        question, results, evidence_provider
    )

    # Assessment failed validation twice: abstain, never guess.
    if assessment is None:
        return build_result(
            INSUFFICIENT_EVIDENCE,
            [],
            results,
            "assessment_error",
            attempts,
        )

    if not isinstance(assessment, dict):
        assessment = {}

    verdict = assessment.get("verdict")

    if verdict == "insufficient":
        return build_result(
            INSUFFICIENT_EVIDENCE,
            [],
            results,
            verdict,
            attempts,
        )

    if verdict not in {"sufficient", "partial"}:
        logger.warning("Invalid evidence assessment verdict; abstaining.")
        return build_result(
            INSUFFICIENT_EVIDENCE,
            [],
            results,
            "assessment_error",
            attempts,
        )

    try:
        sources = _select_evidence_sources(results, assessment)
    except EvidenceAssessmentError as error:
        logger.warning("Evidence source attribution failed: %s", error)
        return build_result(
            INSUFFICIENT_EVIDENCE,
            [],
            results,
            "assessment_error",
            attempts,
        )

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


    return build_result(
        answer,
        sources,
        results,
        verdict,
        attempts,
    )

