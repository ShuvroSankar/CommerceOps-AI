import pytest

from app.rag.evidence_two_pass_v6 import reconcile_selective_evidence

SILENT = "The policy does not specify same-day delivery."
REFUSAL = "We do not offer same-day delivery."


def resolve(quote, positive="none", negative="none"):
    def item(kind):
        quotes = [] if kind == "none" else [quote]
        return {"classification": kind, "candidate_ids": ["C1"] if quotes else [],
                "evidence_quotes": quotes}

    requirement = {"id": "R1", "requirement": "Whether same-day delivery is available"}
    return reconcile_selective_evidence(
        [requirement], {"R1": item(positive)}, {"R1": item(negative)}
    )[0]


@pytest.mark.parametrize("positive, negative", [
    ("complete", "none"), ("none", "contradicted"), ("complete", "contradicted"),
])
def test_silence_does_not_resolve_a_requirement(positive, negative):
    result = resolve(SILENT, positive, negative)
    assert result["status"] == "unsupported"
    assert result["positive_evidence_quotes"] == []


def test_explicit_refusal_still_resolves():
    assert resolve(REFUSAL, negative="contradicted")["status"] == "contradicted"
    assert resolve(REFUSAL, positive="complete")["status"] == "supported"


def test_document_title_alone_is_not_evidence():
    assert resolve("MORROW MARKET", positive="complete")["status"] == "unsupported"
    assert resolve("- bKash.", positive="complete")["status"] == "supported"
