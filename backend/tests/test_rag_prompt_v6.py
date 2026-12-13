from app.rag.prompt import build_user_prompt


def test_legacy_assessment_prompt_format_is_preserved():
    assessment = {
        "requirements": [{
            "id": "R1",
            "requirement": "Delivery duration",
            "status": "supported",
            "evidence_quote": "Delivery takes 3-5 business days.",
        }]
    }

    prompt = build_user_prompt("How long?", [], assessment)

    assert "[R1] Delivery duration" in prompt
    assert "Status: supported" in prompt
    assert "Evidence: Delivery takes 3-5 business days." in prompt
    assert "Positive classification:" not in prompt


def test_v6_prompt_preserves_positive_and_negative_evidence():
    assessment = {
        "requirements": [{
            "id": "R1",
            "requirement": "Delivery outside Dhaka",
            "status": "partial",
            "positive_classification": "complete",
            "positive_evidence_quotes": [
                "Yes, we deliver outside Dhaka."
            ],
            "negative_classification": "contradicted",
            "negative_evidence_quotes": [
                "Outside Dhaka delivery is not available on Fridays."
            ],
            "evidence_relationship": "qualifies",
        }]
    }

    prompt = build_user_prompt("Do you deliver?", [], assessment)

    assert "Status: partial" in prompt
    assert "Positive classification: complete" in prompt
    assert "- Yes, we deliver outside Dhaka." in prompt
    assert "Negative classification: contradicted" in prompt
    assert "- Outside Dhaka delivery is not available on Fridays." in prompt
    assert "Evidence relationship: qualifies" in prompt


def test_v6_unsupported_requirement_can_show_not_specified_evidence():
    assessment = {
        "requirements": [{
            "id": "R1",
            "requirement": "Whether cash refunds are guaranteed",
            "status": "unsupported",
            "positive_classification": "none",
            "positive_evidence_quotes": [],
            "negative_classification": "not_specified",
            "negative_evidence_quotes": [
                "The policy does not specify a fixed cash-refund alternative."
            ],
            "evidence_relationship": None,
        }]
    }

    prompt = build_user_prompt("Are cash refunds guaranteed?", [], assessment)

    assert "Status: unsupported" in prompt
    assert "Positive evidence:\nNone selected." in prompt
    assert "Negative classification: not_specified" in prompt
    assert "- The policy does not specify a fixed cash-refund alternative." in prompt
