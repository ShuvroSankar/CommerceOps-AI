from app.rag.evidence_two_pass_selective import (
    select_relevant_negative_candidates,
)


def candidate(candidate_id, content):
    return {
        "id": candidate_id,
        "content": content,
    }


def test_payment_policy_unrelated_exclusion_is_filtered():
    candidates = [
        candidate("C007", "- bKash."),
        candidate("C008", "- Nagad."),
        candidate(
            "C017",
            "The policy does not specify installment plans, "
            "foreign-currency payments, cryptocurrency, "
            "bank-transfer payments, or a separate COD service fee.",
        ),
    ]

    result = select_relevant_negative_candidates(
        "A list of mobile financial services accepted as payment methods.",
        candidates,
        positive_candidate_ids={"C007", "C008"},
    )

    assert result == []


def test_positive_delivery_line_is_excluded_from_negative_candidates():
    candidates = [
        candidate(
            "C006",
            "- Outside Dhaka: 4-6 business days after order confirmation.",
        ),
        candidate(
            "C020",
            "The standard policy does not specify same-day delivery, "
            "express delivery charges, international shipping, "
            "delivery time slots, or compensation for late delivery.",
        ),
    ]

    result = select_relevant_negative_candidates(
        "The standard delivery time outside Dhaka.",
        candidates,
        positive_candidate_ids={"C006"},
    )

    assert result == []


def test_late_delivery_compensation_exclusion_is_retained():
    candidates = [
        candidate(
            "C020",
            "The standard policy does not specify same-day delivery, "
            "express delivery charges, international shipping, "
            "delivery time slots, or compensation for late delivery.",
        ),
    ]

    result = select_relevant_negative_candidates(
        "The compensation provided for late delivery outside Dhaka.",
        candidates,
        positive_candidate_ids=set(),
    )

    assert [item["id"] for item in result] == ["C020"]


def test_positive_promotional_code_line_is_excluded():
    candidates = [
        candidate(
            "C008",
            "- Unless the promotion states otherwise, "
            "only one promotional code may be used per order.",
        ),
    ]

    result = select_relevant_negative_candidates(
        "The number of promotional codes that can normally be used per order.",
        candidates,
        positive_candidate_ids={"C008"},
    )

    assert result == []


def test_referral_reward_exclusion_is_retained():
    candidates = [
        candidate(
            "C015",
            "The policy does not specify a permanent site-wide discount, "
            "a fixed student discount, a referral reward, "
            "or a guaranteed discount for repeat customers.",
        ),
    ]

    result = select_relevant_negative_candidates(
        "The referral reward offered.",
        candidates,
        positive_candidate_ids=set(),
    )

    assert [item["id"] for item in result] == ["C015"]


def test_email_address_is_not_negative_evidence_for_email_requirement():
    candidates = [
        candidate(
            "C007",
            "- Customers can also email support@morrow.example.",
        ),
        candidate(
            "C016",
            "The support policy does not specify a guaranteed response "
            "time, a telephone hotline, live chat availability, "
            "or 24-hour support.",
        ),
    ]

    result = select_relevant_negative_candidates(
        "The email address customers can use to contact support.",
        candidates,
        positive_candidate_ids={"C007"},
    )

    assert result == []


def test_hotline_exclusion_is_retained():
    candidates = [
        candidate(
            "C016",
            "The support policy does not specify a guaranteed response "
            "time, a telephone hotline, live chat availability, "
            "or 24-hour support.",
        ),
    ]

    result = select_relevant_negative_candidates(
        "The telephone hotline number for support.",
        candidates,
        positive_candidate_ids=set(),
    )

    assert [item["id"] for item in result] == ["C016"]


def test_negative_candidate_cannot_cross_requirement_boundary():
    from app.rag.evidence_two_pass_selective import (
        enforce_negative_candidate_eligibility,
    )

    candidates = [
        candidate("C020", "The policy does not specify compensation.")
    ]

    negative = {
        "R1": {
            "classification": "not_specified",
            "candidate_ids": ["C020"],
            "evidence_quotes": ["The policy does not specify compensation."],
        },
        "R2": {
            "classification": "not_specified",
            "candidate_ids": ["C020"],
            "evidence_quotes": ["The policy does not specify compensation."],
        },
    }

    result = enforce_negative_candidate_eligibility(
        negative,
        {
            "R1": set(),
            "R2": {"C020"},
        },
        candidates,
    )

    assert result["R1"]["classification"] == "none"
    assert result["R1"]["candidate_ids"] == []
    assert result["R1"]["evidence_quotes"] == []

    assert result["R2"]["classification"] == "not_specified"
    assert result["R2"]["candidate_ids"] == ["C020"]
    assert result["R2"]["evidence_quotes"] == [
        "The policy does not specify compensation."
    ]


def test_empty_filtered_negative_evidence_becomes_none():
    from app.rag.evidence_two_pass_selective import (
        enforce_negative_candidate_eligibility,
    )

    candidates = [
        candidate("C016", "The policy does not specify a telephone hotline.")
    ]

    negative = {
        "R1": {
            "classification": "not_specified",
            "candidate_ids": ["C016"],
            "evidence_quotes": [
                "The policy does not specify a telephone hotline."
            ],
        }
    }

    result = enforce_negative_candidate_eligibility(
        negative,
        {"R1": set()},
        candidates,
    )

    assert result["R1"]["classification"] == "none"
    assert result["R1"]["candidate_ids"] == []
    assert result["R1"]["evidence_quotes"] == []
