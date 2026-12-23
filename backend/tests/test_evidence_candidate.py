from app.rag.evidence_candidate import filter_temporal_candidates


def candidate(candidate_id, content):
    return {"id": candidate_id, "content": content}


def test_reporting_timeframe_selects_48_hour_evidence():
    candidates = [
        candidate("C018", "Customers should report damaged items within 48 hours."),
        candidate("C004", "Approved refunds are initiated within 5-7 business days."),
    ]

    result = filter_temporal_candidates(
        "The timeframe within which a damaged item must be reported",
        candidates,
    )

    assert [item["id"] for item in result] == ["C018"]


def test_replacement_approval_rejects_refund_and_process_durations():
    candidates = [
        candidate("C018", "Customers should report damaged items within 48 hours."),
        candidate("C004", "Approved refunds are initiated within 5-7 business days."),
        candidate("C019", "The support team reviews the report before deciding on a replacement or refund."),
    ]

    result = filter_temporal_candidates(
        "The duration required for replacement approval",
        candidates,
    )

    assert result == []


def test_non_temporal_requirement_bypasses_filter():
    candidates = [
        candidate("C005", "Inside Dhaka: BDT 70 per order."),
        candidate("C006", "Inside Dhaka: 2-3 business days after order confirmation."),
    ]

    result = filter_temporal_candidates(
        "The standard delivery fee inside Dhaka",
        candidates,
    )

    assert result == candidates


def test_reporting_timeframe_without_matching_evidence_returns_empty():
    candidates = [
        candidate("C004", "Approved refunds are initiated within 5-7 business days."),
        candidate("C019", "The support team reviews the report before deciding on a replacement."),
    ]

    result = filter_temporal_candidates(
        "The timeframe within which a damaged item must be reported",
        candidates,
    )

    assert result == []


def test_battery_life_requirement_bypasses_specialized_filter():
    candidates = [
        candidate("C001", "The headphones operate for up to 20 hours."),
        candidate("C002", "The product warranty lasts one year."),
    ]

    result = filter_temporal_candidates(
        "The operating time of the headphone battery",
        candidates,
    )

    assert result == candidates


def test_delivery_duration_requirement_bypasses_specialized_filter():
    candidates = [
        candidate("C001", "Standard delivery takes 2-3 business days."),
        candidate("C002", "The support team reviews delivery complaints."),
    ]

    result = filter_temporal_candidates(
        "The duration of standard delivery",
        candidates,
    )

    assert result == candidates


def test_temporal_gate_rejects_process_only_replacement_evidence():
    from app.rag.evidence_candidate import apply_temporal_evidence_gate

    requirements = [
        {
            "id": "R1",
            "requirement": "The duration required for replacement approval",
        }
    ]
    assessments = [
        {
            "id": "R1",
            "requirement": requirements[0]["requirement"],
            "status": "supported",
            "candidate_ids": ["C019"],
            "evidence_quotes": [
                "The support team reviews the report before deciding on a replacement."
            ],
        }
    ]

    result = apply_temporal_evidence_gate(requirements, assessments)

    assert result[0]["status"] == "unsupported"
    assert result[0]["candidate_ids"] == []
    assert result[0]["evidence_quotes"] == []


def test_temporal_gate_preserves_reporting_deadline():
    from app.rag.evidence_candidate import apply_temporal_evidence_gate

    requirements = [
        {
            "id": "R1",
            "requirement": "The timeframe within which a damaged item must be reported",
        }
    ]
    quote = "Customers should report damaged items within 48 hours."
    assessments = [
        {
            "id": "R1",
            "requirement": requirements[0]["requirement"],
            "status": "supported",
            "candidate_ids": ["C018"],
            "evidence_quotes": [quote],
        }
    ]

    result = apply_temporal_evidence_gate(requirements, assessments)

    assert result[0]["status"] == "supported"
    assert result[0]["candidate_ids"] == ["C018"]
    assert result[0]["evidence_quotes"] == [quote]


def test_temporal_gate_leaves_delivery_duration_unchanged():
    from app.rag.evidence_candidate import apply_temporal_evidence_gate

    requirements = [
        {
            "id": "R1",
            "requirement": "The duration of standard delivery",
        }
    ]
    assessments = [
        {
            "id": "R1",
            "requirement": requirements[0]["requirement"],
            "status": "supported",
            "candidate_ids": ["C001"],
            "evidence_quotes": [
                "Standard delivery takes 2-3 business days."
            ],
        }
    ]

    result = apply_temporal_evidence_gate(requirements, assessments)

    assert result == assessments


def test_temporal_gate_preserves_supported_status_when_valid_evidence_survives():
    from app.rag.evidence_candidate import apply_temporal_evidence_gate

    requirement = {
        "id": "R1",
        "requirement": "The timeframe within which a damaged item must be reported",
    }
    valid_quote = "Customers should report damaged items within 48 hours."
    irrelevant_quote = "Approved refunds are initiated within 5-7 business days."

    assessments = [
        {
            "id": "R1",
            "requirement": requirement["requirement"],
            "status": "supported",
            "candidate_ids": ["C018", "C004"],
            "evidence_quotes": [valid_quote, irrelevant_quote],
        }
    ]

    result = apply_temporal_evidence_gate(
        [requirement],
        assessments,
    )

    assert result[0]["status"] == "supported"
    assert result[0]["candidate_ids"] == ["C018"]
    assert result[0]["evidence_quotes"] == [valid_quote]

def test_reporting_period_phrasings_select_only_matching_deadline_evidence():
    candidates = [
        candidate("C001", "Customers should report damaged or incorrect items within 48 hours of delivery."),
        candidate("C002", "The report should include the order number and clear photographs of the item and packaging."),
        candidate("C003", "The support team reviews the report before deciding on a replacement or refund."),
        candidate("C004", "Approved refunds are initiated within 5-7 business days."),
    ]

    requirements = [
        "The period within which a customer must report a damaged or incorrect delivery",
        "Within what period must a customer report a damaged or incorrect delivery?",
    ]

    for requirement in requirements:
        result = filter_temporal_candidates(requirement, candidates)
        assert [item["id"] for item in result] == ["C001"]


def test_damaged_delivery_report_information_requirement_bypasses_temporal_filter():
    candidates = [
        candidate("C001", "Customers should report damaged items within 48 hours."),
        candidate("C002", "The report should include the order number and clear photographs of the item and packaging."),
    ]

    result = filter_temporal_candidates(
        "What information should accompany a damaged delivery report?",
        candidates,
    )

    assert result == candidates
