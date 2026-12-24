from app.rag.evidence_two_pass_v6 import select_relevant_negative_candidates
from app.rag.evidence_two_pass_v6 import validate_positive_selection

import json

from app.rag.evidence_two_pass_v6 import classify_positive_coverage
from app.rag.evidence_two_pass_v6 import V6_REQUIREMENT_EXTRACTION_PROMPT


def test_v6_requirement_extraction_prompt_preserves_process_question_intent():
    prompt = V6_REQUIREMENT_EXTRACTION_PROMPT

    assert "what must happen before X" in prompt
    assert "required event, action, or condition" in prompt
    assert "one possible mechanism" in prompt
    assert "verification or" in prompt
    assert (
        "The required condition before dispatch of an online-paid order"
    ) in prompt
    assert "does not automatically ask for a purchase date" in prompt
    assert (
        "Whether online payment verification has been completed "
        "before dispatch"
    ) in prompt


class FakeProvider:
    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return json.dumps({"coverage": "complete"})


def test_classifier_receives_only_selected_evidence():
    evidence = [
        {
            "id": "C001",
            "source": "return_policy.txt",
            "section": "Damaged Items",
            "line_index": 3,
            "content": "Report damaged items within 48 hours.",
        }
    ]
    provider = FakeProvider()

    result = classify_positive_coverage(
        question="When must damaged items be reported?",
        requirement="The reporting timeframe.",
        evidence_items=evidence,
        provider=provider,
    )

    assert result == "complete"
    payload = json.loads(provider.calls[0]["user_prompt"])
    assert payload["positive_evidence"] == evidence
    assert "source_context" not in payload
    assert "48 hours" in provider.calls[0]["user_prompt"]


def test_empty_evidence_skips_provider():
    provider = FakeProvider()

    result = classify_positive_coverage(
        question="What is the support hotline?",
        requirement="The customer-support hotline number.",
        evidence_items=[],
        provider=provider,
    )

    assert result == "none"
    assert provider.calls == []


from app.rag.evidence_two_pass_v6 import (
    enforce_positive_attribute_match,
    enforce_temporal_positive_coverage,
)


def test_delivery_company_name_alone_does_not_identify_assigned_provider():
    requirement = (
        "Which delivery company is assigned to an order"
    )
    positive = {
        "classification": "complete",
        "candidate_ids": ["C021"],
        "evidence_quotes": ["MORROW MARKET"],
    }

    result = enforce_positive_attribute_match(requirement, positive)

    assert result["classification"] == "none"
    assert result["candidate_ids"] == []
    assert result["evidence_quotes"] == []


def test_generic_delivery_partner_mention_does_not_identify_provider():
    requirement = (
        "Which delivery company is assigned to an order"
    )
    positive = {
        "classification": "complete",
        "candidate_ids": ["C_DELIVERY"],
        "evidence_quotes": [
            "Customers receive a notification when an order is "
            "handed to the delivery partner."
        ],
    }

    result = enforce_positive_attribute_match(requirement, positive)

    assert result["classification"] == "none"
    assert result["candidate_ids"] == []
    assert result["evidence_quotes"] == []


def test_explicitly_named_delivery_partner_is_preserved():
    requirement = (
        "Which delivery company is assigned to an order"
    )
    quote = "The delivery partner assigned to the order is FastShip."
    positive = {
        "classification": "complete",
        "candidate_ids": ["C_PROVIDER"],
        "evidence_quotes": [quote],
    }

    result = enforce_positive_attribute_match(requirement, positive)

    assert result["candidate_ids"] == ["C_PROVIDER"]
    assert result["evidence_quotes"] == [quote]


def test_explicit_delivered_by_company_is_preserved():
    requirement = (
        "Which delivery company is assigned to an order"
    )
    quote = "Orders are delivered by FastShip."
    positive = {
        "classification": "complete",
        "candidate_ids": ["C_PROVIDER"],
        "evidence_quotes": [quote],
    }

    result = enforce_positive_attribute_match(requirement, positive)

    assert result["candidate_ids"] == ["C_PROVIDER"]
    assert result["evidence_quotes"] == [quote]


def test_reporting_timeframe_uses_direct_48_hour_evidence():
    requirement = "The timeframe within which a damaged item must be reported"
    positive = {
        "classification": "none",
        "candidate_ids": ["C018"],
        "evidence_quotes": [
            "- Customers should report an item that arrives damaged or incorrect within 48 hours of delivery."
        ],
    }

    result = enforce_temporal_positive_coverage(requirement, positive)

    assert result["classification"] == "complete"
    assert result["candidate_ids"] == ["C018"]


def test_standard_delivery_fees_do_not_support_express_charge():
    requirement = "The express delivery charge"
    positive = {
        "classification": "partial",
        "candidate_ids": ["C011", "C012", "C013"],
        "evidence_quotes": [
            "DELIVERY CHARGES:",
            "- Inside Dhaka: BDT 70 per order.",
            "- Outside Dhaka: BDT 120 per order.",
        ],
    }

    result = enforce_positive_attribute_match(requirement, positive)

    assert result["classification"] == "none"
    assert result["candidate_ids"] == []
    assert result["evidence_quotes"] == []


def test_temporal_filter_keeps_candidate_ids_aligned_with_quotes():
    requirement = "The timeframe within which a damaged item must be reported"
    positive = {
        "classification": "none",
        "candidate_ids": ["C018", "C019"],
        "evidence_quotes": [
            "Customers should report damaged items within 48 hours.",
            "The report should include photographs.",
        ],
    }

    result = enforce_temporal_positive_coverage(requirement, positive)

    assert result["classification"] == "complete"
    assert result["candidate_ids"] == ["C018"]
    assert result["evidence_quotes"] == [
        "Customers should report damaged items within 48 hours."
    ]


def test_explicit_warranty_exclusion_completely_answers_coverage_question():
    from app.rag.evidence_two_pass_v6 import (
        enforce_explicit_exclusion_coverage,
    )

    requirement = (
        "Whether accidental damage is covered by the warranty policy"
    )
    positive = {
        "classification": "none",
        "candidate_ids": ["C019"],
        "evidence_quotes": [
            "- Accidental damage, liquid damage, unauthorized repairs, "
            "and normal cosmetic wear are not covered."
        ],
    }

    result = enforce_explicit_exclusion_coverage(requirement, positive)

    assert result["classification"] == "complete"
    assert result["candidate_ids"] == ["C019"]
    assert result["evidence_quotes"] == positive["evidence_quotes"]


def test_unrelated_not_specified_statement_does_not_answer_coverage_question():
    from app.rag.evidence_two_pass_v6 import (
        enforce_explicit_exclusion_coverage,
    )

    requirement = (
        "Whether accidental damage is covered by the warranty policy"
    )
    positive = {
        "classification": "none",
        "candidate_ids": ["C020"],
        "evidence_quotes": [
            "The policy does not specify a fixed repair completion time."
        ],
    }

    result = enforce_explicit_exclusion_coverage(requirement, positive)

    assert result["classification"] == "none"
    assert result["candidate_ids"] == []
    assert result["evidence_quotes"] == []


def test_unrelated_durations_do_not_support_power_bank_recharge_time():
    requirement = "The time required to fully recharge the Compact Power Bank"
    positive = {
        "classification": "complete",
        "candidate_ids": ["C017", "C024", "C040", "C051"],
        "evidence_quotes": [
            "Battery Life: Up to 8 hours on the lowest brightness setting.",
            "- Outside Dhaka: 4-6 business days after order confirmation.",
            "- Approved refunds are initiated within 5-7 business days after inspection.",
            "Warranty: 12 months from the delivery date.",
        ],
    }

    from app.rag.evidence_two_pass_v6 import enforce_positive_attribute_match

    result = enforce_positive_attribute_match(requirement, positive)

    assert result["classification"] == "none"
    assert result["candidate_ids"] == []
    assert result["evidence_quotes"] == []


def test_direct_recharge_duration_is_accepted():
    requirement = "The time required to fully recharge the Compact Power Bank"
    positive = {
        "classification": "none",
        "candidate_ids": ["C006"],
        "evidence_quotes": [
            "The Compact Power Bank takes approximately 3 hours to fully recharge."
        ],
    }

    from app.rag.evidence_two_pass_v6 import enforce_positive_attribute_match

    result = enforce_positive_attribute_match(requirement, positive)

    assert result["classification"] == "complete"
    assert result["candidate_ids"] == ["C006"]


def test_recovers_region_fee_under_delivery_charges_heading():
    from app.rag.evidence_two_pass_v6 import recover_labelled_delivery_charge

    candidates = [
        {
            "id": "C008",
            "source": "policies/shipping_policy.txt",
            "source_index": 1,
            "line_index": 8,
            "content": "DELIVERY CHARGES:",
        },
        {
            "id": "C010",
            "source": "policies/shipping_policy.txt",
            "source_index": 1,
            "line_index": 10,
            "content": "- Outside Dhaka: BDT 120 per order.",
        },
    ]
    positive = {
        "classification": "none",
        "candidate_ids": [],
        "evidence_quotes": [],
    }

    result = recover_labelled_delivery_charge(
        "The standard delivery charge outside Dhaka",
        positive,
        candidates,
    )

    assert result["candidate_ids"] == ["C008", "C010"]
    assert result["evidence_quotes"] == [
        "DELIVERY CHARGES:",
        "- Outside Dhaka: BDT 120 per order.",
    ]


def test_does_not_recover_regional_fee_without_charge_heading():
    from app.rag.evidence_two_pass_v6 import recover_labelled_delivery_charge

    candidates = [
        {
            "id": "C010",
            "source": "policies/shipping_policy.txt",
            "source_index": 1,
            "line_index": 10,
            "content": "- Outside Dhaka: BDT 120 per order.",
        },
    ]
    positive = {
        "classification": "none",
        "candidate_ids": [],
        "evidence_quotes": [],
    }

    result = recover_labelled_delivery_charge(
        "The standard delivery charge outside Dhaka",
        positive,
        candidates,
    )

    assert result == positive


def test_support_hours_filter_keeps_hours_and_closure_qualification():
    from app.rag.evidence_two_pass_v6 import filter_support_hours_evidence

    positive = {
        "classification": "partial",
        "candidate_ids": ["C010", "C011", "C012", "C013"],
        "evidence_quotes": [
            "- Support hours are 9:00 AM to 6:00 PM Bangladesh Standard Time.",
            "- The support team is closed on Fridays and public holidays.",
            "RESPONSE HANDLING:",
            "- Requests are reviewed in the order received.",
        ],
    }

    result = filter_support_hours_evidence(
        "Customer support operating hours in Bangladesh Standard Time",
        positive,
    )

    assert result["candidate_ids"] == ["C010", "C011"]
    assert result["evidence_quotes"] == positive["evidence_quotes"][:2]


def test_support_hours_filter_leaves_other_requirements_unchanged():
    from app.rag.evidence_two_pass_v6 import filter_support_hours_evidence

    positive = {
        "classification": "partial",
        "candidate_ids": ["C010"],
        "evidence_quotes": ["Some unrelated evidence."],
    }

    result = filter_support_hours_evidence(
        "The standard delivery charge outside Dhaka",
        positive,
    )

    assert result == positive


def test_delivery_charge_does_not_trigger_recharge_time_filter():
    from app.rag.evidence_two_pass_v6 import enforce_positive_attribute_match

    positive = {
        "classification": "complete",
        "candidate_ids": ["C008", "C010"],
        "evidence_quotes": [
            "DELIVERY CHARGES:",
            "- Outside Dhaka: BDT 120 per order.",
        ],
    }

    result = enforce_positive_attribute_match(
        "The standard delivery charge outside Dhaka",
        positive,
    )

    assert result == positive


def test_capacity_recovery_adds_matching_product_name():
    from app.rag.evidence_two_pass_v6 import (
        recover_product_identity_for_capacity,
    )

    candidates = [
        {
            "id": "C003",
            "source": "products/product_catalog.txt",
            "source_index": 1,
            "content": "Name: Trail Daypack",
        },
        {
            "id": "C006",
            "source": "products/product_catalog.txt",
            "source_index": 1,
            "content": "Description: 18-litre water-resistant backpack with a padded laptop sleeve.",
        },
    ]
    positive = {
        "classification": "none",
        "candidate_ids": ["C006"],
        "evidence_quotes": [candidates[1]["content"]],
    }

    result = recover_product_identity_for_capacity(
        "The capacity of the Trail Daypack",
        positive,
        candidates,
    )

    assert result["candidate_ids"] == ["C006", "C003"]
    assert result["evidence_quotes"] == [
        candidates[1]["content"],
        candidates[0]["content"],
    ]


def test_capacity_recovery_rejects_product_name_from_another_record():
    from app.rag.evidence_two_pass_v6 import (
        recover_product_identity_for_capacity,
    )

    candidates = [
        {
            "id": "C003",
            "source": "products/product_catalog.txt",
            "source_index": 2,
            "content": "Name: Trail Daypack",
        },
        {
            "id": "C006",
            "source": "products/product_catalog.txt",
            "source_index": 1,
            "content": "Description: 18-litre water-resistant backpack.",
        },
    ]
    positive = {
        "classification": "none",
        "candidate_ids": ["C006"],
        "evidence_quotes": [candidates[1]["content"]],
    }

    result = recover_product_identity_for_capacity(
        "The capacity of the Trail Daypack",
        positive,
        candidates,
    )

    assert result == positive


def test_named_product_capacity_evidence_is_complete_without_llm():
    evidence = [
        {
            "id": "C006",
            "source": "products/product_catalog.txt",
            "section": "PRODUCT: MM-BAG-330",
            "line_index": 6,
            "content": "Description: 18-litre water-resistant backpack.",
        },
        {
            "id": "C003",
            "source": "products/product_catalog.txt",
            "section": "PRODUCT: MM-BAG-330",
            "line_index": 3,
            "content": "Name: Trail Daypack",
        },
    ]
    provider = FakeProvider()

    result = classify_positive_coverage(
        question="What is the capacity of the Trail Daypack?",
        requirement="The capacity of the Trail Daypack",
        evidence_items=evidence,
        provider=provider,
    )

    assert result == "complete"
    assert provider.calls == []


def test_explicit_policy_coverage_recognizes_five_direct_answers():
    cases = [
        (
            "Which specific mobile financial services are accepted as payment methods",
            ["ACCEPTED PAYMENT METHODS:", "- bKash.", "- Nagad."],
        ),
        (
            "The timing of when the order tracking link is sent to customers",
            ["A tracking link is sent by SMS after an order is handed to the delivery partner."],
        ),
        (
            "The stage at which a customer can request order cancellation",
            ["Customers may request cancellation before the order is handed to the delivery partner."],
        ),
        (
            "Customer support operating hours in Bangladesh Standard Time",
            ["Support hours are 9:00 AM to 6:00 PM Bangladesh Standard Time.",
             "The support team is closed on Fridays and public holidays."],
        ),
        (
            "The event or date on which a promotional code must be entered to receive its discount",
            ["A promotional code must be entered at checkout before the order is placed."],
        ),
    ]

    for requirement, quotes in cases:
        provider = FakeProvider()
        evidence = [
            {"id": f"C{i}", "source": "policy.txt", "section": None,
             "line_index": i, "content": quote}
            for i, quote in enumerate(quotes)
        ]
        result = classify_positive_coverage(
            question=requirement,
            requirement=requirement,
            evidence_items=evidence,
            provider=provider,
        )
        assert result == "complete", requirement
        assert provider.calls == [], requirement

def test_normal_promotional_code_limit_is_complete_with_exception_preserved():
    from app.rag.evidence_two_pass_v6 import has_complete_explicit_policy_coverage

    requirement = (
        "The maximum number of promotional codes that may be applied to one order"
    )
    evidence = [
        {
            "id": "C008",
            "source": "policy.txt",
            "section": None,
            "line_index": 8,
            "content": (
                "Unless the promotion states otherwise, only one "
                "promotional code may be used per order."
            ),
        }
    ]

    assert has_complete_explicit_policy_coverage(requirement, evidence)

def test_incomplete_mobile_payment_evidence_uses_classifier():
    provider = FakeProvider()
    evidence = [
        {"id": "C001", "source": "payment.txt", "section": None,
         "line_index": 5, "content": "ACCEPTED PAYMENT METHODS:"},
        {"id": "C002", "source": "payment.txt", "section": None,
         "line_index": 6, "content": "- bKash."},
    ]
    result = classify_positive_coverage(
        question="Which mobile financial services are accepted?",
        requirement="Which specific mobile financial services are accepted as payment methods",
        evidence_items=evidence,
        provider=provider,
    )
    assert result == "complete"
    assert len(provider.calls) == 1


def test_relevant_not_specified_evidence_produces_partial_requirement():
    from app.rag.evidence_two_pass_v6 import reconcile_selective_evidence

    requirements = [
        {"id": "R1", "requirement": "Whether a cash-refund alternative is guaranteed"}
    ]
    positive = {
        "R1": {
            "classification": "none",
            "candidate_ids": [],
            "evidence_quotes": [],
        }
    }
    negative = {
        "R1": {
            "classification": "not_specified",
            "candidate_ids": ["C007"],
            "evidence_quotes": [
                "The policy does not specify a guaranteed refund arrival date, "
                "a fixed cash-refund alternative, or a restocking fee."
            ],
        }
    }

    result = reconcile_selective_evidence(
        requirements,
        positive,
        negative,
        relationships={"R1": "compatible"},
    )

    assert result[0]["status"] == "unsupported"


def test_unrelated_not_specified_evidence_remains_unsupported():
    from app.rag.evidence_two_pass_v6 import reconcile_selective_evidence

    requirements = [
        {"id": "R1", "requirement": "Whether a cash-refund alternative is guaranteed"}
    ]
    positive = {
        "R1": {
            "classification": "none",
            "candidate_ids": [],
            "evidence_quotes": [],
        }
    }
    negative = {
        "R1": {
            "classification": "not_specified",
            "candidate_ids": ["C008"],
            "evidence_quotes": [
                "The policy does not specify a fixed repair completion time."
            ],
        }
    }

    result = reconcile_selective_evidence(
        requirements,
        positive,
        negative,
        relationships={"R1": "unrelated"},
    )

    assert result[0]["status"] == "unsupported"



def test_original_payment_method_recovery_replaces_irrelevant_selection():
    from app.rag.evidence_two_pass_v6 import (
        recover_original_payment_method_evidence,
    )

    candidates = [
        {
            "id": "C015",
            "content": "A return request must be submitted through the customer support form.",
        },
        {
            "id": "C005",
            "content": "Refunds are sent to the original payment method whenever possible.",
        },
    ]
    positive = {
        "classification": "none",
        "candidate_ids": ["C015"],
        "evidence_quotes": [candidates[0]["content"]],
    }

    result = recover_original_payment_method_evidence(
        "Whether refunds are sent to the original payment method",
        positive,
        candidates,
    )

    assert result["candidate_ids"] == ["C005"]
    assert result["evidence_quotes"] == [candidates[1]["content"]]


def test_original_payment_method_recovery_does_not_affect_other_requirements():
    from app.rag.evidence_two_pass_v6 import (
        recover_original_payment_method_evidence,
    )

    positive = {
        "classification": "none",
        "candidate_ids": ["C015"],
        "evidence_quotes": ["A return request must be submitted through the customer support form."],
    }

    result = recover_original_payment_method_evidence(
        "Whether a restocking fee is charged",
        positive,
        [
            {
                "id": "C005",
                "content": "Refunds are sent to the original payment method whenever possible.",
            }
        ],
    )

    assert result == positive



def test_positive_selection_rejects_standalone_policy_heading():
    requirements = [
        {"id": "R1", "requirement": "Whether a restocking fee is charged"}
    ]
    candidates = [
        {
            "id": "C015",
            "content": "DISCOUNTS AND PROMOTIONS POLICY",
        }
    ]
    response = {
        "assessments": [
            {"id": "R1", "candidate_ids": ["C015"]}
        ]
    }

    result = validate_positive_selection(
        response, requirements, candidates
    )

    assert result["R1"]["candidate_ids"] == []
    assert result["R1"]["evidence_quotes"] == []


def test_positive_selection_keeps_concise_answer_bearing_line():
    requirements = [
        {"id": "R1", "requirement": "The product stock status"}
    ]
    candidates = [
        {
            "id": "C005",
            "content": "Stock Status: In Stock",
        }
    ]
    response = {
        "assessments": [
            {"id": "R1", "candidate_ids": ["C005"]}
        ]
    }

    result = validate_positive_selection(
        response, requirements, candidates
    )

    assert result["R1"]["candidate_ids"] == ["C005"]
    assert result["R1"]["evidence_quotes"] == [
        "Stock Status: In Stock"
    ]


def test_positive_selection_keeps_original_payment_method_evidence():
    requirements = [
        {
            "id": "R1",
            "requirement": "Whether refunds go to the original payment method",
        }
    ]
    candidates = [
        {
            "id": "C005",
            "content": (
                "Refunds are sent to the original payment method "
                "whenever possible."
            ),
        }
    ]
    response = {
        "assessments": [
            {"id": "R1", "candidate_ids": ["C005"]}
        ]
    }

    result = validate_positive_selection(
        response, requirements, candidates
    )

    assert result["R1"]["candidate_ids"] == ["C005"]

def test_positive_selection_rejects_standalone_policy_heading():
    requirements = [
        {"id": "R1", "requirement": "Whether a restocking fee is charged"}
    ]
    candidates = [
        {
            "id": "C015",
            "content": "DISCOUNTS AND PROMOTIONS POLICY",
        }
    ]
    response = {
        "assessments": [
            {"id": "R1", "candidate_ids": ["C015"]}
        ]
    }

    result = validate_positive_selection(
        response, requirements, candidates
    )

    assert result["R1"]["candidate_ids"] == []
    assert result["R1"]["evidence_quotes"] == []


def test_positive_selection_keeps_concise_answer_bearing_line():
    requirements = [
        {"id": "R1", "requirement": "The product stock status"}
    ]
    candidates = [
        {
            "id": "C005",
            "content": "Stock Status: In Stock",
        }
    ]
    response = {
        "assessments": [
            {"id": "R1", "candidate_ids": ["C005"]}
        ]
    }

    result = validate_positive_selection(
        response, requirements, candidates
    )

    assert result["R1"]["candidate_ids"] == ["C005"]
    assert result["R1"]["evidence_quotes"] == [
        "Stock Status: In Stock"
    ]


def test_positive_selection_keeps_original_payment_method_evidence():
    requirements = [
        {
            "id": "R1",
            "requirement": "Whether refunds go to the original payment method",
        }
    ]
    candidates = [
        {
            "id": "C005",
            "content": (
                "Refunds are sent to the original payment method "
                "whenever possible."
            ),
        }
    ]
    response = {
        "assessments": [
            {"id": "R1", "candidate_ids": ["C005"]}
        ]
    }

    result = validate_positive_selection(
        response, requirements, candidates
    )

    assert result["R1"]["candidate_ids"] == ["C005"]

def test_unrelated_dispatch_cancellation_exclusion_is_filtered():
    requirement = (
        "The duration of time tracking information becomes available "
        "after dispatch notification"
    )
    candidates = [
        {
            "id": "C019",
            "content": (
                "The policy does not specify a guaranteed cancellation "
                "approval time, a dispatch cutoff hour, or the ability "
                "to edit an order after it has been handed to the "
                "delivery partner."
            ),
        }
    ]

    result = select_relevant_negative_candidates(
        requirement,
        candidates,
        positive_candidate_ids=set(),
    )

    assert result == []


def test_tracking_refresh_exclusion_is_retained():
    requirement = (
        "The frequency with which tracking information is refreshed"
    )
    candidates = [
        {
            "id": "C100",
            "content": (
                "The policy does not specify the frequency with which "
                "tracking information is refreshed."
            ),
        }
    ]

    result = select_relevant_negative_candidates(
        requirement,
        candidates,
        positive_candidate_ids=set(),
    )

    assert [item["id"] for item in result] == ["C100"]


def test_guaranteed_response_time_negative_evidence_is_retained():
    requirement = (
        "Whether the customer-support policy guarantees a response time"
    )
    candidates = [
        {
            "id": "C016",
            "content": (
                "The support policy does not specify a guaranteed "
                "response time, a telephone hotline, live chat "
                "availability, or 24-hour support."
            ),
        }
    ]

    result = select_relevant_negative_candidates(
        requirement,
        candidates,
        positive_candidate_ids=set(),
    )

    assert [item["id"] for item in result] == ["C016"]

def test_negative_candidate_remains_eligible_when_preselected_as_positive():
    requirement = (
        "Whether the customer-support policy guarantees a response time"
    )
    candidates = [
        {
            "id": "C016",
            "content": (
                "The support policy does not specify a guaranteed "
                "response time, a telephone hotline, live chat "
                "availability, or 24-hour support."
            ),
        }
    ]

    result = select_relevant_negative_candidates(
        requirement,
        candidates,
        positive_candidate_ids={"C016"},
    )

    assert [item["id"] for item in result] == ["C016"]


def test_explicitly_unspecified_guaranteed_response_time_resolves_requirement():
    from app.rag.evidence_two_pass_v6 import reconcile_selective_evidence

    requirements = [
        {
            "id": "R1",
            "requirement": (
                "Whether the customer-support policy guarantees a response time"
            ),
        }
    ]
    positive = {
        "R1": {
            "classification": "none",
            "candidate_ids": [],
            "evidence_quotes": [],
        }
    }
    negative = {
        "R1": {
            "classification": "not_specified",
            "candidate_ids": ["C016"],
            "evidence_quotes": [
                "The support policy does not specify a guaranteed response time, "
                "a telephone hotline, live chat availability, or 24-hour support."
            ],
        }
    }

    result = reconcile_selective_evidence(
        requirements,
        positive,
        negative,
    )

    assert result[0]["status"] == "supported"
def test_british_spelling_instalment_matches_negative_evidence():
    requirement = (
        "Whether the payment policy offers instalment plans"
    )

    candidates = [
        {
            "id": "C017",
            "content": (
                "The policy does not specify installment plans, "
                "foreign-currency payments, cryptocurrency, "
                "bank-transfer payments, or a separate COD service fee."
            ),
        }
    ]

    result = select_relevant_negative_candidates(
        requirement,
        candidates,
        positive_candidate_ids=set(),
    )

    assert [item["id"] for item in result] == ["C017"]
def _assert_explicit_policy_omission_is_supported(requirement, quote):
    from app.rag.evidence_two_pass_v6 import reconcile_selective_evidence

    requirements = [
        {"id": "R1", "requirement": requirement}
    ]
    positive = {
        "R1": {
            "classification": "none",
            "candidate_ids": [],
            "evidence_quotes": [],
        }
    }
    negative = {
        "R1": {
            "classification": "not_specified",
            "candidate_ids": ["C_TEST"],
            "evidence_quotes": [quote],
        }
    }

    result = reconcile_selective_evidence(
        requirements,
        positive,
        negative,
    )

    assert result[0]["status"] == "supported"


def test_explicitly_unspecified_instalment_plans_resolves_requirement():
    _assert_explicit_policy_omission_is_supported(
        "Whether the payment policy specifies instalment plans",
        "The policy does not specify installment plans, foreign-currency "
        "payments, cryptocurrency, bank-transfer payments, or a separate "
        "COD service fee.",
    )


def test_explicitly_unspecified_same_day_delivery_resolves_requirement():
    _assert_explicit_policy_omission_is_supported(
        "Whether the shipping policy specifies same-day delivery",
        "The standard policy does not specify same-day delivery, express "
        "delivery charges, international shipping, delivery time slots, "
        "or compensation for late delivery.",
    )


def test_explicitly_unspecified_express_delivery_charge_resolves_requirement():
    _assert_explicit_policy_omission_is_supported(
        "Whether the shipping policy specifies an express-delivery charge",
        "The standard policy does not specify same-day delivery, express "
        "delivery charges, international shipping, delivery time slots, "
        "or compensation for late delivery.",
    )

def test_policy_omission_does_not_establish_feature_availability():
    from app.rag.evidence_two_pass_v6 import reconcile_selective_evidence

    requirements = [
        {"id": "R1", "requirement": "Whether the store offers installment plans"}
    ]
    positive = {
        "R1": {
            "classification": "none",
            "candidate_ids": [],
            "evidence_quotes": [],
        }
    }
    negative = {
        "R1": {
            "classification": "not_specified",
            "candidate_ids": ["C_TEST"],
            "evidence_quotes": [
                "The policy does not specify installment plans."
            ],
        }
    }

    result = reconcile_selective_evidence(requirements, positive, negative)
    assert result[0]["status"] == "unsupported"


def test_standalone_uppercase_colon_headings_are_rejected():

    from app.rag.evidence_two_pass_v6 import is_standalone_heading

    assert is_standalone_heading("ACCEPTED PAYMENT METHODS:")
    assert is_standalone_heading("EXCLUSIONS:")


def test_uppercase_answer_bearing_line_is_not_a_heading():

    from app.rag.evidence_two_pass_v6 import is_standalone_heading

    assert not is_standalone_heading("DELIVERY STATUS: DELAYED")
    assert not is_standalone_heading("Stock Status: In Stock")


def test_explicitly_unspecified_cod_fee_resolves_requirement():

    _assert_explicit_policy_omission_is_supported(
        "Whether the payment policy specifies a separate cash-on-delivery fee",
        "The policy does not specify installment plans, foreign-currency "
        "payments, cryptocurrency, bank-transfer payments, or a separate "
        "COD service fee.",
    )


def test_policy_offer_wording_matches_explicit_instalment_omission():

    _assert_explicit_policy_omission_is_supported(
        "Whether the payment policy offers instalment plans",
        "The policy does not specify installment plans.",
    )


def test_recover_accepted_payment_methods_from_labelled_section():
    from app.rag.evidence_two_pass_v6 import recover_accepted_payment_methods

    candidates = [
        {"id": "C004", "source": "payment.txt", "source_index": 1, "line_index": 5, "content": "ACCEPTED PAYMENT METHODS:"},
        {"id": "C005", "source": "payment.txt", "source_index": 1, "line_index": 6, "content": "- Cash on delivery (COD)."},
        {"id": "C006", "source": "payment.txt", "source_index": 1, "line_index": 7, "content": "- Visa and Mastercard credit or debit cards."},
        {"id": "C007", "source": "payment.txt", "source_index": 1, "line_index": 8, "content": "- bKash."},
        {"id": "C008", "source": "payment.txt", "source_index": 1, "line_index": 9, "content": "- Nagad."},
        {"id": "C009", "source": "payment.txt", "source_index": 1, "line_index": 10, "content": "ONLINE PAYMENTS:"},
        {"id": "C010", "source": "payment.txt", "source_index": 1, "line_index": 11, "content": "- Payment confirmation is required."},
    ]
    positive = {
        "classification": "none",
        "candidate_ids": [],
        "evidence_quotes": [],
    }

    result = recover_accepted_payment_methods(
        "Payment methods listed as available at checkout",
        positive,
        candidates,
    )

    assert result["candidate_ids"] == ["C004", "C005", "C006", "C007", "C008"]
    assert result["evidence_quotes"] == [
        item["content"] for item in candidates[:5]
    ]


def test_recover_warranty_exclusions_preserves_qualifications():
    from app.rag.evidence_two_pass_v6 import recover_warranty_exclusions

    candidates = [
        {"id": "C018", "source": "warranty.txt", "source_index": 2, "line_index": 15, "content": "EXCLUSIONS:"},
        {"id": "C019", "source": "warranty.txt", "source_index": 2, "line_index": 16, "content": "- Accidental damage, liquid damage, unauthorized repairs, and normal cosmetic wear are not covered."},
        {"id": "C020", "source": "warranty.txt", "source_index": 2, "line_index": 17, "content": "- Consumable accessories are not covered unless a product listing explicitly says otherwise."},
        {"id": "C021", "source": "warranty.txt", "source_index": 2, "line_index": 18, "content": "COVERED ISSUES:"},
        {"id": "C022", "source": "warranty.txt", "source_index": 2, "line_index": 19, "content": "- Manufacturing defects are covered."},
    ]
    positive = {
        "classification": "none",
        "candidate_ids": [],
        "evidence_quotes": [],
    }

    result = recover_warranty_exclusions(
        "Which kinds of product issues are excluded from standard warranty coverage",
        positive,
        candidates,
    )

    assert result["candidate_ids"] == ["C018", "C019", "C020"]
    assert result["evidence_quotes"] == [
        item["content"] for item in candidates[:3]
    ]
    assert "unless a product listing explicitly says otherwise" in result["evidence_quotes"][2]


def test_labelled_policy_recoveries_ignore_unrelated_requirements():
    from app.rag.evidence_two_pass_v6 import (
        recover_accepted_payment_methods,
        recover_warranty_exclusions,
    )

    candidates = [
        {"id": "C001", "source": "policy.txt", "source_index": 1, "line_index": 1, "content": "ACCEPTED PAYMENT METHODS:"},
        {"id": "C002", "source": "policy.txt", "source_index": 1, "line_index": 2, "content": "- bKash."},
    ]
    positive = {
        "classification": "none",
        "candidate_ids": [],
        "evidence_quotes": [],
    }

    assert recover_accepted_payment_methods(
        "What is the delivery timeframe?", positive, candidates
    ) == positive

    assert recover_warranty_exclusions(
        "What is the delivery timeframe?", positive, candidates
    ) == positive


def test_labelled_policy_sections_receive_complete_coverage():
    from app.rag.evidence_two_pass_v6 import has_complete_explicit_policy_coverage

    payment_evidence = [
        {"content": "ACCEPTED PAYMENT METHODS:"},
        {"content": "- Cash on delivery (COD)."},
        {"content": "- Visa and Mastercard credit or debit cards."},
        {"content": "- bKash."},
        {"content": "- Nagad."},
    ]
    warranty_evidence = [
        {"content": "EXCLUSIONS:"},
        {"content": "- Accidental damage, liquid damage, unauthorized repairs, and normal cosmetic wear are not covered."},
        {"content": "- Consumable accessories are not covered unless a product listing explicitly says otherwise."},
    ]

    assert has_complete_explicit_policy_coverage(
        "Payment methods listed as available at checkout",
        payment_evidence,
    )
    assert has_complete_explicit_policy_coverage(
        "Which kinds of product issues are excluded from standard warranty coverage",
        warranty_evidence,
    )

def test_partial_accepted_payment_methods_do_not_receive_complete_coverage():
    from app.rag.evidence_two_pass_v6 import has_complete_explicit_policy_coverage

    partial_evidence = [
        {"content": "ACCEPTED PAYMENT METHODS:"},
        {"content": "- Cash on delivery (COD)."},
    ]

    assert not has_complete_explicit_policy_coverage(
        "Payment methods listed as available at checkout",
        partial_evidence,
    )


def test_cod_fee_requirement_matches_cash_on_delivery_omission():
    requirement = (
        "Whether the payment policy specifies a separate "
        "cash-on-delivery fee"
    )
    candidates = [
        {
            "id": "C017",
            "content": (
                "The policy does not specify installment plans, "
                "foreign-currency payments, cryptocurrency, "
                "bank-transfer payments, or a separate COD service fee."
            ),
        },
        {
            "id": "C018",
            "content": (
                "COD payment is accepted. The warranty does not "
                "cover accidental damage."
            ),
        },
    ]

    result = select_relevant_negative_candidates(
        requirement,
        candidates,
        positive_candidate_ids=set(),
    )

    assert [item["id"] for item in result] == ["C017"]



def test_v6_extraction_prompt_preserves_question_scope_and_clauses():
    from app.rag.evidence_two_pass_v6 import V6_REQUIREMENT_EXTRACTION_PROMPT

    prompt = V6_REQUIREMENT_EXTRACTION_PROMPT.lower()

    assert "rewrite each question as a concise declarative description" in prompt
    assert "directly traceable to the" in prompt
    assert "preserve qualifiers in the question" in prompt
    assert "do not split one requested fact" in prompt
    assert "do not use retrieved documents" in prompt


def test_positive_selection_distinguishes_contact_channels_from_hours():
    from app.rag.evidence_two_pass_v6 import POSITIVE_SELECTION_PROMPT

    prompt = " ".join(POSITIVE_SELECTION_PROMPT.lower().split())

    assert "which channels or methods customers can" in prompt
    assert "do not select support operating hours" in prompt
    assert "when support is available" in prompt
    assert "schedule evidence remains relevant" in prompt


def test_named_product_section_match_rejects_evidence_from_another_product():
    from app.rag.evidence_two_pass_v6 import (
        enforce_named_product_section_match,
    )

    candidates = [
        {
            "id": "C003",
            "source": "products/product_catalog.txt",
            "section": "PRODUCT: MM-BTL-550",
            "content": "Name: Insulated Steel Bottle",
        },
        {
            "id": "C045",
            "source": "products/product_catalog.txt",
            "section": "PRODUCT: MM-LMP-440",
            "content": "Battery Life: Up to 8 hours on the lowest brightness setting.",
        },
    ]
    positive = {
        "classification": "complete",
        "candidate_ids": ["C045"],
        "evidence_quotes": [candidates[1]["content"]],
    }

    result = enforce_named_product_section_match(
        "The duration in hours the Insulated Steel Bottle keeps a drink cold",
        positive,
        candidates,
    )

    assert result["classification"] == "none"
    assert result["candidate_ids"] == []
    assert result["evidence_quotes"] == []


def test_named_product_section_match_preserves_matching_product_evidence():
    from app.rag.evidence_two_pass_v6 import (
        enforce_named_product_section_match,
    )

    candidates = [
        {
            "id": "C003",
            "source": "products/product_catalog.txt",
            "section": "PRODUCT: MM-BTL-550",
            "content": "Name: Insulated Steel Bottle",
        },
        {
            "id": "C006",
            "source": "products/product_catalog.txt",
            "section": "PRODUCT: MM-BTL-550",
            "content": "Description: Stainless steel bottle with a 600ml capacity.",
        },
        {
            "id": "C045",
            "source": "products/product_catalog.txt",
            "section": "PRODUCT: MM-LMP-440",
            "content": "Battery Life: Up to 8 hours.",
        },
    ]
    positive = {
        "classification": "complete",
        "candidate_ids": ["C006"],
        "evidence_quotes": [candidates[1]["content"]],
    }

    result = enforce_named_product_section_match(
        "The capacity of the Insulated Steel Bottle",
        positive,
        candidates,
    )

    assert result == positive


def test_named_product_section_match_ignores_missing_or_null_section_metadata():
    from app.rag.evidence_two_pass_v6 import (
        enforce_named_product_section_match,
    )

    candidates = [
        {
            "id": "C003",
            "section": "PRODUCT: MM-BTL-550",
            "content": "Name: Insulated Steel Bottle",
        },
        {
            "id": "C006",
            "section": None,
            "content": "Keeps beverages cold for up to 12 hours.",
        },
        {
            "id": "C007",
            "content": "Stainless steel construction.",
        },
    ]

    positive = {
        "classification": "complete",
        "candidate_ids": ["C006", "C007"],
        "evidence_quotes": [
            candidates[1]["content"],
            candidates[2]["content"],
        ],
    }

    result = enforce_named_product_section_match(
        "The capacity of the Insulated Steel Bottle",
        positive,
        candidates,
    )

    assert result == positive


def test_cold_retention_requirement_rejects_battery_life_evidence():
    from app.rag.evidence_two_pass_v6 import enforce_positive_attribute_match

    positive = {
        "classification": "complete",
        "candidate_ids": ["C045"],
        "evidence_quotes": [
            "Battery Life: Up to 8 hours on the lowest brightness setting."
        ],
    }

    result = enforce_positive_attribute_match(
        "The duration in hours the Insulated Steel Bottle keeps a drink cold",
        positive,
    )

    assert result["classification"] == "none"
    assert result["candidate_ids"] == []
    assert result["evidence_quotes"] == []


def test_cold_retention_requirement_accepts_explicit_cold_duration():
    from app.rag.evidence_two_pass_v6 import enforce_positive_attribute_match

    quote = "Keeps beverages cold for up to 12 hours."
    positive = {
        "classification": "complete",
        "candidate_ids": ["C046"],
        "evidence_quotes": [quote],
    }

    result = enforce_positive_attribute_match(
        "The duration in hours the Insulated Steel Bottle keeps a drink cold",
        positive,
    )

    assert result["classification"] == "complete"
    assert result["candidate_ids"] == ["C046"]
    assert result["evidence_quotes"] == [quote]

def test_cancellation_permission_omission_is_filtered():
    requirement = (
        "What steps may a customer take to cancel an order "
        "before it is handed to the delivery partner"
    )
    candidates = [{
        "id": "C019",
        "content": (
            "The policy does not specify a guaranteed cancellation "
            "approval time, a dispatch cutoff hour, or the ability "
            "to edit an order after it has been handed to the "
            "delivery partner."
        ),
    }]
    result = select_relevant_negative_candidates(
        requirement, candidates, positive_candidate_ids=set()
    )
    assert result == []


def test_cancellation_approval_omission_is_retained_when_asked():
    requirement = (
        "Whether the policy specifies a guaranteed cancellation approval time"
    )
    candidates = [{
        "id": "C019",
        "content": (
            "The policy does not specify a guaranteed cancellation "
            "approval time, a dispatch cutoff hour, or the ability "
            "to edit an order after it has been handed to the "
            "delivery partner."
        ),
    }]
    result = select_relevant_negative_candidates(
        requirement, candidates, positive_candidate_ids=set()
    )
    assert [item["id"] for item in result] == ["C019"]


def test_cancel_before_handover_requirement_gets_complete_coverage():
    from app.rag.evidence_two_pass_v6 import (
        has_complete_explicit_policy_coverage,
    )
    requirement = (
        "What steps may a customer take to cancel an order "
        "before it is handed to the delivery partner"
    )
    evidence = [{
        "content": (
            "Customers may request cancellation before the order "
            "is handed to the delivery partner."
        )
    }]
    assert has_complete_explicit_policy_coverage(requirement, evidence)


def test_order_status_location_is_recovered_from_direct_candidate():
    from app.rag.evidence_two_pass_v6 import (
        recover_explicit_order_policy_answer,
    )
    requirement = "Where a customer can check the current status of an order"
    positive = {
        "classification": "none",
        "candidate_ids": [],
        "evidence_quotes": [],
    }
    candidates = [{
        "id": "C_STATUS",
        "content": (
            "Customers can also view the order status from the "
            "Orders section of their account."
        ),
    }]
    result = recover_explicit_order_policy_answer(
        requirement, positive, candidates
    )
    assert result["classification"] == "complete"
    assert result["candidate_ids"] == ["C_STATUS"]
    assert result["evidence_quotes"] == [candidates[0]["content"]]


def test_promotional_code_limit_recovery_preserves_qualification():
    from app.rag.evidence_two_pass_v6 import (
        recover_explicit_order_policy_answer,
        has_complete_explicit_policy_coverage,
    )
    requirement = (
        "The maximum number of promotional codes that may normally "
        "be applied to one order"
    )
    positive = {
        "classification": "none",
        "candidate_ids": [],
        "evidence_quotes": [],
    }
    candidates = [{
        "id": "C_PROMO",
        "content": (
            "Unless the promotion states otherwise, only one "
            "promotional code may be used per order."
        ),
    }]
    result = recover_explicit_order_policy_answer(
        requirement, positive, candidates
    )
    assert result["classification"] == "complete"
    assert result["candidate_ids"] == ["C_PROMO"]
    assert has_complete_explicit_policy_coverage(
        requirement,
        [{"content": quote} for quote in result["evidence_quotes"]],
    )


def test_promotional_code_limit_recovery_rejects_unqualified_statement():
    from app.rag.evidence_two_pass_v6 import (
        recover_explicit_order_policy_answer,
    )
    requirement = (
        "The maximum number of promotional codes that may normally "
        "be applied to one order"
    )
    positive = {
        "classification": "none",
        "candidate_ids": [],
        "evidence_quotes": [],
    }
    candidates = [{
        "id": "C_PROMO",
        "content": "Only one promotional code may be used per order.",
    }]
    result = recover_explicit_order_policy_answer(
        requirement, positive, candidates
    )
    assert result["candidate_ids"] == []
    assert result["classification"] == "none"

def test_cancellation_permission_is_recovered_from_direct_candidate():
    from app.rag.evidence_two_pass_v6 import (
        recover_explicit_order_policy_answer,
    )

    requirement = (
        "What steps may a customer take to cancel an order "
        "before it is handed to the delivery partner"
    )
    quote = (
        "Customers may request cancellation before the order "
        "is handed to the delivery partner."
    )
    positive = {
        "classification": "none",
        "candidate_ids": [],
        "evidence_quotes": [],
    }
    candidates = [{"id": "C_CANCEL", "content": quote}]

    result = recover_explicit_order_policy_answer(
        requirement, positive, candidates
    )

    assert result["classification"] == "complete"
    assert result["candidate_ids"] == ["C_CANCEL"]
    assert result["evidence_quotes"] == [quote]


def test_cancellation_recovery_rejects_approval_time_omission():
    from app.rag.evidence_two_pass_v6 import (
        recover_explicit_order_policy_answer,
    )

    requirement = (
        "What steps may a customer take to cancel an order "
        "before it is handed to the delivery partner"
    )
    positive = {
        "classification": "none",
        "candidate_ids": [],
        "evidence_quotes": [],
    }
    candidates = [{
        "id": "C019",
        "content": (
            "The policy does not specify a guaranteed cancellation "
            "approval time."
        ),
    }]

    result = recover_explicit_order_policy_answer(
        requirement, positive, candidates
    )

    assert result["classification"] == "none"
    assert result["candidate_ids"] == []
    assert result["evidence_quotes"] == []

# V6 question-fidelity and evidence-attribute regression tests.

def test_v6_prompt_separates_independently_answerable_facts():
    prompt = V6_REQUIREMENT_EXTRACTION_PROMPT.lower()

    assert "create a separate requirement" in prompt
    assert "do not merge independently answerable questions" in prompt


def test_warranty_exclusions_recover_types_wording_without_which():
    from app.rag.evidence_two_pass_v6 import recover_warranty_exclusions

    requirement = (
        "The types of product issues excluded from standard warranty coverage"
    )
    candidates = [
        {
            "id": "C018",
            "source": "warranty.txt",
            "source_index": 2,
            "line_index": 15,
            "content": "EXCLUSIONS:",
        },
        {
            "id": "C019",
            "source": "warranty.txt",
            "source_index": 2,
            "line_index": 16,
            "content": (
                "- Accidental damage, liquid damage, unauthorized repairs, "
                "and normal cosmetic wear are not covered."
            ),
        },
        {
            "id": "C020",
            "source": "warranty.txt",
            "source_index": 2,
            "line_index": 17,
            "content": (
                "- Consumable accessories are not covered unless a product "
                "listing explicitly says otherwise."
            ),
        },
    ]
    positive = {
        "classification": "none",
        "candidate_ids": [],
        "evidence_quotes": [],
    }

    result = recover_warranty_exclusions(
        requirement,
        positive,
        candidates,
    )

    assert result["candidate_ids"] == ["C018", "C019", "C020"]
    assert result["evidence_quotes"] == [
        item["content"] for item in candidates
    ]


def test_promo_code_limit_does_not_answer_transferability_clause():
    from app.rag.evidence_two_pass_v6 import (
        recover_explicit_order_policy_answer,
        has_complete_explicit_policy_coverage,
        enforce_positive_attribute_match,
    )

    requirement = (
        "The maximum number of promotional codes that may be used per order, "
        "and whether an unused promotional code can be transferred "
        "to another customer"
    )
    quote = (
        "Unless the promotion states otherwise, only one promotional "
        "code may be used per order."
    )
    positive = {
        "classification": "complete",
        "candidate_ids": ["C_PROMO"],
        "evidence_quotes": [quote],
    }
    candidates = [{"id": "C_PROMO", "content": quote}]

    recovered = recover_explicit_order_policy_answer(
        requirement,
        {
            "classification": "none",
            "candidate_ids": [],
            "evidence_quotes": [],
        },
        candidates,
    )

    assert recovered["classification"] == "none"
    assert recovered["candidate_ids"] == []

    assert not has_complete_explicit_policy_coverage(
        requirement,
        [{"content": quote}],
    )

    filtered = enforce_positive_attribute_match(requirement, positive)

    assert filtered["classification"] == "none"
    assert filtered["candidate_ids"] == []
    assert filtered["evidence_quotes"] == []


def test_direct_transferability_evidence_is_preserved():
    from app.rag.evidence_two_pass_v6 import enforce_positive_attribute_match

    requirement = (
        "Whether an unused promotional code can be transferred "
        "to another customer"
    )
    quote = "Promotional codes are not transferable to another customer."
    positive = {
        "classification": "complete",
        "candidate_ids": ["C_TRANSFER"],
        "evidence_quotes": [quote],
    }

    result = enforce_positive_attribute_match(requirement, positive)

    assert result["candidate_ids"] == ["C_TRANSFER"]
    assert result["evidence_quotes"] == [quote]


def test_none_negative_selection_with_known_ids_is_normalized():
    from app.rag.evidence_two_pass_v6 import (
        normalize_none_negative_selections,
    )
    from app.rag.evidence_two_pass import validate_negative_selection

    requirements = [{"id": "R1", "requirement": "The requested fact"}]
    candidates = [{"id": "C001", "content": "A candidate line."}]
    response = {
        "assessments": [
            {
                "id": "R1",
                "classification": "none",
                "candidate_ids": ["C001"],
            }
        ]
    }

    normalized = normalize_none_negative_selections(response, candidates)

    assert normalized["assessments"][0]["candidate_ids"] == []

    validated = validate_negative_selection(
        normalized,
        requirements,
        candidates,
    )

    assert validated["R1"]["classification"] == "none"
    assert validated["R1"]["candidate_ids"] == []
    assert validated["R1"]["evidence_quotes"] == []


def test_none_negative_selection_does_not_hide_unknown_candidate_ids():
    import pytest

    from app.rag.evidence import EvidenceAssessmentError
    from app.rag.evidence_two_pass_v6 import (
        normalize_none_negative_selections,
    )
    from app.rag.evidence_two_pass import validate_negative_selection

    requirements = [{"id": "R1", "requirement": "The requested fact"}]
    candidates = [{"id": "C001", "content": "A candidate line."}]
    response = {
        "assessments": [
            {
                "id": "R1",
                "classification": "none",
                "candidate_ids": ["C_UNKNOWN"],
            }
        ]
    }

    normalized = normalize_none_negative_selections(response, candidates)

    assert normalized["assessments"][0]["candidate_ids"] == ["C_UNKNOWN"]

    with pytest.raises(EvidenceAssessmentError):
        validate_negative_selection(normalized, requirements, candidates)


def test_fixed_repair_completion_omission_is_not_negative_evidence_for_average():
    requirement = (
        "The average repair turnaround time for warranty inspections"
    )
    candidates = [
        {
            "id": "C020",
            "content": (
                "The policy does not promise automatic replacement, "
                "a fixed repair completion time, doorstep warranty "
                "collection, or coverage for accidental damage."
            ),
        }
    ]

    result = select_relevant_negative_candidates(
        requirement,
        candidates,
        positive_candidate_ids=set(),
    )

    assert result == []


def test_explicit_average_repair_time_omission_remains_eligible():
    requirement = (
        "The average repair turnaround time for warranty inspections"
    )
    candidates = [
        {
            "id": "C_AVERAGE",
            "content": (
                "The policy does not specify an average repair turnaround "
                "time for warranty inspections."
            ),
        }
    ]

    result = select_relevant_negative_candidates(
        requirement,
        candidates,
        positive_candidate_ids=set(),
    )

    assert [item["id"] for item in result] == ["C_AVERAGE"]


def test_fixed_repair_completion_time_does_not_support_average_time():
    from app.rag.evidence_two_pass_v6 import enforce_positive_attribute_match

    requirement = (
        "The average repair turnaround time for warranty inspections"
    )
    quote = (
        "The policy does not promise automatic replacement, "
        "a fixed repair completion time, doorstep warranty collection, "
        "or coverage for accidental damage."
    )
    positive = {
        "classification": "complete",
        "candidate_ids": ["C020"],
        "evidence_quotes": [quote],
    }

    result = enforce_positive_attribute_match(requirement, positive)

    assert result["classification"] == "none"
    assert result["candidate_ids"] == []
    assert result["evidence_quotes"] == []


def test_explicit_numeric_average_repair_time_is_preserved():
    from app.rag.evidence_two_pass_v6 import enforce_positive_attribute_match

    requirement = (
        "The average repair turnaround time for warranty inspections"
    )
    quote = (
        "The average repair turnaround time for warranty inspections "
        "is 5-7 business days."
    )
    positive = {
        "classification": "complete",
        "candidate_ids": ["C_AVERAGE"],
        "evidence_quotes": [quote],
    }

    result = enforce_positive_attribute_match(requirement, positive)

    assert result["candidate_ids"] == ["C_AVERAGE"]
    assert result["evidence_quotes"] == [quote]


def test_battery_cell_type_requires_explicit_cell_evidence():
    from app.rag.evidence_two_pass_v6 import enforce_positive_attribute_match

    positive = {
        "classification": "complete",
        "candidate_ids": ["C006"],
        "evidence_quotes": [
            "Description: 10,000mAh power bank with USB-C input and output."
        ],
    }

    result = enforce_positive_attribute_match(
        "The type of battery cells used in the Compact Power Bank",
        positive,
    )

    assert result["classification"] == "partial"
    assert result["candidate_ids"] == ["C006"]
    assert result["evidence_quotes"] == positive["evidence_quotes"]


def test_explicit_battery_cell_chemistry_preserves_complete_coverage():
    from app.rag.evidence_two_pass_v6 import enforce_positive_attribute_match

    positive = {
        "classification": "complete",
        "candidate_ids": ["C007"],
        "evidence_quotes": ["Battery cells: Lithium-ion (Li-ion)."],
    }

    result = enforce_positive_attribute_match(
        "The type of battery cells used in the Compact Power Bank",
        positive,
    )

    assert result == positive


def test_battery_cell_type_guard_does_not_change_capacity_coverage():
    from app.rag.evidence_two_pass_v6 import enforce_positive_attribute_match

    positive = {
        "classification": "complete",
        "candidate_ids": ["C006"],
        "evidence_quotes": [
            "Description: 10,000mAh power bank with USB-C input and output."
        ],
    }

    result = enforce_positive_attribute_match(
        "The capacity of the Compact Power Bank",
        positive,
    )

    assert result == positive


def test_none_negative_selection_logs_guard_034(caplog):
    import logging

    from app.rag.evidence_two_pass_v6 import (
        normalize_none_negative_selections,
    )

    response = {
        "assessments": [
            {
                "id": "R1",
                "classification": "none",
                "candidate_ids": ["C001", "C002"],
            }
        ]
    }
    candidates = [
        {"id": "C001"},
        {"id": "C002"},
    ]

    with caplog.at_level(
        logging.INFO,
        logger="app.rag.evidence_two_pass_v6",
    ):
        normalized = normalize_none_negative_selections(
            response,
            candidates,
        )

    assert normalized["assessments"][0]["candidate_ids"] == []
    assert "guard=034" in caplog.text
    assert "requirement_id=R1" in caplog.text
    assert "cleared_candidate_count=2" in caplog.text


def test_guard_036_recovers_matching_policy_omission_and_logs(caplog):
    import logging
    from app.rag.evidence_two_pass_v6 import recover_explicit_policy_omissions

    requirements = [
        {"id": "R1", "requirement": "Whether the payment policy specifies installment plans"}
    ]
    positive = {
        "R1": {"classification": "none", "candidate_ids": [], "evidence_quotes": []}
    }
    negative = {
        "R1": {"classification": "none", "candidate_ids": [], "evidence_quotes": []}
    }
    candidates = [
        {"id": "C001", "content": "The policy does not specify installment plans."}
    ]

    with caplog.at_level(logging.INFO, logger="app.rag.evidence_two_pass_v6"):
        result = recover_explicit_policy_omissions(
            requirements, positive, negative, {"R1": {"C001"}}, candidates
        )

    assert result["R1"]["classification"] == "not_specified"
    assert result["R1"]["candidate_ids"] == ["C001"]
    assert result["R1"]["evidence_quotes"] == [
        "The policy does not specify installment plans."
    ]
    assert "guard=036" in caplog.text
    assert "requirement_id=R1" in caplog.text
    assert "candidate_id=C001" in caplog.text


def test_guard_036_does_not_recover_unrelated_policy_omission():
    from app.rag.evidence_two_pass_v6 import recover_explicit_policy_omissions

    requirements = [
        {"id": "R1", "requirement": "Whether the payment policy specifies installment plans"}
    ]
    positive = {
        "R1": {"classification": "none", "candidate_ids": [], "evidence_quotes": []}
    }
    negative = {
        "R1": {"classification": "none", "candidate_ids": [], "evidence_quotes": []}
    }
    candidates = [
        {"id": "C001", "content": "The shipping policy does not specify same-day delivery."}
    ]

    result = recover_explicit_policy_omissions(
        requirements, positive, negative, {"R1": {"C001"}}, candidates
    )

    assert result["R1"]["classification"] == "none"
    assert result["R1"]["candidate_ids"] == []


def test_guard_036_uses_only_allowed_candidates():
    from app.rag.evidence_two_pass_v6 import recover_explicit_policy_omissions

    requirements = [
        {"id": "R1", "requirement": "Whether the payment policy specifies installment plans"}
    ]
    positive = {
        "R1": {"classification": "none", "candidate_ids": [], "evidence_quotes": []}
    }
    negative = {
        "R1": {"classification": "none", "candidate_ids": [], "evidence_quotes": []}
    }
    candidates = [
        {"id": "C001", "content": "The policy does not specify installment plans."}
    ]

    result = recover_explicit_policy_omissions(
        requirements, positive, negative, {"R1": set()}, candidates
    )

    assert result["R1"]["classification"] == "none"
    assert result["R1"]["candidate_ids"] == []


def test_guard_036_does_not_override_existing_positive_evidence():
    from app.rag.evidence_two_pass_v6 import recover_explicit_policy_omissions

    requirements = [
        {"id": "R1", "requirement": "Whether the payment policy specifies installment plans"}
    ]
    positive = {
        "R1": {
            "classification": "complete",
            "candidate_ids": ["C002"],
            "evidence_quotes": ["Installment plans are available."],
        }
    }
    negative = {
        "R1": {"classification": "none", "candidate_ids": [], "evidence_quotes": []}
    }
    candidates = [
        {"id": "C001", "content": "The policy does not specify installment plans."},
        {"id": "C002", "content": "Installment plans are available."},
    ]

    result = recover_explicit_policy_omissions(
        requirements, positive, negative, {"R1": {"C001"}}, candidates
    )

    assert result["R1"]["classification"] == "none"
    assert result["R1"]["candidate_ids"] == []

def test_guard_036_rejects_generic_delivery_time_overlap():
    from app.rag.evidence_two_pass_v6 import _matching_omission_subject_terms

    requirement = "Whether the shipping policy specifies delivery time"
    unrelated_quote = "The policy does not specify delivery time slots."

    assert _matching_omission_subject_terms(requirement, unrelated_quote) == set()


def test_gift_wrapping_price_rejects_product_catalog_price():
    requirement = "The price of the gift-wrapping service"
    positive = {
        "classification": "complete",
        "candidate_ids": ["C019"],
        "evidence_quotes": ["Price: BDT 2,100"],
    }
    candidates = [{
        "id": "C019",
        "source": "products/product_catalog.txt",
        "section": "PRODUCT: MM-BAG-330",
        "content": "Price: BDT 2,100",
    }]

    result = enforce_positive_attribute_match(
        requirement, positive, candidates=candidates
    )

    assert result["classification"] == "none"
    assert result["candidate_ids"] == []
    assert result["evidence_quotes"] == []


def test_gift_wrapping_price_retains_service_policy_evidence():
    requirement = "The price of the gift-wrapping service"
    positive = {
        "classification": "complete",
        "candidate_ids": ["C019", "C020"],
        "evidence_quotes": [
            "Price: BDT 2,100",
            "Gift wrapping is available for BDT 100.",
        ],
    }
    candidates = [
        {
            "id": "C019",
            "source": "products/product_catalog.txt",
            "section": "PRODUCT: MM-BAG-330",
            "content": "Price: BDT 2,100",
        },
        {
            "id": "C020",
            "source": "policies/gift_services.txt",
            "section": "Gift Wrapping",
            "content": "Gift wrapping is available for BDT 100.",
        },
    ]

    result = enforce_positive_attribute_match(
        requirement, positive, candidates=candidates
    )

    assert result["classification"] == "complete"
    assert result["candidate_ids"] == ["C020"]
    assert result["evidence_quotes"] == [
        "Gift wrapping is available for BDT 100."
    ]


def test_product_price_requirement_keeps_product_catalog_evidence():
    requirement = "The price of the Trail Daypack"
    positive = {
        "classification": "complete",
        "candidate_ids": ["C019"],
        "evidence_quotes": ["Price: BDT 2,100"],
    }
    candidates = [{
        "id": "C019",
        "source": "products/product_catalog.txt",
        "section": "PRODUCT: MM-BAG-330",
        "content": "Price: BDT 2,100",
    }]

    result = enforce_positive_attribute_match(
        requirement, positive, candidates=candidates
    )

    assert result == positive


def test_severe_weather_delivery_duration_rejects_standard_estimate():
    requirement = (
        "The duration of delivery outside Dhaka during severe weather"
    )
    positive = {
        "classification": "complete",
        "candidate_ids": ["C_DELIVERY"],
        "evidence_quotes": ["Outside Dhaka: 3-5 business days."],
    }

    result = enforce_temporal_positive_coverage(requirement, positive)

    assert result["classification"] == "none"
    assert result["candidate_ids"] == []
    assert result["evidence_quotes"] == []


def test_severe_weather_delay_without_duration_is_only_partial():
    requirement = (
        "The duration of delivery outside Dhaka during severe weather"
    )
    positive = {
        "classification": "complete",
        "candidate_ids": ["C_EXCEPTION"],
        "evidence_quotes": [
            "Delivery may take longer during public holidays, "
            "severe weather, or unexpected courier disruptions."
        ],
    }

    result = enforce_temporal_positive_coverage(requirement, positive)

    assert result["classification"] == "partial"
    assert result["candidate_ids"] == ["C_EXCEPTION"]


def test_explicit_severe_weather_delivery_duration_can_be_complete():
    requirement = (
        "The duration of delivery outside Dhaka during severe weather"
    )
    positive = {
        "classification": "none",
        "candidate_ids": ["C_WEATHER"],
        "evidence_quotes": [
            "During severe weather, delivery may take 6-8 business days."
        ],
    }

    result = enforce_temporal_positive_coverage(requirement, positive)

    assert result["classification"] == "complete"
    assert result["candidate_ids"] == ["C_WEATHER"]

def test_ordinary_outside_dhaka_delivery_duration_remains_complete():
    requirement = "The duration of delivery outside Dhaka"
    positive = {
        "classification": "none",
        "candidate_ids": ["C_DELIVERY"],
        "evidence_quotes": [
            "Outside Dhaka: 3-5 business days."
        ],
    }

    result = enforce_temporal_positive_coverage(requirement, positive)

    assert result["classification"] == "complete"
    assert result["candidate_ids"] == ["C_DELIVERY"]
    assert result["evidence_quotes"] == [
        "Outside Dhaka: 3-5 business days."
    ]
