from app.rag.evidence_two_pass_v6 import select_relevant_negative_candidates
from app.rag.evidence_two_pass_v6 import validate_positive_selection

import json

from app.rag.evidence_two_pass_v6 import classify_positive_coverage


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
