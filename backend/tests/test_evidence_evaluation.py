from app.evaluation.evaluate_evidence import (
    calculate_classification_metrics,
)


def make_case(case_id, category, expected, predicted, error=None):
    return {
        "id": case_id,
        "category": category,
        "expected_verdict": expected,
        "predicted_verdict": predicted,
        "error": error,
    }


def test_metrics_count_correct_classifications():
    cases = [
        make_case("Q001", "supported", "sufficient", "sufficient"),
        make_case("Q002", "partially_supported", "partial", "partial"),
        make_case("Q003", "unsupported", "insufficient", "insufficient"),
    ]

    metrics = calculate_classification_metrics(cases)

    assert metrics["questions_requested"] == 3
    assert metrics["successful_assessments"] == 3
    assert metrics["correct_cases"] == 3
    assert metrics["accuracy"] == 1.0
    assert metrics["valid_assessment_accuracy"] == 1.0
    assert metrics["assessment_coverage"] == 1.0
    assert metrics["assessment_errors"] == 0


def test_metrics_detect_false_acceptance():
    cases = [
        make_case("Q001", "unsupported", "insufficient", "sufficient"),
    ]

    metrics = calculate_classification_metrics(cases)

    assert metrics["false_acceptance_count"] == 1
    assert metrics["false_acceptance_cases"] == ["Q001"]
    assert metrics["unsupported_false_acceptance_count"] == 1
    assert metrics["accuracy"] == 0.0


def test_metrics_detect_false_rejection():
    cases = [
        make_case("Q001", "supported", "sufficient", "partial"),
    ]

    metrics = calculate_classification_metrics(cases)

    assert metrics["false_rejection_count"] == 1
    assert metrics["false_rejection_cases"] == ["Q001"]
    assert metrics["accuracy"] == 0.0


def test_assessment_errors_reduce_overall_accuracy():
    cases = [
        make_case("Q001", "supported", "sufficient", "sufficient"),
        make_case(
            "Q002",
            "unsupported",
            "insufficient",
            None,
            error="Invalid model response",
        ),
    ]

    metrics = calculate_classification_metrics(cases)

    assert metrics["questions_requested"] == 2
    assert metrics["successful_assessments"] == 1
    assert metrics["assessment_errors"] == 1
    assert metrics["assessment_coverage"] == 0.5
    assert metrics["accuracy"] == 0.5
    assert metrics["valid_assessment_accuracy"] == 1.0

    assert sum(
        sum(row.values())
        for row in metrics["confusion_matrix"].values()
    ) == 1


def test_empty_evaluation_dataset():
    metrics = calculate_classification_metrics([])

    assert metrics["questions_requested"] == 0
    assert metrics["successful_assessments"] == 0
    assert metrics["assessment_errors"] == 0
    assert metrics["accuracy"] == 0.0
    assert metrics["valid_assessment_accuracy"] == 0.0
    assert metrics["assessment_coverage"] == 0.0
