import json

from app.evaluation.retrieval_eval import (
    CASES_PATH,
    first_hit_rank,
    summarize,
    threshold_table,
)


def result(source, section):
    return {"source": source, "section": section}


def test_first_hit_rank_finds_any_acceptable_section():
    results = [result("a.txt", "1"), result("b.txt", "2"), result("c.txt", "3")]
    expected = [
        {"source": "c.txt", "section": "3"},
        {"source": "b.txt", "section": "2"},
    ]

    assert first_hit_rank(results, expected) == 2


def test_first_hit_rank_none_when_missing():
    assert first_hit_rank([result("a.txt", "1")], [{"source": "z.txt", "section": "9"}]) is None


def test_summarize_hit_rates_and_mrr():
    stats = summarize([1, 3, None, 2], k=5)

    assert stats["hit@1"] == 0.25
    assert stats["hit@3"] == 0.75
    assert stats["hit@5"] == 0.75
    assert abs(stats["mrr"] - (1 + 1 / 3 + 1 / 2) / 4) < 1e-9


def test_summarize_empty():
    assert summarize([], k=5)["mrr"] == 0.0


def test_threshold_table():
    rows = threshold_table([0.7, 0.4, 0.3], [0.2, 0.4], [0.35])

    assert rows[0]["answerable_kept"] == 2 / 3
    assert rows[0]["unanswerable_rejected"] == 0.5


def test_cases_file_is_well_formed():
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))

    assert any(c["answerable"] for c in cases)
    assert any(not c["answerable"] for c in cases)
    assert all(c["expected"] for c in cases if c["answerable"])
    assert all(not c["expected"] for c in cases if not c["answerable"])
