"""
Retrieval evaluation.

Run inside the api container:
    python -m app.evaluation.retrieval_eval

Reports how often the right section is retrieved (hit@1, hit@3, hit@k, MRR)
and how well the relevance threshold separates answerable questions from
questions the documents cannot answer.
"""
import argparse
import json
import os
from pathlib import Path

import psycopg

from app.embeddings.model import embed_texts
from app.retrieval.search import search_chunks

CASES_PATH = Path(__file__).with_name("cases.json")
THRESHOLDS = [round(0.20 + 0.05 * step, 2) for step in range(9)]  # 0.20 .. 0.60


def first_hit_rank(results: list[dict], expected: list[dict]) -> int | None:
    """1-based rank of the first result matching any expected section."""
    wanted = {(item["source"], item["section"]) for item in expected}

    for rank, result in enumerate(results, start=1):
        if (result["source"], result["section"]) in wanted:
            return rank

    return None


def summarize(ranks: list[int | None], k: int) -> dict:
    """Hit rates and mean reciprocal rank over answerable questions."""
    total = len(ranks)

    if total == 0:
        return {"total": 0, "hit@1": 0.0, "hit@3": 0.0, f"hit@{k}": 0.0, "mrr": 0.0}

    def hit_at(n: int) -> float:
        return sum(1 for r in ranks if r is not None and r <= n) / total

    return {
        "total": total,
        "hit@1": hit_at(1),
        "hit@3": hit_at(3),
        f"hit@{k}": hit_at(k),
        "mrr": sum(1 / r for r in ranks if r is not None) / total,
    }


def threshold_table(
    answerable_top: list[float],
    unanswerable_top: list[float],
    thresholds: list[float],
) -> list[dict]:
    """For each threshold: share of answerable kept, unanswerable rejected."""
    rows = []

    for threshold in thresholds:
        kept = sum(1 for s in answerable_top if s >= threshold)
        rejected = sum(1 for s in unanswerable_top if s < threshold)
        rows.append(
            {
                "threshold": threshold,
                "answerable_kept": kept / len(answerable_top) if answerable_top else 0.0,
                "unanswerable_rejected": (
                    rejected / len(unanswerable_top) if unanswerable_top else 0.0
                ),
            }
        )

    return rows


def run(k: int, cases_path: Path, database_url: str) -> None:
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    vectors = embed_texts([case["question"] for case in cases])

    ranks, answerable_top, unanswerable_top = [], [], []
    misses, unanswerable_rows = [], []

    with psycopg.connect(database_url) as connection:
        for case, vector in zip(cases, vectors):
            results = search_chunks(connection, vector, k)
            top_score = results[0]["score"] if results else 0.0

            if case["answerable"]:
                rank = first_hit_rank(results, case["expected"])
                ranks.append(rank)
                answerable_top.append(top_score)

                if rank is None or rank > 1:
                    misses.append((case, rank, results[:3]))
            else:
                unanswerable_top.append(top_score)
                unanswerable_rows.append((case["question"], top_score))

    stats = summarize(ranks, k)
    configured = float(os.getenv("RAG_MIN_RELEVANCE_SCORE", "0.35"))

    print(f"\nAnswerable questions: {stats['total']}")
    print(f"  hit@1   {stats['hit@1']:.0%}")
    print(f"  hit@3   {stats['hit@3']:.0%}")
    print(f"  hit@{k}   {stats[f'hit@{k}']:.0%}")
    print(f"  MRR     {stats['mrr']:.3f}")

    if misses:
        print("\nNot ranked first:")
        for case, rank, top3 in misses:
            label = f"rank {rank}" if rank else "NOT FOUND"
            print(f"  [{label}] {case['question']}")
            for result in top3:
                print(f"      {result['score']:.2f}  {result['source']} | {result['section']}")

    print("\nUnanswerable questions (top score; lower is better):")
    for question, score in sorted(unanswerable_rows, key=lambda row: -row[1]):
        print(f"  {score:.2f}  {question}")

    print(f"\nThreshold check (configured: {configured}):")
    print("  threshold  answerable kept  unanswerable rejected")
    for row in threshold_table(answerable_top, unanswerable_top, THRESHOLDS):
        mark = "  <- configured" if abs(row["threshold"] - configured) < 1e-9 else ""
        print(
            f"  {row['threshold']:.2f}       {row['answerable_kept']:>6.0%}"
            f"           {row['unanswerable_rejected']:>6.0%}{mark}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--cases", type=Path, default=CASES_PATH)
    args = parser.parse_args()

    url = os.getenv("DATABASE_URL")

    if not url:
        raise SystemExit("DATABASE_URL is not set")

    run(args.k, args.cases, url)
