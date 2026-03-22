"""
Astar Island -- Score Retrieval.

Fetches per-round, per-seed scores from the /my-rounds endpoint and
prints a formatted summary table.  Safe to run at any time (read-only,
no query budget consumed).

Usage:
    python scores.py          # standalone
    from scores import ...    # imported by main.py
"""

from __future__ import annotations

import sys
import statistics
from dataclasses import dataclass, field

from client import (
    AstarAPIError,
    create_session,
    get_my_rounds,
)


# -- Typed result containers --------------------------------------------------

@dataclass(frozen=True, slots=True)
class SeedScore:
    """Score for a single seed within a round."""

    seed_index: int
    score: float | None = None
    status: str = "pending"


@dataclass(frozen=True, slots=True)
class RoundResult:
    """Aggregated result for one round."""

    round_id: str
    round_number: int
    status: str
    overall_score: float | None = None
    rank: int | None = None
    seeds_submitted: int = 0
    seeds: list[SeedScore] = field(default_factory=list)


# -- Parsing -------------------------------------------------------------------

def parse_round_results(raw_rounds: list[dict]) -> list[RoundResult]:
    """
    Parse the raw /my-rounds JSON into typed dataclass objects.

    Handles missing fields gracefully -- the API may omit scores
    for rounds that haven't been evaluated yet.
    """
    results: list[RoundResult] = []
    for r in raw_rounds:
        seeds: list[SeedScore] = []
        round_status = r.get("status", "unknown")

        # 1) Documented shape: seed_scores is float[] | null
        raw_seed_scores = r.get("seed_scores")
        if isinstance(raw_seed_scores, list):
            for idx, score in enumerate(raw_seed_scores):
                status = "scored" if score is not None else round_status
                seeds.append(
                    SeedScore(
                        seed_index=idx,
                        score=float(score) if score is not None else None,
                        status=status,
                    )
                )

        # 2) Backward-compatible fallback: seeds is list[dict]
        elif isinstance(r.get("seeds"), list):
            for s in r["seeds"]:
                if not isinstance(s, dict):
                    continue
                seeds.append(
                    SeedScore(
                        seed_index=int(s.get("seed_index", s.get("index", -1))),
                        score=(
                            float(s["score"]) if s.get("score") is not None else None
                        ),
                        status=s.get("status", round_status),
                    )
                )

        # Stable output ordering by seed index
        seeds.sort(key=lambda ss: ss.seed_index)

        results.append(
            RoundResult(
                round_id=r.get("id", r.get("round_id", "?")),
                round_number=r.get("round_number", 0),
                status=round_status,
                overall_score=r.get("round_score", r.get("score")),
                rank=r.get("rank"),
                seeds=seeds,
                seeds_submitted=r.get("seeds_submitted", 0),
            )
        )
    return results


# -- Display -------------------------------------------------------------------

def _fmt_score(val: float | None) -> str:
    """Format a score for display, handling None."""
    return f"{val:.4f}" if val is not None else "---"


def _fmt_rank(val: int | None) -> str:
    """Format a rank for display, handling None."""
    return f"#{val}" if val is not None else "---"


def print_scores(results: list[RoundResult], *, latest_n: int = 5) -> None:
    """
    Print a formatted score summary to stdout.

    Shows the latest N rounds (most recent first) with overall score,
    rank, seeds submitted, and per-seed breakdown.
    """
    if not results:
        print("  No rounds found for your team.")
        return

    # Sort by round_number descending, show latest_n
    shown = sorted(results, key=lambda rr: rr.round_number, reverse=True)[:latest_n]

    for rr in shown:
        header = f"Round #{rr.round_number}  [{rr.status}]"
        print(f"\n  {header}")
        print(f"  {'-' * len(header)}")
        print(f"  Score:           {_fmt_score(rr.overall_score)}")
        print(f"  Rank:            {_fmt_rank(rr.rank)}")
        print(f"  Seeds submitted: {rr.seeds_submitted}")

        if rr.seeds:
            print(f"  {'Seed':<6} {'Score':<10} {'Status'}")
            for ss in rr.seeds:
                print(
                    f"  {ss.seed_index:<6} "
                    f"{_fmt_score(ss.score):<10} "
                    f"{ss.status}"
                )
        elif rr.seeds_submitted > 0:
            print("  (scores not yet calculated)")
        else:
            print("  (no submissions)")

    _print_statistics(results)


def _print_statistics(results: list[RoundResult]) -> None:
    """Print compact data-science style summary stats over historical rounds."""
    scored_rounds = [rr for rr in results if rr.overall_score is not None]
    if not scored_rounds:
        print("\n  Stats: no scored rounds yet.")
        return

    scores = [float(rr.overall_score) for rr in scored_rounds if rr.overall_score is not None]
    coverage = [
        rr.seeds_submitted / max(len(rr.seeds), 5)
        for rr in results
    ]

    mean_score = statistics.fmean(scores)
    median_score = statistics.median(scores)
    std_score = statistics.pstdev(scores) if len(scores) > 1 else 0.0
    min_score = min(scores)
    max_score = max(scores)
    mean_coverage = statistics.fmean(coverage) if coverage else 0.0

    print("\n  Historical summary")
    print("  ------------------")
    print(f"  Scored rounds:    {len(scores)}")
    print(f"  Mean score:       {mean_score:.4f}")
    print(f"  Median score:     {median_score:.4f}")
    print(f"  Std dev:          {std_score:.4f}")
    print(f"  Min / Max:        {min_score:.4f} / {max_score:.4f}")
    print(f"  Seed coverage:    {100 * mean_coverage:.1f}% avg")


# -- Public API ----------------------------------------------------------------

def fetch_and_display_scores() -> list[RoundResult]:
    """
    Fetch scores from the API and print a summary.

    Returns parsed results for programmatic use.
    No query budget consumed -- this is a read-only endpoint.
    """
    session = create_session()
    raw = get_my_rounds(session)
    results = parse_round_results(raw)
    print_scores(results)
    return results


# -- CLI entry -----------------------------------------------------------------

if __name__ == "__main__":
    try:
        print("\n== Score Report ==")
        fetch_and_display_scores()
        print()
    except AstarAPIError as e:
        print(f"\n[API ERROR] {e}", file=sys.stderr)
        sys.exit(1)
