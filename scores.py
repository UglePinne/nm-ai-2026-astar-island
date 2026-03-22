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
        # API returns seed_scores: None when round isn't scored yet
        raw_seeds = r.get("seed_scores") or r.get("seeds") or []
        for s in raw_seeds:
            seeds.append(
                SeedScore(
                    seed_index=s.get("seed_index", s.get("index", -1)),
                    score=s.get("score"),
                    status=s.get("status", "unknown"),
                )
            )
        results.append(
            RoundResult(
                round_id=r.get("id", r.get("round_id", "?")),
                round_number=r.get("round_number", 0),
                status=r.get("status", "unknown"),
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
