"""
Astar Island — Main Pipeline.

Entry point that orchestrates the full end-to-end flow:
  1. Budget check
  2. Round discovery
  3. Observation collection (tiled viewports, ≤ 50 queries)
  4. Frequency aggregation
  5. Prediction building (prior + observation blend)
  6. Validation
  7. Submission
  8. Summary

Follows python-patterns: sync (blocking HTTP via requests), typed
signatures, domain exceptions raised in services and caught here.
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np

from client import (
    AstarAPIError,
    BudgetExhausted,
    create_session,
    get_active_round,
    get_budget,
    get_round_details,
    simulate,
    submit_prediction,
)
from config import MAX_QUERIES, NUM_CLASSES, MIN_PROB_FLOOR
from tiler import generate_tiles
from aggregator import aggregate
from predictor import build_initial_prior, build_predictions
from scores import fetch_and_display_scores


# ── Observation Collection ───────────────────────────────────────────────────

def collect_observations(
    session: Any,
    round_id: str,
    seeds_count: int,
    map_w: int,
    map_h: int,
    budget_remaining: int,
) -> tuple[dict[int, list[dict]], int]:
    """
    Query the simulator using tiled viewports.

    Strategy: 9 tiles cover the full 40×40 map per seed.
    50 ÷ 5 = 10 queries/seed → 9 full-map tiles + 1 spare.

    Parameters
    ----------
    budget_remaining : queries left before hard stop

    Returns
    -------
    (observations_dict, queries_actually_used)
    """
    tiles = generate_tiles(map_w, map_h)
    queries_per_seed = min(len(tiles), budget_remaining // seeds_count)
    queries_used = 0

    observations: dict[int, list[dict]] = {s: [] for s in range(seeds_count)}

    for seed_idx in range(seeds_count):
        seed_tiles = tiles[:queries_per_seed]
        for vx, vy, vw, vh in seed_tiles:
            if queries_used >= budget_remaining:
                print(f"  [!] Budget cap reached at {queries_used} queries")
                return observations, queries_used

            print(
                f"  Query #{queries_used + 1:>2}: seed={seed_idx}  "
                f"viewport=({vx:>2},{vy:>2}) {vw}x{vh}"
            )
            result = simulate(session, round_id, seed_idx, vx, vy, vw, vh)

            observations[seed_idx].append({
                "viewport": (vx, vy, vw, vh),
                "grid": result["grid"],
                "settlements": result.get("settlements", []),
            })
            queries_used += 1

    return observations, queries_used


# ── Validation ───────────────────────────────────────────────────────────────

def validate_predictions(
    predictions: dict[int, np.ndarray],
    map_h: int,
    map_w: int,
) -> None:
    """Raise AssertionError if any tensor is invalid for submission."""
    for seed_idx, pred in sorted(predictions.items()):
        assert pred.shape == (map_h, map_w, NUM_CLASSES), (
            f"Seed {seed_idx}: shape {pred.shape} != "
            f"({map_h},{map_w},{NUM_CLASSES})"
        )
        sums = pred.sum(axis=2)
        assert np.allclose(sums, 1.0, atol=1e-6), (
            f"Seed {seed_idx}: probabilities don't sum to 1"
        )
        assert pred.min() >= MIN_PROB_FLOOR - 1e-9, (
            f"Seed {seed_idx}: floor violation, min={pred.min():.6f}"
        )
        print(
            f"  Seed {seed_idx}: shape={pred.shape}  "
            f"min_p={pred.min():.4f}  max_p={pred.max():.4f}  OK"
        )


# ── Entry Point ──────────────────────────────────────────────────────────────

def main() -> None:
    banner = "Astar Island - End-to-End Pipeline"
    print(f"\n{'=' * len(banner)}\n{banner}\n{'=' * len(banner)}\n")

    session = create_session()

    # -- 1. Budget check --
    print("-- 1. Budget Check --")
    budget = get_budget(session)
    used = budget.get("queries_used", 0)
    cap: int = budget.get("queries_max", MAX_QUERIES)
    remaining = cap - used
    print(f"  Queries used: {used}/{cap} -> {remaining} remaining")
    if remaining <= 0:
        print("  [!] No queries left. Exiting.")
        return

    # -- 2. Discover active round --
    print("\n-- 2. Active Round --")
    active = get_active_round(session)
    if not active:
        print("  [!] No active round found. Exiting.")
        return
    round_id: str = active["id"]
    print(f"  Round #{active['round_number']}  id={round_id}")

    # -- 3. Round details --
    detail = get_round_details(session, round_id)
    map_w: int = detail["map_width"]
    map_h: int = detail["map_height"]
    seeds_count: int = detail["seeds_count"]
    initial_states: list[dict] = detail["initial_states"]
    print(f"  Map {map_w}x{map_h}  |  {seeds_count} seeds")

    # tile plan
    tiles = generate_tiles(map_w, map_h)
    print(f"  Tile plan: {len(tiles)} viewports per seed")

    # -- 4. Collect observations --
    print(f"\n-- 3. Collecting Observations (budget={remaining}) --")
    observations, queries_used = collect_observations(
        session, round_id, seeds_count, map_w, map_h, remaining
    )
    print(f"  [OK] {queries_used} queries consumed")

    # -- 5. Aggregate --
    print("\n-- 4. Aggregating --")
    counts = aggregate(observations, map_h, map_w)
    for s in sorted(counts):
        total = int(counts[s].sum())
        observed = int((counts[s].sum(axis=2) > 0).sum())
        print(f"  Seed {s}: {total} obs across {observed}/{map_h*map_w} cells")

    # -- 6. Build priors + predictions --
    print("\n-- 5. Prediction --")
    priors = build_initial_prior(initial_states, map_h, map_w)
    predictions = build_predictions(counts, priors, map_h, map_w)

    # -- 7. Validate --
    print("\n-- 6. Validation --")
    validate_predictions(predictions, map_h, map_w)

    # -- 8. Submit --
    print("\n-- 7. Submission --")
    results: list[dict] = []
    for seed_idx in range(seeds_count):
        resp = submit_prediction(
            session, round_id, seed_idx, predictions[seed_idx].tolist()
        )
        results.append(resp)
        status_msg = resp.get("status", resp.get("message", "unknown"))
        print(f"  Seed {seed_idx}: {status_msg}")

    # -- 9. Summary --
    print(f"\n{'=' * 40}")
    print(f"  Queries used:   {used + queries_used}/{cap}")
    print(f"  Seeds submitted: {len(results)}/{seeds_count}")
    print(f"  All valid:       OK")
    print(f"{'=' * 40}")

    # -- 10. Score retrieval --
    print("\n-- 8. Scores --")
    fetch_and_display_scores()
    print()


if __name__ == "__main__":
    try:
        main()
    except BudgetExhausted as e:
        print(f"\n[BUDGET] {e}")
        sys.exit(1)
    except AstarAPIError as e:
        print(f"\n[API ERROR] {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[!] Cancelled by user.")
        sys.exit(130)
