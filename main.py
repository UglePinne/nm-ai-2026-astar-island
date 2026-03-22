"""
Astar Island — Main Pipeline.

Entry point that orchestrates:
  1. Round discovery
  2. Observation collection (tiled viewports, 50-query budget)
  3. Frequency aggregation
  4. Prediction building (prior + observation blend)
  5. Validation & submission
"""

from __future__ import annotations

import numpy as np

from client import create_session, get_active_round, get_round_details, simulate, submit_prediction
from config import MAX_QUERIES, NUM_CLASSES, MIN_PROB_FLOOR
from tiler import generate_tiles
from aggregator import aggregate
from predictor import build_initial_prior, build_predictions


# ── Observation Collection ───────────────────────────────────────────────────

def collect_observations(
    session,
    round_id: str,
    seeds_count: int,
    map_w: int,
    map_h: int,
) -> dict[int, list[dict]]:
    """
    Query the simulator using tiled viewports within the 50-query budget.

    Strategy (Option A — even coverage):
        50 queries ÷ 5 seeds = 10 queries per seed.
        9 tiles cover the full 40×40 map; 1 spare per seed.

    Returns
    -------
    {seed_idx: [{viewport: (x,y,w,h), grid: [[int]], settlements: [...]}, ...]}
    """
    tiles = generate_tiles(map_w, map_h)
    queries_per_seed = MAX_QUERIES // seeds_count
    queries_used = 0

    observations: dict[int, list[dict]] = {s: [] for s in range(seeds_count)}

    for seed_idx in range(seeds_count):
        seed_tiles = tiles[:queries_per_seed]
        for vx, vy, vw, vh in seed_tiles:
            if queries_used >= MAX_QUERIES:
                print(f"[!] Budget exhausted at {queries_used} queries")
                return observations

            print(f"  Query #{queries_used + 1:>2}: seed={seed_idx}  "
                  f"viewport=({vx:>2},{vy:>2}) {vw}×{vh}")
            result = simulate(session, round_id, seed_idx, vx, vy, vw, vh)

            observations[seed_idx].append({
                "viewport": (vx, vy, vw, vh),
                "grid": result["grid"],
                "settlements": result.get("settlements", []),
            })
            queries_used += 1

    print(f"[✓] Queries used: {queries_used}/{MAX_QUERIES}")
    return observations


# ── Validation ───────────────────────────────────────────────────────────────

def validate_predictions(
    predictions: dict[int, np.ndarray],
    map_h: int,
    map_w: int,
) -> None:
    """Raise AssertionError if any tensor is invalid."""
    for seed_idx, pred in predictions.items():
        assert pred.shape == (map_h, map_w, NUM_CLASSES), (
            f"Seed {seed_idx}: shape {pred.shape} != ({map_h},{map_w},{NUM_CLASSES})"
        )
        sums = pred.sum(axis=2)
        assert np.allclose(sums, 1.0, atol=1e-6), (
            f"Seed {seed_idx}: probabilities don't sum to 1"
        )
        assert pred.min() >= MIN_PROB_FLOOR - 1e-9, (
            f"Seed {seed_idx}: floor violation, min={pred.min():.6f}"
        )
        print(f"  Seed {seed_idx}: shape={pred.shape}  "
              f"min_p={pred.min():.4f}  max_p={pred.max():.4f}  ✓")


# ── Entry Point ──────────────────────────────────────────────────────────────

def main() -> None:
    banner = "Astar Island — Probabilistic Prediction Pipeline"
    print(f"\n{'=' * len(banner)}\n{banner}\n{'=' * len(banner)}\n")

    # 1. Authenticate
    session = create_session()

    # 2. Discover active round
    active = get_active_round(session)
    if not active:
        print("[!] No active round. Exiting.")
        return
    round_id: str = active["id"]
    print(f"[✓] Round #{active['round_number']}  (id={round_id})")

    # 3. Fetch round details
    detail = get_round_details(session, round_id)
    map_w: int = detail["map_width"]
    map_h: int = detail["map_height"]
    seeds_count: int = detail["seeds_count"]
    initial_states: list[dict] = detail["initial_states"]
    print(f"[✓] Map {map_w}×{map_h}  |  {seeds_count} seeds\n")

    # 4. Show tile plan
    tiles = generate_tiles(map_w, map_h)
    print(f"[i] Tile plan: {len(tiles)} viewports for full coverage")
    for t in tiles:
        print(f"    origin=({t[0]:>2},{t[1]:>2})  size={t[2]}×{t[3]}")

    # 5. Collect observations
    print("\n── Collecting observations ──")
    observations = collect_observations(
        session, round_id, seeds_count, map_w, map_h
    )

    # 6. Aggregate per-cell terrain counts
    print("\n── Aggregating ──")
    counts = aggregate(observations, map_h, map_w)

    # 7. Build priors from initial states
    print("── Building priors ──")
    priors = build_initial_prior(initial_states, map_h, map_w)

    # 8. Build prediction tensors
    print("── Building predictions ──")
    predictions = build_predictions(counts, priors, map_h, map_w)

    # 9. Validate
    print("\n── Validating ──")
    validate_predictions(predictions, map_h, map_w)

    # 10. Submit
    print("\n── Submitting ──")
    for seed_idx in range(seeds_count):
        resp = submit_prediction(
            session, round_id, seed_idx, predictions[seed_idx].tolist()
        )
        status = "OK" if resp.ok else "FAIL"
        print(f"  Seed {seed_idx}: HTTP {resp.status_code} [{status}]  "
              f"{resp.text[:150]}")

    print("\n[✓] Done!\n")


if __name__ == "__main__":
    main()
