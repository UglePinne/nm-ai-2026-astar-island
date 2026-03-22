"""
Astar Island -- Discovery Script.

Validate JWT auth, fetch the active round, and print a summary of
map dimensions, seeds, and initial-state terrain distributions.
Does NOT spend any simulation queries.
"""

from __future__ import annotations

import sys
from collections import Counter

from client import (
    AstarAPIError,
    create_session,
    get_active_round,
    get_budget,
    get_round_details,
)
from config import TERRAIN_CLASSES

# -- Internal terrain code -> readable name ------------------------------------

INTERNAL_CODE_NAME: dict[int, str] = {
    0: "Empty",
    1: "Settlement",
    2: "Port",
    3: "Ruin",
    4: "Forest",
    5: "Mountain",
    10: "Ocean",
    11: "Plains",
}


def _sep(char: str = "-", width: int = 60) -> None:
    print(char * width)


def main() -> None:
    # -- 1. Connect & authenticate -------------------------------------------
    print("[..] Creating authenticated session...")
    try:
        session = create_session()
    except AstarAPIError as e:
        print(f"[!!] {e}")
        sys.exit(1)

    # -- 2. Fetch active round -----------------------------------------------
    print("[..] Fetching active round...")
    try:
        active = get_active_round(session)
    except AstarAPIError as e:
        print(f"[!!] {e}")
        sys.exit(1)

    if active is None:
        print("[??] No active round found. Check app.ainm.no for round status.")
        sys.exit(0)

    round_id: str = active["id"]
    print(f"[OK] Active round: {round_id}")
    _sep()

    # -- 3. Fetch round details ----------------------------------------------
    print("[..] Fetching round details...")
    try:
        details = get_round_details(session, round_id)
    except AstarAPIError as e:
        print(f"[!!] {e}")
        sys.exit(1)

    map_w = details.get("map_width", "?")
    map_h = details.get("map_height", "?")
    seeds = details.get("seeds_count", "?")

    print(f"   Map size:    {map_w} x {map_h}")
    print(f"   Seeds:       {seeds}")
    _sep()

    # -- 4. Check query budget -----------------------------------------------
    print("[..] Checking query budget...")
    try:
        budget = get_budget(session)
        used = budget.get("queries_used", "?")
        total = budget.get("queries_max", "?")
        print(f"   Budget:      {used} / {total} queries used")
    except AstarAPIError as e:
        print(f"[??] Budget check failed: {e}")
    _sep()

    # -- 5. Print initial-state summaries ------------------------------------
    initial_states: list[dict] = details.get("initial_states", [])
    print(f"[..] Initial states: {len(initial_states)} seed(s)\n")

    for idx, state in enumerate(initial_states):
        grid: list[list[int]] = state.get("grid", [])
        settlements: list[dict] = state.get("settlements", [])

        rows = len(grid)
        cols = len(grid[0]) if grid else 0

        # Count terrain codes across the grid
        code_counts: Counter = Counter()
        for row in grid:
            code_counts.update(row)

        print(f"   Seed {idx}:")
        print(f"     Grid shape:    {rows} x {cols}")
        print(f"     Settlements:   {len(settlements)}")

        # Terrain distribution
        print("     Terrain codes:")
        for code in sorted(code_counts.keys()):
            name = INTERNAL_CODE_NAME.get(code, f"Unknown({code})")
            count = code_counts[code]
            pct = 100 * count / (rows * cols) if rows * cols else 0
            print(f"       {code:>3} {name:<12} {count:>5}  ({pct:5.1f}%)")
        print()

    _sep()
    print("[OK] Discovery complete. No simulation queries were used.")


if __name__ == "__main__":
    main()
