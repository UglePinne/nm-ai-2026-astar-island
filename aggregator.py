"""
Astar Island — Observation Aggregator.

Collects simulation results and converts them into per-cell
terrain-class frequency tables (raw counts).
"""

from __future__ import annotations

import numpy as np

from config import NUM_CLASSES


def aggregate(
    observations: dict[int, list[dict]],
    map_h: int,
    map_w: int,
) -> dict[int, np.ndarray]:
    """
    Build per-cell terrain frequency counts from observations.

    Parameters
    ----------
    observations : {seed_idx: [{viewport, grid, settlements}, ...]}
    map_h, map_w : full map dimensions

    Returns
    -------
    {seed_idx: ndarray of shape (H, W, NUM_CLASSES) with raw counts}
    """
    counts: dict[int, np.ndarray] = {}

    for seed_idx, obs_list in observations.items():
        seed_counts = np.zeros((map_h, map_w, NUM_CLASSES), dtype=np.float64)

        for obs in obs_list:
            vx, vy, vw, vh = obs["viewport"]
            grid: list[list[int]] = obs["grid"]

            for row_i, row in enumerate(grid):
                for col_i, terrain_code in enumerate(row):
                    abs_y = vy + row_i
                    abs_x = vx + col_i
                    if (
                        0 <= abs_y < map_h
                        and 0 <= abs_x < map_w
                        and 0 <= terrain_code < NUM_CLASSES
                    ):
                        seed_counts[abs_y, abs_x, terrain_code] += 1

        counts[seed_idx] = seed_counts

    return counts
