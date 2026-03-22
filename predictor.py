"""
Astar Island — Prediction Builder.

Blends initial-state priors with empirical observation frequencies
to produce valid H×W×6 probability tensors for submission.
"""

from __future__ import annotations

import numpy as np

from config import NUM_CLASSES, MIN_PROB_FLOOR


# ── Prior Builder ────────────────────────────────────────────────────────────

def build_initial_prior(
    initial_states: list[dict],
    map_h: int,
    map_w: int,
) -> dict[int, np.ndarray]:
    """
    Create a soft prior from each seed's known initial terrain grid.

    Mountains / Forests tend to persist; other terrain evolves.
    Each cell gets a boosted probability for its initial type.
    """
    priors: dict[int, np.ndarray] = {}

    for seed_idx, state in enumerate(initial_states):
        prior = np.full(
            (map_h, map_w, NUM_CLASSES), MIN_PROB_FLOOR, dtype=np.float64
        )
        grid: list[list[int]] = state["grid"]

        for y, row in enumerate(grid):
            for x, code in enumerate(row):
                if 0 <= code < NUM_CLASSES:
                    prior[y, x, code] += 0.5          # boost initial type

        # Normalise each cell to sum to 1
        prior /= prior.sum(axis=2, keepdims=True)
        priors[seed_idx] = prior

    return priors


# ── Prediction Builder ───────────────────────────────────────────────────────

def build_predictions(
    counts: dict[int, np.ndarray],
    priors: dict[int, np.ndarray],
    map_h: int,
    map_w: int,
) -> dict[int, np.ndarray]:
    """
    Merge observed frequencies with initial-state priors.

    - Observed cells use smoothed empirical frequency.
    - Unobserved cells fall back to initial-state prior.
    - A minimum probability floor is enforced everywhere, then renormalised.
    """
    predictions: dict[int, np.ndarray] = {}

    for seed_idx in counts:
        seed_counts = counts[seed_idx]           # (H, W, C)
        prior = priors[seed_idx]                 # (H, W, C)
        total_obs = seed_counts.sum(axis=2)      # (H, W)

        # Smoothed empirical: (count + floor) / (total + floor*C)
        smoothed = (seed_counts + MIN_PROB_FLOOR) / (
            total_obs[..., np.newaxis] + MIN_PROB_FLOOR * NUM_CLASSES
        )

        # Where total_obs == 0, use prior instead
        observed_mask = total_obs > 0            # (H, W)
        pred = np.where(observed_mask[..., np.newaxis], smoothed, prior)

        # Final safety: clamp floor and renormalise
        pred = np.clip(pred, MIN_PROB_FLOOR, None)
        pred /= pred.sum(axis=2, keepdims=True)

        predictions[seed_idx] = pred

    return predictions
