"""
Astar Island — Configuration.

Centralizes all constants, API settings, and terrain definitions.
Paste your JWT token from app.ainm.no browser cookies before running.
"""

from dataclasses import dataclass


# ── API ──────────────────────────────────────────────────────────────────────

BASE_URL: str = "https://api.ainm.no"
JWT_TOKEN: str = "PASTE_YOUR_JWT_HERE"


# ── Query budget ─────────────────────────────────────────────────────────────

MAX_QUERIES: int = 50
MAX_VIEWPORT_SIZE: int = 15


# ── Prediction safety ────────────────────────────────────────────────────────

MIN_PROB_FLOOR: float = 0.01


# ── Terrain classes ──────────────────────────────────────────────────────────

TERRAIN_CLASSES: list[str] = [
    "Empty",       # 0
    "Settlement",  # 1
    "Port",        # 2
    "Ruin",        # 3
    "Forest",      # 4
    "Mountain",    # 5
]

NUM_CLASSES: int = len(TERRAIN_CLASSES)
