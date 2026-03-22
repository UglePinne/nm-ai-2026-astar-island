"""
Astar Island — Configuration.

Centralizes all constants, API settings, and terrain definitions.
Paste your JWT token from app.ainm.no browser cookies before running.
"""

from dataclasses import dataclass


# ── API ──────────────────────────────────────────────────────────────────────

BASE_URL: str = "https://api.ainm.no"
JWT_TOKEN: str = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiI2ZjVjZTg1Ni1hNWIzLTRkNTItYmM1Ni03NmY2MzQ4ODhjNjYiLCJlbWFpbCI6ImJyeWFsZWtAZ21haWwuY29tIiwiaXNfYWRtaW4iOmZhbHNlLCJleHAiOjE3NzQ3NTUwMzl9.SG0uGwnkg3GCpF63YmQz3fWRWrPxUU2IYA6mOboMPK0"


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


# ── Internal code → prediction class mapping ────────────────────────────────
# The simulation API returns codes 0-5 as-is, but also uses 10=Ocean
# and 11=Plains.  All three "empty" variants (0, 10, 11) map to class 0.

INTERNAL_TO_CLASS: dict[int, int] = {
    0: 0,   # Empty   → class 0
    1: 1,   # Settlement
    2: 2,   # Port
    3: 3,   # Ruin
    4: 4,   # Forest
    5: 5,   # Mountain
    10: 0,  # Ocean   → class 0
    11: 0,  # Plains  → class 0
}
