"""
Astar Island — API Client.

Thin wrapper around the REST API. Each function does exactly one HTTP call
and returns the parsed JSON (or raw Response for submission).
"""

from __future__ import annotations

import requests

from config import BASE_URL, JWT_TOKEN


# ── Session Factory ──────────────────────────────────────────────────────────

def create_session() -> requests.Session:
    """Return an authenticated requests session using Bearer token."""
    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {JWT_TOKEN}"
    return session


# ── Round Endpoints ──────────────────────────────────────────────────────────

def get_active_round(session: requests.Session) -> dict | None:
    """Fetch the currently active round, or None if no round is active."""
    resp = session.get(f"{BASE_URL}/astar-island/rounds")
    resp.raise_for_status()
    rounds: list[dict] = resp.json()
    return next((r for r in rounds if r["status"] == "active"), None)


def get_round_details(session: requests.Session, round_id: str) -> dict:
    """Fetch full round info: map dims, seeds_count, initial_states."""
    resp = session.get(f"{BASE_URL}/astar-island/rounds/{round_id}")
    resp.raise_for_status()
    return resp.json()


# ── Simulation ───────────────────────────────────────────────────────────────

def simulate(
    session: requests.Session,
    round_id: str,
    seed_index: int,
    viewport_x: int,
    viewport_y: int,
    viewport_w: int,
    viewport_h: int,
) -> dict:
    """
    Run one simulation query through a viewport window.

    Returns dict with keys: grid, settlements, viewport.
    Consumes 1 query from the round's 50-query budget.
    """
    resp = session.post(
        f"{BASE_URL}/astar-island/simulate",
        json={
            "round_id": round_id,
            "seed_index": seed_index,
            "viewport_x": viewport_x,
            "viewport_y": viewport_y,
            "viewport_w": viewport_w,
            "viewport_h": viewport_h,
        },
    )
    resp.raise_for_status()
    return resp.json()


# ── Submission ───────────────────────────────────────────────────────────────

def submit_prediction(
    session: requests.Session,
    round_id: str,
    seed_index: int,
    prediction: list,
) -> requests.Response:
    """
    Submit a H×W×6 probability tensor for one seed.

    Returns the raw Response so callers can inspect status + body.
    """
    resp = session.post(
        f"{BASE_URL}/astar-island/submit",
        json={
            "round_id": round_id,
            "seed_index": seed_index,
            "prediction": prediction,
        },
    )
    return resp
