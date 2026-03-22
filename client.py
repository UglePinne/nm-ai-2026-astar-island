"""
Astar Island — API Client.

Thin wrapper around the REST API. Each function does exactly one HTTP call
and returns parsed JSON. Domain-specific exceptions surface actionable
messages instead of raw tracebacks.
"""

from __future__ import annotations

from typing import Any

import requests

from config import BASE_URL, JWT_TOKEN


# ── Domain Exceptions ────────────────────────────────────────────────────────

class AstarAPIError(Exception):
    """Base exception for all Astar Island API errors."""


class AuthError(AstarAPIError):
    """401 — JWT token is invalid or expired."""


class TeamError(AstarAPIError):
    """403 — User is not on a team."""


class BudgetExhausted(AstarAPIError):
    """429 — Query budget exhausted or rate-limited."""


def _handle_response(resp: requests.Response, context: str) -> Any:
    """Check status and raise domain-specific exceptions."""
    if resp.status_code == 401:
        raise AuthError(
            f"{context}: JWT token invalid or expired. "
            f"Re-copy from app.ainm.no cookies → config.py"
        )
    if resp.status_code == 403:
        raise TeamError(
            f"{context}: Account is not on a team. "
            f"Join a team at app.ainm.no first."
        )
    if resp.status_code == 429:
        raise BudgetExhausted(
            f"{context}: Query budget exhausted or rate-limited. "
            f"Wait or check GET /budget."
        )
    resp.raise_for_status()  # catch any other HTTP errors
    return resp.json()


# ── Session Factory ──────────────────────────────────────────────────────────

def create_session() -> requests.Session:
    """Return an authenticated requests session using Bearer token."""
    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {JWT_TOKEN}"
    return session


# ── Round Endpoints ──────────────────────────────────────────────────────────

def get_rounds(session: requests.Session) -> list[dict]:
    """Fetch all rounds (public endpoint)."""
    resp = session.get(f"{BASE_URL}/astar-island/rounds")
    return _handle_response(resp, "GET /rounds")


def get_active_round(session: requests.Session) -> dict | None:
    """Fetch the currently active round, or None if no round is active."""
    rounds = get_rounds(session)
    return next((r for r in rounds if r["status"] == "active"), None)


def get_round_details(session: requests.Session, round_id: str) -> dict:
    """Fetch full round info: map dims, seeds_count, initial_states."""
    resp = session.get(f"{BASE_URL}/astar-island/rounds/{round_id}")
    return _handle_response(resp, f"GET /rounds/{round_id}")


def get_budget(session: requests.Session) -> dict:
    """Check remaining query budget: {round_id, queries_used, queries_max, active}."""
    resp = session.get(f"{BASE_URL}/astar-island/budget")
    return _handle_response(resp, "GET /budget")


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
    return _handle_response(resp, f"POST /simulate seed={seed_index}")


# ── Submission ───────────────────────────────────────────────────────────────

def submit_prediction(
    session: requests.Session,
    round_id: str,
    seed_index: int,
    prediction: list,
) -> dict:
    """
    Submit a H×W×6 probability tensor for one seed.

    Returns parsed response: {status, round_id, seed_index}.
    Resubmitting overwrites the previous prediction.
    """
    resp = session.post(
        f"{BASE_URL}/astar-island/submit",
        json={
            "round_id": round_id,
            "seed_index": seed_index,
            "prediction": prediction,
        },
    )
    return _handle_response(resp, f"POST /submit seed={seed_index}")


# ── Score / Analysis ─────────────────────────────────────────────────────────

def get_my_rounds(session: requests.Session) -> list[dict]:
    """Fetch all rounds with your team's scores, rank, and budget info."""
    resp = session.get(f"{BASE_URL}/astar-island/my-rounds")
    return _handle_response(resp, "GET /my-rounds")


def get_my_predictions(session: requests.Session, round_id: str) -> list[dict]:
    """Fetch your team's submitted predictions for a round."""
    resp = session.get(f"{BASE_URL}/astar-island/my-predictions/{round_id}")
    return _handle_response(resp, f"GET /my-predictions/{round_id}")


def get_round_analysis(
    session: requests.Session,
    round_id: str,
    seed_index: int,
) -> dict:
    """
    Fetch post-round analysis for one seed.

    Endpoint returns your submitted prediction and the organizer-computed
    ground-truth probability tensor for detailed error analysis.
    """
    resp = session.get(f"{BASE_URL}/astar-island/analysis/{round_id}/{seed_index}")
    return _handle_response(resp, f"GET /analysis/{round_id}/{seed_index}")
