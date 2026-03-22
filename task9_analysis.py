"""
Task 9 — Post-Round Data-Science Analysis for Astar Island.

Goal
----
Build a rigorous, reproducible post-round analysis workflow that:
  1) Pulls prediction + ground-truth tensors from /analysis,
  2) Quantifies model quality with probabilistic metrics,
  3) Applies scikit-learn calibration (cross-validated),
  4) Produces actionable recommendations for next-round modeling.

Constraints
-----------
- Uses read-only API endpoints (no query budget consumed).
- Requires round to be completed/scoring for /analysis endpoint.
- Requires scikit-learn for calibration stage.

Usage
-----
python task9_analysis.py
python task9_analysis.py --round-id <uuid>
python task9_analysis.py --max-seeds 3
python task9_analysis.py --profile
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from client import (
    AstarAPIError,
    create_session,
    get_my_predictions,
    get_my_rounds,
    get_round_analysis,
)
from config import MIN_PROB_FLOOR, TERRAIN_CLASSES

try:
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError as exc:
    raise SystemExit(
        "scikit-learn is required for Task 9. Install with: pip install scikit-learn"
    ) from exc


EPS = 1e-12
REPORT_PATH = Path("task9_report.txt")


@dataclass(frozen=True, slots=True)
class Metrics:
    weighted_kl: float
    score: float
    brier: float
    ece: float


def _safe_prob(x: np.ndarray, floor: float = MIN_PROB_FLOOR) -> np.ndarray:
    """Floor and renormalize probability vectors, row-wise."""
    out = np.clip(x, floor, None)
    out /= np.sum(out, axis=1, keepdims=True)
    return out


def weighted_kl_divergence(p_true: np.ndarray, p_pred: np.ndarray, weights: np.ndarray) -> float:
    """Entropy-weighted KL(P||Q), aligned with competition scoring principles."""
    p = np.clip(p_true, EPS, 1.0)
    q = np.clip(p_pred, EPS, 1.0)
    kl = np.sum(p * np.log(p / q), axis=1)
    return float(np.sum(weights * kl) / (np.sum(weights) + EPS))


def score_from_weighted_kl(weighted_kl: float) -> float:
    """Map weighted KL to score using challenge formula."""
    raw = 100.0 * np.exp(-3.0 * weighted_kl)
    return float(np.clip(raw, 0.0, 100.0))


def brier_multiclass(p_true: np.ndarray, p_pred: np.ndarray) -> float:
    """Mean multiclass Brier score using probabilistic targets."""
    return float(np.mean(np.sum((p_true - p_pred) ** 2, axis=1)))


def expected_calibration_error(p_true: np.ndarray, p_pred: np.ndarray, bins: int = 10) -> float:
    """
    Soft-label ECE.

    Confidence is max predicted probability per sample.
    Accuracy proxy is expected correctness under soft labels: p_true[argmax(p_pred)].
    """
    conf = np.max(p_pred, axis=1)
    pred_class = np.argmax(p_pred, axis=1)
    soft_acc = p_true[np.arange(len(p_true)), pred_class]

    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(conf)
    ece = 0.0

    for i in range(bins):
        left, right = edges[i], edges[i + 1]
        if i < bins - 1:
            mask = (conf >= left) & (conf < right)
        else:
            mask = (conf >= left) & (conf <= right)

        if not np.any(mask):
            continue

        bin_conf = float(np.mean(conf[mask]))
        bin_acc = float(np.mean(soft_acc[mask]))
        ece += (np.sum(mask) / total) * abs(bin_acc - bin_conf)

    return float(ece)


def compute_metrics(p_true: np.ndarray, p_pred: np.ndarray) -> Metrics:
    """Compute the core model-quality metrics for the full cell dataset."""
    entropy = -np.sum(np.clip(p_true, EPS, 1.0) * np.log(np.clip(p_true, EPS, 1.0)), axis=1)
    wkl = weighted_kl_divergence(p_true, p_pred, entropy)
    return Metrics(
        weighted_kl=wkl,
        score=score_from_weighted_kl(wkl),
        brier=brier_multiclass(p_true, p_pred),
        ece=expected_calibration_error(p_true, p_pred, bins=10),
    )


def _choose_round(my_rounds: list[dict], round_id: str | None) -> dict | None:
    """Pick requested round, else latest completed/scoring round with submissions."""
    if round_id:
        return next((r for r in my_rounds if r.get("id") == round_id), None)

    candidates = [
        r
        for r in my_rounds
        if r.get("status") in {"completed", "scoring"}
        and int(r.get("seeds_submitted", 0)) > 0
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda r: int(r.get("round_number", -1)))


def _as_matrix(prob_grid: list[list[list[float]]]) -> np.ndarray:
    """Convert HxWxC nested lists into (N, C) float matrix."""
    arr = np.asarray(prob_grid, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 6:
        raise ValueError(f"Expected [H,W,6], got shape={arr.shape}")
    return arr.reshape(-1, arr.shape[2])


def _collect_analysis_data(session: Any, round_id: str, max_seeds: int | None) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Fetch prediction and ground-truth tensors for available submitted seeds."""
    rows = get_my_predictions(session, round_id)
    seed_indices = sorted(
        {
            int(r.get("seed_index"))
            for r in rows
            if r.get("seed_index") is not None
        }
    )

    if max_seeds is not None:
        seed_indices = seed_indices[:max_seeds]

    if not seed_indices:
        raise ValueError("No submitted seeds found for selected round.")

    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    loaded: list[int] = []

    for seed_idx in seed_indices:
        try:
            analysis = get_round_analysis(session, round_id, seed_idx)
        except AstarAPIError:
            continue

        pred = _as_matrix(analysis["prediction"])
        truth = _as_matrix(analysis["ground_truth"])

        x_parts.append(pred)
        y_parts.append(truth)
        loaded.append(seed_idx)

    if not x_parts:
        raise ValueError("No analysis data available yet. Round may still be active.")

    x = np.vstack(x_parts)
    y = np.vstack(y_parts)
    return _safe_prob(x), _safe_prob(y), loaded


def _cv_calibrate(x: np.ndarray, y: np.ndarray, n_splits: int = 5) -> np.ndarray:
    """Cross-validated calibration using scikit-learn pipeline + ridge regression."""
    n_samples = len(x)
    splits = min(n_splits, max(2, n_samples // 500))
    kf = KFold(n_splits=splits, shuffle=True, random_state=42)

    oof = np.zeros_like(y)
    weights = -np.sum(np.clip(y, EPS, 1.0) * np.log(np.clip(y, EPS, 1.0)), axis=1)

    for train_idx, test_idx in kf.split(x):
        model = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("reg", MultiOutputRegressor(Ridge(alpha=1.0))),
            ]
        )
        model.fit(x[train_idx], y[train_idx], reg__sample_weight=weights[train_idx])
        oof[test_idx] = model.predict(x[test_idx])

    return _safe_prob(oof)


def _fit_full_coefficients(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fit full model and return a 6x6 class interaction coefficient matrix."""
    weights = -np.sum(np.clip(y, EPS, 1.0) * np.log(np.clip(y, EPS, 1.0)), axis=1)

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("reg", MultiOutputRegressor(Ridge(alpha=1.0))),
        ]
    )
    model.fit(x, y, reg__sample_weight=weights)

    estimators = model.named_steps["reg"].estimators_
    return np.vstack([est.coef_ for est in estimators])


def _classwise_mae(p_true: np.ndarray, p_pred: np.ndarray) -> np.ndarray:
    """Mean absolute error per terrain class."""
    return np.mean(np.abs(p_true - p_pred), axis=0)


def _build_report(
    round_info: dict,
    loaded_seeds: list[int],
    baseline: Metrics,
    calibrated: Metrics,
    mae_before: np.ndarray,
    mae_after: np.ndarray,
    coef_matrix: np.ndarray,
    runtime_s: float,
) -> str:
    """Build human-readable report with diagnostics and recommendations."""
    class_names = TERRAIN_CLASSES
    delta_score = calibrated.score - baseline.score
    delta_wkl = baseline.weighted_kl - calibrated.weighted_kl

    worst_before = int(np.argmax(mae_before))
    best_improve = int(np.argmax(mae_before - mae_after))

    lines: list[str] = []
    lines.append("Task 9 — Post-Round Data-Science Analysis")
    lines.append("=" * 48)
    lines.append(f"Round: #{round_info.get('round_number')} ({round_info.get('id')})")
    lines.append(f"Status: {round_info.get('status')}")
    lines.append(f"Seeds analyzed: {loaded_seeds}")
    lines.append("")

    lines.append("Baseline metrics")
    lines.append("-" * 16)
    lines.append(f"Weighted KL: {baseline.weighted_kl:.6f}")
    lines.append(f"Score:       {baseline.score:.4f}")
    lines.append(f"Brier:       {baseline.brier:.6f}")
    lines.append(f"ECE:         {baseline.ece:.6f}")
    lines.append("")

    lines.append("Cross-validated calibrated metrics (scikit-learn Ridge)")
    lines.append("-" * 54)
    lines.append(f"Weighted KL: {calibrated.weighted_kl:.6f}")
    lines.append(f"Score:       {calibrated.score:.4f}")
    lines.append(f"Brier:       {calibrated.brier:.6f}")
    lines.append(f"ECE:         {calibrated.ece:.6f}")
    lines.append(f"Delta score: {delta_score:+.4f}")
    lines.append(f"Delta WKL:   {delta_wkl:+.6f}")
    lines.append("")

    lines.append("Classwise MAE (before -> after)")
    lines.append("-" * 30)
    for idx, name in enumerate(class_names):
        lines.append(f"{idx} {name:<10}: {mae_before[idx]:.6f} -> {mae_after[idx]:.6f}")
    lines.append("")

    lines.append("Actionable recommendations")
    lines.append("-" * 25)
    lines.append(
        f"1) Highest baseline error class: {class_names[worst_before]} "
        f"(MAE={mae_before[worst_before]:.6f}). Prioritize this class in feature engineering."
    )
    lines.append(
        f"2) Largest calibration gain class: {class_names[best_improve]} "
        f"(ΔMAE={(mae_before[best_improve] - mae_after[best_improve]):+.6f})."
    )
    lines.append(
        "3) Keep probability floor and renormalization in submission pipeline to avoid KL blowups."
    )
    lines.append(
        "4) Use this calibration layer as a post-processor after your physics/heuristic predictor."
    )
    lines.append("")

    lines.append("Learned class-interaction coefficient matrix (target_class x input_class)")
    lines.append("-" * 66)
    lines.append(np.array2string(coef_matrix, precision=4, suppress_small=True))
    lines.append("")
    lines.append(f"Runtime: {runtime_s:.3f}s")

    return "\n".join(lines)


def run_task9(round_id: str | None, max_seeds: int | None) -> str:
    """Main analysis workflow."""
    start = time.perf_counter()
    session = create_session()

    rounds = get_my_rounds(session)
    selected = _choose_round(rounds, round_id)
    if selected is None:
        raise ValueError(
            "No completed/scoring round with submitted seeds found. "
            "Submit predictions first, then rerun Task 9."
        )

    rid = selected["id"]
    x_pred, y_true, loaded_seeds = _collect_analysis_data(session, rid, max_seeds=max_seeds)

    baseline_pred = _safe_prob(x_pred)
    calibrated_pred = _cv_calibrate(x_pred, y_true)

    baseline_metrics = compute_metrics(y_true, baseline_pred)
    calibrated_metrics = compute_metrics(y_true, calibrated_pred)

    mae_before = _classwise_mae(y_true, baseline_pred)
    mae_after = _classwise_mae(y_true, calibrated_pred)

    coef_matrix = _fit_full_coefficients(x_pred, y_true)

    runtime_s = time.perf_counter() - start
    report = _build_report(
        round_info=selected,
        loaded_seeds=loaded_seeds,
        baseline=baseline_metrics,
        calibrated=calibrated_metrics,
        mae_before=mae_before,
        mae_after=mae_after,
        coef_matrix=coef_matrix,
        runtime_s=runtime_s,
    )
    REPORT_PATH.write_text(report, encoding="utf-8")
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 9 post-round analysis")
    parser.add_argument("--round-id", type=str, default=None, help="Explicit round UUID")
    parser.add_argument(
        "--max-seeds",
        type=int,
        default=None,
        help="Limit number of seeds analyzed (for quick iteration)",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Enable cProfile and write task9_profile.txt",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if not args.profile:
        print(run_task9(round_id=args.round_id, max_seeds=args.max_seeds))
        print(f"\nSaved report -> {REPORT_PATH}")
        return

    profiler = cProfile.Profile()
    profiler.enable()
    report = run_task9(round_id=args.round_id, max_seeds=args.max_seeds)
    profiler.disable()

    stats_stream = io.StringIO()
    pstats.Stats(profiler, stream=stats_stream).sort_stats("cumtime").print_stats(30)
    Path("task9_profile.txt").write_text(stats_stream.getvalue(), encoding="utf-8")

    print(report)
    print(f"\nSaved report -> {REPORT_PATH}")
    print("Saved profile -> task9_profile.txt")


if __name__ == "__main__":
    try:
        main()
    except (AstarAPIError, ValueError) as exc:
        print(f"[Task9] {exc}")
