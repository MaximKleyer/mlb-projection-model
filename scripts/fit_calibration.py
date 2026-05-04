"""
Fit a Platt-scaling calibration for win probability outputs.

Problem: backtests show the model is systematically under-confident on
home favorites. When it predicts 64% home win probability, the home team
actually wins ~76% of the time. The relative ordering is right
(higher predicted prob = higher actual win rate) but the values are too
compressed toward 50%.

Fix: Platt scaling. Fit a logistic function:

    p_calibrated = sigmoid(a * logit(p_raw) + b)

via maximum likelihood on (predicted_prob, actual_outcome) pairs from
past backtests. Two parameters, fits in milliseconds, requires only the
backtest results we already have.

This stretches confident predictions further from 50% if `a > 1`, and
shifts the whole curve up or down via `b`.

Output: data/calibration.json — read by project_game_v2() at inference time.

Usage:
    # Use existing 2024 + 2025 backtest results to fit
    python scripts/fit_calibration.py --backtests data/backtest_games_2024.csv data/backtest_games_2025.csv

    # Or just one season
    python scripts/fit_calibration.py --backtests data/backtest_games_2024.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent.parent / "data"


def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def neg_log_likelihood(params: tuple, raw_probs: np.ndarray, outcomes: np.ndarray) -> float:
    """Negative log-likelihood of (a, b) under Platt scaling."""
    a, b = params
    logits = logit(raw_probs)
    calibrated = sigmoid(a * logits + b)
    calibrated = np.clip(calibrated, 1e-12, 1 - 1e-12)
    return -np.mean(
        outcomes * np.log(calibrated) + (1 - outcomes) * np.log(1 - calibrated)
    )


def fit_platt(raw_probs: np.ndarray, outcomes: np.ndarray) -> tuple[float, float]:
    """
    Fit Platt scaling parameters (a, b) by minimizing log loss.

    Returns (a, b) such that calibrated = sigmoid(a * logit(raw) + b).
    Identity calibration is (a=1, b=0).
    """
    from scipy.optimize import minimize

    result = minimize(
        neg_log_likelihood,
        x0=(1.0, 0.0),
        args=(raw_probs, outcomes),
        method="Nelder-Mead",
        options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 1000},
    )
    return float(result.x[0]), float(result.x[1])


def calibration_table(probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Bucket predictions and compute predicted vs actual rate per bucket."""
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs < hi if i < n_bins - 1 else probs <= hi)
        n = int(mask.sum())
        if n == 0:
            continue
        rows.append({
            "bucket": f"{lo:.0%}-{hi:.0%}",
            "n_games": n,
            "predicted": float(probs[mask].mean()),
            "actual": float(outcomes[mask].mean()),
            "diff": float(outcomes[mask].mean() - probs[mask].mean()),
        })
    return pd.DataFrame(rows)


def expected_calibration_error(probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10) -> float:
    cal = calibration_table(probs, outcomes, n_bins)
    if len(cal) == 0:
        return float("nan")
    weights = cal["n_games"] / cal["n_games"].sum()
    return float((weights * cal["diff"].abs()).sum())


def brier(probs: np.ndarray, outcomes: np.ndarray) -> float:
    return float(np.mean((probs - outcomes) ** 2))


def log_loss(probs: np.ndarray, outcomes: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(probs, eps, 1 - eps)
    return float(-np.mean(outcomes * np.log(p) + (1 - outcomes) * np.log(1 - p)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backtests", nargs="+", type=Path, required=True,
                        help="One or more backtest result CSVs to use as training data")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "calibration.json")
    args = parser.parse_args()

    # Load and concatenate all backtests
    dfs = []
    for path in args.backtests:
        if not path.exists():
            print(f"  Skipping {path} (not found)")
            continue
        df = pd.read_csv(path)
        df["_source"] = path.stem
        dfs.append(df)
        print(f"  Loaded {len(df):,} rows from {path}")

    if not dfs:
        print("No backtest files loaded. Aborting.")
        return

    df = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal training games: {len(df):,}")

    raw_probs = df["predicted_home_win_prob"].astype(float).values
    outcomes = df["actual_home_won"].astype(int).values

    # Drop any NaN rows defensively
    valid = ~(np.isnan(raw_probs) | np.isnan(outcomes))
    raw_probs, outcomes = raw_probs[valid], outcomes[valid]

    print(f"Valid (non-NaN) games: {len(raw_probs):,}")

    # Pre-fit metrics
    print("\n--- Before calibration ---")
    pre_brier = brier(raw_probs, outcomes)
    pre_logloss = log_loss(raw_probs, outcomes)
    pre_ece = expected_calibration_error(raw_probs, outcomes)
    pre_acc = float(((raw_probs >= 0.5) == outcomes.astype(bool)).mean())
    print(f"  Accuracy:  {pre_acc:.4f}")
    print(f"  Brier:     {pre_brier:.4f}")
    print(f"  Log loss:  {pre_logloss:.4f}")
    print(f"  ECE:       {pre_ece:.4f}")

    # Fit Platt
    print("\nFitting Platt scaling (sigmoid(a * logit(p) + b))...")
    a, b = fit_platt(raw_probs, outcomes)
    print(f"  a = {a:.4f}  (>1 means stretch confidence away from 50%)")
    print(f"  b = {b:+.4f}  (>0 means shift toward home wins, <0 toward away)")

    # Apply
    calibrated = sigmoid(a * logit(raw_probs) + b)

    # Post-fit metrics
    print("\n--- After calibration ---")
    post_brier = brier(calibrated, outcomes)
    post_logloss = log_loss(calibrated, outcomes)
    post_ece = expected_calibration_error(calibrated, outcomes)
    post_acc = float(((calibrated >= 0.5) == outcomes.astype(bool)).mean())
    print(f"  Accuracy:  {post_acc:.4f}  ({post_acc - pre_acc:+.4f})")
    print(f"  Brier:     {post_brier:.4f}  ({post_brier - pre_brier:+.4f})")
    print(f"  Log loss:  {post_logloss:.4f}  ({post_logloss - pre_logloss:+.4f})")
    print(f"  ECE:       {post_ece:.4f}  ({post_ece - pre_ece:+.4f})")

    # Per-bucket comparison
    print("\n--- Calibration table comparison ---")
    pre_cal = calibration_table(raw_probs, outcomes)
    post_cal = calibration_table(calibrated, outcomes)
    print(f"\n  RAW:")
    print(pre_cal.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\n  CALIBRATED:")
    print(post_cal.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Save
    args.out.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "platt_a": a,
        "platt_b": b,
        "training_games": int(len(raw_probs)),
        "training_sources": [str(p) for p in args.backtests],
        "pre_calibration": {
            "accuracy": pre_acc,
            "brier": pre_brier,
            "log_loss": pre_logloss,
            "ece": pre_ece,
        },
        "post_calibration": {
            "accuracy": post_acc,
            "brier": post_brier,
            "log_loss": post_logloss,
            "ece": post_ece,
        },
    }
    with open(args.out, "w") as f:
        json.dump(config, f, indent=2)
    print(f"\nCalibration written to {args.out}")
    print("\nNext: re-run a backtest. project_game_v2() will auto-detect this file")
    print("and apply calibration to home_win_prob outputs.")


if __name__ == "__main__":
    main()
