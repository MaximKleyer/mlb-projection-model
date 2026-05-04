"""
Compute backtest metrics and generate a markdown report.

Reads the per-game predictions from run_backtest.py and produces:
  - Headline metrics: MAE, RMSE on totals; accuracy, Brier on win prediction
  - Comparison vs baselines (always-9-runs, home-team-always)
  - Calibration analysis (reliability table by predicted-prob bucket)
  - Error decomposition by venue, month, total range
  - Markdown report saved to data/backtest_report.md
  - PNG calibration plot if matplotlib is installed

Usage:
    python scripts/compute_backtest_report.py --results data/backtest_games_2024.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent.parent / "data"


# === Headline metric calculators =============================================

def mae(predictions: np.ndarray, actuals: np.ndarray) -> float:
    return float(np.mean(np.abs(predictions - actuals)))


def rmse(predictions: np.ndarray, actuals: np.ndarray) -> float:
    return float(np.sqrt(np.mean((predictions - actuals) ** 2)))


def brier_score(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """Brier score for binary outcomes. Lower is better. Random = 0.25."""
    return float(np.mean((probs - outcomes) ** 2))


def log_loss(probs: np.ndarray, outcomes: np.ndarray, eps: float = 1e-12) -> float:
    """Binary log loss. Lower is better."""
    p = np.clip(probs, eps, 1 - eps)
    return float(-np.mean(outcomes * np.log(p) + (1 - outcomes) * np.log(1 - p)))


def accuracy(probs: np.ndarray, outcomes: np.ndarray, threshold: float = 0.5) -> float:
    return float(np.mean((probs >= threshold) == outcomes.astype(bool)))


# === Calibration analysis ====================================================

def calibration_table(probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """
    Bucket predictions by predicted probability and compute actual outcome
    rate per bucket. A perfectly calibrated model has predicted ≈ actual
    in every row.
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (probs >= lo) & (probs < hi if i < n_bins - 1 else probs <= hi)
        n = mask.sum()
        if n == 0:
            rows.append({
                "bucket": f"{lo:.0%}-{hi:.0%}",
                "n_games": 0,
                "predicted_avg": np.nan,
                "actual_rate": np.nan,
                "diff": np.nan,
            })
        else:
            rows.append({
                "bucket": f"{lo:.0%}-{hi:.0%}",
                "n_games": int(n),
                "predicted_avg": float(probs[mask].mean()),
                "actual_rate": float(outcomes[mask].mean()),
                "diff": float(outcomes[mask].mean() - probs[mask].mean()),
            })
    return pd.DataFrame(rows)


def expected_calibration_error(probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10) -> float:
    """
    ECE: weighted average of |predicted - actual| across calibration bins.
    Single-number summary of calibration quality. 0 = perfect.
    """
    cal = calibration_table(probs, outcomes, n_bins)
    cal = cal.dropna(subset=["predicted_avg"])
    if len(cal) == 0:
        return float("nan")
    weights = cal["n_games"] / cal["n_games"].sum()
    return float((weights * cal["diff"].abs()).sum())


# === Error decomposition =====================================================

def error_by_group(df: pd.DataFrame, group_col: str, error_col: str = "abs_total_error") -> pd.DataFrame:
    """Mean error grouped by some column. Useful for finding systematic biases."""
    g = df.groupby(group_col)[error_col].agg(["mean", "count", "std"])
    g = g.sort_values("mean", ascending=False)
    g.columns = ["mean_error", "n_games", "std_error"]
    return g.reset_index()


# === Calibration plot (optional) =============================================

def save_calibration_plot(probs: np.ndarray, outcomes: np.ndarray, out_path: Path) -> bool:
    """Reliability diagram. Returns True if saved, False if matplotlib missing."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    cal = calibration_table(probs, outcomes, n_bins=10).dropna(subset=["predicted_avg"])

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
    sizes = cal["n_games"] / cal["n_games"].max() * 400 + 30
    ax.scatter(cal["predicted_avg"], cal["actual_rate"], s=sizes,
               alpha=0.7, edgecolor="black", linewidth=0.5,
               label="Model (size = games in bucket)")
    ax.plot(cal["predicted_avg"], cal["actual_rate"], color="C0", alpha=0.5)
    ax.set_xlabel("Predicted home win probability")
    ax.set_ylabel("Actual home win rate")
    ax.set_title("Reliability diagram\n(closer to diagonal = better calibrated)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return True


# === Main report =============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DATA_DIR / "backtest_report.md")
    parser.add_argument("--plot", type=Path, default=DATA_DIR / "backtest_calibration.png")
    args = parser.parse_args()

    df = pd.read_csv(args.results)
    if len(df) == 0:
        print("Empty results file.")
        return

    print(f"Loaded {len(df):,} games from {args.results}")

    # Add useful columns
    df["abs_total_error"] = (df["predicted_total"] - df["actual_total"]).abs()
    df["signed_total_error"] = df["predicted_total"] - df["actual_total"]
    df["abs_margin_error"] = (
        (df["predicted_home_runs"] - df["predicted_away_runs"])
        - (df["actual_home_runs"] - df["actual_away_runs"])
    ).abs()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month

    # Headline metrics
    pred_total = df["predicted_total"].values
    actual_total = df["actual_total"].values
    pred_p = df["predicted_home_win_prob"].values
    actual_w = df["actual_home_won"].values

    model_mae = mae(pred_total, actual_total)
    model_rmse = rmse(pred_total, actual_total)
    model_acc = accuracy(pred_p, actual_w)
    model_brier = brier_score(pred_p, actual_w)
    model_logloss = log_loss(pred_p, actual_w)
    model_ece = expected_calibration_error(pred_p, actual_w)

    # Baselines
    league_avg_total = float(actual_total.mean())  # ~9 runs
    naive_mae = mae(np.full_like(actual_total, league_avg_total, dtype=float), actual_total)
    naive_rmse = rmse(np.full_like(actual_total, league_avg_total, dtype=float), actual_total)
    home_always_acc = float(actual_w.mean())  # how often home wins
    home_always_brier = brier_score(np.full_like(actual_w, home_always_acc, dtype=float), actual_w)

    # Build the markdown report
    lines = []
    lines.append("# MLB Projection Model — Backtest Report\n")
    lines.append(f"- **Games scored:** {len(df):,}")
    lines.append(f"- **Date range:** {df['date'].min().date()} to {df['date'].max().date()}")
    lines.append(f"- **Years covered:** {sorted(df['year'].unique().tolist())}")
    if "split_data_used" in df.columns:
        sp_used = df["split_data_used"].mean()
        lines.append(f"- **Splits used:** {sp_used:.0%} of games\n")
    else:
        lines.append("")

    lines.append("## Total runs prediction\n")
    lines.append("| Metric | Model | Baseline (always 9 runs) | Δ |")
    lines.append("|---|---|---|---|")
    lines.append(f"| MAE  | **{model_mae:.3f}** | {naive_mae:.3f} | {(naive_mae - model_mae):+.3f} |")
    lines.append(f"| RMSE | **{model_rmse:.3f}** | {naive_rmse:.3f} | {(naive_rmse - model_rmse):+.3f} |")
    lines.append(f"\nLeague avg total runs (this sample): {league_avg_total:.2f}\n")
    if model_mae < naive_mae:
        lines.append(f"✓ Model beats naive baseline by {naive_mae - model_mae:.3f} runs on MAE.\n")
    else:
        lines.append(f"⚠ Model is WORSE than naive baseline by {model_mae - naive_mae:.3f} runs MAE. Investigate.\n")

    lines.append("## Win prediction\n")
    lines.append("| Metric | Model | Baseline (home always) | Δ |")
    lines.append("|---|---|---|---|")
    lines.append(f"| Accuracy   | **{model_acc:.3f}** | {home_always_acc:.3f} | {(model_acc - home_always_acc):+.3f} |")
    lines.append(f"| Brier      | **{model_brier:.4f}** | {home_always_brier:.4f} | {(home_always_brier - model_brier):+.4f} |")
    lines.append(f"| Log loss   | **{model_logloss:.4f}** | — | — |")
    lines.append(f"| ECE        | **{model_ece:.4f}** | — | — |")
    lines.append("")
    if model_brier < home_always_brier:
        lines.append(f"✓ Model beats home-always baseline by {home_always_brier - model_brier:.4f} Brier.\n")
    else:
        lines.append(f"⚠ Model Brier worse than home-always baseline. Check sign of predictions.\n")

    lines.append("## Calibration\n")
    lines.append("How predicted home-win-probabilities match actual outcomes per bucket:\n")
    cal = calibration_table(pred_p, actual_w)
    lines.append("| Predicted bucket | Games | Avg predicted | Actual rate | Diff |")
    lines.append("|---|---|---|---|---|")
    for _, r in cal.iterrows():
        if r["n_games"] == 0:
            continue
        lines.append(
            f"| {r['bucket']} | {int(r['n_games']):,} | "
            f"{r['predicted_avg']:.3f} | {r['actual_rate']:.3f} | "
            f"{r['diff']:+.3f} |"
        )
    lines.append("")
    lines.append(f"ECE (weighted avg miscalibration): **{model_ece:.4f}**. "
                 "Lower is better; <0.02 is well-calibrated, 0.02–0.05 is okay, "
                 ">0.05 means systematic miscalibration.\n")

    lines.append("## Error decomposition\n")

    lines.append("### By month\n")
    by_month = df.groupby("month")["abs_total_error"].agg(["mean", "count"])
    by_month.columns = ["mean_abs_error", "n_games"]
    lines.append("| Month | Games | MAE on totals |")
    lines.append("|---|---|---|")
    for month, row in by_month.iterrows():
        lines.append(f"| {month} | {int(row['n_games']):,} | {row['mean_abs_error']:.3f} |")
    lines.append("")

    lines.append("### By venue (worst 10 — biggest model errors)\n")
    by_venue_worst = error_by_group(df, "venue").head(10)
    lines.append("| Venue | Games | MAE on totals |")
    lines.append("|---|---|---|")
    for _, r in by_venue_worst.iterrows():
        lines.append(f"| {r['venue']} | {int(r['n_games']):,} | {r['mean_error']:.3f} |")
    lines.append("")

    lines.append("### Bias check (signed errors, by month)\n")
    bias_by_month = df.groupby("month")["signed_total_error"].mean()
    lines.append("Positive = model OVERPREDICTS runs. Negative = UNDERPREDICTS.\n")
    lines.append("| Month | Mean signed error |")
    lines.append("|---|---|")
    for month, val in bias_by_month.items():
        lines.append(f"| {month} | {val:+.3f} |")
    lines.append("")

    lines.append("### Worst single-game misses\n")
    worst = df.nlargest(10, "abs_total_error")[
        ["date", "home_team", "away_team", "predicted_total", "actual_total", "abs_total_error"]
    ]
    lines.append("| Date | Matchup | Predicted | Actual | Error |")
    lines.append("|---|---|---|---|---|")
    for _, r in worst.iterrows():
        lines.append(
            f"| {r['date'].date()} | {r['away_team']} @ {r['home_team']} | "
            f"{r['predicted_total']:.2f} | {int(r['actual_total'])} | "
            f"{r['abs_total_error']:.2f} |"
        )
    lines.append("")

    lines.append("## What good looks like\n")
    lines.append("Reference points (industry benchmarks):\n")
    lines.append("- **MAE on totals:** ~2.4 (good), ~2.1 (Vegas closing line)")
    lines.append("- **Brier score:** ~0.245 (good), ~0.232 (Vegas closing line)")
    lines.append("- **Win accuracy:** 55%+ (good), ~58% (Vegas closing line)")
    lines.append("- **ECE:** <0.03 (well-calibrated)")
    lines.append("")
    lines.append("If we beat the naive baselines comfortably and land within 0.2-0.3 MAE / "
                 "0.01 Brier of Vegas, that's a competitive public model. Beating Vegas would "
                 "be remarkable; tying it is a strong achievement.\n")

    # Write report
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport written: {args.out}")

    # Calibration plot
    plot_saved = save_calibration_plot(pred_p, actual_w, args.plot)
    if plot_saved:
        print(f"Calibration plot: {args.plot}")
    else:
        print("(matplotlib not installed — skipped calibration plot. `pip install matplotlib` to enable)")

    # Print summary to console
    print("\n" + "=" * 60)
    print("  HEADLINE METRICS")
    print("=" * 60)
    print(f"  Games:           {len(df):,}")
    print(f"  Total runs MAE:  {model_mae:.3f}  (baseline: {naive_mae:.3f})")
    print(f"  Total runs RMSE: {model_rmse:.3f}  (baseline: {naive_rmse:.3f})")
    print(f"  Win accuracy:    {model_acc:.3f}  (home-always: {home_always_acc:.3f})")
    print(f"  Brier:           {model_brier:.4f}  (home-always: {home_always_brier:.4f})")
    print(f"  ECE:             {model_ece:.4f}  (lower = better-calibrated)")
    print(f"\nFull report: {args.out}")


if __name__ == "__main__":
    main()
