"""
Stability analysis: year-over-year correlation of each metric.

Metrics with high YoY correlation (Sprint Speed, Bat Speed, K%, Whiff%)
are stable skill — the projection should weight them heavily with light
regression. Metrics with low correlation (BABIP, LD%) are noisy and
should be regressed hard toward the league mean.

This is the empirical foundation for choosing per-metric regression
weights, the standard refinement that turns a Marcel-quality projection
system into a ZiPS-quality one.

Run:
    cd mlb_model/
    python -m scripts.stability_analysis
"""

import sys
from pathlib import Path
import warnings

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import load_batters, load_pitchers


def yoy_correlation(df: pd.DataFrame, metric: str, min_pa: int = 100) -> dict | None:
    """Compute the avg year-over-year correlation for a single metric."""
    if metric not in df.columns:
        return None
    sample_col = "pa"
    wide = df[df[sample_col] >= min_pa].pivot_table(
        index="player_id", columns="year", values=metric
    )
    corrs = []
    for y in [2022, 2023, 2024, 2025]:
        if y in wide.columns and y - 1 in wide.columns:
            sub = wide[[y - 1, y]].dropna()
            if len(sub) > 30:
                c = sub.corr().iloc[0, 1]
                corrs.append((c, len(sub)))
    if not corrs:
        return None
    weights = np.array([n for _, n in corrs])
    rs = np.array([r for r, _ in corrs])
    return {
        "metric": metric,
        "mean_yoy_r": float(np.average(rs, weights=weights)),
        "year_pairs": len(corrs),
    }


def run_batter_analysis() -> pd.DataFrame:
    batters = load_batters()
    metrics = [
        "k_percent", "bb_percent", "xwoba", "xba", "xslg",
        "barrel_batted_rate", "hard_hit_percent", "avg_best_speed",
        "babip", "oz_swing_percent", "whiff_percent",
        "iz_contact_percent", "pull_percent",
        "groundballs_percent", "flyballs_percent", "linedrives_percent",
        "sprint_speed", "avg_swing_speed", "blasts_contact",
        "squared_up_contact", "avg_swing_length",
    ]
    results = [yoy_correlation(batters, m) for m in metrics]
    results = [r for r in results if r is not None]
    return pd.DataFrame(results).sort_values("mean_yoy_r", ascending=False)


def run_pitcher_analysis() -> pd.DataFrame:
    pitchers = load_pitchers()
    metrics = [
        "k_percent", "bb_percent", "xwoba", "xba", "xslg",
        "barrel_batted_rate", "hard_hit_percent",
        "babip", "f_strike_percent", "whiff_percent",
        "groundballs_percent", "flyballs_percent",
        "ff_avg_speed", "ff_avg_break_x", "ff_avg_break_z_induced",
        "sl_avg_speed", "sl_avg_spin",
    ]
    results = [yoy_correlation(pitchers, m) for m in metrics]
    results = [r for r in results if r is not None]
    return pd.DataFrame(results).sort_values("mean_yoy_r", ascending=False)


def main():
    print("=" * 70)
    print("  BATTER METRIC STABILITY (year-over-year correlation)")
    print("=" * 70)
    bat = run_batter_analysis()
    print(bat.to_string(index=False))
    print()
    print("Stable tier (r > 0.7): weight heavily, regress lightly")
    print("Mid tier (0.4–0.7):    standard regression to mean")
    print("Noisy tier (r < 0.4):  regress hard; mostly luck signal")
    print()

    print("=" * 70)
    print("  PITCHER METRIC STABILITY")
    print("=" * 70)
    pit = run_pitcher_analysis()
    print(pit.to_string(index=False))


if __name__ == "__main__":
    main()
