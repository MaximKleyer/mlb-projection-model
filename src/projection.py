"""
Player projection engine — Marcel-style.

The Marcel system (Tom Tango, 2003) is the simplest defensible projection
method and the foundation for ZiPS, Steamer, and PECOTA. The recipe:

  1. Weighted average of the last 3 seasons (5/4/3 weights for current/prior/two-prior).
  2. Regress toward a league-average baseline based on sample size.
  3. Apply an age adjustment.

Marcel famously beats more complex projection systems on most metrics
because the latter are mostly fitting noise. This module follows the
recipe but exposes weights and regression amounts so you can tune later.

Usage:
    from src.data_loader import load_batters, get_player_history
    from src.projection import project_batter

    batters = load_batters()
    history = get_player_history(player_id=545361, df=batters, through_year=2026)
    proj = project_batter(history, target_year=2026, age=33)
    # proj is a dict of projected rate stats for that player-year
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --- League-average baselines (rough 2024-2025 environment) ------------------
# Used as the regression target. For best results, recompute these from
# your data each year (group by year and take PA-weighted mean).
LEAGUE_BATTER_BASELINES = {
    "k_percent": 22.5,
    "bb_percent": 8.5,
    "xwoba": 0.318,
    "barrel_batted_rate": 8.0,
    "hard_hit_percent": 40.0,
    "babip": 0.295,
    "oz_swing_percent": 28.5,
    "whiff_percent": 24.5,
    "iz_contact_percent": 81.0,
    "pull_percent": 39.0,
    "groundballs_percent": 44.0,
    "flyballs_percent": 25.0,
    "linedrives_percent": 24.0,
    "iso": 0.155,
    "obp": 0.318,
    "slg": 0.412,
    "avg": 0.247,
}

LEAGUE_PITCHER_BASELINES = {
    "k_percent": 22.5,
    "bb_percent": 8.5,
    "xwoba": 0.318,
    "babip": 0.295,
    "barrel_batted_rate": 8.0,
    "hard_hit_percent": 40.0,
    "groundballs_percent": 44.0,
    "flyballs_percent": 25.0,
    "linedrives_percent": 24.0,
    "f_strike_percent": 60.0,
}

# Reliever baselines are different from starter baselines. Relievers as a
# group throw harder, K more, walk slightly more, and yield somewhat better
# xwOBA when pitching out of the bullpen. These are 2023-2024 league averages
# computed from MLB-wide reliever stats. We use these as the regression
# target when projecting relievers — otherwise the projection regresses
# elite relievers toward starter-level stats and inflates their predicted runs.
LEAGUE_RELIEVER_BASELINES = {
    "k_percent": 24.5,
    "bb_percent": 9.0,
    "xwoba": 0.322,
    "babip": 0.300,
    "barrel_batted_rate": 8.2,
    "hard_hit_percent": 40.5,
    "groundballs_percent": 44.0,
    "flyballs_percent": 25.0,
    "linedrives_percent": 24.0,
    "f_strike_percent": 60.0,
}

# Marcel weights for last 3 years: most recent gets heaviest weight
DEFAULT_YEAR_WEIGHTS = {0: 5, 1: 4, 2: 3}  # offset from target year

# Regression amount in PA equivalents — higher = more regression to mean.
# Marcel uses 1200 for batters; we follow that.
BATTER_REGRESSION_PA = 1200
PITCHER_REGRESSION_BF = 600  # fewer because pitcher rate stats stabilize faster

# Relievers face fewer batters per season (200-300 BF vs 800+ for SPs) so
# their rate stats are noisier. Use a higher regression constant to pull
# extreme reliever projections (e.g. nominal 35% K rate) toward the
# reliever-population mean. Also accounts for selection bias: relievers
# with a hot half-season get hyped, then regress hard the next year.
RELIEVER_REGRESSION_BF = 350


def _weighted_mean(series: pd.Series, weights: pd.Series) -> float:
    """PA-or-BF weighted mean. Returns NaN if no valid data."""
    mask = series.notna() & weights.notna() & (weights > 0)
    if not mask.any():
        return np.nan
    return float(np.average(series[mask], weights=weights[mask]))


def _aging_adjustment_batter(metric: str, age: int) -> float:
    """
    Multiplicative age adjustment for batters.

    Peak around 27. Power and contact age slightly differently — power
    holds up longer, speed/discipline can decline earlier. This is a
    coarse generic curve; refine per-metric with empirical fits later.
    """
    peak = 27
    if age <= peak:
        # Pre-peak: slight uptick per year (~1% per year of growth)
        return 1.0 + 0.005 * (age - peak)
    else:
        # Post-peak: gentle decline, accelerating after 32
        years_past = age - peak
        if metric in ("xwoba", "obp", "avg", "iz_contact_percent"):
            decline = 0.004 * years_past + 0.001 * max(0, age - 32) ** 2
        elif metric in ("barrel_batted_rate", "iso", "slg", "hard_hit_percent"):
            decline = 0.003 * years_past + 0.0008 * max(0, age - 32) ** 2
        elif metric in ("k_percent", "whiff_percent"):
            # Older hitters strike out slightly more — apply *positive* bump
            return 1.0 + 0.005 * years_past
        elif metric == "bb_percent":
            # Walk rate often holds up or improves with age
            return 1.0 + 0.003 * years_past
        else:
            decline = 0.003 * years_past
        return 1.0 - decline


def _aging_adjustment_pitcher(metric: str, age: int) -> float:
    """Pitcher aging — peak ~28, velocity declines with age."""
    peak = 28
    if age <= peak:
        return 1.0 + 0.003 * (age - peak)
    else:
        years_past = age - peak
        if metric == "k_percent":
            return 1.0 - 0.005 * years_past
        elif metric == "bb_percent":
            return 1.0 + 0.004 * years_past
        elif metric in ("xwoba", "babip"):
            return 1.0 + 0.003 * years_past
        else:
            return 1.0 - 0.003 * years_past


def project_batter(
    history: pd.DataFrame,
    target_year: int,
    age: int,
    metrics: list[str] | None = None,
    year_weights: dict[int, float] = None,
) -> dict:
    """
    Marcel-style projection for a batter.

    history: DataFrame from get_player_history(), one row per past season.
    target_year: year being projected.
    age: player's age in target_year.
    metrics: which columns to project. Defaults to LEAGUE_BATTER_BASELINES keys.
    year_weights: dict of {years_back: weight}. Default {0: 5, 1: 4, 2: 3}.
    """
    if metrics is None:
        metrics = list(LEAGUE_BATTER_BASELINES.keys())
    if year_weights is None:
        year_weights = DEFAULT_YEAR_WEIGHTS

    # Filter to seasons within the weight window (target_year-3 to target_year-1)
    history = history[history["year"] < target_year].copy()
    history = history[history["year"] >= target_year - max(year_weights.keys()) - 1]

    if len(history) == 0:
        # No history → return league average projection.
        return {m: LEAGUE_BATTER_BASELINES[m] for m in metrics if m in LEAGUE_BATTER_BASELINES}

    # Apply year weights × PA as the actual weighting
    history["years_back"] = target_year - history["year"]
    history["year_weight"] = history["years_back"].map(year_weights).fillna(0)
    history["effective_weight"] = history["year_weight"] * history["pa"]

    proj = {}
    total_pa = history["pa"].sum()

    for metric in metrics:
        if metric not in history.columns or metric not in LEAGUE_BATTER_BASELINES:
            continue

        # Step 1: weighted-mean past performance
        observed = _weighted_mean(history[metric], history["effective_weight"])

        # Step 2: regress to league mean using PA-based weight
        league = LEAGUE_BATTER_BASELINES[metric]
        if np.isnan(observed):
            blended = league
        else:
            # weight = pa / (pa + regression_constant)
            obs_weight = total_pa / (total_pa + BATTER_REGRESSION_PA)
            blended = obs_weight * observed + (1 - obs_weight) * league

        # Step 3: age adjustment
        age_factor = _aging_adjustment_batter(metric, age)
        proj[metric] = blended * age_factor

    proj["projected_pa"] = _projected_pa(history)
    proj["age"] = age
    return proj


def project_pitcher(
    history: pd.DataFrame,
    target_year: int,
    age: int,
    metrics: list[str] | None = None,
    year_weights: dict[int, float] = None,
) -> dict:
    """
    Marcel projection for a pitcher. Mirrors project_batter.

    Branches on starter vs reliever role using the most recent year's
    is_starter flag in the history. Relievers get:
      - Different league baseline (slightly higher K%, BB%, lower xwOBA)
      - Heavier regression toward population mean (350 BF vs 600)
    Otherwise the math is identical.
    """
    if year_weights is None:
        year_weights = DEFAULT_YEAR_WEIGHTS

    history = history[history["year"] < target_year].copy()
    history = history[history["year"] >= target_year - max(year_weights.keys()) - 1]

    # Determine the role using the most recent season's flag (since pitchers
    # can move between roles year-to-year, e.g. a failed starter who became a
    # reliever). If no history at all, default to starter.
    is_reliever = False
    if len(history) > 0 and "is_starter" in history.columns:
        recent = history.sort_values("year", ascending=False).iloc[0]
        is_reliever = (recent.get("is_starter", 1) == 0)

    # Pick baselines + regression amount based on role
    if is_reliever:
        baselines = LEAGUE_RELIEVER_BASELINES
        regression_bf = RELIEVER_REGRESSION_BF
    else:
        baselines = LEAGUE_PITCHER_BASELINES
        regression_bf = PITCHER_REGRESSION_BF

    if metrics is None:
        metrics = list(baselines.keys())

    if len(history) == 0:
        return {m: baselines[m] for m in metrics if m in baselines}

    bf_col = "pa"  # for pitchers, "pa" is batters faced
    history["years_back"] = target_year - history["year"]
    history["year_weight"] = history["years_back"].map(year_weights).fillna(0)
    history["effective_weight"] = history["year_weight"] * history[bf_col]

    proj = {}
    total_bf = history[bf_col].sum()

    for metric in metrics:
        if metric not in history.columns or metric not in baselines:
            continue
        observed = _weighted_mean(history[metric], history["effective_weight"])
        league = baselines[metric]
        if np.isnan(observed):
            blended = league
        else:
            obs_weight = total_bf / (total_bf + regression_bf)
            blended = obs_weight * observed + (1 - obs_weight) * league
        age_factor = _aging_adjustment_pitcher(metric, age)
        proj[metric] = blended * age_factor

    proj["projected_bf"] = _projected_pa(history)
    proj["age"] = age
    proj["is_starter"] = int(not is_reliever)
    proj["is_reliever"] = int(is_reliever)
    return proj


def _projected_pa(history: pd.DataFrame) -> float:
    """
    Cheap PA/BF estimate: average of last 2 seasons, weighted toward recent.
    For a real model, drive PA from depth charts / lineups instead.
    """
    if len(history) == 0:
        return 0.0
    recent = history.sort_values("year", ascending=False).head(2)
    if len(recent) == 1:
        return float(recent["pa"].iloc[0])
    return float(recent["pa"].iloc[0] * 0.6 + recent["pa"].iloc[1] * 0.4)


# =====================================================================
# Splits-aware projection variants.
#
# These take both an "overall" projection (already computed via
# project_batter / project_pitcher) and a per-handedness split
# projection. They Bayesian-blend the two based on split sample size
# so small-sample splits don't dominate.
#
# Why blend instead of just using splits when available?
# Because split samples are 30-50% of overall samples, and the
# corresponding metrics are noisier. A player with 80 PA vs LHP has a
# split xwOBA that's mostly noise around their overall xwOBA. Blending
# regresses small-sample splits toward the overall while letting
# large-sample splits (e.g., 500+ vs RHP for a regular RHB) carry weight.
# =====================================================================

# Blending constants — split-PA threshold for 50% weight.
# At 200 split PA, weight is 50/50. At 800 PA, weight is 80% on split.
# At 50 PA, weight is 20% on split.
SPLIT_BLEND_PA = 200


def _blend_split(overall_value: float, split_value: float, split_pa: float) -> float:
    """
    Bayesian blend between overall and split projections.
    More split PA → more weight on the split value.
    """
    if np.isnan(split_value) or split_pa <= 0:
        return overall_value
    if np.isnan(overall_value):
        return split_value
    weight = split_pa / (split_pa + SPLIT_BLEND_PA)
    return weight * split_value + (1 - weight) * overall_value


# Map model metric names to the split-file column names.
# Splits files use slightly different names; align them here.
_BATTER_SPLIT_METRIC_MAP = {
    "k_percent": "k_percent",
    "bb_percent": "bb_percent",
    "xwoba": "xwoba",
    "barrel_batted_rate": "barrel_batted_rate",
    "hard_hit_percent": "hard_hit_percent",
    "babip": "babip",
    "whiff_percent": "whiff_percent",
}

_PITCHER_SPLIT_METRIC_MAP = {
    "k_percent": "k_percent",
    "bb_percent": "bb_percent",
    "xwoba": "xwoba",
    "barrel_batted_rate": "barrel_batted_rate",
    "whiff_percent": "whiff_percent",
}


def project_batter_with_splits(
    history: pd.DataFrame,
    split_history: pd.DataFrame | None,
    target_year: int,
    age: int,
    year_weights: dict[int, float] = None,
) -> dict:
    """
    Splits-aware batter projection.

    history: overall multi-year history (from get_player_history()).
    split_history: this batter's vs-LHP or vs-RHP rows from a splits file.
                   Filtered ahead of time to one handedness.
                   If None, falls back to overall projection.
    """
    overall = project_batter(history, target_year, age, year_weights=year_weights)

    if split_history is None or len(split_history) == 0:
        overall["split_used"] = False
        return overall

    # Marcel-style weighted average on the split history
    if year_weights is None:
        year_weights = DEFAULT_YEAR_WEIGHTS
    sh = split_history[split_history["year"] < target_year].copy()
    sh = sh[sh["year"] >= target_year - max(year_weights.keys()) - 1]
    if len(sh) == 0:
        overall["split_used"] = False
        return overall

    sh["years_back"] = target_year - sh["year"]
    sh["year_weight"] = sh["years_back"].map(year_weights).fillna(0)
    sh["effective_weight"] = sh["year_weight"] * sh["pa"]
    total_split_pa = float(sh["pa"].sum())

    blended = dict(overall)
    for model_metric, split_col in _BATTER_SPLIT_METRIC_MAP.items():
        if split_col not in sh.columns or model_metric not in overall:
            continue
        split_value = _weighted_mean(sh[split_col], sh["effective_weight"])
        # No regression to league mean here — overall is already regressed,
        # and the blend handles small-sample correction.
        # Apply same age factor so we don't double-correct.
        age_factor = _aging_adjustment_batter(model_metric, age)
        split_value_aged = split_value * age_factor
        blended[model_metric] = _blend_split(
            overall[model_metric], split_value_aged, total_split_pa
        )

    blended["split_used"] = True
    blended["split_pa"] = total_split_pa
    return blended


def project_pitcher_with_splits(
    history: pd.DataFrame,
    split_history: pd.DataFrame | None,
    target_year: int,
    age: int,
    year_weights: dict[int, float] = None,
) -> dict:
    """Splits-aware pitcher projection. Mirrors project_batter_with_splits."""
    overall = project_pitcher(history, target_year, age, year_weights=year_weights)

    if split_history is None or len(split_history) == 0:
        overall["split_used"] = False
        return overall

    if year_weights is None:
        year_weights = DEFAULT_YEAR_WEIGHTS
    sh = split_history[split_history["year"] < target_year].copy()
    sh = sh[sh["year"] >= target_year - max(year_weights.keys()) - 1]
    if len(sh) == 0:
        overall["split_used"] = False
        return overall

    sh["years_back"] = target_year - sh["year"]
    sh["year_weight"] = sh["years_back"].map(year_weights).fillna(0)
    sh["effective_weight"] = sh["year_weight"] * sh["pa"]
    total_split_pa = float(sh["pa"].sum())

    blended = dict(overall)
    for model_metric, split_col in _PITCHER_SPLIT_METRIC_MAP.items():
        if split_col not in sh.columns or model_metric not in overall:
            continue
        split_value = _weighted_mean(sh[split_col], sh["effective_weight"])
        age_factor = _aging_adjustment_pitcher(model_metric, age)
        split_value_aged = split_value * age_factor
        blended[model_metric] = _blend_split(
            overall[model_metric], split_value_aged, total_split_pa
        )

    blended["split_used"] = True
    blended["split_pa"] = total_split_pa
    return blended
