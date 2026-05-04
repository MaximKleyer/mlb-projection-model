"""
Top-level game projection wrapper.

Ties together: data loading → player projections → matchup engine → game simulator.

Two main entry points:

    project_game()    — single-pitcher-per-team (legacy, simple).
    project_game_v2() — bullpen-aware (list of pitchers per team) + TTO penalty
                        + catcher framing adjustment. This is the production
                        path; project_game() is kept for backward compatibility.

Usage:
    from src.game_projector import project_game_v2

    result = project_game_v2(
        home_lineup_ids=[592450, 519317, ...],
        away_lineup_ids=[665742, 660271, ...],
        # Each team: list of (pitcher_id, innings_long) — innings should
        # roughly sum to 9. The last pitcher absorbs extra innings.
        home_pitchers=[(669373, 6), (621381, 1), (642121, 1), (657094, 1)],
        away_pitchers=[(694973, 6.5), (660596, 1.5), (621237, 1)],
        home_catcher_id=672275,    # Patrick Bailey
        away_catcher_id=669257,    # Will Smith
        venue="Yankee Stadium",
        target_year=2026,
        n_sims=10000,
    )
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data_loader import (
    load_batters,
    load_pitchers,
    load_pitch_arsenals,
    load_park_factors,
    load_catcher_data,
    load_splits,
    load_player_bio,
    get_batter_hand,
    effective_batter_hand,
    get_player_history,
)
from .projection import (
    project_batter,
    project_pitcher,
    project_batter_with_splits,
    project_pitcher_with_splits,
)
from .matchup import project_pa_outcome, project_pa_outcome_arsenal
from .simulator import run_game_simulation


# === Calibration loader =====================================================
# project_game_v2() applies Platt-scaling calibration to its win probability
# output if data/calibration.json exists. The file is produced by
# scripts/fit_calibration.py from past backtest results. If absent, the
# raw simulator output is returned unchanged.

_CALIBRATION_CACHE = None  # populated lazily; set to {"a": ..., "b": ...} or False


def _load_calibration(data_dir: Path | None = None) -> dict | None:
    """Load Platt-scaling parameters. Returns None if not configured."""
    global _CALIBRATION_CACHE
    if _CALIBRATION_CACHE is False:
        return None
    if _CALIBRATION_CACHE is not None:
        return _CALIBRATION_CACHE

    if data_dir is None:
        data_dir = Path(__file__).parent.parent / "data"
    cal_path = data_dir / "calibration.json"
    if not cal_path.exists():
        _CALIBRATION_CACHE = False
        return None
    try:
        with open(cal_path) as f:
            obj = json.load(f)
        if "platt_a" in obj and "platt_b" in obj:
            _CALIBRATION_CACHE = {"a": float(obj["platt_a"]), "b": float(obj["platt_b"])}
            return _CALIBRATION_CACHE
    except (json.JSONDecodeError, KeyError, ValueError):
        pass
    _CALIBRATION_CACHE = False
    return None


def _apply_calibration(home_win_prob: float, calibration: dict | None) -> float:
    """
    Transform a raw win probability through Platt scaling:
        p_cal = sigmoid(a * logit(p_raw) + b)
    No-op if calibration is None.
    """
    if calibration is None:
        return home_win_prob
    p = max(min(float(home_win_prob), 1 - 1e-6), 1e-6)
    logit = np.log(p / (1 - p))
    z = calibration["a"] * logit + calibration["b"]
    return float(1.0 / (1.0 + np.exp(-z)))


def reset_calibration_cache():
    """Force re-load of calibration on next call. Useful after fitting a new one."""
    global _CALIBRATION_CACHE
    _CALIBRATION_CACHE = None



def get_age_for_year(history: pd.DataFrame, target_year: int) -> int:
    """Estimate player's age in target_year from their history."""
    if len(history) == 0:
        return 28  # league-average fallback
    recent = history.sort_values("year", ascending=False).iloc[0]
    return int(recent["player_age"]) + (target_year - int(recent["year"]))


def project_lineup(
    player_ids: list[int],
    target_year: int,
    batters_df: pd.DataFrame,
    live_mode: bool = False,
) -> list[dict]:
    """
    Project each batter in a 9-man lineup (overall, no splits).

    live_mode=True includes target_year data in the projection (for
    predicting today's games using partial-season data). Default False
    excludes it (used in backtests to prevent data leakage).
    """
    projections = []
    for pid in player_ids:
        history = get_player_history(
            pid, batters_df, through_year=target_year,
            include_through_year=live_mode,
        )
        age = get_age_for_year(history, target_year)
        proj = project_batter(history, target_year, age)
        proj["player_id"] = pid
        # Pull a few extra columns for the spray model
        if len(history) > 0:
            recent = history.sort_values("year", ascending=False).iloc[0]
            for col in ["sprint_speed", "pull_percent", "groundballs_percent"]:
                if col in recent.index:
                    proj[col] = recent[col]
        projections.append(proj)
    return projections


def project_lineup_vs_pitcher(
    player_ids: list[int],
    target_year: int,
    batters_df: pd.DataFrame,
    pitcher_throws: str,
    splits_lhp: pd.DataFrame | None,
    splits_rhp: pd.DataFrame | None,
    bio_df: pd.DataFrame | None,
    live_mode: bool = False,
) -> list[dict]:
    """
    Splits-aware lineup projection.

    For each batter, picks the right vs-LHP or vs-RHP split based on the
    opposing pitcher's hand (with switch-hitter handling). Falls back
    gracefully to overall projection when bats handedness or splits are
    missing.

    live_mode=True includes target_year data (live prediction); default
    False excludes it (backtest).
    """
    splits_df = splits_lhp if pitcher_throws == "L" else splits_rhp
    projections = []
    for pid in player_ids:
        history = get_player_history(
            pid, batters_df, through_year=target_year,
            include_through_year=live_mode,
        )
        age = get_age_for_year(history, target_year)

        # If splits aren't available at all, just do the overall projection
        if splits_df is None:
            proj = project_batter(history, target_year, age)
            proj["split_used"] = False
        else:
            # Pull this batter's relevant split history
            split_hist = splits_df[splits_df["player_id"] == pid]
            proj = project_batter_with_splits(
                history, split_hist, target_year, age,
            )

        proj["player_id"] = pid
        proj["bats"] = get_batter_hand(pid, bio_df)
        proj["effective_hand"] = effective_batter_hand(proj["bats"], pitcher_throws)

        if len(history) > 0:
            recent = history.sort_values("year", ascending=False).iloc[0]
            for col in ["sprint_speed", "pull_percent", "groundballs_percent"]:
                if col in recent.index:
                    proj[col] = recent[col]
        projections.append(proj)
    return projections


def project_pitcher_full(
    pitcher_id: int,
    target_year: int,
    pitchers_df: pd.DataFrame,
    arsenals_df: pd.DataFrame,
    live_mode: bool = False,
) -> tuple[dict, pd.DataFrame]:
    """Project a pitcher and return (projection_dict, arsenal_DataFrame)."""
    history = get_player_history(
        pitcher_id, pitchers_df, through_year=target_year,
        include_through_year=live_mode,
    )
    age = get_age_for_year(history, target_year)
    proj = project_pitcher(history, target_year, age)
    proj["player_id"] = pitcher_id
    # Carry through the throws hand for the matchup engine
    if len(history) > 0 and "pitch_hand" in history.columns:
        proj["throws"] = history.sort_values("year", ascending=False)["pitch_hand"].iloc[0]

    # Get the most recent year's arsenal data for this pitcher.
    # In live mode, include the target year's arsenal data.
    arsenal_filter = (
        (arsenals_df["player_id"] == pitcher_id)
        & (arsenals_df["year"] <= target_year if live_mode
           else arsenals_df["year"] < target_year)
    )
    arsenal = arsenals_df[arsenal_filter]
    if len(arsenal) > 0:
        latest_year = arsenal["year"].max()
        arsenal = arsenal[arsenal["year"] == latest_year].copy()
    return proj, arsenal


def project_pitcher_full_with_splits(
    pitcher_id: int,
    target_year: int,
    pitchers_df: pd.DataFrame,
    arsenals_df: pd.DataFrame,
    lineup_handedness_dist: dict,
    splits_lhb: pd.DataFrame | None,
    splits_rhb: pd.DataFrame | None,
    live_mode: bool = False,
) -> tuple[dict, pd.DataFrame]:
    """
    Splits-aware pitcher projection.

    lineup_handedness_dist: {'L': share, 'R': share} — the fraction of the
    opposing lineup that effectively bats L vs R. Used to weight vs-LHB
    and vs-RHB splits into a single composite projection that matches
    the lineup we're facing.

    For lineups that are mostly RHB, the projection leans on vs-RHB splits.
    Switch hitters count as opposite of the pitcher's hand.

    live_mode=True includes target_year data (live prediction); default
    False excludes it (backtest).
    """
    history = get_player_history(
        pitcher_id, pitchers_df, through_year=target_year,
        include_through_year=live_mode,
    )
    age = get_age_for_year(history, target_year)
    overall_proj = project_pitcher(history, target_year, age)

    pitcher_throws = "R"  # default
    if len(history) > 0 and "pitch_hand" in history.columns:
        pitcher_throws = history.sort_values("year", ascending=False)["pitch_hand"].iloc[0] or "R"

    # Arsenal filter — include or exclude target_year based on live_mode
    arsenal_year_filter = (
        arsenals_df["year"] <= target_year if live_mode
        else arsenals_df["year"] < target_year
    )

    # If splits aren't available, just return the overall
    if splits_lhb is None and splits_rhb is None:
        overall_proj["player_id"] = pitcher_id
        overall_proj["throws"] = pitcher_throws
        overall_proj["split_used"] = False
        arsenal = arsenals_df[
            (arsenals_df["player_id"] == pitcher_id) & arsenal_year_filter
        ]
        if len(arsenal) > 0:
            latest_year = arsenal["year"].max()
            arsenal = arsenal[arsenal["year"] == latest_year].copy()
        return overall_proj, arsenal

    # Project against each handedness separately
    lhb_hist = splits_lhb[splits_lhb["player_id"] == pitcher_id] if splits_lhb is not None else None
    rhb_hist = splits_rhb[splits_rhb["player_id"] == pitcher_id] if splits_rhb is not None else None

    proj_vs_lhb = project_pitcher_with_splits(history, lhb_hist, target_year, age)
    proj_vs_rhb = project_pitcher_with_splits(history, rhb_hist, target_year, age)

    # Composite projection weighted by lineup handedness mix
    lhb_share = lineup_handedness_dist.get("L", 0.5)
    rhb_share = lineup_handedness_dist.get("R", 0.5)
    total = lhb_share + rhb_share
    if total > 0:
        lhb_share /= total
        rhb_share /= total

    composite = dict(overall_proj)
    for key in proj_vs_lhb:
        if isinstance(proj_vs_lhb.get(key), (int, float)) and isinstance(proj_vs_rhb.get(key), (int, float)):
            v_lhb = proj_vs_lhb[key]
            v_rhb = proj_vs_rhb[key]
            if not np.isnan(v_lhb) and not np.isnan(v_rhb):
                composite[key] = lhb_share * v_lhb + rhb_share * v_rhb

    composite["player_id"] = pitcher_id
    composite["throws"] = pitcher_throws
    composite["split_used"] = proj_vs_lhb.get("split_used", False) or proj_vs_rhb.get("split_used", False)

    # Arsenal — uses the same arsenal_year_filter computed above
    arsenal = arsenals_df[
        (arsenals_df["player_id"] == pitcher_id) & arsenal_year_filter
    ]
    if len(arsenal) > 0:
        latest_year = arsenal["year"].max()
        arsenal = arsenal[arsenal["year"] == latest_year].copy()

    return composite, arsenal


def estimate_lineup_handedness(
    lineup_proj: list[dict],
    pitcher_throws: str,
) -> dict:
    """
    Estimate the L/R distribution of a lineup against a pitcher.

    Switch hitters are placed on whichever side gives them the platoon
    advantage. Batters with unknown hand are assumed to be L 30% / R 70%
    (rough MLB-wide distribution).
    """
    counts = {"L": 0.0, "R": 0.0}
    for proj in lineup_proj:
        eh = proj.get("effective_hand")
        if eh in counts:
            counts[eh] += 1
        else:
            # Unknown handedness - assume MLB-wide distribution
            counts["L"] += 0.30
            counts["R"] += 0.70
    total = counts["L"] + counts["R"]
    if total == 0:
        return {"L": 0.5, "R": 0.5}
    return {"L": counts["L"] / total, "R": counts["R"] / total}


def lookup_park_factor(venue: str, park_factors_df: pd.DataFrame) -> dict:
    """Look up park factor for a venue. Returns multipliers (100 = neutral)."""
    row = park_factors_df[park_factors_df["venue"].str.contains(venue, case=False, na=False)]
    if len(row) == 0:
        return {"hr": 100.0, "h": 100.0, "r": 100.0, "park_factor": 100.0}
    row = row.iloc[0]
    return {
        "hr": float(row["hr"]),
        "h": float(row["h"]),
        "r": float(row["r"]),
        "park_factor": float(row["park_factor"]),
    }


def build_lineup_pa_distributions(
    lineup_proj: list[dict],
    pitcher_proj: dict,
    pitcher_arsenal: pd.DataFrame | None,
    park: dict,
    use_arsenal: bool = True,
) -> list[dict]:
    """For each batter in the lineup, compute the PA outcome distribution
    they face against this pitcher in this park."""
    dists = []
    for batter_proj in lineup_proj:
        if use_arsenal and pitcher_arsenal is not None and len(pitcher_arsenal) > 0:
            dist = project_pa_outcome_arsenal(
                batter_proj, pitcher_arsenal, pitcher_proj, park
            )
        else:
            dist = project_pa_outcome(batter_proj, pitcher_proj, park)
        dists.append(dist)
    return dists


def project_game(
    home_lineup_ids: list[int],
    away_lineup_ids: list[int],
    home_pitcher_id: int,
    away_pitcher_id: int,
    venue: str,
    target_year: int = 2026,
    n_sims: int = 10000,
    use_arsenal: bool = True,
    data_dir=None,
) -> dict:
    """
    End-to-end game projection.

    Returns a dict with:
      home_win_prob, away_win_prob, expected_home_runs, expected_away_runs,
      expected_total, total_p10..p90, plus drilldowns: lineup_projections,
      pitcher_projections.
    """
    # Load data once
    batters_df = load_batters(data_dir) if data_dir else load_batters()
    pitchers_df = load_pitchers(data_dir) if data_dir else load_pitchers()
    arsenals_df = load_pitch_arsenals(data_dir) if data_dir else load_pitch_arsenals()
    parks_df = load_park_factors(data_dir) if data_dir else load_park_factors()

    # Project lineups
    home_lineup_proj = project_lineup(home_lineup_ids, target_year, batters_df)
    away_lineup_proj = project_lineup(away_lineup_ids, target_year, batters_df)

    # Project pitchers
    home_p_proj, home_p_arsenal = project_pitcher_full(
        home_pitcher_id, target_year, pitchers_df, arsenals_df
    )
    away_p_proj, away_p_arsenal = project_pitcher_full(
        away_pitcher_id, target_year, pitchers_df, arsenals_df
    )

    # Park factor
    park = lookup_park_factor(venue, parks_df)

    # Build PA outcome distributions
    # Home batters face Away pitcher; Away batters face Home pitcher
    home_lineup_dists = build_lineup_pa_distributions(
        home_lineup_proj, away_p_proj, away_p_arsenal, park, use_arsenal
    )
    away_lineup_dists = build_lineup_pa_distributions(
        away_lineup_proj, home_p_proj, home_p_arsenal, park, use_arsenal
    )

    # Run Monte Carlo
    sim = run_game_simulation(home_lineup_dists, away_lineup_dists, n_sims=n_sims)

    # Add drilldowns
    sim["home_lineup_projections"] = home_lineup_proj
    sim["away_lineup_projections"] = away_lineup_proj
    sim["home_pitcher_projection"] = home_p_proj
    sim["away_pitcher_projection"] = away_p_proj
    sim["park"] = park
    sim["target_year"] = target_year

    return sim


def project_series(
    home_lineup_ids: list[int],
    away_lineup_ids: list[int],
    home_pitchers: list[int],  # one per game in the series
    away_pitchers: list[int],
    venue: str,
    target_year: int = 2026,
    n_sims: int = 5000,
) -> list[dict]:
    """
    Project a multi-game series.

    home_pitchers and away_pitchers should be lists of player_ids,
    one per game in the series (typically 3-4 games).
    """
    assert len(home_pitchers) == len(away_pitchers), "Equal pitchers per game required"
    games = []
    for i, (hp, ap) in enumerate(zip(home_pitchers, away_pitchers)):
        result = project_game(
            home_lineup_ids,
            away_lineup_ids,
            hp,
            ap,
            venue,
            target_year=target_year,
            n_sims=n_sims,
        )
        result["game_number"] = i + 1
        games.append(result)
    return games


def find_mismatches(
    pitcher_id: int,
    lineup_ids: list[int],
    target_year: int = 2026,
    venue: str = "neutral",
    data_dir=None,
) -> pd.DataFrame:
    """
    Identify pitcher-vs-batter mismatches in a lineup.

    Returns a DataFrame ranking each batter by how favorable the
    matchup is for the offense (xwOBA - league avg). Useful for the
    "mismatch" question: which batters are most likely to do damage?
    """
    batters_df = load_batters(data_dir) if data_dir else load_batters()
    pitchers_df = load_pitchers(data_dir) if data_dir else load_pitchers()
    arsenals_df = load_pitch_arsenals(data_dir) if data_dir else load_pitch_arsenals()
    parks_df = load_park_factors(data_dir) if data_dir else load_park_factors()

    lineup_proj = project_lineup(lineup_ids, target_year, batters_df)
    pitcher_proj, pitcher_arsenal = project_pitcher_full(
        pitcher_id, target_year, pitchers_df, arsenals_df
    )
    park = (
        lookup_park_factor(venue, parks_df)
        if venue != "neutral"
        else {"hr": 100, "h": 100, "r": 100, "park_factor": 100}
    )

    rows = []
    for batter_proj in lineup_proj:
        dist = project_pa_outcome_arsenal(batter_proj, pitcher_arsenal, pitcher_proj, park)
        # Compute matchup xwOBA: weight outcomes by linear weights
        # 1B=0.88, 2B=1.27, 3B=1.62, HR=2.10, BB=0.69, HBP=0.72, K/OUT=0
        match_xwoba = (
            dist.get("BB", 0) * 0.69
            + dist.get("HBP", 0) * 0.72
            + dist.get("1B", 0) * 0.88
            + dist.get("2B", 0) * 1.27
            + dist.get("3B", 0) * 1.62
            + dist.get("HR", 0) * 2.10
        )
        rows.append(
            {
                "batter_id": batter_proj.get("player_id"),
                "batter_age": batter_proj.get("age"),
                "K%": dist["K"] * 100,
                "BB%": dist["BB"] * 100,
                "HR%": dist["HR"] * 100,
                "matchup_xwoba": match_xwoba,
            }
        )
    out = pd.DataFrame(rows).sort_values("matchup_xwoba", ascending=False)
    return out


# =====================================================================
# v2: bullpen-aware + TTO + catcher framing
# =====================================================================


def get_catcher_framing_per_pitch(
    catcher_id: int,
    target_year: int,
    catcher_df: pd.DataFrame,
) -> float | None:
    """
    Look up a catcher's framing runs per pitch.

    Returns None if catcher has no framing data — the matchup engine
    handles None as "no adjustment" (neutral framer assumption).
    """
    if catcher_id is None:
        return None

    # Pull all rows for this catcher with non-null framing
    rows = catcher_df[
        (catcher_df["player_id"] == catcher_id)
        & catcher_df["framing_runs"].notna()
        & catcher_df["pitches"].notna()
        & (catcher_df["pitches"] > 0)
    ].copy()
    if len(rows) == 0:
        return None

    # Prefer prior years (no leakage); if none, fall back to in-progress
    # current-year data.
    prior = rows[rows["year"] < target_year]
    use = prior if len(prior) > 0 else rows[rows["year"] == target_year]
    if len(use) == 0:
        return None

    # Take the most recent 2 years, average framing rate
    use = use.sort_values("year", ascending=False).head(2)
    return float((use["framing_runs"] / use["pitches"]).mean())


def _build_pitcher_dist_fn(
    lineup_proj: list[dict],
    pitcher_proj: dict,
    pitcher_arsenal: pd.DataFrame | None,
    park: dict,
    catcher_framing_per_pitch: float | None,
    use_arsenal: bool = True,
):
    """
    Pre-compute a lookup table for (batter_idx, tto) -> outcome dist,
    then return a fast closure over it.

    This avoids recomputing the matchup for every PA. Caches 9 batters
    × 4 TTO levels = 36 distributions per pitcher.
    """
    # Cache key: (batter_idx, tto). Value: PA outcome dist.
    cache = {}

    for batter_idx, batter_proj in enumerate(lineup_proj):
        for tto in range(1, 5):  # support up to 4 TTO
            if use_arsenal and pitcher_arsenal is not None and len(pitcher_arsenal) > 0:
                dist = project_pa_outcome_arsenal(
                    batter_proj, pitcher_arsenal, pitcher_proj, park,
                    catcher_framing_per_pitch=catcher_framing_per_pitch,
                    tto=tto,
                )
            else:
                dist = project_pa_outcome(
                    batter_proj, pitcher_proj, park,
                    catcher_framing_per_pitch=catcher_framing_per_pitch,
                    tto=tto,
                )
            cache[(batter_idx, tto)] = dist

    def dist_fn(batter_idx: int, tto: int) -> dict:
        # Cap at 4 (use the 4+ distribution for any TTO 4 or higher)
        return cache[(batter_idx, min(tto, 4))]

    return dist_fn


def build_pitcher_segments(
    pitcher_specs: list[tuple],
    lineup_proj: list[dict],
    target_year: int,
    pitchers_df: pd.DataFrame,
    arsenals_df: pd.DataFrame,
    park: dict,
    catcher_framing_per_pitch: float | None,
    use_arsenal: bool = True,
    splits_lhb: pd.DataFrame | None = None,
    splits_rhb: pd.DataFrame | None = None,
    live_mode: bool = False,
) -> list[tuple]:
    """
    Convert a list of (pitcher_id, innings) into the (dist_fn, innings) format
    the simulator expects.

    If splits_lhb / splits_rhb are provided, projects each pitcher with
    handedness-aware splits weighted by the lineup's L/R mix.

    live_mode=True passes through to projection helpers so target_year
    data is included (for live predictions of today's games).
    """
    # Compute lineup handedness mix once (we'll need it for each pitcher)
    # Note: this requires lineup_proj to have 'effective_hand' set, which
    # only happens via project_lineup_vs_pitcher. If overall projection
    # was used, effective_hand is None for everyone and the helper falls
    # back to MLB-wide priors.
    use_splits = (splits_lhb is not None or splits_rhb is not None)

    segments = []
    for pitcher_id, innings in pitcher_specs:
        if use_splits:
            # First pass: get pitcher's hand to compute lineup handedness mix
            history = get_player_history(
                pitcher_id, pitchers_df, through_year=target_year,
                include_through_year=live_mode,
            )
            pitcher_throws = "R"
            if len(history) > 0 and "pitch_hand" in history.columns:
                pitcher_throws = history.sort_values("year", ascending=False)["pitch_hand"].iloc[0] or "R"
            lineup_hand_dist = estimate_lineup_handedness(lineup_proj, pitcher_throws)
            p_proj, p_arsenal = project_pitcher_full_with_splits(
                pitcher_id, target_year, pitchers_df, arsenals_df,
                lineup_hand_dist, splits_lhb, splits_rhb,
                live_mode=live_mode,
            )
        else:
            p_proj, p_arsenal = project_pitcher_full(
                pitcher_id, target_year, pitchers_df, arsenals_df,
                live_mode=live_mode,
            )
        dist_fn = _build_pitcher_dist_fn(
            lineup_proj, p_proj, p_arsenal, park,
            catcher_framing_per_pitch, use_arsenal,
        )
        segments.append((dist_fn, innings))
    return segments


def project_game_v2(
    home_lineup_ids: list[int],
    away_lineup_ids: list[int],
    home_pitchers: list[tuple],
    away_pitchers: list[tuple],
    venue: str,
    home_catcher_id: int | None = None,
    away_catcher_id: int | None = None,
    target_year: int = 2026,
    n_sims: int = 10000,
    use_arsenal: bool = True,
    use_splits: bool = True,
    live_mode: bool = False,
    data_dir=None,
) -> dict:
    """
    Bullpen-aware end-to-end game projection.

    home_pitchers / away_pitchers: list of (pitcher_id, innings) tuples.
        Innings should roughly sum to 9. The last pitcher in each list
        absorbs any extra innings.

    home_catcher_id / away_catcher_id: optional. The home catcher catches
        away pitchers (and vice versa). If None, framing is treated as
        league-average (no adjustment).

    use_splits: if True (default), uses L/R handedness splits from
        data/batters_vs_lhp.csv etc. when those files exist. Falls back
        gracefully to overall stats if splits aren't pulled yet.

    Returns dict with sim summary, plus 'split_data_used' flag.
    """
    batters_df = load_batters(data_dir) if data_dir else load_batters()
    pitchers_df = load_pitchers(data_dir) if data_dir else load_pitchers()
    arsenals_df = load_pitch_arsenals(data_dir) if data_dir else load_pitch_arsenals()
    parks_df = load_park_factors(data_dir) if data_dir else load_park_factors()
    catcher_df = load_catcher_data(data_dir) if data_dir else load_catcher_data()

    # Splits and bio data — all optional, all auto-detected
    splits_lhp = splits_rhp = splits_lhb = splits_rhb = None
    bio_df = None
    if use_splits:
        splits_lhp = load_splits(data_dir, "batters_vs_lhp") if data_dir else load_splits(split_type="batters_vs_lhp")
        splits_rhp = load_splits(data_dir, "batters_vs_rhp") if data_dir else load_splits(split_type="batters_vs_rhp")
        splits_lhb = load_splits(data_dir, "pitchers_vs_lhb") if data_dir else load_splits(split_type="pitchers_vs_lhb")
        splits_rhb = load_splits(data_dir, "pitchers_vs_rhb") if data_dir else load_splits(split_type="pitchers_vs_rhb")
        bio_df = load_player_bio(data_dir) if data_dir else load_player_bio()

    park = lookup_park_factor(venue, parks_df)

    # Determine each starter's hand so we can pre-project the lineup
    # against the right split. We use the first listed pitcher (the SP)
    # for this — relievers just inherit the same lineup projections,
    # which is a small approximation.
    home_sp_id = home_pitchers[0][0]
    away_sp_id = away_pitchers[0][0]

    # Look up pitcher hands (default 'R' if unknown)
    def _hand(pid):
        h = pitchers_df[pitchers_df["player_id"] == pid]
        if len(h) > 0 and "pitch_hand" in h.columns:
            v = h.sort_values("year", ascending=False)["pitch_hand"].iloc[0]
            if v in ("L", "R"):
                return v
        return "R"

    home_sp_throws = _hand(home_sp_id)
    away_sp_throws = _hand(away_sp_id)

    # Project lineups. Use splits-aware version if splits exist for the relevant hand.
    if use_splits and (splits_lhp is not None or splits_rhp is not None):
        # Home batters face the away SP
        home_lineup_proj = project_lineup_vs_pitcher(
            home_lineup_ids, target_year, batters_df,
            away_sp_throws, splits_lhp, splits_rhp, bio_df,
            live_mode=live_mode,
        )
        # Away batters face the home SP
        away_lineup_proj = project_lineup_vs_pitcher(
            away_lineup_ids, target_year, batters_df,
            home_sp_throws, splits_lhp, splits_rhp, bio_df,
            live_mode=live_mode,
        )
        split_data_used = True
    else:
        home_lineup_proj = project_lineup(
            home_lineup_ids, target_year, batters_df, live_mode=live_mode,
        )
        away_lineup_proj = project_lineup(
            away_lineup_ids, target_year, batters_df, live_mode=live_mode,
        )
        split_data_used = False

    # Catcher framing
    home_framing = get_catcher_framing_per_pitch(home_catcher_id, target_year, catcher_df)
    away_framing = get_catcher_framing_per_pitch(away_catcher_id, target_year, catcher_df)

    # Build segments
    home_pitcher_segments = build_pitcher_segments(
        home_pitchers, away_lineup_proj, target_year, pitchers_df, arsenals_df,
        park, home_framing, use_arsenal,
        splits_lhb=splits_lhb if use_splits else None,
        splits_rhb=splits_rhb if use_splits else None,
        live_mode=live_mode,
    )
    away_pitcher_segments = build_pitcher_segments(
        away_pitchers, home_lineup_proj, target_year, pitchers_df, arsenals_df,
        park, away_framing, use_arsenal,
        splits_lhb=splits_lhb if use_splits else None,
        splits_rhb=splits_rhb if use_splits else None,
        live_mode=live_mode,
    )

    sim = run_game_simulation(
        n_sims=n_sims,
        home_pitcher_segments=home_pitcher_segments,
        away_pitcher_segments=away_pitcher_segments,
    )

    # Apply calibration to win probability output if a fit calibration exists.
    # Stash both raw and calibrated values for transparency.
    calibration = _load_calibration(data_dir)
    sim["home_win_prob_raw"] = sim["home_win_prob"]
    sim["away_win_prob_raw"] = sim["away_win_prob"]
    if calibration is not None:
        sim["home_win_prob"] = _apply_calibration(sim["home_win_prob"], calibration)
        sim["away_win_prob"] = 1.0 - sim["home_win_prob"]
        sim["calibration_applied"] = True
    else:
        sim["calibration_applied"] = False

    sim["home_lineup_projections"] = home_lineup_proj
    sim["away_lineup_projections"] = away_lineup_proj
    sim["park"] = park
    sim["target_year"] = target_year
    sim["home_catcher_framing_per_pitch"] = home_framing
    sim["away_catcher_framing_per_pitch"] = away_framing
    sim["split_data_used"] = split_data_used
    return sim
