"""
Data loading and cleaning for the MLB projection model.

Provides clean entry points to load every CSV in data/ as a typed DataFrame.
All loaders are idempotent and cheap (CSV reads), so calling them multiple
times in a session is fine.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path(__file__).parent.parent / "data"


def load_batters(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """
    Load the multi-season batter stats file.

    Returns one row per (player_id, year) with ~60 columns:
    standard rates, expected stats, bat tracking, contact quality, discipline,
    spray, and Sprint Speed.

    Bat tracking columns will be NaN for years <2024 (Statcast didn't
    publish bat-tracking data until 2024). This is expected behavior;
    handle in projection layer with conditional features.
    """
    df = pd.read_csv(data_dir / "batters.csv")
    df = df.rename(columns={"last_name, first_name": "name"})
    return df


def load_pitchers(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """
    Load the multi-season pitcher stats file.

    One row per (player_id, year). Includes the headline rate stats,
    expected-stats family, induced contact quality (Under% derived),
    discipline, and the per-pitch physical arsenal (velo/break/spin).

    For per-pitch *outcomes* (whiff%, xwOBA, run value), join against
    load_pitch_arsenals() on (player_id, year, pitch_type).
    """
    df = pd.read_csv(data_dir / "pitchers.csv")
    df = df.rename(columns={"last_name, first_name": "name"})

    # Derive a useful flag and the xERA proxy in a single concat to avoid
    # DataFrame fragmentation warnings.
    derived = pd.DataFrame({
        # Used by simulator to decide reliever-vs-starter projection paths.
        "is_starter": (df["p_starting_p"] >= df["p_game"] * 0.5).astype(int),
        # xERA proxy from xwOBA. Calibrated to league baseline (~.310 xwOBA = 4.00 ERA).
        # Recalibrate per-season by regressing actual ERA on xwOBA over a large sample.
        "xera_proxy": (df["xwoba"] - 0.310) * 30.0 + 4.00,
    })
    df = pd.concat([df, derived], axis=1)
    return df


def load_pitch_arsenals(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """
    Per-pitch outcome data, long format.

    One row per (player_id, year, pitch_type). Columns include
    pitch_usage, whiff_percent, put_away, est_woba, run_value_per_100,
    hard_hit_percent, etc.

    This is the matchup engine's primary fuel. The simulator samples
    a pitch type weighted by pitch_usage, then looks up the outcome
    distribution for that pitch.
    """
    df = pd.read_csv(data_dir / "pitch_arsenals.csv")
    df = df.rename(columns={"last_name, first_name": "name"})

    # Normalize pitch_usage to a true 0-1 probability per (player_id, year)
    # since per-pitch usages may not sum to exactly 100 due to rounding +
    # pitches that didn't make the cutoff.
    df["pitch_usage_norm"] = df.groupby(["player_id", "year"])["pitch_usage"].transform(
        lambda x: x / x.sum()
    )

    return df


def load_park_factors(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """
    Park factors (3-year, 2024-2026 aggregate).

    Returns one row per venue. Multiplicative indices where 100 = league average.
    Use park_factor for overall run multiplier, hr/r/h for category-specific multipliers.

    NOTE: Currently 3-year only and not split by handedness. Pull the
    handedness-split version from Savant for v2 — many parks have very
    different L/R factors (e.g. Yankee Stadium plays as a launching pad
    for LHB but neutral for RHB).
    """
    df = pd.read_csv(data_dir / "park_factors.csv")
    return df


def load_catcher_data(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """
    Combined catcher defensive value (framing + blocking + arm).

    Returns one row per (player_id, year) merging:
    - Framing runs (the most impactful catcher metric, from rv_tot)
    - Blocking runs (catcher_blocking_runs)
    - Pop time / arm strength (from poptime file)
    """
    framing = pd.read_csv(data_dir / "catcher_framing.csv")
    blocking = pd.read_csv(data_dir / "catcher_blocking.csv")
    poptime = pd.read_csv(data_dir / "catcher_poptime.csv")

    # Pop time has a per-game frequency — keep the headline pop_2b_sba
    poptime_clean = poptime[
        ["player_id", "year", "pop_2b_sba", "maxeff_arm_2b_3b_sba", "exchange_2b_3b_sba"]
    ].rename(
        columns={
            "pop_2b_sba": "pop_time_2b",
            "maxeff_arm_2b_3b_sba": "arm_strength",
            "exchange_2b_3b_sba": "exchange_time",
        }
    )

    # Outer-join everything on (player_id, year)
    out = framing[["player_id", "name", "year", "pitches", "framing_runs", "strike_rate"]]
    out = out.merge(
        blocking[["player_id", "year", "catcher_blocking_runs", "blocks_above_average"]],
        on=["player_id", "year"],
        how="outer",
    )
    out = out.merge(poptime_clean, on=["player_id", "year"], how="outer")
    return out


def load_splits(
    data_dir: Path = DATA_DIR, split_type: str = "vs_lhp"
) -> pd.DataFrame | None:
    """
    Load handedness-split data if available.

    split_type: 'vs_lhp', 'vs_rhp' (for batters), 'vs_lhb', 'vs_rhb' (for pitchers)

    Returns None if the splits file doesn't exist yet — splits are pulled
    by scripts/fetch_splits.py via pybaseball. The model gracefully falls
    back to overall stats when splits are unavailable.
    """
    path = data_dir / f"{split_type}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def load_player_bio(data_dir: Path = DATA_DIR) -> pd.DataFrame | None:
    """
    Load batter handedness lookup table.

    Expected columns: player_id, name, bats (L/R/S), throws (L/R)

    Returns None if file doesn't exist. Pull from
    scripts/fetch_player_bio.py.
    """
    path = data_dir / "player_bio.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def get_batter_hand(player_id: int, bio_df: pd.DataFrame | None) -> str | None:
    """
    Look up a batter's bats handedness ('L', 'R', or 'S').
    Returns None if bio data unavailable. Switch hitters return 'S';
    callers should treat 'S' as having the platoon advantage
    (i.e., bats opposite of the pitcher).
    """
    if bio_df is None or player_id is None:
        return None
    rows = bio_df[bio_df["player_id"] == player_id]
    if len(rows) == 0:
        return None
    val = rows["bats"].iloc[0]
    if isinstance(val, str) and val in ("L", "R", "S"):
        return val
    return None


def effective_batter_hand(bats: str | None, pitcher_throws: str) -> str | None:
    """
    Effective batter hand for matchup purposes. Switch hitters bat
    opposite the pitcher.

    Returns 'L' or 'R' (never 'S'). Returns None if bats unknown.
    """
    if bats is None:
        return None
    if bats == "S":
        return "L" if pitcher_throws == "R" else "R"
    return bats


def get_player_history(
    player_id: int,
    df: pd.DataFrame,
    through_year: int | None = None,
    min_pa: int = 0,
    include_through_year: bool = False,
) -> pd.DataFrame:
    """
    Filter a stats DataFrame down to one player's multi-year history.

    through_year: if set, exclude rows from this year onward.
        - In backtest mode (default, include_through_year=False): excludes
          rows >= through_year. Used to prevent data leakage when projecting
          a historical season.
        - In live mode (include_through_year=True): excludes rows > through_year.
          Used when projecting today's games — we want to use partial-season
          data for the current year since the game hasn't happened yet.
    min_pa: drop tiny-sample seasons. Default 0 (keep everything).
    """
    out = df[df["player_id"] == player_id].copy()
    if through_year is not None:
        if include_through_year:
            out = out[out["year"] <= through_year]
        else:
            out = out[out["year"] < through_year]
    if min_pa > 0 and "pa" in out.columns:
        out = out[out["pa"] >= min_pa]
    return out.sort_values("year")
