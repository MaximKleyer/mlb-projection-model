"""
Pull L/R handedness splits via pybaseball.

This version is robust to Baseball Savant's occasional malformed CSV
returns: it splits each season into monthly chunks, catches parser
errors per-chunk, and proceeds with whatever data successfully
downloaded. A summary at the end tells you which chunks failed so
you can retry those specific months later.

Run this once per season pull. Caches to ~/.pybaseball/cache so
re-runs of completed years are fast.

Usage:
    python scripts/fetch_splits.py --years 2021 2022 2023 2024 2025
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import numpy as np

DATA_DIR = Path(__file__).parent.parent / "data"


def fetch_season_chunked(year: int, retries: int = 2) -> pd.DataFrame:
    """
    Pull a full season of pitch-level data, split into monthly chunks.

    If any month's chunk fails (Savant occasionally returns malformed
    CSVs), we log it, skip it, and continue. Returns whatever data
    successfully downloaded.
    """
    import pybaseball as pb

    pb.cache.enable()

    # Month-by-month chunking covering MLB regular season + playoffs.
    months = [
        ("03-15", "03-31"),
        ("04-01", "04-30"),
        ("05-01", "05-31"),
        ("06-01", "06-30"),
        ("07-01", "07-31"),
        ("08-01", "08-31"),
        ("09-01", "09-30"),
        ("10-01", "10-31"),
        ("11-01", "11-15"),
    ]

    chunks = []
    failed_months = []

    for start_md, end_md in months:
        start = f"{year}-{start_md}"
        end = f"{year}-{end_md}"

        success = False
        for attempt in range(retries + 1):
            try:
                # parallel=False is slower but fails one date at a time
                # instead of killing the whole batch on a bad CSV.
                df = pb.statcast(start_dt=start, end_dt=end, parallel=False, verbose=False)
                if df is not None and len(df) > 0:
                    df["year"] = year
                    chunks.append(df)
                    print(f"  {year}-{start_md} -> {year}-{end_md}: {len(df):,} pitches")
                else:
                    print(f"  {year}-{start_md} -> {year}-{end_md}: no data (offseason)")
                success = True
                break
            except Exception as e:
                if attempt < retries:
                    wait = 5 * (attempt + 1)
                    print(f"  {year}-{start_md}: attempt {attempt+1} failed ({type(e).__name__}), retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"  {year}-{start_md} -> {year}-{end_md}: FAILED ({type(e).__name__}: {e})")
                    failed_months.append(start_md)

        if not success:
            continue

    if failed_months:
        print(f"\n  WARNING: {len(failed_months)} chunks failed for {year}: {failed_months}")

    if not chunks:
        print(f"\n  ERROR: No data successfully downloaded for {year}")
        return pd.DataFrame()

    return pd.concat(chunks, ignore_index=True)


def aggregate_batter_splits(pitches: pd.DataFrame, vs_hand: str) -> pd.DataFrame:
    """One row per (batter, year) facing pitchers of `vs_hand` ('L' or 'R')."""
    sub = pitches[pitches["p_throws"] == vs_hand].copy()
    pa_ending = sub[sub["events"].notna()].copy()

    if len(pa_ending) == 0:
        return pd.DataFrame()

    agg = pa_ending.groupby(["batter", "year"]).agg(
        pa=("events", "count"),
        woba=("woba_value", "mean"),
        xwoba=("estimated_woba_using_speedangle", "mean"),
        hr_rate=("events", lambda x: (x == "home_run").mean()),
    )

    k_rates = pa_ending.groupby(["batter", "year"]).apply(
        lambda g: (g["events"] == "strikeout").mean()
    )
    bb_rates = pa_ending.groupby(["batter", "year"]).apply(
        lambda g: (g["events"] == "walk").mean()
    )
    agg["k_percent"] = k_rates * 100
    agg["bb_percent"] = bb_rates * 100

    # BABIP
    inplay = pa_ending["events"].isin(
        ["single", "double", "triple", "home_run", "field_out", "force_out",
         "fielders_choice", "grounded_into_double_play"]
    )
    hits_no_hr = pa_ending["events"].isin(["single", "double", "triple"])
    babip_num = pa_ending[hits_no_hr].groupby(["batter", "year"]).size()
    babip_den = pa_ending[inplay & (pa_ending["events"] != "home_run")].groupby(["batter", "year"]).size()
    agg["babip"] = (babip_num / babip_den).fillna(0)

    # Whiff%
    swing_descs = ["swinging_strike", "foul", "hit_into_play",
                   "swinging_strike_blocked", "foul_tip", "missed_bunt"]
    whiff_descs = ["swinging_strike", "swinging_strike_blocked", "foul_tip"]
    swings = sub[sub["description"].isin(swing_descs)]
    whiffs = sub[sub["description"].isin(whiff_descs)]
    if len(swings) > 0:
        whiff_pct = (
            whiffs.groupby(["batter", "year"]).size()
            / swings.groupby(["batter", "year"]).size()
        ).fillna(0) * 100
        agg["whiff_percent"] = whiff_pct

    # Hard hit + barrel from BIP
    bip = sub[sub["type"] == "X"]
    if len(bip) > 0:
        hh_pct = (
            bip[bip["launch_speed"] >= 95].groupby(["batter", "year"]).size()
            / bip.groupby(["batter", "year"]).size()
        ).fillna(0) * 100
        agg["hard_hit_percent"] = hh_pct

        barrel_pct = (
            bip[bip["launch_speed_angle"] == 6].groupby(["batter", "year"]).size()
            / bip.groupby(["batter", "year"]).size()
        ).fillna(0) * 100
        agg["barrel_batted_rate"] = barrel_pct

    agg = agg.reset_index().rename(columns={"batter": "player_id"})
    agg["vs_hand"] = vs_hand
    return agg


def aggregate_pitcher_splits(pitches: pd.DataFrame, vs_hand: str) -> pd.DataFrame:
    """One row per (pitcher, year) facing batters of stand `vs_hand`."""
    sub = pitches[pitches["stand"] == vs_hand].copy()
    pa_ending = sub[sub["events"].notna()].copy()

    if len(pa_ending) == 0:
        return pd.DataFrame()

    agg = pa_ending.groupby(["pitcher", "year"]).agg(
        pa=("events", "count"),
        woba=("woba_value", "mean"),
        xwoba=("estimated_woba_using_speedangle", "mean"),
        hr_rate=("events", lambda x: (x == "home_run").mean()),
    )
    k_rates = pa_ending.groupby(["pitcher", "year"]).apply(
        lambda g: (g["events"] == "strikeout").mean()
    )
    bb_rates = pa_ending.groupby(["pitcher", "year"]).apply(
        lambda g: (g["events"] == "walk").mean()
    )
    agg["k_percent"] = k_rates * 100
    agg["bb_percent"] = bb_rates * 100

    swing_descs = ["swinging_strike", "foul", "hit_into_play",
                   "swinging_strike_blocked", "foul_tip"]
    whiff_descs = ["swinging_strike", "swinging_strike_blocked", "foul_tip"]
    swings = sub[sub["description"].isin(swing_descs)]
    whiffs = sub[sub["description"].isin(whiff_descs)]
    if len(swings) > 0:
        whiff_pct = (
            whiffs.groupby(["pitcher", "year"]).size()
            / swings.groupby(["pitcher", "year"]).size()
        ).fillna(0) * 100
        agg["whiff_percent"] = whiff_pct

    bip = sub[sub["type"] == "X"]
    if len(bip) > 0:
        barrel_pct = (
            bip[bip["launch_speed_angle"] == 6].groupby(["pitcher", "year"]).size()
            / bip.groupby(["pitcher", "year"]).size()
        ).fillna(0) * 100
        agg["barrel_batted_rate"] = barrel_pct

    agg = agg.reset_index().rename(columns={"pitcher": "player_id"})
    agg["vs_hand"] = vs_hand
    return agg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+", type=int, default=[2021, 2022, 2023, 2024, 2025])
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)

    all_batter_l, all_batter_r = [], []
    all_pitcher_l, all_pitcher_r = [], []
    failed_years = []

    for year in args.years:
        print(f"\n=== Fetching {year} ===")
        try:
            pitches = fetch_season_chunked(year)
            if len(pitches) == 0:
                print(f"  Skipping {year} -- no data downloaded")
                failed_years.append(year)
                continue

            print(f"  Aggregating splits for {year}...")
            all_batter_l.append(aggregate_batter_splits(pitches, "L"))
            all_batter_r.append(aggregate_batter_splits(pitches, "R"))
            all_pitcher_l.append(aggregate_pitcher_splits(pitches, "L"))
            all_pitcher_r.append(aggregate_pitcher_splits(pitches, "R"))
            print(f"  Done.")

        except Exception as e:
            print(f"  FATAL ERROR for {year}: {type(e).__name__}: {e}")
            failed_years.append(year)
            continue

    if all_batter_l:
        pd.concat(all_batter_l).to_csv(args.out_dir / "batters_vs_lhp.csv", index=False)
        pd.concat(all_batter_r).to_csv(args.out_dir / "batters_vs_rhp.csv", index=False)
        pd.concat(all_pitcher_l).to_csv(args.out_dir / "pitchers_vs_lhb.csv", index=False)
        pd.concat(all_pitcher_r).to_csv(args.out_dir / "pitchers_vs_rhb.csv", index=False)
        print(f"\nSplits written to {args.out_dir}")
    else:
        print("\nNo splits written -- all years failed.")
        sys.exit(1)

    if failed_years:
        print(f"\nFailed years: {failed_years}")
        print(f"Re-run those individually with: python scripts/fetch_splits.py --years {' '.join(map(str, failed_years))}")


if __name__ == "__main__":
    main()
