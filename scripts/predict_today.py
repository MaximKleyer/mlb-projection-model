"""
Predict today's MLB slate.

Pulls today's games from MLB Stats API, runs project_game_v2 on each,
prints a prediction table, and saves a CSV record.

Usage (most common):
    # Predict today, only confirmed lineups:
    python scripts/predict_today.py

    # Predict today, include unconfirmed lineups (uses a recent-game fallback):
    python scripts/predict_today.py --include-unconfirmed

    # Predict a specific date (e.g. revisit yesterday with full data):
    python scripts/predict_today.py --date 2026-05-06

    # Quick low-sim run for fast iteration:
    python scripts/predict_today.py --n-sims 500

Output:
    data/predictions/<YYYY-MM-DD>.csv   — full prediction record
    Console table                        — quick visual summary

Subsequent runs the same day will overwrite the CSV (no merging) so you
can re-run after lineup confirmations land in the afternoon.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date as date_cls
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.live_data import fetch_today_predictions_input
from src.game_projector import project_game_v2

DATA_DIR = Path(__file__).parent.parent / "data"
PRED_DIR = DATA_DIR / "predictions"


def load_recent_lineup(team_id: int, batters_df: pd.DataFrame, fallback_n: int = 9) -> list[int]:
    """
    Build a recent-games fallback lineup for a team when today's lineup
    isn't confirmed yet.

    Returns the team's top-9 batters (by recent PA) from the batters CSV.
    Note: batters.csv doesn't carry team affiliation, so this fallback is
    weak — best effort only. Most users should wait for confirmed lineups.

    For now, this returns an empty list to signal "no fallback available";
    callers should handle that explicitly.
    """
    # We don't have team_id keying in batters.csv, so we can't reliably
    # build a team-specific lineup. Rather than guess wrong, return empty.
    return []


def project_one_today(game: dict, n_sims: int, target_year: int) -> dict | None:
    """
    Run project_game_v2 on a single game from today's schedule.

    Returns a dict suitable for the daily CSV, or None if the game
    can't be projected (missing lineup, missing starter, etc).
    """
    if not game.get("home_starter_id") or not game.get("away_starter_id"):
        return {"_skipped": "missing probable starter"}

    if not game.get("home_lineup") or not game.get("away_lineup"):
        return {"_skipped": "lineups not confirmed"}

    if len(game["home_lineup"]) != 9 or len(game["away_lineup"]) != 9:
        return {"_skipped": "incomplete lineup"}

    # Build pitcher specs. We only know the starter from the schedule
    # (no reliever info exists pre-game), so let the starter "cover" all 9 IP.
    # The TTO penalty inside the simulator handles diminishing pitcher
    # effectiveness on later passes through the lineup. This is the same
    # approximation used in the backtest harness for games without
    # reliever logs.
    home_pitchers = [(int(game["home_starter_id"]), 9)]
    away_pitchers = [(int(game["away_starter_id"]), 9)]

    venue = game.get("venue") or "neutral"

    try:
        result = project_game_v2(
            home_lineup_ids=game["home_lineup"],
            away_lineup_ids=game["away_lineup"],
            home_pitchers=home_pitchers,
            away_pitchers=away_pitchers,
            venue=venue,
            home_catcher_id=game.get("home_catcher"),
            away_catcher_id=game.get("away_catcher"),
            target_year=target_year,
            n_sims=n_sims,
            live_mode=True,  # Critical: include current-year data in projections
        )
    except Exception as e:
        return {"_error": str(e)[:120]}

    return {
        "game_pk": game["game_pk"],
        "date": game["date"],
        "game_time": game["game_time"],
        "home_team": game["home_team"],
        "away_team": game["away_team"],
        "home_team_abbrev": game.get("home_team_abbrev"),
        "away_team_abbrev": game.get("away_team_abbrev"),
        "venue": venue,
        "home_starter_id": game["home_starter_id"],
        "home_starter_name": game.get("home_starter_name"),
        "away_starter_id": game["away_starter_id"],
        "away_starter_name": game.get("away_starter_name"),
        "predicted_home_runs": result["expected_home_runs"],
        "predicted_away_runs": result["expected_away_runs"],
        "predicted_total": result["expected_total"],
        "predicted_home_win_prob": result["home_win_prob"],
        "predicted_home_win_prob_raw": result.get("home_win_prob_raw"),
        "calibration_applied": result.get("calibration_applied", False),
        "total_p10": result["total_p10"],
        "total_p50": result["total_p50"],
        "total_p90": result["total_p90"],
        "split_data_used": result.get("split_data_used", False),
    }


def format_table(predictions: list[dict]) -> str:
    """Format predictions as a fixed-width table for terminal display."""
    if not predictions:
        return "No predictions."

    rows = []
    rows.append(f"{'Time (ET)':<11} {'Matchup':<22} {'Pred Score':<14} {'Total':<6} "
                f"{'Home WP':<9} {'p10-p90':<10}")
    rows.append("-" * 82)
    for p in predictions:
        rows_time = _format_time_et(p.get("game_time", ""))

        away = (p.get("away_team_abbrev") or p["away_team"][:3])[:3]
        home = (p.get("home_team_abbrev") or p["home_team"][:3])[:3]
        matchup = f"{away} @ {home}"

        score = f"{p['predicted_away_runs']:.1f} - {p['predicted_home_runs']:.1f}"
        total = f"{p['predicted_total']:.1f}"
        wp = f"{p['predicted_home_win_prob']:.1%}"
        band = f"{p['total_p10']:.0f}-{p['total_p90']:.0f}"

        rows.append(f"{rows_time:<11} {matchup:<22} {score:<14} {total:<6} "
                    f"{wp:<9} {band:<10}")
    return "\n".join(rows)


def _format_time_et(iso_timestamp: str) -> str:
    """
    Convert an MLB API UTC timestamp to a 12-hour ET display string.

    Input:  '2026-05-07T17:05:00Z'  (always UTC from MLB API)
    Output: '1:05p ET'              (Eastern Time, with am/pm)

    Uses zoneinfo for proper DST handling — automatically picks EDT (UTC-4)
    in summer and EST (UTC-5) in winter.
    """
    if not iso_timestamp or "T" not in iso_timestamp:
        return "?"
    try:
        # MLB API timestamps are always UTC ('Z' suffix or +00:00)
        ts = iso_timestamp.replace("Z", "+00:00")
        dt_utc = datetime.fromisoformat(ts)
        try:
            from zoneinfo import ZoneInfo
            dt_et = dt_utc.astimezone(ZoneInfo("America/New_York"))
        except ImportError:
            # Python < 3.9 fallback: naive UTC-4 (works May-Oct only)
            from datetime import timedelta as _td
            dt_et = dt_utc - _td(hours=4)
        # Format as 12-hour with am/pm marker
        hour = dt_et.hour % 12 or 12
        ampm = "p" if dt_et.hour >= 12 else "a"
        return f"{hour}:{dt_et.minute:02d}{ampm}"
    except (ValueError, TypeError):
        return "?"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, default=None,
                        help="YYYY-MM-DD (default: today)")
    parser.add_argument("--n-sims", type=int, default=2000,
                        help="Sims per game (default: 2000; lower = faster)")
    parser.add_argument("--include-unconfirmed", action="store_true",
                        help="Include games with unconfirmed lineups (will be skipped "
                             "but listed in output as 'pending')")
    parser.add_argument("--target-year", type=int, default=None,
                        help="Year for projection (default: derived from date)")
    parser.add_argument("--out-dir", type=Path, default=PRED_DIR)
    args = parser.parse_args()

    pred_date = args.date or date_cls.today().isoformat()
    target_year = args.target_year or int(pred_date[:4])

    print(f"\n{'='*60}")
    print(f"  MLB Predictions: {pred_date}")
    print(f"  Projection year: {target_year} (live_mode=True)")
    print(f"  N sims per game: {args.n_sims:,}")
    print(f"{'='*60}\n")

    print("Fetching today's schedule + lineups from MLB Stats API...")
    started = time.time()
    games = fetch_today_predictions_input(
        date=pred_date,
        include_unconfirmed=args.include_unconfirmed,
    )
    print(f"  Got {len(games)} games in {time.time() - started:.1f}s")

    if not games:
        print("\nNo games scheduled for this date.")
        return

    # Project each game
    print(f"\nProjecting {len(games)} games (this takes ~3-5 seconds per game)...")
    started = time.time()
    predictions = []
    skipped = []
    errored = []

    for i, game in enumerate(games):
        print(f"  [{i+1}/{len(games)}] {game.get('away_team_abbrev', '?')} @ "
              f"{game.get('home_team_abbrev', '?')}... ", end="", flush=True)
        result = project_one_today(game, args.n_sims, target_year)
        if result is None:
            skipped.append({**game, "_reason": "no result"})
            print("skipped (no result)")
        elif "_skipped" in result:
            skipped.append({**game, "_reason": result["_skipped"]})
            print(f"skipped ({result['_skipped']})")
        elif "_error" in result:
            errored.append({**game, "_reason": result["_error"]})
            print(f"ERROR ({result['_error']})")
        else:
            predictions.append(result)
            print(f"total={result['predicted_total']:.1f}, "
                  f"HWP={result['predicted_home_win_prob']:.1%}")

    elapsed = time.time() - started
    print(f"\nProjected {len(predictions)} games in {elapsed:.1f}s "
          f"({elapsed/max(1, len(predictions)):.1f}s/game)")
    if skipped:
        print(f"Skipped: {len(skipped)} games (mostly unconfirmed lineups)")
    if errored:
        print(f"Errored: {len(errored)} games")

    if not predictions:
        print("\nNo successful predictions. Exiting.")
        return

    # Save CSV
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / f"{pred_date}.csv"
    pd.DataFrame(predictions).to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")

    # Print table
    print(f"\n{'='*82}")
    print(format_table(predictions))
    print(f"{'='*82}\n")

    if skipped:
        print("Skipped games (rerun later when lineups confirmed):")
        for s in skipped:
            print(f"  {s.get('away_team_abbrev', '?')} @ {s.get('home_team_abbrev', '?')} "
                  f"({s['_reason']})")


if __name__ == "__main__":
    main()
