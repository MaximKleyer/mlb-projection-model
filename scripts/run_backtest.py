"""
Backtest harness: loop a games CSV, run the model on each, capture predictions.

KEY DESIGN: through_year = game's year. The projection layer only uses data
from years strictly less than through_year, so when projecting any 2024 game
the model only sees 2021/2022/2023 data. This is a strict, conservative cut
that prevents data leakage. A production version would use prior years +
prior-2024 same-season data, but we don't have day-by-day rollups for that.

Outputs a CSV with one row per game: predicted vs actual scores and probs.
The report script (compute_backtest_report.py) consumes this CSV.

Usage:
    python scripts/run_backtest.py --games-file data/games_2024.csv
    # quick dev run on first 100 games:
    python scripts/run_backtest.py --games-file data/games_2024.csv --limit 100
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.game_projector import project_game_v2

DATA_DIR = Path(__file__).parent.parent / "data"


def parse_lineup(s) -> list[int] | None:
    """Lineups stored as JSON strings in CSV. Parse and return list of ints."""
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return None
    try:
        ids = json.loads(s)
        return [int(i) for i in ids if i is not None]
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def parse_pitcher_log(s) -> list[tuple] | None:
    """
    Pitcher log stored as JSON string of list of dicts: [{"pitcher_id": ..., "ip": ...}, ...]
    Returns list of (pitcher_id, ip) tuples for project_game_v2(), or None.
    """
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return None
    try:
        log = json.loads(s)
        if not log:
            return None
        return [(int(d["pitcher_id"]), float(d["ip"])) for d in log
                if d.get("pitcher_id") and d.get("ip", 0) > 0]
    except (json.JSONDecodeError, TypeError, ValueError, KeyError):
        return None


def project_one_game(game_row, n_sims: int) -> dict | None:
    """
    Project a single historical game. Returns prediction dict, or None if
    the game can't be projected (missing lineups, players not in our data, etc).

    CRITICAL: through_year = game's year. No same-year data leakage.

    Uses real pitcher_log (starter + actual relievers) when available;
    falls back to single-starter approximation if pitcher_log is missing.
    """
    home_lineup = parse_lineup(game_row["home_lineup"])
    away_lineup = parse_lineup(game_row["away_lineup"])

    # Skip games without complete lineup data
    if not home_lineup or not away_lineup:
        return None
    if len(home_lineup) != 9 or len(away_lineup) != 9:
        return None

    # Build pitcher specs. Prefer the real pitcher_log; fall back to a
    # single-pitcher approximation if it's missing.
    home_log = parse_pitcher_log(game_row.get("home_pitcher_log"))
    away_log = parse_pitcher_log(game_row.get("away_pitcher_log"))

    if home_log:
        home_pitchers = home_log
    else:
        if pd.isna(game_row["home_starter"]):
            return None
        home_pitchers = [(int(game_row["home_starter"]), 9)]

    if away_log:
        away_pitchers = away_log
    else:
        if pd.isna(game_row["away_starter"]):
            return None
        away_pitchers = [(int(game_row["away_starter"]), 9)]

    # Catchers (optional - framing input)
    home_catcher = (int(game_row["home_catcher"])
                    if not pd.isna(game_row["home_catcher"]) else None)
    away_catcher = (int(game_row["away_catcher"])
                    if not pd.isna(game_row["away_catcher"]) else None)

    venue = game_row.get("venue") or "neutral"
    target_year = int(game_row["year"])

    try:
        result = project_game_v2(
            home_lineup_ids=home_lineup,
            away_lineup_ids=away_lineup,
            home_pitchers=home_pitchers,
            away_pitchers=away_pitchers,
            venue=venue,
            home_catcher_id=home_catcher,
            away_catcher_id=away_catcher,
            target_year=target_year,  # enforces through_year via player_history
            n_sims=n_sims,
        )
    except Exception as e:
        # Players not in our data, etc. Skip and continue.
        return {"_error": str(e)[:100]}

    return {
        "predicted_home_runs": result["expected_home_runs"],
        "predicted_away_runs": result["expected_away_runs"],
        "predicted_total": result["expected_total"],
        "predicted_home_win_prob": result["home_win_prob"],
        "total_p10": result["total_p10"],
        "total_p50": result["total_p50"],
        "total_p90": result["total_p90"],
        "split_data_used": result.get("split_data_used", False),
        "n_home_pitchers": len(home_pitchers),
        "n_away_pitchers": len(away_pitchers),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games-file", type=Path, required=True,
                        help="Games CSV from fetch_games.py")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output CSV path (default: backtest_results_<input>.csv)")
    parser.add_argument("--n-sims", type=int, default=1000,
                        help="Sims per game (default: 1000 — sufficient for backtest stats)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process first N games (for dev)")
    parser.add_argument("--sample", type=int, default=None,
                        help="Random sample of N games (for quicker backtests). "
                             "Sampling is reproducible across runs (seed=42) so "
                             "--resume picks up the same sample.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from existing output file (skip already-done games)")
    parser.add_argument("--save-every", type=int, default=50,
                        help="Save partial results every N games (default: 50)")
    args = parser.parse_args()

    if not args.games_file.exists():
        print(f"Games file not found: {args.games_file}")
        sys.exit(1)

    games = pd.read_csv(args.games_file)
    print(f"Loaded {len(games):,} games from {args.games_file}")

    out_path = args.out or DATA_DIR / f"backtest_{args.games_file.stem}.csv"

    # Resume support
    done_pks = set()
    if args.resume and out_path.exists():
        existing = pd.read_csv(out_path)
        done_pks = set(existing["game_pk"].astype(int).tolist())
        print(f"Resuming: {len(done_pks):,} games already done, skipping those")

    # Sampling — reproducible (seed=42) so --resume gets the same games
    if args.sample and args.sample < len(games):
        games = games.sample(n=args.sample, random_state=42).reset_index(drop=True)
        print(f"Sampled {len(games)} games (reproducible: seed=42)")

    if args.limit:
        games = games.head(args.limit)
        print(f"Limiting to first {len(games)} games for testing")

    results = []
    skipped = 0
    errored = 0
    started = time.time()

    def save_results(force: bool = False):
        """Save current results to CSV, merging with any existing output for resume."""
        if len(results) == 0 and not force:
            return
        new_df = pd.DataFrame(results)
        if out_path.exists() and (args.resume or force):
            try:
                existing = pd.read_csv(out_path)
                # New rows take precedence — drop any duplicates from existing
                if len(new_df) > 0:
                    existing = existing[~existing["game_pk"].isin(new_df["game_pk"])]
                combined = pd.concat([existing, new_df], ignore_index=True)
                combined.to_csv(out_path, index=False)
                return
            except Exception as e:
                print(f"  WARNING: error reading existing output ({e}); overwriting")
        new_df.to_csv(out_path, index=False)

    try:
        for i, row in games.iterrows():
            if int(row["game_pk"]) in done_pks:
                continue

            n_processed = len(results) + skipped + errored
            if n_processed > 0 and n_processed % 100 == 0:
                elapsed = time.time() - started
                rate = n_processed / elapsed
                remaining = (len(games) - n_processed - len(done_pks)) / rate if rate > 0 else 0
                print(f"  {n_processed}/{len(games) - len(done_pks)} processed "
                      f"(scored {len(results)}, skipped {skipped}, error {errored}) "
                      f"— {rate:.1f} games/sec, ~{remaining/60:.1f} min remaining")

            pred = project_one_game(row, n_sims=args.n_sims)

            if pred is None:
                skipped += 1
                continue
            if "_error" in pred:
                errored += 1
                continue

            # Combine actual + predicted
            results.append({
                "game_pk": row["game_pk"],
                "date": row["date"],
                "year": row["year"],
                "home_team": row["home_team"],
                "away_team": row["away_team"],
                "venue": row["venue"],
                "actual_home_runs": row["home_runs"],
                "actual_away_runs": row["away_runs"],
                "actual_total": row["total_runs"],
                "actual_home_won": row["home_won"],
                **pred,
            })

            # Incremental save so Ctrl+C doesn't lose work
            if len(results) > 0 and len(results) % args.save_every == 0:
                save_results()
    except KeyboardInterrupt:
        print(f"\n\nInterrupted by user at {len(results)} new games. Saving partial results...")
        save_results(force=True)
        elapsed = time.time() - started
        print(f"  Saved {len(results)} new + {len(done_pks)} prior = "
              f"{len(results) + len(done_pks)} total games to {out_path}")
        print(f"  Re-run with --resume to continue.")
        sys.exit(0)

    # Final save
    save_results(force=True)

    # Reload final state for total count
    if out_path.exists():
        final_count = len(pd.read_csv(out_path))
    else:
        final_count = len(results)

    elapsed = time.time() - started
    print(f"\nDone in {elapsed/60:.1f} min")
    print(f"  Scored: {len(results):,} new games")
    print(f"  Skipped (incomplete data): {skipped:,}")
    print(f"  Errored (player not in data): {errored:,}")
    print(f"  Total in output: {final_count:,}")
    print(f"  Output: {out_path}")
    print(f"\nNext step: python scripts/compute_backtest_report.py --results {out_path}")


if __name__ == "__main__":
    main()
