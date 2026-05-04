"""
Score yesterday's predictions against actual results.

Reads data/predictions/<date>.csv (default: yesterday), looks up actual
final scores from MLB Stats API, computes per-day metrics, and appends
to a running track record at data/predictions/track_record.csv.

This is the feedback loop that turns predict_today.py into a portfolio
asset: each day adds another row of "predicted X, actual Y" to the
permanent record. After 30 days you have 30 days of prospective
(not backtested) performance data.

Usage:
    # Score yesterday (default)
    python scripts/score_yesterday.py

    # Score a specific date (e.g. catching up after missed days)
    python scripts/score_yesterday.py --date 2026-05-06

    # Re-score to incorporate any games that finished late
    python scripts/score_yesterday.py --date 2026-05-06 --overwrite
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import date as date_cls
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent.parent / "data"
PRED_DIR = DATA_DIR / "predictions"
TRACK_PATH = PRED_DIR / "track_record.csv"


def _http_get_json(url: str, retries: int = 3, timeout: int = 15) -> dict | None:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
            else:
                print(f"  HTTP failed: {e}")
                return None
    return None


def fetch_actual_result(game_pk: int) -> dict | None:
    """
    Fetch the actual result of a single game.

    Returns dict with home_runs, away_runs, status, or None if game
    isn't final yet (postponed, in-progress, suspended).
    """
    url = (
        f"https://statsapi.mlb.com/api/v1/schedule"
        f"?gamePk={game_pk}&sportId=1&hydrate=linescore"
    )
    data = _http_get_json(url)
    if not data:
        return None

    for date_block in data.get("dates", []):
        for g in date_block.get("games", []):
            if g.get("gamePk") != game_pk:
                continue
            status = (g.get("status") or {}).get("abstractGameState")
            if status != "Final":
                return {"status": status}  # game not done
            home_score = g.get("teams", {}).get("home", {}).get("score")
            away_score = g.get("teams", {}).get("away", {}).get("score")
            if home_score is None or away_score is None:
                return {"status": "Final but no score"}
            return {
                "status": "Final",
                "home_runs": int(home_score),
                "away_runs": int(away_score),
                "total_runs": int(home_score) + int(away_score),
                "home_won": int(home_score > away_score),
            }
    return None


def compute_daily_metrics(scored: pd.DataFrame) -> dict:
    """Compute per-day metrics from scored predictions."""
    if len(scored) == 0:
        return {}
    pred_total = scored["predicted_total"].values
    actual_total = scored["actual_total"].values
    pred_p = scored["predicted_home_win_prob"].values
    actual_w = scored["actual_home_won"].values

    return {
        "n_games": len(scored),
        "mae_total": float(np.mean(np.abs(pred_total - actual_total))),
        "rmse_total": float(np.sqrt(np.mean((pred_total - actual_total) ** 2))),
        "bias_total": float(np.mean(pred_total - actual_total)),
        "win_accuracy": float(np.mean((pred_p >= 0.5) == actual_w.astype(bool))),
        "brier": float(np.mean((pred_p - actual_w) ** 2)),
        "log_loss": float(-np.mean(
            actual_w * np.log(np.clip(pred_p, 1e-12, 1 - 1e-12))
            + (1 - actual_w) * np.log(np.clip(1 - pred_p, 1e-12, 1 - 1e-12))
        )),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, default=None,
                        help="YYYY-MM-DD (default: yesterday)")
    parser.add_argument("--pred-dir", type=Path, default=PRED_DIR)
    parser.add_argument("--track-path", type=Path, default=TRACK_PATH)
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite this date's track record entry if it exists")
    args = parser.parse_args()

    score_date = args.date or (date_cls.today() - timedelta(days=1)).isoformat()

    pred_path = args.pred_dir / f"{score_date}.csv"
    if not pred_path.exists():
        print(f"No predictions file for {score_date}: {pred_path}")
        print(f"  (Did you run predict_today.py on {score_date}?)")
        sys.exit(1)

    preds = pd.read_csv(pred_path)
    print(f"Loaded {len(preds)} predictions from {pred_path}")

    # Fetch actuals
    print(f"\nFetching actual results for {len(preds)} games...")
    actuals = []
    pending = 0
    for i, row in preds.iterrows():
        game_pk = int(row["game_pk"])
        result = fetch_actual_result(game_pk)
        if result is None:
            print(f"  game_pk {game_pk}: API error")
            actuals.append(None)
            continue
        if result.get("status") != "Final":
            print(f"  game_pk {game_pk}: {result.get('status', 'unknown')} "
                  f"({row.get('away_team_abbrev', '?')} @ {row.get('home_team_abbrev', '?')})")
            actuals.append(None)
            pending += 1
            continue
        actuals.append(result)
        time.sleep(0.05)

    # Merge actuals into predictions
    scored_rows = []
    for pred_row, actual in zip(preds.to_dict("records"), actuals):
        if actual is None:
            continue
        scored_rows.append({
            **pred_row,
            "actual_home_runs": actual["home_runs"],
            "actual_away_runs": actual["away_runs"],
            "actual_total": actual["total_runs"],
            "actual_home_won": actual["home_won"],
            "abs_total_error": abs(pred_row["predicted_total"] - actual["total_runs"]),
            "signed_total_error": pred_row["predicted_total"] - actual["total_runs"],
        })

    if not scored_rows:
        print("\nNo games could be scored (all pending or errored).")
        sys.exit(0)

    scored_df = pd.DataFrame(scored_rows)
    print(f"\nScored {len(scored_df)} games "
          f"({pending} pending, {len(preds) - len(scored_df) - pending} errored)")

    # Save scored predictions for this date
    scored_path = args.pred_dir / f"{score_date}_scored.csv"
    scored_df.to_csv(scored_path, index=False)
    print(f"Per-game scored output: {scored_path}")

    # Compute daily metrics
    metrics = compute_daily_metrics(scored_df)
    print(f"\n{'='*60}")
    print(f"  Daily metrics for {score_date}")
    print(f"{'='*60}")
    print(f"  Games scored:    {metrics['n_games']}")
    print(f"  Total runs MAE:  {metrics['mae_total']:.3f}")
    print(f"  Total runs RMSE: {metrics['rmse_total']:.3f}")
    print(f"  Total runs bias: {metrics['bias_total']:+.3f}")
    print(f"  Win accuracy:    {metrics['win_accuracy']:.3f}")
    print(f"  Brier:           {metrics['brier']:.4f}")
    print(f"  Log loss:        {metrics['log_loss']:.4f}")

    # Append to track record
    track_row = {"date": score_date, **metrics}
    if args.track_path.exists():
        track = pd.read_csv(args.track_path)
        existing = track[track["date"] == score_date]
        if len(existing) > 0:
            if args.overwrite:
                track = track[track["date"] != score_date]
                print(f"\nOverwriting existing entry for {score_date}")
            else:
                print(f"\nEntry for {score_date} already exists in track record. "
                      f"Use --overwrite to replace.")
                return
        track = pd.concat([track, pd.DataFrame([track_row])], ignore_index=True)
    else:
        track = pd.DataFrame([track_row])

    track = track.sort_values("date").reset_index(drop=True)
    track.to_csv(args.track_path, index=False)
    print(f"\nUpdated track record: {args.track_path}")

    # Cumulative summary
    if len(track) > 1:
        # Recompute aggregate from all scored CSVs
        all_scored = []
        for p in sorted(args.pred_dir.glob("*_scored.csv")):
            try:
                all_scored.append(pd.read_csv(p))
            except Exception:
                continue
        if all_scored:
            agg = pd.concat(all_scored, ignore_index=True)
            agg_metrics = compute_daily_metrics(agg)
            print(f"\n{'='*60}")
            print(f"  Cumulative track record ({len(track)} days, "
                  f"{agg_metrics['n_games']} games)")
            print(f"{'='*60}")
            print(f"  Total runs MAE:  {agg_metrics['mae_total']:.3f}")
            print(f"  Total runs bias: {agg_metrics['bias_total']:+.3f}")
            print(f"  Win accuracy:    {agg_metrics['win_accuracy']:.3f}")
            print(f"  Brier:           {agg_metrics['brier']:.4f}")
            print(f"  Log loss:        {agg_metrics['log_loss']:.4f}")


if __name__ == "__main__":
    main()
