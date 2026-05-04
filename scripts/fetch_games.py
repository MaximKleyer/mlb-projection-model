"""
Pull historical game data for backtesting.

For each game in the requested season(s), we collect:
  - Final score (home_runs, away_runs)
  - Starting lineups (9 player_ids per team, in batting order)
  - Starting pitchers
  - Starting catchers (for the framing input)
  - Venue
  - Date

Source: MLB Stats API (statsapi.mlb.com). No key required.

Two-pass strategy:
  1. Schedule API call(s) to get all game_pks + final scores + venues.
  2. Per-game boxscore API call to get lineups, starters, catchers.

Total calls: ~2,400 per season. Pull time: 10-25 minutes per season.
Output is cached as JSON intermediate files so partial pulls can resume.

Run:
    python scripts/fetch_games.py --years 2024
    # or backfill multiple years:
    python scripts/fetch_games.py --years 2022 2023 2024
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent.parent / "data"
CACHE_DIR = DATA_DIR / "_cache" / "games"


def _http_get_json(url: str, retries: int = 3, timeout: int = 20) -> dict | None:
    """GET a URL and return parsed JSON. None on failure."""
    import urllib.request
    import urllib.error

    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
            else:
                print(f"  Failed: {e}")
                return None
    return None


def fetch_schedule(year: int) -> list[dict]:
    """
    Get all regular-season + postseason game stubs for a year.

    Returns one dict per game with: game_pk, date, home/away team ids,
    home/away final scores, venue, status, game_type.
    """
    url = (
        f"https://statsapi.mlb.com/api/v1/schedule"
        f"?sportId=1&startDate={year}-03-01&endDate={year}-11-15"
        f"&hydrate=team,linescore,venue&gameType=R,F,D,L,W"
    )
    data = _http_get_json(url)
    if not data:
        return []

    games = []
    for date_block in data.get("dates", []):
        for g in date_block.get("games", []):
            # Skip games that didn't finish (postponed, in progress, suspended)
            status = (g.get("status") or {}).get("abstractGameState")
            if status != "Final":
                continue

            home_score = (g.get("teams", {}).get("home", {}).get("score"))
            away_score = (g.get("teams", {}).get("away", {}).get("score"))
            if home_score is None or away_score is None:
                continue

            games.append({
                "game_pk": g.get("gamePk"),
                "date": g.get("gameDate", "")[:10],
                "year": year,
                "game_type": g.get("gameType"),  # R=regular, F/D/L/W=playoffs
                "home_team_id": g.get("teams", {}).get("home", {}).get("team", {}).get("id"),
                "away_team_id": g.get("teams", {}).get("away", {}).get("team", {}).get("id"),
                "home_team": g.get("teams", {}).get("home", {}).get("team", {}).get("name"),
                "away_team": g.get("teams", {}).get("away", {}).get("team", {}).get("name"),
                "home_runs": home_score,
                "away_runs": away_score,
                "total_runs": home_score + away_score,
                "home_won": int(home_score > away_score),
                "venue": (g.get("venue") or {}).get("name"),
            })
    return games


def fetch_boxscore(game_pk: int) -> dict | None:
    """
    Pull a single game's boxscore. Caches to disk.

    Returns dict with home/away starters, lineups, catcher_id, plus a full
    pitcher_log per side (pitcher_id, innings_pitched, in order of appearance).

    NOTE: existing cached boxscores from before pitcher_log was added are
    re-parsed if the cached version doesn't have pitcher_log — this means
    we don't have to re-hit the API for already-cached games.
    """
    cache_path = CACHE_DIR / f"{game_pk}.json"

    # Check for cached version. If it exists and has pitcher_log, use it.
    cached = None
    if cache_path.exists():
        try:
            with open(cache_path) as f:
                cached = json.load(f)
            if "home_pitcher_log" in cached and "away_pitcher_log" in cached:
                return cached
        except (json.JSONDecodeError, OSError):
            cached = None
        # Cached but missing pitcher_log — we need to re-fetch from API to
        # re-parse the boxscore (we didn't save the raw JSON in old cache).

    url = f"https://statsapi.mlb.com/api/v1/game/{game_pk}/boxscore"
    data = _http_get_json(url)
    if not data:
        # If API failed but we have any cached version, return it (better than nothing)
        return cached

    out = {"game_pk": game_pk}
    for side in ("home", "away"):
        team_block = data.get("teams", {}).get(side, {})
        players = team_block.get("players", {})

        # Pitchers in order of appearance (the 'pitchers' array preserves order)
        pitcher_ids = team_block.get("pitchers", [])
        out[f"{side}_starter"] = pitcher_ids[0] if pitcher_ids else None

        # Build pitcher_log: list of (pitcher_id, innings_pitched) tuples in
        # order of appearance. innings_pitched is parsed from MLB's "X.Y"
        # format where Y is the number of outs in the partial inning (0/3, 1/3, 2/3).
        pitcher_log = []
        for pid in pitcher_ids:
            pdata = players.get(f"ID{pid}")
            if not pdata:
                continue
            ip_str = (
                pdata.get("stats", {}).get("pitching", {}).get("inningsPitched")
            )
            ip = _parse_innings(ip_str)
            if ip is None:
                continue
            pitcher_log.append({"pitcher_id": pid, "ip": ip})
        out[f"{side}_pitcher_log"] = pitcher_log

        # Starting lineup: batters in batting order. The 'battingOrder'
        # field is a 3-digit string like "100", "200", ..., "900" for
        # starters; "101", "201" etc for substitutes. Starters end in "00".
        starters = []
        for pid_str, pdata in players.items():
            order = pdata.get("battingOrder")
            if order and order.endswith("00"):
                slot = int(order[0])  # 1-9
                player_id = pdata.get("person", {}).get("id")
                if player_id:
                    starters.append((slot, player_id))
        starters.sort()
        out[f"{side}_lineup"] = [pid for _, pid in starters]

        # Starting catcher: position 'C' player who appears in starting lineup
        # (batting order ends in 00). If not found in lineup, fall back to first
        # catcher in the position-by-position breakdown.
        starting_catcher = None
        for pid_str, pdata in players.items():
            position = (pdata.get("position") or {}).get("abbreviation")
            order = pdata.get("battingOrder")
            if position == "C" and order and order.endswith("00"):
                starting_catcher = pdata.get("person", {}).get("id")
                break
        if not starting_catcher:
            # Fallback: any catcher who played
            for pid_str, pdata in players.items():
                position = (pdata.get("position") or {}).get("abbreviation")
                if position == "C":
                    starting_catcher = pdata.get("person", {}).get("id")
                    break
        out[f"{side}_catcher"] = starting_catcher

    # Cache to disk
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(out, f)
    return out


def _parse_innings(ip_str) -> float | None:
    """
    MLB stores innings pitched as 'X.Y' where Y is outs in partial inning
    (0, 1, or 2 — meaning 0/3, 1/3, 2/3 of an inning). Convert to a float.

    e.g. '6.2' (six and 2/3 innings) -> 6.667
    """
    if ip_str is None:
        return None
    try:
        s = str(ip_str)
        if "." in s:
            whole, partial = s.split(".")
            partials = {"0": 0.0, "1": 1.0/3.0, "2": 2.0/3.0}
            return int(whole) + partials.get(partial, 0.0)
        return float(s)
    except (ValueError, TypeError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+", type=int, default=[2024])
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--limit", type=int, default=None,
                        help="Only fetch the first N games (for quick testing)")
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)

    all_games = []

    for year in args.years:
        print(f"\n=== {year} ===")
        print(f"Fetching schedule...")
        schedule = fetch_schedule(year)
        if not schedule:
            print(f"  No games found for {year}")
            continue
        print(f"  Got {len(schedule):,} completed games")

        if args.limit:
            schedule = schedule[:args.limit]
            print(f"  Limiting to first {len(schedule)} for testing")

        print(f"Fetching boxscores ({len(schedule)} calls)...")
        for i, game in enumerate(schedule):
            if i > 0 and i % 100 == 0:
                print(f"  {i}/{len(schedule)} done")

            box = fetch_boxscore(game["game_pk"])
            if not box:
                continue

            # Merge box into game dict
            merged = dict(game)
            merged["home_starter"] = box.get("home_starter")
            merged["away_starter"] = box.get("away_starter")
            merged["home_lineup"] = box.get("home_lineup")
            merged["away_lineup"] = box.get("away_lineup")
            merged["home_catcher"] = box.get("home_catcher")
            merged["away_catcher"] = box.get("away_catcher")
            merged["home_pitcher_log"] = box.get("home_pitcher_log")
            merged["away_pitcher_log"] = box.get("away_pitcher_log")
            all_games.append(merged)

            # Be polite to the API - small sleep on uncached calls
            cache_path = CACHE_DIR / f"{game['game_pk']}.json"
            if not cache_path.stat().st_size if cache_path.exists() else True:
                time.sleep(0.05)

    if not all_games:
        print("\nNo games collected. Check network and try again.")
        sys.exit(1)

    # Filter to games with complete data
    df = pd.DataFrame(all_games)

    # Lineups and pitcher logs stored as JSON strings in the CSV
    for col in ("home_lineup", "away_lineup", "home_pitcher_log", "away_pitcher_log"):
        if col in df.columns:
            df[col] = df[col].apply(lambda x: json.dumps(x) if x else None)

    out_path = args.out_dir / f"games_{'_'.join(str(y) for y in args.years)}.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved {len(df):,} games to {out_path}")

    # Coverage report
    has_lineups = df["home_lineup"].notna() & df["away_lineup"].notna()
    has_starters = df["home_starter"].notna() & df["away_starter"].notna()
    has_catchers = df["home_catcher"].notna() & df["away_catcher"].notna()
    has_pitcher_logs = df.get("home_pitcher_log", pd.Series()).notna() & df.get("away_pitcher_log", pd.Series()).notna()
    print(f"\nCoverage:")
    print(f"  Both lineups present: {has_lineups.sum():,} ({has_lineups.mean():.0%})")
    print(f"  Both starters present: {has_starters.sum():,} ({has_starters.mean():.0%})")
    print(f"  Both catchers present: {has_catchers.sum():,} ({has_catchers.mean():.0%})")
    if "home_pitcher_log" in df.columns:
        print(f"  Both pitcher logs present: {has_pitcher_logs.sum():,} ({has_pitcher_logs.mean():.0%})")
    full = has_lineups & has_starters & has_catchers
    print(f"  Fully usable for backtest: {full.sum():,} ({full.mean():.0%})")


if __name__ == "__main__":
    main()
