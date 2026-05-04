"""
Fetch today's MLB schedule and lineup data from MLB Stats API.

Provides three functions:
  - get_today_schedule(date): list of game stubs with game_pk + venue + teams
  - get_game_lineups(game_pk): home/away lineups, starters, catchers
  - fetch_today_predictions_input(date): combines both into the structure
    that predict_today.py needs to call project_game_v2

Lineup confirmation timing:
  - Probable starters: typically known by morning, ~12 hours before first pitch
  - Confirmed lineups: posted ~3-4 hours before first pitch
  - Before lineups are posted, this returns None for that game's lineup so
    predict_today.py can either skip it or use a fallback.

This module is a runtime dependency for predict_today.py and score_yesterday.py.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from datetime import date as date_cls
from datetime import datetime


def _http_get_json(url: str, retries: int = 3, timeout: int = 15) -> dict | None:
    """GET a JSON URL with retries. Returns None on persistent failure."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
            else:
                print(f"  HTTP failed after {retries} attempts: {e}")
                return None
    return None


# MLB Stats API uses internal team codes that differ from the conventional
# abbreviations everyone (ESPN, Vegas, fans) recognize. Map by team_id so
# we get the version humans expect.
_TEAM_ABBREV_BY_ID = {
    108: "LAA", 109: "ARI", 110: "BAL", 111: "BOS", 112: "CHC",
    113: "CIN", 114: "CLE", 115: "COL", 116: "DET", 117: "HOU",
    118: "KC",  119: "LAD", 120: "WSH", 121: "NYM", 133: "OAK",
    134: "PIT", 135: "SD",  136: "SEA", 137: "SF",  138: "STL",
    139: "TB",  140: "TEX", 141: "TOR", 142: "MIN", 143: "PHI",
    144: "ATL", 145: "CWS", 146: "MIA", 147: "NYY", 158: "MIL",
}


def _resolve_abbrev(team_id: int | None, fallback: str | None) -> str | None:
    """Pick the human-conventional abbreviation, falling back to API value."""
    if team_id and team_id in _TEAM_ABBREV_BY_ID:
        return _TEAM_ABBREV_BY_ID[team_id]
    return fallback


def get_today_schedule(date: str | None = None) -> list[dict]:
    """
    Get today's (or specified date's) MLB schedule.

    date: 'YYYY-MM-DD' string. Defaults to today (system clock).

    Returns list of dicts with: game_pk, date, game_time, venue,
    home/away team info, home/away probable starters (None if not yet posted),
    game_status (Scheduled / In Progress / Final).
    """
    if date is None:
        date = date_cls.today().isoformat()

    url = (
        f"https://statsapi.mlb.com/api/v1/schedule"
        f"?sportId=1&date={date}"
        f"&hydrate=team,probablePitcher,linescore,venue,game(content(summary))"
    )
    data = _http_get_json(url)
    if not data:
        return []

    games = []
    for date_block in data.get("dates", []):
        for g in date_block.get("games", []):
            home_team = g.get("teams", {}).get("home", {})
            away_team = g.get("teams", {}).get("away", {})
            game_status = (g.get("status") or {}).get("detailedState", "Unknown")
            home_pp = (home_team.get("probablePitcher") or {})
            away_pp = (away_team.get("probablePitcher") or {})

            games.append({
                "game_pk": g.get("gamePk"),
                "date": g.get("gameDate", "")[:10],
                "game_time": g.get("gameDate", ""),  # full ISO timestamp
                "game_status": game_status,
                "home_team_id": home_team.get("team", {}).get("id"),
                "away_team_id": away_team.get("team", {}).get("id"),
                "home_team": home_team.get("team", {}).get("name"),
                "away_team": away_team.get("team", {}).get("name"),
                "home_team_abbrev": _resolve_abbrev(
                    home_team.get("team", {}).get("id"),
                    home_team.get("team", {}).get("abbreviation")
                    or home_team.get("team", {}).get("teamCode"),
                ),
                "away_team_abbrev": _resolve_abbrev(
                    away_team.get("team", {}).get("id"),
                    away_team.get("team", {}).get("abbreviation")
                    or away_team.get("team", {}).get("teamCode"),
                ),
                "venue": (g.get("venue") or {}).get("name"),
                "home_starter_id": home_pp.get("id"),
                "home_starter_name": home_pp.get("fullName"),
                "away_starter_id": away_pp.get("id"),
                "away_starter_name": away_pp.get("fullName"),
            })
    return games


def get_game_lineups(game_pk: int) -> dict | None:
    """
    Pull lineups + catcher for a single game.

    Returns dict with home_lineup, away_lineup, home_catcher, away_catcher,
    or None if the game data is unavailable. Lineups will be empty lists
    if not yet confirmed.

    Logic mirrors fetch_games.py's fetch_boxscore() — same MLB API endpoint.
    """
    url = f"https://statsapi.mlb.com/api/v1/game/{game_pk}/boxscore"
    data = _http_get_json(url)
    if not data:
        return None

    out = {"game_pk": game_pk}
    for side in ("home", "away"):
        team_block = data.get("teams", {}).get(side, {})
        players = team_block.get("players", {})

        # Starting lineup: batters whose battingOrder ends in "00"
        starters = []
        for pid_str, pdata in players.items():
            order = pdata.get("battingOrder")
            if order and order.endswith("00"):
                slot = int(order[0])
                player_id = pdata.get("person", {}).get("id")
                if player_id:
                    starters.append((slot, player_id))
        starters.sort()
        out[f"{side}_lineup"] = [pid for _, pid in starters]

        # Starting catcher
        starting_catcher = None
        for pid_str, pdata in players.items():
            position = (pdata.get("position") or {}).get("abbreviation")
            order = pdata.get("battingOrder")
            if position == "C" and order and order.endswith("00"):
                starting_catcher = pdata.get("person", {}).get("id")
                break
        if not starting_catcher:
            for pid_str, pdata in players.items():
                position = (pdata.get("position") or {}).get("abbreviation")
                if position == "C":
                    starting_catcher = pdata.get("person", {}).get("id")
                    break
        out[f"{side}_catcher"] = starting_catcher

    return out


def fetch_today_predictions_input(date: str | None = None,
                                   include_unconfirmed: bool = True) -> list[dict]:
    """
    One-stop call: returns a list of game-prediction inputs for today.

    For each game on the schedule, hits the boxscore endpoint to grab
    lineups. If lineups aren't confirmed yet:
      - include_unconfirmed=True (default): returns the game with empty lineups
        so the caller can decide what to do (fallback, skip, etc.)
      - include_unconfirmed=False: skips the game entirely

    Each returned dict has the fields predict_today.py needs:
      game_pk, date, game_time, venue, home/away team info,
      home/away starter, home/away lineup (list of 9 ids or empty),
      home/away catcher, game_status, lineups_confirmed (bool)
    """
    schedule = get_today_schedule(date)
    if not schedule:
        return []

    out = []
    for game in schedule:
        if game["game_pk"] is None:
            continue

        lineups = get_game_lineups(game["game_pk"])
        if lineups is None:
            game["home_lineup"] = []
            game["away_lineup"] = []
            game["home_catcher"] = None
            game["away_catcher"] = None
            game["lineups_confirmed"] = False
        else:
            game["home_lineup"] = lineups.get("home_lineup", [])
            game["away_lineup"] = lineups.get("away_lineup", [])
            game["home_catcher"] = lineups.get("home_catcher")
            game["away_catcher"] = lineups.get("away_catcher")
            game["lineups_confirmed"] = (
                len(game["home_lineup"]) == 9 and len(game["away_lineup"]) == 9
            )

        if not include_unconfirmed and not game["lineups_confirmed"]:
            continue

        # Be polite to the API
        time.sleep(0.05)
        out.append(game)

    return out
