"""
Pull player handedness (bats L/R/S, throws L/R) into a player_bio.csv
lookup table.

Source: MLB Stats API (statsapi.mlb.com). Free, no key required.

Strategy: collect all unique player_ids from batters.csv and pitchers.csv,
then for each one hit the MLB API's /people endpoint. The API supports
batched lookups (up to 100 ids per call) so this is fast — ~25 batch
requests for ~2,500 players.

The model uses the resulting bats/throws lookup to apply L/R splits
correctly (e.g., switch hitters get the platoon advantage).

Run:
    python scripts/fetch_player_bio.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent.parent / "data"
API_URL = "https://statsapi.mlb.com/api/v1/people"
BATCH_SIZE = 100  # MLB API limit per call


def fetch_batch(player_ids: list[int], retries: int = 3) -> list[dict]:
    """Hit /people with a comma-separated batch of player_ids. Returns list of person dicts."""
    import urllib.request
    import urllib.error
    import json

    ids_str = ",".join(str(i) for i in player_ids)
    url = f"{API_URL}?personIds={ids_str}&hydrate=currentTeam"

    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=15) as resp:
                data = json.loads(resp.read().decode())
                return data.get("people", [])
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
            if attempt < retries - 1:
                wait = 2 * (attempt + 1)
                print(f"  Batch failed (attempt {attempt+1}): {e}. Retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"  Batch FAILED after {retries} attempts: {e}")
                return []
    return []


def main():
    # 1. Collect all player_ids we care about
    print("Collecting player_ids from batters.csv and pitchers.csv...")
    ids = set()
    for fname in ("batters.csv", "pitchers.csv"):
        path = DATA_DIR / fname
        if not path.exists():
            print(f"  WARNING: {path} not found, skipping")
            continue
        df = pd.read_csv(path, usecols=["player_id"])
        ids.update(df["player_id"].dropna().astype(int).tolist())

    if not ids:
        print("No player IDs found. Did you pull batters.csv and pitchers.csv?")
        sys.exit(1)

    ids = sorted(ids)
    print(f"  {len(ids):,} unique player_ids to look up")

    # 2. Batch through the MLB Stats API
    print(f"\nFetching from MLB Stats API in batches of {BATCH_SIZE}...")
    all_people = []
    for i in range(0, len(ids), BATCH_SIZE):
        batch = ids[i:i + BATCH_SIZE]
        people = fetch_batch(batch)
        all_people.extend(people)
        print(f"  Batch {i // BATCH_SIZE + 1}/{(len(ids) + BATCH_SIZE - 1) // BATCH_SIZE}: "
              f"got {len(people)}/{len(batch)} players")
        # Be polite to the API
        time.sleep(0.2)

    # 3. Extract the fields we want
    rows = []
    for person in all_people:
        pid = person.get("id")
        if pid is None:
            continue
        # bats/throws are nested dicts: {'code': 'R', 'description': 'Right'}
        bats = (person.get("batSide") or {}).get("code")
        throws = (person.get("pitchHand") or {}).get("code")
        name = person.get("fullName", "")
        # Build last,first format to match the rest of the data
        if "," not in name and " " in name:
            parts = name.split(" ", 1)
            name = f"{parts[1]}, {parts[0]}" if len(parts) == 2 else name
        rows.append({
            "player_id": pid,
            "name": name,
            "bats": bats,
            "throws": throws,
        })

    bio = pd.DataFrame(rows)
    if len(bio) == 0:
        print("No bio data returned. Check network and try again.")
        sys.exit(1)

    bio = bio.drop_duplicates(subset=["player_id"], keep="first")

    # 4. Save and report
    out = DATA_DIR / "player_bio.csv"
    bio.to_csv(out, index=False)
    print(f"\nSaved {len(bio):,} rows to {out}")

    # Coverage report
    missing_bats = bio["bats"].isna().sum()
    missing_throws = bio["throws"].isna().sum()
    print(f"\nCoverage:")
    print(f"  Have bats: {len(bio) - missing_bats:,} ({(len(bio) - missing_bats) / len(bio):.0%})")
    print(f"  Have throws: {len(bio) - missing_throws:,} ({(len(bio) - missing_throws) / len(bio):.0%})")
    print(f"\nBats distribution: {dict(bio['bats'].value_counts(dropna=False))}")
    print(f"Throws distribution: {dict(bio['throws'].value_counts(dropna=False))}")

    if len(bio) < len(ids) * 0.95:
        print(f"\n  NOTE: Only got {len(bio)}/{len(ids)} players. Some IDs may be retired/inactive.")


if __name__ == "__main__":
    main()
