"""
Example: project a single game.

Demonstrates the full pipeline end-to-end. Edit the player_ids below
to project any matchup. Player IDs come from MLBAM (you can look them up
on Baseball Savant URLs — e.g. baseballsavant.mlb.com/savant-player/660271
shows Shohei Ohtani's MLBAM ID 660271).

Usage:
    cd mlb_model/
    python -m scripts.project_example_game
"""

import sys
from pathlib import Path
import numpy as np

# Add parent dir to path so we can import src
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.game_projector import project_game, find_mismatches


# === Example: Yankees vs. Dodgers at Yankee Stadium ===
# 9-batter lineups (MLBAM player_ids). Edit these to whatever you want.
YANKEES_LINEUP = [
    519317,  # Aaron Judge
    683734,  # Trent Grisham (placeholder — adjust)
    607208,  # Anthony Volpe
    640470,  # Jasson Domínguez
    665742,  # Jose Trevino (placeholder)
    669707,  # Austin Wells
    665487,  # Anthony Rizzo
    642708,  # Oswaldo Cabrera
    683734,  # placeholder repeat
]

DODGERS_LINEUP = [
    660271,  # Shohei Ohtani
    605141,  # Mookie Betts
    605131,  # Freddie Freeman
    624413,  # Will Smith
    593428,  # Teoscar Hernández
    656555,  # Max Muncy
    645680,  # Tommy Edman
    686668,  # Andy Pages
    607043,  # Enrique Hernández
]

YANKEES_SP = 622663  # Carlos Rodón
DODGERS_SP = 477132  # Clayton Kershaw (placeholder)

VENUE = "Yankee Stadium"
TARGET_YEAR = 2026


def main():
    print(f"\n{'='*70}")
    print(f"  GAME PROJECTION: Dodgers @ Yankees ({VENUE}, {TARGET_YEAR})")
    print(f"{'='*70}\n")

    result = project_game(
        home_lineup_ids=YANKEES_LINEUP,
        away_lineup_ids=DODGERS_LINEUP,
        home_pitcher_id=YANKEES_SP,
        away_pitcher_id=DODGERS_SP,
        venue=VENUE,
        target_year=TARGET_YEAR,
        n_sims=10000,
    )

    print(f"  Park factor: {result['park']['park_factor']:.0f} "
          f"(HR={result['park']['hr']:.0f}, R={result['park']['r']:.0f})\n")

    print(f"  Yankees (home) win prob:  {result['home_win_prob']:.1%}")
    print(f"  Dodgers (away) win prob:  {result['away_win_prob']:.1%}\n")

    print(f"  Expected score:  Yankees {result['expected_home_runs']:.2f}"
          f" – Dodgers {result['expected_away_runs']:.2f}")
    print(f"  Expected total runs: {result['expected_total']:.2f}")
    print(f"  Total runs distribution:")
    print(f"    p10: {result['total_p10']:.0f}    p50: {result['total_p50']:.0f}"
          f"    p90: {result['total_p90']:.0f}\n")

    # Mismatch analysis: which batters get the best matchup vs Yankees SP?
    print(f"{'='*70}")
    print(f"  MISMATCH ANALYSIS: Dodgers vs {YANKEES_SP}")
    print(f"{'='*70}\n")

    mismatches = find_mismatches(
        pitcher_id=YANKEES_SP,
        lineup_ids=DODGERS_LINEUP,
        target_year=TARGET_YEAR,
        venue=VENUE,
    )
    print(mismatches.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
