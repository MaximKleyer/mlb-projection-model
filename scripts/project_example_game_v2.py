"""
Example: full bullpen-aware game projection with catcher framing.

Demonstrates project_game_v2() — the production projection path with:
  - Multiple pitchers per team (starter + bullpen)
  - Times-through-the-order penalty applied automatically
  - Catcher framing adjustment to K and BB rates

Compare this script's output to project_example_game.py (which uses the
single-pitcher v1 path) — you'll see the totals shift up because the
TTO penalty kicks in for the 2nd and 3rd time the lineup faces each
pitcher.

Usage:
    cd mlb_model/
    python -m scripts.project_example_game_v2
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.game_projector import project_game_v2, find_mismatches


# === Example: Dodgers @ Yankees ===
YANKEES_LINEUP = [
    592450,   # Aaron Judge
    665742,   # Juan Soto
    665487,   # Anthony Rizzo
    683734,   # Trent Grisham
    669707,   # Austin Wells
    607208,   # Anthony Volpe
    640470,   # Jasson Domínguez
    642708,   # Oswaldo Cabrera
    669257,   # Will Smith (placeholder)
]

DODGERS_LINEUP = [
    660271,   # Shohei Ohtani
    605141,   # Mookie Betts
    605131,   # Freddie Freeman
    624413,   # Pete Alonso (placeholder)
    593428,   # Teoscar Hernández
    656555,   # Max Muncy
    645680,   # Tommy Edman
    686668,   # Andy Pages
    607043,   # Enrique Hernández
]

# Pitching staffs: (pitcher_id, innings_long).
# Innings sum to ~9; the LAST pitcher absorbs extras if the game goes long.
YANKEES_PITCHERS = [
    (669373, 6),    # Tarik Skubal — SP, 6 IP
    (623352, 1),    # Josh Hader — setup, 1 IP
    (621242, 1),    # Edwin Díaz — setup, 1 IP
    (661395, 1),    # Jhoan Duran — closer, 1 IP
]

DODGERS_PITCHERS = [
    (694973, 6),    # Paul Skenes — SP, 6 IP
    (671922, 1.5),  # Cade Smith — bridge, 1.5 IP
    (695243, 1.5),  # Mason Miller — closer, 1.5 IP
]

YANKEES_CATCHER = 672275   # Patrick Bailey (elite framer, +4.6 runs/season)
DODGERS_CATCHER = 669257   # Will Smith (placeholder)

VENUE = "Yankee Stadium"
TARGET_YEAR = 2026


def main():
    print("\n" + "=" * 70)
    print(f"  GAME PROJECTION (V2): Dodgers @ Yankees ({VENUE}, {TARGET_YEAR})")
    print(f"  Features: bullpen modeling + TTO penalty + catcher framing")
    print("=" * 70 + "\n")

    result = project_game_v2(
        home_lineup_ids=YANKEES_LINEUP,
        away_lineup_ids=DODGERS_LINEUP,
        home_pitchers=YANKEES_PITCHERS,
        away_pitchers=DODGERS_PITCHERS,
        home_catcher_id=YANKEES_CATCHER,
        away_catcher_id=DODGERS_CATCHER,
        venue=VENUE,
        target_year=TARGET_YEAR,
        n_sims=10000,
    )

    print(f"  Park factor: {result['park']['park_factor']:.0f} "
          f"(HR={result['park']['hr']:.0f}, R={result['park']['r']:.0f})")
    yk_fr = result['home_catcher_framing_per_pitch']
    dg_fr = result['away_catcher_framing_per_pitch']
    print(f"  Yankees catcher framing: "
          f"{yk_fr*1000:+.2f} runs/1000 pitches" if yk_fr is not None else
          "  Yankees catcher: no framing data")
    print(f"  Dodgers catcher framing: "
          f"{dg_fr*1000:+.2f} runs/1000 pitches" if dg_fr is not None else
          "  Dodgers catcher: no framing data")
    print()

    print(f"  Yankees (home) win prob: {result['home_win_prob']:.1%}")
    print(f"  Dodgers (away) win prob: {result['away_win_prob']:.1%}\n")

    print(f"  Expected score:  Yankees {result['expected_home_runs']:.2f}"
          f" – Dodgers {result['expected_away_runs']:.2f}")
    print(f"  Expected total runs: {result['expected_total']:.2f}")
    print(f"  Total runs distribution:")
    print(f"    p10: {result['total_p10']:.0f}    p50: {result['total_p50']:.0f}"
          f"    p90: {result['total_p90']:.0f}\n")

    # Mismatch analysis vs the Yankees starter
    print("=" * 70)
    print(f"  MISMATCH ANALYSIS: Dodgers vs Skubal (Yankees SP)")
    print("=" * 70 + "\n")

    mismatches = find_mismatches(
        pitcher_id=YANKEES_PITCHERS[0][0],
        lineup_ids=DODGERS_LINEUP,
        target_year=TARGET_YEAR,
        venue=VENUE,
    )
    print(mismatches.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print()


if __name__ == "__main__":
    main()
