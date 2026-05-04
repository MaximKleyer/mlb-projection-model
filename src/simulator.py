"""
Game simulator — plate appearance Monte Carlo.

Architecture:
    - simulate_pa(): one PA → outcome (K, BB, HBP, HR, 1B, 2B, 3B, OUT_BIP)
    - simulate_inning(): walks through 27-out base-out state machine
    - simulate_game(): full game, top/bottom each inning, lineup rotation
      now supports a list of pitchers per team and a TTO-aware lookup
    - run_game_simulation(): wrapper that runs N sims and returns summary stats

Bullpen handling:
    Each team passes a `pitcher_segments` list of (pitcher_dist_fn, innings_long)
    pairs. `pitcher_dist_fn(batter_idx, tto)` returns the PA outcome distribution
    for that batter facing the current pitcher at the current TTO. Internally this
    is a precomputed lookup so it's fast.

    For backward compatibility, simulate_game() accepts either:
      • lineup_pa_dists (list of 9 dicts) — single pitcher, no TTO
      • dist_fn (callable) — full bullpen + TTO support

Times through the order:
    For each batter, track how many times they've come up against the current
    pitcher. When the pitcher changes, the count resets for the new pitcher.
    The PA outcome distribution is recomputed (or looked up) for the right TTO.
"""

import numpy as np
import pandas as pd

from .matchup import project_pa_outcome, project_pa_outcome_arsenal


# Outcome enum
OUTCOMES = ["K", "BB", "HBP", "HR", "1B", "2B", "3B", "OUT_BIP"]


def simulate_pa(
    pa_outcome_dist: dict,
    rng: np.random.Generator,
) -> str:
    """Sample one PA outcome from the distribution dict."""
    keys = list(pa_outcome_dist.keys())
    probs = np.array([pa_outcome_dist[k] for k in keys])
    probs = probs / probs.sum()
    idx = rng.choice(len(keys), p=probs)
    return keys[idx]


def advance_runners(
    bases: list, outcome: str, rng: np.random.Generator
) -> tuple[list, int]:
    """
    Advance baserunners given a PA outcome.

    bases: list of 3 elements [1B, 2B, 3B]. None means empty,
           a value (we use a player_id or just 1) means occupied.
    outcome: PA result string.

    Returns (new_bases, runs_scored).
    """
    runs = 0
    new_bases = list(bases)

    if outcome == "HR":
        # All runners + batter score
        runs = sum(1 for b in bases if b is not None) + 1
        new_bases = [None, None, None]

    elif outcome == "3B":
        # All runners score, batter to 3B
        runs = sum(1 for b in bases if b is not None)
        new_bases = [None, None, 1]

    elif outcome == "2B":
        # Runners on 2B and 3B score; runner on 1B scores 50% of the time
        runs = (1 if bases[2] else 0) + (1 if bases[1] else 0)
        if bases[0] is not None and rng.random() < 0.45:
            runs += 1
            new_bases = [None, 1, None]
        elif bases[0] is not None:
            new_bases = [None, 1, 1]  # held at 3B
        else:
            new_bases = [None, 1, None]

    elif outcome == "1B":
        # Runner on 3B scores; runner on 2B scores 60%; runner on 1B → 2B
        runs = 1 if bases[2] else 0
        new_2b_filled = False
        new_3b = None
        if bases[1] is not None:
            if rng.random() < 0.60:
                runs += 1
            else:
                new_3b = 1
        if bases[0] is not None:
            if not new_2b_filled:
                new_2b = 1
            else:
                new_2b = bases[0]  # forced to 3B
        new_bases = [1, 1 if bases[0] is not None else None, new_3b]

    elif outcome in ("BB", "HBP"):
        # Force only — runner advances if forced
        if bases[0] is None:
            new_bases = [1, bases[1], bases[2]]
        elif bases[1] is None:
            new_bases = [1, bases[0], bases[2]]
        elif bases[2] is None:
            new_bases = [1, bases[0], bases[1]]
        else:
            # Bases loaded → run scores
            runs = 1
            new_bases = [1, bases[0], bases[1]]

    elif outcome in ("K", "OUT_BIP"):
        # No advancement (simplification — real outs sometimes advance runners
        # via fielder's choice / sac fly. v2 enhancement.)
        new_bases = list(bases)

    return new_bases, runs


def _pitcher_segment_for_inning(segments: list[tuple], inning: int) -> int:
    """Return index of which pitcher is in for the given inning (1-indexed inning)."""
    cumulative = 0
    for i, (_, ip) in enumerate(segments):
        cumulative += ip
        if inning <= cumulative:
            return i
    # If we run past the segments (extra innings), the last pitcher stays in
    return len(segments) - 1


def simulate_inning_v2(
    pitcher_segments: list[tuple],
    starting_batter_idx: int,
    inning: int,
    pa_counts_per_pitcher: dict,
    rng: np.random.Generator,
) -> tuple[int, int, dict]:
    """
    Simulate one half-inning with bullpen + TTO awareness.

    pitcher_segments: list of (dist_fn, innings) pairs. dist_fn is a
        callable: dist_fn(batter_idx, tto) -> outcome dict.
    starting_batter_idx: which batter (0-8) leads off this inning.
    inning: current inning number (1-9+) — used to pick the pitcher.
    pa_counts_per_pitcher: dict mapping (pitcher_idx, batter_idx) -> count.
        Mutated in-place to track TTO across innings.

    Returns (runs_scored, next_batter_idx, updated_pa_counts).
    """
    bases = [None, None, None]
    outs = 0
    runs = 0
    batter_idx = starting_batter_idx

    while outs < 3:
        # Determine which pitcher is in (could change mid-inning if usage
        # crosses a boundary at the start of the inning)
        pitcher_idx = _pitcher_segment_for_inning(pitcher_segments, inning)
        dist_fn, _ = pitcher_segments[pitcher_idx]

        # TTO for this batter against the current pitcher
        key = (pitcher_idx, batter_idx)
        tto = pa_counts_per_pitcher.get(key, 0) + 1
        pa_counts_per_pitcher[key] = tto

        outcome_dist = dist_fn(batter_idx, tto)
        outcome = simulate_pa(outcome_dist, rng)

        if outcome in ("K", "OUT_BIP"):
            outs += 1
            bases, _ = advance_runners(bases, outcome, rng)
        else:
            bases, scored = advance_runners(bases, outcome, rng)
            runs += scored

        batter_idx = (batter_idx + 1) % 9

    return runs, batter_idx, pa_counts_per_pitcher


# === Backward-compat wrapper: single pitcher, no TTO ===
def simulate_inning(
    lineup_pa_dists: list[dict],
    starting_batter_idx: int,
    rng: np.random.Generator,
) -> tuple[int, int]:
    """Legacy single-pitcher inning simulator. Kept for backward compatibility."""
    bases = [None, None, None]
    outs = 0
    runs = 0
    batter_idx = starting_batter_idx

    while outs < 3:
        outcome = simulate_pa(lineup_pa_dists[batter_idx], rng)
        if outcome in ("K", "OUT_BIP"):
            outs += 1
            bases, _ = advance_runners(bases, outcome, rng)
        else:
            bases, scored = advance_runners(bases, outcome, rng)
            runs += scored
        batter_idx = (batter_idx + 1) % 9

    return runs, batter_idx


def simulate_game(
    home_lineup_dists=None,
    away_lineup_dists=None,
    rng: np.random.Generator | None = None,
    extra_innings: bool = True,
    home_pitcher_segments: list[tuple] | None = None,
    away_pitcher_segments: list[tuple] | None = None,
) -> dict:
    """
    Simulate one full game.

    Two API modes:

    LEGACY (single pitcher per team, no TTO):
        simulate_game(home_lineup_dists, away_lineup_dists, rng)
        where each lineup_dists is a list of 9 outcome dicts.

    BULLPEN + TTO:
        simulate_game(rng=rng,
            home_pitcher_segments=[(dist_fn, innings), ...],
            away_pitcher_segments=[(dist_fn, innings), ...],
        )
        where dist_fn(batter_idx, tto) -> outcome_dict.
        Innings sum to ~9 for a full game; the last segment extends if needed.
    """
    if rng is None:
        rng = np.random.default_rng()

    use_bullpen = (home_pitcher_segments is not None and away_pitcher_segments is not None)

    home_runs = 0
    away_runs = 0
    home_idx = 0
    away_idx = 0

    # TTO trackers — persist across innings within a game
    home_pa_counts = {}  # (pitcher_idx, batter_idx) -> times faced
    away_pa_counts = {}

    for inning in range(1, 10):
        # Top of inning — away bats (home pitchers face away batters)
        if use_bullpen:
            runs, away_idx, home_pa_counts = simulate_inning_v2(
                home_pitcher_segments, away_idx, inning, home_pa_counts, rng
            )
        else:
            runs, away_idx = simulate_inning(away_lineup_dists, away_idx, rng)
        away_runs += runs

        # Bottom of inning — home bats; skip 9th if home leads
        if inning == 9 and home_runs > away_runs:
            break
        if use_bullpen:
            runs, home_idx, away_pa_counts = simulate_inning_v2(
                away_pitcher_segments, home_idx, inning, away_pa_counts, rng
            )
        else:
            runs, home_idx = simulate_inning(home_lineup_dists, home_idx, rng)
        home_runs += runs

    # Extra innings — runs until tie broken
    inning = 10
    while extra_innings and home_runs == away_runs and inning < 18:
        if use_bullpen:
            runs, away_idx, home_pa_counts = simulate_inning_v2(
                home_pitcher_segments, away_idx, inning, home_pa_counts, rng
            )
            away_runs += runs
            runs, home_idx, away_pa_counts = simulate_inning_v2(
                away_pitcher_segments, home_idx, inning, away_pa_counts, rng
            )
            home_runs += runs
        else:
            runs, away_idx = simulate_inning(away_lineup_dists, away_idx, rng)
            away_runs += runs
            runs, home_idx = simulate_inning(home_lineup_dists, home_idx, rng)
            home_runs += runs
        inning += 1

    return {
        "home_runs": home_runs,
        "away_runs": away_runs,
        "home_won": home_runs > away_runs,
        "total_runs": home_runs + away_runs,
        "innings": inning - 1,
    }


def run_game_simulation(
    home_lineup_dists=None,
    away_lineup_dists=None,
    n_sims: int = 10000,
    seed: int | None = 42,
    home_pitcher_segments: list[tuple] | None = None,
    away_pitcher_segments: list[tuple] | None = None,
) -> dict:
    """
    Run N Monte Carlo simulations and return summary stats.

    Either pass legacy single-pitcher lineup dists OR bullpen segments.
    """
    rng = np.random.default_rng(seed)
    home_runs = np.zeros(n_sims, dtype=int)
    away_runs = np.zeros(n_sims, dtype=int)
    home_wins = 0

    for i in range(n_sims):
        result = simulate_game(
            home_lineup_dists=home_lineup_dists,
            away_lineup_dists=away_lineup_dists,
            rng=rng,
            home_pitcher_segments=home_pitcher_segments,
            away_pitcher_segments=away_pitcher_segments,
        )
        home_runs[i] = result["home_runs"]
        away_runs[i] = result["away_runs"]
        if result["home_won"]:
            home_wins += 1

    total = home_runs + away_runs

    return {
        "home_win_prob": home_wins / n_sims,
        "away_win_prob": 1 - home_wins / n_sims,
        "expected_home_runs": float(home_runs.mean()),
        "expected_away_runs": float(away_runs.mean()),
        "expected_total": float(total.mean()),
        "total_p10": float(np.percentile(total, 10)),
        "total_p25": float(np.percentile(total, 25)),
        "total_p50": float(np.percentile(total, 50)),
        "total_p75": float(np.percentile(total, 75)),
        "total_p90": float(np.percentile(total, 90)),
        "home_runs_dist": home_runs,
        "away_runs_dist": away_runs,
        "n_sims": n_sims,
    }
