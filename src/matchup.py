"""
Pitcher-vs-batter matchup engine.

Given a projected batter and projected pitcher, return a probability
distribution over plate appearance outcomes:
    K, BB, HBP, HR, 1B, 2B, 3B, OUT_BIP

The core method is Bill James' Log5 (odds-ratio) formula. For any rate
event, given:
    p_b = batter's true rate
    p_p = pitcher's true rate (allowed)
    p_l = league rate
the matchup-adjusted rate is:
    p_match = (p_b * p_p / p_l) /
              (p_b * p_p / p_l + (1 - p_b)(1 - p_p)/(1 - p_l))

This is the standard method used by every public projection system.
It's symmetric (a great batter against a great pitcher reverts toward
league average) and well-calibrated empirically.

Outcomes are computed sequentially:
  1. K rate via log5
  2. BB rate via log5 (conditional on no K)
  3. HBP rate (small, mostly from batter)
  4. For balls in play (everything else):
     - HR rate via log5
     - Hit-on-non-HR rate (BABIP) via log5
     - Distribute hits to 1B/2B/3B by batter spray + park
"""

from __future__ import annotations

import numpy as np

# Same league baselines as projection.py — duplicated to keep this module
# self-contained. In production, import from a shared constants module.
LEAGUE = {
    "k_rate": 0.225,
    "bb_rate": 0.085,
    "hbp_rate": 0.011,
    "hr_per_pa": 0.030,
    "babip": 0.295,
    "double_share": 0.21,  # fraction of non-HR hits that are 2B
    "triple_share": 0.018,  # fraction of non-HR hits that are 3B
}


def log5(p_batter: float, p_pitcher: float, p_league: float) -> float:
    """
    Bill James Log5: combine a batter rate and a pitcher rate (allowed)
    into the matchup-adjusted rate, given the league baseline.

    All inputs in [0, 1]. Returns the matchup probability in [0, 1].
    """
    # Defensive clipping to avoid div-by-zero
    p_batter = max(min(p_batter, 0.999), 0.001)
    p_pitcher = max(min(p_pitcher, 0.999), 0.001)
    p_league = max(min(p_league, 0.999), 0.001)

    num = (p_batter * p_pitcher) / p_league
    den = num + ((1 - p_batter) * (1 - p_pitcher)) / (1 - p_league)
    return num / den


def apply_framing_adjustment(
    p_k: float,
    p_bb: float,
    framing_runs_per_pitch: float,
    tto: int = 1,
) -> tuple[float, float]:
    """
    Apply catcher framing adjustment to K and BB rates.

    Framing changes the called-strike rate on borderline pitches.
    Elite framers (~+15 runs/season) add ~0.7pp to called strike rate,
    which shifts K rate up by roughly 0.5pp and BB rate down by ~0.3pp.
    Poor framers (~−15 runs/season) do the opposite.

    framing_runs_per_pitch: framing_runs / pitches caught.
        Typical range: -0.002 (poor) to +0.002 (elite).
        Computed from catcher_framing.csv: framing_runs / pitches.

    tto: times through the order. Doesn't affect framing directly here;
         passed through for any future TTO-aware framing models.
    """
    if framing_runs_per_pitch is None or np.isnan(framing_runs_per_pitch):
        return p_k, p_bb

    # Convert framing impact to a K/BB multiplier.
    # Empirical scaling: framing_per_pitch of +0.002 (elite catcher)
    #   → K rate × 1.04, BB rate × 0.96
    # framing_per_pitch of -0.002 (poor)
    #   → K rate × 0.96, BB rate × 1.04
    k_multiplier = 1.0 + (framing_runs_per_pitch * 20.0)
    bb_multiplier = 1.0 - (framing_runs_per_pitch * 20.0)

    # Sanity caps: framing should never swing K/BB by more than ~10%
    k_multiplier = max(0.90, min(1.10, k_multiplier))
    bb_multiplier = max(0.90, min(1.10, bb_multiplier))

    p_k_adj = min(0.6, p_k * k_multiplier)
    p_bb_adj = min(0.4, p_bb * bb_multiplier)
    return p_k_adj, p_bb_adj


def apply_tto_penalty(outcome_dist: dict, tto: int) -> dict:
    """
    Apply the times-through-the-order penalty.

    Empirically, when a pitcher faces the same batter:
      - 1st TTO: baseline
      - 2nd TTO: ~5% boost to offense (more familiarity)
      - 3rd TTO: ~15-20% boost (the famous TTO penalty)
      - 4th+ TTO: ~25%+ boost (rare in modern baseball)

    The boost flows through HR, hit rate, and BB rate. K rate slightly
    declines as the batter sees the pitcher's pitches more.
    """
    if tto <= 1:
        return outcome_dist

    # TTO multipliers — applied to offensive outcomes
    if tto == 2:
        offense_mult = 1.05
        k_mult = 0.98
    elif tto == 3:
        offense_mult = 1.18
        k_mult = 0.92
    else:  # 4th+ TTO
        offense_mult = 1.27
        k_mult = 0.88

    adjusted = dict(outcome_dist)
    for key in ("HR", "1B", "2B", "3B", "BB", "HBP"):
        if key in adjusted:
            adjusted[key] *= offense_mult
    if "K" in adjusted:
        adjusted["K"] *= k_mult

    # Renormalize
    total = sum(adjusted.values())
    if total > 0:
        adjusted = {k: v / total for k, v in adjusted.items()}
    return adjusted


def project_pa_outcome(
    batter_proj: dict,
    pitcher_proj: dict,
    park_factor: dict | None = None,
    catcher_framing_per_pitch: float | None = None,
    tto: int = 1,
) -> dict:
    """
    Combine a batter and pitcher projection into a PA outcome distribution.

    batter_proj: dict from projection.project_batter() — needs
                 k_percent, bb_percent, xwoba, barrel_batted_rate, babip,
                 plus spray (pull/oppo/etc).
    pitcher_proj: dict from projection.project_pitcher().
    park_factor: optional dict with multipliers for hr/r/h. If None,
                 neutral (1.0 everywhere).
    catcher_framing_per_pitch: optional framing runs per pitch caught
                 (from catcher_framing.csv). Adjusts K/BB rates.
    tto: times through the order (1, 2, 3, 4+). Adjusts the final
         distribution by the TTO penalty curve.

    Returns:
        dict with keys K, BB, HBP, HR, 1B, 2B, 3B, OUT_BIP
        Sums to 1.0.
    """
    if park_factor is None:
        park_factor = {"hr": 1.0, "h": 1.0, "r": 1.0}

    # === Step 1: K rate ===
    k_b = _pct_to_rate(batter_proj.get("k_percent", LEAGUE["k_rate"] * 100))
    k_p = _pct_to_rate(pitcher_proj.get("k_percent", LEAGUE["k_rate"] * 100))
    p_k = log5(k_b, k_p, LEAGUE["k_rate"])

    # === Step 2: BB rate (conditional on no K) ===
    bb_b = _pct_to_rate(batter_proj.get("bb_percent", LEAGUE["bb_rate"] * 100))
    bb_p = _pct_to_rate(pitcher_proj.get("bb_percent", LEAGUE["bb_rate"] * 100))
    p_bb = log5(bb_b, bb_p, LEAGUE["bb_rate"])

    # === Step 2b: Apply catcher framing to K/BB ===
    p_k, p_bb = apply_framing_adjustment(p_k, p_bb, catcher_framing_per_pitch, tto)

    # === Step 3: HBP rate (small, batter-dominated) ===
    p_hbp = LEAGUE["hbp_rate"]  # could refine with batter-specific HBP/PA

    # Total non-BIP probability
    p_non_bip = p_k + p_bb + p_hbp
    p_bip = max(0.0, 1.0 - p_non_bip)

    # === Step 4: HR rate (per PA, gets reapplied to BIP space) ===
    # Approximate batter HR/PA from barrel rate (barrels are ~50% HRs roughly)
    # and pitcher HR/PA from xwoba on contact + park.
    hr_b = _estimate_hr_per_pa(batter_proj)
    hr_p = _estimate_hr_per_pa(pitcher_proj, is_pitcher=True)
    p_hr_pa = log5(hr_b, hr_p, LEAGUE["hr_per_pa"])
    p_hr_pa *= park_factor.get("hr", 100) / 100.0  # park HR factor
    # Cap at p_bip (HR must be a BIP)
    p_hr = min(p_hr_pa, p_bip * 0.95)

    # === Step 5: BABIP for non-HR balls in play ===
    babip_b = batter_proj.get("babip", LEAGUE["babip"])
    babip_p = pitcher_proj.get("babip", LEAGUE["babip"])
    p_babip = log5(babip_b, babip_p, LEAGUE["babip"])
    p_babip *= park_factor.get("h", 100) / 100.0

    p_bip_non_hr = p_bip - p_hr
    p_hit_non_hr = p_bip_non_hr * p_babip
    p_out_bip = p_bip_non_hr - p_hit_non_hr

    # === Step 6: Distribute non-HR hits into 1B/2B/3B ===
    # Use the batter's batted-ball profile if present, else league shares.
    # Triples skew with speed (sprint_speed) and FB/LD profile.
    triple_share = LEAGUE["triple_share"]
    if batter_proj.get("sprint_speed") is not None:
        # Plus speed → more triples
        ss = batter_proj["sprint_speed"]
        if not np.isnan(ss):
            triple_share *= (ss / 27.0)  # 27 ft/s is roughly average

    double_share = LEAGUE["double_share"]
    if batter_proj.get("hard_hit_percent") is not None:
        hh = batter_proj["hard_hit_percent"]
        if not np.isnan(hh):
            # More hard contact → more doubles
            double_share *= (hh / 40.0)  # 40 is roughly league avg

    # Normalize so 1B + 2B + 3B = p_hit_non_hr
    triple_share = min(triple_share, 0.05)  # sanity cap
    double_share = min(double_share, 0.35)
    single_share = max(0.0, 1.0 - double_share - triple_share)

    p_3b = p_hit_non_hr * triple_share
    p_2b = p_hit_non_hr * double_share
    p_1b = p_hit_non_hr * single_share

    outcome_dist = {
        "K": p_k,
        "BB": p_bb,
        "HBP": p_hbp,
        "HR": p_hr,
        "1B": p_1b,
        "2B": p_2b,
        "3B": p_3b,
        "OUT_BIP": p_out_bip,
    }

    # === Step 7: Times-through-the-order penalty ===
    return apply_tto_penalty(outcome_dist, tto)


def project_pa_outcome_arsenal(
    batter_proj: dict,
    pitcher_arsenal: "pd.DataFrame",
    pitcher_proj: dict,
    park_factor: dict | None = None,
    rng: np.random.Generator | None = None,
    catcher_framing_per_pitch: float | None = None,
    tto: int = 1,
) -> dict:
    """
    Arsenal-aware variant: sample one pitch per PA (weighted by usage),
    then weight outcomes by the pitch-specific xwOBA and whiff rates.

    This is the "matchup mismatch" version — it lets a pitcher with a
    devastating slider have an outsized advantage against contact-prone
    breaking-ball hitters, even if their overall numbers are similar.

    For v1, we run this in expectation (probability-weighted average over
    pitches in the arsenal) rather than sampling. That's faster and
    smoother for the simulator.

    pitcher_arsenal: filtered DataFrame for one pitcher-year, one row per pitch.
                     Must have columns: pitch_usage_norm, whiff_percent,
                     est_woba, put_away.
    catcher_framing_per_pitch: passes through to base PA outcome calc.
    tto: times through the order; passes through to base + final adjustment.
    """
    # Start with the baseline projection (which already includes framing + TTO base)
    # Skip TTO at this stage — we apply it once at the very end after arsenal
    # adjustments to avoid double-counting.
    base = project_pa_outcome(
        batter_proj, pitcher_proj, park_factor,
        catcher_framing_per_pitch=catcher_framing_per_pitch,
        tto=1,
    )

    if pitcher_arsenal is None or len(pitcher_arsenal) == 0:
        return apply_tto_penalty(base, tto)

    # Compute arsenal-weighted xwOBA-allowed adjustment
    arsenal_xwoba = (
        (pitcher_arsenal["est_woba"] * pitcher_arsenal["pitch_usage_norm"])
        .sum()
    )
    arsenal_whiff = (
        (pitcher_arsenal["whiff_percent"] * pitcher_arsenal["pitch_usage_norm"])
        .sum()
    ) / 100.0

    # Adjust K rate by arsenal-weighted whiff (pitchers with high whiff%
    # arsenals strike out more batters).
    #
    # Calibration: 0.257 is the actual usage-weighted MLB-wide arsenal whiff%
    # from the pitch_arsenals data. The previous value (0.245) was the
    # overall PA-level whiff%, which is a different measurement and led
    # the model to systematically over-credit every pitcher's K rate by
    # ~5%, contributing to an under-prediction of runs in backtest.
    league_whiff = 0.257
    if not np.isnan(arsenal_whiff) and arsenal_whiff > 0:
        whiff_multiplier = arsenal_whiff / league_whiff
        # Soft adjustment: sqrt to dampen
        k_adj = np.sqrt(whiff_multiplier)
        base["K"] = min(base["K"] * k_adj, 0.6)  # sanity cap

    # Adjust HR / hit rates by arsenal-weighted xwOBA-allowed.
    #
    # Calibration: 0.321 is the actual usage-weighted MLB-wide arsenal
    # est_woba from pitch_arsenals. The previous value (0.370) was the
    # league xwOBA on CONTACT, a different (much higher) statistic, which
    # made every pitcher look like they suppressed offense by ~13% just
    # for having normal arsenal data — the dominant cause of the model's
    # systematic under-prediction in backtest.
    league_xwoba_arsenal = 0.321
    if not np.isnan(arsenal_xwoba) and arsenal_xwoba > 0:
        xwoba_multiplier = arsenal_xwoba / league_xwoba_arsenal
        base["HR"] = base["HR"] * xwoba_multiplier
        base["1B"] = base["1B"] * xwoba_multiplier ** 0.5
        base["2B"] = base["2B"] * xwoba_multiplier ** 0.7

    # Renormalize to sum to 1
    total = sum(base.values())
    if total > 0:
        base = {k: v / total for k, v in base.items()}

    # Apply TTO penalty after arsenal adjustments
    return apply_tto_penalty(base, tto)


def _pct_to_rate(pct: float) -> float:
    """Convert percentage (0-100) to rate (0-1). Handles NaN."""
    if pct is None or np.isnan(pct):
        return 0.0
    return pct / 100.0 if pct > 1 else pct


def _estimate_hr_per_pa(proj: dict, is_pitcher: bool = False) -> float:
    """
    Estimate HR rate per PA from underlying skill metrics.

    Best public-data approximation: barrel rate × (BIP rate),
    where BIP rate = 1 - K - BB - HBP.
    """
    barrel = proj.get("barrel_batted_rate")
    if barrel is None or np.isnan(barrel):
        return LEAGUE["hr_per_pa"]
    barrel_rate = barrel / 100.0 if barrel > 1 else barrel

    # ~55% of barrels become HRs in the average park
    hr_per_bbe = barrel_rate * 0.55

    # Convert per-BBE to per-PA: BBE is roughly 70% of PA
    hr_per_pa = hr_per_bbe * 0.70
    return hr_per_pa
