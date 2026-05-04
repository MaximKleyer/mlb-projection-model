# Stability Analysis: Year-Over-Year Correlation of Statcast Metrics

This notebook empirically validates which metrics should carry heavy
weight in the projection system and which should be regressed hard
toward the mean. The Marcel system uses fixed weights; better systems
(ZiPS/Steamer) use empirically derived per-metric weights.

The methodology: for each metric, compute the correlation between a
player's value in year N and their value in year N+1, restricted to
players with meaningful sample size in both years. Higher correlation
= more stable = projection should weight recent observations more
heavily. Lower correlation = noisier = regress harder to league mean.

```python
import pandas as pd
import numpy as np
import sys
sys.path.insert(0, '..')
from src.data_loader import load_batters, load_pitchers, load_pitch_arsenals
```

## Batter metric stability

```python
batters = load_batters()

metrics_to_test = [
    'k_percent', 'bb_percent', 'xwoba', 'xba', 'xslg',
    'barrel_batted_rate', 'hard_hit_percent', 'avg_best_speed',
    'babip', 'oz_swing_percent', 'whiff_percent',
    'iz_contact_percent', 'pull_percent',
    'groundballs_percent', 'flyballs_percent', 'linedrives_percent',
    'sprint_speed',
]

# Add bat tracking metrics (only available 2024+)
bat_tracking = ['avg_swing_speed', 'blasts_contact', 'avg_swing_length', 'attack_angle']

results = []
for metric in metrics_to_test + bat_tracking:
    if metric not in batters.columns:
        continue

    # Pivot to wide format: rows = player, cols = years
    wide = batters[batters['pa'] >= 100].pivot_table(
        index='player_id', columns='year', values=metric
    )

    # Compute correlations across consecutive year pairs
    corrs = []
    for y in [2022, 2023, 2024, 2025]:
        if y in wide.columns and y - 1 in wide.columns:
            sub = wide[[y - 1, y]].dropna()
            if len(sub) > 30:
                c = sub.corr().iloc[0, 1]
                corrs.append((c, len(sub)))
    if corrs:
        # Sample-weighted average correlation
        weights = np.array([n for _, n in corrs])
        rs = np.array([r for r, _ in corrs])
        avg_r = np.average(rs, weights=weights)
        results.append({'metric': metric, 'mean_yoy_r': avg_r, 'pairs': len(corrs)})

stability = pd.DataFrame(results).sort_values('mean_yoy_r', ascending=False)
print(stability.to_string(index=False))
```

## Interpreting the ranking

Metrics in the **stable tier** (r > 0.6) — bat speed, swing length, K%,
chase, hard-hit% — should be weighted heavily and regress lightly toward
the mean. A player's year-N number is mostly real skill.

Metrics in the **noisy tier** (r < 0.4) — BABIP, sometimes HR/FB —
should be regressed hard. A player's year-N number is mostly luck.

## Implications for the projection system

The current `projection.py` uses a global regression constant (1200 PA
for batters). A better v2: per-metric regression amounts derived from
this stability analysis. For instance:

```python
PER_METRIC_REGRESSION = {
    'k_percent':           500,   # stable, regress less
    'bb_percent':          800,
    'xwoba':              1200,   # baseline
    'barrel_batted_rate':  600,
    'babip':              2500,   # very noisy, regress hard
    'hr_fb':              3000,
}
```

This is the standard refinement that turns a Marcel system into a
ZiPS-quality system, and it requires nothing more than the data you
already have. Run this notebook after pulling more years to refine.
