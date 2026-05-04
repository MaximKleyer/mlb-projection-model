# MLB Game Projection Model

Built from public Statcast data. Projects per-game total runs and home win
probability for any MLB matchup using a Marcel projection layer, an arsenal-aware
Log5 matchup engine, and PA-by-PA Monte Carlo simulation.

## Performance (held-out 2025 season, 600-game backtest)

- **Win prediction accuracy: 59.3%** (vs Vegas closing line ~57-58%)
- **Brier score: 0.237** (vs Vegas ~0.232)
- **ECE after Platt calibration: 0.0255** (well-calibrated)
- **Total runs MAE: 3.68** with near-zero systematic bias

Calibration was fit on 2024 backtest outcomes and validated on held-out 2025.

## Quickstart

1. Set up environment:
```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
```

2. Pull data (one-time, ~1-2 hours total):
```powershell
   python scripts/fetch_splits.py
   python scripts/fetch_player_bio.py
   python scripts/fetch_games.py --years 2024 2025
```

3. Run backtests:
```powershell
   python scripts/run_backtest.py --games-file data/games_2024.csv --sample 600
   python scripts/compute_backtest_report.py --results data/backtest_games_2024.csv
```

4. Live predictions:
```powershell
   python scripts/predict_today.py
```

## Architecture

- `src/projection.py` — Marcel projection (weighted multi-year + regression + age curve)
- `src/matchup.py` — arsenal-aware Log5 matchup engine
- `src/simulator.py` — PA-by-PA Monte Carlo with bullpen, TTO, framing
- `src/game_projector.py` — top-level orchestration
- `src/live_data.py` — MLB Stats API client for live predictions