"""Single place to define what gets tested in c_pim."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATABASE = ROOT / "database" / "hockey.db"
TRAIN_FROM = 1995
LOG_DIR = ROOT / "tasks" / "c_pim" / "logs"
PLOTS_DIR = ROOT / "tasks" / "c_pim" / "plots"

TEST_YEARS = [2000, 2001, 2002, 2003, 2006, 2007, 2008, 2009]

ALPHAS = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]

MOODLE_DIR = ROOT / "data" / "hockey_test_season"
PREDICTIONS_DIR = ROOT / "tasks" / "c_pim" / "predictions"

EXPERIMENTS = [
    {"name": "baseline", "model": "baseline"},
    {"name": "player_base", "model": "player_base", "alphas": ALPHAS},
    {"name": "player_base_pos", "model": "player_base_pos", "alphas": ALPHAS},

    # Aggregating the last 2 / 3 available prior seasons.
    {"name": "player_base_lookback2", "model": "player_base", "alphas": ALPHAS, "previous_years": 2},
    {"name": "player_base_pos_lookback2", "model": "player_base_pos", "alphas": ALPHAS, "previous_years": 2},
    {"name": "player_base_lookback3", "model": "player_base", "alphas": ALPHAS, "previous_years": 3},
    {"name": "player_base_pos_lookback3", "model": "player_base_pos", "alphas": ALPHAS, "previous_years": 3},

    # Alternative estimators in the same pipeline (Ridge is the default).
    {"name": "player_base_elasticnet", "model": "player_base", "alphas": ALPHAS, "estimator": "elasticnet", "l1_ratio": 0.5},
    {"name": "player_base_pos_elasticnet", "model": "player_base_pos", "alphas": ALPHAS, "estimator": "elasticnet", "l1_ratio": 0.5},
    {"name": "player_base_ols", "model": "player_base", "alpha": 0, "estimator": "ols"},
    {"name": "player_base_pos_ols", "model": "player_base_pos", "alpha": 0, "estimator": "ols"},

    # Training-window sweeps
    {"name": "baseline_from1980", "model": "baseline", "train_from": 1980},
    {"name": "baseline_from1985", "model": "baseline", "train_from": 1985},
    {"name": "baseline_from1990", "model": "baseline", "train_from": 1990},
    {"name": "baseline_from2000", "model": "baseline", "train_from": 2000},
    {"name": "player_base_pos_from1980", "model": "player_base_pos", "alphas": ALPHAS, "train_from": 1980},
    {"name": "player_base_pos_from1985", "model": "player_base_pos", "alphas": ALPHAS, "train_from": 1985},
    {"name": "player_base_pos_from1990", "model": "player_base_pos", "alphas": ALPHAS, "train_from": 1990},
    {"name": "player_base_pos_from2000", "model": "player_base_pos", "alphas": ALPHAS, "train_from": 2000},

    # Blind Moodle test season (no actuals); same setup as player_base_pos_lookback2.
    {"name": "moodle", "model": "player_base_pos", "alphas": ALPHAS, "previous_years": 2, "moodle": True},
]
