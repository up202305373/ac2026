"""Single place to define what gets tested in b_coach_change."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATABASE = ROOT / "database" / "hockey.db"
LOG_DIR = ROOT / "tasks" / "b_coach_change" / "logs"
PLOTS_DIR = LOG_DIR / "plots"
RESULTS_CSV = LOG_DIR / "results.csv"
SWEEP_CSV = LOG_DIR / "flag_fraction_sweep.csv"

TEST_YEARS = [2000, 2001, 2002, 2003, 2006, 2007, 2008, 2009]
DIFFS = [2]
MOODLE_TRAIN_FROM = 1950

MOODLE_DIR = ROOT / "data" / "hockey_test_season"
PREDICTIONS_DIR = ROOT / "tasks" / "b_coach_change" / "predictions"

EXPERIMENTS = [
    {"name": "baseline_1", "model": "baseline_no_change"},
    {"name": "baseline_2", "model": "baseline_repeat_firers"},
    {"name": "baseline_3", "model": "baseline_bottom30"},
    {"name": "model_14", "model": "coach_ensemble"},

    # Aggregating the last 2 / 3 available prior seasons.
    {"name": "model_14_lookback1", "model": "coach_ensemble", "training_window": 1, "diff": 1},
    {"name": "model_14_lookback2", "model": "coach_ensemble", "training_window": 2},
    {"name": "model_14_lookback3", "model": "coach_ensemble", "training_window": 3, "diff": 3},
    {"name": "model_14_lookback5", "model": "coach_ensemble", "training_window": 5, "diff": 5},
    {"name": "model_14_lookback7", "model": "coach_ensemble", "training_window": 7, "diff": 7},

    # Alternative estimators in the same pipeline (LR+RF blend is the default).
    {"name": "model_14_logistic", "model": "coach_ensemble", "estimator": "logistic"},
    {"name": "model_14_random_forest", "model": "coach_ensemble", "estimator": "random_forest"},

    # Blind Moodle test season (no actuals).
    {"name": "moodle", "model": "coach_ensemble", "moodle": True},
]
