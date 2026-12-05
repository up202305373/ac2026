# The set of teams that will change coaches

- **Target:** whether a team changed coach **during** season `Y` (`Coach_Changed` 0/1), defined as in-season coaching change: `n_stints > 1` for that NHL team-year in `Coaches`.
- **Running from repository root:** `.venv/bin/python tasks/b_coach_change/main.py`
- **Dependencies:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`.
- **SQL Database:** built from `data/raw/*.csv` with `src/build_db.py` if it is missing.

Each run loops over `TEST_YEARS` and fits every enabled experiment. For each experiment, `data/train` and `data/test` are re-sampled through `src.sampler.sampler(train_from=test_year-diff, train_until=test_year-1, test_year=test_year)`, where `diff` defaults to 2 but can be overridden per experiment. Per-year metrics are appended to `tasks/b_coach_change/logs/output.log`; aggregate results/plots are written at the end of the run.

## Test years

`TEST_YEARS = [2000, 2001, 2002, 2003, 2006, 2007, 2008, 2009]`.

These follow the a/c test-year rationale where applicable. 2004 is absent from the data (lockout, no season to predict). 2005 is excluded: with 2004 missing, its prior-season information comes from 2003, two seasons back, unlike the other folds. The stale feature gap makes 2005 a less comparable evaluation fold.

## Metrics

`evaluate.evaluate_coach_change()` reports:

- **Accuracy**
- **Precision / Recall / F1** (positive class = coach changed)
- **ROC-AUC** and **PR-AUC** from `change_probability`
- Confusion matrix and classification report in logs

Per-model per-year rows are saved to `tasks/b_coach_change/logs/results.csv`; plots are written to `tasks/b_coach_change/logs/plots/`.

## Models

Models are registered in `models/__init__.py` and selected by name in `config.EXPERIMENTS`:

| name | prediction |
|---|---|
| `baseline_no_change` | predict no team changes coach |
| `baseline_repeat_firers` | flag teams/coaches with prior firing history |
| `baseline_bottom30` | flag bottom 30% teams by prior-season points percentage |
| `coach_ensemble` | stacked rank ensemble (`model_14`) with dynamic cutoff and missing-season lookback |

`coach_ensemble` combines component signals (LR+RF coach/team feature models, model_12 historical/team/player/split features, and baseline signals), computes a risk score for probabilities and an agreement-boosted decision score for binary flags, and estimates a bounded flag fraction per test year. It also bridges missing prior seasons (e.g. lockout gaps) before running components.

## Configuration options

Everything tested lives in `tasks/b_coach_change/config.py`:

- `TEST_YEARS` – years to evaluate on.
- `DIFFS` – default training window offsets; `diff=2` means `train_from=test_year-2, train_until=test_year-1`.
- `MOODLE_TRAIN_FROM` – first training year used for Moodle DB training.
- `EXPERIMENTS` – list of dicts with `name`, `model`, and optional args. Add `moodle: True` for a blind Moodle test experiment.
  - `diff` – experiment-level training window offset (`2`, `3`, `5` are swept for `coach_ensemble`).
  - `training_window` – number of prior seasons used for training rows in the ensemble components (`2` and `3` are swept).
  - `estimator` – `"blend"` (default LR+RF), `"logistic"` or `"random_forest"` for the LR/RF components.

## Results so far

Eight-year means from `tasks/b_coach_change/logs/results.csv`:

| model | diff | Accuracy | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_1` | 2 | **0.804** | 0.000 | 0.000 | 0.500 | 0.196 |
| `baseline_2` | 2 | 0.592 | 0.283 | 0.208 | 0.472 | 0.197 |
| `baseline_3` | 2 | 0.646 | 0.343 | 0.276 | 0.534 | **0.344** |
| `model_14` | 2 | 0.496 | 0.589 | 0.302 | 0.536 | 0.260 |
| `model_14_lookback2` | 2 | 0.496 | 0.589 | 0.302 | 0.536 | 0.260 |
| `model_14_lookback3` | 2 | 0.496 | 0.589 | 0.302 | 0.536 | 0.260 |
| `model_14_logistic` | 2 | 0.496 | **0.607** | **0.309** | 0.537 | 0.259 |
| `model_14_random_forest` | 2 | 0.504 | 0.586 | 0.308 | 0.546 | 0.307 |
| `model_14_diff3` | 3 | 0.458 | 0.550 | 0.271 | **0.546** | 0.287 |
| `model_14_diff5` | 5 | 0.438 | 0.595 | 0.283 | 0.533 | 0.337 |

Accuracy favours the no-change baseline because in-season changes are rare. The default LR+RF ensemble and its logistic/random-forest variants are close on F1; the logistic variant has the best F1 and recall, `model_14_diff3` the best ROC-AUC, and `baseline_3` the best PR-AUC. The 2- and 3-season lookbacks produced the same aggregate scores as the default ensemble, which suggests that window is too short to change the component rankings materially.

## Moodle blind test

The `moodle` experiment loads test data from `data/hockey_test_season/`, trains from the DB up to `test_year-1`, logs predictions, and exports CSV to `tasks/b_coach_change/predictions/`. No actuals are evaluated for blind test seasons.

## Outputs

- `tasks/b_coach_change/logs/output.log` – per-year metrics and Moodle predictions.
- `tasks/b_coach_change/logs/results.csv` – flat per-year metrics.
- `tasks/b_coach_change/logs/plots/` – evaluation graphs.
- `tasks/b_coach_change/predictions/` – Moodle prediction CSVs.
