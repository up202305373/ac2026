# The set of teams that will change coaches

- **Target:** whether a team will change coach after season `Y` (`Coach_Changed` 0/1). The current implementation uses a **boundary-based** definition: a change is flagged when the next NHL season's coach differs from season `Y`'s end-of-season coach, or when the next season has more than one coaching stint. The contiguous NHL season index pairs 2003 with 2005 across the 2004-05 lockout.
- **Running from repository root:** `.venv/bin/python tasks/b_coach_change/main.py`
- **Dependencies:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`.
- **SQL Database:** built from `data/raw/*.csv` with `src/build_db.py` if it is missing.

Each run loops over `TEST_YEARS`, re-samples `data/train` and `data/test` through `src.sampler.sampler(train_from=test_year-diff, train_until=test_year-1, test_year=test_year)`, fits every enabled experiment, evaluates predictions against actual coach changes, and appends per-year metrics to `tasks/b_coach_change/logs/output.log`. Aggregate results/plots are written at the end of the run.

## Test years

`TEST_YEARS = [2000, 2001, 2002, 2003, 2006, 2007, 2008, 2009]`.

These are the same as tasks a and c for comparability. 2004 is absent from the data (lockout, no season to predict). 2005 is excluded: with 2004 missing, its prior-season information comes from 2003, two seasons back, unlike the other folds. The boundary-based target code handles the 2003→2005 lockout pairing, but the stale feature gap makes 2005 a less comparable evaluation fold.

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
- `DIFFS` – training window offsets; `diff=2` means `train_from=test_year-2, train_until=test_year-1`.
- `MOODLE_TRAIN_FROM` – first training year used for Moodle DB training.
- `EXPERIMENTS` – list of dicts with `name`, `model`, and optional args. Add `moodle: True` for a blind Moodle test experiment.

## Moodle blind test

The `moodle` experiment loads test data from `data/hockey_test_season/`, trains from the DB up to `test_year-1`, logs predictions, and exports CSV to `tasks/b_coach_change/predictions/`. No actuals are evaluated for blind test seasons.

## Outputs

- `tasks/b_coach_change/logs/output.log` – per-year metrics and Moodle predictions.
- `tasks/b_coach_change/logs/results.csv` – flat per-year metrics.
- `tasks/b_coach_change/logs/plots/` – evaluation graphs.
- `tasks/b_coach_change/predictions/` – Moodle prediction CSVs.
