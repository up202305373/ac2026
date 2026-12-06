# The regular season penalty minutes of players

- **Target:** `Scoring.PIM` from `stint = 1` for NHL players in the target season. This is the player's PIM with the team he starts the season with, since we won't be predicting trades.
- **Running from repository root:** `.venv/bin/python tasks/c_pim/main.py`
- **Dependencies:** `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`.
- **SQL Database:** built from `data/raw/*.csv` with `src/build_db.py` if it is missing.

Each run loops over `TEST_YEARS` and fits every experiment. For each experiment, `data/train` and `data/test` are re-sampled through `src.sampler.sampler(train_from, train_until=year-1, test_year=year)`, where `train_from` defaults to 1995 but can be overridden per experiment. Per-year predictions and metrics are appended to `tasks/c_pim/logs/output.log`; aggregate summaries are written at the end of the run.

## Test years

`TEST_YEARS = [2000, 2001, 2002, 2003, 2006, 2007, 2008, 2009]`.

2004 is absent from the data entirely: that season was cancelled by the lockout, so there are no player-season PIM totals to predict.

2005 has scoring data but is excluded: with 2004 missing, its prior-season features would come from 2003, two seasons back, unlike every other fold. It is therefore kept out of the headline results. No separate 2005 robustness check is included here.

## Metrics

`evaluate.evaluate_pim()` reports:

- **MAE** — mean absolute PIM error.
- **RMSE** — root mean squared PIM error.
- **Spearman correlation** — rank correlation between predicted and actual PIM.
- **players evaluated / total** — all `stint = 1` player-seasons in the target season.

Missing predictions are scored as `0`. Target-season rows with no recorded PIM (no GP) are also treated as `0`, so every `stint = 1` player-season is evaluated. The baseline additionally treats a missing prior-season PIM as `0`.

## Models

Models are registered in `models/__init__.py` and selected by name in `config.EXPERIMENTS`:

| name | prediction |
|---|---|
| `baseline` | carry the player's total PIM across all stints from the latest training season forward |
| `player_base` | Ridge regression on base prior-season player features |
| `player_base_pos` | base features plus prior-season position dummies |

The `player_*` models also support `previous_years`, `estimator`, `l1_ratio` and fixed `alpha` overrides through config experiments.

The `player_*` models are `player.train_and_predict` with different feature groups. Each group is a set of columns in `models/player.py`:

- **base**: `prior_pim`, `prior_gp`, `prior_sog`, `prior_pim_per_gp`, `has_prior`
- **pos**: `pos_C`, `pos_D`, `pos_G`, `pos_L`, `pos_R`

Features are built from the most recent prior season available in training data, aggregated across all of that season's stints because those rows are observed. Players with no prior-season row get zeroed numeric features and `has_prior = 0`; `has_prior` is `1` whenever the player had any row in that prior season. Features are standardised and fitted with `Ridge`; predictions are clipped at `0`.

When `alpha` is not fixed, it is selected on a held-out training season (the latest one available before the target year) by PIM MAE, and the model is then refit on all training seasons. The chosen value is logged. This keeps validation strictly before the test year.

## Results so far

Full eight-year run:

| model | MAE | RMSE | Spearman | players scored |
|---|---:|---:|---:|---:|
| `baseline` | 18.42 | 29.87 | 0.694 | 7761/7761 |
| `player_base` | 17.80 | 26.24 | 0.702 | 7761/7761 |
| `player_base_pos` | **17.59** | **26.16** | **0.709** | 7761/7761 |

The 17 no-GP player-seasons are included as zero PIM with zero predictions, so every `stint = 1` row is evaluated. `player_base_pos` is the best of the original three models: adding position lowers MAE from `17.80` to `17.59` and raises Spearman from `0.702` to `0.709`. The selected alpha varies by year from `0.1` to `300.0`, so the validation choice is somewhat unstable.

### Lookback and estimator sweeps

| model | MAE | RMSE | Spearman |
|---|---:|---:|---:|
| `player_base_pos` | 17.59 | 26.16 | 0.709 |
| `player_base_lookback2` | 17.51 | 25.95 | 0.710 |
| `player_base_pos_lookback2` | **17.31** | **25.88** | **0.715** |
| `player_base_lookback3` | 17.58 | 25.99 | 0.710 |
| `player_base_pos_lookback3` | 17.36 | 25.93 | 0.714 |
| `player_base_elasticnet` | 17.88 | 26.27 | 0.702 |
| `player_base_pos_elasticnet` | 17.63 | 26.17 | 0.709 |
| `player_base_ols` | 17.79 | 26.25 | 0.703 |
| `player_base_pos_ols` | 17.58 | 26.16 | 0.709 |

Averaging the last two prior seasons improves on the one-season baseline; the three-season average is slightly weaker than two but still better than one season. ElasticNet is slightly worse than Ridge, while OLS is close to Ridge.

`player_base_pos_lookback2` is the best model over the full eight test years. The 2010 experiment uses `player_base_pos` with `previous_years: 2`, which is the same modelling setup as `player_base_pos_lookback2`.

### Training-window sweep

| model | train_from | MAE | RMSE | Spearman | players scored |
|---|---:|---:|---:|---:|---:|
| `baseline` | 1980 / 1985 / 1990 / 1995 | 18.42 | 29.87 | 0.694 | 7761/7761 |
| `baseline` | 2000 | 18.22 | 29.43 | 0.696 | 5820/5820 |
| `player_base_pos` | 1980 | 18.22 | 26.25 | 0.702 | 7761/7761 |
| `player_base_pos` | 1985 | 18.15 | 26.23 | 0.704 | 7761/7761 |
| `player_base_pos` | 1990 | 17.95 | 26.19 | 0.703 | 7761/7761 |
| `player_base_pos` | **1995** | **17.59** | **26.16** | **0.709** | **7761/7761** |
| `player_base_pos` | 2000 | 17.29 | 25.60 | 0.709 | 5820/5820 |

Earlier starts are worse for `player_base_pos`. Starting in 2000 gives the lowest MAE/RMSE, but only six test years are usable and divisional-style rank correlation is unchanged. The `baseline` prediction only depends on the latest prior season, so its predictions are identical for all starts up to 1995; the 2000 row differs only because 2000 and 2001 are skipped.

## Configuration options

Everything that gets tested lives in `tasks/c_pim/config.py`:

- `TEST_YEARS` — years to evaluate on.
- `ALPHAS` — candidate ridge penalties for validation.
- `EXPERIMENTS` — list of plain dicts. Each has a `name` (log label), a `model` (key in `MODELS`), and optional overrides:
  - `alphas` — penalties to try for the `player_*` models.
  - `previous_years` — number of prior seasons averaged into the features (default `1`; `2` and `3` are swept).
  - `estimator` — `"ridge"` (default), `"elasticnet"` or `"ols"`. ElasticNet reuses the alpha grid and adds `l1_ratio` (default `0.5`); OLS is unregularized and uses a fixed `alpha: 0`.
  - `alpha` — fixed penalty; skips validation when provided.
  - `train_from` — first training season passed to the sampler (default `1995`; `1980`, `1985`, `1990` and `2000` are swept for `baseline` and `player_base_pos`). Years with fewer than two usable training seasons are skipped for that experiment.

The `player_base` and `player_base_pos` keys in `MODELS` are `functools.partial` calls that select the `base` and `base + pos` feature groups. Add new experiments by appending another dict; no other file needs to change unless it introduces a genuinely new model or feature group.

## Known limitation: no-trade assumption

The sampler hides `stint >= 2` rows in the test season, and the target uses only `stint = 1`. The target is therefore **PIM with the team the player starts the season with**: it assumes the player is not traded. At prediction time we do not know whether a trade will happen, so this is a deliberate operationalization rather than an accidental undercount.

Prior-season inputs are different: `baseline` and the `player_*` models aggregate the latest prior season across all stints, because those rows are already observed in the training data.

Across the configured test years:

- 736 / 7,761 player-seasons have multiple stints (**9.5%**).
- Later stints add **12,564 PIM**, about **4.5%** of total league PIM.

Those numbers describe the gap relative to a season-total target. An alternative target would sum PIM across all stints in the test season, which would require predicting trades or later stints. We are intentionally not doing that here.

## Outputs

- `tasks/c_pim/logs/output.log` — per-year predictions and metrics, plus an aggregate summary for each experiment with sd for every metric.
- `tasks/c_pim/plots/` — one error histogram per experiment, currently overwritten by the latest evaluated year.
