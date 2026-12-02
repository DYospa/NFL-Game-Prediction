# NFL Game Prediction Model Using Machine Learning Techniques

**Authors:** Doron Yospa (dyospa1@student.gsu.edu), Chris Walker (cwalker204@student.gsu.edu)

Predict whether the home team wins an NFL game using information available before kickoff. The project compares logistic regression, HistGB and XGBoost against always-home, Elo-only and Vegas-favorite benchmarks.

**Current status:** the designated official 2025 evaluation is complete. CV selected XGBoost with 19 Elo and rolling-score features and a 5-game window. It predicted **186/284 games correctly (65.5%)**, compared with **187/284 (65.8%)** for logistic regression and Vegas. See [DEV_DIARY.md](DEV_DIARY.md) for development decisions and the full metric table; [results/final_metrics.json](results/final_metrics.json) contains the saved final metrics.

Earlier development runs, including tuned experiments, had already exposed 2025 results. The official run evaluates a frozen setup, but 2025 is not a fully untouched holdout. Its results should be interpreted with that limitation.

## Setup and development commands

Run from the repository folder. On Windows, create and install into the same environment used to run the project:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
```

In Command Prompt, activate with `.venv\Scripts\activate.bat`. Activation is optional: replace `python` in the commands below with `.\.venv\Scripts\python.exe`. Select that interpreter in your editor too. Packages installed in another Python environment may not be available here.

```bash
python model.py --cv-only
python model.py --cv-only --feature-set base
python model.py --cv-only --feature-set full
python model.py --cv-only --feature-set stats
python -m unittest discover -s tests -v
python -m jupyterlab EDA.ipynb
```

A mode is required: `python model.py` alone exits with instructions. `--cv-only` filters out 2025 and later seasons before cleaning, feature generation and model evaluation. Source files still contain and load those rows into memory. This mode writes CV summaries but produces no holdout predictions, metrics or charts.

HistGB and XGBoost each search 60 parameter combinations by default, using seven expanding-season folds. `--search-iterations` changes the trial count for each model; `--search-jobs` controls parallel fits (default 2), with native threads limited. Search and estimator seeds are 42. Dependencies in `requirements.txt` are currently unpinned, so exact numerical reproduction across package versions is not guaranteed. SHAP is included in those requirements.

## Data and prediction timing

- Scores: bundled `2010-2026_scores.csv.zip`, or an extracted `2010-2026_scores.csv` next to `model.py`. Source: [Kaggle NFL Game Scores Dataset](https://www.kaggle.com/datasets/keonim/nfl-game-scores-dataset-2017-2023).
- Fields: `Season, Week, GameStatus, GameSlot, GameDate, AwayTeam, AwayScore, HomeTeam, HomeScore`.
- Cleaning: completed regular-season and playoff games only; preseason, Pro Bowl, byes, TBD rows and ties excluded. Tied games are outside this binary prediction task. Franchise aliases are unified and dates reconstructed from season plus month/day; January-July dates belong to the following calendar year.
- nflverse: schedules and weekly team stats for 2010-2025 are committed in `data/nflverse/`. They supply betting benchmarks and optional stats features. The recorded join matched 100% of cleaned games with zero score discrepancies. Training reads local files without network access. See [snapshot notes](data/nflverse/README.md) for sources, joins, odds conventions and refresh instructions.
- Development: 2010-2024. Final evaluation: 2025, 284 completed non-tied games. Partial 2026 is excluded.

Features use only earlier games. Rolling score/stat means use `shift(1)`, with up to five prior games and at least two observations; histories span seasons. Rest is capped at 14 days, and games played is cumulative. Very early games without feature history are dropped. Elo is recorded before each game's outcome updates ratings.

Within each validation/test season, earlier completed games update the history used for later predictions. Classifiers are fitted on earlier seasons and stay fixed during that season. This simulates predictions before individual games, not predictions for the entire season made before it starts.

## Features and model selection

| CLI feature set | Features | Use |
|---|---|---|
| `base` | 15: home, away and difference versions of rolling points for, points against, win rate, rest days and games played | Original comparison |
| `elo` (default) | 19: base plus home Elo, away Elo, Elo difference and expected home-win probability | Frozen final setup |
| `full` | 23: elo plus playoff, primetime, divisional and neutral-site flags | Tested; not adopted |
| `stats` | 37: elo plus rolling passing yards, rushing yards and turnovers for/against, with home, away and difference versions | Tested; not adopted |

Elo initializes all franchises at 1505, reverts one third toward that mean at each season boundary, and uses K=20, a 48-point home bonus and a margin-of-victory multiplier. Super Bowls get no home bonus. Other neutral venues still receive it: the current implementation does not use nflverse `location` for this correction. The context neutral flag likewise identifies Super Bowls only. Primetime uses listed Sunday/Monday/Thursday Night Football labels plus plain Monday/Thursday.

For each validation season from 2018 through 2024, classifiers train on all earlier seasons. There is no shuffling. Logistic regression uses standardization and fixed settings. HistGB and XGBoost use randomized search scored by mean seasonal log loss, with HistGB random early stopping disabled. All three models are compared; the lowest CV log loss selects the final model. Benchmarks are excluded from model selection. Classifiers predict home wins at probability >= 0.5.

CV metrics give each season equal weight. Accuracy standard deviation describes variation across seasons, not a confidence interval. Tuned-model scores reuse the search folds and are tuning summaries, not independent or nested-CV performance estimates. Feature comparisons and the rolling-window sweep also reused these development seasons.

The final configuration uses `elo`, window 5 and XGBoost. Elo improved CV accuracy by roughly 2-3 percentage points. Context flags and the tested yardage/turnover features did not justify adoption under the recorded CV decisions. The window sweep showed little sensitivity after adding Elo. See the diary for the search history and adoption rule.

## Official 2025 results

The frozen setup used code at `e1573cb`; metrics and charts were committed in `87fe8f2`. Each selected classifier configuration was fitted on feature-complete development games before evaluating 2025.

| Model | Correct / 284 | Accuracy | 95% accuracy CI | AUC | Log loss |
|---|---|---|---|---|---|
| Always-home | 152 | 0.535 | 0.479-0.592 | 0.500 | n/a* |
| Elo-only | 184 | 0.648 | 0.592-0.704 | 0.693 | 0.636 |
| Logistic regression | 187 | 0.658 | 0.602-0.711 | 0.698 | 0.628 |
| HistGB | 184 | 0.648 | 0.592-0.701 | 0.700 | 0.627 |
| **XGBoost (CV-selected)** | **186** | **0.655** | **0.599-0.711** | **0.702** | **0.629** |
| Vegas favorite | 187 | 0.658 | 0.602-0.711 | 0.723 | 0.607 |

*Always-home is a hard-pick benchmark. The code assigns probability 1 and stores a clipped log loss of 16.753; it is omitted here because this is not a useful probability baseline. A constant probabilistic baseline would need a home-win rate estimated from training data.

Vegas picks use the spread favorite, with moneylines resolving pick'em games. Probabilities use normalized implied moneyline probabilities to remove the bookmaker margin. No 2025 games were excluded for missing odds. Odds are benchmark inputs only, never classifier features.

XGBoost improves accuracy over always-home by 12.0 percentage points (34 games). Vegas and logistic regression each get one more game right than XGBoost; these are close observed accuracies, not a demonstrated tie or equivalence. Vegas has lower observed log loss and higher AUC. XGBoost remains the final choice because selection used development CV log loss, not these test results.

The intervals use 2,000 game-level bootstrap resamples (seed 42). XGBoost's interval is roughly +/-5.6 percentage points; a roughly 3-point standard error is not a 95% margin. These intervals do not account for repeated-team or time dependence. No paired interval or significance test for differences between models is reported.

The selected XGBoost uses depth-1 trees: its predictor is additive in log-odds, but individual feature effects can still be nonlinear. The experiments provide little evidence that interactions improved the tested models; they do not prove no nonlinear signal exists. Similar CV and final accuracy does not rule out overfitting, especially given earlier 2025 exposure.

## Saved artifacts and interpretation

`results/` contains CV JSON summaries/logs, final metrics, and confusion-matrix, ROC, accuracy-comparison, CV-comparison, calibration and SHAP charts. `cv_results_elo.json` records the selected features and hyperparameters; `cv_results_stats.json` records the rejected stats comparison. `cv_results.json` is the latest run's generic summary and can be overwritten by another feature comparison.

XGBoost SHAP charts explain the fitted model in **log-odds**. Positive contributions push toward a home win. Values cannot be read as percentage-point probability changes: the probability depends on the baseline plus all contributions through the logistic transform. Correlated Elo features can share attribution. The saved interpretation emphasizes Elo-related features and recent scoring; contributions describe model associations, not causal effects. Calibration plots are descriptive binned comparisons from one season.

The command used for the official evaluation is documented for reproducibility:

```bash
python model.py --final --feature-set elo --search-iterations 60 --search-jobs 2
```

`--final` explicitly enables evaluation; it does not enforce a one-run lock or the frozen setup. It reruns tuning and overwrites CV summaries, final metrics and charts. `--skip-shap` skips SHAP generation, potentially leaving older SHAP files in place. Preserve the committed artifacts before rerunning. Final metrics do not store per-game predictions, package versions or code/data hashes, limiting auditability. Documentation updates do not require another final run.

## Exploratory notebook and optional play data

`EDA.ipynb` covers schema, missingness, cleaning, duplicates, scores, season coverage, home-win rates, feature-history loss, the 15 base features and binned outcome relationships. It does not fit models or explore all 19 final features. Quality checks cover the full snapshot; outcome and feature analysis use pre-2025 seasons. Outputs are saved inline. To refresh them:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace EDA.ipynb
```

Optional play-by-play exploration uses yearly `2010_plays.csv` through `2026_plays.csv`, which are not bundled. Set `PLAY_DATA_DIR` in the notebook. Missing years are reported and skipped; duplicate copies or unreadable files raise errors. The notebook loads data without exporting unless `PLAY_OUTPUT_PATH` is set. Play summaries are descriptive and are not model features. Legacy ignored files in `visualizations/` are not regenerated.

```powershell
python merge_plays.py --data-dir "D:\path\to\play-data"
```

The CLI merges available years into `archive/2010_2026_plays.csv`; it creates no output if no yearly files exist.

## Remaining work and limitations

- Final evaluation and charts are complete; the final report and presentation are not verified as complete in this repository. The recorded report deadline is December 3, 2026. The older proposal timeline is not evidence of completed milestones.
- Keep the reported setup and results fixed. New feature experiments should remain exploratory on development CV; stronger confirmation requires a new unseen season, such as complete 2026 only if it has not been used for development.
- Future candidates include efficiency measures, QB changes, neutral-site handling, weather, special teams, Elo tuning and model blending. These are proposals, not demonstrated improvements. See the diary for details.
- Prior test-season exposure, reuse of CV folds for tuning, unpinned dependencies, incomplete run provenance and game-level uncertainty assumptions limit the strength and reproducibility of the findings.

## AI assistance

Claude (Anthropic) helped write and revise this project's documentation, including this README and the development diary. It also helped the authors understand the methods, results and evaluation choices. The authors reviewed all AI-assisted content and take responsibility for the work.

## References

- [A machine learning framework for sport result prediction](https://www.researchgate.net/publication/319937079_A_machine_learning_framework_for_sport_result_prediction)
- [XGBoost: A Scalable Tree Boosting System (KDD 2016)](https://www.kdd.org/kdd2016/papers/files/rfp0697-chenAemb.pdf)
- [A Unified Approach to Interpreting Model Predictions (NeurIPS 2017)](https://proceedings.neurips.cc/paper_files/paper/2017/file/8a20a8621978632d76c43dfd28b67767-Paper.pdf)
