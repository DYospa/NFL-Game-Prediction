# NFL Game Prediction

Doron Yospa and Chris Walker

This project estimates the probability of a home win before kickoff for completed, non-tied NFL regular-season and playoff games. It compares logistic regression, histogram-based gradient boosting, and XGBoost against three benchmarks: always picking the home team, Elo ratings alone, and the betting favorite.

**[Set up and run the project](docs/RUN_SETUP.md)** on Windows, macOS, or Linux. The package includes the game scores, schedules, and weekly team statistics used by the code.

## How the prediction works

For each matchup, the default model uses both teams' pregame Elo ratings, recent scoring and win rates, rest days, and games played. Rolling averages use up to five previous games. Each validation season from 2018 through 2024 is predicted using a model trained on earlier seasons. The classifier with the lowest average validation log loss advances to the final comparison.

This process selected XGBoost, which correctly picked 186 of 284 games (65.5%) in 2025. Logistic regression and the betting favorite each picked 187. Earlier development runs had already examined 2025, which limits how well that season measures performance on unseen games.

## Where to find the code

| File | What it does |
| --- | --- |
| [model.py](nfl_prediction/model.py) | Command-line entry point for training, model selection, the 2025 evaluation, and charts. |
| [pipeline.py](nfl_prediction/pipeline.py) | Cleans scores, joins schedules and team stats, computes pregame features and betting benchmarks, and builds chronological validation folds. |
| [EDA.ipynb](notebooks/EDA.ipynb) | Explores data quality, scoring patterns, home-win rates, and the features derived from prior games. |
| [merge_plays.py](scripts/merge_plays.py) | Combines optional yearly play-by-play files for the notebook. |
| [fetch_nflverse.py](scripts/fetch_nflverse.py) | Refreshes the bundled schedules and weekly team statistics. |

The [score archive](data/2010-2026_scores.csv.zip) comes from the [NFL Game Scores dataset](https://www.kaggle.com/datasets/keonim/nfl-game-scores-dataset-2017-2023). The [nflverse snapshot notes](data/nflverse/README.md) document the other inputs, how games are matched, and how betting lines are interpreted.

Claude assisted with earlier project documentation and explanations of the methods and results.
