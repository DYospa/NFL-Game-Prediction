# Set up and run NFL Game Prediction

Extract the project ZIP and open a terminal in the project root (the folder containing `requirements.txt`). Use Python 3.11. Leave `data/2010-2026_scores.csv.zip` compressed and keep `data/nflverse/` in place. The model reads both directly. Installing the Python packages requires internet access; training uses the bundled data offline.

## 1. Create a Python environment

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` for the install command and all commands below.

**macOS or Linux**

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 2. Run a quick model comparison

```sh
python -m nfl_prediction.model --cv-only --search-iterations 1 --search-jobs 1
```

This fits all three classifiers and tries one parameter combination per boosting model. It validates on seven seasons (2018-2024) and prints the selected model. A successful run creates `results/cv_results.json` and `results/cv_results_elo.json`. Use this smaller search to check your installation.

## 3. Run the full analysis

Choose the command that matches what you want to evaluate.

| Task | Command | Output |
| --- | --- | --- |
| Compare models on development data (2010-2024) | `python -m nfl_prediction.model --cv-only` | Cross-validation summaries in `results/`. |
| Run the project's 2025 evaluation | `python -m nfl_prediction.model --final --feature-set elo --search-iterations 60 --search-jobs 2` | Repeats model selection, fits on 2010-2024, and writes `results/final_metrics.json` plus evaluation and SHAP charts. |

The full search tries 60 parameter combinations for each boosting model and runs two fits in parallel by default. Each run replaces output files with the same names. Package versions in [requirements.txt](../requirements.txt) are unpinned, so metrics can vary across installations.

Use `python -m nfl_prediction.model --help` for all options. During development, `--feature-set base` uses rolling team history, `elo` adds Elo ratings (the default), `full` also adds game context, and `stats` extends `elo` with rolling yardage and turnovers.

## Explore the data in the notebook (optional)

From the same folder and environment, launch JupyterLab:

```sh
python -m jupyterlab notebooks/EDA.ipynb
```

Select the Python kernel for your environment and choose **Run All Cells**. The scores and feature analyses use the bundled files. To run the optional play-by-play section with your own yearly CSVs, set `PLAY_DATA_DIR` in the notebook to their folder. The notebook skips missing years.
