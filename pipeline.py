"""Shared pre-game features, cleaning, evaluation, and chronological season CV.

Franchise histories span seasons; shift(1) excludes the current game's outcome.
"""
from pathlib import Path
import os
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "2010-2026_scores.csv")  # <- your downloaded Kaggle file
TEST_SEASON = 2025
WINDOW = 5                   # rolling window (games)

# ---- EDIT THESE to match your CSV's column names ----
COLS = {
    "season": "Season",
    "date": "GameDate",
    "home_team": "HomeTeam",
    "away_team": "AwayTeam",
    "home_score": "HomeScore",
    "away_score": "AwayScore",
    "stats": {},
    "home_spread": None,
}

def parse_dates(df):
    # "August 8th" -> "August 8", then attach a year based on the season
    s = (df[COLS["date"]].astype(str)
         .str.replace(r"(\d+)(st|nd|rd|th)", r"\1", regex=True)
         .str.strip())
    md = pd.to_datetime(s + " 2000", format="%B %d %Y", errors="coerce")  # 2000 is a leap year placeholder
    year = np.where(md.dt.month <= 7, df[COLS["season"]] + 1, df[COLS["season"]])
    return pd.to_datetime(pd.DataFrame({"year": year, "month": md.dt.month, "day": md.dt.day}),
                          errors="coerce")


PLAYOFF_WEEKS = {
    "WILD CARD WEEKEND", "DIVISIONAL PLAYOFFS",
    "CONFERENCE CHAMPIONSHIPS", "SUPER BOWL",
}
REAL_WEEKS = {f"WEEK {week}" for week in range(1, 19)} | PLAYOFF_WEEKS
TEAM_ALIASES = {"JAC": "JAX", "AZ": "ARI", "OAK": "LV", "SD": "LAC", "STL": "LAR"}


def read_scores(csv_path=None):
    """Read a CSV or ZIP, ignoring Mac metadata; prefer an extracted default CSV."""
    path = Path(csv_path) if csv_path is not None else Path(CSV_PATH)
    if csv_path is None and not path.is_file():
        path = Path(str(path) + ".zip")
    if path.suffix.lower() != ".zip":
        return pd.read_csv(path)
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist()
                   if name.lower().endswith(".csv") and not name.startswith("__MACOSX/")]
        if len(members) != 1:
            raise ValueError("The ZIP must contain exactly one primary CSV file; found "
                             f"{len(members)}.")
        with archive.open(members[0]) as source:
            return pd.read_csv(source)


def clean_games(raw, verbose=False):
    """Keep completed, non-tied regular/postseason games and unify franchises."""
    if verbose:
        print(raw["GameStatus"].value_counts())
    week = raw["Week"].astype(str).str.strip().str.upper()
    df = raw[week.isin(REAL_WEEKS)
             & raw["GameStatus"].astype(str).str.contains("Final", case=False, na=False)].copy()
    df["Week"] = week.loc[df.index]
    df["is_playoff"] = df["Week"].isin(PLAYOFF_WEEKS).astype(int)
    df = df.dropna(subset=["HomeScore", "AwayScore"])
    df = df[df["HomeScore"] != df["AwayScore"]].copy()
    for column in ("HomeTeam", "AwayTeam"):
        df[column] = df[column].replace(TEAM_ALIASES)
    df[COLS["date"]] = parse_dates(df)
    bad = df[df[COLS["date"]].isna()]
    if verbose and len(bad):
        print(f"WARNING: {len(bad)} rows with unparseable dates, e.g.:")
        print(bad[[COLS["season"], COLS["date"]]].head())
    df = df.dropna(subset=[COLS["date"]]).sort_values(COLS["date"]).reset_index(drop=True)
    df["date"] = df[COLS["date"]]
    df["game_id"] = df.index
    df["home_win"] = (df[COLS["home_score"]] > df[COLS["away_score"]]).astype(int)
    return df


def load(csv_path=None):
    return clean_games(read_scores(csv_path), verbose=True)


def load_and_clean(csv_path):
    raw = read_scores(csv_path)
    return raw, clean_games(raw)


def to_team_games(df):
    """One row per team per game, with that team's 'for' and 'against' stats."""
    rows = []
    for side, other in (("home", "away"), ("away", "home")):
        t = pd.DataFrame({
            "game_id": df["game_id"],
            "date": df[COLS["date"]],
            "team": df[COLS[f"{side}_team"]],
            "pts_for": df[COLS[f"{side}_score"]],
            "pts_against": df[COLS[f"{other}_score"]],
        })
        t["win"] = (t["pts_for"] > t["pts_against"]).astype(int)
        for name, (h, a) in COLS["stats"].items():
            mine, theirs = (h, a) if side == "home" else (a, h)
            t[f"{name}_for"] = df[mine]
            t[f"{name}_against"] = df[theirs]
        t["side"] = side
        rows.append(t)
    return pd.concat(rows).sort_values(["team", "date", "game_id"]).reset_index(drop=True)


def add_rolling(tg, window=WINDOW):
    """Rolling means over the previous WINDOW games. shift(1) => NO leakage."""
    feat_cols = [c for c in tg.columns
                 if c in ("pts_for", "pts_against", "win") or c.endswith(("_for", "_against"))]
    g = tg.groupby("team")
    for c in feat_cols:
        tg[f"r_{c}"] = g[c].transform(
            lambda s: s.shift(1).rolling(window, min_periods=2).mean())
    tg["games_played"] = g.cumcount()
    tg["rest_days"] = g["date"].diff().dt.days.clip(upper=14)
    return tg


def build_game_table(df, window=WINDOW):
    tg = add_rolling(to_team_games(df), window)
    keep = [c for c in tg.columns if c.startswith("r_")] + ["rest_days", "games_played"]
    home = tg[tg.side == "home"].set_index("game_id")[keep].add_prefix("h_")
    away = tg[tg.side == "away"].set_index("game_id")[keep].add_prefix("a_")
    g = df.set_index("game_id").join(home).join(away)
    for c in keep:                       # difference features
        g[f"d_{c}"] = g[f"h_{c}"] - g[f"a_{c}"]
    g["home_field"] = 1                  # placeholder; add neutral-site flag if available
    feats = [c for c in g.columns if c.startswith(("d_", "h_", "a_"))]
    g = g.dropna(subset=feats)           # drops very early games with no history
    return g, feats


def metrics(y, pred, proba, *, display_names=False):
    values = {
        "acc": accuracy_score(y, pred),
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "auc": roc_auc_score(y, proba),
    }

    if display_names:
        labels = dict(zip(values, ["Accuracy", "Precision", "Recall", "F1", "AUC"]))
        return {labels[key]: float(value) for key, value in values.items()}
    return values


def season_cv(model_fn, g, feats, first_val=2018, last_val=2024, *, return_scores=False):
    """Expanding-window CV by season: train on < s, validate on s."""
    scores = []
    for s in range(first_val, last_val + 1):
        tr, va = g[g[COLS["season"]] < s], g[g[COLS["season"]] == s]
        m = model_fn().fit(tr[feats], tr["home_win"])
        scores.append(accuracy_score(va["home_win"], m.predict(va[feats])))
    return scores if return_scores else np.mean(scores)

