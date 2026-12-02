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
TEAM_DIVISIONS = {
    "BUF": "AFC East", "MIA": "AFC East", "NE": "AFC East", "NYJ": "AFC East",
    "BAL": "AFC North", "CIN": "AFC North", "CLE": "AFC North", "PIT": "AFC North",
    "HOU": "AFC South", "IND": "AFC South", "JAX": "AFC South", "TEN": "AFC South",
    "DEN": "AFC West", "KC": "AFC West", "LAC": "AFC West", "LV": "AFC West",
    "DAL": "NFC East", "NYG": "NFC East", "PHI": "NFC East", "WAS": "NFC East",
    "CHI": "NFC North", "DET": "NFC North", "GB": "NFC North", "MIN": "NFC North",
    "ATL": "NFC South", "CAR": "NFC South", "NO": "NFC South", "TB": "NFC South",
    "ARI": "NFC West", "LAR": "NFC West", "SF": "NFC West", "SEA": "NFC West",
}
PRIMETIME_SLOTS = {
    "Sunday Night Football", "Monday Night Football", "Thursday Night Football",
    "Thursday", "Monday",
}
ELO_FEATURES = ["h_elo", "a_elo", "d_elo", "elo_prob"]
CONTEXT_FEATURES = ["is_playoff", "is_primetime", "is_divisional", "is_neutral"]
NFLVERSE_DIR = Path(BASE_DIR) / "data" / "nflverse"
NFLVERSE_TEAM_MAP = {team: team for team in TEAM_DIVISIONS}
NFLVERSE_TEAM_MAP.update({"LA": "LAR", "STL": "LAR", "OAK": "LV", "SD": "LAC"})
TEAM_STATS = ("pass_yds", "rush_yds", "to")
STAT_GAME_COLUMNS = [f"{side}_{stat}" for side in ("home", "away") for stat in TEAM_STATS]


def canonical_nflverse_teams(codes):
    unknown = sorted(set(codes.dropna()) - NFLVERSE_TEAM_MAP.keys())
    if unknown or codes.isna().any():
        raise ValueError(f"Unknown nflverse team codes: {unknown}")
    return codes.map(NFLVERSE_TEAM_MAP)


def match_nflverse(games, include_stats=False, *, schedules=None, team_stats=None):
    """Attach cached odds and optional box scores; retain every original game."""
    if schedules is None:
        schedules = pd.read_csv(NFLVERSE_DIR / "schedules.csv")
    # Never use holdout rows when called with development games only.
    schedules = schedules[schedules.season.isin(games[COLS["season"]].unique())].copy()
    schedules = schedules[schedules.game_type.isin(["REG", "WC", "DIV", "CON", "SB"])]
    for column in ("home_team", "away_team"):
        schedules[column] = canonical_nflverse_teams(schedules[column])
    schedules["gameday"] = pd.to_datetime(schedules.gameday)
    schedules = schedules.rename(columns={
        "season": COLS["season"], "gameday": COLS["date"],
        "home_team": COLS["home_team"], "away_team": COLS["away_team"],
        "home_score": "nfl_home_score", "away_score": "nfl_away_score",
        "game_id": "nfl_game_id", "week": "nfl_week",
    })
    keys = [COLS[key] for key in ("season", "date", "home_team", "away_team")]
    # Permit callers to enrich odds first, then request the stats feature set.
    attached = [col for col in schedules.columns if col not in keys and col in games.columns]
    games = games.drop(columns=attached)
    if include_stats:
        games = games.drop(columns=STAT_GAME_COLUMNS, errors="ignore")
    # All 2010-2025 games match exact parsed dates; no +/-1-day tolerance is needed.
    joined = games.merge(schedules, on=keys, how="left", validate="one_to_one", sort=False,
                         indicator="nfl_match")
    matched = joined.nfl_match.eq("both")
    report = joined.assign(matched=matched).groupby(COLS["season"]).matched.agg(["sum", "size"])
    print("nflverse match report (exact date):")
    for season, row in report.iterrows():
        print(f"  {season}: {row['sum']}/{row['size']} ({row['sum']/row['size']:.2%})")
    relevant = joined[COLS["season"]].between(2010, 2025)
    unmatched = joined.loc[relevant & ~matched, keys]
    if len(unmatched):
        print("Unmatched games:\n" + unmatched.to_string(index=False))
    if relevant.any() and matched[relevant].mean() < .99:
        raise ValueError("Fewer than 99% of 2010-2025 games match nflverse:\n" + unmatched.to_string(index=False))
    mismatched = matched & (joined[COLS["home_score"]].ne(joined.nfl_home_score)
                            | joined[COLS["away_score"]].ne(joined.nfl_away_score))
    score_columns = [COLS["home_score"], COLS["away_score"], "nfl_home_score", "nfl_away_score"]
    print(f"nflverse score mismatches: {mismatched.sum()}")
    if mismatched.any():
        print(joined.loc[mismatched, keys + score_columns].to_string(index=False))
    joined = joined.drop(columns="nfl_match")
    if include_stats:
        if team_stats is None:
            team_stats = pd.read_csv(NFLVERSE_DIR / "team_stats.csv")
        stats = team_stats[team_stats.season.isin(games[COLS["season"]].unique())].copy()
        stats["team"] = canonical_nflverse_teams(stats.team)
        stats["pass_yds"] = stats.passing_yards
        stats["rush_yds"] = stats.rushing_yards
        stats["to"] = stats.passing_interceptions + stats.fumbles_lost_total
        for side in ("home", "away"):
            side_stats = stats[["game_id", "team", *TEAM_STATS]].rename(columns={
                "game_id": "nfl_game_id", "team": COLS[f"{side}_team"],
                **{stat: f"{side}_{stat}" for stat in TEAM_STATS},
            })
            joined = joined.merge(side_stats, on=["nfl_game_id", COLS[f"{side}_team"]],
                                  how="left", validate="many_to_one", sort=False)
        missing = joined.nfl_game_id.notna() & joined[STAT_GAME_COLUMNS].isna().any(axis=1)
        if missing.any():
            raise ValueError("Missing team stats for matched games:\n" + joined.loc[missing, keys].to_string(index=False))
    return joined


def vegas_predictions(games):
    """Favorite picks and no-vig home probabilities; NaN marks missing odds."""
    odds = games[["spread_line", "home_moneyline", "away_moneyline"]]
    valid = np.isfinite(odds).all(axis=1) & odds.home_moneyline.ne(0) & odds.away_moneyline.ne(0)
    home, away = odds.home_moneyline, odds.away_moneyline
    # Verified against downloaded moneylines: POSITIVE spread_line favors home.
    pick = np.where(odds.spread_line.eq(0), home.le(away), odds.spread_line.gt(0))
    def implied(moneyline):
        magnitude = moneyline.abs()
        return magnitude.where(moneyline.lt(0), 100) / (100 + magnitude)
    home_implied, away_implied = implied(home), implied(away)
    probability = home_implied / (home_implied + away_implied)
    return pd.DataFrame({"vegas_pick": np.where(valid, pick.astype(int), np.nan),
                         "vegas_prob": probability.where(valid)}, index=games.index)


def add_context_flags(df):
    """Schedule context available before kickoff, using canonical franchise codes."""
    df = df.copy()
    week = df["Week"].astype(str).str.strip().str.upper()
    df["is_playoff"] = week.isin(PLAYOFF_WEEKS).astype(int)
    df["is_primetime"] = df["GameSlot"].isin(PRIMETIME_SLOTS).astype(int)
    home_division = df["HomeTeam"].map(TEAM_DIVISIONS)
    away_division = df["AwayTeam"].map(TEAM_DIVISIONS)
    if home_division.isna().any() or away_division.isna().any():
        raise ValueError("Context flags require known, canonical NFL team codes.")
    df["is_divisional"] = home_division.eq(away_division).astype(int)
    # Only Super Bowls are identifiable as neutral here; international neutral
    # sites cannot be identified from this dataset.
    df["is_neutral"] = week.eq("SUPER BOWL").astype(int)
    return df


def add_elo(df, k=20, hfa=48, revert=1/3, mean=1505):
    """Record pre-game Elo, then update from the result in chronological order.

    All 32 franchises start at mean. Reversion occurs once at each new season.
    The winner difference uses effective ratings (home rating includes HFA),
    so an away winner's difference is away_elo - (home_elo + hfa_used).
    """
    result = df.sort_values(COLS["date"], kind="stable").copy()
    ratings = dict.fromkeys(TEAM_DIVISIONS, float(mean))
    recorded = []
    previous_season = None
    for game in result.to_dict("records"):
        season = game["Season"]
        if previous_season is not None and season != previous_season:
            ratings = {team: value + revert * (mean - value) for team, value in ratings.items()}
        previous_season = season
        home, away = game["HomeTeam"], game["AwayTeam"]
        home_elo, away_elo = ratings[home], ratings[away]
        hfa_used = 0 if str(game["Week"]).strip().upper() == "SUPER BOWL" else hfa
        effective_diff = home_elo + hfa_used - away_elo
        probability = 1 / (1 + 10 ** (-effective_diff / 400))
        recorded.append((home_elo, away_elo, home_elo - away_elo, probability))
        margin = game["HomeScore"] - game["AwayScore"]
        home_win = int(margin > 0)
        winner_elo_diff = effective_diff if home_win else -effective_diff
        mult = np.log1p(abs(margin)) * 2.2 / (winner_elo_diff * 0.001 + 2.2)
        shift = k * mult * (home_win - probability)
        ratings[home] += shift
        ratings[away] -= shift
    result[ELO_FEATURES] = np.asarray(recorded, dtype=float).reshape(-1, 4)
    return result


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


def to_team_games(df, include_stats=False):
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
        if include_stats:
            for stat in TEAM_STATS:
                t[f"{stat}_for"] = df[f"{side}_{stat}"]
                t[f"{stat}_against"] = df[f"{other}_{stat}"]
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


def build_game_table(df, window=WINDOW, feature_set="base"):
    if feature_set not in {"base", "elo", "full", "stats"}:
        raise ValueError("feature_set must be 'base', 'elo', 'full', or 'stats'.")
    if feature_set == "stats" and not set(STAT_GAME_COLUMNS).issubset(df.columns):
        df = match_nflverse(df, include_stats=True)
    df = add_elo(add_context_flags(df))
    tg = add_rolling(to_team_games(df, include_stats=feature_set == "stats"), window)
    keep = [c for c in tg.columns if c.startswith("r_")] + ["rest_days", "games_played"]
    home = tg[tg.side == "home"].set_index("game_id")[keep].add_prefix("h_")
    away = tg[tg.side == "away"].set_index("game_id")[keep].add_prefix("a_")
    g = df.set_index("game_id").join(home).join(away)
    for c in keep:                       # difference features
        g[f"d_{c}"] = g[f"h_{c}"] - g[f"a_{c}"]
    # Explicit selection preserves the original 15 columns and their order.
    stat_keep = [c for c in keep if any(c.startswith(f"r_{stat}_") for stat in TEAM_STATS)]
    base_keep = [c for c in keep if c not in stat_keep]
    feats = [prefix + c for prefix in ("h_", "a_", "d_") for c in base_keep]
    if feature_set in {"elo", "full", "stats"}:
        feats += ELO_FEATURES
    if feature_set == "full":
        feats += CONTEXT_FEATURES
    if feature_set == "stats":
        feats += [prefix + c for prefix in ("h_", "a_", "d_") for c in stat_keep]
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

