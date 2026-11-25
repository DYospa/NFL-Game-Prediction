"""
NFL game prediction - starter pipeline.

Run `python model.py --inspect` to inspect the raw score data.
Shared data processing and evaluation live in pipeline.py.
"""
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

from pipeline import (
    COLS, TEST_SEASON, build_game_table, load, metrics, read_scores, season_cv,
)

def main():
    if "--inspect" in sys.argv:
        d = read_scores()
        print(d.shape); print(d.dtypes); print(d.head())
        print(d[COLS["season"]].value_counts().sort_index() if COLS["season"] in d else "")
        return

    df = load()
    g, feats = build_game_table(df)
    train = g[g[COLS["season"]] < TEST_SEASON]
    test = g[g[COLS["season"]] == TEST_SEASON]
    print(f"train games: {len(train)}, test games: {len(test)}, features: {len(feats)}")

    # Benchmark 1: always pick home
    print("Always-home accuracy:", accuracy_score(test["home_win"], np.ones(len(test))))
    # Benchmark 2: Vegas favorite (if spread available)
    if COLS["home_spread"]:
        vegas = (test[COLS["home_spread"]] > 0).astype(int)
        print("Vegas favorite accuracy:", accuracy_score(test["home_win"], vegas))

    models = {
        "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "gbt": lambda: HistGradientBoostingClassifier(
            learning_rate=0.05, max_depth=3, max_iter=300, l2_regularization=1.0),
        # swap in xgboost.XGBClassifier / lightgbm.LGBMClassifier later if you like
    }

    fitted = {}
    for name, fn in models.items():
        print(f"\n{name}: CV accuracy (2018-2024) = {season_cv(fn, g[g[COLS['season']] < TEST_SEASON], feats):.3f}")
        m = fn().fit(train[feats], train["home_win"])
        fitted[name] = m
        proba = m.predict_proba(test[feats])[:, 1]
        pred = (proba >= 0.5).astype(int)
        print(f"{name} TEST:", {k: round(v, 3) for k, v in metrics(test["home_win"], pred, proba).items()})
        print(confusion_matrix(test["home_win"], pred))

    # SHAP (pip install shap) - run only after final model is chosen
    try:
        import shap
        expl = shap.Explainer(fitted["gbt"].predict, train[feats].sample(min(500, len(train)), random_state=0))
        sv = expl(test[feats].iloc[:200])
        shap.plots.beeswarm(sv)
    except ImportError:
        print("Install shap to produce feature-importance plots.")


if __name__ == "__main__":
    main()
