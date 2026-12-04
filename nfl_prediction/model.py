"""
NFL game prediction with guarded final evaluation.

Run `python -m nfl_prediction.model --cv-only --inspect` to inspect development data.
Shared data processing and evaluation live in pipeline.py.
"""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import parallel_backend
from threadpoolctl import threadpool_limits
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, log_loss, roc_auc_score, roc_curve,
    ConfusionMatrixDisplay,
)
from sklearn.calibration import calibration_curve
from sklearn.model_selection import RandomizedSearchCV, cross_validate
from xgboost import XGBClassifier

from .pipeline import (
    COLS, TEST_SEASON, WINDOW, build_game_table, clean_games, metrics, read_scores,
    match_nflverse, vegas_predictions,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
MODEL_NAMES = ("logreg", "gbt", "xgboost")
DISPLAY_NAMES = {"always_home": "Always-home", "elo_only": "Elo-only",
                 "vegas": "Vegas favorite", "logreg": "Logistic regression",
                 "gbt": "HistGB", "xgboost": "XGBoost"}

def expanding_season_splits(train, first_val=2018, last_val=2024):
    """Positional CV indices: train on earlier seasons, validate one season."""
    seasons = train[COLS["season"]].to_numpy()
    if np.any(seasons >= TEST_SEASON):
        raise ValueError("Search data must exclude the final test season and later seasons.")
    splits = []
    for season in range(first_val, last_val + 1):
        train_idx = np.flatnonzero(seasons < season)
        valid_idx = np.flatnonzero(seasons == season)
        if not len(train_idx) or not len(valid_idx):
            raise ValueError(f"Season {season} needs both earlier training games and validation games.")
        splits.append((train_idx, valid_idx))
    if not splits:
        raise ValueError("At least one validation season is required.")
    return splits


def randomized_season_search(train, feats, estimator, param_distributions, n_iter=60, n_jobs=2):
    """Select by mean seasonal log loss, then refit on all development games."""
    if n_iter < 1:
        raise ValueError("Search iterations must be positive.")
    search = RandomizedSearchCV(
        estimator=estimator, param_distributions=param_distributions,
        n_iter=n_iter, scoring="neg_log_loss", cv=expanding_season_splits(train),
        refit=True, random_state=42, n_jobs=n_jobs, pre_dispatch="n_jobs",
        error_score="raise", verbose=1,
    )
    # Limit native threads in both worker fits and the main-process refit.
    with parallel_backend("loky", inner_max_num_threads=1), threadpool_limits(limits=1):
        search.fit(train[feats], train["home_win"])
    return search


def tune_histgb(train, feats, n_iter=60, n_jobs=2):
    """Tune HistGB with whole-season validation, without random early stopping."""
    return randomized_season_search(
        train, feats,
        estimator=HistGradientBoostingClassifier(early_stopping=False, random_state=42),
        param_distributions={
            "max_iter": [50, 100, 200, 300, 500, 800],
            "learning_rate": [0.002, 0.005, 0.01, 0.02, 0.05, 0.1],
            "max_depth": [1, 2, 3, 4, 5],
            "max_leaf_nodes": [3, 7, 15, 31],
            "min_samples_leaf": [10, 20, 40, 80, 150, 300],
            "l2_regularization": [0, 1, 10, 30, 100, 300],
        },
        n_iter=n_iter, n_jobs=n_jobs,
    )


def tune_xgboost(train, feats, n_iter=60, n_jobs=2):
    """Tune XGBoost; tree count is selected within CV, without a holdout eval_set."""
    return randomized_season_search(
        train, feats,
        estimator=XGBClassifier(
            objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", random_state=42, n_jobs=1,
        ),
        param_distributions={
            "n_estimators": [50, 100, 200, 300, 500, 800],
            "max_depth": [1, 2, 3, 4, 5],
            "learning_rate": [0.002, 0.005, 0.01, 0.02, 0.05, 0.1],
            "min_child_weight": [1, 5, 10, 20, 50, 100],
            "subsample": [0.5, 0.7, 0.85, 1.0],
            "colsample_bytree": [0.5, 0.7, 0.85, 1.0],
            "reg_lambda": [0.1, 1, 3, 10, 30, 100],
            "reg_alpha": [0, 0.1, 1, 5],
            "gamma": [0, 0.1, 0.5, 1],
        },
        n_iter=n_iter, n_jobs=n_jobs,
    )


def cv_summary(estimator, train, feats, splits, n_jobs=2):
    """Evaluate a fixed configuration on the same seven seasonal folds."""
    with parallel_backend("loky", inner_max_num_threads=1), threadpool_limits(limits=1):
        scores = cross_validate(
            estimator, train[feats], train["home_win"], cv=splits,
            scoring={"accuracy": "accuracy", "log_loss": "neg_log_loss", "auc": "roc_auc"},
            n_jobs=n_jobs, pre_dispatch="n_jobs", error_score="raise",
        )
    return {
        "accuracy": scores["test_accuracy"].mean(),
        "accuracy_std": scores["test_accuracy"].std(ddof=1),
        "log_loss": -scores["test_log_loss"].mean(),
        "auc": scores["test_auc"].mean(),
    }


def elo_benchmark(train, splits, always_home=False):
    """Score Elo or deterministic always-home probabilities on each CV fold."""
    accuracy, losses, aucs = [], [], []
    for _, valid_idx in splits:
        valid = train.iloc[valid_idx]
        probability = np.ones(len(valid)) if always_home else valid["elo_prob"]
        accuracy.append(accuracy_score(valid["home_win"], probability >= 0.5))
        losses.append(log_loss(valid["home_win"], probability, labels=[0, 1]))
        aucs.append(roc_auc_score(valid["home_win"], probability))
    return {"accuracy": np.mean(accuracy), "accuracy_std": np.std(accuracy, ddof=1),
            "log_loss": np.mean(losses), "auc": np.mean(aucs)}


def select_model(summaries):
    """Select only among the three models, before accessing the holdout."""
    return min(MODEL_NAMES, key=lambda name: summaries[name]["log_loss"])


def vegas_benchmark(train, splits):
    """Season-mean CV metrics on the subset with complete betting lines."""
    values = []
    n_games, n_excluded = 0, 0
    for _, valid_idx in splits:
        valid = train.iloc[valid_idx]
        predictions = vegas_predictions(valid)
        available = predictions.vegas_prob.notna()
        excluded = int((~available).sum())
        print(f"Vegas {valid[COLS['season']].iloc[0]}: excluded {excluded}/{len(valid)} games with missing odds")
        n_excluded += excluded
        n_games += int(available.sum())
        if available.any():
            y = valid.loc[available, "home_win"]
            p = predictions.loc[available, "vegas_prob"]
            values.append({
                "accuracy": accuracy_score(y, predictions.loc[available, "vegas_pick"]),
                "log_loss": log_loss(y, p, labels=[0, 1]),
                "auc": roc_auc_score(y, p) if y.nunique() == 2 else None,
            })
    print(f"Vegas CV: {n_games} games; excluded {n_excluded} games with missing odds")
    summary = {key: float(np.mean([v[key] for v in values if v[key] is not None]))
               if any(v[key] is not None for v in values) else None
               for key in ("accuracy", "log_loss", "auc")}
    summary["accuracy_std"] = float(np.std([v["accuracy"] for v in values], ddof=1)) if len(values) > 1 else (0. if values else None)
    return {**summary, "n_games": n_games, "n_excluded": n_excluded}


def bootstrap_accuracy_ci(y, pred, n_resamples=2000, seed=42):
    """Percentile 95% interval from paired resampling of test games."""
    correct = np.asarray(y) == np.asarray(pred)
    if not len(correct):
        raise ValueError("Accuracy requires at least one test game.")
    rng = np.random.default_rng(seed)
    samples = correct[rng.integers(0, len(correct), size=(n_resamples, len(correct)))].mean(axis=1)
    low, high = np.quantile(samples, [.025, .975])
    point = correct.mean()
    return [float(min(low, point)), float(max(high, point))]


def save_json(filename, values):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / filename).open("w", encoding="utf-8") as output:
        json.dump(values, output, indent=2, allow_nan=False)
        output.write("\n")


def final_summary(y, probability, pred=None):
    if pred is None:
        pred = (np.asarray(probability) >= .5).astype(int)
    summary = metrics(y, pred, probability)
    summary["accuracy"] = summary.pop("acc")
    summary["log_loss"] = log_loss(y, probability, labels=[0, 1])
    summary["confusion_matrix"] = confusion_matrix(y, pred, labels=[0, 1]).tolist()
    summary["accuracy_ci_95"] = bootstrap_accuracy_ci(y, pred)
    summary["n_games"] = len(y)
    return summary


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=180)
    plt.close()


def evaluation_charts(y, probabilities, summaries, cv_results, chosen):
    """Render the final report using cached predictions only."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(np.asarray(summaries[chosen]["confusion_matrix"]),
                           display_labels=["Away win", "Home win"]).plot(ax=ax, colorbar=False)
    ax.set_title(f"2025: {DISPLAY_NAMES[chosen]}")
    save_figure("confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(7, 6))
    for name in (*MODEL_NAMES, "elo_only", "vegas"):
        available = np.isfinite(probabilities[name])
        if not available.any():
            continue
        fpr, tpr, _ = roc_curve(y[available], probabilities[name][available])
        ax.plot(fpr, tpr, label=f"{DISPLAY_NAMES[name]} (AUC={summaries[name]['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=.5)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="2025 ROC curves")
    ax.legend()
    save_figure("roc_curves.png")

    names = [name for name in DISPLAY_NAMES if summaries[name].get("accuracy") is not None]
    labels = [DISPLAY_NAMES[name] for name in names]
    accuracy = np.array([summaries[name]["accuracy"] for name in names])
    intervals = np.array([summaries[name]["accuracy_ci_95"] for name in names])
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(labels, accuracy, yerr=np.vstack((accuracy-intervals[:, 0], intervals[:, 1]-accuracy)),
           capsize=5, color=["tab:orange" if name == chosen else "tab:blue" for name in names])
    ax.axhline(summaries["always_home"]["accuracy"], color="black", linestyle="--", label="Always-home rate")
    ax.set(ylabel="Accuracy", ylim=(0, 1), title=f"2025 accuracy (95% bootstrap CI); selected: {DISPLAY_NAMES[chosen]}")
    ax.legend()
    ax.tick_params(axis="x", rotation=15)
    save_figure("results_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cv_names = [name for name in DISPLAY_NAMES if cv_results[name].get("accuracy") is not None]
    for ax, key, label in zip(axes, ("log_loss", "accuracy"), ("Log loss (lower is better)", "Accuracy")):
        bars = ax.bar([DISPLAY_NAMES[name] for name in cv_names], [cv_results[name][key] for name in cv_names],
                      color=["tab:orange" if name == chosen else "tab:blue" for name in cv_names])
        ax.bar_label(bars, fmt="%.4f", padding=3)
        ax.margins(y=.15)
        ax.set(ylabel=label, title=f"2018–2024 mean CV {key.replace('_', ' ')}")
        ax.tick_params(axis="x", rotation=25)
    save_figure("cv_comparison.png")

    fig, ax = plt.subplots(figsize=(7, 6))
    for name in dict.fromkeys((chosen, "logreg")):
        observed, predicted = calibration_curve(y, probabilities[name], n_bins=10)
        ax.plot(predicted, observed, "o-", label=DISPLAY_NAMES[name])
    ax.plot([0, 1], [0, 1], "k--", alpha=.5)
    ax.set(xlabel="Mean predicted home-win probability", ylabel="Observed home-win fraction",
           title="2025 calibration (10 bins)", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    save_figure("calibration.png")


def shap_charts(fitted, train, test, feats, chosen):
    import shap

    estimator = fitted[chosen]
    if chosen == "xgboost":
        explainer = shap.TreeExplainer(estimator, model_output="raw")
        units = "log-odds"
    else:
        background = train[feats].sample(min(500, len(train)), random_state=42)
        explainer = shap.Explainer(lambda data: estimator.predict_proba(data)[:, 1], background)
        units = "probability"
    values = explainer(test[feats])
    shap.plots.beeswarm(values, show=False)
    plt.title(f"2025 {DISPLAY_NAMES[chosen]} SHAP values ({units})")
    save_figure("shap_beeswarm.png")
    importance = np.abs(values.values).mean(axis=0)
    order = np.argsort(importance)
    fig, ax = plt.subplots(figsize=(9, max(5, len(feats)*.3)))
    ax.barh(np.asarray(feats)[order], importance[order])
    ax.set(xlabel=f"Mean |SHAP value| ({units})",
           title=f"2025 {DISPLAY_NAMES[chosen]} SHAP importance ({units})")
    save_figure("shap_importance.png")


def print_cv_summary(name, summary):
    if summary["accuracy"] is None:
        print(f"{name}: CV unavailable (no complete betting lines)")
        return
    line = (f"{name}: CV (2018-2024) accuracy={summary['accuracy']:.4f}, "
            f"accuracy std={summary['accuracy_std']:.4f}, log loss={summary['log_loss']:.4f}")
    if summary.get("auc") is not None:
        line += f", AUC={summary['auc']:.4f}"
    print(line)


def main():
    parser = argparse.ArgumentParser(description="Compare NFL classifiers with seasonal validation.")
    parser.add_argument("--inspect", action="store_true", help="Inspect the source data and exit.")
    parser.add_argument("--search-iterations", type=int, default=60,
                        help="Parameter combinations per boosting model (default: 60 each).")
    parser.add_argument("--search-jobs", type=int, default=2,
                        help="Parallel search fits; each fit uses one thread (default: 2).")
    parser.add_argument("--skip-shap", action="store_true", help="Skip the SHAP plots.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--final", action="store_true",
                      help="Enable 2025 evaluation; reruns tuning and overwrites saved results.")
    mode.add_argument("--cv-only", action="store_true",
                        help="Use pre-2025 data only; no test predictions, metrics, or plots.")
    parser.add_argument("--feature-set", choices=["base", "elo", "full", "stats"], default="elo",
                        help="Pre-game features to compare (default: elo).")
    args = parser.parse_args()
    if args.search_iterations < 1 or args.search_jobs == 0:
        parser.error("Search iterations must be positive and search jobs must be nonzero.")
    if not (args.final or args.cv_only):
        parser.exit(message="Choose --cv-only for development or --final to unlock 2025 evaluation.\n")
    raw = read_scores()
    # Selection always excludes the holdout before cleaning or feature generation.
    development = raw.loc[raw[COLS["season"]].between(2010, TEST_SEASON - 1)].copy()
    if args.inspect:
        d = development
        print(d.shape); print(d.dtypes); print(d.head())
        print(d[COLS["season"]].value_counts().sort_index() if COLS["season"] in d else "")
        return

    df = match_nflverse(clean_games(development), include_stats=args.feature_set == "stats")
    g, feats = build_game_table(df, feature_set=args.feature_set)
    train = g[g[COLS["season"]] < TEST_SEASON]
    splits = expanding_season_splits(train)
    print(f"Development games: {len(train)}, feature set: {args.feature_set}, features: {len(feats)}")
    print("CV summaries: equal-weight season means; accuracy std is sample std (ddof=1).")
    print("Tuned-model CV summaries describe selected configurations, not nested CV estimates.")
    summaries = {"elo_only": elo_benchmark(train, splits),
                 "always_home": elo_benchmark(train, splits, always_home=True),
                 "vegas": vegas_benchmark(train, splits)}
    print_cv_summary("Elo-only benchmark", summaries["elo_only"])
    print_cv_summary("Vegas favorite benchmark", summaries["vegas"])

    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    summaries["logreg"] = cv_summary(logistic, train, feats, splits, args.search_jobs)
    summaries["logreg"]["best_params"] = {
        "standardscaler": StandardScaler().get_params(),
        "logisticregression": logistic.named_steps["logisticregression"].get_params(),
    }
    print_cv_summary("logreg", summaries["logreg"])
    fitted = {"logreg": logistic}
    for name, tune in (("gbt", tune_histgb), ("xgboost", tune_xgboost)):
        print(f"\n{name}: randomized parameter search")
        search = tune(train, feats, args.search_iterations, args.search_jobs)
        fitted[name] = search.best_estimator_
        print(f"{name}: best search CV log loss (2018-2024) = {-search.best_score_:.3f}")
        summaries[name] = cv_summary(search.best_estimator_, train, feats, search.cv, args.search_jobs)
        summaries[name]["best_params"] = search.best_params_
        print_cv_summary(name, summaries[name])
        print(f"{name} best parameters:", search.best_params_)

    chosen = select_model(summaries)
    print(f"\nSelected model by lowest mean CV log loss: {chosen}")
    for name in MODEL_NAMES:
        print_cv_summary(name, summaries[name])
    cv_results = {
        "models": summaries, "chosen_model": chosen,
        "feature_set": args.feature_set, "window": WINDOW, "features": feats,
    }
    save_json("cv_results.json", cv_results)
    save_json(f"cv_results_{args.feature_set}.json", cv_results)
    if args.cv_only:
        return

    # Only now unlock 2025. Rebuilding preserves chronological pre-game histories.
    final_raw = raw.loc[raw[COLS["season"]].between(2010, TEST_SEASON)].copy()
    final_data = match_nflverse(clean_games(final_raw), include_stats=args.feature_set == "stats")
    final_games, final_feats = build_game_table(final_data, feature_set=args.feature_set)
    if final_feats != feats:
        raise ValueError("Final features differ from development features.")
    test = final_games[final_games[COLS["season"]] == TEST_SEASON]
    if test.empty:
        raise ValueError("Final test-season games are required with --final.")
    probabilities = {"always_home": np.ones(len(test)),
                     "elo_only": test["elo_prob"].to_numpy()}
    # Explicitly refit every selected configuration on 2010-2024.
    with threadpool_limits(limits=1):
        for estimator in fitted.values():
            estimator.fit(train[feats], train["home_win"])
        for name, estimator in fitted.items():
            probabilities[name] = estimator.predict_proba(test[feats])[:, 1]
    y = test["home_win"].to_numpy()
    final_metrics = {name: final_summary(y, probability) for name, probability in probabilities.items()}
    vegas = vegas_predictions(test)
    probabilities["vegas"] = vegas.vegas_prob.to_numpy()
    available = vegas.vegas_prob.notna().to_numpy()
    excluded = int((~available).sum())
    print(f"Vegas 2025: excluded {excluded}/{len(test)} games with missing odds")
    final_metrics["vegas"] = (
        final_summary(y[available], probabilities["vegas"][available], vegas.vegas_pick.to_numpy()[available])
        if available.any() else {"accuracy": None, "n_games": 0}
    )
    final_metrics["vegas"]["n_excluded"] = excluded
    print(f"Test games: {len(test)}")
    for name, summary in final_metrics.items():
        print(f"{DISPLAY_NAMES[name]} TEST:", json.dumps(summary))
    save_json("final_metrics.json", {
        "models": final_metrics, "n_test_games": len(test), "chosen_model": chosen,
        "accuracy_ci": {"method": "paired game bootstrap percentile", "resamples": 2000, "seed": 42},
    })
    evaluation_charts(y, probabilities, final_metrics, summaries, chosen)
    if not args.skip_shap:
        shap_charts(fitted, train, test, feats, chosen)


if __name__ == "__main__":
    main()
