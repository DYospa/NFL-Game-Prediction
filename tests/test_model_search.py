"""Guard the chronological boundaries used for boosting-model tuning."""

import unittest
import tempfile
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from nfl_prediction.model import expanding_season_splits, randomized_season_search, tune_histgb
from nfl_prediction import model


class SeasonSplitTests(unittest.TestCase):
    def test_cv_only_excludes_holdout_before_cleaning_and_never_evaluates_it(self):
        data = pd.DataFrame({
            "Season": np.repeat(np.arange(2010, 2025), 4),
            "feature": np.tile([0., 1., 2., 3.], 15),
            "home_win": np.tile([0, 1, 0, 1], 15),
            "elo_prob": np.full(60, .55),
            "spread_line": np.full(60, 3.),
            "home_moneyline": np.full(60, -150.),
            "away_moneyline": np.full(60, 130.),
        })
        raw = pd.concat([data, pd.DataFrame({"Season": [2025, 2026]})], ignore_index=True)

        def checked_clean(frame):
            self.assertTrue(frame.Season.lt(2025).all())
            self.assertEqual(len(frame), 60)
            return frame

        def fake_search(train, feats, *args):
            self.assertTrue(train.Season.lt(2025).all())
            return SimpleNamespace(best_estimator_=DummyClassifier(strategy="prior"),
                                   best_score_=-.7, best_params_={},
                                   cv=expanding_season_splits(train))

        output = StringIO()
        with (tempfile.TemporaryDirectory() as results,
              patch.object(model, "RESULTS_DIR", Path(results)),
              patch("sys.argv", ["model.py", "--cv-only", "--feature-set", "full", "--search-jobs", "1"]),
              patch.object(model, "read_scores", return_value=raw),
              patch.object(model, "clean_games", side_effect=checked_clean),
              patch.object(model, "match_nflverse", side_effect=lambda frame, **kwargs: frame),
              patch.object(model, "build_game_table", return_value=(data, ["feature"])) as build,
              patch.object(model, "tune_histgb", side_effect=fake_search),
              patch.object(model, "tune_xgboost", side_effect=fake_search),
              patch.object(model, "metrics", side_effect=AssertionError("Test metrics called")),
              redirect_stdout(output)):
            model.main()
        self.assertEqual(build.call_args.kwargs["feature_set"], "full")
        for name in ("Elo-only benchmark", "logreg", "gbt", "xgboost"):
            self.assertIn(name + ": CV", output.getvalue())
        self.assertIn("AUC=", output.getvalue())
        self.assertNotIn("TEST:", output.getvalue())
        self.assertNotIn("Test games:", output.getvalue())

    def test_folds_use_positions_and_only_earlier_seasons(self):
        # Nonconsecutive labels and reverse order catch label-based indexing.
        seasons = np.repeat(np.arange(2010, 2025), 2)[::-1]
        data = pd.DataFrame({"Season": seasons}, index=np.arange(len(seasons)) * 3)
        folds = expanding_season_splits(data)
        self.assertEqual(len(folds), 7)
        for season, (train_idx, valid_idx) in zip(range(2018, 2025), folds):
            self.assertTrue((data.iloc[train_idx].Season < season).all())
            self.assertTrue((data.iloc[valid_idx].Season == season).all())
            self.assertEqual(len(set(train_idx) & set(valid_idx)), 0)
            self.assertEqual(len(valid_idx), 2)

    def test_holdout_and_future_seasons_are_rejected(self):
        for year in (2025, 2026):
            with self.subTest(year=year), self.assertRaisesRegex(ValueError, "final test"):
                expanding_season_splits(pd.DataFrame({"Season": [2017, year]}))

    def test_missing_validation_or_training_is_rejected(self):
        for seasons in ([2017, 2019], [2018]):
            with self.subTest(seasons=seasons), self.assertRaisesRegex(ValueError, "Season 2018"):
                expanding_season_splits(pd.DataFrame({"Season": seasons}))

    def test_histgb_search_refits_without_random_early_stopping(self):
        seasons = np.repeat(np.arange(2010, 2025), 4)
        data = pd.DataFrame({
            "Season": seasons,
            "feature": np.tile([0., 1., 2., 3.], 15),
            "home_win": np.tile([0, 1, 0, 1], 15),
        })
        search = tune_histgb(data, ["feature"], n_iter=1, n_jobs=1)
        self.assertEqual(len(search.cv), 7)
        self.assertEqual(search.scoring, "neg_log_loss")
        self.assertFalse(search.best_estimator_.early_stopping)
        self.assertEqual(search.best_estimator_.n_iter_, search.best_params_["max_iter"])
        probabilities = search.best_estimator_.predict_proba(data[["feature"]])
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.)

    def test_search_selects_probabilities_by_log_loss(self):
        # Both candidates predict the majority class, but only 'prior' gives
        # sensible probabilities. Accuracy cannot distinguish them.
        data = pd.DataFrame({
            "Season": np.repeat(np.arange(2010, 2025), 4),
            "feature": np.zeros(60),
            "home_win": np.tile([0, 1, 1, 1], 15),
        })
        search = randomized_season_search(
            data, ["feature"], DummyClassifier(),
            {"strategy": ["most_frequent", "prior"]}, n_iter=2, n_jobs=1,
        )
        self.assertEqual(search.best_params_["strategy"], "prior")
        self.assertAlmostEqual(-search.best_score_, -(0.25*np.log(0.25) + 0.75*np.log(0.75)))


if __name__ == "__main__":
    unittest.main()
