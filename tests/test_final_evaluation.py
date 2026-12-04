"""Holdout access, model selection, and paired-bootstrap contracts."""
import unittest
from contextlib import redirect_stderr
from io import StringIO
from unittest.mock import patch

import numpy as np

from nfl_prediction import model


class FinalEvaluationTests(unittest.TestCase):
    def test_no_mode_exits_before_reading_any_data(self):
        output = StringIO()
        with (patch("sys.argv", ["model.py"]),
              patch.object(model, "read_scores", side_effect=AssertionError("Read holdout")) as read,
              patch.object(model, "build_game_table") as build,
              redirect_stderr(output), self.assertRaises(SystemExit)):
            model.main()
        read.assert_not_called()
        build.assert_not_called()
        self.assertIn("--final", output.getvalue())
        self.assertIn("--cv-only", output.getvalue())

    def test_selection_uses_lowest_model_cv_log_loss(self):
        summaries = {
            "logreg": {"log_loss": .65, "accuracy": .80},
            "gbt": {"log_loss": .64, "accuracy": .75},
            "xgboost": {"log_loss": .63, "accuracy": .70},
            "elo_only": {"log_loss": .60, "accuracy": .85},
        }
        self.assertEqual(model.select_model(summaries), "xgboost")
        summaries["gbt"]["log_loss"] = .62
        self.assertEqual(model.select_model(summaries), "gbt")

    def test_bootstrap_contains_accuracy_and_is_reproducible(self):
        y = np.tile([0, 1], 50)
        pred = y.copy()
        pred[:31] = 1 - pred[:31]
        first = model.bootstrap_accuracy_ci(y, pred)
        self.assertEqual(first, model.bootstrap_accuracy_ci(y, pred))
        self.assertLessEqual(first[0], .69)
        self.assertGreaterEqual(first[1], .69)
        self.assertLess(first[0], first[1])
        for prediction in (y, 1-y):
            point = np.mean(y == prediction)
            self.assertEqual(model.bootstrap_accuracy_ci(y, prediction), [point, point])


if __name__ == "__main__":
    unittest.main()
