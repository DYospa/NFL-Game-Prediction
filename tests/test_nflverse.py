"""Offline matching, frozen legacy features, shifted stats, and Vegas odds."""
import json
from pathlib import Path
import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import pandas as pd

from nfl_prediction import pipeline as p
from nfl_prediction.model import final_summary, vegas_benchmark, expanding_season_splits

FIXTURE = Path(__file__).parent / "fixtures" / "frozen_features.json"


def frozen_games():
    snapshot = json.loads(FIXTURE.read_text(encoding="utf-8"))
    games = pd.DataFrame(snapshot["input"])
    for col in ("GameDate", "date"):
        games[col] = pd.to_datetime(games[col])
    return games, snapshot["expected"]


def enriched_games():
    games, expected = frozen_games()
    for i, col in enumerate(p.STAT_GAME_COLUMNS):
        games[col] = np.arange(len(games))*10 + i + 100
    games["spread_line"] = 3.
    games["home_moneyline"] = -150.
    games["away_moneyline"] = 130.
    return games, expected


class NflverseTests(unittest.TestCase):
    def test_legacy_feature_sets_match_pre_change_snapshots(self):
        # Captured with the original pipeline before adding nflverse support.
        games, snapshots = enriched_games()
        for kind in ("base", "elo", "full"):
            with self.subTest(feature_set=kind):
                actual, feats = p.build_game_table(games, feature_set=kind)
                expected = pd.DataFrame(**snapshots[kind])
                expected.index.name = "game_id"
                self.assertEqual(feats, expected.columns.tolist())
                pd.testing.assert_frame_equal(actual[feats], expected, check_dtype=False, check_exact=True)
                self.assertFalse(any("moneyline" in col or "spread" in col for col in feats))

    def test_stats_only_change_later_features_of_participating_teams(self):
        games, _ = enriched_games()
        before, feats = p.build_game_table(games, feature_set="stats")
        changed = games.copy()
        changed.loc[6, "home_pass_yds"] += 1000  # KC vs LV
        after, new_feats = p.build_game_table(changed, feature_set="stats")
        self.assertEqual(feats, new_feats)
        elo, elo_feats = p.build_game_table(games, feature_set="elo")
        self.assertEqual(feats[:len(elo_feats)], elo_feats)
        pd.testing.assert_frame_equal(before[elo_feats], elo[elo_feats])
        self.assertEqual(len(feats), len(elo_feats) + 18)
        pd.testing.assert_frame_equal(before.loc[:6, feats], after.loc[:6, feats])
        # NYG and DAL never play KC/LV in this fixture, including later weeks.
        unrelated = before.HomeTeam.eq("NYG")
        pd.testing.assert_frame_equal(before.loc[unrelated, feats], after.loc[unrelated, feats])
        self.assertNotEqual(before.loc[8, "h_r_pass_yds_for"], after.loc[8, "h_r_pass_yds_for"])
        self.assertNotEqual(before.loc[8, "a_r_pass_yds_against"], after.loc[8, "a_r_pass_yds_against"])
        self.assertEqual(before.loc[8, "h_r_pass_yds_against"], after.loc[8, "h_r_pass_yds_against"])

    def test_mapping_covers_every_cached_team_code(self):
        schedules = pd.read_csv(p.NFLVERSE_DIR / "schedules.csv")
        stats = pd.read_csv(p.NFLVERSE_DIR / "team_stats.csv")
        codes = pd.concat([schedules.home_team, schedules.away_team, stats.team, stats.opponent_team])
        self.assertFalse(p.canonical_nflverse_teams(codes).isna().any())
        self.assertTrue(set(p.canonical_nflverse_teams(codes)) <= set(p.TEAM_DIVISIONS))
        self.assertEqual(p.canonical_nflverse_teams(pd.Series(["LA", "OAK", "SD", "STL", "WAS"])).tolist(),
                         ["LAR", "LV", "LAC", "LAR", "WAS"])
        with self.assertRaisesRegex(ValueError, "Unknown nflverse"):
            p.canonical_nflverse_teams(pd.Series(["UNKNOWN"]))

    def test_match_report_rejects_below_99_percent_and_lists_games(self):
        schedules = pd.read_csv(p.NFLVERSE_DIR / "schedules.csv").head(2)
        games = schedules.rename(columns={"season": "Season", "gameday": "GameDate",
            "home_team": "HomeTeam", "away_team": "AwayTeam",
            "home_score": "HomeScore", "away_score": "AwayScore"}).copy()
        games["GameDate"] = pd.to_datetime(games.GameDate)
        for col in ("HomeTeam", "AwayTeam"):
            games[col] = p.canonical_nflverse_teams(games[col])
        games["game_id"] = np.arange(len(games))
        # Only source fields from our games; schedule fields must be joined.
        games = games[["Season", "GameDate", "HomeTeam", "AwayTeam", "HomeScore", "AwayScore", "game_id"]]
        output = StringIO()
        with redirect_stdout(output), self.assertRaisesRegex(ValueError, "99%"):
            p.match_nflverse(games, schedules=schedules.iloc[:1])
        self.assertIn("2010: 1/2", output.getvalue())
        self.assertIn("Unmatched games", output.getvalue())
        self.assertIn(games.iloc[1].HomeTeam, output.getvalue())

    def test_cached_stats_join_to_correct_team_and_opponent(self):
        raw = p.read_scores()
        games = p.clean_games(raw[raw.Season.eq(2010)])
        with redirect_stdout(StringIO()):
            joined = p.match_nflverse(games, include_stats=True)
            odds_only = p.match_nflverse(games)
            twice = p.match_nflverse(odds_only, include_stats=True)
        pd.testing.assert_frame_equal(joined, twice)
        stats = pd.read_csv(p.NFLVERSE_DIR / "team_stats.csv")
        stats["team"] = p.canonical_nflverse_teams(stats.team)
        game = joined.iloc[0]
        home = stats[(stats.game_id == game.nfl_game_id) & (stats.team == game.HomeTeam)].iloc[0]
        away = stats[(stats.game_id == game.nfl_game_id) & (stats.team == game.AwayTeam)].iloc[0]
        self.assertEqual(game.home_pass_yds, home.passing_yards)
        self.assertEqual(game.away_rush_yds, away.rushing_yards)
        self.assertEqual(game.home_to, home.passing_interceptions + home.fumbles_lost_total)
        team_games = p.to_team_games(joined, include_stats=True)
        home_row = team_games[(team_games.game_id == game.game_id) & (team_games.side == "home")].iloc[0]
        self.assertEqual(home_row.pass_yds_against, away.passing_yards)
        self.assertEqual(home_row.to_against, away.passing_interceptions + away.fumbles_lost_total)


class VegasTests(unittest.TestCase):
    def test_favorites_pickem_no_vig_and_missing_odds(self):
        games = pd.DataFrame({
            "spread_line": [3, -3, 0, 0, 0, np.nan, 3, 3],
            "home_moneyline": [-150, 130, -110, -105, -110, -150, np.nan, 0],
            "away_moneyline": [130, -150, -105, -110, -110, 130, 130, 130],
        })
        predictions = p.vegas_predictions(games)
        np.testing.assert_array_equal(predictions.vegas_pick[:5], [1, 0, 1, 0, 1])
        self.assertAlmostEqual(predictions.vegas_prob[0], .6/(.6+100/230))
        self.assertAlmostEqual(predictions.vegas_prob[0] + predictions.vegas_prob[1], 1.)
        self.assertTrue(predictions.iloc[5:].isna().all().all())

    def test_explicit_favorite_pick_is_used_in_final_metrics(self):
        # A spread and moneyline can disagree; classification uses the spread.
        y = np.array([1, 0, 1, 0])
        probability = np.array([.4, .6, .4, .6])
        result = final_summary(y, probability, pred=y)
        self.assertEqual(result["accuracy"], 1.)
        self.assertEqual(result["auc"], 0.)
        self.assertEqual(result["accuracy_ci_95"], [1., 1.])

    def test_missing_odds_only_exclude_vegas_row(self):
        seasons = np.repeat(np.arange(2010, 2025), 4)
        train = pd.DataFrame({"Season": seasons, "home_win": np.tile([0, 1, 0, 1], 15),
            "spread_line": 3., "home_moneyline": -150., "away_moneyline": 130.})
        train.loc[train.Season.eq(2018) & train.home_win.eq(1), "spread_line"] = np.nan
        with redirect_stdout(StringIO()):
            summary = vegas_benchmark(train, expanding_season_splits(train))
        self.assertEqual(len(train), 60)
        self.assertEqual(summary["n_excluded"], 2)
        self.assertEqual(summary["n_games"], 26)
        self.assertAlmostEqual(summary["accuracy"], 3/7)


if __name__ == "__main__":
    unittest.main()
