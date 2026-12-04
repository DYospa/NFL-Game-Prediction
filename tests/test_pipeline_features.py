"""Pre-game Elo timing, conservation, context, and feature-set contracts."""

import unittest

import numpy as np
import pandas as pd

from nfl_prediction.pipeline import (
    TEAM_DIVISIONS, ELO_FEATURES, CONTEXT_FEATURES,
    add_elo, add_context_flags, build_game_table,
)


def games_from(specs):
    rows = []
    for i, (season, home, away, hs, aws, week) in enumerate(specs):
        rows.append({
            "Season": season, "HomeTeam": home, "AwayTeam": away,
            "HomeScore": hs, "AwayScore": aws, "Week": week,
            "GameDate": pd.Timestamp(season, 9, 1) + pd.Timedelta(days=i*7),
            "GameSlot": "Sunday", "game_id": i, "home_win": int(hs > aws),
        })
    df = pd.DataFrame(rows)
    df["date"] = df.GameDate
    return df


class EloFeatureTests(unittest.TestCase):
    def test_score_changes_affect_only_later_ratings(self):
        games = games_from([(2010, "KC", "LV", 24, 10, "WEEK 1")] * 4)
        expected = add_elo(games)
        changed = games.copy()
        changed.loc[1, ["HomeScore", "AwayScore"]] = [3, 35]
        actual = add_elo(changed)
        pd.testing.assert_frame_equal(expected.loc[:1, ELO_FEATURES], actual.loc[:1, ELO_FEATURES])
        self.assertNotEqual(expected.loc[2, "h_elo"], actual.loc[2, "h_elo"])
        self.assertNotEqual(expected.loc[2, "elo_prob"], actual.loc[2, "elo_prob"])
        self.assertNotIn("h_elo", games)  # Input remains unchanged.

    def test_updates_match_margin_multiplier_for_home_and_away_winners(self):
        for hs, aws in [(24, 10), (10, 24)]:
            with self.subTest(home_score=hs):
                result = add_elo(games_from([
                    (2010, "KC", "LV", hs, aws, "WEEK 1"),
                    (2010, "KC", "LV", 20, 7, "WEEK 2"),
                ]))
                p = 1 / (1 + 10**(-48/400))
                winner_diff = 48 if hs > aws else -48
                mult = np.log1p(abs(hs-aws))*2.2/(winner_diff*.001+2.2)
                shift = 20*mult*(int(hs > aws)-p)
                self.assertAlmostEqual(result.loc[1, "h_elo"], 1505+shift)
                self.assertAlmostEqual(result.loc[1, "a_elo"], 1505-shift)

    def test_league_rating_sum_is_preserved_after_updates_and_reversion(self):
        teams = list(TEAM_DIVISIONS)
        self.assertEqual(len(teams), 32)
        history = [(2010, "KC", "LV", 31, 7, "WEEK 1"),
                   (2010, "KC", "NYG", 10, 24, "WEEK 2"),
                   (2011, "NYG", "LV", 20, 17, "WEEK 1")]
        for count in range(1, len(history)+1):
            # Disjoint probe pairs reveal every team's current rating. No team
            # appears twice, so probe updates cannot affect another probe.
            season = history[count-1][0]
            probes = [(season, teams[i], teams[i+1], 14, 7, "WEEK 3")
                      for i in range(0, 32, 2)]
            result = add_elo(games_from(history[:count] + probes))
            total = result.iloc[count:][["h_elo", "a_elo"]].to_numpy().sum()
            self.assertAlmostEqual(total, 32*1505, places=8)

    def test_all_teams_revert_once_at_season_start(self):
        result = add_elo(games_from([
            (2010, "KC", "LV", 24, 10, "WEEK 1"),
            (2010, "KC", "LV", 14, 7, "WEEK 2"),
            (2011, "NYG", "DAL", 21, 14, "WEEK 1"),
            (2011, "KC", "LV", 14, 7, "WEEK 1"),
        ]), k=0)
        # With no updates every team remains at the mean.
        np.testing.assert_allclose(result[["h_elo", "a_elo"]], 1505)
        games = games_from([
            (2010, "KC", "LV", 24, 10, "WEEK 1"),
            (2010, "KC", "LV", 14, 7, "WEEK 2"),
        ])
        old = add_elo(games).iloc[1]
        # The second row above is a probe for the rating after game one.
        next_season = games_from([
            (2010, "KC", "LV", 24, 10, "WEEK 1"),
            (2011, "NYG", "DAL", 21, 14, "WEEK 1"),
            (2011, "KC", "LV", 14, 7, "WEEK 1"),
        ])
        actual = add_elo(next_season)
        for col in ("h_elo", "a_elo"):
            self.assertAlmostEqual(actual.loc[2, col], old[col] + (1505-old[col])/3)
        self.assertEqual(actual.loc[1, "h_elo"], 1505)

    def test_super_bowl_has_no_home_bonus(self):
        games = games_from([(2010, "KC", "LV", 24, 10, "SUPER BOWL")])
        self.assertEqual(add_elo(games).loc[0, "elo_prob"], .5)
        games.loc[0, "Week"] = "WEEK 1"
        self.assertGreater(add_elo(games).loc[0, "elo_prob"], .5)

    def test_context_flags(self):
        games = games_from([
            (2010, "KC", "LV", 24, 10, "WEEK 1"),
            (2010, "KC", "NYG", 24, 10, "SUPER BOWL"),
            (2010, "KC", "LV", 24, 10, "DIVISIONAL PLAYOFFS"),
        ])
        games["GameSlot"] = ["Thursday", "Sunday", "Monday Night Football"]
        flagged = add_context_flags(games)
        self.assertEqual(flagged.is_divisional.tolist(), [1, 0, 1])
        self.assertEqual(flagged.is_primetime.tolist(), [1, 0, 1])
        self.assertEqual(flagged.is_neutral.tolist(), [0, 1, 0])
        self.assertEqual(flagged.is_playoff.tolist(), [0, 1, 1])

    def test_feature_sets_preserve_base_values_and_rows(self):
        games = games_from([(2010, "KC", "LV", 24, 10, "WEEK 1")] * 6)
        base, base_features = build_game_table(games)
        elo, elo_features = build_game_table(games, feature_set="elo")
        full, full_features = build_game_table(games, feature_set="full")
        self.assertEqual(len(base_features), 15)
        self.assertEqual(elo_features, base_features + ELO_FEATURES)
        self.assertEqual(full_features, elo_features + CONTEXT_FEATURES)
        pd.testing.assert_frame_equal(base[base_features], full[base_features])
        pd.testing.assert_index_equal(base.index, elo.index)
        self.assertNotIn("home_field", full)
        with self.assertRaises(ValueError):
            build_game_table(games, feature_set="unknown")


if __name__ == "__main__":
    unittest.main()
