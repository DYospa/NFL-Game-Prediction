# nflverse offline snapshot

Downloaded: 2026-11-29 (America/New_York). nflreadpy version: 0.1.5.
Seasons: 2010-2025, regular season and postseason. The CSVs are committed;
training and evaluation read them locally without network access.

Current use: the final classifier uses rolling scores and Elo (`--feature-set elo`),
not these weekly yardage/turnover features. The `stats` feature set was tested on
development CV and not adopted. Schedule betting lines supply the Vegas benchmark
only; they are never classifier features. See the root README and docs/DEV_DIARY.md for
the completed official 2025 evaluation and its earlier-test-exposure limitation.

Although the schedules contain venue information, the current Elo and context
code only treats Super Bowls as neutral. Other neutral venues still receive the
home Elo bonus. Reading the schedule table does not mean all its fields are used
as features.

Refresh: `python scripts/fetch_nflverse.py`. API: https://nflreadpy.nflverse.com/api/load_functions/
Source: https://github.com/nflverse/nflverse-data (schedules and team_stats releases).

Schedules use `load_schedules`; weekly stats use
`load_team_stats(SEASONS, summary_level="week")`. Both Polars results are
converted with `.to_pandas()`. Downloaded schema columns are printed before selection.
`game_id` and `week` are retained to join the weekly team rows unambiguously.
Actual statistic fields are `passing_yards`, `rushing_yards`,
`passing_interceptions`, and `fumbles_lost_total`. Turnovers committed are
`passing_interceptions + fumbles_lost_total` (including special-teams fumbles).
Against statistics are the opponent's figures in the same game.

Spread convention: **positive spread_line means home favored**; negative means
away favored. Verified against negative favorite moneylines in these examples:

```
        game_id  spread_line  home_moneyline  away_moneyline
2010_01_ARI_STL         -3.0           147.0          -163.0
2010_01_ATL_PIT         -1.0           102.0          -112.0
2010_01_BAL_NYJ          1.0          -119.0           108.0
2010_01_CAR_NYG          5.5          -240.0           214.0
 2010_01_CIN_NE          5.0          -230.0           205.0
2010_01_DAL_WAS         -3.5           166.0          -185.0
```

Pick'em uses the lower (better) moneyline, then home on a tie. American odds
convert to implied probabilities as `-odds / (100 - odds)` for negative odds
and `100 / (100 + odds)` for positive odds. Normalize home and away implied
probabilities to sum to one to remove the bookmaker's margin. Vegas rows require
spread and both nonzero moneylines; missing odds exclude only that benchmark row.

Canonical franchise codes: LA/STL -> LAR, OAK -> LV, SD -> LAC; WAS stays WAS.
Games join on season, parsed calendar date, and canonical home/away codes.
The pipeline reports matches and score discrepancies and requires >=99% matching.
