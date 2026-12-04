"""Refresh the committed offline nflverse snapshot; model runs never download data."""
import argparse
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo

import nflreadpy as nfl

CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "nflverse"
SEASONS = list(range(2010, 2026))
SCHEDULE_COLUMNS = [
    "game_id", "season", "week", "game_type", "gameday", "home_team", "away_team",
    "home_score", "away_score", "spread_line", "home_moneyline", "away_moneyline",
]
# Verified against the printed load_team_stats(..., summary_level="week") schema.
STAT_COLUMNS = [
    "game_id", "season", "week", "season_type", "team", "opponent_team",
    "passing_yards", "rushing_yards", "passing_interceptions", "fumbles_lost_total",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-date", default=None, help="ISO date for snapshot provenance.")
    args = parser.parse_args()
    schedules = nfl.load_schedules(SEASONS).to_pandas()
    stats = nfl.load_team_stats(SEASONS, summary_level="week").to_pandas()
    print("Schedule columns:", schedules.columns.tolist())
    print("Weekly team-stat columns:", stats.columns.tolist())
    schedules = schedules[SCHEDULE_COLUMNS].sort_values(["season", "week", "game_id"])
    stats = stats[STAT_COLUMNS].sort_values(["season", "week", "game_id", "team"])
    # Inspect both signs rather than inferring the convention from the column name.
    examples = schedules.dropna(subset=["spread_line", "home_moneyline", "away_moneyline"])
    examples = examples[examples.home_moneyline.mul(examples.away_moneyline).lt(0)]
    examples = examples.groupby(examples.spread_line.gt(0)).head(3)
    if not ((examples.spread_line.gt(0)) == examples.home_moneyline.lt(0)).all():
        raise ValueError("Spread sign does not agree with the moneyline examples.")
    print("Spread sign verification (positive = home favored):\n", examples.to_string(index=False))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    schedules.to_csv(CACHE_DIR / "schedules.csv", index=False)
    stats.to_csv(CACHE_DIR / "team_stats.csv", index=False)
    downloaded = args.download_date or datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    readme = f"""# nflverse offline snapshot

Downloaded: {downloaded} (America/New_York). nflreadpy version: {version('nflreadpy')}.
Seasons: 2010-2025, regular season and postseason. The CSVs are committed;
training and evaluation read them locally without network access.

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
{examples[['game_id', 'spread_line', 'home_moneyline', 'away_moneyline']].to_string(index=False)}
```

Pick'em uses the lower (better) moneyline, then home on a tie. American odds
convert to implied probabilities as `-odds / (100 - odds)` for negative odds
and `100 / (100 + odds)` for positive odds. Normalize home and away implied
probabilities to sum to one to remove the bookmaker's margin. Vegas rows require
spread and both nonzero moneylines; missing odds exclude only that benchmark row.

Canonical franchise codes: LA/STL -> LAR, OAK -> LV, SD -> LAC; WAS stays WAS.
Games join on season, parsed calendar date, and canonical home/away codes.
The pipeline reports matches and score discrepancies and requires >=99% matching.
"""
    (CACHE_DIR / "README.md").write_text(readme, encoding="utf-8")
    print(f"Saved {len(schedules)} schedules and {len(stats)} weekly team rows to {CACHE_DIR}.")


if __name__ == "__main__":
    main()
