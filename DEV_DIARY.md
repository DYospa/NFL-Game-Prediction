# Dev Diary: NFL Game Prediction

**Goal:** predict whether the home team wins an NFL game (binary classification), using only information available before kickoff.

**Final result:** tuned XGBoost correctly predicted **65.5% of 2025 games** (186/284), 12 points above always picking the home team, and level with the Vegas favorite on accuracy.

---

## Setup

**Data**
- Scores: `2010-2026_scores.csv.zip` (Kaggle): season, week, status, slot, date, teams, scores.
- Supplement: nflverse schedules and weekly team stats, 2010–2025 (`fetch_nflverse.py`, cached in `data/nflverse/`). Matched 100% of our games with 0 score mismatches.
- Cleaning (`pipeline.py`): completed regular-season and playoff games only; preseason, byes, TBD and ties dropped; relocated teams unified (OAK→LV, SD→LAC, STL→LAR); full dates rebuilt from the season.

**Validation**
- Season-by-season CV: for each season 2018–2024, train on all earlier seasons and validate on that season. No shuffling.
- Tuning: random search on the same CV splits, scored by log loss.
- Holdout: **2025, evaluated once** with the frozen setup. 2026 (partial) excluded.
- Leakage guards: features use only earlier games (`shift(1)` rolling means; pre-game Elo); `model.py` refuses to touch 2025 without `--final`; tests in `tests/`.

**Models**
- **Logistic regression:** baseline. Outputs a 0–1 win probability, but is a linear model.
- **XGBoost** (required by our professor) and **HistGB:** gradient-boosted trees, able to capture non-linear effects and interactions. Both tuned with random search (60 trials).
- **Benchmarks:** always-home, Elo-only (Elo's own win probability), Vegas favorite (from betting lines; benchmark only, never a feature).

---

## Work done

1. **EDA:** replaced `EDA.py`, which mixed exploration with a stale copy of the models, with `EDA.ipynb`. The notebook only explores and only uses pre-2025 data.
2. **Baseline features (15):** rolling 5-game means of points for, points against and win rate, plus rest days and games played. Each comes in home (`h_`), away (`a_`) and home-minus-away (`d_`) versions.
3. **Tuning, round 1:** 30 trials, scored on accuracy. The best settings landed at the edges of the search ranges.
4. **Tuning, round 2:** ranges widened (tree depth down to 1, learning rate down to 0.002, stronger regularization), 60 trials, scored on log loss.
5. **Elo ratings:** FiveThirtyEight NFL settings (K=20, home bonus 48 and 0 for the Super Bowl, 1/3 off-season reversion, margin-of-victory multiplier).
6. **Context flags:** playoff, primetime, divisional game, neutral site.
7. **Rolling-window sweep:** 3–24 games.
8. **nflverse team stats:** rolling passing yards, rushing yards and turnovers, for and against. This follows the original proposal.
9. **Vegas benchmark** from nflverse betting lines. Positive spread = home favored, verified against moneylines; probabilities from no-vig moneylines.
10. **Final evaluation pipeline:** CV-based model selection saved before 2025 is loaded, bootstrap 95% CIs, confusion matrix, ROC, calibration and SHAP charts (`results/`).

---

## Decisions

| Decision | Why |
|---|---|
| Tune on **log loss**, report accuracy | More sensitive than accuracy; rewards good probabilities |
| **XGBoost over HistGB** | Better log loss and AUC, equal accuracy, steadier across seasons, required by professor |
| Final model chosen by **lowest CV log loss** among all three | Selection never uses 2025 |
| **Stopped tuning** after round 2 | Both searches chose depth-1 / 3-leaf trees, the simplest possible, so widening further wouldn't change anything |
| **Adopt Elo** | Improved every model by about 2.5 accuracy points |
| **Reject context flags** | No improvement (XGBoost unchanged, logistic regression slightly worse) |
| **Keep window = 5** | With Elo, the window barely matters (log loss 0.6356–0.6387 across 3–24 games) |
| **Reject nflverse stats** | Rule set before testing: adopt only if CV log loss improves by ≥ 0.003. It got slightly worse. *(The rule was agreed in discussion before the results, not written here first.)* |
| **Freeze:** `elo` features (19), window 5, XGBoost | Locked before the single 2025 run (commit `e1573cb`) |

---

## Results

### Cross-validation (2018–2024)

| Stage | Logistic regression | HistGB | XGBoost |
|---|---|---|---|
| Base features, round 1 (accuracy-tuned) | 0.6495 | 0.6568 | 0.6524 |
| Base features, round 2 (log-loss-tuned, wider ranges) | 0.6495 | 0.6514 | 0.6491 |
| **+ Elo (final)** | 0.6367 | 0.6365 | **0.6349** |
| + Elo + context flags | 0.6384 | 0.6366 | 0.6349 |
| + Elo + nflverse stats | 0.6389 | 0.6366 | 0.6354 |

*Values are CV log loss (lower is better). Final XGBoost CV accuracy is 0.643. Benchmarks on CV: Elo-only 0.636 accuracy / 0.6365 log loss; Vegas 0.662 / 0.6092.*

**Final XGBoost settings:** `max_depth=1`, `n_estimators=800`, `learning_rate=0.005`, `subsample=0.7`, `colsample_bytree=1.0`, `min_child_weight=10`, `reg_lambda=1`, `reg_alpha=1`, `gamma=0.5`.

### Final evaluation: 2025 holdout (284 games, run once)

| Model | Correct | Accuracy (95% CI) | Precision | Recall | F1 | AUC | Log loss |
|---|---|---|---|---|---|---|---|
| Always-home | 152 | 0.535 (0.479–0.592) | 0.535 | 1.000 | 0.697 | 0.500 | n/a* |
| Elo-only | 184 | 0.648 (0.592–0.704) | 0.646 | 0.757 | 0.697 | 0.693 | 0.636 |
| Logistic regression | 187 | 0.658 (0.602–0.711) | 0.675 | 0.697 | 0.686 | 0.698 | 0.628 |
| HistGB | 184 | 0.648 (0.592–0.701) | 0.663 | 0.697 | 0.679 | 0.700 | 0.627 |
| **XGBoost (final)** | **186** | **0.655 (0.599–0.711)** | **0.667** | **0.711** | **0.688** | **0.702** | **0.629** |
| Vegas favorite | 187 | 0.658 (0.602–0.711) | 0.667 | 0.724 | 0.694 | 0.723 | 0.607 |

\*Always-home predicts probability 1 for every game, so its log loss is meaningless.

XGBoost confusion matrix: of 132 away wins, 78 were predicted correctly (59%); of 152 home wins, 108 were (71%).

### Key findings
1. **+12 points over always-home**, the only gap larger than the noise (≈ ±3 points with 284 games).
2. **The test result matches CV** (0.643 → 0.655 accuracy), so there's no sign of overfitting.
3. **No non-linear signal.** Tuned trees chose depth-1 splits and matched logistic regression. The pre-game score data carries an additive signal.
4. **Elo was the one feature that mattered.** Context flags and yardage/turnover stats added nothing beyond Elo and recent scoring.
5. **Vegas ties us on accuracy but has better probabilities** (log loss 0.607 vs 0.629, AUC 0.723 vs 0.702), likely from information we don't have (QB status, injuries, market consensus).
6. **SHAP (what drives predictions):**
   - The Elo gap (`d_elo`, `elo_prob`) dominates, at up to about ±10–14 points of win probability.
   - Next is the recent scoring difference (`d_r_pts_for`), at about ±4 points.
   - A home team allowing many points recently is pushed toward a loss.
   - Rest days and rolling win rate have **zero** effect.
   - These are associations the model learned, not causes.
7. **Calibration:** XGBoost's probabilities are reasonable but cautious, never below about 0.35 or above about 0.81.

**Caveat:** 2025 results for earlier, untuned versions were viewed during development. The run on commit `e1573cb` is the single official evaluation of the frozen setup.

---

## Future plans

None of these can change the reported result. Testing them needs a **new holdout season** (e.g. 2026 once complete), or they stay exploratory on 2018–2024 CV. All are available in nflverse (138 weekly team-stat columns, 46 schedule columns).

1. **Efficiency stats:** rolling `passing_epa`, `rushing_epa`, `passing_cpoe`. EPA usually predicts better than raw yards.
2. **Quarterback changes:** flag a new starting QB (`home_qb_id` / `away_qb_id`), likely a large part of Vegas's edge.
3. **Neutral sites:** schedules `location` = "Neutral" to catch international games, which currently get a home bonus.
4. **Weather and venue:** dome vs outdoors, surface, temperature, wind. These could give tree models real interactions to find.
5. **Pressure, discipline and special teams:** sacks, QB hits, takeaways, penalties, field-goal % and net punting.
6. **Modeling:** tune Elo settings on CV, predict margin of victory, and blend our probabilities with Vegas's.
