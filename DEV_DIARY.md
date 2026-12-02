# Dev Diary: NFL Game Prediction

**Goal:** predict whether the home team wins an NFL game (binary classification), using only information available before kickoff.

**Final result:** tuned XGBoost correctly predicted **65.5% of 2025 games** (186/284), 12.0 percentage points above always picking the home team. Vegas and logistic regression each got one more game correct (187/284, 65.8%). XGBoost was selected by CV log loss before the official evaluation.

---

## Setup

**Data**
- Scores: `2010-2026_scores.csv.zip` (Kaggle): season, week, status, slot, date, teams, scores.
- Supplement: nflverse schedules and weekly team stats, 2010–2025 (`fetch_nflverse.py`, cached in `data/nflverse/`). Matched 100% of our games with 0 score mismatches.
- Cleaning (`pipeline.py`): completed regular-season and playoff games only; preseason, byes, TBD and ties dropped; relocated teams unified (OAK→LV, SD→LAC, STL→LAR); full dates rebuilt from the season.

**Validation**
- Season-by-season CV: for each season 2018–2024, train on all earlier seasons and validate on that season. No shuffling.
- Tuning: random search on the same CV splits, scored by log loss. Summaries are equal-weight season means. Selected-model CV scores reuse the tuning folds; they are not independent or nested-CV estimates.
- Final evaluation season: **2025**, with one designated official run of the frozen setup. Earlier development runs had already exposed 2025 results, so this is not a fully untouched holdout. 2026 (partial) excluded.
- Leakage guards: features use earlier games (`shift(1)` rolling means; pre-game Elo); `--cv-only` excludes 2025+ before cleaning, feature generation and evaluation. Source files are still read into memory. Tests are in `tests/`.
- Prediction timing: earlier results within a validation/test season update rolling history and Elo for later games. Fitted classifiers stay fixed. This simulates predictions before each game, not predictions of the entire season before it starts.

**Models**
- **Logistic regression:** baseline. Outputs a 0–1 win probability using a linear predictor in log-odds of the supplied features.
- **XGBoost** (required by our professor) and **HistGB:** gradient-boosted trees, able to capture non-linear effects and interactions. Both tuned with random search (60 trials).
- **Benchmarks:** always-home, Elo-only (Elo's own win probability), Vegas favorite (from betting lines; benchmark only, never a feature).

---

## Work done

1. **EDA:** replaced `EDA.py`, which mixed exploration with a stale copy of the models, with `EDA.ipynb`. Data-quality checks cover the full snapshot; outcome and feature exploration use pre-2025 data. The notebook explores the 15 base features, not all 19 final-model features.
2. **Baseline features (15):** rolling 5-game means of points for, points against and win rate, plus rest days and games played. Each comes in home (`h_`), away (`a_`) and home-minus-away (`d_`) versions.
3. **Tuning, round 1:** 30 trials, scored on accuracy. The best settings landed at the edges of the search ranges.
4. **Tuning, round 2:** ranges widened (tree depth down to 1, learning rate down to 0.002, stronger regularization), 60 trials, scored on log loss.
5. **Elo ratings:** FiveThirtyEight NFL settings (K=20, home bonus 48 and 0 for the Super Bowl, 1/3 off-season reversion, margin-of-victory multiplier).
6. **Context flags:** playoff, primetime, divisional game, neutral site.
7. **Rolling-window sweep:** 3–24 games.
8. **nflverse team stats:** rolling passing yards, rushing yards and turnovers, for and against. This follows the original proposal.
9. **Vegas benchmark** from nflverse betting lines. Positive spread = home favored, verified against moneylines; probabilities from no-vig moneylines.
10. **Final evaluation pipeline:** CV-based model selection saved before 2025 feature generation and evaluation, bootstrap 95% CIs, confusion matrix, ROC, calibration and SHAP charts (`results/`).

---

## Decisions

| Decision | Why |
|---|---|
| Tune on **log loss**, report accuracy | More sensitive than accuracy; rewards good probabilities |
| **XGBoost over HistGB** | Lower final-feature-set CV log loss (0.6349 vs 0.6365), higher CV AUC, and suggested by professor; accuracy is close |
| Final model chosen by **lowest CV log loss** among all three | Implemented selection uses pre-2025 CV only; earlier development exposure is disclosed below |
| **Stopped tuning** after round 2 | Shallow trees and small gains supported stopping for this project; a broader search might still improve results |
| **Adopt Elo** | Improved CV accuracy by roughly 2–3 percentage points across models |
| **Reject context flags** | No improvement (XGBoost unchanged, logistic regression slightly worse) |
| **Keep window = 5** | With Elo, the window barely matters (log loss 0.6356–0.6387 across 3–24 games) |
| **Reject nflverse stats** | Rule set before testing: adopt only if CV log loss improves by ≥ 0.003. It got slightly worse. *(The rule was agreed in discussion before the results, not written here first.)* |
| **Freeze:** `elo` features (19), window 5, XGBoost | Locked before the designated official 2025 run (code commit `e1573cb`) |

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

### Official final evaluation: 2025 (284 games)

| Model | Correct | Accuracy (95% CI) | Precision | Recall | F1 | AUC | Log loss |
|---|---|---|---|---|---|---|---|
| Always-home | 152 | 0.535 (0.479–0.592) | 0.535 | 1.000 | 0.697 | 0.500 | n/a* |
| Elo-only | 184 | 0.648 (0.592–0.704) | 0.646 | 0.757 | 0.697 | 0.693 | 0.636 |
| Logistic regression | 187 | 0.658 (0.602–0.711) | 0.675 | 0.697 | 0.686 | 0.698 | 0.628 |
| HistGB | 184 | 0.648 (0.592–0.701) | 0.663 | 0.697 | 0.679 | 0.700 | 0.627 |
| **XGBoost (final)** | **186** | **0.655 (0.599–0.711)** | **0.667** | **0.711** | **0.688** | **0.702** | **0.629** |
| Vegas favorite | 187 | 0.658 (0.602–0.711) | 0.667 | 0.724 | 0.694 | 0.723 | 0.607 |

\*Always-home is a hard-pick benchmark. The code assigns probability 1, producing a clipped log loss of 16.753; we omit it here because this is not a useful probability baseline. A probabilistic constant baseline would need a home-win rate estimated from training data.

XGBoost confusion matrix: of 132 away wins, 78 were predicted correctly (59%); of 152 home wins, 108 were (71%).

### Key findings
1. **+12.0 percentage points over always-home** (34 more correct games). XGBoost's game-bootstrap 95% accuracy interval is 59.9–71.1%, roughly ±5.6 points. These intervals resample games and do not account for repeated-team or time dependence. No paired confidence interval or significance test for model differences is reported.
2. **Official test accuracy is close to CV** (0.643 → 0.655). This is reassuring, but does not rule out overfitting or remove the limitation of earlier test-season exposure.
3. **Little evidence that interactions improved the tested models.** XGBoost selected depth-1 trees, giving an additive predictor in log-odds. Stumps can still learn nonlinear effects of individual features; this does not establish that the underlying signal is linear.
4. **Elo was the clearest useful enrichment tested.** Context flags and the tested rolling yardage/turnover features did not improve CV log loss enough to justify adoption. This does not establish that these variables have no predictive value under other formulations.
5. **Vegas got one more game correct** (187 vs 186), with lower observed log loss (0.607 vs 0.629) and higher AUC (0.723 vs 0.702). The accuracy gap is small; equivalence or superiority has not been established statistically. Injuries, QB status and market information are possible explanations, not explanations tested here.
6. **SHAP (what drives predictions):**
   - Elo-related features (`d_elo`, `elo_prob`) dominate the saved SHAP interpretation.
   - Recent scoring difference (`d_r_pts_for`) is another prominent contributor.
   - A home team allowing many points recently is pushed toward a loss.
   - Rest days and rolling win rate show no contribution in this fitted model's saved explanation; this is not a general claim about their predictive value.
   - XGBoost SHAP values are in **log-odds**, not probability points. Positive values push toward a home win. Probability changes depend on the baseline and all contributions; individual SHAP values cannot be relabeled as percentage points. Correlated Elo features can share attribution. These are model associations, not causes.
7. **Calibration:** the saved chart compares binned predicted probabilities with observed home-win fractions. It is descriptive; small bins and one season limit conclusions about calibration.

**Evaluation provenance and limitations:** earlier development versions, including tuned experiments documented in the prior diary, were evaluated on 2025. The designated official frozen-setup run used code at `e1573cb`; metrics and charts were added in `87fe8f2`. “Official” identifies the reported run, not a pristine unseen test set. `--final` is an explicit opt-in, not a one-run lock: it reruns tuning, accepts other feature sets, and overwrites outputs. Saved final metrics do not include per-game predictions, package versions or a code/data hash. Preserve the committed results when exploring, and use a new unseen season for stronger confirmation.

---

## Future plans

**Delivery status:** official evaluation, metrics and charts are complete. Final report and presentation completion is not verified in this repository; the recorded report deadline is December 3, 2026. The items below are proposed research extensions, not prerequisites for reporting the current result.

These are proposed experiments, not completed work, and cannot change the reported result. Confirmatory evaluation needs a **new unseen season** (e.g. 2026 once complete and only if not used for development); otherwise they stay exploratory on 2018–2024 CV. Candidate fields exist in the cached nflverse tables (138 weekly team-stat columns, 46 schedule columns); availability and completeness must be checked before modeling.

1. **Efficiency stats:** test rolling `passing_epa`, `rushing_epa`, `passing_cpoe` against the current features on CV.
2. **Quarterback changes:** flag a new starting QB (`home_qb_id` / `away_qb_id`) as a possible source of additional predictive information.
3. **Neutral sites:** schedules `location` = "Neutral" to catch international games, which currently get a home bonus.
4. **Weather and venue:** dome vs outdoors, surface, temperature, wind. These could give tree models real interactions to find.
5. **Pressure, discipline and special teams:** sacks, QB hits, takeaways, penalties, field-goal % and net punting.
6. **Modeling:** tune Elo settings on CV, predict margin of victory, and blend our probabilities with Vegas's.
