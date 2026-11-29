# Dev Diary: NFL Game Prediction

## Plan

**Goal:** predict whether the home team wins an NFL game (binary classification), using only information available before kickoff.

| Step | What | Status |
|---|---|---|
| 1 | Proposal | ✅ Done |
| 2 | Rebuild a proper EDA (`EDA.ipynb`, replaces `EDA.py`) | 🟡 In progress |
| 3 | Logistic regression: baseline numbers | ✅ CV done (untuned): acc 0.619, log loss 0.6495 |
| 4 | XGBoost with random search (required by our professor) | ✅ CV done: 60 trials, widened ranges, tuned on log loss. **Selected as final model** |
| 5 | HistGB with random search, to test for non-linear patterns | ✅ CV done: same setup as XGBoost |
| 6 | Final evaluation on 2025, SHAP, write-up and presentation | ⬜ To do (report due Dec 3) |

**Benchmark:** always pick the home team. The Vegas-favorite benchmark needs spread data we don't have.

## Data

- Source: `2010-2026_scores.csv.zip` (Kaggle). Columns: `Season, Week, GameStatus, GameSlot, GameDate, AwayTeam, AwayScore, HomeTeam, HomeScore`.
- Cleaning (`pipeline.py`): keep completed games from regular-season weeks and playoffs only; drop preseason, byes, TBD and ties; unify relocated teams (OAK→LV, SD→LAC, STL→LAR); rebuild full dates from `Season`.
- Not in the data: team stats (yards, turnovers), Vegas lines, weather, injuries, neutral-site flags.

## Features (15 per game)

All are rolling means over each team's **previous** games (default window = 5, minimum 2). They're shifted, so the game being predicted never leaks in, and they carry across seasons.

| Prefix | Meaning | Features |
|---|---|---|
| `h_` | home team | `r_pts_for`, `r_pts_against`, `r_win`, `rest_days` (capped at 14), `games_played` |
| `a_` | away team | same 5 |
| `d_` | home − away | same 5 |

Notes:
- `d_` = `h_` − `a_`, so the features are redundant. That's fine for trees; for logistic regression, regularization handles it.
- Available but unused: `is_playoff` (already computed), `GameSlot` (primetime / day of week). We could compute Elo ratings and divisional-game flags from the existing data.

## Models

- **Logistic regression is the baseline.** It predicts the probability (0–1) that the home team wins, using a linear combination of the features. That's why we use it instead of linear regression, which isn't bounded to 0–1. Because it is still a linear model, it is the reference point for the tree models.
- **HistGB and XGBoost** are gradient-boosted tree models that can capture non-linear effects and interactions. Each is tuned with random search on the season-by-season CV (2018–2024). If either beats the baseline on CV, that's evidence of non-linear signal in the features. Running both checks that the result holds across two implementations.
- **Hyperparameter optimization = random search** (same CV splits, trial count and scoring metric for both tree models). The baseline's regularization strength `C` may get a small search too; otherwise it stays at defaults.

## Selection

The final model is whichever of the **three** has the best CV score (log loss, with accuracy reported). It is retrained on 2010–2024 and evaluated **once** on 2025, alongside the baseline and the always-home benchmark. Choices are made from CV scores only, never from 2025 results.

## Validation

- **Season-by-season CV:** for each season *s* from 2018 to 2024, train on all seasons before *s* and validate on *s*; average the scores. No shuffling.
- **Tuning:** random search scored on the same CV splits (log loss; also report accuracy).
- **Holdout:** 2025 is used **once**, for the final evaluation. 2026 is a partial season and is excluded.
- **Metrics:** accuracy, precision, recall, F1, AUC, log loss, confusion matrix. With about 280 test games, accuracy has roughly ±3 points of noise.

---

## Log

### 2026-11-29
- Replaced `EDA.py` (mixed EDA with a stale copy of the models) with `EDA.ipynb`, which only explores and uses pre-2025 data. Covers schema, missing data, cleaning audit, duplicates, season coverage, scores and home-win rates, feature history, and feature distributions and correlations.
- `model.py` / `pipeline.py` are back to the committed versions: logistic regression + HistGB, untuned, window 5.
- **Earlier experiment (code since removed, to be rebuilt):** a random search (40 trials per model) on season CV, plus a rolling-window sweep (3–32 games).
  - Window 16 was best for all three models.
  - After tuning, logistic regression, HistGB and XGBoost were statistically tied (CV accuracy ≈ 0.64–0.65).
  - Search favored depth-2 trees, which points to a mostly linear signal.
  - 2025 test: logistic regression 0.655, HistGB 0.641, XGBoost 0.627, always-home 0.535.
  - Takeaway to verify: tree models likely won't beat the baseline without richer features (e.g. Elo).

- Reviewed the updated `model.py`: always-home benchmark, logistic regression (untuned), HistGB (untuned) and XGBoost (random search). Season splits are tested in `tests/test_model_search.py`. Decided: HistGB also gets random search, and the final pick is among all three models.
- Note for the report: 2025 results were viewed during earlier development runs, so it is not perfectly untouched. The next full run is the official final evaluation.

#### Model comparison, round 1 (CV only, 2025 not used)
- Setup: 5-game window; random search with 30 trials per tree model, **scored on accuracy**.

| Model | CV acc | Season std. dev. | Log loss | AUC |
|---|---|---|---|---|
| Logistic regression (untuned) | 0.619 | 0.017 | **0.6495** | **0.663** |
| HistGB (tuned) | 0.622 | 0.024 | 0.6568 | 0.653 |
| XGBoost (tuned) | 0.623 | 0.017 | 0.6524 | 0.656 |

- Neither tree model beat the baseline: about +0.3 points of accuracy (noise), worse log loss and AUC.
- Best settings landed at the **edges of the search ranges** (HistGB: depth 2, learning rate 0.01, L2 30), so the searches were capped.
- **Decision:** widen the ranges, raise trials to 60, tune on log loss, then re-compare.

#### Model comparison, round 2 (CV only, 2025 not used)
- Setup: 5-game window; random search with 60 trials per tree model, widened ranges (depth down to 1, learning rate down to 0.002, stronger regularization), **scored on log loss**.

| Model | CV acc | Season std. dev. | Log loss | AUC |
|---|---|---|---|---|
| Logistic regression (untuned) | 0.619 | 0.017 | 0.6495 | 0.663 |
| HistGB (tuned) | 0.624 | 0.021 | 0.6514 | 0.657 |
| **XGBoost (tuned)** | **0.624** | **0.017** | **0.6491** | **0.663** |

- Best XGBoost: `max_depth=1`, `n_estimators=50`, `learning_rate=0.1`, `subsample=0.5`, `colsample_bytree=0.85`, `min_child_weight=10`, `reg_lambda=0.1`, `reg_alpha=1`, `gamma=0`.
- Best HistGB: `max_leaf_nodes=3`, `max_depth=4`, `max_iter=300`, `learning_rate=0.01`, `min_samples_leaf=20`, `l2_regularization=1`.
- **Finding:** both searches picked the simplest trees available (XGBoost depth-1 trees use one feature each). The features carry an essentially **additive signal with no meaningful interactions**, so XGBoost ties logistic regression (log loss 0.6491 vs 0.6495) instead of beating it.
- A few XGBoost values are still at range edges (50 trees, subsample 0.5, lambda 0.1), but depth 1 is the true minimum, so further widening wouldn't change the conclusion. **Tuning stopped here.**

#### Decisions
- **XGBoost vs HistGB → XGBoost.** Better log loss and AUC, equal accuracy, steadier across seasons, and required by our professor.
- **Final model → XGBoost** (best CV log loss under our selection rule, a practical tie with the baseline). Logistic regression is reported as the baseline and HistGB as a second check that agrees with XGBoost.
- Report wording: *"After tuning, XGBoost matched but did not exceed logistic regression on season CV (log loss 0.649 vs 0.650). The search selected depth-1 trees, indicating that the score-based rolling features carry an essentially additive signal with no meaningful interactions."*
- **Open:** before the final 2025 run, decide on the rolling window, and on whether to add an Elo feature (see Next).

#### Elo enrichment (in progress, Codex)
- Prompt given to Codex:
  - Elo with FiveThirtyEight NFL settings: K=20, home bonus 48 (0 for the Super Bowl), 1/3 off-season reversion, mean 1505, margin-of-victory multiplier.
  - Context flags: `is_playoff`, `is_primetime`, `is_divisional`, `is_neutral`.
  - Feature sets: `base` / `elo` / `full`.
  - `--cv-only` mode that never touches 2025, plus an Elo-only benchmark (stand-in for the Vegas benchmark).
  - Leakage tests.
- Expectation: Elo should lift **all** models by about 1–3 points. It's a linear signal, so it may not separate XGBoost from logistic regression. The flags are what could give the trees interactions to use.

### 2026-11-29 (continued)
#### Elo + flags review
- Codex's code matches the spec: `add_elo` and `add_context_flags` in `pipeline.py`; `--cv-only` and `--feature-set` in `model.py`. `--cv-only` drops 2025+ **before** cleaning and Elo, so the holdout is never touched. All 13 tests pass (`python -m unittest discover -s tests`).

#### Model comparison, round 3: feature sets (CV only, 5-game window, 60 trials, log loss)

| Feature set | Model | CV acc | Log loss | AUC |
|---|---|---|---|---|
| — | **Elo-only benchmark** (no model) | 0.636 | 0.6365 | — |
| base (15) | Logistic regression | 0.619 | 0.6495 | 0.663 |
| base | HistGB | 0.624 | 0.6514 | 0.657 |
| base | XGBoost | 0.621 | 0.6490 | 0.661 |
| **elo (19)** | Logistic regression | 0.646 | 0.6367 | 0.687 |
| elo | HistGB | 0.643 | 0.6365 | 0.685 |
| elo | **XGBoost** | 0.643 | **0.6349** | **0.688** |
| full (23) | Logistic regression | 0.650 | 0.6384 | 0.685 |
| full | HistGB | 0.643 | 0.6366 | 0.685 |
| full | XGBoost | 0.643 | 0.6349 | 0.688 |

- **Elo helps every model:** about +2.5 points of accuracy, log loss 0.649 → 0.635–0.637, AUC 0.66 → 0.69.
- **Elo alone is nearly as good as any model** (0.636 acc, 0.6365 log loss). The rolling-average features add very little on top of Elo.
- **The context flags add nothing.** XGBoost is identical with or without them, and logistic regression's log loss gets slightly worse.
- **XGBoost still picks depth-1 trees**, so there are still no interactions. Its edge over logistic regression is 0.0018 log loss (noise). The search also hit the range edges again (800 trees, learning rate 0.005), but depth 1 means further widening won't change the conclusion.

#### Rolling-window sweep (logistic regression, CV only)

| Window | 3 | 5 | 8 | 10 | 16 | 24 |
|---|---|---|---|---|---|---|
| base log loss | 0.6618 | 0.6495 | 0.6448 | 0.6444 | **0.6386** | 0.6438 |
| elo log loss | 0.6387 | 0.6367 | 0.6358 | 0.6367 | **0.6356** | 0.6371 |

- Without Elo, the window matters a lot (16 best). **With Elo, it barely matters** (0.6356–0.6387), because Elo already carries long-term team strength.

#### 🔒 Freeze (confirmed 2026-11-29)
**Locked setup:** feature set `elo` (19 features), window 5, final model XGBoost (selected by CV log loss). Search setup: 60 trials, widened ranges, `neg_log_loss`, `random_state=42`. **Nothing about features, window, models or search changes after this point.** The next run on 2025 is the official evaluation.

Details as proposed:
- **Feature set: `elo`** (19 features). The flags add nothing, so they're left out for simplicity and reported as a tested-and-rejected idea.
- **Window: 5** (unchanged). With Elo, 16 is only 0.001 better in log loss, which is noise, and keeping 5 means the tuned searches above stay valid.
- **Final model: XGBoost** (best CV log loss, 0.6349), reported with logistic regression (baseline) and the Elo-only and always-home benchmarks.
- Report wording: *"Adding Elo ratings improved all models by about 2.5 accuracy points. Even so, tuned XGBoost (depth-1 trees) only matched logistic regression and the Elo rating alone, indicating that pre-game score data carries a largely additive signal that Elo already captures."*

#### nflverse enrichment + Phase 2 audit
- **Data:** `fetch_nflverse.py` cached schedules and weekly team stats for 2010–2025 to `data/nflverse/` (nflreadpy 0.1.5; committed in `9068cb9`). Our games matched nflverse **100% in every season, 0 score mismatches**. Team codes mapped LA/STL→LAR, OAK→LV, SD→LAC.
- **Stats features (`--feature-set stats`, 37 features):** `elo` + rolling passing yards, rushing yards and turnovers, for and against (`h_`/`a_`/`d_`). They go through the same `shift(1)` rolling path as the points features, so there's no leakage.
- **Vegas benchmark:** verified that positive `spread_line` means the home team is favored. Probabilities come from no-vig moneylines. 0 games are missing odds in 2018–2024. It is a benchmark only, never a feature.
- **Phase 2 code:**
  - A plain `python model.py` now refuses to run; you must pass `--cv-only` or `--final`.
  - Selection = lowest CV log loss among the 3 models, saved to `results/cv_results.json` before 2025 is unlocked.
  - `--final` builds 2025 features separately and checks the feature list matches.
  - `--final` also writes `final_metrics.json`, confusion matrix, ROC, results comparison with 95% bootstrap CIs, CV comparison, calibration and SHAP (TreeExplainer, all 2025 games).
  - `results/` is not gitignored. `--final` has **not** been run.
- All tests pass. The `elo` CV numbers reproduce the frozen results exactly.

#### Model comparison, round 4: nflverse stats (CV only)

| Row | Features | CV acc | Log loss | AUC |
|---|---|---|---|---|
| **Vegas favorite** (benchmark) | — | **0.662** | **0.6092** | **0.725** |
| Elo-only (benchmark) | — | 0.636 | 0.6365 | 0.688 |
| Logistic regression | elo | 0.646 | 0.6367 | 0.687 |
| Logistic regression | stats | 0.643 | 0.6389 | 0.684 |
| HistGB | elo | 0.643 | 0.6365 | 0.685 |
| HistGB | stats | 0.646 | 0.6366 | 0.688 |
| XGBoost | elo | 0.643 | **0.6349** | 0.688 |
| XGBoost | stats | 0.644 | 0.6354 | 0.689 |

- **Decision rule** (proposed before these results existed, but only in conversation, not written here first): adopt `stats` only if CV log loss improves by ≥ 0.003 for logistic regression or XGBoost vs `elo`.
- **Result: not adopted.** Log loss got slightly *worse* (logistic regression +0.0022, XGBoost +0.0005). **The `elo` freeze stands.**
- The searches again chose depth-1 trees with heavy regularization (HistGB hit the range edges: depth 1, L2 300, min leaf 300). The yardage and turnover stats add no signal beyond Elo and points.
- **Vegas beats every model** by about 2 accuracy points and 0.026 log loss. Betting lines include information we don't have (injuries, QB status, weather, market consensus).
- Report wording: *"Following our proposal, we added rushing, passing and turnover statistics from nflverse (100% game match). Under a decision rule set before testing, they did not improve cross-validated log loss over the Elo feature set, so the final model uses Elo and points-based features. The Vegas favorite remained about 2 points more accurate than any of our models."*

## 🏁 Final evaluation: 2025 holdout (official, run once)
- Ran `python model.py --final` on commit `e1573cb` (feature set `elo`, window 5). CV results and model selection reproduced the freeze exactly; **XGBoost selected** by CV log loss before 2025 was loaded.
- 284 test games, 100% matched to nflverse, 0 missing odds. Outputs are in `results/` (`final_metrics.json` + 7 charts).

| Model | Correct | Accuracy (95% CI) | Precision | Recall | F1 | AUC | Log loss |
|---|---|---|---|---|---|---|---|
| Always-home | 152 | 0.535 (0.479–0.592) | 0.535 | 1.000 | 0.697 | 0.500 | n/a* |
| Elo-only | 184 | 0.648 (0.592–0.704) | 0.646 | 0.757 | 0.697 | 0.693 | 0.636 |
| Logistic regression | 187 | 0.658 (0.602–0.711) | 0.675 | 0.697 | 0.686 | 0.698 | 0.628 |
| HistGB | 184 | 0.648 (0.592–0.701) | 0.663 | 0.697 | 0.679 | 0.700 | 0.627 |
| **XGBoost (final)** | **186** | **0.655 (0.599–0.711)** | **0.667** | **0.711** | **0.688** | **0.702** | **0.629** |
| Vegas favorite | 187 | 0.658 (0.602–0.711) | 0.667 | 0.724 | 0.694 | 0.723 | 0.607 |

\*Always-home predicts probability 1 for every game, so its log loss (16.75) is meaningless; report it as n/a.

XGBoost confusion matrix (rows = actual, columns = predicted):

| | Pred. away win | Pred. home win |
|---|---|---|
| **Actual away win** | 78 | 54 |
| **Actual home win** | 44 | 108 |

**Findings**
1. **XGBoost got 65.5% of 2025 games right, +12 points over always-home.** That's the only gap here larger than the noise: the CIs barely separate (0.599 vs 0.592).
2. **The test result matches CV** (0.643 CV vs 0.655 test, log loss 0.635 vs 0.629), so there's no sign of overfitting.
3. **On accuracy, XGBoost, logistic regression and Vegas are tied:** 186 vs 187 vs 187 correct, one game apart. **Vegas is still clearly better on probabilities** (log loss 0.607 vs 0.629, AUC 0.723 vs 0.702).
4. **Logistic regression got one more game right than XGBoost on 2025.** That doesn't change the choice: selection was made on CV, before 2025, and one game is noise.
5. **Away wins are harder:** XGBoost catches 71% of home wins but only 59% of away wins (78/132), which reflects home-field advantage in its predictions.
6. **SHAP:**
   - `elo_prob` and `d_elo` dominate, followed by `d_r_pts_for` (recent scoring difference). `h_elo` and `h_r_pts_against` add a little.
   - Rest days, rolling win rate and several others get **zero** importance; the depth-1 model never splits on them.
   - `elo_prob` and `d_elo` carry nearly the same information, so SHAP splits the credit between them.
7. **Calibration:** XGBoost's probabilities are reasonably calibrated but conservative: it never predicts below about 0.35 or above about 0.81, while logistic regression spreads wider.

**Caveat for the report:** 2025 results for earlier, untuned versions were viewed during development (see the 2026-11-28/29 log). This run is the single official evaluation of the frozen setup.

**Headline for the report:** *"Our tuned XGBoost model correctly predicted 65.5% of 2025 NFL games (95% CI 59.9–71.1%), 12 points above always picking the home team and level with the Vegas favorite on accuracy (65.8%), though Vegas produced better-calibrated probabilities. Elo ratings and recent scoring margin drove the predictions, and the model found no meaningful non-linear interactions."*

## Future work
The model is frozen and 2025 has been evaluated, so none of these can change the reported result. Any of them would need a **new** holdout season (e.g. 2026, once complete), or would be exploratory on 2018–2024 CV only. Everything below is available in nflverse (`load_team_stats` weekly: 138 columns; `load_schedules`: 46 columns); our cache keeps only the 10 columns we used.

Ordered by expected value:

1. **Efficiency stats (EPA, CPOE).** Rolling `passing_epa`, `rushing_epa` and `passing_cpoe`, for and against. EPA is widely found to predict NFL outcomes better than raw yards, which may be why our yardage features added nothing.
2. **Quarterback changes.** Flag games where a team's starting QB (`home_qb_id` / `away_qb_id`) differs from its recent starter. Injuries and QB changes are a major source of upsets and a likely part of Vegas's 2-point edge.
3. **Neutral sites.** Use schedules `location` = "Neutral" to catch international games. Our data only identifies the Super Bowl, so the home-field bonus is wrongly applied to London, Germany and similar games.
4. **Weather and venue.** `roof` (dome vs outdoors), `surface`, `temp`, `wind`: conditions known before kickoff. Most useful as interactions (e.g. dome team playing outdoors in the cold), which would test whether tree models finally find non-linear signal.
5. **Pressure and ball security.** Rolling sacks taken / made, QB hits, tackles for loss, takeaways, and penalties and penalty yards.
6. **Special teams.** Field-goal % (especially 40+ yards), net punting, return yards. Usually small effects, but they decide close games.
7. **Market information as features.** The point total (`total_line`) or the spread itself. This would mostly reproduce Vegas, so it's better suited to a different question ("can we beat the line?") than to ours.
8. **Modeling ideas.**
   - Tune the Elo settings (K, home bonus, off-season reversion) on CV instead of using FiveThirtyEight's defaults.
   - Predict margin of victory (regression) instead of win/loss.
   - Combine our model's probabilities with Vegas probabilities.

Report wording: *"The Vegas favorite's remaining edge, mostly in better-calibrated probabilities, likely comes from information our features don't capture: quarterback availability, injuries and play-by-play efficiency. nflverse provides EPA, starting-QB and weather data that would allow testing this on a future holdout season."*

## Completion plan (report due Dec 3)

**Phase 1: Lock the model, CV only (Nov 29–30)**
1. Elo and context flags (Codex, in progress).
2. CV comparison of feature sets base / elo / full, all three models, plus the Elo-only benchmark (Claude).
3. Rolling window: sweep it in the same CV run (earlier experiment favored 16).
4. **Freeze** feature set, window and final model (CV log-loss rule); record it here. Nothing changes after this.

**Phase 2: Final evaluation (Nov 30), Codex**

5. CV-based final-model selection step in `model.py`.
6. SHAP fix: explain probabilities for the chosen model, use all 2025 games, save the plot.
7. Save charts: confusion matrix, ROC curve, results comparison.
8. **Run on 2025 once.** This is the official result.

**Phase 3: Documentation (Dec 1)**

9. Finish the EDA notebook; record 4–5 key findings here.
10. README: replace stale results; drop the Vegas benchmark in favor of Elo-only.
11. Add `shap` to `requirements.txt`, run the tests, **commit and push**.

**Phase 4: Report and presentation (Dec 1–3)**

12. Report: problem/data, cleaning, EDA, features, validation design, model comparison and tuning, 2025 results, SHAP, limitations, takeaways.
13. Slides (about 8–10).
14. Submit by Dec 3.

**Cutoffs:** if Elo isn't working by end of Nov 30, drop it and list it as future work. No new features after Phase 1. Check whether the presentation (Nov 23 in the README timeline) already happened.

**Roles:** Codex writes code (1, 5–8, code parts of 11). Claude handles the CV comparisons and freeze (2–4), the EDA findings and README (9–10), this diary, and report and slide drafts. We decide at each freeze point, commit and submit.

### Next
- [x] Confirm Codex finished Elo + flags → run the `--cv-only` comparison (base / elo / full + window sweep).
- [x] Confirm the proposed freeze (feature set `elo`, window 5, XGBoost).
- [x] Phase 2 (Codex): selection step, SHAP fix, charts, `--final` guard.
- [x] nflverse stats + Vegas benchmark → stats not adopted (rule above); Vegas benchmark in place.
- [x] **Commit everything**, then run `python model.py --final` once (feature set `elo`). Done on `e1573cb`; results above.
- [ ] Commit `results/` (final metrics and charts) and this diary update.
- [ ] Phase 3: README results, EDA findings. Phase 4: report and slides.
- [ ] Finish EDA notebook and record its key findings here.
- [x] Logistic regression baseline with season CV → record numbers.
- [x] Add random search for HistGB (same splits, trials and metric as XGBoost).
- [x] Switch tuning score from accuracy to log loss (keep reporting accuracy).
- [x] Discuss feature enrichment (Elo) to see whether richer features separate XGBoost from the baseline.
- [x] Add a CV-based final-model selection step before the 2025 evaluation.
- [ ] Fix SHAP: explain probabilities (not hard labels) for the chosen model, use all 2025 games, save the plot.
- [ ] Save report charts: confusion matrix, ROC curve, results comparison.
- [ ] Decide on the rolling window: sweep it on CV, or document 5 as a fixed choice.
- [ ] Final 2025 evaluation, SHAP, update README results, report and slides.
