# M2a.2 Completion Report — Informed Implicit ALS Hyperparameter Exploration

> **Historical report.** Milestone scientific report from the experimental sequence. This document preserves the scientific record of a completed milestone. Some model selections or protocol interpretations were later superseded; see the Electronics and MovieLens final closures for the current consolidated conclusions.


**Benchmark id:** `M2A2_20261204T042014Z_59163d3a`
**Canonical M2a benchmark:** `M2A_20261203T224805Z_6b8e6b22` · **Diagnostic reference:** `DIAG_M2A1_20261204`
**Scope:** Validation only (`data/processed/protocol_v1/snapshots/dev_train_to_val/`, Rule B primary cohort). Final/Test were never loaded or scored.
**Date:** December 4, 2026
**Status:** Complete — 8/8 configurations trained, evaluated and diagnosed. **Negative result:** no new configuration beats the original ALS, Historical Popularity or Recent Popularity.

Working files: `experiments/electronics/m2a_2/` (gitignored: scripts, `design_declaration.json`, `stage_b_anchor.json`, `results/`, `tables/01..14_*.md`, `plots/fig1..4_*.png`, `logs/`). All numbers below are read from `results/summary.json`, `results/diag_stage{A,B}.json` and `tables/`.

> **Corrections added during M2a.3 (wording only; no number changed; original preserved in `experiments/electronics/m2a_3/pre_m2a3_corrections/m2a_2_completion_report.md`).**
> 1. The weighted user/item norm-square ratio near 1.0 at alpha 40 belongs to **run 2** (regParam 3, ratio 1.02) — and to run 7 (1.01) — not to run 3 (regParam 1, alpha 120, ratio 4.03). §1 was corrected; the §6 table already had the right values.
> 2. The 1,502 Rule A users without implicit factors are **warm users with no positive history** (verified: all 1,502 have `hist_pos_count = 0`, `hist_total_count ≥ 1`, `user_idx ≥ 0`), not cold users. §4 was corrected.

---

## 1. Executive Summary

- **Outcome.** Across the eight predeclared configurations, the best new one is run 7, `als_implicit_r64_reg1_a40_it30`, with Rule B NDCG@10 = **0.012790775**. That is **−0.000023 absolute / −0.18% relative** to the original ALS (`als_implicit_r64_reg0.05_a40`, 0.012813747). It misses the predeclared materiality threshold (+5%, ≥ 0.013454434) and has no ranking advantage over the original. All eight remain below Historical Popularity (0.014682804) and Recent Popularity (0.023814913). No configuration is degenerate.
- **Regularization.** `regParam` 1.0 is indistinguishable from 0.05 (−0.50%) and 3.0 is worse (−4.00%). It does, however, change the fitted solution a lot: the weighted user/item norm-square ratio drops from 77.5 to 1.4 at regParam 1 (run 1) and to 1.0 at regParam 3 (run 2; run 7 also reaches 1.0 with 30 iterations), and the user norm falls 1.77 → 0.66. A big change in the solution produced no ranking gain.
- **Alpha.** NDCG@10 falls monotonically as alpha rises, in both regParam columns: alpha 400 loses about 19%. Coverage@10 rises (0.032 → 0.082).
- **Iterations.** 10 → 30 iterations at the anchor: item-side stationarity residual 2.74% → 0.54%, but NDCG@10 only +0.32% vs the anchor, inside bootstrap noise (CI [−0.000376, +0.000475]).
- **Rank 32** (at the anchor): −4.56% NDCG@10 and half the coverage, but better pairwise generalization (D-vs-C AUC 0.654, win rate 61.29%).
- **Personalization.** Not re-tested by shuffle: the shuffled-user-factor diagnostic was predeclared as conditional on a material improvement and was **not triggered**. The M2a.1 evidence on the original ALS (shuffle −67%) still stands.
- **Recommendation.** Carry the **original `als_implicit_r64_reg0.05_a40` (maxIter 10)** to M2a.4/M2a.3. ALS hyperparameter exploration on this dataset is closed, as agreed beforehand.

---

## 2. Resolution of M2a.1 Documentation Discrepancies

Evidence: `experiments/electronics/m2a_2/results/preliminary_verification.json`.

1. **maxIter (10 vs 15) — documentation error, not an artifact problem.** All 14 canonical M2a train manifests, all 14 run manifests, the Spark read-back of the fitted models (`maxIter` read from the fitted model's parent) and the declaration file give `maxIter = 10` (a single distinct value across all of them). No M2a.1 code or result ever contained or checked a value of 15. The M2a.1 "15" was a wording error. Hence **N_original = 10**, and the M2a.1 "maxIter 15 → 30" proposal was in fact 10 → 30. The item-side residuals of 3.03–5.01% reported in M2a.1 were measured after 10 iterations. Because it is only a documentation error, the run continued.
2. **Activity bins are total-count bins.** For all 183,414 history users, the stored bins equal bins recomputed from total historical review count, with 0 mismatches (Rule B: 49,584 users, 0 mismatches; Rule A: 51,086 users, 0 mismatches). If the bins had been positive-count bins, 63,436 users would have been assigned differently, so the check discriminates. The code paths used by M2a.1 (`permute_user_factors_within_bins`, `by_activity_segment`) consume `history.user_activity_bins`. The only positive-count quantity is the continuous `hist_pos` correlation, which is labelled as such. The axis labels that said "Historical Positive Activity" (fig. 1 panel B, fig. 4 panel A, fig. 5 panel B) were corrected and the plots regenerated.
3. **Pooled ROC-AUC vs within-user matched win rate.** `AUC(D vs C_matched_D)` ranks all Validation-positive pairs against all sampled unobserved pairs, so it also rewards separation across users and items (popularity, norms). The within-user popularity-matched win rate `P(s_D > s_ctrl)` compares each target with a control for the same user, in the same popularity tier and within ±10% historical positive count. They are different estimands on different pair sets and are reported side by side in this report, never as like-for-like.
4. **Interpretation limits**, added to the M2a.1 report and carried through this one: (a) objective-component shares (`f_pos`, `f_unk`, `f_reg`) describe the loss at the solution and are not effective regularization strength; (b) the 96% user × item share of score variance is variance, not proof of useful signal (the shuffle test and the matched win rate speak to usefulness); (c) the Train → Validation AUC drop is a generalization gap, not by itself temporal drift.

**Preservation.** The M2a.1 report was edited by adding a correction block at the top; the original is in `experiments/electronics/m2a_1/pre_m2a2_corrections/` (with the original plots). The only changed original files are `docs/research/electronics/m2a_1_completion_report.md`, `experiments/electronics/m2a_1/make_plots.py` and three of the plot PNGs (`fig1`, `fig4`, `fig5`), as expected from the fingerprint check (§9). All M2a.1 numbers are unchanged.

---

## 3. Declared Search Design

Declared in `design_declaration.json` before any training; sha256 `fb806b2cd057090d6b357708b8b0573325d789bf29feea59ef7cbe124d30f057` (the driver refuses to run if it is modified). The file as it exists now has file sha256 `be6bcd0e…fb1b`.

- **Fixed (unchanged from M2a):** seed 42; unconstrained factors (`nonnegative=false`); binary positives rating ≥ 4, weight 1.0, `implicitPrefs=true`, history only; 10 user/item blocks, `blockSize` 4096, same Spark settings (`local[8]`, 4g driver, Arrow). `checkpointInterval=10` is inactive (no checkpoint directory, also at maxIter 30).
- **Stage A (6 runs):** rank 64 × alpha {40, 120, 400} × regParam {1.0, 3.0}, maxIter 10.
- **Stage B (2 runs):** run 7 = Stage A winner with maxIter 30; run 8 = Stage A winner with rank 32, maxIter 10. Both use the same anchor, fixed in `stage_b_anchor.json` before Stage B ran and never redefined: **run 1, `als_implicit_r64_reg1_a40`** (NDCG@10 0.012749607, no exact tie with another run).
- **Selection:** max Rule B NDCG@10, ties → lower rank → declared order. **Degeneracy flags:** D1 max user or item norm < 0.05; D2 mean fitted positive score < 0.02; D3 pooled score std on D and C_matched_D < 1e-5; D4 > 1% of 1,000 seeded users with an exact tie at the Top-10 boundary. Meaningful = non-degenerate and NDCG@10 ≥ 10 × Random (Random NDCG@10 = 7.57e-5). **Materiality:** ≥ +5% relative over the original (≥ 0.013454434).
- **Hard cap:** 8 configurations. No alpha = 2, no regParam = 8, no expansion; Stage B would have been skipped if Stage A had no valid non-degenerate configuration (not the case).
- **Bootstrap:** paired users, 2,000 replicates, seed 20261205, exploratory only.

**Shared-code change (uncommitted, minimal):**
- `src/models/als_protocol.py`: `AlsConfig.config_id` appends `_it{N}` only when `max_iter != 10` (every M2a id is unchanged); `run_training` accepts explicit `configs` (mutually exclusive with `config_ids`; duplicate ids rejected).
- `tests/test_als_protocol.py`: one new test covering both behaviours.
- Diff saved at `experiments/electronics/m2a_2/results/shared_code_diff.patch` (sha256 `dc90cc1f…4d92`).

---

## 4. All Attempted Configurations and Ranking Results

Rule B, Validation, K = 10 unless noted. Full K = 5/10/20 tables for Rule A and Rule B are in `tables/02_all_metrics_k5_10_20.md`. "Rel." = relative to the original ALS.

| Run | Config | Run id | NDCG@5 | NDCG@10 | NDCG@20 | R@10 | P@10 | Cov@10 | Δ vs original | Rel. | Degenerate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | r64 reg1 a40 it10 | `20261204T042329Z_5dc5bb02` | 0.010243 | 0.012749607 | 0.015764 | 0.019004 | 0.004399 | 0.0348 | −0.000064 | −0.50% | no |
| 2 | r64 reg3 a40 it10 | `20261204T042353Z_3c4bfe8b` | 0.009802 | 0.012301600 | 0.015185 | 0.018816 | 0.004310 | 0.0411 | −0.000512 | −4.00% | no |
| 3 | r64 reg1 a120 it10 | `20261204T042417Z_c3d461b8` | 0.009666 | 0.012035701 | 0.014906 | 0.018065 | 0.004173 | 0.0527 | −0.000778 | −6.07% | no |
| 4 | r64 reg3 a120 it10 | `20261204T042440Z_bc8f0982` | 0.009611 | 0.012140646 | 0.015207 | 0.018495 | 0.004249 | 0.0607 | −0.000673 | −5.25% | no |
| 5 | r64 reg1 a400 it10 | `20261204T042504Z_84e13dbe` | 0.008183 | 0.010378439 | 0.013038 | 0.015998 | 0.003679 | 0.0721 | −0.002435 | −19.01% | no |
| 6 | r64 reg3 a400 it10 | `20261204T042528Z_5475cd81` | 0.008267 | 0.010414062 | 0.013195 | 0.016019 | 0.003658 | 0.0819 | −0.002400 | −18.73% | no |
| 7 | r64 reg1 a40 **it30** | `20261204T042918Z_80544c20` | 0.010378 | **0.012790775** | 0.015976 | 0.019268 | 0.004389 | 0.0386 | −0.000023 | −0.18% | no |
| 8 | **r32** reg1 a40 it10 | `20261204T042941Z_844253e1` | 0.009799 | 0.012230037 | 0.015420 | 0.018300 | 0.004223 | 0.0195 | −0.000584 | −4.56% | no |
| ref | original r64 reg0.05 a40 it10 | M2a | 0.010330 | 0.012813747 | 0.015690 | 0.018988 | 0.004403 | 0.0317 | 0 | 0% | no |
| ref | Historical Popularity | M2a | 0.012836 | 0.014682804 | 0.021580 | 0.018934 | 0.004758 | 0.0003 | +0.001869 | +14.59% | — |
| ref | Recent Popularity | M2a | 0.020086 | 0.023814913 | 0.028348 | 0.034482 | 0.007381 | 0.0003 | +0.011001 | +85.85% | — |

- **Ranking (Rule B NDCG@10):** 7 > 1 > 2 > 8 > 4 > 3 > 6 > 5. The ranking among the new ones is not a selection among distinguishable models: runs 7, 1 and the original lie within 0.5% of each other.
- **Failures / skips / attempts:** none. All eight trained on the first attempt; Stage B was not skipped; no configuration was retried or added. Both stages used the same anchor (run 1).
- **Rule A vs Rule B:** Rule A was generated once and Rule B derived; values agree to within ~0.4% for every configuration (`tables/02`). Rule A has 1,502 users with no implicit factor: these are warm users (they have historical reviews) with no positive history (all ratings ≤ 3), not cold users (the separate cold-user cohort has 5,261 users with no history); they are handled with the Historical Popularity fallback (15,020 slots). Rule B has no fallback (0 users, 0 slots) (`tables/11`).
- **Item tiers (K = 10 target recall and slot share, `tables/09`):** head 1%, mid-tail 19%, tail 80%. Tail recall is ≈ 0 for every configuration. The original ALS spends 90.1% of slots on head items; stronger regularization or higher alpha shifts slots to the mid-tail (run 2: 18.9%, run 6: 22.6%) but target recall in the head drops by more than the mid-tail gains. Rank 32 is the most head-concentrated (95.6%).
- **Activity (`tables/10`, total-historical-review-count bins).** Run 7 improves over the anchor in the 5–9, 10–19 and 20+ bins (0.01280 / 0.01260 / 0.01075 vs 0.01251 / 0.01168 / 0.01038) and loses in the 1–2 and 3–4 bins. Recent Popularity leads every bin.

---

## 5. Comparison Against Canonical M2a Configurations and Popularity Baselines

Sixteen implicit-ALS configurations are now on record (8 from M2a, 8 new) (`tables/03_vs_canonical_m2a.md`, Rule B NDCG@10):

| Benchmark | Config | NDCG@10 | Cov@10 | Rel. vs original |
|---|---|---|---|---|
| M2a | r64 reg0.05 a40 it10 (**original best**) | 0.012813747 | 0.0317 | 0% |
| M2a.2 | r64 reg1 a40 it30 (run 7) | 0.012790775 | 0.0386 | −0.18% |
| M2a | r64 reg0.2 a40 it10 | 0.012763869 | 0.0321 | −0.39% |
| M2a | r32 reg0.05 a10 it10 | 0.012751338 | 0.0097 | −0.49% |
| M2a.2 | r64 reg1 a40 it10 (run 1) | 0.012749607 | 0.0348 | −0.50% |
| … | (remaining M2a configurations and runs 2–6, 8 at −1.5% to −19%) | | | |

Against the baselines: the original ALS is 12.7% below Historical Popularity and 46.2% below Recent Popularity. The best new configuration is 12.9% / 46.3% below. No ALS configuration comes within 12% of Historical Popularity.

**Exploratory paired-user bootstrap** (Rule B per-user NDCG@10, 49,584 users, 2,000 replicates, seed 20261205, percentile 95% intervals; **exploratory, not confirmatory**; run 7 was selected after seeing the results, so these intervals are post-selection and optimistic for run 7; `tables/14_exploratory_bootstrap.md`, `plots/fig4_exploratory_bootstrap.png`):

| Comparison (A − B) | mean diff | 95% CI | Relative | Discordant users | A better among discordant |
|---|---|---|---|---|---|
| Run 7 vs original ALS | −0.000023 | [−0.000502, +0.000469] | −0.18% | 2,393 | 49.1% |
| Run 7 vs Recent Popularity | −0.011024 | [−0.012118, −0.009987] | −46.29% | 4,888 | 35.2% |
| *Supplementary, not predeclared:* run 7 vs its anchor (run 1) | +0.000041 | [−0.000376, +0.000475] | +0.32% | 2,233 | 49.4% |

The interval for run 7 vs the original contains zero (no distinguishable difference, in either direction). Run 7 is clearly below Recent Popularity.

---

## 6. Objective and Score-Distribution Diagnostics

Same samples and matching rules as M2a.1 (seeds 101/102/103/104). Reproducing the original ALS with this code returns the stored M2a.1 values exactly (max relative difference 0.0), so the reuse is verified. Raw `L_total` values are **not comparable across settings** (alpha and regParam change the objective) and are shown only for transparency (`tables/04`, `05`, `06`).

| Config | f_pos / f_unk / f_reg | User/item weighted norm² ratio | Mean user / item norm | Item-side residual | AUC A vs C | AUC D vs C | Drop | Matched win rate | AUC D vs E | % D scores < 0 | ρ(item score, hist pop) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| original | 80.9 / 17.9 / 1.30% | 77.5 | 1.770 / 0.057 | 3.34% | 0.9777 | 0.6315 | 0.346 | 59.94% | 0.5274 | 31.9% | 0.923 |
| 1 (reg1 a40) | 79.4 / 15.8 / 4.81% | 1.43 | 0.657 / 0.155 | 2.74% | 0.9783 | 0.6353 | 0.343 | 60.12% | 0.5281 | 31.5% | 0.914 |
| 2 (reg3 a40) | 77.5 / 12.1 / 10.32% | 1.02 | 0.587 / 0.169 | 2.12% | 0.9792 | 0.6424 | 0.337 | 60.24% | 0.5304 | 30.6% | 0.911 |
| 3 (reg1 a120) | 67.6 / 28.2 / 4.23% | 4.03 | 1.092 / 0.227 | 3.37% | 0.9892 | 0.6411 | 0.348 | 60.06% | 0.5296 | 31.0% | 0.931 |
| 4 (reg3 a120) | 65.6 / 25.7 / 8.73% | 1.38 | 0.825 / 0.304 | 2.27% | 0.9894 | 0.6474 | 0.342 | 60.25% | 0.5318 | 30.4% | 0.924 |
| 5 (reg1 a400) | 46.7 / 50.3 / 3.01% | 3.52 | 1.326 / 0.412 | 1.37% | 0.9970 | 0.6430 | 0.354 | 59.33% | 0.5312 | 30.6% | 0.918 |
| 6 (reg3 a400) | 46.1 / 46.7 / 7.23% | 2.30 | 1.182 / 0.463 | 1.82% | 0.9971 | 0.6493 | 0.348 | 59.66% | 0.5331 | 29.9% | 0.915 |
| 7 (reg1 a40 it30) | 78.5 / 16.7 / 4.83% | 1.01 | 0.600 / 0.189 | 0.54% | 0.9790 | 0.6420 | 0.337 | 60.91% | 0.5275 | 30.9% | 0.920 |
| 8 (r32 reg1 a40) | 84.8 / 12.0 / 3.25% | 1.42 | 0.552 / 0.102 | 2.96% | 0.9592 | 0.6541 | 0.305 | 61.29% | 0.5300 | 27.3% | 0.908 |

How to read this (keeping the three distinctions from §2):
- **Objective-component shares vs effective regularization strength.** `f_reg` rose from 1.3% to 3–10% with regParam ≥ 1, but the more informative signature of regularization strength is how the solution changed: for the alpha-40 runs the mean user norm shrank by 63–67% (1.77 → 0.66 / 0.59) and the user/item weighted norm-square balance went from 77.5 to ≈ 1.0–1.4. The original's tiny `f_reg` share therefore hid a solution whose user side was very lightly shrunk, yet making it heavier gave no ranking gain.
- **Interaction variance vs useful signal.** Stronger regularization and higher alpha do not change the high user × item interaction character of the scores; they move the fitted-positive score level (mean 0.30 → 0.67 at alpha 400). Higher alpha raises the Train AUC to 0.997 while Validation AUC rises only to 0.65, so the higher fit is mostly not useful out-of-sample.
- **Generalization gap vs temporal drift.** The gap (A-vs-C minus D-vs-C) is 0.30–0.35 everywhere and is smallest for rank 32 and run 7 (0.305, 0.337). The popularity-recency association is unchanged (ρ with recent 90-day popularity 0.40–0.44 for every configuration). These figures do not by themselves identify temporal drift as the cause.
- Pooled D-vs-C AUCs (0.63–0.65) are not comparable with matched win rates (59–61%). Both move together weakly and neither tracks NDCG@10 (e.g. run 6 has the highest D-vs-C AUC among the rank-64 runs but the second-lowest NDCG@10).
- Higher alpha also pushes the positive-vs-low-rating AUC (D vs E) from 0.527 to 0.533 at best. Even the best configuration barely separates future positives from future low ratings.

**Plots:** `plots/fig1_ranking_all_configs.png`, `fig2_alpha_regularization_response.png`, `fig3_generalization_and_convergence.png`, `fig4_exploratory_bootstrap.png`.

---

## 7. Iteration-Count and Rank Checks

Run 7 and run 8 are compared with their **exact anchor** (run 1), never with the original (`tables/07_convergence_and_rank_vs_anchor.md`).

| Quantity | Anchor (run 1) | Run 7 (it30) | Δ | Run 8 (r32) | Δ |
|---|---|---|---|---|---|
| NDCG@10 | 0.0127496 | 0.0127908 | +4.1e-05 (+0.32%) | 0.0122300 | −5.2e-04 (−4.07%) |
| NDCG@5 / @20 | 0.010243 / 0.015764 | 0.010378 / 0.015976 | +0.000135 / +0.000212 | 0.009799 / 0.015420 | −0.000444 / −0.000344 |
| Recall@10 | 0.019004 | 0.019268 | +0.000263 | 0.018300 | −0.000704 |
| Coverage@10 | 0.0348 | 0.0386 | +0.0038 | 0.0195 | −0.0153 |
| Item-side residual | 2.74% | 0.54% | −2.20 pp | 2.96% | +0.22 pp |
| User-side residual | 1.4e-08 | 1.5e-08 | — | 1.6e-08 | — |
| Weighted user/item norm² ratio | 1.43 | 1.01 | −0.42 | 1.42 | ≈ 0 |
| Positive MSE (unweighted) | 0.5807 | 0.5695 | −0.011 | 0.6745 | +0.094 |
| AUC D vs C | 0.6353 | 0.6420 | +0.0066 | 0.6541 | +0.0188 |
| Matched win rate | 60.12% | 60.91% | +0.79 pp | 61.29% | +1.17 pp |

- **Iterations.** Thirty iterations reach the exact alternating fixed point much better (item-side residual 0.54%) and balance the factor scales, with a small positive ranking effect that is inside noise (CI [−0.000376, +0.000475]). Convergence was not the limiting factor for ranking quality. The user-side residual of ~1e-8 at both iteration counts is expected: users are solved last, so the item-side residual is the informative one.
- **Rank.** Halving the rank improves the sampled-pair generalization (AUC gap 0.305, win rate 61.29%) but not the Top-10 ranking: NDCG@10 −4.07% vs the anchor (−4.56% vs the original), and the catalogue coverage halves to 0.0195. The head-slot share rises to 95.6%. This agrees with M2a, where rank 32 at alpha 40 was also −4.7% to −4.9%.
- **Cost:** run 7 took 62.7 s of training vs 26.0 s for the anchor (+2.4×); run 8 took 8.1 s.

---

## 8. Personalization Evidence for the Selected Configuration

The predeclared rule was to repeat the shuffled-user-factor diagnostic (seed 42, within-bin derangement) only if the best new configuration improved materially on the original ALS. It did not (−0.18% vs the +5% threshold), so the diagnostic was **not run** (recorded as "not triggered" in `results/summary.json`).

Evidence available for the **preferred** (original) configuration comes from M2a.1: shuffling user factors within total-count bins cut NDCG@10 by 67.24% (0.012814 → 0.004198), with a paired bootstrap difference of +0.008615 (95% CI [+0.007956, +0.009287]); the matched win rate was 59.94% vs 50.86% when shuffled. This supports the claim that the original ALS contains user-specific signal (it is not just popularity). It does not mean that this signal is large: the model remains below Historical Popularity and far below Recent Popularity, and the matched win rate (≈ 60%) is modest.

For the new configurations, the available personalization evidence is the matched win rate (59.3% to 61.3%) and the D-vs-C AUC (0.632–0.654). Both are higher for the more strongly regularized or low-rank models than for the original, but this improvement did not translate into Top-10 NDCG, so it was not used for selection.

---

## 9. Numerical Verification, Tests and Computational Costs

- **Parameter propagation:** the fitted Spark model's parent read back the intended `rank`, `regParam`, `alpha`, `maxIter`, seed 42, `implicitPrefs=True`, `nonnegative=False` for all eight runs (`tables/13`). Run 7 read back `maxIter=30`, and run 8 `rank=32`.
- **Factor integrity:** the export round trip is exact for all eight; 180,118 users and 60,835 items have factors in every run (item factor coverage 99.41%, target factor coverage 99.45%); objectives are finite.
- **Numerical score checks:** max |Spark prediction − factor dot product| ≤ 2.9e-07; normal-equation residual (weighted λ, max) ≤ 6.4e-08 (the unweighted-λ control is 5e-3 to 9e-2, so the check discriminates); independent float64 Top-K recomputation for 60 users: **0 list mismatches** in all eight; max relative float32-vs-float64 score error ≤ 1.7e-07. Apple Accelerate floating-point warnings (291 per run) are recorded and benign (inputs finite, results verified).
- **Cost per configuration** (`tables/12_costs.md`): Spark fit 6.8–21.6 s for 10 iterations (run 7: 58.3 s); JVM peak RSS 1.8–2.5 GiB; factor files 59.7 MiB (rank 64) / 30.3 MiB (rank 32); Rule A scoring ≈ 22 s; metrics 0.3 s; float64 check ≈ 0.5 s; diagnostics ≈ 3.7 s. Total new Spark compute ≈ 3 min; full consolidated analysis (bootstrap and tables) 68 s.
- **Commands (exact forms):**
  - `python experiments/electronics/m2a_2/make_declaration.py` and `select_anchor.py`, `verify_prelim.py`, `fingerprint_originals.py write …`
  - Training, in the Docker image (`/tmp/dk.sh`): `python experiments/electronics/m2a_2/train_m2a2.py A`, then `… train_m2a2.py B`
  - Evaluation (`benchmark-als --benchmark-id M2A2_20261204T042014Z_59163d3a --config-ids <ids>` through `src.pipeline`) per stage, logs in `logs/eval_stage_{A,B}.log`
  - `uv run python experiments/electronics/m2a_2/run_diag.py …` per stage, then `uv run python experiments/electronics/m2a_2/analyze_m2a2.py`
  - The analysis script was run twice (the second run, after a figure legend fix, removed and regenerated the single `summary.json`; the bootstrap is seeded so results are identical).
- **Tests:** focused `tests/test_als_protocol.py` host 18 passed / 6 skipped, Docker 24 passed. Regression suite after the change: host `uv run pytest -q` **108 passed, 22 skipped** (baseline 107/22 + the new test); Docker `python -m pytest -q` **130 passed** (baseline 129); `compileall src` OK.
- **Provenance:** git HEAD `576a52fe1335a814d83b553e2f9d5a17bae8895a`; working tree not clean: modified `src/models/als_protocol.py` and `tests/test_als_protocol.py` only (no commits made). Every new run manifest records `git_dirty=True` and the same revision. sha256 of modified files: `als_protocol.py` `ee6e5b13…fe46`, `test_als_protocol.py` `3dcac5d9…1335`. MLflow experiment `protocol_v1_benchmark` contains all eight runs.
- **Preservation:** fingerprint verification against `results/original_fingerprints_before.json` (245 hashed files; Final/Test directory stat-only, 15 files): missing 0; changed: only the five intentionally corrected M2a.1 documentation/plot files (`m2a_1_completion_report.md`, `make_plots.py`, `fig1`, `fig4`, `fig5` PNGs); **Final/Test changed: none**. All original M2a run directories and factor artifacts are unchanged.
- **Benchmark summary:** the existing `benchmark-als` CLI evaluated the new configurations per run; a combined cross-benchmark summary run was not created, to avoid touching the M2a `als_benchmark` summary. The consolidated tables are produced by `analyze_m2a2.py` (`results/summary.json`).

---

## 10. Preferred Implicit ALS Configuration

**`als_implicit_r64_reg0.05_a40` (maxIter 10, seed 42), the original M2a best (benchmark `M2A_20261203T224805Z_6b8e6b22`).**

Reasons: no new configuration is better on the primary metric (best new −0.18%, indistinguishable by bootstrap); it is the simplest and cheapest (maxIter 10, about 20–26 s of training per configuration vs 63 s for run 7); and its personalization is documented in M2a.1. If a more strongly converged and better balanced model were wanted for a different purpose (e.g. as a component of M2a.3 or a hybrid), run 7 (`als_implicit_r64_reg1_a40_it30`) is the only credible alternative: it is equivalent in NDCG@10, has coverage 0.0386 vs 0.0317, a lower item-side residual (0.54%) and a better recall@20, but it has 2.4× the cost and no demonstrated ranking benefit. This is a note, not a selection.

### Answers to the eight questions

1. **Does stronger regularization help?** No. regParam 1.0 vs 0.05 at alpha 40: −0.50%; regParam 3.0: −4.00%. At alpha 120 and 400, regParam 3 vs 1 differs by +0.9% and +0.3% (within noise). The solution changes strongly (norm balance 77.5 → 1.0–1.4) but the ranking does not.
2. **Does alpha help?** No. At alpha ≥ 120 NDCG@10 falls (−6% at 120, −19% at 400) even though Train AUC reaches 0.997 and coverage reaches 0.08. Alpha 40 is the best value tested (alpha 10 and 40 in M2a, 120 and 400 now; the alpha grids differ by regParam, see `tables/08_alpha_by_reg_ndcg10_rank64_it10.md`).
3. **Was the original grid's insensitivity specific to its narrow region?** The results suggest it was not. Widening regParam to 1–3 and alpha to 120–400 gives the same or worse NDCG@10 in the neighbourhood, so the flatness is not a narrow-region artefact. The best value lies at about alpha 40 and low-to-moderate regParam, and the response is flat around it (0.01276–0.01281 over regParam 0.05–1.0).
4. **Do more iterations matter?** They improve convergence (item residual 2.74% → 0.54%, norm balance 1.43 → 1.01) but their ranking effect (+0.32%) is inside the noise. Convergence was not the cause of the gap to the popularity baselines.
5. **Does rank 32 help?** It improves sampled-pair generalization (matched win rate 61.29%, AUC gap 0.305) and costs less, but loses 4.07% NDCG@10 vs the anchor and halves coverage. No.
6. **Is there evidence of personalization?** Yes for the original ALS (M2a.1 shuffle: −67%; matched win rate 59.94% vs 50.86% shuffled). The new configurations show similar matched win rates (59.3–61.3%). The shuffle was not repeated (not triggered). The amount of signal is modest.
7. **Does any configuration outperform the original, Historical Popularity or Recent Popularity?** No. Best new: −0.18% vs original, −12.9% vs Historical Popularity, −46.3% vs Recent Popularity (CI for the last [−0.012118, −0.009987]).
8. **Which configuration to carry to M2a.4?** The original `als_implicit_r64_reg0.05_a40` (see above).

---

## 11. Remaining Limitations and Readiness for M2a.3

**Limitations**
- Single seed (42); differences below ~1% (the whole top of the table) cannot be separated from initialization variance, and the bootstraps only account for user sampling, not seeds. They are exploratory, with post-selection optimism for run 7.
- Validation only, single temporal window: no Final/Test confirmation, and no claim of generalization beyond this split.
- Static ALS without recency against a Recent Popularity baseline that uses 90-day recency: the 46% gap cannot be closed by the hyperparameters explored here, and its cause (missing temporal signal vs model class) was not isolated.
- The grid is a small factorial, not a search: no configuration between alpha 40 and 120, no regParam between 0.2 and 1, no rank above 64. By agreement, no expansion follows.
- Statistics such as AUCs and win rates come from sampled pairs of specific populations; the objective values are only comparable within the same setting.
- Provenance: the code change that supports this milestone is not committed (git dirty), recorded above by diff and file hashes.
- `evaluate_benchmark` summary: the new runs are not part of the M2a `als_benchmark` summary run.

**Readiness for M2a.3.** Ready. The pipeline, protocol, artifacts and diagnostics all work and are verified, the Spark and NumPy numerics agree, and the original M2a and M2a.1 artifacts and Final/Test files are preserved. The conclusion for the next milestone is that a static implicit ALS with these objective settings sits 12–13% below Historical Popularity and 46% below Recent Popularity on this dataset. The remaining gap should be addressed by changing the information used (time/recency, feedback representation, other model families), not by more ALS hyperparameter tuning. Hyperparameter exploration of ALS is closed on this dataset, as agreed before the run.
