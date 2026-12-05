# M2b completion report: model freezing, final-history refit and held-out Test evaluation

> **Historical report.** Milestone scientific report from the experimental sequence. This document preserves the scientific record of a completed milestone. Some model selections or protocol interpretations were later superseded; see the Electronics and MovieLens final closures for the current consolidated conclusions.


Benchmark id `M2B_20261204T061340Z_f00e2aba`. Evaluation declaration sha256 `5f17d98c7729a55a14fcdb163c1754f4c3faca3f4ced87dd9fdc8cd235483306`.
Dataset: Amazon Electronics, Protocol v1, final snapshot `final_trainval_to_test`. Internal report: nothing here contains raw data or user-level records.

## 1. Executive summary

The frozen model set was refit on the final history (all interactions before 2014-04-01) and evaluated once on the held-out Test cohorts. No model, configuration or selection was changed after the declaration, and no Test number was seen before it. Every stage ran once and succeeded; no model failed and no correctness rerun was needed.

**Result on the primary metric (Test, Rule B, 48,856 users, NDCG@10):**

| Rank | Model | Test NDCG@10 | Validation NDCG@10 | Relative change |
|---:|---|---:|---:|---:|
| 1 | Recent Popularity (90d) | 0.020475 | 0.023815 | -14.02% |
| 2 | Hybrid beta=0.10 | 0.019089 | 0.021560 | -11.46% |
| 3 | Historical Popularity | 0.016151 | 0.014683 | +10.00% |
| 4 | Temporal ItemKNN | 0.013269 | 0.010734 | +23.62% |
| 5 | Implicit ALS | 0.012716 | 0.012814 | -0.76% |
| 6 | Random | 0.000122 | 0.000076 | +61.55% |
| 7 | Explicit ALS (raw) | 0.000120 | 0.000220 | -45.30% |

Answers to the seven pre-declared questions (criteria in section 2; details in sections 4 to 9):

1. **Recent Popularity keeps its advantage over Historical Popularity: yes, but smaller.** +0.004324 NDCG@10 (+26.78%, paired 95% interval +23.17% to +30.71%), versus +62.2% on Validation. Recent Popularity fell 14.0%, Historical Popularity rose 10.0%.
2. **Implicit ALS stays below both popularity baselines: yes.** -37.90% against Recent Popularity (interval -41.46% to -33.94%) and -21.27% against Historical Popularity (Validation: -12.73%).
3. **Temporal ItemKNN keeps its mid-tail and tail retrieval: yes.** Target-level recall@10 on mid-tail 0.0155 (Validation 0.0113) and tail 0.0043 (0.0040). The popularity baselines recommend only head items, so their recall there is exactly zero by construction. ItemKNN head recall is far lower (0.0507 against 0.1476 for Recent Popularity).
4. **The hybrid keeps its Validation relationship to Recent Popularity on the primary metric: yes.** It stays below it on NDCG@10: -6.77% (interval -9.75% to -4.08%), against -9.47% on Validation. It remains above Historical Popularity. (On Test Rule B NDCG@20, P@20, and R@20, the frozen hybrid is marginally higher than Recent Popularity.)
5. **Activity-segment findings reproduce in broad terms.** Recent Popularity is first in all five segments on Test. The Validation observation that the hybrid matched Recent Popularity among users with 10 or more interactions did not reproduce: on Test the hybrid is below it in every segment, although the intervals touch zero in the three heaviest segments. Segment orders of the five non-trivial models were unchanged in the 1-2, 5-9 and 20+ segments; in 3-4 Historical Popularity moved above Implicit ALS, and in 10-19 Recent Popularity moved above the hybrid while ItemKNN moved above Historical Popularity.
6. **User + Item Bias (lambda=5) stays preferable to raw Explicit ALS: yes.** Test RMSE 1.0926 against 1.3869 for raw Explicit ALS (+26.93% worse) and 1.1701 for Global Mean (-6.62%). Raw Explicit ALS is worse than Global Mean on both splits.
7. **The model ranking is largely stable across the two windows.** Spearman 0.929, Kendall tau 0.810; 2 of 21 pairwise orders reverse. The top three are identical (Recent Popularity, Hybrid, Historical Popularity). The two reversals are Random against raw Explicit ALS (both about 1.2e-4, indistinguishable) and Implicit ALS against Temporal ItemKNN (+0.000553 for ItemKNN, post-hoc interval -0.000189 to +0.001299, which contains zero).

**Conclusion.** The pre-Test choice is confirmed. Recent Popularity is the best ranker on held-out data and User + Item Bias (lambda=5) is the best rating predictor. No collaborative or hybrid model beat Recent Popularity on the primary Test NDCG@10 metric (Test Rule B NDCG@20 is marginally higher for the frozen hybrid, 0.024296 vs 0.024231, with higher P@20 and R@20, while Test Rule A NDCG@20 is 0.024214 vs 0.024272). The frozen selection is unchanged.

## 2. Frozen declaration and provenance

The declaration is `experiments/electronics/m2b/evaluation_declaration.json`, created by `make_declaration.py` (Stage A) before any Test target or metric was loaded. It is hashed (sha256 of the sorted-key JSON without its own hash field) and the hash is embedded. The declaration also enforces the sha256 of every `src/**/*.py` file and of the four driver scripts (`m2b_lib.py`, `fit_final_als.py`, `fit_final_host.py`, `run_m2b.py`); each stage re-verifies them before running.

**Provenance**

- Git revision `a58f39bf83c8cdb323dde1ed6a8c267dd8cd2bee`; working tree dirty in exactly two files (the shared-code change below). The patch is saved in `results/code_state/shared_code_change.patch`. Nothing was committed.
- Dataset fingerprint `af3e7686df7ba4d1ea617197cc5e236c761367e86626c7d9246ac2fc79e36358` (identical for both snapshots). Final mapping version `84f8ecef49741a864bac49092a680eea8a8052dfa024812a9a8543e62ccbb56d`.
- M2a.4 checkpoint verified against its recorded hashes (declaration `0779aa4d...`, hybrid run `20261204T053157Z_eecf43e2`); M2a.3 checkpoint (KNN run `20261204T045842Z_48ec1b4d`); M1.2 baselines (`20261203T222701Z_42e47b17`); M2a (`M2A_20261203T224805Z_6b8e6b22`).
- The three ALS selections were re-derived from the stored Validation ledger and equal the stored ones.
- Docker image `amazon-recommender:dev` `sha256:2ad43542ea6e...` (full id in `results/docker_image_id.txt`).

**Frozen model set**

| Role | Model | Frozen configuration | Validation value used |
|---|---|---|---:|
| Ranking | Random | seed 42 | 7.57e-5 |
| Ranking | Historical Popularity | frozen order | 0.014683 |
| Ranking | Recent Popularity | 90-day window | 0.023815 |
| Ranking | Explicit ALS | `als_explicit_r64_reg0.05` | 0.000220 |
| Ranking | Implicit ALS | `als_implicit_r64_reg0.05_a40` (rank 64, regParam 0.05, alpha 40, maxIter 10, seed 42) | 0.012814 |
| Ranking | Temporal ItemKNN | `itemknn_L200_g10_hl365` | 0.010734 |
| Ranking | Hybrid | beta=0.10, equal ALS and ItemKNN weights, depth 200 per source | 0.021560 |
| Rating | Global Mean | | RMSE 1.156891 |
| Rating | User + Item Bias | lambda=5 | RMSE 1.084664 |
| Rating | Explicit ALS | `als_explicit_r64_reg0.2` | RMSE 1.417177 |

The ranking and rating Explicit ALS configurations differ, so both were refit. Fallback: Historical Popularity for collaborative models without history or factors. Standalone popularity models keep their baseline semantics for all cohorts, cold users included.

**Pre-declared analysis plan (summarised from the declaration)**

| Q | Criterion |
|---|---|
| Q1 | Recent > Historical Popularity on Test Rule B NDCG@10 |
| Q2 | Implicit ALS below both Recent and Historical Popularity |
| Q3 | ItemKNN mid-tail and tail target-level recall@10 positive, above Recent and Historical Popularity, and slot share > 0 |
| Q4 | Hybrid below Recent Popularity on Test (Validation gap -9.47% compared with Test gap) |
| Q5 | Segment-by-segment sign and order of model differences versus Recent Popularity, descriptive intervals |
| Q6 | User + Item Bias clipped RMSE below raw Explicit ALS and Global Mean |
| Q7 | Model ranking on both splits, rank correlation and every pairwise reversal |

**Shared-code change (the only tracked-file change).** `src/models/als_protocol.py` gained `FINAL_SNAPSHOT_ID`, `assert_training_snapshot` and an explicit `allow_final=False` opt-in that is passed through `factors_from_frames`, `export_factors`, `train_and_export_one` and `run_training`; without the opt-in the trainer still refuses anything but the Development snapshot. Two tests were added to `tests/test_als_protocol.py`.

**Isolation evidence.** An audit-hook guard (Python `open` and `pyarrow.parquet.read_table`) forbade the Final `evaluation/` directory and the Development artifacts during Stages B1 and B2: zero blocked attempts, zero opens under those paths (`results/stage_b1_als_training_ledger.json`, `results/stage_b2_host_fit_and_verification.json`). The stat fingerprints (size, mtime, ctime) of the Final evaluation files were unchanged between declaration and the start of Stage C. Stage C blocked Development paths, and no attempt was recorded. The guard does not see Spark's JVM; the history-only loader and the explicit path list cover that limit. The frozen model set was logged to MLflow (`protocol_v1_final_test`, run `586fbb4e7d4246caa0703c8b78e44a92`) before any Test output existed.

**Harness gate before Test.** The Stage C code path was first run on the Development snapshot with the stored Development artifacts and reproduced every stored Validation result: bit-exact for the popularity models, ItemKNN and hybrid, and within 1e-12 for ALS (`results/replay_validation_20261204T061333Z.json`, all gaps 0.0). The Development ItemKNN graph was also rebuilt and matched the stored content fingerprint. This gate was rerun once on the exact frozen scripts after a cosmetic unused-import cleanup (the earlier passing run was discarded and its log moved to `logs/superseded/`).

**One imprecision in the declaration.** The confounder list describes the Test window as "the following quarter". The protocol (`docs/research/evaluation_protocol.md`) defines it as `t >= 2014-04-01`, observed through 2014-07-23, i.e. about 114 days against 90 days for Validation. This does not affect any frozen choice, but the window length is a confounder (section 6).

## 3. Final-history population and refit details

History component only, via the history-only loader. Observed values equal the expected ones.

| Quantity | Value |
|---|---:|
| History interactions | 1,521,110 |
| Positive interactions | 1,218,866 |
| Users / items | 188,872 / 62,396 |
| Cutoff | 2014-04-01T00:00:00Z (1396310400) |
| Recent window | 1388534400 to 1396310400 (141,942 positive ratings) |
| Global mean | 4.215612283135342 (equals the history manifest) |

Development factors, graphs, statistics and mappings were not reused, and all Development artifacts were left untouched (539 hashed and 39 stat-only originals re-verified unchanged at the end).

| Component | Result |
|---|---|
| Popularity orders | historical and recent orders equal the frozen orders; max history timestamp before the cutoff |
| User + Item Bias (lambda=5) | converged in 18 iterations (max change 9.66e-7 < 1e-6), objective monotone non-increasing, 2,012,016 bytes |
| Explicit ALS r64 reg0.05 | fit 25.40 s; 188,872 users and 62,396 items with factors; Spark/NumPy score agreement max abs diff 2.26e-6 |
| Explicit ALS r64 reg0.2 | fit 21.76 s; full coverage; agreement 1.86e-6 |
| Implicit ALS r64 reg0.05 a40 | fit 20.51 s; 186,913 users with factors (the 1,959 users without positive history have none); item coverage 0.9970; agreement 8.4e-8 |
| Temporal ItemKNN graph | L=200, gamma=10, 6,377,565 edges, 62,198 of 62,396 items with a neighbour; content fingerprint `62e9f256...`; round trip and 25 sampled sources verified (0 mismatches) |

The hybrid uses the newly fitted final ALS and ItemKNN. Artifact identity (sha256 of each file), mapping compatibility, configs, factor coverage and normal-equation residuals were verified by the existing checks, and the manifest of final models is `artifacts/protocol_v1/final_models/final_trainval_to_test/M2B_20261204T061340Z_f00e2aba/models_manifest.json` (sha256 `fb439f43...`).

## 4. Complete Test ranking results

Populations matched the declaration exactly: Rule B 48,856 users and 107,752 targets; Rule A 49,928 users and 111,324 targets; 3,511 cold users with 19,665 targets; catalog 62,396. Oracle P@10: Rule B 0.215916, Rule A 0.218284; expected-random P@10 3.535277e-5 (Rule B). Rule A Top-20 was generated once and Rule B derived from it; the derivation equals direct generation for every model.

**Complete Test ranking metrics, Rule B (macro over 48,856 users)**

| Model | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Coverage@10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Random | 0.000049 | 0.000116 | 0.000087 | 0.000041 | 0.000215 | 0.000122 | 0.000034 | 0.000347 | 0.000162 | 0.9996 |
| Historical Popularity | 0.005833 | 0.011964 | 0.011846 | 0.005418 | 0.023969 | 0.016151 | 0.004117 | 0.036474 | 0.019946 | 0.0003 |
| Recent Popularity (90d) | 0.009436 | 0.021137 | 0.016442 | 0.007174 | 0.032308 | 0.020475 | 0.005061 | 0.044545 | 0.024231 | 0.0003 |
| Explicit ALS (raw) | 0.000045 | 0.000108 | 0.000079 | 0.000043 | 0.000225 | 0.000120 | 0.000029 | 0.000301 | 0.000142 | 0.1411 |
| Implicit ALS | 0.005318 | 0.012532 | 0.010153 | 0.004296 | 0.019568 | 0.012716 | 0.003305 | 0.029875 | 0.015844 | 0.0311 |
| Temporal ItemKNN | 0.005670 | 0.013027 | 0.010985 | 0.004286 | 0.019620 | 0.013269 | 0.003097 | 0.027482 | 0.015679 | 0.7979 |
| Hybrid beta=0.10 | 0.008065 | 0.018251 | 0.015044 | 0.006611 | 0.029388 | 0.019089 | 0.005239 | 0.046584 | 0.024296 | 0.0010 |

**Complete Test ranking metrics, Rule A (secondary, 49,928 users)**

| Model | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Coverage@10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Random | 0.000048 | 0.000113 | 0.000085 | 0.000040 | 0.000210 | 0.000120 | 0.000034 | 0.000343 | 0.000160 | 0.9997 |
| Historical Popularity | 0.005880 | 0.011931 | 0.011837 | 0.005466 | 0.023880 | 0.016132 | 0.004163 | 0.036442 | 0.019957 | 0.0003 |
| Recent Popularity (90d) | 0.009518 | 0.021087 | 0.016447 | 0.007254 | 0.032274 | 0.020494 | 0.005119 | 0.044561 | 0.024272 | 0.0003 |
| Explicit ALS (raw) | 0.000044 | 0.000105 | 0.000078 | 0.000042 | 0.000220 | 0.000118 | 0.000028 | 0.000295 | 0.000139 | 0.1442 |
| Implicit ALS | 0.005376 | 0.012487 | 0.010179 | 0.004368 | 0.019574 | 0.012771 | 0.003368 | 0.029984 | 0.015943 | 0.0311 |
| Temporal ItemKNN | 0.005720 | 0.012971 | 0.010994 | 0.004358 | 0.019626 | 0.013312 | 0.003165 | 0.027642 | 0.015782 | 0.7979 |
| Hybrid beta=0.10 | 0.008064 | 0.018083 | 0.014966 | 0.006634 | 0.029183 | 0.019007 | 0.005261 | 0.046335 | 0.024214 | 0.0010 |

**Complete Test ranking metrics, cold users (3,511 users; separate cohort)**

| Model | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Coverage@10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Random | 0.000000 | 0.000000 | 0.000000 | 0.000028 | 0.000071 | 0.000035 | 0.000085 | 0.000298 | 0.000140 | 0.4301 |
| Historical Popularity | 0.016747 | 0.015386 | 0.022577 | 0.014099 | 0.025742 | 0.026064 | 0.010709 | 0.038649 | 0.031401 | 0.0002 |
| Recent Popularity (90d) | 0.023469 | 0.021271 | 0.027075 | 0.017459 | 0.030949 | 0.029590 | 0.013216 | 0.046829 | 0.036109 | 0.0002 |
| Explicit ALS (raw) | 0.016747 | 0.015386 | 0.022577 | 0.014099 | 0.025742 | 0.026064 | 0.010709 | 0.038649 | 0.031401 | 0.0002 |
| Implicit ALS | 0.016747 | 0.015386 | 0.022577 | 0.014099 | 0.025742 | 0.026064 | 0.010709 | 0.038649 | 0.031401 | 0.0002 |
| Temporal ItemKNN | 0.016747 | 0.015386 | 0.022577 | 0.014099 | 0.025742 | 0.026064 | 0.010709 | 0.038649 | 0.031401 | 0.0002 |
| Hybrid beta=0.10 | 0.016747 | 0.015386 | 0.022577 | 0.014099 | 0.025742 | 0.026064 | 0.010709 | 0.038649 | 0.031401 | 0.0002 |

Cold users receive Historical Popularity lists from every collaborative model (verified identical lists and metrics for Explicit ALS, Implicit ALS, ItemKNN and the hybrid), so the collaborative rows are identical there by design. Standalone Recent Popularity keeps its own semantics and is higher on that cohort. On Validation (5,261 cold users, 23,109 targets), M1.2 evaluated the three ranking baselines directly (`docs/research/electronics/m1_2_completion_report.md`: Random NDCG@10 0.000035, Historical Popularity 0.022485, Recent Popularity 0.027667; P@10 0.000019 / 0.011025 / 0.013229), while the collaborative Validation milestones (M2a–M2a.4) and the pre-Test replay gate verified that every collaborative model produces identical Historical Popularity lists and metrics on Validation cold users (0.0 gap).

## 5. Complete Test rating results

137,161 warm pairs, aligned by explicit user and item indices; no missing predictions for any model (0 missing).

**Rating, warm pairs (clipped to [1,5] unless stated)**

| Model | Split | RMSE | MAE | RMSE unclipped | MAE unclipped | Clipped fraction | Missing | Pairs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Global Mean | Validation | 1.156891 | 0.920598 | 1.156891 | 0.920598 | 0.000000 | 0 | 139795 |
| Global Mean | Test | 1.170072 | 0.928912 | 1.170072 | 0.928912 | 0.000000 | 0 | 137161 |
| User+Item Bias (lambda=5) | Validation | 1.084664 | 0.803080 | 1.085001 | 0.805063 | 0.021660 | 0 | 139795 |
| User+Item Bias (lambda=5) | Test | 1.092621 | 0.803193 | 1.093047 | 0.805556 | 0.026115 | 0 | 137161 |
| Explicit ALS (raw, r64 reg0.2) | Validation | 1.417177 | 1.160405 | 1.429014 | 1.165980 | 0.021081 | 0 | 139795 |
| Explicit ALS (raw, r64 reg0.2) | Test | 1.386878 | 1.129126 | 1.396233 | 1.133641 | 0.019371 | 0 | 137161 |

**Test rating differences (clipped RMSE / MAE)**

| Model | vs Global Mean RMSE (abs, rel) | vs User+Item Bias RMSE (abs, rel) | vs Global Mean MAE (abs, rel) | vs User+Item Bias MAE (abs, rel) |
|---|---|---|---|---|
| Global Mean | +0.000000, +0.00% | +0.077451, +7.09% | +0.000000, +0.00% | +0.125718, +15.65% |
| User+Item Bias (lambda=5) | -0.077451, -6.62% | +0.000000, +0.00% | -0.125718, -13.53% | +0.000000, +0.00% |
| Explicit ALS (raw, r64 reg0.2) | +0.216806, +18.53% | +0.294257, +26.93% | +0.200214, +21.55% | +0.325933, +40.58% |

Raw Explicit ALS is worse than Global Mean on both splits. User + Item Bias is about 6 to 7% better than Global Mean on both. Predictions above 5 (2.61% of Bias predictions) are clipped; unclipped metrics differ in the fourth decimal.

## 6. Validation-to-Test comparison

**Rule B (primary) - NDCG@10 (macro over users), Validation vs Test**

| Model | Validation | Test | Abs diff | Rel diff |
|---|---:|---:|---:|---:|
| Random | 0.000075735 | 0.000122350 | +4.661e-05 | +61.55% |
| Historical Popularity | 0.014682804 | 0.016150699 | +1.468e-03 | +10.00% |
| Recent Popularity (90d) | 0.023814913 | 0.020475093 | -3.340e-03 | -14.02% |
| Explicit ALS (raw) | 0.000220117 | 0.000120409 | -9.971e-05 | -45.30% |
| Implicit ALS | 0.012813747 | 0.012715868 | -9.788e-05 | -0.76% |
| Temporal ItemKNN | 0.010734091 | 0.013269062 | +2.535e-03 | +23.62% |
| Hybrid beta=0.10 | 0.021559860 | 0.019088725 | -2.471e-03 | -11.46% |

**Rule B (primary) - P@10 (macro over users), Validation vs Test**

| Model | Validation | Test | Abs diff | Rel diff |
|---|---:|---:|---:|---:|
| Random | 0.000034285 | 0.000040937 | +6.651e-06 | +19.40% |
| Historical Popularity | 0.004757583 | 0.005417963 | +6.604e-04 | +13.88% |
| Recent Popularity (90d) | 0.007381413 | 0.007174144 | -2.073e-04 | -2.81% |
| Explicit ALS (raw) | 0.000052436 | 0.000042983 | -9.453e-06 | -18.03% |
| Implicit ALS | 0.004402630 | 0.004296299 | -1.063e-04 | -2.42% |
| Temporal ItemKNN | 0.003577767 | 0.004286065 | +7.083e-04 | +19.80% |
| Hybrid beta=0.10 | 0.007419732 | 0.006611266 | -8.085e-04 | -10.90% |

**Rule B (primary) - R@10 (macro over users), Validation vs Test**

| Model | Validation | Test | Abs diff | Rel diff |
|---|---:|---:|---:|---:|
| Random | 0.000177140 | 0.000214576 | +3.744e-05 | +21.13% |
| Historical Popularity | 0.018933852 | 0.023968716 | +5.035e-03 | +26.59% |
| Recent Popularity (90d) | 0.034482148 | 0.032308118 | -2.174e-03 | -6.30% |
| Explicit ALS (raw) | 0.000292097 | 0.000224575 | -6.752e-05 | -23.12% |
| Implicit ALS | 0.018988369 | 0.019567831 | +5.795e-04 | +3.05% |
| Temporal ItemKNN | 0.015816648 | 0.019620462 | +3.804e-03 | +24.05% |
| Hybrid beta=0.10 | 0.032895424 | 0.029387867 | -3.508e-03 | -10.66% |

**Rule A (secondary) - NDCG@10 (macro over users), Validation vs Test**

| Model | Validation | Test | Abs diff | Rel diff |
|---|---:|---:|---:|---:|
| Random | 0.000073509 | 0.000119723 | +4.621e-05 | +62.87% |
| Historical Popularity | 0.014670610 | 0.016132179 | +1.462e-03 | +9.96% |
| Recent Popularity (90d) | 0.023810521 | 0.020493951 | -3.317e-03 | -13.93% |
| Explicit ALS (raw) | 0.000222494 | 0.000117824 | -1.047e-04 | -47.04% |
| Implicit ALS | 0.012856505 | 0.012771096 | -8.541e-05 | -0.66% |
| Temporal ItemKNN | 0.010837994 | 0.013312413 | +2.474e-03 | +22.83% |
| Hybrid beta=0.10 | 0.021345471 | 0.019007122 | -2.338e-03 | -10.95% |

**Rating Validation vs Test (clipped RMSE)**

| Model | Validation | Test | Abs diff | Rel diff |
|---|---:|---:|---:|---:|
| Global Mean | 1.156891 | 1.170072 | +0.013181 | +1.14% |
| User+Item Bias (lambda=5) | 1.084664 | 1.092621 | +0.007957 | +0.73% |
| Explicit ALS (raw, r64 reg0.2) | 1.417177 | 1.386878 | -0.030298 | -2.14% |

**Model order by Rule B NDCG@10**

| Model | Validation | Val rank | Test | Test rank |
|---|---:|---:|---:|---:|
| Recent Popularity (90d) | 0.023815 | 1 | 0.020475 | 1 |
| Hybrid beta=0.10 | 0.021560 | 2 | 0.019089 | 2 |
| Historical Popularity | 0.014683 | 3 | 0.016151 | 3 |
| Temporal ItemKNN | 0.010734 | 5 | 0.013269 | 4 |
| Implicit ALS | 0.012814 | 4 | 0.012716 | 5 |
| Random | 0.000076 | 7 | 0.000122 | 6 |
| Explicit ALS (raw) | 0.000220 | 6 | 0.000120 | 7 |

Spearman 0.9286; Kendall tau 0.8095; reversals 2 of 21 pairs: Random vs Explicit ALS (raw); Implicit ALS vs Temporal ItemKNN

![NDCG@10 Validation vs Test](../../../experiments/electronics/m2b/plots/m2b_ndcg10_validation_vs_test.png)

**What differs between the two evaluations, and what can be said about it.**

| Factor | Validation | Test | Reading |
|---|---|---|---|
| Window | 2014-01-01 to 2014-03-31 (90 days) | 2014-04-01 to 2014-07-23 (about 114 days) | different length and season |
| History size | 1,348,000 interactions, 61,195 items | 1,521,110 interactions, 62,396 items | +12.8% interactions, +2.0% items |
| Rule B users / targets | 49,584 / 109,884 | 48,856 / 107,752 | similar |
| Targets per user | 2.2161 | 2.2055 | essentially equal |
| Oracle P@10 | 0.217189 | 0.215916 | essentially equal |

**Cohort composition and target density, Validation vs Test**

| Cohort | Split | Users | Targets | Targets/user | Catalog | Oracle P@10 | Expected-random P@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| rule_b | val | 49584 | 109884 | 2.2161 | 61195 | 0.217189 | 3.6219e-05 |
| rule_b | test | 48856 | 107752 | 2.2055 | 62396 | 0.215916 | 3.5353e-05 |
| rule_a | val | 51086 | 114020 | 2.2319 | 61195 | 0.218813 | 3.6478e-05 |
| rule_a | test | 49928 | 111324 | 2.2297 | 62396 | 0.218284 | 3.5740e-05 |
| cold_users | test | 3511 | 19665 | 5.6010 | 62396 | 0.536400 | 8.9765e-05 |

- **Target density did not change materially** (2.216 against 2.206 targets per user, oracle P@10 0.2172 against 0.2159), so a change in the number of relevant items per user does not explain the shifts.
- **Activity mix changed**, with fewer 1-2-interaction users (15.7% to 9.7%). Direct standardisation (below) shows this explains little of the shift: for Recent Popularity the mix alone accounts for -0.000218 of the -0.003340 change.

**Activity-mix standardisation of the Rule B NDCG@10 shift (descriptive; segment mix of Validation vs Test cohorts)**

| Model | Validation | Test | Total shift | Shift if activity mix held at Validation mix | Shift from mix alone (Val per-segment values on Test mix) |
|---|---:|---:|---:|---:|---:|
| Random | 0.000076 | 0.000122 | +0.000047 | +0.000046 | -0.000000 |
| Historical Popularity | 0.014683 | 0.016151 | +0.001468 | +0.001952 | -0.000379 |
| Recent Popularity (90d) | 0.023815 | 0.020475 | -0.003340 | -0.002835 | -0.000218 |
| Explicit ALS (raw) | 0.000220 | 0.000120 | -0.000100 | -0.000094 | -0.000006 |
| Implicit ALS | 0.012814 | 0.012716 | -0.000098 | +0.000168 | -0.000099 |
| Temporal ItemKNN | 0.010734 | 0.013269 | +0.002535 | +0.002306 | +0.000146 |
| Hybrid beta=0.10 | 0.021560 | 0.019089 | -0.002471 | -0.002120 | -0.000093 |

Segment shares (Validation -> Test): 1-2 15.7% -> 9.7%, 3-4 29.3% -> 28.5%, 5-9 34.5% -> 37.9%, 10-19 13.9% -> 16.2%, 20+ 6.5% -> 7.7%

- **Macro versus micro.** Recent Popularity's macro NDCG@10 fell 14.0% but its target-level recall@10 (micro) fell only 2.3% (0.03331 to 0.03253) and its head-tier recall rose slightly (0.1452 to 0.1476). The drop is therefore concentrated in position-sensitive, per-user quality (NDCG@5 -18.1%, NDCG@10 -14.0%, P@10 -2.8%), not in how many relevant head items its top 10 contains overall. The reason is not established by these data.

**Macro vs micro at K=10, Rule B (macro = mean per-user recall; micro = retrieved targets / all targets)**

| Model | Macro R@10 Val | Macro R@10 Test | Micro R@10 Val | Micro R@10 Test |
|---|---:|---:|---:|---:|
| Random | 0.00018 | 0.00021 | 0.00015 | 0.00019 |
| Historical Popularity | 0.01893 | 0.02397 | 0.02147 | 0.02457 |
| Recent Popularity (90d) | 0.03448 | 0.03231 | 0.03331 | 0.03253 |
| Explicit ALS (raw) | 0.00029 | 0.00022 | 0.00024 | 0.00019 |
| Implicit ALS | 0.01899 | 0.01957 | 0.01987 | 0.01948 |
| Temporal ItemKNN | 0.01582 | 0.01962 | 0.01614 | 0.01943 |
| Hybrid beta=0.10 | 0.03290 | 0.02939 | 0.03348 | 0.02998 |

- **Validation selection versus Test evaluation.** The ALS configurations (and ItemKNN and the hybrid beta) were chosen on Validation, which predicts a Test decline for selected models if selection noise mattered. Observed: Implicit ALS -0.76%, hybrid -11.46%, raw Explicit ALS -45% (both Explicit ALS values are at noise level near zero), ItemKNN +23.6%. The popularity baselines were not tuned on Validation. The data do not separate a selection effect from the window effect, and ItemKNN improved despite being selected.
- **Differences are not attributed to temporal drift.** Popularity orders are fixed functions of the history, so a change in which items are popular in the target window is a plausible contributor, but no analysis here measures it directly. Window length, season, catalog growth and the growing history are alongside it as possible contributors. Random's relative change (+61.55%) is on a value near 1e-4 whose Test interval is 6.3e-5 to 1.9e-4, so it is not informative.

## 7. Activity-segment and item-tier analysis

Segments use total historical interactions (not positive-only).

![Segments](../../../experiments/electronics/m2b/plots/m2b_segments_validation_vs_test.png)

**Rule B NDCG@10 by activity segment (total historical interactions), Validation -> Test**

| Segment | Users (Val -> Test) | Random | Historical Popularity | Recent Popularity (90d) | Explicit ALS (raw) | Implicit ALS | Temporal ItemKNN | Hybrid beta=0.10 |
|---|---|---|---|---|---|---|---|---|
| 1-2 | 7805 -> 4760 | 0.00008 -> 0.00016 | 0.02017 -> 0.02325 | 0.02675 -> 0.02734 | 0.00024 -> 0.00015 | 0.01327 -> 0.01590 | 0.00949 -> 0.01041 | 0.02358 -> 0.02396 |
| 3-4 | 14517 -> 13937 | 0.00009 -> 0.00005 | 0.01318 -> 0.01573 | 0.02314 -> 0.02100 | 0.00031 -> 0.00020 | 0.01402 -> 0.01319 | 0.00999 -> 0.01300 | 0.02024 -> 0.01928 |
| 5-9 | 17102 -> 18495 | 0.00007 -> 0.00016 | 0.01417 -> 0.01512 | 0.02389 -> 0.01914 | 0.00021 -> 0.00011 | 0.01245 -> 0.01296 | 0.01077 -> 0.01293 | 0.02123 -> 0.01817 |
| 10-19 | 6914 -> 7900 | 0.00000 -> 0.00020 | 0.01448 -> 0.01558 | 0.02279 -> 0.01916 | 0.00014 -> 0.00004 | 0.01190 -> 0.01186 | 0.01347 -> 0.01589 | 0.02290 -> 0.01869 |
| 20+ | 3246 -> 3764 | 0.00022 -> 0.00000 | 0.01130 -> 0.01497 | 0.02156 -> 0.01917 | 0.00000 -> 0.00004 | 0.01020 -> 0.00753 | 0.01102 -> 0.01403 | 0.02149 -> 0.01758 |

**Test Rule B segment NDCG@10 difference vs Recent Popularity (descriptive paired 95% bootstrap interval; relative difference; Validation relative difference)**

| Segment | Users | Historical Pop. | Implicit ALS | ItemKNN | Hybrid |
|---|---:|---|---|---|---|
| 1-2 | 4760 | -0.00409 [-0.00579, -0.00243]; -14.97%; Val -24.60% | -0.01144 [-0.01414, -0.00872]; -41.85%; Val -50.39% | -0.01693 [-0.01971, -0.01400]; -61.93%; Val -64.54% | -0.00338 [-0.00515, -0.00159]; -12.37%; Val -11.85% |
| 3-4 | 13937 | -0.00527 [-0.00633, -0.00420]; -25.08%; Val -43.03% | -0.00781 [-0.00973, -0.00601]; -37.18%; Val -39.43% | -0.00800 [-0.00996, -0.00598]; -38.08%; Val -56.82% | -0.00172 [-0.00298, -0.00056]; -8.18%; Val -12.56% |
| 5-9 | 18495 | -0.00402 [-0.00492, -0.00314]; -20.99%; Val -40.67% | -0.00618 [-0.00775, -0.00466]; -32.28%; Val -47.89% | -0.00621 [-0.00791, -0.00453]; -32.43%; Val -54.90% | -0.00097 [-0.00196, +0.00002]; -5.06%; Val -11.12% |
| 10-19 | 7900 | -0.00358 [-0.00483, -0.00231]; -18.68%; Val -36.46% | -0.00731 [-0.00967, -0.00501]; -38.13%; Val -47.79% | -0.00328 [-0.00576, -0.00087]; -17.09%; Val -40.92% | -0.00048 [-0.00196, +0.00100]; -2.50%; Val +0.47% |
| 20+ | 3764 | -0.00420 [-0.00589, -0.00250]; -21.91%; Val -47.58% | -0.01164 [-0.01454, -0.00892]; -60.71%; Val -52.69% | -0.00514 [-0.00809, -0.00204]; -26.79%; Val -48.86% | -0.00159 [-0.00338, +0.00020]; -8.31%; Val -0.31% |

Segment intervals are descriptive (users resampled within each segment, seed 20261208, 2,000 replicates); they were not among the three predeclared comparisons and carry no multiplicity control. Segment sizes are small for 20+ (3,764 users) and 1-2 (4,760 users).

- Recent Popularity is first in every segment on Test. On Validation it was first in four segments and second to the hybrid in 10-19 (by 0.5%).
- Against Recent Popularity, Historical Popularity, Implicit ALS and ItemKNN are lower in every segment on both splits, with consistently negative intervals on Test. The Validation hybrid-versus-Recent gaps (-11.9%, -12.6%, -11.1%, +0.5%, -0.3% from lightest to heaviest segment) became -12.4%, -8.2%, -5.1%, -2.5%, -8.3% on Test. The Validation observation that the hybrid matches Recent Popularity from 10 interactions upward did not reproduce; the single sign flip (10-19) lies within an interval that contains zero.
- ItemKNN's gap to Recent Popularity narrowed in all five segments (for example -54.9% to -32.4% in 5-9). It ranks above Implicit ALS only in 10-19 and 20+, on both splits. In 10-19 it also overtook Historical Popularity on Test. Implicit ALS weakened in 20+ (-52.7% to -60.7% relative to Recent Popularity) and in 3-4 fell below Historical Popularity.

**Item tiers at K=10, Rule B: target-level recall (micro) and recommended-slot share, Validation -> Test**

| Model | Head recall | Mid-tail recall | Tail recall | Head slots | Mid-tail slots | Tail slots |
|---|---|---|---|---|---|---|
| Random | 0.0003 -> 0.0000 | 0.0001 -> 0.0002 | 0.0001 -> 0.0002 | 0.010 -> 0.010 | 0.191 -> 0.190 | 0.800 -> 0.800 |
| Historical Popularity | 0.0936 -> 0.1115 | 0.0000 -> 0.0000 | 0.0000 -> 0.0000 | 1.000 -> 1.000 | 0.000 -> 0.000 | 0.000 -> 0.000 |
| Recent Popularity (90d) | 0.1452 -> 0.1476 | 0.0000 -> 0.0000 | 0.0000 -> 0.0000 | 1.000 -> 1.000 | 0.000 -> 0.000 | 0.000 -> 0.000 |
| Explicit ALS (raw) | 0.0000 -> 0.0000 | 0.0001 -> 0.0000 | 0.0005 -> 0.0005 | 0.000 -> 0.000 | 0.009 -> 0.008 | 0.990 -> 0.992 |
| Implicit ALS | 0.0773 -> 0.0764 | 0.0050 -> 0.0061 | 0.0000 -> 0.0000 | 0.901 -> 0.901 | 0.099 -> 0.099 | 0.000 -> 0.000 |
| Temporal ItemKNN | 0.0434 -> 0.0507 | 0.0113 -> 0.0155 | 0.0040 -> 0.0043 | 0.281 -> 0.324 | 0.254 -> 0.268 | 0.465 -> 0.408 |
| Hybrid beta=0.10 | 0.1460 -> 0.1359 | 0.0000 -> 0.0001 | 0.0000 -> 0.0000 | 1.000 -> 1.000 | 0.000 -> 0.000 | 0.000 -> 0.000 |

Tier composition (relevant targets, catalog items): val: head 25201 targets / 611 items, mid_tail 46926 targets / 11628 items, tail 37757 targets / 48956 items; test: head 23746 targets / 623 items, mid_tail 46948 targets / 11856 items, tail 37058 targets / 49917 items

![Item tiers](../../../experiments/electronics/m2b/plots/m2b_item_tier_recall.png)

Recent Popularity, Historical Popularity and the hybrid put essentially all 10 slots on head items; ItemKNN allocates 32.4% of slots to head, 26.8% to mid-tail and 40.8% to tail items (Validation: 28.1%, 25.4%, 46.5%), and is the only non-random model with non-trivial tail recall. Implicit ALS reaches mid-tail (recall 0.0061) but not tail. Raw Explicit ALS puts 99% of slots on tail items and retrieves almost nothing.

## 8. Candidate-generation and fallback diagnostics

**Fallback and coverage diagnostics at K=10 (Test)**

| Model | Cohort | Model slots | Fallback slots (user) | Fallback slots (item) | Users w/ user fallback | Users w/ item fallback | Factor coverage (user / item / target) |
|---|---|---:|---:|---:|---:|---:|---|
| Explicit ALS (raw) | rule_b | 488560 | 0 | 0 | 0 | 0 | 1.0000 / 1.0000 / 1.0000 |
| Explicit ALS (raw) | rule_a | 499280 | 0 | 0 | 0 | 0 | 1.0000 / 1.0000 / 1.0000 |
| Implicit ALS | rule_b | 488560 | 0 | 0 | 0 | 0 | 1.0000 / 0.9970 / 0.9974 |
| Implicit ALS | rule_a | 488560 | 10720 | 0 | 1072 | 0 | 0.9785 / 0.9970 / 0.9974 |
| Temporal ItemKNN | rule_b | 488370 | 0 | 190 | 0 | 39 | n/a (no factors) |
| Temporal ItemKNN | rule_a | 488370 | 10720 | 190 | 1072 | 39 | n/a (no factors) |
| Hybrid beta=0.10 | rule_b | 488560 | 0 | 0 | 0 | 0 | n/a (no factors) |
| Hybrid beta=0.10 | rule_a | 488560 | 10720 | 0 | 1072 | 0 | n/a (no factors) |

- No Rule B user needed a collaborative fallback except 39 ItemKNN users with fewer than 10 positive-score candidates (190 slots). Rule A adds the 1,072 users without positive history (10,720 slots) who receive Historical Popularity.
- ItemKNN Rule B candidate generation: target recall 0.1597 over the positive-score candidate set; recall by tier head 0.380, mid-tail 0.124, tail 0.064.

**Hybrid candidate generation (depth 200 per source), Rule B, Validation -> Test (descriptive diagnostics only)**

| Source | Target recall micro Val | Target recall micro Test | User recall macro Val | User recall macro Test | Users w/ >=1 relevant Val | Test |
|---|---:|---:|---:|---:|---:|---:|
| recent | 0.1736 | 0.1674 | 0.1731 | 0.1664 | 0.3018 | 0.2926 |
| als | 0.1063 | 0.1093 | 0.1020 | 0.1064 | 0.1939 | 0.1967 |
| itemknn | 0.0726 | 0.0822 | 0.0685 | 0.0791 | 0.1331 | 0.1468 |
| union | 0.2444 | 0.2446 | 0.2394 | 0.2405 | 0.3918 | 0.3911 |
| size_matched_recent | 0.2702 | 0.2637 | 0.2701 | 0.2637 | 0.4254 | 0.4169 |

Union vs size-matched Recent Popularity (Test): `{"union_only_targets": 5717, "size_matched_only_targets": 7767, "both": 20642, "note": "diagnostic only: both pools hold the same number of items per user; a larger budget alone is not better candidate generation"}`

Union vs size-matched Recent Popularity (Validation): `{"union_only_targets": 5392, "size_matched_only_targets": 8222, "both": 21469, "note": "diagnostic only: both pools hold the same number of items per user; a larger budget alone is not better candidate generation"}`

**Hybrid top-10 hits vs Recent Popularity (Rule B)**

| Split | Hybrid hits | RP hits | Gained | Lost | Mean shared items |
|---|---:|---:|---:|---:|---:|
| Validation | 3679 | 3660 | 1034 | 1015 | 5.775 |
| Test | 3230 | 3505 | 679 | 954 | 6.352 |

These hybrid diagnostics are descriptive. Union of the three depth-200 pools has target recall 0.2446 on Test (0.2444 on Validation), identical in practice, while a size-matched Recent Popularity pool of the same number of items per user reaches 0.2637 (0.2702). Recall of the collaborative sources rose slightly on Test (Implicit ALS 0.1063 to 0.1093, ItemKNN 0.0726 to 0.0822) and Recent Popularity's fell (0.1736 to 0.1674). The hybrid's final top-10 list is almost entirely head items (43 mid-tail slots out of 488,560 on Test, no tail slots), so the rank normalisation and fusion still collapse onto the popularity prior. Top-10 hits against Recent Popularity: 3,230 against 3,505 on Test (Validation 3,679 against 3,660). No depth, weight or transform was tuned.

## 9. Uncertainty

Predeclared paired-user bootstrap over the 48,856 Rule B users: 2,000 replicates, seed 20261208, the same resampled users applied to all models; individual 95% percentile intervals.

**Predeclared paired-user bootstrap on Test Rule B NDCG@10 (2,000 replicates, seed 20261208; individual 95% percentile intervals)**

| Comparison (A - B) | Observed diff | 95% CI | Relative diff | Relative 95% CI | Discordant users | A better / B better / tied |
|---|---:|---|---:|---|---:|---|
| hybrid_vs_recent_popularity | -0.001386 | [-0.002022, -0.000820] | -6.77% | [-9.75%, -4.08%] | 3630 | 0.0355 / 0.0388 / 0.9257 |
| als_implicit_vs_recent_popularity | -0.007759 | [-0.008688, -0.006759] | -37.90% | [-41.46%, -33.94%] | 4691 | 0.0344 / 0.0616 / 0.9040 |
| itemknn_vs_recent_popularity | -0.007206 | [-0.008258, -0.006206] | -35.19% | [-39.28%, -30.94%] | 4600 | 0.0311 / 0.0631 / 0.9058 |
| recent_vs_historical_popularity | +0.004324 | [+0.003804, +0.004863] | +26.78% | [+23.17%, +30.71%] | 3548 | 0.0399 / 0.0328 / 0.9274 |

**Test Rule B NDCG@10 with individual 95% bootstrap intervals**

| Model | NDCG@10 | 95% CI |
|---|---:|---|
| Random | 0.000122 | [0.000063, 0.000193] |
| Historical Popularity | 0.016151 | [0.015422, 0.016908] |
| Recent Popularity (90d) | 0.020475 | [0.019684, 0.021276] |
| Explicit ALS (raw) | 0.000120 | [0.000063, 0.000186] |
| Implicit ALS | 0.012716 | [0.012058, 0.013377] |
| Temporal ItemKNN | 0.013269 | [0.012544, 0.014003] |
| Hybrid beta=0.10 | 0.019089 | [0.018311, 0.019900] |

![Paired differences](../../../experiments/electronics/m2b/plots/m2b_paired_difference_vs_recent_popularity.png)

- All three predeclared comparisons against Recent Popularity are negative with intervals that exclude zero. Recent Popularity against Historical Popularity (supplementary) is positive with an interval that excludes zero.
- **Multiple-comparison limitation.** Four intervals are reported individually, with no adjustment, and the many descriptive segment, tier and diagnostic comparisons add to the number of looks. These intervals do not support a simultaneous-significance claim.
- **What the intervals cover.** They describe sampling variation of users within one fixed Test cohort and one set of fitted models. They do not cover the choice of window, retraining variation (ALS seed), or dependence between a user's several targets beyond the resampling unit (the user). They support no claim about online or causal effects.
- Post-hoc, not predeclared (descriptive): Implicit ALS against ItemKNN is within noise; the hybrid is above Historical Popularity and ItemKNN.

**Post-hoc descriptive paired comparisons (NOT predeclared; no multiplicity control)**

| Comparison | Observed diff | 95% CI |
|---|---:|---|
| itemknn_vs_als_implicit | +0.000553 | [-0.000189, +0.001299] |
| hybrid_vs_historical_popularity | +0.002938 | [+0.002305, +0.003548] |
| hybrid_vs_itemknn | +0.005820 | [+0.004873, +0.006792] |

## 10. Tests, numerical verification and computational costs

**Tests.** Host `uv run pytest -q`: 155 passed, 22 skipped. Docker `python -m pytest -q`: 177 passed. `compileall` on `src` and `tests`: passed. The two new tests cover the final-snapshot opt-in (refused by default, nothing else opened) and factor export for the final snapshot (opt-in required, all Validation users kept). `ruff --select F,E9` on the M2b scripts: clean.

**Numerical and integrity verification (all passed, none relaxed):**

| Check | Result |
|---|---|
| History-only fitting | Final history component only; guard saw zero Final-evaluation or Development opens in Stage B |
| Snapshot and mapping isolation | one mapping version for history, artifacts, targets and predictions |
| Frozen-config propagation | trainer, manifest and declaration agree field by field for every ALS fit |
| Factor integrity | sha256 of every factor file re-verified; normal-equation residuals ~1e-8 (weighted), round trip exact |
| Graph integrity | content fingerprint and sampled-neighbour check, 0 mismatches |
| Numerical score agreement | Spark and NumPy within 2.3e-6 (tolerance 1e-3); independent float64 dot for rating ALS: max abs diff 2.66e-15; global mean and bias independently recomputed: gap 0.0 |
| Recommendation validity | independent re-derivation: ItemKNN 100 of 100 sampled users exact; hybrid 300 of 300 exact (5 explained near ties, 0 unexplained) |
| Beta-zero control | final-snapshot hybrid with beta=0 equals Recent Popularity on Rule B: identical items, users and denominators, max metric gap 0.0 |
| Cohort alignment and denominators | per-user NDCG mean equals the evaluator (gap 0.0); relevance denominators equal cohort targets for Rule B, Rule A and cold users |
| Warm-pair alignment | 137,161 pairs: equal-length arrays, users in mapping, items in catalog, unique pairs, ratings in 1..5, all users with history, arrays are the snapshot arrays |
| Cold users | collaborative lists and metrics equal Historical Popularity for all 3,511 |
| Originals | 539 hashed and 39 stat-only originals unchanged |

Apple Accelerate produces spurious matmul RuntimeWarnings; they are recorded in the run files, not suppressed, and the independent checks above confirm the results.

**Computational costs (single Apple-silicon host; Spark in Docker).**

| Stage | Wall time | Notes |
|---|---:|---|
| B1 Spark ALS refit, three configs | 81.8 s | fit 25.4, 21.8, 20.5 s; export 0.8, 0.5, 0.4 s; 83.2 s including container start |
| B2 host fit and verification | 9.35 s | load 0.13, bias 0.25, ItemKNN graph 5.96 s (build, save, reload, verify) |
| C ranking and rating evaluation | 244.7 s | Rule A recommendation: ALS 25.4 s each, ItemKNN 14.3 s, hybrid pools 52.0 s plus rerank 6.9 s; bootstrap 0.69 s; peak RSS 2.11 GB |
| Harness replay gate on Validation (before Test) | 224 s | |
| Artifacts | 186 MB factors, 73 MB graph, 15 MB evaluation arrays | `artifacts/protocol_v1/{factors,itemknn,final_eval,runs}/final_trainval_to_test` |

**Run ids.** Ranking: random `20261204T061936Z_9dca4329`, historical popularity `20261204T061937Z_f1f99a5c`, recent popularity `20261204T061937Z_7def3e68`, Explicit ALS `20261204T061937Z_3450eba2`, Implicit ALS `20261204T061937Z_06284e4a`, ItemKNN `20261204T061938Z_8bc0bf86`, hybrid `20261204T061938Z_68678c7a`. Rating: Global Mean `20261204T061938Z_8c5227d2`, User + Item Bias `20261204T061938Z_5726b6de`, Explicit ALS `20261204T061938Z_a6c7b15d`. MLflow experiment `protocol_v1_final_test` (frozen set `586fbb4e...`; run ids in `results/summary.json`).

**Commands.**

```
PYTHONPATH=. uv run python experiments/electronics/m2b/make_declaration.py
docker run --rm -v "$PWD":/app -w /app -e PYTHONDONTWRITEBYTECODE=1 -e JAVA_HOME=/usr/lib/jvm/java-21-openjdk \
  -e PATH=/opt/venv/bin:/usr/lib/jvm/java-21-openjdk/bin:/usr/local/bin:/usr/bin:/bin amazon-recommender:dev python experiments/electronics/m2b/fit_final_als.py
PYTHONPATH=. uv run python experiments/electronics/m2b/fit_final_host.py
PYTHONPATH=. uv run python experiments/electronics/m2b/run_m2b.py --mode log-frozen
PYTHONPATH=. uv run python experiments/electronics/m2b/run_m2b.py --mode final
PYTHONPATH=. uv run python experiments/electronics/m2b/analyze_m2b.py
```

Machine-readable results: `experiments/electronics/m2b/results/summary.json` (Test), `results/analysis.json` (consolidated analysis), `results/analysis_tables.md` (all tables), `results/stage_b2_host_fit_and_verification.json`, `plots/`.

## 11. Final conclusions for Amazon Electronics

- **Preferred ranker: Recent Popularity.** It is first on Test Rule B NDCG@10 (0.020475), above the hybrid (0.019089), Historical Popularity (0.016151), ItemKNN (0.013269) and Implicit ALS (0.012716). The three predeclared paired comparisons against it are all negative with intervals excluding zero.
- **Preferred rating predictor: User + Item Bias (lambda=5).** RMSE 1.0926 against 1.1701 (Global Mean) and 1.3869 (raw Explicit ALS).
- **The Validation conclusions held on held-out data.** The main ordering is stable (top three identical, 19 of 21 pairwise orders preserved, and the two reversals are within noise), and the magnitudes moved: Recent Popularity's advantage over Historical Popularity roughly halved in relative terms (+62% to +27%), Implicit ALS's gap to Historical Popularity widened (-12.7% to -21.3%), and ItemKNN improved by 24%.
- **Where the personalised models are useful.** ItemKNN is the only model with meaningful mid-tail and tail retrieval and about 80% catalog coverage, which is a behavioural property the popularity models cannot offer. On the accuracy metric it does not compensate for losing head hits.
- **Frozen selection unchanged.** No inferior model beat Recent Popularity on the primary Test Rule B NDCG@10 metric, so no reporting exception arose. The one place an inferior model passes another (ItemKNN above Implicit ALS) is an order between two non-preferred models, within noise.
- **Scope.** Results are conditional on this catalogue, the positive-feedback and relevance definitions, the eligibility rules and a single temporal split pair. No claim about online behaviour, causality or other datasets follows.

## 12. Recommended next steps

1. Treat the Amazon Electronics benchmark as closed: freeze the selected ranker and rating predictor as the reference result and archive the declaration, the manifests and the machine-readable results (see `docs/research/electronics/amazon_electronics_experimental_closure.md`).
2. Keep model-building out of this dataset. Remaining questions (why Recent Popularity's NDCG fell while its head recall held; whether the popularity-order change between windows explains it) need an analysis plan declared before any further data is touched, and cannot be answered by more fitting on this Test cohort.
3. If personalisation is revisited, treat it as a new, separately declared study that targets a different goal (for example tail and mid-tail discovery measured on its own terms) rather than a bid to beat Recent Popularity on NDCG@10.
4. Defer a second dataset (the MovieLens extension), serving work, and any publication of the portfolio plots until the closure note has been reviewed. Do not publish raw data or user-level records.
