# M2b completion report: model freezing, final-history refit and held-out Test evaluation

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

The declaration is `docs/local/m2b/evaluation_declaration.json`, created by `make_declaration.py` (Stage A) before any Test target or metric was loaded. It is hashed (sha256 of the sorted-key JSON without its own hash field) and the hash is embedded. The declaration also enforces the sha256 of every `src/**/*.py` file and of the four driver scripts (`m2b_lib.py`, `fit_final_als.py`, `fit_final_host.py`, `run_m2b.py`); each stage re-verifies them before running.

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

**One imprecision in the declaration.** The confounder list describes the Test window as "the following quarter". The protocol (`docs/local/evaluation_protocol.md`) defines it as `t >= 2014-04-01`, observed through 2014-07-23, i.e. about 114 days against 90 days for Validation. This does not affect any frozen choice, but the window length is a confounder (section 6).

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

<<TABLE:Complete Test ranking metrics, Rule B>>

<<TABLE:Complete Test ranking metrics, Rule A>>

<<TABLE:Complete Test ranking metrics, cold users>>

Cold users receive Historical Popularity lists from every collaborative model (verified identical lists and metrics for Explicit ALS, Implicit ALS, ItemKNN and the hybrid), so the collaborative rows are identical there by design. Standalone Recent Popularity keeps its own semantics and is higher on that cohort. On Validation (5,261 cold users, 23,109 targets), M1.2 evaluated the three ranking baselines directly (`docs/local/m1_2_completion_report.md`: Random NDCG@10 0.000035, Historical Popularity 0.022485, Recent Popularity 0.027667; P@10 0.000019 / 0.011025 / 0.013229), while the collaborative Validation milestones (M2a–M2a.4) and the pre-Test replay gate verified that every collaborative model produces identical Historical Popularity lists and metrics on Validation cold users (0.0 gap).

## 5. Complete Test rating results

137,161 warm pairs, aligned by explicit user and item indices; no missing predictions for any model (0 missing).

<<TABLE:Rating, warm pairs>>

<<TABLE:Test rating differences>>

Raw Explicit ALS is worse than Global Mean on both splits. User + Item Bias is about 6 to 7% better than Global Mean on both. Predictions above 5 (2.61% of Bias predictions) are clipped; unclipped metrics differ in the fourth decimal.

## 6. Validation-to-Test comparison

<<TABLE:Rule B (primary) - NDCG@10>>

<<TABLE:Rule B (primary) - P@10>>

<<TABLE:Rule B (primary) - R@10>>

<<TABLE:Rule A (secondary) - NDCG@10>>

<<TABLE:Rating Validation vs Test>>

<<TABLE:Model order by Rule B NDCG@10>>

![NDCG@10 Validation vs Test](m2b/plots/m2b_ndcg10_validation_vs_test.png)

**What differs between the two evaluations, and what can be said about it.**

| Factor | Validation | Test | Reading |
|---|---|---|---|
| Window | 2014-01-01 to 2014-03-31 (90 days) | 2014-04-01 to 2014-07-23 (about 114 days) | different length and season |
| History size | 1,348,000 interactions, 61,195 items | 1,521,110 interactions, 62,396 items | +12.8% interactions, +2.0% items |
| Rule B users / targets | 49,584 / 109,884 | 48,856 / 107,752 | similar |
| Targets per user | 2.2161 | 2.2055 | essentially equal |
| Oracle P@10 | 0.217189 | 0.215916 | essentially equal |

<<TABLE:Cohort composition>>

- **Target density did not change materially** (2.216 against 2.206 targets per user, oracle P@10 0.2172 against 0.2159), so a change in the number of relevant items per user does not explain the shifts.
- **Activity mix changed**, with fewer 1-2-interaction users (15.7% to 9.7%). Direct standardisation (below) shows this explains little of the shift: for Recent Popularity the mix alone accounts for -0.000218 of the -0.003340 change.

<<TABLE:Activity-mix standardisation>>

- **Macro versus micro.** Recent Popularity's macro NDCG@10 fell 14.0% but its target-level recall@10 (micro) fell only 2.3% (0.03331 to 0.03253) and its head-tier recall rose slightly (0.1452 to 0.1476). The drop is therefore concentrated in position-sensitive, per-user quality (NDCG@5 -18.1%, NDCG@10 -14.0%, P@10 -2.8%), not in how many relevant head items its top 10 contains overall. The reason is not established by these data.

<<TABLE:Macro vs micro>>

- **Validation selection versus Test evaluation.** The ALS configurations (and ItemKNN and the hybrid beta) were chosen on Validation, which predicts a Test decline for selected models if selection noise mattered. Observed: Implicit ALS -0.76%, hybrid -11.46%, raw Explicit ALS -45% (both Explicit ALS values are at noise level near zero), ItemKNN +23.6%. The popularity baselines were not tuned on Validation. The data do not separate a selection effect from the window effect, and ItemKNN improved despite being selected.
- **Differences are not attributed to temporal drift.** Popularity orders are fixed functions of the history, so a change in which items are popular in the target window is a plausible contributor, but no analysis here measures it directly. Window length, season, catalog growth and the growing history are alongside it as possible contributors. Random's relative change (+61.55%) is on a value near 1e-4 whose Test interval is 6.3e-5 to 1.9e-4, so it is not informative.

## 7. Activity-segment and item-tier analysis

Segments use total historical interactions (not positive-only).

![Segments](m2b/plots/m2b_segments_validation_vs_test.png)

<<TABLE:Rule B NDCG@10 by activity segment>>

<<TABLE:Test Rule B segment NDCG@10 difference>>

Segment intervals are descriptive (users resampled within each segment, seed 20261208, 2,000 replicates); they were not among the three predeclared comparisons and carry no multiplicity control. Segment sizes are small for 20+ (3,764 users) and 1-2 (4,760 users).

- Recent Popularity is first in every segment on Test. On Validation it was first in four segments and second to the hybrid in 10-19 (by 0.5%).
- Against Recent Popularity, Historical Popularity, Implicit ALS and ItemKNN are lower in every segment on both splits, with consistently negative intervals on Test. The Validation hybrid-versus-Recent gaps (-11.9%, -12.6%, -11.1%, +0.5%, -0.3% from lightest to heaviest segment) became -12.4%, -8.2%, -5.1%, -2.5%, -8.3% on Test. The Validation observation that the hybrid matches Recent Popularity from 10 interactions upward did not reproduce; the single sign flip (10-19) lies within an interval that contains zero.
- ItemKNN's gap to Recent Popularity narrowed in all five segments (for example -54.9% to -32.4% in 5-9). It ranks above Implicit ALS only in 10-19 and 20+, on both splits. In 10-19 it also overtook Historical Popularity on Test. Implicit ALS weakened in 20+ (-52.7% to -60.7% relative to Recent Popularity) and in 3-4 fell below Historical Popularity.

<<TABLE:Item tiers at K=10>>

![Item tiers](m2b/plots/m2b_item_tier_recall.png)

Recent Popularity, Historical Popularity and the hybrid put essentially all 10 slots on head items; ItemKNN allocates 32.4% of slots to head, 26.8% to mid-tail and 40.8% to tail items (Validation: 28.1%, 25.4%, 46.5%), and is the only non-random model with non-trivial tail recall. Implicit ALS reaches mid-tail (recall 0.0061) but not tail. Raw Explicit ALS puts 99% of slots on tail items and retrieves almost nothing.

## 8. Candidate-generation and fallback diagnostics

<<TABLE:Fallback and coverage diagnostics>>

- No Rule B user needed a collaborative fallback except 39 ItemKNN users with fewer than 10 positive-score candidates (190 slots). Rule A adds the 1,072 users without positive history (10,720 slots) who receive Historical Popularity.
- ItemKNN Rule B candidate generation: target recall 0.1597 over the positive-score candidate set; recall by tier head 0.380, mid-tail 0.124, tail 0.064.

<<TABLE:Hybrid candidate generation>>

<<TABLE:Hybrid top-10 hits>>

These hybrid diagnostics are descriptive. Union of the three depth-200 pools has target recall 0.2446 on Test (0.2444 on Validation), identical in practice, while a size-matched Recent Popularity pool of the same number of items per user reaches 0.2637 (0.2702). Recall of the collaborative sources rose slightly on Test (Implicit ALS 0.1063 to 0.1093, ItemKNN 0.0726 to 0.0822) and Recent Popularity's fell (0.1736 to 0.1674). The hybrid's final top-10 list is almost entirely head items (43 mid-tail slots out of 488,560 on Test, no tail slots), so the rank normalisation and fusion still collapse onto the popularity prior. Top-10 hits against Recent Popularity: 3,230 against 3,505 on Test (Validation 3,679 against 3,660). No depth, weight or transform was tuned.

## 9. Uncertainty

Predeclared paired-user bootstrap over the 48,856 Rule B users: 2,000 replicates, seed 20261208, the same resampled users applied to all models; individual 95% percentile intervals.

<<TABLE:Predeclared paired-user bootstrap>>

<<TABLE:Test Rule B NDCG@10 with individual>>

![Paired differences](m2b/plots/m2b_paired_difference_vs_recent_popularity.png)

- All three predeclared comparisons against Recent Popularity are negative with intervals that exclude zero. Recent Popularity against Historical Popularity (supplementary) is positive with an interval that excludes zero.
- **Multiple-comparison limitation.** Four intervals are reported individually, with no adjustment, and the many descriptive segment, tier and diagnostic comparisons add to the number of looks. These intervals do not support a simultaneous-significance claim.
- **What the intervals cover.** They describe sampling variation of users within one fixed Test cohort and one set of fitted models. They do not cover the choice of window, retraining variation (ALS seed), or dependence between a user's several targets beyond the resampling unit (the user). They support no claim about online or causal effects.
- Post-hoc, not predeclared (descriptive): Implicit ALS against ItemKNN is within noise; the hybrid is above Historical Popularity and ItemKNN.

<<TABLE:Post-hoc descriptive paired comparisons>>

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
PYTHONPATH=. uv run python docs/local/m2b/make_declaration.py
docker run --rm -v "$PWD":/app -w /app -e PYTHONDONTWRITEBYTECODE=1 -e JAVA_HOME=/usr/lib/jvm/java-21-openjdk \
  -e PATH=/opt/venv/bin:/usr/lib/jvm/java-21-openjdk/bin:/usr/local/bin:/usr/bin:/bin amazon-recommender:dev python docs/local/m2b/fit_final_als.py
PYTHONPATH=. uv run python docs/local/m2b/fit_final_host.py
PYTHONPATH=. uv run python docs/local/m2b/run_m2b.py --mode log-frozen
PYTHONPATH=. uv run python docs/local/m2b/run_m2b.py --mode final
PYTHONPATH=. uv run python docs/local/m2b/analyze_m2b.py
```

Machine-readable results: `docs/local/m2b/results/summary.json` (Test), `results/analysis.json` (consolidated analysis), `results/analysis_tables.md` (all tables), `results/stage_b2_host_fit_and_verification.json`, `plots/`.

## 11. Final conclusions for Amazon Electronics

- **Preferred ranker: Recent Popularity.** It is first on Test Rule B NDCG@10 (0.020475), above the hybrid (0.019089), Historical Popularity (0.016151), ItemKNN (0.013269) and Implicit ALS (0.012716). The three predeclared paired comparisons against it are all negative with intervals excluding zero.
- **Preferred rating predictor: User + Item Bias (lambda=5).** RMSE 1.0926 against 1.1701 (Global Mean) and 1.3869 (raw Explicit ALS).
- **The Validation conclusions held on held-out data.** The main ordering is stable (top three identical, 19 of 21 pairwise orders preserved, and the two reversals are within noise), and the magnitudes moved: Recent Popularity's advantage over Historical Popularity roughly halved in relative terms (+62% to +27%), Implicit ALS's gap to Historical Popularity widened (-12.7% to -21.3%), and ItemKNN improved by 24%.
- **Where the personalised models are useful.** ItemKNN is the only model with meaningful mid-tail and tail retrieval and about 80% catalog coverage, which is a behavioural property the popularity models cannot offer. On the accuracy metric it does not compensate for losing head hits.
- **Frozen selection unchanged.** No inferior model beat Recent Popularity on the primary Test Rule B NDCG@10 metric, so no reporting exception arose. The one place an inferior model passes another (ItemKNN above Implicit ALS) is an order between two non-preferred models, within noise.
- **Scope.** Results are conditional on this catalogue, the positive-feedback and relevance definitions, the eligibility rules and a single temporal split pair. No claim about online behaviour, causality or other datasets follows.

## 12. Recommended next steps

1. Treat the Amazon Electronics benchmark as closed: freeze the selected ranker and rating predictor as the reference result and archive the declaration, the manifests and the machine-readable results (see `docs/local/amazon_electronics_experimental_closure.md`).
2. Keep model-building out of this dataset. Remaining questions (why Recent Popularity's NDCG fell while its head recall held; whether the popularity-order change between windows explains it) need an analysis plan declared before any further data is touched, and cannot be answered by more fitting on this Test cohort.
3. If personalisation is revisited, treat it as a new, separately declared study that targets a different goal (for example tail and mid-tail discovery measured on its own terms) rather than a bid to beat Recent Popularity on NDCG@10.
4. Defer a second dataset (the MovieLens extension), serving work, and any publication of the portfolio plots until the closure note has been reviewed. Do not publish raw data or user-level records.
