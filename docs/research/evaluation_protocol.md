# Recommender System — Offline Evaluation Protocol

**Version:** 1.0 — proposed specification for M1.0  
**Date:** 2026-12-03  
**Scope:** M1 (evaluation framework and baselines) and M2 (collaborative filtering benchmark).

This document defines the intended experimental protocol. It is based on the repository audit and M0.1 data diagnostics; it is not a claim that the new pipeline or models have already been implemented. Freeze this specification before model benchmarking. Any subsequent methodological amendment must be documented, justified, and made before inspecting final test model performance.

## 1. Objectives and scope

The primary task is **Top-N recommendation of previously unseen products**: given a user's historical reviews and a catalog observed before a fixed cutoff, retrieve and rank products the user may subsequently review positively.

The secondary task is **explicit rating prediction** on observed future user–item pairs. It is evaluated separately and is not a proxy for retrieval quality.

The benchmark aims to determine whether collaborative filtering improves offline ranking over meaningful non-personalized baselines, how performance varies with historical user activity and item popularity, and whether the resulting models can support exact low-complexity serving. No model is assumed to outperform another.

## 2. Dataset and data contract

Use the Stanford SNAP / UCSD Amazon Electronics 5-core reviews dataset restored in the repository. M0.1 reported 1,689,188 reviews, 192,403 users, 63,001 items, 99.9861% sparsity, and 80.2792% ratings of at least four stars. Each user–item pair is unique, all four required fields are valid, and timestamps have daily UTC resolution.

The canonical interaction schema consists of `user_id`, `item_id`, `rating` (1–5), and `timestamp` (UTC, derived from `unixReviewTime`). Preserve all interactions, including low ratings. Validate non-null fields, allowed rating values, valid timestamps, and uniqueness of `(user_id, item_id)`. Fail explicitly on unexpected duplicate pairs or invalid core fields; do not silently deduplicate or filter. Do not impose an additional k-core or minimum activity filter on the dataset or on individual snapshots.

Maintain the raw files and original processed/model artifacts unchanged. Write new versioned outputs under gitignored data/artifact paths. Public documentation must not include raw reviews, personal identifiers, or raw/processed dataset records. Document dataset provenance and citation; verify applicable usage/distribution terms separately before distributing data or derived artifacts.

## 3. Temporal partitions and experimental lifecycle

Adopt global split G1, with half-open UTC boundaries:

| Partition | Timestamp rule | Expected rows (M0.1) | Share |
|---|---|---:|---:|
| Train | `t < 2014-01-01` | 1,348,000 | 79.80% |
| Validation | `2014-01-01 <= t < 2014-04-01` | 173,110 | 10.25% |
| Test | `t >= 2014-04-01` (observed through 2014-07-23) | 168,078 | 9.95% |

Global date-aligned boundaries prevent cross-user future information and arbitrary ordering of reviews within the same day. G1 provides approximately 51k warm evaluable validation users and 50k warm evaluable test users after retraining, with similar validation/test rating distributions. Split selection used descriptive feasibility diagnostics only, not model performance.

Two snapshots define the benchmark:

| Stage | History H | Evaluation E | Purpose |
|---|---|---|---|
| Development | Train | Validation | Baseline checks, tuning, model comparison and selection |
| Final | Train + Validation | Test | Refit selected configurations and produce held-out results |

Build catalogs, ID mappings, seen-item histories, feature statistics, popularity counts, bias parameters and model factors solely from H for each snapshot. Evaluation interactions may define targets and diagnostic populations, but must never enter model fitting, candidate construction or fallback statistics. In particular, do not reuse the historical full-dataset popularity table for benchmarking.

Each model and baseline is frozen on its snapshot; there are no within-window updates. Select one configuration per model family on validation, and identify the preferred ranking family before final evaluation. Refit those configurations and baseline statistics on Train + Validation. Report the frozen comparison on Test once the benchmark is locked. Do not use Test performance to choose thresholds, hyperparameters, model families, popularity windows, segmentation or serving policies. Any correction after unblinding must be recorded; if changes are performance-driven, subsequent test results are exploratory rather than independent confirmation.

## 4. Ranking task and candidate universe

For history H and evaluation window E, define:

- `U_H`: users with at least one review in H, regardless of rating.
- `I_H`: items with at least one review in H, regardless of rating.
- `S_u`: items reviewed by user u in H, including ratings of 1–3.
- `C_u = I_H \\ S_u`: the common candidate set of previously unseen historical items.
- `R_u = {i in C_u : (u, i, r, t) in E and r >= 4}`: the binary relevant target set.

Rank the **entire** candidate set, without sampled negatives or restriction to items appearing in E. Return the first K unique eligible items. All ranking methods use the same candidates, masks, targets and evaluation cohorts. Items observed for the first time in E are outside the catalog and cannot become candidates. Do not filter targets based on a model's learned factors or its predictions.

The historical catalog approximates availability: first review is not a launch date, and historical observation does not guarantee ongoing commercial availability. This benchmark predicts future observed positive reviews within a fixed historical catalog, not exposure, purchases, or actual stock availability.

## 5. Evaluation cohorts and cold-start

Define populations independently of the model:

| Cohort | Eligibility | Expected validation users | Expected final test users |
|---|---|---:|---:|
| Rule A | `u in U_H` and `|R_u| >= 1` | 51,086 | 49,928 |
| Rule B (primary) | Rule A and at least one historical rating >= 4 | 49,584 | 48,856 |
| Cold user | `u not in U_H` and `|R_u| >= 1` | Measure | Measure |

Rule B is the primary common comparison population because positive-only implicit ALS requires positive history. Report Rule A separately to capture users with only non-positive historical reviews. Cold users have no historical seen items; report popularity fallback performance separately. Do not require three or five historical interactions for inclusion. Users without any eligible future positive have no defined target recall/NDCG and are excluded from these ranking cohorts, but must be counted in the eligibility report.

### Model-specific factor coverage

The common catalog includes items with no positive history. Positive-only implicit ALS may not learn factors for such items, and may have no factor for a Rule A user with only low ratings. The following deterministic policy applies to all factor-based rankers:

- If a user factor is unavailable, rank all eligible items using Historical Popularity (defined in Section 6).
- If an item factor is unavailable, place that item below all eligible items with finite model scores. Order the factorless items by Historical Popularity; use them to fill remaining positions if fewer than K factor-scored candidates exist.
- Do not drop users, targets or items due to missing factors. Distinguish expected absence of a factor from numerical or artifact corruption: non-finite learned factors/scores, duplicate factor IDs and inconsistent mappings are validation failures, not ordinary cold-start.

Apply the same policy during evaluation and subsequent serving. For each model, report factor coverage for users, catalog items and relevant targets, user-level fallback frequency, and the number of recommendations filled by popularity. The fallback rule is fixed before benchmarking; Recent Popularity remains a separate competitor, not a dynamically selected fallback.

### Eligibility and coverage diagnostics

For validation and test, report counts and denominators for all active evaluation users, historical versus new users/items, warm-user/warm-item and other interaction quadrants, eligible future positives, positives outside the catalog, seen-item overlap, users without relevant targets, Rule A/B and the cold-user cohort. Report cold-item target share separately rather than silently excluding it from interpretation.

Primary metrics are conditional on eligible users and targets, not population-wide service effectiveness. A composite all-user metric and cold-item content-based recommendation are outside the required benchmark.

## 6. Ranking baselines and candidate models

All ranking methods use the common evaluation engine and the same candidate contract.

| Method | Score or ordering |
|---|---|
| Random | Uniform random permutation of eligible items, without replacement; fixed seed and reproducible per-user random stream |
| Historical Popularity | Count of ratings >= 4 per item over all H |
| Recent Popularity | Count of ratings >= 4 per item during the 90 calendar days immediately before the snapshot cutoff |
| Explicit ALS | Dot product of learned user and item factors from explicit ratings; include all historical ratings in fitting |
| Implicit ALS | Dot product of factors learned from binary positive historical interactions (Section 7) |

For popularity baselines, items without qualifying interactions have score zero and remain candidates. Recent Popularity breaks ties by Historical Popularity, then canonical item ID. Historical Popularity breaks ties by canonical item ID. Use a stable canonical ID ordering for all other score ties; ensure deterministic behavior even at the Kth-score boundary. Random recommendations use a documented fixed seed (42) and stable per-user seed derivation independent of iteration order and Python's randomized `hash()`.

The 90-day window is an a priori design choice motivated by observed popularity drift, not an optimized result. A second window or recency decay is optional and not part of the initial scope.

Do not include Item-KNN, neural recommenders, content-based methods, or approximate retrieval in the required benchmark.

## 7. Collaborative filtering and feedback semantics

### 7.1 Explicit ALS

Retain the existing Spark MLlib explicit ALS formulation as a historical model reference, but retrain it under the new protocol and reevaluate it with the common ranking engine. Train on raw ratings 1–5 using `implicitPrefs=False`. Ranking uses unbounded latent dot-product scores; scores above 5 are not intrinsically ranking errors.

For the secondary rating task, compare raw Explicit ALS with simple mean and bias predictors. A centered/bias-residual Explicit ALS variant may be investigated if validation results justify it, but it is not a required initial model. If adopted, fit bias parameters on H, train ALS on residuals, and reconstruct predictions/scores consistently. Document the variant and freeze it before Test.

### 7.2 Implicit ALS

Use Spark MLlib ALS with `implicitPrefs=True`. Construct training input from historical reviews with rating >= 4, mapping each to strength `w_ui = 1`. Do not treat ratings <= 3 as positive, and do not use graded confidence weights in the initial benchmark.

Conceptually, the implicit objective uses preference `p_ui = 1` for observed positive interactions and `p_ui = 0` otherwise, with confidence `c_ui = 1 + alpha * w_ui` for positives and unit confidence elsewhere. Unobserved and excluded low-rating interactions are modeled as low-confidence zero-preference pairs, not known negatives of equal strength. Nevertheless, **all** historical reviews remain in the seen-item mask.

Tune `alpha` only for implicit ALS, alongside regularization and latent dimension as appropriate. Explicit negative confidence and differentiated 4/5-star strengths are potential later experiments, not initial requirements.

### 7.3 Training and selection discipline

Use a small, explicitly declared grid of latent dimensions, regularization strengths, and implicit confidence parameters; record the search space and compute budget in the M2 execution plan before running it. Start from dimensions 32 and/or 64 and a fixed random seed of 42, without assuming historical optimal regularization carries over to this protocol. Keep `maxIter` fixed and recorded unless deliberately included in the grid. Ensure CLI parameters are respected and inactive parameters are not presented as tuned.

Select ranking configurations by validation macro NDCG@10. If exact ties occur, prefer lower rank, then a stable predeclared configuration order. For rating prediction, select a rating configuration by validation RMSE if it differs from the ranking configuration; label these selections separately and never present one as optimized for both tasks unless they coincide. Secondary metrics are descriptive, not additional selection objectives.

## 8. Ranking metrics

Use binary relevance and K in {5, 10, 20}. Let `L_u(K)` denote the first K ranked candidates and `h_u(K) = |L_u(K) intersect R_u|`.

- **Precision@K:** `h_u(K) / K`.
- **Recall@K:** `h_u(K) / |R_u|`.
- **DCG@K:** sum over ranks j = 1..K of `1[L_u[j] in R_u] / log2(j + 1)`; missing positions contribute zero.
- **IDCG@K:** sum over ranks j = 1..min(K, |R_u|) of `1 / log2(j + 1)`.
- **NDCG@K:** `DCG@K / IDCG@K`.

Aggregate these metrics as the arithmetic mean over users in the specified cohort (macro average). No user weighting by number of interactions or relevant targets. All model comparisons use identical cohort membership. A list shorter than K is permitted only when the candidate universe itself contains fewer than K items; Precision retains denominator K. A nonempty target set ensures Recall and NDCG denominators are defined.

**NDCG@10 is the primary ranking metric.** Report Recall@10 and Precision@10 as secondary metrics, plus the same three metrics at K=5 and K=20 as sensitivity checks. Report Catalog Coverage@10 as the number of distinct recommended items across cohort users divided by `|I_H|`, independent of factor coverage. Do not infer intra-list diversity from this aggregate coverage metric.

Include the oracle Precision@K bound, macro mean of `min(K, |R_u|) / K`, and the analytical expectation of random Precision@K, macro mean of `min(K, |C_u|) * |R_u| / (K * |C_u|)`. Compare actual random-baseline results with this expectation as a sanity check, accounting for sampling variability. Compute these references on the actual cohort, not by copying historical summary values. For example, M0.1 found an oracle P@10 of 0.2183 on final Rule A; Rule B has its own bound. Unobserved products are counted as non-hits for these offline metrics, not proven irrelevant products.

MAP, MRR, graded NDCG, novelty and other beyond-accuracy measures are not required initially.

## 9. Secondary rating prediction task

Evaluate RMSE and MAE over observed future ratings (all 1–5 stars), on the common warm-user/warm-item subset defined by H. Do not filter to positive reviews or Rule B. Use a micro average over interaction rows, with identical pairs for all rating methods.

Required predictors:

- **Global Mean:** the mean rating in H.
- **User + Item Bias:** `r_hat_ui = mu + b_u + b_i`, with `mu` estimated on H and user/item bias terms estimated using regularized least squares on H. Specify regularization, iteration/convergence rule and validation selection in the baseline configuration; no statistics from E enter fitting.
- **Explicit ALS:** predictions from the selected explicit rating configuration, as defined in Section 7.

Clip predicted ratings to [1, 5] consistently for the main rating benchmark, and optionally report unclipped Explicit ALS RMSE/MAE as a diagnostic. Do not clip scores for ranking. Count any missing predictions and treat unexpected missing factors on the required warm-pair cohort as a model validation failure. Cold rating pairs are excluded explicitly and counted, not silently removed by Spark `coldStartStrategy=drop`. A cold rating benchmark is not required.

## 10. Segment analysis and reporting

Compute segment membership from H only and freeze the following descriptive bins before model benchmarking:

- User historical review count: 1–2, 3–4, 5–9, 10–19, 20+; report cohort size and ranking metrics by bin. Also report the historical positive-count distribution and the size of the zero-positive segment under Rule A.
- Item historical popularity: rank items by Historical Popularity; head = top 1%, mid-tail = next 19%, tail = remaining 80%. Use deterministic item ID tie-breaking and floor-based boundaries (at least one head item for a nonempty catalog). Report relevant target counts, retrieved target counts, and target-level recall@10 per tier (`hits across users / relevant targets across users`), along with recommendation share by tier. Clearly distinguish target-level recall from macro user Recall@10.

Report cohort sizes, support and denominators with all metrics. Include absolute NDCG@10 differences and relative lift versus the strongest required non-personalized baseline when its value is nonzero. Interpret segment differences cautiously when support is small. The same validation and final reporting schema must apply to all models.

Paired user-level bootstrap intervals on the primary ranking comparison are optional after the benchmark is complete; no claims of statistical significance without an uncertainty analysis. No offline result establishes causal uplift in CTR, conversion or revenue.

## 11. Computation, reproducibility and tests

Train ALS and perform ETL in the validated Docker/Spark environment. Keep evaluation independent of Spark runtime where practical by exporting user/item factors and snapshot-aligned identifiers. Use float32 NumPy batched scoring, initially batch size 512, with all-seen-item masking and partial top-K extraction followed by sorting the selected candidates. Handle cutoff ties deterministically, including candidates not initially selected by `argpartition`. Never materialize the full user–item score matrix. Start with sequential batches; parallelization is optional after measuring actual runtime. Full-catalog evaluation on all eligible users is the default for validation and test.

M0.1 synthetic benchmarks support this approach but are not end-to-end evaluation or API latency measurements. Verify real-factor numerical behavior and timing, particularly any floating-point warnings, and measure actual evaluation memory/runtime. No ANN or vector database is required at this scale.

Use snapshot-specific, non-overwriting artifact paths and record: dataset fingerprint, split boundaries/counts, snapshot ID, mapping/seen-history version, eligibility counts, candidate and metric configuration, seeds, model hyperparameters, software versions, run ID, model/metric artifacts, elapsed time, and source revision (including dirty working-tree status where relevant). Track benchmark runs using MLflow and machine-readable result summaries. Do not overwrite historical results.

Minimum automated checks:

1. Data contract, exact expected split counts, disjoint user–item pairs, day-aligned boundaries and strict chronology.
2. Snapshot isolation: a future-only user/item or rating cannot alter historical catalogs, mappings, popularity, bias statistics or seen masks; evaluation targets remain independent of factor availability.
3. Hand-computed Precision, Recall, NDCG and oracle examples, including multiple targets, missing hits, different user target counts, empty relevance eligibility and fewer than K candidates.
4. Candidate exclusion, unique recommendations, all-rating masking, full-catalog behavior, deterministic ties at the K boundary, and top-K agreement with an exhaustive stable sort on small matrices.
5. Cold-user and missing-item-factor fallback, non-finite score rejection, identical model cohort and target membership, and coverage accounting.
6. Reproducible Random and popularity baselines, recent-window boundaries, train-only bias fit, warm-pair rating metrics and rating clipping.
7. Smoke checks on real snapshots; random metric magnitude and oracle bounds; report actual runtime and numerical failures instead of suppressing them.

## 12. Milestones and acceptance criteria

| Milestone | Required outputs / acceptance |
|---|---|
| M1.0 — Protocol design | This specification reviewed and frozen; no model training. |
| M1.1 — Data and evaluation engine | Timestamp-preserving data preparation, G1 partitions, history/target manifests, common scoring/masking/metrics implementation, snapshot isolation and synthetic correctness tests passing. Reproduce M0.1 cohort counts or explain any discrepancy before proceeding. |
| M1.2 — Baseline benchmark | Random, Historical Popularity, Recent Popularity, Global Mean, User + Item Bias executed on **Validation only**; comparable tables, sanity checks, segment reports, reproducible configuration and logged runtime. No ALS benchmarking or model-based Test evaluation. |
| M2 — Collaborative filtering benchmark | Explicit/Implicit ALS evaluated and selected on Validation; configurations frozen; selected models and baselines refit on Train + Validation; final Test comparison, coverage and segment diagnostics, documented limitations. Success means a trustworthy comparison, not a predetermined improvement over popularity. |

M3 (serving and engineering closure) will use the same candidate, masking, fallback and score semantics. M4 (interview preparation) will use only results supported by the corrected protocol. Serving refactoring, API latency claims, online experimentation, cloud deployment and neural/hybrid models are outside this document's implementation scope.

## 13. Limitations and interpretation

- Reviews are sparse, self-selected, and missing not at random (MNAR). Unreviewed items cannot be labeled as true negatives, and offline hits do not establish counterfactual user preferences.
- The upstream 5-core selection used the full dataset horizon. It retrospectively favors surviving/active users and items; it cannot be undone with this extract. Global splitting prevents additional future-to-past leakage in our pipeline, not all dataset-level selection bias.
- Timestamps describe review dates with day-level granularity, not purchases, exposures or precise action ordering. Evaluation targets aggregate across a fixed future window rather than modeling sequential next-item interactions.
- The test window ends on 2014-07-23, is longer than validation, and comes from one historical dataset. Results are conditional on this catalog, eligibility and time period; no external or online generalization claim is implied.
- Cold items absent from history are unretrievable by this benchmark; report their prevalence. Users inactive in E or without eligible positives are outside the primary metric population.
- Historical validation-only ranking metrics are invalid for catalog recommendation and must not be compared with the new metrics as if they were measured on the same task. Historical RMSE is also not a controlled baseline under the new split.

### Internal evidence

The local repository audit (a private repository audit record) and M0.1 data audit (`docs/research/electronics/m0_1_data_audit_report.md`) contain the diagnostic evidence for G1, data integrity, eligibility counts, popularity drift and computational feasibility. They remain internal; the protocol is intended to be public-facing after review.
