# M2a — Collaborative Filtering Validation Benchmark: Completion Report

> **Historical report.** Milestone scientific report from the experimental sequence. This document preserves the scientific record of a completed milestone. Some model selections or protocol interpretations were later superseded; see the Electronics and MovieLens final closures for the current consolidated conclusions.


Scope: **Validation only** (`dev_train_to_val`). No Final/Test target was loaded, no Test recommendation was generated, no Test metric was computed, and nothing here is a Final/Test recommendation. No commits were made.

- Benchmark id: `M2A_20261203T224805Z_6b8e6b22`
- Summary run: `20261203T230116Z_b154ce65` (`artifacts/protocol_v1/runs/dev_train_to_val/als_benchmark/`)
- Machine-readable results: `experiments/electronics/m2a/summary.json`, `experiments/electronics/m2a/tables.md`, per-run `ranking_metrics.json` / `rating_metrics.json` / `extra.json` / `run_manifest.json` under `artifacts/protocol_v1/runs/dev_train_to_val/{als_explicit,als_implicit}/<run_id>/`, factor and train manifests under `artifacts/protocol_v1/factors/dev_train_to_val/M2A_20261203T224805Z_6b8e6b22/<config_id>/`
- Plots: `experiments/electronics/m2a/plots/{best_vs_baselines,hyperparameters,explicit_rmse_vs_ndcg,activity_segments,tiers}.png`
- Declaration: `experiments/electronics/m2a/search_space_declaration.json` (embedded `declaration_sha256` = `a93c50d17f1664f518b9f0f14b9c54ba06348fb791f3fa1137e37bf9ffcde821`; file sha256 `243a100e…abc083`)

---

## 1. Executive summary

1. **All 14 declared configurations trained, exported, verified and evaluated; 0 failures, 0 numerical-check failures.** (6 explicit, 8 implicit; seed 42, maxIter 10.)
2. **Neither ALS family beats Recent Popularity on Validation ranking** (Rule B NDCG@10 0.02381), and the implicit family does not beat Historical Popularity (0.01468) either:

   | Model | Rule B NDCG@10 | Δ vs Recent Pop. | Rel. lift | Cov@10 |
   |---|---|---|---|---|
   | Recent Popularity (frozen reference) | 0.02381 | 0 | 0% | 0.00026 |
   | Historical Popularity | 0.01468 | −0.00913 | −38.3% | 0.00029 |
   | **Best implicit** `als_implicit_r64_reg0.05_a40` | **0.01281** | −0.01100 | −46.2% | 0.03173 |
   | **Best explicit** `als_explicit_r64_reg0.05` | **0.00022** | −0.02359 | −99.1% | 0.15191 |
   | Random | 0.00008 | −0.02374 | −99.7% | 0.99972 |

   The best implicit config is 12.7% below Historical Popularity. This is an acceptable scientific outcome per the task definition.
3. **Explicit ALS on raw ratings (no biases) is at random ranking level and is worse than both rating baselines.** Best clipped RMSE 1.41718 (`als_explicit_r64_reg0.2`) vs Global Mean 1.15689 and Bias λ=5 1.08466 (+22.5% and +30.7% worse). Its Top-K lists sit ~95–100% in the tail (low-count items) and its hit counts are within the random range (§9).
4. **Implicit ALS is popularity-like but less accurate**: ~90–99% of recommendation slots are head items, zero tail retrieval, Cov@10 of 1–3% of the catalog (≈600–2,000 distinct items), vs 0.03% for the popularity baselines. It gives modestly broader coverage at the cost of ~46–49% NDCG@10 relative to Recent Popularity.
5. **Provisional Validation selections** (pending owner review): ranking-implicit `als_implicit_r64_reg0.05_a40`; ranking-explicit `als_explicit_r64_reg0.05`; rating `als_explicit_r64_reg0.2`. Selection ranking-vs-rating is independent, and the two explicit winners differ (RMSE ≠ NDCG).
6. **Boundary limitation**: the implicit winner is at the edge of the grid on all three dimensions (rank 64 = max, regParam 0.05 = min, alpha 40 = max); the explicit ranking winner is at the regParam minimum (0.05) and rank maximum; the explicit rating winner is at the rank maximum but interior in regParam (0.2). Differences among implicit configs are small (NDCG@10 0.01219–0.01281), single-seed, and there is no uncertainty analysis, so no significance claim is made.
7. **Spark regularization semantics verified**: Spark ALS-WR scales the ridge term by the per-user/per-item interaction count; verified via an independent normal-equation residual (≈1e-8 weighted vs ≈1e-2–1e-1 unweighted).
8. **M1.2 label corrected (documentation only)**; the computation was correct.
9. Full regression: host 107 passed / 22 skipped; Docker 129 passed / 0 skipped.

---

## 2. M1.2 segment-label verification

- Finding: the M1.2 report labelled activity segments "by # positive history interactions". The implementation (and protocol §10) defines segments by **total** historical review count of any rating (`hist_total_count` → `_assign_activity_bins`).
- Verification: stored Rule B and Rule A bins equal bins recomputed from `hist_total_count` exactly (0 mismatches). Bins recomputed from `hist_pos_count` would instead yield 13,109 / 14,892 / 13,869 / 5,357 / 2,357 users in Rule B, which does not match the stored 7,805 / 14,517 / 17,102 / 6,914 / 3,246.
- Action: **documentation-only**. Label edited in `docs/research/electronics/m1_2_completion_report.md` (with an explicit correction note) and in `experiments/electronics/m1_2/analyze_baselines.py` (two label strings). `tables.md` and `plots/` were regenerated from the unchanged run JSON; the regenerated `summary.json` is byte-identical and all table numbers are identical.
- Preserved evidence: the original report, script, tables, summary and plots are in `experiments/electronics/m1_2/pre_m2a_label_fix/`.
- Command: `PYTHONPATH=. uv run python experiments/electronics/m1_2/analyze_baselines.py --benchmark-id 20261203T222701Z_42e47b17`. No M1.2 run artifact was modified.

---

## 3. Implemented training and export changes

New code (untracked, uncommitted):

| File | Lines | Purpose |
|---|---|---|
| `src/models/als_protocol.py` | 937 | Stage 1 (Docker/Spark): declared grid, `AlsConfig`, training-input validation (history only, dev-only guard), Spark ALS build with param read-back, factor export through the `FactorArtifacts` contract (Spark ids, full provenance), verification (Spark-prediction agreement, normal-equation check, round-trip digest, explicit train RMSE), `train_and_export_one`, `record_failure`, `run_training`, `save_factors_once` / `load_factors` (sha256) |
| `src/evaluation/als_benchmark.py` | 690 | Stage 2 (host NumPy): baseline references, float64 verification, cold-fallback equivalence, `evaluate_trained_config`, `write_failed_run`, `select_best`, `grid_boundary_flags`, `summarize_benchmark`, `evaluate_benchmark` |
| `tests/test_als_protocol.py` | 483 | 23 tests (17 host + 6 Spark-marked) |
| `src/pipeline.py` (modified, +64/−1) | | New subcommands `train-als` and `benchmark-als` (lazy imports). Legacy commands untouched. |

Design points:

- **Training inputs.** Explicit: `history_interactions.parquet` (1,348,000 rows, 183,414 users, 61,195 items, ratings 1–5, 271,076 low-rating rows included), `implicitPrefs=False`, raw ratings. Implicit: `history_positives.parquet` (1,076,924 rows, 180,118 users, 60,835 items), constant weight 1.0, `implicitPrefs=True`. Validation targets are never read by training; the dev-only guard rejects any other snapshot.
- **Spark semantics.** `regParam` is applied "ALS-WR": ridge term = `regParam × n` (n = the user's/item's interaction count; positives only for implicit). Implicit uses confidence `1 + alpha·|r|` through the Gram-matrix trick. `alpha` is inactive for explicit ALS and recorded as such. Spark updates items first and users last per iteration, so the normal-equation check re-solves **user** factors from the exported item factors (an initial version re-solved items from users and gave a residual of 0.037; fixed, see §10).
- **All config parameters are read back from the fitted Spark model** (rank, maxIter, regParam, alpha, implicitPrefs, seed, nonnegative=False, coldStartStrategy) and recorded in `train_manifest.json`; a test asserts parameter propagation.
- **Export.** Factors are keyed by Spark ids (dense id → protocol id mapping validated against the snapshot mapping version), float32, written exclusive-create (non-overwriting), sha256-recorded, and read back for a round-trip digest check. Corrupt factors, mismatched mappings, mismatched snapshot ids and tampered files are rejected (tests).
- **Evaluation.** Existing exact full-catalog NumPy engine (float32, batch 512, all-rating seen-mask, deterministic Top-K) is used unchanged. Missing-factor policy: users without a factor → Historical Popularity; factorless items rank below scored items.
- **Reporting.** Non-overwriting exclusive-create JSON, `run_type=benchmark`, MLflow experiment `protocol_v1_benchmark`.

---

## 4. Declared experimental grid

Declared in `experiments/electronics/m2a/search_space_declaration.json` **before execution** (seed 42, maxIter 10); no grid expansion occurred.

| Family | rank | regParam | alpha | Configs |
|---|---|---|---|---|
| Explicit (`implicitPrefs=False`, raw 1–5) | {32, 64} | {0.05, 0.20, 0.80} | inactive | 6 |
| Implicit (`implicitPrefs=True`, positives, weight 1.0) | {32, 64} | {0.05, 0.20} | {10, 40} | 8 |

One pilot per family (`als_explicit_r64_reg0.2`, `als_implicit_r64_reg0.2_a10`) was run first and counts toward the grid. All 14 attempted (table in `experiments/electronics/m2a/tables.md` §1):

| # | Config | Run id |
|---|---|---|
| 1 | als_explicit_r32_reg0.05 | `20261203T225654Z_2ef06130` |
| 2 | als_explicit_r32_reg0.2 | `20261203T225721Z_73cb9152` |
| 3 | als_explicit_r32_reg0.8 | `20261203T225741Z_6396109f` |
| 4 | als_explicit_r64_reg0.05 | `20261203T225809Z_a511c196` |
| 5 | als_explicit_r64_reg0.2 (pilot) | `20261203T224944Z_3fc2066f` |
| 6 | als_explicit_r64_reg0.8 | `20261203T225829Z_fe6bd011` |
| 7 | als_implicit_r32_reg0.05_a10 | `20261203T225852Z_9010a194` |
| 8 | als_implicit_r32_reg0.05_a40 | `20261203T225914Z_c467fdfa` |
| 9 | als_implicit_r32_reg0.2_a10 | `20261203T225936Z_d1892cf4` |
| 10 | als_implicit_r32_reg0.2_a40 | `20261203T225959Z_edffc5af` |
| 11 | als_implicit_r64_reg0.05_a10 | `20261203T230022Z_b53f4896` |
| 12 | als_implicit_r64_reg0.05_a40 | `20261203T230045Z_5d86705f` |
| 13 | als_implicit_r64_reg0.2_a10 (pilot) | `20261203T225007Z_08810808` |
| 14 | als_implicit_r64_reg0.2_a40 | `20261203T230108Z_ba451f10` |

Declared 14 / ok 14 / failed 0 / not run 0. The summary run re-verified the declaration hash against the file.

---

## 5. Execution environment and measured computational requirements

- **Training (Docker `amazon-recommender:dev`)**: Spark/PySpark 4.0.1, Java 21.0.13.1, Scala 2.13.16, Python 3.11.18, NumPy 2.2.6, Linux aarch64, 10 CPUs, `local[8]`, driver memory 4 g, shuffle partitions 10, default parallelism 10, Arrow enabled, UTC.
- **Evaluation (host, macOS arm64)**: NumPy via `uv` with Apple Accelerate (version in each run manifest). The host has no Java, hence the two-stage split.
- Costs (full per-config table: `tables.md` §10):

| Quantity | Rank 32 | Rank 64 |
|---|---|---|
| Spark fit (maxIter 10) | 9.2–10.6 s | 19.3–25.1 s |
| Export (factors → npz) | 0.4–0.6 s | 0.5–1.9 s |
| Spark verification (prediction agreement, normal-eq, train RMSE) | 1.0–1.5 s | 1.6–3.2 s |
| Train total (fit + export + verify) | 11.9–13.8 s | 22.8–31.5 s |
| JVM peak RSS | 1.24–2.47 GiB | 1.62–2.28 GiB |
| Python process peak RSS (as recorded in the train manifest) | 0.63–0.76 GiB | 0.80–0.98 GiB |
| Factor file | 30 MiB | 59–60 MiB |
| Rule A scoring (51,086 users × 61,195 items) | 19.0–26.9 s | 19.0–27.2 s |
| Metrics / rating eval | 0.3 s / ≤0.012 s | 0.3 s / ≤0.025 s |

- Caveats: the two pilots ran in a shared JVM, so their peak RSS includes the other config's footprint. JVM peak RSS is not monotone in rank (GC timing). Single measurements, no repeats. Scoring is faster for the high-regularization explicit configs (19 s), which concentrate on few items. Summed in-container train time for the 14 configs ≈ 4.6 min (excluding container/JVM startup) and summed Rule A scoring ≈ 5.5 min; everything ran on a single laptop-class machine.

---

## 6. All Validation ranking results

Rule B (primary, 49,584 users), K=10 unless noted. Full P/R/NDCG at K=5/10/20 for Rule B and Rule A are in `tables.md` §2 and in each run's `ranking_metrics.json`. Rule A (51,086 users) results were computed once per config; Rule B was derived through `select_cohort`.

| Config | P@10 | R@10 | NDCG@5 | **NDCG@10** | NDCG@20 | Cov@10 | Δ vs Recent | Rel. lift |
|---|---|---|---|---|---|---|---|---|
| Random | 0.00003 | 0.00018 | 0.00004 | 0.00008 | 0.00012 | 0.99972 | −0.02374 | −99.7% |
| Historical Pop. | 0.00476 | 0.01893 | 0.01284 | 0.01468 | 0.02158 | 0.00029 | −0.00913 | −38.3% |
| **Recent Pop. (ref.)** | 0.00738 | 0.03448 | 0.02009 | **0.02381** | 0.02835 | 0.00026 | 0 | 0% |
| explicit r32 reg0.05 | 0.00003 | 0.00014 | 0.00005 | 0.00008 | 0.00014 | 0.16993 | −0.02373 | −99.7% |
| explicit r32 reg0.2 | 0.00004 | 0.00021 | 0.00005 | 0.00010 | 0.00014 | 0.23530 | −0.02371 | −99.6% |
| explicit r32 reg0.8 | 0.00003 | 0.00015 | 0.00007 | 0.00009 | 0.00020 | 0.00206 | −0.02373 | −99.6% |
| explicit r64 reg0.05 ★ | 0.00005 | 0.00029 | 0.00020 | 0.00022 | 0.00026 | 0.15191 | −0.02359 | −99.1% |
| explicit r64 reg0.2 | 0.00006 | 0.00030 | 0.00008 | 0.00014 | 0.00020 | 0.20835 | −0.02367 | −99.4% |
| explicit r64 reg0.8 | 0.00003 | 0.00017 | 0.00007 | 0.00009 | 0.00019 | 0.00155 | −0.02372 | −99.6% |
| implicit r32 reg0.05 a10 | 0.00443 | 0.01919 | 0.01019 | 0.01275 | 0.01592 | 0.00969 | −0.01106 | −46.5% |
| implicit r32 reg0.05 a40 | 0.00425 | 0.01827 | 0.00971 | 0.01221 | 0.01542 | 0.01830 | −0.01161 | −48.7% |
| implicit r32 reg0.2 a10 | 0.00441 | 0.01901 | 0.01018 | 0.01263 | 0.01580 | 0.01003 | −0.01119 | −47.0% |
| implicit r32 reg0.2 a40 | 0.00424 | 0.01816 | 0.00973 | 0.01219 | 0.01540 | 0.01822 | −0.01162 | −48.8% |
| implicit r64 reg0.05 a10 | 0.00419 | 0.01815 | 0.01022 | 0.01242 | 0.01570 | 0.01672 | −0.01139 | −47.8% |
| implicit r64 reg0.05 a40 ★ | 0.00440 | 0.01899 | 0.01033 | **0.01281** | 0.01569 | 0.03173 | −0.01100 | −46.2% |
| implicit r64 reg0.2 a10 | 0.00418 | 0.01819 | 0.01020 | 0.01244 | 0.01568 | 0.01706 | −0.01137 | −47.8% |
| implicit r64 reg0.2 a40 | 0.00436 | 0.01891 | 0.01033 | 0.01276 | 0.01570 | 0.03209 | −0.01105 | −46.4% |

(★ = best of family. Oracle P@10 = 0.2172, expected-random P@10 = 3.62e-05.)

**Cold users** (5,261, no factor in either family): handled by the missing-factor policy → Historical Popularity, reusing the M1.2 cold-user reference (`20261203T222720Z_8e2d5682`; NDCG@10 0.02249, P@10 0.01102, R@10 0.02400). The engine path was checked to be exactly equivalent: all slots are user-fallback and the max absolute metric difference vs the stored Historical Popularity result is 0.0 (`cold_fallback_check_{als_explicit,als_implicit}.json`).

Notes: factor coverage of Rule B users is 100% in both families; Rule A contains 1,502 users (2.94%) without an implicit factor (history with no positives) and these received the Historical Popularity fallback in all 8 implicit configs (15,020 fallback slots at K=10).

---

## 7. All Explicit ALS rating results

139,795 common warm validation pairs, explicit user/item indices; 0 missing predictions in every run. Predictions clipped to [1,5] for the primary RMSE/MAE.

| Model | rank/reg | RMSE (clipped) | MAE (clipped) | RMSE (unclipped) | Clipped frac | vs Global Mean | vs Bias λ=5 | Train RMSE | Gen. gap |
|---|---|---|---|---|---|---|---|---|---|
| Global Mean | – | 1.15689 | 0.92060 | 1.15689 | 0% | – | – | – | – |
| User+Item Bias λ=5 | – | **1.08466** | 0.80308 | 1.08500 | 2.17% | – | – | – | – |
| explicit_r32_reg0.05 | 32/0.05 | 1.75454 | 1.45879 | 1.78106 | 6.80% | +51.7% | +61.8% | 0.1524 | 1.602 |
| explicit_r32_reg0.2 | 32/0.2 | 1.42232 | 1.15933 | 1.43404 | 2.28% | +22.9% | +31.1% | 0.4809 | 0.942 |
| explicit_r32_reg0.8 | 32/0.8 | 1.44288 | 1.23442 | 1.44869 | 1.65% | +24.7% | +33.0% | 1.2301 | 0.213 |
| explicit_r64_reg0.05 | 64/0.05 | 1.65358 | 1.37711 | 1.67286 | 5.26% | +42.9% | +52.5% | 0.1291 | 1.524 |
| **explicit_r64_reg0.2 ◆** | 64/0.2 | **1.41718** | 1.16041 | 1.42901 | 2.11% | +22.5% | +30.7% | 0.4663 | 0.951 |
| explicit_r64_reg0.8 | 64/0.8 | 1.44279 | 1.23430 | 1.44889 | 1.65% | +24.7% | +33.0% | 1.2301 | 0.213 |

(RMSE vs reference is relative; positive = worse. Gen. gap = validation RMSE − train RMSE. Implicit scores were not evaluated as ratings.)

Interpretation: low `regParam` overfits (train RMSE 0.13–0.15 with a gap of 1.5–1.6). At `regParam` 0.8 the solution is heavily regularized and rank-independent (train RMSE 1.2301 for both ranks, validation RMSE 1.4428 / 1.4428, nearly identical Top-K lists with ~100–130 distinct items); I did not investigate why this collapsed solution is worse than Global Mean on the warm validation pairs (1.443 vs 1.157), so I make no claim about its mechanism. A pure dot product has no bias term, so the (high) mean rating has to be represented by the latent factors, which is a plausible reason for the weak result but was not tested here. No explicit config comes within 0.33 RMSE of the bias baseline.

---

## 8. Provisional model selections

Provisional, Validation-only, pending M2b authorization. Ties would go to lower rank, then predeclared order (none occurred).

| Task | Config | Value | vs reference | Run id | Grid boundary |
|---|---|---|---|---|---|
| Ranking, explicit | `als_explicit_r64_reg0.05` | NDCG@10 0.00022 | −0.02359 vs Recent (−99.1%) | `20261203T225809Z_a511c196` | rank max, regParam min |
| Ranking, implicit | `als_implicit_r64_reg0.05_a40` | NDCG@10 0.01281 | −0.01100 vs Recent (−46.2%); −12.7% vs Historical | `20261203T230045Z_5d86705f` | rank max, regParam min, alpha max |
| Rating, explicit | `als_explicit_r64_reg0.2` | RMSE 1.41718 | +0.33251 vs Bias (+30.7%) | `20261203T224944Z_3fc2066f` | rank max, regParam interior |

Rank has only two declared values, so it is always "at a boundary"; the regParam / alpha flags are the informative ones. Boundary winners are reported as **limitations**, not resolved by expanding the grid:
- The implicit optimum is at the corner of the declared region, so a better configuration may exist outside it (higher rank, higher alpha, lower regParam). The observed trend is small (rank 64 ≥ rank 32 only when alpha 40; reverse for alpha 10).
- No ALS model beats its relevant baseline, so no model is "recommended" over the popularity baselines on Validation ranking.

---

## 9. Segment, tier and coverage analysis

**Explicit vs implicit.** Implicit NDCG@10 is ~55–160× that of explicit (0.0122–0.0128 vs 0.00008–0.00022). Explicit hit counts at K=10 (hits = P@10 × 10 × 49,584): 14, 21, 13, 26, **29**, 13 for the six configs vs ≈18.0 expected for random (SD ≈4.2). The largest is +2.6 SD, but 6 configs were examined and r64_reg0.8 / r32_reg0.8 at 13 hits are below random; this is consistent with random-level ranking and is **not** evidence of signal. Explicit ALS is a rating predictor; its Top-10 slots are 94.5–100% tail items. (My hypothesis, not separately verified, is that the unbounded dot product favors sparse, high-norm items.)

**ALS vs popularity.** Both popularity baselines are single fixed lists (Cov@10 ≈ 0.03%). Recent Popularity benefits from temporal adjacency to the Validation window (it also leads Historical Popularity at every K), which ALS here cannot exploit because it has no recency signal. Implicit ALS trails Historical Popularity overall (−12.7%) and wins only in the 3–4-review activity segment (0.01402 vs 0.01318).

**Hyperparameter effects** (see `hyperparameters.png`):
- *Rank:* implicit r64 vs r32 is NDCG-neutral to slightly positive at alpha 40 (+0.00060 / +0.00057) and slightly negative at alpha 10 (−0.00033 / −0.00019). Rank doubles fit time (~10 s → ~20–25 s). Explicit ranking improves with rank in NDCG at reg 0.05 / 0.2 (0.00008 → 0.00022; 0.00010 → 0.00014) but these are near random level.
- *Regularization:* implicit regParam 0.05 vs 0.2 changes NDCG by ≤0.00012 (and the Cov@10 by ≤0.0004), i.e. almost no effect in this range. Explicit regParam has strong effects on RMSE (best at 0.2) and on coverage (reg 0.8 collapses to ~100–130 distinct items, Cov@10 0.0016–0.0021).
- *Alpha:* implicit alpha 40 vs 10 lowers NDCG at rank 32 (−0.00054 / −0.00044) and raises it at rank 64 (+0.00039 / +0.00032); in both cases it roughly doubles Cov@10 (0.0097 → 0.018; 0.017 → 0.032).
- *All differences among the implicit configs are small relative to what a single seed can support; no uncertainty analysis was done and no significance is claimed.*

**RMSE vs NDCG** (`explicit_rmse_vs_ndcg.png`): the rankings disagree. By RMSE the order is r64_0.2 < r32_0.2 < r64_0.8 < r32_0.8 < r64_0.05 < r32_0.05; by NDCG@10 it is r64_0.05 > r64_0.2 > r32_0.2 > r64_0.8 > r32_0.8 > r32_0.05. The best RMSE config is second-best on NDCG and the best NDCG config has the second-worst RMSE; with random-level ranking this disagreement carries no information beyond "RMSE selection does not select a ranker".

**Activity segments** (Rule B NDCG@10; total historical review count; `activity_segments.png`):

| Segment | Users | Hist. Pop. | Recent Pop. | Best implicit | Best explicit | Implicit vs Recent |
|---|---|---|---|---|---|---|
| 1–2 | 7,805 | 0.02017 | 0.02675 | 0.01327 | 0.00024 | −50.4% |
| 3–4 | 14,517 | 0.01318 | 0.02314 | 0.01402 | 0.00031 | −39.4% |
| 5–9 | 17,102 | 0.01417 | 0.02389 | 0.01245 | 0.00021 | −47.9% |
| 10–19 | 6,914 | 0.01448 | 0.02279 | 0.01190 | 0.00014 | −47.8% |
| 20+ | 3,246 | 0.01130 | 0.02156 | 0.01020 | 0.00000 | −52.7% |

Implicit is lowest relative to Recent Popularity for the most-active (20+) and least-active (1–2) users; there is no segment where it exceeds Recent Popularity. The 20+ segment is the lowest or near-lowest for the implicit and Historical Popularity rows; I did not analyze why. Per-segment numbers for every config are in `tables.md` §7b. Cells are based on 3,246–17,102 users; no segment-level uncertainty was computed.

**Item tiers** (head = top 1% by training popularity = 25,201 relevant targets, mid-tail = next 19% = 46,926, tail = 80% = 37,757; target shares 22.9% / 42.7% / 34.4%; `tiers.png`):

| Model | Head recall (slot share) | Mid-tail | Tail |
|---|---|---|---|
| Historical Pop. | 0.0936 (100%) | 0 (0%) | 0 (0%) |
| Recent Pop. | 0.1452 (100%) | 0 (0%) | 0 (0%) |
| Implicit best (r64_0.05_a40) | 0.0773 (90.1%) | 0.0050 (9.9%) | 0 (0%) |
| Implicit r32_0.05_a10 | 0.0859 (99.4%) | 0.0007 (0.6%) | 0 (0%) |
| Explicit best (r64_0.05) | 0.0000 (0.01%) | 0.0001 (0.95%) | 0.0005 (99.0%) |

Higher alpha and rank shift slots from head to mid-tail (head share 99.4% → 89.4%), buying coverage and mid-tail recall at the cost of head recall. No implicit config ever returns a tail item in Top-10.

**Coverage and fallback.** Factor coverage on Rule B is 100% for users; item coverage 99.41% (implicit; 60,835 of 61,195 items have a factor) and 100% (explicit); target coverage 99.45% (implicit). Implicit factor-less items go below scored items (no tail slot was affected in Top-10). No item-fallback or popularity-filled slots occurred in Rule B; Rule A only for the 1,502 factor-less users (see §6). Cov@10: explicit 0.0016–0.2353 (driven by random-like tails, not quality); implicit 0.0097–0.0321.

**Costs** are in §5: rank 64 costs about 2× in fit time and memory/disk, for at best +0.0006 NDCG@10 (implicit alpha 40) and a worse result at alpha 10.

---

## 10. Numerical and methodological verification

Every check was run for every config; none was suppressed or skipped (`tables.md` §11; per-run `extra.json` / `train_manifest.json`).

| Check | Result |
|---|---|
| Spark prediction vs exported-factor dot product (explicit) | max abs diff 0.94e-6 – 2.4e-6 |
| Same, implicit scores vs Spark | max abs diff 2.1e-8 – 1.0e-7 |
| Normal-equation residual, weighted λ (user side) | 1.5e-8 – 6.9e-8 for all configs |
| Normal-equation residual, unweighted λ (comparison) | 9.5e-3 – 1.6e-1 (median) → **ALS-WR (weighted-λ) confirmed in 14/14** |
| Export round trip (sha256 and array equality) | exact in 14/14 |
| Independent float64 re-score, 60 users (Top-K list mismatches) | 0 in 14/14 |
| Max relative score error, float32 engine vs float64 | 1.2e-7 – 1.7e-7 |
| Rating predictions, float32 vs independent float64 | max abs diff ≤2.7e-15 |
| Cold-user fallback equivalence (engine vs stored Historical Popularity) | exactly equal (diff 0.0), both families |
| Rating alignment | explicit user/item indices, 139,795 pairs, 0 missing |
| Training input | history only; value range explicit 1–5, implicit exactly 1.0; dev-only guard |

Floating-point warnings: Apple Accelerate emits spurious matmul `RuntimeWarning`s (e.g. "invalid value encountered in matmul") for float32 BLAS calls on the host (300 per explicit config, 291 per implicit config). These are **recorded** in each run (`fp_warnings_observed`) and not suppressed; they are covered by the float64 cross-check, which found no differences (results are finite and match). The 3 warnings reported by the host test run (one is `tests/test_baselines.py:222`, an Accelerate matmul warning) are pre-existing and unrelated to M2a code.

Errors found and fixed during development (all before the final runs):
1. A test expected `ValueError` for an out-of-grid config but the code raises `KeyError`; the test was corrected.
2. The first normal-equation check re-solved **item** factors from user factors and showed a residual of 0.037. Spark updates items first, then users, so the exported pair is consistent on the **user** side. The check was rewritten to re-solve user factors from item factors, after which weighted residuals are ~1e-8 and unweighted ~1e-2–1e-1.
3. An operator-precedence bug in `fp_warnings_observed` was fixed.
4. Cold-check persistence was moved into the factors benchmark directory.

Operational incidents (disclosed):
- A background `nohup … &` launch of the remaining configs was killed when the shell call returned, so only the first config completed; the rest were rerun in the foreground.
- A macOS `sed -i` call failed in `experiments/electronics/m2a/run_remaining_training.sh`, so the script retried `als_explicit_r32_reg0.05`. The `FileExistsError` non-overwrite guard protected the existing factors and manifest. The retry overwrote only the **log file** `experiments/electronics/m2a/logs/train_als_explicit_r32_reg0.05.log`; the stored run and artifacts are untouched.

**Reproducibility diagnostic** (outside the grid; not evaluated as a benchmark, not in any table or the ledger; separate id `DIAG_REPRO_M2A_20261203`; `experiments/electronics/m2a/repro_diagnostic.json`, `repro_metric_check.json`): `als_explicit_r32_reg0.2` and `als_implicit_r32_reg0.2_a10` were retrained with the same seed. Factors are **not bitwise identical** (max abs diff 3.0e-7 / 6.0e-8, file sha256 differs), consistent with non-deterministic floating-point summation order across Spark threads. The effect on metrics is nil here: Rule B NDCG@10 is identical to full precision (explicit 0.00010033, implicit 0.01262691), and no user's Top-10 set changed (Top-20 lists differed for 16 / 3 of 49,584 users). Reproducibility is therefore "to ~1e-7 in factors, identical in reported metrics", not bitwise.

---

## 11. Test and reproducibility results

- Focused: `tests/test_als_protocol.py` — 23 pass in Docker (17 host tests + 6 Spark-marked); on the host the 6 Spark-marked tests skip (no Java).
- Full regression:
  - Host: `uv run pytest -q` → **107 passed, 22 skipped** (skips are Spark-dependent), 3 pre-existing warnings.
  - Docker: `/tmp/dk.sh python -m pytest -q -p no:cacheprovider` → **129 passed, 0 skipped** (previous baselines 90/16 host and 106 Docker, +17 host / +23 Docker new tests).
  - `uv run python -m compileall -q src` → OK.
- Test coverage includes grid declaration, config validation, dev-only guard, training-input semantics, tamper rejection, export alignment, round trip, rejection of corrupt factors / mismatched mappings / mismatched snapshots, coverage equality, engine integration, rating alignment, normal-equation discrimination (weighted vs unweighted), stage-2 smoke end to end, selection ties, and Spark parameter propagation and training.
- Preservation checks: nothing under `data/processed/protocol_v1/snapshots/final_trainval_to_test` is newer than the declaration file (Final/Test snapshot untouched); no file under legacy `data/processed`, `artifacts/als_model`, `artifacts/metrics` is newer than the declaration; no file in the M1.1/M1.2 run directories (`global_mean`, `random`, `historical_popularity`, `recent_popularity`, `user_item_bias`, `baseline_benchmark`) is newer than the declaration; MLflow `ALS_Recommender` (legacy) still has 29 runs; `protocol_v1_benchmark` now has 33 runs in total, which includes the 14 M2a configuration runs + 1 summary run.

**Commands** (in order; `/tmp/dk.sh` is a local helper running `docker run --rm -v "$PWD":/app -w /app -e PYTHONDONTWRITEBYTECODE=1 amazon-recommender:dev "$@"` with `JAVA_HOME` and `PATH` set):

```
PYTHONPATH=. uv run python experiments/electronics/m1_2/analyze_baselines.py --benchmark-id 20261203T222701Z_42e47b17
/tmp/dk.sh python -m src.pipeline train-als --pilot              # benchmark id M2A_20261203T224805Z_6b8e6b22
uv run python -m src.pipeline benchmark-als --benchmark-id M2A_20261203T224805Z_6b8e6b22 --pilot
experiments/electronics/m2a/run_remaining_training.sh                         # loops: /tmp/dk.sh python -m src.pipeline train-als --benchmark-id $BID --config-ids <C>
uv run python -m src.pipeline benchmark-als --benchmark-id M2A_20261203T224805Z_6b8e6b22 --config-ids <the 12 non-pilot ids>
uv run python -m src.pipeline benchmark-als --benchmark-id M2A_20261203T224805Z_6b8e6b22 --summarize
PYTHONPATH=. uv run python experiments/electronics/m2a/analyze_als.py --benchmark-id M2A_20261203T224805Z_6b8e6b22
/tmp/dk.sh python -m src.pipeline train-als --benchmark-id DIAG_REPRO_M2A_20261203 --config-ids als_explicit_r32_reg0.2 als_implicit_r32_reg0.2_a10
PYTHONPATH=. uv run python experiments/electronics/m2a/repro_metric_check.py
/tmp/dk.sh python -m pytest tests/test_als_protocol.py -q -p no:cacheprovider
uv run pytest -q ; /tmp/dk.sh python -m pytest -q -p no:cacheprovider ; uv run python -m compileall -q src
```

Logs are in `experiments/electronics/m2a/logs/`.

**Git status** (HEAD `f8c6be8`; **no commits made**):

```
 M src/pipeline.py                 (+64 / −1)
?? src/evaluation/als_benchmark.py (690 lines)
?? src/models/als_protocol.py      (937 lines)
?? tests/test_als_protocol.py      (483 lines)
```

Everything else (`docs/local/`, `artifacts/**`, `mlruns/`, `data/processed/**`) is gitignored (`git check-ignore` confirmed; `git status` shows no other changes). **All M2a manifests (14 config runs, the summary run, the 14 + 2 train manifests) record `git_dirty=true`** (as do the earlier M1.2 runs), against base HEAD `f8c6be8`, so the run manifests point to a base commit that does not contain the training/evaluation code. For provenance, `experiments/electronics/m2a/code_state_pipeline.diff` holds the `src/pipeline.py` diff and `experiments/electronics/m2a/code_state_sha256.txt` the sha256 of all four code files at completion:

```
1c7d72fb…0fb8  src/models/als_protocol.py
9c261d29…a32e  src/evaluation/als_benchmark.py
4c054c36…6306  tests/test_als_protocol.py
35907f77…9716  src/pipeline.py
```

