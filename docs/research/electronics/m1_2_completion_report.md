# M1.1c + M1.2 Completion Report — Evaluation Integration and Validation Baseline Benchmark

> **Historical report.** Milestone scientific report from the experimental sequence. This document preserves the scientific record of a completed milestone. Some model selections or protocol interpretations were later superseded; see the Electronics and MovieLens final closures for the current consolidated conclusions.


Status: **complete (Validation only, Development snapshot only, nothing committed).**
Canonical benchmark id: `20261203T222701Z_42e47b17` (summary run `20261203T222723Z_60db58f1`).
Git base revision: `72de758b80140b2a996a25489b3941bda315b9ef` (working tree dirty: new, uncommitted M1.1c/M1.2 files; recorded as `git_dirty: true` in every run manifest).

---

## 1. Executive summary

* **Stage A (M1.1c)** added a small reporting/provenance layer, a Random/Popularity/Global-Mean/User+Item-Bias baseline module, a benchmark orchestrator and a `benchmark-baselines` CLI command. All five acceptance-gate checks passed before Stage B started (§2).
* **Stage B (M1.2)** ran every baseline on `dev_train_to_val` only. Populations match the approved values exactly (Rule A 51,086; Rule B 49,584; cold 5,261; warm rating pairs 139,795; catalog 61,195). Final/Test snapshot data was never loaded.
* **Ranking (Rule B, primary, Validation).** Random NDCG@10 = 0.00008; Historical Popularity = 0.01468; **Recent Popularity (90d) = 0.02381** (+62% relative over Historical). Recent Popularity is the **frozen non-personalized reference baseline for M2 lift reporting**.
* **Rating (common warm pairs, n = 139,795).** Global Mean RMSE 1.15689 / MAE 0.92060. User+Item Bias with **λ = 5** is selected (RMSE 1.08466 / MAE 0.80308; −6.24% RMSE and −12.77% MAE vs Global Mean). All four λ values converged (7–45 iterations, monotone objective).
* **Interpretation limits.** Both popularity baselines recommend one identical list to nearly everyone (16–18 distinct items in Rule B @10). They are non-personalized references; they say nothing about personalized-ranking performance. Historical Popularity remains the protocol's missing-factor fallback regardless of which baseline is the lift reference.
* **Reproducibility.** Two complete benchmark executions produced bit-identical metrics (max abs difference 0.0).
* **Cost.** Full benchmark ≈ 22 s wall-clock, ≈ 530 MB peak RSS on the host.
* **MLflow** logging worked with the existing `log_mlflow` helper (no blocker); historical experiment `ALS_Recommender` (29 runs) untouched.

---

## 2. M1.1c integration — completion and acceptance checks

### Delivered (new files unless noted)

| File | Purpose |
|---|---|
| `src/evaluation/reporting.py` | Provenance + non-overwriting JSON writer, cohort integration (Rule A generated once → Rule B via `select_cohort`; cold separate), rating boundary with required explicit user/item indices, MLflow wrapper over `log_mlflow`, `load_benchmark_runs` (excludes smoke runs) |
| `src/evaluation/baselines.py` | Random (per-user seeded), Historical/Recent Popularity wrappers, Global Mean, regularized User+Item Bias (alternating closed-form), Random hit-sanity statistics |
| `src/evaluation/baseline_benchmark.py` | Dev-only orchestrator, population verification, frozen-popularity verification, selection, MLflow logging |
| `src/pipeline.py` (edited) | `benchmark-baselines` subcommand (+ docstring) |
| `tests/test_baselines.py`, `tests/test_reporting.py` | 13 + 7 new tests |

### Provenance recorded per run (`run_manifest.json`)
protocol version, dataset id + **dataset fingerprint** (`af3e7686…`), split id, snapshot id, **mapping fingerprint** (`c5075cc3…`), model family + config, seeds, git revision + dirty flag, software versions (python, numpy, pandas, pyarrow, mlflow, platform), timings, FP-warning counts, command, file list. Metrics/diagnostics/cohort support are in `ranking_metrics.json` / `rating_metrics.json` (+ `extra.json`).

### Synthetic vs real separation
`run_type` ∈ {`benchmark`, `smoke_test`}; smoke run ids carry `SMOKE_`; benchmark mode refuses to run without the real dataset manifest/fingerprint and without exact population match; `load_benchmark_runs` and the analysis script ignore anything not `run_type == "benchmark"`; smoke MLflow runs go to a different experiment (`protocol_v1_smoke_test`). M1.1b synthetic-factor outputs and legacy invalid metrics were never read.

### Acceptance gate (all passed before Stage B)
| Gate | Evidence |
|---|---|
| Lightweight synthetic integration test | `tests/test_reporting.py` runs the whole pipeline in smoke mode on the `tiny_snapshot` fixture (9 runs: 3 ranking, Global Mean, 4 bias, summary) |
| Full reporting path | manifests, ranking/rating/selection JSON content, MLflow metrics/params/tags/artifacts checked in a temp file store |
| Non-overwriting outputs | two executions create disjoint run directories; `write_json_once` and `create_run_dir` raise on existing targets; NaN rejected (`allow_nan=False`) |
| Snapshot/cohort alignment | Rule B derived from Rule A via `select_cohort` equals direct generation for every ranking model (also asserted in the real run: `rule_b_derived_from_rule_a_equals_direct_generation: true`); rating boundary rejects missing indices, misaligned arrays, NaN predictions; Dev-only guard rejects `final_trainval_to_test` even in smoke mode |
| Regression | Docker full suite **106 passed** (86 before + 20 new); host `uv run pytest` 90 passed / 16 skipped (Spark/real-data markers). Both re-run after the last code edit |

---

## 3. Implemented baselines and configurations

| Baseline | Definition / config |
|---|---|
| **Random** | global seed 42; per-user RNG seed = first 8 bytes of SHA-256(`"42\x1f<user_id>"`); samples `min(20, |C_u|)` candidate *ranks* without replacement and maps ranks to item indices by skipping the user's seen items (no score matrix). Order- and cohort-independent; Top-5/10 are prefixes of the one Top-20 list. Never reads relevance targets |
| **Historical Popularity** | frozen order `(-hist_pos_count, canonical_item_idx)`; unseen-item filtering via the standard static-cohort path |
| **Recent Popularity** | frozen order `(-recent_90d_pos_count, -hist_pos_count, canonical_item_idx)`; fixed 90-day window ending at the Train cutoff (1,380,758,400 → 1,388,534,400 unix); no tuning/decay |
| **Global Mean** | μ_H = mean of all 1,348,000 Train ratings = **4.205377** (equals manifest value) |
| **User+Item Bias** | `r̂ = μ_H + b_u + b_i`; minimizes Σ(r−μ−b_u−b_i)² + λ(Σb_u²+Σb_i²); zero init; alternating exact ridge block updates (`np.bincount`); same λ for users and items; grid λ ∈ {1, 5, 20, 50}; stop when max‖Δbias‖∞ < 1e-6 or 500 iterations; fitted on all Train ratings (including < 4); predictions clipped to the rating range [1, 5] (unclipped RMSE also reported) |

Popularity recommendations are plain baselines (their slots are model slots; `popularity_filled_slots = 0`), never called "missing-factor fallback".

---

## 4. Experimental protocol and population verification

* Snapshot: `data/processed/protocol_v1/snapshots/dev_train_to_val/` only. Fitting statistics and popularity orders depend only on Train history (checked: max history timestamp < cutoff; both frozen popularity orders reproduced by independent recomputation from the history; 1,076,924 positive and 125,846 recent positive history ratings).
* Metrics: Validation, relevance = rating ≥ 4 on unseen items, all-rating seen masking, K ∈ {5, 10, 20}.

| Population | Expected | Observed |
|---|---|---|
| Rule A users | 51,086 | 51,086 |
| Rule B users | 49,584 | 49,584 |
| Cold users | 5,261 | 5,261 |
| Common warm rating pairs | 139,795 | 139,795 (0 missing predictions) |
| Catalog | 61,195 | 61,195 |

Relevant targets: Rule B 109,884; Rule A 114,020; cold 23,109. Rule B is derived from the *same* Rule A recommendation set (verified equal to direct generation).

---

## 5. Consolidated ranking results (Validation; macro-averaged)

### Rule B (primary, 49,584 users)
| Model | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Cov@10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Random | 0.00002 | 0.00008 | 0.00004 | 0.00003 | 0.00018 | 0.00008 | 0.00003 | 0.00034 | 0.00012 | 0.99972 |
| Historical Pop. | 0.00678 | 0.01334 | 0.01284 | 0.00476 | 0.01893 | 0.01468 | 0.00478 | 0.04187 | 0.02158 | 0.00029 |
| **Recent Pop. (90d)** | **0.01033** | **0.02403** | **0.02009** | **0.00738** | **0.03448** | **0.02381** | **0.00546** | **0.04901** | **0.02835** | 0.00026 |

Oracle P@5/10/20 = 0.4068 / 0.2172 / 0.1105; analytical expected-random P@K = 3.62e-05.

### Rule A (secondary, 51,086 users) and cold users (separate, 5,261 users)
Rule A differs from Rule B in the 4th decimal for every metric (e.g. NDCG@10: Random 0.00007, Historical 0.01467, Recent 0.02381). Cold users: NDCG@10 Random 0.00003, Historical 0.02249, Recent 0.02767; P@10 0.00002 / 0.01102 / 0.01323; Cov@10 0.577 / 0.00016 / 0.00016. Full tables: `experiments/electronics/m1_2/tables.md` §1.

### Historical vs Recent (Rule B)
Recent is higher at every metric and K: NDCG@10 +62.2%, R@10 +82.1%, P@10 +55.2%; the margin narrows at K = 20 (P +14%, NDCG +31%). Caveat: the Recent window (Oct–Dec 2013) is immediately adjacent to the Validation window (Jan–Mar 2014), a favourable regime for recency; this is one temporal window and is not generalized to Test.

### Improvement over Random
Precision relative to the analytical expected random precision (3.62e-05): Historical 187× / 131× / 132× and Recent 285× / 204× / 151× at K = 5/10/20. Observed-Random NDCG ratios (175×–559×) are noisy because Random produces only ≈ 6–32 hits in total; use the analytical reference.

### Random sanity check (observed vs analytical hits; Rule B)
| K | Observed hits (seed 42) | Expected | SD | z | 20 extra seeds: mean hits | z of mean |
|---|---|---|---|---|---|---|
| 5 | 6 | 8.98 | 3.00 | −0.99 | 9.05 | 0.11 |
| 10 | 17 | 17.96 | 4.24 | −0.23 | 18.10 | 0.15 |
| 20 | 32 | 35.92 | 5.99 | −0.65 | 36.85 | 0.70 |

All 9 cohort × K checks (Rule A/B, cold) lie inside the 95% interval; across 20 additional seeds the mean hits agree with the analytical expectation (|z| ≤ 1.7 for all, ≤ 0.72 for Rule A/B) and empirical SD ≈ analytical SD. The seed-42 check alone has low power at these tiny hit counts; the multi-seed diagnostic is the more informative one.

---

## 6. Consolidated rating results (Validation; n = 139,795 common warm pairs)

| Model | λ | RMSE (clipped) | MAE (clipped) | RMSE (unclipped) | Clipped fraction | Iter. | Converged | Train RMSE | Fit+eval (s) |
|---|---|---|---|---|---|---|---|---|---|
| Global Mean | – | 1.15689 | 0.92060 | 1.15689 | 0% | – | – | – | 0.02 |
| User+Item Bias | 1 | 1.12928 | 0.80421 | 1.13717 | 11.59% | 45 | yes | 0.9343 | 0.49 |
| **User+Item Bias** | **5** | **1.08466** | **0.80308** | 1.08500 | 2.17% | 17 | yes | 0.9751 | 0.20 |
| User+Item Bias | 20 | 1.09334 | 0.83122 | 1.09334 | 0.13% | 9 | yes | 1.0520 | 0.11 |
| User+Item Bias | 50 | 1.10920 | 0.85263 | 1.10920 | 0.01% | 7 | yes | 1.1019 | 0.09 |

* Selected λ = 5 by Validation clipped RMSE: −0.07223 RMSE (−6.24%) and −0.11752 MAE (−12.77%) vs Global Mean.
* **Regularization effect:** U-shaped RMSE. λ = 1 overfits (Train RMSE 0.934 vs Validation 1.129; large biases σ(b_u) = 0.55, range [−2.95, 1.88]; 11.6% of predictions needed clipping); λ = 50 over-shrinks (σ(b_u) = 0.08) and approaches Global Mean. Clipping matters only for small λ (+0.008 RMSE at λ = 1).
* **Convergence:** every fit converged under the declared rule well within the 500-iteration cap; objective monotonically non-increasing in all four fits; final relative objective change ≤ 1e-12.
* **Numerical investigation (documented, objective unchanged):** the fit emitted spurious `RuntimeWarning`s (divide-by-zero / overflow / invalid in `matmul`: 414/162/90/72 for λ = 1/5/20/50) from NumPy 2.2.6's Apple Accelerate BLAS on the objective's dot products. They are recorded in `fit_runtime_warning_count` rather than suppressed. An independent check (`experiments/electronics/m1_2/verify_bias_numerics.py`, `bias_numerics_check.json`) recomputed the objective with `np.sum` (difference ≤ 7e-10 relative to ~1e6), found all biases finite, and verified the normal-equation residual (max |gradient| ≤ 2.7e-4 for users and ≤ 6e-12 for items, tolerance-sized). The warnings do not affect results.

---

## 7. Segment and popularity-tier analysis (Rule B)

### Activity segments (@10; by total historical review count, all ratings)

> **Correction (M2a, documentation only).** This section originally read "by # positive history interactions". The segments were always defined by the **total** number of historical reviews of any rating (protocol §10; `hist_total_count` → `_assign_activity_bins`), and the computation, stored bins and all numbers below were correct. Only the descriptive label was wrong. Verification: the stored Rule B / Rule A bins equal bins recomputed from `hist_total_count` exactly (0 mismatches), whereas bins recomputed from `hist_pos_count` would give 13,109 / 14,892 / 13,869 / 5,357 / 2,357 users for Rule B. Original report, tables and plots are preserved in `experiments/electronics/m1_2/pre_m2a_label_fix/`; `tables.md` and `plots/tiers_and_segments.png` were regenerated from the unchanged run JSON (`summary.json` byte-identical, all table numbers identical).
| Segment | Users | Share | Oracle P@10 | Hist NDCG@10 | Recent NDCG@10 | Recent P@10 | Recent R@10 |
|---|---|---|---|---|---|---|---|
| 1–2 | 7,805 | 15.7% | 0.3058 | 0.02017 | 0.02675 | 0.01015 | 0.03494 |
| 3–4 | 14,517 | 29.3% | 0.1893 | 0.01318 | 0.02314 | 0.00655 | 0.03335 |
| 5–9 | 17,102 | 34.5% | 0.1851 | 0.01417 | 0.02389 | 0.00658 | 0.03621 |
| 10–19 | 6,914 | 13.9% | 0.2200 | 0.01448 | 0.02279 | 0.00732 | 0.03443 |
| 20+ | 3,246 | 6.5% | 0.2923 | 0.01130 | 0.02156 | 0.00881 | 0.02946 |

Recent beats Historical in every segment. The lightest users (1–2 historical reviews) score highest, which tracks their higher target density/oracle bound (they have few seen items, hence many unseen relevant ones) rather than any personalization. No zero-positive-history users exist in Rule B.

### Warm item tiers (K = 10; head = top 1% of history popularity [611 items], mid_tail = next 19% [11,628], tail = 80% [48,956])
| Tier | Share of relevant targets | Historical slots | Recent slots | Historical target recall | Recent target recall | Random slots |
|---|---|---|---|---|---|---|
| head | 22.9% | 100% | 100% | 0.0936 | 0.1452 | 0.99% |
| mid_tail | 42.7% | 0% | 0% | 0 | 0 | 19.06% |
| tail | 34.4% | 0% | 0% | 0 | 0 | 79.96% |

Both popularity baselines allocate all slots to the head, which holds under a quarter of the relevant targets, so 77% of targets are structurally unreachable for them. Random allocates slots in proportion to catalog share (≈1/19/80%).

### Coverage
Catalog coverage@10: Random 0.9997 (~61,178 items); Historical 0.00029 (~18 items); Recent 0.00026 (~16 items); on cold users both popularity baselines cover ~10 items.

### Warm vs cold
| Model | Warm P@10 | Cold P@10 | Warm oracle | Cold oracle | Warm P/oracle | Cold P/oracle | Targets/user warm / cold |
|---|---|---|---|---|---|---|---|
| Historical | 0.00476 | 0.01102 | 0.2172 | 0.4245 | 2.19% | 2.60% | 2.22 / 4.39 |
| Recent | 0.00738 | 0.01323 | 0.2172 | 0.4245 | 3.40% | 3.12% | 2.22 / 4.39 |

Cold users show higher raw scores because their targets per user are ~2× higher (and the oracle bound is ~2× higher); relative to the oracle the two groups are similar. Raw warm-vs-cold differences should not be read as "popularity works better for cold users". Cold-user Historical Popularity numbers are exactly the M1.1b missing-factor fallback reference for these users.

---

## 8. Selected reference baseline and frozen bias configuration

(From the summary run, Validation only; `selection` in `baseline_benchmark/20261203T222723Z_60db58f1/extra.json`.)

* **Ranking reference baseline for M2 lift reporting: `recent_popularity`** (macro NDCG@10 on Validation Rule B: 0.02381 vs Historical 0.01468, Random 0.00008). Tie rule (never needed): Historical → Recent → Random in declared order with strict improvement to displace.
* **Missing-factor fallback: `historical_popularity`**, fixed by the protocol irrespective of the reference baseline.
* **Frozen User+Item Bias configuration for final evaluation: λ = 5.0**, μ = mean of all (Train+Validation at final time) historical ratings per protocol, zero init, tol 1e-6, cap 500. (At Final the same *procedure* is re-fit on the Final history; only λ is carried over.)
* All baselines are reported above; none are removed.

---

## 9. Reproducibility and test results

* New tests (20): Random reproducibility, order/cohort independence, validity under `evaluate_ranking`, uniformity (chi-square, 4000 seeds) and inclusion probability (6000 seeds), hit-sanity moments; popularity with custom histories; Global Mean from history only; bias hand-checked sweep (one sweep gives b_i = [1/3, −1/2], J = 7/6); convergence to the exact ridge solution (λ = 1, 5, 50); regularization shrinkage; independence of the fit from evaluation data; exact rating alignment; reporting/provenance, non-overwrite, MLflow content, Dev-only/benchmark guards, smoke-vs-benchmark separation.
* Full regression: Docker 106 passed; host 90 passed, 16 skipped (Spark/real-data markers; run in Docker).
* **Run-to-run reproducibility:** two complete executions (`20261203T222559Z_5ba9f2b9` and canonical `20261203T222701Z_42e47b17`) → max absolute metric difference 0.0 across 14 compared blocks.
* The first execution (`20261203T222559Z_5ba9f2b9`) is superseded and kept un-modified: it ran before I added fit-time FP-warning recording to the bias runs (its manifests show `fp_warnings_observed: 0` for bias runs, which was incomplete). All consolidated tables use the canonical id; the analysis script filters on it (`--benchmark-id`).

---

## 10. Actual computational requirements

| Item | Value |
|---|---|
| Whole benchmark (CLI, host, MLflow on) | ≈ 22 s wall (21 s user) |
| Peak RSS (in-process harness, MLflow off, includes loading) | ≈ 530 MB |
| Random (3 cohorts + 20-seed diagnostic) | recommend 0.97 s, evaluate 0.34 s (diagnostic dominates total) |
| Historical / Recent Popularity | 0.25 s recommend, 0.32 s evaluate each |
| Global Mean | 0.02 s |
| User+Item Bias fit+eval | 0.49 / 0.20 / 0.11 / 0.09 s for λ = 1 / 5 / 20 / 50 |
| Artifacts | ≈ 368 KB JSON for both executions |

No score matrices are built for Random; popularity and bias use only vectorized NumPy. The existing scoring engine was not modified or optimized.

---

## 11. Remaining limitations

1. One temporal Validation window; Recent-vs-Historical ordering may depend on the adjacency of the 90-day window to Validation.
2. Random hit counts are tiny (≈ 18 expected at @10), so seed-42 sanity is low-power; the 20-seed diagnostic mitigates this.
3. Spurious Accelerate BLAS warnings occur in the bias objective (documented, verified harmless); the objective could use `np.sum` to avoid them but was left unchanged to keep the benchmarked code identical to what was run.
4. Popularity baselines are essentially one global list; they provide a floor, not a personalization signal. Rating baselines cover only the common warm-pair population (not Rule B).
5. The reference lift for M2 uses Rule B NDCG@10; cold users are reported separately and are not part of the primary reference.
6. Run manifests record `git_dirty: true` because the M1.1c/M1.2 code is uncommitted; commit before the Final snapshot runs so provenance records a clean revision.
7. `mlruns/` is a local file store (gitignored); MLflow runs were logged to experiment `protocol_v1_benchmark` (18 runs = two executions × 9).

---

## 12. Readiness for M2

Ready. The evaluation engine, provenance/reporting layer, populations, baselines and selection discipline are in place and verified on Validation:

* M2 (ALS) can reuse `recommend_static_cohort`/`evaluate_ranking_cohorts` and `evaluate_rating_boundary` with explicit pair indices, write runs with `write_run`, and report lift vs **Recent Popularity** (NDCG@10, Rule B) and vs Global Mean / User+Item Bias λ = 5 for rating.
* Missing-factor fallback stays Historical Popularity; model slots vs fallback slots are separately tracked by the existing `sources` contract.
* Before M2, recommended housekeeping: commit the M1.1c/M1.2 work so subsequent runs carry a clean git revision.
* Not done by design: Final/Test data, ALS (explicit or implicit), Item-KNN/neural/content/hybrid baselines.

---

## Artifact locations and exact commands

**Machine-readable results** (non-overwriting; gitignored):
`artifacts/protocol_v1/runs/dev_train_to_val/<model_family>/<run_id>/{run_manifest.json, ranking_metrics.json | rating_metrics.json, extra.json}`
Canonical runs: `random/20261203T222719Z_ff4c5348`, `historical_popularity/20261203T222720Z_8e2d5682`, `recent_popularity/20261203T222721Z_9a6a3f32`, `global_mean/20261203T222721Z_3819c8a9`, `user_item_bias/20261203T222722Z_{5e6dc18b(λ1), e39efbe3(λ5), 5b4740aa(λ20), 5cbfa776(λ50)}`, summary `baseline_benchmark/20261203T222723Z_60db58f1`.
**MLflow:** `./mlruns`, experiment `protocol_v1_benchmark` (id 584140035455963082).
**Local analysis (gitignored):** `experiments/electronics/m1_2/{tables.md, summary.json, bias_numerics_check.json, analyze_baselines.py, verify_bias_numerics.py, plots/{ranking_rule_b,tiers_and_segments,rating_rmse_vs_lambda}.png}`.

```bash
# regression (host) and Docker (full suite)
uv run pytest -q
docker run --rm -v "$PWD":/app -w /app -e PYTHONDONTWRITEBYTECODE=1 \
  -e JAVA_HOME=/usr/lib/jvm/java-21-openjdk \
  -e PATH=/opt/venv/bin:/usr/lib/jvm/java-21-openjdk/bin:/usr/local/bin:/usr/bin:/bin \
  amazon-recommender:dev python -m pytest -q -p no:cacheprovider

# benchmark (Dev snapshot only; add --no-mlflow for JSON only)
uv run python -m src.pipeline benchmark-baselines

# consolidated analysis and numerics check
PYTHONPATH=. uv run python experiments/electronics/m1_2/analyze_baselines.py --benchmark-id 20261203T222701Z_42e47b17
PYTHONPATH=. uv run python experiments/electronics/m1_2/verify_bias_numerics.py
```
