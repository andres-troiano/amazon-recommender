# M5.0 + M5.1 — MovieLens 1M Integration and Collaborative Filtering Pilot Report

> **Historical report.** Milestone scientific report from the experimental sequence. This document preserves the scientific record of a completed milestone. Some model selections or protocol interpretations were later superseded; see the Electronics and MovieLens final closures for the current consolidated conclusions.


**Pilot ID:** `ML1M_20261204T210717Z_a6c8e73e`  
**Declaration SHA-256:** `a6c8e73e8e37934f92cd421bf726cb995824f87ac7fa1079df93aac206ca2fcd`  
**Snapshot Evaluated:** `ml1m_dev_train_to_val` (Validation only; `ml1m_final_trainval_to_test` strictly locked out)  
**Git Checkpoint:** `9013e7d3b032801ca929dfa77736f3bf024b8259` (dirty working tree; no commits created)  
**Date:** 2026-12-04  

---

## 1. Executive Summary

- **Amazon Electronics closure preserved:** All **406** canonical Electronics artifacts under `data/processed/protocol_v1/`, `artifacts/protocol_v1/`, and `experiments/electronics/m2b/results/` remain bit-for-bit unchanged (size and SHA-256 verified against `experiments/movielens/m5_1/electronics_preservation_baseline.json`). The three requested documentation clarifications (M1.2 cold-user baseline coverage, head-concentration phrasing for observed recommendation/hit distributions rather than NDCG intrinsically, and qualifying hybrid comparisons specifically to the primary NDCG@10 metric while noting Test Rule B NDCG@20) were applied to `experiments/electronics/m2b/report_template.md`, regenerated `docs/research/electronics/m2b_completion_report.md`, `docs/research/electronics/amazon_electronics_experimental_closure.md`, and `docs/research/electronics/m2a_4_completion_report.md` with no Electronics retraining or Test rescoring.
- **Stage A (M5.0) integration and gate passed:** The official GroupLens MovieLens 1M archive (`ml-1m.zip`, MD5 `c4d9eecfca2ab87c1945afe126590906` verified) was parsed directly into the canonical schema (`1,000,209` ratings, `6,040` users, `3,706` rated items, `0` malformed rows, `0` duplicates) and frozen under split `ml1m_g1` (`T1 = 975715200` / `2000-12-02T00:00:00Z`, `T2 = 978134400` / `2000-12-30T00:00:00Z`, `0` boundary ties) yielding `797,116` Train (`79.69%`), `103,106` Validation (`10.31%`), and `99,987` Test (`10.00%`) interactions. Stage A passed all 6 gate checks (`experiments/movielens/m5_1/stage_a_gate.json`), and `experiments/movielens/m5_1/pilot_declaration.json` was hashed before any model execution.
- **Stage B (M5.1) Validation ranking outcomes (`ml1m_dev_train_to_val`, Rule B `n = 509` users):**
  - **Strongest baseline:** `recent_popularity` (`90d` window) reached `NDCG@10 = 0.134063`, virtually tied with `historical_popularity` (`0.133384`, `+0.51%` difference, paired bootstrap 95% CI `[-0.002893, +0.004613]`) and `15.26×` above `random` (`0.008788`).
  - **Best declared ALS configuration:** `als_implicit_r32_reg0.05_a10` achieved `NDCG@10 = 0.124981` (`-0.009082` / `-6.77%` vs `recent_popularity`, exploratory paired 95% bootstrap CI `[-0.026135, +0.007500]`, straddling zero), ahead of `als_implicit_r64_reg1_a40` (`0.121465`, `-9.40%`) and `als_implicit_r64_reg0.05_a40` (`0.091273`, `-31.92%`, clear overfitting at low regularization on denser data).
  - **Beyond NDCG@10:** Both `als_implicit_r32_reg0.05_a10` and `als_implicit_r64_reg1_a40` exceed `recent_popularity` on **Recall@5** (`0.04602` / `0.03604` vs `0.02813`), **Recall@10** (`0.06623` / `0.07129` vs `0.05501`, `+20.4%` to `+29.6%`), **Recall@20** (`0.11072` / `0.11586` vs `0.10216`), and **Catalog Coverage@10** (`22.91%` / `30.42%` vs `3.17%`, `7.2×–9.6×` broader).
- **Personalization signal confirmed:** Within-activity-bin user-factor derangement (`seed=42`) on `als_implicit_r32_reg0.05_a10` drops Rule B `NDCG@10` from `0.124981` to `0.071472` (`-42.81%`, exploratory paired difference `+0.053509`, 95% CI `[+0.035959, +0.071759]`), reduces Top-10 list overlap to `0.711 / 10` items (Jaccard `0.0413`), and leaves `50.13%` user×item interaction variance alongside `35.12%` item-centrality main variance in a balanced `509 × 2,000` score ANOVA.
- **Cross-dataset takeaway:** Moving from Amazon Electronics to MovieLens 1M narrowed Implicit ALS's relative deficit against the strongest popularity baseline on primary `NDCG@10` from **`-46.19%`** to **`-6.77%`** and flipped hyperparameter sensitivity (`r64_reg0.05_a40` went from Electronics' nominal best ALS to MovieLens' worst due to overfitting). This shift coincides with higher matrix density (`251×` higher) and longer user histories (`165.6` vs `8.8` interactions), as well as near-static item popularity, smaller catalog size (`3,662` vs `61,195`), higher target density (`0.796%` vs `0.0036%`), and MovieLens rating-burst collection dynamics; no single factor is isolated causally.

---

## 2. Dataset Provenance, Usage Conditions, and Electronics Closure

### 2.1 Electronics Closure Verification & Documentation Corrections

Before touching MovieLens, the M2b code and artifact checkpoint (`9013e7d3b032801ca929dfa77736f3bf024b8259`, canonical Electronics benchmark `M2B_20261204T061340Z_f00e2aba`) was hashed and verified:

- **Preservation baseline (`experiments/movielens/m5_1/electronics_preservation_baseline.json`):** `406 / 406` files across `data/processed/protocol_v1/`, `artifacts/protocol_v1/`, and `experiments/electronics/m2b/results/` match original byte sizes and SHA-256 checksums (`missing = 0`, `changed = 0`).
- **Documentation corrections applied (without modifying any numerical outputs or rerunning Electronics Test):**
  1. `experiments/electronics/m2b/report_template.md`, `docs/research/electronics/m2b_completion_report.md`, and `docs/research/electronics/m2a_4_completion_report.md`: Removed the misstatement that Validation did not evaluate cold users (M1.2 evaluated all three ranking baselines on the `5,261` Validation cold users).
  2. `docs/research/electronics/m2b_completion_report.md` and `docs/research/electronics/amazon_electronics_experimental_closure.md`: Replaced claims characterizing NDCG itself as head-dominated with accurate attribution to the observed head-concentrated recommendation and hit distributions (`Recent Popularity` and the frozen hybrid concentrate top-10 hits in head items).
  3. `experiments/electronics/m2b/report_template.md`, `docs/research/electronics/m2b_completion_report.md`, and `docs/research/electronics/amazon_electronics_experimental_closure.md`: Qualified claims that no hybrid outperformed Recent Popularity specifically to the primary Rule B **NDCG@10** metric, explicitly noting that Test Rule B **NDCG@20** is marginally higher for the frozen hybrid (`0.024296` vs `0.024231`, with higher `P@20` and `R@20`; Rule A Test `NDCG@20` is `0.024214` vs `0.024272`).

### 2.2 MovieLens 1M Provenance & License Terms

- **Dataset:** GroupLens MovieLens 1M (`ml-1m`, stable release).
- **Source URLs:** Landing page <https://grouplens.org/datasets/movielens/1m/>; archive <https://files.grouplens.org/datasets/movielens/ml-1m.zip>; MD5 <https://files.grouplens.org/datasets/movielens/ml-1m.zip.md5>; README <https://files.grouplens.org/datasets/movielens/ml-1m-README.txt>.
- **Archive verification:** `5,917,549` bytes; expected MD5 `c4d9eecfca2ab87c1945afe126590906` matches observed MD5 `c4d9eecfca2ab87c1945afe126590906` exactly; archive SHA-256 `a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20`.
- **Usage conditions & citation:** Permitted for research use only; may not be redistributed without separate GroupLens permission; no commercial or revenue-bearing use without permission; no stated or implied UMN/GroupLens endorsement. Required citation:
  > F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4, Article 19 (December 2015), 19 pages. `DOI:10.1145/2827872`.
- **Raw file inventory (`data/raw/movielens_1m/ml-1m/`, kept outside Git via `.gitignore`):**

| File | Lines | Size (bytes) | SHA-256 | Role in Pilot |
|---|---:|---:|---|---|
| `README` | 170 | 5,577 | `2d5ddce86ccbd247207456165827b4b9ddf27282bca93807d4c763e28414f133` | Provenance & expected counts |
| `ratings.dat` | 1,000,209 | 24,594,131 | `506d64ca44484487c11dc2d9a28de5c54948213e6b96285e298afe28d6ea4e0f` | Canonical interaction source |
| `movies.dat` | 3,883 | 171,308 | `0140fc2356357c1a851d0f52e893a1e4d3696df632c4141cea8d5bc3d621f0b9` | Audit count only (unmodeled) |
| `users.dat` | 6,040 | 134,368 | `1dc3a95300cb19f7c10e027daf29b8cdf1d908dab65b5edfb45950aa389a10a3` | Audit count only (unmodeled) |

- **Expected vs. observed counts:** GroupLens README specifies `1,000,209` ratings across `6,040` users and approximately `3,900` movies (`>= 20` ratings per user). Observed counts match exactly: `1,000,209` ratings, `6,040` users (`users.dat` matches `ratings.dat` 1:1), `3,883` catalog entries in `movies.dat`, and `3,706` distinct rated movies (`177` catalog movies received zero ratings; `0` rated IDs missing from `movies.dat`).

---

## 3. Repository Compatibility Findings and Minimal Implementation Changes

Auditing the existing codebase revealed seven Electronics-specific assumptions. Rather than building a multi-dataset abstraction, minimal dataset-aware parameters and namespace guards were added across **6** existing modules while preserving every Electronics default, command, snapshot ID, and artifact path unchanged:

| Area inspected | Electronics assumption found | Minimal change applied (Electronics defaults preserved) | Source |
|---|---|---|---|
| Raw parsing | `_read_raw_reviews` assumed JSON/JSON.GZ/CSV/TSV with `reviewerID`/`asin`/`overall`/`unixReviewTime` or canonical headers | Added `.dat` parsing (`sep="::"`) mapping headerless `UserID::MovieID::Rating::Timestamp` to canonical `user_id, item_id, rating, unix_timestamp` | `src/etl/protocol_data.py` |
| Fixed G1 dates & split ID | `prepare_protocol_data` hard-coded `split_id == "g1"`, `G1_T1_UNIX`, `G1_T2_UNIX`, and `amazon_electronics_5core` | Added `ml1m_g1` defaults (`975715200`, `978134400`), optional `--t1-unix`/`--t2-unix`, and `--dataset-id` | `src/etl/protocol_data.py`, `src/pipeline.py` |
| Snapshot definitions & isolation | `SNAPSHOT_SPECS` only defined `dev_train_to_val` and `final_trainval_to_test`; no cross-namespace write guard | Added `ml1m_dev_train_to_val` and `ml1m_final_trainval_to_test` plus `_assert_etl_namespace_isolated` and `_assert_snapshot_namespace_isolated` blocking cross-writes into `protocol_v1` | `src/evaluation/snapshots.py`, `src/etl/protocol_data.py` |
| Expected baseline counts | `population_check()` and `run_validation_baselines()` hard-coded Electronics Validation support (`51,086`, `49,584`, `5,261`, `139,795`, `61,195`) and `dev_train_to_val` | Added `run_ranking_baselines(..., expected_populations=...)` supporting MovieLens counts without touching `run_validation_baselines()` | `src/evaluation/baseline_benchmark.py` |
| ALS snapshot & namespace guard | `assert_training_snapshot` allowed only `dev_train_to_val` (and `final_trainval_to_test` only with `allow_final=True`); `run_training` defaulted to `DEFAULT_CONFIGS` | Added `ML1M_DEV_SNAPSHOT_ID` (`ml1m_dev_train_to_val`), `assert_als_namespace_isolated`, and optional `configs` / `allow_final` plumbing | `src/models/als_protocol.py` |
| ALS eval & MLflow namespaces | `als_benchmark.py` asserted `snapshot_id == "dev_train_to_val"`, read hardcoded `experiments/electronics/m2a/search_space_declaration.json`, and logged to Electronics MLflow experiment | Parameterized `experiment`, `runs_root`, `factors_root`, `declaration_path`, `configs` in `evaluate_benchmark` / `summarize_benchmark`, plus `assert_benchmark_namespace_isolated` | `src/evaluation/als_benchmark.py` |
| Canonical schema, mapping fingerprint, scoring, metrics | Already dataset-agnostic (`user_id/item_id/rating/unix_timestamp/timestamp_utc`, SHA-256 mapping fingerprint, top-K scoring, NDCG/P/R/Cov) | Reused untouched (`src/evaluation/scoring.py`, `src/evaluation/metrics.py`, `src/evaluation/baselines.py`) | Reused directly |

`docs/research/evaluation_protocol.md` was left completely unmodified; dataset-specific rules sit in the addendum `docs/research/movielens_1m_protocol_addendum.md`.

---

## 4. Descriptive Dataset Audit (`ratings.dat`)

All checks were run directly against `ratings.dat` (`experiments/movielens/m5_1/audit_movielens.py` -> `experiments/movielens/m5_1/data_audit.json`) and cross-verified against the Spark canonical Parquet table (`data/processed/movielens_1m/dataset_manifest.json`).

- **Schema & data contract:** `1,000,209` interactions, `0` invalid `user_id`/`item_id`/`rating`/`unix_timestamp` fields, `0` duplicate `(user_id, item_id)` pairs (`1,000,209` unique pairs), exact interaction conservation, whole-star ratings `{1, 2, 3, 4, 5}`, second-level Unix `time(2)` timestamps preserved (`99.9985%` non-midnight UTC rows; only `15` rows land exactly at `00:00:00 UTC`).
- **Rating distribution & positives:** Mean rating `3.5816` (`std = 1.1171`). Counts: rating `1` = `56,174` (`5.62%`), `2` = `107,557` (`10.75%`), `3` = `261,197` (`26.11%`), `4` = `348,971` (`34.89%`), `5` = `226,310` (`22.63%`). Total positives (`rating >= 4`) = `575,281` (**`57.52%`**).
- **Sparsity:** `95.5316%` sparse (`4.4684%` dense) over the `6,040 × 3,706` rated matrix (`95.7353%` sparse over `6,040 × 3,883` `movies.dat`).
- **Activity distributions & popularity concentration:**
  - **User activity (`6,040` users):** min `20`, p10 `27`, p25 `44`, median `96`, mean `165.60`, p75 `208`, p90 `400`, p95 `556`, p99 `906.7`, max `2,314`, Gini `0.5286`.
  - **Item activity (`3,706` rated items):** min `1`, p10 `7`, p25 `33`, median `123.5`, mean `269.89`, p75 `350`, p90 `729.5`, p95 `1,051.5`, p99 `1,784.9`, max `3,428` (*American Beauty*), Gini `0.6336`.
  - **Popularity concentration:** Top `1%` (`37` movies) account for `8.73%` of all ratings; Top `5%` (`185` movies) `28.28%`; Top `10%` (`370` movies) `44.38%`; Top `20%` (`741` movies) `65.16%`.
- **Temporal profile & rating-vs-watch distinction:**
  - **Range & resolution:** `2000-04-25T23:05:32Z` (`956703932`) through `2003-02-28T17:49:50Z` (`1046454590`), spanning `1,038.78` days with `458,455` distinct timestamps.
  - **Front-loaded 2000 onboarding wave:** `904,757` ratings (**`90.46%`**) occur in calendar year 2000 (`6,034 / 6,040` users joined in 2000), peaking in Nov 2000 (`290,793`) and Aug 2000 (`182,109`), followed by a thin multi-year tail (`2001`: `6.80%`, `2002`: `2.40%`, Jan–Feb `2003`: `0.33%`).
  - **Rating-submission timestamps ≠ movie-watch timestamps:** Timestamps record when users submitted star ratings in MovieLens' web UI, not when they viewed the films. User active spans are strongly burst-concentrated: `2,910 / 6,040` (**`48.18%`**) completed all their ratings within under `1` hour (`median active span = 0.0471` days = `67.8` min), and `3,801 / 6,040` (**`62.93%`**) finished within `< 1` day, whereas long-term returning users stretch up to `1,032.96` days (`p90 = 430.2` days).
- **Retrospective `>= 20` selection property:** GroupLens retained only users who reached `>= 20` total ratings across the full 2000–2003 horizon without imposing an extra k-core here. Consequently, `105` Train users who had `< 20` ratings before `T1` were guaranteed by retrospective dataset construction to return after `T1`. No demographics (`users.dat`) or movie titles/genres (`movies.dat`) were used anywhere in preprocessing or modeling.

![MovieLens 1M Data Audit and Frozen Split](../../../experiments/movielens/m5_1/plots/fig1_movielens_temporal_audit.png)

---

## 5. Frozen Temporal Split (`ml1m_g1`) and Protocol Addendum

Cutoffs were chosen at UTC midnight boundaries solely from descriptive monthly/daily interaction density before any model runs and frozen in `docs/research/movielens_1m_protocol_addendum.md`:

- **`T1 = 975715200`** (`2000-12-02T00:00:00Z`) — Train (`t < T1`): **`797,116`** rows (`79.69%`), `220.04` days (`2000-04-25T23:05:32Z` to `2000-12-01T23:59:57Z`), `57.84%` positive, mean rating `3.5902`.
- **`T2 = 978134400`** (`2000-12-30T00:00:00Z`) — Validation (`T1 <= t < T2`): **`103,106`** rows (`10.31%`), `28.00` days (`2000-12-02T00:00:24Z` to `2000-12-29T23:59:35Z`), `57.96%` positive, mean rating `3.5936`.
- **Test (`t >= T2`):** **`99,987`** rows (`10.00%`), `790.74` days (`2000-12-30T00:00:41Z` to `2003-02-28T17:49:50Z`), `54.45%` positive, mean rating `3.5003`.
- **Boundary tie check:** `0` interactions at `t == T1` and `0` at `t == T2`; `0` seen-item overlaps between any snapshot history and evaluation window (`seen_overlap_all_ratings = 0`).

### 5.1 Snapshot Feasibility Summary (`ml1m_dev_train_to_val` & Descriptive-Only `ml1m_final_trainval_to_test`)

| Property | Validation (`ml1m_dev_train_to_val`) | Test (`ml1m_final_trainval_to_test`, descriptive only) |
|---|---:|---:|
| History cutoff (UTC) | `975715200` (`2000-12-02T00:00:00Z`) | `978134400` (`2000-12-30T00:00:00Z`) |
| Mapping version SHA-256 prefix | `29ba19b81fedab0b...` | `e3eda88e91db63dc...` |
| Historical interactions (`|H|` / `|H^+|`) | `797,116` / `461,081` (`57.84%`) | `900,222` / `520,843` (`57.86%`) |
| Historical users (`|U_H|`) / positive users | `5,390` / `5,386` | `6,013` / `6,009` |
| Historical catalog (`|I_H|`) / positive items | `3,662` / `3,468` | `3,678` / `3,491` |
| Recent-90d positives / active item share | `223,202` / `91.32%` (`3,344 / 3,662`) | `254,374` / `91.54%` (`3,367 / 3,678`) |
| Eval quadrant: `warm_user__warm_item` (all / pos) | `25,718` / `13,792` | `96,290` / `52,297` |
| Eval quadrant: `cold_user__warm_item` (all / pos) | `77,371` / `45,965` | `3,607` / `2,096` |
| Eval quadrant: `warm_user__cold_item` (all / pos) | `4` / `1` | `89` / `44` |
| Eval quadrant: `cold_user__cold_item` (all / pos) | `13` / `4` | `1` / `1` |
| **Rule A** users / eligible targets | `509` / `13,792` (`mean 27.10`, `median 7`) | `1,160` / `52,297` (`mean 45.08`, `median 23`) |
| **Rule B** users / eligible targets | `509` / `13,792` (`0` zero-pos users) | `1,158` / `52,182` (`2` zero-pos users) |
| **Cold users** / eligible targets | `623` / `45,965` (`mean 73.78`, `median 46`) | `27` / `2,096` (`mean 77.63`, `median 69`) |
| Rule B candidate count (mean / median / min–max) | `3,420.5` / `3,495` / `2,222–3,658` | `3,452.7` / `3,528` / `1,649–3,676` |
| Rule B target density (mean / median / agg) | `0.796%` / `0.218%` / `0.792%` | `1.314%` / `0.681%` / `1.305%` |
| Rule B hist positive count (mean / median / min–max) | `139.5` / `101` / `1–1,177` | `130.4` / `95` / `1–1,233` |
| Rule B activity bins (`1-2 / 3-4 / 5-9 / 10-19 / 20+`) | `0 / 2 / 14 / 18 / 475` | `2 / 3 / 55 / 39 / 1,059` |
| Rule B Oracle `P@5 / P@10 / P@20` | `0.75599 / 0.62908 / 0.49872` | `0.91658 / 0.83316 / 0.71813` |
| Rule B Analytical Random `P@10 / R@10 / NDCG@10` | `0.00796 / 0.00294 / 0.00846` | `0.01314 / 0.00291 / 0.01337` |
| Warm rating pairs (`warm_user__warm_item`) | `25,718` | `96,290` |

**Stage A Acceptance Gate (`experiments/movielens/m5_1/stage_a_gate.json`):** `gate_passed: true` (`2026-12-04T21:07:17Z`). All 6 criteria passed: canonical contract satisfied, valid non-overlapping splits, sufficient warm & cold cohorts, isolated MovieLens namespaces, exact Spark ETL vs audit agreement, and verified `406/406` Electronics preservation.

---

## 6. Stage B Validation Results: Baselines and Three Implicit ALS Configurations

Before any model run, `experiments/movielens/m5_1/pilot_declaration.json` was frozen (`pilot_id = ML1M_20261204T210717Z_a6c8e73e`, `declaration_sha256 = a6c8e73e8e37934f92cd421bf726cb995824f87ac7fa1079df93aac206ca2fcd`, MLflow experiment `movielens_1m_pilot`). All runs evaluated strictly on `ml1m_dev_train_to_val` (with Python `sys.addaudithook` confirming `0` accesses to `ml1m_final_trainval_to_test` or `protocol_v1`).

### 6.1 Overall Rule B (Primary) and Rule A / Cold-User Results

Because `0` MovieLens Dev Rule A users have zero historical positive ratings, **Rule A and Rule B are identical (`max |Rule A − Rule B| = 0.0`)** across all six models (`509` users, `13,792` targets).

| Model (`ml1m_dev_train_to_val`, Rule B `n=509`) | P@5 | R@5 | NDCG@5 | P@10 | R@10 | **NDCG@10** | P@20 | R@20 | NDCG@20 | Cov@10 | Δ vs RP (NDCG@10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Analytical Random Reference | — | — | — | `0.00796` | `0.00294` | `0.00846` | — | — | — | — | — |
| Oracle Reference | `0.75599` | — | — | `0.62908` | — | — | `0.49872` | — | — | — | — |
| `random` (seed 42) | `0.00904` | `0.00119` | `0.00921` | `0.00825` | `0.00194` | `0.00879` | `0.00923` | `0.00720` | `0.01041` | `0.75041` | `-0.12528` (`-93.45%`) |
| `historical_popularity` | **`0.12849`** | `0.02983` | **`0.13770`** | **`0.11945`** | `0.04932` | `0.13338` | `0.10403` | `0.08637` | `0.13145` | `0.03277` | `-0.00068` (`-0.51%`) |
| **`recent_popularity` (90d, ref)** | `0.12731` | `0.02813` | `0.13578` | `0.11886` | `0.05501` | **`0.13406`** | **`0.10422`** | `0.10216` | **`0.13570`** | `0.03168` | `0` (`0%`) |
| **`als_implicit_r32_reg0.05_a10` ★** | `0.11513` | **`0.04602`** | `0.12883` | `0.10255` | `0.06623` | **`0.12498`** | `0.09136` | `0.11072` | `0.12915` | `0.22911` | **`-0.00908` (`-6.77%`)** |
| `als_implicit_r64_reg1_a40` | `0.11002` | `0.03604` | `0.11613` | `0.10452` | **`0.07129`** | `0.12147` | `0.09430` | **`0.11586`** | `0.12825` | `0.30421` | `-0.01260` (`-9.40%`) |
| `als_implicit_r64_reg0.05_a40` | `0.08487` | `0.02545` | `0.08723` | `0.08212` | `0.04699` | `0.09127` | `0.07878` | `0.08338` | `0.09962` | **`0.31267`** | `-0.04279` (`-31.92%`) |
| *Shuffled ALS `r32_reg0.05_a10` (seed 42)* | `0.06365` | `0.01320` | `0.06678` | `0.06208` | `0.03619` | `0.07147` | `0.05531` | `0.06164` | `0.07402` | `0.19661` | `-0.06259` (`-46.69%`) |

- **Best ALS vs. popularity baselines:** `als_implicit_r32_reg0.05_a10` leads the 3 ALS configurations (`0.124981`), trailing `recent_popularity` by **`-0.009082`** (`-6.77%`) and `historical_popularity` by `-0.008403` (`-6.30%`) on `NDCG@10`. On **Recall**, however, `als_implicit_r32_reg0.05_a10` beats `recent_popularity` by `+63.6%` at `R@5` and `+20.4%` at `R@10`, while `als_implicit_r64_reg1_a40` reaches `R@10 = 0.07129` (`+29.6%`) and `R@20 = 0.11586` (`+13.4%`), with `7.2×–9.6×` higher `Catalog Coverage@10`.
- **Cold-user cohort (`n = 623` users, `45,965` targets, `0` history ratings):**
  - `random` (seed 42): `P@10 = 0.02023`, `R@10 = 0.00293`, `NDCG@10 = 0.02130`, `Cov@10 = 0.82277`.
  - `historical_popularity`: `P@5 = 0.37978`, `P@10 = 0.34286`, `R@10 = 0.07229`, `NDCG@5/10/20 = 0.39715 / 0.36763 / 0.34309`, `Cov@10 = 0.00273`.
  - `recent_popularity`: `P@5 = 0.37143`, `P@10 = 0.34045`, `R@10 = 0.07137`, `NDCG@5/10/20 = 0.39080 / 0.36434 / 0.34408`, `Cov@10 = 0.00273`.
  - **ALS fallback equivalence verified:** All `623` cold users have `users_without_factor = 623` (`100%` user fallback slots); `als_implicit` matches stored `historical_popularity` cold-user metrics with `max_abs_metric_difference = 0.0`.
- **Factor coverage & fallback on Rule B (`509` users, `3,662` catalog items):** Across all 3 ALS configs, Rule B user factor coverage is **`509 / 509 (100.0%)`** (`0` fallback slots out of `10,180` top-20 slots), global `|U_H|` coverage is `5,386 / 5,390` (`99.93%`), global `|I_H|` coverage is `3,468 / 3,662` (`94.70%`), and relevant-target coverage is **`13,782 / 13,792 (99.93%)`**.

![MovieLens 1M Validation Ranking Results](../../../experiments/movielens/m5_1/plots/fig2_movielens_val_ranking.png)

### 6.2 User-Activity Segments and Item-Popularity-Tier Diagnostics

| Segment (`user_hist_total`) | Users | Targets | Recent Pop NDCG@10 | Hist Pop NDCG@10 | ALS `r32 a10 reg0.05` | ALS `r64 a40 reg0.05` | ALS `r64 a40 reg1.00` | Shuffled Best ALS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1-2` *(protocol bin)* | 0 | 0 | — | — | — | — | — | — |
| `3-4` *(protocol bin)* | 2 | 122 | `0.49005` | `0.56747` | **`0.59175`** | `0.28652` | `0.39099` | `0.36115` |
| `5-9` *(protocol bin)* | 14 | 648 | **`0.27555`** | `0.27464` | `0.19245` | `0.17591` | `0.14936` | `0.19811` |
| `10-19` *(protocol bin)* | 18 | 1,471 | `0.29459` | **`0.30553`** | `0.26683` | `0.26493` | `0.23580` | `0.15770` |
| `20+` *(protocol bin)* | 475 | 11,551 | **`0.12231`** | `0.12087` | `0.11565` | `0.08138` | `0.11518` | `0.06325` |
| *Sub-bin `<20` (combined)* | *34* | *2,241* | `0.29825` | *`0.30822`* | `0.25532` | `0.22955` | `0.20934` | `0.18630` |
| *Sub-bin `20–49`* | *47* | *—* | `0.17075` | `0.17398` | **`0.17653`** | `0.13844` | `0.16501` | `0.05851` |
| *Sub-bin `50–99`* | *85* | *—* | `0.12606` | `0.12934` | `0.12590` | `0.10349` | **`0.13137`** | `0.08006` |
| *Sub-bin `100–199`* | *116* | *—* | `0.11339` | `0.11223` | **`0.12476`** | `0.09027` | **`0.12744`** | `0.05296` |
| *Sub-bin `200+`* | *227* | *—* | **`0.11544`** | `0.11111` | `0.09455` | `0.05673` | `0.09253` | `0.06320` |

Because `93.3%` (`475 / 509`) of Rule B users sit in the protocol `20+` bin, sub-binning `20+` exposes a clean structural pattern: **`als_implicit_r32_reg0.05_a10` and/or `als_implicit_r64_reg1_a40` outperform Recent Popularity in `20–49` (`0.1765` vs `0.1708`), `50–99` (`0.1314` for `r64_reg1_a40` vs `0.1261`), and `100–199` (`0.1248–0.1274` vs `0.1134`)**, whereas Popularity keeps its overall lead primarily on the `200+` super-heavy users (`0.1154` vs `0.0946`, `n = 227`, where top blockbusters have already been heavily masked out for ALS or hit diminishing incremental rank margins) and the small `< 20` cohort (`0.2983` vs `0.2553`, `n = 34`, users with sparse Train profiles prior to post-cutoff bursts).

| Item Popularity Tier (Top-10, Rule B) | Relevant Targets | Recent Pop Recall (Slot Share) | Hist Pop Recall (Slot Share) | ALS `r32 a10 reg0.05` Recall (Slot Share) | ALS `r64 a40 reg0.05` Recall (Slot Share) | ALS `r64 a40 reg1.00` Recall (Slot Share) | Shuffled Best ALS Recall (Slot Share) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Head** (top 1% items) | `1,024` | `0.5371` (`87.2%`) | **`0.5430`** (`87.2%`) | `0.1914` (`23.0%`) | `0.1650` (`16.3%`) | `0.1816` (`21.3%`) | `0.1543` (`22.6%`) |
| **Mid-tail** (next 19%) | `8,361` | `0.0066` (`12.8%`) | `0.0062` (`12.8%`) | **`0.0376`** (`72.0%`) | `0.0257` (`67.1%`) | `0.0373` (`65.7%`) | `0.0187` (`74.9%`) |
| **Tail** (bottom 80%) | `4,407` | `0.0000` (`0.0%`) | `0.0000` (`0.0%`) | `0.0027` (`5.0%`) | **`0.0077`** (`16.6%`) | **`0.0077`** (`13.0%`) | `0.0005` (`2.5%`) |

Popularity baselines dedicate `87.2%` of top-10 slots to the top 1% Head movies (`550–556` of `605–608` total hits) and retrieve `0` tail targets. Best ALS flips slot allocation to `72.0%` mid-tail and `5.0%` tail, producing `314` mid-tail hits (`5.7×` Recent Popularity's mid-tail recall) plus `12` tail hits, while losing `354` head hits (`196` vs `550`).

![MovieLens Activity Segments and Item Tiers](../../../experiments/movielens/m5_1/plots/fig3_personalization_segments_tiers.png)

---

## 7. Personalization Diagnostic (Within-Activity-Bin Shuffled Control & Exploratory Intervals)

Following the Electronics diagnostic protocol (`experiments/electronics/m2a_1/`), a single within-activity-bin user-factor derangement (`seed=42`) was applied to `als_implicit_r32_reg0.05_a10` while keeping each recipient user's true seen-item mask `S_u`, candidate universe, and ground-truth relevance set intact. Valid derangements (`idx[i] != i` in every bin) were verified across all four non-empty bins (`3-4`: `2`, `5-9`: `14`, `10-19`: `18`, `20+`: `475`; bin `1-2` empty).

- **Personalization drop:** Shuffling user factors reduces Rule B `NDCG@10` from **`0.124981`** to **`0.071472`** — an absolute loss of **`-0.053509`** (**`-42.81%`**), retaining `57.19%` of total `NDCG@10` (`53.95%` of excess over Random).
- **Tier & list-overlap collapse:** Shuffling leaves head recall largely intact (`0.1914 -> 0.1543`, `-19.4%`), but halves mid-tail recall (`0.0376 -> 0.0187`, `-50.3%`) and collapses tail recall (`0.0027 -> 0.0005`, `-83.3%`). Top-1 exact match between original and shuffled lists is `1.38%`, mean shared items in Top-10 is **`0.711 / 10`** (median `0`, mean Jaccard `0.0413`).
- **Score structure (2-way ANOVA on `509 × 2,000` grid, seed 42):** `50.13%` of ALS score variance is user×item interaction, **`35.12%` is item main effect** (vs `2.70%` on Electronics), and `14.75%` is user main effect. Item mean scores correlate strongly with historical positive counts (`Pearson r = 0.9208`, `Spearman rho = 0.9833`) and item norms (`Spearman rho = 0.9615`). Thus, ALS's non-personalized item-popularity axis explains the `0.07147` shuffled baseline (`8.1×` Random), while personalized user-item matching adds `+0.05351` `NDCG@10` on top.
- **Objective balance explains the hyperparameter flip:** Fitting Spark ALS weighted losses over all `5,386 × 3,468 = 18.68M` pairs (`density = 2.47%`):
  - `r32_reg0.05_a10`: `frac_positive = 46.44%`, `frac_unknown = 46.02%`, `frac_reg = 7.55%`, `mean positive score = 0.7317`.
  - `r64_reg0.05_a40`: `frac_positive = 26.45%`, `frac_unknown = 66.70%`, `frac_reg = 6.85%`, `mean positive score = 0.9073` (overfits dense histories under weak regularization).
  - `r64_reg1_a40`: `frac_positive = 21.00%`, `frac_unknown = 36.13%`, `frac_reg = 42.88%`, `mean positive score = 0.8433` (strong regularization prevents overfitting and recovers both NDCG@10 and Recall@10).

### 7.1 Exploratory Paired-User Bootstrap Intervals (`n = 509`, `2,000` resamples, seed `42`)

*Caution: These intervals are post-selection Validation diagnostics on `ml1m_dev_train_to_val`, not confirmatory Test significance.*

| Paired Rule B Comparison (A vs B) | Metric | Mean Diff (A − B) | 95% Bootstrap CI | Discordant Users (`n_disc`) | Frac `A > B` / `B > A` |
|---|---|---:|---:|---:|---:|
| `als_r32_a10_reg0.05` vs `recent_popularity` | `NDCG@10` | `-0.009082` | `[-0.026135, +0.007500]` | `273` | `26.5% / 27.1%` |
| `als_r32_a10_reg0.05` vs `historical_popularity` | `NDCG@10` | `-0.008403` | `[-0.025067, +0.008011]` | `274` | `26.5% / 27.3%` |
| `als_r32_a10_reg0.05` vs `shuffled_control` | `NDCG@10` | **`+0.053509`** | **`[+0.035959, +0.071759]`** | `253` | `33.8% / 15.9%` |
| `shuffled_control` vs `recent_popularity` | `NDCG@10` | `-0.062592` | `[-0.079253, -0.046244]` | `248` | `14.5% / 34.2%` |
| `recent_popularity` vs `historical_popularity` | `NDCG@10` | `+0.000680` | `[-0.002893, +0.004613]` | `165` | `14.1% / 18.3%` |
| `als_r32_a10_reg0.05` vs `recent_popularity` | `Recall@10` | `+0.011220` | `[-0.004863, +0.027381]` | `228` | `22.6% / 22.2%` |

With `n = 509` Validation Rule B users, neither `als_r32_a10_reg0.05`'s `-0.0091` `NDCG@10` deficit nor its `+0.0112` `Recall@10` advantage vs. `recent_popularity` excludes zero (`95%` CIs straddle zero), whereas the personalization signal vs. the shuffled control (`+0.0535`) decisively excludes zero.

---

## 8. Cross-Dataset Comparison: Amazon Electronics vs. MovieLens 1M (Validation)

Because catalog size (`3,662` vs `61,195`), candidate pool size, target density (`221×` higher on MovieLens), and baseline scales differ by orders of magnitude, **raw metric values cannot be compared across datasets as measures of algorithm quality**. Within-dataset relative lift against the strongest popularity baseline is therefore the principal comparative statistic.

| Dimension (Validation `dev_train_to_val` / `ml1m_dev_train_to_val`) | Amazon Electronics | MovieLens 1M |
|---|---:|---:|
| **Full dataset interactions / users / items** | `1,689,188` / `192,403` / `63,001` | `1,000,209` / `6,040` / `3,706` |
| **Positive rating share (`>= 4`) & rating mean** | `80.28%` / `4.223` | `57.52%` / `3.582` |
| **Train positive matrix density** | `0.00983%` (`1.08M / 10.96B`) | **`2.469%`** (`461k / 18.68M`, **`251×` denser**) |
| **History length (`H` mean/median total per Rule B user)** | `7.89` / `5.0` (hist pos mean `6.46`, med `4`) | `241.5` / `167.0` (hist pos mean `139.5`, med `101`) |
| **Item activity (full dataset mean/median interactions)** | `26.8` / `10.0` | `269.9` / `123.5` |
| **Rule B users / targets / mean target density** | `49,584` / `109,884` / `0.00362%` | `509` / `13,792` / `0.7961%` (`220×`) |
| **Temporal dynamics (`Recent Pop` vs `Hist Pop` NDCG@10)** | `+62.20%` (`0.02381` vs `0.01468`) | `+0.51%` (`0.13406` vs `0.13338`) |
| **Baseline strength (`Recent Pop / Analytical Random`)** | `0.02381 / 0.00008` (`~298×` Random) | `0.13406 / 0.00846` (`~15.8×` Random) |
| **Shared ALS `r32_reg0.05_a10` rel. vs Recent Pop** | **`-46.46%`** (`0.01275`, Cov `0.97%`) | **`-6.77%`** (`0.12498`, Cov `22.91%`) |
| **Shared ALS `r64_reg0.05_a40` rel. vs Recent Pop** | **`-46.19%`** (`0.01281`, Cov `3.17%`) | **`-31.92%`** (`0.09127`, Cov `31.27%`) |
| **Shared ALS `r64_reg1_a40` rel. vs Recent Pop** | **`-46.46%`** (`0.01275`, Cov `3.48%`) | **`-9.40%`** (`0.12147`, Cov `30.42%`) |
| **Best ALS Recall@10 rel. vs Recent Pop** | `-44.93%` (`0.01899` vs `0.03448`) | **`+20.40%`** (`0.06623` vs `0.05501`; `+29.6%` at `r64 reg1`) |
| **Best ALS Cov@10 / Recent Pop Cov@10** | `3.17% / 0.026%` (`121×`) | `22.91% / 3.17%` (`7.2×`) |
| **Shuffle ablation NDCG@10 drop & retention ratio** | `-67.24%` (`32.76%` retained) | `-42.81%` (`57.19%` retained) |
| **ANOVA variance shares (User / Item / User×Item)** | `1.25% / 2.70% / 96.05%` | `14.75% / 35.12% / 50.13%` |
| **Spark train total time (best ALS, Docker)** | `26.37 s` (`22.38 s` fit; JVM RSS `1.62–2.47 GiB`) | `5.05 s` (`3.43 s` fit; JVM RSS `1.42 GiB`) |
| **Host Rule A scoring + eval time (best ALS)** | `22.30 s` (`51,086 × 61,195`) | `0.024 s` (`509 × 3,662`) |

### Structural Interpretation Without Single-Factor Attribution

1. **The relative deficit against popularity drops by 7× (`-46.2%` to `-6.8%`) and flips Recall@10 positive (`+20.4%`–`+29.6%`):** On MovieLens, collaborative filtering is immediately competitive with popularity on `NDCG@10` without any tuning and decisively wins on Recall@5/10/20 and mid-tail/tail coverage.
2. **Hyperparameter sensitivity reverses cleanly:** On ultra-sparse Electronics (`9.8e-5` density), `regParam=0.05` and `regParam=1.0` produced nearly identical scores (`0.01281` vs `0.01275`) because unweighted zeros kept norms small (`frac_reg ~ 1.3%`). On MovieLens (`2.47%` density), `r64_reg0.05_a40` overfit (`0.09127`), whereas raising regularization (`regParam=1.0`, `frac_reg = 42.9%`) or lowering rank/confidence (`r32_a10_reg0.05`) restored competitive ranking (`0.1215–0.1250`).
3. **Why no single cause explains the difference:** While higher density and longer histories plainly supply richer co-rating signal, **domain, catalog structure, temporal non-stationarity, target density, and data collection also differ fundamentally**:
   - *Temporal item churn:* Electronics exhibits extreme product turnover (`Recent Pop` beats `Historical Pop` by `+62.2%`), penalizing static ALS heavily, whereas MovieLens hit movies remain persistently popular (`+0.51%`).
   - *Consumption semantics:* Electronics reflects mostly single-purchase hardware reviews across heterogeneous categories (`61k` items); MovieLens reflects single-domain film taste across `3.7k` shared titles where users rate prior lifetime favorites in rapid onboarding bursts (`48.2%` `< 1` hour) under a retrospective `>= 20` filter.

![Cross-Dataset Comparison: Electronics vs MovieLens 1M](../../../experiments/movielens/m5_1/plots/fig4_cross_dataset_comparison.png)

---

## 9. Verification, Numerical Checks, Tests, and Resource Usage

### 9.1 Focused Tests & Regression Suite

Added `tests/test_movielens_pilot.py` covering MovieLens `.dat` parsing and malformed/duplicate rejection, canonical schema & no-demographics enforcement, configurable `ml1m_g1` / custom cutoffs, zero cross-namespace leakage into `protocol_v1`, history-only Spark ALS training isolation, mapping fingerprint compatibility, and `run_ranking_baselines` reused candidate/metric semantics:

- **Full Docker suite (`amazon-recommender:dev`, Spark + Java 21):** **`189 passed in 21.45s`** (`0` failures, `0` skipped; includes all 22 Spark ETL/ALS tests).
- **Host suite (`uv run pytest -q`, macOS arm64 without Java):** **`158 passed, 31 skipped in 5.40s`** (all Spark tests skip cleanly; 3 pre-existing Accelerate `RuntimeWarning`s in `tests/test_baselines.py:222`).

### 9.2 Spark Export & Numerical Cross-Checks (All 3 Configs)

- **Spark vs. exported factor prediction agreement (`5,000` sampled pairs per config):** `0` NaN Spark predictions; max abs diff `2.77e-7` (`r32_reg0.05_a10`), `3.16e-7` (`r64_reg0.05_a40`), `2.92e-7` (`r64_reg1_a40`), well below `1e-3` tolerance.
- **Weighted-λ normal-equation verification (`202` users per config):** Confirmed exact Spark weighted-λ regularization (`max relative residual = 3.95e-8`, `2.63e-8`, `4.00e-8`, vs unweighted-λ residuals up to `7.06e-2`).
- **Factor round-trip & `float32` vs. `float64` scoring verification:** Exact `.npz` SHA-256 round-trip across all 3 configs. Independent `float64` top-20 verification across `60` sampled Rule A users per config yielded **`0 / 60` user list mismatches, `0` set mismatches, `0` mismatched slots**, with `max_abs_score_error_f32_vs_f64 <= 1.84e-7` (`max_rel_error <= 1.45e-7`, 3 Apple Accelerate BLAS `RuntimeWarning`s observed per run and verified benign).
- **Non-interference checks:** `406/406` Electronics baseline files bit-for-bit unchanged; `0` files or runs created under `ml1m_final_trainval_to_test` for models, factors, recommendations, or metrics.

### 9.3 Measured Runtime & Peak Memory

| Stage / Operation | Environment | Runtime | Peak Memory |
|---|---|---:|---:|
| Raw data audit (`audit_movielens.py`) | Host Python 3.11 | — (`< 2s`) | Host RSS `< 0.3 GiB` |
| Spark ETL (`prepare-data`) & snapshots (`build-snapshots`) | Docker PySpark 4.0.1 (`local[8]`, 4g driver) | `11.54 s` + `0.36 s` | — |
| Ranking baselines (`random`, `historical_popularity`, `recent_popularity`) | Host Python 3.11 | `1.53 s` total (`~0.03s` each) | — |
| Spark Implicit ALS training (all 3 configs sequentially, shared JVM) | Docker PySpark 4.0.1 (`local[8]`, 4g driver) | `14.28 s` wall (`5.05s / 3.22s / 3.01s`) | JVM `1,458.3 MiB` / Python `383.5 MiB` |
| Host ALS eval (`benchmark-als`) + personalization diag + bootstraps + ANOVA | Host Python 3.11 | `~0.04s` / config + `0.90 s` diag | Host RSS `556.92 MiB` |
| Exported factor sizes (`factors.npz`) | Disk | — | `1.12 MiB` (`r32`) / `2.20 MiB` (`r64`) |

---

## 10. Exact Commands & Machine-Readable Run Artifacts

### 10.1 Commands Executed

```bash
# 1. Data audit (host)
uv run python experiments/movielens/m5_1/audit_movielens.py

# 2. Stage A ETL & isolated snapshot build (Docker Spark)
docker run --rm --cpus=4 -m 6g -v "$PWD":/workspace -w /workspace amazon-recommender:dev \
  python -m src.pipeline prepare-data \
    --input data/raw/movielens_1m/ml-1m/ratings.dat \
    --output-dir data/processed/movielens_1m \
    --split ml1m_g1 --dataset-id movielens_1m

docker run --rm --cpus=4 -m 6g -v "$PWD":/workspace -w /workspace amazon-recommender:dev \
  python -m src.pipeline build-snapshots \
    --protocol-dir data/processed/movielens_1m \
    --split ml1m_g1 \
    --snapshots ml1m_dev_train_to_val ml1m_final_trainval_to_test

# 3. Stage A acceptance gate & Stage B declaration freeze (host)
uv run python experiments/movielens/m5_1/prepare_gate_and_declaration.py

# 4. Stage B Ranking Baselines on ml1m_dev_train_to_val (host)
uv run python experiments/movielens/m5_1/run_stage_b_baselines.py

# 5. Stage B Implicit ALS training for 3 declared configs (Docker Spark)
docker run --rm --cpus=4 -m 6g -v "$PWD":/workspace -w /workspace amazon-recommender:dev \
  python experiments/movielens/m5_1/run_stage_b_als_train.py

# 6. Stage B ALS evaluation & summary + personalization diagnostic & bootstraps (host)
uv run python experiments/movielens/m5_1/run_stage_b_als_eval_and_diag.py

# 7. Aggregate figures & test suites
MPLCONFIGDIR=/tmp/mpl_cache uv run python experiments/movielens/m5_1/make_plots.py
uv run pytest -q
docker run --rm --cpus=4 -m 6g -v "$PWD":/workspace -w /workspace amazon-recommender:dev python -m pytest -q
```

### 10.2 Machine-Readable Artifacts

- **Protocol & Stage A / Declaration:**
  - `docs/research/movielens_1m_protocol_addendum.md`
  - `experiments/movielens/m5_1/electronics_preservation_baseline.json`
  - `experiments/movielens/m5_1/data_audit.json`
  - `experiments/movielens/m5_1/stage_a_gate.json`
  - `experiments/movielens/m5_1/pilot_declaration.json`
  - `data/processed/movielens_1m/dataset_manifest.json`
  - `data/processed/movielens_1m/splits/ml1m_g1/split_manifest.json`
  - `data/processed/movielens_1m/snapshots/ml1m_dev_train_to_val/snapshot_manifest.json`
- **Stage B Runs (`artifacts/movielens_1m/` & MLflow experiment `movielens_1m_pilot`, ID `766326005982180713`):**
  - Baseline summary: `20261204T210809Z_8436bd9b` (MLflow `0b2f0f7fb4044509b171d0f8610df9c7`):
    - `random`: `20261204T210807Z_f093c9dd` (MLflow `56584e32bcbb44958688afa64239bb46`)
    - `historical_popularity`: `20261204T210808Z_6154b760` (MLflow `2b20fd052a5a47faad8736b946a9af32`)
    - `recent_popularity`: `20261204T210808Z_891567f4` (MLflow `7f738ccf7bd8429aa21e8e5e1ba062c8`)
  - ALS summary: `20261204T210932Z_c42cdd2a` (MLflow `645886f99df64eaea4d2298a32086df6`):
    - `als_implicit_r32_reg0.05_a10`: `20261204T210931Z_2549a181` (MLflow `c4b4bd092f3c4739b6fb34ca7831f8c9`)
    - `als_implicit_r64_reg0.05_a40`: `20261204T210932Z_023d1779` (MLflow `0d2b5612ae1845ea83b6929a4503ca9d`)
    - `als_implicit_r64_reg1_a40`: `20261204T210932Z_f2e1dfe5` (MLflow `f4f9e6e7ab4242bfb94fa93574e1c19f`)
  - Consolidated Stage B JSON outputs: `experiments/movielens/m5_1/baseline_results.json`, `experiments/movielens/m5_1/als_train_summary.json`, `experiments/movielens/m5_1/als_eval_and_diag_results.json`.

---

## 11. Remaining Limitations and Bounded Next Milestone Recommendation

### Remaining Limitations

1. **Narrow Validation warm cohort (`n = 509`):** Because `90.46%` of MovieLens 1M interactions occurred in 2000 and December brought `623` new cold users, Validation Rule B contains `509` warm users—enough for clear diagnostics (`95% CI` width `±0.017` on NDCG@10 differences), though `ml1m_final_trainval_to_test` holds `1,158` Rule B users over a `790.74`-day Test horizon.
2. **Untuned 3-point grid:** Only three predeclared Implicit ALS points were evaluated. Lower rank (`r32, a10, reg0.05`) vs. higher regularization (`r64, a40, reg1.0`) showed a steep gradient, leaving intermediate regularization/confidence (`reg in [0.2, 2.0]`, `alpha in [2, 20]`, `maxIter = 20`) unexplored.
3. **Cold-start & onboarding burst mechanics:** Rating timestamps reflect UI submission bursts (`48.2%` `< 1h`), and retrospective `>= 20` selection guarantees post-`T1` activity for sparse `< 20` Train users. Also, `als_implicit` trains only on binary positive weights (`1.0`) without using graded ratings `{1..3}` vs `{4, 5}` except for seen-item masking.
4. **No item-KNN, BPR, or popularity+ALS fusion evaluated yet on MovieLens:** Because `r32_a10_reg0.05` already outperforms `recent_popularity` in `20–49`, `100–199`, mid-tail recall (`5.7×`), and overall `Recall@10` (`+20.4%`) while trailing on head-item `NDCG@10` (`-6.77%`), a small popularity-blended or properly regularized Implicit ALS configuration has clear room to improve on primary `NDCG@10`.

### Bounded Next Milestone Recommendation (`M5.2 — MovieLens Validation Hyperparameter + ItemKNN/Hybrid Gate`, before Test)

Authorize one tightly scoped **Validation-only** M5.2 pass on `ml1m_dev_train_to_val` (keeping `ml1m_final_trainval_to_test` locked until a final freeze declaration):
1. **Bounded Implicit ALS regularization/confidence check (4–6 configs):** Probe `rank in {32, 64}`, `alpha in {5, 10}`, `regParam in {0.5, 1.0, 2.0}`, `maxIter = 15–20` using the existing pipeline to verify whether properly damped Implicit ALS closes or reverses the `-6.77%` `NDCG@10` gap against `recent_popularity`.
2. **Reuse existing `ItemKNN` and rank-fusion hybrid implementations** from Electronics M2a.3/M2a.4 (unmodified model family logic, isolated to `movielens_1m`) to test whether combining ALS's mid-tail personalization (`72%` mid-tail slots) with `recent_popularity`'s head calibration yields positive lift on Validation Rule B `NDCG@10` **without hurting mid-tail/coverage** before ever unfreezing `ml1m_final_trainval_to_test` for a single confirmatory Test run.
