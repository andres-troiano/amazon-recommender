# M0.1 — Data Audit and Evaluation Protocol Feasibility Report

> **Historical report.** Milestone scientific report from the experimental sequence. This document preserves the scientific record of a completed milestone. Some model selections or protocol interpretations were later superseded; see the Electronics and MovieLens final closures for the current consolidated conclusions.


**Date:** December 3, 2026  
**Milestone:** M0.1 — Data Audit and Evaluation Protocol Feasibility  
**Scope:** Read-only diagnostic audit of the raw Stanford SNAP Amazon Electronics 5-core dataset, historical processed Parquet tables, temporal and activity structure, global vs. per-user chronological split feasibility, feedback semantics, and exact full-catalog Top-K computational feasibility. No source files (`src/`), raw/processed datasets (`data/`), or historical experiment artifacts (`artifacts/`, `mlruns/`) were modified; no models were trained.

---

## 1. Executive Summary

This audit provides the empirical evidence needed to replace the broken random, validation-only evaluation in `src/models/als.py` and `src/models/metrics.py` with a rigorous, reproducible, and computationally tractable evaluation protocol in M1.

### Key Measured Findings

1. **Docker + Spark 4.0.1 Runtime Is Now Validated; Host `.venv` Handles Non-Spark Analysis:** Docker Desktop (`29.2.1`, `linux/aarch64`, 10 CPUs, `7.65 GiB` VM RAM) is running. Building `Dockerfile` (`amazon-recommender:dev`) succeeded cleanly with OpenJDK `21.0.13.1`, Python `3.11.18`, and `pyspark==4.0.1`, and a containerized `SparkSession` verified `data/processed/interactions.parquet` (`1,689,188` rows). Local macOS (`Apple M4`, 10 cores, 16 GB RAM, `uv` Python `3.11.14`) still has no Java runtime, so Spark jobs run via Docker while host `.venv` executes Python/PyArrow/NumPy/Pandas diagnostics directly.
2. **100% Raw-to-Processed Integrity & Zero Duplicate Pairs:** `data/raw/reviews_electronics.json.gz` contains **`1,689,188`** reviews across **`192,403`** users and **`63,001`** items (`99.9861%` sparse; strict 5-core with `min_user_degree = 5`, `min_item_degree = 5`). Every core field (`reviewerID`, `asin`, `overall`, `unixReviewTime`) is `100.0%` non-null and valid, `interactions.parquet` matches the raw `(user, item, rating)` multiset identically, and **there are `0` duplicate `(reviewerID, asin)` pairs (`0.0%`)** in the raw 5-core file.
3. **Why Historical Ranking Metrics Failed (`80.28%` Positivity Base Rate):** Rating distribution is heavily right-skewed: `1★` `6.44%`, `2★` `4.86%`, `3★` `8.42%`, `4★` `20.54%`, `5★` `59.73%`, yielding **`mean = 4.2228`**, **`std = 1.1856`**, and **`80.2792%` (`1,356,067`) ratings `>= 4.0`**. This confirms that historical `Precision@10 ≈ 0.798` simply reflected the ~80% positive base rate within observed validation rows. Moreover, global dataset `std = 1.1856` is lower than every historical uncentered ALS `RMSE` (`1.2459–2.0720`).
4. **Midnight-UTC Timestamps (`100%`) and Severe Recency Concentration:** `unixReviewTime` spans **`1999-06-13` to `2014-07-23`** (`5,519` days), with **`100.0%`** aligned to UTC midnight (`unixReviewTime % 86400 == 0`). **`55.29%`** of all interactions occur in 2013–2014 (`79.80%` cumulative through `2013-12-31`). Within users, **`38.16%`** of consecutive interactions fall on the same UTC date (`dt = 0`), and `4.74%` (`9,118` users) posted all of their reviews on a single day.
5. **Global Temporal Splitting Is Strongly Feasible (`G1: 2014-01-01 / 2014-04-01`, ~80/10/10):** Partitioning at `Train < 2014-01-01` (`79.80%`), `Val = [2014-01-01, 2014-04-01)` (`10.25%`), and `Test >= 2014-04-01` (`9.95%`) yields **`51,086`** evaluable warm validation users and **`49,928`** evaluable warm test users (after retraining on `Train + Val`, covering **`99.0%`** of the catalog and **`81.6%`** warm-user/warm-item interactions, with **`0.0%`** seen-item overlap). By contrast, a per-user chronological 80/10/10 split suffers **`80.50%`** cross-user future item leakage, **`99.98%`** global clock inversion, and **`38.79%`** same-day train+val/test ties.
6. **Exact Full-Catalog Top-K Evaluation Takes Seconds on CPU:** On synthetic `float32` matrices (`63,001` items, `d ∈ {32, 64}`), batched NumPy `U @ V^T` + CSR seen-item masking + `np.argpartition` top-20 achieves **`~2,450–2,690` users/sec single-threaded** at optimal batch size `B = 512–1024` (`8.4×–8.7×` faster than full `np.argsort`), and **`~8,590–8,740` users/sec (`~5.8s` for `50,000` users) using 4 worker threads**. Online single-user scoring (`B = 1`) takes **`0.23–0.28 ms`** median (`p95 <= 0.61 ms`).

### Primary Recommendations for M1

- **Primary Protocol:** Adopt global calendar-quarter split **`G1` (`2014-01-01` / `2014-04-01`, `79.8% / 10.2% / 10.0%`)**, keeping **frozen-`Train` hyperparameter selection on `Val`** strictly separate from **retrained `Train + Val` final reporting on `Test`** (also logging `Frozen Train -> Test` as a staleness ablation).
- **Primary Ranking Task & Eligibility:** Evaluate exact full-`I_H`-catalog Top-K (`K ∈ {5, 10, 20}`) with seen-item masking over **Rule B (`hist_pos >= 1` and `>= 1` unseen in-catalog positive in eval)** alongside **Rule A (`hist_total >= 1`)** (`48,856` vs. `49,928` users on `G1` retrained Test, differing by `2.1%`), using `rating >= 4.0` as binary relevance (plus graded NDCG sensitivity).
- **Implicit/Positive-Only Feedback Modeling + Centered Explicit Baselines:** Exclude low ratings (`rating <= 3`) from positive implicit feedback (`19.72%` of reviews); train implicit/ranking models on `rating >= 4.0` (with optional confidence weights), and benchmark against `Popularity`, `Random`, `GlobalMean`, and `User+Item Bias` baselines.

---

## 2. Environment Readiness

All environment checks were executed without installing system-level software on the host.

| Component | Measured Status | Version / Details | M1 Readiness |
|---|---|---|---|
| **Host Hardware & OS** | Available | MacBook Pro (`Mac16,1`), **Apple M4** (10 cores: 4P + 6E), **16 GB** unified RAM, `macOS 27.2.0` (`arm64`) | Ready for Python/NumPy/PyArrow workloads |
| **Host Python (`uv` `.venv`)** | Ready | `CPython 3.11.14`, `numpy==2.2.6` (Apple Accelerate BLAS), `pandas==2.3.3`, `pyarrow==21.0.0`, `matplotlib==3.10.7`, `pyspark==4.0.1` | Used for all M0.1 data diagnostics & compute benchmarks |
| **Host Java (`java` / `JAVA_HOME`)** | **Not Installed** | `/usr/libexec/java_home -V`: `Unable to locate a Java Runtime`; host `SparkSession` fails (`[JAVA_GATEWAY_EXITED]`) | **Host Blocker** for local PySpark without Docker |
| **Docker Desktop Daemon** | **Running** | Docker `29.2.1` (`linux/aarch64`), Compose `v5.0.2`, VM allocated **10 CPUs**, **`7.65 GiB`** (`8,217,059,328` bytes) RAM | Ready for Spark ETL and ALS training |
| **Updated Container Build** | **Validated** | `docker compose build` built `amazon-recommender:dev` (`python:3.11-slim`, `/opt/venv`, OpenJDK `21.0.13.1`, `uv 0.9.27`) cleanly in `77.3s` | **Validated** on Apple Silicon `arm64` |
| **Container SparkSession** | **Validated** | `docker compose run --rm --no-deps app ...` ran `Spark 4.0.1` (`JAVA_HOME=/usr/lib/jvm/java-21-openjdk`, Python `3.11.18`), counted 100 synthetic rows, and read `interactions.parquet` (`1,689,188` rows) in `6.1s` | **Ready** for M1 PySpark pipelines |

**Observed Runtime Notes & Remaining Blockers:**
- On the macOS host inside the workspace sandbox, PyArrow emits benign `sysctlbyname` warnings for cache-size queries, and `numpy==2.2.6` on Apple M4 Accelerate triggers spurious floating-point status `RuntimeWarning`s (`divide by zero / overflow / invalid`) during `float32` `matmul` despite producing `100%` finite values (verified directly via `np.isfinite(S).all() == True`).
- Host PySpark remains blocked on missing OpenJDK 17/21, so **M1 Spark jobs should run inside the validated `amazon-recommender:dev` Docker container**, while host `.venv` can run pure NumPy/PyArrow evaluation, tests, and serving.

---

## 3. Dataset Integrity and Descriptive Statistics

Diagnostics were computed by streaming all lines of `data/raw/reviews_electronics.json.gz` (`495,854,086` bytes), `data/raw/meta_Electronics.json.gz` (`186,594,679` bytes), and reading all four tables in `data/processed/` via `experiments/electronics/m0_1/scripts/01_dataset_integrity_and_duplicates.py`.

### 3.1 Scale, Schema, and Data Quality

| Metric | Raw (`reviews_electronics.json.gz`) | Processed (`data/processed/`) | Verification |
|---|---|---|---|
| **Interactions** | `1,689,188` | `1,689,188` (`interactions.parquet`) | Exact multiset match (`True`) |
| **Unique Users** | `192,403` | `192,403` (`user_map.parquet`) | `0` unmapped users |
| **Unique Items** | `63,001` | `63,001` (`item_map.parquet`, `popular_items.parquet`) | `0` unmapped items |
| **Matrix Density / Sparsity** | `0.013935%` / `99.986065%` | `0.013935%` / `99.986065%` | `1 - 1,689,188 / (192,403 × 63,001)` |
| **Minimum Degree (User / Item)** | `5` / `5` | `5` / `5` | Strict 5-core holds (`True`) |

**Raw JSON Schema (`reviews_electronics.json.gz`, 9 fields):**

| Field | Presence | Nulls | Empty Strings | Observed Python Type(s) | Notes |
|---|---|---|---|---|---|
| `reviewerID` | `1,689,188` (`100.0%`) | `0` | `0` | `str` (`100%`) | Mapped to `user_idx` |
| `asin` | `1,689,188` (`100.0%`) | `0` | `0` | `str` (`100%`) | Mapped to `item_idx` |
| `overall` | `1,689,188` (`100.0%`) | `0` | `0` | `float` (`100%`) | Integer values `1.0..5.0`; `0` invalid/NaN ratings |
| `unixReviewTime` | `1,689,188` (`100.0%`) | `0` | `0` | `int` (`100%`) | Valid Unix seconds (`929,232,000`–`1,406,073,600`) |
| `reviewTime` | `1,689,188` (`100.0%`) | `0` | `0` | `str` (`100%`) | `0` parse failures; `0` date mismatches vs. `unixReviewTime` |
| `helpful` | `1,689,188` (`100.0%`) | `0` | `0` | `list` (`100%`) | `[helpful_votes, total_votes]` |
| `summary` | `1,689,188` (`100.0%`) | `0` | `0` | `str` (`100%`) | Short headline |
| `reviewText` | `1,689,188` (`100.0%`) | `0` | `1,071` (`0.06%`) | `str` (`100%`) | `1,071` blank review bodies |
| `reviewerName` | `1,664,458` (`98.54%`) | `0` | `124` (`0.01%`) | `str` (`98.54%`) | Missing key in `24,730` (`1.46%`) records |

**Timestamp Validity & Granularity:**
- Every single timestamp (`1,689,188 / 1,689,188 = 100.0%`) satisfies `unixReviewTime % 86400 == 0`—meaning **SNAP timestamps have exact 1-day (midnight UTC) granularity** with zero sub-day ordering resolution.
- Every `reviewTime` string agrees with the UTC date of `unixReviewTime` (`0` mismatches).

**Processed Parquet Consistency (`data/processed/`):**
- Schemas: `interactions.parquet` (`user_idx: int32, item_idx: int32, rating: double`), `user_map.parquet` (`user_idx: int64, user_id: string`), `item_map.parquet` (`item_idx: int64, item_id: string`), `popular_items.parquet` (`item_idx: int32, count_ratings: int64, avg_rating: double`).
- `interactions.parquet` is a **100% bit-exact multiset match** to `(reviewerID, asin, overall)` mapped via `user_map` and `item_map`—confirming `src/etl/spark_preprocess.py` kept all rows while dropping `unixReviewTime`.
- `popular_items.parquet` matches raw per-item counts identically (`max_abs_diff(avg_rating) = 0.0`), and `user_idx` / `item_idx` are strictly ordered by descending interaction count (`StringIndexer` `frequencyDesc`), contradicting `README.md:194` ("stable label order").
- **Metadata Coverage (`meta_Electronics.json.gz`):** Out of `498,196` catalog items in the raw Electronics metadata file (stored as Python single-quoted dict literals, requiring `ast.literal_eval`), **`63,001 / 63,001` (`100.0%`)** of the 5-core review items match (`61,820` have `title`, `58,969` have `price`, `29,644` have `brand`, `63,001` have `categories`). Notice that only **`12.65%`** of metadata items survive into the 5-core review subset.

### 3.2 Exact Rating Frequencies and Summary Statistics

| Rating (`overall`) | Count | Proportion (%) | Cumulative ≤ (%) |
|---:|---:|---:|---:|
| `1.0` | `108,725` | `6.4365%` | `6.4365%` |
| `2.0` | `82,139` | `4.8626%` | `11.2992%` |
| `3.0` | `142,257` | `8.4216%` | `19.7208%` |
| `4.0` | `347,041` | `20.5448%` | `40.2656%` |
| `5.0` | `1,009,026` | `59.7344%` | `100.0000%` |
| **Positive (`≥ 4.0`)** | **`1,356,067`** | **`80.2792%`** | — |
| **Non-negative (`≥ 3.0`)** | `1,498,324` | `88.7008%` | — |

- **Mean:** `4.2228` | **Population Std (`σ`):** `1.1856` (sample std `1.1856`)
- **Quantiles:** `min = 1.0`, `p01 = 1.0`, `p05 = 1.0`, `p10 = 2.0`, **`p25 = 4.0`**, **`median (p50) = 5.0`**, `p75 = 5.0`, `p90 = 5.0`, `p95 = 5.0`, `p99 = 5.0`, `max = 5.0`.
- **Methodological Implication:** Predicting the global mean (`4.2228`) achieves an in-distribution dataset RMSE near `1.1856`, immediately exposing why historical uncentered ALS models (`RMSE = 1.2459–2.0720`) need bias baselines and centering in M1.

### 3.3 Provenance and Selection Restrictions

- **Source & Provenance:** Stanford SNAP / UCSD Amazon Product Reviews — Electronics 5-core (`reviews_Electronics_5.json.gz`, McAuley et al., 2015), covering June 1999 through July 2014.
- **5-Core Selection Bias:** Iterative 5-core pruning removes every user and item with `< 5` reviews (`min_user_degree = 5`, `min_item_degree = 5`, eliminating `~87.35%` of items present in `meta_Electronics.json.gz`). Consequently, the dataset over-represents engaged reviewers and enduring/popular products, and under-represents newly released products or late-joining users in 2014 who had less time to reach 5 reviews before the July 23, 2014 crawl cutoff.

---

## 4. Duplicate Interaction Analysis

All `1,689,188` records were hashed by `(reviewerID, asin)` in `01_dataset_integrity_and_duplicates.py`:

| Duplicate Metric | Measured Result |
|---|---|
| Total interaction rows | `1,689,188` |
| Unique `(reviewerID, asin)` pairs | `1,689,188` (`100.0%`) |
| Duplicate pairs (`count > 1`) | **`0` (`0.0%`)** |
| Extra duplicate rows | **`0` (`0.0%`)** |
| Exact vs. distinct-review duplicates | `0` / `0` (not applicable) |
| Timestamp differences & rating changes | None (`0` repeated pairs) |

**Diagnosis & Policy Recommendation:**
- The SNAP Electronics 5-core release was already deduplicated upstream to at most one review per `(user, item)` pair. Consequently, historical `interactions.parquet` contains zero repeated pairs, and **seen-item masking excludes `0.0%` of future validation/test interactions under any chronological partition** (verified empirically in Section 7).
- **Recommended M1 Policy:** Do not drop anything ad hoc from the current 5-core table (since `0` rows are affected), **but implement an explicit deterministic deduplication guard in M1 ETL** (grouping by `(user_id, item_id)` and retaining the latest `(unixReviewTime, line_order)` while logging dropped duplicate counts). This prevents future train/val/test leakage if non-5-core datasets or new `POST /feedback` events are ingested later.

---

## 5. User and Item Activity Distributions

Computed across all `192,403` users and `63,001` items in `experiments/electronics/m0_1/scripts/02_activity_and_temporal.py`.

![Rating Distribution, Degree CCDF, and Item Popularity Concentration](../../../experiments/electronics/m0_1/plots/01_rating_and_activity_distributions.png)

### 5.1 User & Item Degree and Positive-Interaction Quantiles

| Entity & Metric | Min | p10 | p25 | Median | p75 | p90 | p95 | p99 | p99.9 | Max | Mean | Std | Gini |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Users — Total Interactions** | `5` | `5` | `5` | `7` | `9` | `14` | `19` | `39` | `99` | `431` | `8.78` | `8.26` | `0.299` |
| **Users — Positive (`≥ 4`)** | `0` | `3` | `4` | `5` | `8` | `12` | `16` | `33` | `84` | `383` | `7.05` | `7.12` | — |
| **Users — Positive Rate** | `0.00` | `0.50` | `0.67` | `0.83` | `1.00` | `1.00` | `1.00` | `1.00` | `1.00` | `1.00` | `0.797` | `0.205` | — |
| **Items — Total Interactions** | `5` | `5` | `7` | `11` | `22` | `51` | `88` | `268` | `912` | `4,915` | `26.81` | `75.82` | `0.620` |
| **Items — Positive (`≥ 4`)** | `0` | `4` | `5` | `8` | `18` | `41` | `71` | `219` | `767` | `4,449` | `21.52` | `65.66` | — |
| **Items — Positive Rate** | `0.00` | `0.51` | `0.67` | `0.81` | `0.91` | `1.00` | `1.00` | `1.00` | `1.00` | `1.00` | `0.778` | `0.183` | — |

**Positive Interaction (`≥ 4`) Counts Distribution:**
- **Users:** Only **`897` users (`0.47%`)** have `0` positive interactions; `2,908` (`1.51%`) have `1`; `7,325` (`3.81%`) have `2`; `15,734` (`8.18%`) have `3`; `29,543` (`15.35%`) have `4`; **`135,996` (`70.68%`)** have `5+` positive interactions (`99.53%` have `≥ 1`).
- **Items:** Only **`109` items (`0.17%`)** have `0` positive interactions; `547` (`0.87%`) have `1`; `1,508` (`2.39%`) have `2`; `3,185` (`5.06%`) have `3`; `5,721` (`9.08%`) have `4`; **`51,931` (`82.43%`)** have `5+` positive interactions.

### 5.2 User Activity Segments and Preference Signal Availability

| Activity Segment | Users | % Users | Interactions | % Interactions | Positives (`≥ 4`) | Mean Pos Rate | Mean / Median Positives | Users w/ `0` Pos (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`5` reviews** | `59,094` | `30.71%` | `295,470` | `17.49%` | `233,457` | `79.01%` | `3.95` / `4` | `551` (`0.93%`) |
| **`6–9` reviews** | `88,084` | `45.78%` | `620,216` | `36.72%` | `493,991` | `79.65%` | `5.61` / `6` | `328` (`0.37%`) |
| **`10–19` reviews** | `35,909` | `18.66%` | `458,023` | `27.11%` | `369,958` | `80.77%` | `10.30` / `10` | `18` (`0.05%`) |
| **`20–49` reviews** | `8,216` | `4.27%` | `226,072` | `13.38%` | `184,837` | `81.76%` | `22.50` / `21` | `0` (`0.00%`) |
| **`50–99` reviews** | `909` | `0.47%` | `59,972` | `3.55%` | `49,203` | `82.04%` | `54.13` / `52` | `0` (`0.00%`) |
| **`100+` reviews** | `191` | `0.10%` | `29,435` | `1.74%` | `24,621` | `83.65%` | `128.91` / `110` | `0` (`0.00%`) |

![User Activity Segments vs Positive Preference Signal Availability](../../../experiments/electronics/m0_1/plots/02_user_activity_vs_positives.png)

- **Activity vs. Positive Signal Relationship:** Total interactions and positive interactions are strongly correlated (`Pearson r = 0.9651`, `Spearman ρ = 0.8013`), while positive rate rises mildly with user activity (`79.0%` at `5` reviews to `83.6%` at `100+`; `Pearson r = 0.0281`, `Spearman ρ = -0.0082`). Note that **`76.49%` of users have `5–9` total reviews** (`54.21%` of all interactions), making per-user evaluation stability sensitive to how sparse users (`< 5` training histories after temporal splitting) are handled.

### 5.3 Item Popularity Concentration (Head, Mid-Tail, Long-Tail)

| Popularity Slice | # Items | Min Degree in Tier | Share of Interactions | Share of Positives (`≥ 4`) |
|---|---:|---:|---:|---:|
| **Top `0.1%` items** | `63` | `926` | **`5.89%`** | `6.39%` |
| **Top `1.0%` items** | `630` | `268` | **`20.64%`** | `21.86%` |
| **Top `5.0%` items** | `3,150` | `88` | **`41.80%`** | `43.20%` |
| **Top `10.0%` items** | `6,300` | `51` | **`54.13%`** | `55.45%` |
| **Top `20.0%` items** | `12,600` | `28` | `68.01%` | `69.07%` |
| **Top `50.0%` items** | `31,500` | `11` | `87.06%` | `87.58%` |

- **Head / Mid-Tail / Long-Tail by Rank:** Top `1%` head (`630` items, `268–4,915` interactions) takes `20.64%` of interactions; mid-tail `1%–20%` (`11,970` items, `28–268` interactions) takes `47.37%`; long-tail bottom `80%` (`50,401` items, `5–28` interactions) accounts for `31.99%`.
- **Head / Mid-Tail / Long-Tail by Degree Threshold:** Head `>= 100` (`2,679` items, `4.25%` of catalog) drives `39.19%` of interactions (`83.22%` pos rate); mid-tail `20–99` (`15,477` items, `24.57%`) drives `36.46%` (`79.02%` pos rate); long-tail `5–19` (`44,845` items, `71.18%` of catalog) drives `24.35%` (`77.43%` pos rate).
- **Implication for Popularity Bias:** Because the top `10%` of items already capture `54.1%` of interactions (`item Gini = 0.620`) and have slightly higher positive rates (`83.2%` vs. `77.4%`), a Most-Popular baseline is a strong competitor on raw hit metrics and **must** be benchmarked alongside personalized models + Catalog Coverage / tail diagnostics.

---

## 6. Temporal Structure

Recovered from `unixReviewTime` (`experiments/electronics/m0_1/scripts/02_activity_and_temporal.py` and `intermediate/{yearly,monthly}_stats.csv`).

### 6.1 Span, Yearly Growth, Rating Drift, and Catalog Turnover

- **Observed Horizon:** `1999-06-13` (`929,232,000`) to `2014-07-23` (`1,406,073,600`) — `5,519` calendar days (`15.1` years). Note `2014` is a partial year ending July 23.

| Year | Interactions | % Total | Cum. % | Active Users | New Users | Active Items | New Items | % Prior Items | Mean Rating | % `≥ 4` | Top-1000 Jaccard (YoY) | Pop. Spearman `ρ` (YoY) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1999–2004` | `13,519` | `0.80%` | `0.80%` | — | `6,319` | — | `2,261` | `46–53%` (`01–04`) | `3.88–4.39` | `70.8–84.7%` | `0.14–0.37` | `0.13–0.34` |
| `2005` | `9,638` | `0.57%` | `1.37%` | `5,903` | `4,129` | `2,645` | `1,352` | `56.03%` | `3.914` | `72.57%` | `0.241` | `0.280` |
| `2006` | `15,447` | `0.91%` | `2.29%` | `9,573` | `6,431` | `4,031` | `1,929` | `61.66%` | `3.989` | `74.63%` | `0.252` | `0.381` |
| `2007` | `35,976` | `2.13%` | `4.42%` | `19,555` | `13,075` | `7,151` | `3,514` | `63.65%` | `4.141` | `78.95%` | `0.263` | `0.424` |
| `2008` | `49,872` | `2.95%` | `7.37%` | `25,872` | `14,290` | `9,840` | `4,112` | `65.16%` | `4.150` | `79.12%` | `0.281` | `0.421` |
| `2009` | `70,666` | `4.18%` | `11.55%` | `34,973` | `16,810` | `13,938` | `5,527` | `66.27%` | `4.130` | `78.26%` | `0.254` | `0.445` |
| `2010` | `103,797` | `6.14%` | `17.70%` | `48,581` | `21,212` | `20,095` | `8,328` | `63.12%` | `4.111` | `77.53%` | `0.220` | `0.428` |
| `2011` | `173,395` | `10.26%` | `27.96%` | `70,762` | `28,923` | `28,245` | `10,697` | `67.23%` | `4.129` | `77.78%` | `0.252` | `0.451` |
| `2012` | `282,942` | `16.75%` | `44.71%` | `97,188` | `34,101` | `38,899` | `13,174` | `70.64%` | `4.192` | `79.37%` | `0.319` | `0.481` |
| `2013` | `592,748` | `35.09%` | `79.80%` | `141,931` | `38,124` | `50,085` | `10,301` | `83.01%` | `4.283` | `81.85%` | `0.411` | `0.527` |
| `2014 (to 07-23)` | `341,188` | `20.20%` | `100.00%` | `101,571` | `8,989` | `40,633` | `1,806` | `92.95%` | `4.292` | `81.82%` | `0.425` | `0.550` |

![Monthly Interactions, Active vs First-Observed Entities, and Rating Drift](../../../experiments/electronics/m0_1/plots/03_temporal_dynamics.png)

### 6.2 Key Temporal Patterns and Methodological Warnings

1. **Extreme Volume Acceleration & Seasonality:** `55.29%` of all interactions occur in the final ~19 months (`2013-01` to `2014-07`). Monthly volume displays sharp December–January holiday spikes (`2012-12`: `60,186`, `2013-01`: `65,333`, `2013-12`: `65,530`, `2014-01`: `65,915` vs. `40k–50k` in non-holiday 2013–2014 months).
2. **Rating Distribution Drift:** Mean rating shifts upward by `+0.41` stars from `2004` (`3.876`, `70.85% >= 4`) to `2013–2014` (`4.283–4.292`, `81.82–81.85% >= 4`). Evaluation windows in 2013–2014 thus have a ~2 percentage point higher positivity rate than pre-2013 history.
3. **Catalog Turnover & Popularity Non-Stationarity:** Year-over-year Jaccard overlap of active items rises from `0.34–0.45` (2001–2009) to `0.64–0.68` (2013–2014), while Top-1000 item Jaccard remains moderate (`0.22–0.42`) and YoY item popularity rank correlation among overlapping items is `ρ = 0.42–0.55`. **Global popularity rankings drift substantially over time**, motivating recency-aware or post-split popularity baselines.
4. **First/Last Observed Interaction ≠ Acquisition or Product Launch:**
   - First observed dates reflect *the first review surviving 5-core pruning*, not true account creation or Amazon product launch dates.
   - Because of 5-core right-truncation, entities newly arriving in late 2013 or 2014 had far less time to reach `>= 5` reviews before `2014-07-23`. Consequently, observed "new" entities drop artificially in 2014 (`8,989` new users and `1,806` new items vs. `38,124` and `10,301` in 2013), and **`92.95%` of 2014 interactions hit items already seen prior to 2014** (`87.2%` of users have their last observed review in 2013–2014: `66,073` in 2013, `101,571` in 2014).
5. **User Activity Spans & Same-Day Ties:**
   - **User Activity Span (`last_ts - first_ts`):** `min = 0d`, `p10 = 71d`, `p25 = 332d`, **`median = 806d`**, `p75 = 1,576d`, `p90 = 2,363d`, `max = 5,459d`, `mean = 1,050.5d`. Crucially, **`9,118` users (`4.74%`) have `span = 0` days** (all `>= 5` reviews written on the exact same UTC date!), and `7.40%` have `span <= 30` days.
   - **Item Activity Span:** `min = 4d`, `p25 = 470d`, `median = 838d`, `p75 = 1,405d`, `max = 5,454d`, `mean = 1,039.7d`.
   - **Within-User Inter-Interaction Gaps (`1,496,785` consecutive transitions):** `min = 0d`, `p10 = 0d`, `p25 = 0d`, **`median = 16d`**, `p75 = 137d`, `p90 = 395d`, `p99 = 1,440d`, `mean = 135.0d`. Exactly **`571,141` transitions (`38.16%`) have `dt = 0` days** (same-day batch reviewing).

---

## 7. Global Temporal Split Feasibility Comparison

Because collaborative filtering learns jointly across users, we evaluate five candidate global chronological partitions using boundary rule **`Train: ts < T1 | Val: T1 <= ts < T2 | Test: ts >= T2`** (all boundaries aligned to `00:00:00 UTC` so same-day reviews are never split across partitions). Both **Frozen `Train` (`Train -> Val`, `Train -> Test`)** and **Retrained (`Train + Val -> Test`)** regimes are reported separately using `experiments/electronics/m0_1/scripts/03_split_feasibility.py`.

### 7.1 Candidate Partition Characteristics

| Candidate | Cutoffs (`T1` / `T2` UTC) | Target / Rationale | Train (`< T1`) | Val (`[T1, T2)`) | Test (`>= T2`) |
|---|---|---|---|---|---|
| **`G1_cal_80_10_10`** | **`2014-01-01` / `2014-04-01`** | **~80/10/10 + Calendar Quarter** (`Q1 2014` Val, `Apr–Jul` Test) | `1,348,000` (`79.80%`), `5,316d`, `183,414` U, `61,195` I, `mean=4.205`, `pos=79.89%` | `173,110` (`10.25%`), `90d`, `64,954` U, `32,712` I, `mean=4.295`, `pos=82.00%` | `168,078` (`9.95%`), `114d`, `62,354` U, `31,126` I, `mean=4.288`, `pos=81.63%` |
| **`G2_prop_70_15_15`** | `2013-09-25` / `2014-02-12` | **~70/15/15 exact day-boundary** | `1,181,980` (`69.97%`), `5,218d`, `176,499` U, `58,938` I, `mean=4.198`, `pos=79.74%` | `252,191` (`14.93%`), `140d`, `86,010` U, `38,372` I, `mean=4.268`, `pos=81.26%` | `255,017` (`15.10%`), `162d`, `83,836` U, `36,747` I, `mean=4.292`, `pos=81.80%` |
| **`G3_cal_q4_val`** | `2013-10-01` / `2014-03-01` | **Calendar Q4+Jan/Feb Val (~70/16/13)** | `1,188,608` (`70.37%`), `5,224d`, `176,850` U, `59,068` I, `mean=4.198`, `pos=79.74%` | `277,726` (`16.44%`), `151d`, `91,454` U, `39,551` I, `mean=4.272`, `pos=81.37%` | `222,854` (`13.19%`), `145d`, `76,474` U, `34,881` I, `mean=4.292`, `pos=81.78%` |
| **`G4_cal_h2_2013`** | `2013-07-01` / `2014-01-01` | **Calendar H2-2013 Val / 2014 YTD Test (~63/17/20)** | `1,057,480` (`62.60%`), `5,132d`, `169,515` U, `56,890` I, `mean=4.189`, `pos=79.50%` | `290,520` (`17.20%`), `184d`, `95,979` U, `40,980` I, `mean=4.266`, `pos=81.31%` | `341,188` (`20.20%`), `204d`, `101,571` U, `40,633` I, `mean=4.292`, `pos=81.82%` |
| **`G5_recent_84_9_7`** | `2014-02-01` / `2014-05-01` | **Post-Jan-peak Val / Late-Spring Test (~84/9/7)** | `1,413,915` (`83.70%`), `5,347d`, `185,717` U, `61,709` I, `mean=4.209`, `pos=79.98%` | `154,072` (`9.12%`), `89d`, `59,354` U, `31,241` I, `mean=4.293`, `pos=81.89%` | `121,201` (`7.18%`), `84d`, `48,364` U, `26,909` I, `mean=4.290`, `pos=81.66%` |

*(Note: Closest single-day boundary to exact 80.00%/10.00%/10.00% is `2014-01-02 / 2014-03-31` [`79.94% / 10.01% / 10.05%`], differing from `G1` by `< 0.25%` while `G1` cleanly aligns to calendar quarters `2014-Q1` and `2014-Q2+`.)*

### 7.2 Warm vs. Cold-Start Breakdown Across Regimes

**Protocol A — Validation (`Train -> Val`) vs. Frozen Test (`Train -> Test`):**

| Split | Eval Set | History Catalog (`|I_H| / 63,001`) | Warm Users (`U_E ∩ U_H`) | Warm Items (`I_E ∩ I_H`) | WW Interactions | WC (Warm U / Cold I) | CW (Cold U / Warm I) | CC (Cold/Cold) |
|---|---|---|---|---:|---:|---:|---:|---:|
| **`G1`** | `Val` | `61,195` (`97.1%`) | `59,496 / 64,954` (`91.6%`) | `31,511 / 32,712` (`96.3%`) | **`80.76%`** | `2.98%` | `15.92%` | `0.34%` |
| **`G1`** | `Test (Frozen)` | `61,195` (`97.1%`) | `56,132 / 62,354` (`90.0%`) | `29,352 / 31,126` (`94.3%`) | **`70.69%`** | `9.58%` | `18.43%` | `1.30%` |
| `G2` | `Val` | `58,938` (`93.6%`) | `76,148 / 86,010` (`88.5%`) | `35,450 / 38,372` (`92.4%`) | `72.76%` | `8.15%` | `17.94%` | `1.15%` |
| `G2` | `Test (Frozen)` | `58,938` (`93.6%`) | `71,976 / 83,836` (`85.9%`) | `32,789 / 36,747` (`89.2%`) | `60.98%` | `14.61%` | `21.13%` | `3.28%` |
| `G3` | `Val` | `59,068` (`93.8%`) | `80,934 / 91,454` (`88.5%`) | `36,562 / 39,551` (`92.4%`) | `72.44%` | `8.25%` | `18.08%` | `1.23%` |
| `G3` | `Test (Frozen)` | `59,068` (`93.8%`) | `65,706 / 76,474` (`85.9%`) | `31,091 / 34,881` (`89.1%`) | `60.94%` | `14.78%` | `21.02%` | `3.26%` |
| `G4` | `Val` | `56,890` (`90.3%`) | `82,080 / 95,979` (`85.5%`) | `36,675 / 40,980` (`89.5%`) | `68.76%` | `9.33%` | `20.30%` | `1.61%` |
| `G4` | `Test (Frozen)` | `56,890` (`90.3%`) | `83,362 / 101,571` (`82.1%`) | `34,662 / 40,633` (`85.3%`) | `53.91%` | `17.56%` | `23.03%` | `5.50%` |
| `G5` | `Val` | `61,709` (`97.9%`) | `55,125 / 59,354` (`92.9%`) | `30,295 / 31,241` (`97.0%`) | `81.88%` | `3.26%` | `14.58%` | `0.28%` |
| `G5` | `Test (Frozen)` | `61,709` (`97.9%`) | `44,111 / 48,364` (`91.2%`) | `25,639 / 26,909` (`95.3%`) | `72.60%` | `8.72%` | `17.71%` | `0.97%` |

**Protocol B — Retrained (`Train + Val -> Test`):**

| Split | History Catalog (`|I_H| / 63,001`) | Warm Users (`U_Test ∩ U_TV`) | Warm Items (`I_Test ∩ I_TV`) | WW Interactions | WC | CW | CC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`G1` (`Retrained`)** | **`62,396` (`99.04%`)** | **`58,823 / 62,354` (`94.34%`)** | **`30,521 / 31,126` (`98.06%`)** | **`81.61%`** | `4.14%` | `13.98%` | `0.28%` |
| `G2` (`Retrained`) | `61,859` (`98.19%`) | `77,794 / 83,836` (`92.79%`) | `35,606 / 36,747` (`96.90%`) | `78.52%` | `5.44%` | `15.56%` | `0.48%` |
| `G3` (`Retrained`) | `62,027` (`98.45%`) | `71,441 / 76,474` (`93.42%`) | `33,937 / 34,881` (`97.29%`) | `79.77%` | `4.91%` | `14.92%` | `0.40%` |
| `G4` (`Retrained`) | `61,195` (`97.13%`) | `92,582 / 101,571` (`91.15%`) | `38,827 / 40,633` (`95.56%`) | `75.81%` | `6.17%` | `17.24%` | `0.78%` |
| `G5` (`Retrained`) | `62,674` (`99.48%`) | `45,907 / 48,364` (`94.92%`) | `26,563 / 26,909` (`98.71%`) | `82.93%` | `3.30%` | `13.56%` | `0.21%` |

### 7.3 Ranking Evaluation Feasibility, Eligibility Rules, and Oracle Upper Bounds

Using `rating >= 4.0` as provisional binary relevance and `I_H` (the preceding training catalog) as the candidate universe, **seen-item masking excludes `0` positives (`0.00%`) across every single split and regime** because raw `(user, item)` pairs are unique.

**Catalog Coverage, Rule A Evaluable Users (`hist_total >= 1` & `>= 1` unseen in-catalog positive), and Oracle Upper Bounds:**

| Split & Regime | Future Pos in `I_H` (All / Warm U) | Evaluable Users (`Rule A`) | % All / Warm Eval Users | Rel Items (`mean / med / p90 / max`) | `=1` / `>=3` Rel Items | Hist `total` (`med / mean`) | Hist `pos` (`med / mean / 0%`) | Oracle `P@5` / `P@10` / `P@20` |
|---|---:|---:|---|---|---|---:|---:|---|
| **`G1 Val` (Train)** | `96.6%` / `96.4%` | **`51,086`** | `78.6%` / `85.9%` | `114,020` (`2.23 / 2 / 4 / 56`) | `48.2%` / `28.4%` | `5 / 7.71` | `4 / 6.27 / 2.9%` | `0.4099 / 0.2188 / 0.1113` |
| **`G1 Test` (Frozen)** | `89.0%` / `87.9%` | `45,047` | `72.2%` / `80.3%` | `96,111` (`2.13 / 1 / 4 / 76`) | `51.5%` / `25.7%` | `5 / 7.59` | `4 / 6.18 / 3.1%` | `0.3929 / 0.2092 / 0.1063` |
| **`G1 Test` (Retrained)** | **`95.5%` / `95.0%`** | **`49,928`** | **`80.1%` / `84.9%`** | `111,324` (`2.23 / 2 / 4 / 76`) | `49.1%` / `28.1%` | `5 / 8.62` | `4 / 7.04 / 2.1%` | `0.4078 / 0.2183 / 0.1111` |
| `G2 Val` (Train) | `90.8%` / `90.0%` | `63,282` | `73.6%` / `83.1%` | `148,448` (`2.35 / 2 / 5 / 96`) | `46.0%` / `30.6%` | `4 / 6.76` | `4 / 5.48 / 4.0%` | `0.4241 / 0.2289 / 0.1167` |
| `G2 Test` (Frozen) | `82.1%` / `80.7%` | `56,024` | `66.8%` / `77.8%` | `126,216` (`2.25 / 2 / 4 / 75`) | `48.1%` / `28.5%` | `4 / 6.58` | `3 / 5.33 / 4.3%` | `0.4106 / 0.2201 / 0.1122` |
| `G2 Test` (Retrained) | `94.1%` / `93.5%` | `66,580` | `79.4%` / `85.6%` | `162,996` (`2.45 / 2 / 5 / 75`) | `43.9%` / `32.8%` | `5 / 7.81` | `4 / 6.35 / 2.5%` | `0.4386 / 0.2379 / 0.1217` |
| `G3 Val` (Train) | `90.6%` / `89.9%` | `67,592` | `73.9%` / `83.5%` | `162,809` (`2.41 / 2 / 5 / 96`) | `44.4%` / `32.1%` | `4 / 6.70` | `4 / 5.43 / 3.9%` | `0.4334 / 0.2347 / 0.1199` |
| `G3 Test` (Frozen) | `81.9%` / `80.5%` | `50,525` | `66.1%` / `76.9%` | `110,169` (`2.18 / 2 / 4 / 75`) | `50.0%` / `26.8%` | `4 / 6.67` | `4 / 5.41 / 4.2%` | `0.3998 / 0.2134 / 0.1086` |
| `G3 Test` (Retrained) | `94.6%` / `94.1%` | `61,011` | `79.8%` / `85.4%` | `144,648` (`2.37 / 2 / 5 / 75`) | `45.7%` / `31.1%` | `5 / 8.10` | `4 / 6.60 / 2.4%` | `0.4278 / 0.2309 / 0.1179` |
| `G4 Val` (Train) | `89.1%` / `88.1%` | `67,586` | `70.4%` / `82.3%` | `161,515` (`2.39 / 2 / 5 / 112`) | `45.3%` / `31.1%` | `4 / 6.26` | `3 / 5.06 / 4.5%` | `0.4277 / 0.2320 / 0.1188` |
| `G4 Test` (Frozen) | `76.9%` / `75.4%` | `63,639` | `62.7%` / `76.3%` | `149,179` (`2.34 / 2 / 5 / 145`) | `45.9%` / `30.4%` | `4 / 5.93` | `3 / 4.78 / 5.2%` | `0.4233 / 0.2282 / 0.1167` |
| `G4 Test` (Retrained) | `92.8%` / `92.3%` | `79,836` | `78.6%` / `86.2%` | `209,759` (`2.63 / 2 / 5 / 145`) | `39.9%` / `36.7%` | `5 / 7.21` | `4 / 5.85 / 3.0%` | `0.4640 / 0.2545 / 0.1308` |
| `G5 Val` (Train) | `96.4%` / `96.0%` | `46,937` | `79.1%` / `85.1%` | `102,698` (`2.19 / 2 / 4 / 47`) | `49.4%` / `27.1%` | `5 / 8.13` | `4 / 6.63 / 2.6%` | `0.4024 / 0.2144 / 0.1090` |
| `G5 Test` (Frozen) | `90.1%` / `89.1%` | `35,187` | `72.8%` / `79.8%` | `71,528` (`2.03 / 1 / 4 / 63`) | `54.5%` / `23.6%` | `5 / 8.10` | `4 / 6.61 / 2.7%` | `0.3775 / 0.1995 / 0.1011` |
| `G5 Test` (Retrained) | `96.4%` / `96.1%` | `38,830` | `80.3%` / `84.6%` | `81,464` (`2.10 / 1 / 4 / 63`) | `52.4%` / `25.4%` | `6 / 9.30` | `5 / 7.61 / 1.9%` | `0.3897 / 0.2066 / 0.1049` |

*(Analytic random-ranker expected `Precision@K` over `I_H \ seen_H(u)` is **`3.2e-5` to `3.8e-5`**, ~`6,000×` lower than Oracle `P@10 ≈ 0.218`, proving the metric is completely uncontaminated.)*

**Sensitivity to Alternative Evaluation Eligibility Rules (`G1` vs. `G3` vs. `G4`):**

| Eligibility Rule (applied to future in-catalog `rel >= 1` warm users) | `G1 Val` (`64,954` U) | `G1 Test` Frozen (`62,354` U) | `G1 Test` Retrained (`62,354` U) | `G3 Test` Retrained (`76,474` U) | `G4 Test` Retrained (`101,571` U) |
|---|---:|---:|---:|---:|---:|
| **Rule A:** `hist_total >= 1` | `51,086` (`78.6%`) | `45,047` (`72.2%`) | **`49,928` (`80.1%`)** | `61,011` (`79.8%`) | `79,836` (`78.6%`) |
| **Rule B:** `hist_pos >= 1` *(implicit positive-CF floor)* | `49,584` (`76.3%`) | `43,640` (`70.0%`) | **`48,856` (`78.4%`)** | `59,553` (`77.9%`) | `77,443` (`76.2%`) |
| **Rule C:** `hist_total >= 3` | `42,074` (`64.8%`) | `36,707` (`58.9%`) | `44,375` (`71.2%`) | `53,133` (`69.5%`) | `66,330` (`65.3%`) |
| **Rule D:** `hist_total >= 5` | `27,313` (`42.0%`) | `23,539` (`37.8%`) | `30,209` (`48.4%`) | `35,414` (`46.3%`) | `42,174` (`41.5%`) |
| **Rule E:** `hist_pos >= 3` | `36,475` (`56.2%`) | `31,795` (`51.0%`) | `39,336` (`63.1%`) | `46,766` (`61.2%`) | `57,237` (`56.4%`) |

- Note how restricting to `Rule D` (`hist_total >= 5`) excludes **`39.5%`** of `G1` retrained Test Rule-A users (`19,719` users), biasing evaluation toward heavy veterans, whereas **`Rule B` (`hist_pos >= 1`) retains `97.9%` (`48,856 / 49,928`) of Rule-A users** while guaranteeing at least one positive preference signal in every evaluable user's history!

![Global Temporal Split Feasibility Comparison](../../../experiments/electronics/m0_1/plots/04_split_feasibility_comparison.png)

### 7.4 Comparative Representativeness and Limitations

- **Why `G1 (2014-01-01 / 2014-04-01)` Is Best Balanced:**
  1. **Matches ~80/10/10** (`79.80% / 10.25% / 9.95%`) with clean calendar-quarter boundaries (`1999–2013` / `2014 Q1` / `2014 Apr–Jul`).
  2. **Val–Test Distributional Parity:** Unlike `G3` (`2013 Q4` holiday surge inside `Val`, spring/summer inside `Test`), `G1` puts the 2013 holiday season inside `Train` and gives `Val` (`90d`, `173k` rows, `mean=4.295`) and `Test` (`114d`, `168k` rows, `mean=4.288`) almost identical rating distributions, catalog coverage (`96.6%` vs `95.5%`), and Oracle P@10 (`0.2188` vs `0.2183`).
  3. **Minimal Frozen-Snapshot Decay:** Even without retraining on `Val`, `G1` retains `70.7%` WW interactions and `87.9%` warm-user catalog coverage in `Test` (vs. `53.9%` / `75.4%` in `G4` and `60.9%` / `80.5%` in `G3`).
- **Limitations of Global Splits (All Candidates):**
  1. Because this is a historical 5-core extract ending `2014-07-23`, users active in `2014` are skewed toward repeat reviewers who accumulated `>= 5` total reviews by July 2014, while `14.0%`–`17.2%` of Test interactions belong to cold-start users (`5.7%` of Test users in `G1` retrained) who must be accounted for separately via cold-start evaluation (e.g., popularity fallback) rather than silently dropped.
  2. `G5` (`84/9/7`) leaves only `38.8k` evaluable Test users (`84` days) and drops `Oracle P@10` to `0.207`, offering less statistical power than `G1` without meaningful warm-ratio gains (`82.9%` vs. `81.6%` WW).

---

## 8. Per-User Split Comparison

For comparison, we implemented a canonical **per-user chronological 80/10/10 split** (sorting each user's reviews by `(unixReviewTime, item_idx)`, assigning `n_test = max(1, round(0.1 * n_u))`, `n_val = max(1, round(0.1 * n_u))`, `n_train = n_u - n_val - n_test >= 3`). Note that for `90%` of users (`n_u <= 14`), this reduces directly to **leave-last-2-out** (penultimate → `Val`, last → `Test`).

| Dimension | `G1` Global (`2014-01-01 / 2014-04-01`, Retrained Test) | Per-User Chronological 80/10/10 (Retrained Test) | Methodological Assessment |
|---|---|---|---|
| **Train / Val / Test Rows** | `79.80% / 10.25% / 9.95%` | `73.61% / 13.19% / 13.19%` (`1.24M / 223k / 223k`) | Comparable split scale |
| **Warm-User Coverage in Test** | `94.34%` (`58,823 / 62,354`) | **`100.00%`** (`192,403 / 192,403`) | Per-user forces every user to be warm (zero user cold-start) |
| **Evaluable Users (Rule A)** | `49,928` (`80.1%` of Test U) | `153,405` (`79.7%` of all U) | Higher raw user count, **but diluted (`1.14` rel/user)** |
| **Relevant Test Items (`rel >= 4`)** | `111,324` (`mean 2.23`, Oracle `P@10 = 0.2183`) | `175,152` (`mean 1.14`, Oracle `P@10 = 0.1138`) | Most users have only `1` test item in per-user split |
| **Catalog Coverage (`I_H / 63,001`)** | `99.04%` (`62,396` items) | `99.71%` (`62,820` items) | Both cover `~99%` of catalog |
| **Warm-User / Warm-Item (WW)** | `81.61%` (`4.14%` WC, `14.0%` CW) | `99.43%` (`0.57%` WC, `0.0%` CW) | Per-user hides realistic user & item churn |
| **Same-Day Split Boundary Ties** | **`0.0%`** (day-aligned cutoffs) | **`38.79%`** (`74,626` users have `max(Train+Val ts) == min(Test ts)`) | Arbitrary tie-breaking for ~39% of users (`41.5%` at Train/Val) |
| **Global Clock Inversion** | **`0.0%`** (`Train+Val < Test` strictly) | **`99.98%`** (`222,804 / 222,848` test rows precede `max(Train+Val)`) | `12.15%` even precede median `Train+Val` timestamp (`2013-02`) |
| **Cross-User Future Item Leakage** | **`0.0%`** | **`80.50%`** of test interactions hit items reviewed in `Train+Val` **after** `t_test`; **`2.66%`** (`~5,918`) hit items **only** appearing in `Train+Val` after `t_test` | **Severe leakage:** item factors & popularity know future demand |
| **Population Representativeness** | Active 2014 evaluation cohort | Pools churned 2000–2011 users with 2014 users + `9,118` single-day users | Unrealistic non-contemporaneous evaluation target |

**Verdict:** Do **not** use per-user splitting as the primary evaluation protocol. Global temporal splitting (`G1`) yields `~50k` evaluable users (`~111k` positive targets), `99.0%` catalog coverage, and zero future leakage. Per-user chronological splitting may only serve as an optional supplementary sensitivity check, explicitly caveated for its `80.5%` future-item leakage and `38.8%` same-day split ties.

---

## 9. Feedback Semantics and Problem Formulation

### 9.1 Primary vs. Secondary Task Formulation

- **Primary Task — Top-N Recommendation of Unseen Products:** Given historical interactions `< T_cutoff`, rank unseen candidate items `i ∈ I_H \ seen_H(u)` for each user. Evaluated via full-catalog `Precision@K`, `Recall@K`, `NDCG@K`, `MAP@K`, and `Catalog Coverage@K` (`K ∈ {5, 10, 20}`).
- **Secondary Task — Explicit Rating Prediction:** Predict `r_{ui} ∈ [1, 5]` on observed `(u, i)` pairs, evaluated via `RMSE` and `MAE` against `GlobalMean` (`μ`) and `User+Item Bias` (`μ + b_u + b_i`) baselines. Explicit ALS factors must be centered (`r_{ui} - μ - b_u - b_i`) or explicitly compared with bias models; as shown in `notebooks/04_user_explore.ipynb`, uncentered explicit ALS produces unbounded dot products (`> 5.0`) that break Top-N catalog ranking.

### 9.2 Relevance Thresholds and Transforming Explicit Ratings to Implicit Signals

- **Binary Positive Relevance (`rating >= 4.0`):** Captures `80.28%` of all reviews (`4★` `20.54%` + `5★` `59.73%`) and yields `48,856–49,928` evaluable users on `G1` Retrained Test (`mean 2.23` relevant items/user).
- **Alternative Threshold Sensitivity (`G1` Retrained Test):**
  - `rating >= 3.0`: `52,797` Rule-A users (`122,478` items), but treats lukewarm/mixed 3-star reviews (`8.42%`) as positive recommendations.
  - `rating == 5.0`: Drops evaluable Rule-A users by `15.1%` (`49,928 -> 42,392`) and Rule-B users by `18.7%` (`48,856 -> 39,714`), discarding valid `4★` endorsements (`mean 2.03` items/user, Oracle `P@10 = 0.2001`).
  - **Recommendation:** Use **`rating >= 4.0`** as the primary binary relevance threshold for `Precision@K` / `Recall@K`, and optionally verify **graded relevance (`5★ -> 2`, `4★ -> 1`, `<= 3★ -> 0`)** for `NDCG@K` as a sensitivity check.
- **Explicit-to-Implicit Transformation Policy:**
  - **Never treat all interactions as positive:** `11.30%` of reviews are `1★–2★` (`190,864` negative reviews) and `19.72%` are `<= 3★` (`333,121` reviews). Treating a `1★` complaint as positive preference corrupts collaborative filtering.
  - **Positive-Only Implicit Extraction (`rating >= 4.0`):** Filtering training interactions to `rating >= 4.0` retains `97.85%` of `G1` Retrained Test Rule-A users (`48,856 / 49,928` under Rule B) and `99.53%` of all users overall. Confidence weights for Implicit ALS (`implicitPrefs=True`) can map `4★ -> 1.0`, `5★ -> 2.0` (or `r - 3.0`) scaled by `1 + alpha * w_{ui}`, while `1★–3★` reviews are excluded from the positive signal matrix (yet **must still be included in `seen_H(u)` masking** at evaluation/serving time so previously disliked products are never re-recommended!).
- **MNAR & 5-Core Selection Bias Caveats:** Observed reviews are **Missing-Not-At-Random (MNAR)**—users self-select products they chose to purchase and review, inflating observed positivity (`80.3%`) relative to random catalog exposure. Coupled with retrospective 5-core pruning (`12.65%` of metadata items retained), offline precision measures retrieval against *eventually reviewed* positives rather than counterfactual exposure over all `63,001` items; relative model comparisons (`Implicit ALS` vs. `Popularity` vs. `Explicit ALS`) remain valid under a fixed protocol, but absolute scores are conditional on MNAR + 5-core survivorship.

---

## 10. Computational Feasibility Benchmark

Executed via `experiments/electronics/m0_1/scripts/04_compute_benchmark.py` using synthetic `float32` matrices (`N_items = 63,001`, `d ∈ {32, 64}`, `K = 20`, realistic skewed CSR seen-item histories averaging `7.99` masked items/user, `2` warmups + `9` timed reps, with `tracemalloc` measured in an isolated pass outside the timing loop).

**Hardware & Runtime Configuration:** Apple M4 (10 cores), 16 GB RAM, `macOS 27.2.0` (`arm64`), Python `3.11.14`, NumPy `2.2.6`, Apple Accelerate BLAS (default thread settings, `OMP/OPENBLAS/VECLIB` unset).

### 10.1 Measured Batch Performance (`N_items = 63,001`, `K = 20`, `float32`)

| `d` | Batch `B` | Matmul `U@V^T` (ms) | Mask `-inf` (ms) | Partial Top-20 (ms) | Total Batch (ms, med) | Throughput (users/sec) | Score Tile MB | `tracemalloc` Peak MB | Extrap. `25k` U (s) | Extrap. `50k` U (s) | Extrap. `192k` U (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `32` | `64` | `1.05` | `0.02` | `22.76` | `23.87` | `2,681` | `15.4` | `46.2` | `9.3` | `18.6` | `71.8` |
| `32` | `256` | `3.55` | `0.05` | `92.83` | `96.39` | `2,656` | `61.5` | `184.7` | `9.4` | `18.8` | `72.4` |
| **`32`** | **`512`** | **`5.72`** | **`0.07`** | **`184.36`** | **`190.22`** | **`2,692`** | **`123.1`** | **`369.4`** | **`9.3`** | **`18.6`** | **`71.5`** |
| `32` | `1024` | `11.35` | `0.14` | `374.32` | `385.94` | `2,653` | `246.1` | `738.8` | `9.4` | `18.8` | `72.5` |
| `32` | `2048` | `29.21` | `0.45` | `832.91` | `875.34` | `2,340` | `492.2` | `1,477.5` | `10.7` | `21.4` | `82.2` |
| `32` | `4096` | `145.72` | `4.32` | `1,730.13` | `1,869.83` | `2,191` | `984.4` | `2,955.0` | `11.4` | `22.8` | `87.8` |
| `64` | `64` | `1.28` | `0.02` | `25.00` | `26.29` | `2,434` | `15.4` | `46.2` | `10.3` | `20.5` | `79.1` |
| `64` | `256` | `3.27` | `0.04` | `99.70` | `103.35` | `2,477` | `61.5` | `184.7` | `10.1` | `20.2` | `77.7` |
| **`64`** | **`512`** | **`6.10`** | **`0.06`** | **`200.51`** | **`206.60`** | **`2,478`** | **`123.1`** | **`369.4`** | **`10.1`** | **`20.2`** | **`77.6`** |
| `64` | `1024` | `11.69` | `0.10` | `404.78` | `418.47` | `2,447` | `246.1` | `738.8` | `10.2` | `20.4` | `78.6` |
| `64` | `2048` | `28.30` | `0.18` | `833.54` | `869.31` | `2,356` | `492.2` | `1,477.5` | `10.6` | `21.2` | `81.7` |
| `64` | `4096` | `137.49` | `0.79` | `1,811.96` | `1,998.24` | `2,050` | `984.4` | `2,955.0` | `12.2` | `24.4` | `93.9` |

### 10.2 Bottleneck, Partial-Sort, Threading, and Memory Findings

1. **Top-K Extraction—Not Matmul—Is the Bottleneck (`97%` of Time):** At `B = 1024, d = 64`, `U @ V^T` takes only `11.69 ms` (`2.8%`) and CSR masking takes `0.10 ms` (`0.02%`), whereas `np.argpartition` + top-20 sort takes **`404.78 ms` (`96.7%`)**.
2. **Partial `argpartition` vs. Full `argsort`:** On `B = 1024`, `np.argpartition` (`388.3 ms` at `d=32`; `399.0 ms` at `d=64`) is **`8.65×` (`d=32`) and `8.41×` (`d=64`) faster** than full `np.argsort` (`3,360 ms` and `3,357 ms`).
3. **Multithreaded `argpartition` Speedup (`~3.8×`):** Because `np.argpartition` releases Python's GIL, splitting `B = 1024` across `4` `ThreadPoolExecutor` workers cuts top-20 extraction from `374–405 ms` down to **`105.2 ms` (`d=32`) and `107.2 ms` (`d=64`)**, yielding an estimated **`~8,590–8,740` users/sec**—evaluating **`50,000` users in `~5.8s`!**
4. **Memory Footprint & Batch-Size Degradation:** Materializing the full `192,403 × 63,001` `float32` score matrix requires **`45.16 GB`** (infeasible on 16 GB RAM / 7.65 GB Docker VM). Meanwhile, `V` (`63,001 × 64`) is only **`15.38 MB`** and `U` (`192,403 × 64`) is **`46.97 MB`**. At `B = 4096`, `tracemalloc` peaks at `2.95 GB` (`3×` the `984 MB` score tile because `np.argpartition` allocates an `int64` index array + copy), causing memory-bandwidth degradation (`-17%` throughput). Optimal batch size is **`B = 256–512`** (`185–369 MB` peak workspace; `62–123 MB` score tile).
5. **Single-Thread BLAS & Online `B = 1` Latency:** Forcing `VECLIB_MAXIMUM_THREADS=1` slows `1024 × 64` matmul from `11.69 ms` to `24.69 ms` (`2.1×`), negligible relative to `argpartition`. For single-user online serving (`B = 1`), exact scoring + seen-item masking + `argpartition` top-20 takes **`0.280 ms` median (`p95 = 0.612 ms`) at `d=32`** and **`0.234 ms` median (`p95 = 0.470 ms`) at `d=64`**.

![Computational Feasibility Benchmark: Throughput and Per-Stage Latency Breakdown](../../../experiments/electronics/m0_1/plots/05_compute_benchmark.png)

### 10.3 Recommended Computational Strategy

- **Validation During Hyperparameter Selection (`~51k` users):** Export trained Spark ALS factors (`U`, `V`) to NumPy `float32` and evaluate in batches of **`B = 512`** using CSR seen-item masking + `np.argpartition` (with `4` worker threads if running outside Spark). A **12-candidate grid** over `51,086` `Val` users takes **`~240s` single-threaded (~`70s` 4-threaded)**—under 4 minutes total!
- **Final Test Evaluation (`~50k` users, 1–4 models):** Exact full-catalog scoring on `Test` takes **`~20s` single-threaded (`~6s` 4-threaded)** per model—no negative sampling approximations needed.
- **Future Online Serving (`B = 1`):** Remove PySpark from FastAPI entirely; load `U` (`23–47 MB`), `V` (`8–15 MB`), and a compact per-user seen-item CSR/set (`~10–25 MB`) into memory at API startup to serve exact masked Top-N recommendations in **`< 2 ms`** without ANN/FAISS infrastructure.

---

## 11. Recommended Methodological Decisions for M1

| Decision Area | Recommended Specification for M1 | Empirical / Diagnostic Justification |
|---|---|---|
| **1. Split Scheme** | **Global temporal split `G1`**: `Train < 2014-01-01` (`79.8%`), `Val [2014-01-01, 2014-04-01)` (`10.2%`), `Test >= 2014-04-01` (`10.0%`). | Clean calendar quarters; `91.6%`/`94.3%` warm users; `99.0%` catalog coverage; strong Val–Test alignment (`mean 4.295` vs `4.288`); `0%` cross-user leakage vs `80.5%` in per-user split. |
| **2. Tuning vs. Final Protocol** | **Protocol 1 (Primary):** Select model/hyperparameters on `Train -> Val`; **retrain winner on `Train + Val`** and evaluate once on `Test`. **Protocol 2 (Ablation):** Also log `Frozen Train -> Test`. | Retraining recovers `4,881` evaluable Test users (`45.0k -> 49.9k`) and cuts warm-user/cold-item interactions from `9.58%` to `4.14%`, matching production periodic retraining. |
| **3. Deduplication Policy** | Keep all `1,689,188` rows in current 5-core; add deterministic `(user_id, item_id)` latest-timestamp dedup guard in ETL. | `0` duplicates exist in SNAP 5-core (`0.0%` row impact), but explicit dedup prevents future train/val/test leakage on raw/incremental inputs. |
| **4. Primary Task & Feedback** | **Top-N unseen retrieval** over `I_H \ seen_H(u)` using **`rating >= 4.0`** as binary relevance (plus graded NDCG check). Train implicit CF on `rating >= 4.0` only; mask **all** `1..5` seen reviews during eval/serving. | `rating >= 4.0` covers `80.28%` of interactions and preserves `97.9%` of Rule-A users under Rule B; excluding `<= 3★` prevents negative reviews (`19.7%`) from acting as positive preferences. |
| **5. Eligibility & Cold-Start Accounting** | Report ranking metrics on **Rule B (`hist_pos >= 1` & `>= 1` future in-catalog positive)** alongside **Rule A (`hist_total >= 1`)** (`48,856` vs `49,928` users on `G1` retrained Test), and log excluded cold users/items (`5.7%` cold users, `4.1%` cold-item warm-user rows) + full-population popularity fallback score. | Guarantees positive training history for implicit CF while retaining `97.9%` of warm evaluable users; eliminates silent `coldStartStrategy="drop"` blindness. |
| **6. Required Baselines** | **Ranking:** `Random`, `Train-Window MostPopular`, `Recency-Weighted Popularity` (e.g., last 90/180 days), `Item-KNN / Co-visitation` (optional). **Rating RMSE:** `GlobalMean`, `User+Item Bias`. | `10%` of items drive `54.1%` of volume and popularity shifts (`ρ = 0.55` YoY); global `std = 1.186` beats all historical uncentered ALS models (`1.25–2.07`). |
| **7. Scoring Engine** | Batched NumPy `float32` (`B = 512`, `np.argpartition`, CSR seen-item masking) for offline eval; pure NumPy (`B = 1`) for FastAPI serving. | Exact full-catalog scoring in `~6–20s` per model offline and `< 1 ms` online, with `< 400 MB` evaluation memory footprint. |

---

## 12. Open Questions and Limitations

1. **Docker VM Memory Headroom (`7.65 GiB`):** While NumPy evaluation fits comfortably in `< 400 MB`, Spark ALS training in Docker shares `7.65 GiB` with `SPARK_DRIVER_MEMORY=2g` / `SPARK_EXECUTOR_MEMORY=2g` (`docker-compose.yml`). M1 should verify `train_als` + factor export stability inside the container under `2g–4g` JVM memory limits.
2. **Dataset Licensing & Citation Hygiene:** SNAP/UCSD dataset terms of use and academic citation (McAuley et al., 2015) are not yet documented in `README.md` or `data/README.md`. Raw/processed datasets must remain gitignored and excluded from repository distribution.
3. **Cold-Start Evaluation Design:** In `G1` Retrained Test, `5.66%` of users (`3,531` users) and `1.94%` of items (`605` items, `4.14%` warm-user/cold-item interactions) are cold-start. M1 should decide whether to report a composite pipeline metric (blending ALS for warm users + Popularity for cold users across all `62,354` Test users) alongside warm-user collaborative filtering metrics.
4. **Pre-5-Core Dropouts:** Because only the 5-core reviews file (`63,001` items) and full metadata (`498,196` items) are on disk, exact interaction counts of items/users pruned prior to 5-core release cannot be measured directly; conclusions apply strictly to the 5-core regime.

---

## Reproduction Appendix

All M0.1 diagnostic artifacts are stored under the gitignored `experiments/electronics/m0_1/` directory:

| Artifact | Purpose | Command to Reproduce |
|---|---|---|
| `experiments/electronics/m0_1/scripts/01_dataset_integrity_and_duplicates.py` | Raw/processed consistency, schemas, rating stats, timestamps, duplicate analysis, metadata coverage | `uv run python experiments/electronics/m0_1/scripts/01_dataset_integrity_and_duplicates.py` |
| `experiments/electronics/m0_1/scripts/02_activity_and_temporal.py` | User/item quantiles, concentration, correlations, monthly/yearly dynamics, spans, gaps, Plots 1–3 | `uv run python experiments/electronics/m0_1/scripts/02_activity_and_temporal.py` |
| `experiments/electronics/m0_1/scripts/03_split_feasibility.py` | Global splits `G1–G5` (Frozen & Retrained), per-user split leakage audit, eligibility & oracle P@K, Plot 4 | `uv run python experiments/electronics/m0_1/scripts/03_split_feasibility.py` |
| `experiments/electronics/m0_1/scripts/04_compute_benchmark.py` | Synthetic `float32` matmul + CSR masking + `argpartition` vs `argsort` + threaded top-K + memory benchmark, Plot 5 | `uv run python experiments/electronics/m0_1/scripts/04_compute_benchmark.py` |
| `experiments/electronics/m0_1/intermediate/*.{json,csv,parquet}` | Machine-readable diagnostic summaries and anonymized numeric index table (`raw_interactions_indexed.parquet`) | Generated by Scripts 1–4 |
| `experiments/electronics/m0_1/plots/*.png` | Diagnostic visualizations (`01` through `05`) | Generated by Scripts 2–4 |
| Container Spark validation | Verifies `Dockerfile` build, OpenJDK 21, and `SparkSession` reading `interactions.parquet` | `docker compose build && docker compose run --rm --no-deps app python -c "from pyspark.sql import SparkSession; s=SparkSession.builder.master('local[2]').getOrCreate(); print(s.read.parquet('data/processed/interactions.parquet').count()); s.stop()"` |
