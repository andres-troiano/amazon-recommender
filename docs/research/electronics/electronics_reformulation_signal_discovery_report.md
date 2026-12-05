# Amazon Electronics — Problem Reformulation & Predictive Signal Discovery Report

**Date:** 2026-12-04  
**Development Snapshot:** `dev_train_to_val` (Train `< 2014-01-01T00:00:00Z` $\to$ Validation `2014-01-01` to `2014-04-01`)  
**Investigation Namespace:** `experiments/electronics/electronics_reformulation/`  
**Status:** Exploratory investigation complete on Validation; Test (`final_trainval_to_test`) and MovieLens (`movielens_1m`) strictly untouched.

---

## 1. Executive Summary

This bounded investigation tested whether observed positive review activity (`rating >= 4`) in **Amazon Electronics (5-core)** contains sufficiently strong **demand-aware**, **category-structured**, **rating-semantic**, and **temporal** signals to justify reformulating the recommendation problem beyond standard collaborative filtering and the 90-day `Recent Popularity` baseline.

Using frozen predeclared configurations (`declaration_sha256 = f3464668...`), read-guarded Train-only feature construction (`0` blocked Test/MovieLens reads), and exact full-catalog Protocol v1 evaluation on `dev_train_to_val`:

1. **Metadata and taxonomy feasibility (Stage A — positive):** `data/raw/meta_Electronics.json.gz` is available locally (`177.95 MiB`, `498,196` records, `0` parse errors, `0` duplicate ASINs) and covers **100.0%** of both the full 5-core catalog (`63,001 / 63,001`) and the Train catalog (`61,195 / 61,195`; `1,348,000 / 1,348,000` Train interactions). Excluding fields with retrospective leakage risk (`related`, `price`, `salesRank`), static `categories` paths yield two leak-free, 100%-covered partitions with zero unknown categories and zero dead categories: **`L1` (`12` categories)** and **`L2_pooled` (`67` categories)**.
2. **Category-level predictive signal (Stage B1–B2 — positive, requires strong shrinkage):** Raw historical–future category overlap (`72.25%` in `L1`, `39.43%` in `L2_pooled`) is mostly marginal category popularity (`63.38%` and `28.10%` expected under the Validation marginal), leaving a genuine individual excess of **`+8.87 pp` (`L1`)** and **`+11.33 pp` (`L2_pooled`)**. When properly regularized toward the 90-day global category prior (`recent_90d_pos`), individual profiles beat **both** the 90-day global baseline and within-activity-bin shuffled-profile controls:
   - `L2_pooled` (`\kappa = 50`): `user_pos` beats `recent_global` by **`+0.05216` nats** (`95% CI [+0.04976, +0.05475]`) and shuffled controls by **`+0.07799` nats** (`[+0.07549, +0.08073]`), improving `CatNDCG@3` from `0.3742` to `0.3867` (`+0.0125`).
   - Weak shrinkage (`\kappa = 2`) **hurts** log-probability (`-0.3271` nats in `L2_pooled`) because sparse histories assign overconfident probabilities to observed categories.
3. **Non-positive review semantics (Stage B3 — positive at category level, mixed at item level):** Non-positive historical reviews (`rating < 4`, `20.1%` of Train) carry real topical interest signal:
   - Among the **`28,008` mixed-history Rule B users** (`\ge 1` positive and `\ge 1` non-positive Train review), adding non-positive reviews (`user_all` vs `user_pos` at `\kappa = 50`) increases future positive category log-probability by **`+0.00889` nats** (`L1`, `[+0.00797, +0.00978]`) and **`+0.01508` nats** (`L2_pooled`, `[+0.01335, +0.01678]`); `6.67%` of their targets fall in `L2_pooled` categories seen *only* in non-positive reviews.
   - Among the **`1,502` zero-positive Rule A users** (`rule_a \ rule_b`, whose entire Train history is `< 4` stars), `user_all` (`\kappa = 50`) significantly beats `recent_global` (`+0.02345` nats in `L2_pooled`, `[+0.01490, +0.03282]`) and shuffled controls (`+0.03375` nats, `[+0.02512, +0.04319]`).
4. **Minimal category-conditioned popularity item ranking (Stage C — weak / fragile):** Under the multiplicative estimator $s_{ui} = \hat P(c_i \mid u) \frac{D_i}{D_{c_i}}$, moderate shrinkage ($\kappa = 10$) **degrades** Rule B `NDCG@10` by **`-19.0%`** (`0.019286` vs `Recent Popularity` `0.023815`). Only heavy shrinkage (`c2_l2_pos_k50`, `L2_pooled`, positive-only, $\kappa = 50$) produces a statistically nonzero but practically very small gain: **`NDCG@10 = 0.024105` (`+0.000290`, `+1.22%`, `95% CI [+0.000016, +0.000567]`)**, while expanding `Catalog Coverage@10` `20×` (`0.00513` vs `0.00026`) and beating its shuffled control (`0.023061`) by `+0.001044`. The core failure mode is structural: rewriting $s_{ui} = \frac{\hat P(c_i \mid u)}{p_0(c_i)}\frac{D_i}{D}$ reveals that dividing by $D_{c_i}$ multiplies item demand by an undamped category lift spanning up to two orders of magnitude, over-promoting niche-category items ahead of high-demand head items.
5. **Temporal and directional category relationships (Stage D — real but modest incremental value):** `100.0%` of timestamps resolve strictly to UTC midnight (`47.1%` of Train interactions occur in multi-item same-day bags). Same-day co-occurrence lift is `1.77×` (`L1`) / `3.17×` (`L2_pooled`); cross-day recurrence decays smoothly with elapsed time (`1.67×` at `1–7d` to `1.29×` at `>365d` in `L1`). Genuine cross-category associations exist (`TV <-> Home Audio` lift `1.63–1.84×`, `TV <-> Warranties` `~1.5×`, `Car Electronics -> Security` `1.46×`), but directional asymmetries primarily reflect symmetric topical co-interest and secular product-cycle drift rather than strong sequential ordering. On Validation (`L1`), blending a regularized cross-day transition matrix (`w = 0.25`) adds **`+0.01081` nats** over static `all_k10` (`+0.00475` nats over a last-day recency control), `CatNDCG@3 +0.00128`, and slightly reduces mean probability (`-0.00386`).
6. **Global temporal item demand (Stage E — strongest immediate item-level gain):** Replacing the 90-day boxcar with predeclared Train-only estimators yields gains **`3.8×–4.9×` larger** than Stage C's best personalized configuration, across **both** warm and cold users:
   - `recent_30d_pos`: Rule B `NDCG@10 = 0.025234` (**`+0.001419`, `+5.96%`**, `95% CI [+0.001150, +0.001683]`), Cold users `0.029866` (**`+0.002199`, `+7.95%`**).
   - `exp_decay_hl30d_pos` (half-life `30d`): Rule B `NDCG@10 = 0.024928` (**`+0.001113`, `+4.67%`**, `[+0.000932, +0.001299]`), Cold users `0.029237` (**`+0.001570`, `+5.67%`**), AND achieves the strongest aggregate catalog positive volume forecast across all `61,195` items (`Pearson r = 0.9411`, `log1p r = 0.7710`, `Spearman rho = 0.6171`, `99.4%` non-zero coverage vs `46.9%` for 90d and `29.2%` for 30d).

**Bottom-line interpretation:** Category-level user interests (including non-positive feedback) are genuinely informative, **but** a naive popularity-conditioned category-lift reweighting does not exploit them effectively at the item level, whereas better global temporal item demand estimation produces substantially larger item-ranking gains right out of the box. Therefore, the single highest-priority modeling direction is **a demand-first calibrated scorer combining improved multi-scale temporal item demand with a lightly damped category-affinity tilt ($\beta \ll 1$, learned/bounded without undamped $1/D_c$ amplification)** — with an explicit stopping gate against the Stage E standalone temporal demand baseline.

---

## 2. Repository Checkpoint & Scope Preservation

- **Git checkpoint:** `main` at `99a2a3d76ec2019217b29ca8d6720c3e04090b9c` (`feat: add movielens 1m validation pilot`); working tree clean (`git status --porcelain == ""`) both before and after the investigation.
- **Dedicated local namespace:** `experiments/electronics/electronics_reformulation/` (`declarations/`, `scripts/`, `results/`, `plots/`), ignored by git via `.gitignore`.
- **Preservation verification (`scripts/00_preservation.py --verify`):** Recorded and re-verified exact byte sizes and SHA-256 digests of **573 files** across `data/processed/protocol_v1/`, `artifacts/protocol_v1/`, `experiments/electronics/m2b/`, `docs/research/electronics/amazon_electronics_experimental_closure.md`, `data/processed/movielens_1m/`, `artifacts/movielens_1m/`, `docs/research/movielens/m5_1_movielens_pilot_report.md`, `src/`, and `tests/`. Result: **`573 / 573` preserved (`0` missing, `0` added, `0` changed)**.
- **Test-set & MovieLens isolation (`install_read_guard`):** Every analytical script installed a Python `sys.addaudithook` + PyArrow wrapper blocking `final_trainval_to_test/`, `splits/g1/test.parquet`, `movielens_1m/`, and `artifacts/protocol_v1/final_*`. `guard_blocked_count == 0` across all stages (`A, B, C, D, E`); Test was never opened or scored.
- **Predeclared configurations:**
  - `declarations/stage_a_declaration.json` (`sha256 = 07a01ab55fba32d6...`) recorded before running Stage A.
  - `declarations/stages_bcde_declaration.json` (`declaration_sha256 = f3464668f8decac2446aca0e61ba3196ae6a9f41a1e6ac1d65f008af4e31c16f`, file `sha256 = d14c032aa979eb2d...`) created strictly **before** any script accessed `dev_train_to_val/evaluation/` or `splits/g1/val.parquet`.
- **Protocol v1 preservation on `dev_train_to_val`:** Cutoff `2014-01-01T00:00:00Z` (`1388534400`), Train catalog `|I_H| = 61,195`, Train users `|U_H| = 183,414` (`1,348,000` interactions, `1,076,924` positives `>= 4`, `125,846` recent 90d positives), all-rating seen-item masking, Rule B (`49,584` users, `109,884` targets), Rule A (`51,086` users, `114,020` targets, including `1,502` zero-positive-history users), cold cohort (`5,261` users, `23,109` targets), exact full-catalog scoring via `src/evaluation/scoring.py` and `src/evaluation/metrics.py`.

---

## 3. Stage A — Metadata Provenance & Feasibility Audit

### 3.1 Local Availability, Integrity, and Coverage

`data/raw/meta_Electronics.json.gz` is already present locally (no external download required):
- **Size & Hash:** `186,594,679` bytes (`177.95 MiB`), SHA-256 `4d01fff21369dabed5a893861cd0f72359a77971c69181d680a44faa55d91ac8`.
- **Source & Format:** Official UCSD / Stanford SNAP Amazon Product Graph 2014 Electronics metadata (McAuley et al. 2015 / He & McAuley 2016), stored as gzipped line-delimited Python dictionary literals (`ast.literal_eval`).
- **Scan Integrity:** `498,196` lines, `0` parse errors, `0` non-dict records, `0` missing ASINs, `498,196` unique ASINs (**`0` duplicate ASIN rows, `0` conflicting records**).
- **Catalog Coverage:**
  - Full 5-core catalog: **`63,001 / 63,001` (`100.00%`)**.
  - `dev_train_to_val` Train catalog (`|I_H|`): **`61,195 / 61,195` (`100.00%`)**, covering **`1,348,000 / 1,348,000` (`100.00%`)** Train interactions and **`1,076,924 / 1,076,924` (`100.00%`)** Train positives.

### 3.2 Field Availability & Provenance Classification

| Field | Train Items (`n=61,195`) | Train Interaction Weight (`1,348,000`) | Provenance & Temporal Validity Classification | Audit Decision |
|---|---:|---:|---|---|
| Review timestamps, ratings, counts | 100.00% | 100.00% | **Strictly historical interaction-derived** (`< 2014-01-01`) | Allowed |
| `categories` | **100.00%** (61,195) | **100.00%** | **Retrospective with plausible attribute stability** (static taxonomy paths; caveat: post-cutoff Amazon browse-tree edits possible) | **Selected** |
| `title` | 98.14% (60,054) | 97.30% | **Retrospective with plausible attribute stability** (minor title edits possible; unnormalized) | Audited only (not used in pipeline) |
| `description` | 86.10% (52,690) | 75.87% | **Retrospective with plausible attribute stability** (missing for 13.9% items / 24.1% volume) | Audited only |
| `brand` | 46.90% (28,700) | 54.37% | **Retrospective with plausible attribute stability** (`3,457` unnormalized strings; missing for >53% items) | Audited only (too sparse) |
| `related` (`also_viewed`, `also_bought`, `bought_together`, `buy_after_viewing`) | 96.22% (58,880) | — | **Substantial temporal leakage risk** (post-cutoff July 2014 co-view / co-purchase graph) | **Strictly excluded** |
| `price` | 93.51% (57,222) | — | **Substantial temporal leakage risk** (crawl-time price snapshot, post-cutoff inflation/discounting) | **Strictly excluded** |
| `salesRank` | 18.86% (11,542) | — | **Substantial temporal leakage risk** (sparse & reflects crawl-time popularity) | **Strictly excluded** |
| `imUrl` | 99.96% | — | External unversioned URL | **Strictly excluded** |

### 3.3 Category Hierarchy Structure & Multi-Path Ambiguity (Train Catalog)

- **Paths per product:** `59,998` items (`98.04%`) have exactly 1 category path; `1,197` items (`1.96%` of items, `3.76%` of Train interactions) have `2–12` paths (`945` have 2, `160` have 3, `92` have `4–12`).
- **Path depths:** Min depth per item ranges from `2` (`1,306` items, e.g., `["Electronics", "Computers & Accessories"]`) to `3` (`7,089`), `4` (`28,543`), `5` (`19,875`), and `6` (`4,382`).
- **Root node structure:** **`0` Train items lack an `'Electronics'`-rooted path (`100.0%` have at least one path starting with `'Electronics'`)**. However, `906` items have mixed roots across paths, and **`522` items list a non-`Electronics` root as path `0`** (`511` `Cell Phones & Accessories`, `8` `Automotive`, `3` `Clothing, Shoes & Jewelry`).
- **Conflict across multiple paths:** `1,089` items (`1.78%` items, `3.59%` interactions) have differing `L1` nodes across their raw paths; `887` items (`1.45%` items, `2.84%` interactions) have differing `L2` nodes.

---

## 4. Category Partition Design & Coverage

### 4.1 Deterministic Assignment Policy (Train-Only)

To preserve a mutually exclusive, exhaustive partition over all `61,195` historical items without silently dropping any item or user and without peeking at Validation:

1. **Path selection (`electronics_first`):** Select the first category path `p` for which `p[0] == "Electronics"`. This guarantees `100.0%` coverage in `"Electronics"` and avoids leaking `522` items into non-Electronics root buckets. Comparing `electronics_first` vs longest-`Electronics` path shows near-complete invariance: only **`41` items (`0.067%`)** differ at `L1` and **`59` items (`0.096%`)** differ at `L2`.
2. **Coarse granularity (`L1`):** `p[1]` across all items (`12` unique categories, `100%` coverage). Smallest category (`Service & Replacement Plans`) still has `16` items, `442` Train interactions, and `40` Train recent-90d positives.
3. **Medium granularity (`L2_pooled`):** Raw `p[2]` leaves `1,224` items (`28,262` Train interactions) without a depth-2 node (`depth == 2`) and yields `111` raw labels (`29` with `< 20` items, `6` with `0` Train recent-90d positives). Using strictly Train thresholds (**`>= 50` items**, **`>= 200` total Train interactions**, and **`>= 10` Train recent-90d positive interactions**):
   - Retain **`58`** high-support explicit `L1 > L2` labels.
   - Pool depth-2-stopping or sub-threshold items within each `L1` into `<L1> > Other/General` if that residual bucket meets all three thresholds (**`8`** residual buckets retained).
   - Pool any remaining sub-threshold residuals into `Electronics > Other/Low-Support` (**`1`** global residual bucket: `117` items, `1,813` Train interactions, `167` recent-90d positives).
   - **Final `L2_pooled` partition:** **`67` categories**, **`61,195 / 61,195` (`100.0%`)** coverage, `0` unknown items, `0` zero-recent-demand categories, `min_items = 50`, `min_train_total = 552`, `min_train_pos = 463`, `min_train_recent90_pos = 68`.

### 4.2 Train Category Distribution, Temporal Drift, and Limitations

| `L1` Category | Items (`|I_H|`) | Train All Share | Train Pos Share | Train 90d Pos Share | Train Pos Rate | Rule B Val Target Share | Val − Train Pos Drift |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Computers & Accessories` | 26,603 (43.5%) | 47.51% | 47.73% | 52.05% | 80.25% | **52.57%** | **+4.84 pp** |
| `Accessories & Supplies` | 9,025 (14.7%) | 16.04% | 16.09% | 16.48% | 80.16% | **17.36%** | **+1.27 pp** |
| `Camera & Photo` | 12,127 (19.8%) | 16.65% | 17.15% | 14.74% | 82.30% | **14.14%** | **-3.01 pp** |
| `Portable Audio & Video` | 4,451 (7.3%) | 6.83% | 6.39% | 4.66% | 74.72% | **4.51%** | **-1.88 pp** |
| `Television & Video` | 2,669 (4.4%) | 4.77% | 4.55% | 4.61% | 76.12% | 4.29% | -0.26 pp |
| `Car & Vehicle Electronics` | 2,475 (4.0%) | 2.35% | 2.28% | 2.47% | 77.41% | 2.32% | +0.04 pp |
| `Home Audio` | 1,697 (2.8%) | 2.19% | 2.24% | 1.95% | 81.81% | 1.96% | -0.28 pp |
| `GPS & Navigation` | 1,123 (1.8%) | 2.22% | 2.11% | 1.35% | 76.11% | 1.24% | -0.87 pp |
| `eBook Readers & Accessories` | 518 (0.8%) | 0.90% | 0.95% | 0.98% | 83.91% | 0.91% | -0.04 pp |
| `Security & Surveillance` | 381 (0.6%) | 0.35% | 0.32% | 0.42% | **72.17%** | 0.38% | +0.06 pp |
| `Electronics Warranties` | 110 (0.2%) | 0.15% | 0.16% | 0.27% | 83.21% | 0.30% | +0.14 pp |
| `Service & Replacement Plans` | 16 (0.03%) | 0.03% | 0.04% | 0.03% | 85.29% | 0.02% | -0.01 pp |

In `L2_pooled`, recent 90-day demand (`D_c`) ranges from **`21,296`** (`Computers & Accessories > Cables & Accessories`, `7,320` items, `16.92%` of 90d positives) and **`17,318`** (`Accessories & Supplies > Audio & Video Accessories`, `7,166` items, `13.76%`) down to **`68`** (`Car & Vehicle Electronics > Marine Electronics`, `50` items, `0.054%`) — a **`313×` span** in category demand.

**Limitations of the partition:** (i) taxonomy paths come from the retrospective 2014 metadata dump, so minor catalog re-categorizations between Jan 2014 and crawl time cannot be ruled out; (ii) single-path selection hides cross-listed functions for `1.96%` of items; (iii) Amazon's `L2` taxonomy lumps vast heterogeneous subcategories into giant catch-alls (`Cables & Accessories` has `7,320` items) while separating tiny niches (`Boomboxes` `83` items, `Marine Electronics` `50` items).

![Category structure, temporal drift, and historical-future overlap vs marginal expectation](../../../experiments/electronics/electronics_reformulation/plots/fig1_category_structure_and_profiles.png)

---

## 5. Stage B — Category-Level Predictive Signal Analysis

### 5.1 B1 Descriptive Characterization

Across all Train users (`U_H = 183,414`) and Validation Rule B (`n = 49,584`, `109,884` targets):

| Population / Profile | Distinct Cats Mean / Med / P90 | Single-Cat User Share | Max Cat Share Mean | HHI Mean | Entropy (nats) | $\ge 2$-Item Norm. Entropy |
|---|---:|---:|---:|---:|---:|---:|
| `L1`, All `U_H` (all reviews) | 2.86 / 3 / 4 | 13.21% | 0.6245 | 0.5293 | 0.8127 | 0.3380 |
| `L1`, Rule B (all reviews) | 2.77 / 3 / 5 | 18.43% | 0.6443 | 0.5592 | 0.7554 | 0.3241 |
| `L1`, Rule B (pos only) | 2.48 / 2 / 4 | 26.07% | 0.6763 | 0.6051 | 0.6628 | 0.3021 |
| `L2_pooled`, All `U_H` (all reviews) | 4.80 / 4 / 8 | 4.71% | 0.4051 | 0.3223 | 1.3447 | 0.3305 |
| `L2_pooled`, Rule B (all reviews) | 4.75 / 4 / 9 | 8.60% | 0.4346 | 0.3643 | 1.2537 | 0.3178 |
| `L2_pooled`, Rule B (pos only) | 4.09 / 3 / 8 | 14.84% | 0.4834 | 0.4257 | 1.0972 | 0.2955 |

**Historical–future category overlap vs. marginal expectation (Rule B):**
- Under `L1` (all reviews): `72.25%` user-macro (`71.52%` target-weighted) of future positive targets belong to a previously reviewed category (`81.11%` of users have `\ge 1` hit). However, **marginal Validation category popularity alone predicts `63.38%` overlap** given users' seen category counts — meaning **`87.7%` of raw `L1` overlap is non-personalized marginal popularity**, leaving **`+8.87 pp` genuine individual excess** (`+8.78 pp` for positive-only histories).
- Under `L2_pooled` (all reviews): `39.43%` user-macro (`39.54%` target-weighted) vs **`28.10%` marginal expectation**, leaving **`+11.33 pp` excess** (`+10.32 pp` for positive-only). By activity bin, this excess peaks at **`+14.65 pp` (`10–19`)** and **`+13.22 pp` (`20+`)** in `L2_pooled` (`fig1`, Panel B).
- Missing/unknown category impact: **`0.00%`** (`0` items lack an `L1` or `L2_pooled` assignment).

### 5.2 B2 Predictive Controls (Global, Shuffled, & Regularized Individual Profiles)

User category distributions were modeled with Dirichlet-Multinomial shrinkage toward the Train 90-day global positive distribution $p_0(c) = D_c / D$:
$$\hat P(c \mid u) = \frac{n_{uc} + \kappa\, p_0(c)}{n_u + \kappa}, \qquad \kappa \in \{2, 10, 50\}$$
with defensive floor $(1 - 10^{-12})\hat P + 10^{-12}/C$ (never triggered since $D_c \ge 40$). Permutation controls used 3 deterministic fixed-point-free derangement seeds (`101, 202, 303`) within `activity_bin`, preserving recipient true targets. Within-stratum residual activity correlation between recipient and donor `hist_total_count` was `0.578` (`mean_abs_diff = 2.69` reviews, `33.1%` exact count match), reflecting range variation inside `5–9`, `10–19`, and `20+`.

| Granularity | Model / Control (`Rule B`, `n=49,584`) | Macro Prob | Target Prob | Macro LogProb (nats) | Target LogProb | `CatHit@1` | `CatRecall@3` | `CatNDCG@3` | Paired $\Delta$LogProb vs Recent (`95% CI`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`L1` (`12`)** | Hist Global Pos | 0.30783 | 0.30926 | -1.52306 | -1.50711 | 0.6613 | 0.8177 | 0.7353 | -0.01193 |
| | Recent Global 90d | 0.32723 | 0.32838 | -1.51113 | -1.49607 | 0.6613 | 0.8177 | 0.7440 | `0` (reference) |
| | User Pos (`\kappa=2`) | **0.36381** | — | -1.58487 | — | 0.6071 | 0.8017 | 0.7171 | **-0.07374** `[-0.08012, -0.06752]` |
| | User Pos (`\kappa=10`) | 0.34521 | 0.34885 | **-1.46544** | -1.44472 | 0.6695 | 0.8193 | 0.7520 | **+0.04569** `[+0.04236, +0.04889]` |
| | User All (`\kappa=10`) | 0.34669 | **0.35032** | **-1.46160** | **-1.44109** | **0.6705** | **0.8197** | **0.7527** | **+0.04954** `[+0.04602, +0.05302]` |
| | Shuffled Pos (`\kappa=10`, 3 seeds) | 0.32224 | 0.32342 | -1.58511 | -1.56957 | 0.6418 | 0.8046 | 0.7274 | -0.07398 (User vs Shuf: **+0.11968**) |
| | User Pos (`\kappa=50`) | 0.33293 | — | -1.47629 | — | 0.6616 | 0.8181 | 0.7488 | +0.03484 `[+0.03342, +0.03626]` |
| **`L2_pooled` (`67`)** | Hist Global Pos | 0.07204 | 0.07286 | -3.15825 | -3.13593 | 0.2970 | 0.4245 | 0.3742 | -0.03182 |
| | Recent Global 90d | 0.07594 | 0.07665 | -3.12643 | -3.10606 | 0.2970 | 0.4245 | 0.3742 | `0` (reference) |
| | User Pos (`\kappa=2`) | **0.10249** | — | -3.45351 | — | 0.2785 | 0.3671 | 0.3340 | **-0.32708** `[-0.33559, -0.31785]` |
| | User Pos (`\kappa=10`) | 0.08865 | — | -3.11609 | — | **0.3122** | 0.4131 | 0.3756 | +0.01034 `[+0.00551, +0.01558]` |
| | User Pos (`\kappa=50`) | 0.07988 | 0.08091 | **-3.07427** | -3.05221 | 0.3070 | 0.4380 | 0.3867 | **+0.05216** `[+0.04976, +0.05475]` |
| | User All (`\kappa=50`) | 0.08053 | **0.08148** | **-3.06575** | **-3.04551** | 0.3083 | **0.4396** | **0.3884** | **+0.06068** `[+0.05813, +0.06332]` |
| | Shuffled Pos (`\kappa=50`, 3 seeds) | 0.07572 | 0.07640 | -3.15226 | -3.13331 | 0.2901 | 0.4145 | 0.3668 | -0.02583 (User vs Shuf: **+0.07799**) |

Key findings from Stage B2 (mirrored on Rule A, where `L2_pooled` `user_all` at `\kappa=50` achieves `+0.05958` nats over `recent_global` and `+0.09129` nats over shuffled controls):
1. **Temporal shift at global level:** `recent_global` (90d) beats `hist_global` (`+0.0119` nats in `L1`, `+0.0318` nats in `L2_pooled`) due to category drift toward `Computers & Accessories`.
2. **Shrinkage is non-negotiable:** At $\kappa = 2$, linear mean probability appears higher (`0.1025` vs `0.0759`) solely because repeated purchases get sharp probability spikes, while log-probability and `CatNDCG@3` collapse (`-0.327` nats) when a user switches category. Heavy shrinkage ($\kappa = 50$ for 67-category `L2_pooled`, $\kappa = 10$ for 12-category `L1`) flips log-probability and `CatNDCG@3` robustly positive over both `recent_global` (`+0.0125` to `+0.0142` `CatNDCG@3`, CI strictly positive) and shuffled controls (`+0.0780` to `+0.1197` nats).
3. **Strong activity-bin gradient:** In `L2_pooled` ($\kappa = 50$), `user_pos` log-probability gains over `recent_global` scale monotonically from **`+0.0221` nats (`1–2` reviews)** to **`+0.0399` (`3–4`)**, **`+0.0514` (`5–9`)**, **`+0.0807` (`10–19`)**, and **`+0.1227` nats (`20+`)** (`CatNDCG@3` rises `+0.0374` in `20+`, from `0.3980` to `0.4354`).

---

## 6. Stage B3 — Feedback Semantics (Positive vs. Non-Positive Reviews)

In Train, `20.11%` (`271,076 / 1,348,000`) of interactions are non-positive (`rating < 4`). Non-positive rates vary strongly across `L1` categories: highest in `Security & Surveillance` (`27.83%`), `Portable Audio & Video` (`25.28%`), `GPS & Navigation` (`23.89%`), and `Television & Video` (`23.88%`), and lowest in `eBook Readers & Accessories` (`16.09%`) and `Camera & Photo` (`17.70%`).

| Sub-Cohort | Granularity | $\kappa$ | Comparison | Paired $\Delta$LogProb (nats) | 95% Bootstrap CI | Paired $\Delta$Prob |
|---|---|---:|---|---:|---|---:|
| Rule B w/ $\ge 1$ non-pos (`n=28,008`) | `L1` | 10 | `User All` vs `User Pos` | **+0.00680** | `[+0.00444, +0.00906]` | +0.00262 |
| Rule B w/ $\ge 1$ non-pos (`n=28,008`) | `L1` | 50 | `User All` vs `User Pos` | **+0.00889** | `[+0.00797, +0.00978]` | +0.00125 |
| Rule B w/ $\ge 1$ non-pos (`n=28,008`) | `L2_pooled` | 10 | `User All` vs `User Pos` | +0.00222 | `[-0.00141, +0.00589]` | +0.00270 |
| Rule B w/ $\ge 1$ non-pos (`n=28,008`) | `L2_pooled` | 50 | `User All` vs `User Pos` | **+0.01508** | `[+0.01335, +0.01678]` | +0.00115 |
| Rule A zero-positive (`n=1,502`) | `L1` | 50 | `User All` vs `Recent Global` | **+0.01431** | `[+0.00964, +0.01925]` | +0.00441 |
| Rule A zero-positive (`n=1,502`) | `L1` | 50 | `User All` vs `Shuffled` | **+0.01711** | `[+0.01211, +0.02248]` | — |
| Rule A zero-positive (`n=1,502`) | `L2_pooled` | 50 | `User All` vs `Recent Global` | **+0.02345** | `[+0.01490, +0.03282]` | +0.00273 |
| Rule A zero-positive (`n=1,502`) | `L2_pooled` | 50 | `User All` vs `Shuffled` | **+0.03375** | `[+0.02512, +0.04319]` | — |

Among the `28,008` mixed-history Rule B users (`58,343` targets), `52.49%` of future positive targets in `L1` (`21.14%` in `L2_pooled`) fall in categories previously reviewed non-positively, and **`6.76%` (`L1`) / `6.67%` (`L2_pooled`) fall in categories seen *exclusively* in non-positive reviews**. Even for the `1,502` users whose *entire* Train history consists of `< 4`-star reviews, properly shrunk all-review profiles predict the category of their future positive reviews significantly better than both marginal popularity and shuffled profiles (`CatNDCG@3` in `L2_pooled` at `\kappa=50`: `0.3963` vs `0.3934`). Dissatisfaction with a specific device still signals persistent interest in that product category.

![Stage B category prediction performance and non-positive review signal](../../../experiments/electronics/electronics_reformulation/plots/fig2_stage_b_category_prediction.png)

---

## 7. Stage C — Minimal Demand-Aware Personalization Diagnostic

### 7.1 Numerical & Protocol Edge-Case Audit

Before running Validation ranking, we inspected $s_{ui} = \hat P(c_i \mid u) \frac{D_i}{D_{c_i}}$ and implemented an algebraically equivalent exact form (`scripts/ranker.py`):
$$s_{ui} = \frac{D_i}{n_u + \kappa}\left(\frac{n_{uc_i}}{D_{c_i}} + \frac{\kappa}{D}\right), \qquad \text{with } 0/0 \mapsto 0 \text{ when } D_{c_i}=0.$$
**Three edge cases resolved:**
1. **Secondary tie-breaking for $D_i = 0$ (`32,488` items) and equal-score ties:** Columns are ordered by `hist_pop_order` (`(-hist_pos_count[i], item_idx[i])`) so `extract_topk` enforces lexicographic key `(-s_ui, -hist_pos_count[i], item_idx[i])` across all `61,195` items in `float64`.
2. **Exact reproduction of `Recent Popularity`:** When $n_{uc} = 0$ identically (disabled personalization, cold users `user_idx = -1`, or zero-positive Rule A users under `pos_only`), $n_{uc}/D_c \equiv 0.0$ across all categories, eliminating 1-ULP category differences. Verification across Rule A (`51,086` users), Rule B (`49,584` users), and Cold (`5,261` users) confirmed **bit-exact** top-20 lists and **`0.0` maximum metric diff** against canonical `Recent Popularity` (`20261203T222721Z_9a6a3f32`).
3. **Zero dead categories:** All `L1` ($D_c \ge 40$) and `L2_pooled` ($D_c \ge 68$) categories have strictly positive recent demand.

### 7.2 Exact Item-Level Ranking Results (`dev_train_to_val`, Rule B & Rule A)

| Model / Predeclared Config | Rule B `NDCG@5` | Rule B **`NDCG@10`** | Rule B `NDCG@20` | Rule B `P@10` | Rule B `R@10` | `Cov@10` | Paired $\Delta$NDCG@10 vs Recent Pop (`95% CI`) | Rule A `NDCG@10` |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| *Canonical `Random`* | 0.00005 | 0.000076 | 0.00014 | 0.000034 | 0.000177 | 0.99972 | — | 0.00008 |
| *Canonical `ALS Explicit`* | — | 0.000220 | — | 0.000052 | 0.000292 | 0.15191 | — | — |
| *Canonical `ItemKNN`* | 0.00916 | 0.010734 | 0.01247 | 0.003578 | 0.015817 | 0.83286 | — | — |
| *Canonical `ALS Implicit`* | 0.01061 | 0.012814 | 0.01540 | 0.004403 | 0.018988 | 0.03174 | — | — |
| *Canonical `Historical Pop`* | 0.01284 | 0.014683 | 0.02158 | 0.004758 | 0.018934 | 0.00029 | `-0.009132 [-0.01001, -0.00824]` | 0.01467 |
| *Canonical `Hybrid`* | — | 0.021560 | — | 0.007420 | 0.032895 | 0.00098 | — | — |
| *Canonical `Recent Pop (90d)`* | 0.02009 | **0.023815** | 0.02835 | 0.007381 | 0.034482 | 0.00026 | `0` (reference) | 0.02381 |
| `c1_l2_pos_k10` (`L2`, Pos, $\kappa=10$) | 0.01522 | 0.019286 | 0.02396 | 0.006863 | 0.031266 | 0.01020 | `-0.004529 [-0.005151, -0.003881]` | 0.01941 |
| `c2_l2_pos_k50` (`L2`, Pos, $\kappa=50$) | 0.02006 | **0.024105** | 0.02881 | **0.007656** | **0.035805** | **0.00513** | **`+0.000290 [+0.000016, +0.000567]`** | **0.02409** |
| `c3_l2_all_k10` (`L2`, All, $\kappa=10$) | — | 0.019108 | — | 0.006809 | 0.030896 | 0.01044 | `-0.004707 [-0.005376, -0.003986]` | 0.01915 |
| `c4_l2_all_k50` (`L2`, All, $\kappa=50$) | 0.02009 | 0.024039 | **0.02895** | 0.007636 | 0.035609 | 0.00546 | `+0.000224 [-0.000080, +0.000540]` | 0.02401 |
| `c5_l1_pos_k10` (`L1`, Pos, $\kappa=10$) | — | 0.021960 | — | 0.007293 | 0.033434 | 0.00208 | `-0.001855 [-0.002358, -0.001358]` | 0.02201 |
| `c6_l1_all_k10` (`L1`, All, $\kappa=10$) | — | 0.022005 | — | 0.007333 | 0.033526 | 0.00211 | `-0.001809 [-0.002321, -0.001294]` | 0.02199 |
| **Control: `c2` Shuffled (`seed=42`)** | 0.01930 | 0.023061 | 0.02745 | 0.007343 | 0.034276 | 0.00510 | `-0.000754 [-0.001022, -0.000503]` | 0.02308 |

- **Strongest vs. Shuffled control (`c2_l2_pos_k50`):** `0.024105` vs `0.023061` = **`+0.001044`** (`95% CI [+0.000713, +0.001380]` on Rule B; similar on Rule A).
- **Item popularity tiers (`c2_l2_pos_k50` vs `Recent Pop`):** `head` target-level recall rises from `0.1452` (`3,660` targets retrieved) to **`0.1498` (`3,775` targets)**, `mid_tail` recall rises from `0.00000` (`0` targets) to `0.00045` (`21` targets; slot share `1.64%`), and `Catalog Coverage@10` jumps **`19.7×`** (`314` distinct recommended items vs `16`).
- **By user historical activity (`c2_l2_pos_k50` $\Delta$NDCG@10 vs `Recent Pop`):** `1–2`: `+0.000210`; `3–4`: `+0.000775`; `5–9`: `+0.000254`; **`10–19`: `-0.000257`**; **`20+`: `-0.000336`**. Notably, `96.03%` of Rule B users tie, `1.70%` improve, and `2.27%` worsen (with positive mean diff because gains occur on higher-payoff small-target histories).
- **Zero-positive Rule A sub-cohort (`n=1,502`):** Using `all_interactions` (`c3/c4/c6`) actually slightly *underperformed* `Recent Pop` (`-0.00051` at `\kappa=50`, `-0.00305` at `\kappa=10`), showing again that category signal in non-positive reviews did not translate into item-level gains through $s_{ui}$.

### 7.3 Why Stage C Only Barely Helped — Mechanistic Explanation

Although `c2_l2_pos_k50` roughly doubles the NDCG@10 of `Implicit ALS` (`0.0128`) and `ItemKNN` (`0.0107`), its gain over `Recent Popularity` (`+1.22%`) is tiny despite clear Stage B category signal. Rewriting the score reveals why:
$$s_{ui} = \left(\frac{\hat P(c_i \mid u)}{p_0(c_i)}\right) \cdot \frac{D_i}{D}.$$
Stage C multiplies every item's global demand $D_i$ by the **undamped category lift** $\hat P(c_i \mid u) / p_0(c_i)$. In `L2_pooled`, $p_0(c)$ varies by **`313×`** (`0.054%` to `16.92%`). When a user has $n_{uc} = 1$ review in a niche category (`p_0 = 0.001`), even at $\kappa = 50$ ($n_u = 1$), $\hat P(c\mid u)/p_0(c) \approx 20.6\times$ (and at $\kappa = 10$, $\approx 91.8\times$), forcing mediocre-demand items in niche categories ahead of mega-demand blockbusters (`D_i > 200`) in `Cables & Accessories` or `Audio & Video Accessories`. That hurts `20+` users (who have `14.3` distinct L2 categories, `HHI = 0.144`, so many niche categories trigger boosts simultaneously) and turns $\kappa=10$ into a `-19%` collapse (`c1` sends `14.2%` of slots to `mid_tail` items where retrieval probability is tiny).

![Item ranking comparisons and activity-bin differences](../../../experiments/electronics/electronics_reformulation/plots/fig3_stage_c_and_e_item_ranking.png)

---

## 8. Stage D — Temporal & Directional Category Diagnostics

### 8.1 Timestamp Resolution & Same-Day vs. Cross-Day Structure (Train)

- **Timestamp granularity:** **`100.00%`** (`1,348,000 / 1,348,000`) of Train timestamps fall exactly on UTC midnight (`unix_timestamp % 86400 == 0`), reflecting day-level review resolution. No within-day order was invented.
- **Same-day bags (`dt = 0`):** `215,122` user-day bags (`635,168` interactions, **`47.12%`** of Train) contain $\ge 2$ reviews on the exact same UTC date. Treating them strictly as **undirected co-occurrence** yields strong topical clustering: `same-L1` rate **`52.77%`** vs `29.88%` marginal (**`1.77×` lift**); `same-L2_pooled` rate **`23.11%`** vs `7.29%` marginal (**`3.17×` lift**).
- **Cross-day steps (`dt >= 1` day):** `90.32%` of Train users (`165,662 / 183,414`) have $\ge 2$ distinct active UTC dates, producing `744,540` `all -> all` and `599,429` `all -> pos` consecutive day-steps (elapsed gap $\Delta t$: `p25 = 25d`, `median = 90d`, `mean = 221.5d`, `p75 = 265d`, `max = 5,087d`).

### 8.2 Category Recurrence, Cross-Category Lifts & Directional Asymmetry

- **Cross-day recurrence & decay with elapsed time (`L1` / `L2_pooled` `All -> Pos`):**
  - Overall `L1` same-category rate is **`40.29%`** vs `28.34%` marginal expectation (**`1.42×` lift**); `L2_pooled` is **`13.92%`** vs `6.48%` marginal (**`2.15×` lift**).
  - Both decay monotonically with elapsed gap (`fig4`, Panel B):
    - `1–7d` (`11.7%` steps): `L1` `49.83%` (**`1.67×`**), `L2` `19.72%` (**`2.93×`**)
    - `8–30d` (`16.8%` steps): `L1` `45.93%` (**`1.54×`**), `L2` `17.36%` (**`2.61×`**)
    - `31–90d` (`21.7%` steps): `L1` `41.74%` (**`1.41×`**), `L2` `14.13%` (**`2.10×`**)
    - `91–365d` (`31.7%` steps): `L1` `37.29%` (**`1.32×`**), `L2` `11.98%` (**`1.84×`**)
    - `>365d` (`18.1%` steps): `L1` `32.39%` (**`1.29×`**), `L2` `10.17%` (**`1.71×`**)
- **Cross-category lifts (controlling for next-step marginals $P_{\text{next}}(b)$):**
  - `L1` pairs ($\ge 50$ fractional day-steps): `Television & Video -> Home Audio` (`1,460` steps, **`1.84×`**) and reverse (`1,185` steps, **`1.63×`**); `Television & Video <-> Electronics Warranties` (**`1.53×` / `1.51×`**); `Car & Vehicle Electronics -> Security & Surveillance` (**`1.46×`**); `Home Audio -> Car Electronics` (`1.31×`); `Home Audio -> Accessories` (`1.26×`).
  - `L2_pooled` pairs: `eBook Covers <-> eBook Other` (`9.26× / 7.57×`), `Camera Flashes <-> Lighting & Studio` (`7.17× / 6.19×`), `Car Electronics <-> Vehicle Electronics Accessories` (`7.02× / 6.59×`), `Camera Lenses <-> Flashes` (`6.91× / 5.96×`), `Monitors -> Televisions` (`1.65×` vs `1.18×`).
- **Directional asymmetry caution:** The largest `|\log(\text{Lift}(a\to b)/\text{Lift}(b\to a))|` ratios in `L1` (`GPS -> eBook` `1.09` vs `0.82`; `Car -> eBook` `0.69` vs `0.54`) and `L2_pooled` (`Video -> Tablets` `0.64` vs `0.43`) occur mostly on **negative or secular product-era transitions** (reviewers of older 2005–2010 categories later reviewing newer 2011–2013 tablets/e-readers) rather than genuine directional purchasing pipelines. Observed associations are predominantly **symmetric topical clusters** (`TV/Home Audio`, `Camera Lenses/Flashes`, `Car Electronics/Accessories`) and must not be interpreted as causal complementarity or replenishment.

### 8.3 Validation Diagnostic Estimator (`L1`, Rule B `n=49,584`)

| `L1` Estimator (`all_interactions`, `\kappa=10`) | Macro Prob | Macro LogProb (nats) | `CatHit@1` | `CatNDCG@3` | Paired $\Delta$LogProb vs Static (`95% CI`) |
|---|---:|---:|---:|---:|---|
| `recent_global_pos` | 0.32723 | -1.51113 | 0.66130 | 0.74398 | `-0.04954` |
| `static_all_k10` | **0.34669** | -1.46160 | 0.67054 | 0.75269 | `0` (reference) |
| `recency_hl180_all_k10` (180d half-life) | 0.34010 | -1.46422 | 0.66455 | 0.75083 | `-0.00262 [-0.00479, -0.00051]` |
| `pure_transition_only` ($q_{\text{last}} \hat T$) | 0.33126 | -1.47474 | 0.65541 | 0.74811 | `-0.01314` |
| `control_blend_static75_lastday25` | 0.34433 | -1.45553 | 0.67008 | 0.75305 | `+0.00606` |
| **`blend_static75_trans25`** | 0.34283 | **-1.45078** | **0.67163** | **0.75397** | **`+0.01081 [+0.01009, +0.01158]`** |

- **Transition vs. last-day recency control:** Blending the regularized transition matrix beats the matched-weight last-day recency control by **`+0.00475` nats** (`[+0.00429, +0.00525]`, with comparable results on Rule A: `+0.00477` nats).
- **Practical takeaway:** The transition signal is statistically reliable (improving worst-case log-prob calibration), **but** its practical magnitude is modest (`CatNDCG@3` `+0.00128`, `CatHit@1` `+0.00109`, while mean `Prob` drops slightly `-0.00386` due to probability diffusion onto secondary correlated categories). Moreover, uniform 180d exponential recency decay on full history slightly *hurts* category prediction (`-0.00262` nats) because it throws away effective sample size for users whose last review was `>90d` ago (`57.5%` of Rule B users).

![Train cross-day L1 lift matrix and elapsed-gap recurrence decay](../../../experiments/electronics/electronics_reformulation/plots/fig4_stage_d_temporal_transitions.png)

---

## 9. Stage E — Global Temporal Item Demand Diagnostics

Two predeclared Train-only estimators were compared against `recent_90d_pos` (`Recent Popularity`) and `historical_pos`:
1. `recent_30d_pos`: positive reviews in `[cutoff - 30d, cutoff)` (`2013-12-02` to `2013-12-31`).
2. `exp_decay_hl30d_pos`: $\sum_{(u,i,t)\in \text{Train}^+} 2^{-(t_{\text{cut}} - t)/(30\cdot 86400)}$ (pre-justified on Train alone: analytical mean weight age $30/\ln 2 = 43.3\text{d}$ matches the $45\text{d}$ midpoint of the 90d boxcar, and achieved peak Train-internal Q3$\to$Q4 linear correlation $0.8852$).

### 9.1 Aggregate Future Volume Prediction (`|I_H| = 61,195` Items; `137,129` All-User Validation Positives)

| Estimator | Non-Zero Items | Zero-Score Val Vol Share | Pearson $r$ (All / Rule B) | `log1p` Pearson $r$ | Spearman $\rho$ | Top-100 / Top-500 Vol Capture | Within-Tier `log1p` $r$ (`Head` / `Mid` / `Tail`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `historical_popularity` | 60,835 (99.4%) | 0.51% | 0.7191 / 0.7035 | 0.4690 / 0.4589 | 0.2944 | 9.79% / 21.63% | 0.577 / 0.441 / 0.032 |
| `recent_90d_pos` (ref) | 28,707 (46.9%) | 9.29% | 0.9297 / 0.9240 | 0.7473 / 0.7361 | 0.5973 | 12.00% / 26.62% | 0.931 / 0.803 / 0.532 |
| `recent_30d_pos` | 17,861 (29.2%) | 19.63% | 0.9381 / 0.9337 | 0.7061 / 0.7019 | 0.5272 | 12.04% / 26.74% | 0.909 / 0.746 / 0.468 |
| **`exp_decay_hl30d_pos`** | **60,835 (99.4%)** | **0.51%** | **0.9411 / 0.9355** | **0.7710 / 0.7630** | **0.6171** | **12.11% / 26.87%** | **0.935 / 0.819 / 0.556** |

### 9.2 Exact Item-Level Ranking Performance (`Rule B`, `Rule A`, & `Cold Users`)

| Estimator | Rule B `NDCG@10` | Rule B `P@10` / `R@10` | Rule B $\Delta$NDCG@10 vs 90d (`95% CI`) | Rule A `NDCG@10` ($\Delta$ vs 90d) | Cold Users `NDCG@10` ($\Delta$ vs 90d) | `Head` Recall@10 |
|---|---:|---:|---|---|---|---|
| `historical_popularity` | 0.014683 | 0.00476 / 0.01893 | `-0.009132 [-0.01001, -0.00824]` | 0.014671 (`-0.00914`) | 0.022485 (`-0.00518`) | 0.0936 |
| `recent_90d_pos` (ref) | 0.023815 | 0.00738 / 0.03448 | `0` (reference) | 0.023811 (`0`) | 0.027667 (`0`) | 0.1452 |
| **`recent_30d_pos`** | **0.025234** | **0.00825 / 0.03760** | **`+0.001419 [+0.001150, +0.001683]`** | **0.025255 (`+0.00145`)** | **0.029866 (`+0.00220`)** | **0.1623** |
| **`exp_decay_hl30d_pos`** | **0.024928** | **0.00807 / 0.03715** | **`+0.001113 [+0.000932, +0.001299]`** | **0.024918 (`+0.00111`)** | **0.029237 (`+0.00157`)** | **0.1588** |

**Crucial distinction between item ranking and full-catalog demand estimation (`fig5`):**
- **Top-10 ranking favors sharp recency (`recent_30d_pos` `+5.96%`):** Only the top ~16–20 hottest items ever enter Top-10 slots (`Top-10` catalog overlap between `recent_30d_pos` and `recent_90d_pos` is only `0.538` Jaccard). `recent_30d_pos` captures fast December product momentum and beats `recent_90d_pos` in **every single activity bin** (`1–2`: `+0.00172`; `3–4`: `+0.00135`; `5–9`: `+0.00135`; `10–19`: `+0.00094`; `20+`: `+0.00240`) and on **cold users** (`+0.00220`, `+7.95%`).
- **Full-catalog demand scoring favors exponential decay (`exp_decay_hl30d_pos`):** A 30-day hard cutoff zeroes out `70.8%` of catalog items (where **`19.63%`** of future positive volume still happens!), degrading tail correlation (`log1p r = 0.7061`). By contrast, `exp_decay_hl30d_pos` preserves `99.4%` catalog coverage (`0.51%` zero-score leakage), beats `recent_90d_pos` on Top-10 ranking (`+4.67%` across all 5 activity bins and `+5.67%` on cold users), AND dominates aggregate volume prediction across head, mid-tail, AND tail (`log1p r = 0.7710`, `Spearman = 0.6171`). Note also `exp_decay_hl30d_pos` achieves `NDCG@5 = 0.021027` (virtually tied with `recent_30d_pos` `0.021062`).

![Global demand forecasting correlations and within-tier accuracy](../../../experiments/electronics/electronics_reformulation/plots/fig5_stage_e_demand_forecasting.png)

---

## 10. Numerical Checks, Tests, Runtime, and Resource Usage

- **Repository test suite:** `uv run pytest -q` $\to$ **`158 passed, 31 skipped`** in `5.19s` (existing 3 Apple Accelerate BLAS `matmul` warnings in `tests/test_baselines.py`).
- **Diagnostic verification suite (`scripts/test_diagnostics.py`):** `uv run pytest experiments/electronics/electronics_reformulation/scripts/test_diagnostics.py -v` $\to$ **`6 / 6 passed`** in `0.36s`:
  - `test_derangement_within_strata`: zero fixed points, within-stratum invariance, deterministic seeding.
  - `test_ranker_matches_brute_force_with_ties_zero_dc_and_fallback`: bit-exact agreement with Python brute-force `(-s_ui, -hist_pos_count, item_idx)` sorting across equal-$D_i$ ties, $D_i=0$ items, $D_c=0$ categories, cold users, seen-item masking, and `<K` candidate shortfall padding.
  - `test_disabled_personalization_matches_recent_popularity_toy` & `..._real_history`: exact top-20 match vs `recommend_popularity_cohort(..., "recent_popularity")` on both synthetic data and `dev_train_to_val` users.
  - `test_paired_bootstrap_ci` & `test_read_guard_blocks_test_and_movielens`.
- **Stage C runtime invariance check:** Full `Rule A` (`51,086`), `Rule B` (`49,584`), and `Cold` (`5,261`) disabled-personalization runs matched canonical `Recent Popularity` bit-for-bit (`max_metric_diff = 0.0`).

| Script / Stage | Runtime (s) | Peak RSS (MiB) | `guard_blocked_count` | Output Artifact & SHA-256 Prefix |
|---|---:|---:|---:|---|
| `00_preservation.py` | <1.0 | — | — | `preservation_baseline.json` (`ae0175e1...`) / `...verification.json` (`3cd31b20...`) |
| `01_stage_a_audit.py` | 21.89 | 623.6 | 0 | `stage_a_metadata_audit.json` (`bfcb84ad...`) |
| `02_build_category_partitions.py` | 19.95 | — | — | `item_categories_dev.parquet` (`16cb97d7...`), `category_partitions_summary.json` (`cb664566...`) |
| `03_make_declaration.py` | 0.34 | — | — | `stages_bcde_declaration.json` (`d14c032a...`, decl hash `f3464668...`) |
| `04_stage_b_category_signal.py` | 61.68 | 1,844.1 | 0 | `stage_b_category_signal.json` (`f45f5243...`) |
| `05_stage_c_demand_personalization.py` | 88.22 | 2,404.8 | 0 | `stage_c_demand_personalization.json` (`4a94b6ec...`) |
| `06_stage_d_temporal_transitions.py` | 8.69 | 3,760.8 | 0 | `stage_d_temporal_transitions.json` (`767377d6...`) |
| `07_stage_e_temporal_demand.py` | 5.94 | 663.7 | 0 | `stage_e_temporal_demand.json` (`3c34f9f2...`) |
| `08_make_plots.py` | 0.87 | — | — | `plots/fig1...fig5.png` (5 figures) |

---

## 11. Methodological Limitations

1. **Retrospective 5-core filtering bias:** Amazon 5-core ensures every user and catalog item reaches at least 5 reviews across the full 1996–July 2014 span. This introduces look-ahead survivorship: rare items and infrequent reviewers appearing in `dev_train_to_val` are selected conditionally on reaching 5 interactions across the entire archive, artificially inflating continuity compared with a live cold catalog.
2. **Missing exposure, impressions, and purchase logs:** Observed positive review counts measure *voluntary post-consumption review activity*, not unit sales, conversion rate, or unmet demand. Unreviewed purchases and non-exposed items are unobserved; similarly, non-positive reviews confound product quality defects with post-purchase interest.
3. **Extreme user sparsity:** Median historical positive reviews in Rule B is small (`64.6%` of users have `< 10` total interactions), leaving very few degrees of freedom per user (`1–2` reviews in `15.7%` of Rule B) — explaining why $\kappa = 2$ and $\kappa = 10$ severely overfit category proportions.
4. **Metadata temporal uncertainty:** `meta_Electronics.json.gz` is a retrospective 2014 catalog crawl without category change logs. Even though `related`, `price`, and `salesRank` were excluded, Amazon browse-node assignments (`categories`) may reflect post-January-2014 taxonomy reorganizations.
5. **Category assignment & pooling assumptions:** Selecting the first `Electronics`-rooted path discards secondary cross-listings on `1.96%` of items; `L2_pooled` (`67` cats) collapses low-support subcategories and still leaves giant catch-alls (`Cables & Accessories` with `7,320` items), limiting item discrimination within broad buckets.
6. **Residual activity confounding in permutation controls:** Within-bin derangement matched `activity_bin` exactly, but residual within-bin count variation (`corr = 0.578`) means shuffled donors inside `20+` or `5–9` can differ slightly in exact shrinkage weight $n_u / (n_u + \kappa)$. Nevertheless, true user profiles outperformed both the global prior *and* the shuffled baseline cleanly.
7. **Validation-based exploratory nature:** Although configurations were predeclared (`stages_bcde_declaration.json`) and Test was untouched, all Validation results represent single-split exploratory evidence on Q1 2014 (`dev_train_to_val`). Any subsequent Test verification must be run as a pre-registered, frozen single evaluation round.

---

## 12. Prioritized Recommendation for the Next Development Decision

### Primary Direction: **Multi-Scale Temporal Item Demand + Lightly Damped Category-Affinity Re-Ranking (`Demand-First Reformulation`)**

- **Empirical justification:**
  - Stage E proved that sharper temporal demand representation (`recent_30d_pos`, `exp_decay_hl30d_pos`) delivers **`+4.67%` to `+5.96%`** Rule B `NDCG@10` gains (`+5.67%` to `+7.95%` on cold users) and `log1p r = 0.7710` catalog-wide volume prediction without overfitting user noise.
  - Stage B proved that strongly shrunk user category profiles (incorporating **all** historical ratings `1..5`, including non-positive reviews) predict future positive categories significantly above global and shuffled baselines (`+0.0607` nats in `L2_pooled`, `+0.0235` nats even on zero-positive users).
  - Stage C proved why naive multiplicative category lift ($\hat P(c\mid u)/p_0(c)$ to power $\beta = 1$) fails: it gives up to `20–90×` multipliers to low-demand niche categories, destroying head ranking precision (`-19%` at $\kappa=10$).
- **What additional implementation it requires:**
  - Replace the 90-day boxcar base score $D_i$ with a bounded multi-scale temporal demand score $\tilde D_i$ combining fast recency (e.g., `exp_decay` at `hl=14d..30d` or `30d` + `90d` blended count) fitted strictly on Train (e.g., internal Train rolling quarters), preserving full-catalog non-zero support.
  - Combine global temporal demand with a **damped** category-affinity tilt (and optional lightweight `L1` category transition prior), e.g. in log-demand space:
    $$\log s_{ui} = \log(\tilde D_i + \epsilon_D) + \beta \log\!\left(\frac{\hat P_{\text{all}}(c_i \mid u, \kappa)}{p_0(c_i)}\right), \qquad \beta \in [0.05, 0.30], \;\kappa \approx 50,$$
    or an equivalent bounded additive/power-tempered combination (at most 3–4 global scalar parameters, keeping the existing exact `scoring.py` / `metrics.py` evaluator intact). Note $\beta = 0$ reduces identically to the Stage E global temporal demand model, and $\beta = 1$ recovers Stage C (modulo $\epsilon_D$).
- **Stopping / Go–No-Go Criterion:**
  - On `dev_train_to_val`, the demand + damped-category formulation must outperform the **standalone Stage E global temporal demand baseline (`recent_30d_pos` / `exp_decay_hl30d_pos`)** by a practically meaningful margin (**$\ge +2.0\%$ relative Rule B `NDCG@10` gain** with 95% paired bootstrap CI strictly above zero AND clear gain over its within-bin shuffled control).
  - If adding damped category personalization fails to clear that bar on top of improved global temporal demand, **stop personalization modeling on Amazon Electronics 5-core** and promote the standalone **temporal item demand estimator** as the sole non-trivial reformulation for the final Test verification round.

### Optional Secondary Direction: **Pure Global Multi-Scale Temporal Demand Modeling (No Personalization)**

- **Empirical justification:** If simplicity and cold-start robustness are prioritized, Stage E already shows that pure temporal demand engineering (`recent_30d_pos`, `exp_decay_hl30d_pos`) achieves higher Rule B `NDCG@10` (`0.02523` / `0.02493`) than every personalized collaborative filter (`ALS`, `ItemKNN`, `Hybrid`) AND every Stage C configuration (`0.02411`), while improving cold-user ranking by `+5.7%` to `+8.0%`.
- **What additional implementation it requires:** A minimal Train-only multi-horizon demand study (combining 2–3 Train-only exponential decay half-lives, e.g. `14d` + `30d` + `90d`, or item review velocity trend) evaluated once on `dev_train_to_val`.
- **Stopping Criterion:** If a two-component temporal decay/velocity model fails to outperform standalone `recent_30d_pos` / `exp_decay_hl30d_pos` meaningfully on `dev_train_to_val` (both on Rule B `NDCG@10` and `log1p` volume `r`), adopt `exp_decay_hl30d_pos` (or `recent_30d_pos`) directly without extra temporal machinery.
