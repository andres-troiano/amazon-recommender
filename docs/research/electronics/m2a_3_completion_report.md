# M2a.3 Completion Report — Neighborhood-Based Collaborative Filtering and Temporal ItemKNN

> **Historical report.** Milestone scientific report from the experimental sequence. This document preserves the scientific record of a completed milestone. Some model selections or protocol interpretations were later superseded; see the Electronics and MovieLens final closures for the current consolidated conclusions.


Benchmark id `M2A3_20261204T045505Z_42263ea1` · snapshot `dev_train_to_val` (Validation only) · declaration sha256 `56ad2b4a914dc1e4e229dc9ccdd4518be38e0d859a1ca69bad0a8d9326924a09`

> **Scope.** Exactly four conventional and two temporal ItemKNN configurations, one shuffled-history diagnostic, Validation only. No Final/Test data was loaded or scored (the Final/Test directory was only `stat`-checked: 15 files, unchanged). No ALS tuning, no extra similarity families, neighborhood sizes, shrinkage values, half-lives or decay functions, no hybrid reranking, no dataset changes, no automatic commit.
>
> **Repository state during the runs (honest disclosure).** `git HEAD = f368b6038a3d0d685edd2274e256aa8ad955e0e7` (`feat: allow explicit ALS configs and non-default maxIter ids`); the working tree was **dirty** for the whole study: ` M pyproject.toml`, ` M uv.lock`, and untracked `src/models/itemknn.py`, `src/evaluation/itemknn_benchmark.py`, `tests/test_itemknn.py`. The same status was recorded in the declaration before any run and is unchanged at the end. File sha256: `itemknn.py` `b7c4382bd3b36f6301e03b453c45f95b5c3a7bde7b9c4357c9cfcd3304682c0e`, `itemknn_benchmark.py` `561b46e13b20a3b6c04e2fc420981a33e78edcf3c8b5e5176e7481ebb8f7ec29`, `test_itemknn.py` `c0d94e4f3218c67bcb30eb5299d10baa7ea1366c15ce06495927c78065dfe7d9`. The tracked diff (scipy dependency only, 4 inserted lines) is `experiments/electronics/m2a_3/results/shared_code_diff.patch`.
>
> **M2a.2 report corrections (wording only, no number changed).** (1) The weighted user/item norm-square ratio near 1.0 at alpha 40 belongs to run 2 (regParam 3, ratio 1.02; also run 7, 1.01), not run 3. (2) The 1,502 Rule A users without implicit factors are warm users with no positive history (`hist_pos_count = 0`, `hist_total_count ≥ 1`), not cold users. Original preserved in `experiments/electronics/m2a_3/pre_m2a3_corrections/`. Preservation check: of 348 hashed artifacts only `docs/research/electronics/m2a_2_completion_report.md` changed; Final/Test unchanged; new files only added.

## 1. Executive Summary

- **Negative result for ItemKNN as a stand-alone recommender.** The best of the six configurations, `itemknn_L200_g10_hl365` (run `20261204T045842Z_48ec1b4d`), reaches Rule B NDCG@10 **0.010734**. That is **16.2 % below the preferred ALS (0.012814), 26.9 % below Historical Popularity (0.014683) and 54.9 % below Recent Popularity (0.023815)**. Paired bootstrap (exploratory): −0.00208 per user vs ALS (95 % CI [−0.00280, −0.00141]); −0.01308 vs Recent Popularity ([−0.01419, −0.01207]).
- **The signal is real and personalized.** Shuffling complete positive histories among Rule B users of the same activity bin cuts NDCG@10 from 0.010734 to 0.001672 (difference +0.00906, CI [+0.00845, +0.00974]); candidate-generation recall falls from 14.2 % to 7.6 %. The neighborhood graph really encodes item-to-item collaborative structure; it is simply a weaker ranker than popularity on this dataset.
- **Shrinkage is decisive; neighborhood size is not.** Plain cosine (γ=0) scores 0.0033–0.0035 because 93 % of co-occurring item pairs have a single supporting user, so rare pairs get similarity near 1. Adding γ=10 triples NDCG@10 (0.0101–0.0103). Going from L=50 to L=200 doubles candidate-generation recall (7.3 %→14.2 %) but raises NDCG@10 by only 2.1 %.
- **Temporal weighting helps modestly at 365 days and does not help at 90 days.** On the exact anchor graph, half-life 365 d: +0.000424 (+4.1 %; CI [+0.000239, +0.000631]); half-life 90 d: −0.000123 (CI [−0.000449, +0.000220], includes 0). Gains concentrate among users whose last positive was recent (≤30 d: +9.8 %) and among heavier users.
- **Where ItemKNN is different from the baselines.** It is the only evaluated model that retrieves any tail target and it has the best mid-tail recall (target recall@10 head/mid-tail/tail: ItemKNN 0.043/0.0113/0.0040; ALS 0.077/0.0050/0.0000; Recent Popularity 0.145/0/0), it beats ALS for users with ≥10 historical interactions, and 1,365 of its 1,774 top-10 hits are not in Recent Popularity's top-10 (1,032 of 1,774 for ALS). That complementarity, not its stand-alone score, is the argument for M2a.4.
- Fallback is a non-issue: 99.88 % of top-10 slots are collaborative; only 26 users (0.052 %) have no positive-score candidate.
- Cost is small: the whole conventional grid takes ~76 s on a laptop (peak RSS 2.1 GB); sparse co-occurrence needed 139 MB versus ~30 GB dense, so no blockwise product was necessary.

## 2. Declared Experimental Design

Declared and hashed before any model run (`experiments/electronics/m2a_3/design_declaration.json`, 2026-12-04T04:55:05Z); every stage re-verifies the hash.

| Item | Declaration |
|---|---|
| Feedback | binary positives (rating ≥ 4), history only; X sparse binary user × item, snapshot-aligned canonical indices |
| Co-occurrence | C = XᵀX exact int64 |
| Similarity | s(i,j) = C_ij/√(C_ii·C_jj) · C_ij/(C_ij+γ); off-diagonal, C_ij > 0 only |
| Neighbors | top-L per source item by (similarity desc, item index asc); truncated graph asymmetric; orientation source → neighbor |
| Score | score(u,i) = Σ_{j ∈ positive_history(u)} w(u,j) · s(j→i); w = 1 (conventional) |
| Stage A (4 configs) | (L,γ) ∈ {(50,0),(50,10),(200,0),(200,10)}; select by full-precision Rule B NDCG@10, tie → lower L → declared order; anchor frozen in `stage_b_anchor.json` before Stage B |
| Stage B (2 configs) | exactly the anchor graph (sha256-verified); w(u,j) = 2^(−(cutoff−t)/h), h ∈ {90, 365} days; no temporal weighting inside co-occurrences |
| Personalization | one shuffled-history control (best of six, seed 42): complete positive histories (with timestamps) permuted within total-activity bins, per-bin derangement (`SeedSequence(42).spawn`), zero fixed points; recipient identity/seen mask, graph, candidate universe, targets, fallback fixed |
| Bootstrap | 2,000 paired Rule B user replicates, seed 20261206, percentile 95 %: best vs Recent Popularity, best vs ALS, best vs shuffled; supplementary temporal vs anchor. Exploratory, post-selection |
| Feasibility decision | dense item-item matrix 30.0 GB; sparse upper bound 12.8 M entries, estimated peak 0.92 GB < 4 GiB budget → full sparse product, no blockwise computation |

Software: Python 3.11.14, NumPy 2.2.6, SciPy 1.17.1 (added as a direct dependency `scipy>=1.17.1,<1.19`; lock changed by 3 lines, version unchanged), pandas 2.3.3, pyarrow 21.0.0, MLflow 3.4.0, macOS arm64.

Rule B NDCG@10 references used (full precision, equal to the task values at 12 decimals): Recent Popularity 0.023814912791, Historical Popularity 0.014682804477, preferred ALS `als_implicit_r64_reg0.05_a40` 0.012813747025.

## 3. Implemented ItemKNN Algorithm and Recommendation Semantics

Code: `src/models/itemknn.py` (model, no Spark), `src/evaluation/itemknn_benchmark.py` (evaluation, diagnostics, verification, run writing), `tests/test_itemknn.py`.

1. `load_positive_history` → CSR with timestamps (leakage guard: all timestamps < cutoff). `cooccurrence_counts` computes XᵀX in int64 after a size estimate; it raises a `MemoryError` that names blockwise multiplication if the estimate exceeded the budget (it did not).
2. `similarity_edges` computes float64 similarities on off-diagonal positive-support pairs only (zero-support items have no neighbors; no division by zero). `build_neighbor_graph` keeps the top-L per source with `np.lexsort((cols, −sims, rows))`; rows are stored in rank order so `truncate(50)` of the Top-200 graph is an exact prefix. The graph is saved once (`neighbor_graph.npz` + manifest with sha256 and a content fingerprint) and re-verified on load.
3. Scoring: `score = W @ S` with W = user × item weights (1, or 2^(−age/h)) and S = source × neighbor. No dense matrix is formed. Users are processed in batches of 1,024.
4. Recommendation: exclude all seen items (all ratings); rank strictly positive scores by (score desc, item asc); fill any shortfall with Historical Popularity over eligible not-yet-recommended items; users without positive history get Historical Popularity; pad only if fewer than K eligible items exist (never occurred). Rule A Top-20 is generated once and Rule B derived with `select_cohort`; cold users are evaluated by reusing the Historical Popularity reference after verifying equivalence (all cold slots are no-history fallback; max metric difference 0.0).
5. Slot sources are distinguished: `collaborative`, `fallback: fewer than K positive-score candidates` (shortfall), `fallback: no positive history`, padding. This replaces the "missing latent factors" wording of the ALS reports (factor-coverage fields stay empty for ItemKNN).
6. The evaluation contract is unchanged: full 61,195-item catalog, all-rating seen mask, common relevance sets, Rule B primary (49,584 users, 109,884 targets), Rule A secondary (51,086 users, 114,020 targets). Candidate-generation recall uses the full relevance sets; targets outside the candidate set are never dropped.

## 4. Results for All Six Configurations

Rule B (primary); runs under `artifacts/protocol_v1/runs/dev_train_to_val/itemknn/<run_id>`, MLflow experiment `protocol_v1_benchmark`, model family `itemknn`.

| # | Config | Run id | P@10 | R@10 | NDCG@5 | NDCG@10 | NDCG@20 | Cov@10 |
|---|---|---|---|---|---|---|---|---|
| 1 | `itemknn_L50_g0` | `20261204T045642Z_a3d61ea7` | 0.001067 | 0.004712 | 0.002741 | 0.003340 | 0.003996 | 0.8378 |
| 2 | `itemknn_L50_g10` | `20261204T045649Z_c7f2a093` | 0.003429 | 0.014853 | 0.008337 | 0.010095 | 0.012103 | 0.8135 |
| 3 | `itemknn_L200_g0` | `20261204T045714Z_3fd3f641` | 0.001127 | 0.004994 | 0.002832 | 0.003482 | 0.004127 | 0.8458 |
| 4 | `itemknn_L200_g10` (anchor) | `20261204T045738Z_490d17cc` | 0.003513 | 0.015209 | 0.008464 | 0.010310 | 0.012452 | 0.8144 |
| 5 | `itemknn_L200_g10_hl90` | `20261204T045815Z_0537a181` | 0.003338 | 0.014880 | 0.008485 | 0.010187 | 0.012104 | 0.8602 |
| 6 | `itemknn_L200_g10_hl365` (**best**) | `20261204T045842Z_48ec1b4d` | 0.003578 | 0.015817 | 0.008873 | **0.010734** | 0.012907 | 0.8329 |

(P/R/NDCG at K=5 and 20 for all runs: `experiments/electronics/m2a_3/tables/m2a3_tables.md`, T1.) MLflow run ids: 122a4f9a…, 06db61d2…, 5acfb05e…, f922859b…, 19187a0b…, ae0b1d39… (full ids in `results/stage_A.json`, `stage_B.json`).

Rule A (secondary) NDCG@10: 0.003662, 0.010218, 0.003800, 0.010426, 0.010307, 0.010838 — the same ordering. Reference Rule A: Recent Pop 0.023811, Historical Pop 0.014671, ALS 0.012857.

Stage A selection: winner run 4 `itemknn_L200_g10` (0.010309665376761661), no exact tie; frozen before Stage B at `experiments/electronics/m2a_3/stage_b_anchor.json` (graph sha256 `e87c5c27…f8f7`, fingerprint `6192001c2603741e8ed358b6b7d27be5944f704c088a9d9d0f646f29cfe6f2e4`). Best of all six: run 6, no tie.

**Attempts, failures, skips:** 6 of 6 runs succeeded; no run was skipped, retried or discarded; no unexplained runtime warnings (0 per run). The analysis step was run once successfully. (During development, before the declaration was executed, a few unit-test expectations were corrected; no model run was affected.)

## 5. Comparison with Canonical ALS and Popularity Baselines

| Model | NDCG@10 | vs Recent Pop | vs Historical Pop | vs ALS |
|---|---|---|---|---|
| Random | 0.000076 | | | |
| Recent Popularity | 0.023815 | — | | |
| Historical Popularity | 0.014683 | | — | |
| Preferred Implicit ALS | 0.012814 | −46.2 % | −12.7 % | — |
| ItemKNN best (L200, γ10, h365) | 0.010734 | −54.9 % | −26.9 % | −16.2 % |
| ItemKNN anchor (L200, γ10) | 0.010310 | −56.7 % | −29.8 % | −19.5 % |

Per-user paired bootstrap (2,000 replicates, seed 20261206, Rule B users; **exploratory, post-selection Validation comparisons**):

| Comparison | Mean per-user ΔNDCG@10 | 95 % CI | Users better / worse / tied |
|---|---|---|---|
| best ItemKNN − Recent Popularity | −0.013081 | [−0.014188, −0.012070] | 2.69 % / 6.65 % / 90.66 % |
| best ItemKNN − preferred ALS | −0.002080 | [−0.002796, −0.001406] | 2.40 % / 3.26 % / 94.34 % |
| best ItemKNN − shuffled-history control | +0.009062 | [+0.008454, +0.009737] | 3.30 % / 0.58 % / 96.12 % |

NDCG@10 by total-activity segment (Rule B; users 7,805 / 14,517 / 17,102 / 6,914 / 3,246):

| Model | 1–2 | 3–4 | 5–9 | 10–19 | 20+ |
|---|---|---|---|---|---|
| ItemKNN best | 0.009488 | 0.009993 | 0.010772 | 0.013466 | 0.011025 |
| ItemKNN anchor | 0.009476 | 0.009646 | 0.010514 | 0.012373 | 0.009812 |
| Preferred ALS | 0.013271 | 0.014017 | 0.012449 | 0.011901 | 0.010198 |
| Recent Popularity | 0.026753 | 0.023141 | 0.023887 | 0.022794 | 0.021558 |
| Historical Popularity | 0.020173 | 0.013184 | 0.014172 | 0.014483 | 0.011302 |

ItemKNN trails ALS for users with fewer than 10 interactions but leads it for the 10–19 and 20+ segments (0.0135 vs 0.0119; 0.0110 vs 0.0102). Recent Popularity leads every segment. (Plot: `plots/m2a3_segments.png`.)

Head / mid-tail / tail, target-level recall@10 and share of top-10 slots (Rule B; targets 25,201 / 46,926 / 37,757; catalog items 611 / 11,628 / 48,956):

| Model | Head | Mid-tail | Tail |
|---|---|---|---|
| ItemKNN best | 0.0434 / 28.1 % | 0.0113 / 25.4 % | 0.0040 / 46.5 % |
| Preferred ALS | 0.0773 / 90.1 % | 0.0050 / 9.9 % | 0.0000 / 0.0 % |
| Recent Popularity | 0.1452 / 100 % | 0 / 0 % | 0 / 0 % |
| Historical Popularity | 0.0936 / 100 % | 0 / 0 % | 0 / 0 % |

Coverage@10: ItemKNN 0.833 (anchor 0.814), ALS 0.032, popularity ≈ 0.0003, Random 0.9997. ItemKNN hands out many tail slots (46.5 %) but at low precision (151 tail hits among 230,791 tail slots at K=10 ≈ 0.07 %); its total top-10 hits (1,774) are about half of Recent Popularity's (3,660) and fewer than ALS's (2,183), even though ItemKNN spreads its slots over a much broader part of the catalog.

## 6. Candidate-Generation and Fallback Diagnostics

For the best model (Rule B; other configurations in T7–T9 of the tables file):

- Positive-score unseen candidates per user: p05/p50/p95 = 152/606/2,705 (L=200); 50/190/786 for L=50 graphs.
- No collaborative candidate: 0.052 % of users (26); fewer than 5/10/20 candidates: 0.105 % / 0.202 % / 0.571 %. By segment, the 1–2 segment has 0.28 % without candidates and 1.06 % with fewer than 10; segments with ≥5 interactions are essentially 0 %.
- Slots at K=5/10/20: collaborative 99.93 % / 99.88 % / 99.74 %; shortfall fallback 181 / 593 / 2,573 slots; no-history fallback 0 in Rule B (Rule A contains the 1,502 warm no-positive-history users → 15,020 fallback slots at K=10); padding 0.
- Retrieved targets at K=10: 1,774 total, 1,769 from collaborative slots, 5 from shortfall fallback (0.3 %). Fallback never contributes materially.
- **Candidate-generation recall** (share of all relevant targets that appear among positive-score unseen candidates): 14.19 % overall (L=200, γ=10; identical for all three γ=10, L=200 variants since the graph is shared); users with at least one relevant candidate 22.9 %. By segment: 5.7 % (1–2), 9.6 %, 14.3 %, 21.7 %, 35.7 % (20+). By tier: head 33.7 %, mid-tail 10.9 %, tail 5.2 %.
- Ceiling effect: 86 % of relevant targets are never even candidates, so ranking cannot recover them. Collaborative-only recall@N grows slowly with depth (see §12 / T15): 1.6 % at N=10, 7.3 % at N=200.
- Candidate-generation recall by configuration: 3.8 % (L50 γ0), 7.2 % (L50 γ10), 9.5 % (L200 γ0), 14.2 % (L200 γ10).

Graph statistics (T10): the co-occurrence matrix has 11.48 M off-diagonal non-zeros (density 0.31 % of cells; 139 MB CSR vs 30 GB dense); 93.3 % of pairs have support 1 (p99 = 3, max 514); 60,797 of 61,195 items have at least one neighbor (360 items have no positive history; 38 others have no co-occurring item); L=50 graph: 2.47 M edges, 30.2 MB, 37,166 items at the cap; L=200 graph: 5.74 M edges, 69.4 MB, 13,772 items at the cap. 22.7–30.4 % of stored edges (depending on the graph) have no reverse edge (asymmetry from truncation).

## 7. Shrinkage and Neighborhood-Size Effects

| (L, γ) | NDCG@10 | candidate-gen. recall | Cov@10 |
|---|---|---|---|
| (50, 0) | 0.003340 | 3.8 % | 0.838 |
| (50, 10) | 0.010095 | 7.2 % | 0.814 |
| (200, 0) | 0.003482 | 9.5 % | 0.846 |
| (200, 10) | 0.010310 | 14.2 % | 0.814 |

- **γ: ×3.0 at L=50, ×2.96 at L=200.** Without shrinkage, 96 % of retained edges have support 1 and rank above well-supported edges because cosine is high for pairs of rare items; the model recommends spurious rare neighbors, and its candidate recall is half of the shrunk version. γ=10 lifts retained-edge support only modestly (support-1 share 92–93 %), yet changes top ranks enough to triple NDCG. Only one nonzero γ was allowed, so the shape between 0 and 10 and beyond is unknown; this is a limit of the declared design, not a finding.
- **L:** +4.3 % at γ=0 and +2.1 % at γ=10 in NDCG@10 while candidate recall increases 1.9× (γ=10). The additional neighbors reach new relevant items but rank them below the top 10, i.e. L mainly widens retrieval depth.
- Plots: `plots/m2a3_shrinkage_neighbourhood.png`, `plots/m2a3_ndcg10_configs.png`.

## 8. Temporal Weighting Results

Same graph as the anchor (sha256 and fingerprint verified); only history aggregation differs.

| Config | NDCG@10 | Δ vs anchor | 95 % CI (exploratory) | Users better / worse | Cov@10 | Shared top-10 items with anchor |
|---|---|---|---|---|---|---|
| anchor (no decay) | 0.010310 | | | | 0.8144 | |
| h = 90 d | 0.010187 | −0.000123 (−1.2 %) | [−0.000449, +0.000220] | 1.14 % / 1.04 % | 0.8602 | 6.19 |
| h = 365 d | 0.010734 | +0.000424 (+4.1 %) | [+0.000239, +0.000631] | 0.91 % / 0.59 % | 0.8329 | 7.73 |

- **h = 365 d** improves every activity segment (Δ: +0.000012, +0.000347, +0.000258, +0.001093, +0.001213 for 1–2 … 20+) and every recency stratum; net gains are largest for users whose last positive was ≤ 30 days before the cutoff (0.014516 → 0.015933, +9.8 %, 1.75 % better vs 0.72 % worse) and decay to ≈ +1 % for users whose last positive is > 365 days old (0.004302 → 0.004356). Top-10 hits by tier: head 1,084 → 1,094, mid-tail 522 → 529, tail 136 → 151 (gained 95/44/28, lost 85/37/13).
- **h = 90 d** changes more lists (28 % identical vs 37 %) but gives mixed results: gains for ≤30-day users (+0.000699) and the 20+ segment (+0.001627), losses elsewhere; head hits 1,084 → 1,000. A short half-life discards too much of the user's history. Its Coverage@10 increase (0.860) reflects less repetitive, more individual lists, not better accuracy.
- Stated carefully: these results show that exponentially weighting the user's own positives by age helps a bit at one long half-life; they do **not** show that gains arise from global demand shifts (the temporal weights act only inside the user's own history, and the recency strata above are descriptive, not predeclared). Only two half-lives were tested, so there is no estimate of an optimum. Both differences are tiny in absolute terms (98–99 % of users are tied), and the 365 d CI excludes zero but is a post-selection, single-split interval.

## 9. Personalization Ablation

Best model (h = 365 d), Rule B, seed 42, donor histories (items and timestamps) permuted within the five activity bins (per-bin derangements, 0 fixed points; bins 7,805/14,517/17,102/6,914/3,246). Verified for all 49,584 users: recipient identity preserved, donor in same bin and non-empty, no recommended item in the recipient's seen mask, donor map a permutation of the cohort (`results/shuffle_invariants_full_check.json`); 500-user independent recomputation: 500 exact list matches.

| Quantity | Original | Shuffled |
|---|---|---|
| NDCG@10 / NDCG@5 / NDCG@20 | 0.010734 / 0.008873 / 0.012907 | 0.001672 / 0.001081 / 0.002521 |
| Precision@10 / Recall@10 | 0.003578 / 0.015817 | 0.000674 / 0.003066 |
| Coverage@10 | 0.833 | 0.905 |
| Candidate-generation target recall | 14.19 % | 7.62 % |
| Users with ≥1 relevant candidate | 22.91 % | 13.70 % |
| Median candidates / user | 606 | 610 |
| Users with < 10 candidates | 0.202 % | 0.202 % |
| Collaborative slot share @10 | 99.880 % | 99.881 % |
| Hits@10 (total / from collaborative slots) | 1,774 / 1,769 | 334 / 331 |
| Mean shared items in top-10 (original vs shuffled) | 0.11 | |

Per segment (original → shuffled NDCG@10): 1–2 0.0095 → 0.0016; 3–4 0.0100 → 0.0012; 5–9 0.0108 → 0.0018; 10–19 0.0135 → 0.0020; 20+ 0.0110 → 0.0022; every segment drops by 80–88 %. Target recall@10 by tier: head 0.0434 → 0.0125, mid-tail 0.0113 → 0.0003, tail 0.0040 → 0.0001. Candidate-generation recall by tier: head 33.7 → 24.0 %, mid-tail 10.9 → 3.7 %, tail 5.2 → 1.6 %.

Interpretation: the model is strongly dependent on the user's own history, particularly for mid-tail and tail items (≥ 97 % loss); the residual head-item accuracy and shuffled NDCG above Random (0.001672 vs 0.000076) are consistent with a non-personalized popularity/centrality component of the graph (popular items are neighbors of many items), but this is a diagnostic of user-history alignment, not a formal permutation test. Fallback usage is unchanged by construction, which confirms the collapse is not a fallback artifact. Plot: `plots/m2a3_personalization_bootstrap.png`.

## 10. Numerical Verification, Regression Tests and Costs

**Verification**

- 24 new tests (`tests/test_itemknn.py`; 21 functions, 4 parametrized dense-reference fixtures): hand-computed co-occurrence, cosine and shrinkage; zero-support items; self-similarity exclusion; positives-only; memory budget; deterministic truncation, orientation, asymmetry; temporal weights and cutoff; sparse aggregation against a dense reference; all-rating seen masking, popularity fill, no-history fallback, padding; full denominators; recommendation identity and cohort alignment; shuffled-history invariants and derangement edge cases; graph round trip and tamper detection; tie rule; size estimate.
- Regression suite: host `uv run pytest -q` **132 passed, 22 skipped** (baseline 108/22 + 24 new; 3 pre-existing numerical warnings in `tests/test_baselines.py`, unrelated); Docker `python -m pytest -q` **154 passed** (130 + 24); `compileall -q src` clean.
- Real-data checks: independent plain-Python recomputation of neighbor lists for 25 sampled source items on the L50/γ0 and L200/γ10 graphs — 0 mismatches, max similarity error 0.0, all 360 zero-support items have no neighbors; independent recomputation of 100 sampled Rule A users per configuration — 100/100 exact list matches in all six runs (0 near-ties, 0 unexplained); 1,000 Rule B users for the best model — 1,000 exact; 500 shuffled — 500 exact; regenerated Rule B lists reproduce each stored run's NDCG@10 within 1e-15 (anchor, h90, h365); per-user means of Recent/Historical Popularity and ALS reproduce the stored references within 1e-12; the Top-200 list's first 20 slots equal the Top-20 list; cold-user equivalence with Historical Popularity (max metric difference 0.0, 5,261 users, 0 users with positive history).
- Contract checks: `evaluate_ranking` validates that every list has `min(K, |C_u|)` valid slots; Rule B derived from Rule A; recommendation identity and cohort alignment asserted; Rule A/B support unchanged.
- Preservation: 348 hashed artifacts compared before/after — only the M2a.2 report (corrected as stated) changed; Final/Test untouched (not loaded).

**Costs** (laptop, Apple silicon, single process)

| Step | Time | Peak RSS |
|---|---|---|
| positive history + X | 0.18 s | 0.37 GB |
| C = XᵀX (11.5 M non-zeros) | 0.38 s | 0.52 GB |
| similarity edges (per γ) | 0.16 s | |
| Top-200 graph build (per γ) + truncation to 50 | 3.3 s | |
| Rule A Top-20 scoring (L=50 / L=200) | 3.0 s / 11.4 s | |
| candidate-generation diagnostics | 3.2 s / 12–13 s | |
| ranking evaluation | 0.32 s | |
| Stage A total (4 configs + checks) | ≈ 76 s | **2.10 GB** (graphs + diagnostics) |
| Stage B (2 configs) | ≈ 54 s | 0.93 GB |
| Analysis (re-generation, ALS scoring 21.7 s, shuffled control, bootstrap 1.5 s) | 102 s | 1.50 GB |

Graph artifacts: 30.2 MB (L=50) and 69.4 MB (L=200). Model artifacts: `artifacts/protocol_v1/itemknn/dev_train_to_val/M2A3_20261204T045505Z_42263ea1/<config_id>/{neighbor_graph.npz, graph_manifest.json}`. Machine-readable results: `experiments/electronics/m2a_3/results/{stage_A,stage_B,summary,shuffle_invariants_full_check}.json`; tables `experiments/electronics/m2a_3/tables/m2a3_tables.md`; plots `experiments/electronics/m2a_3/plots/` (five PNGs). Scripts: `experiments/electronics/m2a_3/{make_declaration,run_m2a3,analyze_m2a3,verify_shuffle_invariants,fingerprint_originals}.py`.

## 11. Preferred ItemKNN Configuration

**`itemknn_L200_g10_hl365`** — L=200 neighbors per source item, shrinkage γ=10, exponential recency weighting of the user's positive history with a 365-day half-life, on the conventional co-occurrence cosine graph. Run `20261204T045842Z_48ec1b4d`, Rule B NDCG@10 0.010734 (Rule A 0.010838), graph `…/itemknn_L200_g10/neighbor_graph.npz` sha256 `e87c5c27cab19107b8c21e4d09b748218302fe4207d73d6aff23a1b5b881f8f7`.

It is "preferred" only among ItemKNN variants. It is **not** a competitive replacement for Recent Popularity, Historical Popularity or the preferred ALS on Validation NDCG@10. The selection was made on the same Validation data later used for the comparisons (post-selection), with only six configurations and a single temporal split; the differences between the anchor and the temporal variants are small. No Final/Test number exists for any of these models.

## 12. Recommendation for the M2a.4 Hybrid-Ranking Experiment

**Proceed with M2a.4 only as a hybrid/complementarity study, not with further ItemKNN tuning.** ItemKNN alone is a negative result against both popularity and ALS, as expected by the study design. The justification for a hybrid is complementarity:

- At K=10 on Rule B, ItemKNN retrieves 1,774 targets; 1,365 of them (77 %) are not retrieved by Recent Popularity (685 head, 529 mid-tail, 151 tail) and 1,032 (58 %) are not retrieved by ALS (485 head, 396 mid-tail, 151 tail). The union recall@10 of ItemKNN + Recent Popularity is 4.57 % vs 3.33 % for Recent Popularity alone (+37 %); ItemKNN + ALS 2.93 % vs 1.99 % (+47 %); all three 5.55 %. Per-user NDCG: ItemKNN better for 2.7 % of users vs Recent Popularity (worse for 6.7 %, tied 90.7 %), better for 2.4 % vs ALS (worse 3.3 %, tied 94.3 %). Shared top-10 items: 0.45 with Recent Popularity, 1.41 with ALS.
- **Caution:** the union recalls above use up to 20–30 slots and are an upper bound; a real 10-slot hybrid will gain less, and every slot given to ItemKNN displaces a Recent Popularity item whose hit probability is higher on average (recall@10 0.033 vs 0.016).
- Collaborative-only retrieval depth (target-level recall@N, no fallback; ItemKNN / Recent Pop / Historical Pop / union ItemKNN+Recent): N=10 0.0161 / 0.0333 / 0.0215 / 0.0457; N=20 0.0236 / 0.0493 / 0.0431 / 0.0658; N=50 0.0374 / 0.0835 / 0.0723 / 0.1059; N=100 0.0531 / 0.1211 / 0.0972 / 0.1501; N=200 0.0726 / 0.1736 / 0.1381 / 0.2083. ItemKNN is not a strong high-recall candidate generator in absolute terms (7.3 % at N=200), but it adds mid-tail/tail candidates the popularity lists cannot contain.
- Segment guidance: ItemKNN is relatively strongest where users have ≥ 10 interactions and where the last positive is recent; ALS is strongest for users with < 10 interactions; Recent Popularity dominates all segments.

Suggested M2a.4 design constraints (to be declared before running, not decided here): (1) candidate pool as the union of Recent Popularity, ItemKNN (h=365, L=200, γ=10 as frozen) and ALS (preferred) lists, with the exact same seen mask and full-catalog denominators; (2) a small, predeclared family of blend rules (for example slot-reservation and normalized score fusion), whose weights are fit on an inner **history-only** holdout (e.g. the last window before the cutoff) — not by searching on Validation; (3) Validation used once to report the declared hybrids, with the three base models and the shuffled-history control as comparisons; (4) report head/mid-tail/tail and activity-segment effects, because a hybrid's value here is expected to be in mid-tail/tail and heavier users, not in aggregate NDCG over Recent Popularity; (5) Final/Test still unopened.

**Limitations to carry forward.** One split (Validation), one random seed for the shuffle, post-selection bootstrap intervals, only two shrinkage values, two neighborhood sizes and two half-lives, and no Final/Test confirmation. The study also ran with an uncommitted working tree (see top).
