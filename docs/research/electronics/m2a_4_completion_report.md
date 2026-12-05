# M2a.4 — Multi-Source Candidate Generation and Hybrid Ranking: Completion Report

> **Historical report.** Milestone scientific report from the experimental sequence. This document preserves the scientific record of a completed milestone. Some model selections or protocol interpretations were later superseded; see the Electronics and MovieLens final closures for the current consolidated conclusions.


Benchmark id: `M2A4_20261204T052448Z_ae9495b2`
Snapshot: `data/processed/protocol_v1/snapshots/dev_train_to_val/` (Validation only; Final/Test were never loaded or scored)
Declaration sha256: `0779aa4de028c8c035df26719dc504a84b26a8b4fc1ae90e1ca8a2f3a4e423c4`
Nothing was committed.

All metrics are on Rule B (49,584 users with positive history, 109,884 relevance targets, full 61,195-item catalog and original denominators) unless stated otherwise. All results are Validation results; model selection happened on Validation, so they are not an unbiased estimate of generalisation.

---

## 1. Executive summary

**Result: negative on the primary metric. No hybrid beats Recent Popularity on NDCG@10 (or NDCG@5/20 on Validation). Recent Popularity stays the provisional preferred ranker.**

| Model | NDCG@10 | P@10 | R@10 | NDCG@10 vs Recent Pop. |
|---|---|---|---|---|
| Recent Popularity | **0.023815** | 0.007381 | 0.034482 | reference |
| Hybrid β=0.10 (best) | 0.021560 | 0.007420 | 0.032895 | −0.002255 (−9.47%) |
| Hybrid β=0.25 | 0.019534 | 0.006744 | 0.029713 | −0.004281 (−17.98%) |
| Hybrid β=0.50 | 0.018899 | 0.006565 | 0.029088 | −0.004915 (−20.64%) |
| Historical Popularity | 0.014683 | 0.004758 | 0.018934 | −38.35% |
| Preferred Implicit ALS | 0.012814 | 0.004403 | 0.018988 | −46.19% |
| Preferred Temporal ItemKNN | 0.010734 | 0.003578 | 0.015817 | −54.93% |
| Shuffled β=0.10 (joint permutation) | 0.017216 | 0.006323 | 0.028444 | −27.71% |

Main findings:

1. The three-source union (mean 522 items per user) retrieves 24.44% of all targets. An equal-budget Recent Popularity pool retrieves 27.02%. The union therefore does not improve retrieval at equal budget. Its only advantage is in the tail (2.05% vs 0%).
2. Ranking is the bottleneck. The oracle NDCG@10 inside the union is 0.273, more than 12 times the best achieved 0.0216.
3. The collaborative signal is real and user-specific. The best hybrid beats its jointly shuffled control by +0.004344 NDCG@10 (95% CI [+0.003613, +0.005043]). That signal still does not compensate for the dilution of the Recent Popularity order. The best hybrid is below Recent Popularity (CI [−0.002982, −0.001526]).
4. Higher β buys mid-tail hits and coverage, and pays in head hits and NDCG. Top-10 mid-tail hits are 0 / 22 / 171 at β = 0.10 / 0.25 / 0.50 (Recent Popularity: 0). There are zero tail hits in any hybrid top-10.
5. Among heavy users (≥10 positive-or-negative historical interactions) the best hybrid ties Recent Popularity. It is worse for light users (1–9).
6. The added complexity (three retrieval sources, a union stage, cross-signal rank features, and ≈285 MB of pool state per 49.6k users) is not justified by these results.

The β=0 control reproduces the stored Recent Popularity Rule B result exactly (all ten metric differences 0.0).

---

## 2. Declared design

The design was written to `experiments/electronics/m2a_4/design_declaration.json` and hashed before the run. The driver refuses to run if the hash or the model code differs from the declaration.

### 2.1 Provenance (verified at declaration and again by the driver)

| Item | Value |
|---|---|
| Snapshot | `dev_train_to_val`; 183,414 users, 61,195 items, 1,348,000 history rows, cutoff unix 1388534400 |
| Dataset fingerprint | `af3e7686df7ba4d1ea617197cc5e236c761367e86626c7d9246ac2fc79e36358` |
| Mapping version | `c5075cc3875f7cbdc7bee731ef97a430ff6100eaf34fc7bcfeb3f59866b751b2` |
| Snapshot manifest sha256 | `e275eb8663bd47399d6ce115e96b059a62d27a1aae8c9e10ed8e068329f1880d` |
| Git HEAD | `239dc2ccfa82a0d96c387a67cff21071cb5c2b5b` ("feat: add sparse ItemKNN with temporal weighting") |
| Git dirty | yes: only the three new untracked files (`src/models/hybrid.py`, `src/evaluation/hybrid_benchmark.py`, `tests/test_hybrid.py`). No tracked file was modified. |
| M2a.3 checkpoint | `itemknn.py` `b7c4382b…`, `itemknn_benchmark.py` `561b46e1…`, `test_itemknn.py` `c0d94e4f…`: committed in HEAD, byte-identical to the recorded fingerprints |
| ALS (frozen, not retrained) | `als_implicit_r64_reg0.05_a40`, rank 64, maxIter 10, seed 42, benchmark `M2A_20261203T224805Z_6b8e6b22`, factors sha256 `e9d400498c4c438503fd2f6965f238d42eb79d066f8e34fb7bc1d8cbb9fc66e4` (62.6 MB; 180,118 users, 60,835 items with factors) |
| ItemKNN (frozen, not retrained) | `itemknn_L200_g10_hl365`, benchmark `M2A3_20261204T045505Z_42263ea1`, run `20261204T045842Z_48ec1b4d`, graph file sha256 `e87c5c27…f8f7`, graph fingerprint `6192001c…e2e4`, nnz 5,738,656 |
| Frozen popularity orders | historical and recent orders regenerated from history and equal to the stored orders; recent window [1380758400, 1388534400); history max timestamp precedes the cutoff |
| Populations | 51,086 Rule A, 49,584 Rule B, 5,261 cold users, 139,795 warm rating pairs, all as expected |
| Reference NDCG@10 | regenerated per-user means equal the stored full-precision values (Recent Popularity 0.02381491279105739, etc.) |

The code hashes recorded in the declaration are:

- `src/models/hybrid.py`: `1cb99ae55690c9f009d970efe7d909bb7c1263b9511a9f93a80dfdf82c8edd26`
- `src/evaluation/hybrid_benchmark.py`: `ff35b8e0e95973175fa0ce03d5616e81426d818c95beb1d58cffbdf7dd552cde`
- `tests/test_hybrid.py`: `c7c9f0b5fcd27b354b25d7d001a505ac622478f251a3a7361339f404d494e60f`

### 2.2 Candidate generation (per user with positive history, depth 200)

| Source | Definition |
|---|---|
| A. Recent | First 200 eligible unseen items of the frozen Recent Popularity order `(−recent_90d_pos_count, −hist_pos_count, canonical idx)` |
| B. ALS | First 200 eligible factor-backed unseen items by exact ALS dot product (batched float32, ties by canonical item index) |
| C. ItemKNN | First 200 eligible unseen items with strictly positive Temporal ItemKNN score (ties by canonical item index) |

B and C are native lists with no popularity fill. The pool is the deduplicated union (≤600 items) using the all-rating seen mask. ALS and ItemKNN scoring is computed once per user batch and reused for every β. No dense user-item matrix exists anywhere.

### 2.3 Common scoring

All three signals are computed for every union item from the actual models, whether or not that model retrieved it. A membership bitmask records retrieval (Recent=1, ALS=2, ItemKNN=4). "Not retrieved" and "no collaborative support" are separate states.

- Rank normalisation: `q = (M − r + 1)/M`, with one-based descending rank r and M the full union size.
- Recent: the exact frozen order restricted to the pool (strict total order).
- ALS: factor-backed items ranked by dot product with average ranks for ties. Factorless items get 0. Finite negative dot products are legitimate scores.
- ItemKNN: items with strictly positive score ranked descending with average ranks for ties. Items with no support get 0.
- Fusion is exact. Every q is a multiple of 1/(2M). Pools store `q2 = 2·M·q` as an integer, and the hybrid score is the int64 value `2·(1000−t)·q2_recent + t·(q2_als + q2_knn)` for β = t/1000. Final ties are broken by canonical item index.

### 2.4 Hybrids, fallback, control, evaluation

- `q_cf = 0.5·q_als + 0.5·q_itemknn`; `hybrid = (1−β)·q_recent + β·q_cf`; exactly β ∈ {0.10, 0.25, 0.50}. Nothing else was tuned (weights, depths, transforms, window).
- β=0 is a correctness control, not a model.
- Users without positive history receive Historical Popularity (Rule A only). Pool shortfall is filled with Historical Popularity and reported separately. Padding only if fewer than K eligible items exist. Positive-history users must have an ALS factor and an ItemKNN history; users without positives must have neither. Any inconsistency raises `ModelValidationError`.
- Rule A Top-20 is generated once; Rule B is derived from it. Cold users are evaluated separately.
- Selection of the best hybrid: full-precision Rule B NDCG@10; ties go to the lower β, then declared order.
- Personalization ablation: one end-to-end joint permutation, seed 42, with the same within-activity-bin derangement applied to the ALS factor and the ItemKNN history (with timestamps). Fixed: recipient identity and seen mask, Recent order, item factors, graph, budget, targets, β and normalisation. Regenerated: both candidate lists, the union and all scores.
- Bootstrap: 2,000 paired-user replicates, seed 20261207, percentile 95%. Declared: best hybrid vs Recent Popularity; best hybrid vs shuffled hybrid. Supplementary and exploratory: each of the three hybrids vs Recent Popularity. All intervals are post-selection and exploratory.

### 2.5 Disclosures

- A 1,500-user smoke run, used only for timing and verification and with no metrics inspected, was run before the declaration.
- The model code (`src/`, `tests/`) hashes are enforced by the driver. The driver, `analyze_m2a4.py` and `m2a4_lib.py` were finalised after the declaration; they are hashed in `summary.json` (driver sha256 `77b79624…1d11`) but not enforced against the declaration.
- The driver was patched once before the final run, with two cosmetic or equivalent changes: the Rule A reconstruction check now uses `dataclasses.replace` instead of a dict-based constructor, and the manifest records only `git_revision` and `git_dirty`. The reported results come from a single run of the patched driver (summary written 02:31 local, after the 02:26 patch). An earlier launch was killed and wrote nothing.
- The activity segments in this report use total historical interaction count (as in M2a.3).

---

## 3. Candidate-generation results (Rule B)

Micro recall is target-level (retrieved targets / 109,884 targets); macro recall is the mean of per-user recall. The two are reported separately. The size-matched Recent Popularity pool has, for every user, exactly the size of that user's union. It is diagnostic only. The oracle NDCG@10 ranks the pool's relevant items first and uses the full-relevance IDCG.

| Pool | Mean items | Targets in pool | Micro recall | Macro user recall | Users with ≥1 relevant | Oracle NDCG@10 |
|---|---|---|---|---|---|---|
| Recent | 200.0 | 19,078 | 17.36% | 17.31% | 30.18% | 0.2007 |
| ALS | 200.0 | 11,679 | 10.63% | 10.20% | 19.39% | 0.1210 |
| ItemKNN | 193.4 | 7,977 | 7.26% | 6.85% | 13.31% | 0.0818 |
| **Union** | 522.1 | 26,861 | 24.44% | 23.94% | 39.18% | 0.2734 |
| Size-matched Recent (diagnostic) | 522.1 | 29,691 | 27.02% | 27.01% | 42.54% | 0.3051 |

Union size: mean 522.1, min 341, p05 444, p25 499, median 534, p75 553, p95 567, max 593. 74.4% of users have 501–600 candidates and 1.9% have 301–400. 6.5% of users have fewer than 200 ItemKNN candidates (native list, not filled). No user has fewer than 200 Recent or ALS candidates.

### 3.1 Equal-budget comparison (Question 1)

Recall by item tier (micro; targets: head 25,201, mid-tail 46,926, tail 37,757):

| Pool | Head | Mid-tail | Tail |
|---|---|---|---|
| Recent | 65.63% | 5.41% | 0.00% |
| ALS | 31.73% | 7.82% | 0.03% |
| ItemKNN | 19.76% | 4.75% | 2.04% |
| Union | 76.29% | 14.62% | 2.05% |
| Size-matched Recent | 86.67% | 16.73% | 0.00% |

Recall by activity segment (micro):

| Pool | 1–2 | 3–4 | 5–9 | 10–19 | 20+ |
|---|---|---|---|---|---|
| Recent | 17.55% | 17.93% | 17.99% | 16.81% | 14.13% |
| ALS | 9.84% | 10.67% | 10.92% | 11.55% | 10.04% |
| ItemKNN | 5.02% | 6.31% | 7.70% | 9.23% | 10.88% |
| Union | 23.65% | 24.51% | 25.10% | 25.00% | 23.23% |
| Size-matched Recent | 26.86% | 27.94% | 27.95% | 26.54% | 22.60% |

At the same budget the union is below the popularity pool overall (24.44% vs 27.02%), in the head tier (76.29% vs 86.67%), in the mid-tail (14.62% vs 16.73%) and in every segment except 20+, where it is marginally above (23.23% vs 22.60%). It is above only in the tail (2.05% vs 0%), which is entirely ItemKNN's contribution. Union-only targets (found by the union and not the size-matched pool) number 5,392; size-matched-only targets number 8,222; 21,469 are found by both. The larger candidate budget alone explains the gain of the union over any single 200-item source (Recent 17.36% → union 24.44%). That gain is not evidence of better candidate generation.

Union recall at up to 600 slots must not be compared with Top-10 recall. It is not compared with it anywhere in this report.

### 3.2 Overlap and unique contributions

| Quantity | Value |
|---|---|
| Mean per-user overlap Recent∩ALS / Recent∩ItemKNN / ALS∩ItemKNN | 36.49 / 17.46 / 25.26 items |
| Mean per-user overlap of all three | 7.92 items |
| Mean Jaccard Recent&ALS / Recent&ItemKNN / ALS&ItemKNN | 0.1013 / 0.0490 / 0.0721 |
| Relevant targets found only by Recent | 11,479 (head 9,316; mid-tail 2,163; tail 0) |
| Relevant targets found only by ALS | 3,970 (head 1,717; mid-tail 2,251; tail 2) |
| Relevant targets found only by ItemKNN | 2,013 (head 302; mid-tail 950; tail 761) |
| Relevant targets found by ≥2 sources | 9,399 |
| Relevant targets outside every source | 83,023 (75.6% of targets) |

Unique targets are reported per exclusive-source set. In final lists no hit is attributed to a single source when several produced it (Section 4).

Signal support for union items (this is what the "actual scores outside retrieval lists" rule exercises): 61.7% of union items are scored by ALS without having been retrieved by ALS; 54.5% have no ItemKNN positive support (q_itemknn = 0); 8.4% have positive ItemKNN support without having been retrieved; 0% are factorless.

---

## 4. All three hybrids

### 4.1 Rule B metrics (K = 5, 10, 20)

| Model | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Cov@10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Recent Popularity | 0.010326 | 0.024033 | 0.020086 | 0.007381 | 0.034482 | 0.023815 | 0.005459 | 0.049014 | 0.028348 | 0.0003 |
| Historical Popularity | 0.006780 | 0.013336 | 0.012836 | 0.004758 | 0.018934 | 0.014683 | 0.004780 | 0.041867 | 0.021580 | 0.0003 |
| Preferred Implicit ALS | 0.005679 | 0.011892 | 0.010330 | 0.004403 | 0.018988 | 0.012814 | 0.003285 | 0.028473 | 0.015690 | 0.0317 |
| Preferred Temporal ItemKNN | 0.004727 | 0.010496 | 0.008873 | 0.003578 | 0.015817 | 0.010734 | 0.002633 | 0.022876 | 0.012907 | 0.8329 |
| Hybrid β=0.10 | 0.009467 | 0.021016 | 0.017327 | 0.007420 | 0.032895 | 0.021560 | 0.005734 | 0.050968 | 0.027043 | 0.0010 |
| Hybrid β=0.25 | 0.008430 | 0.018450 | 0.015530 | 0.006744 | 0.029713 | 0.019534 | 0.005432 | 0.048190 | 0.025135 | 0.0022 |
| Hybrid β=0.50 | 0.008059 | 0.017553 | 0.014828 | 0.006565 | 0.029088 | 0.018899 | 0.005241 | 0.045750 | 0.024016 | 0.0292 |

Rule A (secondary) shows the same ordering; see `experiments/electronics/m2a_4/tables/m2a4_tables.md` (T2). Hybrid NDCG@10 on Rule A: 0.021345 / 0.019379 / 0.018763 vs Recent Popularity 0.023811.

NDCG is below Recent Popularity at K = 5, 10 and 20 for every hybrid. β=0.10 has marginally higher P@10 (+0.5%) and higher P@20 and R@20 (0.005734 vs 0.005459; 0.050968 vs 0.049014), while its NDCG and R@10 are lower. Those small precision and recall gains at the larger cutoffs should not be over-read: the same list has lower NDCG at every K, so it places its hits lower in the list.

### 4.2 Selection and lift

The best hybrid by full-precision Rule B NDCG@10 is **β = 0.10** (0.021559860456168613). There are no exact ties. Lift vs Recent Popularity (0.02381491279105739): absolute −0.002255052334888777, relative −9.469%.

### 4.3 Why NDCG falls even though total hits are about equal (β=0.10)

Top-10 hits: 3,679 vs 3,660 for Recent Popularity (gained 1,034, lost 1,015). The hits are spread flatter over ranks:

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Recent Popularity | 762 | 699 | 491 | 441 | 167 | 382 | 284 | 103 | 219 | 112 | 3,660 |
| β=0.10 | 716 | 487 | 454 | 337 | 353 | 291 | 282 | 275 | 252 | 232 | 3,679 |
| β=0.25 | 676 | 429 | 364 | 338 | 283 | 261 | 266 | 261 | 229 | 237 | 3,344 |
| β=0.50 | 646 | 430 | 350 | 284 | 288 | 261 | 274 | 247 | 245 | 230 | 3,255 |

The hybrid loses hits at ranks 1–2 (716 vs 762 and 487 vs 699) and gains at ranks 5–10. The extra hits come at low ranks, where they carry little NDCG weight, while the top-rank hits of the popularity order are given up.

### 4.4 Source membership of final top-10 lists

Slots and hits by exact membership pattern (a shared candidate is never attributed to a single source):

| Config | Recent only | ALS only | Recent+ALS | ItemKNN only | Recent+ItemKNN | ALS+ItemKNN | All three |
|---|---|---|---|---|---|---|---|
| β=0.10 slots / hits | 126,725 / 776 | 0 / 0 | 160,663 / 929 | 0 / 0 | 72,627 / 631 | 0 / 0 | 135,825 / 1,343 |
| β=0.25 | 63,187 / 304 | 0 / 0 | 189,558 / 951 | 0 / 0 | 53,877 / 426 | 0 / 0 | 189,218 / 1,663 |
| β=0.50 | 25,393 / 93 | 2,254 / 4 | 156,077 / 733 | 359 / 4 | 35,103 / 237 | 34,617 / 238 | 242,037 / 1,946 |

Hit rate per slot at β=0.10: Recent-only 0.61%, Recent+ALS 0.58%, Recent+ItemKNN 0.87%, all three 0.99%. Items that several sources agree on carry the highest hit rate. At β=0.10 every final slot carries Recent membership, so the hybrid reranks the popular head by collaborative support. Mean items per list belonging to each source set (non-exclusive): β=0.10: Recent 10.00, ALS 5.98, ItemKNN 4.20; β=0.50: Recent 9.25, ALS 8.77, ItemKNN 6.29.

### 4.5 Gains and losses against references (top-10, target level)

| Config | vs | Hits | Reference hits | Gained | Lost | Shared items |
|---|---|---|---|---|---|---|
| β=0.10 | Recent Pop. | 3,679 | 3,660 | 1,034 | 1,015 | 5.78 |
| β=0.25 | Recent Pop. | 3,344 | 3,660 | 1,458 | 1,774 | 3.75 |
| β=0.50 | Recent Pop. | 3,255 | 3,660 | 1,894 | 2,299 | 2.34 |
| β=0.10 | Preferred ALS | 3,679 | 2,183 | 2,815 | 1,319 | 1.65 |
| β=0.10 | Preferred ItemKNN | 3,679 | 1,774 | 3,117 | 1,212 | 0.73 |

### 4.6 Bootstrap (2,000 paired-user replicates, seed 20261207; exploratory, post-selection)

| Comparison | Mean per-user NDCG@10 diff | 95% CI | First better | Second better | Tied |
|---|---|---|---|---|---|
| Best hybrid (β=0.10) vs Recent Popularity | −0.002255 | [−0.002982, −0.001526] | 4.13% | 4.09% | 91.78% |
| Best hybrid vs shuffled hybrid | +0.004344 | [+0.003613, +0.005043] | 4.96% | 3.41% | 91.63% |
| β=0.25 vs Recent Popularity (supplementary) | −0.004281 | [−0.005145, −0.003379] | 4.30% | 4.85% | 90.84% |
| β=0.50 vs Recent Popularity (supplementary) | −0.004915 | [−0.005874, −0.003905] | 4.68% | 5.37% | 89.95% |

About 90% of users have identical per-user NDCG@10 between the compared lists, mostly because most users get no hit in either list. The differences come from a small group of users.

---

## 5. Beta-zero verification

The β=0 control uses the same code path as the hybrids with all weight on `q_recent`.

| Check | Result |
|---|---|
| Rule B recommended items identical to stored Recent Popularity | yes |
| Rule B user identity and alignment identical | yes |
| Rule B relevance denominators and support identical | yes |
| Max absolute difference over all ten Rule B metrics (P/R/NDCG@5/10/20, Coverage@10) | **0.0** |
| Control NDCG@10 vs stored | 0.02381491279105739 vs 0.02381491279105739 |
| Rule A | differs only through the 1,502 no-positive-history users who receive Historical Popularity in the control (Recent Popularity ranks them by recency). Positive-history rows are identical. |
| Rule A explanation check | reconstructing Recent Popularity with the Historical Popularity fallback for those 1,502 users reproduces the control's Rule A metrics exactly |
| Cold users (5,261) | max metric difference 0.0 against the stored Historical Popularity result |

Rule A control minus stored Recent Popularity: NDCG@10 −0.000276, P@10 −0.0000744, R@10 −0.000260. This is the protocol fallback and not a defect.

---

## 6. Personalization ablation

One end-to-end joint permutation (seed 42) of the best hybrid (β=0.10). Each recipient receives the donor's ALS factor and the donor's ItemKNN positive history (items and timestamps), using the same within-activity-bin derangement for both.

Invariants verified: recipient identity unchanged; zero fixed points; donor mapping is a permutation of the cohort within each activity bin; the same donor mapping for ALS and ItemKNN; Recent Popularity candidates unchanged; recommended items exclude the recipient's seen items; relevance targets identical; 100% of users have a different union after regeneration.

| Metric (Rule B) | Original β=0.10 | Shuffled | Recent Pop. |
|---|---|---|---|
| NDCG@5 | 0.017327 | 0.012948 | 0.020086 |
| NDCG@10 | 0.021560 | 0.017216 | 0.023815 |
| NDCG@20 | 0.027043 | 0.022812 | 0.028348 |
| P@10 | 0.007420 | 0.006323 | 0.007381 |
| R@10 | 0.032895 | 0.028444 | 0.034482 |
| Coverage@10 | 0.000980 | 0.000980 | 0.0003 |

Candidate recall, original vs shuffled (micro): Recent 17.36% / 17.36% (unchanged by construction); ALS 10.63% / 5.85%; ItemKNN 7.26% / 3.00%; union 24.44% / 19.89%. Users with ≥1 relevant candidate: union 39.18% / 33.49%. Oracle NDCG@10 inside the union: 0.2734 / 0.2269.

By tier, union recall (original / shuffled): head 76.29% / 71.54%; mid-tail 14.62% / 7.95%; tail 2.05% / 0.26%. Top-10 head target recall: 0.1460 / 0.1244. Top-10 shares only 4.78 items on average between the original and shuffled lists.

By segment, the original hybrid beats the shuffled one in every segment, by +0.0038 to +0.0050 NDCG@10 (1–2: +0.003773; 3–4: +0.004590; 5–9: +0.004053; 10–19: +0.004866; 20+: +0.005031).

**Question 3: yes.** The best hybrid beats its shuffled control (+0.004344, CI [+0.003613, +0.005043]), so user-specific collaborative information is being used. The shuffled hybrid sits 0.006599 below Recent Popularity and the original sits 0.002255 below it. The personalised signal therefore offsets about two thirds of the loss caused by blending in a collaborative signal that is not tied to the user. This is a descriptive decomposition from one permutation draw and not a causal estimate. The personalised signal does not offset all of it.

---

## 7. Segment and item-tier analysis

### 7.1 NDCG@10 by activity segment (total historical interactions)

Users: 1–2: 7,805; 3–4: 14,517; 5–9: 17,102; 10–19: 6,914; 20+: 3,246.

| Model | 1–2 | 3–4 | 5–9 | 10–19 | 20+ |
|---|---|---|---|---|---|
| Recent Popularity | 0.026753 | 0.023141 | 0.023887 | 0.022794 | 0.021558 |
| Historical Popularity | 0.020173 | 0.013184 | 0.014172 | 0.014483 | 0.011302 |
| Preferred Implicit ALS | 0.013271 | 0.014017 | 0.012449 | 0.011901 | 0.010198 |
| Preferred Temporal ItemKNN | 0.009488 | 0.009993 | 0.010772 | 0.013466 | 0.011025 |
| Hybrid β=0.10 | 0.023583 | 0.020235 | 0.021232 | 0.022902 | 0.021490 |
| Hybrid β=0.25 | 0.019968 | 0.018294 | 0.019791 | 0.020878 | 0.019819 |
| Hybrid β=0.50 | 0.018594 | 0.018051 | 0.019644 | 0.019625 | 0.017961 |
| Shuffled β=0.10 | 0.019810 | 0.015645 | 0.017179 | 0.018035 | 0.016460 |

Best hybrid vs Recent Popularity, per segment (descriptive normal-approximation interval of the paired mean; post hoc, uncorrected for multiplicity):

| Segment | Mean diff | Approx. 95% interval |
|---|---|---|
| 1–2 | −0.003170 | [−0.004820, −0.001520] |
| 3–4 | −0.002906 | [−0.004259, −0.001552] |
| 5–9 | −0.002656 | [−0.004031, −0.001281] |
| 10–19 | +0.000108 | [−0.001686, +0.001901] |
| 20+ | −0.000068 | [−0.002541, +0.002406] |

**Question 6.** The loss is concentrated in light users (1–9 interactions), where the collaborative signals have the least history. For 10–19 and 20+ users the best hybrid is statistically indistinguishable from Recent Popularity, and not better. Even where ItemKNN alone is competitive (10–19: 0.013466 vs Recent Popularity 0.022794), no segment shows a gain. The segment intervals are exploratory.

### 7.2 Item tiers at K=10 (target-level recall / share of slots / retrieved targets)

Targets: head 25,201, mid-tail 46,926, tail 37,757. Catalog items: head 611, mid-tail 11,628, tail 48,956.

| Model | Head | Mid-tail | Tail |
|---|---|---|---|
| Recent Popularity | 0.1452 / 1.000 / 3,660 | 0.0000 / 0.000 / 0 | 0.0000 / 0.000 / 0 |
| Historical Popularity | 0.0936 / 1.000 / 2,359 | 0.0000 / 0.000 / 0 | 0.0000 / 0.000 / 0 |
| Preferred Implicit ALS | 0.0773 / 0.901 / 1,947 | 0.0050 / 0.099 / 236 | 0.0000 / 0.000 / 0 |
| Preferred Temporal ItemKNN | 0.0434 / 0.281 / 1,094 | 0.0113 / 0.254 / 529 | 0.0040 / 0.465 / 151 |
| Hybrid β=0.10 | 0.1460 / 1.000 / 3,679 | 0.0000 / 0.000 / 0 | 0.0000 / 0.000 / 0 |
| Hybrid β=0.25 | 0.1318 / 0.997 / 3,322 | 0.0005 / 0.003 / 22 | 0.0000 / 0.000 / 0 |
| Hybrid β=0.50 | 0.1224 / 0.963 / 3,084 | 0.0036 / 0.037 / 171 | 0.0000 / 0.000 / 0 |
| Shuffled β=0.10 | 0.1244 / 1.000 / 3,135 | 0.0000 / 0.000 / 0 | 0.0000 / 0.000 / 0 |

**Question 4 (mid-tail and tail recovery).** At the candidate stage the union does recover mid-tail and tail targets that Recent Popularity cannot (mid-tail 14.62% vs Recent 5.41%; tail 2.05% vs 0%), although the equal-budget popularity pool retrieves more mid-tail (16.73%). In the final top-10, the hybrids recover almost none: β=0.10 has 0 mid-tail and 0 tail hits, β=0.25 has 22 mid-tail hits, β=0.50 has 171 mid-tail hits (3.7% of slots, recall 0.0036). No hybrid gets a tail hit. The standalone ItemKNN reaches the tail (151 hits) but its overall NDCG is far lower.

**Question 5 (head relevance).** β=0.10 keeps head relevance (head hits 3,679 vs 3,660) but loses NDCG through rank placement. β=0.25 loses 338 head hits (3,322 vs 3,660, head recall 0.1318 vs 0.1452), and gains 22 mid-tail hits. β=0.50 loses 576 head hits (3,084 vs 3,660, head recall 0.1224 vs 0.1452), and gains 171 mid-tail hits. The exchange rate is therefore roughly 3.4 head hits lost per mid-tail hit gained at β=0.50, and worse at β=0.25.

Coverage@10 (0.0010 / 0.0022 / 0.0292 for the three betas vs 0.0003 for Recent Popularity) rises with β, but coverage and candidate recall are not evidence of ranking improvement, and I do not infer one from them.

---

## 8. Computational requirements

Single process on a laptop. These are offline batch measurements and not online serving latency.

| Step | Measured |
|---|---|
| Recent source | 0.19 s |
| ALS: batched matmul / seen mask / top-200 | 0.97 / 0.01 / 20.94 s |
| ItemKNN: history weights / sparse scoring / top-200 | 0.01 / 11.06 / 0.07 s |
| Union (deduplication, membership bits) | 1.00 s |
| Features (three normalised signals for every pool item) | 11.13 s |
| **Pool generation, total (49,584 users)** | **45.5 s (0.92 ms/user)** |
| Rerank + list assembly (Rule A), per β | 5.2–7.0 s |
| Evaluation per configuration (Rule A + Rule B) | 0.31 s |
| Candidate report (all diagnostics) | 0.26 s |
| Size-matched pool | 0.98 s |
| Shuffled control: pools / reranking | 46.8 / 7.0 s |
| Bootstrap (5 comparisons × 2,000 replicates) | 1.22 s |
| Independent verification (300 + 200 users) | 17.1 + 9.3 s |
| Offline single-user path (batch size 1, warm, in-process) | 1.48 ms/user |
| Driver total | 196 s |

Approximate peak RSS: 0.74 GB after loading, 1.46 GB after pools, 1.86 GB after hybrids, 2.42 GB after the shuffled control (end of run).

Artifacts and memory: ALS factors file 62.6 MB (77.3 MB in memory); ItemKNN graph file 69.4 MB; candidate pools for Rule B 285 MB in memory (25.9M entries). Written run artifacts are the three runs plus `artifacts/protocol_v1/hybrid/dev_train_to_val/M2A4_20261204T052448Z_ae9495b2/` (manifest, pool stats, Top-20 files).

Reading: the pool stage is the cost. ItemKNN sparse scoring and the feature computation are about 11 s each and ALS top-200 selection is 21 s for the cohort. The 1.48 ms/user figure comes from a batch-size-1 call on in-memory artifacts. It excludes request handling, feature or artifact fetches and network, so it says nothing about serving latency.

---

## 9. Tests and numerical verification

### 9.1 New tests (`tests/test_hybrid.py`, 21 tests)

They run on a synthetic world of 90 users and 150 items with: users without positives, items rated only low, an isolated user (no ItemKNN candidates), cold users, and two items with identical factors (exact ALS ties). Depth 25, K 20, half-life 365. Coverage:

- rank and tie hand-computed values; q normalisation; β validation
- exact ties resolved by canonical item index
- an independent re-implementation matching for all users
- native source lists with no fallback fill
- union deduplication, alignment and identity
- seen masking (all-rating mask)
- actual scores for items outside a model's retrieval list
- no-history fallback; cold users with empty pools; corrupted-artifact rejection
- β=0 equivalence to Recent Popularity
- pool-shortfall fill
- evaluation validity and full denominators
- oracle NDCG
- candidate report against a brute-force computation
- size-matched pool
- final-list report and gain/loss consistency
- best-hybrid tie rule
- joint permutation with regenerated pools (invariants)

### 9.2 Regression suite

| Environment | Result |
|---|---|
| Host `uv run pytest -q` | **153 passed, 22 skipped** (previous 132/22 + 21 new; the 3 warnings are the pre-existing `tests/test_baselines.py` numerical warnings) |
| Docker `python -m pytest -q` | **175 passed** (previous 154 + 21 new) |
| `uv run python -m compileall -q src` | clean |

### 9.3 Independent real-data verification

A naive per-user implementation (plain Python, `Fraction` arithmetic for rank normalisation and fusion, float64 dot products) was compared with the production pools and lists.

| Sample | Pools, membership bits and per-source counts | q values | Final lists at all three β |
|---|---|---|---|
| 300 original users | 300/300 equal | 295/300 equal | 300/300 exact |
| 200 shuffled users | 200/200 equal | 198/200 equal | 200/200 exact |

All 7 q mismatches are the same explained case: a pair of items that tie exactly in float32 (so the production code gives them an average rank) while float64 sees distinct scores. Each affected exactly 2 pool items. The rule in the declaration accepts differences only for users with a floating-point near-tie. There were no unexplained differences.

### 9.4 Other numerical checks

Recent and historical popularity orders were regenerated and equal to the stored ones; reference per-user means equal the stored values; populations and denominators match; β=0 identity (Section 5); all permutation invariants (Section 6).

### 9.5 Preservation of existing evidence

A pre-run baseline fingerprint (412 hashed files: M1.2–M2a.3 docs, runs, factors, ItemKNN graphs, the Validation snapshot and existing code; 15 Final/Test files checked by stat only, never opened for data) was compared with a post-run check: **0 changed, 0 missing, 0 Final/Test changes.** The only additions are the new files from this milestone. Final/Test data were never loaded.

---

## 10. Recommended model set for the final evaluation

**Question 2: no hybrid beats Recent Popularity on NDCG at the same K** (K = 5, 10, 20 on Validation).
**Question 7: the added complexity is not justified.** The union is no better than an equal-budget popularity pool, the best hybrid is 9.5% worse in NDCG@10, and it adds three retrieval sources, a union and a rank-fusion stage.

Recommended set for the Final evaluation:

| Role | Model |
|---|---|
| Preferred (provisional) ranker | **Recent Popularity** |
| Fallback and reference baseline | Historical Popularity (also the no-positive-history and cold-user fallback) |
| Reference baseline | Random |
| Collaborative references | Preferred Implicit ALS (`als_implicit_r64_reg0.05_a40`), Preferred Temporal ItemKNN (`itemknn_L200_g10_hl365`) |
| Optional, non-preferred report-only reference | Hybrid β=0.10 (the pre-declared best hybrid), included only to document the negative result |

The hybrid should not be a candidate for the preferred ranker. Whether to score it on Final/Test at all is a decision for the project owner. Leaving it out removes an extra comparison and loses nothing. Including it as report-only is cheap because the selection has already been made on Validation.

---

## 11. Remaining limitations

1. **Validation is the selection population.** The hybrid ranking among {0.10, 0.25, 0.50}, and all bootstrap intervals, use the same Validation data. The intervals are exploratory and post-selection, and no inner holdout was used.
2. **One temporal cutoff.** Results depend on the 90-day recent window ending at the cutoff and on one split.
3. **Strong popularity baseline with head-concentrated recommendations and hits.** About 3,660 of 109,884 targets are hit by the Recent Popularity top-10, all head items; 0 mid-tail and 0 tail. Under this observed head-concentrated hit distribution, NDCG@10 reflects mostly head ordering, and modest personalised mid-tail gains barely register in aggregate NDCG@10.
4. **Fixed design.** Equal collaborative weights (0.5/0.5), rank-normalisation, depth 200, and the three β values were not tuned by design. The monotone drop from β=0 to β=0.50 suggests there is no interior optimum for this blend. That is an observation from four points, not a proof.
5. **ItemKNN depth.** 6.5% of users have fewer than 200 ItemKNN candidates. Native lists were not padded.
6. **ALS ties.** ALS ties are decided on float32 dot products. The independent check found 7 exact-tie cases in float32 that float64 distinguishes; they affected only two pool items each and no final list.
7. **Retrieval ceiling.** Even the union retrieves 24.4% of targets, and 83,023 targets (75.6%) are outside every source. The oracle NDCG@10 of 0.273 is an upper bound under perfect ranking and not an achievable estimate.
8. **Single permutation draw.** The personalization ablation uses one seeded permutation (seed 42) rather than an average over draws.
9. **Segment analyses are descriptive.** There is no multiplicity control.
10. **Timing is offline and in-process**, not a serving measurement.
11. **Pre-declaration smoke run.** A 1,500-user run was done for timing and verification only (Section 2.5).

---

## 12. Recommendation

**Close modelling.** The results are conclusive for the declared design:

- No hybrid beats Recent Popularity on NDCG (NDCG@5, @10 and @20 on Validation); the best hybrid is −9.47% at NDCG@10 with a CI that excludes zero.
- The union does not beat an equal-budget popularity pool.
- The personalised collaborative signal is real (beats its shuffled control) but too weak and too poorly placed to improve a popularity order. In the ranking it is worth only mid-tail hits at β=0.50, which cost more head hits than they return.

Across M2a through M2a.4, no ALS, ItemKNN or fused model has beaten Recent Popularity on the primary metric. Recent Popularity should go forward as the provisional preferred ranker, with Historical Popularity as its fallback.

If the project owner wants **one final optional experiment**, the evidence suggests only one direction has headroom. The oracle NDCG@10 of 0.273 inside the union, against 0.0238 achieved, shows that the missing piece is a ranker that learns how to use these signals. That would be a supervised ranker with features such as the three q-values and item-tier indicators, with an inner holdout or time-sliced training window so that Validation stays clean. It is outside the M2a.4 scope. It would need its own declaration and an inner holdout, and its expected gain is uncertain given the retrieval ceiling (75.6% of targets are out of reach). I do not recommend starting it automatically, and I did not implement any additional hybrid.

---

## Appendix: locations

| Item | Path |
|---|---|
| Model code | `src/models/hybrid.py` |
| Benchmark and diagnostics code | `src/evaluation/hybrid_benchmark.py` |
| Tests | `tests/test_hybrid.py` |
| Declaration | `experiments/electronics/m2a_4/design_declaration.json` |
| Driver, analysis, library | `experiments/electronics/m2a_4/run_m2a4.py`, `analyze_m2a4.py`, `m2a4_lib.py`, `make_declaration.py`, `fingerprint_originals.py` |
| Machine-readable results | `experiments/electronics/m2a_4/results/summary.json`, `results/positions_and_segment_intervals.json`, `results/original_fingerprints_before.json` |
| Tables T1–T17 | `experiments/electronics/m2a_4/tables/m2a4_tables.md` |
| Plots | `experiments/electronics/m2a_4/plots/` (`m2a4_ndcg10_models.png`, `m2a4_candidate_recall.png`, `m2a4_segments.png`, `m2a4_tiers.png`, `m2a4_personalization.png`) |
| Run log | `experiments/electronics/m2a_4/logs/run_m2a4.log` |
| Hybrid artifacts | `artifacts/protocol_v1/hybrid/dev_train_to_val/M2A4_20261204T052448Z_ae9495b2/` |

Runs (`artifacts/protocol_v1/runs/dev_train_to_val/hybrid/`, MLflow experiment `protocol_v1_benchmark`):

| Config | Run id | MLflow run id |
|---|---|---|
| `hybrid_b0.10` | `20261204T053157Z_eecf43e2` | `3abff45bed9944038f1bb49ded3e437e` |
| `hybrid_b0.25` | `20261204T053158Z_c0fc7af5` | `a494091158404f6ebc07d603c5d30e15` |
| `hybrid_b0.50` | `20261204T053158Z_1f367bb1` | `ccfb5a46a59747e4bce604e9f4c6ea9f` |
