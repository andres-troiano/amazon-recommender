## T1 Rule B (primary; 49,584 users; 109,884 targets)

> **Historical report.** Supporting tables for a historical milestone. This document preserves the scientific record of a completed milestone. Some model selections or protocol interpretations were later superseded; see the Electronics and MovieLens final closures for the current consolidated conclusions.


| model | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Cov@10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Recent Popularity | 0.010326 | 0.024033 | 0.020086 | 0.007381 | 0.034482 | 0.023815 | 0.005459 | 0.049014 | 0.028348 | 0.0003 |
| Historical Popularity | 0.006780 | 0.013336 | 0.012836 | 0.004758 | 0.018934 | 0.014683 | 0.004780 | 0.041867 | 0.021580 | 0.0003 |
| Preferred Implicit ALS | 0.005679 | 0.011892 | 0.010330 | 0.004403 | 0.018988 | 0.012814 | 0.003285 | 0.028473 | 0.015690 | 0.0317 |
| Preferred Temporal ItemKNN | 0.004727 | 0.010496 | 0.008873 | 0.003578 | 0.015817 | 0.010734 | 0.002633 | 0.022876 | 0.012907 | 0.8329 |
| hybrid_b0.10 | 0.009467 | 0.021016 | 0.017327 | 0.007420 | 0.032895 | 0.021560 | 0.005734 | 0.050968 | 0.027043 | 0.0010 |
| hybrid_b0.25 | 0.008430 | 0.018450 | 0.015530 | 0.006744 | 0.029713 | 0.019534 | 0.005432 | 0.048190 | 0.025135 | 0.0022 |
| hybrid_b0.50 | 0.008059 | 0.017553 | 0.014828 | 0.006565 | 0.029088 | 0.018899 | 0.005241 | 0.045750 | 0.024016 | 0.0292 |
| beta=0 control | 0.010326 | 0.024033 | 0.020086 | 0.007381 | 0.034482 | 0.023815 | 0.005459 | 0.049014 | 0.028348 | 0.0003 |
| hybrid_b0.10 shuffled (joint permutation) | 0.007414 | 0.016752 | 0.012948 | 0.006323 | 0.028444 | 0.017216 | 0.005215 | 0.046844 | 0.022812 | 0.0010 |

## T2 Rule A (secondary; 51,086 users; the 1,502 users without positive history receive Historical Popularity in the hybrids)

| model | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Cov@10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Recent Popularity | 0.010359 | 0.023947 | 0.020096 | 0.007419 | 0.034343 | 0.023811 | 0.005484 | 0.048860 | 0.028348 | 0.0003 |
| Historical Popularity | 0.006792 | 0.013295 | 0.012776 | 0.004798 | 0.018992 | 0.014671 | 0.004818 | 0.041918 | 0.021583 | 0.0003 |
| Preferred Implicit ALS | 0.005724 | 0.011894 | 0.010344 | 0.004453 | 0.019045 | 0.012857 | 0.003368 | 0.028918 | 0.015867 | 0.0317 |
| Preferred Temporal ItemKNN | 0.004800 | 0.010538 | 0.008930 | 0.003653 | 0.015967 | 0.010838 | 0.002735 | 0.023485 | 0.013166 | 0.8329 |
| hybrid_b0.10 | 0.009400 | 0.020749 | 0.017135 | 0.007382 | 0.032543 | 0.021345 | 0.005744 | 0.050751 | 0.026886 | 0.0010 |
| hybrid_b0.25 | 0.008394 | 0.018259 | 0.015391 | 0.006726 | 0.029454 | 0.019379 | 0.005452 | 0.048054 | 0.025034 | 0.0022 |
| hybrid_b0.50 | 0.008034 | 0.017388 | 0.014709 | 0.006552 | 0.028848 | 0.018763 | 0.005266 | 0.045686 | 0.023948 | 0.0292 |

## T3 NDCG@10 (Rule B) versus Recent Popularity

| model | NDCG@10 | abs diff | relative |
|---|---|---|---|
| Recent Popularity | 0.023815 | +0.000000 | +0.00% |
| Historical Popularity | 0.014683 | -0.009132 | -38.35% |
| Preferred Implicit ALS | 0.012814 | -0.011001 | -46.19% |
| Preferred Temporal ItemKNN | 0.010734 | -0.013081 | -54.93% |
| hybrid_b0.10 | 0.021560 | -0.002255 | -9.47% |
| hybrid_b0.25 | 0.019534 | -0.004281 | -17.98% |
| hybrid_b0.50 | 0.018899 | -0.004915 | -20.64% |
| beta=0 control | 0.023815 | +0.000000 | +0.00% |
| hybrid_b0.10 shuffled | 0.017216 | -0.006599 | -27.71% |

## T4 Paired bootstrap (2000 replicates, seed 20261207; exploratory, post-selection, Rule B)

| comparison | mean per-user NDCG@10 diff | 95% percentile CI | SE | first better | second better | tied |
|---|---|---|---|---|---|---|
| best_hybrid_vs_recent_popularity | -0.002255 | [-0.002982, -0.001526] | 0.000374 | 4.13% | 4.09% | 91.78% |
| best_hybrid_vs_shuffled_hybrid | +0.004344 | [+0.003613, +0.005043] | 0.000376 | 4.96% | 3.41% | 91.63% |
| supplementary_hybrid_b0.10_vs_recent_popularity | -0.002255 | [-0.002982, -0.001526] | 0.000374 | 4.13% | 4.09% | 91.78% |
| supplementary_hybrid_b0.25_vs_recent_popularity | -0.004281 | [-0.005145, -0.003379] | 0.000452 | 4.30% | 4.85% | 90.84% |
| supplementary_hybrid_b0.50_vs_recent_popularity | -0.004915 | [-0.005874, -0.003905] | 0.000504 | 4.68% | 5.37% | 89.95% |

## T5 Candidate generation (Rule B; target-level micro recall = retrieved/109,884 targets; macro = mean of per-user recall; the size-matched pool has the union's size for every user)

| pool | mean items/user | targets in pool | micro target recall | macro user recall | users with >=1 relevant | oracle NDCG@10 inside pool |
|---|---|---|---|---|---|---|
| recent | 200.0 | 19078 | 17.36% | 17.31% | 30.18% | 0.2007 |
| als | 200.0 | 11679 | 10.63% | 10.20% | 19.39% | 0.1210 |
| itemknn | 193.4 | 7977 | 7.26% | 6.85% | 13.31% | 0.0818 |
| union | 522.1 | 26861 | 24.44% | 23.94% | 39.18% | 0.2734 |
| size_matched_recent | 522.1 | 29691 | 27.02% | 27.01% | 42.54% | 0.3051 |

## T6 Candidate target recall by item tier and activity segment (micro)

targets per tier: head: 25201, mid_tail: 46926, tail: 37757

| pool | head | mid_tail | tail | 1-2 | 3-4 | 5-9 | 10-19 | 20+ |
|---|---|---|---|---|---|---|---|---|
| recent | 65.63% | 5.41% | 0.00% | 17.55% | 17.93% | 17.99% | 16.81% | 14.13% |
| als | 31.73% | 7.82% | 0.03% | 9.84% | 10.67% | 10.92% | 11.55% | 10.04% |
| itemknn | 19.76% | 4.75% | 2.04% | 5.02% | 6.31% | 7.70% | 9.23% | 10.88% |
| union | 76.29% | 14.62% | 2.05% | 23.65% | 24.51% | 25.10% | 25.00% | 23.23% |
| size_matched_recent | 86.67% | 16.73% | 0.00% | 26.86% | 27.94% | 27.95% | 26.54% | 22.60% |

## T7 Source overlap and unique contributions (Rule B)

| quantity | value |
|---|---|
| mean |recent&als| per user | 36.49 |
| mean |recent&itemknn| per user | 17.46 |
| mean |als&itemknn| per user | 25.26 |
| mean |all_three| per user | 7.92 |
| mean Jaccard recent&als | 0.1013 |
| mean Jaccard recent&itemknn | 0.0490 |
| mean Jaccard als&itemknn | 0.0721 |
| union items that are recent | 29.49% |
| union items that are als | 28.00% |
| union items that are recent+als | 5.47% |
| union items that are itemknn | 30.37% |
| union items that are recent+itemknn | 1.83% |
| union items that are als+itemknn | 3.32% |
| union items that are all three | 1.52% |
| relevant targets only in recent | 11479 (head 9316, mid-tail 2163, tail 0) |
| relevant targets only in als | 3970 (head 1717, mid-tail 2251, tail 2) |
| relevant targets only in itemknn | 2013 (head 302, mid-tail 950, tail 761) |
| relevant targets found by >= 2 sources | 9399 |
| relevant targets outside every source | 83023 |
| als_retrieved | 38.31% |
| als_scored_but_not_retrieved | 61.69% |
| als_factorless_no_score | 0.00% |
| itemknn_retrieved | 37.04% |
| itemknn_positive_support_but_not_retrieved | 8.44% |
| itemknn_no_positive_support | 54.52% |
| union-only vs size-matched-only targets | 5392 vs 8222 (both 21469) |

## T8 Union size distribution (Rule B)

| statistic | value |
|---|---|
| mean | 522.1 |
| min | 341.0 |
| p05 | 444.0 |
| p25 | 499.0 |
| p50 | 534.0 |
| p75 | 553.0 |
| p95 | 567.0 |
| max | 593.0 |
| share <=200 | 0.00% |
| share 201-300 | 0.00% |
| share 301-400 | 1.88% |
| share 401-500 | 23.69% |
| share 501-600 | 74.43% |
| users with < 200 candidates (recent) | 0.000% |
| users with < 200 candidates (als) | 0.000% |
| users with < 200 candidates (itemknn) | 6.500% |

## T9 NDCG@10 by activity segment (Rule B; total historical count)

users: 1-2: 7805, 3-4: 14517, 5-9: 17102, 10-19: 6914, 20+: 3246

| model | 1-2 | 3-4 | 5-9 | 10-19 | 20+ |
|---|---|---|---|---|---|
| Recent Popularity | 0.026753 | 0.023141 | 0.023887 | 0.022794 | 0.021558 |
| Historical Popularity | 0.020173 | 0.013184 | 0.014172 | 0.014483 | 0.011302 |
| Preferred Implicit ALS | 0.013271 | 0.014017 | 0.012449 | 0.011901 | 0.010198 |
| Preferred Temporal ItemKNN | 0.009488 | 0.009993 | 0.010772 | 0.013466 | 0.011025 |
| hybrid_b0.10 | 0.023583 | 0.020235 | 0.021232 | 0.022902 | 0.021490 |
| hybrid_b0.25 | 0.019968 | 0.018294 | 0.019791 | 0.020878 | 0.019819 |
| hybrid_b0.50 | 0.018594 | 0.018051 | 0.019644 | 0.019625 | 0.017961 |
| beta=0 control | 0.026753 | 0.023141 | 0.023887 | 0.022794 | 0.021558 |
| hybrid_b0.10 shuffled | 0.019810 | 0.015645 | 0.017179 | 0.018035 | 0.016460 |

## T10 Item tiers at K=10 (Rule B): target-level recall / share of slots / retrieved targets

targets: head: 25201, mid_tail: 46926, tail: 37757; catalog items: head: 611, mid_tail: 11628, tail: 48956

| model | head | mid_tail | tail |
|---|---|---|---|
| Recent Popularity | 0.1452 / 1.000 / 3660 | 0.0000 / 0.000 / 0 | 0.0000 / 0.000 / 0 |
| Historical Popularity | 0.0936 / 1.000 / 2359 | 0.0000 / 0.000 / 0 | 0.0000 / 0.000 / 0 |
| Preferred Implicit ALS | 0.0773 / 0.901 / 1947 | 0.0050 / 0.099 / 236 | 0.0000 / 0.000 / 0 |
| Preferred Temporal ItemKNN | 0.0434 / 0.281 / 1094 | 0.0113 / 0.254 / 529 | 0.0040 / 0.465 / 151 |
| hybrid_b0.10 | 0.1460 / 1.000 / 3679 | 0.0000 / 0.000 / 0 | 0.0000 / 0.000 / 0 |
| hybrid_b0.25 | 0.1318 / 0.997 / 3322 | 0.0005 / 0.003 / 22 | 0.0000 / 0.000 / 0 |
| hybrid_b0.50 | 0.1224 / 0.963 / 3084 | 0.0036 / 0.037 / 171 | 0.0000 / 0.000 / 0 |
| hybrid_b0.10 shuffled | 0.1244 / 1.000 / 3135 | 0.0000 / 0.000 / 0 | 0.0000 / 0.000 / 0 |

## T11 Top-10 slots / hits by exact source-membership pattern (Rule B; a shared candidate is never attributed to one source)

| config | recent | als | recent+als | itemknn | recent+itemknn | als+itemknn | all three |
|---|---|---|---|---|---|---|---|
| hybrid_b0.10 | 126725 / 776 | 0 / 0 | 160663 / 929 | 0 / 0 | 72627 / 631 | 0 / 0 | 135825 / 1343 |
| hybrid_b0.25 | 63187 / 304 | 0 / 0 | 189558 / 951 | 0 / 0 | 53877 / 426 | 0 / 0 | 189218 / 1663 |
| hybrid_b0.50 | 25393 / 93 | 2254 / 4 | 156077 / 733 | 359 / 4 | 35103 / 237 | 34617 / 238 | 242037 / 1946 |

## T12 Top-10 membership overlap (non-exclusive): mean items per list with membership in each source

| config | in Recent set | in ALS set | in ItemKNN set | >=2 sources | Recent-only | total hits |
|---|---|---|---|---|---|---|
| hybrid_b0.10 | 10.00 (3679 hits) | 5.98 (2272 hits) | 4.20 (1974 hits) | 7.44 | 2.56 | 3679 |
| hybrid_b0.25 | 10.00 (3344 hits) | 7.64 (2614 hits) | 4.90 (2089 hits) | 8.73 | 1.27 | 3344 |
| hybrid_b0.50 | 9.25 (3009 hits) | 8.77 (2921 hits) | 6.29 (2425 hits) | 9.44 | 0.51 | 3255 |

## T13 Top-10 hits versus the reference lists (Rule B, target level)

| config | reference | hits | reference hits | gained | lost | shared items | head hits vs ref | mid_tail hits vs ref | tail hits vs ref |
|---|---|---|---|---|---|---|---|---|---|
| hybrid_b0.10 | recent_popularity | 3679 | 3660 | 1034 | 1015 | 5.78 | 3679 vs 3660 | 0 vs 0 | 0 vs 0 |
| hybrid_b0.10 | preferred_implicit_als | 3679 | 2183 | 2815 | 1319 | 1.65 | 3679 vs 1947 | 0 vs 236 | 0 vs 0 |
| hybrid_b0.10 | preferred_itemknn | 3679 | 1774 | 3117 | 1212 | 0.73 | 3679 vs 1094 | 0 vs 529 | 0 vs 151 |
| hybrid_b0.25 | recent_popularity | 3344 | 3660 | 1458 | 1774 | 3.75 | 3322 vs 3660 | 22 vs 0 | 0 vs 0 |
| hybrid_b0.25 | preferred_implicit_als | 3344 | 2183 | 2304 | 1143 | 2.21 | 3322 vs 1947 | 22 vs 236 | 0 vs 0 |
| hybrid_b0.25 | preferred_itemknn | 3344 | 1774 | 2709 | 1139 | 0.87 | 3322 vs 1094 | 22 vs 529 | 0 vs 151 |
| hybrid_b0.50 | recent_popularity | 3255 | 3660 | 1894 | 2299 | 2.34 | 3084 vs 3660 | 171 vs 0 | 0 vs 0 |
| hybrid_b0.50 | preferred_implicit_als | 3255 | 2183 | 1901 | 829 | 3.02 | 3084 vs 1947 | 171 vs 236 | 0 vs 0 |
| hybrid_b0.50 | preferred_itemknn | 3255 | 1774 | 2384 | 903 | 1.34 | 3084 vs 1094 | 171 vs 529 | 0 vs 151 |

## T14 Joint permutation control (hybrid_b0.10, seed 42, Rule B)

| metric | original | shuffled |
|---|---|---|
| precision_at_10 | 0.007420 | 0.006323 |
| recall_at_10 | 0.032895 | 0.028444 |
| ndcg_at_5 | 0.017327 | 0.012948 |
| ndcg_at_10 | 0.021560 | 0.017216 |
| ndcg_at_20 | 0.027043 | 0.022812 |
| catalog_coverage_at_10 | 0.000980 | 0.000980 |

| pool | micro target recall original | shuffled | users >=1 relevant original | shuffled | oracle NDCG@10 original | shuffled |
|---|---|---|---|---|---|---|
| recent | 17.36% | 17.36% | 30.18% | 30.18% | 0.2007 | 0.2007 |
| als | 10.63% | 5.85% | 19.39% | 11.49% | 0.1210 | 0.0683 |
| itemknn | 7.26% | 3.00% | 13.31% | 5.98% | 0.0818 | 0.0348 |
| union | 24.44% | 19.89% | 39.18% | 33.49% | 0.2734 | 0.2269 |

| tier | union recall original | shuffled | top-10 target recall original | shuffled |
|---|---|---|---|---|
| head | 76.29% | 71.54% | 0.1460 | 0.1244 |
| mid_tail | 14.62% | 7.95% | 0.0000 | 0.0000 |
| tail | 2.05% | 0.26% | 0.0000 | 0.0000 |

| segment | original NDCG@10 | shuffled | diff | orig better | shuf better | union recall orig | shuffled |
|---|---|---|---|---|---|---|---|
| 1-2 | 0.023583 | 0.019810 | +0.003773 | 6.57% | 5.19% | 23.65% | 20.15% |
| 3-4 | 0.020235 | 0.015645 | +0.004590 | 4.49% | 3.01% | 24.51% | 20.55% |
| 5-9 | 0.021232 | 0.017179 | +0.004053 | 4.26% | 2.95% | 25.10% | 20.53% |
| 10-19 | 0.022902 | 0.018035 | +0.004866 | 5.15% | 3.27% | 25.00% | 19.28% |
| 20+ | 0.021490 | 0.016460 | +0.005031 | 6.38% | 3.70% | 23.23% | 16.34% |

Mean shared items in top-10 (original vs shuffled): 4.78; invariants: {"recipient_identity_unchanged": true, "zero_fixed_points": true, "donor_is_permutation_of_cohort": true, "donor_in_same_activity_bin": true, "same_donor_mapping_for_als_and_itemknn": true, "recent_popularity_candidates_unchanged": true, "recommended_items_exclude_recipient_seen": true, "collaborative_candidate_lists_regenerated_share_of_users_with_different_union": 1.0, "relevance_targets_identical": true}

## T15 Target hits by rank position within the top-10 (Rule B; sum over users)

| model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Recent Popularity | 762 | 699 | 491 | 441 | 167 | 382 | 284 | 103 | 219 | 112 | 3660 |
| Preferred Implicit ALS | 476 | 282 | 252 | 201 | 197 | 174 | 166 | 159 | 148 | 128 | 2183 |
| Preferred Temporal ItemKNN | 384 | 245 | 209 | 199 | 135 | 145 | 123 | 120 | 89 | 125 | 1774 |
| hybrid_b0.10 | 716 | 487 | 454 | 337 | 353 | 291 | 282 | 275 | 252 | 232 | 3679 |
| hybrid_b0.25 | 676 | 429 | 364 | 338 | 283 | 261 | 266 | 261 | 229 | 237 | 3344 |
| hybrid_b0.50 | 646 | 430 | 350 | 284 | 288 | 261 | 274 | 247 | 245 | 230 | 3255 |
| hybrid_b0.10 shuffled | 439 | 411 | 339 | 335 | 314 | 286 | 265 | 277 | 243 | 226 | 3135 |

## T16 hybrid_b0.10 vs Recent Popularity by activity segment (Rule B; descriptive normal-approximation interval of the paired mean, exploratory and post hoc, no multiplicity control)

| segment | users | Recent Pop NDCG@10 | hybrid_b0.10 NDCG@10 | mean diff | approx. 95% interval | hybrid better | hybrid worse |
|---|---|---|---|---|---|---|---|
| 1-2 | 7805 | 0.026753 | 0.023583 | -0.003170 | [-0.004820, -0.001520] | 5.29% | 5.84% |
| 3-4 | 14517 | 0.023141 | 0.020235 | -0.002906 | [-0.004259, -0.001552] | 3.38% | 3.93% |
| 5-9 | 17102 | 0.023887 | 0.021232 | -0.002656 | [-0.004031, -0.001281] | 3.82% | 3.58% |
| 10-19 | 6914 | 0.022794 | 0.022902 | +0.000108 | [-0.001686, +0.001901] | 4.61% | 3.67% |
| 20+ | 3246 | 0.021558 | 0.021490 | -0.000068 | [-0.002541, +0.002406] | 5.33% | 4.13% |

## T17 Computation (single process, laptop; offline batch measurements)

| step | measured |
|---|---|
| candidate generation: Recent Popularity source | 0.19 s |
| candidate generation: ALS (batched matmul / seen mask / top-200) | 0.97 / 0.01 / 20.94 s |
| candidate generation: ItemKNN (history weights / sparse scoring / top-200) | 0.01 / 11.06 / 0.07 s |
| union (deduplication, membership bits) | 1.00 s |
| candidate features (three normalised signals for every pool item) | 11.13 s |
| pool generation, total wall time (49,584 users) | 45.5 s (0.92 ms/user) |
| hybrid reranking + list assembly, Rule A, control_beta0 | 5.24 s |
| hybrid reranking + list assembly, Rule A, hybrid_b0.10 | 6.95 s |
| hybrid reranking + list assembly, Rule A, hybrid_b0.25 | 6.70 s |
| hybrid reranking + list assembly, Rule A, hybrid_b0.50 | 6.19 s |
| evaluation per configuration (Rule A + Rule B) | 0.31 s |
| candidate report (all diagnostics) | 0.26 s |
| size-matched pool | 0.98 s |
| shuffled control: pools / reranking | 46.8 / 6.98 s |
| bootstrap (5 comparisons x 2,000) | 1.22 s |
| independent verification (300 + 200 users) | 17.1 + 9.3 s |
| offline single-user path (batch size 1; not serving latency) | 1.48 ms/user |
| driver total | 196 s |
| peak RSS after_load | 0.74 GB |
| peak RSS after_pools | 1.46 GB |
| peak RSS after_candidate_report | 1.82 GB |
| peak RSS after_hybrids | 1.86 GB |
| peak RSS after_shuffle | 2.42 GB |
| peak RSS before_write | 2.42 GB |
| artifact als_factors_npz | 62.6 MB |
| artifact itemknn_graph_npz | 69.4 MB |
| artifact als_factors_in_memory | 77.3 MB |
| artifact itemknn_graph_in_memory | 69.4 MB |
| artifact pools_in_memory_rule_b | 285.2 MB |
