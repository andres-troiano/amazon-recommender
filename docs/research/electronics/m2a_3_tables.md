## T1 Rule B results of the six configurations

> **Historical report.** Supporting tables for a historical milestone. This document preserves the scientific record of a completed milestone. Some model selections or protocol interpretations were later superseded; see the Electronics and MovieLens final closures for the current consolidated conclusions.


| run | config | run_id | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Coverage@10 | cand.-gen. target recall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | itemknn_L50_g0 | 20261204T045642Z_a3d61ea7 | 0.001359 | 0.003108 | 0.002741 | 0.001067 | 0.004712 | 0.003340 | 0.000783 | 0.006856 | 0.003996 | 0.837830 | 0.038213 |
| 2 | itemknn_L50_g10 | 20261204T045649Z_c7f2a093 | 0.004505 | 0.009851 | 0.008337 | 0.003429 | 0.014853 | 0.010095 | 0.002477 | 0.021461 | 0.012103 | 0.813514 | 0.072476 |
| 3 | itemknn_L200_g0 | 20261204T045714Z_3fd3f641 | 0.001396 | 0.003246 | 0.002832 | 0.001127 | 0.004994 | 0.003482 | 0.000808 | 0.007101 | 0.004127 | 0.845772 | 0.094727 |
| 4 | itemknn_L200_g10 | 20261204T045738Z_490d17cc | 0.004562 | 0.009965 | 0.008464 | 0.003513 | 0.015209 | 0.010310 | 0.002577 | 0.022215 | 0.012452 | 0.814413 | 0.141895 |
| 5 | itemknn_L200_g10_hl90 | 20261204T045815Z_0537a181 | 0.004453 | 0.010062 | 0.008485 | 0.003338 | 0.014880 | 0.010187 | 0.002404 | 0.021128 | 0.012104 | 0.860234 | 0.141895 |
| 6 | itemknn_L200_g10_hl365 | 20261204T045842Z_48ec1b4d | 0.004727 | 0.010496 | 0.008873 | 0.003578 | 0.015817 | 0.010734 | 0.002633 | 0.022876 | 0.012907 | 0.832862 | 0.141895 |

## T2 Canonical references (Rule B)

| model | run_id | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Coverage@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Random | 20261203T222719Z_ff4c5348 | 0.000024 | 0.000076 | 0.000036 | 0.000034 | 0.000177 | 0.000076 | 0.000032 | 0.000337 | 0.000123 | 0.999722 |
| Historical Popularity | 20261203T222720Z_8e2d5682 | 0.006780 | 0.013336 | 0.012836 | 0.004758 | 0.018934 | 0.014683 | 0.004780 | 0.041867 | 0.021580 | 0.000294 |
| Recent Popularity | 20261203T222721Z_9a6a3f32 | 0.010326 | 0.024033 | 0.020086 | 0.007381 | 0.034482 | 0.023815 | 0.005459 | 0.049014 | 0.028348 | 0.000261 |
| Preferred Implicit ALS | 20261203T230045Z_5d86705f | 0.005679 | 0.011892 | 0.010330 | 0.004403 | 0.018988 | 0.012814 | 0.003285 | 0.028473 | 0.015690 | 0.031735 |

## T3 NDCG@10 vs canonical references (Rule B)

| config | NDCG@10 | vs Recent Pop | vs Historical Pop | vs ALS |
|---|---|---|---|---|
| itemknn_L50_g0 | 0.003340 | -0.020475 (-86.0%) | -0.011343 (-77.3%) | -0.009473 (-73.9%) |
| itemknn_L50_g10 | 0.010095 | -0.013720 (-57.6%) | -0.004588 (-31.2%) | -0.002719 (-21.2%) |
| itemknn_L200_g0 | 0.003482 | -0.020332 (-85.4%) | -0.011200 (-76.3%) | -0.009331 (-72.8%) |
| itemknn_L200_g10 | 0.010310 | -0.013505 (-56.7%) | -0.004373 (-29.8%) | -0.002504 (-19.5%) |
| itemknn_L200_g10_hl90 | 0.010187 | -0.013628 (-57.2%) | -0.004496 (-30.6%) | -0.002627 (-20.5%) |
| itemknn_L200_g10_hl365 | 0.010734 | -0.013081 (-54.9%) | -0.003949 (-26.9%) | -0.002080 (-16.2%) |

## T4 NDCG@10 by activity segment (Rule B; total historical count)

| model | 1-2 | 3-4 | 5-9 | 10-19 | 20+ |
|---|---|---|---|---|---|
| itemknn_L200_g10_hl365 | 0.009488 | 0.009993 | 0.010772 | 0.013466 | 0.011025 |
| itemknn_L200_g10 | 0.009476 | 0.009646 | 0.010514 | 0.012373 | 0.009812 |
| preferred_implicit_als | 0.013271 | 0.014017 | 0.012449 | 0.011901 | 0.010198 |
| recent_popularity | 0.026753 | 0.023141 | 0.023887 | 0.022794 | 0.021558 |
| historical_popularity | 0.020173 | 0.013184 | 0.014172 | 0.014483 | 0.011302 |
| itemknn_L200_g10_hl365 [shuffled history] | 0.001628 | 0.001230 | 0.001818 | 0.002035 | 0.002214 |

Users per segment: 1-2: 7805, 3-4: 14517, 5-9: 17102, 10-19: 6914, 20+: 3246

## T5 Head / mid-tail / tail: target recall@10 / slot share@10 (Rule B)

| model | head | mid_tail | tail |
|---|---|---|---|
| itemknn_L200_g10_hl365 | 0.0434 / 0.281 | 0.0113 / 0.254 | 0.0040 / 0.465 |
| itemknn_L200_g10 | 0.0430 / 0.288 | 0.0111 / 0.264 | 0.0036 / 0.447 |
| preferred_implicit_als | 0.0773 / 0.901 | 0.0050 / 0.099 | 0.0000 / 0.000 |
| recent_popularity | 0.1452 / 1.000 | 0.0000 / 0.000 | 0.0000 / 0.000 |
| historical_popularity | 0.0936 / 1.000 | 0.0000 / 0.000 | 0.0000 / 0.000 |
| itemknn_L200_g10_hl365 [shuffled history] | 0.0125 / 0.259 | 0.0003 / 0.249 | 0.0001 / 0.492 |

Relevant targets: head: 25201, mid_tail: 46926, tail: 37757; catalog items: head: 611, mid_tail: 11628, tail: 48956

## T6 Cohort support

Rule B: 49584 users, 109884 relevant targets, catalog 61195. Rule A: {'num_users': 51086, 'total_relevant_targets': 114020, 'catalog_size': 61195}. Cold users (5,261) evaluated once via the verified Historical Popularity equivalence.

## T7 Candidate generation and fallback (Rule B)

| config | candidates/user p05/p50/p95 | no candidates | <5 | <10 | <20 | collab slots@5 | @10 | @20 | cand.-gen. target recall | users >=1 relevant cand. | share of hits@10 from collab slots |
|---|---|---|---|---|---|---|---|---|---|---|---|
| itemknn_L50_g0 | 50/194/819 | 0.052% | 0.105% | 0.202% | 0.571% | 99.927% | 99.880% | 99.741% | 3.82% | 7.10% | 99.05% |
| itemknn_L50_g10 | 50/190/786 | 0.052% | 0.105% | 0.202% | 0.571% | 99.927% | 99.880% | 99.741% | 7.25% | 12.80% | 99.71% |
| itemknn_L200_g0 | 152/614/2840 | 0.052% | 0.105% | 0.202% | 0.571% | 99.927% | 99.880% | 99.741% | 9.47% | 15.95% | 99.11% |
| itemknn_L200_g10 | 152/606/2705 | 0.052% | 0.105% | 0.202% | 0.571% | 99.927% | 99.880% | 99.741% | 14.19% | 22.91% | 99.71% |
| itemknn_L200_g10_hl90 | 152/606/2705 | 0.052% | 0.105% | 0.202% | 0.571% | 99.927% | 99.880% | 99.741% | 14.19% | 22.91% | 99.70% |
| itemknn_L200_g10_hl365 | 152/606/2705 | 0.052% | 0.105% | 0.202% | 0.571% | 99.927% | 99.880% | 99.741% | 14.19% | 22.91% | 99.72% |

## T8 Slots and retrieved targets by source (Rule B)

| config | K | slots | collaborative | shortfall fallback | no-history fallback | padding | hits | hits collab | hits shortfall | hits no-history |
|---|---|---|---|---|---|---|---|---|---|---|
| itemknn_L50_g0 | 5 | 247920 | 247739 | 181 | 0 | 0 | 337 | 336 | 1 | 0 |
| itemknn_L50_g0 | 10 | 495840 | 495247 | 593 | 0 | 0 | 529 | 524 | 5 | 0 |
| itemknn_L50_g0 | 20 | 991680 | 989107 | 2573 | 0 | 0 | 776 | 761 | 15 | 0 |
| itemknn_L50_g10 | 5 | 247920 | 247739 | 181 | 0 | 0 | 1117 | 1116 | 1 | 0 |
| itemknn_L50_g10 | 10 | 495840 | 495247 | 593 | 0 | 0 | 1700 | 1695 | 5 | 0 |
| itemknn_L50_g10 | 20 | 991680 | 989107 | 2573 | 0 | 0 | 2456 | 2441 | 15 | 0 |
| itemknn_L200_g0 | 5 | 247920 | 247739 | 181 | 0 | 0 | 346 | 345 | 1 | 0 |
| itemknn_L200_g0 | 10 | 495840 | 495247 | 593 | 0 | 0 | 559 | 554 | 5 | 0 |
| itemknn_L200_g0 | 20 | 991680 | 989107 | 2573 | 0 | 0 | 801 | 786 | 15 | 0 |
| itemknn_L200_g10 | 5 | 247920 | 247739 | 181 | 0 | 0 | 1131 | 1130 | 1 | 0 |
| itemknn_L200_g10 | 10 | 495840 | 495247 | 593 | 0 | 0 | 1742 | 1737 | 5 | 0 |
| itemknn_L200_g10 | 20 | 991680 | 989107 | 2573 | 0 | 0 | 2556 | 2541 | 15 | 0 |
| itemknn_L200_g10_hl90 | 5 | 247920 | 247739 | 181 | 0 | 0 | 1104 | 1103 | 1 | 0 |
| itemknn_L200_g10_hl90 | 10 | 495840 | 495247 | 593 | 0 | 0 | 1655 | 1650 | 5 | 0 |
| itemknn_L200_g10_hl90 | 20 | 991680 | 989107 | 2573 | 0 | 0 | 2384 | 2369 | 15 | 0 |
| itemknn_L200_g10_hl365 | 5 | 247920 | 247739 | 181 | 0 | 0 | 1172 | 1171 | 1 | 0 |
| itemknn_L200_g10_hl365 | 10 | 495840 | 495247 | 593 | 0 | 0 | 1774 | 1769 | 5 | 0 |
| itemknn_L200_g10_hl365 | 20 | 991680 | 989107 | 2573 | 0 | 0 | 2611 | 2596 | 15 | 0 |

## T9 Candidate generation by activity segment / item tier (itemknn_L200_g10_hl365, Rule B)

| segment | users | cand.-gen. target recall | no candidates | <10 candidates | mean candidates | top-10 fallback slot share |
|---|---|---|---|---|---|---|
| 1-2 | 7805 | 5.70% | 0.282% | 1.063% | 222 | 0.643% |
| 3-4 | 14517 | 9.60% | 0.028% | 0.103% | 446 | 0.058% |
| 5-9 | 17102 | 14.27% | 0.000% | 0.012% | 793 | 0.004% |
| 10-19 | 6914 | 21.68% | 0.000% | 0.000% | 1579 | 0.000% |
| 20+ | 3246 | 35.71% | 0.000% | 0.000% | 3930 | 0.000% |

| tier | targets | targets in candidate set | cand.-gen. target recall | top-10 collab slots | top-10 fallback slots |
|---|---|---|---|---|---|
| head | 25201 | 8500 | 33.73% | 138570 | 593 |
| mid_tail | 46926 | 5115 | 10.90% | 125886 | 0 |
| tail | 37757 | 1977 | 5.24% | 230791 | 0 |

## T10 Neighbour graphs

| graph | stored edges | items with >=1 neighbour | items at cap | median neighbours | support p50/p95/max of retained edges | edges with support 1 | edges without reverse edge | density | in-memory | dense equivalent |
|---|---|---|---|---|---|---|---|---|---|---|
| itemknn_L50_g0 | 2473186 | 60797 | 37166 | 50 | 1/1/514 | 96.44% | 28.98% | 6.60e-04 | 30.2 MB | 30.0 GB |
| itemknn_L50_g10 | 2473186 | 60797 | 37166 | 50 | 1/2/514 | 92.18% | 30.42% | 6.60e-04 | 30.2 MB | 30.0 GB |
| itemknn_L200_g0 | 5738656 | 60797 | 13772 | 70 | 1/1/514 | 96.25% | 22.69% | 1.53e-03 | 69.4 MB | 30.0 GB |
| itemknn_L200_g10 | 5738656 | 60797 | 13772 | 70 | 1/2/514 | 93.38% | 24.63% | 1.53e-03 | 69.4 MB | 30.0 GB |

Co-occurrence C=X^T X: 11480996 off-diagonal non-zeros, support p50/p95/p99/max = 1/2/3/514; 93.30% of off-diagonal pairs have support 1; items with positives: 60835 of 61195; CSR memory 139 MB; dense float64 would need 30.0 GB.

## T11 Temporal variants vs the exact anchor (Rule B)

| config | NDCG@10 | mean per-user diff vs anchor | users better | users worse | tied | Coverage@10 | shared top-10 items with anchor | identical top-10 |
|---|---|---|---|---|---|---|---|---|
| itemknn_L200_g10_hl90 | 0.010187 | -0.000123 | 1.14% | 1.04% | 97.82% | 0.8602 (anchor 0.8144) | 6.19 | 28.13% |
| itemknn_L200_g10_hl365 | 0.010734 | +0.000424 | 0.91% | 0.59% | 98.50% | 0.8329 (anchor 0.8144) | 7.73 | 37.44% |

### itemknn_L200_g10_hl90 vs anchor: by activity segment

| segment | users | anchor | itemknn_L200_g10_hl90 | diff | better | worse |
|---|---|---|---|---|---|---|
| 1-2 | 7805 | 0.009476 | 0.009331 | -0.000144 | 0.32% | 0.31% |
| 3-4 | 14517 | 0.009646 | 0.009781 | +0.000135 | 0.82% | 0.65% |
| 5-9 | 17102 | 0.010514 | 0.009875 | -0.000638 | 1.13% | 1.07% |
| 10-19 | 6914 | 0.012373 | 0.012189 | -0.000184 | 2.10% | 2.01% |
| 20+ | 3246 | 0.009812 | 0.011439 | +0.001627 | 2.53% | 2.28% |

by recency of the user's last historical positive (descriptive):

| recency | users | anchor | itemknn_L200_g10_hl90 | diff | better | worse |
|---|---|---|---|---|---|---|
| <=30d | 9883 | 0.014516 | 0.015216 | +0.000699 | 2.08% | 1.59% |
| 31-90d | 9309 | 0.012717 | 0.012563 | -0.000154 | 1.40% | 1.34% |
| 91-365d | 20680 | 0.010037 | 0.009550 | -0.000487 | 0.94% | 0.96% |
| >365d | 9712 | 0.004302 | 0.004149 | -0.000153 | 0.35% | 0.35% |

top-10 target hits by item tier:

| tier | targets | anchor hits | temporal hits | gained | lost |
|---|---|---|---|---|---|
| head | 25201 | 1084 | 1000 | 161 | 245 |
| mid_tail | 46926 | 522 | 507 | 85 | 100 |
| tail | 37757 | 136 | 148 | 40 | 28 |

### itemknn_L200_g10_hl365 vs anchor: by activity segment

| segment | users | anchor | itemknn_L200_g10_hl365 | diff | better | worse |
|---|---|---|---|---|---|---|
| 1-2 | 7805 | 0.009476 | 0.009488 | +0.000012 | 0.22% | 0.17% |
| 3-4 | 14517 | 0.009646 | 0.009993 | +0.000347 | 0.63% | 0.31% |
| 5-9 | 17102 | 0.010514 | 0.010772 | +0.000258 | 0.90% | 0.62% |
| 10-19 | 6914 | 0.012373 | 0.013466 | +0.001093 | 1.78% | 1.29% |
| 20+ | 3246 | 0.009812 | 0.011025 | +0.001213 | 2.03% | 1.26% |

by recency of the user's last historical positive (descriptive):

| recency | users | anchor | itemknn_L200_g10_hl365 | diff | better | worse |
|---|---|---|---|---|---|---|
| <=30d | 9883 | 0.014516 | 0.015933 | +0.001417 | 1.75% | 0.72% |
| 31-90d | 9309 | 0.012717 | 0.012978 | +0.000261 | 1.07% | 0.84% |
| 91-365d | 20680 | 0.010037 | 0.010235 | +0.000198 | 0.73% | 0.59% |
| >365d | 9712 | 0.004302 | 0.004356 | +0.000054 | 0.29% | 0.25% |

top-10 target hits by item tier:

| tier | targets | anchor hits | temporal hits | gained | lost |
|---|---|---|---|---|---|
| head | 25201 | 1084 | 1094 | 95 | 85 |
| mid_tail | 46926 | 522 | 529 | 44 | 37 |
| tail | 37757 | 136 | 151 | 28 | 13 |

## T12 Paired bootstrap (2000 replicates, seed 20261206; exploratory, post-selection, Rule B)

| comparison | mean per-user NDCG@10 diff | 95% percentile CI | bootstrap SE | first better | second better | tied |
|---|---|---|---|---|---|---|
| best_vs_recent_popularity | -0.013081 | [-0.014188, -0.012070] | 0.000541 | 2.69% | 6.65% | 90.66% |
| best_vs_preferred_implicit_als | -0.002080 | [-0.002796, -0.001406] | 0.000349 | 2.40% | 3.26% | 94.34% |
| best_vs_shuffled_history_control | +0.009062 | [+0.008454, +0.009737] | 0.000329 | 3.30% | 0.58% | 96.12% |
| supplementary_itemknn_L200_g10_hl90_vs_anchor | -0.000123 | [-0.000449, +0.000220] | 0.000167 | 1.14% | 1.04% | 97.82% |
| supplementary_itemknn_L200_g10_hl365_vs_anchor | +0.000424 | [+0.000239, +0.000631] | 0.000100 | 0.91% | 0.59% | 98.50% |
| supplementary_anchor_vs_recent_popularity_not_predeclared | -0.013505 | [-0.014620, -0.012521] | 0.000539 | 2.61% | 6.66% | 90.74% |

## T13 Shuffled-history control (best model; Rule B; seed 42)

| metric | original | shuffled |
|---|---|---|
| precision_at_10 | 0.003578 | 0.000674 |
| recall_at_10 | 0.015817 | 0.003066 |
| ndcg_at_5 | 0.008873 | 0.001081 |
| ndcg_at_10 | 0.010734 | 0.001672 |
| ndcg_at_20 | 0.012907 | 0.002521 |
| catalog_coverage_at_10 | 0.832862 | 0.904502 |

| quantity | original | shuffled |
|---|---|---|
| candidate-generation target recall | 14.19% | 7.62% |
| users with >=1 relevant candidate | 22.91% | 13.70% |
| median positive-score candidates/user | 606 | 610 |
| users with <10 candidates (fallback) | 0.202% | 0.202% |
| collaborative slot share @10 | 99.880% | 99.881% |
| hits@10 total / from collaborative slots | 1774 / 1769 | 334 / 331 |
| mean shared items in top-10, original vs shuffled | 0.11 |  |

| segment | original NDCG@10 | shuffled NDCG@10 | mean diff | original better | shuffled better | cand.-gen. recall orig | shuffled |
|---|---|---|---|---|---|---|---|
| 1-2 | 0.009488 | 0.001628 | +0.007860 | 3.34% | 0.68% | 5.70% | 2.74% |
| 3-4 | 0.009993 | 0.001230 | +0.008763 | 2.69% | 0.42% | 9.60% | 4.91% |
| 5-9 | 0.010772 | 0.001818 | +0.008954 | 3.12% | 0.63% | 14.27% | 7.79% |
| 10-19 | 0.013466 | 0.002035 | +0.011431 | 4.47% | 0.62% | 21.68% | 12.43% |
| 20+ | 0.011025 | 0.002214 | +0.008811 | 4.37% | 0.68% | 35.71% | 19.02% |

| tier | target recall@10 original | shuffled | cand.-gen. recall original | shuffled |
|---|---|---|---|---|
| head | 0.0434 | 0.0125 | 33.73% | 24.00% |
| mid_tail | 0.0113 | 0.0003 | 10.90% | 3.68% |
| tail | 0.0040 | 0.0001 | 5.24% | 1.58% |

## T14 Complementarity at K=10 (Rule B, 109884 targets; best ItemKNN hits 1774, recall@10 0.0161)

| other model | other hits | both | ItemKNN only | other only | union hits | union recall@10 | ItemKNN better (user NDCG) | other better | tied | shared top-10 items | ItemKNN-only hits by tier | other-only hits by tier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Recent Popularity | 3660 | 409 | 1365 | 3251 | 5025 | 0.0457 | 2.69% | 6.65% | 90.66% | 0.45 | head:685, mid_tail:529, tail:151 | head:3251, mid_tail:0, tail:0 |
| Preferred ALS | 2183 | 742 | 1032 | 1441 | 3215 | 0.0293 | 2.40% | 3.26% | 94.34% | 1.41 | head:485, mid_tail:396, tail:151 | head:1338, mid_tail:103, tail:0 |

Union recall@10 of ItemKNN, Recent Popularity and ALS: 0.0555.

## T15 Collaborative-only retrieval depth vs popularity (Rule B, target-level recall@N, no fallback)

| N | ItemKNN collaborative | Recent Pop | Historical Pop | union ItemKNN+Recent | users with hit ItemKNN | users with hit Recent | mean collaborative list length |
|---|---|---|---|---|---|---|---|
| 10 | 0.0161 | 0.0333 | 0.0215 | 0.0457 | 3.36% | 7.02% | 10.0 |
| 20 | 0.0236 | 0.0493 | 0.0431 | 0.0658 | 4.78% | 10.11% | 19.9 |
| 50 | 0.0374 | 0.0835 | 0.0723 | 0.1059 | 7.34% | 16.22% | 49.6 |
| 100 | 0.0531 | 0.1211 | 0.0972 | 0.1501 | 10.11% | 22.31% | 98.3 |
| 200 | 0.0726 | 0.1736 | 0.1381 | 0.2083 | 13.31% | 30.18% | 193.4 |
