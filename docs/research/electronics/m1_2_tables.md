# M1.2 consolidated tables (benchmark_id `20261203T222701Z_42e47b17`, snapshot dev_train_to_val, Validation only)

> **Historical report.** Supporting tables for a historical milestone. This document preserves the scientific record of a completed milestone. Some model selections or protocol interpretations were later superseded; see the Electronics and MovieLens final closures for the current consolidated conclusions.


## 0. Evaluation populations
| Cohort | Users | Relevant targets | Catalog |
|---|---|---|---|
| Rule B (primary) | 49584 | 109884 | 61195 |
| Rule A (secondary) | 51086 | 114020 | 61195 |
| Cold users (separate) | 5261 | 23109 | 61195 |

## 1. Ranking metrics — Rule B (primary)
| Model | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Coverage@10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Random | 0.00002 | 0.00008 | 0.00004 | 0.00003 | 0.00018 | 0.00008 | 0.00003 | 0.00034 | 0.00012 | 0.99972 |
| Historical Pop. | 0.00678 | 0.01334 | 0.01284 | 0.00476 | 0.01893 | 0.01468 | 0.00478 | 0.04187 | 0.02158 | 0.00029 |
| Recent Pop. (90d) | 0.01033 | 0.02403 | 0.02009 | 0.00738 | 0.03448 | 0.02381 | 0.00546 | 0.04901 | 0.02835 | 0.00026 |

Oracle P@5/10/20 = 0.4068/0.2172/0.1105; analytical expected-random P@K = 3.622e-05 (all K)

## 1. Ranking metrics — Rule A (secondary)
| Model | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Coverage@10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Random | 0.00002 | 0.00007 | 0.00003 | 0.00003 | 0.00017 | 0.00007 | 0.00003 | 0.00033 | 0.00012 | 0.99975 |
| Historical Pop. | 0.00679 | 0.01329 | 0.01278 | 0.00480 | 0.01899 | 0.01467 | 0.00482 | 0.04192 | 0.02158 | 0.00029 |
| Recent Pop. (90d) | 0.01036 | 0.02395 | 0.02010 | 0.00742 | 0.03434 | 0.02381 | 0.00548 | 0.04886 | 0.02835 | 0.00026 |

Oracle P@5/10/20 = 0.4099/0.2188/0.1113; analytical expected-random P@K = 3.648e-05 (all K)

## 1. Ranking metrics — Cold users (separate)
| Model | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Coverage@10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Random | 0.00004 | 0.00006 | 0.00003 | 0.00002 | 0.00006 | 0.00003 | 0.00005 | 0.00019 | 0.00009 | 0.57709 |
| Historical Pop. | 0.01612 | 0.01753 | 0.02104 | 0.01102 | 0.02400 | 0.02249 | 0.00969 | 0.04250 | 0.02961 | 0.00016 |
| Recent Pop. (90d) | 0.01916 | 0.02221 | 0.02513 | 0.01323 | 0.03104 | 0.02767 | 0.01058 | 0.04814 | 0.03430 | 0.00016 |

Oracle P@5/10/20 = 0.7332/0.4245/0.2186; analytical expected-random P@K = 7.178e-05 (all K)

## 2. Historical vs Recent popularity (Rule B)
| Metric | Historical | Recent | Δ (R−H) | Relative |
|---|---|---|---|---|
| Precision@5 | 0.00678 | 0.01033 | 0.00355 | +52.3% |
| Recall@5 | 0.01334 | 0.02403 | 0.01070 | +80.2% |
| NDCG@5 | 0.01284 | 0.02009 | 0.00725 | +56.5% |
| Precision@10 | 0.00476 | 0.00738 | 0.00262 | +55.2% |
| Recall@10 | 0.01893 | 0.03448 | 0.01555 | +82.1% |
| NDCG@10 | 0.01468 | 0.02381 | 0.00913 | +62.2% |
| Precision@20 | 0.00478 | 0.00546 | 0.00068 | +14.2% |
| Recall@20 | 0.04187 | 0.04901 | 0.00715 | +17.1% |
| NDCG@20 | 0.02158 | 0.02835 | 0.00677 | +31.4% |

## 3. Improvement over Random (Rule B)
P ratio uses the analytical expected-random precision; NDCG ratio uses the observed Random run (very low power; see §8).
| K | Model | Precision | P / expected-random | NDCG | NDCG / Random-run |
|---|---|---|---|---|---|
| 5 | Random | 0.000024 | 0.7× | 0.000036 | 1× |
| 5 | Historical Pop. | 0.006780 | 187.2× | 0.012836 | 357× |
| 5 | Recent Pop. (90d) | 0.010326 | 285.1× | 0.020086 | 559× |
| 10 | Random | 0.000034 | 0.9× | 0.000076 | 1× |
| 10 | Historical Pop. | 0.004758 | 131.4× | 0.014683 | 194× |
| 10 | Recent Pop. (90d) | 0.007381 | 203.8× | 0.023815 | 314× |
| 20 | Random | 0.000032 | 0.9× | 0.000123 | 1× |
| 20 | Historical Pop. | 0.004780 | 132.0× | 0.021580 | 175× |
| 20 | Recent Pop. (90d) | 0.005459 | 150.7× | 0.028348 | 230× |

## 4. Activity segments (Rule B, @10; segment = bucket of TOTAL historical review count, all ratings; corrected label in M2a)
| Segment | Users | Share | Targets | Oracle P@10 | Hist P | Hist R | Hist NDCG | Recent P | Recent R | Recent NDCG |
|---|---|---|---|---|---|---|---|---|---|---|
| 1-2 | 7805 | 15.7% | 24348 | 0.3058 | 0.00788 | 0.02478 | 0.02017 | 0.01015 | 0.03494 | 0.02675 |
| 3-4 | 14517 | 29.3% | 27752 | 0.1893 | 0.00393 | 0.01741 | 0.01318 | 0.00655 | 0.03335 | 0.02314 |
| 5-9 | 17102 | 34.5% | 32227 | 0.1851 | 0.00411 | 0.01933 | 0.01417 | 0.00658 | 0.03621 | 0.02389 |
| 10-19 | 6914 | 13.9% | 15581 | 0.2200 | 0.00448 | 0.01774 | 0.01448 | 0.00732 | 0.03443 | 0.02279 |
| 20+ | 3246 | 6.5% | 9976 | 0.2923 | 0.00493 | 0.01214 | 0.01130 | 0.00881 | 0.02946 | 0.02156 |

## 5. Warm-item popularity tiers (Rule B, K=10)
| Model | Tier | Catalog items | Relevant targets | Retrieved | Target-level recall | Slot share |
|---|---|---|---|---|---|---|
| Random | head | 611 | 25201 | 8 | 0.0003 | 0.99% |
| Random | mid_tail | 11628 | 46926 | 5 | 0.0001 | 19.06% |
| Random | tail | 48956 | 37757 | 4 | 0.0001 | 79.96% |
| Historical Pop. | head | 611 | 25201 | 2359 | 0.0936 | 100.00% |
| Historical Pop. | mid_tail | 11628 | 46926 | 0 | 0.0000 | 0.00% |
| Historical Pop. | tail | 48956 | 37757 | 0 | 0.0000 | 0.00% |
| Recent Pop. (90d) | head | 611 | 25201 | 3660 | 0.1452 | 100.00% |
| Recent Pop. (90d) | mid_tail | 11628 | 46926 | 0 | 0.0000 | 0.00% |
| Recent Pop. (90d) | tail | 48956 | 37757 | 0 | 0.0000 | 0.00% |

Share of Rule B relevant targets by tier:

| Tier | Target share |
|---|---|
| head | 22.9% |
| mid_tail | 42.7% |
| tail | 34.4% |

## 6. Catalog coverage@10
| Model | Rule B (primary) | Rule A (secondary) | Cold users (separate) |
|---|---|---|---|
| Random | 0.99972 (~61178 items) | 0.99975 (~61180 items) | 0.57709 (~35315 items) |
| Historical Pop. | 0.00029 (~18 items) | 0.00029 (~18 items) | 0.00016 (~10 items) |
| Recent Pop. (90d) | 0.00026 (~16 items) | 0.00026 (~16 items) | 0.00016 (~10 items) |

## 7. Warm (Rule B) vs cold users — normalised by oracle bound & target density
| Model | Metric | Warm P | Cold P | Warm oracle | Cold oracle | Warm P/oracle | Cold P/oracle | Warm targets/user | Cold targets/user |
|---|---|---|---|---|---|---|---|---|---|
| Historical Pop. | P@10 | 0.00476 | 0.01102 | 0.2172 | 0.4245 | 2.19% | 2.60% | 2.22 | 4.39 |
| Recent Pop. (90d) | P@10 | 0.00738 | 0.01323 | 0.2172 | 0.4245 | 3.40% | 3.12% | 2.22 | 4.39 |

## 8. Random sanity check (observed vs analytical hits; seed 42 and 20 extra seeds)
| Cohort | K | Observed hits (seed 42) | Expected | SD | z | In 95% interval | Mean hits (20 seeds) | Empirical SD | z of mean |
|---|---|---|---|---|---|---|---|---|---|
| Rule B (primary) | 5 | 6 | 8.98 | 3.00 | -0.99 | True | 9.05 | 3.28 | 0.11 |
| Rule B (primary) | 10 | 17 | 17.96 | 4.24 | -0.23 | True | 18.10 | 4.01 | 0.15 |
| Rule B (primary) | 20 | 32 | 35.92 | 5.99 | -0.65 | True | 36.85 | 5.92 | 0.70 |
| Rule A (secondary) | 5 | 6 | 9.32 | 3.05 | -1.09 | True | 9.40 | 3.30 | 0.12 |
| Rule A (secondary) | 10 | 17 | 18.63 | 4.32 | -0.38 | True | 18.65 | 4.17 | 0.02 |
| Rule A (secondary) | 20 | 33 | 37.27 | 6.10 | -0.70 | True | 38.25 | 6.13 | 0.72 |
| Cold users (separate) | 5 | 1 | 1.89 | 1.37 | -0.65 | True | 2.25 | 1.62 | 1.18 |
| Cold users (separate) | 10 | 1 | 3.78 | 1.94 | -1.43 | True | 4.40 | 1.90 | 1.44 |
| Cold users (separate) | 20 | 5 | 7.55 | 2.75 | -0.93 | True | 8.60 | 2.35 | 1.70 |

## 9. Rating baselines (Validation, common warm-pair population, n = 139795)
| Model | λ | RMSE (clipped) | MAE (clipped) | RMSE (unclipped) | Clipped frac | Iterations | Converged | Fit+eval s |
|---|---|---|---|---|---|---|---|---|
| Global Mean | – | 1.15689 | 0.92060 | 1.15689 | 0.00% | – | – | 0.02 |
| User+Item Bias | 1 | 1.12928 | 0.80421 | 1.13717 | 11.59% | 45 | True | 0.49 |
| User+Item Bias | 5 | 1.08466 | 0.80308 | 1.08500 | 2.17% | 17 | True | 0.20 |
| User+Item Bias | 20 | 1.09334 | 0.83122 | 1.09334 | 0.13% | 9 | True | 0.11 |
| User+Item Bias | 50 | 1.10920 | 0.85263 | 1.10920 | 0.01% | 7 | True | 0.09 |

Selected λ = 5 (min clipped Validation RMSE). Improvement over Global Mean: RMSE +0.07223 (6.24%), MAE +0.11752 (12.77%).

### Convergence & bias summaries (rule: max |Δbias| < 1e-6, cap 500)
| λ | Iter | Converged | Final max|Δ| | Objective monotone | J initial | J final | Final rel ΔJ | Train RMSE | σ(b_u) | σ(b_i) | b_u range | b_i range | Fit FP warnings |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 45 | True | 8.731e-07 | True | 1924553.8 | 1247967.6 | 1.007e-12 | 0.9343 | 0.552 | 0.500 | [-2.95, 1.88] | [-2.80, 1.51] | 414 |
| 5 | 17 | True | 9.609e-07 | True | 1924553.8 | 1425029.9 | 3.327e-13 | 0.9751 | 0.339 | 0.349 | [-2.21, 1.23] | [-2.11, 0.76] | 162 |
| 20 | 9 | True | 6.494e-07 | True | 1924553.8 | 1628665.6 | 9.035e-14 | 1.0520 | 0.154 | 0.200 | [-1.34, 0.61] | [-1.39, 0.62] | 90 |
| 50 | 7 | True | 2.483e-07 | True | 1924553.8 | 1738673.7 | 8.035e-15 | 1.1019 | 0.077 | 0.123 | [-1.03, 0.44] | [-1.19, 0.61] | 72 |

## 10. Reproducibility across two full benchmark executions
benchmark `20261203T222701Z_42e47b17` vs `20261203T222559Z_5ba9f2b9`: max absolute metric difference = 0.000e+00 (over 14 compared metric blocks).

## 11. Ranking timings (s) and recorded FP warnings
| Model | Recommend (3 cohorts) | Evaluate | FP warnings |
|---|---|---|---|
| Random | 0.97 | 0.34 | 0 |
| Historical Pop. | 0.25 | 0.32 | 0 |
| Recent Pop. (90d) | 0.24 | 0.32 | 0 |
