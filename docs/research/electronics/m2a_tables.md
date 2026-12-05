# M2a consolidated tables — benchmark `M2A_20261203T224805Z_6b8e6b22` (snapshot `dev_train_to_val`, Validation only)

> **Historical report.** Supporting tables for a historical milestone. This document preserves the scientific record of a completed milestone. Some model selections or protocol interpretations were later superseded; see the Electronics and MovieLens final closures for the current consolidated conclusions.


## 1. Attempted configurations (declared grid, in predeclared order)
| # | Config | Family | Rank | regParam | alpha | Status | Run id | MLflow run | Failure |
|---|---|---|---|---|---|---|---|---|---|
| 1 | als_explicit_r32_reg0.05 | explicit | 32 | 0.05 | inactive | ok | 20261203T225654Z_2ef06130 | f581fde6e614485c8371198ec34f1381 |  |
| 2 | als_explicit_r32_reg0.2 | explicit | 32 | 0.2 | inactive | ok | 20261203T225721Z_73cb9152 | 3006851f95694c9a975ccbc630a99b82 |  |
| 3 | als_explicit_r32_reg0.8 | explicit | 32 | 0.8 | inactive | ok | 20261203T225741Z_6396109f | e4c93b9cf5fc4503826236f77fcd0be4 |  |
| 4 | als_explicit_r64_reg0.05 | explicit | 64 | 0.05 | inactive | ok | 20261203T225809Z_a511c196 | 75c2bccc378a466bbdb0fa73b4897013 |  |
| 5 | als_explicit_r64_reg0.2 | explicit | 64 | 0.2 | inactive | ok | 20261203T224944Z_3fc2066f | 4df51b18638243c5afbbf889ca2f6720 |  |
| 6 | als_explicit_r64_reg0.8 | explicit | 64 | 0.8 | inactive | ok | 20261203T225829Z_fe6bd011 | 0bd2ed624e324b51ba25f2a8bf86118d |  |
| 7 | als_implicit_r32_reg0.05_a10 | implicit | 32 | 0.05 | 10 | ok | 20261203T225852Z_9010a194 | 33cd9d7715d34ff2b13d1ba3e9bd176c |  |
| 8 | als_implicit_r32_reg0.05_a40 | implicit | 32 | 0.05 | 40 | ok | 20261203T225914Z_c467fdfa | 1261e82f1a6b41b1a5618bf2b2949f8d |  |
| 9 | als_implicit_r32_reg0.2_a10 | implicit | 32 | 0.2 | 10 | ok | 20261203T225936Z_d1892cf4 | 3691b7da19c74d5198d877444df3f92b |  |
| 10 | als_implicit_r32_reg0.2_a40 | implicit | 32 | 0.2 | 40 | ok | 20261203T225959Z_edffc5af | 28c27d248425454e9351ba6fa15ff09f |  |
| 11 | als_implicit_r64_reg0.05_a10 | implicit | 64 | 0.05 | 10 | ok | 20261203T230022Z_b53f4896 | 4456be0a35dd493db8db5a429bc111b3 |  |
| 12 | als_implicit_r64_reg0.05_a40 | implicit | 64 | 0.05 | 40 | ok | 20261203T230045Z_5d86705f | 31edb8a8c0b246e395c59e8ad639ec76 |  |
| 13 | als_implicit_r64_reg0.2_a10 | implicit | 64 | 0.2 | 10 | ok | 20261203T225007Z_08810808 | db7107f50bee46339de4adabe643df14 |  |
| 14 | als_implicit_r64_reg0.2_a40 | implicit | 64 | 0.2 | 40 | ok | 20261203T230108Z_ba451f10 | 0a767e3a5e5b477dad19e4c798a32402 |  |

Declared 14, ok 14, failed 0, not run 0. Search-space declaration sha256 matches file: True.

## 2. Ranking results — Rule B (primary, 49,584 users)
(★ = best of its family by Rule B NDCG@10)
| Model | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Cov@10 | ΔNDCG@10 vs Recent | Rel. lift |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Random | 0.00002 | 0.00008 | 0.00004 | 0.00003 | 0.00018 | 0.00008 | 0.00003 | 0.00034 | 0.00012 | 0.99972 | -0.02374 | -99.7% |
| Historical Pop. | 0.00678 | 0.01334 | 0.01284 | 0.00476 | 0.01893 | 0.01468 | 0.00478 | 0.04187 | 0.02158 | 0.00029 | -0.00913 | -38.3% |
| **Recent Pop. (frozen ref.)** | 0.01033 | 0.02403 | 0.02009 | 0.00738 | 0.03448 | 0.02381 | 0.00546 | 0.04901 | 0.02835 | 0.00026 | +0.00000 | +0.0% |
| als_explicit_r32_reg0.05 | 0.00002 | 0.00006 | 0.00005 | 0.00003 | 0.00014 | 0.00008 | 0.00003 | 0.00033 | 0.00014 | 0.16993 | -0.02373 | -99.7% |
| als_explicit_r32_reg0.2 | 0.00003 | 0.00006 | 0.00005 | 0.00004 | 0.00021 | 0.00010 | 0.00003 | 0.00033 | 0.00014 | 0.23530 | -0.02371 | -99.6% |
| als_explicit_r32_reg0.8 | 0.00003 | 0.00011 | 0.00007 | 0.00003 | 0.00015 | 0.00009 | 0.00005 | 0.00051 | 0.00020 | 0.00206 | -0.02373 | -99.6% |
| als_explicit_r64_reg0.05 ★ | 0.00008 | 0.00024 | 0.00020 | 0.00005 | 0.00029 | 0.00022 | 0.00004 | 0.00041 | 0.00026 | 0.15191 | -0.02359 | -99.1% |
| als_explicit_r64_reg0.2 | 0.00005 | 0.00012 | 0.00008 | 0.00006 | 0.00030 | 0.00014 | 0.00005 | 0.00049 | 0.00020 | 0.20835 | -0.02367 | -99.4% |
| als_explicit_r64_reg0.8 | 0.00003 | 0.00011 | 0.00007 | 0.00003 | 0.00017 | 0.00009 | 0.00005 | 0.00048 | 0.00019 | 0.00155 | -0.02372 | -99.6% |
| als_implicit_r32_reg0.05_a10 | 0.00557 | 0.01203 | 0.01019 | 0.00443 | 0.01919 | 0.01275 | 0.00343 | 0.02957 | 0.01592 | 0.00969 | -0.01106 | -46.5% |
| als_implicit_r32_reg0.05_a40 | 0.00526 | 0.01137 | 0.00971 | 0.00425 | 0.01827 | 0.01221 | 0.00333 | 0.02883 | 0.01542 | 0.01830 | -0.01161 | -48.7% |
| als_implicit_r32_reg0.2_a10 | 0.00559 | 0.01222 | 0.01018 | 0.00441 | 0.01901 | 0.01263 | 0.00341 | 0.02940 | 0.01580 | 0.01003 | -0.01119 | -47.0% |
| als_implicit_r32_reg0.2_a40 | 0.00527 | 0.01136 | 0.00973 | 0.00424 | 0.01816 | 0.01219 | 0.00333 | 0.02864 | 0.01540 | 0.01822 | -0.01162 | -48.8% |
| als_implicit_r64_reg0.05_a10 | 0.00547 | 0.01186 | 0.01022 | 0.00419 | 0.01815 | 0.01242 | 0.00330 | 0.02909 | 0.01570 | 0.01672 | -0.01139 | -47.8% |
| als_implicit_r64_reg0.05_a40 ★ | 0.00568 | 0.01189 | 0.01033 | 0.00440 | 0.01899 | 0.01281 | 0.00329 | 0.02847 | 0.01569 | 0.03173 | -0.01100 | -46.2% |
| als_implicit_r64_reg0.2_a10 | 0.00547 | 0.01178 | 0.01020 | 0.00418 | 0.01819 | 0.01244 | 0.00328 | 0.02891 | 0.01568 | 0.01706 | -0.01137 | -47.8% |
| als_implicit_r64_reg0.2_a40 | 0.00565 | 0.01190 | 0.01033 | 0.00436 | 0.01891 | 0.01276 | 0.00329 | 0.02862 | 0.01570 | 0.03209 | -0.01105 | -46.4% |

## 2. Ranking results — Rule A (secondary, 51,086 users)
(★ = best of its family by Rule B NDCG@10)
| Model | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Cov@10 | ΔNDCG@10 vs Recent | Rel. lift |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Random | 0.00002 | 0.00007 | 0.00003 | 0.00003 | 0.00017 | 0.00007 | 0.00003 | 0.00033 | 0.00012 | 0.99975 | -0.02374 | -99.7% |
| Historical Pop. | 0.00679 | 0.01329 | 0.01278 | 0.00480 | 0.01899 | 0.01467 | 0.00482 | 0.04192 | 0.02158 | 0.00029 | -0.00914 | -38.4% |
| **Recent Pop. (frozen ref.)** | 0.01036 | 0.02395 | 0.02010 | 0.00742 | 0.03434 | 0.02381 | 0.00548 | 0.04886 | 0.02835 | 0.00026 | -0.00000 | -0.0% |
| als_explicit_r32_reg0.05 | 0.00003 | 0.00006 | 0.00005 | 0.00003 | 0.00014 | 0.00008 | 0.00003 | 0.00033 | 0.00014 | 0.17268 | -0.02373 | -99.6% |
| als_explicit_r32_reg0.2 | 0.00004 | 0.00007 | 0.00005 | 0.00004 | 0.00020 | 0.00010 | 0.00003 | 0.00033 | 0.00013 | 0.23925 | -0.02371 | -99.6% |
| als_explicit_r32_reg0.8 | 0.00003 | 0.00012 | 0.00008 | 0.00003 | 0.00017 | 0.00010 | 0.00005 | 0.00052 | 0.00020 | 0.00211 | -0.02372 | -99.6% |
| als_explicit_r64_reg0.05 ★ | 0.00008 | 0.00024 | 0.00020 | 0.00005 | 0.00029 | 0.00022 | 0.00004 | 0.00041 | 0.00026 | 0.15575 | -0.02359 | -99.1% |
| als_explicit_r64_reg0.2 | 0.00005 | 0.00012 | 0.00008 | 0.00006 | 0.00030 | 0.00014 | 0.00005 | 0.00048 | 0.00020 | 0.21356 | -0.02367 | -99.4% |
| als_explicit_r64_reg0.8 | 0.00003 | 0.00012 | 0.00008 | 0.00003 | 0.00018 | 0.00010 | 0.00005 | 0.00049 | 0.00019 | 0.00167 | -0.02372 | -99.6% |
| als_implicit_r32_reg0.05_a10 | 0.00562 | 0.01202 | 0.01021 | 0.00448 | 0.01924 | 0.01280 | 0.00350 | 0.02998 | 0.01609 | 0.00969 | -0.01102 | -46.3% |
| als_implicit_r32_reg0.05_a40 | 0.00531 | 0.01138 | 0.00974 | 0.00430 | 0.01835 | 0.01227 | 0.00342 | 0.02927 | 0.01560 | 0.01830 | -0.01155 | -48.5% |
| als_implicit_r32_reg0.2_a10 | 0.00563 | 0.01222 | 0.01020 | 0.00446 | 0.01907 | 0.01268 | 0.00349 | 0.02982 | 0.01597 | 0.01003 | -0.01114 | -46.8% |
| als_implicit_r32_reg0.2_a40 | 0.00533 | 0.01138 | 0.00976 | 0.00429 | 0.01824 | 0.01225 | 0.00341 | 0.02908 | 0.01558 | 0.01822 | -0.01156 | -48.6% |
| als_implicit_r64_reg0.05_a10 | 0.00552 | 0.01186 | 0.01023 | 0.00425 | 0.01823 | 0.01248 | 0.00338 | 0.02952 | 0.01588 | 0.01672 | -0.01134 | -47.6% |
| als_implicit_r64_reg0.05_a40 ★ | 0.00572 | 0.01189 | 0.01034 | 0.00445 | 0.01904 | 0.01286 | 0.00337 | 0.02892 | 0.01587 | 0.03173 | -0.01096 | -46.0% |
| als_implicit_r64_reg0.2_a10 | 0.00552 | 0.01178 | 0.01022 | 0.00424 | 0.01827 | 0.01250 | 0.00337 | 0.02934 | 0.01585 | 0.01706 | -0.01132 | -47.5% |
| als_implicit_r64_reg0.2_a40 | 0.00569 | 0.01190 | 0.01035 | 0.00441 | 0.01896 | 0.01281 | 0.00338 | 0.02906 | 0.01588 | 0.03209 | -0.01101 | -46.2% |

Rule B oracle P@5/10/20 = 0.4068/0.2172/0.1105; expected-random P@K = 3.622e-05.

Cold users (5,261; no factor for either family -> Historical Popularity fallback, reused from M1.2 run `20261203T222720Z_8e2d5682`): NDCG@10 0.02249, P@10 0.01102, R@10 0.02400. Engine-path equivalence checks: {"als_explicit": {"all_slots_are_user_fallback": true, "max_abs_metric_difference_vs_stored_historical_popularity": 0.0, "checked_with_config": "als_explicit_r64_reg0.2"}, "als_implicit": {"all_slots_are_user_fallback": true, "max_abs_metric_difference_vs_stored_historical_popularity": 0.0, "checked_with_config": "als_implicit_r64_reg0.2_a10"}}

## 3. Explicit ALS rating results (n = 139,795 common warm pairs; ◆ = selected by clipped RMSE)
| Model | rank/reg | RMSE (clipped) | MAE (clipped) | RMSE (unclipped) | Clipped frac | Missing | RMSE vs GM | RMSE vs Bias | Train RMSE | Gen. gap |
|---|---|---|---|---|---|---|---|---|---|---|
| Global Mean | – | 1.15689 | 0.92060 | 1.15689 | 0.00% | 0 | – | – | – | – |
| User+Item Bias λ=5 | – | 1.08466 | 0.80308 | 1.08500 | 2.17% | 0 | – | – | – | – |
| als_explicit_r32_reg0.05 | 32/0.05 | 1.75454 | 1.45879 | 1.78106 | 6.80% | 0 | +51.7% | +61.8% | 0.1524 | 1.6022 |
| als_explicit_r32_reg0.2 | 32/0.2 | 1.42232 | 1.15933 | 1.43404 | 2.28% | 0 | +22.9% | +31.1% | 0.4809 | 0.9415 |
| als_explicit_r32_reg0.8 | 32/0.8 | 1.44288 | 1.23442 | 1.44869 | 1.65% | 0 | +24.7% | +33.0% | 1.2301 | 0.2128 |
| als_explicit_r64_reg0.05 | 64/0.05 | 1.65358 | 1.37711 | 1.67286 | 5.26% | 0 | +42.9% | +52.5% | 0.1291 | 1.5244 |
| als_explicit_r64_reg0.2 ◆ | 64/0.2 | 1.41718 | 1.16041 | 1.42901 | 2.11% | 0 | +22.5% | +30.7% | 0.4663 | 0.9509 |
| als_explicit_r64_reg0.8 | 64/0.8 | 1.44279 | 1.23430 | 1.44889 | 1.65% | 0 | +24.7% | +33.0% | 1.2301 | 0.2127 |

## 4. Explicit ALS: RMSE vs ranking
| Config | RMSE | NDCG@10 (Rule B) | Cov@10 |
|---|---|---|---|
| als_explicit_r32_reg0.05 | 1.75454 | 0.000081 | 0.1699 |
| als_explicit_r32_reg0.2 | 1.42232 | 0.000100 | 0.2353 |
| als_explicit_r32_reg0.8 | 1.44288 | 0.000088 | 0.0021 |
| als_explicit_r64_reg0.05 | 1.65358 | 0.000220 | 0.1519 |
| als_explicit_r64_reg0.2 | 1.41718 | 0.000143 | 0.2084 |
| als_explicit_r64_reg0.8 | 1.44279 | 0.000092 | 0.0016 |

Rank by RMSE (best first): ['als_explicit_r64_reg0.2', 'als_explicit_r32_reg0.2', 'als_explicit_r64_reg0.8', 'als_explicit_r32_reg0.8', 'als_explicit_r64_reg0.05', 'als_explicit_r32_reg0.05']

Rank by NDCG@10 (best first): ['als_explicit_r64_reg0.05', 'als_explicit_r64_reg0.2', 'als_explicit_r32_reg0.2', 'als_explicit_r64_reg0.8', 'als_explicit_r32_reg0.8', 'als_explicit_r32_reg0.05']

## 5. Explicit ALS hyper-parameter table (Rule B)
| rank | regParam | alpha | NDCG@10 | R@10 | P@10 | Cov@10 | RMSE |
|---|---|---|---|---|---|---|---|
| 32 | 0.05 | – | 0.00008 | 0.00014 | 0.00003 | 0.1699 | 1.75454 |
| 32 | 0.2 | – | 0.00010 | 0.00021 | 0.00004 | 0.2353 | 1.42232 |
| 32 | 0.8 | – | 0.00009 | 0.00015 | 0.00003 | 0.0021 | 1.44288 |
| 64 | 0.05 | – | 0.00022 | 0.00029 | 0.00005 | 0.1519 | 1.65358 |
| 64 | 0.2 | – | 0.00014 | 0.00030 | 0.00006 | 0.2084 | 1.41718 |
| 64 | 0.8 | – | 0.00009 | 0.00017 | 0.00003 | 0.0016 | 1.44279 |

## 5. Implicit ALS hyper-parameter table (Rule B)
| rank | regParam | alpha | NDCG@10 | R@10 | P@10 | Cov@10 |
|---|---|---|---|---|---|---|
| 32 | 0.05 | 10 | 0.01275 | 0.01919 | 0.00443 | 0.0097 |
| 32 | 0.05 | 40 | 0.01221 | 0.01827 | 0.00425 | 0.0183 |
| 32 | 0.2 | 10 | 0.01263 | 0.01901 | 0.00441 | 0.0100 |
| 32 | 0.2 | 40 | 0.01219 | 0.01816 | 0.00424 | 0.0182 |
| 64 | 0.05 | 10 | 0.01242 | 0.01815 | 0.00419 | 0.0167 |
| 64 | 0.05 | 40 | 0.01281 | 0.01899 | 0.00440 | 0.0317 |
| 64 | 0.2 | 10 | 0.01244 | 0.01819 | 0.00418 | 0.0171 |
| 64 | 0.2 | 40 | 0.01276 | 0.01891 | 0.00436 | 0.0321 |

## 6. Provisional Validation selections (pending M2b authorization)
| Task / family | Config | Value | Abs. diff vs reference | Relative | At grid boundary | Run id |
|---|---|---|---|---|---|---|
| ranking / als_explicit | als_explicit_r64_reg0.05 | 0.00022 | -0.02359 | -99.1% | {"rank": true, "regParam": true} | 20261203T225809Z_a511c196 |
| ranking / als_implicit | als_implicit_r64_reg0.05_a40 | 0.01281 | -0.01100 | -46.2% | {"rank": true, "regParam": true, "alpha": true} | 20261203T230045Z_5d86705f |
| rating / als_explicit | als_explicit_r64_reg0.2 | RMSE 1.41718 | +0.33251 vs bias | +30.7% | {"rank": true, "regParam": false} | 20261203T224944Z_3fc2066f |

(rank has only two declared values, so it is always at a boundary; regParam / alpha flags are the informative ones.)

## 7. NDCG@10 by user activity segment (Rule B; segments = total historical review count, all ratings)
| Segment | Users | Share | Oracle P@10 | Historical Pop. | Recent Pop. | Implicit als_implicit_r64_reg0.05_a40 | Explicit als_explicit_r64_reg0.05 | Implicit best vs Recent |
|---|---|---|---|---|---|---|---|---|
| 1-2 | 7805 | 15.7% | 0.3058 | 0.02017 | 0.02675 | 0.01327 | 0.00024 | -50.4% |
| 3-4 | 14517 | 29.3% | 0.1893 | 0.01318 | 0.02314 | 0.01402 | 0.00031 | -39.4% |
| 5-9 | 17102 | 34.5% | 0.1851 | 0.01417 | 0.02389 | 0.01245 | 0.00021 | -47.9% |
| 10-19 | 6914 | 13.9% | 0.2200 | 0.01448 | 0.02279 | 0.01190 | 0.00014 | -47.8% |
| 20+ | 3246 | 6.5% | 0.2923 | 0.01130 | 0.02156 | 0.01020 | 0.00000 | -52.7% |

### 7b. NDCG@10 by activity segment — every configuration
| Config | 1-2 | 3-4 | 5-9 | 10-19 | 20+ |
|---|---|---|---|---|---|
| als_explicit_r32_reg0.05 | 0.00006 | 0.00020 | 0.00002 | 0.00003 | 0.00000 |
| als_explicit_r32_reg0.2 | 0.00009 | 0.00013 | 0.00004 | 0.00021 | 0.00008 |
| als_explicit_r32_reg0.8 | 0.00009 | 0.00011 | 0.00010 | 0.00004 | 0.00000 |
| als_explicit_r64_reg0.05 | 0.00024 | 0.00031 | 0.00021 | 0.00014 | 0.00000 |
| als_explicit_r64_reg0.2 | 0.00018 | 0.00010 | 0.00012 | 0.00029 | 0.00003 |
| als_explicit_r64_reg0.8 | 0.00009 | 0.00011 | 0.00011 | 0.00004 | 0.00000 |
| als_implicit_r32_reg0.05_a10 | 0.01412 | 0.01314 | 0.01275 | 0.01182 | 0.00972 |
| als_implicit_r32_reg0.05_a40 | 0.01300 | 0.01284 | 0.01185 | 0.01171 | 0.01039 |
| als_implicit_r32_reg0.2_a10 | 0.01404 | 0.01326 | 0.01263 | 0.01134 | 0.00913 |
| als_implicit_r32_reg0.2_a40 | 0.01300 | 0.01277 | 0.01201 | 0.01159 | 0.00985 |
| als_implicit_r64_reg0.05_a10 | 0.01260 | 0.01287 | 0.01300 | 0.01060 | 0.01082 |
| als_implicit_r64_reg0.05_a40 | 0.01327 | 0.01402 | 0.01245 | 0.01190 | 0.01020 |
| als_implicit_r64_reg0.2_a10 | 0.01260 | 0.01282 | 0.01309 | 0.01064 | 0.01078 |
| als_implicit_r64_reg0.2_a40 | 0.01322 | 0.01390 | 0.01254 | 0.01163 | 0.01018 |

## 8. Item-popularity tiers (Rule B, K=10; head = top 1%, mid-tail = next 19%, tail = 80%)
| Model | Tier | Relevant targets | Retrieved | Target-level recall | Slot share |
|---|---|---|---|---|---|
| Random | head | 25201 | 8 | 0.0003 | 0.99% |
| Random | mid_tail | 46926 | 5 | 0.0001 | 19.06% |
| Random | tail | 37757 | 4 | 0.0001 | 79.96% |
| Historical Pop. | head | 25201 | 2359 | 0.0936 | 100.00% |
| Historical Pop. | mid_tail | 46926 | 0 | 0.0000 | 0.00% |
| Historical Pop. | tail | 37757 | 0 | 0.0000 | 0.00% |
| Recent Pop. | head | 25201 | 3660 | 0.1452 | 100.00% |
| Recent Pop. | mid_tail | 46926 | 0 | 0.0000 | 0.00% |
| Recent Pop. | tail | 37757 | 0 | 0.0000 | 0.00% |
| Implicit als_implicit_r64_reg0.05_a40 | head | 25201 | 1947 | 0.0773 | 90.06% |
| Implicit als_implicit_r64_reg0.05_a40 | mid_tail | 46926 | 236 | 0.0050 | 9.94% |
| Implicit als_implicit_r64_reg0.05_a40 | tail | 37757 | 0 | 0.0000 | 0.00% |
| Explicit als_explicit_r64_reg0.05 | head | 25201 | 1 | 0.0000 | 0.01% |
| Explicit als_explicit_r64_reg0.05 | mid_tail | 46926 | 6 | 0.0001 | 0.95% |
| Explicit als_explicit_r64_reg0.05 | tail | 37757 | 19 | 0.0005 | 99.04% |

Target shares: head 22.9%, mid_tail 42.7%, tail 34.4%

### 8b. Every configuration: target-level recall / slot share by tier
| Config | head | mid_tail | tail |
|---|---|---|---|
| als_explicit_r32_reg0.05 | 0.0000 / 0.0% | 0.0001 / 1.6% | 0.0003 / 98.4% |
| als_explicit_r32_reg0.2 | 0.0001 / 0.1% | 0.0001 / 5.4% | 0.0004 / 94.5% |
| als_explicit_r32_reg0.8 | 0.0000 / 0.0% | 0.0000 / 0.0% | 0.0003 / 100.0% |
| als_explicit_r64_reg0.05 | 0.0000 / 0.0% | 0.0001 / 0.9% | 0.0005 / 99.0% |
| als_explicit_r64_reg0.2 | 0.0001 / 0.1% | 0.0002 / 4.6% | 0.0005 / 95.3% |
| als_explicit_r64_reg0.8 | 0.0000 / 0.0% | 0.0000 / 0.0% | 0.0003 / 100.0% |
| als_implicit_r32_reg0.05_a10 | 0.0859 / 99.4% | 0.0007 / 0.6% | 0.0000 / 0.0% |
| als_implicit_r32_reg0.05_a40 | 0.0800 / 96.7% | 0.0019 / 3.3% | 0.0000 / 0.0% |
| als_implicit_r32_reg0.2_a10 | 0.0852 / 99.3% | 0.0008 / 0.7% | 0.0000 / 0.0% |
| als_implicit_r32_reg0.2_a40 | 0.0796 / 96.5% | 0.0021 / 3.5% | 0.0000 / 0.0% |
| als_implicit_r64_reg0.05_a10 | 0.0773 / 95.5% | 0.0028 / 4.5% | 0.0000 / 0.0% |
| als_implicit_r64_reg0.05_a40 | 0.0773 / 90.1% | 0.0050 / 9.9% | 0.0000 / 0.0% |
| als_implicit_r64_reg0.2_a10 | 0.0769 / 95.2% | 0.0029 / 4.8% | 0.0000 / 0.0% |
| als_implicit_r64_reg0.2_a40 | 0.0762 / 89.4% | 0.0051 / 10.6% | 0.0000 / 0.0% |

## 9. Factor coverage, fallback and catalog coverage (K=10)
| Config | Cohort | User cov. | Item cov. | Target cov. | Users w/o factor | User fallback rate | User-fallback slots | Item-fallback slots | Pop.-filled slots | Cov@10 | ~Distinct items |
|---|---|---|---|---|---|---|---|---|---|---|---|
| als_explicit_r32_reg0.05 | rule_b | 100.00% | 100.00% | 100.00% | 0 | 0.00% | 0 | 0 | 0 | 0.16993 | 10399 |
| als_explicit_r32_reg0.05 | rule_a | 100.00% | 100.00% | 100.00% | 0 | 0.00% | 0 | 0 | 0 | 0.17268 | 10567 |
| als_explicit_r32_reg0.2 | rule_b | 100.00% | 100.00% | 100.00% | 0 | 0.00% | 0 | 0 | 0 | 0.23530 | 14399 |
| als_explicit_r32_reg0.2 | rule_a | 100.00% | 100.00% | 100.00% | 0 | 0.00% | 0 | 0 | 0 | 0.23925 | 14641 |
| als_explicit_r32_reg0.8 | rule_b | 100.00% | 100.00% | 100.00% | 0 | 0.00% | 0 | 0 | 0 | 0.00206 | 126 |
| als_explicit_r32_reg0.8 | rule_a | 100.00% | 100.00% | 100.00% | 0 | 0.00% | 0 | 0 | 0 | 0.00211 | 129 |
| als_explicit_r64_reg0.05 | rule_b | 100.00% | 100.00% | 100.00% | 0 | 0.00% | 0 | 0 | 0 | 0.15191 | 9296 |
| als_explicit_r64_reg0.05 | rule_a | 100.00% | 100.00% | 100.00% | 0 | 0.00% | 0 | 0 | 0 | 0.15575 | 9531 |
| als_explicit_r64_reg0.2 | rule_b | 100.00% | 100.00% | 100.00% | 0 | 0.00% | 0 | 0 | 0 | 0.20835 | 12750 |
| als_explicit_r64_reg0.2 | rule_a | 100.00% | 100.00% | 100.00% | 0 | 0.00% | 0 | 0 | 0 | 0.21356 | 13069 |
| als_explicit_r64_reg0.8 | rule_b | 100.00% | 100.00% | 100.00% | 0 | 0.00% | 0 | 0 | 0 | 0.00155 | 95 |
| als_explicit_r64_reg0.8 | rule_a | 100.00% | 100.00% | 100.00% | 0 | 0.00% | 0 | 0 | 0 | 0.00167 | 102 |
| als_implicit_r32_reg0.05_a10 | rule_b | 100.00% | 99.41% | 99.45% | 0 | 0.00% | 0 | 0 | 0 | 0.00969 | 593 |
| als_implicit_r32_reg0.05_a10 | rule_a | 97.06% | 99.41% | 99.45% | 1502 | 2.94% | 15020 | 0 | 15020 | 0.00969 | 593 |
| als_implicit_r32_reg0.05_a40 | rule_b | 100.00% | 99.41% | 99.45% | 0 | 0.00% | 0 | 0 | 0 | 0.01830 | 1120 |
| als_implicit_r32_reg0.05_a40 | rule_a | 97.06% | 99.41% | 99.45% | 1502 | 2.94% | 15020 | 0 | 15020 | 0.01830 | 1120 |
| als_implicit_r32_reg0.2_a10 | rule_b | 100.00% | 99.41% | 99.45% | 0 | 0.00% | 0 | 0 | 0 | 0.01003 | 614 |
| als_implicit_r32_reg0.2_a10 | rule_a | 97.06% | 99.41% | 99.45% | 1502 | 2.94% | 15020 | 0 | 15020 | 0.01003 | 614 |
| als_implicit_r32_reg0.2_a40 | rule_b | 100.00% | 99.41% | 99.45% | 0 | 0.00% | 0 | 0 | 0 | 0.01822 | 1115 |
| als_implicit_r32_reg0.2_a40 | rule_a | 97.06% | 99.41% | 99.45% | 1502 | 2.94% | 15020 | 0 | 15020 | 0.01822 | 1115 |
| als_implicit_r64_reg0.05_a10 | rule_b | 100.00% | 99.41% | 99.45% | 0 | 0.00% | 0 | 0 | 0 | 0.01672 | 1023 |
| als_implicit_r64_reg0.05_a10 | rule_a | 97.06% | 99.41% | 99.45% | 1502 | 2.94% | 15020 | 0 | 15020 | 0.01672 | 1023 |
| als_implicit_r64_reg0.05_a40 | rule_b | 100.00% | 99.41% | 99.45% | 0 | 0.00% | 0 | 0 | 0 | 0.03173 | 1942 |
| als_implicit_r64_reg0.05_a40 | rule_a | 97.06% | 99.41% | 99.45% | 1502 | 2.94% | 15020 | 0 | 15020 | 0.03173 | 1942 |
| als_implicit_r64_reg0.2_a10 | rule_b | 100.00% | 99.41% | 99.45% | 0 | 0.00% | 0 | 0 | 0 | 0.01706 | 1044 |
| als_implicit_r64_reg0.2_a10 | rule_a | 97.06% | 99.41% | 99.45% | 1502 | 2.94% | 15020 | 0 | 15020 | 0.01706 | 1044 |
| als_implicit_r64_reg0.2_a40 | rule_b | 100.00% | 99.41% | 99.45% | 0 | 0.00% | 0 | 0 | 0 | 0.03209 | 1964 |
| als_implicit_r64_reg0.2_a40 | rule_a | 97.06% | 99.41% | 99.45% | 1502 | 2.94% | 15020 | 0 | 15020 | 0.03209 | 1964 |

## 10. Training / export / evaluation cost (Docker training, host evaluation)
| Config | Fit s | Export s | Spark verification s | Train total s | JVM peak RSS MiB | Python peak RSS MiB | Score Rule A s | Metrics s | Rating eval s | User factors | Factor file MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| als_explicit_r32_reg0.05 | 10.627 | 0.558 | 1.145 | 13.791 | 1659.2 | 758.2 | 26.9 | 0.35 | 0.012 | 183414 | 30 |
| als_explicit_r32_reg0.2 | 9.658 | 0.568 | 1.246 | 12.759 | 1907.0 | 770.3 | 25.3 | 0.34 | 0.011 | 183414 | 30 |
| als_explicit_r32_reg0.8 | 9.756 | 0.583 | 1.502 | 13.153 | 2526.6 | 774.7 | 19.0 | 0.33 | 0.011 | 183414 | 30 |
| als_explicit_r64_reg0.05 | 23.08 | 0.817 | 2.718 | 28.02 | 1913.8 | 1002.7 | 27.2 | 0.33 | 0.022 | 183414 | 60 |
| als_explicit_r64_reg0.2 | 25.066 | 1.866 | 3.246 | 31.539 | 2056.8 | 988.5 | 25.1 | 0.33 | 0.025 | 183414 | 60 |
| als_explicit_r64_reg0.8 | 23.618 | 0.678 | 2.277 | 27.998 | 2206.6 | 994.3 | 19.0 | 0.32 | 0.022 | 183414 | 60 |
| als_implicit_r32_reg0.05_a10 | 9.527 | 0.52 | 1.134 | 12.518 | 1630.6 | 662.7 | 21.2 | 0.32 | 0.000 | 180118 | 30 |
| als_implicit_r32_reg0.05_a40 | 9.24 | 0.431 | 0.982 | 11.915 | 2298.8 | 652.8 | 21.7 | 0.32 | 0.000 | 180118 | 30 |
| als_implicit_r32_reg0.2_a10 | 9.659 | 0.442 | 1.07 | 12.434 | 1274.9 | 648.5 | 21.2 | 0.33 | 0.000 | 180118 | 30 |
| als_implicit_r32_reg0.2_a40 | 9.401 | 0.496 | 1.068 | 12.291 | 1400.2 | 666.2 | 21.5 | 0.32 | 0.000 | 180118 | 30 |
| als_implicit_r64_reg0.05_a10 | 22.091 | 0.68 | 1.809 | 25.897 | 1976.4 | 829.9 | 21.8 | 0.33 | 0.000 | 180118 | 59 |
| als_implicit_r64_reg0.05_a40 | 22.378 | 0.698 | 1.842 | 26.368 | 1776.0 | 816.3 | 22.0 | 0.32 | 0.000 | 180118 | 59 |
| als_implicit_r64_reg0.2_a10 | 19.292 | 0.481 | 2.597 | 22.801 | 2332.5 | 988.5 | 21.9 | 0.32 | 0.000 | 180118 | 59 |
| als_implicit_r64_reg0.2_a40 | 22.393 | 0.626 | 1.556 | 25.953 | 1660.9 | 833.7 | 22.0 | 0.33 | 0.000 | 180118 | 59 |

Training environment: {"spark": "4.0.1", "pyspark": "4.0.1", "java_version": "21.0.13.1", "scala_version": "version 2.13.16", "python": "3.11.18", "numpy": "2.2.6", "platform": "Linux aarch64", "cpu_count": 10, "default_parallelism": 10}

Spark conf: {"spark.app.name": "m2a-als_explicit_r32_reg0.05", "spark.default.parallelism": "10", "spark.driver.memory": "4g", "spark.master": "local[8]", "spark.sql.artifact.isolation.enabled": "false", "spark.sql.execution.arrow.pyspark.enabled": "true", "spark.sql.execution.arrow.pyspark.fallback.enabled": "false", "spark.sql.session.timeZone": "UTC", "spark.sql.shuffle.partitions": "10", "spark.sql.warehouse.dir": "file:/app/spark-warehouse", "spark.ui.enabled": "false", "spark.ui.showConsoleProgress": "true"}

## 11. Numerical verification
| Config | Spark pred. max |Δ| | Normal-eq. residual (weighted λ) | Residual (unweighted λ, median) | ALS-WR confirmed | Round trip exact | Float64 list mismatches (60 users) | Max rel. score err f32/f64 | FP warnings (Accelerate) | Rating f64 max |Δ| |
|---|---|---|---|---|---|---|---|---|---|
| als_explicit_r32_reg0.05 | 1.20e-06 | 2.5e-08 | 1.1e-02 | True | True | 0 | 1.5e-07 | 300 | 1.8e-15 |
| als_explicit_r32_reg0.2 | 1.12e-06 | 2.3e-08 | 4.7e-02 | True | True | 0 | 1.5e-07 | 300 | 1.8e-15 |
| als_explicit_r32_reg0.8 | 9.40e-07 | 2.5e-08 | 1.6e-01 | True | True | 0 | 1.3e-07 | 300 | 1.8e-15 |
| als_explicit_r64_reg0.05 | 2.40e-06 | 1.5e-08 | 9.5e-03 | True | True | 0 | 1.6e-07 | 300 | 1.8e-15 |
| als_explicit_r64_reg0.2 | 1.73e-06 | 1.7e-08 | 4.7e-02 | True | True | 0 | 1.6e-07 | 300 | 1.8e-15 |
| als_explicit_r64_reg0.8 | 1.97e-06 | 1.7e-08 | 1.6e-01 | True | True | 0 | 1.5e-07 | 300 | 2.7e-15 |
| als_implicit_r32_reg0.05_a10 | 2.55e-08 | 6.1e-08 | 2.0e-02 | True | True | 0 | 1.2e-07 | 291 | – |
| als_implicit_r32_reg0.05_a40 | 1.02e-07 | 4.4e-08 | 1.6e-02 | True | True | 0 | 1.3e-07 | 291 | – |
| als_implicit_r32_reg0.2_a10 | 2.08e-08 | 6.9e-08 | 2.5e-02 | True | True | 0 | 1.4e-07 | 291 | – |
| als_implicit_r32_reg0.2_a40 | 3.44e-08 | 4.9e-08 | 2.1e-02 | True | True | 0 | 1.3e-07 | 291 | – |
| als_implicit_r64_reg0.05_a10 | 5.00e-08 | 6.7e-08 | 2.1e-02 | True | True | 0 | 1.6e-07 | 291 | – |
| als_implicit_r64_reg0.05_a40 | 8.87e-08 | 4.4e-08 | 1.2e-02 | True | True | 0 | 1.7e-07 | 291 | – |
| als_implicit_r64_reg0.2_a10 | 3.08e-08 | 4.3e-08 | 2.8e-02 | True | True | 0 | 1.3e-07 | 291 | – |
| als_implicit_r64_reg0.2_a40 | 8.80e-08 | 3.2e-08 | 1.9e-02 | True | True | 0 | 1.4e-07 | 291 | – |

## 12. Training input (history only)
| Family | Rows | Users | Items | Min value | Max value | Low-rating rows included | Source |
|---|---|---|---|---|---|---|---|
| als_explicit | 1348000 | 183414 | 61195 | 1.0 | 5.0 | 271076 | history_interactions.parquet |
| als_implicit | 1076924 | 180118 | 60835 | 1.0 | 1.0 | 0 | history_positives.parquet |
