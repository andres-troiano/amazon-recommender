> **Historical report.** Supporting tables for a historical milestone. This document preserves the scientific record of a completed milestone. Some model selections or protocol interpretations were later superseded; see the Electronics and MovieLens final closures for the current consolidated conclusions.

**Rule B (primary) - NDCG@10 (macro over users), Validation vs Test**

| Model | Validation | Test | Abs diff | Rel diff |
|---|---:|---:|---:|---:|
| Random | 0.000075735 | 0.000122350 | +4.661e-05 | +61.55% |
| Historical Popularity | 0.014682804 | 0.016150699 | +1.468e-03 | +10.00% |
| Recent Popularity (90d) | 0.023814913 | 0.020475093 | -3.340e-03 | -14.02% |
| Explicit ALS (raw) | 0.000220117 | 0.000120409 | -9.971e-05 | -45.30% |
| Implicit ALS | 0.012813747 | 0.012715868 | -9.788e-05 | -0.76% |
| Temporal ItemKNN | 0.010734091 | 0.013269062 | +2.535e-03 | +23.62% |
| Hybrid beta=0.10 | 0.021559860 | 0.019088725 | -2.471e-03 | -11.46% |

**Rule B (primary) - P@10 (macro over users), Validation vs Test**

| Model | Validation | Test | Abs diff | Rel diff |
|---|---:|---:|---:|---:|
| Random | 0.000034285 | 0.000040937 | +6.651e-06 | +19.40% |
| Historical Popularity | 0.004757583 | 0.005417963 | +6.604e-04 | +13.88% |
| Recent Popularity (90d) | 0.007381413 | 0.007174144 | -2.073e-04 | -2.81% |
| Explicit ALS (raw) | 0.000052436 | 0.000042983 | -9.453e-06 | -18.03% |
| Implicit ALS | 0.004402630 | 0.004296299 | -1.063e-04 | -2.42% |
| Temporal ItemKNN | 0.003577767 | 0.004286065 | +7.083e-04 | +19.80% |
| Hybrid beta=0.10 | 0.007419732 | 0.006611266 | -8.085e-04 | -10.90% |

**Rule B (primary) - R@10 (macro over users), Validation vs Test**

| Model | Validation | Test | Abs diff | Rel diff |
|---|---:|---:|---:|---:|
| Random | 0.000177140 | 0.000214576 | +3.744e-05 | +21.13% |
| Historical Popularity | 0.018933852 | 0.023968716 | +5.035e-03 | +26.59% |
| Recent Popularity (90d) | 0.034482148 | 0.032308118 | -2.174e-03 | -6.30% |
| Explicit ALS (raw) | 0.000292097 | 0.000224575 | -6.752e-05 | -23.12% |
| Implicit ALS | 0.018988369 | 0.019567831 | +5.795e-04 | +3.05% |
| Temporal ItemKNN | 0.015816648 | 0.019620462 | +3.804e-03 | +24.05% |
| Hybrid beta=0.10 | 0.032895424 | 0.029387867 | -3.508e-03 | -10.66% |

**Rule B (primary) - NDCG@5 (macro over users), Validation vs Test**

| Model | Validation | Test | Abs diff | Rel diff |
|---|---:|---:|---:|---:|
| Random | 0.000035925 | 0.000087116 | +5.119e-05 | +142.50% |
| Historical Popularity | 0.012836182 | 0.011846360 | -9.898e-04 | -7.71% |
| Recent Popularity (90d) | 0.020086238 | 0.016442005 | -3.644e-03 | -18.14% |
| Explicit ALS (raw) | 0.000198322 | 0.000079235 | -1.191e-04 | -60.05% |
| Implicit ALS | 0.010330370 | 0.010152539 | -1.778e-04 | -1.72% |
| Temporal ItemKNN | 0.008873098 | 0.010984968 | +2.112e-03 | +23.80% |
| Hybrid beta=0.10 | 0.017326650 | 0.015043895 | -2.283e-03 | -13.17% |

**Rule B (primary) - NDCG@20 (macro over users), Validation vs Test**

| Model | Validation | Test | Abs diff | Rel diff |
|---|---:|---:|---:|---:|
| Random | 0.000123072 | 0.000162486 | +3.941e-05 | +32.02% |
| Historical Popularity | 0.021579683 | 0.019946270 | -1.633e-03 | -7.57% |
| Recent Popularity (90d) | 0.028348324 | 0.024230692 | -4.118e-03 | -14.53% |
| Explicit ALS (raw) | 0.000260300 | 0.000141838 | -1.185e-04 | -45.51% |
| Implicit ALS | 0.015690045 | 0.015843760 | +1.537e-04 | +0.98% |
| Temporal ItemKNN | 0.012907161 | 0.015679314 | +2.772e-03 | +21.48% |
| Hybrid beta=0.10 | 0.027042889 | 0.024296483 | -2.746e-03 | -10.16% |

**Rule B (primary) - Coverage@10 (macro over users), Validation vs Test**

| Model | Validation | Test | Abs diff | Rel diff |
|---|---:|---:|---:|---:|
| Random | 0.999722200 | 0.999631387 | -9.081e-05 | -0.01% |
| Historical Popularity | 0.000294142 | 0.000288480 | -5.662e-06 | -1.92% |
| Recent Popularity (90d) | 0.000261459 | 0.000272453 | +1.099e-05 | +4.20% |
| Explicit ALS (raw) | 0.151907836 | 0.141066735 | -1.084e-02 | -7.14% |
| Implicit ALS | 0.031734619 | 0.031075710 | -6.589e-04 | -2.08% |
| Temporal ItemKNN | 0.832862162 | 0.797855632 | -3.501e-02 | -4.20% |
| Hybrid beta=0.10 | 0.000980472 | 0.000961600 | -1.887e-05 | -1.92% |

**Rule A (secondary) - NDCG@10 (macro over users), Validation vs Test**

| Model | Validation | Test | Abs diff | Rel diff |
|---|---:|---:|---:|---:|
| Random | 0.000073509 | 0.000119723 | +4.621e-05 | +62.87% |
| Historical Popularity | 0.014670610 | 0.016132179 | +1.462e-03 | +9.96% |
| Recent Popularity (90d) | 0.023810521 | 0.020493951 | -3.317e-03 | -13.93% |
| Explicit ALS (raw) | 0.000222494 | 0.000117824 | -1.047e-04 | -47.04% |
| Implicit ALS | 0.012856505 | 0.012771096 | -8.541e-05 | -0.66% |
| Temporal ItemKNN | 0.010837994 | 0.013312413 | +2.474e-03 | +22.83% |
| Hybrid beta=0.10 | 0.021345471 | 0.019007122 | -2.338e-03 | -10.95% |

**Complete Test ranking metrics, Rule B (macro over 48,856 users)**

| Model | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Coverage@10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Random | 0.000049 | 0.000116 | 0.000087 | 0.000041 | 0.000215 | 0.000122 | 0.000034 | 0.000347 | 0.000162 | 0.9996 |
| Historical Popularity | 0.005833 | 0.011964 | 0.011846 | 0.005418 | 0.023969 | 0.016151 | 0.004117 | 0.036474 | 0.019946 | 0.0003 |
| Recent Popularity (90d) | 0.009436 | 0.021137 | 0.016442 | 0.007174 | 0.032308 | 0.020475 | 0.005061 | 0.044545 | 0.024231 | 0.0003 |
| Explicit ALS (raw) | 0.000045 | 0.000108 | 0.000079 | 0.000043 | 0.000225 | 0.000120 | 0.000029 | 0.000301 | 0.000142 | 0.1411 |
| Implicit ALS | 0.005318 | 0.012532 | 0.010153 | 0.004296 | 0.019568 | 0.012716 | 0.003305 | 0.029875 | 0.015844 | 0.0311 |
| Temporal ItemKNN | 0.005670 | 0.013027 | 0.010985 | 0.004286 | 0.019620 | 0.013269 | 0.003097 | 0.027482 | 0.015679 | 0.7979 |
| Hybrid beta=0.10 | 0.008065 | 0.018251 | 0.015044 | 0.006611 | 0.029388 | 0.019089 | 0.005239 | 0.046584 | 0.024296 | 0.0010 |

**Complete Test ranking metrics, Rule A (secondary, 49,928 users)**

| Model | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Coverage@10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Random | 0.000048 | 0.000113 | 0.000085 | 0.000040 | 0.000210 | 0.000120 | 0.000034 | 0.000343 | 0.000160 | 0.9997 |
| Historical Popularity | 0.005880 | 0.011931 | 0.011837 | 0.005466 | 0.023880 | 0.016132 | 0.004163 | 0.036442 | 0.019957 | 0.0003 |
| Recent Popularity (90d) | 0.009518 | 0.021087 | 0.016447 | 0.007254 | 0.032274 | 0.020494 | 0.005119 | 0.044561 | 0.024272 | 0.0003 |
| Explicit ALS (raw) | 0.000044 | 0.000105 | 0.000078 | 0.000042 | 0.000220 | 0.000118 | 0.000028 | 0.000295 | 0.000139 | 0.1442 |
| Implicit ALS | 0.005376 | 0.012487 | 0.010179 | 0.004368 | 0.019574 | 0.012771 | 0.003368 | 0.029984 | 0.015943 | 0.0311 |
| Temporal ItemKNN | 0.005720 | 0.012971 | 0.010994 | 0.004358 | 0.019626 | 0.013312 | 0.003165 | 0.027642 | 0.015782 | 0.7979 |
| Hybrid beta=0.10 | 0.008064 | 0.018083 | 0.014966 | 0.006634 | 0.029183 | 0.019007 | 0.005261 | 0.046335 | 0.024214 | 0.0010 |

**Complete Test ranking metrics, cold users (3,511 users; separate cohort)**

| Model | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Coverage@10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Random | 0.000000 | 0.000000 | 0.000000 | 0.000028 | 0.000071 | 0.000035 | 0.000085 | 0.000298 | 0.000140 | 0.4301 |
| Historical Popularity | 0.016747 | 0.015386 | 0.022577 | 0.014099 | 0.025742 | 0.026064 | 0.010709 | 0.038649 | 0.031401 | 0.0002 |
| Recent Popularity (90d) | 0.023469 | 0.021271 | 0.027075 | 0.017459 | 0.030949 | 0.029590 | 0.013216 | 0.046829 | 0.036109 | 0.0002 |
| Explicit ALS (raw) | 0.016747 | 0.015386 | 0.022577 | 0.014099 | 0.025742 | 0.026064 | 0.010709 | 0.038649 | 0.031401 | 0.0002 |
| Implicit ALS | 0.016747 | 0.015386 | 0.022577 | 0.014099 | 0.025742 | 0.026064 | 0.010709 | 0.038649 | 0.031401 | 0.0002 |
| Temporal ItemKNN | 0.016747 | 0.015386 | 0.022577 | 0.014099 | 0.025742 | 0.026064 | 0.010709 | 0.038649 | 0.031401 | 0.0002 |
| Hybrid beta=0.10 | 0.016747 | 0.015386 | 0.022577 | 0.014099 | 0.025742 | 0.026064 | 0.010709 | 0.038649 | 0.031401 | 0.0002 |

**Rating, warm pairs (clipped to [1,5] unless stated)**

| Model | Split | RMSE | MAE | RMSE unclipped | MAE unclipped | Clipped fraction | Missing | Pairs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Global Mean | Validation | 1.156891 | 0.920598 | 1.156891 | 0.920598 | 0.000000 | 0 | 139795 |
| Global Mean | Test | 1.170072 | 0.928912 | 1.170072 | 0.928912 | 0.000000 | 0 | 137161 |
| User+Item Bias (lambda=5) | Validation | 1.084664 | 0.803080 | 1.085001 | 0.805063 | 0.021660 | 0 | 139795 |
| User+Item Bias (lambda=5) | Test | 1.092621 | 0.803193 | 1.093047 | 0.805556 | 0.026115 | 0 | 137161 |
| Explicit ALS (raw, r64 reg0.2) | Validation | 1.417177 | 1.160405 | 1.429014 | 1.165980 | 0.021081 | 0 | 139795 |
| Explicit ALS (raw, r64 reg0.2) | Test | 1.386878 | 1.129126 | 1.396233 | 1.133641 | 0.019371 | 0 | 137161 |

**Test rating differences (clipped RMSE / MAE)**

| Model | vs Global Mean RMSE (abs, rel) | vs User+Item Bias RMSE (abs, rel) | vs Global Mean MAE (abs, rel) | vs User+Item Bias MAE (abs, rel) |
|---|---|---|---|---|
| Global Mean | +0.000000, +0.00% | +0.077451, +7.09% | +0.000000, +0.00% | +0.125718, +15.65% |
| User+Item Bias (lambda=5) | -0.077451, -6.62% | +0.000000, +0.00% | -0.125718, -13.53% | +0.000000, +0.00% |
| Explicit ALS (raw, r64 reg0.2) | +0.216806, +18.53% | +0.294257, +26.93% | +0.200214, +21.55% | +0.325933, +40.58% |

**Rating Validation vs Test (clipped RMSE)**

| Model | Validation | Test | Abs diff | Rel diff |
|---|---:|---:|---:|---:|
| Global Mean | 1.156891 | 1.170072 | +0.013181 | +1.14% |
| User+Item Bias (lambda=5) | 1.084664 | 1.092621 | +0.007957 | +0.73% |
| Explicit ALS (raw, r64 reg0.2) | 1.417177 | 1.386878 | -0.030298 | -2.14% |

**Rule B NDCG@10 by activity segment (total historical interactions), Validation -> Test**

| Segment | Users (Val -> Test) | Random | Historical Popularity | Recent Popularity (90d) | Explicit ALS (raw) | Implicit ALS | Temporal ItemKNN | Hybrid beta=0.10 |
|---|---|---|---|---|---|---|---|---|
| 1-2 | 7805 -> 4760 | 0.00008 -> 0.00016 | 0.02017 -> 0.02325 | 0.02675 -> 0.02734 | 0.00024 -> 0.00015 | 0.01327 -> 0.01590 | 0.00949 -> 0.01041 | 0.02358 -> 0.02396 |
| 3-4 | 14517 -> 13937 | 0.00009 -> 0.00005 | 0.01318 -> 0.01573 | 0.02314 -> 0.02100 | 0.00031 -> 0.00020 | 0.01402 -> 0.01319 | 0.00999 -> 0.01300 | 0.02024 -> 0.01928 |
| 5-9 | 17102 -> 18495 | 0.00007 -> 0.00016 | 0.01417 -> 0.01512 | 0.02389 -> 0.01914 | 0.00021 -> 0.00011 | 0.01245 -> 0.01296 | 0.01077 -> 0.01293 | 0.02123 -> 0.01817 |
| 10-19 | 6914 -> 7900 | 0.00000 -> 0.00020 | 0.01448 -> 0.01558 | 0.02279 -> 0.01916 | 0.00014 -> 0.00004 | 0.01190 -> 0.01186 | 0.01347 -> 0.01589 | 0.02290 -> 0.01869 |
| 20+ | 3246 -> 3764 | 0.00022 -> 0.00000 | 0.01130 -> 0.01497 | 0.02156 -> 0.01917 | 0.00000 -> 0.00004 | 0.01020 -> 0.00753 | 0.01102 -> 0.01403 | 0.02149 -> 0.01758 |

**Test Rule B segment NDCG@10 difference vs Recent Popularity (descriptive paired 95% bootstrap interval; relative difference; Validation relative difference)**

| Segment | Users | Historical Pop. | Implicit ALS | ItemKNN | Hybrid |
|---|---:|---|---|---|---|
| 1-2 | 4760 | -0.00409 [-0.00579, -0.00243]; -14.97%; Val -24.60% | -0.01144 [-0.01414, -0.00872]; -41.85%; Val -50.39% | -0.01693 [-0.01971, -0.01400]; -61.93%; Val -64.54% | -0.00338 [-0.00515, -0.00159]; -12.37%; Val -11.85% |
| 3-4 | 13937 | -0.00527 [-0.00633, -0.00420]; -25.08%; Val -43.03% | -0.00781 [-0.00973, -0.00601]; -37.18%; Val -39.43% | -0.00800 [-0.00996, -0.00598]; -38.08%; Val -56.82% | -0.00172 [-0.00298, -0.00056]; -8.18%; Val -12.56% |
| 5-9 | 18495 | -0.00402 [-0.00492, -0.00314]; -20.99%; Val -40.67% | -0.00618 [-0.00775, -0.00466]; -32.28%; Val -47.89% | -0.00621 [-0.00791, -0.00453]; -32.43%; Val -54.90% | -0.00097 [-0.00196, +0.00002]; -5.06%; Val -11.12% |
| 10-19 | 7900 | -0.00358 [-0.00483, -0.00231]; -18.68%; Val -36.46% | -0.00731 [-0.00967, -0.00501]; -38.13%; Val -47.79% | -0.00328 [-0.00576, -0.00087]; -17.09%; Val -40.92% | -0.00048 [-0.00196, +0.00100]; -2.50%; Val +0.47% |
| 20+ | 3764 | -0.00420 [-0.00589, -0.00250]; -21.91%; Val -47.58% | -0.01164 [-0.01454, -0.00892]; -60.71%; Val -52.69% | -0.00514 [-0.00809, -0.00204]; -26.79%; Val -48.86% | -0.00159 [-0.00338, +0.00020]; -8.31%; Val -0.31% |

**Item tiers at K=10, Rule B: target-level recall (micro) and recommended-slot share, Validation -> Test**

| Model | Head recall | Mid-tail recall | Tail recall | Head slots | Mid-tail slots | Tail slots |
|---|---|---|---|---|---|---|
| Random | 0.0003 -> 0.0000 | 0.0001 -> 0.0002 | 0.0001 -> 0.0002 | 0.010 -> 0.010 | 0.191 -> 0.190 | 0.800 -> 0.800 |
| Historical Popularity | 0.0936 -> 0.1115 | 0.0000 -> 0.0000 | 0.0000 -> 0.0000 | 1.000 -> 1.000 | 0.000 -> 0.000 | 0.000 -> 0.000 |
| Recent Popularity (90d) | 0.1452 -> 0.1476 | 0.0000 -> 0.0000 | 0.0000 -> 0.0000 | 1.000 -> 1.000 | 0.000 -> 0.000 | 0.000 -> 0.000 |
| Explicit ALS (raw) | 0.0000 -> 0.0000 | 0.0001 -> 0.0000 | 0.0005 -> 0.0005 | 0.000 -> 0.000 | 0.009 -> 0.008 | 0.990 -> 0.992 |
| Implicit ALS | 0.0773 -> 0.0764 | 0.0050 -> 0.0061 | 0.0000 -> 0.0000 | 0.901 -> 0.901 | 0.099 -> 0.099 | 0.000 -> 0.000 |
| Temporal ItemKNN | 0.0434 -> 0.0507 | 0.0113 -> 0.0155 | 0.0040 -> 0.0043 | 0.281 -> 0.324 | 0.254 -> 0.268 | 0.465 -> 0.408 |
| Hybrid beta=0.10 | 0.1460 -> 0.1359 | 0.0000 -> 0.0001 | 0.0000 -> 0.0000 | 1.000 -> 1.000 | 0.000 -> 0.000 | 0.000 -> 0.000 |

Tier composition (relevant targets, catalog items): val: head 25201 targets / 611 items, mid_tail 46926 targets / 11628 items, tail 37757 targets / 48956 items; test: head 23746 targets / 623 items, mid_tail 46948 targets / 11856 items, tail 37058 targets / 49917 items

**Cohort composition and target density, Validation vs Test**

| Cohort | Split | Users | Targets | Targets/user | Catalog | Oracle P@10 | Expected-random P@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| rule_b | val | 49584 | 109884 | 2.2161 | 61195 | 0.217189 | 3.6219e-05 |
| rule_b | test | 48856 | 107752 | 2.2055 | 62396 | 0.215916 | 3.5353e-05 |
| rule_a | val | 51086 | 114020 | 2.2319 | 61195 | 0.218813 | 3.6478e-05 |
| rule_a | test | 49928 | 111324 | 2.2297 | 62396 | 0.218284 | 3.5740e-05 |
| cold_users | test | 3511 | 19665 | 5.6010 | 62396 | 0.536400 | 8.9765e-05 |

**Macro vs micro at K=10, Rule B (macro = mean per-user recall; micro = retrieved targets / all targets)**

| Model | Macro R@10 Val | Macro R@10 Test | Micro R@10 Val | Micro R@10 Test |
|---|---:|---:|---:|---:|
| Random | 0.00018 | 0.00021 | 0.00015 | 0.00019 |
| Historical Popularity | 0.01893 | 0.02397 | 0.02147 | 0.02457 |
| Recent Popularity (90d) | 0.03448 | 0.03231 | 0.03331 | 0.03253 |
| Explicit ALS (raw) | 0.00029 | 0.00022 | 0.00024 | 0.00019 |
| Implicit ALS | 0.01899 | 0.01957 | 0.01987 | 0.01948 |
| Temporal ItemKNN | 0.01582 | 0.01962 | 0.01614 | 0.01943 |
| Hybrid beta=0.10 | 0.03290 | 0.02939 | 0.03348 | 0.02998 |

**Activity-mix standardisation of the Rule B NDCG@10 shift (descriptive; segment mix of Validation vs Test cohorts)**

| Model | Validation | Test | Total shift | Shift if activity mix held at Validation mix | Shift from mix alone (Val per-segment values on Test mix) |
|---|---:|---:|---:|---:|---:|
| Random | 0.000076 | 0.000122 | +0.000047 | +0.000046 | -0.000000 |
| Historical Popularity | 0.014683 | 0.016151 | +0.001468 | +0.001952 | -0.000379 |
| Recent Popularity (90d) | 0.023815 | 0.020475 | -0.003340 | -0.002835 | -0.000218 |
| Explicit ALS (raw) | 0.000220 | 0.000120 | -0.000100 | -0.000094 | -0.000006 |
| Implicit ALS | 0.012814 | 0.012716 | -0.000098 | +0.000168 | -0.000099 |
| Temporal ItemKNN | 0.010734 | 0.013269 | +0.002535 | +0.002306 | +0.000146 |
| Hybrid beta=0.10 | 0.021560 | 0.019089 | -0.002471 | -0.002120 | -0.000093 |

Segment shares (Validation -> Test): 1-2 15.7% -> 9.7%, 3-4 29.3% -> 28.5%, 5-9 34.5% -> 37.9%, 10-19 13.9% -> 16.2%, 20+ 6.5% -> 7.7%

**Fallback and coverage diagnostics at K=10 (Test)**

| Model | Cohort | Model slots | Fallback slots (user) | Fallback slots (item) | Users w/ user fallback | Users w/ item fallback | Factor coverage (user / item / target) |
|---|---|---:|---:|---:|---:|---:|---|
| Explicit ALS (raw) | rule_b | 488560 | 0 | 0 | 0 | 0 | 1.0000 / 1.0000 / 1.0000 |
| Explicit ALS (raw) | rule_a | 499280 | 0 | 0 | 0 | 0 | 1.0000 / 1.0000 / 1.0000 |
| Implicit ALS | rule_b | 488560 | 0 | 0 | 0 | 0 | 1.0000 / 0.9970 / 0.9974 |
| Implicit ALS | rule_a | 488560 | 10720 | 0 | 1072 | 0 | 0.9785 / 0.9970 / 0.9974 |
| Temporal ItemKNN | rule_b | 488370 | 0 | 190 | 0 | 39 | n/a (no factors) |
| Temporal ItemKNN | rule_a | 488370 | 10720 | 190 | 1072 | 39 | n/a (no factors) |
| Hybrid beta=0.10 | rule_b | 488560 | 0 | 0 | 0 | 0 | n/a (no factors) |
| Hybrid beta=0.10 | rule_a | 488560 | 10720 | 0 | 1072 | 0 | n/a (no factors) |

**Hybrid candidate generation (depth 200 per source), Rule B, Validation -> Test (descriptive diagnostics only)**

| Source | Target recall micro Val | Target recall micro Test | User recall macro Val | User recall macro Test | Users w/ >=1 relevant Val | Test |
|---|---:|---:|---:|---:|---:|---:|
| recent | 0.1736 | 0.1674 | 0.1731 | 0.1664 | 0.3018 | 0.2926 |
| als | 0.1063 | 0.1093 | 0.1020 | 0.1064 | 0.1939 | 0.1967 |
| itemknn | 0.0726 | 0.0822 | 0.0685 | 0.0791 | 0.1331 | 0.1468 |
| union | 0.2444 | 0.2446 | 0.2394 | 0.2405 | 0.3918 | 0.3911 |
| size_matched_recent | 0.2702 | 0.2637 | 0.2701 | 0.2637 | 0.4254 | 0.4169 |

Union vs size-matched Recent Popularity (Test): `{"union_only_targets": 5717, "size_matched_only_targets": 7767, "both": 20642, "note": "diagnostic only: both pools hold the same number of items per user; a larger budget alone is not better candidate generation"}`

Union vs size-matched Recent Popularity (Validation): `{"union_only_targets": 5392, "size_matched_only_targets": 8222, "both": 21469, "note": "diagnostic only: both pools hold the same number of items per user; a larger budget alone is not better candidate generation"}`

**Hybrid top-10 hits vs Recent Popularity (Rule B)**

| Split | Hybrid hits | RP hits | Gained | Lost | Mean shared items |
|---|---:|---:|---:|---:|---:|
| Validation | 3679 | 3660 | 1034 | 1015 | 5.775 |
| Test | 3230 | 3505 | 679 | 954 | 6.352 |

**Predeclared paired-user bootstrap on Test Rule B NDCG@10 (2,000 replicates, seed 20261208; individual 95% percentile intervals)**

| Comparison (A - B) | Observed diff | 95% CI | Relative diff | Relative 95% CI | Discordant users | A better / B better / tied |
|---|---:|---|---:|---|---:|---|
| hybrid_vs_recent_popularity | -0.001386 | [-0.002022, -0.000820] | -6.77% | [-9.75%, -4.08%] | 3630 | 0.0355 / 0.0388 / 0.9257 |
| als_implicit_vs_recent_popularity | -0.007759 | [-0.008688, -0.006759] | -37.90% | [-41.46%, -33.94%] | 4691 | 0.0344 / 0.0616 / 0.9040 |
| itemknn_vs_recent_popularity | -0.007206 | [-0.008258, -0.006206] | -35.19% | [-39.28%, -30.94%] | 4600 | 0.0311 / 0.0631 / 0.9058 |
| recent_vs_historical_popularity | +0.004324 | [+0.003804, +0.004863] | +26.78% | [+23.17%, +30.71%] | 3548 | 0.0399 / 0.0328 / 0.9274 |

**Test Rule B NDCG@10 with individual 95% bootstrap intervals**

| Model | NDCG@10 | 95% CI |
|---|---:|---|
| Random | 0.000122 | [0.000063, 0.000193] |
| Historical Popularity | 0.016151 | [0.015422, 0.016908] |
| Recent Popularity (90d) | 0.020475 | [0.019684, 0.021276] |
| Explicit ALS (raw) | 0.000120 | [0.000063, 0.000186] |
| Implicit ALS | 0.012716 | [0.012058, 0.013377] |
| Temporal ItemKNN | 0.013269 | [0.012544, 0.014003] |
| Hybrid beta=0.10 | 0.019089 | [0.018311, 0.019900] |

**Post-hoc descriptive paired comparisons (NOT predeclared; no multiplicity control)**

| Comparison | Observed diff | 95% CI |
|---|---:|---|
| itemknn_vs_als_implicit | +0.000553 | [-0.000189, +0.001299] |
| hybrid_vs_historical_popularity | +0.002938 | [+0.002305, +0.003548] |
| hybrid_vs_itemknn | +0.005820 | [+0.004873, +0.006792] |

**Model order by Rule B NDCG@10**

| Model | Validation | Val rank | Test | Test rank |
|---|---:|---:|---:|---:|
| Recent Popularity (90d) | 0.023815 | 1 | 0.020475 | 1 |
| Hybrid beta=0.10 | 0.021560 | 2 | 0.019089 | 2 |
| Historical Popularity | 0.014683 | 3 | 0.016151 | 3 |
| Temporal ItemKNN | 0.010734 | 5 | 0.013269 | 4 |
| Implicit ALS | 0.012814 | 4 | 0.012716 | 5 |
| Random | 0.000076 | 7 | 0.000122 | 6 |
| Explicit ALS (raw) | 0.000220 | 6 | 0.000120 | 7 |

Spearman 0.9286; Kendall tau 0.8095; reversals 2 of 21 pairs: Random vs Explicit ALS (raw); Implicit ALS vs Temporal ItemKNN
