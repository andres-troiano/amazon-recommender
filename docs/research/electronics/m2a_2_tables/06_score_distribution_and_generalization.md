> **Historical report.** Supporting tables for a historical milestone. This document preserves the scientific record of a completed milestone. Some model selections or protocol interpretations were later superseded; see the Electronics and MovieLens final closures for the current consolidated conclusions.

| Config | AUC train-pos vs unobserved (A vs C) | AUC val-pos vs unobserved (D vs C) | Drop | Within-user pop-matched win rate | AUC val-pos vs val-low (D vs E) | % D scores < 0 | mean A | mean D | mean C | ρ item mean score ~ hist pop | ρ ~ recent-90d pop |
|---|---|---|---|---|---|---|---|---|---|---|---|
| orig r64 reg0.05 a40 it10 | 0.9777 | 0.6315 | 0.3462 | 59.94% | 0.5274 | 31.9% | 0.3243 | 0.0361 | 0.00289 | 0.923 | 0.410 |
| 1: r64 reg1 a40 it10 | 0.9783 | 0.6353 | 0.3430 | 60.12% | 0.5281 | 31.5% | 0.3013 | 0.0363 | 0.00295 | 0.914 | 0.404 |
| 2: r64 reg3 a40 it10 | 0.9792 | 0.6424 | 0.3369 | 60.24% | 0.5304 | 30.6% | 0.2572 | 0.0354 | 0.00302 | 0.911 | 0.402 |
| 3: r64 reg1 a120 it10 | 0.9892 | 0.6411 | 0.3481 | 60.06% | 0.5296 | 31.0% | 0.4785 | 0.0625 | 0.00639 | 0.931 | 0.420 |
| 4: r64 reg3 a120 it10 | 0.9894 | 0.6474 | 0.3420 | 60.25% | 0.5318 | 30.4% | 0.4602 | 0.0651 | 0.00658 | 0.924 | 0.415 |
| 5: r64 reg1 a400 it10 | 0.9970 | 0.6430 | 0.3540 | 59.33% | 0.5312 | 30.6% | 0.6949 | 0.0971 | 0.01237 | 0.918 | 0.436 |
| 6: r64 reg3 a400 it10 | 0.9971 | 0.6493 | 0.3478 | 59.66% | 0.5331 | 29.9% | 0.6819 | 0.0996 | 0.01250 | 0.915 | 0.430 |
| 7: r64 reg1 a40 it30 | 0.9790 | 0.6420 | 0.3370 | 60.91% | 0.5275 | 30.9% | 0.3148 | 0.0399 | 0.00300 | 0.920 | 0.411 |
| 8: r32 reg1 a40 it10 | 0.9592 | 0.6541 | 0.3050 | 61.29% | 0.5300 | 27.3% | 0.2330 | 0.0377 | 0.00324 | 0.908 | 0.398 |
