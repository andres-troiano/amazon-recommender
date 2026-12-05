> **Historical report.** Supporting tables for a historical milestone. This document preserves the scientific record of a completed milestone. Some model selections or protocol interpretations were later superseded; see the Electronics and MovieLens final closures for the current consolidated conclusions.

| Config | User norm mean/p50/p95/max | Item norm mean/p50/p95/max | mean‖x‖/mean‖y‖ | tr(XᵀX) | tr(YᵀY) | rel. residual users (solved last) | rel. residual items |
|---|---|---|---|---|---|---|---|
| orig r64 reg0.05 a40 it10 | 1.770 / 1.733 / 3.122 / 9.053 | 0.057 / 0.030 / 0.210 / 0.816 | 31.1 | 6.818e+05 | 553.1 | 1.32e-08 | 3.34% |
| 1: r64 reg1 a40 it10 | 0.657 / 0.657 / 1.108 / 2.263 | 0.155 / 0.081 / 0.581 / 1.717 | 4.2 | 9.138e+04 | 3963 | 1.42e-08 | 2.74% |
| 2: r64 reg3 a40 it10 | 0.587 / 0.604 / 0.924 / 1.414 | 0.169 / 0.090 / 0.627 / 1.502 | 3.5 | 7.076e+04 | 4318 | 1.58e-08 | 2.12% |
| 3: r64 reg1 a120 it10 | 1.092 / 1.075 / 1.773 / 3.805 | 0.227 / 0.151 / 0.659 / 1.558 | 4.8 | 2.42e+05 | 5678 | 1.16e-08 | 3.37% |
| 4: r64 reg3 a120 it10 | 0.825 / 0.821 / 1.296 / 2.426 | 0.304 / 0.204 / 0.876 / 1.697 | 2.7 | 1.362e+05 | 9839 | 1.20e-08 | 2.27% |
| 5: r64 reg1 a400 it10 | 1.326 / 1.301 / 2.054 / 4.431 | 0.412 / 0.350 / 0.878 / 1.816 | 3.2 | 3.471e+05 | 1.366e+04 | 9.56e-09 | 1.37% |
| 6: r64 reg3 a400 it10 | 1.182 / 1.166 / 1.794 / 3.375 | 0.463 / 0.395 / 0.979 / 1.770 | 2.6 | 2.732e+05 | 1.706e+04 | 9.48e-09 | 1.82% |
| 7: r64 reg1 a40 it30 | 0.600 / 0.600 / 1.021 / 2.166 | 0.189 / 0.101 / 0.691 / 1.765 | 3.2 | 7.667e+04 | 5446 | 1.55e-08 | 0.54% |
| 8: r32 reg1 a40 it10 | 0.552 / 0.564 / 0.972 / 2.032 | 0.102 / 0.048 / 0.398 / 1.742 | 5.4 | 6.73e+04 | 2216 | 1.61e-08 | 2.96% |
