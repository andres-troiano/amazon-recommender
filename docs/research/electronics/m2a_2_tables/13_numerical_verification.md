> **Historical report.** Supporting tables for a historical milestone. This document preserves the scientific record of a completed milestone. Some model selections or protocol interpretations were later superseded; see the Electronics and MovieLens final closures for the current consolidated conclusions.

| Config | Spark parameters read back from fitted model | max |Spark pred − factor dot| | normal-eq residual (weighted λ, max) | normal-eq residual (unweighted λ, median; control) | export round trip exact | users / items with factors | float64 Top-K list mismatches (60 users) | max rel. score err f32 vs f64 | Accelerate FP warnings recorded | objective finite |
|---|---|---|---|---|---|---|---|---|---|---|
| 1: r64 reg1 a40 it10 | rank 64, reg 1, α 40, maxIter 10, seed 42, implicit True, nonneg False | 5.73e-08 | 4.15e-08 | 3.30e-02 | yes | 180,118 / 60,835 | 0 | 1.31e-07 | 291 | yes |
| 2: r64 reg3 a40 it10 | rank 64, reg 3, α 40, maxIter 10, seed 42, implicit True, nonneg False | 4.09e-08 | 5.67e-08 | 8.91e-02 | yes | 180,118 / 60,835 | 0 | 1.20e-07 | 291 | yes |
| 3: r64 reg1 a120 it10 | rank 64, reg 1, α 120, maxIter 10, seed 42, implicit True, nonneg False | 2.25e-07 | 2.95e-08 | 1.78e-02 | yes | 180,118 / 60,835 | 0 | 1.10e-07 | 291 | yes |
| 4: r64 reg3 a120 it10 | rank 64, reg 3, α 120, maxIter 10, seed 42, implicit True, nonneg False | 9.69e-08 | 3.17e-08 | 3.21e-02 | yes | 180,118 / 60,835 | 0 | 1.39e-07 | 291 | yes |
| 5: r64 reg1 a400 it10 | rank 64, reg 1, α 400, maxIter 10, seed 42, implicit True, nonneg False | 2.88e-07 | 2.72e-08 | 5.04e-03 | yes | 180,118 / 60,835 | 0 | 1.47e-07 | 291 | yes |
| 6: r64 reg3 a400 it10 | rank 64, reg 3, α 400, maxIter 10, seed 42, implicit True, nonneg False | 1.20e-07 | 2.45e-08 | 1.24e-02 | yes | 180,118 / 60,835 | 0 | 1.35e-07 | 291 | yes |
| 7: r64 reg1 a40 it30 | rank 64, reg 1, α 40, maxIter 30, seed 42, implicit True, nonneg False | 7.13e-08 | 4.58e-08 | 2.73e-02 | yes | 180,118 / 60,835 | 0 | 1.21e-07 | 291 | yes |
| 8: r32 reg1 a40 it10 | rank 32, reg 1, α 40, maxIter 10, seed 42, implicit True, nonneg False | 4.15e-08 | 6.39e-08 | 3.34e-02 | yes | 180,118 / 60,835 | 0 | 1.67e-07 | 291 | yes |
