> **Historical report.** Supporting tables for a historical milestone. This document preserves the scientific record of a completed milestone. Some model selections or protocol interpretations were later superseded; see the Electronics and MovieLens final closures for the current consolidated conclusions.

| Config | Spark fit (s) | export (s) | Spark verification (s) | factor write (s) | train total (s) | JVM peak RSS (MiB) | factor file (MiB) | Rule A scoring (s) | metrics (s) | float64 check (s) | M2a.1-style diagnostics (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1: r64 reg1 a40 it10 | 21.606 | 0.737 | 2.289 | 0.073 | 25.975 | 1797.0 | 59.7 | 22.4 | 0.33 | 0.49 | 3.72 |
| 2: r64 reg3 a40 it10 | 18.861 | 0.353 | 1.619 | 0.101 | 21.238 | 2435.7 | 59.7 | 22.1 | 0.32 | 0.48 | 3.65 |
| 3: r64 reg1 a120 it10 | 18.156 | 0.319 | 1.375 | 0.12 | 20.287 | 2435.7 | 59.7 | 22.4 | 0.32 | 0.47 | 3.68 |
| 4: r64 reg3 a120 it10 | 18.462 | 0.456 | 2.082 | 0.089 | 21.382 | 2441.3 | 59.7 | 22.4 | 0.33 | 0.49 | 3.69 |
| 5: r64 reg1 a400 it10 | 18.676 | 0.414 | 1.315 | 0.073 | 20.805 | 2453.4 | 59.7 | 22.8 | 0.33 | 0.49 | 3.77 |
| 6: r64 reg3 a400 it10 | 18.608 | 0.391 | 1.664 | 0.076 | 21.026 | 2482.4 | 59.7 | 22.7 | 0.32 | 0.47 | 3.69 |
| 7: r64 reg1 a40 it30 | 58.308 | 0.63 | 2.284 | 0.102 | 62.656 | 1757.6 | 59.7 | 22.5 | 0.34 | 0.5 | 3.97 |
| 8: r32 reg1 a40 it10 | 6.849 | 0.219 | 0.694 | 0.043 | 8.097 | 2188.5 | 30.3 | 21.9 | 0.34 | 0.36 | 2.92 |
