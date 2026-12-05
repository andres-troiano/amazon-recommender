> **Historical report.** Supporting tables for a historical milestone. This document preserves the scientific record of a completed milestone. Some model selections or protocol interpretations were later superseded; see the Electronics and MovieLens final closures for the current consolidated conclusions.

| Config | L_total (not comparable across settings) | f_pos | f_unk | f_reg | L_reg user / item | Pos MSE | Pos score mean ± std | Unknown mean sq score | Σ n_u‖x_u‖² | Σ n_i‖y_i‖² | user/item weighted |
|---|---|---|---|---|---|---|---|---|---|---|---|
| orig r64 reg0.05 a40 it10 | 3.099e+07 | 80.9% | 17.9% | 1.30% | 3.96e+05 / 5.11e+03 | 0.5675 | 0.2983 ± 0.274 | 5.049e-04 | 7.926e+06 | 1.023e+05 | 77.51 |
| 1: r64 reg1 a40 it10 | 3.23e+07 | 79.4% | 15.8% | 4.81% | 9.13e+05 / 6.4e+05 | 0.5807 | 0.2830 ± 0.258 | 4.660e-04 | 9.128e+05 | 6.403e+05 | 1.43 |
| 2: r64 reg3 a40 it10 | 3.498e+07 | 77.5% | 12.1% | 10.32% | 1.82e+06 / 1.79e+06 | 0.6144 | 0.2482 ± 0.222 | 3.874e-04 | 6.071e+05 | 5.966e+05 | 1.02 |
| 3: r64 reg1 a120 it10 | 7.203e+07 | 67.6% | 28.2% | 4.23% | 2.44e+06 / 6.05e+05 | 0.3735 | 0.4519 ± 0.270 | 1.854e-03 | 2.442e+06 | 6.054e+05 | 4.03 |
| 4: r64 reg3 a120 it10 | 7.606e+07 | 65.6% | 25.7% | 8.73% | 3.85e+06 / 2.79e+06 | 0.3829 | 0.4377 ± 0.258 | 1.782e-03 | 1.285e+06 | 9.293e+05 | 1.38 |
| 5: r64 reg1 a400 it10 | 1.429e+08 | 46.7% | 50.3% | 3.01% | 3.35e+06 / 9.51e+05 | 0.1544 | 0.6713 ± 0.215 | 6.566e-03 | 3.35e+06 | 9.51e+05 | 3.52 |
| 6: r64 reg3 a400 it10 | 1.498e+08 | 46.1% | 46.7% | 7.23% | 7.55e+06 / 3.28e+06 | 0.1597 | 0.6608 ± 0.211 | 6.387e-03 | 2.516e+06 | 1.093e+06 | 2.30 |
| 7: r64 reg1 a40 it30 | 3.205e+07 | 78.5% | 16.7% | 4.83% | 7.77e+05 / 7.7e+05 | 0.5695 | 0.2917 ± 0.260 | 4.886e-04 | 7.771e+05 | 7.7e+05 | 1.01 |
| 8: r32 reg1 a40 it10 | 3.513e+07 | 84.8% | 12.0% | 3.25% | 6.71e+05 / 4.72e+05 | 0.6745 | 0.2151 ± 0.242 | 3.837e-04 | 6.707e+05 | 4.719e+05 | 1.42 |
