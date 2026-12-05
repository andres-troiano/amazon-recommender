# MovieLens Personalization Shrinkage & Experimental Closure

**Experiment ID:** `ML1M_PS_20261205T005506Z_2fd70a9b`  
**Declaration SHA-256:** `2a359db0f579ca9bfea53b64ceb26c15705f355efe6da9f113b4f8a099326a91`  
**Source benchmark:** `ML1M_FB_20261205T003552Z_2d844fe9`  
**Source S1 factors SHA-256:** `2469c1b01ce6eb0aecfc26d62b25316d00288d23a9c02d1a8b479f6b609a85a3`  
**Snapshot:** `ml1m_dev_train_to_val` · **Git at run:** `1d7391548f7c52b690743b71bdeb7864aac006ef`  

**Scope:** Inference-time shrinkage of frozen Signed ALS (S1) only. **Zero new ALS fits. No MovieLens Test scoring.** This consumes the single optional MovieLens extension; exploratory modeling stops here.

---

## 1. Objective

**Question:** Can shrinking individual user factors toward the global mean improve alignment between learned preferences and full-catalog recommendation?

\[
s_{ui}(\gamma)=\bar{x}^\top y_i+\gamma(x_u-\bar{x})^\top y_i
=\widetilde{x}_u(\gamma)^\top y_i,\quad
\widetilde{x}_u(\gamma)=(1-\gamma)\bar{x}+\gamma x_u
\]

with \(\bar{x}\) the uniform mean over all factor-backed Train user rows \(U_F\) (including S1’s four exact-zero user factors), matching the prior item-mean control.

Approved matrix: \(\gamma\in\{0,0.25,0.50,0.75,1\}\). Only **0.25 / 0.50 / 0.75** are new scoring configurations.

---

## 2. Repository state and preservation

| Check | Result |
|---|---|
| HEAD at start | `1d7391548f7c52b690743b71bdeb7864aac006ef` (clean) |
| Preservation before/after | Electronics + MovieLens data/pilot factors + feedback factors/declaration: **unchanged** |
| Isolation | `experiments/movielens/movielens_personalization_shrinkage/` · `artifacts/movielens_1m/personalization_shrinkage/` |

---

## 3. Source factor verification and endpoint reproducibility

| Check | Result |
|---|---|
| Factors digest | Matches declaration |
| Users / items / dim | 5,390 / 3,626 / 32 |
| Exact-zero users / items | 4 / 158 (present, not missing) |
| γ=1 NDCG@10 / AUC | **0.134311 / 0.763196** — exact match to benchmark |
| γ=0 NDCG@10 / AUC | **0.135118 / 0.719205** — exact match to item-mean control |
| γ=1 user factors identical | Yes |
| γ=0 all rows = \(\bar{x}\) | Yes |

Rule B population verified: **509** users, **13,792** targets. Preference common cohort: **291** (frozen artifact).

---

## 4. Complete shrinkage results

Recent Popularity 90d reference: **NDCG@10 = 0.134063**.  
+3% practical threshold: **0.138085**.

| Gamma | ID | NDCG@10 | Precision@10 | Recall@10 | Coverage@10 | Preference AUC | Overlap vs RP90 | Overlap vs S1 (γ=1) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | S1-G000 | 0.1351 | 0.1195 | 0.0530 | 0.031 | 0.7192 | 0.834 | 0.164 |
| **0.25** | **S1-G025** | **0.1504** | **0.1293** | 0.0742 | 0.042 | 0.7655 | 0.705 | 0.301 |
| 0.50 | S1-G050 | 0.1494 | 0.1275 | 0.0793 | 0.113 | 0.7717 | 0.450 | 0.561 |
| 0.75 | S1-G075 | 0.1448 | 0.1220 | **0.0832** | 0.184 | **0.7739** | 0.262 | 0.821 |
| 1.00 | S1-G100 | 0.1343 | 0.1112 | 0.0787 | **0.216** | 0.7632 | 0.161 | 1.000 |
| — | RP90 | 0.1341 | 0.1189 | 0.0550 | 0.032 | 0.7064† | — | — |

†RP90 preference AUC from prior benchmark common cohort (not re-fit here).

![NDCG vs γ](../../../experiments/movielens/movielens_personalization_shrinkage/plots/fig1_ndcg_vs_gamma.png)

![AUC vs γ](../../../experiments/movielens/movielens_personalization_shrinkage/plots/fig2_auc_vs_gamma.png)

![Recall / coverage / overlap](../../../experiments/movielens/movielens_personalization_shrinkage/plots/fig3_recall_coverage_overlap.png)

**Strongest intermediate:** **S1-G025 (γ=0.25)**  
Exceeds γ=0, γ=1, and RP90 in point estimate; **meets +3% practical reference**; selection rule promotes it as an additional final-evaluation candidate.

Interior optimum (among evaluated γ): NDCG peaks at 0.25, not at an endpoint. AUC peaks near 0.75. Coverage and RP90-overlap move monotonically toward personalized S1 as γ increases.

---

## 5. Paired comparisons (Rule B NDCG@10; 2000 reps, seed 42; exploratory)

| Comparison | Δ NDCG@10 | 95% CI | Rel. Δ |
|---|---:|---|---:|
| G025 − RP90 | **+0.0163** | **[+0.0078, +0.0246]** | +12.2% |
| G025 − S1 (γ=1) | **+0.0160** | **[+0.0021, +0.0304]** | +11.9% |
| G025 − mean (γ=0) | **+0.0152** | **[+0.0077, +0.0229]** | +11.3% |
| G050 − RP90 | +0.0154 | [+0.0011, +0.0286] | +11.5% |
| G050 − S1 | +0.0151 | [+0.0051, +0.0255] | +11.2% |
| G050 − mean | +0.0143 | [+0.0004, +0.0277] | +10.6% |
| G075 − RP90 | +0.0107 | [−0.0058, +0.0264] | +8.0% |
| G075 − S1 | +0.0105 | [+0.0048, +0.0159] | +7.8% |
| G100 − RP90 | +0.0002 | [−0.0178, +0.0175] | +0.2% |
| G000 − RP90 | +0.0011 | [−0.0037, +0.0055] | +0.8% |

![Paired NDCG](../../../experiments/movielens/movielens_personalization_shrinkage/plots/fig4_paired_ndcg.png)

### Preference AUC paired (common 291)

| Comparison | Δ AUC | 95% CI |
|---|---:|---|
| G025 − S1 | +0.0023 | [−0.0166, +0.0208] |
| G025 − mean | +0.0463 | [+0.0273, +0.0674] |
| G050 − S1 | +0.0085 | [−0.0056, +0.0220] |
| G075 − S1 | +0.0107 | [+0.0053, +0.0165] |

G025 preserves S1-level preference discrimination (CI vs γ=1 includes 0) while clearly beating the global endpoint on AUC.

---

## 6. Coverage, fallback, and score components

- Implicit missing-factor policy unchanged. Rule B users were factor-backed for S1; no user-level Historical Popularity fallback observed for these lists.
- Exact-zero user factors interpolate to \((1-\gamma)\bar{x}\); exact-zero item factors remain zero for all γ.
- Unseen factor-backed score components (Rule B users): mean \(|d|/|g|\) ≈ **1.45** — γ=0.5 is **not** “half personalized ranking information.”
- G025 remains close to the global/popularity neighborhood (overlap vs RP90 0.70; vs γ=0 0.76) while still differing from fully personalized S1 (overlap 0.30).

---

## 7. Target-count diagnostics (G025)

Macro NDCG weights users equally. High-target bins still dominate *differences* via large per-user gaps.

| Bin | Users | G025 NDCG@10 | Δ vs S1 (point) | Δ vs mean | Δ vs RP90 |
|---|---:|---:|---:|---:|---:|
| 1 | 87 | 0.040 | (see artifact) | | |
| 2–4 | 123 | 0.043 | | | |
| 5–9 | 65 | 0.089 | | | |
| 10–19 | 78 | 0.097 | | | |
| 20–49 | 76 | 0.243 | | | |
| 50+ | 80 | 0.448 | | | |

Per-bin paired mean differences vs S1 / mean / RP90 are in `results/shrinkage_eval_summary.json` → `target_bins`. Future target count is retrospective only—not a serving feature; no routing policy.

---

## 8. Explicit residual factor diagnostics (read-only)

E1/E2 under declared `regParam=0.2`:

| Quantity | Finding |
|---|---|
| Latent Train contribution scale | mean\|latent\| / mean\|residual\| ≈ **0.025**; / mean\|bias pred\| ≈ **0.005** |
| Train residual RMSE | zero-pred 0.900 → E1 0.893 (~0.8% relative improvement) |
| E1 vs E2 | Latent corr ≈ **0.9997**; Val reconstructed-pred corr ≈ **1.000**; MAE(pred) ≈ 0.0008 |
| Val residual reconstruction | Latent RMSE ≈ 0.897 vs zero 0.903 (small) |

![Residual magnitude](../../../experiments/movielens/movielens_personalization_shrinkage/plots/fig5_residual_magnitude.png)

**Established:** For these fitted residual models, latent dots are small vs residuals and vs bias; E1≈E2 in prediction space—consistent with the prior near-tie.  
**Not established:** That regularization *caused* weak full-catalog ranking, or that all explicit MF would behave similarly. No retuning authorized.

---

## 9. Previous benchmark completion checks

| Topic | Clarification |
|---|---|
| Rule A / cold metrics | Present in `task_a_ranking` (e.g., S1 cold NDCG@10 ≈ 0.368). |
| Fallback slots | Present under `fallback.per_k` (S1 Rule B K=10: 0 user/item fallback slots). |
| Personalized vs item-mean | Point estimates persisted; **dedicated paired bootstrap CIs for that contrast were not stored** (not reconstructed here). |
| Permutation controls | Seeds 42–44 with NDCG/AUC in `personalization_controls`. |
| Training timing | Sum of five new-fit `seconds` ≈ **17.4 s**; script `total_elapsed_sec` ≈ **25 s**. Manifest splits: Spark `fit` (e.g. S1 1.93 s), export, verification, write. **Cold Spark session init not separately timed.** |
| Bias λ=1 | Hit max_iter without tol; **λ=5 selected and converged** (173 iter). |
| E0 vs Popularity | Item order is \(b_i\), not positive counts. Pearson corr(b_i, hist_pos) ≈ 0.44; Spearman ≈ 0.50 — related but **not equivalent**. High E0 AUC is global item-quality discrimination, not user personalization. |

---

## 10. Selection and promotion

| Criterion | S1-G025 |
|---|---|
| Highest intermediate NDCG | Yes (γ=0.25) |
| > original S1 | Yes |
| > item-mean S1 | Yes |
| > RP90 | Yes |
| Meets +3% practical ref | **Yes** (0.1504 ≥ 0.1381) |
| Paired CI excludes 0 vs RP90 / S1 / mean | **Yes** (exploratory, unadjusted) |
| AUC vs S1 | Preserved (CI includes 0) |
| Coverage | Lower than S1 (0.042 vs 0.216); closer to Popularity |

**Recommendation:** Promote **S1-G025** as an **additional** final Test candidate alongside original S1 and RP90. Do **not** replace S1 as the sole personalized reference. Do **not** search further γ. Item-mean remains a diagnostic control, not a new engineering default by itself.

Validation intervals remain exploratory (same set used for selection).

---

## 11. Proposed final Test slate (not executed)

| Model | Role | Tasks |
|---|---|---|
| Recent Popularity 90d | Main ranking reference | A |
| B0 | Matched Binary reference | A, B |
| B1 | Strongest Binary Val NDCG | A, B |
| S1 | Personalized Signed ALS | A, B |
| **S1-G025** | **Promoted shrinkage (γ=0.25 fixed; final x̄ from final S1 factors)** | A, B |
| Global Mean | Rating reference | C |
| E0 | Bias control | A, B, C |
| E2 | Val AUC/RMSE leader | B, C |

Horizons (approved earlier): primary full Test; secondary `[2000-12-30, 2001-01-27)`. Nested; same Train+Val history and frozen configs. Machine-readable: `results/proposed_final_slate.json`.

---

## 12. Scientific synthesis

1. **Partial personalization can outperform complete personalization** on Validation NDCG among the tested γ grid (peak at 0.25).
2. **Partial personalization can outperform the global factor order** (G025 > G000 with CI excluding 0).
3. **Material vs RP90:** G025 clears the project +3% reference with a paired CI excluding 0 (**exploratory**).
4. **Preference discrimination:** Mild shrinkage preserves S1 AUC; stronger γ can raise AUC further while NDCG falls from the peak.
5. **List diversity:** Attenuating γ pulls recommendations toward Popularity/global order (higher RP90 overlap, lower coverage).
6. **Useful intermediate balance:** Yes, under this discrete grid—global structure plus a *small* individual deviation.
7. **Explicit residuals:** Latent terms are small relative to bias/residuals for E1/E2; near-identical E1/E2 predictions. Causal regularization claims remain hypothetical.
8. **Preferences vs future positives:** Learning to separate liked/disliked observed items (or fit ratings) does not automatically optimize full-catalog positive recovery; **controlled attenuation of individual factors** can improve that recovery on Validation without new training.

**Limits:** Discrete γ only; not optimal over all shrinkage methods; Validation selection bias; MovieLens-specific; no Test confirmation yet; no causal Electronics comparison.

---

## 13. Experimental closure

This milestone exhausts the reserved optional MovieLens extension. **No further exploratory grids** regardless of Test outcomes later. Next step in the research sequence: **frozen final evaluation** only (completed subsequently; see the MovieLens final closure).

---

## Appendix — Artifacts

| Item | Path |
|---|---|
| Declaration | `experiments/movielens/movielens_personalization_shrinkage/declarations/shrinkage_declaration.json` |
| Eval summary | `experiments/movielens/movielens_personalization_shrinkage/results/shrinkage_eval_summary.json` |
| Diagnostics | `experiments/movielens/movielens_personalization_shrinkage/results/read_only_diagnostics.json` |
| Final slate proposal | `experiments/movielens/movielens_personalization_shrinkage/results/proposed_final_slate.json` |
| Top-20 predictions | `artifacts/movielens_1m/personalization_shrinkage/runs/...` |
| Figures | `experiments/movielens/movielens_personalization_shrinkage/plots/` |
| Code | `src/evaluation/shrinkage.py` · `tests/test_shrinkage.py` |
