# MovieLens Feedback Representation Benchmark Report

**Benchmark ID:** `ML1M_FB_20261205T003552Z_2d844fe9`  
**Declaration SHA-256:** `80a1f4452fa033349d6463a2ab3bfffbfc543cc3fd028c7aa70117ebce048ba6`  
**Snapshot:** `ml1m_dev_train_to_val` · Split `ml1m_g1` · Train-only fitting  
**Git checkpoint at declaration:** `99a2a3d76ec2019217b29ca8d6720c3e04090b9c`  
**Scope:** Validation evaluation only. No MovieLens Test scoring. No Train+Validation refits.

---

## 1. Objective and approved experimental design

**Research question:** When does learning individual preferences translate into better recommendations?

Three tasks on the same frozen Development snapshot:

| Task | Question | Primary metric / population |
|---|---|---|
| A | Full-catalog ranking of future positives (4–5) | Macro NDCG@10, Rule B (509 users / 13,792 targets) |
| B | Preference discrimination among observed rated items | Macro preference AUC, frozen common-scoreable cohort (291 users) |
| C | Numerical rating prediction | Clipped RMSE [1,5], warm pairs (25,718) |

Approved matrix: reuse pilot **B0**; fit **B1, B2, S1, E1, E2** (exactly five new ALS fits); estimate Global Mean + User+Item Bias grid; select **E0** by Validation RMSE only.

Practical ranking reference: **+3% relative NDCG@10 vs Recent Popularity 90d** ≈ absolute +0.004022 (baseline NDCG ≈ 0.134063 → ≈ 0.138085).

---

## 2. Repository state and preservation

Preservation roots (Electronics protocol/artifacts/closure, MovieLens data, pilot factors/runs, pilot report) were hashed **before** and **after** the benchmark.

| Check | Result |
|---|---|
| Before file count | 539 |
| After vs before | 0 changed, 0 missing, 0 added |
| Preserved | **Yes** |

New work is isolated under:

- `artifacts/movielens_1m/feedback_benchmark/`
- `experiments/movielens/movielens_feedback_benchmark/`
- MLflow experiment `movielens_1m_feedback_benchmark`

---

## 3. Spark ALS-WR correction and verification

Spark **4.0.1** `ALS.scala` `computeFactors`:

- **Implicit:** `numExplicits` increments only when `rating > 0`. Negative encoded inputs contribute confidence \(c=1+\alpha|r|\) with preference target \(p=0\), but **do not** increase the ALS-WR regularization count.
- **Explicit:** `numExplicits` counts **all** retained observations (including zero/negative residuals).

Verified with source inspection plus deterministic unit tests (`tests/test_feedback_als_semantics.py`, 5 passed). Design report section corrected accordingly.

**Signed ALS interpretation (qualified):** with α=10, positives map to \((p,c)=(1,11)\), negatives to \((0,11)\), missing to \((0,1)\). Relative to Binary on a *fixed* support, Signed adds a confidence-weighted penalty \(\alpha\sum_{(u,i)\in N}(x_u^\top y_i)^2\) on historical negatives—not a −1 regression target. Supports also differ (Signed adds users/items with only negative observations), so full fitted models are **not** “Binary plus one term.”

---

## 4. Data representations and factor support

| Representation | Users | Items | Observations | Notes |
|---|---:|---:|---:|---|
| Binary (B0/B1/B2) | 5,386 | 3,468 | 461,081 | 4–5 → +1; 1–3 omitted |
| Signed (S1) | 5,390 | 3,626 | 590,595 | +1 / −1; 3 omitted; 129,514 negatives |
| Explicit residual | 5,390 | 3,662 | 797,116 | All Train ratings; residuals via E0 |

Matches diagnostic expectations. Historical catalog remains the full Train item universe (3,662); no representation-specific catalog shrinkage.

**Zero factors (tol \(10^{-8}\)):** S1 has **4 exact-zero user** and **158 exact-zero item** factors (present, not treated as missing). Binary/Explicit residual fits have none. Zero-valued factors were scored as present per declaration.

---

## 5. Bias model selection and residual construction

Bias grid on Train; select by Validation warm-pair **clipped** RMSE (tie → larger λ):

| λ | Val RMSE (clipped) | Converged |
|---:|---:|---|
| 1 | 0.905438 | No (hit max_iter 500) |
| **5** | **0.903336** | Yes (173 iter) |
| 10 | 0.903385 | Yes (98 iter) |

**Selected E0: λ = 5.** Residuals \(e_{ui}=r_{ui}-(\mu+b_u+b_i)\) unclipped; n = 797,116; mean ≈ −0.0028; std ≈ 0.900; min/max ≈ −4.89 / +4.92.

E1 (rank 32) and E2 (rank 64) are Spark **explicit** ALS on the same residual table; scores reconstructed as \(\mu+b_u+b_i+x_u^\top y_i\) (two-stage, not jointly optimized biased MF).

---

## 6. Full-catalog ranking results (Task A)

Population verified: **509** Rule B users, **13,792** eligible positive targets.

### Rule B macro metrics

| Model | NDCG@10 | Precision@10 | Recall@10 | Coverage@10 | Top-10 overlap vs RP90 |
|---|---:|---:|---:|---:|---:|
| Random | 0.0088 | 0.0083 | 0.0019 | 0.750 | — |
| Historical Popularity | 0.1334 | 0.1195 | 0.0493 | 0.033 | — |
| Recent Popularity 90d | **0.1341** | 0.1189 | 0.0550 | 0.032 | — |
| B0 (reused) | 0.1250 | 0.1026 | 0.0662 | 0.229 | — |
| B1 | 0.1278 | 0.1043 | 0.0702 | 0.233 | — |
| B2 | 0.0937 | 0.0837 | 0.0528 | 0.312 | — |
| **S1** | **0.1343** | 0.1112 | **0.0787** | 0.216 | 0.161 |
| E0 | 0.0397 | 0.0401 | 0.0171 | 0.013 | — |
| E1 | 0.0386 | 0.0397 | 0.0167 | 0.019 | 0.098 |
| E2 | 0.0386 | 0.0397 | 0.0167 | 0.019 | — |

![NDCG@10](../../../experiments/movielens/movielens_feedback_benchmark/plots/fig1_ndcg10_rule_b.png)

Validation ranking leader (eligible candidates including baselines): **S1** (point estimate only slightly above RP90).

### Selected paired NDCG@10 (Rule B; 2,000-user bootstrap, seed 42; exploratory)

| Comparison | Δ | 95% CI | Rel. Δ |
|---|---:|---|---:|
| B1 − B0 | +0.0028 | [−0.0009, +0.0067] | +2.3% |
| B2 − B0 | −0.0313 | [−0.0407, −0.0229] | −25.0% |
| S1 − B0 | +0.0093 | [+0.0001, +0.0183] | +7.5% |
| S1 − RP90 | +0.0002 | [−0.0178, +0.0175] | +0.18% |
| B1 − RP90 | −0.0063 | [−0.0234, +0.0102] | −4.7% |
| B0 − RP90 | −0.0091 | [−0.0261, +0.0075] | −6.8% |
| E1 − E0 | −0.0011 | [−0.0026, +0.0004] | −2.7% |
| E2 − E0 | −0.0011 | [−0.0027, +0.0004] | −2.8% |
| E1 − RP90 | −0.0954 | [−0.1128, −0.0790] | −71.2% |

![Paired vs RP90](../../../experiments/movielens/movielens_feedback_benchmark/plots/fig2_paired_ndcg_vs_rp90.png)

**+3% practical reference:** no candidate’s point-estimate lift vs RP90 reaches ≈0.004. S1’s paired CI vs RP90 **includes zero**.

Implicit Rule B users were fully factor-backed (0 user-level popularity fallback slots at K=10 for B0/B1/B2/S1). Explicit models use bias-only when residuals are unavailable; Rule B lists were finite throughout.

---

## 7. Observed-item preference discrimination (Task B)

Eligible Validation users with ≥1 pos (4–5) and ≥1 neg (1–2): **312**.  
Frozen B0-complete common cohort: **291** (matches diagnostic). B0 common AUC **0.7436** reproduces the diagnostic (0.74355).

| Model | Common AUC (n=291) | Full eligible (n scored / skipped) |
|---|---:|---|
| Historical Popularity | 0.7076 | 0.7096 (312 / 0) |
| Recent Popularity 90d | 0.7064 | 0.7086 (312 / 0) |
| B0 | 0.7436 | 0.7436 (291 / 21) |
| B1 | 0.7524 | 0.7524 (291 / 21) |
| B2 | 0.7363 | 0.7363 (291 / 21) |
| S1 | 0.7632 | 0.7643 (307 / 5) |
| E0 | 0.7732 | 0.7749 (312 / 0) |
| E1 | 0.7798 | 0.7814 (312 / 0) |
| **E2** | **0.7803** | 0.7819 (312 / 0) |

![Preference AUC](../../../experiments/movielens/movielens_feedback_benchmark/plots/fig3_preference_auc.png)

### Paired AUC (common cohort; exploratory)

| Comparison | Δ | 95% CI |
|---|---:|---|
| B1 − B0 | +0.0089 | [+0.0034, +0.0149] |
| B2 − B0 | −0.0072 | [−0.0222, +0.0080] |
| S1 − B0 | +0.0196 | [+0.0073, +0.0325] |
| E1 − E0 | +0.0066 | [+0.0026, +0.0114] |
| E2 − E0 | +0.0071 | [+0.0029, +0.0121] |
| E2 − E1 | +0.0005 | [+0.0001, +0.0012] |
| B0 − RP90 | +0.0372 | [+0.0082, +0.0665] |
| S1 − RP90 | +0.0568 | [+0.0286, +0.0861] |
| E1 − RP90 | +0.0734 | [+0.0482, +0.0982] |

Supplementary end-to-end AUC mixing raw implicit scores with popularity counts was **not** implemented (would violate declared score semantics); common-cohort comparison remains primary.

---

## 8. Numerical rating prediction (Task C)

Warm pairs: **25,718**. Implicit scores are not evaluated with RMSE/MAE.

| Model | RMSE (clip) | MAE (clip) | Clip rate | RMSE unclipped |
|---|---:|---:|---:|---:|
| Global Mean | 1.1047 | 0.9157 | 0 | 1.1047 |
| E0 (λ=5) | 0.9033 | 0.7038 | 0.17% | 0.9034 |
| E1 | 0.8969 | 0.6990 | 0.17% | 0.8969 |
| **E2** | **0.8966** | **0.6988** | 0.17% | 0.8967 |

![Rating RMSE](../../../experiments/movielens/movielens_feedback_benchmark/plots/fig4_rating_rmse.png)

User-clustered bootstrap on **clipped** RMSE:

| Comparison | Δ RMSE | 95% CI |
|---|---:|---|
| E1 − E0 | −0.00647 | [−0.0102, −0.0037] |
| E2 − E0 | −0.00670 | [−0.0106, −0.0038] |

Residual factors improve RMSE beyond bias-only; intervals exclude zero. Gains are small relative to Global Mean → E0.

---

## 9. Direct Binary versus Signed comparison (B0 vs S1)

| Axis | B0 | S1 | Finding |
|---|---:|---:|---|
| Train obs | 461,081 | 590,595 | +129,514 negatives |
| User / item support | 5,386 / 3,468 | 5,390 / 3,626 | Broader Signed support |
| Zero factors | 0 / 0 | 4 users / 158 items | Degenerate rows present |
| Rule B NDCG@10 | 0.1250 | 0.1343 | S1 better; CI vs B0 excludes 0 |
| vs RP90 NDCG | −0.0091 | +0.0002 | S1 ties Popularity in uncertainty |
| Common AUC | 0.7436 | 0.7632 | Signed improves discrimination |
| Recall@10 | 0.0662 | 0.0787 | Signed recovers more targets |
| Coverage@10 | 0.229 | 0.216 | Slightly less catalog spread |

Negatives improve **conditional preference AUC** and lift ranking vs B0, but do **not** produce a clear full-catalog win over Recent Popularity under the +3% reference or paired CI.

---

## 10. Incremental value of latent factors over bias-only

- **Ranking:** E0/E1/E2 NDCG ≈ 0.039–0.040, far below Popularity and Binary/Signed. Residual factors do **not** help full-catalog ranking; E1/E2 ≤ E0 point estimates (CI includes 0).
- **Preference AUC:** E0 already leads Popularity and Binary (0.773). E1/E2 add a small but CI-supported lift over E0.
- **RMSE:** E1/E2 beat E0 with CI excluding 0.

Bias-only item order (\(b_i\)) is a strong observed-preference control but a weak full-catalog ranker—consistent with popularity-like global structure without collaborative long-tail retrieval.

---

## 11. Global-order and personalization controls

Focused controls on S1, strongest Binary by Val NDCG (**B1**), and strongest Explicit residual by Val NDCG (**E1**):

| Model | Pers. NDCG | Item-mean NDCG | Mean perm NDCG | Pers. AUC | Item-mean AUC | Mean perm AUC |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 0.1343 | **0.1351** | ~0.079 | **0.763** | 0.719 | ~0.642 |
| B1 | 0.1278 | **0.1356** | ~0.082 | **0.752** | 0.705 | ~0.644 |
| E1 | 0.0386 | 0.0395 | ~0.039 | **0.780** | 0.773 | ~0.774 |

![Personalization](../../../experiments/movielens/movielens_feedback_benchmark/plots/fig6_personalization_controls.png)

Interpretation (non-interchangeable claims):

1. **Aligned user factors contain predictive information** for implicit models: permutation collapses NDCG and AUC.
2. **Global factor order** (item-mean) matches or slightly **beats** personalized NDCG for B1/S1, while personalized factors win on preference AUC.
3. **Beating Popularity** is a separate claim: item-mean B1 ≈ RP90 NDCG; personalized B1 does not; S1 personalized ≈ RP90 without clearing the +3% bar.

For E1, user-factor permutation barely moves ranking (bias dominates) and only mildly hurts AUC—latent residuals are secondary for ranking.

Deferred γ-damping hypothesis (§16 of the authorization) was **not** scored.

---

## 12. Focused error analysis

Target-count bins (macro NDCG weights users equally; large per-user gaps in the 50+ bin still move the mean):

**S1 vs structure (Rule B):** NDCG@10 rises with target count (1: 0.064 → 50+: 0.347). High-target users dominate *differences*, not because of pair-weighting.

Compact feedback effects:

- Signed/Binary raise **Coverage@10** (~0.22–0.31) vs Popularity (~0.03) and cut Top-10 overlap with RP90 (S1 overlap 0.16).
- Explicit residual models remain near-bias global orders (low coverage, weak ranking).
- Stronger α (B2) hurt ranking and did not help AUC vs B0.

---

## 13. Cross-task synthesis

![NDCG vs AUC](../../../experiments/movielens/movielens_feedback_benchmark/plots/fig5_ndcg_vs_auc.png)

- **Stronger Binary regularization (B1):** modest NDCG/AUC gains vs B0; neither beats RP90 on ranking; AUC CI vs B0 excludes 0.
- **Higher positive confidence (B2):** clear ranking damage; AUC not improved.
- **Signed negatives (S1):** best ranking point estimate among collaborative models; clear AUC gain vs B0; ranking vs RP90 unresolved.
- **Numerical ratings / residuals:** best preference AUC and RMSE; worst full-catalog ranking.
- **Preference ≠ ranking:** models that best separate liked vs disliked *observed* items (E2, E0) are not competitive full-catalog recommenders.
- **Training objective ↔ eval task:** implicit positive (and signed) objectives align better with retrieval/ranking; residual MSE aligns with rating error and pairwise observed preference, not catalog NDCG.

No causal claims about Electronics vs MovieLens.

---

## 14. Statistical and practical significance

- All Validation intervals are **exploratory** (same set used for comparison and selection; multiple looks).
- Interval containing 0 ≠ demonstrated equivalence.
- **Practical +3% NDCG reference:** **not met** by any candidate’s point estimate vs RP90.
- Paired superiority vs RP90 on ranking: **not supported** for S1/B1/B0 (CIs include 0 or favor RP90). Preferential AUC superiority vs RP90 **is** supported for B0/S1/E1.

---

## 15. Task-specific Validation leaders

| Task | Leader | Metric |
|---|---|---|
| A Ranking (Rule B NDCG@10) | **S1** (among all evaluated; ≈ RP90) | 0.1343 |
| A Strongest Binary | **B1** | 0.1278 |
| A Strongest Explicit residual family | **E1** (≈ E2; both ≪ Popularity) | 0.0386 |
| B Preference AUC (common) | **E2** | 0.7803 |
| C Rating RMSE | **E2** | 0.8966 |

Engineering default for ranking remains a separate product decision; empirical NDCG leader ≠ automatic promotion.

---

## 16. Computational cost and implementation status

| Fit | Status | Wall time (s) |
|---|---|---:|
| B0 | Reused pilot factors | — |
| B1 | New | 6.25 |
| B2 | New | 2.37 |
| S1 | New | 2.27 |
| E1 | New | 2.23 |
| E2 | New | 4.23 |
| **Total new ALS** | **5** | **~17** (+ bias/residuals; train script ~25 s total) |

Implementation additions (minimal): `feedback_encodings.py`, `preference_auc.py`, `bias_scoring.py`, ALS custom export / normal-equation checks, benchmark scripts under `experiments/movielens/movielens_feedback_benchmark/scripts/`.

Tests: `tests/test_feedback_als_semantics.py` (5) + scoring/metrics/baselines regression (**78 passed**).

Environment: Python 3.11.14, Spark 4.0.1, OpenJDK 21, `uv`.

---

## 17. Limitations

Subsequent final evaluation and model-selection outcomes are recorded in the MovieLens final closure.


## Appendix A — Central cross-task table

Populations: NDCG/Recall/Coverage = Rule B; Preference AUC = common 291; RMSE/MAE = warm 25,718 (explicit only).

| Model | NDCG@10 | Recall@10 | Coverage@10 | Preference AUC | RMSE | MAE |
|---|---:|---:|---:|---:|---:|---:|
| Random | 0.0088 | 0.0019 | 0.750 | — | — | — |
| HistPop | 0.1334 | 0.0493 | 0.033 | 0.7076 | — | — |
| RP90 | 0.1341 | 0.0550 | 0.032 | 0.7064 | — | — |
| B0 | 0.1250 | 0.0662 | 0.229 | 0.7436 | — | — |
| B1 | 0.1278 | 0.0702 | 0.233 | 0.7524 | — | — |
| B2 | 0.0937 | 0.0528 | 0.312 | 0.7363 | — | — |
| S1 | 0.1343 | 0.0787 | 0.216 | 0.7632 | — | — |
| E0 | 0.0397 | 0.0171 | 0.013 | 0.7732 | 0.9033 | 0.7038 |
| E1 | 0.0386 | 0.0167 | 0.019 | 0.7798 | 0.8969 | 0.6990 |
| E2 | 0.0386 | 0.0167 | 0.019 | 0.7803 | 0.8966 | 0.6988 |

## Appendix B — Artifact paths

| Artifact | Path |
|---|---|
| Declaration | `experiments/movielens/movielens_feedback_benchmark/declarations/benchmark_declaration.json` |
| Train summary | `experiments/movielens/movielens_feedback_benchmark/results/train_summary.json` |
| Eval summary | `experiments/movielens/movielens_feedback_benchmark/results/eval_summary.json` |
| Tasks A/B/C JSON | `experiments/movielens/movielens_feedback_benchmark/results/task_{a_ranking,b_preference,c_rating}.json` |
| Common AUC cohort | retained private user-level cohort JSON (not published; aggregate AUC metrics are in `task_b_preference.json` / `eval_summary.json`) |
| Factor norms | `experiments/movielens/movielens_feedback_benchmark/results/factor_norm_diagnostics.json` |
| Preservation | `experiments/movielens/movielens_feedback_benchmark/results/preservation_{before,after}.json` |
| Factors / bias / residuals / top-20 | `artifacts/movielens_1m/feedback_benchmark/{factors,bias,residuals,runs}/...` |
| Figures | `experiments/movielens/movielens_feedback_benchmark/plots/` |
| This report | `docs/research/movielens/movielens_feedback_representation_benchmark_report.md` |
