# MovieLens — Feedback Representation Design Report

**Milestone type:** Diagnostic, methodological review, and experimental design (no new training).  
**Git checkpoint at start:** `99a2a3d76ec2019217b29ca8d6720c3e04090b9c` (verified).  
**Diagnostic namespace:** `experiments/movielens/movielens_feedback_design/`  
**Scripts:** `experiments/movielens/movielens_feedback_design/scripts/`  
**Machine-readable results:** `experiments/movielens/movielens_feedback_design/results/`  

**Confirmations:** No new ALS/MF training; no MovieLens Test scoring or Test outcome analysis; no serving development; no automatic commit.

---

## 1. Repository and preservation status

| Check | Result |
|---|---|
| HEAD | `99a2a3d76ec2019217b29ca8d6720c3e04090b9c` (`feat: add movielens 1m validation pilot`) |
| Electronics namespaces | Untouched (`data/processed/protocol_v1/`, `artifacts/protocol_v1/`, M2b results) |
| MovieLens processed / artifacts | Preserved; diagnostics only re-scored Validation with frozen factors |
| MLflow experiment | `movielens_1m_pilot` (historical; not extended) |
| Isolation hook | Active in diagnostic runner; `blocked_attempts = 0` |
| New namespace | `experiments/movielens/movielens_feedback_design/` only (+ this report + Electronics doc corrections) |

Electronics experimental closure remains in force. MovieLens temporal split `ml1m_g1` and snapshots `ml1m_dev_train_to_val` / `ml1m_final_trainval_to_test` are unchanged.

---

## 2. Electronics documentation corrections

Applied only to `docs/research/electronics_final_closure.md`. No Electronics re-runs.

### 2.1 Category overlap (D.2)

**Issue:** The consolidated table used **target-weighted** observed overlap (L1 0.715) with an excess computed from **user-macro** (0.7225 − 0.6338 = +0.0887), so L1 arithmetic was inconsistent (0.715 − 0.634 ≠ +0.089).

**Correction (user-macro; source `stage_b_category_signal.json`):**

| Granularity | Observed (user-macro) | Expected | Excess |
|---|---:|---:|---:|
| L1 | 0.7225 | 0.6338 | +0.0887 |
| L2_pooled | 0.3943 | 0.2810 | +0.1133 |

Target-weighted shares (not used for excess): L1 0.7152, L2_pooled 0.3954.

### 2.2 Graph target recoverability (F)

**Issue:** Closure text said ~9.6% of *eligible targets* are connected. The contextual study and artifact definition are **user-level**.

| Definition | Value |
|---|---:|
| User-level hit coverage (≥1 retrievable target) | **0.0957 (~9.6%)** |
| Macro user-level target recall | **~0.053** |
| Micro target recall | **Not separately stored** (`frac_targets_connected_any_support` equals `np.mean(var_user_hit)` and is misnamed) |

Artifact: `experiments/movielens/movielens_feedback_design/results/electronics_doc_corrections.json`.

---

## 3. Verified MovieLens pilot state

Pilot metrics verified against `experiments/movielens/m5_1/{baseline_results,als_eval_and_diag_results}.json`:

| Model | Val Rule B NDCG@10 |
|---|---:|
| Recent Popularity 90d | 0.134063 |
| Historical Popularity | 0.133384 |
| Binary Implicit ALS r32, α10, reg0.05 ★ | 0.124981 |
| Binary Implicit ALS r64, α40, reg1 | 0.121465 |
| Binary Implicit ALS r64, α40, reg0.05 | 0.091273 |
| Random | 0.008788 |

All match (`pilot_and_split_verification.json`). Selected pilot ALS: `als_implicit_r32_reg0.05_a10`. Factors: `artifacts/movielens_1m/factors/ml1m_dev_train_to_val/ML1M_20261204T210717Z_a6c8e73e/...`.

---

## 4. Temporal protocol review

### 4.1 Frozen split (verified)

| Partition | Rows | Cutoff / window |
|---|---:|---|
| Train | 797,116 | `t < 2000-12-02 UTC` |
| Validation | 103,106 | `[2000-12-02, 2000-12-30)` = **28 days** |
| Test | 99,987 | `t ≥ 2000-12-30` ≈ **790.74 days** |

No material implementation issue found. Preserve global temporal split, exact full-catalog ranking, all-rating seen masking, macro binary NDCG@10 on Rule B.

### 4.2 Temporal meaning of ratings (Train / Validation only)

Timestamps are **rating publication**, not consumption.

| Population | Finding |
|---|---|
| All Train users (n=5,390) | 53.3% finish Train ratings within &lt;1h; 70.9% within &lt;24h; median span ~0.83h |
| Rule B Train activity (n=509) | Less bursty: 19.6% &lt;1h; median span ~146h (~6.1d) |
| Warm Val gaps (last Train → first Val) | Median ~17d (Rule B); only ~2% resume within 1 day; ~23% within 7 days |
| Gap to first **positive** Val target (Rule B) | Median ~17.1d; mean ~27.4d |

Warm Validation ranking users are typically **returning after days–weeks**, not continuing a same-session burst. Do not treat consecutive published ratings as consecutive watches.

### 4.3 Proposed Test horizons (**not evaluated in this design milestone**)

**Primary:** Full remaining Test period (frozen protocol).  
**Secondary matched 28-day:** `[2000-12-30, 2001-01-27)` UTC, same Train+Val history and frozen scores; reconstruct eligibility for the shorter window only.

**Motivation:** Align Test horizon length with Validation (28d) so relative model comparisons are less confounded by the multi-year Test tail and differing target counts. Horizons are **nested**, not independent holdouts.

**Interpretation:** Shorter horizon → fewer targets/user, different eligible cohort; primary remains the full-horizon scientific claim.  
**Infrastructure:** Existing final snapshot cutoff is already `T2`; a secondary horizon needs an evaluation-window filter on Test interactions and rebuilt cohort/target CSRs — **no retraining**. Changes later: horizon-bounded eval builder + dual reporting; reuse frozen factors/scores.

---

## 5. Three-task evaluation design

Shared training history; no separate training splits.

### Task A — Full-catalog positive-interaction ranking (primary)

Unchanged protocol: exact catalog \(I_H\setminus S_u\), all-rating masking, Rule A/B/cold, macro binary NDCG@10 primary; P/R/NDCG@K; Catalog Coverage@10; paired user comparisons. No sampled negatives.

### Task B — Observed-item preference discrimination

Among Validation (or later Test) **observed** ratings: positives {4,5}, negatives {1,2}, neutrals {3} excluded. Per-user pairwise AUC with tie φ=0.5; macro mean over users with ≥1 pos and ≥1 neg. Conditional diagnostic — not catalog-wide preference.

### Task C — Numerical rating prediction

Warm user–item pairs; RMSE primary, MAE secondary; clip to [1,5] when documented. Only for models with interpretable rating estimates (not implicit ALS scores).

**Conceptual identity (not independence):**  
\(P(O_{ui}=1,R_{ui}\ge4\mid H_u)=P(O_{ui}=1\mid H_u)\,P(R_{ui}\ge4\mid O_{ui}=1,H_u)\).  
MovieLens cannot identify exposure/consumption/selection separately. Improving Task B/C without Task A is scientifically informative, not failure.

---

## 6. Preference AUC feasibility and pilot results

**Validation warm pairs:** 25,718.  
**Eligible users (≥1 pos & ≥1 neg):** **312** (100% overlap with Rule B).  
Pos/neg among eligible: 12,433 / 4,655; median pairs/user = 54.  
Factor coverage (selected ALS): 312/312 users; 2,768/2,795 items (21 users skipped for incomplete item factors).  
**Assessment: adequate** for macro AUC (not for fine subgroup claims).

| Model (common n=291) | Macro AUC |
|---|---:|
| Selected Binary ALS | **0.7436** |
| Historical Popularity | 0.7076 |
| Recent Popularity 90d | 0.7064 |
| Item-mean ALS (global) | 0.7037 |

Paired ALS − Recent: **+0.0372** (95% CI [+0.0082, +0.0665]).  
ALS discriminates observed likes vs dislikes better than popularity, while trailing on primary ranking NDCG.

---

## 7. Rating-prediction feasibility

Warm pairs: 25,718 (mean rating 3.48; counts 1→1464, 2→3240, 3→7222, 4→9101, 5→4691).  
Infrastructure ready: `fit_global_mean`, `fit_user_item_bias`, `evaluate_rating_predictions`, Explicit ALS family. **No rating models fitted this milestone.**

---

## 8. Target-count metric diagnostics (Validation Rule B)

Re-scored frozen ALS vs Recent Popularity by eligible target count:

| Bin | n | RP NDCG@10 | ALS NDCG@10 | Δ (ALS−RP) |
|---|---:|---:|---:|---:|
| 1 | 87 | 0.020 | 0.040 | **+0.021** |
| 2–4 | 123 | 0.036 | 0.056 | **+0.021** |
| 5–9 | 65 | 0.068 | 0.064 | −0.004 |
| 10–19 | 78 | 0.076 | 0.110 | **+0.034** |
| 20–49 | 76 | 0.218 | 0.193 | −0.025 |
| **50+** | 80 | **0.441** | **0.323** | **−0.117** |

ALS wins among sparse-target users; Popularity dominates the high-target head that heavily influences macro NDCG. Macro Recall can favor ALS (few-target hits inflate recall) while macro NDCG still favors Popularity — consistent with the pilot. **Do not redefine the cohort from these bins.**

---

## 9. Item-mean ALS control

Global scores \(s_i=\bar x^\top y_i\) from factor-backed Train users; same masking/candidates.

| Model | NDCG@10 | Recall@10 | Cov@10 |
|---|---:|---:|---:|
| Recent Popularity | 0.1341 | 0.0550 | 0.0317 |
| Historical Popularity | 0.1334 | 0.0493 | 0.0328 |
| **Item-mean ALS** | **0.1352** | 0.0553 | 0.0309 |
| Personalized ALS | 0.1250 | **0.0662** | **0.2291** |

Paired personal − item-mean NDCG@10: **−0.0102** (CI includes negative; personalization **hurts** primary NDCG vs the ALS global order). Item-mean ≈ Recent Pop on ranking; personalization drives coverage/recall and preference AUC, not Top-10 NDCG.

---

## 10. Improved factor-permutation results

Finer strata on **historical positive counts**: 1–19 (51), 20–49 (75), 50–99 (124), 100–199 (137), 200+ (122). Seeds 42/43/44; 100% of Rule B user factors changed.

| Quantity | Value |
|---|---:|
| Original NDCG@10 | 0.1250 |
| Shuffled mean (range) | 0.0811 [0.0795, 0.0834] |
| Relative drop | **−35.1%** |
| Pref. AUC under shuffle (seed 42) | 0.625 (vs original 0.744) |

Still strong evidence of **user-specific predictive information**, weaker drop than the coarse pilot bin (93% of users in `20+`). Does **not** imply ALS beats Popularity.

---

## 11. Spark ALS objective and implementation audit

**Correction (owner-verified against Spark 4.0.1 `ALS.scala` `computeFactors`):** an earlier draft incorrectly stated that implicit ALS-WR scales with the *total* number of retained training observations. Spark’s `numExplicits` counter increments **only when `rating > 0`** in the implicit branch; negative observations do **not** increase the ALS-WR coefficient. In the explicit branch, `numExplicits` counts **all** retained observations (including zero and negative residuals).

- **Installed:** PySpark **4.0.1** (matches expectation).  
- **Implicit:** \(p_{ui}=\mathbf{1}(r_{ui}>0)\), \(c_{ui}=1+\alpha|r_{ui}|\) on observed inputs; unobserved pairs \(p=0,c=1\) via Gram trick; ridge \(\lambda n_u^+\) with \(n_u^+=|\{i:r_{ui}>0\}|\).  
- **Explicit:** observed only; ridge \(\lambda n_u\) with \(n_u=|O_u|\) (all residuals).  
- **Signed ALS:** input \(r=-1\) ⇒ preference target **0** with confidence \(1+\alpha\), **not** a regression target of −1. On a fixed common support, Signed adds a confidence-weighted penalty \(\alpha\sum_{(u,i)\in N}(x_u^\top y_i)^2\) relative to Binary, but full fitted models also differ in factor support.  
- Source: [Apache Spark v4.0.1 ALS.scala](https://github.com/apache/spark/blob/v4.0.1/mllib/src/main/scala/org/apache/spark/ml/recommendation/ALS.scala); repo `normal_equation_check` updated accordingly.

---

## 12. Feedback-representation support and candidate coverage

Train history under encodings (no new fits):

| Encoding | Users | Items | Obs |
|---|---:|---:|---:|
| Binary (4–5) | 5,386 | 3,468 | 461,081 |
| Signed (4–5 & 1–2) | 5,390 | 3,626 | 590,595 |
| Explicit (all) | 5,390 | 3,662 | 797,116 |

Signed adds **4** users and **158** items vs binary; explicit adds **194** items vs binary. Rule B targets whose item lacks binary positive support: **10 / 13,792 (0.07%)**.

**Scoring behavior (existing):** missing user → Historical Popularity; missing item factors → popularity fill; `score_pairs` → NaN; rating bias uses \(0\) for unseen ids.

**Proposed comparison policy (for approval, not implemented):**  
1. Primary Task A: frozen catalog + eligibility + existing popularity fallback; report fallback rates.  
2. Task B: common eligible cohort; report incomplete-factor skips.  
3. Task C: warm pairs; bias-only must yield finite preds; no silent drops.  
4. Secondary common-scoreable tables for factor diagnostics.

---

## 13. Proposed Test horizons

See §4.3. Test work required a separate final-evaluation authorization (completed in the final MovieLens evaluation).

---

## 14. Concrete proposed training matrix

**Budget:** 5–6 new ALS fits (+ inexpensive bias). Reuse pilot Binary results.

| ID | Family | Config | Scientific question |
|---|---|---|---|
| B0★ | Binary Implicit (reuse) | r32, α10, reg0.05 | Frozen pilot reference |
| B1 | Binary Implicit (**new**) | r32, α10, **reg0.2** | Does stronger ALS-WR fix overweighting of heavy users vs Popularity? |
| B2 | Binary Implicit (**new**) | r32, **α40**, reg0.05 | Does higher confidence sharpen positives without r64 overfitting? |
| B3 (optional) | Binary Implicit (**new**) | **r16**, α10, reg0.05 | Does lower capacity reduce mid-tail over-dispersion vs NDCG? |
| S1 | Signed Implicit (**new**) | Match B0: r32, α10, reg0.05; encode 4–5→+1, 1–2→−1, omit 3 | Does P=0 high-confidence negatives improve Task B and/or Task A? |
| E0 | Bias-only control | λ grid on Val (e.g. {1,5,10}); no latent | Rating Task C baseline; ranking optional diagnostic |
| E1 | Explicit residual MF (**new**) | Bias (λ★) then Explicit ALS on residuals, **r32, reg0.2**, maxIter=10, seed=42 | Do residual factors beat bias-only on RMSE and help ranking? |
| E2 | Explicit residual MF (**new**) | Same biases; Explicit ALS **r64, reg0.2** | Capacity vs overfitting on residuals |

**Prefer omitting B3** if owner wants the minimum matrix (**5 new ALS fits**: B1, B2, S1, E1, E2).

**Explicit two-stage notes:** Not jointly optimized biased MF. Reconstruct \(\hat r=\mu+b_u+b_i+x_u^\top y_i\). Ranking uses **unclipped** scores; RMSE/MAE use **clipped** [1,5]. Residual zeros/negatives are valid explicit targets. Missing factors: bias-only fallback for rating; ranking fallback policy per §12.

---

## 15. Proposed selection and stopping rules

**Predeclared before seeing new outcomes:**

1. **Primary recommendation selection:** Validation Rule B macro NDCG@10 only. Preference AUC and RMSE **must not** replace it if ranking is unfavorable.  
2. **Task-specific champions allowed:** e.g. best ranking model ≠ best AUC ≠ best RMSE.  
3. **Controls:** Recent Popularity (and Historical); Binary B0; item-mean ALS diagnostic (not a candidate); bias-only for rating; Signed vs Binary compared with coverage/fallback disclosure.  
4. **Evidence bar (MovieLens-specific; do not inherit Electronics +2% blindly):**  
   - **Statistical:** paired user bootstrap 95% CI for ΔNDCG@10 vs strongest popularity baseline excludes 0.  
   - **Practical:** relative lift **≥ +3%** of baseline NDCG@10 (**≈ +0.004** at current ~0.134) **or** absolute Δ ≥ 0.005 — choose the stricter of the two vs the frozen baseline. Justification: Val Rule B n=509 is small; CI width for ALS−RP in the pilot already spanned ~0.03; a +2% bar (~0.0027) is within noise.  
   - **Operational:** also report Cov@10 and mean Top-10 overlap; reject “wins” that are numerically tiny with near-identical lists unless CI-clear and ≥ practical bar.  
5. **Personalization evidence:** fine-strata permutation and/or item-mean control; required for claims of user-specific value, separate from beating Popularity.  
6. **Stopping:** After the declared matrix, **stop**. At most one narrow extension only if a specific pre-stated contrast is ambiguous (not preauthorized now). **Do not** continue solely because no personalized model beats Popularity.  
7. **No multi-objective aggregate score.**

---

## 16. Computational and engineering feasibility

| Resource | Assessment |
|---|---|
| Env | Python 3.11, Spark 4.0.1, `uv`, Apple Silicon 16 GB |
| Reuse | Snapshots, CSR masks, NumPy scoring, MLflow, factor export, bias fitters |
| Cost | Pilot ALS fits were minutes-scale; 5–6 fits + bias + Val scoring is comfortable locally |
| Minimal changes | Signed input builder; residual pipeline (bias → residual parquet → Explicit ALS → reconstruct); Task B AUC evaluator; optional 28d Test eval filter later |
| Avoid | New serving architecture, broad grids, multi-dataset abstractions |

---

## 17. Remaining limitations

See the MovieLens final closure for subsequent authorization and evaluation outcomes.


## Artifact index

| Path | Content |
|---|---|
| `docs/research/movielens/movielens_feedback_representation_design_report.md` | This report |
| `experiments/movielens/movielens_feedback_design/scripts/lib.py` | Shared helpers |
| `experiments/movielens/movielens_feedback_design/scripts/run_diagnostics.py` | Reproducible diagnostic runner |
| `experiments/movielens/movielens_feedback_design/results/*.json` | Machine-readable outputs |
| `docs/research/electronics_final_closure.md` | D.2 / F corrections only |

---

