# MovieLens Final Experimental Closure

**Experiment ID:** `ML1M_FE_20261205T013653Z_df498848`  
**Declaration SHA-256:** `769f0c5d61be1c5fe838830cea59627462101e0f33c9f69f333b9c09f2638671`  
**Declaration created (UTC):** `2026-12-05T01:36:53Z`  
**Final snapshot:** `ml1m_final_trainval_to_test` · Cutoff `2000-12-30T00:00:00Z`  
**Git at declaration / evaluation:** `5bac4a5c8be73f0ab02fba156fd3fd37b7726bef`  
**Validation-selected ranking model (frozen before Test):** **S1-G025** (Signed Implicit ALS + inference-time γ=0.25)

This document is the self-contained research closure for MovieLens 1M. It consolidates motivation, Development evidence, held-out Test results on two nested horizons, reproducibility records, and an engineering handoff. **Amazon Electronics and MovieLens experimental research are both complete. Serving and engineering integration are deferred.**

---

## 1. Scientific question and three-task framework

**Central question:** When does learning individual preferences translate into better recommendations?

The MovieLens program separated three related but distinct predictive tasks:

| Task | Question | Primary metric / population |
|---|---|---|
| **A** | Full-catalog ranking of future positive interactions (ratings 4–5) | Macro binary NDCG@10 on Rule B |
| **B** | Preference discrimination among observed rated items (4–5 vs 1–2; neutrals excluded) | Macro user-level preference AUC on a frozen common-scoreable cohort |
| **C** | Numerical rating prediction | RMSE with predictions clipped to [1, 5] on warm pairs |

**Why three tasks?** Pilot and feedback diagnostics showed that a model can learn user-specific structure (permutation collapse; preference AUC above Popularity) without beating Popularity on full-catalog NDCG. Collapsing everything into a single ranking leaderboard would have hidden that dissociation. Task B is **conditional** on observed rated items—not an unbiased estimate of preferences over the unobserved catalog. Implicit scores are not evaluated with RMSE/MAE.

**Practical ranking reference (project-specific, not commercial utility):** +3% relative NDCG@10 vs Recent Popularity 90d on the **same** evaluation window. Absolute Validation threshold ≈0.138085 is **not** reused as a Test threshold; Test uses 1.03× the horizon’s own RP90 NDCG.

---

## 2. Repository preflight, checkpoints, and preservation

### 2.1 Git checkpoints (historical execution evidence)

| Checkpoint | Role |
|---|---|
| `99a2a3d…` | MovieLens Validation pilot |
| `1d73915…` | Feedback-representation encodings and Task B/C scoring |
| `5bac4a5…` | Inference-time personalization shrinkage (+ tests) |

Final evaluation was declared and run with working tree based on `5bac4a5`. The only code change required for final fitting was allowing `ml1m_final_trainval_to_test` under `allow_final=True` in `assert_training_snapshot` / namespace isolation (`src/models/als_protocol.py`), plus `tests/test_final_evaluation_guards.py`. Historical git porcelain: `preservation_before` recorded `M src/models/als_protocol.py`; `preservation_after` recorded that modification plus untracked `tests/test_final_evaluation_guards.py`. Those changes were **not** committed as part of the evaluation milestone.

### 2.2 Historical declaration hashes (verified)

| Experiment | ID | Declaration SHA-256 |
|---|---|---|
| Feedback benchmark | `ML1M_FB_20261205T003552Z_2d844fe9` | `80a1f4452fa033349d6463a2ab3bfffbfc543cc3fd028c7aa70117ebce048ba6` |
| Shrinkage | `ML1M_PS_20261205T005506Z_2fd70a9b` | `2a359db0f579ca9bfea53b64ceb26c15705f355efe6da9f113b4f8a099326a91` |
| Final evaluation | `ML1M_FE_20261205T013653Z_df498848` | `769f0c5d61be1c5fe838830cea59627462101e0f33c9f69f333b9c09f2638671` |

### 2.3 Preservation inventories

**Historical execution evidence** (`preservation_before` / `preservation_after`, 2026-12-05): protected roots were

`data/processed/protocol_v1`, `artifacts/protocol_v1`, `experiments/electronics/m2b/results`, `experiments/electronics/electronics_final_experimental_closure`, `data/processed/movielens_1m`, `artifacts/movielens_1m/factors`, `artifacts/movielens_1m/runs`, `docs/research/movielens/m5_1_movielens_pilot_report.md`, feedback declaration + `artifacts/movielens_1m/feedback_benchmark/factors`, shrinkage declaration + `artifacts/movielens_1m/personalization_shrinkage`.

- Comparison after final eval: **563 unchanged; 0 changed; 0 missing; 0 added** (`preserved: true`).
- New final-evaluation artifacts were written under isolated namespaces and did not overwrite Development factors.

**Documentation-task check (this closure pass):** all **563** inventoried protected paths still exist on disk. Content hashes were not re-diffed against the historical inventory in this pass.

### 2.4 Prior Test-scoring claim

Feedback and shrinkage namespaces contained **no** Test-scoring prediction/result artifacts under names suggesting Test evaluation. Prior milestones stated that no model had been scored on MovieLens Test; available artifact layout is **consistent** with that claim. This documentation pass does **not** claim a cryptographic audit of every historical process log.

---

## 3. Dataset, split, and temporal character

| Partition | Window (UTC) | Ratings |
|---|---|---:|
| Train | Before 2000-12-02 | 797,116 |
| Validation | [2000-12-02, 2000-12-30) | 103,106 |
| Test | From 2000-12-30 onward | 99,987 |
| Final history (Train+Val) | Before 2000-12-30 | **900,222** |

MovieLens timestamps record **rating publication** in the web UI, not movie consumption. User activity is bursty: roughly half of users complete all ratings within about an hour; a minority return over weeks/months. Warm evaluation populations are selected (GroupLens ≥20-rating retrospective filter; Rule B requires historical positives and eligible future positives). These facts limit causal claims about “preference persistence” and prevent treating MovieLens–Electronics gaps as sparsity effects alone.

**Final catalog:** 6,013 history users · 3,678 history items (mapping frozen with the final snapshot).

---

## 4. Development arc and why each modeling step happened

### 4.1 Pilot (Validation Rule B, n=509)

Recent Popularity 90d led ranking (**NDCG@10 ≈ 0.134063**). Best declared Binary Implicit ALS (`r32`, α=10, reg=0.05; later labeled **B0**) reached ≈ **0.1250** (−6.8% vs RP90; exploratory paired CI included 0) but beat Popularity on **Recall@10** and **Coverage@10** (~23% vs ~3%).

**Diagnostics that motivated later work:**

- **Item-mean ALS** (replace every user factor by \(\bar{x}\)) ranked near Popularity on NDCG while personalized order had lower NDCG but higher Recall/Coverage and preference AUC—suggesting a strong **global** latent order plus a user-specific component that is not automatically NDCG-optimal.
- **Activity-stratified user-factor permutation (pilot diagnostic):** a single within-activity-bin derangement on the pilot ALS configuration collapsed B0 NDCG (~0.125 → ~0.071; ~−43%) and destroyed Top-10 list agreement—evidence that aligned user factors contain predictive information, distinct from “beats Popularity.”
- **Refined three-seed fine-strata permutation (feedback-design diagnostic):** a separate control using finer historical-positive-count strata (`1-19`, `20-49`, `50-99`, `100-199`, `200+`) and three permutation seeds yielded a mean relative NDCG@10 decline of approximately **35%** (mean relative drop ≈ 0.351; original NDCG@10 ≈ 0.1250). This is a distinct diagnostic from the pilot ~43% result and should not be averaged into a single figure.
-  Among Rule B warm Validation users (n=509), the median gap from the last historical rating to the first Validation **positive** rating is approximately **17.1 days** (`temporal_characterization.json`, `rule_b_warm_gaps.gap_last_train_to_first_pos_val_days.p50`). (For comparison, warm Validation users with any Validation rating include n=541 for the first-Validation-rating gap, median ≈ 16.0 days.) Temporal diagnostics and density contrast with Electronics motivated the three-task protocol and a **matched 28-day Test horizon** nested inside the full Test period.

### 4.2 Feedback representation benchmark (Validation)

**Question:** Does richer explicit feedback improve the three tasks?

Approved matrix: reuse B0; fit B1 (stronger reg), B2 (α=40), S1 (Signed), E1/E2 (explicit residual); bias grid λ∈{1,5,10} → **E0 λ=5**.

**Spark 4.0.1 ALS-WR (corrected):** In implicit ALS, `numExplicits` counts only **strictly positive** encoded inputs. Negatives raise confidence \(c=1+\alpha|r|\) with preference target \(p=0\) but do **not** increase the WR coefficient. Explicit ALS counts **all** retained observations. Signed encoding is therefore a confidence-weighted penalty on historical negatives relative to Binary—not a −1 regression target—and supports also differ.

| Validation highlight | Result |
|---|---|
| Ranking leader among collaborative models | **S1 ≈ 0.1343** (≈ RP90; CI vs RP90 included 0) |
| Stronger Binary reg (B1) | Modest NDCG/AUC gains vs B0; still below RP90 on NDCG |
| Higher α (B2) | Clear NDCG damage |
| S1 vs B0 | Better NDCG and AUC (AUC 0.763 vs 0.744) |
| Preference AUC leader | **E2 ≈ 0.780** (E0 already ~0.773) |
| Rating RMSE leader | **E2 ≈ 0.897** (E0 ≈ 0.903; GM ≈ 1.105) |
| Explicit ranking | E0/E1/E2 NDCG ≈ 0.039 — far below Popularity |

**Bias vs Popularity:** For fixed user, E0 ranks by \(b_i\) only. Pearson corr(\(b_i\), hist positive count) ≈ 0.44 (Spearman ≈ 0.50)—related but **not equivalent**. High E0 AUC shows global item-quality discrimination without user personalization.

**Residual MF limits (read-only):** mean|latent|/mean|residual| ≈ 0.025; mean|latent|/mean|bias| ≈ 0.005; E1–E2 latent corr ≈ 0.9997. Small rating/AUC gains; no ranking help. Conclusions concern **this two-stage residual MF**, not all explicit MF.

### 4.3 Personalization shrinkage (Validation; final optional extension)

Decomposition of the Signed score:

\[
s_{ui}=x_u^\top y_i=\underbrace{\bar{x}^\top y_i}_{g_i}+\underbrace{(x_u-\bar{x})^\top y_i}_{d_{ui}}
\]

Inference-time shrinkage (no retraining):

\[
s_{ui}(\gamma)=g_i+\gamma\,d_{ui}
=\widetilde{x}_u(\gamma)^\top y_i,\quad
\widetilde{x}_u(\gamma)=(1-\gamma)\bar{x}+\gamma x_u
\]

\(\bar{x}\) = uniform mean over factor-backed Train users **including** exact-zero rows (same convention as the item-mean control). Exact-zero user factors remain present: \(\widetilde{x}_u(\gamma)=(1-\gamma)\bar{x}\).

| γ | NDCG@10 | Pref. AUC | Cov@10 | Overlap vs RP90 |
|---:|---:|---:|---:|---:|
| 0.00 (G000) | 0.1351 | 0.7192 | 0.031 | 0.834 |
| **0.25 (G025)** | **0.1504** | 0.7655 | 0.042 | 0.705 |
| 0.50 | 0.1494 | 0.7717 | 0.113 | 0.450 |
| 0.75 | 0.1448 | 0.7739 | 0.184 | 0.262 |
| 1.00 (S1) | 0.1343 | 0.7632 | 0.216 | 0.161 |

Endpoints reproduced historical metrics **exactly**. Score-component diagnostic: mean\(|d|\)/mean\(|g|\) ≈ **1.45**—γ=0.5 is **not** “half personalized ranking information.”

**Selection:** Among {0.25, 0.50, 0.75}, **γ=0.25** maximized Validation NDCG, beat both endpoints and RP90 in point estimate, met the +3% reference (~+12.2% relative), and had exploratory paired CIs vs RP90/S1/G000 excluding 0. Preference AUC at γ=0.25 was close to S1 with a paired CI **including** zero—evidence of a small point-estimate difference with **uncertain** superiority/inferiority, **not** demonstrated equivalence or “preservation” as a statistical claim.

No further γ search was authorized after this extension.

---

## 5. Frozen final evaluation protocol

### 5.1 Phases and freeze timing (historical execution evidence)

| Phase | UTC | Content |
|---|---|---|
| Declaration | 01:36:53 | Machine-readable rules + SHA frozen |
| A/B train + artifact freeze | 01:38:16 | History-only fitting; factors/bias/x̄ frozen; `ready_for_phase_C=true` |
| C held-out eval | 01:38:35 | Test scoring after freeze |

**Elapsed:** ~19 s from **artifact freeze** (01:38:16) to Test scoring (01:38:35). The declaration→scoring interval is ~102 s (declaration 01:36:53 → scoring 01:38:35). Phase A/B wall ~26.8 s including bias + four ALS exports.

### 5.2 Test access safeguards (what was actually enforced)

Phase-aware read guard in final-evaluation scripts:

- **Phase A/B:** blocked Electronics paths, raw `ml1m_g1/test.parquet`, and final snapshot `evaluation/` (history-only inputs for fitting).
- **Phase C:** Electronics still blocked; Test split and final evaluation artifacts **allowed** for declared held-out scoring.

This is an **audit-hook / parquet-read guard in the orchestration scripts**, not a separate OS sandbox or immutable store. Procedural convention: no parameter changes after freeze. Do not overclaim technical isolation beyond that guard.

### 5.3 Final slate and configurations

| Model | Tasks | Final construction |
|---|---|---|
| Recent Popularity 90d | A, B | Final-history `recent_90d_pos` |
| B0 | A, B | Binary ALS r32 α10 reg0.05 it10 seed42 |
| B1 | A, B | Binary ALS r32 α10 reg0.20 it10 seed42 |
| S1 | A, B | Signed ALS r32 α10 reg0.05 it10 seed42 |
| S1-G000 | A, B | Same S1 factors; γ=0 |
| **S1-G025** | A, B | Same S1 factors; **γ=0.25**; final \(\bar{x}\) |
| Global Mean | C | Mean of 900,222 ratings |
| E0 | A, B, C | User+Item bias λ=**5** (frozen; no grid) |
| E2 | A, B, C | Explicit residual ALS r64 reg0.20 on E0 residuals |

Encodings unchanged. Effective Spark params recorded in manifests (nonnegative=false; 10 user/item blocks; blockSize=4096; coldStartStrategy=nan; etc.).

### 5.4 Final factor support and zero factors

| Model | Users | Items | Exact-zero users / items |
|---|---:|---:|---|
| B0 / B1 | 6,009 | 3,491 | 0 / 0 |
| S1 (+ G000/G025) | 6,013 | 3,644 | **4 / 153** |
| E2 | 6,013 | 3,678 | 0 / 0 |

S1 \(\bar{x}\): n=6013, exact-zero users included=4, \(\|\bar{x}\|\approx0.924\). Residuals: n=900,222, finite.

### 5.5 Horizons

- **Primary:** full remaining Test.
- **Secondary:** `[2000-12-30, 2001-01-27)` exclusive (28 days)—same factors/biases/popularity/masks; targets reconstructed only.

Nested, not independent replications. Full Test remains primary regardless of which horizon looks stronger.

---

## 6. Final populations

| Quantity | Validation (ref) | Full Test | Matched 28d |
|---|---:|---:|---:|
| Rule B users | 509 | **1,158** | **504** |
| Rule B targets | 13,792 | **52,182** | **9,879** |
| Targets/user median | — | 23 | 6 |
| Rule A users | 509 (= Rule B on Dev) | 1,160 | 504 |
| Cold users | — | 27 | 21 |
| Warm pairs | 25,718 | 96,290 | 18,122 |
| Pref. eligible / B0-common | 312 / 291 | 934 / **852** | 311 / **302** |

Common-scoreable cohorts were **reconstructed per horizon** with the Development structural rule (eligible pos+neg; retain users fully scoreable by final B0)—not the Development user list.

---

## 7. Cross-task results

### 7.1 Full Test (primary) — Rule B / common AUC / warm RMSE

| Model | NDCG@10 | P@10 | R@10 | Cov@10 | Pref. AUC | RMSE | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| RP90 | 0.2118 | 0.1966 | 0.0589 | 0.035 | 0.6901 | — | — |
| B0 | 0.2051 | 0.1885 | 0.0660 | 0.266 | 0.7035 | — | — |
| B1 | 0.2110 | 0.1943 | 0.0689 | 0.278 | 0.7117 | — | — |
| S1 | 0.2205 | 0.2013 | 0.0712 | 0.256 | 0.7263 | — | — |
| S1-G000 | 0.2129 | 0.1963 | 0.0587 | 0.036 | 0.6974 | — | — |
| **S1-G025** | **0.2379** | **0.2162** | 0.0694 | 0.054 | 0.7329 | — | — |
| E0 | 0.0692 | 0.0782 | 0.0203 | 0.015 | 0.7729 | 0.9193 | 0.7191 |
| E2 | 0.0668 | 0.0747 | 0.0195 | 0.018 | **0.7775** | **0.9156** | **0.7159** |
| GlobalMean | — | — | — | — | — | 1.0890 | 0.9021 |

Additional G025 ranking: NDCG@5=0.2520, NDCG@20=0.2275; P@5=0.2389; R@20=0.1172.

![NDCG horizons](../../experiments/movielens/movielens_final_evaluation/plots/fig1_ndcg_horizons.png)

### 7.2 Matched 28-day Test (secondary)

| Model | NDCG@10 | P@10 | R@10 | Cov@10 | Pref. AUC | RMSE | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| RP90 | 0.1102 | 0.0917 | 0.0589 | 0.033 | 0.7023 | — | — |
| B0 | 0.1020 | 0.0851 | 0.0640 | 0.229 | 0.7389 | — | — |
| B1 | 0.1067 | 0.0895 | 0.0698 | 0.231 | 0.7392 | — | — |
| S1 | 0.1132 | 0.0929 | 0.0722 | 0.217 | 0.7489 | — | — |
| S1-G000 | 0.1092 | 0.0905 | 0.0586 | 0.034 | 0.7085 | — | — |
| **S1-G025** | **0.1212** | **0.0988** | 0.0680 | 0.049 | 0.7505 | — | — |
| E0 | 0.0271 | 0.0282 | 0.0150 | 0.014 | 0.7833 | 0.8980 | 0.7071 |
| E2 | 0.0257 | 0.0264 | 0.0144 | 0.017 | **0.7924** | **0.8934** | **0.7034** |
| GlobalMean | — | — | — | — | — | 1.0720 | 0.8913 |

### 7.3 Rule A and cold users

On **Development**, Rule A ≡ Rule B (no zero-hist-pos warm users with targets). On **full Test**, Rule A has 1,160 users vs 1,158 Rule B; Rule A NDCG tracks Rule B closely (G025 Rule A NDCG@10 ≈ 0.2379).

**Cold users (full Test, n=27):** RP90 cold NDCG@10 ≈ 0.447; B0/B1/S1/G000/G025 cold NDCG@10 ≈ **0.454** (shared Historical Popularity path for factorless cold users among implicit ALS). E0 and E2 cold NDCG@10 are identical at ≈ **0.126**. Cold metrics are secondary; small support. Matched 28d: 21 cold users (Rule A ≡ Rule B on that window, n=504).

### 7.4 Coverage and fallback (full Test Rule B, K=10)

- Implicit G025/S1/B0/B1: **1,158/1,158** users factor-backed; **0** user- or item-fallback slots of 11,580.
- S1 item factor coverage ≈ 99.1% of catalog; relevant-target factor coverage ≈ 99.99%.
- Binary item coverage ≈ 94.9% of catalog.
- Exact-zero S1 factors scored as present (not missing).

---

## 8. Predeclared held-out contrasts

Uncertainty: paired user bootstrap, 2,000 reps, seed 42, 95% percentile CIs—**unadjusted**, exploratory multiplicity not corrected. Nested horizons are dependent. Intervals containing zero do **not** establish equivalence.

### Contrast 1 — G025 vs Recent Popularity (main ranking hypothesis)

| Horizon | Δ NDCG@10 | 95% CI | Rel. lift | Meets +3% vs *this* RP90 |
|---|---:|---|---:|---|
| **Full Test** | **+0.0261** | **[+0.0204, +0.0320]** | **+12.3%** | **Yes** (thresh ≈ 0.2181) |
| 28d | +0.0110 | [+0.0042, +0.0181] | +9.9% | Yes (thresh ≈ 0.1135) |

**Interpretation (primary):** Favorable held-out evidence—positive point estimate, CI excludes zero, practical reference met. This is **not** a claim of commercial utility.

Preference AUC G025−RP90 (full): +0.0429 CI [+0.0360, +0.0498].

![G025 paired](../../experiments/movielens/movielens_final_evaluation/plots/fig2_g025_paired.png)

### Contrast 2 — Personalization intensity (G025 vs S1 and G000)

| Horizon | G025−S1 NDCG | CI | G025−G000 NDCG | CI |
|---|---:|---|---:|---|
| Full | +0.0174 | [+0.0060, +0.0285] | +0.0250 | [+0.0199, +0.0301] |
| 28d | +0.0079 | [−0.0064, +0.0221] | +0.0119 | [+0.0056, +0.0186] |

| Horizon | G025−S1 AUC | CI | G025−G000 AUC | CI |
|---|---:|---|---:|---|
| Full | +0.0066 | [−0.0034, +0.0166] | +0.0355 | [+0.0294, +0.0417] |
| 28d | +0.0015 | [−0.0189, +0.0228] | +0.0420 | [+0.0234, +0.0612] |

On **full Test**, partial personalization beats **both** ranking endpoints with CIs excluding zero. On 28d, vs S1 NDCG is **uncertain**. AUC vs S1: small positive point estimates with CIs including zero—**do not** describe this as “AUC preserved” in a statistical sense; say the data do not establish a clear AUC loss or gain vs full personalization.

### Contrast 3 — Signed vs Binary (S1 vs B0)

| Horizon | Δ NDCG | CI | Δ AUC | CI |
|---|---:|---|---:|---|
| Full | +0.0154 | [+0.0093, +0.0217] | +0.0228 | [+0.0159, +0.0296] |
| 28d | +0.0113 | [+0.0032, +0.0200] | +0.0101 | [−0.0080, +0.0269] |

Signed feedback improves full-catalog ranking on both horizons. Preference AUC improvement is clear on full Test; uncertain on 28d. Factor supports differ (Signed broader)—not a pure “same support, one term” comparison.

![Binary vs Signed](../../experiments/movielens/movielens_final_evaluation/plots/fig3_binary_vs_signed.png)

### Contrast 4 — Explicit residual vs bias (E2 vs E0)

| Horizon | Δ NDCG | CI | Δ AUC | CI | Δ RMSE | CI |
|---|---:|---|---:|---|---:|---|
| Full | −0.0024 | [−0.0039, −0.0010] | +0.0046 | [+0.0024, +0.0070] | −0.0037 | [−0.0043, −0.0031] |
| 28d | −0.0014 | [−0.0028, −0.000021] | +0.0091 | [+0.0032, +0.0178] | −0.0046 | [−0.0061, −0.0033] |

Latent residuals help **rating error** and **conditional AUC**; they **hurt** full-catalog NDCG slightly. Aligns with Development. Not a verdict on all explicit MF. On the matched 28-day horizon, the E2−E0 NDCG@10 paired 95% CI upper bound is slightly negative before rounding (unrounded ≈ −2.1×10⁻⁵ in `secondary_matched_28d.json`); it is not zero. A CI that excludes zero is not evidence of practical equivalence.

![Preference AUC](../../experiments/movielens/movielens_final_evaluation/plots/fig4_preference_auc.png)
![RMSE](../../experiments/movielens/movielens_final_evaluation/plots/fig5_rating_rmse.png)

### Secondary contrasts (compact)

- **B1 vs B0 NDCG (full):** +0.0059-scale gains also appear on 28d (+0.0047 CI excludes 0); AUC B1−B0 full +0.0082 CI excludes 0; 28d AUC CI includes 0.
- **E0/E2 vs RP90 ranking:** large negative NDCG differences (e.g. E2−RP90 28d ≈ −0.085).
- **E0/E2 vs Global Mean RMSE:** large improvements (full E0−GM ≈ −0.170; E2−GM ≈ −0.173).

---

## 9. What generalizes

| Finding | Validation | Full Test | 28d |
|---|---|---|---|
| G025 > RP90 on NDCG; +3% ref met | Yes | **Yes** | Yes |
| G025 > S1 and G000 on NDCG | Yes | **Yes** | Partial (vs S1 uncertain) |
| S1 > B0 on NDCG | Yes | **Yes** | Yes |
| S1 > B0 on AUC | Yes | **Yes** | Uncertain |
| E2 best among rating/AUC explicit slate | Yes | **Yes** | Yes |
| E* ≪ Popularity on ranking | Yes | **Yes** | Yes |
| Personalized ALS higher Coverage than Pop | Yes | **Yes** | Yes |
| G025 AUC clearly better than S1 | No (CI∋0) | No (CI∋0) | No (CI∋0) |

![NDCG vs AUC](../../experiments/movielens/movielens_final_evaluation/plots/fig6_ndcg_vs_auc.png)

**Cross-task pattern:** Best observed-preference / rating models (E0/E2) are weak catalog recommenders. Mild attenuation of individual ALS deviations (G025) improves retrieval while retaining much of Signed ALS’s preference signal in point estimates—without implying statistical equivalence to γ=1.

---

## 10. Error analysis and horizon differences

**Final-evaluation target-count / activity-tier bootstrap tables were not persisted** as dedicated subgroup objects in `final_eval_summary.json`. Development shrinkage/feedback reports retain Validation target-count bins (e.g. S1 NDCG rising from ~0.06 at 1 target to ~0.35 at 50+) and head/mid/tail summaries. Those Validation subgroup analyses were **not** re-aggregated from Test Top-20 files in this documentation pass (would be simple aggregation of frozen predictions, but was not required to recover primary contrasts). Limitation noted.

**Descriptive horizon differences:** Full Test has more Rule B users, higher median targets/user, and higher absolute NDCG than the 28d window (and than Validation). G025’s lift vs RP90 is larger and more precise on the primary horizon. Plausible contributors include evaluation duration and target intensity; **no causal attribution** is claimed. Full Test remains the primary holdout by declaration.

---

## 11. Reproducibility, software, and tests

### 11.1 Environment (from final S1 train manifest)

| Component | Version |
|---|---|
| Python | 3.11.14 |
| PySpark / Spark | 4.0.1 |
| Java | 21.0.13.1 |
| NumPy | 2.2.6 |
| pandas | 2.3.3 |
| PyArrow | 21.0.0 |
| Platform | Darwin arm64 |

### 11.2 Runtime boundaries

- Per-fit `seconds` / manifest `fit` times measure ALS export inside an **already running** Spark session (e.g. S1 fit ≈ 2.0 s; B0 wall 7.4 s including first-session costs).
- Sum of four new-fit walls ≈ 17.7 s; train script `total_elapsed_sec` ≈ 26.8 s includes bias, residuals, verification, serialization.
- **Cold Spark JVM startup was not separately timed** (same limitation as the feedback benchmark timing note).
- Phase C evaluation wall ≈ few seconds of NumPy scoring after models were loaded (not a separate timed pipeline artifact).

### 11.3 Tests (documentation-task verification)

Commands run while completing this closure documentation (not a re-run of the original evaluation night’s suite unless identical):

```text
uv run pytest tests/test_final_evaluation_guards.py tests/test_shrinkage.py \
  tests/test_feedback_als_semantics.py tests/test_scoring.py \
  tests/test_metrics.py tests/test_baselines.py -q
```

**Result:** 89 passed (3 Accelerate matmul RuntimeWarnings in an existing bias unit test). Shrinkage endpoint tests and final `allow_final` guards included.

### 11.4 Training completion

Exactly **four** authorized MovieLens ALS fits; Global Mean + E0 λ=5 (converged, 180 iterations, tol 1e-6); E2 on 900,222 residuals; final \(\bar{x}\) saved. No Test-driven selection; roles unchanged post hoc.

---

## 12. Engineering handoff (research → later serving)

Machine-readable:  
`artifacts/movielens_1m/final_evaluation/manifests/ML1M_FE_20261205T013653Z_df498848/model_selection_handoff.json`

**S1-G025 scoring:**

\[
\widetilde{x}_u=0.75\,\bar{x}+0.25\,x_u,\qquad s_{ui}=\widetilde{x}_u^\top y_i
\]

Precompute \(\widetilde{x}_u\) or apply at inference—equivalent under declared numerics/ties. Preserve all-rating seen masking; missing-user → Historical Popularity; exact-zero ≠ missing; E2 unclipped for ranking/AUC, clipped for RMSE/MAE.

**Serving is not implemented.** Experimental Validation-selected ranking model = G025. **Engineering default remains an owner decision** (ops complexity, coverage, cold-start behavior).

---

## 13. Overall scientific synthesis

1. **Explicit negative feedback (Signed ALS)** improves full-catalog ranking vs Binary on held-out Test; preference gains are clear on the primary horizon.
2. **Observed preference discrimination does not automatically yield catalog recommendation**—E0/E2 dominate AUC/RMSE but fail NDCG.
3. **Global item quality (\(b_i\))** differs from positive-frequency Popularity; both are global orders.
4. **Individual latent factors** matter (permutation; G025 vs G000) but full personalization is not NDCG-optimal on these data.
5. **Mild shrinkage (γ=0.25)** improves ranking on the primary Test horizon, including vs both S1 endpoints; secondary horizon supports vs RP90/G000 with uncertain vs S1.
6. Conclusions are **task-specific** and **dataset-bound**. No causal Electronics comparison.

**Empirical findings / plausible interpretations / unresolved questions remain separate.** No further MovieLens exploratory grids.

---


## Appendix A — Artifact index

| Item | Path |
|---|---|
| This closure | `docs/research/movielens_final_closure.md` |
| Final declaration | `experiments/movielens/movielens_final_evaluation/declarations/final_evaluation_declaration.json` |
| Train / freeze / eval | `experiments/movielens/movielens_final_evaluation/results/{final_train_summary,artifact_freeze,final_eval_summary}.json` |
| Preservation | `experiments/movielens/movielens_final_evaluation/results/preservation_{before,after}.json` |
| Handoff | `artifacts/movielens_1m/final_evaluation/manifests/.../model_selection_handoff.json` |
| Factors / bias / residuals / runs | `artifacts/movielens_1m/final_evaluation/` (retained private generated artifacts; not in the public tree) |
| Prior reports | `docs/research/movielens/m5_1_movielens_pilot_report.md`, feedback/shrinkage design & benchmark reports |

## Appendix B — Interpretation glossary used in this closure

| Phrase | Meaning |
|---|---|
| Point-estimate difference | Observed Δ only |
| CI excludes 0 | Paired bootstrap evidence against zero difference (unadjusted) |
| CI includes 0 | Difference not established; **not** equivalence |
| +3% practical reference | Project effect-size yardstick vs RP90; not commercial utility |
| Nested horizons | Shared history/models; dependent evaluation windows |
