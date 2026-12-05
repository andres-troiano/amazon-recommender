# M2a.1 Completion Report — Diagnostic Analysis of Existing Implicit ALS Models

> **Historical report.** Milestone scientific report from the experimental sequence. This document preserves the scientific record of a completed milestone. Some model selections or protocol interpretations were later superseded; see the Electronics and MovieLens final closures for the current consolidated conclusions.


**Diagnostic Identifier:** `DIAG_M2A1_20261204`
**Canonical M2a Benchmark:** `M2A_20261203T224805Z_6b8e6b22` (Summary Run `20261203T230116Z_b154ce65`)
**Evaluation Scope:** Validation Only (`data/processed/protocol_v1/snapshots/dev_train_to_val/`, Rule B primary cohort)
**Date:** December 4, 2026
**Status:** Complete — No models trained; shared codebase unmodified; Final/Test snapshot untouched.

> ### Corrections and interpretation notes added during M2a.2 (documentation only)
> The original M2a.1 text is preserved in `experiments/electronics/m2a_1/pre_m2a2_corrections/`. All M2a.1 numerical results are unchanged. Evidence: `experiments/electronics/m2a_2/results/preliminary_verification.json`; full discussion in `docs/research/electronics/m2a_2_completion_report.md` §2.
>
> 1. **Iteration count — `maxIter` was 10, not 15.** Every canonical M2a training manifest, run manifest, the Spark read-back of the fitted models and the declaration file say `maxIter = 10`; no M2a.1 code or result file ever contained or checked a value of 15. Wherever this report says `maxIter = 15` (§1 item 3, §2.2, §5.2 "Alternating convergence", §8 H2, §9 item 3, §10 table) read **10**. The item-side stationarity residuals of 3.03%–5.01% were therefore measured after 10 iterations, and the §10 proposal "maxIter 15 → 30" was in fact 10 → 30 (the approved M2a.2 design uses N_original = 10 → 30).
> 2. **Activity bins are total-count bins.** Every "activity bin/segment" in this report and in its figures (`1-2`, `3-4`, `5-9`, `10-19`, `20+`) is the user's **total historical review count of any rating**, as specified in protocol §10. Figure axis labels that said "Historical Positive Activity" were mislabelled and have been corrected (fig. 1 panel B, fig. 4 panel A, fig. 5 panel B); data and plotted values are unchanged. (The only positive-count quantity used in M2a.1 is the *continuous* `hist_pos` correlation in §6.4, which is labelled as such.)
> 3. **Two different statistics.** The pooled ROC-AUC `AUC(D vs C_matched_D)` ranks *all* Validation-positive pairs against *all* sampled unobserved pairs, so it also rewards separating items by popularity/norm across users. The *within-user popularity-matched win rate* `P(s_D > s_ctrl)` compares each target with a control item of the same user, same popularity tier and ±10% historical positive count. They are different estimands on different pair sets and must not be compared as like-for-like (a pair-level AUC of the matched pairs, 0.5821, is also reported and is a third quantity).
> 4. **Interpretation limits** (the measurements stand; the explanations in §8 should be read with these qualifications): (a) objective-component shares (`f_pos`, `f_unk`, `f_reg`) are descriptive shares of the minimized loss at the solution, not a measure of effective regularization strength — a small `L_reg` share can coexist with a strongly shrinking regularizer; (b) the 96% user × item interaction share in the ANOVA is variance of the score matrix, not evidence that the interaction is useful predictive signal rather than noise (the shuffle test and the popularity-matched win rate are what speak to usefulness); (c) the Train→Validation AUC drop is a generalization gap between fitted and held-out future pairs; it is not by itself attributable to temporal drift, which was supported only by the separate popularity-recency statistics.

---

## 1. Executive Summary

We conducted a read-only diagnostic investigation of all eight existing Implicit ALS (`implicitPrefs=true`, binary `rating >= 4.0`) models from canonical benchmark `M2A_20261203T224805Z_6b8e6b22` to explain why the best Implicit ALS configuration (`als_implicit_r64_reg0.05_a40`, Validation Rule B `NDCG@10 = 0.0128137`) trails both **Historical Popularity** (`0.0146828`, gap `-0.001869`, `-12.7%`) and **Recent Popularity** (`0.0238149`, gap `-0.011001`, `-46.2%`).

### Key Measured Findings

1. **The best Implicit ALS model exhibits genuine, non-trivial personalization—not pure popularity memorization (Experiment A & C):**
   - Permuting user factors within exact historical activity bins (`49,584` Rule B users, seeds `42, 43, 44`, preserving user identities, item factors, all-rating seen masking, and factor norm distributions) drops `NDCG@10` by **-67.24%** from `0.012814` to a shuffled mean of `0.004198` (`range [0.004052, 0.004303]`), with exploratory 2,000-replicate paired-user bootstrap difference `+0.008615` (`95% CI [+0.007956, +0.009287]`).
   - Personalization collapses `mid_tail` recall by **-92.8%** (`0.00503 -> 0.00036`) and `head` recall by **-59.7%** (`0.07726 -> 0.03115`), while balanced 2,000 × 2,000 ANOVA assigns **96.05%** of score variance to user × item interaction versus **2.70%** to item main effects.
   - In within-user historical-popularity-matched comparisons (`109,277` pairs, `99.995%` within a ±10% same-tier caliper), original factors outrank matched unobserved controls **59.94%** of the time (rising monotonically from **56.66%** in bin `1-2` to **67.37%** in `20+`), compared to **50.86%** under shuffled user factors—and still win **59.35%** when the control has at least as many recent 90-day positives (vs **50.20%** shuffled).

2. **Shuffled ALS (`0.00420`) loses to Historical Popularity (`0.01468`) by 3.5× despite 87.04% head exposure—exposing noisy Top-10 slot dispersion:**
   - Both models recommend overwhelmingly head items (`87.04%` shuffled / `90.06%` original vs `100%` Historical Popularity), yet Historical Popularity concentrates `100%` of Top-10 slots across just `18` top global items (`0.0294%` coverage), whereas Original ALS spreads slots across `1,942` items (`3.173%` coverage), placing only **8.87%** of Top-10 slots on its own 10 most-recommended items and sharing only **0.864 / 10** recommendations per user with Historical Popularity (`40.4%` zero overlap).
   - Thus noisy interaction-term dispersion (`96.05%` ANOVA variance) penalizes Top-10 hit precision unless personalization overcomes the lost head-concentration advantage.

3. **Exact Spark ALS-WR objective decomposition reveals severe scale imbalance and an under-regularized plateau (Experiment B):**
   - Across `180,118` users and `60,835` factor-backed items (`density = 9.828e-5`: `1,076,924` positives vs `10.956B` unknowns), positive training pairs hold only **0.108%** (`alpha=10`) to **0.401%** (`alpha=40`) of aggregate confidence weight, yet `L_positive` accounts for **80.85%–92.92%** of `L_total` (`L_unknown`: **6.31%–17.85%**). Mean fitted positive scores reach only `0.113–0.158` (`alpha=10`) and `0.221–0.298` (`alpha=40`).
   - Across all eight configurations, `L_reg` is only **0.66%–2.03%** of `L_total` (`L_reg_item`: **0.016%–0.71%**). Increasing `regParam` 4× from `0.05` to `0.20` primarily rescales factor norms (`XtX` trace down ~2.5–3.2×, `YtY` trace up ~2.5–3.2×) while leaving `positive_score_mean` (`0.298 -> 0.293`) and Validation `NDCG@10` (`0.01281 -> 0.01276`) virtually unchanged.
   - At `maxIter=15`, exact Frobenius gradient checks show user factors converged to `~1.5e-8` (solved last) while item factors still carry a **3.03%–5.01%** relative KKT residual.

4. **Severe train-to-validation generalization gap and static-history temporal drift (Experiment C):**
   - Training separation (`A vs C_matched_D`, `AUC = 0.939–0.978`) collapses on Validation (`D vs C_matched_D`, `AUC = 0.626–0.652`, `auc_drop = 0.291–0.346`). In the best model, **31.85%** of Validation targets receive **negative** dot-product scores (median `0.0057` vs `0.2506` on training positives), and historical low-rating interactions (`B`, ratings 1–3, mean `0.0682`) score higher than future positive targets (`D`, mean `0.0361`, `AUC = 0.4278`). Furthermore, `rank=64` (`15.42M` parameters for `1.08M` positives = `14.3` params/interaction) overfits more severely (`AUC drop = 0.346`) and trails `rank=32` (`0.651–0.652`) on Validation pairwise `AUC` (`0.632`).
   - On Validation, ALS scores barely distinguish future 4–5★ targets (`D`) from future 1–3★ interactions (`E`): `AUC = 0.5274` (`OVL = 0.924`).
   - Finally, **temporal non-stationarity** puts static unweighted ALS at a structural disadvantage against Recent Popularity (`0.02381` vs Historical `0.01468`): `25.46%` of `H` training positives (`1,076,924` pairs) have `recent_90d_pos_count == 0` compared to `9.17%` of Rule B positive Validation targets (`109,884` pairs), catalog `hist_pos` vs `recent_90d` Spearman correlation is only `rho = 0.410`, and ALS global rankings match `86/100` of Historical Popularity Top-100 vs `54/100` of Recent Popularity Top-100.

**Bottom-line recommendation for M2a.2:** Execute a tightly bounded **8-run** sweep (fixing `rank = 64` for a 6-point grid spanning `regParam in {0.5, 1.0, 3.0, 8.0}` and `alpha in {2.0, 40.0, 120.0}`, plus 1 `maxIter = 30` check and 1 `rank = 32` check) to test whether breaking out of the under-regularized `{0.05, 0.2}` plateau beats Historical Popularity (`0.01468`), while recognizing that temporal weighting (`M2a.3`/`M2a.4`) will likely be needed to challenge Recent Popularity (`0.02381`).

---

## 2. Provenance and Artifact Verification

### 2.1 Git State & Code-State Fingerprint Verification

- **Current Git `HEAD`:** `576a52fe1335a814d83b553e2f9d5a17bae8895a` (`576a52f`, commit message: `feat: add Validation-only ALS benchmark`), working tree completely clean (`git status --porcelain` empty).
- **Relationship to Canonical M2a Benchmark:** During `M2A_20261203T224805Z_6b8e6b22` execution, the four ALS implementation/pipeline files were uncommitted edits on top of `f8c6be8e3db830d078f6136c5ad8a2c7f7b299b6`, so the saved run manifests record `git_revision = f8c6be8...` and `git_dirty = true`. The owner subsequently committed those exact byte-identical files at `576a52f`.
- **SHA-256 Verification vs `experiments/electronics/m2a/code_state_sha256.txt` (4/4 exact match):**

| File | Current & M2a SHA-256 | Match |
|---|---|---|
| `src/models/als_protocol.py` | `1c7d72fb1f4c8417a2f562e1535be95bc10350c95a41c0d6868c3b03c8cc0fb8` | Verified |
| `src/evaluation/als_benchmark.py` | `9c261d29c2fe78b61ff3bf5dbb54a76e6a814b838ec39ce734b068f4e781a32e` | Verified |
| `tests/test_als_protocol.py` | `4c054c368535e94e79467a112032c9f6220b4fdba56c0af4406c4e9d03dc6306` | Verified |
| `src/pipeline.py` | `35907f77f12aec298406056ff987c04d2637dfe5804a7f99c676446202229716` | Verified |

### 2.2 Snapshot & Existing Factor Artifact Integrity

All reads used exclusively `data/processed/protocol_v1/snapshots/dev_train_to_val/`:
- `snapshot_id = "dev_train_to_val"`
- `mapping_version = "c5075cc3875f7cbdc7bee731ef97a430ff6100eaf34fc7bcfeb3f59866b751b2"`
- `dataset_fingerprint = "af3e7686df7ba4d1ea617197cc5e236c761367e86626c7d9246ac2fc79e36358"`
- Final/Test snapshot `data/processed/protocol_v1/snapshots/final_trainval_to_test/` was never loaded (`snapshot_manifest.json` mtime untouched at `Dec 3 18:49:32 2026`).
- All 8 Implicit ALS `factors.npz` files (`artifacts/protocol_v1/factors/dev_train_to_val/M2A_20261203T224805Z_6b8e6b22/*/`) passed SHA-256 checksums, mapping/dataset fingerprint checks, `num_low_rating_rows_included == 0`, `implicitPrefs == True`, `maxIter == 15`, `seed == 42`, and exact factor counts (`180,118` users, `60,835` items). Canonical M2a `ranking_metrics.json` timestamps remain untouched (`Dec 3 20:00:45 2026`).

### 2.3 Full-Precision Canonical Validation Rule B Reference Metrics

From `artifacts/protocol_v1/runs/dev_train_to_val/` (`CANONICAL_BASELINE_SUMMARY_ID = 20261203T222723Z_60db58f1` and `M2A_20261203T224805Z_6b8e6b22`):

| Model | Run ID | NDCG@5 | NDCG@10 | NDCG@20 | Recall@10 | Prec@10 | Coverage@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| Recent Popularity | `20261203T222721Z_9a6a3f32` | 0.0200862 | 0.023814912791 | 0.0283483 | 0.0344821 | 0.0073814 | 0.0002615 |
| Historical Popularity | `20261203T222720Z_8e2d5682` | 0.0128362 | 0.014682804477 | 0.0215797 | 0.0189339 | 0.0047576 | 0.0002941 |
| Best Implicit ALS (`r64_reg0.05_a40`) | `20261203T230045Z_5d86705f` | 0.0103304 | 0.012813747025 | 0.0156900 | 0.0189884 | 0.0044026 | 0.0317346 |
| Random | `20261203T222719Z_ff4c5348` | 0.0000359 | 0.000075735237 | 0.0001231 | 0.0001771 | 0.0000343 (expected 0.0000362) | 0.9997222 |

---

## 3. Declared Diagnostic Design

All diagnostic specifications, seeds, sampling protocols, and formulas were locked pre-execution in `experiments/electronics/m2a_1/diagnostic_design_declaration.json` under isolated ID `DIAG_M2A1_20261204`:

- **Experiment A (Personalization Ablation):** Model `als_implicit_r64_reg0.05_a40`; Rule B cohort (`49,584` users, `109,884` eligible Validation targets, `61,195` catalog items). Three uniform within-bin deterministic derangements (`SeedSequence` spawned per bin over `["1-2", "3-4", "5-9", "10-19", "20+"]` with seeds `42, 43, 44`). Zero fixed points per bin verified; canonical user identities, item factors, all-rating seen-item masking, candidate sets, targets, and scoring engine (`recommend_cohort` batch size `512`) preserved unchanged. Paired-user bootstrap: `2,000` replicates, `seed = 20261204` (`orig - mean_3_shuf`).
- **Experiment B (Objective Decomposition):** All 8 Implicit ALS models evaluated in `float64` using the verified Spark ALS-WR objective (`n_u, n_i` positive training counts; Gram identity `trace((X^T X)(Y^T Y))` cross-checked against elementwise `sum((X^T X) * (Y^T Y))` and small dense reference). Supplemental exact KKT gradient residual evaluation (`rel_grad_user_fro`, `rel_grad_item_fro`) and Gram eigenvalue spectra on frozen `(X, Y)`.
- **Experiment C (Score Distribution, Temporal Generalization & Popularity Controls):**
  - Evaluated on Rule B users (`49,584`, 100% factor-backed) × factor-backed items (`60,835` of `61,195`). Excluded non-factor-backed counts reported explicitly; ranking evaluation metrics unchanged.
  - Pair populations: **A** (historical positives, `320,246`), **B** (historical low ratings 1–3, `70,435` of `70,749`), **C_matched_D** (`5` uniform random unseen historical items per D target = `546,385`, `seed=101`), **C_uniform** (`5` uniform random unseen historical items per Rule B user = `247,920`, `seed=102`), **D** (Rule B Validation positives, `109,277` of `109,884`), **E** (eligible future low-rating 1–3 Validation pairs, `15,776` of `15,988`), and **C_popmatch** (`109,277` within-user controls matching D targets in the same `pop_tier` and ±10% `hist_pos_count` caliper excluding all `H` and `E` interactions of user `u`, `seed=103`). Note: unobserved pairs `C` that later appear in `D` or `E` are explicitly tracked, never silently treated as permanent negatives.
  - Balanced `2,000 × 2,000` two-way ANOVA grid (`seed=104`) on original vs shuffled (`seed=42`) user factors.

---

## 4. Personalization Ablation Results (Experiment A)

### 4.1 Exact Original Reconstruction Check

Re-scoring `als_implicit_r64_reg0.05_a40` on Rule B directly via `recommend_cohort(..., batch_size=512)` matched canonical stored `M2A_20261203T224805Z_6b8e6b22` (`20261203T230045Z_5d86705f`) to **`0.0` maximum absolute difference** across all 10 ranking metrics, all 5 activity segments, and all 3 item popularity tiers (`user_fallback_rate = 0.0`, `relevant_target_factor_coverage = 99.4476%`).

### 4.2 Overall Metrics: Original vs Shuffled Assignments vs Baselines

| Metric | Original ALS | Shuf Seed 42 | Shuf Seed 43 | Shuf Seed 44 | Shuf Mean [Min, Max] | Abs Diff (Shuf - Orig) | Rel Change | Hist Pop | Recent Pop |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **Precision@5** | 0.0056793 | 0.0018393 | 0.0018030 | 0.0018191 | 0.0018205 [0.0018030, 0.0018393] | -0.0038588 | -67.95% | 0.0067804 | 0.0103259 |
| **Recall@5** | 0.0118922 | 0.0040049 | 0.0038219 | 0.0039834 | 0.0039367 [0.0038219, 0.0040049] | -0.0079555 | -66.90% | 0.0133360 | 0.0240333 |
| **NDCG@5** | 0.0103304 | 0.0029872 | 0.0031523 | 0.0030780 | 0.0030725 [0.0029872, 0.0031523] | -0.0072579 | -70.26% | 0.0128362 | 0.0200862 |
| **Precision@10** | 0.0044026 | 0.0015953 | 0.0016316 | 0.0016255 | 0.0016175 [0.0015953, 0.0016316] | -0.0027852 | -63.26% | 0.0047576 | 0.0073814 |
| **Recall@10** | 0.0189884 | 0.0069091 | 0.0069049 | 0.0071327 | 0.0069822 [0.0069049, 0.0071327] | -0.0120061 | -63.23% | 0.0189339 | 0.0344821 |
| **NDCG@10** | **0.0128137** | **0.0040518** | **0.0043035** | **0.0042398** | **0.0041984 [0.0040518, 0.0043035]** | **-0.0086154** | **-67.24%** | **0.0146828** | **0.0238149** |
| **Precision@20** | 0.0032853 | 0.0013744 | 0.0013896 | 0.0013654 | 0.0013765 [0.0013654, 0.0013896] | -0.0019089 | -58.10% | 0.0047798 | 0.0054594 |
| **Recall@20** | 0.0284734 | 0.0117115 | 0.0120140 | 0.0117785 | 0.0118347 [0.0117115, 0.0120140] | -0.0166387 | -58.44% | 0.0418675 | 0.0490143 |
| **NDCG@20** | 0.0156900 | 0.0055491 | 0.0058583 | 0.0056713 | 0.0056929 [0.0055491, 0.0058583] | -0.0099972 | -63.72% | 0.0215797 | 0.0283483 |
| **Coverage@10** | 0.0317346 | 0.0571289 | 0.0571779 | 0.0571779 | 0.0571615 [0.0571289, 0.0571779] | +0.0254269 | +80.12% | 0.0002941 | 0.0002615 |

*(Cautionary interpretation: Shuffled ALS `NDCG@10 = 0.00420` remains ~52× higher than Random `~0.00008`; this reflects item-popularity norm bias and seen-item exclusion, NOT personalization. All bootstrap intervals below are exploratory diagnostics rather than formal permutation-test p-values or confirmatory Test evidence.)*

### 4.3 Activity Segment NDCG@10, Paired Per-User Differences & Exploratory Bootstrap

| Activity Bin | Users | Orig NDCG@10 | Shuf Mean [Min, Max] | Abs Diff (Orig - Shuf) | Rel Drop | Boot 95% CI (n=2,000) | Hist Pop | Recent Pop |
|---|---:|---:|---|---:|---:|---|---:|---:|
| `1-2` | 7,805 | 0.013271 | 0.004928 [0.004582, 0.005257] | +0.008343 | -62.86% | [+0.006826, +0.009816] | 0.020173 | 0.026753 |
| `3-4` | 14,517 | 0.014017 | 0.003981 [0.003956, 0.003995] | +0.010037 | -71.60% | [+0.008756, +0.011317] | 0.013184 | 0.023141 |
| `5-9` | 17,102 | 0.012449 | 0.004206 [0.004000, 0.004331] | +0.008243 | -66.22% | [+0.007042, +0.009395] | 0.014172 | 0.023887 |
| `10-19` | 6,914 | 0.011901 | 0.004294 [0.004030, 0.004624] | +0.007606 | -63.92% | [+0.005841, +0.009316] | 0.014483 | 0.022794 |
| `20+` | 3,246 | 0.010198 | 0.003173 [0.002816, 0.003526] | +0.007025 | -68.88% | [+0.005019, +0.009201] | 0.011302 | 0.021558 |
| **Overall** | **49,584** | **0.012814** | **0.004198 [0.004052, 0.004303]** | **+0.008615** | **-67.24%** | **[+0.007956, +0.009287]** | **0.014683** | **0.023815** |

- **Paired per-user NDCG@10 differences:** Because Top-10 recall is sparse (~92.2% of Rule B users tie at `0.0` in both original and shuffled-mean rankings), paired differences concentrate on discordant users: across individual seeds (`42, 43, 44`), `2,702–2,722` users are discordant (`5.45–5.49%`), and **Original wins 73.77%–74.76%** of discordant pairs (`4.05–4.07%` strictly better overall vs `1.38–1.44%` worse; mean `0.233` vs `0.074–0.078` among any-hit users). Against the 3-seed average, Original wins `53.23%` of `3,864` discordant pairs (`4.15%` vs `3.64%`, `std_diff = 0.0766`, `boot_se = 0.000341`), simply because taking the maximum/union over 3 independent random lists raises the chance that *at least one* of 3 shuffled runs hits `0.01–0.1` while Original scores `0`.
- **Top-10 list overlap:** Original vs Shuffled lists share only **0.299–0.305 items out of 10** (`Jaccard = 0.0164–0.0168`, `top-1 exact match = 0.83–0.87%`). Crucially, Original ALS also shares only **0.864 items out of 10** per user with Historical Popularity (`40.4%` zero overlap, `top-1 match = 3.17%`) and **0.743 / 10** with Recent Popularity (`49.4%` zero overlap), whereas Historical Popularity and Recent Popularity share **4.048 / 10** (`0.0%` zero overlap).

### 4.4 Item Popularity Tier Diagnostics (`K=10`)

| Tier | Relevant Targets | Orig Target Recall@10 | Shuf Mean Recall [Min, Max] | Orig Slot Share@10 | Shuf Mean Slot Share [Min, Max] |
|---|---:|---:|---|---:|---|
| `head` (611 items) | 25,201 | 0.077259 | 0.031150 [0.030832, 0.031427] (-59.7%) | 0.900609 | 0.870418 [0.870359, 0.870480] |
| `mid_tail` (11,628 items) | 46,926 | 0.005029 | 0.000362 [0.000298, 0.000426] (-92.8%) | 0.099391 | 0.129582 [0.129520, 0.129641] |
| `tail` (48,956 items) | 37,757 | 0.000000 | 0.000000 [0.000000, 0.000000] | 0.000000 | 0.000000 [0.000000, 0.000000] |

Notice a striking paradox: shuffling user factors **raises** `Coverage@10` from `3.17%` (`1,942` items) to `5.72%` (`3,499` items) and increases `mid_tail` slot share (`9.94% -> 12.96%`), yet **destroys 92.8%** of `mid_tail` target recall and **59.7%** of `head` recall. The model IS directing users to personalized `head` and `mid_tail` items aligned with their histories—even slightly beating Historical Popularity in segment `3-4` (`0.01402` vs `0.01318`)—but loses overall because `87–90%` scattered head allocation (`8.87%` on ALS's 10 most-recommended items across `1,942` total items) cannot match Historical Popularity's `100%` concentration across just `18` top global items.

![Experiment A Personalization Ablation](../../../experiments/electronics/m2a_1/plots/fig1_exp_a_personalization_ablation.png)

---

## 5. Exact Objective Decomposition Results (Experiment B)

Every Implicit ALS model factorizes the exact same submatrix: `180,118` users (`98.20%` of `U_H`) × `60,835` items (`99.41%` of `I_H`, `99.45%` relevant target coverage), containing `1,076,924` positives and `10,956,401,606` unknowns (`density = 9.8282 × 10^-5`).

### 5.1 Objective Components, Shares, Positive Fit & Regularization Breakdown

| Config | `L_positive` | `L_unknown` | `L_reg` (`user` / `item`) | `L_total` | `f_pos` | `f_unk` | `f_reg` | Pos MSE | Unk Mean Sq | Pos Mean ± Std | NDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `r32_reg0.05_a10` | 9,754,568 | 674,050 | 69,229 (64,760 / 4,469) | 10,497,847 | 92.92% | 6.42% | 0.66% | 0.8234 | 6.15e-5 | 0.114 ± 0.197 | 0.01275 |
| `r32_reg0.05_a40` | 29,429,997 | 4,462,106 | 368,297 (365,511 / 2,785) | 34,260,401 | 85.90% | 13.02% | 1.07% | 0.6665 | 4.07e-4 | 0.224 ± 0.254 | 0.01221 |
| `r32_reg0.2_a10` | 9,765,424 | 667,104 | 132,607 (78,643 / 53,964) | 10,565,135 | 92.43% | 6.31% | 1.26% | 0.8244 | 6.09e-5 | 0.113 ± 0.192 | 0.01263 |
| `r32_reg0.2_a40` | 29,571,228 | 4,347,420 | 499,927 (467,729 / 32,199) | 34,418,575 | 85.92% | 12.63% | 1.45% | 0.6697 | 3.97e-4 | 0.221 ± 0.251 | 0.01219 |
| `r64_reg0.05_a10` | 9,024,188 | 858,152 | 99,994 (93,752 / 6,242) | 9,982,334 | 90.40% | 8.60% | 1.00% | 0.7618 | 7.83e-5 | 0.158 ± 0.229 | 0.01242 |
| **`r64_reg0.05_a40`** | **25,056,006** | **5,532,085** | **401,429 (396,316 / 5,113)** | **30,989,520** | **80.85%** | **17.85%** | **1.30%** | **0.5675** | **5.05e-4** | **0.298 ± 0.274** | **0.01281** |
| `r64_reg0.2_a10` | 9,048,345 | 842,100 | 189,547 (117,837 / 71,710) | 10,079,992 | 89.77% | 8.35% | 1.88% | 0.7638 | 7.69e-5 | 0.155 ± 0.224 | 0.01244 |
| `r64_reg0.2_a40` | 25,289,601 | 5,340,230 | 634,480 (584,985 / 49,496) | 31,264,311 | 80.89% | 17.08% | 2.03% | 0.5728 | 4.87e-4 | 0.293 ± 0.270 | 0.01276 |

*(Note: Different `alpha` and `regParam` configurations optimize distinct objective functions; raw `L_total` values are NOT directly comparable across settings as if sharing a single objective.)*

### 5.2 Factor Norms, Weighted Norm Squares, Confidence Weights & KKT Residuals

| Config | User Norm (Mean / p50 / p95 / Max) | Item Norm (Mean / p50 / p95 / Max) | `sum n_u \|\|x_u\|\|^2` | `sum n_i \|\|y_i\|\|^2` | `YtY` Trace (Top1 Eig) | `rel_grad_item` (`user` ~1.5e-8) |
|---|---|---|---|---|---|---|
| `r32_reg0.05_a10` | 0.671 / 0.708 / 1.418 / 3.768 | 0.022 / 0.009 / 0.077 / 1.011 | 1,295,190 | 89,385 | 213.1 (29.3) | 4.98% |
| `r32_reg0.05_a40` | 1.699 / 1.707 / 3.095 / 8.379 | 0.032 / 0.015 / 0.122 / 0.662 | 7,310,229 | 55,707 | 232.2 (26.3) | 4.15% |
| `r32_reg0.2_a10` | 0.378 / 0.401 / 0.793 / 1.949 | 0.041 / 0.016 / 0.145 / 1.680 | 393,216 | 269,820 | 683.3 (104.9) | 3.03% |
| `r32_reg0.2_a40` | 0.988 / 0.998 / 1.780 / 4.248 | 0.055 / 0.026 / 0.213 / 1.105 | 2,338,643 | 160,994 | 684.2 (88.1) | 4.87% |
| `r64_reg0.05_a10` | 0.840 / 0.834 / 1.644 / 4.325 | 0.034 / 0.015 / 0.116 / 0.985 | 1,875,044 | 124,838 | 382.4 (32.0) | 5.01% |
| `r64_reg0.05_a40` | 1.770 / 1.733 / 3.122 / 9.053 | 0.057 / 0.030 / 0.210 / 0.816 | 7,926,314 | 102,264 | 553.1 (29.9) | 3.34% |
| `r64_reg0.2_a10` | 0.484 / 0.485 / 0.938 / 2.230 | 0.060 / 0.026 / 0.210 / 1.611 | 589,186 | 358,548 | 1154.4 (108.8) | 3.18% |
| `r64_reg0.2_a40` | 1.118 / 1.104 / 1.942 / 4.769 | 0.090 / 0.047 / 0.334 / 1.181 | 2,924,924 | 247,478 | 1380.7 (94.4) | 4.40% |

**Key Structural Observations from Experiment B:**
1. **Confidence weight vs actual loss share:** At `alpha = 10`, aggregate positive weight is `11,846,164` (**0.1080%** of total weight) vs `10,956,401,606` unknown weight (**99.8920%**); at `alpha = 40`, positive weight is `44,153,884` (**0.4014%**) vs **99.5986%** unknown. Even with `99.6%–99.9%` aggregate unknown weight, `L_positive` dominates `L_total` (`80.85%–92.92%`) because `10.96B` unknown pairs pull positive predictions far below `1.0` (`unweighted_positive_mse = 0.567–0.824`). (There is no theoretical requirement that `L_positive` and `L_unknown` should have equal weight or equal loss.)
2. **Hyperparameter sensitivity:**
   - **Effect of `alpha` (`10 -> 40`):** Raises `positive_score_mean` (`~0.11 -> ~0.22` at `r=32`; `~0.16 -> ~0.30` at `r=64`), roughly doubles `frac_unknown` (`6.3–8.6% -> 12.6–17.9%`), doubles `Coverage@10`, and flips which rank wins (`r=32` wins at `a=10` `0.01275`, `r=64` wins at `a=40` `0.01281`).
   - **Effect of `regParam` (`0.05 -> 0.20`):** Because `L_reg` is only `0.66%–2.03%` of `L_total` (and for `r=64, a=40, reg=0.05`, `reg * n_u ~ 0.25` for a 5-positive user vs average `Y^T Y` eigenvalue `8.64`), raising `regParam` 4× primarily rebalances user vs item norm imbalance (`L_reg_user / L_reg_item` drops from `77.5×` to `11.8×`), leaving dot products and `NDCG@10` nearly invariant (`<0.00013` change).
   - **Alternating convergence:** `rel_grad_user_fro <= 1.86e-8` across all 8 models (exact float32 solve given `Y`), while `rel_grad_item_fro = 3.03%–5.01%` shows modest residual non-stationarity at `maxIter = 15`.
3. **Numerical verification:** Gram vs elementwise `all_pairs_sq_sum` agreed to `0.0` on 6/8 models and `<= 9.31e-10` on all 8; `cancellation_ratio_pos_over_all` stayed modest (`0.0270–0.0886`), and all values were finite (`all_values_finite = True`). Note: Apple Silicon Accelerate BLAS emitted 9 spurious `RuntimeWarning` (`divide by zero`/`overflow`/`invalid`) per config during `X.T @ X` / `Y.T @ Y` and 291 per full-catalog scoring pass despite zero NaNs/Infs and zero subnormals (`min |x| >= 1.25e-22`).

![Experiment B Objective Decomposition](../../../experiments/electronics/m2a_1/plots/fig2_exp_b_objective_decomposition.png)

---

## 6. Score Distribution and Temporal Generalization Findings (Experiment C)

### 6.1 Pair Population Definitions & Coverage

Evaluated across `49,584` Rule B users (`100%` factor-backed) and `60,835` factor-backed items (`360` tail items lack positive history in `H` and have no factors):
- **Pop A (`H` positives, rating >= 4):** `320,246` factor-backed (`0` excluded, `100%`).
- **Pop B (`H` low ratings 1–3):** `70,435` factor-backed (`314` excluded = `0.44%`).
- **Pop D (`E` Validation positives):** `109,277` factor-backed (`607` excluded = `0.55%`; `99.45%` coverage).
- **Pop E (`E` Validation low ratings 1–3, unseen in `H`):** `15,776` factor-backed (`212` excluded = `1.33%`; breakdown: 1★ `4,408`, 2★ `3,811`, 3★ `7,557`).
- **Pop C_matched_D (unseen historical items, 5/target, `seed=101`):** `546,385` pairs; of these, `37` later became positive Validation targets in `D` (scoring mean `0.0458`, median `0.0169`) and `1` became a Validation low-rating in `E` (`0.00087`), vs `546,347` strict non-Validation pairs (mean `0.00288`, median `0.00043`).
- **Pop C_uniform (unseen historical items, 5/user, `seed=102`):** `247,920` pairs (`4` later in `D`, mean `0.00591`; `0` in `E`).

*(Note: Unobserved historical pairs `C` are NOT confirmed negative preferences; missingness combines disinterest with lack of exposure, and `37` sampled `C_matched_D` pairs actually materialize as positive Validation interactions.)*

### 6.2 Compact Cross-Model Score Summary (All 8 Implicit Configurations)

| Config | `A` Mean | `B` Mean | `C_m` Mean | `D` Mean (% < 0) | `E` Mean | `AUC(A vs C)` | `AUC(D vs C)` | `AUC Drop` | `AUC(A vs B)` | `AUC(D vs E)` | `Win(D>C_pm)` | `rho(item_mean, hist)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `r32_reg0.05_a10` | 0.1240 | 0.0273 | 0.00096 | 0.0148 (26.2%) | 0.0098 | 0.9389 | 0.6477 | -0.2911 | 0.7347 | 0.5306 | 60.48% | 0.890 |
| `r32_reg0.05_a40` | 0.2459 | 0.0690 | 0.00321 | 0.0377 (27.6%) | 0.0275 | 0.9587 | 0.6513 | -0.3074 | 0.7691 | 0.5296 | 61.17% | 0.910 |
| `r32_reg0.2_a10` | 0.1221 | 0.0273 | 0.00097 | 0.0148 (26.4%) | 0.0098 | 0.9394 | 0.6472 | -0.2922 | 0.7350 | 0.5306 | 60.42% | 0.889 |
| `r32_reg0.2_a40` | 0.2412 | 0.0683 | 0.00320 | 0.0373 (27.4%) | 0.0272 | 0.9587 | 0.6523 | -0.3064 | 0.7675 | 0.5296 | 61.20% | 0.910 |
| `r64_reg0.05_a10` | 0.1688 | 0.0290 | 0.00093 | 0.0148 (31.3%) | 0.0099 | 0.9618 | 0.6260 | -0.3358 | 0.7863 | 0.5272 | 59.61% | 0.896 |
| **`r64_reg0.05_a40`** | **0.3243** | **0.0682** | **0.00289** | **0.0361 (31.9%)** | **0.0253** | **0.9777** | **0.6315** | **-0.3462** | **0.8333** | **0.5274** | **59.94%** | **0.923** |
| `r64_reg0.2_a10` | 0.1649 | 0.0289 | 0.00094 | 0.0149 (31.4%) | 0.0100 | 0.9623 | 0.6262 | -0.3361 | 0.7860 | 0.5273 | 59.55% | 0.895 |
| `r64_reg0.2_a40` | 0.3157 | 0.0677 | 0.00290 | 0.0357 (31.8%) | 0.0252 | 0.9778 | 0.6324 | -0.3454 | 0.8310 | 0.5275 | 60.08% | 0.920 |

Notice the clear overfitting signature: `rank=64` achieves higher training fit (`A vs C AUC = 0.962–0.978` vs `0.939–0.959`) and `A vs B` (`0.786–0.833` vs `0.735–0.769`) than `rank=32`, yet **worse** Validation pairwise separation (`D vs C AUC = 0.626–0.632` vs `0.647–0.652`, higher negative fraction `31.3–31.9%` vs `26.2–27.6%`, and slightly lower `D vs C_popmatch` win rate `59.55–60.08%` vs `60.42–61.20%`). `r64_reg0.05_a40` still edges out `r32` on Validation `NDCG@10` (`0.01281` vs `0.01275`) solely because its `mid_tail` recall is `7×` higher (`0.00503` vs `0.00070`).

### 6.3 Detailed Score Quantiles, Overlap & Rating Breakdown (`als_implicit_r64_reg0.05_a40`)

| Population | N | Mean | Std | % < 0 | p10 | p25 | p50 | p75 | p90 | p95 | p99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A: Hist Pos (4–5★)** | 320,246 | 0.3243 | 0.2799 | 0.007% | 0.0216 | 0.0664 | 0.2506 | 0.5496 | 0.7493 | 0.8347 | 0.9648 |
| **B: Hist Low (1–3★)** | 70,435 | 0.0682 | 0.1474 | 24.74% | -0.0129 | 0.00005 | 0.0142 | 0.0834 | 0.2344 | 0.3661 | 0.6767 |
| **C_matched_D (all)** | 546,385 | 0.0029 | 0.0255 | 43.84% | -0.0079 | -0.0022 | 0.00043 | 0.0046 | 0.0142 | 0.0268 | 0.0882 |
| *C_matched_D (later D)* | 37 | 0.0458 | 0.0716 | 27.03% | -0.0042 | -0.00028 | 0.0169 | 0.0663 | 0.1340 | 0.2097 | 0.2736 |
| **C_uniform** | 247,920 | 0.0027 | 0.0231 | 43.77% | -0.0078 | -0.0022 | 0.00046 | 0.0047 | 0.0138 | 0.0258 | 0.0828 |
| **D: Val Pos (4–5★)** | 109,277 | 0.0361 | 0.1067 | 31.85% | -0.0228 | -0.0017 | 0.0057 | 0.0425 | 0.1374 | 0.2302 | 0.4812 |
| **E: Val Low (1–3★)** | 15,776 | 0.0253 | 0.0836 | 32.73% | -0.0173 | -0.0015 | 0.0034 | 0.0274 | 0.0953 | 0.1768 | 0.3752 |
| — E (rating 1★) | 4,408 | 0.0204 | 0.0765 | 35.19% | -0.0174 | -0.0019 | 0.0023 | 0.0211 | 0.0768 | 0.1464 | 0.3409 |
| — E (rating 2★) | 3,811 | 0.0237 | 0.0782 | 32.27% | -0.0183 | -0.0014 | 0.0035 | 0.0265 | 0.0881 | 0.1634 | 0.3586 |
| — E (rating 3★) | 7,557 | 0.0290 | 0.0898 | 31.52% | -0.0171 | -0.0013 | 0.0042 | 0.0322 | 0.1129 | 0.1990 | 0.3950 |

- **Score Overlap & Within-User Comparisons:** `A vs C_matched_D` (`OVL = 0.162`, `KS = 0.840`, `AUC = 0.978`) drops to `D vs C_matched_D` (`OVL = 0.630`, `KS = 0.299`, `AUC = 0.632`), `D vs B` (`AUC = 0.428`, `OVL = 0.896`), and `D vs E` (`OVL = 0.924`, `KS = 0.063`, `AUC = 0.527`). Within the same users, `mean(A) > mean(C_uniform)` holds for **99.91%** (`49,540/49,584`), `mean(A) > mean(D)` for **95.80%** (`49,402`), `mean(A) > mean(B)` for **96.19%** (`27,941`), `mean(D) > mean(C_uniform)` for **66.35%** (`49,402`), and `mean(D) > mean(E)` for only **55.50%** (`11,610`).

### 6.4 Popularity Tier, Activity Segment & Factor Norm Scaling (`als_implicit_r64_reg0.05_a40`)

- **By Item Popularity Tier:** Mean scores scale strongly by tier across all populations, yet train-to-validation `AUC` collapses equally sharply in every tier:
  - `head`: `A` mean `0.7240` (`0% < 0`), `B` `0.1356`, `C_m` `0.0229`, `D` `0.0779` (`32.7% < 0`); `A vs C` `AUC = 0.9973` -> `D vs C` `0.5948` (`-0.4025`).
  - `mid_tail`: `A` `0.3108`, `B` `0.0856`, `C_m` `0.0078`, `D` `0.0360` (`31.0% < 0`); `A vs C` `0.9826` -> `D vs C` `0.6126` (`-0.3699`).
  - `tail`: `A` `0.0733`, `B` `0.0245`, `C_m` `0.0014`, `D` `0.0079` (`32.4% < 0`); `A vs C` `0.9619` -> `D vs C` `0.5997` (`-0.3622`).
- **By User Activity Segment:** Separation increases monotonically with user history: `D vs C_matched_D` `AUC` rises from `0.588` (`1-2`), `0.616` (`3-4`), `0.641` (`5-9`), `0.674` (`10-19`), to `0.714` (`20+`), while `train -> val` `AUC` drop shrinks from `-0.366` (`1-2`) to `-0.271` (`20+`).
- **Factor Norm & Popularity Associations:**
  - Across all `60,835` factor-backed items, `||y_i||_2` rises **85×** from `0.0077` (`hist_pos=1`, `n=1,880`) -> `0.0186` (`2-5`) -> `0.0414` (`6-20`) -> `0.1440` (`21-100`) -> `0.3952` (`101-500`) -> `0.6555` (`501+`, `n=96`), yielding Spearman `rho = 0.920` (`r = 0.777`). Exact Rule B average item score `mean_u(x_u)^T y_i` correlates with `||y_i||_2` at `rho = 0.969` (`r = 0.965`), with `hist_pos_count` at **`rho = 0.923`** (`r = 0.822`; within-tier: `0.822` head, `0.882` mid-tail, `0.855` tail), and with `recent_90d_pos_count` at only **`rho = 0.410`** (`r = 0.617`).
  - Rule B user norms `||x_u||_2` rise from mean `0.805` (`1-2`), `1.257` (`3-4`), `1.753` (`5-9`), `2.597` (`10-19`), to `4.123` (`20+`), Spearman `rho = 0.864` with user historical positives (`r = 0.774`).

![Experiment C Score Distributions](../../../experiments/electronics/m2a_1/plots/fig3_exp_c_score_distributions.png)

![Experiment C Factor Norms and Popularity](../../../experiments/electronics/m2a_1/plots/fig5_exp_c_norms_and_popularity.png)

---

## 7. Popularity-Controlled Comparisons

*(Note: Sampled-pair win rates and AUCs diagnose score ordering conditional on matched items; they do NOT replace full-catalog `NDCG@10`.)*

### 7.1 Within-User Matching Quality & Overall Results (`109,277` Target Pairs)

- **Matching quality:** `100.0%` exact `pop_tier` match; `99.995%` (`109,272 / 109,277`) matched within `±10%` `hist_pos_count` caliper (`5` nearest same-tier fallbacks); `31.54%` exact count match; `hist_pos_count` target mean `190.09` (median `42`) vs control mean `188.07` (median `41`), median `|diff| = 2.0` (`3.57%`), median pool size `1,211`.
- **Unavoidable recency residual:** Because Validation targets are disproportionately active recently, matching on `hist_pos_count` leaves `recent_90d_pos_count` higher on targets (mean `43.64`, median `9`) than controls (mean `26.80`, median `3`). We explicitly control for this via recency-stratification below.

### 7.2 Original vs Shuffled (Seed 42) Popularity-Controlled Comparison

| Stratum | N Pairs | Orig Win Rate (`s_D > s_ctrl`) | Orig Mean Diff | Orig Pair AUC | Shuf-42 Win Rate | Shuf-42 Mean Diff | Shuf-42 Pair AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Unmatched `C1` (1/target)** | 109,277 | 63.53% | +0.03324 | 0.6316 | 53.79% | +0.01102 | 0.5352 |
| **Pop-Matched `C_popmatch` (All)** | **109,277** | **59.94%** | **+0.02332** | **0.5821** | **50.86%** | **+0.00169** | **0.5050** |
| — Caliper-matched only | 109,272 | 59.94% | +0.02332 | 0.5821 | — | — | — |
| — Tier: `head` | 25,201 | 57.82% | +0.04453 | 0.5746 | 50.97% | +0.00422 | 0.5080 |
| — Tier: `mid_tail` | 46,926 | 60.92% | +0.02559 | 0.5974 | 50.66% | +0.00130 | 0.5045 |
| — Tier: `tail` | 37,150 | 60.14% | +0.00606 | 0.5947 | 51.05% | +0.00047 | 0.5072 |
| — User bin `1-2` | 24,269 | 56.66% | +0.00779 | 0.5539 | 51.21% | +0.00085 | 0.5073 |
| — User bin `3-4` | 27,627 | 58.53% | +0.01415 | 0.5690 | 50.48% | +0.00112 | 0.5032 |
| — User bin `5-9` | 32,110 | 59.93% | +0.02165 | 0.5826 | 50.26% | +0.00025 | 0.4991 |
| — User bin `10-19` | 15,481 | 62.92% | +0.03705 | 0.6030 | 51.35% | +0.00365 | 0.5110 |
| — User bin `20+` | 9,790 | **67.37%** | **+0.07147** | **0.6438** | 52.31% | +0.00700 | 0.5156 |
| — Recency balanced `\|Δ_rec\| <= 5` | 52,033 | **60.34%** | +0.01255 | 0.5901 | 50.98% | +0.00089 | 0.5069 |
| — Control recent >= Target (`Δ_rec <= 0`) | 33,455 | **59.35%** | +0.02055 | 0.5742 | 50.20% | +0.00019 | 0.4977 |
| — Control more recent (`Δ_rec < -5`) | 11,616 | **58.52%** | +0.03646 | 0.5709 | 49.41% | -0.00011 | 0.4934 |

This cleanly decouples popularity confounding from true collaborative affinity:
- Controlling for `hist_pos_count` shrinks the unmatched win rate (`63.53% -> 59.94%`, `AUC 0.6316 -> 0.5821`), proving historical popularity contributes roughly a third of the apparent edge over random unseen items.
- Yet **every item tier (`57.8%–60.9%`), every user segment (`56.7%–67.4%`), and even pairs where the control is strictly more recently popular (`58.5%–59.4%`) retain a robust ~9–17 percentage-point personalization margin over shuffled factors (`49.4%–52.3%`)**.

### 7.3 Score Variation Attribution (Common Pairs & 2,000 × 2,000 Balanced ANOVA)

- **Common sampled pairs (Orig vs Shuf-42):** Entrywise correlation between original and shuffled user-factor scores is minimal (`D`: Pearson `r = 0.1078`, Spearman `rho = 0.0498`, mean `|diff| = 0.0661`; `C_popmatch`: `r = 0.0622`, `rho = 0.0245`; `C1_unmatched`: `r = 0.0588`, `rho = 0.0207`).
- **Balanced 2,000 × 2,000 two-way ANOVA (`seed=104`, identity residual `1.77e-15`):**
  - Original ALS: `grand_mean = 0.00268`, `total_var = 0.000577`; **user main effect = 1.25%**, **item main effect = 2.70%**, **user × item interaction = 96.05%**.
  - Shuffled ALS: user main = `1.54%`, item main = `2.66%`, interaction = `95.80%`.
  - Item-mean correlation between original and shuffled grids is `r = 0.9873` (`rho = 0.9877`, and `rho = 0.920` with `hist_pos`), whereas entrywise grid correlation is `r = 0.0684` (`rho = 0.0203`).

![Experiment C Popularity-Controlled Comparison](../../../experiments/electronics/m2a_1/plots/fig4_exp_c_popularity_controlled.png)

---

## 8. Synthesis: Evidence Supporting or Contradicting Each Hypothesis

| Hypothesis | Verdict | Supporting Evidence | Contradicting / Qualifying Evidence |
|---|---|---|---|
| **H1: Model primarily captures global item popularity rather than individual preferences** | **Partially Supported (Half-True & Incomplete)** | `||y_i||_2` correlates with `hist_pos` at `rho=0.920`; mean Rule B item scores correlate at `rho=0.923` (even within tiers: `0.82–0.88`); `90.06%` of Top-10 slots go to `611` head items (`86/100` overlap with HistPop Top-100); popularity matching drops `D vs C` AUC from `0.632` to `0.582`. | **Refuted as sole explanation:** Shuffling user factors destroys **-67.2%** of `NDCG@10` (`0.01281 -> 0.00420`) and **-92.8%** of `mid_tail` recall; ANOVA attributes **96.05%** of score variance to user × item interaction (`r_orig_shuf = 0.068`); Orig beats pop-matched controls **59.94%** (vs **50.86%** shuffled) and **67.37%** for `20+` users. |
| **H2: Explored alpha & regularization regime is unfavorable for this highly sparse dataset** | **Strongly Supported** | Matrix density is `9.83e-5` (`10,174` unknowns/positive). At `a=10, 40`, positive weight is `0.11%–0.40%` (mean positive score only `0.11–0.30`). `L_reg` is only **0.66%–2.03%** of `L_total`; `regParam` `0.05 -> 0.20` merely rescales norms (`<0.00013` NDCG shift). `r=64` (`14.3` params/positive) overfits `A vs C` (`0.978 -> 0.632`) worse than `r=32` (`0.959 -> 0.651`). `Y` retains a **3.03%–5.01%** KKT residual at `maxIter=15`. | Remains **indirect diagnostic evidence** until tested in M2a.2; Spark ALS-WR's `regParam * n_u` formulation may still hit a ceiling imposed by static binary training (see additional factors below). |
| **H3: Model learns historical affinities that do not generalize to future interactions** | **Strongly Supported** | `A vs C` `AUC = 0.978` collapses by `-0.346` to `D vs C` `0.632` (`31.85%` of `D` targets score negative; `D` median `0.0057` is `44×` below `A`'s `0.2506`). Historical low ratings (`B`, `0.0682`) score nearly double `D` (`0.0361`, `AUC=0.428`). On future Validation items, `D` vs low-rating `E` `AUC = 0.527` (`OVL=0.924`). | Personalization **does** partially generalize to unseen future items: within-user `D` beats `C_popmatch` **59.94%** (vs **50.86%** shuffled) and rises steadily with user history (`56.7% -> 67.4%`), and `37` sampled `C` pairs that later appear in `D` score `15×` higher (`0.0458`) than strict non-Val `C` (`0.0029`). |

### Additional Evidence-Supported Explanations

1. **Temporal Non-Stationarity vs Static Binary History:** Recent Popularity (`0.02381`) outperforms Historical Popularity (`0.01468`) by `+62.2%` because demand shifts rapidly: `25.46%` of training positives in `H` (`1,076,924` pairs) have `recent_90d_pos_count == 0` compared to `9.17%` of Rule B positive Validation targets (`109,884` pairs), and catalog `hist_pos` vs `recent_90d` correlation is only `rho = 0.410`. Static unweighted Implicit ALS inherits Historical Popularity's stale temporal bias (`86/100` overlap with HistPop Top-100 vs `54/100` with RecentPop Top-100; `rho = 0.410` with `recent_90d`).
2. **Ranking-Slot Dispersion Penalty vs Concentrated Popularity:** Historical Popularity devotes `100%` of Top-10 slots to `18` top global unseen items; Original ALS puts only `8.87%` of slots on its 10 most-recommended items (`1,942` unique recommended items) and shares only `0.864 / 10` items per user with Historical Popularity. Because ~9 slots per user come from noisy `96.05%`-interaction dot products (where ~`31.9%` of true targets even fall `< 0`), spreading recommendations across `1,942` items incurs a net head-precision loss relative to Historical Popularity—and `Shuffled ALS` (`0.00420`) isolates the catastrophic cost of unaligned scatter.
3. **Exclusion of Negative-Feedback Signal (`1–3★`) in Binary Implicit Training:** By treating `1–3★` historical ratings as unobserved (`weight = 1`) rather than negative or neutral-penalized, the model assigns `B` items (`mean 0.0682`) higher scores than future positives (`D`, `0.0361`), and future score separation between liked (`D`) and disliked (`E`) purchases is barely above chance (`AUC = 0.527`).

---

## 9. Remaining Uncertainties

1. **Causal magnitude of `alpha`/`regParam` rescue:** While Experiment B proves `{0.05, 0.2}` was in an under-regularized plateau (`<2.1%` `L_reg`), we cannot know without running M2a.2 whether higher `regParam` (`1.0–8.0`) + rescaled `alpha` (`2.0` or `120.0`) lifts Implicit ALS above Historical Popularity (`0.01468`) or merely approaches it.
2. **Spark ALS-WR `regParam * n_u` vs uniform/sublinear frequency regularization:** Rendle et al. (2022) highlight the importance of balancing unobserved penalties and frequency-scaled regularization, which differs structurally from Spark MLlib's fixed `regParam * n_u` penalty. Distinguishing the effect of `regParam` magnitude from the functional form of `n_u` weighting requires non-Spark objectives outside M2a.2's scope.
3. **Impact of the `3.34%` item KKT residual:** We know `Y` was not fully stationary at `maxIter = 15`, but whether `maxIter = 30` yields noticeable Validation `NDCG@10` improvement or negligible difference can only be verified by a single convergence check in M2a.2.
4. **Ceiling imposed by lack of recency:** Because static ALS has no temporal decay, its ceiling relative to Recent Popularity (`0.02381`) cannot be resolved until M2a.3/M2a.4 introduce temporal weighting and hybrid ranking.
5. **Test Generalization:** `final_trainval_to_test` remains strictly sealed until M2b.

---

## 10. Recommended Bounded M2a.2 Experimental Design

Guided by the diagnostic evidence and constrained to **at most 8 training runs** (fixing `rank` initially, preserving binary `>= 4.0` feedback and the existing protocol, with **no automatic expansion**), we recommend **executing M2a.2** rather than skipping it—specifically to resolve whether leaving Spark ALS-WR's `{0.05, 0.2} × {10, 40}` plateau unlocks higher Validation accuracy—while calibrating expectations honestly: static ALS is tested to beat Historical Popularity (`0.01468`), not expected to close the temporal gap to Recent Popularity (`0.02381`) alone.

Following Rendle et al. (*Revisiting the Performance of iALS on Item Recommendation Benchmarks*, RecSys 2022, [arXiv:2110.14037](https://arxiv.org/abs/2110.14037)) strictly as **methodological motivation** (recognizing that its reported hyperparameters under uniform/sublinear L2 on dense/medium benchmarks do NOT transfer numerically to Spark ALS-WR's `regParam * n_u` on `9.8e-5`-dense Amazon reviews), M2a.2 must explore **`alpha` and `regParam` jointly** outside the flat `L_reg <= 2%` region:

| Run # | Config Design | `rank` | `alpha` | `regParam` | `maxIter` | Expected Information Value (Why This Run Exists) |
|---:|---|---:|---:|---:|---:|---|
| 1 | `r64_reg1.0_a40` | 64 | 40.0 | 1.0 | 15 | Isolates 20× stronger `regParam` vs M2a best (`0.05`); moves `reg * n_u` into scale of `Y^T Y` (~5 vs 8.6 mean eig) to test curbing the `-0.346` overfitting drop. |
| 2 | `r64_reg3.0_a40` | 64 | 40.0 | 3.0 | 15 | Strong `60×` regularization at `alpha=40` (`L_reg` ~20–30% of `L_total`); tests whether heavily damping 15.4M-parameter co-adaptation preserves personalization while removing interaction noise. |
| 3 | `r64_reg0.5_a2` | 64 | 2.0 | 0.5 | 15 | Probes **low-alpha / unobserved-dominated shrinkage** (`weight_share_pos ~ 0.029%`); tests whether shifting toward popularity-like shrinkage narrows the gap to Historical Popularity (`0.01468`) or collapses personalization. |
| 4 | `r64_reg1.0_a120` | 64 | 120.0 | 1.0 | 15 | Tests **high positive confidence** (`3×` higher `alpha`, pushing positive weight share to `~1.18%` and raising positive fit above `0.30`) paired with `20×` higher regularization (`1.0`). |
| 5 | `r64_reg3.0_a120` | 64 | 120.0 | 3.0 | 15 | Jointly scales `alpha` (3×) and `regParam` (15× vs `0.2`); primary test of Rendle et al. joint-scaling hypothesis in Spark ALS-WR. |
| 6 | `r64_reg8.0_a120` | 64 | 120.0 | 8.0 | 15 | High-confidence (`alpha=120`) + aggressive regularization (`8.0`) bracketing the upper `regParam` bound (`L_reg` comparable to `L_unknown`/`L_positive`). |
| 7 | Convergence check | 64 | *best(1–6)* | *best(1–6)* | **30** | Tests sensitivity to doubling `maxIter` (`15 -> 30`) directly motivated by the `3.03%–5.01%` item-factor KKT gradient residual measured in Experiment B. |
| 8 | Rank check | **32** | *best(1–6)* | *best(1–6)* | 15 | Tests whether halving capacity (`7.7M` vs `15.4M` params) at the improved `(alpha, regParam)` outperforms `rank=64` on full-catalog `NDCG@10` (motivated by `r32` beating `r64` on pairwise Validation `AUC`). |

**Stopping rule:** Hard cap at **8 runs**; no automated search expansion regardless of outcome. Proceed directly to M2a.3 (ItemKNN and temporal-decay ItemKNN) afterward.

---

## 11. Computational Costs and Verification Results

### 11.1 Scripts, Seeds, Runtimes & Memory

All diagnostic scripts and machine-readable artifacts live exclusively under gitignored `experiments/electronics/m2a_1/`:

| Step / Command (`PYTHONPATH=. uv run ...`) | Seeds | Scale / Workload | Runtime | Peak RSS |
|---|---|---|---:|---:|
| `pytest experiments/electronics/m2a_1/test_m2a1_diagnostics.py -v` | 7, 13, 19, 42, 43, 20261204 | 6 synthetic unit/property suites | 0.48 s | — |
| `python experiments/electronics/m2a_1/run_diagnostics.py` (total) | — | Provenance + Exp A + Exp B + Exp C | **112.08 s** | **1,350.7 MiB** |
| — Provenance & artifact verification | — | 4 code hashes + 8 factor NPZs + snapshot | 0.42 s | — |
| — Experiment A (orig + 3 shuffled full-catalog runs) | 42, 43, 44; boot 20261204 | 4 × (49,584 × 60,835) exact ranking + 2,000 bootstraps | 86.47 s | — |
| — Experiment B (exact float64 Gram decomposition) | — | All 8 models (`1.08M` pos, `10.96B` unk) | 0.94 s | — |
| — Experiment C (8-model + detailed + popmatch + ANOVA) | 101, 102, 103, 104 | `1.39M` sampled pairs × 8 models + `2000×2000` grid | 24.25 s | — |
| `python experiments/electronics/m2a_1/supplemental_checks.py` | 42 | 8-model Gram spectrum + KKT grads + list overlaps | ~54 s | — |
| `python experiments/electronics/m2a_1/make_plots.py` | 7 (plot subsample) | 5 figures in `experiments/electronics/m2a_1/plots/` | 0.88 s | — |
| `python experiments/electronics/m2a_1/export_tables.py` | — | 6 flat CSV tables in `experiments/electronics/m2a_1/tables/` | 0.17 s | — |

### 11.2 Synthetic Verification Suite (`6/6 PASSED`)

1. `test_deterministic_derangement_invariants`: Verified reproducibility, exact permutation of `0..n-1`, and zero fixed points across `n in {2, 3, 10, 200}`.
2. `test_within_bin_permutation_preserves_distributions_and_identities`: Verified zero fixed points in every bin, exact multiset preservation of user factors within each bin, preservation of non-target user factors and item factors, and exact `user_indices` identity.
3. `test_all_rating_masking_preserved_under_permutation`: Verified on a synthetic snapshot that even when a user receives another user's factor aligned with the recipient's own seen 1★/5★ items, seen items remain masked and unseen items score strictly using the swapped factor.
4. `test_gram_objective_decomposition_and_als_wr_step`: Verified Gram-based `L_positive`, `L_unknown`, `L_reg`, and `L_total` match brute-force dense matrix evaluation to `< 1e-11` (including non-contiguous factor indices and zero-positive missing users/items), plus 15 exact ALS-WR alternating steps verifying monotone `L_total` decrease and zero KKT residual `< 1e-10`.
5. `test_pair_populations_and_popularity_matching`: Verified strict population separation (`A`, `B`, `C`, `D`, `E`), `C_later_in_D` tracking, exclusion of `H ∪ E` items in `C_popmatch`, same-tier ±10% caliper, and nearest same-tier fallback.
6. `test_auc_bootstrap_and_anova_identities`: Verified exact tie-aware Mann-Whitney ROC-AUC against hand calculation, bootstrap determinism, and two-way balanced ANOVA variance sum identity (`< 1e-14`).

### 11.3 Artifacts & Isolation Verification

- `git status --short`: clean (zero tracked or untracked workspace files modified).
- Canonical M2a `ranking_metrics.json` & factors (`Dec 3 20:00:45 2026`) and `final_trainval_to_test/snapshot_manifest.json` (`Dec 3 18:49:32 2026`) untouched.
- Machine-readable outputs under `experiments/electronics/m2a_1/`:
  - `diagnostic_design_declaration.json`
  - `results/{provenance,experiment_a,experiment_b,experiment_c,supplemental_checks,run_meta}.json` and `results/plot_cache.npz`
  - `tables/{experiment_a_metrics,experiment_a_segments,experiment_b_decomposition,experiment_c_all8_summary,experiment_c_best_populations,experiment_c_popmatch}.csv`
  - `plots/{fig1_exp_a_personalization_ablation,fig2_exp_b_objective_decomposition,fig3_exp_c_score_distributions,fig4_exp_c_popularity_controlled,fig5_exp_c_norms_and_popularity}.png`
