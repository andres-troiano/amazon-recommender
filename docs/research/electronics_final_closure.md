# Amazon Electronics — Final Experimental Closure

Internal technical record. Closes the Electronics modeling program after Protocol v1 collaborative filtering (M2b), demand-aware reformulation, structural headroom analysis, contextual feasibility, and one subsequent-round Final evaluation of frozen temporal demand estimators.

> **Publication note (Stage 5).** Distinguish the original M2b Final/Test collaborative-filtering benchmark from the subsequent Electronics research round. Subsequent-round Test comparisons reuse the same Electronics Test split and are therefore **exploratory** relative to Validation-selected Recent Popularity 30d; they are not an independent untouched holdout.

**Checkpoint:** git `99a2a3d76ec2019217b29ca8d6720c3e04090b9c`.  
**Namespace:** `experiments/electronics/electronics_final_experimental_closure/`  
**Declaration:** `declarations/subsequent_round_evaluation_declaration.json` (`sha256=5cd7ec29…`)  
**Manifest:** `results/electronics_model_selection_manifest.json` (unchanged in this documentation pass)

This closure does **not** claim that all recommendation methods are exhausted or that useful personalization is impossible on Electronics. It records that further Electronics modeling is not justified by the current evidence and project scope. A complementary MovieLens 1M program was executed separately; see [`movielens_final_closure.md`](movielens_final_closure.md).

This document is a documentation-only consolidation of scientific findings and methodological qualifications. No models were retrained, re-scored, or re-selected for this publication.

---

## A. Problem and observable target

Amazon Electronics recommendation is studied under sparse **explicit review** feedback. The primary ranking task is: for each eligible user, rank historical catalog items and measure recovery of future **positive reviews** (`rating >= 4`) among unseen items.

Observed review activity is a limited proxy for consumer demand and preference:

- Review timestamps are not purchase times.
- Many purchases leave no review; many reviews arrive with delay.
- Unobserved future positives are **not** confirmed negatives.
- The evaluation target is **future positive-review ranking**, not causal purchase prediction, satisfaction, or commercial conversion.

Two evaluation framings appear in the program:

1. **Static Protocol v1 task** — one global historical cutoff; recommend from the frozen catalog for a future window.
2. **Contextual feasibility task** — predict items after a user-active date within a short horizon (separate study; not Protocol-comparable).

Throughout, **demand** is an operational shorthand for observed positive-review activity, not sales.

---

## B. Data and evaluation

### Dataset

- Amazon Electronics 5-core reviews; protocol keeps all ratings (no extra k-core on top of the published 5-core).
- Retrospective 5-core filtering means some early interactions involve products/users that only later become “core”; this is a known dataset property. This record does **not** claim absence of temporal leakage in retrospective product metadata.

### Protocol v1 (canonical)

Documented in `docs/research/evaluation_protocol.md`.

| Split | Window |
|---|---|
| Train | `t < 2014-01-01` |
| Validation | `[2014-01-01, 2014-04-01)` |
| Test | `t >= 2014-04-01` (through ~2014-07-23) |

Snapshots: `dev_train_to_val` (Train→Val) and `final_trainval_to_test` (Train+Val→Test). Final cutoff `2014-04-01`; Final catalog `|I_H|=62,396`; Rule B users `48,856`.

Invariants used throughout:

- Full historical catalog candidates \(I_H \setminus S_u\)
- Seen-item masking over **all** historical ratings (1–5)
- Positive relevance: `rating >= 4`
- Rule A / Rule B / cold-user cohorts
- Exact full-catalog ranking; deterministic tie-breaking
- Primary metric: **macro binary NDCG@10 on Rule B**

### Evidence types

| Label | Meaning |
|---|---|
| Exploratory Validation | Discovery, diagnostics, and frozen selection |
| Original M2b Test | First Final evaluation of the collaborative-filtering slate |
| Subsequent-round Test | New Final scoring of estimators selected after M2b on the **same** Test split |

The subsequent-round Test is **not** a previously unseen independent holdout for the overall Electronics research program. The new estimators were developed on Train+Validation and frozen before that round’s scoring.

---

## C. Collaborative filtering benchmark

Original Protocol v1 benchmark (Validation → declared selection → M2b Test). Selected before Test and confirmed on Test:

| Role | Model | Test result |
|---|---|---|
| Ranker | Recent Popularity 90d (`recent_90d_pos`) | Rule B NDCG@10 **0.020475** |
| Rating | User + Item Bias (λ=5) | RMSE **1.0926** |

Test Rule B NDCG@10 ranking (selected slate): Recent Pop 90d 0.020475 > Hybrid β=0.10 0.019089 > Historical Pop 0.016151 > ItemKNN 0.013269 > Implicit ALS 0.012716. Explicit ALS ranking was near random; Explicit ALS rating RMSE was worse than Global Mean.

### Individual information in collaborative representations

Implicit ALS ablations (M2A.1; Validation diagnostics on the selected Implicit ALS configuration) show that **user-specific predictive information** exists in the learned factors even though ALS did not beat Recent Popularity on primary ranking:

- **User-factor permutation:** Permuting user factors within exact historical activity bins (49,584 Rule B users; seeds 42/43/44; preserving identities, item factors, all-rating seen masking, and factor-norm distributions) dropped NDCG@10 by **−67.24%** (0.012814 → shuffled mean 0.004198; range [0.004052, 0.004303]). Exploratory paired bootstrap difference +0.008615 (95% CI [+0.007956, +0.009287]).
- **Factor norms and popularity:** Across factor-backed items, \(\|y_i\|_2\) rose strongly with historical positive count (Spearman \(\rho = 0.920\) with `hist_pos_count`; mean score \(\mathrm{mean}_u(x_u)^\top y_i\) correlated with \(\|y_i\|_2\) at \(\rho = 0.969\)). User norms rose with activity (Spearman \(\rho = 0.864\) with historical positives).
- **Within-user, popularity-controlled comparisons:** In historical-popularity-matched within-user pairs (109,277 pairs; 99.995% within a ±10% same-tier caliper), original factors outranked matched unobserved controls **59.94%** of the time—evidence of discriminative ordering beyond crude popularity alone under that diagnostic.

**Interpretation boundary:** These results support detecting user-specific predictive information in CF representations. They do **not** establish that the tested ALS model is a superior recommender under Protocol v1 Top-K ranking. Incremental ranking performance over strong popularity remained absent.

### Established CF findings

- Strong non-personalized recent-popularity baselines dominate the tested CF families on primary NDCG@10.
- Rating prediction and item ranking are different tasks: Bias wins rating RMSE; Recent Popularity wins ranking.
- ItemKNN uniquely retrieved some mid-tail/tail targets, at the cost of primary accuracy.

Useful figures: `experiments/electronics/m2b/plots/m2b_ndcg10_validation_vs_test.png`, `m2b_paired_difference_vs_recent_popularity.png`, `m2b_item_tier_recall.png`; `experiments/electronics/m2a_1/plots/fig1_exp_a_personalization_ablation.png`, `fig5_exp_c_norms_and_popularity.png`.

---

## D. Demand-aware reformulation

Post-M2b Validation studies asked whether **temporal product demand**, category interests, and feedback semantics could improve ranking—without claiming causal demand.

### D.1 Temporal demand estimators (Stage E)

Validation Rule B NDCG@10:

| Estimator | NDCG@10 | vs `recent_90d_pos` |
|---|---:|---:|
| `recent_30d_pos` | **0.025234** | **+5.96%** |
| `exp_decay_hl30d_pos` | **0.024928** | **+4.67%** |
| `recent_90d_pos` | 0.023815 | baseline |
| historical popularity | 0.014683 | — |

Shorter/exponential windows also associated more strongly with **aggregate** future positive-review volume on Validation; `exp_decay` had much broader **nonzero score support** (~99%) than 30d (~29%) or 90d (~47%). Nonzero support is **not** Catalog Coverage@10 (all remain ~0.00026 under Top-10 serving). Aggregate volume association is **not** calibrated demand forecasting.

### D.2 Category-level individual interests

Category prediction (Stage B; exploratory Validation) is distinct from item ranking.

**Observed vs marginal-expected overlap** (Rule B, all-review historical profiles → Validation target categories; **user-macro** fractions — each user’s target-in-seen-category rate, then mean over Rule B users; excess = user-macro − expected):

| Granularity | Observed (user-macro) | Expected | Excess |
|---|---:|---:|---:|
| L1 (12 cats) | 0.7225 | 0.6338 | +0.0887 |
| L2_pooled (67 cats) | 0.3943 | 0.2810 | +0.1133 |

Target-weighted shares (micro over targets; not used for the excess column above): L1 0.7152, L2_pooled 0.3954. Source: `electronics_reformulation/results/stage_b_category_signal.json` → `b1_descriptive.*.cohorts.rule_b.overlap_all_reviews`.

Regularized user category profiles:

\[
\widehat{P}(c\mid u)=\frac{n_{uc}+\kappa\,p_0(c)}{n_u+\kappa}
\]

Insufficient \(\kappa\) yields overconfident sparse-history estimates. On L1 Rule B, \(\kappa=2\) **worsened** category log-probability vs recent global (pos-profile \(\Delta\log p = -0.074\)); \(\kappa=10\) and \(\kappa=50\) improved it (pos-profile \(+0.046\) and \(+0.035\) nats vs recent global). On L2_pooled with \(\kappa=50\), aligned all-interaction profiles improved log-probability by **+0.0607** nats vs recent global and by **+0.0923** nats vs activity-stratified shuffled profiles. Gains vs shuffle generally increase with historical activity—profiles become more useful as \(n_u\) grows—while remaining a **category-prediction** result.

### D.3 Feedback semantics

Satisfaction with a product, interest in a category, and future demand for another product are conceptually distinct. Reviews below 4 stars are not “no interest.”

On Rule B users with ≥1 non-positive Train review (\(n=28{,}008\)), L2_pooled \(\kappa=50\):

- All-interaction vs positive-only category log-probability: **+0.01508** nats (exploratory CI [+0.01335, +0.01678]).
- Among these users, 6.67% of Validation targets fall in L2 categories seen *only* in non-positive history.

This supports predictive association between non-positive reviews and future **category** interests. It does **not** demonstrate that all-interaction feedback improves **item ranking**, and it does not infer causal consumer preferences.

### D.4 Demand-aware personalization (damped affinity)

Motivation: multiply item demand \(D_i\) by a shrunk affinity for the item’s category, damped to limit rare-category amplification when \(\widehat{P}/p_0\) is large under sparse counts:

\[
s_{ui}=D_i\left(\frac{\widehat{P}(c_i\mid u)}{p_0(c_i)}\right)^{\beta}
\]

Selected Validation config **P4**: `recent_30d_pos` demand, all-interaction profiles, \(\kappa=50\), \(\beta=0.25\).

| Quantity | Value |
|---|---|
| P4 Rule B NDCG@10 | 0.025257 |
| vs RP30d | +0.000023 (+0.090%); paired CI includes 0 |
| Mean Top-10 overlap vs RP30d | **0.976** (identical-list share 0.529) |
| Aligned vs activity-stratified shuffled profiles | Small paired lift of original over shuffled mean (~+0.00013 NDCG@10); shuffled often ≤ standalone demand |

**Historical backtests** (Train-internal; not confirmatory holdouts): on 2013-07-01, Exp-HL30 led (0.01850) over 30d/90d (~0.0176); on 2013-10-01, 30d led (0.02295) over 90d/Exp (~0.0224). Magnitude and winner vary by window.

**Why P4 was not promoted:** Distinguish (1) detectable individual information, (2) changes in recommended items (~2.4% average Top-10 slot turnover vs RP30d), (3) incremental ranking performance (tiny; CI includes 0), (4) operationally meaningful improvement (failed the predeclared +2% threshold ≈ 0.025739). Evidence of personalization ≠ justification to replace global demand.

Useful figures: `electronics_reformulation/plots/fig2_stage_b_category_prediction.png`, `fig3_stage_c_and_e_item_ranking.png`, `fig5_stage_e_demand_forecasting.png`; `electronics_demand_aware_personalization/plots/fig1_ranking_comparison.png`, `fig3_overlap_and_hits.png`, `fig5_historical_robustness.png`.

---

## E. Structural limitations (category → item)

Future-informed oracles are **diagnostics**, not deployable models.

### Target decomposition (Validation Rule B, `recent_30d`, K=10)

| Group | Definition | Count | Share |
|---|---|---:|---:|
| Globally recovered | \(r_g \le 10\) | 4,089 | **3.72%** |
| Within-category Top-10 but not global | \(r_c \le 10 < r_g\) | 16,897 | **15.38%** |
| Outside category Top-10 | \(r_c > 10\) | 88,898 | **80.90%** |

Among Group 2, **75.5%** of targets are in categories **novel** to the user’s historical profile—so “pick the right category” often means selecting categories never seen before.

### Oracles vs exact allocation ceiling

| Policy / bound | Role | Rule B NDCG@10 or Recall note |
|---|---|---|
| Standalone `recent_30d` | Deployable baseline class | NDCG@10 0.025234 |
| B1 membership oracle | Future target categories known; rank by demand inside union | NDCG@10 0.0925 |
| B2 frequency oracle | Future category multiset known | NDCG@10 0.1073 |
| **Familiar-category oracle with demand fallback** (artifact id `B1_membership_familiar_only`) | Allowed \(C_u^*\cap C_{\mathrm{hist}}\); empty/short pools filled from global demand | NDCG@10 0.0425 |
| Exact allocation ceiling | DP maximizing **hit count** under fixed within-category demand order | Macro Recall@10 ceiling **0.185** |

**Familiar-category oracle with demand fallback (clarification):** Empty restricted pools affect 23,576 / 49,584 users (~47.6%); short-pool fill also exists at larger K. Fallback **can** recover relevant targets outside familiar categories. Reconstructed K=10: ~26.7% of familiar-only hit-slots come from empty-pool demand lists (those users match standalone demand; no lift). Reported familiar-only NDCG is therefore a **hybrid policy**, not pure ranking inside \(C_u^*\cap C_{\mathrm{hist}}\). The gap familiar-only ≪ full B1 is **not** an exact decomposition of familiar vs novel category contribution, because fallback mixes mechanisms.

**Allocation ceiling:** Dynamic programming allocates the K recommendation slots across categories to maximize recovered hits given each category’s within-category hit curve under fixed demand order. Exact for that **hit-count / Recall** objective under those assumptions. It is **not** an exact NDCG ceiling and **not** a bound on arbitrary personalized recommenders that may reorder within categories differently.

Decision: close the category-affinity family for this project.

Useful figures: `electronics_category_to_item_headroom/plots/fig1_rank_distributions.png`, `fig2_feasibility_decomposition.png`, `fig3_recall_curves_and_ceiling.png`.

---

## F. Contextual reformulation

### Motivation and population

The static protocol scores users from a global cutoff. Contextual feasibility instead asks: given a **user-active date** (review bag), what will be positively reviewed in the next \(H\) days? Primary Validation cohort: **9,502** contexts; targets defined by \(t < t' \le t+30\mathrm{d}\). Separate from Protocol v1 ranking metrics.

### Category-level contextual signal

Train-internal analyses show elevated same-category recurrence across time-gap bins relative to marginal baselines (predictive association, not causation). On the Validation contextual cohort (L2_pooled category metrics):

| Estimator | Cat Recall@3 (overall) |
|---|---:|
| Recent global 30d | 0.430 |
| Context-bag (\(\kappa=50\)) | 0.434 |
| Static user profile (\(\kappa=50\)) | 0.452 |
| Contextual category association | **0.475** |

Familiar target categories are much easier than novel ones (e.g., contextual association Cat Recall@3: familiar 0.708 vs novel 0.255).

### Item associations and retrieval limits

Directional item associations (Train complete contexts): **560,490** pairs; **97.91%** supported by only one user (`frac_support_ge_2 = 0.02088`). Source coverage is broad (~78.9% of catalog items appear as sources; ~89.5% of Val contexts have a graph neighbor), yet **target recoverability** is weak. Distinguishing coverage definitions (Validation contextual cohort, `n = 9,502`; source `electronics_contextual_feasibility/results/stage_bcd_results.json`):

| Definition | Value | Artifact field |
|---|---:|---|
| **User-level hit coverage** — share of users with ≥1 eligible target in the variable-budget graph-neighbor union | **0.0957 (~9.6%)** | `frac_users_with_at_least_one_retrievable_target` |
| **Macro user-level target recall** — mean over users of (retrievable targets / user’s eligible targets) | **~0.053** | `macro_per_user_recall` (support≥2: ~0.014) |
| Micro target recall (connected targets / all eligible targets) | **not separately stored** | JSON keys `frac_targets_connected_any_support` / `target_level_connected_share` equal the user-hit rate (`np.mean(var_user_hit)`) and are **misnamed**, not a micro statistic |

The ~9.6% figure is therefore **user-level hit coverage**, not the share of eligible targets connected by a support edge.

**Implementation actually evaluated** (not a proposed redesign):

- Event weight \(1/(|B|\cdot|R|)\) per directed instance; primary matrix stores **distinct-user** support; scoring uses **row-normalized** user support \(a_{ij}=n_{ij}/\sum_k n_{ik}\).
- Multi-item contexts: equal weight \(1/|\mathrm{sources}|\) over known-in-train context items; sum \(w\cdot a_{ij}\); rank \((-\mathrm{score},\,\mathrm{item\_idx})\).
- Category associations: bag×destination category mass with \(\kappa=50\) row shrinkage toward destination prior.
- **Graph-only:** Top-K from association scores; unused slots remain **−1** (mean shortfall @100 ≈ 51.57).
- **Graph + Demand:** half the budget from graph, remainder/shortfall filled from **`recent_30d_pos`** (not Exp-HL30).

Fixed-budget macro Recall@100: Exp-HL30 **0.1167**; RP30d **0.1164**; combined **0.1135** (below both globals). Broad source coverage did not imply sufficient target recoverability under a fixed budget.

**Controls not run:** Historical-context substitution / permutation controls that would isolate the incremental contribution of *recent* context were predeclared only if retrieval cleared the improvement criterion. That criterion was not met; controls were not run then and are **not** run now. The specific incremental value of recent context therefore remains incompletely isolated.

### Contextual temporal boundaries (clarification)

Implemented complete-anchor rule: \(t \le T_{\mathrm{end}}-30\mathrm{d}\), with targets \(t < t' \le t+30\mathrm{d}\) and exclusive partition ends.

| Distinction | Status |
|---|---|
| Cross-partition **event** leakage into associations/evaluation | **Absent** — scanners only read in-partition rows; read guards block Test/MovieLens |
| Full intended inclusive 30-day horizon for boundary anchors | **Not guaranteed** — when \(t+30\mathrm{d}=T_{\mathrm{end}}\), the upper bound day equals the exclusive end and is outside the partition |
| Protocol vs implementation | Implemented `last_ok = end − 30d` admits anchors whose inclusive window endpoint is not fully observable inside the partition (one-day truncation relative to the intended complete window) |

**Affected counts (cheap inspection; no study rerun):**

- Validation ranking cohort: **77 / 9,502** anchors (0.81%) sit on `val_last_ok`.
- Train: exact count of *complete association contexts* on `train_last_ok` is **not stored** in frozen artifacts. Upper bound only: 1,338 Train users have any interaction on that day (2,377 interactions). Exact complete-context boundary share was **not quantified** without reconstructing associations.
- Numerical impact of truncation was **not** shown to be zero.

This issue does **not** affect static Protocol v1 final model selection. Contextual modeling remains closed.

Useful figures: `electronics_contextual_feasibility/plots/fig1_horizon_and_cohort.png`, `fig2_association_support_coverage.png`, `fig3_contextual_category_prediction.png`, `fig4_fixed_budget_recall.png`.

---

## G. Final selected models and held-out evaluation

### G.1 Immutable M2b record

Preserved unchanged:

- Ranking: Recent Popularity 90d — Test Rule B NDCG@10 **0.020475**
- Rating: User + Item Bias λ=5 — Test RMSE **1.0926**

### G.2 Subsequent-round frozen selection (pre-Test)

| Role | Estimator | Validation Rule B NDCG@10 |
|---|---|---:|
| Primary | `recent_30d_pos` | 0.025234 |
| Secondary | `exp_decay_hl30d_pos` | 0.024928 |
| Historical reference | `recent_90d_pos` (M2b) | 0.023815 Val / 0.020475 Test |

Not selected for additional Final scoring: P4, other category models, contextual associations, ALS, ItemKNN, Hybrid. No Test retuning.

### G.3 Subsequent-round Test results

Snapshot `final_trainval_to_test`. Artifacts: `results/subsequent_round_test_results.json`.

**Primary metric — Rule B NDCG@10**

| Model | Test NDCG@10 |
|---|---:|
| `recent_30d_pos` (primary) | **0.021113** |
| `recent_90d_pos` (M2b preserved) | **0.020475** |
| `exp_decay_hl30d_pos` (secondary) | **0.020474** |

**Paired Rule B comparisons** (user-level bootstrap, 2000 reps, exploratory unadjusted):

| Contrast | Δ NDCG@10 | Rel. lift | 95% CI (Δ) |
|---|---:|---:|---|
| 30d − 90d | +0.000638 | **+3.12%** | [+0.000275, +0.000993] |
| Exp − 90d | −0.000001 | −0.005% | [−0.000045, +0.000040] |
| 30d − Exp | +0.000639 | **+3.12%** | [+0.000282, +0.001012] |

**Characterization:** The positive 30d result is **favorable evidence of temporal generalization** of the Validation-selected shorter window to this subsequent evaluation period. It does **not** establish that a 30-day window is universally optimal or that the advantage will persist in future periods. The paired bootstrap quantifies uncertainty **across evaluated users within the observed period**, not variability across independent future temporal periods. The Test split had already been used in M2b; new estimators were frozen before subsequent-round scoring; **no** model selection followed these Test results. Selection remains `recent_30d_pos`.

### G.4 Absolute recommendation performance

For primary `recent_30d_pos` on subsequent-round Test Rule B:

| Metric | Value |
|---|---:|
| NDCG@10 | 0.021113 |
| Precision@10 | 0.007369 |
| Recall@10 | 0.033058 |
| Catalog Coverage@10 | 0.000256 |
| Distinct items in Rule B Top-10 lists | **16** (of 62,396 catalog items) |

Relative lift over a baseline does not establish high absolute quality. Lists remain extremely head-concentrated. Nonzero score support (Final: 30d ~25.9% of catalog; Exp ~99.7%) is not recommendation coverage. Offline future-review recovery does not establish commercial value, purchase conversion, satisfaction, or online utility. The project demonstrates a rigorous empirical study and reproducible methodology—not validated commercial effectiveness.

### G.5 Aggregate demand estimation vs Top-K recommendation

`exp_decay_hl30d_pos` retains secondary status because of Validation volume association, near-full nonzero support, incremental maintainability, and July-2013 robustness—despite Test top-10 ranking ≈ `recent_90d_pos`. Better aggregate volume association and denser scores need not improve Top-K hit placement when serving uses a tiny head-dominated prefix of a global order.

---

## H. Conclusions and limitations

### Reasoning trace (central questions)

1. **Global temporal demand** was a strong predictor under Protocol v1; Recent Popularity dominated tested CF/hybrids on primary Test NDCG@10.
2. **Collaborative representations** nevertheless contained individual predictive information (permutation −67% NDCG; popularity-controlled within-user edges)—without incremental Top-K gains over strong popularity.
3. **Category-level modeling** showed interpretable individual interests (overlap excess; regularized log-prob gains; shuffle controls).
4. **Non-positive feedback** was informative about future category interests (+0.01508 nats in the verified L2 mixed-history comparison)—not shown to improve item ranking.
5. **Combining category affinity with temporal demand** (P4) changed lists slightly and showed weak aligned-vs-shuffled signal, but not operationally meaningful ranking lift.
6. **Oracle/allocation diagnostics** revealed ~81% of targets outside within-category Top-10 and large oracle headroom that largely requires novel categories and/or better within-category ordering.
7. **Contextual modeling** added category-level signal after user-active dates but insufficient item-level candidate recoverability under sparse one-user associations and fixed budgets.
8. **Shorter global demand windows** improved the primary ranking baseline on Validation and, for frozen `recent_30d_pos`, on subsequent-round Test (+3.12% paired vs preserved 90d).
9. Accumulated evidence and opportunity cost justify **stopping** the Electronics modeling program.

### Separated claim types

| Class | Content |
|---|---|
| Established | Points 1–8 above as empirical findings under the stated protocols; absolute performance remains low/concentrated; M2b and subsequent-round artifacts preserved |
| Plausible interpretations | Near-term review activity tracks shorter windows; Validation overstated some lifts; head-heavy Top-10 limits coverage regardless of score support |
| Unsupported | Inherent unsuitability of Electronics for personalization; causal dataset explanations of model rankings; absence of metadata leakage; online/commercial utility; zero impact of contextual boundary truncation |
| Not evaluated | BPR/LTR, residual CF, content/LLM features, session models, diversity-primary objectives, multi-objective serving (within Electronics). MovieLens is covered in a separate research track. |

Unevaluated alternatives are acknowledged without recommending further Electronics experiments.

---

## I. Engineering handoff

Descriptive only—**no serving changes** in this milestone. Model-selection manifest unchanged.

| Role | Model |
|---|---|
| Primary ranking | `recent_30d_pos` — positives in \([\mathrm{cutoff}-30\mathrm{d},\,\mathrm{cutoff})\); order \((-D_i,\,-\mathrm{hist\_pos}_i,\,i)\) |
| Secondary temporal | `exp_decay_hl30d_pos` — \(\sum 2^{-(\mathrm{cutoff}-t)/30}\) over positives; same tie-break |
| Rating prediction | User+Item Bias, λ=5 (M2b; not rerun) |
| Historical reference | `recent_90d_pos` (immutable M2b Test record) |

**Inputs:** history positives preceding cutoff; `hist_pos_count`; all-rating seen mask; Protocol cohorts.  
**Serving expectation:** global static order; per-user Top-K = first unseen items. Extremely low coverage; head-concentrated.  
**Incremental update:** rolling 30d window; exp-decay admits multiplicative time advance plus new-event adds.  
**Artifacts:** declaration, `subsequent_round_test_*.json`, `top20_*.npz`, `per_user_ndcg10.npz`, `demand_scores_final.npz`, `electronics_model_selection_manifest.json`.  
**Harness:** `src/evaluation/{snapshots,scoring,metrics,baselines}.py`; score helper `electronics_final_experimental_closure/scripts/lib.py:compute_final_demand_scores`.

MovieLens work is out of scope for this Electronics closure; it is documented separately under the MovieLens research track.

---

## Deliverables index

| Deliverable | Path |
|---|---|
| This report | `docs/research/electronics_final_closure.md` |
| Declaration (frozen) | `.../declarations/subsequent_round_evaluation_declaration.json` |
| Methodological verification | `.../results/methodological_verification.json` |
| Test results / preds | `.../results/subsequent_round_test_*.json`, `top20_*.npz`, `per_user_ndcg10.npz` |
| Model-selection manifest | `.../results/electronics_model_selection_manifest.json` |

### Most useful existing figures

1. `experiments/electronics/m2b/plots/m2b_ndcg10_validation_vs_test.png`  
2. `experiments/electronics/m2b/plots/m2b_paired_difference_vs_recent_popularity.png`  
3. `experiments/electronics/m2a_1/plots/fig1_exp_a_personalization_ablation.png`  
4. `experiments/electronics/electronics_reformulation/plots/fig2_stage_b_category_prediction.png`  
5. `experiments/electronics/electronics_reformulation/plots/fig3_stage_c_and_e_item_ranking.png`  
6. `experiments/electronics/electronics_demand_aware_personalization/plots/fig1_ranking_comparison.png`  
7. `experiments/electronics/electronics_category_to_item_headroom/plots/fig3_recall_curves_and_ceiling.png`  
8. `experiments/electronics/electronics_contextual_feasibility/plots/fig4_fixed_budget_recall.png`  

(Root README rewrite is deferred to a later documentation stage.)

---

