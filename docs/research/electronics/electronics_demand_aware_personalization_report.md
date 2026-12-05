# Amazon Electronics — Demand-Aware Personalization Benchmark

**Namespace:** `experiments/electronics/electronics_demand_aware_personalization/`  
**Canonical snapshot:** `dev_train_to_val` (cutoff 2014-01-01)  
**Declaration SHA-256:** `2c79c9e1996d889420d95054070d27e377af91f1dbe440231776f7c19047f047`  
**Git checkpoint at declaration:** `99a2a3d76ec2019217b29ca8d6720c3e04090b9c` (clean working tree)

---

## 1. Executive summary

This bounded milestone tested whether a **damped, regularized category-affinity** term provides incremental item-ranking value over the strong non-personalized temporal demand estimators identified in the prior reformulation study (`docs/research/electronics/electronics_reformulation_signal_discovery_report.md`).

**Primary result (Rule B Validation NDCG@10):**

| Model | NDCG@10 | vs `recent_30d` | vs matched demand |
|---|---:|---:|---:|
| **Recent Popularity 30d** (strongest global) | **0.025234** | — | — |
| **P4** (selected): RP30d + all-interaction profile, κ=50, β=0.25 | **0.025257** | **+0.000023 (+0.090%)** | +0.000023 |
| Exponential Decay HL30d | 0.024928 | −0.000306 | — |
| Recent Popularity 90d | 0.023815 | −0.001419 | — |

**Decision: B — Retain global temporal demand.**

The selected personalized configuration does **not** meet the predeclared +2% relative portfolio threshold (target ≈ 0.025739). Its exploratory paired 95% CI versus `recent_30d` **includes zero** (`[-0.000050, +0.000096]`). Damping successfully eliminates the catastrophic undamped Stage C failure mode (affinity max falls from ~133× at β=1 to ~3.4× at β=0.25), and shuffled-profile controls confirm a small authentic user-specific signal, but the item-ranking effect is negligible on the primary Validation window (~99.3% of Rule B users unchanged; net −5 retrieved targets@10). Historical Train-internal windows are **mixed**: personalization beats its matched demand in both, but loses to the window-strongest global estimator in July 2013.

MovieLens remains paused. Electronics Test was not accessed.

---

## 2. Repository checkpoint and preservation

| Check | Result |
|---|---|
| Git revision at freeze | `99a2a3d76ec2019217b29ca8d6720c3e04090b9c` |
| Working tree at freeze | Clean |
| Preservation baseline | 585 files hashed under `results/preservation_baseline.json` |
| Post-experiment verification | **`all_preserved: true`** (Electronics protocol/artifacts, reformulation results, MovieLens, `src/`, `tests/`) |
| Read guards | Active; Final/Test and MovieLens paths blocked |
| Electronics Test | Not opened or rescored |
| MovieLens | Untouched |
| Canonical protocol snapshots | Unmodified |

Local experimental artifacts live only under `experiments/electronics/electronics_demand_aware_personalization/` (plus this report). Historical robustness snapshots were written under that namespace’s `snapshots/`, not into `data/processed/protocol_v1/snapshots/`.

---

## 3. Frozen experimental declaration

Frozen **before** any new Validation ranking scores in:

`experiments/electronics/electronics_demand_aware_personalization/declarations/experimental_declaration.json`

**Invariants preserved:** global temporal cutoff; historical candidate catalog; all-rating seen-item masking; positive relevance (`rating >= 4`); Rule A/B semantics; exact full-catalog ranking; existing metrics; Rule B macro binary NDCG@10 as primary selection metric.

**Category partition:** existing `L2_pooled` (67 categories) from the reformulation study (`item_categories_dev.parquet` SHA-256 `16cb97d7…4c7c20`).

**Eight personalized configs (no post-hoc expansion):**

| ID | Demand | Profile | κ | β |
|---|---|---|---:|---:|
| P1 | recent_30d_pos | positive-only | 50 | 0.10 |
| P2 | recent_30d_pos | positive-only | 50 | 0.25 |
| P3 | recent_30d_pos | all interactions | 50 | 0.10 |
| P4 | recent_30d_pos | all interactions | 50 | 0.25 |
| P5 | exp_decay_hl30d_pos | positive-only | 50 | 0.10 |
| P6 | exp_decay_hl30d_pos | positive-only | 50 | 0.25 |
| P7 | exp_decay_hl30d_pos | all interactions | 50 | 0.10 |
| P8 | exp_decay_hl30d_pos | all interactions | 50 | 0.25 |

**Mandatory controls:** standalone `recent_30d_pos`, `exp_decay_hl30d_pos`, and `recent_90d_pos`.

**Selection rule:** maximize Rule B NDCG@10; ties → smaller β → config ID order.

**Decision threshold (operational, predeclared):** +2% relative over `recent_30d` ≈ NDCG@10 `0.025739`.

**Historical cutoffs (predeclared from Train volume only):** 2013-07-01 and 2013-10-01, each with a subsequent 90-day eval horizon entirely inside Train.

---

## 4. Mathematical formulation and edge-case handling

Let \(D_i\) be a non-negative temporal demand score from historical positives only. With category totals \(D_c=\sum_{i:c_i=c}D_i\) and \(D=\sum_i D_i\),

\[
p_0^{(D)}(c)=\frac{D_c}{D},\qquad
\hat P(c\mid u)=\frac{n_{uc}+\kappa p_0^{(D)}(c)}{n_u+\kappa},\qquad
A_{uc}=\frac{\hat P(c\mid u)}{p_0^{(D)}(c)},\qquad
s_{ui}=D_i\,A_{u,c_i}^{\beta}.
\]

κ = 50. The same demand estimator builds both \(D_i\) and \(p_0^{(D)}\).

**Scores are a ranking heuristic**, not calibrated purchase / positive-review probabilities or sales forecasts.

### Declared edge cases (inspected before Validation scoring)

| Case | Handling |
|---|---|
| \(D_c=0\) | All items in \(c\) have \(D_i=0\); set \(s_{ui}=0\) without evaluating \(A\) |
| Zero item demand | Score 0; no artificial ε demand in the primary formulation |
| Empty applicable profile / cold user | Recover standalone demand ranking |
| \(\beta=0\) | Reproduce standalone demand exactly (including secondary tie-break) |
| Tiny exp-decay scores | Kept as-is (min positive ≈ `3e-51`); finite throughout |
| Tie-break | \((-s_{ui},-\mathrm{hist\_pos}[i],\mathrm{item\_idx}[i])\) |
| Seen masking | All historical ratings excluded regardless of rating |

**No deviations** from the proposed formula were required.

**Note on Stage C:** \(\beta=1\) has the same functional form as Stage C up to the global constant \(D\) (ranking-equivalent). With a new demand estimator it does **not** reproduce Stage C’s numerical results. Category-lift amplification remains a **proposed explanation under investigation**, not an already established sole cause of Stage C’s behavior.

---

## 5. Numerical and invariance tests

All tests in `scripts/test_ranker.py` passed (10/10), plus full-cohort checks embedded in the benchmark:

1. **β=0 reproduces standalone demand** for `recent_30d` and `exp_decay_hl30d` on full Rule B — bit-exact Top-20 lists.
2. **Empty profiles / cold users** recover standalone rankings (toy + real cold cohort).
3. **β=1 + recent_90d** matches Stage C ranker on a deterministic sample of 150 Rule B users (Top-20 bit-exact).
4. **Categories** exhaustive and mutually exclusive (67 ids covering all 61,195 items).
5. **Seen-item masking / catalog preservation** enforced by the shared scoring path; personalization never drops candidates.
6. **Brute-force scorer agreement** on synthetic users and 25 real users (Top-10 exact).
7. **No NaN/Inf** in ranking extraction (`extract_topk` rejects non-finite scores other than \(-\infty\) masks).

**Edge-case inventory (canonical Validation history):**

- `recent_30d`: 70.8% zero-demand items; **0** zero-demand categories.
- `exp_decay_hl30d`: 0.59% zero-demand items; **0** zero-demand categories.
- Users with empty positive-only profiles: 3,296 / 183,414; empty all-interaction profiles: 0.
- Rule A zero-positive-history: 1,502; cold users: 5,261.

Standalone controls exactly reproduced Stage E reference Rule B NDCG@10 values.

---

## 6. Full eight-configuration ranking benchmark

Primary metric: Rule B macro binary NDCG@10. Full Precision/Recall/NDCG at K∈{5,10,20}, Catalog Coverage@10, Rule A, cold users, activity segments, and popularity tiers are stored in `results/benchmark_results.json`.

### Rule B headline table

| ID | Demand | Profile | β | NDCG@5 | **NDCG@10** | NDCG@20 | P@10 | R@10 | Cov@10 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| C_recent_30d | recent_30d | — | — | 0.021062 | **0.025234** | 0.029460 | 0.008247 | 0.037599 | 0.000261 |
| **P4** | recent_30d | all | 0.25 | 0.021138 | **0.025257** | 0.029550 | 0.008237 | 0.037569 | 0.000490 |
| P2 | recent_30d | pos | 0.25 | 0.021149 | 0.025246 | 0.029494 | 0.008232 | 0.037549 | 0.000490 |
| P3 | recent_30d | all | 0.10 | 0.021077 | 0.025234 | 0.029426 | 0.008243 | 0.037581 | 0.000294 |
| P1 | recent_30d | pos | 0.10 | 0.021076 | 0.025231 | 0.029414 | 0.008243 | 0.037568 | 0.000294 |
| C_exp_hl30d | exp_hl30d | — | — | 0.021027 | 0.024928 | 0.028725 | 0.008073 | 0.037149 | 0.000261 |
| P5 | exp_hl30d | pos | 0.10 | 0.021024 | 0.024880 | 0.028741 | 0.008051 | 0.036985 | 0.000310 |
| P7 | exp_hl30d | all | 0.10 | 0.021013 | 0.024877 | 0.028748 | 0.008047 | 0.036979 | 0.000310 |
| P8 | exp_hl30d | all | 0.25 | 0.021089 | 0.024869 | 0.028849 | 0.008029 | 0.036807 | 0.000441 |
| P6 | exp_hl30d | pos | 0.25 | 0.021109 | 0.024864 | 0.028814 | 0.008035 | 0.036856 | 0.000441 |
| C_recent_90d | recent_90d | — | — | 0.020086 | 0.023815 | 0.028348 | 0.007381 | 0.034482 | 0.000261 |

**Selected configuration: P4** (highest Rule B NDCG@10).

Cold users under P4 match standalone `recent_30d` exactly (NDCG@10 = 0.029866), as required.

![Figure 1: Ranking comparison](../../../experiments/electronics/electronics_demand_aware_personalization/plots/fig1_ranking_comparison.png)

---

## 7. Matched-baseline and strongest-baseline comparisons

All intervals: paired per-user bootstrap, 2,000 replicates, seed family from declaration; labeled **exploratory, individual, unadjusted** for configuration selection / multiplicity.

### 7.1 Incremental personalization (vs matched demand)

| ID | Matched demand | ΔNDCG@10 | 95% CI | Rel |
|---|---|---:|---|---:|
| P1 | recent_30d | −0.000003 | [−0.000032, +0.000024] | −0.01% |
| P2 | recent_30d | +0.000012 | [−0.000053, +0.000072] | +0.05% |
| P3 | recent_30d | +0.000000 | [−0.000025, +0.000025] | 0.00% |
| **P4** | recent_30d | **+0.000023** | **[−0.000050, +0.000094]** | **+0.09%** |
| P5 | exp_hl30d | −0.000048 | [−0.000090, −0.000006] | −0.19% |
| P6 | exp_hl30d | −0.000064 | [−0.000140, +0.000013] | −0.26% |
| P7 | exp_hl30d | −0.000051 | [−0.000097, −0.000012] | −0.20% |
| P8 | exp_hl30d | −0.000059 | [−0.000147, +0.000023] | −0.24% |

Personalization on top of `exp_decay_hl30d` is **harmful or null**. On `recent_30d`, lifts are tiny and CIs include zero except for light negative evidence on some exp-decay configs.

### 7.2 Overall vs strongest global (`recent_30d`) and vs RP90d

| ID | vs recent_30d Δ (CI) | vs RP90d Δ |
|---|---|---|
| **P4** | **+0.000023 [−0.000050, +0.000096]** | +0.001442 |
| P2 | +0.000012 [−0.000050, +0.000073] | +0.001431 |
| P3 | 0 | +0.001419 |
| P1 | −0.000003 | +0.001416 |
| P5–P8 | −0.00035 to −0.00037 (CIs below 0) | still above RP90d |

P4’s gain over RP90d is almost entirely inherited from the `recent_30d` demand upgrade (+5.96% in Stage E), not from personalization.

---

## 8. Positive-only versus all-interaction profiles

Direct paired comparisons (all − pos) for matched demand and β:

| Demand | β | ΔNDCG@10 (all − pos) | 95% CI |
|---|---:|---:|---|
| recent_30d | 0.10 | +0.000003 | [−0.000011, +0.000020] |
| recent_30d | 0.25 | +0.000010 | [−0.000030, +0.000051] |
| exp_hl30d | 0.10 | −0.000003 | [−0.000022, +0.000015] |
| exp_hl30d | 0.25 | +0.000005 | [−0.000044, +0.000056] |

All-interaction profiles are **not reliably superior** to positive-only for item ranking under this formulation, despite Stage B’s category-level evidence that non-positive reviews carry interest signal. That gap remains an open empirical question at the item level; this milestone does not resolve it beyond the declared grid.

---

## 9. Personalization ablation (selected P4)

Three shuffled realizations (seeds 101/202/303): permute normalized category profiles within activity strata; retain recipient \(n_u\); fractional diagnostic counts; true masks/targets/demand/κ/β unchanged. Singleton strata kept as identity (documented). Empty profiles stayed empty.

| Realization | Rule B NDCG@10 |
|---|---:|
| Original P4 | 0.025257 |
| Shuffle seed 101 | 0.025109 |
| Shuffle seed 202 | 0.025130 |
| Shuffle seed 303 | 0.025134 |
| Shuffle mean | 0.025124 |
| Standalone recent_30d | 0.025234 |

- Original − mean shuffle: **+0.000132**, CI `[+0.000061, +0.000207]` (above zero).
- Original − standalone: **+0.000023**, CI `[−0.000049, +0.000095]` (includes zero).

**Interpretation:** There is a small authentic alignment of user category profiles versus shuffled controls, but that signal does **not** establish incremental value over the non-personalized demand baseline. Gain over shuffled alone is **not** treated as sufficient evidence.

---

## 10. Affinity multiplier diagnostics

Damping works as intended.

| β | Median \(M\) | p95 | p99 | Max | Share \(M>2\) | Share \(M>5\) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 0.992 | 1.015 | 1.165 | 1.63 | 0% | 0% |
| **0.25** | **0.981** | **1.039** | **1.465** | **3.39** | **0.13%** | **0%** |
| 1.00 (undamped) | 0.926 | 1.166 | 4.61 | **132.6** | 2.5% | 0.92% |

On actual P4 Top-10 recommendation slots, multipliers stay mild (median 0.986, p99 1.21, max 2.29).

![Figure 2: Affinity distributions](../../../experiments/electronics/electronics_demand_aware_personalization/plots/fig2_affinity_distributions.png)

Damping removes the Stage C niche-amplification regime. The remaining failure mode is **not** runaway cross-category boosts; it is that lightly tilted rankings barely change which relevant items are retrieved.

---

## 11. Recommendation list changes and gained/lost hits

### vs matched `recent_30d` (Rule B Top-10)

| Statistic | Value |
|---|---:|
| Identical lists | 52.9% |
| Identical sets | 76.5% |
| Mean overlap / Jaccard | 0.976 / 0.957 |
| Top-1 agreement | 99.4% |
| Distinct items recommended | 30 (P4) vs 16 (baseline) |
| Category-share TV distance | 0.021 |

![Figure 3: Overlap and hits](../../../experiments/electronics/electronics_demand_aware_personalization/plots/fig3_overlap_and_hits.png)

### Gained / lost hits (P4 vs recent_30d)

| Quantity | Count |
|---|---:|
| Targets retrieved by both | 4,041 |
| Only P4 | 43 |
| Only standalone | 48 |
| **Net change** | **−5** |
| Users NDCG↑ / ↓ / = | 211 / 136 / 49,237 (0.43% / 0.27% / 99.3%) |
| Improvers via new hits / rank-only | 42 / 169 |

Gained hits are almost all **head** items in categories already present in the user’s profile (familiar share 100%). Lost hits are also mostly head items, often in categories **absent** from the profile (familiar share 8%). Mid-tail retrieval remains negligible (1 gained target; ~0.016% of slots).

![Figure 4: Activity and tiers](../../../experiments/electronics/electronics_demand_aware_personalization/plots/fig4_activity_and_tiers.png)

Activity-segment mean ΔNDCG@10 vs matched demand is small everywhere (largest at `20+`: +0.00039). Head-tier target recall slips slightly (0.16226 → 0.16202) while a tiny mid-tail slot share appears.

---

## 12. Category-to-item translation

Descriptive comparison of exclusive hits:

| | Gained by P4 (n=43) | Lost by P4 (n=48) |
|---|---:|---:|
| Median category size | 609 | 1,925 |
| Median category demand | 771 | 2,741 |
| Median within-category demand HHI | 0.033 | 0.012 |
| User familiar with category | 100% | 8% |

P4 tends to recover hits in **smaller, more concentrated, already-familiar** categories, while losing hits in **larger, flatter, unfamiliar** head categories. That pattern is consistent with mild affinity tilt helping within known niches but still failing to outrank the global head list often enough to raise macro NDCG. Remaining limitations look dominated by **weak within-category product discrimination under a demand-first score**, not by undamped cross-category aggression (already controlled by β).

No additional models were developed to address these limitations in this milestone.

---

## 13. Historical temporal robustness

Both predeclared cutoffs were **feasible** without new infrastructure: `build_snapshot` on Train-filtered frames, local snapshot dirs, L2 pooling rebuilt from pre-cutoff support only.

| Window | Rule B users | L2 cats | RP90d | RP30d | ExpHL30 | **P4** | P4 vs matched | P4 vs window-strongest |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 2013-07-01 | 37,368 | 70 | 0.017589 | 0.017612 | **0.018495** | 0.017814 | +0.000203 `[+0.000027,+0.000362]` | **−0.000681** vs ExpHL30 |
| 2013-10-01 | 42,647 | 70 | 0.022447 | **0.022950** | 0.022433 | **0.023356** | +0.000407 `[+0.000276,+0.000545]` | **+0.000407 (+1.77%)** vs RP30d |
| Canonical 2014-01-01 | 49,584 | 67 | 0.023815 | **0.025234** | 0.024928 | 0.025257 | +0.000023 (CI∋0) | +0.000023 (CI∋0) |

![Figure 5: Historical robustness](../../../experiments/electronics/electronics_demand_aware_personalization/plots/fig5_historical_robustness.png)

**Caveats:** These are retrospective robustness checks, not confirmatory holdouts. Intervals must not be pooled across windows. Retrospective catalog metadata remains a limitation even when interaction-derived statistics are cutoff-isolated. The July window shows that **December-specific RP30d advantage is not universal**—exponential decay can be stronger mid-year—while personalization’s incremental value is unstable across seasons and never clears the +2% portfolio bar on the canonical Validation window.

---

## 14. Runtime, memory, and tests

| Stage | Runtime | Peak RSS |
|---|---:|---:|
| Invariance tests (`pytest test_ranker.py`) | ~1.8 s | — |
| Primary benchmark (8 configs + controls + bootstraps) | 319.2 s | 3,587 MiB |
| Ablation + diagnostics | 39.7 s | 1,053 MiB |
| Historical robustness (2 snapshots + scoring) | 40.3 s | — |
| Plots | ~12 s | — |

Tests: **10/10 passed**. Guard blocked count: 0 on successful runs. Preservation verification: pass.

---

## 15. Methodological limitations

1. **Retrospective category metadata** is not proven leak-free; pooling uses pre-cutoff interaction support, but ASIN→category labels are archive-retrospective.
2. **Category-lift amplification** was a hypothesized Stage C failure mode; this milestone shows damping removes extreme multipliers, but that does not by itself imply personalization must help.
3. **Aggregate demand / volume correlations** from Stage E measure predictive association, not calibrated sales forecasting accuracy.
4. **Non-positive ratings** retain category-level interest signal (Stage B) but show no reliable item-ranking advantage here.
5. **Non-zero score support ≠ catalog coverage ≠ recommendation coverage** — e.g. exp-decay has ~99% non-zero support yet Top-10 recommendation coverage remains ~0.03% of catalog.
6. **Validation intervals are exploratory** and affected by selecting P4 among eight configs; they are individual and unadjusted for multiplicity.
7. Historical windows reuse the Validation-selected config without re-selection; category counts differ slightly (70 vs 67) due to cutoff-specific pooling.

---

## 16. Prioritized recommendation

### **B. Retain global temporal demand**

**Rationale against the predeclared decision criteria:**

1. **Fails +2% threshold:** P4 achieves only **+0.090%** relative over `recent_30d` (0.025257 vs 0.025234; threshold 0.025739).
2. **No reliable paired gain over strongest global baseline:** exploratory 95% CI includes zero.
3. **Matched-demand lift is negligible** and, for exp-decay bases, often negative.
4. **Shuffled controls** show a small authentic profile signal, but that signal does not translate into a useful ranking policy versus non-personalized demand.
5. **No major cohort collapse**, but also no meaningful cohort win; 99.3% of Rule B users unchanged.
6. **Historical consistency is weak:** helps in Oct 2013 (~+1.8% vs RP30d) but loses to ExpHL30 in Jul 2013 (~−3.7%).

**What this does *not* claim:** that all personalization is impossible; that category profiles are useless (Stage B still stands at category level); or that a different representation could not help. It claims only that **this declared damped demand-aware category-affinity formulation** does not deliver sufficient incremental Rule B ranking value under the frozen protocol.

**Option C is not recommended.** Failure to beat popularity under this specific, interpretable reformulation is not by itself strong evidence for a particular alternative mechanism. The clearest next modeling priority, if any, remains **global temporal demand** (e.g. choosing among RP30d vs ExpHL30 with seasonality awareness)—not another personalization grid.


---

## Artifact index

| Path | Role |
|---|---|
| `experiments/electronics/electronics_demand_aware_personalization/declarations/experimental_declaration.json` | Frozen declaration |
| `.../results/benchmark_results.json` | Full 8-config + control metrics & bootstraps |
| `.../results/ablation_diagnostics.json` | Shuffle ablation, affinities, hits, translation |
| `.../results/historical_robustness.json` | Jul/Oct 2013 robustness |
| `.../results/selected_recs.npz` / `control_recs_*.npz` | Reproducible Top-K lists |
| `.../results/preservation_*.json` | Artifact preservation |
| `.../scripts/` | Local experimental code + tests |
| `.../plots/fig1…fig5.png` | Five main figures |
| `.../snapshots/h_2013_*` | Local historical snapshots |

The original signal discovery report is preserved unchanged as an experimental record.
