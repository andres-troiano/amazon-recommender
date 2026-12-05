# Amazon Electronics — Category-to-Item Predictive Headroom Analysis

**Namespace:** `experiments/electronics/electronics_category_to_item_headroom/`  
**Snapshot:** `dev_train_to_val` (cutoff 2014-01-01)  
**Primary population:** Rule B (49,584 users; 109,884 eligible positive targets)  
**Taxonomy:** frozen `L2_pooled` (67 categories)  
**Demand estimators:** Recent Popularity 30d (primary); Exponential Decay HL30d (secondary)  
**Nature:** oracle and structural diagnostics — **not** model development

---

## 1. Executive summary

Under any score of the form \(s_{ui}=D_i A_{u,c_i}^{\beta}\), within-category item order is fixed by demand. This milestone quantifies how much that restriction costs.

**Primary finding (Recent Popularity 30d, Rule B, K=10):**

| Quantity | Value |
|---|---|
| Targets already in global Top-10 (Group 1) | **3.7%** |
| Missed globally but within-category Top-10 (Group 2) | **15.4%** |
| Outside within-category Top-10 (Group 3) | **81.0%** |
| Median global demand rank | 2,649 |
| Median within-category demand rank | **121** |
| Exact category-allocation Recall@10 ceiling | **0.185** |
| Standalone demand Recall@10 | 0.038 |
| **ORACLE** perfect category-membership NDCG@10 | **0.092** (vs 0.025 demand) |
| **ORACLE** perfect category-frequency NDCG@10 | **0.107** |
| Familiar-only membership oracle NDCG@10 | 0.042 |
| P4 (prior selected personalized model) NDCG@10 | 0.025257 |

Perfect future category knowledge would substantially improve ranking relative to standalone demand. That headroom is **not** practically accessible from historical category profiles: P4 is essentially unchanged vs demand, and restricting the membership oracle to historically observed categories collapses most of the oracle gain. Independently, **four-fifths of eligible targets remain unreachable at K=10 under any policy that preserves within-category demand order**, especially in large, low-concentration categories and mid/tail popularity items.

**Prioritized recommendation:** treat the damped category-affinity family as closed; retain the strongest global temporal demand estimators; do **not** open another category-allocation or shrinkage grid. Meaningful further gains would require better **within-category item discrimination**, but prior collaborative-filtering models already underperformed temporal demand, and this milestone authorizes no new item-level features. Absent a new credible item signal, close the Electronics ranking investigation on this task (decision **B**, operationalized as **D**).

All Stage B results below are deliberately **future-informed oracle diagnostics**.

---

## 2. Repository checkpoint and preservation verification

| Field | Value |
|---|---|
| Git revision | `99a2a3d76ec2019217b29ca8d6720c3e04090b9c` |
| Working tree (tracked) | clean at declaration and verification |
| Declaration SHA-256 | `4dba45ee29b027a5e88f06ab94488641e6bea6f6216f178e6217fa8afe30881b` |
| Protected files hashed | 597 |
| Preservation verification | **all_preserved = true** |

Protected inventory includes Protocol v1 data/artifacts, reformulation and demand-aware personalization results/declarations/reports, MovieLens pilot artifacts, and `src/` / `tests/`. Electronics Test and MovieLens paths were blocked by a read guard (`guard_blocked_count = 0`).

Machine-readable outputs live only under:

`experiments/electronics/electronics_category_to_item_headroom/`

---

## 3. Frozen diagnostic definitions

Frozen in `declarations/diagnostic_declaration.json` before scoring:

- Canonical Validation snapshot `dev_train_to_val`; global cutoff; historical catalog; all-rating seen-item masking; relevance `rating >= 4`.
- Rule B primary; Rule A / Test / MovieLens untouched.
- `L2_pooled` only (67 categories); no new granularities.
- Demand estimators: `recent_30d_pos`, `exp_decay_hl30d_pos` only.
- No training, no P4 retuning, no hyperparameter search.
- Oracle policies explicitly labeled future-informed; not selection criteria for deployable models.
- Stage C maximizes **hit count** (Recall), not NDCG; optimistic NDCG relaxation reported separately.
- Tie-break for demand rankings: `(-D_i, -hist_pos_count, item_idx)`.

P4 reference (not re-tuned): `recent_30d_pos` + `all_interactions`, κ=50, β=0.25.

---

## 4. Global versus within-category target rank distributions

Ranks are one-based after the user’s true historical seen-item mask. Within-category rank equals the target’s position in the global demand ranking filtered to its category.

### Recent Popularity 30d (primary)

| Statistic | Global rank \(r_g\) | Within-category rank \(r_c\) |
|---|---|---|
| Median | 2,649 | **121** |
| Mean | 10,284 | 664 |
| p90 | 34,793 | 2,142 |
| p99 | 60,586 | 6,608 |
| Max | 61,193 | 7,320 |

**Target-weighted fraction with rank ≤ K:**

| K | Global | Within-category |
|---|---|---|
| 5 | 0.0254 | 0.1345 |
| 10 | 0.0372 | 0.1910 |
| 20 | 0.0523 | 0.2618 |
| 50 | 0.0839 | 0.3738 |
| 100 | 0.1221 | 0.4737 |

User-macro fraction with \(r_g\le 10\) equals standalone demand Recall@10 (0.0376), as required. User-macro within-category fraction at K=10 is 0.1907 (target-weighted 0.1910).

### Exponential Decay HL30d

Nearly identical structure: Group 3 share 80.6% at K=10; median \(r_c\) = 112. Better demand estimation alone does **not** materially relieve the within-category bottleneck.

![Figure 1](../../../experiments/electronics/electronics_category_to_item_headroom/plots/fig1_rank_distributions.png)

---

## 5. Target-level feasibility decomposition

Mutually exclusive groups at budget K:

1. **Group 1** — \(r_g\le K\): already retrieved by standalone demand Top-K.  
2. **Group 2** — \(r_c\le K < r_g\): individually recoverable by allocating enough slots to the target’s category.  
3. **Group 3** — \(r_c > K\): unreachable under any within-category-demand-preserving policy at budget K.

### Recent 30d

| | K=10 | K=20 |
|---|---|---|
| Group 1 | 4,089 (3.7%) | 5,750 (5.2%) |
| Group 2 | 16,897 (15.4%) | 23,023 (21.0%) |
| Group 3 | **88,898 (81.0%)** | **81,111 (73.8%)** |
| Conserved | yes | yes |

Group 2 is **individual** feasibility only. Multiple categories compete for the same K slots; Stage C measures simultaneous attainability.

**Group 2 familiarity:** only 24.5% of Group-2 targets lie in historically observed categories; **75.5% are novel** relative to the user’s historical profile. Future-informed category recoverability therefore concentrates on categories history does not mark.

![Figure 2](../../../experiments/electronics/electronics_category_to_item_headroom/plots/fig2_feasibility_decomposition.png)

### Verifications (Recent 30d)

- \(r_c \le r_g\) for all targets: **pass**
- Rank-derived Top-10 / Top-20 hits exactly reproduce standalone demand lists: **pass**
- Eligible catalog sizes match cohort `num_unseen_candidates`: **pass**
- Group counts conserve all 109,884 targets: **pass**

---

## 6. Perfect category membership oracle (B1) — future-informed

**Policy:** restrict candidates to categories present among the user’s Validation targets \(C_u^*\); rank by the original global demand order; fill any shortfall from non-oracle demand items (cannot add relevant hits because all \(R_u\) categories are in \(C_u^*\)).

**Warning:** uses future Validation labels. Not a deployable model.

### Recent 30d vs baselines (Rule B)

| Model | P@10 | R@10 | NDCG@10 | Coverage@10 |
|---|---|---|---|---|
| Recent Popularity 30d | 0.00825 | 0.0376 | 0.02523 | 0.00026 |
| P4 (stored) | 0.00824 | 0.0376 | 0.02526 | 0.00049 |
| **ORACLE B1 membership** | **0.02394** | **0.1416** | **0.09246** | 0.0123 |
| ORACLE B1 familiar-only (\(C_u^*\cap C_{\mathrm{hist}}\)) | 0.01200 | 0.0632 | 0.04250 | 0.0120 |

Absolute NDCG@10 lift vs demand: **+0.0672** (+266% relative). Vs P4: essentially the same large gap.

Exclusive relevant hits @10 vs demand: **+7,782 exclusive / 4,089 shared / 0 lost**.

Shortfall (restricted pool &lt; K before fill): 187 / 49,584 users (0.38%).

Familiar-only oracle retains less than half of the full membership-oracle NDCG, confirming that much oracle gain requires correctly selecting **novel** future categories.

### Exp HL30d

ORACLE B1 NDCG@10 = 0.0930 vs demand 0.0249 — same qualitative conclusion.

---

## 7. Perfect category frequency oracle (B2) — future-informed

**Score:** \(s_{ui}=q_u^*(c_i)\,D_i/D_{c_i}\) with \(q_u^*\) the empirical future target-category distribution; candidate pool restricted to oracle categories; no ε-demand; within-category demand order preserved.

**Warning:** future-informed diagnostic; answers how the hierarchical formulation would behave if category-distribution estimation error were removed — **not** a mathematical upper bound.

### Recent 30d

| K | P | R | NDCG |
|---|---|---|---|
| 5 | 0.0414 | 0.1115 | 0.0903 |
| 10 | 0.0299 | 0.1599 | **0.1073** |
| 20 | 0.0210 | 0.2222 | 0.1256 |

NDCG@10 vs demand: **+0.0821** (+325% relative). Exclusive hits @10 vs demand: +11,069 exclusive / 3,760 shared / 329 lost (frequency reordering can displace a few globally strong hits).

Zero-demand items: 43,334; zero-demand categories: 0. Users needing fill beyond positive-demand oracle pool: 2,680.

B2 exceeds B1 because it allocates slots using the true future category **frequencies**, not mere membership — still far below an unrestricted item oracle.

---

## 8. Optimal category-allocation recall ceiling

Exact DP over per-category hit curves \(h_{uc}(k)=\sum_{i\in R_u\cap c}\mathbf{1}[r_c(u,i)\le k]\), maximizing total hits subject to \(\sum_c k_c\le K\).

Verified against exhaustive enumeration on synthetic cases (10/10 unit tests). Required inequalities hold for all Rule B users and K∈{5,10,20,50,100}:  
`global hits ≤ H* ≤ individual feasibility`, `H* ≤ unrestricted`, `oracle hits ≤ H*`.

### Recent 30d macro Recall@K

| K | Demand | ORACLE B1 | ORACLE B2 | **Allocation ceiling H\*** | Individual feasibility | Unrestricted item oracle |
|---|---|---|---|---|---|---|
| 5 | 0.0260 | 0.0979 | 0.1115 | **0.1304** | 0.1342 | 0.982 |
| 10 | 0.0376 | 0.1416 | 0.1599 | **0.1853** | 0.1907 | 0.998 |
| 20 | 0.0514 | 0.1992 | 0.2222 | **0.2550** | 0.2623 | 1.000 |
| 50 | 0.0826 | 0.2969 | 0.3233 | **0.3643** | 0.3748 | 1.000 |
| 100 | 0.1219 | 0.3877 | 0.4164 | **0.4630** | 0.4761 | 1.000 |

At K=10: mean max hits 0.397; **32.8%** of users can retrieve ≥1 target under optimal allocation; only **10.0%** can retrieve all their targets. Ceiling − demand macro Recall@10 = **+0.148**. Ceiling − B1 = +0.044; ceiling − B2 = +0.025.

**Optimistic NDCG relaxation** (place \(H_u^*(10)\) hits in the first positions): mean ≤ 0.215. This is **not** an exact NDCG ceiling under within-category constraints.

![Figure 3](../../../experiments/electronics/electronics_category_to_item_headroom/plots/fig3_recall_curves_and_ceiling.png)

Exp HL30d ceilings are nearly identical (Recall@10 ceiling 0.188).

---

## 9. Candidate-budget sensitivity

| K | Demand R@K | B1 oracle R@K | Allocation ceiling | Unrestricted |
|---|---|---|---|---|
| 10 | 0.038 | 0.142 | 0.185 | 0.998 |
| 20 | 0.051 | 0.199 | 0.255 | 1.000 |
| 50 | 0.083 | 0.297 | 0.364 | 1.000 |
| 100 | 0.122 | 0.388 | 0.463 | 1.000 |

Larger budgets help, but even at K=100 the within-category-preserving ceiling recovers fewer than half of relevant targets. A two-stage retrieval architecture would still need strong within-category discrimination among retrieved candidates; this milestone does not implement retrieval or reranking.

---

## 10. Category, activity, and popularity-tier diagnostics

### By category size (Recent 30d, K=10)

| Size tercile | Targets | Group 3 | Median \(r_c\) | \(r_c\le 10\) |
|---|---|---|---|---|
| Small | 3,634 | 49.1% | 10 | 50.9% |
| Medium | 13,310 | 55.9% | 15 | 44.1% |
| **Large** | **92,940** | **85.7%** | **186** | **14.3%** |

Large categories dominate the target mass and the within-category failure mode.

### By popularity tier

| Tier | Targets | Group 3 | Median \(r_c\) |
|---|---|---|---|
| Head | 25,201 | 42.7% | 7 |
| Mid-tail | 46,926 | 87.1% | 104 |
| Tail | 37,757 | **98.6%** | **766** |

### By within-category demand concentration (HHI)

| Concentration | Targets | Group 3 | Median \(r_c\) |
|---|---|---|---|
| Low | 93,042 | 85.8% | 186 |
| Mid | 10,454 | 62.6% | 20 |
| High | 6,388 | 39.2% | 5 |

### By historical activity

Group 3 share is stable (~80–83%) across activity bins; the bottleneck is not confined to sparse users.

ORACLE B1 membership NDCG@10 by activity (future-informed): 1–2: 0.085; 3–4: 0.095; 5–9: 0.098; 10–19: 0.088; 20+: 0.076 — oracle lift is broad-based, not limited to a single activity segment.

### By category familiarity

| | Targets | Group 3 | Median \(r_c\) |
|---|---|---|---|
| Familiar category | 43,452 | 87.0% | 216 |
| Novel category | 66,432 | 76.9% | 81 |

Familiar categories are **harder** within-category (larger / more competitive), while novel-category targets contribute most of Group 2’s allocation opportunity.

![Figure 4](../../../experiments/electronics/electronics_category_to_item_headroom/plots/fig4_bottlenecks_by_category_size.png)

---

## 11. Numerical verification and tests

| Check | Result |
|---|---|
| Allocation DP vs exhaustive (30 random + structured cases) | pass (`test_allocation.py`, 10 tests) |
| \(r_c\le r_g\); Top-K reproduction; eligibility; group conservation | pass |
| Ceiling inequalities for all users × K | pass |
| Preservation of prior artifacts after run | pass |

---

## 12. Runtime and resource usage

| Item | Value |
|---|---|
| Total diagnostics runtime | ~150 s |
| Peak RSS | ~1.1 GiB |
| Stage A / demand | ~2 s |
| Stage B oracles / demand | ~27–31 s |
| Stage C ceilings / demand | ~43 s |
| Read-guard blocks | 0 |

Implementation stayed local under the diagnostic namespace; reused demand-aware loaders, `demand_item_order`, and Protocol evaluators; no new production dependencies.

---

## 13. Methodological limitations

1. Oracles use Validation target categories/frequencies — upper-diagnostic only; not achievable performance.  
2. B1/B2 are not mathematical upper bounds on all category-based policies; Stage C is the exact Recall upper bound among policies preserving within-category demand order.  
3. Optimistic NDCG relaxation may be unattainable under ordering constraints.  
4. Individual Group-2 counts overstate simultaneous recoverability.  
5. When oracle pools are shorter than K, lists are filled with non-oracle demand items so Protocol validation (full \(|C_u|\)) holds; fill cannot create Rule B hits.  
6. No claim that content features, CF, or LTR would recover Group-3 targets — only that demand-within-category order cannot.  
7. Historical category predictability was measured in prior milestones; this study does not re-tune profiles.

---

## 14. Prioritized recommendation for the next decision

### Mapping to the decision framework

| Outcome | Evidence |
|---|---|
| **A. Substantial category-allocation headroom** | Partially: oracles and H* lift Recall/NDCG a lot **under perfect future category knowledge**. |
| **Practical accessibility of A** | **Weak.** P4 ≈ demand; familiar-only oracle ≪ full B1; 75% of Group 2 is novel-category. Historical profiles do not unlock the oracle headroom. |
| **B. Limited within-category headroom** | **Dominant.** 81% Group 3 at K=10; median \(r_c\)=121; H* Recall@10 only 0.185 vs unrestricted ~1.0; large/low-HHI/mid-tail categories drive the failure. |
| **C. Retrieval-budget headroom** | Partial only: ceiling reaches 0.46 at K=100, still leaving most targets out; would still need item discrimination. |
| **D. No actionable direction under current info** | **Operational conclusion**, given exhausted category-affinity family and prior CF underperformance vs temporal demand. |

### Recommendation (priority order)

1. **Close** further development of damped / hierarchical category-affinity personalization for this Electronics ranking task. Do not run another κ/β/shrinkage grid.  
2. **Retain** strongest global temporal demand estimators (Recent Popularity 30d; Exp HL30d as secondary) as the reference ranking policies.  
3. **Do not** interpret oracle NDCG (~0.09–0.11) as achievable with better category estimation from history; the familiar-only gap and prior Stage B overlap results argue otherwise.  
4. **If** a later project introduces a genuinely new within-category signal (not re-tuning CF that already lost to demand), re-evaluate against the Stage C ceiling and Group-3 mass — that is the structural target. This milestone does not authorize that work.  
5. **Separately** consider whether a contextual or different task formulation is more appropriate; do not implement it here.  
6. MovieLens remains paused; Electronics Test remains closed.

**Bottom line:** the structural restriction of demand-ordered items within categories — not merely imperfect category prediction — is the binding constraint for most targets. Category-only personalization is sufficiently explored; without a new item-level information source, further ranking work on this Electronics setup is not justified by the evidence.

---

## Artifact index

| Path | Contents |
|---|---|
| `experiments/electronics/electronics_category_to_item_headroom/declarations/diagnostic_declaration.json` | Frozen definitions |
| `.../results/headroom_results.json` | Full Stage A–D machine-readable results |
| `.../results/target_ranks_recent30.npz` | Per-target \(r_g\), \(r_c\) |
| `.../results/oracle_recs_recent30.npz` | Oracle / demand Top-20 lists (diagnostic) |
| `.../results/preservation_*.json` | Artifact integrity |
| `.../plots/fig1_*.png` … `fig4_*.png` | Four main figures |
| `.../scripts/` | Reproducible diagnostics + DP tests |
