# Amazon Electronics — Contextual Recommendation Feasibility Study

**Namespace:** `experiments/electronics/electronics_contextual_feasibility/`  
**Snapshot:** `dev_train_to_val` (Train `< 2014-01-01` → Validation `2014-01-01` … `2014-04-01`)  
**Declaration SHA-256:** `a8e94ce46193794c3f997a48f708da50f3df3a389222e812c4883a6d7592a157`  
**Git checkpoint:** `99a2a3d76ec2019217b29ca8d6720c3e04090b9c` (clean working tree)  
**Nature:** Bounded feasibility diagnostics — not a production recommender  
**Metrics note:** Results are **not** directly comparable to Protocol v1 static Rule B NDCG@10.

---

## 1. Executive summary

This study asked whether **recent same-day review bags** provide a useful short-horizon (30-day) signal for previously unseen positive-review targets on Amazon Electronics.

| Question | Answer |
|---|---|
| 1. Sufficient contextual evaluation population? | **Yes.** Validation funnel yields **9,502** conditional ranking contexts (one per user). |
| 2. Do recent interactions predict subsequent positives? | **Weakly at category level; not usefully at item level.** Contextual category associations beat static/global category baselines overall, but **not** on novel target categories. |
| 3. Temporal item-to-item associations recoverable? | **Sparse.** 560,490 directional pairs; only **2.1%** supported by ≥2 distinct users. Variable-budget neighbor unions recover only **5.3%** macro target recall; **9.6%** of users have any retrievable target. |
| 4. Incremental utility over updated temporal popularity? | **No.** At Recall@100, combined graph+demand (**0.1135**) is below Exp-HL30 (**0.1167**) and RP30d (**0.1164**). Absolute gap vs strongest global: **−0.33 pp** (exploratory 95% CI **[−0.67, +0.02] pp**). |

**Decision: D — Close the contextual direction.**

The evaluation cohort is large enough, but item-association support and fixed-budget candidate retrieval do not improve on date-updated global demand. Category-contextual signal is a diagnostic finding only and does **not** authorize another item-ranking experiment (decision B not met: novel-category gains are absent). Do not proceed to a minimal contextual recommender, embeddings, sequential models, or further association heuristics.

MovieLens remains paused. Electronics Test was not opened.

![Horizon and cohort feasibility](../../../experiments/electronics/electronics_contextual_feasibility/plots/fig1_horizon_and_cohort.png)

---

## 2. Repository checkpoint and preservation verification

| Check | Result |
|---|---|
| Git revision at freeze | `99a2a3d76ec2019217b29ca8d6720c3e04090b9c` |
| Working tree | Clean at declaration and preservation verify |
| Preservation baseline | 604 protected files hashed |
| Post-experiment verification | **`all_preserved: true`** |
| Read guards | Active; Final/Test and MovieLens paths blocked (`guard_blocked_count = 0`) |
| Electronics Test | Not opened or scored |
| MovieLens | Untouched |
| Canonical protocol / prior results | Unmodified |

Local artifacts live only under `experiments/electronics/electronics_contextual_feasibility/` plus this report.

---

## 3. Frozen contextual task definition

Frozen **before** predictive Validation scoring in:

`experiments/electronics/electronics_contextual_feasibility/declarations/contextual_task_declaration.json`

**Prediction unit:** user–active-date \((u,t)\).  
**Context:** unordered same-day review bag (all ratings).  
**Targets:** \(R_u(t,30)\): products in \(I_{\mathrm{train}}\setminus H_u(t)\) with a positive review on a **subsequent** date within 30 calendar days.  
**Conditional ranking:** evaluate only contexts with ≥1 eligible target; build all valid contexts first; at most one Validation anchor per user (first full-horizon eligible date).  
**Associations:** Train-only, complete 30-day windows, frozen before Validation.  
**Demand at prediction time:** RP30d and Exp-HL30 updated through end of anchor date; associations frozen.  
**Candidate budgets:** \(K\in\{10,50,100\}\); primary diagnostic Recall@100.  
**Combined allocation (predeclared):** \(\lfloor K/2\rfloor\) graph slots, remainder (and shortfall) from global demand after dedup/mask.  
**Decision reference:** ≥1 pp absolute macro Recall@100 over strongest global demand with positive exploratory paired interval (portfolio convention).

Same-day reviews are **not** treated as ordered transitions; review dates are **not** purchase/browse times.

---

## 4. Horizon feasibility analysis (Stage A1)

Common Train anchors with complete **90-day** windows (\(n=839{,}622\) contexts; \(177{,}127\) users):

| Horizon | Any review | Positive review | Eligible positive target | Eligible targets | Multi-item bag share |
|---|---:|---:|---:|---:|---:|
| 7d | 9.0% | 7.6% | 7.6% | 105,230 | 22.0% |
| **30d** | **22.3%** | **19.2%** | **19.2%** | **320,065** | **22.0%** |
| 90d | 40.4% | 35.6% | 35.6% | 771,947 | 22.0% |

On the 30-day common-anchor slice, **~77.9%** of eligible targets fall outside the context bag’s categories (cross-category novelty). Same-context-category share of eligible targets is **22.1%**. Horizon was **not** selected by model performance; 30 days was predeclared.

---

## 5. Validation cohort selection funnel (Stage A2)

Selection depends only on user identity, active dates, partition bounds, and \(H=30\).

| Step | Count |
|---|---:|
| Users active during Validation | 64,954 |
| First eligible full-horizon anchors | 49,817 |
| Followed by any future review | 11,237 |
| Followed by a positive review | 9,798 |
| **≥1 eligible positive target (ranking cohort)** | **9,502** |

**Ranking cohort characterization (\(n=9{,}502\)):**

- Known Train users: **8,215**; newly observed in Validation: **1,287**
- Context products: 17,545 known / 396 unknown; **207** fully unsupported (all-unknown) contexts retained
- Eligible targets: **19,676** (9,616 unique); mean **2.07** per context
- Bag size: median 1, mean 1.89; **39.1%** multi-item
- Rating mix: 6,943 positive-only / 1,231 mixed / 1,328 non-positive-only
- Gap since previous activity (known users): median **113** days
- Target tiers (Train hist-pos): head 8,483 / mid-tail 5,258 / tail 5,935
- Novel vs historical categories: **10,120** target-category instances; vs context bag: **14,899**
- Mean candidate catalog after seen-mask: **~61,183** (of 61,195)

Population is **sufficient** for meaningful evaluation. Horizon and one-anchor-per-user rules were not relaxed to inflate results.

---

## 6. Contextual category signal (Stage B)

Train complete-window category associations (\(174{,}151\) contexts with targets; \(\kappa=50\) toward destination prior):

- Same-category mass share: **18.1%**
- Directional asymmetry exists but is consistent with co-trending categories / cycle drift — **not** interpreted as causal complementarity

**Validation category prediction (macro over ranking cohort):**

| Predictor | Log-prob | CatRecall@3 | CatNDCG@3 |
|---|---:|---:|---:|
| Recent global pos 30d | −3.093 | 0.430 | 0.373 |
| Static user (all ratings, κ=50) | −2.999 | 0.452 | 0.395 |
| Context bag only (κ=50) | −3.041 | 0.434 | 0.378 |
| **Contextual association** | **−2.944** | **0.475** | **0.425** |

![Contextual category prediction](../../../experiments/electronics/electronics_contextual_feasibility/plots/fig3_contextual_category_prediction.png)

**Novel vs familiar target categories (log-prob):**

| Predictor | Novel | Familiar |
|---|---:|---:|
| Recent global | **−3.590** | −2.611 |
| Static user | −3.730 | −2.284 |
| Context bag | −3.626 | −2.463 |
| Contextual association | −3.639 | **−2.240** |

Contextual associations help **familiar** categories more than direct bag recurrence or static profiles, but they do **not** improve novel-category prediction over the recent global prior. That blocks decision B (which requires material gains including previously unobserved categories).

---

## 7. Temporal item-association support (Stage C1)

| Statistic | Value |
|---|---:|
| Directional pairs | 560,490 |
| Support ≥1 / ≥2 / ≥5 / ≥10 users | 100% / **2.1%** / 0.07% / 0.008% |
| Source items with neighbors | 48,285 (**78.9%** catalog) |
| Interaction-weighted source coverage | 94.4% |
| Same-category pair share | **16.8%** (83.2% cross-category) |
| Median neighbors per source (all items) | 3 (mean 9.2; max 1,279) |

Distinct-user support is sparse: almost all edges are single-user anecdotes.

![Item-association support and coverage](../../../experiments/electronics/electronics_contextual_feasibility/plots/fig2_association_support_coverage.png)

---

## 8. Context coverage and variable-budget retrieval (Stages C2–C3)

**Ranking cohort coverage:**

| Quantity | Value |
|---|---:|
| Contexts with ≥1 source in association graph | 89.5% |
| Contexts with ≥1 masked neighbor | **89.4%** |
| Mean / median neighbor-set size | 145 / 37 |
| Users with ≥1 target in neighbor union | **9.6%** |
| Users with target via support≥2 edges | **2.8%** |
| Macro per-user recall (variable budget) | **0.053** |
| Same with support ≥2 edges only | **0.014** |

**Label:** variable-budget graph-neighbor retrieval — **not** Recall@K. Large unions still recover few targets.

---

## 9. Fixed-budget candidate retrieval (Stage D)

Methods compared on the **same** 9,502 contexts, identical masks/catalog/budgets:

| K | RP30d | Exp-HL30 | Graph | Combined | ItemKNN (optional reuse) |
|---:|---:|---:|---:|---:|---:|
| 10 | **0.0346** | 0.0346 | 0.0126 | 0.0331 | 0.0220 |
| 50 | **0.0795** | 0.0777 | 0.0267 | 0.0778 | 0.0447 |
| **100** | 0.1164 | **0.1167** | 0.0338 | 0.1135 | 0.0564 |

![Fixed-budget Recall@K](../../../experiments/electronics/electronics_contextual_feasibility/plots/fig4_fixed_budget_recall.png)

**Primary diagnostic (Recall@100):**

- Strongest global: **Exp-HL30 = 0.1167**
- Combined − strongest: **−0.00325** (exploratory paired 95% CI **[−0.00675, +0.00019]**)
- Predeclared +1 pp threshold: **not met**
- Graph alone recovers some targets missed by RP30d but loses more; net negative vs demand
- Optional Train ItemKNN neighbors (no retrain) also **underperform** RP30d at every K (Recall@100 gap **−0.060**, CI excludes zero)

Supported-context subgroup still does not overturn the overall negative incremental result (reported in machine-readable outputs; not used alone for claims).

![Gained/lost targets and incremental recall](../../../experiments/electronics/electronics_contextual_feasibility/plots/fig5_gained_lost_and_incremental.png)

---

## 10. Context ablations (Stage E)

Predeclared gate: run shuffled / earlier-context controls only if Stage D shows useful incremental retrieval.

| Gate element | Value |
|---|---|
| Threshold | +1 pp Recall@100 vs strongest global |
| Require positive exploratory CI | Yes |
| Observed combined − strongest | −0.33 pp |
| CI | [−0.67, +0.02] pp |
| **Gate passed** | **False** |

**E1 / E2 not executed.** Category-level alignment is already assessed in Stage B against static and bag baselines.

---

## 11. Numerical and temporal integrity checks

| Check | Status |
|---|---|
| Train association windows never enter Validation | Pass (last Train anchor ≤ cutoff − 30d) |
| Validation windows never enter Test | Pass (read guard; no Test paths) |
| Anchor selection independent of future targets | Pass (unit test + implementation) |
| Same-day not treated as directed transitions | Pass (synthetic test) |
| Targets strictly after prediction date | Pass |
| Demand uses no later interactions | Pass (cache vs independent recompute) |
| Candidate catalog fixed to \(I_{\mathrm{train}}\) | Pass |
| All reviewed items masked | Pass |
| Identical evaluation populations across methods | Pass |
| Fixed-budget sets deduplicated | Pass (unit test) |
| Unsupported contexts retained | Pass (207 in cohort inventory) |
| Canonical artifacts unchanged | Pass (`all_preserved`) |
| Pytest integrity suite | **10/10 passed** |

---

## 12. Runtime and resource usage

| Stage | Runtime | Peak RSS |
|---|---:|---:|
| A (horizon + cohort) | ~29 s | ~1.2 GB |
| B–D (associations + retrieval) | ~11 s | ~1.0 GB |
| E (gate only) | <1 s | — |
| Plots + tests | ~10 s | — |

Implementation remained local, sparse, and resource-conscious. No serving refactor.

---

## 13. Methodological limitations

- Retrospective 5-core selection; missing exposure/purchase/browse data.
- Review-submission dates ≠ purchase or consumption times; same-day order unknown.
- Ranking is conditional on future eligible positive activity (not return/purchase propensity).
- Fixed historical catalog; future-first-seen products excluded as targets.
- Multiple Train contexts from the same user are dependent; pair support uses distinct users.
- Association counts are sparse and popularity-confounded.
- Category metadata is retrospective (`L2_pooled`).
- Validation-based exploratory evaluation; intervals are individual and unadjusted.
- Task differs from Protocol v1 static recommendation — metrics must not be cross-compared as the same scoreboard.
- Observed \(i\rightarrow j\) links do **not** establish causal complementarity or purchase intent.
- Optional ItemKNN comparison uses general co-occurrence similarity, not a controlled temporal ablation of the same counting scheme.

---

## 14. Prioritized go/no-go recommendation

### Decision: **D — Close the contextual direction**

| Decision option | Status |
|---|---|
| A. Proceed to minimal contextual recommender | **Rejected** — no incremental Recall@100 over updated demand; graph coverage recovers few targets |
| B. Limited category-contextual direction | **Rejected** — category gains are mostly familiar-category; novel categories not improved vs recent global; prior headroom work already closed static category→item ranking |
| C. Retain as diagnostic finding only | Partially applicable for the category log-prob pattern, but insufficient to keep an open modeling track |
| **D. Close contextual direction** | **Selected** |

**At most one subsequent modeling note:** none authorized by this evidence. Do not respond to this negative result with embeddings, neural sequential models, new datasets, or further association-threshold searches.

Static category-affinity modeling remains closed. Global temporal demand remains the strongest practical item-ranking reference on the original task family. Contextual reformulation is **not** a promising next Electronics milestone under the declared criteria.

---

## Appendix — artifact index

| Path | Role |
|---|---|
| `declarations/contextual_task_declaration.json` | Frozen task / configs / decision rules |
| `results/preservation_baseline.json` / `preservation_verification.json` | Artifact integrity |
| `results/stage_a_horizon_cohort.json` | Horizon + funnel |
| `results/validation_ranking_cohort.parquet` | Ranking cohort table |
| `results/stage_bcd_results.json` | Category, associations, retrieval |
| `results/item_assoc_*.npz` / `category_assoc.npz` | Frozen Train associations |
| `results/stage_e_controls.json` | Gate + skip record |
| `scripts/test_integrity.py` | Synthetic + artifact checks |
| `plots/fig1`…`fig5` | Main figures |
