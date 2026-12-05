# Learning Preferences vs. Predicting Interactions: An Empirical Study of Recommender Systems

**Central question:** When does learning individual preferences translate into better recommendations?

This repository documents an empirical applied-ML investigation of recommendation objectives and personalization on two complementary **explicit-feedback** datasets: **Amazon Electronics (5-core)** and **MovieLens 1M**. The work compares non-personalized demand baselines with collaborative filtering, feedback representations, and inference-time personalization controls under a shared temporal evaluation protocol.

Experimental research is **complete**. Selected ranking configurations are frozen and documented. Engineering integration and serving of those policies are **deferred**.

Detailed scientific reports: [`docs/research/`](docs/research/README.md) · Reproducibility: [`docs/reproducibility.md`](docs/reproducibility.md) · Datasets: [`data/README.md`](data/README.md)

---

## Principal findings

| Dataset / evaluation | RP90 NDCG@10 | Selected ranking policy | Selected NDCG@10 | Relative lift |
|---|---:|---|---:|---:|
| Electronics, subsequent-round Test | ≈0.020475 | Recent Popularity 30d | ≈0.021113 | +3.12% |
| MovieLens, primary full Test | ≈0.2118 | Signed ALS + shrinkage (γ=0.25) | ≈0.2379 | +12.3% |
| MovieLens, matched 28-day Test | ≈0.1102 | Signed ALS + shrinkage (γ=0.25) | ≈0.1212 | +9.9% |

Values are macro user-level Rule B NDCG@10 from the frozen public aggregates. Relative lifts are versus Recent Popularity 90d (RP90) on the same evaluation population. Absolute NDCG levels differ sharply across datasets and are **not** comparable measures of commercial utility; Electronics recommendations remain highly concentrated and absolute NDCG is low.

### Evaluation context

- **Electronics:** subsequent-round Test comparisons **reuse** a previously evaluated Test split and are exploratory relative to Validation selection of Recent Popularity 30d (unadjusted paired intervals).
- **MovieLens:** model selection was **frozen before** held-out Test scoring. Contrasts such as S1-G025 vs RP90 were **predeclared**. The full Test and matched 28-day windows are **nested and dependent**. Reported paired bootstrap intervals are **unadjusted**.

On MovieLens primary Test, S1-G025 versus RP90 NDCG@10 has paired Δ ≈ +0.0261 with 95% CI [+0.0204, +0.0320] (n=1,158). On the matched 28-day horizon, Δ ≈ +0.0110 with CI [+0.0042, +0.0181] (n=504). A CI that includes zero does **not** imply equivalence.

---

## Datasets

| | Amazon Electronics 5-core | MovieLens 1M |
|---|---:|---:|
| Users | 192,403 | 6,040 |
| Rated items | 63,001 | 3,706 |
| Interactions | 1,689,188 | 1,000,209 |
| Interaction density | ≈0.0139% | ≈4.47% |
| Ratings ≥ 4 (positive share) | ≈80.3% | ≈57.5% |
| Timestamps | Daily UTC (review time) | Second-level (rating publication) |

Densities are interactions / (users × rated items). Electronics is a large, sparse product-review graph with strong recent-popularity structure. MovieLens 1M is denser, with explicit 1–5 ratings and bursty user activity; GroupLens metadata lists ~3,900 movies, of which **3,706** appear in ratings. Cross-dataset differences are **not** attributed causally to sparsity alone.

Acquisition, citations, and redistribution notes: [`data/README.md`](data/README.md).

---

## Evaluation methodology

Both domains use a **global temporal split** and snapshot-isolated history. The **historical candidate catalog** is the set of items observed in history before the snapshot cutoff. Ranking is **exact full-catalog** over that catalog, with **all-rating seen-item masking**: every historically rated item (any star rating) is excluded from a user’s recommendation list. Relevance for ranking is **positive** feedback (rating ≥ 4).

Primary ranking comparisons use **Rule B**:

1. the user is in the historical user set and has ≥1 eligible future positive target in the evaluation window (`|R_u| ≥ 1`); and
2. the user has ≥1 historical rating ≥ 4.

(Rule A is condition 1 alone.) Metrics are **macro** user-level NDCG@10 (also Recall/Precision at K∈{5,10,20}). Uncertainty for principal contrasts uses **paired user bootstrap**.

**Validation** selects configurations; **Test** evaluates frozen choices. Protocols: [`docs/research/evaluation_protocol.md`](docs/research/evaluation_protocol.md) · [`docs/research/movielens_1m_protocol_addendum.md`](docs/research/movielens_1m_protocol_addendum.md).

MovieLens reports three tasks:

1. **Task A** — future-positive full-catalog ranking (primary NDCG@10).
2. **Task B** — conditional preference discrimination among **observed** rated items: positives = ratings 4–5, negatives = 1–2, neutrals (3) excluded (preference AUC).
3. **Task C** — numerical rating prediction (RMSE/MAE).

Task B is conditional on items the user rated; it is **not** an unbiased estimate of preferences over the unobserved catalog.

---

## Electronics findings

Recent Popularity is a strong full-catalog baseline. Collaborative factors nonetheless contain **individual predictive information**: within-activity-bin user-factor permutation on Validation Rule B dropped ALS NDCG@10 by about **67.2%** (0.012814 → shuffled mean ≈0.00420 over seeds 42/43/44), yet personalized ALS still underperformed Recent Popularity on the primary metric.

<p align="center">
  <img src="experiments/electronics/m2a_1/plots/fig1_exp_a_personalization_ablation.png" width="720" alt="Electronics personalization ablation on Validation Rule B"/><br/>
  <em>Figure 1. Electronics Validation: Recent Popularity leads full-catalog ranking; ALS beats a within-bin factor shuffle but not popularity (M2a.1).</em>
</p>

A subsequent research round studied category-interest signals and demand-aware personalization. The best tested demand-aware personalized ranker improved only about **+0.09%** Validation NDCG@10 over Recent Popularity 30d, with a paired CI including zero and near-identical Top-10 lists—detectable affinity without a promotion-worthy ranking gain. Headroom diagnostics show why category interests are hard to convert into item hits: about **80.9%** of eligible targets lie **outside** the demand-based Top-10 of their own category. Future-informed category-allocation oracles in those plots are **diagnostic ceilings**, not deployable models.

<p align="center">
  <img src="experiments/electronics/electronics_category_to_item_headroom/plots/fig3_recall_curves_and_ceiling.png" width="640" alt="Electronics category-to-item recall ceilings"/><br/>
  <em>Figure 2. Electronics structural headroom: deployable global demand vs category-allocation ceilings and unrestricted oracles (Recent 30d setting).</em>
</p>

**Selected ranking policy:** Recent Popularity **30d** (Validation). On the subsequent-round Test (reused split), Rule B NDCG@10 ≈ **0.021113** vs ≈ **0.020475** for preserved RP90. Final RP30 lists used only **16** distinct recommended items over a historical catalog of **62,396** items—illustrating extreme concentration. This does **not** imply personalization is inherently impossible on Electronics; it records that, under the evaluated protocol, a short-horizon popularity ranker remained the justified selection.

Distinguish the original **M2b** collaborative-filtering Final/Test benchmark from this subsequent round. Full narrative: [`docs/research/electronics_final_closure.md`](docs/research/electronics_final_closure.md).

---

## MovieLens findings

On Validation, Recent Popularity 90d initially led ranking while Binary Implicit ALS was competitive on recall/coverage and showed clear personalization under factor permutation. That motivated two complementary changes:

1. **Signed implicit feedback** — encode positives as `+1`, negatives as `−1`, omit neutrals. In Spark implicit ALS-WR, negatives raise confidence on a **zero** preference target; they are **not** −1 regression targets.
2. **Inference-time personalization shrinkage** on Signed ALS factors, without refitting:

$$
s_{ui}(\gamma)=\bar{x}^{\top} y_i + \gamma\,(x_u-\bar{x})^{\top} y_i
$$

- **γ = 0** — shared latent score ordering (every user scored with \(\bar{x}\)) **before** user-specific seen-item masking.
- **γ = 1** — original personalized Signed ALS score.
- Intermediate γ attenuates individual deviations; γ is **not** a “percent of personalized ranking information.”
- **γ = 0.25** was the **best tested** Validation setting on the discrete grid {0, 0.25, 0.5, 0.75, 1}, not a continuous global optimum.

<p align="center">
  <img src="experiments/movielens/movielens_personalization_shrinkage/plots/fig1_ndcg_vs_gamma.png" width="560" alt="MovieLens Validation NDCG versus shrinkage gamma"/><br/>
  <em>Figure 3. MovieLens Validation: NDCG@10 vs γ for Signed ALS shrinkage; peak at γ=0.25 (S1-G025).</em>
</p>

Primary full-Test Rule B NDCG@10 progression:

| Model | NDCG@10 |
|---|---:|
| B0 (Binary ALS) | ≈0.2051 |
| RP90 | ≈0.2118 |
| S1 (Signed ALS) | ≈0.2205 |
| **S1-G025** | **≈0.2379** |

Matched 28-day Test: S1-G025 ≈ **0.1212** vs RP90 ≈ **0.1102**.

<p align="center">
  <img src="experiments/movielens/movielens_final_evaluation/plots/fig1_ndcg_horizons.png" width="640" alt="MovieLens NDCG across Validation and Test horizons"/><br/>
  <em>Figure 4. MovieLens ranking across Validation, full Test, and nested 28-day Test (Rule B).</em>
</p>

Ranking, conditional preference, and rating prediction diverge. On full Test (common preference cohort / warm rating pairs):

| Model | NDCG@10 | Preference AUC | RMSE |
|---|---:|---:|---:|
| RP90 | ≈0.2118 | ≈0.690 | — |
| S1-G025 | ≈0.2379 | ≈0.733 | — |
| **E0** (bias only) | ≈0.0692 | ≈0.773 | ≈0.919 |
| **E2** (bias + explicit residual ALS) | ≈0.0668 | ≈0.778 | ≈0.916 |

**E0** is bias-only; **E2** adds explicit residual factorization. Both excel at conditional preference/rating tasks while remaining weak full-catalog rankers.

<p align="center">
  <img src="experiments/movielens/movielens_final_evaluation/plots/fig6_ndcg_vs_auc.png" width="560" alt="MovieLens full Test NDCG versus preference AUC"/><br/>
  <em>Figure 5. MovieLens full Test: ranking NDCG@10 vs conditional preference AUC; E0/E2 separate from the ranking cluster led by G025.</em>
</p>

Full narrative: [`docs/research/movielens_final_closure.md`](docs/research/movielens_final_closure.md).

---

## Main scientific conclusions

1. Learning individual preference information and optimizing full-catalog recommendation quality are **related but distinct** objectives.
2. Global demand and item-level structure can dominate ranking, especially in sparse product settings.
3. The useful degree of personalization is **empirical** and task-dependent (MovieLens: partial shrinkage beat both γ=0 and γ=1 on Validation NDCG among tested settings).
4. Negative-feedback representation (Signed ALS) and shrinkage improved ranking under the evaluated MovieLens protocol.
5. Model selection should follow predeclared evidence rather than assuming more complex models are preferable.

Conclusions are **dataset- and protocol-bound**.

---

## Implementation

Tracked library code under `src/` includes protocol data preparation and snapshots; popularity and bias baselines; Spark ALS export with NumPy batched exact scoring and seen-item masking; ItemKNN/hybrid experiments; MovieLens feedback encodings, preference AUC, and shrinkage scoring; metrics and paired bootstrap helpers; MLflow logging; isolation safeguards; and the `tests/` regression suite.

Legacy CLI surfaces (`etl`, `train_als`, `serve_api`, `deploy`) and `src/serving/` are earlier portfolio scaffolding. They are **not** integrations of the final selected Electronics or MovieLens ranking policies.

---

## Repository structure

```text
amazon-recommender/
├── src/                      # Protocol ETL, models, evaluation, legacy serving
├── tests/                    # Core regression suite
├── experiments/
│   ├── electronics/          # Public Electronics experiment namespaces
│   └── movielens/            # Public MovieLens experiment namespaces
├── docs/
│   ├── research/             # Scientific reports and navigation
│   └── reproducibility.md
├── data/                     # Local raw/processed data (gitignored contents)
├── artifacts/                # Generated factors/runs (gitignored)
├── notebooks/                # Exploratory notebooks (not primary evidence)
└── pyproject.toml
```

Navigation: [`docs/research/README.md`](docs/research/README.md) · [`experiments/electronics/README.md`](experiments/electronics/README.md) · [`experiments/movielens/README.md`](experiments/movielens/README.md)

Early tracked ALS grid PNGs under `docs/results_grid_round*.png` and the legacy `docs/pipeline.svg` diagram are **pre-Protocol / scaffolding** artifacts, not comparable to the temporal full-catalog evaluation.

---

## Setup and reproducibility

**Environment:** Python 3.11 (`.python-version`); `uv sync`. PySpark jobs need Java 17/21 (`JAVA_HOME`) or Docker.

```bash
uv sync
uv run pytest -q                    # core suite under tests/ (independent of optional experiment artifacts)
uv run python src/pipeline.py --help
```

Safe MovieLens unit tests and per-namespace experiment tests: [`docs/reproducibility.md`](docs/reproducibility.md).  
Dataset placement: [`data/README.md`](data/README.md).

Operational limits (artifact prerequisites, fail-closed overwrite protection, unverified fresh reproduction) are documented there rather than repeated here.

---

## Project status

| Status | Detail |
|---|---|
| Experimental research | Complete for Electronics and MovieLens 1M |
| Selected ranking policies | Electronics: Recent Popularity 30d · MovieLens: S1-G025 |
| Public materials | Source, tests, experiment scripts, aggregate results, figures, scientific reports |
| Fresh reproduction | Not fully verified; some runners need retained artifacts |
| Serving / integration | Deferred |
| Commercial utility | Not established |

**Experimental research complete. Public scientific documentation and research assets organized. Engineering integration and serving deferred.**

Internal archives under `docs/local/` remain private.
