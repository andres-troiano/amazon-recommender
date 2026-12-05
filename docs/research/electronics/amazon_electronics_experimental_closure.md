# Amazon Electronics: experimental closure note

> **Historical report.** Earlier Electronics experimental closure (Recent Popularity 90d era; pre-reformulation). This document preserves the scientific record of a completed milestone. Some model selections or protocol interpretations were later superseded; see the Electronics and MovieLens final closures for the current consolidated conclusions.


Internal. Closes the Amazon Electronics benchmark (Protocol v1) after M2b (`docs/research/electronics/m2b_completion_report.md`, benchmark `M2B_20261204T061340Z_f00e2aba`, checkpoint commit `9013e7d3b032801ca929dfa77736f3bf024b8259`).

## Model selected before Test (and confirmed on Test)

- **Ranker: Recent Popularity (90-day window).** Held-out Test, Rule B, NDCG@10 0.020475 (95% bootstrap interval 0.019684 to 0.021276).
- **Rating predictor: Regularized User + Item Bias (lambda=5).** Held-out Test clipped RMSE 1.0926 (Global Mean 1.1701; raw Explicit ALS 1.3869).
- The choice was fixed from Validation, hashed in a declaration before any Test metric was computed, and was not changed afterwards.

## What was demonstrated

- On this dataset, a recent-window popularity list is a strong baseline that no tested personalised or hybrid model beat on Rule B NDCG@10, on either Validation or held-out Test.
- Its advantage over all-time popularity is robust in direction (+26.8% on Test, interval +23.2% to +30.7%), but its size changed between windows (+62.2% on Validation).
- Implicit ALS, temporal ItemKNN and the Hybrid (beta=0.10) are below Recent Popularity on Test Rule B NDCG@10, with paired intervals that exclude zero (-37.9%, -35.2%, -6.8%). On Test Rule B NDCG@20, the frozen hybrid is marginally higher than Recent Popularity (0.024296 vs 0.024231, with higher P@20 and R@20; on Rule A Test NDCG@20 it is 0.024214 vs 0.024272).
- Temporal ItemKNN is the one model with meaningful mid-tail and tail retrieval (mid-tail recall 0.0155, tail 0.0043, about 80% catalog coverage at 10), a property the popularity lists cannot have.
- A user-and-item bias model beats Global Mean (-6.6% RMSE) and the raw Explicit ALS (which is worse than Global Mean on both splits).
- The model ranking is largely stable between the two windows (Spearman 0.93; top three identical).
- The evaluation pipeline is verifiable: the harness reproduced all stored Validation results exactly before Test, the final refit used only the history component, and numerical checks, the beta-zero control and cohort-alignment checks all passed.

## What was not demonstrated

- That personalisation cannot help on this data. Only the tested families and configurations were evaluated, with a limited hyperparameter search, under observed top-10 recommendation and hit distributions that are strongly head-concentrated (e.g., all top-10 hits from Recent Popularity and the hybrid occur on head items, with zero mid-tail or tail hits from Recent Popularity).
- Any effect in production or online (no online, causal or user-experience claim).
- That the differences between Validation and Test come from temporal drift. They coincide with a different window length (90 against about 114 days), season, history size and activity mix; no analysis isolated drift.
- Generalisation to other categories, datasets or time periods; the results come from one catalogue and one pair of temporal splits.
- Simultaneous significance across all comparisons (the reported intervals are individual and unadjusted).

## Hypotheses investigated

- Collaborative filtering (Explicit and Implicit ALS) improves on popularity for users with history: not supported.
- A time-decayed item-neighbourhood model captures newer behaviour and tail items: supported for tail retrieval, not for accuracy.
- A rank-fused hybrid of popularity, ALS and ItemKNN improves on its strongest source: not supported on the primary Rule B NDCG@10 metric (below Recent Popularity on both Validation and Test NDCG@10; Test Rule B NDCG@20 is marginally higher at 0.024296 vs 0.024231).
- Rating models beat Global Mean: supported for the bias model, not for raw Explicit ALS.
- Activity segments explain where personalisation helps: the segment pattern is stable in direction; no segment showed a significant advantage over Recent Popularity.

## Unresolved explanations

- Why Recent Popularity's NDCG@10 fell 14% on Test while its target-level recall@10 and head-tier recall held (the drop sits in position-sensitive quality).
- Why ItemKNN improved by 24% from Validation to Test while Implicit ALS did not move.
- Why the Validation tie between the hybrid and Recent Popularity among heavier users did not reproduce.
- Why raw Explicit ALS ranks at the level of Random and rates worse than Global Mean.
- The relative contributions of window length, season, catalog growth and selection noise.

## Deferred extensions

- BPR, residual ALS, learning-to-rank, further hybrids and hyperparameter searches (closed by decision).
- A second dataset (MovieLens) and any cross-dataset comparison.
- A serving refactor and online experimentation.
- A tail-discovery or diversity objective evaluated on its own terms.
- Publication of the portfolio plots (`experiments/electronics/m2b/plots/`), which should be checked first for suitability. Raw data and user-level records stay unpublished.
