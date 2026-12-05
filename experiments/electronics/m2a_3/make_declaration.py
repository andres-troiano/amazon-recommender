"""Write the M2a.3 design declaration BEFORE any ItemKNN graph is built or evaluated.

  PYTHONPATH=. uv run python experiments/electronics/m2a_3/make_declaration.py

Exclusive creation: the declaration can never be silently replaced. The embedded `declaration_sha256` is
re-verified by every later driver script.
"""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone

import numpy as np

from m2a3_lib import DECLARATION, DEV_SNAPSHOT_DIR, REPO, declaration_hash, load_refs, reference_ndcg10

from src.evaluation.itemknn_benchmark import (
    BOOTSTRAP_REPLICATES,
    GLOBAL_SEED,
    SHUFFLE_SEED,
    knn_config_id,
    new_benchmark_id,
    scipy_version,
)
from src.evaluation.reporting import software_versions
from src.evaluation.snapshots import load_history_artifacts
from src.models.itemknn import DEFAULT_MEMORY_BUDGET_BYTES, estimate_cooccurrence_size, load_positive_history

BOOTSTRAP_SEED = 20261206
STAGE_A = [(1, 50, 0.0), (2, 50, 10.0), (3, 200, 0.0), (4, 200, 10.0)]
HALF_LIVES = (90.0, 365.0)


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    h = load_history_artifacts(DEV_SNAPSHOT_DIR)
    ph = load_positive_history(h)
    est = estimate_cooccurrence_size(ph)
    refs = reference_ndcg10(load_refs())
    decl = {
        "milestone": "M2a.3",
        "title": "Neighborhood-based collaborative filtering and temporal ItemKNN",
        "benchmark_id": new_benchmark_id(),
        "declared_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "snapshot": "data/processed/protocol_v1/snapshots/dev_train_to_val/ (Validation only; Final/Test never loaded)",
        "mapping_version": h.mapping_version,
        "cutoff_unix": h.cutoff_unix,
        "provenance_at_declaration": {
            "git_head": git("rev-parse", "HEAD"),
            "git_status_porcelain": git("status", "--porcelain"),
            "software": {**software_versions(), "scipy": scipy_version()},
            "platform": platform.platform(),
        },
        "references_full_precision_rule_b_ndcg_at_10": refs,
        "seeds": {"global": GLOBAL_SEED, "shuffled_history": SHUFFLE_SEED, "bootstrap": BOOTSTRAP_SEED},
        "model": {
            "feedback": "binary positives, rating >= 4, history only; X = sparse binary user x item matrix, snapshot-aligned indices",
            "cooccurrence": "C = X.T @ X, exact int64 counts",
            "similarity": "s(i,j) = C_ij / sqrt(C_ii * C_jj) * C_ij / (C_ij + gamma); off-diagonal pairs with C_ij > 0 only",
            "neighbors": "top-L per source item by (similarity desc, canonical item idx asc); truncated graph is not symmetric",
            "orientation": "row = source item j (user's historical positive), column = neighbour i (candidate)",
            "score": "score(u,i) = sum_{j in positive_history(u)} w(u,j) * s(j -> i); w == 1 for conventional ItemKNN",
            "candidates": "unseen items (all-rating seen mask) with strictly positive collaborative score, ranked by (score desc, item idx asc)",
            "fallback": "Historical Popularity over eligible, not yet recommended items; users without positive history use Historical Popularity for all slots; pad only if fewer than K eligible items",
            "slot_sources": {
                "0": "collaborative",
                "1": "fallback: no positive history",
                "2": "fallback: fewer than K positive-score candidates",
                "-1": "padding",
            },
            "recommendation_depth": "Rule A Top-20 generated once; Rule B derived with select_cohort; cold users evaluated by reusing the Historical Popularity reference after verifying equivalence",
            "evaluation_contract": "unchanged: full historical catalog, all-rating seen mask, common relevance sets, Rule B primary, Rule A secondary",
        },
        "stage_a": {
            "count": len(STAGE_A),
            "configurations": [
                {"run": r, "config_id": knn_config_id(L, g), "max_neighbors": L, "shrinkage": g, "half_life_days": None}
                for r, L, g in STAGE_A
            ],
            "graph_reuse": "one Xt X product; one top-200 graph per shrinkage value; top-50 graph derived by truncation (prefix of the ranked rows)",
        },
        "stage_a_selection": {
            "metric": "full-precision Validation Rule B NDCG@10",
            "tie_rule": "exact tie -> lower neighbour count -> declared order (runs 1..4)",
            "anchor": "winner frozen in stage_b_anchor.json before any Stage B run; never redefined",
        },
        "stage_b": {
            "count": len(HALF_LIVES),
            "configurations": [
                {"run": 5 + i, "half_life_days": hl, "weight": "w(u,j) = 2 ** (-(cutoff - t_uj) / half_life), age and half-life in days"}
                for i, hl in enumerate(HALF_LIVES)
            ],
            "rule": "same exact similarity graph as the Stage A anchor (sha256 verified); only the aggregation of the user's history changes",
            "cutoff": "history cutoff of the snapshot (2014-01-01T00:00:00Z); timestamps strictly earlier",
            "not_done": "no temporal weighting inside co-occurrences, no other half-lives or decay functions, no evaluation-period interactions",
        },
        "hard_cap": {"conventional": 4, "temporal": 2, "total_configurations": 6, "shuffled_history_diagnostics": 1},
        "personalization_diagnostic": {
            "model": "best ItemKNN configuration over all six (max Rule B NDCG@10, same tie rule)",
            "seed": SHUFFLE_SEED,
            "operation": "complete positive histories (items and, if temporal, timestamps) permuted among Rule B users within total-activity bins; per-bin deterministic derangement (SeedSequence(42).spawn per bin), zero fixed points",
            "kept_fixed": ["recipient identity", "recipient all-rating seen mask", "item similarity graph", "candidate universe", "evaluation targets", "fallback policy"],
            "interpretation": "diagnostic of user-history alignment, not a formal permutation test",
        },
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "unit": "Rule B users (paired per-user NDCG@10), percentile 95% interval",
            "predeclared_comparisons": [
                "best ItemKNN vs Recent Popularity",
                "best ItemKNN vs preferred Implicit ALS",
                "best ItemKNN vs shuffled-history control",
            ],
            "supplementary_exploratory": ["each temporal variant vs its exact conventional anchor"],
            "status": "exploratory, post-selection Validation comparisons; not confirmatory Test evidence",
        },
        "supplementary_analyses_of_existing_outputs": {
            "note": "no extra model is trained; computed for the best configuration only; used for the M2a.4 recommendation",
            "complementarity_k10": "per-user hit overlap of best ItemKNN vs Recent Popularity and vs preferred ALS (Rule B, K=10): union recall, users won/lost",
            "collaborative_retrieval_depth": "target recall of the first N collaborative-only candidates (N in 10, 20, 50, 100, 200; no fallback) vs the first N Recent / Historical Popularity items, over unseen items",
        },
        "diagnostics": [
            "P/R/NDCG@5/10/20, Catalog Coverage@10, activity segments (total historical count), head/mid-tail/tail target recall and slot share, cohort support",
            "products with >= 1 retained neighbour, neighbour-count distribution, co-occurrence support distribution, graph sparsity and memory",
            "positive-score unseen candidates per user before fallback; fraction without candidates; fraction with fewer than K",
            "collaborative / fallback slots at K=5,10,20; share of retrieved targets from collaborative vs fallback slots",
            "candidate-generation target recall (complete relevance sets), users with >= 1 relevant candidate, by activity segment and item tier",
        ],
        "size_estimate_before_computation": {**est, "memory_budget_bytes": DEFAULT_MEMORY_BUDGET_BYTES, "decision": "full sparse product is feasible within budget; no blockwise multiplication or pruning of C is used"},
        "constraints": [
            "exactly 4 conventional + 2 temporal configurations; one shuffled-history diagnostic",
            "Validation only; no Final/Test access or scoring",
            "no further ALS tuning; no other similarity families; no other L / gamma / half-life values or decay functions",
            "no hybrid reranking, BPR, residual ALS or neural models; no dataset changes; no serving refactor; no automatic commits",
        ],
    }
    decl["declaration_sha256"] = declaration_hash(decl)
    with open(DECLARATION, "x", encoding="utf-8") as fh:
        json.dump(decl, fh, indent=2, sort_keys=False)
        fh.write("\n")
    print(f"declared {decl['benchmark_id']} sha256={decl['declaration_sha256']}")
    print(json.dumps(decl["size_estimate_before_computation"], indent=1))


if __name__ == "__main__":
    main()
