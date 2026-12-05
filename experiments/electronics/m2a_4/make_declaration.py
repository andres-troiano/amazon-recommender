"""Write the M2a.4 experimental declaration BEFORE any pool, hybrid score or metric is computed.

  PYTHONPATH=. uv run python experiments/electronics/m2a_4/make_declaration.py

Exclusive creation. The embedded `declaration_sha256` is re-verified by the run script, which also refuses to run if
the declared sha256 of the model code (src/ and tests/) changed after the declaration.
"""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone

import numpy as np

import m2a4_lib as L
from src.evaluation.hybrid_benchmark import BETAS, CONTROL_BETA, new_benchmark_id
from src.evaluation.reporting import read_dataset_fingerprint, software_versions
from src.evaluation.snapshots import load_history_artifacts
from src.models.hybrid import DEFAULT_DEPTH

BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261207
SHUFFLE_SEED = 42


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=L.REPO, capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    h = load_history_artifacts(L.DEV_SNAPSHOT_DIR)
    refs = L.reference_ndcg10(L.load_refs())
    snap_manifest = json.loads((L.DEV_SNAPSHOT_DIR / "snapshot_manifest.json").read_text())
    ck = {}
    for rel, sha in L.M2A3_CHECKPOINT_SHA256.items():
        ck[rel] = {"recorded_sha256": sha, "current_sha256": L.sha256_file(L.REPO / rel),
                   "committed_in_head": subprocess.run(["git", "cat-file", "-e", f"HEAD:{rel}"], cwd=L.REPO).returncode == 0,
                   "unmodified_vs_head": subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=L.REPO).returncode == 0}
        ck[rel]["matches_recorded"] = ck[rel]["recorded_sha256"] == ck[rel]["current_sha256"]
    if not all(v["matches_recorded"] and v["committed_in_head"] and v["unmodified_vs_head"] for v in ck.values()):
        raise SystemExit(f"M2a.3 checkpoint verification failed: {ck}")
    decl = {
        "milestone": "M2a.4",
        "title": "Multi-source candidate generation and hybrid ranking",
        "benchmark_id": new_benchmark_id(),
        "declared_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "snapshot": "data/processed/protocol_v1/snapshots/dev_train_to_val/ (Validation only; Final/Test never loaded)",
        "mapping_version": h.mapping_version,
        "dataset_fingerprint_sha256": read_dataset_fingerprint(L.DEV_SNAPSHOT_DIR),
        "snapshot_manifest_sha256": L.sha256_file(L.DEV_SNAPSHOT_DIR / "snapshot_manifest.json"),
        "snapshot_counts": {"num_users": h.num_users, "num_items": h.num_items, "history_rows": int(h.seen_indices.size), "cutoff_unix": h.cutoff_unix,
                            "users_without_positive_history": int((h.user_hist_pos == 0).sum())},
        "provenance_at_declaration": {
            "git_head": git("rev-parse", "HEAD"), "git_head_subject": git("log", "-1", "--format=%s"), "git_status_porcelain": git("status", "--porcelain"),
            "git_dirty": bool(git("status", "--porcelain")),
            "m2a3_checkpoint": {"commit_contains_m2a3_code": True, "files": ck},
            "new_model_code_sha256": {rel: L.sha256_file(L.REPO / rel) for rel in L.NEW_CODE_FILES},
            "driver_scripts_sha256_at_declaration": {n: L.sha256_file(L.HERE / n) for n in L.SCRIPT_FILES if (L.HERE / n).exists()},
            "software": software_versions(), "platform": platform.platform(),
        },
        "references_full_precision_rule_b_ndcg_at_10": refs,
        "frozen_components": {
            "als": {"config_id": L.ALS_CONFIG, "benchmark_id": L.ALS_BENCHMARK, "maxIter": 10, "seed": 42, "factors_sha256": json.loads((L.REPO / "artifacts/protocol_v1/factors/dev_train_to_val" / L.ALS_BENCHMARK / L.ALS_CONFIG / "train_manifest.json").read_text())["artifact"]["factors_sha256"],
                    "retraining": "none"},
            "itemknn": {"config_id": L.KNN_CONFIG, "graph_config_id": L.KNN_GRAPH_CONFIG, "benchmark_id": L.KNN_BENCHMARK, "run_id": L.KNN_RUN_ID, "L": L.KNN_L, "gamma": L.KNN_GAMMA,
                        "half_life_days": L.KNN_HALF_LIFE, "graph_sha256": L.KNN_GRAPH_SHA256, "graph_fingerprint": L.KNN_GRAPH_FINGERPRINT, "retraining": "none"},
            "recent_popularity": "frozen history.recent_pop_order = (-recent_90d_pos_count, -hist_pos_count, canonical item idx), verified by verify_frozen_popularity",
            "historical_popularity": "frozen history.hist_pop_order",
        },
        "candidate_generation": {
            "depth": DEFAULT_DEPTH,
            "A_recent": "first 200 eligible unseen items of the frozen Recent Popularity order",
            "B_als": "first 200 eligible factor-backed unseen items by exact ALS dot product (float32 batched, tie -> canonical item index)",
            "C_itemknn": "first 200 eligible unseen items with strictly positive Temporal ItemKNN score (tie -> canonical item index)",
            "no_source_fallback": "B and C are native lists only; a short list stays short (no popularity fill)",
            "union": "deduplicated union (<= 600 items), stored per user in canonical item order, with source-membership bits",
            "seen_mask": "actual all-rating seen-item mask of the recipient throughout",
            "reuse": "pools and normalised signals are computed once and reused for every beta and for the control; no dense user-item matrix",
        },
        "common_scoring": {
            "signals": "frozen Recent Popularity order; actual ALS dot product; actual Temporal ItemKNN score (including candidates a model did not retrieve)",
            "rank_normalisation": "q = (M - r + 1) / M, one-based descending rank r, M = complete union size for all three signals",
            "recent": "exact frozen order restricted to the pool (strict total order)",
            "als": "factor-backed pool items ranked by descending dot product, average rank for exact ties, finite negative scores legitimate, factorless items q = 0",
            "itemknn": "pool items with strictly positive score ranked descending, average rank for exact ties, items without positive support q = 0",
            "exactness": "every q is a multiple of 1/(2M); pools store q2 = 2*M*q (integers) and the hybrid is ordered by the exact integer 2*(1000-t)*q2_recent + t*(q2_als+q2_knn), beta = t/1000",
            "final_tie_break": "canonical item index",
        },
        "hybrid_configurations": {
            "formula": "hybrid = (1 - beta) * q_recent + beta * q_cf ; q_cf = 0.5 * q_als + 0.5 * q_itemknn (fixed equal collaborative weights)",
            "betas": list(BETAS), "count": len(BETAS),
            "control": {"beta": CONTROL_BETA, "role": "correctness control, not a candidate model; must equal Recent Popularity on Rule B exactly"},
            "not_tuned": ["ALS vs ItemKNN weights", "candidate depths", "rank transformation", "popularity window"],
            "selection": "full-precision Rule B NDCG@10; exact ties -> lower beta -> declared order; if no hybrid beats Recent Popularity, Recent Popularity stays the provisional preferred ranker",
        },
        "fallback": {
            "no_positive_history": "Historical Popularity (Rule A only; Rule B has none)",
            "corrupted_artifacts": "positive-history users must have an ALS factor and an ItemKNN history, others must have neither; any inconsistency raises ModelValidationError",
            "pool_shortfall": "Historical Popularity fill over eligible not-yet-listed items, reported separately; padding only if fewer than K eligible items exist",
            "recommendation_depth": "Rule A Top-20 generated once; Rule B derived with select_cohort; cold users evaluated separately and checked against the stored Historical Popularity result",
        },
        "evaluation": {
            "cohorts": "Rule B primary (49,584 users), Rule A secondary, cold users separate; full historical catalog; common relevance sets; relevant items outside the pool stay in all denominators",
            "metrics": "P/R/NDCG@5/10/20, Catalog Coverage@10, activity segments, head/mid-tail/tail target recall and slot share, fallback diagnostics",
            "candidate_generation": ["candidates per source", "union size distribution", "pairwise overlap", "target-level micro recall per source and union (macro user recall reported separately)", "fraction of users with >= 1 relevant candidate",
                                     "unique relevant targets per source", "activity and item-tier splits", "size-matched Recent Popularity pool (diagnostic only)", "oracle NDCG@10 within the union with full-relevance IDCG"],
            "final_lists": ["source membership and overlap in the top-10", "relevance by exact membership pattern (no unique attribution of shared candidates)", "hits gained / lost versus Recent Popularity by tier"],
            "comparisons": ["Recent Popularity", "Historical Popularity", "preferred Implicit ALS", "preferred Temporal ItemKNN (stored runs, full precision)"],
        },
        "personalization_ablation": {
            "target": "provisionally selected hybrid; exactly one joint permutation, seed %d, Rule B users" % SHUFFLE_SEED,
            "operation": "same within-total-activity-bin derangement (SeedSequence(42).spawn per bin) for both components: recipient receives the donor's ALS factor AND the donor's positive ItemKNN history (items and timestamps)",
            "fixed": ["recipient identity", "recipient all-rating seen mask", "Recent Popularity order", "item factors", "ItemKNN graph", "candidate budget", "relevance targets", "beta and normalisation rules"],
            "regenerated": ["ALS candidate list", "ItemKNN candidate list", "union", "all collaborative scores and ranks"],
        },
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED, "unit": "Rule B users (paired per-user NDCG@10), percentile 95%",
            "predeclared": ["best hybrid vs Recent Popularity", "best hybrid vs shuffled hybrid"],
            "supplementary_exploratory": ["each of the three hybrids vs Recent Popularity (context for question 2)"],
            "status": "exploratory, post-selection Validation intervals; not confirmatory",
        },
        "measurements": ["candidate-generation time by source", "union and feature time", "hybrid reranking time", "evaluation time", "approximate peak RSS", "model artifact sizes",
                         "offline single-user path timing (batch size 1; not an online serving latency)"],
        "real_data_verification": {"independent_implementation": "naive per-user Python with exact Fractions and float64 dot products", "sampled_users_original": 300, "sampled_users_shuffled": 200, "seed": 42,
                                   "accept_difference_only_if": "the user has a floating-point near-tie in the float32 ALS or float64 sparse ItemKNN scores"},
        "hard_constraints": [
            "exactly three hybrid configurations plus the beta-zero control; exactly one joint permutation diagnostic",
            "no retraining or tuning of ALS or ItemKNN; no supervised learning-to-rank; no BPR / residual ALS; no new splits or feedback representations",
            "Validation only (dev_train_to_val); no Final/Test access or scoring; no dataset change; no serving refactor; no automatic commit",
            "no inner holdout; Validation remains the model-selection population",
        ],
    }
    decl["declaration_sha256"] = L.declaration_hash(decl)
    with open(L.DECLARATION, "x", encoding="utf-8") as fh:
        json.dump(decl, fh, indent=2)
        fh.write("\n")
    print(f"declared {decl['benchmark_id']} sha256={decl['declaration_sha256']}")


if __name__ == "__main__":
    main()
