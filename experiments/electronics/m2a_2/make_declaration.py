"""Write the M2a.2 predeclared experimental design (once, before any training).

Usage: PYTHONPATH=. uv run python experiments/electronics/m2a_2/make_declaration.py
Creates experiments/electronics/m2a_2/design_declaration.json with exclusive creation and an embedded sha256.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/."
        )



REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from src.models.als_protocol import FAMILY_IMPLICIT, FIXED_ALS_SETTINGS, GLOBAL_SEED, SPARK_SETTINGS, AlsConfig  # noqa: E402

N_ORIGINAL = 10  # verified in experiments/electronics/m2a_2/results/preliminary_verification.json
OUT = REPO / "experiments/electronics/m2a_2/design_declaration.json"


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    bid = "M2A2_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    stage_a = []
    run = 0
    for alpha in (40.0, 120.0, 400.0):
        for reg in (1.0, 3.0):
            run += 1
            c = AlsConfig(FAMILY_IMPLICIT, 64, reg, alpha, max_iter=N_ORIGINAL, seed=GLOBAL_SEED)
            stage_a.append({"run": run, "config_id": c.config_id, "rank": 64, "alpha": alpha, "regParam": reg, "maxIter": N_ORIGINAL})
    body = {
        "milestone": "M2a.2",
        "benchmark_id": bid,
        "declared_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "snapshot": "data/processed/protocol_v1/snapshots/dev_train_to_val/ (Validation only; Final/Test never loaded)",
        "canonical_m2a_benchmark_id": "M2A_20261203T224805Z_6b8e6b22",
        "original_best_implicit_config": "als_implicit_r64_reg0.05_a40",
        "diagnostic_reference_id": "DIAG_M2A1_20261204",
        "N_original_maxIter": N_ORIGINAL,
        "N_original_evidence": "experiments/electronics/m2a_2/results/preliminary_verification.json (all 14 train manifests, 14 run manifests, Spark read-back, declaration file: maxIter = 10)",
        "unchanged_from_M2a": {
            "seed": GLOBAL_SEED,
            "feedback": "binary positives rating >= 4, constant weight 1.0, implicitPrefs=True, history only",
            "fixed_settings": FIXED_ALS_SETTINGS,
            "fixed_settings_note": "checkpointInterval=10 is inactive: no checkpoint directory is set, also for maxIter=30",
            "spark_settings": SPARK_SETTINGS,
            "factors": "unconstrained (nonnegative=False); no temporal weighting; unmodified Spark ALS-WR objective",
            "evaluation": "existing exact float32 batch-512 full-catalog engine; all-rating seen mask; Rule A generated once and Rule B derived; "
                          "Historical Popularity missing-factor fallback; Recent Popularity frozen lift reference; K in {5,10,20}",
            "canonical_baseline_summary_run": "20261203T222723Z_60db58f1",
        },
        "stage_a": {
            "count": len(stage_a),
            "configurations": stage_a,
            "selection_rule": "Stage A winner = max full-precision Rule B Validation NDCG@10 among runs 1-6 that are numerically valid AND "
                              "non-degenerate (criteria below); exact ties -> lower rank -> lower run number (predeclared order)",
        },
        "stage_b": {
            "count": 2,
            "run_7": "Stage A winner, ONLY maxIter changed to 30 (id suffix _it30)",
            "run_8": "Stage A winner, ONLY rank changed to 32, maxIter = N_original",
            "anchor_rule": "both use the same Stage A winner, recorded in stage_b_anchor.json before either Stage B run starts; "
                           "the anchor is never redefined after observing run 7 or 8",
            "skip_rule": "if no Stage A run is numerically valid and non-degenerate, Stage B is skipped and the failure reported",
        },
        "hard_cap_new_training_configurations": 8,
        "no_expansion": "no extra alpha/regParam/rank/seed/maxIter configurations; no retries with changed settings; failures are reported as failures",
        "numerical_validity": "training completed; Spark parameters read back equal the declaration; factors finite, unique ids, mapping/coverage checks; "
                              "Spark-prediction agreement; normal-equation check recorded; export round trip exact; float64 independent score check passes",
        "degeneracy_criteria": {
            "note": "predeclared thresholds; a configuration is degenerate if ANY holds. Originals (M2a.1 Exp. B): mean user norm 0.38-1.77, max item norm 0.66-1.68, "
                    "mean fitted positive score 0.11-0.30.",
            "D1_collapsed_norms": "max user-factor norm < 0.05 OR max item-factor norm < 0.05",
            "D2_positives_not_fitted": "mean fitted score on training positives < 0.02",
            "D3_effectively_constant_scores": "pooled std of scores on the fixed D and C_matched_D diagnostic pairs < 1e-5",
            "D4_excessive_ties": "> 1% of 1,000 seeded Rule B users (seed 42) have exactly equal float32 scores at the Top-10 boundary (rank 10 vs rank 11 among eligible items)",
            "meaningful": "non-degenerate AND Rule B NDCG@10 >= 10 x the Random reference NDCG@10 (7.5735e-5 -> >= 7.5735e-4)",
        },
        "material_improvement_rule": "best new configuration improves materially on the original ALS if Rule B NDCG@10 >= 1.05 x 0.012813747025 "
                                     "(>= +5% relative); only then is the shuffled-user-factor diagnostic (seed 42) repeated",
        "best_new_selection": "max Rule B NDCG@10 over all valid non-degenerate runs 1-8; ties -> lower rank -> lower run number",
        "diagnostics": {
            "reuse": "experiments/electronics/m2a_1/diag_lib.py definitions and fixed pair populations (A,B,C_matched_D,C_uniform,D,E,C_popmatch); "
                     "seeds 101,102,103 (+104 ANOVA, not repeated); factor-backed item set identical to the original models (asserted)",
            "per_config": ["objective decomposition (float64, Spark ALS-WR)", "positive MSE and mean fitted positive score", "unknown-pair mean squared score",
                           "L_reg and weighted user/item norm squares", "user/item norm summaries", "user- and item-side relative stationarity residuals",
                           "AUC training-positive vs unobserved (A vs C_matched_D)", "AUC Validation-positive vs unobserved (D vs C_matched_D)",
                           "within-user popularity-matched win rate (D vs C_popmatch); pooled AUC is a different statistic",
                           "AUC Validation-positive vs Validation-low-rating (D vs E)", "association of item mean score with historical and recent popularity",
                           "tie / constancy checks"],
            "raw_total_objectives_not_comparable_across_alpha_regParam": True,
            "convergence_comparison": "run 7 compared with its exact Stage A anchor (objective components, norms, residuals, ranking)",
        },
        "bootstrap": {"replicates": 2000, "seed": 20261205, "type": "paired user-level on per-user Rule B NDCG@10",
                      "comparisons": ["best new vs original ALS", "best new vs Recent Popularity"],
                      "status": "exploratory, post-selection; not confirmatory"},
        "shuffled_user_factor_diagnostic": {"seed": 42, "procedure": "within-bin derangement of Rule B user factors (diag_lib.permute_user_factors_within_bins)",
                                            "trigger": "material_improvement_rule"},
        "reporting": {"output_dir": "experiments/electronics/m2a_2/", "report": "docs/local/m2a_2_completion_report.md"},
        "git_head_at_declaration": git("rev-parse", "HEAD"),
        "git_status_porcelain_at_declaration": git("status", "--porcelain"),
        "constraints": "Validation only; no Final/Test; no representation/temporal/objective changes; no new dependencies; no automatic commits",
    }
    body["declaration_sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    with open(OUT, "x") as fh:
        json.dump(body, fh, indent=2)
        fh.write("\n")
    print(bid)
    print(json.dumps([s["config_id"] for s in stage_a], indent=1))
    print("declaration_sha256", body["declaration_sha256"])


if __name__ == "__main__":
    main()
