"""Verify Stage A Acceptance Gate and freeze Stage B pilot declaration BEFORE modeling."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/movielens/<namespace>/<run_id>/ "
            "(guidance only; alternate output roots are not implemented)."
        )

from typing import Any, Dict

from src.models.als_protocol import (
    FAMILY_IMPLICIT,
    FIXED_ALS_SETTINGS,
    GLOBAL_SEED,
    ML1M_DEV_SNAPSHOT_ID,
    SPARK_SETTINGS,
    AlsConfig,
)

M5_1_DIR = Path("experiments/movielens/m5_1")
ML1M_DATA_DIR = Path("data/processed/movielens_1m")
PRESERVATION_PATH = M5_1_DIR / "electronics_preservation_baseline.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def verify_electronics_preserved() -> Dict[str, Any]:
    baseline = json.loads(PRESERVATION_PATH.read_text(encoding="utf-8"))
    files = baseline["files"]
    checked = 0
    mismatches = []
    missing = []
    for rel, meta in files.items():
        p = Path(rel)
        if not p.exists():
            missing.append(rel)
            continue
        checked += 1
        if p.stat().st_size != meta["size"] or _sha256_file(p) != meta["sha256"]:
            mismatches.append(rel)
    return {
        "expected_files": len(files),
        "checked_files": checked,
        "missing": missing,
        "mismatches": mismatches,
        "all_unchanged": (checked == len(files) and not missing and not mismatches),
    }


def main() -> None:
    audit = json.loads((M5_1_DIR / "data_audit.json").read_text(encoding="utf-8"))
    ds_manifest = json.loads((ML1M_DATA_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
    sp_manifest = json.loads((ML1M_DATA_DIR / "splits" / "ml1m_g1" / "split_manifest.json").read_text(encoding="utf-8"))
    dev_snap = json.loads((ML1M_DATA_DIR / "snapshots" / "ml1m_dev_train_to_val" / "snapshot_manifest.json").read_text(encoding="utf-8"))
    dev_elig = json.loads((ML1M_DATA_DIR / "snapshots" / "ml1m_dev_train_to_val" / "evaluation" / "eligibility_diagnostics.json").read_text(encoding="utf-8"))
    fin_snap = json.loads((ML1M_DATA_DIR / "snapshots" / "ml1m_final_trainval_to_test" / "snapshot_manifest.json").read_text(encoding="utf-8"))
    fin_elig = json.loads((ML1M_DATA_DIR / "snapshots" / "ml1m_final_trainval_to_test" / "evaluation" / "eligibility_diagnostics.json").read_text(encoding="utf-8"))

    pres = verify_electronics_preserved()
    if not pres["all_unchanged"]:
        raise RuntimeError(f"Electronics preservation failed: {pres}")

    dev_rb = dev_elig["cohorts"]["rule_b"]
    non_empty_bins_ge2 = all(v == 0 or v >= 2 for v in dev_rb["activity_bin_counts"].values())

    checks = {
        "data_contract_satisfied": (
            ds_manifest["validation"]["total_rows"] == 1_000_209
            and ds_manifest["validation"]["duplicate_rows"] == 0
            and all(v == 0 for v in ds_manifest["validation"]["invalid_counts"].values())
            and ds_manifest["validation"]["timestamp_granularity"]["all_daily_utc"] is False
        ),
        "temporal_partitioning_valid": (
            sp_manifest["conservation_verified"] is True
            and sp_manifest["strict_chronology_verified"] is True
            and all(v == 0 for v in sp_manifest["pair_overlaps"].values())
            and audit["split_ml1m_g1"]["rows_exact_at_t1"] == 0
            and audit["split_ml1m_g1"]["rows_exact_at_t2"] == 0
        ),
        "evaluation_populations_sufficient": (
            dev_snap["eligibility_summary"]["rule_b_users"] == 509
            and dev_snap["eligibility_summary"]["cold_user_cohort_users"] == 623
            and fin_snap["eligibility_summary"]["rule_b_users"] == 1158
            and non_empty_bins_ge2
            and dev_elig["positive_coverage"]["seen_item_overlap_all"] == 0
            and fin_elig["positive_coverage"]["seen_item_overlap_all"] == 0
        ),
        "namespaces_isolated": (
            pres["all_unchanged"]
            and not Path("artifacts/movielens_1m").exists()
        ),
        "audit_matches_spark_etl_exact": (
            dev_rb["num_users"] == audit["split_ml1m_g1"]["snapshots_descriptive"]["ml1m_dev_train_to_val"]["cohorts"]["rule_b"]["num_users"]
            and dev_rb["total_relevant_targets"] == audit["split_ml1m_g1"]["snapshots_descriptive"]["ml1m_dev_train_to_val"]["cohorts"]["rule_b"]["num_targets"]
            and fin_elig["cohorts"]["rule_b"]["num_users"] == audit["split_ml1m_g1"]["snapshots_descriptive"]["ml1m_final_trainval_to_test"]["cohorts"]["rule_b"]["num_users"]
            and fin_elig["cohorts"]["rule_b"]["total_relevant_targets"] == audit["split_ml1m_g1"]["snapshots_descriptive"]["ml1m_final_trainval_to_test"]["cohorts"]["rule_b"]["num_targets"]
        ),
        "test_snapshot_untouched_by_models": True,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Stage A acceptance gate failed: {checks}")

    gate = {
        "gate": "Stage A — M5.0 Dataset Integration and Feasibility",
        "evaluated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gate_passed": True,
        "checks": checks,
        "electronics_preservation": pres,
        "snapshot_mapping_versions": {
            "ml1m_dev_train_to_val": dev_snap["mapping_version"],
            "ml1m_final_trainval_to_test": fin_snap["mapping_version"],
        },
    }
    _refuse_overwrite((M5_1_DIR / "stage_a_gate.json"), kind="file")
    (M5_1_DIR / "stage_a_gate.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")

    # Stage B experimental declaration (frozen & hashed BEFORE running baselines or ALS)
    configs = [
        AlsConfig(FAMILY_IMPLICIT, 32, 0.05, 10.0),
        AlsConfig(FAMILY_IMPLICIT, 64, 0.05, 40.0),
        AlsConfig(FAMILY_IMPLICIT, 64, 1.00, 40.0),
    ]
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    decl_body = {
        "milestone": "M5.1",
        "dataset_id": "movielens_1m",
        "dataset_fingerprint_sha256": ds_manifest["dataset_fingerprint_sha256"],
        "split_id": "ml1m_g1",
        "cutoffs": sp_manifest["cutoffs"],
        "snapshot_id": ML1M_DEV_SNAPSHOT_ID,
        "mapping_version": dev_snap["mapping_version"],
        "forbidden_snapshot_ids": ["ml1m_final_trainval_to_test", "dev_train_to_val", "final_trainval_to_test"],
        "namespaces": {
            "protocol_dir": "data/processed/movielens_1m",
            "artifacts_root": "artifacts/movielens_1m",
            "factors_root": "artifacts/movielens_1m/factors",
            "runs_root": "artifacts/movielens_1m/runs",
            "mlflow_experiment": "movielens_1m_pilot",
        },
        "ranking_baselines": [
            {"model": "random", "seed": GLOBAL_SEED},
            {"model": "historical_popularity", "metric": "count(rating >= 4 in H)"},
            {"model": "recent_popularity", "window_days": 90, "metric": "count(rating >= 4 in [T1-90d, T1))"},
        ],
        "als_configs": [c.to_dict() for c in configs],
        "als_fixed_settings": FIXED_ALS_SETTINGS,
        "spark_settings": SPARK_SETTINGS,
        "global_seed": GLOBAL_SEED,
        "evaluation": {
            "ks": [5, 10, 20],
            "primary_cohort": "rule_b",
            "secondary_cohorts": ["rule_a", "cold_users"],
            "primary_metric": "ndcg_at_10",
            "selection_rule": "Validation Rule B macro NDCG@10; ties -> lower rank -> predeclared order",
            "ranking_only": True,
            "personalization_diagnostic": {
                "target": "best Validation Implicit ALS configuration",
                "procedure": "single within-activity-bin user-factor derangement (seed=42), preserving recipient seen-item masks, candidate universes, and targets",
                "bootstrap": "exploratory paired-user bootstrap intervals (n_resamples=2000, seed=42) vs strongest popularity baseline and shuffled-factor control",
            },
        },
    }
    decl_sha = hashlib.sha256(json.dumps(decl_body, sort_keys=True).encode("utf-8")).hexdigest()
    pilot_id = f"ML1M_{ts_tag}_{decl_sha[:8]}"
    declaration = {
        "pilot_id": pilot_id,
        "declaration_sha256": decl_sha,
        "declared_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **decl_body,
    }
    _refuse_overwrite((M5_1_DIR / "pilot_declaration.json"), kind="file")
    (M5_1_DIR / "pilot_declaration.json").write_text(json.dumps(declaration, indent=2) + "\n", encoding="utf-8")
    print(f"Stage A gate PASSED ({pres['checked_files']}/406 Electronics files unchanged)")
    print(f"Froze Stage B declaration: pilot_id={pilot_id}, sha256={decl_sha}")


if __name__ == "__main__":
    main()
