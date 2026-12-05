"""M2a.2 preliminary verification (read-only): iteration counts and activity-bin definition.

Writes experiments/electronics/m2a_2/results/preliminary_verification.json. No training, no Final/Test access.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/."
        )



import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from src.evaluation.snapshots import ACTIVITY_BINS, _assign_activity_bins, load_evaluation_snapshot  # noqa: E402

M2A = "M2A_20261203T224805Z_6b8e6b22"
FACTORS = REPO / "artifacts/protocol_v1/factors/dev_train_to_val" / M2A
RUNS = REPO / "artifacts/protocol_v1/runs/dev_train_to_val"


def iteration_evidence() -> dict:
    decl = json.loads((REPO / "experiments/electronics/m2a/search_space_declaration.json").read_text())
    out = {"declaration_file_fixed_settings_maxIter": decl["fixed_settings"]["maxIter"], "configs": {}}
    for cdir in sorted(FACTORS.glob("als_*")):
        t = json.loads((cdir / "train_manifest.json").read_text())
        run_ms = [
            json.loads(p.read_text())
            for p in sorted((RUNS / t["config"]["family"]).glob("*/run_manifest.json"))
            if json.loads(p.read_text()).get("benchmark_id") == M2A
            and json.loads(p.read_text()).get("model_config", {}).get("config_id") == t["config"]["config_id"]
        ]
        out["configs"][cdir.name] = {
            "train_manifest.config.max_iter": t["config"]["max_iter"],
            "train_manifest.effective_spark_params.maxIter (read back from fitted model parent)": t["effective_spark_params"]["maxIter"],
            "train_manifest.fixed_settings.maxIter": t["fixed_settings"]["maxIter"],
            "run_manifest.model_config.fixed_settings.maxIter": [m["model_config"]["fixed_settings"]["maxIter"] for m in run_ms],
            "run_manifest.model_config.max_iter": [m["model_config"].get("max_iter") for m in run_ms],
        }
    vals = set()
    for c in out["configs"].values():
        for v in c.values():
            vals.update(v if isinstance(v, list) else [v])
    out["distinct_values_across_all_manifests"] = sorted(vals)
    # where could "15" have come from? search the M2a.1 diagnostic code and result files
    hits = subprocess.run(
        ["rg", "-n", "-i", r"max_?iter", str(REPO / "experiments/electronics/m2a_1")], capture_output=True, text=True
    ).stdout.strip().splitlines()
    out["m2a_1_code_and_results_mentioning_maxIter"] = [h for h in hits]
    return out


def bin_evidence() -> dict:
    snap = load_evaluation_snapshot(REPO / "data/processed/protocol_v1/snapshots/dev_train_to_val")
    h = snap.history
    stored = np.asarray(h.user_activity_bins).astype(str)
    from_total = _assign_activity_bins(np.asarray(h.user_hist_total))
    from_pos = _assign_activity_bins(np.maximum(np.asarray(h.user_hist_pos), 1))  # zero-positive users clipped to 1 (hypothetical only)
    out = {
        "history_users": int(stored.size),
        "stored_bins_equal_bins_from_hist_total_count": bool(np.array_equal(stored, from_total)),
        "stored_vs_total_mismatches": int((stored != from_total).sum()),
        "stored_vs_pos_mismatches_(hypothetical)": int((stored != from_pos).sum()),
        "cohorts": {},
    }
    for name in ("rule_b", "rule_a"):
        c = snap.cohorts[name]
        ub = np.asarray(c.activity_bins).astype(str)
        tot_bins = _assign_activity_bins(np.asarray(h.user_hist_total)[c.user_indices])
        pos_bins = _assign_activity_bins(np.maximum(np.asarray(h.user_hist_pos)[c.user_indices], 1))
        out["cohorts"][name] = {
            "users": int(ub.size),
            "cohort_bins_equal_history_bins": bool(np.array_equal(ub, stored[c.user_indices])),
            "cohort_bins_equal_bins_from_hist_total": bool(np.array_equal(ub, tot_bins)),
            "mismatches_vs_total": int((ub != tot_bins).sum()),
            "mismatches_vs_hist_pos_(hypothetical)": int((ub != pos_bins).sum()),
            "stored_counts": {b: int((ub == b).sum()) for b in ACTIVITY_BINS},
            "counts_if_bins_were_hist_pos_(hypothetical)": {b: int((pos_bins == b).sum()) for b in ACTIVITY_BINS},
        }
    # M2a.1 diagnostic code paths: bins come from cohort.activity_bins / history.user_activity_bins
    out["m2a1_code_paths"] = {
        "diag_lib.permute_user_factors_within_bins": "bins = cohort.activity_bins, asserted equal to history.user_activity_bins[cohort users]",
        "run_diagnostics.by_activity_segment / by_user_activity_segment": "u_bins_all = h.user_activity_bins (= total-count bins verified above)",
        "run_diagnostics.user_norm_correlations": "uses h.user_hist_pos / h.user_hist_total as continuous variables (not bins)",
    }
    return out


def main() -> None:
    res = {"iteration_count": iteration_evidence(), "activity_bins": bin_evidence()}
    ok_iter = res["iteration_count"]["distinct_values_across_all_manifests"] == [10]
    res["verdict"] = {
        "N_original": 10 if ok_iter else None,
        "all_manifests_agree_maxIter_10": ok_iter,
        "m2a_1_maxIter_15_claim": "unsupported by any manifest or code; documentation error in the M2a.1 report"
        if ok_iter else "INVESTIGATE: manifests disagree",
        "bins_are_total_count_bins": res["activity_bins"]["stored_bins_equal_bins_from_hist_total_count"],
    }
    path = REPO / "experiments/electronics/m2a_2/results/preliminary_verification.json"
    with open(path, "x") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps({"verdict": res["verdict"], "distinct": res["iteration_count"]["distinct_values_across_all_manifests"],
                      "mentions": res["iteration_count"]["m2a_1_code_and_results_mentioning_maxIter"]}, indent=2))
    print(json.dumps(res["activity_bins"]["cohorts"], indent=1))


if __name__ == "__main__":
    main()
