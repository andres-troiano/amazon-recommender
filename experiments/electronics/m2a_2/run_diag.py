"""Compute the compact M2a.1-definition diagnostic summary for configurations.

  PYTHONPATH=. uv run python experiments/electronics/m2a_2/run_diag.py <tag> <benchmark_id> <config_id> [<config_id> ...] [--with-original]

Writes experiments/electronics/m2a_2/results/diag_<tag>.json (exclusive creation). With --with-original the
canonical M2a best implicit model is diagnosed with the identical code and cross-checked against
the stored M2a.1 results (experiment_b / experiment_c) so the reuse is verified, not assumed.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/."
        )



HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from m2a2_lib import (  # noqa: E402
    BEST_IMPLICIT_CONFIG_ID, CANONICAL_M2A_BENCHMARK_ID, REPO, DiagContext, diagnose, load_config, load_original, ranking_summary,
)

from src.evaluation.snapshots import load_evaluation_snapshot  # noqa: E402


def crosscheck_original(d: dict) -> dict:
    """Compare the freshly computed original-model diagnostics with the stored M2a.1 results."""
    eb = json.loads((REPO / "experiments/electronics/m2a_1/results/experiment_b.json").read_text())
    ec = json.loads((REPO / "experiments/electronics/m2a_1/results/experiment_c.json").read_text())
    sup = json.loads((REPO / "experiments/electronics/m2a_1/results/supplemental_checks.json").read_text())
    b = next(r for r in eb["configs"] if r["config_id"] == BEST_IMPLICIT_CONFIG_ID)
    c = next(r for r in ec["all_8_implicit_summary"] if r["config_id"] == BEST_IMPLICIT_CONFIG_ID)
    g = next(r for r in sup["all_8_models_tier_spectrum_and_grad"] if r["config_id"] == BEST_IMPLICIT_CONFIG_ID)
    pairs = {
        "L_total": (d["objective"]["L_total"], b["L_total"]),
        "L_reg": (d["objective"]["L_reg"], b["L_reg"]),
        "unweighted_positive_mse": (d["objective"]["unweighted_positive_mse"], b["unweighted_positive_mse"]),
        "unknown_mean_sq_score": (d["objective"]["unknown_mean_sq_score"], b["unknown_mean_sq_score"]),
        "auc_A_vs_Cm": (d["auc"]["train_pos_vs_unobserved_A_vs_Cm"], c["separations"]["A_vs_C_matched_D"]["auc"]),
        "auc_D_vs_Cm": (d["auc"]["val_pos_vs_unobserved_D_vs_Cm"], c["separations"]["D_vs_C_matched_D"]["auc"]),
        "auc_D_vs_E": (d["auc"]["val_pos_vs_val_low_D_vs_E"], c["separations"]["D_vs_E"]["auc"]),
        "win_rate_pm": (d["within_user_popmatched_win_rate_D_over_Pm"], c["separations"]["within_user_win_rate_D_over_C_popmatch"]),
        "rel_grad_user_fro": (d["stationarity"]["rel_grad_user_fro"], g["rel_grad_user_fro"]),
        "rel_grad_item_fro": (d["stationarity"]["rel_grad_item_fro"], g["rel_grad_item_fro"]),
        "spearman_item_mean_vs_hist": (d["popularity_associations"]["item_mean_score_vs_hist_pos"]["spearman_rho"],
                                       c["item_level_associations"]["item_mean_vs_hist_pos"]["spearman_rho"]),
        "spearman_item_mean_vs_recent": (d["popularity_associations"]["item_mean_score_vs_recent_90d_pos"]["spearman_rho"],
                                         c["item_level_associations"]["item_mean_vs_recent_pos"]["spearman_rho"]),
    }
    diffs = {k: abs(a - b_) / max(abs(b_), 1e-300) for k, (a, b_) in pairs.items()}
    return {"max_relative_difference": max(diffs.values()), "relative_differences": diffs,
            "values_new_vs_stored": {k: list(v) for k, v in pairs.items()}}


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    tag, bid, cfg_ids = args[0], args[1], args[2:]
    with_original = "--with-original" in sys.argv
    t0 = time.perf_counter()
    snap = load_evaluation_snapshot(REPO / "data/processed/protocol_v1/snapshots/dev_train_to_val")
    orig = load_original()
    ctx = DiagContext(snap, orig["factors"])
    t_ctx = time.perf_counter() - t0
    out = {"tag": tag, "benchmark_id": bid, "context_seconds": round(t_ctx, 2), "population_counts": ctx.pops["counts"],
           "matching_quality": ctx.pop_match["matching_quality"], "configs": {}}
    jobs = ([("original", orig)] if with_original else []) + [(cid, load_config(bid, cid)) for cid in cfg_ids]
    for cid, cfg in jobs:
        tm = cfg["train_manifest"]
        if tm.get("status") != "ok":
            out["configs"][cid] = {"status": "failed", "failure": tm.get("failure")}
            continue
        t1 = time.perf_counter()
        c = tm["config"]
        d = diagnose(ctx, cfg["factors"], c["reg_param"], c["alpha"])
        d.update(status="ok", config=c, config_id=c["config_id"], benchmark_id=cfg["benchmark_id"], elapsed_seconds=round(time.perf_counter() - t1, 2),
                 factors_sha256=tm["artifact"]["factors_sha256"], run_id=cfg.get("run_manifest", {}).get("run_id"))
        if "ranking" in cfg:
            d["ranking"] = ranking_summary(cfg["ranking"])
        out["configs"][cid] = d
        print(cid, "diag done", d["elapsed_seconds"], "s; degenerate =", d["degeneracy"]["degenerate"], flush=True)
    if with_original:
        out["original_crosscheck_vs_m2a1"] = crosscheck_original(out["configs"]["original"])
        print("original cross-check max rel diff vs M2a.1:", out["original_crosscheck_vs_m2a1"]["max_relative_difference"])
    out["total_seconds"] = round(time.perf_counter() - t0, 2)
    path = HERE / "results" / f"diag_{tag}.json"
    with open(path, "x") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
