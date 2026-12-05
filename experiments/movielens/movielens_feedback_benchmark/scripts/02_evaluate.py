#!/usr/bin/env python3
"""Validation evaluation for the MovieLens feedback-representation benchmark."""

from __future__ import annotations

import sys
import time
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

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib_bench import (  # noqa: E402
    REPO,
    RESULTS_DIR,
    artifact_factor_dir,
    derangement_within_strata,
    hist_pos_stratum_label,
    install_read_guard,
    load_declaration,
    load_snap,
    paired_bootstrap_ci,
    target_count_bin,
    user_clustered_rmse_bootstrap,
    write_json,
)

from src.evaluation.baselines import (  # noqa: E402
    BiasModel,
    fit_global_mean,
    predict_bias,
    predict_global_mean,
    recommend_popularity_cohort,
    recommend_random_cohort,
)
from src.evaluation.bias_scoring import (  # noqa: E402
    bias_factor_pair_scores,
    item_mean_bias_factor_scores,
    recommend_bias_cohort,
)
from src.evaluation.metrics import (  # noqa: E402
    K_VALUES,
    _per_user_metrics,
    _validate_recommendations,
    evaluate_ranking,
    evaluate_rating_predictions,
)
from src.evaluation.preference_auc import (  # noqa: E402
    build_pos_neg_by_user,
    eligible_users,
    freeze_common_cohort,
    macro_preference_auc,
)
from src.evaluation.scoring import (  # noqa: E402
    DEFAULT_TOP_K,
    FactorArtifacts,
    ValidatedFactors,
    recommend_cohort,
    score_pairs,
    select_cohort,
    validate_factors,
)
from src.models.als_protocol import FACTORS_FILE, load_factors  # noqa: E402


EVAL_SUMMARY_PATH = RESULTS_DIR / "eval_summary.json"


def _per_user_ndcg10(snapshot, recs) -> np.ndarray:
    cohort, hits = _validate_recommendations(snapshot, recs, (10,))
    rel = np.diff(cohort.target_indptr).astype(np.int64)
    return _per_user_metrics(hits, rel, (10,))["ndcg_at_10"]


def _load_bias(decl: Dict[str, Any]) -> BiasModel:
    path = (
        REPO
        / decl["namespaces"]["bias_root"]
        / decl["dataset"]["snapshot_id"]
        / decl["benchmark_id"]
        / "E0_bias.npz"
    )
    d = np.load(path, allow_pickle=False)
    return BiasModel(
        mu=float(d["mu"]),
        lam=float(d["lam"]),
        user_bias=d["user_bias"],
        item_bias=d["item_bias"],
        diagnostics={"source": str(path)},
    )


def _load_validated(decl: Dict[str, Any], snap, artifact_id: str) -> ValidatedFactors:
    fpath = artifact_factor_dir(decl, artifact_id) / FACTORS_FILE
    artifacts = load_factors(fpath)
    return validate_factors(artifacts, snap.history, snap.snapshot_id)


def _save_top20_npz(
    decl: Dict[str, Any], model_name: str, recs, run_ts: str
) -> Path:
    runs_root = (
        REPO
        / decl["namespaces"]["runs_root"]
        / decl["dataset"]["snapshot_id"]
        / decl["benchmark_id"]
    )
    runs_root.mkdir(parents=True, exist_ok=True)
    out = runs_root / f"{model_name}_{run_ts}_top20.npz"
    np.savez(
        out,
        snapshot_id=np.array(recs.snapshot_id),
        model_name=np.array(model_name),
        cohort_name=np.array(recs.cohort_name),
        eval_user_ids=recs.eval_user_ids,
        user_indices=recs.user_indices,
        items=recs.items[:, :20],
        sources=recs.sources[:, :20],
    )
    return out


def _overlap_at_k(recs_a, recs_b, k: int = 10) -> float:
    n = recs_a.items.shape[0]
    if n == 0:
        return float("nan")
    overlaps: List[float] = []
    for i in range(n):
        sa = set(recs_a.items[i, :k][recs_a.items[i, :k] >= 0].tolist())
        sb = set(recs_b.items[i, :k][recs_b.items[i, :k] >= 0].tolist())
        overlaps.append(len(sa & sb) / float(k))
    return float(np.mean(overlaps))


def _popularity_counts(history_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    t = pq.read_table(history_dir / "item_popularity.parquet")
    return (
        t.column("hist_pos_count").to_numpy().astype(np.float64),
        t.column("recent_90d_pos_count").to_numpy().astype(np.float64),
    )


def _implicit_factor_variant(
    base: ValidatedFactors, mode: str, perm_idx: Optional[np.ndarray] = None, cohort_users: Optional[np.ndarray] = None
) -> ValidatedFactors:
    uf = base.user_factors.copy()
    if mode == "item_mean":
        # Replace every factor-backed user row with the mean factor (uf rows == factor users).
        xbar = uf.mean(axis=0, dtype=np.float32)
        uf[:] = xbar
    elif mode == "permute":
        if perm_idx is None or cohort_users is None:
            raise ValueError("permute mode needs perm_idx and cohort_users")
        ufr = base.user_factor_row
        for r, u in enumerate(cohort_users.tolist()):
            donor = int(cohort_users[int(perm_idx[r])])
            dr, ur = int(ufr[donor]), int(ufr[u])
            if ur >= 0 and dr >= 0:
                uf[ur] = base.user_factors[dr]
    return ValidatedFactors(
        snapshot_id=base.snapshot_id,
        mapping_version=base.mapping_version,
        dim=base.dim,
        user_factors=uf,
        user_factor_row=base.user_factor_row,
        item_cols=base.item_cols,
        item_to_col=base.item_to_col,
        item_factors=base.item_factors,
        item_factors_t=base.item_factors_t,
    )


def _explicit_item_mean_factors(
    bias: BiasModel, artifacts: FactorArtifacts, history, snap_id: str
) -> ValidatedFactors:
    validated = validate_factors(artifacts, history, snap_id)
    xbar = artifacts.user_factors.mean(axis=0).astype(np.float32)
    uf = validated.user_factors.copy()
    uf[:] = xbar
    return ValidatedFactors(
        snapshot_id=validated.snapshot_id,
        mapping_version=validated.mapping_version,
        dim=validated.dim,
        user_factors=uf,
        user_factor_row=validated.user_factor_row,
        item_cols=validated.item_cols,
        item_to_col=validated.item_to_col,
        item_factors=validated.item_factors,
        item_factors_t=validated.item_factors_t,
    )


def _target_bin_metrics(snapshot, recs_rule_b, per_user_ndcg10: np.ndarray) -> Dict[str, Any]:
    cohort = snapshot.cohorts["rule_b"]
    rel = np.diff(cohort.target_indptr).astype(np.int64)
    _, hits = _validate_recommendations(snapshot, recs_rule_b, (10,))
    per_user = _per_user_metrics(hits, rel, (10,))
    out: Dict[str, Any] = {}
    for lo, hi, name in (
        (1, 1, "1"),
        (2, 4, "2-4"),
        (5, 9, "5-9"),
        (10, 19, "10-19"),
        (20, 49, "20-49"),
        (50, None, "50+"),
    ):
        if hi is None:
            mask = rel >= lo
        else:
            mask = (rel >= lo) & (rel <= hi)
        n = int(mask.sum())
        out[name] = {
            "num_users": n,
            "ndcg_at_10": float(per_user_ndcg10[mask].mean()) if n else None,
            "precision_at_10": float(per_user["precision_at_10"][mask].mean()) if n else None,
            "recall_at_10": float(per_user["recall_at_10"][mask].mean()) if n else None,
        }
    return out


def main() -> None:
    if EVAL_SUMMARY_PATH.exists():
        print(f"Note: overwriting prior evaluation summary at {EVAL_SUMMARY_PATH}")
    decl = load_declaration()
    install_read_guard()
    snap = load_snap()
    history = snap.history
    benchmark_id = decl["benchmark_id"]
    run_ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    reps = int(decl["metrics"]["bootstrap_reps"])
    boot_seed = int(decl["metrics"]["bootstrap_seed"])

    bias = _load_bias(decl)
    hist_pop, recent_pop = _popularity_counts(history.history_dir)

    k = DEFAULT_TOP_K
    cohorts = snap.cohorts
    rule_a = cohorts["rule_a"]
    rule_b = cohorts["rule_b"]

    rankings: Dict[str, Any] = {}
    recs_rule_b: Dict[str, Any] = {}
    recs_rule_a: Dict[str, Any] = {}
    per_user_ndcg: Dict[str, np.ndarray] = {}

    rec_rp = recommend_popularity_cohort(history, snap.snapshot_id, rule_a, "recent_popularity", k)
    rec_hp = recommend_popularity_cohort(history, snap.snapshot_id, rule_a, "historical_popularity", k)
    rec_rand = recommend_random_cohort(history, snap.snapshot_id, rule_a, seed=42, k=k)

    cold = cohorts["cold_users"]

    def _rank_baselines(name: str, rec_a, make_cold):
        rec_b = select_cohort(rec_a, rule_b)
        rankings[name] = {
            "rule_b": evaluate_ranking(snap, rec_b),
            "rule_a": evaluate_ranking(snap, rec_a),
            "cold_users": evaluate_ranking(snap, make_cold()),
        }
        recs_rule_b[name] = rec_b
        recs_rule_a[name] = rec_a
        per_user_ndcg[name] = _per_user_ndcg10(snap, rec_b)

    _rank_baselines(
        "random",
        rec_rand,
        lambda: recommend_random_cohort(history, snap.snapshot_id, cold, seed=42, k=k),
    )
    _rank_baselines(
        "historical_popularity",
        rec_hp,
        lambda: recommend_popularity_cohort(history, snap.snapshot_id, cold, "historical_popularity", k),
    )
    _rank_baselines(
        "recent_popularity",
        rec_rp,
        lambda: recommend_popularity_cohort(history, snap.snapshot_id, cold, "recent_popularity", k),
    )

    implicit_ids = {k: decl["training_matrix"][k]["artifact_id"] for k in ("B0", "B1", "B2", "S1")}
    explicit_ids = {"E0": None, "E1": decl["training_matrix"]["E1"]["artifact_id"], "E2": decl["training_matrix"]["E2"]["artifact_id"]}
    validated_implicit: Dict[str, ValidatedFactors] = {
        mid: _load_validated(decl, snap, aid) for mid, aid in implicit_ids.items()
    }

    for mid, vf in validated_implicit.items():
        rec_a = recommend_cohort(history, snap.snapshot_id, rule_a, vf, mid, k)
        rec_b = select_cohort(rec_a, rule_b)
        rec_c = recommend_cohort(history, snap.snapshot_id, cold, vf, mid, k)
        rankings[mid] = {
            "rule_b": evaluate_ranking(snap, rec_b),
            "rule_a": evaluate_ranking(snap, rec_a),
            "cold_users": evaluate_ranking(snap, rec_c),
        }
        recs_rule_b[mid] = rec_b
        recs_rule_a[mid] = rec_a
        per_user_ndcg[mid] = _per_user_ndcg10(snap, rec_b)
        _save_top20_npz(decl, mid, rec_b, run_ts)

    rec_e0_b = recommend_bias_cohort(history, snap.snapshot_id, rule_b, bias, "E0", k, factors=None)
    rec_e0_a = recommend_bias_cohort(history, snap.snapshot_id, rule_a, bias, "E0", k, factors=None)
    rankings["E0"] = {
        "rule_b": evaluate_ranking(snap, rec_e0_b),
        "rule_a": evaluate_ranking(snap, rec_e0_a),
        "cold_users": evaluate_ranking(snap, recommend_bias_cohort(history, snap.snapshot_id, cohorts["cold_users"], bias, "E0", k)),
    }
    recs_rule_b["E0"] = rec_e0_b
    per_user_ndcg["E0"] = _per_user_ndcg10(snap, rec_e0_b)
    _save_top20_npz(decl, "E0", rec_e0_b, run_ts)

    for mid, aid in [("E1", explicit_ids["E1"]), ("E2", explicit_ids["E2"])]:
        vf = _load_validated(decl, snap, aid)
        rec_a = recommend_bias_cohort(history, snap.snapshot_id, rule_a, bias, mid, k, factors=vf)
        rec_b = select_cohort(rec_a, rule_b)
        rankings[mid] = {
            "rule_b": evaluate_ranking(snap, rec_b),
            "rule_a": evaluate_ranking(snap, rec_a),
            "cold_users": evaluate_ranking(
                snap,
                recommend_bias_cohort(history, snap.snapshot_id, cold, bias, mid, k, factors=vf),
            ),
        }
        recs_rule_b[mid] = rec_b
        per_user_ndcg[mid] = _per_user_ndcg10(snap, rec_b)
        _save_top20_npz(decl, mid, rec_b, run_ts)

    # Task B — preference AUC on frozen warm Validation pairs (mapped indices)
    by_user = build_pos_neg_by_user(
        snap.warm_rating_user_idx,
        snap.warm_rating_item_idx,
        snap.warm_rating_true,
    )
    eligible = eligible_users(by_user)

    b0_vf = validated_implicit["B0"]

    def b0_score_fn(u: int, items: List[int]) -> np.ndarray:
        ui = np.full(len(items), u, dtype=np.int64)
        ii = np.asarray(items, dtype=np.int64)
        return score_pairs(b0_vf, ui, ii)

    cohort_frozen = freeze_common_cohort(by_user, eligible, b0_score_fn)
    cohort_path = RESULTS_DIR / "preference_common_cohort.json"
    write_json(cohort_path, cohort_frozen)
    common_users = cohort_frozen["user_indices"]

    def make_implicit_auc(vf: ValidatedFactors):
        def fn(u: int, items: List[int]) -> np.ndarray:
            ui = np.full(len(items), u, dtype=np.int64)
            return score_pairs(vf, ui, np.asarray(items, dtype=np.int64))
        return fn

    def make_pop_auc(counts: np.ndarray):
        def fn(u: int, items: List[int]) -> np.ndarray:
            return counts[np.asarray(items, dtype=np.int64)]
        return fn

    def make_explicit_auc(vf: Optional[ValidatedFactors]):
        def fn(u: int, items: List[int]) -> np.ndarray:
            ui = np.full(len(items), u, dtype=np.int64)
            ii = np.asarray(items, dtype=np.int64)
            return bias_factor_pair_scores(bias, vf, ui, ii)
        return fn

    auc_models = {
        "historical_popularity": make_pop_auc(hist_pop),
        "recent_popularity": make_pop_auc(recent_pop),
        "B0": make_implicit_auc(validated_implicit["B0"]),
        "B1": make_implicit_auc(validated_implicit["B1"]),
        "B2": make_implicit_auc(validated_implicit["B2"]),
        "S1": make_implicit_auc(validated_implicit["S1"]),
        "E0": make_explicit_auc(None),
        "E1": make_explicit_auc(_load_validated(decl, snap, explicit_ids["E1"])),
        "E2": make_explicit_auc(_load_validated(decl, snap, explicit_ids["E2"])),
    }
    task_b: Dict[str, Any] = {"cohort_path": str(cohort_path), "models": {}, "full_eligible": {}}
    per_user_auc: Dict[str, Dict[str, float]] = {}
    for name, sfn in auc_models.items():
        full = macro_preference_auc(by_user, eligible, sfn)
        common = macro_preference_auc(by_user, common_users, sfn)
        task_b["models"][name] = {"common_cohort": common, "full_eligible": full}
        per_user_auc[name] = common.get("per_user_auc") or {}

    auc_pairs = [
        ("B1", "B0"), ("B2", "B0"), ("S1", "B0"), ("E1", "E0"), ("E2", "E0"), ("E2", "E1"),
        ("B0", "recent_popularity"), ("S1", "recent_popularity"), ("E1", "recent_popularity"),
    ]
    task_b_paired: Dict[str, Any] = {}
    for a, b in auc_pairs:
        users_shared = [u for u in common_users if str(u) in per_user_auc.get(a, {}) and str(u) in per_user_auc.get(b, {})]
        if not users_shared:
            continue
        av = np.array([per_user_auc[a][str(u)] for u in users_shared])
        bv = np.array([per_user_auc[b][str(u)] for u in users_shared])
        task_b_paired[f"{a}_vs_{b}"] = paired_bootstrap_ci(av, bv, reps, boot_seed)

    # Task C — rating
    warm_u, warm_i, warm_y = snap.warm_rating_user_idx, snap.warm_rating_item_idx, snap.warm_rating_true
    mu_global = fit_global_mean(
        pq.read_table(history.history_interactions_path, columns=["rating"]).column("rating").to_numpy()
    )
    preds_gm = predict_global_mean(mu_global, warm_u, warm_i)
    preds_e0 = predict_bias(bias, warm_u, warm_i)
    e1_vf = _load_validated(decl, snap, explicit_ids["E1"])
    e2_vf = _load_validated(decl, snap, explicit_ids["E2"])
    preds_e1 = bias_factor_pair_scores(bias, e1_vf, warm_u, warm_i)
    preds_e2 = bias_factor_pair_scores(bias, e2_vf, warm_u, warm_i)
    task_c = {
        "global_mean": evaluate_rating_predictions(snap, preds_gm, warm_u, warm_i),
        "E0": evaluate_rating_predictions(snap, preds_e0, warm_u, warm_i),
        "E1": evaluate_rating_predictions(snap, preds_e1, warm_u, warm_i),
        "E2": evaluate_rating_predictions(snap, preds_e2, warm_u, warm_i),
    }
    # Primary rating metric uses [1,5] clipping; bootstrap the same estimand.
    clip_lo, clip_hi = 1.0, 5.0
    task_c_boot = {
        "E1_vs_E0": user_clustered_rmse_bootstrap(
            warm_y, np.clip(preds_e1, clip_lo, clip_hi), np.clip(preds_e0, clip_lo, clip_hi), warm_u, reps, boot_seed
        ),
        "E2_vs_E0": user_clustered_rmse_bootstrap(
            warm_y, np.clip(preds_e2, clip_lo, clip_hi), np.clip(preds_e0, clip_lo, clip_hi), warm_u, reps, boot_seed
        ),
        "clip_range": [clip_lo, clip_hi],
    }

    # Ranking paired bootstrap (Rule B NDCG@10)
    ref = per_user_ndcg["recent_popularity"]
    rank_pairs_spec = [
        ("B0", "recent_popularity"), ("B1", "B0"), ("B2", "B0"), ("S1", "B0"),
        ("B1", "recent_popularity"), ("B2", "recent_popularity"), ("S1", "recent_popularity"),
        ("E1", "E0"), ("E2", "E0"), ("E2", "E1"), ("E1", "recent_popularity"),
    ]
    rank_paired: Dict[str, Any] = {}
    for a, b in rank_pairs_spec:
        if a not in per_user_ndcg or b not in per_user_ndcg:
            continue
        rank_paired[f"{a}_vs_{b}"] = paired_bootstrap_ci(per_user_ndcg[a], per_user_ndcg[b], reps, boot_seed)

    # Leaders
    implicit_ndcg = {m: rankings[m]["rule_b"]["metrics"]["ndcg_at_10"] for m in ("B0", "B1", "B2", "S1")}
    strongest_binary = max(("B1", "B2"), key=lambda m: implicit_ndcg[m])
    explicit_ndcg = {m: rankings[m]["rule_b"]["metrics"]["ndcg_at_10"] for m in ("E0", "E1", "E2")}
    strongest_explicit = max(("E1", "E2"), key=lambda m: explicit_ndcg[m])

    # Personalization controls
    rb_users = rule_b.user_indices
    strata = np.array([hist_pos_stratum_label(int(history.user_hist_pos[u])) for u in rb_users], dtype=object)
    perm_seeds = (42, 43, 44)
    personalization: Dict[str, Any] = {}

    control_models = [("S1", "S1")]
    if implicit_ndcg[strongest_binary] > implicit_ndcg["B0"]:
        control_models.append(("strongest_binary", strongest_binary))
    control_models.append(("strongest_explicit", strongest_explicit))

    def _permute_explicit_vf(base_vf: ValidatedFactors, pidx: np.ndarray) -> ValidatedFactors:
        uf = base_vf.user_factors.copy()
        ufr = base_vf.user_factor_row.copy()
        for r, u in enumerate(rb_users.tolist()):
            donor = int(rb_users[int(pidx[r])])
            dr, ur = int(ufr[donor]), int(ufr[u])
            if ur >= 0 and dr >= 0:
                uf[ur] = base_vf.user_factors[dr]
        return ValidatedFactors(
            snapshot_id=base_vf.snapshot_id,
            mapping_version=base_vf.mapping_version,
            dim=base_vf.dim,
            user_factors=uf,
            user_factor_row=base_vf.user_factor_row,
            item_cols=base_vf.item_cols,
            item_to_col=base_vf.item_to_col,
            item_factors=base_vf.item_factors,
            item_factors_t=base_vf.item_factors_t,
        )

    for label, mid in control_models:
        perm_results = []
        if mid in validated_implicit:
            base = validated_implicit[mid]
            vf_mean = _implicit_factor_variant(base, "item_mean")
            rec_mean = recommend_cohort(history, snap.snapshot_id, rule_b, vf_mean, f"{mid}_item_mean", k)
            for pseed in perm_seeds:
                pidx, pinfo = derangement_within_strata(strata, pseed)
                vf_perm = _implicit_factor_variant(base, "permute", pidx, rb_users)
                rec_p = recommend_cohort(history, snap.snapshot_id, rule_b, vf_perm, f"{mid}_perm_{pseed}", k)
                perm_auc = macro_preference_auc(by_user, common_users, make_implicit_auc(vf_perm))
                changed = 1.0 - float(pinfo["total_fixed_points"]) / max(len(rb_users), 1)
                perm_results.append({
                    "seed": pseed,
                    "ndcg_at_10": float(_per_user_ndcg10(snap, rec_p).mean()),
                    "common_cohort_auc": perm_auc["macro_auc"],
                    "changed_factor_rate": changed,
                    "perm_info": pinfo,
                })
            mean_auc = macro_preference_auc(by_user, common_users, make_implicit_auc(vf_mean))
            personalization[label] = {
                "model": mid,
                "personalized_ndcg_at_10": float(per_user_ndcg[mid].mean()),
                "item_mean_ndcg_at_10": float(_per_user_ndcg10(snap, rec_mean).mean()),
                "permutation": perm_results,
                "common_cohort_auc_personalized": task_b["models"][mid]["common_cohort"]["macro_auc"],
                "common_cohort_auc_item_mean": mean_auc["macro_auc"],
            }
        else:
            base_vf = _load_validated(decl, snap, explicit_ids[mid])
            art = load_factors(artifact_factor_dir(decl, explicit_ids[mid]) / FACTORS_FILE)
            vf_mean = _explicit_item_mean_factors(bias, art, history, snap.snapshot_id)
            rec_mean = recommend_bias_cohort(
                history, snap.snapshot_id, rule_b, bias, f"{mid}_item_mean", k, factors=vf_mean
            )
            for pseed in perm_seeds:
                pidx, pinfo = derangement_within_strata(strata, pseed)
                vf_perm = _permute_explicit_vf(base_vf, pidx)
                rec_p = recommend_bias_cohort(
                    history, snap.snapshot_id, rule_b, bias, f"{mid}_perm_{pseed}", k, factors=vf_perm
                )
                perm_auc = macro_preference_auc(by_user, common_users, make_explicit_auc(vf_perm))
                changed = 1.0 - float(pinfo["total_fixed_points"]) / max(len(rb_users), 1)
                perm_results.append({
                    "seed": pseed,
                    "ndcg_at_10": float(_per_user_ndcg10(snap, rec_p).mean()),
                    "common_cohort_auc": perm_auc["macro_auc"],
                    "changed_factor_rate": changed,
                    "perm_info": pinfo,
                })
            mean_auc = macro_preference_auc(by_user, common_users, make_explicit_auc(vf_mean))
            personalization[label] = {
                "model": mid,
                "personalized_ndcg_at_10": float(per_user_ndcg[mid].mean()),
                "item_mean_ndcg_at_10": float(_per_user_ndcg10(snap, rec_mean).mean()),
                "permutation": perm_results,
                "common_cohort_auc_personalized": task_b["models"][mid]["common_cohort"]["macro_auc"],
                "common_cohort_auc_item_mean": mean_auc["macro_auc"],
            }

    # Target-count bins (strongest per family vs RP and B0)
    target_bins: Dict[str, Any] = {}
    for label, mid in [("strongest_binary", strongest_binary), ("strongest_explicit", strongest_explicit), ("S1", "S1")]:
        target_bins[label] = {
            "model": mid,
            "bins": _target_bin_metrics(snap, recs_rule_b[mid], per_user_ndcg[mid]),
            "paired_vs_recent_pop_ndcg": paired_bootstrap_ci(per_user_ndcg[mid], ref, reps, boot_seed),
            "paired_vs_B0_ndcg": paired_bootstrap_ci(per_user_ndcg[mid], per_user_ndcg["B0"], reps, boot_seed)
            if mid != "B0"
            else None,
        }

    coverage_diag: Dict[str, Any] = {}
    for mid in list(implicit_ids) + ["E0", "E1", "E2"]:
        coverage_diag[mid] = {
            "factor_coverage": rankings[mid]["rule_b"].get("factor_coverage"),
            "fallback": rankings[mid]["rule_b"].get("fallback"),
            "top10_overlap_recent_pop": _overlap_at_k(recs_rule_b[mid], recs_rule_b["recent_popularity"], 10),
        }

    pop_check = {
        "rule_b_users": int(rule_b.eval_user_ids.size),
        "rule_b_targets": int(np.diff(rule_b.target_indptr).sum()),
        "warm_pairs": int(snap.warm_rating_true.size),
        "preference_eligible": len(eligible),
        "preference_common": cohort_frozen["n_users"],
    }

    summary = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "benchmark_id": benchmark_id,
        "snapshot_id": snap.snapshot_id,
        "population_check": pop_check,
        "task_a_ranking": rankings,
        "task_a_paired_ndcg10_rule_b": rank_paired,
        "task_b_preference_auc": task_b,
        "task_b_paired_auc": task_b_paired,
        "task_c_rating": task_c,
        "task_c_bootstrap": task_c_boot,
        "leaders": {
            "ranking_rule_b_ndcg10": max(
                [(m, rankings[m]["rule_b"]["metrics"]["ndcg_at_10"]) for m in per_user_ndcg],
                key=lambda x: x[1],
            ),
            "strongest_binary": strongest_binary,
            "strongest_explicit": strongest_explicit,
            "preference_auc_common": max(
                [(m, task_b["models"][m]["common_cohort"]["macro_auc"]) for m in auc_models],
                key=lambda x: x[1] or -1,
            ),
            "lowest_rmse": min([("E0", task_c["E0"]["rmse"]), ("E1", task_c["E1"]["rmse"]), ("E2", task_c["E2"]["rmse"])], key=lambda x: x[1]),
        },
        "personalization_controls": personalization,
        "target_count_bins": target_bins,
        "coverage_diagnostics": coverage_diag,
        "practical_reference_ndcg10_lift": 0.03 * 0.134063,
        "test_scoring": False,
    }
    write_json(RESULTS_DIR / "task_a_ranking.json", rankings)
    write_json(RESULTS_DIR / "task_b_preference.json", {"task_b": task_b, "paired": task_b_paired})
    write_json(RESULTS_DIR / "task_c_rating.json", {"task_c": task_c, "bootstrap": task_c_boot})
    write_json(EVAL_SUMMARY_PATH, summary)
    print(f"Evaluation complete -> {EVAL_SUMMARY_PATH}")


if __name__ == "__main__":
    main()