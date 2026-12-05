#!/usr/bin/env python3
"""Stages B–D: category signal, item associations, fixed-budget candidate retrieval."""

from __future__ import annotations

import ast
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/ "
            "(guidance only; alternate output roots are not implemented)."
        )

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from associations import association_support_report, estimate_train_associations
from context_ops import (
    category_logprob_metrics,
    demand_exp_decay,
    demand_order,
    demand_recent_window,
    load_hist_pos_counts,
    load_history_interactions,
    load_history_positives,
    load_l2_categories,
    load_train_maps,
    mask_topk,
    recall_at_k,
    regularized_profile,
)
from lib import (
    CANDIDATE_BUDGETS,
    CATEGORY_KAPPA,
    DAY_SECONDS,
    DECL_DIR,
    ITEMKNN_GRAPH_DIR,
    N_CATS_L2,
    PRIMARY_HORIZON_DAYS,
    PRIMARY_RECALL_K,
    RESULTS_DIR,
    TRAIN_CUTOFF_UNIX,
    guard_blocked_count,
    install_read_guard,
    paired_bootstrap_ci,
    peak_rss_bytes,
    write_json,
)


def _parse_list(s: str) -> list:
    return ast.literal_eval(s)


def load_cohort() -> Tuple[List[Dict[str, Any]], int, int]:
    data = np.load(RESULTS_DIR / "validation_ranking_cohort_arrays.npz", allow_pickle=True)
    records = list(data["records"])
    return records, int(data["num_items"]), int(data["num_train_users"])


def build_pos_stream_through_val(
    train_pos_i: np.ndarray,
    train_pos_t: np.ndarray,
    cohort: List[Dict[str, Any]],
    val_path: Path,
    item_to_idx: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Positives from Train + Val through max anchor (for demand updates)."""
    val = pq.read_table(val_path, columns=["item_id", "rating", "unix_timestamp"]).to_pandas()
    pos = val[val["rating"] >= 4.0]
    vi = []
    vt = []
    for iid, ts in zip(pos["item_id"].tolist(), pos["unix_timestamp"].tolist()):
        ii = item_to_idx.get(iid)
        if ii is None:
            continue
        vi.append(ii)
        vt.append(int(ts) - (int(ts) % DAY_SECONDS))
    if vi:
        all_i = np.concatenate([train_pos_i, np.asarray(vi, dtype=np.int32)])
        all_t = np.concatenate([train_pos_t, np.asarray(vt, dtype=np.int64)])
    else:
        all_i, all_t = train_pos_i, train_pos_t
    return all_i, all_t


def cache_demand_by_day(
    pos_i: np.ndarray,
    pos_t: np.ndarray,
    days: Sequence[int],
    num_items: int,
    hist_pos: np.ndarray,
) -> Dict[int, Dict[str, np.ndarray]]:
    cache = {}
    for day in sorted(set(int(d) for d in days)):
        recent = demand_recent_window(pos_i, pos_t, day, 30, num_items)
        expd = demand_exp_decay(pos_i, pos_t, day, 30.0, num_items)
        cache[day] = {
            "recent_30d": recent,
            "exp_hl30d": expd,
            "order_recent": demand_order(recent, hist_pos),
            "order_exp": demand_order(expd, hist_pos),
            "cat_recent": np.bincount(
                # placeholder filled below if needed
                np.zeros(0, dtype=np.int32),
                minlength=N_CATS_L2,
            ).astype(np.float64),
        }
    return cache


def fill_category_demand(
    cache: Dict[int, Dict[str, np.ndarray]],
    item_cat: np.ndarray,
) -> None:
    for day, d in cache.items():
        # category distribution of recent 30d positives (weight by demand score)
        scores = d["recent_30d"]
        cat_scores = np.zeros(N_CATS_L2, dtype=np.float64)
        nz = np.flatnonzero(scores > 0)
        if nz.size:
            np.add.at(cat_scores, item_cat[nz], scores[nz])
        total = cat_scores.sum()
        d["cat_recent_dist"] = cat_scores / total if total > 0 else np.ones(N_CATS_L2) / N_CATS_L2


def graph_candidates_for_context(
    context_items: Sequence[int],
    context_known: Sequence[bool],
    norm_mat: sparse.csr_matrix,
    user_mat: sparse.csr_matrix,
    seen: Set[int],
    k: int,
    min_user_support: int = 1,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Aggregate equal-weight source association scores; return top-k after mask."""
    scores: Dict[int, float] = defaultdict(float)
    n_src_supported = 0
    n_src_in_graph = 0
    sources = [int(i) for i, kn in zip(context_items, context_known) if kn and int(i) >= 0]
    if not sources:
        return np.full(k, -1, dtype=np.int32), {
            "supported": False,
            "n_sources": 0,
            "n_sources_in_graph": 0,
            "n_sources_with_neighbors": 0,
            "n_candidate_neighbors": 0,
            "shortfall": k,
        }
    w_src = 1.0 / float(len(sources))
    for si in sources:
        start, end = user_mat.indptr[si], user_mat.indptr[si + 1]
        if start == end:
            continue
        n_src_in_graph += 1
        cols = user_mat.indices[start:end]
        supports = user_mat.data[start:end]
        norms = norm_mat.data[start:end]
        if np.any(supports >= min_user_support):
            n_src_supported += 1
        for c, s, a in zip(cols.tolist(), supports.tolist(), norms.tolist()):
            if s < min_user_support:
                continue
            if c in seen or c == si:
                continue
            scores[int(c)] += w_src * float(a)
    if not scores:
        return np.full(k, -1, dtype=np.int32), {
            "supported": n_src_in_graph > 0,
            "n_sources": len(sources),
            "n_sources_in_graph": n_src_in_graph,
            "n_sources_with_neighbors": n_src_supported,
            "n_candidate_neighbors": 0,
            "shortfall": k,
        }
    # rank by (-score, item_idx)
    items = np.asarray(list(scores.keys()), dtype=np.int32)
    sc = np.asarray([scores[int(i)] for i in items], dtype=np.float64)
    order = np.lexsort((items, -sc))
    ranked = items[order]
    out = np.full(k, -1, dtype=np.int32)
    n = min(k, ranked.size)
    out[:n] = ranked[:n]
    return out, {
        "supported": True,
        "n_sources": len(sources),
        "n_sources_in_graph": n_src_in_graph,
        "n_sources_with_neighbors": n_src_supported,
        "n_candidate_neighbors": int(ranked.size),
        "shortfall": int(k - n),
    }


def combine_graph_and_demand(
    graph_items: np.ndarray,
    demand_order_arr: np.ndarray,
    seen: Set[int],
    k: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    graph_slots = k // 2
    out = np.full(k, -1, dtype=np.int32)
    used: Set[int] = set()
    n = 0
    g_used = 0
    for it in graph_items:
        if n >= graph_slots:
            break
        it = int(it)
        if it < 0 or it in seen or it in used:
            continue
        out[n] = it
        used.add(it)
        n += 1
        g_used += 1
    d_used = 0
    for it in demand_order_arr:
        if n >= k:
            break
        it = int(it)
        if it in seen or it in used:
            continue
        out[n] = it
        used.add(it)
        n += 1
        d_used += 1
    return out, {
        "graph_slots_reserved": graph_slots,
        "graph_filled": g_used,
        "demand_filled": d_used,
        "shortfall": int(k - n),
    }


def itemknn_candidates(
    context_items: Sequence[int],
    context_known: Sequence[bool],
    knn: sparse.csr_matrix,
    seen: Set[int],
    k: int,
) -> np.ndarray:
    scores: Dict[int, float] = defaultdict(float)
    sources = [int(i) for i, kn in zip(context_items, context_known) if kn and int(i) >= 0]
    if not sources:
        return np.full(k, -1, dtype=np.int32)
    w = 1.0 / float(len(sources))
    for si in sources:
        start, end = knn.indptr[si], knn.indptr[si + 1]
        for c, a in zip(knn.indices[start:end].tolist(), knn.data[start:end].tolist()):
            if c in seen or c == si:
                continue
            scores[int(c)] += w * float(a)
    if not scores:
        return np.full(k, -1, dtype=np.int32)
    items = np.asarray(list(scores.keys()), dtype=np.int32)
    sc = np.asarray([scores[int(i)] for i in items], dtype=np.float64)
    order = np.lexsort((items, -sc))
    ranked = items[order]
    out = np.full(k, -1, dtype=np.int32)
    n = min(k, ranked.size)
    out[:n] = ranked[:n]
    return out


def main() -> None:
    t0 = time.time()
    install_read_guard()
    from lib import VAL_PARQUET

    decl = json.loads((DECL_DIR / "contextual_task_declaration.json").read_text())
    cohort, num_items, num_train_users = load_cohort()
    print(f"Loaded ranking cohort n={len(cohort)}")

    user_to_idx, item_to_idx, _, _ = load_train_maps()
    item_cat, _ = load_l2_categories(num_items)
    hist_pos = load_hist_pos_counts(num_items)
    train_u, train_i, train_r, train_d = load_history_interactions()
    train_pos_i, train_pos_t = load_history_positives()
    # day-floor positives
    train_pos_t = train_pos_t - (train_pos_t % DAY_SECONDS)

    # --- Train associations ---
    t_assoc = time.time()
    assoc = estimate_train_associations(
        train_u, train_i, train_r, train_d, item_cat, num_items, PRIMARY_HORIZON_DAYS, TRAIN_CUTOFF_UNIX
    )
    print(
        f"Associations: pairs={assoc['n_directional_pairs']} "
        f"complete={assoc['n_complete_contexts']} with_tgt={assoc['n_complete_with_targets']} "
        f"sec={time.time()-t_assoc:.1f}"
    )

    # Interaction frequency for coverage weighting
    inter_freq = np.bincount(train_i, minlength=num_items).astype(np.float64)
    support_rep = association_support_report(
        assoc["user_support_mat"], item_cat, hist_pos, inter_freq
    )

    # Category association characterization
    cat_trans = assoc["cat_trans_raw"]
    cat_prob = assoc["cat_prob_regularized"]
    p0 = assoc["cat_dest_prior"]
    # directional vs reverse
    asym = float(np.abs(cat_trans - cat_trans.T).sum() / (2.0 * max(cat_trans.sum(), 1e-12)))
    top_cross = []
    off = cat_trans.copy()
    np.fill_diagonal(off, 0.0)
    flat_idx = np.argsort(-off.ravel())[:15]
    for idx in flat_idx.tolist():
        a, b = divmod(idx, N_CATS_L2)
        if off[a, b] <= 0:
            continue
        top_cross.append(
            {
                "src_cat": int(a),
                "dst_cat": int(b),
                "mass": float(off[a, b]),
                "p_reg": float(cat_prob[a, b]),
                "lift_vs_dest_prior": float(cat_prob[a, b] / p0[b]) if p0[b] > 0 else None,
            }
        )

    stage_b1 = {
        "same_category_mass_share": assoc["same_category_mass_share"],
        "asymmetry_index": asym,
        "top_cross_category_associations": top_cross,
        "dest_prior_entropy": float(-(p0[p0 > 0] * np.log(p0[p0 > 0])).sum()),
        "n_train_complete_contexts_with_targets": assoc["n_complete_with_targets"],
        "regularization_kappa": CATEGORY_KAPPA,
        "confounding_notes": [
            "Associations conflate complementary needs with co-trending popular categories",
            "Secular product-cycle drift may induce apparent directional asymmetry",
            "Prolific users contribute multiple contexts; event mass is per-context normalized",
        ],
    }

    # User Train category profiles (all interactions) for static baseline
    user_cat = np.zeros((num_train_users, N_CATS_L2), dtype=np.float64)
    np.add.at(user_cat, (train_u, item_cat[train_i]), 1.0)

    # Demand caches
    pos_i, pos_t = build_pos_stream_through_val(
        train_pos_i, train_pos_t, cohort, VAL_PARQUET, item_to_idx
    )
    days = [int(r["anchor_day"]) for r in cohort]
    demand_cache = cache_demand_by_day(pos_i, pos_t, days, num_items, hist_pos)
    fill_category_demand(demand_cache, item_cat)

    # Independent demand check on a sample day
    sample_day = int(np.median(days))
    indep_recent = demand_recent_window(pos_i, pos_t, sample_day, 30, num_items)
    assert np.allclose(indep_recent, demand_cache[sample_day]["recent_30d"])

    # Optional ItemKNN (custom CSR arrays; no retraining)
    knn = None
    knn_path = ITEMKNN_GRAPH_DIR / "neighbor_graph.npz"
    if knn_path.exists():
        z = np.load(knn_path)
        knn = sparse.csr_matrix(
            (z["data"], z["indices"], z["indptr"]), shape=(num_items, num_items)
        )
        print(f"Loaded ItemKNN graph nnz={knn.nnz}")

    # --- Evaluate cohort ---
    cat_methods = {
        "recent_global_30d": [],
        "static_user_k50": [],
        "context_bag_k50": [],
        "contextual_association": [],
    }
    cat_by_novel = {m: {"novel": [], "familiar": []} for m in cat_methods}
    cat_by_bag = {m: {"single": [], "multi": []} for m in cat_methods}

    # Coverage / retrieval accumulators
    coverage_rows = []
    recall_rows = {k: {
        "recent_30d": [],
        "exp_hl30d": [],
        "graph": [],
        "combined": [],
        "itemknn": [],
    } for k in CANDIDATE_BUDGETS}
    hit_any = {k: {m: [] for m in recall_rows[k]} for k in CANDIDATE_BUDGETS}
    shortfall = {k: {m: [] for m in ("graph", "combined")} for k in CANDIDATE_BUDGETS}
    exclusive_ctx = {k: 0 for k in CANDIDATE_BUDGETS}
    lost_replacing = {k: 0 for k in CANDIDATE_BUDGETS}
    unique_cands = {k: {m: set() for m in recall_rows[k]} for k in CANDIDATE_BUDGETS}

    # Variable-budget neighbor union retrieval
    var_retrievable = []
    var_retrievable_ge2 = []
    var_cand_sizes = []
    var_user_hit = []

    norm_mat = assoc["norm_user_mat"]
    user_mat = assoc["user_support_mat"]

    # Prefetch Train history category updates for Val known users: need profiles through anchor
    # Build Val interactions chronologically to update profiles — for static profile use
    # train profile + val interactions through t for known items.
    val_df = pq.read_table(
        VAL_PARQUET, columns=["user_id", "item_id", "rating", "unix_timestamp"]
    ).to_pandas()
    val_by_user: Dict[int, List[Tuple[int, int, float]]] = defaultdict(list)
    for uid, iid, rt, ts in zip(
        val_df["user_id"].tolist(),
        val_df["item_id"].tolist(),
        val_df["rating"].tolist(),
        val_df["unix_timestamp"].tolist(),
    ):
        ui = user_to_idx.get(uid)
        ii = item_to_idx.get(iid)
        if ui is None or ii is None:
            continue
        day = int(ts) - (int(ts) % DAY_SECONDS)
        val_by_user[ui].append((day, ii, float(rt)))
    for ui in val_by_user:
        val_by_user[ui].sort()

    for r in cohort:
        ctx_items = r["context_items"] if isinstance(r["context_items"], list) else _parse_list(str(r["context_items"]))
        ctx_known = r["context_known"] if isinstance(r["context_known"], list) else _parse_list(str(r["context_known"]))
        ctx_ratings = r["context_ratings"] if isinstance(r["context_ratings"], list) else _parse_list(str(r["context_ratings"]))
        seen_list = r["seen_items"] if isinstance(r["seen_items"], list) else _parse_list(str(r["seen_items"]))
        targets = np.asarray(
            r["elig_targets"] if isinstance(r["elig_targets"], list) else _parse_list(str(r["elig_targets"])),
            dtype=np.int32,
        )
        tgt_cats = np.asarray(
            r["target_cats"] if isinstance(r["target_cats"], list) else _parse_list(str(r["target_cats"])),
            dtype=np.int32,
        )
        seen = set(int(x) for x in seen_list)
        day = int(r["anchor_day"])
        bag_size = int(r["bag_size"])
        dem = demand_cache[day]

        # --- Category predictors ---
        # context bag counts
        ctx_counts = np.zeros(N_CATS_L2, dtype=np.float64)
        for it, kn in zip(ctx_items, ctx_known):
            if kn and int(it) >= 0:
                ctx_counts[int(item_cat[int(it)])] += 1.0
        ctx_prof = regularized_profile(ctx_counts, dem["cat_recent_dist"], CATEGORY_KAPPA)

        # static user profile through anchor
        tu = int(r["train_user_idx"])
        if tu >= 0:
            counts = user_cat[tu].copy()
            for d2, ii, _rt in val_by_user.get(tu, []):
                if d2 <= day:
                    counts[int(item_cat[ii])] += 1.0
                else:
                    break
            static_prof = regularized_profile(counts, dem["cat_recent_dist"], CATEGORY_KAPPA)
        else:
            # new user: only context + prior (no train history)
            static_prof = ctx_prof.copy()

        recent_prof = dem["cat_recent_dist"]

        # contextual association: mix source cats then apply transition
        if ctx_counts.sum() > 0:
            src_dist = ctx_counts / ctx_counts.sum()
            assoc_prof = src_dist @ cat_prob
            assoc_prof = assoc_prof / assoc_prof.sum()
        else:
            assoc_prof = recent_prof.copy()

        preds = {
            "recent_global_30d": recent_prof,
            "static_user_k50": static_prof,
            "context_bag_k50": ctx_prof,
            "contextual_association": assoc_prof,
        }
        familiar_hist = set()
        for it in seen:
            familiar_hist.add(int(item_cat[it]))
        is_novel_tgt = np.array([int(c) not in familiar_hist for c in tgt_cats.tolist()], dtype=bool)

        for name, prof in preds.items():
            met = category_logprob_metrics(prof, tgt_cats, recent_prof, ks=(3,))
            cat_methods[name].append(met)
            if is_novel_tgt.any():
                cat_by_novel[name]["novel"].append(
                    category_logprob_metrics(prof, tgt_cats[is_novel_tgt], recent_prof, ks=(3,))
                )
            if (~is_novel_tgt).any():
                cat_by_novel[name]["familiar"].append(
                    category_logprob_metrics(prof, tgt_cats[~is_novel_tgt], recent_prof, ks=(3,))
                )
            bucket = "multi" if bag_size >= 2 else "single"
            cat_by_bag[name][bucket].append(met)

        # --- Item graph coverage / variable budget ---
        # union of neighbors
        nbrs: Set[int] = set()
        nbrs_ge2: Set[int] = set()
        sources = [int(i) for i, kn in zip(ctx_items, ctx_known) if kn and int(i) >= 0]
        n_src_graph = 0
        for si in sources:
            start, end = user_mat.indptr[si], user_mat.indptr[si + 1]
            if start == end:
                continue
            n_src_graph += 1
            for c, s in zip(user_mat.indices[start:end].tolist(), user_mat.data[start:end].tolist()):
                if c in seen or c == si:
                    continue
                nbrs.add(int(c))
                if s >= 2:
                    nbrs_ge2.add(int(c))
        tgt_set = set(int(x) for x in targets.tolist())
        hit = len(tgt_set & nbrs)
        hit2 = len(tgt_set & nbrs_ge2)
        var_retrievable.append(hit / float(len(tgt_set)))
        var_retrievable_ge2.append(hit2 / float(len(tgt_set)))
        var_cand_sizes.append(len(nbrs))
        var_user_hit.append(1.0 if hit > 0 else 0.0)
        coverage_rows.append(
            {
                "has_source_in_graph": n_src_graph > 0,
                "n_neighbors_after_mask": len(nbrs),
                "n_neighbors_ge2": len(nbrs_ge2),
                "target_connected": hit > 0,
                "target_connected_ge2": hit2 > 0,
                "bag_size": bag_size,
                "n_sources": len(sources),
            }
        )

        # --- Fixed-budget retrieval ---
        max_k = max(CANDIDATE_BUDGETS)
        graph_full, gmeta = graph_candidates_for_context(
            ctx_items, ctx_known, norm_mat, user_mat, seen, max_k, min_user_support=1
        )
        for k in CANDIDATE_BUDGETS:
            rec_recent = mask_topk(dem["order_recent"], seen, k)
            rec_exp = mask_topk(dem["order_exp"], seen, k)
            rec_graph = graph_full[:k].copy()
            # pad shortfall already as -1
            if gmeta["n_candidate_neighbors"] < k:
                # keep shortfall
                pass
            rec_comb, cmeta = combine_graph_and_demand(graph_full, dem["order_recent"], seen, k)
            methods = {
                "recent_30d": rec_recent,
                "exp_hl30d": rec_exp,
                "graph": rec_graph,
                "combined": rec_comb,
            }
            if knn is not None:
                methods["itemknn"] = itemknn_candidates(ctx_items, ctx_known, knn, seen, k)

            for m, rec in methods.items():
                rc = recall_at_k(rec, targets, k)
                recall_rows[k][m].append(rc)
                hit_any[k][m].append(1.0 if rc > 0 else 0.0)
                for it in rec.tolist():
                    if it >= 0:
                        unique_cands[k][m].add(int(it))
            shortfall[k]["graph"].append(int(np.sum(rec_graph < 0)))
            shortfall[k]["combined"].append(cmeta["shortfall"])

            # exclusive / lost vs recent_30d at this k
            gset = set(int(x) for x in rec_graph.tolist() if x >= 0)
            dset = set(int(x) for x in rec_recent.tolist() if x >= 0)
            exclusive_ctx[k] += len((tgt_set & gset) - dset)
            lost_replacing[k] += len((tgt_set & dset) - gset)

    def _sum_cat(mets: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not mets:
            return {"n": 0}
        keys = [k for k in mets[0] if k.startswith("cat_") or k.startswith("logprob")]
        out = {"n": len(mets)}
        for k in keys:
            vals = np.asarray([m[k] for m in mets if m.get(k) is not None and np.isfinite(m[k])], dtype=np.float64)
            out[k] = float(vals.mean()) if vals.size else None
        # target-weighted logprob approx: already macro over targets within user then macro users
        return out

    stage_b2 = {}
    for name, mets in cat_methods.items():
        stage_b2[name] = {
            "overall": _sum_cat(mets),
            "novel_target_categories": _sum_cat(cat_by_novel[name]["novel"]),
            "familiar_target_categories": _sum_cat(cat_by_novel[name]["familiar"]),
            "single_item_context": _sum_cat(cat_by_bag[name]["single"]),
            "multi_item_context": _sum_cat(cat_by_bag[name]["multi"]),
        }

    cov = coverage_rows
    stage_c2 = {
        "n_contexts": len(cov),
        "frac_contexts_with_source_in_graph": float(np.mean([c["has_source_in_graph"] for c in cov])),
        "frac_contexts_with_supported_neighbors": float(
            np.mean([c["n_neighbors_after_mask"] > 0 for c in cov])
        ),
        "neighbors_after_mask": {
            "mean": float(np.mean([c["n_neighbors_after_mask"] for c in cov])),
            "median": float(np.median([c["n_neighbors_after_mask"] for c in cov])),
            "p90": float(np.quantile([c["n_neighbors_after_mask"] for c in cov], 0.9)),
        },
        "frac_targets_connected_any_support": float(np.mean(var_user_hit)),
        "target_level_connected_share": float(
            np.mean([c["target_connected"] for c in cov])
        ),  # user-level any
        "frac_users_target_connected_ge2_user_support": float(
            np.mean([c["target_connected_ge2"] for c in cov])
        ),
        "by_bag_size": {
            "single": {
                "n": sum(1 for c in cov if c["bag_size"] == 1),
                "frac_with_neighbors": float(
                    np.mean([c["n_neighbors_after_mask"] > 0 for c in cov if c["bag_size"] == 1])
                ),
            },
            "multi": {
                "n": sum(1 for c in cov if c["bag_size"] >= 2),
                "frac_with_neighbors": float(
                    np.mean([c["n_neighbors_after_mask"] > 0 for c in cov if c["bag_size"] >= 2])
                )
                if any(c["bag_size"] >= 2 for c in cov)
                else None,
            },
        },
    }

    # Target-level retrieval fraction for variable budget
    # Recompute properly at target level
    tgt_total = sum(len(r["elig_targets"] if isinstance(r["elig_targets"], list) else _parse_list(str(r["elig_targets"]))) for r in cohort)
    stage_c3 = {
        "label": "variable-budget graph-neighbor retrieval (NOT Recall@K)",
        "macro_per_user_recall": float(np.mean(var_retrievable)),
        "macro_per_user_recall_support_ge2": float(np.mean(var_retrievable_ge2)),
        "frac_users_with_at_least_one_retrievable_target": float(np.mean(var_user_hit)),
        "candidate_set_size": {
            "mean": float(np.mean(var_cand_sizes)),
            "median": float(np.median(var_cand_sizes)),
            "p90": float(np.quantile(var_cand_sizes, 0.9)),
            "max": float(np.max(var_cand_sizes)),
        },
        "n_targets_denominator_users": len(cohort),
        "note": "Large neighbor unions may trivially recover targets; not comparable to fixed-K.",
    }

    stage_d = {"budgets": {}, "primary_k": PRIMARY_RECALL_K}
    for k in CANDIDATE_BUDGETS:
        block = {}
        for m, vals in recall_rows[k].items():
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            block[m] = {
                "macro_recall": float(arr.mean()),
                "frac_contexts_with_hit": float(np.mean(hit_any[k][m])),
                "unique_recommended_candidates": len(unique_cands[k][m]),
            }
        block["graph_mean_shortfall"] = float(np.mean(shortfall[k]["graph"]))
        block["combined_mean_shortfall"] = float(np.mean(shortfall[k]["combined"]))
        block["targets_recovered_exclusively_by_graph_vs_recent30d"] = exclusive_ctx[k]
        block["targets_lost_replacing_recent30d_with_graph"] = lost_replacing[k]
        # net incremental recall combined vs recent
        a = np.asarray(recall_rows[k]["combined"], dtype=np.float64)
        b = np.asarray(recall_rows[k]["recent_30d"], dtype=np.float64)
        c = np.asarray(recall_rows[k]["exp_hl30d"], dtype=np.float64)
        strongest = b if b.mean() >= c.mean() else c
        strong_name = "recent_30d" if b.mean() >= c.mean() else "exp_hl30d"
        block["incremental_combined_vs_recent30d"] = paired_bootstrap_ci(a, b)
        block["incremental_combined_vs_exp_hl30d"] = paired_bootstrap_ci(a, c)
        block["incremental_combined_vs_strongest_global"] = {
            "strongest": strong_name,
            **paired_bootstrap_ci(a, strongest),
        }
        block["incremental_graph_vs_recent30d"] = paired_bootstrap_ci(
            np.asarray(recall_rows[k]["graph"], dtype=np.float64), b
        )
        if recall_rows[k]["itemknn"]:
            block["incremental_itemknn_vs_recent30d"] = paired_bootstrap_ci(
                np.asarray(recall_rows[k]["itemknn"], dtype=np.float64), b
            )
        stage_d["budgets"][str(k)] = block

    # Supported-context subgroup at K=100
    supported_idx = [i for i, c in enumerate(cov) if c["n_neighbors_after_mask"] > 0]
    if supported_idx:
        sub = {}
        for m in ("recent_30d", "exp_hl30d", "graph", "combined"):
            arr = np.asarray(recall_rows[PRIMARY_RECALL_K][m], dtype=np.float64)[supported_idx]
            sub[m] = float(arr.mean())
        stage_d["supported_context_subgroup_recall_at_100"] = {
            "n": len(supported_idx),
            "macro_recall": sub,
            "note": "Do not use alone to claim overall predictive utility",
        }

    out = {
        "stage": "B_C_D",
        "declaration_sha256": decl["declaration_sha256"],
        "runtime_sec": time.time() - t0,
        "peak_rss_bytes": peak_rss_bytes(),
        "guard_blocked_count": guard_blocked_count(),
        "association_estimation": {
            "n_complete_contexts": assoc["n_complete_contexts"],
            "n_complete_with_targets": assoc["n_complete_with_targets"],
            "n_directional_pairs": assoc["n_directional_pairs"],
            "last_ok_anchor": assoc["last_ok_anchor"],
            "horizon_days": assoc["horizon_days"],
        },
        "stage_b1_category_associations": stage_b1,
        "stage_b2_category_prediction": stage_b2,
        "stage_c1_item_association_support": support_rep,
        "stage_c2_context_coverage": stage_c2,
        "stage_c3_variable_budget_retrieval": stage_c3,
        "stage_d_fixed_budget_retrieval": stage_d,
        "demand_temporal_check": {
            "sample_day": sample_day,
            "independent_recompute_matches_cache": True,
        },
        "optional_itemknn_evaluated": knn is not None,
    }

    # Persist sparse matrices for Stage E
    sparse.save_npz(RESULTS_DIR / "item_assoc_user_support.npz", user_mat)
    sparse.save_npz(RESULTS_DIR / "item_assoc_norm_user.npz", norm_mat)
    np.savez_compressed(
        RESULTS_DIR / "category_assoc.npz",
        cat_trans=cat_trans,
        cat_prob=cat_prob,
        dest_prior=p0,
    )
    write_json(RESULTS_DIR / "stage_bcd_results.json", out)

    # Quick console summary
    k100 = stage_d["budgets"]["100"]
    summary = {
        "cat_logprob": {m: stage_b2[m]["overall"].get("logprob_macro") for m in stage_b2},
        "pairs": support_rep.get("n_pairs"),
        "frac_support_ge2": support_rep.get("frac_support_ge_2"),
        "coverage_frac_with_neighbors": stage_c2["frac_contexts_with_supported_neighbors"],
        "var_macro_recall": stage_c3["macro_per_user_recall"],
        "recall100": {m: k100[m]["macro_recall"] for m in ("recent_30d", "exp_hl30d", "graph", "combined") if m in k100},
        "combined_vs_strongest": k100["incremental_combined_vs_strongest_global"]["obs_diff"],
        "combined_vs_strongest_ci": k100["incremental_combined_vs_strongest_global"]["ci95_diff"],
        "runtime_sec": out["runtime_sec"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
