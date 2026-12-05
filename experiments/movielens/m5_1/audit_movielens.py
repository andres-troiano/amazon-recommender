"""Stage A descriptive audit for MovieLens 1M and temporal split feasibility.

Computes:
1. Raw archive and file inventory + SHA-256 / MD5 verification + README expectations.
2. Core-field contract check on ratings.dat (0 malformed lines, whole-star 1..5,
   integer epoch seconds, 0 duplicate (user_id, item_id) pairs).
3. Interaction, user, item, rating, sparsity, popularity-concentration, and
   temporal density statistics (monthly + daily + user active span).
4. Descriptive temporal split audit for frozen `ml1m_g1` cutoffs:
   - T1 = 975715200 (2000-12-02T00:00:00Z)
   - T2 = 978134400 (2000-12-30T00:00:00Z)
   including tie-counts at boundaries, window lengths, warm/cold quadrants,
   Rule A / Rule B / cold-user populations, target density, candidate pool counts,
   oracle precision, analytical Random references, activity bins, and warm rating-pair counts.

Strictly descriptive only — does not fit models or generate recommendations.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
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

from typing import Any, Dict, List, Tuple

import numpy as np

RAW_DIR = Path("data/raw/movielens_1m")
ML1M_DIR = RAW_DIR / "ml-1m"
OUT_JSON = Path("experiments/movielens/m5_1/data_audit.json")

T1 = 975715200  # 2000-12-02T00:00:00Z
T2 = 978134400  # 2000-12-30T00:00:00Z
POS_THRESHOLD = 4.0
RECENT_DAYS = 90
ACTIVITY_BINS = ("1-2", "3-4", "5-9", "10-19", "20+")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _utc_iso(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _quantiles(arr: np.ndarray) -> Dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "count": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "min": float(a.min()),
        "p01": float(np.percentile(a, 1)),
        "p05": float(np.percentile(a, 5)),
        "p10": float(np.percentile(a, 10)),
        "p25": float(np.percentile(a, 25)),
        "p50": float(np.percentile(a, 50)),
        "p75": float(np.percentile(a, 75)),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
    }


def _gini(counts: np.ndarray) -> float:
    x = np.sort(np.asarray(counts, dtype=np.float64))
    n = x.size
    if n == 0 or x.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x) / (n * np.sum(x))) - (n + 1.0) / n)


def _bin_label(n: int) -> str:
    if n <= 2:
        return "1-2"
    if n <= 4:
        return "3-4"
    if n <= 9:
        return "5-9"
    if n <= 19:
        return "10-19"
    return "20+"


def _analytical_random_refs(cand_counts: np.ndarray, target_counts: np.ndarray) -> Dict[str, Any]:
    """Analytical Random expectations and Oracle Precision for K in {5, 10, 20}."""
    ks = (5, 10, 20)
    out: Dict[str, Any] = {"num_users": int(cand_counts.size)}
    c = cand_counts.astype(np.float64)
    r = target_counts.astype(np.float64)
    for k in ks:
        eff_k = np.minimum(float(k), c)
        oracle_p = np.minimum(float(k), r) / float(k)
        rand_p = (eff_k * r) / (float(k) * c)
        rand_r = eff_k / c
        # Exact analytical expectation of NDCG@K under uniform random permutation:
        # E[DCG@K] = (|R_u| / |C_u|) * sum_{j=1..min(K, |C_u|)} 1 / log2(j + 1)
        # Since every candidate position j has marginal hit probability |R_u| / |C_u|.
        disc = 1.0 / np.log2(np.arange(1, k + 1, dtype=np.float64) + 1.0)
        cum_disc = np.cumsum(disc)
        # eff_k >= 1 always here unless c == 0
        dcg_exp = np.where(c > 0, (r / c) * cum_disc[np.maximum(eff_k.astype(np.int64) - 1, 0)], 0.0)
        m_hits = np.minimum(k, target_counts.astype(np.int64))
        idcg = np.array([cum_disc[m - 1] if m > 0 else 1.0 for m in m_hits], dtype=np.float64)
        rand_ndcg = dcg_exp / idcg
        out[f"k={k}"] = {
            "oracle_precision": float(oracle_p.mean()),
            "analytical_random_precision": float(rand_p.mean()),
            "analytical_random_recall": float(rand_r.mean()),
            "analytical_random_ndcg": float(rand_ndcg.mean()),
        }
    return out


def _describe_snapshot_stage(
    name: str,
    cutoff_unix: int,
    h_mask: np.ndarray,
    e_mask: np.ndarray,
    u_arr: np.ndarray,
    i_arr: np.ndarray,
    r_arr: np.ndarray,
    t_arr: np.ndarray,
) -> Dict[str, Any]:
    hu, hi, hr, ht = u_arr[h_mask], i_arr[h_mask], r_arr[h_mask], t_arr[h_mask]
    eu, ei, er, et = u_arr[e_mask], i_arr[e_mask], r_arr[e_mask], t_arr[e_mask]

    h_users_set = set(hu.tolist())
    h_items_set = set(hi.tolist())
    h_pos_mask = hr >= POS_THRESHOLD
    h_pos_users_set = set(hu[h_pos_mask].tolist())

    recent_lo = cutoff_unix - RECENT_DAYS * 86400
    recent_mask = h_pos_mask & (ht >= recent_lo) & (ht < cutoff_unix)
    recent_items_set = set(hi[recent_mask].tolist())

    # User seen items and total/positive history counts in H
    user_seen: Dict[int, set[int]] = {}
    user_hist_total: Counter[int] = Counter()
    user_hist_pos: Counter[int] = Counter()
    for uu, ii, rr in zip(hu.tolist(), hi.tolist(), hr.tolist()):
        user_seen.setdefault(uu, set()).add(ii)
        user_hist_total[uu] += 1
        if rr >= POS_THRESHOLD:
            user_hist_pos[uu] += 1

    # Quadrant classification on E
    quad_all = Counter()
    quad_pos = Counter()
    seen_overlap_all = 0
    seen_overlap_pos = 0
    eval_user_targets: Dict[int, List[int]] = {}
    cold_user_targets: Dict[int, List[int]] = {}
    eval_active_users = set(eu.tolist())
    warm_active_users = {uu for uu in eval_active_users if uu in h_users_set}
    cold_active_users = eval_active_users - warm_active_users

    for uu, ii, rr in zip(eu.tolist(), ei.tolist(), er.tolist()):
        wu = uu in h_users_set
        wi = ii in h_items_set
        qkey = f"{'warm' if wu else 'cold'}_user__{'warm' if wi else 'cold'}_item"
        quad_all[qkey] += 1
        is_pos = rr >= POS_THRESHOLD
        if is_pos:
            quad_pos[qkey] += 1
        in_seen = wu and (ii in user_seen[uu])
        if in_seen:
            seen_overlap_all += 1
            if is_pos:
                seen_overlap_pos += 1
        if is_pos and wi and not in_seen:
            if wu:
                eval_user_targets.setdefault(uu, []).append(ii)
            else:
                cold_user_targets.setdefault(uu, []).append(ii)

    rule_a_users = sorted(eval_user_targets.keys())
    rule_b_users = [uu for uu in rule_a_users if uu in h_pos_users_set]
    zero_pos_users = [uu for uu in rule_a_users if uu not in h_pos_users_set]
    cold_users = sorted(cold_user_targets.keys())

    catalog_size = len(h_items_set)

    def cohort_summary(users: List[int], targets_map: Dict[int, List[int]], is_warm: bool) -> Dict[str, Any]:
        if not users:
            return {"num_users": 0}
        t_counts = np.array([len(targets_map[uu]) for uu in users], dtype=np.int64)
        c_counts = np.array(
            [catalog_size - len(user_seen[uu]) if is_warm else catalog_size for uu in users],
            dtype=np.int64,
        )
        dens = t_counts.astype(np.float64) / c_counts.astype(np.float64)
        bin_counts = Counter(_bin_label(user_hist_total[uu]) if is_warm else "0" for uu in users)
        out: Dict[str, Any] = {
            "num_users": int(len(users)),
            "num_targets": int(t_counts.sum()),
            "targets_per_user": _quantiles(t_counts),
            "candidates_per_user": _quantiles(c_counts),
            "target_density_per_user": _quantiles(dens),
            "aggregate_target_density": float(t_counts.sum() / c_counts.sum()),
            "references": _analytical_random_refs(c_counts, t_counts),
        }
        if is_warm:
            hp = np.array([user_hist_pos[uu] for uu in users], dtype=np.int64)
            ht_arr = np.array([user_hist_total[uu] for uu in users], dtype=np.int64)
            out["hist_total_per_user"] = _quantiles(ht_arr)
            out["hist_pos_per_user"] = _quantiles(hp)
            out["activity_bins"] = {b: int(bin_counts.get(b, 0)) for b in ACTIVITY_BINS}
        return out

    return {
        "stage_name": name,
        "cutoff_unix": int(cutoff_unix),
        "cutoff_utc": _utc_iso(cutoff_unix),
        "history": {
            "rows": int(h_mask.sum()),
            "pos_rows": int(h_pos_mask.sum()),
            "pos_share": float(h_pos_mask.mean()),
            "num_users": int(len(h_users_set)),
            "num_pos_users": int(len(h_pos_users_set)),
            "num_items": int(catalog_size),
            "num_pos_items": int(len(set(hi[h_pos_mask].tolist()))),
            "recent_90d_rows": int(((ht >= recent_lo) & (ht < cutoff_unix)).sum()),
            "recent_90d_pos_rows": int(recent_mask.sum()),
            "recent_90d_pos_items": int(len(recent_items_set)),
            "recent_90d_item_share": float(len(recent_items_set) / catalog_size),
            "min_ts_unix": int(ht.min()),
            "max_ts_unix": int(ht.max()),
            "min_ts_utc": _utc_iso(int(ht.min())),
            "max_ts_utc": _utc_iso(int(ht.max())),
        },
        "evaluation_window": {
            "rows": int(e_mask.sum()),
            "pos_rows": int((er >= POS_THRESHOLD).sum()),
            "min_ts_unix": int(et.min()),
            "max_ts_unix": int(et.max()),
            "min_ts_utc": _utc_iso(int(et.min())),
            "max_ts_utc": _utc_iso(int(et.max())),
            "observed_span_days": float((int(et.max()) - int(cutoff_unix)) / 86400.0),
            "active_users": int(len(eval_active_users)),
            "warm_active_users": int(len(warm_active_users)),
            "cold_active_users": int(len(cold_active_users)),
            "warm_users_without_eligible_target": int(len(warm_active_users) - len(rule_a_users)),
            "cold_users_without_eligible_target": int(len(cold_active_users) - len(cold_users)),
            "quadrants_all_ratings": dict(quad_all),
            "quadrants_positive_ratings": dict(quad_pos),
            "seen_overlap_all_ratings": int(seen_overlap_all),
            "seen_overlap_positive_ratings": int(seen_overlap_pos),
            "warm_rating_pairs": int(quad_all.get("warm_user__warm_item", 0)),
        },
        "cohorts": {
            "rule_a": cohort_summary(rule_a_users, eval_user_targets, is_warm=True),
            "rule_b": cohort_summary(rule_b_users, eval_user_targets, is_warm=True),
            "zero_positive_rule_a_users": int(len(zero_pos_users)),
            "cold_users": cohort_summary(cold_users, cold_user_targets, is_warm=False),
        },
    }


def main() -> None:
    zip_path = RAW_DIR / "ml-1m.zip"
    md5_text = (RAW_DIR / "ml-1m.zip.md5").read_text(encoding="utf-8").strip()
    expected_md5 = md5_text.split("=")[-1].strip().split()[0]
    observed_md5 = md5_file(zip_path)
    if observed_md5 != expected_md5:
        raise RuntimeError(f"MD5 mismatch: expected {expected_md5}, got {observed_md5}")

    file_inventory = {}
    for rel in ["README", "movies.dat", "ratings.dat", "users.dat"]:
        p = ML1M_DIR / rel
        raw_bytes = p.read_bytes()
        file_inventory[rel] = {
            "path": str(p),
            "bytes": int(p.stat().st_size),
            "lines": int(raw_bytes.count(b"\n")),
            "sha256": sha256_file(p),
        }

    # Parse movies.dat and users.dat line counts (descriptive only; never used as model features)
    movie_ids = set()
    for line in (ML1M_DIR / "movies.dat").read_text(encoding="latin-1").splitlines():
        parts = line.split("::")
        if len(parts) != 3:
            raise RuntimeError(f"Malformed movies.dat line: {line!r}")
        movie_ids.add(int(parts[0]))

    user_file_ids = set()
    for line in (ML1M_DIR / "users.dat").read_text(encoding="latin-1").splitlines():
        parts = line.split("::")
        if len(parts) != 5:
            raise RuntimeError(f"Malformed users.dat line: {line!r}")
        user_file_ids.add(int(parts[0]))

    # Parse ratings.dat completely and verify data contract
    u_list: List[int] = []
    i_list: List[int] = []
    r_list: List[float] = []
    t_list: List[int] = []
    malformed = 0
    seen_pairs: set[Tuple[int, int]] = set()
    duplicate_pairs = 0
    with open(ML1M_DIR / "ratings.dat", "r", encoding="latin-1") as fh:
        for line in fh:
            s = line.rstrip("\r\n")
            parts = s.split("::")
            if len(parts) != 4:
                malformed += 1
                continue
            uid = int(parts[0])
            iid = int(parts[1])
            rat = float(parts[2])
            ts = int(parts[3])
            if rat not in (1.0, 2.0, 3.0, 4.0, 5.0):
                raise RuntimeError(f"Unexpected rating value {rat}")
            if (uid, iid) in seen_pairs:
                duplicate_pairs += 1
            seen_pairs.add((uid, iid))
            u_list.append(uid)
            i_list.append(iid)
            r_list.append(rat)
            t_list.append(ts)

    if malformed or duplicate_pairs:
        raise RuntimeError(f"Data contract violation: malformed={malformed}, duplicate_pairs={duplicate_pairs}")

    u_arr = np.asarray(u_list, dtype=np.int64)
    i_arr = np.asarray(i_list, dtype=np.int64)
    r_arr = np.asarray(r_list, dtype=np.float64)
    t_arr = np.asarray(t_list, dtype=np.int64)

    n_rows = int(u_arr.size)
    uniq_u, u_counts = np.unique(u_arr, return_counts=True)
    uniq_i, i_counts = np.unique(i_arr, return_counts=True)
    pos_mask = r_arr >= POS_THRESHOLD

    rating_counts = {str(int(k)): int((r_arr == float(k)).sum()) for k in range(1, 6)}
    rating_shares = {k: float(v / n_rows) for k, v in rating_counts.items()}

    # Item popularity concentration (over 3,706 rated items)
    i_sorted = np.sort(i_counts)[::-1]
    n_items_rated = int(uniq_i.size)
    pop_shares = {}
    for pct in (1, 5, 10, 20):
        top_n = max(1, int(np.floor(n_items_rated * (pct / 100.0))))
        pop_shares[f"top_{pct}pct"] = {
            "num_items": top_n,
            "interaction_count": int(i_sorted[:top_n].sum()),
            "interaction_share": float(i_sorted[:top_n].sum() / n_rows),
        }

    # Timestamp granularity & temporal density (monthly)
    n_unique_ts = int(np.unique(t_arr).size)
    midnight_share = float((t_arr % 86400 == 0).mean())
    month_counts: Counter[str] = Counter()
    year_counts: Counter[str] = Counter()
    for ts in t_arr.tolist():
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        month_counts[dt.strftime("%Y-%m")] += 1
        year_counts[dt.strftime("%Y")] += 1

    # User active span (max_ts - min_ts per user)
    u_min_ts: Dict[int, int] = {}
    u_max_ts: Dict[int, int] = {}
    for uu, ts in zip(u_arr.tolist(), t_arr.tolist()):
        if uu not in u_min_ts or ts < u_min_ts[uu]:
            u_min_ts[uu] = ts
        if uu not in u_max_ts or ts > u_max_ts[uu]:
            u_max_ts[uu] = ts
    spans_days = np.array([(u_max_ts[uu] - u_min_ts[uu]) / 86400.0 for uu in uniq_u.tolist()], dtype=np.float64)
    first_ts = np.array([u_min_ts[uu] for uu in uniq_u.tolist()], dtype=np.int64)

    # Split masks for frozen ml1m_g1
    train_mask = t_arr < T1
    val_mask = (t_arr >= T1) & (t_arr < T2)
    test_mask = t_arr >= T2
    trainval_mask = train_mask | val_mask

    audit = {
        "provenance": {
            "source_page": "https://grouplens.org/datasets/movielens/1m/",
            "archive_url": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
            "md5_url": "https://files.grouplens.org/datasets/movielens/ml-1m.zip.md5",
            "readme_url": "https://files.grouplens.org/datasets/movielens/ml-1m-README.txt",
            "dataset_version": "ml-1m (GroupLens stable MovieLens 1M release)",
            "archive_bytes": int(zip_path.stat().st_size),
            "archive_md5_expected": expected_md5,
            "archive_md5_observed": observed_md5,
            "archive_sha256": sha256_file(zip_path),
            "raw_file_inventory": file_inventory,
            "citation": (
                "F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: "
                "History and Context. ACM Transactions on Interactive Intelligent Systems "
                "(TiiS) 5, 4, Article 19 (December 2015), 19 pages. DOI=10.1145/2827872"
            ),
            "license_summary": (
                "Research use only; no stated/implied UMN or GroupLens endorsement; "
                "acknowledge via citation; no redistribution without permission; "
                "no commercial or revenue-bearing use without permission."
            ),
            "readme_expected": {
                "ratings": 1_000_209,
                "users": 6_040,
                "movies_approx": 3_900,
                "min_ratings_per_user": 20,
                "rating_scale": "whole-star 1..5",
                "timestamp_semantics": "Unix epoch seconds as returned by time(2) (rating submission time, not consumption time)",
            },
        },
        "data_contract_and_totals": {
            "total_interactions": n_rows,
            "malformed_lines": malformed,
            "duplicate_user_item_pairs": duplicate_pairs,
            "unique_users_in_ratings": int(uniq_u.size),
            "unique_users_in_users_dat": int(len(user_file_ids)),
            "users_match_exact": bool(set(uniq_u.tolist()) == user_file_ids),
            "unique_items_in_ratings": n_items_rated,
            "unique_items_in_movies_dat": int(len(movie_ids)),
            "unrated_movies_in_movies_dat": int(len(movie_ids - set(uniq_i.tolist()))),
            "rated_items_missing_from_movies_dat": int(len(set(uniq_i.tolist()) - movie_ids)),
            "density_over_rated_catalog": float(n_rows / (uniq_u.size * n_items_rated)),
            "sparsity_over_rated_catalog": float(1.0 - n_rows / (uniq_u.size * n_items_rated)),
            "density_over_movies_dat": float(n_rows / (uniq_u.size * len(movie_ids))),
            "sparsity_over_movies_dat": float(1.0 - n_rows / (uniq_u.size * len(movie_ids))),
            "rating_counts": rating_counts,
            "rating_shares": rating_shares,
            "rating_mean": float(r_arr.mean()),
            "rating_std": float(r_arr.std()),
            "positive_count_ge4": int(pos_mask.sum()),
            "positive_share_ge4": float(pos_mask.mean()),
            "user_activity": _quantiles(u_counts),
            "user_activity_gini": _gini(u_counts),
            "item_activity": _quantiles(i_counts),
            "item_activity_gini": _gini(i_counts),
            "popularity_concentration": pop_shares,
        },
        "temporal_profile": {
            "min_ts_unix": int(t_arr.min()),
            "max_ts_unix": int(t_arr.max()),
            "min_ts_utc": _utc_iso(int(t_arr.min())),
            "max_ts_utc": _utc_iso(int(t_arr.max())),
            "total_span_days": float((int(t_arr.max()) - int(t_arr.min())) / 86400.0),
            "unique_timestamps": n_unique_ts,
            "midnight_utc_share": midnight_share,
            "year_counts": dict(sorted(year_counts.items())),
            "year_shares": {k: float(v / n_rows) for k, v in sorted(year_counts.items())},
            "month_counts": dict(sorted(month_counts.items())),
            "user_active_span_days": _quantiles(spans_days),
            "users_span_lt_1_day": int((spans_days < 1.0).sum()),
            "users_span_lt_1_hour": int((spans_days < (1.0 / 24.0)).sum()),
            "users_joined_in_2000": int((first_ts < 978307200).sum()),
        },
        "retrospective_selection_diagnostics": {
            "global_min_user_ratings": int(u_counts.min()),
            "users_with_lt20_before_t1_among_train_users": int(
                sum(1 for c in Counter(u_arr[train_mask].tolist()).values() if c < 20)
            ),
            "users_with_lt20_before_t2_among_trainval_users": int(
                sum(1 for c in Counter(u_arr[trainval_mask].tolist()).values() if c < 20)
            ),
        },
        "split_ml1m_g1": {
            "t1_unix": T1,
            "t1_utc": _utc_iso(T1),
            "t2_unix": T2,
            "t2_utc": _utc_iso(T2),
            "rows_exact_at_t1": int((t_arr == T1).sum()),
            "rows_exact_at_t2": int((t_arr == T2).sum()),
            "conservation_verified": bool(int(train_mask.sum() + val_mask.sum() + test_mask.sum()) == n_rows),
            "partitions": {
                "train": {
                    "rows": int(train_mask.sum()),
                    "share": float(train_mask.mean()),
                    "min_utc": _utc_iso(int(t_arr[train_mask].min())),
                    "max_utc": _utc_iso(int(t_arr[train_mask].max())),
                    "window_days_to_cutoff": float((T1 - int(t_arr[train_mask].min())) / 86400.0),
                    "pos_share": float(pos_mask[train_mask].mean()),
                    "rating_mean": float(r_arr[train_mask].mean()),
                },
                "val": {
                    "rows": int(val_mask.sum()),
                    "share": float(val_mask.mean()),
                    "min_utc": _utc_iso(int(t_arr[val_mask].min())),
                    "max_utc": _utc_iso(int(t_arr[val_mask].max())),
                    "window_days": float((T2 - T1) / 86400.0),
                    "pos_share": float(pos_mask[val_mask].mean()),
                    "rating_mean": float(r_arr[val_mask].mean()),
                },
                "test": {
                    "rows": int(test_mask.sum()),
                    "share": float(test_mask.mean()),
                    "min_utc": _utc_iso(int(t_arr[test_mask].min())),
                    "max_utc": _utc_iso(int(t_arr[test_mask].max())),
                    "window_days_observed": float((int(t_arr[test_mask].max()) - T2) / 86400.0),
                    "pos_share": float(pos_mask[test_mask].mean()),
                    "rating_mean": float(r_arr[test_mask].mean()),
                },
            },
            "snapshots_descriptive": {
                "ml1m_dev_train_to_val": _describe_snapshot_stage(
                    "ml1m_dev_train_to_val", T1, train_mask, val_mask, u_arr, i_arr, r_arr, t_arr
                ),
                "ml1m_final_trainval_to_test": _describe_snapshot_stage(
                    "ml1m_final_trainval_to_test", T2, trainval_mask, test_mask, u_arr, i_arr, r_arr, t_arr
                ),
            },
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    _refuse_overwrite(OUT_JSON, kind="file")
    OUT_JSON.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Stage A audit JSON -> {OUT_JSON}")
    print(
        f"Train={audit['split_ml1m_g1']['partitions']['train']['rows']} "
        f"Val={audit['split_ml1m_g1']['partitions']['val']['rows']} "
        f"Test={audit['split_ml1m_g1']['partitions']['test']['rows']}"
    )
    dev = audit["split_ml1m_g1"]["snapshots_descriptive"]["ml1m_dev_train_to_val"]
    fin = audit["split_ml1m_g1"]["snapshots_descriptive"]["ml1m_final_trainval_to_test"]
    print(
        f"Dev RuleB={dev['cohorts']['rule_b']['num_users']} (targets={dev['cohorts']['rule_b']['num_targets']}), "
        f"RuleA={dev['cohorts']['rule_a']['num_users']}, Cold={dev['cohorts']['cold_users']['num_users']}, "
        f"WarmPairs={dev['evaluation_window']['warm_rating_pairs']}"
    )
    print(
        f"Final RuleB={fin['cohorts']['rule_b']['num_users']} (targets={fin['cohorts']['rule_b']['num_targets']}), "
        f"RuleA={fin['cohorts']['rule_a']['num_users']}, Cold={fin['cohorts']['cold_users']['num_users']}, "
        f"WarmPairs={fin['evaluation_window']['warm_rating_pairs']}"
    )


if __name__ == "__main__":
    main()
