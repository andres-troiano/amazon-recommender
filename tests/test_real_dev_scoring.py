"""Real-data smoke test of the scoring + metrics engine on the DEVELOPMENT snapshot only.

Uses deterministic synthetic factors (NOT model performance) on a 1,500-user slice of Rule A.
The Final/Test snapshot is never loaded here.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.evaluation import (
    FactorArtifacts,
    evaluate_ranking,
    load_evaluation_snapshot,
    recommend_cohort,
    validate_factors,
)
from src.evaluation.scoring import SOURCE_MODEL, SOURCE_USER_FALLBACK

N_USERS = 1500


@pytest.mark.real_data
def test_dev_snapshot_scoring_smoke_with_synthetic_factors(repo_root: Path):
    snap_dir = repo_root / "data/processed/protocol_v1/snapshots/dev_train_to_val"
    if not snap_dir.exists():
        pytest.skip("Dev snapshot not materialized")
    snap = load_evaluation_snapshot(snap_dir)
    assert snap.snapshot_id == "dev_train_to_val"
    h = snap.history

    c = snap.cohorts["rule_a"]
    end = int(c.target_indptr[N_USERS])
    sub = replace(
        c,
        user_indices=c.user_indices[:N_USERS],
        eval_user_ids=c.eval_user_ids[:N_USERS],
        target_indptr=c.target_indptr[: N_USERS + 1],
        target_item_indices=c.target_item_indices[:end],
        num_unseen_candidates=c.num_unseen_candidates[:N_USERS],
        activity_bins=c.activity_bins[:N_USERS],
        hist_pos_counts=c.hist_pos_counts[:N_USERS],
    )
    snap = replace(snap, cohorts={**snap.cohorts, "rule_a": sub})

    rng = np.random.default_rng(7)
    has_u = (h.user_hist_pos >= 1) & (rng.random(h.num_users) > 0.05)
    has_i = rng.random(h.num_items) > 0.02
    u_rows, i_rows = rng.permutation(np.flatnonzero(has_u)), rng.permutation(np.flatnonzero(has_i))
    art = FactorArtifacts(
        snapshot_id=snap.snapshot_id,
        mapping_version=h.mapping_version,
        user_indices=u_rows.astype(np.int32),
        user_factors=(rng.standard_normal((u_rows.size, 16)) * 0.3).astype(np.float32),
        item_indices=i_rows.astype(np.int32),
        item_factors=(rng.standard_normal((i_rows.size, 16)) * 0.3).astype(np.float32),
    )
    vf = validate_factors(art, h, snap.snapshot_id)
    recs = recommend_cohort(h, snap.snapshot_id, sub, vf, "synthetic")
    res = evaluate_ranking(snap, recs)  # validates alignment, padding, duplicates and seen items

    assert res["support"]["num_users"] == N_USERS
    assert (recs.sources[recs.items >= 0] != -1).all() and (recs.items >= 0).all()
    assert set(np.unique(recs.sources)) <= {SOURCE_MODEL, SOURCE_USER_FALLBACK}
    for k in (5, 10, 20):
        assert 0.0 <= res["metrics"][f"precision_at_{k}"] <= res["references"][f"oracle_precision_at_{k}"]
        assert 0.0 <= res["metrics"][f"recall_at_{k}"] <= 1.0
        assert 0.0 <= res["metrics"][f"ndcg_at_{k}"] <= 1.0
    assert 0.0 < res["metrics"]["catalog_coverage_at_10"] <= 1.0
    cov = res["factor_coverage"]
    assert cov["users_with_factor"] == int(recs.user_has_factor.sum())
    assert res["fallback"]["per_k"]["20"]["user_fallback_slots"] == 20 * int((~recs.user_has_factor).sum())
