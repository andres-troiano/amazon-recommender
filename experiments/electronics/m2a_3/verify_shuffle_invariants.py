"""Full (all Rule B users) check of the shuffled-history invariants: recipient seen mask, identity, donor bins."""

from __future__ import annotations

import json
import sys

import numpy as np

from m2a3_lib import ANCHOR_FILE, REPO, RESULTS, load_declaration, load_snapshot

from src.evaluation.itemknn_benchmark import SHUFFLE_SEED, shuffled_history_donors
from src.evaluation.reporting import write_json_once
from src.models.itemknn import load_graph, load_positive_history, recommend_itemknn_cohort

decl = load_declaration()
snap = load_snapshot()
h, rb = snap.history, snap.cohorts["rule_b"]
a = json.loads(ANCHOR_FILE.read_text())
sa = json.loads((RESULTS / "stage_A.json").read_text())
graph = load_graph(REPO / a["graph_artifact_dir"], h.num_items, a["anchor_max_neighbors"], a["anchor_shrinkage"])
assert graph.fingerprint() == a["graph_fingerprint"]
ph = load_positive_history(h)
donors, info = shuffled_history_donors(rb, h, SHUFFLE_SEED)
hl = 365.0  # the selected (best) configuration itemknn_L200_g10_hl365
recs, _ = recommend_itemknn_cohort(h, snap.snapshot_id, rb, ph, graph, "shuffled_check", half_life_days=hl, donor_users=donors)
n = rb.user_indices.size
bad_seen = 0
for r in range(n):
    u = int(rb.user_indices[r])
    seen = set(h.seen_indices[h.seen_indptr[u] : h.seen_indptr[u + 1]].tolist())
    if seen.intersection(x for x in recs.items[r].tolist() if x >= 0):
        bad_seen += 1
out = {
    "users": n,
    "users_with_a_recommended_item_in_recipient_seen_mask": bad_seen,
    "fixed_points": int((donors == rb.user_indices).sum()),
    "donor_in_same_activity_bin_for_all_users": bool(np.array_equal(h.user_activity_bins[donors], rb.activity_bins)),
    "donor_histories_nonempty_for_all_users": bool((np.diff(ph.indptr)[donors] > 0).all()),
    "recipient_identity_preserved": bool(np.array_equal(recs.eval_user_ids, rb.eval_user_ids) and np.array_equal(recs.user_indices, rb.user_indices)),
    "donor_is_permutation_of_cohort": info["is_permutation_of_cohort"],
    "max_donor_history_timestamp_before_cutoff": bool(all(ph.timestamps[ph.indptr[d] : ph.indptr[d + 1]].max() < ph.cutoff_unix for d in donors[:5000].tolist())),
}
assert out["users_with_a_recommended_item_in_recipient_seen_mask"] == 0
write_json_once(RESULTS / "shuffle_invariants_full_check.json", out)
print(json.dumps(out, indent=1))
sys.exit(0)
