"""Select the Stage A anchor with the predeclared rule and record Stage B's two configurations.

Writes experiments/electronics/m2a_2/stage_b_anchor.json (exclusive creation) BEFORE any Stage B training.
Rule: max full-precision Rule B NDCG@10 among valid, non-degenerate, meaningful Stage A runs;
exact ties -> lower rank -> lower run number.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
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

from m2a2_lib import RANDOM_REFERENCE_NDCG10  # noqa: E402
from train_m2a2 import load_declaration, stage_a_configs  # noqa: E402


def main() -> None:
    d = load_declaration()
    diag = json.loads((HERE / "results/diag_stageA.json").read_text())
    rows = []
    for run, c in zip(range(1, 7), stage_a_configs(d)):
        e = diag["configs"].get(c.config_id, {"status": "missing"})
        row = {"run": run, "config_id": c.config_id, "rank": c.rank, "status": e.get("status")}
        if e.get("status") == "ok" and "ranking" in e:
            nd = e["ranking"]["rule_b"]["metrics"]["ndcg_at_10"]
            degenerate = e["degeneracy"]["degenerate"]
            meaningful = (not degenerate) and nd >= 10 * RANDOM_REFERENCE_NDCG10
            row.update(ndcg_at_10_rule_b=nd, degenerate=degenerate, meaningful=meaningful,
                       degeneracy_flags={k: v for k, v in e["degeneracy"].items() if k.startswith("D")})
        rows.append(row)
    eligible = [r for r in rows if r.get("meaningful")]
    out = {"declaration_sha256": d["declaration_sha256"], "benchmark_id": d["benchmark_id"], "stage_a_table": rows}
    if not eligible:
        out["status"] = "skipped_no_valid_non_degenerate_stage_a_configuration"
    else:
        best = min(eligible, key=lambda r: (-r["ndcg_at_10_rule_b"], r["rank"], r["run"]))
        anchor = next(c for c in stage_a_configs(d) if c.config_id == best["config_id"])
        out.update(
            status="anchor_selected", anchor_run=best["run"], anchor_config_id=anchor.config_id,
            anchor_ndcg_at_10_rule_b=best["ndcg_at_10_rule_b"],
            exact_tie_with_another_run=sum(r["ndcg_at_10_rule_b"] == best["ndcg_at_10_rule_b"] for r in eligible) > 1,
            run_7_config_id=replace(anchor, max_iter=30).config_id,
            run_8_config_id=replace(anchor, rank=32).config_id,
            note="anchor fixed here; not to be redefined after observing run 7 or 8",
        )
    with open(HERE / "stage_b_anchor.json", "x") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    print(json.dumps({k: v for k, v in out.items() if k != "stage_a_table"}, indent=1))
    for r in rows:
        print(r["run"], r["config_id"], r.get("ndcg_at_10_rule_b"), "degenerate" if r.get("degenerate") else "ok")


if __name__ == "__main__":
    main()
