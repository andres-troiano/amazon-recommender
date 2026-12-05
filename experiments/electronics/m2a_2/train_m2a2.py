"""M2a.2 training driver (run inside the Docker/Spark image).

  python experiments/electronics/m2a_2/train_m2a2.py A                 # the six declared Stage A configurations
  python experiments/electronics/m2a_2/train_m2a2.py B                 # runs 7 and 8, from stage_b_anchor.json

Uses the existing `src.models.als_protocol.run_training` (one Spark session per configuration,
failures recorded, non-overwriting artifacts). Verifies the declaration hash first.
"""

from __future__ import annotations

import hashlib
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



REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from src.models.als_protocol import FAMILY_IMPLICIT, GLOBAL_SEED, AlsConfig, run_training  # noqa: E402

DIR = REPO / "experiments/electronics/m2a_2"


def load_declaration() -> dict:
    d = json.loads((DIR / "design_declaration.json").read_text())
    claimed = d.pop("declaration_sha256")
    if hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest() != claimed:
        raise SystemExit("design_declaration.json was modified after declaration")
    d["declaration_sha256"] = claimed
    return d


def stage_a_configs(d: dict) -> list[AlsConfig]:
    out = [AlsConfig(FAMILY_IMPLICIT, c["rank"], c["regParam"], c["alpha"], max_iter=c["maxIter"], seed=GLOBAL_SEED)
           for c in d["stage_a"]["configurations"]]
    assert [c.config_id for c in out] == [c["config_id"] for c in d["stage_a"]["configurations"]]
    return out


def stage_b_configs(d: dict) -> list[AlsConfig]:
    a = json.loads((DIR / "stage_b_anchor.json").read_text())
    if a["declaration_sha256"] != d["declaration_sha256"]:
        raise SystemExit("stage_b_anchor.json refers to a different declaration")
    if a["status"] != "anchor_selected":
        raise SystemExit(f"Stage B skipped: {a['status']}")
    anchor = next(c for c in stage_a_configs(d) if c.config_id == a["anchor_config_id"])
    run7 = replace(anchor, max_iter=30)
    run8 = replace(anchor, rank=32)
    assert (run7.config_id, run8.config_id) == (a["run_7_config_id"], a["run_8_config_id"])
    return [run7, run8]


def main() -> int:
    stage = sys.argv[1]
    d = load_declaration()
    cfgs = stage_a_configs(d) if stage == "A" else stage_b_configs(d)
    print("benchmark_id", d["benchmark_id"], "configs", [c.config_id for c in cfgs], flush=True)
    results = run_training(
        REPO / "data/processed/protocol_v1", REPO / "artifacts/protocol_v1/factors", d["benchmark_id"],
        repo_root=REPO, configs=cfgs,
    )
    for r in results:
        print(r["config"]["config_id"], r["status"], r.get("timings_sec", {}).get("fit"), r.get("failure"), flush=True)
    return 0 if all(r["status"] == "ok" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
