"""Stage B Step 2: Train and export the 3 declared MovieLens Implicit ALS configs in Spark."""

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
            "Write new runs to artifacts/experiment_runtime/movielens/<namespace>/<run_id>/ "
            "(guidance only; alternate output roots are not implemented)."
        )


_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.models.als_protocol import AlsConfig, run_training

M5_1_DIR = Path("experiments/movielens/m5_1")


def main() -> None:
    decl = json.loads((M5_1_DIR / "pilot_declaration.json").read_text(encoding="utf-8"))
    ns = decl["namespaces"]
    configs = [
        AlsConfig(
            family=c["family"],
            rank=int(c["rank"]),
            reg_param=float(c["reg_param"]),
            alpha=float(c["alpha"]),
            max_iter=int(c["max_iter"]),
            seed=int(c["seed"]),
        )
        for c in decl["als_configs"]
    ]
    t0 = time.perf_counter()
    manifests = run_training(
        protocol_dir=Path(ns["protocol_dir"]),
        factors_root=Path(ns["factors_root"]),
        benchmark_id=decl["pilot_id"],
        snapshot_id=decl["snapshot_id"],
        repo_root=Path("."),
        configs=configs,
        allow_final=False,
    )
    elapsed = time.perf_counter() - t0
    summary = {
        "pilot_id": decl["pilot_id"],
        "declaration_sha256": decl["declaration_sha256"],
        "snapshot_id": decl["snapshot_id"],
        "total_wall_sec": round(elapsed, 3),
        "configs": [
            {
                "config_id": m["config"]["config_id"],
                "status": m["status"],
                "timings_sec": m.get("timings_sec"),
                "factor_coverage": m.get("factor_coverage"),
                "validation": m.get("validation"),
                "resources_after_fit": m.get("resources_after_fit"),
                "resources_end": m.get("resources_end"),
                "factors_sha256": m.get("artifact", {}).get("factors_sha256"),
            }
            for m in manifests
        ],
    }
    _refuse_overwrite((M5_1_DIR / "als_train_summary.json"), kind="file")
    (M5_1_DIR / "als_train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "pilot_id": decl["pilot_id"],
        "total_wall_sec": summary["total_wall_sec"],
        "statuses": {c["config_id"]: c["status"] for c in summary["configs"]},
    }, indent=2))


if __name__ == "__main__":
    main()
