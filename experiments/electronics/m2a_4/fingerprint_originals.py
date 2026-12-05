"""Fingerprint (sha256 + size + mtime) every earlier experimental artifact before M2a.4 starts.

  PYTHONPATH=. uv run python experiments/electronics/m2a_4/fingerprint_originals.py write  <out.json>
  PYTHONPATH=. uv run python experiments/electronics/m2a_4/fingerprint_originals.py verify <before.json>

Covers the M1.x .. M2a.3 reports and result directories, every pre-existing run, factor and graph artifact, the
Development snapshot and the M2a.3 code. The Final/Test snapshot directory is only `stat`-ed; its contents are
never opened. New M2a.4 outputs are additions and are not part of the "before" record.
"""

from __future__ import annotations

import hashlib
import json
import os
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



REPO = Path(__file__).resolve().parents[3]
HASHED_ROOTS = [
    REPO / "artifacts/protocol_v1/factors",
    REPO / "artifacts/protocol_v1/itemknn",
    REPO / "artifacts/protocol_v1/runs",
    REPO / "experiments/electronics/m1_2", REPO / "experiments/electronics/m2a", REPO / "experiments/electronics/m2a_1", REPO / "experiments/electronics/m2a_2", REPO / "experiments/electronics/m2a_3",
    REPO / "data/processed/protocol_v1/snapshots/dev_train_to_val",
]
HASHED_FILES = [REPO / f"docs/local/{n}" for n in ("evaluation_protocol.md", "m1_2_completion_report.md", "m2a_completion_report.md", "m2a_1_completion_report.md", "m2a_2_completion_report.md", "m2a_3_completion_report.md")] + [
    REPO / "data/processed/protocol_v1/dataset_manifest.json",
] + [REPO / p for p in ("src/models/als_protocol.py", "src/models/itemknn.py", "src/evaluation/itemknn_benchmark.py", "src/evaluation/scoring.py", "src/evaluation/metrics.py", "src/evaluation/snapshots.py", "src/evaluation/baselines.py", "tests/test_itemknn.py", "tests/test_als_protocol.py")]
STAT_ONLY_ROOTS = [REPO / "data/processed/protocol_v1/snapshots/final_trainval_to_test"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _iter_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for f in sorted(filenames):
            yield Path(dirpath) / f


def collect() -> dict:
    hashed, stat_only = {}, {}
    files = [f for r in HASHED_ROOTS if r.exists() for f in _iter_files(r)] + [f for f in HASHED_FILES if f.exists()]
    for f in files:
        rel = str(f.relative_to(REPO))
        if rel not in hashed:
            st = f.stat()
            hashed[rel] = {"sha256": sha256_file(f), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}
    for r in STAT_ONLY_ROOTS:
        for f in _iter_files(r):
            st = f.stat()
            stat_only[str(f.relative_to(REPO))] = {"bytes": st.st_size, "mtime_ns": st.st_mtime_ns}
    return {"hashed": hashed, "stat_only_final_test": stat_only}


def main() -> int:
    mode, path = sys.argv[1], Path(sys.argv[2])
    if mode == "write":
        data = collect()
        data["num_hashed"], data["num_stat_only"] = len(data["hashed"]), len(data["stat_only_final_test"])
        with open(path, "x") as fh:
            json.dump(data, fh, indent=1, sort_keys=True)
        print(f"wrote {path}: {data['num_hashed']} hashed files, {data['num_stat_only']} stat-only Final/Test files")
        return 0
    before = json.loads(path.read_text())
    changed = [r for r, rec in before["hashed"].items() if (REPO / r).exists() and sha256_file(REPO / r) != rec["sha256"]]
    missing = [r for r in before["hashed"] if not (REPO / r).exists()]
    final_changed = [r for r, rec in before["stat_only_final_test"].items() if not (REPO / r).exists() or ((REPO / r).stat().st_size, (REPO / r).stat().st_mtime_ns) != (rec["bytes"], rec["mtime_ns"])]
    out = {"checked_hashed": len(before["hashed"]), "changed": changed, "missing": missing, "checked_final_test_stat_only": len(before["stat_only_final_test"]), "final_test_changed": final_changed}
    print(json.dumps(out, indent=1))
    return 0 if not (changed or missing or final_changed) else 2


if __name__ == "__main__":
    sys.exit(main())
