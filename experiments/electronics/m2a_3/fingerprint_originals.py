"""Fingerprint (sha256 + size + mtime) every earlier experimental artifact before M2a.3 starts.

Usage:
  PYTHONPATH=. uv run python experiments/electronics/m2a_3/fingerprint_originals.py write  <out.json>
  PYTHONPATH=. uv run python experiments/electronics/m2a_3/fingerprint_originals.py verify <before.json>

Covers the M1.x / M2a / M2a.1 / M2a.2 reports and result directories, every pre-existing run and factor
artifact, and the Development snapshot. The Final/Test snapshot directory is only `stat`-ed (size, mtime);
its contents are never opened. New M2a.3 runs/artifacts are additions and are not in the "before" record.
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
    REPO / "artifacts/protocol_v1/factors",  # M2a and M2a.2 factor artifacts
    REPO / "artifacts/protocol_v1/runs",  # all pre-existing runs (new M2a.3 runs are added later)
    REPO / "experiments/electronics/m1_2",
    REPO / "experiments/electronics/m2a",
    REPO / "experiments/electronics/m2a_1",
    REPO / "experiments/electronics/m2a_2",
    REPO / "data/processed/protocol_v1/snapshots/dev_train_to_val",
]
HASHED_FILES = [
    REPO / "docs/local/evaluation_protocol.md",
    REPO / "docs/local/m1_2_completion_report.md",
    REPO / "docs/local/m2a_completion_report.md",
    REPO / "docs/local/m2a_1_completion_report.md",
    REPO / "docs/local/m2a_2_completion_report.md",
    REPO / "data/processed/protocol_v1/dataset_manifest.json",
    REPO / "src/models/als_protocol.py",
    REPO / "tests/test_als_protocol.py",
]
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
        if rel in hashed:
            continue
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
        data["num_hashed"] = len(data["hashed"])
        data["num_stat_only"] = len(data["stat_only_final_test"])
        with open(path, "x") as fh:  # exclusive: never overwrite a fingerprint record
            json.dump(data, fh, indent=1, sort_keys=True)
        print(f"wrote {path}: {data['num_hashed']} hashed files, {data['num_stat_only']} stat-only Final/Test files")
        return 0
    before = json.loads(path.read_text())
    changed, missing = [], []
    for rel, rec in before["hashed"].items():
        p = REPO / rel
        if not p.exists():
            missing.append(rel)
        elif sha256_file(p) != rec["sha256"]:
            changed.append(rel)
    final_changed = []
    for rel, rec in before["stat_only_final_test"].items():
        p = REPO / rel
        if not p.exists() or (p.stat().st_size, p.stat().st_mtime_ns) != (rec["bytes"], rec["mtime_ns"]):
            final_changed.append(rel)
    out = {
        "checked_hashed": len(before["hashed"]), "changed": changed, "missing": missing,
        "checked_final_test_stat_only": len(before["stat_only_final_test"]), "final_test_changed": final_changed,
    }
    print(json.dumps(out, indent=1))
    return 0 if not (changed or missing or final_changed) else 2


if __name__ == "__main__":
    sys.exit(main())
