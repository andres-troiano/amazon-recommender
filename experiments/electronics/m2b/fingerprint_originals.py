"""Fingerprint (sha256 + size + mtime) every earlier experimental artifact before M2b starts, and verify afterwards.

  PYTHONPATH=. uv run python experiments/electronics/m2b/fingerprint_originals.py write  <out.json>
  PYTHONPATH=. uv run python experiments/electronics/m2b/fingerprint_originals.py verify <before.json>

Hashed: every pre-existing run / factor / graph / hybrid artifact, the Development snapshot, the Final snapshot HISTORY component,
the canonical dataset manifest and canonical data, all earlier reports and result directories (M0.1 .. M2a.4) and all source/test files.
Stat-only (never opened): the Final `evaluation/` directory, the split files (they contain held-out rows) and the raw data.
New M2b outputs are additions and are not part of the "before" record. `src/models/als_protocol.py` and
`tests/test_als_protocol.py` carry the declared M2b opt-in change and are recorded in their modified (declared) state.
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
PROTO = REPO / "data/processed/protocol_v1"
# Migrated public experiment trees (Stage 4b).
# IMPORTANT: frozen historical fingerprint JSON (e.g. results/original_fingerprints_before.json)
# records original docs/local paths and original script bytes from the execution era.
# HASHED_ROOTS below are for *new* fingerprint writes using the public tree; they must not be
# treated as the same identity as those historical records.
_ELECTRONICS = REPO / "experiments" / "electronics"
_MIGRATED_NS = ["m0_1", "m1_1b", "m1_2", "m2a", "m2a_1", "m2a_2", "m2a_3", "m2a_4"]
HASHED_ROOTS = [REPO / "artifacts/protocol_v1/factors", REPO / "artifacts/protocol_v1/itemknn", REPO / "artifacts/protocol_v1/runs", REPO / "artifacts/protocol_v1/hybrid",
                PROTO / "canonical", PROTO / "snapshots/dev_train_to_val", PROTO / "snapshots/final_trainval_to_test/history", REPO / "src", REPO / "tests"] + [
    _ELECTRONICS / name for name in _MIGRATED_NS if (_ELECTRONICS / name).is_dir()]
# Completion / protocol markdown remains in the private docs/local/ archive (historical replay dependency).
HASHED_FILES = sorted((REPO / "docs/local").glob("*.md")) + [PROTO / "dataset_manifest.json", PROTO / "snapshots/final_trainval_to_test/snapshot_manifest.json"]
STAT_ONLY_ROOTS = [PROTO / "snapshots/final_trainval_to_test/evaluation", PROTO / "splits", REPO / "data/raw"]

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _iter_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__", ".pytest_cache"))
        for f in sorted(filenames):
            if not f.endswith(".pyc"):
                yield Path(dirpath) / f


def collect() -> dict:
    hashed, stat_only = {}, {}
    for f in [f for r in HASHED_ROOTS if r.exists() for f in _iter_files(r)] + [f for f in HASHED_FILES if f.exists()]:
        rel = str(f.relative_to(REPO))
        if rel not in hashed:
            st = f.stat()
            hashed[rel] = {"sha256": sha256_file(f), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}
    for r in STAT_ONLY_ROOTS:
        for f in _iter_files(r):
            st = f.stat()
            stat_only[str(f.relative_to(REPO))] = {"bytes": st.st_size, "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns}
    return {"hashed": hashed, "stat_only_never_opened": stat_only}


def main() -> int:
    mode, path = sys.argv[1], Path(sys.argv[2])
    if mode == "write":
        data = collect()
        data["num_hashed"], data["num_stat_only"] = len(data["hashed"]), len(data["stat_only_never_opened"])
        with open(path, "x") as fh:
            json.dump(data, fh, indent=1, sort_keys=True)
        print(f"wrote {path}: {data['num_hashed']} hashed files, {data['num_stat_only']} stat-only files")
        return 0
    before = json.loads(path.read_text())
    changed = [r for r, rec in before["hashed"].items() if (REPO / r).exists() and sha256_file(REPO / r) != rec["sha256"]]
    missing = [r for r in before["hashed"] if not (REPO / r).exists()]
    stat_changed = [r for r, rec in before["stat_only_never_opened"].items()
                    if not (REPO / r).exists() or ((REPO / r).stat().st_size, (REPO / r).stat().st_mtime_ns, (REPO / r).stat().st_ctime_ns) != (rec["bytes"], rec["mtime_ns"], rec["ctime_ns"])]
    out = {"checked_hashed": len(before["hashed"]), "changed": changed, "missing": missing, "checked_stat_only": len(before["stat_only_never_opened"]), "stat_only_changed": stat_changed}
    print(json.dumps(out, indent=1))
    return 0 if not (changed or missing or stat_changed) else 2


if __name__ == "__main__":
    sys.exit(main())
