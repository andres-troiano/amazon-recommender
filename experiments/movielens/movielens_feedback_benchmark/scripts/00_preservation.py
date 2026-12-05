#!/usr/bin/env python3
"""Hash key Electronics and MovieLens pilot trees before benchmark execution."""

from __future__ import annotations

import json
import sys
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


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib_bench import (
    ELECTRONICS_ARTIFACTS_DIR,
    ELECTRONICS_PROTOCOL_DIR,
    ML1M_DATA_DIR,
    ML1M_PILOT_ART_DIR,
    REPO,
    RESULTS_DIR,
    git_status_summary,
    sha256_tree,
    write_json,
)

PRESERVATION_ROOTS = [
    ELECTRONICS_PROTOCOL_DIR,
    ELECTRONICS_ARTIFACTS_DIR,
    REPO / "experiments/electronics/m2b/results",
    REPO / "experiments/electronics/electronics_final_experimental_closure",
    ML1M_DATA_DIR,
    ML1M_PILOT_ART_DIR / "factors",
    ML1M_PILOT_ART_DIR / "runs",
    REPO / "docs/local/m5_1_movielens_pilot_report.md",
]


def main() -> None:
    files: dict = {}
    for root in PRESERVATION_ROOTS:
        if not root.exists():
            raise FileNotFoundError(f"Preservation root missing: {root}")
        files.update(sha256_tree(root))

    out_path = RESULTS_DIR / "preservation_before.json"
    payload = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": git_status_summary(),
        "roots": [str(p.relative_to(REPO)) for p in PRESERVATION_ROOTS],
        "file_count": len(files),
        "files": files,
    }
    write_json(out_path, payload, overwrite=False)
    print(f"Recorded preservation_before.json: {len(files)} files -> {out_path}")


if __name__ == "__main__":
    main()