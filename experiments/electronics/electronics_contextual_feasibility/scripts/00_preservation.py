#!/usr/bin/env python3
"""Record and verify preservation checksums for protected prior artifacts."""

from __future__ import annotations

import argparse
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
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/ "
            "(guidance only; alternate output roots are not implemented)."
        )

from typing import Dict

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib import (
    ARTIFACTS_DIR,
    DEMAND_DIR,
    HEADROOM_DIR,
    ML1M_ART_DIR,
    ML1M_DATA_DIR,
    PROTOCOL_DIR,
    REFORM_DIR,
    REPO,
    RESULTS_DIR,
    git_status_summary,
    sha256_file,
    write_json,
)

PRESERVATION_PATHS = [
    PROTOCOL_DIR,
    ARTIFACTS_DIR,
    REPO / "experiments/electronics/m2b/results",
    REPO / "docs/local/m2b_completion_report.md",
    REPO / "docs/local/amazon_electronics_experimental_closure.md",
    REPO / "docs/local/electronics_reformulation_signal_discovery_report.md",
    REFORM_DIR / "results",
    REFORM_DIR / "declarations",
    REPO / "docs/local/electronics_demand_aware_personalization_report.md",
    DEMAND_DIR / "results",
    DEMAND_DIR / "declarations",
    REPO / "docs/local/electronics_category_to_item_headroom_report.md",
    HEADROOM_DIR / "results",
    HEADROOM_DIR / "declarations",
    ML1M_DATA_DIR,
    ML1M_ART_DIR,
    REPO / "docs/local/m5_1_movielens_pilot_report.md",
    REPO / "src",
    REPO / "tests",
]


def snapshot_hashes() -> Dict[str, Dict[str, object]]:
    files: Dict[str, Dict[str, object]] = {}
    for p in PRESERVATION_PATHS:
        if p.is_file():
            rel = str(p.relative_to(REPO))
            files[rel] = {"size": p.stat().st_size, "sha256": sha256_file(p)}
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and ".DS_Store" not in f.name and "__pycache__" not in f.parts:
                    rel = str(f.relative_to(REPO))
                    files[rel] = {"size": f.stat().st_size, "sha256": sha256_file(f)}
    return files


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    out_path = RESULTS_DIR / "preservation_baseline.json"
    current = snapshot_hashes()

    if not args.verify:
        payload = {
            "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git": git_status_summary(),
            "file_count": len(current),
            "files": current,
        }
        write_json(out_path, payload, overwrite=False)
        print(f"Recorded preservation baseline: {len(current)} files -> {out_path}")
        return

    baseline = json.loads(out_path.read_text())
    expected = baseline["files"]
    missing = sorted(set(expected) - set(current))
    added = sorted(set(current) - set(expected))
    changed = sorted(k for k in set(expected) & set(current) if expected[k] != current[k])
    report = {
        "verified_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "expected_count": len(expected),
        "current_count": len(current),
        "missing": missing,
        "added": added,
        "changed": changed,
        "all_preserved": not (missing or added or changed),
        "git": git_status_summary(),
    }
    write_json(RESULTS_DIR / "preservation_verification.json", report, overwrite=False)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("missing", "added", "changed")},
            indent=2,
        )
    )
    if missing or added or changed:
        print(f"missing={len(missing)} added={len(added)} changed={len(changed)}")
    if not report["all_preserved"]:
        raise SystemExit("Preservation check FAILED")


if __name__ == "__main__":
    main()
