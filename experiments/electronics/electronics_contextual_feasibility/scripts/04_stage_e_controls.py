#!/usr/bin/env python3
"""Stage E controls — run only if Stage D shows useful incremental retrieval.

Given Stage D results (no incremental Recall@100 over updated global demand),
this script records the predeclared skip decision rather than expanding infrastructure.
"""

from __future__ import annotations

import json
import sys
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


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib import DECISION_ABS_RECALL100_PP, RESULTS_DIR, write_json


def main() -> None:
    bcd = json.loads((RESULTS_DIR / "stage_bcd_results.json").read_text())
    k100 = bcd["stage_d_fixed_budget_retrieval"]["budgets"]["100"]
    incr = k100["incremental_combined_vs_strongest_global"]
    obs = float(incr["obs_diff"])
    ci = incr["ci95_diff"]
    useful = obs >= DECISION_ABS_RECALL100_PP and ci[0] is not None and float(ci[0]) > 0

    out = {
        "stage": "E",
        "predeclared_gate": (
            "Run shuffled/earlier-context controls only if contextual retrieval produces "
            "useful incremental results over updated global demand"
        ),
        "gate_operationalization": {
            "abs_macro_recall100_improvement_threshold": DECISION_ABS_RECALL100_PP,
            "require_positive_exploratory_paired_interval": True,
            "observed_combined_vs_strongest_diff": obs,
            "observed_ci95_diff": ci,
            "strongest_global": incr["strongest"],
            "gate_passed": useful,
        },
        "E1_shuffled_context": {
            "executed": False,
            "reason": "Stage D gate not passed; incremental fixed-budget retrieval not demonstrated",
        },
        "E2_earlier_context": {
            "executed": False,
            "reason": "Stage D gate not passed; incremental fixed-budget retrieval not demonstrated",
        },
        "note": (
            "Skipping avoids expanding the milestone with control infrastructure that cannot "
            "alter the primary go/no-go on candidate retrieval. Category-level alignment is "
            "already assessed in Stage B against static and context-bag baselines."
        ),
    }
    write_json(RESULTS_DIR / "stage_e_controls.json", out)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
