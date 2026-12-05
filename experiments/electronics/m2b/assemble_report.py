"""Fill the report template with the generated tables (results/analysis_tables.md)."""
import re
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/."
        )

H = Path(__file__).resolve().parent
blocks = [b.strip() for b in (H / "results" / "analysis_tables.md").read_text().split("\n\n**") if b.strip()]
blocks = [b if b.startswith("**") else "**" + b for b in blocks]
# a block is a title line + its table (+ optional notes up to the next title)
tpl = (H / "report_template.md").read_text()
def sub(m):
    key = m.group(1)
    hits = [i for i, b in enumerate(blocks) if b[2:].startswith(key)]
    if len(hits) != 1:
        raise SystemExit(f"placeholder {key!r}: {len(hits)} matches")
    return blocks[hits[0]]
out = re.sub(r"<<TABLE:(.+?)>>", sub, tpl)
# Public migration: do not write into the private docs/local/ archive.
# Emit a generated report beside the experiment namespace; refuse overwrite.
out_path = H / "m2b_completion_report.generated.md"
_refuse_overwrite(out_path, kind="report")
out_path.write_text(out)
print(len(out))
