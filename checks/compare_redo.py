"""How far the first PepBERT-small-UniParc runs (shared temp folders after 16:42) are from the clean rerun, run by run."""
import json, sys
from pathlib import Path

old, new = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for f in sorted(new.glob("*/fold_*.json")):
    g = old / f.parent.name / f.name
    if not g.exists(): continue
    a, b = json.loads(g.read_text()), json.loads(f.read_text()); k = "roc-auc" if "classification" in b["task"] else "mae"
    s = 100 if k == "roc-auc" else 1
    rows.append((abs(a["test"][k] - b["test"][k]) * s, f.parent.name, b["fold"], a["test"][k] * s, b["test"][k] * s, len(a["val_loss"]), len(b["val_loss"])))
rows.sort(reverse=True)
print(f"compared {len(rows)} runs; identical to 4 decimals: {sum(r[0] < 5e-5 for r in rows)}; within 0.01: {sum(r[0] < 0.01 for r in rows)}")
for r in rows[:15]: print("%8.4f  %-32s fold %d  first %8.4f  rerun %8.4f  epochs %d / %d" % r)
