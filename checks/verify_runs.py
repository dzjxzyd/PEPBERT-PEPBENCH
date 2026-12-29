"""Check every saved run. Run in the root of the repository: python checks/verify_runs.py

1. the score in fold_k.json can be computed again from the saved predictions in fold_k.test.npz (single-peptide sets; the interaction runs saved no predictions)
2. all models were tested on the same peptides (same labels in the same order; models that skipped unreadable peptides are listed)
3. every attempt that ended in an error (.error) has a result from a later attempt
4. every model has five runs per data set
"""
import json, os
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

R = Path("results"); differ, flat, not_finite, labels, count = [], [], [], defaultdict(lambda: defaultdict(list)), Counter()
runs = sorted(R.glob("single/*/*/fold_*.json"))
for p in runs:
    r = json.loads(p.read_text()); z = np.load(str(p).replace(".json", ".test.npz")) if Path(str(p).replace(".json", ".test.npz")).exists() else None
    model, data = p.parent.parent.name, p.parent.name; count[(model, data)] += 1
    if z is None: count["no predictions saved: " + model] += 1; continue
    y, s = z["y"].astype(float).ravel(), z["score" if "score" in z.files else "pred"].astype(float).ravel()
    m = "roc-auc" if "roc-auc" in r["test"] else "mae"; v = roc_auc_score(y, s) if m == "roc-auc" else np.abs(y - s).mean()
    if abs(v - r["test"][m]) > 1e-4: differ.append((str(p), m, float(v), r["test"][m]))
    if not np.isfinite(s).all(): not_finite.append(str(p))
    if s.std() < 0.01: flat.append((f"{model}/{data}/fold {r['fold']}", round(r["test"][m], 3)))
    labels[(data, r["fold"])][(len(y), y.round(4).tobytes())].append(model)
checked = sum(len(m) for d in labels.values() for m in d.values())
print(f"{len(runs)} single-peptide runs, {checked} with saved predictions")
print(f"1. score differs from the saved predictions: {len(differ)}", differ[:5]); print(f"   predictions that are not finite: {len(not_finite)}; almost constant predictions (std < 0.01): {len(flat)}"); [print("     ", *f) for f in flat]
odd = {k: [(n, m) for (n, _), m in v.items()] for k, v in labels.items() if len(v) > 1}; print(f"2. test sets that are not the same for all models: {len(odd)}", list(odd.items())[:3])
err = sorted(R.rglob("*.error")); alone = [str(e) for e in err if not e.with_suffix(".json").exists()]; print(f"3. attempts that ended in an error: {len(err)}; without a later result: {len(alone)}", alone[:5])
last = Counter(e.read_text().strip().splitlines()[-1].split(":")[0] for e in err); print("   kinds of error:", dict(last))
few = [k for k, n in count.items() if isinstance(k, tuple) and n != 5]; print(f"4. model and data set pairs: {sum(isinstance(k, tuple) for k in count)}; with other than five runs: {few}"); print("  ", {k: n for k, n in count.items() if isinstance(k, str)})
ppi = Counter(p.parent.parent.name for p in R.glob("ppi/*/*/fold_*.json")); print("interaction runs:", dict(ppi))
