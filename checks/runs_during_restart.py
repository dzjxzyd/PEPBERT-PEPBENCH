import json, os, glob, datetime
from pathlib import Path
T0 = datetime.datetime(2026, 12, 28, 16, 42, 14).timestamp()   # the moment the scheduler cleared locks and temp folders
R = Path("results/single")
for m in sorted(p.name for p in R.iterdir()):
    runs = []
    for j in R.glob(f"{m}/*/fold_*.json"):
        d = json.loads(j.read_text()); end = j.stat().st_mtime; runs.append((end - d["total_seconds"], end, d["dataset"], d["fold"]))
    cross = [r for r in runs if r[0] < T0 < r[1]]
    print(f"{m:24s} runs {len(runs):3d}  started before and ended after 16:42:14: {len(cross)}", [f"{r[2]}/{r[3]}" for r in cross][:14] if m.startswith("PepBERT-small") else "")
print()
# sizes and what is left for the two slow models
import csv
n = {}
for f in glob.glob("data/PepBenchData-50/*/label.csv"):
    n[f.split("/")[2]] = sum(1 for _ in open(f)) - 1
for m in ("HELM-BERT", "PepLand", "PepLand-frozen"):
    from collections import Counter
    done = Counter(j.parent.name for j in R.glob(f"{m}/*/fold_*.json"))
    names = sorted({p.name for p in R.glob("HELM-BERT/*")} | {p.name for p in R.glob("PepLand-frozen/*")}, key=lambda d: -n[d])
    left = {d: 5 - done[d] for d in names if done[d] < 5}
    print(m, "left", sum(left.values()), "| rows x runs left", sum(n[d] * k for d, k in left.items()))
    if m != "HELM-BERT": print("   ", {d: (n[d], k) for d, k in left.items()})
print("epochs and seconds per epoch, PepLand:", [(json.loads(j.read_text())["dataset"], json.loads(j.read_text())["fold"], len(json.loads(j.read_text())["val_loss"]), round(json.loads(j.read_text())["train_seconds"] / len(json.loads(j.read_text())["val_loss"]))) for j in sorted(R.glob("PepLand/*/fold_*.json"))])
