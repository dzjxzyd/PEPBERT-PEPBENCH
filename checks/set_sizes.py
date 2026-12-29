"""Rows, split sizes and rows used in our runs for the modified sets and two others. Run in the work folder."""
import csv, json
from pathlib import Path
D = Path("data/PepBenchData-50")
for d in ("nc-antibacterial", "nc-antifungal", "nc-antimicrobial", "nc-hemolytic", "nc-cpp_pampa", "antioxidant", "PpI"):
    n = sum(1 for _ in csv.DictReader(open(D / d / "label.csv"))); r = json.load(open(next(Path("results").glob(f"*/*/{d}/fold_0.json"))))
    for f in sorted((D / d).glob("*split*.json")):
        s = json.load(open(f)); s = s if isinstance(s, list) else [s[k] for k in sorted(s)]; x = s[0]; i = x["train"] + x["valid"] + x["test"]
        print(f"{d:18s} rows {n:6d} | {f.name:34s} fold 0: {len(i)} entries, {len(set(i))} different, largest {max(i)} | used in our runs {sum(r['n'])}")
