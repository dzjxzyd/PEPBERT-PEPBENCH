"""PpI_ba: error of always guessing the training median or mean. Run in the work folder."""
import json, numpy as np, pandas as pd
from pathlib import Path
D = Path("data/PepBenchData-50")
s = json.load(open(D / "PpI_ba/protein_mmseqs_cold_split.json")); y = pd.read_csv(D / "PpI_ba/label.csv").iloc[:, -1].astype(float).to_numpy()
print(type(s), list(s)[:6] if isinstance(s, dict) else len(s)); r = []
for k in sorted(s, key=str)[:5]:
    v = s[k]; tr, te = np.array(v["train"]), np.array(v["test"]); r.append((np.abs(y[te] - np.median(y[tr])).mean(), np.abs(y[te] - y[tr].mean()).mean()))
print("PpI_ba MAE of always guessing the training median / mean:", [tuple(round(float(q), 3) for q in x) for x in r], "average", np.mean(r, 0).round(3))
