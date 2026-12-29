"""Interaction sets: training and validation loss per epoch from the logs, and how often a peptide or protein is seen with both labels. Run in the work folder."""
import re, glob
from collections import defaultdict
T = defaultdict(list)
for f in sorted(glob.glob("logs/pp*_*.log") + glob.glob("logs/helmlow_*.log")):
    cur = []
    for l in open(f, errors="ignore"):
        m = re.search(r"\[EPOCH (\d+)\] Train Loss: ([\d.]+), Val Loss: ([\d.]+)", l)
        if m: cur.append((int(m[1]), float(m[2]), float(m[3])))
        m = re.match(r"\[done\] (\S+) (PpI|PpI_ba) fold(\d) (\S+) epochs=(\d+)", l)
        if m: T[(m[1], m[2])].append((m[3], m[4], cur)); cur = []
for k in sorted(T):
    if k[1] == "PpI": print(k[0]); [print("   fold", f, s, " | ".join(f"epoch {e}: train {a:.3f} valid {b:.3f}" for e, a, b in c)) for f, s, c in sorted(T[k])]
import pandas as pd
D = "data/PepBenchData-50/PpI/"; d = pd.DataFrame({"pep": pd.read_csv(D + "pep_fasta.csv")["feature"], "prot": pd.read_csv(D + "prot_fasta.csv")["feature"], "y": pd.read_csv(D + "label.csv").iloc[:, -1].astype(int)})
g = d.groupby("pep")["y"].agg(["size", "mean"]); h = d.groupby("prot")["y"].agg(["size", "mean"]); print("pairs", len(d), "peptides", len(g), "proteins", len(h), "| share of pairs whose peptide is seen with both labels", round(d.pep.isin(g[(g["mean"] > 0) & (g["mean"] < 1)].index).mean(), 3), "| protein seen with both labels", round(d.prot.isin(h[(h["mean"] > 0) & (h["mean"] < 1)].index).mean(), 3)); print(g["size"].describe().round(1).to_dict())
