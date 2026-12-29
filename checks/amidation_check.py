import csv, json, re
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
D = Path("data/PepBenchData-50"); AA = set("ACDEFGHIKLMNPQRSTVWY")
def mono(b): return re.findall(r"\[[^\]]*\]|[^.\[\]]+", b)
for n in ("nc-antibacterial", "nc-antifungal", "nc-antimicrobial", "nc-hemolytic"):
    helm = [r["feature"] for r in csv.DictReader(open(D / n / "helm.csv"))]; lab = list(csv.DictReader(open(D / n / "label.csv")))
    y = np.array([float(list(r.values())[-1]) for r in lab]).astype(int)
    M = [[m for b in re.findall(r"\{(.*?)\}\$|\{(.*?)\}\|", h) for x in b if x for m in mono(x)] for h in helm]
    nonstd = np.array([sum(m not in AA for m in ms) for ms in M]); am = np.array([ms[-1] in ("am", "[am]") for ms in M]).astype(int); bond = np.array(["$PEPTIDE" in h for h in helm]).astype(int)
    plain = (nonstd == 0) & (bond == 0); folds = json.load(open(D / n / "ecfp_split.json")); folds = folds if isinstance(folds, list) else [folds[k] for k in sorted(folds)]
    auc = lambda s: np.mean([100 * roc_auc_score(y[f["test"]], s[f["test"]]) for f in folds[:5]])
    print(f"{n}: plain natural linear peptides {plain.mean():.2f} of all (pos {plain[y==1].mean():.2f}, neg {plain[y==0].mean():.2f}) | amidated end: pos {am[y==1].mean():.2f} neg {am[y==0].mean():.2f}")
    print(f"   ROC-AUC on the paper's test splits from one feature: amidated end {auc(am):.1f}, any non-standard unit {auc((nonstd > 0).astype(int)):.1f}, cyclic/bridged {auc(bond):.1f}")
    c = Counter(m for ms in M for m in set(ms) if m not in AA); print("   most common non-standard units:", c.most_common(8))
