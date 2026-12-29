"""How much of the modified-peptide tasks can be answered without any model: length, number of modified residues, notation."""
import csv, json, re
from pathlib import Path
from sklearn.metrics import roc_auc_score
import numpy as np
D = Path("data/PepBenchData-50")
def col(f): return [r[1] if len(r) > 1 else r[0] for r in list(csv.reader(open(f)))[1:]]
for n in ("nc-antibacterial", "nc-antifungal", "nc-antimicrobial", "nc-hemolytic"):
    print("==", n, sorted(p.name for p in (D / n).iterdir()))
    helm = [r["feature"] for r in csv.DictReader(open(D / n / "helm.csv"))]; lab = [r for r in csv.DictReader(open(D / n / "label.csv"))]
    y = np.array([float(r.get("label", list(r.values())[-1])) for r in lab]).astype(int); assert len(y) == len(helm)
    body = [re.findall(r"\{(.*?)\}", h) for h in helm]
    mod = np.array([sum(len(re.findall(r"\[", b)) for b in bs) for bs in body]); ln = np.array([sum(b.count(".") + 1 for b in bs) for bs in body])
    lower = np.array([sum(len(re.findall(r"(?:^|\.)\[?d[A-Z]", b)) for b in bs) for bs in body])
    cyc = np.array([("$PEPTIDE" in h) for h in helm]).astype(int); multi = np.array([h.count("PEPTIDE2{") for h in helm])
    print("  n %d, positives %.2f | share with any modified residue: pos %.2f neg %.2f | with a bond (cyclic/bridged): pos %.2f neg %.2f | second chain: pos %.2f neg %.2f | median length pos %d neg %d"
          % (len(y), y.mean(), (mod[y == 1] > 0).mean(), (mod[y == 0] > 0).mean(), cyc[y == 1].mean(), cyc[y == 0].mean(), multi[y == 1].mean(), multi[y == 0].mean(), np.median(ln[y == 1]), np.median(ln[y == 0])))
    sp = json.load(open(D / n / "ecfp_split.json")); folds = sp if isinstance(sp, list) else [sp[k] for k in sorted(sp)][:5]
    out = {}
    for name, s in (("modified residues", mod), ("length", ln)):
        a = []
        for f in folds[:5]:
            t = f["test"]; v = roc_auc_score(y[t], s[t]); a.append(v)
        out[name] = "%.1f" % (100 * np.mean(a)) + " (or %.1f reversed)" % (100 - 100 * np.mean(a))
    print("  ROC-AUC from a single count on the paper's test splits:", out)
    from collections import Counter
    P = Counter(m for h, l in zip(body, y) if l for b in h for m in set(re.findall(r"\[([^\]]+)\]", b))); N = Counter(m for h, l in zip(body, y) if not l for b in h for m in set(re.findall(r"\[([^\]]+)\]", b)))
    print("  most common modified monomers, positives:", P.most_common(8)); print("  negatives:", N.most_common(8))
