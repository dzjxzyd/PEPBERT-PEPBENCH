"""All our runs next to the PepBenchmark paper's scores.

usage: summarize_all.py <results dir> <paper table dir (LaTeX)> <paper_scores.csv> <paper_ppi.csv> <out dir>
writes all_scores.csv (long), per_dataset_all.csv (one row per dataset), averages.csv, paired.csv and prints the comparison. ROC-AUC in %, higher is better; MAE, lower is better; std over 5 splits, ddof=0.
"""
import csv, json, math, random, re, sys
from collections import defaultdict
from pathlib import Path

RES, TEX, PAPER, PPI, OUT = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], Path(sys.argv[5])
mean = lambda v: sum(v) / len(v)
sd = lambda v: math.sqrt(sum((x - mean(v)) ** 2 for x in v) / len(v))
score = defaultdict(dict)  # dataset -> (source, model) -> (mean, std)
metric = {}
for f in (PAPER, PPI):
    for r in csv.DictReader(open(f)):
        score[r["dataset"]][("paper", r["model"])] = (float(r["mean"]), float(r["std"])); metric[r["dataset"]] = r["metric"]
# modified-peptide table (ECFP split)
txt = "\n".join(l for l in (TEX / "experiment/non_natural_main.tex").read_text().splitlines() if not l.lstrip().startswith("%"))
head = ["RF", "XGBoost", "LightGBM", "GradBoost", "AdaBoost", "GCN", "GAT", "GIN", "Pepland", "ChemBERTa", "PeptideCLM", "PepDoRA"]
assert [c.strip() for c in re.search(r"RF & XGBoost.*?\\\\", txt).group(0).rstrip("\\").split("&")] == head
for l in txt.split(r"\\"):
    m = re.search(r"&\s*(nc-[a-z]+)\s*&", l)
    if not m: continue
    v = re.findall(r"(\d+\.\d+)_\{\\pm\s*(\d+\.\d+)\}", l); assert len(v) == len(head), l[:80]
    d = {"nc-cpp": "nc-cpp_pampa"}.get(m.group(1), m.group(1)); metric[d] = "mae" if d == "nc-cpp_pampa" else "roc-auc"
    for k, (a, b) in zip(head, v): score[d][("paper", k)] = (float(a), float(b))

runs = defaultdict(lambda: defaultdict(dict)); notes = defaultdict(lambda: [0, 0])
for f in list(RES.glob("single/*/*/fold_*.json")) + list(RES.glob("ppi/*/*/fold_*.json")):
    r = json.loads(f.read_text()); d = r["dataset"]; runs[f.parent.parent.name][d][r["fold"]] = r["test"][metric[d]] * (100 if metric[d] == "roc-auc" else 1)
    if "lost" in r: notes[f.parent.parent.name][0] += sum(r["lost"].values()); notes[f.parent.parent.name][1] += sum(r["n"])
for m in runs:
    for d, v in runs[m].items():
        if len(v) == 5: score[d][("ours", m)] = (mean(list(v.values())), sd(list(v.values())))

PPIS = ["PpI", "PpI_ba"]; NC = [d for d in metric if d.startswith("nc-")]
G = {"22 classification": [d for d in metric if metric[d] == "roc-auc" and d not in NC + PPIS], "4 regression": [d for d in metric if metric[d] == "mae" and d not in NC + PPIS],
     "4 modified classification": [d for d in NC if metric[d] == "roc-auc"], "modified permeability": ["nc-cpp_pampa"], "PpI": ["PpI"], "PpI_ba": ["PpI_ba"]}
assert (len(G["22 classification"]), len(G["4 regression"]), len(G["4 modified classification"])) == (22, 4, 4)
with open(OUT / "all_scores.csv", "w", newline="") as h:
    w = csv.writer(h); w.writerow(["dataset", "metric", "source", "model", "mean", "std"])
    for d in score:
        for (s, m), (a, b) in sorted(score[d].items()): w.writerow([d, metric[d], s, m, round(a, 7), round(b, 7)])
table = []
for g, ds in G.items():
    up = metric[ds[0]] == "roc-auc"; keys = {k for k in score[ds[0]] if all(k in score[d] for d in ds)}
    row = sorted(((mean([score[d][k][0] for d in ds]), k) for k in keys), reverse=up)
    print(f"\n--- {g}: {'ROC-AUC %' if up else 'MAE'}")
    for i, (v, (s, m)) in enumerate(row, 1): print(f"{i:3d}. {v:7.2f}  {s:5s} {m}" if up else f"{i:3d}. {v:7.3f}  {s:5s} {m}"); table.append([g, i, s, m, round(v, 7)])
with open(OUT / "averages.csv", "w", newline="") as h: csv.writer(h).writerows([["group", "rank", "source", "model", "average"]] + table)
ours = sorted(runs); paper = sorted({m for d in score for s, m in score[d] if s == "paper"})
with open(OUT / "per_dataset_all.csv", "w", newline="") as h:
    w = csv.writer(h); w.writerow(["dataset", "metric"] + [f"ours: {m}" for m in ours] + [f"paper: {m}" for m in paper])
    for g, ds in G.items():
        for d in sorted(ds):
            f = (lambda v: "%.1f ± %.1f" % v) if metric[d] == "roc-auc" else (lambda v: "%.3f ± %.3f" % v)
            w.writerow([d, metric[d]] + [f(score[d][k]) if k in score[d] else "" for k in [("ours", m) for m in ours] + [("paper", m) for m in paper]])
part = {m: sum(len(v) for v in runs[m].values()) for m in runs if any(len(v) < 5 for v in runs[m].values())}
print("\nunfinished:", part, "| peptides a model could not read (lost, of all split entries):", {m: v for m, v in notes.items() if v[0]})

# paired comparisons on identical splits
random.seed(0)
def pair(a, b, ds, label):
    if not all(len(runs[m][d]) == 5 for m in (a, b) for d in ds): return
    global pairs
    diff = {d: [runs[a][d][f] - runs[b][d][f] for f in range(5)] for d in ds}; per = [mean(diff[d]) for d in ds]; up = metric[ds[0]] == "roc-auc"
    boot = sorted(mean([mean([random.choice(diff[d]) for _ in range(5)]) for d in random.choices(ds, k=len(ds))]) for _ in range(4000))
    pairs.append([a, b, label, round(mean(per), 4), round(boot[100], 4), round(boot[3899], 4), sum((x > 0) == up for x in per), len(ds)])
    print(f"{a} minus {b} on {label}: {mean(per):+.3f}, 95% interval [{boot[100]:+.3f}, {boot[3899]:+.3f}], better on {sum((x > 0) == up for x in per)}/{len(ds)}")
print(); pairs = []
L, S = "PepBERT-large-", "PepBERT-small-"
for a, b in [("HELM-BERT", L + "UniParc"), ("HELM-BERT", "ESM2-8M"), (L + "UniParc", "ESM2-8M"), (S + "UniParc", "ESM2-8M"), (L + "UniParc", S + "UniParc")] + \
            [(x + "UniParc", x + u) for x in (L, S) for u in ("UniRef100", "UniRef90", "UniRef50")] + \
            [("PepLand", "PepLand-frozen"), ("PepLand", "ESM2-8M"), ("PepLand", "HELM-BERT"), ("PepMNet", "ESM2-8M"), ("PepMNet", "PepLand")] + \
            [(m, "RF") for m in (L + "UniParc", S + "UniParc", "ESM2-8M", "HELM-BERT", "PepLand")]:
    for g in ("22 classification", "4 regression"): pair(a, b, G[g], g)
for g in ("4 modified classification", "modified permeability"):
    for a, b in (("HELM-BERT", "XGBoost"), ("HELM-BERT", "RF"), ("HELM-BERT", "LightGBM"), ("HELM-BERT", "PepLand"), ("PepLand", "PepLand-frozen"), ("PepLand", "RF")): pair(a, b, G[g], g)
for g in ("PpI", "PpI_ba"):
    for t in ("", "-protmean"):
        for a, b in ((L + "UniParc", "ESM2-8M"), ("HELM-BERT", "ESM2-8M")): pair(a + t, b + t, G[g], g)
    pair("HELM-BERT-protmean-lr2e-5", "ESM2-8M-protmean", G[g], g)
with open(OUT / "paired.csv", "w", newline="") as h: csv.writer(h).writerows([["model", "minus", "group", "mean difference", "low 95%", "high 95%", "better on", "of"]] + pairs)
