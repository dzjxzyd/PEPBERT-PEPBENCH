"""Combine our runs with the paper's table: per_dataset.csv, model_average.csv, checks printed to stdout.

usage: summarize.py <results dir> <paper_scores.csv> <out dir>
Classification = ROC-AUC in %, higher is better. Regression = MAE, lower is better. std over the five splits with ddof=0, as in the benchmark code.
"""
import csv, json, math, random, sys
from collections import defaultdict
from pathlib import Path

RES, PAPER, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
MAIN, CTRL = "PepBERT-large-UniParc", "ESM2-8M"
mean = lambda v: sum(v) / len(v)
sd = lambda v: math.sqrt(sum((x - mean(v)) ** 2 for x in v) / len(v))

paper = defaultdict(dict)  # dataset -> model -> (mean, std)
metric = {}
for r in csv.DictReader(open(PAPER)):
    paper[r["dataset"]][r["model"]] = (float(r["mean"]), float(r["std"])); metric[r["dataset"]] = r["metric"]
ours = defaultdict(lambda: defaultdict(dict))  # model -> dataset -> fold -> value
epochs = defaultdict(list); size = {}
for f in RES.glob("*/*/fold_*.json"):
    r = json.loads(f.read_text()); ds = r["dataset"]; m = f.parent.parent.name
    ours[m][ds][r["fold"]] = r["test"][metric[ds]] * (100 if metric[ds] == "roc-auc" else 1)
    size[ds] = sum(r["n"]); v = r.get("val_loss", [])
    if v: epochs[m].append((len(v), v.index(min(v)) + 1))
CLS = sorted(d for d in metric if metric[d] == "roc-auc"); REG = sorted(d for d in metric if metric[d] == "mae")
full = [m for m in ours if all(len(ours[m][d]) == 5 for d in CLS + REG)]
print("complete models:", full, "| incomplete:", {m: sum(len(x) for x in ours[m].values()) for m in ours if m not in full})
better = lambda d, a, b: a > b if metric[d] == "roc-auc" else a < b

rows = []
for d in CLS + REG:
    p = paper[d]; row = {"dataset": d, "metric": metric[d], "n": size.get(d, "")}
    for m in full:
        v = list(ours[m][d].values()); row[f"ours:{m}"], row[f"ours:{m}:std"] = mean(v), sd(v)
    for m, (a, b) in p.items():
        row[f"paper:{m}"], row[f"paper:{m}:std"] = a, b
    if MAIN in full:
        x = mean(list(ours[MAIN][d].values()))
        row["rank_of_22"] = 1 + sum(better(d, a, x) for a, _ in p.values())
        row["best_paper_model"] = (max if metric[d] == "roc-auc" else min)(p, key=lambda k: p[k][0])
    rows.append(row)
with open(OUT / "per_dataset.csv", "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

avg = []
for m in full: avg.append(("ours", m, mean([mean(list(ours[m][d].values())) for d in CLS]), mean([mean(list(ours[m][d].values())) for d in REG])))
for m in sorted({k for d in paper for k in paper[d]}): avg.append(("paper", m, mean([paper[d][m][0] for d in CLS]), mean([paper[d][m][0] for d in REG])))
with open(OUT / "model_average.csv", "w", newline="") as h:
    w = csv.writer(h); w.writerow(["source", "model", "mean_roc_auc_22", "mean_mae_4"]); w.writerows(avg)
print("\n--- average over datasets (sorted by ROC-AUC)")
for s, m, a, b in sorted(avg, key=lambda t: -t[2]): print(f"{s:6s} {m:26s} ROC-AUC {a:6.2f}   MAE {b:.3f}")

if CTRL in full:
    dc = [mean(list(ours[CTRL][d].values())) - paper[d][CTRL][0] for d in CLS]; dr = [mean(list(ours[CTRL][d].values())) - paper[d][CTRL][0] for d in REG]
    out = [(d, round(mean(list(ours[CTRL][d].values())), 3), paper[d][CTRL]) for d in CLS + REG if abs(mean(list(ours[CTRL][d].values())) - paper[d][CTRL][0]) > paper[d][CTRL][1]]
    print(f"\n--- control: our {CTRL} minus the paper's: ROC-AUC mean {mean(dc):+.2f}, mean |diff| {mean([abs(x) for x in dc]):.2f}, max |diff| {max(map(abs, dc)):.2f}; MAE mean {mean(dr):+.3f}, max |diff| {max(map(abs, dr)):.3f}")
    print("datasets where we are more than one paper-std away:", out)
if MAIN in full and CTRL in full:
    random.seed(0)
    for name, S, k in (("ROC-AUC", CLS, 1), ("MAE", REG, -1)):
        diff = {d: [ours[MAIN][d][f] - ours[CTRL][d][f] for f in range(5)] for d in S}
        per = [mean(diff[d]) for d in S]
        boot = sorted(mean([mean([random.choice(diff[d]) for _ in range(5)]) for d in random.choices(S, k=len(S))]) for _ in range(4000))
        print(f"--- {MAIN} minus our {CTRL}, same splits: {name} {mean(per):+.3f}  95% interval [{boot[100]:+.3f}, {boot[3899]:+.3f}]  better on {sum(x * k > 0 for x in per)}/{len(S)} datasets")
if MAIN in full:
    print("\n--- per dataset")
    for r in rows:
        p = paper[r["dataset"]]; f = "{:.1f}" if r["metric"] == "roc-auc" else "{:.3f}"
        g = lambda m: f.format(p[m][0])
        print(f"{r['dataset']:30s} n={r['n']:<6} ours {f.format(r['ours:'+MAIN])}±{f.format(r['ours:'+MAIN+':std'])}  our8M {f.format(r.get('ours:'+CTRL, float('nan')))} | paper RF {g('RF')} 8M {g('ESM2-8M')} 150M {g('ESM2-150M')} 650M {g('ESM2-650M')} 150M-F {g('ESM2-150M-F')} | rank {r['rank_of_22']}/22, best {r['best_paper_model']} {g(r['best_paper_model'])}")
    print("mean rank: cls %.1f, reg %.1f" % (mean([r["rank_of_22"] for r in rows if r["metric"] == "roc-auc"]), mean([r["rank_of_22"] for r in rows if r["metric"] == "mae"])))
for m, v in epochs.items(): print(f"best epoch {m}: median {sorted(b for _, b in v)[len(v)//2]}, largest {max(b for _, b in v)} (cap 50, stops 5 epochs after the best)")
