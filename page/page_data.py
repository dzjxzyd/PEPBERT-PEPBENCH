"""Data files behind the comparison page, from summarize_all.py's output.
usage: page_data.py <out_final> <results dir> <summarize_all.py> <data dir>"""
import csv, json, sys
from pathlib import Path
OUT, RES, CODE, DST = map(Path, sys.argv[1:5])
S, M = {}, {}
for r in csv.DictReader(open(OUT / "all_scores.csv")): S.setdefault(r["dataset"], {})[(r["source"], r["model"])] = (float(r["mean"]), float(r["std"])); M[r["dataset"]] = r["metric"]
# reruns of the classical models: the same numbers as the paper's, kept as a control only, not shown twice
for d in S: S[d] = {k: v for k, v in S[d].items() if k not in {("ours", "RF"), ("ours", "XGBoost"), ("ours", "LightGBM")}}
# interaction sets: the version whose ESM2-8M control matches the paper (authors' mean protein vectors) is the main one
low_lr = S["PpI"][("ours", "HELM-BERT-protmean-lr2e-5")][0]
for d in ("PpI", "PpI_ba"):
    for m in ("ESM2-8M", "PepBERT-large-UniParc", "HELM-BERT"):
        S[d][("cls", m)] = S[d].pop(("ours", m)); S[d][("ours", m)] = S[d].pop(("ours", m + "-protmean"))
    S[d] = {k: v for k, v in S[d].items() if not k[1].endswith(("-lr2e-5",))}
NAME = dict(ace_inhibitory="抑制 ACE（降血压）", allergen="过敏原", antiaging="抗衰老", antibacterial="抗细菌", anticancer="抗癌", antidiabetic="抗糖尿病", antifungal="抗真菌", antiinflamatory="抗炎", antimicrobial="抗微生物", antioxidant="抗氧化",
            antiparasitic="抗寄生虫", antiviral="抗病毒", bbp="穿过血脑屏障", cpp="穿过细胞膜", dppiv_inhibitors="抑制 DPP-IV（降血糖）", hemolytic="溶血", neuropeptide="神经肽", neurotoxin="神经毒性", nonfouling="抗吸附", quorum_sensing="细菌群体感应",
            toxicity="毒性", ttca="肿瘤 T 细胞抗原", antimicrobial_E_coli_mic="大肠杆菌抑菌浓度", antimicrobial_P_aeruginosa_mic="铜绿假单胞菌抑菌浓度", antimicrobial_S_aureus_mic="金黄色葡萄球菌抑菌浓度", hemolytic_hc50="溶血浓度 HC50",
            PpI="肽和蛋白是否结合", PpI_ba="肽和蛋白的结合强度", **{"nc-antibacterial": "修饰肽：抗细菌", "nc-antifungal": "修饰肽：抗真菌", "nc-antimicrobial": "修饰肽：抗微生物", "nc-hemolytic": "修饰肽：溶血", "nc-cpp_pampa": "修饰肽：膜通透性"})
assert set(NAME) == set(M), set(M) ^ set(NAME)
NC = [d for d in M if d.startswith("nc-")]; PP = ["PpI", "PpI_ba"]
G = {"cls": sorted(d for d in M if M[d] == "roc-auc" and d not in NC + PP), "reg": sorted(d for d in M if M[d] == "mae" and d not in NC + PP), "nccls": sorted(d for d in NC if M[d] == "roc-auc"), "ncreg": ["nc-cpp_pampa"], "ppi": ["PpI"], "ppiba": ["PpI_ba"]}
LABEL = {"PepLand": "PepLand（整体微调）", "PepLand-frozen": "PepLand（主体冻结）", "PepMNet": "PepMNet（从头训练）", "ESM2-8M": "ESM2-8M（重跑，作对照）"}
SIZE = {"PepBERT-large": "5.0M", "PepBERT-small": "1.9M", "HELM-BERT": "54M", "PepLand": "3.1M", "PepLand-frozen": "3.1M", "PepMNet": "0.1M"}
def size(m): return SIZE.get(m) or SIZE.get(m.rsplit("-", 1)[0], "") or next((x for x in ("8M", "35M", "150M", "650M") if f"-{x}" in m), "")
key = lambda s, m: f"{s}_{m}".replace("(", "").replace(")", "").replace(" ", "")
kind = lambda s, m: "paper" if s == "paper" else "pepbert" if m.startswith("PepBERT") else "ours"
mean = lambda v: sum(v) / len(v)
avg = []
for g, ds in G.items():
    up = M[ds[0]] == "roc-auc"; ks = {k for k in S[ds[0]] if k[0] != "cls" and all(k in S[d] for d in ds)}
    for i, (v, (s, m)) in enumerate(sorted(((mean([S[d][k][0] for d in ds]), k) for k in ks), reverse=up), 1):
        avg.append(dict(key=f"{g}_{key(s, m)}", group=g, rank=i, kind=kind(s, m), model=m, label=LABEL.get(m, m) if s == "ours" else m, size=size(m), average=round(v, 1 if up else 3)))
n = {}
for f in RES.glob("single/*/*/fold_0.json"): r = json.loads(f.read_text()); n[r["dataset"]] = max(n.get(r["dataset"], 0), sum(r["n"]))
for f in RES.glob("ppi/*/*/fold_0.json"): r = json.loads(f.read_text()); n[r["dataset"]] = sum(r["n"])
ours = ["PepBERT-large-UniParc", "PepBERT-small-UniParc"] + [f"PepBERT-{a}-{b}" for a in ("large", "small") for b in ("UniRef100", "UniRef90", "UniRef50")] + ["HELM-BERT", "PepLand", "PepLand-frozen", "PepMNet", "ESM2-8M"]
paper = ["ESM2-150M-F", "ESM2-650M", "ESM2-150M", "ESM2-35M", "ESM2-8M", "ESM2-8M-S", "DPLM-650M", "DPLM-150M", "ProtBERT", "RF", "XGBoost", "LightGBM", "GradBoost", "AdaBoost", "ECFP4", "ECFP6", "GIN", "GCN", "GAT", "Pepland", "ChemBERTa", "PeptideCLM", "PepDoRA"]
have = {k for d in S for k in S[d] if k[0] != "cls"}; assert have == {("ours", m) for m in ours} | {("paper", m) for m in paper}, have ^ ({("ours", m) for m in ours} | {("paper", m) for m in paper})
wide = []
for g, ds in G.items():
    for d in ds:
        up = M[d] == "roc-auc"; f = (lambda v: "%.1f ± %.1f" % v) if up else (lambda v: "%.3f ± %.3f" % v)
        c = {k: v for k, v in S[d].items() if k[0] != "cls"}; b = (max if up else min)(c, key=lambda k: c[k][0])
        wide.append(dict(dataset=d, name=NAME[d], group=g, n=n[d], best=f"{b[1]}{'（论文）' if b[0] == 'paper' else ''} {'%.1f' % c[b][0] if up else '%.3f' % c[b][0]}", **{key(*k): f(c[k]) if k in c else None for k in [("ours", m) for m in ours] + [("paper", m) for m in paper]}))
L, T = "PepBERT-large-", "PepBERT-small-"
want = [(L + "UniParc", "ESM2-8M"), (T + "UniParc", "ESM2-8M"), (L + "UniParc", T + "UniParc"), ("HELM-BERT", L + "UniParc"), (L + "UniParc", "RF"), (T + "UniParc", "RF")] + [(x + "UniParc", x + u) for x in (L, T) for u in ("UniRef100", "UniRef90", "UniRef50")]
P = {(r["model"], r["minus"], r["group"]): r for r in csv.DictReader(open(OUT / "paired.csv"))}; pair = []
for a, b in want:
    r = P[(a, b, "22 classification")]; pair.append(dict(key=f"{a}_minus_{b}", label=f"{a} 减 {'RF（随机森林）' if b == 'RF' else b}", difference=round(float(r["mean difference"]), 2), low=round(float(r["low 95%"]), 2), high=round(float(r["high 95%"]), 2), better=int(r["better on"]), of=int(r["of"])))
A = lambda g, s, m: next(r["average"] for r in avg if r["key"] == f"{g}_{key(s, m)}")
p = lambda a, b: P[(a, b, "22 classification")]
noq = mean([S[d][("ours", "PepBERT-large-UniParc")][0] for d in G["cls"] if d != "quorum_sensing"])
facts = [("large_cls", A("cls", "ours", L + "UniParc"), "average of 22 sets"), ("small_cls", A("cls", "ours", T + "UniParc"), "average of 22 sets"), ("esm650_cls", A("cls", "paper", "ESM2-650M"), "paper"), ("helm_cls", A("cls", "ours", "HELM-BERT"), "average of 22 sets"),
         ("best_cls", A("cls", "paper", "ESM2-150M-F"), "paper"), ("large_reg", A("reg", "ours", L + "UniParc"), "average of 4 sets"), ("esm650_reg", A("reg", "paper", "ESM2-650M"), "paper"), ("helm_reg", A("reg", "ours", "HELM-BERT"), "average of 4 sets"),
         ("ctl_ours", A("cls", "ours", "ESM2-8M"), "our rerun"), ("ctl_paper", A("cls", "paper", "ESM2-8M"), "paper"), ("ctl_ours_reg", A("reg", "ours", "ESM2-8M"), "our rerun"), ("ctl_paper_reg", A("reg", "paper", "ESM2-8M"), "paper"),
         ("pepland_full", A("cls", "ours", "PepLand"), "average of 22 sets"), ("pepland_frozen", A("cls", "ours", "PepLand-frozen"), "average of 22 sets"), ("pepland_paper", A("cls", "paper", "Pepland"), "paper"), ("gin_paper", A("cls", "paper", "GIN"), "paper"),
         ("helm_nc", A("nccls", "ours", "HELM-BERT"), "average of 4 sets"), ("xgb_nc", A("nccls", "paper", "XGBoost"), "paper"), ("rf_nc", A("nccls", "paper", "RF"), "paper"),
         ("helm_xgb", round(float(P[("HELM-BERT", "XGBoost", "4 modified classification")]["mean difference"]), 1), "paired on the same splits, average of 4 sets"), ("amid", 86.7, "ROC-AUC of one yes/no feature, amidated C-terminus, on the paper's test splits: 86.9 / 89.7 / 85.5 / 84.7"), ("ppiba_guess", 1.14, "MAE of always guessing the training median, average of 5 splits"),
         ("ppi_cls_esm", round(S["PpI"][("cls", "ESM2-8M")][0], 1), "with <cls> protein vectors"), ("ppi_cls_large", round(S["PpI"][("cls", L + "UniParc")][0], 1), "with <cls> protein vectors"), ("ppi_esm", A("ppi", "ours", "ESM2-8M"), "with mean protein vectors"),
         ("ppi_esm_paper", A("ppi", "paper", "ESM2-8M"), "paper"), ("ppi_helm", A("ppi", "ours", "HELM-BERT"), "with mean protein vectors, learning rate 1e-4"), ("ppi_helm_low", round(low_lr, 1), "with mean protein vectors, learning rate 2e-5"), ("quorum", round(S["quorum_sensing"][("ours", L + "UniParc")][0], 1), "one dataset"), ("large_noq", round(noq, 1), "average of 21 sets, without quorum_sensing")]
code = [dict(label="summarize_all.py", value=CODE.read_text(), type="code", lang="python"), dict(label="page_data.py", value=Path(__file__).read_text(), type="code", lang="python")]
for name, rows in (("averages", avg), ("per_dataset", wide), ("paired", pair), ("facts", [dict(key=k, value=v, digits=3 if k.endswith("_reg") else 2 if k == "ppiba_guess" else 1, how=h) for k, v, h in facts])):
    (DST / f"{name}.json").write_text(json.dumps(dict(rows=rows, meta=code), ensure_ascii=False)); print(name, len(rows), "rows", (DST / f"{name}.json").stat().st_size, "bytes")
json.dump(dict(ours=ours, paper=paper), open(DST / "columns.json", "w"))
print({k: v for k, v, _ in facts}); print(wide[0]); print([w["dataset"] + ": " + w["best"] for w in wide])
