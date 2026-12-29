import json, re, sys
C = json.load(open("data/columns.json")); t = open("template.html").read(); F = {r["key"] for r in json.load(open("data/facts.json"))["rows"]}
helm = open("helm_ppi.txt").read().strip()
LABEL = {"PepLand": "PepLand 整体微调", "PepLand-frozen": "PepLand 主体冻结", "PepMNet": "PepMNet 从头训练", "ESM2-8M": "ESM2-8M 重跑"}
MAIN = {("ours", m) for m in ("PepBERT-large-UniParc", "PepBERT-small-UniParc", "HELM-BERT", "PepLand", "PepMNet", "ESM2-8M")} | {("paper", m) for m in ("ESM2-150M-F", "ESM2-650M", "DPLM-650M", "RF", "XGBoost", "Pepland")}
order = sorted([("ours", m) for m in C["ours"]] + [("paper", m) for m in C["paper"]], key=lambda k: (k not in MAIN, k[0] == "paper"))
head = "".join(f'<th data-field="{s}_{m}"{" class=" + chr(34) + " ".join(c for c in (("x" if (s, m) not in MAIN else ""), ("paper" if s == "paper" else "")) if c) + chr(34) if (s, m) not in MAIN or s == "paper" else ""}>{LABEL.get(m, m) if s == "ours" else m + "（论文）"}</th>' for s, m in order)
G = [("cls", "22 个天然肽分类数据集（ROC-AUC，越高越好）"), ("reg", "4 个天然肽数值预测数据集（误差，越低越好）"), ("nccls", "4 个修饰肽分类数据集（ROC-AUC，越高越好）"), ("ncreg", "修饰肽膜通透性（误差，越低越好）"), ("ppi", "肽和蛋白是否结合（ROC-AUC，越高越好）"), ("ppiba", "肽和蛋白的结合强度（误差，越低越好）")]
body = "\n".join(f'<tbody><tr class="grp"><th colspan="{3 + len(order)}">{n}</th></tr></tbody><tbody data-draw="wide" data-group="{g}"></tbody>' for g, n in G)
rank = lambda m: f'<table class="pb-t pb-rank" data-source="averages" data-row-key="key"><thead><tr><th class="r" data-field="rank">名次</th><th data-field="label">模型</th><th class="s" data-field="size">参数量</th><th class="plot"></th><th class="v" data-field="average">{"误差" if m[1] in ("reg", "ncreg", "ppiba") else "分数"}</th></tr></thead><tbody data-draw="rank" data-group="{m[1]}"></tbody></table>'
t = re.sub(r"%RANK:(\w+)%", rank, t).replace("%HEAD%", head).replace("%BODIES%", body).replace("%HELMPPI%", helm)
def fact(m): assert m[1] in F, m[1]; return f'<b data-draw="fact" data-k="{m[1]}" data-source="facts" data-field="value" data-where="key={m[1]}">—</b>'
t = re.sub(r"@(\w+)@", fact, t); assert "%" + "HEAD" not in t and not re.search(r"@\w+@|%[A-Z]+[:%]", t); t = t.replace("全部 36 列模型", f"全部 {len(order)} 列模型")
open("index.html", "w").write(t); print(len(t.encode()), "bytes,", len(order), "model columns,", len(MAIN), "shown at first")
