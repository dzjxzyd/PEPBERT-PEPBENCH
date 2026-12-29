"""paper's interaction table (ppi_main.tex) -> paper_ppi.csv"""
import csv, re, sys
txt = "\n".join(l for l in open(sys.argv[1]) if not l.lstrip().startswith("%"))
body = txt[txt.index(r"\toprule"):txt.index(r"\bottomrule")]
head = ["ECFP4", "ECFP6", "GIN", "Pepland", "ChemBERTa", "PeptideCLM", "PepDoRA", "ESM2-8M", "ESM2-35M", "ESM2-150M", "ESM2-650M", "ESM2-150M-F"]
seen = re.search(r"ECFP4 & ECFP6.*?\\\\", body).group(0).rstrip("\\").strip()
assert [c.strip() for c in seen.split("&")] == head, seen
with open(sys.argv[2], "w", newline="") as h:
    w = csv.writer(h); w.writerow(["dataset", "metric", "model", "mean", "std"])
    for l in body.split(r"\\"):
        n = re.search(r"&\s*(ppi(?:\\_ba)?)\s*&\s*(\d+)", l)
        if not n or "nc" in l.split("&")[2]: continue
        v = re.findall(r"(\d+\.\d+)_\{\\pm\s*(\d+\.\d+)\}", l); assert len(v) == len(head)
        ds = {"ppi": "PpI", r"ppi\_ba": "PpI_ba"}[n.group(1)]
        for m, (a, b) in zip(head, v): w.writerow([ds, "roc-auc" if ds == "PpI" else "mae", m, a, b])
