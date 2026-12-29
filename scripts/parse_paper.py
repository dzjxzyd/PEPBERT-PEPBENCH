"""Read the paper's per-dataset results straight from its LaTeX tables -> paper_scores.csv (long format)."""
import csv, re, sys
from pathlib import Path
T = Path(sys.argv[1]) / "tables"
NAMES = {"E.coli_mic": "antimicrobial_E_coli_mic", "P.aeruginosa_mic": "antimicrobial_P_aeruginosa_mic", "S.aureus_mic": "antimicrobial_S_aureus_mic"}
rows = []

def parse(path, metric):
    txt = "\n".join(l for l in path.read_text().splitlines() if not l.lstrip().startswith("%"))
    for body in re.findall(r"\\toprule(.*?)\\bottomrule", txt, flags=re.S):
        parse_block(path, body, metric)


def parse_block(path, body, metric):
    lines = [re.sub(r"\\(cmidrule\(lr\)\{[^}]*\}|midrule|toprule|hline)", "", x).strip() for x in body.split(r"\\")]
    header = None
    for l in lines:
        cells = [c.strip().replace(r"\_", "_") for c in l.split("&")]
        if header is None:
            if any("RF" == c for c in cells) or any("ESM2-8M" == c for c in cells):
                header = [c for c in cells if c and "multirow" not in c]
            continue
        vals = [(float(a), float(b)) for a, b in re.findall(r"(\d+\.\d+)_\{\\pm\s*(\d+\.\d+)\}", l)]
        name = cells[0]
        if not vals or name == "avg":
            continue
        assert len(vals) == len(header), (path.name, name, len(vals), len(header), header)
        for m, (mu, sd) in zip(header, vals):
            name = name.replace(" ", "_"); rows.append([path.name, NAMES.get(name, name), metric, m, mu, sd])
    print(path.name, "| models:", header)

for f, m in [("experiment/natural_cls_main.tex", "roc-auc"), ("experiment/natural_reg_main.tex", "mae"),
             ("appendix/natural_cls_hydra_all.tex", "roc-auc"), ("appendix/natural_reg_hydra_all.tex", "mae")]:
    parse(T / f, m)
with open(sys.argv[2], "w", newline="") as h:
    w = csv.writer(h); w.writerow(["table", "dataset", "metric", "model", "mean", "std"]); w.writerows(rows)
print(len(rows), "values")
