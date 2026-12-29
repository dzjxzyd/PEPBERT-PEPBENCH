"""Checks before any training: the wrapper gives PepBERT's README embedding, padding does not matter, weights are really loaded."""
import sys
sys.modules["apex"] = None
from pathlib import Path
ROOT = Path("/workspace/pepbert_eval")
sys.path[:0] = [str(ROOT / "bench/repo/src"), str(Path(__file__).parent)]
import pandas as pd, torch
from tokenizers import Tokenizer
import pepbert_hf as H
torch.manual_seed(0)
for repo in sorted(p.name for p in H.WEIGHTS.iterdir()):
    core, cfg, vocab = H.load_core(repo); core.eval()
    raw = Tokenizer.from_file(str(H.WEIGHTS / repo / "tokenizer.json")); tok = H.load_tokenizer(repo)
    seqs = ["KRKGFLGI", "ACDEFGHIKLMNPQRSTVWY", "GLFDIVKKVVGALGSL"]
    with torch.no_grad():
        ref = []
        for s in seqs:  # the README recipe, one sequence at a time
            ids = torch.tensor([[raw.token_to_id("[SOS]")] + raw.encode(s).ids + [raw.token_to_id("[EOS]")]])
            ref.append(core.encode(ids, torch.ones((1, 1, 1, ids.size(1)), dtype=torch.int64))[:, 1:-1].mean(1))
        b = tok(seqs, padding=True, return_tensors="pt")
        mine = H.pool(H.encode(core, b["input_ids"], b["attention_mask"]), b["input_ids"], b["attention_mask"], "mean")
        diff = (torch.cat(ref) - mine).abs().max().item()
        spaced = tok(" ".join(seqs[0]))["input_ids"] == tok(seqs[0])["input_ids"]
        # masked-residue accuracy on benchmark peptides: chance is ~10 %
        pep = pd.read_csv(ROOT / "data/PepBenchData-50/antimicrobial/fasta.csv")["feature"].sample(2000, random_state=0).tolist()
        pep = [p for p in pep if len(p) >= 10]
        b = tok(pep, padding=True, return_tensors="pt"); ids = b["input_ids"].clone(); n = b["attention_mask"].sum(1) - 2
        pos = 1 + (torch.rand(len(pep)) * n).long(); row = torch.arange(len(pep)); truth = ids[row, pos].clone(); ids[row, pos] = 4
        acc = (core.project(H.encode(core, ids, b["attention_mask"]))[row, pos].argmax(-1) == truth).float().mean().item()
    print(f"{repo:24s} params={sum(p.numel() for p in core.parameters())/1e6:.2f}M  max|wrapper-README|={diff:.1e}  spaces ok={spaced}  masked-residue acc={acc:.3f}", flush=True)
import json
from pepbenchmark.metadata import DATASET_MAP
D = ROOT / "data/PepBenchData-50"; rows = []
known = set(json.loads((H.WEIGHTS / "PepBERT-large-UniParc/tokenizer.json").read_text())["model"]["vocab"])
for p in sorted(D.iterdir()):
    f = p / ("fasta.csv" if (p / "fasta.csv").exists() else "pep_fasta.csv"); s = pd.read_csv(f)["feature"].astype(str)
    bad = s.map(lambda x: bool(set(x) - known)).sum(); rows.append((p.name, len(s), s.str.len().max(), int(bad)))
print("datasets", len(rows), "| longest peptide", max(r[2] for r in rows), "| peptides with letters PepBERT lacks:", [r for r in rows if r[3]])
