import sys; sys.path.insert(0, "/workspace/pepbert_eval/scripts")
import eval_more as M, numpy as np
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(M.HELM_DIR), trust_remote_code=True); unk = tok.convert_tokens_to_ids(tok.unk_token)
print("example canonical:", M.fasta_to_helm("KRKG"), tok(M.fasta_to_helm("KRKG"))["input_ids"][:8])
for d in M.NC + ["antimicrobial", "nonfouling", "hemolytic", "hemolytic_hc50"]:
    ds, split = M.load(d, "helm"); s = ds.features["fasta"]; ids = [tok(x)["input_ids"] for x in s]; L = np.array([len(i) for i in ids])
    print(f"{d:18s} {split:12s} n={len(s):6d} tokens median {int(np.median(L))} max {L.max()}  over 512: {(L > 512).sum()}  peptides with unknown characters: {sum(unk in i for i in ids)}", flush=True)
print(M.load("nc-hemolytic", "helm")[0].features["fasta"][0])
