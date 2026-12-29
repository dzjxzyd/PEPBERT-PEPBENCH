"""PepFoundry features for every canonical peptide in the benchmark -> one cache file (each distinct peptide once)."""
import sys, time
from multiprocessing import get_context
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pepmnet_fast as M, torch, pandas as pd
pf = None
def init():
    global pf; torch.set_num_threads(1)
    from pepfoundry.interface import PepFoundry
    pf = PepFoundry()
def work(chunk):
    out = []
    for s in chunk:
        try:
            f = M.featurise(pf, s); out.append((s, {k: (v.to(torch.uint8) if k in ("x", "e", "aa") and torch.equal(v, v.to(torch.uint8).to(v.dtype)) else v if k in ("x", "e", "aa") else v.to(torch.int16)).numpy() for k, v in f.items()}))
        except Exception as ex: out.append((s, repr(ex)[:120]))
    return out
if __name__ == "__main__":
    D = M.ROOT / "data/PepBenchData-50"; seqs = sorted({s for d in D.iterdir() if (d / "hybrid_split.json").exists() and not d.name.startswith("nc-") for s in pd.read_csv(d / "fasta.csv")["feature"].astype(str)})
    t = time.time(); print(len(seqs), "distinct peptides", flush=True); n = 250; res, bad = {}, {}
    with get_context("spawn").Pool(int(sys.argv[1]), init) as p:
        for i, r in enumerate(p.imap_unordered(work, [seqs[i:i + n] for i in range(0, len(seqs), n)])):
            for s, f in r: (bad if isinstance(f, str) else res)[s] = f
            if i % 40 == 0: print(i * n, round(time.time() - t), "s", flush=True)
    import pickle; pickle.dump({"feat": res, "bad": bad}, open(M.ROOT / "data/pepmnet_features.pkl", "wb"), protocol=4)
    print("done", len(res), "ok,", len(bad), "failed", list(bad.items())[:4], round(time.time() - t), "s", flush=True)
