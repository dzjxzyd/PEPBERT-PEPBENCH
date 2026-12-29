"""Runs in the DGL environment (CPU): PepLand's own graph builder for every distinct peptide, plus reference outputs of the authors' network.

pepland_graphs.py ref            -> data/pepland_ref.pt   (checkpoint weights, settings, authors' embeddings of ~60 peptides)
pepland_graphs.py graphs <n>     -> data/pepland_graphs.pkl
"""
import os, pickle, sys, time, types
from multiprocessing import get_context
from pathlib import Path

ROOT = Path("/workspace/pepbert_eval"); SRC = ROOT / "third_party/pepland/src"; CKPT = SRC / "inference/cpkt/model"
pkg = ROOT / "third_party/pepland_pkg"; pkg.mkdir(exist_ok=True)
if not (pkg / "pepland").exists(): (pkg / "pepland").symlink_to(SRC)
sys.path.insert(0, str(pkg))
os.environ["DGLBACKEND"] = "pytorch"
import numpy as np
import pandas as pd
import torch
# the repo only uses mlflow to unpickle the checkpoint
ml = types.ModuleType("mlflow"); ml.pytorch = types.ModuleType("mlflow.pytorch")
ml.pytorch.load_model = lambda p, map_location="cpu": torch.load(os.path.join(p, "data/model.pth"), map_location=map_location)
sys.modules["mlflow"], sys.modules["mlflow.pytorch"] = ml, ml.pytorch
D = ROOT / "data/PepBenchData-50"


def all_smiles():
    out = {}
    for d in sorted(D.iterdir()):
        if (d / "smiles.csv").exists():
            for s in pd.read_csv(d / "smiles.csv")["feature"].astype(str): out.setdefault(s, d.name)
    return out


def one(smi):
    from pepland.utils.commons import to_canonical_smiles
    from pepland.utils.process import Mol2HeteroGraph
    g = Mol2HeteroGraph(to_canonical_smiles([smi])[0])
    ab, pp, ap = (g.edges(etype=e) for e in (("a", "b", "a"), ("p", "r", "p"), ("a", "j", "p")))
    fa = g.nodes["a"].data["f"].numpy(); a2p = np.empty(len(fa), dtype=np.int16); a2p[ap[0].numpy()] = ap[1].numpy()
    u8 = lambda t: t.numpy().astype(np.uint8)
    return dict(fa=fa[:, :-1].astype(np.uint8), mass=fa[:, -1:].astype(np.float32), fp=u8(g.nodes["p"].data["f"]), a2p=a2p,
                ab=np.stack([x.numpy() for x in ab]).astype(np.int16), xab=u8(g.edges[("a", "b", "a")].data["x"]),
                pp=np.stack([x.numpy() for x in pp]).astype(np.int16), xpp=u8(g.edges[("p", "r", "p")].data["x"]))


def init():
    torch.set_num_threads(1)
    from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")
    sys.stdout = open(os.devnull, "w")  # the repo prints a line for every fragment missing from its vocabulary


def work(chunk):
    out = []
    for s in chunk:
        try: out.append((s, one(s)))
        except Exception as ex: out.append((s, repr(ex)[:160]))
    return out


if __name__ == "__main__":
    S = all_smiles()
    if sys.argv[1] == "ref":
        from pepland.model.core import PepLandFeatureExtractor
        keep = PepLandFeatureExtractor(model_path=str(CKPT), pooling="avg", padding_mode="exclude").eval(); m = keep.model
        rng = np.random.RandomState(0); keys = list(S); nc = [s for s in keys if S[s].startswith("nc-")]; ca = [s for s in keys if not S[s].startswith("nc-")]
        pick = list(rng.choice(ca, 36, replace=False)) + list(rng.choice(nc, 24, replace=False)); ok = []
        for s in pick:
            try: one(s); ok.append(str(s))
            except Exception as ex: print("skipped", repr(ex)[:120])
        emb = torch.cat([keep(ok[i:i + 12]) for i in range(0, len(ok), 12)])
        torch.save({"state": {k: v for k, v in m.state_dict().items()}, "act": type(m.act).__name__, "act_repr": repr(m.act), "depth": m.mp.depth, "view": m.mp.view,
                    "homo": m.mp.homo_etypes, "hetero": m.mp.hetero_etypes, "smiles": ok, "emb": emb.detach(), "graphs": [one(s) for s in ok]}, ROOT / "data/pepland_ref.pt")
        print("reference saved:", len(ok), "peptides, embedding", tuple(emb.shape), "| act", m.act, "| depth", m.mp.depth, "| view", m.mp.view, "| heads", {k: a.h for k, a in m.mp.attn.items()}, "| M params", round(sum(p.numel() for n, p in m.named_parameters() if not n.startswith(("readout", "out"))) / 1e6, 2))
    else:
        t = time.time(); keys = sorted(S); n = 100; res, bad = {}, {}; print(len(keys), "distinct SMILES", flush=True)
        with get_context("spawn").Pool(int(sys.argv[2]), init) as p:
            for i, r in enumerate(p.imap_unordered(work, [keys[i:i + n] for i in range(0, len(keys), n)])):
                for s, f in r: (bad if isinstance(f, str) else res)[s] = f
                if i % 100 == 0: print(i * n, round(time.time() - t), "s, failed", len(bad), flush=True)
        pickle.dump({"feat": res, "bad": bad}, open(ROOT / "data/pepland_graphs.pkl", "wb"), protocol=4)
        print("done", len(res), "ok,", len(bad), "failed", list(bad.values())[:3], round(time.time() - t), "s", flush=True)
