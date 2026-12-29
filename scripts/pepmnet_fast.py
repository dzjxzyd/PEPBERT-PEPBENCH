"""PepMNet (BilodeauGroup/PepMNet_V2, the version used with PepFoundry) computed on whole batches.

The authors' forward loops over the peptides of a batch. Every step of it is independent between peptides, so the residue graphs can be
joined into one big graph; layers, sizes and initialisation are the authors' own amp_pepmnet. `python pepmnet_fast.py check` compares both.
"""
import sys, types
from pathlib import Path

ROOT = Path("/workspace/pepbert_eval"); TP = ROOT / "third_party"
_ob = types.ModuleType("openbabel"); _ob.openbabel = _ob.pybel = None; sys.modules.setdefault("openbabel", _ob)  # only for foreign SMILES
import torch
import torch.nn.functional as F
from torch_geometric.utils import scatter
_ts = types.ModuleType("torch_scatter"); _ts.scatter = scatter; sys.modules.setdefault("torch_scatter", _ts)
sys.path[:0] = [str(TP / "pepfoundry/pkg"), str(TP / "pepmnet_v2")]

SIZES = dict(hidden_dim_nn_1=20, hidden_dim_nn_2=20, hidden_dim_gat_1=50, hidden_dim_fcn_1=100, hidden_dim_fcn_2=20, hidden_dim_fcn_3=10, dropout=0)  # amp_main.py


def new_model(atom_dim, bond_dim):
    from src.amp_model import amp_pepmnet
    return amp_pepmnet(initial_dim_gcn=atom_dim, edge_dim_feature=bond_dim, **SIZES)


def featurise(pf, seq):
    mol = pf.get_peptide(seq, plot_peptide=False)
    x, e = pf.get_peptide_tensor_atomic_features(mol, device="cpu")
    return dict(x=x, e=e, adj=pf.get_peptide_atomic_adjacency_matrix(mol, device="cpu"), lab=pf.get_amino_acid_atom_mapping(mol).cpu(),
                aa=pf.get_amino_acid_features(seq, device="cpu"), aadj=pf.get_amino_acid_adjacency_matrix(seq, device="cpu", peptide_type="linear"))


class Table:
    """all peptides of a dataset as flat tensors on the GPU; batch(idx) joins the wanted ones"""

    def __init__(self, items, device):
        cat = lambda k, d=0: torch.cat([i[k] for i in items], dim=d)
        n = lambda k, d=0: torch.tensor([i[k].shape[d] for i in items], device=device)
        self.x, self.e, self.adj = cat("x").to(device), cat("e").to(device), cat("adj", 1).to(device)
        self.lab, self.aa, self.aadj = cat("lab").to(device), cat("aa").to(device).float(), cat("aadj", 1).long().to(device)
        self.n = {"atom": n("x"), "bond": n("e"), "res": n("aa"), "link": n("aadj", 1)}
        self.start = {k: torch.cumsum(v, 0) - v for k, v in self.n.items()}

    def _take(self, kind, idx):
        n = self.n[kind][idx]; b = torch.repeat_interleave(torch.arange(len(idx), device=idx.device), n); first = torch.cumsum(n, 0) - n
        return torch.arange(int(n.sum()), device=idx.device) - first[b] + self.start[kind][idx][b], b, first

    def batch(self, idx):
        at, ab, a0 = self._take("atom", idx); bo, bb, _ = self._take("bond", idx); re, rb, r0 = self._take("res", idx); li, lb, _ = self._take("link", idx)
        return dict(x=self.x[at], e=self.e[bo], adj=self.adj[:, bo] + a0[bb], res=self.lab[at] + r0[ab], aa=self.aa[re], rb=rb, aadj=self.aadj[:, li] + r0[lb], n=len(idx))


def forward(m, b):
    x = F.relu(m.nn_conv_1(b["x"], b["adj"], b["e"])); x = F.relu(m.nn_conv_2(x, b["adj"], b["e"]))
    r = scatter(x, b["res"], dim=0, dim_size=len(b["rb"]), reduce="sum")
    r = F.relu(m.nn_gat_1(torch.cat((r, b["aa"][:, :2]), dim=1), b["aadj"]))
    p = scatter(r, b["rb"], dim=0, dim_size=b["n"], reduce="sum")
    for lin in (m.linear1, m.linear2, m.linear3): p = F.relu(lin(m.dropout(p)))
    return m.linear4(p).view(-1)


if __name__ == "__main__" and sys.argv[1:] == ["check"]:
    import pandas as pd
    from pepfoundry.interface import PepFoundry
    pf = PepFoundry(); torch.manual_seed(0); dev = "cuda"
    seqs = pd.read_csv(ROOT / "data/PepBenchData-50/hemolytic/fasta.csv")["feature"].sample(40, random_state=3).tolist() + ["AK", "WW"]
    items = [featurise(pf, s) for s in seqs]; t = Table(items, dev); m = new_model(items[0]["x"].shape[1], items[0]["e"].shape[1]).to(dev).eval()
    order = torch.randperm(len(seqs), device=dev); mine = forward(m, t.batch(order))
    ref = []
    for i in order.tolist():  # the authors' forward, one peptide at a time
        q = {k: v.to(dev) for k, v in items[i].items()}
        ref.append(m(q["x"], q["adj"], q["e"], torch.zeros(len(q["x"]), dtype=torch.long, device=dev), torch.tensor([0]), q["lab"], [(0, q["aa"].float())], [(0, q["aadj"].long())])[0])
    ref = torch.cat(ref); print("max |batched - authors' loop| =", f"{(ref - mine).abs().max().item():.1e}", "| output range", round(ref.min().item(), 3), round(ref.max().item(), 3), "| parameters", sum(p.numel() for p in m.parameters()))
    print("atom feature values:", sorted(set(torch.unique(t.x).tolist()))[:12], "| bond:", torch.unique(t.e).tolist()[:12])
