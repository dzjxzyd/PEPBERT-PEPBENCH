"""PepLand's released network (PharmHGT, view 'apj') in plain PyTorch, so it can be fine-tuned on the GPU without DGL.

Same parameter names as the checkpoint. `python pepland_fast.py check` compares it with the authors' DGL code (data/pepland_ref.pt).
"""
import math, sys
from pathlib import Path
import torch
import torch.nn as nn
from torch_geometric.utils import scatter, softmax

ROOT = Path("/workspace/pepbert_eval")


class MHA(nn.Module):
    def __init__(self, h, d):
        super().__init__(); self.h, self.d_k = h, d // h
        self.linears = nn.ModuleList(nn.Linear(d, d) for _ in range(4))

    def forward(self, node, msg, dst, n):
        """every node attends over the messages arriving at it"""
        q, k, v = (l(x).view(-1, self.h, self.d_k) for l, x in zip(self.linears, (node, msg, msg)))
        a = softmax((q[dst] * k).sum(-1) / math.sqrt(self.d_k), dst, num_nodes=n)
        return self.linears[3](scatter(a.unsqueeze(-1) * v, dst, dim=0, dim_size=n, reduce="sum").reshape(n, -1))


class MP(nn.Module):
    def __init__(self, d, depth):
        super().__init__(); self.depth = depth
        self.attn = nn.ModuleDict({k: MHA(4, d) for k in ("aba", "prp", "ajp", "pja")})
        self.mp_list = nn.ModuleDict({k: nn.ModuleList(nn.Linear(d, d) for _ in range(depth - 1)) for k in ("aba", "prp")})
        self.node_last_layer = nn.ModuleDict({k: nn.Linear(3 * d, d) for k in ("a", "p", "junc")})


class PepLandNet(nn.Module):
    def __init__(self, act, depth, atom=42, bond=14, frag=196, d=300):
        super().__init__(); self.act = act
        self.w_atom, self.w_bond, self.w_pharm, self.w_reac, self.w_junc = nn.Linear(atom, d), nn.Linear(bond, d), nn.Linear(frag, d), nn.Linear(bond, d), nn.Linear(atom + frag, d)
        self.mp = MP(d, depth); self.atom, self.frag = atom, frag

    def forward(self, b):
        act, mp = self.act, self.mp; na, nf = len(b["fa"]), len(b["fp"])
        f = {"a": act(self.w_atom(b["fa"])), "p": act(self.w_pharm(b["fp"]))}
        ja = act(self.w_junc(torch.cat([b["fa"], b["fa"].new_zeros(na, self.frag)], 1))); jp = act(self.w_junc(torch.cat([b["fp"].new_zeros(nf, self.atom), b["fp"]], 1)))
        rel = {}
        for key, t, edges, x, lin, n, node_graph in (("aba", "a", b["ab"], b["xab"], self.w_bond, na, b["ga"]), ("prp", "p", b["pp"], b["xpp"], self.w_reac, nf, b["gp"])):
            x = act(lin(x)); src, dst = edges
            deg = torch.zeros(n, device=x.device).index_add_(0, dst, torch.ones(len(dst), device=x.device)); per_graph = torch.zeros(b["n"], device=x.device).index_add_(0, node_graph, deg)
            rel[key] = dict(t=t, x=x, h=x, src=src, dst=dst, n=n, got=(deg > 0)[:, None], alone=(per_graph[node_graph] == 0)[:, None])
        h = dict(f)

        def arrive(r, new, old):  # DGL: nodes without messages become 0, peptides without this kind of edge keep their value
            return torch.where(r["alone"], old, torch.where(r["got"], new, torch.zeros_like(new)))

        a2p, at = b["a2p"], torch.arange(na, device=ja.device)
        for i in range(mp.depth - 1):
            h = {r["t"]: arrive(r, mp.attn[k](h[r["t"]], r["h"], r["dst"], r["n"]) + h[r["t"]], h[r["t"]]) for k, r in rel.items()}
            jp = mp.attn["ajp"](jp, ja, a2p, nf) + jp
            ja = mp.attn["pja"](ja, jp[a2p], at, na) + ja
            for k, r in rel.items():
                rev = r["h"][torch.arange(len(r["h"]), device=ja.device) ^ 1]
                r["h"] = act(r["x"] + mp.mp_list[k][i](h[r["t"]][r["src"]] - rev))
        last = mp.node_last_layer
        h = {r["t"]: arrive(r, last[r["t"]](torch.cat([scatter(r["h"], r["dst"], dim=0, dim_size=r["n"], reduce="sum"), h[r["t"]], f[r["t"]]], 1)), h[r["t"]]) for r in rel.values()}
        jp = last["junc"](torch.cat([scatter(ja, a2p, dim=0, dim_size=nf, reduce="sum"), jp, f["p"]], 1))
        ja = last["junc"](torch.cat([jp[a2p], ja, f["a"]], 1))
        ea, ep, n = (h["a"] + ja) / 2, h["p"], b["n"]
        total = scatter(ea, b["ga"], dim=0, dim_size=n, reduce="sum") + scatter(ep, b["gp"], dim=0, dim_size=n, reduce="sum")
        return total / (torch.bincount(b["ga"], minlength=n) + torch.bincount(b["gp"], minlength=n))[:, None]  # authors' 'avg' pooling


def load_net():
    r = torch.load(ROOT / "data/pepland_ref.pt", map_location="cpu", weights_only=False)
    act = getattr(nn, r["act"])(); net = PepLandNet(act, r["depth"])
    miss, extra = net.load_state_dict(r["state"], strict=False)
    assert not miss and all(k.startswith(("readout", "out")) for k in extra), (miss, extra[:5])
    return net, r


class Table:
    """all graphs of a dataset as flat tensors on the GPU; batch(idx) joins the wanted ones"""

    def __init__(self, items, device):
        T = lambda k, axis=0: torch.cat([torch.as_tensor(i[k]) for i in items], dim=axis).to(device)
        n = lambda k, axis=0: torch.tensor([i[k].shape[axis] for i in items], device=device)
        self.fa, self.mass, self.fp, self.a2p, self.ab, self.xab, self.pp, self.xpp = T("fa"), T("mass"), T("fp"), T("a2p").long(), T("ab", 1).long(), T("xab"), T("pp", 1).long(), T("xpp")
        self.n = {"a": n("fa"), "p": n("fp"), "ab": n("ab", 1), "pp": n("pp", 1)}; self.start = {k: torch.cumsum(v, 0) - v for k, v in self.n.items()}

    def _take(self, kind, idx):
        n = self.n[kind][idx]; b = torch.repeat_interleave(torch.arange(len(idx), device=idx.device), n); first = torch.cumsum(n, 0) - n
        return torch.arange(int(n.sum()), device=idx.device) - first[b] + self.start[kind][idx][b], b, first

    def batch(self, idx):
        a, ga, a0 = self._take("a", idx); p, gp, p0 = self._take("p", idx); e, ge, _ = self._take("ab", idx); r, gr, _ = self._take("pp", idx)
        return dict(fa=torch.cat([self.fa[a].float(), self.mass[a]], 1), fp=self.fp[p].float(), a2p=self.a2p[a] + p0[ga], ab=self.ab[:, e] + a0[ge], xab=self.xab[e].float(),
                    pp=self.pp[:, r] + p0[gr], xpp=self.xpp[r].float(), ga=ga, gp=gp, n=len(idx))


if __name__ == "__main__" and sys.argv[1:] == ["check"]:
    net, r = load_net(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    for dt in (torch.float32,):
        t = Table(r["graphs"], dev); net = net.to(dev).eval()
        with torch.no_grad(): mine = net(t.batch(torch.arange(len(r["graphs"]), device=dev))).cpu()
    d = (mine - r["emb"]).abs(); print(f"{len(d)} peptides | max |plain PyTorch - authors' DGL| = {d.max():.1e} | typical size of an embedding value {r['emb'].abs().mean():.3f} | correlation {torch.corrcoef(torch.stack([mine.flatten(), r['emb'].flatten()]))[0, 1]:.8f}")
