import sys; sys.argv = ["x", "none"]; sys.path.insert(0, "/workspace/pepbert_eval/scripts")
import torch, dgl, pepland_graphs as G
from pepland.model.core import PepLandFeatureExtractor
from pepland.utils.readout import pool_atom_fragment, split_batch
r = torch.load(G.ROOT / "data/pepland_ref.pt"); k = PepLandFeatureExtractor(model_path=str(G.CKPT), pooling="avg", padding_mode="exclude").double().eval(); out = []
for s in r["smiles"][::3]:
    g = k.tokenize([s])[0]
    for n in ("a", "p"):
        for f in ("f", "f_junc"): g.nodes[n].data[f] = g.nodes[n].data[f].double()
    for e in (("a", "b", "a"), ("p", "r", "p")): g.edges[e].data["x"] = g.edges[e].data["x"].double()
    out.append(k([g]) if False else pool_atom_fragment(*[split_batch(dgl.batch([g]), "a", "f", "cpu")[:0]] * 2, [], []) if False else None); bg = dgl.batch([g])
    with torch.no_grad(): a, p = k.model(bg)
    out[-1] = torch.cat([a, p]).mean(0)
torch.save(torch.stack(out), G.ROOT / "data/pepland_ref_double.pt"); print("double reference", len(out))
