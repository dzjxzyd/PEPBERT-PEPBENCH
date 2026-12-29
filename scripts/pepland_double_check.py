import sys; sys.path.insert(0, "/workspace/pepbert_eval/scripts")
import torch, pepland_fast as F
net, r = F.load_net(); net = net.double().eval(); g = r["graphs"][::3]; t = F.Table(g, "cpu"); b = t.batch(torch.arange(len(g))); b = {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in b.items()}
with torch.no_grad(): m = net(b)
print("double precision, max difference to the authors' code: %.1e over %d peptides" % ((m - torch.load(F.ROOT / "data/pepland_ref_double.pt")).abs().max().item(), len(g)))
