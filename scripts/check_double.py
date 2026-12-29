import sys; sys.path.insert(0, "/workspace/pepbert_eval/scripts")
import pepmnet_fast as M, torch, pandas as pd
from pepfoundry.interface import PepFoundry
pf = PepFoundry(); dev = "cuda"; seqs = pd.read_csv(M.ROOT / "data/PepBenchData-50/hemolytic/fasta.csv")["feature"].sample(40, random_state=3).tolist() + ["AK", "WW"]
items = [M.featurise(pf, s) for s in seqs]
for dt in (torch.float32, torch.float64):
    torch.manual_seed(0); it = [{k: (v.to(dt) if k in ("x", "e", "aa") else v) for k, v in i.items()} for i in items]
    t = M.Table(it, dev); t.aa = t.aa.to(dt); m = M.new_model(24, 16).to(dev).to(dt).eval(); idx = torch.arange(len(seqs), device=dev); mine = M.forward(m, t.batch(idx)); ref = []
    for i in range(len(seqs)):
        q = {k: v.to(dev) for k, v in it[i].items()}; ref.append(m(q["x"], q["adj"], q["e"], torch.zeros(len(q["x"]), dtype=torch.long, device=dev), torch.tensor([0]), q["lab"], [(0, q["aa"])], [(0, q["aadj"].long())])[0])
    d = (torch.cat(ref) - mine).abs(); r = m.nn_gat_1
    print(dt, "max diff %.1e" % d.max().item(), "at peptide length", len(seqs[int(d.argmax())]), "| relative %.1e" % (d / torch.cat(ref).abs()).max().item())
