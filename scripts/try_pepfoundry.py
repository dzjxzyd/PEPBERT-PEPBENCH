import sys, types; _ob = types.ModuleType("openbabel"); _ob.openbabel = _ob.pybel = None; sys.modules["openbabel"] = _ob  # only needed for foreign SMILES
import sys, time; sys.path.insert(0, "/workspace/pepbert_eval/third_party/pepfoundry/pkg")
import torch, pandas as pd
from pepfoundry.interface import PepFoundry
t=time.time(); pf=PepFoundry(); print("load library", round(time.time()-t,2), "s")
def feats(s):
    m=pf.get_peptide(s, plot_peptide=False); x,e=pf.get_peptide_tensor_atomic_features(m, device="cpu")
    return dict(x=x, e=e, adj=pf.get_peptide_atomic_adjacency_matrix(m, device="cpu"), lab=pf.get_amino_acid_atom_mapping(m), aa=pf.get_amino_acid_features(s, device="cpu"), aadj=pf.get_amino_acid_adjacency_matrix(s, device="cpu", peptide_type="linear"))
f=feats("KRKGFLGI"); print({k:(tuple(v.shape), str(v.dtype)) for k,v in f.items()}); print("atom->residue", f["lab"].tolist()); print("aa features row0", f["aa"][0].tolist()); print("aa edges", f["aadj"].tolist())
s=pd.read_csv("/workspace/pepbert_eval/data/PepBenchData-50/antimicrobial/fasta.csv")["feature"].sample(150, random_state=1).tolist(); t=time.time(); bad=0
for q in s:
    try: feats(q)
    except Exception as ex: bad+=1; last=repr(ex)[:200]
print("150 random peptides:", round(time.time()-t,1), "s, failed", bad, last if bad else "")
