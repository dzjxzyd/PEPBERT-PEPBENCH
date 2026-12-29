"""HELM-BERT inside the interaction code: same vectors as the plain model? and what does a no-skill guess score on the two interaction sets?"""
import sys; sys.path.insert(0, "/workspace/pepbert_eval/scripts")
import eval_ppi as P, numpy as np, pandas as pd, torch, json
from transformers import AutoModel, AutoTokenizer, AutoModelForSequenceClassification
tok = AutoTokenizer.from_pretrained(str(P.HELM_DIR), trust_remote_code=True); H = P.HelmTokenizer(tok); C = P.CachedTokenizer(H)
pep = pd.read_csv(P.DATA / "PpI/pep_fasta.csv")["feature"].astype(str); pep = pep.drop_duplicates().sample(200, random_state=0).tolist()
print("peptide lengths", min(map(len, pep)), "-", max(map(len, pep)), "| padded to", H.n, "tokens")
b = P.HelmBackbone().cuda().eval(); plain = AutoModel.from_pretrained(str(P.HELM_DIR), trust_remote_code=True).cuda().eval()
seq = AutoModelForSequenceClassification.from_pretrained(str(P.HELM_DIR), trust_remote_code=True, num_labels=2).cuda().eval()
kw = dict(add_special_tokens=True, padding="max_length", truncation=True, max_length=60, return_tensors="pt")
with torch.no_grad():
    enc = [C(" ".join(s), **kw) for s in pep]; ids, mask = (torch.stack([e[k].squeeze(0) for e in enc]).cuda() for k in ("input_ids", "attention_mask"))
    a = b(input_ids=ids, attention_mask=mask, output_hidden_states=True).last_hidden_state[:, 0]
    one = torch.cat([plain(**{k: v.cuda() for k, v in tok(P.fasta_to_helm(s), return_tensors="pt").items() if k in ("input_ids", "attention_mask")}).pooler_output for s in pep])
    base = [m for n, m in seq.named_children()][0]; q = base(input_ids=ids, attention_mask=mask).pooler_output
print("classification model parts", [n for n, _ in seq.named_children()])
print("interaction path vs one peptide at a time, largest difference", float((a - one).abs().max()), "| vs the encoder of the single-peptide path", float((a - q).abs().max()), "| typical size", float(a.abs().mean()))
z = a - a.mean(0); print("spread between peptides / size of the common part:", float(z.norm(dim=1).mean() / a.mean(0).norm()))
print("masks right:", all(int(e["attention_mask"].sum()) == len(tok(P.fasta_to_helm(s))["input_ids"]) for e, s in zip(enc, pep)))
from pepbenchmark.dataset_manager.ppi_dataset import PPIDatasetManager
for d in ("PpI", "PpI_ba"):
    y = pd.read_csv(P.DATA / d / "label.csv").iloc[:, -1].astype(float).to_numpy(); print(d, "n", len(y), "mean", round(y.mean(), 4), "files", sorted(x.name for x in (P.DATA / d).iterdir())[:12])
