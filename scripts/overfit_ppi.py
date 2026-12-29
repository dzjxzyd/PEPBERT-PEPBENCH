"""Can each peptide encoder memorise 512 pairs inside the interaction code? If yes, its weights are being trained and the adapter works."""
import sys; sys.path.insert(0, "/workspace/pepbert_eval/scripts")
import eval_ppi as P, numpy as np, torch, json
from transformers import AutoModel, AutoTokenizer
from sklearn.metrics import roc_auc_score
key, lr, epochs = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
ds = P.PPIDatasetManager("PpI", official_feature_names=["prot_fasta", "pep_fasta", "label"], dataset_dir=str(P.DATA))
prot = P.mean_vectors("PpI"); row = {s: k for k, s in enumerate(prot["seqs"])}; v = prot["vec"].numpy(); ds.features["prot_esm2_150_embedding"] = [v[row[s]] for s in ds.features["prot_fasta"]]
whole = ds.get_train_val_test_features
def small(*a, **k):
    tr, _, _ = whole(*a, **k); y = np.array(tr["label"]).astype(int); g = np.random.default_rng(0); i = np.concatenate([g.choice(np.where(y == c)[0], 256, replace=False) for c in (0, 1)]); s = {n: [x[j] for j in i] for n, x in tr.items()}; return s, s, s
ds.get_train_val_test_features = small
torch.manual_seed(42)
if key == "HELM-BERT": pep, tok = P.HelmBackbone(), P.HelmTokenizer(AutoTokenizer.from_pretrained(str(P.HELM_DIR), trust_remote_code=True))
else: pep, tok = AutoModel.from_pretrained(P.HF[key]), AutoTokenizer.from_pretrained(P.HF[key], use_fast=False)
before = {n: p.detach().clone() for n, p in pep.named_parameters()}
r = P.build_ppi_model(model_type="ppi", dataset=ds, peptide_encoding="plm", protein_model=P.PROT, peptide_model=key, freeze_protein_encoder=True, freeze_peptide_encoder=False, task_type="binary_classification", epochs=epochs, batch_size=16,
                      learning_rate=lr, early_stopping_patience=epochs, base_dir=f"/workspace/webtest/tmp/overfit_{key}_{lr}", peptide_backbone=pep, protein_encoding="embedding", protein_feature_key="prot_esm2_150_embedding")
r.protein_tokenizer, r.peptide_tokenizer = None, P.CachedTokenizer(tok); r.experiment_manager.save_results = r.experiment_manager.save_model = lambda *a, **k: None
m = r.run(run_seed=42, fold_seed=0, split_type="protein_mmseqs_cold_split"); h = [round(x["val_loss"], 3) for x in r.training_history]
now = dict(pep.named_parameters()); moved = [n for n in before if not torch.equal(before[n], now[n].detach().cpu())]
print(f"[overfit] {key} lr {lr}: loss on the 512 pairs after epochs 1,5,10,...: {[h[i] for i in range(len(h)) if i == 0 or (i + 1) % 5 == 0]} | ROC-AUC on them {m.test_metrics['roc-auc']:.3f} | encoder weights changed: {len(moved)} of {len(before)} tensors; not changed: {[n for n in before if n not in moved][:6]}", flush=True)
