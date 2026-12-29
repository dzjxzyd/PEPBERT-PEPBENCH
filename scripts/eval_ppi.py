"""The two canonical peptide-protein interaction datasets (PpI, PpI_ba) with PepBenchmark's own PPI code.

Paper setting: frozen ESM2-150M protein encoder, trainable peptide encoder, protein_mmseqs_cold_split, 50 epochs max,
batch 16, lr 1e-4, early stopping patience 5, five (run_seed, fold_seed) pairs.
The protein encoder is frozen and has no dropout, so its vectors are computed once per protein and looked up during training.

--protein cls   the <cls> vector, what the benchmark code does when it runs the frozen encoder itself
--protein mean  the benchmark's precomputed "prot_esm2_150_embedding": mean over all tokens (convert.Fasta2Embedding), read in its "embedding" mode
"""
import sys
sys.modules["apex"] = None
import argparse, json, os, shutil, time, traceback
from pathlib import Path

ROOT = Path("/workspace/pepbert_eval")
sys.path[:0] = [str(ROOT / "bench/repo/src"), str(Path(__file__).parent)]
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer
from transformers.modeling_outputs import BaseModelOutput
from pepbenchmark.dataset_manager.ppi_dataset import PPIDatasetManager
from pepbenchmark.model.ppi_model import build_ppi_model
import pepbert_hf as H

DATA = ROOT / "data/PepBenchData-50"
TASK = {"PpI": "binary_classification", "PpI_ba": "regression"}
PROT = "facebook/esm2_t30_150M_UR50D"
HF = {"ESM2-8M": "facebook/esm2_t6_8M_UR50D"}
HELM_DIR = ROOT / "weights_other/helm-bert"


def protein_vectors(dataset):
    """ESM2-150M <cls> vector per unique protein, truncated exactly as the benchmark does (95th percentile + 5)."""
    f = ROOT / f"data/{dataset}_prot.pt"
    if f.exists():
        return torch.load(f, weights_only=True)
    seqs = pd.read_csv(DATA / dataset / "prot_fasta.csv")["feature"].astype(str).tolist()
    max_len = min(int(np.percentile([len(s) for s in seqs], 95)) + 5, 2048)
    uniq = sorted(set(seqs), key=len)
    tok = AutoTokenizer.from_pretrained(PROT, use_fast=False)
    model = AutoModel.from_pretrained(PROT).cuda().eval()
    out = {}
    with torch.no_grad():
        for s in uniq:
            b = tok(" ".join(s), add_special_tokens=True, truncation=True, max_length=max_len, return_tensors="pt").to("cuda")
            out[s] = model(**b).last_hidden_state[0, 0].float().cpu()
    d = {"seqs": uniq, "vec": torch.stack([out[s] for s in uniq]), "max_len": max_len}
    torch.save(d, f)
    print(f"{dataset}: {len(uniq)} proteins, max_len {max_len}", flush=True)
    return d


def mean_vectors(dataset):
    """what convert.Fasta2Embedding writes: mean over every token incl. <cls> and <eos>, at most 1024 tokens"""
    f = ROOT / f"data/{dataset}_prot_mean.pt"
    if f.exists():
        return torch.load(f, weights_only=True)
    uniq = sorted(set(pd.read_csv(DATA / dataset / "prot_fasta.csv")["feature"].astype(str)), key=len)
    tok = AutoTokenizer.from_pretrained(PROT, use_fast=False)
    model = AutoModel.from_pretrained(PROT).cuda().eval()
    vec = []
    with torch.no_grad():
        for s in uniq:
            b = tok(s, truncation=True, max_length=1024, return_tensors="pt").to("cuda")
            vec.append(model(**b).last_hidden_state[0].float().mean(0).cpu())
    d = {"seqs": uniq, "vec": torch.stack(vec), "max_len": 1024}
    torch.save(d, f)
    print(f"{dataset}: {len(uniq)} proteins, mean vectors", flush=True)
    return d


class HelmTokenizer:
    """peptide letters -> HELM -> HELM-BERT tokens, padded to the longest peptide of the benchmark (50 residues)"""
    def __init__(self, tok):
        self.tok, self.n = tok, len(tok(fasta_to_helm("A" * 50))["input_ids"])

    def __call__(self, text, **kw):
        return self.tok(fasta_to_helm(text.replace(" ", "")), **dict(kw, max_length=self.n))


def fasta_to_helm(s):
    return "PEPTIDE1{" + ".".join(s) + "}$$$$"


class HelmBackbone(torch.nn.Module):
    """HELM-BERT with its own pooling; the benchmark reads position 0"""
    def __init__(self):
        super().__init__()
        self.m = AutoModel.from_pretrained(str(HELM_DIR), trust_remote_code=True)

    def forward(self, input_ids=None, attention_mask=None, **_):
        return BaseModelOutput(last_hidden_state=self.m(input_ids=input_ids, attention_mask=attention_mask).pooler_output.unsqueeze(1))


class IndexTokenizer:
    """protein sequence -> row number in the vector table"""
    def __init__(self, seqs):
        self.i = {s: k for k, s in enumerate(seqs)}

    def __call__(self, text, **_):
        return {"input_ids": torch.tensor([[self.i[text.replace(" ", "")]]]), "attention_mask": torch.ones(1, 1, dtype=torch.long)}


class CachedTokenizer:
    """same output as the wrapped tokenizer, remembered per sequence (the benchmark tokenizes every item every epoch)"""
    def __init__(self, tok):
        self.tok, self.c = tok, {}

    def __call__(self, text, **kw):
        if text not in self.c:
            self.c[text] = dict(self.tok(text, **kw))
        return self.c[text]


class TableBackbone(torch.nn.Module):
    def __init__(self, vec):
        super().__init__()
        self.table = torch.nn.Embedding.from_pretrained(vec, freeze=True)

    def forward(self, input_ids=None, **_):
        return BaseModelOutput(last_hidden_state=self.table(input_ids))


def run_one(model_key, dataset, fold, lr, batch, tag, protein):
    out = ROOT / "results/ppi" / (model_key + tag) / dataset
    out.mkdir(parents=True, exist_ok=True)
    res, lock = out / f"fold_{fold}.json", out / f"fold_{fold}.lock"
    if res.exists():
        return
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        return
    tmp = ROOT / "tmp" / f"ppi_{model_key}{tag}__{dataset}__{fold}"
    t0 = time.time()
    try:
        ds = PPIDatasetManager(dataset, official_feature_names=["prot_fasta", "pep_fasta", "label"], dataset_dir=str(DATA))
        if protein == "mean":
            prot = mean_vectors(dataset); row = {s: k for k, s in enumerate(prot["seqs"])}; v = prot["vec"].numpy()
            ds.features["prot_esm2_150_embedding"] = [v[row[s]] for s in ds.features["prot_fasta"]]
            side = dict(protein_encoding="embedding", protein_feature_key="prot_esm2_150_embedding")
        else:
            prot = protein_vectors(dataset)
            side = dict(protein_encoding="plm", protein_backbone=TableBackbone(prot["vec"]))
        torch.manual_seed(42 + fold)
        if model_key == "HELM-BERT":
            pep, tok = HelmBackbone(), HelmTokenizer(AutoTokenizer.from_pretrained(str(HELM_DIR), trust_remote_code=True))
        elif model_key in HF:
            pep, tok = AutoModel.from_pretrained(HF[model_key]), AutoTokenizer.from_pretrained(HF[model_key], use_fast=False)
        else:
            repo, pooling = H.split_name(model_key)
            pep, tok = H.PepBertBackbone(repo, pooling), H.load_tokenizer(repo)
        r = build_ppi_model(model_type="ppi", dataset=ds, peptide_encoding="plm", protein_model=PROT,
                            peptide_model=HF.get(model_key, model_key), freeze_protein_encoder=True, freeze_peptide_encoder=False,
                            task_type=TASK[dataset], epochs=50, batch_size=batch, learning_rate=lr, early_stopping_patience=5, base_dir=str(tmp),
                            peptide_backbone=pep, **side)
        r.protein_tokenizer, r.peptide_tokenizer = IndexTokenizer(prot["seqs"]) if protein == "cls" else None, CachedTokenizer(tok)
        # the benchmark's own writers fail on float32 metrics and store a full model per run; this script saves the scores itself
        r.experiment_manager.save_results = r.experiment_manager.save_model = lambda *a, **k: None
        m = r.run(run_seed=42 + fold, fold_seed=fold, split_type="protein_mmseqs_cold_split")
        res.write_text(json.dumps({"model": model_key, "dataset": dataset, "task": TASK[dataset], "fold": fold, "lr": lr, "batch": batch, "protein": protein,
                                   "valid": m.valid_metrics, "test": m.test_metrics, "n": [m.train_samples, m.valid_samples, m.test_samples],
                                   "val_loss": [h["val_loss"] for h in r.training_history], "total_seconds": time.time() - t0}, default=float))
        key = "roc-auc" if TASK[dataset] != "regression" else "mae"
        print(f"[done] {model_key}{tag} {dataset} fold{fold} {key}={m.test_metrics[key]:.4f} epochs={len(r.training_history)} {time.time()-t0:.0f}s", flush=True)
    except Exception:
        (out / f"fold_{fold}.error").write_text(traceback.format_exc())
        print(f"[ERROR] {model_key} {dataset} fold{fold}\n{traceback.format_exc()}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+", default=["PpI", "PpI_ba"])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--tag", default="")
    ap.add_argument("--protein", choices=["cls", "mean"], default="cls")
    ap.add_argument("--prepare", action="store_true", help="only compute the protein vectors")
    a = ap.parse_args()
    torch.set_num_threads(2)
    if a.prepare:
        for d in a.datasets:
            (mean_vectors if a.protein == "mean" else protein_vectors)(d)
        sys.exit()
    for d in a.datasets:
        for m in a.models:
            for f in a.folds:
                run_one(m, d, f, a.lr, a.batch, a.tag, a.protein)
    print("[worker finished]", flush=True)
