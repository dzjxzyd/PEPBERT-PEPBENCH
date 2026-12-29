"""PepMNet and PepLand on PepBenchmark: official splits, seeds and metrics; early stopping on validation loss, best epoch kept.

PepMNet          trained from scratch per dataset with its authors' settings (Adam 5e-4, weight decay 1e-5, at most 100 epochs).
                 Its released weights were trained on antimicrobial labels, so starting from them would leak test answers on those tasks.
PepLand          released weights, whole network fine-tuned like the paper's language models (5e-5, at most 50 epochs, patience 5).
PepLand-frozen   released weights kept fixed, only the authors' small prediction head is trained: the default way their code uses the model.
"""
import sys
sys.modules["apex"] = None
import argparse, copy, json, os, pickle, time, traceback
from pathlib import Path

ROOT = Path("/workspace/pepbert_eval"); sys.path[:0] = [str(ROOT / "bench/repo/src"), str(Path(__file__).parent)]
import numpy as np
import torch
import torch.nn as nn
from pepbenchmark.dataset_manager.single_dataset import SinglePeptideDatasetManager
from pepbenchmark.evaluator import evaluate_classification, evaluate_regression
from pepbenchmark.metadata import DATASET_MAP
from pepbenchmark.utils.seed import set_seed

DATA = ROOT / "data/PepBenchData-50"; DEV = "cuda"
NC = ["nc-antibacterial", "nc-antifungal", "nc-antimicrobial", "nc-hemolytic", "nc-cpp_pampa"]
CANON = [n for n, m in DATASET_MAP.items() if m.is_nature and m.group.value != "PepPI" and (DATA / n / "hybrid_split.json").exists()]
SIZE = {n: sum(1 for _ in open(DATA / n / "label.csv")) - 1 for n in CANON + NC}
SET = {"PepMNet": dict(lr=5e-4, wd=1e-5, epochs=100, patience=10), "PepLand": dict(lr=5e-5, wd=0.0, epochs=50, patience=5), "PepLand-frozen": dict(lr=1e-3, wd=0.0, epochs=50, patience=5)}


class Head(nn.Sequential):
    """PepLand's PropertyPredictor head: 300 -> 256 -> 128 -> 1, ReLU, dropout 0.1"""
    def __init__(self):
        super().__init__(nn.Linear(300, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1))


class Vectors:
    def __init__(self, x): self.x = x
    def batch(self, idx): return self.x[idx]


def prepare(key, dataset):
    """-> (table, model factory, forward(model, batch), usable rows)"""
    feat = "fasta" if key == "PepMNet" else "smiles"
    ds = SinglePeptideDatasetManager(dataset, official_feature_names=[feat, "label"], dataset_dir=str(DATA)); rows = [str(s) for s in ds.features[feat]]
    if key == "PepMNet":
        import pepmnet_fast as F
        cache = pickle.load(open(ROOT / "data/pepmnet_features.pkl", "rb"))["feat"]; ok = np.array([s in cache for s in rows])
        items = [{k: torch.from_numpy(v) for k, v in cache[s].items()} for s in rows if s in cache]; del cache
        t = F.Table(items, DEV); raw = t.batch
        t.batch = lambda idx: (lambda b: dict(b, x=b["x"].float(), e=b["e"].float(), adj=b["adj"].long(), res=b["res"].long()))(raw(idx))
        dims = items[0]["x"].shape[1], items[0]["e"].shape[1]
        return ds, t, lambda: F.new_model(*dims).to(DEV), F.forward, ok
    import pepland_fast as F
    cache = pickle.load(open(ROOT / "data/pepland_graphs.pkl", "rb"))["feat"]; ok = np.array([s in cache for s in rows]); t = F.Table([cache[s] for s in rows if s in cache], DEV); del cache
    if key == "PepLand-frozen":
        net = F.load_net()[0].to(DEV).eval()
        with torch.no_grad(): x = torch.cat([net(t.batch(i)) for i in torch.arange(int(ok.sum()), device=DEV).split(256)])
        return ds, Vectors(x), lambda: Head().to(DEV), lambda m, b: m(b).view(-1), ok

    class Full(nn.Module):
        def __init__(self): super().__init__(); self.net, self.head = F.load_net()[0], Head()
        def forward(self, b): return self.head(self.net(b)).view(-1)
    return ds, t, lambda: Full().to(DEV), lambda m, b: m(b), ok


def train(key, task, table, make, fwd, y, tr, va, te, seed):
    c = SET[key]; set_seed(seed); model = make(); opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=c["lr"], weight_decay=c["wd"])
    loss_fn = nn.BCEWithLogitsLoss() if task != "regression" else nn.MSELoss()

    def predict(idx):
        model.eval()
        with torch.no_grad(): return torch.cat([fwd(model, table.batch(i)) for i in idx.split(256)])
    best, state, wait, hist = float("inf"), None, 0, []
    for _ in range(c["epochs"]):
        model.train()
        for i in tr[torch.randperm(len(tr), device=DEV)].split(64):
            opt.zero_grad(); loss_fn(fwd(model, table.batch(i)), y[i]).backward(); opt.step()
        v = loss_fn(predict(va), y[va]).item(); hist.append(v)
        if v < best: best, state, wait = v, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= c["patience"]: break
    if state is None: raise RuntimeError("validation loss was never finite")
    model.load_state_dict(state)
    return predict(va), predict(te), hist, sum(p.numel() for p in model.parameters())


def run_dataset(key, dataset, folds, tag):
    out = ROOT / "results/single" / (key + tag) / dataset; out.mkdir(parents=True, exist_ok=True); ready = None
    for fold in folds:
        res, lock = out / f"fold_{fold}.json", out / f"fold_{fold}.lock"
        if res.exists(): continue
        try: os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
        except FileExistsError: continue
        t0 = time.time()
        try:
            ready = ready or prepare(key, dataset); ds, table, make, fwd, ok = ready
            task = DATASET_MAP[dataset].type.value; split = ds.set_official_split_indices("ecfp_split" if dataset in NC else "hybrid_split", fold_seed=fold)
            pos = np.cumsum(ok) - 1; y = torch.tensor(np.array(ds.features["label"], dtype=np.float32)[ok], device=DEV)
            tr, va, te = (torch.tensor([pos[i] for i in split[k] if ok[i]], device=DEV) for k in ("train", "valid", "test")); lost = {k: int(sum(not ok[i] for i in split[k])) for k in ("train", "valid", "test")}
            t1 = time.time(); pv, pt, hist, n_par = train(key, task, table, make, fwd, y, tr, va, te, 42 + fold); m = {}
            for name, p, idx in (("valid", pv, va), ("test", pt, te)):
                p, t = p.cpu().numpy(), y[idx].cpu().numpy(); s = p if task == "regression" else 1 / (1 + np.exp(-p.astype(np.float64)))
                m[name] = evaluate_regression(t, p) if task == "regression" else evaluate_classification(t.astype(int), (s > 0.5).astype(int), s)
                np.savez_compressed(out / f"fold_{fold}.{name}.npz", y=t, score=s)
            res.write_text(json.dumps(dict(model=key, dataset=dataset, task=task, fold=fold, split="ecfp_split" if dataset in NC else "hybrid_split", **SET[key], **m, n=[len(tr), len(va), len(te)], lost=lost,
                                           train_seconds=time.time() - t1, total_seconds=time.time() - t0, params=n_par, val_loss=hist), default=float))
            k = "mae" if task == "regression" else "roc-auc"; print(f"[done] {key}{tag} {dataset} fold{fold} {k}={m['test'][k]:.4f} epochs={len(hist)} {time.time()-t0:.0f}s lost={sum(lost.values())}", flush=True)
        except Exception:
            (out / f"fold_{fold}.error").write_text(traceback.format_exc()); print(f"[ERROR] {key} {dataset} fold{fold}\n{traceback.format_exc()}", flush=True)
        finally: lock.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--datasets", nargs="+"); ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4]); ap.add_argument("--tag", default="")
    a = ap.parse_args(); torch.set_num_threads(2); torch.cuda.set_per_process_memory_fraction(0.12)
    for m in a.models:
        for d in sorted(a.datasets or (CANON if m == "PepMNet" else CANON + NC), key=lambda n: -SIZE[n]): run_dataset(m, d, a.folds, a.tag)
    print("[worker finished]", flush=True)
