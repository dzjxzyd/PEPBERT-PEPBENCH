"""Control on the public splits: the benchmark's own fingerprint models (ECFP6, default settings, the paper's library versions).
RF, XGBoost and LightGBM on the five modified single-peptide sets, whose published size differs by 1-2% from the paper's table; RF also on the canonical sets, to check this script against the paper."""
import sys
sys.modules["apex"] = None
import json, os, shutil, time, traceback
from multiprocessing import Pool
from pathlib import Path
ROOT = Path("/workspace/pepbert_eval"); sys.path[:0] = ["/workspace/webtest/fp", str(ROOT / "bench/repo/src")]
import numpy as np
from pepbenchmark.dataset_manager.single_dataset import SinglePeptideDatasetManager
from pepbenchmark.metadata import DATASET_MAP
from pepbenchmark.model.fp_model import build_fp_model
DATA = ROOT / "data/PepBenchData-50"
NC = ["nc-antibacterial", "nc-antifungal", "nc-antimicrobial", "nc-hemolytic", "nc-cpp_pampa"]
CANON = [n for n, m in DATASET_MAP.items() if m.is_nature and m.group.value != "PepPI" and (DATA / n / "hybrid_split.json").exists()]
KEY = {"RF": "rf", "XGBoost": "xgboost", "LightGBM": "lightgbm"}


def one(job):
    model, d, fold = job; out = ROOT / "results/single" / model / d; out.mkdir(parents=True, exist_ok=True); res = out / f"fold_{fold}.json"; tmp = Path(f"/workspace/webtest/tmp/{model}_{d}_{fold}")
    if res.exists(): return None
    t = time.time()
    try:
        task = DATASET_MAP[d].type.value; split = "ecfp_split" if d in NC else "hybrid_split"
        ds = SinglePeptideDatasetManager(d, official_feature_names=["ecfp6", "label"], dataset_dir=str(DATA))
        m = build_fp_model(KEY[model], dataset=ds, task_type=task, fingerprint_type="ecfp6", **({"verbose": -1, "n_jobs": 2} if model == "LightGBM" else {"n_jobs": 2}))
        m.save_results = lambda *_a, **_k: None
        r = m.run(run_seed=42 + fold, fold_seed=fold, split_type=split, base_dir=str(tmp))
        bits = np.asarray(ds.features["ecfp6"][0]).shape[-1]
        res.write_text(json.dumps(dict(model=model, dataset=d, task=task, fold=fold, split=split, valid=r.valid_metrics, test=r.test_metrics, n=[r.train_samples, r.valid_samples, r.test_samples], bits=int(bits), total_seconds=time.time() - t), default=float))
        return f"[done] {model} {d} fold{fold} {r.test_metrics['mae' if task == 'regression' else 'roc-auc']:.4f} bits {bits} {time.time() - t:.0f}s"
    except Exception: return f"[ERROR] {model} {d} fold{fold}\n{traceback.format_exc()}"
    finally: shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    size = {d: sum(1 for _ in open(DATA / d / "label.csv")) for d in CANON + NC}
    jobs = [(m, d, f) for d in NC for m in KEY for f in range(5)] + [("RF", d, f) for d in sorted(CANON, key=lambda d: -size[d]) for f in range(5)]
    with Pool(36, maxtasksperchild=4) as p:
        for r in p.imap_unordered(one, jobs, chunksize=1):
            if r: print(r, flush=True)
    print("[finished]", len(jobs), "runs", flush=True)
