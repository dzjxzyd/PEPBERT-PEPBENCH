"""Other published peptide models on PepBenchmark, same protocol and same training code as eval_single.py.

HELM-BERT (Flansma/helm-bert) reads HELM, so it also covers the five nc- single-peptide sets (paper split for those: ecfp_split).
"""
import argparse, json, os, shutil, sys, time, traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import eval_single as E  # paths, apex guard, dataset list, prediction-saving runner
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, TrainingArguments

P, ROOT, DATA = E.P, E.ROOT, E.DATA
NC = ["nc-antibacterial", "nc-antifungal", "nc-antimicrobial", "nc-hemolytic", "nc-cpp_pampa"]
SIZE = dict(E.SIZE, **{n: sum(1 for _ in open(DATA / n / "label.csv")) - 1 for n in NC if (DATA / n / "label.csv").exists()})
HELM_DIR = ROOT / "weights_other/helm-bert"


def fasta_to_helm(s):
    return "PEPTIDE1{" + ".".join(s) + "}$$$$"


def fix_helm(h):
    """benchmark: '...$$$V2.0' or '...$conn$$V2.0'; HELM-BERT's training text: '...$$$$' or '...$conn$$$'"""
    assert h.endswith("V2.0"), h
    return h[:-4] + "$"


# keep only the model in each epoch checkpoint: the optimiser state is never read back
_args = P.TrainerFactory.build_training_arguments
def _slim_args(config, output_dir, seed):
    a = _args(config=config, output_dir=output_dir, seed=seed)
    a.save_only_model = True
    return a
P.TrainerFactory.build_training_arguments = staticmethod(_slim_args)


class HelmRunner(E.Runner):
    inputs = "helm"

    def _build_runtime(self):
        tok = AutoTokenizer.from_pretrained(str(HELM_DIR), trust_remote_code=True)
        model, info = AutoModelForSequenceClassification.from_pretrained(
            str(HELM_DIR), trust_remote_code=True, num_labels=self.task_adapter.get_num_labels(),
            problem_type=self.task_adapter.get_problem_type(), output_loading_info=True)
        assert all(k.startswith("classifier") for k in info["missing_keys"]), info["missing_keys"]  # only the new head may be fresh
        return tok, model, P.DatasetBuilder(tokenizer=tok, task_adapter=self.task_adapter, max_length=512)


RUNNERS = {"HELM-BERT": HelmRunner}


def load(dataset, inputs):
    nc = dataset in NC
    ds = E.SinglePeptideDatasetManager(dataset, official_feature_names=["helm" if nc else "fasta", "label"], dataset_dir=str(DATA))
    if inputs == "helm":  # the benchmark's PLM code reads the feature called "fasta"
        ds.features["fasta"] = [fix_helm(h) for h in ds.features.pop("helm")] if nc else [fasta_to_helm(s) for s in ds.features["fasta"]]
    return ds, "ecfp_split" if nc else "hybrid_split"


def run_one(key, dataset, fold, lr, tag):
    out = ROOT / "results/single" / (key + tag) / dataset
    out.mkdir(parents=True, exist_ok=True)
    res, lock = out / f"fold_{fold}.json", out / f"fold_{fold}.lock"
    if res.exists():
        return
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        return
    tmp = ROOT / "tmp" / f"{key}{tag}__{dataset}__{fold}"
    t0 = time.time()
    try:
        ds, split = load(dataset, RUNNERS[key].inputs)
        task = E.DATASET_MAP[dataset].type.value
        for batch, acc in ((64, 1), (32, 2), (16, 4)):  # same effective batch of 64 if memory runs out
            try:
                cfg = P.PLMConfig(model_name=key, task_type=task, base_dir=str(tmp), training=P.TrainingSettings(
                    epochs=50, learning_rate=lr, batch_size=batch, gradient_accumulation_steps=acc, early_stopping_patience=5))
                runner = RUNNERS[key](config=cfg, dataset=ds)
                runner.pred_path = out / f"fold_{fold}"
                r = runner.run(run_seed=42 + fold, fold_seed=fold, split_type=split)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); shutil.rmtree(tmp, ignore_errors=True)
                if batch == 16: raise
        states = sorted(tmp.rglob("trainer_state.json"), key=lambda p: p.stat().st_mtime)
        val = [h["eval_loss"] for h in json.loads(states[-1].read_text())["log_history"] if "eval_loss" in h] if states else []
        res.write_text(json.dumps({"model": key, "dataset": dataset, "task": task, "fold": fold, "lr": lr, "split": split, "micro_batch": batch,
                                   "valid": r.valid_metrics, "test": r.test_metrics, "n": [r.train_samples, r.valid_samples, r.test_samples],
                                   "train_seconds": r.training_time, "total_seconds": time.time() - t0, "params": r.total_params, "val_loss": val,
                                   "peak_gb": torch.cuda.max_memory_allocated() / 1e9}, default=float))
        torch.cuda.reset_peak_memory_stats()
        m = "roc-auc" if "classification" in task else "mae"
        print(f"[done] {key}{tag} {dataset} fold{fold} {m}={r.test_metrics[m]:.4f} {time.time()-t0:.0f}s batch {batch}", flush=True)
    except Exception:
        (out / f"fold_{fold}.error").write_text(traceback.format_exc())
        print(f"[ERROR] {key} {dataset} fold{fold}\n{traceback.format_exc()}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.16)
    for m in a.models:
        for d in sorted(a.datasets or E.DATASETS + NC, key=lambda n: -SIZE[n]):
            for f in a.folds:
                run_one(m, d, f, a.lr, a.tag)
    print("[worker finished]", flush=True)
