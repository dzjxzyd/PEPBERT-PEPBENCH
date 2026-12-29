"""Fine-tune + test one model on the 26 canonical single-peptide datasets with PepBenchmark's own PLM code.

Paper protocol: hybrid_split, (run_seed, fold_seed) = (42,0)...(46,4), 50 epochs max, batch 64, lr 5e-5, weight decay 0,
early stopping on validation loss with patience 5. Several workers share one task list through lock files.
"""
import sys
sys.modules["apex"] = None  # the container ships an apex without amp; transformers must not pick it up
import argparse, json, os, shutil, time, traceback
from pathlib import Path

ROOT = Path("/workspace/pepbert_eval")
sys.path[:0] = [str(ROOT / "bench/repo/src"), str(Path(__file__).parent)]
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
import torch
from pepbenchmark.dataset_manager.single_dataset import SinglePeptideDatasetManager
from pepbenchmark.metadata import DATASET_MAP
from pepbenchmark.model import plm_model as P
import pepbert_hf as H

DATA = ROOT / "data/PepBenchData-50"
DATASETS = [n for n, m in DATASET_MAP.items() if m.is_nature and m.group.value != "PepPI" and (DATA / n / "hybrid_split.json").exists()]
SIZE = {n: sum(1 for _ in open(DATA / n / "label.csv")) - 1 for n in DATASETS}
HF = {"ESM2-8M": "facebook/esm2_t6_8M_UR50D"}


class Runner(P.PLMRunner):
    """Benchmark runner; saves validation/test predictions and skips the unused train-set evaluation."""

    def _evaluate_split(self, model, tokenizer, dataset_builder, features, output_dir, split_name, max_length):
        if split_name == "train":
            return {}
        ds, y = dataset_builder.build_prediction_dataset(features=features, max_length=max_length)
        preds, probs = self._predict_with_trainer(model=model, tokenizer=tokenizer, dataset=ds, output_dir=output_dir)
        np.savez_compressed(self.pred_path.with_suffix(f".{split_name}.npz"), y=y, pred=preds, score=probs)
        return self.task_adapter.evaluate(y_true=y, preds=preds, probs=probs)


class PepBertRunner(Runner):
    def _build_runtime(self):
        repo, pooling = H.split_name(self.config.model_name)
        tok = H.load_tokenizer(repo)
        cfg = H.PepBertConfig(repo=repo, pooling=pooling, num_labels=self.task_adapter.get_num_labels(),
                              problem_type=self.task_adapter.get_problem_type())
        model = H.PepBertForSequenceClassification(cfg)
        return tok, model, P.DatasetBuilder(tokenizer=tok, task_adapter=self.task_adapter, max_length=None)


def run_one(model_key, dataset, fold, lr, tag):
    out = ROOT / "results/single" / (model_key + tag) / dataset
    out.mkdir(parents=True, exist_ok=True)
    res = out / f"fold_{fold}.json"
    lock = out / f"fold_{fold}.lock"
    if res.exists():
        return False
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        return False
    tmp = ROOT / "tmp" / f"{model_key}{tag}__{dataset}__{fold}"
    t0 = time.time()
    try:
        ds = SinglePeptideDatasetManager(dataset, official_feature_names=["fasta", "label"], dataset_dir=str(DATA))
        cfg = P.PLMConfig(model_name=HF.get(model_key, model_key), task_type=DATASET_MAP[dataset].type.value, base_dir=str(tmp),
                          training=P.TrainingSettings(epochs=50, learning_rate=lr, batch_size=64, early_stopping_patience=5))
        runner = (Runner if model_key in HF else PepBertRunner)(config=cfg, dataset=ds)
        runner.pred_path = out / f"fold_{fold}"
        r = runner.run(run_seed=42 + fold, fold_seed=fold, split_type="hybrid_split")
        hist = {}
        states = sorted(tmp.rglob("trainer_state.json"), key=lambda p: p.stat().st_mtime)
        if states:
            s = json.loads(states[-1].read_text())
            hist = {"val_loss": [h["eval_loss"] for h in s["log_history"] if "eval_loss" in h]}
        res.write_text(json.dumps({"model": model_key, "dataset": dataset, "task": cfg.task_type, "fold": fold, "lr": lr,
                                   "valid": r.valid_metrics, "test": r.test_metrics, "n": [r.train_samples, r.valid_samples, r.test_samples],
                                   "train_seconds": r.training_time, "total_seconds": time.time() - t0, "params": r.total_params, **hist}, default=float))
        key = "roc-auc" if "classification" in cfg.task_type else "mae"
        print(f"[done] {model_key}{tag} {dataset} fold{fold} {key}={r.test_metrics[key]:.4f} {time.time()-t0:.0f}s", flush=True)
    except Exception:
        (out / f"fold_{fold}.error").write_text(traceback.format_exc())
        print(f"[ERROR] {model_key} {dataset} fold{fold}\n{traceback.format_exc()}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)  # this run's own checkpoints
        lock.unlink(missing_ok=True)
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_num_threads(2)
    # per model: big datasets first, so the workers finish together
    for m in a.models:
        for d in sorted(a.datasets or DATASETS, key=lambda n: -SIZE[n]):
            for f in a.folds:
                run_one(m, d, f, a.lr, a.tag)
    print("[worker finished]", flush=True)
