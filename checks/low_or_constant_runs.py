"""Classification runs below 0.45, runs that predict one constant, and the batch size HELM-BERT needed. Run in the work folder."""
import json, glob, os, numpy as np
from collections import Counter
low = Counter(); const = []
for f in glob.glob("results/single/*/*/fold_*.json"):
    r = json.load(open(f)); m = r["model"]
    if "classification" in r["task"] and r["test"]["roc-auc"] < .45: low[f.split("/")[2]] += 1
    if not os.path.exists(f.replace(".json", ".test.npz")): continue  # the fingerprint models saved no predictions
    z = np.load(f.replace(".json", ".test.npz")); s = z["score"] if "score" in z else z["pred"]
    if np.asarray(s, float).std() < 1e-6: const.append(f)
print("below 0.45:", dict(low)); print("constant predictions:", const[:10], len(const))
b = Counter(json.load(open(f)).get("micro_batch") for f in glob.glob("results/single/HELM-BERT/*/fold_*.json")); print("HELM-BERT micro batches:", dict(b))
