from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from huggingface_hub import hf_hub_download
D = Path("/workspace/pepbert_eval/data/PepBenchData-50"); ds = [d.name for d in sorted(D.iterdir()) if (d / "hybrid_split.json").exists() or (d / "ecfp_split.json").exists()]
def get(d): return hf_hub_download("jiahuizhang/PepBenchData", f"PepBenchData-50/{d}/ecfp6.npz", repo_type="dataset", local_dir="/workspace/pepbert_eval/data")
with ThreadPoolExecutor(8) as p: f = list(p.map(get, ds))
import numpy as np
z = np.load(f[-1], allow_pickle=False); print(len(f), "files; example", f[-1], {k: (z[k].shape, z[k].dtype) for k in z.files[:3]})
