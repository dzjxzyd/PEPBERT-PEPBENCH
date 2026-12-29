#!/bin/bash
cd /workspace/pepbert_eval; export OMP_NUM_THREADS=2 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONWARNINGS=ignore CUDA_MPS_PIPE_DIRECTORY=/tmp/pepeval_mps CUDA_MPS_LOG_DIRECTORY=/tmp/pepeval_mps_log
./venv/bin/python scripts/eval_ppi.py --models x --prepare --datasets PpI_ba PpI
./venv/bin/python scripts/eval_ppi.py --models ESM2-8M PepBERT-large-UniParc --datasets PpI_ba --folds 0 1
