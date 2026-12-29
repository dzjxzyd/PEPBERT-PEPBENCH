#!/bin/bash
# Diagnosis, not the benchmark setting: HELM-BERT never learned anything on PpI at the benchmark's lr 1e-4 (10 of 10 runs); same runs with lr 2e-5.
cd /workspace/pepbert_eval
export CUDA_MPS_PIPE_DIRECTORY=/tmp/pepeval_mps CUDA_MPS_LOG_DIRECTORY=/tmp/pepeval_mps_log PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONWARNINGS=ignore
for i in 1 2 3 4 5; do ./venv/bin/python scripts/eval_ppi.py --protein mean --tag=-protmean-lr2e-5 --lr 2e-5 --models HELM-BERT > logs/helmlow_$i.log 2>&1 & done
wait
echo "$(date '+%H:%M:%S') done: $(ls results/ppi/HELM-BERT-protmean-lr2e-5/*/fold_*.json | wc -l)/10" > logs/FINISHED_LOWLR
