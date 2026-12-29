#!/bin/bash
cd /workspace/pepbert_eval
export CUDA_MPS_PIPE_DIRECTORY=/tmp/pepeval_mps CUDA_MPS_LOG_DIRECTORY=/tmp/pepeval_mps_log PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore
while [ $(ls results/single/HELM-BERT/*/fold_*.json | wc -l) -lt 155 ] && tmux ls | grep -q '^helm_'; do sleep 20; done
echo "$(date '+%H:%M:%S') HELM-BERT finished with $(ls results/single/HELM-BERT/*/fold_*.json | wc -l) of 155, two more PepLand workers"
for i in 3 4; do tmux new-session -d -s pepland_$i "./venv/bin/python scripts/eval_graph.py --models PepLand-frozen PepLand > logs/pepland_$i.log 2>&1"; done
