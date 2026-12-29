#!/bin/bash
# launch.sh <session> <n_workers> <script> <args...>: start n workers of one task list in tmux
S=$1; N=$2; shift 2
cd /workspace/pepbert_eval; export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONWARNINGS=ignore
for i in $(seq 1 $N); do tmux new-session -d -s ${S}_$i "./venv/bin/python scripts/$* > logs/${S}_$i.log 2>&1"; done
tmux ls | grep -c "^${S}_"
