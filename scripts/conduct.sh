#!/bin/bash
# Runs on the machine itself: starts each stage when the previous one is ready, so nothing depends on an open connection.
cd /workspace/pepbert_eval
export CUDA_MPS_PIPE_DIRECTORY=/tmp/pepeval_mps CUDA_MPS_LOG_DIRECTORY=/tmp/pepeval_mps_log PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log(){ echo "$(date '+%H:%M:%S') $*"; }
n(){ ls results/single/$1/*/fold_*.json 2>/dev/null | wc -l; }
alive(){ tmux ls 2>/dev/null | grep -c -E "^$1_"; }
need(){ case $1 in HELM-BERT|PepLand|PepLand-frozen) echo 155;; *) echo 130;; esac; }
full(){ [ $(n $1) -ge $(need $1) ]; }
SMALL="PepBERT-small-UniParc PepBERT-small-UniRef100 PepBERT-small-UniRef90 PepBERT-small-UniRef50"
pl=0; main=0; again=0
while true; do
  if [ $pl = 0 ]; then
    if grep -q '^done' logs/pepland_graphs.log; then log "graphs ready, PepLand workers: $(bash scripts/launch.sh pepland 2 eval_graph.py --models PepLand-frozen PepLand)"; pl=1
    elif ! tmux has-session -t plgraphs 2>/dev/null; then log "graph building died, restarting"; tmux new-session -d -s plgraphs "env -i PATH=/usr/bin:/bin HOME=/root LANG=C.UTF-8 OMP_NUM_THREADS=2 ./venv_dgl/bin/python scripts/pepland_graphs.py graphs 8 > logs/pepland_graphs.log 2>&1"; fi
  fi
  if [ $main = 0 ] && full PepBERT-large-UniRef50; then
    log "all large PepBERT weights done; the small ones wait until the other papers' models are finished"
    for i in $(seq 1 14); do tmux kill-session -t main_$i 2>/dev/null; done; sleep 4; rm -f results/single/PepBERT-small-*/*/*.lock; rm -rf tmp/PepBERT-small-*
    log "extra workers: HELM $(bash scripts/launch.sh helmb 1 eval_more.py --models HELM-BERT) PepMNet $(bash scripts/launch.sh pepmnetb 3 eval_graph.py --models PepMNet)"; main=1
  fi
  others=1; for m in HELM-BERT PepLand PepLand-frozen PepMNet; do full $m || others=0; done
  if [ $main = 1 ] && [ $others = 1 ]; then log "small PepBERT weights: $(bash scripts/launch.sh small 14 eval_single.py --models $SMALL)"; main=2; fi
  # a run lost to a crash leaves a gap: one more pass when a model's workers are gone but runs are missing
  if [ $again = 0 ] && [ $main -ge 1 ] && [ $pl = 1 ]; then
    if [ $(alive 'helmb?') = 0 ] && ! full HELM-BERT; then rm -f results/single/HELM-BERT/*/*.lock results/single/HELM-BERT/*/*.error; log "second pass HELM-BERT"; bash scripts/launch.sh helm 2 eval_more.py --models HELM-BERT; again=1; fi
    if [ $(alive pepland) = 0 ] && { ! full PepLand || ! full PepLand-frozen; }; then rm -f results/single/PepLand*/*/*.lock results/single/PepLand*/*/*.error; log "second pass PepLand"; bash scripts/launch.sh pepland 2 eval_graph.py --models PepLand-frozen PepLand; again=1; fi
  fi
  if [ $main = 2 ]; then all=1; for m in $SMALL; do full $m || all=0; done; [ $all = 1 ] && [ $(ls results/ppi/*/PpI/fold_*.json 2>/dev/null | wc -l) -ge 10 ] && { log "ALL DONE"; touch logs/ALL_DONE; break; }; fi
  sleep 20
done
