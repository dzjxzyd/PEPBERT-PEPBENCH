#!/bin/bash
# One scheduler for the rest of the evaluation; replaces conduct.sh and more_pepland.sh.
# It counts real python processes (not tmux sessions) and clears lock files only when no process of that kind is left.
cd /workspace/pepbert_eval
export CUDA_MPS_PIPE_DIRECTORY=/tmp/pepeval_mps CUDA_MPS_LOG_DIRECTORY=/tmp/pepeval_mps_log PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONWARNINGS=ignore
log(){ echo "$(date '+%H:%M:%S') $*"; }
n(){ ls results/single/$1/*/fold_*.json 2>/dev/null | wc -l; }
ppi(){ ls results/ppi/$1/*/fold_*.json 2>/dev/null | wc -l; }
running(){ ps -eo args | grep -c "^\./venv/bin/python scripts/$1"; }
start(){ tmux new-session -d -s "$1" "./venv/bin/python scripts/$2 > logs/$1.log 2>&1"; }   # session name, script with arguments
unlock(){ find results/single/$1 -name 'fold_*.lock' -delete; }
more=0; ph=0; pl=0; pr=0; pp=0
log "scheduler started: HELM-BERT $(n HELM-BERT)/155, PepLand $(n PepLand)/155, PepBERT-small-UniParc rerun $(n PepBERT-small-UniParc)/130"
while true; do
  h=$(n HELM-BERT); g=$(n PepLand); r=$(n PepBERT-small-UniParc); wh=$(running eval_more.py); wg=$(running eval_graph.py); wr=$(running eval_single.py)
  # a crashed or out-of-memory run leaves a gap: go over the list again once the workers are gone, at most three times
  if [ $h -lt 155 ] && [ $wh = 0 ] && [ $ph -lt 3 ]; then ph=$((ph+1)); unlock HELM-BERT; log "HELM-BERT $h/155, pass $ph"; for i in 1 2; do start helm_p${ph}_$i "eval_more.py --models HELM-BERT"; done; wh=2; fi
  if [ $g -lt 155 ] && [ $wg = 0 ] && [ $pl -lt 3 ]; then pl=$((pl+1)); unlock PepLand; log "PepLand $g/155, pass $pl"; for i in 1 2 3 4; do start pepland_p${pl}_$i "eval_graph.py --models PepLand"; done; wg=4; more=1; fi
  if [ $r -lt 130 ] && [ $wr = 0 ] && [ $pr -lt 3 ]; then pr=$((pr+1)); unlock PepBERT-small-UniParc; log "PepBERT-small-UniParc $r/130, pass $pr"; for i in 1 2 3 4; do start redo_p${pr}_$i "eval_single.py --models PepBERT-small-UniParc"; done; wr=4; fi
  # HELM-BERT finished: its share of the GPU goes to PepLand
  if [ $more = 0 ] && [ $h -ge 155 ] && [ $wh = 0 ]; then more=1; log "HELM-BERT complete, two more PepLand workers"; for i in 3 4; do start pepland_$i "eval_graph.py --models PepLand"; done; fi
  # single-peptide part over: the interaction sets with the authors' protein vectors, and HELM-BERT on them
  if [ $wh = 0 ] && [ $wg = 0 ] && [ $wr = 0 ]; then
    a=$(ppi ESM2-8M-protmean); b=$(ppi PepBERT-large-UniParc-protmean); c=$(ppi HELM-BERT-protmean); d=$(ppi HELM-BERT)
    if [ $((a+b+c+d)) -ge 40 ]; then log "FINISHED: HELM-BERT $h, PepLand $g, PepBERT-small-UniParc $r, interaction $a $b $c $d"; touch logs/FINISHED; break; fi
    if [ $(running eval_ppi.py) = 0 ]; then
      if [ $pp -ge 3 ]; then log "FINISHED WITH GAPS: HELM-BERT $h, PepLand $g, PepBERT-small-UniParc $r, interaction $a $b $c $d"; touch logs/FINISHED; break; fi
      pp=$((pp+1)); find results/ppi -name 'fold_*.lock' -delete; log "single-peptide part over (HELM-BERT $h, PepLand $g, PepBERT-small-UniParc $r); interaction sets, pass $pp"
      ./venv/bin/python scripts/eval_ppi.py --prepare --protein mean --models none > logs/ppi_prepare.log 2>&1
      for i in 1 2 3 4 5; do start ppim_p${pp}_$i "eval_ppi.py --protein mean --tag=-protmean --models ESM2-8M PepBERT-large-UniParc HELM-BERT"; done
      for i in 1 2; do start ppic_p${pp}_$i "eval_ppi.py --protein cls --models HELM-BERT"; done
    fi
  fi
  sleep 20
done
