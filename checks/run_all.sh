#!/bin/bash
# Runs every check again and keeps what it prints in logs/checks/. Needs the data, the weights and the outside code (see README).
cd /workspace/pepbert_eval && mkdir -p logs/checks
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONWARNINGS=ignore
one() { n=$1; shift; ./venv/bin/python "$@" > logs/checks/$n.txt 2> logs/checks/$n.stderr; echo "$n exit $?"; }
one check_wrapper scripts/check_wrapper.py &
one check_helm scripts/check_helm.py &
one check_helm_ppi scripts/check_helm_ppi.py &
one pepmnet_fast_check scripts/pepmnet_fast.py check &
one pepmnet_double scripts/check_double.py &
one pepland_fast_check scripts/pepland_fast.py check &
one pepland_double scripts/pepland_double_check.py &
one verify_runs checks/verify_runs.py &
one no_skill_ppi_ba checks/no_skill_ppi_ba.py &
one interaction_losses checks/interaction_losses.py &
one set_sizes checks/set_sizes.py &
one modified_sets_shortcuts checks/modified_sets_shortcuts.py &
one amidation_check checks/amidation_check.py &
one low_or_constant_runs checks/low_or_constant_runs.py &
one runs_during_restart checks/runs_during_restart.py &
one compare_redo checks/compare_redo.py quarantine/PepBERT-small-UniParc results/single/PepBERT-small-UniParc &
wait
