#!/bin/bash
cd /workspace/pepbert_eval; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES=
rm -rf /workspace/webtest/fp
venv/bin/pip -q install --target /workspace/webtest/fp --no-deps xgboost-cpu==3.0.2 lightgbm==4.6.0 && PYTHONPATH=/workspace/webtest/fp venv/bin/python -c "import xgboost, lightgbm; print(xgboost.__version__, lightgbm.__version__)" && nice -n 5 venv/bin/python scripts/eval_fp.py
