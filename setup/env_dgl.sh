cd /workspace/pepbert_eval && rm -rf venv_dgl && python3 -m venv venv_dgl
./venv_dgl/bin/pip install -q --disable-pip-version-check torch==2.2.1 'numpy<2' --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple && echo "torch ready"
./venv_dgl/bin/pip install -q --disable-pip-version-check 'dgl==2.1.0' 'numpy<2' pandas scipy scikit-learn rdkit pyyaml psutil pydantic 'torchdata==0.7.1' 2>&1 | tail -3; echo "rest ready"
./venv_dgl/bin/python -c "import torch,dgl; print('torch',torch.__version__,'dgl',dgl.__version__)" 2>&1 | tail -3
./venv_dgl/bin/python scripts/pepland_graphs.py ref 2>&1 | tail -6
./venv_dgl/bin/python scripts/pepland_graphs.py graphs 8 2>&1 | tail -400
