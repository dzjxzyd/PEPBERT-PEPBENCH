# PepBERT and other peptide language models on PepBenchmark

Scores of the eight published PepBERT weights ([huggingface.co/dzjxzyd](https://huggingface.co/dzjxzyd)) on PepBenchmark (ICLR 2026, [arXiv 2604.10531](https://arxiv.org/abs/2604.10531)),
next to HELM-BERT, PepLand and PepMNet and to the scores printed in the paper. Data, splits and seeds are the paper's; how each model was trained is listed below.
All 2,040 runs were made on 28 December 2026 on one rented NVIDIA L40. This repository holds the code, every score, the predictions and the complete logs.

## Results

Average over the data sets of a group, five splits each. ROC-AUC is in %, higher is better, guessing gives 50. MAE: lower is better.
Rows marked "paper" are copied from the paper; every other row was measured here.

| model | parameters | 22 classification sets, ROC-AUC | 4 regression sets, MAE | 4 modified-peptide sets, ROC-AUC | nc-cpp_pampa, MAE | PpI, ROC-AUC | PpI_ba, MAE |
|---|---|---|---|---|---|---|---|
| ESM2-150M-F (paper) | 150 M | 81.5 | 0.486 |  |  | 56.0 | 1.038 |
| DPLM-650M (paper) | 650 M | 81.2 | 0.498 |  |  |  |  |
| **PepBERT-large-UniParc** | 5.0 M | 80.8 | 0.512 |  |  | 60.1 | 1.024 |
| **PepBERT-small-UniParc** | 1.9 M | 80.7 | 0.524 |  |  |  |  |
| ESM2-150M (paper) | 150 M | 80.6 | 0.486 |  |  | 55.4 | 1.079 |
| ESM2-650M (paper) | 650 M | 80.6 | 0.469 |  |  | 51.9 | 1.051 |
| HELM-BERT | 54 M | 80.4 | 0.494 | 96.7 | 0.665 | 50.6 | 1.067 |
| ESM2-8M, repeated here | 7.8 M | 80.3 | 0.504 |  |  | 62.6 | 1.034 |
| ESM2-8M (paper) | 8 M | 80.3 | 0.503 |  |  | 60.2 | 1.061 |
| **PepBERT-small-UniRef90** | 1.9 M | 79.7 | 0.522 |  |  |  |  |
| **PepBERT-large-UniRef100** | 5.0 M | 79.7 | 0.526 |  |  |  |  |
| **PepBERT-small-UniRef50** | 1.9 M | 79.4 | 0.523 |  |  |  |  |
| **PepBERT-large-UniRef90** | 5.0 M | 79.3 | 0.509 |  |  |  |  |
| **PepBERT-large-UniRef50** | 5.0 M | 79.2 | 0.520 |  |  |  |  |
| random forest (RF) (paper) |  | 79.2 | 0.555 | 95.9 | 0.649 |  |  |
| **PepBERT-small-UniRef100** | 1.9 M | 79.1 | 0.530 |  |  |  |  |
| XGBoost (paper) |  | 78.0 | 0.570 | 96.0 | 0.705 |  |  |
| PepLand, whole network trained | 3.2 M | 75.1 | 0.576 | 87.1 | 0.676 |  |  |
| PepMNet, from scratch | 0.1 M | 72.6 | 0.622 |  |  |  |  |
| GIN (graph network) (paper) |  | 69.5 | 0.583 | 89.3 | 0.701 | 61.3 | 1.189 |
| PepLand, only the head trained | 3.2 M | 65.0 | 0.607 | 78.4 | 0.719 |  |  |
| PepLand (paper) |  | 63.9 | 0.595 | 84.8 | 0.742 | 59.6 | 1.176 |

Every data set with its standard deviation is in `tables/per_dataset.csv`, all models with their ranks in `tables/model_average.csv`, differences on identical splits with 95 % intervals in `tables/paired_comparisons.csv`.

### What the numbers say

1. **PepBERT is level with ESM2-8M and HELM-BERT in classification, with fewer parameters.** PepBERT-large-UniParc minus ESM2-8M: +0.4 points (95 % interval -0.6 to 1.6); minus HELM-BERT: +0.4 (-1.2 to 1.9).
   The small weights (1.9 M parameters) score the same as the large ones (5.0 M).
2. **It is weaker at predicting numbers** (MIC, HC50): MAE 0.512 against 0.469 for ESM2-650M and 0.494 for HELM-BERT, which is better on all four sets.
3. **Use the UniParc weights.** They beat the UniRef100, UniRef90 and UniRef50 weights by 1.0 to 1.6 points in both sizes, all six intervals above 0.
   A possible reason that was not tested: UniParc may contain the test peptides (without their labels).
4. **The rank of PepBERT-large-UniParc leans on one data set.** It is 4th with `quorum_sensing` (91.2, only 490 peptides) and 8th without it (80.3).
5. **PepLand's low score in the paper is probably a matter of training.** With only the head trained it reaches 65.0, close to the paper's 63.9; with the whole network trained 75.1, better on 22 of 22 sets, still below PepBERT.
   The paper does not say how it trained PepLand.
6. **High scores on the four modified-peptide classification sets mean little.** One yes/no feature, an amidated C-terminus, already gives 86.7 on the paper's test splits.
   HELM-BERT (96.7) and XGBoost on fingerprints (96.0) are tied: +0.7 (-1.9 to 2.5).
7. **The two interaction sets cannot rank models.** The best ROC-AUC on PpI is 62.6; the best error on PpI_ba is 1.02, against 1.14 for always guessing the median.
   HELM-BERT did not learn PpI at the paper's learning rate (50.6) nor at a fifth of it (51.1), although it can memorise 512 pairs in the same code.

### Do these runs reproduce the paper?

| model | sets | here | paper |
|---|---|---|---|
| ESM2-8M | 22 classification sets, ROC-AUC | 80.35 | 80.33 |
| ESM2-8M | 4 regression sets, MAE | 0.504 | 0.503 |
| RF | 22 classification sets, ROC-AUC | 79.15 | 79.17 |
| RF | 4 regression sets, MAE | 0.554 | 0.555 |
| RF | 4 modified-peptide sets, ROC-AUC | 95.72 | 95.88 |
| XGBoost | 4 modified-peptide sets, ROC-AUC | 95.97 | 96.00 |
| LightGBM | 4 modified-peptide sets, ROC-AUC | 95.70 | 95.67 |
| ESM2-8M | PpI, ROC-AUC | 62.6 | 60.2 |
| ESM2-8M | PpI_ba, MAE | 1.034 | 1.061 |

They do, so the numbers measured here can be put beside the paper's. PpI itself is noisy: the paper gives 60.2 ± 6.3 for ESM2-8M.

## How the models were trained

| model | input | training |
|---|---|---|
| PepBERT (8 weights), ESM2-8M | letters | the benchmark's own trainer: whole network, learning rate 5e-5, batch 64, at most 50 epochs, stop after 5 epochs without a better validation loss. PepBERT: mean over the residues, then the same kind of head as ESM2 |
| HELM-BERT (`Flansma/helm-bert`) | HELM | the same; 2 × 32 instead of 64 where memory ran out (87 of 155 runs) |
| PepLand | SMILES, as graphs | released weights, whole network, same settings, authors' head. `PepLand-frozen`: only that head, learning rate 1e-3 |
| PepMNet (used in the PepFoundry paper) | letters, as graphs made by PepFoundry | from scratch with its authors' settings (5e-4, weight decay 1e-5, at most 100 epochs, stop after 10): its released weights were trained on antimicrobial labels |
| RF, XGBoost, LightGBM | ECFP6 fingerprints | the benchmark's default settings; repeated only as a control |

Splits: PepBenchData-50 with `hybrid_split`, `ecfp_split` for the modified sets, `protein_mmseqs_cold_split` for the interaction sets; (run seed, split seed) = (42, 0) to (46, 4).
Interaction sets: batch 16, learning rate 1e-4, protein vectors of a frozen ESM2-150M. Folders ending in `-protmean` use the mean over the protein, as the authors' precomputed vectors do; this version reproduces the paper and is
the one in the table. Folders without that ending use the `<cls>` vector and do not reproduce it (ESM2-8M 51.7).

Not covered: PepBERT and PepMNet on the `nc-` sets (PepBERT reads only natural residues, PepFoundry's library lacks most of the modified ones), and `nc-PpI_ba`, which has no published splits.

## Folders

| path | content |
|---|---|
| `ANALYSIS_LOG.md` | what was done and when, mistakes, checks and what they showed |
| `tables/` | the result tables; `paper_scores.csv` and `paper_ppi.csv` are read from the paper's LaTeX |
| `results/single/<model>/<data set>/` | `fold_k.json` (all metrics, sizes, validation loss per epoch), `fold_k.test.npz` and `fold_k.valid.npz` (labels and predictions). `fold_k.error`: message of an attempt that ran out of GPU memory; each was repeated and has a result |
| `results/ppi/` | the interaction sets; no predictions were saved there |
| `quarantine/` | first set of PepBERT-small-UniParc, repeated after a scheduler mistake. The repeat agrees (largest difference 0.26 points); `results/` holds the repeat |
| `logs/` | everything the runs printed; `logs/checks/` output of the checks |
| `scripts/` | training and summary. `eval_single.py` PepBERT and ESM2, `eval_more.py` HELM-BERT, `eval_graph.py` PepLand and PepMNet, `eval_ppi.py` interaction sets, `eval_fp.py` fingerprint models, `finish.sh` the scheduler (replaced `conduct.sh`), `summarize_all.py` all tables |
| `checks/` | `verify_runs.py` and single questions; `run_all.sh` runs them all |
| `setup/`, `environment/` | how the machine was prepared; package versions, commits and SHA-256 of all data, weights and outside code |
| `page/` | source of the Chinese comparison page (needs the claude.ai dashboard to run) |

## Check and rebuild without a GPU

```bash
pip install numpy scikit-learn
python checks/verify_runs.py                          # recomputes 1,765 scores from the saved predictions, a few seconds
bash scripts/rebuild_tables.sh paper_src/tables       # writes tables/ again; paper_src = LaTeX source of arXiv 2604.10531
```

## Run it again

The scripts expect this repository at `/workspace/pepbert_eval` (`ROOT` at the top of each file) and, beside it in the same folder:

| path | content |
|---|---|
| `bench/repo` | `ZGCI-AI4S-Pep/PepBenchmark`, commit `2fdb732` |
| `data/PepBenchData-50` | Hugging Face data set `jiahuizhang/PepBenchData` (`setup/data_urls.txt` lists the natural sets, `setup/get_fp.py` fetches the fingerprints) |
| `weights/PepBERT-*` | the eight repositories of `dzjxzyd` on Hugging Face |
| `weights_other/helm-bert` | `Flansma/helm-bert` |
| `third_party/` | PepLand `875dca8` and PepFoundry (`setup/fetch.sh`), `BilodeauGroup/PepMNet_V2` in `pepmnet_v2/` |
| `venv/`, `venv_dgl/` | main environment (Python 3.12, `environment/pip_freeze_main.txt`) and the small one for PepLand's graph builder (`setup/env_dgl.sh`) |

```bash
bash scripts/launch.sh main 14 eval_single.py --models PepBERT-large-UniParc ESM2-8M    # 14 workers in tmux share one list of runs
bash scripts/launch.sh helm 2 eval_more.py --models HELM-BERT
python scripts/pepland_graphs.py graphs 8                                               # in venv_dgl; then eval_graph.py --models PepLand
python scripts/featurise_pepmnet.py 8                                                   # then eval_graph.py --models PepMNet
python scripts/eval_ppi.py --protein mean --tag=-protmean --models ESM2-8M PepBERT-large-UniParc HELM-BERT
bash checks/run_all.sh
```

A run that already has its `fold_k.json` is skipped, so an interrupted list continues when it is started again.

## Things to know

- **Precision:** the NVIDIA container sets `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`, so matrix products of these "FP32" runs were computed in TF32. The controls above still match the paper.
- **Same seed, not the same digits:** 130 repeated runs differed by up to 0.26 ROC-AUC points.
- **Letters PepBERT does not know** occur in 2 peptides of `hemolytic` and 4 of `hemolytic_hc50`; they are read as `[UNK]`.
- **Sizes that differ from the paper's table:** `antioxidant` (paper 390, public data 2,228) and the four modified classification sets (0.5 to 1.7 % fewer). The controls score the same as in the paper, so the public data seem to be what the paper used.
- **HELM-BERT was pretrained on CycPeptMPDB,** the source of `nc-cpp_pampa`, so it has probably seen those molecules, without labels.
- **Almost constant predictions** in 18 runs, mostly PepLand-frozen and `antiaging`; listed in `logs/checks/verify_runs.txt`.
- **Licences:** PepBenchmark has none. Its data are not in this repository, but the prediction files contain labels (no sequences). `scripts/pepland_fast.py` rewrites PepLand's network (Apache-2.0),
  `scripts/pepmnet_fast.py` follows PepMNet's forward pass (GPL-3.0) and uses PepFoundry (AGPL-3.0); HELM-BERT is MIT.
