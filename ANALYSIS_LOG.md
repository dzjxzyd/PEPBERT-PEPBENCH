# Analysis log

Times are UTC. Raw output of every step is in `logs/`, output of the checks in `logs/checks/`.

## 28 December 2026

| time | step | outcome |
|---|---|---|
| 14:57 | first login to the rented machine | NVIDIA L40 with 46 GB; the container may use about 30 CPUs and 209 GiB of memory |
| 15:00 | read the paper's protocol and the benchmark's code (commit `2fdb732`) | planned for PepBERT: 22 classification, 4 regression and 2 interaction sets. The six `nc-` sets are skipped, PepBERT reads natural residues only |
| 15:06 | environment | pip had chosen transformers 5; replaced by 4.51.3, the version the benchmark pins. The container's `apex` has no `amp`, the scripts block it |
| 15:11 | is PepBERT loaded correctly? `scripts/check_wrapper.py` | same vectors as the recipe in its model card for all eight weights, largest difference 1.4e-6. It guesses 17 to 24 % of masked residues, chance is about 10 % |
| 15:12 | first start failed, package `loguru` missing | installed, started again at 15:13 |
| 15:13 to 15:25 | PepBERT-large-UniParc, 130 runs | 80.8 ROC-AUC, 0.512 MAE |
| 15:13 to 15:46 | control: ESM2-8M, 130 runs | 80.35 and 0.504; paper 80.33 and 0.503 |
| 15:44 | pilot on the interaction sets failed after training | the benchmark cannot write float32 scores to JSON; `eval_ppi.py` now writes them itself |
| 15:46 to 18:17 | the other seven PepBERT weights | `logs/main_*.log` |
| 15:58 | HELM-BERT, PepLand and PepFoundry papers added to the task | all three have public code. PepFoundry is a conversion tool; the model used in its paper is PepMNet |
| 16:05 | peptides to HELM, `scripts/check_helm.py` | no unknown characters, none longer than 512 tokens. HELM-BERT started |
| 16:18 | PepMNet for whole batches, `scripts/pepmnet_fast.py` | same output as the authors' loop: 3.6e-15 apart in double precision. Trained from scratch, because the released weights were trained on antimicrobial labels |
| 16:21 | PepLand in plain PyTorch, `scripts/pepland_fast.py` | same output as the authors' DGL code: 2.1e-14 apart in double precision. Its graph builder read all 111,522 structures |
| 16:31 | `conduct.sh` starts each stage on the machine itself | see 16:42 |
| 16:42 | **mistake in `conduct.sh`** | see "Mistakes" |
| 19:45 | error files found | 258 runs had run out of GPU memory, 3 had lost a temp folder. `finish.sh` repeats what is missing; every one has a result now |
| 19:48 | ESM2-8M on PpI: 51.7, paper 60.2 | the benchmark offers two protein vectors: `<cls>` when it runs the protein model itself, the mean over the protein in the authors' precomputed file. With the mean: 62.6. Both versions are kept |
| 20:08 | HELM-BERT complete, 155 runs | 80.4 ROC-AUC, 0.494 MAE |
| 20:24 | what do the modified-peptide sets measure? `checks/amidation_check.py` | an amidated C-terminus occurs in 85 to 93 % of the positives and 13 to 16 % of the negatives. That feature alone: 86.9, 89.7, 85.5 and 84.7 |
| 21:08 | PepLand complete | whole network trained 75.1, only the head trained 65.0, paper 63.9 |
| 22:25 | interaction sets complete | no gaps in any group |
| 22:26 | all scores computed again from the saved predictions, `checks/verify_runs.py` | 1,765 runs, none differs. All models were tested on the same peptides |
| 22:28 | HELM-BERT on PpI stayed at guessing level in all 10 runs, `scripts/check_helm_ppi.py` | the interaction code gives it the same vectors as the single-peptide code |
| 22:28 to 23:04 | the same with learning rate 2e-5 | 51.1, no better |
| 22:36 to 22:42 | the modified classification sets are 0.5 to 1.7 % smaller than in the paper's table | RF, XGBoost and LightGBM repeated on the public files give the paper's scores |
| 23:06 | can the models memorise 512 pairs? `scripts/overfit_ppi.py` | HELM-BERT 1.000, ESM2-8M 1.000. The encoder is trained and the code works; HELM-BERT does not learn PpI under these settings |

The 2,040 runs add up to 89 hours of run time. They took about eight hours because many shared the GPU.

## 29 December 2026

| time | step | outcome |
|---|---|---|
| 11:00 | every file on the machine compared with the copy (SHA-256) | results, logs and scripts are the same. The 261 error messages had been left out and are included now |
| 11:01 | versions and checksums saved | `environment/` |
| 11:04 | all checks run again, output saved | `logs/checks/`; same answers as on 28 December |

## Mistakes and corrections

- **Scheduler, 16:42.** `conduct.sh` was meant to stop the workers of the small PepBERT weights. They went on, but their lock files and temp folders had been deleted, so some runs of PepBERT-small-UniParc were done by two processes at once.
  Only files of the small weights were deleted, and UniParc was the only one of them running then, so no other group was touched. The set was moved to `quarantine/` and all 130 runs were repeated: 65 agree to four decimals, 119 within 0.01 points, the largest difference is 0.26.
  The first set had been fine; `results/` holds the repeat.
- **HELM-BERT on modified peptides.** A first note said it beats the paper's best model there. The difference to XGBoost is +0.7 with a 95 % interval from -1.9 to 2.5, so they are tied.
- **Rounding.** The comparison page first rounded twice, which changed the last digit of nine cells. The tables here were never affected.

## Open questions

- Why the UniParc weights are better. UniParc may contain the test peptides, without labels; this was not checked.
- Whether HELM-BERT can learn PpI with other settings.
- The fine-tuned weights were not kept, only their scores and predictions.
