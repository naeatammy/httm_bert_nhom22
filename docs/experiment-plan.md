# Experiment plan and execution record

## Research questions

1. Can BERT-base fine-tuning reach the published SST-2 dev result when we search over learning rates and account for seed variation?
2. Can one resource-limited BERT-base fine-tuning run reach the published SQuAD v1.1 dev EM/F1 result?

The scope is partial downstream reproduction with public pretrained weights. It excludes pretraining, BERT-large, and a full benchmark reproduction.

## Planned protocol and recorded status

| Stage | Protocol | Status / outcome |
| --- | --- | --- |
| SST-2 baseline | LR `3e-5`, seed 42, 3 epochs; verify the pipeline | Completed; best validation accuracy 92.78% at epoch 1 |
| SST-2 learning-rate sweep | LRs `2e-5`, `3e-5`, `4e-5`, `5e-5`; seed 42; 3 epochs each; choose by best validation accuracy | Completed; `2e-5` selected at 93.12% (epoch 2) |
| SST-2 seed runs | LR `2e-5`; seeds 13, 21, 42, 87, 100; 3 epochs each | Completed; mean best validation accuracy 92.96%, sample SD 0.33 percentage points |
| SQuAD v1.1 | One run, LR `5e-5`, seed 42, 3 epochs | Completed; 80.68 EM / 88.37 F1 on dev |
| SWAG | Notebook template exists | No run log, metric file, or result artifact was present; treat as unrun until evidence is added |

The baseline and the `3e-5` sweep run are distinct recorded runs, even though their nominal configuration matches. The seed 42 run in the five-seed stage is also distinct from the seed 42 sweep run. Do not collapse these into one run.

## Training configuration

### SST-2

- Checkpoint: `google-bert/bert-base-uncased`
- Dataset: GLUE SST-2; max sequence length 128
- Three epochs; micro-batch 16 with 2 gradient accumulation steps (effective batch 32)
- AdamW, weight decay 0.01, linear learning-rate decay, 10% warm-up, FP16 when CUDA is available
- Validation accuracy is measured each epoch; the best epoch is used for each run's reported score
- Exported model: seed 100, 93.46% validation accuracy (best of the five final seeds)

### SQuAD v1.1

- Checkpoint: `google-bert/bert-base-uncased`
- Three epochs; learning rate `5e-5`; seed 42
- Max sequence length 384; document stride 128
- Micro-batch 8 with 4 gradient accumulation steps (effective batch 32); FP16 on GPU
- One run only; report the final epoch's dev EM/F1. No hyperparameter sweep or seed replication was performed.
- Recorded training time: about 96.8 minutes, excluding data download, preprocessing, and evaluation.

## Reporting and next steps

- SST-2 primary summary is the mean and sample standard deviation across the five final seeds. The exported seed 100 score is a separate single-model result.
- Compare SST-2 validation with the paper's 92.9% dev result. Keep the paper's 93.5% test score separate because it is a different split.
- Compare SQuAD v1.1 dev EM and F1 with the paper's BERT-base 80.8 / 88.5. Do not combine these with SST-2 accuracy.
- SST-2 validation was used for learning-rate and epoch selection, so the reported validation score may be optimistic. SQuAD has only one seed.
- For a stronger follow-up, record the exact GPU, PyTorch/Datasets versions, dataset revision, and a second SQuAD seed. Keep these as future work; they are not part of the completed results.

The source of these details is the notebooks, result JSON/CSV files, per-run logs, and the report in this repository. See `results/` for the underlying artifacts.
