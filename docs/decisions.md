# Experiment decision log

These decisions describe the protocol recorded in the notebooks and report. They are a compact record of choices and their reasons, not claims that the setup exactly matches every detail of the original paper.

## D-01 — Fine-tune a public BERT-base checkpoint

**Decision:** Use `google-bert/bert-base-uncased` and fine-tune it for downstream tasks.

**Reason:** Pretraining from scratch is outside the available student/Colab compute budget. This project reproduces selected downstream fine-tuning experiments, not BERT pretraining.

## D-02 — Use SST-2 and SQuAD v1.1 as the completed tasks

**Decision:** Run SST-2 sentence classification and SQuAD v1.1 extractive QA.

**Reason:** They cover different task heads and provide labeled dev splits and BERT-base comparison points. SWAG is kept as an optional notebook only because no output proving a run was found.

## D-03 — Use validation-driven learning-rate selection for SST-2

**Decision:** Try four learning rates with seed 42, select the rate with the highest best-epoch validation accuracy, then run five seeds at that rate.

**Reason:** This checks both sensitivity to the optimizer setting and variation across random seeds within the compute budget. The chosen value was `2e-5`.

**Caveat:** Reusing validation for both selection and final reporting can make the reported score optimistic. The report states this limitation.

## D-04 — Keep a distinct baseline and preserve all run identities

**Decision:** Keep the initial `3e-5`, seed 42 baseline separate from the later `3e-5`, seed 42 sweep run. Keep the seed 42 final-seed run separate as well.

**Reason:** They are separate training sessions with their own histories. Similar configuration does not make their observed outcomes interchangeable.

## D-05 — Run SQuAD once under a fixed resource-bounded configuration

**Decision:** Use LR `5e-5`, three epochs, seed 42, max length 384, stride 128, and effective batch 32; report EM and token F1.

**Reason:** This adds an extractive QA experiment while fitting the available Colab runtime. The trade-off is that the result has no seed-variation estimate.

## D-06 — Do not score unlabeled GLUE test predictions locally

**Decision:** Preserve the exported SST-2 GLUE test predictions, but report validation metrics only.

**Reason:** The test labels are hidden in the downloaded benchmark split, so a local accuracy value cannot be computed from those files.

## D-07 — Track code and lightweight artifacts; fetch data and pretrained weights at runtime

**Decision:** Store notebooks, configuration, logs, metrics, predictions, figures, and report source. Do not check in raw benchmark datasets, checkpoints, or model weights.

**Reason:** The notebooks already retrieve the public data and checkpoint, while large generated files would make the repository harder to clone and review.
