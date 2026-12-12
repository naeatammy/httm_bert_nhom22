# Dataset notes

The notebooks download benchmark data at runtime. Raw dataset files are not vendored here. Counts and processing settings below reflect the source report and notebook artifacts.

## GLUE SST-2

- **Task:** binary sentiment classification of movie-review sentences; label 0 is negative and label 1 is positive.
- **Loader recorded in notebook:** Hugging Face Datasets, `nyu-mll/glue`, configuration `sst2`.
- **Splits reported:** train 67,349 examples; validation 872 examples; test 1,821 examples.
- **Label availability:** validation labels are used for model selection and reported metrics. The downloaded official test split has no public labels; the repository includes predictions only.
- **Preprocessing:** `bert-base-uncased` WordPiece tokenizer; truncate/pad to 128 tokens; keep the benchmark's supplied train/validation split.
- **Evaluation:** accuracy is primary. Precision, recall, F1, and confusion matrix are reported for the exported seed 100 model; those metrics are validation metrics.

## SQuAD v1.1

- **Task:** extractive question answering over Wikipedia passages; each question has an answer span in the context. This is v1.1, not the unanswerable-question v2.0 dataset.
- **Loader recorded in notebook:** Hugging Face Datasets, `squad`.
- **Evaluation split:** 10,570 dev questions, as counted in the saved metrics and predictions.
- **Preprocessing:** question/context pair tokenization with maximum length 384, context stride 128, and fast-tokenizer offsets for span decoding. Windows without an answer use the CLS token as the span target.
- **Evaluation:** normalized exact match (EM) and token-level F1, with the best matching reference answer.

## Provenance and reproducibility limits

- Dataset names/configurations are recorded, but the original run artifacts do not record an immutable dataset revision or content hash.
- SST-2 result metadata records Transformers 4.57.6. SQuAD's saved model config records Transformers 4.46.3; its notebook requests Datasets 3.1.0 and Accelerate 1.1.1.
- The report does not preserve the full environment for every run, including PyTorch/Datasets versions or exact GPU model. These values should be added to future run metadata.
- Dataset contents are subject to the upstream dataset terms and licenses; consult the upstream dataset card before redistribution. This repository stores experiment outputs, not raw data.
