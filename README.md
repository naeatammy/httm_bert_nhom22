# Thông tin đề tài

- **Học phần:** Các hệ thống thông minh
- **Lớp học phần:** Nhóm 22Nh10
- **Tên đề tài:** Tái lập một phần BERT-base trên SST-2 và SQuAD v1.1 dưới giới hạn tài nguyên Colab miễn phí
- **Bài báo nền tảng:** *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* — Devlin et al. (2019)

## Thành viên nhóm

| Thành viên | GitHub ID |
| --- | --- |
| Nguyễn Đắc Nguyên Tâm | [@naeatammy](https://github.com/naeatammy) |
| Lê Tôn Thanh An | [@Thanhan0409](https://github.com/Thanhan0409) |
| Trần Anh Đức | [@Duc123-Tran](https://github.com/Duc123-Tran) |

## Tổng quan

Nhóm fine-tune checkpoint BERT-base công khai trên SST-2 và SQuAD v1.1. Đây là các thí nghiệm downstream, không huấn luyện BERT từ đầu.

This repository collects the group's BERT fine-tuning code, experimental decisions, dataset notes, plan, results, and report. The completed experiments fine-tune the public `google-bert/bert-base-uncased` checkpoint.

## Experiments

| Task | Status | Main result |
| --- | --- | --- |
| SST-2 sentiment classification | Completed: baseline, four learning-rate runs, five final seeds | Validation accuracy across five seeds: **92.96% ± 0.33 percentage points**; exported seed 100 model: **93.46%** |
| SQuAD v1.1 extractive question answering | Completed: one run, seed 42 | Dev: **80.68 EM / 88.37 F1** on 10,570 questions |
| SWAG multiple choice | Notebook only; no run results were found in the source artifacts | Not reported as a completed experiment |

See [the experiment plan](docs/experiment-plan.md), [decision log](docs/decisions.md), and [dataset notes](docs/datasets.md) for scope and methodology. Results are preserved in `results/`; the Vietnamese report source and rendered PDF are in `report/`.

## Repository map

- `notebooks/` — Google Colab notebooks for SST-2 and SQuAD; SWAG is retained as an unrun notebook.
- `docs/` — experiment plan, decisions, and dataset provenance/handling notes.
- `results/sst2/` — aggregate metrics, GLUE test predictions (unlabeled), and per-run summaries/history.
- `results/squad/` — training configuration, Trainer state/logs, dev metrics, and dev predictions.
- `report/` — LaTeX source, figures, and the rendered PDF report.

Raw datasets and model checkpoints are not copied into this repository. The notebooks download datasets and the public BERT checkpoint when run. Experiment outputs were gathered from the group's existing artifacts; rerunning a notebook may produce slightly different metrics due to runtime and library versions.

## Running the notebooks

Open a notebook in Google Colab, select a GPU runtime, and run cells from top to bottom. Each notebook installs its stated dependencies and stores checkpoints/results in Google Drive. Read the notebook configuration before starting: SST-2 defaults to the baseline, while the sweep and five-seed stages are optional flags; SQuAD runs one fixed configuration.

The SST-2 notebook uses `nyu-mll/glue` / `sst2`; the SQuAD notebook uses the Hugging Face `squad` dataset. For details and known version limits, see [dataset notes](docs/datasets.md).

## Report

Build the report from `report/` with XeLaTeX (run it twice to refresh references):

```bash
cd report
xelatex main.tex
xelatex main.tex
```

Replace the student, institution/course, and contact placeholders in `report/main.tex` before submission.
