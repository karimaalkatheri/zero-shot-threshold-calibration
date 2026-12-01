# Zero-Shot Threshold Calibration for Cross-Domain Hallucination Detection

CS6119 Advanced NLP term project, Umm Al-Qura University.
**Authors:** Karimah Alkathiri and Sawsan Shaikh Omar.

A hallucination detector gives each response a score, and a threshold turns the score into a yes/no decision.
A threshold tuned on one task (the *source*) is often wrong for a new task (the *target*), and the new task usually
has no labels. We start from the detector TOHA (Bazarova et al., ACL 2026) on HaluEval (QA, Dialogue, Summarization)
with Mistral-7B, and compare ways of moving the threshold to the target task **without target labels**.

## Main results (30 cross-task runs: 6 source → target pairs × 5 seeds)

| Method | Target labels | Accuracy | Gap closed |
|---|---|---|---|
| B1: source-tuned threshold | 0 | 0.534 | 0% |
| A: median shift | 0 | 0.626 | 78.5% |
| B: quantile matching | 0 | 0.630 | 81.6% |
| E3: learned threshold (small MLP) | 0 | 0.568 | 28.7% |
| Few-label tuning | 64 | 0.622 | – |
| Oracle (upper bound) | all | 0.652 | 100% |

## Run it (no GPU, no Google Drive needed)

| Notebook | What it does | Open |
|---|---|---|
| `notebooks/phase3_threshold_calibration.ipynb` | All threshold experiments, statistical tests, ablations and figures. Reads the saved TOHA features from `cache/`. CPU only, about 10–20 minutes. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/karimaalkatheri/zero-shot-threshold-calibration/blob/main/notebooks/phase3_threshold_calibration.ipynb) |
| `notebooks/phase2_toha_reproduction.ipynb` | *Optional.* Reproduces TOHA and computes the features in `cache/` from Mistral-7B. Needs a GPU (we used an L4 on Colab Pro) and several hours. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/karimaalkatheri/zero-shot-threshold-calibration/blob/main/notebooks/phase2_toha_reproduction.ipynb) |

Steps: click **Open in Colab**, then **Runtime → Run all**. The first cell downloads this repository, so the
notebook finds the cached features by itself.

To run locally instead:

```bash
git clone https://github.com/karimaalkatheri/zero-shot-threshold-calibration.git
cd zero-shot-threshold-calibration
pip install -r requirements.txt
jupyter notebook notebooks/phase3_threshold_calibration.ipynb   # run it from the repository root
```

## Repository structure

```
notebooks/   the two notebooks (Phase 2: TOHA features; Phase 3: threshold calibration)
cache/       TOHA features (MTop-Div for all 1,024 attention heads) for each HaluEval task
results/     CSV files with every run and every table in the paper
figures/     all figures in the paper
```

## Data and settings

- **HaluEval** (Li et al., EMNLP 2023): 1,000 records per task, each with one correct and one hallucinated response
  (2,000 responses per task). The notebook downloads HaluEval from its official GitHub repository.
- **Seeds:** 42, 43, 44, 45, 46. **Splits:** by record, 25% test, 100-response probe set for head selection, the rest dev.
- **Model:** `mistralai/Mistral-7B-Instruct-v0.1`.

## References

- Bazarova et al. (2026). Hallucination Detection in LLMs with Topological Divergence on Attention Graphs. ACL.
- Li et al. (2023). HaluEval: A Large-Scale Hallucination Evaluation Benchmark for Large Language Models. EMNLP.
