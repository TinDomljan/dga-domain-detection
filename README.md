# DGA Domain Detection — Comparative Analysis of ML & Deep Learning Models

**Bachelor's Thesis (*Završni rad*)** — Tehničko veleučilište u Zagrebu (TVZ), Computer Science  
**Author:** Tin Domljan  
**Title (HR):** *Usporedna analiza modela strojnog učenja za detekciju DGA domena*

## Overview

This repository contains the experimental code for a comparative, context-less binary evaluation (legitimate vs. DGA) of four machine-learning architectures on character-level effective second-level domains (e2LD, without TLD):

1. **Random Forest** (`CountVectorizer` on character 2–4-grams, 10,000 features, 100 trees) — classical ML baseline
2. **Character-level LSTM** (Embedding 32 → LSTM 64 → Dropout 0.3 → Linear, 26,401 params)
3. **Character-level 1D-CNN** (Embedding 32 → Conv1d 128/k=4 → MaxPool → Conv1d 64/k=4 → GlobalMaxPool → FC 64, 54,817 params)
4. **Character-level LSTM + Additive Attention** (26,466 params)

Beyond headline accuracy, the experiments evaluate **real-world generalisation and benchmark pitfalls**:
- **Run 1 (`eksperimenti-drift.ipynb`):** 4 models × 5 seeds on a balanced 2017–2019 DRIFT/DGArchive sample (196,432 domains, 59 DGA families), plus 2025 temporal drift & 85 unseen DGA families (176,876 domains).
- **Run 2 (`analiza-drift.ipynb`):** Raw character-feature distances (Wasserstein, bigram JS divergence), t-SNE and 10-NN overlap in learned neural representations for dictionary DGAs vs. benign domains, and false-positive typology.
- **Run 3 (`word-disjoint-drift.ipynb`):** Controlled word-disjoint split test for the four dictionary DGA families in the main set (Matsnu, Suppobox, Gozi, Nymaim2) to measure wordlist memorisation.
- **Run 4 (`duljina-drift.ipynb`):** Domain-length bias tests (length bins, controlled length perturbations, long legitimate domains) and a full-host vs. e2LD TLD-swap contrast.

## Key Results Summary (DRIFT 2017–2019 test, 5 seeds)

| Model | F1 (mean ± std) | ROC-AUC | FPR (17–19 → 2025) | Unseen Families TPR (2025) |
|---|---|---|---|---|
| Random Forest | 0.8939 ± 0.0013 | 0.9636 ± 0.0001 | 3.59% → 8.80% | 77.9% |
| LSTM | 0.9161 ± 0.0012 | 0.9707 ± 0.0010 | 4.79% → 9.73% | 84.2% |
| 1D-CNN | 0.9150 ± 0.0011 | 0.9702 ± 0.0006 | 4.52% → 9.34% | 83.3% |
| LSTM + Attention | 0.9153 ± 0.0014 | 0.9698 ± 0.0003 | 4.96% → 9.88% | 84.3% |

- The three neural architectures perform virtually identically (~0.1 pp F1 spread) and outperform n-gram Random Forest by ~2.2 pp F1.
- Word-disjoint testing drops dictionary-DGA detection sharply (RF: 16.5% → 0.9%; neural models: ~27–31% → ~13–15%), demonstrating substantial wordlist memorisation.
- Training on full hostnames with TLDs leaks TLD shortcuts: swapping legitimate TLDs to `.net` raises LSTM FPR from 3.7% to 17.0%, motivating e2LD-only input.

## Repository Structure

### Current experiments (DRIFT / DGArchive, 2017–2025)
- `eksperimenti-drift.ipynb` — Run 1: dataset construction, 4 models × 5 seeds, per-family stats, 2025 drift & unseen families
- `analiza-drift.ipynb` — Run 2: feature distances, learned-representation t-SNE/kNN, false-positive typology
- `word-disjoint-drift.ipynb` — Run 3: controlled word-disjoint memorisation experiment
- `duljina-drift.ipynb` — Run 4: length bias and TLD-swap contrast

### Preliminary experiments (Phase 1, superseded Kaggle dataset)
- `eda-thesis.ipynb`, `baseline-random-forest.ipynb`, `lstm-model.ipynb`, `cnn-model-pytorch.ipynb`, `lstm-attention.ipynb` — initial experiments on `gtkcyber/dga-dataset` (160k domains, 7 families), retained for transparency after word-leakage analysis motivated moving to DRIFT/DGArchive.

## Dataset & Licence

Primary experiments download the DRIFT dataset (`snsec-net/dga-detection-drift26dsn`, Lee, Jung, & Jeong, IEEE/IFIP DSN 2026; **CC BY-NC-SA 4.0**, research use only), combining DGArchive (Fraunhofer FKIE) DGA domains with cleaned Alexa + Tranco benign domains.

## Tech Stack

Python, PyTorch, scikit-learn, pandas, pyarrow, `tldextract`, `wordsegment`, `huggingface_hub`, matplotlib — executed on Kaggle GPU T4 / CPU notebooks.
