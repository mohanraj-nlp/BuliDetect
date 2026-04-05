# BuliDetect: A Cyberbullying Detection Framework for Malay Tweets Using Hate, Emotion, and Sentiment Features


## Table of Contents

1. [Overview](#overview)
2. [Repository Structure](#repository-structure)
3. [Dataset](#dataset)
4. [Pipeline Description](#pipeline-description)
5. [Models Implemented](#models-implemented)
6. [Ablation Study](#ablation-study)
7. [Requirements & Installation](#requirements--installation)
8. [Configuration](#configuration)
9. [Running the Experiments](#running-the-experiments)
10. [Output Artefacts](#output-artefacts)
11. [Reproducibility](#reproducibility)
12. [License](#license)

---

## Overview

**BuliDetect** is a binary cyberbullying detection framework targeting **Malay-language social media text** (tweets). It fuses contextual embeddings from a pre-trained Malay RoBERTa model (`mesolitica/roberta-base-bahasa-cased`) with one-hot-encoded auxiliary sentiment features, and trains a suite of classical classifiers on the combined feature vector.

---

## Repository Structure

```
BuliDetect/
├── RoBERTa_XGBoost.py            # Malay-RoBERTa + XGBoost training & evaluation
├── RoBERTa_SVM.py                # Malay-RoBERTa + SVM (RBF/linear) training & evaluation
├── RoBERTa_LogisticRegression.py # Malay-RoBERTa + Logistic Regression training & evaluation
├── RoBERTa_XGBoost_Ablation.py   # 16-condition ablation study (text norm × features)
├── RoBERTa_XGBoost_Predict.py    # Inference script — loads saved artefacts & predicts
├── requirements.txt           # Pinned Python dependencies
└── README.md                  # This file
```

---

## Dataset

The dataset used in this project is available on Hugging Face:
👉 [MYBully Dataset](https://huggingface.co/datasets/mohanrj/MYBully)

---

## Pipeline Description

Each training script executes the same five-stage pipeline:

### Stage 1 - Text Normalisation
Malaya's `demoji` and `preprocessing` modules clean raw tweets:
- Emoji are identified and replaced with their text descriptions.
- Standard Malaya preprocessing (lowercasing, punctuation handling, etc.) is applied.

### Stage 2 - BERT Embedding Extraction
The tokenised text is passed through `mesolitica/roberta-base-bahasa-cased`. The **mean-pooled last hidden state** (over non-padding tokens, respecting the attention mask) produces a single **768-dimensional** embedding per tweet.

### Stage 3 - Auxiliary Feature Encoding
Three categorical columns (`Hate`, `Emotion`, `Sentiment`) are independently one-hot encoded with `sklearn.preprocessing.OneHotEncoder`. The encoders are fit **only** on the training set and reused for the validation set. This produces 2 + 7 + 3 = **12 additional dimensions**.

The BERT embedding and the OHE features are horizontally stacked into a feature vector.

### Stage 4 - Feature Scaling & Class-Imbalance Handling
- `StandardScaler` is fit on training data and applied to both splits.
- **SMOTE** (Synthetic Minority Over-sampling Technique) is applied to the scaled training features to balance the binary classes.

### Stage 5 - Hyperparameter Search & Evaluation
`GridSearchCV` (5-fold cross-validation, scoring = `f1_macro`) selects the best hyperparameters. Final evaluation on the held-out validation set reports:
- Accuracy, Precision (macro), Recall (macro), F1-macro
- Per-class classification report (`Non-Bully` / `Bully`)

---

## Models Implemented

| Script | Classifier | Key Hyperparameter Grid |
|--------|-----------|------------------------|
| `RoBERTa_XGBoost.py` | XGBoost (`XGBClassifier`) | `n_estimators` ∈ {100, 200}; `learning_rate` ∈ {0.01, 0.1}; `max_depth` ∈ {3, 5, 7}; `subsample` ∈ {0.8, 1.0} |
| `RoBERTa_SVM.py` | SVM (`SVC`, `probability=True`) | `C` ∈ {0.1, 1.0, 10.0}; `kernel` ∈ {rbf, linear}; `gamma` ∈ {scale, auto} |
| `RoBERTa_LogisticRegression.py` | Logistic Regression | ElasticNet (saga): `C`, `l1_ratio`; L2 (lbfgs/saga): `C`; `class_weight=balanced` |

All experiments use `RANDOM_SEED = 42` for reproducibility.

---

## Ablation Study

`RoBERTa_XGBoost_Ablation.py` systematically evaluates **16 conditions** crossing two text normalisation strategies and eight auxiliary feature combinations using fixed XGBoost hyperparameters (selected from the grid search):

| Factor | Levels |
|--------|--------|
| Text normalisation | Normalised (Malaya) vs. Raw (no normalisation) |
| Auxiliary features | None · Emotion · Hate · Sentiment · Emotion+Hate · Emotion+Sentiment · Hate+Sentiment · All three |

**Efficiency**: BERT embeddings are pre-computed **once** per normalisation variant (normalised and raw), then reused across all 16 conditions.

Results are saved to `ablation_results.csv` with the following columns:

| Column | Description |
|--------|-------------|
| `Condition` | Human-readable label |
| `Normalised` | Boolean — whether Malaya normalisation was applied |
| `Features` | Feature combination used |
| `Feature_Dim` | Input dimensionality to the classifier |
| `Accuracy` | Validation accuracy |
| `Precision_Macro` | Macro-averaged precision |
| `Recall_Macro` | Macro-averaged recall |
| `F1_Macro` | Macro-averaged F1 (**primary metric**) |
| `F1_Weighted` | Weighted F1 |
| `F1_NonBully` | Per-class F1 for Non-Bully |
| `F1_Bully` | Per-class F1 for Bully |
| `Runtime_s` | Wall-clock time in seconds |

---

## Requirements & Installation

### Prerequisites
- Python ≥ 3.9
- CUDA-capable GPU recommended (falls back to CPU automatically)

### Install

```bash
pip install -r requirements.txt
```

**Key packages:**

| Package | Version | Purpose |
|---------|---------|---------|
| `torch` | 2.8.0 | PyTorch (BERT inference) |
| `transformers` | 4.55.3 | HuggingFace model hub |
| `malaya` | 5.1.1 | Malay NLP preprocessing |
| `scikit-learn` | 1.7.1 | Classifiers, scalers, GridSearchCV |
| `imbalanced-learn` | 0.14.0 | SMOTE |
| `xgboost` | 3.2.0 | XGBoost classifier |
| `pandas` | 2.3.2 | Data handling |
| `numpy` | 2.3.2 | Numerical computing |
| `joblib` | 1.5.1 | Model persistence |

> **Note**: `malaya` will automatically download language model weights on first run. Ensure internet access or pre-download the models.

---

## Configuration

Each script has a `CONFIGURATION` block at the top. Edit these paths before running:

```python
TRAIN_CSV   = "<path_to>/train.csv"
VAL_CSV     = "<path_to>/val.csv"
OUTPUT_DIR  = "<path_to_save_artefacts>/"
MODEL_NAME  = "mesolitica/roberta-base-bahasa-cased"  # do not change
MAX_LENGTH  = 128
RANDOM_SEED = 42
```

---

## Running the Experiments

### Train & evaluate a single model

```bash
# XGBoost (proposed model)
python RoBERTa_XGBoost.py

# SVM
python RoBERTa_SVM.py

# Logistic Regression
python RoBERTa_LogisticRegression.py
```

### Run the ablation study

```bash
python RoBERTa_XGBoost_Ablation.py
```

Results are printed to stdout and exported to `ablation_results.csv` in `OUTPUT_DIR`.

### Run inference on new data

After training with `RoBERTa_XGBoost.py`, run:

```bash
python RoBERTa_XGBoost_Predict.py
```

This loads all saved artefacts and produces `val_with_predictions.csv` with an additional `Predicted_Cyberbully` column (`0` = Non-Bully, `1` = Bully).

---

## Output Artefacts

### Training scripts (`RoBERTa_XGBoost.py`, `RoBERTa_SVM.py`, etc.)

| File | Description |
|------|-------------|
| `cyber_model_*.pkl` | Trained classifier (XGBoost / SVM / LR) |
| `scaler.pkl` | Fitted `StandardScaler` |
| `hate_encoder.pkl` | Fitted OHE for hate-speech column |
| `emo_encoder.pkl` | Fitted OHE for emotion column |
| `sent_encoder.pkl` | Fitted OHE for sentiment column |

### Ablation script (`RoBERTa_XGBoost_Ablation.py`)

| File | Description |
|------|-------------|
| `ablation_results.csv` | Full 16-condition results table |

### Inference script (`RoBERTa_XGBoost_Predict.py`)

| File | Description |
|------|-------------|
| `val_with_predictions.csv` | Original validation set + `Predicted_Cyberbully` column |

---

## Reproducibility

All experiments are deterministic given the fixed seed:

```python
RANDOM_SEED = 42   # used for SMOTE, XGBoost, SVM, LogisticRegression
```

Hardware & software environment used for the reported results:
- OS: Windows 11
- Python: 3.11
- CUDA: 12.x (NVIDIA GPU)
- All package versions as listed in `requirements.txt`

> GPU availability is detected automatically via `torch.cuda.is_available()`. Results may differ slightly on CPU due to floating-point ordering.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

The pre-trained language model (`mesolitica/roberta-base-bahasa-cased`) is subject to its own [licence on HuggingFace Hub](https://huggingface.co/mesolitica/roberta-base-bahasa-cased).