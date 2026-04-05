"""
============================================================
Malay Cyberbullying Detection — BERT + Logistic Regression
============================================================
Pipeline:
  1. Text normalisation via Malaya (demoji + preprocessing)
  2. Mean-pooled RoBERTa (mesolitica/roberta-base-bahasa-cased) embeddings
  3. One-hot encoding of auxiliary features (Hate, Emotion, Sentiment)
  4. StandardScaler  →  SMOTE  →  GridSearchCV (LogisticRegression)
  5. Evaluation on validation set (Accuracy, Precision, Recall, F1-macro)

Output artefacts saved to OUTPUT_DIR:
  cyber_model_lr.pkl | scaler.pkl | hate_encoder.pkl
  emo_encoder.pkl    | sent_encoder.pkl
============================================================
"""

# ── Standard library ────────────────────────────────────────
import os
import time

# ── Third-party ──────────────────────────────────────────────
import joblib
import malaya
import numpy as np
import pandas as pd
import torch
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from transformers import AutoModel, AutoTokenizer

# ════════════════════════════════════════════════════════════
# CONFIGURATION  —  edit these paths before running
# ════════════════════════════════════════════════════════════
TRAIN_CSV   = "E:/Research/Cyberbully Repository/MalayCyberBully-Detection/Dataset/FineTuning Purpose/Full Set/train.csv"
VAL_CSV     = "E:/Research/Cyberbully Repository/MalayCyberBully-Detection/Dataset/FineTuning Purpose/Full Set/val.csv"
OUTPUT_DIR  = "E:/Research/Cyberbully Repository/MYBully-Application/models/LogisticsRegression"
MODEL_NAME  = "mesolitica/roberta-base-bahasa-cased"
MAX_LENGTH  = 128
RANDOM_SEED = 42

# Label mappings (must match training data values exactly)
EMOTION_LABELS    = ["Anger", "Disgust", "Fear", "Happiness", "Neutral", "Sadness", "Surprise"]
HATESPEECH_LABELS = ["No", "Yes"]
SENTIMENT_LABELS  = ["Negative", "Neutral", "Positive"]

# GridSearchCV parameter grid for Logistic Regression
# Two sub-grids: one for ElasticNet (saga only), one for L2
PARAM_GRID = [
    {
        "solver":       ["saga"],
        "penalty":      ["elasticnet"],
        "C":            [0.1, 1.0, 10.0],
        "l1_ratio":     [0.2, 0.5, 0.8],
        "class_weight": ["balanced"],
    },
    {
        "solver":       ["lbfgs", "saga"],
        "penalty":      ["l2"],
        "C":            [0.1, 1.0, 10.0],
        "class_weight": ["balanced"],
    },
]

# PARAM_GRID = {
#     "solver":       ["lbfgs"],
#     "penalty":      ["l2"],
#     "C":            [1.0],
#     "class_weight": ["balanced"],
# }

# ════════════════════════════════════════════════════════════
# INITIALISATION
# ════════════════════════════════════════════════════════════
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading Malaya preprocessing tools …")
_demoji        = malaya.preprocessing.demoji()
_preprocessing = malaya.preprocessing.preprocessing(demoji=_demoji)

print(f"Loading tokeniser and model: {MODEL_NAME} …")
tokenizer  = AutoTokenizer.from_pretrained(MODEL_NAME)
bert_model = AutoModel.from_pretrained(MODEL_NAME)
bert_model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
bert_model.to(device)
print(f"  → Running on: {device}")

# ════════════════════════════════════════════════════════════
# TEXT PROCESSING
# ════════════════════════════════════════════════════════════

def normalise_text(text: str) -> str:
    """Demojify and normalise a raw Malay tweet."""
    emoji_map = _demoji.demoji(text)
    cleaned   = " ".join(_preprocessing.process(text))
    for emoji_char, description in emoji_map.items():
        cleaned = cleaned.replace(emoji_char, description)
    return cleaned


def get_bert_embedding(text: str) -> np.ndarray:
    """Return mean-pooled last-hidden-state embedding for a single text."""
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs          = bert_model(**inputs)
        token_embeddings = outputs.last_hidden_state          # (1, seq_len, hidden)
        attention_mask   = inputs["attention_mask"]
        mask_expanded    = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        mean_pooled      = torch.sum(token_embeddings * mask_expanded, dim=1) / \
                           torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    return mean_pooled.squeeze().cpu().numpy()

# ════════════════════════════════════════════════════════════
# FEATURE ENGINEERING
# ════════════════════════════════════════════════════════════

def build_encoders(train_df: pd.DataFrame):
    """Fit One-Hot encoders on the training data and return them."""
    def _fit_ohe(column, categories):
        enc = OneHotEncoder(
            sparse_output=False,
            handle_unknown="ignore",
            categories=[categories],
        )
        enc.fit(train_df[[column]])
        return enc

    hate_enc = _fit_ohe("Hate",      HATESPEECH_LABELS)
    emo_enc  = _fit_ohe("Emotion",   EMOTION_LABELS)
    sent_enc = _fit_ohe("Sentiment", SENTIMENT_LABELS)
    return hate_enc, emo_enc, sent_enc


def extract_features(
    df: pd.DataFrame,
    hate_enc: OneHotEncoder,
    emo_enc:  OneHotEncoder,
    sent_enc: OneHotEncoder,
) -> np.ndarray:
    """Concatenate BERT embeddings with one-hot auxiliary features."""
    print(f"  Extracting BERT embeddings for {len(df)} samples …")
    bert_feats = np.stack([get_bert_embedding(t) for t in df["Tweet"]])
    hate_feats = hate_enc.transform(df[["Hate"]])
    emo_feats  = emo_enc.transform(df[["Emotion"]])
    sent_feats = sent_enc.transform(df[["Sentiment"]])
    return np.hstack([bert_feats, hate_feats, emo_feats, sent_feats])

# ════════════════════════════════════════════════════════════
# TRAINING & EVALUATION
# ════════════════════════════════════════════════════════════

def train_and_evaluate(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """Full pipeline: encode → scale → SMOTE → GridSearch → evaluate."""

    # --- 1. Encoders ---
    print("\n[1/5] Fitting One-Hot encoders …")
    hate_enc, emo_enc, sent_enc = build_encoders(train_df)

    # --- 2. Feature extraction ---
    print("\n[2/5] Extracting features …")
    X_train = extract_features(train_df, hate_enc, emo_enc, sent_enc)
    y_train = train_df["label"].values
    X_val   = extract_features(val_df,   hate_enc, emo_enc, sent_enc)
    y_val   = val_df["label"].values

    # --- 3. Feature scaling ---
    print("\n[3/5] Applying StandardScaler …")
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)

    # --- 4. SMOTE (handle class imbalance) ---
    print("\n[4/5] Applying SMOTE …")
    smote   = SMOTE(random_state=RANDOM_SEED)
    X_train, y_train = smote.fit_resample(X_train, y_train)
    print(f"  Class distribution after SMOTE: {dict(zip(*np.unique(y_train, return_counts=True)))}")

    # --- 5. GridSearchCV ---
    print("\n[5/5] GridSearchCV for Logistic Regression …")
    base_clf    = LogisticRegression(max_iter=3000, random_state=RANDOM_SEED)
    grid_search = GridSearchCV(
        base_clf,
        PARAM_GRID,
        cv=5,
        scoring="f1_macro",
        n_jobs=-1,
        verbose=1,
    )
    grid_search.fit(X_train, y_train)

    print(f"\n  Best parameters : {grid_search.best_params_}")
    print(f"  Best CV F1-macro: {grid_search.best_score_:.4f}")

    clf = grid_search.best_estimator_

    # --- Save artefacts ---
    joblib.dump(clf,      os.path.join(OUTPUT_DIR, "cyber_model_lr.pkl"))
    joblib.dump(scaler,   os.path.join(OUTPUT_DIR, "scaler.pkl"))
    joblib.dump(hate_enc, os.path.join(OUTPUT_DIR, "hate_encoder.pkl"))
    joblib.dump(emo_enc,  os.path.join(OUTPUT_DIR, "emo_encoder.pkl"))
    joblib.dump(sent_enc, os.path.join(OUTPUT_DIR, "sent_encoder.pkl"))
    print(f"\n  Artefacts saved to: {OUTPUT_DIR}")

    # --- Evaluate on validation set ---
    y_pred = clf.predict(X_val)

    print("\n" + "=" * 60)
    print("VALIDATION RESULTS — BERT + Logistic Regression")
    print("=" * 60)
    print(classification_report(y_val, y_pred, target_names=["Non-Bully", "Bully"]))
    print(f"  Accuracy  : {accuracy_score(y_val, y_pred):.4f}")
    print(f"  Precision : {precision_score(y_val, y_pred, average='macro'):.4f}")
    print(f"  Recall    : {recall_score(y_val, y_pred, average='macro'):.4f}")
    print(f"  F1-macro  : {f1_score(y_val, y_pred, average='macro'):.4f}")
    print("=" * 60)

    return clf, y_val, y_pred

# ════════════════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Loading datasets …")
    train_df = pd.read_csv(TRAIN_CSV)
    val_df   = pd.read_csv(VAL_CSV)

    print("Normalising tweet text …")
    train_df["Tweet"] = train_df["Tweet"].apply(normalise_text)
    val_df["Tweet"]   = val_df["Tweet"].apply(normalise_text)

    t0 = time.time()
    clf, y_val, y_pred = train_and_evaluate(train_df, val_df)
    elapsed = time.time() - t0
    print(f"\nTotal runtime: {elapsed / 60:.1f} min ({elapsed:.1f} s)")
