"""
============================================================
Malay Cyberbullying Detection — BERT + XGBoost
Ablation Study: Text Normalisation × Auxiliary Features
============================================================
Conditions (16 total):

  NORMALISED TEXT:
    1.  Text Only (Baseline)
    2.  Text + Emotion
    3.  Text + Hate Speech
    4.  Text + Sentiment
    5.  Text + Emotion + Sentiment
    6.  Text + Hate Speech + Sentiment
    7.  Text + Emotion + Hate Speech
    8.  Text + Emotion + Hate Speech + Sentiment

  NON-NORMALISED TEXT:
    9.  Text Only (Baseline)
    10. Text + Emotion
    11. Text + Hate Speech
    12. Text + Sentiment
    13. Text + Emotion + Sentiment
    14. Text + Hate Speech + Sentiment
    15. Text + Emotion + Hate Speech
    16. Text + Emotion + Hate Speech + Sentiment

Fixed XGBoost params:
  learning_rate=0.1, max_depth=5, n_estimators=200, subsample=1.0

Output:
  ablation_results.csv
============================================================
"""

# ── Standard library ────────────────────────────────────────
import os
import time
import itertools

# ── Third-party ──────────────────────────────────────────────
import joblib
import malaya
import numpy as np
import pandas as pd
import torch
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════
TRAIN_CSV   = "E:/Research/Cyberbully Repository/MalayCyberBully-Detection/Dataset/FineTuning Purpose/Full Set/train.csv"
VAL_CSV     = "E:/Research/Cyberbully Repository/MalayCyberBully-Detection/Dataset/FineTuning Purpose/Full Set/val.csv"
OUTPUT_DIR  = "E:/Research/Cyberbully Repository/MYBully-Application/models/Ablation_BERT_XGBoost"
MODEL_NAME  = "mesolitica/roberta-base-bahasa-cased"
MAX_LENGTH  = 128
RANDOM_SEED = 42
RESULTS_CSV = os.path.join(OUTPUT_DIR, "ablation_results.csv")

# Fixed XGBoost hyperparameters (best from GridSearch)
XGBOOST_PARAMS = {
    "learning_rate": 0.1,
    "max_depth":     5,
    "n_estimators":  200,
    "subsample":     1.0,
    "eval_metric":   "logloss",
    "random_state":  RANDOM_SEED,
}

# Label categories
EMOTION_LABELS    = ["Anger", "Disgust", "Fear", "Happiness", "Neutral", "Sadness", "Surprise"]
HATESPEECH_LABELS = ["No", "Yes"]
SENTIMENT_LABELS  = ["Negative", "Neutral", "Positive"]

# Ablation conditions — each is a (label, use_norm, feature_cols) tuple
# feature_cols is a list of column names from ["Emotion", "Hate", "Sentiment"]
# Empty list = BERT only (baseline)
ABLATION_CONDITIONS = [
    # ── Normalised ──────────────────────────────────────────
    ("Norm | Text Only",                          True,  []),
    ("Norm | Text + Emotion",                     True,  ["Emotion"]),
    ("Norm | Text + Hate Speech",                 True,  ["Hate"]),
    ("Norm | Text + Sentiment",                   True,  ["Sentiment"]),
    ("Norm | Text + Emotion + Sentiment",         True,  ["Emotion", "Sentiment"]),
    ("Norm | Text + Hate Speech + Sentiment",     True,  ["Hate", "Sentiment"]),
    ("Norm | Text + Emotion + Hate Speech",       True,  ["Emotion", "Hate"]),
    ("Norm | Text + Emotion + Hate + Sentiment",  True,  ["Emotion", "Hate", "Sentiment"]),
    # ── Non-Normalised ──────────────────────────────────────
    ("Raw  | Text Only",                          False, []),
    ("Raw  | Text + Emotion",                     False, ["Emotion"]),
    ("Raw  | Text + Hate Speech",                 False, ["Hate"]),
    ("Raw  | Text + Sentiment",                   False, ["Sentiment"]),
    ("Raw  | Text + Emotion + Sentiment",         False, ["Emotion", "Sentiment"]),
    ("Raw  | Text + Hate Speech + Sentiment",     False, ["Hate", "Sentiment"]),
    ("Raw  | Text + Emotion + Hate Speech",       False, ["Emotion", "Hate"]),
    ("Raw  | Text + Emotion + Hate + Sentiment",  False, ["Emotion", "Hate", "Sentiment"]),
]

# ════════════════════════════════════════════════════════════
# INITIALISATION
# ════════════════════════════════════════════════════════════
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 65)
print("  BuliDetect Ablation Study — BERT + XGBoost")
print("=" * 65)

print("\nLoading Malaya preprocessing tools …")
_demoji        = malaya.preprocessing.demoji()
_preprocessing = malaya.preprocessing.preprocessing(demoji=_demoji)

print(f"Loading tokeniser and model: {MODEL_NAME} …")
from transformers import AutoModel, AutoTokenizer
tokenizer  = AutoTokenizer.from_pretrained(MODEL_NAME)
bert_model = AutoModel.from_pretrained(MODEL_NAME)
bert_model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
bert_model.to(device)
print(f"  → Running on: {device}\n")

# ════════════════════════════════════════════════════════════
# TEXT PROCESSING
# ════════════════════════════════════════════════════════════

def normalise_text(text: str) -> str:
    """Demojify and normalise a raw Malay tweet (Malaya pipeline)."""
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
        token_embeddings = outputs.last_hidden_state
        attention_mask   = inputs["attention_mask"]
        mask_expanded    = (
            attention_mask.unsqueeze(-1)
            .expand(token_embeddings.size())
            .float()
        )
        mean_pooled = (
            torch.sum(token_embeddings * mask_expanded, dim=1)
            / torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        )
    return mean_pooled.squeeze().cpu().numpy()


def extract_bert_embeddings(texts: pd.Series, label: str) -> np.ndarray:
    """Batch-extract BERT embeddings with progress printing."""
    total  = len(texts)
    embeds = []
    for i, text in enumerate(texts, 1):
        if i % 200 == 0 or i == total:
            print(f"    [{label}] {i}/{total} embeddings extracted …", end="\r")
        embeds.append(get_bert_embedding(text))
    print()  # newline after progress
    return np.stack(embeds)

# ════════════════════════════════════════════════════════════
# PRE-COMPUTE BERT EMBEDDINGS (once per normalisation variant)
# ════════════════════════════════════════════════════════════

print("Loading raw datasets …")
train_df_raw = pd.read_csv(TRAIN_CSV)
val_df_raw   = pd.read_csv(VAL_CSV)

print(f"  Train samples : {len(train_df_raw)}")
print(f"  Val   samples : {len(val_df_raw)}\n")

# -- Normalised text columns --
print("Normalising tweet text (this may take a while) …")
t_norm = time.time()
train_df_raw["Tweet_norm"] = train_df_raw["Tweet"].apply(normalise_text)
val_df_raw["Tweet_norm"]   = val_df_raw["Tweet"].apply(normalise_text)
print(f"  Text normalisation done in {(time.time()-t_norm)/60:.1f} min\n")

# -- Pre-compute BERT embeddings for BOTH variants (do this ONCE) --
print("Pre-computing BERT embeddings for NORMALISED text …")
t_emb = time.time()
train_bert_norm = extract_bert_embeddings(train_df_raw["Tweet_norm"], "Train/Norm")
val_bert_norm   = extract_bert_embeddings(val_df_raw["Tweet_norm"],   "Val/Norm")
print(f"  Done in {(time.time()-t_emb)/60:.1f} min\n")

print("Pre-computing BERT embeddings for RAW (non-normalised) text …")
t_emb = time.time()
train_bert_raw = extract_bert_embeddings(train_df_raw["Tweet"], "Train/Raw")
val_bert_raw   = extract_bert_embeddings(val_df_raw["Tweet"],   "Val/Raw")
print(f"  Done in {(time.time()-t_emb)/60:.1f} min\n")

# ════════════════════════════════════════════════════════════
# ENCODER HELPERS
# ════════════════════════════════════════════════════════════

def build_ohe(column: str, categories: list, train_df: pd.DataFrame) -> OneHotEncoder:
    enc = OneHotEncoder(
        sparse_output=False,
        handle_unknown="ignore",
        categories=[categories],
    )
    enc.fit(train_df[[column]])
    return enc

# Fit encoders ONCE on training set (same for all conditions)
hate_enc = build_ohe("Hate",      HATESPEECH_LABELS, train_df_raw)
emo_enc  = build_ohe("Emotion",   EMOTION_LABELS,    train_df_raw)
sent_enc = build_ohe("Sentiment", SENTIMENT_LABELS,  train_df_raw)

ENCODERS = {
    "Hate":      hate_enc,
    "Emotion":   emo_enc,
    "Sentiment": sent_enc,
}

def build_feature_matrix(
    bert_feats: np.ndarray,
    df: pd.DataFrame,
    feature_cols: list,
) -> np.ndarray:
    """Concatenate BERT embeddings with requested OHE auxiliary features."""
    parts = [bert_feats]
    for col in feature_cols:
        parts.append(ENCODERS[col].transform(df[[col]]))
    return np.hstack(parts)

# ════════════════════════════════════════════════════════════
# SINGLE ABLATION RUN
# ════════════════════════════════════════════════════════════

def run_condition(
    condition_label: str,
    use_norm: bool,
    feature_cols: list,
    condition_num: int,
    total_conditions: int,
) -> dict:
    """Train and evaluate one ablation condition. Returns metrics dict."""

    print(f"\n{'─'*65}")
    print(f"  [{condition_num}/{total_conditions}]  {condition_label}")
    print(f"{'─'*65}")
    print(f"  Normalised text : {use_norm}")
    feat_desc = "BERT only" if not feature_cols else "BERT + " + " + ".join(feature_cols)
    print(f"  Features        : {feat_desc}")

    t_start = time.time()

    # Select pre-computed BERT embeddings
    if use_norm:
        train_bert = train_bert_norm
        val_bert   = val_bert_norm
    else:
        train_bert = train_bert_raw
        val_bert   = val_bert_raw

    # Build feature matrices
    X_train = build_feature_matrix(train_bert, train_df_raw, feature_cols)
    X_val   = build_feature_matrix(val_bert,   val_df_raw,   feature_cols)
    y_train = train_df_raw["Bully"].map({"Yes": 1, "No": 0}).values
    y_val   = val_df_raw["Bully"].map({"Yes": 1, "No": 0}).values

    print(f"  Feature dim     : {X_train.shape[1]}")

    # StandardScaler
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)

    # SMOTE
    smote   = SMOTE(random_state=RANDOM_SEED)
    X_train, y_train = smote.fit_resample(X_train, y_train)
    dist = dict(zip(*np.unique(y_train, return_counts=True)))
    print(f"  After SMOTE     : {dist}")

    # Train XGBoost with fixed params
    clf = XGBClassifier(**XGBOOST_PARAMS)
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_val)

    acc  = accuracy_score(y_val, y_pred)
    prec = precision_score(y_val, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_val, y_pred, average="macro", zero_division=0)
    f1   = f1_score(y_val, y_pred, average="macro", zero_division=0)
    f1_w = f1_score(y_val, y_pred, average="weighted", zero_division=0)

    elapsed = time.time() - t_start

    # Per-class F1
    report = classification_report(
        y_val, y_pred,
        target_names=["Non-Bully", "Bully"],
        output_dict=True,
        zero_division=0,
    )
    f1_nonbully = report["Non-Bully"]["f1-score"]
    f1_bully    = report["Bully"]["f1-score"]

    print(f"\n  {'─'*50}")
    print(classification_report(
        y_val, y_pred,
        target_names=["Non-Bully", "Bully"],
        zero_division=0,
    ))
    print(f"  Accuracy   : {acc:.4f}")
    print(f"  Precision  : {prec:.4f}  (macro)")
    print(f"  Recall     : {rec:.4f}  (macro)")
    print(f"  F1-macro   : {f1:.4f}")
    print(f"  F1-weighted: {f1_w:.4f}")
    print(f"  Time       : {elapsed:.1f} s")

    return {
        "Condition":      condition_label,
        "Normalised":     use_norm,
        "Features":       feat_desc,
        "Feature_Dim":    X_train.shape[1],   # post-SMOTE still same dim
        "Accuracy":       round(acc,  4),
        "Precision_Macro":round(prec, 4),
        "Recall_Macro":   round(rec,  4),
        "F1_Macro":       round(f1,   4),
        "F1_Weighted":    round(f1_w, 4),
        "F1_NonBully":    round(f1_nonbully, 4),
        "F1_Bully":       round(f1_bully,    4),
        "Runtime_s":      round(elapsed, 1),
    }

# ════════════════════════════════════════════════════════════
# RUN ALL CONDITIONS
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":

    total     = len(ABLATION_CONDITIONS)
    all_results = []
    t_total   = time.time()

    for idx, (label, use_norm, feat_cols) in enumerate(ABLATION_CONDITIONS, 1):
        result = run_condition(
            condition_label   = label,
            use_norm          = use_norm,
            feature_cols      = feat_cols,
            condition_num     = idx,
            total_conditions  = total,
        )
        all_results.append(result)

    # ── Summary Table ──────────────────────────────────────
    print("\n" + "=" * 65)
    print("  ABLATION STUDY — FULL RESULTS SUMMARY")
    print("=" * 65)

    results_df = pd.DataFrame(all_results)

    # Print clean table
    display_cols = ["Condition", "Accuracy", "Precision_Macro",
                    "Recall_Macro", "F1_Macro", "F1_NonBully", "F1_Bully"]
    print(results_df[display_cols].to_string(index=False))

    # Best condition
    best_idx  = results_df["F1_Macro"].idxmax()
    best_row  = results_df.loc[best_idx]
    print(f"\n  ★  Best condition by F1-macro: {best_row['Condition']}")
    print(f"     F1-macro = {best_row['F1_Macro']:.4f}  |  Accuracy = {best_row['Accuracy']:.4f}")

    # ── Export CSV ─────────────────────────────────────────
    results_df.to_csv(RESULTS_CSV, index=False)
    print(f"\n  Results saved to: {RESULTS_CSV}")

    total_elapsed = time.time() - t_total
    print(f"  Total runtime  : {total_elapsed/60:.1f} min ({total_elapsed:.1f} s)")
    print("=" * 65)
