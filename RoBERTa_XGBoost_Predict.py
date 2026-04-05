"""
============================================================
Malay Cyberbullying Detection — BERT + XGBoost  ▸  Predict
============================================================
Loads artefacts saved by BERT_XGBoost.py and runs inference
on the validation set.

Output:
  <OUTPUT_DIR>/val_with_predictions.csv
    → All original val.csv columns  +  'Predicted_Cyberbully'
      (0 = Non-Bully, 1 = Bully)
============================================================
"""

# ── Standard library ─────────────────────────────────────────
import os
import time

# ── Third-party ───────────────────────────────────────────────
import joblib
import malaya
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

# ════════════════════════════════════════════════════════════
# CONFIGURATION  —  paths must match those used in training
# ════════════════════════════════════════════════════════════
VAL_CSV    = "E:/Research/Cyberbully Repository/MalayCyberBully-Detection/Dataset/FineTuning Purpose/Full Set/val.csv"
MODEL_DIR  = "E:/Research/Cyberbully Repository/MYBully-Application/models/XGBoost"
OUTPUT_DIR = MODEL_DIR           # predictions saved alongside the artefacts
MODEL_NAME = "mesolitica/roberta-base-bahasa-cased"
MAX_LENGTH = 128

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
# TEXT PROCESSING  (same as training)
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
# LOAD SAVED ARTEFACTS
# ════════════════════════════════════════════════════════════

def load_artefacts(model_dir: str):
    """Load the trained XGBoost model + preprocessors from disk."""
    print(f"\nLoading artefacts from: {model_dir}")
    clf      = joblib.load(os.path.join(model_dir, "cyber_model_xgboost.pkl"))
    scaler   = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    hate_enc = joblib.load(os.path.join(model_dir, "hate_encoder.pkl"))
    emo_enc  = joblib.load(os.path.join(model_dir, "emo_encoder.pkl"))
    sent_enc = joblib.load(os.path.join(model_dir, "sent_encoder.pkl"))
    print("  ✓ All artefacts loaded.")
    return clf, scaler, hate_enc, emo_enc, sent_enc

# ════════════════════════════════════════════════════════════
# FEATURE EXTRACTION  (same as training)
# ════════════════════════════════════════════════════════════

def extract_features(df, hate_enc, emo_enc, sent_enc) -> np.ndarray:
    """Concatenate BERT embeddings with one-hot auxiliary features."""
    print(f"  Extracting BERT embeddings for {len(df)} samples …")
    bert_feats = np.stack([get_bert_embedding(t) for t in df["Tweet"]])
    hate_feats = hate_enc.transform(df[["Hate"]])
    emo_feats  = emo_enc.transform(df[["Emotion"]])
    sent_feats = sent_enc.transform(df[["Sentiment"]])
    return np.hstack([bert_feats, hate_feats, emo_feats, sent_feats])

# ════════════════════════════════════════════════════════════
# PREDICTION PIPELINE
# ════════════════════════════════════════════════════════════

def predict_and_save(val_csv: str, model_dir: str, output_dir: str):
    """
    1. Load val.csv
    2. Normalise tweets
    3. Extract features (BERT + one-hot)
    4. Scale + predict with XGBoost
    5. Append 'Predicted_Cyberbully' column and save CSV
    """

    # --- Load data ---
    print("\nLoading validation CSV …")
    val_df = pd.read_csv(val_csv)
    print(f"  Rows: {len(val_df)}  |  Columns: {list(val_df.columns)}")

    # --- Normalise tweet text ---
    print("\nNormalising tweet text …")
    val_df["Tweet"] = val_df["Tweet"].apply(normalise_text)

    # --- Load artefacts ---
    clf, scaler, hate_enc, emo_enc, sent_enc = load_artefacts(model_dir)

    # --- Feature extraction ---
    print("\nExtracting features …")
    X_val = extract_features(val_df, hate_enc, emo_enc, sent_enc)

    # --- Scale ---
    print("Applying StandardScaler …")
    X_val = scaler.transform(X_val)

    # --- Predict ---
    print("Running XGBoost inference …")
    y_pred = clf.predict(X_val)

    # --- Append predictions ---
    # Keep a clean copy of the original val_df (before text normalisation changes)
    # by re-reading and only adding the prediction column.
    print("\nAppending 'Predicted_Cyberbully' to original val.csv columns …")
    original_df = pd.read_csv(val_csv)
    original_df["Predicted_Cyberbully"] = y_pred

    # --- Save ---
    out_path = os.path.join(output_dir, "val_with_predictions.csv")
    original_df.to_csv(out_path, index=False)
    print(f"\n  ✓ Saved: {out_path}")
    print(f"    Columns: {list(original_df.columns)}")

    # --- Quick summary ---
    print("\n" + "=" * 60)
    print("PREDICTION SUMMARY")
    print("=" * 60)
    counts = original_df["Predicted_Cyberbully"].value_counts().sort_index()
    label_names = {0: "Non-Bully (0)", 1: "Bully (1)"}
    for label, count in counts.items():
        name = label_names.get(label, str(label))
        print(f"  {name}: {count}  ({count / len(original_df) * 100:.1f}%)")
    print("=" * 60)

    return original_df

# ════════════════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    t0     = time.time()
    result = predict_and_save(VAL_CSV, MODEL_DIR, OUTPUT_DIR)
    elapsed = time.time() - t0
    print(f"\nTotal runtime: {elapsed / 60:.1f} min ({elapsed:.1f} s)")
