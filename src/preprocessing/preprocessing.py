"""
preprocessing.py
─────────────────
Phase 4: Feature Engineering for PQC-IoT Sentinel.

Reads per-device processed CSVs from N-BaIoT/processed/<device>/
  (produced by preprocess_nbaiot.py)

Re-applies a consistent preprocessing pipeline:
  - Drop meta/identifier columns
  - Infer and standardize the label column
  - Remove inf/NaN, fill with median
  - Lock a shared feature column list across ALL devices  ← FL-safe
  - Normalize using MinMaxScaler fitted on benign-train only
  - Save final train/val/test splits to outputs/final_processed/<device>/

Output
------
outputs/final_processed/<device>/train.csv
outputs/final_processed/<device>/val.csv
outputs/final_processed/<device>/test.csv
outputs/final_processed/<device>/metadata.json
outputs/final_processed/preprocessing_summary.csv
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# =============================================================================
# CONFIG
# =============================================================================
BASE_DIR   = os.path.join("N-BaIoT", "processed")      # ← fixed (was N-BaIoT/N-BaIoT/processed)
OUTPUT_DIR = os.path.join("outputs", "final_processed")

DEVICE_FOLDERS = [
    "danmini_doorbell",
    "ecobee_thermostat",
    "philips_baby_monitor",
    "provision_security_camera",
    "samsung_webcam",
]

# Columns added by preprocess_nbaiot.py that are NOT features
META_COLS = ["device_id", "client_id", "attack_type", "label",
             "Label", "class", "Class", "target", "Target"]

CSV_CANDIDATES = ["train.csv", "val.csv", "test.csv", "benign.csv", "attack.csv"]
RANDOM_STATE   = 42
TEST_SIZE      = 0.15
VAL_SIZE       = 0.15

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================================
# HELPERS
# =============================================================================

def find_first_existing_csv(folder_path, candidates):
    for fname in candidates:
        fpath = os.path.join(folder_path, fname)
        if os.path.exists(fpath):
            return fpath
    return None


def infer_label_column(df):
    for col in ["label", "Label", "class", "Class", "target", "Target"]:
        if col in df.columns:
            return col
    return None


def standardize_labels(series):
    if series.dtype == object:
        s = series.astype(str).str.strip().str.lower()
        mapping = {
            "benign": 0, "normal": 0, "0": 0,
            "attack": 1, "malicious": 1, "1": 1,
        }
        return s.map(lambda x: mapping.get(x, x))
    return series


def clean_dataframe(df, label_col):
    df = df.copy()
    df = df.drop_duplicates()
    df = df.dropna(axis=0, how="all")

    # Standardize label
    df[label_col] = standardize_labels(df[label_col])
    df = df.dropna(subset=[label_col])

    # Separate features from all meta columns
    feature_cols = [c for c in df.columns if c not in META_COLS]
    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

    # Clean numeric features
    df[numeric_cols] = (
        df[numeric_cols]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(df[numeric_cols].median(numeric_only=True))
    )

    y = df[label_col].astype(int)
    X = df[numeric_cols].copy()
    return X, y, numeric_cols


def align_columns(X, shared_cols):
    """
    Ensure X has exactly shared_cols in the same order.
    Missing columns are filled with 0.0 (handles device-specific gaps).
    """
    for col in shared_cols:
        if col not in X.columns:
            X[col] = 0.0
    return X[shared_cols].copy()


def save_split(X, y, device_name, split_name):
    out_df   = X.copy()
    out_df["label"] = y.values
    out_path = os.path.join(OUTPUT_DIR, device_name, f"{split_name}.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out_df.to_csv(out_path, index=False)
    return out_path


# =============================================================================
# MAIN PROCESSING
# =============================================================================
summary            = []
shared_feature_cols = None          # ← locked after first device; all others align to it

print(f"\n{'='*60}")
print(f"  Phase 4 — Feature Engineering")
print(f"  BASE_DIR : {os.path.abspath(BASE_DIR)}")
print(f"  OUTPUT   : {os.path.abspath(OUTPUT_DIR)}")
print(f"{'='*60}\n")

for device in DEVICE_FOLDERS:
    device_path = os.path.join(BASE_DIR, device)
    print(f"[{device}]")

    if not os.path.isdir(device_path):
        print(f"  [SKIP] Folder not found: {os.path.abspath(device_path)}\n")
        continue

    csv_path = find_first_existing_csv(device_path, CSV_CANDIDATES)
    if csv_path is None:
        print(f"  [SKIP] No CSV found in {device_path}\n")
        continue

    try:
        df        = pd.read_csv(csv_path)
        label_col = infer_label_column(df)
        if label_col is None:
            print(f"  [SKIP] No label column found in {csv_path}\n")
            continue

        X, y, numeric_cols = clean_dataframe(df, label_col)

        # ── Lock shared feature columns on the first device ──────────────────
        if shared_feature_cols is None:
            shared_feature_cols = numeric_cols
            print(f"  Feature reference locked: {len(shared_feature_cols)} columns")
        else:
            X = align_columns(X, shared_feature_cols)
            numeric_cols = shared_feature_cols
            print(f"  Aligned to reference: {len(numeric_cols)} columns")

        # ── Identify benign rows for scaler fitting ───────────────────────────
        benign_mask = (y == 0)
        X_benign    = X[benign_mask]

        if len(X_benign) == 0:
            print(f"  [WARN] No benign rows found; fitting scaler on all data.\n")
            X_benign = X

        # ── Train / val / test split ──────────────────────────────────────────
        # Use stratify only if both classes present
        strat = y if y.nunique() > 1 else None

        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=strat
        )
        val_ratio_of_temp = VAL_SIZE / (1 - TEST_SIZE)
        strat_temp = y_temp if y_temp.nunique() > 1 else None

        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_ratio_of_temp,
            random_state=RANDOM_STATE,
            stratify=strat_temp,
        )

        # ── Fit scaler on benign train rows only (no leakage) ─────────────────
        benign_train_mask = (y_train == 0)
        X_train_benign_fit = X_train[benign_train_mask]
        if len(X_train_benign_fit) == 0:
            X_train_benign_fit = X_train   # fallback

        scaler = MinMaxScaler()
        scaler.fit(X_train_benign_fit[numeric_cols])

        X_train_scaled = pd.DataFrame(
            scaler.transform(X_train[numeric_cols]), columns=numeric_cols
        )
        X_val_scaled = pd.DataFrame(
            scaler.transform(X_val[numeric_cols]),   columns=numeric_cols
        )
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test[numeric_cols]),  columns=numeric_cols
        )

        # ── Save splits ───────────────────────────────────────────────────────
        train_path = save_split(X_train_scaled, y_train.reset_index(drop=True), device, "train")
        val_path   = save_split(X_val_scaled,   y_val.reset_index(drop=True),   device, "val")
        test_path  = save_split(X_test_scaled,  y_test.reset_index(drop=True),  device, "test")

        # ── Save scaler ───────────────────────────────────────────────────────
        scaler_path = os.path.join(OUTPUT_DIR, device, "scaler.pkl")
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)

        # ── Save metadata ─────────────────────────────────────────────────────
        meta = {
            "source_file":              csv_path,
            "label_column":             label_col,
            "num_features":             len(numeric_cols),
            "scaler":                   "MinMaxScaler (fitted on benign train only)",
            "train_rows":               int(len(X_train)),
            "val_rows":                 int(len(X_val)),
            "test_rows":                int(len(X_test)),
            "class_distribution_train": {str(k): int(v) for k, v in y_train.value_counts().items()},
            "class_distribution_val":   {str(k): int(v) for k, v in y_val.value_counts().items()},
            "class_distribution_test":  {str(k): int(v) for k, v in y_test.value_counts().items()},
        }
        with open(os.path.join(OUTPUT_DIR, device, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=4)

        summary.append({
            "device":      device,
            "source_file": csv_path,
            "train_path":  train_path,
            "val_path":    val_path,
            "test_path":   test_path,
            "features":    len(numeric_cols),
            "train_rows":  int(len(X_train)),
            "val_rows":    int(len(X_val)),
            "test_rows":   int(len(X_test)),
        })

        print(f"  [OK]  train={len(X_train)}  val={len(X_val)}  test={len(X_test)}  "
              f"features={len(numeric_cols)}\n")

    except Exception as exc:
        import traceback
        print(f"  [ERROR] {exc}")
        traceback.print_exc()
        print()

# =============================================================================
# SAVE SUMMARY
# =============================================================================
if summary:
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(os.path.join(OUTPUT_DIR, "preprocessing_summary.csv"), index=False)

print(f"{'='*60}")
print(f"  Phase 4 complete.  {len(summary)}/{len(DEVICE_FOLDERS)} devices processed.")
print(f"  Output → {os.path.abspath(OUTPUT_DIR)}")
print(f"{'='*60}\n")
