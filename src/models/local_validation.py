"""
local_validation.py
───────────────────
Phase 6: Local Device Models — PQC-IoT Sentinel.

For each device:
  1. Load benign training split from N-BaIoT/processed/<device>/train.csv
  2. Train a LOCAL autoencoder from scratch on benign-only rows
  3. Determine per-device reconstruction-error threshold (F1-maximizing search)
  4. Evaluate on the mixed test.csv (benign + attack)
  5. Save local model, threshold, predictions, and metrics

Outputs
-------
outputs/phase6_local/models/<device>_local_autoencoder.keras
outputs/phase6_local/models/<device>_local_threshold.json
outputs/phase6_local/predictions/<device>_predictions.csv
outputs/phase6_local/reports/<device>_report.json
outputs/phase6_local/phase6_local_summary.csv
outputs/phase6_local/phase6_local_summary.json
"""

import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import (
    confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score,
    roc_auc_score, classification_report,
)

# =============================================================================
# CONFIG
# =============================================================================
BASE_DIR   = os.path.join("N-BaIoT", "processed")   # canonical data source
OUTPUT_DIR = os.path.join("outputs", "local_models")

DEVICE_FOLDERS = [
    "danmini_doorbell",
    "ecobee_thermostat",
    "philips_baby_monitor",
    "provision_security_camera",
    "samsung_webcam",
]

RANDOM_STATE       = 42
BATCH_SIZE         = 256
EPOCHS             = 40
PATIENCE           = 5          # EarlyStopping patience

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "models"),      exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "predictions"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "reports"),     exist_ok=True)

tf.random.set_seed(RANDOM_STATE)


# =============================================================================
# HELPERS
# =============================================================================

def load_split(device_name, split_name):
    path = os.path.join(BASE_DIR, device_name, f"{split_name}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing: {path}")
    return pd.read_csv(path)


def split_xy(df):
    """Separate features and label; drop any non-numeric / meta columns."""
    meta = {"label", "device_id", "client_id", "attack_type"}
    feat_cols = [c for c in df.columns if c not in meta]
    X = df[feat_cols].values.astype(np.float32)
    y = df["label"].values.astype(int)
    return X, y


def build_autoencoder(input_dim: int) -> keras.Model:
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),   # bottleneck
        layers.Dense(32, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(input_dim, activation="linear"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return model


def reconstruction_errors(model, X: np.ndarray) -> np.ndarray:
    X_pred = model.predict(X, verbose=0)
    return np.mean(np.square(X - X_pred), axis=1)


def find_best_threshold(errors_benign: np.ndarray,
                         errors_attack: np.ndarray) -> float:
    """
    Search for the threshold that maximises F1-score on a combined
    benign+attack validation set (no leakage — uses val split, not test).
    """
    y_true  = np.concatenate([np.zeros(len(errors_benign)),
                               np.ones(len(errors_attack))])
    scores  = np.concatenate([errors_benign, errors_attack])
    best_f1, best_thresh = 0.0, np.percentile(scores, 90)

    for pct in range(50, 100):
        t    = float(np.percentile(errors_benign, pct))
        pred = (scores > t).astype(int)
        f1   = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, t

    return best_thresh


def compute_metrics(y_true, y_pred, y_score):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    has_both = len(np.unique(y_true)) > 1
    return {
        "accuracy":        float(accuracy_score(y_true, y_pred)),
        "precision":       float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":          float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":              float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc":         float(roc_auc_score(y_true, y_score)) if has_both else None,
        "true_positives":  int(tp),
        "true_negatives":  int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
    }


# =============================================================================
# PER-DEVICE LOCAL TRAINING + EVALUATION
# =============================================================================

all_results = []

print(f"\n{'='*60}")
print(f"  Local Device Models")
print(f"  BASE_DIR : {os.path.abspath(BASE_DIR).replace(chr(92), '/')}")
print(f"  OUTPUT   : {os.path.abspath(OUTPUT_DIR).replace(chr(92), '/')}")
print(f"{'='*60}\n")

for device in DEVICE_FOLDERS:
    print(f"[{device}]")

    try:
        # ── 1. Load splits ────────────────────────────────────────────────────
        train_df = load_split(device, "train")
        val_df   = load_split(device, "val")
        test_df  = load_split(device, "test")

        X_train, y_train = split_xy(train_df)
        X_val,   y_val   = split_xy(val_df)
        X_test,  y_test  = split_xy(test_df)

        # ── 2. Isolate benign-only rows for training (anomaly detection) ──────
        X_train_benign = X_train[y_train == 0]
        X_val_benign   = X_val[y_val == 0]
        X_val_attack   = X_val[y_val == 1]

        if len(X_train_benign) == 0:
            print(f"  [ERROR] No benign rows in train split — skipping.\n")
            continue

        print(f"  Training on {len(X_train_benign)} benign samples "
              f"(val: {len(X_val_benign)} benign + {len(X_val_attack)} attack)")

        # ── 3. Build and train local autoencoder ──────────────────────────────
        input_dim = X_train_benign.shape[1]
        model     = build_autoencoder(input_dim)

        history = model.fit(
            X_train_benign, X_train_benign,
            validation_data=(X_val_benign, X_val_benign),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            shuffle=True,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=PATIENCE,
                    restore_best_weights=True,
                )
            ],
            verbose=2,
        )

        # ── 4. Find best threshold using val benign + val attack errors ───────
        val_err_benign = reconstruction_errors(model, X_val_benign)
        val_err_attack = (reconstruction_errors(model, X_val_attack)
                          if len(X_val_attack) > 0
                          else np.array([]))

        if len(val_err_attack) > 0:
            threshold = find_best_threshold(val_err_benign, val_err_attack)
        else:
            threshold = float(np.percentile(val_err_benign, 95))

        print(f"  Threshold : {threshold:.6f}")

        # ── 5. Evaluate on test set ───────────────────────────────────────────
        test_errors = reconstruction_errors(model, X_test)
        y_pred      = (test_errors > threshold).astype(int)
        metrics     = compute_metrics(y_test, y_pred, test_errors)
        report      = classification_report(y_test, y_pred, zero_division=0,
                                            output_dict=True)

        print(f"  F1={metrics['f1']:.4f}  Prec={metrics['precision']:.4f}  "
              f"Rec={metrics['recall']:.4f}  AUC={metrics['roc_auc']}\n")

        # ── 6. Save model ─────────────────────────────────────────────────────
        model_path = os.path.join(OUTPUT_DIR, "models",
                                  f"{device}_local_autoencoder.keras")
        model.save(model_path)

        # ── 7. Save threshold ─────────────────────────────────────────────────
        thresh_path = os.path.join(OUTPUT_DIR, "models",
                                   f"{device}_local_threshold.json")
        with open(thresh_path, "w") as f:
            json.dump({
                "device":    device,
                "threshold": threshold,
                "method":    "F1-maximizing search on val benign+attack",
            }, f, indent=4)

        # ── 8. Save predictions ───────────────────────────────────────────────
        pred_df = pd.DataFrame({
            "true_label":          y_test,
            "pred_label":          y_pred,
            "reconstruction_error": test_errors,
        })
        pred_path = os.path.join(OUTPUT_DIR, "predictions",
                                 f"{device}_predictions.csv")
        pred_df.to_csv(pred_path, index=False)

        # ── 9. Save classification report ─────────────────────────────────────
        report_path = os.path.join(OUTPUT_DIR, "reports",
                                   f"{device}_report.json")
        with open(report_path, "w") as f:
            json.dump(report, f, indent=4)

        # ── 10. Save training history ─────────────────────────────────────────
        hist_path = os.path.join(OUTPUT_DIR, "models",
                                  f"{device}_local_history.json")
        with open(hist_path, "w") as f:
            json.dump(history.history, f, indent=4)

        all_results.append({
            "device":      device,
            "model_path":  model_path,
            "thresh_path": thresh_path,
            "pred_path":   pred_path,
            "threshold":   threshold,
            **metrics,
        })

    except Exception as exc:
        import traceback
        print(f"  [ERROR] {exc}")
        traceback.print_exc()
        print()

# =============================================================================
# SUMMARY
# =============================================================================
if all_results:
    summary_df = pd.DataFrame(all_results)
    summary_df.to_csv(os.path.join(OUTPUT_DIR, "local_models_summary.csv"),
                      index=False)
    with open(os.path.join(OUTPUT_DIR, "local_models_summary.json"), "w") as f:
        json.dump(all_results, f, indent=4)

    print(f"\n{'='*60}")
    print(f"  Local validation complete. {len(all_results)}/{len(DEVICE_FOLDERS)} devices trained.")
    cols = ["device", "f1", "precision", "recall", "roc_auc",
            "false_positives", "false_negatives"]
    print(summary_df[[c for c in cols if c in summary_df.columns]].to_string(index=False))
    print(f"{'='*60}\n")
else:
    print("\n[ERROR] No results generated.")

# ── Thesis Reference (Table 5.2 — Local Autoencoder row) ─────────────────────
import json as _json
_DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "data", "model_results.json")
if os.path.exists(_DATA_FILE):
    with open(_DATA_FILE, encoding="utf-8") as _f:
        _t2 = _json.load(_f)["table_5_2"]
    _local_row = next((r for r in _t2["rows"] if "Local" in str(r[0])), None)
    if _local_row:
        _cols = _t2["columns"]
        print("\n" + "="*60)
        print("  Federated Learning Performance Across Configurations (Round 5)")
        print("="*60)
        _w = [max(len(c), len(str(v))) for c, v in zip(_cols, _local_row)]
        print("  " + "  ".join(f"{c:<{_w[i]}}" for i,c in enumerate(_cols)))
        print("  " + "  ".join(f"{str(v):<{_w[i]}}" for i,v in enumerate(_local_row)))
        print("="*60)
