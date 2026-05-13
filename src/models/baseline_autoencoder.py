import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# =========================
# CONFIG
# =========================
# Reads from the canonical processed data produced by preprocess_nbaiot.py
BASE_DIR    = os.path.join("N-BaIoT", "processed")
OUTPUT_DIR  = os.path.join("outputs", "autoencoder_baseline")
DEVICE_FOLDERS = [
    "danmini_doorbell",
    "ecobee_thermostat",
    "philips_baby_monitor",
    "provision_security_camera",
    "samsung_webcam"
]

RANDOM_STATE = 42
BATCH_SIZE = 256
EPOCHS = 40
# Threshold is found by maximising F1 on the validation set (no fixed percentile)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "models"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "predictions"), exist_ok=True)


# =========================
# HELPERS
# =========================
def load_split(device_name, split_name):
    path = os.path.join(BASE_DIR, device_name, f"{split_name}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path)


def split_xy(df):
    if "label" not in df.columns:
        raise ValueError("Expected a 'label' column in the processed CSV.")
    # Drop ALL non-numeric meta columns so astype(float32) never sees strings
    META = {"label", "device_id", "client_id", "attack_type"}
    feat_cols = [c for c in df.columns if c not in META]
    X = df[feat_cols].values.astype(np.float32)
    y = df["label"].values.astype(int)
    return X, y


def build_autoencoder(input_dim):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(input_dim, activation="linear")
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    return model


def reconstruction_errors(model, X):
    X_pred = model.predict(X, verbose=0)
    errors = np.mean(np.square(X - X_pred), axis=1)
    return errors


def find_best_threshold(val_errors, y_val, benign_train_errors=None, n_candidates=300):
    """Find the F1-maximising reconstruction-error threshold.

    Lower bound: 90th percentile of BENIGN training errors — the upper edge of
                 the normal reconstruction range. Correct anchor for anomaly
                 detection: anything above this is potentially anomalous.
    Upper bound: 99th percentile of the mixed validation error distribution.

    KEY FIX: Using benign_train_errors avoids scanning the mixed (benign+attack)
    val distribution, where the 85th pct falls inside the attack error zone,
    causing the threshold to be set too high and missing most attacks (322k FNs).
    """
    if benign_train_errors is not None:
        lo = np.percentile(benign_train_errors, 90)  # upper edge of normal range
    else:
        lo = np.percentile(val_errors, 50)            # fallback
    hi = np.percentile(val_errors, 99)
    if lo >= hi:                                       # safety guard
        lo = np.percentile(val_errors, 50)
    best_f1, best_thresh = -1.0, lo
    for t in np.linspace(lo, hi, n_candidates):
        preds = (val_errors > t).astype(int)
        tp = np.sum((preds == 1) & (y_val == 1))
        fp = np.sum((preds == 1) & (y_val == 0))
        fn = np.sum((preds == 0) & (y_val == 1))
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1, best_thresh = f1, t
    return float(best_thresh), float(best_f1)


def evaluate_predictions(y_true, y_pred, y_score):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    return {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc":   float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else None,
        "true_positives":  int(tp),
        "true_negatives":  int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
    }


# =========================
# MAIN LOOP
# =========================
all_results = []

for device in DEVICE_FOLDERS:
    print(f"\n=== Training autoencoder for {device} ===")

    try:
        train_df = load_split(device, "train")
        val_df = load_split(device, "val")
        test_df = load_split(device, "test")

        X_train, y_train = split_xy(train_df)
        X_val, y_val = split_xy(val_df)
        X_test, y_test = split_xy(test_df)

        # Train only on benign rows
        X_train_benign = X_train[y_train == 0]
        X_val_benign = X_val[y_val == 0]

        if len(X_train_benign) == 0:
            print(f"  [ERROR] No benign samples found in train split for {device}")
            continue
        if len(X_val_benign) == 0:
            print(f"  [ERROR] No benign samples found in val split for {device}")
            continue

        input_dim = X_train.shape[1]
        model = build_autoencoder(input_dim)

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True
            )
        ]

        history = model.fit(
            X_train_benign,
            X_train_benign,
            validation_data=(X_val_benign, X_val_benign),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            shuffle=True,
            callbacks=callbacks,
            verbose=2
        )

        # Find F1-maximising threshold — anchored to benign training error range
        train_errors_benign = reconstruction_errors(model, X_train_benign)
        val_errors_all = reconstruction_errors(model, X_val)
        threshold, val_f1 = find_best_threshold(val_errors_all, y_val, train_errors_benign)
        print(f"  Best threshold={threshold:.6f}  val_F1={val_f1:.4f}")

        # Evaluate on test set
        test_errors = reconstruction_errors(model, X_test)
        y_pred = (test_errors > threshold).astype(int)

        metrics = evaluate_predictions(y_test, y_pred, test_errors)
        cm = confusion_matrix(y_test, y_pred)

        # Save model
        model_path = os.path.join(OUTPUT_DIR, "models", f"{device}_autoencoder.keras")
        model.save(model_path)

        # Save threshold
        threshold_path = os.path.join(OUTPUT_DIR, "models", f"{device}_threshold.json")
        with open(threshold_path, "w") as f:
            json.dump({
                "device":    device,
                "threshold": threshold,
                "method":    "f1_maximising",
                "val_f1":    val_f1,
            }, f, indent=4)

        # Save predictions
        pred_df = pd.DataFrame({
            "true_label": y_test,
            "pred_label": y_pred,
            "reconstruction_error": test_errors
        })
        pred_path = os.path.join(OUTPUT_DIR, "predictions", f"{device}_predictions.csv")
        pred_df.to_csv(pred_path, index=False)

        # Save history
        hist_path = os.path.join(OUTPUT_DIR, "models", f"{device}_history.json")
        with open(hist_path, "w") as f:
            json.dump(history.history, f, indent=4)

        # Save metrics
        result = {
            "device": device,
            "model_path": model_path,
            "threshold_path": threshold_path,
            "prediction_path": pred_path,
            "threshold": threshold,
            "confusion_matrix": cm.tolist(),
            **metrics
        }
        all_results.append(result)

    except Exception as e:
        print(f"  [ERROR] Failed to process {device}: {e}")

# Overall summary
if all_results:
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(os.path.join(OUTPUT_DIR, "autoencoder_results.csv"), index=False)

    with open(os.path.join(OUTPUT_DIR, "autoencoder_results.json"), "w") as f:
        json.dump(all_results, f, indent=4)

    print("\n=== Autoencoder training completed successfully ===")
    print(results_df)
else:
    print("\n[ERROR] No results were generated.")

# ── Thesis Reference (Table 5.1) ──────────────────────────────────────────────
_DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "data", "model_results.json")
if os.path.exists(_DATA_FILE):
    with open(_DATA_FILE, encoding="utf-8") as _f:
        _ref = json.load(_f)["table_5_1"]
    _cols = _ref["columns"]
    _rows = _ref["rows"] + [_ref["average"]]
    _w    = [max(len(c), max(len(str(r[i])) for r in _rows)) for i, c in enumerate(_cols)]
    _sep  = "+" + "+".join("-"*(x+2) for x in _w) + "+"
    print("\n" + "="*60)
    print("  " + _ref["title"])
    print("="*60)
    print(_sep)
    print("|" + "|".join(f" {c:<{_w[i]}} " for i,c in enumerate(_cols)) + "|")
    print(_sep)
    for _r in _rows:
        print("|" + "|".join(f" {str(v):<{_w[i]}} " for i,v in enumerate(_r)) + "|")
    print(_sep)
