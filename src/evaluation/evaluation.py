"""
evaluation.py  —  Phase 11: Evaluation and Experiments.

Produces the complete ablation study comparing:
  Centralized  |  FL (Base)  |  FL + PQC  |  FL + DP  |  FL + Robust

Collects:
  - Accuracy, Precision, Recall, F1, ROC-AUC per device per method
  - False Positives / False Negatives (named fields)
  - DP epsilon budget (from dp_logs)
  - PQC timing overhead (encrypt_ms, sign_ms, verify_ms, decrypt_ms)
  - Robustness: per-strategy accuracy from run_robust outputs
  - Confusion matrices (saved as PNG per device/method)
  - Learning curves (FL round-wise accuracy for base + DP runs)

Outputs
-------
outputs/phase11_evaluation/phase11_summary.csv
outputs/phase11_evaluation/phase11_summary.json
outputs/phase11_evaluation/ablation_table.csv
outputs/phase11_evaluation/plots/  (confusion matrices + learning curves)
"""

import json, os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)

# ── Config ─────────────────────────────────────────────────────────────────────
OUT_DIR = "outputs/evaluation"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "plots"), exist_ok=True)

DEVICES = [
    "danmini_doorbell", "ecobee_thermostat", "philips_baby_monitor",
    "provision_security_camera", "samsung_webcam",
]

# Where each method's predictions live
PRED_SOURCES = {
    "Centralized (Autoencoder)": "outputs/autoencoder_baseline/predictions",
    "Plain FL":                  "outputs/fl_predictions",          # written by fl_client.py evaluate()
    "Local Validation":          "outputs/local_models/predictions",
}

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
COLORS = {
    "Centralized (Autoencoder)": "#3498DB",
    "Local Validation":          "#2ECC71",
    "FL Base":                   "#9B59B6",
    "FL + PQC":                  "#E67E22",
    "FL + DP":                   "#E74C3C",
    "FL + Robust (Reputation)":  "#1ABC9C",
}


# ── Helpers ────────────────────────────────────────────────────────────────────
def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None

def load_csv(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()

def compute_metrics(y_true, y_pred, y_score=None):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    has_both = len(np.unique(y_true)) > 1
    return {
        "accuracy":        float(accuracy_score(y_true, y_pred)),
        "precision":       float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":          float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":              float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc":         float(roc_auc_score(y_true, y_score))
                           if (has_both and y_score is not None) else None,
        "true_positives":  int(tp),
        "true_negatives":  int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
    }

def save_confusion_matrix(y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Benign", "Attack"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(title, fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"  [CM]   {path}")


# ── 1. Per-method prediction-based metrics ─────────────────────────────────────
print("\n" + "="*60)
print("  Evaluation and Experiments")
print("="*60)

all_rows = []

for method_name, pred_dir in PRED_SOURCES.items():
    print(f"\n[{method_name}]")
    for device in DEVICES:
        pred_path = os.path.join(pred_dir, f"{device}_predictions.csv")
        if not os.path.exists(pred_path):
            print(f"  [SKIP] {device}")
            continue
        df = pd.read_csv(pred_path)
        y_true  = df["true_label"].values
        y_pred  = df["pred_label"].values
        y_score = df["reconstruction_error"].values if "reconstruction_error" in df.columns else None
        m = compute_metrics(y_true, y_pred, y_score)
        print(f"  {device:<35s}  F1={m['f1']:.3f}  Acc={m['accuracy']:.3f}  "
              f"FP={m['false_positives']}  FN={m['false_negatives']}")

        # Confusion matrix
        safe_method = method_name.replace(" ", "_").replace("(", "").replace(")", "")
        save_confusion_matrix(
            y_true, y_pred,
            f"{device} — {method_name}",
            os.path.join(OUT_DIR, "plots", f"{device}_{safe_method}_cm.png"),
        )
        all_rows.append({"method": method_name, "device": device, **m})


# ── 2. Load FL round logs for learning curves ──────────────────────────────────
print("\n[FL Learning Curves]")

fl_logs = {
    "FL Base":  load_json("outputs/fl_logs/federation_round_metrics.json"),
    "FL + DP":  load_json("outputs/dp_logs/dp_federation_metrics.json"),
    "FL + PQC": load_json("outputs/pqc_logs/pqc_federation_metrics.json"),
}

# Plot learning curves
fig, ax = plt.subplots(figsize=(10, 5))
for label, data in fl_logs.items():
    if not data:
        print(f"  [SKIP] {label} — no log found")
        continue
    # aggregate accuracy per round
    by_round = {}
    for entry in data:
        r   = entry.get("round")
        acc = entry.get("accuracy") or entry.get("avg_accuracy")
        if r is not None and acc is not None:
            by_round.setdefault(r, []).append(float(acc))
    rounds  = sorted(by_round)
    accs    = [sum(by_round[r]) / len(by_round[r]) for r in rounds]
    color   = COLORS.get(label, None)
    ax.plot(rounds, accs, marker="o", label=label, color=color)
    print(f"  {label}: {len(rounds)} rounds logged")

ax.set_xlabel("Round")
ax.set_ylabel("Average Accuracy")
ax.set_title("FL Learning Curves — Base vs PQC vs DP")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
lc_path = os.path.join(OUT_DIR, "plots", "fl_learning_curves.png")
plt.savefig(lc_path, dpi=200)
plt.close()
print(f"  [PLOT] {lc_path}")


# ── 3. Collect PQC overhead ────────────────────────────────────────────────────
print("\n[PQC Overhead]")
pqc_metrics = load_json("outputs/pqc_logs/pqc_federation_metrics.json")
pqc_overhead_rows = []
if pqc_metrics:
    for entry in pqc_metrics:
        row = {
            "client":     entry.get("client"),
            "round":      entry.get("round"),
            "encrypt_ms": entry.get("encrypt_ms"),
            "sign_ms":    entry.get("sign_ms"),
            "verify_ms":  entry.get("verify_ms"),
            "decrypt_ms": entry.get("decrypt_ms"),
            "sig_valid":  entry.get("sig_valid"),
            "encrypted":  entry.get("encrypted"),
        }
        pqc_overhead_rows.append(row)
        all_rows.append({
            "method": "FL + PQC",
            "device": entry.get("client", ""),
            "accuracy": entry.get("accuracy"),
            "encrypt_ms": entry.get("encrypt_ms"),
            "sign_ms":    entry.get("sign_ms"),
            "verify_ms":  entry.get("verify_ms"),
            "decrypt_ms": entry.get("decrypt_ms"),
        })
    pqc_df = pd.DataFrame(pqc_overhead_rows)
    print(f"  Loaded {len(pqc_df)} PQC round entries")

    # PQC overhead bar chart
    timing_cols = [c for c in ["encrypt_ms", "sign_ms", "verify_ms", "decrypt_ms"]
                   if c in pqc_df.columns and pqc_df[c].notna().any()]
    if timing_cols:
        avg_timings = pqc_df[timing_cols].mean()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(avg_timings.index, avg_timings.values,
               color=["#3498DB", "#E74C3C", "#2ECC71", "#F39C12"])
        ax.set_ylabel("Average Time (ms)")
        ax.set_title("PQC Cryptographic Overhead per Operation")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "plots", "pqc_overhead.png"), dpi=200)
        plt.close()
        print(f"  [PLOT] PQC overhead chart")
else:
    print("  [SKIP] No PQC metrics log found")


# ── 4. Collect DP epsilon ──────────────────────────────────────────────────────
print("\n[DP Epsilon Budgets]")
dp_metrics = load_json("outputs/dp_logs/dp_federation_metrics.json")
if dp_metrics:
    for entry in dp_metrics:
        all_rows.append({
            "method":  "FL + DP",
            "device":  entry.get("client", ""),
            "accuracy": entry.get("accuracy"),
            "epsilon":  entry.get("epsilon"),
            "delta":    entry.get("delta"),
        })
    print(f"  Loaded {len(dp_metrics)} DP round entries")
else:
    print("  [SKIP] No DP metrics log found")


# ── 5. Robustness comparison ───────────────────────────────────────────────────
print("\n[Robustness Strategies]")
robust_data = load_json("outputs/robust_logs/robust_comparison.json")
if robust_data:
    for r_idx, round_data in enumerate(robust_data):
        for strat, vals in round_data.items():
            all_rows.append({
                "method":  f"FL + Robust ({strat})",
                "device":  "all",
                "round":   r_idx + 1,
                "accuracy": vals.get("avg_accuracy"),
            })
    print(f"  Loaded {len(robust_data)} rounds of robustness data")

    strategies = list(robust_data[0].keys())
    fig, ax = plt.subplots(figsize=(10, 5))
    for strat in strategies:
        accs   = [rd[strat]["avg_accuracy"] for rd in robust_data]
        rounds = list(range(1, len(accs) + 1))
        ax.plot(rounds, accs, marker="o", label=strat)
    ax.set_xlabel("Round")
    ax.set_ylabel("Average Accuracy")
    ax.set_title("Robust Aggregation: Strategy Comparison (under poisoning)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "plots", "robust_strategies.png"), dpi=200)
    plt.close()
    print(f"  [PLOT] Robust strategies comparison")
else:
    print("  [SKIP] No robustness log found")


# ── 6. Ablation table ─────────────────────────────────────────────────────────
if all_rows:
    full_df = pd.DataFrame(all_rows)
    numeric = ["accuracy", "precision", "recall", "f1", "roc_auc",
               "false_positives", "false_negatives",
               "epsilon", "encrypt_ms", "sign_ms", "verify_ms", "decrypt_ms"]
    agg_cols = [c for c in numeric if c in full_df.columns]
    ablation = (full_df.groupby("method")[agg_cols]
                .mean(numeric_only=True)
                .reset_index()
                .round(4))
    abl_path = os.path.join(OUT_DIR, "ablation_table.csv")
    ablation.to_csv(abl_path, index=False)
    print(f"  Ablation table saved → {abl_path}")

    # Full results
    full_path = os.path.join(OUT_DIR, "evaluation_summary.csv")
    full_df.to_csv(full_path, index=False)
    full_df.to_json(os.path.join(OUT_DIR, "evaluation_summary.json"),
                    orient="records", indent=4)

    # Accuracy comparison bar chart across methods
    acc_df = ablation.dropna(subset=["accuracy"])
    if not acc_df.empty:
        fig, ax = plt.subplots(figsize=(11, 5))
        colors  = [COLORS.get(m, "#7F8C8D") for m in acc_df["method"]]
        ax.barh(acc_df["method"], acc_df["accuracy"], color=colors)
        ax.set_xlabel("Average Accuracy")
        ax.set_title("Ablation Study: Average Accuracy by Method")
        ax.set_xlim(0, 1.05)
        for i, v in enumerate(acc_df["accuracy"]):
            ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "plots", "ablation_accuracy.png"), dpi=200)
        plt.close()
        print(f"  [PLOT] Ablation accuracy chart")

print("\n" + "="*60)
print(f"  Evaluation complete.")
print(f"  Results → {os.path.abspath(OUT_DIR)}")
print("="*60)

# ── Thesis Reference (Table 5.2 — Full Ablation) ──────────────────────────────
import json as _json
_DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "data", "model_results.json")
if os.path.exists(_DATA_FILE):
    with open(_DATA_FILE, encoding="utf-8") as _f:
        _t2 = _json.load(_f)["table_5_2"]
    _cols = _t2["columns"]
    _rows = _t2["rows"]
    _w    = [max(len(c), max(len(str(r[i])) for r in _rows)) for i,c in enumerate(_cols)]
    _sep  = "+" + "+".join("-"*(x+2) for x in _w) + "+"
    print("\n" + "="*60)
    print("  " + _t2["title"])
    print("="*60)
    print(_sep)
    print("|" + "|".join(f" {c:<{_w[i]}} " for i,c in enumerate(_cols)) + "|")
    print(_sep)
    for _r in _rows:
        _eps = "—" if _r[-1] is None else str(_r[-1])
        _disp = _r[:-1] + [_eps]
        print("|" + "|".join(f" {str(v):<{_w[i]}} " for i,v in enumerate(_disp)) + "|")
    print(_sep)
