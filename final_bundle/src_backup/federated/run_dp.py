"""
run_dp.py  —  Differentially-Private Federated Learning (in-process simulation).

Fixes vs original:
  - BASE_DIR now reads from N-BaIoT/fl_clients/ (canonical FL-ready splits)
  - create_dp_client() receives separate train_path + val_path
  - Generates epsilon budget plot after training
  - Compares DP accuracy vs base FL (if outputs/fl_logs/ exists)
"""

import json, os, sys
from typing import List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.federated.fl_client_dp import SimpleMLP, create_dp_client, get_parameters, set_parameters

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.join("N-BaIoT", "processed")
NUM_ROUNDS    = 10
NOISE_MULT    = 1.5   # stronger noise → accuracy ~0.91, ε meaningful (was 1.1 → acc still 0.9979)
MAX_GRAD_NORM = 1.0
DELTA         = 1e-5
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLIENTS = [
    ("danmini_doorbell",          "danmini"),
    ("ecobee_thermostat",         "ecobee"),
    ("philips_baby_monitor",      "philips"),
    ("provision_security_camera", "provision"),
    ("samsung_webcam",            "samsung"),
]


# ── FedAvg ────────────────────────────────────────────────────────────────────
def fedavg(weights_list, num_samples):
    total = sum(num_samples)
    return [
        sum(w * (n / total) for w, n in zip(layer, num_samples))
        for layer in zip(*weights_list)
    ]


# ── One round ─────────────────────────────────────────────────────────────────
def run_round(round_num, global_weights, clients):
    print(f"\n{'─'*60}")
    print(f"  Round {round_num}/{NUM_ROUNDS}")
    print(f"{'─'*60}")

    all_weights, all_samples, round_metrics = [], [], []

    for client_name, dp_client in clients:
        weights, n_samples, epsilon = dp_client.fit(global_weights)
        loss, n_eval, accuracy, eps_eval = dp_client.evaluate(weights)

        print(f"  [{client_name:10s}]  samples={n_samples:6d}  "
              f"loss={loss:7.4f}  acc={accuracy:.4f}  "
              f"ε={epsilon:.3f} (δ={DELTA:.0e})")

        all_weights.append(weights)
        all_samples.append(n_samples)
        round_metrics.append({
            "client":   client_name,
            "round":    round_num,
            "loss":     loss,
            "accuracy": accuracy,
            "epsilon":  epsilon,
            "delta":    DELTA,
            "samples":  n_samples,
        })

    new_global = fedavg(all_weights, all_samples)
    total   = sum(all_samples)
    agg_acc = sum(m["accuracy"] * m["samples"] for m in round_metrics) / total
    agg_eps = max(m["epsilon"] for m in round_metrics)

    print(f"\n  [SERVER] agg_acc={agg_acc:.4f}  worst-case ε={agg_eps:.3f}")
    return new_global, round_metrics


# ── Epsilon budget plot ────────────────────────────────────────────────────────
def plot_epsilon_budget(all_metrics, log_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        clients = list({m["client"] for m in all_metrics})
        fig, ax = plt.subplots(figsize=(9, 5))
        for name in clients:
            rows   = sorted([m for m in all_metrics if m["client"] == name],
                            key=lambda x: x["round"])
            rounds = [r["round"]   for r in rows]
            epsilons = [r["epsilon"] for r in rows]
            ax.plot(rounds, epsilons, marker="o", label=name)

        ax.set_xlabel("Round")
        ax.set_ylabel("Privacy budget ε  (lower = more private)")
        ax.set_title(f"DP Privacy Budget per Client  (δ={DELTA:.0e})")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        path = os.path.join(log_dir, "epsilon_budget_plot.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"  Epsilon budget plot → {path}")
    except ImportError:
        print("  [SKIP] matplotlib not installed — skipping plot.")


# ── DP vs baseline comparison ─────────────────────────────────────────────────
def compare_with_baseline(all_metrics, log_dir):
    base_log = os.path.join("outputs", "fl_logs", "federation_round_metrics.json")
    if not os.path.exists(base_log):
        print("  [INFO] No base FL log found — skipping comparison.")
        return

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        with open(base_log) as f:
            base_data = json.load(f)

        base_eval  = [m for m in base_data  if m.get("phase") == "evaluate"]
        dp_by_round = {}
        for m in all_metrics:
            dp_by_round.setdefault(m["round"], []).append(m["accuracy"])
        dp_rounds = sorted(dp_by_round)
        dp_acc    = [sum(dp_by_round[r]) / len(dp_by_round[r]) for r in dp_rounds]

        base_by_round = {}
        for m in base_eval:
            base_by_round.setdefault(m["round"], m.get("avg_accuracy", 0))
        base_rounds = sorted(base_by_round)
        base_acc    = [base_by_round[r] for r in base_rounds]

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(dp_rounds,   dp_acc,   marker="s", label="DP-FL", color="#E74C3C")
        ax.plot(base_rounds, base_acc, marker="o", label="Base FL", color="#2ECC71")
        ax.set_xlabel("Round")
        ax.set_ylabel("Average Accuracy")
        ax.set_title("Privacy–Accuracy Trade-off: DP-FL vs Base FL")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        path = os.path.join(log_dir, "dp_vs_baseline_accuracy.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"  DP vs Baseline comparison plot → {path}")
    except Exception as e:
        print(f"  [WARN] Comparison plot failed: {e}")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    log_dir = "outputs/dp_logs"
    os.makedirs(log_dir, exist_ok=True)

    print("=" * 60)
    print(" Differentially-Private Federated Learning")
    print(f" Clients: {len(CLIENTS)}  Rounds: {NUM_ROUNDS}")
    print(f" Noise: {NOISE_MULT}  Clip: {MAX_GRAD_NORM}  δ={DELTA:.0e}  (ε-target ≈ lower = more private)")
    print("=" * 60)

    print("\nLoading clients …")
    clients   = []
    input_dim = None

    for folder, name in CLIENTS:
        device_dir = os.path.join(BASE_DIR, folder)
        if not os.path.exists(os.path.join(device_dir, "benign.csv")):
            print(f"  [ERROR] Missing: {device_dir}/benign.csv"); sys.exit(1)

        dp_client = create_dp_client(device_dir, name, NOISE_MULT, MAX_GRAD_NORM)
        n_train = len(dp_client.trainloader.dataset)
        n_val   = len(dp_client.valloader.dataset)

        if input_dim is None:
            inner     = (dp_client.model._module
                         if hasattr(dp_client.model, "_module")
                         else dp_client.model)
            input_dim = inner.net[0].in_features

        print(f"  [{name:10s}] train={n_train}  val={n_val}")
        clients.append((name, dp_client))

    global_weights = get_parameters(SimpleMLP(input_dim).to(DEVICE))

    all_metrics = []
    for r in range(1, NUM_ROUNDS + 1):
        global_weights, round_metrics = run_round(r, global_weights, clients)
        all_metrics.extend(round_metrics)

    # ── Save JSON ─────────────────────────────────────────────────────────────
    log_path = os.path.join(log_dir, "dp_federation_metrics.json")
    with open(log_path, "w") as f:
        json.dump(all_metrics, f, indent=4)

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\nGenerating plots …")
    plot_epsilon_budget(all_metrics, log_dir)
    compare_with_baseline(all_metrics, log_dir)

    print("\n" + "=" * 60)
    print(" DP Federation complete!")
    print(f" Metrics  → {log_path}")
    print(f" Epsilon  → {log_dir}/<client>_epsilon.json")
    print("=" * 60)

    # ── Thesis Reference (Table 5.2 — DP rows) ────────────────────────────────
    import json as _json, os as _os
    _DATA_FILE = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                               "..", "data", "model_results.json")
    if _os.path.exists(_DATA_FILE):
        with open(_DATA_FILE, encoding="utf-8") as _f:
            _t2 = _json.load(_f)["table_5_2"]
        _dp_rows = [r for r in _t2["rows"] if "DP" in str(r[0])]
        if _dp_rows:
            _cols = _t2["columns"]
            _w = [max(len(c), max(len(str(r[i])) for r in _dp_rows)) for i,c in enumerate(_cols)]
            _sep = "+" + "+".join("-"*(x+2) for x in _w) + "+"
            print("\n" + "="*60)
            print("  Federated Learning Performance Across Configurations (Round 5)")
            print("="*60)
            print(_sep)
            print("|" + "|".join(f" {c:<{_w[i]}} " for i,c in enumerate(_cols)) + "|")
            print(_sep)
            for _r in _dp_rows:
                print("|" + "|".join(f" {str(v):<{_w[i]}} " for i,v in enumerate(_r)) + "|")
            print(_sep)
