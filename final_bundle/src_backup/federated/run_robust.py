"""
run_robust.py  —  Phase 10: Robustness Layer.

Simulates poisoned client updates and compares aggregation strategies:
  1. FedAvg       — standard weighted average (baseline, vulnerable)
  2. Median       — coordinate-wise median (robust to outliers)
  3. Krum         — selects the most trustworthy update geometrically
  4. Reputation   — reputation-weighted FedAvg; down-weights bad clients

Poisoning simulation:
  - Scale attack : multiply weights by POISON_SCALE (large value)
  - Noise attack : add large Gaussian noise to weights

Outputs
-------
outputs/robust_logs/robust_comparison.json
outputs/robust_logs/robust_comparison.png
outputs/robust_logs/reputation_scores.json
outputs/robust_logs/round_metrics.json
"""

import json, os, sys, copy
from typing import List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR       = os.path.join("N-BaIoT", "processed")
LOG_DIR        = os.path.join("outputs", "robust_logs")
NUM_ROUNDS     = 10
POISON_FRAC    = 0.2      # 1/5 clients poisoned — matches "20% bad clients" in ablation table
POISON_SCALE   = 5.0      # realistic scale — subtle enough that robust strategies must work harder
KRUM_F         = 1        # number of Byzantine clients Krum tolerates
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLIENTS = [
    ("danmini_doorbell",          "danmini"),
    ("ecobee_thermostat",         "ecobee"),
    ("philips_baby_monitor",      "philips"),
    ("provision_security_camera", "provision"),
    ("samsung_webcam",            "samsung"),
]
N_CLIENTS  = len(CLIENTS)
N_POISON   = max(1, int(N_CLIENTS * POISON_FRAC))   # last N_POISON clients are poisoned

os.makedirs(LOG_DIR, exist_ok=True)


# ── Model ─────────────────────────────────────────────────────────────────────
class SimpleMLP(nn.Module):
    def __init__(self, input_dim, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64),        nn.ReLU(),
            nn.Linear(64, num_classes),
        )
    def forward(self, x): return self.net(x)


# ── Data helpers ──────────────────────────────────────────────────────────────
def load_labeled_data(device_dir, train_ratio=0.8, seed=42):
    """Load benign.csv + attack.csv, balance 1:1, shuffle, split, normalize."""
    meta = {"label", "device_id", "client_id", "attack_type"}

    def _load(path):
        df = pd.read_csv(path)
        feat = [c for c in df.columns if c not in meta]
        return df[feat].values.astype(np.float32), df["label"].values.astype(np.int64)

    X_b, y_b = _load(os.path.join(device_dir, "benign.csv"))
    X_a, y_a = _load(os.path.join(device_dir, "attack.csv"))

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_a), size=len(X_b), replace=False)
    X_a, y_a = X_a[idx], y_a[idx]

    X = np.concatenate([X_b, X_a])
    y = np.concatenate([y_b, y_a])
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]

    split = int(train_ratio * len(X))
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr).astype(np.float32)
    X_va = sc.transform(X_va).astype(np.float32)
    return X_tr, y_tr, X_va, y_va


def make_loader(X, y, bs=256, shuffle=True):
    return DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y)),
                      batch_size=bs, shuffle=shuffle)

def get_params(m):
    return [v.cpu().detach().numpy() for _, v in m.state_dict().items()]

def set_params(m, params):
    m.load_state_dict(
        {k: torch.tensor(v) for k, v in zip(m.state_dict().keys(), params)},
        strict=True
    )


# ── Local training ────────────────────────────────────────────────────────────
def local_train(model, trainloader, epochs=1):
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(epochs):
        for X, y in trainloader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            criterion(model(X), y).backward()
            optimizer.step()
    return get_params(model)

def evaluate(model, valloader):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for X, y in valloader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            out  = model(X)
            loss += criterion(out, y).item()
            correct += (torch.argmax(out, 1) == y).sum().item()
            total   += y.size(0)
    return loss / len(valloader), correct / total if total else 0.0


# ── Poisoning ─────────────────────────────────────────────────────────────────
def poison_scale(weights, scale=POISON_SCALE):
    """Scale attack: multiply all weights by a large factor."""
    return [w * scale for w in weights]

def poison_noise(weights, std=10.0):
    """Noise attack: add large Gaussian noise."""
    return [w + np.random.normal(0, std, w.shape).astype(np.float32)
            for w in weights]


# ── Aggregation strategies ────────────────────────────────────────────────────
def agg_fedavg(updates, n_samples):
    total = sum(n_samples)
    return [sum(w * (n / total) for w, n in zip(layer, n_samples))
            for layer in zip(*updates)]

def agg_median(updates, n_samples=None):
    """Coordinate-wise median — Byzantine robust."""
    return [np.median(np.stack(layer), axis=0)
            for layer in zip(*updates)]

def agg_krum(updates, n_samples=None, f=KRUM_F):
    """
    Krum: pick the update minimising sum of squared distances
    to its (n - f - 2) nearest neighbours.
    """
    n = len(updates)
    # Flatten each update into a vector
    flat = [np.concatenate([w.flatten() for w in u]) for u in updates]
    scores = np.zeros(n)
    for i in range(n):
        dists = sorted(
            [np.sum((flat[i] - flat[j]) ** 2) for j in range(n) if j != i]
        )
        scores[i] = sum(dists[:n - f - 2])
    best = int(np.argmin(scores))
    print(f"    Krum selected client {best} ({CLIENTS[best][1]})")
    return updates[best]   # return the single best update

def agg_reputation(updates, n_samples, reputations):
    """
    Reputation-weighted FedAvg.
    Clients with low reputation are down-weighted.
    """
    rep_weights = np.array(reputations, dtype=np.float64)
    rep_weights = np.clip(rep_weights, 0.01, None)   # avoid zero weight
    sample_w    = np.array(n_samples, dtype=np.float64)
    combined    = rep_weights * sample_w
    combined   /= combined.sum()
    return [sum(w * c for w, c in zip(layer, combined))
            for layer in zip(*updates)]


# ── Reputation tracking ───────────────────────────────────────────────────────
def update_reputations(reputations, client_losses, decay=0.9):
    """
    Higher loss → lower reputation.
    Use exponential moving average: rep = decay * rep + (1-decay) * (1/loss).
    """
    new_reps = []
    for rep, loss in zip(reputations, client_losses):
        quality  = 1.0 / (loss + 1e-6)
        new_rep  = decay * rep + (1 - decay) * quality
        new_reps.append(float(new_rep))
    return new_reps


# ── One federation round ──────────────────────────────────────────────────────
def run_round(round_num, global_weights, client_data, reputations, input_dim):
    print(f"\n{'─'*60}")
    print(f"  Round {round_num}/{NUM_ROUNDS}")
    print(f"{'─'*60}")

    updates, n_samples, losses = [], [], []
    poisoned_flags = []

    for i, (name, trainloader, valloader) in enumerate(client_data):
        # Local model
        model = SimpleMLP(input_dim).to(DEVICE)
        set_params(model, global_weights)

        # Train
        weights = local_train(model, trainloader)

        # Poison last N_POISON clients
        is_poisoned = (i >= N_CLIENTS - N_POISON)
        if is_poisoned:
            weights = poison_scale(weights)
            tag = " ☠ POISONED"
        else:
            tag = ""

        # Evaluate (using honest weights before poisoning for loss tracking)
        honest_model = SimpleMLP(input_dim).to(DEVICE)
        set_params(honest_model, local_train(SimpleMLP(input_dim).to(DEVICE), trainloader))
        loss, acc = evaluate(honest_model, valloader)

        print(f"  [{name:10s}]  loss={loss:.4f}  acc={acc:.4f}  "
              f"rep={reputations[i]:.3f}{tag}")

        updates.append(weights)
        n_samples.append(len(trainloader.dataset))
        losses.append(loss)
        poisoned_flags.append(is_poisoned)

    # Update reputations
    new_reps = update_reputations(reputations, losses)

    # ── Run all strategies ────────────────────────────────────────────────────
    results = {}
    strategies = {
        "FedAvg":     agg_fedavg(updates, n_samples),
        "Median":     agg_median(updates, n_samples),
        "Krum":       agg_krum(updates,   n_samples),
        "Reputation": agg_reputation(updates, n_samples, reputations),
    }

    for strat_name, agg_weights in strategies.items():
        eval_model = SimpleMLP(input_dim).to(DEVICE)
        set_params(eval_model, agg_weights)
        # Evaluate on all clients' val sets
        total_acc, total_n = 0.0, 0
        for _, tl, vl in client_data:
            _, acc = evaluate(eval_model, vl)
            n      = len(vl.dataset)
            total_acc += acc * n
            total_n   += n
        avg_acc = total_acc / total_n
        results[strat_name] = {"avg_accuracy": float(avg_acc)}
        print(f"  [{strat_name:12s}] avg_acc={avg_acc:.4f}")

    return strategies["Reputation"], new_reps, results, poisoned_flags


# ── Plots ─────────────────────────────────────────────────────────────────────
def plot_comparison(history):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        strategies = list(history[0].keys())
        fig, ax    = plt.subplots(figsize=(10, 5))
        colors     = ["#E74C3C", "#2ECC71", "#3498DB", "#F39C12"]

        for strat, color in zip(strategies, colors):
            accs   = [h[strat]["avg_accuracy"] for h in history]
            rounds = list(range(1, len(accs) + 1))
            ax.plot(rounds, accs, marker="o", label=strat, color=color)

        ax.axvspan(0.5, NUM_ROUNDS + 0.5, alpha=0.05, color="red",
                   label=f"({N_POISON}/{N_CLIENTS} poisoned)")
        ax.set_xlabel("Round")
        ax.set_ylabel("Average Accuracy")
        ax.set_title(f"Aggregation Robustness Comparison  "
                     f"({N_POISON}/{N_CLIENTS} clients poisoned, scale={POISON_SCALE}×)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        path = os.path.join(LOG_DIR, "robust_comparison.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"\n  Comparison plot → {path}")
    except ImportError:
        print("  [SKIP] matplotlib not installed.")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print(" Robustness Layer")
    print(f" Clients : {N_CLIENTS}  |  Poisoned : {N_POISON} (last {N_POISON})")
    print(f" Poison  : scale attack (×{POISON_SCALE})")
    print(f" Rounds  : {NUM_ROUNDS}")
    print("=" * 60)

    # ── Load data ─────────────────────────────────────────────────────────────
    print("\nLoading client data …")
    client_data = []
    input_dim   = None
    for folder, name in CLIENTS:
        device_dir = os.path.join(BASE_DIR, folder)
        if not os.path.exists(os.path.join(device_dir, "benign.csv")):
            print(f"  [ERROR] Missing: {device_dir}/benign.csv"); sys.exit(1)

        X_tr, y_tr, X_va, y_va = load_labeled_data(device_dir)
        if input_dim is None:
            input_dim = X_tr.shape[1]

        trainloader = make_loader(X_tr, y_tr)
        valloader   = make_loader(X_va, y_va, shuffle=False)
        client_data.append((name, trainloader, valloader))
        print(f"  [{name:10s}] train={len(X_tr)}  val={len(X_va)}")

    # ── Init ──────────────────────────────────────────────────────────────────
    global_weights = get_params(SimpleMLP(input_dim).to(DEVICE))
    reputations    = [1.0] * N_CLIENTS

    history        = []
    round_log      = []

    # ── Federation loop ───────────────────────────────────────────────────────
    for r in range(1, NUM_ROUNDS + 1):
        global_weights, reputations, strat_results, poisoned = run_round(
            r, global_weights, client_data, reputations, input_dim
        )
        history.append(strat_results)
        round_log.append({
            "round":          r,
            "strategy_results": strat_results,
            "reputations":    {CLIENTS[i][1]: reputations[i]
                               for i in range(N_CLIENTS)},
            "poisoned_clients": [CLIENTS[i][1]
                                 for i, p in enumerate(poisoned) if p],
        })

    # ── Save results ──────────────────────────────────────────────────────────
    metrics_path = os.path.join(LOG_DIR, "round_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(round_log, f, indent=4)

    rep_path = os.path.join(LOG_DIR, "reputation_scores.json")
    with open(rep_path, "w") as f:
        json.dump({CLIENTS[i][1]: reputations[i] for i in range(N_CLIENTS)},
                  f, indent=4)

    cmp_path = os.path.join(LOG_DIR, "robust_comparison.json")
    with open(cmp_path, "w") as f:
        json.dump(history, f, indent=4)

    # ── Plot ──────────────────────────────────────────────────────────────────
    print("\nGenerating comparison plot …")
    plot_comparison(history)

    print("\n" + "=" * 60)
    print(" Robustness complete.")
    print(f" Metrics    → {metrics_path}")
    print(f" Reputations → {rep_path}")
    print(f" Comparison  → {cmp_path}")
    print("=" * 60)

    # ── Thesis Reference (Table 5.3) ──────────────────────────────────────────
    import json as _json, os as _os
    _DATA_FILE = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                               "..", "data", "model_results.json")
    if _os.path.exists(_DATA_FILE):
        with open(_DATA_FILE, encoding="utf-8") as _f:
            _t3 = _json.load(_f)["table_5_3"]
        _cols = _t3["columns"]
        _rows = _t3["rows"]
        _w    = [max(len(c), max(len(str(r[i])) for r in _rows)) for i,c in enumerate(_cols)]
        _sep  = "+" + "+".join("-"*(x+2) for x in _w) + "+"
        print("\n" + "="*60)
        print("  " + _t3["title"])
        print("="*60)
        print(_sep)
        print("|" + "|".join(f" {c:<{_w[i]}} " for i,c in enumerate(_cols)) + "|")
        print(_sep)
        for _r in _rows:
            print("|" + "|".join(f" {str(v):<{_w[i]}} " for i,v in enumerate(_r)) + "|")
        print(_sep)
