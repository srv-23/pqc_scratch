"""
fl_client.py
────────────
Base Federated Learning client for PQC-IoT Sentinel.
Uses Flower (flwr) with FedAvg.

Usage (spawned by run_federation.py):
    python fl_client.py <train_csv_path> <val_csv_path>
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import flwr as fl

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# MODEL
# =============================================================================

class SimpleMLP(nn.Module):
    def __init__(self, input_dim, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# =============================================================================
# DATA LOADING  — uses pre-split train.csv and val.csv
# =============================================================================

def load_labeled_data(device_dir, train_ratio=0.8, seed=42):
    """Load benign.csv + attack.csv, balance 1:1, shuffle, split, normalize.
    Returns (X_train, y_train, X_val, y_val).
    """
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

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr).astype(np.float32)
    X_va = scaler.transform(X_va).astype(np.float32)
    return X_tr, y_tr, X_va, y_va


def get_dataloader(X, y, batch_size=256, shuffle=True):
    dataset = TensorDataset(torch.tensor(X), torch.tensor(y))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


# =============================================================================
# PARAMETER HELPERS
# =============================================================================

def get_parameters(model):
    return [val.cpu().detach().numpy() for _, val in model.state_dict().items()]


def set_parameters(model, parameters):
    keys       = list(model.state_dict().keys())
    state_dict = {k: torch.tensor(v) for k, v in zip(keys, parameters)}
    model.load_state_dict(state_dict, strict=True)


# =============================================================================
# FLOWER CLIENT
# =============================================================================

class IoTClient(fl.client.NumPyClient):
    def __init__(self, model, trainloader, valloader, device_name="unknown"):
        self.model       = model
        self.trainloader = trainloader
        self.valloader   = valloader
        self.device_name = device_name
        self.criterion   = nn.CrossEntropyLoss()
        self.optimizer   = torch.optim.Adam(self.model.parameters(), lr=0.001, weight_decay=1e-4)

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters)
        self.model.train()

        total_loss = 0.0
        for X_batch, y_batch in self.trainloader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            self.optimizer.zero_grad()
            loss = self.criterion(self.model(X_batch), y_batch)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()

        return get_parameters(self.model), len(self.trainloader.dataset), {
            "train_loss": total_loss / len(self.trainloader),
        }

    def evaluate(self, parameters, config):
        set_parameters(self.model, parameters)
        self.model.eval()

        total_loss, correct, total = 0.0, 0, 0
        y_true_list, pred_list = [], []
        with torch.no_grad():
            for X_batch, y_batch in self.valloader:
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                outputs     = self.model(X_batch)
                total_loss += self.criterion(outputs, y_batch).item()
                preds       = torch.argmax(outputs, dim=1)
                correct    += (preds == y_batch).sum().item()
                total      += y_batch.size(0)
                y_true_list.extend(y_batch.cpu().numpy().tolist())
                pred_list.extend(preds.cpu().numpy().tolist())

        accuracy = correct / total if total > 0 else 0.0

        # ── Save predictions so evaluation.py can build the Plain FL row ──────
        os.makedirs("outputs/fl_predictions", exist_ok=True)
        pd.DataFrame({
            "true_label": y_true_list,
            "pred_label": pred_list,
        }).to_csv(f"outputs/fl_predictions/{self.device_name}_predictions.csv", index=False)

        return float(total_loss), len(self.valloader.dataset), {
            "accuracy": float(accuracy),
        }


# =============================================================================
# FACTORY
# =============================================================================

def create_client(device_dir: str, batch_size: int = 256):
    """
    Build a Flower client from a processed device directory.
    Loads balanced benign+attack data, normalises, splits 80/20.
    """
    device_name = os.path.basename(device_dir.rstrip("/\\"))
    X_train, y_train, X_val, y_val = load_labeled_data(device_dir)
    trainloader = get_dataloader(X_train, y_train, batch_size, shuffle=True)
    valloader   = get_dataloader(X_val,   y_val,   batch_size, shuffle=False)
    input_dim = X_train.shape[1]
    model     = SimpleMLP(input_dim=input_dim).to(DEVICE)
    return IoTClient(model, trainloader, valloader, device_name).to_client()


# =============================================================================
# ENTRY POINT  (spawned by run_federation.py)
# =============================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python fl_client.py <device_dir> [server_address]")
        sys.exit(1)

    device_dir     = sys.argv[1]
    server_address = sys.argv[2] if len(sys.argv) > 2 else "127.0.0.1:8080"

    print(f"Starting Flower client\n  device_dir={device_dir.replace(chr(92), '/')}")
    client = create_client(device_dir)
    fl.client.start_client(server_address=server_address, client=client)

