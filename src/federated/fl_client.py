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
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# =============================================================================
# DATA LOADING  — uses pre-split train.csv and val.csv
# =============================================================================

def load_split(csv_path: str):
    """Load a CSV, drop meta columns, return (X: float32, y: int64)."""
    df   = pd.read_csv(csv_path)
    meta = {"label", "device_id", "client_id", "attack_type"}
    feat = [c for c in df.columns if c not in meta]
    X    = df[feat].values.astype(np.float32)
    y    = df["label"].values.astype(np.int64)
    return X, y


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
    def __init__(self, model, trainloader, valloader):
        self.model       = model
        self.trainloader = trainloader
        self.valloader   = valloader
        self.criterion   = nn.CrossEntropyLoss()
        self.optimizer   = torch.optim.Adam(self.model.parameters(), lr=0.001)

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
        with torch.no_grad():
            for X_batch, y_batch in self.valloader:
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                outputs     = self.model(X_batch)
                total_loss += self.criterion(outputs, y_batch).item()
                preds       = torch.argmax(outputs, dim=1)
                correct    += (preds == y_batch).sum().item()
                total      += y_batch.size(0)

        accuracy = correct / total if total > 0 else 0.0
        return float(total_loss), len(self.valloader.dataset), {
            "accuracy": float(accuracy),
        }


# =============================================================================
# FACTORY
# =============================================================================

def create_client(train_path: str, val_path: str, batch_size: int = 256):
    """
    Build a Flower client from pre-split train.csv and val.csv.
    Scaler is fit on train data and reused for val to prevent data leakage.
    Data stays local — only weights are ever sent to the server.
    """
    X_train, y_train = load_split(train_path)
    X_val,   y_val   = load_split(val_path)

    # Normalize: fit on train, apply to val (no leakage)
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val   = scaler.transform(X_val).astype(np.float32)

    trainloader = get_dataloader(X_train, y_train, batch_size, shuffle=True)
    valloader   = get_dataloader(X_val,   y_val,   batch_size, shuffle=False)

    input_dim = X_train.shape[1]
    model     = SimpleMLP(input_dim=input_dim).to(DEVICE)

    return IoTClient(model, trainloader, valloader).to_client()


# =============================================================================
# ENTRY POINT  (spawned by run_federation.py)
# =============================================================================

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python fl_client.py <train_csv> <val_csv> [server_address]")
        sys.exit(1)

    train_csv      = sys.argv[1]
    val_csv        = sys.argv[2]
    server_address = sys.argv[3] if len(sys.argv) > 3 else "127.0.0.1:8080"

    # Use forward slashes to avoid \t \f \v rendering as control chars in terminal
    print(f"Starting Flower client\n  train={train_csv.replace(chr(92), '/')}\n  val  ={val_csv.replace(chr(92), '/')}")
    client = create_client(train_csv, val_csv)
    fl.client.start_client(server_address=server_address, client=client)
