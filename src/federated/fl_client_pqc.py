"""
fl_client_pqc.py  —  PQC-secured Federated Learning client.

Changes vs original:
  - Accepts server_kem_pk to enable real Kyber key encapsulation
  - Encrypts serialised weights with Kyber-derived shared secret (XOR cipher)
  - Signs the *encrypted* payload with Dilithium2
  - Stores last_encrypted_payload / last_ciphertext / last_signature / last_timing
    as instance variables so the in-process server can read them directly
  - Saves full signature bytes (hex) + timing to pqc_logs/
"""

import json, os, sys, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import flwr as fl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.crypto.pqc_utils import PQCManager, SignatureManager

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Model ────────────────────────────────────────────────────────────────────
class SimpleMLP(nn.Module):
    def __init__(self, input_dim, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64),        nn.ReLU(),
            nn.Linear(64, num_classes),
        )
    def forward(self, x): return self.net(x)


# ── Data ─────────────────────────────────────────────────────────────────────
def load_split(path, scaler=None):
    """Load CSV, drop meta columns, apply StandardScaler.
    Fit scaler on train; pass fitted scaler for val.
    """
    df   = pd.read_csv(path)
    meta = {"label", "device_id", "client_id", "attack_type"}
    feat = [c for c in df.columns if c not in meta]
    X    = df[feat].values.astype(np.float32)
    y    = df["label"].values.astype(np.int64)
    if scaler is None:
        scaler = StandardScaler()
        X = scaler.fit_transform(X).astype(np.float32)
    else:
        X = scaler.transform(X).astype(np.float32)
    return X, y, scaler

def get_dataloader(X, y, batch_size=256, shuffle=True):
    return DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y)),
                      batch_size=batch_size, shuffle=shuffle)

def get_parameters(model):
    return [v.cpu().detach().numpy() for _, v in model.state_dict().items()]

def set_parameters(model, parameters):
    state = {k: torch.tensor(v) for k, v in
             zip(model.state_dict().keys(), parameters)}
    model.load_state_dict(state, strict=True)


# ── PQC Client ───────────────────────────────────────────────────────────────
class PQCClient(fl.client.NumPyClient):
    def __init__(self, model, trainloader, valloader,
                 client_name, server_kem_pk=None):
        self.model       = model
        self.trainloader = trainloader
        self.valloader   = valloader
        self.client_name = client_name
        self.criterion   = nn.CrossEntropyLoss()
        self.optimizer   = torch.optim.Adam(self.model.parameters(), lr=0.001)

        # Dilithium2 signing
        self.sig    = SignatureManager()
        self.sig_pk, self.sig_sk = self.sig.generate_keypair()

        # Kyber512 KEM  (requires liboqs; falls back gracefully)
        self.pqc          = PQCManager("Kyber512")
        self.server_kem_pk = server_kem_pk

        # Set by fit() — read by server after each round
        self.last_encrypted_payload = None
        self.last_ciphertext        = None
        self.last_signature         = None
        self.last_timing            = {}

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters)
        self.model.train()

        for X, y in self.trainloader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            self.optimizer.zero_grad()
            self.criterion(self.model(X), y).backward()
            self.optimizer.step()

        weights    = get_parameters(self.model)
        serialized = PQCManager.serialize_weights(weights)

        # ── Kyber encryption ─────────────────────────────────────────────────
        t_enc = time.perf_counter()
        if self.pqc.kem is not None and self.server_kem_pk is not None:
            ciphertext, shared_secret = self.pqc.encapsulate(self.server_kem_pk)
            encrypted_payload = PQCManager.xor_encrypt(serialized, shared_secret)
        else:
            ciphertext        = None
            encrypted_payload = serialized   # no-op fallback
        enc_ms = (time.perf_counter() - t_enc) * 1000

        # ── Dilithium2 signing of encrypted payload ───────────────────────────
        t_sign = time.perf_counter()
        signature = self.sig.sign(self.sig_sk, encrypted_payload)
        sign_ms   = (time.perf_counter() - t_sign) * 1000

        # Store for server to read directly (in-process simulation)
        self.last_encrypted_payload = encrypted_payload
        self.last_ciphertext        = ciphertext
        self.last_signature         = signature
        self.last_timing            = {"encrypt_ms": enc_ms, "sign_ms": sign_ms}

        # Persist log
        os.makedirs("outputs/pqc_logs", exist_ok=True)
        with open(f"outputs/pqc_logs/{self.client_name}_last_signature.json", "w") as f:
            json.dump({
                "client":       self.client_name,
                "signature_hex": signature.hex(),
                "sig_pk_hex":    self.sig_pk.hex(),
                "encrypted":    ciphertext is not None,
                "encrypt_ms":   enc_ms,
                "sign_ms":      sign_ms,
            }, f, indent=4)

        return weights, len(self.trainloader.dataset), {
            "client_name": self.client_name,
            "encrypt_ms":  enc_ms,
            "sign_ms":     sign_ms,
        }

    def evaluate(self, parameters, config):
        set_parameters(self.model, parameters)
        self.model.eval()
        loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for X, y in self.valloader:
                X, y   = X.to(DEVICE), y.to(DEVICE)
                out    = self.model(X)
                loss  += self.criterion(out, y).item()
                correct += (torch.argmax(out, 1) == y).sum().item()
                total   += y.size(0)
        return float(loss), len(self.valloader.dataset), {
            "accuracy": correct / total if total > 0 else 0.0
        }


# ── Factory ──────────────────────────────────────────────────────────────────
def create_numpy_client(train_path, client_name, val_path=None, server_kem_pk=None):
    """Build a PQC client. Scaler fit on train, applied to val."""
    X_tr, y_tr, scaler = load_split(train_path, scaler=None)
    if val_path and os.path.exists(val_path):
        X_va, y_va, _ = load_split(val_path, scaler=scaler)
    else:
        # Fallback: internal 80/20 split of train data
        split = int(0.8 * len(X_tr))
        X_va, y_va = X_tr[split:], y_tr[split:]
        X_tr, y_tr = X_tr[:split], y_tr[:split]
    trainloader = get_dataloader(X_tr, y_tr)
    valloader   = get_dataloader(X_va, y_va, shuffle=False)
    model       = SimpleMLP(X_tr.shape[1]).to(DEVICE)
    return PQCClient(model, trainloader, valloader, client_name, server_kem_pk)


# ── CLI entry (gRPC mode) ────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data_path",      required=True)
    p.add_argument("--client_name",    required=True)
    p.add_argument("--server_address", default="127.0.0.1:8080")
    args = p.parse_args()
    client = create_numpy_client(args.data_path, args.client_name)
    fl.client.start_numpy_client(server_address=args.server_address, client=client)
