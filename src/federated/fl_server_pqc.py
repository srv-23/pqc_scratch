"""
fl_server_pqc.py  —  PQC-secured in-process FL simulation server.

Each round:
  1. Server generates a Kyber KEM keypair once at startup.
  2. Shares its KEM public key with all clients.
  3. After each client's fit():
       a. Reads encrypted_payload + ciphertext + signature from client instance vars.
       b. Verifies Dilithium2 signature  — rejects client if invalid.
       c. Decapsulates Kyber ciphertext → shared_secret → decrypts weights.
  4. FedAvg-aggregates verified, decrypted weights.
  5. Logs per-round timing (verify_ms, decrypt_ms) + signatures to pqc_logs/.
"""

import json, os, sys, time
from copy import deepcopy
from typing import List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.crypto.pqc_utils import PQCManager, SignatureManager
from src.federated.fl_client_pqc import (
    SimpleMLP, create_numpy_client, get_parameters, set_parameters,
)

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.join("N-BaIoT", "fl_clients")
NUM_ROUNDS = 10
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLIENTS = [
    ("client_1__danmini_doorbell",          "danmini"),
    ("client_2__ecobee_thermostat",         "ecobee"),
    ("client_3__philips_baby_monitor",      "philips"),
    ("client_4__provision_security_camera", "provision"),
    ("client_5__samsung_webcam",            "samsung"),
]


# ── FedAvg ────────────────────────────────────────────────────────────────────
def fedavg(weights_list, num_samples):
    total = sum(num_samples)
    return [
        sum(w * (n / total) for w, n in zip(layer, num_samples))
        for layer in zip(*weights_list)
    ]


# ── One round ─────────────────────────────────────────────────────────────────
def run_round(round_num, global_weights, clients_data,
              sig_manager: SignatureManager, server_kem: PQCManager):

    print(f"\n{'─'*60}")
    print(f"  Round {round_num}/{NUM_ROUNDS}")
    print(f"{'─'*60}")

    accepted_weights, accepted_samples, round_metrics = [], [], []

    for pqc_client, n_train, n_val, client_name in clients_data:
        set_parameters(pqc_client.model, global_weights)

        # ── Local training ───────────────────────────────────────────────────
        weights, n_samples, fit_metrics = pqc_client.fit(global_weights, config={})

        # ── Read crypto artefacts written by client.fit() ────────────────────
        encrypted_payload = pqc_client.last_encrypted_payload
        ciphertext        = pqc_client.last_ciphertext
        signature         = pqc_client.last_signature
        client_timing     = pqc_client.last_timing

        # ── Signature verification (Dilithium2) ──────────────────────────────
        t_verify = time.perf_counter()
        try:
            sig_valid = sig_manager.verify(
                pqc_client.sig_pk, encrypted_payload, signature
            )
        except Exception as e:
            sig_valid = False
            print(f"  [{client_name}] verify() exception: {e}")
        verify_ms = (time.perf_counter() - t_verify) * 1000

        if not sig_valid:
            print(f"  [{client_name}] ✗ SIGNATURE INVALID — client REJECTED")
            continue

        # ── Kyber decryption ─────────────────────────────────────────────────
        t_dec = time.perf_counter()
        if ciphertext is not None and server_kem.kem is not None:
            shared_secret    = server_kem.decapsulate(ciphertext)
            decrypted_bytes  = PQCManager.xor_decrypt(encrypted_payload, shared_secret)
            recovered_weights = PQCManager.deserialize_weights(decrypted_bytes)
        else:
            recovered_weights = weights   # fallback: no encryption
        decrypt_ms = (time.perf_counter() - t_dec) * 1000

        # ── Evaluation ───────────────────────────────────────────────────────
        loss, n_eval, eval_metrics = pqc_client.evaluate(weights, config={})
        acc = eval_metrics.get("accuracy", 0.0)

        enc_ms  = client_timing.get("encrypt_ms", 0.0)
        sign_ms = client_timing.get("sign_ms", 0.0)

        print(f"  [{client_name:10s}]  samples={n_samples:6d}  "
              f"loss={loss:7.4f}  acc={acc:.4f}  "
              f"✓ sig  enc={enc_ms:.1f}ms  sign={sign_ms:.1f}ms  "
              f"verify={verify_ms:.1f}ms  dec={decrypt_ms:.1f}ms")

        accepted_weights.append(recovered_weights)
        accepted_samples.append(n_samples)
        round_metrics.append({
            "client":     client_name,
            "round":      round_num,
            "loss":       loss,
            "accuracy":   acc,
            "samples":    n_samples,
            "sig_valid":  sig_valid,
            "encrypted":  ciphertext is not None,
            "encrypt_ms": enc_ms,
            "sign_ms":    sign_ms,
            "verify_ms":  verify_ms,
            "decrypt_ms": decrypt_ms,
        })

    if not accepted_weights:
        print("  [SERVER] No valid clients — using previous global weights.")
        return global_weights, round_metrics

    new_global = fedavg(accepted_weights, accepted_samples)
    total      = sum(accepted_samples)
    agg_acc    = sum(m["accuracy"] * m["samples"] for m in round_metrics) / total
    print(f"\n  [SERVER] Accepted {len(accepted_weights)}/{len(clients_data)} clients  "
          f"agg_acc={agg_acc:.4f}")

    return new_global, round_metrics


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs("outputs/pqc_logs", exist_ok=True)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # ── Server KEM keypair ────────────────────────────────────────────────────
    server_kem = PQCManager("Kyber512")
    sig_manager = SignatureManager()

    if server_kem.kem is not None:
        server_kem_pk, server_kem_sk = server_kem.generate_kem_keypair()
        print(f"  [SERVER] Kyber512 KEM keypair generated  (backend: {server_kem.backend}).")
    else:
        server_kem_pk = None
        print("  [SERVER] No KEM backend — running without encryption.")

    print("=" * 60)
    print(" PQC Federated Learning — In-Process Simulation")
    print(f" Clients : {len(CLIENTS)}  |  Rounds : {NUM_ROUNDS}")
    kem_label = f"Kyber512 ({server_kem.backend})" if server_kem.kem else "disabled"
    print(f" Signing : Dilithium2  |  KEM : {kem_label}")
    print("=" * 60)


    # ── Load clients ──────────────────────────────────────────────────────────
    print("\nLoading clients …")
    clients_data = []
    input_dim    = None

    for folder, name in CLIENTS:
        train_path = os.path.join(BASE_DIR, folder, "train.csv")
        val_path   = os.path.join(BASE_DIR, folder, "val.csv")
        if not os.path.exists(train_path):
            print(f"  [ERROR] Missing: {train_path}")
            sys.exit(1)
        client = create_numpy_client(train_path, name,
                                     val_path=val_path,
                                     server_kem_pk=server_kem_pk)
        n_train = len(client.trainloader.dataset)
        n_val   = len(client.valloader.dataset)
        if input_dim is None:
            input_dim = client.model.net[0].in_features
        print(f"  [{name:10s}] train={n_train}  val={n_val}  "
              f"sig_pk_len={len(client.sig_pk)}")
        clients_data.append((client, n_train, n_val, name))

    # ── Global model ──────────────────────────────────────────────────────────
    global_weights = get_parameters(SimpleMLP(input_dim).to(DEVICE))

    # ── Federation loop ───────────────────────────────────────────────────────
    all_metrics = []
    for r in range(1, NUM_ROUNDS + 1):
        global_weights, round_metrics = run_round(
            r, global_weights, clients_data, sig_manager, server_kem
        )
        all_metrics.extend(round_metrics)

    # ── Save results ──────────────────────────────────────────────────────────
    log_path = "outputs/pqc_logs/pqc_federation_metrics.json"
    with open(log_path, "w") as f:
        json.dump(all_metrics, f, indent=4)

    print("\n" + "=" * 60)
    print(" PQC Federation complete!")
    print(f" Metrics → {log_path}")
    print("=" * 60)
