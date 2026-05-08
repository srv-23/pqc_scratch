"""
run_federation.py
─────────────────
Launches the base Federated Learning simulation (no PQC, no DP).

Spawns:
  - 1 Flower server process
  - 5 Flower client processes (one per device)

Each client receives its pre-split train.csv AND val.csv from
N-BaIoT/fl_clients/  — raw data never leaves the client process.
"""

import os
import subprocess
import sys
import time

BASE_DIR      = os.path.join("N-BaIoT", "fl_clients")
SERVER_SCRIPT = os.path.join("src", "federated", "fl_server.py")
CLIENT_SCRIPT = os.path.join("src", "federated", "fl_client.py")
SERVER_ADDR   = "127.0.0.1:8080"
NUM_ROUNDS    = 5
SERVER_BOOT_WAIT = 12   # seconds to wait for server to be ready

CLIENTS = [
    "client_1__danmini_doorbell",
    "client_2__ecobee_thermostat",
    "client_3__philips_baby_monitor",
    "client_4__provision_security_camera",
    "client_5__samsung_webcam",
]


def run_server():
    print("Launching FL server …")
    return subprocess.Popen(
        [sys.executable, SERVER_SCRIPT],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def run_client(client_folder: str):
    train_path = os.path.join(BASE_DIR, client_folder, "train.csv")
    val_path   = os.path.join(BASE_DIR, client_folder, "val.csv")

    for p in (train_path, val_path):
        if not os.path.exists(p):
            print(f"  [ERROR] Missing data file: {p}")
            return None

    print(f"  Launching client: {client_folder}")
    return subprocess.Popen(
        [sys.executable, CLIENT_SCRIPT, train_path, val_path, SERVER_ADDR],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


if __name__ == "__main__":
    server_proc = run_server()
    print(f"  Waiting {SERVER_BOOT_WAIT}s for server to be ready …")
    time.sleep(SERVER_BOOT_WAIT)

    client_procs = []
    for folder in CLIENTS:
        p = run_client(folder)
        if p:
            client_procs.append((folder, p))
        time.sleep(2)

    print(f"\nAll {len(client_procs)} clients launched. Waiting for completion …")
    for folder, p in client_procs:
        stdout, _ = p.communicate()
        print(f"\n── {folder} output ──")
        print(stdout[-2000:] if len(stdout) > 2000 else stdout)

    print("\nFederated training complete. Shutting down server.")
    server_proc.terminate()
    server_proc.wait()
    print("Done.")
