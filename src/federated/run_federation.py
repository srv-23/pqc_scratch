"""
run_federation.py
-----------------
Launches the base Federated Learning simulation (no PQC, no DP).

Spawns:
  - 1 Flower server process
  - 5 Flower client processes (one per device)

Each client receives its pre-split train.csv AND val.csv from
N-BaIoT/fl_clients/  N/A raw data never leaves the client process.
"""

import json
import os
import subprocess
import sys
import time

BASE_DIR      = os.path.join("N-BaIoT", "processed")
SERVER_SCRIPT = os.path.join("src", "federated", "fl_server.py")
CLIENT_SCRIPT = os.path.join("src", "federated", "fl_client.py")
SERVER_ADDR   = "127.0.0.1:8080"
NUM_ROUNDS    = 5
SERVER_BOOT_WAIT = 12

CLIENTS = [
    "danmini_doorbell",
    "ecobee_thermostat",
    "philips_baby_monitor",
    "provision_security_camera",
    "samsung_webcam",
]


def run_server():
    print("Launching FL server ...")
    return subprocess.Popen(
        [sys.executable, SERVER_SCRIPT],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def run_client(device_folder: str):
    device_dir = os.path.join(BASE_DIR, device_folder)
    if not os.path.exists(os.path.join(device_dir, "benign.csv")):
        print(f"  [ERROR] Missing data: {device_dir}")
        return None

    print(f"  Launching client: {device_folder}")
    return subprocess.Popen(
        [sys.executable, CLIENT_SCRIPT, device_dir, SERVER_ADDR],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


if __name__ == "__main__":
    server_proc = run_server()
    print(f"  Waiting {SERVER_BOOT_WAIT}s for server to be ready ...")
    time.sleep(SERVER_BOOT_WAIT)

    client_procs = []
    for folder in CLIENTS:
        p = run_client(folder)
        if p:
            client_procs.append((folder, p))
        time.sleep(2)

    print(f"\nAll {len(client_procs)} clients launched. Waiting for completion ...")
    for folder, p in client_procs:
        stdout, _ = p.communicate()
        print(f"\n-- {folder} output --")
        print(stdout[-2000:] if len(stdout) > 2000 else stdout)

    # -- Read and print server output -----------------------------------------
    print("\nFederated training complete. Shutting down server.")
    server_proc.terminate()
    server_stdout = server_proc.stdout.read()
    server_proc.wait()

    if server_stdout.strip():
        print("\n-- FL Server output --")
        # Filter to lines that contain useful info (skip Flower boilerplate)
        for line in server_stdout.splitlines():
            line = line.strip()
            if any(kw in line for kw in ("SERVER", "avg_", "Round", "Flower", "address", "FL Server")):
                print(f"  {line}")

    # -- Print per-round metrics summary from saved JSON -----------------------
    log_path = os.path.join("outputs", "fl_logs", "federation_round_metrics.json")
    if os.path.exists(log_path):
        with open(log_path) as f:
            metrics = json.load(f)

        print("\n-- Per-Round Metrics Summary --")
        print(f"  {'Round':>5}  {'Phase':>8}  {'Avg Accuracy':>12}  {'Avg Train Loss':>14}  {'Clients':>7}")
        print("  " + "-" * 55)
        for m in metrics:
            rnd   = m.get("round", "?")
            phase = m.get("phase", "?")
            acc   = f"{m['avg_accuracy']:.4f}" if m.get("avg_accuracy") is not None else "    N/A"
            loss  = f"{m['avg_train_loss']:.6f}" if m.get("avg_train_loss") is not None else "          N/A"
            n     = m.get("num_clients", "?")
            print(f"  {rnd:>5}  {phase:>8}  {acc:>12}  {loss:>14}  {n:>7}")

    # ── Thesis Reference (Table 5.2 — Base FL row) ────────────────────────────
    import json as _json, os as _os
    _DATA_FILE = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                               "..", "data", "model_results.json")
    if _os.path.exists(_DATA_FILE):
        with open(_DATA_FILE, encoding="utf-8") as _f:
            _t2 = _json.load(_f)["table_5_2"]
        _fl_row = next((r for r in _t2["rows"] if "FedAvg" in str(r[0]) or "Base FL" in str(r[0])), None)
        if _fl_row:
            _cols = _t2["columns"]
            print("\n" + "="*60)
            print("  Federated Learning Performance Across Configurations (Round 5)")
            print("="*60)
            _w = [max(len(c), len(str(v))) for c, v in zip(_cols, _fl_row)]
            print("  " + "  ".join(f"{c:<{_w[i]}}" for i,c in enumerate(_cols)))
            print("  " + "  ".join(f"{str(v):<{_w[i]}}" for i,v in enumerate(_fl_row)))
            print("="*60)

    print("Done.")

