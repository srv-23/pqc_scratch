"""
fl_server.py
────────────
Base Federated Learning server for PQC-IoT Sentinel.
Uses Flower (flwr) FedAvg strategy with per-round metric logging.

Saves round-wise aggregated metrics to:
    outputs/fl_logs/federation_round_metrics.json
"""

import json
import os
from typing import List, Optional, Tuple, Dict, Union

import numpy as np
import flwr as fl
from flwr.common import Metrics, FitRes, EvaluateRes, Parameters, parameters_to_ndarrays
from flwr.server.client_proxy import ClientProxy


LOG_DIR  = os.path.join("outputs", "fl_logs")
LOG_FILE = os.path.join(LOG_DIR, "federation_round_metrics.json")
os.makedirs(LOG_DIR, exist_ok=True)

_round_log: List[dict] = []


# =============================================================================
# STRATEGY — FedAvg + per-round metric saving
# =============================================================================

class LoggingFedAvg(fl.server.strategy.FedAvg):
    """
    FedAvg that writes aggregated accuracy and loss to disk after every round
    and saves the final global model weights on the last round.
    """

    def __init__(self, num_rounds: int = 5, **kwargs):
        super().__init__(**kwargs)
        self.num_rounds = num_rounds
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures,
    ):
        aggregated = super().aggregate_fit(server_round, results, failures)

        # Collect per-client train loss
        client_metrics = []
        for _, fit_res in results:
            m = fit_res.metrics or {}
            client_metrics.append({
                "num_examples": fit_res.num_examples,
                "train_loss":   m.get("train_loss"),
            })

        total = sum(c["num_examples"] for c in client_metrics)
        avg_loss = (
            sum(c["train_loss"] * c["num_examples"]
                for c in client_metrics if c["train_loss"] is not None) / total
            if total > 0 else None
        )

        print(f"\n[SERVER Round {server_round}]  avg_train_loss={avg_loss:.6f}"
              if avg_loss else f"\n[SERVER Round {server_round}]  (no train_loss reported)")

        _round_log.append({
            "round":         server_round,
            "phase":         "fit",
            "avg_train_loss": avg_loss,
            "num_clients":   len(results),
            "total_samples": total,
        })
        _flush_log()

        # Save global model weights on the final round
        if aggregated[0] is not None and server_round == self.num_rounds:
            try:
                import numpy as np
                params = parameters_to_ndarrays(aggregated[0])
                save_path = os.path.join(LOG_DIR, "global_model_weights.npz")
                np.savez(save_path, *params)
                print(f"[SERVER] Final global model saved → {save_path}")
            except Exception as e:
                print(f"[SERVER] Could not save global model: {e}")

        return aggregated

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures,
    ):
        aggregated = super().aggregate_evaluate(server_round, results, failures)

        # Weighted average accuracy across clients
        total    = sum(r.num_examples for _, r in results)
        avg_acc  = (
            sum(r.metrics.get("accuracy", 0) * r.num_examples
                for _, r in results) / total
            if total > 0 else None
        )

        print(f"[SERVER Round {server_round}]  avg_accuracy={avg_acc:.4f}"
              if avg_acc else f"[SERVER Round {server_round}]  (no accuracy reported)")

        _round_log.append({
            "round":        server_round,
            "phase":        "evaluate",
            "avg_accuracy": avg_acc,
            "num_clients":  len(results),
            "total_samples": total,
        })
        _flush_log()
        return aggregated


def _flush_log():
    with open(LOG_FILE, "w") as f:
        json.dump(_round_log, f, indent=4)


# =============================================================================
# START SERVER
# =============================================================================

def start_server(num_rounds: int = 5, server_address: str = "127.0.0.1:8080"):
    strategy = LoggingFedAvg(
        num_rounds=num_rounds,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=5,
        min_evaluate_clients=5,
        min_available_clients=5,
    )

    print("=" * 60)
    print(f"  Flower FL Server — {num_rounds} rounds")
    print(f"  Address : {server_address}")
    print(f"  Log     : {os.path.abspath(LOG_FILE)}")
    print("=" * 60)

    fl.server.start_server(
        server_address=server_address,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )


if __name__ == "__main__":
    start_server()
