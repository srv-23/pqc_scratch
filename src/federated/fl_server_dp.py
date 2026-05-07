# fl_server_dp.py
# ────────────────
# The DP federated server logic is fully implemented inside run_dp.py,
# which uses an in-process FedAvg loop with Opacus-wrapped DPClient objects.
#
# This file is intentionally minimal — import from run_dp.py if you need
# to reuse the fedavg() or run_round() helpers programmatically.

from src.federated.run_dp import fedavg, run_round  # noqa: F401
