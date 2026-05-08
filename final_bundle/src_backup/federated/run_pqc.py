"""
run_pqc.py  —  PQC Federation launcher.

fl_server_pqc.py is a self-contained in-process simulation —
it creates all client objects internally and runs the full
Kyber+Dilithium secured federation loop without any gRPC.

This script simply delegates to it.
"""

import os
import runpy
import sys

if __name__ == "__main__":
    server_script = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "fl_server_pqc.py"
    )
    # Run fl_server_pqc.py as __main__ — it handles everything internally
    runpy.run_path(server_script, run_name="__main__")
