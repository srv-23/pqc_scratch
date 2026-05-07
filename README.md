# PQC-IoT Sentinel

> Post-Quantum Cryptography for Federated IoT Anomaly Detection  
> N-BaIoT Dataset · Thesis Project

---

## Project Structure

```
G:\scratch\
├── dashboard.py                  ← GUI launcher (run this first)
├── preprocess_nbaiot.py          ← Stage 1: raw → processed data
├── requirements.txt
├── N-BaIoT/
│   ├── raw/        <device>/benign/ + attack/   ← original CSVs (input)
│   ├── processed/  <device>/train,val,test,scaler  ← preprocessing output
│   └── fl_clients/ client_N__<device>/          ← FL-ready splits
└── src/
    ├── eda/            eda.py
    ├── preprocessing/  preprocessing.py
    ├── models/         baseline_autoencoder.py · local_validation.py
    ├── crypto/         pqc_utils.py
    ├── federated/      fl_client/server variants + runners
    ├── evaluation/     evaluation.py
    ├── finalize/       packaging.py
    ├── presentation/   thesis_packaging.py
    ├── writing/        thesis_outline.py
    └── viva/           viva_preparation.py
```

---

## Quick Start

```bash
pip install -r requirements.txt
python dashboard.py
```

Run stages **in order** using the dashboard's ▶ Run buttons.

---

## Pipeline Execution Order

| Stage | Script | Output |
|-------|--------|--------|
| 1 · Raw Preprocessing | `preprocess_nbaiot.py` | `N-BaIoT/processed/` + `fl_clients/` |
| 2 · EDA | `src/eda/eda.py` | `outputs/eda/` |
| 3 · Feature Engineering | `src/preprocessing/preprocessing.py` | `outputs/final_processed/` |
| 4 · Train Autoencoder | `src/models/baseline_autoencoder.py` | `outputs/phase5_autoencoder/` |
| 5 · Local Validation | `src/models/local_validation.py` | `outputs/phase6_local/` |
| 6 · Federated (Base) | `src/federated/run_federation.py` | `outputs/fl_logs/` |
| 7 · Federated + PQC | `src/federated/run_pqc.py` | `outputs/pqc_logs/` |
| 8 · Federated + DP | `src/federated/run_dp.py` | `outputs/dp_logs/` |
| 9 · Robustness | `src/federated/run_robust.py` | `outputs/robust_logs/` |
| 10 · Evaluation | `src/evaluation/evaluation.py` | `outputs/phase11_evaluation/` |
| 11 · Finalize | `src/finalize/packaging.py` | `outputs/phase11_final/` |
| 12 · Thesis Figures | `src/presentation/thesis_packaging.py` | `outputs/phase12_thesis/` |

---

## Key Design Decisions

- **Binary classification**: `label=0` (benign), `label=1` (attack)
- **Anomaly detection**: Autoencoder trained on benign-only data; reconstruction error threshold
- **No data leakage**: Scaler fitted on benign train rows only
- **Shared feature columns**: All 5 FL clients aligned to the same feature list
- **PQC**: Kyber512 (weight encryption) + Dilithium2 (signature) via `dilithium-py` / `liboqs`
- **DP**: Opacus `PrivacyEngine` with per-round ε tracking
- **Robustness**: FedAvg · Coordinate-Median · Krum · Reputation-weighted FedAvg

---

## Reproducibility

All scripts use `RANDOM_STATE = 42` or `RANDOM_SEED = 42`.  
Run stages in the order listed above for fully reproducible results.

```bash
python preprocess_nbaiot.py   # must run from G:\scratch\
python src/eda/eda.py
python src/preprocessing/preprocessing.py
...
```

Or use `python dashboard.py` for the GUI.
