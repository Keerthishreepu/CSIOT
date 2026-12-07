# Cloud-Assisted Adaptive Multi-Agent Intrusion Detection for IoT Networks

## Research Problem
Modern IoT networks face emerging and evolving threats. Existing edge-based intrusion detection systems (IDS) lack the capability to adaptively detect model drift and dynamically retrain models without manual intervention.

## Base Paper
"Edge Multi-agent Intrusion Detection System Architecture for IoT Devices with Cloud Continuum" — IEEE 2024.
**BASE PAPER:** Edge-level multi-agent IDS.

## Proposed Architecture
**MY RESEARCH:** Cloud-assisted adaptive model updating.
An extension of the base paper's architecture by introducing a software-only cloud agent that:
- Receives edge-agent reports.
- Monitors model performance and detects drift.
- Retrains models dynamically.
- Validates candidate models and versions them.
- Deploys approved updates to edge agents and rollbacks if necessary.

## Dataset
CICIoT2023 - A comprehensive dataset of IoT network traffic. Used here to represent simulated IoT traffic.

## Research Objectives
- Reproduce the edge-level multi-agent IDS.
- Develop a software-only cloud agent for model lifecycle management.
- Implement adaptive retraining upon drift detection.
- Maintain research integrity and reproducible results.

## Technology Stack
- Python 3.11+
- pandas, numpy, scikit-learn
- fastapi, uvicorn
- pytest

## Project Structure
```
iot-mas-ids/
├── data/
├── models/
├── configs/
├── src/
├── scripts/
├── tests/
├── results/
├── api/
├── dashboard/
├── docs/
```

## Current Implementation Status
Milestone 1 (M1): Project setup and dataset analysis completed.

## How to install dependencies
```bash
python -m venv .venv
# On Windows: .venv\Scripts\activate
# On Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## How to run the project
```bash
python scripts/analyze_dataset.py
pytest tests/
```

## Research Integrity Notes
1. No physical IoT hardware is required (software-only).
2. Uses simulated IoT traffic from CICIoT2023.
3. No paid APIs or proprietary cloud services required.
4. Final test set is NEVER used for training, tuning, or selection.
5. All experiments use fixed random seeds for reproducibility.
