# M5: Cloud Agent + Edge-Cloud Communication

## Objective
Implement a software-only Cloud Agent that communicates with the Edge IDS layer for the Cloud-Assisted Adaptive Multi-Agent Intrusion Detection project.

## Architecture
The system consists of the following components:
1. **Edge IDS (`src/edge/edge_ids.py`)**: Responsible for running RF, LR, and SVM agents and performing collaborative decision-making. Extended in M5 to use a `CloudClient`.
2. **Cloud Client (`src/edge/cloud_client.py`)**: A simulated communication interface running on the Edge that sends telemetry payloads to the Cloud Agent.
3. **Cloud Agent (`src/cloud/cloud_agent.py`)**: The central cloud component that processes telemetry, maintains the agent registry, and computes aggregate statistics.
4. **Telemetry Store (`src/cloud/telemetry.py`)**: Component of the Cloud Agent that logs telemetry locally to a file and keeps a history of events in memory.
5. **Agent Registry (`src/cloud/agent_registry.py`)**: Component of the Cloud Agent that maps each agent to its current status, metrics, and metadata.

## Relation to Base Paper
- **Base Paper Concept**: The original framework involves cloud agents providing global support to edge agents via direct communication and performance monitoring.
- **Our Implementation**: We built a software simulation of this cloud-side monitoring layer. It acts as the central hub that receives events (telemetry) from the Edge IDS and structures them into an agent registry.

## Functionality
- **Telemetry Collection**: The Edge IDS automatically dispatches its detection results (both single agent and collaborative modes) to the Cloud Agent.
- **Registry Management**: The Cloud Agent dynamically builds a view of all operational edge agents (e.g., `rf`, `lr`, `svm`) and records their latest predictions, scores, uncertainties, and statuses.
- **Aggregate Analytics**: The Cloud Agent can compute real-time system stats (e.g., `attacks_detected`, `benign_detected`).
- **Update Mechanism**: `trigger_model_update` serves as a stub for future phases (M6/M7) that will handle model rollbacks and adaptive retraining.

## Tests
Tested via `pytest tests/test_m5.py`. Ensures the telemetry store writes properly, the registry maintains accurate state, and the Edge-Cloud integration operates seamlessly.

## Demo
Run the demonstration script to simulate multiple detections and view the Cloud Agent's collected statistics:
```bash
python scripts/demo_m5.py
```
