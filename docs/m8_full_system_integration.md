# M8: Full System Integration

## 1. Objective
The objective of M8 is to connect all previously built modules (M4-M7) into a single, cohesive orchestrator. This proves that the multi-agent distributed intrusion detection system is not just a collection of scripts, but a fully functional, end-to-end continuous architecture.

## 2. Why M8 Exists
Research implementations often suffer from fragmented scripts. M8 introduces the `FullSystemOrchestrator` to elegantly coordinate Edge Detection, Cloud Telemetry, Drift Monitoring, and Model Lifecycles through a unified interface.

## 3. Architecture
M8 implements the orchestrator pattern. It initializes all sub-components and controls the lifecycle flow without re-implementing their internal logic:
- **Edge IDS**: Handles the multi-agent detection (RF, LR, SVM).
- **Collaborative Decision**: Aggregates the edge agent predictions using configured alpha/beta thresholds.
- **Cloud Agent**: Receives telemetry and tracks active agents.
- **Adaptive Components**: Monitors drift and model degradation, controlling candidate training.
- **Lifecycle Manager**: Validates candidate models and controls artifact deployments and rollbacks.

## 4. End-to-End Data Flow
1. **IoT Traffic**: `process_event()` or `process_batch()` ingests raw 38-feature vectors.
2. **Edge Detection**: `EdgeIDS` queries RF, LR, and SVM agents.
3. **Collaboration**: Agents yielding sufficient confidence are weighted to form a final binary attack decision.
4. **Cloud Telemetry**: The orchestrator triggers `CloudAgent` to persist predictions and metadata.
5. **Adaptive Monitoring**: When requested via `run_adaptation_cycle()`, the system evaluates feature drift.
6. **Candidate Lifecycle**: If adaptation is triggered and enabled, candidates are trained and sent to M7 for validation.

## 5. Configuration
M8 uses `configs/m8_integration.yaml` to set top-level behavioral toggles for the system, defaulting to safe operations (e.g. `auto_deploy: false`).

## 6. Test Strategy
Tests (`test_m8_integration.py`) verify the orchestration layer, ensuring that events pass completely from edge to cloud, that batch processing respects deterministic boundaries, and that adaptive/rollback hooks operate seamlessly.

## 7. Security and Data Integrity
- The orchestrator validates that inputs meet the exact 38-feature requirement.
- The `test.parquet` dataset is completely excluded and shielded from the M8 workflows.

## 8. Research Reproducibility Notes
M8 is an integration layer built on top of the components initialized in M1-M7. It is inspired by the research paper "Cloud-Assisted Adaptive Multi-Agent Intrusion Detection for IoT Networks" but does not claim absolute identicality to their proprietary base environment.
