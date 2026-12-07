# M4 Edge Agents + Collaborative Decision Engine

## Objective
Implement three independent Edge Agents (Random Forest, Logistic Regression, Linear SVM) and a Collaborative Decision Engine for the Cloud-Assisted Adaptive Multi-Agent Intrusion Detection project.

## Edge Architecture
The edge module (`src/edge/`) contains:
- `base_agent.py`: A `BaseEdgeAgent` class defining common logic like loading models and applying shared preprocessing.
- `rf_agent.py`: `RandomForestAgent` returning probabilities.
- `lr_agent.py`: `LogisticRegressionAgent` returning probabilities.
- `svm_agent.py`: `LinearSVMAgent` returning a decision score (not a probability).
- `agent_result.py`: Standardized result dictionary/data structure.
- `collaborative_decision.py`: Engine to weigh inputs from eligible agents and determine the final outcome.
- `edge_ids.py`: The orchestrator that can run in `single_agent` or `collaborative` modes.

## Shared Preprocessing
All agents share the M3 `m3_median_imputer.joblib`. During inference, we call `imputer.transform(X)`. The input vector must match the 38 features used during M3 training precisely.

## Agent Result Format
Agents return a common format including:
- `agent`: Agent identifier.
- `prediction`: 0 or 1.
- `label`: "BENIGN" or "ATTACK".
- `score`: The model's raw output.
- `score_type`: "probability" or "decision_score".
- `uncertainty`: A calculated metric representing confidence.
- `status`: "success" or "failure".

## Collaboration Mechanism
The base paper's mechanism uses weighted sums of eligible agent predictions.

- **Weight Calculation**: $W_i = M_i / \sum(M_i)$, where $M_i$ is the agent's performance metric (F1).
- **$\alpha$ Threshold (0.6)**: The threshold for the final weighted sum to classify as ATTACK.
- **$\beta$ Threshold (0.9)**: Minimum required F1 metric for an agent to be considered eligible for the collaborative decision.

## F1-Based Agent Weights
The F1 values used for weights are retrieved from `results/m3_model_metrics.csv`:
- RF: 0.9918012972885862
- LR: 0.9879392510598687
- SVM: 0.987829378513919

## Uncertainty Mechanism
We calculate uncertainty as:
- RF/LR: $1 - \max(predicted\_class\_probability)$
- SVM: $1 / (1 + |decision\_score|)$

## Modes
- **Single Agent Mode**: Bypasses collaboration and outputs a single agent's raw result.
- **Collaborative Mode**: Runs all agents, applies $\beta$ filters, calculates weights, and outputs the final collaborative decision using the $\alpha$ threshold.

## Limitations
- Linear SVM outputs a decision function which cannot be strictly treated as probability. 
- Uncertainty threshold isn't rigorously calibrated yet; this is an experimental configuration for future phases.

## Tests
Tested via `pytest tests/test_m4.py`. Evaluates model loading, inference, score formatting, weight calculations, thresholds ($\alpha$, $\beta$), and graceful degradation when an agent fails.

## Demo Command
```bash
python scripts/demo_m4.py
```
