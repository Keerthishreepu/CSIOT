import logging
from typing import Dict, Any, List
from src.cloud.telemetry import TelemetryStore
from src.cloud.agent_registry import AgentRegistry

logger = logging.getLogger(__name__)

class CloudAgent:
    def __init__(self, telemetry_path: str = None):
        self.telemetry = TelemetryStore(telemetry_path)
        self.registry = AgentRegistry()
        
    def receive_edge_telemetry(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Receives telemetry from Edge IDS.
        Expected payload contains: timestamp, mode, final_prediction, final_label, 
        agents (list of agent results).
        """
        logger.info("Cloud Agent received edge telemetry.")
        
        # 1. Record raw event
        self.telemetry.record_event(payload)
        
        # 2. Update agent registry based on reported agents
        agents_data = payload.get("agents", [])
        if "agent_result" in payload:
            agents_data = [payload["agent_result"]]
            
        for agent_res in agents_data:
            agent_id = agent_res.get("agent")
            if agent_id:
                metadata = {
                    "model_version": agent_res.get("model_version"),
                    "last_prediction": agent_res.get("prediction"),
                    "last_score": agent_res.get("score"),
                    "last_uncertainty": agent_res.get("uncertainty"),
                    "error_message": agent_res.get("error_message")
                }
                status = "active" if agent_res.get("status") == "success" else "error"
                self.registry.update_agent_status(agent_id, metadata, status)
                
        return {"status": "success", "message": "Telemetry received and processed."}
        
    def get_system_status(self) -> Dict[str, Any]:
        """
        Provides a cloud-side analysis interface.
        """
        events = self.telemetry.get_all_events()
        total_events = len(events)
        
        attack_count = sum(1 for e in events if e.get("final_label") == "ATTACK")
        benign_count = sum(1 for e in events if e.get("final_label") == "BENIGN")
        
        return {
            "total_events": total_events,
            "attacks_detected": attack_count,
            "benign_detected": benign_count,
            "agents_registered": len(self.registry.get_all_agents()),
            "agents_status": self.registry.get_all_agents()
        }
        
    def trigger_model_update(self, agent_id: str, new_version: str) -> Dict[str, Any]:
        """
        A controlled mechanism for future model updates (M6/M7).
        """
        if agent_id not in self.registry.get_all_agents():
            return {"status": "error", "message": f"Agent {agent_id} not found."}
            
        # For M5, this is just a stub that logs the intent.
        logger.info(f"Cloud Agent signaling update for {agent_id} to version {new_version}")
        return {
            "status": "pending",
            "message": f"Update to version {new_version} scheduled for agent {agent_id}."
        }
