from typing import Dict, Any, List
import datetime

class AgentRegistry:
    def __init__(self):
        # Maps agent_id -> status info
        self.agents: Dict[str, Dict[str, Any]] = {}
        
    def update_agent_status(self, agent_id: str, metadata: Dict[str, Any], status: str = "active"):
        if agent_id not in self.agents:
            self.agents[agent_id] = {
                "created_at": datetime.datetime.now().isoformat(),
                "updates": 0
            }
        
        self.agents[agent_id].update({
            "last_seen": datetime.datetime.now().isoformat(),
            "status": status,
            "metadata": metadata
        })
        self.agents[agent_id]["updates"] += 1
        
    def get_agent_status(self, agent_id: str) -> Dict[str, Any]:
        return self.agents.get(agent_id, {})
        
    def get_all_agents(self) -> Dict[str, Dict[str, Any]]:
        return self.agents
