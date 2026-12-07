import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

class CloudClient:
    """
    Simulates the Edge-Cloud communication interface.
    In a real system, this would make HTTP/gRPC requests.
    """
    def __init__(self, cloud_agent_instance=None):
        self.cloud_agent_instance = cloud_agent_instance
        
    def send_telemetry(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self.cloud_agent_instance:
            try:
                response = self.cloud_agent_instance.receive_edge_telemetry(payload)
                return response
            except Exception as e:
                logger.error(f"Failed to send telemetry to cloud: {e}")
                return {"status": "error", "message": str(e)}
        else:
            logger.warning("Cloud client has no destination configured.")
            return {"status": "error", "message": "No cloud destination."}
