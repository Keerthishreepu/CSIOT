import json
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

class TelemetryStore:
    def __init__(self, storage_path: str = None):
        self.storage_path = storage_path
        self.events: List[Dict[str, Any]] = []
        
    def record_event(self, event: Dict[str, Any]):
        self.events.append(event)
        if self.storage_path:
            self._save_to_disk(event)
            
    def _save_to_disk(self, event: Dict[str, Any]):
        try:
            # Append as JSON lines for simplicity
            with open(self.storage_path, 'a') as f:
                f.write(json.dumps(event) + "\n")
        except Exception as e:
            logger.error(f"Failed to save telemetry event: {e}")
            
    def get_all_events(self) -> List[Dict[str, Any]]:
        return self.events
        
    def clear(self):
        self.events = []
        if self.storage_path:
            try:
                open(self.storage_path, 'w').close()
            except:
                pass
