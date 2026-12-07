import os
import sys
import pandas as pd
import logging
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.cloud.cloud_agent import CloudAgent
from src.edge.cloud_client import CloudClient
from src.edge.edge_ids import EdgeIDS

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    print("="*50)
    print("M5 DEMO - CLOUD AGENT + EDGE-CLOUD COMMUNICATION")
    print("="*50)
    
    # 1. Initialize Cloud Agent
    logger.info("Initializing Cloud Agent...")
    cloud_agent = CloudAgent(telemetry_path="results/m5_telemetry_demo.jsonl")
    
    # 2. Initialize Cloud Client for Edge
    logger.info("Initializing Cloud Client...")
    cloud_client = CloudClient(cloud_agent_instance=cloud_agent)
    
    # 3. Initialize Edge IDS with Cloud Client
    logger.info("Initializing Edge IDS...")
    config_path = "configs/agent_performance.yaml"
    
    edge_ids = EdgeIDS(
        rf_model_path="models/edge/rf/random_forest_agent.joblib",
        lr_model_path="models/edge/lr/logistic_regression_agent.joblib",
        svm_model_path="models/edge/svm/svm_agent.joblib",
        imputer_path="models/preprocessing/m3_median_imputer.joblib",
        collab_config_path=config_path,
        mode="collaborative",
        cloud_client=cloud_client
    )
    
    # 4. Create synthetic samples (1 BENIGN, 1 ATTACK-like)
    features = [
        "Header_Length", "Protocol Type", "Time_To_Live", "Rate", "fin_flag_number",
        "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number",
        "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count", "fin_count",
        "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP",
        "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC", "Tot sum", "Min", "Max",
        "AVG", "Std", "Tot size", "IAT", "Variance"
    ]
    
    # Sample 1: Benign
    df1 = pd.DataFrame({f: [0.0] for f in features})
    
    # Sample 2: Attack (high rate)
    sample_data = {f: [0.0] for f in features}
    sample_data["Rate"] = [5000.0]
    sample_data["Time_To_Live"] = [128.0]
    df2 = pd.DataFrame(sample_data)
    
    logger.info("Running detection for Sample 1...")
    res1 = edge_ids.detect(df1)
    
    logger.info("Running detection for Sample 2...")
    res2 = edge_ids.detect(df2)
    
    print("\n" + "="*50)
    print("CLOUD SYSTEM STATUS (Post-Detection)")
    print("="*50)
    status = cloud_agent.get_system_status()
    print(json.dumps(status, indent=2))
    
    print("\n" + "="*50)
    print("TRIGGERING MODEL UPDATE (Stub)")
    print("="*50)
    update_res = cloud_agent.trigger_model_update("rf", "v2.0-beta")
    print(json.dumps(update_res, indent=2))
    
    print("\n" + "="*50)
    print("M5 DEMO COMPLETE")
    print("="*50)

if __name__ == "__main__":
    main()
