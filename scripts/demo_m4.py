import os
import sys
import json
import pandas as pd
import logging

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.edge.edge_ids import EdgeIDS

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    logger.info("Starting M4 Edge Agents Demonstration")
    
    config_path = "configs/agent_performance.yaml"
    
    # Initialize EdgeIDS in collaborative mode
    logger.info("Initializing Edge IDS...")
    edge_ids = EdgeIDS(
        rf_model_path="models/edge/rf/random_forest_agent.joblib",
        lr_model_path="models/edge/lr/logistic_regression_agent.joblib",
        svm_model_path="models/edge/svm/svm_agent.joblib",
        imputer_path="models/preprocessing/m3_median_imputer.joblib",
        collab_config_path=config_path,
        mode="collaborative"
    )
    
    # Create a synthetic sample mimicking some valid feature vector
    features = [
        "Header_Length", "Protocol Type", "Time_To_Live", "Rate", "fin_flag_number",
        "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number",
        "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count", "fin_count",
        "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP",
        "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC", "Tot sum", "Min", "Max",
        "AVG", "Std", "Tot size", "IAT", "Variance"
    ]
    
    # Make up a synthetic attack sample (e.g., high rate)
    sample_data = {f: [0.0] for f in features}
    sample_data["Rate"] = [1000.0]
    sample_data["Time_To_Live"] = [64.0]
    sample_data["Protocol Type"] = [6.0] # TCP
    
    df = pd.DataFrame(sample_data)
    
    logger.info("Running detection...")
    result = edge_ids.detect(df)
    
    print("\n" + "="*50)
    print("M4 COLLABORATIVE DECISION RESULT")
    print("="*50)
    
    print(f"\nFinal Prediction: {result['final_prediction']}")
    print(f"Final Label:      {result['final_label']}")
    if 'weighted_score' in result and result['weighted_score'] is not None:
        print(f"Weighted Score:   {result['weighted_score']:.4f}")
    
    print("\n--- Agent Results ---")
    for agent_res in result.get("agents", []):
        print(f"Agent {agent_res['agent'].upper()}:")
        print(f"  Prediction: {agent_res['prediction']} ({agent_res['label']})")
        print(f"  Score:      {agent_res['score']:.4f} ({agent_res['score_type']})")
        
        uncertainty = agent_res.get('uncertainty')
        if uncertainty is not None:
            print(f"  Uncertainty:{uncertainty:.4f}")
        else:
            print(f"  Uncertainty:N/A")
            
        print(f"  Status:     {agent_res['status']}")
        if agent_res.get('error_message'):
            print(f"  Error:      {agent_res['error_message']}")
        print()
        
    print("--- Collaboration Details ---")
    collab = result.get("collaboration_details", {})
    if collab:
        print(f"Eligible Agents: {collab.get('eligible_agents')}")
        print("Weights:")
        for a, w in collab.get('weights', {}).items():
            print(f"  {a.upper()}: {w:.4f}")
    else:
        print("No collaboration details available (maybe failed or single agent mode).")
        
    print("\n" + "="*50)
    
if __name__ == "__main__":
    main()
