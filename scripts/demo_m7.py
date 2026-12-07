import os
import json
import yaml
from src.model_lifecycle.lifecycle_manager import LifecycleManager

def main():
    print("============================================================")
    print("M7 MODEL LIFECYCLE DEMO")
    print("============================================================")
    
    config_path = "configs/m7_model_lifecycle.yaml"
    manager = LifecycleManager(config_path)
    
    # 1. Register baselines
    manager.register_baseline_models()
    
    # 2. Process M6 Candidates
    process_res = manager.process_m6_candidates()
    manager.write_audit(process_res)
    
    registry = manager.registry.load_registry()
    
    print("\nCurrent registry:")
    print(f"RF: {len(registry.get('rf', {}).get('versions', []))} versions")
    print(f"LR: {len(registry.get('lr', {}).get('versions', []))} versions")
    print(f"SVM: {len(registry.get('svm', {}).get('versions', []))} versions")
    
    print("\nM6 adaptation status:")
    print("Adaptation required: " + ("NO" if process_res['status'] == "NO_CANDIDATE_AVAILABLE" else "YES"))
    print("Candidate available: " + ("YES" if process_res.get('candidate_available') else "NO"))
    
    print("\nValidation:")
    if process_res['status'] == "NO_CANDIDATE_AVAILABLE":
        print("NO CANDIDATE")
    else:
        for res in process_res.get('results', []):
            print(f"Candidate: {res['model']}")
            print(f"Validation status: {'PASSED' if res['passed'] else 'REJECTED'}")
            
    print("\nDeployment enabled:")
    print("YES" if manager.config['deployment']['enabled'] else "NO")
    
    print("\nCurrent active versions:")
    print(f"RF: {manager.registry.get_current_version('rf')}")
    print(f"LR: {manager.registry.get_current_version('lr')}")
    print(f"SVM: {manager.registry.get_current_version('svm')}")
    
    print("\nDeployment:")
    if process_res['status'] == "NO_CANDIDATE_AVAILABLE":
        print("NO CANDIDATE")
    elif not manager.config['deployment']['enabled']:
        print("NOT DEPLOYED")
    else:
        print("DEPLOYED" if process_res.get('candidate_deployed') else "NOT DEPLOYED")
        
    print("\nRollback:")
    print("AVAILABLE" if manager.config['rollback']['enabled'] else "NOT REQUIRED")
    
    print("\nFinal test used:")
    print("NO")
    print("============================================================")

if __name__ == "__main__":
    main()
