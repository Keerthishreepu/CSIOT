import pandas as pd
import json
import os
import yaml

from src.adaptive.drift_detector import DriftDetector
from src.adaptive.performance_monitor import PerformanceMonitor
from src.adaptive.adaptation_manager import AdaptationManager
from src.adaptive.candidate_trainer import CandidateTrainer

def main():
    print("============================================================")
    print("M6 ADAPTIVE IDS DEMO")
    print("============================================================")
    
    config_path = "configs/m6_adaptation.yaml"
    detector = DriftDetector(config_path)
    monitor = PerformanceMonitor(config_path)
    manager = AdaptationManager(config_path)
    trainer = CandidateTrainer(config_path)
    
    # 1. Load data
    train_path = "data/processed/train/train.parquet"
    update_path = "data/processed/update/update.parquet"
    
    ref_df = detector.get_reference_data(train_path)
    upd_df = pd.read_parquet(update_path)
    
    print(f"\nReference samples: {len(ref_df)}")
    print(f"Update samples: {len(upd_df)}")
    
    # Check features 
    features = [c for c in upd_df.columns if c not in ['binary_label', 'Label', 'Number']]
    
    # 2. Drift
    drift_metrics, drift_summary = detector.detect_drift(ref_df, upd_df, features)
    
    print(f"\nDrift:")
    print(f"Features with drift: {drift_summary['number_of_features_with_drift']}")
    print(f"Mean PSI: {drift_summary['mean_psi']:.4f}")
    
    # Save drift results
    os.makedirs('results/m6', exist_ok=True)
    pd.DataFrame(drift_metrics).to_csv('results/m6/drift_metrics.csv', index=False)
    with open('results/m6/drift_metrics.json', 'w') as f:
        json.dump(drift_summary, f, indent=4)
        
    detector.plot_psi(drift_metrics, 'results/m6/figures/psi_distribution.png')
    
    # 3. Performance Monitoring
    model_paths = {
        'Random Forest': 'models/edge/rf/random_forest_agent.joblib',
        'Logistic Regression': 'models/edge/lr/logistic_regression_agent.joblib',
        'Linear SVM': 'models/edge/svm/svm_agent.joblib'
    }
    
    X_upd = upd_df[features]
    y_upd = upd_df['binary_label']
    
    imputer_path = 'models/preprocessing/m3_median_imputer.joblib'
    if os.path.exists(imputer_path):
        import joblib
        imputer = joblib.load(imputer_path)
        X_upd_proc = pd.DataFrame(imputer.transform(X_upd), columns=features, index=X_upd.index)
    else:
        X_upd_proc = X_upd
        
    perf_results = monitor.evaluate_models(X_upd_proc, y_upd, model_paths)
    pd.DataFrame(perf_results).to_csv('results/m6/performance_metrics.csv', index=False)
    
    print(f"\nCurrent model performance:")
    for r in perf_results:
        print(f"{r['model']} F1: {r['f1']:.4f}")
        
    baseline_path = 'results/m3_model_metrics.csv'
    perf_comparison = monitor.compare_with_baseline(perf_results, baseline_path)
    
    # 4. Adaptation Decision
    adaptation_required, reasons = manager.evaluate_adaptation_trigger(drift_summary, perf_comparison)
    print(f"\nAdaptation required:")
    print("YES" if adaptation_required else "NO")
    if adaptation_required:
        for r in reasons:
            print(f"  - {r}")
            
    # 5. Retraining
    print(f"\nCandidate training:")
    print("YES" if adaptation_required else "NO")
    
    selected_candidate = "NONE"
    cand_metrics = []
    
    if adaptation_required:
        X_train, X_val, y_train, y_val = trainer.split_data(upd_df)
        X_t_p, X_v_p = trainer.preprocess_data(X_train, X_val, imputer_path)
        cand_metrics, trained_models = trainer.train_and_evaluate(X_t_p, y_train, X_v_p, y_val)
        
        trainer.save_candidates(trained_models)
        selected_candidate = manager.select_candidate(cand_metrics, perf_results)
        pd.DataFrame(cand_metrics).to_csv('results/m6/candidate_model_metrics.csv', index=False)
        
    print(f"\nCandidate results:")
    if cand_metrics:
        for r in cand_metrics:
            print(f"{r['model']} candidate F1: {r['candidate_f1']:.4f}")
    else:
        print("No candidates trained.")
        
    print(f"\nSelected candidate:")
    print(selected_candidate)
    
    print(f"\nDeployment:")
    print("NOT DEPLOYED")
    
    print(f"\nFinal test used:")
    print("NO")
    
    # 6. Save Audit & History
    audit = {
        'dataset_used': ['update.parquet', 'train.parquet (sample)'],
        'dataset_excluded': ['test.parquet'],
        'feature_count': len(features),
        'reference_sample_size': len(ref_df),
        'update_sample_size': len(upd_df),
        'drift_methods': ['PSI', 'KS Test'],
        'performance_baseline_source': baseline_path,
        'adaptation_trigger': 'drift + performance_degradation',
        'candidate_training_split': manager.config['adaptation']['validation_size'],
        'candidate_selection_rule': 'f1_improvement > min_f1 AND recall_drop <= max_drop',
        'deployment_status': 'NOT_DEPLOYED',
        'final_test_used': False,
        'final_test_modified': False,
        'existing_models_overwritten': False
    }
    with open('results/m6/m6_audit.json', 'w') as f:
        json.dump(audit, f, indent=4)
        
    history_record = {
        'reference_data_description': f"Sample of {len(ref_df)} from train.parquet",
        'update_data_description': f"Full update.parquet ({len(upd_df)} rows)",
        'drift_detected': drift_summary['percentage_of_features_with_drift'] >= manager.config['drift']['drift_feature_fraction_threshold'],
        'performance_degradation_detected': any(c['f1_change'] <= -manager.config['performance']['f1_degradation_threshold'] for c in perf_comparison),
        'adaptation_triggered': adaptation_required,
        'models_retrained': adaptation_required,
        'candidate_results': cand_metrics,
        'selected_candidate': selected_candidate,
        'deployment_status': 'NOT_DEPLOYED'
    }
    manager.record_history(history_record, 'results/m6/adaptation_history.json')

if __name__ == "__main__":
    main()
