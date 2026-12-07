import yaml
import json
import os
from datetime import datetime

class AdaptationManager:
    def __init__(self, config_path="configs/m6_adaptation.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

    def evaluate_adaptation_trigger(self, drift_summary, performance_comparison):
        trigger_reasons = []
        
        frac_drift = drift_summary.get('percentage_of_features_with_drift', 0)
        if frac_drift >= self.config['drift']['drift_feature_fraction_threshold']:
            trigger_reasons.append(f"Substantial drift: {frac_drift*100:.1f}% of features drifted.")
            
        f1_deg_thresh = self.config['performance']['f1_degradation_threshold']
        for comp in performance_comparison:
            if comp['f1_change'] <= -f1_deg_thresh:
                trigger_reasons.append(f"Performance degradation in {comp['model']}: F1 changed by {comp['f1_change']:.4f}")
                
        adaptation_required = len(trigger_reasons) > 0
        return adaptation_required, trigger_reasons

    def select_candidate(self, candidate_metrics, current_metrics):
        min_f1_improvement = self.config['adaptation']['minimum_f1_improvement']
        max_recall_drop = self.config['adaptation']['maximum_allowed_recall_drop']
        
        selected = "NONE"
        best_f1_improvement = min_f1_improvement
        
        for cand in candidate_metrics:
            curr = next((c for c in current_metrics if c['model'] == cand['model']), None)
            if not curr:
                cand['f1_change'] = 0.0
                cand['recall_change'] = 0.0
                cand['precision_change'] = 0.0
                cand['candidate_selected'] = False
                continue
                
            f1_diff = cand['candidate_f1'] - curr['f1']
            rec_diff = cand['candidate_recall'] - curr['recall']
            
            cand['current_f1'] = curr['f1']
            cand['f1_change'] = f1_diff
            
            cand['current_precision'] = curr['precision']
            cand['precision_change'] = cand['candidate_precision'] - curr['precision']
            
            cand['current_recall'] = curr['recall']
            cand['recall_change'] = rec_diff
            
            cand['candidate_selected'] = False
            
            if f1_diff >= best_f1_improvement and rec_diff >= -max_recall_drop:
                best_f1_improvement = f1_diff
                selected = cand['model']
                
        if selected != "NONE":
            for cand in candidate_metrics:
                if cand['model'] == selected:
                    cand['candidate_selected'] = True
                    
        return selected

    def record_history(self, record, history_path):
        os.makedirs(os.path.dirname(history_path), exist_ok=True)
        record['timestamp'] = datetime.now().isoformat()
        record['deployment_status'] = "NOT_DEPLOYED"
        
        history = []
        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                history = json.load(f)
                
        history.append(record)
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=4)
