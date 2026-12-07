import yaml

class ModelValidator:
    def __init__(self, config_path="configs/m7_model_lifecycle.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

    def assert_m7_data_safety(self, path: str):
        if 'test.parquet' in path:
            raise RuntimeError(
                "M7 cannot use the final test dataset. "
                "Final evaluation is reserved for the final evaluation phase."
            )

    def validate_candidate(self, candidate_metrics: dict, current_metrics: dict) -> tuple[bool, list[str]]:
        val_conf = self.config['validation']
        
        c_f1 = candidate_metrics.get('candidate_f1', 0.0)
        c_prec = candidate_metrics.get('candidate_precision', 0.0)
        c_rec = candidate_metrics.get('candidate_recall', 0.0)
        
        curr_f1 = current_metrics.get('f1', 0.0)
        curr_prec = current_metrics.get('precision', 0.0)
        curr_rec = current_metrics.get('recall', 0.0)
        
        passed = True
        reasons = []
        
        if c_f1 < curr_f1 + val_conf['minimum_f1_improvement']:
            passed = False
            reasons.append(f"F1 improvement insufficient: {c_f1:.4f} < {curr_f1:.4f} + {val_conf['minimum_f1_improvement']}")
            
        if c_rec < curr_rec - val_conf['maximum_allowed_recall_drop']:
            passed = False
            reasons.append(f"Recall dropped too much: {c_rec:.4f} < {curr_rec:.4f} - {val_conf['maximum_allowed_recall_drop']}")
            
        if c_prec < curr_prec - val_conf['maximum_allowed_precision_drop']:
            passed = False
            reasons.append(f"Precision dropped too much: {c_prec:.4f} < {curr_prec:.4f} - {val_conf['maximum_allowed_precision_drop']}")
            
        if c_f1 < val_conf['minimum_candidate_f1']:
            passed = False
            reasons.append(f"F1 below absolute minimum: {c_f1:.4f} < {val_conf['minimum_candidate_f1']}")
            
        if passed:
            reasons.append("All deployment criteria met.")
            
        return passed, reasons
