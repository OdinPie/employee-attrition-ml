import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score


def analyze_demographic_fairness(y_true, y_pred, X_preprocessed, feature_names, 
                                   demographic_feature_patterns=None):
    """
    Analyze model fairness across demographic groups.

    Args:
        y_true: Ground truth labels
        y_pred: Predictions
        X_preprocessed: Preprocessed feature matrix
        feature_names: Feature names from preprocessor
        demographic_feature_patterns: Dict of patterns to identify demographic features
            {'gender': 'cat__Gender', 'department': 'cat__Department'}

    Returns:
        Dictionary with fairness metrics per group
    """
    fairness_report = {}

    # Define demographic features if not provided
    if demographic_feature_patterns is None:
        demographic_feature_patterns = {
            'Department': ['cat__Department_Sales', 'cat__Department_Research & Development', 
                          'cat__Department_Human Resources'],
            'Age_Group': ['num__Age'],  # Will be binned
        }

    # Analyze by Department
    print("FAIRNESS & BIAS ANALYSIS:")

    print("\nAttrition Rate by Department:")

    dept_features = {
        'Sales': 'cat__Department_Sales',
        'R&D': 'cat__Department_Research & Development',
        'HR': 'cat__Department_Human Resources'
    }

    for dept_name, feat_pattern in dept_features.items():
        if any(feat_pattern == name for name in feature_names):
            feat_idx = np.where(feature_names == feat_pattern)[0]
            if len(feat_idx) > 0:
                idx = feat_idx[0]
                dept_mask = X_preprocessed[:, idx] > 0.5
                
                if np.sum(dept_mask) > 0:
                    dept_attrition_rate = np.mean(y_true[dept_mask])
                    dept_pred_positive = np.mean(y_pred[dept_mask])
                    
                    print(f"  {dept_name}:")
                    print(f"    Actual attrition rate: {dept_attrition_rate:.2%}")
                    print(f"    Model prediction rate: {dept_pred_positive:.2%}")
                    print(f"    Sample size: {np.sum(dept_mask)}")
                    
                    fairness_report[f'dept_{dept_name}'] = {
                        'actual_rate': dept_attrition_rate,
                        'pred_rate': dept_pred_positive,
                        'sample_size': np.sum(dept_mask)
                    }

    # Analyze by Age Group
    print("\nAttrition Rate by Age Group:")

    age_feat = 'num__Age'
    if any(age_feat == name for name in feature_names):
        age_idx = np.where(feature_names == age_feat)[0]
        if len(age_idx) > 0:
            idx = age_idx[0]
            age_data = X_preprocessed[:, idx]
            
            # Create age bins based on standardized values
            age_bins = [-np.inf, -0.5, 0.5, np.inf]
            age_labels = ['Young', 'Middle', 'Senior']
            age_groups = pd.cut(age_data, bins=age_bins, labels=age_labels)
            
            for age_label in age_labels:
                age_mask = age_groups == age_label
                if np.sum(age_mask) > 0:
                    age_attrition = np.mean(y_true[age_mask])
                    age_pred_positive = np.mean(y_pred[age_mask])
                    
                    print(f"  {age_label}:")
                    print(f"    Actual attrition rate: {age_attrition:.2%}")
                    print(f"    Model prediction rate: {age_pred_positive:.2%}")
                    print(f"    Sample size: {np.sum(age_mask)}")
                    
                    fairness_report[f'age_{age_label}'] = {
                        'actual_rate': age_attrition,
                        'pred_rate': age_pred_positive,
                        'sample_size': np.sum(age_mask)
                    }

    # Overall disparities
    print("\nDisparity Analysis:")

    if fairness_report:
        actual_rates = [v['actual_rate'] for v in fairness_report.values()]
        if len(actual_rates) > 1:
            max_disparity = max(actual_rates) - min(actual_rates)
            print(f"  Max attrition rate disparity: {max_disparity:.2%}")
            print(f"  WARNING - High disparity detected!" if max_disparity > 0.15 else 
                  f"  Disparity within acceptable range (<15%)")

    return fairness_report
