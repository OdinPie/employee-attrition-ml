"""
Model Evaluation & Analysis Module

Comprehensive evaluation pipeline including:
- Error analysis
- Bias/fairness analysis
- Overfitting detection
- Feature ablation
- Model comparison
- Hyperparameter documentation
"""

import numpy as np
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from src.error_analysis import analyze_errors, print_error_analysis
from src.bias_analysis import analyze_demographic_fairness
from src.feature_ablation import ablate_features, print_ablation_results
from src.hyperparameter_tuning import print_hyperparameter_summary
from src.feature_selection import analyze_feature_importance


def evaluate_model(pipeline, x_test, y_test, x_train, y_train, feature_names,
                   cv_metrics, config):
    """
    Comprehensive model evaluation on test set.

    Args:
        pipeline: Trained sklearn Pipeline
        x_test: Test features (raw, not preprocessed)
        y_test: Test labels
        x_train: Training features (for preprocessing on test)
        y_train: Training labels
        feature_names: Feature names from preprocessor
        cv_metrics: Cross-validation metrics dict
        config: Configuration dict

    Returns:
        Dictionary with all evaluation results
    """
    # Predict on test set
    y_prob = pipeline.predict_proba(x_test)[:, 1]
    y_pred = pipeline.predict(x_test)

    # Calculate metrics
    test_metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_prob),
        'y_pred': y_pred,
        'y_prob': y_prob
    }

    print("\nTest Set Evaluation:")
    print("Accuracy :", round(test_metrics["accuracy"], 4))
    print("Precision:", round(test_metrics["precision"], 4))
    print("Recall   :", round(test_metrics["recall"], 4))
    print("F1 Score :", round(test_metrics["f1"], 4))
    print("ROC AUC  :", round(test_metrics["roc_auc"], 4))


    # Overfitting Check
    cv_auc = cv_metrics["roc_auc"]
    test_auc_value = test_metrics["roc_auc"]
    auc_gap = cv_auc - test_auc_value

    print("OVERFITTING CHECK: CV vs Test Gap")
    print(f"  CV ROC-AUC:    {cv_auc:.4f}")
    print(f"  Test ROC-AUC:  {test_auc_value:.4f}")
    print(f"  Gap:           {auc_gap:.4f}")
    if auc_gap < 0:
        print(f"  [OK] Test > CV: Good generalization (test better than CV)")
    elif auc_gap < 0.05:
        print(f"  [OK] Small gap: Good generalization")
    else:
        print(f"  [WARN] Large gap (>{auc_gap:.2f}): Possible overfitting")

    # Error Analysis
    error_analysis = analyze_errors(y_test, y_pred, y_prob)
    print_error_analysis(error_analysis)

    # Bias/Fairness Analysis
    X_test_preprocessed = pipeline.named_steps['preprocessor'].transform(x_test)
    fairness_analysis = analyze_demographic_fairness(y_test, y_pred, X_test_preprocessed, feature_names)

    # Feature Importance Analysis (on training data)
    X_train_preprocessed = pipeline.named_steps['preprocessor'].transform(x_train)
    importance = analyze_feature_importance(
        X_train_preprocessed,
        y_train,
        feature_names,
        output_file="experiments/feature_significance.txt" if config["logging"]["save_logs"] else None
    )

    if importance:
        print(f"Significant Features (p < 0.05): {len(importance['significant_features'])}/{len(feature_names)}")
        for feat in importance['significant_features']:
            print(f"  • {feat}")
    else:
        print("Feature Significance Analysis")
        print("  Could not perform feature significance analysis")

    # Feature Ablation (for significant features)
    try:
        if importance and len(importance['significant_features']) > 0:
            ablation = ablate_features(
                pipeline,
                X_test_preprocessed,
                y_test,
                importance['significant_features'],
                feature_names
            )
            print_ablation_results(ablation)

            if config["logging"]["save_logs"]:
                with open("experiments/feature_ablation.txt", "w") as f:
                    f.write("FEATURE ABLATION ANALYSIS\n")
                    f.write("="*70 + "\n")
                    f.write(f"Baseline ROC-AUC: {ablation['baseline_auc']:.4f}\n\n")
                    for feat, impact in ablation['feature_impacts'].items():
                        f.write(f"{feat}: AUC drop = {impact['auc_drop']:.4f}\n")
    except Exception as e:
        print(f"\nSkipping feature ablation (error: {type(e).__name__})")

    # Hyperparameter Documentation
    print_hyperparameter_summary(config["model"]["type"])

    # Save analysis reports
    if config["logging"]["save_logs"]:
        with open("experiments/fairness_analysis.txt", "w") as f:
            f.write("FAIRNESS & BIAS ANALYSIS\n")
            f.write("="*70 + "\n")
            for group, metrics in fairness_analysis.items():
                f.write(f"{group}: Actual={metrics['actual_rate']:.2%}, Pred={metrics['pred_rate']:.2%}\n")

        with open("experiments/evaluation_summary.txt", "w") as f:
            f.write("MODEL EVALUATION SUMMARY\n")
            f.write("="*70 + "\n\n")
            f.write("Test Set Metrics:\n")
            for metric_name, value in test_metrics.items():
                if not metric_name.startswith('y_'):
                    f.write(f"  {metric_name}: {value:.4f}\n")
            f.write(f"\nCV vs Test Gap (ROC-AUC): {auc_gap:.4f}\n")
            if auc_gap < 0:
                f.write("  Status: GOOD - Test > CV indicates good generalization\n")
            elif auc_gap < 0.05:
                f.write("  Status: GOOD - Small gap indicates good generalization\n")
            else:
                f.write(f"  Status: WARNING - Large gap (>{auc_gap:.2f}) indicates possible overfitting\n")

    return {
        'test_metrics': test_metrics,
        'cv_metrics': cv_metrics,
        'error_analysis': error_analysis,
        'fairness_analysis': fairness_analysis,
        'feature_importance': importance,
        'overfitting_gap': auc_gap
    }
