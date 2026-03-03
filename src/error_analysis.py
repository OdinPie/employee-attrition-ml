import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report


def analyze_errors(y_true, y_pred, y_prob, feature_names=None, X=None):
    """
    Perform detailed error analysis.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_prob: Prediction probabilities
        feature_names: Feature names (optional)
        X: Feature data (optional)

    Returns:
        Dictionary with error metrics and analysis
    """
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    total = len(y_true)
    misclassified_mask = y_true != y_pred

    analysis = {
        'confusion_matrix': cm,
        'true_negatives': tn,
        'false_positives': fp,
        'false_negatives': fn,
        'true_positives': tp,
        'total_misclassified': np.sum(misclassified_mask),
        'misclassification_rate': np.sum(misclassified_mask) / total,
        'fpr': fp / (fp + tn) if (fp + tn) > 0 else 0,
        'fnr': fn / (fn + tp) if (fn + tp) > 0 else 0,
        'specificity': tn / (tn + fp),
        'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 1,
    }

    analysis['classification_report'] = classification_report(
        y_true, y_pred, target_names=['No Attrition', 'Attrition'], output_dict=True
    )

    if len(y_prob.shape) == 1:
        misclassified_probs = y_prob[misclassified_mask]
    else:
        misclassified_probs = y_prob[misclassified_mask, 1]

    analysis['avg_confidence_misclassified'] = np.mean(
        np.abs(misclassified_probs - y_true[misclassified_mask])
    ) if len(misclassified_probs) > 0 else 0

    return analysis


def print_error_analysis(analysis):
    """Print formatted error analysis report."""
    print("\n" + "="*70)
    print("ERROR ANALYSIS REPORT")
    print("="*70)

    print(f"\nConfusion Matrix:")
    print(f"  True Negatives (Correct, predicted No):     {analysis['true_negatives']:4d}")
    print(f"  False Positives (Error, predicted Yes):     {analysis['false_positives']:4d}")
    print(f"  False Negatives (Error, predicted No):      {analysis['false_negatives']:4d}")
    print(f"  True Positives (Correct, predicted Yes):    {analysis['true_positives']:4d}")

    total = analysis['true_negatives'] + analysis['false_positives'] + \
            analysis['false_negatives'] + analysis['true_positives']

    print(f"\nError Breakdown:")
    print(f"  Total Misclassified: {analysis['total_misclassified']}/{total} ({analysis['misclassification_rate']:.2%})")
    print(f"  Type I Error (False Positive Rate): {analysis['fpr']:.4f}")
    print(f"  Type II Error (False Negative Rate): {analysis['fnr']:.4f}")

    print(f"\nModel Performance:")
    print(f"  Sensitivity (Recall): {analysis['sensitivity']:.4f} - Correctly identifies attrition")
    print(f"  Specificity: {analysis['specificity']:.4f} - Correctly identifies non-attrition")

    print(f"\nPer-Class Metrics:")
    for label in ['No Attrition', 'Attrition']:
        metrics = analysis['classification_report'][label]
        print(f"  {label}:")
        print(f"    Precision: {metrics['precision']:.4f}")
        print(f"    Recall:    {metrics['recall']:.4f}")
        print(f"    F1-Score:  {metrics['f1-score']:.4f}")

    print("\nFailure Mode Analysis:")
    if analysis['false_negatives'] > analysis['false_positives']:
        print("  [WARN] Primary Failure: Model MISSES attritions (High FN)")
    elif analysis['false_positives'] > analysis['false_negatives']:
        print("  [WARN] Primary Failure: Model OVER-PREDICTS attrition (High FP)")
    else:
        print("  [OK] FP and FN balanced - threshold is appropriate")