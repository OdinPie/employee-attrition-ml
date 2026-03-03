"""
Feature Ablation Analysis

Tests impact of removing significant features on model performance.
Demonstrates importance of identified features.
"""

import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score


def ablate_features(model, X_test, y_test, significant_features, feature_names):
    """
    Perform feature ablation: measure impact of removing each significant feature.

    Args:
        model: Trained model with predict_proba method
        X_test: Test feature matrix
        y_test: Test labels
        significant_features: Array of significant feature names
        feature_names: All feature names

    Returns:
        Dictionary with ablation results
    """
    baseline_proba = model.predict_proba(X_test)[:, 1]
    baseline_auc = roc_auc_score(y_test, baseline_proba)
    baseline_f1 = f1_score(y_test, model.predict(X_test))

    ablation_results = {
        'baseline_auc': baseline_auc,
        'baseline_f1': baseline_f1,
        'feature_impacts': {}
    }

    for feat in significant_features:
        # Find feature index
        feat_idx = np.where(feature_names == feat)[0]
        if len(feat_idx) == 0:
            continue

        idx = feat_idx[0]

        # Create feature matrix with this feature set to 0 (ablated)
        X_ablated = X_test.copy()
        X_ablated[:, idx] = 0

        # Evaluate with ablated feature
        proba_ablated = model.predict_proba(X_ablated)[:, 1]
        auc_ablated = roc_auc_score(y_test, proba_ablated)
        f1_ablated = f1_score(y_test, (proba_ablated >= 0.5).astype(int))

        # Calculate impact
        auc_drop = baseline_auc - auc_ablated
        f1_drop = baseline_f1 - f1_ablated

        ablation_results['feature_impacts'][feat] = {
            'auc_drop': auc_drop,
            'f1_drop': f1_drop,
            'auc_with_ablation': auc_ablated
        }

    return ablation_results


def print_ablation_results(ablation_results):
    """Print formatted feature ablation report."""
    print("\n" + "="*70)
    print("FEATURE ABLATION ANALYSIS")
    print("="*70)

    print(f"\nBaseline Performance (all features):")
    print(f"  ROC-AUC: {ablation_results['baseline_auc']:.4f}")
    print(f"  F1-Score: {ablation_results['baseline_f1']:.4f}")

    print("\nImpact of Removing Each Significant Feature:")
    print("-" * 70)
    print(f"{'Feature':<50} {'AUC Drop':<12} {'F1 Drop':<12}")
    print("-" * 70)

    # Sort by impact
    sorted_impacts = sorted(
        ablation_results['feature_impacts'].items(),
        key=lambda x: x[1]['auc_drop'],
        reverse=True
    )

    for feat, impact in sorted_impacts:
        print(f"{feat:<50} {impact['auc_drop']:>10.4f}  {impact['f1_drop']:>10.4f}")

    print("\nInterpretation:")
    max_drop = max([v['auc_drop'] for v in ablation_results['feature_impacts'].values()])
    min_drop = min([v['auc_drop'] for v in ablation_results['feature_impacts'].values()])

    print(f"  Biggest impact: {max_drop:.4f} AUC drop ")
    print(f"  Smallest impact: {min_drop:.4f} AUC drop")
