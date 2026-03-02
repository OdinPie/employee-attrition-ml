import numpy as np
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

def add_constant(X):
    """Add intercept column for statsmodels Logit"""
    return sm.add_constant(X, has_constant='add')

def drop_high_vif(X, thresh=30.0):
    """
    Drop features with VIF > thresh
    Returns reduced X and list of kept column indices
    """
    X_reduced = X.copy()
    keep_indices = list(range(X.shape[1]))
    dropped = True
    while dropped:
        vif = [variance_inflation_factor(X_reduced, i) for i in range(X_reduced.shape[1])]
        max_vif = max(vif)
        if max_vif > thresh:
            max_index = vif.index(max_vif)
            X_reduced = np.delete(X_reduced, max_index, axis=1)
            del keep_indices[max_index]
        else:
            dropped = False
    return X_reduced, keep_indices

def select_significant_features(X, y, alpha=0.05):
    """
    Fit Logit model, drop features with p-value > alpha iteratively.
    Returns reduced X, list of significant column indices, and p-values.
    """
    X_const = add_constant(X)
    model = sm.Logit(y, X_const)
    result = model.fit(disp=False)

    p_values = result.pvalues
    sig_indices = [i for i, p in enumerate(p_values) if p < alpha]  # keep intercept + significant
    X_opt = X_const[:, sig_indices].astype(np.float64)

    return X_opt, sig_indices, p_values[sig_indices], result

def analyze_feature_importance(X_train, y_train, feature_names, output_file=None):
    """
    Analyze feature significance using Statsmodels Logit on training data.

    Args:
        X_train: Preprocessed training features
        y_train: Training target variable
        feature_names: Array of feature names
        output_file: Optional file path to save detailed report

    Returns:
        Dictionary with:
        - 'significant_features': List of feature names with p < 0.05
        - 'p_values': Array of p-values for all features
        - 'result': Statsmodels result object
    """
    try:
        X_train_const = sm.add_constant(X_train, has_constant='add')
        logit_model = sm.Logit(y_train, X_train_const)
        result = logit_model.fit(disp=False)

        p_values = result.pvalues[1:]  # Exclude intercept
        sig_mask = p_values < 0.05

        # Get significant features
        significant_features = feature_names[sig_mask]

        # Create detailed output
        if output_file:
            with open(output_file, "w") as f:
                f.write("="*70 + "\n")
                f.write("FEATURE SIGNIFICANCE ANALYSIS (Statsmodels Logit on Training Data)\n")
                f.write("="*70 + "\n\n")
                f.write(f"Total Features: {len(feature_names)}\n")
                f.write(f"Significant Features (p < 0.05): {len(significant_features)}\n\n")

                f.write("Significant Features:\n")
                f.write("-" * 70 + "\n")
                for feat_name in significant_features:
                    idx = np.where(feature_names == feat_name)[0][0]
                    f.write(f"  {feat_name:50s} (p-value: {p_values[idx]:.6f})\n")

                f.write("\n" + "-" * 70 + "\n")
                f.write("All Features (sorted by p-value):\n")
                f.write("-" * 70 + "\n")
                sorted_indices = np.argsort(p_values)
                for rank, idx in enumerate(sorted_indices, 1):
                    sig_marker = "***" if p_values[idx] < 0.05 else "   "
                    f.write(f"  {rank:3d}. {feature_names[idx]:50s} (p-value: {p_values[idx]:.6f}) {sig_marker}\n")

                f.write("\n" + "-" * 70 + "\n")
                f.write("Full Statsmodels Summary:\n")
                f.write("-" * 70 + "\n")
                f.write(result.summary().as_text())

        return {
            'significant_features': significant_features,
            'p_values': p_values,
            'result': result
        }

    except Exception as e:
        print(f"Warning: Could not perform feature significance analysis: {e}")
        return None
