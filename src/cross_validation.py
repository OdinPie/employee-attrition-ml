# src/cross_validation.py
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from imblearn.over_sampling import SMOTE
import numpy as np

def cross_validate(model, X, y, folds, seed, imbalance_method="none"):
    """
    Perform stratified K-fold cross-validation with optional imbalance handling.
    
    Parameters:
    - model: sklearn-compatible classifier
    - X, y: features and labels
    - folds: int, number of folds
    - seed: random seed for reproducibility
    - imbalance_method: "none", "smote", or "class_weight"
    
    Returns:
    - mean ROC-AUC across folds
    """
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    aucs = []

    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # -------------------------
        # Handle class imbalance
        # -------------------------
        if imbalance_method == "smote":
            sm = SMOTE(random_state=seed)
            X_train, y_train = sm.fit_resample(X_train, y_train)
        elif imbalance_method == "class_weight":
            # Only works for models that support class_weight param
            # Already set in get_model, so nothing to do here
            pass

        # Fit model
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_val)[:,1]

        auc = roc_auc_score(y_val, y_prob)
        aucs.append(auc)

    return np.mean(aucs)