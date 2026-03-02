# src/cross_validation.py
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
import numpy as np

def cross_validate(model, X, y, folds, seed, imbalance_method="none"):
    """
    Stratified K-fold CV with optional imbalance handling.
    
    Returns a dict of mean metrics across folds.
    """
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    accs, precs, recalls, f1s, aucs = [], [], [], [], []

    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)

        # Handle imbalance
        if imbalance_method == "smote":
            sm = SMOTE(random_state=seed)
            X_train, y_train = sm.fit_resample(X_train, y_train)
        elif imbalance_method == "class_weight":
            pass  # already handled in model

        # Fit model
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        y_prob = model.predict_proba(X_val)[:, 1]

        # Store metrics
        accs.append(accuracy_score(y_val, y_pred))
        precs.append(precision_score(y_val, y_pred))
        recalls.append(recall_score(y_val, y_pred))
        f1s.append(f1_score(y_val, y_pred))
        aucs.append(roc_auc_score(y_val, y_prob))
    test_cm = confusion_matrix(y_val, y_pred)
    print("Confusion Matrix:\n", test_cm)

    return {
        "accuracy": np.mean(accs),
        "precision": np.mean(precs),
        "recall": np.mean(recalls),
        "f1": np.mean(f1s),
        "roc_auc": np.mean(aucs)
    }