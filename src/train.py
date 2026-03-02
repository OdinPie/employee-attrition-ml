# src/train.py
import yaml
import joblib
import argparse
import numpy as np
import csv
from sklearn.model_selection import train_test_split, cross_validate as sk_cross_validate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, make_scorer
from sklearn.pipeline import Pipeline
from src.utils import set_seed
from src.data_loader import load_data
from src.preprocessing import build_preprocessor
from src.models import get_model
from src.feature_selection import analyze_feature_importance

# ------------------------
# Parse config
# ------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, required=True)
args = parser.parse_args()
config = yaml.safe_load(open(args.config))

set_seed(config["seed"])

# ------------------------
# Load data (no preprocessing yet)
# ------------------------
df = load_data(config["data"]["path"])
x_df = df.drop("Attrition", axis=1)
y = (df["Attrition"] == "Yes").astype(int).values

# ------------------------
# Create pipeline: preprocessor + model
# ------------------------
preprocessor = build_preprocessor(x_df)
model = get_model(config)
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

# Define scoring metrics (avoid data leakage with Pipeline)
scoring = {
    "accuracy": make_scorer(accuracy_score),
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": make_scorer(roc_auc_score)
}

# ------------------------
# Cross-validation on raw data
# (Pipeline ensures proper preprocessing inside each fold)
# ------------------------
cv_results = sk_cross_validate(
    pipeline,
    x_df,
    y,
    cv=config["cross_validation"]["folds"],
    scoring=scoring,
    return_train_score=False
)

# Extract mean metrics
cv_metrics = {
    "accuracy": np.mean(cv_results["test_accuracy"]),
    "precision": np.mean(cv_results["test_precision"]),
    "recall": np.mean(cv_results["test_recall"]),
    "f1": np.mean(cv_results["test_f1"]),
    "roc_auc": np.mean(cv_results["test_roc_auc"])
}

print(f"10-Fold Cross-Validation Results ({config['model']['type']}):")
print("Accuracy :", round(cv_metrics["accuracy"], 4))
print("Precision:", round(cv_metrics["precision"], 4))
print("Recall   :", round(cv_metrics["recall"], 4))
print("F1 Score :", round(cv_metrics["f1"], 4))
print("ROC AUC  :", round(cv_metrics["roc_auc"], 4))

# ------------------------
# Train-test split for final evaluation on raw data
# (Pipeline will preprocess each split separately)
# ------------------------
x_train, x_test, y_train, y_test = train_test_split(
    x_df,
    y,
    test_size=config["data"]["test_size"],
    stratify=y,
    random_state=config["seed"]
)

# Fit pipeline on training data only
# (Preprocessing is isolated to training data)
pipeline.fit(x_train, y_train)

# Predict on test data using the trained pipeline
y_prob = pipeline.predict_proba(x_test)[:, 1]
y_pred = pipeline.predict(x_test)

# ------------------------
# Feature Importance Analysis
# (Statsmodels on training data only - for insights, not classification)
# ------------------------
X_train_preprocessed = pipeline.named_steps['preprocessor'].transform(x_train)
try:
    feature_names = pipeline.named_steps['preprocessor'].get_feature_names_out()
except:
    feature_names = np.array([f"Feature_{i}" for i in range(X_train_preprocessed.shape[1])])

importance = analyze_feature_importance(
    X_train_preprocessed,
    y_train,
    feature_names,
    output_file="experiments/feature_significance.txt" if config["logging"]["save_logs"] else None
)

if importance:
    print("\n" + "="*70)
    print(f"Significant Features (p < 0.05): {len(importance['significant_features'])}/{len(feature_names)}")
    print("="*70)
    for feat in importance['significant_features']:
        print(f"  • {feat}")



# ------------------------
# Test set evaluation
# ------------------------
test_acc = accuracy_score(y_test, y_pred)
test_prec = precision_score(y_test, y_pred)
test_rec = recall_score(y_test, y_pred)
test_f1 = f1_score(y_test, y_pred)
test_auc = roc_auc_score(y_test, y_prob)
test_cm = confusion_matrix(y_test, y_pred)

print("\nTest Set Evaluation:")
print("Accuracy :", round(test_acc, 4))
print("Precision:", round(test_prec, 4))
print("Recall   :", round(test_rec, 4))
print("F1 Score :", round(test_f1, 4))
print("ROC AUC  :", round(test_auc, 4))
print("Confusion Matrix:\n", test_cm)

# ------------------------
# Save model and logs
# ------------------------
if config["logging"]["save_model"]:
    joblib.dump(model, "models/final_model.pkl")

if config["logging"]["save_logs"]:
    with open("experiments/logs.csv", "a") as f:
        writer = csv.writer(f)
        writer.writerow([
            config["model"]["type"],
            cv_metrics["accuracy"],
            cv_metrics["precision"],
            cv_metrics["recall"],
            cv_metrics["f1"],
            cv_metrics["roc_auc"],
        ])