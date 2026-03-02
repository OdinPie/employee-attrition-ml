# src/train.py
import yaml
import joblib
import argparse
import numpy as np
import csv

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score

from utils import set_seed
from data_loader import load_data
from preprocessing import build_preprocessor
from models import get_model
from cross_validation import cross_validate
from feature_selection import select_significant_features

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, required=True)
args = parser.parse_args()

config = yaml.safe_load(open(args.config))
set_seed(config["seed"])

# Load and preprocess data
df = load_data(config["data"]["path"])
X_df = df.drop("Attrition", axis=1)
y = (df["Attrition"] == "Yes").astype(int).values

preprocessor = build_preprocessor(df)
X = preprocessor.fit_transform(df)

# -------------------------
# Statsmodels standalone analysis
# -------------------------
X_stats, sig_indices, pvals, logit_model = select_significant_features(X, y)
print("Statsmodels significant feature indices:", sig_indices)
print("Corresponding p-values:", pvals)

# Optionally, save logit summary
with open("experiments/statsmodels_summary.txt", "w") as f:
    f.write(logit_model.summary().as_text())

# -------------------------
# Cross-validation and main sklearn model training
# -------------------------
model = get_model(config)

# Cross-validation selection
cv_auc = cross_validate(
    model, X, y,
    config["cross_validation"]["folds"],
    config["seed"],
    imbalance_method=config["imbalance"]["method"]
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=config["data"]["test_size"],
    stratify=y,
    random_state=config["seed"]
)

model.fit(X_train, y_train)
y_prob = model.predict_proba(X_test)[:,1]
y_pred = (y_prob >= 0.5).astype(int)

test_auc = roc_auc_score(y_test, y_prob)
test_f1 = f1_score(y_test, y_pred)

print(f"CV AUC: {cv_auc:.4f}")
print(f"Test AUC: {test_auc:.4f}")
print(f"Test F1: {test_f1:.4f}")

if config["logging"]["save_model"]:
    joblib.dump(model, "models/final_model.pkl")

if config["logging"]["save_logs"]:
    with open("experiments/logs.csv", "a") as f:
        writer = csv.writer(f)
        writer.writerow([
            config["model"]["type"],
            cv_auc,
            test_auc,
            test_f1,
            len(sig_indices)-1  # number of significant features (excluding intercept)
        ])