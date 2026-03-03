import yaml
import joblib
import argparse
import numpy as np
import csv
from sklearn.model_selection import train_test_split, cross_validate as sk_cross_validate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, make_scorer
from sklearn.pipeline import Pipeline

from src.utils import set_seed
from src.data_loader import load_data
from src.preprocessing import build_preprocessor
from src.models import get_model
from src.evaluate import evaluate_model

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, required=True)
parser.add_argument("--skip-eval", action="store_true", help="Skip evaluation step")
args = parser.parse_args()
config = yaml.safe_load(open(args.config))

set_seed(config["seed"])


df = load_data(config["data"]["path"])
x_df = df.drop("Attrition", axis=1)
y = (df["Attrition"] == "Yes").astype(int).values

preprocessor = build_preprocessor(x_df)
model = get_model(config)
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

# Define scoring metrics 
scoring = {
    "accuracy": make_scorer(accuracy_score),
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": make_scorer(roc_auc_score)
}

# Cross-validation on raw data

cv_results = sk_cross_validate(
    pipeline,
    x_df,
    y,
    cv=config["cross_validation"]["folds"],
    scoring=scoring,
    return_train_score=False
)

cv_metrics = {
    "accuracy": np.mean(cv_results["test_accuracy"]),
    "precision": np.mean(cv_results["test_precision"]),
    "recall": np.mean(cv_results["test_recall"]),
    "f1": np.mean(cv_results["test_f1"]),
    "roc_auc": np.mean(cv_results["test_roc_auc"])
}

print(f"{config['cross_validation']['folds']}-Fold Cross-Validation Results ({config['model']['type']}):")
print("Accuracy :", round(cv_metrics["accuracy"], 4))
print("Precision:", round(cv_metrics["precision"], 4))
print("Recall   :", round(cv_metrics["recall"], 4))
print("F1 Score :", round(cv_metrics["f1"], 4))
print("ROC AUC  :", round(cv_metrics["roc_auc"], 4))

# Train-test split for final model training and evaluation
x_train, x_test, y_train, y_test = train_test_split(
    x_df,
    y,
    test_size=config["data"]["test_size"],
    stratify=y,
    random_state=config["seed"]
)
print(f"Train set: {len(x_train)} samples ({len(x_train)/len(x_df)*100:.1f}%)")
print(f"Test set:  {len(x_test)} samples ({len(x_test)/len(x_df)*100:.1f}%)")

# fit the pipeline on training data only
pipeline.fit(x_train, y_train)
print("Pipeline training complete")

# Save model and logs

if config["logging"]["save_model"]:
    joblib.dump(pipeline, "models/final_pipeline.pkl")
    print("Saved: models/final_pipeline.pkl")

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
    print("Saved: experiments/logs.csv")

# Evaluation 
if not args.skip_eval:
    
    # Get feature names from preprocessor
    try:
        feature_names = pipeline.named_steps['preprocessor'].get_feature_names_out()
    except:
        X_train_preprocessed = pipeline.named_steps['preprocessor'].transform(x_train)
        feature_names = np.array([f"Feature_{i}" for i in range(X_train_preprocessed.shape[1])])

    # Run comprehensive evaluation
    evaluation_results = evaluate_model(
        pipeline, x_test, y_test, x_train, y_train, feature_names,
        cv_metrics, config
    )

