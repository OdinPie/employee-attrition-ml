import sys
import os
from pathlib import Path

# Add parent directory to path so src module can be imported
sys.path.insert(0, str(Path(__file__).parent.parent))
import yaml
import joblib
import argparse
import numpy as np
import csv
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
import time 
from src.utils import set_seed
from src.data_loader import load_data
from src.preprocessing import build_preprocessor
from src.models import get_tuned_model
from src.evaluate import evaluate_model


parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, required=True)
parser.add_argument("--skip-eval", action="store_true")
args = parser.parse_args()

config = yaml.safe_load(open(args.config))
set_seed(config["seed"])

df = load_data(config["data"]["path"])
x_df = df.drop("Attrition", axis=1)
y = (df["Attrition"] == "Yes").astype(int).values

x_train, x_test, y_train, y_test = train_test_split(
    x_df, y,
    test_size=config["data"]["test_size"],
    stratify=y,
    random_state=config["seed"]
)

preprocessor = build_preprocessor(x_train)
model = get_tuned_model(config)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])
start_time = time.time()  
pipeline.fit(x_train, y_train)

end_time = time.time() 
elapsed_time = end_time - start_time
print(f"Training completed in {elapsed_time:.2f} seconds")

if config["logging"]["save_model"]:
    joblib.dump(pipeline, "models/final_pipeline.pkl")

y_pred = pipeline.predict(x_test)
y_pred_proba = pipeline.predict_proba(x_test)[:, 1] if hasattr(pipeline.named_steps['model'], 'predict_proba') else None

test_metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred, zero_division=0),
    "recall": recall_score(y_test, y_pred, zero_division=0),
    "f1": f1_score(y_test, y_pred, zero_division=0),
    "roc_auc": roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None,
}

print(f"Accuracy:  {test_metrics['accuracy']:.4f}")
print(f"Precision: {test_metrics['precision']:.4f}")
print(f"Recall:    {test_metrics['recall']:.4f}")
print(f"F1 Score:  {test_metrics['f1']:.4f}")
if test_metrics["roc_auc"] is not None:
    print(f"ROC AUC:   {test_metrics['roc_auc']:.4f}")

if config["logging"]["save_logs"]:
    with open("experiments/logs.csv", "a") as f:
        writer = csv.writer(f)
        writer.writerow([
            config["model"]["type"],
            test_metrics["accuracy"],
            test_metrics["precision"],
            test_metrics["recall"],
            test_metrics["f1"],
            test_metrics["roc_auc"] if test_metrics["roc_auc"] is not None else "N/A",
        ])

if not args.skip_eval:
    try:
        feature_names = pipeline.named_steps['preprocessor'].get_feature_names_out()
    except:
        X_train_preprocessed = pipeline.named_steps['preprocessor'].transform(x_train)
        feature_names = np.array([f"Feature_{i}" for i in range(X_train_preprocessed.shape[1])])

    evaluate_model(
        pipeline, x_test, y_test, x_train, y_train, feature_names,
        test_metrics, config
    )

