import sys
import os
from pathlib import Path

# Add parent directory to path so src module can be imported
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
import json
import argparse
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from src.utils import set_seed
from src.data_loader import load_data
from src.preprocessing import build_preprocessor
from src.models import get_model

def get_hyperparameter_grid(model_type: str):
    grids = {
        "logistic": {
            "C": [0.01, 0.1, 1, 10],
        },
        "random_forest": {
            "n_estimators": [100, 200, 300],
            "max_depth": [5, 10, None],
            "min_samples_leaf": [1, 3, 5]
        },
        "svm": {
            "C": [0.1, 1, 10],
            "gamma": ["scale", 0.01, 0.1],
        },
        "xgboost": {
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [3, 5],
            "n_estimators": [100, 200],
        }
    }
    
    if model_type not in grids:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return grids[model_type]


def tune_model(model_type, x_train_preprocessed, y_train, config, n_iter=20):
    """Tune a single model and return best score and params."""
    config_copy = config.copy()
    config_copy["model"] = {"type": model_type}
    
    model = get_model(config_copy)
    param_grid = get_hyperparameter_grid(model_type)
    
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=config["seed"])
    
    random_search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_grid,
        cv=cv,
        scoring="f1",
        n_iter=n_iter,
        n_jobs=-1,
        verbose=0,
        random_state=config["seed"]
    )
    
    random_search.fit(x_train_preprocessed, y_train)
    
    return {
        "model_type": model_type,
        "best_score": random_search.best_score_,
        "best_params": random_search.best_params_,
        "random_search": random_search
    }


def main():
    parser = argparse.ArgumentParser(description="Hyperparameter tuning for all models")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--n-iter", type=int, default=20)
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
    x_train_preprocessed = preprocessor.fit_transform(x_train)
    
    model_types = ["logistic", "random_forest", "svm", "xgboost"]
    results = []
    
    print(f"Tuning {len(model_types)} models with RandomizedSearchCV (n_iter={args.n_iter})")
    print("Scoring metric: f1\n")
    
    for model_type in model_types:
        print(f"[{len(results)+1}/{len(model_types)}] Tuning {model_type}...")
        result = tune_model(model_type, x_train_preprocessed, y_train, config, n_iter=args.n_iter)
        results.append(result)
    
    best_result = max(results, key=lambda x: x["best_score"])
    
    print(f"\n{'='*60}")
    print("TUNING RESULTS")
    print(f"{'='*60}")
    
    for result in sorted(results, key=lambda x: x["best_score"], reverse=True):
        model = result["model_type"]
        score = result["best_score"]
        print(f"{model:20s} (F1 CV: {score:.4f})")
    
    print(f"\n{'='*60}")
    print(f"BEST MODEL: {best_result['model_type'].upper()}")
    print(f"Best F1 CV Score: {best_result['best_score']:.4f}")
    print(f"\nBest parameters:")
    for param, value in best_result["best_params"].items():
        print(f"  {param}: {value}")
    
    best_params_file = "experiments/best_hyperparameters.json"
    best_hyperparams = {
        "model_type": best_result["model_type"],
        "best_params": best_result["best_params"],
        "best_cv_score": float(best_result["best_score"]),
        "scoring_metric": "f1",
        "cv_folds": 10,
        "n_iter": args.n_iter,
        "all_models": [
            {
                "model_type": r["model_type"],
                "best_cv_score": float(r["best_score"])
            }
            for r in sorted(results, key=lambda x: x["best_score"], reverse=True)
        ]
    }
    
    with open(best_params_file, "w") as f:
        json.dump(best_hyperparams, f, indent=2, default=str)
    
    print(f"\n✓ Saved: {best_params_file}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
