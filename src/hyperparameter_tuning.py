"""
Hyperparameter Tuning & Documentation

This module documents the hyperparameter search space and final selected values
for each model, including the rationale for each hyperparameter.
"""

HYPERPARAMETER_SPACE = {
    "logistic": {
        "class_weight": {
            "current": "balanced",
            "search_space": ["balanced", None],
            "rationale": "balanced: addresses class imbalance in attrition dataset"
        },
        "max_iter": {
            "current": 1000,
            "search_space": [100, 500, 1000, 2000],
            "rationale": "1000: sufficient convergence without overfitting"
        },
        "C": {
            "current": 1.0,
            "search_space": [0.01, 0.1, 1.0, 10, 100],
            "rationale": "1.0 (default): balanced regularization for generalization"
        }
    },

    "random_forest": {
        "n_estimators": {
            "current": 200,
            "search_space": [50, 100, 200, 300],
            "rationale": "200: good balance between accuracy and computation time"
        },
        "max_depth": {
            "current": None,
            "search_space": [10, 20, 30, None],
            "rationale": "None (unlimited): tree depth should be data-driven"
        },
        "class_weight": {
            "current": "balanced",
            "search_space": ["balanced", None],
            "rationale": "balanced: handles imbalanced attrition classes"
        },
        "min_samples_split": {
            "current": 2,
            "search_space": [2, 5, 10],
            "rationale": "2 (default): allows flexible splits without overfitting"
        }
    },

    "svm": {
        "kernel": {
            "current": "rbf",
            "search_space": ["linear", "rbf", "poly"],
            "rationale": "rbf: non-linear separation for complex attrition patterns"
        },
        "C": {
            "current": 1.0,
            "search_space": [0.1, 1.0, 10, 100],
            "rationale": "1.0: balanced penalization of training errors"
        },
        "gamma": {
            "current": "scale",
            "search_space": ["scale", "auto", 0.001, 0.01],
            "rationale": "scale (1/(n_features*X.var())): adaptive to feature variance"
        },
        "class_weight": {
            "current": "balanced",
            "search_space": ["balanced", None],
            "rationale": "balanced: SVM needs weight balancing for imbalanced data"
        }
    },

    "xgboost": {
        "n_estimators": {
            "current": 100,
            "search_space": [50, 100, 200, 300],
            "rationale": "100: good CV performance without excessive computation"
        },
        "max_depth": {
            "current": 6,
            "search_space": [3, 5, 7, 10],
            "rationale": "6: default XGBoost tree depth prevents overfitting"
        },
        "learning_rate": {
            "current": 0.1,
            "search_space": [0.01, 0.05, 0.1, 0.2],
            "rationale": "0.1: standard learning rate for gradient boosting"
        },
        "scale_pos_weight": {
            "current": 9,
            "search_space": [3, 6, 9, 15],
            "rationale": "9: approximate minority class ratio (1 attrited : 9 stayed)"
        }
    }
}


def get_hyperparameters(model_type):
    """Get current hyperparameters for a model type."""
    params = {}
    if model_type in HYPERPARAMETER_SPACE:
        for param_name, param_info in HYPERPARAMETER_SPACE[model_type].items():
            params[param_name] = param_info["current"]
    return params


def print_hyperparameter_summary(model_type):
    """Print summary of hyperparameter choices."""
    print(f"\n{'='*70}")
    print(f"HYPERPARAMETER SUMMARY: {model_type.upper()}")
    print(f"{'='*70}")

    if model_type not in HYPERPARAMETER_SPACE:
        print(f"Model '{model_type}' not documented")
        return

    space = HYPERPARAMETER_SPACE[model_type]
    
    print("\nCurrent Configuration:")
    print("-" * 70)
    for param_name, param_info in space.items():
        print(f"  {param_name:20s} = {param_info['current']}")
        print(f"    Rationale: {param_info['rationale']}")
        print(f"    Search space: {param_info['search_space']}")
        print()


if __name__ == "__main__":
    for model in ["logistic", "random_forest", "svm", "xgboost"]:
        print_hyperparameter_summary(model)
