from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.base import clone
import json



def get_model(config):

    model_type = config["model"]["type"]
    seed = config.get("seed", 42)

    if model_type == "logistic":
        return LogisticRegression(
            random_state=seed
        )

    if model_type == "random_forest":
        return RandomForestClassifier(
            random_state=seed
        )

    if model_type == "svm":
        return SVC(
            kernel="rbf",
            probability=True,
            random_state=seed
        )

    if model_type == "xgboost":
        import xgboost as xgb
        return xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed
        )

    raise ValueError("Invalid model type")


def get_tuned_model(config):
    """Loads the best model type and hyperparameters from best_hyperparameters.json
    and returns the tuned model instance.
    """
    with open("experiments/best_hyperparameters.json", "r") as f:
        best_params_data = json.load(f)
    
    best_model_type = best_params_data["model_type"]
    print(f"Model Name: {best_params_data["model_type"]}")
    best_params = best_params_data["best_params"]
    
    config_copy = config.copy()
    config_copy["model"] = {"type": best_model_type}
    
    model = get_model(config_copy)
    return clone(model).set_params(**best_params)
