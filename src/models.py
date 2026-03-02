from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

def get_model(config):

    model_type = config["model"]["type"]

    if model_type == "logistic":
        return LogisticRegression(
            class_weight=config["model"]["class_weight"],
            max_iter=config["model"]["max_iter"],
            random_state=config["seed"]
        )

    if model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=config["model"]["n_estimators"],
            class_weight="balanced",
            random_state=config["seed"]
        )

    if model_type == "svm":
        return SVC(
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=config["seed"]
        )

    if model_type == "xgboost":
        import xgboost as xgb
        return xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=9,
            random_state=config["seed"]
        )

    raise ValueError("Invalid model type")
