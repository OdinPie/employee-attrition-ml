from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline

def build_preprocessor(df):

    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    # categorical_cols.remove("Attrition")

    numerical_cols = df.select_dtypes(include=['int64','float64']).columns.tolist()
    # numerical_cols.remove("Attrition")

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(drop="first"), categorical_cols),
            ("num", "passthrough", numerical_cols)
        ]
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("variance", VarianceThreshold(0.0)),
        ("scaler", StandardScaler())
    ])

    return pipeline