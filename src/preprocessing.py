from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.feature_engineering import TransactionFeatureEngineer


def build_preprocessor(X):
    """Build deterministic feature engineering and train-fitted preprocessing."""
    engineered = TransactionFeatureEngineer().fit_transform(X)
    numeric_columns = engineered.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [c for c in engineered.columns if c not in numeric_columns]

    numeric_pipeline = SkPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = SkPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    transformers = []
    if numeric_columns:
        transformers.append(("numeric", numeric_pipeline, numeric_columns))
    if categorical_columns:
        transformers.append(("categorical", categorical_pipeline, categorical_columns))
    if not transformers:
        raise ValueError("No usable feature columns were found.")

    column_transformer = ColumnTransformer(transformers=transformers, remainder="drop")
    return SkPipeline(
        steps=[
            ("feature_engineering", TransactionFeatureEngineer()),
            ("columns", column_transformer),
        ]
    )
