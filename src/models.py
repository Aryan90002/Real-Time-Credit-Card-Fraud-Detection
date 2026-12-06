from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier

from src.preprocessing import build_preprocessor


def build_model(X, y, random_state: int = 42):
    """Build a leakage-safe pipeline; SMOTE is fitted only on training data."""
    positives = int((y == 1).sum())
    if positives < 2:
        raise ValueError("At least two fraud examples are required to train SMOTE.")

    preprocessor = build_preprocessor(X)
    xgb = XGBClassifier(
        n_estimators=350,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        random_state=random_state,
        n_jobs=-1,
    )
    forest = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    ensemble = VotingClassifier(
        estimators=[("xgboost", xgb), ("random_forest", forest)],
        voting="soft",
        weights=[2, 1],
        n_jobs=1,
    )

    # Use a conservative neighbor count for small demonstration datasets.
    k_neighbors = min(5, positives - 1)
    return ImbPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=random_state, k_neighbors=k_neighbors)),
            ("ensemble", ensemble),
        ]
    )
