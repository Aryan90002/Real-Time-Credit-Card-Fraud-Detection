from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.preprocessing import build_preprocessor


def _base_pipeline(X, classifier, random_state: int, k_neighbors: int, sampling_ratio: float):
    preprocessor = build_preprocessor(X)
    return ImbPipeline(
        steps=[
            *preprocessor.steps,
            (
                "smote",
                SMOTE(
                    random_state=random_state,
                    k_neighbors=k_neighbors,
                    sampling_strategy=sampling_ratio,
                ),
            ),
            ("classifier", classifier),
        ]
    )


def build_model(X, y, random_state: int = 42):
    """Build a stacked XGBoost/Random Forest model with fold-local SMOTE.

    Each base learner owns its preprocessing and SMOTE steps. In stacking CV,
    these steps are fitted only on each fold's training partition, avoiding
    synthetic-sample leakage into the fold used to generate meta-features.
    SMOTE targets a 10% minority-to-majority ratio for highly imbalanced data,
    rather than forcing a memory-expensive 1:1 balance.
    """
    class_counts = y.value_counts()
    if len(class_counts) != 2:
        raise ValueError("Training requires both legitimate (0) and fraud (1) examples.")

    minority_count = int(class_counts.min())
    majority_count = int(class_counts.max())
    if minority_count < 4:
        raise ValueError(
            "At least four examples in each class are required for stratified "
            "stacking with SMOTE. Add more labeled data."
        )

    current_ratio = minority_count / majority_count
    sampling_ratio = min(1.0, max(0.10, current_ratio + 0.01))
    cv_splits = min(5, max(2, minority_count // 2))
    min_inner_train_count = int(minority_count * (cv_splits - 1) / cv_splits)
    k_neighbors = max(1, min(5, min_inner_train_count - 1))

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

    stacking_cv = StratifiedKFold(
        n_splits=cv_splits, shuffle=True, random_state=random_state
    )
    return StackingClassifier(
        estimators=[
            (
                "xgboost",
                _base_pipeline(X, xgb, random_state, k_neighbors, sampling_ratio),
            ),
            (
                "random_forest",
                _base_pipeline(X, forest, random_state, k_neighbors, sampling_ratio),
            ),
        ],
        final_estimator=LogisticRegression(max_iter=1000, class_weight="balanced"),
        stack_method="predict_proba",
        cv=stacking_cv,
        n_jobs=1,
        passthrough=False,
    )


def build_random_forest_pipeline(X, y, random_state: int = 42):
    """Build the project's existing Random Forest learner for rolling folds."""
    class_counts = y.value_counts()
    if len(class_counts) != 2:
        raise ValueError("Training requires both legitimate (0) and fraud (1) examples.")
    minority_count = int(class_counts.min())
    majority_count = int(class_counts.max())
    if minority_count < 2:
        raise ValueError("At least two examples in each class are required for SMOTE.")

    sampling_ratio = min(1.0, max(0.10, minority_count / majority_count + 0.01))
    k_neighbors = min(5, minority_count - 1)
    forest = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    return _base_pipeline(
        X,
        forest,
        random_state=random_state,
        k_neighbors=k_neighbors,
        sampling_ratio=sampling_ratio,
    )
