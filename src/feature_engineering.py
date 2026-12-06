import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class TransactionFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add robust, deterministic features when common transaction fields exist."""

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("TransactionFeatureEngineer expects a pandas DataFrame.")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.generated_features_ = []
        if "Amount" in X.columns:
            self.generated_features_.extend(["Amount_log1p", "Amount_is_zero"])
        if "Time" in X.columns:
            self.generated_features_.append("Time_log1p")
        return self

    def transform(self, X):
        check_is_fitted(self, "feature_names_in_")
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names_in_)
        missing = set(self.feature_names_in_) - set(X.columns)
        if missing:
            raise ValueError(f"Missing input feature columns: {sorted(missing)}")

        result = X.loc[:, self.feature_names_in_].copy()
        if "Amount" in result.columns:
            amount = pd.to_numeric(result["Amount"], errors="coerce")
            result["Amount_log1p"] = np.log1p(amount.clip(lower=0))
            result["Amount_is_zero"] = (amount.fillna(-1) == 0).astype(int)
        if "Time" in result.columns:
            elapsed = pd.to_numeric(result["Time"], errors="coerce")
            result["Time_log1p"] = np.log1p(elapsed.clip(lower=0))
        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return np.asarray(
            list(self.feature_names_in_) + self.generated_features_, dtype=object
        )
