
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif
import numpy as np


class BinaryMutualInformationSelector(
    BaseEstimator,
    TransformerMixin
):
    def __init__(self, percentile=50, random_state=42):
        self.percentile = percentile
        self.random_state = random_state

    def fit(self, X, y):
        X_binary = (X > 0).astype(np.uint8)

        self.scores_ = mutual_info_classif(
            X_binary,
            y,
            discrete_features=True,
            random_state=self.random_state
        )

        n_features = X.shape[1]

        k = max(
            1,
            int(np.ceil(
                n_features * self.percentile / 100
            ))
        )

        selected = np.argsort(self.scores_)[-k:]

        self.support_ = np.zeros(
            n_features,
            dtype=bool
        )

        self.support_[selected] = True

        return self

    def transform(self, X):
        return X[:, self.support_]

    def get_support(self):
        return self.support_
