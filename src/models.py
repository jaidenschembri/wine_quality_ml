"""Model training helpers for regression and classification baselines."""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def train_linear_regression(X: np.ndarray, y: np.ndarray) -> LinearRegression:
    model = LinearRegression()
    model.fit(X, y)
    return model


def train_knn_regressor(X: np.ndarray, y: np.ndarray, n_neighbors: int) -> KNeighborsRegressor:
    model = KNeighborsRegressor(n_neighbors=n_neighbors)
    model.fit(X, y)
    return model


def train_decision_tree(
    X: np.ndarray,
    y: np.ndarray,
    *,
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    random_state: int | None = None,
) -> DecisionTreeRegressor:
    """Constrained decision tree to avoid overfitting on noisy quality labels."""
    model = DecisionTreeRegressor(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )
    model.fit(X, y)
    return model


# Classification baselines


def train_logistic_classifier(X: np.ndarray, y: np.ndarray, max_iter: int = 200) -> LogisticRegression:
    model = LogisticRegression(max_iter=max_iter)
    model.fit(X, y)
    return model


def train_knn_classifier(X: np.ndarray, y: np.ndarray, n_neighbors: int) -> KNeighborsClassifier:
    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X, y)
    return model


def train_decision_tree_classifier(
    X: np.ndarray,
    y: np.ndarray,
    *,
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    random_state: int | None = None,
) -> DecisionTreeClassifier:
    model = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )
    model.fit(X, y)
    return model
