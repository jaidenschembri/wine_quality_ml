"""Entrypoint for preprocessing, model training, and evaluation."""

import logging
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score

import config
from data_io import derive_binary_target, load_raw_data, train_val_split
from evaluate import (
    compute_regression_metrics,
    compute_classification_metrics,
    plot_logistic_coefficients,
    plot_pred_vs_actual,
    plot_residual_distribution,
    plot_residuals_vs_pred,
    plot_confusion_matrix,
    plot_feature_distributions_by_quality,
)
from models import (
    train_decision_tree,
    train_decision_tree_classifier,
    train_knn_regressor,
    train_linear_regression,
    train_logistic_classifier,
    train_knn_classifier,
)
from preprocess import build_preprocessor, get_feature_columns

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


def main() -> None:
    """Load data, preprocess, and run regression baselines."""
    # Keep matplotlib cache within workspace to avoid permission issues
    os.environ.setdefault(
        "MPLCONFIGDIR", str(config.PROJECT_ROOT / ".matplotlib_cache")
    )
    os.environ.setdefault(
        "JOBLIB_TEMP_FOLDER", str(config.PROJECT_ROOT / ".joblib_temp")
    )

    data = load_raw_data()
    data = derive_binary_target(data)

    # Phase 1: Preprocessing pipeline setup
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_val, y_train, y_val = train_val_split(data, target="quality")

    numeric_features, categorical_features = get_feature_columns(data)

    logger.info(f"Numeric features ({len(numeric_features)}): {numeric_features}")
    logger.info(f"Categorical features ({len(categorical_features)}): {categorical_features}")
    logger.info("Primary comparison metric: MAE")
    logger.info(f"X_train shape before: {X_train.shape}")
    logger.info(f"X_val shape before: {X_val.shape}")

    # Generate feature distribution plots
    plot_feature_distributions_by_quality(data, numeric_features)

    preprocessor = build_preprocessor(numeric_features, categorical_features)
    preprocessor.fit(X_train)

    X_train_processed = preprocessor.transform(X_train)
    X_val_processed = preprocessor.transform(X_val)

    logger.info(f"X_train shape after: {X_train_processed.shape}")
    logger.info(f"X_val shape after: {X_val_processed.shape}")
    # sanity check
    assert X_train_processed.shape[1] == X_val_processed.shape[1]

    # Phase 2: Regression baselines
    # Using MAE as primary metric - subjective quality labels mean MSE overpenalizes outliers
    metrics_records = []

    # Linear Regression
    lin_model = train_linear_regression(X_train_processed, y_train)
    lin_preds = lin_model.predict(X_val_processed)
    lin_metrics = compute_regression_metrics(y_val, lin_preds)

    # Cross-validation
    from sklearn.linear_model import LinearRegression
    cv_scores = cross_val_score(
        LinearRegression(), X_train_processed, y_train,
        cv=config.CV_FOLDS, scoring='neg_mean_absolute_error'
    )
    cv_mae = -cv_scores.mean()
    cv_std = cv_scores.std()

    metrics_records.append(
        {
            "model_name": "LinearRegression",
            "MAE": lin_metrics["mae"],
            "RMSE": lin_metrics["rmse"],
            "R2": lin_metrics["r2"],
            "CV_MAE": cv_mae,
            "CV_std": cv_std,
        }
    )
    logger.info(f"Linear Regression - Val MAE: {lin_metrics['mae']:.3f}, CV MAE: {cv_mae:.3f} (+/- {cv_std:.3f})")

    plot_pred_vs_actual(y_val, lin_preds, "Linear Regression")
    plot_residuals_vs_pred(y_val, lin_preds, "Linear Regression")
    plot_residual_distribution(y_val, lin_preds, "Linear Regression")

    # k-NN performs better here - quality doesn't seem to be strictly linear
    from sklearn.neighbors import KNeighborsRegressor
    for k in config.REGRESSION_KNN_K_VALUES:
        knn_model = train_knn_regressor(X_train_processed, y_train, n_neighbors=k)
        knn_preds = knn_model.predict(X_val_processed)
        knn_metrics = compute_regression_metrics(y_val, knn_preds)

        # Cross-validation
        cv_scores = cross_val_score(
            KNeighborsRegressor(n_neighbors=k), X_train_processed, y_train,
            cv=config.CV_FOLDS, scoring='neg_mean_absolute_error'
        )
        cv_mae = -cv_scores.mean()
        cv_std = cv_scores.std()

        model_label = f"KNNRegressor_k{k}"
        metrics_records.append(
            {
                "model_name": model_label,
                "MAE": knn_metrics["mae"],
                "RMSE": knn_metrics["rmse"],
                "R2": knn_metrics["r2"],
                "CV_MAE": cv_mae,
                "CV_std": cv_std,
            }
        )
        logger.info(f"k-NN (k={k}) - Val MAE: {knn_metrics['mae']:.3f}, CV MAE: {cv_mae:.3f} (+/- {cv_std:.3f})")

        plot_pred_vs_actual(y_val, knn_preds, f"k-NN Regression (k={k})")
        plot_residuals_vs_pred(y_val, knn_preds, f"k-NN Regression (k={k})")
        plot_residual_distribution(y_val, knn_preds, f"k-NN Regression (k={k})")

    # Decision Tree Regressor with constrained depth
    # TODO: might be worth trying Random Forest but keeping it simple for now
    dt_model = train_decision_tree(
        X_train_processed,
        y_train,
        max_depth=config.DT_MAX_DEPTH,
        min_samples_leaf=config.DT_MIN_SAMPLES_LEAF,
        random_state=config.RANDOM_SEED,
    )
    dt_preds = dt_model.predict(X_val_processed)
    dt_metrics = compute_regression_metrics(y_val, dt_preds)

    # Cross-validation
    from sklearn.tree import DecisionTreeRegressor
    cv_scores = cross_val_score(
        DecisionTreeRegressor(max_depth=config.DT_MAX_DEPTH,
                             min_samples_leaf=config.DT_MIN_SAMPLES_LEAF,
                             random_state=config.RANDOM_SEED),
        X_train_processed, y_train,
        cv=config.CV_FOLDS, scoring='neg_mean_absolute_error'
    )
    cv_mae = -cv_scores.mean()
    cv_std = cv_scores.std()

    metrics_records.append(
        {
            "model_name": "DecisionTreeRegressor_depth6_leaf5",
            "MAE": dt_metrics["mae"],
            "RMSE": dt_metrics["rmse"],
            "R2": dt_metrics["r2"],
            "CV_MAE": cv_mae,
            "CV_std": cv_std,
        }
    )
    logger.info(f"Decision Tree - Val MAE: {dt_metrics['mae']:.3f}, CV MAE: {cv_mae:.3f} (+/- {cv_std:.3f})")

    plot_pred_vs_actual(y_val, dt_preds, "Decision Tree Regression")
    plot_residuals_vs_pred(y_val, dt_preds, "Decision Tree Regression")
    plot_residual_distribution(y_val, dt_preds, "Decision Tree Regression")

    # Persist metrics
    metrics_df = pd.DataFrame(metrics_records)
    results_path = config.METRICS_DIR / "regression_results.csv"
    metrics_df.to_csv(results_path, index=False)

    logger.info("\nRegression Results (lower MAE preferred):")
    logger.info(f"\n{metrics_df.sort_values('MAE').to_string()}")

    # Phase 3: Binary classification baselines
    # Not rebalancing classes - want to see how models handle natural imbalance
    X_train_cls, X_val_cls, y_train_cls, y_val_cls = train_val_split(
        data, target="high_quality"
    )

    X_train_cls_processed = preprocessor.transform(X_train_cls)
    X_val_cls_processed = preprocessor.transform(X_val_cls)

    class_metrics_records = []
    class_labels = ["Not High Quality", "High Quality"]

    # Logistic Regression classifier
    log_reg_model = train_logistic_classifier(X_train_cls_processed, y_train_cls)
    log_reg_preds = log_reg_model.predict(X_val_cls_processed)
    log_reg_metrics = compute_classification_metrics(y_val_cls, log_reg_preds)
    class_metrics_records.append(
        {
            "model_name": "LogisticRegression",
            "accuracy": log_reg_metrics["accuracy"],
            "precision": log_reg_metrics["precision"],
            "recall": log_reg_metrics["recall"],
            "f1": log_reg_metrics["f1"],
        }
    )
    plot_confusion_matrix(y_val_cls, log_reg_preds, "Logistic Regression", class_labels)

    # Coefficient interpretability for logistic regression
    feature_names = preprocessor.get_feature_names_out()
    coefs = log_reg_model.coef_.ravel()
    coef_df = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefs,
        }
    )
    coef_df["abs_coefficient"] = coef_df["coefficient"].abs()
    coef_df.sort_values("abs_coefficient", ascending=False, inplace=True)

    top_positive = coef_df.sort_values("coefficient", ascending=False).head(5)
    top_negative = coef_df.sort_values("coefficient").head(5)

    logger.info("\nTop 5 positive logistic coefficients (higher likelihood of high quality):")
    logger.info(f"\n{top_positive[['feature', 'coefficient']].to_string()}")
    logger.info("\nTop 5 negative logistic coefficients (lower likelihood of high quality):")
    logger.info(f"\n{top_negative[['feature', 'coefficient']].to_string()}")

    plot_logistic_coefficients(coef_df, "Logistic Regression", top_n=10)

    # k-NN classifiers - usually better at handling local decision boundaries
    for k in config.CLASSIFICATION_KNN_K_VALUES:
        knn_clf = train_knn_classifier(X_train_cls_processed, y_train_cls, n_neighbors=k)
        knn_preds = knn_clf.predict(X_val_cls_processed)
        knn_metrics = compute_classification_metrics(y_val_cls, knn_preds)
        class_metrics_records.append(
            {
                "model_name": f"KNNClassifier_k{k}",
                "accuracy": knn_metrics["accuracy"],
                "precision": knn_metrics["precision"],
                "recall": knn_metrics["recall"],
                "f1": knn_metrics["f1"],
            }
        )
        plot_confusion_matrix(
            y_val_cls, knn_preds, f"k-NN Classification (k={k})", class_labels
        )

    # Decision Tree classifier (constrained)
    dt_clf = train_decision_tree_classifier(
        X_train_cls_processed,
        y_train_cls,
        max_depth=config.DT_MAX_DEPTH,
        min_samples_leaf=config.DT_MIN_SAMPLES_LEAF,
        random_state=config.RANDOM_SEED,
    )
    dt_preds = dt_clf.predict(X_val_cls_processed)
    dt_metrics = compute_classification_metrics(y_val_cls, dt_preds)
    class_metrics_records.append(
        {
            "model_name": "DecisionTreeClassifier_depth6_leaf5",
            "accuracy": dt_metrics["accuracy"],
            "precision": dt_metrics["precision"],
            "recall": dt_metrics["recall"],
            "f1": dt_metrics["f1"],
        }
    )
    plot_confusion_matrix(y_val_cls, dt_preds, "Decision Tree Classification", class_labels)

    # Persist classification metrics
    class_metrics_df = pd.DataFrame(class_metrics_records)
    class_results_path = config.METRICS_DIR / "classification_results.csv"
    class_metrics_df.to_csv(class_results_path, index=False)

    logger.info("\nClassification Results (sorted by F1 score):")
    logger.info(f"\n{class_metrics_df.sort_values('f1', ascending=False).to_string()}")


if __name__ == "__main__":
    main()
