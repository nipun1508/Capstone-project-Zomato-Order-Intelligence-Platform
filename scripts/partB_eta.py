"""Train, compare, and evaluate the Part B Stage 1 ETA regression models."""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_features,
)

TARGET = "delivery_time_min"
RANDOM_STATE = 42
CV_SPLITS = 5
EXPERIMENT_COLUMNS = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes",
]


def _rmse(actual: np.ndarray | pd.Series, predicted: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def _markdown_table(frame: pd.DataFrame, index: bool = False) -> str:
    table = frame.copy()
    if index:
        table.insert(0, table.index.name or "index", table.index)
    headers = [str(column) for column in table.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in table.itertuples(index=False, name=None):
        rendered = []
        for value in row:
            if pd.isna(value):
                rendered.append("")
            elif isinstance(value, (float, np.floating)):
                rendered.append(f"{float(value):.6f}")
            else:
                rendered.append(str(value).replace("|", r"\|").replace("\n", " "))
        lines.append("| " + " | ".join(rendered) + " |")
    return "\n".join(lines)


def _make_preprocessor(linear_family: bool) -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    drop="first" if linear_family else None,
                    handle_unknown="ignore",
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, list(NUMERIC_FEATURES)),
            ("categorical", categorical, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )


def _make_pipeline(
    estimator: object,
    freq_counts: dict[int, int],
    linear_family: bool,
) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "features",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            ("preprocessor", _make_preprocessor(linear_family)),
            ("regressor", estimator),
        ]
    )


def _params_json(params: dict[str, object]) -> str:
    return json.dumps(params, sort_keys=True, default=str)


def _run_cross_validation(
    estimator: Pipeline,
    x_fit: pd.DataFrame,
    y_fit: pd.Series,
    folds: KFold,
) -> tuple[float, float]:
    result = cross_validate(
        estimator,
        x_fit,
        y_fit,
        cv=folds,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        return_train_score=False,
        error_score="raise",
    )
    return (
        float(-np.mean(result["test_score"])),
        float(np.std(result["test_score"], ddof=0)),
    )


def _score_search_candidates(
    *,
    search: GridSearchCV | RandomizedSearchCV,
    base_pipeline: Pipeline,
    x_fit: pd.DataFrame,
    y_fit: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    family: str,
    data_version: str,
    run_prefix: str,
    notes: str,
    experiment_rows: list[dict[str, object]],
) -> tuple[dict[str, object], dict[str, object], list[dict[str, object]]]:
    search.fit(x_fit, y_fit)
    cv_results = search.cv_results_
    candidates: list[dict[str, object]] = []
    for index, params in enumerate(cv_results["params"]):
        candidate = clone(base_pipeline).set_params(**params)
        candidate.fit(x_fit, y_fit)
        val_prediction = candidate.predict(x_val)
        val_rmse = _rmse(y_val, val_prediction)
        cv_rmse = float(-cv_results["mean_test_score"][index])
        cv_std = float(cv_results["std_test_score"][index])
        record = {
            "params": params,
            "cv_rmse_mean": cv_rmse,
            "cv_rmse_std": cv_std,
            "val_rmse": val_rmse,
            "fitted_model": candidate,
        }
        candidates.append(record)
        run_number = index + 1
        run_id = (
            f"{run_prefix}_{run_number:02d}"
            if len(cv_results["params"]) > 1
            else run_prefix
        )
        experiment_rows.append(
            {
                "run_id": run_id,
                "model": family,
                "data_version": data_version,
                "params_json": _params_json(params),
                "cv_rmse_mean": cv_rmse,
                "cv_rmse_std": cv_std,
                "val_rmse": val_rmse,
                "test_rmse": np.nan,
                "test_mae": np.nan,
                "test_r2": np.nan,
                "notes": notes,
            }
        )

    best_index = int(np.argmin([row["cv_rmse_mean"] for row in candidates]))
    best = candidates[best_index]
    return best["params"], best, candidates


def _score_single_model(
    *,
    pipeline: Pipeline,
    x_fit: pd.DataFrame,
    y_fit: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    folds: KFold,
    family: str,
    data_version: str,
    run_id: str,
    params: dict[str, object],
    experiment_rows: list[dict[str, object]],
    notes: str,
) -> dict[str, object]:
    cv_mean, cv_std = _run_cross_validation(pipeline, x_fit, y_fit, folds)
    fitted = clone(pipeline)
    fitted.fit(x_fit, y_fit)
    val_prediction = fitted.predict(x_val)
    val_rmse = _rmse(y_val, val_prediction)
    result = {
        "params": params,
        "cv_rmse_mean": cv_mean,
        "cv_rmse_std": cv_std,
        "val_rmse": val_rmse,
        "fitted_model": fitted,
    }
    experiment_rows.append(
        {
            "run_id": run_id,
            "model": family,
            "data_version": data_version,
            "params_json": _params_json(params),
            "cv_rmse_mean": cv_mean,
            "cv_rmse_std": cv_std,
            "val_rmse": val_rmse,
            "test_rmse": np.nan,
            "test_mae": np.nan,
            "test_r2": np.nan,
            "notes": notes,
        }
    )
    return result


def _xgboost_validation_fit(
    x_fit: pd.DataFrame,
    y_fit: pd.Series,
    x_val: pd.DataFrame,
    y_val: pd.Series,
    freq_counts: dict[int, int],
) -> tuple[Pipeline, int, float]:
    params: dict[str, object] = {
        "n_estimators": 600,
        "learning_rate": 0.04,
        "max_depth": 4,
        "min_child_weight": 4,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 2.0,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "n_jobs": 4,
        "random_state": RANDOM_STATE,
        "early_stopping_rounds": 40,
    }
    feature_transformer = FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False,
    )
    fit_features = feature_transformer.transform(x_fit)
    val_features = feature_transformer.transform(x_val)
    preprocessor = _make_preprocessor(linear_family=False)
    fit_matrix = preprocessor.fit_transform(fit_features)
    val_matrix = preprocessor.transform(val_features)

    estimator = XGBRegressor(**params)
    estimator.fit(
        fit_matrix,
        y_fit,
        eval_set=[(val_matrix, y_val)],
        verbose=False,
    )
    best_iteration = int(estimator.best_iteration)
    validation_prediction = estimator.predict(val_matrix)
    validation_rmse = _rmse(y_val, validation_prediction)
    fitted_pipeline = Pipeline(
        steps=[
            ("features", feature_transformer),
            ("preprocessor", preprocessor),
            ("regressor", estimator),
        ]
    )
    return fitted_pipeline, best_iteration, validation_rmse


def _test_segment_tables(
    test: pd.DataFrame, actual: pd.Series, prediction: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    residual = actual.to_numpy(dtype=float) - prediction
    scored = test.copy()
    scored["actual"] = actual.to_numpy(dtype=float)
    scored["prediction"] = prediction
    scored["residual"] = residual
    scored["absolute_error"] = np.abs(residual)

    segment_rows: list[dict[str, object]] = []
    for column, label in (("city", "City"), ("weather", "Weather")):
        groups = scored[column].astype("object").where(scored[column].notna(), "missing")
        for value in sorted(groups.unique(), key=str):
            mask = groups.eq(value)
            errors = scored.loc[mask, "residual"].to_numpy()
            segment_rows.append(
                {
                    "Segment": label,
                    "Value": str(value),
                    "Orders": int(mask.sum()),
                    "RMSE (min)": _rmse(
                        scored.loc[mask, "actual"], scored.loc[mask, "prediction"].to_numpy()
                    ),
                    "MAE (min)": float(
                        scored.loc[mask, "absolute_error"].mean()
                    ),
                    "Residual SD (min)": float(np.std(errors, ddof=1)),
                }
            )

    order_times = pd.to_datetime(scored["order_ts"], format="mixed", errors="raise")
    peak = order_times.dt.hour.between(19, 21, inclusive="both")
    for label, mask in (
        ("peak", peak),
        ("off_peak", ~peak),
    ):
        errors = scored.loc[mask, "residual"].to_numpy()
        segment_rows.append(
            {
                "Segment": "Peak period",
                "Value": label,
                "Orders": int(mask.sum()),
                "RMSE (min)": _rmse(
                    scored.loc[mask, "actual"], scored.loc[mask, "prediction"].to_numpy()
                ),
                "MAE (min)": float(scored.loc[mask, "absolute_error"].mean()),
                "Residual SD (min)": float(np.std(errors, ddof=1)),
            }
        )

    distance = pd.to_numeric(scored["distance_km"], errors="coerce")
    distance_band = pd.cut(
        distance,
        bins=[-np.inf, 3.0, 7.0, np.inf],
        labels=["short (<=3 km)", "medium (>3 to 7 km)", "long (>7 km)"],
        right=True,
    ).astype("object")
    distance_rows = []
    for label in (
        "short (<=3 km)",
        "medium (>3 to 7 km)",
        "long (>7 km)",
    ):
        mask = distance_band.eq(label)
        errors = scored.loc[mask, "residual"].to_numpy()
        distance_rows.append(
            {
                "Distance segment": label,
                "Orders": int(mask.sum()),
                "RMSE (min)": _rmse(
                    scored.loc[mask, "actual"], scored.loc[mask, "prediction"].to_numpy()
                ),
                "Residual SD (min)": float(np.std(errors, ddof=1)),
            }
        )

    missing_distance = distance.isna()
    missing_errors = scored.loc[missing_distance, "residual"].to_numpy()
    distance_rows.append(
        {
            "Distance segment": "distance missing",
            "Orders": int(missing_distance.sum()),
            "RMSE (min)": _rmse(
                scored.loc[missing_distance, "actual"],
                scored.loc[missing_distance, "prediction"].to_numpy(),
            ),
            "Residual SD (min)": float(np.std(missing_errors, ddof=1)),
        }
    )
    return pd.DataFrame(segment_rows), pd.DataFrame(distance_rows)


def main() -> None:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    data_dir = ROOT / "data"
    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    for path, frame in ((train_path, train), (test_path, test)):
        if TARGET not in frame or "cancelled" not in frame:
            raise ValueError(f"{path.name} is missing the target or stratification column.")
    if train[TARGET].isna().any() or test[TARGET].isna().any():
        raise ValueError("Part A split has missing delivery-time targets.")

    original_train_hash = hashlib.sha256(train_path.read_bytes()).hexdigest()
    frequency_counts = train["restaurant_id"].value_counts().to_dict()
    fit_frame, validation_frame = train_test_split(
        train,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )
    fit_frame = fit_frame.reset_index(drop=True)
    validation_frame = validation_frame.reset_index(drop=True)
    y_fit = fit_frame[TARGET].astype(float)
    y_validation = validation_frame[TARGET].astype(float)
    x_fit = fit_frame.drop(columns=[TARGET])
    x_validation = validation_frame.drop(columns=[TARGET])
    y_test = test[TARGET].astype(float)
    folds = KFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    experiment_rows: list[dict[str, object]] = []
    family_results: dict[str, dict[str, object]] = {}
    family_templates: dict[str, Pipeline] = {}
    family_best_params: dict[str, dict[str, object]] = {}
    all_grid_rows: list[dict[str, object]] = []

    linear_pipeline = _make_pipeline(
        LinearRegression(), frequency_counts, linear_family=True
    )
    linear_result = _score_single_model(
        pipeline=linear_pipeline,
        x_fit=x_fit,
        y_fit=y_fit,
        x_val=x_validation,
        y_val=y_validation,
        folds=folds,
        family="Linear regression",
        data_version=original_train_hash,
        run_id="linear_regression",
        params={},
        experiment_rows=experiment_rows,
        notes="Five-fold CV and fit use only the 80% ETA fitting partition.",
    )
    family_results["Linear regression"] = linear_result
    family_templates["Linear regression"] = linear_pipeline
    family_best_params["Linear regression"] = {}

    knn_pipeline = _make_pipeline(
        KNeighborsRegressor(n_jobs=-1),
        frequency_counts,
        linear_family=True,
    )
    knn_grid = {"regressor__n_neighbors": list(range(3, 32, 2))}
    knn_search = GridSearchCV(
        knn_pipeline,
        param_grid=knn_grid,
        scoring="neg_root_mean_squared_error",
        cv=folds,
        n_jobs=1,
        refit=False,
        error_score="raise",
    )
    knn_params, knn_result, knn_candidates = _score_search_candidates(
        search=knn_search,
        base_pipeline=knn_pipeline,
        x_fit=x_fit,
        y_fit=y_fit,
        x_val=x_validation,
        y_val=y_validation,
        family="K-nearest neighbours",
        data_version=original_train_hash,
        run_prefix="knn",
        notes="Odd k in 3..31; five-fold shuffled seed-42 CV on fitting partition.",
        experiment_rows=experiment_rows,
    )
    family_results["K-nearest neighbours"] = knn_result
    family_templates["K-nearest neighbours"] = knn_pipeline
    family_best_params["K-nearest neighbours"] = knn_params
    for candidate in knn_candidates:
        all_grid_rows.append(
            {
                "Model family": "K-nearest neighbours",
                "Parameters": _params_json(candidate["params"]),
                "CV RMSE mean (min)": candidate["cv_rmse_mean"],
                "CV RMSE SD (min)": candidate["cv_rmse_std"],
                "Validation RMSE (min)": candidate["val_rmse"],
            }
        )

    ridge_pipeline = _make_pipeline(Ridge(), frequency_counts, linear_family=True)
    ridge_alphas = np.logspace(-3, 4, 10)
    ridge_search = GridSearchCV(
        ridge_pipeline,
        param_grid={"regressor__alpha": ridge_alphas.tolist()},
        scoring="neg_root_mean_squared_error",
        cv=folds,
        n_jobs=1,
        refit=False,
        error_score="raise",
    )
    ridge_params, ridge_result, ridge_candidates = _score_search_candidates(
        search=ridge_search,
        base_pipeline=ridge_pipeline,
        x_fit=x_fit,
        y_fit=y_fit,
        x_val=x_validation,
        y_val=y_validation,
        family="Ridge",
        data_version=original_train_hash,
        run_prefix="ridge_alpha",
        notes="Exhaustive alpha grid; five-fold shuffled seed-42 CV.",
        experiment_rows=experiment_rows,
    )
    family_results["Ridge"] = ridge_result
    family_templates["Ridge"] = ridge_pipeline
    family_best_params["Ridge"] = ridge_params
    for candidate in ridge_candidates:
        all_grid_rows.append(
            {
                "Model family": "Ridge",
                "Parameters": _params_json(candidate["params"]),
                "CV RMSE mean (min)": candidate["cv_rmse_mean"],
                "CV RMSE SD (min)": candidate["cv_rmse_std"],
                "Validation RMSE (min)": candidate["val_rmse"],
            }
        )

    lasso_pipeline = _make_pipeline(
        Lasso(max_iter=20000, random_state=RANDOM_STATE),
        frequency_counts,
        linear_family=True,
    )
    lasso_alphas = np.logspace(-4, 1, 8)
    lasso_search = GridSearchCV(
        lasso_pipeline,
        param_grid={"regressor__alpha": lasso_alphas.tolist()},
        scoring="neg_root_mean_squared_error",
        cv=folds,
        n_jobs=1,
        refit=False,
        error_score="raise",
    )
    lasso_params, lasso_result, lasso_candidates = _score_search_candidates(
        search=lasso_search,
        base_pipeline=lasso_pipeline,
        x_fit=x_fit,
        y_fit=y_fit,
        x_val=x_validation,
        y_val=y_validation,
        family="Lasso",
        data_version=original_train_hash,
        run_prefix="lasso_alpha",
        notes="Eight-point logarithmic alpha grid; five-fold CV.",
        experiment_rows=experiment_rows,
    )
    family_results["Lasso"] = lasso_result
    family_templates["Lasso"] = lasso_pipeline
    family_best_params["Lasso"] = lasso_params
    for candidate in lasso_candidates:
        all_grid_rows.append(
            {
                "Model family": "Lasso",
                "Parameters": _params_json(candidate["params"]),
                "CV RMSE mean (min)": candidate["cv_rmse_mean"],
                "CV RMSE SD (min)": candidate["cv_rmse_std"],
                "Validation RMSE (min)": candidate["val_rmse"],
            }
        )

    elastic_pipeline = _make_pipeline(
        ElasticNet(max_iter=20000, random_state=RANDOM_STATE),
        frequency_counts,
        linear_family=True,
    )
    elastic_alphas = np.logspace(-4, 1, 8)
    elastic_search = GridSearchCV(
        elastic_pipeline,
        param_grid={
            "regressor__alpha": elastic_alphas.tolist(),
            "regressor__l1_ratio": [0.2, 0.5, 0.8],
        },
        scoring="neg_root_mean_squared_error",
        cv=folds,
        n_jobs=1,
        refit=False,
        error_score="raise",
    )
    elastic_params, elastic_result, elastic_candidates = _score_search_candidates(
        search=elastic_search,
        base_pipeline=elastic_pipeline,
        x_fit=x_fit,
        y_fit=y_fit,
        x_val=x_validation,
        y_val=y_validation,
        family="ElasticNet",
        data_version=original_train_hash,
        run_prefix="elasticnet",
        notes="Eight-point log alpha grid x three l1 ratios; five-fold CV.",
        experiment_rows=experiment_rows,
    )
    family_results["ElasticNet"] = elastic_result
    family_templates["ElasticNet"] = elastic_pipeline
    family_best_params["ElasticNet"] = elastic_params
    for candidate in elastic_candidates:
        all_grid_rows.append(
            {
                "Model family": "ElasticNet",
                "Parameters": _params_json(candidate["params"]),
                "CV RMSE mean (min)": candidate["cv_rmse_mean"],
                "CV RMSE SD (min)": candidate["cv_rmse_std"],
                "Validation RMSE (min)": candidate["val_rmse"],
            }
        )

    forest_pipeline = _make_pipeline(
        RandomForestRegressor(
            random_state=RANDOM_STATE,
            n_jobs=1,
            bootstrap=True,
            oob_score=True,
        ),
        frequency_counts,
        linear_family=False,
    )
    forest_distributions = {
        "regressor__n_estimators": [60, 80, 100, 140],
        "regressor__max_depth": [None, 8, 12, 16, 20],
        "regressor__min_samples_split": [2, 5, 10],
        "regressor__min_samples_leaf": [1, 2, 4, 8],
        "regressor__max_features": [0.7, 1.0, "sqrt"],
    }
    forest_search = RandomizedSearchCV(
        forest_pipeline,
        param_distributions=forest_distributions,
        n_iter=20,
        random_state=RANDOM_STATE,
        scoring="neg_root_mean_squared_error",
        cv=folds,
        n_jobs=1,
        refit=False,
        error_score="raise",
    )
    forest_params, forest_result, forest_candidates = _score_search_candidates(
        search=forest_search,
        base_pipeline=forest_pipeline,
        x_fit=x_fit,
        y_fit=y_fit,
        x_val=x_validation,
        y_val=y_validation,
        family="Random forest",
        data_version=original_train_hash,
        run_prefix="random_forest",
        notes="20 sampled configurations; 5-fold CV; no test-based selection.",
        experiment_rows=experiment_rows,
    )
    family_results["Random forest"] = forest_result
    family_templates["Random forest"] = forest_pipeline
    family_best_params["Random forest"] = forest_params
    for candidate in forest_candidates:
        all_grid_rows.append(
            {
                "Model family": "Random forest",
                "Parameters": _params_json(candidate["params"]),
                "CV RMSE mean (min)": candidate["cv_rmse_mean"],
                "CV RMSE SD (min)": candidate["cv_rmse_std"],
                "Validation RMSE (min)": candidate["val_rmse"],
            }
        )

    xgb_params: dict[str, object] = {
        "n_estimators": 600,
        "learning_rate": 0.04,
        "max_depth": 4,
        "min_child_weight": 4,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 2.0,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "n_jobs": 4,
        "random_state": RANDOM_STATE,
    }
    xgb_validation_pipeline, xgb_best_iteration, xgb_validation_rmse = (
        _xgboost_validation_fit(
            x_fit,
            y_fit,
            x_validation,
            y_validation,
            frequency_counts,
        )
    )
    xgb_cv_params = dict(xgb_params)
    xgb_cv_params["n_estimators"] = xgb_best_iteration + 1
    xgb_cv_pipeline = _make_pipeline(
        XGBRegressor(**xgb_cv_params),
        frequency_counts,
        linear_family=False,
    )
    xgb_cv_mean, xgb_cv_std = _run_cross_validation(
        xgb_cv_pipeline, x_fit, y_fit, folds
    )
    xgb_result = {
        "params": xgb_cv_params,
        "cv_rmse_mean": xgb_cv_mean,
        "cv_rmse_std": xgb_cv_std,
        "val_rmse": xgb_validation_rmse,
        "fitted_model": xgb_validation_pipeline,
    }
    family_results["XGBoost"] = xgb_result
    family_templates["XGBoost"] = xgb_cv_pipeline
    family_best_params["XGBoost"] = xgb_cv_params
    experiment_rows.append(
        {
            "run_id": "xgboost_early_stopping",
            "model": "XGBoost",
            "data_version": original_train_hash,
            "params_json": _params_json(
                {**xgb_cv_params, "early_stopping_best_iteration": xgb_best_iteration}
            ),
            "cv_rmse_mean": xgb_cv_mean,
            "cv_rmse_std": xgb_cv_std,
            "val_rmse": xgb_validation_rmse,
            "test_rmse": np.nan,
            "test_mae": np.nan,
            "test_r2": np.nan,
            "notes": (
                "Validation early stopping uses the single shared 20% ETA "
                "validation split; CV estimator has no early-stopping setting."
            ),
        }
    )

    validation_summary = pd.DataFrame(
        [
            {
                "Model": family,
                "Best CV RMSE (min)": result["cv_rmse_mean"],
                "CV SD (min)": result["cv_rmse_std"],
                "Validation RMSE (min)": result["val_rmse"],
                "Selected parameters": _params_json(result["params"]),
            }
            for family, result in family_results.items()
        ]
    ).sort_values("Validation RMSE (min)", ascending=True)

    chosen_family = str(validation_summary.iloc[0]["Model"])
    chosen_validation = family_results[chosen_family]
    chosen_params = dict(chosen_validation["params"])
    chosen_validation_rmse = float(chosen_validation["val_rmse"])

    linear_fitted = family_results["Linear regression"]["fitted_model"]
    linear_features = linear_fitted.named_steps["features"].transform(x_fit)
    linear_matrix = linear_fitted.named_steps["preprocessor"].transform(linear_features)
    if hasattr(linear_matrix, "toarray"):
        linear_dense = linear_matrix.toarray()
    else:
        linear_dense = np.asarray(linear_matrix)
    design_matrix = np.column_stack(
        [np.ones(len(linear_dense)), linear_dense]
    )
    linear_rank = int(np.linalg.matrix_rank(design_matrix))
    expected_rank = int(linear_dense.shape[1] + 1)
    if linear_rank != expected_rank:
        raise AssertionError(
            f"Linear design matrix rank {linear_rank} != expected {expected_rank}."
        )

    linear_estimator = linear_fitted.named_steps["regressor"]
    linear_names = linear_fitted.named_steps[
        "preprocessor"
    ].get_feature_names_out()
    linear_coefficients = pd.DataFrame(
        {"Feature": linear_names, "Coefficient (minutes)": linear_estimator.coef_}
    )
    linear_coefficients["Absolute coefficient"] = linear_coefficients[
        "Coefficient (minutes)"
    ].abs()
    top_linear_coefficients = linear_coefficients.nlargest(
        3, "Absolute coefficient"
    )
    linear_encoder = linear_fitted.named_steps["preprocessor"].named_transformers_[
        "categorical"
    ].named_steps["onehot"]
    baseline_categories = {
        feature: categories[0]
        for feature, categories in zip(CATEGORICAL_FEATURES, linear_encoder.categories_)
    }

    lasso_pipeline_fitted = family_results["Lasso"]["fitted_model"]
    lasso_estimator = lasso_pipeline_fitted.named_steps["regressor"]
    lasso_names = lasso_pipeline_fitted.named_steps[
        "preprocessor"
    ].get_feature_names_out()
    lasso_zero_features = [
        str(lasso_names[index])
        for index in np.flatnonzero(lasso_estimator.coef_ == 0)
    ]

    rf_pipeline = clone(forest_pipeline).set_params(**forest_params)
    rf_pipeline.fit(x_fit, y_fit)
    rf_estimator = rf_pipeline.named_steps["regressor"]
    rf_feature_names = rf_pipeline.named_steps[
        "preprocessor"
    ].get_feature_names_out()
    rf_impurity_table = pd.DataFrame(
        {
            "Feature": rf_feature_names,
            "Importance": rf_estimator.feature_importances_,
        }
    ).sort_values("Importance", ascending=False).head(5)
    rf_val_features = rf_pipeline.named_steps["features"].transform(x_validation)
    rf_val_matrix = rf_pipeline.named_steps["preprocessor"].transform(rf_val_features)
    rf_permutation = permutation_importance(
        rf_estimator,
        rf_val_matrix,
        y_validation,
        scoring="neg_root_mean_squared_error",
        n_repeats=8,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    rf_permutation_table = pd.DataFrame(
        {
            "Feature": rf_feature_names,
            "Importance decrease in validation score": rf_permutation.importances_mean,
            "Permutation SD": rf_permutation.importances_std,
        }
    ).sort_values(
        "Importance decrease in validation score", ascending=False
    ).head(5)

    baseline_mean = float(train[TARGET].mean())
    # The chosen model is refit on the complete Part A training split only
    # after model selection. No test outcomes take part in this fit.
    final_estimator = XGBRegressor(**xgb_cv_params) if chosen_family == "XGBoost" else None
    if chosen_family != "XGBoost":
        final_pipeline = clone(family_templates[chosen_family]).set_params(
            **chosen_params
        )
    else:
        final_pipeline = _make_pipeline(
            final_estimator,
            frequency_counts,
            linear_family=False,
        )
    final_pipeline.fit(train.drop(columns=[TARGET]), train[TARGET].astype(float))
    final_test_prediction = np.asarray(
        final_pipeline.predict(test), dtype=float
    )
    final_test_rmse = _rmse(y_test, final_test_prediction)
    final_test_mae = float(mean_absolute_error(y_test, final_test_prediction))
    final_test_r2 = float(r2_score(y_test, final_test_prediction))
    baseline_prediction = np.full(len(test), baseline_mean, dtype=float)
    baseline_test_rmse = _rmse(y_test, baseline_prediction)
    rf_test_prediction = np.asarray(rf_pipeline.predict(test), dtype=float)
    rf_test_r2 = float(r2_score(y_test, rf_test_prediction))
    improvement_percent = (
        (baseline_test_rmse - final_test_rmse) / baseline_test_rmse * 100.0
    )
    segment_table, distance_table = _test_segment_tables(
        test, y_test, final_test_prediction
    )
    distance_order = distance_table.loc[
        distance_table["Distance segment"].isin(
            ["short (<=3 km)", "medium (>3 to 7 km)", "long (>7 km)"]
        )
    ]
    distance_sds = distance_order["Residual SD (min)"].to_numpy(dtype=float)
    distance_spread = (
        "widens across the ordered bands"
        if distance_sds[-1] > distance_sds[0]
        else "does not widen monotonically from short to long"
    )
    city_weather_peak = segment_table[
        segment_table["Segment"].isin(["City", "Weather", "Peak period"])
    ]
    least_reliable = city_weather_peak.loc[
        city_weather_peak["RMSE (min)"].idxmax()
    ]

    model_path = ROOT / "models" / "eta_pipeline.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, model_path, compress=3)
    model_size_bytes = model_path.stat().st_size
    model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if model_size_bytes >= 25 * 1024 * 1024:
        raise AssertionError(
            f"ETA pipeline is too large: {model_size_bytes} bytes (must be <25 MB)."
        )

    reloaded_pipeline = joblib.load(model_path)
    if reloaded_pipeline.steps[0][0] != "features":
        raise AssertionError("Saved ETA pipeline does not start with feature building.")
    if not isinstance(reloaded_pipeline.steps[0][1], FunctionTransformer):
        raise AssertionError("Saved ETA pipeline first step is not FunctionTransformer.")
    if reloaded_pipeline.steps[0][1].func is not build_features:
        raise AssertionError("Saved ETA pipeline first step is not build_features.")
    five_test_rows = test.head(5).drop(columns=[TARGET])
    five_predictions = reloaded_pipeline.predict(five_test_rows)
    if len(five_predictions) != 5 or not np.isfinite(five_predictions).all():
        raise AssertionError("Reloaded ETA pipeline failed five-row prediction check.")

    experiment_rows.append(
        {
            "run_id": "FINAL",
            "model": chosen_family,
            "data_version": original_train_hash,
            "params_json": _params_json(chosen_params),
            "cv_rmse_mean": chosen_validation["cv_rmse_mean"],
            "cv_rmse_std": chosen_validation["cv_rmse_std"],
            "val_rmse": chosen_validation_rmse,
            "test_rmse": final_test_rmse,
            "test_mae": final_test_mae,
            "test_r2": final_test_r2,
            "notes": (
                "Chosen on the shared validation split, refit on all Part A "
                "training rows, then evaluated once on the held-out test set."
            ),
        }
    )
    experiment_log = pd.DataFrame(experiment_rows, columns=EXPERIMENT_COLUMNS)
    if int(experiment_log["run_id"].eq("FINAL").sum()) != 1:
        raise AssertionError("Experiment log must contain exactly one FINAL row.")
    non_final = experiment_log["run_id"].ne("FINAL")
    if experiment_log.loc[
        non_final, ["test_rmse", "test_mae", "test_r2"]
    ].notna().to_numpy().any():
        raise AssertionError("Non-final experiment rows must not contain test metrics.")
    if not experiment_log["data_version"].eq(original_train_hash).all():
        raise AssertionError("Experiment data_version hashes are inconsistent.")
    if len(experiment_log) < 12:
        raise AssertionError("At least 12 experiment runs are required.")

    experiments_dir = ROOT / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)
    experiment_log.to_csv(experiments_dir / "experiment_log.csv", index=False)

    data_version_table = pd.DataFrame(
        [
            {
                "Dataset": "Part A train.csv",
                "Rows": len(train),
                "Columns": len(train.columns),
                "SHA-256": original_train_hash,
            },
            {
                "Dataset": "Part A test.csv",
                "Rows": len(test),
                "Columns": len(test.columns),
                "SHA-256": hashlib.sha256(test_path.read_bytes()).hexdigest(),
            },
        ]
    )
    baseline_table = pd.DataFrame(
        [
            {
                "Baseline": "Predict Part A training-set mean for every order",
                "Training mean (min)": baseline_mean,
                "Test RMSE (min)": baseline_test_rmse,
            }
        ]
    )
    model_test_table = pd.DataFrame(
        [
            {
                "Model/reporting figure": "Baseline",
                "Test RMSE (min)": baseline_test_rmse,
                "Test MAE (min)": float(mean_absolute_error(y_test, baseline_prediction)),
                "Test R-squared": float(r2_score(y_test, baseline_prediction)),
            },
            {
                "Model/reporting figure": "Random forest (validation-fit, reporting only)",
                "Test RMSE (min)": _rmse(y_test, rf_test_prediction),
                "Test MAE (min)": float(
                    mean_absolute_error(y_test, rf_test_prediction)
                ),
                "Test R-squared": rf_test_r2,
            },
            {
                "Model/reporting figure": f"Chosen final model: {chosen_family}",
                "Test RMSE (min)": final_test_rmse,
                "Test MAE (min)": final_test_mae,
                "Test R-squared": final_test_r2,
            },
        ]
    )
    xgb_iteration_table = pd.DataFrame(
        [
            {
                "XGBoost setup": "600 maximum estimators, early_stopping_rounds=40",
                "Best iteration": xgb_best_iteration,
                "Validation RMSE (min)": xgb_validation_rmse,
                "CV RMSE mean without early stopping (min)": xgb_cv_mean,
                "CV RMSE SD (min)": xgb_cv_std,
            }
        ]
    )
    rf_diagnostics = pd.DataFrame(
        [
            {
                "OOB R-squared (fitting partition)": float(rf_estimator.oob_score_),
                "Validation R-squared": float(
                    r2_score(y_validation, rf_pipeline.predict(x_validation))
                ),
                "Test R-squared (reporting only)": rf_test_r2,
            }
        ]
    )
    grid_report = pd.DataFrame(all_grid_rows)
    lasso_zero_report = pd.DataFrame(
        {"Exactly-zero Lasso coefficients": lasso_zero_features}
    )
    if lasso_zero_report.empty:
        lasso_zero_report = pd.DataFrame(
            [{"Exactly-zero Lasso coefficients": "None"}]
        )

    model_improvement_pass = improvement_percent >= 30.0
    limitations = (
        "This model is trained on a synthetic, one-season dataset; real-world "
        "traffic, restaurant operations, and seasonal shifts may change its errors. "
        f"The highest measured RMSE among the requested validation-independent test "
        f"segments in the city/weather/peak table was {least_reliable['Segment']} "
        f"'{least_reliable['Value']}' ({least_reliable['RMSE (min)']:.2f} minutes), "
        "so operational monitoring and recalibration are needed there."
    )
    report = f"""# Part B — Stage 1: Delivery-Time (ETA) Regression

## Problem, split, and leakage controls

The business goal is to show a delivery-time estimate customers can rely on.
This is a supervised regression task with `delivery_time_min` as its target.
RMSE (minutes) is the primary success metric; the acceptance target is at least
a 30% reduction against the training-mean baseline. The baseline predicts the
Part A training-set target mean for every order.

The original Part A split was used without modification: {len(train)} training
orders and {len(test)} held-out test orders. A single internal 80/20 split of
the Part A training rows (seed 42) produced {len(fit_frame)} fitting rows and
{len(validation_frame)} ETA validation rows; all model validation, random
forest comparison, and XGBoost early stopping use this same validation split.
No test values were used for feature selection, tuning, or model selection.

{_markdown_table(data_version_table)}

The restaurant frequency dictionary was computed once from all Part A
training rows with `train["restaurant_id"].value_counts().to_dict()`. This
feature uses no target; the assessment permits it to be computed on the full
training set. It is embedded in the saved pipeline, and unseen restaurant IDs
map to zero. Imputation values, scaling parameters, and one-hot categories
are fitted only inside each training fold/fit partition.

### Feature engineering

`src/features.py::build_features(df, freq_counts)` is the first step of every
ETA pipeline through `FunctionTransformer(build_features,
kw_args={{"freq_counts": freq_counts}})`. It joins restaurant cuisine, rating,
average preparation time, and price tier; extracts order hour and a peak flag
(19:00-21:59); creates sine/cosine hour encodings, training-set restaurant
frequency, distance-by-adverse-weather interaction, and a short/medium/long
distance bin (<=3 km, >3-7 km, >7 km). The pipeline then median-imputes and
scales numeric inputs and most-frequent-imputes/one-hot-encodes categorical
inputs. Linear-family one-hot encoding drops the first category;
tree-family encoding keeps all categories and ignores unseen values.

### Leakage register

| Source field | ETA feature treatment | Reason / availability |
|---|---|---|
| `order_id` | Excluded | Unique identifier, not a transferable order-time signal. |
| `customer_id` | Excluded | Direct entity identifier; avoids memorisation and is not required by the ETA feature design. |
| `restaurant_id` | Raw ID excluded; training frequency retained | The ID itself is high-cardinality; its count is a target-free training-only aggregate, and restaurant attributes are joined. |
| `order_ts` | Used only to derive hour and peak features | Order time is known at quote time; raw timestamp is not passed to the estimator. |
| `delivery_time_min` | Target; excluded from predictors | This is the outcome being estimated. |
| `cancelled` | Excluded | Outcome occurs after the estimate and is a separate prediction target. |
| `refund_issued` | Excluded | Recorded after outcome; post-outcome leakage. |
| `prep_time_min` | Kept | Treated as an available kitchen preparation estimate at quote time; verify this contract before deploying with actual operations data. |
| `rider_load` | Kept | Treated as the rider's current assigned workload, observable at quote time. |
| Other model inputs | Kept as listed below | Item count, order value, distance, weather, payment/promo, city, and restaurant attributes are order-time context. |

Model input columns after feature engineering: `{", ".join(NUMERIC_FEATURES + CATEGORICAL_FEATURES)}`.

## Baseline and model comparison

{_markdown_table(baseline_table)}

The following family comparison uses 5-fold shuffled seed-42 cross-validation
on the 80% fitting partition and the shared validation partition. Hyperparameter
selection within each family is by cross-validation score; validation RMSE
compares the selected family configurations.

{_markdown_table(validation_summary)}

The final selected family was **{chosen_family}**, with validation RMSE
{chosen_validation_rmse:.4f} minutes and parameters
`{_params_json(chosen_params)}`.

### K-nearest-neighbours selection

Odd neighbour counts from 3 through 31 were evaluated by 5-fold CV:

{_markdown_table(pd.DataFrame([{"k": row["params"]["regressor__n_neighbors"], "Mean CV RMSE (min)": row["cv_rmse_mean"], "CV SD (min)": row["cv_rmse_std"]} for row in knn_candidates]).sort_values("k"))}

### Regularisation search results

Ridge used an exhaustive 10-value logarithmic alpha grid. Lasso used eight
logarithmic alpha values. ElasticNet used the same eight-point alpha grid and
l1 ratios 0.2, 0.5, and 0.8. Each candidate was evaluated with the same
five-fold fitting-partition CV; validation values are reporting results and
were not used to select the penalty strength.

{_markdown_table(grid_report[grid_report["Model family"].isin(["Ridge", "Lasso", "ElasticNet"])])}

For the selected Lasso penalty, {len(lasso_zero_features)} coefficients were
exactly zero:

{_markdown_table(lasso_zero_report)}

Lasso can set coefficients exactly to zero because its L1 penalty has a
non-differentiable point at zero; Ridge's smooth L2 penalty shrinks
coefficients but generally does not make them exactly zero. A zeroed
one-hot coefficient means no fitted difference from that feature's dropped
baseline category.

### Linear model diagnostics

The linear-family transformed design matrix had rank **{linear_rank}** with
**{expected_rank}** columns including its intercept (required full rank).
Linear categorical baseline categories after drop-first encoding:
`{_params_json(baseline_categories)}`.

{_markdown_table(top_linear_coefficients[["Feature", "Coefficient (minutes)"]])}

Because numeric inputs are standardized, each numeric coefficient is the
fitted minute change for a one-standard-deviation feature increase with other
encoded features fixed; each dummy coefficient is relative to the listed
dropped baseline for that categorical feature.

### Random forest and XGBoost diagnostics

The random-forest randomized search sampled 20 configurations, with five-fold
CV; no early stopping was attached to a cross-validated estimator. The selected
RF diagnostic fit used only the fitting partition and enabled out-of-bag
scoring:

{_markdown_table(rf_diagnostics)}

Impurity-based random-forest top five:

{_markdown_table(rf_impurity_table)}

Validation-set permutation-importance top five:

{_markdown_table(rf_permutation_table)}

Impurity importance can favor features with many possible split points,
whereas permutation importance measures the score change when a feature's
validation values are disrupted; correlated predictors can also substitute
for one another and make their rankings differ.

XGBoost early stopping was used only on the shared ETA validation set. Its
cross-validation comparison used a separate estimator without early stopping
(no CV fold was passed as an evaluation set):

{_markdown_table(xgb_iteration_table)}

## Test-set result and acceptance threshold

Only after all choices were fixed, the selected pipeline was refit on all
{len(train)} Part A training rows and evaluated on the {len(test)} held-out
test rows. The baseline and internal-fit random-forest figures below are
reporting-only comparisons; no test figure was used to make a model choice.

{_markdown_table(model_test_table)}

Final selected model test RMSE: **{final_test_rmse:.4f} minutes**.
Improvement over baseline: **{improvement_percent:.2f}%** (required >=30%:
**{"PASS" if model_improvement_pass else "NOT MET"}**). Test MAE is
{final_test_mae:.4f} minutes, so the average absolute error on held-out orders
is approximately {final_test_mae:.1f} minutes.

Test residual (actual minus predicted) mean: {float(np.mean(y_test.to_numpy() - final_test_prediction)):.4f} minutes;
sample standard deviation: {float(np.std(y_test.to_numpy() - final_test_prediction, ddof=1)):.4f} minutes.

### Segment error analysis

{_markdown_table(segment_table)}

Distance bands use short <=3 km, medium >3 to <=7 km, and long >7 km.
Missing-distance orders are excluded from those three bands and shown
separately:

{_markdown_table(distance_table)}

Residual spread **{distance_spread}**: residual standard deviations from short
to long are {distance_sds[0]:.3f}, {distance_sds[1]:.3f}, and
{distance_sds[2]:.3f} minutes, respectively. Estimates should be presented as
an expected range rather than a guarantee, particularly for segments with
larger measured errors.

Limitations: {limitations} The synthetic data cover only the generator's
January-April 2026 distribution and do not include live road traffic,
restaurant queue state, or route changes.

## Saved model artifact

- Path: `models/eta_pipeline.joblib`
- Size: {model_size_bytes:,} bytes ({model_size_bytes / (1024 * 1024):.3f} MiB;
  limit <25 MB).
- SHA-256: `{model_sha256}`
- Reload test: passed; the deserialized pipeline predicted five test rows.
- Pipeline first step: `FunctionTransformer(build_features,
  kw_args={{"freq_counts": ...}})`.

Never load a joblib model from an untrusted source: deserializing a malicious
pickle can execute arbitrary code.

## Experiment tracking

`experiments/experiment_log.csv` contains {len(experiment_log)} rows and the
required columns. Every run records SHA-256 `{original_train_hash}` for
`data/train.csv`; only the single `FINAL` row contains test RMSE, MAE, and
R-squared.

## Reproducibility and versions

Run from the repository root:

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts\partB_eta.py
```

Python 3.11; NumPy {np.__version__}; pandas {pd.__version__}; SciPy
{scipy.__version__}; scikit-learn {sklearn.__version__}; XGBoost
{__import__("xgboost").__version__}.
"""
    report_path = ROOT / "reports" / "partB_eta_model.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")

    print(f"Part A training orders: {len(train)}; test orders: {len(test)}")
    print(
        f"Internal ETA split: fit={len(fit_frame)}, validation={len(validation_frame)} "
        f"(80/20, random_state={RANDOM_STATE})"
    )
    print(
        f"Linear design rank: {linear_rank}/{expected_rank} (including intercept)"
    )
    print(f"Experiment rows: {len(experiment_log)}; FINAL test-metric rows: 1")
    print(f"Selected model: {chosen_family}")
    print(f"Baseline test RMSE: {baseline_test_rmse:.6f} minutes")
    print(f"Selected test RMSE: {final_test_rmse:.6f} minutes")
    print(f"Selected test MAE: {final_test_mae:.6f} minutes")
    print(f"RMSE improvement: {improvement_percent:.4f}%")
    print(
        f"RF OOB R2: {rf_estimator.oob_score_:.6f}; "
        f"validation R2: {r2_score(y_validation, rf_pipeline.predict(x_validation)):.6f}; "
        f"test R2 (reporting): {rf_test_r2:.6f}"
    )
    print(f"XGBoost best iteration: {xgb_best_iteration}")
    print(
        f"ETA pipeline: {model_path.relative_to(ROOT)} "
        f"({model_size_bytes} bytes, SHA-256 {model_sha256})"
    )
    print(
        "Reloaded ETA pipeline five-row prediction check: PASS "
        f"({len(five_predictions)} finite predictions)"
    )
    print(
        "Acceptance threshold >=30%: "
        f"{'PASS' if model_improvement_pass else 'FAIL'}"
    )
    print(f"Report: {report_path.relative_to(ROOT)}")
    if not model_improvement_pass:
        raise AssertionError(
            "Selected model did not meet the 30% test RMSE improvement criterion."
        )


if __name__ == "__main__":
    main()
