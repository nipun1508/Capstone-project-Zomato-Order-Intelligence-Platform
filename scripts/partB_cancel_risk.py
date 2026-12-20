"""Train, compare, and evaluate Part B Stage 2 cancellation-risk models."""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cancellation import (  # noqa: E402
    CANCELLATION_TARGET,
    LEAKAGE_COLUMNS,
    make_cancellation_pipeline,
    prepare_cancellation_data,
    restaurant_frequency_counts,
)

RANDOM_STATE = 42
N_SPLITS = 5
COST_FALSE_NEGATIVE_INR = 120
COST_FALSE_POSITIVE_INR = 15
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)
TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"
MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
REPORT_PATH = ROOT / "reports" / "partB_cancel_risk.md"
EXPERIMENT_PATH = ROOT / "experiments" / "partB_cancel_experiment_log.csv"


def _jsonable_params(pipeline) -> str:
    classifier = pipeline.named_steps["classifier"]
    params = classifier.get_params(deep=False)
    if "sampler" in pipeline.named_steps and pipeline.named_steps["sampler"] != "passthrough":
        params["sampler"] = pipeline.named_steps["sampler"].get_params(deep=False)
    return json.dumps(params, sort_keys=True, default=str)


def _fit_with_training_class_ratio(pipeline, y_train: pd.Series):
    classifier = pipeline.named_steps["classifier"]
    if isinstance(classifier, XGBClassifier):
        counts = np.bincount(np.asarray(y_train, dtype=int), minlength=2)
        if counts[1] == 0:
            raise ValueError("A training fold has no cancellation-positive examples.")
        pipeline.set_params(
            classifier__scale_pos_weight=float(counts[0] / counts[1])
        )
    return pipeline


def _metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float | int]:
    predicted = (probability >= 0.5).astype("int8")
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _evaluate_cv(
    name: str,
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    data_version: str,
    experiment_rows: list[dict[str, object]],
) -> tuple[dict[str, float], np.ndarray]:
    oof_probability = np.full(len(y), np.nan, dtype=float)
    fold_results: list[dict[str, float | int]] = []
    for fold_number, (fit_indices, validation_indices) in enumerate(folds, start=1):
        X_fit = X.iloc[fit_indices]
        y_fit = y.iloc[fit_indices]
        X_validation = X.iloc[validation_indices]
        y_validation = y.iloc[validation_indices]
        fold_pipeline = clone(pipeline)
        fold_pipeline.set_params(
            feature_builder__kw_args={
                "freq_counts": restaurant_frequency_counts(X_fit)
            }
        )
        fold_pipeline = _fit_with_training_class_ratio(fold_pipeline, y_fit)
        fold_pipeline.fit(X_fit, y_fit)
        probability = fold_pipeline.predict_proba(X_validation)[:, 1]
        if not np.isfinite(probability).all():
            raise AssertionError(f"{name} produced non-finite fold probabilities.")
        oof_probability[validation_indices] = probability
        scores = _metrics(y_validation.to_numpy(), probability)
        fold_results.append(scores)
        experiment_rows.append(
            {
                "stage": "CV",
                "experiment": name,
                "fold": fold_number,
                "seed": RANDOM_STATE,
                "data_version": data_version,
                "fit_rows": len(fit_indices),
                "validation_rows": len(validation_indices),
                **scores,
                "threshold": 0.5,
                "cost_inr_per_1000": np.nan,
                "params_json": _jsonable_params(fold_pipeline),
                "notes": "Fold-fitted feature frequency, imputation, scaling, encoding, and sampler.",
            }
        )
    if np.isnan(oof_probability).any():
        raise AssertionError(f"{name} did not produce exactly one OOF prediction per row.")
    summary = {
        f"mean_{metric}": float(np.mean([row[metric] for row in fold_results]))
        for metric in ("precision", "recall", "f1", "pr_auc", "roc_auc")
    }
    summary["std_pr_auc"] = float(
        np.std([row["pr_auc"] for row in fold_results], ddof=0)
    )
    pooled_oof = _metrics(y.to_numpy(), oof_probability)
    summary.update({f"oof_{key}": value for key, value in pooled_oof.items()})
    return summary, oof_probability


def _threshold_metrics(
    y_true: np.ndarray, probability: np.ndarray, threshold: float
) -> dict[str, float | int]:
    predicted = (probability >= threshold).astype("int8")
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    cost = (
        COST_FALSE_NEGATIVE_INR * fn + COST_FALSE_POSITIVE_INR * fp
    ) * 1000.0 / len(y_true)
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "cost_inr_per_1000": float(cost),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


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
        values = []
        for value in row:
            if pd.isna(value):
                values.append("")
            elif isinstance(value, (float, np.floating)):
                values.append(f"{float(value):.6f}")
            else:
                values.append(str(value).replace("|", r"\|").replace("\n", " "))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _confusion_frame(scores: dict[str, float | int]) -> pd.DataFrame:
    return pd.DataFrame(
        [[scores["tn"], scores["fp"]], [scores["fn"], scores["tp"]]],
        index=pd.Index(["Actual 0", "Actual 1"], name=""),
        columns=["Predicted 0", "Predicted 1"],
    )


def _dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def _shap_report(
    xgb_pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    feature_builder = xgb_pipeline.named_steps["feature_builder"]
    preprocessor = xgb_pipeline.named_steps["preprocessor"]
    classifier = xgb_pipeline.named_steps["classifier"]
    transformed = _dense(preprocessor.transform(feature_builder.transform(X_test)))
    names = preprocessor.get_feature_names_out()
    explainer = shap.TreeExplainer(
        classifier,
        model_output="raw",
        feature_perturbation="tree_path_dependent",
    )
    values = np.asarray(explainer.shap_values(transformed))
    if values.ndim == 3:
        values = values[..., -1]
    base_values = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    base_value = float(base_values[-1])
    margins = np.asarray(
        classifier.predict(transformed, output_margin=True), dtype=float
    )
    additivity_error = float(
        np.max(np.abs(values.sum(axis=1) + base_value - margins))
    )
    if additivity_error > 1e-5:
        raise AssertionError(
            f"SHAP raw-margin additivity failed: maximum error {additivity_error:.3g}"
        )

    importance = pd.DataFrame(
        {
            "feature": names,
            "mean_abs_shap_raw_margin": np.mean(np.abs(values), axis=0),
        }
    ).sort_values("mean_abs_shap_raw_margin", ascending=False)
    positive_probability = classifier.predict_proba(transformed)[:, 1]
    example_indices = {
        "highest predicted": int(np.argmax(positive_probability)),
        "near median predicted": int(
            np.argmin(np.abs(positive_probability - np.median(positive_probability)))
        ),
        "lowest predicted": int(np.argmin(positive_probability)),
    }
    example_rows: list[dict[str, object]] = []
    for label, row_index in example_indices.items():
        top = np.argsort(np.abs(values[row_index]))[::-1][:3]
        row = {
            "example": label,
            "test_row_position": row_index,
            "actual_cancelled": int(y_test.iloc[row_index]),
            "predicted_probability": float(positive_probability[row_index]),
            "raw_margin": float(margins[row_index]),
            "base_value": base_value,
            "additivity_error": float(
                abs(values[row_index].sum() + base_value - margins[row_index])
            ),
        }
        for rank, feature_index in enumerate(top, start=1):
            row[f"feature_{rank}"] = str(names[feature_index])
            row[f"shap_{rank}"] = float(values[row_index, feature_index])
        positive_drivers = [
            f"{str(names[index]).replace('numeric__', '').replace('categorical__', '').replace('_', ' ')} "
            f"(+{values[row_index, index]:.3f})"
            for index in top
            if values[row_index, index] > 0
        ]
        negative_drivers = [
            f"{str(names[index]).replace('numeric__', '').replace('categorical__', '').replace('_', ' ')} "
            f"({values[row_index, index]:.3f})"
            for index in top
            if values[row_index, index] < 0
        ]
        interpretation = []
        if positive_drivers:
            interpretation.append(
                "Raised risk relative to baseline: " + ", ".join(positive_drivers)
            )
        if negative_drivers:
            interpretation.append(
                "Lowered risk relative to baseline: " + ", ".join(negative_drivers)
            )
        row["plain_language_interpretation"] = "; ".join(interpretation)
        example_rows.append(row)
    return (
        importance.head(5).reset_index(drop=True),
        pd.DataFrame(example_rows),
        base_value,
        additivity_error,
    )


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")
    train_frame = pd.read_csv(TRAIN_PATH)
    test_frame = pd.read_csv(TEST_PATH)
    train_hash = hashlib.sha256(TRAIN_PATH.read_bytes()).hexdigest()
    X_train, y_train = prepare_cancellation_data(train_frame)
    X_test, y_test = prepare_cancellation_data(test_frame)
    training_freq_counts = restaurant_frequency_counts(X_train)
    if len(train_frame) != 9568 or len(test_frame) != 2392:
        raise AssertionError("Part A split row counts changed; refusing to continue.")
    if set(y_train.unique()) != {0, 1} or set(y_test.unique()) != {0, 1}:
        raise AssertionError("Both splits must contain both cancellation classes.")
    if not set(LEAKAGE_COLUMNS).isdisjoint(X_train.columns):
        raise AssertionError("Leakage columns reached cancellation model inputs.")

    folds = list(
        StratifiedKFold(
            n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
        ).split(X_train, y_train)
    )
    experiment_rows: list[dict[str, object]] = []
    candidates = {
        "default_logistic": make_cancellation_pipeline(
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            freq_counts=training_freq_counts,
        ),
        "class_weighted_logistic": make_cancellation_pipeline(
            LogisticRegression(
                class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE
            ),
            freq_counts=training_freq_counts,
        ),
        "smote_logistic": make_cancellation_pipeline(
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            sampler=SMOTE(random_state=RANDOM_STATE, k_neighbors=5),
            freq_counts=training_freq_counts,
        ),
        "weighted_random_forest": make_cancellation_pipeline(
            RandomForestClassifier(
                n_estimators=300,
                max_features="sqrt",
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            freq_counts=training_freq_counts,
        ),
        "xgboost_scale_pos_weight": make_cancellation_pipeline(
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                n_estimators=250,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_lambda=2.0,
                scale_pos_weight=1.0,
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            freq_counts=training_freq_counts,
        ),
    }

    summaries: dict[str, dict[str, float]] = {}
    oof_probabilities: dict[str, np.ndarray] = {}
    for name, pipeline in candidates.items():
        print(f"Cross-validating {name}...")
        summaries[name], oof_probabilities[name] = _evaluate_cv(
            name,
            pipeline,
            X_train,
            y_train,
            folds,
            train_hash,
            experiment_rows,
        )

    alpha_values = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03]
    tree_summaries: dict[float, dict[str, float]] = {}
    tree_pipelines: dict[float, object] = {}
    unpruned_pipeline = make_cancellation_pipeline(
        DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE),
        freq_counts=training_freq_counts,
    )
    print("Cross-validating unpruned Gini tree...")
    unpruned_summary, _ = _evaluate_cv(
        "unpruned_gini_tree",
        unpruned_pipeline,
        X_train,
        y_train,
        folds,
        train_hash,
        experiment_rows,
    )
    for alpha in alpha_values:
        name = f"pruned_gini_tree_alpha_{alpha:g}"
        pipeline = make_cancellation_pipeline(
            DecisionTreeClassifier(
                criterion="gini",
                ccp_alpha=alpha,
                random_state=RANDOM_STATE,
            ),
            freq_counts=training_freq_counts,
        )
        print(f"Cross-validating {name}...")
        tree_summaries[alpha], _ = _evaluate_cv(
            name,
            pipeline,
            X_train,
            y_train,
            folds,
            train_hash,
            experiment_rows,
        )
        tree_pipelines[alpha] = pipeline
    selected_alpha = max(
        alpha_values, key=lambda alpha: tree_summaries[alpha]["mean_pr_auc"]
    )
    pruned_pipeline = tree_pipelines[selected_alpha]

    selected_name = max(
        candidates, key=lambda name: summaries[name]["mean_pr_auc"]
    )
    selected_pipeline = candidates[selected_name]
    selected_oof_probability = oof_probabilities[selected_name]
    threshold_rows = [
        _threshold_metrics(y_train.to_numpy(), selected_oof_probability, threshold)
        for threshold in THRESHOLDS
    ]
    threshold_table = pd.DataFrame(threshold_rows)
    minimum_cost = float(threshold_table["cost_inr_per_1000"].min())
    tied_thresholds = threshold_table.loc[
        np.isclose(threshold_table["cost_inr_per_1000"], minimum_cost), "threshold"
    ]
    selected_threshold = float(tied_thresholds.min())
    selected_oof_metrics = _threshold_metrics(
        y_train.to_numpy(), selected_oof_probability, selected_threshold
    )
    experiment_rows.append(
        {
            "stage": "OOF_THRESHOLD",
            "experiment": selected_name,
            "fold": "pooled_oof",
            "seed": RANDOM_STATE,
            "data_version": train_hash,
            "fit_rows": len(y_train),
            "validation_rows": len(y_train),
            **_metrics(y_train.to_numpy(), selected_oof_probability),
            **selected_oof_metrics,
            "params_json": _jsonable_params(selected_pipeline),
            "notes": "Threshold chosen only from common training-fold OOF probabilities.",
        }
    )

    # Fit the deployable model only after selection and OOF thresholding.
    final_pipeline = _fit_with_training_class_ratio(
        clone(selected_pipeline), y_train
    )
    final_pipeline.set_params(
        feature_builder__kw_args={"freq_counts": training_freq_counts}
    )
    final_pipeline.fit(X_train, y_train)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, MODEL_PATH)
    threshold_payload = {
        "threshold": selected_threshold,
        "selected_model": selected_name,
        "selection_metric": "highest mean 5-fold average precision (PR-AUC)",
        "threshold_selection": "minimum INR cost per 1,000 on training-only 5-fold OOF predictions",
        "threshold_grid": [float(value) for value in THRESHOLDS],
        "cost_false_negative_inr": COST_FALSE_NEGATIVE_INR,
        "cost_false_positive_inr": COST_FALSE_POSITIVE_INR,
        "cost_per_1000_formula": "(120 * FN + 15 * FP) * 1000 / number_of_training_orders",
        "tie_break": "lowest threshold among equal minimum-cost thresholds",
        "training_rows": int(len(y_train)),
        "training_positive_count": int(y_train.sum()),
        "training_data_sha256": train_hash,
        "cv_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "oof_cost_inr_per_1000": selected_oof_metrics["cost_inr_per_1000"],
        "oof_precision": selected_oof_metrics["precision"],
        "oof_recall": selected_oof_metrics["recall"],
    }
    THRESHOLD_PATH.write_text(
        json.dumps(threshold_payload, indent=2) + "\n", encoding="utf-8"
    )

    # Held-out test data is read only after model/threshold selection and fitting.
    final_test_probability = final_pipeline.predict_proba(X_test)[:, 1]
    if not np.isfinite(final_test_probability).all():
        raise AssertionError("Selected pipeline generated non-finite test probabilities.")
    test_at_threshold = _threshold_metrics(
        y_test.to_numpy(), final_test_probability, selected_threshold
    )
    test_at_half = _threshold_metrics(y_test.to_numpy(), final_test_probability, 0.5)
    test_auc = float(roc_auc_score(y_test, final_test_probability))
    test_ap = float(average_precision_score(y_test, final_test_probability))
    test_accuracy = float(
        accuracy_score(y_test, final_test_probability >= selected_threshold)
    )

    # Required diagnostic fits are training-only; their test scores are reported,
    # never used to change the selected model or threshold.
    unpruned_final = clone(unpruned_pipeline).set_params(
        feature_builder__kw_args={"freq_counts": training_freq_counts}
    ).fit(X_train, y_train)
    pruned_final = clone(pruned_pipeline).set_params(
        feature_builder__kw_args={"freq_counts": training_freq_counts}
    ).fit(X_train, y_train)
    unpruned_train_ap = float(
        average_precision_score(y_train, unpruned_final.predict_proba(X_train)[:, 1])
    )
    unpruned_test_ap = float(
        average_precision_score(y_test, unpruned_final.predict_proba(X_test)[:, 1])
    )
    pruned_train_ap = float(
        average_precision_score(y_train, pruned_final.predict_proba(X_train)[:, 1])
    )
    pruned_test_ap = float(
        average_precision_score(y_test, pruned_final.predict_proba(X_test)[:, 1])
    )
    unpruned_tree = unpruned_final.named_steps["classifier"]
    positive_rate = float(y_train.mean())
    hand_root_gini = 1.0 - positive_rate**2 - (1.0 - positive_rate) ** 2
    sklearn_root_gini = float(unpruned_tree.tree_.impurity[0])
    if not np.isclose(hand_root_gini, sklearn_root_gini, atol=1e-12):
        raise AssertionError("Hand-computed and fitted root Gini values disagree.")

    pruned_feature_names = pruned_final.named_steps[
        "preprocessor"
    ].get_feature_names_out()
    tree_rules = export_text(
        pruned_final.named_steps["classifier"],
        feature_names=list(pruned_feature_names),
        max_depth=3,
    )

    selected_tree_name = max(
        ("weighted_random_forest", "xgboost_scale_pos_weight"),
        key=lambda name: summaries[name]["mean_pr_auc"],
    )
    if selected_tree_name != "xgboost_scale_pos_weight":
        raise RuntimeError(
            "The best tree ensemble is not XGBoost, which is required for the "
            "assessment's raw-margin SHAP additivity check."
        )

    # XGBoost exposes the raw margin required for a faithful additive SHAP check.
    xgb_pipeline = _fit_with_training_class_ratio(
        clone(candidates["xgboost_scale_pos_weight"]), y_train
    )
    xgb_pipeline.set_params(
        feature_builder__kw_args={"freq_counts": training_freq_counts}
    )
    xgb_pipeline.fit(X_train, y_train)
    shap_importance, shap_examples, shap_base, shap_max_error = _shap_report(
        xgb_pipeline, X_test, y_test
    )

    # Intentional leakage demonstration only; this pipeline is never saved or
    # considered for operational model selection.
    leak_demo = SklearnPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            ),
        ]
    )
    leak_features = ["refund_issued", "delivery_time_min"]
    leak_demo.fit(train_frame[leak_features], y_train)
    leak_probability = leak_demo.predict_proba(test_frame[leak_features])[:, 1]
    leak_roc_auc = float(roc_auc_score(y_test, leak_probability))

    dummy = DummyClassifier(strategy="most_frequent").fit(
        np.zeros((len(y_train), 1)), y_train
    )
    train_dummy_accuracy = float(
        accuracy_score(y_train, dummy.predict(np.zeros((len(y_train), 1))))
    )
    test_dummy_accuracy = float(
        accuracy_score(y_test, dummy.predict(np.zeros((len(y_test), 1))))
    )
    train_no_skill_ap = float(y_train.mean())
    test_no_skill_ap = float(y_test.mean())

    test_negative_examples = np.flatnonzero(y_test.to_numpy() == 0)[:2]
    test_positive_examples = np.flatnonzero(y_test.to_numpy() == 1)[:3]
    example_positions = np.concatenate(
        [test_negative_examples, test_positive_examples]
    )
    probability_examples = pd.DataFrame(
        {
            "example": [
                f"class-{int(y_test.iloc[i])} example {rank}"
                for rank, i in enumerate(example_positions, start=1)
            ],
            "actual_cancelled": y_test.iloc[example_positions].to_numpy(),
            "predicted_probability": final_test_probability[example_positions],
        }
    )
    logistic_oof_scores = {
        name: {
            key.removeprefix("oof_"): value
            for key, value in summaries[name].items()
            if key.startswith("oof_")
        }
        for name in ("default_logistic", "class_weighted_logistic")
    }
    train_negative_examples = np.flatnonzero(y_train.to_numpy() == 0)[:2]
    train_positive_examples = np.flatnonzero(y_train.to_numpy() == 1)[:3]
    logistic_example_positions = np.concatenate(
        [train_negative_examples, train_positive_examples]
    )
    logistic_probability_examples = pd.DataFrame(
        {
            "training example": [
                f"OOF class-{int(y_train.iloc[index])} example {rank}"
                for rank, index in enumerate(logistic_example_positions, start=1)
            ],
            "actual_cancelled": y_train.iloc[logistic_example_positions].to_numpy(),
            "default logistic OOF probability": oof_probabilities[
                "default_logistic"
            ][logistic_example_positions],
            "weighted logistic OOF probability": oof_probabilities[
                "class_weighted_logistic"
            ][logistic_example_positions],
        }
    )

    model_summary = pd.DataFrame(
        [
            {
                "Model": name,
                "Mean precision": result["mean_precision"],
                "Mean recall": result["mean_recall"],
                "Mean F1": result["mean_f1"],
                "Mean PR-AUC": result["mean_pr_auc"],
                "PR-AUC SD": result["std_pr_auc"],
                "Mean ROC-AUC": result["mean_roc_auc"],
                "OOF TN": result["oof_tn"],
                "OOF FP": result["oof_fp"],
                "OOF FN": result["oof_fn"],
                "OOF TP": result["oof_tp"],
            }
            for name, result in summaries.items()
        ]
    ).sort_values("Mean PR-AUC", ascending=False)
    tree_summary = pd.DataFrame(
        [
            {
                "Tree": "Unpruned Gini",
                "ccp_alpha": 0.0,
                "Mean CV PR-AUC": unpruned_summary["mean_pr_auc"],
                "Fold PR-AUC SD": unpruned_summary["std_pr_auc"],
                "Train PR-AUC": unpruned_train_ap,
                "Test PR-AUC": unpruned_test_ap,
                "Train-test gap": unpruned_train_ap - unpruned_test_ap,
            },
            {
                "Tree": "Pruned Gini",
                "ccp_alpha": selected_alpha,
                "Mean CV PR-AUC": tree_summaries[selected_alpha]["mean_pr_auc"],
                "Fold PR-AUC SD": tree_summaries[selected_alpha]["std_pr_auc"],
                "Train PR-AUC": pruned_train_ap,
                "Test PR-AUC": pruned_test_ap,
                "Train-test gap": pruned_train_ap - pruned_test_ap,
            },
        ]
    )
    threshold_comparison = pd.DataFrame(
        [
            {"Evaluation": "Training OOF, selected threshold", **selected_oof_metrics},
            {"Evaluation": "Held-out test, selected threshold", **test_at_threshold},
            {"Evaluation": "Held-out test, threshold 0.50", **test_at_half},
        ]
    )

    experiment_rows.extend(
        [
            {
                "stage": "TEST_DIAGNOSTIC",
                "experiment": "selected_pipeline",
                "fold": "held_out_test",
                "seed": RANDOM_STATE,
                "data_version": train_hash,
                "fit_rows": len(y_train),
                "validation_rows": len(y_test),
                **_metrics(y_test.to_numpy(), final_test_probability),
                **test_at_threshold,
                "params_json": _jsonable_params(final_pipeline),
                "notes": "Final held-out evaluation after CV model and OOF threshold selection.",
            },
            {
                "stage": "TEST_DIAGNOSTIC",
                "experiment": "leakage_demo_only",
                "fold": "held_out_test",
                "seed": RANDOM_STATE,
                "data_version": train_hash,
                "fit_rows": len(y_train),
                "validation_rows": len(y_test),
                "precision": np.nan,
                "recall": np.nan,
                "f1": np.nan,
                "pr_auc": np.nan,
                "roc_auc": leak_roc_auc,
                "tn": np.nan,
                "fp": np.nan,
                "fn": np.nan,
                "tp": np.nan,
                "threshold": np.nan,
                "cost_inr_per_1000": np.nan,
                "params_json": json.dumps({"features": leak_features}),
                "notes": "Post-outcome leakage demonstration only; never used for selection or saved.",
            },
            {
                "stage": "TEST_DIAGNOSTIC",
                "experiment": "unpruned_gini_tree",
                "fold": "held_out_test",
                "seed": RANDOM_STATE,
                "data_version": train_hash,
                "fit_rows": len(y_train),
                "validation_rows": len(y_test),
                **_metrics(
                    y_test.to_numpy(),
                    unpruned_final.predict_proba(X_test)[:, 1],
                ),
                "threshold": 0.5,
                "cost_inr_per_1000": np.nan,
                "params_json": _jsonable_params(unpruned_final),
                "notes": "Test diagnostic only; not used for model selection.",
            },
            {
                "stage": "TEST_DIAGNOSTIC",
                "experiment": "pruned_gini_tree",
                "fold": "held_out_test",
                "seed": RANDOM_STATE,
                "data_version": train_hash,
                "fit_rows": len(y_train),
                "validation_rows": len(y_test),
                **_metrics(
                    y_test.to_numpy(),
                    pruned_final.predict_proba(X_test)[:, 1],
                ),
                "threshold": 0.5,
                "cost_inr_per_1000": np.nan,
                "params_json": _jsonable_params(pruned_final),
                "notes": "Test diagnostic only; pruning alpha selected using training CV.",
            },
        ]
    )
    experiment_frame = pd.DataFrame(experiment_rows)
    EXPERIMENT_PATH.parent.mkdir(parents=True, exist_ok=True)
    experiment_frame.to_csv(EXPERIMENT_PATH, index=False)

    model_size = MODEL_PATH.stat().st_size
    model_hash = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    if model_size >= 25 * 1024 * 1024:
        raise AssertionError(f"Cancellation model exceeds 25 MB: {model_size} bytes.")
    reloaded = joblib.load(MODEL_PATH)
    reload_probabilities = reloaded.predict_proba(X_test.head(5))[:, 1]
    if not np.isfinite(reload_probabilities).all():
        raise AssertionError("Reloaded cancellation pipeline predictions are not finite.")
    if not np.allclose(
        reload_probabilities, final_test_probability[:5], atol=1e-12, rtol=0.0
    ):
        raise AssertionError("Reloaded cancellation pipeline changed predictions.")

    train_counts = y_train.value_counts().sort_index()
    test_counts = y_test.value_counts().sort_index()
    data_counts = pd.DataFrame(
        [
            {
                "Split": "Train",
                "Rows": len(y_train),
                "Not cancelled (0)": int(train_counts[0]),
                "Cancelled (1)": int(train_counts[1]),
                "Positive share": float(y_train.mean()),
                "Never-cancelled accuracy": train_dummy_accuracy,
                "No-skill PR-AUC": train_no_skill_ap,
            },
            {
                "Split": "Test",
                "Rows": len(y_test),
                "Not cancelled (0)": int(test_counts[0]),
                "Cancelled (1)": int(test_counts[1]),
                "Positive share": float(y_test.mean()),
                "Never-cancelled accuracy": test_dummy_accuracy,
                "No-skill PR-AUC": test_no_skill_ap,
            },
        ]
    )

    report = f"""# Part B — Stage 2: Cancellation Risk

## Scope, target, and data split

This is a binary classification task. `cancelled=1` is the rare positive class.
The existing Part A split is unchanged: {len(y_train)} training rows and
{len(y_test)} held-out test rows. The model-input source is `data/train.csv`
and `data/test.csv`, not the already-imputed copies: each CV fold learns its
own restaurant counts, imputation, scaling, one-hot categories, and (where
used) resampling from that fold's fitting rows.

| Split | Rows | Not cancelled | Cancelled | Positive share | Never-cancelled accuracy | No-skill PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
{_markdown_table(data_counts).splitlines()[2]}
{_markdown_table(data_counts).splitlines()[3]}

Accuracy is a weak headline because predicting every order as not cancelled
already achieves {test_dummy_accuracy:.2%} test accuracy while detecting no
cancellations. ROC-AUC measures ranking across false-positive rates but can
look favorable when negatives dominate; PR-AUC focuses on positive-class
precision and recall. The no-skill PR-AUC reference is the cancellation share
({train_no_skill_ap:.4f} train, {test_no_skill_ap:.4f} test).

## Leakage controls and prediction-time feature contract

`data/generate_data.py` constructs cancellations using order-time inputs:
distance, rider load, adverse weather, cash-on-delivery, basket value, and
promotion. The estimator receives the shared `build_features` output: order
hour/peak/cyclic features, order-time numeric and categorical fields, and
restaurant attributes. `order_id` and `customer_id` are excluded identifiers.
`delivery_time_min` and `refund_issued` are rejected by the feature builder and
excluded from every operational classifier. Restaurant frequency counts are
computed from each fitting partition only and passed to the shared
`build_features` function through `FunctionTransformer(build_features,
kw_args={"freq_counts": ...})`. Each CV fold receives counts from that fold's
fit rows; the saved pipeline embeds counts from all Part A training rows.

The leakage-only logistic regression intentionally uses
`refund_issued` and `delivery_time_min`, is trained on training rows, and is
reported only as a diagnostic. Its held-out test ROC-AUC is
**{leak_roc_auc:.6f}**. It is not saved or considered for model selection.
`refund_issued` is nearly a direct copy of the label in the generator;
`delivery_time_min` is post-order outcome information, regardless of its
correlation with cancellation.

`prep_time_min`, `rider_load`, weather, and order-time restaurant attributes
are treated as information available when the cancellation-risk estimate is
requested. In a real deployment, the operational timing/meaning of prep time
and rider load must be confirmed; this synthetic dataset does not carry
feature-availability timestamps.

## Cross-validation model comparison

All five candidates use the same stratified shuffled 5-fold split
(`random_state=42`). Every fold fits feature construction, imputation,
scaling, one-hot encoding, and any oversampling on the fold's training rows
only. Threshold 0.50 is used for fold precision/recall/F1 and confusion
counts. The selection rule is highest mean fold PR-AUC; held-out test values
are not used to select a model or threshold.

{_markdown_table(model_summary)}

Selected candidate: **{selected_name}**, chosen by the largest mean CV
PR-AUC ({summaries[selected_name]['mean_pr_auc']:.6f}). For context, the
fold PR-AUC values and their standard deviation are recorded in
`experiments/partB_cancel_experiment_log.csv`; candidate parameter settings
and the training-data SHA-256 are recorded there as well.

The candidate designs are: unweighted logistic regression; logistic
regression with `class_weight="balanced"`; logistic regression with
`SMOTE(random_state=42, k_neighbors=5)` inside the imbalanced-learn pipeline;
random forest with balanced class weights; and XGBoost with its
`scale_pos_weight` recomputed from each fold's fitting labels. The CV table
shows a {summaries['default_logistic']['mean_pr_auc'] - summaries['smote_logistic']['mean_pr_auc']:.6f}
mean PR-AUC difference between the top logistic and SMOTE-logistic candidates.

The best of the required tree-ensemble candidates is
**{selected_tree_name}** (mean CV PR-AUC
{summaries[selected_tree_name]['mean_pr_auc']:.6f}; weighted random-forest
mean CV PR-AUC {summaries['weighted_random_forest']['mean_pr_auc']:.6f};
difference {abs(summaries[selected_tree_name]['mean_pr_auc'] - summaries['weighted_random_forest']['mean_pr_auc']):.6f}).
This tree-specific selection is used for SHAP; the overall selected
classifier remains the highest-PR-AUC candidate in the table above.

### Logistic-regression diagnostics

The confusion counts below pool out-of-fold training predictions at threshold
0.50, separately for both logistic models. They are training-only estimates,
not held-out test scores:

{_markdown_table(pd.DataFrame([
    {
        "Model": name,
        "TN": scores["tn"],
        "FP": scores["fp"],
        "FN": scores["fn"],
        "TP": scores["tp"],
        "Precision": scores["precision"],
        "Recall": scores["recall"],
        "F1": scores["f1"],
    }
    for name, scores in logistic_oof_scores.items()
]))}

For default logistic, precision = TP/(TP+FP) =
{logistic_oof_scores['default_logistic']['tp']}/(
{logistic_oof_scores['default_logistic']['tp']}+
{logistic_oof_scores['default_logistic']['fp']}) =
{logistic_oof_scores['default_logistic']['precision']:.6f}; recall =
TP/(TP+FN) =
{logistic_oof_scores['default_logistic']['tp']}/(
{logistic_oof_scores['default_logistic']['tp']}+
{logistic_oof_scores['default_logistic']['fn']}) =
{logistic_oof_scores['default_logistic']['recall']:.6f}; F1 =
2TP/(2TP+FP+FN) = {logistic_oof_scores['default_logistic']['f1']:.6f}.
For weighted logistic, the same hand calculations give precision
{logistic_oof_scores['class_weighted_logistic']['precision']:.6f}, recall
{logistic_oof_scores['class_weighted_logistic']['recall']:.6f}, and F1
{logistic_oof_scores['class_weighted_logistic']['f1']:.6f}. The report's
fold-level means are calculated fold by fold from the corresponding
confusion counts.

Five OOF training examples (probabilities are produced by models that did not
fit on that row):

{_markdown_table(logistic_probability_examples)}

## Gini tree diagnostics

The unpruned Gini tree is compared with cost-complexity-pruned Gini trees.
The pruning candidates are `ccp_alpha={alpha_values}`; the pruned value
`{selected_alpha:g}` is selected by training-only mean 5-fold PR-AUC.
Train/test PR-AUC and the in-sample train-minus-test gap are:

{_markdown_table(tree_summary)}

Hand-computed root Gini: `1 - p^2 - (1-p)^2` with training positive rate
`p={positive_rate:.8f}` gives **{hand_root_gini:.12f}**; the fitted unweighted
unpruned tree root impurity is **{sklearn_root_gini:.12f}**. The equality
assertion passed.

Depth-limited rules from the pruned tree (first three levels):

```text
{tree_rules.rstrip()}
```

## Training-only OOF threshold selection

The selected candidate's five-fold out-of-fold training probabilities were
scored at thresholds 0.05 through 0.95 inclusive in 0.01 increments. Cost per
1,000 orders is `(120 * FN + 15 * FP) * 1000 / number_of_orders`. The minimum
cost was **INR {selected_oof_metrics['cost_inr_per_1000']:.2f} per 1,000** at
threshold **{selected_threshold:.2f}**. If multiple thresholds had equal
minimum cost, the lowest threshold was selected to favor recall, as recorded
in `models/cancel_threshold.json`. The test labels and predictions played no
part in this selection.

{_markdown_table(threshold_comparison)}

## Final held-out test evaluation

The selected pipeline was refit on all {len(y_train)} training rows only
after model and threshold selection. Final held-out test metrics are
ROC-AUC **{test_auc:.6f}**, PR-AUC **{test_ap:.6f}**, accuracy at the
selected threshold **{test_accuracy:.6f}**, precision
**{test_at_threshold['precision']:.6f}**, recall
**{test_at_threshold['recall']:.6f}**, F1 **{test_at_threshold['f1']:.6f}**,
and cost **INR {test_at_threshold['cost_inr_per_1000']:.2f} per 1,000
orders**. These metrics are final test results and were not used for
selection.

Selected-threshold confusion matrix:

{_markdown_table(_confusion_frame(test_at_threshold), index=True)}

Threshold-0.50 confusion matrix:

{_markdown_table(_confusion_frame(test_at_half), index=True)}

Five deterministic held-out test examples (order IDs intentionally omitted):

{_markdown_table(probability_examples)}

## SHAP explanation

The selected tree ensemble, XGBoost, is explained with `shap.TreeExplainer` in raw
margin space. This is a genuine explanation of the fitted XGBoost model, and
its expected value plus feature SHAP values is asserted against the model's
raw output margin for all held-out test rows. The maximum absolute additivity
error is **{shap_max_error:.3g}**; base value is **{shap_base:.6f}**.

Global mean absolute raw-margin SHAP values:

{_markdown_table(shap_importance)}

Highest, near-median, and lowest predicted-risk examples:

{_markdown_table(shap_examples)}

Positive SHAP values increase the model's raw cancellation log-odds relative
to the base value; negative values decrease them. The per-row explanation
uses only features available in the operational feature contract.

## Artifacts and reproducibility

- Model: `models/cancel_pipeline.joblib` ({model_size} bytes, SHA-256
  `{model_hash}`); below the 25 MB limit.
- Threshold: `models/cancel_threshold.json` (training-only OOF selection
  details; no test-derived selection data).
- Experiment log: `experiments/partB_cancel_experiment_log.csv`; includes
  fold-level candidate metrics, exact seed, parameters, and train-data hash.
- Focused tests: `tests/test_cancel_risk.py`.
- Runnable script: `scripts/partB_cancel_risk.py`.
- Reload check: five finite predictions matched pre-save values to `1e-12`.

Limitations: cancellation labels are synthetic, feature timing is not logged,
and class imbalance makes threshold-specific precision/recall sensitive to
small shifts in prevalence. Cost weights are assessment assumptions rather
than calibrated operational costs. Revalidate on temporally representative
production data before using risk scores for customer or courier decisions.
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")

    print(f"Training rows: {len(y_train)}; test rows: {len(y_test)}")
    print(
        f"Cancellation counts train={int(y_train.sum())}/{len(y_train)} "
        f"({y_train.mean():.6%}), test={int(y_test.sum())}/{len(y_test)} "
        f"({y_test.mean():.6%})"
    )
    print(f"Never-cancelled dummy accuracy: train={train_dummy_accuracy:.6f}, test={test_dummy_accuracy:.6f}")
    print(f"No-skill PR-AUC: train={train_no_skill_ap:.6f}, test={test_no_skill_ap:.6f}")
    print(model_summary.to_string(index=False))
    print(f"Selected model: {selected_name}")
    print(
        f"OOF threshold: {selected_threshold:.2f}; cost INR "
        f"{selected_oof_metrics['cost_inr_per_1000']:.2f} per 1,000"
    )
    print(
        f"Test ROC-AUC={test_auc:.6f}; PR-AUC={test_ap:.6f}; "
        f"precision={test_at_threshold['precision']:.6f}; "
        f"recall={test_at_threshold['recall']:.6f}; "
        f"F1={test_at_threshold['f1']:.6f}; "
        f"cost/1000=INR {test_at_threshold['cost_inr_per_1000']:.2f}"
    )
    print(f"Leakage-only logistic test ROC-AUC: {leak_roc_auc:.6f}")
    print(f"SHAP raw-margin max additivity error: {shap_max_error:.3g}")
    print(f"Pipeline reload prediction check: PASS ({len(reload_probabilities)} rows)")
    print(f"Model: {MODEL_PATH.relative_to(ROOT)} ({model_size} bytes)")
    print(f"Threshold: {THRESHOLD_PATH.relative_to(ROOT)}")
    print(f"Experiment log: {EXPERIMENT_PATH.relative_to(ROOT)}")
    print(f"Report: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
