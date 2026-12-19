"""Train and evaluate the Part B Stage 3 cancellation neural challenger."""

from __future__ import annotations

import copy
import hashlib
import json
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cancellation import prepare_cancellation_data  # noqa: E402
from src.neural_cancellation import (  # noqa: E402
    CancellationMLP,
    make_neural_preprocessor,
)

RANDOM_STATE = 42
MAX_EPOCHS = 60
PATIENCE = 8
BATCH_SIZE = 256
TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"
STAGE2_MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
STAGE2_THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
MLP_PATH = ROOT / "models" / "cancel_mlp.pt"
PREPROCESSOR_PATH = ROOT / "models" / "cancel_mlp_preprocessing.joblib"
EPOCH_LOG_PATH = ROOT / "experiments" / "partB_cancel_neural_epoch_log.csv"
REPORT_PATH = ROOT / "reports" / "partB_neural_challenger.md"


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate_probability(
    y_true: np.ndarray, probability: np.ndarray, threshold: float
) -> dict[str, float | int]:
    predicted = (probability >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    cost = (120.0 * fn + 15.0 * fp) * 1000.0 / len(y_true)
    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "cost_inr_per_1000": float(cost),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def logits_to_numpy(model: CancellationMLP, matrix: np.ndarray) -> np.ndarray:
    model.eval()
    tensor = torch.tensor(matrix, dtype=torch.float32)
    with torch.no_grad():
        logits = model(tensor).cpu().numpy().astype(np.float64)
    return logits


def markdown_table(frame: pd.DataFrame) -> str:
    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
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


def main() -> None:
    set_reproducible_seed(RANDOM_STATE)
    torch.set_num_threads(1)

    train_frame = pd.read_csv(TRAIN_PATH)
    test_frame = pd.read_csv(TEST_PATH)
    if len(train_frame) != 9568 or len(test_frame) != 2392:
        raise AssertionError("The original Part A split row counts changed.")
    train_hash = hashlib.sha256(TRAIN_PATH.read_bytes()).hexdigest()

    raw_train, y_full = prepare_cancellation_data(train_frame)
    raw_test, y_test = prepare_cancellation_data(test_frame)
    if set(y_full.unique()) != {0, 1} or set(y_test.unique()) != {0, 1}:
        raise AssertionError("Cancellation target must contain both classes in train and test.")

    # The Stage 3 internal split is distinct from the Stage 1/Stage 2 held-out test.
    fit_indices, validation_indices = train_test_split(
        np.arange(len(raw_train)),
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_full,
        shuffle=True,
    )
    fit_raw = raw_train.iloc[fit_indices].reset_index(drop=True)
    validation_raw = raw_train.iloc[validation_indices].reset_index(drop=True)
    y_fit = y_full.iloc[fit_indices].reset_index(drop=True).to_numpy(dtype=np.int64)
    y_validation = y_full.iloc[validation_indices].reset_index(drop=True).to_numpy(dtype=np.int64)

    feature_builder, preprocessor = make_neural_preprocessor()
    feature_builder.fit(fit_raw)
    fit_engineered = feature_builder.transform(fit_raw)
    validation_engineered = feature_builder.transform(validation_raw)
    test_engineered = feature_builder.transform(raw_test)

    fit_matrix = preprocessor.fit_transform(fit_engineered)
    validation_matrix = preprocessor.transform(validation_engineered)
    test_matrix = preprocessor.transform(test_engineered)
    if hasattr(fit_matrix, "toarray"):
        fit_matrix = fit_matrix.toarray()
        validation_matrix = validation_matrix.toarray()
        test_matrix = test_matrix.toarray()
    fit_matrix = np.asarray(fit_matrix, dtype=np.float32)
    validation_matrix = np.asarray(validation_matrix, dtype=np.float32)
    test_matrix = np.asarray(test_matrix, dtype=np.float32)
    if fit_matrix.shape[1] < 2 or np.isnan(fit_matrix).any():
        raise AssertionError("Neural preprocessing produced an invalid feature matrix.")

    model = CancellationMLP(fit_matrix.shape[1])
    if model.parameter_count_by_formula() != model.parameter_count_tensor():
        raise AssertionError("Tensor parameter count differs from formula.")
    model.train()
    negative_count = int((y_fit == 0).sum())
    positive_count = int((y_fit == 1).sum())
    pos_weight = torch.tensor([negative_count / positive_count], dtype=torch.float32)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6
    )

    fit_tensor = torch.tensor(fit_matrix, dtype=torch.float32)
    fit_label_tensor = torch.tensor(y_fit, dtype=torch.float32)
    validation_tensor = torch.tensor(validation_matrix, dtype=torch.float32)
    epoch_rows: list[dict[str, float | int]] = []
    best_pr_auc = -np.inf
    best_epoch = 0
    epochs_without_improvement = 0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        generator = torch.Generator().manual_seed(RANDOM_STATE + epoch)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(fit_tensor, fit_label_tensor),
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=generator,
        )
        batch_losses: list[float] = []
        for batch_features, batch_labels in loader:
            # 1. Forward pass.
            logits = model(batch_features)
            # 2. Weighted binary cross-entropy.
            loss = criterion(logits, batch_labels)
            # 3. Clear existing gradients.
            optimizer.zero_grad()
            # 4. Backward pass.
            loss.backward()
            # 5. Optimizer update.
            optimizer.step()
            batch_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            validation_logits = model(validation_tensor)
            validation_loss = float(
                criterion(validation_logits, torch.tensor(y_validation, dtype=torch.float32)).item()
            )
            validation_probability = torch.sigmoid(validation_logits).cpu().numpy()
        validation_pr_auc = float(
            average_precision_score(y_validation, validation_probability)
        )
        learning_rate = float(optimizer.param_groups[0]["lr"])
        epoch_rows.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(batch_losses)),
                "validation_loss": validation_loss,
                "validation_pr_auc": validation_pr_auc,
                "learning_rate": learning_rate,
            }
        )
        scheduler.step(validation_pr_auc)
        if validation_pr_auc > best_pr_auc:
            best_pr_auc = validation_pr_auc
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= PATIENCE:
            break

    model.load_state_dict(best_state)
    model.eval()
    validation_logits = logits_to_numpy(model, validation_matrix)
    validation_probability = 1.0 / (1.0 + np.exp(-validation_logits))

    MLP_PATH.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": copy.deepcopy(model.state_dict()),
        "input_features": int(fit_matrix.shape[1]),
        "architecture": [fit_matrix.shape[1], 64, 32, 1],
        "batch_norm": True,
        "activation": "ReLU",
        "initialization": "He/Kaiming",
        "random_state": RANDOM_STATE,
        "best_epoch": best_epoch,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "batch_size": BATCH_SIZE,
        "optimizer": "Adam",
        "learning_rate": 1e-3,
        "weighted_bce_pos_weight": float(pos_weight.item()),
        "validation_logits": validation_logits.tolist(),
        "validation_rows": int(len(validation_indices)),
        "validation_positive_count": int(y_validation.sum()),
        "training_data_sha256": train_hash,
        "train_fit_rows": int(len(fit_indices)),
        "torch_version": torch.__version__,
    }
    torch.save(checkpoint, MLP_PATH)
    joblib.dump(
        {
            "feature_builder": feature_builder,
            "preprocessor": preprocessor,
            "input_features": int(fit_matrix.shape[1]),
        },
        PREPROCESSOR_PATH,
    )
    pd.DataFrame(epoch_rows).to_csv(EPOCH_LOG_PATH, index=False)

    # Reload and assert validation logits within the assessment tolerance.
    reloaded_checkpoint = torch.load(MLP_PATH, map_location="cpu", weights_only=False)
    reloaded_model = CancellationMLP(int(reloaded_checkpoint["input_features"]))
    reloaded_model.load_state_dict(reloaded_checkpoint["model_state_dict"])
    reloaded_model.eval()
    replay_logits = logits_to_numpy(reloaded_model, validation_matrix)
    saved_validation_logits = np.asarray(
        reloaded_checkpoint["validation_logits"], dtype=np.float64
    )
    max_validation_logit_difference = float(
        np.max(np.abs(saved_validation_logits - replay_logits))
    )
    if max_validation_logit_difference > 1e-6:
        raise AssertionError(
            f"Reloaded validation logits differ by {max_validation_logit_difference:.3g}"
        )

    test_logits = logits_to_numpy(reloaded_model, test_matrix)
    mlp_test_probability = 1.0 / (1.0 + np.exp(-test_logits))
    stage2_threshold = json.loads(
        STAGE2_THRESHOLD_PATH.read_text(encoding="utf-8")
    )["threshold"]
    mlp_test_metrics = evaluate_probability(
        y_test.to_numpy(dtype=np.int64),
        mlp_test_probability,
        stage2_threshold,
    )

    stage2_model = joblib.load(STAGE2_MODEL_PATH)
    stage2_probability = stage2_model.predict_proba(raw_test)[:, 1]
    stage2_test_metrics = evaluate_probability(
        y_test.to_numpy(dtype=np.int64),
        stage2_probability,
        stage2_threshold,
    )

    if not np.isfinite(mlp_test_probability).all():
        raise AssertionError("MLP produced non-finite test probabilities.")
    reloaded_preprocessing = joblib.load(PREPROCESSOR_PATH)
    reload_test_engineered = reloaded_preprocessing["feature_builder"].transform(raw_test)
    reload_test_matrix = reloaded_preprocessing["preprocessor"].transform(
        reload_test_engineered
    )
    if hasattr(reload_test_matrix, "toarray"):
        reload_test_matrix = reload_test_matrix.toarray()
    reload_logits = logits_to_numpy(reloaded_model, np.asarray(reload_test_matrix, dtype=np.float32))
    reload_probability = 1.0 / (1.0 + np.exp(-reload_logits))
    if not np.allclose(reload_probability[:5], mlp_test_probability[:5], atol=1e-7, rtol=0.0):
        raise AssertionError("Reloaded MLP/preprocessing predictions changed.")

    epoch_frame = pd.DataFrame(epoch_rows)
    stop_epoch = int(epoch_frame["epoch"].iloc[-1])
    comparison = pd.DataFrame(
        [
            {"Model": "Stage 2 logistic", **stage2_test_metrics},
            {"Model": "Stage 3 neural MLP", **mlp_test_metrics},
        ]
    )

    stage2_recall = stage2_test_metrics["recall"]
    stage2_precision = stage2_test_metrics["precision"]
    mlp_recall = mlp_test_metrics["recall"]
    mlp_precision = mlp_test_metrics["precision"]
    stage2_cost = stage2_test_metrics["cost_inr_per_1000"]
    mlp_cost = mlp_test_metrics["cost_inr_per_1000"]
    serving_choice = (
        "Use the Stage 2 logistic model for serving if this proof repository "
        "requires a transparent, lower-complexity decision."
    )
    if mlp_test_metrics["pr_auc"] > stage2_test_metrics["pr_auc"]:
        serving_choice = (
            "Consider the neural MLP only if the PR-AUC improvement is sufficient "
            "to justify lost transparency and added serving risk."
        )

    recommendation = (
        f"{serving_choice} At threshold {stage2_threshold:.2f}, logistic recall "
        f"is {stage2_recall:.4f} and precision {stage2_precision:.4f}, while MLP "
        f"recall is {mlp_recall:.4f} and precision {mlp_precision:.4f}. "
        f"Logistic cost is INR {stage2_cost:.2f} and MLP cost is INR "
        f"{mlp_cost:.2f} per 1,000 held-out orders. The MLP is less "
        "interpretable than the SHAP-explainable Stage 2 model and adds "
        "deployment/preprocessing dependencies. Use logistic for routine "
        "cancellation screening; revisit the MLP only after temporal validation "
        "confirms its PR-AUC and cost gain."
    )
    word_count = len(recommendation.replace("/", " ").split())
    if word_count > 150:
        raise AssertionError(f"Serving recommendation is {word_count} words; limit is 150.")

    report = f"""# Part B — Stage 3: Cancellation Neural Challenger

## Problem, split, and leakage controls

The target remains `cancelled=1`. The original Part A split is unchanged:
9,568 Part A training rows and 2,392 held-out test rows. Stage 3 creates one
stratified 80/20 split of the **Part A training rows** with
`random_state=42`: {len(fit_indices)} fitting rows and
{len(validation_indices)} validation rows. The Part A test rows are untouched
until the final logistic-versus-MLP test comparison.

The MLP receives the same order-time feature contract used by Stage 2:
`items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`,
`promo_used`, restaurant frequency/rating/average prep/price/cuisine, hour,
cyclic hour, peak-period, distance-weather interaction, distance band, city,
weather, and payment mode. `order_id`, `customer_id`, `delivery_time_min`,
`refund_issued`, and `cancelled` are excluded; the target is supplied only
as labels. The leakage guard rejects `delivery_time_min` and `refund_issued`.

Restaurant frequencies are learned from the Stage 3 fitting partition only.
Numeric median imputation, standard scaling, categorical most-frequent
imputation, and one-hot encoding are fitted only on those 7,654 fitting rows,
then applied to validation and test matrices. The test split was not used for
preprocessing, early stopping, thresholding, or model selection.

## Architecture and training

The network has two hidden layers:
`input -> Linear({fit_matrix.shape[1]},64) -> BatchNorm1d(64) -> ReLU ->
Linear(64,32) -> BatchNorm1d(32) -> ReLU -> Linear(32,1)`.

The PyTorch formula parameter count is **{model.parameter_count_by_formula()}**:
linear weights/biases plus BatchNorm gamma/beta tensors. The tensor count
is **{model.parameter_count_tensor()}**, so the formula/tensor assertion passed.
Hidden linear weights use He/Kaiming normal initialization. Adam is configured
at learning rate `1e-3`. Weighted binary cross-entropy uses
`pos_weight={float(pos_weight.item()):.6f}` for
`negatives/positives={negative_count}/{positive_count}`. Batch size is 256;
each epoch shuffles fitting batches with a deterministic seed
`RANDOM_STATE + epoch`.

The five batch operations are implemented in order: forward pass, weighted
BCE calculation, optimizer zero-grad, backward/gradient calculation, and
optimizer step. Evaluation uses `torch.no_grad()`. Learning rate uses
`ReduceLROnPlateau(mode=max, factor=0.5, patience=2, min_lr=1e-6)`.
Validation PR-AUC is the early-stopping score, with patience 8 and maximum
60 epochs.

Per-epoch training log:

{markdown_table(epoch_frame)}

The best validation PR-AUC was **{best_pr_auc:.6f}** at epoch
**{best_epoch}**. Training stopped at epoch **{stop_epoch}** after the
patience or maximum epoch limit. The model state corresponding to the best
validation PR-AUC was restored before saving.

## Reload and validation-logit assertion

`cancel_mlp.pt` was reloaded on CPU and validation logits were recomputed.
Maximum absolute saved-versus-reloaded validation-logit difference was
**{max_validation_logit_difference:.3g}**, within `1e-6`. The saved checkpoint
contains the model state, input dimension, architecture metadata, optimizer
settings, random seed, best epoch, validation logits, and training hash.

## Held-out test comparison

The Stage 2 threshold `{stage2_threshold:.2f}` is reused unchanged. It was
selected earlier using Stage 2 training OOF probabilities and is not tuned on
test data. Stage 2's logistic pipeline and the neural MLP receive the same
held-out test orders.

{markdown_table(comparison)}

Selected-threshold test confusion:

| Model | TN | FP | FN | TP | F1 |
|---|---:|---:|---:|---:|---:|
| Stage 2 logistic | {stage2_test_metrics['tn']} | {stage2_test_metrics['fp']} | {stage2_test_metrics['fn']} | {stage2_test_metrics['tp']} | {stage2_test_metrics['f1']:.6f} |
| Stage 3 MLP | {mlp_test_metrics['tn']} | {mlp_test_metrics['fp']} | {mlp_test_metrics['fn']} | {mlp_test_metrics['tp']} | {mlp_test_metrics['f1']:.6f} |

## Serving recommendation

{recommendation}

## Reproducibility artifacts

- Model: `models/cancel_mlp.pt`
- Preprocessing and restaurant frequencies:
  `models/cancel_mlp_preprocessing.joblib`
- Per-epoch training log:
  `experiments/partB_cancel_neural_epoch_log.csv`
- Focused tests: `tests/test_cancel_mlp.py`
- Runnable script: `scripts/partB_cancel_neural.py`
- Torch/NumPy training randomness: seed {RANDOM_STATE}; CPU-only execution;
  deterministic cuDNN settings.

Limitations: the synthetic dataset may not represent production temporal
drift, and a single neural validation split can overstate model stability.
Revalidate the MLP on temporally representative data before deployment.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")

    print(f"Stage 3 fit/validation/test rows: {len(fit_indices)}/{len(validation_indices)}/{len(test_frame)}")
    print(f"Input features: {fit_matrix.shape[1]}; parameter formula/tensor: {model.parameter_count_by_formula()}/{model.parameter_count_tensor()}")
    print(f"Best validation PR-AUC: {best_pr_auc:.6f} at epoch {best_epoch}; stop epoch: {stop_epoch}")
    print(f"Reloaded validation max logit difference: {max_validation_logit_difference:.3g}")
    print(comparison.to_string(index=False))
    print(f"MLP test cost per 1000: INR {mlp_test_metrics['cost_inr_per_1000']:.2f}")
    print(f"Stage 2 test cost per 1000: INR {stage2_test_metrics['cost_inr_per_1000']:.2f}")
    print(f"Serving recommendation words: {word_count}")
    print(f"Model: {MLP_PATH.relative_to(ROOT)}")
    print(f"Preprocessing: {PREPROCESSOR_PATH.relative_to(ROOT)}")
    print(f"Epoch log: {EPOCH_LOG_PATH.relative_to(ROOT)}")
    print(f"Report: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
