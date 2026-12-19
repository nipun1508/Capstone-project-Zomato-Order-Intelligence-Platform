# Part B — Stage 3: Cancellation Neural Challenger

## Problem, split, and leakage controls

The target remains `cancelled=1`. The original Part A split is unchanged:
9,568 Part A training rows and 2,392 held-out test rows. Stage 3 creates one
stratified 80/20 split of the **Part A training rows** with
`random_state=42`: 7654 fitting rows and
1914 validation rows. The Part A test rows are untouched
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
`input -> Linear(39,64) -> BatchNorm1d(64) -> ReLU ->
Linear(64,32) -> BatchNorm1d(32) -> ReLU -> Linear(32,1)`.

The PyTorch formula parameter count is **4865**:
linear weights/biases plus BatchNorm gamma/beta tensors. The tensor count
is **4865**, so the formula/tensor assertion passed.
Hidden linear weights use He/Kaiming normal initialization. Adam is configured
at learning rate `1e-3`. Weighted binary cross-entropy uses
`pos_weight=14.277445` for
`negatives/positives=7153/501`. Batch size is 256;
each epoch shuffles fitting batches with a deterministic seed
`RANDOM_STATE + epoch`.

The five batch operations are implemented in order: forward pass, weighted
BCE calculation, optimizer zero-grad, backward/gradient calculation, and
optimizer step. Evaluation uses `torch.no_grad()`. Learning rate uses
`ReduceLROnPlateau(mode=max, factor=0.5, patience=2, min_lr=1e-6)`.
Validation PR-AUC is the early-stopping score, with patience 8 and maximum
60 epochs.

Per-epoch training log:

| epoch | train_loss | validation_loss | validation_pr_auc | learning_rate |
| --- | --- | --- | --- | --- |
| 1 | 1.410006 | 1.248619 | 0.132689 | 0.001000 |
| 2 | 1.202484 | 1.136243 | 0.198805 | 0.001000 |
| 3 | 1.122794 | 1.099790 | 0.223450 | 0.001000 |
| 4 | 1.082056 | 1.078410 | 0.231813 | 0.001000 |
| 5 | 1.048899 | 1.064935 | 0.237723 | 0.001000 |
| 6 | 1.019670 | 1.052936 | 0.247613 | 0.001000 |
| 7 | 0.996328 | 1.052720 | 0.255827 | 0.001000 |
| 8 | 0.972736 | 1.046918 | 0.265145 | 0.001000 |
| 9 | 0.957641 | 1.043367 | 0.272683 | 0.001000 |
| 10 | 0.933020 | 1.046633 | 0.275280 | 0.001000 |
| 11 | 0.914241 | 1.055690 | 0.276284 | 0.001000 |
| 12 | 0.900909 | 1.063562 | 0.269008 | 0.001000 |
| 13 | 0.881506 | 1.070360 | 0.276553 | 0.001000 |
| 14 | 0.866954 | 1.078353 | 0.266036 | 0.001000 |
| 15 | 0.849788 | 1.080501 | 0.274516 | 0.001000 |
| 16 | 0.836127 | 1.093740 | 0.268953 | 0.001000 |
| 17 | 0.821364 | 1.100955 | 0.270486 | 0.000500 |
| 18 | 0.810153 | 1.104781 | 0.266069 | 0.000500 |
| 19 | 0.797063 | 1.109520 | 0.268215 | 0.000500 |
| 20 | 0.788072 | 1.111434 | 0.267175 | 0.000250 |
| 21 | 0.780391 | 1.119138 | 0.261030 | 0.000250 |

The best validation PR-AUC was **0.276553** at epoch
**13**. Training stopped at epoch **21** after the
patience or maximum epoch limit. The model state corresponding to the best
validation PR-AUC was restored before saving.

## Reload and validation-logit assertion

`cancel_mlp.pt` was reloaded on CPU and validation logits were recomputed.
Maximum absolute saved-versus-reloaded validation-logit difference was
**0**, within `1e-6`. The saved checkpoint
contains the model state, input dimension, architecture metadata, optimizer
settings, random seed, best epoch, validation logits, and training hash.

## Held-out test comparison

The Stage 2 threshold `0.10` is reused unchanged. It was
selected earlier using Stage 2 training OOF probabilities and is not tuned on
test data. Stage 2's logistic pipeline and the neural MLP receive the same
held-out test orders.

| Model | threshold | pr_auc | precision | recall | f1 | cost_inr_per_1000 | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stage 2 logistic | 0.100000 | 0.340691 | 0.210046 | 0.585987 | 0.309244 | 5430.602007 | 1889 | 346 | 65 | 92 |
| Stage 3 neural MLP | 0.100000 | 0.289414 | 0.076771 | 0.987261 | 0.142463 | 11789.297659 | 371 | 1864 | 2 | 155 |

Selected-threshold test confusion:

| Model | TN | FP | FN | TP | F1 |
|---|---:|---:|---:|---:|---:|
| Stage 2 logistic | 1889 | 346 | 65 | 92 | 0.309244 |
| Stage 3 MLP | 371 | 1864 | 2 | 155 | 0.142463 |

## Serving recommendation

Use the Stage 2 logistic model for serving if this proof repository requires a transparent, lower-complexity decision. At threshold 0.10, logistic recall is 0.5860 and precision 0.2100, while MLP recall is 0.9873 and precision 0.0768. Logistic cost is INR 5430.60 and MLP cost is INR 11789.30 per 1,000 held-out orders. The MLP is less interpretable than the SHAP-explainable Stage 2 model and adds deployment/preprocessing dependencies. Use logistic for routine cancellation screening; revisit the MLP only after temporal validation confirms its PR-AUC and cost gain.

## Reproducibility artifacts

- Model: `models/cancel_mlp.pt`
- Preprocessing and restaurant frequencies:
  `models/cancel_mlp_preprocessing.joblib`
- Per-epoch training log:
  `experiments/partB_cancel_neural_epoch_log.csv`
- Focused tests: `tests/test_cancel_mlp.py`
- Runnable script: `scripts/partB_cancel_neural.py`
- Torch/NumPy training randomness: seed 42; CPU-only execution;
  deterministic cuDNN settings.

Limitations: the synthetic dataset may not represent production temporal
drift, and a single neural validation split can overstate model stability.
Revalidate the MLP on temporally representative data before deployment.
