# Part B — Stage 2: Cancellation Risk

## Scope, target, and data split

This is a binary classification task. `cancelled=1` is the rare positive class.
The existing Part A split is unchanged: 9568 training rows and
2392 held-out test rows. The model-input source is `data/train.csv`
and `data/test.csv`, not the already-imputed copies: each CV fold learns its
own restaurant counts, imputation, scaling, one-hot categories, and (where
used) resampling from that fold's fitting rows.

| Split | Rows | Not cancelled | Cancelled | Positive share | Never-cancelled accuracy | No-skill PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Train | 9568 | 8942 | 626 | 0.065426 | 0.934574 | 0.065426 |
| Test | 2392 | 2235 | 157 | 0.065635 | 0.934365 | 0.065635 |

Accuracy is a weak headline because predicting every order as not cancelled
already achieves 93.44% test accuracy while detecting no
cancellations. ROC-AUC measures ranking across false-positive rates but can
look favorable when negatives dominate; PR-AUC focuses on positive-class
precision and recall. The no-skill PR-AUC reference is the cancellation share
(0.0654 train, 0.0656 test).

## Leakage controls and prediction-time feature contract

`data/generate_data.py` constructs cancellations using order-time inputs:
distance, rider load, adverse weather, cash-on-delivery, basket value, and
promotion. The estimator receives the shared `build_features` output: order
hour/peak/cyclic features, order-time numeric and categorical fields, and
restaurant attributes. `order_id` and `customer_id` are excluded identifiers.
`delivery_time_min` and `refund_issued` are rejected by the feature builder and
excluded from every operational classifier. Restaurant frequency counts are
computed from each fitting partition only and passed to the shared
`build_features` function through
`FunctionTransformer(build_features, kw_args={"freq_counts": ...})`. Each CV
fold receives counts from that fold's fit rows; the saved pipeline embeds
counts from all Part A training rows. The existing fitted estimator and
preprocessor were retained when correcting the saved pipeline wrapper; no
classifier retraining was performed, and predictions on all 2,392 held-out
test rows remained identical.

The leakage-only logistic regression intentionally uses
`refund_issued` and `delivery_time_min`, is trained on training rows, and is
reported only as a diagnostic. Its held-out test ROC-AUC is
**0.997499**. It is not saved or considered for model selection.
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

| Model | Mean precision | Mean recall | Mean F1 | Mean PR-AUC | PR-AUC SD | Mean ROC-AUC | OOF TN | OOF FP | OOF FN | OOF TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default_logistic | 0.456443 | 0.046298 | 0.083873 | 0.262579 | 0.033457 | 0.779762 | 8906 | 36 | 597 | 29 |
| smote_logistic | 0.155549 | 0.678984 | 0.253045 | 0.251967 | 0.027158 | 0.775401 | 6638 | 2304 | 201 | 425 |
| class_weighted_logistic | 0.153520 | 0.678959 | 0.250337 | 0.249500 | 0.029843 | 0.777107 | 6601 | 2341 | 201 | 425 |
| xgboost_scale_pos_weight | 0.186798 | 0.548076 | 0.278480 | 0.242274 | 0.022831 | 0.766211 | 7452 | 1490 | 283 | 343 |
| weighted_random_forest | 0.348853 | 0.193346 | 0.247254 | 0.240320 | 0.020890 | 0.762603 | 8713 | 229 | 505 | 121 |

Selected candidate: **default_logistic**, chosen by the largest mean CV
PR-AUC (0.262579). For context, the
fold PR-AUC values and their standard deviation are recorded in
`experiments/partB_cancel_experiment_log.csv`; candidate parameter settings
and the training-data SHA-256 are recorded there as well.

The candidate designs are: unweighted logistic regression; logistic
regression with `class_weight="balanced"`; logistic regression with
`SMOTE(random_state=42, k_neighbors=5)` inside the imbalanced-learn pipeline;
random forest with balanced class weights; and XGBoost with its
`scale_pos_weight` recomputed from each fold's fitting labels. The CV table
shows a 0.010612
mean PR-AUC difference between the top logistic and SMOTE-logistic candidates.

The best of the required tree-ensemble candidates is
**xgboost_scale_pos_weight** (mean CV PR-AUC
0.242274; weighted random-forest
mean CV PR-AUC 0.240320;
difference 0.001955).
This tree-specific selection is used for SHAP; the overall selected
classifier remains the highest-PR-AUC candidate in the table above.

### Logistic-regression diagnostics

The confusion counts below pool out-of-fold training predictions at threshold
0.50, separately for both logistic models. They are training-only estimates,
not held-out test scores:

| Model | TN | FP | FN | TP | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| default_logistic | 8906 | 36 | 597 | 29 | 0.446154 | 0.046326 | 0.083936 |
| class_weighted_logistic | 6601 | 2341 | 201 | 425 | 0.153651 | 0.678914 | 0.250590 |

For default logistic, precision = TP/(TP+FP) =
29/(
29+
36) =
0.446154; recall =
TP/(TP+FN) =
29/(
29+
597) =
0.046326; F1 =
2TP/(2TP+FP+FN) = 0.083936.
For weighted logistic, the same hand calculations give precision
0.153651, recall
0.678914, and F1
0.250590. The report's
fold-level means are calculated fold by fold from the corresponding
confusion counts.

Five OOF training examples (probabilities are produced by models that did not
fit on that row):

| training example | actual_cancelled | default logistic OOF probability | weighted logistic OOF probability |
| --- | --- | --- | --- |
| OOF class-0 example 1 | 0 | 0.039202 | 0.402139 |
| OOF class-0 example 2 | 0 | 0.012325 | 0.153768 |
| OOF class-1 example 3 | 1 | 0.023941 | 0.248743 |
| OOF class-1 example 4 | 1 | 0.022319 | 0.211092 |
| OOF class-1 example 5 | 1 | 0.101941 | 0.576663 |

## Gini tree diagnostics

The unpruned Gini tree is compared with cost-complexity-pruned Gini trees.
The pruning candidates are `ccp_alpha=[0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03]`; the pruned value
`0.0003` is selected by training-only mean 5-fold PR-AUC.
Train/test PR-AUC and the in-sample train-minus-test gap are:

| Tree | ccp_alpha | Mean CV PR-AUC | Fold PR-AUC SD | Train PR-AUC | Test PR-AUC | Train-test gap |
| --- | --- | --- | --- | --- | --- | --- |
| Unpruned Gini | 0.000000 | 0.083106 | 0.005670 | 1.000000 | 0.074432 | 0.925568 |
| Pruned Gini | 0.000300 | 0.155636 | 0.010448 | 0.351889 | 0.170334 | 0.181554 |

Hand-computed root Gini: `1 - p^2 - (1-p)^2` with training positive rate
`p=0.06542642` gives **0.122291609574**; the fitted unweighted
unpruned tree root impurity is **0.122291609574**. The equality
assertion passed.

Depth-limited rules from the pruned tree (first three levels):

```text
|--- numeric__distance_km <= 1.52
|   |--- categorical__payment_mode_cod <= 0.50
|   |   |--- numeric__order_value_inr <= 0.02
|   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  0.02
|   |   |   |--- numeric__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rider_load >  1.07
|   |   |   |   |--- truncated branch of depth 4
|   |--- categorical__payment_mode_cod >  0.50
|   |   |--- numeric__rider_load <= 1.78
|   |   |   |--- numeric__order_value_inr <= 0.05
|   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- numeric__order_value_inr >  0.05
|   |   |   |   |--- truncated branch of depth 5
|   |   |--- numeric__rider_load >  1.78
|   |   |   |--- numeric__prep_time_min <= -1.15
|   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- numeric__prep_time_min >  -1.15
|   |   |   |   |--- truncated branch of depth 6
|--- numeric__distance_km >  1.52
|   |--- numeric__rider_load <= 0.36
|   |   |--- categorical__payment_mode_cod <= 0.50
|   |   |   |--- numeric__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.00
|   |   |   |   |--- truncated branch of depth 2
|   |   |--- categorical__payment_mode_cod >  0.50
|   |   |   |--- numeric__restaurant_frequency <= -1.10
|   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- numeric__restaurant_frequency >  -1.10
|   |   |   |   |--- class: 0
|   |--- numeric__rider_load >  0.36
|   |   |--- categorical__weather_heavy_rain <= 0.50
|   |   |   |--- numeric__order_value_inr <= -0.27
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.27
|   |   |   |   |--- truncated branch of depth 10
|   |   |--- categorical__weather_heavy_rain >  0.50
|   |   |   |--- numeric__restaurant_rating <= -0.66
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__restaurant_rating >  -0.66
|   |   |   |   |--- truncated branch of depth 2
```

## Training-only OOF threshold selection

The selected candidate's five-fold out-of-fold training probabilities were
scored at thresholds 0.05 through 0.95 inclusive in 0.01 increments. Cost per
1,000 orders is `(120 * FN + 15 * FP) * 1000 / number_of_orders`. The minimum
cost was **INR 5651.65 per 1,000** at
threshold **0.10**. If multiple thresholds had equal
minimum cost, the lowest threshold was selected to favor recall, as recorded
in `models/cancel_threshold.json`. The test labels and predictions played no
part in this selection.

| Evaluation | threshold | precision | recall | f1 | cost_inr_per_1000 | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Training OOF, selected threshold | 0.100000 | 0.200343 | 0.559105 | 0.294985 | 5651.651338 | 7545 | 1397 | 276 | 350 |
| Held-out test, selected threshold | 0.100000 | 0.210046 | 0.585987 | 0.309244 | 5430.602007 | 1889 | 346 | 65 | 92 |
| Held-out test, threshold 0.50 | 0.500000 | 0.700000 | 0.089172 | 0.158192 | 7211.538462 | 2229 | 6 | 143 | 14 |

## Final held-out test evaluation

The selected pipeline was refit on all 9568 training rows only
after model and threshold selection. Final held-out test metrics are
ROC-AUC **0.805942**, PR-AUC **0.340691**, accuracy at the
selected threshold **0.828177**, precision
**0.210046**, recall
**0.585987**, F1 **0.309244**,
and cost **INR 5430.60 per 1,000
orders**. These metrics are final test results and were not used for
selection.

Selected-threshold confusion matrix:

| index | Predicted 0 | Predicted 1 |
| --- | --- | --- |
| Actual 0 | 1889 | 346 |
| Actual 1 | 65 | 92 |

Threshold-0.50 confusion matrix:

| index | Predicted 0 | Predicted 1 |
| --- | --- | --- |
| Actual 0 | 2229 | 6 |
| Actual 1 | 143 | 14 |

Five deterministic held-out test examples (order IDs intentionally omitted):

| example | actual_cancelled | predicted_probability |
| --- | --- | --- |
| class-0 example 1 | 0 | 0.020013 |
| class-0 example 2 | 0 | 0.188998 |
| class-1 example 3 | 1 | 0.540161 |
| class-1 example 4 | 1 | 0.355395 |
| class-1 example 5 | 1 | 0.232625 |

## SHAP explanation

The selected tree ensemble, XGBoost, is explained with `shap.TreeExplainer` in raw
margin space. This is a genuine explanation of the fitted XGBoost model, and
its expected value plus feature SHAP values is asserted against the model's
raw output margin for all held-out test rows. The maximum absolute additivity
error is **3.1e-06**; base value is **0.073872**.

Global mean absolute raw-margin SHAP values:

| feature | mean_abs_shap_raw_margin |
| --- | --- |
| numeric__rider_load | 0.501042 |
| numeric__distance_km | 0.468476 |
| numeric__order_value_inr | 0.466518 |
| categorical__payment_mode_cod | 0.412917 |
| numeric__promo_used | 0.269737 |

Highest, near-median, and lowest predicted-risk examples:

| example | test_row_position | actual_cancelled | predicted_probability | raw_margin | base_value | additivity_error | feature_1 | shap_1 | feature_2 | shap_2 | feature_3 | shap_3 | plain_language_interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| highest predicted | 2138 | 1 | 0.951454 | 2.975478 | 0.073872 | 0.000000 | numeric__distance_km | 0.982168 | categorical__payment_mode_cod | 0.660317 | numeric__rider_load | 0.492978 | Raised risk relative to baseline: distance km (+0.982), payment mode cod (+0.660), rider load (+0.493) |
| near median predicted | 627 | 0 | 0.228880 | -1.214647 | 0.073872 | 0.000000 | numeric__rider_load | 0.868650 | numeric__distance_km | -0.562035 | numeric__promo_used | -0.412119 | Raised risk relative to baseline: rider load (+0.869); Lowered risk relative to baseline: distance km (-0.562), promo used (-0.412) |
| lowest predicted | 1940 | 0 | 0.005724 | -5.157280 | 0.073872 | 0.000000 | numeric__restaurant_rating | -1.080027 | numeric__promo_used | -0.803799 | numeric__distance_km | -0.765511 | Lowered risk relative to baseline: restaurant rating (-1.080), promo used (-0.804), distance km (-0.766) |

Positive SHAP values increase the model's raw cancellation log-odds relative
to the base value; negative values decrease them. The per-row explanation
uses only features available in the operational feature contract.

## Artifacts and reproducibility

- Model: `models/cancel_pipeline.joblib` (3600 bytes, SHA-256
  `09264256f6c7bcdc1cf24ce686452d3780994449ea1edbb2b56184e67cd8b2a3`); below the 25 MB limit.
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
