# Part B — Stage 1: Delivery-Time (ETA) Regression

## Problem, split, and leakage controls

The business goal is to show a delivery-time estimate customers can rely on.
This is a supervised regression task with `delivery_time_min` as its target.
RMSE (minutes) is the primary success metric; the acceptance target is at least
a 30% reduction against the training-mean baseline. The baseline predicts the
Part A training-set target mean for every order.

The original Part A split was used without modification: 9568 training
orders and 2392 held-out test orders. A single internal 80/20 split of
the Part A training rows (seed 42) produced 7654 fitting rows and
1914 ETA validation rows; all model validation, random
forest comparison, and XGBoost early stopping use this same validation split.
No test values were used for feature selection, tuning, or model selection.

| Dataset | Rows | Columns | SHA-256 |
| --- | --- | --- | --- |
| Part A train.csv | 9568 | 17 | 6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411 |
| Part A test.csv | 2392 | 17 | 7efa4fba692c32f4277c14718c4eb686a9bb0ebaa07d390e413f9f4f007cdaed |

The restaurant frequency dictionary was computed once from all Part A
training rows with `train["restaurant_id"].value_counts().to_dict()`. This
feature uses no target; the assessment permits it to be computed on the full
training set. It is embedded in the saved pipeline, and unseen restaurant IDs
map to zero. Imputation values, scaling parameters, and one-hot categories
are fitted only inside each training fold/fit partition.

### Feature engineering

`src/features.py::build_features(df, freq_counts)` is the first step of every
ETA pipeline through `FunctionTransformer(build_features,
kw_args={"freq_counts": freq_counts})`. It joins restaurant cuisine, rating,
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

Model input columns after feature engineering: `items, order_value_inr, distance_km, prep_time_min, rider_load, promo_used, restaurant_frequency, hour, hour_sin, hour_cos, distance_rain_km, restaurant_rating, restaurant_avg_prep_min, city, weather, payment_mode, peak_period, distance_band, restaurant_cuisine, restaurant_price_tier`.

## Baseline and model comparison

| Baseline | Training mean (min) | Test RMSE (min) |
| --- | --- | --- |
| Predict Part A training-set mean for every order | 53.916607 | 14.749624 |

The following family comparison uses 5-fold shuffled seed-42 cross-validation
on the 80% fitting partition and the shared validation partition. Hyperparameter
selection within each family is by cross-validation score; validation RMSE
compares the selected family configurations.

| Model | Best CV RMSE (min) | CV SD (min) | Validation RMSE (min) | Selected parameters |
| --- | --- | --- | --- | --- |
| Lasso | 4.803917 | 0.131216 | 4.777117 | {"regressor__alpha": 0.013894954943731374} |
| ElasticNet | 4.805371 | 0.132586 | 4.785430 | {"regressor__alpha": 0.002682695795279727, "regressor__l1_ratio": 0.8} |
| Ridge | 4.807103 | 0.132273 | 4.788869 | {"regressor__alpha": 1.291549665014884} |
| Linear regression | 4.807166 | 0.132021 | 4.789475 | {} |
| XGBoost | 4.943632 | 0.129248 | 4.905208 | {"colsample_bytree": 0.85, "eval_metric": "rmse", "learning_rate": 0.04, "max_depth": 4, "min_child_weight": 4, "n_estimators": 208, "n_jobs": 4, "objective": "reg:squarederror", "random_state": 42, "reg_lambda": 2.0, "subsample": 0.85, "tree_method": "hist"} |
| Random forest | 5.339044 | 0.103561 | 5.202375 | {"regressor__max_depth": 16, "regressor__max_features": 0.7, "regressor__min_samples_leaf": 2, "regressor__min_samples_split": 10, "regressor__n_estimators": 80} |
| K-nearest neighbours | 7.073446 | 0.214148 | 6.908121 | {"regressor__n_neighbors": 17} |

The final selected family was **Lasso**, with validation RMSE
4.7771 minutes and parameters
`{"regressor__alpha": 0.013894954943731374}`.

### K-nearest-neighbours selection

Odd neighbour counts from 3 through 31 were evaluated by 5-fold CV:

| k | Mean CV RMSE (min) | CV SD (min) |
| --- | --- | --- |
| 3 | 7.719971 | 0.220851 |
| 5 | 7.330779 | 0.201765 |
| 7 | 7.172487 | 0.201829 |
| 9 | 7.111451 | 0.217909 |
| 11 | 7.095518 | 0.214912 |
| 13 | 7.078401 | 0.219686 |
| 15 | 7.075938 | 0.205993 |
| 17 | 7.073446 | 0.214148 |
| 19 | 7.093730 | 0.213046 |
| 21 | 7.104772 | 0.212996 |
| 23 | 7.125771 | 0.213726 |
| 25 | 7.144537 | 0.204554 |
| 27 | 7.165294 | 0.205723 |
| 29 | 7.179489 | 0.204045 |
| 31 | 7.205436 | 0.196867 |

### Regularisation search results

Ridge used an exhaustive 10-value logarithmic alpha grid. Lasso used eight
logarithmic alpha values. ElasticNet used the same eight-point alpha grid and
l1 ratios 0.2, 0.5, and 0.8. Each candidate was evaluated with the same
five-fold fitting-partition CV; validation values are reporting results and
were not used to select the penalty strength.

| Model family | Parameters | CV RMSE mean (min) | CV RMSE SD (min) | Validation RMSE (min) |
| --- | --- | --- | --- | --- |
| Ridge | {"regressor__alpha": 0.001} | 4.807166 | 0.132021 | 4.789474 |
| Ridge | {"regressor__alpha": 0.005994842503189409} | 4.807165 | 0.132022 | 4.789472 |
| Ridge | {"regressor__alpha": 0.03593813663804628} | 4.807163 | 0.132028 | 4.789457 |
| Ridge | {"regressor__alpha": 0.21544346900318845} | 4.807149 | 0.132063 | 4.789369 |
| Ridge | {"regressor__alpha": 1.291549665014884} | 4.807103 | 0.132273 | 4.788869 |
| Ridge | {"regressor__alpha": 7.742636826811269} | 4.807945 | 0.133446 | 4.786670 |
| Ridge | {"regressor__alpha": 46.41588833612782} | 4.838536 | 0.138501 | 4.793808 |
| Ridge | {"regressor__alpha": 278.2559402207126} | 5.128575 | 0.153127 | 4.989553 |
| Ridge | {"regressor__alpha": 1668.100537200059} | 6.073781 | 0.189376 | 5.742915 |
| Ridge | {"regressor__alpha": 10000.0} | 9.327903 | 0.190759 | 8.524766 |
| Lasso | {"regressor__alpha": 0.0001} | 4.807055 | 0.132021 | 4.789302 |
| Lasso | {"regressor__alpha": 0.0005179474679231213} | 4.806609 | 0.132019 | 4.788725 |
| Lasso | {"regressor__alpha": 0.002682695795279727} | 4.804819 | 0.131955 | 4.786064 |
| Lasso | {"regressor__alpha": 0.013894954943731374} | 4.803917 | 0.131216 | 4.777117 |
| Lasso | {"regressor__alpha": 0.07196856730011521} | 4.830251 | 0.133112 | 4.791363 |
| Lasso | {"regressor__alpha": 0.3727593720314942} | 5.335794 | 0.153936 | 5.263640 |
| Lasso | {"regressor__alpha": 1.9306977288832496} | 7.114249 | 0.178550 | 7.127179 |
| Lasso | {"regressor__alpha": 10.0} | 13.501908 | 0.203891 | 13.268822 |
| ElasticNet | {"regressor__alpha": 0.0001, "regressor__l1_ratio": 0.2} | 4.807110 | 0.132117 | 4.789146 |
| ElasticNet | {"regressor__alpha": 0.0001, "regressor__l1_ratio": 0.5} | 4.807089 | 0.132081 | 4.789203 |
| ElasticNet | {"regressor__alpha": 0.0001, "regressor__l1_ratio": 0.8} | 4.807068 | 0.132045 | 4.789262 |
| ElasticNet | {"regressor__alpha": 0.0005179474679231213, "regressor__l1_ratio": 0.2} | 4.807012 | 0.132510 | 4.787958 |
| ElasticNet | {"regressor__alpha": 0.0005179474679231213, "regressor__l1_ratio": 0.5} | 4.806825 | 0.132329 | 4.788230 |
| ElasticNet | {"regressor__alpha": 0.0005179474679231213, "regressor__l1_ratio": 0.8} | 4.806682 | 0.132144 | 4.788520 |
| ElasticNet | {"regressor__alpha": 0.002682695795279727, "regressor__l1_ratio": 0.2} | 4.809616 | 0.134305 | 4.785280 |
| ElasticNet | {"regressor__alpha": 0.002682695795279727, "regressor__l1_ratio": 0.5} | 4.807136 | 0.133467 | 4.784868 |
| ElasticNet | {"regressor__alpha": 0.002682695795279727, "regressor__l1_ratio": 0.8} | 4.805371 | 0.132586 | 4.785430 |
| ElasticNet | {"regressor__alpha": 0.013894954943731374, "regressor__l1_ratio": 0.2} | 4.866033 | 0.140441 | 4.820198 |
| ElasticNet | {"regressor__alpha": 0.013894954943731374, "regressor__l1_ratio": 0.5} | 4.835053 | 0.138107 | 4.797282 |
| ElasticNet | {"regressor__alpha": 0.013894954943731374, "regressor__l1_ratio": 0.8} | 4.811667 | 0.134499 | 4.780221 |
| ElasticNet | {"regressor__alpha": 0.07196856730011521, "regressor__l1_ratio": 0.2} | 5.216723 | 0.157567 | 5.126793 |
| ElasticNet | {"regressor__alpha": 0.07196856730011521, "regressor__l1_ratio": 0.5} | 5.099994 | 0.151057 | 5.020636 |
| ElasticNet | {"regressor__alpha": 0.07196856730011521, "regressor__l1_ratio": 0.8} | 4.948769 | 0.141973 | 4.884762 |
| ElasticNet | {"regressor__alpha": 0.3727593720314942, "regressor__l1_ratio": 0.2} | 6.228185 | 0.193974 | 6.076661 |
| ElasticNet | {"regressor__alpha": 0.3727593720314942, "regressor__l1_ratio": 0.5} | 5.939961 | 0.189101 | 5.816335 |
| ElasticNet | {"regressor__alpha": 0.3727593720314942, "regressor__l1_ratio": 0.8} | 5.620683 | 0.174471 | 5.530381 |
| ElasticNet | {"regressor__alpha": 1.9306977288832496, "regressor__l1_ratio": 0.2} | 9.479146 | 0.194861 | 9.240211 |
| ElasticNet | {"regressor__alpha": 1.9306977288832496, "regressor__l1_ratio": 0.5} | 8.928915 | 0.205993 | 8.732320 |
| ElasticNet | {"regressor__alpha": 1.9306977288832496, "regressor__l1_ratio": 0.8} | 8.026068 | 0.204117 | 7.919863 |
| ElasticNet | {"regressor__alpha": 10.0, "regressor__l1_ratio": 0.2} | 13.336798 | 0.181620 | 13.053272 |
| ElasticNet | {"regressor__alpha": 10.0, "regressor__l1_ratio": 0.5} | 13.681856 | 0.182076 | 13.418957 |
| ElasticNet | {"regressor__alpha": 10.0, "regressor__l1_ratio": 0.8} | 13.732315 | 0.183867 | 13.483435 |

For the selected Lasso penalty, 11 coefficients were
exactly zero:

| Exactly-zero Lasso coefficients |
| --- |
| numeric__items |
| numeric__restaurant_frequency |
| numeric__hour |
| categorical__city_Mumbai |
| categorical__city_Pune |
| categorical__payment_mode_cod |
| categorical__payment_mode_wallet |
| categorical__restaurant_cuisine_Desserts |
| categorical__restaurant_cuisine_North Indian |
| categorical__restaurant_cuisine_Pizza |
| categorical__restaurant_cuisine_South Indian |

Lasso can set coefficients exactly to zero because its L1 penalty has a
non-differentiable point at zero; Ridge's smooth L2 penalty shrinks
coefficients but generally does not make them exactly zero. A zeroed
one-hot coefficient means no fitted difference from that feature's dropped
baseline category.

### Linear model diagnostics

The linear-family transformed design matrix had rank **33** with
**33** columns including its intercept (required full rank).
Linear categorical baseline categories after drop-first encoding:
`{"city": "Bengaluru", "distance_band": "long", "payment_mode": "card", "peak_period": "off_peak", "restaurant_cuisine": "Biryani", "restaurant_price_tier": "1", "weather": "clear"}`.

| Feature | Coefficient (minutes) |
| --- | --- |
| categorical__weather_heavy_rain | 14.251379 |
| numeric__distance_km | 11.068937 |
| categorical__weather_rain | 6.097667 |

Because numeric inputs are standardized, each numeric coefficient is the
fitted minute change for a one-standard-deviation feature increase with other
encoded features fixed; each dummy coefficient is relative to the listed
dropped baseline for that categorical feature.

### Random forest and XGBoost diagnostics

The random-forest randomized search sampled 20 configurations, with five-fold
CV; no early stopping was attached to a cross-validated estimator. The selected
RF diagnostic fit used only the fitting partition and enabled out-of-bag
scoring:

| OOB R-squared (fitting partition) | Validation R-squared | Test R-squared (reporting only) |
| --- | --- | --- |
| 0.867766 | 0.867795 | 0.867583 |

Impurity-based random-forest top five:

| Feature | Importance |
| --- | --- |
| numeric__distance_km | 0.493969 |
| numeric__prep_time_min | 0.129704 |
| categorical__distance_band_long | 0.093124 |
| numeric__distance_rain_km | 0.058951 |
| numeric__restaurant_avg_prep_min | 0.035889 |

Validation-set permutation-importance top five:

| Feature | Importance decrease in validation score | Permutation SD |
| --- | --- | --- |
| numeric__distance_km | 7.691086 | 0.118756 |
| numeric__prep_time_min | 2.776564 | 0.107657 |
| numeric__distance_rain_km | 1.277216 | 0.049024 |
| numeric__rider_load | 0.711735 | 0.044104 |
| categorical__distance_band_long | 0.394830 | 0.022860 |

Impurity importance can favor features with many possible split points,
whereas permutation importance measures the score change when a feature's
validation values are disrupted; correlated predictors can also substitute
for one another and make their rankings differ.

XGBoost early stopping was used only on the shared ETA validation set. Its
cross-validation comparison used a separate estimator without early stopping
(no CV fold was passed as an evaluation set):

| XGBoost setup | Best iteration | Validation RMSE (min) | CV RMSE mean without early stopping (min) | CV RMSE SD (min) |
| --- | --- | --- | --- | --- |
| 600 maximum estimators, early_stopping_rounds=40 | 207 | 4.905208 | 4.943632 | 0.129248 |

## Test-set result and acceptance threshold

Only after all choices were fixed, the selected pipeline was refit on all
9568 Part A training rows and evaluated on the 2392 held-out
test rows. The baseline and internal-fit random-forest figures below are
reporting-only comparisons; no test figure was used to make a model choice.

| Model/reporting figure | Test RMSE (min) | Test MAE (min) | Test R-squared |
| --- | --- | --- | --- |
| Baseline | 14.749624 | 11.361671 | -0.000078 |
| Random forest (validation-fit, reporting only) | 5.367046 | 3.930064 | 0.867583 |
| Chosen final model: Lasso | 4.917324 | 3.529940 | 0.888845 |

Final selected model test RMSE: **4.9173 minutes**.
Improvement over baseline: **66.66%** (required >=30%:
**PASS**). Test MAE is
3.5299 minutes, so the average absolute error on held-out orders
is approximately 3.5 minutes.

Test residual (actual minus predicted) mean: -0.0471 minutes;
sample standard deviation: 4.9181 minutes.

### Segment error analysis

| Segment | Value | Orders | RMSE (min) | MAE (min) | Residual SD (min) |
| --- | --- | --- | --- | --- | --- |
| City | Bengaluru | 518 | 4.619719 | 3.466057 | 4.623930 |
| City | Delhi | 450 | 4.735368 | 3.366465 | 4.739954 |
| City | Hyderabad | 426 | 4.928968 | 3.414242 | 4.934718 |
| City | Mumbai | 525 | 4.820504 | 3.550853 | 4.825026 |
| City | Pune | 473 | 5.468323 | 3.836414 | 5.460960 |
| Weather | clear | 1670 | 4.911864 | 3.483215 | 4.912873 |
| Weather | heavy_rain | 184 | 4.600185 | 3.607566 | 4.595441 |
| Weather | missing | 46 | 5.886396 | 4.254670 | 5.663487 |
| Weather | rain | 492 | 4.950982 | 3.591747 | 4.955978 |
| Peak period | peak | 944 | 5.052726 | 3.591416 | 5.055165 |
| Peak period | off_peak | 1448 | 4.827007 | 3.489861 | 4.827424 |

Distance bands use short <=3 km, medium >3 to <=7 km, and long >7 km.
Missing-distance orders are excluded from those three bands and shown
separately:

| Distance segment | Orders | RMSE (min) | Residual SD (min) |
| --- | --- | --- | --- |
| short (<=3 km) | 950 | 3.590715 | 3.592514 |
| medium (>3 to 7 km) | 1021 | 4.198709 | 4.192283 |
| long (>7 km) | 330 | 5.585554 | 5.585613 |
| distance missing | 91 | 13.786171 | 13.832144 |

Residual spread **widens across the ordered bands**: residual standard deviations from short
to long are 3.593, 4.192, and
5.586 minutes, respectively. Estimates should be presented as
an expected range rather than a guarantee, particularly for segments with
larger measured errors.

Limitations: This model is trained on a synthetic, one-season dataset; real-world traffic, restaurant operations, and seasonal shifts may change its errors. The highest measured RMSE among the requested validation-independent test segments in the city/weather/peak table was Weather 'missing' (5.89 minutes), so operational monitoring and recalibration are needed there. The synthetic data cover only the generator's
January-April 2026 distribution and do not include live road traffic,
restaurant queue state, or route changes.

## Saved model artifact

- Path: `models/eta_pipeline.joblib`
- Size: 3,465 bytes (0.003 MiB;
  limit <25 MB).
- SHA-256: `f584e78af02d5761ffb63ab08281c577355c211583aec1888fe6f5da938c7f2d`
- Reload test: passed; the deserialized pipeline predicted five test rows.
- Pipeline first step: `FunctionTransformer(build_features,
  kw_args={"freq_counts": ...})`.

Never load a joblib model from an untrusted source: deserializing a malicious
pickle can execute arbitrary code.

## Experiment tracking

`experiments/experiment_log.csv` contains 80 rows and the
required columns. Every run records SHA-256 `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411` for
`data/train.csv`; only the single `FINAL` row contains test RMSE, MAE, and
R-squared.

## Reproducibility and versions

Run from the repository root:

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts\partB_eta.py
```

Python 3.11; NumPy 2.4.6; pandas 3.1.2; SciPy
1.17.1; scikit-learn 1.9.1; XGBoost
3.2.0.
