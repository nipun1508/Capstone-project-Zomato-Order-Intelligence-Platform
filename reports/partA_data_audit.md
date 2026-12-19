# Part A — Data Foundation and Statistical Audit

## Reproducibility

Run from the repository root:

```text
python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py
```

The generator is the assessment-supplied seed-2026 script. The split uses
`random_state=42`; all statistics after the split are computed from training
data only. Test rows are used only to receive training-learned outlier fences
and imputation values.

Versions used: Python 3.11, NumPy 2.4.6, pandas 3.1.2,
SciPy 1.17.1, scikit-learn 1.9.1.

## Cleaning log

### Assessment-supplied generated data inventory

The script checked each generated file's actual record count and exact column
or JSON-key schema:

| File | Records | Schema |
| --- | --- | --- |
| restaurants.csv | 240 | restaurant_id, cuisine, rating, avg_prep_min, price_tier |
| customers.csv | 1800 | customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share |
| orders.csv | 12400 | order_id, customer_id, restaurant_id, order_ts, city, items, order_value_inr, distance_km, prep_time_min, rider_load, weather, payment_mode, promo_used, delivery_time_min, cancelled, refund_issued |
| anomaly_truth.csv | 120 | order_id |
| interactions.csv | 19694 | user_id, restaurant_id, rating |
| tickets.csv | 600 | ticket_id, text, category |
| help_center.json | 18 | doc_id, text |
| golden_set.json | 16 | question, expected_doc_id |

Missing-cell counts cover only `distance_km`, `prep_time_min`, `rider_load`,
and `weather`. Steps are applied in the assessment order.

| Operation | Rows | Missing cells |
| --- | --- | --- |
| Raw input | 12400 | 1245 |
| 1. Remove exact duplicate rows | 12000 | 1200 |
| 2. Standardise strings and missing weather | 12000 | 1440 |
| 3. Correct numeric and timestamp types | 12000 | 1440 |
| 4. Remove impossible item and distance values | 11960 | 1437 |
| Outlier flag - train | 9568 | 1148 |
| Outlier flag - test | 2392 | 289 |
| Imputation - train | 9568 | 0 |
| Imputation - test | 2392 | 0 |

### Split, outlier treatment, and imputation

The cleaned data were split 80/20 with stratification on `cancelled` and seed
42. The IQR fences use training `order_value_inr` only:
Q1=404.000000, Q3=1066.000000,
IQR=662.000000, lower=-589.000000,
upper=2059.000000. Outliers are flagged and retained; none
are removed or capped.

| Split | Rows | Flagged rows |
| --- | --- | --- |
| Training | 9568 | 124 |
| Test | 2392 | 30 |

Numeric medians and weather mode were learned from the training split and
applied unchanged to both splits:

| Learned value | Training-only value |
| --- | --- |
| median(distance_km) | 3.560000 |
| median(prep_time_min) | 18.200000 |
| median(rider_load) | 2.000000 |
| mode(weather) | clear |

Missing values after imputation: train=0,
test=0.

## Merge and aggregation

The left joins used `_merge_restaurant` and `_merge_customer`; all
9568 merged training rows matched both reference tables. Customer city
was dropped before merging to retain the order city without a duplicate column.

Mean delivery time, order count, and cancellation rate by city and weather:

| city | weather | mean_delivery_time_min | order_count | cancellation_rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.683033 | 1332 | 0.059309 |
| Bengaluru | heavy_rain | 65.616429 | 140 | 0.164286 |
| Bengaluru | rain | 57.987857 | 420 | 0.052381 |
| Delhi | clear | 51.387730 | 1304 | 0.052147 |
| Delhi | heavy_rain | 64.714094 | 149 | 0.134228 |
| Delhi | rain | 57.213203 | 409 | 0.046455 |
| Hyderabad | clear | 51.418014 | 1249 | 0.056845 |
| Hyderabad | heavy_rain | 65.838655 | 119 | 0.117647 |
| Hyderabad | rain | 56.650411 | 365 | 0.063014 |
| Mumbai | clear | 51.495473 | 1502 | 0.073236 |
| Mumbai | heavy_rain | 64.611290 | 186 | 0.134409 |
| Mumbai | rain | 58.149884 | 431 | 0.074246 |
| Pune | clear | 51.621429 | 1372 | 0.051020 |
| Pune | heavy_rain | 67.693827 | 162 | 0.160494 |
| Pune | rain | 57.215187 | 428 | 0.056075 |

Percentage of orders with delivery time above 60 minutes by city:

| city | orders_over_60_pct |
| --- | --- |
| Bengaluru | 30.285412 |
| Mumbai | 30.108542 |
| Delhi | 30.719656 |
| Hyderabad | 29.197923 |
| Pune | 30.020387 |

## NumPy verification

NumPy recomputed the city percentages and 5-by-3 city/weather mean matrix
using vectorised Boolean masks, without row-wise Python loops.

| city | pandas_pct_over_60 | numpy_pct_over_60 |
| --- | --- | --- |
| Bengaluru | 30.285412 | 30.285412 |
| Mumbai | 30.108542 | 30.108542 |
| Delhi | 30.719656 | 30.719656 |
| Hyderabad | 29.197923 | 29.197923 |
| Pune | 30.020387 | 30.020387 |

Mean delivery-time matrix (rows are cities; columns are weather categories):

| city | clear | rain | heavy_rain |
| --- | --- | --- | --- |
| Bengaluru | 51.683033 | 57.987857 | 65.616429 |
| Mumbai | 51.495473 | 58.149884 | 64.611290 |
| Delhi | 51.387730 | 57.213203 | 64.714094 |
| Hyderabad | 51.418014 | 56.650411 | 65.838655 |
| Pune | 51.621429 | 57.215187 | 67.693827 |

Maximum absolute difference against pandas across both results:
1.06581410364e-13 (required <= 1e-6).

## Exploratory analysis

### Skewness before and after log1p transformation

| Feature | Raw skewness | log1p skewness |
| --- | --- | --- |
| delivery_time_min | 0.717260 | -0.073006 |
| order_value_inr | 10.577801 | 0.674052 |

### Three strongest numeric feature correlations

Identifier columns and `refund_issued` (recorded after the outcome) were
excluded. Correlations use the training split only.

| Feature | Pearson correlation with delivery_time_min |
| --- | --- |
| distance_km | 0.797466 |
| prep_time_min | 0.375893 |
| rider_load | 0.193909 |

### Data quality dimensions

Affected-row counts are computed from the actual raw rows. Where multiple
defects can occur on one row, the table states both individual counts and the
union count where relevant.

| Dimension | Concrete defect and affected rows | Operation responsible |
| --- | --- | --- |
| Accuracy | items == 0: 25; distance_km < 0: 15; 40 affected rows in their union | Cleaning step 4 removes the impossible rows. |
| Completeness | 1432 raw rows have missing data in the four audited columns or weather='NA'; 246 text NA weather values are converted to missing at step 2, then missing values are imputed using training-only statistics. | Cleaning step 2 converts weather NA; task 4 imputes from train. |
| Consistency | Two timestamp formats: 9916 year-first and 2484 day-first; 1481 noncanonical city strings, and 1254 INR-formatted values; 4574 rows affected by at least one. | Step 2 strips/standardises strings; step 3 parses explicit date formats and converts INR text to numeric. |
| Timeliness | 0 cleaned timestamps outside 2026-01-01 00:00 through 2026-04-30 23:59; 0 timestamps in the future at audit time; 0 affected rows total. | No correction was needed; the date-range assertion verifies this. |

## Hypothesis tests

Significance level for all tests: alpha=0.05. The clear and rain
normality checks use independent random samples of exactly 500 training rows
per weather category (seed 42). The weather and city comparison method is
selected from these Shapiro-Wilk results.

| Test | H0 | H1 | Statistic | p-value | alpha | Decision / business interpretation |
| --- | --- | --- | --- | --- | --- | --- |
| Shapiro-Wilk (clear, n=500) | Delivery-time sample is normally distributed. | Delivery-time sample is not normally distributed. | 0.965823 | 2.17467e-09 | 0.05 | Reject normality at alpha=0.05; use a non-parametric comparison. |
| Shapiro-Wilk (rain, n=500) | Delivery-time sample is normally distributed. | Delivery-time sample is not normally distributed. | 0.982344 | 9.23174e-06 | 0.05 | Reject normality at alpha=0.05; use a non-parametric comparison. |
| Mann-Whitney U (clear vs rain) | Clear and rain delivery-time means/distributions do not differ. | Clear and rain delivery-time means/distributions differ. | 5.21652e+06 | 3.26992e-65 | 0.05 | Evidence of a weather-related delivery-time difference; account for weather in operational planning. |
| Kruskal-Wallis (five cities) | Delivery times have the same location across all five cities. | At least one city has a different delivery-time location. | 2.99359 | 0.558898 | 0.05 | Insufficient evidence of a city-level delivery-time difference. |
| Chi-square independence (payment_mode x cancelled) | payment_mode and cancelled are independent. | payment_mode and cancelled are associated. | 182.225 | 2.91723e-39 | 0.05 | There is evidence of association, not proof that payment mode causes cancellation. |

At least one sample failed the Shapiro-Wilk normality check. The weather comparison therefore used
`Mann-Whitney U (clear vs rain)`. City comparison used `Kruskal-Wallis (five cities)`. A statistically
significant weather result indicates a difference in the observed weather
groups, not a causal effect of weather.

The chi-square test's observed contingency table:

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1810.269022 | 126.730978 |
| cod | 1701.858487 | 119.141513 |
| upi | 4577.541388 | 320.458612 |
| wallet | 852.331104 | 59.668896 |

A payment/cancellation association does not establish that payment mode causes
cancellation; confounding and the observational design remain possible.

### 95% confidence interval for the mean

Using x-bar ± 1.96 × sample standard deviation / sqrt(n), n=9568,
the training mean delivery time is 53.916607 minutes and the 95%
confidence interval is [53.624911, 54.208304] minutes. Under repeated
sampling, 95% of intervals constructed this way would contain the population
mean; this does not mean there is a 95% probability that this fixed interval
contains it.

### Type I and Type II errors for the clear-versus-rain test

A Type I error would conclude that clear and rain delivery times differ when
they do not; a Type II error would fail to detect a real difference.

## Acceptance checks

- Cleaned row count: **11960**.
- Valid city set and all cleaned-data assertions: passed.
- IQR fence fit on training only; outlier rows retained: passed.
- Imputation fit on training only; remaining missing cells: zero.
- Merge indicators: all rows matched both source tables.
- NumPy/pandas maximum absolute difference: 1.06581410364e-13 (<= 1e-6).
- All p-values, statistics, confidence bounds, and table values above were
  computed by this script from the generated data.
