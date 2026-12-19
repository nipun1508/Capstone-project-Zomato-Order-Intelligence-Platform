# Part C — Customer Intelligence

## Reproducibility and inputs

Run from the repository root with `PYTHONPATH=.`:

```powershell
python scripts\partC_customer_intelligence.py
python -m unittest discover -s tests -p "test_partC*.py" -v
```

Customer segmentation used `data/customers.csv` (1800 rows) and
only the four specified behavioral columns: monthly_orders, avg_order_value_inr, promo_share, late_night_share.
Anomaly evaluation combined the Part A cleaned files `data/train.csv` and
`data/test.csv` (11960 total orders). The anomaly truth file was used
only to score predictions. Collaborative filtering used
`data/interactions.csv`; `user_id` is an interaction identifier and was never
joined to `customer_id`.

## C1 — KMeans customer segmentation

Each behavioral feature was standardized before KMeans (`n_init=10`,
`random_state=42`) for K=2 through 7. Dunn is the minimum Euclidean distance
between points in different clusters divided by the maximum Euclidean
within-cluster point distance.

| K | WCSS | Dunn index | elbow | Dunn maximum |
| --- | --- | --- | --- | --- |
| 2 | 3587.042519 | 0.174048 |  |  |
| 3 | 900.642647 | 0.334182 | yes | yes |
| 4 | 811.790502 | 0.010842 |  |  |
| 5 | 741.751326 | 0.013770 |  |  |
| 6 | 702.148664 | 0.028165 |  |  |
| 7 | 667.213076 | 0.028165 |  |  |

**Selected K: 3.** The WCSS second-difference
elbow is K=3; the largest Dunn index occurs at
K=3. Both criteria agree on K=3, with a large WCSS reduction before K=3 and sharply smaller reductions afterward.

## C2 — Segment profiles and PCA

Segment means below are in original, unscaled feature units.

| cluster | business_name | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | recommended_action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Late-night premium customers | 338 | 5.075976 | 647.267929 | 0.150118 | 0.401598 | Promote late-night meal bundles and protect late-hour availability. |
| 1 | Occasional value-focused customers | 842 | 3.063040 | 280.618480 | 0.100843 | 0.054454 | Send low-cost value-bundle reactivation offers to lapsed customers. |
| 2 | Promotion-led frequent customers | 620 | 9.007887 | 421.313806 | 0.450790 | 0.097419 | Use targeted off-peak offers and measure incremental order margin. |

PCA was fit to the four standardized features. It retains
3 components to reach at least 95% cumulative
variance.

| Component | Explained variance ratio | Cumulative variance |
| --- | --- | --- |
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

Two-dimensional PCA centroid coordinates:

| Cluster | business_name | PC1 | PC2 |
| --- | --- | --- | --- |
| 0 | Late-night premium customers | 1.433960 | 2.230463 |
| 1 | Occasional value-focused customers | -1.510578 | 0.039807 |
| 2 | Promotion-led frequent customers | 1.269723 | -1.270023 |

### PCA limitations

PCA is a linear projection that may not preserve nonlinear structure or all between-segment differences in two dimensions. The first two components retain 93.87% of variance here, so the two-dimensional centroid map omits information and does not by itself prove natural cluster separation.

## C3 — Anomaly detection

The numeric features were median-imputed using the combined cleaned order data.
Z-score and IQR used `order_value_inr` only; Isolation Forest used
`items, order_value_inr, distance_km, prep_time_min, rider_load`, `contamination=0.01`, and
`random_state=42`. `anomaly_truth.csv` was joined by `order_id` only after
detector predictions were produced.

| Method | Flagged | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Z-score \|z\| > 3 | 120 | 120 | 1.000000 | 1.000000 | 1.000000 |
| Order-value IQR 1.5x | 156 | 120 | 0.769231 | 1.000000 | 0.869565 |
| Isolation Forest 0.01 | 120 | 117 | 0.975000 | 0.975000 | 0.975000 |

## C4 — Isolation Forest contamination sensitivity

| Contamination | Flagged | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.005000 | 60 | 60 | 1.000000 | 0.500000 | 0.666667 |
| 0.010000 | 120 | 117 | 0.975000 | 0.975000 | 0.975000 |
| 0.020000 | 240 | 120 | 0.500000 | 1.000000 | 0.666667 |

**Deployment recommendation (71 words):** Deploy the order-value z-score detector for this synthetic benchmark: it flagged 120 rows and found 120 true anomalies (precision/recall/F1 1.000/1.000/1.000), the strongest observed result. However, the Part A training order-value skewness is 10.577801, indicating a strongly right-skewed distribution where z-scores can miss masked anomalies or flag ordinary tail values. Those risks are plausible under this skew, but masking did not appear in these measured results. Revalidate on production data before deployment.

## C5 — Item-based collaborative filtering

The interaction matrix contains 19694 observed
ratings across 2996 users and
80 restaurants (239680
possible cells); sparsity is 91.783211%. Rows were split
80/20 with `random_state=42` (15755 training and
3939 test ratings). User means and item cosine
similarities were learned only from training ratings; missing matrix entries
were zero after user-mean centering.

The prediction is `user_mean + sum(similarity * centered_rating) /
sum(abs(similarity))`. For each target restaurant, the implementation takes
only positive similarities to restaurants rated by that user, sorts by
similarity descending (ties by smaller `restaurant_id`), and uses at most ten.
With no positive neighbors it returns the user's training mean; an unseen user
falls back to the training global mean.

| Evaluation | RMSE |
| --- | ---: |
| Training-global-mean baseline | 1.175105 |
| Item-based recommender | 1.005450 |

Item-based RMSE is lower than the baseline for this held-out split.

After refitting on all interactions, the following recommendations exclude
every restaurant each user rated in the full file. Ordering uses predicted
ratings rounded to six decimals descending, then restaurant ID ascending.

| user_id | Top-five restaurant IDs | Predicted ratings |
| --- | --- | --- |
| 1 | 71, 58, 56, 46, 6 | 2.469076, 2.343936, 2.288605, 2.282392, 2.278685 |
| 2 | 42, 68, 10, 8, 59 | 4.781524, 4.723649, 4.698831, 4.680101, 4.644614 |
| 3 | 1, 11, 12, 13, 14 | 4.000000, 4.000000, 4.000000, 4.000000, 4.000000 |

## Acceptance evidence

- KMeans ran for every K=2..7 with the specified initialization and seed.
- PCA component variance ratios sum to 1.000000000000.
- Anomaly detectors were fit without anomaly truth; scoring was joined by `order_id`.
- The interaction holdout is separate from the final all-ratings refit used for recommendations.
- Item-based RMSE improvement assertion: PASS.

Versions: Python 3.11.5, NumPy 2.4.6, pandas 3.1.2,
SciPy 1.17.1, scikit-learn 1.9.1.
