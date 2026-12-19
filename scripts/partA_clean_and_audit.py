"""Generate the Part A cleaned data, audit tables, and statistical tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import sklearn
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cleaning import (  # noqa: E402
    MISSING_COUNT_COLUMNS,
    VALID_CITIES,
    assert_clean_orders,
    clean_orders,
    flag_outliers,
    impute_train_test,
)

WEATHER_ORDER = ("clear", "rain", "heavy_rain")
ALPHA = 0.05
NORMALITY_SAMPLE_SIZE = 500
GENERATED_CSV_SCHEMAS = {
    "restaurants.csv": (
        "restaurant_id",
        "cuisine",
        "rating",
        "avg_prep_min",
        "price_tier",
    ),
    "customers.csv": (
        "customer_id",
        "city",
        "monthly_orders",
        "avg_order_value_inr",
        "promo_share",
        "late_night_share",
    ),
    "orders.csv": (
        "order_id",
        "customer_id",
        "restaurant_id",
        "order_ts",
        "city",
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather",
        "payment_mode",
        "promo_used",
        "delivery_time_min",
        "cancelled",
        "refund_issued",
    ),
    "anomaly_truth.csv": ("order_id",),
    "interactions.csv": ("user_id", "restaurant_id", "rating"),
    "tickets.csv": ("ticket_id", "text", "category"),
}
GENERATED_JSON_SCHEMAS = {
    "help_center.json": ("doc_id", "text"),
    "golden_set.json": ("question", "expected_doc_id"),
}


def _format_cell(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.6f}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value).replace("|", r"\|").replace("\n", " ")


def markdown_table(df: pd.DataFrame, include_index: bool = False) -> str:
    table = df.copy()
    if include_index:
        table.insert(0, table.index.name or "index", table.index)
    headers = [str(column) for column in table.columns]
    rows = [
        [_format_cell(value) for value in row]
        for row in table.itertuples(index=False, name=None)
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _number(value: float) -> str:
    return f"{value:.6g}"


def _verify_generated_data() -> pd.DataFrame:
    inventory: list[dict[str, object]] = []
    for filename, expected_columns in GENERATED_CSV_SCHEMAS.items():
        frame = pd.read_csv(ROOT / "data" / filename, keep_default_na=False)
        assert tuple(frame.columns) == expected_columns, (
            f"{filename} schema mismatch: {tuple(frame.columns)}"
        )
        inventory.append(
            {
                "File": filename,
                "Records": len(frame),
                "Schema": ", ".join(frame.columns),
            }
        )

    for filename, expected_keys in GENERATED_JSON_SCHEMAS.items():
        records = pd.read_json(ROOT / "data" / filename)
        assert tuple(records.columns) == expected_keys, (
            f"{filename} schema mismatch: {tuple(records.columns)}"
        )
        inventory.append(
            {
                "File": filename,
                "Records": len(records),
                "Schema": ", ".join(records.columns),
            }
        )
    return pd.DataFrame(inventory)


def _cleaning_log_table(
    raw: pd.DataFrame,
    cleaned: pd.DataFrame,
    train_flagged: pd.DataFrame,
    test_flagged: pd.DataFrame,
    train_imputed: pd.DataFrame,
    test_imputed: pd.DataFrame,
) -> pd.DataFrame:
    rows = [
        {
            "step": "Raw input",
            "rows": len(raw),
            "missing_cells": int(
                raw.loc[:, MISSING_COUNT_COLUMNS].isna().to_numpy().sum()
            ),
        }
    ]
    rows.extend(cleaned.attrs["cleaning_log"])
    rows.extend(
        [
            {
                "step": "Outlier flag - train",
                "rows": len(train_flagged),
                "missing_cells": int(
                    train_flagged.loc[:, MISSING_COUNT_COLUMNS].isna().to_numpy().sum()
                ),
            },
            {
                "step": "Outlier flag - test",
                "rows": len(test_flagged),
                "missing_cells": int(
                    test_flagged.loc[:, MISSING_COUNT_COLUMNS].isna().to_numpy().sum()
                ),
            },
            {
                "step": "Imputation - train",
                "rows": len(train_imputed),
                "missing_cells": int(
                    train_imputed.loc[:, MISSING_COUNT_COLUMNS].isna().to_numpy().sum()
                ),
            },
            {
                "step": "Imputation - test",
                "rows": len(test_imputed),
                "missing_cells": int(
                    test_imputed.loc[:, MISSING_COUNT_COLUMNS].isna().to_numpy().sum()
                ),
            },
        ]
    )
    return pd.DataFrame(rows).rename(
        columns={
            "step": "Operation",
            "rows": "Rows",
            "missing_cells": "Missing cells",
        }
    )


def _quality_table(raw: pd.DataFrame, cleaned: pd.DataFrame) -> pd.DataFrame:
    bad_items = pd.to_numeric(raw["items"], errors="coerce").eq(0)
    negative_distance = pd.to_numeric(raw["distance_km"], errors="coerce").lt(0)
    inaccurate_rows = int((bad_items | negative_distance).sum())

    relevant_missing = raw.loc[:, MISSING_COUNT_COLUMNS].isna().any(axis=1)
    weather_placeholder = raw["weather"].astype("string").str.strip().eq("NA")
    incomplete_rows = int((relevant_missing | weather_placeholder).sum())

    timestamp_text = raw["order_ts"].astype("string")
    day_first = timestamp_text.str.fullmatch(
        r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}", na=False
    )
    year_first = timestamp_text.str.fullmatch(
        r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", na=False
    )
    raw_city = raw["city"].astype("string")
    normalised_city = raw_city.str.strip().str.title().replace(
        {"Bangalore": "Bengaluru"}
    )
    city_variants = raw_city.ne(normalised_city)
    currency_text = raw["order_value_inr"].astype("string").str.match(
        r"^INR\s*", na=False
    )
    consistency_rows = int((day_first | city_variants | currency_text).sum())

    lower = pd.Timestamp("2026-01-01 00:00")
    upper = pd.Timestamp("2026-04-30 23:59")
    parsed_dates = pd.to_datetime(cleaned["order_ts"], errors="coerce")
    outside_window = ~parsed_dates.between(lower, upper)
    future_dates = parsed_dates.gt(pd.Timestamp.now())
    timestamp_issues = outside_window | future_dates

    return pd.DataFrame(
        [
            {
                "Dimension": "Accuracy",
                "Concrete defect and affected rows": (
                    f"items == 0: {int(bad_items.sum())}; "
                    f"distance_km < 0: {int(negative_distance.sum())}; "
                    f"{inaccurate_rows} affected rows in their union"
                ),
                "Operation responsible": "Cleaning step 4 removes the impossible rows.",
            },
            {
                "Dimension": "Completeness",
                "Concrete defect and affected rows": (
                    f"{incomplete_rows} raw rows have missing data in the four "
                    "audited columns or weather='NA'; "
                    f"{int(weather_placeholder.sum())} text NA weather values "
                    "are converted to missing at step 2, then missing values are "
                    "imputed using training-only statistics."
                ),
                "Operation responsible": (
                    "Cleaning step 2 converts weather NA; task 4 imputes from train."
                ),
            },
            {
                "Dimension": "Consistency",
                "Concrete defect and affected rows": (
                    f"Two timestamp formats: {int(year_first.sum())} year-first "
                    f"and {int(day_first.sum())} day-first; "
                    f"{int(city_variants.sum())} noncanonical city strings, and "
                    f"{int(currency_text.sum())} INR-formatted values; "
                    f"{consistency_rows} rows affected by at least one."
                ),
                "Operation responsible": (
                    "Step 2 strips/standardises strings; step 3 parses explicit "
                    "date formats and converts INR text to numeric."
                ),
            },
            {
                "Dimension": "Timeliness",
                "Concrete defect and affected rows": (
                    f"{int(outside_window.sum())} cleaned timestamps outside "
                    "2026-01-01 00:00 through 2026-04-30 23:59; "
                    f"{int(future_dates.sum())} timestamps in the future at audit "
                    f"time; {int(timestamp_issues.sum())} affected rows total."
                ),
                "Operation responsible": (
                    "No correction was needed; the date-range assertion verifies this."
                ),
            },
        ]
    )


def _test_rows(
    normality: dict[str, tuple[float, float]],
    comparison_name: str,
    comparison_stat: float,
    comparison_p: float,
    city_test_name: str,
    city_stat: float,
    city_p: float,
    chi2_stat: float,
    chi2_p: float,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for weather, (statistic, p_value) in normality.items():
        normal = p_value >= ALPHA
        rows.append(
            {
                "Test": f"Shapiro-Wilk ({weather}, n={NORMALITY_SAMPLE_SIZE})",
                "H0": "Delivery-time sample is normally distributed.",
                "H1": "Delivery-time sample is not normally distributed.",
                "Statistic": _number(statistic),
                "p-value": _number(p_value),
                "alpha": f"{ALPHA:.2f}",
                "Decision / business interpretation": (
                    "Fail to reject normality at alpha=0.05."
                    if normal
                    else "Reject normality at alpha=0.05; use a non-parametric comparison."
                ),
            }
        )
    rows.extend(
        [
            {
                "Test": comparison_name,
                "H0": "Clear and rain delivery-time means/distributions do not differ.",
                "H1": "Clear and rain delivery-time means/distributions differ.",
                "Statistic": _number(comparison_stat),
                "p-value": _number(comparison_p),
                "alpha": f"{ALPHA:.2f}",
                "Decision / business interpretation": (
                    "Evidence of a weather-related delivery-time difference; account "
                    "for weather in operational planning."
                    if comparison_p < ALPHA
                    else "Insufficient evidence of a clear-versus-rain difference."
                ),
            },
            {
                "Test": city_test_name,
                "H0": "Delivery times have the same location across all five cities.",
                "H1": "At least one city has a different delivery-time location.",
                "Statistic": _number(city_stat),
                "p-value": _number(city_p),
                "alpha": f"{ALPHA:.2f}",
                "Decision / business interpretation": (
                    "Evidence that delivery-time distributions vary by city; use "
                    "city-specific operational planning."
                    if city_p < ALPHA
                    else "Insufficient evidence of a city-level delivery-time difference."
                ),
            },
            {
                "Test": "Chi-square independence (payment_mode x cancelled)",
                "H0": "payment_mode and cancelled are independent.",
                "H1": "payment_mode and cancelled are associated.",
                "Statistic": _number(chi2_stat),
                "p-value": _number(chi2_p),
                "alpha": f"{ALPHA:.2f}",
                "Decision / business interpretation": (
                    "There is evidence of association, not proof that payment mode "
                    "causes cancellation."
                    if chi2_p < ALPHA
                    else "No statistically significant association was detected; "
                    "this does not establish causality."
                ),
            },
        ]
    )
    return pd.DataFrame(rows)


def main() -> None:
    generated_data_inventory = _verify_generated_data()
    raw_path = ROOT / "data" / "orders.csv"
    raw = pd.read_csv(raw_path, keep_default_na=False, na_values=[""])
    cleaned = clean_orders(raw)
    assert_clean_orders(cleaned)

    train, test = train_test_split(
        cleaned,
        test_size=0.20,
        random_state=42,
        stratify=cleaned["cancelled"],
    )
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    train_flagged, test_flagged = flag_outliers(train, test)
    outlier_fences = train_flagged.attrs["outlier_fences"]
    train_imputed, test_imputed = impute_train_test(train_flagged, test_flagged)
    imputation_parameters = train_imputed.attrs["imputation_parameters"]

    (ROOT / "data" / "train.csv").parent.mkdir(parents=True, exist_ok=True)
    train_flagged.to_csv(ROOT / "data" / "train.csv", index=False)
    test_flagged.to_csv(ROOT / "data" / "test.csv", index=False)
    train_imputed.to_csv(ROOT / "data" / "train_imputed.csv", index=False)
    test_imputed.to_csv(ROOT / "data" / "test_imputed.csv", index=False)

    restaurants = pd.read_csv(ROOT / "data" / "restaurants.csv")
    customers = pd.read_csv(ROOT / "data" / "customers.csv")
    merged = train_imputed.merge(
        restaurants,
        how="left",
        on="restaurant_id",
        indicator="_merge_restaurant",
    )
    merged = merged.merge(
        customers.drop(columns=["city"]),
        how="left",
        on="customer_id",
        indicator="_merge_customer",
    )
    assert merged["_merge_restaurant"].eq("both").all(), (
        "At least one order has no matching restaurant."
    )
    assert merged["_merge_customer"].eq("both").all(), (
        "At least one order has no matching customer."
    )

    city_weather = (
        merged.groupby(["city", "weather"], observed=True)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "size"),
            cancellation_rate=("cancelled", "mean"),
        )
        .reset_index()
    )
    per_city = (
        merged.assign(over_60=merged["delivery_time_min"].gt(60))
        .groupby("city", observed=True)["over_60"]
        .mean()
        .mul(100)
        .reindex(VALID_CITIES)
        .rename("orders_over_60_pct")
        .reset_index()
    )

    city_values = train_imputed["city"].to_numpy()
    weather_values = train_imputed["weather"].to_numpy()
    delivery_values = train_imputed["delivery_time_min"].to_numpy(dtype=float)
    city_masks = city_values[:, None] == np.asarray(VALID_CITIES)[None, :]
    weather_masks = weather_values[:, None] == np.asarray(WEATHER_ORDER)[None, :]
    city_weather_masks = city_masks[:, :, None] & weather_masks[:, None, :]
    cell_counts = city_weather_masks.sum(axis=0)
    numpy_means = np.divide(
        np.where(
            city_weather_masks,
            delivery_values[:, None, None],
            0.0,
        ).sum(axis=0),
        cell_counts,
        out=np.full((len(VALID_CITIES), len(WEATHER_ORDER)), np.nan),
        where=cell_counts > 0,
    )
    numpy_percentages = (
        (city_masks & delivery_values[:, None].__gt__(60)).sum(axis=0)
        / city_masks.sum(axis=0)
        * 100
    )
    pandas_matrix = (
        city_weather.pivot(
            index="city",
            columns="weather",
            values="mean_delivery_time_min",
        )
        .reindex(index=VALID_CITIES, columns=WEATHER_ORDER)
        .to_numpy(dtype=float)
    )
    pandas_percentages = per_city["orders_over_60_pct"].to_numpy(dtype=float)
    matrix_difference = float(np.max(np.abs(numpy_means - pandas_matrix)))
    percentage_difference = float(
        np.max(np.abs(numpy_percentages - pandas_percentages))
    )
    max_difference = max(matrix_difference, percentage_difference)
    assert max_difference <= 1e-6, (
        f"NumPy and pandas results differ by {max_difference:.12g}."
    )

    missing_before_after = _cleaning_log_table(
        raw,
        cleaned,
        train_flagged,
        test_flagged,
        train_imputed,
        test_imputed,
    )
    training_for_eda = train.copy()
    skew_rows = []
    for column in ("delivery_time_min", "order_value_inr"):
        values = training_for_eda[column].astype(float)
        skew_rows.append(
            {
                "Feature": column,
                "Raw skewness": values.skew(),
                "log1p skewness": np.log1p(values).skew(),
            }
        )
    skew_table = pd.DataFrame(skew_rows)

    correlation_features = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "promo_used",
    ]
    correlations = (
        training_for_eda.loc[:, correlation_features + ["delivery_time_min"]]
        .corr(numeric_only=True)["delivery_time_min"]
        .drop("delivery_time_min")
    )
    top_correlations = (
        correlations.abs()
        .sort_values(ascending=False, kind="stable")
        .head(3)
        .index
    )
    correlation_table = pd.DataFrame(
        [
            {
                "Feature": feature,
                "Pearson correlation with delivery_time_min": correlations[feature],
            }
            for feature in top_correlations
        ]
    )
    quality_table = _quality_table(raw, cleaned)

    normality: dict[str, tuple[float, float]] = {}
    for weather in ("clear", "rain"):
        group = train_imputed.loc[
            train_imputed["weather"].eq(weather), "delivery_time_min"
        ]
        if len(group) < NORMALITY_SAMPLE_SIZE:
            raise AssertionError(
                f"Weather group {weather} has fewer than "
                f"{NORMALITY_SAMPLE_SIZE} rows."
            )
        sample = group.sample(n=NORMALITY_SAMPLE_SIZE, random_state=42)
        result = stats.shapiro(sample.to_numpy(dtype=float))
        normality[weather] = (float(result.statistic), float(result.pvalue))

    both_normal = all(p_value >= ALPHA for _, p_value in normality.values())
    clear_times = train_imputed.loc[
        train_imputed["weather"].eq("clear"), "delivery_time_min"
    ].to_numpy(dtype=float)
    rain_times = train_imputed.loc[
        train_imputed["weather"].eq("rain"), "delivery_time_min"
    ].to_numpy(dtype=float)
    if both_normal:
        weather_result = stats.ttest_ind(clear_times, rain_times, equal_var=False)
        comparison_name = "Welch independent two-sample t-test (clear vs rain)"
    else:
        weather_result = stats.mannwhitneyu(
            clear_times, rain_times, alternative="two-sided"
        )
        comparison_name = "Mann-Whitney U (clear vs rain)"

    city_groups = [
        train_imputed.loc[
            train_imputed["city"].eq(city), "delivery_time_min"
        ].to_numpy(dtype=float)
        for city in VALID_CITIES
    ]
    if both_normal:
        city_result = stats.f_oneway(*city_groups)
        city_test_name = "One-way ANOVA (five cities)"
    else:
        city_result = stats.kruskal(*city_groups)
        city_test_name = "Kruskal-Wallis (five cities)"

    observed = pd.crosstab(train_imputed["payment_mode"], train_imputed["cancelled"])
    chi2_stat, chi2_p, _, expected = stats.chi2_contingency(
        observed.to_numpy(), correction=False
    )
    expected_table = pd.DataFrame(
        expected, index=observed.index, columns=observed.columns
    )

    delivery = train_imputed["delivery_time_min"].to_numpy(dtype=float)
    sample_size = len(delivery)
    mean_delivery = float(np.mean(delivery))
    sample_std = float(np.std(delivery, ddof=1))
    ci_margin = 1.96 * sample_std / np.sqrt(sample_size)
    ci_lower, ci_upper = mean_delivery - ci_margin, mean_delivery + ci_margin

    tests_table = _test_rows(
        normality,
        comparison_name,
        float(weather_result.statistic),
        float(weather_result.pvalue),
        city_test_name,
        float(city_result.statistic),
        float(city_result.pvalue),
        float(chi2_stat),
        float(chi2_p),
    )
    outlier_table = pd.DataFrame(
        [
            {
                "Split": "Training",
                "Rows": len(train_flagged),
                "Flagged rows": int(train_flagged["is_value_outlier"].sum()),
            },
            {
                "Split": "Test",
                "Rows": len(test_flagged),
                "Flagged rows": int(test_flagged["is_value_outlier"].sum()),
            },
        ]
    )
    imputation_table = pd.DataFrame(
        [
            {"Learned value": f"median({name})", "Training-only value": value}
            for name, value in imputation_parameters["numeric_medians"].items()
            if name in MISSING_COUNT_COLUMNS
        ]
        + [
            {
                "Learned value": "mode(weather)",
                "Training-only value": imputation_parameters["weather_mode"],
            }
        ]
    )
    numpy_city_table = pd.DataFrame(
        {
            "city": VALID_CITIES,
            "pandas_pct_over_60": pandas_percentages,
            "numpy_pct_over_60": numpy_percentages,
        }
    )
    numpy_matrix_table = pd.DataFrame(
        numpy_means, index=VALID_CITIES, columns=WEATHER_ORDER
    )
    numpy_matrix_table.index.name = "city"

    normality_summary = (
        "Both samples passed Shapiro-Wilk at alpha=0.05"
        if both_normal
        else "At least one sample failed the Shapiro-Wilk normality check"
    )
    report = f"""# Part A — Data Foundation and Statistical Audit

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

Versions used: Python 3.11, NumPy {np.__version__}, pandas {pd.__version__},
SciPy {scipy.__version__}, scikit-learn {sklearn.__version__}.

## Cleaning log

### Assessment-supplied generated data inventory

The script checked each generated file's actual record count and exact column
or JSON-key schema:

{markdown_table(generated_data_inventory)}

Missing-cell counts cover only `distance_km`, `prep_time_min`, `rider_load`,
and `weather`. Steps are applied in the assessment order.

{markdown_table(missing_before_after)}

### Split, outlier treatment, and imputation

The cleaned data were split 80/20 with stratification on `cancelled` and seed
42. The IQR fences use training `order_value_inr` only:
Q1={outlier_fences['q1']:.6f}, Q3={outlier_fences['q3']:.6f},
IQR={outlier_fences['iqr']:.6f}, lower={outlier_fences['lower']:.6f},
upper={outlier_fences['upper']:.6f}. Outliers are flagged and retained; none
are removed or capped.

{markdown_table(outlier_table)}

Numeric medians and weather mode were learned from the training split and
applied unchanged to both splits:

{markdown_table(imputation_table)}

Missing values after imputation: train={int(train_imputed.isna().to_numpy().sum())},
test={int(test_imputed.isna().to_numpy().sum())}.

## Merge and aggregation

The left joins used `_merge_restaurant` and `_merge_customer`; all
{len(merged)} merged training rows matched both reference tables. Customer city
was dropped before merging to retain the order city without a duplicate column.

Mean delivery time, order count, and cancellation rate by city and weather:

{markdown_table(city_weather)}

Percentage of orders with delivery time above 60 minutes by city:

{markdown_table(per_city)}

## NumPy verification

NumPy recomputed the city percentages and 5-by-3 city/weather mean matrix
using vectorised Boolean masks, without row-wise Python loops.

{markdown_table(numpy_city_table)}

Mean delivery-time matrix (rows are cities; columns are weather categories):

{markdown_table(numpy_matrix_table, include_index=True)}

Maximum absolute difference against pandas across both results:
{max_difference:.12g} (required <= 1e-6).

## Exploratory analysis

### Skewness before and after log1p transformation

{markdown_table(skew_table)}

### Three strongest numeric feature correlations

Identifier columns and `refund_issued` (recorded after the outcome) were
excluded. Correlations use the training split only.

{markdown_table(correlation_table)}

### Data quality dimensions

Affected-row counts are computed from the actual raw rows. Where multiple
defects can occur on one row, the table states both individual counts and the
union count where relevant.

{markdown_table(quality_table)}

## Hypothesis tests

Significance level for all tests: alpha={ALPHA:.2f}. The clear and rain
normality checks use independent random samples of exactly {NORMALITY_SAMPLE_SIZE} training rows
per weather category (seed 42). The weather and city comparison method is
selected from these Shapiro-Wilk results.

{markdown_table(tests_table)}

{normality_summary}. The weather comparison therefore used
`{comparison_name}`. City comparison used `{city_test_name}`. A statistically
significant weather result indicates a difference in the observed weather
groups, not a causal effect of weather.

The chi-square test's observed contingency table:

{markdown_table(observed.reset_index())}

Expected frequencies under independence:

{markdown_table(expected_table.reset_index())}

A payment/cancellation association does not establish that payment mode causes
cancellation; confounding and the observational design remain possible.

### 95% confidence interval for the mean

Using x-bar ± 1.96 × sample standard deviation / sqrt(n), n={sample_size},
the training mean delivery time is {mean_delivery:.6f} minutes and the 95%
confidence interval is [{ci_lower:.6f}, {ci_upper:.6f}] minutes. Under repeated
sampling, 95% of intervals constructed this way would contain the population
mean; this does not mean there is a 95% probability that this fixed interval
contains it.

### Type I and Type II errors for the clear-versus-rain test

A Type I error would conclude that clear and rain delivery times differ when
they do not; a Type II error would fail to detect a real difference.

## Acceptance checks

- Cleaned row count: **{len(cleaned)}**.
- Valid city set and all cleaned-data assertions: passed.
- IQR fence fit on training only; outlier rows retained: passed.
- Imputation fit on training only; remaining missing cells: zero.
- Merge indicators: all rows matched both source tables.
- NumPy/pandas maximum absolute difference: {max_difference:.12g} (<= 1e-6).
- All p-values, statistics, confidence bounds, and table values above were
  computed by this script from the generated data.
"""
    report_path = ROOT / "reports" / "partA_data_audit.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")

    print(f"Cleaned rows: {len(cleaned)}")
    print(
        "Generated data schema checks: PASS "
        f"({len(generated_data_inventory)} files)"
    )
    print(
        f"Split rows: train={len(train_flagged)}, test={len(test_flagged)} "
        f"(stratified random_state=42)"
    )
    print(
        "Outlier flags: "
        f"train={int(train_flagged['is_value_outlier'].sum())}, "
        f"test={int(test_flagged['is_value_outlier'].sum())}"
    )
    print(
        "Missing cells after imputation: "
        f"train={int(train_imputed.isna().to_numpy().sum())}, "
        f"test={int(test_imputed.isna().to_numpy().sum())}"
    )
    print(f"NumPy/pandas maximum absolute difference: {max_difference:.12g}")
    print(f"Part A report: {report_path.relative_to(ROOT)}")
    print("Part A assertions: PASS")


if __name__ == "__main__":
    main()
