# Zomato Order Intelligence Platform

This repository is a synthetic, reproducible capstone for a food-delivery
order-intelligence system. Implementations and reports are included for Parts
A through E: data/statistical audit, ETA and cancellation modelling, customer
intelligence, a local support assistant, and serving/MLOps/responsible AI.
The complete 451-line official assessment brief is included at
`docs/assessment_brief.md`. Docker CLI 29.10.2 is present, but Docker Engine
is unavailable in this environment, so no image build/container run is
claimed; the official local-Uvicorn alternative was exercised. The published
destination is
`https://github.com/nipun1508/Capstone-project-Zomato-Order-Intelligence-Platform`.
The cancellation-pipeline correction was published to `main` at
`e79f2899405ba86b51f7c2995e542a22e1bb770b`; final audit documentation is
published on the same branch. The genuine history has seven commits across
three dates and does not meet the 12-commit/eight-day requirement; two commit
messages also contain fewer than five words.

## Assessment parts

| Part | Scope | Marks |
|---|---|---:|
| A | Data foundation and statistical audit | 10 |
| B | ETA regression, cancellation-risk classification, neural challenger | 42 |
| C | Customer segmentation, anomaly detection, restaurant recommendation | 12 |
| D | Support ticket triage, retrieval, answer generation, guardrails | 20 |
| E | API, MLOps, monitoring, drift, responsible AI | 16 |

## Part A data dictionary

### `data/orders.csv` (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| `order_id` | Order identifier. |
| `customer_id` | Customer identifier; joins to `customers.csv`. |
| `restaurant_id` | Restaurant identifier; joins to `restaurants.csv`. |
| `order_ts` | Order timestamp as text in `YYYY-MM-DD HH:MM` or `DD/MM/YYYY HH:MM` format. |
| `city` | Customer city; includes case, whitespace, and `Bangalore` spelling variants. |
| `items` | Number of items in the order. |
| `order_value_inr` | Basket value in INR; some values are text such as `INR 1,240`. |
| `distance_km` | Restaurant-to-customer distance in kilometres. |
| `prep_time_min` | Kitchen preparation time in minutes. |
| `rider_load` | Orders already assigned to the rider. |
| `weather` | `clear`, `rain`, `heavy_rain`, or the text `NA`. |
| `payment_mode` | Payment method. |
| `promo_used` | Whether a promotion was used (0/1). |
| `delivery_time_min` | Delivery-time target for Part B Stage 1. |
| `cancelled` | Cancellation target for Part B Stage 2 (0/1). |
| `refund_issued` | Refund after the order outcome; deliberately leaky for prediction. |

### Other generated files

- `data/restaurants.csv`: restaurant ID, cuisine, rating, average prep time,
  and price tier (1-3).
- `data/customers.csv`: customer ID, city, monthly orders, average order
  value, promotion share, and late-night share; contains three latent
  behavioural segments.
- `data/anomaly_truth.csv`: IDs of the 120 orders with injected anomalous
  baskets; used to score anomaly detection in Part C.
- `data/interactions.csv`: separate rating panel with `user_id`,
  `restaurant_id`, and rating (1-5); `user_id` is not a customer ID.
- `data/tickets.csv`: 600 ticket IDs, ticket text, and one of six support
  categories.
- `data/help_center.json`: 18 synthetic policy documents (`doc_id`, `text`).
- `data/golden_set.json`: 16 retrieval questions and their expected document
  IDs.

The assessment-supplied generator uses seed 2026 and is retained unchanged.
All generated data are synthetic; no real Zomato data or policies are used.

## Environment and Part A reproduction

Use Python 3.11 or 3.12. The checked environment for Part A is recorded in
`docs/verification_log.md`.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe data\generate_data.py
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts\partA_clean_and_audit.py
```

The audit script writes the cleaned train/test splits and imputed copies under
`data/`, and generates `reports/partA_data_audit.md` with computed tables,
statistical tests, and assertions. The train/test split is stratified by
`cancelled` with seed 42. Outlier fences and imputation values are learned only
from the training split; flagged outliers are retained.

## Repository layout

```text
data/        generator, source datasets, Part A split files, support data
src/         cleaning, feature engineering, modelling, Part C and D helpers
scripts/     runnable Part A-E analyses, model training and index rebuild
reports/     generated Part A-E audit and evaluation reports
docs/        official assessment brief, checklist, verification log, model cards and decisions
experiments/ training and evaluation logs for Part B
models/      saved Part B serving/challenger pipelines and threshold
prompts/     Part D triage prompts
app/         Part D answer logic and Part E FastAPI service
guardrails/  Part D input/output safety checks
mlops/       Part E gates, monitoring, drift and responsible-AI analysis
tests/       focused tests for Parts B, C, D and E, including API assertions
logs/        ignored runtime prediction logs
chroma_store/ ignored, rebuildable Part D retrieval index
```

The verified generator output is:

```text
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
```

The verified Part A script output is:

```text
Cleaned rows: 11960
Generated data schema checks: PASS (8 files)
Split rows: train=9568, test=2392 (stratified random_state=42)
Outlier flags: train=124, test=30
Missing cells after imputation: train=0, test=0
NumPy/pandas maximum absolute difference: 1.06581410364e-13
Part A assertions: PASS
```

The actual audit report includes Shapiro-Wilk p-values of `2.17467e-09`
(clear) and `9.23174e-06` (rain), a Mann-Whitney U p-value of `3.26992e-65`,
a five-city Kruskal-Wallis p-value of `0.558898`, and a payment/cancellation
chi-square p-value of `2.91723e-39`. The training mean delivery time is
`53.916607` minutes with a computed 95% confidence interval of
`[53.624911, 54.208304]` minutes. These values are generated by the Part A
script and are not estimates supplied by hand.

## Part B — Stage 1 ETA regression

After Part A reproduction, run the ETA training script from the repository
root:

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts\partB_eta.py
```

The shared `src/features.py::build_features` function joins restaurant
attributes, derives order-hour/cyclic/peak features, uses a training-only
restaurant frequency map, and adds a weather-distance interaction and
distance band. Linear regression, 5-fold KNN search, Ridge/Lasso/ElasticNet
grids, a 20-configuration randomized random-forest search, and XGBoost with
validation-only early stopping are compared without using test data for model
selection. The selected pipeline is then refit on the complete Part A
training split.

Verified output:

```text
Part A training orders: 9568; test orders: 2392
Internal ETA split: fit=7654, validation=1914 (80/20, random_state=42)
Linear design rank: 33/33 (including intercept)
Experiment rows: 80; FINAL test-metric rows: 1
Selected model: Lasso
Baseline test RMSE: 14.749624 minutes
Selected test RMSE: 4.917324 minutes
Selected test MAE: 3.529940 minutes
RMSE improvement: 66.6614%
RF OOB R2: 0.867766; validation R2: 0.867795; test R2 (reporting): 0.867583
XGBoost best iteration: 207
Reloaded ETA pipeline five-row prediction check: PASS (5 finite predictions)
Acceptance threshold >=30%: PASS
```

Outputs are `reports/partB_eta_model.md`,
`experiments/experiment_log.csv`, and `models/eta_pipeline.joblib`. The
selected model's test residual standard deviation is 4.9181 minutes; error
spread increases across the short/medium/long distance bands. The complete
metrics and segment analysis are in the report. Do not load joblib artifacts
from untrusted sources.

## Part B — Stage 2 cancellation risk

After reproducing Part A, run the cancellation-risk script from the repository
root:

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts\partB_cancel_risk.py
```

The script uses the original stratified Part A split and a common shuffled
5-fold seed-42 comparison. Restaurant frequencies, imputers, scalers,
encoders, and SMOTE are fitted inside each CV training fold. `cancelled` is
the positive class; `delivery_time_min` and `refund_issued` are excluded from
operational features. The threshold is chosen from training-only OOF
probabilities using the assessment's INR false-negative/false-positive cost.

Verified results: default logistic regression was selected by mean CV PR-AUC
(`0.262579`). The training-only OOF threshold was `0.10`. Final test
ROC-AUC was `0.805942`, PR-AUC `0.340691`, recall `0.585987`, and cost
INR `5430.60` per 1,000 orders. A separate intentionally leaky diagnostic
using `refund_issued` and `delivery_time_min` had test ROC-AUC `0.997499`;
that model is not saved or used operationally.

Outputs are `reports/partB_cancel_risk.md`,
`experiments/partB_cancel_experiment_log.csv`,
`models/cancel_pipeline.joblib`, and `models/cancel_threshold.json`.
Runtime dependencies are pinned in `requirements.txt`; the test runner is
pinned in `requirements-dev.txt`. The saved cancellation pipeline starts with
`FunctionTransformer(build_features, kw_args=...)` and embeds only the
restaurant counts from its fitting rows. CV folds use their own fitting-row
counts. Do not load joblib artifacts from untrusted sources.

## Part B — Stage 3 neural challenger

Run the CPU PyTorch training script from the repository root:

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts\partB_cancel_neural.py
```

Stage 3 uses a deterministic stratified seed-42 80/20 split of the Part A
training rows. A two-hidden-layer `64/32` MLP uses BatchNorm before ReLU,
He initialization, weighted BCE, Adam, batch size 256, and validation PR-AUC
early stopping for at most 60 epochs. Preprocessing and restaurant frequencies
are fitted on fitting rows only.

Verified architecture: **39 inputs, 4865 parameters**. Best validation PR-AUC
was **0.276553** at epoch 13; validation PR-AUC patience 8 stopped epoch 21.
Reloaded validation logits matched with maximum difference **0** (1e-6
tolerance). At the reused Stage 2 threshold 0.10, the Stage 2 logistic test
PR-AUC was `0.340691`, recall `0.585987`, precision `0.210046`, and cost
INR `5430.60/1,000`. The MLP test PR-AUC was `0.289414`, recall `0.987261`,
precision `0.076771`, and cost INR `11789.30/1,000`. The report recommends
the Stage 2 logistic model for routine serving based on lower cost and better
interpretability in this run.

Outputs are `reports/partB_neural_challenger.md`,
`experiments/partB_cancel_neural_epoch_log.csv`,
`models/cancel_mlp.pt`, and `models/cancel_mlp_preprocessing.joblib`.

## Part C — Customer intelligence

After Part A has produced its cleaned train and test splits, run:

```powershell
.\.venv\Scripts\python.exe scripts\partC_customer_intelligence.py
.\.venv\Scripts\python.exe -m unittest tests.test_partC_customer_intelligence -v
```

The analysis standardizes the four customer-behaviour features and evaluates
KMeans for K=2–7, profiles the selected segments, applies PCA, scores three
order-anomaly detectors against the held-out truth labels, and evaluates an
item-based restaurant recommender. It reports actual measurements and keeps
`user_id` separate from `customer_id`.

Verified results: K=3 selected using elbow and Dunn evidence (Dunn
`0.334182`); three PCA components retain at least 95% variance; z-score,
IQR, and Isolation Forest (0.01 contamination) F1 were `1.000000`,
`0.869565`, and `0.975000`. Interaction-matrix sparsity was `91.783211%`;
item-based RMSE `1.005450` was below the global-mean baseline `1.175105`.
The generated top-five recommendation lists are in
`reports/partC_customer_intelligence.md`.

## Part D — AI support assistant

Run the support-assistant evaluation and rebuild the policy index:

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts\partD_build_index.py
.\.venv\Scripts\python.exe scripts\partD_support_assistant.py
```

Part D uses the assessment-permitted TF-IDF cosine stand-in because no
sentence-transformer was downloaded for this run, custom regex-token BM25,
reciprocal-rank fusion, local triage/answer/judge stubs, Chroma persistence,
and two guardrail modules. No cross-encoder was downloaded or run; following
the official fallback, the reranked row is identical to the hybrid row. It
evaluates exactly 100 sampled tickets, 18 policies, 16 golden questions and
8 out-of-scope questions.

Verified output: zero-shot and few-shot ticket accuracy were both `0.790000`;
few-shot example text was absent from the evaluation sample. Dense, BM25,
hybrid RRF and the identical-to-hybrid fallback Hit Rate@3 were all
`0.750000`; BM25 had the highest MRR at `0.622396`. The selected dense
refusal threshold was `0.25`.
The report also includes 20 prompt-injection tests, six harmful-content
cases, eight output-sanitization examples, the 16-row judge cascade and eight
human-versus-judge accuracy scores.

Outputs are `reports/partD_support_assistant.md`,
`prompts/`, `data/oos_questions.json`, `guardrails/`, `app/support_assistant.py`,
`scripts/partD_build_index.py`, `scripts/partD_support_assistant.py`,
and `chroma_store/` (gitignored and rebuildable).

## Part E — Serving and responsible AI

Start the API or run its acceptance checks from the repository root:

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe tests\api_checks.py
.\.venv\Scripts\python.exe mlops\pipeline_gates.py
.\.venv\Scripts\python.exe mlops\pipeline_gates.py --fail
.\.venv\Scripts\python.exe mlops\drift.py
.\.venv\Scripts\python.exe mlops\responsible_ai.py
.\.venv\Scripts\python.exe mlops\simulate_monitoring.py
.\.venv\Scripts\python.exe scripts\partE_generate_report.py
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Part E loads the ETA and cancellation pipelines at FastAPI startup, validates
Pydantic requests, returns the required prediction fields, logs no raw
prediction inputs or identifiers, and implements drift, gates, fairness,
privacy and oversight evidence.

Verified API differences for five test rows were `0.000e+00` for ETA and
cancellation. Invalid `items=0` returned 422 and prompt injection was refused.
The passing gate records ETA improvement `66.661358%` and cancellation PR-AUC
`0.340691`; the deliberate `pipeline_gates.py --fail` control must exit 1 and
identify the constant feature. The Part E
report calculates 200-request P50/P95/P99 from the latest monitoring run and
includes the monitor counters, last-100 cancellation-flag rate and 20 safe log
examples. Shifted distance-km PSI was `9.554069`; unshifted distance-km PSI
was `0.002543`.

Docker CLI is installed, but Docker Engine is not running (the
`dockerDesktopLinuxEngine` named pipe is unavailable), so build/runtime remain
unverified. The official brief's local-Uvicorn alternative is recorded in the
verification log. The Dockerfile explicitly installs the CPU PyTorch wheel,
then installs the remaining pinned dependencies. From a Docker-enabled
environment, use:

```powershell
docker build -t zomato-order-intelligence .
docker run --rm -p 8000:8000 zomato-order-intelligence
```

For local development, start the API with
`.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000`.
Run the API checks and Part E tests before starting the server:

```powershell
.\.venv\Scripts\python.exe tests\api_checks.py
.\.venv\Scripts\python.exe -m unittest tests.test_partE -v
```

## Full validation

From the repository root, run the final audit, test suite and syntax check:

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe scripts\partA_clean_and_audit.py
.\.venv\Scripts\python.exe tests\api_checks.py
.\.venv\Scripts\python.exe mlops\simulate_monitoring.py
.\.venv\Scripts\python.exe scripts\partE_generate_report.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q src scripts data tests app guardrails mlops
git diff --check
```

The Part A audit rewrites its generated split/report files; use a clean
temporary checkout or copy when validating if those artifacts must remain
byte-for-byte unchanged.

## Current status

Parts A through E have implementation and report artifacts. Recorded tests
and checks are summarized in `docs/verification_log.md`. The full suite passes
in the checked Python 3.11 virtual environment. Docker Engine remains
unavailable, but the official local-Uvicorn alternative has been exercised.
The commit-history requirement remains unmet: seven genuine commits across
three dates versus 12 commits across at least eight dates, and two messages
are shorter than five words. The saved cancellation pipeline now uses the
required shared `build_features` FunctionTransformer without retraining its
classifier. See `docs/implementation_checklist.md` for the remaining
submission gates.
