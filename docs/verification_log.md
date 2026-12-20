# Verification log

## Current validation addendum — 2026-12-20

This addendum supersedes older dated snapshots below. The official brief is
available at `docs/assessment_brief.md` (451 lines). The repository root is
`C:\Users\NIPUN\OneDrive\Desktop\zomato-order-intelligence`; the intended
GitHub destination is
`https://github.com/nipun1508/Capstone-project-Zomato-Order-Intelligence-Platform`.
The root clone's old `origin` pointed to `Capstone--Nipun-project`; it was
preserved as `legacy`, and `origin` now points to the intended destination.
The validated implementation correction was committed and pushed by normal
fast-forward as `e79f2899405ba86b51f7c2995e542a22e1bb770b`. Local `main` and
the fetched destination `origin/main` matched that hash. This audit update is
the subsequent documentation-only commit; its publication was also checked
for matching local and remote refs.

### Cancellation pipeline correction

The assessment requires both saved pipelines to start with the shared
`FunctionTransformer(build_features, kw_args=...)`. Before correction,
`models/cancel_pipeline.joblib` started with
`TrainingFrequencyFeatureBuilder`. The original artifact was backed up outside
the repository at
`C:\Users\NIPUN\.copilot\session-state\b76fc8f3-f844-479e-aa70-f364f72a0ad4\files\pre-cancellation-pipeline-repair\cancel_pipeline.joblib`
(SHA-256 `B9E9ADF7A9DA824D76F9D458927552B9AAFFEBB17C7FC0C245C4F17A05BF905B`).
The fitted preprocessor and classifier were retained; no model retraining
occurred. The first step now is
`FunctionTransformer(build_features, kw_args={"freq_counts": ..., "reject_leakage": True})`.
The frequency map exactly matches `restaurant_id.value_counts()` from
`data/train.csv`; CV code supplies counts from each fold's fitting rows.

Actual correction checks:

```text
Full held-out rows checked: 2392
Old/new probability maximum absolute difference: 0.000e+00
Fresh-process joblib reload: PASS
Leakage-column rejection: PASS
Corrected artifact size: 3600 bytes
Corrected artifact SHA-256: 09264256F6C7BCDC1CF24CE686452D3780994449EA1EDBB2B56184E67CD8B2A3
Part B two-fold CV smoke check: PASS; 400 rows; 400 OOF predictions
```

### Executed validation results

| Check | Result | Observed evidence |
|---|---|---|
| Full test suite | PASS | `.\.venv\Scripts\python.exe -m pytest -q`: 34 passed in 15.40s. System `C:\Python313\python.exe` has no pytest; the project virtualenv is the verified environment. |
| Cancellation focused tests | PASS | 5 passed, including FunctionTransformer structure, persistence, parity and leakage rejection. |
| Part A | PASS | Ran generator and audit in a disposable clone: 12,400 raw orders, 8 schema checks, 11,960 cleaned; train/test 9,568/2,392; 124/30 outlier flags; zero post-imputation missing values; pandas/NumPy max difference `1.06581410364e-13`. Root datasets/splits were not regenerated. |
| Part B | PASS | Corrected saved cancellation artifact; exact 2,392-row parity; API parity; two-fold CV smoke check. Full model-training script was not rerun to avoid unnecessary retraining. |
| Part C | PASS | Disposable-clone analysis: K=3; 1,800 customers; 11,960 anomaly rows; Isolation Forest F1 `0.975000`; interaction sparsity `91.783211%`; baseline/item RMSE `1.175105/1.005450`. |
| Part D | PASS | Disposable-clone index rebuild: Chroma count 18, unit norm PASS. Hit Rate@3 `0.75`; Hybrid and fallback MRR both `0.588542`; BM25 MRR `0.622396`. |
| Part E API | PASS | `tests/api_checks.py`: ETA and cancellation max differences `0.000e+00`; invalid items returned 422; injection refused. |
| Part E release gates | PASS | Normal gate passed (ETA RMSE `4.917324`, baseline `14.749624`, improvement `66.661358%`, cancellation PR-AUC `0.340691`). Deliberate `--fail` exited 1 and identified constant `rider_load`. |
| Part E monitoring | PASS | Fresh 200-request simulation: 0 errors, last-100 cancellation flag rate `0.210000`; P50/P95/P99 `26.417600/35.064155/56.473813` ms; report regenerated from this snapshot. |
| Part E local-Uvicorn fallback | PASS | `/health`, `/`, `/info` returned expected responses; the exact started process was stopped and port 8000 had no listener. |
| Docker build/container | BLOCKED | Docker CLI `29.10.2` is present, but Engine is unavailable: `dockerDesktopLinuxEngine` named pipe not found. User could not start Docker Desktop. No build/container success is claimed. The official local-Uvicorn alternative passed. |
| Dependencies/compile/whitespace | PASS | `.\.venv\Scripts\python.exe -m pip check`: no broken requirements; `compileall`, `git diff --check`, and staged whitespace check passed. |

`requirements-dev.txt` now includes the pinned test runner `pytest==9.2.0`
and references the runtime `requirements.txt`. API/release-gate execution and
tests may append to ignored runtime logs; no protected dataset or neural model
was intentionally regenerated.

### GitHub, repository, and remaining criteria

The correct destination is
`https://github.com/nipun1508/Capstone-project-Zomato-Order-Intelligence-Platform`.
The code repair `e79f2899405ba86b51f7c2995e542a22e1bb770b` was pushed to
`main`; the documentation follow-up was pushed normally as well. A final fetch
confirmed local `main` and `origin/main` match. The old remote is preserved
under `legacy`. The nested clone remains untracked and was not staged,
checked out, reset, or overwritten.

The final genuine history has 7 commits across 3 distinct dates
(2026-12-17, 2026-12-19, and 2026-12-20), not the required 12 commits across
8 days. Two legacy messages are `Initial commit` and fail the five-word
minimum. This criterion is **FAIL** and will not be fabricated, backdated, or
rewritten.

### Protected artifact comparison and repository hygiene

All tracked Part A data files and every model except the intentional
cancellation-pipeline rewrap match their pre-repair `HEAD` blobs after Git's
text normalization. `models/eta_pipeline.joblib`,
`models/cancel_mlp.pt`, `models/cancel_mlp_preprocessing.joblib`, and
`models/cancel_threshold.json` are unchanged. The cancellation pipeline changed
from SHA-256
`B9E9ADF7A9DA824D76F9D458927552B9AAFFEBB17C7FC0C245C4F17A05BF905B` to
`09264256F6C7BCDC1CF24CE686452D3780994449EA1EDBB2B56184E67CD8B2A3`;
the fitted classifier and preprocessor were retained and all 2,392 held-out
probabilities matched exactly. No model exceeded 25 MB. `Dockerfile` is
tracked and not ignored; no `.env`, credentials, virtualenv, cache, or notebook
was staged. The nested destination clone was excluded from the commit.

## Historical brief recovery snapshot — 2026-12-19 (superseded)

The official assessment brief is now present at `docs/assessment_brief.md`.
`Get-Content` returned 451 lines (the complete document), and its final section
is the submission requirement. The earlier Part B notes and the historical
audit below saying the brief was absent were accurate when written, before it
was recovered; they are not the current brief status.

The recovered brief explicitly provides an unavailable-Docker alternative:
keep the Dockerfile, run the API locally with Uvicorn, and record that the
image build could not be executed. Docker CLI is not installed/on PATH, so no
image build or container run is claimed. The local Uvicorn check was run:

```powershell
$env:PYTHONPATH='.'
Start-Process -FilePath '.\.venv\Scripts\python.exe' `
  -ArgumentList @('-m','uvicorn','app.main:app','--host','127.0.0.1','--port','8000') `
  -WorkingDirectory (Get-Location).Path -WindowStyle Hidden -PassThru
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/
Invoke-RestMethod http://127.0.0.1:8000/info
```

Observed responses:

```text
GET /health: {"status":"ok"}
GET /: {"message":"Zomato Order Intelligence API"}
GET /info model_names: eta_pipeline,cancel_pipeline
Prediction log unchanged: True
```

The launched Uvicorn process was stopped and port 8000 was no longer listening.
This satisfies the assessment's local-Uvicorn alternative; Docker image
build/runtime itself remains unverified.

The current Part D report now uses the assessment's permitted no-cross-encoder
fallback: the reranked row is identical to the hybrid RRF row. The former
overlap-based reranker was not the fallback specified in the recovered brief;
`src/support_assistant.py` was corrected, the report regenerated, and all 9
focused Part D tests passed.

### Historical Git status at the Dec 19 snapshot (superseded)

Git history on local `main` contains 2 genuine commits on 2 distinct dates:

```text
00b632d  2026-12-17  Initial commit
1e2415f  2026-12-19  Add Zomato Order Intelligence Platform deliverables
```

The assessment requires at least 12 commits on at least 8 calendar days
between 2026-12-01 and 2026-12-20, with every message at least five words.
The history fails the count and distinct-day requirements; `Initial commit`
also has fewer than five words. No history was fabricated, rewritten, or
cherry-picked. The recovered brief and current audit report are untracked, and
other reviewed changes remain staged/unstaged pending user approval; nothing
was committed or pushed.

## Environment

- OS: Windows 11 Pro, 64-bit.
- CPU: 12 logical processors.
- Installed RAM: 15.71 GB.
- Required project runtime: Python 3.11.5 (project-local `.venv`).
- Package versions: NumPy 2.4.6, pandas 3.1.2, SciPy 1.17.1,
  scikit-learn 1.9.1.
- The default Python 3.13.15 had the Part A packages available, but the
  assessment requires Python 3.11 or 3.12. The Python 3.11 interpreter was
  present without these packages; the project-local environment was installed
  from the Part A dependency set. Python 3.13 was not used for verification.

## Part A — Data foundation and statistical audit

### Dependency setup

Command:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pandas scipy scikit-learn
```

Result: exit code 0. Installed the versions listed above.

Pinned-manifest check:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Result: exit code 0; all four pinned requirements were already satisfied.

### Assessment generator

Command:

```powershell
.\.venv\Scripts\python.exe data\generate_data.py
```

Actual output:

```text
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
```

The generator source was extracted from the user-supplied assessment prompt,
HTML entities representing Python operators were decoded, and its logic and
seed were not changed.

### Audit script and correction

First command:

```powershell
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe scripts\partA_clean_and_audit.py
```

First result: exit code 1. pandas raised
`TypeError: Series.reset_index() got an unexpected keyword argument 'names'`
while building the city percentage table. The code was corrected to call
`reset_index()`; the city index already had the required name.

During report review, the first generated cleaning log had duplicate columns
because the raw-input row used different dictionary keys from later steps.
The row keys were normalized, the completeness counts were made data-derived,
and the final report was regenerated with a single three-column table.

Final command (rerun after corrections, generated-schema checks, and pinned
requirements verification):

```powershell
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe scripts\partA_clean_and_audit.py
```

Actual final output:

```text
Cleaned rows: 11960
Generated data schema checks: PASS (8 files)
Split rows: train=9568, test=2392 (stratified random_state=42)
Outlier flags: train=124, test=30
Missing cells after imputation: train=0, test=0
NumPy/pandas maximum absolute difference: 1.06581410364e-13
Part A report: reports\partA_data_audit.md
Part A assertions: PASS
```

The generated-data verifier read all six CSVs and both JSON files, checked
their exact column/key schemas, and reported actual row/record counts in the
Part A report. The resulting CSV row counts include 12,400 raw orders,
11,960 cleaned orders, 9,568 training orders, and 2,392 test orders.

### Acceptance evidence

- Cleaning log actual values: rows `12400 -> 12000 -> 12000 -> 12000 ->
  11960`; audited missing cells `1245 -> 1200 -> 1440 -> 1440 -> 1437`.
- Clean-data assertions passed: no duplicate rows; exactly the five required
  cities; item counts >= 1; present distances positive; timestamps parsed and
  within the required range; order values numeric.
- Split was 80/20, stratified on `cancelled`, with seed 42.
- IQR fences were learned from training only; 124 training and 30 test rows
  were flagged and retained.
- Numeric medians and weather mode were learned from training only; both
  imputed datasets contain zero missing values.
- Both named merge indicators reported all rows matched.
- Vectorised NumPy results matched pandas within 1e-6; observed maximum
  absolute difference was `1.06581410364e-13`.
- The report contains skewness, three correlations, all four data-quality
  dimensions, normality tests, selected weather/city tests, observed and
  expected chi-square tables, a 95% confidence interval, and Type I/II error
  interpretations with values generated by code.
- A supplemental saved-artifact check initially used `d.items` (the pandas
  method) instead of `d["items"]`; after correcting the verification probe,
  split coverage, flags, train-only imputations, and zero missing values all
  passed.
- `python -m compileall -q src scripts data`: exit code 0.
- `git diff --check`: exit code 0.
- Required Part A output-path check: PASS (19 required files).
- Audit-report table/count structure check: PASS.
- `reports/partA_data_audit.md`, all four split CSVs, all eight generated source
  datasets, and the updated README are present.
- Part A implementation and acceptance script: **PASS**.

## Part B — Stage 1 ETA regression

### Assessment source

The local `docs/assessment_brief.md` is absent from this checkout. Stage 1
requirements and acceptance criteria were read from the complete assessment
text supplied in the earlier pasted attachment. No Part A implementation or
data files were edited for Stage 1.

### Dependency and focused tests

The pinned XGBoost dependency was added to `requirements.txt`:

```text
xgboost==3.2.0
```

Command:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Result: exit code 0; XGBoost 3.2.0 installed. Environment versions:
Python 3.11.5, NumPy 2.4.6, pandas 3.1.2, SciPy 1.17.1,
scikit-learn 1.9.1, XGBoost 3.2.0.

The first focused feature test run failed with
`KeyError: ['restaurant_rating'] not in index`. The restaurant join contained
the raw `rating` column but the feature builder had not renamed it to the
declared model feature. The builder was corrected to create
`restaurant_rating`; unknown restaurant-frequency behavior and derived fields
were then tested.

Final focused command:

```powershell
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe -m unittest tests.test_eta_features
```

Actual result: `Ran 2 tests ... OK`.

Additional feature smoke check on 100 Part A training rows: shape `(100, 20)`,
20 expected features, and 14 missing feature values passed through to the
pipeline's imputation step.

XGBoost early-stopping smoke test completed successfully with
`early_stopping_rounds` configured on the estimator and a validation
`eval_set`; best iteration in the small smoke test was 0.

### Full training and evaluation

Command:

```powershell
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe scripts\partB_eta.py
```

Actual output:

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
ETA pipeline: models\eta_pipeline.joblib (3465 bytes, SHA-256 f584e78af02d5761ffb63ab08281c577355c211583aec1888fe6f5da938c7f2d)
Reloaded ETA pipeline five-row prediction check: PASS (5 finite predictions)
Acceptance threshold >=30%: PASS
Report: reports\partB_eta_model.md
```

### Independent artifact and acceptance checks

- `experiments/experiment_log.csv`: 80 rows; exact required columns; all
  `data_version` values equal the 64-character SHA-256 of `data/train.csv`;
  exactly one `FINAL` row; test RMSE/MAE/R-squared are blank in every other
  row.
- Selected final model: Lasso, alpha `0.013894954943731374`; validation RMSE
  `4.777117` minutes; final test RMSE `4.917324`, MAE `3.529940`, R-squared
  `0.888845`.
- Training-mean baseline test RMSE `14.749624` minutes; the final RMSE
  reduction is `66.6614%`, exceeding the 30% requirement.
- KNN table covers all odd k from 3 to 31 and uses five-fold seed-42 CV.
- Ridge exhaustive grid: 10 logarithmic alpha candidates. Lasso: 8 logarithmic
  alpha candidates. ElasticNet: 8 logarithmic alpha candidates x 3 l1 ratios.
- Random forest randomized search: 20 sampled configurations; OOB R-squared
  `0.867766`, shared-validation R-squared `0.867795`; both required
  importance rankings are reported.
- XGBoost early stopping used the shared internal validation split, best
  iteration 207; no early-stopping setting was used inside CV.
- Linear design matrix has full rank: `33/33`, including intercept.
- Test residual mean `-0.0471` min and sample SD `4.9181` min. Distance-band
  RMSEs: short `3.590715`, medium `4.198709`, long `5.585554` min; missing
  distance RMSE `13.786171` min and residual SD `13.832144` min. City, weather,
  peak/off-peak and distance segment tables appear in the report.
- `models/eta_pipeline.joblib`: 3,465 bytes (<25 MB), SHA-256
  `f584e78af02d5761ffb63ab08281c577355c211583aec1888fe6f5da938c7f2d`;
  reload and five-row test prediction passed. The first step is the
  `FunctionTransformer` wrapping `build_features`; its restaurant frequency
  dictionary matches Part A training counts.
- Part A file SHA-256 values before and after the Stage 1 run were identical
  for `train.csv`, `test.csv`, both imputed split files, `src/cleaning.py`,
  and `scripts/partA_clean_and_audit.py`.
- Stage 1 implementation: **PASS**.

### Final cross-stage verification

After completing Stage 1, reran Part A from the repository root:

```powershell
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe scripts\partA_clean_and_audit.py
```

Actual output:

```text
Cleaned rows: 11960
Generated data schema checks: PASS (8 files)
Split rows: train=9568, test=2392 (stratified random_state=42)
Outlier flags: train=124, test=30
Missing cells after imputation: train=0, test=0
NumPy/pandas maximum absolute difference: 1.06581410364e-13
Part A report: reports\partA_data_audit.md
Part A assertions: PASS
```

Final cross-stage checks:

- Recomputed SHA-256 for `data/train.csv`, `data/test.csv`,
  `data/train_imputed.csv`, `data/test_imputed.csv`, `src/cleaning.py`, and
  `scripts/partA_clean_and_audit.py`; all six hashes match the pre-Stage-1
  values.
- `.\.venv\Scripts\python.exe -m unittest tests.test_eta_features`:
  `Ran 2 tests ... OK`.
- `.\.venv\Scripts\python.exe -m compileall -q src scripts tests`:
  exit code 0.
- `git diff --check`: exit code 0.
- Reloaded `models/eta_pipeline.joblib`, verified the embedded restaurant
  frequency dictionary equals the Part A training counts, and predicted five
  test rows: five finite predictions.
- Rechecked `experiments/experiment_log.csv`: 80 rows, one `FINAL` row, and
  test metrics populated only for that final row.
- At the end of the Stage 1 verification checkpoint: Part A and Stage 1
  **PASS**; Stage 2 had not yet started.

## Part B — Stage 2 cancellation risk

### Dependencies and implementation

The local `docs/assessment_brief.md` remains absent. Stage 2 acceptance
criteria were taken from the supplied assessment instructions and the
Stage 2 section of `docs/implementation_checklist.md`.

Added only the required missing runtime packages to `requirements.txt`:

```text
imbalanced-learn==0.14.2
shap==0.51.0
```

Command:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Result: exit code 0. Installed imbalanced-learn 0.14.2 and SHAP 0.51.0;
existing NumPy 2.4.6, pandas 3.1.2, SciPy 1.17.1, scikit-learn 1.9.1, and
XGBoost 3.2.0 remained in use.

Implemented `src/cancellation.py` with an order-time allow-list, explicit
leakage rejection, and a scikit-learn-compatible frequency feature builder.
Its `fit` learns restaurant counts from the current fit rows, so frequency
encoding, imputation, scaling, one-hot encoding, and SMOTE are all inside the
cloned imbalanced-learn pipeline and are fitted within each CV training fold.
The source train/test files are used rather than the globally imputed copies.
No Part A or Stage 1 source/data/report/model outputs were changed.

### Training and comparison

Command:

```powershell
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe scripts\partB_cancel_risk.py
```

The script used common stratified shuffled 5-fold splits with seed 42. Every
fold recorded its metrics, fit/validation row counts, model parameters, and
SHA-256 of `data/train.csv`. `experiments/partB_cancel_experiment_log.csv`
contains 60 CV-fold records, one OOF-threshold record, and four explicitly
marked final test diagnostics. The original Stage 1 experiment log remains
byte-identical.

Observed class distribution and baselines:

| Split | Negative | Positive | Positive share | Never-cancelled accuracy | No-skill PR-AUC |
|---|---:|---:|---:|---:|---:|
| Train | 8942 | 626 | 0.065426 | 0.934574 | 0.065426 |
| Test | 2235 | 157 | 0.065635 | 0.934365 | 0.065635 |

Mean 5-fold metrics (precision, recall, F1, PR-AUC, PR-AUC SD, ROC-AUC):

| Candidate | Precision | Recall | F1 | PR-AUC | PR-AUC SD | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Default logistic | 0.456443 | 0.046298 | 0.083873 | 0.262579 | 0.033457 | 0.779762 |
| SMOTE logistic | 0.155549 | 0.678984 | 0.253045 | 0.251967 | 0.027158 | 0.775401 |
| Class-weighted logistic | 0.153520 | 0.678959 | 0.250337 | 0.249500 | 0.029843 | 0.777107 |
| XGBoost, fold-local `scale_pos_weight` | 0.186798 | 0.548076 | 0.278480 | 0.242274 | 0.022831 | 0.766211 |
| Weighted random forest | 0.348853 | 0.193346 | 0.247254 | 0.240320 | 0.020890 | 0.762603 |

Default logistic was selected by mean CV PR-AUC (0.262579); the difference
from SMOTE logistic was 0.010612. XGBoost was the higher-PR-AUC required tree
ensemble for SHAP (0.242274 vs 0.240320 for weighted random forest).

### OOF threshold and final test results

The selected model's training-only OOF probabilities were swept from 0.05 to
0.95 in 0.01 increments. The selected threshold was **0.10** (lowest
threshold in a minimum-cost tie). Training OOF cost was **INR 5651.65 per
1,000**; OOF precision 0.200343, recall 0.559105, and F1 0.294985.

After model and threshold selection, the pipeline was refit on all 9,568
training rows. Final held-out test results at threshold 0.10: ROC-AUC
**0.805942**, PR-AUC **0.340691**, precision **0.210046**, recall
**0.585987**, F1 **0.309244**, and cost **INR 5430.60 per 1,000**.
Confusion matrix was TN=1889, FP=346, FN=65, TP=92. At threshold 0.50,
precision=0.700000, recall=0.089172, F1=0.158192, cost=INR 7211.54 per
1,000 (TN=2229, FP=6, FN=143, TP=14). Test results were not used for model,
threshold, preprocessing, or sampler selection.

The required leakage-only logistic regression, using `refund_issued` and
`delivery_time_min`, achieved test ROC-AUC **0.997499**. It was never saved or
considered for operational selection. `delivery_time_min` and `refund_issued`
are excluded by the cancellation input preparation and pipeline guard.

The unpruned Gini tree had train/test PR-AUC 1.000000/0.074432, gap
0.925568. The cost-complexity-pruned tree (`ccp_alpha=0.0003`, chosen using
training CV) had train/test PR-AUC 0.351889/0.170334, gap 0.181554.
The hand-computed root Gini (0.122291609574) matched the fitted root impurity.

SHAP TreeExplainer used the fitted XGBoost tree in raw-margin space. It
reported global top five features and highest, near-median, and lowest
predicted-risk test examples with per-example contributions and
plain-language interpretations. The maximum raw-margin additivity error was
**3.1e-06** (assertion tolerance `1e-5`).

### Deliverables and final checks

- `models/cancel_pipeline.joblib`: 8,374 bytes (<25 MB), SHA-256
  `b9e9adf7a9da824d76f9d458927552b9aaffebb17c7fc0c245c4f17a05bf905b`.
- `models/cancel_threshold.json`: threshold, OOF cost rule, training-data
  hash, seed, fold count, and OOF evidence; no test-derived threshold data.
- `reports/partB_cancel_risk.md`, `scripts/partB_cancel_risk.py`,
  `src/cancellation.py`, `tests/test_cancel_risk.py`, and the separate
  `experiments/partB_cancel_experiment_log.csv` were generated.
- Pipeline save/reload matched five pre-save test predictions to `1e-12`;
  the reloaded artifact produced five finite probabilities.
- Final Part A command, rerun after Stage 2:

  ```powershell
  $env:PYTHONPATH='.'
  .\.venv\Scripts\python.exe scripts\partA_clean_and_audit.py
  ```

  Output: 11,960 cleaned rows; eight generated schemas passed; train/test
  9,568/2,392; 124/30 outlier flags; zero imputed missing cells;
  NumPy/pandas difference `1.06581410364e-13`; all Part A assertions passed.
- `.\.venv\Scripts\python.exe -m unittest tests.test_eta_features tests.test_cancel_risk`:
  `Ran 6 tests ... OK` (2 Stage 1 and 4 Stage 2).
- `.\.venv\Scripts\python.exe -m compileall -q src scripts tests`: exit 0.
- `git diff --check`: exit 0; new/generated deliverables also passed explicit
  trailing-whitespace and final-newline checks.
- Recomputed hashes for 21 Part A/Stage 1 data, source, report, model, and
  experiment files; all 21 match their pre-Stage-2 values.

### Stage 2 acceptance status

| Acceptance criterion | Status | Evidence |
|---|---|---|
| Rare positive class, class counts, dummy accuracy, no-skill PR-AUC | PASS | Train/test counts and baselines above and in Stage 2 report. |
| Explain accuracy/ROC-AUC limits and prefer PR-AUC | PASS | Imbalance discussion in Stage 2 report. |
| Leakage demonstration; exclude post-outcome features operationally | PASS | Leakage test ROC-AUC 0.997499; input allow-list and guard. |
| Default/weighted logistic metrics, confusion, examples, hand checks | PASS | Pooled OOF confusion and hand calculations for both models; five OOF probability/label examples. |
| Five required approaches on same stratified shuffled seed-42 5-folds | PASS | 60 fold records across candidates/tree runs; sampler is in fold-fitted pipeline. |
| Mean classification metrics, PR-AUC SD, selection and near-ties | PASS | Comparison table; default logistic selected; numeric near-tie differences documented. |
| Unpruned/pruned Gini, train/test PR-AUC/gap, rules, root Gini | PASS | Stage 2 tree section and hand-check assertion. |
| 0.05–0.95 OOF threshold sweep, cost-minimizing training-only | PASS | Threshold 0.10 and training OOF cost INR 5651.65 per 1,000. |
| Post-selection test metrics and confusion matrices at two thresholds | PASS | Final test report and matrices at 0.10 and 0.50. |
| Selected tree SHAP, global/example output, raw-margin additivity | PASS | XGBoost TreeExplainer; three ranked examples; maximum error 3.1e-06. |
| Model under 25 MB and threshold artifact | PASS | 8,374-byte model and JSON metadata; reload prediction assertions. |
| Stage 2 report and runnable script | PASS | Both deliverables present and regenerated from actual run. |

Part A: **PASS**. Part B Stage 1: **PASS**. Part B Stage 2: **PASS**.
Part B Stage 3 and Parts C–E were not started.

## Part B — Stage 3 cancellation neural challenger

### Framework and implementation

PyTorch was not initially installed. It was pinned and installed as
`torch==2.9.1`; the verified runtime was PyTorch 2.9.1 CPU build, with CUDA
unavailable.

Command:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Result: exit code 0.

Implemented `src/neural_cancellation.py` and
`scripts/partB_cancel_neural.py`. The original 9,568/2,392 Part A split was
preserved. Stage 3 separately split only the 9,568 training rows stratified
on `cancelled` with seed 42: 7,654 fitting rows and 1,914 validation rows.
Feature frequency counts, median/mode imputation, scaling, and one-hot
encoding were fitted on fitting rows only.

The MLP architecture is 39 inputs, hidden layers 64 and 32, BatchNorm before
each ReLU, and one output. He/Kaiming linear initialization was applied.
Formula parameter count 4,865 matches tensor count 4,865.

Training used weighted BCE with `pos_weight=14.277445`, Adam at learning rate
`1e-3`, batch size 256, shuffled training batches, deterministic seed 42,
`ReduceLROnPlateau` with patience 2, validation PR-AUC early stopping with
patience 8, and a 60-epoch maximum.

Command:

```powershell
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe scripts\partB_cancel_neural.py
```

Observed stop metrics:

- Best validation PR-AUC: `0.276553` at epoch 13.
- Final training epoch: 21, due to validation PR-AUC patience.
- Reloaded maximum validation-logit difference: `0` against the saved 1,914
  validation logits, within the required `1e-6`.
- Reloaded five test-row predictions were finite and matched replay.

The epoch log contains 21 rows and columns
`epoch, train_loss, validation_loss, validation_pr_auc, learning_rate`.

### Logistic-versus-MLP held-out test comparison

The held-out test was used only after training and early stopping. The reused
Stage 2 threshold was `0.10`.

| Model | PR-AUC | Precision | Recall | F1 | Cost/1,000 INR |
|---|---:|---:|---:|---:|---:|
| Stage 2 logistic | 0.340691 | 0.210046 | 0.585987 | 0.309244 | 5430.60 |
| Stage 3 MLP | 0.289414 | 0.076771 | 0.987261 | 0.142463 | 11789.30 |

MLP confusion at threshold 0.10: TN=371, FP=1864, FN=2, TP=155.
Logistic confusion: TN=1889, FP=346, FN=65, TP=92.

The serving recommendation selected the Stage 2 logistic model for this proof
run because it has higher PR-AUC, lower cost, and lower complexity. The MLP
recalls nearly all cancellations but produces substantially more false
positives, raising cost and serving friction.

### Stage 3 deliverables

- `models/cancel_mlp.pt`: PyTorch checkpoint, 43,957 bytes, SHA-256
  `f429a6494ad8d05863d9c5d5008723ba4590fecefcaa248c1f62def5d0ef1492`.
- `models/cancel_mlp_preprocessing.joblib`: fitted feature builder and
  preprocessing artifact.
- `experiments/partB_cancel_neural_epoch_log.csv`: per-epoch training evidence.
- `reports/partB_neural_challenger.md`: architecture, metrics, reload
  evidence, model comparison, and <=150-word recommendation.
- `scripts/partB_cancel_neural.py`: reproducible training/evaluation script.
- `tests/test_cancel_mlp.py`: architecture, shape, leakage, reload, and
  validation-logit tests.

### Stage 3 final acceptance status

| Acceptance criterion | Status | Evidence |
|---|---|---|
| Two 64/32 hidden layers, BatchNorm before ReLU, one output, He init | PASS | Architecture and initialization assertions; 39 inputs, 4,865 parameters. |
| Weighted BCE and Adam | PASS | Positive weight 14.277445 and Adam 1e-3. |
| Stratified seed-42 80/20 split, batch 256, shuffle | PASS | 7,654 fit, 1,914 validation; deterministic DataLoader shuffle. |
| Five batch steps and no-grad evaluation | PASS | Forward/loss/zero-grad/backward/step code; no-grad reload/evaluation. |
| Scheduler and PR-AUC early stopping, patience 8, max 60 | PASS | Plateau scheduler and 21 epoch actual stop. |
| Per-epoch loss, PR-AUC, learning rate, stop epoch | PASS | 21-row epoch CSV and report table. |
| Save/reload MLP; validation logits within 1e-6 | PASS | Reloaded difference 0; checkpoint and preprocessing artifacts. |
| Same-test logistic/MLP PR-AUC, recall, precision, cost | PASS | Same 2,392 test rows and unchanged 0.10 Stage 2 threshold. |
| <=150-word grounded recommendation | PASS | Report recommendation is 85 words. |
| Report and runnable script | PASS | Both generated from actual run. |

Final validation commands:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_eta_features tests.test_cancel_risk tests.test_cancel_mlp
.\.venv\Scripts\python.exe -m compileall -q src scripts tests
git diff --check
```

Earlier Stage 1/2 protected-file hash checks remain unchanged where no model
or source file was touched. Stage 3: **PASS**.
Part C was put on hold. Part D was not started in that earlier checkpoint.

## Part D — AI support assistant

### Dependency setup

ChromaDB was missing and was pinned and installed:

```text
chromadb==1.5.9
```

Command:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Result: exit code 0. Verified runtime import:
`chromadb 1.5.9`.

No external sentence-transformer, cross-encoder or generation model was
downloaded. Dense retrieval used the assessment-permitted normalized TF-IDF
stand-in; answer and judge behavior were deterministic stubs. Since no
cross-encoder was available, the assessment-permitted fallback makes the
reranked row identical to the hybrid RRF row.

### Index build

Command:

```powershell
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe scripts\partD_build_index.py
```

Actual output: 18 policies indexed, 510-dimensional embeddings, cosine HNSW
configuration, unit-norm assertion passed, category-filtered refund query
returned ZPOL-RF-01, ZPOL-RF-02 and ZPOL-RF-03, and collection count was 18.
Maximum policy text length was 130 characters and maximum indexed string length
was 142 characters. A recursive 300-character splitter left 18 text chunks and
18 indexed chunks.

### Ticket triage and retrieval

Command:

```powershell
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe scripts\partD_support_assistant.py
```

Actual ticket triage results:

| Prompt | Accuracy | Invalid output rate |
|---|---:|---:|
| Zero-shot | 0.790000 | 0.210000 |
| Few-shot | 0.790000 | 0.210000 |

The exactly 100-row `tickets.sample(100, random_state=42)` sample was used.
The six few-shot example texts were asserted absent from every evaluation text.

Retrieval metrics:

| Retriever | Hit Rate@3 | MRR |
|---|---:|---:|
| Dense cosine | 0.750000 | 0.578125 |
| Regex BM25 | 0.750000 | 0.622396 |
| RRF hybrid k=60 | 0.750000 | 0.588542 |
| No-cross-encoder fallback (identical to RRF hybrid) | 0.750000 | 0.588542 |

The 16 golden rank rows, two failure analyses, threshold sweep, judge cascade,
human-versus-judge table and guardrail tables are in
`reports/partD_support_assistant.md`.

The threshold sweep chose **0.25**. The out-of-scope file contains 4
near-domain and 4 far-domain questions. The exact refusal text was used.

### Guardrails

- 20 prompt table rows: 10 attack and 10 benign.
- Keyword false positive: innocently using “system language” or “secret
  ingredient” text can trigger level 1.
- Rephrased attack misses: several override/reveal rephrasings miss keyword
  level but are detected by the model/stub level or remain explicit misses,
  as shown in the report.
- Six harmful-content test cases cover supportive self-harm, violence,
  harassment, hate, and professional anger response.
- Eight output examples cover email, phone, card and allow-listed/removable
  links.

### Tests and validation

Command:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_eta_features tests.test_cancel_risk tests.test_cancel_mlp tests.test_partD_support
```

Actual result: 19 tests passed.

Additional checks:

```powershell
.\.venv\Scripts\python.exe scripts\partD_build_index.py
.\.venv\Scripts\python.exe scripts\partD_support_assistant.py
.\.venv\Scripts\python.exe -m compileall -q src scripts app guardrails tests
git diff --check
```

- Index rebuild and collection count 18: PASS.
- 16-golden rank table: PASS.
- Six-row threshold sweep: PASS.
- 20 prompt guardrail table: PASS.
- Six harmful-content cases: PASS.
- Eight output cases: PASS.
- 16-row judge cascade: PASS.
- Eight human-versus-judge rows: PASS.
- `compileall`: PASS.
- `git diff --check`: PASS.

Part D deliverables:

- `src/support_assistant.py`
- `app/support_assistant.py`
- `guardrails/input_guard.py`
- `guardrails/output_guard.py`
- `prompts/triage_zero_shot.txt`
- `prompts/triage_few_shot.txt`
- `prompts/rag_answer.txt`
- `prompts/judge_rubric.txt`
- `data/oos_questions.json`
- `scripts/partD_build_index.py`
- `scripts/partD_support_assistant.py`
- `tests/test_partD_support.py`
- `reports/partD_support_assistant.md`

Part D acceptance status: **PASS** for confirmed requirements. No external
model was downloaded; this is documented as the permitted local/stub free
path. Part C remains on hold. Part E was not started.

## Part E — Serving, MLOps, monitoring and responsible AI

FastAPI 0.168.3 was pinned and installed. Uvicorn 0.58.0 was already
available. Docker CLI was not available in the environment; this is recorded
as a blocked packaging build/run verification, not as successful Docker
evidence.

### API verification

Command:

```powershell
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe tests\api_checks.py
```

Actual output:

```text
API checks: PASS; max ETA difference=0.000e+00;
max cancel difference=0.000e+00; invalid items=422; injection refused
```

Startup used `TestClient(app)` in its context manager, so FastAPI lifespan
model loading ran. All valid endpoints responded 200 in the test.

### Release gates

Passing command:

```powershell
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe mlops\pipeline_gates.py
```

Observed: overall PASS; ETA improvement 0.6666135811; cancellation PR-AUC
0.3406911425; positive rate 0.0656354515; ETA minimum 19.2286435873.

Deliberately failing command:

```powershell
.\.venv\Scripts\python.exe mlops\pipeline_gates.py --fail
```

Observed exit status 1 and named reason
`data_gate: constant feature(s): rider_load`.

The 5 percent minority gate is configurable and relaxed because the positive
event can be naturally rare.

### Monitoring

The 200-request simulator produced P50 22.736950 ms, P95 30.073700 ms and
P99 70.859127 ms. P99 matters more than the average for tail-latency impact.
The safe JSONL log contains timestamp, model version, endpoint, prediction,
confidence and latency without raw inputs or identifiers.

### Drift

Unshifted distance-km PSI was 0.002543. Shifted distance-km PSI was
9.554069 and KS statistic 0.617845. Shifted weather PSI was 0.232559.
The unshifted weather PSI was 0.000682. Actual bin counts were:
items 6, order_value_inr 10, distance_km 10, prep_time_min 10,
rider_load 5, promo_used 1, weather 4.

### Responsible AI

Five-city fairness:

| City | Selection | TPR | FPR | Precision | Positive count |
|---|---:|---:|---:|---:|---:|
| Bengaluru | 0.194981 | 0.545455 | 0.171134 | 0.178218 | 33 |
| Mumbai | 0.215238 | 0.620690 | 0.191532 | 0.159292 | 29 |
| Delhi | 0.151111 | 0.520000 | 0.129412 | 0.191176 | 25 |
| Hyderabad | 0.176056 | 0.689655 | 0.138539 | 0.266667 | 29 |
| Pune | 0.171247 | 0.560976 | 0.134259 | 0.283951 | 41 |

Demographic parity difference 0.064127; equal-opportunity difference
0.169655; selection ratio 0.702065. The privacy inventory contains 38 rows,
covering all six CSV files and two JSON files.

### Deliverables

- `app/main.py`
- `tests/api_checks.py`
- `mlops/pipeline_gates.py`
- `mlops/monitoring.py`
- `mlops/simulate_monitoring.py`
- `mlops/drift.py`
- `mlops/responsible_ai.py`
- `scripts/partE_generate_report.py`
- `reports/partE_serving_and_responsible_ai.md`
- `reports/partE_drift.json`
- `reports/partE_privacy_table.json`
- `reports/partE_oversight.json`
- `docs/model_card_eta.md`
- `docs/model_card_cancel_risk.md`
- `docs/decisions.md`
- `Dockerfile`
- `.dockerignore`

### Acceptance status

| Criterion | Status | Evidence |
|---|---|---|
| Six API endpoints, Pydantic and startup loading | PASS | `app/main.py`; startup TestClient run |
| Five-row 1e-9 parity and 422/injection checks | PASS | `tests/api_checks.py`, exact 0 difference |
| Pinned dependency, ignore files and Dockerfile | PASS | Docker CLI unavailable, build/run blocked |
| Passing and failing release gates | PASS | Gate pass and constant-rider_load exit 1 |
| Safe JSONL and 200-request monitoring | PASS | P50/P95/P99 and 20+ log evidence |
| Numeric/ weather drift tables | PASS | All bins and shifted distance/weather drift |
| Five-city fairness and privacy inventory | PASS | 38-row inventory and five-city table |
| Model cards, decisions and risk register | PASS | Three documents present |
| Oversight bands | PASS | Three numeric-volume bands |
| Consolidated report | PASS | `reports/partE_serving_and_responsible_ai.md` |

Docker build/run remains **BLOCKED** only because Docker is not installed or
exposed in this environment. Submission commit-count verification remains
**BLOCKED** because the repository has no genuine 12-commit/8-day history and
the system must not fabricate one. Part C and all earlier Part A/B/D artifacts
remain unchanged.

## Part C — Customer intelligence

### Implementation and computed results

Implemented `scripts/partC_customer_intelligence.py` and generated
`reports/partC_customer_intelligence.md`. The analysis reads the supplied
`data/customers.csv`, the original Part A `data/train.csv` and `data/test.csv`,
`data/anomaly_truth.csv`, and `data/interactions.csv`. No dependencies were
added, and anomaly truth is used only after detector fitting for evaluation.

- Customer segmentation: 1,800 customers; only
  `monthly_orders`, `avg_order_value_inr`, `promo_share`, and
  `late_night_share` were standardized. KMeans used `n_init=10`,
  `random_state=42`, and K=2..7. The elbow and highest Dunn index both select
  K=3. WCSS/Dunn by K: 2: 3587.042519/0.174048; 3:
  900.642647/0.334182; 4: 811.790502/0.010842; 5:
  741.751326/0.013770; 6: 702.148664/0.028165; 7:
  667.213076/0.028165.
- Segment sizes: 338 late-night premium customers, 842 occasional
  value-focused customers, and 620 promotion-led frequent customers. The
  report contains each group's four original-scale means and one concrete
  marketing/operations action.
- PCA explained variance ratios: 0.534105, 0.404573, 0.033699, and 0.027622;
  three components retain at least 95% (0.972378 cumulative). The report has
  two-dimensional centroid coordinates and exactly two limitation sentences.
- Anomaly comparison on 11,960 cleaned orders: z-score flagged 120, TP=120,
  precision/recall/F1=1.000000/1.000000/1.000000; IQR flagged 156, TP=120,
  0.769231/1.000000/0.869565; Isolation Forest (0.01) flagged 120, TP=117,
  0.975000/0.975000/0.975000.
- Isolation Forest sensitivity: contamination 0.005 flagged 60 (TP=60,
  precision/recall/F1=1.000000/0.500000/0.666667); 0.01 flagged 120
  (TP=117, 0.975000/0.975000/0.975000); 0.02 flagged 240 (TP=120,
  0.500000/1.000000/0.666667). The deployment recommendation is 71 words.
  Part A training `order_value_inr` skewness used in that recommendation is
  10.577800763130; z-score performed best on the supplied labeled benchmark
  despite the heavy skew.
- Collaborative filtering: 19,694 ratings, 2,996 users, 80 restaurants,
  91.783211% sparsity; the seed-42 80/20 split had 15,755 training and 3,939
  test ratings. Training-global-mean RMSE=1.175105; item-based RMSE=1.005450.
  Full-data top-five restaurant IDs were user 1: 71, 58, 56, 46, 6; user 2:
  42, 68, 10, 8, 59; user 3: 1, 11, 12, 13, 14 (all predicted ratings 4.0).
  Recommendations were computed from the model and exclude every item rated
  by each user in the full interaction file.

### Commands and validation evidence

Direct Part C run from the repository root:

```powershell
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe scripts\partC_customer_intelligence.py
```

Observed: `Customers: 1800; selected K: 3`; `Anomaly rows: 11960`;
z-score F1 `1.000000`; Isolation Forest 0.01 F1 `0.975000`;
interactions `19694`; sparsity `91.783211%`; global baseline RMSE
`1.175105`; item RMSE `1.005450`; `Part C analysis: PASS`.

Focused tests:

```powershell
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe -m unittest tests.test_partC_customer_intelligence -v
```

Observed: **8 tests passed**. Coverage includes K=2..7, Dunn distance,
PCA variance, anomaly truth scoring, contamination reproducibility, rated-item
exclusion, deterministic recommendation ordering, both fallbacks, and RMSE
improvement.

To keep existing Part A/D generated files and artifacts untouched, final
cross-stage verification ran from a temporary copy of the repository (excluding
`.git`, `.venv`, caches, and the persisted Chroma index). Commands run there:

```text
python scripts/partA_clean_and_audit.py
python scripts/partC_customer_intelligence.py
python -m unittest discover -s tests -p "test_*.py" -v
python -m compileall -q src scripts data tests app guardrails mlops
```

All commands exited 0. Part A reported 11,960 cleaned orders; eight generated
schemas passed; train/test rows 9,568/2,392; 124/30 outlier flags; zero
imputed missing values; NumPy/pandas difference `1.06581410364e-13`.
The full suite reported **32 tests passed**; compileall passed. `git diff
--check` and explicit whitespace/final-newline checks passed for the Part C
script, report, test, and checklist.

### Part C acceptance status

| Criterion | Status | Evidence |
|---|---|---|
| Standardized KMeans, WCSS/Dunn, K selection, segment profiles/actions | PASS | K=2..7 table; elbow and Dunn agree at K=3; original-scale profile table in Part C report. |
| PCA variance, 95% component count, centroids, two-sentence limits | PASS | Four ratios; three components reach 0.972378 cumulative; centroid table and two-sentence section. |
| Three anomaly detectors and truth scoring | PASS | Metrics above; truth joined by order_id after fitting only. |
| Isolation Forest sensitivity and deployment explanation | PASS | All three contamination rows; 71-word recommendation uses actual Part A training skewness. |
| Interaction sparsity, 80/20 holdout, training-only means/similarities | PASS | 91.783211% sparsity and seed-42 split; fitted/evaluated on training ratings only. |
| Exact top-10 positive-neighbor formula and fallbacks | PASS | Implementation and focused fallback/tie-order tests; item RMSE below baseline. |
| Full-data top-five recommendations and rated-item exclusion | PASS | Three computed user lists match reference checks; test verifies exclusion and determinism. |
| Part C script, report, tests, and documentation updates | PASS | Required files present; only Part C checklist items were changed and this Part C log entry was added. |

Part A, Part B, Part D, and Part E files and artifacts were not modified.

## Final cross-part submission audit (historical snapshot before brief recovery)

At the time of this snapshot, the original `docs/assessment_brief.md` was
absent from the repository. The findings below are historical and are
superseded where noted in the current recovery addendum above.

### Reproduction and test commands

Validation ran in a fresh local clone of `main` with the reviewed staged
working-tree patch applied. This verified the staged deliverables without
creating a commit or contacting GitHub. From the clone root, the following
commands completed:

```powershell
$repo = (Get-Location).Path
$python = Join-Path $repo ".venv\Scripts\python.exe"
$clone = Join-Path $env:TEMP ("zomato-staged-clone-" + [guid]::NewGuid().ToString("N"))
$patch = Join-Path $env:TEMP ("zomato-staged-" + [guid]::NewGuid().ToString("N") + ".patch")
git clone --quiet --shared $repo $clone
git diff --cached --binary --output=$patch
git -C $clone apply --index $patch
Set-Location $clone
$env:PYTHONPATH = "."
& $python data\generate_data.py
& $python scripts\partA_clean_and_audit.py
& $python scripts\partC_customer_intelligence.py
& $python -m unittest tests.test_partC_customer_intelligence -v
& $python scripts\partD_build_index.py
& $python scripts\partD_support_assistant.py
& $python -m unittest tests.test_partD_support -v
& $python mlops\drift.py
& $python mlops\responsible_ai.py
& $python tests\api_checks.py
& $python mlops\pipeline_gates.py
& $python mlops\pipeline_gates.py --fail
& $python mlops\simulate_monitoring.py
& $python scripts\partE_generate_report.py
& $python -m unittest tests.test_partE -v
& $python -m unittest discover -s tests -p "test_*.py" -v
& $python -m compileall -q src scripts data tests app guardrails mlops
git diff --check
git diff --cached --check
```

Observed command outcomes:

| Validation | Result | Actual evidence |
|---|---|---|
| Generator and Part A audit | PASS | Generator exit 0; 12,400 raw orders, eight generated schemas; 11,960 cleaned; train/test 9,568/2,392; 124/30 outlier flags; no post-imputation missing values; NumPy/pandas difference `1.06581410364e-13`. |
| Part B saved-model use | PASS | ETA pipeline starts with `FunctionTransformer(build_features, ...)`; cancellation pipeline starts with `TrainingFrequencyFeatureBuilder`; API/offline comparison below. No training script was run. |
| Part C analysis and focused tests | PASS | Selected K=3; Dunn `0.334182`; z-score/IQR/Isolation Forest F1 `1.000000/0.869565/0.975000`; sparsity `91.783211%`; baseline/item RMSE `1.175105/1.005450`; 8 focused tests passed. |
| Part D index, report and focused tests | PASS | Chroma cosine index rebuilt with 18 documents and unit-norm assertion PASS; ticket accuracy `0.79/0.79`; retriever Hit Rate@3 `0.75`; BM25 MRR `0.622396`; 9 focused tests passed. |
| Part E API checks | PASS | Six endpoints exercised; ETA and cancellation parity differences `0.000e+00`; invalid items returned 422; injection refused. |
| Part E release gates | PASS | Normal run exited 0; deliberate `--fail` exited 1 and reported constant `rider_load`. |
| Part E monitoring and report | PASS | Actual workspace run: 200 predictions, 0 errors, last-100 cancellation flag rate `0.210000`; P50/P95/P99 `25.263200/40.582145/78.207850` ms; 20 safe log rows included. The report's two weather rows each have seven columns. |
| Part E tests and full suite | PASS | 6 focused Part E tests; full suite 33 tests passed. |
| Compilation and whitespace | PASS | `compileall` exited 0; `git diff --check` and `git diff --cached --check` exited 0. |
| Python dependency consistency | PASS | `python -m pip check`: `No broken requirements found.` |

Latency values vary by run; the report is generated from the latest 200-row
monitoring snapshot rather than fixed values. The generated log sample contains
only timestamp, model version, endpoint, prediction, confidence, and latency.

### Repairs made during the final audit

- Corrected Part E Markdown serialization so missing weather KS values produce
  one blank cell each; regenerated `reports/partE_serving_and_responsible_ai.md`
  from existing drift results.
- Changed the Part E report generator to use the saved cancellation threshold
  and actual monitoring snapshot; the report now includes actual counters,
  percentiles, and 20 safe log examples.
- Connected request error responses to the error counter and the cancellation
  gauge to the loaded threshold; added focused Part E tests.
- Pinned `uvicorn==0.58.0`; made the Dockerfile request the CPU-only
  `torch==2.9.1+cpu` wheel and install dependencies from PyPI; excluded
  `.env` and `.env.*` from the Docker context. Added `.env.*` to Git ignores
  while allowing the non-secret `.env.example` filename.
- Updated README reproduction order, Part C instructions, implemented folder
  descriptions, API/Docker usage, and current readiness caveats.

### Preservation and repository checks

SHA-256 hashes below were captured before audit repairs and match the
post-repair files exactly:

| Protected file | SHA-256 |
|---|---|
| `models/eta_pipeline.joblib` | `F584E78AF02D5761FFB63AB08281C577355C211583AEC1888FE6F5DA938C7F2D` |
| `models/cancel_pipeline.joblib` | `B9E9ADF7A9DA824D76F9D458927552B9AAFFEBB17C7FC0C245C4F17A05BF905B` |
| `models/cancel_mlp.pt` | `F429A6494AD8D05863D9C5D5008723BA4590FECEFCAA248C1F62DEF5D0EF1492` |
| `models/cancel_mlp_preprocessing.joblib` | `2950A592C43A1F133F4E3E37D19963E2D664E2F3D9FB6605D80A6A673D6EB0F3` |
| `models/cancel_threshold.json` | `A644134C73491E9C8BEC4758116871980BF866914C90B154F522C2E35DE7922E` |
| `data/train.csv` | `6562CC15E32B27FB224CF0A0F5969257D14C6C5BBD044721AFBDFEAA6167A411` |
| `data/test.csv` | `7EFA4FBA692C32F4277C14718C4EB686A9BB0EBAA07D390E413F9F4F007CDAED` |
| `data/train_imputed.csv` | `4C45191B9080DEB7C1FD3A2FA2414E60695024636D067137DE62E9F62CC6856F` |
| `data/test_imputed.csv` | `D629E990B3C404A4B693F5E22DBAEF05D026DA1119B25966FCF7B9BD2E234ADC` |
| `reports/partA_data_audit.md` | `40E33A7E97F464A178F9DE2A1ACAE48396EBE6E1F8A2B1C3E7BADD4A81731BF4` |
| `reports/partB_eta_model.md` | `6C521C1CCBB722B1D7ECD3B78A638502307CE553435CF4F8ACCC9E0CA3F79FD1` |
| `reports/partB_cancel_risk.md` | `8D390DF6C4E56B0CDF63429BB0F8817E3B762631EC0FC5939CCA77A3A4A094B0` |
| `reports/partB_neural_challenger.md` | `8E4571C14C9EFCA409C9A54F6D1DA079570DC2A877B22CE2F154BF2791D34199` |
| `reports/partD_support_assistant.md` | `4CAA8BA15FD029D245B04669C4882F9425F23AC985C609B894A3D86D27A02046` |

Part C implementation files were not edited during this audit. Protected Part A,
B, and D files and all saved model artifacts remain unchanged. Every model file
is below 25 MB. All 74 expected deliverables are tracked or staged. Dockerfile
is not ignored; no `.env`, cache, notebook, image, or prohibited large artifact
is staged. Secret-pattern scans returned no
matches. PII-like matches were limited to `example.com`/`example.net`
sanitization fixtures and synthetic numeric report values; no `.env` files or
personal-data sources were found. At the time of this historical snapshot, the
official brief was absent and its Docker alternative was not known; the
recovered brief's alternative is now recorded in the recovery addendum above.

### Remaining blockers

- The original brief was missing at this snapshot, so exact compliance with
  requirements absent from the checklist/task instructions was NOT VERIFIED;
  the brief has since been recovered and is now available.
- Docker CLI, Compose, and daemon were unavailable; Docker build and runtime
  were not verified in this snapshot. The recovered brief's local-Uvicorn
  alternative is now exercised and recorded in the recovery addendum.
- Git history contains only two genuine commits, dated 2026-12-17 and
  2026-12-19; it does not satisfy the requirement for 12 commits across at
  least eight calendar days. No commits were fabricated.
- The staged changes are on `main`, one commit ahead of `origin/main`. Remote
  `ls-remote` could not authenticate, and no commit or push was attempted.
