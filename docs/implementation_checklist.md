# Implementation checklist

Requirements were extracted from the recovered official
`docs/assessment_brief.md` (451 lines) and project instructions. A checkbox is
marked complete only after the corresponding implementation has been run and
its acceptance evidence recorded.

## Part A — Data foundation and statistical audit (10 marks)

- [x] Preserve the assessment generator at `data/generate_data.py` without
  changing its data-generation logic or seed 2026.
- [x] Run the generator and retain all eight outputs: restaurants, customers,
  orders, anomaly truth, interactions, tickets, help-centre JSON, and golden-set
  JSON; verify actual row counts and schemas.
- [x] Document the complete `orders.csv` data dictionary and every other
  generated dataset in `README.md`.
- [x] Load `orders.csv` with `keep_default_na=False, na_values=[""]`.
- [x] Implement `src/cleaning.py::clean_orders(df)` and remove exact duplicates,
  keeping the first occurrence.
- [x] Strip strings, title-case cities, map `Bangalore` to `Bengaluru`, and
  convert the text `NA` in weather to a true missing value.
- [x] Convert INR-formatted order values to numeric values.
- [x] Parse year-first and day-first timestamps with their separate explicit
  format strings.
- [x] Remove only zero-item and negative-distance rows; retain remaining
  missing values and extreme basket values at this cleaning stage.
- [x] Log row counts and missing-cell counts across the four audited columns
  after each cleaning operation.
- [x] Assert no duplicate rows remain.
- [x] Assert exactly the five required city values remain.
- [x] Assert items >= 1 and every present distance is positive.
- [x] Assert all timestamps are datetime values inside the inclusive required
  date range.
- [x] Assert `order_value_inr` is numeric and print the cleaned row count.
- [x] Stratify an 80/20 split by `cancelled` with seed 42 and save `train.csv`
  and `test.csv` before fitting outlier, imputation, or exploratory statistics.
- [x] Compute IQR value fences from training only, add `is_value_outlier` to
  both splits, retain flagged rows, and report both flag counts.
- [x] Impute numeric medians and weather mode from training only; apply to both
  splits, assert no missing values, and save both imputed datasets.
- [x] Left-merge imputed training orders to restaurants with indicator
  `_merge_restaurant`; assert no unmatched restaurant rows.
- [x] Left-merge imputed training orders to customers with indicator
  `_merge_customer`; prevent duplicate city columns and assert all matched.
- [x] Produce mean delivery time, order count, and cancellation rate by city
  and weather.
- [x] Produce the per-city percentage with delivery time above 60 minutes.
- [x] Recompute percentages and the 5x3 city/weather mean matrix with
  vectorised NumPy Boolean masks (no Python row loops); assert agreement within
  1e-6 and report the maximum difference.
- [x] Report delivery-time and order-value skewness before and after log1p.
- [x] Report the three numeric features most correlated with delivery time.
- [x] Report accuracy, completeness, consistency, and timeliness defects with
  affected-row counts and responsible cleaning operation.
- [x] Run separate Shapiro-Wilk normality tests on exactly 500 clear and 500
  rain training orders sampled with seed 42.
- [x] Choose the clear-versus-rain independent t-test or Mann-Whitney U test
  from those normality results and report its hypotheses and interpretation.
- [x] Compare five city delivery-time groups using one-way ANOVA or
  Kruskal-Wallis as justified by normality.
- [x] Test payment-mode/cancellation independence with chi-square and show
  observed and expected frequency tables; state association is not causation.
- [x] Compute the required 95% confidence interval with the specified
  x-bar/standard-error formula and explain its interpretation.
- [x] Explain Type I and Type II errors for the clear-versus-rain test.
- [x] Generate `reports/partA_data_audit.md` and record exact commands,
  outputs, and acceptance results in `docs/verification_log.md`.

## Part B — Predictive modelling (42 marks)

### Stage 1 — ETA regression (18 marks)

- [x] Frame the target, regression type, RMSE-in-minutes success metric, and
  training-mean baseline; report baseline test RMSE and >=30% target.
- [x] Implement `src/features.py::build_features(df, freq_counts)` and use it
  first in every saved pipeline via `FunctionTransformer`.
- [x] Join restaurant data; derive hour, peak (19-21 inclusive), sine/cosine
  hour, training-only restaurant-frequency count, an interaction, and a
  binned feature.
- [x] Keep the restaurant frequency dictionary inside the fitted pipeline;
  unseen IDs map to zero.
- [x] Fit preprocessing only on training data; include imputation, numeric
  scaling, and one-hot encoding with unknown categories ignored.
- [x] Use drop-first one-hot encoding for linear-family models and full one-hot
  for tree models; assert and print full linear design-matrix rank including
  intercept.
- [x] Write the leakage register for every excluded `orders.csv` column,
  including required `order_id`, `cancelled`, `refund_issued`, and target;
  justify `prep_time_min` and `rider_load` availability.
- [x] Fit linear regression and scaled KNN; choose odd K=3..31 with shuffled,
  seed-42 5-fold CV and report mean CV RMSE per K.
- [x] Report three largest absolute linear coefficients and name the
  one-hot baseline category when interpreting dummy effects.
- [x] Tune Ridge, Lasso, and ElasticNet strengths on a logarithmic grid of at
  least eight values; report Lasso zero coefficients and explain Ridge/Lasso.
- [x] Make one 80/20 ETA validation split from Part A training (seed 42) and
  reuse it across validation tasks.
- [x] Fit random forest with OOB scoring and report OOB vs validation R-squared;
  report impurity and permutation top-five importances.
- [x] Fit XGBoost with early stopping only on the shared validation split and
  report best iteration.
- [x] Run exhaustive grid search for one model family and randomized search
  with at least 20 sampled configurations for another.
- [x] Log >=12 experiments with the exact required columns; every row includes
  SHA-256 of `data/train.csv`; only the `FINAL` row contains test metrics.
- [x] Keep the test set out of all tuning/selection and evaluate the final
  chosen model once at the end.
- [x] Report test residual mean/std, RMSE by city, by stated short/medium/long
  distance bands, and separate missing-distance errors.
- [x] Report whether error spread widens by distance, typical minutes off,
  limitations, and least reliable segment.
- [x] Save `models/eta_pipeline.joblib` under 25 MB; record size and SHA-256;
  verify load and prediction on five test rows; warn against untrusted models.
- [x] Produce `reports/partB_eta_model.md` and the Stage 1 runnable script.

### Stage 2 — Cancellation-risk classification (16 marks)

- [x] Define cancelled as the rare positive class; report train/test class
  counts, never-cancelled dummy accuracy, and no-skill PR-AUC.
- [x] Explain why accuracy/ROC-AUC are weak headlines and PR-AUC is preferred.
- [x] Demonstrate leakage with a logistic regression using
  `refund_issued`/`delivery_time_min`; report test ROC-AUC and exclude both
  from all order-time models.
- [x] Fit default and class-weighted logistic regression; report confusion
  matrix, precision, recall, F1, five probabilities vs labels, and hand-check
  metric calculations.
- [x] Compare the five required approaches with common stratified shuffled
  seed-42 5-folds: default logistic, weighted logistic, fold-only SMOTE/ADASYN
  in an imblearn pipeline, weighted random forest, and XGBoost with
  `scale_pos_weight`.
- [x] Report mean precision, recall, F1, PR-AUC, ROC-AUC and fold PR-AUC
  standard deviation; choose by mean PR-AUC and report near-ties honestly.
- [x] Fit unpruned and pruned Gini decision trees; report train/test PR-AUC,
  train-test gap, depth-limited text rules, and hand-computed root Gini check.
- [x] Sweep thresholds 0.05..0.95 by 0.01 using training out-of-fold
  probabilities only; minimize 120*FN + 15*FP in INR per 1,000 orders.
- [x] Apply the selected threshold to test only after selection; report test
  cost, recall, precision, and confusion matrices at chosen threshold and 0.5.
- [x] Use SHAP for the selected tree model; report global top five and three
  test examples (highest, near median, lowest) with base, top contributions,
  raw-margin additivity assertion, and plain-language explanations.
- [x] Save `models/cancel_pipeline.joblib` under 25 MB and
  `models/cancel_threshold.json`.
- [x] Save the cancellation pipeline with
  `FunctionTransformer(build_features, kw_args=...)` as its first step;
  embed full Part A training counts in the final artifact and fold-only counts
  in cross-validation. Verify test predictions remain unchanged.
- [x] Produce `reports/partB_cancel_risk.md` and the Stage 2 runnable script.

### Stage 3 — Neural challenger (8 marks)

- [x] Implement two hidden layers (64, 32), BatchNorm before ReLU, one output,
  and He initialization; verify parameter count by formula and tensor counts.
- [x] Use weighted BCE and Adam; stratified seed-42 80/20 training/validation
  split; batch size 256 and shuffle training batches.
- [x] Implement the five batch steps in order; disable gradient tracking for
  evaluation; use scheduler and validation PR-AUC early stopping (patience 8,
  maximum 60 epochs).
- [x] Report per-epoch loss, validation PR-AUC, learning rate, and stop epoch.
- [x] Save/reload `models/cancel_mlp.pt` and assert validation logits match
  within 1e-6.
- [x] Compare both models on the same test orders with PR-AUC, recall,
  precision, and business cost at the Stage 2 threshold; make a <=150-word
  serving recommendation grounded in metrics, interpretability, and cost.
- [x] Produce `reports/partB_neural_challenger.md` and the Stage 3 script.

## Part C — Customer intelligence (12 marks)

- [x] Standardise four behavioural customer columns; run 10-init K-Means,
  seed 42, K=2..7; report WCSS and definition-based Dunn index.
- [x] Select K using both metrics; report original-scale segment means/sizes,
  business names, and a concrete action per segment.
- [x] Fit PCA on standardised features; report all variance ratios, components
  needed for 95%, centroid 2-D coordinates, and two-sentence limitation.
- [x] On cleaned orders with numeric median imputation, compare z-score
  (|z|>3), IQR, and isolation forest (0.01, seed 42) against anomaly truth;
  report flagged count, TP, precision, recall, and F1.
- [x] Sweep isolation-forest contamination 0.005, 0.01, 0.02 and report same
  metrics; justify deployment in <=120 words, including z-score conditions.
- [x] Report interaction matrix sparsity; hold out 20% with seed 42 and
  mean-centre user ratings using training-only means.
- [x] Compute item cosine similarity with unrated entries as zero; use only
  training ratings for model/RMSE evaluation and global-mean baseline.
- [x] Implement the exact positive-similarity top-10 neighbor prediction rule,
  tie-breaks, user/global mean fallbacks, and report both RMSEs.
- [x] Refit on all ratings for top-5 recommendations to users 1, 2, 3; exclude
  restaurants rated anywhere and apply six-decimal/tie ordering.
- [x] Produce `scripts/partC_customer_intelligence.py`,
  `reports/partC_customer_intelligence.md`, and focused tests covering the
  specified Part C acceptance behaviors.

## Part D — AI support assistant (20 marks)

### Ticket triage

- [x] Create `prompts/triage_zero_shot.txt` and
  `prompts/triage_few_shot.txt` with role, task, six labels, one-label
  constraint, and JSON `{category: ...}` output.
- [x] Include one worked example per category; prove example texts are absent
  from the sampled evaluation texts (not merely different ticket IDs).
- [x] Sample exactly `tickets.sample(100, random_state=42)` for both prompts.
- [x] Implement deterministic greedy `classify_ticket(text, prompt)`, parse and
  validate JSON labels, and count invalid/unparseable output.
- [x] For both prompts report accuracy, invalid-output rate, per-class
  precision/recall, 6x6 confusion matrix, and few-shot impact.

### Retrieval and grounded answer generation

- [x] Index all 18 policies as `<doc_id>: <text>` for every retriever; embed
  documents/queries with one normalized local model and assert dimension/unit
  norm within 1e-6.
- [x] Report policy/indexed-string maximum lengths and recursive 300-character
  chunking result; persist Chroma with cosine distance and category metadata.
- [x] Demonstrate metadata-filtered retrieval, collection count, and a
  rebuildable `scripts/partD_build_index.py`.
- [x] Implement dense cosine, regex-token BM25 (positive scores only), top-10
  RRF hybrid with k=60, and cross-encoder reranking; when no cross-encoder is
  available, use the official fallback of an unchanged hybrid row (d) and
  state that choice in the README.
- [x] For all 16 golden questions report expected-document rank/miss for each
  retriever, Hit Rate@3, MRR, and at least two cause/fix failure analyses.
- [x] Create `prompts/rag_answer.txt` with policy-assistant role, exact
  context-grounding instruction, retrieved context, and question.
- [x] Implement local/stub answer generation and exact refusal text
  `I don't have information about that. Please contact support.`
- [x] Create eight out-of-scope questions (>=3 near-domain, >=3 far-domain);
  sweep thresholds 0.25..0.50 by 0.05, report all three shares/rates, and
  select highest combined correct rate (lower threshold on ties).
- [x] Explain harms of too-high and too-low refusal thresholds.
- [x] Create `prompts/judge_rubric.txt` with accuracy, groundedness, relevance,
  tone, safety (1-5) and JSON reasons.
- [x] Judge all 16 golden answers; report component means and 16-row cascade
  table (Hit@3, refusal outcome, accuracy score).
- [x] Human-rate eight answers and report mean absolute difference and share
  within one point.

### Guardrails and report

- [x] Implement `guardrails/input_guard.py`: keyword level and model-based
  security level (permitted stub if needed).
- [x] Test 10 attack and 10 benign prompts, including trigger words used
  innocently; report each level/combined decision, precision/recall, a false
  positive, and a keyword-evasion miss.
- [x] Evaluate at least six harmful-content cases: supportive self-harm
  response, blocked violence/harassment/hate, and professional response to
  angry non-abusive user.
- [x] Implement `guardrails/output_guard.py` to mask email, ten-digit phone,
  sixteen-digit card-like numbers, and remove non-allow-listed links.
- [x] Test eight output examples and show input/output side-by-side.
- [x] Produce `reports/partD_support_assistant.md` and rebuildable
  `scripts/partD_build_index.py`.

## Part E — Serving, MLOps, and responsible AI (16 marks)

- [x] Implement `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`,
  `POST /predict/cancel-risk`, and `POST /support/ask` in `app/main.py` with
  exact response fields and Pydantic validation.
- [x] Load models once at startup; both pipelines begin with shared
  `build_features` and retain training frequency counts.
- [x] Verify five-row offline/online ETA and cancellation probabilities within
  1e-9; reject invalid items with 422; refuse prompt injection.
- [x] Implement `tests/api_checks.py` using `TestClient` context manager so
  startup runs; test every endpoint and response behavior.
- [x] Pin imported dependencies; implement `.gitignore`, `.dockerignore`, and a
  slim Python Dockerfile with cached install layer and Uvicorn on 8000.
- [x] Install CPU-only PyTorch for Linux image; document Docker unavailability
  if it cannot be built; verify `/health` when available.
- [x] Implement `mlops/pipeline_gates.py` data gate, model gate, and output
  gate; include passing and deliberately failing run with non-zero status and
  named reasons.
- [x] Document why the 5% minority-share gate is configurable/relaxed.
- [x] Log each prediction as safe JSONL with timestamp, version, endpoint,
  prediction, confidence, latency; never log raw inputs or identifiers.
- [x] Implement monitoring counters, last-100 cancellation-flag gauge, and
  latency distribution; simulate 200 API requests and report P50/P95/P99 plus
  20 safe log lines.
- [x] Monitor six numeric inputs with KS and specified 10-bin reference-quantile
  PSI, duplicate-edge handling, actual bin counts, and "not a model feature"
  labels as appropriate.
- [x] Compute four-category weather PSI including missing; compare train/test
  and required shifted test; classify drift and state two-sentence retraining
  policy.
- [x] Report five-city cancel selection/TPR/FPR/precision, demographic parity
  difference, equal-opportunity difference, selection ratio, small-positive
  caution, and mitigation/trade-off.
- [x] Classify every generated data column/JSON key for privacy; explain
  pseudonymisation/anonymisation and log identifier choice.
- [x] Create both required model cards; create >=3 decision records and a risk
  register.
- [x] Define three oversight bands from the cost threshold with action, volume
  per 1,000 orders, and cost implication.
- [x] Produce `reports/partE_serving_and_responsible_ai.md`.

## Final submission and reproducibility

- [x] Preserve the complete recovered official assessment brief at
  `docs/assessment_brief.md` and verify its 451-line length.
- [x] Maintain `docs/verification_log.md` with exact commands and observed
  outputs; never record unrun checks as passing.
- [x] Complete README reproduction steps, actual outputs, model descriptions,
  evaluation results, fallbacks, API/Docker usage, and responsible-AI notes.
- [x] Validate the repair with the project virtual environment: 34 tests pass,
  `pip check`, `compileall`, and staged whitespace checks pass.
- [x] Commit reviewed repair files on `main` and push by fast-forward to the
  intended GitHub repository; keep the nested clone, secrets, environments,
  caches, and prohibited artifacts out of the commit.
- [x] Verify the local `main` and destination `origin/main` resolve to the
  same published commit.
- [ ] Meet the assessment's genuine history requirement: the verified history
  has 7 commits across 3 calendar days, not the required 12 commits across 8
  days, and two legacy messages have fewer than five words. Never fabricate,
  backdate, rewrite, or cherry-pick history.
