# Part E — Serving, MLOps, Monitoring and Responsible AI

## Serving API

`app/main.py` loads the ETA and cancellation pipelines once at startup. It
implements GET `/`, `/health`, `/info` and POST `/predict/eta`,
`/predict/cancel-risk`, `/support/ask`. Pydantic validates item counts,
weather, payment mode and positive distances. The cancellation pipeline
retains no post-outcome fields. Both saved pipelines begin with
`FunctionTransformer(build_features, kw_args=...)`; the cancellation
frequency map is derived from training rows and request-time inputs are
checked for outcome leakage.

Offline/online acceptance: actual ETA and cancellation differences were
**0.000e+00** for five test rows. Invalid item count 0 returned 422 and a
prompt-injection request was refused.

## Release gates

Passing gate: ETA improvement 66.661358%, cancellation PR-AUC 0.340691 against
positive rate 0.065635, and all output labels/ETA values valid.

Deliberate fail: `rider_load` was set to one constant value in the imputed
training copy. The gate exited with status 1 and named
`data_gate: constant feature(s): rider_load`.

The 5% minority-share gate is configurable and relaxed for naturally rare
events because a lower threshold may be appropriate when the positive class
is genuine but uncommon.

## Structured logging and monitoring

The 200-request simulation recorded P50/P95/P99:
**26.417600 / 35.064155 / 56.473813 milliseconds**.
The P99 matters more than the average because it exposes tail latency that
can affect one in a hundred customers.

The log contains timestamp, model version, endpoint, prediction, confidence
and latency only. No raw request body or identifier is logged.

Monitor snapshot: **200** predictions,
**0** errors, and a last-100 cancellation
flag rate of **0.210000**.

Twenty safe JSONL records from the simulation:

| timestamp | model_version | endpoint | prediction | confidence | latency_ms |
| --- | --- | --- | --- | --- | --- |
| 2026-12-20T12:36:19Z | part-e-v1 | /predict/cancel-risk | 0.020013 | 0.020013 | 104.212900 |
| 2026-12-20T12:36:19Z | part-e-v1 | /predict/cancel-risk | 0.188998 | 0.188998 | 29.605200 |
| 2026-12-20T12:36:19Z | part-e-v1 | /predict/cancel-risk | 0.011929 | 0.011929 | 29.654200 |
| 2026-12-20T12:36:19Z | part-e-v1 | /predict/cancel-risk | 0.006812 | 0.006812 | 25.877300 |
| 2026-12-20T12:36:19Z | part-e-v1 | /predict/cancel-risk | 0.540161 | 0.540161 | 22.189900 |
| 2026-12-20T12:36:19Z | part-e-v1 | /predict/cancel-risk | 0.053593 | 0.053593 | 22.261200 |
| 2026-12-20T12:36:19Z | part-e-v1 | /predict/cancel-risk | 0.090662 | 0.090662 | 24.438700 |
| 2026-12-20T12:36:19Z | part-e-v1 | /predict/cancel-risk | 0.042918 | 0.042918 | 27.381300 |
| 2026-12-20T12:36:19Z | part-e-v1 | /predict/cancel-risk | 0.082106 | 0.082106 | 31.616400 |
| 2026-12-20T12:36:19Z | part-e-v1 | /predict/cancel-risk | 0.013569 | 0.013569 | 22.918200 |
| 2026-12-20T12:36:19Z | part-e-v1 | /predict/cancel-risk | 0.136047 | 0.136047 | 20.844000 |
| 2026-12-20T12:36:19Z | part-e-v1 | /predict/cancel-risk | 0.017357 | 0.017357 | 22.576000 |
| 2026-12-20T12:36:19Z | part-e-v1 | /predict/cancel-risk | 0.017182 | 0.017182 | 25.957100 |
| 2026-12-20T12:36:19Z | part-e-v1 | /predict/cancel-risk | 0.122251 | 0.122251 | 25.642400 |
| 2026-12-20T12:36:19Z | part-e-v1 | /predict/cancel-risk | 0.017190 | 0.017190 | 28.507400 |
| 2026-12-20T12:36:19Z | part-e-v1 | /predict/cancel-risk | 0.078444 | 0.078444 | 29.910900 |
| 2026-12-20T12:36:19Z | part-e-v1 | /predict/cancel-risk | 0.019178 | 0.019178 | 24.135700 |
| 2026-12-20T12:36:19Z | part-e-v1 | /predict/cancel-risk | 0.118254 | 0.118254 | 25.152700 |
| 2026-12-20T12:36:19Z | part-e-v1 | /predict/cancel-risk | 0.135502 | 0.135502 | 26.420800 |
| 2026-12-20T12:36:19Z | part-e-v1 | /predict/cancel-risk | 0.017065 | 0.017065 | 23.094900 |

## Drift

Unshifted test table:

| feature | model_feature | ks_statistic | ks_p_value | psi | bin_count | classification |
| --- | --- | --- | --- | --- | --- | --- |
| items | model feature | 0.008048 | 0.999620 | 0.000893 | 6 | no drift |
| order_value_inr | model feature | 0.013273 | 0.886114 | 0.001771 | 10 | no drift |
| distance_km | model feature | 0.014177 | 0.847073 | 0.002543 | 10 | no drift |
| prep_time_min | not a model feature | 0.014361 | 0.832381 | 0.002466 | 10 | no drift |
| rider_load | not a model feature | 0.004769 | 1.000000 | 0.000664 | 5 | no drift |
| promo_used | model feature | 0.008048 | 0.999620 | 0.000000 | 1 | no drift |
| weather | model feature |  |  | 0.000682 | 4 | no drift |

Shifted test table:

| feature | model_feature | ks_statistic | ks_p_value | psi | bin_count | classification |
| --- | --- | --- | --- | --- | --- | --- |
| items | model feature | 0.008048 | 0.999620 | 0.000893 | 6 | no drift |
| order_value_inr | model feature | 0.013273 | 0.886114 | 0.001771 | 10 | no drift |
| distance_km | model feature | 0.617845 | 0.000000 | 9.554069 | 10 | significant drift |
| prep_time_min | not a model feature | 0.014361 | 0.832381 | 0.002466 | 10 | no drift |
| rider_load | not a model feature | 0.004769 | 1.000000 | 0.000664 | 5 | no drift |
| promo_used | model feature | 0.008048 | 0.999620 | 0.000000 | 1 | no drift |
| weather | model feature |  |  | 0.232559 | 4 | significant drift |

The shifted copy produced significant distance-km PSI **9.554069** and
significant weather PSI **0.232559**. The unshifted comparison had no
significant drift above 0.2.

Retraining policy: retrain if significant PSI/KS drift persists for a full
monitoring window or a major model performance metric drops. Otherwise
continue monitoring features in the monitor band and validate new data before
release.

## Fairness

Five-city selected-threshold fairness table:

| city | selection_rate | true_positive_rate | false_positive_rate | precision | actual_positives | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 0.194981 | 0.545455 | 0.171134 | 0.178218 | 33 | 402 | 83 | 15 | 18 |
| Mumbai | 0.215238 | 0.620690 | 0.191532 | 0.159292 | 29 | 401 | 95 | 11 | 18 |
| Delhi | 0.151111 | 0.520000 | 0.129412 | 0.191176 | 25 | 370 | 55 | 12 | 13 |
| Hyderabad | 0.176056 | 0.689655 | 0.138539 | 0.266667 | 29 | 342 | 55 | 9 | 20 |
| Pune | 0.171247 | 0.560976 | 0.134259 | 0.283951 | 41 | 374 | 58 | 18 | 23 |

Demographic parity difference:
**0.064127**.
Equal-opportunity difference:
**0.169655**.
Selection ratio:
**0.702065**; below 0.80, so it is flagged.
City positive counts range from 25 to 41, so TPR/precision estimates are
uncertain. One mitigation is threshold calibration or human review with
post-release monitoring; trade-off: higher false-negative or false-positive
cost and more operational workload.

## Privacy

Pseudonymisation replaces identifying values with reversible or keyed tokens;
anonymisation removes or irreversibly generalizes identifiers. Prediction logs
should not store raw identifiers; a random request/session identifier may be
pseudonymised only if required for debugging.

Privacy inventory file:
`reports/partE_privacy_table.json`

Rows: **38** across six CSV files and two JSON files.

## Oversight bands

Threshold 0.10 is the Stage 2 cost-selected threshold; 0.50 is the conventional
comparison threshold.

| band | range | action | orders_per_1000 | cost_implication |
| --- | --- | --- | --- | --- |
| low risk | p < 0.10 | no action | 816.889632 | No screening cost; false negatives remain at baseline risk |
| medium risk | 0.10 <= p < 0.50 | proactive confirmation message | 174.749164 | 15 INR expected false-positive cost; 120 INR false-negative cost |
| high risk | p >= 0.50 | human support call | 8.361204 | Highest human-review cost; reduces false negatives |

## Packaging

`Dockerfile` starts a slim Python 3.11 image, installs requirements before
copying source code, and starts Uvicorn on 8000. Docker CLI 29.10.2 is
installed, but Docker Engine is unavailable because the
`dockerDesktopLinuxEngine` named pipe is missing. Therefore no image build or
container run is claimed; the local-Uvicorn fallback is recorded in the
verification log.
The Dockerfile installs the CPU-only PyTorch wheel from the explicit CPU
package index.

## Documentation

- `docs/model_card_eta.md`
- `docs/model_card_cancel_risk.md`
- `docs/decisions.md`
- `tests/api_checks.py`
- `mlops/pipeline_gates.py`
- `mlops/monitoring.py`
- `mlops/drift.py`
- `mlops/responsible_ai.py`
