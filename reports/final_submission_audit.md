# Final Submission Audit — Zomato Order Intelligence Platform

**Audit date:** 2026-12-20
**Overall readiness:** **NOT READY**

The five-part implementation and reports are present and validated. The
official brief was recovered and verified at 451 lines. A cancellation-pipeline
artifact defect was repaired without retraining, and the repaired work was
pushed to the intended GitHub repository. Submission readiness remains
**NOT READY** because the genuine commit-history requirement fails. Docker
image build/runtime validation is also blocked because the Docker Engine is
unavailable; the brief's local-Uvicorn alternative was run successfully.

## Status by assessment part

| Part | Status | Evidence and result |
|---|---|---|
| A — Data foundation and statistical audit | PASS | Generator and audit ran in a disposable clone to protect the root data. 12,400 raw orders, 11,960 cleaned, 9,568/2,392 train/test, 124/30 outlier flags, zero missing values after imputation, and pandas/NumPy maximum difference `1.06581410364e-13`. Eight generated schemas were checked. |
| B — Predictive modelling | PASS | Existing ETA/cancellation and neural-challenger results and artifacts were retained. Cancellation saved pipeline now begins with the required shared `FunctionTransformer`; 2,392 held-out predictions matched the old artifact exactly. No model was retrained. |
| C — Customer intelligence | PASS | K=3 selected for 1,800 customers; Dunn `0.334182`; Isolation Forest F1 `0.975000`; interaction sparsity `91.783211%`; global/item RMSE `1.175105/1.005450`. Three top-five lists match the reference checks. |
| D — Support assistant | PASS | Index rebuilt with 18 documents and unit-norm assertion PASS. Hit Rate@3 `0.75`; Hybrid/fallback MRR `0.588542`; BM25 MRR `0.622396`. Triage, grounding, guardrail and judge evidence is in the Part D report. |
| E — Serving, MLOps and responsible AI | PASS | API parity differences `0.000e+00`; invalid input returned 422; injection refused. Passing and deliberate failing release gates behaved as expected. The 200-request run had 0 errors and P50/P95/P99 `26.417600/35.064155/56.473813` ms. Numeric/weather drift, fairness, privacy, model cards, decisions and oversight are reported. The Docker-specific limitation is listed separately below. |

## Requirement-by-requirement audit

| Requirement | Required evidence | Actual file or command | Status | Exact reason / recommended fix |
|---|---|---|---|---|
| Original assessment brief | Complete authoritative instructions | `docs/assessment_brief.md`; 451 lines | PASS | Recovered document exists and its full line count was verified. |
| README, checklist, verification log and reports | Match the brief; no conflicting instructions or stale status | `README.md`, `docs/implementation_checklist.md`, `docs/verification_log.md`, `reports/partA_data_audit.md` through `reports/partE_serving_and_responsible_ai.md` | PASS | Reconciled reproduction order, folder descriptions, Part C status, current test outputs, published repository and remaining blockers. |
| Part A generator/data | Original generator; generated schemas and row counts | `data/generate_data.py`; disposable-clone Part A audit | PASS | Generator logic was not modified; raw count 12,400 and required schemas verified. |
| Part A cleaning/statistical criteria | Cleaning order/logs, type/date corrections, assertions, split, outliers, imputation, joins, NumPy comparison and report tables | `src/cleaning.py`, `scripts/partA_clean_and_audit.py`, `reports/partA_data_audit.md` | PASS | Audit exited successfully in a disposable clone; root datasets/splits were not regenerated. |
| Part B ETA, cancellation and neural challenger | Leakage-safe feature building, training-only selection, test metrics, saved models and evidence | `src/`, `scripts/partB_*.py`, `models/`, Part B reports, full test suite | PASS | Existing models/results were retained. Full expensive model-training scripts were not rerun; artifact reload, parity, tests and a two-fold cancellation CV smoke check passed. |
| Part C clustering/PCA/anomalies/recommendations | K=2–7, Dunn, profiles/actions, PCA, anomaly/sensitivity, CF metrics and deterministic recommendations | `scripts/partC_customer_intelligence.py`, Part C report and focused tests | PASS | Script results and required reference recommendation lists are present; item RMSE is below baseline. |
| Part D triage/retrieval/guardrails | Both prompts, 100-ticket evaluation, retrieval variants, thresholds, safety and judge comparisons | `app/`, `guardrails/`, `scripts/partD*`, Part D report and tests | PASS | Rebuild/evaluation and tests passed; the permitted fallback is documented. |
| Part E API/models/dependencies | Endpoints, Pydantic validation, API/offline parity, feature-first pipelines, direct pinned Uvicorn, CPU PyTorch Docker install | `app/main.py`, `models/`, `requirements.txt`, `Dockerfile`, `.dockerignore`, `tests/api_checks.py` | PASS | Direct Uvicorn pin and CPU-only Docker install are present. API checks passed. |
| Part E gates, logs, metrics, drift and Responsible AI | Pass/fail gates, 200 requests, drift tables, five-city fairness, privacy inventory, model cards, records and oversight | `mlops/`, Part E report, verification log | PASS | Actual passing and deliberate failing gate runs and report values are recorded. |
| Docker image build and container runtime | Build existing Dockerfile; run container; probe health/API | `docker info`, `docker build`, Docker runtime | BLOCKED | Docker CLI 29.10.2 exists, but Docker Engine's `dockerDesktopLinuxEngine` named pipe is unavailable and Docker Desktop could not be started. No Docker build/container success is claimed. The official local-Uvicorn alternative passed `/health`, `/`, and `/info`. |
| Git ignore/tracked deliverables/secrets | Dockerfile tracked; deliverables included; no secrets, environments or caches staged | `git ls-files`, `git check-ignore -v Dockerfile`, staged file list | PASS | Dockerfile is tracked and not ignored. No `.env`, credentials, virtualenv, cache or notebook was staged. The nested clone was deliberately excluded and left untouched. |
| Protected data/model artifacts | Compare pre-repair and post-repair hashes; preserve working models | Git-normalized `git hash-object --path` comparison and saved artifact checks | PASS | All tracked Part A data and unchanged models match their pre-repair blobs. The cancellation pipeline alone was intentionally rewrapped without retraining; its 2,392 held-out predictions are unchanged. No model exceeds 25 MB. |
| Genuine history requirement | At least 12 commits, at least 8 distinct days, Dec 1–20 2026, each message at least 5 meaningful words | `git log main --format='%H %aI %an %s'` | FAIL | Seven genuine commits span only Dec 17, 19 and 20. Two legacy messages are `Initial commit` (two words). Never fabricate, backdate or rewrite commits. |
| Correct GitHub repository and publication | Intended destination, normal push, matching local/remote main | `git remote -v`; `git fetch origin main`; `git rev-parse main origin/main` | PASS | Old remote is preserved as `legacy`; `origin` is the intended destination. The validated repair and audit documentation were pushed normally, and local/remote refs matched after fetch. |

## Verification results

| Command or check | Status | Actual result |
|---|---|---|
| `.\.venv\Scripts\python.exe -m pytest -q` | PASS | 34 passed in 15.40s. |
| Part B cancellation focused tests | PASS | 5 passed; feature transformer, saved structure, parity and leakage rejection covered. |
| Part C focused tests | PASS | 8 passed, including clustering, Dunn, PCA, truth scoring, recommendations, fallbacks and RMSE comparison. |
| Part D focused tests | PASS | 9 passed. |
| Part E focused tests | PASS | 6 passed. |
| Part A generation/audit in disposable clone | PASS | 12,400 raw; 11,960 cleaned; zero post-imputation missing; schemas and numerical comparison passed. |
| Part D retrieval rebuild/evaluation in disposable clone | PASS | 18 documents, unit norm PASS; retrieval metrics recorded above. |
| Part E API checks | PASS | Exact parity; invalid request 422; prompt injection refused. |
| Part E release gates | PASS | Normal run exited 0; `--fail` exited 1 and identified constant `rider_load`. |
| Local-Uvicorn Docker alternative | PASS | `/health`, `/`, `/info` returned expected responses; validation process was stopped and port 8000 was clear. |
| `.\.venv\Scripts\python.exe -m pip check` | PASS | `No broken requirements found.` |
| `.\.venv\Scripts\python.exe -m compileall -q src scripts data tests app guardrails mlops` | PASS | Exit 0. |
| `git diff --check` and `git diff --cached --check` | PASS | No whitespace errors. |
| Docker build/container | BLOCKED | Docker Engine unavailable; no build/run was attempted or claimed as passing. |

The system `C:\Python313\python.exe` does not have pytest installed. The
project virtual environment is the verified interpreter; it has the pinned
development dependency and passes the full suite.

## Protected artifact hashes

The original cancellation pipeline SHA-256 was
`B9E9ADF7A9DA824D76F9D458927552B9AAFFEBB17C7FC0C245C4F17A05BF905B`; the
repaired pipeline SHA-256 is
`09264256F6C7BCDC1CF24CE686452D3780994449EA1EDBB2B56184E67CD8B2A3`.
The classifier/preprocessor were retained and no retraining occurred. The
maximum absolute probability difference over all 2,392 held-out rows was
`0.000e+00`. ETA model, neural model/preprocessor, cancellation threshold and
all tracked data files are unchanged from the pre-repair baseline.

## Git, remote and history

**Branch:** `main`
**Destination:** `https://github.com/nipun1508/Capstone-project-Zomato-Order-Intelligence-Platform`
**Push method:** normal fast-forward; no force push
**Remote verification:** local `main` and fetched `origin/main` matched after publication. The former origin is retained under `legacy`.

The history contains seven genuine commits across three distinct dates
(2026-12-17, 2026-12-19, 2026-12-20). Its six pre-audit-documentation commits
are:

| Commit | Date | Author | Message |
|---|---|---|---|
| `00b632da89934ee36d6950156c0a29a52c018b61` | 2026-12-17 | nipun1508 | Initial commit |
| `1e2415f24e570376915dab54b3d26a06d4c090f7` | 2026-12-19 | NIPUN I | Add Zomato Order Intelligence Platform deliverables |
| `8fa6dc407e843def882b7494384805bd40530a18` | 2026-12-19 | nipun1508 | Initial commit |
| `acc8e86be547d8b5bf33c6e078ffbeaa216d273b` | 2026-12-19 | NIPUN I | Publish complete Zomato intelligence platform deliverables |
| `db7e3f644db00720e0446eed7346be642b20f282` | 2026-12-19 | NIPUN I | Merge new repository initial history |
| `e79f2899405ba86b51f7c2995e542a22e1bb770b` | 2026-12-20 | NIPUN I | Correct cancellation pipeline and record validation |

The seventh commit is the final audit-documentation follow-up containing this
report. The history does not meet 12 commits across 8 days; two messages fail
the minimum five-word requirement. This is a genuine submission blocker and
must not be "fixed" by fabricated, backdated, rewritten, or cherry-picked
history.

## Repairs made

- Corrected the saved cancellation pipeline to use the assessment-required
  shared `FunctionTransformer(build_features, ...)` without retraining.
- Added fold-specific restaurant-frequency feature maps and leakage rejection
  for cancellation validation.
- Added focused cancellation pipeline regression coverage.
- Added pinned development test dependency `pytest==9.2.0`.
- Reconciled the README, Part B and Part E reports, implementation checklist,
  and verification log with actual evidence.
- Preserved the original remote as `legacy` and published to the requested
  repository's `main` using a normal fast-forward push.
- Excluded the nested clone, secrets, environments, caches, and unnecessary
  generated files from staging.

## Remaining blockers and exact next actions

1. **Commit history — FAIL and not honestly repairable for this deadline.**
   No Git command should be run to alter or fabricate history. Report this
   limitation to the assessor.
2. **Docker — BLOCKED by unavailable Engine.** If Docker becomes available,
   from the repository root run:

   ```powershell
   docker info
   docker build -t zomato-order-intelligence .
   docker run --rm -d --name zomato-order-intelligence -p 8000:8000 zomato-order-intelligence
   Invoke-RestMethod http://127.0.0.1:8000/health
   Invoke-RestMethod http://127.0.0.1:8000/
   Invoke-RestMethod http://127.0.0.1:8000/info
   docker stop zomato-order-intelligence
   ```

   These commands have **not** been run against Docker; their results must be
   recorded only after actual execution. The local-Uvicorn alternative already
   passed, so no Docker attempt is needed if the assessor accepts the brief's
   fallback.
3. **GitHub:** no manual commit or push remains. Confirm the public repository
   at the destination URL if desired; the normal push and ref equality were
   already verified.

## Final status

Implementation evidence for Parts A–E is present and the full test suite
passes. The recovered assessment brief is available. The project is **NOT
READY** under the strict submission gates because the commit-history
requirement fails; the Docker image check remains blocked by the unavailable
Engine, although the official local-Uvicorn alternative passed.
