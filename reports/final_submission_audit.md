# Final Submission Audit — Zomato Order Intelligence Platform

**Audit updated:** 2026-12-19 19:17 IST
**Overall status:** BLOCKED

## Executive result

The recovered official `docs/assessment_brief.md` was verified at 451 lines
and compared with the README, checklist, verification log and Parts A–E
reports. The Part D reranker was corrected to use the exact permitted
no-cross-encoder fallback, documentation was reconciled, and the required
Docker-unavailable alternative was run locally with Uvicorn. No commit, push,
model retraining or protected Part A/B model/data regeneration was performed.

The brief is now available, and its Docker alternative has been satisfied.
Readiness remains **BLOCKED** by the genuine commit-history failure and
unverified remote publication. The two existing commits span only two dates;
one also has fewer than the required five words in its message.

## Part-by-part audit

| Requirement area | Status | Evidence and result |
|---|---|---|
| Part A — generator and generated schemas | PASS | `data/generate_data.py` is unchanged from `HEAD`; it ran in a disposable clone. 12,400 raw orders and 8 generated schemas were verified. |
| Part A — cleaning and assertions | PASS | The audit script exited 0; rows/missing cells by step were `12,400/1,245 → 12,000/1,200 → 12,000/1,440 → 12,000/1,440 → 11,960/1,437`. The report documents type/date corrections, assertions and quality dimensions. |
| Part A — split, outliers and imputation | PASS | Train/test 9,568/2,392; 124/30 outlier flags; imputed train/test contain zero missing values. Existing split hashes match. |
| Part A — merges, NumPy comparison and statistics | PASS | Merge and pandas/NumPy checks passed; maximum absolute difference `1.06581410364e-13`. The report includes skewness, correlations, hypothesis tests, contingency tables and confidence interval. |
| Part A — report and data dictionary | PASS | See [Part A report](partA_data_audit.md) and [README](../README.md). |
| Part B — ETA model | PASS | Existing report records baseline RMSE `14.749624`, selected test RMSE `4.917324`, and `66.6614%` improvement. The saved pipeline begins with `FunctionTransformer(build_features)`. No model was retrained. |
| Part B — cancellation risk | PASS | Existing report records selected threshold `0.10`, test PR-AUC `0.340691`, recall `0.585987`, and cost `INR 5430.60/1,000`. Leakage controls and threshold selection are documented. |
| Part B — neural challenger | PASS | Existing report records 39 inputs, 4,865 parameters, test PR-AUC `0.289414`, and comparison with the logistic model. The saved cancellation pipeline begins with `TrainingFrequencyFeatureBuilder`. No model was retrained. |
| Part B — tests, artifacts and experiment evidence | PASS | Existing Part B tests passed in the full suite; saved artifacts were loaded for API parity checks. Reports, experiment logs and artifacts are present. |
| Part C — segmentation and profiles | PASS | K=2–7 evaluated; K=3 selected with Dunn `0.334182`; report contains sizes, four original-scale means and actions. |
| Part C — PCA | PASS | Three components retain `0.972378` cumulative variance; centroid table and exactly two limitation sentences are present. |
| Part C — anomaly detection and sensitivity | PASS | Z-score/IQR/Isolation Forest F1: `1.000000/0.869565/0.975000`; contamination sensitivity and recommendation are reported. |
| Part C — collaborative filtering | PASS | Sparsity `91.783211%`; item RMSE `1.005450` versus global baseline `1.175105`; top-five recommendations and rated-item exclusion are covered. |
| Part C — tests | PASS | 8 focused tests passed. The Part C script, report and tests were staged before this audit and were not edited during it. See [Part C report](partC_customer_intelligence.md). |
| Part D — ticket triage | PASS | Report records 100-ticket evaluation and zero-/few-shot accuracy `0.79/0.79`. |
| Part D — retrieval | PASS | Rebuild succeeded with Chroma cosine indexing, 18 documents and unit-norm assertion PASS. Dense, BM25, hybrid and the official identical-to-hybrid fallback Hit Rate@3 are `0.75`; the fallback and hybrid MRR are both `0.588542`, while BM25 MRR is `0.622396`. |
| Part D — grounding and guardrails | PASS | Report contains the refusal-threshold sweep, injection and harmful-content cases, output sanitization, and judge/human comparison. |
| Part D — tests and report | PASS | 9 focused tests passed; see [Part D report](partD_support_assistant.md). |
| Part E — API and validation | PASS | All documented endpoints were exercised in the API checks; offline/API prediction differences were `0.000e+00`, invalid input returned 422, and injection was refused. |
| Part E — release gates | PASS | Passing gate exited 0. Deliberate `--fail` exited 1 and reported constant `rider_load`. |
| Part E — logging and monitoring | PASS | Fresh-clone simulation recorded 200 requests, 0 errors, last-100 cancellation-flag rate `0.210000`, and P50/P95/P99 `27.742250/37.018450/56.096448` ms. The generated report included 20 safe log rows. Latency is run-dependent; the checked-in report records an earlier actual run. |
| Part E — drift | PASS | Numeric drift checks passed; weather rows each have 7 columns. The shifted dataset reports distance PSI `9.554069` and weather PSI `0.232559`. |
| Part E — fairness, privacy and oversight | PASS | Five-city metrics and mitigation are present; privacy inventory has 38 rows; model cards, three decision records, risk register and three oversight bands are present. |
| Part E — dependencies and Docker configuration | PASS | `uvicorn==0.58.0` is pinned; `.dockerignore` excludes environment files; the Dockerfile requests the CPU-only PyTorch wheel. Dockerfile is tracked and is not ignored. |
| Part E — Docker requirement | PASS | Docker CLI is unavailable, so no image build/container run is claimed. The official brief's alternative was followed: local Uvicorn started; `/health`, `/`, and `/info` returned the expected responses; the verification log records the unavailable image build. |

### Test and validation evidence

Validation ran in a disposable clone made from `main` plus the staged patch.
Part A generation/audit, Part C analysis, Part D index/evaluation, Part E drift,
responsible-AI generation, API checks, gate checks and report generation exited
as expected. Results:

| Check | Status | Result |
|---|---|---|
| Part C focused tests | PASS | 8 passed |
| Part D focused tests | PASS | 9 passed |
| Part E focused tests | PASS | 6 passed |
| Full test suite | PASS | 33 passed |
| Deliberate release-gate failure | PASS | Exit 1; reported `rider_load` |
| Python compilation | PASS | `compileall` exited 0 |
| Python dependency consistency | PASS | `pip check`: `No broken requirements found.` |
| Git whitespace checks | PASS | `git diff --check` and `git diff --cached --check` exited 0 |
| Protected hashes | PASS | Model/split/Part A/B hashes match the pre-audit values; the Part D report was intentionally regenerated and its new hash is recorded below. |
| Part D fallback correction | PASS | Re-generated report has identical Hybrid RRF and fallback rankings/metrics; 9 focused tests passed after the change. |

The earlier broad validation was run in a disposable clone. The post-fix
33-test suite ran in the worktree; its Part D test rebuilds the ignored
Chroma index and its Part E API test can append safe prediction records. No
Part A outputs, Part B models, or protected data files were rewritten by that
suite. The separate Uvicorn health-only probe verified that it did not alter
the prediction log at the time of that probe.

## Protected artifact hashes

The following model, split and other Part A/B/D artifact hashes matched the
previous audit baseline. The Part D report was intentionally regenerated to
correct its reranker fallback; its earlier hash is retained here as the
historical baseline and the new hash is recorded below.

| Protected path | SHA-256 |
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

Current Part D report after the official fallback correction:
`1546099D574223E34CCC12A1D3AA529C5F3B8A22FF77DAFE4F1C94680F6D77A9`.

## Official brief comparison and current Git status

| Item | Status | Finding |
|---|---|---|
| Original assessment brief | PASS | **RECOVERED and AVAILABLE** at `docs/assessment_brief.md`; `Get-Content` counted exactly 451 lines, from title through final submission instructions. The file is currently untracked and needs user-approved publication. |
| README/checklist alignment | PASS | README now points to the official brief and states the actual choices/fallbacks; the checklist names the brief, exact reranker fallback, and full commit-message requirement. |
| Verification-log consistency | PASS | Current recovery addendum provides the 451-line check, local-Uvicorn evidence, corrected Part D fallback, and current Git facts. Earlier missing-brief statements are clearly historical snapshots. |
| Parts A–E report cross-check | PASS | Existing reports cover the required metrics and tables. Part D was corrected: no cross-encoder is available, so row (d) is now exactly the hybrid row (c), as permitted by the official brief. |
| Docker requirement | PASS | Docker CLI is unavailable; the official alternative was exercised with local Uvicorn and `/health` returned `{"status":"ok"}`. No image build/container run is claimed. |
| Genuine commit history | FAIL | Local `main` has 2 genuine commits on 2 distinct days: `00b632d` (2026-12-17, “Initial commit”, 2 words) and `1e2415f` (2026-12-19, 6 words). The requirement is >=12 commits across >=8 days, each message >=5 words. |
| Current branch and worktree | BLOCKED | Branch is `main`, locally ahead of cached `origin/main` by one commit. Existing staged work remains; current compliance edits are unstaged, and the recovered brief plus this audit report are untracked. No commit or push was made. |
| Live GitHub remote verification | BLOCKED | `origin` is `https://github.com/nipun1508/Capstone--Nipun-project.git`. Local status shows `main` ahead by one commit; Git transport could not prompt for authentication and the read-only GitHub API returned 404 for `main`. Remote publication remains unverified; no push was attempted. |
| Secrets and prohibited artifacts | PASS | No `.env` files were found; no credential-pattern matches were found; no prohibited notebooks/images or files over 25 MB were found. `.env.example` remains allowed by `.gitignore`. PII-like matches were confined to synthetic `example.com`/`example.net` sanitization fixtures and synthetic numeric output. |

## Staged files and changes

The existing 16 staged paths are:

```text
.dockerignore
.gitignore
Dockerfile
README.md
app/main.py
docs/implementation_checklist.md
docs/verification_log.md
mlops/monitoring.py
mlops/simulate_monitoring.py
reports/partC_customer_intelligence.md
reports/partE_serving_and_responsible_ai.md
requirements.txt
scripts/partC_customer_intelligence.py
scripts/partE_generate_report.py
tests/test_partC_customer_intelligence.py
tests/test_partE.py
```

The Part C files were already present and staged before this audit; their
contents were not edited. This pass did not retrain models or regenerate Part
A/B datasets. The recovery brief and this report are untracked.

Previously staged fixes covered Part E Markdown missing-cell serialization,
threshold-aware monitoring and request-error counters, computed monitoring
evidence, the Uvicorn pin, CPU-only Docker configuration, environment-file
ignore rules, and README/checklist/verification-log updates. This pass also
fixed the Part D fallback deviation and reconciled the current documentation.
The original staged 16-path list above remains staged; these files have
additional unstaged updates from this pass:

```text
README.md
docs/implementation_checklist.md
docs/verification_log.md
reports/partD_support_assistant.md
scripts/partD_support_assistant.py
src/support_assistant.py
tests/test_partD_support.py
```

## Remaining issues and exact next actions

### Genuine commit history

No safe action can meet the history criterion by the deadline from the history
currently present. There are only two recorded dates (December 17 and 19);
even a genuine commit on December 20 would leave fewer than eight dates. Do
not fabricate, backdate, rewrite, or cherry-pick history. Only recover
verifiable pre-existing genuine commits from a trusted source if such commits
actually exist; otherwise disclose the failure.

### Review, stage, authenticate, publish (only after your approval)

First inspect the complete pending changes and whitespace:

```powershell
git status --short --branch
git diff --check
git diff --cached --check
git diff --cached --stat
git diff --name-only
```

After approval, stage the recovered brief and these changes (the original
staged files remain staged):

```powershell
git add -- docs/assessment_brief.md reports/final_submission_audit.md README.md docs/implementation_checklist.md docs/verification_log.md reports/partD_support_assistant.md scripts/partD_support_assistant.py src/support_assistant.py tests/test_partD_support.py
git diff --cached --check
git status --short --branch
```

GitHub API history retrieval returned 404 and the earlier Git transport could
not prompt for authentication. Sign in through VS Code's Accounts UI or an
interactive Git Credential Manager browser flow; do not paste a token into
files. After approval and successful authentication, verify `origin/main`, then:

```powershell
git ls-remote origin refs/heads/main
git commit -m "Align submission with recovered official brief" -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
git push -u origin main
git status -sb
git log --oneline -3
```

The commit/push would publish reviewed work but cannot satisfy the
12-commit/eight-day requirement. The official submission URL format is
`https://github.com/nipun1508/Capstone--Nipun-project/tree/main`; public
accessibility depends on the repository's visibility.
