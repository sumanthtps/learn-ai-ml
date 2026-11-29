---
id: bits-api-s5-cheatsheet
title: "Session 5 cheatsheet: DataOps in depth, Prefect, CI/CD for data pipelines and the project"
sidebar_label: "99 · Cheatsheet"
sidebar_position: 99
slug: /bits/api-driven-cloud-architecture/session-5/cheatsheet
description: "One-page revision sheet for session 5: why DataOps goes beyond DevOps, quality gates and observability, Prefect flows, tasks, retries and caching, GitHub Actions stages, secrets and pinning, and what the course project must contain."
tags: [bits, api]
---

**In one line.** DataOps guards the data as well as the code, Prefect runs the pipeline steps in order with retries and a record of every run, GitHub Actions checks every change before it reaches production, and the project asks you to show all of this working.

## The session on one page

```mermaid
flowchart LR
  A["1 DataOps in depth<br/>gates, observability,<br/>reproducibility, governance"] --> B["2 Prefect<br/>flows, tasks, retries,<br/>caching, deployments"]
  B --> C["3 CI/CD with<br/>GitHub Actions<br/>10 stages, secrets, pinning"]
  C --> D["4 Project<br/>checklist, report,<br/>where the API sits"]
```

## Before you start: ideas to know

Page: [Before you start](/docs/bits/api-driven-cloud-architecture/session-5/before-you-start).

- Pipeline: steps in an order, each using the result of the one before.
- Code can be right and the answer wrong: the job runs without error while every order arrives twice and the total doubles.
- Retry: run a failed step again after a pause. Helps with short-lived failures, not permanent ones such as a wrong password.
- Retry arithmetic: a call fails 1 time in 5. With no retry a 4-call job fails about 59 percent of the time. With up to 3 attempts per call it fails about 3 percent.
- Cache: a stored result keyed on the inputs. Same input reuses it, changed input runs the step again.
- YAML: indentation shows nesting, a dash starts a list item.
- `requirements.txt`: one library per line, installed by `pip install -r requirements.txt`. A CI machine starts empty, so it reads this file.
- Secret: a value that must not be public. Keep it out of code and out of the repository. A key committed to a public repository is treated as leaked.
- Endpoint: a URL plus a method. GET asks for something that exists, POST sends data and asks for something computed.
- Note: the page is background written for this site, not class material.

## Chapter 1: DataOps in depth

Chapter: [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth).

### Why DevOps alone is not enough

- DevOps pipeline, five steps: write the code, build, test, deploy, monitor.
- Data science involves code and data, and the data keeps changing.
- With unchanged code the results still change, because the input data changed.
- DevOps manages the code; DataOps manages the code and the changing data.
- DevOps delivers a working application; DataOps delivers reliable data and analytics.
- Add four things beside the DevOps habits: validation, monitoring, versioning and governance.

### Four challenges of adopting DevOps in data science

1. Data science is exploratory: features, data sets and algorithms keep changing (churn example).
2. Data sources are many and change: APIs, sensors, CSV and JSON files, databases, websites. A source change breaks the downstream pipeline.
3. Data cleansing is needed: missing values, duplicates, wrong formats, inconsistent values, invalid records.
4. Reproducibility is hard: same code, data set, library versions and configuration are all needed.

### Activities, principles and life cycle

| Item | List |
| --- | --- |
| Four activities | Data ingestion, data transformation, data processing, insight |
| Five principles | Collaboration, automation, quality built in, fast feedback, continuous improvement |
| Six life cycle stages | Plan, develop, integrate, release, operate, improve |

- Plan example: a report at 8 a.m. every day with 99 per cent completeness.
- Integrate: version the code, configuration and schemas with Git on GitHub.
- Release: deploy through development, testing and production.
- The life cycle is continuous because sources and requirements keep changing.
- Bank example: collect transactions, remove duplicates, run quality checks, calculate statistics, generate a fraud analysis report.
- Improvement example: a pipeline that takes 2 hours is examined to find the slowest stage.
- Team sport: data engineers, data scientists, DevOps engineers, platform team, governance and security team; shared ownership.

### Definitions as taught

- Gartner: a collaborative data management practice, with collaboration, predictable delivery and change management; security and quality are also named.
- DataKitchen: a combination of agile, lean thinking, DevOps practices and data analytics.
- Agile: small, iterative improvements and feedback from stakeholders.
- Lean thinking: remove waste, bottlenecks and unnecessary steps such as duplicate data storage.
- DevOps practices: collaboration, automation, CI and CD, monitoring.
- Analytics types: descriptive (what happened), diagnostic (why), predictive (what may happen), prescriptive (what to do).
- The original Gartner and DataKitchen publications were not opened; the definitions are as taught.

### Architectures

- Canonical (standard) architecture: sources, raw data lake, data engineering, processed and structured data, data science, visualisation, consumers; governance across it.
- Limitation of the canonical one: no automated testing, no environment management, no deployment controls.
- Functional architecture adds three functions: orchestrate, monitor, test.
- Orchestrate: execution order and dependencies. Monitor: performance, status, failures. Test: code and data meet the quality requirements.
- Automated deployment moves validated code from development to testing to production.
- Platform components: storage and version control, history and metadata, authentication and permissions, secrets store, metrics and reports, environment management.

### Quality gates

| Check | What it verifies | Example |
| --- | --- | --- |
| Schema | Structure and type | Age must be an integer |
| Completeness | No missing key values | Customer id never null |
| Validity | Business rules | Age cannot be negative |
| Uniqueness | No duplicates | Order id unique |
| Reconciliation | Source against target | 1000 in, 1000 out |

- Fail fast: stop at the first failed check so bad data never reaches consumers.
- Quarantine: isolate invalid records until they are investigated; clean rows continue.
- Price of fail fast: you learn about one problem at a time.

### Observability: five dimensions

| Dimension | Question |
| --- | --- |
| Freshness | Did the data arrive on time? |
| Volume | Is the expected number of records there? |
| Distribution | Are the statistical properties changing? |
| Lineage | Where did the data originate? |
| Reliability | How often does the pipeline succeed? |

- The age example moving from 35 to 100 is a distribution check, not a volume check.
- Reliability: 28 of 30 runs gives 28 / 30 = 0.933, which is 93.3 per cent.

### Reproducibility and governance

- Record five things per run: code, data, environment, parameters, metadata.
- Example: accuracy 95 per cent last month and 80 per cent now; compare the manifests to find what changed.
- Governance, eight items: classification, least privilege, secret management, encryption in transit, encryption at rest, auditability, retention policy, minimal data.
- Minimal data example: an analytics pipeline needs transaction details but probably not full payment details.

### Tools

- Apache Airflow: workflow scheduling and orchestration, open source.
- Prefect: Python-based orchestration, the main tool of the course.
- Dagster: ETL and machine learning pipelines.
- DataKitchen: DataOps automation and management.
- Choose by category (transformation, orchestration, quality checks, observability) and by requirement, not by name or popularity.
- Selection: compatibility with the existing system, operating cost, support. A Python team prefers a Python-oriented orchestrator.
- Tool features were not checked against documentation, so no versions or prices are given.

### Numbers from the toy table

| Item | Value |
| --- | --- |
| Ages | 34, 29, 41, 36, 33, 38, 31, 37, 35, 36; sum 350, mean 35.0 |
| Deadline, arrival | 08:00 (480 minutes), 07:40 (460 minutes), 20 minutes to spare |
| Volume band | 9 to 11 rows (10 expected, plus or minus 10 per cent) |
| Distribution band | Mean 25 to 45 |
| Arrival at 10:00 | 120 minutes late, freshness fails |
| Load drops 1 row | Target 9 rows: volume passes, reconciliation fails (9 is not 10) |
| Drift to age 100 on three rows | Sum 542, mean 54.2, distribution fails |
| Source 1 row short | All checks pass (9 rows, source also 9) |
| Source 3 rows short | Volume fails with 7 rows |
| Delay 15 minutes | Passes (475 before 480) |
| Negative age | 1 row quarantined, mean 30.8, still inside 25 to 45 |
| Null ids | 2 rows quarantined |
| Six-row gate demo | 3 clean, 3 quarantined; fail fast gives 0 clean |
| Volume demo | Usual 1000, band 800 to 1200, today 620 raises an alert |
| Distribution demo | Mean age 35.0 to 100.0, shift 65.0 against a limit of 10 |
| Retention demo | 90 days keeps 3 of 4 rows |

### Traps

- Trusting a green deployment: the data may be late, short or drifted.
- Checking only the final output: the bad record has already fed the report.
- A passing volume check is not proof that nothing was lost; reconcile too.
- Hard-coding secrets in the source.
- Choosing a tool because it is popular.

## Chapter 2: Prefect orchestration

Chapter: [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration).

### What it does

- Orchestration: run steps in the correct order, at the correct time, under the correct condition.
- A cloud-native pipeline should be automated, scalable, accessible through APIs, able to recover from failure, and continuously monitored.
- Where the pieces live: code in GitHub, GitHub Actions for integration, testing and deployment, Prefect Cloud for orchestration, scheduling and monitoring, execution infrastructure for the processing, outputs are data sets, models, visualisations and reports.
- Orchestration and execution are separate things.
- Four-function example: `load_data`, `clean_data`, `train_model`, `generate_report` in a fixed order.
- Prefect Cloud adds scheduling, retries, monitoring, REST API access and scaling; you keep writing Python.

### Core concepts

| Concept | What it is |
| --- | --- |
| Flow | The whole workflow, a Python function with the flow decorator; can hold tasks and other flows |
| Task | One unit of work, with its own state, retries and caching |
| Deployment | Makes a flow available for scheduled, remote or triggered runs; holds schedule, parameters, work pool, runtime settings |
| Flow run, task run | One execution of a flow, or of a task |
| Work pool | Connects orchestration with execution infrastructure (local process, Docker, Kubernetes) |
| Worker | Checks its work pool for scheduled work and starts the flow run |
| State | Current condition of a run |

- States listed in the flow documentation: Scheduled, Pending, Running, Completed, Failed, Cancelled, Crashed.
- One deployment, many flow runs: daily for 60 days gives 1 deployment and 60 flow runs.
- Deployment is the timetable and instructions; the worker starts the job.

### Failures and safe repeats

- Retry: `retries=3` means up to three more attempts after the first, so 4 attempts in all.
- Retry fits temporary failures such as network failures or an unavailable service.
- Permanent failures, such as an invalid schema, need fixing, not retrying.
- Caching: an expensive step is not repeated when its inputs are the same. A one-hour feature step is saved when the data set is unchanged.
- Timeout: stops a task running indefinitely. The exact decorator argument was not checked.
- Idempotency: repeating gives the same final result. Inserting 1000 records twice leaves 2000 if naive and 1000 if idempotent.
- A retry of a non-idempotent task can do harm.
- Small task boundaries: one failed chart need not repeat the whole collection or feature step.

### Worked numbers

| Case | Result |
| --- | --- |
| Durations | load 2 s, clean 3 s, train 5 s, report 1 s; no failure 11 s |
| Clean fails twice, retries 3, delay 5 s | 3 + 5 + 3 + 5 + 3 = 19 s for clean; flow 27 s |
| Retries 0 | Flow stops at 5 s; train and report not reached |
| Retries 1 with 2 failures | Flow fails at 13 s |
| Run 2 with load cached | 9 s (3 + 5 + 1) |
| Train fails 3 times, retries 3, delay 0 | 26 s |
| Same with delay 10 s | 56 s, 30 s more from 3 waits |
| Always-failing service, retries 3 | 4 attempts; 4 x 3 = 12 s plus 3 x 5 = 15 s waiting, 27 s |
| Cache demo | Calls v1, v1, v2, v1 spend 7200 s against 14400 s without a cache |

### Deploy a scheduled flow, six steps

1. Verify the flow runs locally.
2. Package the dependencies in a reproducible environment (requirements file or container image).
3. Create a deployment: schedule, parameters, tags, runtime settings; trigger by schedule or API call.
4. Select a work pool that suits the infrastructure.
5. Start a worker with access to the code, data and credentials.
6. Monitor the executions, with alerts and recovery.

### Setup and accounts

- Install: `pip install -U prefect`; check with `prefect version`.
- Local server: `prefect server start`, self-hosted.
- Prefect Cloud: managed service, reached through the UI with a cloud account.
- Either way you can orchestrate and monitor; the open-source local option is suggested for the first assignment.
- Account, workspace (identified by a workspace ID) and API key: the key authenticates programmatic requests.
- Keep the API key secret: not in code, not in a README.

### Project organisation with Prefect

- Phases: data ingestion, pre-processing (cleaning), EDA, data analysis, data visualisation.
- Folders: `data`, `flow`, `task`, `output`.
- Example task modules: basic statistics, binning, chi-square, correlation coefficient, encoding, Pearson correlation.
- The class text says "Prefect 2"; the documentation opened is for version 3 and the concepts are the same.

### REST API of Prefect Cloud

- Lets external applications retrieve deployment information, inspect flow runs and check state without opening the dashboard.
- A call: get an API key, call the endpoint, receive JSON.
- Uses: query deployments and runs, reliability report (total, successful and failed runs, success rate, duration), parameterised execution, pause and incident integration.

### Open items

- Not confirmed: the exact `prefect cloud login` command line, the syntax of a task timeout, and the Prefect deployment run syntax. They are described as taught.
- Pricing: the Hobby plan was shown as "Free forever" with 2 users, 1 workspace, up to 5 deployments and 7 days of run retention. Plans change, so check the live page.
- Student terms: no student or education offer appeared on the pricing page, and whether a university account gets special terms is not confirmed. Only the open-source server and the Hobby plan are confirmed.
- No real Prefect flow was run; the Python blocks are offline stand-ins.

### Traps

- Retrying everything, including permanent failures.
- Retrying a task that is not idempotent.
- One big function for the whole pipeline.
- Confusing the flow (code) with the deployment (schedule and settings).
- Putting the API key in the code.

## Chapter 3: CI/CD for data pipelines

Chapter: [CI/CD for data pipelines](/docs/bits/api-driven-cloud-architecture/session-5/ci-cd-for-data-pipelines).

### GitHub Actions in brief

- CI/CD system built into GitHub; responds to repository events; workflows are YAML files, so the automation is version controlled.
- Workflow files live in `.github/workflows`.
- Triggers: `on` with a push to `main` and a pull request that targets `main`.
- A push to a feature branch, or a pull request aimed at `dev`, does not start it. The demo printed 2 runs out of 4 events.
- Runner choices: `windows-latest`, `macos-latest`, `ubuntu-latest`.

| Key | Meaning |
| --- | --- |
| `name` | Workflow name shown by GitHub Actions |
| `on` | Events that trigger the run |
| `jobs` | Jobs of the workflow; one here, `run-prefect-workflow` |
| `runs-on` | The machine, `ubuntu-latest` |
| `steps` | Operations in the job |

### The workflow file, step order

1. Check out the repository.
2. Set up Python 3.10.
3. Install with `pip install -r requirements.txt`.
4. Read the secret with `${{ secrets.PREFECT_API_KEY }}`.
5. Log in to the Prefect Cloud workspace with that key.
6. Run `prefect deployment run` for the named deployment.

- Overall flow: push, trigger, runner starts, checkout, install, authenticate and trigger the deployment, then monitor flow runs and task runs in Prefect.
- Correction carried over: the key is repeated in the `env` of each step that needs it; `my-account/my-workspace` and `sales-flow/nightly` are placeholders.

### The ten stages from change to production

| # | Stage | Phase | Gate | Minutes |
| --- | --- | --- | --- | --- |
| 1 | Lint | Pull request | Code quality | 1 |
| 2 | Unit tests | Pull request | Code quality | 3 |
| 3 | Schema validation | Pull request | Data contract | 2 |
| 4 | Dependency scan | Pull request | Code quality | 2 |
| 5 | Merge and build artifact | Merge | None | 4 |
| 6 | Integration tests | Delivery | Code quality | 6 |
| 7 | Deploy to staging | Delivery | None | 3 |
| 8 | Smoke run | Delivery | Operational | 2 |
| 9 | Observability check | Delivery | Operational | 5 |
| 10 | Promote to production | Delivery | None | 1 |

- Lint: finds programming errors and formatting issues without running the code (Flake8, Pylint).
- Unit tests: individual functions, calculations, business rules.
- Schema validation: not null, unique primary key, non-negative or positive values.
- Dependency scan: catches library versions with known vulnerabilities (Dependabot is named).
- Build: a versioned artifact or container image (Python packages, Docker images, executables, models).
- Integration tests: components together; functions can pass alone and fail together.
- Smoke run: a quick execution to check the functionality in the environment.
- Promote only when the code, data contracts and operations gates all pass; the same artifact moves from staging to production.
- The name of a second dependency scanning tool is not recoverable from the recording, so only Dependabot is named.

### Four kinds of test

| Test | Checks |
| --- | --- |
| Unit | Individual logic, cleaning, normalisation, encoding, business rules |
| Contract | Schema or interface changes, such as `product_id` must exist; violated means reject or quarantine |
| Integration | Storage, APIs and orchestration boundaries working together |
| End to end | The complete workflow from input to output |

- Demo: a good frame is accepted, a frame with a negative price and a missing name is quarantined (rows 1 and 2), a renamed column is rejected.

### Secrets, permissions and pinning

- Do not hard code credentials: anyone who can see the repository can read them.
- Store the value as a GitHub secret and read it with `secrets`; the log shows `***` for it.
- Least privilege: `permissions` with `contents: read`; unlisted permissions are none; add more per job only where needed.
- Pinning: name the exact version or revision of a third-party action, for example `actions/checkout@v2`.
- A tag such as `@v2` is a moving label; the stronger pin is a full-length commit SHA from the action's original repository. `@v2` is also old, so check the current version.

### Runner

- A runner is the machine (VM) that executes the job: Ubuntu, Windows or macOS.
- GitHub allocates it for the workflow run.
- Disposal: the chapter cites GitHub documentation describing hosted runners as ephemeral, clean, isolated virtual machines; self-hosted runners do not carry those guarantees. The project chapter notes that the runners page it opened did not state that the machine is discarded afterwards, so that part is not confirmed there.

### Numbers

| Case | Result |
| --- | --- |
| Clean change | 29 minutes (1+3+2+2+4+6+3+2+5+1) |
| Style error | Stops at lint, 1 minute |
| Logic bug | Stops at unit tests, 2 stages, 4 minutes |
| Error spike after deploy | Found at the observability check after 9 stages, 28 minutes |
| Logic bug found late against early | 28 minutes against 4, a difference of 24 |
| Dependency scan skipped, vulnerable package | 27 minutes, nothing fails, defect reaches production |
| Unit test demo | Good version passes 3 of 3; buggy version passes 2 of 3 (-12.0 instead of 12.0) |
| Lint demo | Two unused imports found, `json` and `os` |

### Open items

- The workflow was not run on a real GitHub account and no Prefect account was used.
- The `prefect deployment run` syntax was not confirmed on the Prefect page opened; it is shown as named in the class.
- Only `name`, `on`, `permissions`, `jobs`, `runs-on` and `env` were confirmed from GitHub's page; `steps`, `uses`, `with` and `run` came from its examples.

### Traps

- API key in the YAML.
- A moving tag on an action.
- Write access by default.
- Thinking unit tests are enough for data.
- Skipping a slow gate: the pipeline looks green and the defect is in production.

## Chapter 4: Pipeline project and questions

Chapter: [Project walkthrough and questions](/docs/bits/api-driven-cloud-architecture/session-5/pipeline-project-and-questions).

### What the project needs

- A GitHub account and an API token; a Prefect account too.
- Build the pipeline from the repository, run it as required, and record a video of it running.
- Code base and data from open sources; Google Colab and GitHub are the minimum.
- Pick one of the suggested data sets (for example from Kaggle: about 5,000 rows and 20 columns).
- The project is done in a group, but each member submits individually, and evaluators give the same marks to all members.
- The upload cannot hold a video; share it through Google Drive and give the link.
- Prefect can run in the institute's virtual machine, in Google Colab or elsewhere; log in to the Prefect URL in a browser to see the workflow.
- If the source code is local, connecting it to Prefect is acceptable; include screenshots of where the code is and what the execution environment is.
- Contact session 6 is API-driven ML pipelines; no recording is available yet, so there is no chapter.

### The pipeline

```mermaid
flowchart LR
  D["Data set"] --> I["Ingest"] --> P["Preprocess<br/>clean, impute, scale"] --> E["EDA<br/>correlation, encoding"] --> M["Train<br/>linear regression<br/>or random forest"] --> A["Artifacts and logs"] --> R["REST API<br/>GET and POST"]
```

- Checks: missing values, duplicates, outliers, wrong types; numerical and categorical gaps are filled differently.
- Encodings: one-hot, frequency, binary.
- EDA: correlation analysis or binning; correlation matrix graphs.
- Results through the FastAPI Swagger page (OpenAPI), Postman or a dashboard; FastAPI serves `/docs` and `/openapi.json` while the server runs.

### Project checklist

| Part | What to show | Where |
| --- | --- | --- |
| Problem statement and objectives | One paragraph each | Report |
| Data | Source, rows and columns, licence | Report |
| Pipeline stages | Ingest, preprocess, EDA, train | Repository and report |
| Quality checks | Duplicates, missing values, outliers, row counts before and after | Report |
| Orchestration | Stage status, monitoring, scheduled run history | Prefect dashboard screenshots |
| Artifacts and logs | Model file, metrics, run log | Repository |
| REST layer | At least one GET and one POST with the JSON response | Report, screenshots |
| Execution environment | Where the code runs and where the source lives | Screenshots |
| Video | The pipeline running from the repository | Google Drive link |

### Reference report layout, in order

1. Problem statement.
2. Project objectives.
3. Architecture layers: presentation, API, orchestration, artifacts, observability.
4. End-to-end flow.
5. Flow diagram.
6. Code in VS Code with the Prefect screens.
7. Status of each stage, with monitoring and scheduled run history.
8. Project structure.
9. Data quality results: about 5,000 records before cleaning and 4,600 after cleaning and feature engineering.
10. EDA.
11. Access to the code.
12. API response as JSON, with evidence from the browser.
13. A POST request example (a GET is shown the same way).

### Where an API is used and where not

- No API for cleaning, imputation or feature engineering: they are preprocessing code.
- The REST API appears at the serving end: status history through GET, a prediction request through POST.

### Worked numbers

| Step | Rows |
| --- | --- |
| Raw | 5,000 rows, 20 columns |
| Remove 250 exact copies | 4,750 |
| Remove 100 rows with area -1 | 4,650 |
| Remove 50 rows with no price | 4,600 |
| 200 rows with no city | Kept, filled with the most common city |
| Usable share | 4,600 / 5,000 = 92 per cent |

- Demo 2: 0 missing after imputation; four one-hot city columns; frequency codes 0.342 (`semi`), 0.34 (`full`), 0.318 (`none`).
- Correlation with price: 0.998 for `area`, at most 0.032 for the next three.
- Split: 3,680 training rows and 920 test rows; MAE 47.6, R squared 0.9989.
- The score is high because the prices were generated from a nearly straight-line rule, so it says nothing about real data. A random forest was not run.
- Demo 3: run 1 needs 4,500 rows and succeeds (5,000 in, 4,600 out); run 2 needs 4,700 and `validate` fails with `only 4600 rows, need 4700`. The history has 6 rows.
- Demo 4: `/runs` reports 6 stage records and 1 failed stage; a 1,000 square foot, 3-bedroom flat is predicted at 3003.9 in Pune and 3065.2 in Mumbai, a difference of 61.3 against the 60 built in.
- Demo 5: a failing test stops the job, the later step does not start, and the temporary runner is still destroyed.

### Open items

- The demos imitate Prefect and GitHub; neither was used.
- The group-submission rule is applied where the portal and the assignment document disagree; ask the course team in writing if the portal still says otherwise.
- Class logistics were left out of the chapter.
- The reference report is a previous batch's student report; the README skeleton is rebuilt from its headings.

### Traps

- Using an API to do the cleaning.
- Submitting only a repository link.
- Not saying where the code runs.
- Reporting a model score without the data checks.
- Treating group work as one upload.

## Practice questions

:::note Added for this site
These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Why do results change when the code has not changed?</summary>

The input data changed. DataOps manages the code and the data together.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Name the five observability dimensions.</summary>

Freshness, volume, distribution, lineage and reliability.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A load drops 1 row of 10. Which check catches it?</summary>

Reconciliation, because the target has 9 rows and the source 10. Volume passes, because the band is 9 to 11.

</details>

<details>
<summary><strong>Q4 (Easy).</strong> How many deployments and flow runs for a flow scheduled daily for 60 days?</summary>

One deployment and 60 flow runs.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A task has retries 3, a 3 s attempt and a 5 s delay, and the service never recovers. How long until it fails?</summary>

4 attempts take 12 s and 3 waits take 15 s, so 27 s. No wait follows the last attempt.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Why must a task be idempotent before it is retried?</summary>

A retry repeats the work. A plain insert of 1000 records run twice leaves 2000, while an idempotent insert leaves 1000.

</details>

<details>
<summary><strong>Q7 (Easy).</strong> Which four checks run on a pull request?</summary>

Lint, unit tests, schema validation and dependency scan.

</details>

<details>
<summary><strong>Q8 (Medium).</strong> A product feed arrives without the `product_id` column. Which test catches it?</summary>

A contract test, because the interface changed. The data is rejected or quarantined.

</details>

<details>
<summary><strong>Q9 (Stretch).</strong> How much sooner is a logic bug found at unit tests than at the observability check?</summary>

After 4 minutes against 28, so 24 minutes sooner. Lint cannot see it, because it does not run the code.

</details>

<details>
<summary><strong>Q10 (Medium).</strong> 8,000 rows: 400 copies, 160 impossible ages, 40 with no target. What share is usable?</summary>

8000 - 400 - 160 - 40 = 7400, and 7400 / 8000 is 92.5 per cent.

</details>

<details>
<summary><strong>Q11 (Stretch).</strong> Is a REST API used when 5,000 rows are cleaned down to 4,600?</summary>

No. Cleaning is preprocessing code. An API appears at the serving end, as a GET for status history or a POST for a prediction.

</details>

## Where to go next

- Start again from [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth) for a full read.
- Open [Project walkthrough and questions](/docs/bits/api-driven-cloud-architecture/session-5/pipeline-project-and-questions) for the project checklist.
- Earlier cheatsheet: [Session 4 cheatsheet](/docs/bits/api-driven-cloud-architecture/session-4/cheatsheet).
