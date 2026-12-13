---
id: bits-api-s6-release-readiness
title: "Models, environments, release and readiness: artifacts, drift, CI gates, release strategies, the capstone and the readiness review"
sidebar_label: "4 · Release and readiness"
sidebar_position: 4
slug: /bits/api-driven-cloud-architecture/session-6/release-and-readiness
description: "The session 6 deck in order: tracking artifacts and models, monitoring models for drift, protecting production, CI quality gates, the five release strategies, layering the data platform, the capstone design, the production readiness review, and the class announcements."
tags: [bits, api, release, mlops, ci-cd]
---

> **Source:** BITS S1-26_AIMLCZG549, class of 5 Dec 2026, Prof. Ankita Karmakar, and the course deck "Lecture 5 and 6".

:::note Source and status
- This chapter follows the class of 5 December 2026 (API Driven Cloud Native Solutions, contact session 6) and the deck "Lecture 5 and 6".
- **Headings are the slide titles, in deck order.** A title that appears twice in the deck (a short summary, then a longer treatment) is one section here, marked with both slide numbers, and holds what was said both times.
- The deck pages are text bullets with no figures, so every diagram was drawn for this site.
- The code ran with Python 3.12 and the libraries named in each block. It stands in for Prefect and real services and imitates their behaviour offline.
- There was no quiz. The practice questions are written for this site.
:::

**In one line.** A pipeline is ready for production when its outputs are versioned and compared with a baseline, its models are watched for drift, production is guarded, every change passes quality gates and ships by a strategy chosen for its risk, and the whole design passes a readiness review.

:::tip Before you start
- [Observing, responding and recovering](/docs/bits/api-driven-cloud-architecture/session-6/slo-lineage-execution) for promoting one tested artifact, which release builds on.
- [Running pipelines](/docs/bits/api-driven-cloud-architecture/session-6/running-pipelines) for parameters, secrets and work pools.
- Reading time about 50 minutes, plus 20 minutes for the code.
- After this chapter you can:
  - tell data drift from concept drift;
  - list the CI quality gates and what each blocks;
  - choose among the five release strategies for a given risk;
  - run a production readiness review on a pipeline.
:::

## In this chapter

| Section |
| --- |
| Track Artifacts with Runs / Track Models and Artifacts |
| Monitor Models in Production |
| Protect Production Environments |
| Build CI Quality Gates |
| Choose the Right Release Strategy |
| Layer the Data Platform |
| Capstone: Reliable Pipeline Design |
| Production Readiness Review |

## In 30 seconds

- Opening a restaurant is not the same as cooking one good meal. The recipe is written down and tested (artifacts and baseline), the quality of tomorrow's ingredients is watched (drift), the kitchen is locked at night (protected production), a health inspector checks each change (quality gates), and new dishes are tried on a few tables first (release strategies).
- The readiness review is the inspector's checklist before the doors open.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Artifact | An output of a run: data set, model file, report, chart | model v3 |
| Baseline | An approved model that new models are compared with | Last month's model |
| Data drift | The distribution of the inputs changes over time | Average income 100,000 to 300,000 |
| Concept drift | The link between inputs and the target changes | Buying falls in a crisis |
| Quality gate | A condition that must pass before the next stage | Unit tests green |
| Rolling | Replace instances gradually | 2 of 4 now, then all 4 |
| Blue-green | Two full environments, switch the traffic | Router moves to green |
| Canary | A small share of traffic goes to the new version first | 1 percent |
| Shadow | The new version runs on a copy of traffic, with no effect | Compare fraud scores |
| Feature flag | Deploy a feature switched off, activate it later | A flag in config |


## The big picture

- This diagram was drawn for this site. It connects the parts of the chapter in one view.
- Read it left to right: build once, check, release safely, run reliably, recover.

```mermaid
flowchart LR
  PR["Pull request"] --> GATE["CI quality gates<br/>lint, unit tests,<br/>contract, scan"]
  GATE --> ART["One versioned artifact<br/>(built once)"]
  ART --> ENV["Dev, test, production<br/>same artifact,<br/>different config"]
  ENV --> REL["Release strategy<br/>rolling, blue-green,<br/>canary, shadow, flags"]
  REL --> RUN["Run reliably<br/>idempotent tasks,<br/>retries, cache"]
  RUN --> OBS["Observe<br/>SLOs, lineage, alerts"]
  OBS --> INC["Incident<br/>rerun, rollback, backfill"]
  INC --> DR["Disaster recovery<br/>RTO and RPO"]
```

## Track Artifacts with Runs

- Every pipeline execution generates outputs. They are known as **artifacts**.
- Examples: clean data sets, model files, accuracy reports and charts.
- Say a pipeline produces three versions, V1, V2 and V3.
- Each artifact should carry a version, a timestamp and the run id of the run that made it.
- A **baseline** is an approved model against which new models are evaluated.

From the deck:

- Record the training data and the feature definitions for models.
- Promote only artifacts that pass the quality criteria.
- Keep enough metadata to reproduce and audit decisions.

### The second telling: Track Models and Artifacts

- Say a machine learning model is trained on customer data.
- Evaluate it against the baseline and check whether the quality is satisfied.
- If it is, approve and promote it. If not, reject it.

From the deck:

- Store data sets, metrics, reports and models as versioned artifacts.
- Attach the producing run id and the timestamp. Record the training data and the feature definitions.
- Compare candidate models with the approved baseline. Retain the metadata needed for reproduction and audit.


## Monitor Models in Production

- Deploying a machine learning model is not the end of its life cycle.
- The model must be monitored continuously, because the real world changes and so does user behaviour.
- **Data drift**: the distribution of the input data changes over time.
- Example: a loan-approval model was trained on applicants whose average income was 100,000 (written 1,00,000 in lakh notation). Over time the average applicant income rises to 300,000. The inputs have drifted.
- **Concept drift**: the relationship between the inputs and the target changes.
- Example: in an economic crisis customers buy less. The link between the economy and customer behaviour is no longer what the model learnt.
- Evaluate model quality against these changes, and by segment, such as region and product category.
- If performance falls below a threshold, retrain.

From the deck:

- Track prediction quality when labels become available.
- Watch latency, throughput and error rates.
- Define thresholds for investigation and retraining.
- Do not automate retraining without validation and approval.


## Protect Production Environments

- Production holds live systems and real business data.
- It needs stricter controls than development.
- A developer should not automatically have unrestricted permission to deploy changes to production.
- Secrets must be scoped to the environment that needs them.
- Two versions of a pipeline deployed at the same time may interfere. The database schema changes must be considered too.
- Keep an auditable deployment history: who deployed what, when, and which version.

From the deck:

- Use separate environments for test, staging and production.
- Require reviewers for high-risk releases.
- Prevent concurrent deployments when ordering matters.


## Build CI Quality Gates

- A quality gate is a condition that must be satisfied before the work moves to the next stage.
- Continuous integration ensures that code changes are validated automatically before they are merged or deployed.
- The developer creates a pull request (PR).
- Then comes linting (and formatting), then unit tests, then schema or contract validation.
- Then security scanning tools such as CodeQL run, then integration tests, and then the deployment.
- The gates named: contract testing, integration testing and security scanning, to identify known vulnerabilities.

```mermaid
flowchart LR
  PR["Pull request"] --> L["Lint and format"] --> U["Unit tests"] --> C["Schema and<br/>contract validation"] --> S["Security scan<br/>(CodeQL)"] --> I["Integration tests"] --> D["Deploy"]
```

From the deck:

- Run unit tests for transformations and business rules.
- Scan dependencies and container images.
- Run integration tests against controlled services.
- Block deployment until the required checks pass.

CI/CD for data pipelines is taught in [CI/CD for data pipelines](/docs/bits/api-driven-cloud-architecture/session-5/ci-cd-for-data-pipelines).

### Code: one tested artifact and a promotion gate

This block is added for this site. It shows why the same artifact must be promoted and not rebuilt (the example is a rebuild that picks up pandas 2.2 instead of 2.1).

```python
import hashlib

def build(name, pandas_version):
    return hashlib.sha256(f"{name}|pandas=={pandas_version}".encode()).hexdigest()[:10]

artifact = build("pipeline-1.1", "2.1")
registry = {"pipeline-1.1": artifact}
history = []

def promote(version, env, tested):
    if registry[version] != tested:
        return f"BLOCKED {env}: digest differs from the tested artifact"
    history.append((version, env, registry[version]))
    return f"promoted {version} to {env} ({registry[version]})"

print(promote("pipeline-1.1", "dev", artifact))
print(promote("pipeline-1.1", "test", artifact))
registry["pipeline-1.1"] = build("pipeline-1.1", "2.2")
print(promote("pipeline-1.1", "prod", artifact))
registry["pipeline-1.1"] = artifact
print(promote("pipeline-1.1", "prod", artifact))
print(history)
```

**Reading the output.**

- Dev and test promote digest `160f506232`.
- After a "rebuild" with a newer pandas the digest changes, and production is blocked: the artifact is not the one that was tested.
- With the original artifact restored, production is promoted. The history records who and what (here: version, environment, digest).

**Line by line.**

- The digest stands for the exact contents. Same code with a different dependency is a different digest.
- The gate compares what is about to be deployed with what was tested.


## Choose the Right Release Strategy

A release strategy is how a new version of an application is introduced into production. Five were taught.

### 1. Rolling release

- Say there are 4 instances, all running version 1.
- Two instances are replaced with version 2 while two still run version 1.
- After the new ones are tested successfully, all four run version 2.
- Old instances are gradually replaced by new ones.

```mermaid
flowchart LR
  A["Before<br/>V1 V1 V1 V1"] --> B["Middle<br/>V2 V2 V1 V1"] --> C["After<br/>V2 V2 V2 V2"]
```

### 2. Blue-green

- Two complete environments are maintained, behind a traffic router.
- Blue is the current active environment, running V1.
- Green is the new one, running V2.
- Once the traffic is validated, the complete traffic is switched to green.
- There can be a rollback: if something fails, switch back to blue, provided the state is compatible.

```mermaid
flowchart LR
  U["Traffic"] --> R["Router"]
  R -->|"active"| BL["Blue (V1)"]
  R -.->|"after validation"| GR["Green (V2)"]
```

### 3. Canary

- Start with 100 percent of the traffic on one version.
- Send a small percentage of traffic to the new version.
- Observe the performance, then raise the percentage gradually up to 100 percent.

```mermaid
flowchart LR
  U["Traffic"] --> R["Router"]
  R -->|"95 percent"| V1["V1"]
  R -->|"5 percent"| V2["V2 (canary)"]
```

### 4. Shadow

- V1 is live: the user receives the output of V1.
- V2 is the shadow: it processes a copy of the production input.
- The output of V2 is compared internally with V1.
- The output of V2 does not affect the actual consumer.

```mermaid
flowchart LR
  IN["Production input"] --> V1["V1 (live)"] --> USER["User sees V1 output"]
  IN -->|"copy"| V2["V2 (shadow)"] --> CMP["Compare outputs<br/>internally"]
```

### 5. Feature flag

- A new feature is deployed but remains inactive.
- A feature flag is a switch that controls its activation.
- It separates deployment from activation.

:::note Correction
- Feature flags are a general technique.
- They need no particular platform.
:::

### Choosing a release strategy

A reader's question: how do we decide which strategy to follow? Is there a standard?

- There is no standard. It depends on the requirement and on how complex the application architecture is.
- Rolling: choose it if you want a gradual replacement.
- Blue-green: traffic switches fast, but you need additional infrastructure, because two environments are maintained. That is the limitation.
- Canary: the impact is limited at first, but you must monitor it. Monitoring is the limitation.
- Shadow: there is no consumer impact, but you do duplicate processing.
- Feature flag: activation is controlled, but you must manage the flags, which is also complex.
- There is no single right one. Choose by your requirements.

From the deck:

- Select the strategy by reversibility and impact.

### Choosing the strategy by risk, with a canary run

- Which strategy to choose depends on the business risk and on how easily the change can be reversed.
- Rapid switching: blue-green.
- Test a new model with a limited workload: canary.
- Gradually update application instances: rolling update.
- A fraud-detection model: a shadow release, because predictions can be compared without letting the model influence real transaction decisions.

### Code: a canary that stops itself

This block is added for this site. It sends growing shares of 10,000 requests to the new version and stops if more than 5 percent fail.

```python
import random

def canary(total, steps, bad_rate, seed=3):
    rng = random.Random(seed)
    served = 0
    for share in steps:
        sent = int(total * share)
        errors = sum(rng.random() < bad_rate for _ in range(sent))
        served += sent
        if errors / sent > 0.05:
            return f"stopped at {share:.0%}: {errors}/{sent} errors, {served} requests served by the new version"
    return f"reached 100%, {served} requests served by the new version"

print("good build:", canary(10000, [0.01, 0.1, 0.5, 1.0], 0.001))
print("bad build :", canary(10000, [0.01, 0.1, 0.5, 1.0], 0.2))
print("all at once, bad build:", int(10000 * 0.2), "errors")
```

**Reading the output.**

- Good build: reaches 100 percent. Requests served cumulatively by the new version: 16,100 (100 + 1,000 + 5,000 + 10,000).
- Bad build (20 percent errors): stops at 1 percent with 18 errors out of 100.
- Released all at once, the same bad build would fail about 2,000 requests. The canary limited the harm to 18.

**Line by line.**

- `errors / sent > 0.05` is the gate. Without monitoring, a canary is only a slow release, which is the limitation named above.


## Layer the Data Platform

- The platform is divided into logical layers, and each layer has one responsibility.
- **Source**: where data originates. REST APIs, IoT devices, CSV files, databases, events.
- **Ingestion**: collects data from the sources and records incoming data.
- **Storage**: divided into three zones. Raw keeps the original data. Validated keeps quality-checked data. Curated keeps business-ready data.
- **Transformation**: cleaning, joining, normalisation, aggregation and business logic.
- **Serving**: exposes the processed data to consumers, as dashboards, machine learning features, APIs or reports.
- **Orchestration**: connects all the layers. Prefect is the orchestration tool that coordinates them.

```mermaid
flowchart LR
  S["Source<br/>APIs, files, IoT"] --> I["Ingestion"] --> ST["Storage<br/>raw, validated, curated"] --> T["Transformation"] --> SV["Serving<br/>reports, features, APIs"]
  O["Orchestration (Prefect)"] -.->|"coordinates"| S
  O -.-> I
  O -.-> ST
  O -.-> T
  O -.-> SV
```


## Capstone: Reliable Pipeline Design

- Scenario: daily customer data is collected and used to generate business reports or feed a reporting model.
- The data comes from a database, from APIs and from CSV files.
- It goes through ingestion, then quality gates (checking nulls, duplicates and schema), then a transformation, then a model that generates metrics, then publication.
- That is a reliable pipeline design.
- Before deploying to production, verify reliability, security, reproducibility and maintainability.
- The pipeline must not work only on a developer's machine. It must be operable reliably in production.

From the deck:

- Define the contract, the quality gates and the owners.
- Split the workflow into flows and tasks.
- Choose retries, caching and backfill behaviour.
- Design the CI/CD path and production controls.
- Present the monitoring signals and an incident response plan.

### One picture of the whole session

A reader asked for a single picture that relates the concepts: how the workflow starts, how the data flows, how the release happens. This diagram is added for this site.

The deck has no single figure that relates all the concepts, so this one is drawn for this site.

```mermaid
flowchart TB
  DEV["Developer pushes code"] --> CI["GitHub Actions: lint, tests,<br/>contract check, scans"]
  CI --> ART["One versioned artifact"]
  ART --> REL["Release: rolling, blue-green,<br/>canary, shadow, flag"]
  REL --> ORCH["Prefect: schedule or event<br/>work pool, worker"]
  SRC["Sources"] --> ORCH
  ORCH --> LAY["Ingest, validate, transform, serve<br/>idempotent tasks, retries, cache"]
  LAY --> MON["Observe: freshness, volume,<br/>SLOs, lineage"]
  MON -->|"alert"| INC["Incident: rerun, rollback, backfill"]
  INC -.-> ORCH
  LAY -.-> DR["Backups and second region<br/>RTO and RPO"]
```


## Production Readiness Review

- A pipeline that ran successfully once is not thereby production ready.
- It must continue to operate reliably, handle failures, recover safely and satisfy the business expectation.
- The requirements for a production-grade pipeline: ownership, versioning, testing, deployment, observability and security.

| Check | Question |
| --- | --- |
| Ownership | Are the owner and the consumer expectations documented? |
| Versioning | Are code, contracts, environments and parameters versioned? |
| Testing | Do tests cover the transformations and the integration boundaries? |
| Deployment | Are deployment, rollback and backfill procedures proven? |
| Observability | Are dashboards and actionable alerts active? |
| Security and cost | Are security, cost, retention and audit requirements satisfied? |


## Announcements and assignment notes

*Said in the class, outside the slides. Kept here so that nothing from the meeting is lost.*

:::note Added for this site
Course logistics change. Check the course portal and the latest announcement before relying on any date or rule below.
:::

### Webinars and the schedule

- The DataOps pipeline with Prefect was walked through in the first webinar. MLflow is covered in the second webinar, scheduled later in the week of the class. The exact day was not fixed in the class.
- The webinars cover the practical side: OpenAI APIs, LLM and SLM, RAG and chatbots. The class covers the theory, so attend both.
- A reader asked for the whole schedule in one place: the EC-1 components, the webinars, the quizzes and the assignments. Webinar invitations arrive only as Teams invites, which are easy to miss.
- Reply: the schedule will be put into a table by hand and posted as an announcement.

### A picture that connects the concepts

- A reader asked for one picture of the whole session: how the workflow starts, how the data flows and how the release happens.
- Reply: two or three slides with that diagram will be added to the deck. The picture above under the capstone is drawn for this site in the same spirit.
- The deck is useful for EC-3, which is open book.

### The assignment

- Prefect has built-in REST APIs. For the part of the assignment that asks you to see a response from an API, you may use the Prefect API. You need not build a separate one.
- If you need your own business rules or custom authentication, you can build a custom API, for example with Flask.
- **Submission.** Each team member uploads the same document individually, even with four members. The earlier instruction "no need of individual submission" was a mistake and is withdrawn. Individual uploads let the evaluator update marks easily. Mention the group in the document.
- **Video.** The video link goes inside the document, because the course portal accepts no file above 10 MB. The video should run about 8 to 10 minutes, a minute or two either way is fine. One person may explain the project. A video with text captions instead of speech is accepted.
- **Cloud access.** There is no separate cloud account. Log into the lab environment (Prayog Shala) at least once, because usage there is tracked. The code and steps are given for the webinars, and you can follow them there. The assignment document lists several orchestration options, and Prefect is the open-source one.
- **Restarts.** The lab VMs can be terminated and the pipeline then has to be restarted. There is no fix from the instructor, since another team runs the lab. Do the assignment in one sitting.

### Past questions

- A sample paper will be shared so you can see how the examination works.

## Where the course goes next

- The next class concentrates on machine learning pipelines: MLOps, MLflow, AWS SageMaker and API-driven ML pipelines.
- That covers model development and training. APIs are required for it.
- MLflow in practice is a separate webinar.


## Common mistakes

1. **Retraining automatically when drift appears.**
   - It feels right because drift means the model is stale.
   - Instead: investigate first, and retrain only with validation and approval.
2. **Releasing everything the same way.**
   - It feels right because one process is simpler.
   - Instead: choose by risk and reversibility. A fraud model suits a shadow run, a UI change suits a flag.
3. **Calling a pipeline ready because it ran once.**
   - It feels right because the output looked correct.
   - Instead: run the readiness review: ownership, tests, rollback, alerts, security and cost.

## Practice questions

:::note Added for this site
The class had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Stretch).</strong> A new fraud model must be tried on real traffic without affecting any customer decision. Which release strategy, and why?</summary>

- Shadow.
- The new model processes a copy of the production input, and its outputs are only compared with the live ones.

</details>

<details>
<summary><strong>Q2 (Stretch).</strong> A canary sends 1 percent of 10,000 requests to a build that fails 20 percent of the time. How many failures do you expect, and what does the alternative cost?</summary>

- The canary sees 100 requests, so about 20 failures.
- Releasing to everyone would fail about 2,000 requests.

</details>


<details>
<summary><strong>Q3 (Easy).</strong> A loan model was trained on applicants with an average income of 100,000, and now applicants average 300,000. Separately, in a crisis, customers buy less than the model expects. Name each kind of drift.</summary>

- The income shift is data drift: the distribution of the inputs changed.
- The buying change is concept drift: the relationship between inputs and the target changed.
- Evaluate the model by segment, and retrain if performance falls below the threshold, after validation and approval.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A candidate model scores 0.91 against an approved baseline of 0.93. Should it be promoted?</summary>

- No. Only artifacts that pass the quality criteria are promoted, and the candidate is below the baseline.
- Keep its metadata (run id, training data, feature definitions) so the decision can be audited.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Put these in the order a pull request meets them: unit tests, linting, deployment, security scan, schema and contract validation, integration tests.</summary>

- Linting, unit tests, schema and contract validation, security scanning, integration tests, then deployment.
- Deployment is blocked until the required checks pass.

</details>

<details>
<summary><strong>Q6 (Easy).</strong> A pipeline ran successfully last night. Is it production ready?</summary>

- Not necessarily. A successful run is not enough.
- It needs documented ownership, versioned code and contracts, tests, proven deployment, rollback and backfill, active dashboards and alerts, and satisfied security, cost, retention and audit requirements.

</details>

## Go deeper

- The course deck "Lecture 5 and 6".
- [CI/CD for data pipelines](/docs/bits/api-driven-cloud-architecture/session-5/ci-cd-for-data-pipelines), for workflows and quality gates in GitHub Actions.
- No outside source was opened for this chapter.

## Check yourself

- I can list what to store with each artifact and what a baseline is for.
- I can tell data drift from concept drift, and say what happens when performance drops below a threshold.
- I can list the six ways to protect a production environment.
- I can name the CI quality gates and what each blocks.
- I can describe rolling, blue-green, canary, shadow and feature flags, and choose one by risk and reversibility.
- I can name the layers of a data platform and the three storage zones.
- I can run the readiness checklist on a pipeline.

## Where to go next

- Back: [Running pipelines](/docs/bits/api-driven-cloud-architecture/session-6/running-pipelines).
- Revision: the [Session 6 cheatsheet](/docs/bits/api-driven-cloud-architecture/session-6/cheatsheet).
- Next class: API-driven machine learning pipelines. No recording is available yet.
