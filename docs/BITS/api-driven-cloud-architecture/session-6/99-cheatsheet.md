---
id: bits-api-s6-cheatsheet
title: "Session 6 cheatsheet: reliable production data pipelines, by slide title"
sidebar_label: "99 · Cheatsheet"
sidebar_position: 99
slug: /bits/api-driven-cloud-architecture/session-6/cheatsheet
description: "One-page revision of session 6 with the deck slide titles as headings, in deck order: contracts, schema evolution, batch or streaming, incremental loads, backfills, idempotency, retries, caching, incidents, SLOs, lineage, disaster recovery, artifacts, containers, cost, work pools, concurrency, events, parameters, secrets, the Prefect API, drift, release, platform layers and readiness."
tags: [bits, api]
---

**In one line.** A reliable production pipeline has a contract at its edges, loads only what is new, can be run twice without harm, retries only what a retry can fix, ships one tested artifact, and has a plan for failure.

## Before you start: ideas to know

Page: [Before you start](/docs/bits/api-driven-cloud-architecture/session-6/before-you-start). The page is background written for this site, not class material.

| Idea | Plain meaning | Number to check |
| --- | --- | --- |
| Data contract | Agreement on fields, types and rules | `age` is an integer from 0 to 100 |
| Incremental | Process only new or changed records | 10 new of 10,000: read 10 |
| Backfill | Reprocess wrong partitions | Days 5 to 7 of 15: 3 partitions |
| Idempotent | Repeating gives the result of doing it once | Append 5 times: 5 rows. Upsert: 1 row |
| Backoff | Growing wait between retries | 1, 2, 4, 8 s: 15 s in total |
| Error budget | 100 percent minus the SLO | SLO 99 percent: 1 percent |
| Canary | Send a small share to the new version first | 1 percent of 10,000 requests: 100 |
| RTO and RPO | Longest downtime and longest data loss, in time | Hourly backups: up to 60 minutes lost |

## Part 1: contracts to caching

Chapter: [Contracts to caching](/docs/bits/api-driven-cloud-architecture/session-6/contracts-batch-backfill).

### Typical GitHub Actions: workflow structure

- Workflow: an automated process of one or more jobs, a YAML file under the workflows folder.
- Event: what triggers it (push, pull request, schedule). Job: a collection of steps, parallel by default. `needs` makes deployment wait for the others.
- Runner: where a job runs (Ubuntu, macOS, Windows). Step: one operation. Action: a reusable unit.

### Data Contracts Prevent Breakage

- An agreement between producer and consumer about the structure, quality and meaning of data.
- It holds fields and types, constraints (not null, unique, a range), freshness and meaning, and names the owners.
- Validate at ingestion and again before the data reaches consumers. Alert both sides on failure.
- Version the contracts. A breaking change is treated like a breaking API change.
- Demo result: 3 violations in 4 records (age 130, a null id, a repeated id 101).

### Plan for Schema Evolution

- Optional new field: compatible. New required field, rename, type change: breaking.
- A silent change of meaning (monthly salary becomes annual) keeps name and type, and is the hardest to detect.
- Backward compatible: a new reader understands old data. Forward compatible: an old reader understands new data.
- Deprecate before removing. Record the schema version with every published dataset.

### Choosing Batch or Streaming

| Mode | How it processes | Suits | Latency |
| --- | --- | --- | --- |
| Batch | Collect for a period, then process together | Payroll, daily reports, monthly billing | Highest |
| Micro-batch | Small group every few seconds or minutes | Dashboard refreshed each minute | In between |
| Stream | Each event as it arrives | Card fraud checks, IoT sensors | Lowest |

- Choose from the business requirement, with the simplest design that meets the need. Streaming adds state, ordering, replay and monitoring.
- Measured mean wait: daily batch 43,015.17 s (formula 43,200), 60 s micro-batch 30.10 s, 10 s micro-batch 5.00 s.

### Process Data Incrementally

- Watermark: how far the pipeline has successfully processed. Stable key: lets an update merge without a duplicate (upsert).
- Checkpoint: records progress. Move it only after publishing succeeds.
- Order of a run: read new data, process, publish, update the checkpoint.
- Plan for late-arriving and corrected data: re-read a recent window and de-duplicate on the stable key. Test restart before production.
- Numbers: full reload scans 10,010 rows, incremental scans 10 (about 0.1 percent). Checkpoint moved first, crash after 5,999 records: 4,001 records lost without an error.

### Partition for Safer Backfills

- Partition by a meaningful time or business key. Keep the boundaries the same across stages.
- Backfill only the wrong partitions: selective recovery, parallel work, lower cost. Avoid tiny partitions.
- Run partitions in parallel only if independent. A partition that needs the previous day's closing balance must wait.
- Validate totals before replacing published output. Incremental handles new or changed data. Backfill handles missing or incorrect data.
- Numbers: 1,950 rows without partitions against 350 with 3 partitions (17.9 percent). Overwrite ends at 1,950 rows. Append ends at 2,230, which is 280 too many.

### Make Every Task Idempotent

- Safe to repeat: the same final result as running once. Use deterministic keys and an upsert.
- Naive insert, 5 runs: 5 rows. Upsert on a key, 5 runs: 1 row. A correction updates the same row.
- Write elsewhere, then publish in one step: a crash leaves the published output untouched.

### Retry the Right Failures

- Transient (network, rate limit, temporary service): retry. Data quality, code defect, capacity and missing dependency: fix or escalate to the owner.
- Use exponential backoff, a maximum count, a cap and a timeout.

| Schedule | Delays | Total |
| --- | --- | --- |
| Fixed, 5 attempts | 1, 1, 1, 1 | 4 s |
| Exponential, 5 attempts | 1, 2, 4, 8 | 15 s |
| Capped at 10, 8 attempts | 1, 2, 4, 8, 10, 10, 10 | 45 s |

- Jitter spreads the load: peak 1,000 with none, 216 with equal jitter, 117 with full jitter. It does not change the chance of success.
- Chance of success with failure 1 in 2: 1 attempt 0.5, 3 attempts 0.875, 5 attempts 0.96875, 8 attempts 0.99609 (worst wait 127 s). The formula assumes independent failures. A real outage is correlated, so the real chance is lower.
- Demo: a flaky call succeeds on attempt 3. `10 / 0` escalates after 1 attempt. A blind loop fails 10 of 10.

### Cache with Clear Invalidation

- Cache key identifies the inputs and conditions (code, parameters, data version). TTL: how long a cached result stays valid.
- Demo: changing the data or the code gives a new key and a miss. Saved 30 of 90 minutes.

## Part 2: observe, respond, recover

Chapter: [Observing, responding and recovering](/docs/bits/api-driven-cloud-architecture/session-6/slo-lineage-execution).

### Incident Response Needs Owners

- Steps: detect, triage, contain, recover, communicate, review (blameless, RCA).

| Cause | Recovery |
| --- | --- |
| Failed task, such as a network failure | Rerun |
| Faulty release | Rollback |
| Missing or incorrect data | Backfill |

- Worked incident: 100,000 records a day normally, 20,000 today.

### Define Reliability with SLOs

- SLI: the measurement. SLO: the target. SLA: the commitment, with consequences. Common SLIs: success rate, data freshness, duration.
- Error budget is 100 percent minus the SLO. 30 days is 43,200 minutes: 99 percent gives 432, 99.9 percent gives 43.2, 99.99 percent gives 4.32.
- Demo: 197 of 200 on time is 98.5 percent, under 99 percent. Budget 2 late reports, 3 late, overspent by 1.
- Hourly pipeline: 720 runs in 30 days, budget 0.72 of a run at 99.9 percent, so one failed run breaks it.
- At 99.5 percent, 185 minutes of incidents use 85.6 percent of 216 minutes. The SLO holds. When the budget is used up, reliability work comes before new features.

### Lineage Speeds Impact Analysis

- Upstream lineage traces backward (root cause). Downstream lineage traces forward (impact).
- Impact analysis: removing the address column touches 2 consumers (churn model, dashboard). Notify the owners before the change.

### Observe Data and Operations

- Data signals: freshness, volume, distribution, lineage. Pipeline signals: success rate, duration, retry count, queue time.
- An alert should name a condition that needs action. A late table shows which workflows are delayed.

### Design for Disaster Recovery

- RTO: longest acceptable downtime. RPO: longest acceptable data loss, in time. Example: RTO 1 hour, RPO 15 minutes.
- Back up code, configuration, metadata and critical data. Test recovery in isolation.
- A second region lowers RTO but never to zero: detection and traffic switching still take time.
- Exercise: single region (60 min loss, 145 min restore) fails RPO 15 and RTO 60. Two regions (5 min, 15 min) pass. Those step times are invented for the exercise.

### Promote One Tested Artifact

- Build once, test, promote the same artifact through environments: build once, deploy many times.
- Reason: pandas 2.1 in testing and 2.2 in a rebuild means production differs from what was tested.
- Keep an audit trail: who promoted which version, and when. Support rollback to a known-good release.
- Promotion gate: production is blocked if the artifact digest differs from the tested one.

### Containers Improve Consistency

- Application plus runtime dependencies in one package, so every system behaves the same.
- Pin base images and versions, keep environment settings outside the image, run with least privilege, scan images, use the same image everywhere.

## Part 3: running pipelines

Chapter: [Running pipelines](/docs/bits/api-driven-cloud-architecture/session-6/running-pipelines).

### Optimize Cost Without Added Risk

- Right-sizing: match compute to the workload (2 GB of RAM on a 32 GB machine wastes money). Caching. Incremental processing. Scheduling non-urgent jobs when cheaper.
- Balance savings against latency, recovery time and reliability.

### Choose the Right Work Pool

- A work pool is a queue tied to a kind of infrastructure: process (local development), Docker (containerised), Kubernetes (cloud-native), VM (dedicated). Each has its own worker.
- Use several pools when workloads differ, for example CPU transformations and GPU training.

### Control Worker Concurrency

| Idea | Meaning |
| --- | --- |
| Concurrency limit | Cap on tasks at once, to protect a shared database |
| Scale out | More workers in parallel |
| Scale up | More CPU and memory for one worker |
| Back pressure | Downstream slower than upstream |
| Concurrency against parallelism | In progress in the same period against executing at the same moment |

- Back pressure example: 1,000 per second in, 200 out, backlog grows 800 per second (48,000 after a minute). Five consumers match a 1,000 per second producer.
- A limit protects a shared resource. It does not drain a backlog. Raise consumer capacity, or use micro-batching or rate limiting.

### Trigger Workflows with Events

- Scheduled against event-driven. De-duplicate on the event ID, pass file name and event ID as parameters, replay safely with idempotent processing.
- Demo: 3 events (one repeated) give 2 outputs. Replay changes nothing.

### Separate Parameters and Config

- Parameters are per run (date, region, batch size). Configuration is per environment (storage location). Secrets are kept apart. An API key is a secret.

### Protect Secrets and Identity

- Never hard-code secrets: they leak through repositories, logs and shared files. Use environment variables from a secret manager or CI secrets.
- Least privilege. Rotate credentials. Revoke unused ones. Keep secrets out of logs. Audit access.

### Automate with the Prefect API

- Other applications can query runs and trigger parameterised runs. A custom API (for example with Flask) is optional.

## Part 4: models, release and readiness

Chapter: [Models, environments, release and readiness](/docs/bits/api-driven-cloud-architecture/session-6/release-and-readiness).

### Track Artifacts with Runs

- Every artifact carries a version, a timestamp and a run id. Baseline: the approved model new models are compared against. Promote only what passes the quality criteria.

### Monitor Models in Production

- Data drift: the input distribution changes over time. Concept drift: the relation between inputs and target changes.
- Evaluate by segment. Retrain if performance falls below a threshold. Do not automate retraining without validation and approval.

### Protect Production Environments

- Stricter than development: no automatic unrestricted deploy rights, scoped secrets, no concurrent deploys that interfere (including schema changes), an auditable deployment history.

### Build CI Quality Gates

- Lint, unit tests, schema and contract checks, dependency and image scans, integration tests. Block deployment until they pass.

### Choose the Right Release Strategy

| Strategy | What it does | Limitation |
| --- | --- | --- |
| Rolling | Old instances replaced gradually by new ones | Choose it for gradual replacement |
| Blue-green | Two environments, switch traffic | Extra infrastructure |
| Canary | Small share of traffic to the new version | Needs monitoring |
| Shadow | New version processes a copy, output not used | Duplicate processing |
| Feature flag | Feature deployed but inactive | Flags must be managed |

- There is no standard. Choose by reversibility and impact. Fraud model: shadow.
- Canary demo: good build reaches 100 percent (16,100 requests served). Bad build stops at 1 percent with 18 errors of 100. All at once it would fail about 2,000.

### Layer the Data Platform

| Layer | Job |
| --- | --- |
| Source | Where data originates: APIs, IoT, CSV, databases, events |
| Ingestion | Collect and record incoming data |
| Storage | Raw (original), validated (quality checked), curated (business ready) |
| Transformation | Clean, join, normalise, aggregate |
| Serving | Dashboards, ML features, APIs, reports |
| Orchestration | Connects all layers (Prefect) |

### Capstone: Reliable Pipeline Design

- Scenario: daily customer data feeds a reporting model. Sources, ingestion, quality gates (nulls, duplicates, schema), transformation, model, publish.
- Before production verify reliability, security, reproducibility and maintainability.

### Production Readiness Review

| Check | Question |
| --- | --- |
| Ownership | Owner and consumer expectations documented? |
| Versioning | Code, contracts, environments, parameters versioned? |
| Testing | Transformations and integration boundaries covered? |
| Deployment | Deploy, rollback and backfill proven? |
| Observability | Dashboards and actionable alerts active? |
| Security and cost | Security, cost, retention, audit satisfied? |

## Announcements from the class

- Assignment: each team member uploads the same document individually, with the video link inside it (the portal takes no file above 10 MB). Video about 8 to 10 minutes. The Prefect API may be used for the API part.
- MLflow is in the second webinar. A schedule table and a sample paper will be shared. Details: [Announcements and assignment notes](/docs/bits/api-driven-cloud-architecture/session-6/release-and-readiness).

## Open items

- Prefect was not run in any chapter. The code uses the standard library (plus numpy, pandas and networkx) and imitates the behaviour.
- No GitHub, Prefect or cloud account was used.
- The labs were type-checked but not opened in a browser for this restructure.
- The success formula assumes independent failures. Real outages are correlated.
- The RTO and RPO step times are invented for the exercise.
- Jitter, the success formula and the checker are added for this site, not class material.
- There was no in-class quiz. All practice questions are added for this site.
- The next class covers machine learning pipelines (MLOps, MLflow, AWS SageMaker).

## Traps

- Moving the checkpoint before publishing.
- Retrying a permanent failure.
- Append instead of upsert in a backfill.
- Rebuilding for each environment.
- Treating a concurrency limit as a cure for a backlog.
- Hard-coding an API key.
- Assuming a second region means zero downtime.
- Retraining automatically on drift.
