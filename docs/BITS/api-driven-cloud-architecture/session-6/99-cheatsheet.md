---
id: bits-api-s6-cheatsheet
title: "Session 6 cheatsheet: reliable production data pipelines"
sidebar_label: "99 · Cheatsheet"
sidebar_position: 99
slug: /bits/api-driven-cloud-architecture/session-6/cheatsheet
description: "One-page revision sheet for session 6: contracts, batch and streaming, incremental loads and backfills, SLOs, lineage, incidents, work pools, idempotency, retries, release strategies, secrets and recovery objectives."
tags: [bits, api]
---

**In one line.** A reliable production pipeline has a contract at its edges, loads only what is new, can be run twice without harm, retries only what a retry can fix, ships one tested artifact, and has a plan for failure.

## Before you start: ideas to know

Page: [Before you start](/docs/bits/api-driven-cloud-architecture/session-6/before-you-start).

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

- The page is background written for this site, not class material.

## Chapter 1: Contracts, batch, streaming and backfills

Chapter: [Contracts, batch, streaming and backfills](/docs/bits/api-driven-cloud-architecture/session-6/contracts-batch-backfill).

### Data contracts and schema evolution

- A data contract is an agreement between producer and consumer about the structure, quality and meaning of data.
- It holds fields and types, and constraints such as not null, unique, or a range.
- Validate at ingestion and again before the data reaches consumers.
- Version the contracts. A breaking change is treated like a breaking API change.
- Optional new field: compatible. New required field, rename, type change: breaking.
- Never change the meaning of a field silently. Deprecate a field before removing it.
- Demo result: 3 violations in 4 records (age 130, a null id, a repeated id 101).

### Batch, micro-batch and stream

| Mode | How it processes | Suits | Latency |
| --- | --- | --- | --- |
| Batch | Collect for a period, then process together | Payroll, daily reports, monthly billing | Highest |
| Micro-batch | Small group every few seconds or minutes | Dashboard refreshed each minute | In between |
| Stream | Each event as it arrives | Card fraud checks, IoT sensors | Lowest |

- Choose from the business requirement, with the simplest design that meets the need.
- Measured mean wait: daily batch 43,015.17 s (formula 43,200), 60 s micro-batch 30.10 s, 10 s micro-batch 5.00 s.

### Incremental processing

- Watermark: how far the pipeline has successfully processed.
- Stable key: identifies a record, so an update merges without a duplicate (upsert).
- Checkpoint: records progress. Move it only after publishing succeeds.
- Order of a run: read new data, process, publish, update the checkpoint.
- Plan for late-arriving and corrected data: re-read a recent window and de-duplicate on the stable key.
- Numbers: full reload scans 10,010 rows, incremental scans 10 (about 0.1 percent).
- Checkpoint moved first, crash after 5,999 records: 4,001 records lost without an error.

### Partitions and backfills

- Partition by key, date, region or department.
- Backfill only the wrong partitions: selective recovery, parallel work, lower cost.
- Do not make partitions very small: tiny files add overhead.
- Incremental handles new or changed data. Backfill handles missing or incorrect data.
- Numbers: 1,950 rows without partitions against 350 with 3 partitions (17.9 percent).
- Overwrite ends at 1,950 rows. Append ends at 2,230, which is 280 too many.

### Retrying write failures

- Retry only failures that go away by themselves. A code defect needs an owner.
- Demo: a flaky call succeeds on attempt 3. `10 / 0` escalates after 1 attempt. A blind loop fails 10 of 10.

## Chapter 2: Observability, SLOs, lineage and execution

Chapter: [Observability, SLOs, lineage and execution](/docs/bits/api-driven-cloud-architecture/session-6/slo-lineage-execution).

### Incident response

- Steps: detect, triage, contain, recover, communicate, review (RCA).
- Recovery tools:

| Cause | Recovery |
| --- | --- |
| Failed task, such as a network failure | Rerun |
| Faulty release | Rollback |
| Missing or incorrect data | Backfill |

- Worked incident: 100,000 records a day normally, 20,000 today.

### SLI, SLO, SLA and the error budget

- SLI: the measurement. SLO: the target. SLA: the commitment, with consequences.
- Common SLIs: success rate, data freshness, duration.
- Error budget is 100 percent minus the SLO.
- 30 days is 43,200 minutes: 99 percent gives 432, 99.9 percent gives 43.2, 99.99 percent gives 4.32.
- Demo: 197 of 200 on time is 98.5 percent, under 99 percent. Budget 2 late reports, 3 late, overspent by 1.
- Hourly pipeline: 720 runs in 30 days, budget 0.72 of a run at 99.9 percent, so one failed run breaks it.
- At 99.5 percent, 185 minutes of incidents use 85.6 percent of 216 minutes. The SLO holds.
- When the budget is used up, reliability work comes before new features.

### Observability and lineage

- Data signals: freshness, volume, distribution, lineage. Pipeline signals: success rate, duration, retry count.
- Upstream lineage traces backward (root cause). Downstream lineage traces forward (impact).
- Impact analysis: removing the address column touches 2 consumers (churn model, dashboard).
- A late table shows which workflows are delayed.

### Promote one tested artifact

- Build once, test, promote the same artifact through environments: build once, deploy many times.
- Reason: pandas 2.1 in testing and 2.2 in a rebuild means production differs from what was tested.
- Keep an audit trail: who promoted which version, and when.
- Container: application plus runtime dependencies, so every system behaves the same.

### Cost

- Right-sizing: match compute to the workload (2 GB of RAM on a 32 GB machine wastes money).
- Caching: reuse the result of an expensive calculation for unchanged inputs.
- Incremental processing: only new or modified records.
- Scheduling: run non-urgent jobs when resources are cheaper.
- Balance savings against latency, recovery time and reliability.

### Concurrency, scaling, pools and events

| Idea | Meaning |
| --- | --- |
| Concurrency limit | Cap on tasks at once, to protect a shared database |
| Scale out | More workers in parallel |
| Scale up | More CPU and memory for one worker |
| Work pool | Queue tied to a kind of infrastructure: process, Docker, Kubernetes, VM |
| Back pressure | Downstream slower than upstream |
| Concurrency against parallelism | In progress in the same period against executing at the same moment |

- Back pressure example: 1,000 per second in, 200 out, backlog grows 800 per second (48,000 after a minute).
- A limit protects a shared resource. It does not drain a backlog. Raise consumer capacity, or use micro-batching or rate limiting.
- Five consumers match a 1,000 per second producer.
- Events: scheduled against event-driven, de-duplicate on the event ID, pass file name and event ID as parameters, replay safely.
- Demo: 3 events (one repeated) give 2 outputs. Replay changes nothing.
- Parameters are per run. Configuration is per environment. Secrets are kept apart. An API key is a secret.

## Chapter 3: Idempotency, retries, security and release

Chapter: [Idempotency, retries, security and release](/docs/bits/api-driven-cloud-architecture/session-6/idempotency-release).

### Idempotency

- Safe to repeat: same final result as running once.
- Naive insert, 5 runs: 5 rows. Upsert on a key, 5 runs: 1 row. A correction updates the same row.
- Write elsewhere, then publish in one step: a crash leaves the published output untouched.

### Retries and backoff

| Schedule | Delays | Total |
| --- | --- | --- |
| Fixed, 5 attempts | 1, 1, 1, 1 | 4 s |
| Exponential, 5 attempts | 1, 2, 4, 8 | 15 s |
| Capped at 10, 8 attempts | 1, 2, 4, 8, 10, 10, 10 | 45 s |

- Set a maximum count, a cap and a timeout.
- Jitter spreads the load: peak 1,000 with none, 216 with equal jitter, 117 with full jitter.
- Jitter does not change the chance of success.
- Chance of success with failure 1 in 2: 1 attempt 0.5, 3 attempts 0.875, 5 attempts 0.96875, 8 attempts 0.99609 (worst wait 127 s).
- With failure 0.9, 5 attempts succeed 0.4095 of the time.
- The formula assumes independent failures. A real outage is correlated, so the real chance is lower.

### Caching

- Cache key identifies the inputs and conditions (code, parameters, data version).
- TTL: how long a cached result stays valid.
- Demo: changing the data or the code gives a new key and a miss. Saved 30 of 90 minutes.

### Drift and artifacts

- Data drift: the input distribution changes over time.
- Concept drift: the relation between inputs and target changes.
- Evaluate by segment. Retrain if performance falls below a threshold. Do not automate retraining without validation and approval.
- Every artifact carries a version, a timestamp and a run id. Baseline: the approved model new models are compared against.

### Production controls

- Stricter than development: no automatic unrestricted deploy rights.
- Scope secrets to the environment.
- Two versions deployed at once may interfere, including schema changes.
- Keep an auditable deployment history.

### Five release strategies

| Strategy | What it does | Limitation |
| --- | --- | --- |
| Rolling | Old instances replaced gradually by new ones | Choose it for gradual replacement |
| Blue-green | Two environments, switch traffic | Extra infrastructure |
| Canary | Small share of traffic to the new version | Needs monitoring |
| Shadow | New version processes a copy, output not used | Duplicate processing |
| Feature flag | Feature deployed but inactive | Flags must be managed |

- There is no standard. Choose by requirement and architecture.
- Canary demo: good build reaches 100 percent (16,100 requests served). Bad build stops at 1 percent with 18 errors of 100. All at once it would fail about 2,000.

### Platform layers

| Layer | Job |
| --- | --- |
| Source | Where data originates: APIs, IoT, CSV, databases, events |
| Ingestion | Collect and record incoming data |
| Storage | Raw (original), validated (quality checked), curated (business ready) |
| Transformation | Clean, join, normalise, aggregate |
| Serving | Dashboards, ML features, APIs, reports |
| Orchestration | Connects all layers (Prefect) |

- Reliable pipeline scenario: sources, ingestion, quality gates (nulls, duplicates, schema), transformation, model, publish.
- Before production verify reliability, security, reproducibility and maintainability.

### Disaster recovery

- RTO: longest acceptable downtime. RPO: longest acceptable data loss, in time.
- Example: RTO 1 hour, RPO 15 minutes.
- A second region lowers RTO but never to zero: detection and traffic switching still take time.
- Exercise: single region (60 min loss, 145 min restore) fails RPO 15 and RTO 60. Two regions (5 min, 15 min) pass.
- Those step times are invented for the exercise.

### Secrets, API and CI gates

- Never hard-code secrets: they leak through repositories, logs and shared files.
- Use environment variables from a secret manager or CI secrets.
- Least privilege. Rotate credentials. Revoke unused ones.
- The Prefect API lets other applications query and trigger runs. A custom API (for example with Flask) is optional.
- Promotion gate: production is blocked if the artifact digest differs from the tested one.

### Production readiness review

| Check | Question |
| --- | --- |
| Ownership | Owner and consumer expectations documented? |
| Versioning | Code, contracts, environments, parameters versioned? |
| Testing | Transformations and integration boundaries covered? |
| Deployment | Deploy, rollback and backfill proven? |
| Observability | Dashboards and actionable alerts active? |
| Security and cost | Security, cost, retention, audit satisfied? |

## Open items

- Prefect was not run in any chapter. The code uses the standard library (plus numpy, pandas and networkx) and imitates the behaviour.
- No GitHub, Prefect or cloud account was used.
- The chapter 2 lab was type-checked but not opened in a browser.
- Chapter 3: the success formula assumes independent failures. Real outages are correlated.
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
