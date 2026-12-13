---
id: bits-api-s6-prereqs
title: "Before you start: contracts, retries, release and recovery in plain words"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/api-driven-cloud-architecture/session-6/before-you-start
description: "Plain background for session 6: what a data contract, a watermark, an idempotent write, a retry with backoff, an SLO, a canary release and a recovery objective mean, each with a small number you can check by hand."
tags: [bits, prerequisites, dataops, reliability]
---

**In one line.** This page gives the plain background that session 6 takes for granted: ten ideas for running a data pipeline reliably in production, each with a number you can check on paper.

:::tip Before you start
- Reading time: about 25 minutes. Sessions 4 and 5 help. These refreshers are enough: [DataOps: an introduction](/docs/bits/api-driven-cloud-architecture/session-4/dataops-introduction) and [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth).
- Know that Prefect runs flows and tasks with retries and caching: [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration).
- After this page you can explain each session 6 term in one sentence, do the small sums by hand, and tell which chapter teaches what.
:::

:::note Added for this site
This background is written for this site to support the session. It is not class material, and the session chapters do not repeat it. Class meeting 6 took place on 5 December 2026. There was no quiz in the class.
:::

## What the session covers

- Session 5 ended with automated checks on every code change (GitHub Actions).
- Session 6 asks the next question: how do we deploy, manage, monitor and maintain a pipeline that must be reliable in production?
- The work is DataOps with Prefect and GitHub Actions. Prefect in practice is covered in a separate webinar.

```mermaid
flowchart LR
  A["1 Contracts to caching"] --> B["2 Observe, respond,<br/>recover"]
  B --> C["3 Running pipelines"]
  C --> D["4 Release and<br/>readiness"]
```

| Chapter | Slide titles it follows | Question it answers |
| --- | --- | --- |
| [1 · Contracts to caching](/docs/bits/api-driven-cloud-architecture/session-6/contracts-batch-backfill) | Data Contracts, Schema Evolution, Batch or Streaming, Incremental, Backfills, Idempotent, Retry, Cache | What do producer and consumer promise each other, how do we load and redo only what is needed, and how do we repeat and retry safely? |
| [2 · Observe, respond, recover](/docs/bits/api-driven-cloud-architecture/session-6/slo-lineage-execution) | Incident Response, SLOs, Lineage, Observe, Disaster Recovery, One Tested Artifact, Containers | How do we know a pipeline is healthy, who is hurt when it breaks, and how do we recover and ship the same thing we tested? |
| [3 · Running pipelines](/docs/bits/api-driven-cloud-architecture/session-6/running-pipelines) | Cost, Work Pool, Concurrency, Events, Parameters and Config, Secrets, Prefect API | How do we run it cheaply, in the right place, without overload, from the right trigger, with secrets safe? |
| [4 · Release and readiness](/docs/bits/api-driven-cloud-architecture/session-6/release-and-readiness) | Artifacts, Model Monitoring, Production, CI Gates, Release Strategy, Platform Layers, Capstone, Readiness Review | When is a pipeline ready, and how do we release it safely? |

## The ideas, one at a time

### 1. A data contract

- A data contract is an agreement between the service that produces data and the system that consumes it.
- It names the fields, their types and simple rules.
- Example: `customer_id` must not be null and must be unique. `age` must be an integer from 0 to 100.
- If the producer renames `customer_id` to `customer_key`, the consumer breaks. The contract catches that before the data is used.

### 2. Batch, streaming and micro-batch

- Batch: collect for a period, then process together. A daily sales report at midnight.
- Streaming: process each event as it arrives. A card payment checked for fraud.
- Micro-batch: process a small group every few seconds or minutes. A dashboard refreshed every minute.
- Example sum: 10,000 orders arrive per minute. A one-minute micro-batch handles 10,000 orders at a time.

### 3. Incremental load and a watermark

- Incremental means process only new or changed records.
- A watermark is the timestamp up to which the pipeline has already succeeded.
- Example: 10,000 records exist and 10 are new. Incremental reads 10, not 10,000.

### 4. Partitions and a backfill

- A partition is one slice of the data, for example one day.
- A backfill reprocesses old slices that were wrong.
- Example: 15 days of data, days 5 to 7 are wrong. Backfill 3 partitions, not 15.

### 5. Idempotent writes

- Idempotent means repeating gives the same final result as doing it once.
- Example: insert transaction `T1001` five times with a plain append gives 5 rows. An upsert keyed on `T1001` gives 1 row.
- Upsert means update if it exists, insert if it does not.

### 6. Retry with exponential backoff

- A retry runs a failed step again. Backoff makes the wait grow: 1 s, 2 s, 4 s, 8 s.
- Add up the waits for 5 attempts: 1 + 2 + 4 + 8 = 15 s.
- Retry only failures that go away by themselves, such as a busy network. A division by zero needs a code fix.

### 7. An SLO and an error budget

- An SLI is a measurement, such as the percentage of reports ready before 7 a.m.
- An SLO is the target for that measurement, such as 99 percent.
- The error budget is 100 percent minus the SLO. For 99 percent it is 1 percent.
- Example: 30 daily reports at 99 percent allow 0.3 late reports a month, so one late report already breaks the target.

### 8. A release that can be undone

- Canary: send a small share of traffic, such as 1 percent, to the new version first.
- Blue-green: keep two full environments and switch the traffic.
- Example: 1 percent of 10,000 requests is 100 requests. A bad build harms 100 requests, not 10,000.

### 9. Secrets

- A secret is a value that must stay private: an API key, a password, a token.
- Keep it in a secret manager or in the CI service's secret store, never in code.

### 10. RTO and RPO

- RTO: the longest acceptable downtime. RPO: the longest acceptable loss of data, in time.
- Example: backups every 60 minutes mean you can lose up to 60 minutes of data. That fails an RPO of 15 minutes.

## Words you will meet in this session

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Data contract | Agreement on the structure, quality and meaning of data | Age is an integer from 0 to 100 |
| Schema evolution | Changing a structure without breaking consumers | Adding a `city` field |
| Watermark | Timestamp showing how far the pipeline has got | 2026-12-04 23:59:59 |
| Backfill | Reprocessing past partitions | Days 5 to 7 |
| Idempotent | Safe to repeat | Upsert on a key |
| Backoff | Growing wait between retries | 1, 2, 4, 8 s |
| SLO | Target for a service level indicator | 99 percent on time |
| Lineage | Where data came from and who uses it | Source, table, dashboard |
| Work pool | A queue tied to a kind of machine | A GPU pool |
| Blue-green | Two environments with a traffic switch | Blue is live, green is next |
| Disaster recovery | Restoring after a major failure | Fail over to a second region |

## Quick self-test

<details>
<summary><strong>Q1 (Easy).</strong> A producer renames a field and the consumer fails. Which tool prevents this?</summary>

- A data contract, checked when the data enters the pipeline.
- It rejects or flags the changed field before the consumer reads it.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A table of 10,000 rows gets 10 new rows. How many does an incremental run read?</summary>

- 10.
- A full refresh would read 10,010.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A plain insert of one order runs 3 times because of retries. How many rows, and how do you fix it?</summary>

- 3 rows.
- Use a unique order id and an upsert, so a repeat updates the same row.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Waits of 1, 2, 4 s before three retries. What is the total wait if all fail?</summary>

- 1 + 2 + 4 = 7 s.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> An SLO is 99.9 percent over 30 days. How many minutes of failure does the error budget allow?</summary>

- 30 days is 43,200 minutes.
- 0.1 percent of that is 43.2 minutes.

</details>

## Start here

Go to [Contracts to caching](/docs/bits/api-driven-cloud-architecture/session-6/contracts-batch-backfill), the first chapter of the session.
