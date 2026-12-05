---
id: bits-api-s6-idempotency-release
title: "Idempotency, Retries, Security and Safe Release"
sidebar_label: "3 · Idempotency and release"
sidebar_position: 3
slug: /bits/api-driven-cloud-architecture/session-6/idempotency-release
description: "Parameters against configuration, drift, production controls, the five release strategies, idempotent writes, exponential backoff with jitter, cache keys, disaster recovery (RTO and RPO), secrets, the Prefect API, CI quality gates and the production-readiness review, with offline code and a retry lab."
tags: [bits, api, dataops, reliability, retries, release-strategies, disaster-recovery]
---

import BitsRetryBackoffLab from '@site/src/components/viz/BitsRetryBackoffLab';

> **Source:** BITS S1-26_AIMLCZG549 (API-driven Cloud Native Solutions), class meeting 6 of 5 Dec 2026, the second half, and the class deck (expanded production pages).

**In one line.** A reliable pipeline can be run twice without harm, retries only the failures that retries can fix, ships one tested artifact through guarded environments, and has a plan for the day a whole region disappears.

:::tip Before you start
- Know what a data pipeline run is and why it fails: [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth).
- Know flows, tasks, retries and caching in Prefect: [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration).
- Know contracts, incremental loads and backfills: [Contracts, batch, streaming and backfills](/docs/bits/api-driven-cloud-architecture/session-6/contracts-batch-backfill).
- Know SLOs, lineage and incidents: [Observability, SLOs, lineage and execution](/docs/bits/api-driven-cloud-architecture/session-6/slo-lineage-execution).
- Reading time about 60 minutes, plus 20 minutes to run the code.
- After this chapter you can make a write safe to repeat, compute a backoff schedule and the chance a retry loop succeeds, build a cache key, choose a release strategy and check a plan against RTO and RPO.
:::

:::note Source and status
- This chapter follows the second half of class meeting 6 (5 Dec 2026) in spoken order, merged with the expanded production pages of the class deck. The deck pages hold text only, so every diagram here is drawn for this site.
- The first half of the class is in chapters 1 and 2. Topics the class touched twice (contracts, partitions, SLOs, lineage, work pools, events) are taught there. Here you get the second mention, with only the statements that are new.
- There was no quiz. The practice questions are added for this site.
- Prefect itself was not run. The code uses the standard library only and imitates the behaviour.
- Jitter, the success-probability formula and the RTO and RPO checker are added for this site, and marked where they appear.
- One outside source was opened on 5 Dec 2026: the Amazon Builders' Library article on timeouts, retries and backoff with jitter.
- Administrative matters (submissions, scheduling) are left out.
:::

## In 30 seconds

- Think of paying a bill online. The page hangs, so you press Pay again.
- A safe system charges you once. An unsafe one charges you twice.
- That safety is called idempotency.
- Now think of calling a friend who does not answer. You wait a little, then longer, then stop. That is backoff with a maximum.
- This chapter is about building pipelines that behave like the safe system, and that can be released and recovered without drama.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Idempotent | Running the operation N times gives the same final result as running it once | An upsert on `T1001` |
| Upsert | Update the record if it exists, insert it if it does not | Same transaction id never twice |
| Exponential backoff | The wait between retries grows each time | 1 s, 2 s, 4 s, 8 s |
| Jitter | A random part added to a wait so clients do not retry together | A wait of 0 to 4 s |
| Cache key | A label for the exact inputs and code that produced a result | Data v1 plus code v1 |
| TTL | Time to live: how long a cached result stays valid | 60 minutes |
| RTO | Recovery time objective: the longest acceptable downtime | 1 hour |
| RPO | Recovery point objective: the longest acceptable data loss, in time | 15 minutes |
| Canary | Send a small share of traffic to the new version first | 1 percent |
| Quality gate | A condition that must pass before the next stage | Tests green |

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

## Parameters, configuration and secrets

- Parameters, configuration and secrets, and the correction about API keys, are in [Observability, SLOs, lineage and execution](/docs/bits/api-driven-cloud-architecture/session-6/slo-lineage-execution).
- Secrets in depth follow in this chapter, under secrets and identity.

## Artifacts and the baseline

- Every pipeline execution generates outputs. They are known as **artifacts**.
- Examples: clean data sets, model files, accuracy reports and charts.
- Say a pipeline produces three versions, V1, V2 and V3.
- Each artifact should carry a version, a timestamp and the run id of the run that made it.
- A **baseline** is an approved model against which new models are evaluated.

From the deck:

- Record the training data and the feature definitions for models.
- Promote only artifacts that pass the quality criteria.
- Keep enough metadata to reproduce and audit decisions.

## Monitoring a model after release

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

## Protecting the production environment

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

## The five release strategies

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

## Choosing a release strategy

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

## A reliable pipeline for daily customer data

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

## The layers of the data platform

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

## The second pass: contracts, schema evolution and latency

Chapters 1 and 2 teach contracts, batch against streaming, incremental loads and partitions. Only the new statements are here.

### Contract: more than a schema

- A data contract describes not only the schema.
- It also says when the data is expected to become available.
- It needs data quality checks, and it covers timeliness, completeness and consistency.

### Schema evolution

- Schema evolution means managing changes to the structure of data over time, without breaking existing consumers.
- Example: a JSON record has customer id, name and age. The organisation wants one more field, city.
- Adding a field is a compatible change, provided it does not break the existing consumers.
- That gives breaking and non-breaking changes.
- A **semantic change** alters the meaning with no change in the shape.
- Example: a salary field first meant monthly salary. The producer starts sending annual salary.
- The field name and the data type stay the same, but the meaning changed. That is a semantic breaking change, and it is very difficult to detect.
- **Backward compatibility**: the new reader can understand old data.
- **Forward compatibility**: the old reader can understand new data.

### Latency

- Latency is the delay between an event occurring and its result.
- A monthly salary calculation accepts high latency, so batch is fine.
- Real-time fraud detection, or a dashboard that refreshes every minute, needs streaming or micro-batch.
- For real time, streaming is generally chosen.
- Streaming is complex, because events arrive continuously. The system must manage state, ordering and duplicate events.
- Streaming gives low latency.

### Incremental processing and safe restart

- Incremental processing gives a safe restart behaviour.
- Say a pipeline has processed up to record 1000. Records 1001 to 2000 are then processed as new data.

### Partitions, and parallel backfill

- Take sales data partitioned by year, then month, then day. Say 2 December 2026 is corrupted.
- The pipeline processes only that date instead of the full year. That is a partition for a safer backfill.
- **Parallel backfill**: worker 1 takes 1 December, worker 2 takes 2 December, worker 3 takes 3 December. If the days are independent, they run at once.
- If a partition depends on the previous day's closing balance, parallel runs give incorrect results.
- Parallelise only the partitions whose dependencies permit it.

## Idempotency

- Idempotency means that executing an operation multiple times produces the same final result as executing it once.
- Example: a pipeline inserts a transaction of 1000 into a database. With no uniqueness constraint, five runs create five duplicate records.
- The fix is a unique transaction id and an upsert operation.
- That is what makes the task idempotent.

:::note Correction
The operation is an upsert (update or insert), sometimes misheard as "absurd".
:::

From the deck:

- Repeated execution should produce the same intended result.
- Use deterministic keys for inserts and updates.
- Write outputs to temporary locations before atomic publication.
- Separate side effects from pure transformations.
- Record external requests, to avoid duplicate actions.
- Verify safe reruns during failure testing.

```mermaid
sequenceDiagram
  participant T as Task
  participant S as Staging area
  participant P as Published output
  T->>S: write new result
  Note over S: a crash here leaves P untouched
  T->>P: swap in the staged result in one step
```

### Worked example: five runs of one insert

1. The task inserts `{txn_id: T1001, amount: 1000}`.
2. Run it 5 times with a plain append. The table holds 5 rows, and the money is counted 5 times.
3. Run it 5 times with an upsert keyed on `txn_id`. The first run inserts and the other four update the same row. The table holds 1 row.
4. A correction to 1200 is one more upsert. Still 1 row, now with 1200.

In words: the key decides what "the same record" means, so repeating the work lands on the same record.

### Code: stage 1, the naive insert

This stage shows the damage. A plain append run 5 times.

```python
table = []

def insert_naive(row):
    table.append(row)

for run in range(5):
    insert_naive({"txn_id": "T1001", "amount": 1000})

print("naive, 5 runs:", len(table))
```

**Reading the output.**

- It prints `naive, 5 runs: 5`. One real transaction became 5 rows.
- A correct idempotent version must print 1.

**Line by line.**

- `table.append(row)` has no check. Every call adds, so the result depends on how many times the task ran.

### Code: stage 2, an upsert on a key

This stage adds one idea: the row is stored under its transaction id.

```python
store = {}

def upsert(row):
    existed = row["txn_id"] in store
    store[row["txn_id"]] = row
    return "updated" if existed else "inserted"

results = [upsert({"txn_id": "T1001", "amount": 1000}) for run in range(5)]

print("upsert, 5 runs:", len(store))
print(results)

upsert({"txn_id": "T1001", "amount": 1200})
print("after a correction:", len(store), store["T1001"]["amount"])
```

**Reading the output.**

- `upsert, 5 runs: 1`, and the list is `['inserted', 'updated', 'updated', 'updated', 'updated']`.
- The correction keeps one row and changes the amount: `after a correction: 1 1200`.

**Line by line.**

- `store[row["txn_id"]] = row` is the key detail. Assigning to the same key replaces the value, so no duplicate can appear.

### Code: stage 3, write elsewhere, then publish in one step

This stage adds the deck's rule: write to a temporary place, then publish atomically (all at once or not at all).

```python
published = {"day": "2026-12-04", "rows": [1, 2, 3]}

def build(day, crash_at=None):
    staging = []
    for i in range(1, 6):
        if crash_at == i:
            raise RuntimeError("worker died")
        staging.append(i)
    return {"day": day, "rows": staging}

def run(day, crash_at=None):
    global published
    try:
        staging = build(day, crash_at)
    except RuntimeError as err:
        print("failed:", err, "| published still:", published["rows"])
        return
    published = staging
    print("published:", published["rows"])

run("2026-12-05", crash_at=3)
run("2026-12-05")
run("2026-12-05")
```

**Reading the output.**

- The crash prints `failed: worker died | published still: [1, 2, 3]`. The consumers never saw half a result.
- The two clean runs both print `published: [1, 2, 3, 4, 5]`. The second run changes nothing, which is idempotency at the output level.

**Line by line.**

- `published = staging` is the single swap. The work happens in `staging`, so a failure before this line costs nothing.

## Retries: exponential backoff, a maximum and a timeout

Recap: which failures to retry (transient yes, permanent no) is in [Contracts, batch, streaming and backfills](/docs/bits/api-driven-cloud-architecture/session-6/contracts-batch-backfill) and in [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration).

```mermaid
flowchart TB
  F["A task fails"] --> Q{"Will it disappear<br/>without a change?"}
  Q -->|"yes: network, rate limit,<br/>service unavailable"| R["Retry with backoff"]
  Q -->|"no: schema, null, code defect,<br/>missing upstream data"| E["Escalate to the owner"]
```

- A pipeline should not retry every type of failure.
- **Exponential backoff** progressively increases the waiting time between retry attempts.
- Say an API is temporarily unavailable. If you send a request every second, you overload it.
- Instead, wait for increasing intervals.
- **Maximum retry count**: it prevents a failed task from retrying indefinitely.
- **Timeout**: it defines the maximum time a task is allowed to execute.

From the deck:

- Do not retry deterministic code or data-quality failures blindly.
- Capture the final error with useful run context.
- Escalate permanent failures to the responsible owner.

### Worked example: the schedule and the chance of success

Small numbers, by hand. These are added for this site.

1. Base delay 1 s, factor 2, at most 5 attempts. There are 4 waits: 1, 2, 4, 8 s.
2. Worst case, all attempts fail. The total wait is 1 + 2 + 4 + 8 = 15 s.
3. Say each attempt fails with chance $p = 0.5$, independently.
4. All 5 attempts fail with chance $0.5^5 = 0.03125$. So the chance of success is $1 - 0.03125 = 0.96875$.
5. The wait before attempt 2 happens only if attempt 1 failed (chance 0.5). The wait before attempt 3 needs two failures (0.25). So the expected wait is $0.5 \cdot 1 + 0.25 \cdot 2 + 0.125 \cdot 4 + 0.0625 \cdot 8 = 2$ s.

$$P(\text{success}) = 1 - p^{n} \qquad E[\text{wait}] = \sum_{k=1}^{n-1} p^{k}\, d_k$$

In words: more attempts raise the chance of success, and you only pay for a long wait when the earlier attempts have already failed. Here $n$ is the number of attempts and $d_k$ is the delay after the $k$-th failure.

### Code: stage 1, a retry loop that tells transient from permanent

This stage is the smallest working retry. It retries a `ConnectionError`, gives up after the maximum, and adds up the simulated waiting.

```python
calls = {"n": 0}

def flaky_api(fail_first):
    calls["n"] += 1
    if calls["n"] <= fail_first:
        raise ConnectionError("503 service unavailable")
    return "ok"

def retry(fn, max_attempts, wait_for):
    waited = 0
    for attempt in range(1, max_attempts + 1):
        try:
            return fn(), attempt, waited
        except ConnectionError:
            if attempt == max_attempts:
                return "gave up", attempt, waited
            waited += wait_for(attempt)

print(retry(lambda: flaky_api(2), 5, lambda k: 1))
calls["n"] = 0
print(retry(lambda: flaky_api(9), 5, lambda k: 1))
```

**Reading the output.**

- `('ok', 3, 2)`: success on attempt 3 after 2 s of fixed waiting.
- `('gave up', 5, 4)`: the service never recovered. Five attempts, then stop, with 4 s waited. This is the maximum retry count at work.

**Line by line.**

- Only `ConnectionError` is caught. A `ValueError` from bad data would pass straight through, which is the "do not retry permanent failures" rule.
- `wait_for` is a function of the attempt number. The next stage replaces it with a backoff schedule.

### Code: stage 2, the backoff schedule and a cap

This stage adds growth and a cap, and prints three schedules to compare.

```python
def delays(base, factor, max_attempts, cap=None):
    out = []
    for k in range(1, max_attempts):
        d = base * factor ** (k - 1)
        out.append(min(d, cap) if cap else d)
    return out

fixed = delays(1, 1, 5)
expo = delays(1, 2, 5)
capped = delays(1, 2, 8, cap=10)

print("fixed", fixed, "total", sum(fixed))
print("exponential", expo, "total", sum(expo))
print("capped at 10", capped, "total", sum(capped))
```

**Reading the output.**

- Fixed: `[1, 1, 1, 1]`, total 4 s.
- Exponential: `[1, 2, 4, 8]`, total 15 s. The same 5 attempts cost almost four times the waiting, which is the price of being gentle.
- Capped at 10 with 8 attempts: `[1, 2, 4, 8, 10, 10, 10]`, total 45 s. Without the cap the last delay would be 64 s.

**Line by line.**

- `base * factor ** (k - 1)` gives the delay after the $k$-th failure. With factor 1 it is a fixed delay.
- `min(d, cap)` stops one delay from growing without limit.

### Code: stage 3, jitter, measured

This stage is added for this site. 1000 clients all fail at the same moment. We count how many retry inside the same tenth of a second.

```python
import random
from collections import Counter

def retry_times(base, factor, max_attempts, jitter, rng):
    t = 0.0
    times = []
    for k in range(1, max_attempts):
        d = base * factor ** (k - 1)
        if jitter == "full":
            d = rng.uniform(0, d)
        elif jitter == "equal":
            d = d / 2 + rng.uniform(0, d / 2)
        t += d
        times.append(t)
    return times

def herd(jitter, clients=1000, seed=7):
    rng = random.Random(seed)
    first = [retry_times(1, 2, 5, jitter, rng)[0] for _ in range(clients)]
    buckets = Counter(int(t * 10) for t in first)
    return max(buckets.values()), len(buckets)

for mode in ["none", "equal", "full"]:
    peak, used = herd(mode)
    print(mode, "peak retries in one 0.1 s bucket:", peak, "buckets used:", used)
```

**Reading the output.**

- No jitter: peak 1000 in 1 bucket. Every client hits the service at the same instant, the very overload that backoff was meant to avoid.
- Equal jitter (half fixed, half random): peak 216 across 5 buckets.
- Full jitter (random from 0 to the delay): peak 117 across 10 buckets.
- The chance of success did not change. Jitter spreads the load. It does not make a retry more likely to work.

**Line by line.**

- `rng = random.Random(seed)` fixes the seed, so the numbers repeat.
- The Amazon article opened on 5 Dec 2026 says the same: random waits keep failed calls from retrying in sync.

### Code: stage 4, the success chance and the expected wait

This stage turns the worked example into a function and tries a bad service.

```python
def schedule_stats(base, factor, max_attempts, p_fail):
    delays = [base * factor ** (k - 1) for k in range(1, max_attempts)]
    success = 1 - p_fail ** max_attempts
    expected_wait = sum(p_fail ** k * delays[k - 1] for k in range(1, max_attempts))
    return delays, sum(delays), success, expected_wait

for n in [1, 3, 5, 8]:
    d, worst, ok, exp = schedule_stats(1, 2, n, 0.5)
    print(n, "attempts: worst wait", worst, "s, success", round(ok, 5), "expected wait", round(exp, 4))

d, worst, ok, exp = schedule_stats(1, 2, 5, 0.9)
print("p_fail 0.9, 5 attempts: success", round(ok, 4))
d, worst, ok, exp = schedule_stats(1, 1, 5, 0.5)
print("fixed 1 s, 5 attempts: worst", worst, "expected wait", round(exp, 4))
```

**Reading the output.**

- 1 attempt: success 0.5, no wait. 3 attempts: 0.875, expected wait 1.0 s. 5 attempts: 0.96875, 2.0 s, matching the hand example. 8 attempts: 0.99609, worst wait 127 s.
- Worst wait explodes (127 s) while the gain is small (0.96875 to 0.99609). That is why a cap and a maximum count both exist.
- A mostly-failing service (`p_fail` 0.9): 5 attempts succeed only 0.4095 of the time. Retries cannot rescue a service that is down.
- Fixed 1 s: expected wait 0.9375 s against 2.0 s for backoff, at the same success chance. Backoff is gentler on the server and costlier for the caller.

**Line by line.**

- `p_fail ** k * delays[k - 1]` is the chance that $k$ attempts failed, times the wait that follows.

:::warning Where the formula fails
- The formula assumes each attempt fails independently.
- A real outage is correlated: if the service is down for 60 s, five attempts inside 15 s all fail.
- The measured chance of success on a real service will be lower than the formula says.
:::

## Caching

- Caching stores the result of an operation, so it can be reused without running the operation again.
- Example: cleaning a data set takes 15 minutes. If the data set and the transformation code are unchanged, there is no need to clean again.
- A **cache key** uniquely identifies the inputs and the conditions under which the result was generated.
- Say the cache holds a result made from data V1 and code V1. If the data changes to V2, the old cached result is invalid.
- **TTL** (time to live) defines how long a cached result stays valid.

From the deck:

- Build cache keys from code, parameters and input versions.
- Invalidate when logic or upstream inputs change.
- Avoid caching operations with uncontrolled side effects.
- Measure whether caching actually reduces time and cost.

### Code: a cache key from code, parameters and data, with a TTL

This block adds one idea at a time in a single run: a key, then a change of data, a change of code, and then expiry.

```python
import hashlib
import json

cache = {}
clock = {"now": 0, "spent": 0}

def make_key(code_version, params, input_version):
    raw = json.dumps([code_version, params, input_version], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:8]

def clean(code_version, params, input_version, ttl=None):
    key = make_key(code_version, params, input_version)
    hit = cache.get(key)
    if hit and (ttl is None or clock["now"] - hit["at"] <= ttl):
        return key, "hit"
    clock["spent"] += 15
    cache[key] = {"at": clock["now"]}
    return key, "miss (15 min spent)"

print(clean("code-v1", {"drop_nulls": True}, "data-v1"))
print(clean("code-v1", {"drop_nulls": True}, "data-v1"))
print(clean("code-v1", {"drop_nulls": True}, "data-v2"))
print(clean("code-v2", {"drop_nulls": True}, "data-v1"))
clock["now"] = 100
print(clean("code-v1", {"drop_nulls": True}, "data-v1", ttl=60))
print(clean("code-v1", {"drop_nulls": True}, "data-v1", ttl=60))
print("minutes spent:", clock["spent"], "without cache:", 6 * 15)
```

**Reading the output.**

- Call 1 misses (15 min). Call 2 is an identical call and hits.
- Changing the data (`data-v2`) gives a new key `96145b5f` and a miss. Changing the code (`code-v2`) gives another new key `4b44d7a6` and a miss.
- At `now = 100` with a TTL of 60, the entry made at time 0 is 100 minutes old, so it expires: a miss. The next call hits.
- 4 misses at 15 minutes is 60 minutes, against 90 minutes with no cache. The cache saved 30 of 90, not nearly all.

**Line by line.**

- `json.dumps(..., sort_keys=True)` makes the key independent of the order of the parameters.
- Leaving the code version out of the key is the classic bug: new code would silently reuse results of old code.

## Observability, SLOs, lineage and incidents

- Data and pipeline signals, SLOs and the error budget, lineage, and the incident steps with rerun, rollback and backfill are in [Observability, SLOs, lineage and execution](/docs/bits/api-driven-cloud-architecture/session-6/slo-lineage-execution).
- The class returned to them in this part. The statements are the same, so they are not repeated here.

## Disaster recovery

- Disaster recovery restores a system after a major failure, such as an infrastructure failure or the loss of the deployment environment.
- Two metrics matter, and both are measured in time.
- **RTO** (recovery time objective): the maximum acceptable time to restore the system. If RTO is one hour, the organisation aims to restore the system within one hour of the disruption.
- **RPO** (recovery point objective): the maximum acceptable amount of data loss, measured in time. If RPO is 15 minutes, the organisation will not lose more than 15 minutes of data.
- RTO is about downtime. RPO is about data loss.
- Disaster recovery planning means planning the backup of critical data, code, configurations and workflow definitions.

:::note Correction
- The one-hour example is RTO, not RPO.
- RPO of 15 minutes means the organisation will lose at most 15 minutes of data, not that it has lost them.
:::

From the deck:

- Keep restoration procedures documented and automated.
- Test recovery in an isolated environment.
- Verify credentials, network access and dependencies.
- Record lessons and close recovery gaps after each exercise.

### A reader's question: does copying data to several regions lower RTO?

- Yes. If the data lives in different geographical regions, a backup copy is already available in another region.
- You do not rebuild everything from scratch. The system fails over to the secondary region.
- Example: the primary region is one city and the secondary region is another. Replication has already happened. If the primary fails in a disaster, the secondary serves the traffic.
- RTO is lower, but it is not zero or null.
- The system must first detect the primary region failure, then switch the traffic to the secondary region. That takes some latency.
- No system has zero downtime. The RTO becomes a minimal, acceptable value, and the work is mostly routing.

:::note Correction
- Two cities stand in for two regions as an illustration.
- Real cloud providers have their own region names. Check the provider's list before copying the example.
:::

```mermaid
flowchart LR
  U["Users"] --> R["Traffic routing"]
  R -->|"normal"| P["Primary region"]
  P -->|"replication"| S["Secondary region"]
  R -.->|"after failure is detected"| S
```

### Code: checking a plan against RTO and RPO

This block is added for this site. It checks two plans against an RTO of 60 minutes and an RPO of 15 minutes.

```python
def check_plan(rto_minutes, rpo_minutes, backup_every, steps):
    restore = sum(minutes for _, minutes in steps)
    return {
        "worst data loss (min)": backup_every,
        "meets RPO": backup_every <= rpo_minutes,
        "restore time (min)": restore,
        "meets RTO": restore <= rto_minutes,
    }

single = [("detect", 10), ("rebuild stack", 90), ("restore data", 45)]
failover = [("detect", 10), ("switch traffic", 5)]

print("single region :", check_plan(60, 15, 60, single))
print("two regions   :", check_plan(60, 15, 5, failover))
```

**Reading the output.**

- Single region, hourly backups: worst data loss 60 min fails RPO 15. Restore of 145 min fails RTO 60.
- Two regions, replication every 5 minutes: loss 5 min and restore 15 min. Both pass.
- The step times are invented for this exercise. They are not measurements of any real system.

**Line by line.**

- Worst data loss equals the backup interval: a crash just before the next backup loses everything since the last one.
- The RTO is the sum of the steps, so removing a step (rebuilding) helps more than speeding it up.

## One picture of the whole session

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

## Artifacts, work pools, concurrency and events

- Promoting one tested artifact, containers, the right work pool, worker concurrency and event triggers are in [Observability, SLOs, lineage and execution](/docs/bits/api-driven-cloud-architecture/session-6/slo-lineage-execution).
- The class returned to them in this part. The statements are the same, so they are not repeated here.

## Secrets and identity

- Secrets are sensitive credentials used to access applications: API keys, database passwords and access tokens.
- Do not hard-code them. A hard-coded secret can be exposed in Git repositories, logs or shared files.
- Supply them as environment variables, through a secret manager or a CI/CD mechanism.
- In GitHub Actions, use GitHub Actions secrets, so the value is not in the YAML file.
- Apply **least privilege**: grant only the permissions required to perform the task.
- Apply **credential rotation**: replace old credentials with new ones periodically.
- Revoke credentials that are unused.

:::note Correction
"Cert rotation" here means credential rotation.
:::

From the deck:

- Use short-lived workload identity where available.
- Prevent secrets from appearing in logs or artifacts.
- Audit access to production data and deployments.

## Automating with the Prefect API

- Prefect provides APIs that let external applications interact with the orchestration programmatically.
- Instead of opening the Prefect dashboard by hand, another application can retrieve information.
- Another application can also trigger workflows through the API.

From the deck:

- Query deployments, flow runs, states and durations.
- Trigger parameterised runs from another service.
- Pause schedules during maintenance windows.
- Build daily reliability and capacity reports.
- Connect failed-run metadata to incident tooling.
- Use scoped API credentials and protect them from logs.

A reader's question: for the course assignment, do we build a separate API, or is the Prefect API what is meant?

- You do not have to create a separate API to use Prefect. Prefect has built-in REST APIs.
- You can use those for the standard operations.
- If you want something custom, build your own API, for example with Flask. That gives you your own business logic and your own authentication.
- Callers of the Prefect API authenticate with an API key: see [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration), and the webinar chapter [Prefect flow, deployment and questions](/docs/bits/api-driven-cloud-architecture/webinar/web1/prefect-flow).

## Building CI quality gates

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

## Choosing the strategy by risk, with a canary run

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

## Optimising the cost

- Cloud resources cost money, so DataOps should optimise resource use without losing reliability.
- Query time and execution time matter.
- Use right-sized workers, caching, deterministic outputs and incremental processing.
- The first mention, with right-sizing, caching, incremental processing, scheduling and the trade-off, is in [Observability, SLOs, lineage and execution](/docs/bits/api-driven-cloud-architecture/session-6/slo-lineage-execution).

From the deck:

- Measure runtime, resource use, queue time and the data scanned.
- Prefer incremental processing to full refreshes, and schedule flexible work during lower-cost periods.
- Balance savings against latency and recovery goals.

## Tracking models and artifacts

- Say a machine learning model is trained on customer data.
- Evaluate it against the baseline and check whether the quality is satisfied.
- If it is, approve and promote it. If not, reject it.

From the deck:

- Store data sets, metrics, reports and models as versioned artifacts.
- Attach the producing run id and the timestamp. Record the training data and the feature definitions.
- Compare candidate models with the approved baseline. Retain the metadata needed for reproduction and audit.

## The production readiness review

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

## Where the course goes next

- The next class concentrates on machine learning pipelines: MLOps, MLflow, AWS SageMaker and API-driven ML pipelines.
- That covers model development and training. APIs are required for it.
- A separate webinar covers MLflow in practice.

## Code you can run: the lab's numbers

This block reproduces the default numbers of the lab below, so that the page and the lab agree.

```python
def lab(base, factor, attempts, cap, p_fail, jitter="none"):
    delays = [min(cap, base * factor ** (k - 1)) for k in range(1, attempts)]
    mean = {"none": 1.0, "equal": 0.75, "full": 0.5}[jitter]
    expected = sum(p_fail ** k * mean * d for k, d in enumerate(delays, start=1))
    return delays, sum(delays), 1 - p_fail ** attempts, expected

for args in [(1, 2, 5, 30, 0.5), (1, 2, 8, 30, 0.5), (1, 2, 8, 10, 0.5), (1, 2, 5, 30, 0.9), (1, 2, 8, 30, 0.9)]:
    delays, worst, ok, exp = lab(*args)
    print(args, delays, worst, round(ok, 5), round(exp, 4))

for mode in ["none", "equal", "full"]:
    print(mode, "expected wait", round(lab(1, 2, 5, 30, 0.5, mode)[3], 4))
```

**Reading the output.**

- Default: delays `[1, 2, 4, 8]`, worst 15 s, success 0.96875, expected wait 2.0 s.
- 8 attempts, cap 30: delays `[1, 2, 4, 8, 16, 30, 30]`, worst 91 s, success 0.99609, expected wait 3.2031 s.
- Cap 10 instead: worst 45 s, expected wait 2.5469 s.
- `p_fail` 0.9: 5 attempts give 0.40951 and 8 attempts give 0.56953.
- Jitter changes the expected wait: none 2.0, equal 1.5, full 1.0.

**Line by line.**

- `mean` is the average fraction of the delay that is actually waited: all of it, three quarters, or half.

## Lab: retry delays, jitter and the chance of success

- Press Play to move the clock. Each row is one client, and each dot is one retry.
- The default numbers (base 1, factor 2, 5 attempts, cap 30, no jitter, failure chance 0.5) reproduce the 15 s, 0.96875 and 2 s above.

<BitsRetryBackoffLab />

**What each control does.**

- **base delay seconds** is the first wait.
- **factor** is how much each wait grows. A factor of 1 is a fixed delay.
- **max attempts** is the maximum retry count plus the first try.
- **cap seconds** limits any one wait.
- **jitter** changes how the wait is randomised.
- **chance one attempt fails** is the service's flakiness.
- **Play, Step, Reset** move the clock.

**Try it yourself.**

1. Set **max attempts** to 8 with the other defaults. The delays become 1, 2, 4, 8, 16, 30, 30, the worst wait 91 s, the success chance 0.99609 and the expected wait 3.2031 s. Lower the cap to 10: the worst wait falls to 45 s and the expected wait to 2.5469 s, for the same success chance.
2. Go back to 5 attempts and look at the peak in the table: 100 of 100 clients retry in the same tenth of a second. Choose full jitter: the peak drops to 18 and the expected wait to 1.0 s. Equal jitter gives a peak of 28 and 1.5 s. The success chance does not move.
3. Set **chance one attempt fails** to 0.9. With 5 attempts the success chance is 0.4095, and with 8 attempts 0.5695. More retries cannot rescue a service that mostly fails.

The jitter peaks in the lab come from the lab's own seeded generator, so they differ from the Python run above (216 and 117 of 1000).

## Common mistakes

1. **Retrying everything.**
   - It feels safe.
   - A division by zero or a broken schema fails every time. Retry only transient failures and escalate the rest.
2. **Retrying a task that is not idempotent.**
   - The retry looks harmless.
   - If the first attempt wrote the data before it failed, the retry writes it again. Use a key and an upsert first.
3. **Backoff without jitter.**
   - The schedule looks gentle.
   - Every client still retries at the same instants. Add jitter.
4. **Rebuilding for production.**
   - It seems the same code.
   - A new build can pull a newer dependency. Promote the tested artifact.
5. **A cache key without the code version.**
   - The inputs look like the whole story.
   - Changed logic then reuses old results. Put code, parameters and input versions in the key.

## Practice questions

:::note Added for this site
There was no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> What does idempotent mean, and which two tools make an insert idempotent?</summary>

- Running it N times gives the same final result as running it once.
- A unique key, and an upsert on that key.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which of these should be retried: a network timeout, a division by zero, a missing upstream table?</summary>

- The network timeout: it is transient.
- Division by zero is a code defect, so fix the code.
- A missing upstream table is a dependency failure, so investigate and alert.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Base delay 2 s, factor 3, 4 attempts. What are the delays and the worst-case wait?</summary>

- There are 3 waits: 2, 6 and 18 s.
- The worst-case total is 26 s.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> One attempt fails with chance 0.2, independently. With 3 attempts, what is the chance the call finally succeeds?</summary>

- All three must fail: $0.2^3 = 0.008$.
- So success is $1 - 0.008 = 0.992$.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Backups run every 30 minutes and the RPO is 15 minutes. Does the plan meet the RPO?</summary>

- No. In the worst case you lose 30 minutes of data.
- Back up at least every 15 minutes, or replicate continuously.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Why does a cache key need the code version as well as the data version?</summary>

- A change in logic changes the result even when the data is the same.
- Without it the cache returns the output of the old code.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> A new fraud model must be tried on real traffic without affecting any customer decision. Which release strategy, and why?</summary>

- Shadow.
- The new model processes a copy of the production input, and its outputs are only compared with the live ones.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> A canary sends 1 percent of 10,000 requests to a build that fails 20 percent of the time. How many failures do you expect, and what does the alternative cost?</summary>

- The canary sees 100 requests, so about 20 failures.
- Releasing to everyone would fail about 2,000 requests.

</details>

## Go deeper

- Amazon Builders' Library, "Timeouts, retries, and backoff with jitter", opened 5 Dec 2026. It covers capped backoff, jitter, retry storms and idempotent APIs.
- [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration) for retries and caching in Prefect itself.
- No other outside source was opened for this chapter.

## Check yourself

- I can say why an insert needs a key and an upsert to be safe to repeat.
- I can compute a backoff schedule and the chance that a retry loop succeeds.
- I can say why jitter helps and what it does not change.
- I can build a cache key and explain TTL.
- I can pick a release strategy for a given risk.
- I can check a recovery plan against an RTO and an RPO.
- I can list the checks of a production readiness review.

## Where to go next

- Back: [Observability, SLOs, lineage and execution](/docs/bits/api-driven-cloud-architecture/session-6/slo-lineage-execution).
- Earlier sessions: [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth) and [DataOps: an introduction](/docs/bits/api-driven-cloud-architecture/session-4/dataops-introduction).
- The next class covers API-driven machine learning pipelines. No recording is available yet.
