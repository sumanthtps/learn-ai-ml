---
id: bits-api-s6-slo-lineage-execution
title: "Observability, SLOs, lineage and how pipelines run"
sidebar_label: "2 · SLOs, lineage, execution"
sidebar_position: 2
slug: /bits/api-driven-cloud-architecture/session-6/slo-lineage-execution
description: "Incident response, SLI, SLO, SLA and the error budget, data lineage and impact analysis, promoting one tested artifact, containers, concurrency, work pools, back pressure, event triggers and the split between parameters and config, with runnable code and a burn-rate lab."
tags: [bits, api, slo, lineage, observability, prefect, concurrency]
---

import BitsSloBudgetLab from '@site/src/components/viz/BitsSloBudgetLab';

:::note Source and status
- This chapter follows the sixth class meeting (5 December 2026) of API Driven Cloud Native Solutions, and the deck of lectures 5 and 6 (pages 47 to 51, 53 to 55, 71 to 74 and 76 to 81), opened on 5 December 2026.
- Several topics were spoken twice, briefly and then at more length. Each idea is written once here, in the order it was first spoken, with the second telling merged in.
- The deck pages are text bullets only, so the diagrams below were drawn for this site.
- The meeting had no quiz, so the practice questions are written for this site.
- All code ran with Python 3.12.4 and networkx 3.7 on 5 December 2026. The timing line in the concurrency block changes a little from run to run.
- The lab was type-checked but not opened in a browser.
- Model artifacts and drift, release strategies, idempotency, retries, caching, disaster recovery and secrets were also spoken in this part of the class. They are in [chapter 3](/docs/bits/api-driven-cloud-architecture/session-6/idempotency-release). Contracts, schema evolution, batch and partitions are in [chapter 1](/docs/bits/api-driven-cloud-architecture/session-6/contracts-batch-backfill).
:::

**In one line.** A reliable pipeline is one you can measure (SLOs and an error budget), trace (lineage), recover (incident steps), ship unchanged (one tested artifact) and run without overload (pools, limits and back pressure).

:::tip Before you start
- You should know what a pipeline run and an orchestrator are: [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration).
- You should know the DataOps ideas of observability and lineage: [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth).
- You should know what a container is: [Containers, Docker and Kubernetes](/docs/bits/api-driven-cloud-architecture/session-3/containers-docker-and-kubernetes).
- Reading time about 40 minutes, plus 15 minutes for the code and the lab.
- After this chapter you can:
  - compute an error budget and a burn rate;
  - trace upstream causes and downstream impact;
  - choose a work pool and a concurrency limit;
  - tell parameters from configuration.
:::

## In 30 seconds

- Picture a railway. Trains are pipeline runs.
- A timetable promise ("99 trains in 100 on time") is an SLO. The late trains you may still afford are the error budget.
- A map of every line tells you which stations a broken track affects. That map is lineage.
- Platforms with different power for freight and for passengers are work pools.
- A signal that stops trains from entering a full station is back pressure.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Incident | An unexpected event that hurts the availability or reliability of a production system | A daily load gets 20,000 rows instead of 100,000 |
| SLI | Service level indicator: the measured performance | 98.5 percent of reports ready before 07:00 |
| SLO | Service level objective: the targeted performance | 99 percent ready before 07:00 |
| SLA | Service level agreement: the commitment, with consequences | A refund if the target is missed |
| Error budget | The unreliability you can tolerate: 100 percent minus the SLO | 99 percent SLO gives 1 percent |
| Lineage | Origin, movement and transformation of data over its life | Report from curated from raw from the database |
| Work pool | A queue of one workload class, tied to one kind of infrastructure | A GPU pool for training |
| Back pressure | A downstream system cannot keep up with its upstream | 1000 records a second in, 200 a second out |

## The big picture

```mermaid
flowchart LR
  T["Trigger<br/>(schedule or event)"] --> P["Work pool<br/>(workload class)"]
  P --> W["Worker<br/>(concurrency limit)"]
  W --> R["Run of one tested artifact<br/>(parameters + config)"]
  R --> D["Published data"]
  R -. "metrics, logs, lineage" .-> O["Observe<br/>(SLI against SLO)"]
  O -. "alert" .-> I["Incident response<br/>(rerun, rollback, backfill)"]
  I -.-> R
```

- Solid arrows are the path of one run.
- Dotted arrows are the feedback loop: observe, alert, respond.
- Each heading below sits on this picture.

## Incident response

- An **incident** is any unexpected event.
- Pipelines run in every organisation, and an incident affects a production system.
- It hurts the **availability or reliability** of that system.
- **Incident response** is the process of identifying, controlling and resolving such problems.

```mermaid
flowchart LR
  A["Detect<br/>(alert)"] --> B["Triage<br/>(severity, impact)"] --> C["Contain<br/>(stop the spread)"] --> D["Recover"] --> E["Communicate<br/>(status)"] --> F["Review<br/>(RCA)"]
  D --> D1["Rerun<br/>(failed task)"]
  D --> D2["Rollback<br/>(faulty release)"]
  D --> D3["Backfill<br/>(missing data)"]
```

- Follow the six boxes from left to right.
- The three recovery branches hang under the fourth box.

The steps, in order:

1. **Detect.** Receive an actionable alert.
2. **Triage.** Check the severity, the impact and the affected users.
3. **Contain.** Stop the bad data from spreading. If a code change caused it, roll it back.
4. **Communicate.** Tell the affected consumers the status.
5. **Review.** Do a root cause analysis (RCA) and agree preventive measures.

Recovery has three tools, each for a different cause:

| Cause | Recovery | What it means |
| --- | --- | --- |
| A failed task, for example a network failure | **Rerun** | Execute the failed task or workflow again |
| A faulty release | **Rollback** | Return to the previous working version |
| Missing or incorrect data | **Backfill** | Process only the missing or incorrect data |

A worked incident:

- A pipeline normally processes 100,000 records a day. Today it processed 20,000.
- **Detect:** monitor the volume and spot the shortfall.
- **Triage:** find which source and which reports are affected.
- **Recover:** retrieve the missing records.
- **Communicate:** notify the business users.

Also from the deck:

- Containing can mean pausing or isolating bad outputs.
- The review is blameless, and improvements are tracked.
- Incident response needs named owners.

:::note Correction
Incident response is a loop, not a one-way line. Recovery is easy to fold into containing, so the picture keeps it as its own step. That gives rerun, rollback and backfill a place.
:::

## Reliability with SLI, SLO and SLA

- Reliability is **measurable**. It is not a subjective feeling.
- **SLOs** (service level objectives) help an organisation define acceptable system performance.

Three terms, one example. Reports must be ready before 07:00.

- **SLI** (indicator): the actual measured performance. What percentage of reports were ready before 07:00?
- **SLO** (objective): the target. For example, 99 percent of reports ready before 07:00.
- **SLA** (agreement): the commitment, and the possible consequences if it is missed.

```mermaid
flowchart TB
  A["SLI<br/>measured: 98.5 percent on time"] --> B["SLO<br/>target: 99 percent on time"]
  B --> C["SLA<br/>promise to others, with consequences"]
```

Common SLIs for a pipeline:

- **Success rate:** how many pipelines completed successfully.
- **Data freshness:** whether the data is recent enough.
- **Duration:** how long the pipeline took to run.

The deck adds the practice around them:

- Set targets that reflect what consumers expect.
- Measure over a clearly defined time window.
- Review targets as workloads and business needs change.

### The error budget

- The **error budget** is the amount of unreliability the system can tolerate while still meeting its SLO.
- It is 100 percent minus the SLO.
- SLO 99 percent gives a budget of 1 percent.
- An SLO of 99.9 percent allows 0.1 percent: that gives the allowed failures and the success rate.

$$\text{error budget} = 100\% - \text{SLO}$$

In words: whatever the target leaves over is the room you may spend on failures.

When the budget is used up, reliability work comes before new features. That is the deck's rule for using it.

### Code: SLI, SLO and the budget

We start with the report example: compute the SLI, compare it with the SLO, then turn the budget into a count.

```python
total_reports = 200
on_time = 197

sli = on_time / total_reports * 100
print(f"SLI: {sli:.1f} percent of reports before 07:00")

slo = 99.0
print(f"SLO {slo} percent met: {sli >= slo}")

error_budget_pct = 100 - slo
budget_reports = total_reports * error_budget_pct / 100
late = total_reports - on_time
print(f"error budget: {error_budget_pct:.1f} percent = {budget_reports:.0f} late reports")
print(f"late so far: {late}, budget left: {budget_reports - late:.0f}")

monthly_runs = 720
for target in (99.0, 99.9):
    allowed = monthly_runs * (100 - target) / 100
    print(f"hourly pipeline, SLO {target}: {allowed:.2f} failed runs allowed in {monthly_runs}")
```

Output:

```text
SLI: 98.5 percent of reports before 07:00
SLO 99.0 percent met: False
error budget: 1.0 percent = 2 late reports
late so far: 3, budget left: -1
hourly pipeline, SLO 99.0: 7.20 failed runs allowed in 720
hourly pipeline, SLO 99.9: 0.72 failed runs allowed in 720
```

**Reading the output**

- 197 of 200 gives an SLI of 98.5 percent, under the 99 percent SLO.
- The budget is 2 late reports, and 3 were late, so it is overspent by 1 (shown as -1).
- An hourly pipeline has 720 runs in 30 days. At 99.9 percent the budget is 0.72 of a run.
- The surprise: at 99.9 percent a single failed run already breaks the SLO for the month.

**Line by line**

- `sli >= slo` is the whole SLO test: a measured number against a target.
- `100 - slo` is the formula above.

### Budget in minutes, and burn rate

The next block turns the budget into minutes of bad time in a 30-day window, then spends it on four incidents.

```python
WINDOW_DAYS = 30
WINDOW_MINUTES = WINDOW_DAYS * 24 * 60

def budget_minutes(slo_pct):
    return WINDOW_MINUTES * (100 - slo_pct) / 100

for slo in (99.0, 99.5, 99.9, 99.99):
    print(f"SLO {slo}: budget {budget_minutes(slo):.2f} minutes in {WINDOW_DAYS} days")

incidents = [(4, 20), (11, 45), (19, 90), (26, 30)]

def consumed(day, scale=1.0):
    return sum(m * scale for d, m in incidents if d <= day)

def burn_rate(day, slo_pct, scale=1.0):
    spent = consumed(day, scale) / budget_minutes(slo_pct)
    elapsed = day / WINDOW_DAYS
    return spent / elapsed

for day in (4, 11, 19, 26, 30):
    c = consumed(day)
    print(f"day {day:2d}: consumed {c:3.0f} min, {c / budget_minutes(99.5) * 100:5.1f} percent of budget, burn {burn_rate(day, 99.5):.2f}")

def exhausted_on(slo_pct, scale=1.0):
    for day in range(1, WINDOW_DAYS + 1):
        if consumed(day, scale) > budget_minutes(slo_pct):
            return day
    return None

for slo in (99.0, 99.5, 99.9):
    print(f"SLO {slo}: scale 1 exhausted on {exhausted_on(slo)}, scale 2 exhausted on {exhausted_on(slo, 2.0)}")
```

Output:

```text
SLO 99.0: budget 432.00 minutes in 30 days
SLO 99.5: budget 216.00 minutes in 30 days
SLO 99.9: budget 43.20 minutes in 30 days
SLO 99.99: budget 4.32 minutes in 30 days
day  4: consumed  20 min,   9.3 percent of budget, burn 0.69
day 11: consumed  65 min,  30.1 percent of budget, burn 0.82
day 19: consumed 155 min,  71.8 percent of budget, burn 1.13
day 26: consumed 185 min,  85.6 percent of budget, burn 0.99
day 30: consumed 185 min,  85.6 percent of budget, burn 0.86
SLO 99.0: scale 1 exhausted on None, scale 2 exhausted on None
SLO 99.5: scale 1 exhausted on None, scale 2 exhausted on 19
SLO 99.9: scale 1 exhausted on 11, scale 2 exhausted on 11
```

:::note Added for this site
Burn rate was not part of the class. It is added because it shows how fast the budget goes, which the error budget alone does not.
:::

$$\text{burn rate} = \frac{\text{share of budget used}}{\text{share of window elapsed}}$$

In words: 1.0 means you are spending the budget exactly as fast as time passes. Above 1.0 you will run out before the window ends.

**Reading the output**

- 30 days is 43,200 minutes. One percent of that is 432 minutes, which is the first row.
- Four nines (99.99 percent) leaves only 4.32 minutes a month.
- At 99.5 percent, 185 minutes of incidents use 85.6 percent of the 216-minute budget. The SLO holds.
- Burn rate reached 1.13 on day 19. The later rows fall back (0.99, then 0.86) because quiet days follow.
- At 99.9 percent the same four incidents break the SLO on day 11, and 65 minutes against a 43.2-minute budget gives a burn of 4.10.
- Doubling the incident length breaks 99.5 percent on day 19 but not 99 percent.

**Line by line**

- `consumed` counts an incident from the day it starts. It is a simplification: real tools count minute by minute.
- `exhausted_on` returns `None` when the budget is never crossed.

### Lab: the budget over 30 days

The lab replays this block day by day. Its defaults print the same 185 minutes and 85.6 percent.

<BitsSloBudgetLab />

**What each control does**

- **Play, Step, Reset:** move the current day through the 30-day window.
- **day:** jump to any day.
- **SLO percent:** 99, 99.5 or 99.9. It sets the dashed budget line.
- **incident length factor:** multiplies every incident length by 0.5, 1 or 2.

**Try it yourself**

1. Keep 99.5 and factor 1. Drag to day 19: 155 minutes, 71.8 percent, burn 1.13. Day 30 ends at 85.6 percent. A burn above 1 can still end inside the budget when the quiet days afterwards pull it down.
2. Set SLO 99.9. The line crosses the 43.2-minute budget on day 11, with burn 4.10 there. A tight SLO leaves almost no room for a 45-minute incident.
3. Set SLO 99.5 and factor 2. The budget is gone on day 19 (310 minutes against 216). Set the factor to 0.5 and it never runs out (42.8 percent used by day 30).

## Observability: the signals behind the numbers

- Observability means extra signals: metrics, logs, traces and lineage.
- A data team must watch **both the data and the pipeline operations**.
- Data signals:
  - **Freshness:** did the data arrive on time?
  - **Volume:** are records missing or duplicated?
  - **Distribution:** have the values shifted?
  - **Lineage:** which upstream caused it, which downstream is hit?
- Pipeline signals: success rate, duration, retry count (and queue time).
- An alert should name a condition that needs action.
- These signals feed the SLIs above.

## Data lineage and impact analysis

- **Data lineage** describes the **origin, movement and transformation** of data through its life cycle.
- Three questions to ask: where does the data come from, how is it transformed, who consumes it?

### Upstream lineage

- It identifies the sources and transformations that produce a dataset.
- Example: a customer database, a sales API and some CSV files give the **raw** data.
- Cleaning and transformation give a **curated** dataset.
- That feeds a dashboard, a machine learning model or a report.
- If the dashboard shows wrong values, upstream lineage finds the original cause.
- Upstream traces data backward. It helps root cause analysis.

### Downstream lineage

- It identifies the consumers affected by a change to a dataset.
- It traces data forward. It helps impact analysis.

```mermaid
flowchart LR
  A["customer database"] --> B["raw customers"]
  C["sales API"] --> D["raw sales"]
  E["CSV files"] --> F["raw files"]
  B --> G["clean customers"]
  D --> H["clean sales"]
  F --> H
  G --> I["curated customers"]
  H --> J["curated sales"]
  I --> K["dashboard"]
  I --> L["churn model"]
  J --> K
  J --> M["revenue report"]
```

- Read right to left to find a cause (upstream).
- Read left to right to find who is affected (downstream).

### Why lineage speeds up impact analysis

Reader question: how does lineage speed up impact analysis?

- **Impact analysis** finds which systems, datasets and consumers are affected if something changes.
- Example: the customer database is the source. A transformation removes the address and age columns. The result feeds a dashboard, a model and a report.
- If you change the table, all three consumers are affected.
- Without lineage a developer must inspect every pipeline, model and report by hand to find who uses the address column. That is slow.
- With lineage the developer sees the dependent systems quickly, and tells the owners before removing the column.
- This prevents unexpected data failures and shortens investigation and debugging time.

The same map answers a timing question. If a table arrives late, lineage shows which workflows are delayed.

The deck adds: prioritise recovery for high-impact data products, and keep technical lineage connected to business ownership.

:::note Correction
The heading was transcribed as "Linear's Speech Impact Analysis". The topic is "Lineage speeds impact analysis".
:::

### Code: lineage as a graph

A lineage map is a directed graph. This block builds the 13 assets above with `networkx`, then asks both questions.

```python
import networkx as nx

lineage = nx.DiGraph()
lineage.add_edges_from([
    ("customer_db", "raw_customers"),
    ("sales_api", "raw_sales"),
    ("csv_files", "raw_files"),
    ("raw_customers", "clean_customers"),
    ("raw_sales", "clean_sales"),
    ("raw_files", "clean_sales"),
    ("clean_customers", "curated_customers"),
    ("clean_sales", "curated_sales"),
    ("curated_customers", "dashboard"),
    ("curated_customers", "churn_model"),
    ("curated_sales", "dashboard"),
    ("curated_sales", "revenue_report"),
])

print("upstream of dashboard:", sorted(nx.ancestors(lineage, "dashboard")))
print("downstream of raw_customers:", sorted(nx.descendants(lineage, "raw_customers")))

def impact(asset):
    hit = nx.descendants(lineage, asset)
    consumers = [n for n in hit if lineage.out_degree(n) == 0]
    return sorted(consumers)

print("remove address from clean_customers, notify owners of:", impact("clean_customers"))
print("sales_api is late, delayed consumers:", impact("sales_api"))

order = list(nx.topological_sort(lineage))
print("build order starts:", order[:4])
print("assets:", lineage.number_of_nodes(), "links:", lineage.number_of_edges())
```

Output:

```text
upstream of dashboard: ['clean_customers', 'clean_sales', 'csv_files', 'curated_customers', 'curated_sales', 'customer_db', 'raw_customers', 'raw_files', 'raw_sales', 'sales_api']
downstream of raw_customers: ['churn_model', 'clean_customers', 'curated_customers', 'dashboard']
remove address from clean_customers, notify owners of: ['churn_model', 'dashboard']
sales_api is late, delayed consumers: ['dashboard', 'revenue_report']
build order starts: ['customer_db', 'sales_api', 'csv_files', 'raw_customers']
assets: 13 links: 12
```

**Reading the output**

- The dashboard has 10 upstream assets. A bad number could come from any of them.
- Removing the address column touches 2 consumers: the churn model and the dashboard. Notify those two owners first.
- A late sales API delays the dashboard and the revenue report, but not the churn model.
- A consumer is an asset with no outgoing link (`out_degree == 0`).

**Line by line**

- `nx.ancestors` is upstream. `nx.descendants` is downstream.
- A stand-in for a real lineage tool: it holds the map by hand rather than reading it from runs.

## Promote one tested artifact

- An **artifact** is the output of a build or workflow.
- It can be a Docker image, a Python package, a compiled application or a trained model.
- The principle: **build once, test it, promote that exact artifact** through the environments.
- Example: version 1.1 is tested in development, then in test, then approved, then deployed to production.
- A Docker image version 2.1 is validated in test, stage and production as the same thing.
- Do not rebuild for each environment.
- Why: development was tested with pandas 2.1, but a fresh production build downloads pandas 2.2.
- Then production behaves differently from what was tested.
- Promoting the same artifact means the tested code and dependencies are what runs.
- The motto is **build once, deploy many times**.

```mermaid
flowchart LR
  B["Build once<br/>version 1.1"] --> D["Development<br/>(tested)"]
  D --> T["Test<br/>(tested)"]
  T --> A{"Approval"}
  A --> P["Production<br/>(same artifact)"]
```

The deck adds:

- Use configuration, not a rebuild, to separate environments.
- Apply approvals where risk needs a human.
- Record who promoted which version and when.
- Support rollback to a known-good release.

:::note Correction
The same artifact keeps one version through every environment (here 1.1). A new number means a new build, which must be tested again.
:::

### Code: rebuild against promote

The block fingerprints an artifact with a hash, shows that a rebuild with a different pandas version changes the fingerprint, then promotes the one tested artifact three times.

```python
import hashlib

def build(source, deps):
    payload = source + "|" + ",".join(f"{k}=={v}" for k, v in sorted(deps.items()))
    return {"digest": hashlib.sha256(payload.encode()).hexdigest()[:12], "deps": dict(deps)}

registry = {}

def publish(version, artifact):
    registry[version] = artifact

deps_dev = {"pandas": "2.1", "numpy": "1.26"}
tested = build("pipeline code v1.1", deps_dev)
publish("1.1", tested)
print("tested artifact:", tested["digest"], tested["deps"])

def rebuild_in_production():
    deps_prod = {"pandas": "2.2", "numpy": "1.26"}
    return build("pipeline code v1.1", deps_prod)

rebuilt = rebuild_in_production()
print("rebuilt artifact:", rebuilt["digest"], rebuilt["deps"])
print("rebuild matches tested:", rebuilt["digest"] == tested["digest"])

history = []

def promote(version, env, approver):
    artifact = registry[version]
    history.append((version, env, approver, artifact["digest"]))
    return artifact["digest"]

for env, approver in (("development", "ci"), ("test", "ci"), ("production", "release-manager")):
    print(env, promote("1.1", env, approver))

same = len({h[3] for h in history}) == 1
print("one digest in every environment:", same)
print("deployment history rows:", len(history))
```

Output:

```text
tested artifact: 277476b555e0 {'pandas': '2.1', 'numpy': '1.26'}
rebuilt artifact: 55b9d085f07c {'pandas': '2.2', 'numpy': '1.26'}
rebuild matches tested: False
development 277476b555e0
test 277476b555e0
production 277476b555e0
one digest in every environment: True
deployment history rows: 3
```

**Reading the output**

- The same source with pandas 2.2 gives a different fingerprint. The rebuilt thing is not what was tested.
- Promotion reuses digest `277476b555e0` in all three environments.
- The history keeps three rows: version, environment, approver, digest. That is the "who promoted what and when" record (without the time, to keep the block short).

**Line by line**

- The digest stands in for a container image digest. Real registries do this for you.

## Containers improve consistency

- A **container** packages the application together with its runtime dependencies and libraries.
- Without containers you deploy to every system by hand. Each system may have a different OS dependency or library version.
- Containers solve this and improve **consistency**.
- The deck adds:
  - pin base images and package versions;
  - keep environment-specific settings outside the image;
  - run with least privilege;
  - scan images for vulnerable dependencies;
  - use the same image locally, in CI and in production.

## Optimising the cost

- Cloud resources cost money.
- DataOps should therefore use resources in an optimised way, without sacrificing reliability.
- **Right-sizing:** select the computing resources according to the actual workload requirements.
- Example: a pipeline uses 2 GB of RAM but runs on a 32 GB machine. The organisation pays unnecessarily.
- **Caching:** an expensive calculation that gives the same result for unchanged inputs is stored, and the stored result is reused.
- **Incremental processing:** process only the new or modified records, instead of scanning the entire data set.
- **Scheduling:** schedule non-urgent jobs for the periods when the resources are cheaper.
- Balance the savings against latency, recovery time and reliability.
- Caching is taught in full in [chapter 3](/docs/bits/api-driven-cloud-architecture/session-6/idempotency-release), and incremental processing in [chapter 1](/docs/bits/api-driven-cloud-architecture/session-6/contracts-batch-backfill).

## Concurrency, scaling and work pools

### Control worker concurrency

- **Concurrency** is the number of tasks and flows executing at the same time.
- Example: 100 tasks all need the same database. If all run at once, the database is overloaded.
- So limit concurrency to a set value.
- The deck adds: match worker resources to CPU, memory and network demand, and test scale-up and scale-down under load.

### Scale out and scale up

- **Scaling out:** add more workers to run tasks in parallel.
- **Scaling up:** keep one worker and give it more CPU and memory.
- Scale out when tasks are independent and the dependencies allow it.

### Work pools

- Different workloads are separated into different **pools or queues**.
- CPU-heavy transformation runs on CPU workers.
- Machine learning training goes to GPU-enabled infrastructure.

### Back pressure

- **Back pressure** appears when a downstream system cannot process data as fast as the upstream produces it.
- Example: a producer writes 1000 records a second. The consumer handles 200 a second.
- The backlog grows by 800 records a second.

```mermaid
flowchart LR
  P["Producer<br/>1000 per second"] --> Q["Queue<br/>backlog +800 per second"]
  Q --> C["Consumer<br/>200 per second"]
```

Reader question: how do you reduce back pressure? Is adding workers enough?

- The queue grows because less is consumed than produced.
- Raise the consumer's capacity: **scale out** the workers, so independent tasks run in parallel.
- Limit concurrency where a shared resource would be overloaded.
- Use **micro-batching** or **rate limiting**.
- The deck adds: apply back pressure when downstream systems slow down.

:::note Correction
Limiting concurrency protects a shared database. It does not drain a backlog. A backlog shrinks only when consumer capacity rises or the producer slows. The block below prints both effects.
:::

### Code: a concurrency limit and a backlog

The first half runs 100 tasks that each use a database connection for 10 ms, with a limit of 100, 10 and 5. The second half computes the backlog for 1, 3 and 5 consumers.

```python
import threading
import time

active = 0
peak = 0
lock = threading.Lock()

def task(gate):
    global active, peak
    with gate:
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.01)
        with lock:
            active -= 1

def run(limit, tasks=100):
    global active, peak
    active = peak = 0
    gate = threading.Semaphore(limit)
    threads = [threading.Thread(target=task, args=(gate,)) for _ in range(tasks)]
    start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return peak, time.perf_counter() - start

for limit in (100, 10, 5):
    peak_now, seconds = run(limit)
    print(f"limit {limit:3d}: peak concurrent database users {peak_now:3d}, wall time about {seconds:.2f} s")

produced_per_second = 1000
for consumers, per_worker in ((1, 200), (3, 200), (5, 200)):
    capacity = consumers * per_worker
    backlog_rate = max(0, produced_per_second - capacity)
    print(f"{consumers} worker(s): capacity {capacity}/s, backlog grows {backlog_rate}/s, after 60 s: {backlog_rate * 60}")
```

Output:

```text
limit 100: peak concurrent database users 100, wall time about 0.01 s
limit  10: peak concurrent database users  10, wall time about 0.12 s
limit   5: peak concurrent database users   5, wall time about 0.25 s
1 worker(s): capacity 200/s, backlog grows 800/s, after 60 s: 48000
3 worker(s): capacity 600/s, backlog grows 400/s, after 60 s: 24000
5 worker(s): capacity 1000/s, backlog grows 0/s, after 60 s: 0
```

**Reading the output**

- With no limit, 100 tasks hit the database at once. With a limit of 5, never more than 5 do.
- The price is time: 0.01 s, 0.12 s and 0.25 s in this run. A lower limit protects the database and slows the batch.
- One consumer leaves an 800-per-second backlog, which is 48,000 records after a minute.
- Five consumers match the 1000-per-second producer, so the backlog stops growing.

**Line by line**

- `threading.Semaphore(limit)` is the concurrency limit: only `limit` threads may hold it.
- `peak` records the highest number of tasks inside the gate at once.

### Choose the right work pool

- A **work pool** links the orchestrator to the place where code runs.
- The orchestrator (Prefect Cloud or a Prefect server) decides **what needs to run and when**, and holds the deployment and schedule.
- A pool has its own worker.

```mermaid
flowchart TB
  S["Orchestrator<br/>(Prefect Cloud or server)<br/>deployments and schedules"] --> A["Work pool: process"]
  S --> B["Work pool: Docker"]
  S --> C["Work pool: Kubernetes"]
  A --> A1["Process worker<br/>local process"]
  B --> B1["Docker worker<br/>container"]
  C --> C1["Kubernetes worker<br/>Kubernetes job"]
```

- In a pool you define the **infrastructure configuration**.
- A worker-based pool receives scheduled runs.
- Each pool suits a different workload:

| Pool | Workload |
| --- | --- |
| Process | Local development |
| Docker | Containerised workflows |
| Kubernetes | Cloud-native execution |
| VM-based | A dedicated computing environment |

- You can have several pools.
- Example: an organisation with simple pipelines also has memory-heavy transformations and GPU training.
- One infrastructure may not suffice, so use pools with different CPU, memory and GPU.
- The deck adds:
  - define infrastructure defaults centrally;
  - override resources only when a deployment needs it;
  - restrict access to sensitive pools;
  - measure queue time and worker utilisation.

:::note Correction
The tool name was transcribed as "perfect". It is Prefect.
:::

### Isolate workload classes

- Take two workflow types: reports need little memory, and machine learning training needs a GPU and a lot of memory.
- If both share a worker, a heavy training job delays the critical report.
- So isolate the **workload classes**.
- **Concurrency:** several tasks are in progress during the same period.
- **Parallelism:** several tasks execute at the same moment.

### Where are these settings made?

Reader question: which framework sets scaling and concurrency?

- There is no separate framework. These are a continuation of DataOps.
- You set the values on the cloud platform. On Azure that can be the portal, a template such as an ARM template, or the user interface.

## Trigger workflows with events

Two kinds of workflow:

- **Scheduled:** runs at a predefined time, for example at midnight.
- **Event-driven:** runs when something happens. Examples: a file upload, a file arriving in cloud storage, a message published to a queue.

Four more points:

1. **Deduplication.** A notification may arrive twice. The pipeline identifies the duplicate by the **event ID** and does not process it again.
2. **Metadata as parameters.** The file name and the event ID pass into the flow as flow parameters.
3. **Replay.** Processing earlier events again, usually for recovery. Replay must be safe and must not create duplicate output.
4. **Idempotency.** Messages can be delivered several times, so event systems need it.

Example: in an e-commerce platform a file is uploaded to cloud storage. The upload produces an event. The event triggers a Prefect deployment.

The deck adds:

- Handle events that arrive late or out of order.
- Use schedules when event infrastructure adds no value.

## Parameters against configuration

- A **parameter** controls a specific run: processing date, region, batch size.
- **Configuration** is about the environment and its behaviour: memory, storage location.
- Configuration is set per environment. Parameters are set per run.
- A third thing is **secrets**: authentication details such as API keys. They are kept apart from both.

:::note Correction
An API key is sometimes listed among the parameters. It is a secret, and it belongs in a secret manager, not in the parameters.
:::

- The deck adds:
  - validate parameter types and ranges;
  - provide safe defaults for local development;
  - record the effective values with the run metadata.

### Code: events, replay and parameters

The block handles three events (one repeated), replays the history, and then merges per-run parameters with per-environment config.

```python
processed = set()
outputs = {}

def handle(event):
    if event["id"] in processed:
        return "duplicate ignored"
    params = {"file_name": event["file"], "event_id": event["id"]}
    outputs[event["file"]] = f"loaded {params['file_name']}"
    processed.add(event["id"])
    return "processed"

events = [
    {"id": "e1", "file": "orders_0501.csv"},
    {"id": "e2", "file": "orders_0502.csv"},
    {"id": "e1", "file": "orders_0501.csv"},
]
for e in events:
    print(e["id"], handle(e))
print("outputs:", len(outputs), "processed ids:", sorted(processed))

def replay(history):
    before = dict(outputs)
    for e in history:
        outputs[e["file"]] = f"loaded {e['file']}"
    return before == outputs

print("replay changed nothing:", replay(events))

config = {"development": {"storage": "./local", "memory_mb": 512},
          "production": {"storage": "s3://prod-bucket", "memory_mb": 4096}}

def run_flow(env, date, region="south", batch_size=500):
    effective = {"env": env, "date": date, "region": region, "batch_size": batch_size, **config[env]}
    return effective

print(run_flow("development", "2026-12-01"))
print(run_flow("production", "2026-12-01", region="west", batch_size=2000))
```

Output:

```text
e1 processed
e2 processed
e1 duplicate ignored
outputs: 2 processed ids: ['e1', 'e2']
replay changed nothing: True
{'env': 'development', 'date': '2026-12-01', 'region': 'south', 'batch_size': 500, 'storage': './local', 'memory_mb': 512}
{'env': 'production', 'date': '2026-12-01', 'region': 'west', 'batch_size': 2000, 'storage': 's3://prod-bucket', 'memory_mb': 4096}
```

**Reading the output**

- The second `e1` is ignored, so 3 events give 2 outputs.
- Replaying the same history leaves the outputs unchanged because writes are keyed by file name.
- The same flow runs in both environments. Only the parameters (`date`, `region`, `batch_size`) and the config (`storage`, `memory_mb`) differ.

**Line by line**

- `processed` is a set of event IDs: the deduplication memory. In real systems it must survive a restart.
- `**config[env]` is the per-environment layer. The function arguments are the per-run layer.

This is an offline stand-in. It does not call Prefect or a real queue.

## Common mistakes

1. **Rebuilding for production.**
   - It feels right because "the code is the same".
   - A new build can pull newer dependencies. Promote the tested artifact instead.
2. **Treating the SLO as a goal of 100 percent.**
   - It feels safe.
   - A budget of zero leaves no room for any failure. Pick a target the consumers need, and spend the budget on purpose.
3. **Reading burn rate on one day.**
   - On day 4 a 20-minute incident shows a burn of 0.69, which looks calm.
   - Read it with the window: the day 19 value of 1.13 is the real warning.
4. **Limiting concurrency to clear a backlog.**
   - It feels like "control".
   - It protects the database but slows draining. Scale out the consumers instead.
5. **Giving every workload the same worker.**
   - It is simple to set up.
   - A heavy training job delays the critical report. Use separate pools.

## Practice questions

:::note Added for this site
The class had no quiz. These questions were written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> A pipeline's SLO is 99 percent of reports before 07:00. What is the error budget?</summary>

The budget is 100 percent minus 99 percent, which is 1 percent.

It is the share of reports that may be late while the SLO still holds.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which one is measured and which one is promised: SLI, SLO, SLA?</summary>

The SLI is the measured performance.

The SLO is the target. The SLA is the agreement with consequences.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> An hourly pipeline runs 720 times in 30 days with an SLO of 99.9 percent. How many failed runs are allowed?</summary>

The budget is 720 times 0.1 percent, which is 0.72 of a run.

So a single failed run breaks the SLO for that month.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A column is removed from a table that feeds a dashboard and a model. How does lineage help?</summary>

Downstream lineage lists the dashboard and the model as consumers.

Their owners are told before the change, so nothing fails unexpectedly.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A producer writes 1000 records a second and each worker consumes 200. How many workers stop the backlog growing?</summary>

Five workers give 1000 a second, which matches the producer.

With fewer workers the backlog grows by the difference each second.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Why can the same artifact run in development, test and production, and what changes between them?</summary>

The artifact is built once and promoted. Only configuration changes between environments.

That keeps the tested code and dependencies identical.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> At 99.5 percent, burn rate reads 1.13 on day 19 and the month ends inside the budget. Is the alert at 1.13 a false alarm?</summary>

No. A burn above 1 means that if incidents continue at that pace the budget runs out.

Here the quiet days after day 19 brought the final value to 0.86. The alert asked someone to look, which is its job.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> An event arrives twice and a replay runs next week. What two properties stop duplicate output?</summary>

Deduplication by event ID stops the second delivery.

Idempotent writes, keyed by a stable name, make the replay safe.

</details>

## Go deeper

- The deck of lectures 5 and 6 (opened 5 December 2026), pages 47 to 55, 71 to 74 and 76 to 81.
- Session 5, for the tools used here: [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration) and [CI/CD for data pipelines](/docs/bits/api-driven-cloud-architecture/session-5/ci-cd-for-data-pipelines).
- No outside source was opened for this chapter.

## Check yourself

- I can compute an error budget from an SLO, in percent and in minutes.
- I can say what burn rate means and read it against the window.
- I can list the steps of incident response and choose rerun, rollback or backfill.
- I can find the upstream cause and the downstream impact in a lineage map.
- I can explain build once, deploy many times.
- I can choose a concurrency limit and a work pool for a workload.
- I can tell a parameter from configuration and from a secret.

## Where to go next

- Next: [Idempotency, retries, security and release](/docs/bits/api-driven-cloud-architecture/session-6/idempotency-release).
- Back: [Data contracts, batch, streaming and backfills](/docs/bits/api-driven-cloud-architecture/session-6/contracts-batch-backfill).
- Related: [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth).
