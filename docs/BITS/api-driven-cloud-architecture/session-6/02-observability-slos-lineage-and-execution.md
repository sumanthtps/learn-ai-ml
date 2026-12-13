---
id: bits-api-s6-slo-lineage-execution
title: "Observing, responding and recovering: SLOs, lineage, incidents, disaster recovery, one tested artifact and containers"
sidebar_label: "2 · Observe, respond, recover"
sidebar_position: 2
slug: /bits/api-driven-cloud-architecture/session-6/slo-lineage-execution
description: "The session 6 deck in order: incident response, SLI, SLO and SLA with the error budget, lineage and impact analysis, observing data and operations, disaster recovery with RTO and RPO, promoting one tested artifact and containers, with runnable code and a burn-rate lab."
tags: [bits, api, slo, lineage, observability, disaster-recovery]
---

import BitsSloBudgetLab from '@site/src/components/viz/BitsSloBudgetLab';

> **Source:** BITS S1-26_AIMLCZG549, class of 5 Dec 2026, Prof. Ankita Karmakar, and the course deck "Lecture 5 and 6".

:::note Source and status
- This chapter follows the class of 5 December 2026 (API Driven Cloud Native Solutions, contact session 6) and the deck "Lecture 5 and 6".
- **Headings are the slide titles, in deck order.** A title that appears twice in the deck (a short summary, then a longer treatment) is one section here, marked with both slide numbers, and holds what was said both times.
- The deck pages are text bullets with no figures, so every diagram was drawn for this site.
- The code ran with Python 3.12 and the libraries named in each block. It stands in for Prefect and real services and imitates their behaviour offline.
- There was no quiz. The practice questions are written for this site.
:::

**In one line.** A reliable pipeline is one you can measure (SLOs and an error budget), trace (lineage), recover (incident steps and disaster recovery) and ship unchanged (one tested artifact in a container).

:::tip Before you start
- [Contracts to caching](/docs/bits/api-driven-cloud-architecture/session-6/contracts-batch-backfill): retries, idempotency and backfills, which the recovery steps use.
- What a container is: [Containers, Docker and Kubernetes](/docs/bits/api-driven-cloud-architecture/session-3/containers-docker-and-kubernetes).
- Reading time about 60 minutes, plus 20 minutes for the code and the lab.
- After this chapter you can:
  - walk an incident through detect, triage, contain, recover, communicate and review;
  - compute an error budget and a burn rate;
  - trace upstream causes and downstream impact;
  - check a recovery plan against an RTO and an RPO;
  - explain build once, deploy many times.
:::

## In this chapter

| Section |
| --- |
| Incident Response Needs Owners |
| Define Reliability with SLOs |
| Lineage Speeds Impact Analysis |
| Observe Data and Operations |
| Design for Disaster Recovery |
| Promote One Tested Artifact |
| Containers Improve Consistency |

## In 30 seconds

- A hospital does not wait for a patient to collapse before it measures anything. It has alarms, a map of who depends on whom, a drill for emergencies and a second site if the building is lost.
- A data pipeline needs the same: alerts that say what to do, SLOs that say how good is good enough, lineage that says who is hurt, a recovery plan with a clock, and a release that is the exact thing you tested.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Incident | An unexpected event that hurts the availability or reliability of a production system | A table arrives late |
| SLI | Service level indicator: the measured performance | 98.6 percent of reports before 07:00 |
| SLO | Service level objective: the target | 99 percent before 07:00 |
| SLA | Service level agreement: the promise, with consequences | A penalty if missed |
| Error budget | 100 percent minus the SLO | 1 percent |
| Lineage | Where data came from, how it was changed and who uses it | Source, clean table, dashboard |
| RTO and RPO | Longest downtime and longest data loss accepted | 1 hour and 15 minutes |
| Artifact | The output of a build, such as a Docker image | Image version 2.1 |


## Incident Response Needs Owners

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


## Define Reliability with SLOs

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


## Lineage Speeds Impact Analysis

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


## Observe Data and Operations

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


## Design for Disaster Recovery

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
- Example: on AWS, the primary region is Mumbai and the secondary region is Bangalore. Replication has already happened. If Mumbai fails in a disaster, the Bangalore region is available and serves the traffic.
- RTO is lower, but it is not zero or null.
- The system must first detect the primary region failure, then switch the traffic to the secondary region. That takes some latency.
- No system has zero downtime. The RTO becomes a minimal, acceptable value, and the work is mostly routing.

:::note Correction
- Mumbai and Bangalore are the class's illustration of a primary and a secondary region.
- Check the provider's current list of regions before copying the example into a real design.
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


## Promote One Tested Artifact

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


## Containers Improve Consistency

- A **container** packages the application together with its runtime dependencies and libraries.
- Without containers you deploy to every system by hand. Each system may have a different OS dependency or library version.
- Containers solve this and improve **consistency**.
- The deck adds:
  - pin base images and package versions;
  - keep environment-specific settings outside the image;
  - run with least privilege;
  - scan images for vulnerable dependencies;
  - use the same image locally, in CI and in production.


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

## Practice questions

:::note Added for this site
The class had no quiz. These questions are written for this site.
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
<summary><strong>Q5 (Medium).</strong> Why can the same artifact run in development, test and production, and what changes between them?</summary>

The artifact is built once and promoted. Only configuration changes between environments.

That keeps the tested code and dependencies identical.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> At 99.5 percent, burn rate reads 1.13 on day 19 and the month ends inside the budget. Is the alert at 1.13 a false alarm?</summary>

No. A burn above 1 means that if incidents continue at that pace the budget runs out.

Here the quiet days after day 19 brought the final value to 0.86. The alert asked someone to look, which is its job.

</details>

<details>
<summary><strong>Q7 (Medium).</strong> Backups run every 30 minutes and the RPO is 15 minutes. Does the plan meet the RPO?</summary>

- No. In the worst case you lose 30 minutes of data.
- Back up at least every 15 minutes, or replicate continuously.

</details>

## Go deeper

- The course deck "Lecture 5 and 6".
- [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration) and [CI/CD for data pipelines](/docs/bits/api-driven-cloud-architecture/session-5/ci-cd-for-data-pipelines), for the tools these ideas run on.
- No outside source was opened for this chapter.

## Check yourself

- I can walk an incident through its six steps and name the three recovery moves (rerun, rollback, backfill).
- I can tell SLI, SLO and SLA apart and compute an error budget.
- I can trace a bad dashboard value upstream and list the consumers of a column downstream.
- I can say which signals show data health and which show pipeline health.
- I can check a backup plan against an RTO and an RPO.
- I can explain why the tested artifact is promoted and not rebuilt.

## Where to go next

- Back: [Contracts to caching](/docs/bits/api-driven-cloud-architecture/session-6/contracts-batch-backfill).
- Next: [Running pipelines](/docs/bits/api-driven-cloud-architecture/session-6/running-pipelines): cost, work pools, concurrency, events, parameters, secrets and the Prefect API.
