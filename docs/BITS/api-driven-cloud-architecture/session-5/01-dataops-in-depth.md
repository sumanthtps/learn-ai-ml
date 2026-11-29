---
id: bits-api-s5-dataops
title: "DataOps in depth"
sidebar_label: "1 · DataOps in depth"
sidebar_position: 1
slug: /bits/api-driven-cloud-architecture/session-5/dataops-in-depth
description: "Why DevOps alone is not enough for data, the challenges, activities, principles, life cycle, definitions, two reference architectures, quality gates, five observability dimensions, reproducibility, governance and how to choose tools, with runnable data checks and a lab."
tags: [bits, api, dataops, data-quality, observability, governance]
---

import BitsDataQualityLab from '@site/src/components/viz/BitsDataQualityLab';

:::note Source and status
This chapter follows the fifth class meeting (28 November 2026) of API Driven Cloud Native Solutions, from its recording only. The deck shown in that meeting repeats session 4 material and is not the content of this chapter. The meeting had no quiz, so the practice questions are written for this site. The definitions attributed to Gartner and to DataKitchen are given as taught: the original publications were not opened. All code was run with Python 3.12.4, pandas 3.1.1 and NumPy 2.5.5 on 28 November 2026. The lab was type-checked but not opened in a browser.
:::

**In one line.** DataOps applies the habits that make software delivery reliable to data, because the same code gives different answers when the data underneath it changes.

:::tip Before you start
- You should know what DevOps and CI/CD are: [DevOps and CI/CD](/docs/bits/api-driven-cloud-architecture/session-3/devops-and-ci-cd).
- You should have met DataOps once: [DataOps: an introduction](/docs/bits/api-driven-cloud-architecture/session-4/dataops-introduction). This chapter goes through it again, with more depth.
- Reading time about 35 minutes, plus 10 minutes to run the code and the lab.
- After this chapter you can explain why DataOps exists, list its activities, principles, life cycle and architectures, run quality gates with quarantine and fail fast, name the five observability dimensions, record a run so it can be reproduced, and choose tools by category.
:::

## In 30 seconds

- Think of a bakery that gets flour from several suppliers.
- The recipe stays the same, but one morning the flour is damp and the bread fails.
- Fixing the recipe does not help, because the recipe was never the problem.
- DataOps is the bakery's habit of checking each delivery at the door, writing down which batch went into which loaf, and ringing the baker as soon as something is off.
- Data is the flour, and the pipeline is the recipe.
- Think of DataOps as quality control for the ingredients, not just for the recipe.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| DataOps | Data operations: a way to streamline, manage and automate the flow of data | A nightly sales pipeline with checks and alerts |
| Quality gate | A validation checkpoint that decides whether data may move to the next stage | Reject a row with a negative age |
| Fail fast | Detect a problem as early as possible and stop, rather than pass bad data on | Stop at the first failing check |
| Quarantine | Isolate invalid records until someone investigates | Park 2 rows with no customer id |
| Reconciliation | Compare source and target counts | 1000 rows in, 1000 rows out |
| Observability | Watching a system's internal condition through metrics and measurements | Freshness, volume, distribution, lineage, reliability |
| Lineage | Where the data originated and which steps it passed through | Report, from clean orders, from raw orders, from the shop database |
| Reproducibility | Repeating an earlier run with the same input and environment | Re-running last month's report |
| Least privilege | Give a user or service only the permissions the work needs | The analyst cannot read card numbers |
| Orchestration | Coordinating tasks, their order and their dependencies | Clean before train, train before report |

## What this session covers

- DataOps, taken again from the start, with more depth than before.
- Prefect, a Python workflow tool: [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration).
- GitHub Actions for CI/CD of data pipelines: [CI/CD for data pipelines](/docs/bits/api-driven-cloud-architecture/session-5/ci-cd-for-data-pipelines).
- This chapter covers the first item, up to the choice of tools.

## The big picture

The diagram was drawn for this site. It shows where each idea of this chapter sits on one data path.

```mermaid
flowchart LR
  S["Sources<br/>databases, files, APIs, sensors"] --> I["Ingest"] --> T["Transform"] --> P["Process"] --> A["Analyse"] --> C["Consumers"]
  G["Quality gates<br/>schema, completeness, validity,<br/>uniqueness, reconciliation"] -.-> T
  G -.-> P
  O["Observability<br/>freshness, volume, distribution,<br/>lineage, reliability"] -.-> I
  O -.-> C
  R["Versioning<br/>code, data, environment, parameters, metadata"] -.-> P
  V["Governance<br/>classification, least privilege, secrets,<br/>encryption, audit, retention"] -.-> S
  V -.-> C
```

## The idea in plain words

- Software delivery guards the code. Data delivery has to guard the data as well.
- The code can stay the same while the data changes. Then the result changes.
- So we add four things next to the DevOps habits: validation, monitoring, versioning and governance.
- The rest of the chapter takes each one in turn.

## Worked example, step by step

- A toy table of 10 orders is used here, in the code and in the lab.
- The ages are 34, 29, 41, 36, 33, 38, 31, 37, 35 and 36.
- The data is due by 08:00 and arrives at 07:40.

1. **Freshness.** Minutes after midnight, 08:00 is $8 \times 60 = 480$ and 07:40 is $7 \times 60 + 40 = 460$. The data is on time, with 20 minutes to spare.
2. **Volume.** Ten rows are expected. A band of plus or minus 10 per cent allows 9 to 11 rows.
3. **Reconciliation.** The source sent 10 rows, so the target must hold exactly 10.
4. **Distribution.** The sum of the ages is 350, so the mean is

$$
\bar{a} = \frac{350}{10} = 35.0
$$

   In words: the average age is 35. A check that allows the mean to move by at most 10 accepts 25 to 45.
5. **Late by two hours.** If the data arrives at 10:00, that is $600 - 480 = 120$ minutes late. Freshness fails.
6. **One row lost on load.** The target holds 9 rows. Volume still passes, because 9 is inside 9 to 11. Reconciliation fails, because $9 \ne 10$.
7. **Drift.** If three ages become 100, the sum is $350 - 108 + 300 = 542$ and the mean is 54.2. Distribution fails.

The code and the lab reproduce each of these numbers.

## DevOps recap, and why DevOps alone is not enough

:::note Recap
Session 4 taught this ground once: [DataOps: an introduction](/docs/bits/api-driven-cloud-architecture/session-4/dataops-introduction). The statements are given again here, briefly and in the order of this class meeting.
:::

- **API recap.** With an API, two software applications communicate with each other. They need not know each other's internal implementation.
- Endpoints are exposed, and those endpoints are called by other applications. An API can also call a service.
- Applications and services use APIs to communicate and to exchange information. They also automate operations in a cloud environment.
- **Why the need for DataOps came.** DevOps combines software development and operations.
- The traditional DevOps pipeline has five steps: write the code, build, test, deploy and monitor.
- Data science involves code and also data, and the data is continuously changing.
- The data science path is: collect the data, clean it, explore it, analyse it, and finally train, evaluate and publish.
- Even if the code stays unchanged, the results change, because the input data changes. That is where the need for DataOps came: it deals with both code and continuously changing data.

### DevOps against DataOps

| | DevOps | DataOps |
| --- | --- | --- |
| What it manages | The software code | The code and the changing data |
| What it delivers | A working application, whose functionality can be tested | Reliable data and analytics |
| Focus | Software delivery | Continuous data delivery, even while the data changes |

- DevOps practices alone are not sufficient. If the data changes continuously, we need data validation.
- We also need monitoring, versioning and governance. That is where the need for DataOps comes.

## Challenges of adopting DevOps in data science

There are four challenges.

1. **Data science is exploratory.**
   - A company wants to predict customer churn (customers who stop buying).
   - The data scientist experiments with different features, data sets and algorithms before a suitable solution appears.
   - Traditional software development mostly starts from defined requirements.
   - In data science the data keeps changing, new features get added, data sets change and even the algorithms change.
2. **Data sources are many and they change.**
   - Data comes from APIs, from sensors, from CSV and JSON files, from databases, from websites and from other sources.
   - Sensors and IoT (the Internet of Things, connected devices) come later in the course.
   - These sources can be added, removed or modified frequently.
   - A change in a source breaks the downstream pipeline.
3. **Data cleansing is needed.**
   - Real data has missing values, duplicates, incorrect formats, inconsistent values and invalid records.
   - The cleaning step has to handle all of these.
4. **Reproducibility is hard.**
   - A data science experiment needs the same code, the data set, the library versions and the configuration.
   - If any of these change, the results change.
   - Data science pipelines are more dynamic, and they are not easy to reproduce with conventional pipelines.

:::note Correction
The speech-recognition text writes IoT as a garbled word. It is the Internet of Things, covered later in the course.
:::

## What DataOps is, and its major activities

- DataOps is a methodology to streamline, manage and automate the data flow within the organisation.
- It has these major activities:
  1. **Data ingestion.** Collect data from different sources.
  2. **Data transformation.** Convert the data into a suitable format.
  3. **Data processing.** Apply calculations, filtering and business logic.
  4. **Insight.** Extract the results into meaningful insights.
- All of this can be automated, so that no manual intervention is needed.
- We also monitor the pipelines, to ensure that they execute correctly.
- **Bank example.** A bank receives the transaction data of several customers every day. A DataOps pipeline automatically collects the transactions, removes the duplicates and runs the data quality checks. It calculates some statistics and generates a report, for example a fraud analysis report.
- This reduces the manual effort, the infrastructure management time and the operational errors.

## The operating principles

1. **Collaboration.**
   - The roles are data engineers, data scientists, analysts and operations teams.
   - They should work together, not independently.
   - There is a shared responsibility for data quality across all these teams.
2. **Automation.**
   - Repetitive activities are ingestion, testing, deployment and monitoring.
   - They should all be automated.
3. **Quality built in.**
   - Data quality should be checked throughout the pipeline.
   - Do not wait for the final output: validate the data at every stage.
4. **Fast feedback.**
   - Problems should be detected and communicated quickly.
   - If a data source stops sending records, the team responsible should get an alert immediately.
5. **Continuous improvement.**
   - The teams measure the performance and identify the bottlenecks.
   - They improve the pipeline regularly.
   - A pipeline that takes 2 hours is examined to see which stage consumes the most time, and that stage is optimised.

## The DataOps life cycle

1. **Plan.** Define the business problem, the expected data format and the success criteria. Example: a report generated at 8 a.m. every day, with 99 per cent completeness.
2. **Develop.** Write a function or a transformation, and unit tests or other corresponding tests for it.
3. **Integrate.** Combine the different components. Version the code, the configuration and the schemas. A version control system such as Git, hosted on GitHub, does this job.
4. **Release.** Deploy the pipeline through the development, testing and production environments.
5. **Operate.** Schedule the execution of the pipeline, monitor the results, raise alerts and recover from failures.
6. **Improve.** Analyse the performance metrics and the previous incidents, to improve reliability and efficiency.

```mermaid
flowchart LR
  P["Plan"] --> D["Develop"] --> I["Integrate"] --> R["Release"] --> O["Operate"] --> M["Improve"]
  M -->|"sources and requirements keep changing"| P
```

- The life cycle is continuous, because the data sources and the business requirements keep changing.

## DataOps is a team sport

- Many roles take part: data engineers, data scientists, DevOps engineers, people from the platform team, and the governance and security team.
- **Fraud detection example.**
  - Someone generates the data, for example the transaction data.
  - The data engineers prepare it.
  - The data scientists develop the fraud detection model.
  - The platform engineers run the pipeline and make sure it runs reliably.
  - Security makes sure the sensitive information is protected.
- Shared ownership reduces the communication gap and improves data delivery. That is why it is a team sport.

## Definitions

### Gartner

- DataOps is a collaborative data management practice.
- It has three terms: collaboration, predictable delivery and change management.
  - **Collaboration.** The teams work together to manage the data. The consumers receive reliable data at the expected times.
  - **Change management.** Changes to data, to schemas and to models are managed systematically.
  - **Security.** Security teams make sure that only authorised users and services access the data.
  - **Quality.** The data quality is maintained to defined standards.
- Together these make the whole DataOps delivery predictable.

### DataKitchen

DataOps is a combination of agile, lean, analytics and DevOps.

- **Agile.**
  - Deliver the right value to the right users through small, iterative improvements.
  - Instead of building a complete platform over six months, the team builds some basic functionality first.
  - It then improves that based on feedback from the stakeholders.
- **Lean thinking.**
  - Eliminate waste and bottlenecks.
  - Remove unnecessary steps, for example duplicate data storage. Removing it also reduces the waiting time to process the values.
  - Remove unnecessary processing steps.
- **DevOps practices.** Collaboration, automation, CI and CD (continuous integration and continuous delivery), and monitoring.
- **Data analytics.** Four types:
  - **Descriptive:** what happened. Example: why did sales decrease in an e-commerce application.
  - **Diagnostic:** why it happened. Example: a shortage of stock of one product.
  - **Predictive:** what may happen.
  - **Prescriptive:** what we should do to achieve something.
- DataOps combines all these practices into one collaborative approach, so that there are more valuable data products.

## DevOps concepts used in DataOps

| Concept | What it does for data |
| --- | --- |
| Source code management | Git and GitHub keep the code and the pipeline definitions |
| Continuous integration (CI) | Frequently integrates code changes and automatically tests the pipeline changes |
| Continuous delivery and deployment (CD) | Keeps validating the code that is ready for release, and automatically deploys the changes that satisfy the required checks |
| Observability | Monitors the execution, the logs and the data quality |
| Culture | Encourages collaboration and communication |

## The canonical data architecture

"Canonical" means a standard representation.

```mermaid
flowchart LR
  S["Sources<br/>database, files, applications, external systems"] --> L["Raw data lake<br/>data in its original form"]
  L --> E["Data engineering<br/>clean, integrate, transform"]
  E --> R["Processed and structured data"]
  R --> D["Data science<br/>statistics and machine learning"]
  D --> V["Visualisation<br/>graphs, dashboards, reports"]
  V --> C["Consumers<br/>people or systems"]
  G["Data governance: access, security, ownership"] -.-> L
  G -.-> E
  G -.-> D
  G -.-> V
```

- Sources are on the left: a database, files, applications and some external systems.
- The data is ingested into a raw data lake, which stores it in its original form before processing.
- From the raw data lake it goes to data engineering. This cleans, integrates and transforms the raw data.
- The result is processed, structured data, which feeds analytics.
- Data science uses this refined data for statistical analysis and for machine learning.
- Then comes data visualisation: results as graphs, dashboards and reports.
- Data governance controls the data access, the security and the ownership. It is applied across the whole pipeline.
- Finally the data is consumed by the data customers. They may be individuals, or systems that consume the processed information.
- The architecture can be hosted on the cloud or on premises.
- **Limitation.** It is a very basic architecture. It shows no automated testing, no environment management and no deployment controls.

## The DataOps functional architecture

- This is an extension of the canonical architecture. It adds automation, testing, orchestration and environment management.
- The same flow is there: raw data, refined data, then analytics.
- After analytics come three more functions: orchestrate, monitor and test.

```mermaid
flowchart LR
  RAW["Raw data"] --> REF["Refined data"] --> AN["Analytics"]
  AUTO["Automated deployment: development to testing to production"] -.-> RAW
  AUTO -.-> AN
  ORCH["Orchestrate<br/>execution order and dependencies"] -.-> RAW
  MON["Monitor<br/>performance, status, failures"] -.-> REF
  TEST["Test<br/>code and data meet quality requirements"] -.-> AN
```

- **Orchestration** coordinates all the pipeline tasks, with their execution order and their dependencies.
- **Monitoring** observes the pipeline performance, the execution status and the failures.
- **Testing** ensures that both the code and the data satisfy the quality requirements.
- Together they validate the move from development to testing through automated processes.
- The complete deployment process is automated, and the validated code moves from development to the testing phase and then to production.
- **Platform components** sit under it:
  - storage and version control, which maintain the code and the artefacts;
  - history and metadata, which record the previous executions;
  - authentication and permissions, for controlled access;
  - a store for secrets, which securely stores the credentials;
  - metrics and reports, with which the teams understand the reliability of the pipeline;
  - environment management, which maintains a consistent execution environment.
- **The difference.** The canonical architecture focuses on how the processing is done. The functional architecture adds automation, continuous testing, deployment, monitoring and governance.

:::note Correction
The speech-recognition text calls the credentials store "environment", which is also the name of the last item. The store of credentials is the secrets store, covered below under governance. Environment management is a separate component.
:::

## Automation in a data pipeline

- Automation manages the complete pipeline with no manual intervention, or with minimal manual intervention.
- An organisation may receive data from thousands of sources. Processing all of them manually is inefficient.
- An automated pipeline collects, integrates, validates and publishes the data.
- The pipeline can also identify anomalies, generate alerts and notify the team.
- A dashboard lets the team investigate the issue.
- **Example.** A monitoring system sees an abnormal increase or decrease, and sends the alert to the responsible team. With the dashboard, the team investigates what the issue is.

## Quality gates for a data pipeline

A quality gate is a validation checkpoint. It determines whether the data is allowed to proceed to the next stage.

| Check | What it verifies | Example |
| --- | --- | --- |
| Schema | The structure and the type | Age must be an integer |
| Completeness | No missing values in key fields | Customer id or product id is never null |
| Validity | The business rules | Age cannot be negative |
| Uniqueness | No duplicates | Order id, product id and customer id are unique |
| Reconciliation | Source against target | 1000 records in the source, 1000 in the output |

- **Fail fast.** Detect the problem as early as possible. Do not allow incorrect data to reach the downstream consumers.
- **Quarantine.** Isolate the invalid records and data sets until they are investigated.

## Observability

- Observability means monitoring the internal condition of a system through metrics, outputs or measurements.
- It has five dimensions:
  1. **Freshness.** Did the data arrive on time? A data set expected at a particular time that arrives 2 hours late is a freshness problem.
  2. **Volume.** Is the expected number of records there?
  3. **Distribution.** Are the statistical properties changing? If the customer age suddenly moves from 35 to 100, a distribution check should identify the anomaly.
  4. **Lineage.** Where did the data originate?
  5. **Reliability.** How frequently does the pipeline succeed?
- Dashboards show the trends. Alerts notify the teams.
- These metrics create fast feedback.

:::note Correction
The age example, from 35 to 100, is a distribution check, not a volume check. Volume counts records. Distribution looks at the values inside them.
:::

In numbers: if 28 of 30 runs succeeded,

$$
\text{reliability} = \frac{28}{30} = 0.933
$$

In words: reliability is the share of runs that succeeded, here 93.3 per cent.

## Reproducibility and versioning

- Reproducibility is the ability to repeat a previous execution using the same input and the same environment.
- A run has five kinds of component to record:
  - **Code.** Scripts such as Python files, SQL statements and models.
  - **Data.** Snapshots or versions of the data.
  - **Environment.** The Python version, the packages and the container images.
  - **Parameters.** The date range, the thresholds and the model settings.
  - **Metadata.** The run id and the time stamp.
- **Example.** A machine learning model reached 95 per cent accuracy last month and 80 per cent this month. Without versioning it is very difficult to tell whether the data set changed, the code changed, a dependency changed or the parameters changed.
- With versioning the team can reconstruct the execution. The reproducible pipeline can be re-run and audited.
- Without versioning it is very difficult to identify what has changed.

## Data governance

Data governance ensures that data is managed securely, responsibly and consistently.

1. **Data classification.** Identify sensitive information: passwords, secrets, financial details and medical records. Classify it before processing.
2. **Least privilege.** Give only the necessary permissions to the users or services that need them for the work.
3. **Secret management.** Store passwords, API keys and credentials in a secret manager, such as a key vault, instead of in the source code.
4. **Encryption in transit.** Protect data moving between two systems, for example through HTTPS.
5. **Encryption at rest.** Protect data held in a database, in files or in a storage system.
6. **Auditability.** Record the access and the approvals.
7. **Retention policy.** Decide how long the data is stored. After that duration the data is deleted.
8. **Minimal data.** An e-commerce company builds an analytics pipeline. It needs the transaction details of the customers, but probably not their full payment details. The pipeline should receive only the information that it needs.

All of these come under governance.

## Tools for DataOps

- **Apache Airflow.** Workflow scheduling and orchestration. Open source.
- **Prefect.** Python-based workflow orchestration. It is the main tool of this course, and the next chapter covers it. In the course project it can be used to show monitoring and observability.
- **Dagster.** A data ETL and machine learning pipeline tool. (ETL means extract, transform, load.)
- **DataKitchen.** DataOps automation and management.
- **No single tool fits every requirement.** Tools are chosen by category, not by name. Each category solves a different problem:

| Category | What it should provide |
| --- | --- |
| Transformation | Reusable SQL, stored procedures, functions or Python logic |
| Orchestration | Scheduling, dependencies and retries |
| Quality checks | Automatic validation of the data |
| Observability | Freshness, anomalies and lineage |

- **How to select.** Consider the compatibility with the existing system, the operating cost and the support provided.
- **Example.** A team that already uses Python should prefer a Python-oriented orchestration tool.
- Select the tool from the business and technical requirements, not from its popularity.

:::note Correction
The speech-recognition text writes Prefect as "Prefix" and Dagster as "Daxter", and calls the Dagster use case "ETL and MLM". These are Prefect, Dagster and ML (machine learning). The sentence about choosing tools "by name" means the opposite: tools are not chosen by name.
:::

## Code you can run

All five blocks use only pure Python with pandas, and each runs on its own. Prefect and GitHub are not needed.

### Quality gates, quarantine and fail fast

First we run three gates and a reconciliation on a six-row table, to see quarantine. Then we repeat it with fail fast, to see the difference.

```python
import pandas as pd

source = pd.DataFrame({
    "order_id": [1, 2, 3, 4, 5, 6],
    "customer_id": [101, None, 103, 104, 105, 106],
    "age": [34, 29, -1, 36, 33, 36],
    "amount": [250, 90, 40, 310, 75, 130],
})
target = source.copy()
target.loc[5, "order_id"] = 5

def run(frame, source_rows, fail_fast):
    bad = pd.Series(False, index=frame.index)
    checks = [
        ("completeness", frame["customer_id"].isna()),
        ("validity", (frame["age"] < 0) | (frame["age"] > 120)),
        ("uniqueness", frame["order_id"].duplicated()),
    ]
    for name, mask in checks:
        print(f"{name:14s} bad rows: {int(mask.sum())}")
        bad |= mask
        if fail_fast and mask.any():
            print("fail fast: stop here, nothing reaches the consumer")
            return frame.iloc[0:0], frame[bad]
    print(f"{'reconciliation':14s} source {source_rows}, target {len(frame)}, match {source_rows == len(frame)}")
    return frame[~bad], frame[bad]

clean, quarantine = run(target, len(source), fail_fast=False)
print("clean rows:", len(clean), "quarantined rows:", len(quarantine))
print(quarantine[["order_id", "customer_id", "age"]].to_string(index=False))
print("--- same table with fail fast ---")
clean, quarantine = run(target, len(source), fail_fast=True)
print("clean rows:", len(clean), "quarantined rows:", len(quarantine))
```

**Reading the output.**

- Completeness, validity and uniqueness each find 1 bad row. These are rows 2, 3 and 5.
- Reconciliation matches: 6 rows came in and 6 are loaded. A matching count does not mean clean rows.
- With quarantine, 3 rows are clean and 3 are isolated. Nothing is silently dropped.
- With fail fast the run stops at the first bad gate, and 0 clean rows reach the consumer.
- A wrong value here would be a quarantine of 0 on this table, which means a check was not running.

**Line by line.**

- `bad |= mask` collects the union of all failing rows, so a row failing two checks is counted once.
- `frame["order_id"].duplicated()` marks the second and later copies, not the first. The first copy stays.
- `frame.iloc[0:0]` is an empty table with the same columns. It is what the consumer gets under fail fast.

### The observability dimensions in numbers

Next we compute freshness, volume, distribution, lineage and reliability on small data, each with an alert rule.

```python
import pandas as pd

expected_arrival = 8 * 60
actual_arrival = 10 * 60
print("freshness: late by", actual_arrival - expected_arrival, "minutes")

history = pd.Series([1000, 1020, 980, 1010, 990])
today = 620
low, high = history.mean() * 0.8, history.mean() * 1.2
print("volume: usual", history.mean(), "allowed", low, "to", high, "today", today,
      "->", "ALERT" if not low <= today <= high else "ok")

yesterday_age = pd.Series([34, 29, 41, 36, 33, 38, 31, 37, 35, 36])
today_age = pd.Series([100, 98, 101, 99, 100, 102, 97, 100, 99, 104])
shift = abs(today_age.mean() - yesterday_age.mean())
print("distribution: mean age", yesterday_age.mean(), "->", today_age.mean(),
      "shift", round(shift, 1), "->", "ALERT" if shift > 10 else "ok")

parents = {
    "revenue_report": ["clean_orders"],
    "clean_orders": ["raw_orders", "customer_table"],
    "raw_orders": ["shop_database"],
    "customer_table": ["crm_export"],
}
def upstream(name):
    found = []
    for p in parents.get(name, []):
        found += [p] + upstream(p)
    return found
print("lineage of revenue_report:", upstream("revenue_report"))

runs = [True] * 28 + [False] * 2
print("reliability:", sum(runs), "of", len(runs), "runs succeeded =", round(100 * sum(runs) / len(runs), 1), "%")
```

**Reading the output.**

- Freshness: the data is 120 minutes late. This is $600 - 480$.
- Volume: the usual count is 1000, so the allowed band is 800 to 1200. Today's 620 raises an alert.
- Distribution: the mean age goes from 35.0 to 100.0. The shift of 65.0 is far above the limit of 10.
- Lineage: the report depends on five upstream things, down to the shop database and the CRM export.
- Reliability: 28 of 30 runs succeeded, which is 93.3 per cent.

**Line by line.**

- `history.mean() * 0.8` and `* 1.2` build a plus or minus 20 per cent band. The width is a choice. A band too tight alerts every day.
- `upstream` calls itself for every parent. It walks the lineage graph from the report back to the sources.
- `[True] * 28 + [False] * 2` is a made-up run history, only to show the arithmetic.

### All eight checks, with faults you can inject

This longer block runs the eight checks of the lab on the 10-row toy table from the worked example. It prints one line per fault, so each number can be compared with the lab.

```python
import pandas as pd

BASE = pd.DataFrame({
    "order_id": range(1, 11),
    "customer_id": range(101, 111),
    "age": [34, 29, 41, 36, 33, 38, 31, 37, 35, 36],
    "amount": [250, 90, 40, 310, 75, 60, 180, 95, 220, 130],
})
ARRIVAL, DEADLINE = 460, 480
EXPECTED = {"order_id": "int", "customer_id": "int", "age": "int", "amount": "int"}
ORDER = ["schema", "freshness", "volume", "reconciliation",
         "completeness", "validity", "uniqueness", "distribution"]

def build(delay=0, src_missing=0, load_loss=0, age_text=False,
          nulls=False, neg_age=False, dup_key=False, drift=False):
    src = BASE.iloc[: 10 - src_missing].copy()
    t = src.iloc[: len(src) - load_loss].copy().reset_index(drop=True)
    t["customer_id"] = t["customer_id"].astype("float")
    if nulls:
        t.loc[t.index.isin([1, 4]), "customer_id"] = float("nan")
    if neg_age and len(t) > 2:
        t.loc[2, "age"] = -1
    if dup_key and len(t) > 9:
        t.loc[9, "order_id"] = 9
    if drift:
        t.loc[t.index.isin([7, 8, 9]), "age"] = 100
    types = dict(EXPECTED)
    if age_text:
        types["age"] = "str"
    return len(src), t, types, ARRIVAL + delay

def run(delay=0, fail_fast=False, **faults):
    n_src, t, types, arrival = build(delay=delay, **faults)
    age = t["age"]
    bad = (t["customer_id"].isna() | (age < 0) | (age > 120)
           | t["order_id"].duplicated())
    results = {
        "schema": types == EXPECTED,
        "freshness": arrival <= DEADLINE,
        "volume": 9 <= len(t) <= 11,
        "reconciliation": len(t) == n_src,
        "completeness": int(t["customer_id"].isna().sum()) == 0,
        "validity": int(((age < 0) | (age > 120)).sum()) == 0,
        "uniqueness": int(t["order_id"].duplicated().sum()) == 0,
        "distribution": abs(age.mean() - 35) <= 10,
    }
    out, stopped = {}, False
    for name in ORDER:
        if stopped:
            out[name] = "skipped"
            continue
        out[name] = "pass" if results[name] else "FAIL"
        if fail_fast and not results[name]:
            stopped = True
    quarantined = int(bad.sum())
    return out, len(t), quarantined, round(float(age.mean()), 1)

scenarios = {
    "clean": {},
    "late 120 min": {"delay": 120},
    "late 15 min": {"delay": 15},
    "source 1 short": {"src_missing": 1},
    "source 3 short": {"src_missing": 3},
    "load loses 1": {"load_loss": 1},
    "null ids": {"nulls": True},
    "negative age": {"neg_age": True},
    "duplicate key": {"dup_key": True},
    "age drift": {"drift": True},
    "age as text": {"age_text": True},
}
for name, f in scenarios.items():
    out, n, q, mean = run(**f)
    failed = [k for k, v in out.items() if v == "FAIL"]
    print(f"{name:16s} rows={n:2d} mean_age={mean:5.1f} quarantined={q} failed={failed or 'none'}")
out, n, q, mean = run(delay=120, nulls=True, drift=True, fail_fast=True)
print(out)
```

**Reading the output.**

- The clean table passes everything, with mean age 35.0.
- A delay of 15 minutes passes, because 475 is before 480. A delay of 120 minutes fails freshness only.
- **A source that sends 1 row fewer passes every check**: 9 rows, inside the band 9 to 11, and the source count is also 9. The loss is invisible to these checks. Only a comparison with an independent expectation would catch it.
- A source 3 rows short fails volume only, with 7 rows.
- A load that drops 1 row fails reconciliation only. Volume still passes at 9 rows.
- Null ids quarantine 2 rows. A negative age quarantines 1 row and moves the mean to 30.8, still inside 25 to 45, so distribution does not fire.
- Drift moves the mean to 54.2 and only distribution fails. Age as text fails only schema.
- With fail fast and a late arrival, the run stops at freshness and the null ids and drift are never reported. Fix one problem and the next one appears.

**Line by line.**

- `ORDER` puts the cheap checks first: schema, then freshness, then counts. Fail fast saves the most when the early checks are the cheap ones.
- `bad` is the quarantine mask. It joins null ids, out-of-range ages and repeated order ids.
- `build` truncates twice: first for the source, then for the load. That is how volume and reconciliation can disagree.

### Recording a run so that it can be reproduced

We store a manifest of code, data, environment, parameters and metadata for two runs, and look for what changed.

```python
import hashlib
import json
import sys
import pandas as pd

def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:10]

def transform(df):
    return df[df["age"] > 0]

def manifest(df, params, run_id, stamp):
    return {
        "code": digest("def transform(df):\n    return df[df['age'] > 0]"),
        "data": digest(df.to_csv(index=False)),
        "environment": f"python {sys.version_info.major}.{sys.version_info.minor}, pandas {pd.__version__}",
        "parameters": digest(json.dumps(params, sort_keys=True)),
        "metadata": {"run_id": run_id, "timestamp": stamp},
    }

last_month = pd.DataFrame({"age": [34, 29, 41, 36], "bought": [1, 0, 1, 1]})
this_month = pd.DataFrame({"age": [34, 29, 41, 36], "bought": [1, 0, 0, 0]})
params = {"threshold": 0.5, "features": ["age"]}

old = manifest(last_month, params, "run-0001", "2026-10-28")
new = manifest(this_month, params, "run-0002", "2026-11-28")
print(json.dumps(new, indent=2))
changed = [k for k in old if k != "metadata" and old[k] != new[k]]
print("what changed between the two runs:", changed or "nothing")
rerun = manifest(last_month, params, "run-0003", "2026-11-29")
same = all(rerun[k] == old[k] for k in old if k != "metadata")
print("re-running last month's inputs matches its manifest:", same)
```

**Reading the output.**

- Each of the five kinds of component has a fingerprint, a short hash.
- Only `data` differs between the two runs, so the drop is explained by the data, not by the code, the environment or the parameters.
- Re-running last month's inputs gives the same fingerprints: the run is reproducible.
- The hash values depend on the pandas version, so only compare them with each other, not with this text.

**Line by line.**

- `digest` shortens a SHA-256 hash to 10 characters. Equal hashes mean equal content.
- `json.dumps(params, sort_keys=True)` makes the hash independent of key order.
- The code fingerprint here hashes a fixed string that copies `transform`. A real pipeline hashes the source file or the Git commit.
- `run_id` and `timestamp` are metadata and are left out of the comparison, because they differ for every run.

### Governance in a few lines

Last, we classify columns, apply least privilege, keep only the needed columns, read a secret from the environment and apply retention.

```python
import os
import pandas as pd

orders = pd.DataFrame({
    "order_id": [1, 2, 3, 4],
    "email": ["a@example.com", "b@example.com", "c@example.com", "d@example.com"],
    "card_number": ["0000-1111", "0000-2222", "0000-3333", "0000-4444"],
    "amount": [250, 90, 40, 310],
    "created": pd.to_datetime(["2026-11-20", "2026-09-01", "2026-06-15", "2026-11-27"]),
})

classification = {"order_id": "internal", "email": "personal", "card_number": "financial",
                  "amount": "internal", "created": "internal"}
print({c: k for c, k in classification.items() if k != "internal"})

roles = {"analyst": ["order_id", "amount", "created"], "support": ["order_id", "email"]}
for role, cols in roles.items():
    print(role, "sees", cols)

needed = ["order_id", "amount", "created"]
pipeline_input = orders[needed]
print("pipeline receives", list(pipeline_input.columns), "- card_number never enters")

key = os.environ.get("WAREHOUSE_API_KEY", "missing")
print("key comes from the environment, not the code:", "set" if key != "missing" else "missing (a real run stops here)")

today = pd.Timestamp("2026-11-28")
keep = orders[orders["created"] >= today - pd.Timedelta(days=90)]
print("retention 90 days: kept", len(keep), "of", len(orders), "rows; deleted order_ids", list(orders.loc[~orders.index.isin(keep.index), "order_id"]))

audit = [{"who": "analyst", "what": "read", "columns": needed, "rows": len(keep)}]
print("audit record:", audit[0])
```

**Reading the output.**

- Two columns are sensitive: `email` is personal and `card_number` is financial.
- The analyst sees three columns and support sees two. Neither sees the card number.
- The pipeline input has no `card_number`, so it cannot leak from this pipeline.
- The key is read from the environment. Here it is missing, and a real run would stop.
- With a retention of 90 days, 1 of 4 rows is deleted.

**Line by line.**

- `os.environ.get` reads a secret that is set outside the code. Nothing sensitive is stored in the source.
- The 90 days are an example chosen for this site. A real retention period comes from policy.
- The `card_number` values are made up and are not real card numbers.

## Lab: eight data checks

The lab runs the same eight checks as the third code block. Its defaults reproduce the clean table: 10 of 10 rows, mean age 35.0, verdict PASS.

<BitsDataQualityLab />

**What each control does.**

- **Play, Step, Reset** run the checks one at a time, in the order of the table.
- **arrival delay** moves the arrival time later by up to 180 minutes. The data is due at 08:00 and arrives at 07:40.
- **source sends fewer rows** removes rows at the source, so the source itself is short.
- **load drops rows** removes rows after the source, so source and target disagree.
- **age arrives as text, null customer ids, negative age, repeated order id, age drift** inject one data fault each.
- **fail fast** stops at the first failing check and marks the rest as not run.

**Try it yourself.**

1. Set the arrival delay to 15 and then to 30. At 15 the data arrives at 475, which is before 480, and everything passes. At 30 it arrives at 490 and freshness fails. A fresh pipeline is a deadline question, not a feeling.
2. Set "source sends fewer rows" to 1: everything still passes with 9 rows and a mean age of 34.9. Set it to 3: volume fails with 7 rows. Return it to 0 and set "load drops rows" to 1: only reconciliation fails. Volume tolerates a small loss and reconciliation does not.
3. Tick "null customer ids" and see completeness fail with 2 quarantined and 8 clean rows. Now add a delay of 120 and tick "fail fast". Freshness fails first, the other six checks are not run, and the null ids are never reported. That is the price of fail fast: you learn about one problem at a time.

## Common mistakes

1. **Trusting a green deployment.** The code ran, so it feels finished. The data may still be late, short or drifted. Add the data checks beside the code tests.
2. **Checking only the final output.** One check at the end feels tidy. By then the bad record has already fed the report. Validate at every stage.
3. **Treating a passing volume check as proof that nothing was lost.** The count is inside the band, so it feels safe. A loss of one row stays hidden. Reconcile source against target as well.
4. **Hard-coding secrets in the source.** It is the quickest way to make the code run. The key then lives in every copy of the repository. Use a secret manager or the environment.
5. **Choosing a tool because it is popular.** Everyone mentions it, so it feels safe. It may not fit your language, cost or support needs. Choose by category and by requirement.

## Practice questions

:::note Added for this site
The meeting had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Why can the results change when the code has not changed?</summary>

- Because the input data changed.
- Data science pipelines read data that keeps changing.
- The same code on new data gives new results, so DataOps manages the code and the data together.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Name the five dimensions of observability.</summary>

Freshness, volume, distribution, lineage and reliability.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A pipeline loses 1 row out of 10 on load. Which check catches it, and which does not?</summary>

Reconciliation catches it, because the target has 9 rows and the source has 10. Volume does not, because a band of 9 to 11 accepts 9 rows.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Explain fail fast and quarantine, and say when you would choose each.</summary>

- Fail fast stops the pipeline at the first failed check, so bad data never reaches consumers.
- Use it when any bad record makes the whole output wrong.
- Quarantine isolates only the bad records and lets the clean ones continue.
- Use it when the clean rows are still useful and the bad rows can be investigated later.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A model had 95 per cent accuracy last month and 80 per cent now. What should you compare?</summary>

- Compare the two run manifests: code, data, environment, parameters and metadata.
- The component whose fingerprint differs points to the cause.
- In the code block only the data differed.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> An e-commerce analytics pipeline needs order totals. Which governance ideas apply to the card numbers?</summary>

- Minimal data: the pipeline should not receive the card numbers at all.
- Classification marks them as financial.
- Least privilege keeps them from analysts.
- Encryption at rest and in transit protects them wherever they are held, and a retention policy deletes them after their allowed period.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> The canonical architecture and the functional architecture both show the same data flow. What does the second add, and why does the first fall short?</summary>

- The functional architecture adds orchestration, monitoring, testing, automated deployment and environment management, with platform components such as version control, metadata, permissions, a secret store and metrics.
- The canonical architecture shows only how data is processed.
- It has no automated testing, no environment management and no deployment controls.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> A team already writes everything in Python and has a small budget. How should they choose an orchestration tool?</summary>

- Choose by category and requirement, not by name.
- Compatibility with the existing system favours a Python-oriented orchestrator.
- They should also compare the operating cost and the support provided.
- Popularity alone is not a reason.

</details>

## Go deeper

- The definitions of DataOps by Gartner and by DataKitchen are given as taught in this course. The original sources were not opened for this chapter.
- Airflow, Prefect, Dagster and DataKitchen are described as taught. Their documentation was not opened for this chapter, so no versions, prices or feature lists are given.
- Code was run on 28 November 2026 with Python 3.12.4, pandas 3.1.1 and NumPy 2.5.5. The numbers in the prose come from those runs.
- Earlier chapter on the same topic: [DataOps: an introduction](/docs/bits/api-driven-cloud-architecture/session-4/dataops-introduction).

## Check yourself

- I can explain why the same code gives different results when the data changes.
- I can list the four challenges, the four activities, the five principles and the six life cycle stages.
- I can draw the canonical and the functional architecture and say what the second adds.
- I can write quality gates with quarantine and fail fast.
- I can name the five observability dimensions and give one alert rule for each of three of them.
- I can list what to record to reproduce a run, and what to apply for governance.
- I can choose a tool by category and requirement.

## Where to go next

- Next: [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration), the tool that runs these pipelines in order, with retries and monitoring.
- Related: [DevOps and CI/CD](/docs/bits/api-driven-cloud-architecture/session-3/devops-and-ci-cd), the habits that DataOps borrows.
