---
id: bits-api-s4-dataops-introduction
title: "DataOps: An Introduction"
sidebar_label: "6 · DataOps introduction"
sidebar_position: 6
slug: /bits/api-driven-cloud-architecture/session-4/dataops-introduction
description: "What DataOps is, why correct code is not enough for data, how it differs from DevOps, its phases, principles, six-stage life cycle and team roles, with small pandas demos of quality checks, incremental processing and data exploration."
tags: [bits, api, dataops, data-pipelines, data-quality, devops]
---

> **Source:** BITS S1-26_AIMLCZG549, class recording at the start of the next session on DataOps.

:::note Source and status
This chapter is built from the class recording only. No slides exist for this part, so the chapter has no slide figures. The diagrams are drawn for this site and marked as such. The definitions attributed to Gartner and to DataKitchen are as taught in the course: the original publications were not opened.
:::

**In one line.** DataOps takes the habits that make software delivery reliable (automation, testing, monitoring, teamwork) and applies them to data, because working code on bad data still gives wrong answers.

:::tip Before you start
- You should know what DevOps and CI/CD are: [DevOps and CI/CD](/docs/bits/api-driven-cloud-architecture/session-3/devops-and-ci-cd).
- You should know the nine-stage analytics life cycle, whose early stages a data pipeline automates: [Analytics life cycle and case study](/docs/bits/api-driven-cloud-architecture/session-4/analytics-life-cycle-and-case-study).
- Reading time about 25 minutes, plus 5 minutes to run the demos.
- After this chapter you can explain why DataOps exists, list its four phases, five principles and six life-cycle stages, name who is in the team, and run a small pipeline that rejects bad records and reprocesses only what changed.
:::

## In 30 seconds

Picture a small shop that wants its yesterday's sales on a dashboard every morning. Someone has to collect the files from the website, the app and the store, clean them, add them up and publish the figure. Done by hand, that person is late on busy days and makes typing mistakes. DataOps is the habit of writing that routine as an automated pipeline, with checks along the way and an alarm when something breaks, so that the dashboard is right before the manager opens it. Think of it as a factory line for data with a quality inspector at every station.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| DataOps | Data operations: an approach to manage data pipelines with automation, collaboration, continuous testing and monitoring | The shop's nightly sales pipeline |
| Data pipeline | A chain of steps that moves data from sources to a result | Collect, clean, add up, publish |
| Ingestion | Bringing data from external sources into the system | Reading the day's sales files |
| Data quality check | A rule that decides whether a record is acceptable | Reject an age below zero |
| Reproducibility | Getting the same output again from the same code, data version, packages, configuration and infrastructure | Re-running last week's report |
| Version control | A system that records every change to code, configuration and schemas | Git |
| Incremental processing | Processing only the data that changed since the last run | 2 GB of 100 GB |
| Descriptive, diagnostic, predictive, prescriptive | The four kinds of analytics: what happened, why, what may happen, what to do | Sales fell 20%, product out of stock, next month's sales, raise stock |

## The big picture

This diagram was drawn for this site. It shows the idea in one picture: a DevOps line guards the code, and DataOps adds guards for the data.

```mermaid
flowchart LR
  subgraph DevOps["DevOps: reliable software delivery"]
    C1["Write code"] --> C2["Test"] --> C3["Deploy"]
  end
  subgraph DataOps["DataOps: reliable data delivery and processing"]
    D1["Ingest"] --> D2["Transform"] --> D3["Process"] --> D4["Analyse"]
    Q["Quality checks, monitoring, alerts"] -.-> D1
    Q -.-> D2
    Q -.-> D3
    Q -.-> D4
  end
  C3 -.->|"same habits applied to data"| D1
```

## What the next chapters of this topic cover

The topics announced for this part of the course are:

- why DataOps is needed and how it works;
- data pipelines and automation;
- quality monitoring and governance;
- cloud-native data pipelines;
- Prefect (a workflow tool for pipelines), REST APIs, and CI/CD deployment with automation pipelines.

This chapter covers the first of these, the introduction. The others are only named here, as announced.

## What is DataOps

- DataOps stands for data operations. Ops is operation.
- DataOps is an approach to manage data pipelines. It combines automation, collaboration, and continuous testing and monitoring.

## Why DataOps is needed

- Consider an organisation that needs to collect customer information from multiple sources.
- Before that information goes to the analyst for analysis, the company has to collect it, clean it, transform it, validate it and store it.
- Without DataOps, these steps have to be performed manually. That may cause delays and there may be errors.
- That is where the need for DataOps came: most of this work is automated and continuously monitored.
- So DataOps makes data delivery faster, more reliable and easier to manage.

```mermaid
flowchart LR
  S["Several sources"] --> A["Collect"] --> B["Clean"] --> T["Transform"] --> V["Validate"] --> R["Store"] --> N["Analyst"]
  M["Without DataOps: every arrow is manual<br/>so delays and errors"] -.-> A
  O["With DataOps: automated and<br/>continuously monitored"] -.-> A
```

## Worked example, step by step

Two small sums show why automation and incremental work matter. The numbers are made up for this site, except 100 GB and 2 GB, which come from the course.

1. **A manual routine.** Suppose cleaning and loading one file by hand takes 20 minutes, and the shop has 3 sources. That is $3 \times 20 = 60$ minutes of someone's morning, every morning, and each of the 3 hand-made steps can contain a typing mistake.
2. **An automated routine.** The same 3 steps run on a schedule. The person's cost is zero minutes on a normal day, and the pipeline sends an alert on a bad day.
3. **Reprocessing everything.** A data set of 100 GB has only 2 GB that changed since yesterday. Reading all of it costs 100 GB of work.
4. **Processing only the change.** Reading only the changed part costs 2 GB. The fraction of work is

$$
\frac{2}{100} = 0.02 = 2\%
$$

   In words: process 2 per cent of the data and you save 98 per cent of the work. The demo below prints these exact numbers.

## DevOps recap, and why it is not enough for data

- As everyone knows, DevOps combines software development with operations.
- It uses automation and CI/CD so that software can be released quickly and reliably.
- In conventional DevOps, we first write the code, then test it, and then deploy it.
- Data science is more complicated, because even the code can change and even the data can change.
- **House price example.** Suppose we build a machine learning model that predicts house prices. Your Python code may be correct. But problems can still arise because:
  - the data contains missing values;
  - the data format changes;
  - some records are duplicated;
  - the house prices change over time.
- So even if the deployment is successful, that does not guarantee that the data or the model is correct.
- That is where DataOps adapts DevOps ideas to handle these data-related challenges.

## DevOps versus DataOps

| | DevOps | DataOps |
| --- | --- | --- |
| Focus | Reliable software delivery | Reliable data delivery and reliable processing of data |
| What can change | The code | The code and the data |
| What a green deployment proves | The software was shipped | Nothing about the data |

:::note Added for this site
The table sums up the stated contrast in one place. The row "what a green deployment proves" is our reading of the house price example.
:::

## Why adapting DevOps to data science is hard: four challenges

When DevOps is adapted to data science there are challenges.

1. **Data science is exploratory.**
   - Traditional software development has defined requirements.
   - Data science involves experimentation. A data scientist tries different features, algorithms or pre-processing techniques before finding a meaningful solution.
2. **Data collection is dynamic.**
   - The data can be modified, added or removed.
   - A company may collect sales information from a website, a mobile application and a physical store. If a data format changes, the pipeline fails.
3. **Data cleansing is required.**
   - Real-world data has missing values, duplicate data, incorrect formats and inconsistent entries.
   - For example, a person's age is entered as a negative number, or some values are missing. These have to be handled before analysis.
4. **Data exploration has three types of analysis.**
   - **Univariate** means studying one variable. Example: studying the customers by their age.
   - **Bivariate** means studying two variables. Example: age and income.
   - **Multivariate** means three or more variables. Example: age, income and spending.

A fifth item completes the list:

5. **Reproducibility is difficult.**
   - A data pipeline depends on the code, the data version, the packages, the configuration and the infrastructure.
   - If any of these changes, the output also changes.
   - So data science needs additional controls beyond ordinary software development, because the inputs and experiments are continuously changing.

:::note Correction
Data exploration and reproducibility are counted as the third and fourth challenges in the course, but five items are explained. This chapter lists all five and numbers them 1 to 5, so that none is lost.
:::

## Data pipelines in phases

DataOps is a way to streamline, manage and automate the data flow. It has different phases.

1. **Data ingestion.** We bring the data from external sources into the system.
2. **Data transformation.** The ingested data changes structure or format, for example when we convert data into a standardised format.
3. **Data processing.** We do calculations such as filtering, joining or aggregation.
4. **Data analysis.** Once the processing is done, we extract patterns, get useful insight, or finally get a prediction.

```mermaid
flowchart LR
  I["1 Ingestion:<br/>bring data in"] --> T["2 Transformation:<br/>standard format"] --> P["3 Processing:<br/>filter, join, aggregate"] --> A["4 Analysis:<br/>patterns, insight, prediction"]
  M["DataOps automates and monitors every phase"] -.-> I
  M -.-> A
```

- DataOps automates this and also monitors it, so the organisation spends less time managing the infrastructure manually.
- **Retail example.** A retail company wants to automatically collect the previous day's transactions every morning, clean them, calculate the revenue and update the dashboard. That is an example of where DataOps is used.

## The five operating principles

1. **Collaboration.**
   - The engineers, the data producers and the analysts work together and share responsibility and ownership.
   - If a data set is incorrect, the teams collaborate to find the problem, rather than blaming one another.
2. **Automation.** Repetitive tasks such as data collection, validation, pipeline execution and monitoring have to be automated.
3. **Quality built in.** Data quality has to be checked throughout the pipeline, not just at the end. If some records are negative, those records have to be rejected.
4. **Fast feedback.**
   - Errors should be detected and reported quickly. For example, if a pipeline is scheduled at 3 a.m. and fails outright, the responsible engineer should receive an alert.
   - Anomalies have to be surfaced too.
5. **Continuous improvement.** The teams should study the failures, check the performance metrics and check the bottlenecks, to improve the pipeline.

So the operating principles are collaboration, automation, quality, feedback and improvement.

## The six-stage life cycle

The DataOps life cycle has 6 stages. The stage names below are the ones taught, in order, mapped to the usual names of the stages.

| Order | Stage as taught | Usual name | What happens |
| --- | --- | --- | --- |
| 1 | Plan | Plan | Identify the business problem, the expected data and the success criteria |
| 2 | Develop | Develop | Write the data transformations, the validation logic and the automated tests |
| 3 | Integrate | Integrate | Code, configuration and schemas are version controlled so changes can be tracked |
| 4 | Release | Release | Deploy the pipeline into a more controlled environment |
| 5 | Scheduled jobs run, performance monitored, failures answered | Operate | The jobs execute at their scheduled time, and the team monitors performance and responds to failures |
| 6 | Analyse incidents and metrics, make the pipeline more efficient | Improve | Based on the monitoring, study incidents and metrics and make the pipeline more efficient |

```mermaid
flowchart LR
  P["Plan"] --> D["Develop"] --> I["Integrate"] --> R["Release"] --> O["Operate"] --> M["Improve"]
  M -->|"new requirements, changed data"| P
```

- **Daily sales report example.** A company wants a daily sales report, and the report has to be ready before 8 a.m. That is the plan: they identify the business problem, the expected data and the success criteria.
- In the integrate stage we need version control, for example Git, so that if there is any change in code, configuration or schemas it can be easily tracked.
- The life cycle is a continuous process. Data systems also have to adapt: there are new requirements, and in data science the data keeps changing. So the cycle turns again.

:::note Added for this site
Only the first four stages are named in the course (plan, develop, integrate, release) and the last two are described by what happens. The names "operate" and "improve" are the usual labels, added to make six stages.
:::

## DataOps is a team sport

It requires multiple roles.

| Role | What they do |
| --- | --- |
| Data producers | Generate the data and explain its meaning |
| Data engineers | Build the ingestion and transformation pipelines |
| Data scientists | Develop the experiments and the ML models |
| Analytics engineers | Prepare trusted, tested analytical data sets |
| DevOps or platform engineers | Manage the infrastructure, meaning the automation infrastructure |
| Security teams | Protect the data and enforce policies |

- **Bank fraud example.** To build a fraud detection system for a bank, the data engineers collect the transaction data, the data scientists build the fraud detection model, the platform teams deploy it, and the security teams protect the customer information.
- No single team manages the entire system effectively. It is a combination of several roles: a team sport.

## Definitions

- **Gartner.** DataOps is a collaborative data management practice that improves communication, integration and automation of data flows. We should think of DataOps as a more disciplined engineering practice applied to the complete data cycle.
- **DataKitchen.** DataOps is the combination of agile, plus lean thinking, plus data analytics, plus DevOps. Each component contributes something different.

```mermaid
flowchart TB
  A["Agile"] --> X["DataOps<br/>(DataKitchen)"]
  L["Lean thinking"] --> X
  D["DevOps"] --> X
  N["Data analytics"] --> X
```

### Agile

- Agile works in smaller iterations. It incorporates feedback into each small iteration and it prioritises business value.
- Instead of building something over six months, we deliver one functionality first and then improve it regularly: short sprints, small iterations.

### Lean thinking

- Lean thinking focuses on reducing waste: delays, unnecessary work and bottlenecks.
- **Example.** Suppose a data set is 100 GB, and only 2 GB of it has changed. We should not process the 100 GB again. We should process only the changed part, and only that much data.

### DevOps

- DevOps again means automation: continuous integration and deployment practices, and monitoring.
- It allows organisations to deliver products continuously.

### Data analytics

- Data analytics means converting data into useful knowledge. There are four types:

| Type | Question | Example |
| --- | --- | --- |
| Descriptive | What has happened? | Sales has decreased by 20% |
| Diagnostic | Why did it happen? | A product was out of stock |
| Predictive | What might happen? | What the next month's sales will be, and how much they will increase |
| Prescriptive | What should we do? | Increase the inventory for that product |

DataKitchen's definition is the combination of all of these.

## Code you can run

All demos use pandas and the Python standard library, run offline, and use invented data. They were run with Python 3.12, pandas 3.1.1 and NumPy 2.5.5 on 26 November 2026.

### Quality built in: a small pipeline that rejects bad records

The first demo is a small pipeline with the four phases of ingestion, transformation, processing and analysis. A quality check sits between transformation and processing and rejects negative ages, missing amounts, duplicate orders and unreadable dates, as the principle "quality built in" asks. The sample data is invented and deliberately dirty, so the rejection rate is high on purpose.

```python
import io
import pandas as pd

raw_csv = """order_id,customer_age,amount,store,order_date
1,34,120.0,north,2026-03-01
2,-5,80.0,north,2026-03-01
3,41,,south,2026-03-01
4,29,200.0,south,2026-03-01
4,29,200.0,south,2026-03-01
5,52,60.0,north,2026-03-01
6,23,150.0,south,01/03/2026
"""

def ingest(text):
    return pd.read_csv(io.StringIO(text))

def transform(df):
    out = df.copy()
    out["order_date"] = pd.to_datetime(out["order_date"], format="%Y-%m-%d", errors="coerce")
    return out

def quality_checks(df):
    rules = {
        "negative age": df["customer_age"] < 0,
        "missing amount": df["amount"].isna(),
        "duplicate order": df.duplicated("order_id", keep="first"),
        "bad date": df["order_date"].isna(),
    }
    bad = pd.Series(False, index=df.index)
    for name, mask in rules.items():
        print("  check %-16s rejected %d" % (name, int(mask.sum())))
        bad |= mask
    return df[~bad], df[bad]

def process(df):
    return df.groupby("store")["amount"].sum()

def analyse(revenue):
    return {"total": float(revenue.sum()), "best_store": revenue.idxmax()}

raw = ingest(raw_csv)
print("ingested rows:", len(raw))
good, rejected = quality_checks(transform(raw))
print("accepted:", len(good), "rejected:", len(rejected))
print("rejected ids:", rejected["order_id"].tolist())
print(process(good).to_string())
print(analyse(process(good)))
rate = len(rejected) / len(raw)
print("rejection rate: %.1f%%" % (100 * rate))
if rate > 0.25:
    print("ALERT: more than 25% rejected, notify the on-call engineer")
```

Output:

```text
ingested rows: 7
  check negative age     rejected 1
  check missing amount   rejected 1
  check duplicate order  rejected 1
  check bad date         rejected 1
accepted: 3 rejected: 4
rejected ids: [2, 3, 4, 6]
store
north    180.0
south    200.0
{'total': 380.0, 'best_store': 'south'}
rejection rate: 57.1%
ALERT: more than 25% rejected, notify the on-call engineer
```

**Reading the output**

- 7 rows came in. Each rule rejected one row: id 2 has an age of -5, id 3 has no amount, the second copy of id 4 is a duplicate (the first copy is kept), and id 6 has a date in a different format that the parser could not read.
- That leaves 3 accepted rows, ids 1, 4 and 5. Revenue is then north 180.0 (120 + 60) and south 200.0, total 380.0, best store south.
- The rejection rate is 57.1%, above the 25% limit, so the alert fires. A wrong result would be an accepted row with age -5: that would mean the check came after the processing instead of before it.

**Line by line**

- `errors="coerce"` turns a date that does not match the format into an empty value, so the `bad date` rule can find it.
- `df.duplicated("order_id", keep="first")` marks every copy after the first, so exactly one copy survives.
- `bad |= mask` collects all rules into one yes/no per row, while each rule still prints its own count, which is the information an engineer needs when the alert arrives.
- The 25% limit is our choice for the demo. A real pipeline would choose it from past behaviour.

### Lean thinking: process only what changed

The second demo stores a fingerprint (a hash, a short code that changes when the content changes) of each of 100 partitions. A run reprocesses only partitions whose fingerprint differs from the stored one. Each partition stands for 1 GB, an assumption made for this site to match the course example of 100 GB and 2 GB.

```python
import hashlib
import json

partitions = 100
data = {"day-%03d" % i: ["row-%d-%d" % (i, r) for r in range(5)] for i in range(partitions)}

def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()

def run(data, state):
    changed = [name for name, rows in data.items() if state.get(name) != fingerprint(rows)]
    for name in changed:
        state[name] = fingerprint(data[name])
    return changed

state = {}
first = run(data, state)
print("run 1 processed %d of %d partitions" % (len(first), partitions))

second = run(data, state)
print("run 2 processed %d of %d partitions (nothing changed)" % (len(second), partitions))

data["day-017"].append("late-row")
data["day-064"][0] = "corrected-row"
third = run(data, state)
print("run 3 processed %d of %d partitions: %s" % (len(third), partitions, third))

size_gb = 100
changed_gb = size_gb * len(third) / partitions
print("data set %d GB, changed %.0f GB, full reprocess reads %d GB, incremental reads %.0f GB"
      % (size_gb, changed_gb, size_gb, changed_gb))
print("fraction processed: %d/%d = %.0f%%" % (len(third), partitions, 100 * len(third) / partitions))
print("work saved: %.0f%%" % (100 - 100 * len(third) / partitions))
```

Output:

```text
run 1 processed 100 of 100 partitions
run 2 processed 0 of 100 partitions (nothing changed)
run 3 processed 2 of 100 partitions: ['day-017', 'day-064']
data set 100 GB, changed 2 GB, full reprocess reads 100 GB, incremental reads 2 GB
fraction processed: 2/100 = 2%
work saved: 98%
```

**Reading the output**

- The first run has no stored fingerprints, so all 100 partitions are processed.
- The second run processes 0, because nothing changed.
- After 2 partitions were edited (`day-017` got a late row and `day-064` had a row corrected), the third run processes exactly those 2. That is 2/100 = 2% of the work, a saving of 98%, which is 2 GB read instead of 100 GB.

**Line by line**

- `state.get(name) != fingerprint(rows)` is true both for a partition never seen (missing key) and for one that changed.
- `json.dumps(rows)` turns the rows into a stable text, so the same content always gives the same hash.
- `state` plays the role of the pipeline's memory. If it is lost, the next run falls back to processing everything, which is slow but safe.

:::warning What this demo does not show
The "GB" figures follow from the assumption of 1 GB per partition. Real partitions differ in size, and real pipelines store fingerprints in a database or use the storage system's own change tracking. A hash comparison also still has to read each partition to hash it, so a real system tracks changes by file modification time or a change log.
:::

### Data exploration: univariate, bivariate and multivariate

The third demo builds 500 invented customers and studies them with one, two and then three variables.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(11)
n = 500
age = rng.integers(18, 70, n)
income = (20000 + 900 * age + rng.normal(0, 8000, n)).round()
city = rng.choice(["Pune", "Delhi", "Chennai"], n)
spending = (0.25 * income + 2000 * (city == "Delhi") + rng.normal(0, 3000, n)).round()
df = pd.DataFrame({"age": age, "income": income, "city": city, "spending": spending})

print("univariate: age")
print(df["age"].describe().round(1).to_string())
print("univariate: city counts")
print(df["city"].value_counts().to_string())

print("bivariate: age and income")
print("  correlation %.3f" % df["age"].corr(df["income"]))
df["age_band"] = pd.cut(df["age"], [17, 30, 45, 70], labels=["18-30", "31-45", "46-70"])
print(df.groupby("age_band", observed=True)["income"].mean().round(0).to_string())

print("multivariate: age, income and spending")
print(df[["age", "income", "spending"]].corr().round(3).to_string())
table = df.pivot_table(index="age_band", columns="city", values="spending", aggfunc="mean", observed=True)
print(table.round(0).to_string())
```

Output:

```text
univariate: age
count    500.0
mean      43.3
std       15.4
min       18.0
25%       29.0
50%       43.0
75%       57.0
max       69.0
univariate: city counts
city
Delhi      181
Chennai    165
Pune       154
bivariate: age and income
  correlation 0.865
age_band
18-30    41548.0
31-45    54670.0
46-70    72225.0
multivariate: age, income and spending
            age  income  spending
age       1.000   0.865     0.673
income    0.865   1.000     0.788
spending  0.673   0.788     1.000
city      Chennai    Delhi     Pune
age_band                           
18-30     10370.0  12309.0  10529.0
31-45     13665.0  14992.0  14526.0
46-70     17718.0  19999.0  17984.0
```

**Reading the output**

- Univariate: age alone has a mean of 43.3, a median of 43 and a range of 18 to 69. The city counts are Delhi 181, Chennai 165 and Pune 154.
- Bivariate: age and income have a correlation of 0.865, and the mean income climbs by age band from 41548 to 54670 to 72225.
- Multivariate: with age, income and spending together, the correlation table shows spending is tied more to income (0.788) than to age (0.673). Splitting spending by age band and city shows that Delhi is highest in every band.
- The strong correlations are baked into how the invented data was generated, so they show how to read the tables, not a fact about customers.

**Line by line**

- `describe()` is the quickest univariate summary of one number column.
- `pd.cut` turns age into three bands so that a number can be compared by group.
- `df[[...]].corr()` is a multivariate view: every pair at once.
- `pivot_table(..., observed=True)` lays out the third variable, city, across the columns.

## Common mistakes

1. **Believing a green deployment means correct data.** The code ran, so it feels finished. The data can still have missing values, duplicates and a changed format. Add data checks next to the code tests.
2. **Checking quality only at the end.** One final check feels tidy. By then a bad record has already been counted in the revenue. Check at every phase and reject early.
3. **Reprocessing everything every night.** It is simple to write. At 100 GB with 2 GB changed it wastes 98% of the work. Process the changed partitions.
4. **Silent failure.** A 3 a.m. job that fails and tells nobody feels harmless until the morning report is missing. Send an alert to the responsible engineer and surface anomalies.
5. **Treating DataOps as one person's job.** A single data engineer cannot own sources, models, deployment and security. It is a team sport, and the roles need to talk.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Why is correct code not enough for a house price model?</summary>

The data can have missing values, a changed format, duplicated records, or prices that drift over time. A successful deployment does not guarantee that the data or the model is correct.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> List the four phases of a DataOps data flow.</summary>

Ingestion, transformation, processing, analysis.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A pipeline scheduled for 3 a.m. fails. Which operating principle says what should happen, and what?</summary>

Fast feedback. The error should be detected and reported quickly, so the responsible engineer receives an alert, and anomalies should be surfaced.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A 100 GB data set has 2 GB changed. How much work does incremental processing save, and which DataKitchen component is this?</summary>

It processes $2/100 = 2\%$ of the data and saves 98%. It is lean thinking: reduce waste, delays and unnecessary work.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Sales fell 20%. Give one question for each of the four kinds of analytics that a team would ask next.</summary>

Descriptive: by how much, where and when did it fall (a 20% decrease). Diagnostic: why, for example a product was out of stock. Predictive: what will next month's sales be. Prescriptive: what to do, for example raise the stock of that product.

</details>

## Go deeper

- The definitions of DataOps by Gartner and by DataKitchen are given as taught in the course. The original sources were not opened for this chapter.
- Code versions: Python 3.12, pandas 3.1.1, NumPy 2.5.5, run on 26 November 2026.
- Background on the DevOps habits that DataOps borrows: [DevOps and CI/CD](/docs/bits/api-driven-cloud-architecture/session-3/devops-and-ci-cd).

## Check yourself

- I can explain DataOps and why manual data steps cause delays and errors.
- I can give three ways correct code still produces wrong results on bad data.
- I can contrast DevOps and DataOps in one sentence each.
- I can list the five challenges, the four phases, the five principles and the six stages.
- I can name the roles in a DataOps team and what each does in the bank fraud example.
- I can write a pipeline step that rejects a bad record and a run that reprocesses only changed partitions.

## Where to go next

- Next: the following chapters of this course go deeper into the topics announced above (pipelines, automation, quality monitoring and governance, cloud-native pipelines, Prefect, REST APIs, CI/CD deployment).
- Related: [Analytics life cycle and case study](/docs/bits/api-driven-cloud-architecture/session-4/analytics-life-cycle-and-case-study), the nine stages whose early steps a DataOps pipeline automates.
