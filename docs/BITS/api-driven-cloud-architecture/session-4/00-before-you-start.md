---
id: bits-api-s4-prereqs
title: "Before you start: tables, units, averages, classification scores and pipelines"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/api-driven-cloud-architecture/session-4/before-you-start
description: "Plain-language background on rows and columns, data sizes and rates, averages, percentages, labels and classification scores, ETL pipelines and a DevOps refresher, so session 4 on big data and data science holds no surprises."
tags: [bits, prerequisites, data-science]
---

**In one line.** This page explains, in simple words and with small numbers, the ideas that session 4 takes for granted: how data is laid out in tables, how sizes and rates multiply, what an average hides, how a yes/no prediction is scored, and what a pipeline is.

:::tip Before you start
- Reading time: about 25 minutes. Sessions 1 to 3 help, but the refreshers below are enough.
- After this page you can turn a rate per second into a total per day, compute an average and a percentage by hand, and score a yes/no prediction with accuracy, precision and recall.
- After this page you can say what an ETL pipeline moves, and why "the code is correct" does not mean "the result is correct" for data.
:::

:::note Added for this site
The background on this page is added to support the session. It is not class material, and the session chapters do not repeat it.
:::

## What the session builds on

Session 3 ended with how software reaches users automatically. Session 4 turns to the thing the software handles: data in very large amounts, and the practice of getting knowledge out of it.

```mermaid
flowchart LR
  T["Rows, columns<br/>and schemas"] --> BD["Big data<br/>and the five Vs"]
  U["Sizes and rates<br/>per second to per day"] --> BD
  AV["Averages and<br/>percentages"] --> DS["Data science<br/>and AI"]
  LB["Labels and<br/>yes/no prediction"] --> DS
  SC["Accuracy, precision,<br/>recall, F1"] --> ME["Methodologies and<br/>life cycle"]
  ETL["ETL pipeline"] --> PR["Data science<br/>in practice"]
  DV["DevOps and<br/>version control"] --> DO["DataOps"]
  PR --> DO
  ME --> DO
```

| Prerequisite | One line | Where it is taught |
| --- | --- | --- |
| Rows, columns, schema | A table where every row is one record and every column is one field | General background |
| Sizes and rates | A rate per second times 86,400 gives a total per day | General background |
| Average and percentage | Add up and divide by the count; part divided by whole times 100 | General background |
| Labels and classification | Teach a program from examples that already have the right answer (0 or 1) | General background |
| Accuracy, precision, recall, F1 | Four ways to score a yes/no prediction | General background |
| ETL pipeline | Extract from a source, transform, load into a store | General background |
| DevOps and version control | Automate build, test and release; track every change | [DevOps and CI/CD](/docs/bits/api-driven-cloud-architecture/session-3/devops-and-ci-cd), [GitOps](/docs/bits/api-driven-cloud-architecture/session-3/gitops) |
| API and JSON | A door between programs, and a way to write a record as named fields | [API basics](/docs/bits/api-driven-cloud-architecture/session-1/api-basics) |

## The ideas, one at a time

### 1. Rows, columns and a schema

A table has rows and columns. Each row is one record (one customer, one transaction). Each column is one field (age, amount, city).

| customer_id | age | city | amount |
| --- | --- | --- | --- |
| 101 | 34 | Pune | 2500 |
| 102 | 29 | Delhi | 800 |
| 103 | 41 | Pune | 1200 |

The schema is the agreement on which columns exist and what type each one holds: `age` is a whole number, `city` is text, `amount` is a number. Data that fits a fixed schema is called structured. Data written as named fields without a fixed table, such as JSON or XML, is semi-structured. Photos, audio, video and free text have no table at all and are called unstructured.

### 2. Sizes and rates

Storage sizes step up by a factor of 1,000: a kilobyte (KB), a megabyte (MB), a gigabyte (GB), a terabyte (TB), then a petabyte (PB). One PB is 1,000 TB.

Rates multiply into totals. A day has $24 \times 60 \times 60 = 86\,400$ seconds. A sensor that sends one reading each second sends 86,400 readings a day.

$$
\text{readings per day} = \text{sensors} \times \text{readings per second} \times 86\,400
$$

In words: multiply how many sources you have by how often each one reports by the seconds in a day. For 10 sensors that is $10 \times 1 \times 86\,400 = 864\,000$ readings. The same factory with 10,000 sensors produces a thousand times more.

### 3. Averages and percentages

The average (mean) is the total divided by the count. Readings of $40, 50, 60$ give $(40 + 50 + 60)/3 = 50$.

A percentage is a part over the whole, times 100. If 20 of 80 records are duplicates, the share is $20/80 \times 100 = 25\%$.

An average compresses many numbers into one. That is the point of the hourly average of a pollution sensor that reads every second: 3,600 readings become one number. It is also the danger. A single spike of 500 among 3,599 readings of 50 moves the hourly average by only $(500 - 50)/3600 = 0.125$, so a spike can vanish. Keep the maximum too when spikes matter.

### 4. Labels and classification

A label is the right answer attached to an example. In a classification task the label is a category. With two categories (yes or no, fraud or legitimate, survived or not) we call it binary classification and usually encode it as 0 and 1. The number is only a code, not an amount.

A model learns from examples that carry labels, then predicts the label of a new record. The honest test is on records the model never saw during learning: keep some records aside as a test set.

### 5. Scoring a yes/no prediction

Take 100 transactions where the model says "fraud" or "not fraud". Compare with the truth.

| | Truth: fraud | Truth: not fraud |
| --- | --- | --- |
| Predicted fraud | 8 (true positive) | 2 (false positive) |
| Predicted not fraud | 4 (false negative) | 86 (true negative) |

$$
\text{accuracy} = \frac{8 + 86}{100} = 0.94,\qquad
\text{precision} = \frac{8}{8 + 2} = 0.80,\qquad
\text{recall} = \frac{8}{8 + 4} = 0.667
$$

$$
F_1 = \frac{2 \times 0.80 \times 0.667}{0.80 + 0.667} = 0.727
$$

In words: accuracy is the share of all answers that are right. Precision asks, of the ones I flagged, how many were truly fraud. Recall asks, of all the real fraud, how many did I catch. The $F_1$ score blends precision and recall into one number.

Notice that 94 percent accuracy sounds excellent while a third of the real fraud (4 of 12) slipped through. When the thing you look for is rare, accuracy alone misleads. A model that always says "not fraud" would score $88/100 = 0.88$ here, and catch nothing.

### 6. An ETL pipeline

ETL stands for extract, transform, load. Extract means pulling data out of a source (a database, a file, an API). Transform means cleaning and reshaping it: removing duplicates, fixing formats, filling gaps. Load means writing the result into a store built for analysis, usually a data warehouse. A business-intelligence tool or a dashboard then reads from the warehouse.

```mermaid
flowchart LR
  S["Data source:<br/>database, files, APIs"] --> E["Extract"]
  E --> T["Transform:<br/>clean, standardise"]
  T --> L["Load"]
  L --> W["Data warehouse"]
  W --> B["Dashboard or<br/>report"]
```

### 7. Correct code is not correct data

Imagine a Python job that predicts house prices. The code has no bug. One morning the source starts sending the price in a new format, or sends some rows twice, or leaves the age blank. The job still runs and still produces numbers, but the numbers are wrong. Software testing checks the code. Data needs its own checks, on every run. That gap is why the practice called DataOps exists.

### 8. DevOps and version control in one paragraph

DevOps joins development and operations: a change is built, tested and released by an automated pipeline, so releases are quick and safe. Version control (Git) records every change to code and configuration, so you can see who changed what and go back. Both ideas were taught in session 3. Session 4 applies them to data and models.

## Words you will meet in this session

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Big data | Data too large, fast or varied for one machine and one tool | Millions of transactions a day |
| The five Vs | Volume, velocity, variety, veracity, value | Size, speed, forms, accuracy, usefulness |
| Structured data | Data in a fixed table | A table of orders |
| Semi-structured data | Named fields, no fixed table | JSON, XML |
| Unstructured data | No table at all | Photos, audio, free text |
| Data science | Getting knowledge from data | Predicting which customers will leave |
| Classification | Predicting a category | Survived or not |
| Data pipeline | Steps that move and prepare data | Extract, transform, load |
| Methodology | A named, ordered set of steps for a project | CRISP-DM |
| Technical debt | Hidden future cost of a quick design choice | A model that depends on an unchecked data feed |
| DataOps | DevOps ideas applied to data delivery | An automated daily revenue pipeline with checks |

## Quick self-test

<details>
<summary><strong>Q1 (Easy).</strong> A sensor reports once a second. How many readings does it send in a day?</summary>

$86\,400$, the number of seconds in a day.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Is a JSON file structured, semi-structured or unstructured?</summary>

Semi-structured. It has named fields but no fixed table.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A model flags 5 transactions, 4 of which are truly fraud, and there are 10 frauds in all. What are precision and recall?</summary>

Precision is $4/5 = 0.8$. Recall is $4/10 = 0.4$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why can a model with 99 percent accuracy still be useless?</summary>

If only 1 record in 100 is positive, a model that always answers "negative" is 99 percent accurate and finds none of what you look for. Check recall and precision as well.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> A data job ran without errors but the dashboard numbers are wrong. Name two causes that code tests would not catch.</summary>

For example a source that changed its format, rows that arrived twice, or missing values. The code is correct, but the data is not, so the data needs checks of its own.

</details>

## Start here

Go to [Big data and the five Vs](/docs/bits/api-driven-cloud-architecture/session-4/big-data-and-the-five-vs), the first chapter of the session.
