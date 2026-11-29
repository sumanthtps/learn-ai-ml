---
id: bits-api-s4-data-science-in-practice
title: "Data science in practice: roles, key takeaways and the hierarchy of needs"
sidebar_label: "3 · Data science in practice"
sidebar_position: 3
slug: /bits/api-driven-cloud-architecture/session-4/data-science-in-practice
description: "Who does what in a data science project, the four lessons of running models for real (ETL, production gap, hidden technical debt, balance) and the hierarchy of needs, with a small ETL and a model-drift demo."
tags: [bits, api, data-science, etl, mlops, technical-debt]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS S1-26_AIMLCZG549, Lecture 4 (big data and data science)

**In one line.** A model is a small part of a data science project: people with different roles collect, move, clean, model and run the data, and the model only works as long as everything beneath it works.

:::tip Before you start
- You should know what data science is and how it relates to AI and machine learning: [Data science, AI and ML](/docs/bits/api-driven-cloud-architecture/session-4/data-science-and-ai).
- You should know the five Vs of big data: [Big data and the five Vs](/docs/bits/api-driven-cloud-architecture/session-4/big-data-and-the-five-vs).
- Reading time about 25 minutes, plus 5 minutes for the demos.
- After this chapter you can name the five roles and what each produces, explain ETL, warehouse and BI, say why a good experiment can fail in production, list five sources of hidden technical debt, and read the hierarchy of needs from the bottom up.
:::

## In 30 seconds

Think of a restaurant. The cook is the model, and the cook is famous. But food reaches the table only because someone buys and stores the ingredients, someone cleans and preps them, someone runs the kitchen every night and someone checks that customers still like the dishes. A data science project is the same. The model is one part, and most of the work and most of the risk lie in the kitchen around it. If the ingredients stop arriving, or the customers' taste changes, the best cook in the city serves bad food.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Data architect | Designs how data is organised and where it lives | Decides the hospital's patient data sources |
| Data engineer | Builds the pipelines that move and prepare data | Writes the nightly ETL job |
| Data scientist | Analyses data and builds models | Builds a one-time sales forecast |
| ML engineer | Runs models in production | Serves and monitors the failure-prediction model |
| Data analyst | Explores data and reports what it says | Builds the weekly dashboard |
| ETL | Extract, Transform, Load: pull data out, reshape it, put it in a store | Orders from a shop database into a warehouse |
| Data warehouse | A store of cleaned, organised data kept for analysis | One table of daily revenue |
| Business intelligence (BI) | Charts and dashboards for decision makers | Power BI or Tableau |
| Technical debt | Future cost of today's shortcuts in design | A model that silently depends on an input nobody tracks |
| Hierarchy of needs | Higher data science work rests on lower layers | AI needs clean data, which needs reliable collection |

## The big picture

The chapter has three parts. First the people (roles). Then four lessons about running data science for real. Then one picture that ties them together: a pyramid in which each layer needs the one below.

```mermaid
flowchart LR
  R["Roles:<br/>who does what"] --> T1["I. End-to-end process:<br/>ETL, warehouse, BI"]
  T1 --> T2["II. Experiment is not<br/>production"]
  T2 --> T3["III. Hidden<br/>technical debt"]
  T3 --> T4["IV. Balance accuracy,<br/>speed, reliability,<br/>scalability, usefulness"]
  T4 --> H["Hierarchy of needs:<br/>foundations first"]
```

## The idea in plain words

Most people picture data science as one person training a model. In a real project that is the middle step. Before it, data must be collected, stored reliably and cleaned. After it, the model must be served, watched and updated. Each step needs a different skill, which is why there are different roles.

The hardest idea in this chapter is that **a model that scores well in an experiment can still be useless in practice**. An experiment tests one frozen dataset. Production meets new data every day, from sensors that fail, customers who change habits and fraudsters who invent new tricks.

## Worked example, step by step

A telecom company wants to know which customers will leave (this is the churn example used later). Count the work with small made-up numbers.

1. **Collect.** The company logs 3 sources: customer records, transaction history and subscription data.
2. **Move and store.** A pipeline copies the 3 sources into one warehouse every night. That is 1 job running 1 time a day.
3. **Clean.** Suppose 1,000 customer rows arrive and 100 have a missing plan type. After removing them, 900 rows remain, which is 90 per cent.
4. **Model.** A data scientist trains a churn model on the 900 rows. One person, one afternoon.
5. **Run.** The model must now score customers every night, and someone must check each week that its accuracy has not fallen. That is a recurring job, not a one-off.

In words: of the five steps, only step 4 is "the model". The other four are the data systems and processes that make it useful, and if step 1 or 2 breaks, step 4 has nothing to learn from.

## Roles in a data science project

- The main roles are: **data architect, data engineer, data scientist, ML engineer and data analyst**.
- These are the main roles in a data science project, and each has its own focus.
- A model-building person alone does not make a project: it is an end-to-end process, as the first takeaway shows.

:::note Added for this site
The course names the five roles but does not define them. The table below is added from the pictures in this chapter and from the case study in [the analytics life cycle chapter](/docs/bits/api-driven-cloud-architecture/session-4/analytics-life-cycle-and-case-study), where the data architect identifies data sources and the data engineer acquires and extracts data. Job titles differ between companies, so treat the split as typical, not fixed.

| Role | Typical focus | Picture in this chapter |
| --- | --- | --- |
| Data architect | Designs the data landscape: sources, storage, structure | Case-study stage of identifying data sources |
| Data engineer | Builds and runs ETL pipelines and the warehouse | The ETL pipeline (takeaway I) |
| Data scientist | Analyses data, builds and tests models | The one-time forecast (takeaway I) |
| ML engineer | Puts the model into production and monitors it | The model in production (takeaway II) |
| Data analyst | Explores data, builds dashboards and reports | The BI end of the pipeline; the middle of the hierarchy |
:::

## Takeaway I: data science is an end-to-end process

- Data science is an end-to-end process. It is not just model building.
- A machine learning model depends on the quality of the data used to develop it.
- We **collect** the data, **extract** it, **transform** it and **load** it. This is an **ETL process**.
- The data is stored in a **data warehouse**.
- Finally we can have visualisation using **business intelligence** tools such as Power BI or Tableau, or a dashboard.

<Infographic src="/img/bits-api/s4-takeaway-etl-pipeline.png" alt="A pipeline from left to right: a data source drawn as coloured dots, an arrow labelled Extract into a staging area labelled Transform, an arrow labelled Load into a data warehouse drawn as a cylinder, then a pipe into a business intelligence chart. A data engineer figure stands beneath the pipeline." caption="Follow the pipe from left to right: Extract leaves the data source, Transform happens in the staging area, Load fills the warehouse, and BI reads from it. The data engineer owns this whole pipe." />

The figure shows what each word of ETL means in place. **Extract** pulls data out of the **data source**. **Transform** happens in a **staging area**, a temporary workspace where data is cleaned and reshaped. **Load** writes the result into the **data warehouse**. **Business intelligence** reads from the warehouse. The person drawn under the pipeline is the **data engineer**, who builds and runs it.

- The data scientist's work sits on top of this pipe. In the picture the data scientist builds an ML model that produces a **one-time forecast**: a single run on a fixed dataset that ends in a chart of future values.

<Infographic src="/img/bits-api/s4-takeaway-one-time-forecast.png" alt="A data scientist figure connected by a line to an ML model drawn as a blue cube, which connects to a blue panel titled One-time forecast showing six white bars numbered 01 to 06." caption="Look at the line from the data scientist through the ML model to the forecast panel: one person, one model, one result. Nothing here runs again tomorrow." />

A one-time forecast is the easy case. The model is trained once, the six bars are read once, and the work is done. The next takeaway is about what changes when the forecast must be produced again and again.

## Takeaway II: an experiment is not a working solution

- This takeaway shows a difference between how we **build a model** and how we **deliver useful information**.
- A model may perform well during the **experimentation phase**, but it may fail to provide practical value.
- Take a model that predicts failure. Developing the algorithm is just **one step**.
- The organisation must **collect the data**. If the data comes from sensors, such as IoT sensors, it has to be collected **continuously**.
- They have to **process new measurements**, they can **run predictions**, and they also have to **monitor the model's performance**.
- An **operational ML solution** requires integration between **data systems**, needs **software infrastructure** and needs **business processes**.

<Infographic src="/img/bits-api/s4-takeaway-ml-in-production.png" alt="Client data flows through a pipe into an ML model drawn as a cluster of blue cubes, then into a prediction data store. A ground truth data store feeds back from the client side, an additional data store feeds the model from below, and a monitoring and analysis box watches the prediction and ground truth stores. An ML engineer figure stands in front." caption="Compare it with the one-time forecast: here client data arrives continuously, predictions are stored, ground truth comes back, and monitoring compares the two. The ML engineer owns this loop." />

In this figure, **client data** flows into the **ML model** and **prediction data** flows out and is stored. **Ground truth data** is what actually happened, collected later from the same clients. **Monitoring and analysis** compares predictions with ground truth to see whether the model is still right. **Additional data** also feeds the model. The person responsible is the **ML engineer**.

:::tip Ground truth
Ground truth is the real outcome that a prediction is later checked against. A failure model predicts "this pump fails in a week". A week later the pump either failed or did not. That fact is the ground truth, and it is the only way to know whether the model is still good.
:::

## Takeaway III: hidden technical debt

- Here is a research paper: *Hidden Technical Debt in Machine Learning Systems* (NeurIPS 2015; link in Go deeper).
- **Technical debt** refers to the future cost and complexity created by design decisions that make software harder to maintain.
- In machine learning, technical debt arises from **dependencies that are not obvious** when the model is first developed.

<Infographic src="/img/bits-api/s4-takeaway-technical-debt.png" alt="A diagram of boxes of different sizes. A very small black box labelled ML Code sits in the middle, surrounded by much larger boxes: Configuration, Data Collection, Data Verification, Feature Extraction, Machine Resource Management, Analysis Tools, Process Management Tools, Serving Infrastructure and Monitoring. The caption in the figure says only a small fraction of real-world ML systems is the ML code." caption="Find the tiny black box labelled ML Code in the middle, then see how much space everything around it takes. That surrounding area is where the debt lives." />

The figure comes from the paper. The model code is the smallest box. Everything else (data collection and verification, feature extraction, configuration, serving, monitoring and more) is larger. That is the point of the takeaway: the model is the visible tip, and the surrounding system is where maintenance cost grows.

The five sources of hidden debt, in order:

1. **Data dependencies.** The model depends on particular data sources, schemas (the agreed layout of fields) or transformations. If there are changes to these data dependencies or any inputs, it can cause failure.
2. **Configuration complexity.** ML systems require many settings: feature definitions, hyperparameters (settings chosen before training, such as tree depth) and infrastructure configurations.
3. **Model dependencies.** One model's output may be the input to another system. Making changes to one is then difficult to manage, because every consumer is affected.
4. **Monitoring requirements.** A model can become less accurate when the real-world data pattern changes, so someone must watch it.
5. **Pipeline complexity.** Data collection, preprocessing, training and evaluation must all work together.

**The fraud example.**

- A bank develops a fraud detection model with excellent test accuracy.
- Later, customer behaviour changes, or attackers adopt new techniques.
- The model is then no longer effective, unless the bank monitors its performance and continuously updates it.
- So the machine learning algorithm is **just one component** of a production ML system. The surrounding infrastructure and maintenance requirements create the complexity.

This slow loss of accuracy when the world changes is called **drift**. The demo below makes it concrete.

## Takeaway IV: balance five needs

- Building a complete data science solution requires attention to **data quality**, **scalable infrastructure**, an **appropriate algorithm** and **operational maintenance**.
- Suppose we want an accurate prediction model. It may be unusable if it takes several hours to produce a result, for example in a hospital that needs the answer immediately.
- Or suppose we want a fast prediction system. It may be harmful if it uses inaccurate data.
- A successful system has to balance **accuracy, speed, reliability, scalability and usefulness**.

| Need | Question to ask | Hospital example |
| --- | --- | --- |
| Accuracy | Is the answer right often enough? | A survival prediction that is wrong half the time misleads doctors |
| Speed | Is the answer ready when it is needed? | A result after several hours is useless to a team that needs it now |
| Reliability | Does it keep working, with good data? | A fast system on inaccurate data is harmful |
| Scalability | Does it still work with more patients and data? | The same model for one ward and for all hospitals |
| Usefulness | Does it change a decision? | Doctors plan extra monitoring because of the prediction |

The hospital cells for reliability and scalability are added to illustrate the balance statement. Pushing one need to the maximum usually costs another, so the design is a compromise.

## Data science hierarchy of needs

- As data science advances, it depends on **foundational data**.
- At the **bottom** is the collection phase: collecting data, storing it reliably and maintaining the infrastructure.
- Above that, the foundation is **data preparation and transformation**.
- Once reliable data is available, organisations perform **exploratory data analysis (EDA)** and generate insight. EDA appears again in later stages.
- **Machine learning and advanced AI applications** are developed from this.

<Infographic src="/img/bits-api/s4-data-science-hierarchy-of-needs.jpeg" alt="A pyramid titled The Data Science Hierarchy of Needs with six layers from bottom to top: Collect (instrumentation, logging, sensors, external data, user generated content), Move/Store (reliable data flow, infrastructure, pipelines, ETL, structured and unstructured data storage), Explore/Transform (cleaning, anomaly detection, prep), Aggregate/Label (analytics, metrics, segments, aggregates, features, training data), Learn/Optimize (A/B testing, experimentation, simple ML algorithms) and AI, deep learning at the top. Arrows on the right link roles: data infrastructure engineer to the bottom layer, data engineer to Move/Store, data scientist and data analyst to Aggregate/Label, and machine learning engineer to the top." caption="Read from the bottom layer, Collect, upward. The arrows on the right show which role owns which layers. AI and deep learning are the narrow tip, resting on five layers of data work." />

The pyramid is read from the base. Each layer is a need that the next layer cannot do without. The right-hand arrows tie it back to the roles at the start of the chapter: a data infrastructure engineer at the base, the data engineer for moving and storing, data scientists and analysts for aggregating and labelling, and the ML engineer at the top. The picture is from a third-party source (Jelvix).

**The customer churn example.**

- A company wants to build an AI system that predicts **customer churn** (customers who stop using the service).
- Before building a model it needs reliable **customer records**, **transaction history** and **subscription data**.
- If that information is unavailable or inconsistent, then even sophisticated AI techniques will not solve the problem.
- So the higher level of analytical capability depends on the quality and reliability of the lower-level data systems.

## Code you can run

Both demos use the Python environment with pandas and scikit-learn. Standard-library `sqlite3` stands in for the warehouse, so there is nothing to install. Every number quoted below was printed by these exact blocks.

### Demo 1: a small ETL into a warehouse

We build the pipe from the first takeaway in miniature. Six raw order rows contain one duplicate, one missing amount and two date formats. We extract, transform and load them into SQLite, then answer a BI-style question with SQL.

```python
import sqlite3
import pandas as pd

raw = pd.DataFrame({
    "order_id": [1, 2, 2, 3, 4, 5],
    "amount": ["120.5", "80", "80", None, "45.25", "300"],
    "placed_at": ["2026-03-01", "2026-03-01", "2026-03-01", "2026-03-02", "03/02/2026", "2026-03-03"],
})
print("extracted rows:", len(raw))

clean = raw.drop_duplicates(subset="order_id").copy()
print("after removing duplicates:", len(clean))
clean = clean.dropna(subset=["amount"]).copy()
print("after dropping missing amounts:", len(clean))
clean["amount"] = clean["amount"].astype(float)
clean["placed_at"] = pd.to_datetime(clean["placed_at"], format="mixed", dayfirst=False).dt.strftime("%Y-%m-%d")
print(clean.to_string(index=False))

con = sqlite3.connect(":memory:")
clean.to_sql("orders", con, index=False)
print("loaded rows:", con.execute("SELECT COUNT(*) FROM orders").fetchone()[0])

query = "SELECT placed_at, COUNT(*) AS orders, ROUND(SUM(amount), 2) AS revenue FROM orders GROUP BY placed_at ORDER BY placed_at"
report = pd.read_sql(query, con)
print(report.to_string(index=False))
con.close()
```

**Reading the output.** The run printed `extracted rows: 6`, then `5` after duplicates, then `4` after missing amounts. Four rows were loaded. The report shows 2 orders and 200.5 revenue on 2026-03-01 (120.5 + 80), 1 order and 45.25 on 2026-03-02, and 1 order and 300.0 on 2026-03-03. A wrong value would be a revenue of 280.5 on the first day, which means the duplicate order 2 was not removed.

**Line by line.**

- `drop_duplicates(subset="order_id")` treats two rows with the same order id as one order. Without the subset, rows that differ in any column would both survive.
- `format="mixed"` lets pandas read both `2026-03-02` and `03/02/2026`, and `dayfirst=False` says the slash form is month first. If your source is day first, set it to `True`, or the dates silently swap.
- `.dt.strftime("%Y-%m-%d")` turns every date into one text format. That is the "standardise the timestamp" step of data preparation.
- `to_sql("orders", con, index=False)` is the Load step. The `:memory:` database disappears when the program ends, which keeps the demo clean.
- The `GROUP BY` query is the BI step: a reader asks a business question and the warehouse answers from clean rows.

### Demo 2: a model that works in the experiment and fails later

We build a toy fraud model and show the failure from takeaway III. The model learns that fraud looks like a large amount at night. Then the pattern changes, as when fraudsters adopt new techniques, and we watch accuracy fall week by week. The data is synthetic and the fraud rate is about 48 per cent, far higher than real life, so the effect is easy to see.

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def make(n, rng, shift):
    amount = rng.normal(100, 30, n)
    night = rng.integers(0, 2, n)
    score = 0.03 * (amount - 100) + 1.5 * night
    if shift:
        score = 0.03 * (100 - amount) + 1.5 * (1 - night)
    y = (score + rng.normal(0, 0.5, n) > 0.75).astype(int)
    return np.column_stack([amount, night]), y

rng = np.random.default_rng(7)
X_train, y_train = make(4000, rng, shift=False)
X_test, y_test = make(2000, rng, shift=False)
X_new, y_new = make(2000, rng, shift=True)

model = RandomForestClassifier(n_estimators=100, random_state=7).fit(X_train, y_train)
print("fraud rate in training data:", round(y_train.mean(), 3))
print("accuracy on held-out data, same pattern:", round(accuracy_score(y_test, model.predict(X_test)), 3))
print("fraud rate in new data:", round(y_new.mean(), 3))
print("accuracy on new data, changed pattern:", round(accuracy_score(y_new, model.predict(X_new)), 3))

weeks = []
for week in range(1, 7):
    mix = week / 6
    Xa, ya = make(1000, rng, shift=False)
    Xb, yb = make(1000, rng, shift=True)
    k = int(1000 * mix)
    X = np.vstack([Xa[:1000 - k], Xb[:k]])
    y = np.concatenate([ya[:1000 - k], yb[:k]])
    weeks.append((week, k, round(accuracy_score(y, model.predict(X)), 3)))
for week, k, acc in weeks:
    print("week", week, "changed share", round(k / 1000, 2), "accuracy", acc)

baseline = 0.8
alert = [w for w, k, a in weeks if a < baseline]
print("first week below the 0.8 alert line:", alert[0] if alert else None)
```

**Reading the output.**

| Measure | Printed value |
| --- | --- |
| Fraud rate, training data | 0.482 |
| Accuracy on held-out data, same pattern | 0.854 |
| Fraud rate, new data | 0.471 |
| Accuracy on new data, changed pattern | 0.173 |

The model scored 0.854 in the experiment and 0.173 once the pattern flipped. The fraud rate barely moved (0.482 against 0.471), so a monitor that only watches the fraud rate sees nothing wrong. Accuracy of 0.173 is far below 0.5 because the model confidently applies the old rule to the opposite pattern. In the weekly mix, accuracy went 0.737, 0.615, 0.499, 0.415, 0.279 and 0.17 as the changed share rose from 0.17 to 1.0. With an alert line at 0.8, the first alarm fired in week 1.

**Line by line.**

- `make(n, rng, shift)` generates transactions. When `shift` is true the rule inverts: low amounts and daytime now score as fraud.
- `X_test` uses the old pattern, so it behaves like the "experiment". `X_new` uses the new pattern, so it behaves like next quarter.
- The loop replaces a growing share `k` of each week's rows with changed rows. This mimics drift that creeps in rather than arriving in one day.
- `baseline = 0.8` is the alert line, set a little below the experiment score. Comparing live accuracy to it is the simplest monitor, and it only works if ground truth (the real fraud labels) comes back.

**What this does not show.** Real drift is rarely a perfect inversion. Real fraud labels also arrive late, often weeks after the transaction, so a real monitor is slower than this one. The demo shows the mechanism, not realistic magnitudes.

## Common mistakes

1. **"The model is the project."** It feels right because the model is the exciting part. In practice the model is the small black box in the middle of the paper's figure. Plan collection, pipelines, serving and monitoring from day one.
2. **"Good test accuracy means it is done."** The test set is a frozen snapshot. The demo scored 0.854 on it and 0.173 after the pattern changed. Keep monitoring accuracy against ground truth after launch.
3. **"Fix the algorithm first."** It feels like progress to try a deeper model. The churn example shows that unavailable or inconsistent customer records defeat any technique. Start at the bottom of the pyramid.
4. **"Maximise one metric."** Accuracy alone can be useless if the answer arrives hours late, and speed alone is harmful on bad data. State all five needs and decide the trade-off in advance.
5. **"Data engineers and data scientists do the same job."** The titles blur in small teams, but the work differs: one builds the pipe, the other builds on what flows through it. Know who owns each layer.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> What do E, T and L stand for, and where does each step happen in the pipeline?</summary>

Extract pulls data out of the data source. Transform cleans and reshapes it in the staging area. Load writes the result into the data warehouse. Business intelligence tools then read from the warehouse.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Name the five sources of hidden technical debt in an ML system.</summary>

Data dependencies, configuration complexity, model dependencies, monitoring requirements and pipeline complexity.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A fraud model scored 0.92 accuracy in testing. Six months later nobody has looked at it. Why is that a problem, and what would you add?</summary>

Customer behaviour and fraudster techniques change, so the data pattern the model learned drifts. Nobody would notice a fall in accuracy. Add monitoring that compares predictions to ground truth, an alert line below the tested accuracy, and a process to retrain. This is the monitoring requirements source of debt.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> In Demo 2 the fraud rate was 0.482 before and 0.471 after the change, yet accuracy fell from 0.854 to 0.173. What does that teach about monitoring?</summary>

Watching only the input or label rate can hide drift. The mix of fraud and non-fraud looked the same, but the link between features and fraud had flipped. Monitor the model's accuracy against ground truth, and also the inputs, because each can reveal what the other misses.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why can a very accurate hospital model still fail the speed and reliability tests?</summary>

If it takes several hours to produce a result, it is unusable when the hospital needs the answer immediately. If a fast version uses inaccurate data, it can be harmful. A good system balances accuracy, speed, reliability, scalability and usefulness.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Use the hierarchy of needs to explain why a churn project with a deep neural network can still fail.</summary>

The top layer (AI, deep learning) depends on the layers below: explored and cleaned data, aggregated features and labels, reliable pipelines and collection. If customer records, transaction history or subscription data are missing or inconsistent, the network learns from bad inputs. Fixing the lower layers is the only real fix, and it belongs to the data engineer and infrastructure roles.

</details>

## Go deeper

- *Hidden Technical Debt in Machine Learning Systems*, NeurIPS 2015: https://proceedings.neurips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf (listed in the course slides; the figure of the small ML code box is described from the picture in this chapter, and the paper itself was not opened for this chapter).
- A blog post on how to structure a data science team and its roles: https://www.altexsoft.com/blog/datascience/how-to-structure-data-science-team-key-models-and-roles/ (listed in the course slides, not opened for this chapter).
- Demo versions: scikit-learn 1.9.1, pandas 3.1.1, numpy 2.5.5, Python standard-library `sqlite3`, run on 26 November 2026.

## Check yourself

- I can name the five roles and say what each one produces.
- I can explain ETL, staging area, warehouse and BI in one sentence each.
- I can explain why an experiment that works can fail in production.
- I can list the five sources of hidden technical debt and give the fraud example.
- I can name the five needs a system must balance and give the hospital example.
- I can read the hierarchy of needs from the bottom and use the churn example.

## Where to go next

Next: [Data science methodologies](/docs/bits/api-driven-cloud-architecture/session-4/data-science-methodologies), the structured processes that organise all of this work. Related: [Data science, AI and ML](/docs/bits/api-driven-cloud-architecture/session-4/data-science-and-ai), which sets the ground for what a model is.
