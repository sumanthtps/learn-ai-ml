---
id: bits-api-s4-cheatsheet
title: "Session 4 cheatsheet: big data, data science, methodologies, the analytics life cycle and DataOps"
sidebar_label: "99 · Cheatsheet"
sidebar_position: 99
slug: /bits/api-driven-cloud-architecture/session-4/cheatsheet
description: "One-page revision sheet for session 4: big data and the five Vs, data science and AI, roles and technical debt, CRISP-DM, DASC-PM, SEMMA, the nine-stage analytics life cycle with the cardiac surgery case, and DataOps."
tags: [bits, cheatsheet, data-science]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Big data is only worth its storage when analytics turns it into decisions, data science is the wider discipline that does this, a methodology keeps the project honest from business goal to use, and DataOps keeps the data pipeline correct every day.

## The session on one page

```mermaid
flowchart TB
  B["1 Big data and the five Vs<br/>deluge, 4-step workflow"] --> D["2 Data science and AI<br/>4 definitions, 5 areas,<br/>AI, ML, DL"]
  D --> P["3 Data science in practice<br/>roles, 4 takeaways,<br/>hierarchy of needs"]
  P --> M["4 Methodologies<br/>CRISP-DM, DASC-PM,<br/>life cycle, SEMMA"]
  M --> L["5 Analytics life cycle<br/>9 stages, cardiac surgery case"]
  L --> O["6 DataOps<br/>automated, tested,<br/>monitored data pipelines"]
  P -. "ETL pipeline" .-> O
```

## Before you start: the formulas to know

Page: [Before you start](/docs/bits/api-driven-cloud-architecture/session-4/before-you-start).

| Idea | One line |
| --- | --- |
| Row, column, schema | Row is one record, column is one field, schema is the agreed columns and types |
| Structured, semi-structured, unstructured | Fixed table; named fields without a fixed table (JSON, XML); no table (photos, audio, video, free text) |
| Sizes | KB, MB, GB, TB, PB, each step 1,000 times the last; 1 PB is 1,000 TB |
| Average | Total divided by count; readings 40, 50, 60 give 50 |
| Percentage | Part over whole times 100; 20 of 80 duplicates is 25% |
| Spike hiding | One spike of 500 among 3,599 readings of 50 moves the hourly average by only 0.125 |
| Label | The right answer attached to an example; binary labels coded 0 and 1 |
| ETL | Extract from a source, transform (clean), load into a warehouse |

$$
\text{readings per day} = \text{sensors} \times \text{readings per second} \times 86\,400
$$

In words: sources times rate times seconds in a day (86,400). Ten sensors give 864,000 readings.

$$
\text{accuracy} = \frac{TP + TN}{TP + TN + FP + FN},\quad
\text{precision} = \frac{TP}{TP + FP},\quad
\text{recall} = \frac{TP}{TP + FN}
$$

$$
F_1 = \frac{2 \times \text{precision} \times \text{recall}}{\text{precision} + \text{recall}}
$$

In words: accuracy is the share of all answers that are right; precision asks, of those flagged, how many were real; recall asks, of the real cases, how many were caught; F1 is high only when both are high.

Fraud worked example from the background page (TP 8, FP 2, FN 4, TN 86 out of 100):

| Measure | Value |
| --- | --- |
| Accuracy | 0.94 |
| Precision | 0.80 |
| Recall | 0.667 |
| F1 | 0.727 |
| Always say "not fraud" accuracy | 0.88 |

- Trap: 94 percent accuracy hid that 4 of 12 real frauds slipped through.
- Trap: correct code is not correct data; data needs its own checks on every run.

## Chapter 1: Big data and the five Vs

Chapter: [Big data and the five Vs](/docs/bits/api-driven-cloud-architecture/session-4/big-data-and-the-five-vs).

### The data deluge

<Infographic src="/img/bits-api/s4-big-data-data-deluge.jpeg" alt="A crowd of icons for social media, photos and video, shopping, banking, hospitals and sensors, all pouring data into one cloud" caption="Many kinds of source feed the same cloud: social, shopping, devices and services." />

- Data deluge: the enormous and continuously increasing amount of data.
- Sources: Instagram, Facebook, Amazon, Flipkart, LinkedIn, WhatsApp; photos and videos; IoT sensors; online shopping; banking and finance; hospitals and medical devices; websites and mobile apps; wearables such as Fitbit.
- The challenge is not producing or storing the data but processing and analysing it efficiently, so organisations need scalable data infrastructure.
- Big data analytics: collection, storage, processing and analysis of massive-scale data.
- Storing data creates no value. Analytics converts stored information into insight.

### Key terms

| Term | Meaning |
| --- | --- |
| Data deluge | Enormous, continuously growing data from many sources |
| Big data analytics | Collection, storage, processing and analysis of massive data |
| Schema | Fixed layout of columns a table follows |
| Feature engineering | Turning raw columns into inputs a model can use |

### The four-step workflow, then analytics

```mermaid
flowchart LR
  A["1 Collect:<br/>database, API, web,<br/>app, sensor"] --> B["2 Store:<br/>cloud and distributed"]
  B --> C["3 Process:<br/>dedupe, fill, fix,<br/>standardise"]
  C --> D["4 Analyse:<br/>statistics, ML<br/>find patterns"]
  D --> E["Analytics:<br/>interpret, decide"]
```

- Retailer example: collects browsing and purchase data, then analyses seasonal demand, then increases inventory before the season.

### The five Vs

<Infographic src="/img/bits-api/s4-big-data-five-vs.png" alt="The five Vs of big data arranged around the word big data: volume, velocity, variety, veracity and value" caption="Five labels around the centre; each one is a different way data can be hard." />

| V | Question | Example from the chapter |
| --- | --- | --- |
| Volume | How much? | Terabytes or petabytes; millions of e-commerce transactions a day |
| Velocity | How fast? | Stock markets; fraud check every second or millisecond |
| Variety | What forms? | SQL rows, JSON, XML, images, audio, video, text |
| Veracity | How trustworthy? | Missing values, incorrect measurements, duplicates |
| Value | How useful? | Hourly pollution average instead of every reading |

- Volume: single machine struggles, so distributed storage and cloud computing; cloud gives scalable storage and compute without buying hardware. Slide points: IT and IoT data grows exponentially, falling storage and processing costs, need for insight.
- Velocity: waiting several days to analyse a suspicious transaction is too late. High velocity makes volume large in a short span.
- Variety: structured (fixed schema, rows and columns), semi-structured (JSON, XML), unstructured (images, audio, video, plain text). A hospital keeps patient information in tables and reports and scans as text or image files.
- Veracity: clean and validate; consider provenance; remove noise before value can be extracted.
- Value: a massive data set does not guarantee insight; value depends on quality, processing speed and freshness.

### Numbers

| Item | Value |
| --- | --- |
| Smart factory sensors | 10,000, one reading per second |
| Seconds in a day | 86,400 |
| Readings per day | 864,000,000 |
| Readings per year | 315,360,000,000 |
| Gigabytes per day at 8 bytes each | 6.912 (a lower bound, 8 bytes is an assumption) |
| Pollution demo rows | 10,800 per-second rows give 3 hourly rows |
| Hourly averages | 44.53, 49.61, 45.62 |
| Noisiest second, seconds above 60 | 63.9, 24 |
| Dirty data: missing, impossible value | 30 missing, one value of 900 |
| Hour-0 mean: naive, cleaned, true | 44.81, 44.57, 44.53 |
| Aggregation shrink | Factor of 3,600 (per second to hourly) |

### Traps

- "We store everything, so we have value": storage alone creates nothing.
- Big data is not only a volume problem; check all five Vs.
- JSON is semi-structured, not unstructured.
- Aggregating hides short spikes and dirty readings distort the average, so clean first.

## Chapter 2: Data science and its relation to AI, ML and deep learning

Chapter: [Data science and AI](/docs/bits/api-driven-cloud-architecture/session-4/data-science-and-ai).

### Key terms

| Term | Meaning |
| --- | --- |
| Data science | Extracting knowledge from data with statistics, programming and ML |
| Churn | A customer discontinuing a subscription |
| Interdisciplinary | Combining several fields |
| Descriptive statistics | Summaries such as mean, spread and counts |
| Machine learning (ML) | Systems that learn patterns from data and predict |
| Deep learning (DL) | ML using multi-layer neural networks |
| Artificial intelligence (AI) | Systems doing tasks associated with intelligence |
| Transformer | Model that uses attention to relate items in a sequence (BERT, GPT-4) |

### Four definitions

1. The study of data: its characteristics, relationships and patterns.
2. The art of uncovering insights and trends hiding behind the data (hospital: a combination of conditions raises complication chance).
3. Translating data into a story: sales fell 30 percent is not enough; say which products, when it began and what contributed; charts, dashboards, explanations.
4. The whole data life cycle: collection, pre-processing, analysis, prediction, visualisation, insight.

```mermaid
flowchart LR
  A["Collection"] --> B["Pre-processing"]
  B --> C["Analysis"]
  C --> D["Prediction"]
  D --> E["Visualisation"]
  E --> F["Insights and<br/>decisions"]
```

- Telecom example: predict which customers will discontinue and design retention techniques.

### The five areas

<Infographic src="/img/bits-api/s4-data-science-venn.png" alt="Overlapping circles of the fields data science combines, including mathematics and statistics, computer science and programming, machine learning and domain knowledge, with data science at the centre" caption="Data science sits where all the fields meet." />

| Area | What it adds |
| --- | --- |
| Mathematics and statistics | Distributions, relationships, uncertainty; correlation shows association; probability predicts uncertain outcomes |
| Computer science and programming | Python with pandas, NumPy, scikit-learn, Matplotlib; process large data, implement algorithms |
| Machine learning | Learns patterns and predicts, for example fraudulent or legitimate |
| Domain knowledge | Understand the field of the analysis |
| Communication and visualisation | Results reach the decision makers clearly |

- Hospital survival: statistics for the clinical variables, ML for the model, medical expertise to interpret, visualisation to communicate.

### Supportive technologies

| Technology | Detail |
| --- | --- |
| Powerful algorithms | Transformer models such as Google BERT and OpenAI GPT-4 use attention |
| Open-source software | NumPy (numeric), pandas (manipulation), Matplotlib (visualisation), TensorFlow and PyTorch (deep learning); Python |
| Cloud computing | Compute, storage, infrastructure; GPUs for large models; AWS, Azure, GCP; speed, accuracy, cost |
| Data storage | Object storage, relational databases, data warehouses, distributed data systems; capacity and cost |

:::note Correction
BERT and GPT-4 are transformers that use attention. LSTMs are a different, recurrent architecture.
:::

### AI, ML, DL and data science

<Infographic src="/img/bits-api/s4-data-science-ai-ml.png" alt="Nested and overlapping shapes showing artificial intelligence containing machine learning, machine learning containing deep learning, and data science overlapping all of them" caption="AI, then ML, then deep learning, with data science overlapping across them." />

- AI is the umbrella; ML is a subset of AI; deep learning is a subset of ML (multi-layer neural networks).
- Data science overlaps all three, defined by its aim: knowledge from data, using AI, ML and traditional statistics.
- A project may produce only statistics or dashboards, with no ML.

### Numbers

| Item | Value |
| --- | --- |
| Phones fall (worked example) | 100 to 70 a month, 30 phones, 0.30 which is 30 percent |
| Overall change, Jan-Aug against Sep-Dec | -12.5 percent |
| By product | phones -30.0, audio +1.3, laptops -0.5 |
| First month below 90 percent of earlier level | September |
| Churned against stayed: minutes | 263.98 against 325.63 |
| Churned against stayed: complaints | 1.65 against 0.96 |
| Correlation with churn | minutes -0.365, complaints 0.288 |
| Share churning in test set | 32.7 percent |
| Always predict stay accuracy, model accuracy | 0.673, 0.733 |
| Churn probability, 120 minutes and 4 complaints | 0.964 |

### Traps

- Data science is not the same as machine learning.
- A number without a story ("sales fell 30 percent") invites questions.
- A model without domain knowledge can be accurate and useless.
- AI, ML and deep learning are nested; do not mix them up.

## Chapter 3: Data science in practice

Chapter: [Data science in practice](/docs/bits/api-driven-cloud-architecture/session-4/data-science-in-practice).

### Roles

| Role | Typical focus |
| --- | --- |
| Data architect | Designs the data landscape: sources, storage, structure |
| Data engineer | Builds and runs ETL pipelines and the warehouse |
| Data scientist | Analyses data, builds and tests models (the one-time forecast) |
| ML engineer | Puts the model into production and monitors it |
| Data analyst | Explores data, builds dashboards and reports |

- The five role names come from the course; the focus column is added for the site and titles differ between companies.

### Key terms

| Term | Meaning |
| --- | --- |
| ETL | Extract, Transform, Load |
| Staging area | Temporary workspace where data is cleaned and reshaped |
| Data warehouse | Store of cleaned, organised data kept for analysis |
| Business intelligence (BI) | Charts and dashboards; Power BI, Tableau |
| Ground truth | The real outcome a prediction is later checked against |
| Technical debt | Future cost created by design decisions that make software harder to maintain |
| Drift | Slow loss of accuracy when the world changes |
| Hierarchy of needs | Higher data science work rests on lower layers |

### Takeaway I: end-to-end process, not just model building

<Infographic src="/img/bits-api/s4-takeaway-etl-pipeline.png" alt="A pipeline from left to right: a data source, an arrow labelled Extract into a staging area labelled Transform, an arrow labelled Load into a data warehouse, then a pipe into a business intelligence chart, with a data engineer beneath" caption="Extract leaves the data source, Transform happens in staging, Load fills the warehouse, BI reads from it. The data engineer owns the pipe." />

- A model depends on the quality of the data used to develop it.
- Collect, extract, transform, load (ETL), store in a warehouse, then visualise with BI.

<Infographic src="/img/bits-api/s4-takeaway-one-time-forecast.png" alt="A data scientist connected to an ML model connected to a panel titled One-time forecast showing six bars" caption="One person, one model, one result. Nothing here runs again tomorrow." />

- A one-time forecast is the easy case: trained once, read once.

### Takeaway II: an experiment is not a working solution

<Infographic src="/img/bits-api/s4-takeaway-ml-in-production.png" alt="Client data flows into an ML model then a prediction data store, with a ground truth data store, an additional data store and a monitoring and analysis box, and an ML engineer in front" caption="Client data arrives continuously, predictions are stored, ground truth comes back, monitoring compares the two. The ML engineer owns this loop." />

- A model that does well in experiments may give no practical value.
- A failure-prediction model needs: continuous data collection (IoT sensors), processing new measurements, running predictions, monitoring performance.
- An operational ML solution needs integration between data systems, software infrastructure and business processes.
- Pump example: predicts failure in a week; a week later the fact is the ground truth.

### Takeaway III: hidden technical debt

<Infographic src="/img/bits-api/s4-takeaway-technical-debt.png" alt="A very small black box labelled ML Code surrounded by much larger boxes for configuration, data collection, data verification, feature extraction, machine resource management, analysis tools, process management tools, serving infrastructure and monitoring" caption="The tiny ML Code box, with everything around it much larger. That is where the debt lives." />

- Paper: Hidden Technical Debt in Machine Learning Systems (NeurIPS 2015).
- Five sources, in order:

| # | Source | Meaning |
| --- | --- | --- |
| 1 | Data dependencies | Reliance on particular sources, schemas or transformations; a change can cause failure |
| 2 | Configuration complexity | Feature definitions, hyperparameters, infrastructure settings |
| 3 | Model dependencies | One model's output feeds another system; every consumer is affected by a change |
| 4 | Monitoring requirements | Accuracy falls when the real-world data pattern changes |
| 5 | Pipeline complexity | Collection, preprocessing, training and evaluation must work together |

- Fraud example: excellent test accuracy, then customer behaviour changes or attackers adopt new techniques; without monitoring and updates the model stops working.

### Takeaway IV: balance five needs

| Need | Question | Hospital example |
| --- | --- | --- |
| Accuracy | Right often enough? | Survival prediction wrong half the time misleads doctors |
| Speed | Ready when needed? | A result after several hours is useless |
| Reliability | Keeps working, with good data? | Fast system on inaccurate data is harmful |
| Scalability | Works with more patients and data? | One ward against all hospitals |
| Usefulness | Changes a decision? | Doctors plan extra monitoring |

### Hierarchy of needs

<Infographic src="/img/bits-api/s4-data-science-hierarchy-of-needs.jpeg" alt="A pyramid titled The Data Science Hierarchy of Needs with six layers from bottom to top: Collect, Move/Store, Explore/Transform, Aggregate/Label, Learn/Optimize and AI deep learning, with roles linked on the right" caption="Read from the bottom, Collect, upward. AI and deep learning are the narrow tip on five layers of data work." />

| Layer, bottom to top | Contents | Role on the right |
| --- | --- | --- |
| 1 Collect | Instrumentation, logging, sensors, external data, user generated content | Data infrastructure engineer |
| 2 Move/Store | Reliable data flow, infrastructure, pipelines, ETL, storage | Data engineer |
| 3 Explore/Transform | Cleaning, anomaly detection, prep (EDA, exploratory data analysis) | Data scientist and data analyst |
| 4 Aggregate/Label | Analytics, metrics, segments, aggregates, features, training data | Data scientist and data analyst |
| 5 Learn/Optimize | A/B testing, experimentation, simple ML algorithms | ML engineer (top) |
| 6 AI | Deep learning | ML engineer (top) |

- Churn example: needs customer records, transaction history and subscription data; if they are missing or inconsistent, even sophisticated AI will not solve it.

### Numbers

| Item | Value |
| --- | --- |
| Worked example | 3 sources, 1 job a day; 1,000 rows, 100 with missing plan type, 900 remain (90 per cent) |
| ETL demo rows | 6 extracted, 5 after duplicates, 4 after missing amounts |
| Revenue report | 2026-03-01: 2 orders, 200.5 (120.5 + 80); 2026-03-02: 1 order, 45.25; 2026-03-03: 1 order, 300.0 |
| Wrong value to spot | 280.5 on day one means the duplicate order 2 was not removed |
| Drift demo fraud rate | 0.482 (train), 0.471 (new) |
| Drift demo accuracy | 0.854 (same pattern), 0.173 (changed pattern) |
| Weekly accuracy as changed share rises | 0.737, 0.615, 0.499, 0.415, 0.279, 0.17 (share 0.17 to 1.0) |
| Alert line, first alarm | 0.8, week 1 |

### Traps

- "The model is the project": it is the small box in the middle.
- Good test accuracy is a frozen snapshot, not proof for production.
- Fixing the algorithm first: start at the bottom of the pyramid.
- Maximising one metric; state all five needs and decide the trade-off in advance.
- A monitor that only watches the fraud rate sees nothing wrong when the pattern flips; monitor accuracy against ground truth and the inputs.

## Chapter 4: Data science methodologies

Chapter: [Data science methodologies](/docs/bits/api-driven-cloud-architecture/session-4/data-science-methodologies).

### Key terms

| Term | Meaning |
| --- | --- |
| Methodology | Defined framework: what to do, in what order, for what purpose |
| CRISP-DM | Cross Industry Standard Process for Data Mining, six phases |
| DASC-PM | Data Science Process Model |
| SEMMA | Sample, Explore, Modify, Model, Assess (from SAS) |
| Feature engineering | Building useful input columns, for example days since last purchase |
| Random forest | Classification model that combines many decision trees |

- Without a methodology a team may build a model without understanding the problem, without suitable data or without evaluating results.
- A good methodology is a loop, not a line: evaluation can send you back.

### The four methodologies compared

| Methodology | Best described as | Starts at | Ends at | Has business understanding and deployment? |
| --- | --- | --- | --- | --- |
| CRISP-DM | End-to-end data mining, 6 phases | Business understanding | Deployment | Yes, both |
| DASC-PM | Structured data science project workflow | Data problem definition | Results (not detailed) | Not detailed in the lecture |
| Big Data Analytics Life Cycle | Large-scale analytics workflow, 9 stages | Business case evaluation | Utilisation of results | Yes, ends with use |
| SEMMA | Analytical and modelling steps of data mining, 5 steps | Sample | Assess | No business understanding, no deployment |

:::note Correction
CRISP-DM has business understanding first and deployment last. SEMMA is the one with neither. With SEMMA, define the business problem before Sample and plan deployment after Assess.
:::

- DASC-PM: first three steps are data problem definition, data collection, data preparation; the rest are not listed in the course.

### CRISP-DM, six phases with the bank fraud example

```mermaid
flowchart LR
  A["1 Business<br/>understanding"] --> B["2 Data<br/>understanding"]
  B --> C["3 Data<br/>preparation"]
  C --> D["4 Modelling"]
  D --> E["5 Evaluation"]
  E --> F["6 Deployment"]
  E -. "goal not met:<br/>go back" .-> A
  D -. "need better<br/>features" .-> C
```

| Phase | What happens | Bank fraud example |
| --- | --- | --- |
| 1 Business understanding | Identify the problem, objectives and what success means | Detect fraudulent transactions |
| 2 Data understanding | Collect initial data, explore, examine variables, find patterns and quality problems | Amount, location, timestamp, customer history |
| 3 Data preparation | Clean and transform; feature engineering: missing values, duplicates, inconsistent records, select features | Remove duplicates, standardise timestamps |
| 4 Modelling | Select and train algorithms | Random forest classifier |
| 5 Evaluation | Check performance against the objective | Precision, recall, accuracy, F1 |
| 6 Deployment | Integrate into the real application or process | Connect to transaction processing |

### SEMMA, five steps with the 10 million records example

```mermaid
flowchart LR
  S["Sample"] --> E["Explore"] --> Mo["Modify"] --> Md["Model"] --> A["Assess"]
  A -. "results not satisfactory:<br/>return to earlier stages" .-> S
```

| Step | What happens | Example |
| --- | --- | --- |
| Sample | Take a representative subset | 10 million transaction records, do not use all |
| Explore | Discover patterns and trends; histogram, correlation analysis | Some customers have not purchased for months |
| Modify | Fill missing values, convert categorical (city, card type) to numeric, create features | A feature for a number of days |
| Model | Apply a statistical or ML algorithm | Logistic regression or random forest |
| Assess | Evaluate on test data: accuracy, precision, recall, F1; go back if not satisfactory | |

### The nine-stage life cycle (named here, detailed in chapter 5)

```mermaid
flowchart LR
  S1["1 Business case<br/>evaluation"] --> S2["2 Data<br/>identification"] --> S3["3 Acquisition<br/>and filtering"] --> S4["4 Data<br/>extraction"] --> S5["5 Validation<br/>and cleansing"] --> S6["6 Aggregation and<br/>representation"] --> S7["7 Data<br/>analysis"] --> S8["8 Data<br/>visualisation"] --> S9["9 Utilisation of<br/>results"]
```

### Metrics by hand: the fraud classifier

Test set of 1,800 transactions with 103 fraud; 86 flagged.

| Count | Value |
| --- | --- |
| TP, FP, FN, TN | 33, 53, 70, 1,644 (sum 1,800) |
| Precision | 33 / 86 = 0.3837 |
| Recall | 33 / 103 = 0.3204 |
| Accuracy | 1,677 / 1,800 = 0.9317 |
| F1 | 0.3492 |
| Never-flag baseline accuracy | 1,697 / 1,800 = 0.9428 |

The surprise: the model's accuracy (0.9317) is below the never-flag baseline (0.9428).

| Threshold | TN, FP, FN, TP | Precision | Recall | Accuracy | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 1,644, 53, 70, 33 | 0.3837 | 0.3204 | 0.9317 | 0.3492 |
| 0.2 | 1,440, 257, 41, 62 | 0.1944 | 0.6019 | 0.8344 | 0.2938 |

- Lowering the threshold raises recall (62 of 103 caught) and lowers precision, accuracy and F1. Which setting is better is a business decision.

| Demo number | Value |
| --- | --- |
| Rows, fraud, rate | 6,000, 342, 0.057 |
| Amount, fraud against legitimate | 137.44 against 49.29 |
| Distance from home | 20.99 km against 9.48 km |
| Missing amounts filled with median | 120 |
| Train, test, fraud in test | 4,200, 1,800, 103 |
| Deployment probabilities | 0.0 (small, nearby, daytime) and 0.895 (900 purchase, 3 hours, 120 km, 9 recent) |

### Traps

- Skipping business understanding: you cannot say whether evaluation passed.
- Trusting accuracy when classes are rare; compare against a baseline.
- Treating the phases as a straight line.
- Evaluating on training data; assess on test data.
- Mixing up CRISP-DM and SEMMA.

## Chapter 5: Big data analytics life cycle and the cardiac surgery case

Chapter: [Analytics life cycle and case study](/docs/bits/api-driven-cloud-architecture/session-4/analytics-life-cycle-and-case-study).

### The nine stages

<Infographic src="/img/bits-api/s4-analytics-life-cycle-stages.jpeg" alt="Nine stages in order from Business Case Evaluation to Utilization of Analysis Results, with dashed loops at Data Analysis and a dashed arrow from Data Visualization back to Data Analysis" caption="Follow the solid arrows from stage 1 to stage 9, then find the dashed loops at stage 7 and the return from stage 8." />

- A structured process that converts a large amount of raw data into meaningful insights and practical decisions; the first stage is business case evaluation and the last is utilisation.
- Loops: stage 7 repeats until the model is good enough; stage 8 sends you back to stage 7.

### Who does what

| Stage | What happens | Owner |
| --- | --- | --- |
| 1 Business case evaluation | Define problem, objective, stakeholders, KPIs, expected benefits | Cardiologists, surgeons, administrators |
| 2 Data identification | Find sources: EHRs, pre-operative, intra-operative, post-operative data, history, lifestyle | Data architect |
| 3 Data acquisition and filtering | Collect from EHR and databases; optional first filter (drop incomplete records, one date format) | Data engineer |
| 4 Data extraction | Pull needed fields: age, gender, comorbidities, surgery details, recovery indicators | Data engineer |
| 5 Data validation and cleansing | Treat outliers, impute missing values, normalise numbers, encode categories | Data analyst |
| 6 Data aggregation and representation | Combine sources into one dataset per patient; engineer features such as risk scores | Data architect, data scientist |
| 7 Data analysis | EDA (univariate, bivariate, multivariate); build SVM, random forest or ANN; evaluate | Data scientist |
| 8 Data visualisation | Charts, graphs, dashboards (Python, Tableau, Power BI); evaluate with accuracy, precision, recall, F1 | Data scientist, data visualisation engineer |
| 9 Utilisation of results | Deploy in the clinical decision support system; real-time predictions for scheduled patients | ML engineer (deployment), IT team (infrastructure, reliability), clinical staff (interpret, decide), business or intervention team or programme director (own the use) |

- Results are useful only when integrated into real decisions and workflows.

### Key terms

| Term | Meaning |
| --- | --- |
| Stakeholder | Person who cares about or is affected by the outcome |
| KPI | Number that shows whether the project succeeded |
| EHR | Electronic health record |
| Binary classification | One of exactly two classes: 0 survived, 1 did not; just an encoding |
| Feature | One input column |
| Imputation | Filling a missing value with an estimate, such as the median |
| SVM | Learns a decision boundary that separates the classes |
| Random forest | Combines many decision trees |
| ANN | Artificial neural network; learns relationships between patient characteristics and outcome |

### The case: predict 30-day survival after cardiac surgery

- Hospital operates on 1000 patients; some recover, some do not. Goal: identify high-risk patients, plan monitoring, improve patient management and reduce mortality.
- Data needed: age, previous heart disease, blood pressure (BP), cholesterol, surgery duration and more.
- KPIs: reduction in the post-operative mortality rate; improved patient management.
- Why stage 1 first: a team that skips it may build an accurate model that predicts the wrong thing (a complication instead of survival).

### Metrics by hand: 100 patients, 10 do not survive

| Count or measure | Value |
| --- | --- |
| Lazy model (predict survived for all) | accuracy 0.90, recall 0 |
| Real model flags | 12: TP 6, FP 6, FN 4, TN 84 |
| Accuracy | (6 + 84) / 100 = 0.90 |
| Precision | 6 / 12 = 0.50 |
| Recall | 6 / 10 = 0.60 |
| F1 | 2 x 0.50 x 0.60 / 1.10 = 0.545 |

### Demo numbers

| Item | Value |
| --- | --- |
| Stages 2 to 5 | 612 pre-op rows, 600 intra-op rows; 600 after duplicates (12 duplicated); 9 columns |
| Impossible ages, missing | 7 impossible (4 set to -1, 3 set to 140); missing age 7, systolic_bp 25, surgery_minutes 30; 0 missing cells left |
| Stages 6 and 7 | Shape (1200, 9); risk_score mean 13.81; 1,073 survived, 127 died (about 10.6 per cent) |
| Exploration | Mean age 63.2, std 10.5; corr(age, died) 0.249; death rate 0.38 with four comorbidities and complications (very few patients) |
| Test set | 360 patients, 38 deaths |
| Always predict survived | accuracy 0.894 |

| Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| SVM | 0.894 | 0.500 | 0.053 | 0.095 |
| Random forest | 0.908 | 0.692 | 0.237 | 0.353 |
| Neural net | 0.889 | 0.458 | 0.289 | 0.355 |

| Alert cut | Flagged | Deaths caught of 38 | Precision |
| --- | --- | --- | --- |
| 0.5 | 13 | 9 | 0.69 |
| 0.3 | 43 | 15 | 0.35 |
| 0.2 | 73 | 27 | 0.37 |
| 0.1 | 123 | 34 | 0.28 |

- Feature importance: risk_score 0.221, surgery_minutes 0.160, age 0.156, cholesterol 0.130.
- Before-surgery model (drops complications and icu_days): recall 0.263, precision 0.667.

### Traps

- Starting with the algorithm instead of stage 1.
- Trusting accuracy on imbalanced classes: the SVM equals the do-nothing baseline of 0.894 with recall 0.053.
- Rushing the cleaning; duplicates, impossible ages and mixed dates leak forward.
- Target leakage: post-operative fields (complications, ICU stay) cannot be features of a before-surgery model.
- Stopping at the model instead of stage 9.

## Chapter 6: DataOps introduction

Chapter: [DataOps introduction](/docs/bits/api-driven-cloud-architecture/session-4/dataops-introduction).

### What and why

- DataOps = data operations: an approach to manage data pipelines combining automation, collaboration, and continuous testing and monitoring.
- Why: collecting, cleaning, transforming, validating and storing customer data from many sources by hand causes delays and errors; DataOps automates and continuously monitors, so delivery is faster, more reliable and easier to manage.

```mermaid
flowchart LR
  S["Several sources"] --> A["Collect"] --> B["Clean"] --> T["Transform"] --> V["Validate"] --> R["Store"] --> N["Analyst"]
  M["Without DataOps: every arrow is manual<br/>so delays and errors"] -.-> A
  O["With DataOps: automated and<br/>continuously monitored"] -.-> A
```

### DevOps against DataOps

| | DevOps | DataOps |
| --- | --- | --- |
| Focus | Reliable software delivery | Reliable data delivery and processing of data |
| What can change | The code | The code and the data |
| What a green deployment proves | The software was shipped | Nothing about the data |

- House price example: the code may be correct, yet data has missing values, a changed format, duplicates, and prices change over time.
- DevOps order: write code, test, deploy.

### Five challenges of adapting DevOps to data science

| # | Challenge | Detail |
| --- | --- | --- |
| 1 | Data science is exploratory | Experiments with features, algorithms, pre-processing; no fixed requirements |
| 2 | Data collection is dynamic | Website, mobile app, physical store; a format change breaks the pipeline |
| 3 | Data cleansing is required | Missing values, duplicates, wrong formats, negative age |
| 4 | Data exploration has three analysis types | Univariate: one variable (age). Bivariate: two (age and income). Multivariate: three or more (age, income, spending) |
| 5 | Reproducibility is difficult | Depends on code, data version, packages, configuration, infrastructure |

### Four phases of the data flow

```mermaid
flowchart LR
  I["1 Ingestion:<br/>bring data in"] --> T["2 Transformation:<br/>standard format"] --> P["3 Processing:<br/>filter, join, aggregate"] --> A["4 Analysis:<br/>patterns, insight, prediction"]
  M["DataOps automates and monitors every phase"] -.-> I
  M -.-> A
```

- Retail example: collect yesterday's transactions every morning, clean, calculate revenue, update the dashboard.

### Five operating principles

| # | Principle | Detail |
| --- | --- | --- |
| 1 | Collaboration | Engineers, data producers, analysts share responsibility and ownership; no blaming |
| 2 | Automation | Collection, validation, pipeline execution, monitoring |
| 3 | Quality built in | Checks throughout, not only at the end; reject negative records |
| 4 | Fast feedback | Detect and report errors quickly; alert for a failed 3 a.m. job; surface anomalies |
| 5 | Continuous improvement | Study failures, performance metrics and bottlenecks |

### Six-stage life cycle

```mermaid
flowchart LR
  P["1 Plan"] --> D["2 Develop"] --> I["3 Integrate"] --> R["4 Release"] --> O["5 Operate"] --> M["6 Improve"]
  M -->|"new requirements, changed data"| P
```

| # | Stage | What happens |
| --- | --- | --- |
| 1 | Plan | Identify the business problem, expected data and success criteria (daily sales report ready before 8 a.m.) |
| 2 | Develop | Write transformations, validation logic and automated tests |
| 3 | Integrate | Version control (Git) for code, configuration and schemas |
| 4 | Release | Deploy to a more controlled environment |
| 5 | Operate | Scheduled jobs run, performance monitored, failures answered |
| 6 | Improve | Analyse incidents and metrics, make the pipeline more efficient |

- The names "operate" and "improve" are the usual labels added for this site; the course only names the first four.
- The cycle is continuous: new requirements, changing data.

### Team roles

| Role | What they do |
| --- | --- |
| Data producers | Generate the data and explain its meaning |
| Data engineers | Build ingestion and transformation pipelines |
| Data scientists | Develop experiments and ML models |
| Analytics engineers | Prepare trusted, tested analytical data sets |
| DevOps or platform engineers | Manage the automation infrastructure |
| Security teams | Protect the data and enforce policies |

- Bank fraud example: data engineers collect transactions, data scientists build the model, platform teams deploy it, security teams protect customer information. A team sport.

### Definitions

- Gartner: a collaborative data management practice that improves communication, integration and automation of data flows; a more disciplined engineering practice applied to the complete data cycle.
- DataKitchen: agile plus lean thinking plus data analytics plus DevOps.

```mermaid
flowchart TB
  A["Agile"] --> X["DataOps<br/>(DataKitchen)"]
  L["Lean thinking"] --> X
  D["DevOps"] --> X
  N["Data analytics"] --> X
```

| Component | Contribution |
| --- | --- |
| Agile | Small iterations, feedback each time, business value first (short sprints) |
| Lean thinking | Reduce waste, delays, unnecessary work and bottlenecks; process only the changed 2 GB of 100 GB |
| DevOps | Automation, CI/CD, monitoring, continuous delivery |
| Data analytics | Convert data into knowledge, four types below |

| Analytics type | Question | Example |
| --- | --- | --- |
| Descriptive | What has happened? | Sales decreased by 20% |
| Diagnostic | Why did it happen? | A product was out of stock |
| Predictive | What might happen? | Next month's sales |
| Prescriptive | What should we do? | Increase the inventory for that product |

### Formulas and numbers

$$
\frac{\text{changed data}}{\text{all data}} = \frac{2}{100} = 0.02 = 2\%
$$

In words: process 2 percent of the data and save 98 percent of the work.

| Item | Value |
| --- | --- |
| Manual routine | 3 sources times 20 minutes = 60 minutes each morning |
| Incremental processing | 2 GB read instead of 100 GB |
| Quality pipeline | 7 ingested, 4 rejected (ids 2, 3, 4, 6: age -5, missing amount, duplicate, bad date), 3 accepted |
| Revenue after checks | north 180.0 (120 + 60), south 200.0, total 380.0, best store south |
| Rejection rate, alert limit | 57.1%, 25% (alert fires) |
| Partition runs | Run 1: 100 of 100; run 2: 0 of 100; run 3: 2 of 100 (day-017, day-064) |
| Exploration | 500 customers; age mean 43.3, median 43, range 18 to 69; cities Delhi 181, Chennai 165, Pune 154 |
| Correlations | age and income 0.865; spending with income 0.788, with age 0.673 |
| Income by age band | 41548, 54670, 72225 |

### Traps

- A green deployment does not mean correct data.
- Checking quality only at the end counts bad records in revenue.
- Reprocessing everything every night wastes 98% of the work at 2 GB of 100 GB.
- A silent 3 a.m. failure; send an alert.
- DataOps is a team sport, not one person's job.
- The DataKitchen and Gartner definitions are as taught; originals were not opened. Later topics (Prefect, REST APIs, CI/CD deployment, governance) are only named.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name the four steps of the big data workflow in order.</summary>

Collection, storage, processing and analysis; analytics then interprets the results for decisions.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A bank checks every card payment within milliseconds. Which V is this?</summary>

Velocity.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> Classify a SQL orders table, an XML invoice and a chest scan.</summary>

Structured, semi-structured and unstructured.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A factory has 10,000 sensors at one reading per second. How many readings in 7 days?</summary>

864,000,000 per day, so 6,048,000,000 in 7 days.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why did the naive hour-0 mean (44.81) differ from the cleaned one (44.57)?</summary>

30 missing readings and an impossible 900 were injected. Dropping values outside 0 to 200 gave 44.57, close to the true 44.53. This is veracity.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Argue for aggregating per-second pollution data to hourly averages, and name the risk.</summary>

It shrinks the data by a factor of 3,600 and removes second-level noise. The risk is that averaging hides short spikes, and dirty readings distort the average unless cleaned first.

</details>

<details>
<summary><strong>Q7 (Easy).</strong> Give the four definitions of data science in a few words.</summary>

The study of data; uncovering insights and trends; translating data into a story; the whole life cycle from collection to insight.

</details>

<details>
<summary><strong>Q8 (Easy).</strong> How do AI, ML, deep learning and data science relate?</summary>

Deep learning sits inside ML, which sits inside AI. Data science overlaps all three and aims at knowledge from data.

</details>

<details>
<summary><strong>Q9 (Medium).</strong> In the demo, phones fell 30 percent but the total fell only 12.5 percent. What does this teach?</summary>

The fall hides in one product (phones -30.0, audio +1.3, laptops -0.5), first visible in September. Tell the story: which product, since when. No ML was needed.

</details>

<details>
<summary><strong>Q10 (Stretch).</strong> The churn model scored 0.733 against 0.673 for always predicting stay. What would you check before trusting it?</summary>

Class balance (32.7 percent churn), whether accuracy is the right measure, whether it was tested on unseen customers, and the descriptive rules, which already separate the groups.

</details>

<details>
<summary><strong>Q11 (Easy).</strong> What do E, T and L stand for, and where does each happen?</summary>

Extract from the data source, Transform in the staging area, Load into the data warehouse. BI reads from the warehouse.

</details>

<details>
<summary><strong>Q12 (Easy).</strong> Name the five sources of hidden technical debt.</summary>

Data dependencies, configuration complexity, model dependencies, monitoring requirements, pipeline complexity.

</details>

<details>
<summary><strong>Q13 (Medium).</strong> Accuracy fell from 0.854 to 0.173 while the fraud rate moved only from 0.482 to 0.471. What does this show?</summary>

The link between features and fraud flipped while the mix stayed the same. Monitor accuracy against ground truth as well as inputs.

</details>

<details>
<summary><strong>Q14 (Medium).</strong> Why can an accurate hospital model still fail?</summary>

If it takes hours it fails speed; if it uses inaccurate data it fails reliability. Balance accuracy, speed, reliability, scalability and usefulness.

</details>

<details>
<summary><strong>Q15 (Stretch).</strong> Why can a churn project with a deep neural network fail?</summary>

The top of the hierarchy of needs rests on collection, storage, cleaning and aggregation. Missing or inconsistent customer, transaction or subscription data defeats any model.

</details>

<details>
<summary><strong>Q16 (Easy).</strong> List the six CRISP-DM phases.</summary>

Business understanding, data understanding, data preparation, modelling, evaluation, deployment.

</details>

<details>
<summary><strong>Q17 (Easy).</strong> What do the letters of SEMMA stand for?</summary>

Sample, Explore, Modify, Model, Assess.

</details>

<details>
<summary><strong>Q18 (Medium).</strong> A model flags 40 transactions, 10 are fraud, and 50 frauds exist. Precision and recall?</summary>

Precision 10 / 40 = 0.25; recall 10 / 50 = 0.20.

</details>

<details>
<summary><strong>Q19 (Medium).</strong> Why did accuracy fall from 0.9317 to 0.8344 when the threshold went from 0.5 to 0.2?</summary>

False positives rose from 53 to 257. Recall rose from 0.3204 to 0.6019 (62 of 103 frauds caught), which may be worth it if a missed fraud costs more.

</details>

<details>
<summary><strong>Q20 (Stretch).</strong> Which methodology lacks business understanding and deployment, and what do you add?</summary>

SEMMA. Add a business-understanding step before Sample and a deployment and monitoring step after Assess, or use CRISP-DM.

</details>

<details>
<summary><strong>Q21 (Easy).</strong> How many stages does the analytics life cycle have, and which are first and last?</summary>

Nine: business case evaluation first, utilisation of analysis results last.

</details>

<details>
<summary><strong>Q22 (Medium).</strong> A model flags 20 of 200 patients, 8 die, 12 deaths missed. Find precision, recall, accuracy.</summary>

TP 8, FP 12, FN 12, TN 168. Precision 0.40, recall 0.40, accuracy 0.88.

</details>

<details>
<summary><strong>Q23 (Medium).</strong> Who owns stages 2, 3 to 4, 5 and 7?</summary>

Stage 2 data architect; stages 3 and 4 data engineer; stage 5 data analyst; stage 7 data scientist.

</details>

<details>
<summary><strong>Q24 (Stretch).</strong> The SVM scored accuracy 0.894 and recall 0.053. Is it good?</summary>

No. Always predicting survived also scores 0.894. The SVM found 2 of 38 deaths. Use recall, precision and F1.

</details>

<details>
<summary><strong>Q25 (Stretch).</strong> Why drop complications and ICU days from a before-surgery model?</summary>

They are known only after the operation, so using them is target leakage. Without them recall was 0.263 and precision 0.667.

</details>

<details>
<summary><strong>Q26 (Easy).</strong> List the four DataOps phases and the five operating principles.</summary>

Ingestion, transformation, processing, analysis. Collaboration, automation, quality built in, fast feedback, continuous improvement.

</details>

<details>
<summary><strong>Q27 (Medium).</strong> A 100 GB data set has 2 GB changed. What does incremental processing save, and which DataKitchen part is it?</summary>

It processes 2% and saves 98%. It is lean thinking.

</details>

<details>
<summary><strong>Q28 (Medium).</strong> Name the six DataOps life-cycle stages.</summary>

Plan, develop, integrate, release, operate, improve.

</details>

<details>
<summary><strong>Q29 (Stretch).</strong> Sales fell 20%. Give a question for each of the four analytics types.</summary>

Descriptive: by how much and where. Diagnostic: why (a product was out of stock). Predictive: next month's sales. Prescriptive: increase the inventory.

</details>

<details>
<summary><strong>Q30 (Stretch).</strong> In the quality pipeline 4 of 7 rows were rejected. What happens and which principle applies?</summary>

The rejection rate is 57.1%, above the 25% limit, so an alert fires. Quality built in and fast feedback.

</details>

## Where to go next

Start again from [Big data and the five Vs](/docs/bits/api-driven-cloud-architecture/session-4/big-data-and-the-five-vs) for a full read, or open [DataOps introduction](/docs/bits/api-driven-cloud-architecture/session-4/dataops-introduction) for the last chapter.
