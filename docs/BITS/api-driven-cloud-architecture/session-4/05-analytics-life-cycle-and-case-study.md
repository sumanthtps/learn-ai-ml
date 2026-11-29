---
id: bits-api-s4-analytics-life-cycle-and-case-study
title: "Big Data Analytics Life Cycle and the Cardiac Surgery Case Study"
sidebar_label: "5 · Analytics life cycle and case study"
sidebar_position: 5
slug: /bits/api-driven-cloud-architecture/session-4/analytics-life-cycle-and-case-study
description: "The nine stages of the big data analytics life cycle, followed through a hospital case that predicts 30-day survival after cardiac surgery with SVM, random forest and a neural network, with a synthetic end-to-end demo."
tags: [bits, api, data-science, analytics-life-cycle, classification, case-study]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS S1-26_AIMLCZG549, Lecture 4 (big data and data science)

**In one line.** Predicting who will survive surgery is not one step of training a model: it is nine stages, from agreeing the goal with doctors to putting the prediction in front of them, and every stage has an owner.

:::tip Before you start
- You should know the shape of a data science project and the named process models: [Data science methodologies](/docs/bits/api-driven-cloud-architecture/session-4/data-science-methodologies).
- You should know what machine learning is and why classification is one of its tasks: [Data science and AI](/docs/bits/api-driven-cloud-architecture/session-4/data-science-and-ai).
- Reading time about 30 minutes, plus 5 minutes to run the demos.
- After this chapter you can name the nine stages in order, say what each produces and who owns it, frame a yes/no prediction as binary classification, and read accuracy, precision, recall and F1 without being fooled by a high accuracy.
:::

## In 30 seconds

Imagine a hospital that operates on 1000 heart patients a year. Some recover. Some develop complications. The hospital wants to know, before the operation, which patients are most at risk, so that nurses can watch them more closely. A team of data scientists could grab some records and train a model, but a model nobody asked for helps nobody. The big data analytics life cycle is the checklist that stops this: agree the goal, find the data, collect it, pick the fields, clean it, combine it, build and test the model, show the results, and finally use them in the ward. Think of it as a relay race. Each runner is good at one leg, and the baton is the data.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Life cycle | An ordered set of stages that takes raw data to a decision | Nine stages, from business case to using the results |
| Stakeholder | A person who cares about the outcome or is affected by it | Cardiologist, surgeon, hospital administrator |
| KPI (key performance indicator) | A number that tells you whether the project succeeded | Post-operative mortality rate |
| EHR (electronic health record) | The hospital's digital patient file | Age, blood pressure, ICU stay |
| Binary classification | Predicting one of exactly two classes | 0 survived, 1 did not survive |
| Feature | One input column of a model | Age, surgery duration |
| Imputation | Filling a missing value with a sensible estimate | Replace a missing blood pressure by the median |
| Precision, recall | Of the patients flagged, how many were right; of the real cases, how many were found | Flag 12, 6 right, 10 real: precision 0.5, recall 0.6 |
| F1 score | One number that balances precision and recall | 0.545 for the pair above |

## The big picture

The nine stages run in a line, with loops where the work repeats. Read the figure from the top left: stages 1 to 5 run down the first column, then the curved arrow carries the data over to stage 6 at the top of the second column. Stage 4, Data Extraction, is the one highlighted in orange. Stage 7, Data Analysis, has two dashed arrows looping around it, because analysis is repeated until the model is good enough. Stage 8, Data Visualization, has a dashed arrow back up to Stage 7, because what the charts reveal sends you back to analysis.

<Infographic src="/img/bits-api/s4-analytics-life-cycle-stages.jpeg" alt="Nine stages in order: Business Case Evaluation, Data Identification, Data Acquisition and Filtering, Data Extraction (highlighted), Data Validation and Cleansing, Data Aggregation and Representation, Data Analysis with dashed loops on both sides, Data Visualization with a dashed arrow back to Data Analysis, and Utilization of Analysis Results" caption="Follow the solid arrows from Stage 1 to Stage 9, then find the dashed ones: they are the loops at Stage 7 and the return from Stage 8." />

## The idea in plain words

- The big data analytics life cycle is a structured process for converting a large amount of raw data into meaningful insights and practical decisions.
- There are 9 stages. The first is business case evaluation and the last is the utilisation of the results.
- It is a high-level cycle: a structured methodology to collect, process, analyse and utilise a large data set.
- The point of the life cycle is to ensure that the data is transformed into meaningful insights that support decision making.

In the previous chapter the named methods (CRISP-DM, SEMMA and others) were compared. This life cycle is the one used for the rest of this chapter, because it is written for large data and ends with use, not with a model.

## The nine stages in one sentence each

1. **Business case evaluation.** What is the problem that needs to be solved? We define the problem and the objectives.
2. **Data identification.** We identify the required data resources.
3. **Data acquisition and filtering.** Once the data is identified, we collect it and filter it for the first time.
4. **Data extraction.** We extract the relevant fields.
5. **Data validation and cleansing.** We check the data quality and improve it.
6. **Data aggregation and representation.** The data from several sources is combined into one dataset.
7. **Data analysis.** We analyse the data and develop the models.
8. **Data visualisation.** What was analysed is presented using charts or dashboards.
9. **Utilisation of analysis results.** The findings are applied to real-world problems.

```mermaid
flowchart LR
  A["1 Business case"] --> B["2 Identify data"] --> C["3 Acquire and filter"] --> D["4 Extract fields"] --> E["5 Validate and clean"]
  E --> F["6 Aggregate and represent"] --> G["7 Analyse and model"] --> H["8 Visualise"] --> I["9 Use the results"]
  G -.->|"repeat until good enough"| G
  H -.->|"insight sends you back"| G
```

This Mermaid flow only restates the order for quick reference. The picture above is the figure to learn.

## The case: predicting patient survival after cardiac surgery

The next part is a case study with two things in it. The **case** is "Predicting Patient Survival After Cardiac Surgery Using Classification Models". The **process** is the big data analytics life cycle, which will be used to solve it.

### The problem

- Suppose a hospital wants to perform surgery. Some patients will recover, while some may develop complications.
- The hospital wants to develop a machine learning model that can predict whether a patient will survive or not.
- That prediction can help the doctors identify who the high-risk patients are, so that they can plan monitoring.

### The data we need

- We are predicting patient survival, so the hospital has to collect different information: the age of the patient, whether the patient previously had heart disease, the blood pressure (BP), the cholesterol, the surgery duration and so on.
- The model will learn the relationship between the patient characteristics and the historical outcomes.

### Why this is classification

- This is a classification problem, because there are two possible outcomes.
- Class 0 is a patient who survived. Class 1 is a patient who did not survive.
- Because the model predicts one of two categories, we call it **binary classification**. There are two labels, 0 and 1.
- 0 and 1 are just an encoding. They are one possible encoding, not a law: you could write 1 for survived and 0 for not, as long as you keep it fixed.

### Which algorithm

Because it is a classification problem, several algorithms are candidates.

- **SVM (support vector machine).** It learns a decision boundary that separates the classes.
- **Random forest.** It classifies the patients by combining many decision trees.
- **ANN (artificial neural network).** It learns the relationships between the patient characteristics and the survival outcome.
- Whichever is used, the model may have to learn that a certain combination of age, existing medical condition and surgical factors carries a certain risk. It learns the risk from these factors.

### How the life cycle applies

1. Define the clinical problem.
2. Identify and collect the patient data.
3. Extract the relevant information.
4. Clean and combine the records.
5. Build a classification model.
6. Evaluate it.
7. Visualise the findings.
8. Apply the results to the clinical decision.

The outcome is a model that estimates the likelihood of survival. The purpose of the case study is that we are not just training a machine learning algorithm: it is a complete process, from identifying the problem to its practical utilisation.

## Worked example, step by step

Before the stages, one small calculation that explains the metrics used in stage 7. Take 100 patients, of whom 10 do not survive (class 1).

1. **A lazy model.** It predicts "survived" for everyone. It is right for the 90 who survive and wrong for the 10 who do not. Accuracy is $90/100 = 0.90$. It catches 0 of the 10 who needed attention, so recall is 0.
2. **A real model.** It flags 12 patients as high risk. Of those 12, 6 really die and 6 survive. So it also misses 4 who die. The four counts are $TP = 6$ (flagged and died), $FP = 6$ (flagged but survived), $FN = 4$ (not flagged but died) and $TN = 84$ (not flagged and survived).
3. **Accuracy** is the share of all predictions that are right:

$$
\text{accuracy} = \frac{TP + TN}{TP + TN + FP + FN} = \frac{6 + 84}{100} = 0.90
$$

   In words: count every right call and divide by every call. The lazy model and the real model both score 0.90.
4. **Precision** is, of the patients flagged, how many were right:

$$
\text{precision} = \frac{TP}{TP + FP} = \frac{6}{12} = 0.50
$$

   In words: when the alarm rings, how often is it real.
5. **Recall** is, of the patients who really died, how many were found:

$$
\text{recall} = \frac{TP}{TP + FN} = \frac{6}{10} = 0.60
$$

   In words: of the real cases, how many did the alarm catch.
6. **F1** balances the two:

$$
F_1 = \frac{2 \times \text{precision} \times \text{recall}}{\text{precision} + \text{recall}} = \frac{2 \times 0.50 \times 0.60}{1.10} = 0.545
$$

   In words: F1 is high only when both precision and recall are high.

The demo later prints exactly this pattern on synthetic patients: an accuracy near 0.89 that hides a recall near zero.

## Stage by stage: the hospital case

Each stage below keeps its objective, its activities and its owners.

### Stage 1: Business case evaluation

- **Objective.** Define the business goal, which is to predict the survival of patients within 30 days after cardiac surgery. This prediction helps identify high-risk patients who may require additional care and monitoring.
- In this stage we understand the problem, define the objectives, define who the stakeholders are and determine how the success of the project will be measured.
- Suppose the hospital performs surgery on 1000 patients. Some will recover while others may not survive. The hospital wants to identify the patients at higher risk. The actual objective is to improve patient management and to reduce mortality.
- **Stakeholders.** Cardiologists, surgeons and hospital administrators are involved in understanding the clinical and operational benefits of the predictive model.
- **KPIs.** Two important ones:
  - **Reduction in the post-operative mortality rate.** The hospital wants to reduce the number of patients who die after surgery. If the mortality rate is decreasing, the hospital may investigate whether it has improved its processes, which has contributed to the reduction.
  - **Improved patient management.** The hospital wants to identify the high-risk patients and provide appropriate monitoring and care for them.
- **How the stage works:** identify the problem, define the objective, identify the stakeholders, define the KPIs and establish the expected benefits.

```mermaid
flowchart LR
  P["Identify the problem"] --> O["Define the objective:<br/>survival within 30 days"] --> S["Identify stakeholders:<br/>cardiologists, surgeons, admins"] --> K["Define KPIs:<br/>mortality rate, patient management"] --> B["Establish expected benefits"]
```

**Why this stage comes first.** Imagine a data science team that starts collecting records and training algorithms without discussing the actual needs. They may build an accurate model that predicts some complication after the surgery. The model is then not fully addressing the problem. Business case evaluation prevents this by making sure everyone understands the same objective before the work begins. That is where the business objective and the technical objective are written down side by side.

### Stage 2: Data identification

- **Objective.** Identify the data sources needed for the analysis.
- **Activities.** The sources include electronic health records (EHRs) with patient demographics, pre-operative health data (for example blood pressure and cholesterol levels), intra-operative data (for example surgery duration and anaesthesia type) and post-operative data (for example complications and ICU stay). Further data such as patient history and lifestyle factors may also be relevant.
- **Role.** Data architect.

### Stage 3: Data acquisition and filtering

- **Objective.** Gather and filter the data necessary for building the predictive model.
- **Activities.** The required data is collected from the hospital's EHR system and other relevant databases. Filtering, which is optional at this stage, is performed to ensure data quality, such as removing incomplete records or formatting all the date records into one particular format.
- **Role.** Data engineer.

### Stage 4: Data extraction

- **Objective.** Extract the necessary data fields from the collected datasets for further analysis.
- **Activities.** Specific fields such as age, gender, comorbidities (other illnesses the patient has), surgery details and recovery indicators are extracted from the broader datasets. This ensures that only the most relevant information for the use case is used for building the model.
- **Role.** Data engineer.

### Stage 5: Data validation and cleansing

- **Objective.** Validate and clean the data to ensure its accuracy and reliability.
- **Activities.** The data goes through a thorough cleansing process. Outliers are identified and treated, missing values are imputed, and data types are normalised and standardised. For example, numerical data such as age and surgery duration may be normalised, while categorical data such as surgery type is encoded.
- **Role.** Data analyst.

### Stage 6: Data aggregation and representation

- **Objective.** Aggregate and represent the data in a way that is suitable for analysis.
- **Activities.** The data from multiple sources (pre-operative, intra-operative and post-operative) is aggregated to create one comprehensive dataset for each patient. Features are engineered, such as risk scores built from several health indicators, which can be used as inputs for the classification models.
- **Roles.** Data architect and data scientist do the aggregation and representation.

### Stage 7: Data analysis

- **Objective.** Perform analysis to build predictive models that classify patient survival.
- **Activities.**
  - Perform exploratory data analysis (EDA), which involves univariate, bivariate and multivariate analysis.
  - Build ML models using classification algorithms such as SVM, random forest and ANN. Any of these can be used.
  - Evaluate the performance of the models using metrics such as accuracy, precision and recall.
- **Role.** Data scientist.

### Stage 8: Data visualisation

- **Objective.** Visualise the results of the analysis to gain insights and communicate the findings.
- **Activities.** Charts, graphs and dashboards. These help stakeholders understand the model's performance and the factors most strongly associated with survival. Tools: Python, Tableau, Power BI.
- Once the data is visualised we also evaluate the model, using accuracy, precision, recall and F1 score, and find out how it is performing.
- **Roles.** Data scientist and data visualisation engineer.

### Stage 9: Utilisation of analysis results

- **Objective.** Apply the results of the analysis in a practical setting to improve decision making.
- **Activities.** The predictive model is deployed inside the hospital's clinical decision support system. Real-time predictions are provided for patients scheduled for cardiac surgery, so that healthcare providers can identify high-risk individuals and take preventive measures such as closer monitoring or additional interventions after surgery.
- So the data is collected and processed, and a trained model estimates the risk. The results are presented to healthcare professionals, and the next step is the care they plan. That is the final step.
- **Roles.**

| Role | What it does at stage 9 |
| --- | --- |
| Machine learning engineer | Manages the deployment |
| IT team | Manages the infrastructure and its reliability |
| Clinical staff | Interpret the prediction and make the decision |
| Business team, intervention team or programme director | Own the use of the result |

- In any data science project, the results are useful only when they are integrated into real decisions and workflows.

### Who does what

| Stage | Owner or owners |
| --- | --- |
| 1 Business case evaluation | Cardiologists, surgeons and administrators agree the goal and KPIs |
| 2 Data identification | Data architect |
| 3 Acquisition and filtering | Data engineer |
| 4 Extraction | Data engineer |
| 5 Validation and cleansing | Data analyst |
| 6 Aggregation and representation | Data architect, data scientist |
| 7 Analysis | Data scientist |
| 8 Visualisation | Data scientist, data visualisation engineer |
| 9 Utilisation | ML engineer, business team, intervention team, clinical staff, IT team |

:::note Added for this site
Many of the people above overlap in a small team. The table says who is responsible for a stage, not that nine different people are needed.
:::

## Code you can run

All demos use a **synthetic** dataset: every patient below is generated by a seeded random number generator. No real patient is involved, and the probabilities were invented for teaching, so none of the numbers say anything about real surgery. The demos were run with Python 3.12, pandas 3.1.1, NumPy 2.5.5 and scikit-learn 1.9.1 on 26 November 2026.

### Stages 2 to 5: identify, acquire, extract and clean

First we build three small source tables (pre-operative, intra-operative) and spoil them on purpose: missing values, impossible ages, duplicate rows and two date formats. Then we walk them through stages 2 to 5 and print how many rows each step touches.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 600
ids = np.arange(1, n + 1)
age = rng.normal(64, 11, n).round()
pre = pd.DataFrame({
    "patient_id": ids,
    "age": age,
    "sex": rng.choice(["F", "M"], n),
    "systolic_bp": rng.normal(135, 18, n).round(),
    "cholesterol": rng.normal(210, 35, n).round(),
    "comorbidities": rng.poisson(1.4, n),
    "smoker": rng.choice(["yes", "no"], n, p=[0.3, 0.7]),
})
intra = pd.DataFrame({
    "patient_id": ids,
    "surgery_minutes": rng.normal(210, 45, n).round(),
    "anaesthesia": rng.choice(["general", "regional"], n, p=[0.85, 0.15]),
    "surgery_date": pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D"),
})
pre.loc[rng.choice(n, 25, replace=False), "systolic_bp"] = np.nan
pre.loc[rng.choice(n, 4, replace=False), "age"] = -1
pre.loc[rng.choice(n, 3, replace=False), "age"] = 140
intra.loc[rng.choice(n, 30, replace=False), "surgery_minutes"] = np.nan
intra["surgery_date"] = intra["surgery_date"].dt.strftime("%Y-%m-%d")
mixed = rng.choice(n, 100, replace=False)
intra.loc[mixed, "surgery_date"] = pd.to_datetime(intra.loc[mixed, "surgery_date"]).dt.strftime("%d/%m/%Y")
pre = pd.concat([pre, pre.sample(12, random_state=1)])
print("stage 2 sources:", len(pre), "pre-op rows,", len(intra), "intra-op rows")

raw = pre.merge(intra, on="patient_id")
print("stage 3 acquired rows:", len(raw))
raw = raw.drop_duplicates("patient_id")
print("stage 3 after removing duplicates:", len(raw))
fmt1 = pd.to_datetime(raw["surgery_date"], format="%Y-%m-%d", errors="coerce")
fmt2 = pd.to_datetime(raw["surgery_date"], format="%d/%m/%Y", errors="coerce")
raw["surgery_date"] = fmt1.fillna(fmt2)
raw = raw.dropna(subset=["surgery_date"])
print("stage 3 dates standardised, rows:", len(raw))

keep = ["patient_id", "age", "sex", "systolic_bp", "cholesterol", "comorbidities",
        "smoker", "surgery_minutes", "anaesthesia"]
data = raw[keep].copy()
print("stage 4 extracted columns:", data.shape[1])

bad_age = (data["age"] < 18) | (data["age"] > 100)
print("stage 5 impossible ages:", int(bad_age.sum()))
data.loc[bad_age, "age"] = np.nan
for col in ["age", "systolic_bp", "surgery_minutes"]:
    print("stage 5 missing", col, int(data[col].isna().sum()))
    data[col] = data[col].fillna(data[col].median())
data["sex"] = (data["sex"] == "M").astype(int)
data["smoker"] = (data["smoker"] == "yes").astype(int)
data["anaesthesia"] = (data["anaesthesia"] == "general").astype(int)
print("stage 5 rows left:", len(data), "missing cells:", int(data.isna().sum().sum()))
```

Output:

```text
stage 2 sources: 612 pre-op rows, 600 intra-op rows
stage 3 acquired rows: 612
stage 3 after removing duplicates: 600
stage 3 dates standardised, rows: 600
stage 4 extracted columns: 9
stage 5 impossible ages: 7
stage 5 missing age 7
stage 5 missing systolic_bp 25
stage 5 missing surgery_minutes 30
stage 5 rows left: 600 missing cells: 0
```

**Reading the output**

- Stage 2 starts with 612 pre-op rows for 600 patients: 12 patient rows were duplicated on purpose.
- Stage 3 merges the sources (612 rows) and removes duplicates by patient identifier (600). It also turns the two date formats into one: no row was lost, because every date could be read in one of the two formats.
- Stage 4 keeps 9 columns. Stage 5 finds 7 impossible ages (4 set to -1 and 3 set to 140) and turns them into missing values, then fills 7 ages, 25 blood pressures and 30 surgery durations with the median. A wrong result would be missing cells left over: here none remain.

**Line by line**

- `pre.sample(12, random_state=1)` appends 12 copies of random patients, simulating a source that sends the same record twice.
- `pd.to_datetime(..., format=..., errors="coerce")` turns text that does not match the format into an empty value instead of an error, so two formats can be tried one after the other with `fillna`.
- The range check `(age < 18) | (age > 100)` marks impossible values before the median is computed, so a 140 does not distort the median.
- Imputing with the median rather than the mean keeps one extreme value from pulling the fill value.
- The three `== ...` lines at the end are the encoding of categorical data into 0 and 1.

### Stage 6 and the first part of stage 7: aggregate, engineer a feature, explore

The next block rebuilds a clean version of the data, this time with the post-operative table and the outcome, merges the three tables into one row per patient, adds a risk score and runs the three kinds of exploratory analysis.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 1200
ids = np.arange(1, n + 1)
pre = pd.DataFrame({
    "patient_id": ids,
    "age": rng.normal(64, 11, n).clip(30, 95).round(),
    "systolic_bp": rng.normal(135, 18, n).round(),
    "cholesterol": rng.normal(210, 35, n).round(),
    "comorbidities": rng.poisson(1.4, n),
})
intra = pd.DataFrame({
    "patient_id": ids,
    "surgery_minutes": rng.normal(210, 45, n).clip(90, 400).round(),
})
risk = (0.06 * (pre["age"] - 64) + 0.5 * pre["comorbidities"]
        + 0.012 * (intra["surgery_minutes"] - 210) + 0.01 * (pre["systolic_bp"] - 135))
post = pd.DataFrame({
    "patient_id": ids,
    "complications": (rng.random(n) < 1 / (1 + np.exp(-(risk - 0.8)))).astype(int),
})
post["icu_days"] = np.where(post["complications"] == 1, rng.integers(3, 12, n), rng.integers(1, 4, n))
p_death = 1 / (1 + np.exp(-(risk + 1.5 * post["complications"] - 4.2)))
post["died_30d"] = (rng.random(n) < p_death).astype(int)

data = pre.merge(intra, on="patient_id").merge(post, on="patient_id")
print("stage 6 aggregated shape:", data.shape)
data["risk_score"] = (data["age"] / 10 + data["comorbidities"] * 2
                      + data["systolic_bp"] / 50 + data["cholesterol"] / 100)
print("stage 6 new feature risk_score, mean %.2f" % data["risk_score"].mean())
print("stage 7 label balance (0 survived, 1 died):")
print(data["died_30d"].value_counts().to_string())
print("univariate: mean age %.1f, std %.1f" % (data["age"].mean(), data["age"].std()))
print("bivariate: corr(age, died_30d) = %.3f" % data["age"].corr(data["died_30d"]))
print("multivariate: death rate by comorbidities and complications")
print(data.groupby(["comorbidities", "complications"])["died_30d"].mean().unstack().round(2).loc[0:4].to_string())
```

Output:

```text
stage 6 aggregated shape: (1200, 9)
stage 6 new feature risk_score, mean 13.81
stage 7 label balance (0 survived, 1 died):
died_30d
0    1073
1     127
univariate: mean age 63.2, std 10.5
bivariate: corr(age, died_30d) = 0.249
multivariate: death rate by comorbidities and complications
complications     0     1
comorbidities            
0              0.01  0.09
1              0.02  0.14
2              0.03  0.23
3              0.08  0.33
4              0.00  0.38
```

**Reading the output**

- Aggregation gives 1200 rows and 9 columns: one row per patient, with pre-operative, intra-operative and post-operative fields.
- 127 of 1200 patients died within 30 days, about 10.6 per cent. That imbalance matters in a moment.
- Univariate: the mean age is 63.2 with a standard deviation of 10.5. Bivariate: age and death have a correlation of 0.249, weakly positive. Multivariate: the death rate rises with comorbidities and rises sharply with complications (0.38 with four comorbidities and complications, against 0.00 for the cell without, a cell with very few patients, so do not trust it).

**Line by line**

- `merge(..., on="patient_id")` is the aggregation step: three tables, one key, one row per patient.
- `risk_score` is the engineered feature the course describes: a weighted combination of several health indicators, built by us for illustration.
- `groupby([...]).mean().unstack()` is the multivariate view: it lays the death rate out as a grid of two variables.

### Stages 7 to 9: three models, the metrics, and a surprise

This block regenerates the same patients, trains the three algorithms named in the case and prints accuracy, precision, recall and F1 for each. It then sweeps the alert cut, prints which features matter and refits a model that uses only information available before surgery.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 1200
ids = np.arange(1, n + 1)
pre = pd.DataFrame({
    "patient_id": ids,
    "age": rng.normal(64, 11, n).clip(30, 95).round(),
    "systolic_bp": rng.normal(135, 18, n).round(),
    "cholesterol": rng.normal(210, 35, n).round(),
    "comorbidities": rng.poisson(1.4, n),
})
intra = pd.DataFrame({
    "patient_id": ids,
    "surgery_minutes": rng.normal(210, 45, n).clip(90, 400).round(),
})
risk = (0.06 * (pre["age"] - 64) + 0.5 * pre["comorbidities"]
        + 0.012 * (intra["surgery_minutes"] - 210) + 0.01 * (pre["systolic_bp"] - 135))
post = pd.DataFrame({
    "patient_id": ids,
    "complications": (rng.random(n) < 1 / (1 + np.exp(-(risk - 0.8)))).astype(int),
})
post["icu_days"] = np.where(post["complications"] == 1, rng.integers(3, 12, n), rng.integers(1, 4, n))
p_death = 1 / (1 + np.exp(-(risk + 1.5 * post["complications"] - 4.2)))
post["died_30d"] = (rng.random(n) < p_death).astype(int)

data = pre.merge(intra, on="patient_id").merge(post, on="patient_id")
data["risk_score"] = (data["age"] / 10 + data["comorbidities"] * 2
                      + data["systolic_bp"] / 50 + data["cholesterol"] / 100)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X = data.drop(columns=["patient_id", "died_30d"])
y = data["died_30d"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
models = {
    "SVM": make_pipeline(StandardScaler(), SVC(random_state=0)),
    "Random forest": RandomForestClassifier(n_estimators=200, random_state=0),
    "Neural net": make_pipeline(StandardScaler(), MLPClassifier((16, 8), max_iter=1500, random_state=0)),
}
print("test patients:", len(y_test), "deaths among them:", int(y_test.sum()))
print("%-14s %8s %9s %7s %6s" % ("model", "accuracy", "precision", "recall", "F1"))
for name, model in models.items():
    pred = model.fit(X_train, y_train).predict(X_test)
    print("%-14s %8.3f %9.3f %7.3f %6.3f" % (name, accuracy_score(y_test, pred),
          precision_score(y_test, pred, zero_division=0), recall_score(y_test, pred),
          f1_score(y_test, pred)))
print("always predict survived: accuracy %.3f" % (1 - y_test.mean()))

rf = models["Random forest"]
prob = rf.predict_proba(X_test)[:, 1]
print("stage 8 recall and precision as the alert cut moves")
for cut in [0.5, 0.3, 0.2, 0.1]:
    flag = prob > cut
    hit = int((flag & (y_test == 1)).sum())
    print("  cut %.1f: flagged %3d, deaths caught %2d of %d, precision %.2f" % (
        cut, int(flag.sum()), hit, int(y_test.sum()), hit / max(int(flag.sum()), 1)))
importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
for name, value in importance.head(4).items():
    print("  %-16s %s %.3f" % (name, "#" * int(round(value * 60)), value))

pre_only = X.drop(columns=["complications", "icu_days"])
Xa, Xb, ya, yb = train_test_split(pre_only, y, test_size=0.3, stratify=y, random_state=0)
pred = RandomForestClassifier(n_estimators=200, random_state=0).fit(Xa, ya).predict(Xb)
print("stage 9 before-surgery model: recall %.3f, precision %.3f" % (
    recall_score(yb, pred), precision_score(yb, pred, zero_division=0)))
```

Output:

```text
test patients: 360 deaths among them: 38
model          accuracy precision  recall     F1
SVM               0.894     0.500   0.053  0.095
Random forest     0.908     0.692   0.237  0.353
Neural net        0.889     0.458   0.289  0.355
always predict survived: accuracy 0.894
stage 8 recall and precision as the alert cut moves
  cut 0.5: flagged  13, deaths caught  9 of 38, precision 0.69
  cut 0.3: flagged  43, deaths caught 15 of 38, precision 0.35
  cut 0.2: flagged  73, deaths caught 27 of 38, precision 0.37
  cut 0.1: flagged 123, deaths caught 34 of 38, precision 0.28
  risk_score       ############# 0.221
  surgery_minutes  ########## 0.160
  age              ######### 0.156
  cholesterol      ######## 0.130
stage 9 before-surgery model: recall 0.263, precision 0.667
```

**Reading the output**

- The test set has 360 patients, of whom 38 died.
- **The surprise.** A model that predicts "survived" for everybody has accuracy 0.894. The SVM scores 0.894 too, with a recall of 0.053 (it found 2 of 38 deaths). The random forest has the best accuracy, 0.908, and the neural net the best recall, 0.289, but both miss most of the deaths. Accuracy alone rewards a model for the majority class.
- Stage 8: lowering the alert cut from 0.5 to 0.1 raises the deaths caught from 9 to 34 of 38, but the number of patients flagged climbs from 13 to 123 and precision drops from 0.69 to 0.28. That is the real choice for the hospital: how many extra patients to monitor in order to catch more of the dangerous cases.
- The most important feature is the engineered `risk_score` (0.221), above surgery duration (0.160) and age (0.156).
- Stage 9: the model that uses only information available before surgery has recall 0.263 and precision 0.667. This matters because complications and ICU stay are known only after the operation.

**Line by line**

- `stratify=y` keeps the same death share in the training and test sets. Without it, a small test set could contain very few deaths.
- `StandardScaler` is inside a pipeline for the SVM and the neural net, because both are sensitive to the scale of the inputs. The random forest does not need it.
- `precision_score(..., zero_division=0)` returns 0 instead of a warning when a model flags nobody.
- `prob > cut` turns a probability into a decision. Moving `cut` is a business choice, not a modelling one.
- `pre_only` drops `complications` and `icu_days`. A model for use before surgery must not see information that exists only afterwards.

:::warning What this demo does not show
The data is synthetic and the outcome depends on only a few variables that we chose, so the numbers show how the metrics behave, not how well any model would do at a real hospital. There is no cross-validation and no hyper-parameter tuning, and one split of one seed was run. A different seed gives different digits. The "stage 9" part only refits a model on fewer columns, it does not deploy one. Deployment is the job of the ML engineer and the IT team.
:::

:::note Added for this site
The course lists post-operative data (complications, ICU stay) among the sources. If the model is used to decide care before surgery, those fields are not yet known, so they must be left out of the features, as the last lines of the demo do. Including them is a form of target leakage: the model sees something that only exists because of the outcome it is predicting.
:::

## Common mistakes

1. **Starting with the algorithm.** It feels productive to open a notebook straight away. The result can be an accurate model of the wrong thing, such as predicting a complication when the hospital needs survival. Do stage 1 first and write down the business objective and the technical objective.
2. **Trusting accuracy on imbalanced classes.** A high accuracy feels like a good model. With about 11 deaths in 100 patients, doing nothing scores 0.89. Report precision, recall and F1, and look at how many deaths are caught.
3. **Skipping or rushing the cleaning.** It feels like a small chore. Impossible ages, duplicates and mixed date formats leak into every later stage. Clean in stage 5, and check the counts as the demo does.
4. **Using information from the future.** Post-operative fields look like helpful features. A model for a decision before surgery cannot see them. List for each feature the moment it becomes known.
5. **Stopping at the model.** A trained model feels like the end. Results matter only when they reach clinical decisions and workflows, which is stage 9.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name the nine stages of the big data analytics life cycle in order.</summary>

Business case evaluation, data identification, data acquisition and filtering, data extraction, data validation and cleansing, data aggregation and representation, data analysis, data visualisation, utilisation of analysis results.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why is predicting survival a binary classification problem, and what do 0 and 1 mean?</summary>

There are exactly two outcomes. The class 0 is a patient who survived and the class 1 is a patient who did not. The numbers are only an encoding: the model predicts one of the two categories.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A model flags 20 patients, 8 of whom die. 12 patients who die were not flagged. There are 200 patients. Compute precision, recall and accuracy.</summary>

$TP = 8$, $FP = 12$, $FN = 12$, and $TN = 200 - 8 - 12 - 12 = 168$. Precision is $8/20 = 0.40$. Recall is $8/(8 + 12) = 0.40$. Accuracy is $(8 + 168)/200 = 0.88$. The accuracy looks good while the model finds only 40 per cent of the deaths.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Which stage prevents a team from building an accurate model of the wrong thing, and how?</summary>

Stage 1, business case evaluation. It defines the problem, the objective, the stakeholders and the KPIs, so that everyone shares the same business and technical objectives before the work begins.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> The demo's random forest has the highest accuracy, but the neural net has the highest recall. Which would you deploy, and what else do you need to know?</summary>

It depends on the cost of a missed death against the cost of an unnecessary alarm, which stage 1 should have settled in the KPIs. If missed high-risk patients are the worst outcome, favour recall and move the alert cut down, accepting lower precision. You would also want cross-validation, several seeds and real data, because the demo ran one split of synthetic data.

</details>

## Go deeper

- The nine stages and the case study come from the course lecture material (BITS S1-26_AIMLCZG549, Lecture 4). No outside source was opened for this chapter.
- The code was run with Python 3.12, pandas 3.1.1, NumPy 2.5.5 and scikit-learn 1.9.1 on 26 November 2026.
- Compare this life cycle with the named methods in [Data science methodologies](/docs/bits/api-driven-cloud-architecture/session-4/data-science-methodologies).

## Check yourself

- I can name the nine stages in order and say what stage 4 and stage 7 produce.
- I can say who owns each stage in the hospital case.
- I can explain why survival prediction is binary classification.
- I can compute precision, recall, accuracy and F1 from four counts.
- I can explain why accuracy 0.89 can mean a useless model.
- I can say why post-operative fields cannot be features of a before-surgery model.

## Where to go next

- Next: [DataOps introduction](/docs/bits/api-driven-cloud-architecture/session-4/dataops-introduction), where the pipeline that feeds stages 3 to 6 is automated, tested and monitored.
- Related: [Data science in practice](/docs/bits/api-driven-cloud-architecture/session-4/data-science-in-practice), for the ETL pipeline and why models in production need more than the model.
