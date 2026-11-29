---
id: bits-api-s4-data-science-methodologies
title: "Data science process and methodologies: CRISP-DM, DASC-PM, the analytics life cycle and SEMMA"
sidebar_label: "4 · Data science methodologies"
sidebar_position: 4
slug: /bits/api-driven-cloud-architecture/session-4/data-science-methodologies
description: "Why a data science project needs a methodology, CRISP-DM walked through with a bank fraud example, a short look at DASC-PM and the big data analytics life cycle, SEMMA, and a fair comparison, with a runnable fraud classifier."
tags: [bits, api, data-science, crisp-dm, semma, methodology]
---

> **Source:** BITS S1-26_AIMLCZG549, Lecture 4 (big data and data science)

**In one line.** A methodology is a defined framework that says which activities to do, in what order and for what purpose, so a data science project does not start by building a model before anyone knows the problem.

:::tip Before you start
- You should know the roles in a project and why a model is only one part of it: [Data science in practice](/docs/bits/api-driven-cloud-architecture/session-4/data-science-in-practice).
- You should know what classification means (predicting one of a few categories) from [Data science, AI and ML](/docs/bits/api-driven-cloud-architecture/session-4/data-science-and-ai).
- Reading time about 25 minutes, plus 5 minutes for the demo.
- After this chapter you can list the four popular methodologies, walk through CRISP-DM with an example, explain SEMMA and its sample, explore, modify, model, assess steps, compute precision, recall, accuracy and F1 by hand, and compare the methodologies correctly.
:::

## In 30 seconds

Think of building a house. You would not start laying bricks before you know who will live in it, what land you have and how much money there is. You would also not hand over the keys without checking the roof. A data science methodology is the building plan: understand the need, look at the materials, prepare them, build, inspect, hand over. Teams that skip the plan often build a clever model for a problem nobody had, on data that was never suitable, and never check whether the result works.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Methodology | A defined framework: what to do, in what order, for what purpose | CRISP-DM |
| CRISP-DM | Cross Industry Standard Process for Data Mining, six phases | Bank fraud project from need to deployment |
| DASC-PM | Data Science Process Model, a structured way to plan and run projects | Problem definition, collection, preparation and so on |
| SEMMA | Sample, Explore, Modify, Model, Assess, from SAS | Work on a sample of 10 million records |
| Feature engineering | Building useful input columns from raw data | Number of days since the last purchase |
| Precision | Of the transactions flagged as fraud, the share that really were | 33 correct flags out of 86 flags |
| Recall | Of the real frauds, the share that were caught | 33 caught out of 103 |
| Accuracy | Share of all predictions that were right | 1,677 right out of 1,800 |
| F1 score | One number that mixes precision and recall | 2 x P x R / (P + R) |

## The big picture

There are four popular methodologies. They all describe the same project journey with different emphasis and different names.

```mermaid
flowchart TB
  M["Data science methodology"] --> A["1. CRISP-DM<br/>end-to-end data mining,<br/>business to deployment"]
  M --> B["2. DASC-PM<br/>structured plan for<br/>data science projects"]
  M --> C["3. Big Data Analytics<br/>Life Cycle<br/>large-scale, 9 stages"]
  M --> D["4. SEMMA<br/>analytical and modelling<br/>steps, from SAS"]
```

## The idea in plain words

A methodology is a plan you follow while you work. The hardest idea here is that **a good methodology is a loop, not a line**. After you evaluate the model, you may find it does not meet the goal. You then go back to earlier steps: better data, a different model, a different definition of success. The worked example and the demo both show that loop.

## Worked example, step by step

A bank has 1,800 test transactions, of which 103 are fraud. A fraud model flags some of them. Do the arithmetic by hand before any code. (These counts are the ones the demo later prints.)

1. **Count the four outcomes.** The model flagged 86 transactions. Of those, 33 were real fraud (true positives, TP) and 53 were legitimate (false positives, FP). It missed 70 real frauds (false negatives, FN). It correctly passed 1,644 legitimate ones (true negatives, TN). Check: 33 + 53 + 70 + 1,644 = 1,800.
2. **Precision** is TP divided by everything flagged: 33 / (33 + 53) = 33 / 86 = 0.3837.
3. **Recall** is TP divided by all real frauds: 33 / (33 + 70) = 33 / 103 = 0.3204.
4. **Accuracy** is the right predictions divided by all: (33 + 1,644) / 1,800 = 1,677 / 1,800 = 0.9317.
5. **F1** mixes precision and recall: 2 x 0.3837 x 0.3204 / (0.3837 + 0.3204) = 0.3492.

$$
F_1 = \frac{2 \times \text{precision} \times \text{recall}}{\text{precision} + \text{recall}}
$$

In words: F1 is a balanced average that is low whenever either precision or recall is low.

Now the surprise. If the bank just labelled every transaction legitimate, it would be right on 1,697 of 1,800, an accuracy of 0.9428. That beats the model's 0.9317. High accuracy can hide a useless model when fraud is rare. This is why the lecture lists precision, recall, accuracy and F1 together.

## Data science process and methodology

- The **data science process (methodology)** is a structured approach used to extract valuable insights from data. It typically involves a series of **iterative steps**.
- This process is widely adopted across industries to tackle complex data-driven problems and build predictive models.
- In data science, a methodology is a structured approach used to solve problems using data.
- **Without a methodology**, a team may build a machine learning model without understanding the problem, without collecting suitable data, or without evaluating the results. A methodology helps organise all these activities.

The popular methodologies listed on the course slide are:

1. **CRISP-DM** (Cross Industry Standard Process for Data Mining).
2. **DASC-PM** (Data Science Process Model).
3. **Big Data Analytics Life Cycle** for data science projects.
4. **SEMMA** (Sample, Explore, Modify, Model, Assess), applied to ML projects.

- These are defined frameworks. Each tells us **what activities to perform, in what order and for what purpose**.

:::note Correction
In the spoken version the second item was called the "data science process model". Its name is the Data Science Process Model, abbreviated DASC-PM, as on the slide.
:::

## CRISP-DM

- CRISP-DM is the **Cross Industry Standard Process for Data Mining**.
- It is a very widely used methodology for organising data science and data mining projects.
- It has five or six steps: business understanding, data understanding, data preparation, modelling, evaluation and deployment.

:::note Added for this site
The lecture says "five or six" because it lists six names. The standard description of CRISP-DM has six phases, which are exactly the six named here. All six are used below.
:::

```mermaid
flowchart LR
  A["1. Business<br/>understanding"] --> B["2. Data<br/>understanding"]
  B --> C["3. Data<br/>preparation"]
  C --> D["4. Modelling"]
  D --> E["5. Evaluation"]
  E --> F["6. Deployment"]
  E -. "goal not met:<br/>go back" .-> A
  D -. "need better<br/>features" .-> C
```

The dotted arrows are the loops. CRISP-DM is iterative, and evaluation can send you back to the very first phase.

### The bank fraud example, phase by phase

1. **Business understanding.**
   - Identify what problem needs to be solved.
   - Once we understand that, the organisation's objectives are defined, and so is what success means.
   - Example: a bank wants to identify fraudulent transactions. That is the business objective: to detect fraud.
2. **Data understanding.**
   - Collect some initial data, explore it, examine the variables, identify patterns and detect quality problems.
   - Example: the bank examines the transaction amount, the location, the timestamp and the customer's transaction history.
3. **Data preparation.**
   - The raw data that was collected is cleaned and transformed into a suitable format.
   - Then **feature engineering**: handle missing values, remove duplicates, correct inconsistent records and select relevant features.
   - Example: duplicate transaction records are removed, and timestamps that were not in a consistent format are standardised (normalised).
4. **Modelling.**
   - Machine learning algorithms are selected and trained using the dataset.
   - Example: for fraud, use a classification model such as a **random forest** to predict whether a transaction is fraudulent or legitimate.
5. **Evaluation.**
   - Once the model is trained, check whether it performs well and satisfies the objective.
   - The metrics are **precision, recall, accuracy and F1 score**.
6. **Deployment.**
   - The model is integrated into the real application or business process.
   - Example: the fraud detection model is connected to the bank's transaction processing to identify suspicious activity.

- So **CRISP-DM covers the complete journey, from understanding the business problem to deploying the solution**.

## DASC-PM

- The Data Science Process Model (DASC-PM) is also a structured way to plan and execute data science projects. It is another workflow.
- It has similar steps: **data problem definition, data collection, data preparation**, and the same later steps as the others.

:::note Added for this site
The lecture lists only the first three DASC-PM steps and says the rest are similar. No source for the full list of DASC-PM phases was opened for this chapter, so none is invented here.
:::

## Big Data Analytics Life Cycle

- The big data analytics life cycle has similar stages: large data sets are **identified, collected, prepared, analysed** and finally **used to solve real-world problems**.
- It is the choice for **large-scale data analytics workflows**.
- It is a structured process for converting a large amount of raw data into meaningful insights and practical decisions. It has **nine stages**, from business case evaluation to the utilisation of results.

```mermaid
flowchart LR
  S1["1 Business case<br/>evaluation"] --> S2["2 Data<br/>identification"] --> S3["3 Acquisition<br/>and filtering"] --> S4["4 Data<br/>extraction"] --> S5["5 Validation<br/>and cleansing"] --> S6["6 Aggregation and<br/>representation"] --> S7["7 Data<br/>analysis"] --> S8["8 Data<br/>visualisation"] --> S9["9 Utilisation of<br/>results"]
```

Each of the nine stages is explained, with a hospital case study, in [Analytics life cycle and case study](/docs/bits/api-driven-cloud-architecture/session-4/analytics-life-cycle-and-case-study). It is only named here so you can compare it with the others.

## SEMMA

- SEMMA stands for **Sample, Explore, Modify, Model, Assess**.
- It is a methodology associated with **SAS**, and it focuses on the **analytical and modelling** activities of data mining projects.

```mermaid
flowchart LR
  S["Sample"] --> E["Explore"] --> Mo["Modify"] --> Md["Model"] --> A["Assess"]
  A -. "results not satisfactory:<br/>return to earlier stages" .-> S
```

1. **Sample.**
   - A subset of the data is collected: a representative subset.
   - Example: an e-commerce company may have **10 million transaction records**. They do not experiment on the entire dataset. They select a representative sample.
2. **Explore.**
   - The data is analysed to discover patterns, trends and so on.
   - Example: the company may discover that some customers have not purchased anything for several months, while others are active customers.
   - They may use a **histogram**, **correlation analysis** and other statistics to explore this.
3. **Modify.**
   - Some information or values may be missing. Some **categorical variables** (such as city or card type) have to be converted to **numerical** form.
   - They may have to create a feature, for example one that represents a **number of days**.
   - This is cleaning, transformation and preparing the variables for modelling.
4. **Model.**
   - Apply a statistical or machine learning algorithm, for example **logistic regression** or **random forest**, for prediction.
5. **Assess.**
   - Evaluate how well the model performs.
   - Use **test data** to measure accuracy, precision, recall and F1 score.
   - If the results are not satisfactory, **return to the earlier stages**.

- So SEMMA focuses mainly on data preparation, exploration, modelling and assessment. All five stages are about the data and the model.

## Comparing the methodologies

- CRISP-DM is for end-to-end data mining projects.
- DASC-PM is a similar kind of data science project execution workflow.
- The big data analytics life cycle is for large-scale data analytics.
- SEMMA is for data mining: its five stages focus on data and modelling.
- These methodologies give **systematic frameworks for solving data-driven problems**.

| Methodology | Best described as | Starts at | Ends at |
| --- | --- | --- | --- |
| CRISP-DM | End-to-end data mining | Business understanding | Deployment |
| DASC-PM | Structured data science project workflow | Data problem definition | Results (not detailed in the lecture) |
| Big Data Analytics Life Cycle | Large-scale analytics workflow, 9 stages | Business case evaluation | Utilisation of results |
| SEMMA | Analytical and modelling steps of data mining | Sample | Assess |

:::note Correction
In the spoken comparison, CRISP-DM was said not to define business understanding and deployment as separate phases. It is the other way round. CRISP-DM has **business understanding as its first phase and deployment as its last**, which is why it covers the complete journey. **SEMMA** is the one that has no business-understanding stage and no deployment stage: its five steps start at sampling data and end at assessing the model.
:::

If you use SEMMA, someone must still define the business problem before Sample, and plan deployment after Assess. That is the practical meaning of the correction.

## Code you can run

One demo walks a seeded fraud-style classifier through the CRISP-DM phases and prints the four metrics twice: once computed by hand from the confusion counts, and once by scikit-learn. It was run with scikit-learn 1.9.1, pandas 3.1.1 and numpy 2.5.5 on 26 November 2026.

### Demo: a fraud classifier through CRISP-DM

The transactions are synthetic. We generate 6,000 of them, with fraud more likely for large amounts, long distances from home, night hours and bursts of activity. We then follow understanding, preparation, modelling, evaluation and one loop back, and finish with deployment on two new transactions.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, accuracy_score, f1_score, confusion_matrix

rng = np.random.default_rng(42)
n = 6000
tx = pd.DataFrame({
    "amount": rng.lognormal(3.5, 1.0, n),
    "hour": rng.integers(0, 24, n),
    "km_from_home": rng.exponential(10, n),
    "tx_last_24h": rng.poisson(3, n).astype(float),
})
risk = 0.01 * tx["amount"] + 0.08 * tx["km_from_home"] + 1.0 * (tx["hour"] < 5) + 0.3 * tx["tx_last_24h"] - 6.0
tx["is_fraud"] = (rng.random(n) < 1 / (1 + np.exp(-risk))).astype(int)

print("DATA UNDERSTANDING")
print("rows:", len(tx), "fraud:", tx["is_fraud"].sum(), "rate:", round(tx["is_fraud"].mean(), 4))
print(tx.groupby("is_fraud")[["amount", "km_from_home", "tx_last_24h"]].mean().round(2))

print("DATA PREPARATION")
tx.loc[rng.choice(n, 120, replace=False), "amount"] = np.nan
print("missing amounts:", int(tx["amount"].isna().sum()))
tx["amount"] = tx["amount"].fillna(tx["amount"].median())
X = tx.drop(columns="is_fraud")
y = tx["is_fraud"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
print("train:", len(X_train), "test:", len(X_test), "fraud in test:", int(y_test.sum()))

print("MODELLING")
model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
model.fit(X_train, y_train)

print("EVALUATION")
def report(label, pred):
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print(label, "TN", tn, "FP", fp, "FN", fn, "TP", tp)
    print("  by hand  precision", round(precision, 4), "recall", round(recall, 4), "accuracy", round(accuracy, 4), "F1", round(f1, 4))
    print("  sklearn  precision", round(precision_score(y_test, pred, zero_division=0), 4), "recall", round(recall_score(y_test, pred), 4),
          "accuracy", round(accuracy_score(y_test, pred), 4), "F1", round(f1_score(y_test, pred), 4))

proba = model.predict_proba(X_test)[:, 1]
print("accuracy of always predicting legitimate:", round(1 - y_test.mean(), 4))
report("threshold 0.5", (proba >= 0.5).astype(int))
print("LOOP BACK TO MODELLING")
report("threshold 0.2", (proba >= 0.2).astype(int))

print("DEPLOYMENT")
new_tx = pd.DataFrame({"amount": [25.0, 900.0], "hour": [14, 3], "km_from_home": [2.0, 120.0], "tx_last_24h": [1.0, 9.0]})
print("fraud probability for two new transactions:", model.predict_proba(new_tx)[:, 1].round(3))
```

**Reading the output.**

| Phase | What was printed |
| --- | --- |
| Data understanding | 6,000 rows, 342 fraud, rate 0.057. Fraud averages an amount of 137.44 against 49.29, 20.99 km from home against 9.48 |
| Data preparation | 120 missing amounts filled with the median; 4,200 train rows, 1,800 test rows, 103 fraud in the test set |
| Baseline | Always predicting legitimate scores 0.9428 accuracy |
| Evaluation, threshold 0.5 | TN 1,644, FP 53, FN 70, TP 33. Precision 0.3837, recall 0.3204, accuracy 0.9317, F1 0.3492 |
| Loop back, threshold 0.2 | TN 1,440, FP 257, FN 41, TP 62. Precision 0.1944, recall 0.6019, accuracy 0.8344, F1 0.2938 |
| Deployment | Fraud probabilities 0.0 for a small, nearby daytime purchase and 0.895 for a 900 purchase at 3 hours, 120 km from home with 9 recent transactions |

- The by-hand and scikit-learn lines match to four decimals in both rows, so the formulas in the worked example are the ones scikit-learn uses.
- The first result is a disappointing one. Accuracy 0.9317 is **lower** than the 0.9428 of a model that never flags anything, and the model catches only 33 of 103 frauds. Accuracy alone would have called this model fine.
- Evaluation sends us back. Lowering the decision threshold from 0.5 to 0.2 raises recall from 0.3204 to 0.6019 (62 of 103 frauds caught), but precision falls from 0.3837 to 0.1944 and accuracy falls to 0.8344. F1 also falls, from 0.3492 to 0.2938.
- Which setting is better is a business decision, not a statistical one. If a missed fraud costs far more than a false alarm, the 0.2 setting may win despite its lower F1. This is the business understanding phase returning at the evaluation phase.

**Line by line.**

- `risk` and the `rng.random(n) < 1 / (1 + np.exp(-risk))` line make fraud more likely as risk rises, so the model has a real pattern to find.
- `fillna(tx["amount"].median())` is one data preparation choice for missing values. Median is used because amounts are skewed and a few huge values would drag the mean.
- `stratify=y` keeps the fraud share the same in train and test. Without it, a rare class can end up unevenly split.
- `class_weight="balanced"` tells the forest to treat the rare fraud class as more important during training.
- `report` computes the four metrics from the confusion counts exactly as in the worked example, then prints scikit-learn's own values for comparison. `zero_division=0` avoids an error if no transaction is flagged.
- `proba >= threshold` turns probabilities into flags. `predict` uses 0.5. Changing the threshold changes the trade-off without retraining.
- The deployment step here is only scoring two rows. A real deployment connects the model to the bank's transaction processing, as in the CRISP-DM description, and adds the monitoring from [the previous chapter](/docs/bits/api-driven-cloud-architecture/session-4/data-science-in-practice).

**What was not tested.** The data is synthetic, so the metric values say nothing about real fraud. One seed and one split were used, and a different seed would move the numbers. Only a random forest was tried, not logistic regression.

## Common mistakes

1. **Skipping business understanding.** It feels faster to start with the data. Without a clear objective and definition of success, you cannot say whether the evaluation passed. Write the objective first.
2. **Trusting accuracy when the classes are rare.** 0.9317 looks excellent. The demo shows a never-flag baseline scoring 0.9428. Read precision and recall, and compare against a baseline.
3. **Treating the phases as a straight line.** A neat arrow diagram suggests one pass. Evaluation often sends you back to preparation, modelling or even the business objective, as the threshold change did.
4. **Evaluating on the training data.** The model has already seen those rows, so the score is flattering. Assess on test data, as both CRISP-DM and SEMMA require.
5. **Mixing up CRISP-DM and SEMMA.** SEMMA has no business-understanding and no deployment stage. If your project needs them, add them around SEMMA or use CRISP-DM.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> List the six phases of CRISP-DM in order.</summary>

Business understanding, data understanding, data preparation, modelling, evaluation, deployment.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What do the letters of SEMMA stand for?</summary>

Sample, Explore, Modify, Model, Assess.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A retailer has 10 million transaction records. Which SEMMA stage handles that, and why?</summary>

Sample. The company selects a representative subset instead of experimenting on the whole dataset, so exploring and modelling are faster and cheaper while still reflecting the full data.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A model flags 40 transactions. 10 are real fraud. There are 50 real frauds in the data. Find precision and recall.</summary>

Precision is 10 / 40 = 0.25. Recall is 10 / 50 = 0.20. Only a quarter of the flags are real, and only a fifth of the frauds are caught.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why did accuracy fall when the threshold went from 0.5 to 0.2 in the demo, and why might the team still choose 0.2?</summary>

A lower threshold flags more transactions, so false positives rose from 53 to 257 and accuracy fell from 0.9317 to 0.8344. Recall rose from 0.3204 to 0.6019 because 62 frauds were caught instead of 33. If a missed fraud costs more than a false alarm, catching more frauds is worth the extra alerts.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Which methodology would you pick for a project that must define business goals and ship the model into production, and what would you add if you picked SEMMA instead?</summary>

CRISP-DM, which covers the journey from business understanding to deployment. With SEMMA you would add a business-understanding step before Sample, to set the objective and success criteria, and a deployment and monitoring step after Assess.

</details>

## Go deeper

- The course slide for this section lists the four methodologies; the text of this chapter follows it and the lecture. No external page was opened for this chapter, so the phase lists above are those given in the course.
- scikit-learn documentation for the metrics used here (`precision_score`, `recall_score`, `f1_score`, `confusion_matrix`) was not opened; the demo checks them against the hand formulas instead.
- Demo versions: scikit-learn 1.9.1, pandas 3.1.1, numpy 2.5.5, run on 26 November 2026.

## Check yourself

- I can explain why a project needs a methodology and what happens without one.
- I can walk through the six CRISP-DM phases with the bank fraud example.
- I can list the five SEMMA steps and use the 10 million records example.
- I can compute precision, recall, accuracy and F1 from a confusion matrix.
- I can explain why accuracy can mislead when fraud is rare.
- I can compare the four methodologies and state correctly which ones include business understanding and deployment.

## Where to go next

Next: [Analytics life cycle and case study](/docs/bits/api-driven-cloud-architecture/session-4/analytics-life-cycle-and-case-study), the nine-stage life cycle applied to predicting patient survival after cardiac surgery. Related: [Data science in practice](/docs/bits/api-driven-cloud-architecture/session-4/data-science-in-practice), for the roles and monitoring that surround the model.
