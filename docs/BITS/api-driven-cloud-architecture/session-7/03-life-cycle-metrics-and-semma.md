---
id: bits-api-s7-lifecycle
title: "The machine-learning life cycle, model evaluation metrics and the SEMMA methodology"
sidebar_label: "3 · Life cycle, metrics and SEMMA"
sidebar_position: 3
slug: /bits/api-driven-cloud-architecture/session-7/life-cycle-metrics-semma
description: "The session 7 deck in order, third part: the four stages of the machine-learning life cycle, regression and classification metrics with worked numbers, and the SEMMA methodology with the Covid case study and its accuracy trap."
tags: [bits, api, machine-learning, metrics, semma]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** A model is built in a loop of managing data, training, evaluating and deploying, you score it with metrics that match the task, and SEMMA gives that work a structure.

:::tip Before you start
- [Generations and transfer learning](/docs/bits/api-driven-cloud-architecture/session-7/generations-transfer-transformers) for regression against classification.
- Reading time about 50 minutes, plus 5 minutes for the code.
- After this chapter you can:
  - walk the four stages of the life cycle;
  - compute MAE, RMSE, R-squared, accuracy, precision, recall and F1;
  - apply the five SEMMA steps, and say why the best accuracy may not be the best model.
:::

:::note Source and status
- Follows the class of 12 December 2026 and the deck "Lecture 7". The class's Covid data set is not available, so the code builds a seeded stand-in of 1,233 patients. Its numbers belong to the stand-in, not to the real data.
- The code ran with Python 3.9, scikit-learn 1.6.1, pandas 2.3 and scipy.
- The deck refers to a separate presentation on confusion-matrix metrics. It was not supplied, so the formulas here are the standard ones.
- There was no quiz. The practice questions are written for this site.
:::

## In 30 seconds

- You collect e-mails, train a spam filter, check it, deploy it, and when spammers change tactics you start the loop again.
- Everyday example: a restaurant tasting its own dish at every stage, then asking customers, then adjusting the recipe.
- Analogy: accuracy is the school mark for the whole class. Recall is whether the weakest student got help.
- Result: five models all score about 0.90 accuracy on the stand-in data, and the best of them finds only 14% of the patients who expired.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| EDA | Exploratory data analysis: understand the data before modelling | Look for nulls and duplicates |
| Inference | A deployed model producing a prediction | An e-mail scored 98% spam |
| MAE | Mean absolute error | Average of the absolute errors |
| RMSE | Root mean squared error | Large errors count more |
| Recall | Of the real positives, the share found | 4 of 6 spam e-mails |
| SEMMA | Sample, Explore, Modify, Model, Assess | A five-step method |

## Machine Learning Life Cycle

- The machine-learning modelling cycle has four stages: manage data, train models, evaluate models, deploy the model.

<Infographic
  src="/img/bits-api/s7-ml-modeling-cycle.png"
  alt='The machine learning modelling cycle. Manage data: collect, explore, cleanse, prepare, split. Train models: pick learning task, engineer features, select algorithms. Evaluate models: score models, assess performance, compare alternatives. Deploy model: apply model to fresh data, monitor outcomes, improve model. An arrow returns from deploy to manage data labelled update with new data.'
  caption="Where to look: 1. read the four boxes left to right. 2. each box lists its activities. 3. the long arrow at the bottom closes the loop with new data."
/>

### Manage data

- **Collect.** Gather the data needed to solve the problem. For a spam-detection system, collect perhaps 10,000 previously classified e-mails. There are independent variables and a dependent variable.
- **Explore.** Do EDA, exploratory data analysis: understand the characteristics, patterns and problems in the data. Check for missing values, duplicate data, incorrect labels and class imbalance.
- **Cleanse.** Remove duplicates such as repeated e-mails, handle missing content, and fix inconsistent text formatting.
- **Prepare.** Convert the raw data into a format the algorithm understands. Traditional algorithms cannot understand raw text, so convert it into numerical features. Use TF-IDF, bag of words or tokenisation.
- **Split.** Split into training, validation and testing data sets.

### Train models

- **Pick the learning task.** Find out what type of problem it is: binary classification, regression, clustering or language modelling.
- **Engineer features.** Select and transform the input variables to help the model learn. For spam: how often a word such as "lottery" occurs, whether there are links, the e-mail length, and whether the sender is known or unknown.
- **Select algorithms.** Pick a suitable algorithm for the task. For spam classification: naive Bayes, logistic regression or SVM. Each algorithm has its own mechanism.

### Evaluate models

- After training, find out how well the model performs. There are three activities.
  - **Score models.** Apply the trained model to input data and get predictions or scores.
  - **Assess performance.** Compute the accuracy (correct predictions over all predictions), precision, recall, F1 score and the confusion matrix.
  - **Compare alternatives.** Compare different models on validation data before selecting the best. Consider training time, accuracy, precision, recall and latency.

### Deploy model

- **Apply the model to fresh data.** The deployed model receives new data and generates a prediction. For example, an API response says a particular e-mail is spam with 98% probability, and the e-mail moves to the spam folder.
- Producing predictions like this is **inference**. The model uses its learned weights to generate predictions. The weights are not automatically updated.
- **Monitor outcomes.** The real-world data keeps changing, so a model trained earlier may stop working. Spammers use different patterns, different fraudulent keywords, and fake delivery notifications.
- **Improve the model.** If performance falls, collect new labelled e-mails, improve features, tune hyper-parameters and retrain. Then deploy an improved model, perhaps V2.
- The arrow from deployment back to manage data, "update with new data", says it is a **continuous, iterative process**, not a one-time activity. This is the foundation of MLOps.

## Model Evaluation Metrics

- After you train a model, you use metrics to learn whether it performs well. The metrics depend on the type of model.

### Regression models

- Regression predicts continuous numeric values, such as house prices. You ask how close the predicted value is to the actual value.
- **Mean absolute error (MAE).** The average absolute difference between the actual and predicted values.
- **Root mean squared error (RMSE).** The square root of the mean squared error. The errors are squared so that large prediction errors get more weight.
- **R-squared**, the coefficient of determination, or adjusted R-squared. It checks how much of the variation in the dependent variable the model explains, compared with a baseline.

### Worked example, step by step

Five houses with actual prices 200, 250, 300, 350, 400 (thousand) and predictions 210, 240, 330, 340, 380.

1. Errors (predicted minus actual): +10, -10, +30, -10, -20.
2. MAE = (10 + 10 + 30 + 10 + 20) / 5 = **16**.
3. Squared errors: 100, 100, 900, 100, 400. Their mean is 320. RMSE = √320 = **17.889**.
4. R-squared: the squared residuals sum to 1,600. The actual prices have mean 300 and a total variation of 25,000. R-squared = 1 - 1,600 / 25,000 = **0.936**.
5. RMSE (17.889) is larger than MAE (16) because the error of 30 is weighted more.

<Infographic
  src="/img/bits-api/s7-regression-errors.png"
  alt='A scatter plot of predicted against actual house prices with a dashed perfect-prediction line. Red bars show errors of plus 10, minus 10, plus 30, minus 10 and minus 20.'
  caption="Where to look: 1. the dashed line is a perfect model. 2. each red bar is one error. 3. the plus 30 bar is the largest, which is why RMSE exceeds MAE."
/>

### Classification models

- The metrics: the **confusion matrix**, accuracy (%), precision, recall and F1 score. The deck refers to a separate presentation on the confusion matrix and the metric calculations.

### Worked example, step by step

Twenty e-mails: 6 are really spam and 14 are not. The filter flags 6 e-mails: 4 are spam and 2 are not. It misses 2 spam e-mails.

1. TP = 4 (spam, flagged). FP = 2 (not spam, flagged). FN = 2 (spam, missed). TN = 12.
2. Accuracy = (4 + 12) / 20 = **0.8**.
3. Precision = TP / (TP + FP) = 4 / 6 = **0.667**.
4. Recall = TP / (TP + FN) = 4 / 6 = **0.667**.
5. F1 = 2 × precision × recall / (precision + recall) = **0.667**.

```python
import numpy as np

actual = np.array([200, 250, 300, 350, 400])
pred = np.array([210, 240, 330, 340, 380])
err = pred - actual
mae = np.abs(err).mean()
mse = (err ** 2).mean()
rmse = np.sqrt(mse)
ss_res = (err ** 2).sum()
ss_tot = ((actual - actual.mean()) ** 2).sum()
print("errors", err.tolist(), "MAE", mae, "MSE", mse, "RMSE", round(float(rmse), 3), "R2", round(1 - ss_res / ss_tot, 3))

y_true = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
y_pred = np.array([1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
tp = int(((y_pred == 1) & (y_true == 1)).sum()); fp = int(((y_pred == 1) & (y_true == 0)).sum())
fn = int(((y_pred == 0) & (y_true == 1)).sum()); tn = int(((y_pred == 0) & (y_true == 0)).sum())
acc = (tp + tn) / len(y_true); prec = tp / (tp + fp); rec = tp / (tp + fn); f1 = 2 * prec * rec / (prec + rec)
print("TP", tp, "FP", fp, "FN", fn, "TN", tn, "accuracy", acc, "precision", round(prec, 3), "recall", round(rec, 3), "F1", round(f1, 3))
```

Output:

```text
errors [10, -10, 30, -10, -20] MAE 16.0 MSE 320.0 RMSE 17.889 R2 0.936
TP 4 FP 2 FN 2 TN 12 accuracy 0.8 precision 0.667 recall 0.667 F1 0.667
```

**Reading the output.**

- The first line reproduces MAE 16, RMSE 17.889 and R-squared 0.936.
- The second line reproduces the confusion matrix and the four classification metrics.
- Accuracy (0.8) is higher than recall (0.667) because the 12 true negatives lift it. That is how accuracy can mislead when one class is rare.

**Line by line.**

- `err = pred - actual` keeps the sign. `np.abs(err)` is used only for MAE.
- `ss_tot` is the baseline: how far the actual values are from their own mean.

<Infographic
  src="/img/bits-api/s7-confusion-metrics.png"
  alt='A confusion matrix with 4 true positives, 2 false negatives, 2 false positives and 12 true negatives, and bars for accuracy 0.800, precision 0.667, recall 0.667 and F1 0.667.'
  caption="Where to look: 1. green cells are correct. 2. red cells are the two kinds of mistake. 3. the bars on the right are computed from the four cells."
/>

## SEMMA Methodology

- SEMMA stands for **Sample, Explore, Modify, Model, Assess**. It was developed by the SAS institute, for data mining and predictive modelling. It focuses on the model-development aspects of data science, and is ideal for machine-learning projects.
- Why a methodology? Take the Covid data set. The ask is to predict whether a patient will recover.
  - You cannot take the complete raw data set and directly apply an algorithm.
  - First understand the data, identify the relevant variables, handle missing values, train models, and validate the performance.
  - SEMMA gives a structured, systematic approach to develop, evaluate and select models.
- SEMMA is used by data analysts and data scientists.
  - Data analysts focus on understanding the data: they collect and clean it, do statistical analysis, create visualisations, and find patterns and insights. That is the first three stages, sample, explore and modify.
  - Data scientists also use statistical techniques and machine-learning algorithms to build models. They are involved in all five stages.

## SEMMA

### 1. Sample

- Extract a portion of a large data set that is big enough to hold the significant information, yet small enough to manipulate quickly.
- Partition the data into training and test samples.
- Identify the **dependent** and **independent** variables that influence the process.
- In the Covid example the independent variables are age and gender, and the dependent variable is whether the patient recovers or expires. The target has two categories, so it is a **binary classification** problem.

### 2. Explore

- Explore the data by looking for unanticipated trends and anomalies, to gain understanding and ideas.
- Do **univariate** analysis (a single variable) and **multivariate** analysis (relationships).
- Look at the patient age and the severity, and what is associated with the discharge outcome. This is the EDA.

### 3. Modify

- Create, select and transform the variables to focus the model selection.
- Convert categorical variables to numerical values, handle missing values, and do feature selection, normalisation and PCA (principal component analysis).
- This improves the quality of the data.

### 4. Model

- Apply a variety of machine-learning techniques to produce a projected model: basic machine learning, deep learning, transfer learning.
- Examples: SVM, naive Bayes, random forest, ANN. Each algorithm learns the relationship between the input variables and the outcome.

### 5. Assess

- Evaluate the usefulness and reliability of the findings from the machine-learning process, and estimate how well the model performs. Deploy the selected best model.
- Use recall, precision and F1 score, among others, before selecting a model.

## SEMMA - Case Study

- The project: Covid patient discharge prediction. The data set is from the second wave, April to June 2021. It is a machine-learning project.
- **Sample:** 1,233 patients with Covid.
- **Explore:** univariate analysis (null values, mean, basic statistics) and bivariate analysis (correlation by Pearson, chi-square).
- **Modify:** PCA.
- **Model:** feature engineering and subset selection. The final variables:
  - X: age, gender, co-morbid, admit date, discharge date, days of stay, Covid severity.
  - Y: discharge type (recovered, expired).
- **Models applied:** support vector machine, naive Bayes, logistic regression, decision trees, KNN, ANN and random forest.
- **Assess:** the best model, the one with the highest accuracy.

### The same five steps on stand-in data

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import chi2_contingency

rng = np.random.default_rng(42)
n = 1233
age = rng.integers(18, 90, n)
gender = rng.integers(0, 2, n)
comorbid = rng.integers(0, 4, n)
severity = rng.integers(1, 4, n)
stay = np.clip(rng.normal(7 + 2 * severity, 3, n), 1, None).round()
risk = -4.6 + 0.035 * (age - 50) + 0.45 * comorbid + 0.9 * (severity - 1) + rng.normal(0, 0.6, n)
expired = (rng.random(n) < 1 / (1 + np.exp(-risk))).astype(int)
df = pd.DataFrame({"age": age, "gender": gender, "co_morbid": comorbid, "severity": severity, "days_of_stay": stay, "expired": expired})
df.loc[rng.choice(n, 25, replace=False), "age"] = np.nan

print("SAMPLE: rows", len(df), "expired", int(df.expired.sum()), f"({df.expired.mean():.1%})")
train, test = train_test_split(df, test_size=0.25, stratify=df.expired, random_state=0)
print("train", len(train), "test", len(test), "expired in test", int(test.expired.sum()))

print("EXPLORE: null ages", int(df.age.isna().sum()), "mean age", round(df.age.mean(), 1))
print("correlation with expired:", df.corr()["expired"].drop("expired").round(3).to_dict())
chi = chi2_contingency(pd.crosstab(df.severity, df.expired))
print("chi-square severity vs expired:", round(chi[0], 1), "p =", f"{chi[1]:.2e}")

med = train.age.median()
for part in (train, test):
    part["age"] = part["age"].fillna(med)
features = ["age", "gender", "co_morbid", "severity", "days_of_stay"]
print("MODIFY: median age used to fill nulls", med, "; features standardised inside each pipeline")

models = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
    "Naive Bayes": GaussianNB(),
    "Decision tree": DecisionTreeClassifier(max_depth=4, random_state=0),
    "KNN (k=7)": make_pipeline(StandardScaler(), KNeighborsClassifier(7)),
    "Random forest": RandomForestClassifier(200, random_state=0),
}
print("MODEL and ASSESS:")
print(f"{'model':<22}{'accuracy':>9}{'recall(expired)':>17}{'F1(expired)':>13}")
for name, m in models.items():
    m.fit(train[features], train.expired)
    p = m.predict(test[features])
    print(f"{name:<22}{accuracy_score(test.expired, p):9.3f}{recall_score(test.expired, p):17.3f}{f1_score(test.expired, p):13.3f}")
print("always 'recovered':", round(1 - test.expired.mean(), 3), "accuracy, recall 0.0")
```

Output:

```text
SAMPLE: rows 1233 expired 110 (8.9%)
train 924 test 309 expired in test 28
EXPLORE: null ages 25 mean age 54.1
correlation with expired: {'age': 0.167, 'gender': -0.055, 'co_morbid': 0.131, 'severity': 0.187, 'days_of_stay': 0.077}
chi-square severity vs expired: 43.3 p = 3.97e-10
MODIFY: median age used to fill nulls 54.0 ; features standardised inside each pipeline
MODEL and ASSESS:
model                  accuracy  recall(expired)  F1(expired)
Logistic regression       0.900            0.000        0.000
Naive Bayes               0.906            0.036        0.065
Decision tree             0.890            0.036        0.056
KNN (k=7)                 0.890            0.071        0.105
Random forest             0.896            0.143        0.200
always 'recovered': 0.909 accuracy, recall 0.0
```

**Reading the output.**

- Sample: 1,233 patients, 110 expired (8.9%). A stratified split keeps the same share in training and test, with 28 expired patients in the test set.
- Explore: 25 null ages were planted. Severity and outcome are clearly related (chi-square 43.3).
- Modify: nulls are filled with the median age of the training set only, so no test information leaks in.
- Assess: every model scores between 0.890 and 0.906 accuracy, but the best recall for the "expired" class is 0.143 (random forest). Logistic regression finds none.
- The surprise: "always recovered" already scores 0.909 accuracy. By the deck's rule, the best model is the one with the highest accuracy, and here that rule picks a model that does nothing. Use recall and F1 for the minority class, as the Assess step says.
- Not tested: class weights, resampling, or a lower decision threshold, which would raise recall.

<Infographic
  src="/img/bits-api/s7-semma-flow.png"
  alt='Five coloured step boxes, Sample, Explore, Modify, Model, Assess, each with a box of numbers below. Sample: 1,233 patients, 110 expired, train 924, test 309. Explore: 25 null ages, chi-square 43.3. Modify: fill age with median 54, standardise. Model: five algorithms. Assess: accuracy 0.89 to 0.91, recall 0.00 to 0.14.'
  caption="Where to look: 1. the boxes run left to right through SEMMA. 2. the numbers beneath each step come from the code in this chapter. 3. the last box shows accuracy looking fine while recall is poor."
/>

<Infographic
  src="/img/bits-api/s7-accuracy-trap.png"
  alt='Paired horizontal bars for six models. Accuracy is between 0.890 and 0.909 for all. Recall for the expired class is 0.000, 0.000, 0.036, 0.036, 0.071 and 0.143.'
  caption="Where to look: 1. blue bars, accuracy, are almost equal. 2. red bars, recall of the minority class, are tiny. 3. the first row is the model that always says recovered."
/>

**Line by line.**

- `stratify=df.expired` keeps the 8.9% share in both parts.
- `make_pipeline(StandardScaler(), ...)` fits the scaler on training data only inside the pipeline.
- The planted nulls and the risk formula are made up so the example runs without the real data.

## Common mistakes

- **Choosing the model with the highest accuracy.** It feels objective. On a rare outcome the do-nothing model wins. Check recall and F1 for the minority class.
- **Filling missing values using the whole data set.** The test data leaks into training. Compute the median on the training set only.
- **Reporting only RMSE.** It hides which errors are large. Look at MAE and the largest errors too.
- **Skipping the loop.** A deployed model decays. Monitor and retrain.

## Practice questions

:::note Added for this site
- The recording had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Name the four stages of the machine-learning life cycle.</summary>

- Manage data, train models, evaluate models, deploy the model, with a loop back to manage data.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What does SEMMA stand for?</summary>

- Sample, Explore, Modify, Model, Assess.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Predictions 5, 7, 9 against actual 4, 8, 12. Compute MAE and RMSE.</summary>

- Errors +1, -1, -3. MAE = 5/3 = 1.667.
- Squared 1, 1, 9: mean 3.667, RMSE = 1.915.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A filter has TP 30, FP 10, FN 20, TN 140. Find accuracy, precision, recall and F1.</summary>

- Accuracy = 170 / 200 = 0.85.
- Precision = 30 / 40 = 0.75. Recall = 30 / 50 = 0.6.
- F1 = 2 × 0.75 × 0.6 / 1.35 = 0.667.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Which SEMMA step handles missing values and PCA, and which compares models?</summary>

- Modify handles missing values, normalisation and PCA. Assess compares and selects models.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Case study: a Covid model scores 91% accuracy and 5% recall for expired patients. A manager wants to deploy it. What do you say?</summary>

- Accuracy is inflated by the majority class. The model finds only 5% of the patients at risk, so it is unsafe.
- Raise recall: class weights, resampling, a lower threshold. Judge by recall and F1 of the minority class.

</details>

## Go deeper

- SEMMA was developed by SAS. The deck's description is used as given. The separate deck on confusion-matrix calculations was not supplied.

## Check yourself

- I can walk the life cycle and say where the loop closes.
- I can compute MAE, RMSE, R-squared and the four classification metrics.
- I can apply SEMMA and spot an accuracy trap.

## Where to go next

- Next: [MLOps, MLflow and AWS SageMaker](/docs/bits/api-driven-cloud-architecture/session-7/mlops-mlflow-sagemaker).
