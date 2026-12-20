---
id: bits-api-s7-cheatsheet
title: "Session 7 revision sheet: machine learning, SEMMA, MLOps, MLflow and SageMaker"
sidebar_label: "99 · Revision sheet"
sidebar_position: 99
slug: /bits/api-driven-cloud-architecture/session-7/cheatsheet
description: "One page to revise machine-learning basics, bias and variance, the three generations, the life cycle, metrics, SEMMA, MLOps, MLflow and SageMaker, with formulas, numbers and likely questions."
tags: [bits, api, cheatsheet]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Data, model and code all change, so train, judge on unseen data with the right metric, deploy, monitor and loop, and track every run.

## The session on one page

<Infographic
  src="/img/bits-api/s7-ml-modeling-cycle.png"
  alt='The modelling cycle: manage data, train models, evaluate models, deploy model, with an arrow back labelled update with new data.'
  caption="Where to look: 1. four stages left to right. 2. the long arrow is the loop that MLOps automates."
/>

## 1. Machine learning and its complexity

- Traditional programming: data plus hand-written rules give output. Machine learning: data plus a learning algorithm give a trained model.
- AI contains machine learning, which contains deep learning, which contains generative AI. LLMs overlap with generative AI.
- Three changing variables: **data** (schema, sampling, volume), **model** (algorithm, training, experiments), **code** (business needs, bug fixes, configuration). Software has one: code.
- Code unchanged, model can still decay because the data changes. Hence MLOps.
- **Model workflow:** development, versioning, deployment, monitoring (data drift, degradation, bias), retraining.

## 2. Bias and variance

| | High bias | High variance |
| --- | --- | --- |
| Meaning | Too simple | Too sensitive to training data |
| Problem | Underfitting | Overfitting |
| Training error | High | Low |
| Test error | High | High |
| Fix | Better features, richer model, handle imbalance | More data, simpler model |

- Cat shown as a fox: one feature (pointed ears). Student memorising answers: overfitting.
- Covid: 5 outcomes with 10 rows each risks overfitting. 950 recovered against 50 expired gives 95% accuracy and 0 recall.
- Polynomial run: degree 1 gives 0.472 and 0.432. Degree 3 gives 0.176 and 0.068. Degree 9 gives 0.096 and 0.231.

<Infographic
  src="/img/bits-api/s7-bias-variance-fits.png"
  alt='Three panels: a straight line, a degree 3 curve and a degree 9 curve fitted to 12 noisy points, with training and test errors.'
  caption="Where to look: 1. left is too simple. 2. middle is balanced. 3. right is overfitted."
/>

## 3. Three generations

| Generation | Idea | Examples | Suits |
| --- | --- | --- | --- |
| 1 Basic ML | Hand-made features | Naive Bayes, decision tree, random forest, SVM, KNN, logistic regression | Small, structured data |
| 2 Deep learning | Network learns features | CNN (images, video), RNN (sequences), LSTM (long-term) | Unstructured data, more compute |
| 3 Transfer / transformers | Reuse a pre-trained model | BERT, GPT, T5, RoBERTa | Less data and training time |

- **Transfer learning** is a technique, not an algorithm: pre-train on a large set, replace the **head**, freeze or unfreeze layers, fine-tune. Training uses forward pass, loss, backpropagation, optimiser.
- **Transformer** is an architecture: encoder (self-attention) and decoder (masked self-attention). BERT is bidirectional. GPT predicts the next token (autoregressive).
- In the digits run, a frozen base from digits 0 to 4 scored below a plain classifier on 5 to 9: 0.594 against 0.734 with 1 example per class.
- Regression predicts a continuous value (linear, non-linear). Classification predicts a label (binary, multi-class). Logistic regression is classification, using a sigmoid for the binary case.

## 4. Life cycle and metrics

- **Manage data:** collect, explore (EDA), cleanse, prepare (TF-IDF, bag of words, tokenisation), split. **Train:** pick task, engineer features, select algorithm. **Evaluate:** score, assess, compare. **Deploy:** apply to fresh data (inference), monitor, improve.
- Inference does not update the weights.

| Metric | Formula | Worked value |
| --- | --- | --- |
| MAE | mean of absolute errors | 16 |
| RMSE | square root of mean squared error | 17.889 |
| R-squared | 1 - residual sum of squares / total sum of squares | 0.936 |
| Accuracy | (TP + TN) / all | 0.8 |
| Precision | TP / (TP + FP) | 0.667 |
| Recall | TP / (TP + FN) | 0.667 |
| F1 | 2PR / (P + R) | 0.667 |

- Worked data: actual 200, 250, 300, 350, 400, predicted 210, 240, 330, 340, 380. Matrix TP 4, FP 2, FN 2, TN 12.

<Infographic
  src="/img/bits-api/s7-confusion-metrics.png"
  alt='A confusion matrix with 4, 2, 2 and 12 and bars of the four classification metrics.'
  caption="Where to look: 1. the matrix cells. 2. the metric bars."
/>

## 5. SEMMA

- **Sample** (partition, dependent and independent variables), **Explore** (univariate, multivariate, EDA), **Modify** (create, select, transform; PCA, missing values), **Model** (apply techniques), **Assess** (evaluate, deploy the best).
- Analysts use the first three steps. Data scientists use all five.
- Covid case study: 1,233 patients, Pearson and chi-square, PCA, seven models, best by accuracy. Stand-in run: accuracy about 0.90 for every model, best recall 0.143. Accuracy alone misleads.

## 6. MLOps

- Machine Learning Operations: standardise and streamline the whole workflow.
- **Seven components:** EDA, data prep and feature engineering (Delta Lake, feature store), model training and tuning, model review and governance, inference and serving, deployment and monitoring, automated retraining.
- Cycle: EDA, data prep, develop, train or retrain, review, deploy, inference, monitor.

## 7. MLflow

| Component | Purpose |
| --- | --- |
| Experiment tracking | Log parameters, metrics, artifacts, code version |
| Visualization | Compare runs in charts |
| Generative AI | Track prompts, temperature, relevance, response time |
| Observability | Drift and degradation (full production drift needs more infrastructure) |
| Evaluation | Judge against acceptance criteria |
| Models | Package a model with metadata and dependencies |
| Model registry | Versions, stage transitions, rollback, lineage |
| Serving | REST API or microservice |

- Experiment is a collection of runs. Run is one execution.
- **Artifacts:** MLmodel (metadata), conda.yaml, model.pkl (serialised), python_env.yaml, requirements.txt. pip is Python-only. conda is multi-language.
- Deck metrics: accuracy 0.785, CPU 11.3%, memory 85.8%, training time 0.09 s.
- Reproduced run: three runs, RMSE 61.033, 60.783 (best), 61.900. Versions 1 to 3. Alias moved to 3, rolled back to 2.

<Infographic
  src="/img/bits-api/s7-mlflow-registry.png"
  alt='Three registered versions with their runs and errors and arrows for promotion and rollback.'
  caption="Where to look: 1. version 2 has the lowest error. 2. the arrows are promote and roll back."
/>

## 8. SageMaker

- Managed AWS platform to develop, train, evaluate, deploy and manage models. MLOps templates generate repositories and infrastructure. AWS manages compute.
- **Canvas:** low-code, visual, no extensive programming. **Studio:** full IDE with notebooks, training, debugging, tuning.
- Deck example: Data Wrangler, Pima Indian Diabetes data, AutoML, endpoint, Model Registry.

## Exam notes

- Contact sessions 1 to 8. Scenario-based questions in EC-2 and EC-3. EC-1 35, EC-2 30, EC-3 35 marks. Model paper to be shared.

## Likely questions

<details>
<summary><strong>Q1.</strong> Why does DevOps alone not work for machine learning?</summary>

- Data, model and code all change, and behaviour comes from learned patterns, not explicit rules. A model can decay with unchanged code.

</details>

<details>
<summary><strong>Q2.</strong> Diagnose training error 0.02, test error 0.30.</summary>

- High variance, overfitting.

</details>

<details>
<summary><strong>Q3.</strong> Is transfer learning an algorithm?</summary>

- No, a training technique. Underneath it uses backpropagation and gradient descent.

</details>

<details>
<summary><strong>Q4.</strong> Which transformer is bidirectional, and which predicts the next token?</summary>

- BERT is bidirectional. GPT predicts the next token.

</details>

<details>
<summary><strong>Q5.</strong> TP 30, FP 10, FN 20, TN 140: precision and recall?</summary>

- Precision 0.75, recall 0.6.

</details>

<details>
<summary><strong>Q6.</strong> Why is RMSE at least MAE?</summary>

- Squaring gives large errors more weight.

</details>

<details>
<summary><strong>Q7.</strong> What do the five SEMMA steps do?</summary>

- Sample, explore, modify, model, assess, as in section 5.

</details>

<details>
<summary><strong>Q8.</strong> Name the seven MLOps components.</summary>

- See section 6.

</details>

<details>
<summary><strong>Q9.</strong> Experiment against run?</summary>

- A run is one execution. An experiment is a collection of runs.

</details>

<details>
<summary><strong>Q10.</strong> What is model lineage?</summary>

- The origin and development history of a model.

</details>

<details>
<summary><strong>Q11.</strong> Version 3 misbehaves in production. What do you do?</summary>

- Roll back to the previous version in the registry.

</details>

<details>
<summary><strong>Q12.</strong> Canvas against Studio?</summary>

- Canvas is low-code and visual. Studio is a full IDE.

</details>

## Go deeper

- Chapters: [ML and bias-variance](/docs/bits/api-driven-cloud-architecture/session-7/ml-complexity-bias-variance), [Generations](/docs/bits/api-driven-cloud-architecture/session-7/generations-transfer-transformers), [Life cycle, metrics and SEMMA](/docs/bits/api-driven-cloud-architecture/session-7/life-cycle-metrics-semma), [MLOps, MLflow and SageMaker](/docs/bits/api-driven-cloud-architecture/session-7/mlops-mlflow-sagemaker).
