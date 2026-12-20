---
id: bits-api-s7-ml-complexity
title: "Machine learning, its three changing variables, the model workflow, and bias and variance"
sidebar_label: "1 · ML, complexity and bias-variance"
sidebar_position: 1
slug: /bits/api-driven-cloud-architecture/session-7/ml-complexity-bias-variance
description: "The session 7 deck in order, first part: what machine learning is, why data, model and code all change, the model workflow, and high bias against high variance."
tags: [bits, api, machine-learning, bias-variance]
---

import Infographic from '@site/src/components/Infographic';
import BitsBiasVarianceLab from '@site/src/components/viz/BitsBiasVarianceLab';

**In one line.** A machine-learning system changes in three places at once (data, model and code), so it needs its own way of working, and a model must be neither too simple nor too eager to memorise.

:::tip Before you start
- [Release and readiness](/docs/bits/api-driven-cloud-architecture/session-6/release-and-readiness) for drift, release strategies and the readiness review that this session builds on.
- Reading time about 40 minutes, plus 5 minutes for the code.
- After this chapter you can:
  - say why DevOps alone does not cover machine learning;
  - list the five stages of the model workflow;
  - tell high bias from high variance, and why accuracy can hide a failure.
:::

:::note Source and status
- This chapter follows the class of 12 December 2026 (API Driven Cloud Native Solutions, contact session 7) and the deck "Lecture 7". **Headings are the slide titles, in deck order.**
- The code ran with Python 3.9 and numpy 1.26. The polynomial data are 12 fixed points written in the code, so every number can be reproduced.
- The lab was type-checked, and its numbers match the Python output. It was not opened in a browser for these notes.
- There was no quiz. The practice questions are written for this site.
:::

## In 30 seconds

- A spam filter built by hand is a list of rules. A learned filter is a model trained on thousands of e-mails.
- Everyday example: a student who memorises last year's answers scores 100% on them and fails when the questions change.
- Analogy: bias is a ruler that is too short, variance is a hand that shakes. You want a steady hand on the right ruler.
- Result: with a straight line the test error is 0.432, with a degree-3 curve it is 0.068, with a degree-9 curve it is 0.231.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Model | The trained result of a learning algorithm | A fraud detector |
| Hyper-parameter | A setting chosen before or during training | Learning rate, number of trees |
| Bias | Error from a model that is too simple | A line through a curve |
| Variance | Error from a model too sensitive to its training data | A curve that follows the noise |
| Overfitting | Learning the noise and the details of the training data | 100% on training, poor on new data |
| Underfitting | Failing to capture the real pattern | Calling every cat a fox |
| Class imbalance | One outcome has far more examples than another | 950 recovered, 50 expired |

## Where the session starts

- This is the 7th contact session. The last webinar of the week covered MLOps. If you missed it, watch the recording and go through the materials.
- The agenda:
  - machine learning, and how machines learn from data;
  - the generations of machine learning, which is the evolution of the technology;
  - the steps in building a model, which is the machine-learning pipeline;
  - MLOps, which is how the machine-learning life cycle is managed;
  - MLflow, for tracking and managing experiments, and AWS SageMaker, for cloud-based development and deployment;
  - API-driven pipelines: how models are reached through APIs, built and trained, and made available to users.
- These topics are closely linked. The deck's agenda also lists model development and training, model deployment, monitoring and scalability for the API-driven pipelines.
- Think of an e-commerce website.
  - It develops a recommendation model and deploys it through an API.
  - It monitors whether customers find the recommendations useful.
  - When customer preferences change, it retrains the model with the new data.

## Machine Learning

- Machine learning is a branch of artificial intelligence (AI) and of computer science. It uses data and algorithms to enable AI to imitate the way humans learn, gradually improving its accuracy.
- In **traditional programming** the programmer defines the rules explicitly. There is data, rules such as `if` and `else` or a `switch` condition, and an output.
- In **machine learning training** there is data plus a learning algorithm, and the result is a trained model.
- When the data changes, new data goes onto the trained model, and the model is trained further with it. It then gives predictions.

<Infographic
  src="/img/bits-api/s7-traditional-vs-ml.png"
  alt='Two rows. Traditional programming: data and hand-written rules give an output. Machine learning: thousands of labelled e-mails and a learning algorithm give a trained model, and new data goes through it to a prediction of spam with 98 percent.'
  caption="Where to look: 1. the top row needs a person to write the rules. 2. the bottom row learns the rules from examples. 3. the orange box is the model that later predicts."
/>

- **AI** is the broad field: building machines that perform tasks needing human intelligence, such as an intelligent assistant or an expert system. Chatbots, and APIs for computer vision and natural language processing, come later in the course.
- **Machine learning** is the subset of AI in which machines learn patterns from data. Examples are spam detection, fraud detection and house-price prediction.
  - Spam detection says whether an e-mail is spam.
  - A bank's fraud model uses the transaction data, the IP location and the transaction history.
- **Deep learning** is a subset of machine learning that uses multi-layer neural networks. Examples are face recognition, speech recognition and image classification.
- **Generative AI** sits inside that. It generates new content: text, images, audio and code.
- **Large language models** (LLMs), such as GPT and BERT, are trained on large amounts of data to understand and process language.
- Generative AI and LLMs overlap, but not fully. Not every language model is designed mainly to generate content, and not every generative model is a language model.

### The spam example

- With traditional programming you write rules. If the e-mail contains keywords such as "lottery" or "urgent", mark it as spam.
- With machine learning you have thousands of spam and non-spam e-mails. An algorithm learns which combinations of words and characteristics indicate spam.
- Machine learning learns patterns from data. It does not rely entirely on manually written rules. That is the main point.

## Machine Learning Complexity

- In traditional software development the main thing that changes is the code, and the work is mostly about managing changes to it.
- In machine learning there are **three major changing variables**: data, model and code.

<Infographic
  src="/img/bits-api/s7-ml-three-changing-variables.png"
  alt='Three columns. Data, with schema, sampling over time and volume. Model, with algorithms, more training and experiments. Code, with business needs, bug fixes and configuration. A line below says three changing variables against one in pure software development.'
  caption="Where to look: 1. each column is one thing that changes. 2. the line below is the contrast with pure software development. 3. all three must be versioned and tested."
/>

### Data changes

- The **schema** changes. A data set had name, age, address, phone number and salary, and later another column is added. The structure of the data set has changed.
- The **sampling** changes. Data collected today has different characteristics from data collected a year ago.
- The **volume** changes. A system started with 10,000 records and now has 10 million. It needs more storage and more processing resources.

### Model changes

- The **algorithm** changes. A team used logistic regression, and now uses a random forest.
- There is **more training**: the model is retrained with additional data.
- There are **experiments**: different hyper-parameters and architectures are tried.

### Code changes

- Business requirements change. A bank changes its loan-eligibility rules, and the application code must change.
- Bug fixes and configuration changes also change the code.

### Why DevOps is not enough

- Traditional software had DevOps: conventional testing, rules explicitly programmed, a system driven by code.
- In machine learning the data and the model change, and there are no explicit rules. The behaviour is based on patterns learned from data.
- So DevOps alone will not work for machine-learning software. We need **MLOps**.
- Even when the code stays unchanged, the model's performance may deteriorate, because the real-world data changes. That is the need for MLOps.

:::note Correction
- The recording says that machine learning "is more of code driven". The point being made is the opposite: in machine learning the behaviour is driven by data and learned patterns, not by code alone.
:::

## Model in ML

- A **model** is the output, the trained result, of a machine-learning algorithm. It is used to make predictions or decisions.
- It is the core of a machine-learning system. It is developed, deployed, monitored and maintained as part of an operational pipeline.
- Take house prices.
  - **Phase one, training:** the historical data has the area of the house, the number of rooms and the price. The algorithm learns the relationship between these variables, and the result is a trained predictive model.
  - **Phase two, testing:** give the details of a new house, perhaps with a different area. The trained model predicts a price.
  - During testing the predictions are compared with the actual values to evaluate the model.
  - During production inference the actual output is not known.
- The algorithm is the learning method. The model is the knowledge acquired through that method.
- So there are two phases: model training, and model testing or inference.

## Model Workflow

- A model has a workflow of five stages.
  1. **Model development.** Build and train the model on training data. Select an algorithm, prepare the training data, train the model, tune the hyper-parameters, and evaluate performance.
     - **Hyper-parameters** are the settings chosen before or during training: the learning rate, the number of trees, the tree depth.
  2. **Model versioning.** Keep track of the different versions of a model, developed over time to improve accuracy or adapt to new data.
     - Take a fraud-detection model with versions V1, V2 and V3, each with a different accuracy.
     - Versioning lets you track which model was trained, which data was used, and which model is currently deployed.
     - If a new version performs poorly, you can roll back to the older one.
  3. **Model deployment.** Make the trained model available to real users or applications, through an API.
  4. **Model monitoring.** Check that the deployed model keeps performing correctly. There are three things to watch.
     - **Data drift:** the distribution of the incoming data may change.
     - **Model degradation:** the model's predictive performance falls.
     - **Bias:** the model produces systematic error or unfair results.
  5. **Model retraining.** When new data arrives, or performance deteriorates, retrain, evaluate and redeploy.
- Model development is not a one-time activity. It is a continuous process.

## High Bias in Dataset

- **Bias** is a systematic error. The deck defines it as the difference between the average prediction of the model and the actual value it is trying to predict.
- It arises from the assumptions a model makes.
- A model with high bias is a simple model, too simple to capture the actual patterns in the data. It pays very little attention to the training data. This is **underfitting**.
- It always leads to a **high error on both training and test data**.

<Infographic
  src="/img/bits-api/s7-ml-cat-fox-bias.png"
  alt='A cat on the left labelled actual, an arrow, and a fox on the right labelled predicted.'
  caption="Where to look: 1. the cat is the real image. 2. the fox is what the one-feature model predicted. 3. pointed ears alone cannot tell them apart."
/>

- **The cat and fox example.**
  - We want a model to predict the animal from a photo. We train it on only one attribute, pointed ears.
  - We show it a cat. A fox also has pointed ears, so the model predicts a fox.
  - The model ignores the other features: the facial structure, the size, the body shape, the tail. A model that ignores important features is high bias.
- **The Covid data set example.**
  - The data set has 1,000 patients. The model may predict that every patient will recover, with 95% accuracy.
  - It fails to identify only the patients who expired.
  - This is a **class imbalance**: too much data belongs to a single outcome. Class imbalance and model bias are different things, but the imbalance can lead to systematically poor predictions for the minority class.
- What to do about high bias: the training and testing errors are both high, and the model fails to learn important patterns. Use better feature engineering, select a more appropriate model, and address the class imbalance.

## High Variance in Dataset

- **Variance** is the opposite of bias. It is how sensitive the model is to changes in the training data.
- If the model is allowed to see the data too many times, it learns that data very well, and only that data.
- It captures most patterns, but it also learns from the unnecessary details and from the noise. This is **overfitting**.
- **The student analogy.** A student memorises answers without understanding the underlying concept and scores 100%. When different questions are asked, the student performs poorly. That is overfitting: the data was learned very closely, noise and all, and any change makes the performance poor.
- **The Covid example.** Suppose there are 5 outcomes and each outcome has only 10 rows of data.
  - A complex model will memorise those examples instead of learning general patterns.
  - Any test value will likely be overfitted.
- Having many classes does not by itself cause high variance. But too little data per class increases the risk.
- In a classification problem, too many outcomes (multiple classes) with little data each leads to this.

### Bias against variance

| | High bias | High variance |
| --- | --- | --- |
| Problem | Underfitting | Overfitting |
| Model complexity | Too simple | Too complex |
| Training error | High | Low |
| Test error | High | High |

- The objective is to **balance** bias and variance. The deck says to ensure low variance and low bias in the training data set.
- The total error that we want small is the squared prediction error, which combines the bias and the variance.

:::note Added for this site
- In the usual decomposition, the expected squared prediction error equals bias squared plus variance plus irreducible noise. The class names the balance and the squared error without writing the split.
:::

<Infographic
  src="/img/bits-api/s7-bias-variance-fits.png"
  alt='Three panels fitting 12 noisy points from a sine curve. A straight line misses the curve with training error 0.472 and test error 0.432. A degree 3 curve follows it with errors 0.176 and 0.068. A degree 9 curve wiggles through the points and bends wildly at the edge with errors 0.096 and 0.231.'
  caption="Where to look: 1. the left line is too simple. 2. the middle curve follows the pattern, not the noise. 3. the right curve passes close to every point and then swings wildly at the edge."
/>

## Code you can run

The first block fits polynomials of degree 1, 3 and 9 to the same 12 noisy points, then checks the Covid accuracy trap with 950 recovered and 50 expired patients.

```python
import numpy as np

x_train = np.array([0.02, 0.10, 0.18, 0.27, 0.35, 0.44, 0.52, 0.61, 0.70, 0.79, 0.88, 0.97])
noise = np.array([0.12, -0.18, 0.15, -0.10, 0.20, -0.14, 0.09, -0.16, 0.13, -0.08, 0.17, -0.11])
y_train = np.sin(2 * np.pi * x_train) + noise
x_test = np.linspace(0.05, 0.95, 10)
y_test = np.sin(2 * np.pi * x_test)

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

print("degree  train RMSE  test RMSE")
for degree in (1, 3, 9):
    coef = np.polyfit(x_train, y_train, degree)
    tr = rmse(np.polyval(coef, x_train), y_train)
    te = rmse(np.polyval(coef, x_test), y_test)
    print(f"{degree:>6}  {tr:10.3f}  {te:9.3f}")

recovered, expired = 950, 50
y = np.array([1] * recovered + [0] * expired)
pred = np.ones_like(y)
print("always predict recovered: accuracy", (pred == y).mean(), "recall for expired", ((pred == 0) & (y == 0)).sum() / (y == 0).sum())
```

Output:

```text
degree  train RMSE  test RMSE
     1       0.472      0.432
     3       0.176      0.068
     9       0.096      0.231
always predict recovered: accuracy 0.95 recall for expired 0.0
```

**Reading the output.**

- Degree 1 has high training error (0.472) and high test error (0.432). That is high bias.
- Degree 3 has the lowest test error of the three (0.068). That is the balance.
- Degree 9 has the lowest training error (0.096) and a test error (0.231) more than three times that of degree 3. That is high variance.
- The always-recovered model scores 0.95 accuracy and finds none of the 50 patients who expired. Accuracy alone would call it good.

**Line by line.**

- `np.polyfit(x_train, y_train, degree)` fits the polynomial to the training points only.
- The test points come from the true curve without noise, so the test error measures the pattern, not the noise.
- `recall` here is the share of the 50 expired patients that were found.

<BitsBiasVarianceLab />

**What each control does.**

- Play and Step: raise the degree one at a time from 1 to 10.
- polynomial degree: jump to any degree.
- show test points: hollow squares for the points the fit did not see.

**Try it yourself.**

1. Set the degree to 1. The line misses the curve and the readout says 0.472 and 0.432: both errors are high.
2. Set the degree to 3. The readout says 0.176 and 0.068, the best of these three.
3. Set the degree to 9. Training error falls to 0.096 but test error rises to 0.231, and the curve bends wildly near the right edge.

<Infographic
  src="/img/bits-api/s7-bias-variance-curve.png"
  alt='A line chart against polynomial degree 1 to 10. Training error falls from 0.472 to 0.096. Test error is 0.432 at degrees 1 and 2, falls to 0.049 at degree 5, and rises to 0.231 at degree 9.'
  caption="Where to look: 1. the orange training error only falls. 2. the blue test error falls, then rises. 3. the dashed green line is the best degree, 5 for these 12 points."
/>

## Common mistakes

- **Trusting a high training score.** It feels like success. A degree-9 curve has the best training error and a poor test error. Always judge on data the model did not see.
- **Calling 95% accuracy good.** With 950 recovered and 50 expired patients, predicting "recovered" for everyone scores 0.95. Check the minority class.
- **Fixing high bias with more data.** A model that is too simple stays too simple. Add features or choose a richer model.
- **Fixing high variance with a bigger model.** That makes it worse. Use more data, fewer parameters, or simpler features.

## Practice questions

:::note Added for this site
- The recording had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Name the three changing variables in a machine-learning system and one example of each.</summary>

- Data: the schema, sampling over time or volume changes.
- Model: a new algorithm, more training or new hyper-parameters.
- Code: a business-rule change, a bug fix or a configuration change.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> List the five stages of the model workflow.</summary>

- Model development, model versioning, model deployment, model monitoring, model retraining.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A model has training error 0.40 and test error 0.42. Is it high bias or high variance, and what do you do?</summary>

- Both errors are high and close together: high bias, underfitting.
- Add better features, use a more complex model, and check for class imbalance.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A model has training error 0.02 and test error 0.30. Diagnose and fix it.</summary>

- A large gap with low training error: high variance, overfitting.
- Get more data, simplify the model or the features, or stop training sooner.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why can the code of an unchanged application still produce worse predictions next month?</summary>

- The real-world data changes (data drift), so the patterns the model learned no longer hold. The code did not change, the data did.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Case study: a hospital model scores 95% accuracy on 1,000 patients, of whom 50 expired. It never predicts "expired". Is it a good model, and how would you check?</summary>

- No. Predicting "recovered" for everyone also scores 95%.
- Check recall for the "expired" class, the confusion matrix and F1. Address the class imbalance with resampling, class weights or a different threshold.

</details>

## Go deeper

- Martin Fowler's article on continuous delivery for machine learning (the deck's source for the three changing variables). It was not opened for these notes.
- The deck's definitions of bias and variance are used as given.

## Check yourself

- I can explain why machine learning has three changing variables and DevOps covers one.
- I can describe the five stages of the model workflow.
- I can diagnose high bias and high variance from two error numbers.

## Where to go next

- Next: [Generations of machine learning, transfer learning and transformers](/docs/bits/api-driven-cloud-architecture/session-7/generations-transfer-transformers).
