---
id: bits-api-s7-prereqs
title: "Before you start: the small ideas behind machine learning, metrics and MLflow"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/api-driven-cloud-architecture/session-7/before-you-start
description: "Plain background for session 7: training against testing, error and average error, accuracy against recall, what a file store is, and a version with an alias, each with a small number you can check by hand."
tags: [bits, api, prerequisites, machine-learning]
---

**In one line.** Session 7 assumes five small ideas: split the data, measure an error, count the four outcomes of a yes-or-no test, keep versions, and point a name at one of them.

:::tip Before you start
- You should have read the session 6 chapters on pipelines, or know what a pipeline is.
- Reading time about 15 minutes. After this page you can:
  - compute an average error and a percentage by hand;
  - fill a confusion matrix from a list of predictions;
  - explain a version and an alias.
:::

## In 30 seconds

- A model learns from some data and is judged on data it has not seen.
- An error is the gap between a guess and the truth. Averaging the gaps gives one number.
- A yes-or-no test has four outcomes: right yes, wrong yes, wrong no, right no.
- Versions are numbered copies. An alias is a name pointing at one of them.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Training set | Data the model learns from | 70 of 100 e-mails |
| Test set | Data held back to judge it | The other 30 |
| Error | Guess minus truth | Predicted 210, actual 200: error +10 |
| Average | Sum divided by count | (10 + 10 + 30) / 3 = 16.7 |
| Version | A numbered saved copy | v1, v2, v3 |
| Alias | A movable name | production points at v2 |

## 1. Train and test

- Split 100 labelled e-mails: 70 to learn from, 30 held back.
- A model that scores 100% on the 70 and 60% on the 30 has memorised.
- Judge on the 30.

## 2. An error and an average

- A house sells for 200 and the model says 210. The error is +10.
- Errors of +10, -10 and +30: take the sizes 10, 10, 30. The average is 50 / 3 = **16.67**.
- Squaring first gives 100, 100, 900. Their mean is 366.7, and the root is **19.15**. The big error weighs more.

## 3. Four outcomes

- Ten e-mails, 4 really spam. The filter flags 3, and 2 of them are spam.
- Right yes: 2. Wrong yes: 1. Wrong no (missed spam): 2. Right no: 5.
- Accuracy is (2 + 5) / 10 = **0.7**. Of the 4 real spam, only 2 were found: recall **0.5**.

## 4. A percentage of a rare thing

- 1,000 patients, 50 expired. Saying "recovered" for everyone is right 950 times: **95%**.
- It finds 0 of the 50. A high percentage can hide a total failure on the rare class.

## 5. Versions and an alias

- Save a model three times: v1, v2, v3.
- A name `production` points at v3. If v3 is bad, point the name at v2. Nothing was retrained or deleted.

## Check yourself

- I can compute the average of 10, 10 and 30.
- I can compute recall from a list of four counts.
- I can say what moving an alias does.

## Where to go next

- Start with [Machine learning, complexity and bias-variance](/docs/bits/api-driven-cloud-architecture/session-7/ml-complexity-bias-variance).
