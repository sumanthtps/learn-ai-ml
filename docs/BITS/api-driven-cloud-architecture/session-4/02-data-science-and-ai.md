---
id: bits-api-s4-data-science-and-ai
title: "Data Science and Its Relation to AI, ML and Deep Learning"
sidebar_label: "2 · Data science and AI"
sidebar_position: 2
slug: /bits/api-driven-cloud-architecture/session-4/data-science-and-ai
description: "Four definitions of data science, the five disciplines it combines, the technologies that power it, and how it overlaps with AI, machine learning and deep learning, with pandas and scikit-learn demos."
tags: [bits, api, data-science, machine-learning]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS S1-26_AIMLCZG549, Lecture 4 (big data and data science)

**In one line.** Data science turns data into knowledge and decisions by combining statistics, programming, machine learning, domain knowledge and communication, and it overlaps with AI and ML without being the same thing.

:::tip Before you start
- You should know the big data workflow and the five Vs: [Big data and the five Vs](/docs/bits/api-driven-cloud-architecture/session-4/big-data-and-the-five-vs).
- Reading time about 15 minutes, plus 3 minutes for the demos.
- After this chapter you can give four definitions of data science, name its five areas with an example each, list its supporting technologies, and explain why a data science project can finish without any machine learning.
:::

## In 30 seconds

A phone company has millions of customers and wants to know who is about to leave. Data science is the discipline that gets that answer from usage records: collect the data, clean it, look for patterns, perhaps predict, and then explain the result so a manager can act. Think of a detective who must find the clue, check it, and also tell the story so the jury understands. Machine learning is one tool in that kit, not the whole kit.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Data science | Extracting knowledge from data with statistics, programming and ML | Finding which customers will churn |
| Churn | A customer discontinuing a subscription | A user cancelling a phone plan |
| Interdisciplinary | Combining several fields | Statistics plus programming plus domain |
| Descriptive statistics | Summaries such as mean, spread and counts | Average monthly sales |
| Machine learning (ML) | Systems that learn patterns from data and predict | A fraud classifier |
| Deep learning (DL) | ML using multi-layer neural networks | An image recogniser |
| Artificial intelligence (AI) | Systems doing tasks associated with intelligence | A chatbot |
| Transformer | A model that uses attention to relate items in a sequence | BERT, GPT-4 |

## The big picture

```mermaid
flowchart LR
  D["Data"] --> M["Maths and<br/>statistics"]
  D --> P["Programming"]
  D --> L["Machine<br/>learning"]
  M --> K["Knowledge"]
  P --> K
  L --> K
  X["Domain<br/>knowledge"] --> K
  K --> V["Communication:<br/>charts, story,<br/>decision"]
```

## The idea in plain words

Data science is the discipline of extracting meaningful information and knowledge from data, using statistics, analytical methods, programming and machine learning. The central idea is how data is transformed into useful knowledge. It is wider than machine learning, and the last part of the chapter shows why.

## Worked example, step by step

A retailer sold 100 phones a month from January to August and 70 a month from September to December (illustrative round numbers chosen for this site; the lecture gives only the 30 percent).

1. Fall per month: $100 - 70 = 30$ phones.
2. Relative fall: $30 / 100 = 0.30$, which is 30 percent.
3. But the number alone is not a story. Ask which product, since when, and why.

In words: a fall of 30 percent is a fact, and the data science work is finding where, when and why. The first demo below recreates this with a twist: the phones fell 30 percent, yet the company total fell much less.

## Where data science is used

- A telecom company analyses customer usage patterns and predicts which customers will discontinue the subscription and which will continue.
- Data science helps the organisation identify those customers and design appropriate retention techniques from the usage data.
- The central idea is how data is transformed into useful knowledge.

## Four definitions of data science

1. **The study of data.** Examining information to understand its characteristics, relationships and patterns.
2. **The art of uncovering insights and trends hiding behind the data.** A hospital may discover that patients with a particular combination of medical conditions have a higher chance of complications. Such patterns become visible only after systematic analysis.
3. **Translating data into a story.** Storytelling means presenting findings so stakeholders can understand them. The story uncovers insights, and the insights support decisions or strategic choices.
   - A company finds that its sales decreased by 30 percent. Presenting only that number is not enough.
   - They must explain which products are affected, when the decline began and which factors may have contributed.
   - Charts, dashboards and explanations communicate the findings.
4. **The whole data life cycle.** Data science involves all aspects of data:
   - collection, where information is gathered from different sources;
   - pre-processing, where the data is cleaned;
   - analysis, where patterns and relationships are explored;
   - prediction, where models estimate the outcome;
   - visualisation, with charts and dashboards;
   - insight, where results are interpreted to support decisions.

```mermaid
flowchart LR
  A["Collection"] --> B["Pre-processing"]
  B --> C["Analysis"]
  C --> D["Prediction"]
  D --> E["Visualisation"]
  E --> F["Insights and<br/>decisions"]
```

## An interdisciplinary field

<Infographic src="/img/bits-api/s4-data-science-venn.png" alt="Overlapping circles of the fields data science combines, including mathematics and statistics, computer science and programming, machine learning and domain knowledge, with data science at the centre" caption="Find the centre where the circles overlap: data science sits where all the fields meet." />

Data science combines the knowledge of several disciplines.

1. **Mathematics and statistics.**
   - Statistics helps us understand distributions, relationships and uncertainty.
   - Correlation analysis shows which two variables are associated.
   - Probability helps predict uncertain outcomes.
2. **Computer science and programming.**
   - Python is used because of its libraries: pandas, NumPy, scikit-learn and Matplotlib.
   - Programming lets data scientists process large data sets and implement analytical algorithms.
3. **Machine learning.**
   - It enables systems to learn patterns from the data and make predictions.
   - A classification model may predict whether a transaction is fraudulent or legitimate.
4. **Domain knowledge.** The field in which the analysis is performed must be understood (domain or business knowledge).
5. **Communication and visualisation.** Results have to be communicated clearly to the decision makers.

**Putting them together: hospital survival.** To predict whether a patient will survive after surgery: statistics to analyse the clinical variables, machine learning to build the predictive model, medical expertise to interpret the results, and visualisation to communicate the findings.

## Supportive technologies

Data science has become more powerful because four things came together.

1. **Powerful algorithms.** Algorithms are procedures used to solve problems. Transformer-based models such as Google BERT and OpenAI's GPT-4 use attention mechanisms to model relationships in a sequence, which makes them effective for large-scale language processing tasks.
2. **Open-source software and tools.** Available to universities, individuals and organisations. Useful libraries: NumPy for numerical computation, pandas for data manipulation, Matplotlib for visualisation, and TensorFlow and PyTorch for deep learning. The slides name Python.
3. **Cloud computing.** It supplies computing power, storage and infrastructure. Training a large language model needs powerful GPU resources, so cloud services such as AWS, Azure and GCP let organisations scale resources with the workload. The slide stresses computational speed, accuracy and cost.
4. **Data storage.** Storage technologies that support growing data set sizes: object storage, relational databases, data warehouses and distributed data systems. The slide stresses capacity and cost.

So data science has become more powerful because we have algorithms, software, computing infrastructure and storage technologies.

:::note Correction
BERT and GPT-4 are transformer models that use attention. LSTMs (long short-term memory networks) are a different, recurrent architecture and are not what BERT or GPT-4 are built on. The slide's spelling "Goole BERT" means Google BERT.
:::

## Relation to AI, ML and deep learning

<Infographic src="/img/bits-api/s4-data-science-ai-ml.png" alt="Nested and overlapping shapes showing artificial intelligence containing machine learning, machine learning containing deep learning, and data science overlapping all of them" caption="Follow the nesting from the outside in: AI, then ML, then deep learning, with data science overlapping across them." />

- Data science, AI and ML overlap, but they are not identical.
- **AI** is the umbrella, the broader goal: to develop systems capable of performing tasks associated with intelligence.
- **Machine learning** is a subset of AI, in which the system learns patterns from data.
- **Deep learning** is a subset of machine learning, based on multi-layer neural networks.
- **Data science** is the overlapping field focused on collecting, processing, analysing and interpreting data. It uses AI, ML and traditional statistics.
- Data science is mainly about extracting knowledge from data. It may use machine learning, but it also includes statistical analysis, visualisation and data engineering.
- So a data science project may produce statistics or dashboards without using machine learning. It may only produce descriptive statistics.

```mermaid
flowchart TB
  AI["AI: broad goal of<br/>intelligent behaviour"] --> ML["Machine learning:<br/>learns from data"]
  ML --> DL["Deep learning:<br/>multi-layer neural networks"]
  DS["Data science:<br/>statistics, dashboards,<br/>data engineering, plus ML"] -.-> AI
```

## Code you can run

The demos use Python 3 with pandas, numpy and scikit-learn. All data is synthetic, generated with fixed seeds.

### Demo 1: a data science project with no machine learning

We recreate the 30 percent story using only descriptive statistics, in a made-up sales table.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
months = pd.period_range("2026-01", periods=12, freq="M")
products = ["phones", "laptops", "audio"]
rows = []
for product, base in zip(products, [100, 80, 60]):
    for i, month in enumerate(months):
        drop = 0.3 if (product == "phones" and i >= 8) else 0.0
        rows.append((str(month), product, round(base * (1 - drop) + rng.normal(0, 3), 1)))
sales = pd.DataFrame(rows, columns=["month", "product", "units"])

total = sales.groupby("month")["units"].sum()
before = total.iloc[:8].mean()
after = total.iloc[8:].mean()
print("average monthly units, Jan-Aug:", round(before, 1))
print("average monthly units, Sep-Dec:", round(after, 1))
print("overall change:", round(100 * (after - before) / before, 1), "percent")

by_product = sales.pivot(index="month", columns="product", values="units")
early = by_product.iloc[:8].mean()
late = by_product.iloc[8:].mean()
print((100 * (late - early) / early).round(1).to_dict())
print("first month below 90 percent of the Jan-Aug level:")
print(total[total < 0.9 * before].index[0])
print(sales.groupby("product")["units"].describe()[["mean", "std", "min", "max"]].round(1))
```

**Reading the output.** Averages for January to August and September to December give an overall change of -12.5 percent, which looks modest. By product it is phones -30.0, audio +1.3 and laptops -0.5. The 30 percent fall is hidden in one product, and September is the first month below 90 percent of the earlier level. That is the story: which product, since when. No model was trained, yet the result supports a decision. A wrong result would be to stop at the total and conclude that all products slipped a little.

**Line by line.**
- `rng.normal(0, 3)` adds small noise so the monthly values are not perfectly flat.
- `groupby("month")["units"].sum()` builds the company total per month.
- `pivot` reshapes the long table so each product is a column, which makes before-and-after means a one-liner.
- `total[total < 0.9 * before].index[0]` finds the first month below the threshold.

### Demo 2: a tiny classifier, for contrast

Now the same toolkit with machine learning added: predict churn for a made-up telecom customer table.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(3)
n = 600
minutes = rng.normal(300, 80, n).clip(20)
complaints = rng.poisson(1.2, n)
churn_chance = 1 / (1 + np.exp(0.012 * (minutes - 250) - 0.7 * (complaints - 1.5)))
churned = (rng.random(n) < churn_chance).astype(int)
df = pd.DataFrame({"minutes": minutes, "complaints": complaints, "churned": churned})

print(df.describe().loc[["mean", "std"]].round(2))
print(df.groupby("churned")[["minutes", "complaints"]].mean().round(2))
print("correlation minutes vs churn:", round(df["minutes"].corr(df["churned"]), 3))
print("correlation complaints vs churn:", round(df["complaints"].corr(df["churned"]), 3))

X_train, X_test, y_train, y_test = train_test_split(
    df[["minutes", "complaints"]], df["churned"], test_size=0.25, random_state=0
)
model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
print("share who churn in test set:", round(float(y_test.mean()), 3))
print("always predict stay accuracy:", round(float(1 - y_test.mean()), 3))
print("model accuracy:", round(float(model.score(X_test, y_test)), 3))
new_customer = pd.DataFrame({"minutes": [120], "complaints": [4]})
print("churn probability for 120 min, 4 complaints:", round(float(model.predict_proba(new_customer)[0, 1]), 3))
```

**Reading the output.** The descriptive part comes first: customers who churned used fewer minutes (263.98 against 325.63 on average) and had more complaints (1.65 against 0.96). The correlation with churn is -0.365 for minutes and 0.288 for complaints. About 32.7 percent churn in the test set, so always predicting "stay" scores 0.673. The model scores 0.733, only a modest gain on this synthetic data, and it gives a customer with 120 minutes and 4 complaints a churn probability of 0.964. The honest reading is that the descriptive statistics already told most of the story, and the model adds a score per customer, which is what a retention campaign needs.

**Line by line.**
- `rng.poisson(1.2, n)` makes complaint counts, small whole numbers.
- `train_test_split(..., random_state=0)` holds back a quarter of the customers so the score is not measured on data the model saw.
- `model.score` returns accuracy, the share of test customers predicted correctly.
- `predict_proba(...)[0, 1]` is the probability of class 1, churn.

:::note Added for this site
The two demos, their synthetic data and the churn model were written for this site. The lecture names the telecom and sales examples but gives no code or numbers for them.
:::

## Common mistakes

1. **"Data science means machine learning."** It feels right because ML gets the headlines. Many projects deliver statistics and dashboards only. Use ML when a prediction is needed.
2. **Reporting a number without a story.** "Sales fell 30 percent" invites questions. Say which product, when it began and what may have contributed.
3. **Treating the fields as separate jobs.** A model with no domain knowledge can be accurate and useless. Pair statistics and code with someone who knows the field.
4. **Mixing up AI, ML and deep learning.** They are nested: deep learning inside ML inside AI. Data science overlaps all three but is defined by its aim, knowledge from data.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Give the four definitions of data science in a few words each.</summary>

The study of data; the art of uncovering insights and trends; translating data into a story; and the whole life cycle from collection to insight.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which discipline helps decide whether two variables are associated?</summary>

Mathematics and statistics, through correlation analysis.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> In the hospital survival example, which of the five areas does each task belong to: interpreting results, building the predictive model, analysing clinical variables, presenting to the doctors?</summary>

Interpreting: domain knowledge. Building the model: machine learning. Analysing clinical variables: statistics. Presenting: communication and visualisation.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why can a data science project use no ML at all?</summary>

Data science also includes statistics, visualisation and data engineering. A dashboard of descriptive statistics already turns data into a decision aid.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> In Demo 2 the model is only 6 points better than always predicting stay. What would you check before trusting it?</summary>

The class balance (32.7 percent churn), whether accuracy is the right measure when the wrong error costs more, and whether the model was tested on customers it had not seen. Also compare against the simple descriptive rules, which already separate the groups.

</details>

## Go deeper

- The overlap picture on the slides cites a ScienceDirect topic page on artificial intelligence: https://www.sciencedirect.com/topics/physics-and-astronomy/artificial-intelligence (not opened while writing this chapter).
- Next in the course: [Data science in practice](/docs/bits/api-driven-cloud-architecture/session-4/data-science-in-practice).

## Check yourself

- I can give four definitions of data science and a short example for each.
- I can name the five areas data science combines and say what each adds.
- I can list four technologies that made data science more powerful.
- I can draw the nesting of AI, ML and deep learning, and place data science across it.
- I can explain why a data science project may use no machine learning.

## Where to go next

Next: [Data science in practice](/docs/bits/api-driven-cloud-architecture/session-4/data-science-in-practice). Related: [Big data and the five Vs](/docs/bits/api-driven-cloud-architecture/session-4/big-data-and-the-five-vs).
