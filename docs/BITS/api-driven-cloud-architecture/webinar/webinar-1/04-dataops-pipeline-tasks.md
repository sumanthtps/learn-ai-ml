---
id: bits-api-web1-dataops-tasks
title: "DataOps and the data-science pipeline tasks: from raw patient data to feature importance"
sidebar_label: "Webinar 1 · DataOps tasks"
sidebar_position: 5
slug: /bits/api-driven-cloud-architecture/webinar/web1/dataops-tasks
description: "The nine tasks of a Covid patient data pipeline, built up in small runnable stages: basic statistics, encoding, normalisation, binning, chi-square, correlation, plots and feature importance, with every statistic worked by hand and then printed."
tags: [bits, api, webinar]
---

import Infographic from '@site/src/components/Infographic';
import BitsPipelineStagesLab from '@site/src/components/viz/BitsPipelineStagesLab';

**In one line.** DataOps turns a handful of data-science scripts into a pipeline you can run again and again, and each script (task) answers one question about the data.

:::note Source and status
- Webinar 1 of API Driven Cloud Native Solutions (S1-26_AIMLCZG549), held on 24 November 2026.
- This chapter covers the data part of the webinar: the hand-over from the three API styles to DataOps, the patient data set, the project layout and the nine tasks up to feature importance.
- The next chapter covers turning the tasks into a flow, the deployment and the closing questions: [Prefect flow, deployment and questions](/docs/bits/api-driven-cloud-architecture/webinar/web1/prefect-flow).
- The code comes from the webinar's code package, module `04_dataops_pipeline`. The package's own `README.md`, `.env` files and Prefect Cloud helpers were not used or run.
- Every block was run with Python 3.12.4, pandas 3.1.2, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2 and seaborn 0.13.2.
- The nine package task scripts were also run unchanged from a copy. Their printed numbers equal the blocks below.
- Prefect was not installed or run for this chapter. The tasks run here as plain Python.
- The package data set is synthetic. The package's generator reproduces the shipped CSV file exactly, apart from line endings.
- The webinar had no quiz. The practice questions are added for this site.
- The lab was type-checked. It was not opened in a browser.
:::

:::tip Before you start
- You should know what a table of rows and columns is, and have used pandas a little: [Data science in practice](/docs/bits/api-driven-cloud-architecture/session-4/data-science-in-practice).
- You should know the five Vs of big data: [Big data and the five Vs](/docs/bits/api-driven-cloud-architecture/session-4/big-data-and-the-five-vs).
- Reading time: about 60 minutes, plus 10 minutes to run the code.
- After this chapter you can:
  - describe a data set with basic statistics and say whether it is clean enough to continue;
  - choose an encoding for a column and a binning rule for a number;
  - read a chi-square result and a Pearson correlation without over-claiming;
  - train a decision tree and a random forest and read their feature importances.
:::

## In 30 seconds

- Everyday example: a hospital sends you a patient table every two minutes.
- Each time you must count rows, find gaps, turn words into numbers, test a few ideas and report which facts matter most.
- Doing this by hand each time is slow and easy to get wrong.
- DataOps is the habit of writing each step as a small script (a task) and running the steps in a fixed order, automatically.
- Analogy: a car-wash line. Each station does one job, the car always passes the stations in the same order, and the line runs all day without you.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| DataOps | Practices for automating, monitoring and improving data pipelines | A script chain that refreshes every 120 seconds |
| Task | One small script that does one job on the data | `Encoding.py` |
| Feature | One column used to describe each row | `Age`, `Gender`, `DaysOfStay` |
| Encoding | Turning words into numbers a model can read | `M` becomes 1, `F` becomes 0 |
| Normalisation | Rescaling a number to a common range, here 0 to 1 | Age 51 becomes 0.5319 |
| Binning | Cutting a number into buckets | Age 1 to 95 into 5 age groups |
| Chi-square test | Asks whether two category columns are linked | Gender against severity |
| p-value | How surprising the data would be if there were no link | 0.0806 |
| Pearson correlation | A number from -1 to 1 for how two numbers move together | Age and days of stay: 0.2267 |
| Feature importance | How much a trained model leaned on each column | Covid_Severity 0.3504 |

## The big picture

```mermaid
flowchart LR
  A["REST<br/>public CRUD APIs"] --> D["Data in<br/>the systems"]
  B["GraphQL<br/>client-shaped queries"] --> D
  C["gRPC<br/>service to service calls"] --> D
  D --> E["Data pipeline<br/>clean, analyse, model"]
  E --> F["Insights<br/>numbers and plots"]
  E --> G["DataOps<br/>run it on a schedule"]
```

- Caption: the three API styles keep the data updated; the pipeline turns that data into insight; DataOps keeps the pipeline running.

## From the three services to the data

- REST, GraphQL and gRPC are responsible for sets of create, read, update and delete (CRUD) operations.
- Those operations interact with processes and get the data updated in the systems.
- To go deeper into the data itself, other technologies come in. These belong partly to the data warehouse side, for example saving the data at specified locations.
- On top of the saved data you apply statistical algorithms and fetch results that you analyse. In short, you infer things from the data.
- The steps in that streamlined chain:
  1. Extract the data from a set of applications, upfront.
  2. Run a cleansing process, which means cleaning the data.
  3. Generate meaningful insights from the data.
  4. Organise it into a structured format.
  5. Apply machine learning algorithms, or other calculations on top of the data.
  6. Provide insights with visualisations.
- If the process repeats, you can orchestrate it and streamline the continued process.
- Streamlining the process and orchestrating the data pipelines is what is called DataOps.
- DataOps can run on a daily basis.
- If the data is saved on a specific storage service, you may need to talk about big data.

**Worked example.** A hospital system exposes a REST endpoint that lists patients.

1. Day 1: someone calls `GET /patients`, copies the result into a spreadsheet and counts by hand. This takes 40 minutes.
2. Day 2: they do it again and forget to remove two empty rows. The counts differ by 2.
3. With a pipeline the same steps run from one command. Empty rows are removed in the same way every time.

- In words: a pipeline is the same recipe, written down once and run the same way each time.

## The patient data set and the five Vs

- The demo uses a patient data set from the recent Covid pandemic. In this package the data is synthetic: a generator script creates it.
- Each patient is one row. The columns, called **features** when they help make decisions, are:
  - `PatientID`, `Age`, `Gender`, `Comorbidities` (other illnesses), `Remdesivir` (a drug, yes or no);
  - `Covid_Severity` (Mild, Moderate, Severe), `DaysOfStay` and `DischargeType` (Recovered, Transferred or Death).
- The questions the data can answer: with what severity was the person infected, and within how many days did they recover or leave?
- Looked at as big data, the five Vs apply:

| V | Meaning here | Number in this demo |
| --- | --- | --- |
| Volume | How much data arrives in each cycle | Millions of records per cycle in a real setting. The demo file has 1,232 rows. |
| Velocity | How often the data is refreshed | Every 120 seconds, so every two minutes |
| Variety | The kinds of data handled | Structured only: no images, no XML or JSON files |
| Veracity | How trustworthy the data is, and how it is cleansed | Missing values and nulls are dropped. The demo file has 0 missing values. |
| Value | What the data is worth once cleaned | The features that help make decisions |

- Veracity in this demo: a few null or missing values are removed, and rows that are not in the right format are dropped.
- Value generation: of all these features, which ones are helpful for making decisions? The last task of the pipeline answers that.

:::note Added for this site
- The class chapter [Big data and the five Vs](/docs/bits/api-driven-cloud-architecture/session-4/big-data-and-the-five-vs) explains each V in depth.
:::

## The data science process

- A data science process has stages, and the pipeline follows them. The common name for them is OSEMN, said "awesome".

| Stage | What it means | Tasks that belong to it |
| --- | --- | --- |
| Obtain | Acquire the raw data and say which scripts do it | Load the CSV (`BasicStats`) |
| Scrub | Handle missing values and clean the data | `BasicStats` checks for gaps |
| Explore | Visualise the data and run statistical analysis | Chi-square, correlation, Pearson, plots |
| Model | Train a model on each cycle's data so results stay accurate | Encoding, normalisation, binning, feature importance |
| iNterpret | Read the results: expected against predicted | Reading the statistics and importances |

- Under Model, the data is encoded, normalised and binned so that the model can use it. The pipeline then finds which feature is relevant for the analysis.

```mermaid
flowchart LR
  O["Obtain<br/>load the CSV"] --> S["Scrub<br/>count gaps"]
  S --> E["Explore<br/>chi-square, correlation, plots"]
  E --> M["Model<br/>encode, scale, bin, trees"]
  M --> N["iNterpret<br/>read the numbers"]
```

- Caption: the five stages in order; each pipeline task sits in one of them.

## Structuring the process as DataOps

- Structured, the data science work involves these stages:
  1. Define the problem.
  2. Prepare the data.
  3. Train the model.
  4. Evaluate the model.
  5. Deploy.
  6. Monitor.
- All of this set of operations is called DataOps.
- You create a structured pipeline, called a data pipeline, and orchestrate it so that it runs daily or at whatever frequency you need to extract and evaluate the data.

## The project layout

- The code base is split by job. These are the individual tasks, run each time data arrives.

```text
04_dataops_pipeline/
  tasks/            one script per job (nine scripts)
  data/             the source data (Covid_data.csv)
  output/           saved plots
  flows/            the order of execution (next chapter)
  prefect.yaml      deployment descriptor
  .prefectignore    files left out of a deployment
  requirements.txt  libraries to install
  generate_synthetic_data.py
```

- `tasks` holds the actions to perform on the data set. `data` holds all the source data. `output` is where the visualisations are saved.
- `flows` is the structured way to streamline execution: it says in which order each task runs and builds the data pipeline.
- `prefect.yaml`, `.prefectignore` and `requirements.txt` are for operations, to make the pipeline run automatically.
- `requirements.txt` sets up the environment on a local machine or a remote server.
- To deploy the project to a remote server or a container, the whole project must follow this structure.
- Scheduling tools such as Prefect or Airflow need a deployment descriptor file that they read to order the execution.
- The order of this chapter: tasks first, then flows, then outputs, then orchestration. Flows and orchestration are in the [next chapter](/docs/bits/api-driven-cloud-architecture/webinar/web1/prefect-flow).

```mermaid
flowchart TD
  CSV["data/Covid_data.csv"] --> T["tasks/<br/>nine scripts"]
  T --> OUT["output/<br/>plots"]
  T --> FL["flows/<br/>order of the tasks"]
  FL --> PY["prefect.yaml<br/>schedule and entry point"]
  REQ["requirements.txt"] --> ENV["environment<br/>local or remote"]
  PY --> ENV
```

- Caption: tasks read the data and write plots; flows order the tasks; the descriptor and the requirements let a server run it.

:::note Added for this site
- The package's top-level `README.md` still holds leftover merge-conflict markers at its top and bottom. The module's own README names a `docs/` folder and a `data/generate_synthetic_data.py` that are not in the zip. The generator sits at the module root.
- The `flows/` folder is in the zip: `workflow_covidex.py`, `flowAPI.py`, `deploymentAPI.py` and `config.py`.
:::

## Generating the data

- A script generates sample data. It is shared with the project so that you can generate more records. It creates the data set dynamically and saves it locally.
- That is how the Covid data set was created.

**Worked example.** The generator uses a seed, which fixes the random numbers.

1. With seed 13 it draws 1,232 ages from a bell curve centred on 50, with spread 18, clipped to 1 to 95.
2. Severity is built from age and comorbidity plus noise. Gender is left out on purpose, so gender and severity should be unrelated.
3. Days of stay and discharge type are built from severity, age and noise.

- In words: the data is made up, but the made-up rules are known. That lets you check whether a test finds what you built in.

The next block writes `data/Covid_data.csv`. Run it once before the other blocks.

```python
import os

import numpy as np
import pandas as pd

rng = np.random.default_rng(seed=13)
N = 1232

age = np.clip(rng.normal(50, 18, N), 1, 95).astype(int)
gender = rng.choice(["M", "F"], size=N, p=[0.52, 0.48])

options = ["No_Comorbidity", "Diabetes", "Hypertension", "Diabetes+Hypertension", "Cardiac"]
comorbidities = []
for a in age:
    if a < 40:
        p = [0.75, 0.10, 0.08, 0.04, 0.03]
    elif a < 65:
        p = [0.50, 0.20, 0.18, 0.08, 0.04]
    else:
        p = [0.30, 0.22, 0.25, 0.15, 0.08]
    comorbidities.append(rng.choice(options, p=p))
comorbidities = np.array(comorbidities)

score = (
    (age - 50) / 40.0
    + np.where(comorbidities == "No_Comorbidity", 0, 0.6)
    + np.where(comorbidities == "Diabetes+Hypertension", 0.6, 0)
    + rng.normal(0, 0.6, N)
)
severity = pd.cut(score, bins=[-np.inf, -0.2, 0.6, np.inf],
                  labels=["Mild", "Moderate", "Severe"]).astype(str)

prob = np.select([severity == "Mild", severity == "Moderate", severity == "Severe"], [0.10, 0.45, 0.80])
remdesivir = np.where(rng.random(N) < prob, "Yes", "No")

effect = np.select([severity == "Mild", severity == "Moderate", severity == "Severe"], [3, 8, 16])
days = np.clip((age * 0.008 + effect + rng.normal(0, 10.0, N)).round().astype(int), 1, 45)

d_score = (
    np.select([severity == "Mild", severity == "Moderate", severity == "Severe"], [0, 1, 2])
    + (days > 20).astype(int)
    + rng.normal(0, 0.7, N)
)
discharge = np.select([d_score < 1.2, d_score < 2.4], ["Recovered", "Transferred"], default="Death")

df = pd.DataFrame({
    "PatientID": np.arange(1, N + 1), "Age": age, "Gender": gender,
    "Comorbidities": comorbidities, "Remdesivir": remdesivir,
    "Covid_Severity": severity, "DaysOfStay": days, "DischargeType": discharge,
})
os.makedirs("data", exist_ok=True)
df.to_csv("data/Covid_data.csv", index=False)
print(df.shape)
print(df.head(3).to_string())
```

**Reading the output.**

```text
(1232, 8)
   PatientID  Age Gender          Comorbidities Remdesivir Covid_Severity  DaysOfStay DischargeType
0          1   82      M           Hypertension         No           Mild          21     Recovered
1          2    1      M  Diabetes+Hypertension         No           Mild           1     Recovered
2          3   67      F         No_Comorbidity         No       Moderate           1   Transferred
```

- 1,232 rows and 8 columns: this is the shape every later block starts from.
- The first three rows equal the first three rows of the package file. The whole content equals the shipped CSV, apart from line endings.

**Line by line.**

- `np.random.default_rng(seed=13)` makes the random draws repeatable.
- `np.clip(..., 1, 95)` forces every age into the range 1 to 95.
- `"No_Comorbidity"` replaces the word `None`, because pandas reads the text `None` as a missing value.
- `np.select` picks a value by the first condition that is true.

## Task 1: basic statistics

- Basic statistics describe the data set file: how many rows it has and how many columns it has.
- Each time data arrives, this is the first task to run.
- The task has a `load_data` definition that reads the CSV file and returns it.
- The main execution then views the insights of the data. Here the missing values are handled and the data frame is described.
- In the OSEMN stages this task is Obtain and Scrub: "is this data clean enough to go on?"

**Worked example.** A table of 4 patients has these ages: 30, 40, none, 60.

1. Rows: 4. Columns: 1.
2. Missing: 1 of 4, which is 25%.
3. Mean of the three known ages: $(30 + 40 + 60)/3 = 43.33$.

- In words: count first, then summarise, because a gap changes every later number.

Stage 1 is the smallest working version: read the file and print its shape.

```python
import pandas as pd

df = pd.read_csv("data/Covid_data.csv")
print(df.shape)
print(df.head(3).to_string())
```

```text
(1232, 8)
   PatientID  Age Gender          Comorbidities Remdesivir Covid_Severity  DaysOfStay DischargeType
0          1   82      M           Hypertension         No           Mild          21     Recovered
1          2    1      M  Diabetes+Hypertension         No           Mild           1     Recovered
2          3   67      F         No_Comorbidity         No       Moderate           1   Transferred
```

- The shape is 1,232 rows and 8 columns. The first rows show the raw values.

Stage 2 adds the checks: missing values per column and the type of each column.

```python
import pandas as pd

df = pd.read_csv("data/Covid_data.csv")
print("rows x columns:", df.shape[0], "x", df.shape[1])
print("missing per column:")
print(df.isnull().sum().to_string())
print("types:")
print(df.dtypes.to_string())
```

**Reading the output.**

```text
rows x columns: 1232 x 8
missing per column:
PatientID         0
Age               0
Gender            0
Comorbidities     0
Remdesivir        0
Covid_Severity    0
DaysOfStay        0
DischargeType     0
types:
PatientID         int64
Age               int64
Gender              str
Comorbidities       str
Remdesivir          str
Covid_Severity      str
DaysOfStay        int64
DischargeType       str
```

- Every column has 0 missing values, so nothing needs dropping here.
- `int64` is a whole number. `str` is text. In older pandas versions text columns show as `object`.
- A column with a surprising type is the first sign of a bad file: for example a number stored as text.

Stage 3 adds the summary statistics and wraps the steps in functions, as in the package task, without the package's logging calls.

```python
import pandas as pd

DATA_PATH = "data/Covid_data.csv"


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def basic_stats(df):
    missing = df.isnull().sum()
    print("shape:", df.shape)
    print("missing:", int(missing.sum()))
    print(df.describe().round(2).to_string())
    return {
        "shape": df.shape,
        "missing_total": int(missing.sum()),
        "dtypes": df.dtypes.astype(str).to_dict(),
    }


result = basic_stats(load_data())
print(result["shape"], result["missing_total"])
```

**Reading the output.**

```text
shape: (1232, 8)
missing: 0
       PatientID      Age  DaysOfStay
count    1232.00  1232.00     1232.00
mean      616.50    49.36       11.37
std       355.79    17.85        9.24
min         1.00     1.00        1.00
25%       308.75    38.00        3.00
50%       616.50    50.00       10.00
75%       924.25    61.00       18.00
max      1232.00    95.00       45.00
(1232, 8) 0
```

- `count` is 1,232 for each numeric column, which matches the row count: no gaps.
- `mean` of `Age` is 49.36 and its middle value (`50%`) is 50. The two are close, so ages are roughly balanced around 50.
- The statistics are generated from the numerical columns only, not from the categorical ones. `Gender` and `DischargeType` are missing from the table on purpose.
- `PatientID` appears too. Its mean, 616.50, means nothing: an identifier is a label, not a quantity.

**Line by line.**

- `df.isnull().sum()` counts the empty cells in each column.
- `df.describe()` reports count, mean, standard deviation (std), minimum, quartiles and maximum for numeric columns.
- `df.dtypes.astype(str).to_dict()` turns the column types into a plain dictionary a later task could read.

## Task 2: encoding

- The data set has three kinds of columns: categorical, numerical and ordinal.
- A model cannot read raw words such as `M` or `Mild`. To make the columns usable for evaluation, they are encoded.
- Three techniques are used:
  - **One-hot encoding** for nominal category columns, where there is no order. `Comorbidities` is the example.
  - **Binary encoding** for a category column with two values such as yes or no, which becomes 0 or 1. `Gender` and `Remdesivir` are the examples.
  - **Label encoding** for a column whose values have an order. `Covid_Severity` holds mild, moderate and severe.
- The script generates the encoded values for the three kinds of columns.

```mermaid
flowchart TD
  Q{"What kind of column?"}
  Q -->|"no order, many values"| H["One-hot<br/>one 0/1 column per value"]
  Q -->|"two values"| B["Binary<br/>0 or 1"]
  Q -->|"ordered values"| L["Label<br/>0, 1, 2 in the real order"]
```

- Caption: the type of the column decides the encoding, not the other way round.

**Worked example.** `Comorbidities` has 5 values.

1. One-hot gives 5 new columns, one per value.
2. A patient with `Hypertension` gets 1 in `Comorbidities_Hypertension` and 0 in the other four.
3. Every row therefore sums to 1 across the five columns.
4. Columns: 8 original + 5 one-hot + 2 binary + 1 label = 16.

- In words: one-hot gives each word its own switch, and exactly one switch is on.

Stage 1 is one-hot for one column.

```python
import pandas as pd

df = pd.read_csv("data/Covid_data.csv")
one_hot = pd.get_dummies(df["Comorbidities"], prefix="Comorbidities")
print(one_hot.shape)
print(df["Comorbidities"].head(3).tolist())
print(one_hot.head(3).astype(int).to_string())
print("each row sums to:", sorted(set(one_hot.sum(axis=1).tolist())))
```

**Reading the output.**

```text
(1232, 5)
['Hypertension', 'Diabetes+Hypertension', 'No_Comorbidity']
   Comorbidities_Cardiac  Comorbidities_Diabetes  Comorbidities_Diabetes+Hypertension  Comorbidities_Hypertension  Comorbidities_No_Comorbidity
0                      0                       0                                    0                           1                             0
1                      0                       0                                    1                           0                             0
2                      0                       0                                    0                           0                             1
each row sums to: [1]
```

- The new table has 5 columns. The row for `Hypertension` has a 1 only in the Hypertension column.
- Every row sums to 1, so the encoding lost no information.

Stage 2 adds binary encoding and the label encoding with a stated order.

```python
import pandas as pd

df = pd.read_csv("data/Covid_data.csv")
out = pd.DataFrame(index=df.index)
for col in ("Gender", "Remdesivir"):
    categories = sorted(df[col].unique())
    mapping = {categories[0]: 0, categories[1]: 1}
    out[col + "_binary"] = df[col].map(mapping)
    print(col, "->", mapping)
print(out.head(3).to_string())

order = ["Mild", "Moderate", "Severe"]
label = df["Covid_Severity"].map({name: i for i, name in enumerate(order)})
print(label.value_counts().sort_index().to_string())
```

**Reading the output.**

```text
Gender -> {'F': 0, 'M': 1}
Remdesivir -> {'No': 0, 'Yes': 1}
   Gender_binary  Remdesivir_binary
0              1                  0
1              1                  0
2              0                  0
Covid_Severity
0    341
1    419
2    472
```

- `F` becomes 0 and `M` becomes 1, because the values are sorted alphabetically and the first one gets 0.
- The label counts, 341, 419 and 472, equal the counts of Mild, Moderate and Severe.

Stage 3 is the package's encoding task in one block, and it shows why the order is written out.

```python
import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("data/Covid_data.csv")
levels = pd.Series(["Low", "Medium", "High", "Low"])
print("sklearn alphabetical:", LabelEncoder().fit_transform(levels).tolist())
print("clinical order      :", levels.map({"Low": 0, "Medium": 1, "High": 2}).tolist())

SEVERITY_ORDER = ["Mild", "Moderate", "Severe"]
one_hot = pd.get_dummies(df["Comorbidities"], prefix="Comorbidities")
binary = pd.DataFrame({
    "Gender_binary": df["Gender"].map({"F": 0, "M": 1}),
    "Remdesivir_binary": df["Remdesivir"].map({"No": 0, "Yes": 1}),
})
label = df["Covid_Severity"].map({n: i for i, n in enumerate(SEVERITY_ORDER)}).rename("Covid_Severity_label")
encoded = pd.concat([df, one_hot, binary, label], axis=1)
print("encoded shape:", encoded.shape)
print(list(encoded.columns[8:]))
```

**Reading the output.**

```text
sklearn alphabetical: [1, 2, 0, 1]
clinical order      : [0, 1, 2, 0]
encoded shape: (1232, 16)
['Comorbidities_Cardiac', 'Comorbidities_Diabetes', 'Comorbidities_Diabetes+Hypertension', 'Comorbidities_Hypertension', 'Comorbidities_No_Comorbidity', 'Gender_binary', 'Remdesivir_binary', 'Covid_Severity_label']
```

- The first line is the failure case. Sorted alphabetically, `High` comes first, so scikit-learn's label encoder gives `[1, 2, 0, 1]`: High is 0, Low is 1, Medium is 2.
- That ranks High below Low. The explicit order gives `[0, 1, 2, 0]`.
- The encoded table has 16 columns: the 8 original ones and 8 new ones.

:::note Correction
- For the labels Mild, Moderate and Severe, alphabetical order is also the clinical order. Scikit-learn's encoder would give the same numbers here.
- Write the order out anyway, as the code does. The labels Low, Medium and High show what goes wrong when the two orders differ.
:::

**Line by line.**

- `pd.get_dummies(df[column], prefix=column)` makes one column per distinct value. The prefix names them `Comorbidities_Cardiac` and so on.
- `df[col].map(mapping)` replaces each value by the number in the dictionary.
- `pd.concat([...], axis=1)` puts the new columns beside the old ones, so the row count stays at 1,232.

## Task 3: normalisation

- The only numerical column used here is age. Age is a numerical value.
- Min-max scaling is applied to it. The package adds the result as a new column, so the original age stays.
- The rule maps the smallest age to 0 and the largest to 1:

$$x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$$

- In words: the new value is how far along the range the old value sits, from 0 at the minimum to 1 at the maximum.

**Worked example.** In this data the smallest age is 1 and the largest is 95.

1. Range: $95 - 1 = 94$.
2. Age 51: $(51 - 1)/94 = 0.5319$.
3. Age 82: $(82 - 1)/94 = 0.8617$.
4. Age 1 gives 0 and age 95 gives 1.

Stage 1 does the arithmetic by hand with pandas.

```python
import pandas as pd

df = pd.read_csv("data/Covid_data.csv")
lo, hi = df["Age"].min(), df["Age"].max()
print("min", lo, "max", hi)
for age in (1, 51, 67, 82, 95):
    print(age, "->", round((age - lo) / (hi - lo), 6))
```

**Reading the output.**

```text
min 1 max 95
1 -> 0.0
51 -> 0.531915
67 -> 0.702128
82 -> 0.861702
95 -> 1.0
```

- Age 51 gives 0.531915 and age 82 gives 0.861702, as in the worked example.
- Age 1 and age 95 give the ends 0.0 and 1.0.

Stage 2 uses the library scaler as the package does, then counts how many people have each age.

```python
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("data/Covid_data.csv")
scaled = MinMaxScaler().fit_transform(df[["Age"]])
df["Age_normalized"] = scaled
print(df[["Age", "Age_normalized"]].head(5).to_string())
print("scaled range:", df["Age_normalized"].min(), df["Age_normalized"].max())
print("shape after:", df.shape)

raw_counts = df["Age"].value_counts()
scaled_counts = df["Age_normalized"].value_counts()
print("most common raw ages:", raw_counts.head(3).to_dict())
print("same count profile after scaling:", sorted(raw_counts.tolist()) == sorted(scaled_counts.tolist()))
print("ages seen once:", int((raw_counts == 1).sum()), "ages seen twice or less:", int((raw_counts <= 2).sum()))
print("persons aged 82:", int(raw_counts[82]), "persons aged 51:", int(raw_counts[51]))
```

**Reading the output.**

```text
   Age  Age_normalized
0   82        0.861702
1    1        0.000000
2   67        0.702128
3   51        0.531915
4   73        0.765957
scaled range: 0.0 1.0
shape after: (1232, 9)
most common raw ages: {51: 38, 56: 37, 54: 35}
same count profile after scaling: True
ages seen once: 3 ages seen twice or less: 10
persons aged 82: 8 persons aged 51: 38
```

- The scaler gives the same values as the hand rule. The new column takes the table to 9 columns.
- Each age keeps the same number of people after scaling. The profile of counts is the same, so the check prints `True`.
- Most ages have many people. Only 3 ages occur once and only 10 occur twice or less.
- Age 82 has 8 people. The most common age is 51, with 38 people.

:::note Correction
- Scaling only rewrites each age on a 0 to 1 scale. It does not group people, and it does not change how many have each age.
- Counting how many people have each age is a separate step: `value_counts`. In this data the busiest age is 51, not 82.
:::

Stage 3 shows when min-max scaling misleads.

```python
import pandas as pd

ages = pd.Series([20, 30, 40, 200])
scaled = (ages - ages.min()) / (ages.max() - ages.min())
print(scaled.round(4).tolist())

clean = pd.Series([20, 30, 40, 50])
print(((clean - clean.min()) / (clean.max() - clean.min())).round(4).tolist())
```

**Reading the output.**

```text
[0.0, 0.0556, 0.1111, 1.0]
[0.0, 0.3333, 0.6667, 1.0]
```

- One extreme value, 200, squeezes the three ordinary ages into 0 to 0.11.
- Without the extreme value, the same three ages spread over 0 to 0.67.
- Min-max scaling depends on the two extremes, so check for outliers first.

:::note Added for this site
- The package's docstring gives the reason for scaling: a column with large raw values should not dominate distance-based or gradient-based models just because of its size.
- Tree models, such as the ones in task 9, do not need scaled inputs.
:::

**Line by line.**

- `MinMaxScaler().fit_transform(df[["Age"]])` needs a table, not a single column. The double brackets keep it a table.
- `df["Age_normalized"] = scaled` adds the new column and leaves `Age` as it was.
- `value_counts()` counts how often each value occurs.

## Task 4: binning

- Binning cuts a numeric column into buckets. The webinar does it for age, in two ways, distance and frequency.
- **Distance binning** (equal width): every bucket covers the same range of values.
- **Frequency binning** (equal depth): every bucket holds about the same number of rows.
- The bin edges are worked out from the data itself.

**Worked example.** Take the data 2, 4, 6, 8, 10, 12, 14 and 16, and ask for 4 bins.

1. Smallest 2, largest 16, range 14.
2. Width: $14/4 = 3.5$. Distance edges: 2, 5.5, 9, 12.5, 16.
3. Each bin holds 2 values: (2, 4), (6, 8), (10, 12) and (14, 16).
4. Frequency binning also puts 8/4 = 2 values in each bin.

- In words: when the values are evenly spaced, both rules agree. They differ when the values bunch up.

:::note Correction
- With 4 bins over 2 to 16 the width is 3.5, not 4. Four is the number of bins.
:::

Stage 1 runs the example and a skewed one, where the two rules disagree.

```python
import pandas as pd

values = pd.Series([2, 4, 6, 8, 10, 12, 14, 16])
width = (values.max() - values.min()) / 4
print("width:", width)
print(pd.cut(values, bins=4).value_counts().sort_index().to_string())
print(pd.qcut(values, q=4).value_counts().sort_index().to_string())

skewed = pd.Series([1, 1, 1, 1, 2, 2, 3, 20])
print(pd.cut(skewed, bins=4).value_counts().sort_index().to_string())
print(pd.qcut(skewed, q=4, duplicates="drop").value_counts().sort_index().to_string())
```

**Reading the output.**

```text
width: 3.5
(1.986, 5.5]    2
(5.5, 9.0]      2
(9.0, 12.5]     2
(12.5, 16.0]    2
(1.999, 5.5]    2
(5.5, 9.0]      2
(9.0, 12.5]     2
(12.5, 16.0]    2
(0.981, 5.75]    7
(5.75, 10.5]     0
(10.5, 15.25]    0
(15.25, 20.0]    1
(0.999, 1.5]    4
(1.5, 2.25]     2
(2.25, 20.0]    2
```

- The even data splits 2, 2, 2, 2 under both rules.
- The skewed data, 1, 1, 1, 1, 2, 2, 3 and 20, shows the difference. Equal width gives 7, 0, 0 and 1: one wide bin holds almost everything and two bins are empty.
- Equal depth gives 4, 2 and 2 in three bins. One edge was repeated, so `duplicates="drop"` removed it. Values that repeat cannot be split across bins.
- The first label starts a little below the minimum, for example 1.986 instead of 2. The first edge is moved down by 0.1% of the range so that the minimum is inside the first bin.

Stage 2 applies both rules to age, with 5 bins, as the package task does.

```python
import pandas as pd

df = pd.read_csv("data/Covid_data.csv")
lo, hi = df["Age"].min(), df["Age"].max()
print("equal width:", round((hi - lo) / 5, 2), "edges:", [round(float(lo + k * (hi - lo) / 5), 1) for k in range(6)])

dist = pd.cut(df["Age"], bins=5)
freq = pd.qcut(df["Age"], q=5, duplicates="drop")
print(dist.value_counts().sort_index().to_string())
print(freq.value_counts().sort_index().to_string())

out = pd.concat([df, dist.rename("Age_bins_dist"), freq.rename("Age_bins_freq")], axis=1)
print("shape:", out.shape)
print("smallest and largest equal-width bin:", dist.value_counts().min(), dist.value_counts().max())
print("smallest and largest equal-depth bin:", freq.value_counts().min(), freq.value_counts().max())
```

**Reading the output.**

```text
equal width: 18.8 edges: [1.0, 19.8, 38.6, 57.4, 76.2, 95.0]
Age
(0.906, 19.8]     69
(19.8, 38.6]     258
(38.6, 57.4]     511
(57.4, 76.2]     313
(76.2, 95.0]      81
Age
(0.999, 35.0]    260
(35.0, 45.0]     236
(45.0, 54.0]     260
(54.0, 64.0]     241
(64.0, 95.0]     235
shape: (1232, 10)
smallest and largest equal-width bin: 69 511
smallest and largest equal-depth bin: 235 260
```

- The width is $(95 - 1)/5 = 18.8$, so the edges are 1, 19.8, 38.6, 57.4, 76.2 and 95. The first bin, up to 19.8, holds 69 people.
- Equal-width counts are 69, 258, 511, 313 and 81. The middle bin holds 7 times more people than the first.
- Equal-depth edges are 35, 45, 54, 64 and 95. The counts are 260, 236, 260, 241 and 235. The ideal is $1232/5 = 246.4$ each; ties at the edges stop it being exact.
- The table gains 2 columns, from 8 to 10.

:::note Correction
- "A bin size of 35" refers to the first edge of the equal-depth bins: the first bin runs from 1 to 35. Each bin holds about 246 people, not 35.
- The contrast between the two rules is balance, not duplicates. Equal-width bins can hold very different numbers of people. Equal-depth bins hold nearly equal numbers.
- `PatientID` has 1,232 different values, so patients are not duplicated.
:::

**Line by line.**

- `pd.cut(series, bins=5)` makes 5 equal-width bins from the minimum to the maximum.
- `pd.qcut(series, q=5, duplicates="drop")` cuts at the quantiles (the 20%, 40%, 60% and 80% points) so each bin gets about a fifth of the rows.
- `.value_counts().sort_index()` counts per bin and puts the bins in order.

## Task 5: the chi-square test

- Two scripts follow: one produces the chi-square value and one produces the Pearson correlation value.
- The SciPy library has the formulas. In its `stats` package there is a function that generates the chi-square value from the attribute features you select.
- Two columns are used here: `Gender` and `Covid_Severity`.
- The question: is gender linked to how severe the illness is?
- The script generates the chi-square value from the two columns.

**The idea, with the real table.** The test starts from counts of patients for each pair of values:

| Gender | Mild | Moderate | Severe | Row total |
| --- | --- | --- | --- | --- |
| F | 151 | 191 | 243 | 585 |
| M | 190 | 228 | 229 | 647 |
| Column total | 341 | 419 | 472 | 1,232 |

- If gender had no link to severity, each cell would hold its **expected** count: the row total times the column total over the grand total.

$$E = \frac{\text{row total} \times \text{column total}}{n}, \qquad \chi^2 = \sum \frac{(O - E)^2}{E}$$

- In words: expected counts are what the totals alone predict. The chi-square value adds up how far each observed count $O$ sits from its expected count, scaled by the expected count.

**Worked example.**

1. Expected for F and Mild: $585 \times 341 / 1232 = 161.92$.
2. Observed is 151. The gap is $151 - 161.92 = -10.92$.
3. This cell adds $(-10.92)^2 / 161.92 = 0.736$.
4. Repeat for the other 5 cells and add the six numbers.
5. The sum is the chi-square value, 5.0356.
6. Degrees of freedom: $(2 - 1) \times (3 - 1) = 2$.

```mermaid
flowchart LR
  A["Count table<br/>gender by severity"] --> B["Expected counts<br/>from the totals"]
  B --> C["Chi-square<br/>add up (O - E)^2 / E"]
  C --> D["p-value<br/>from the chi-square curve"]
  D --> E{"p below 0.05?"}
  E -->|"yes"| F["Reject: a link is likely"]
  E -->|"no"| G["Fail to reject:<br/>no evidence of a link"]
```

- Caption: the same five steps run for any pair of category columns.

Stage 1 builds the table, the expected counts and the chi-square value with no statistics library call.

```python
import pandas as pd

df = pd.read_csv("data/Covid_data.csv")
table = pd.crosstab(df["Gender"], df["Covid_Severity"])
print(table.to_string())

row_totals = table.sum(axis=1)
col_totals = table.sum(axis=0)
n = table.values.sum()
expected = pd.DataFrame(
    [[r * c / n for c in col_totals] for r in row_totals],
    index=table.index, columns=table.columns,
)
print(expected.round(2).to_string())

contribution = (table - expected) ** 2 / expected
print(contribution.round(3).to_string())
print("chi-square by hand:", round(contribution.values.sum(), 4))
```

**Reading the output.**

```text
Covid_Severity  Mild  Moderate  Severe
Gender                                
F                151       191     243
M                190       228     229
Covid_Severity    Mild  Moderate  Severe
Gender                                  
F               161.92    198.96  224.12
M               179.08    220.04  247.88
Covid_Severity   Mild  Moderate  Severe
Gender                                 
F               0.736     0.318   1.590
M               0.666     0.288   1.438
chi-square by hand: 5.0356
```

- The observed table equals the table above. The expected table has 161.92 for F and Mild, as in the worked example.
- The largest contributions are 1.590 (F and Severe) and 1.438 (M and Severe): more women and fewer men with severe illness than the totals predict.
- The sum is 5.0356.

Stage 2 hands the table to SciPy and adds the decision rule at the 0.05 level. A second pair shows what a real link looks like.

```python
import pandas as pd
from scipy import stats

ALPHA = 0.05
df = pd.read_csv("data/Covid_data.csv")


def chi_square_test(df, col_a="Gender", col_b="Covid_Severity"):
    table = pd.crosstab(df[col_a], df[col_b])
    chi2, p_value, dof, expected = stats.chi2_contingency(table)
    if p_value < ALPHA:
        conclusion = f"{col_a} and {col_b} are statistically associated (reject H0)"
    else:
        conclusion = f"{col_a} and {col_b} appear independent (fail to reject H0)"
    return {"chi2": chi2, "p_value": p_value, "dof": dof, "conclusion": conclusion}


for pair in (("Gender", "Covid_Severity"), ("Covid_Severity", "DischargeType")):
    result = chi_square_test(df, *pair)
    print(pair, "chi2 = %.4f, dof = %d, p = %.4g" % (result["chi2"], result["dof"], result["p_value"]))
    print("  ", result["conclusion"])
```

**Reading the output.**

```text
('Gender', 'Covid_Severity') chi2 = 5.0356, dof = 2, p = 0.08064
   Gender and Covid_Severity appear independent (fail to reject H0)
('Covid_Severity', 'DischargeType') chi2 = 716.2197, dof = 4, p = 1.072e-153
   Covid_Severity and DischargeType are statistically associated (reject H0)
```

- Gender against severity: chi-square 5.0356, 2 degrees of freedom, p-value 0.08064. The result appears independent.
- The test says the data does not show a link at the 0.05 level. A p-value of 0.0806 is above 0.05, so the null hypothesis (no link) is not rejected.
- Severity against discharge type: chi-square 716.2, p-value of about 1e-153. Here a strong link is found.
- The two results side by side show what "independent" looks like in numbers.

:::note Correction
- "The test fails" means the test did not find a link. The formal wording is "fail to reject the null hypothesis".
- It does not prove that gender and severity are unrelated. It says the data is not strong enough to claim they are related.
:::

Stage 3 looks inside the p-value and tests how sample size and tiny tables change the result.

```python
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("data/Covid_data.csv")
table = pd.crosstab(df["Gender"], df["Covid_Severity"])
chi2, p, dof, expected = stats.chi2_contingency(table)
print("p by formula exp(-chi2/2):", round(float(np.exp(-chi2 / 2)), 4), "scipy:", round(p, 4))
print("critical value at 0.05:", round(stats.chi2.ppf(0.95, dof), 3), "at 0.10:", round(stats.chi2.ppf(0.90, dof), 3))
print("strength (Cramer V):", round(float(np.sqrt(chi2 / table.values.sum())), 3))

for n in (200, 400, 800, 1232):
    sub = pd.crosstab(df["Gender"][:n], df["Covid_Severity"][:n])
    c, pv, _, ex = stats.chi2_contingency(sub)
    print("first %4d rows: chi2 %.3f  p %.4f  smallest expected %.1f" % (n, c, pv, ex.min()))

tiny = pd.crosstab(df["Gender"][:12], df["Covid_Severity"][:12])
print(tiny.to_string())
print("smallest expected count in 12 rows:", round(float(stats.chi2_contingency(tiny)[3].min()), 2))
```

**Reading the output.**

```text
p by formula exp(-chi2/2): 0.0806 scipy: 0.0806
critical value at 0.05: 5.991 at 0.10: 4.605
strength (Cramer V): 0.064
first  200 rows: chi2 0.360  p 0.8353  smallest expected 26.6
first  400 rows: chi2 0.314  p 0.8546  smallest expected 49.3
first  800 rows: chi2 3.359  p 0.1865  smallest expected 103.7
first 1232 rows: chi2 5.036  p 0.0806  smallest expected 161.9
Covid_Severity  Mild  Moderate  Severe
Gender                                
F                  1         1       3
M                  4         3       0
smallest expected count in 12 rows: 1.25
```

- With 2 degrees of freedom the p-value is exactly $e^{-\chi^2/2}$. The formula and SciPy both give 0.0806.
- The decision line is a critical value. At 0.05 it is 5.991, and 5.0356 is below it. At 0.10 it is 4.605, and 5.0356 is above it.
- Cramér's V is 0.064, which is very small. Even if the link were real, it would be tiny.
- The p-value is 0.8353 on the first 200 rows, 0.1865 on 800 and 0.0806 on all 1,232. The same pattern looks more linked as rows are added.
- The last table has 12 rows. The smallest expected count is 1.25. The usual rule asks for at least 5 per cell, so the test would not be reliable there.

:::note Added for this site
- The generator built severity without using gender, so the true link is zero. A p-value of 0.0806 here is chance, close to the 0.05 line.
- That is why a single result near the line should not be read as proof either way.
:::

**Line by line.**

- `pd.crosstab(a, b)` counts rows for each pair of values.
- `stats.chi2_contingency(table)` returns the chi-square value, the p-value, the degrees of freedom and the expected counts.
- `ALPHA = 0.05` is the significance level: the chance of a false alarm you accept.

## Task 7: Pearson correlation

- The Pearson correlation uses the SciPy `stats` package in the same way.
- The columns are `Age` and `DaysOfStay`.
- The question: do older patients tend to stay longer, and how many days do they stay?
- The correlation coefficient $r$ runs from -1 to 1. Zero means no straight-line link:

$$r = \frac{\sum (x - \bar{x})(y - \bar{y})}{\sqrt{\sum (x - \bar{x})^2 \sum (y - \bar{y})^2}}$$

- In words: multiply how far each age is from the average age by how far each stay is from the average stay. Add up the products. If both tend to be above average together, $r$ is positive.

**Worked example.** Five patients with ages 30, 40, 50, 60, 70 and stays of 4, 6, 5, 9, 11 days.

1. Means: age 50, days 7.
2. Age deviations: -20, -10, 0, 10, 20. Day deviations: -3, -1, -2, 2, 4.
3. Products: 60, 10, 0, 20, 80. Their sum is 170.
4. Sum of squares: age 1,000, days 34.
5. $r = 170 / \sqrt{1000 \times 34} = 0.922$.

Stage 1 checks the hand sum against NumPy.

```python
import numpy as np

age = np.array([30, 40, 50, 60, 70])
days = np.array([4, 6, 5, 9, 11])
dx = age - int(age.mean())
dy = days - int(days.mean())
print("means:", int(age.mean()), int(days.mean()))
print("deviations:", dx.tolist(), dy.tolist())
print("products:", (dx * dy).tolist(), "sum", int((dx * dy).sum()))
print("squares:", int((dx ** 2).sum()), int((dy ** 2).sum()))
print("r by hand:", round(float(int((dx * dy).sum()) / np.sqrt((dx ** 2).sum() * (dy ** 2).sum())), 4))
print("r by numpy:", round(float(np.corrcoef(age, days)[0, 1]), 4))
```

**Reading the output.**

```text
means: 50 7
deviations: [-20, -10, 0, 10, 20] [-3, -1, -2, 2, 4]
products: [60, 10, 0, 20, 80] sum 170
squares: 1000 34
r by hand: 0.922
r by numpy: 0.922
```

- The products sum to 170 and the squares to 1,000 and 34, as above.
- By hand and by NumPy, $r$ is 0.922.

Stage 2 runs it on the patient data with a plain-English label, as the package task does.

```python
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("data/Covid_data.csv")


def interpret(r):
    magnitude = abs(r)
    if magnitude < 0.1:
        strength = "negligible"
    elif magnitude < 0.3:
        strength = "weak"
    elif magnitude < 0.5:
        strength = "weak-to-moderate"
    elif magnitude < 0.7:
        strength = "moderate"
    else:
        strength = "strong"
    return strength + (" positive" if r >= 0 else " negative")


def pearson_correlation(df, col_a="Age", col_b="DaysOfStay"):
    r, p_value = stats.pearsonr(df[col_a], df[col_b])
    return {"r": r, "p_value": p_value, "interpretation": interpret(r)}


result = pearson_correlation(df)
print("r = %.4f, p = %.2g, %s" % (result["r"], result["p_value"], result["interpretation"]))
print("r squared:", round(result["r"] ** 2, 4))

x = np.arange(-5, 6)
print("perfect curve y = x squared, r =", round(float(np.corrcoef(x, x ** 2)[0, 1]), 4))

by_sev = df.groupby("Covid_Severity")["DaysOfStay"].mean().round(2)
print(by_sev.to_string())
```

**Reading the output.**

```text
r = 0.2267, p = 7.9e-16, weak positive
r squared: 0.0514
perfect curve y = x squared, r = 0.0
Covid_Severity
Mild         6.52
Moderate     9.41
Severe      16.62
```

- $r$ for age against days of stay is 0.2267 and the p-value is 7.9e-16. The label is "weak positive".
- A tiny p-value and a weak $r$ go together here: with 1,232 rows, even a small link is unlikely to be chance.
- $r^2 = 0.0514$, so age explains about 5% of the variation in days of stay.
- The curve $y = x^2$ is perfectly predictable but gives $r = 0.0$. Pearson only sees straight-line links, so always look at a plot.
- Mean days by severity are 6.52, 9.41 and 16.62. Severity moves stays far more than age does.

:::note Correction
- The package README calls this correlation "weak-to-moderate". The code's own rule labels 0.2267 as weak, because the weak-to-moderate band starts at 0.3.
:::

Older patients tend to stay a little longer, but the pattern is weak. It is a better thing to study than gender against severity, where the test found no link.

**Line by line.**

- `stats.pearsonr(x, y)` returns $r$ and its p-value.
- `abs(r)` ignores the sign when picking the strength band. The sign sets "positive" or "negative".
- The cut-offs 0.1, 0.3, 0.5 and 0.7 are the task's own choice. They are a rule of thumb, not a law.

### Task 6: the correlation matrix

- The package has one more correlation task, `CorrelationCoefficient.py`, which runs before the Pearson task in the flow.
- It computes the Pearson correlation for every pair of numeric columns and saves a heatmap.

:::note Added for this site
- This section is in the package but was not discussed in the webinar.
:::

```python
import pandas as pd

df = pd.read_csv("data/Covid_data.csv")
numeric = df.select_dtypes(include="number").drop(columns=["PatientID"], errors="ignore")
print(list(numeric.columns))
print(numeric.corr().round(4).to_string())

severity = df["Covid_Severity"].map({"Mild": 0, "Moderate": 1, "Severe": 2}).rename("Severity_label")
wider = pd.concat([numeric, severity], axis=1)
print(wider.corr().round(3).to_string())
```

**Reading the output.**

```text
['Age', 'DaysOfStay']
               Age  DaysOfStay
Age         1.0000      0.2267
DaysOfStay  0.2267      1.0000
                  Age  DaysOfStay  Severity_label
Age             1.000       0.227           0.540
DaysOfStay      0.227       1.000           0.451
Severity_label  0.540       0.451           1.000
```

- Only two numeric columns remain after `PatientID` is dropped, so the matrix is 2 by 2. The corner value 0.2267 is the same number as the Pearson task.
- Adding the severity label as a number gives a wider matrix: severity against age is 0.540, and against days of stay 0.451. Severity links to both more strongly than they link to each other.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

df = pd.read_csv("data/Covid_data.csv")
numeric = df.select_dtypes(include="number").drop(columns=["PatientID"], errors="ignore")
corr = numeric.corr()

plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", square=True)
plt.title("Correlation Heatmap - Covid Dataset (numeric columns)")
plt.tight_layout()
plt.savefig("correlation_heatmap_check.png")
plt.close()
print("saved", "correlation_heatmap_check.png", "for", corr.shape[0], "x", corr.shape[1], "matrix")
```

```text
saved correlation_heatmap_check.png for 2 x 2 matrix
```

<Infographic src="/img/bits-api/web1-correlation-heatmap.png" alt="Heatmap of the correlation between Age and DaysOfStay. The diagonal cells are 1.00 and the off-diagonal cells are 0.23." caption="Produced by the pipeline: two numeric columns give a two-by-two heatmap, with 0.23 off the diagonal." />

## Task 8: visualisation

- Once the analysis results are saved, you can visualise them.
- The visualisation script is built to generate:
  - a plot of the distribution of the Covid severity groups (in the package, a box plot of age for each severity);
  - a scatter plot with age on one axis, the number of days stayed on the other, and the severity of each patient as colour;
  - an age distribution split by discharge type: how many people of each age group were discharged, and how many days it took.
- A scatter plot of age against days of stay is generated too.
- These cannot be shown one by one in the code editor, so they are saved in the `output` folder, where the visualisations are served.
- In the age distribution:
  - ages from about 25 to 45 are mostly mild;
  - ages from about 40 to over 50 are moderate;
  - ages above about 55 are severe.
- The same data can be drawn as different chart types. A scatter plot shows the days of stay at each age, including below age 10.
- The plots are drawn with the Seaborn and Matplotlib libraries. The same Covid data frame is used for every plot.

**Does the data agree with those age bands?** The next block prints the quartiles of age by severity.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

df = pd.read_csv("data/Covid_data.csv")
print(df.groupby("Covid_Severity")["Age"].quantile([0.25, 0.5, 0.75]).unstack().loc[["Mild", "Moderate", "Severe"]].to_string())

plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="Covid_Severity", y="Age", order=["Mild", "Moderate", "Severe"])
plt.title("Age Distribution by Covid Severity")
plt.tight_layout()
plt.savefig("demo_boxplot.png")
plt.close()
print("saved demo_boxplot.png")
```

**Reading the output.**

```text
                0.25  0.50  0.75
Covid_Severity                  
Mild            26.0  35.0  46.0
Moderate        39.0  49.0  58.0
Severe          49.0  58.0  70.0
saved demo_boxplot.png
```

- Mild: the middle half of patients are aged 26 to 46, the median is 35.
- Moderate: 39 to 58, median 49.
- Severe: 49 to 70, median 58.
- The bands overlap, so age alone cannot decide severity. The ordering mild, then moderate, then severe by age is clear.

<Infographic src="/img/bits-api/web1-boxplot-age.png" alt="Box plot of age for Mild, Moderate and Severe patients. The boxes rise from about 35 for mild to about 49 for moderate and about 58 for severe." caption="Produced by the pipeline: each box covers the middle half of ages; the line inside is the median." />

The next block creates all four plots the package task creates.

```python
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)
df = pd.read_csv("data/Covid_data.csv")


def finish(name):
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path)
    plt.close()
    return path


plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="Covid_Severity", y="Age", order=["Mild", "Moderate", "Severe"])
plt.title("Age Distribution by Covid Severity")
saved = [finish("boxplot_age.png")]

plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="Age", y="DaysOfStay", hue="Covid_Severity", alpha=0.6)
plt.title("Age vs Days of Stay")
saved.append(finish("scatter_age_daysofstay.png"))

grid = sns.FacetGrid(df, row="DischargeType", col="Gender", margin_titles=True, height=2.5)
grid.map(sns.histplot, "Age", bins=15, color="steelblue")
grid.fig.suptitle("Age Distribution by Discharge Type and Gender", y=1.03)
path = os.path.join(OUTPUT_DIR, "facetgrid_age_discharge_gender.png")
grid.savefig(path)
plt.close("all")
saved.append(path)

plt.figure(figsize=(7, 5))
sns.regplot(data=df, x="Age", y="DaysOfStay", scatter_kws={"alpha": 0.4})
plt.title("Age vs Days of Stay (with trend line)")
saved.append(finish("scatter_plot.png"))

for path in saved:
    print(path, os.path.getsize(path) > 0)
```

**Reading the output.**

```text
output/boxplot_age.png True
output/scatter_age_daysofstay.png True
output/facetgrid_age_discharge_gender.png True
output/scatter_plot.png True
```

- Four files are written. The package task writes the same four.
- `matplotlib.use("Agg")` is needed in a pipeline. It draws to a file with no window, so the task also works on a server with no screen.

<Infographic src="/img/bits-api/web1-scatter-age-days.png" alt="Scatter plot of age against days of stay, coloured by severity. Severe patients are spread across the upper part and mild patients sit near the bottom." caption="Produced by the pipeline: older age is only weakly linked to longer stay; severity separates the stays better." />

<Infographic src="/img/bits-api/web1-facetgrid-discharge.png" alt="Grid of age histograms with one row for each discharge type, Recovered, Transferred and Death, and one column for each gender." caption="Produced by the pipeline: six histograms of age, one for each discharge type and gender." />

**Are the scatter and box plots drawn in the same module as the rest, or on another platform?**

- All plots use Seaborn on top of Matplotlib, in the same script. Every plot starts from the same data frame, read once from the CSV.

**Line by line.**

- `sns.boxplot(..., order=[...])` fixes the left-to-right order as mild, moderate, severe.
- `sns.scatterplot(..., hue="Covid_Severity", alpha=0.6)` colours by severity and makes points see-through so overlaps show.
- `sns.FacetGrid(df, row=..., col=...)` repeats one chart for every row and column group.
- `plt.close()` frees the figure after saving. Without it a long-running flow keeps every figure in memory.

## Task 9: feature importance

- The next question: which feature is relevant for the analysis?
- The model is trained on the data, and from its results you infer which features matter.
- The data set is split into a train part and a test part.
- Two decision-making algorithms are used: a decision tree and a random forest.
- Both are classification models. They show which classification model helps to infer the result for this data.
- Either one is enough to judge the features. Two are used so that you can compare which is best. Ideally you can use one algorithm and infer the results.

:::note Correction
- The package task does not use the normalised, binned or chi-square outputs. It reads the CSV again and label-encodes the text columns itself.
- Each task is independent: no task hands its table to the next one.
:::

**Worked example.** The model predicts `DischargeType`, which has three classes.

1. In the 20% test part, 247 rows, the classes hold 46, 121 and 80 rows.
2. Always answering the biggest class gives $121/247 = 0.49$.
3. A model must beat 0.49 to be of any use.
4. Importance is a number per feature. The numbers add up to 1.

- In words: the baseline is the score of a model that learns nothing. Feature importance says how much each column helped the model beat it.

```mermaid
sequenceDiagram
  participant D as Covid_Data.csv
  participant P as Prepare
  participant S as Split 80/20
  participant T as Decision tree
  participant F as Random forest
  D->>P: 6 features and the target
  P->>S: text columns turned into numbers
  S->>T: 985 training rows
  S->>F: 985 training rows
  T-->>S: accuracy and importances on 247 test rows
  F-->>S: accuracy and importances on 247 test rows
```

- Caption: both models train on the same split, so their scores and importances can be compared.

Stage 1 prepares the features and the split and computes the baseline.

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

FEATURES = ["Age", "Gender", "Comorbidities", "Remdesivir", "Covid_Severity", "DaysOfStay"]
df = pd.read_csv("data/Covid_data.csv")

X = df[FEATURES].copy()
for col in X.select_dtypes(include=["object", "string"]).columns:
    X[col] = LabelEncoder().fit_transform(X[col])
y = LabelEncoder().fit_transform(df["DischargeType"])
print(X.shape, sorted(df["DischargeType"].unique()))
print(X.head(3).to_string())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("train", X_train.shape, "test", X_test.shape)
print("test class counts:", pd.Series(y_test).value_counts().sort_index().tolist())
print("majority-class accuracy:", round(float(pd.Series(y_test).value_counts().max() / len(y_test)), 3))
```

**Reading the output.**

```text
(1232, 6) ['Death', 'Recovered', 'Transferred']
   Age  Gender  Comorbidities  Remdesivir  Covid_Severity  DaysOfStay
0   82       1              3           0               0          21
1    1       1              2           0               0           1
2   67       0              4           0               1           1
train (985, 6) test (247, 6)
test class counts: [46, 121, 80]
majority-class accuracy: 0.49
```

- The feature table has 6 columns. The three classes in alphabetical order are Death, Recovered and Transferred.
- Training has 985 rows and test has 247. `stratify=y` keeps the class mix the same in both parts.
- The baseline, always predicting the biggest class, scores 0.49.

Stage 2 trains the two models and prints accuracy and importances.

```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["Age", "Gender", "Comorbidities", "Remdesivir", "Covid_Severity", "DaysOfStay"]
RANDOM_STATE = 42
df = pd.read_csv("data/Covid_data.csv")

X = df[FEATURES].copy()
for col in X.select_dtypes(include=["object", "string"]).columns:
    X[col] = LabelEncoder().fit_transform(X[col])
y = LabelEncoder().fit_transform(df["DischargeType"])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

dt = DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=6).fit(X_train, y_train)
print("Decision Tree accuracy: %.3f" % dt.score(X_test, y_test))
print(pd.Series(dt.feature_importances_, index=FEATURES).sort_values(ascending=False).round(4).to_string())

rf = RandomForestClassifier(random_state=RANDOM_STATE, n_estimators=200, max_depth=8).fit(X_train, y_train)
print("Random Forest accuracy: %.3f" % rf.score(X_test, y_test))
print(pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False).round(4).to_string())
```

**Reading the output.**

```text
Decision Tree accuracy: 0.676
Covid_Severity    0.6456
DaysOfStay        0.2139
Age               0.1100
Remdesivir        0.0196
Comorbidities     0.0059
Gender            0.0049
Random Forest accuracy: 0.656
Covid_Severity    0.3504
DaysOfStay        0.2807
Age               0.2072
Comorbidities     0.0838
Remdesivir        0.0486
Gender            0.0294
```

- The decision tree scores 0.676 and the random forest 0.656 on 247 test rows. Both beat the baseline of 0.49 by a modest margin.
- Both put `Covid_Severity` first and `DaysOfStay` second. `Gender` is last in both.
- The tree is more extreme: it gives severity 0.6456. The forest spreads importance more evenly: severity gets 0.3504 and days of stay 0.2807.
- The tree uses one path of questions, so it leans hard on the best question. The forest averages 200 trees, each seeing different rows and columns.

<Infographic src="/img/bits-api/web1-rf-importance.png" alt="Horizontal bar chart of random forest feature importance. Covid_Severity is longest at about 0.35, then DaysOfStay, Age, Comorbidities, Remdesivir and Gender." caption="Produced by the pipeline: the longer the bar, the more the forest relied on that column." />

<Infographic src="/img/bits-api/web1-dt-importance.png" alt="Horizontal bar chart of decision tree feature importance. Covid_Severity is longest at about 0.65, then DaysOfStay and Age, with the other three near zero." caption="Produced by the pipeline: the single tree puts almost two thirds of its weight on severity." />

Stage 3 asks how far the result can be trusted: different seeds, and a column of pure noise.

```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

FEATURES = ["Age", "Gender", "Comorbidities", "Remdesivir", "Covid_Severity", "DaysOfStay"]
df = pd.read_csv("data/Covid_data.csv")
X = df[FEATURES].copy()
for col in X.select_dtypes(include=["object", "string"]).columns:
    X[col] = LabelEncoder().fit_transform(X[col])
y = LabelEncoder().fit_transform(df["DischargeType"])

for seed in (1, 2, 3, 42):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    rf = RandomForestClassifier(random_state=seed, n_estimators=200, max_depth=8).fit(X_train, y_train)
    top = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print("seed %2d accuracy %.3f  top three: %s" % (seed, rf.score(X_test, y_test), ", ".join(top.index[:3])))

X_noise = X.copy()
X_noise["Gender"] = X_noise["Gender"].sample(frac=1, random_state=0).to_numpy()
X_train, X_test, y_train, y_test = train_test_split(X_noise, y, test_size=0.2, random_state=42, stratify=y)
rf = RandomForestClassifier(random_state=42, n_estimators=200, max_depth=8).fit(X_train, y_train)
print("with Gender shuffled, its importance: %.4f" % pd.Series(rf.feature_importances_, index=FEATURES)["Gender"])
```

**Reading the output.**

```text
seed  1 accuracy 0.688  top three: Covid_Severity, DaysOfStay, Age
seed  2 accuracy 0.733  top three: Covid_Severity, DaysOfStay, Age
seed  3 accuracy 0.704  top three: Covid_Severity, DaysOfStay, Age
seed 42 accuracy 0.656  top three: Covid_Severity, DaysOfStay, Age
with Gender shuffled, its importance: 0.0262
```

- Across four seeds the accuracy runs from 0.656 to 0.733. On 247 test rows, a different split moves the score by several points.
- The top three features are the same in every run: severity, days of stay and age.
- With `Gender` shuffled, its importance is 0.0262. The real `Gender` column scored 0.0294. Gender's importance is the same size as a column of noise.

:::note Added for this site
- `DaysOfStay` is only known at the end of the stay, as is the discharge type. A model meant to predict discharge at admission could not use it.
- A high importance says the model used the column. It does not say the column causes the outcome.
:::

Stage 4 checks that scaling does not matter for trees.

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["Age", "Gender", "Comorbidities", "Remdesivir", "Covid_Severity", "DaysOfStay"]
df = pd.read_csv("data/Covid_data.csv")
X = df[FEATURES].copy()
for col in X.select_dtypes(include=["object", "string"]).columns:
    X[col] = LabelEncoder().fit_transform(X[col])
y = LabelEncoder().fit_transform(df["DischargeType"])

scaled = X.copy()
scaled[["Age", "DaysOfStay"]] = MinMaxScaler().fit_transform(X[["Age", "DaysOfStay"]])

for name, data in (("raw", X), ("scaled", scaled)):
    X_train, X_test, y_train, y_test = train_test_split(data, y, test_size=0.2, random_state=42, stratify=y)
    tree = DecisionTreeClassifier(random_state=42, max_depth=6).fit(X_train, y_train)
    importance = pd.Series(tree.feature_importances_, index=FEATURES).round(4)
    print("%-6s accuracy %.4f  Age %.4f  DaysOfStay %.4f" % (name, tree.score(X_test, y_test), importance["Age"], importance["DaysOfStay"]))
```

**Reading the output.**

```text
raw    accuracy 0.6761  Age 0.1100  DaysOfStay 0.2139
scaled accuracy 0.6761  Age 0.1100  DaysOfStay 0.2139
```

- Accuracy and importances are identical with raw and scaled inputs. A tree only asks "is the value above a cut-off?", and scaling moves the cut-off with the value.

**Line by line.**

- `LabelEncoder().fit_transform(...)` turns each text column into numbers. Here the alphabetical order is acceptable because trees only compare against cut-offs.
- `train_test_split(..., random_state=42, stratify=y)` fixes the split and keeps class shares.
- `DecisionTreeClassifier(max_depth=6)` stops the tree after 6 questions, so it does not memorise the training rows.
- `RandomForestClassifier(n_estimators=200, max_depth=8)` builds 200 trees and averages them.
- `feature_importances_` is the share of the total impurity reduction each column gave. Impurity measures how mixed the classes are in a group.

## The whole pipeline in order

- The nine tasks, in the order the flow runs them, are: basic statistics, encoding, normalisation, binning, chi-square, correlation matrix, Pearson correlation, visualisation and feature importance.
- The next block runs all nine in one pass and prints one line for each. The table shape and the statistic of each line are the numbers the lab below shows.

```python
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("data/Covid_data.csv")
rows = []

rows.append(("1 BasicStats", df.shape, "missing values %d" % df.isnull().sum().sum()))

one_hot = pd.get_dummies(df["Comorbidities"], prefix="Comorbidities")
binary = df[["Gender", "Remdesivir"]].apply(lambda c: c.map({sorted(c.unique())[0]: 0, sorted(c.unique())[1]: 1}))
label = df["Covid_Severity"].map({"Mild": 0, "Moderate": 1, "Severe": 2})
encoded = pd.concat([df, one_hot, binary.add_suffix("_binary"), label.rename("Covid_Severity_label")], axis=1)
rows.append(("2 Encoding", encoded.shape, "%d one-hot columns added" % one_hot.shape[1]))

scaled = (df["Age"] - df["Age"].min()) / (df["Age"].max() - df["Age"].min())
rows.append(("3 Normalization", (len(df), df.shape[1] + 1), "age 51 -> %.4f" % scaled[df["Age"] == 51].iloc[0]))

dist = pd.cut(df["Age"], bins=5).value_counts()
freq = pd.qcut(df["Age"], q=5, duplicates="drop").value_counts()
rows.append(("4 Binning", (len(df), df.shape[1] + 2),
             "equal-width %d to %d, equal-depth %d to %d" % (dist.min(), dist.max(), freq.min(), freq.max())))

table = pd.crosstab(df["Gender"], df["Covid_Severity"])
chi2, p, dof, _ = stats.chi2_contingency(table)
rows.append(("5 ChiSquare", table.shape, "chi2 %.4f, p %.4f" % (chi2, p)))

corr = df[["Age", "DaysOfStay"]].corr()
rows.append(("6 Correlation", corr.shape, "r %.4f" % corr.iloc[0, 1]))

r, p_r = stats.pearsonr(df["Age"], df["DaysOfStay"])
rows.append(("7 PearsonCorrelation", "scalar", "r %.4f, p %.2g" % (r, p_r)))

rows.append(("8 Visualization", "4 files", "boxplot, scatter, facet grid, trend line"))

features = ["Age", "Gender", "Comorbidities", "Remdesivir", "Covid_Severity", "DaysOfStay"]
X = df[features].copy()
for col in X.select_dtypes(include=["object", "string"]).columns:
    X[col] = LabelEncoder().fit_transform(X[col])
y = LabelEncoder().fit_transform(df["DischargeType"])
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
rf = RandomForestClassifier(random_state=42, n_estimators=200, max_depth=8).fit(X_tr, y_tr)
top = pd.Series(rf.feature_importances_, index=features).idxmax()
rows.append(("9 FeatureImportance", X.shape, "top %s, accuracy %.3f" % (top, rf.score(X_te, y_te))))

for name, shape, note in rows:
    print("%-22s %-14s %s" % (name, shape, note))
```

**Reading the output.**

```text
1 BasicStats           (1232, 8)      missing values 0
2 Encoding             (1232, 16)     5 one-hot columns added
3 Normalization        (1232, 9)      age 51 -> 0.5319
4 Binning              (1232, 10)     equal-width 69 to 511, equal-depth 235 to 260
5 ChiSquare            (2, 3)         chi2 5.0356, p 0.0806
6 Correlation          (2, 2)         r 0.2267
7 PearsonCorrelation   scalar         r 0.2267, p 7.9e-16
8 Visualization        4 files        boxplot, scatter, facet grid, trend line
9 FeatureImportance    (1232, 6)      top Covid_Severity, accuracy 0.656
```

- Each line is one task. Encoding grows the table from 8 to 16 columns, normalisation to 9 and binning to 10.
- Chi-square gives a 2 by 3 table, the correlation matrix is 2 by 2 and Pearson is one number.
- Every task starts again from the CSV file. Encoding does not grow into normalisation, which is why the shapes do not add up.

```mermaid
sequenceDiagram
  participant F as Flow
  participant T as A task
  participant D as Covid_Data.csv
  participant O as output folder
  F->>T: run task k
  T->>D: read the file
  T->>T: compute the statistic
  T->>O: save plots, if any
  T-->>F: result and log lines
  F->>T: run task k plus 1
```

- Caption: the flow only orders the tasks; each task reads its own data.

## Lab: the nine stages

<BitsPipelineStagesLab />

**What each control does.**

- **rows used** keeps the first N rows of the data set, from 200 up to all 1,232.
- **bins** sets the number of age bins for the binning stage, from 2 to 8.
- **significance level** sets the line for the chi-square decision: 0.01, 0.05 or 0.10.
- **stage** jumps to one of the nine stages.
- **Play**, **Step** and **Reset** move through the stages one at a time.
- **show data** lists all nine stages with their table shapes and statistics.

The defaults, 1,232 rows, 5 bins and 0.05, reproduce the block above: 69 to 511 for equal-width bins, 5.0356 and 0.0806 for chi-square, 0.2267 for Pearson.

**Try it yourself.**

1. Go to stage 5 and set the significance level to 0.10.
   - The p-value stays at 0.0806, but the decision changes from "fail to reject" to "reject".
   - The critical value falls from 5.991 to 4.605. The chi-square value 5.0356 is now above it.
   - Why: a looser line accepts a 10% chance of a false alarm instead of 5%.
2. Stay on stage 5 and set rows used to 200, then 800.
   - At 200 rows, chi-square is 0.36 and p is 0.8353. At 800 rows, 3.3592 and 0.1865.
   - The p-value falls as rows are added: a small sample hides a weak pattern.
3. Go to stage 4 and set bins to 2, then 8.
   - With 2 bins, equal-width counts are 575 and 657, and equal-depth counts are 630 and 602.
   - With 8 bins, equal-width counts run from 29 to 318 and equal-depth counts from 139 to 165.
   - Why: equal-depth bins stay close to equal, but the repeated age 50 stops the 2-bin split from being exact.
4. Go to stage 7 and set rows used to 200.
   - $r$ is 0.2727 on 200 rows against 0.2267 on all rows. A small sample gives a noisier estimate.

## Common mistakes

- **Label-encoding a column that has no order.**
  - Why it feels right: it gives one neat column of numbers.
  - Do instead: use one-hot for unordered values, and write the order out when the values have one.
- **Reading "fail to reject" as "proved independent".**
  - Why it feels right: the p-value is above 0.05 and the report says "independent".
  - Do instead: say "no evidence of a link in this data". Check the sample size and the effect size, for example Cramér's V.
- **Expecting normalisation to group or count.**
  - Why it feels right: the scaled column looks like a new summary.
  - Do instead: remember it only rewrites each value on a 0 to 1 scale. Use `value_counts` or binning to group.
- **Trusting a correlation without a plot.**
  - Why it feels right: one number looks exact.
  - Do instead: draw the scatter plot. A perfect curve can give $r = 0.0$, and a weak $r$ can still be statistically certain with many rows.
- **Reading feature importance as cause.**
  - Why it feels right: the top bar looks like the reason.
  - Do instead: check that the column would be known at prediction time, and compare with a shuffled noise column.

## Practice questions

:::note Added for this site
- The webinar had no quiz. These questions are added for practice.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Name the five Vs and give the number this demo uses for velocity.</summary>

- Volume, velocity, variety, veracity and value.
- Velocity is how often the data refreshes. The demo schedules a refresh every 120 seconds.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which encoding fits <code>Gender</code>, <code>Comorbidities</code> and <code>Covid_Severity</code>, and why?</summary>

- `Gender` has two values, so binary encoding to 0 and 1.
- `Comorbidities` has 5 values with no order, so one-hot.
- `Covid_Severity` has an order, so a label encoding in the order Mild, Moderate, Severe.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> With a smallest age of 1 and a largest of 95, what is age 30 after min-max scaling?</summary>

- $(30 - 1)/(95 - 1) = 29/94 = 0.3085$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why do equal-width bins hold 69 to 511 people while equal-depth bins hold 235 to 260?</summary>

- Equal-width bins cut by age range. Ages bunch near 50, so the middle bins hold many people and the end bins few.
- Equal-depth bins cut by head count, so each holds about $1232/5 = 246.4$. Repeated ages at the edges stop it being exact.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Work out the expected count for male patients with Severe illness, and its contribution to chi-square.</summary>

- Row total 647, column total 472, grand total 1,232. Expected: $647 \times 472 / 1232 = 247.88$.
- Observed 229. Contribution: $(229 - 247.88)^2 / 247.88 = 1.438$.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> The chi-square test gives p = 0.0806. What do you report at 0.05 and at 0.10?</summary>

- At 0.05, fail to reject: no evidence of a link between gender and severity.
- At 0.10, reject: a link is suggested.
- The effect is small (Cramér's V 0.064), and the data was built with no link, so the 0.10 result would be a false alarm.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> The forest scores 0.656 and the baseline scores 0.49. Is the model good, and what else would you check?</summary>

- It beats the baseline, but only by about 17 points, and a different seed gives 0.733.
- Check a per-class result, such as which class is missed, and use cross-validation instead of one split.
- Check that `DaysOfStay` would be known when the prediction is needed.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Should you scale <code>Age</code> before the decision tree, and what would change?</summary>

- No. A tree compares a value to a cut-off, so scaling moves the cut-off and changes nothing.
- The check gave accuracy 0.6761 and the same importances for raw and scaled inputs.
- Scaling matters for models that use distances or gradients, such as nearest neighbours.

</details>

## Go deeper

- pandas documentation, `pandas.cut` and `pandas.qcut`: how edges and labels are chosen.
- SciPy documentation, `scipy.stats.chi2_contingency` and `scipy.stats.pearsonr`.
- scikit-learn documentation, "Permutation feature importance", a check that does not depend on how a tree splits.
- Class chapters: [Big data and the five Vs](/docs/bits/api-driven-cloud-architecture/session-4/big-data-and-the-five-vs), [Data science methodologies](/docs/bits/api-driven-cloud-architecture/session-4/data-science-methodologies) and [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth).

## Check yourself

- I can say what DataOps adds to a set of analysis scripts.
- I can map the nine tasks onto Obtain, Scrub, Explore, Model and iNterpret.
- I can choose one-hot, binary or label encoding for a column.
- I can compute a min-max scaled value by hand.
- I can say how equal-width and equal-depth bins differ, and read the counts.
- I can compute expected counts and a chi-square value by hand, and state the decision at a given level.
- I can read a Pearson correlation and say what it does not show.
- I can read feature importances and name two reasons not to treat them as causes.

## Where to go next

- Next chapter: [Prefect flow, deployment and questions](/docs/bits/api-driven-cloud-architecture/webinar/web1/prefect-flow), which turns these nine tasks into a flow and deploys it.
- Related: [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth) and [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration) in the class chapters.
