---
id: bits-api-s5-project
title: "The Pipeline Project: What It Needs, a Reference Report and Questions"
sidebar_label: "4 · Project walkthrough and questions"
sidebar_position: 4
slug: /bits/api-driven-cloud-architecture/session-5/pipeline-project-and-questions
description: "What the course project must contain, how a reference report is laid out, where APIs enter a data pipeline and where they do not, what a GitHub Actions runner is, and a runnable offline pipeline with run history and a small REST layer."
tags: [bits, api, project, data-pipeline, github-actions, prefect, rest-api]
---

> **Source:** BITS S1-26_AIMLCZG549, class meeting 5 (28 November 2026): the project discussion at the start and the question-and-answer at the end.

:::note Source and status
- This chapter follows the project discussion that opened class meeting 5 and the questions that closed it.
- There are no slides for these parts.
- The recording had no quiz in the room.
- Class logistics (mailing a group, a reminder to submit an online quiz) are left out.

- The demos are written for this site and run offline with Python, NumPy and pandas.
- They imitate the project pipeline; they do not use Prefect or GitHub.
- Run in order: demos 2 to 4 read files that demo 1 writes.
- The project layout and the sample report headings are the course's guidance, rebuilt as a skeleton; the numbers in the demos are printed by the code, not taken from the class.
:::

**In one line.** The project is a small data pipeline (ingest, clean, explore, train, report) that you run from a code repository, watch in an orchestration dashboard, expose through a few REST endpoints and record in a short video.

:::tip Before you start
- You should know what DataOps is and why it checks data as well as code: [DataOps: an introduction](/docs/bits/api-driven-cloud-architecture/session-4/dataops-introduction).
- You should have met the pipeline and the continuous integration stages of this session: [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth), [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration) and [CI/CD for data pipelines](/docs/bits/api-driven-cloud-architecture/session-5/ci-cd-for-data-pipelines).
- Reading time about 30 minutes, plus 5 minutes to run the demos.
- After this chapter you can list what the project must show, lay out a report that proves it, say where an API is used in the pipeline and where it is not, and explain what a runner is.
:::

## In 30 seconds

- Picture a small estate agency.
- It has a spreadsheet of 5,000 flats with 20 columns.
- Some rows are repeated, some have no price, some have an area of minus one.
- A pipeline cleans the sheet, finds what drives the price, trains a simple model and answers questions such as "what is a 1,000 square foot flat in Pune worth?".

- The project asks you to build exactly that kind of thing for a public data set, and to show it working.
- It is like a driving test: the examiner does not read your notes, they watch you drive.
- Your report, your repository and your video are the drive.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Pipeline | Ordered stages that turn raw data into a result | Ingest, clean, explore, train |
| Preprocessing | Cleaning, filling gaps and scaling, before any model | Remove duplicates, fill missing city |
| EDA (exploratory data analysis) | Looking at the data to see patterns before modelling | A correlation table |
| Artifact | A file a run produces and keeps | The trained model, a metrics file |
| Endpoint | One URL plus method that an API answers | `GET /health` |
| Swagger / OpenAPI | A web page generated from an API description where you try calls | FastAPI's `/docs` page |
| Orchestration | A tool that runs stages in order, retries them and records each run | Prefect |
| Runner | The machine that executes a CI job | A GitHub-hosted Ubuntu machine |

## What the project needs

The statements below are the course's guidance on what to build and what to submit. They follow the order in which they were given.

### The minimum you need

- A GitHub account is needed, because the pipeline is built from a GitHub repository.
- An API token is needed as well (for the tools that call a service on your behalf).
- Build the pipeline from the repository so that it runs as per the requirement. Then record a video of it running.
- Prefect can be used for the pipeline, as it is covered later in the same session. See [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration).
- Your code base must be available, and you need data downloaded from the internet. Google Colab and GitHub are the minimum, together with whatever needs to be downloaded from open sources.
- Data sets are suggested for the project. Take one of them.

:::note Correction
In the recording "Prefix" or "prefect" appears where the tool is Prefect, and "perfect" and "reflect" appear later for the same tool. The tool is Prefect.
:::

### A worked project idea: a house price platform

Take a house price prediction platform as the example.

1. Expose some HTTP endpoints.
2. Use a tool such as Swagger or Postman to call them.
3. Run a pipeline. First the data is ingested.
4. Then preprocessing runs: cleaning, imputation (filling missing values) and scaling.
5. Then exploratory data analysis: correlation and encoding.
6. Then model training, with linear regression or a random forest.
7. You get artifacts and logs.
8. Metrics or a report come out through REST APIs, through Swagger or Postman, or through a dashboard.
9. Finally the Prefect tool also gives you a dashboard.

```mermaid
flowchart LR
  D["Data set<br/>CSV file"] --> I["Ingest"]
  I --> P["Preprocess<br/>clean, impute, scale"]
  P --> E["EDA<br/>correlation, encoding"]
  E --> M["Train model<br/>linear regression<br/>or random forest"]
  M --> A["Artifacts and logs"]
  A --> R["REST API<br/>GET and POST endpoints"]
  R --> S["Swagger or Postman<br/>dashboard"]
  O["Prefect dashboard<br/>watches every stage"] -.-> I
  O -.-> P
  O -.-> E
  O -.-> M
```

### The data set and the checks

- Take a data set, for example from Kaggle: a CSV file with about 5,000 rows and 20 columns.
- On it, check for missing values, duplicates, outliers and wrong types.
- Numerical gaps and categorical gaps are filled differently, so do an imputation for each kind.
- Do these data quality checks to get usable records. After cleaning and outlier handling, 5,000 rows might become about 4,500.
- With those records do the EDA: a correlation analysis, or binning (grouping a number into ranges).
- Do categorical encoding as well: one-hot encoding, frequency encoding or binary encoding, depending on the data set and the requirement.
- Draw the correlation matrix graphs.
- Train the model. Use linear regression or a random forest, whichever is applicable.
- Add a REST API layer with some endpoints, for example GET endpoints and POST endpoints.
- View the results through the FastAPI Swagger page (OpenAPI).

:::note Added for this site
FastAPI serves an interactive Swagger page at `/docs` and the OpenAPI description at `/openapi.json` while the server runs. Source: the FastAPI "First steps" tutorial page, opened on 28 November 2026.
:::

### What a dashboard shows

- Prefect is a cloud orchestration tool. It is a dashboard-style tool.
- You see data ingestion, preprocessing and EDA as stages, and you get a view of the metrics.

### Group work and submission

- The project is done in a group, but each member submits individually.
- The evaluators check who the members of a group are and give the same marks to all of them. Even so, each member uploads the work.
- Each of you uploads the same group work. An earlier instruction that mentioned a single member was a mistake.
- The upload cannot hold a video. Share the video through Google Drive and give the link, so the evaluators can view it.

:::note Added for this site
Where the instructions on the course portal and in the assignment document disagree about group or individual submission, the rule above applies: the work is done as a group and uploaded by each member. Ask the course team in writing if your portal still says otherwise.
:::

### Project checklist

| Part | What to show | Where it lives |
| --- | --- | --- |
| Problem statement and objectives | One paragraph each | Report |
| Data | Source, rows and columns, licence | Report |
| Pipeline stages | Ingest, preprocess, EDA, train | Repository and report |
| Quality checks | Duplicates, missing values, outliers, row counts before and after | Report |
| Orchestration | Stage status, monitoring, scheduled run history | Prefect dashboard screenshots |
| Artifacts and logs | Model file, metrics, run log | Repository |
| REST layer | At least one GET and one POST with the JSON response | Report, screenshots |
| Execution environment | Where the code runs and where the source code lives | Screenshots |
| Video | The pipeline running from the repository | Google Drive link |

## What is a runner?

Reader question: in a CI workflow file the word `runs-on` or "runner" appears. What is a runner?

1. A runner is the machine on which a job runs. In plain words, it is a machine.
2. It may be an Ubuntu machine, a Windows machine or a macOS machine.
3. You choose it in the workflow's YAML file, for example Ubuntu.
4. When code is pushed, it goes to the repository, which holds the workflow file. The push triggers the workflow, which needs a runner.
5. GitHub allocates a virtual machine (VM) to execute the job. That VM is the runner.
6. So a runner is a compute resource provisioned to run that workflow's job, and then turned off. That reading is correct: a runner is a machine in plain words.

:::note Added for this site
GitHub's page on GitHub-hosted runners (opened on 28 November 2026) calls a runner a machine that executes the jobs in a workflow, says GitHub-hosted runners are new virtual machines (single-CPU ones run in a container on a shared VM), and lists Ubuntu Linux, Windows and macOS. The page did not state that the machine is discarded afterwards, so that part is not confirmed by it. Demo 4 below imitates the "create, use, discard" cycle with a temporary folder.
:::

## Questions on tools and accounts

### Which environment can Prefect run in?

- Question: can the Prefect part be done in the institute's virtual machine, in Google Colab, or anywhere else? Answer: yes, you can use it.
- You do not need the institute's lab environment for Prefect. You can log in to the Prefect URL in a browser and see your complete workflow there.

### Are both a GitHub account and a Prefect account needed?

- Yes, you need both.
- GitHub holds the source code. Prefect manages the pipeline: the flow of the stages, for example the flow that executes the test cases.
- Reader question: if the source code is already on your own machine, can Prefect be used without GitHub? Answer: if you can connect your source code to Prefect, that is acceptable.
- Whichever way you do it, include screenshots that show where your project source code is and what the execution environment is. For example, if the code is local in VS Code, show that.

## A reference report

A strong report from an earlier batch is the model to copy. Its layout, in order:

1. The **problem statement**.
2. The **project objectives**.
3. The **architecture**, as layers: presentation layer, API layer, orchestration, artifacts and observability.
4. The **end-to-end flow**, written out.
5. A **flow diagram** showing which layer does what.
6. The **code**, shown in VS Code, with the Prefect screens next to it.
7. For each stage, its **status**, for example monitoring and the scheduled run history.
8. The **project structure** (the folders and files).
9. The **data quality results**: about 5,000 records before cleaning, and 4,600 after the cleaning and feature engineering. The report shows these validations and the cleaning.
10. The **EDA**.
11. Access to the **code**.
12. The **API response**: the JSON response the pipeline returns, with evidence from the browser.
13. A **POST request** example. A GET request is shown in the same way.

```mermaid
flowchart TB
  PS["Problem statement<br/>and objectives"] --> AR["Architecture layers<br/>presentation, API,<br/>orchestration, artifacts,<br/>observability"]
  AR --> FL["End-to-end flow<br/>and flow diagram"]
  FL --> CD["Code and project<br/>structure"]
  CD --> OR["Orchestration evidence<br/>status, monitoring,<br/>run history"]
  OR --> DQ["Data quality<br/>5000 rows to 4600"]
  DQ --> ED["EDA"]
  ED --> AP["API evidence<br/>JSON responses,<br/>GET and POST"]
```

:::note Added for this site
The reference is a student's report from a previous batch, kept as a model of what to include. The skeleton below is rebuilt from the headings above; it is not a copy of that report.
:::

### A README skeleton

```markdown
# Project title

## Problem statement
## Objectives
## Data set (source, rows, columns, licence)
## Architecture (presentation, API, orchestration, artifacts, observability)
## End-to-end flow (diagram)
## Execution environment (where the code runs, where the source code lives)
## Project structure
## How to run
## Stage results (rows before and after, checks passed)
## EDA (correlations, encodings)
## Model (algorithm, metrics)
## Orchestration evidence (status, monitoring, run history)
## API evidence (GET and POST requests with JSON responses)
## Video link
```

## Where an API is used, and where it is not

Reader question: the data set has 5,000 rows and after filtering it has 4,600. Was an API used to filter?

1. No. An API is not used for the filtering.
2. Cleaning, imputation and feature engineering are preprocessing. They are not part of an API.
3. APIs come at a later stage. There you have the endpoints, you call them, and you get data back.
4. For example, the pipeline status history is read through an API.
5. Another example is a prediction request. A POST request sends the input and returns a prediction; a GET request reads a result.
6. So the REST API appears at the serving end: results, status, predictions. Preprocessing needs no API.

Reader question: if the REST calls are the ones you already know, where do they come in? Answer: after the pipeline has produced its artifacts, at the endpoints, as described above.

```mermaid
flowchart LR
  subgraph NoAPI["Inside the pipeline: no API needed"]
    A["Ingest"] --> B["Clean, impute,<br/>feature engineering"] --> C["EDA"] --> D["Train"]
  end
  D --> F["Artifacts and logs"]
  subgraph API["Serving end: REST API"]
    G["GET status history"]
    H["POST prediction request"]
  end
  F --> G
  F --> H
```

## The next meeting

The topic continues at the next contact session. Contact session 6 is API-driven ML pipelines, which builds on a pipeline like the one you make for the project.

## Worked example, step by step

We follow the data quality numbers by hand before any code. The data set has 5,000 rows and 20 columns.

1. 250 rows are exact copies of other rows. Removing them leaves $5000 - 250 = 4750$.
2. 100 of the remaining rows have an area of $-1$, which is impossible. Removing them leaves $4750 - 100 = 4650$.
3. 50 of the remaining rows have no price, and the price is what we predict. Removing them leaves $4650 - 50 = 4600$.
4. 200 rows have no city. We do not drop these. We fill the gap with the most common city.
5. The usable share is $4600 / 5000 \times 100 = 92\%$.

In words: drop what cannot be repaired (copies, impossible values, no answer to learn from), repair what can be repaired (a missing category), and report the row count before and after. A report that says "5,000 rows became 4,600" lets an evaluator check your pipeline by arithmetic.

Next, the effect of a city. If the learned price rises by 60 for Mumbai compared with Pune, a flat that is otherwise identical should differ by about 60 between the two.

## Code you can run

All blocks run with Python 3, NumPy and pandas only. Tested with Python 3 in a clean environment on 28 November 2026 (NumPy 2.5.5, pandas 3.1.1).

### Demo 1: build the data and run the quality checks

We build a seeded data set of 5,000 rows and 20 columns with the faults of the worked example, then clean it step by step and print the row count after each step.

```python
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

work = Path(tempfile.gettempdir()) / "s5_project"
work.mkdir(exist_ok=True)

rng = np.random.default_rng(7)
n = 4750
df = pd.DataFrame({
    "area": rng.uniform(400, 2500, n).round(0),
    "bedrooms": rng.integers(1, 6, n),
    "bathrooms": rng.integers(1, 4, n),
    "age": rng.integers(0, 40, n),
    "distance_km": rng.uniform(1, 30, n).round(1),
    "floor": rng.integers(0, 20, n),
    "city": rng.choice(["Pune", "Delhi", "Mumbai", "Chennai"], n),
    "furnishing": rng.choice(["none", "semi", "full"], n),
    "parking": rng.choice(["yes", "no"], n),
})
for i in range(1, 11):
    df[f"n{i:02d}"] = rng.normal(0, 1, n).round(3)
boost = {"Pune": 0, "Delhi": 20, "Mumbai": 60, "Chennai": -10}
df["price"] = (3.0 * df["area"] + 40 * df["bedrooms"] - 2 * df["age"]
               - 5 * df["distance_km"] + df["city"].map(boost)
               + rng.normal(0, 60, n)).round(1)

bad = rng.choice(n, 150, replace=False)
df.loc[bad[:100], "area"] = -1
df.loc[bad[100:], "price"] = np.nan
df.loc[rng.choice(n, 200, replace=False), "city"] = np.nan
raw = pd.concat([df, df.sample(250, random_state=1)], ignore_index=True)
raw.to_csv(work / "raw.csv", index=False)

print("raw shape:", raw.shape)
step1 = raw.drop_duplicates()
print("after removing duplicates:", len(step1))
print("rows with area <= 0:", int((step1["area"] <= 0).sum()))
print("rows with no price:", int(step1["price"].isna().sum()))
print("rows with no city:", int(step1["city"].isna().sum()))
step2 = step1[step1["area"] > 0]
step3 = step2.dropna(subset=["price"])
print("after range check:", len(step2))
print("after dropping rows with no price:", len(step3))
print("usable share (%):", round(len(step3) / len(raw) * 100, 1))
step3.to_csv(work / "clean.csv", index=False)
```

**Reading the output.**

- The run prints `raw shape: (5000, 20)`, then 4750 after duplicates, 100 rows with area at or below zero, 50 with no price and 200 with no city.
- The range check leaves 4650 and the price check leaves 4600, a usable share of 92.0 percent.
- These equal the hand numbers.
- A wrong value would show up as a count that does not subtract cleanly, for example if a duplicate row also had a bad area and was counted twice.

**Line by line.**
- `rng = np.random.default_rng(7)` fixes the random numbers, so every run prints the same counts.
- `df.sample(250, random_state=1)` picks 250 rows to copy. Appending them creates exactly 250 duplicates.
- `df.loc[bad[:100], "area"] = -1` and `df.loc[bad[100:], "price"] = np.nan` make two different faults on two different groups of rows, so the counts do not overlap.
- Rows with no city are kept on purpose; the next demo fills them.

### Demo 2: impute, encode, correlate and train

We fill the gaps, encode the three text columns in the three ways named for the project, print the strongest correlations and fit linear regression with NumPy.

```python
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

work = Path(tempfile.gettempdir()) / "s5_project"
df = pd.read_csv(work / "clean.csv")

num_cols = df.select_dtypes("number").columns.drop("price")
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())
df["city"] = df["city"].fillna(df["city"].mode()[0])
print("missing after imputation:", int(df.isna().sum().sum()))

onehot = pd.get_dummies(df["city"], prefix="city").astype(int)
freq = df["furnishing"].map(df["furnishing"].value_counts(normalize=True)).round(3)
binary = (df["parking"] == "yes").astype(int)
print("one-hot columns:", list(onehot.columns))
print("frequency codes:", df["furnishing"].value_counts(normalize=True).round(3).to_dict())
print("binary codes:", list(zip(df["parking"].head(3), binary.head(3))))

feats = pd.concat([df[num_cols], onehot, freq.rename("furnishing_freq"), binary.rename("parking_bin")], axis=1)
corr = feats.assign(price=df["price"]).corr()["price"].drop("price")
print("top correlations with price:")
print(corr.abs().sort_values(ascending=False).head(4).round(3).to_string())

order = np.random.default_rng(3).permutation(len(feats))
cut = int(0.8 * len(feats))
tr, te = order[:cut], order[cut:]
X = np.column_stack([np.ones(len(feats)), feats.to_numpy(float)])
y = df["price"].to_numpy(float)
beta, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
pred = X[te] @ beta
mae = np.abs(pred - y[te]).mean()
r2 = 1 - ((y[te] - pred) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()
print("train rows:", len(tr), "test rows:", len(te))
print("MAE:", round(mae, 1), "R2:", round(r2, 4))
np.save(work / "beta.npy", beta)
pd.Series(feats.columns).to_csv(work / "features.csv", index=False)
feats.median().to_csv(work / "medians.csv")
```

**Reading the output.**

- No value is missing after imputation (0).
- One-hot encoding made four city columns.
- Frequency coding turned each furnishing level into its share of rows (0.342 for `semi`, 0.34 for `full`, 0.318 for `none`).
- Binary coding turned `no` and `yes` into 0 and 1.
- The correlation with price is 0.998 for `area` and at most 0.032 for the next three, so area dominates.
- The 80/20 split gives 3,680 training and 920 test rows.
- The model scores a mean absolute error (MAE) of 47.6 and an R squared of 0.9989 on the test rows.

:::warning What this score does not show
The prices were generated from a nearly straight-line rule plus noise, so an R squared near 1 is expected and says nothing about real data. On a real Kaggle file the score will be lower and the correlations will be spread across more columns. Also, the ten noise columns `n01` to `n10` are in the model on purpose: the correlation table is how you spot that they carry no signal. A random forest was not run here, because the demos use only NumPy and pandas.
:::

**Line by line.**
- `fillna(df[col].median())` fills numeric gaps with the middle value, which an outlier cannot drag. `mode()[0]` fills the category with its most common value.
- `value_counts(normalize=True)` gives shares; mapping them back onto the column is frequency encoding.
- `np.linalg.lstsq` solves linear regression directly; the column of ones in `X` is the intercept.
- The model file, feature names and medians are saved as artifacts for the API demo.

### Demo 3: a pipeline with stage status and run history

- The orchestration dashboard shows each stage's status and a run history.
- This stand-in imitates that behaviour offline: a decorator records every stage, and a rule stops a run when too few rows survive.
- It is not Prefect.

```python
import json
import tempfile
import time
from pathlib import Path
import numpy as np
import pandas as pd

work = Path(tempfile.gettempdir()) / "s5_project"
work.mkdir(exist_ok=True)
history = []

def stage(name):
    def wrap(fn):
        def run(state):
            started = time.perf_counter()
            rows_in = len(state["df"])
            try:
                state = fn(state)
                status, error = "ok", ""
            except Exception as exc:
                status, error = "failed", str(exc)
            history.append({"stage": name, "status": status, "rows_in": rows_in,
                            "rows_out": len(state["df"]), "error": error,
                            "seconds": round(time.perf_counter() - started, 4)})
            if status == "failed":
                raise RuntimeError(f"{name} failed: {error}")
            return state
        return run
    return wrap

@stage("ingest")
def ingest(state):
    state["df"] = pd.read_csv(work / "raw.csv")
    return state

@stage("clean")
def clean(state):
    df = state["df"].drop_duplicates()
    df = df[df["area"] > 0].dropna(subset=["price"])
    state["df"] = df
    return state

@stage("validate")
def validate(state):
    if len(state["df"]) < state["min_rows"]:
        raise ValueError(f"only {len(state['df'])} rows, need {state['min_rows']}")
    return state

def pipeline(min_rows):
    state = {"df": pd.DataFrame(), "min_rows": min_rows}
    for step in (ingest, clean, validate):
        state = step(state)
    return state

for run_id, min_rows in enumerate([4500, 4700], start=1):
    mark = len(history)
    try:
        pipeline(min_rows)
        outcome = "success"
    except RuntimeError as exc:
        outcome = f"stopped: {exc}"
    for row in history[mark:]:
        row["run"] = run_id
    print(f"run {run_id}:", outcome)

table = pd.DataFrame(history)[["run", "stage", "status", "rows_in", "rows_out"]]
print(table.to_string(index=False))
(work / "history.json").write_text(json.dumps(history))
```

**Reading the output.**

- Run 1 requires at least 4,500 rows and succeeds: ingest reads 5,000, clean returns 4,600 and validate passes.
- Run 2 requires 4,700 and the `validate` stage fails with `only 4600 rows, need 4700`.
- The history table has six rows, one per stage per run, and the failed stage is the third row of run 2.
- That table is the same information a run-history view shows, and it is what the report's "status and monitoring" section should evidence.

**Line by line.**
- `stage(name)` is a decorator factory: it wraps a function so that its status, row counts and time are always recorded, even on failure.
- `raise RuntimeError(...)` after recording stops the later stages, as a failed task stops its dependants.
- The `mark` index separates the rows that belong to the current run.

### Demo 4: a REST layer that is separate from the pipeline

The API sits after the pipeline: it reads artifacts (the history, the model) and answers requests. This demo uses the standard WSGI interface and calls the application in the same process, so nothing opens a network port.

```python
import io
import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

work = Path(tempfile.gettempdir()) / "s5_project"
beta = np.load(work / "beta.npy")
names = pd.read_csv(work / "features.csv").iloc[:, 0].tolist()
medians = pd.read_csv(work / "medians.csv", index_col=0).iloc[:, 0]
history = json.loads((work / "history.json").read_text())

def app(environ, start_response):
    method, path = environ["REQUEST_METHOD"], environ["PATH_INFO"]
    if method == "GET" and path == "/health":
        code, body = "200 OK", {"status": "ok"}
    elif method == "GET" and path == "/runs":
        code, body = "200 OK", {"stages": len(history), "failed": [h["stage"] for h in history if h["status"] == "failed"]}
    elif method == "POST" and path == "/predict":
        size = int(environ.get("CONTENT_LENGTH") or 0)
        payload = json.loads(environ["wsgi.input"].read(size))
        row = medians.copy()
        for key, value in payload.items():
            if key in row.index:
                row[key] = value
        if "city" in payload:
            row[[c for c in names if c.startswith("city_")]] = 0
            row["city_" + payload["city"]] = 1
        x = np.concatenate([[1.0], row[names].to_numpy(float)])
        code, body = "200 OK", {"predicted_price": round(float(x @ beta), 1)}
    else:
        code, body = "404 Not Found", {"error": "no such endpoint"}
    data = json.dumps(body).encode()
    start_response(code, [("Content-Type", "application/json")])
    return [data]

def call(method, path, payload=None):
    raw = json.dumps(payload).encode() if payload else b""
    environ = {"REQUEST_METHOD": method, "PATH_INFO": path,
               "CONTENT_LENGTH": str(len(raw)), "wsgi.input": io.BytesIO(raw)}
    seen = {}
    body = b"".join(app(environ, lambda status, headers: seen.update(status=status)))
    return seen["status"], json.loads(body)

print(call("GET", "/health"))
print(call("GET", "/runs"))
print(call("POST", "/predict", {"area": 1000, "bedrooms": 3, "city": "Pune"}))
print(call("POST", "/predict", {"area": 1000, "bedrooms": 3, "city": "Mumbai"}))
print(call("GET", "/missing"))
```

**Reading the output.**

- `/health` returns `{'status': 'ok'}`.
- `/runs` reports 6 stage records and one failed stage, `validate`.
- A 1,000 square foot, 3-bedroom flat in Pune is predicted at 3003.9, and the same flat in Mumbai at 3065.2.
- The difference is 61.3, close to the 60 that was built into the data, so the model learned the city effect.
- An unknown path returns `404 Not Found`.

**Line by line.**
- A GET reads something that already exists (health, history). A POST sends input and gets a computed answer back. That is the split described in the report layout.
- `row = medians.copy()` starts every prediction from a typical flat and overwrites only the fields the caller sent.
- Setting all `city_*` columns to 0 and then one to 1 repeats the one-hot encoding used in training. Forgetting this would silently keep the median city.
- Preprocessing (demo 1 and 2) never touched this code, which is the answer to "where is the API?".

### Demo 5: a runner is a machine that exists only for the job

This demo creates a temporary "runner" folder, copies the repository into it, runs the steps, and deletes it, for a passing and a failing test. It imitates what a CI service does; it is not GitHub.

```python
import shutil
import tempfile
from pathlib import Path

repo = Path(tempfile.mkdtemp(prefix="repo_"))
(repo / "requirements.txt").write_text("numpy\npandas\n")
(repo / "main.py").write_text("print('pipeline ran')\n")
(repo / "test_main.py").write_text("assert 1 + 1 == 2\n")

def run_job(repository, steps):
    runner = Path(tempfile.mkdtemp(prefix="runner_"))
    print("runner created:", runner.name.split("_")[0], "exists:", runner.exists())
    checkout = runner / "work"
    shutil.copytree(repository, checkout)
    print("checkout files:", sorted(p.name for p in checkout.iterdir()))
    ok = True
    for name, action in steps:
        try:
            action(checkout)
            print("step", name, "passed")
        except AssertionError:
            print("step", name, "failed")
            ok = False
            break
    shutil.rmtree(runner)
    print("runner destroyed, exists:", runner.exists())
    return ok

def run_tests(folder):
    exec((folder / "test_main.py").read_text())

def smoke(folder):
    assert (folder / "main.py").exists()

print("CI result:", run_job(repo, [("tests", run_tests), ("smoke run", smoke)]))
(repo / "test_main.py").write_text("assert 1 + 1 == 3\n")
print("CI result:", run_job(repo, [("tests", run_tests), ("smoke run", smoke)]))
shutil.rmtree(repo)
```

**Reading the output.**

- The first job creates the runner, checks out three files, passes both steps, destroys the runner and prints `CI result: True`.
- The second job changes the test to `1 + 1 == 3`: the `tests` step fails, the `smoke run` step never starts, the runner is still destroyed, and the result is `False`.
- A failing step stops the job but does not leave the machine behind.

**Line by line.**
- `tempfile.mkdtemp` makes a fresh empty folder each time, standing in for a fresh machine.
- `shutil.copytree` is the checkout: the runner starts empty and receives the code from the repository.
- `break` after the first failure is why later steps are skipped.
- `shutil.rmtree(runner)` runs whether the steps passed or failed.

## Common mistakes

1. **Using an API to do the cleaning.** It feels right because the whole project is called "API-driven". Cleaning, imputation and feature engineering are ordinary code inside the pipeline. Put the API at the serving end: status, results, predictions.
2. **Submitting only a repository link.** The evaluators cannot see a run from a link. Include screenshots of the execution environment, the stage status and the API responses, plus the video link.
3. **Not saying where the code runs.** A local VS Code project is fine, but say so and show it. A report with no execution environment is hard to verify.
4. **Reporting a model score without the data checks.** A high score on uncleaned data proves nothing. State rows before and after cleaning and what was removed.
5. **Treating "group work" as "one upload".** The work is done together but each member uploads it, with the video shared through a drive link.

## Practice questions

:::note Added for this site
The recording had no quiz. The questions below are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Name the stages of the example project pipeline in order.</summary>

Ingest, preprocessing (cleaning, imputation, scaling), exploratory data analysis (correlation, encoding), model training, then artifacts and logs, and finally the REST layer that serves results.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which accounts does the project need, and what is each used for?</summary>

A GitHub account for the source code and the pipeline's repository, and a Prefect account to manage and watch the pipeline's flow. A token may also be needed for tools that call a service for you.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A data set has 8,000 rows. 400 are exact copies, 160 of the rest have an impossible age, and 40 have no target value. How many usable rows remain, and what share is that?</summary>

$8000 - 400 = 7600$, then $7600 - 160 = 7440$, then $7440 - 40 = 7400$. The share is $7400 / 8000 \times 100 = 92.5\%$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Your pipeline cleans 5,000 rows down to 4,600. Is a REST API involved in that step? Where would an API appear?</summary>

- No.
- Cleaning is preprocessing code.
- An API appears at the serving end: a GET endpoint can return the pipeline status history, and a POST endpoint can accept a prediction request and return the result.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> What is a runner, and why does a failing test not leave a machine running?</summary>

A runner is the machine that executes a CI job, such as a GitHub-hosted Ubuntu, Windows or macOS machine. The CI service allocates it for the job and releases it afterwards, whether the steps passed or failed.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> In demo 3 the second run needs 4,700 rows and stops. Is that a bug or the intended behaviour? What would you change if you believed 4,600 was acceptable?</summary>

- It is the intended behaviour: the validate stage compares the surviving rows with a threshold, finds 4,600 below 4,700, and fails the run on purpose.
- If 4,600 is acceptable, lower the threshold, with a reason you can write in the report.
- Do not remove the check, because it is what protects later stages from too little data.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Demo 2 reports an R squared of 0.9989. Why should you not quote this as evidence that the method works on your own data set?</summary>

- The prices were generated from a nearly linear rule with small noise, so a linear model is almost perfect by construction.
- A real data set has messier relationships.
- Quote the score for your data, state how you split it, and compare with a simple baseline such as predicting the average price.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Two members of a group each upload the same report and the same video link. Is this the intended submission?</summary>

- Yes.
- The work is done as a group and each member uploads it individually, because evaluators then give the same marks to every member of the group.
- The video is shared through a drive link, since the portal cannot hold a video.

</details>

## Go deeper

- GitHub Docs, "GitHub-hosted runners" (concepts page), opened 28 November 2026: a runner is a machine that executes a workflow's jobs; GitHub-hosted runners are available for Ubuntu Linux, Windows and macOS.
- FastAPI, "First steps" tutorial, opened 28 November 2026: interactive docs at `/docs` and the OpenAPI schema at `/openapi.json`.
- Earlier in this course: [DataOps: an introduction](/docs/bits/api-driven-cloud-architecture/session-4/dataops-introduction) and [API basics](/docs/bits/api-driven-cloud-architecture/session-1/api-basics).

## Check yourself

- I can list the stages of the project pipeline and say which artifacts each leaves behind.
- I can compute rows remaining after removing duplicates, impossible values and rows with no target, and report the share.
- I can say why preprocessing needs no API and name two endpoints that do (a GET and a POST).
- I can lay out a report with problem statement, architecture layers, flow, quality results, orchestration evidence and API evidence.
- I can explain what a runner is and why it is not kept after the job.
- I can say what to submit and how: each member uploads, the video goes through a drive link.

## Where to go next

- Next class meeting: the course plan puts API-driven ML pipelines next. No recording is available yet, so there is no chapter.
- Back to [DataOps: an introduction](/docs/bits/api-driven-cloud-architecture/session-4/dataops-introduction) in session 4, which this session deepened.
- Related: [CI/CD for data pipelines](/docs/bits/api-driven-cloud-architecture/session-5/ci-cd-for-data-pipelines), the chapter before this one, for the workflow file the runner executes.
