---
id: bits-api-s5-prefect
title: "Prefect: Orchestrating a Cloud-Native Data Pipeline"
sidebar_label: "2 · Prefect orchestration"
sidebar_position: 2
slug: /bits/api-driven-cloud-architecture/session-5/prefect-orchestration
description: "What a cloud-native pipeline needs, how Prefect coordinates tasks in dependency order, its core concepts (flow, task, deployment, work pool, worker, state), retries, caching, idempotency, deployment steps, Prefect Cloud against a local server, and its REST API, with offline stand-ins you can run."
tags: [bits, api, prefect, orchestration, data-pipelines, dataops]
---

import BitsFlowRetryLab from '@site/src/components/viz/BitsFlowRetryLab';

> **Source:** BITS S1-26_AIMLCZG549 (API-driven Cloud Native Solutions), class of 28 Nov 2026, the Prefect part of the DataOps session.

:::note Source and status
This chapter follows the Prefect part of the class recording of 28 Nov 2026, in spoken order. The class slides for this part were not available, so every diagram is drawn for this site.

- The Python blocks need only the standard library. They are small stand-ins that imitate how Prefect behaves (retries, caching, ordering, states). They do not import Prefect, and they were run offline.
- The real Prefect decorators shown in `text` blocks were confirmed against the Prefect documentation pages for flows, retries, caching and installation, opened on 28 Nov 2026. No real Prefect flow was run for this chapter.
- Not confirmed: the exact `prefect cloud login` command line and the syntax of a task timeout. They are described as taught.
:::

**In one line.** An orchestrator such as Prefect runs your pipeline's steps in the right order, at the right time and under the right conditions, retries the ones that fail for temporary reasons, and records the state of every run.

:::tip Before you start
- You should know what DataOps is and why data pipelines need it: [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth), and the earlier introduction: [DataOps: an introduction](/docs/bits/api-driven-cloud-architecture/session-4/dataops-introduction).
- You should know what a REST API is: [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql).
- Reading time about 35 minutes, plus 10 minutes to run the four blocks.
- After this chapter you can name the core Prefect concepts and say how they relate, say which failures to retry and which not, make a task safe to repeat, list the steps to deploy a scheduled flow, choose between Prefect Cloud and a local server, and say what the REST API is for.
:::

## In 30 seconds

- Think of a restaurant kitchen at dinner time.
- The soup cannot be served before the stock is made, and the dessert waits for the order slip.
- A head chef watches every station, starts each dish when its inputs are ready, and calls for a redo if a pan burns.
- A data pipeline has the same shape: load the data, clean it, train the model, write the report.
- Prefect plays the head chef.
- It does not cook (your Python code does that).
- It decides the order, the timing and what to do when something goes wrong, and it writes down what happened.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Orchestration | Coordinating many steps so they run in the correct order, at the correct time, under the correct condition | Clean data before training |
| Flow | The whole workflow, a Python function with a flow decorator | The daily report pipeline |
| Task | One unit of work inside a flow, with its own state, retries and caching | `clean_data` |
| Deployment | The configuration that makes a flow available for scheduled, remote or externally triggered runs | Run at 06:00 daily |
| Work pool | The link between orchestration and the place where code runs | A Docker pool |
| Worker | A process that checks its work pool for scheduled work and starts the flow run | A process on a server |
| Flow run, task run | One execution of a flow, or of a task | Today's 06:00 run |
| State | The current condition of a run | Scheduled, Running, Completed, Failed |
| Idempotency | Repeating an operation gives the same final result | Inserting 1000 records twice still leaves 1000 |

## The big picture

This diagram was drawn for this site. It shows who does what in a cloud-native pipeline.

```mermaid
flowchart LR
  CODE["Code and workflow definition<br/>stored in GitHub"] --> CI["GitHub Actions<br/>integration, testing, deployment"]
  CI --> ORCH["Prefect Cloud<br/>orchestration, scheduling, monitoring"]
  ORCH --> EXEC["Execution infrastructure<br/>runs processing and ML tasks"]
  EXEC --> OUT["Processed data sets,<br/>models, visualisations, reports"]
  ORCH -.->|"REST API"| APP["Other applications"]
```

## What a cloud-native pipeline needs

Recap: [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth) explains why DataOps is necessary. This chapter is about how to implement it.

A cloud-native pipeline should be:

- automated;
- scalable;
- accessible through APIs;
- able to recover from failure;
- continuously monitored.

That is the job Prefect Cloud is used for in this course: **orchestration, scheduling and monitoring**.

## Where the pieces live

- The code is stored: the Python code and the workflow definition.
- That code is stored in GitHub.
- GitHub Actions automates the integration, the testing and the deployment. [CI/CD for data pipelines](/docs/bits/api-driven-cloud-architecture/session-5/ci-cd-for-data-pipelines) covers that part.
- Prefect Cloud orchestrates, schedules and monitors the workflow.
- Some execution infrastructure executes the data processing and the machine learning tasks.
- The final products are the processed data sets, the models and the visualisations, and the report that the pipeline generates.
- Prefect also has APIs, which allow other applications to interact with the orchestration system programmatically.

## What Prefect is

- Prefect is a cloud-native data pipeline orchestration tool, the one used in this course.
- It is designed for data engineers, data scientists and machine learning engineers.
- It coordinates the multiple actors of a pipeline so that they execute in the correct order, at the correct time and under the correct condition.

### The idea in plain words

**Four functions, one order.** Take four small Python functions:

1. `load_data`
2. `clean_data`
3. `train_model`
4. `generate_report`

- The model cannot be trained until the data is clean.
- The report cannot be generated until the model is trained.
- So the order is fixed: load the data, then cleanse it, then train the model, then generate the report.
- Prefect manages these dependencies. It coordinates the execution and tracks the state of each activity.

In words: each step waits for the step before it, and Prefect keeps the list of who is waiting for whom and what each one is doing now.

### Open source and managed

- Prefect manages the complete workflow without you learning a new programming language: you keep writing Python.
- It provides open-source orchestration capabilities.
- Prefect Cloud provides managed orchestration services: scheduling, retries, monitoring, REST API access and scaling.
- So Prefect Cloud manages the complete orchestration.
- The Python code you wrote runs on whatever **execution infrastructure** you configured. Orchestration and execution are two separate things.

:::note Correction
The tool name is sometimes written as "Prefix" or "prefix". The tool is Prefect.
:::

## The core concepts

### Flow

- A flow is your complete workflow.
- A flow is defined with a decorator (a line placed above a function that marks it as a flow). You import `flow` from the `prefect` package.
- A flow has multiple tasks, and it can also contain other flows.
- For example, one flow may print a message and another flow may perform other tasks.
- A flow represents the complete workflow.

The Prefect documentation page for flows, opened on 28 Nov 2026, shows the import and the decorator like this:

```text
from prefect import flow, task

@flow
def explain_flows():
    ...
```

### Task

- Inside a flow you have individual tasks.
- A task is an individual unit of work within a workflow. `clean_data` is one task.
- You define a task with the task decorator, imported from the same package.
- A task has its own state, its retries, its caching and its execution information.

```text
@task
def add_one(x):
    ...
```

### Deployment

- A deployment is the configuration that makes a flow available for scheduled, remote or externally triggered execution.
- It holds the schedule of the workflow, the parameters, the work pool and the runtime settings.
- The flow is the workflow definition. The deployment describes how that workflow should be executed operationally.

### Work pool and worker

- A work pool connects orchestration with execution infrastructure.
- You can configure different work pools: for local processes, for Docker containers, for Kubernetes environments.
- A worker checks for scheduled work associated with its work pool and starts the corresponding flow run.

### State

- A state shows the current execution condition of a run.
- It starts as scheduled, then running.
- If it is running and fails (it errors out), it goes to a failed state.
- If it is running and succeeds, it goes to the completed state.
- The flow documentation lists the flow run states as Scheduled, Pending, Running, Completed, Failed, Cancelled and Crashed.

### The concepts side by side

| Concept | What it is |
| --- | --- |
| Flow | Your workflow definition |
| Task | Your individual operation |
| Deployment | The operational configuration |
| Flow run | One execution of a flow |
| Task run | One execution of a task |
| Work pool | The infrastructure coordination mechanism |
| Worker | Starts the scheduled execution |

```mermaid
flowchart TB
  F["Flow<br/>(definition)"] -->|"described by"| D["Deployment<br/>(schedule, parameters, work pool, settings)"]
  D -->|"creates, over time"| FR["Flow runs<br/>(one per execution)"]
  FR --> TR["Task runs<br/>(one per task execution)"]
  D --> WP["Work pool<br/>(Docker, Kubernetes, local process)"]
  W["Worker"] -->|"polls"| WP
  W -->|"starts"| FR
```

**One deployment, many flow runs.**

- A flow that is scheduled daily has one deployment, and over time it may have hundreds of flow runs.
- A flow run every day for 60 days gives 1 deployment and 60 flow runs.
- The demo further down prints this count.

:::note Converting plain functions
In the demo webinar of the course, small Python functions from a small data science project are converted into a Prefect workflow by adding these decorators. This chapter teaches the concepts and offline stand-ins instead.
:::

## Worked example, step by step

Small numbers, by hand, before the code. The task durations are chosen for this site.

1. The flow has four tasks with durations load 2 s, clean 3 s, train 5 s, report 1 s. With no failure the flow takes 2 + 3 + 5 + 1 = 11 s.
2. Now `clean_data` fails twice (the service is unavailable) and then succeeds. The task is allowed `retries=3`, with a delay of 5 s between attempts.
3. Attempt 1 fails after 3 s. Wait 5 s. Attempt 2 fails after 3 s. Wait 5 s. Attempt 3 succeeds after 3 s. Clean takes 3 + 5 + 3 + 5 + 3 = 19 s.
4. The flow takes 2 + 19 + 5 + 1 = 27 s, and it still completes.
5. If `retries=0`, the first failure is final. The flow takes 2 + 3 = 5 s and stops in a failed state. Train and report are never reached.
6. If `retries=1` with 2 failures, the flow fails after 2 + 3 + 5 + 3 = 13 s, because two attempts fail and no third attempt is allowed.

In words: total time is the work of every attempt plus the waiting between attempts, and a task that runs out of retries stops everything after it.

## Failures, retries, caching and the rest

Why this matters: in any distributed system, failures are unavoidable. Tasks should be designed so that they recover from failure safely.

### Retry

- A retry mechanism executes a failed task again.
- You specify the number of retries. With `retries=3` the task is retried up to three more times after the initial failed attempt.
- Retries are generally successful for transient failures: network failures or unavailable services.
- The Prefect retries guide, opened on 28 Nov 2026, shows the form with a delay in seconds:

```text
@task(retries=4, retry_delay_seconds=5)
```

- The same page shows a list of delays and an exponential backoff helper:

```text
@task(retries=4, retry_delay_seconds=[1, 2, 4, 8])
```

### Permanent failures

- Some failures are permanent. An invalid schema is one.
- Retrying will not help. Such failures need to be investigated and corrected.

### Caching

- Caching stores previously calculated results so that an expensive operation does not have to be repeated.
- If the inputs are not changing, the values can be cached.
- Example: a feature engineering step takes one hour. If the data set is unchanged, cache the result and save that hour.
- The Prefect caching guide, opened on 28 Nov 2026, shows a cache policy on the task decorator that keys the cache on the task's inputs, and an expiration:

```text
from prefect.cache_policies import INPUTS

@task(cache_policy=INPUTS)
```

### Timeout

- A timeout prevents a task from running indefinitely.
- You specify a number of seconds, and you can configure that value.
- The exact decorator argument was not checked against the documentation.

### Idempotency

- Idempotency means executing the same operation repeatedly produces the same final result.
- Example: a task inserts 1000 records into a database. Without idempotency, running it twice inserts 2000 records.
- With idempotency, running it twice still leaves 1000 records.
- Even when the execution repeats, the result does not change.
- This matters because retries repeat work. A retry of a non-idempotent task can do harm.

### Small task boundaries

- Suppose you write one large function that performs many steps. Divide that pipeline into smaller tasks instead.
- With small task boundaries, if one step fails (for example one visualisation), you need not repeat the complete process.
- You do not need to repeat the whole data collection or feature step just because one chart failed.

## Code you can run

### Block 1: a retry decorator

We first imitate Prefect's retry: a decorator that re-runs a failing task. It keeps a clock of the waiting time without sleeping, so the demo runs at once.

```python
import functools

def task(retries=0, retry_delay_seconds=0):
    def wrap(fn):
        @functools.wraps(fn)
        def run(*args, **kwargs):
            attempts = 0
            waited = 0
            while True:
                attempts += 1
                try:
                    result = fn(*args, **kwargs)
                    print(f"{fn.__name__}: Completed after {attempts} attempt(s), waited {waited}s")
                    return result
                except ConnectionError as err:
                    if attempts > retries:
                        print(f"{fn.__name__}: Failed after {attempts} attempt(s): {err}")
                        raise
                    waited += retry_delay_seconds
                    print(f"{fn.__name__}: attempt {attempts} failed ({err}); retrying")
        return run
    return wrap

calls = {"n": 0}

@task(retries=3, retry_delay_seconds=5)
def load_data():
    calls["n"] += 1
    if calls["n"] <= 2:
        raise ConnectionError("service unavailable")
    return [1, 2, 3]

print(load_data())

calls["n"] = -10

try:
    load_data()
except ConnectionError:
    print("calls made:", calls["n"] + 10)
```

**Reading the output.**

- The first call fails twice and succeeds on attempt 3: `Completed after 3 attempt(s), waited 10s`. The wait is 2 delays of 5 s.
- The second call sees a service that never recovers. It makes 4 attempts (1 first try and 3 retries), then raises: `Failed after 4 attempt(s)`.
- A wrong value would be 3 or 5 attempts: it would mean the decorator counts retries wrongly.

**Line by line.**

- `except ConnectionError` retries only the transient error type. A `ValueError` for a bad schema passes straight through, which is the "permanent failure" rule.
- `attempts > retries` is the stop test: with 3 retries the 4th failure is final.
- `calls["n"] = -10` resets the counter far below zero so the fake service keeps failing for the whole second call.

:::note Added for this site
This decorator imitates Prefect's retry behaviour. It is not Prefect's code.
:::

### Block 2: caching and idempotency

Next we imitate a cache keyed on inputs, and show an insert that is safe to repeat and one that is not.

```python
import functools
import json

def task(cache=None):
    def wrap(fn):
        @functools.wraps(fn)
        def run(*args):
            if cache is None:
                print(f"{fn.__name__}: run")
                return fn(*args)
            key = (fn.__name__, json.dumps(args))
            if key in cache:
                print(f"{fn.__name__}: Cached (inputs unchanged)")
                return cache[key]
            print(f"{fn.__name__}: run (cache miss)")
            cache[key] = fn(*args)
            return cache[key]
        return run
    return wrap

store = {}
ran = {"seconds": 0}

@task(cache=store)
def feature_engineering(dataset_version):
    ran["seconds"] += 3600
    return f"features-of-{dataset_version}"

feature_engineering("v1")
feature_engineering("v1")
feature_engineering("v2")
feature_engineering("v1")
print("seconds spent:", ran["seconds"], "without cache would be:", 4 * 3600)

table = []

def insert_naive(rows):
    table.extend(rows)

def insert_idempotent(rows):
    seen = {r["id"] for r in table}
    table.extend(r for r in rows if r["id"] not in seen)

batch = [{"id": i} for i in range(1000)]
insert_naive(batch)
insert_naive(batch)
print("naive twice:", len(table))
table.clear()
insert_idempotent(batch)
insert_idempotent(batch)
print("idempotent twice:", len(table))
```

**Reading the output.**

- Calls with `v1`, `v1`, `v2`, `v1` run the one-hour step twice (first `v1`, then `v2`). The two repeats of `v1` are served from the cache. Time spent: 7200 s against 14400 s without the cache.
- The naive insert leaves 2000 records after two runs. The idempotent insert leaves 1000.
- Failure to watch for: if the key left out the input, `v2` would wrongly return the features of `v1`.

**Line by line.**

- `key = (fn.__name__, json.dumps(args))` is the key detail. The cache is keyed on the inputs, so a changed data set version is a new key and the step runs again.
- `seen` holds the ids already stored, so the second insert adds nothing.

### Block 3: a flow in dependency order, with states

This block runs four tasks in dependency order and tracks a state for each. A failure stops everything downstream.

```python
def flow(tasks):
    done = {}
    state = {name: "Pending" for name in tasks}
    order = []
    while len(done) < len(tasks):
        ready = [n for n, (fn, deps) in tasks.items() if n not in done and all(d in done for d in deps)]
        if not ready:
            raise RuntimeError("cycle")
        for name in ready:
            fn, deps = tasks[name]
            state[name] = "Running"
            try:
                done[name] = fn(*[done[d] for d in deps])
                state[name] = "Completed"
                order.append(name)
            except ValueError as err:
                state[name] = "Failed"
                print("failed:", name, err)
                for n in tasks:
                    if state[n] == "Pending":
                        state[n] = "NotReached"
                return state, order
    return state, order

def bad_clean(raw):
    raise ValueError("invalid schema, retry will not help")

tasks = {
    "report": (lambda m: f"report({m})", ["train_model"]),
    "train_model": (lambda c: f"model({c})", ["clean_data"]),
    "clean_data": (lambda r: f"clean({r})", ["load_data"]),
    "load_data": (lambda: "raw", []),
}
print(flow(tasks))

tasks["clean_data"] = (bad_clean, ["load_data"])
print(flow(tasks))

runs = [f"flow-run-{day}" for day in range(1, 61)]
deployments = {"daily-report": {"schedule": "0 6 * * *", "work_pool": "local", "runs": runs}}
print(len(deployments), "deployment,", len(deployments["daily-report"]["runs"]), "flow runs")
```

**Reading the output.**

- The tasks are listed in scrambled order (report first), yet the printed order is `load_data`, `clean_data`, `train_model`, `report`. The dependencies decide the order, not the listing.
- With the bad schema, `clean_data` is `Failed`, and `train_model` and `report` are `NotReached`.
- The last line prints `1 deployment, 60 flow runs`: one configuration, 60 executions.

**Line by line.**

- `ready` is the set of tasks whose dependencies are all done. That single list comprehension is the whole scheduling idea.
- `NotReached` is this block's label for tasks that never started. It is not a Prefect state name.
- The schedule string `0 6 * * *` is a cron expression (a compact way to write "06:00 every day").

:::note Added for this site
This flow runner imitates ordering and state tracking. Prefect itself also runs tasks concurrently and stores states on the server.
:::

## How to deploy a scheduled flow

A flow must be deployed to make its execution possible. The steps, in order:

1. Verify that the flow runs successfully on the local system.
2. Package the dependencies in a reproducible, repeatable environment: for example a requirements text file, or a container image.
3. Create a deployment: specify the schedule, the parameters, the tags and the runtime settings. The trigger is either a schedule or an API call.
4. Select a work pool that suits the infrastructure.
5. Start a worker. It can access your code, your data and the required credentials.
6. Monitor the executions. You can check alerts, and also set up recovery for failures.

**Example.**

- A report is configured to run at 6 AM.
- The deployment defines when and how it runs.
- The worker initiates the execution of the code on the configured infrastructure.

In words: the deployment is the timetable and the instructions, the worker is the person who actually starts the job when the time comes.

## Prerequisites and setup

These steps are best seen in practice, and the demo webinar of the course shows them.

1. **Install Prefect with pip.**
   - pip is the Python package installer. You need to install pip first.
   - The `-U` flag upgrades the package, in case an older version is present.
   - The installation page opened on 28 Nov 2026 gives `pip install -U prefect`, and `prefect version` to check it.
2. **Connect to Prefect Cloud.**
   - `prefect cloud login` connects the local Prefect environment to your Prefect Cloud account.
   - You can also sign in with your account at the Prefect Cloud URL in a browser.
   - The login command was not checked against the documentation.
3. **Or run a local server.**
   - `prefect server start` starts a self-hosted Prefect server. It is a local Prefect server.
   - The installation page confirms the start command in the form `uvx prefect server start`, and a Docker form.

### Prefect Cloud or a local server

| | Prefect Cloud | Local server |
| --- | --- | --- |
| Kind | A managed service | Self-hosted |
| How you reach it | The UI, with a cloud account | `prefect server start` on your machine |
| Best when | You want a more distributed way of working | You want the server to run locally |

- With both approaches you can orchestrate and monitor workflows.
- Either is fine. Choose depending on the installed Prefect version and similar practical points.
- The open-source local option is suggested for the first assignment.

## Account, workspace and API key

The architecture of Prefect Cloud:

1. You need a Prefect account, and you log in with it.
2. A **workspace ID** identifies a workspace within that account.
3. An **API key** authenticates programmatic requests to Prefect Cloud.
4. The workspace is the environment that holds your flows, your deployments and your execution information.
5. A deployment makes a flow available for execution.

**Example.** A workflow should run every day for 60 days. That is 1 deployment and about 60 flow runs, inside one workspace of one account, with the API key authenticating requests.

```mermaid
flowchart TB
  A["Account<br/>(you log in)"] --> WS["Workspace<br/>(identified by workspace ID)"]
  WS --> FL["Flows"]
  WS --> DP["Deployments"]
  WS --> RN["Run information"]
  K["API key"] -.->|"authenticates requests to"| WS
```

:::warning Keep the API key secret
An API key is a credential. Do not paste it into code or a README. [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth) covers how to keep secrets out of a repository.
:::

## Is Prefect free for a student?

A reader's question: is Prefect free for a B.Tech student?

- Answer: Prefect is open source and can be used; earlier batches used it for their assignments, and there is no cost involved. The demo webinar covers its use.
- The Prefect pricing page, opened on 28 Nov 2026, shows a plan named Hobby described as "Free forever". It lists 2 users, 1 workspace, up to 5 deployments and 7 days of run retention.
- The page shows no student or education offer. Check the live pricing page before you rely on these limits, because plans change.
- The open-source server is the one started with `prefect server start`, as above.

:::warning Not confirmed
Whether a particular university account gets any special terms is not stated on the page I opened. Treat only the open-source server and the Hobby plan as confirmed.
:::

You can use it for your assignment, because it is open source, so you can do the whole first assignment with it.

## How a data science project is organised with Prefect

A complete data science project, organised with Prefect, goes through these phases:

1. **Data ingestion.** The data is retrieved from different sources: a CSV file, a database or an API.
2. **Data pre-processing (cleaning).**
   - Clean missing values.
   - Deduplicate.
   - Normalise the values.
   - Encode the categorical variables.
3. **Exploratory data analysis (EDA).** Understand the characteristics of the data using statistics, correlation and visualisation.
4. **Data analysis.** Apply statistical methods or machine learning algorithms.
5. **Data visualisation.** Generate plots, heat maps, charts and reports.

This complete structure is easy to maintain, monitor and debug.

:::note Correction
The text says "Prefect 2". The documentation opened on 28 Nov 2026 is for version 3. The concepts in this chapter are the same in both. The chapter does not state which version your project must use.
:::

### The project structure

The assignment will have a similar structure, with a modular layout where each module has one specific responsibility:

| Folder or file | What it holds |
| --- | --- |
| `data` | The data set |
| `flow` | The workflow definition that coordinates all the tasks |
| `task` | Separate modules for the different operations |
| `output` | Artefacts generated by the run, for example a scatter plot |

Example task modules:

- `basic_stats.py` calculates some statistics.
- A binning module groups continuous values into intervals.
- A chi-square module analyses the association between categorical variables.
- A correlation coefficient module measures the relationship between variables.
- An encoding module.
- A Pearson correlation module calculates the Pearson correlation, which measures the linear relationship.

- These are examples of separate data science operations, each in its own Python file.
- The different values are calculated using these files, and the run generates artefacts that go to the output folder.
- Your own assignment will have a similar structure.

## The REST API of Prefect Cloud

Recap: a REST API lets one application ask another for information over HTTP. [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql) covers it.

- Prefect Cloud provides REST APIs, which allow external applications to interact with its entities.
- With them an application can retrieve deployment information.
- It can inspect flow runs.
- It can check the state of tasks or workflows without anyone manually opening the dashboard.

**How a call goes.**

1. An external application calls the Prefect Cloud REST API.
2. First, obtain a cloud API key, which authenticates the request.
3. Access the REST endpoint.
4. The response comes back as JSON, with deployment and run information.

```mermaid
sequenceDiagram
  participant App as External application
  participant API as Prefect Cloud REST API
  App->>API: request with API key
  API-->>App: JSON response (deployments, runs)
```

### What else the API gives

The API is used for more than showing workflow details:

- **Query deployments and runs.** Retrieve the operational information.
- **Reliability report.** Count how many workflows succeeded, how many failed and how long they took. The metrics: total number of runs, successful runs, failed runs, success rate and duration of runs.
- **Parameterised execution.** One service triggers a workflow with a specific input, for example a date range.
- **Pause and incident integration.** Stop a scheduled execution during maintenance, or collect the failed-workflow information for incident handling.

With these you need not inspect every workflow by hand.

## Code you can run, continued

### Block 4: the lab's numbers

The lab below simulates a flow with retries, delay and caching. This block reproduces the worked example and the lab's default numbers in Python, so that the page and the lab agree.

```python
SECONDS = {"load_data": 2, "clean_data": 3, "train_model": 5, "generate_report": 1}

def simulate(failing, failures, retries, delay, cached=()):
    clock = 0
    log = []
    dead = False
    for name, cost in SECONDS.items():
        if dead:
            log.append((name, "NotReached", 0))
            continue
        if name in cached:
            log.append((name, "Cached", 0))
            continue
        need = failures if name == failing else 0
        attempts = 0
        ok = False
        while attempts < retries + 1:
            attempts += 1
            clock += cost
            if attempts > need:
                ok = True
                break
            if attempts < retries + 1:
                clock += delay
        log.append((name, "Completed" if ok else "Failed", attempts))
        dead = not ok
    return clock, log

def show(title, result):
    total, log = result
    print(title, "total", total, "s")
    for row in log:
        print("   ", row)

show("default", simulate("clean_data", 2, 3, 5))
show("no retries", simulate("clean_data", 2, 0, 5))
first = simulate("clean_data", 2, 1, 5)
show("retries 1 delay 5 failures 2", first)
done = [n for n, st, _ in first[1] if st in ("Completed", "Cached")]
show("run 2 cached", simulate("clean_data", 0, 1, 5, done))
show("train fails 3, retries 3, delay 0", simulate("train_model", 3, 3, 0))
show("train fails 3, retries 3, delay 10", simulate("train_model", 3, 3, 10))
```

**Reading the output.**

- `default` prints a total of 27 s with `clean_data` taking 3 attempts, as in the worked example.
- `no retries` prints 5 s and stops with `clean_data` failed and the last two tasks `NotReached`.
- `retries 1` prints 13 s and the same stop.
- `run 2 cached` prints 9 s: `load_data` is `Cached`, and the other three run once each (3 + 5 + 1 = 9).
- With `train_model` failing 3 times and 3 retries, the total is 26 s with no delay and 56 s with a 10 s delay. The difference is 3 waits of 10 s = 30 s.

**Line by line.**

- `clock += delay` only when another attempt is still allowed. After the last allowed attempt no wait is added.
- `done` collects the tasks that finished in run 1, which is exactly what a cache would hold.

## Lab: retries, delay and caching

- Press Play to watch the clock run.
- The vertical line is the clock.
- The defaults (task `clean_data`, 2 failures, 3 retries, 5 s delay, run 1) reproduce the 27 s from the worked example.

<BitsFlowRetryLab />

**What each control does.**

- **task that fails** picks which of the four tasks raises a temporary error.
- **failed attempts before success** is how many times that task fails before it can work.
- **retries** is how many extra attempts are allowed after the first.
- **retry delay seconds** is the wait between attempts.
- **run** switches between run 1 and run 2 in which the completed tasks of run 1 are cached and the service has recovered.
- **Play, Step, Reset** move the clock.

**Try it yourself.**

1. Set **retries** to 0 with the other defaults. The clean task fails after 3 s and the flow stops at 5 s. Train and report are `NotReached`. With no retry, one temporary failure is final.
2. Set **retries** to 1. Now `clean_data` fails twice and the flow stops at 13 s, because two attempts are not enough for two failures. Switch **run** to run 2: the total is 9 s, because `load_data` is cached and only the other three tasks run once each.
3. Choose `train_model` as the failing task with 3 failures, 3 retries and delay 0: the flow completes in 26 s. Raise the delay to 10: it takes 56 s, 30 s more, all of it waiting. A long delay costs time but gives the service a chance to recover.

## Common mistakes

1. **Retrying everything.**
   - It feels safe.
   - A permanent failure such as an invalid schema fails every time, so retries only waste time. Retry temporary failures (network, unavailable service) and fix the others.
2. **Retrying a task that is not idempotent.**
   - The retry looks harmless.
   - If the task inserted 1000 records before it failed, the retry inserts them again. Make the task safe to repeat first.
3. **One big function for the whole pipeline.**
   - It is quicker to write.
   - One failed chart then forces a full re-run. Split it into small tasks.
4. **Confusing the flow with the deployment.**
   - Both seem to "be the workflow".
   - The flow is the code. The deployment is the schedule, parameters, work pool and settings. One deployment gives many flow runs.
5. **Putting the API key in the code.**
   - It makes the script work at once.
   - The key then lives in the repository history. Keep it in a secret store or an environment variable.

## Practice questions

:::note Added for this site
There was no quiz in the session. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> What is the difference between a flow and a task?</summary>

- A flow is the whole workflow, a Python function with the flow decorator.
- A task is one unit of work inside it, with its own state, retries and caching.
- A flow can hold many tasks, and it can hold other flows.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A flow is scheduled daily for 60 days. How many deployments and how many flow runs?</summary>

One deployment (one configuration) and about 60 flow runs, one per scheduled execution.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A task has `retries=3` and a delay of 5 s. The service is down for the whole run and one attempt takes 3 s. How long until the task finally fails, and how many attempts were made?</summary>

- There are 4 attempts (1 first try and 3 retries).
- Work: 4 x 3 = 12 s.
- Waiting: 3 delays of 5 s = 15 s (no wait after the last attempt).
- Total 27 s and 4 attempts.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why can a retry make a database table worse, and what fixes it?</summary>

- A retry repeats the work.
- If the first attempt inserted 1000 records before failing at the end, a plain retry inserts them again and the table has 2000.
- Make the task idempotent, for example by skipping ids that are already stored, so that repeating gives the same final result.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Feature engineering takes one hour and the data set did not change since yesterday. Which feature helps and how does it decide?</summary>

- Caching.
- A cache keyed on the task's inputs sees the same inputs and returns the stored result, saving the hour.
- If the data set changes, the inputs change, so the key changes and the step runs again.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Name the roles of a work pool and of a worker.</summary>

A work pool connects orchestration with execution infrastructure (local process, Docker, Kubernetes). A worker checks its work pool for scheduled work and starts the corresponding flow run.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> The lab shows a flow where `clean_data` fails twice and retries are 1. Run 2 then finishes in 9 s rather than 11 s. Why 9, and why not 3?</summary>

- In run 1, `load_data` completed, so its result is cached and costs nothing in run 2.
- The other three tasks have not completed, so they run: 3 + 5 + 1 = 9 s.
- It is not 3 s, because `train_model` and `generate_report` never ran in run 1 and have no cached result.
- The full flow without a cache would take 11 s.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> An application needs yesterday's success rate of a pipeline without anyone opening the dashboard. What does it need and what does it get?</summary>

- It needs an API key to authenticate, then it calls the REST endpoint for runs.
- The response is JSON with run information.
- From it the application counts total, successful and failed runs, and computes the success rate and duration.

</details>

## Go deeper

All pages were opened on 28 Nov 2026.

- Prefect documentation, flows concept page: the flow and task decorators and the run states.
- Prefect documentation, retries guide: retries, fixed and list delays, exponential backoff.
- Prefect documentation, caching guide: cache policy on inputs and expiration.
- Prefect documentation, installation page: `pip install -U prefect`, `prefect version`, `prefect server start`.
- Prefect pricing page: the Hobby plan and its limits.

## Check yourself

- I can explain what an orchestrator does in a pipeline.
- I can name flow, task, deployment, work pool, worker, state, flow run and task run, and say how they relate.
- I can say which failures to retry and which to fix, and why a task must be idempotent before it is retried.
- I can list the six steps to deploy a scheduled flow.
- I can choose between Prefect Cloud and a local server and say what the workspace ID and the API key are for.
- I can say what the REST API gives that the dashboard does not.

## Where to go next

- Next chapter: [CI/CD for data pipelines](/docs/bits/api-driven-cloud-architecture/session-5/ci-cd-for-data-pipelines), where GitHub Actions tests and deploys the code that Prefect runs.
- Related: [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth), for the reasons behind the orchestration, and the [project walkthrough](/docs/bits/api-driven-cloud-architecture/session-5/pipeline-project-and-questions) for the project structure in use.
