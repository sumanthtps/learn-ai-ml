---
id: bits-api-web1-prefect-flow
title: "Turning Tasks into a Prefect Flow: Running, Deploying and Calling Its API"
sidebar_label: "Webinar 1 · Prefect flow"
sidebar_position: 6
slug: /bits/api-driven-cloud-architecture/webinar/web1/prefect-flow
description: "How nine standalone data-science scripts become one Prefect flow, how the flow is run against a local Prefect server, how a deployment, a work pool and a schedule fit together, and how the REST helper scripts read flow and deployment details, built stage by stage and run."
tags: [bits, api, webinar]
---

> **Webinar 1, part 5 of 5** · API-driven Cloud Native Solutions webinar of 24 November 2026 (the DataOps pipeline and its Prefect orchestration).

:::note Source and status
- This chapter follows the last part of the webinar of 24 Nov 2026: the project layout, the flow design, running the flow, the deployment and the closing question.
- The code is the `04_dataops_pipeline` folder of the webinar's code package: `flows/workflow_covidex.py`, `flows/flowAPI.py`, `flows/deploymentAPI.py`, `flows/config.py` and `prefect.yaml`.
- All Python and Prefect commands were run on 1 Dec 2026 from a copy of the package, with Python 3.12.4, Prefect 3.9.5, pandas 3.1.2, scikit-learn 1.9.1, scipy 1.18.1, httpx 0.29.0 and requests 2.34.2.
- Every run used a Prefect server on this machine (port 4207, started with `prefect server start`) or the temporary server that Prefect starts by itself.
- Nothing contacted Prefect Cloud, so the account, API key and workspace steps are described, not run.
- The `.env` file in the package holds credential values. Its values are not shown anywhere on this page. Only `.env.example` is shown.
- `prefect deploy` was run against the local server only. No worker was started, so no scheduled run of that deployment was executed.
- The package's top-level `README.md` still holds merge-conflict markers (`<<<<<<<`, `=======`, `>>>>>>>`). The two halves differ, and the second half is the useful one.
- Items marked `:::note Added for this site` are additions: the retry demonstration, the Prefect-server REST calls and the practice questions.
:::

**In one line.** Wrap each analysis script as a Prefect task, list the tasks in order inside one flow, and Prefect runs them, records every run and can repeat them on a schedule.

:::tip Before you start
- You should know the nine tasks of the pipeline: [the data-science tasks, one by one](/docs/bits/api-driven-cloud-architecture/webinar/web1/dataops-tasks).
- You should know what an orchestrator is: [Prefect: orchestrating a pipeline](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration).
- You should know what a REST call is: [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql) and [the REST books API of this webinar](/docs/bits/api-driven-cloud-architecture/webinar/web1/rest-api).
- Reading time about 35 minutes. Running every block takes about 5 minutes plus the first Prefect start-up.
- After this chapter you can:
  - turn plain Python functions into a Prefect task and flow;
  - run the flow on a local Prefect server and read its runs;
  - say how a deployment, a work pool and a schedule relate;
  - call the Prefect REST API to read a flow and its runs.
:::

## In 30 seconds

- Think of nine cooks who each know one recipe step.
- Today you walk round the kitchen and tell each one, in order, to start.
- A kitchen manager does the walking for you. The manager starts the cooks in the right order, writes down who finished and when, and sends the first cook again if a pan fails.
- The manager can also start the whole routine every two minutes.
- Prefect is the manager. Your scripts are the cooks.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Task | One unit of work that Prefect tracks | `run_encoding` |
| Flow | A function that calls tasks in order | `main_flow` |
| Flow run, task run | One execution of a flow, or of a task | Today's 14:02 run |
| Prefect server | The service that stores runs and shows them in a web page | `prefect server start` |
| Deployment | A saved recipe: which flow, when, and where it runs | `covid-dataops-local` |
| Work pool | The place where deployed runs are sent for execution | `wp1` |
| Schedule | A rule that creates flow runs on its own | Every 120 seconds |
| `prefect.yaml` | The file that describes deployments, so a tool can read it | Entrypoint, pool, schedule |
| REST API | The server's web interface for programs | `GET .../flows/{id}` |

## The files that make the pipeline automatic

- The layout of the project (`tasks`, `data`, `output`, `flows`) is explained in [the data-science tasks chapter](/docs/bits/api-driven-cloud-architecture/webinar/web1/dataops-tasks). This chapter starts where that one stops: at the `flows` folder and the files beside it.
- `flows` holds the execution order, and the top-level files are the ones a scheduler or a server reads.
  - `prefect.yaml` is the deployment descriptor: the entry point, the schedule and the work pool.
  - `.prefectignore` lists what a deployment package leaves out.
  - `requirements.txt` lists the libraries to install on a local machine or a remote server.

```mermaid
flowchart LR
  F["flows/workflow_covidex.py<br/>the order of the tasks"] --> Y["prefect.yaml<br/>entry point, schedule, pool"]
  Y --> S["Prefect server<br/>reads the descriptor"]
  I[".prefectignore<br/>code only, no data or plots"] --> S
  R["requirements.txt<br/>libraries for the worker"] --> S
```

- Caption: the flow gives the order, the descriptor tells the server how and when to run it, and the other two files shape what is shipped and installed.

:::note Added for this site
- The package's `.prefectignore` lists `.git/`, `__pycache__/`, `*.pyc`, `.env`, `output/*.png` and `data/*.csv`.
  - A deployment package therefore carries code only. The data and the plots are not shipped.
- The module `README.md` names `docs/webinar_explanation.md` and a `data/generate_synthetic_data.py`. Neither path exists in the zip.
- The ASCII diagram at the end of that README describes an earlier flow that ran each script as a separate process.
  - The shipped `workflow_covidex.py` imports each script and calls its `run()` function.
:::

## Designing the flow

- The flow is written in Prefect. Prefect uses two annotations (decorators): `task` and `flow`.
- Each analysis script is imported from the `tasks` package.
- Each individual execution is named as a task.
- All the tasks are consolidated under one flow, and the flow gets a name.
- Task names and the flow name follow a naming convention. It helps later, when the API is configured, because the API looks things up by name and id.
- In the main flow, the order is written down: which task runs first, which next.
- The flow is then given the name under which it is executed.

### Worked example by hand

- Start with two tasks, A (basic stats) and B (encoding).
- Without Prefect you type `python BasicStats.py`, wait, then type `python Encoding.py`. Two commands, nothing recorded, and you must remember the order.
- With Prefect you write one function, `mini_flow`, that calls A then B.
- One call runs both, and the server records two task runs and one flow run.
- In words: a flow is the list of steps, written once, and Prefect keeps the minutes.

```mermaid
flowchart LR
  A["basic-stats<br/>retries 1"] --> B["encoding"] --> C["normalization"] --> D["binning"] --> E["chi-square-test"]
  E --> F["correlation-matrix"] --> G["pearson-correlation"] --> H["visualization"] --> I["feature-importance"]
```

- Caption: the main flow calls the nine tasks in this order, and each call is one task run.

### Stage 1: the smallest working version, with no Prefect

The first block runs two scripts one after the other as plain Python, so you can see what Prefect will later take over.

Run the blocks from the `flows` folder of the package. Each block adds the `tasks` folder to the import path.

```python
import sys

sys.path.insert(0, "../tasks")

import BasicStats
import Encoding

print(BasicStats.run()["shape"])
print(Encoding.run().shape)
```

**Reading the output**

- The two printed lines are `(1232, 8)` and `(1232, 16)`.
  - The data set has 1,232 patients and 8 columns.
  - After encoding it has 16 columns: the 8 original ones, 5 one-hot columns for `Comorbidities`, 2 binary columns and 1 label column.
- Each script also prints log lines (shape, missing values per column, data types, summary statistics). The log lines go to the error stream. They are not repeated here.
- A wrong value would be a different row count. That would mean the script read a different file.

**Line by line**

- `sys.path.insert(0, "../tasks")` lets Python import the scripts as modules without installing them.
- `BasicStats.run()` returns a dictionary, so the block indexes `["shape"]`.
- `Encoding.run()` returns a table, so the block asks for `.shape`.

### Stage 2: two decorators make a flow

One idea is added: `@task` on each function and `@flow` on the function that calls them.

```python
import sys

sys.path.insert(0, "../tasks")

from prefect import flow, task

import BasicStats
import Encoding


@task
def basic_stats():
    return BasicStats.run()


@task
def encoding():
    return Encoding.run()


@flow
def mini_flow():
    stats = basic_stats()
    encoded = encoding()
    return stats["shape"], encoded.shape


print(mini_flow())
```

**Reading the output**

- The printed result is `((1232, 8), (1232, 16))`, the same numbers as stage 1.
- Prefect adds log lines: `Beginning flow run 'topaz-doberman' for flow 'mini-flow'`, then `Task run 'basic_stats-ff1' - Finished in state Completed()`, then the same for `encoding-3fa`, then `Finished in state Completed()` for the flow run.
- The words `topaz-doberman` and the suffixes `ff1` and `3fa` are random names for this run only. Yours will differ.
- A `WARNING | EventsWorker - Still processing items` line may appear at the end. It means the events were still being sent to the server when Python exited. The run itself had completed.
- A wrong result would be a flow run in state `Failed`, with the exception printed under the task run that raised it.

**Line by line**

- `@task` turns a function into something Prefect tracks. Calling it inside a flow creates a task run.
- `@flow` marks the entry point. Calling `mini_flow()` creates a flow run and returns whatever the function returns.
- The order of the two calls inside `mini_flow` is the execution order. No other wiring is needed.

### Stage 3: names, a run logger and a retry

This stage adds three things: a stable name for each task, a logger that writes into the run, and one retry.

```python
import sys

sys.path.insert(0, "../tasks")

from prefect import flow, task, get_run_logger

import BasicStats
import Encoding


@task(name="basic-stats", retries=1, retry_delay_seconds=5)
def run_basic_stats():
    logger = get_run_logger()
    logger.info("Running BasicStats task...")
    result = BasicStats.run()
    logger.info("BasicStats complete: %s", result["shape"])
    return result


@task(name="encoding")
def run_encoding():
    logger = get_run_logger()
    result = Encoding.run()
    logger.info("Encoding complete: shape=%s", result.shape)
    return result


@flow(name="mini-covid-pipeline", log_prints=True)
def mini_flow():
    run_basic_stats()
    run_encoding()


mini_flow()
```

**Reading the output**

- The flow is now `mini-covid-pipeline` and the tasks are `basic-stats-506` and `encoding-df2`, so a name in the server's web page tells you what ran.
- The lines `BasicStats complete: (1232, 8)` and `Encoding complete: shape=(1232, 16)` are written by `logger.info`. They appear in the server's log view for that task run.
- Nothing failed, so the retry was not used.

**Line by line**

- `name="basic-stats"` replaces the function name in the server. A stable name is what an API call or a dashboard filter looks for.
- `retries=1, retry_delay_seconds=5` means: if the task raises, wait 5 seconds and run it once more.
- `get_run_logger()` returns a logger tied to the current run, so the message is stored with the run and not only printed.
- `log_prints=True` sends any `print` inside the flow to the same log.

### Stage 4: a retry, seen working

:::note Added for this site
This block is not in the package. It shows what the `retries` setting of stage 3 does, because the pipeline never fails on its own.
:::

A task that fails twice and then succeeds shows the retry rule with real log lines.

```python
from prefect import flow, task

calls = {"n": 0}


@task(name="flaky-load", retries=2, retry_delay_seconds=1)
def flaky_load():
    calls["n"] += 1
    if calls["n"] < 3:
        raise ConnectionError(f"attempt {calls['n']} failed")
    return "loaded on attempt 3"


@flow(name="retry-demo")
def retry_demo():
    return flaky_load()


print(retry_demo())
print("calls:", calls["n"])
```

**Reading the output**

- Two log lines say `Task run failed with exception: ConnectionError('attempt 1 failed') - Retry 1/2 will start 1 second(s) from now`, and the same for attempt 2.
- The task then finishes in state `Completed()`, and the flow prints `loaded on attempt 3` and `calls: 3`.
- The arithmetic: `retries=2` allows 1 first try plus 2 retries, which is at most 3 attempts. Two waits of 1 second add 2 seconds. The log timestamps run from 00:23:43.977 to 00:23:45.987, which is 2.01 seconds.
- Failure case: with `retries=1` the third attempt would never happen, and the flow run would end in `Failed`.

**Line by line**

- `calls` is a dictionary outside the task so the count survives each retry.
- The exception is raised on the first two calls and not the third.
- The final `print` shows that the flow's return value is what the task returned on its last attempt.

### Stage 5: the whole pipeline, equal to the package's flow

The last stage lists all nine tasks in order. This block is the package's `workflow_covidex.py` with its long docstrings removed. It is the same code in behaviour: nine wrappers and one flow.

```python
import sys

sys.path.insert(0, "../tasks")

from prefect import flow, task, get_run_logger

import BasicStats
import Encoding
import Normalization
import Binning
import ChiSquareCovidExample
import CorrelationCoefficient
import PearsonCorrelation
import Visualization
import FeatureImportanceMLAlgorithms


@task(name="basic-stats", retries=1, retry_delay_seconds=5)
def run_basic_stats():
    logger = get_run_logger()
    result = BasicStats.run()
    logger.info("BasicStats complete: %s", result["shape"])
    return result


@task(name="encoding")
def run_encoding():
    logger = get_run_logger()
    result = Encoding.run()
    logger.info("Encoding complete: shape=%s", result.shape)
    return result


@task(name="normalization")
def run_normalization():
    logger = get_run_logger()
    result = Normalization.run()
    logger.info("Normalization complete: shape=%s", result.shape)
    return result


@task(name="binning")
def run_binning():
    logger = get_run_logger()
    result = Binning.run()
    logger.info("Binning complete: shape=%s", result.shape)
    return result


@task(name="chi-square-test")
def run_chi_square():
    logger = get_run_logger()
    result = ChiSquareCovidExample.run()
    logger.info("Chi-square complete: %s", result["conclusion"])
    return result


@task(name="correlation-matrix")
def run_correlation():
    logger = get_run_logger()
    result = CorrelationCoefficient.run()
    logger.info("Correlation matrix complete")
    return result


@task(name="pearson-correlation")
def run_pearson():
    logger = get_run_logger()
    result = PearsonCorrelation.run()
    logger.info("Pearson r=%.4f (%s)", result["r"], result["interpretation"])
    return result


@task(name="visualization")
def run_visualization():
    logger = get_run_logger()
    result = Visualization.run()
    logger.info("Visualization complete")
    return result


@task(name="feature-importance")
def run_feature_importance():
    logger = get_run_logger()
    result = FeatureImportanceMLAlgorithms.run()
    logger.info(
        "Top features: DT=%s, RF=%s",
        result["decision_tree_top_feature"],
        result["random_forest_top_feature"],
    )
    return result


@flow(name="covid-dataops-pipeline", log_prints=True)
def main_flow():
    run_basic_stats()
    run_encoding()
    run_normalization()
    run_binning()
    run_chi_square()
    run_correlation()
    run_pearson()
    run_visualization()
    run_feature_importance()


if __name__ == "__main__":
    main_flow()
```

**Reading the output**

- The task logs, in order, were:
  - `BasicStats complete: (1232, 8)`
  - `Encoding complete: shape=(1232, 16)`
  - `Normalization complete: shape=(1232, 9)`
  - `Binning complete: shape=(1232, 10)`
  - `Chi-square complete: Gender and Covid_Severity appear independent (fail to reject H0)`
  - `Correlation matrix complete`
  - `Pearson r=0.2267 (weak positive)`
  - `Visualization complete`
  - `Top features: DT=Covid_Severity, RF=Covid_Severity`
- Each task reloads the CSV itself, so each table starts from the raw 8 columns and is not built on the previous one.
  - Encoding returns 8 + 8 new columns = 16.
  - Normalisation returns 8 + 1 (`Age_normalized`) = 9.
  - Binning returns 8 + 2 (a distance bin and a frequency bin) = 10.
- On a flow run of the package's own file against the local server, the run took 0.86 seconds in total, and all nine task runs ended `Completed`.
- The Pearson value 0.2267 is the figure the Pearson task computes for age against days of stay.
- The first run in a fresh process took longer, 38.6 seconds in one run, because Prefect starts a temporary server and imports its libraries. Later runs against a running server did not.

**Line by line**

- Each wrapper has the same three steps: get a logger, call the script's `run()`, log a one-line result.
- The wrapper returns the result so a later task could use it. In this flow no task passes anything to the next one. The order alone is the dependency.
- `retries=1` appears only on `basic-stats`, the task that reads the file, because that is the one that might fail for a temporary reason.
- Statements that were removed from the package file: the module docstring, the task docstrings and one note about an older `wait_for` argument. They explain; they do not run.

:::note Correction
- An earlier version of the flow passed a `wait_for` argument to a helper that did not accept it, and it crashed.
- Tasks called one after another inside a flow already run in that order, so no `wait_for` is needed. The shipped file has none.
:::

## Running the flow with a Prefect server

- The flow needs the orchestration side to be running: a Prefect server.
- The server is started in one terminal window.
- The environment variables are set in a second window.
- With Prefect Cloud, you sign in and use keys.
  - You create a new account in Prefect and fetch the integration keys from the Prefect platform.
  - The steps to generate these keys are in the lab document that comes with the course repository.
- On a machine that is not logged in to a Prefect account, run locally.
  - Prefect is installed in the Python virtual environment, so the API address is set to the local host.

### The steps

1. Open terminal 1 and start the server.

```text
prefect server start --port 4207
```

   - You should see a line `Check out the dashboard at http://127.0.0.1:4207`.
   - If the port is busy, choose another and use it in step 2.
2. Open terminal 2, activate the same virtual environment and point Prefect at the server.

```text
export PREFECT_API_URL=http://127.0.0.1:4207/api
```

   - Without this, Prefect starts a temporary server for each run and forgets it afterwards.
3. Run the flow once from the `flows` folder.

```text
cd flows
python -c "from workflow_covidex import main_flow; main_flow()"
```

   - You should see `Beginning flow run`, one `Finished in state Completed()` per task and a `View at http://127.0.0.1:4207/runs/flow-run/...` line.
4. Open that address in a browser. You should see the flow run, its nine task runs and their logs.
5. If nothing appears in the page, check that step 2 ran in the same terminal as step 3.

```mermaid
sequenceDiagram
  participant T1 as Terminal 1
  participant S as Prefect server
  participant T2 as Terminal 2
  participant F as main_flow
  T1->>S: 1 prefect server start
  T2->>T2: 2 set PREFECT_API_URL
  T2->>F: 3 run main_flow
  F->>S: report each task state and log
  S-->>T2: 4 run address to open
```

- Caption: the numbers match the four steps above, and the flow reports every state to the server.

## Deployments, work pools and schedules

- A flow can run by hand, as in the last section. To run it on a schedule it must be deployed.
- The Prefect server holds the following:
  - a workspace;
  - under it, a deployment;
  - a work pool, inside which schedulers are executing;
  - and the flow, with a flow id generated for each flow, so that it can be executed.
- Creating a deployment file and running it makes the flow appear in the server.
- In the server's web page, the deployments list shows a work pool (named `COVID Data Ops Local` on the demonstration server), with the flow ids under it.
  - One scheduler is running, and its run is executing.
  - The earlier trial runs show as completed, with the time each took to execute.

:::note Correction
- The relation, checked against the server's API:
  - A flow is defined once and has one id.
  - A deployment points at one flow, and carries a schedule and an optional work pool.
  - Each time the schedule fires, the server creates a flow run that belongs to the deployment.
  - A work pool is the place where those runs are sent for execution.
- In the package, the name `covid-dataops-local` is a deployment name. It is chosen by `serve` in `workflow_covidex.py`, and the server showed no work pool for it.
- The pool in `prefect.yaml` is named `wp1`.
- A pool name that you see in a web page may therefore differ from the names in the files.
:::

```mermaid
flowchart LR
  FL["Flow<br/>covid-dataops-pipeline<br/>one flow id"] --> DP["Deployment<br/>schedule every 120 s"]
  DP --> RUN["Flow runs<br/>one per schedule tick"]
  DP --> WP["Work pool<br/>wp1"]
  WP --> RUN
  RUN --> TR["Task runs<br/>nine per flow run"]
```

- Caption: one flow has one id, a deployment adds a schedule and a pool, and each tick makes one flow run of nine task runs.

### Worked example by hand: the schedule

- The schedule is an interval of 120 seconds.
- In one hour there are 3600 / 120 = 30 ticks, so 30 flow runs.
- In one day there are 30 x 24 = 720 flow runs.
- One run took 0.86 seconds, so the pipeline is busy for 0.86 / 120 = 0.7 per cent of the time and idle the rest.
- In words: a two-minute interval leaves a long gap between runs, so runs will not overlap while a run takes under a second.
- If a run ever took longer than 120 seconds, the next tick would start while the last was still running. Choose the interval above the longest run time.

### Two ways to create a deployment

1. `serve`: the flow file serves itself.
2. `prefect deploy`: `prefect.yaml` describes the deployment.

#### Way 1: `serve` inside the flow file

- The last lines of `workflow_covidex.py` serve the flow every 120 seconds.

```python
if __name__ == "__main__":
    main_flow.serve(name="covid-dataops-local", interval=120)
```

- The command is run from the `flows` folder with `PREFECT_API_URL` set, and it keeps running.

```text
python workflow_covidex.py
```

- Output, after stopping it with a termination signal after 30 seconds:

```text
Your flow 'covid-dataops-pipeline' is being served and polling for scheduled runs!

To trigger a run for this flow, use the following command:

        $ prefect deployment run 'covid-dataops-pipeline/covid-dataops-local'

You can also run your flow via the Prefect UI: http://127.0.0.1:4207/deployments/deployment/acac9642-...
```

**Reading the output**

- The process stays alive and waits. It is the process that runs the flow when the schedule fires, so closing it stops the runs.
- On shutdown Prefect printed `Pausing all deployments...`, and the deployment was left paused. The server showed `paused: True` afterwards.
- The server listed one deployment named `covid-dataops-local`, entrypoint `workflow_covidex.py:main_flow`, one schedule with interval 120.0, no work pool and no tags.

#### Way 2: `prefect.yaml` and `prefect deploy`

- The next block reads `prefect.yaml` and prints the parts that matter. It needs PyYAML, which Prefect installs.

```python
import yaml

with open("prefect.yaml") as handle:
    config = yaml.safe_load(handle)

deployment = config["deployments"][0]
print(config["name"], config["prefect-version"], list(config))
print(deployment["name"], deployment["entrypoint"], deployment["work_pool"]["name"])
print(deployment["schedules"], deployment["tags"])
print(list(config["pull"][0]))
```

**Reading the output**

- The first line is `flows 2.20.3 ['name', 'prefect-version', 'build', 'push', 'pull', 'deployments']`: the file has a project name, a version, build and push steps (both empty), a pull step and the deployments.
- The second line is `default flows/workflow_covidex.py:main_flow wp1`: deployment `default`, the flow found at that file and function, sent to work pool `wp1`.
- The third line is `[{'interval': 120.0, 'timezone': 'UTC', 'active': True}] ['covid-datascience']`: the same 120-second schedule and one tag.
- The last line is `['prefect.deployments.steps.git_clone']`. It is the pull step: before a run, a worker fetches the code from a repository.

**Line by line**

- `list(config)` shows the top-level keys, so you can see the shape before reading any value.
- `yaml.safe_load` reads data only and never runs anything.
- The pull step in the package names a placeholder repository address, not a real one. A worker would fail to fetch the code until a real repository is entered. No worker was started here.
- The file says `prefect-version: 2.20.3`, and the module's requirements pin `prefect[client]==3.1.10`. The runs in this chapter used 3.9.5. The deployment was created without complaint.

Create the pool and the deployment on the local server. The work pool must exist before `prefect deploy` names it.

```text
prefect work-pool create wp1 --type process
cd 04_dataops_pipeline
prefect deploy --name default --no-prompt
```

- The output ended with `Deployment 'covid-dataops-pipeline/default' successfully created with id '4236a52b-...'`, then the line `start a worker in a separate terminal that pulls work from the 'wp1' work pool`.
- The server listed two deployments: `covid-dataops-local` (from `serve`) and `default` (from `prefect.yaml`). The second showed entrypoint `flows/workflow_covidex.py:main_flow`, pool `wp1`, tag `covid-datascience`, interval 120.0 and `paused: False`.
- The work pool showed status `Not ready` until a worker connects. A worker was not started, because its pull step would try to clone the placeholder repository.
- The server nevertheless created scheduled flow runs for `default`. A query for the five latest runs of the flow returned five runs, all in state `Scheduled`, all belonging to a deployment.
- So the scheduler creates the runs. A worker is what would pick them up and execute them.

```mermaid
sequenceDiagram
  participant Y as prefect.yaml
  participant CLI as prefect deploy
  participant S as Prefect server
  participant W as Worker
  CLI->>Y: 1 read the deployment
  CLI->>S: 2 save deployment and schedule
  S->>S: 3 create Scheduled flow runs
  W->>S: 4 poll work pool wp1
  S-->>W: 5 hand over a due run
  W->>S: 6 report states and logs
```

- Caption: the numbers 1 to 6 are the order of events, and steps 4 to 6 happen only when a worker is running.

## Reading the server through its REST API

**A reader would ask: how do I make an API package out of the whole project, or deploy it as a package?**

- The API side is an interaction with Prefect. It is an API interaction only, not a new package of the project.
- In the package, that interaction is the two helper scripts in `flows`: `flowAPI.py` and `deploymentAPI.py`.
  - They read a flow, its recent runs and a deployment through Prefect's REST API.
  - They are for checking the pipeline from outside the web page, for example from a status script.

### The credentials file, shown safely

- All the credentials come from environment variables, read by `config.py` through python-dotenv. Nothing is written in the source.
- The names are in `.env.example`. The values below are the placeholders from that file.

```text
PREFECT_API_KEY=pnu_your_api_key_here
PREFECT_ACCOUNT_ID=your-account-id
PREFECT_WORKSPACE_ID=your-workspace-id
PREFECT_DEPLOYMENT_ID=your-deployment-id
PREFECT_FLOW_ID=your-flow-id
```

- The real `.env` stays out of source control and out of a deployment package, because `.gitignore` and `.prefectignore` both list it.
- If a key was ever committed, revoke it in the Prefect Cloud page and make a new one.

### How a call is built

1. Join the base address, the account id and the workspace id: `https://api.prefect.cloud/api/accounts/{account}/workspaces/{workspace}`.
2. Add the path: `/flows/{flow_id}` to read one flow, or `/deployments/{deployment_id}` to read one deployment.
3. Send the header `Authorization: Bearer <key>` and the header `Content-Type: application/json`.
4. Read the JSON that comes back.

```mermaid
sequenceDiagram
  participant H as flowAPI.py
  participant C as config.py
  participant P as Prefect API
  H->>C: 1 read key, account, workspace
  C-->>H: 2 base address and headers
  H->>P: 3 GET flows and the flow id
  P-->>H: 4 JSON with id, name, tags, created
```

- Caption: the numbers match the four steps above, and the helper only builds the address and sends the request.

### Running the helpers against the local server

The helpers point at the cloud address. To test their code without an account, the next block replaces only the base address with the local server's address. The key, account and workspace values here are fake and the local server ignores them.

```python
import os
import sys
import httpx

LOCAL = "http://127.0.0.1:4207/api"
os.environ.update(
    PREFECT_API_KEY="local-demo-key",
    PREFECT_ACCOUNT_ID="acc",
    PREFECT_WORKSPACE_ID="ws",
)
sys.path.insert(0, ".")

from config import Settings, settings

print("cloud url :", settings.workspace_base_url)
print("auth keys :", sorted(settings.auth_headers))

Settings.workspace_base_url = property(lambda self: LOCAL)
flow = httpx.post(LOCAL + "/flows/filter", json={}).json()[0]
deployment = httpx.post(LOCAL + "/deployments/filter", json={}).json()[0]
settings.PREFECT_FLOW_ID = flow["id"]
settings.PREFECT_DEPLOYMENT_ID = deployment["id"]

import flowAPI
import deploymentAPI

print("flow keys :", sorted(flowAPI.get_flow()))
found = deploymentAPI.get_deployment()
print("deployment:", found["name"], found.get("schedule"), len(found["schedules"]))
try:
    flowAPI.list_recent_flow_runs()
except Exception as error:
    print("runs call :", type(error).__name__, str(error)[:90])
```

Run it from the `flows` folder, after the server holds a flow and a deployment from the earlier sections.

**Reading the output**

- `cloud url : https://api.prefect.cloud/api/accounts/acc/workspaces/ws` shows how the address is built from the account and workspace values.
- `auth keys : ['Authorization', 'Content-Type']` shows the two headers.
- `flow keys : ['created', 'id', 'labels', 'name', 'tags', 'updated']` is what a flow record holds.
- `deployment: covid-dataops-local None 1` prints the name, then `None` for the field `schedule`, then 1 for the length of the list `schedules`.
- `runs call : HTTPError 422 Client Error: Unprocessable Entity ...` is the failure described below.

**Line by line**

- `Settings.workspace_base_url = property(...)` swaps one property on the class so the helpers call the local server. Nothing in `flowAPI.py` is edited.
- `settings.PREFECT_FLOW_ID = flow["id"]` fills the id the helpers would otherwise read from `.env`.
- The `try` block catches the error of the last call so the script can report it and finish.

:::note Correction
- On Prefect 3.9.5, the helper `list_recent_flow_runs` is rejected by the server with status 422.
  - Its request body filters with `{"flow_runs": {"flow_id": {"any_": [...]}}}`. The server answers that the field `flow_id` is not permitted inside `flow_runs`.
  - The body that works filters the flows instead: `{"flows": {"id": {"any_": [...]}}, "sort": "START_TIME_DESC", "limit": 5}`.
- This was tested against a local server only, not against Prefect Cloud.
- The `get_flow` and `get_deployment` helpers worked as written.
- The deployment helper logs the field `schedule`, which printed `None`. On this version the deployment's schedules are in the list `schedules`.
:::

The block below sends the working body, and also asks for completed runs only. This is the form to use.

:::note Added for this site
This block is not in the package. It uses the local server's address for the same calls the helper makes.
:::

```python
import httpx

API = "http://127.0.0.1:4207/api"

flow = httpx.post(f"{API}/flows/filter", json={}).json()[0]
body = {"flows": {"id": {"any_": [flow["id"]]}}, "sort": "START_TIME_DESC", "limit": 5}
runs = httpx.post(f"{API}/flow_runs/filter", json=body).json()
for run in runs:
    print(run["state_name"].ljust(10), run["deployment_id"] is not None)

done = {"flows": body["flows"], "flow_runs": {"state": {"type": {"any_": ["COMPLETED"]}}}, "limit": 1}
run = httpx.post(f"{API}/flow_runs/filter", json=done).json()[0]
print(flow["name"], "|", run["state_name"], "| total run time", round(run["total_run_time"], 2), "s")

body = {"flow_runs": {"id": {"any_": [run["id"]]}}, "sort": "EXPECTED_START_TIME_ASC"}
for task_run in httpx.post(f"{API}/task_runs/filter", json=body).json():
    print(task_run["name"].rsplit("-", 1)[0].ljust(20), task_run["state_name"])
```

**Reading the output**

- Five lines read `Scheduled  True`. The five newest runs of the flow were scheduled runs that had not started, and all belonged to a deployment.
- The next line was `covid-dataops-pipeline | Completed | total run time 0.86 s`. The first filter sorted by start time put runs that had not started first, so a second filter asks only for completed runs.
- Then nine lines, from `basic-stats` to `feature-importance`, each `Completed`, in the order of the flow.
- A wrong value would be a task in `Failed` or `Crashed`. The log of that task run in the web page names the exception.

**Line by line**

- `.ljust(10)` pads the text so the columns line up.
- `rsplit("-", 1)[0]` removes the random suffix Prefect adds to a task run name, such as `-0e8`.
- The two filters, flows and flow runs, are combined in one body, and the server returns only runs that match both.

:::warning What was not run
- No call reached Prefect Cloud, so the cloud address, the real key and the workspace id were not exercised.
- No worker executed a deployed run.
- The steps to create a Prefect account and its keys are described, not verified. They were not followed.
:::

## Common mistakes

- Mistake: calling every analysis script by hand "because it works".
  - Why it feels right: each script runs alone.
  - Do instead: put the order in one flow so a run is recorded and repeatable.
- Mistake: forgetting to set the server address in the second terminal.
  - Why it feels right: the flow still runs.
  - Do instead: set `PREFECT_API_URL` first. Otherwise Prefect starts a temporary server and the run vanishes from your web page.
- Mistake: putting the API key in the source file.
  - Why it feels right: it gets the helper working quickly.
  - Do instead: read it from the environment, keep `.env` out of source control and revoke any key that was committed.
- Mistake: setting the schedule shorter than a run takes.
  - Why it feels right: "more often is fresher".
  - Do instead: set the interval above the longest run time.
- Mistake: expecting a deployment to run without a worker.
  - Why it feels right: the schedule created runs.
  - Do instead: remember that `Scheduled` is not `Running`. A `serve` process or a worker must be alive to execute the run.

## Practice questions

:::note Added for this site
The webinar had no quiz. These questions were written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Which two decorators turn plain functions into a pipeline, and what does each mark?</summary>

- `@task` marks one unit of work that Prefect tracks.
- `@flow` marks the function that calls tasks in order.
- Calling the flow creates a flow run, and each task call inside it creates a task run.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is the difference between running the flow with and without `PREFECT_API_URL` set?</summary>

- With it set, the flow reports to the server you started, and the run stays in its web page.
- Without it, Prefect starts a temporary server for that process, and the history is lost when the process ends.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A task has <code>retries=3</code> and <code>retry_delay_seconds=10</code>. It always fails. How many attempts happen, and how long is spent waiting?</summary>

- One first attempt plus 3 retries gives 4 attempts.
- There are 3 waits of 10 seconds, so 30 seconds of waiting.
- The flow run ends in `Failed` after the fourth failure.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A deployment runs every 120 seconds and one run takes 45 seconds. How many runs a day, and what share of the time is the pipeline busy?</summary>

- 86,400 seconds in a day divided by 120 gives 720 runs.
- 45 divided by 120 is 0.375, so busy 37.5 per cent of the time.
- The runs do not overlap, because 45 is below 120.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> The server shows scheduled runs but none starts. Name two possible causes.</summary>

- No worker is polling the work pool, or no `serve` process is running.
- The deployment is paused.
- The work pool name in the deployment does not match a pool that has a worker.
- The scheduler's job is to create runs. Another process must execute them.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Why does `config.py` read the key from the environment and not from a constant?</summary>

- A constant in the source goes into every copy of the code, including copies shared with others.
- An environment variable stays on the machine that needs it.
- The package's own notes say an earlier version had a key in the source and that such a key must be revoked.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> A <code>POST</code> to <code>/flow_runs/filter</code> returns 422. What do you check first, and how does this chapter's example fix it?</summary>

- Read the response body. The server names the field it does not accept.
- Here the field `flow_id` was not allowed inside `flow_runs`.
- Move the id filter to `flows` with the key `id`, as in the working body of this chapter.
- Filters change between versions, so test the body against the version you run.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> The package's `.prefectignore` lists <code>data/*.csv</code>. What problem could that cause, and what would you do?</summary>

- A deployed copy of the project would not contain the data file the tasks read, so a task would fail to load the CSV.
- The data could be fetched at run time, generated by `generate_synthetic_data.py`, or read from storage the worker can reach.
- Keeping data out of the package keeps it small, and it avoids shipping data that should not be copied.

</details>

## Go deeper

- The code package of the webinar: `04_dataops_pipeline/flows/workflow_covidex.py`, `flowAPI.py`, `deploymentAPI.py`, `config.py` and `prefect.yaml`, read on 1 Dec 2026.
- The installed command line, checked on 1 Dec 2026 with Prefect 3.9.5: `prefect server start`, `prefect work-pool create`, `prefect deploy`.
- The class chapter on [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration) for the concepts, retries and caching.
- No web page was opened for this chapter.

## Check yourself

- I can wrap a script as a Prefect task and list tasks in a flow in order.
- I can start a local Prefect server and point a run at it.
- I can explain why a retry count of 2 means at most three attempts.
- I can say what a deployment, a work pool and a schedule each add to a flow.
- I can create a deployment with `serve` and with `prefect.yaml`.
- I can read a flow and its runs through the REST API, and spot a rejected filter body.
- I can keep an API key out of source code.

## Where to go next

- Back to the tasks this flow wraps: [the data-science tasks, one by one](/docs/bits/api-driven-cloud-architecture/webinar/web1/dataops-tasks).
- Start of this webinar: [project set-up and the REST API](/docs/bits/api-driven-cloud-architecture/webinar/web1/rest-api).
- The one-page summary of the whole webinar: [cheat sheet](/docs/bits/api-driven-cloud-architecture/webinar/web1/cheatsheet).
- The class view of the same ideas: [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth) and [the pipeline project](/docs/bits/api-driven-cloud-architecture/session-5/pipeline-project-and-questions).
- The list of webinars: [Webinars overview](/docs/bits/api-driven-cloud-architecture/webinar/overview).
