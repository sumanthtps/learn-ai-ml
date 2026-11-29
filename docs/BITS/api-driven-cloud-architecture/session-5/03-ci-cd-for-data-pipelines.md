---
id: bits-api-s5-ci-cd
title: "CI/CD for Data Pipelines with GitHub Actions"
sidebar_label: "3 · CI/CD for data pipelines"
sidebar_position: 3
slug: /bits/api-driven-cloud-architecture/session-5/ci-cd-for-data-pipelines
description: "How a GitHub Actions workflow lints, tests, validates, scans, builds, deploys and promotes a data pipeline, with secrets, least privilege and pinned actions, and a lab where you inject a fault and watch the gate stop it."
tags: [bits, api]
---

import BitsCiGateLab from '@site/src/components/viz/BitsCiGateLab';

> **Source:** BITS S1-26_AIMLCZG549, class of 28 Nov 2026

:::note Source and status
This chapter follows the class meeting of 28 November 2026, the part on CI/CD for a data pipeline with GitHub Actions. No slides cover this part. The workflow file, the stages and the repository layout are as taught. The Python demos stand in for GitHub Actions and Prefect: they imitate the behaviour offline and are not the real services. The GitHub Actions key names and the security advice were checked against GitHub's documentation on 28 November 2026. The workflow was not run on a real GitHub account, and no Prefect account was used.
:::

**In one line.** A GitHub Actions workflow turns "I pushed my code" into a fixed series of automatic checks and steps, so a broken change is stopped early and only a validated one reaches production.

:::tip Before you start
- You should know what CI and CD are: [DevOps and CI/CD](/docs/bits/api-driven-cloud-architecture/session-3/devops-and-ci-cd).
- You should know what a data pipeline is and why data needs its own checks: [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth).
- You should know that Prefect runs the flows: [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration).
- Reading time about 30 minutes, plus 10 minutes for the demos and the lab.
- After this chapter you can read a workflow file line by line, list the stages a production data pipeline passes through, tell a unit test from a contract test and an integration test, and explain secrets, least privilege and pinning.
:::

## In 30 seconds

- Think of a school exam paper that must pass four checks before it is printed: spelling, answer key, format and a scan for copied questions.
- Whoever fails a check sends it back at once, and nobody prints a bad paper.
- A GitHub Actions workflow is that checklist, written in a file and run by a machine every time someone proposes a change.
- The data pipeline is the exam paper: if the checks pass, a robot prints it (deploys it); if one fails, the paper goes back to its author in minutes.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| GitHub Actions | The CI/CD system built into GitHub repositories | A push starts a build |
| Workflow | One automation, written as a YAML file in the repository | `main.yaml` |
| Event / trigger | What starts a workflow | A push to `main` |
| Job | A group of steps that runs on one machine | `run-prefect-workflow` |
| Runner | The machine, a virtual machine (VM), that runs a job | An Ubuntu machine GitHub provides |
| Action | A reusable automation component made by someone else | `actions/checkout` |
| Pinning | Naming the exact version or revision of a dependency | `@v2` instead of "latest" |
| Secret | A stored credential that is not written in the file | `PREFECT_API_KEY` |
| Contract test | A test that the data matches the agreed schema | `product_id` must exist |
| Quality gate | A check that must pass before the change moves on | Unit tests pass |

## The big picture

This diagram was drawn for this site. It shows the path of a change through the stages taught below.

```mermaid
flowchart LR
  PR["Pull request<br/>lint, unit tests,<br/>schema validation,<br/>dependency scan"] --> M["Merge<br/>build artifact"]
  M --> CD["Delivery<br/>integration tests,<br/>deploy"]
  CD --> S["Smoke run"]
  S --> O["Observability"]
  O --> P["Promote to<br/>production"]
```

## The idea in plain words

- A data pipeline must be reliable, and that comes from automated testing.
- It must also be secure, and that comes from controlled access.
- Both are easier when the checks are automatic and run on every change.
- The rest of the chapter follows the order of the class: the workflow file, what GitHub Actions is, the stages of a production pipeline, the tests, secrets and permissions, the repository layout, and what a runner is.

## Worked example, step by step

A developer changes the revenue calculation and opens a pull request. Use these toy times in minutes: lint 1, unit tests 3, schema validation 2, dependency scan 2, merge and build 4, integration tests 6, deploy to staging 3, smoke run 2, observability check 5, promote 1.

1. Add them all: 1 + 3 + 2 + 2 + 4 + 6 + 3 + 2 + 5 + 1 = 29 minutes for a clean change.
2. The change has a logic bug (a negative price is not made positive). Lint passes in 1 minute. Unit tests fail after 3 more. Total waiting: 1 + 3 = 4 minutes.
3. Suppose nothing caught the bug until the observability check after deployment. The pipeline would have used 1 + 3 + 2 + 2 + 4 + 6 + 3 + 2 + 5 = 28 minutes, and a bad build would have been on staging.
4. In words: the earlier a check catches a fault, the less time and damage it costs. The code and the lab below reproduce 4, 28 and 29.

## A workflow file for a Prefect deployment

- A YAML file is a human-readable format used for configuration files. This one is called `main.yaml`.
- `name` is the workflow name that GitHub Actions displays.
- `on` names the events that trigger the run.
  - On a push to the `main` branch, the workflow runs.
  - On a pull request that targets `main`, the workflow also runs.
- `jobs` defines the jobs that belong to the workflow.
  - The job has an identifier. Here it is `run-prefect-workflow`.
  - `runs-on: ubuntu-latest` requests an Ubuntu execution environment.
- `steps` is the sequence of operations inside the job.
  1. Check out the repository, so that the runner can access the source code.
  2. Configure the Python environment, with Python 3.10.
  3. Install the packages the project needs with `pip install -r requirements.txt`.
  4. Set the environment. `${{ secrets.PREFECT_API_KEY }}` retrieves a GitHub secret, so the API key is not hard coded in the workflow.
  5. Log in to the Prefect Cloud workspace with that API key, which authenticates the job.
  6. Run `prefect deployment run`, which requests the execution of the named deployment.

```yaml
name: Run Prefect workflow

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  run-prefect-workflow:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - uses: actions/setup-python@v2
        with:
          python-version: "3.10"
      - run: pip install -r requirements.txt
      - run: prefect cloud login --key "$PREFECT_API_KEY" --workspace "my-account/my-workspace"
        env:
          PREFECT_API_KEY: ${{ secrets.PREFECT_API_KEY }}
      - run: prefect deployment run "sales-flow/nightly"
        env:
          PREFECT_API_KEY: ${{ secrets.PREFECT_API_KEY }}
```

:::note Correction
The class file keeps the Prefect login and the deployment run inside one environment block. Here the key is repeated in the `env` of each step that needs it, because an `env` block applies to its own step. The names `my-account/my-workspace` and `sales-flow/nightly` are placeholders. The login form with `--key` and `--workspace` is the documented non-interactive form (Prefect documentation, opened 28 November 2026).
:::

:::warning Not confirmed
The syntax of `prefect deployment run` was not on the Prefect page opened for this chapter, so the command is shown as named in the class and was not run. The `@v2` versions of the two actions are as in the class file and are old; see the pinning section below.
:::

- The overall flow, in order:
  1. A developer pushes code to GitHub.
  2. GitHub Actions triggers the workflow.
  3. The Ubuntu runner starts.
  4. The repository is checked out.
  5. Python and the other dependencies are installed.
  6. The job authenticates to Prefect Cloud and triggers the deployment.
  7. Finally, you monitor the flow runs and task runs in Prefect.
- That is the complete workflow in one YAML file.

## What GitHub Actions is, and why it is used

- GitHub Actions is a CI/CD system integrated with GitHub. The class had already used it in this way.
- It can automate software development activities directly from the repository. On a push it can:
  - build the application,
  - run tests,
  - scan the dependencies,
  - package the application,
  - and deploy it.
- The complete workflow is taken care of by GitHub Actions.
- Why use it:
  - It is integrated with the GitHub repository.
  - It responds to Git repository events.
  - Its workflow definitions are stored as YAML files, so the whole automation process is version controlled in GitHub.
- GitHub Actions handles development and release automation.

## The stages of a production data pipeline

- A production data pipeline needs several validation stages.
- **On pull request** (this is the CI part). When a developer modifies pipeline code, they create a branch and open a pull request (PR). GitHub Actions then runs these checks automatically:
  1. **Lint**. Linting analyses the source code for programming errors, formatting issues and coding violations, without running the whole application. Linters include Flake8 and Pylint (Pylint is commonly used).
  2. **Unit tests**. They verify individual functions or components, for example calculations, and whether the business rules work.
  3. **Schema validation**. A schema defines the expected structure of the data set. The checks include constraints such as not null, a primary key that must be unique, non-negative values and values that must be positive.
  4. **Dependency scan**.
- What the dependency scan does:
  - A data pipeline uses Pandas, NumPy and, in data science and machine learning, scikit-learn.
  - Some library versions have known security vulnerabilities.
  - The scan identifies such vulnerable packages and versions, and it keeps known vulnerabilities from entering production.
  - Dependabot is a tool for this kind of check.
- Linting is code quality. Unit testing and schema validation check function and data. All of them are part of CI.
- **On merge** the code merges into the main branch, and the build produces a versioned artifact or container image.
  - Artifacts include Python packages, Docker images, executable files and machine learning models.
- **Before deployment**, run integration tests.
  - They check that different components work correctly together.
  - Functions may pass their own unit tests and still fail together, because of an incompatible format or incorrect data.
- **Deploy** once the integration tests pass. Prefect is used as the workflow orchestration tool for the deployment.
- **After deployment**, run a smoke run: a quick execution to verify that the functionality works in the environment.
- Then **observability**: verify logs and metrics to see whether the complete workflow works.
- **Promote** only when the code, the data contracts and the operations checks pass.
  - Promotion moves a validated artifact or workflow into a higher environment: tested in staging, the same artifact then moves to production.
  - The gates are code quality gates, data contracts and operational quality gates. All must pass before production.
- The CD half: continuous delivery and deployment, with integration tests again, a deployment update, smoke tests, then observability. In the data pipeline, the collected and cleaned data, once transformed, ends up on a dashboard.

:::note Correction
"Flake it" in the speech recognition is the Flake8 linter. The name of the second dependency scanning tool is not recoverable from the recording, so only Dependabot is named.
:::

### Do I have to do all this by hand once?

- Yes. These things need to be done practically, at least the first time. Separate hands-on sessions cover it.

## Code you can run: triggers, steps and a throw-away runner

- Every block runs offline with Python 3, and pandas for the data blocks.
- They imitate GitHub Actions; they are not GitHub.
- First we check which events start the workflow, then run the steps in order inside a temporary workspace that disappears afterwards.

```python
import os
import shutil
import tempfile

WORKFLOW_ON = {"push": ["main"], "pull_request": ["main"]}
SECRETS = {"PREFECT_API_KEY": "pnu_demo_value_123"}


def triggers(event, branch):
    return branch in WORKFLOW_ON.get(event, [])


events = [("push", "main"), ("push", "feature/x"), ("pull_request", "main"), ("pull_request", "dev")]
for event, branch in events:
    print(f"{event:12s} target={branch:10s} runs={triggers(event, branch)}")

workspace = tempfile.mkdtemp(prefix="runner_")
env = {"PREFECT_API_KEY": SECRETS["PREFECT_API_KEY"]}
log = []


def checkout():
    with open(os.path.join(workspace, "main.py"), "w") as handle:
        handle.write("print('flow')")


def mask(text):
    for value in env.values():
        text = text.replace(value, "***")
    return text


steps = [
    ("Checkout", checkout),
    ("Set up Python 3.10", lambda: log.append("python 3.10 selected")),
    ("Install dependencies", lambda: log.append("pip install -r requirements.txt")),
    ("Log in to the workspace", lambda: log.append(mask(f"login with key {env['PREFECT_API_KEY']}"))),
    ("Run the deployment", lambda: log.append("deployment run requested")),
]
for number, (name, action) in enumerate(steps, 1):
    action()
    print(f"step {number}: {name}")
print(log[2])
print("workspace exists during job:", os.path.isdir(workspace), os.listdir(workspace))
shutil.rmtree(workspace)
print("workspace exists after job:", os.path.isdir(workspace))
```

**Reading the output.**

- Two of the four events run the workflow: a push to `main` and a pull request aimed at `main`. A push to a feature branch does not, and a pull request aimed at `dev` does not.
- The login line prints `***` where the key would be: a secret is masked in logs.
- The workspace exists while the job runs (it holds `main.py`) and is gone afterwards. That is the runner idea in small.

**Line by line.**

- `WORKFLOW_ON` is the `on:` block as data.
- `mask` replaces every secret value in a log line before it is printed.
- `shutil.rmtree` stands for the machine being turned off after the job.

## Code you can run: lint and unit tests

- Lint reads the code without running it.
- Unit tests run the functions.
- We use one good and one buggy version of the revenue code, so you can see which check catches what.

```python
import ast

GOOD = """import os
import json

def clean(price):
    return round(abs(price), 2)

def revenue(rows):
    return sum(clean(p) * q for p, q in rows)
"""
BUGGY = GOOD.replace("round(abs(price), 2)", "round(price, 2)")


def lint(source, limit=79):
    problems = []
    tree = ast.parse(source)
    imported = {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    for name in sorted(imported - used):
        problems.append(f"unused import: {name}")
    for number, line in enumerate(source.splitlines(), 1):
        if len(line) > limit:
            problems.append(f"line {number} longer than {limit}")
    return problems


def unit_tests(source):
    namespace = {}
    exec(source, namespace)
    revenue = namespace["revenue"]
    cases = {
        "two items": (revenue([(10.0, 2), (5.5, 1)]), 25.5),
        "empty list": (revenue([]), 0),
        "negative price treated as positive": (revenue([(-4.0, 3)]), 12.0),
    }
    passed = 0
    for name, (got, want) in cases.items():
        ok = got == want
        passed += ok
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: got {got}, want {want}")
    return passed, len(cases)


print("lint findings:", lint(GOOD))
for label, source in [("good version", GOOD), ("buggy version", BUGGY)]:
    print(label)
    passed, total = unit_tests(source)
    print(f"  {passed} of {total} passed, CI {'green' if passed == total else 'red'}")
```

**Reading the output.**

- Lint flags two unused imports, `json` and `os`, without running anything.
- The good version passes 3 of 3 tests, so CI is green.
- The buggy version loses the `abs` call. Its negative-price test gives -12.0 instead of 12.0, so 2 of 3 pass and CI is red.
- A wrong output would be a logic bug that lint cannot see. Lint checks style and likely errors, unit tests check behaviour.

**Line by line.**

- `ast.parse` reads the source into a tree, so lint never executes it.
- `exec(source, namespace)` loads the functions so the tests can call them.

## Tests for a data pipeline: unit, contract, integration and end to end

- Data flows through these steps: ingestion (from APIs, CSV files, databases or other sources), cleaning and transformation (maybe revenue calculations in a sales pipeline), storage, and finally display.
- **Unit tests** verify the individual processes: cleaning, normalisation, encoding, and whether the business rules are working.
- **Transformations** convert raw data into a useful format: normalise numerical values, remove missing values, convert to a standard format.
- **Contract tests** detect unexpected schema or interface changes.
  - Example: a product data set has mandatory fields, such as product ID and product name.
  - The data producer should provide data according to the contract. The producer may be an external API, and the consumer may be your Python pipeline.
  - If the contract is satisfied, accept the data. If it is violated, either reject it or quarantine it.
- Unit tests check individual logic, calculations and programming errors. Contract tests work at the component level: they check the interface schema and incompatible changes.
- **Integration tests** validate storage, APIs and orchestration boundaries, so you can verify that two or more components work together.
- There are also API boundaries, where the tests verify the communication between services.
- **End-to-end tests** verify the complete workflow from the initial input to the output.
- All of these are automated, and the automation (the workflow run) takes care of them.

:::note Correction
In the recording "prefix" stands for Prefect. The automation that runs these tests is the CI workflow, and Prefect orchestrates the pipeline it deploys.
:::

The next block checks a data frame against a contract and scans a requirements list against a toy advisory table. The advisory entries are invented for the demo; they are not real vulnerabilities.

```python
import pandas as pd

CONTRACT = {
    "product_id": {"type": "int", "required": True, "unique": True},
    "product_name": {"type": "str", "required": True},
    "price": {"type": "float", "required": True, "min": 0.0},
}
CHECKS = {
    "int": pd.api.types.is_integer_dtype,
    "str": pd.api.types.is_string_dtype,
    "float": pd.api.types.is_float_dtype,
}


def validate(df):
    missing = [c for c in CONTRACT if c not in df.columns]
    if missing:
        return "reject", {"missing columns": missing}
    wrong = [c for c, r in CONTRACT.items() if not CHECKS[r["type"]](df[c])]
    if wrong:
        return "reject", {"wrong types": wrong}
    bad = pd.Series(False, index=df.index)
    for column, rule in CONTRACT.items():
        if rule.get("required"):
            bad |= df[column].isna()
        if "min" in rule:
            bad |= df[column] < rule["min"]
        if rule.get("unique"):
            bad |= df[column].duplicated(keep=False)
    return ("quarantine" if bad.any() else "accept"), {"bad rows": df.index[bad].tolist()}


good = pd.DataFrame({"product_id": [1, 2, 3], "product_name": ["pen", "ink", "pad"], "price": [2.5, 7.0, 4.0]})
dirty = good.copy()
dirty.loc[2, "price"] = -4.0
dirty.loc[1, "product_name"] = None
renamed = good.rename(columns={"product_id": "id"})
for label, frame in [("good", good), ("dirty", dirty), ("renamed column", renamed)]:
    print(label, validate(frame))

ADVISORIES = {("numpy", "1.21.0"): "toy advisory A", ("pandas", "1.3.0"): "toy advisory B"}
requirements = ["pandas==2.2.0", "numpy==1.21.0", "requests"]
for line in requirements:
    name, _, version = line.partition("==")
    pinned = bool(version)
    hit = ADVISORIES.get((name, version))
    print(f"{line:16s} pinned={pinned} vulnerable={hit is not None} {hit or ''}")
```

**Reading the output.**

- The good frame is accepted.
- The dirty frame, with a negative price and a missing name, is quarantined: rows 1 and 2 are set aside.
- The frame with a renamed column is rejected outright: a changed interface, not a bad row.
- `numpy==1.21.0` matches the toy advisory table. `requests` has no pinned version, so a scan cannot say what will be installed.

**Line by line.**

- `validate` returns "reject" for interface problems and "quarantine" for bad rows.
- `bad |= ...` accumulates the rows that break any rule.

## Secrets: keep credentials out of the file

- A workflow needs credentials: API keys, database passwords, access tokens and cloud service keys. GitHub Actions also needs an API key to communicate with the cloud.
- Do not hard code the credentials.
- If hard-coded credentials are uploaded to GitHub, they are accessible to all users who can see the repository. That is unauthorised API access or data theft.
- Instead, store the value as a GitHub secret and define an environment variable in the YAML, as in the file above: the workflow retrieves the stored secret with `${{ secrets.PREFECT_API_KEY }}`.
- This is the secure way, because no credential is written into the YAML file.
- GitHub's security guidance agrees: sensitive data should not sit as plain text in workflow files (GitHub documentation, opened 28 November 2026).

## Restricting permissions: least privilege

- There are two security principles here. The first is restricting the workflow permission.
- A GitHub workflow may need permission to read the repository code, modify files, create releases or publish packages.
- Not every workflow needs all of these. Restricting the permission secures the workflow by the principle of least privilege.
- In the file, this is the `permissions` key, for example `contents: read`. GitHub documents that permissions you do not list are set to none, and its guidance is read-only access by default, with more granted only per job where needed.

```yaml
permissions:
  contents: read
```

## Pinning trusted third-party actions

- The second principle is pinning the trusted third-party action.
- GitHub Actions lets us reuse automation components created by other developers or organisations.
- Pinning means specifying the exact version or revision of the dependency, instead of automatically using a changing version.
- In the file, `actions/checkout@v2` is the pin: the exact version is named.
- Why it matters:
  - Suppose a developer releases an update tomorrow, and the update has a bug or a security vulnerability.
  - If the workflow automatically uses the latest version, it runs that changed code automatically.
  - If the action is pinned to a commit, reproducibility improves and the security risk falls.
- Pinning prevents unauthorised operations and unexpected changes.

:::note Correction
A version tag such as `@v2` is a moving label: the owner of the action can move it. GitHub's guidance is to pin each third-party action to a full-length commit SHA (its fixed fingerprint) taken from the action's original repository, and to use a tag only for a creator you trust (opened 28 November 2026). The class file uses tags; treat that as the first level of pinning and the commit as the stronger one. `@v2` is also an old version, so check the current one.
:::

## The repository layout for a workflow

- The root directory is your repository. It holds the workflow folder, the application, the tests, the requirements, a Dockerfile and a README.
- **The workflow folder** holds one or more workflow files, such as `python-app.yaml`. You can have several: a testing file, a deployment file, a scan file.
  - On GitHub the folder is `.github/workflows`.
  - Each file is a workflow file. It contains the instructions that tell GitHub what to execute, when and where.
- The workflow file, in the typical layout, has:
  - a workflow name;
  - the trigger events: a developer pushes a change to `main`, or a pull request targets `main`;
  - jobs, such as build and test;
  - a runner, which may be Windows, macOS or Ubuntu (`windows-latest`, `macos-latest`, `ubuntu-latest`);
  - the steps: check out the repository, and other actions.
- What happens on a push:
  1. The workflow triggers.
  2. The runner is the execution environment, Ubuntu or Windows.
  3. It checks out your repository.
  4. It sets up the environment, for example Python.
  5. It reads `requirements.txt` and installs the dependencies.
  6. It executes the tests.
- If the tests pass, the CI run is successful. If they fail, the CI run fails.
- **The application directory** holds the main source code: ingestion, preprocessing, training and visualisation files.
- **The tests directory** holds the unit tests and other automated tests you have configured.
- **`requirements.txt`** lists the external libraries you use. Pip reads the file and installs all of them with a single command, `pip install -r requirements.txt`.
- **The Dockerfile** has the instructions to build a Docker image: the application code, the Python runtime and the dependencies.
- **The README** is a documentation file with the installation instructions and the like.
- The major components of a typical GitHub Actions repository are the workflows, `main.py`, `test_main.py`, `requirements.txt` and the Dockerfile. These are the files needed for the workflow.

## What is a runner?

- A runner is the machine that executes the job. In plain language, it is a machine.
- When the code is pushed, it goes to the GitHub repository, which holds the workflow YAML file. That triggers the workflow, and the workflow gets a runner.
- The runner can be an Ubuntu machine, a Windows runner or a macOS runner. GitHub-hosted runners are allocated by GitHub.
- "Runner" means GitHub allocates that VM to execute the job.
- It is a compute resource provisioned for this one workflow run, and then it is turned off. GitHub describes hosted runners as ephemeral, clean, isolated virtual machines (documentation, opened 28 November 2026). Self-hosted runners do not carry those guarantees.

## Code you can run: the gates of a production pipeline

- This last block runs the ten stages in order.
- We inject each fault in turn and print where the pipeline stops and how many minutes were spent.
- Then we skip the dependency scan to show a fault reaching production.
- It is the same model as the lab below.

```python
STAGES = [
    ("lint", "pull request", "code quality", 1),
    ("unit tests", "pull request", "code quality", 3),
    ("schema validation", "pull request", "data contract", 2),
    ("dependency scan", "pull request", "code quality", 2),
    ("merge and build artifact", "merge", "none", 4),
    ("integration tests", "delivery", "code quality", 6),
    ("deploy to staging", "delivery", "none", 3),
    ("smoke run", "delivery", "operational", 2),
    ("observability check", "delivery", "operational", 5),
    ("promote to production", "delivery", "none", 1),
]
CATCHES = {
    "style error": "lint",
    "logic bug": "unit tests",
    "schema change": "schema validation",
    "vulnerable package": "dependency scan",
    "incompatible components": "integration tests",
    "configuration problem": "smoke run",
    "error spike after deploy": "observability check",
}


def run(fault=None, skip=None):
    minutes, ran, stopped = 0, [], None
    for name, phase, gate, cost in STAGES:
        if name == skip:
            ran.append((name, "gate skipped"))
            continue
        minutes += cost
        if fault and CATCHES[fault] == name:
            ran.append((name, "FAILED"))
            stopped = name
            break
        ran.append((name, "passed"))
    shipped = stopped is None and fault is not None
    return ran, stopped, minutes, shipped


print("total minutes with no fault:", run()[2])
for fault in CATCHES:
    ran, stopped, minutes, shipped = run(fault)
    print(f"{fault:26s} stops at {stopped:20s} stages run {len(ran):2d} minutes {minutes:2d}")
ran, stopped, minutes, shipped = run("vulnerable package", skip="dependency scan")
print("scan skipped:", stopped, minutes, "shipped with defect:", shipped)
```

**Reading the output.**

- A clean change takes 29 minutes.
- A style error stops at lint after 1 minute. A logic bug stops at unit tests after 4 minutes, as in the hand example.
- An error spike after deployment is found only at the observability check, after 9 stages and 28 minutes. This is the same fault class as the hand-worked step 3.
- With the dependency scan skipped, the vulnerable package is never caught: the run uses 27 minutes, `stopped` is `None` and `shipped` is `True`.
- The surprise is the last line: a gate that is skipped is worse than a slow gate. The pipeline looks green, and the defect is in production.

**Line by line.**

- `CATCHES` says which stage catches which fault. In real life one stage rarely catches only one kind of fault; this is a simplification.
- `minutes += cost` runs only for stages that actually ran, so a skipped gate adds nothing.
- The `shipped` flag is true only when a fault was injected and nothing stopped it.

## Lab: inject a fault and watch the gate

<BitsCiGateLab />

The lab uses the same ten stages and toy minutes as the code. It defaults to no fault and no skipped gate, which gives the 29 minutes printed above.

**What each control does.**

- **fault injected**: chooses one of seven faults. Each is caught by exactly one stage.
- **skip a gate**: disables one stage. It shows as `gate skipped` and costs no time.
- **Play, Step, Reset**: animate the change moving from stage 1 down the list. The table view shows the final result.

**Try it yourself.**

1. Set the fault to `logic bug`. The run stops at unit tests after 2 stages and 4 minutes, and the other eight stages stay `not run`. The cheap stages before it gave a fast answer.
2. Set the fault to `error spike after deploy`. The run goes through 9 stages and 28 minutes before the observability check fails. Only the final promotion is spared. Faults seen only in production-like conditions cost the most.
3. Set the fault to `vulnerable package` and skip `dependency scan`. The run uses 27 minutes, nothing fails and the summary says a defect reached production. A gate only helps while it is switched on.

## Common mistakes

- **Putting the API key in the YAML.** It feels fast, and the file is private today. The repository can become shared, and the key then leaks. Store it as a secret and read it with `secrets`.
- **Leaving `@latest` or a moving tag on an action.** It feels convenient to get fixes for free. A bad release then runs in your pipeline unseen. Pin an exact version, better a commit.
- **Giving the workflow write access by default.** It feels like it avoids permission errors. A hijacked step can then change your code. Start with `contents: read` and add only what a job needs.
- **Thinking unit tests are enough for data.** Code can be correct while the data is wrong. Add a contract test on the schema and a smoke run after deployment.
- **Skipping a slow gate to save time.** Lab experiment 3 shows the cost: the fault reaches production with a green run.

## Practice questions

:::note Added for this site
These questions were written for this site. The recording had no quiz.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Which events start the workflow in the file above?</summary>

- A push to `main`, and a pull request that targets `main`.
- A push to another branch does not start it.
- The demo printed 2 runs out of 4 events.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is a runner?</summary>

- The machine, a VM, that GitHub allocates to run a job.
- It may be Ubuntu, Windows or macOS.
- It is created for the run and turned off after it.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> Name the four checks that run on a pull request.</summary>

Lint, unit tests, schema validation and dependency scan.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A product feed arrives without the `product_id` column. Which test catches it and what is done with the data?</summary>

- The contract test catches it, because the interface changed.
- A missing mandatory column is a contract violation, so the data is rejected (or quarantined).
- The demo rejected the frame with a renamed column.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why can a function pass its unit test and still fail in the pipeline?</summary>

- A unit test checks one function alone.
- Two components may disagree on a format or receive incorrect data from each other.
- An integration test checks them together.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Why is `contents: read` an example of least privilege?</summary>

A workflow that only reads the code should not be able to change files, create releases or publish packages. Giving only the permission it needs limits the damage if a step is compromised.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> With the toy minutes, how much sooner is a logic bug found at unit tests than at the observability check?</summary>

- At unit tests the bug is found after 1 + 3 = 4 minutes.
- If nothing earlier caught it, the observability check would find it after 28 minutes, and a faulty build would already sit on staging.
- The difference is 24 minutes.
- Lint would not help: it reads the code without running it, so it cannot see the wrong result.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Your team skips the dependency scan "because it is slow". Using the lab, what changes?</summary>

The run for a vulnerable package takes 27 minutes instead of stopping at 8, and it ends with the defect in production. Lab experiment 3 shows it: skipping removes the stop, and the pipeline stays green.

</details>

## Go deeper

- GitHub Docs, "Workflow syntax for GitHub Actions": confirmed `name`, `on`, `permissions`, `jobs`, `runs-on` and `env`. Opened 28 November 2026. The page was read in part, so `steps`, `uses`, `with` and `run` were confirmed only from its examples.
- GitHub Docs, "Security hardening for GitHub Actions": commit SHA pinning, least privilege, secrets and ephemeral runners. Opened 28 November 2026.
- Prefect documentation, "Connect to Prefect Cloud": non-interactive login with `--key` and `--workspace`, and the variables `PREFECT_API_KEY` and `PREFECT_API_URL`. Opened 28 November 2026.

## Check yourself

- I can read a workflow file and say what each of `name`, `on`, `jobs`, `runs-on` and `steps` does.
- I can list the stages from pull request to production and say which are code quality, data contract and operational gates.
- I can tell a unit test, a contract test, an integration test and an end-to-end test apart.
- I can explain why credentials go in secrets and why permissions should be minimal.
- I can explain pinning and why a commit is safer than a moving tag.
- I can explain what a runner is.

## Where to go next

- Next chapter: [Project walkthrough and questions](/docs/bits/api-driven-cloud-architecture/session-5/pipeline-project-and-questions).
- Related: [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration), the deployment this workflow triggers.
