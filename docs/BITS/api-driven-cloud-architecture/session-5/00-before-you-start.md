---
id: bits-api-s5-prereqs
title: "Before you start: pipelines, retries, YAML, secrets and the project"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/api-driven-cloud-architecture/session-5/before-you-start
description: "Plain background for session 5: what a pipeline run is, why data jobs fail without errors, retries and caching, how a YAML file and a requirements file work, what a secret is, and what the course project asks for."
tags: [bits, prerequisites, dataops, ci-cd]
---

**In one line.** This page gives the plain background that session 5 takes for granted: a pipeline as ordered steps, a retry and a cache by example, a YAML file and a requirements file, a secret, and the shape of the course project.

:::tip Before you start
- Reading time: about 20 minutes. Sessions 3 and 4 help; the refreshers below are enough.
- If you want the full DevOps picture first, read [DevOps and CI/CD](/docs/bits/api-driven-cloud-architecture/session-3/devops-and-ci-cd). For the data side, read [DataOps: an introduction](/docs/bits/api-driven-cloud-architecture/session-4/dataops-introduction).
- After this page you can follow a pipeline as ordered steps, say what a retry and a cache do with a number, read a short YAML file, and name what the project must show.
:::

:::note Added for this site
This background is written for this site to support the session. It is not class material, and the session chapters do not repeat it. Class meeting 5 took place on 28 November 2026.
:::

## What the session covers

Session 4 introduced DataOps. Session 5 goes deeper into it, then adds a workflow tool (Prefect), automated checks on every code change (CI/CD with GitHub Actions) and the course project.

```mermaid
flowchart LR
  A["DataOps in depth<br/>why data differs,<br/>phases, observability"] --> B["Prefect<br/>flows, tasks,<br/>retries, caching"]
  B --> C["CI/CD with<br/>GitHub Actions<br/>for a data pipeline"]
  C --> D["Project walkthrough<br/>and questions"]
```

| Chapter | Question it answers |
| --- | --- |
| [1 · DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth) | How is managing data different from managing code? |
| [2 · Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration) | How do I run steps in order, retry them and watch them? |
| [3 · CI/CD for data pipelines](/docs/bits/api-driven-cloud-architecture/session-5/ci-cd-for-data-pipelines) | How is every change checked automatically? |
| [4 · Project walkthrough and questions](/docs/bits/api-driven-cloud-architecture/session-5/pipeline-project-and-questions) | What must the project contain? |

## The ideas, one at a time

### 1. A pipeline is ordered steps

- A pipeline is steps that run in an order, where each step uses the result of the one before.
- A morning sales report might be: collect the files, remove duplicates, add up the totals, publish.
- If "add up" runs before "remove duplicates", the totals are wrong.
- Orchestration tools exist to run the steps in the right order and to record what happened.

### 2. Code can be right and the answer wrong

- Take a job that sums yesterday's sales.
- The code never changes.
- One morning the shop's system sends every order twice.
- The job runs with no error and reports twice the real sales.
- The code is correct, and the data is not.
- This is the gap DataOps fills, by checking the data on every run.

### 3. Retries and caching, with numbers

- A retry runs a failed step again after a pause.
- A web call fails 1 time in 5 for no lasting reason.
- With no retry, a 4-call job fails about $1 - 0.8^4 = 0.59$, or 59 percent of the time.
- With up to 3 attempts per call, one call fails only if all three fail, $0.2^3 = 0.008$, and the job fails about $1 - (1 - 0.008)^4 = 0.031$, or about 3 percent of the time.

In words: a retry turns a flaky step into a reliable one when failures are short-lived. It does not help when the failure is permanent, such as a wrong password, and it can make things worse if the step has side effects (sending a message twice).

- A cache stores the result of a step, keyed on its inputs.
- If a download took 40 seconds and the input is the same, the second run reads the stored result in well under a second.
- If the input changes, the key changes and the step runs again.

### 4. A YAML file is a nested list of settings

CI workflows are written in YAML. Indentation shows nesting, and a dash starts a list item.

```yaml
name: demo
on:
  push:
    branches: [main]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - run: echo hello
```

- Read it as: the workflow `demo` starts when someone pushes to `main`.
- It has one job, `test`, that runs on an Ubuntu machine and has one step that prints a word.
- The details of the real workflow keys are in [CI/CD for data pipelines](/docs/bits/api-driven-cloud-architecture/session-5/ci-cd-for-data-pipelines).

### 5. A requirements file lists libraries

- A file named `requirements.txt` lists the Python libraries a project uses, one per line, such as `pandas`.
- One command, `pip install -r requirements.txt`, installs them all.
- A CI machine starts empty, so it reads this file to get what the code needs.

### 6. Version control and repositories

- Git records every change to files, and a GitHub repository stores them online.
- A push sends your changes there.
- A pull request asks to merge a branch into the main one, and is where checks run before the merge.

### 7. Secrets

- A secret is a value that must not be public: a password, a token, an API key.
- Keep secrets out of code and out of the repository, and give them to the program at run time through settings the platform stores for you.
- A key committed to a public repository should be treated as leaked.

### 8. REST endpoints in one paragraph

- An endpoint is a URL plus a method.
- A GET asks for something that exists, such as `/health`.
- A POST sends data and asks for something to be computed, such as a prediction.
- The reply is usually JSON, text with named fields.
- See [API basics](/docs/bits/api-driven-cloud-architecture/session-1/api-basics).

### 9. What the course project asks for

You build a small data pipeline (ingest, clean, explore, train) on a public data set, run it from a GitHub repository, watch it in an orchestration dashboard, expose a few REST endpoints and record a short video. Chapter 4 has the checklist.

## Words you will meet in this session

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| DataOps | DevOps habits applied to data delivery | A nightly report with automatic data checks |
| Orchestration | Running steps in order, with retries and a record | Prefect |
| Flow and task | A flow is the whole run; a task is one step | A cleaning step |
| Retry | Run a failed step again after a pause | Three attempts, 5 seconds apart |
| Cache | Stored result reused when the inputs are the same | Skip a 40 second download |
| Continuous integration (CI) | Automatic checks on every code change | Tests run on each push |
| Workflow file | A YAML file that tells the CI service what to run | `.yml` in the repository |
| Runner | The machine that runs a CI job | An Ubuntu machine |
| Secret | A value that must stay private | An API key |
| Observability | Seeing from outside whether a pipeline is healthy | Freshness and volume checks |

## Quick self-test

<details>
<summary><strong>Q1 (Easy).</strong> A job sums sales and the code has not changed, yet the total doubled. What is the most likely cause?</summary>

The data changed, for example every order arrived twice. The code is correct but the input is not, so the job needs data checks.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What does `pip install -r requirements.txt` do?</summary>

It reads the list of libraries in the file and installs all of them with one command.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A step fails 1 time in 4 at random. With 2 attempts, how often does it still fail?</summary>

Both attempts must fail: $0.25 \times 0.25 = 0.0625$, or 6.25 percent.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why is retrying a "send the invoice email" step risky?</summary>

If the first attempt sent the email but reported failure, the retry sends a second one. Retry safe steps, or make the step check whether it already ran.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> You find an API key in a public repository. What do you do?</summary>

Treat it as leaked: revoke it at the provider, create a new one, keep the new one in the platform's secret store, and remove it from the code. Deleting the file later does not help, because the history still holds the key.

</details>

## Start here

Go to [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth), the first chapter of the session.
