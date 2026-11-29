---
id: bits-api-s3-devops
title: "DevOps and CI/CD: from code change to release"
sidebar_label: "3 · DevOps and CI/CD"
sidebar_position: 3
slug: /bits/api-driven-cloud-architecture/session-3/devops-and-ci-cd
description: "Why DevOps exists, its definition, dimensions and lifecycle, and how continuous integration, continuous delivery and continuous deployment move a change to production."
tags: [bits, api]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS S1-26_AIMLCZG549, Cloud native applications

**In one line.** DevOps makes development and operations one team with one automated path, and CI/CD is that path: every small change is built, tested and moved towards production without hand-offs.

:::tip Before you start
- You should know why microservices need a separate build and release path for each service: [Microservices in depth](/docs/bits/api-driven-cloud-architecture/session-3/microservices-in-depth).
- You should have seen the deployment model that removes servers from view and its drawbacks: [Serverless and Lambda](/docs/bits/api-driven-cloud-architecture/session-3/serverless-and-lambda).
- Reading time about 25 minutes, plus 5 minutes for the demo.
- After this chapter you can explain why DevOps is needed, define it, name its three dimensions and eight lifecycle stages, walk through a CI workflow, and tell continuous delivery from continuous deployment.
:::

## In 30 seconds

Think of a restaurant where the cook never meets the waiter. The cook sends plates out, the waiter finds a hair in the soup, and each blames the other. DevOps puts them in one kitchen with one shared goal: food that is good and on time. CI/CD is the automatic conveyor belt in that kitchen. Every change is checked the moment it is made, so a mistake is small, found early and cheap to fix. The analogy is the idea: nobody throws work over a wall.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| DevOps | Development plus operations, working as one with automation | One team writes, ships and watches the shop app |
| Pipeline | A series of automated steps that deliver a new version | Commit, build, test, stage, release |
| CI (continuous integration) | Merge small changes into a shared repository often, and build and test each one automatically | Three developers push several times a day |
| Continuous delivery | Every change is kept ready to release, and a person approves the release | Staging passes, a manager approves |
| Continuous deployment | Every change that passes the checks goes live with no approval | Minor bug fix reaches users on its own |
| Build artefact | The file the build produces | A `.jar` file or a Docker image |
| Staging | A test environment built to resemble production | A copy of the shop where payments are tried first |
| Cross-functional team | One team holding developers, testers and operations people | The team that builds the payment feature also runs it |

## Big picture

```mermaid
flowchart LR
  P["Why: slow, siloed<br/>delivery"] --> D["What: DevOps<br/>people, process, products"]
  D --> L["How it runs:<br/>plan to monitor loop"]
  L --> C["CI/CD practices<br/>and automation"]
  C --> CI["CI: merge and test"]
  CI --> CD["CD: ready to release"]
  CD --> CP["Continuous deployment:<br/>release automatically"]
  CP --> T["Who: cross-functional<br/>teams"]
```

## The idea in plain words

- Software has two jobs: it must be built, and it must be run. Traditionally two teams did these jobs.
- Every time work moves from one team to the other there is waiting, misunderstanding and a chance of a manual slip.
- DevOps removes the hand-offs by sharing responsibility and automating the path.
- CI/CD is the automated path itself. The rest of this chapter follows it in the order of a change: why it is needed, what it is, how the loop runs, and how the pipeline works.

## Need for DevOps

- Many organisations already use DevOps in everyday work. The name means development plus operations.
- Traditionally, the complete software development and the operations are handled by separate teams.
  - The development team writes the software.
  - The operations team deploys it, monitors it and maintains it.
- DevOps aims to improve the collaboration between these teams, and it automates the software delivery process.
- **The objective**: release software faster, more reliably and with continuous feedback.
- The need came from how a company building an online shopping application used to work. In the traditional workflow:
  - The developers write the code and send it to the testing team.
  - The testing team finds defects, and the developers fix them.
  - The operations team then deploys the application.
  - If there is a deployment problem, it is sent back to the developers.
- All these hand-overs involve delay, a communication gap that might happen, and manual errors.

```mermaid
flowchart LR
  D["Developers<br/>write code"] -->|"send build"| T["Testing team"]
  T -->|"defects found"| D
  T -->|"tested build"| O["Operations team<br/>deploys"]
  O -->|"deployment problem"| D
```

- **The real problems of the traditional approach**:
  1. Releases were slow. A new feature took weeks or months to reach users.
  2. There were communication gaps. Developers say something works on their system, and the operations team says it fails on the production server.
  3. There were manual deployment errors. Copying files by hand and changing the configuration by hand can introduce mistakes.
  4. Feedback came late. Developers discovered bugs long after the code was written.
- **What DevOps changes**: DevOps encourages shared responsibility. The team together develops, builds, tests, releases and deploys, then monitors and feeds back. With shared responsibility, automation, and continuous testing and monitoring, it becomes a continuous improvement process.
- So DevOps is needed to reduce the gap between development and operations, and it improves software delivery.

<Infographic src="/img/bits-api/s2-devops-wall-of-confusion.png" alt="Business, development and operations as three groups separated by a wall of conflict, with agile fixing the gap between business and development and DevOps fixing the gap between development and operations" caption="Find the wall between development and operations. That wall is what DevOps removes." />

- **Reading the figure**: the business asks for product enhancement with agility and stability. Development wants to change quickly (change agility). Operations wants things to stay steady (change stability).
  - Agile fixes the gap between business and development.
  - DevOps fixes the gap between development and operations.
  - The wall of conflict stands between development and operations, because one side wants change and the other wants stability.

## DevOps: definition

This is a basic definition, given in two forms.

- **Definition 1**: DevOps is the process of aligning IT development and maintenance operations with better and improved communication.
- **Definition 2** (Microsoft): DevOps is the "union of people, process, and products to enable continuous delivery of value to the customers".
  - **People** means culture. DevOps needs collaboration between developers, testers, operations engineers and other stakeholders. Instead of blaming another team when something fails, everyone works together to solve the problem.
  - **Process** means the DevOps methodology. It defines how software is developed, how it is tested, how it is released and how it is maintained. It includes continuous integration, continuous delivery, automated testing and infrastructure as code.
  - **Products** means tools, which help automate the DevOps process.
    - Git for version control.
    - Jenkins and GitHub Actions for CI/CD automation.
    - Docker for containerisation.
    - Kubernetes for orchestration.
    - Prometheus and Grafana for monitoring.
- So DevOps combines people, process and products to improve collaboration and to enable the continuous delivery of customer value.

:::tip What is examined
Expect to be asked for the definition in both forms, and to map people, process and products to culture, DevOps methodology and tools.
:::

## DevOps dimensions

<Infographic src="/img/bits-api/s2-devops-dimensions.png" alt="Three overlapping circles for people, process and tools, with the overlaps labelled scale, share and automate and the centre labelled win" caption="The centre where all three overlap is the goal." />

- These are the dimensions involved in implementing DevOps.
- DevOps is a philosophy, and the dimensions enhance collaboration.
- There are three dimensions: people, process and tools.
  - **People**: who is doing the work, and sharing the responsibility.
  - **Process**: workflows and automation.
  - **Products**: the tools that support them.
- **Reading the figure**: the overlaps are named scale, share and automate, and where all three meet is a win.
- An organisation needs collaborative teams and effective delivery processes. Successful DevOps needs people, process and tools, and all three must work together.

## DevOps process

<Infographic src="/img/bits-api/s2-devops-process.png" alt="An infinity loop with Dev on the left (plan, code, build, test) and Ops on the right (release, deploy, operate, monitor), surrounded by supporting practices" caption="Follow the loop: what is monitored in operations feeds the next plan." />

- This is the DevOps lifecycle. It is a continuous loop with continuous feedback, and that feedback improves the next development cycle.
- **Reading the figure**: the loop has two halves.
  - **Dev**: plan, code, build, test.
  - **Ops**: release, deploy, operate, monitor.
  - Around it sit the supporting practices: source code, version control, infrastructure as code, provisioning, configuration management, automation, quality control, continuous integration and continuous delivery or deployment, visualisations, logging, virtualisation and containerisation.
- **The stages of the loop**:
  - **Plan**: decide which features or fixes are needed.
  - **Code**: developers write the application code.
  - **Build**: convert the source code into an executable application or deployable artefacts.
  - **Test**: automatically verify that the software behaves as expected.
  - **Release**: prepare and approve a version for deployment.
  - **Deploy**: release the application into the target environment.
  - **Operate**: keep the application running, and manage the operational requirements.
  - **Monitor**: check the logs, and observe performance and failures.
- Whatever the monitoring results show gives feedback for the next development cycle. DevOps is a continuous cycle. It is not a one-time process.

```mermaid
flowchart LR
  PL["Plan"] --> CO["Code"] --> BU["Build"] --> TE["Test"]
  TE --> RE["Release"] --> DE["Deploy"] --> OP["Operate"] --> MO["Monitor"]
  MO -->|"feedback to<br/>next cycle"| PL
```

## CI/CD practices in DevOps

- **Continuous Integration, Continuous Delivery and Continuous Deployment (CI/CD)** are DevOps practices for producing software in short cycles between merging source code changes and updating applications.
- **The ultimate goal** of these practices:
  - Reduce the costs.
  - Save time.
  - Mitigate risks by delivering software in small pieces.
- There are three important practices here: continuous integration, continuous delivery and continuous deployment. All three aim to deliver software through short development cycles.
- **Why short cycles matter**: picture a company that releases software once every six months. During those six months its developers make thousands of changes. If something breaks during the release, identifying the cause is very difficult.
- Now picture a company that integrates and tests its changes frequently. Each change is very small, so it is easier to validate.
  - Release time is reduced.
  - Bugs are detected earlier.
  - Deployment risk is lower.
  - Feedback cycles improve.
- This is why the practices matter: they improve how problems are detected and how changes are released.

<Infographic src="/img/bits-api/s2-devops-cicd-stages.png" alt="Three rows of pipeline stages. Continuous integration: code changes, build, unit tests, deploy to staging. Continuous delivery adds acceptance tests, manual approval, deploy to production and smoke tests. Continuous deployment is the same without manual approval" caption="Compare the three rows: only the manual approval box separates delivery from deployment." />

- **Reading the figure**: all three practices are automated.
  - **Continuous integration**: code changes, build, unit tests, deploy to staging.
  - **Continuous delivery**: code changes, build, unit tests, deploy to staging, acceptance tests, manual approval, deploy to production, smoke tests.
  - **Continuous deployment**: the same as delivery, with no manual approval step.

### Automation, the core of CI/CD

- The main thing in these practices is automation. Automation means using software tools to perform repetitive tasks without a person executing every step by hand.
- **Example**: a developer pushes code to GitHub. The CI/CD tool then automatically:
  1. downloads the latest code,
  2. installs the dependencies,
  3. compiles and builds the application,
  4. runs the unit tests,
  5. runs additional quality checks,
  6. creates an artefact,
  7. deploys it to a testing environment.
- If all the checks pass, the software becomes eligible for production deployment.
- If one of the tests fails, the pipeline stops and reports the failure.
- **Example with a shopping application**: the total is the price of an item times the quantity. Suppose a change to the calculation goes wrong. An automated unit test detects that the calculation is incorrect before the application reaches production.
- Automation makes delivery faster, more consistent and less dependent on manual work. That is why automation is the core component of CI/CD.

## Continuous Integration (CI)

- **Definition**: CI is a software development practice in which developers regularly commit and push their local changes back to the shared repository (such as Git), usually several times a day.
- **Local check**: before each commit, developers can run unit tests locally on their source code as an additional check before integrating.
- **The CI service**: it automatically builds and runs unit tests on the new source code changes, to catch any errors immediately.
- In short, CI is a development practice in which developers frequently merge code changes into the shared repository, and automated builds and tests validate those changes.
- **The steps of CI**. Take three developers on an e-commerce application: one works on login, one on the product module and one on the payment module.
  1. Developers write code.
  2. Developers commit the changes. Each developer commits to a version control repository, and the commit records that set of changes.
  3. Developers push the code to a shared repository such as GitHub.
  4. The CI pipeline starts. A tool such as Jenkins or GitHub Actions automatically detects the change.
  5. Build and tests run. The pipeline checks that the application builds successfully and that the automated tests pass. If something fails, the developer receives feedback.
- **Why it is important**: without CI, developers might work independently and integrate only at the end. There may then be conflicts when they combine their changes. With CI, changes are integrated frequently, so problems are detected earlier.
- CI focuses on frequent code integration and automated validation.

```mermaid
flowchart LR
  A["Dev 1: login"] --> G["Shared repository<br/>(Git)"]
  B["Dev 2: products"] --> G
  C["Dev 3: payment"] --> G
  G --> CI["CI pipeline<br/>Jenkins or GitHub Actions"]
  CI --> BT["Build and tests"]
  BT -->|"fail"| FB["Developer receives<br/>feedback"]
  BT -->|"pass"| OK["Validated build"]
```

### CI workflow

<Infographic src="/img/bits-api/s2-devops-ci-workflow.png" alt="A cycle of five numbered steps between the developer, source control, the CI server, build and test" caption="Follow the numbers 1 to 5 clockwise; steps 4a and 4b are the two outcomes." />

- **Reading the figure**:
  1. The developer checks out code from source control.
  2. The developer commits changes.
  3. The CI server initiates a build.
  4. 4a: a clean build triggers unit and integration tests. 4b: on a failure the developer is notified of the build failure.
  5. The developer is notified of the test results.
- **The same flow in plain terms**: step 1 is local development. The developer checks out the code and changes it. Committing and pushing to Git, the shared repository, follows. Then the CI pipeline (Jenkins or GitHub Actions) builds and compiles the application, packages it and runs automated tests to check correctness. A pass means the artefact is ready for the next stage. A failure means the developer is notified to fix the issue.

```mermaid
flowchart LR
  A["Developer commits<br/>and pushes to Git"] --> B["CI server<br/>starts a build"]
  B --> C["Compile and package"]
  C --> D["Automated tests"]
  D -->|"pass"| E["Artefact ready<br/>for next stage"]
  D -->|"fail"| F["Developer notified<br/>to fix"]
  F --> A
```

### Build artefact

- A build artefact is the output produced by the build process.
  - For a Java application it is a `.jar` file.
  - For a web application it is the compiled files.
  - For a containerised application it is a Docker image.
- These artefacts can be tested or deployed at a later stage.
- CI ends with successful integration: built and validated code. Production deployment is handled by the delivery or deployment process that follows.

## Continuous Delivery (CD)

- CD is continuous delivery. It is an extension of CI.
- Source code changes are automatically prepared for deployment to a production instance, so that they can be deployed to production whenever the release is approved.
- After a build, the build artefact with the new changes is deployed to a staging instance, where advanced tests run: integration, acceptance, load, end-to-end and so on.
- If needed, the build artefact is deployed to the production instance after manual approval.
- **How it works**:
  1. Developers commit the code.
  2. CI builds the application, and automated tests run.
  3. The build artefact is deployed to staging.
  4. Integration, acceptance, load or end-to-end tests may run.
  5. The software is then ready for a production release, and authorised personnel approve the deployment.
- **Staging** is a test environment designed to resemble the production environment.
- **Example**: an e-commerce application has a new payment feature. Before exposing it to real customers, the company deploys it to staging and tests the complete workflow. If the tests pass, the release is approved for production.
- Continuous delivery keeps the software in a deployable state.

```mermaid
flowchart LR
  C["Commit"] --> B["CI build<br/>and unit tests"]
  B --> S["Deploy artefact<br/>to staging"]
  S --> T["Integration, acceptance,<br/>load, end-to-end tests"]
  T -->|"pass"| R["Ready for release"]
  T -->|"fail"| X["Stop and fix"]
  R --> A["Authorised person<br/>approves"]
  A --> P["Production"]
```

## Continuous Deployment (CD)

- Continuous deployment is the next step after continuous delivery. It extends continuous delivery: source code changes are automatically released to production.
- **The difference** between continuous delivery and continuous deployment is the presence of manual approval.
  - With continuous delivery, deployment to production occurs automatically after manual approval.
  - With continuous deployment, deployment to production occurs automatically without manual approval.
- **Example**: a minor bug is fixed. The code is committed, built and tested, and it is deployed automatically. If all the required checks pass, the new version reaches production without a person manually approving the release.
- In continuous delivery, manual approval was required. In continuous deployment it is not. Other things are almost similar.
- So continuous delivery is ready to deploy, with possible manual approval. Continuous deployment is deployed to production automatically after passing the required checks.
- The "CD" in "CI/CD" can stand for either continuous delivery or continuous deployment.

:::tip A reader would ask: is there a time requirement for delivery or deployment?
No. It depends on the organisation. There is no fixed interval for either. It does not have to happen every second, minute or hour. With continuous delivery, a release happens whenever it is needed and approved. With continuous deployment, a release happens whenever a change qualifies by passing the pipeline. A company that deploys once a week can still practise continuous deployment.
:::

| | Continuous Integration | Continuous Delivery | Continuous Deployment |
| --- | --- | --- | --- |
| Build and unit tests | Automatic | Automatic | Automatic |
| Staging with advanced tests | Staging deploy only | Automatic | Automatic |
| Production release | None | After manual approval | Automatic, no approval |

:::tip What is examined
Tell continuous delivery from continuous deployment. The only difference is the manual approval before production.
:::

## CI/CD pipeline

- A CI/CD pipeline is a series of steps that must be performed in order to deliver a new version of software. It is a sequence of automated steps used to build, test and deliver a new version.
- **Example**: the login feature has to change.
  1. The source code is committed to Git.
  2. The application is built, and unit tests run.
  3. Integration tests may also run.
  4. The deployable artefacts are created.
  5. They are deployed to staging.
  6. After the release is approved, they are deployed to production, and the application is monitored.

```mermaid
flowchart LR
  A["Commit to Git"] --> B["Build"]
  B --> C["Unit and<br/>integration tests"]
  C -->|"pass"| D["Create artefact"]
  C -->|"fail"| X["Stop and report"]
  D --> E["Deploy to staging"]
  E --> F["Approve release"]
  F --> G["Deploy to production"]
  G --> H["Monitor"]
  X -->|"developer fixes,<br/>runs again"| A
```

- If any test fails, the pipeline should prevent the failing build from moving to the next stage. The developer fixes the issue and runs the pipeline again. This avoids releasing known defective changes.
- CI/CD automates the steps between a source code change and the software release.

<Infographic src="/img/bits-api/s2-devops-pipeline.png" alt="A pipeline that moves from source control through build and staging to production, with continuous integration, continuous delivery and continuous deployment marked along it" caption="Read left to right: source control, build, staging, production." />

- **Reading the figure**: the four points are source control, build, staging and production. Continuous integration covers the first part, continuous delivery reaches production with an approval, and continuous deployment reaches it automatically. The figure comes from the Amazon Web Services page on continuous integration.

## Team formation

<Infographic src="/img/bits-api/s2-devops-team-models.png" alt="Two organisation charts under IT: the traditional model with separate Development, Quality and Operations teams, and the DevOps model with Team 1, Team 2 and Team 3 each holding all the roles" caption="Compare how the people are grouped: by function on the left, by product team on the right." />

- **Traditional organisational model**: IT is split into Development, Quality (testing) and Operations. The development team writes the code, the testing team tests it, and the operations team deploys and maintains the application. These divisions can create delays when the teams have conflicting priorities.
- **DevOps organisational model**: IT is split into Team 1, Team 2 and Team 3. Each is a cross-functional team of developers, testers and operations specialists, with other roles as needed. The team collectively takes responsibility for delivering and operating the software.
- That collective responsibility for each team is the difference between the traditional model and the DevOps model.

```mermaid
flowchart TB
  subgraph Traditional
    IT1["IT"] --> DV["Development"]
    IT1 --> QA["Quality"]
    IT1 --> OPS["Operations"]
  end
  subgraph DevOps
    IT2["IT"] --> T1["Team 1<br/>dev, test, ops"]
    IT2 --> T2["Team 2<br/>dev, test, ops"]
    IT2 --> T3["Team 3<br/>dev, test, ops"]
  end
```

## Code you can run

Nothing here needs a network. The demo is a small pipeline in the standard library only. Five stages are functions in a list, a run stops at the first stage that cannot continue, and a `mode` switch turns the same pipeline into continuous deployment or continuous delivery. The arithmetic first: with two tests passing, no approval is needed in deployment mode, so all five stages pass. In delivery mode without an approval flag, the run must stop at `approve`.

```python
class StageFailed(Exception):
    pass

def test(ctx):
    failed = [name for name, ok in ctx["tests"].items() if not ok]
    if failed:
        raise StageFailed("failing: " + ", ".join(failed))
    return str(len(ctx["tests"])) + " tests passed"

def build(ctx):
    ctx["artifact"] = "app-" + ctx["version"] + ".jar"
    return "built " + ctx["artifact"]

def to_staging(ctx):
    ctx["staging"] = ctx["artifact"]
    return "staging runs " + ctx["staging"]

def approve(ctx):
    if ctx["mode"] == "delivery" and not ctx.get("approved"):
        raise StageFailed("waiting for manual approval")
    return "approved" if ctx["mode"] == "delivery" else "no approval needed"

def to_production(ctx):
    ctx["production"] = ctx["artifact"]
    return "production runs " + ctx["production"]

STAGES = [("test", test), ("build", build), ("staging", to_staging),
          ("approve", approve), ("production", to_production)]

def run(ctx):
    rows, stopped = [], False
    for name, fn in STAGES:
        if stopped:
            rows.append((name, "SKIPPED", "earlier stage stopped"))
            continue
        try:
            rows.append((name, "PASS", fn(ctx)))
        except StageFailed as err:
            rows.append((name, "STOP", str(err)))
            stopped = True
    return rows

def show(title, ctx):
    print(title)
    for row in run(ctx):
        print("  %-10s %-8s %s" % row)
    print("  production:", ctx.get("production"))

ok = {"t_total": True, "t_login": True}
bad = {"t_total": False, "t_login": True}
show("deployment, tests pass", {"version": "1.0", "tests": ok, "mode": "deployment"})
show("delivery, not approved", {"version": "1.0", "tests": ok, "mode": "delivery"})
show("delivery, approved", {"version": "1.0", "tests": ok, "mode": "delivery", "approved": True})
show("deployment, a test fails", {"version": "1.1", "tests": bad, "mode": "deployment"})
```

**Reading the output**

```text
deployment, tests pass
  test       PASS     2 tests passed
  build      PASS     built app-1.0.jar
  staging    PASS     staging runs app-1.0.jar
  approve    PASS     no approval needed
  production PASS     production runs app-1.0.jar
  production: app-1.0.jar
delivery, not approved
  test       PASS     2 tests passed
  build      PASS     built app-1.0.jar
  staging    PASS     staging runs app-1.0.jar
  approve    STOP     waiting for manual approval
  production SKIPPED  earlier stage stopped
  production: None
delivery, approved
  test       PASS     2 tests passed
  build      PASS     built app-1.0.jar
  staging    PASS     staging runs app-1.0.jar
  approve    PASS     approved
  production PASS     production runs app-1.0.jar
  production: app-1.0.jar
deployment, a test fails
  test       STOP     failing: t_total
  build      SKIPPED  earlier stage stopped
  staging    SKIPPED  earlier stage stopped
  approve    SKIPPED  earlier stage stopped
  production SKIPPED  earlier stage stopped
  production: None
```

- Run 1 is continuous deployment: all five stages pass and `production` holds `app-1.0.jar` with nobody clicking anything.
- Run 2 is continuous delivery without an approval. The artefact reaches staging, then the run stops at `approve`, and `production` stays `None`. A wrong value here would be a production artefact in run 2, which would mean the approval gate does nothing.
- Run 3 is the same pipeline after approval. Only the `approved` flag differs from run 2, and it is the only thing that separates delivery from a release.
- Run 4 fails at `test`. The build, staging, approval and production stages are all skipped, so a broken change never gets close to users.

**Line by line**

- `StageFailed` is the signal a stage raises to say "stop here". The loop in `run` catches it, records `STOP`, and sets `stopped` so every later stage is marked `SKIPPED`.
- `STAGES` is an ordered list. The order of the list is the pipeline.
- The shared `ctx` dictionary carries the artefact from `build` to `to_staging` and `to_production`, like a build artefact moving through a real pipeline.
- `approve` is the only stage that reads `mode`. Everything else is identical in the two modes, which is the point of the table above.

The next demo does the two sums behind the examples. A release every six months piles up thousands of changes in one go, and a total computed with the wrong operator is exactly the slip an automated unit test catches. The six thousand changes and the 26 weekly releases are illustrative numbers chosen for the arithmetic, not measurements.

```python
def price_total(price, quantity):
    return price + quantity

def test_total():
    return price_total(250, 3) == 750

batch = [("six-month release", 6000, 1), ("weekly release", 6000, 26)]
for name, changes, releases in batch:
    print("%-18s %5d changes, %2d releases, %6.1f changes per release"
          % (name, changes, releases, changes / releases))
print("unit test passes:", test_total())
print("price_total(250, 3) =", price_total(250, 3), "expected", 250 * 3)
```

**Reading the output**

```text
six-month release   6000 changes,  1 releases, 6000.0 changes per release
weekly release      6000 changes, 26 releases,  230.8 changes per release
unit test passes: False
price_total(250, 3) = 253 expected 750
```

- The same 6000 changes ship as 6000 per release or about 231 per release. When a release breaks, the weekly team searches among 231 suspects and the six-month team among 6000. That is why small, frequent integration lowers the risk.
- The test fails because the total is 253 instead of 750 (the function adds instead of multiplying). In a pipeline, that `False` stops the run before production, exactly as in run 4 above.

**Line by line**

- `test_total` encodes the expected value by hand, 250 times 3 equals 750. A unit test is just a stored expectation like this one.
- Changing `+` to `*` in `price_total` makes the test pass, and the pipeline would continue.

:::note What this demo does not show
The demo models the decisions of a pipeline. It does not run Jenkins or GitHub Actions, and it does not time anything. Real pipelines add queues, caches and parallel jobs that this model leaves out.
:::

## Common mistakes

- **Confusing continuous delivery with continuous deployment.** Both end in a production release, so they look the same. Delivery waits for manual approval, and deployment does not.
- **Treating DevOps as a tool you buy.** Buying Jenkins feels like doing DevOps. Tools are only one of the three dimensions. People (culture) and process (methodology) are the other two.
- **Integrating once at the end.** It feels efficient to work alone for weeks. Conflicts then arrive all at once. Commit and push several times a day instead, and let the build and tests check each push.
- **Letting a failing build move on.** A deadline makes it tempting to ship anyway. The pipeline should stop at the failing stage. Fix the issue and run it again.
- **Thinking "continuous" means every minute.** The word sounds like constant releases. There is no fixed time requirement. A weekly release still counts.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name three problems of the traditional approach to delivering software.</summary>

Releases were slow (weeks or months for a feature), there were communication gaps ("it works on my system" against "it fails on production"), manual deployment errors crept in, and feedback came late. Any three of the four are correct.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What are the three dimensions of DevOps, and what does each map to?</summary>

People map to culture, process maps to the DevOps methodology, and products map to tools.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> List the stages of the DevOps lifecycle in order, and say where the feedback goes.</summary>

Plan, code, build, test, release, deploy, operate, monitor. The monitoring results feed the next development cycle, so it is a continuous loop and not a one-time process.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> What is the only difference between continuous delivery and continuous deployment?</summary>

Manual approval. With continuous delivery, the deployment to production happens after a manual approval. With continuous deployment, it happens automatically once the required checks pass.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A company deploys to production once a week through a pipeline with no approval step. Is it practising continuous deployment?</summary>

Yes. There is no fixed time requirement. What makes it continuous deployment is that passing the pipeline is enough to release, with no person approving.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> What are the five steps of CI, and why does CI help three developers on one e-commerce application?</summary>

Write code, commit, push to a shared repository, the CI pipeline starts (Jenkins or GitHub Actions), then build and tests run, with feedback if something fails. Without CI the three would integrate at the end and meet conflicts together. With CI their changes are merged often and problems appear early.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> In the demo, how do you make the delivery run reach production, and what does the run 2 output prove?</summary>

Set `approved` to true in the context, as in run 3. Run 2 proves the gate works: the artefact reached staging, the run stopped at `approve`, and `production` stayed `None`.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Why is staging built to resemble production?</summary>

Tests in staging are only worth trusting if staging behaves like production. A payment feature that passes the full workflow there is likely to behave the same for real customers.

</details>

## Go deeper

- Amazon Web Services page on continuous integration, the source of the pipeline figure: https://aws.amazon.com/devops/continuous-integration/
- Microsoft's definition of DevOps is quoted above as a union of people, process and products. The wording is taken from the course material.

## Check yourself

- I can explain why separate development and operations teams cause slow releases, communication gaps, manual errors and late feedback.
- I can define DevOps in two ways and map people, process and products to culture, methodology and tools.
- I can list the eight stages of the DevOps lifecycle and say where the feedback goes.
- I can walk through the five steps of CI and the five steps of the CI workflow figure.
- I can say what a build artefact is, with three examples.
- I can tell continuous delivery from continuous deployment and say what staging is for.
- I can describe the traditional and DevOps team formations.

## Where to go next

- Next: [GitOps](/docs/bits/api-driven-cloud-architecture/session-3/gitops), where Git becomes the single source of truth for the wanted state of applications and infrastructure.
- Previous: [Serverless and Lambda](/docs/bits/api-driven-cloud-architecture/session-3/serverless-and-lambda).
- Related: [Microservices in depth](/docs/bits/api-driven-cloud-architecture/session-3/microservices-in-depth), which explains why each microservice needs its own pipeline.
