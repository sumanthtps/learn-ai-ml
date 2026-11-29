---
id: bits-api-s3-cheatsheet
title: "Session 3 cheatsheet: microservices, serverless, DevOps, GitOps and containers"
sidebar_label: "Cheatsheet"
sidebar_position: 99
slug: /bits/api-driven-cloud-architecture/session-3/cheatsheet
description: "One-page revision sheet for session 3: API-first microservices and pipelines per service, serverless and AWS Lambda, DevOps and CI/CD, GitOps, and containers with Docker and Kubernetes."
tags: [bits, cheatsheet]
---

**In one line.** Small services agree on API contracts and ship through their own pipelines, can run as serverless functions or as containers, and are delivered by DevOps teams whose pipelines and Git-held configuration keep the running system equal to what was approved.

## The session on one page

```mermaid
flowchart TB
  M["1 Microservices in depth<br/>API-first, pipeline per service,<br/>shift back to a monolith"] --> S["2 Serverless and Lambda<br/>FaaS, events, three-part stack,<br/>three drawbacks"]
  M --> D["3 DevOps and CI/CD<br/>people, process, products,<br/>8-stage loop, delivery vs deployment"]
  D --> G["4 GitOps<br/>Git as single source of truth,<br/>desired vs actual state"]
  G --> C["5 Containers, Docker, Kubernetes<br/>image vs container, VM vs container,<br/>pods and nodes"]
  S -. "long-running work" .-> C
  M -. "one container per service" .-> C
```

## Chapter 1: Microservices in depth

### In 30 seconds and the five-team worked example

- Food delivery as a lorry against vans: a monolith ships like one lorry, so one damaged parcel holds everything; microservices are small vans, each with its own driver.
- The vans still need delivery instructions: that is the API contract.
- Price: more vans to manage, and one large video workload found a single lorry cheaper.
- Five teams (customer, restaurant, order, payment, delivery), 3 changes each, payment fails a test:

| | Monolith | Pipeline per service |
| --- | --- | --- |
| Teams released | 0 of 5 | 4 of 5 |
| Changes waiting | 15 | 3 |
| Pipelines to maintain | 1 | 5 |

- In words: independence is bought with more pipelines.

### Recap and application architecture

- Previous session compared cloud-enabled, cloud-based and cloud-native; this chapter moves to microservice-based architecture.
- Application architecture = how the parts are organised, how they communicate and how they work together.
- Food delivery (Swiggy, Zomato): login, registration, restaurant search, ordering, payment processing, delivery tracking, notifications.
- As microservices: order, restaurant, kitchen and delivery services; order talks to accounting; restaurant talks to notification.
- Figure reading: the gateway routes client requests; services follow business capabilities; every service has an API; a service's data is private to it; adapters reach Stripe (payments), Twilio (messaging), AWS SES (email).

### API-first design

- Design the interfaces first, before implementing the services.
- Example: the order service exposes `POST /orders`. Caller sends user ID, restaurant ID, item, quantity. Response (JSON) holds an order ID and a status (confirmed or not confirmed).
- The mobile app needs only the contract (methods `POST`, `GET`, `PUT`, and endpoints), not how the order is processed or stored.
- Benefits:
  - Teams work independently.
  - Services are developed independently.
  - Different services can use different languages.
  - Front end and back end develop in parallel.
  - The same API serves mobile, web or any other client.
- In short: a clear communication contract, loose coupling, independent development.
- Demo: valid request gives `201` with order ID 1001 and status confirmed; a request missing fields gives `400` listing the three missing fields. The client saw only those two shapes.

```mermaid
sequenceDiagram
    participant M as Mobile app
    participant G as API gateway
    participant O as Order service
    participant D as Order database
    M->>G: POST /orders (user, restaurant, item, quantity)
    G->>O: route the request
    O->>D: store the order
    O-->>G: JSON order ID and status
    G-->>M: order ID, status confirmed
```

### CI/CD pipeline: monolith versus microservices

- CI = continuous integration: code changes are automatically built and tested. CD = preparing and releasing those changes.
- Monolith: one build pipeline and one deployable unit; even a payment-only change rebuilds and deploys everything.
- Microservices: **pipeline per service** (payment pipeline, order pipeline, delivery pipeline). Fix a payment bug, redeploy only payment.
- Gain: release velocity and deployment independence. Cost: more pipelines to manage, so operational complexity.

:::note Correction
The pattern "pipeline per service" belongs to microservices. A monolith has a single build pipeline.
:::

```mermaid
flowchart LR
    subgraph MONO["Monolith: one pipeline"]
        direction LR
        M1["Commit from any module"] --> M2["Shared build"] --> M3["All tests"] --> M4["One release"]
        M3 -->|"one test fails"| M5["Release blocked for everyone"]
    end
    subgraph MICRO["Microservices: one pipeline per service"]
        direction LR
        P1["Payment commit"] --> P2["Build, test, image"] --> P3["Deploy payment"]
        O1["Order commit"] --> O2["Build, test, image"] --> O3["Deploy order"]
    end
```

### FTGO: the monolithic hell pipeline

- FTGO is another food ordering application used as the architectural example.
- Monolithic hell = difficulties when a monolith becomes very large and tightly coupled.
- Five teams (customer, restaurant, order, payment, delivery) share code and one pipeline, so a bug in one service blocks everyone's release.
- Four problems: release bottleneck (teams wait for each other), testing complexity (a change can affect unrelated-looking modules), a defect affects the whole application, coordination is difficult.
- A small change means the entire code is rebuilt and retested; with many teams releasing at once, the pipeline is the bottleneck.
- Figure reading: many teams commit to one source repository; the path to production is long; changes queue for manual testing; the application is large, complex, unreliable and hard to maintain.

### The microservices pipeline for the same application

- A separate pipeline per service: order management, restaurant, delivery and so on.
- Stages for one service: 1 build, 2 unit tests, 3 container image, 4 deploy. Same for payment, order, restaurant, delivery, operating independently.
- Fix a restaurant bug: only that service is rebuilt and redeployed, provided interfaces and dependencies stay compatible. Each pipeline still carries compatibility and integration requirements.
- Advantages: faster release, independent deployment, easy rollback of the failing service, better ownership, less risk that unrelated changes block releases.
- Figure reading: small, autonomous, loosely coupled teams, each with its own repository and automated pipeline; services are small, simple, reliable and easy to maintain.

```mermaid
flowchart LR
    A["Code change"] --> B["Build"] --> C["Unit tests"] --> D["Container image"] --> E["Deploy this service"]
    E -->|"failure"| F["Roll back only this service"]
```

### Recent shift back towards a monolith

- Most organisations moved from monolith to microservices, but microservices are not always better.
- Amazon Prime Video workload: moved from microservices and serverless to a more consolidated monolithic architecture, all components in a single process on Amazon EC2 and Amazon ECS. Course material: vastly better cost and scalability, 90 percent lower operational cost.

:::note Not verified
The 90 percent figure is the course material's claim, not checked against the original articles. The lesson, that microservices are a choice with costs and not a rule, is the point.
:::

- Why: microservices create overhead. A video system with services for receive, analyse, check and store that exchange large data pays for: huge network communication cost, extra infrastructure cost, higher latency, more complex monitoring and debugging.
- Combining into one process removed that overhead. It is one workload, not all of Prime Video.
- When to use which:
  - Monolith: small or moderate application, simple deployment, small teams, less distributed overhead.
  - Microservices: large complex system, independent domains, autonomous teams, independent releases, different scaling needs.
  - Choose by requirements.

### More from the course material

- Monolith = composed all in one piece: complex applications with several tightly coupled functions; if all functionality must be deployed together, it is a monolith.
- Limitations: technology barrier (new technology means a rewrite), scalability (only the whole application scales), size (complexity may become unmanageable), difficult to understand (every new joiner learns the whole application: the maintenance project problem).
- Microservices: an architectural style; autonomous, loosely coupled, independently deployable services modelled around a business domain; each focuses on one business capability.
- Single responsibility principle (Robert C. Martin): gather the things that change for the same reasons, separate those that change for different reasons.
- Shopping cart as a monolith, four scenarios:

| Scenario | Problem in a monolith |
| --- | --- |
| Agility | Any change needs the entire code rebuilt (version management) |
| Hybrid technologies | Skills vary (C#, Java, Python) but one technology is forced |
| Fault tolerance | A broken feature such as cart amount debit means rebuild, retest, redeploy of everything |
| Scalability | No selective scaling; new instances of the whole application are needed whenever a feature is added |

- Deployments (course figures, not re-checked): Amazon 23,000 per day, Google 5,500 per day, Netflix 500 per day, Twitter 3 per week.
- Example architecture: service decomposition into back-end services accessed through APIs; client calls the API gateway (common entry point), which routes to the right service; services use APIs or asynchronous messaging; each service may have its own database; capabilities managed independently.
- Market (projection, not verified for this site; source named on the figure is Mordor Intelligence): USD 1.33 billion (2023) to USD 3.72 billion (2028), CAGR 22.88 percent; Asia Pacific fastest growing, North America largest; players IBM, Microsoft, AWS, Tata Consultancy Services, Salesforce.
- Pipeline guidance cited: Microsoft Azure Architecture Center, CI/CD for microservices: a monolith has a single build pipeline where bug fixing delays features; microservices follow one service, one pipeline, giving high release velocity and reliability.

### Chapter 1 demos

- Monolith simulation (payment mode ok, slow, down): slow payment made the order take 0.3 s because the caller waits in the same code path; payment down killed the whole process so even search stopped.
- Three HTTP services on 127.0.0.1 (orders, payment, delivery), order service timeout 0.1 s: slow payment gave "saved as pending" with `TimeoutError` after 0.1 s; payment down gave pending with `URLError`; delivery stayed up. This is fault isolation.
- Cost of the split: a network call that can time out. A pending order with unknown payment needs idempotency keys and compensating transactions; the demo does not implement them.
- Release counting model: monolith 0 of 5 shipped, per service 4 of 5; 15 against 3 changes waiting; 1 against 5 pipelines. It is a counting model, not a measurement, and ignores interface compatibility.

:::tip What is examined (chapter 1)
Explain API-first with `POST /orders`, compare one pipeline with a pipeline per service, describe monolithic hell with five teams, and say when a monolith is the better choice.
:::

## Chapter 2: Serverless computing and AWS Lambda

### In 30 seconds and the big picture

- Taxi against owning a car: you pay for the ride, not the garage. You hand over a function, the provider starts it on an event, runs it, stops it.
- Whole idea in one line: the developer writes business logic, the provider handles infrastructure.
- Flow: user or application makes a request or generates an event, the cloud provider triggers the serverless function, data is stored.

### Serverless computing

- Next after microservices: running applications without directly managing servers.
- Serverless does not mean no servers; the provider manages the underlying infrastructure.
- Upload the Python function to AWS Lambda; AWS executes it when needed.
- Names: AWS Lambda, GCF (Google Cloud Functions), Azure Functions, all function as a service (FaaS).
- Definition: a deployment paradigm that lets applications run on demand, consuming only the resources needed to execute them; build and run without managing infrastructure; developers focus on the core product.
- Figure reading: business logic and API belong to the customer; messaging and orchestration, storage and databases, compute and physical infrastructure are the "serverless everything" layers handled by the provider.

### How a request becomes a function call

- Request or event goes to the cloud provider, which calls the function (the code is triggered), result is stored data.
- Online form example: a customer submits a form, a Lambda function validates the data and saves it to the database.
- Developer writes business logic; AWS handles infrastructure.

### Thumbnails from image uploads

- Traditional: a server runs all day checking for uploads and consumes resources even when nobody uploads.
- Serverless: upload event triggers a cloud function, which makes a thumbnail or medium-sized image, stores it, and completes. Nothing consumes resources when nobody uploads.
- Figure reading: input source (S3 bucket), trigger (new image), Lambda function, output (resized image in another S3 bucket).

### Why it is called function as a service

- The developer uploads individual functions, each executing in response to events.
- Gains: reduced infrastructure management, automatic scaling, usage-based pricing.
- Event-driven: execution begins when a particular event occurs, so serverless is also called event-driven.

### AWS serverless services

| Group | Service | What it does |
| --- | --- | --- |
| Compute | AWS Lambda | Executes code, for example processing an order |
| Compute | AWS Fargate | Runs containers without managing servers |
| Data stores | Amazon S3 | Stores objects, for example uploaded images |
| Data stores | Amazon DynamoDB | Stores NoSQL data, for example customer details |
| Data stores | Aurora Serverless | Serverless relational database |
| Integration | Amazon SNS | Sends notifications |
| Integration | Amazon SQS | Queue that processes orders asynchronously |
| Integration | AWS Step Functions | Coordinates workflows such as a multi-step order process |
| Integration | Amazon API Gateway | Exposes HTTP APIs and takes application requests |

- Figure reading: serverless is more than compute, it also covers storage and integration. The figure also lists EventBridge and AppSync in the integration band.
- Most used when building: S3, SNS, SQS, Step Functions, DynamoDB.
- Online shopping: customer orders in a mobile app, request reaches API Gateway, which invokes Lambda; Lambda saves details in DynamoDB; an event triggers more processing such as a notification. A serverless application integrates several managed services; it is not just Lambda.

### AWS Lambda in five steps

- Lambda is a compute service that executes code in response to events.

```mermaid
flowchart LR
  W["1 Write function<br/>event in, response out"] --> U["2 Deploy to Lambda"]
  U --> T["3 Configure trigger<br/>HTTP, S3, schedule, queue"]
  T --> X["4 AWS runs the function<br/>environment and code"]
  X --> B["5 AWS measures usage<br/>requests and duration"]
```

- Step 1: the function receives an event and returns a response (any Python function that takes the event and returns a response).
- Step 2: deploy to Lambda; languages include Python, Java and Go.
- Step 3: configure a trigger that decides when it executes: HTTP request to API gateway, file uploaded to S3, scheduled event, messages arriving.
- Step 4: AWS provides the execution environment and runs the code.
- Step 5: AWS measures usage; charges depend on the number of requests and execution duration, subject to the pricing model and free tier. Other services charge separately; Lambda configuration can add cost.
- Figure reading: your code, event sources (S3, API Gateway, DynamoDB, SNS, Kinesis, CloudFront, SES, CloudTrail, mobile app), Lambda, copies running in parallel, you pay for what ran.
- Image example as event-driven workflow: upload saved to S3 is the event; Lambda creates and stores the thumbnail; hence function as a service.

### The serverless stack

- Three components: compute service, database service, HTTP gateway.
- Compute = Lambda: runs application code and business logic (for example total price of an order).
- Database = DynamoDB (NoSQL) or RDS (managed relational); stores customer names, order details, payment status. Serverless configurations exist for some relational workloads too.
- HTTP gateway = Amazon API Gateway: receives HTTP requests and routes them: `GET /product` to the product service, `GET /order/1234` retrieves order 1234.
- Client (web or mobile) sends an HTTP request to API Gateway, then Lambda, which stores data in DynamoDB or another database.
- Lambda is the main compute candidate: integrates with many AWS services, forms the basis of serverless solutions with API Gateway, DynamoDB and RDS, supports many popular languages and runtimes.

```mermaid
flowchart LR
  C["Client<br/>web or mobile app"] -->|"HTTP request"| G["API Gateway<br/>routing"]
  G --> L["Lambda<br/>business logic"]
  L --> D[("Database<br/>DynamoDB or RDS")]
  D --> L
  L --> G
  G -->|"HTTP response"| C
```

### The employee API demo

- Lambda (GET function and POST function) as compute, DynamoDB as database, API Gateway as gateway. Fiddler inspects and tests HTTP traffic.
- Store (POST): `POST /employees` with employee ID, name, department; API Gateway invokes the POST Lambda, which writes to DynamoDB.
- Retrieve (GET): `GET /employee/1234`; API Gateway invokes the GET Lambda, which queries DynamoDB and returns the details.
- Roles: API Gateway receives, Lambda processes, DynamoDB stores.
- Demo output: POST gives 201 and stores one row; GET 1234 gives 200; GET 9999 gives 404 from the function; DELETE gives 404 "no route" from the gateway before any function runs.

### Drawbacks of serverless deployment

- Three drawbacks: long-running work, vendor lock-in, cold start.
- Long-running: Lambda has execution time limits and a managed runtime, with no control over the environment. A computation running for many hours does not suit one invocation. Use containers or virtual machines.
- Vendor lock-in: dependence on one provider's technology. Lambda, API Gateway, DynamoDB and AWS IAM (identity and access management) together make a move to Azure require changes to code, configuration and infrastructure, raising migration cost and effort.
- Cold start: Lambda initialises a new execution environment before running. Cold path: initialise environment, load code (runtime), execute. Warm path: reuse environment, execute. Cold adds latency.
- Keep-alive: a container is typically kept for about 30 to 45 minutes; a request finding no warm container gets a new one (cold start).

:::warning Keep-alive time is not a guarantee
The course material gives 30 to 45 minutes. The provider can change how long it keeps a container, and the documentation does not promise a fixed time. Design as if any call may be cold.
:::

:::note Added for this site
Lambda keeps no memory between calls that you can rely on, so shared data such as an order or an employee record belongs in an external store such as DynamoDB, S3 or RDS. A warm container may keep values in memory, which makes in-memory state look as if it works until the next cold start.
:::

```mermaid
flowchart LR
  R["Request arrives"] --> Q{"Warm environment<br/>available?"}
  Q -->|"yes: warm start"| X["Execute function"]
  Q -->|"no: cold start"| I["Initialise environment"]
  I --> C["Load code and runtime"]
  C --> X
```

### Chapter 2 demos

- Dispatcher without reuse: 4 events give 4 cold starts (c1 to c4), every container counter is 1, yet fetches still return 200 because the order lives in the external `DATABASE`.
- With reuse: 1 cold start and 3 warm; counter climbs to 4 (a warm container does keep memory).
- Order `o9` returns 404 in both runs: the store has no such order, the function did not fail.

:::tip What is examined (chapter 2)
Multiple choice on the main advantage (less manual server management), the stack parts (compute, database, HTTP gateway; a virtual machine service is not one), Lambda's role (compute), the drawbacks (vendor lock-in) and what a cold start is (a new container because no warm one exists).
:::

## Chapter 3: DevOps and CI/CD

### In 30 seconds, need for DevOps

- Restaurant where the cook never meets the waiter, against one kitchen with a shared goal. CI/CD is the automatic conveyor belt: every change is checked at once, so mistakes are small, found early and cheap.
- DevOps = development plus operations, with better collaboration and automated delivery. Objective: release faster, more reliably, with continuous feedback.
- Traditional workflow: developers write code and send it to testing, testing finds defects and sends them back, operations deploys, a deployment problem goes back to developers. Every hand-over adds delay, a communication gap and manual errors.
- Four real problems: releases are slow (weeks or months), communication gaps ("works on my system" against "fails on production"), manual deployment errors, late feedback.
- DevOps shares responsibility: the team develops, builds, tests, releases, deploys, monitors and feeds back, giving continuous improvement.
- Figure reading: business wants enhancement with agility and stability; development wants change agility, operations wants change stability. Agile fixes the gap between business and development; DevOps fixes the gap between development and operations; the wall of conflict sits between development and operations.

### DevOps definition

- Definition 1: aligning IT development and maintenance operations with better communication.
- Definition 2 (Microsoft): "union of people, process, and products to enable continuous delivery of value to the customers".

| Dimension | Maps to | Meaning |
| --- | --- | --- |
| People | Culture | Developers, testers, operations engineers and others collaborate instead of blaming |
| Process | DevOps methodology | How software is developed, tested, released, maintained: CI, continuous delivery, automated testing, infrastructure as code |
| Products | Tools | Git (version control), Jenkins and GitHub Actions (CI/CD), Docker (containers), Kubernetes (orchestration), Prometheus and Grafana (monitoring) |

:::tip What is examined
The definition in both forms, and mapping people, process and products to culture, methodology and tools.
:::

### DevOps dimensions

- Three: people (who does the work and shares responsibility), process (workflows and automation), products or tools.
- Figure reading: overlaps are named scale, share and automate; where all three meet is a win. All three must work together.

### DevOps process (the lifecycle loop)

- A continuous loop with continuous feedback. Dev half: plan, code, build, test. Ops half: release, deploy, operate, monitor.
- Supporting practices around it: source code, version control, infrastructure as code, provisioning, configuration management, automation, quality control, CI and continuous delivery or deployment, visualisations, logging, virtualisation, containerisation.
- Plan (which features or fixes), code (write the code), build (source into executable or deployable artefacts), test (automatic verification), release (prepare and approve a version), deploy (into the target environment), operate (keep it running, manage operational needs), monitor (logs, performance, failures).
- Monitoring results feed the next cycle: it is not a one-time process.

```mermaid
flowchart LR
  PL["Plan"] --> CO["Code"] --> BU["Build"] --> TE["Test"]
  TE --> RE["Release"] --> DE["Deploy"] --> OP["Operate"] --> MO["Monitor"]
  MO -->|"feedback to<br/>next cycle"| PL
```

### CI/CD practices in DevOps

- CI, continuous delivery and continuous deployment: DevOps practices for short cycles between merging source changes and updating applications.
- Goals: reduce costs, save time, mitigate risk by delivering in small pieces.
- Why short cycles: a six-month release holds thousands of changes and a break is hard to trace; frequent small changes are easier to validate. Release time falls, bugs are found earlier, deployment risk is lower, feedback improves.
- Figure reading (all three automated): CI = code changes, build, unit tests, deploy to staging. Continuous delivery = those plus acceptance tests, manual approval, deploy to production, smoke tests. Continuous deployment = delivery without manual approval.
- Automation (the core): a push to GitHub makes the tool download the latest code, install dependencies, compile and build, run unit tests, run extra quality checks, create an artefact, deploy to a testing environment. All checks pass: eligible for production. A test fails: the pipeline stops and reports.
- Shopping example: total = price times quantity; a wrong calculation is caught by an automated unit test before production.

### Continuous Integration (CI)

- Developers regularly commit and push local changes to a shared repository such as Git, usually several times a day. They may run unit tests locally before each commit.
- The CI service builds and runs unit tests on new changes to catch errors immediately.
- Five steps (three developers on login, product and payment modules): 1 write code, 2 commit, 3 push to the shared repository, 4 CI pipeline starts (Jenkins or GitHub Actions detects the change), 5 build and tests run, with feedback if something fails.
- Why: without CI, developers integrate only at the end and meet conflicts together.
- CI workflow figure, five numbered steps: 1 check out code from source control, 2 commit changes, 3 CI server starts a build, 4a clean build triggers unit and integration tests, 4b failure notifies the developer of the build failure, 5 developer notified of test results.
- Build artefact = output of the build: `.jar` for Java, compiled files for a web app, Docker image for a containerised app. CI ends with built and validated code; production is handled by delivery or deployment.

```mermaid
flowchart LR
  A["Developer commits<br/>and pushes to Git"] --> B["CI server<br/>starts a build"]
  B --> C["Compile and package"]
  C --> D["Automated tests"]
  D -->|"pass"| E["Artefact ready<br/>for next stage"]
  D -->|"fail"| F["Developer notified<br/>to fix"]
  F --> A
```

### Continuous Delivery and Continuous Deployment

- Continuous delivery extends CI: changes are prepared for production and can be deployed whenever the release is approved.
- Steps: 1 commit, 2 CI build and automated tests, 3 artefact to staging, 4 integration, acceptance, load or end-to-end tests, 5 ready for release, authorised personnel approve.
- Staging = a test environment designed to resemble production. Example: a new payment feature is tested end to end in staging before real customers.
- Continuous deployment extends delivery: changes are released to production automatically. The only difference is manual approval.
- Example: a minor bug fix is committed, built, tested and deployed automatically if all checks pass.
- The "CD" in CI/CD can mean either.
- No fixed time requirement: there is no required interval. A company deploying once a week can still practise continuous deployment.

| | Continuous Integration | Continuous Delivery | Continuous Deployment |
| --- | --- | --- | --- |
| Build and unit tests | Automatic | Automatic | Automatic |
| Staging with advanced tests | Staging deploy only | Automatic | Automatic |
| Production release | None | After manual approval | Automatic, no approval |

:::tip What is examined
Tell continuous delivery from continuous deployment. The only difference is the manual approval before production.
:::

### CI/CD pipeline and team formation

- A pipeline is a series of automated steps to build, test and deliver a new version. Login feature example: 1 commit to Git, 2 build and unit tests, 3 integration tests may run, 4 deployable artefacts created, 5 deployed to staging, 6 after approval deployed to production and monitored.
- A failing test must stop the build from reaching the next stage; the developer fixes it and runs the pipeline again.
- Figure reading: source control, build, staging, production; the figure comes from the Amazon Web Services page on continuous integration.
- Traditional model: IT split into Development, Quality and Operations, which can delay when priorities conflict. DevOps model: Team 1, 2 and 3, each cross-functional (developers, testers, operations specialists) and collectively responsible for delivering and operating the software.

### Chapter 3 demos

- Toy pipeline (stages test, build, staging, approve, production; shared `ctx` carries the artefact):
  - Deployment mode, tests pass: all 5 pass, `app-1.0.jar` in production.
  - Delivery, not approved: stops at `approve`, production is `None`.
  - Delivery, approved: only the `approved` flag differs, production reached.
  - A test fails (`t_total`): build, staging, approve and production are all SKIPPED.
- Arithmetic (illustrative numbers): 6000 changes as 1 release is 6000 per release, as 26 releases about 231 (230.8). The wrong-operator test: `price_total(250, 3)` gives 253 against expected 750, so the unit test fails and the pipeline stops.
- The demo models decisions only, not Jenkins or GitHub Actions, and does not time anything.

## Chapter 4: GitOps

### In 30 seconds and the idea

- One master recipe book: if a cook adds extra salt, the head chef notices the dish no longer matches the book and corrects it. Book = Git repository, cooks = servers and containers, head chef = GitOps controller.
- You edit the recipe, someone reviews it, the controller changes the kitchen to match. Every edit is in Git, so you see who changed what and can go back.
- GitOps builds on DevOps. Git is the version control behind the whole delivery process: "DevOps at its best, with version control".
- Git records what changed, when, and the previous version of a file. GitOps uses these capabilities to manage the deployed application and infrastructure.

### Worked example: the three replicas

1. The YAML file has `replicas: 3` under `spec`.
2. Git records desired state = 3.
3. Kubernetes starts the copies, actual = 3, nothing to do.
4. Someone changes the system to 2, actual = 2.
5. Controller compares desired 3 and actual 2: $3 - 2 = 1$ missing replica.
6. Controller restores 3.

- In words: whatever anyone does to the running system, the controller returns it to Git's number.

### Where the term comes from and the definition

- Coined in 2017 in a series of blogs by Alexis Richardson, co-founder and CEO of Weaveworks; used in the cloud-native and Kubernetes communities; a set of principles and best practices.
- Definition: a set of best practices and principles for managing applications and infrastructure configurations, using Git as the single source of truth for declarative configuration and version control.
- Developer-centric: edit a file, open a request, get it reviewed, merge it, with fully automated pipelines or workflows.

| Key word | Meaning |
| --- | --- |
| Single source of truth | Desired configuration lives in Git and nowhere else; a manual change to 2 is put back to 3 |
| Declarative configuration | Specify the result (`replicas: 3`), not the steps |
| Version control | Changes can be reviewed and previous versions restored |
| Automated pipelines or workflows | Tools apply approved changes to the target environment |

- Together: Git as the source of truth for declarative configuration, including infrastructure, with automated and auditable deployment (auditable = see who changed what, and when).

| Style | You write | Example |
| --- | --- | --- |
| Imperative | Every step | Start replica 1, 2, 3 |
| Declarative | The result | `replicas: 3` |

### Other definitions

| Source | In one phrase |
| --- | --- |
| Original description (2017) | Best practices and principles, Git as single source of truth for declarative configuration |
| Atlassian | Code-based infrastructure and operational procedures that rely on Git as a source control system |
| GitLab | DevOps practices (version control, collaboration, compliance, CI/CD) applied to infrastructure automation |

- Recognise them, do not memorise word for word. Further viewing: "What is GitOps and How it Works", a 10-minute video.

### Why GitOps is useful

- Changes are traceable, teams can review before deployment, rollbacks are easier because history exists, configuration drift can be detected.

### Architecture, desired state and actual state

- Flow figure: 1 create a pull or merge request against main, 2 run CI, 3 approve the changes, 4 run CD, deploy to an environment such as Kubernetes or AWS.
- Nutshell figure: infrastructure as code, configuration management and application code sit in Git (source of truth for declarative code); an update triggers a pipeline that runs tasks until the runtime environment matches.
- Desired state = what Git says. Actual state = what is running. A manual deployment change is also restored.
- Configuration drift = the gap between the actual environment and the approved configuration.

:::tip What is examined
Define GitOps in your own words, name the four key ideas, explain desired state, actual state and drift with the three-replicas example, and give an example tool for each tooling type.
:::

### GitOps tooling

| Tooling type | Example |
| --- | --- |
| Git code repository | Git |
| Git management tool | Bitbucket, GitHub, GitLab |
| Continuous integration tool | CircleCI, Jenkins, Jenkins X, GitHub Actions |
| Continuous delivery tool | ArgoCD, FluxCD, Spinnaker |
| Container registry | Docker Hub, AWS ECR, GHCR |
| Infrastructure provisioning | AWS CloudFormation, Pulumi, Terraform, AWS SAM |
| Configuration manager | Ansible, Chef, Puppet, Helm charts (specific to Kubernetes) |
| Container orchestration | Kubernetes, Nomad |

:::note Added for this site
The arrows in the tool-chain figure are a teaching simplification. ArgoCD, FluxCD and Spinnaker deliver an application to the cluster, so they sit between the container registry and Kubernetes. A real setup can have more than one path.
:::

### Chapter 4 demos

- Three replicas by hand: start in sync at 3; someone sets 2, restored to 3; someone sets 5, restored to 3 (the rule is "restore the desired number", not "add replicas"); then in sync again.
- Reconcile loop over a system: cycle 1 finds 4 differences (api replicas, missing cache, leftover old-job, old web image) and fixes all; cycle 2 finds 0; a manual change sets api to 5 replicas; cycle 3 finds 1 and sets it back to 2; final `in sync: True`.
- `dict(want)` copies the desired entry so the two states never share one object; without it a manual change would also edit desired state and hide the drift.

:::note Added for this site
The demos are a toy. A real controller reads desired state from a Git repository and actual state from the Kubernetes API, but the compare-act-repeat loop is the same. Nothing here was run against a real cluster.
:::

## Chapter 5: Containers, Docker and Kubernetes

### In 30 seconds, the big picture and the idea

- A singer who finds the microphone broken at one concert and the speakers at the next buys his own and carries them. A container does that for software: the application brings its own libraries, runtime and settings.
- Containerisation packages one application (Docker). Orchestration manages many packages (Kubernetes). Both are used in cloud-native architecture.
- On a laptop the dependencies are installed so it works; on a fresh server one library may be missing. The code did not change, the environment did.

### Worked example

1. Without containers, 3 servers need 3 runtimes $+$ 3 Flask installs $+$ 3 config files $= 9$ manual installs, any of which can differ.
2. With a container: 1 image build holds code, runtime, Flask and config.
3. Each of 3 servers runs `docker run app-name`: 3 identical starts from 1 image.
4. At scale: 10 login $+$ 20 order $+$ 5 payment $+$ 6 delivery $= 41$ containers for Kubernetes to keep alive.

- In words: package once, run many times, let a manager hold the count.

### The singer analogy

- Concert 1: microphone does not work. Concert 2: speakers do not work. A talented singer cannot perform when the venue's equipment fails. He invests in his own microphone and speakers and takes them everywhere, so his setup is consistent.
- Software mapping: singer = application, microphone and speakers = dependencies (libraries, packages, language runtime, required packages, config files, specific versions).
- Containers package the application with all its dependencies, so it is portable across compatible environments and environment-related problems drop.

:::note Correction
The second concert is plainly: the speakers do not work.
:::

### What are containers

- A software container is a standardised package: software code, runtime, system tools, system libraries and settings in a single container.
- Container-based deployment is favoured for microservices.
- Python web app example: runtime, Flask, packages, config files. Without containers each server needs them installed by hand; with a container they are one image that runs in different environments.
- A container shares the host operating system kernel instead of a full guest OS, so it is lightweight compared with a VM.
- Fit with microservices: each service is packaged and deployed independently (login container A, payment container B, order container C), each with its own dependencies.

### Docker

- A popular container technology: lightweight (fewer resources than a VM, shares the host kernel), portable (build on a development machine, push to a registry, run in the cloud), self-sufficient (application and dependencies together).
- Figure reading, bottom up: infrastructure, operating system, Docker container engine, then App I to App N, each with its own dependencies.
- Three inputs: code (what the developer writes), binaries (executables and compiled components, for example a JAR or a native library) and dependencies (external libraries, packages, runtime components). Output: the application bundle.
- Docker packages them into an **image** (template with application files and dependencies); a **container** is the running instance made from the image.

```mermaid
flowchart LR
  S["Code, binaries,<br/>dependencies"] -->|"docker build -t app-name ."| I["Image<br/>(template)"]
  I -->|"docker run app-name"| R["Container<br/>(running instance)"]
  R -->|"docker ps"| L["List of<br/>running containers"]
```

:::note Added for this site
The Docker commands were not run on this machine because no Docker engine was available. They follow the standard Docker command line. The `.` at the end of `docker build` means "use the current folder as the build context".
:::

### Virtual machines versus containers

- VM: a software-based computer with its own guest OS, using a hypervisor to share physical hardware; each VM has its own application, libraries and guest OS.
- Container: application plus dependencies sharing the host OS, no complete guest OS. Lightweight, faster start-up, more process-level isolation, lower resource usage. A VM's resource usage is always higher and start-up slower.

| | Virtual machine | Container |
| --- | --- | --- |
| Operating system | One guest OS per VM | Shares the host OS kernel |
| Layer between app and hardware | Hypervisor | Container engine (Docker) |
| Start-up | Slower | Faster |
| Resource usage | Higher | Lower |
| Isolation | Whole machine | Process level |

:::note Added for this site
The course material gives no sizes or timings for containers against VMs. None were measured, so no such numbers appear.
:::

### Kubernetes (K8s)

- A container orchestration tool for applications and services on a container platform like Docker. Developed by Google labs, later donated to the CNCF. Open source, written in Golang (Go). Manages deployment, scaling and operation of application containers.
- Orchestration = coordinating many containers: 10 login, 20 order, 5 payment, 6 delivery containers are too many to manage by hand.
- Five things it does:
  - Deployment management: deploys containers per your configuration.
  - Scaling: more or fewer replicas (identical copies), for example 5 normally and 10 when traffic rises; manual or automatic on configured metrics.
  - Self-healing: restarts or replaces a crashed container.
  - Load balancing: spreads traffic across replicas.
  - Rolling updates: replaces old replicas with new ones.
- Pod = smallest deployable unit, usually one main container; containers in a pod share networking and storage. A cluster has a control plane and worker nodes; worker nodes hold the pods.

### Uptime for VMs and containers

- VM observed for 100 hours and down for 2: uptime 98 hours, 98 percent. Question: is it running, reachable and responding correctly, including at boot, shutdown or failure?
- Container: status of each container and health of the application. Four replicas with three healthy: the application is still available. Both container health duration and application accessibility count.
- The base of the metric shifts from how long the hardware runs to how long the service is available.

:::tip What is examined
A VM carries a guest OS and uses a hypervisor, a container shares the host kernel and is lighter and faster to start. Name what Docker packages (code, binaries, dependencies), image against container, and the five Kubernetes functions.
:::

### Chapter 5 demos

- Mini cluster (2 nodes, declared login 2, order 3): step 1 deploy starts 5 pods (node-1 gets 3, node-2 gets 2, least busy node first); step 2 kills one order pod leaving 2; step 3 self-healing starts exactly one (`order-6`); step 4 scale to 5 starts 2; step 5 scale to 2 stops 3. Final total pods 4, available order pods 2.
- Uptime demo: VM 98 hours, 98.0 percent; 3 of 4 replicas healthy gives 75 percent replica health yet the application is available; all replicas down means unavailable.
- The simulation has no real containers, health checks or networking.

### What comes next in the course

- Sessions 1 to 3 are basics. From session 4: APIs for machine learning and LSTMs; then NLP, computer vision, speech recognition, small and large language models; RAG in sessions 10 and 11; last, APIs for IoT and data analytics.

## Formulas and numbers to remember

```text
changes waiting (monolith)  = teams x changes per team
changes per release         = changes / releases
replica gap                 = desired - actual
uptime                      = hours running / total hours
containers to manage        = sum of containers per service
```

In words: a shared pipeline holds every team's changes; smaller, more frequent releases mean fewer suspects; a controller acts on the gap between wanted and running; count uptime at the application, not the machine.

Worked example: 5 teams $\times$ 3 changes $= 15$ waiting, against 3 with a pipeline per service. 6000 changes in 26 releases is about 231 per release. Desired 3, actual 2 gives a gap of 1. A VM up 98 of 100 hours has 98 percent uptime. $10 + 20 + 5 + 6 = 41$ containers.

| Item | Number |
| --- | --- |
| Five-team release | 0 of 5 against 4 of 5 shipped; 15 against 3 waiting; 1 against 5 pipelines |
| Monolith limitations | 4 (technology barrier, scalability, size, difficult to understand) |
| Cart scenarios | 4 (agility, hybrid technologies, fault tolerance, scalability) |
| Pipeline stages per service | 4 (build, unit tests, container image, deploy) |
| Prime Video | 90 percent operational cost cut (course claim, not verified) |
| Deployments (course figures) | Amazon 23,000 a day, Google 5,500 a day, Netflix 500 a day, Twitter 3 a week |
| Market (projection) | USD 1.33 billion (2023) to USD 3.72 billion (2028), CAGR 22.88 percent |
| Pending order timeout | 0.1 s, against a 0.3 s slow payment |
| Lambda steps | 5 (write, deploy, trigger, execute, measure) |
| Serverless stack | 3 parts (compute, database, HTTP gateway) |
| Serverless drawbacks | 3 (long-running work, vendor lock-in, cold start) |
| Lambda keep-alive | 30 to 45 minutes, course figure, not guaranteed |
| Dispatcher demo | No reuse 4 cold; reuse 1 cold, 3 warm |
| Employee demo responses | 201, 200, 404, 404 |
| DevOps dimensions, lifecycle | 3 dimensions; 8 stages |
| CI steps | 5 steps; workflow figure steps 1 to 5 with 4a and 4b |
| Six-month against weekly | 6000 per release against about 231 (illustrative) |
| GitOps term | 2017, Alexis Richardson, Weaveworks |
| GitOps key words | 4 |
| Reconcile demo | 4, then 0, then 1 difference; final in sync True |
| Kubernetes functions | 5 (deployment, scaling, self-healing, load balancing, rolling updates) |
| Kubernetes example | 10 login, 20 order, 5 payment, 6 delivery containers; 5 replicas to 10 |
| Singer analogy | 2 concerts, microphone then speakers |
| Uptime example | 100 hours, 2 down, 98 percent; 3 of 4 replicas healthy |
| Mini cluster | 5 pods deployed, 1 healed, final 4 pods total |
| Course | RAG in sessions 10 and 11; ML APIs from session 4 |

## Flows and diagrams

### DevOps lifecycle and CI to deployment

```mermaid
flowchart LR
  A[Code change] --> B[Build]
  B --> U[Unit tests]
  U --> ST[Deploy to staging]
  ST --> AT[Acceptance tests]
  AT --> AP{"Manual approval?"}
  AP -- "yes: continuous delivery" --> P[Deploy to production]
  AP -- "none: continuous deployment" --> P
  P --> SM[Smoke tests]
```

### GitOps reconcile loop

```mermaid
flowchart LR
  G["Git<br/>desired state"] --> D{"Actual differs?"}
  D -- "yes" --> A["Create, update<br/>or delete"]
  A --> R[Runtime environment]
  D -- "no" --> W[Compare again]
  R --> D
```

### GitOps tool chain

```mermaid
flowchart LR
  T1["Git<br/>GitHub, GitLab, Bitbucket"] --> T2["CI<br/>Jenkins, CircleCI,<br/>GitHub Actions"]
  T2 --> T3["Container registry<br/>Docker Hub, ECR, GHCR"]
  T3 --> T4["CD<br/>ArgoCD, FluxCD, Spinnaker"]
  T5["Provisioning<br/>Terraform, CloudFormation"] --> T6["Kubernetes<br/>orchestration"]
  T4 --> T6
```

### Kubernetes reconcile and cluster

```mermaid
flowchart LR
  W["You declare:<br/>order = 5 replicas"] --> K["Kubernetes compares<br/>wanted with running"]
  K -->|"fewer running"| S["Start more"]
  K -->|"more running"| T["Stop extra"]
  K -->|"a container crashed"| H["Replace it"]
  S --> K
  T --> K
  H --> K
```

### VM against container stack

```mermaid
flowchart TB
  subgraph VMs
    direction TB
    V1["VM: app + libraries + guest OS"]
    V2["VM: app + libraries + guest OS"]
    H["Hypervisor"]
    V1 --> H
    V2 --> H
    H --> HW1["Infrastructure"]
  end
  subgraph Containers
    direction TB
    C1["Container: app + libraries"]
    C2["Container: app + libraries"]
    E["Docker engine"]
    O["Host OS"]
    C1 --> E
    C2 --> E
    E --> O
    O --> HW2["Infrastructure"]
  end
```

### Choosing monolith or microservices

```mermaid
flowchart TD
    Q["Choose by requirements"] --> S{"Small or moderate app,<br/>small team, simple deployment?"}
    S -->|"yes"| MONO["Monolith: simpler, less distributed overhead"]
    S -->|"no"| L{"Large system, independent domains,<br/>autonomous teams, different scaling?"}
    L -->|"yes"| MS["Microservices: accept distributed complexity and cost"]
    L -->|"no"| R["Re-check the requirements"]
```

## Compare and choose

### Monolith against microservices

| | Monolith | Microservices |
| --- | --- | --- |
| Pipeline | One shared build pipeline | One per service |
| Release | One failing change blocks everyone | Only the failing service is held back |
| Scaling | Whole application | Selective, per service |
| Technology | One technology for all | Hybrid technologies possible |
| Best for | Small or moderate app, small team, simple deployment | Large system, independent domains, autonomous teams |
| Cost | Technology barrier, size, hard to understand | More pipelines, network calls, monitoring, debugging |

### Serverless against a server you run, and against containers

| | Server running all day | Serverless function | Container or VM |
| --- | --- | --- | --- |
| Idle time | Consumes resources | Nothing runs between events | Runs until stopped |
| Scaling | You manage it | Automatic, copies in parallel | Orchestrator such as Kubernetes |
| Pricing | While running | Requests and duration | Resources used |
| Long jobs | Fine | Poor fit, time limits | Fits |
| Environment control | Yours | None, managed runtime | Yours |

### Delivery against deployment

| | Continuous delivery | Continuous deployment |
| --- | --- | --- |
| Ready to release | Yes | Yes |
| Production step | After manual approval | Automatic once checks pass |
| Example | New payment feature approved by a manager | Minor bug fix released on its own |

### Traditional against DevOps teams

| | Traditional | DevOps |
| --- | --- | --- |
| Teams | Development, Quality, Operations | Team 1, 2, 3, each with all roles |
| Responsibility | Per function, hand-overs | Collective |
| Gap | Wall of conflict between change and stability | Removed by shared goals and automation |

### Imperative against declarative, VM against container

| | Imperative | Declarative |
| --- | --- | --- |
| You write | Every step | The result |
| Example | Start replica 1, 2, 3 | `replicas: 3` |

| | Virtual machine | Container |
| --- | --- | --- |
| OS | Guest OS per VM | Shares host kernel |
| Layer | Hypervisor | Container engine |
| Start-up and weight | Slower, heavier | Faster, lighter |
| Uptime question | Is the machine running? | Is the application healthy? |

## Traps and common mistakes

- "Pipeline per service is how a monolith works" → a monolith has one pipeline; the pattern belongs to microservices.
- Microservices are always better → one video workload moved back to a single process; choose by requirements.
- One service fix means nothing else is checked → interfaces and dependencies must stay compatible, so integration tests remain.
- The client must know how orders are stored → API-first: the client needs only the contract.
- More pipelines mean less work → they are more to manage, which is operational complexity.
- "Serverless means no servers" → the provider manages them.
- State kept inside the function → works on a warm container, vanishes at a cold start; use DynamoDB, S3 or RDS.
- One Lambda invocation for hours of work → execution time limits; use containers or VMs.
- Lambda is the whole serverless application → the stack also needs a database service and an HTTP gateway.
- Ignoring lock-in and cold starts → two of the three drawbacks; keep-alive is not a guarantee.
- Delivery and deployment confused → only manual approval differs.
- DevOps as a tool you buy → people, process and products.
- Integrating once at the end → conflicts arrive together; push several times a day.
- A failing build allowed to move on → the pipeline must stop and report.
- "Continuous" means every minute → no fixed interval; weekly still counts.
- Fixing production by hand under GitOps → the controller reverts it; change Git.
- GitOps is only using Git → it needs all four ideas.
- Writing steps instead of the result → declarative states `replicas: 3`.
- A tool equals GitOps → the tools work together around one source of truth.
- Ignoring drift because the app still works → 2 replicas against Git's 3 may fail under load.
- A container is a small VM → it shares the host kernel; think package, not machine.
- Image and container are the same → image is the template, container the running instance.
- "Works on my laptop" means it works everywhere → package the dependencies.
- Measuring container uptime like VM uptime → measure application health: 3 healthy of 4 is still up.
- Docker and Kubernetes are rivals → Docker builds and runs a container; Kubernetes manages many.

## Likely questions

<details>
<summary><strong>Q1.</strong> What does API-first design mean, and what is the contract for the order service?</summary>

Design the interfaces before implementing the services. For the order service the contract is `POST /orders` with user, restaurant, item and quantity in, and an order ID and status out. It gives loose coupling and independent development.

</details>

<details>
<summary><strong>Q2.</strong> Five teams share one monolith pipeline and one introduces a bug. What happens?</summary>

The shared code and pipeline mean the bug blocks everyone's release: release bottleneck, testing complexity, a defect affecting the whole application and difficult coordination. This is monolithic hell.

</details>

<details>
<summary><strong>Q3.</strong> What are the stages of one microservice pipeline, and the price of having one per service?</summary>

Build, unit tests, container image, deploy; on failure only that service is rolled back. The price is more pipelines to manage, so operational complexity.

</details>

<details>
<summary><strong>Q4.</strong> Why did a video workload move back to one process, and when is a monolith the better choice?</summary>

Chatty services paid for network communication, extra infrastructure, higher latency and harder monitoring. The 90 percent saving is a course claim, not verified. A monolith suits a small or moderate application, simple deployment and small teams.

</details>

<details>
<summary><strong>Q5.</strong> Name the four limitations of a monolith.</summary>

Technology barrier, scalability, size, difficult to understand.

</details>

<details>
<summary><strong>Q6.</strong> Which is NOT part of a serverless stack: compute, database, virtual machine service, HTTP gateway?</summary>

The virtual machine service. The stack is compute (Lambda), database (DynamoDB or RDS) and HTTP gateway (API Gateway).

</details>

<details>
<summary><strong>Q7.</strong> Name the five steps of AWS Lambda and what it charges for.</summary>

Write the function, deploy it, configure a trigger, AWS executes it, AWS measures usage. Charges depend on the number of requests and the execution duration.

</details>

<details>
<summary><strong>Q8.</strong> A customer places an order in a mobile app. Trace the services.</summary>

The request reaches API Gateway, which invokes Lambda. Lambda processes the order and saves it in DynamoDB. The event triggers more processing, such as an SNS notification.

</details>

<details>
<summary><strong>Q9.</strong> What is a cold start, and what are the other drawbacks?</summary>

Lambda initialises a new execution environment and loads the code before running, adding latency. The others are vendor lock-in and poor fit for long-running work.

</details>

<details>
<summary><strong>Q10.</strong> Is a six-hour nightly job a good fit for one Lambda invocation?</summary>

No: time limits and a managed runtime with no control of the environment. Use a container or a virtual machine.

</details>

<details>
<summary><strong>Q11.</strong> Define DevOps in two ways and map the three dimensions.</summary>

Aligning IT development and maintenance operations with better communication; or the union of people, process and products to enable continuous delivery of value (Microsoft). People are culture, process is the methodology, products are tools.

</details>

<details>
<summary><strong>Q12.</strong> List the DevOps lifecycle stages and where feedback goes.</summary>

Plan, code, build, test, release, deploy, operate, monitor. Monitoring results feed the next development cycle.

</details>

<details>
<summary><strong>Q13.</strong> Continuous delivery against continuous deployment?</summary>

Only manual approval: delivery waits for it before production, deployment releases automatically once checks pass.

</details>

<details>
<summary><strong>Q14.</strong> A company deploys once a week with no approval step. Which practice is it?</summary>

Continuous deployment. There is no fixed time requirement; passing the pipeline is enough to release.

</details>

<details>
<summary><strong>Q15.</strong> In the toy pipeline, why does delivery mode stop at `approve`, and how does it reach production?</summary>

The artefact reached staging but the `approved` flag was missing, so production stayed `None`. Set `approved` to true and the run reaches production.

</details>

<details>
<summary><strong>Q16.</strong> Who coined GitOps, when, and what are its four key ideas?</summary>

Alexis Richardson of Weaveworks, 2017. Single source of truth, declarative configuration, version control, automated pipelines or workflows.

</details>

<details>
<summary><strong>Q17.</strong> Git says 3 replicas and Kubernetes runs 2. What happens, and what is the gap called?</summary>

The controller compares desired 3 with actual 2 and restores 3. The gap is configuration drift.

</details>

<details>
<summary><strong>Q18.</strong> Match Terraform, ArgoCD, Docker Hub, Helm, Jenkins and Kubernetes to tooling types.</summary>

Infrastructure provisioning, continuous delivery, container registry, configuration manager, continuous integration, container orchestration.

</details>

<details>
<summary><strong>Q19.</strong> What would go wrong if `apply` stored `want` instead of `dict(want)`?</summary>

Actual and desired would be one object, a manual change would edit both, and the loop would report no difference, hiding the drift.

</details>

<details>
<summary><strong>Q20.</strong> What problem does the singer analogy show, and what are Docker's three properties?</summary>

Performance depends on equipment the venue provides; bring your own. Software brings its dependencies in a container. Docker is lightweight, portable and self-sufficient.

</details>

<details>
<summary><strong>Q21.</strong> Image against container, and the three Docker commands?</summary>

An image is a template with application files and dependencies; a container is a running instance. `docker build -t app-name .` builds, `docker run app-name` runs, `docker ps` lists.

</details>

<details>
<summary><strong>Q22.</strong> Why do containers start faster and use fewer resources than VMs?</summary>

They share the host OS kernel, so there is no guest OS to boot or hold in memory. A VM carries a guest OS on a hypervisor.

</details>

<details>
<summary><strong>Q23.</strong> List what Kubernetes does, and what a pod is.</summary>

Deployment management, scaling, self-healing, load balancing, rolling updates. A pod is the smallest deployable unit, usually one main container.

</details>

<details>
<summary><strong>Q24.</strong> An application runs 4 replicas and one fails. Is it down, and how does uptime differ from a VM?</summary>

No, three healthy replicas keep it available. For a VM, uptime follows whether the machine is running (98 of 100 hours is 98 percent); for containers it follows each container and the application's health.

</details>

<details>
<summary><strong>Q25.</strong> In the mini cluster, why does killing one of 3 order pods start exactly one?</summary>

The loop compares declared and running counts first: 2 running, 3 wanted, gap 1.

</details>

## Code patterns

Release counting, monolith against per service:

```python
def monolith_release(teams, failing):
    if failing:
        return {t: "blocked" for t in teams}
    return {t: "released" for t in teams}

def per_service_release(teams, failing):
    return {t: ("blocked" if t in failing else "released") for t in teams}
```

API contract check:

```python
def post_orders(request):
    required = {"user_id", "restaurant_id", "item", "quantity"}
    if not required <= set(request):
        return 400, {"error": "missing " + ", ".join(sorted(required - set(request)))}
    return 201, {"order_id": 1001, "status": "confirmed"}
```

Lambda-style handler with external state:

```python
DATABASE = {}

def handler(event, context):
    context.local_counter += 1
    order_id = event["order_id"]
    if event["action"] == "store":
        DATABASE[order_id] = event["item"]
        return {"status": 200, "body": "stored " + order_id}
    item = DATABASE.get(order_id)
    code = 200 if item else 404
    return {"status": code, "body": item}
```

Gateway routing:

```python
ROUTES = {
    ("POST", "/employees"): post_employee,
    ("GET", "/employee"): get_employee,
}

def api_gateway(method, path, body=None):
    prefix = "/" + path.strip("/").split("/")[0]
    function = ROUTES.get((method, prefix))
    if function is None:
        return {"statusCode": 404, "body": "no route"}
    event = {"httpMethod": method, "path": path, "body": body}
    return function(event)
```

Pipeline that stops at the first failing stage:

```python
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
```

GitOps diff:

```python
def diff(desired, actual):
    changes = []
    for name in sorted(set(desired) | set(actual)):
        want, have = desired.get(name), actual.get(name)
        if want is None:
            changes.append(("delete", name, have, None))
        elif have is None:
            changes.append(("create", name, None, want))
        elif want != have:
            changes.append(("update", name, have, want))
    return changes
```

Orchestrator reconcile:

```python
def reconcile(cluster, desired):
    started, stopped = [], []
    for service, want in desired.items():
        while len(cluster.pods(service)) < want:
            started.append(cluster.start(service))
        while len(cluster.pods(service)) > want:
            victim = cluster.pods(service)[0]
            cluster.kill(victim)
            stopped.append(victim)
    return started, stopped
```

Docker commands:

```bash
docker build -t app-name .
docker run app-name
docker ps
```

## Read more

- [Microservices in depth](/docs/bits/api-driven-cloud-architecture/session-3/microservices-in-depth): API-first, pipeline per service, FTGO, shift back to a monolith, monolith limits.
- [Serverless computing and AWS Lambda](/docs/bits/api-driven-cloud-architecture/session-3/serverless-and-lambda): FaaS, AWS services, five steps, stack, employee demo, drawbacks.
- [DevOps and CI/CD](/docs/bits/api-driven-cloud-architecture/session-3/devops-and-ci-cd): need, definitions, lifecycle, CI, delivery, deployment, team formation.
- [GitOps](/docs/bits/api-driven-cloud-architecture/session-3/gitops): definition, desired and actual state, drift, tooling, reconcile loop.
- [Containers, Docker and Kubernetes](/docs/bits/api-driven-cloud-architecture/session-3/containers-docker-and-kubernetes): containers, images, VMs, pods, uptime.
