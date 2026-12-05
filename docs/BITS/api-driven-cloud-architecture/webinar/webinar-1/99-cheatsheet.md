---
id: bits-api-web1-cheatsheet
title: "Cheat Sheet: REST, GraphQL, gRPC and the Prefect DataOps Pipeline (Webinar 1)"
sidebar_label: "Webinar 1 · Cheat sheet"
sidebar_position: 99
slug: /bits/api-driven-cloud-architecture/webinar/web1/cheatsheet
description: "A one-page summary of the first API-driven Cloud Native Solutions webinar: the three API styles side by side, the nine pipeline tasks and their numbers, the Prefect concepts and commands, and 28 quick questions with answers."
tags: [bits, api, webinar]
---

> **Webinar 1, summary** · API-driven Cloud Native Solutions webinar of 24 November 2026.

:::note Source and status
- This page summarises the five chapters of Webinar 1. Every number comes from those chapters, or from the Prefect runs of the last chapter (Prefect 3.9.5, 1 Dec 2026).
- Where a chapter corrects a spoken slip, the corrected idea is used here, without attribution.
- The webinar had no quiz. The 28 questions are written for this site.
:::

**In one line.** REST for public CRUD, GraphQL for the exact fields a screen needs, gRPC for fast service-to-service calls, and DataOps with Prefect to run a data pipeline on a schedule.

:::tip How to use this page
- Read the first table, then the diagrams, then cover the answers of the questions and say each one aloud.
- Each section links to the chapter that explains it in full.
- Reading time about 15 minutes.
:::

## The three styles side by side

| Point | REST | GraphQL | gRPC |
| --- | --- | --- | --- |
| Used for | Public APIs, CRUD, back-end services | Client-driven aggregation on top of REST | Internal service to service |
| Payload | JSON | JSON | Protocol Buffers (binary) |
| Transport | HTTP/1.1 (HTTP/2 possible) | HTTP/1.1 in the usual set-up | HTTP/2 |
| Over-fetching and under-fetching | Common | Solved by design: the client picks fields | Fixed messages in the contract, not a concern between internal services |
| Streaming | No connection reuse in the call model | Subscriptions (an extension) | Native and two-way |
| Contract | Endpoints and OpenAPI | Schema | `.proto` file |
| Package port | 8000 | 8001 | 50051 |

```mermaid
flowchart TB
  Q["Who is calling?"] -->|"outside client, simple CRUD"| R["REST"]
  Q -->|"a screen that needs only some fields"| G["GraphQL layer on top"]
  Q -->|"one server calling another, often"| P["gRPC"]
  R --> D["data lands in a system"]
  G --> D
  P --> D
  D --> O["DataOps: automate, monitor, improve the pipeline"]
```

- Caption: choose by caller, and every style ends up feeding data into the DataOps pipeline.

[Chapter 1: REST](/docs/bits/api-driven-cloud-architecture/webinar/web1/rest-api), [chapter 2: gRPC](/docs/bits/api-driven-cloud-architecture/webinar/web1/grpc), [chapter 3: GraphQL](/docs/bits/api-driven-cloud-architecture/webinar/web1/graphql).

## REST books API

| Method and path | Action | Status in the package |
| --- | --- | --- |
| `GET /` | List every book | 200 |
| `GET /books/{b_id}` | One book | 200 |
| `POST /books` | Create | 201 |
| `PUT /books` | Replace the book whose id is in the body | 204 |
| `DELETE /books/{b_id}` | Remove | 202 |

- A book has an id, a title, an author, an ISBN, a published date and a price.
- `PUT` updates a record that exists. `POST` creates a new one.
- One REST call for one book: 73 bytes up and 256 down, of which 126 are headers. The same headers go again on every call.

## GraphQL and gRPC in numbers

| Measure | Value | Chapter |
| --- | --- | --- |
| A record of 6 fields, a page that shows 2 | 2 / 6 = 33% of the fields used | 3 |
| 100 fields, ask for 2 | 1,154 bytes, 2.0% of the 56,440-byte REST-style body | 3 |
| 100 fields, ask for all | 56,454 bytes, 14 more than REST | 3 |
| One book, title and author, no extras | GraphQL 347 bytes against REST 329 | 1 |
| One book with 1 extra field | REST 349, GraphQL 347 | 1 |
| `a = 10, b = 20` in JSON against protobuf | 15 bytes against 4 | 2 |
| First gRPC call on a new connection | 408 bytes up, 250 down | 2 |
| Later gRPC calls | Under 100 bytes up | 2 |

- Failure case for GraphQL: on a small record, the query text costs more than the skipped fields save.
- Failure case for gRPC: browsers cannot speak plain gRPC without a proxy, so it suits server to server.

```mermaid
flowchart LR
  P["calculator.proto<br/>the contract"] --> A["calculator_pb2.py<br/>messages"]
  P --> B["calculator_pb2_grpc.py<br/>stub and servicer"]
  A --> S["calculator_server.py<br/>add, subtract, multiply, divide"]
  B --> S
  A --> C["calculator_client.py<br/>calls with a=10, b=20"]
  B --> C
```

- Caption: one contract makes the generated code, the server holds the logic and the client only calls.

## The nine pipeline tasks

| # | Task | What it does | Printed result |
| --- | --- | --- | --- |
| 1 | BasicStats | Shape, missing values, summary | 1,232 rows, 8 columns, 0 missing |
| 2 | Encoding | One-hot, binary and label encoding | 16 columns, 5 one-hot columns |
| 3 | Normalisation | Min-max scale age to 0 to 1 | 9 columns, age 51 becomes 0.5319 |
| 4 | Binning | Equal-width and equal-depth age bins | 10 columns, 69 to 511 against 235 to 260 per bin |
| 5 | Chi-square | Gender against severity | chi-square 5.0356, p 0.0806, no link shown |
| 6 | Correlation matrix | All numeric columns | age and days of stay r 0.2267 |
| 7 | Pearson | Age against days of stay | r 0.2267, weak positive |
| 8 | Visualisation | Box plot, scatter, facet grid, trend line | plots in `output` |
| 9 | Feature importance | Decision tree and random forest | top feature Covid_Severity, accuracy 0.656 |

- Every task starts again from the CSV file, so the column counts do not add up from one task to the next.
- Data set: 1,232 synthetic patients. Columns: `PatientID`, `Age`, `Gender`, `Comorbidities`, `Remdesivir`, `Covid_Severity`, `DaysOfStay`, `DischargeType`.
- Five Vs of the demo: volume (millions per cycle in real life), velocity (every 120 seconds), variety (structured only), veracity (drop nulls and bad rows), value (the features that help decisions).
- The data science stages, "awesome": obtain, scrub, explore, model, interpret.

[Chapter 4: the data-science tasks](/docs/bits/api-driven-cloud-architecture/webinar/web1/dataops-tasks).

```mermaid
flowchart LR
  A["1 BasicStats"] --> B["2 Encoding"] --> C["3 Normalisation"] --> D["4 Binning"] --> E["5 Chi-square"]
  E --> F["6 Correlation"] --> G["7 Pearson"] --> H["8 Visualisation"] --> I["9 Feature importance"]
```

- Caption: the order in which the flow runs the nine tasks.

## Prefect in one table

| Piece | Meaning | In the package |
| --- | --- | --- |
| Task | One tracked step | `@task(name="basic-stats", retries=1, retry_delay_seconds=5)` |
| Flow | The ordered list of tasks | `@flow(name="covid-dataops-pipeline")`, function `main_flow` |
| Server | Stores runs and shows them | `prefect server start`, address in `PREFECT_API_URL` |
| `serve` | The flow file serves itself on a schedule | `main_flow.serve(name="covid-dataops-local", interval=120)` |
| `prefect.yaml` | Declarative deployment | Deployment `default`, pool `wp1`, tag `covid-datascience`, every 120 s |
| Work pool, worker | Where runs are sent, and who runs them | A worker must be alive to run a `Scheduled` run |
| REST helpers | Read a flow, its runs and a deployment | `flowAPI.py`, `deploymentAPI.py`, settings in `config.py` |

- Run once: `python -c "from workflow_covidex import main_flow; main_flow()"` in the `flows` folder.
- Measured on a local server: the nine task runs finished in 0.86 seconds, so a 120-second schedule leaves the pipeline busy 0.7% of the time.
- A 120-second schedule makes 30 runs an hour and 720 a day.
- `retries=2` allows at most three attempts.
- Credentials come from environment variables, never from source code. `.env` stays out of source control.
- The helper `list_recent_flow_runs` was rejected by Prefect 3.9.5 on a local server (status 422). The working body filters on `flows`, not on `flow_runs.flow_id`.

[Chapter 5: the Prefect flow](/docs/bits/api-driven-cloud-architecture/webinar/web1/prefect-flow).

```mermaid
sequenceDiagram
  participant Y as prefect.yaml
  participant S as Prefect server
  participant W as Worker
  participant T as Nine tasks
  Y->>S: 1 deploy: flow, schedule, pool
  S->>S: 2 create a Scheduled run every 120 s
  W->>S: 3 poll the pool
  S-->>W: 4 due run
  W->>T: 5 run in order
  T-->>S: 6 states and logs
```

- Caption: steps 1 and 2 happen without any worker, and steps 3 to 6 need a worker to be running.

## Quick questions and answers

<details>
<summary><strong>Q1 (Easy).</strong> What are REST, GraphQL, gRPC and DataOps in one line each?</summary>

- REST is the simple, universal HTTP style, the default for public APIs and CRUD.
- GraphQL lets the client ask for exactly the fields it needs.
- gRPC is efficient service-to-service communication.
- DataOps is automating, monitoring and improving data pipelines so data flows reliably.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which HTTP verb does each CRUD operation use?</summary>

- Create is `POST`, read is `GET`, update is `PUT`, delete is `DELETE`.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> What is the difference between `POST` and `PUT` in the books API?</summary>

- `POST` creates a new record and answers 201.
- `PUT` updates a record that exists and answers 204 in the package.

</details>

<details>
<summary><strong>Q4 (Easy).</strong> What is over-fetching?</summary>

- Receiving fields you never use.
- Example: a page shows a title and an author, but the reply carries six fields.

</details>

<details>
<summary><strong>Q5 (Easy).</strong> Where does GraphQL sit?</summary>

- Between the user interface and the back end.
- The REST services behind it stay as they are.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Does GraphQL fetch everything and then filter?</summary>

- The recording says it filters first and then fetches.
- More exactly, it runs only the resolvers of the fields in the query, so it trims what goes to the client.
- A REST service behind it may still return all of its own fields to the GraphQL layer.

</details>

<details>
<summary><strong>Q7 (Medium).</strong> Can one GraphQL query combine a customer service and an address service?</summary>

- Yes. The layer calls each REST service and returns only the fields asked for.

</details>

<details>
<summary><strong>Q8 (Medium).</strong> When does GraphQL cost more bytes than REST?</summary>

- On a small record, because the query text is sent up on every call.
- In the books example: GraphQL 347 bytes against REST 329 for title and author.
- With one extra field in the record, REST is 349 and GraphQL stays at 347.

</details>

<details>
<summary><strong>Q9 (Medium).</strong> What is gRPC used for, with an example?</summary>

- Continuous exchange between services.
- Example: once an order is placed, the inventory service updates from the order details.

</details>

<details>
<summary><strong>Q10 (Easy).</strong> What is Protocol Buffers?</summary>

- A binary serialisation format commonly used by gRPC.
- It makes messages smaller than JSON.
- The same request `a = 10, b = 20` is 15 bytes as JSON and 4 bytes as protobuf.

</details>

<details>
<summary><strong>Q11 (Easy).</strong> What is a `.proto` file?</summary>

- The contract between a client and a server.
- It declares the calls and the message shapes. It does not hold the calculation.

</details>

<details>
<summary><strong>Q12 (Medium).</strong> Why does gRPC suit continuous calls better than repeated REST calls?</summary>

- One connection is made once and reused. Calls travel over it until the application stops.
- With REST polling, each call may open its own connection, adding latency and risk of overload.
- Measured: the first gRPC call sent 408 bytes, later calls under 100.

</details>

<details>
<summary><strong>Q13 (Medium).</strong> Which transport does each style usually use?</summary>

- REST and GraphQL: HTTP/1.1 in the usual set-up.
- gRPC: HTTP/2, with multiplexing and native streaming.

</details>

<details>
<summary><strong>Q14 (Easy).</strong> How does streaming differ across the three?</summary>

- REST has no connection reuse in the call model.
- GraphQL uses subscriptions, an extension.
- gRPC streams natively in both directions.

</details>

<details>
<summary><strong>Q15 (Easy).</strong> What are the five Vs in the Covid demo?</summary>

- Volume: millions of records per cycle in real life, 1,232 rows in the demo file.
- Velocity: refreshed every 120 seconds.
- Variety: structured data only.
- Veracity: nulls and badly formatted rows are dropped.
- Value: the features that help make decisions.

</details>

<details>
<summary><strong>Q16 (Easy).</strong> What are the stages of the data science process in the webinar?</summary>

- Obtain, scrub, explore, model, interpret.
- DataOps adds define the problem, prepare data, train, evaluate, deploy and monitor.

</details>

<details>
<summary><strong>Q17 (Medium).</strong> Which encoding goes with which column?</summary>

- One-hot for `Comorbidities`, which has no order.
- Binary for `Gender` and `Remdesivir`, which have two values.
- Label for `Covid_Severity`, ordered Mild, Moderate, Severe.

</details>

<details>
<summary><strong>Q18 (Easy).</strong> What does min-max scaling do?</summary>

- It maps the smallest value to 0 and the largest to 1: new = (x - min) / (max - min).
- Age 51 becomes 0.5319 in the data set.

</details>

<details>
<summary><strong>Q19 (Medium).</strong> How do equal-width and equal-depth binning differ?</summary>

- Equal-width bins have the same range, so counts vary: 69 to 511 per bin for age with 5 bins.
- Equal-depth bins have about the same count: 235 to 260 per bin.

</details>

<details>
<summary><strong>Q20 (Medium).</strong> What did the chi-square test say about gender and severity?</summary>

- Chi-square 5.0356 with p 0.0806.
- p is above 0.05, so no link is shown. The two look independent.

</details>

<details>
<summary><strong>Q21 (Medium).</strong> What did the Pearson correlation say about age and days of stay?</summary>

- r = 0.2267, a weak positive correlation.
- Older patients stayed a little longer, but age explains little of the stay.

</details>

<details>
<summary><strong>Q22 (Medium).</strong> Why use both a decision tree and a random forest?</summary>

- Either can be used to judge which classification model suits the data.
- The package runs both, and both put `Covid_Severity` on top.

</details>

<details>
<summary><strong>Q23 (Easy).</strong> What do `@task` and `@flow` do?</summary>

- `@task` marks one tracked unit of work.
- `@flow` marks the function that calls the tasks in order.
- The order inside the flow is the execution order.

</details>

<details>
<summary><strong>Q24 (Easy).</strong> How do you see flow runs in a web page?</summary>

- Start `prefect server start` in one terminal.
- Set `PREFECT_API_URL` to its address in a second terminal.
- Run the flow and open the printed run address.

</details>

<details>
<summary><strong>Q25 (Medium).</strong> What is the difference between `serve` and `prefect deploy`?</summary>

- `serve` runs inside your own process, and the schedule stops when that process stops.
- `prefect deploy` saves a deployment from `prefect.yaml` onto a work pool, and a worker runs the runs.

</details>

<details>
<summary><strong>Q26 (Medium).</strong> How do a flow, a deployment, a work pool and a flow run relate?</summary>

- A flow is defined once and has one id.
- A deployment adds a schedule and a pool to the flow.
- Each schedule tick creates a flow run, sent to the pool for execution.

</details>

<details>
<summary><strong>Q27 (Medium).</strong> Why must credentials come from environment variables?</summary>

- A key in the source is copied wherever the code goes.
- The package's helpers read the key, account id and workspace id from `.env`, and `.env` is ignored by both `.gitignore` and `.prefectignore`.
- A key that was ever committed should be revoked and replaced.

</details>

<details>
<summary><strong>Q28 (Stretch).</strong> How does the API package relate to Prefect, and what did the check find?</summary>

- The API side is an interaction with Prefect: the helper scripts read a flow, its runs and a deployment over REST.
- Against a local Prefect 3.9.5 server, the flow and deployment helpers worked and the run-list helper was rejected with status 422.
- Fix: filter on `flows` with the id, not on `flow_runs`. This was not tested against Prefect Cloud.

</details>

## Where to go next

- Start of the webinar: [before you start](/docs/bits/api-driven-cloud-architecture/webinar/web1/before-you-start).
- Practice in full: the chapters above end with their own questions.
- The class view: [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql), [gRPC and versioning](/docs/bits/api-driven-cloud-architecture/session-1/grpc-and-versioning), [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth) and [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration).
- The list of webinars: [Webinars overview](/docs/bits/api-driven-cloud-architecture/webinar/overview).
