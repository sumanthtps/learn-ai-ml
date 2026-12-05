---
id: bits-api-web1-prereqs
title: "Before You Start: REST, gRPC, GraphQL and a DataOps Pipeline (Webinar 1)"
sidebar_label: "Webinar 1 · Before you start"
sidebar_position: 1
slug: /bits/api-driven-cloud-architecture/webinar/web1/before-you-start
description: "What to know and what to install before the notes of the first API-driven Cloud Native Solutions webinar: HTTP verbs, JSON, a little statistics, a Python environment, and a map of the five chapters."
tags: [bits, api, webinar]
---

> **Webinar 1, start here** · API-driven Cloud Native Solutions webinar of 24 November 2026.

:::note Source and status
- This page prepares you for the webinar of 24 Nov 2026 (about 1 h 20 m) and its code package.
- The package holds four folders: a GraphQL API, a gRPC calculator, a REST books API and a Prefect DataOps pipeline.
- The runnable blocks on this page were run on 1 Dec 2026 with Python 3.12.4, numpy 2.5.5 and scipy 1.18.1. The version check lists what was installed here.
- The package pins older versions in its `requirements.txt`. The runs for these notes used the newest versions that pip gave, not the pinned ones, so the pinned install was not tested.
- Items marked `:::note Added for this site` are not from the webinar.
:::

**In one line.** Know four small things (HTTP verbs, JSON, two simple statistics and a Python virtual environment) and you can follow every chapter of this webinar.

:::tip Before you start
- This is the page to read first. It links every skill to a chapter that teaches it, or marks it as general background.
- Reading time about 15 minutes. The three runnable blocks take under a minute.
- After this page you can:
  - say which of the four package folders each chapter uses;
  - check that your Python environment has what the chapters need;
  - do the hand arithmetic for min-max scaling, correlation and the chi-square test on tiny numbers.
:::

## In 30 seconds

- Picture a shop with a front counter, a back office and a stockroom.
- Customers at the counter ask for things in a fixed way, and the shop answers in a fixed way. That is REST.
- A customer who wants only a price can ask for only that. That is GraphQL.
- The back office talks to the stockroom on a private phone line that stays open all day. That is gRPC.
- At closing time somebody checks the figures, tidies them and files a report, every day, without being asked. That is DataOps.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| API | A way for one program to ask another for something | A client asks for a book |
| REST | Use of web addresses and HTTP verbs to work with records | `GET /books/1` |
| GraphQL | A query language where the client names the fields it wants | Ask for title and author only |
| gRPC | A fast service-to-service call, with a contract file | `Add(10, 20)` |
| Protocol Buffers | A compact binary format described by a `.proto` file | `calculator.proto` |
| DataOps | Practices to automate, monitor and improve data pipelines | A daily Covid analysis run |
| Task, flow | A step, and an ordered list of steps | Prefect `@task`, `@flow` |
| Deployment | A saved recipe of a flow and its schedule | Run every 120 seconds |

## What the webinar covers

- The session sets out how modern applications and distributed systems talk to each other.
  - Applications are rarely built as one block. A front end, a back end, databases, APIs and microservices all have to communicate.
- Three communication styles are compared: REST, GraphQL and gRPC.
- DataOps is the fourth topic: a set of practices for automating, monitoring and improving data pipelines, so data flows reliably from one system to another.
- The order of the chapters follows the order of the webinar.

```mermaid
flowchart LR
  A["1 REST books API<br/>port 8000"] --> B["2 gRPC calculator<br/>port 50051"]
  B --> C["3 GraphQL books API<br/>port 8001"]
  C --> D["4 Pipeline tasks<br/>nine scripts"]
  D --> E["5 Prefect flow<br/>deploy and API"]
```

- Caption: the five chapters in order, with the port each service listens on in the package.

| Chapter | Package folder | What you do |
| --- | --- | --- |
| [1 · Project set-up and the REST API](/docs/bits/api-driven-cloud-architecture/webinar/web1/rest-api) | `03_restful_books_api` | List, read, change and create books |
| [2 · The gRPC calculator](/docs/bits/api-driven-cloud-architecture/webinar/web1/grpc) | `02_grpc_calculator` | Call a server method from a client |
| [3 · The GraphQL API](/docs/bits/api-driven-cloud-architecture/webinar/web1/graphql) | `01_graphql_api` | Ask for only some fields |
| [4 · The data-science tasks](/docs/bits/api-driven-cloud-architecture/webinar/web1/dataops-tasks) | `04_dataops_pipeline/tasks` | Encode, scale, bin, test, plot, rank features |
| [5 · The Prefect flow](/docs/bits/api-driven-cloud-architecture/webinar/web1/prefect-flow) | `04_dataops_pipeline/flows` | Run, deploy and read the pipeline |

## What you should know first

```mermaid
flowchart TB
  W["Webinar 1"] --> H["HTTP verbs and JSON"]
  W --> S["Mean, correlation, a table test"]
  W --> P["Python environment and pip"]
  W --> O["What a pipeline is"]
  H --> H1["Class: API basics, REST and GraphQL, gRPC"]
  O --> O1["Class: DataOps, Prefect"]
  S --> S1["General background"]
  P --> P1["General background"]
```

- Caption: each skill on the left links to the class chapter on the right, or is general background.

### 1. HTTP verbs and JSON

- A web address names a thing, such as `/books/1`. A verb says what to do with it.
  - `GET` reads, `POST` creates, `PUT` changes, `DELETE` removes.
- A status code says how it went: 200 means done, 201 means created, 404 means not found.
- JSON is the text format for the records, such as `{"title": "Book A", "price": 10}`.
- Where it is taught: [API basics](/docs/bits/api-driven-cloud-architecture/session-1/api-basics), [HTTP APIs and OpenAPI](/docs/bits/api-driven-cloud-architecture/session-1/http-apis-and-openapi), [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql) and [gRPC and versioning](/docs/bits/api-driven-cloud-architecture/session-1/grpc-and-versioning).

The next block is a tiny in-memory books service. It lets you see the verbs and status codes with no server.

```python
import json

books = {1: {"title": "Book A", "price": 10}}


def handle(method, book_id=None, body=None):
    if method == "GET" and book_id is None:
        return 200, list(books.values())
    if method == "GET":
        return (200, books[book_id]) if book_id in books else (404, "not found")
    if method == "POST":
        books[body["id"]] = body["data"]
        return 201, body["data"]
    if method == "PUT":
        if book_id not in books:
            return 404, "not found"
        books[book_id].update(body)
        return 200, books[book_id]
    if method == "DELETE":
        return (200, books.pop(book_id)) if book_id in books else (404, "not found")


print(handle("GET"))
print(handle("POST", body={"id": 2, "data": {"title": "Book B", "price": 12}}))
print(handle("PUT", 1, {"title": "Book one"}))
print(handle("GET", 3))
print(handle("DELETE", 2)[0], len(books))
print(len(json.dumps(books[1])), "bytes of JSON for one book")
```

**Reading the output**

- `(200, [{'title': 'Book A', 'price': 10}])`: listing returns every record.
- `(201, ...)`: creating returns 201 and the new record.
- `(200, {'title': 'Book one', 'price': 10})`: changing keeps the price and replaces the title.
- `(404, 'not found')`: reading book 3 fails because it does not exist.
- `200 1`: after the delete of book 2 only book 1 remains.
- `34 bytes of JSON for one book`: the size of one record as text.
- A wrong value would be a 200 for book 3. That would mean the service invents data.

**Line by line**

- `(200, books[book_id]) if book_id in books else (404, ...)` is the pattern behind every "not found" answer.
- `books.pop(book_id)` removes the record and returns it.
- The webinar's real REST service answers create with 201, as here. The package also uses other codes for delete (202) and replace (204).

### 2. A little statistics

The pipeline chapters use three ideas. Each is done by hand first.

- Min-max scaling moves values into the range 0 to 1: new = (x - min) / (max - min).
  - In words: the smallest value becomes 0, the largest becomes 1, and the rest sit between them in proportion.
- Pearson correlation r says how closely two columns move together, from -1 to 1.
  - r = sum of (x - mean x)(y - mean y), divided by the square root of (sum of (x - mean x) squared times sum of (y - mean y) squared).
  - In words: if x is above its mean when y is above its mean, the products are positive and r is positive.
- The chi-square test asks whether two category columns are unrelated.
  - It compares the counts you saw with the counts you would expect if there were no link.
  - Chi-square = sum of (seen - expected) squared / expected.
  - In words: the more the table differs from "no link", the larger the number.

**Worked example by hand**

1. Ages 20, 30, 40, 50, 60 scale to 0, 0.25, 0.5, 0.75, 1.
2. Days of stay 3, 5, 4, 8, 10 have mean 6, and the ages have mean 40.
3. The age deviations are -20, -10, 0, 10, 20 and the day deviations are -3, -1, -2, 2, 4.
4. The products add up to 60 + 10 + 0 + 20 + 80 = 170.
5. The squares add up to 1000 for age and 34 for days, so r = 170 / sqrt(1000 x 34) = 170 / 184.39 = 0.922.
6. For the table with 30 and 20 in the first row and 20 and 30 in the second, each expected count is 25.
7. Chi-square = 4 x (5 x 5) / 25 = 4.0.

The block reproduces the same numbers.

```python
import numpy as np
from scipy import stats

age = np.array([20, 30, 40, 50, 60])
days = np.array([3, 5, 4, 8, 10])

scaled = (age - age.min()) / (age.max() - age.min())
print(scaled)

dx, dy = age - age.mean(), days - days.mean()
r = (dx * dy).sum() / np.sqrt((dx**2).sum() * (dy**2).sum())
print(round(r, 4), round(stats.pearsonr(age, days)[0], 4))

table = np.array([[30, 20], [20, 30]])
chi2, p, dof, expected = stats.chi2_contingency(table, correction=False)
print(expected)
print(round(chi2, 2), round(p, 4))
```

**Reading the output**

- `[0.   0.25 0.5  0.75 1.  ]` matches step 1.
- `0.922 0.922`: the hand formula and `scipy` agree.
- The expected table is all 25s, matching step 6.
- `4.0 0.0455`: chi-square 4.0, and a p-value of 0.0455. A p-value below 0.05 is usually read as "the columns are probably related".
- Failure case: 0.0455 sits just under 0.05, so it is thin evidence. A few different counts in a table of 100 people could push it over.

**Line by line**

- `dx` and `dy` are the deviations from the means, the same numbers as step 3.
- `correction=False` switches off a small-table adjustment so the result matches the hand formula.
- Where it is taught: these three ideas are explained again in [the data-science tasks](/docs/bits/api-driven-cloud-architecture/webinar/web1/dataops-tasks). The wider background is in [data science in practice](/docs/bits/api-driven-cloud-architecture/session-4/data-science-in-practice).

### 3. A Python environment

- A virtual environment is a private folder of Python packages for one project.
- `pip install -r requirements.txt` fills it from a list.
- General background: any Python tutorial on `venv` and `pip` covers this.

```mermaid
sequenceDiagram
  participant You
  participant V as Virtual environment
  participant M as Module folder
  You->>V: 1 create and activate
  You->>V: 2 pip install requirements
  You->>M: 3 copy .env.example to .env
  You->>M: 4 start the service or script
```

- Caption: the numbers match the four set-up steps below.

**Set-up steps**

1. Create and activate a virtual environment.
   - You should see the name of the environment in your terminal prompt.
2. Install the packages with `pip install -r requirements.txt`.
   - If a package fails to build, upgrade pip first and run the command again.
3. In each module folder, copy `.env.example` to `.env`.
   - The `.env` file holds settings such as ports. In the pipeline module it also holds Prefect credentials, so keep it out of source control and never paste its values into a chat or a page.
4. Start the module: `uvicorn main:app --port 8000` for REST, `uvicorn main:app --port 8001` for GraphQL, `python calculator_server.py` for gRPC, and `python -c "from workflow_covidex import main_flow; main_flow()"` from the pipeline's `flows` folder.

The next block checks that the packages the chapters import are present.

```python
import sys
from importlib import metadata

needed = ["fastapi", "uvicorn", "strawberry-graphql", "grpcio", "grpcio-tools",
          "pandas", "numpy", "scikit-learn", "scipy", "matplotlib", "seaborn",
          "prefect", "requests", "python-dotenv"]

print("python", sys.version.split()[0])
for name in needed:
    try:
        print(name.ljust(20), metadata.version(name))
    except metadata.PackageNotFoundError:
        print(name.ljust(20), "MISSING")
```

**Reading the output**

- On the machine used for these notes the first line was `python 3.12.4`.
- The versions were fastapi 0.150.0, uvicorn 0.55.0, strawberry-graphql 0.341.3, grpcio 1.86.0, grpcio-tools 1.86.0, pandas 3.1.2, numpy 2.5.5, scikit-learn 1.9.1, scipy 1.18.1, matplotlib 3.11.2, seaborn 0.13.2, prefect 3.9.5, requests 2.34.2 and python-dotenv 1.2.4.
- Your versions will differ, and that is fine for the notes.
- Any line that says `MISSING` is a package to install before the chapter that needs it.

**Line by line**

- `metadata.version(name)` reads the installed version from the package record, so the block never imports the package itself.
- The `except` branch turns a missing package into a readable word instead of a stack trace.
- The package names use hyphens, as on pip, and not the import names (`strawberry-graphql`, not `strawberry`).

### 4. What a pipeline is

- A pipeline is a list of steps in a fixed order, such as load, clean, analyse, plot.
- DataOps adds automation, monitoring and a schedule so it runs without you.
- Where it is taught: [DataOps: an introduction](/docs/bits/api-driven-cloud-architecture/session-4/dataops-introduction), [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth) and [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration).

## A self-test

<details>
<summary><strong>Q1 (Easy).</strong> Which verb creates a record, and which status code usually answers it?</summary>

- `POST` creates a record.
- The usual answer is 201, created.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which of REST, GraphQL and gRPC lets the client name the fields it wants?</summary>

- GraphQL does.
- REST returns the fields the server chose, and gRPC returns a message defined in the `.proto` file.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Scale the values 10, 15, 30 with min-max scaling.</summary>

- The minimum is 10 and the maximum is 30, so the range is 20.
- 10 becomes 0, 15 becomes 5 / 20 = 0.25, and 30 becomes 1.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A table of 40 and 10 in one row and 10 and 40 in the other: what is each expected count?</summary>

- The total is 100, each row total is 50 and each column total is 50.
- Each expected count is 50 x 50 / 100 = 25.

</details>

:::note Added for this site
The self-test and the three runnable blocks are not from the webinar. The webinar had no quiz.
:::

## Where to go next

- Start with the first chapter: [project set-up and the REST API](/docs/bits/api-driven-cloud-architecture/webinar/web1/rest-api).
- The list of webinars: [Webinars overview](/docs/bits/api-driven-cloud-architecture/webinar/overview).
- The one-page summary for later: [cheat sheet](/docs/bits/api-driven-cloud-architecture/webinar/web1/cheatsheet).
