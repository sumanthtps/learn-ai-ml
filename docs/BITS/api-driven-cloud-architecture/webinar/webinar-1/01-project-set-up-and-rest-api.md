---
id: bits-api-web1-rest-api
title: "REST, GraphQL, gRPC and DataOps: how services talk, and the REST books API"
sidebar_label: "Webinar 1 · REST books API"
sidebar_position: 2
slug: /bits/api-driven-cloud-architecture/webinar/web1/rest-api
description: "Why modern applications need REST, GraphQL and gRPC, and a step-by-step build of the REST books API with FastAPI, run and measured, including the bytes one request costs on the wire."
tags: [bits, api, webinar]
---

**In one line.** REST, GraphQL and gRPC are three ways for software parts to talk to each other, and the books API shows the REST way in six small calls.

:::note Source and status
- Webinar 1 of API-driven Cloud Native Solutions (S1-26_AIMLCZG549), held on 24 November 2026, 1 hour 20 minutes.
- The webinar has four demo modules in one code package: GraphQL books API, gRPC calculator, REST books API and a Prefect data pipeline.
- This chapter covers the opening (why services talk, the three styles, DataOps in a line) and the REST demo.
- The next chapters cover gRPC, GraphQL, the data-science tasks and the Prefect flow.
- Every code block was run on Python 3.12.4 (macOS) with the versions pinned in the package: `fastapi 0.111.0`, `pydantic 2.7.4`, `uvicorn 0.30.1`, `httpx 0.27.2`, `grpcio 1.64.1`.
- The REST module's own `book.json` is a bare list, but its `main.py` reads `["book"]`, so the module fails at start-up as shipped. The runs below use the same two records in the wrapped shape that the code expects (the seed from the GraphQL module's `book.json`). Section "Where it breaks" shows why.
- The top-level `README.md` of the package still holds merge-conflict lines (`<<<<<<< HEAD`, `=======` and a closing marker). They sit at the top and bottom of the file and do not affect any code.
- Not verified: the lab portal and any hosted deployment. All servers ran on the local machine and were stopped after each run.
- The webinar had no quiz. The practice questions at the end are added for this site.
:::

:::tip Before you start
- You should know what an API, a request and a response are: [API basics](/docs/bits/api-driven-cloud-architecture/session-1/api-basics).
- You should know the HTTP methods and status codes: [HTTP APIs and OpenAPI](/docs/bits/api-driven-cloud-architecture/session-1/http-apis-and-openapi).
- You should have met REST and GraphQL in words: [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql).
- Reading time: about 45 minutes, plus 10 minutes to run the code.
- After this chapter you can:
  - say what REST, GraphQL, gRPC and DataOps are for, in one sentence each;
  - build a FastAPI CRUD service in five stages and read its status codes;
  - measure what one request costs in bytes and explain why a tiny record does not show the benefit of GraphQL.
:::

## In 30 seconds

- Everyday example: a restaurant has a till, a kitchen and a stock room. They must pass notes to each other all day.
- REST is a public menu card: anyone can order from it with the same simple words (GET, POST, PUT, DELETE).
- GraphQL lets the customer say "only the soup and the price", so the waiter does not carry the whole menu.
- gRPC is the intercom between kitchen and stock room: one open line, short coded messages, no small talk.
- DataOps is the routine that moves the day's records between systems, cleans them and checks that nothing was lost.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Endpoint | A URL plus an HTTP method that does one job | `GET /books/1` |
| CRUD | Create, read, update, delete: the four basic data operations | POST, GET, PUT, DELETE |
| Status code | A number in the response that says how it went | 201 means created |
| FastAPI | A Python library that turns functions into web endpoints | `@app.get("/")` |
| Pydantic model | A class that checks the shape of incoming data | `Book` needs a `title` |
| Payload | The data carried by a request or response | A JSON book record |
| Over-fetching | The server sends fields the client does not need | Sending 6 fields when 2 are shown |
| Round trip | One request and its response | One `GET` |
| Microservice | A small program that does one job and talks to others | Order service |
| DataOps | Practices to automate, monitor and improve data pipelines | A daily job that loads patient data |

## Why services have to talk to each other

- Applications are rarely built as one single program.
- A modern system has a front end, a back end, databases, APIs and several microservices.
- All these parts need to communicate with each other.
- Understanding how systems exchange information is therefore important.
- The major communication approaches in use are REST, GraphQL and gRPC.
- DataOps is a set of practices for automating, monitoring and improving data pipelines.
- It helps to make sure that data flows reliably from one system to another.

```mermaid
flowchart LR
  FE["Front end<br/>(browser or app)"] --> BE["Back end"]
  BE --> DB[("Database")]
  BE --> MS1["Order<br/>microservice"]
  BE --> MS2["Inventory<br/>microservice"]
  MS1 -. "must talk" .-> MS2
  MS2 --> DB
```

- Caption: every arrow is a conversation between two programs, and each conversation needs an agreed format.

## The three styles and DataOps, in one pass

- Most people already know a little REST, so GraphQL is the second level and gRPC is the service-to-service technology.
- **REST** is a simple and universal HTTP style. It is the default for public APIs.
  - In REST you create each API as an endpoint and use it directly to fetch data.
  - Create, update and delete, the CRUD operations, are kept on REST APIs.
- **GraphQL** is the second step on top of REST.
  - Its client-driven queries solve the request and response problem from the client's side.
  - The client can customise the data and take only the exact information it needs.
- **gRPC** is the next level. It gives efficient communication between internal services.
  - Example: an order service and an inventory service.
  - Once an order is placed, the inventory service should update automatically from the order details.
  - Inside a system, from service to service, we use gRPC.
- **DataOps** is the level where automating and monitoring of all the data flow happens.
  - It makes sure data moves reliably from system to system.

```mermaid
flowchart LR
  U["User interface"] -- "GraphQL<br/>(only wanted fields)" --> G["GraphQL layer"]
  G -- "REST<br/>(CRUD endpoints)" --> B["Back-end services"]
  O["Order service"] -- "gRPC" --> I["Inventory service"]
  B --> P["DataOps pipeline<br/>(automate, monitor)"]
  O --> P
```

- Caption: REST is the base, GraphQL sits between the UI and the back end, gRPC joins internal services, DataOps moves the data on.

## The code package, and how to start each module

- The package has four folders, one per style, plus a shared `requirements.txt`.

| Folder | Style | Port | Main files |
| --- | --- | --- | --- |
| `01_graphql_api` | GraphQL (Strawberry on FastAPI) | 8001 | `main.py`, `schema.py`, `book_data.py` |
| `02_grpc_calculator` | gRPC (Protocol Buffers) | 50051 | `calculator.proto`, `calculator_server.py`, `calculator_client.py` |
| `03_restful_books_api` | REST (FastAPI and a JSON file) | 8000 | `main.py`, `config.py`, `book.json` |
| `04_dataops_pipeline` | Prefect pipeline | none | `tasks/`, `flows/`, `prefect.yaml` |

- The `flows/` folder named in the README is present in the zip (`workflow_covidex.py`, `flowAPI.py`, `deploymentAPI.py`, `config.py`).
- Each module reads its settings from a `.env` file. The package ships `.env.example` files with only host, port and file name. Copy one to `.env` and never put secrets in it.

**Steps to run the REST module.**

1. Make a virtual environment and activate it: `python -m venv venv`, then `source venv/bin/activate`.
2. Install the pinned libraries from the package root: `pip install -r requirements.txt`.
   - You should see pip finish with no error. The file also installs Prefect and data-science libraries, which the REST module does not need.
3. Go into `03_restful_books_api` and copy the settings: `cp .env.example .env`.
   - The file holds `REST_HOST`, `REST_PORT` (8000) and `REST_DATA_FILE` (`book.json`).
4. Check that `book.json` looks like `{"book": [ ... ]}`.
   - If it is a bare list, the next step fails with `TypeError`. Wrap it, as the section "Where it breaks" explains.
5. Start the server: `uvicorn main:app --reload --port 8000`.
   - uvicorn prints a line with the address it listens on.
6. Open `http://localhost:8000/docs` in a browser.
   - You should see the Swagger page with five operations. If the page is blank, check that the terminal shows no traceback.
7. Press Ctrl+C in the terminal to stop the server.

```mermaid
sequenceDiagram
  participant C as Client or Swagger page
  participant U as uvicorn
  participant F as FastAPI router
  participant H as Handler function
  participant J as book.json
  C->>U: HTTP request (JSON body)
  U->>F: match method and path, check body
  F->>H: call the matching function
  H->>J: write back (POST, PUT, DELETE only)
  H-->>F: dict or list
  F-->>C: JSON response and status code
```

- Caption: the package README draws this path; each step is one line of the module's code.

## The REST endpoints

- Take the book API as the example. The book is an entity with an id, title, author, ISBN (the 13-digit book number), published date and price.
- The service is written with FastAPI.
- A `GET` returns the list of books. With 100 books, the list holds every field of every book: all the data and metadata.
- A `GET` with a particular id returns that one book.
- A `POST` creates a new record in the application.
- A `PUT` updates a book.
- A `DELETE` deletes a book by its id.

| Method and path | What it does | Status when it works |
| --- | --- | --- |
| `GET /` | List every book | 200 |
| `GET /books/{b_id}` | Return one book | 200 |
| `POST /books` | Create a book, id assigned by the server | 201 |
| `PUT /books` | Replace the book whose id is in the body | 204 |
| `DELETE /books/{b_id}` | Remove one book | 202 |

:::note Correction
- In this code the list route is `GET /`, not `GET /books`. Only the single-book route sits under `/books/{id}`.
- A `PUT` replaces the whole record. Changing one field of a record is the job of `PATCH`, which this service does not have.
:::

- `POST` and `PUT` are different. `PUT` updates a record that exists, and `POST` creates a new one.
- The `Book` entity has the fields id, title, author, ISBN, published date and price.

## Build the API in five stages

- Each stage is a complete script. Run it, read the output, then add one idea.

```mermaid
flowchart LR
  S1["Stage 1<br/>list in memory"] --> S2["Stage 2<br/>file and get one"]
  S2 --> S3["Stage 3<br/>POST and validation"]
  S3 --> S4["Stage 4<br/>PUT, DELETE, save"]
  S4 --> S5["Stage 5<br/>real package code"]
```

- Caption: the stages end at the package's own `main.py`.

### Stage 1: one route that returns a list

- We first need the smallest thing that answers a `GET`.
- The `TestClient` calls the app in the same process, so no port is needed.

```python
from fastapi import FastAPI
from fastapi.testclient import TestClient

app = FastAPI()

book = [
    {"id": 1, "title": "To Kill a Mockingbird", "author": "Harper Lee"},
    {"id": 2, "title": "1984", "author": "George Orwell"},
]


@app.get("/")
def get_all_books():
    return book


client = TestClient(app)
response = client.get("/")
print(response.status_code)
print(response.headers["content-type"])
print(response.json())
```

**Reading the output.**

```text
200
application/json
[{'id': 1, 'title': 'To Kill a Mockingbird', 'author': 'Harper Lee'}, {'id': 2, 'title': '1984', 'author': 'George Orwell'}]
```

- `200` is the status code for success.
- The content type is `application/json`: FastAPI turned the Python list into JSON.
- A wrong value would be `404`, which means the route was not found.

**Line by line.**

- `@app.get("/")` registers the function for `GET /`.
- Returning a list of dicts is enough. FastAPI serialises it.

### Stage 2: read the data from a file and add get-one

- Real data lives in a file, so we load it once at start-up and add the route with an id.

```python
import json
import os
import tempfile

from fastapi import FastAPI
from fastapi.testclient import TestClient

folder = tempfile.mkdtemp()
filename = os.path.join(folder, "book.json")
seed = {"book": [
    {"id": 1, "title": "To Kill a Mockingbird", "author": "Harper Lee", "isbn": "978-0-06-112008-4", "publishedDate": "1960-07-11", "price": 799},
    {"id": 2, "title": "1984", "author": "George Orwell", "isbn": "978-0-452-28423-4", "publishedDate": "1949-06-08", "price": 10},
]}
with open(filename, "w") as f:
    json.dump(seed, f)

app = FastAPI()

with open(filename, "r") as f:
    book = json.load(f)["book"]


@app.get("/")
def get_all_books():
    return book


@app.get("/books/{b_id}", status_code=200)
def get_book(b_id: int):
    matches = [b for b in book if b["id"] == b_id]
    return matches[0] if matches else {}


client = TestClient(app)
print(len(client.get("/").json()), "records")
one = client.get("/books/1")
print(one.status_code, one.json())
missing = client.get("/books/999")
print(missing.status_code, missing.json())
print(client.get("/books/abc").status_code)
```

**Reading the output.**

```text
2 records
200 {'id': 1, 'title': 'To Kill a Mockingbird', 'author': 'Harper Lee', 'isbn': '978-0-06-112008-4', 'publishedDate': '1960-07-11', 'price': 799}
200 {}
422
```

- `2 records` confirms the file was read.
- `GET /books/1` returns all six fields of book 1.
- `GET /books/999` returns `200` with `{}`. An unknown id is not an error in this code.
- `GET /books/abc` returns `422`: FastAPI refuses an id that is not an integer, before the function runs.

**Line by line.**

- `json.load(f)["book"]` expects the file to be a dict with a `book` key.
- `b_id: int` in the signature is what makes FastAPI check the type.
- The `matches[0] if matches else {}` line is the "not found" rule.

### Stage 3: create a record with POST

- To create a record we need a model of what a book looks like, so bad input is rejected.

```python
import json
import os
import tempfile
from typing import Optional

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

filename = os.path.join(tempfile.mkdtemp(), "book.json")
seed = {"book": [
    {"id": 1, "title": "To Kill a Mockingbird", "author": "Harper Lee", "isbn": "978-0-06-112008-4", "publishedDate": "1960-07-11", "price": 799},
    {"id": 2, "title": "1984", "author": "George Orwell", "isbn": "978-0-452-28423-4", "publishedDate": "1949-06-08", "price": 10},
]}
with open(filename, "w") as f:
    json.dump(seed, f)

app = FastAPI()

with open(filename, "r") as f:
    book = json.load(f)["book"]


class Book(BaseModel):
    id: Optional[int] = None
    title: str
    author: str
    isbn: str
    publishedDate: str
    price: int


@app.get("/")
def get_all_books():
    return book


@app.post("/books", status_code=201)
def new_book(bookObj: Book):
    b_id = int(max([b["id"] for b in book])) + 1
    new_record = {
        "id": b_id,
        "title": bookObj.title,
        "author": bookObj.author,
        "isbn": bookObj.isbn,
        "publishedDate": bookObj.publishedDate,
        "price": bookObj.price,
    }
    book.append(new_record)
    return new_record


client = TestClient(app)
body = {"id": 77, "title": "Dune", "author": "Frank Herbert", "isbn": "978-0-441-17271-9", "publishedDate": "1965-08-01", "price": 15}
created = client.post("/books", json=body)
print(created.status_code, created.json())
print([b["id"] for b in client.get("/").json()])
bad = client.post("/books", json={"author": "X", "isbn": "1", "publishedDate": "2020-01-01", "price": 1})
print(bad.status_code, bad.json()["detail"][0]["msg"], bad.json()["detail"][0]["loc"])
```

**Reading the output.**

```text
201 {'id': 3, 'title': 'Dune', 'author': 'Frank Herbert', 'isbn': '978-0-441-17271-9', 'publishedDate': '1965-08-01', 'price': 15}
[1, 2, 3]
422 Field required ['body', 'title']
```

- The code is `201`: created.
- The client sent `"id": 77`, but the new record got id `3`. The server ignores the id in the body and assigns the next one.
- The list now has ids 1, 2, 3.
- A body with no `title` is refused with `422` and the message `Field required` at `['body', 'title']`.

**Line by line.**

- `class Book(BaseModel)` is the shape check. `id: Optional[int] = None` means the id may be left out.
- `max([...]) + 1` makes the new id one larger than the biggest existing id.

### Stage 4: update, delete and save to the file

- Now the full service: PUT, DELETE, and writing the list back to the file after each change.
- The driver replays the six calls of the demonstration in order, then tries three failures.

```python
import json
import os
import tempfile
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel

filename = os.path.join(tempfile.mkdtemp(), "book.json")
seed = {"book": [
    {"id": 1, "title": "To Kill a Mockingbird", "author": "Harper Lee", "isbn": "978-0-06-112008-4", "publishedDate": "1960-07-11", "price": 799},
    {"id": 2, "title": "1984", "author": "George Orwell", "isbn": "978-0-452-28423-4", "publishedDate": "1949-06-08", "price": 10},
]}
with open(filename, "w") as f:
    json.dump(seed, f)

app = FastAPI()
with open(filename, "r") as f:
    book = json.load(f)["book"]


class Book(BaseModel):
    id: Optional[int] = None
    title: str
    author: str
    isbn: str
    publishedDate: str
    price: int


def _persist():
    with open(filename, "w") as f:
        json.dump(book, f)


@app.get("/")
def get_all_books():
    return book


@app.get("/books/{b_id}", status_code=200)
def get_book(b_id: int):
    matches = [b for b in book if b["id"] == b_id]
    return matches[0] if matches else {}


@app.post("/books", status_code=201)
def new_book(bookObj: Book):
    b_id = int(max([b["id"] for b in book])) + 1
    new_record = {"id": b_id, **bookObj.model_dump(exclude={"id"})}
    book.append(new_record)
    _persist()
    return new_record


@app.delete("/books/{b_id}", status_code=202)
def delete_book(b_id: int):
    matches = [b for b in book if b["id"] == b_id]
    if len(matches) > 0:
        book.remove(matches[0])
        _persist()
    else:
        raise HTTPException(status_code=404, detail=f"There is no Book with id as {b_id}")


@app.put("/books", status_code=204)
def change_book(bookObj: Book):
    new_record = bookObj.model_dump()
    matches = [b for b in book if b["id"] == bookObj.id]
    if len(matches) > 0:
        book.remove(matches[0])
        book.append(new_record)
        _persist()
        return new_record
    raise HTTPException(status_code=404, detail=f"Book with id {bookObj.id} does not exist")


client = TestClient(app)


def titles():
    return [(b["id"], b["title"]) for b in client.get("/").json()]


print("1 GET /", titles())
print("2 GET /books/1", client.get("/books/1").json()["title"])
one = client.get("/books/1").json()
one["title"] = "book one"
put = client.put("/books", json=one)
print("3 PUT /books", put.status_code, repr(put.text))
print("4 GET /", titles())
new = {"title": "Dune", "author": "Frank Herbert", "isbn": "978-0-441-17271-9", "publishedDate": "1965-08-01", "price": 15}
post = client.post("/books", json=new)
print("5 POST /books", post.status_code, post.json()["id"])
print("6 GET /", titles())
print("7 DELETE /books/3", client.delete("/books/3").status_code, titles())
print("8 DELETE /books/999", client.delete("/books/999").status_code, client.delete("/books/999").json())
print("9 PUT unknown id", client.put("/books", json={**new, "id": 999}).status_code)
with open(filename) as f:
    on_disk = json.load(f)
print("file on disk is a", type(on_disk).__name__, "with", len(on_disk), "records")
try:
    with open(filename) as f:
        json.load(f)["book"]
except TypeError as error:
    print("restart fails:", error)
```

**Reading the output.**

```text
1 GET / [(1, 'To Kill a Mockingbird'), (2, '1984')]
2 GET /books/1 To Kill a Mockingbird
3 PUT /books 204 ''
4 GET / [(2, '1984'), (1, 'book one')]
5 POST /books 201 3
6 GET / [(2, '1984'), (1, 'book one'), (3, 'Dune')]
7 DELETE /books/3 202 [(2, '1984'), (1, 'book one')]
8 DELETE /books/999 404 {'detail': 'There is no Book with id as 999'}
9 PUT unknown id 404
file on disk is a list with 2 records
restart fails: list indices must be integers or slices, not str
```

- Steps 1 and 2: the list has books 1 and 2, and `GET /books/1` returns book 1.
- Step 3: `PUT` returns `204` and an empty body. The function returns a record, but a `204` response must not have a body, so none is sent.
- Step 4: book 1 now has the title `book one`, and the order is `2, 1`. A `PUT` here removes the old record and appends the new one, so the updated book moves to the end.
- Step 5: `POST` returns `201` and id `3`. Step 6 shows three books.
- Step 7: `DELETE` returns `202` and the book is gone.
- Step 8: deleting an id that does not exist returns `404` with a message.
- Step 9: a `PUT` with an unknown id returns `404`.
- The last two lines are the surprise. After these writes the file holds a bare list, and a restart fails. The section "Where it breaks" explains it.

**Line by line.**

- `{"id": b_id, **bookObj.model_dump(exclude={"id"})}` builds the stored record from the validated model without the client's id.
- `raise HTTPException(status_code=404, ...)` stops the function and sends an error response.
- `_persist()` rewrites the whole file after every change. It is simple, and it is not safe if two requests arrive at once.

### Stage 5: the package's own code

- The module's `main.py` is the stage 4 service plus `config.py`, which reads host, port and file name from `.env`.
- The block below runs the real files of the package copy against the seed file, with no changes to them.

```python
import importlib
import os
import shutil
import sys
import tempfile

PACKAGE = sys.argv[1]
SEED = sys.argv[2]

work = tempfile.mkdtemp()
shutil.copy(os.path.join(PACKAGE, "main.py"), work)
shutil.copy(os.path.join(PACKAGE, "config.py"), work)
shutil.copy(SEED, os.path.join(work, "book.json"))
sys.path.insert(0, work)
os.chdir(work)

from fastapi.testclient import TestClient

main = importlib.import_module("main")
client = TestClient(main.app)

print([route.path + " " + ",".join(sorted(route.methods)) for route in main.app.routes if hasattr(route, "methods") and route.path not in ("/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc")])
print(client.get("/").json()[0]["title"])
print(client.get("/books/1").status_code)
one = client.get("/books/1").json()
one["title"] = "book one"
print(client.put("/books", json=one).status_code)
print([b["title"] for b in client.get("/").json()])
body = {"title": "Dune", "author": "Frank Herbert", "isbn": "978-0-441-17271-9", "publishedDate": "1965-08-01", "price": 15}
print(client.post("/books", json=body).status_code)
print(len(client.get("/").json()))
```

- Run it from the package root as `python s6.py 03_restful_books_api 01_graphql_api/book.json`.

**Reading the output.**

```text
['/ GET', '/books/{b_id} GET', '/books POST', '/books/{b_id} DELETE', '/books PUT']
To Kill a Mockingbird
200
204
['1984', 'book one']
201
3
```

- The five routes are exactly the five rows of the endpoint table.
- The title, the `200`, the `204`, the changed list and the `201` match stage 4. The package code and the stage 4 script behave the same.
- The list ends with 3 records after the `POST`.

## The demonstration, in order

1. Fetch all records. The list shows two entries, books 1 and 2, with all their fields.
2. Fetch one record: enter id 1. The service returns the first record, so one record is fetched by its id.
3. Update the existing record with `PUT`.
4. Fetch the records again and see that book 1 is updated with the title `book one`.
5. Create a new record with `POST`: a whole new entity with its own id, title, author, ISBN, published date and price.
6. The response code is `201`. The code `201` means that a record was created in the database.
7. Fetch all records again. The third book is there.

```mermaid
sequenceDiagram
  participant C as Client
  participant S as Books API
  C->>S: 1 GET / (2 books)
  C->>S: 2 GET /books/1 (book 1)
  C->>S: 3 PUT /books (title: book one)
  S-->>C: 204 no content
  C->>S: 4 GET / (book one is updated)
  C->>S: 5 POST /books (new book)
  S-->>C: 201 created, id 3
  C->>S: 6 GET / (3 books)
```

- Caption: the same six calls as the numbered steps; the numbers on the arrows are the step numbers.

- This is how REST APIs are used. It is the common approach for backend applications.
- It is the basic style for RESTful microservices, with all the entities and endpoints.

:::note Correction
- In the demonstration the new book was given id 3 by hand. In the code the id is assigned by the server (largest id plus one), and an id in the body is ignored, as stage 3 shows.
:::

## Where it breaks

- The service has three weak points. Each one is shown by the run above.

| Weak point | What happens | Cause |
| --- | --- | --- |
| Restart after a write | `TypeError: list indices must be integers` | `_persist` writes the bare list, `load` expects `{"book": [...]}` |
| `POST` after deleting every book | `500` server error | `max` of an empty list raises an error |
| Unknown id on `GET` | `200` and `{}` | The code returns an empty dict instead of `404` |

- The first one is visible in the package itself. The REST module's `book.json` is a bare list of two records, with placeholder titles.
- That is the file `_persist` leaves behind. The module cannot start from it.
- The block below runs the service as shipped and with two small fixes.

```python
import json
import os
import tempfile

from fastapi import FastAPI
from fastapi.testclient import TestClient

filename = os.path.join(tempfile.mkdtemp(), "book.json")
with open(filename, "w") as f:
    json.dump({"book": [{"id": 1, "title": "1984"}]}, f)


def load():
    with open(filename) as f:
        return json.load(f)["book"]


def make_app(fixed):
    book = load()
    app = FastAPI()

    def persist():
        with open(filename, "w") as f:
            json.dump({"book": book} if fixed else book, f)

    @app.post("/books", status_code=201)
    def new_book(title: str):
        b_id = (max([b["id"] for b in book], default=0) if fixed else max([b["id"] for b in book])) + 1
        record = {"id": b_id, "title": title}
        book.append(record)
        persist()
        return record

    @app.delete("/books/{b_id}", status_code=202)
    def delete_book(b_id: int):
        book[:] = [b for b in book if b["id"] != b_id]
        persist()

    return TestClient(app, raise_server_exceptions=False)


for fixed in (False, True):
    with open(filename, "w") as f:
        json.dump({"book": [{"id": 1, "title": "1984"}]}, f)
    print("fixed" if fixed else "as shipped")
    client = make_app(fixed)
    client.post("/books", params={"title": "Dune"})
    try:
        load()
        print("  restart after one POST: ok")
    except TypeError as error:
        print("  restart after one POST fails:", error)
    with open(filename, "w") as f:
        json.dump({"book": [{"id": 1, "title": "1984"}]}, f)
    client = make_app(fixed)
    client.delete("/books/1")
    print("  POST on an empty list:", client.post("/books", params={"title": "Dune"}).status_code)
```

**Reading the output.**

```text
as shipped
  restart after one POST fails: list indices must be integers or slices, not str
  POST on an empty list: 500
fixed
  restart after one POST: ok
  POST on an empty list: 201
```

- As shipped, one `POST` is enough to break the next start. An empty list makes the next `POST` return `500`.
- With `{"book": book}` in the write and `default=0` in `max`, both problems disappear.
- A wrong value here would be a `201` on the empty-list case in the shipped version, which would mean the code had been changed.

**Line by line.**

- `json.dump({"book": book} if fixed else book, f)` keeps the wrapper that the loader expects.
- `max(..., default=0)` gives a first id of 1 for an empty list.
- `book[:] = [...]` changes the list in place, so the closure still sees it.

:::note Correction
- The README of the REST module lists negative tests for `PUT` and `DELETE` with an unknown id and says "intended 404, but see note below". The note it points to is missing.
- The run above shows that both calls do return `404`.
:::

## What one request costs on the wire

- Every REST call sends text. The cost is bytes, and bytes are time on a slow link.
- The block starts a real server on port 8000 and sends the same `GET` three times on one connection, counting every byte.

```python
import socket
import threading
import time

import uvicorn
from fastapi import FastAPI

app = FastAPI()
BOOK = {"id": 1, "title": "To Kill a Mockingbird", "author": "Harper Lee", "isbn": "978-0-06-112008-4", "publishedDate": "1960-07-11", "price": 799}


@app.get("/books/{b_id}")
def get_book(b_id: int):
    return BOOK


server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8000, log_level="critical"))
threading.Thread(target=server.run, daemon=True).start()
while not server.started:
    time.sleep(0.05)


def read_response(sock):
    buffer = b""
    while b"\r\n\r\n" not in buffer:
        buffer += sock.recv(65536)
    head, _, body = buffer.partition(b"\r\n\r\n")
    length = int([line for line in head.split(b"\r\n") if line.startswith(b"content-length")][0].split(b":")[1])
    while len(body) < length:
        body += sock.recv(65536)
    return head, body


request = b"GET /books/1 HTTP/1.1\r\nHost: localhost:8000\r\nAccept: application/json\r\n\r\n"
with socket.create_connection(("127.0.0.1", 8000)) as sock:
    for call in (1, 2, 3):
        sock.sendall(request)
        head, body = read_response(sock)
        print("call %d: request %d bytes, response head %d + body %d = %d bytes" % (call, len(request), len(head) + 4, len(body), len(head) + 4 + len(body)))
print(head.decode().replace("\r\n", " | "))
print(body.decode())
server.should_exit = True
```

**Reading the output.**

```text
call 1: request 73 bytes, response head 126 + body 130 = 256 bytes
call 2: request 73 bytes, response head 126 + body 130 = 256 bytes
call 3: request 73 bytes, response head 126 + body 130 = 256 bytes
HTTP/1.1 200 OK | date: Mon, 30 Nov 2026 19:01:03 GMT | server: uvicorn | content-length: 130 | content-type: application/json
{"id":1,"title":"To Kill a Mockingbird","author":"Harper Lee","isbn":"978-0-06-112008-4","publishedDate":"1960-07-11","price":799}
```

- The request is 73 bytes: the request line, a `Host` header and an `Accept` header.
- The response is 256 bytes: 126 bytes of headers and 130 bytes of JSON.
- The second and third call cost exactly the same. HTTP/1.1 text headers are sent in full each time.
- The body carries six fields. If the screen only shows a title and an author, four fields travelled for nothing.

**Line by line.**

- `server.started` becomes true once uvicorn is listening, so the client does not race the server.
- `read_response` reads the headers, finds `content-length`, then reads exactly that many body bytes.

:::note Added for this site
- The next experiment asks whether GraphQL saves bytes on such a request. The answer is surprising for a record this small.
:::

## Lab: the same request in three styles

- The lab computes the bytes for "get one book's title and author" in REST, GraphQL and gRPC from the package's book data.
- Its numbers come from a counting relay run on this machine and from the real Strawberry schema and protobuf library, and the lab's formulas reproduce them exactly.
- The gRPC leg uses a small books service written for this lab, not the calculator.

import BitsApiStyleLab from '@site/src/components/viz/BitsApiStyleLab';

<BitsApiStyleLab />

**What each control does.**

- Style: picks which style is animated and highlighted. All four bars always show.
- Fields wanted: the fields the screen needs. At least one stays ticked.
- Extra fields in the record: pads the record with unneeded fields (`meta_1`, `meta_2`, and so on, each holding 8 characters).
- Calls: how many identical requests the client makes.
- Reuse one connection: when off, every call opens a new connection. Round trips then count one extra per connection.
- Play, Step, Reset: walk the connection, the request and the response.
- Show data: the table of the same numbers.

**Try it yourself.**

1. Keep the defaults: GraphQL, title and author, no extra fields, 1 call.
   - GraphQL costs 144 bytes up and 203 down, 347 in all. REST costs 73 and 256, 329 in all.
   - Why: GraphQL must upload the query text, and that costs more than the two skipped fields save on a 130-byte record.
2. Move the extra fields slider to 1.
   - REST rises to 349 and now loses to GraphQL at 347. At 10 extra fields REST is 530. At 100 it is 2422, while GraphQL stays at 347.
   - Why: the GraphQL response never grows with fields the client did not ask for.
3. Set extra fields back to 0, calls to 10, and compare reuse on and off.
   - With reuse on: REST 3290, GraphQL 3470, gRPC with the full message 2601, gRPC with only the wanted fields 2241.
   - With reuse off, gRPC becomes 7020 and 6660 while REST stays at 3290, and round trips go from 11 to 20.
   - Why: a gRPC call is cheap only on a connection that stays open. Its first call carries 383 bytes of connection set-up and headers.

## Common mistakes

- **Trusting the `GET` of an unknown id.**
  - Why it feels right: the call returned `200`, so it looks fine.
  - Do instead: return `404` for a missing record, so a client can tell "empty" from "not found".
- **Using `PUT` to change one field.**
  - Why it feels right: it updates a record.
  - Do instead: send the whole record with `PUT`, or add a `PATCH` route for partial changes.
- **Sending an id in a `POST` body and expecting it to be kept.**
  - Why it feels right: the record has an id field.
  - Do instead: let the server assign the id and read it from the response.
- **Writing a different shape than you read.**
  - Why it feels right: both are "the list of books".
  - Do instead: save and load through one pair of functions, so the file shape cannot drift.
- **Choosing GraphQL for the byte saving alone.**
  - Why it feels right: it sends only what you ask for.
  - Do instead: measure. On a 130-byte record REST was lighter; the saving appears with wide records.

## Practice questions

:::note Added for this site
- The webinar had no quiz. These questions are added for practice.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Which status code does a successful `POST /books` return in this service, and what does it mean?</summary>

- It returns `201`.
- `201` means a new record was created.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A `GET /books/999` returns `200` and `{}`. Name one problem and one fix.</summary>

- Problem: the client cannot tell "not found" from an empty record.
- Fix: raise `HTTPException(status_code=404, ...)` when there is no match.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> After the demonstration `PUT`, the list order was `2, 1`. Why did book 1 move?</summary>

- The handler removes the old record and appends the new one.
- An appended record goes to the end.
- Replace it in place, by index, if order matters.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> The REST module will not start after one write. Give the cause and the one-line fix.</summary>

- `_persist` writes the bare list, while start-up reads `["book"]` from a dict.
- Fix: `json.dump({"book": book}, f)`.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> One book needs 6 fields in REST: 256 response bytes. A screen shows 2. How many bytes can GraphQL save on the response, and why can total bytes still rise?</summary>

- The GraphQL response was 203 bytes against 256, so the response is 53 bytes smaller.
- The GraphQL request is 144 bytes against 73, so the request is 71 bytes larger.
- Net: 347 against 329, which is 18 bytes more.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Why does a `PUT` with status 204 show an empty body even though the function returns a record?</summary>

- A `204` response means no content, and its body must be empty.
- The framework drops the body to follow that rule.
- Use `200` if you want to return the updated record.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Two clients `POST` at the same moment to this service. What can go wrong?</summary>

- Both can compute the same `max + 1` id before either appends.
- Two records then share an id.
- `_persist` also rewrites the whole file, so one write can overwrite the other.
- A database with a unique key or a lock on the id step removes the risk.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> From the lab: at what number of extra fields does REST first cost more than GraphQL for title and author, and what does that tell you about when to choose GraphQL?</summary>

- At 1 extra field: REST 349, GraphQL 347.
- GraphQL pays off when records are wide or the screen needs few fields.
- For small records and trusted internal callers, plain REST can be lighter.

</details>

## Go deeper

- gRPC FAQ, `https://grpc.io/docs/what-is-grpc/faq/` (opened 1 December 2026): states that gRPC runs over HTTP/2 and supports streaming.
- FastAPI tutorial, response status codes, `https://fastapi.tiangolo.com/tutorial/response-status-code/` (opened 1 December 2026): says a `204` response must not have a body.
- Course chapters: [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql) and [HTTP APIs and OpenAPI](/docs/bits/api-driven-cloud-architecture/session-1/http-apis-and-openapi).

## Check yourself

- I can say in one sentence what REST, GraphQL, gRPC and DataOps are for.
- I can name the five routes of the books API and the status code each returns.
- I can explain why a `PUT` with `204` shows no body.
- I can find and fix the bug that breaks the module after the first write.
- I can measure the bytes of one request and read the result.
- I can say when GraphQL saves bytes and when it does not.

## Where to go next

- Next chapter: [gRPC: the calculator service](/docs/bits/api-driven-cloud-architecture/webinar/web1/grpc).
- Related: [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql), the class chapter on the same two styles.
