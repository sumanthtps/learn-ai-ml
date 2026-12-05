---
id: bits-api-web1-graphql
title: "GraphQL: ask for exactly the fields you need"
sidebar_label: "Webinar 1 · GraphQL"
sidebar_position: 4
slug: /bits/api-driven-cloud-architecture/webinar/web1/graphql
description: "Why a client wants only some fields of a record, how a GraphQL layer returns just those, and how the Strawberry and FastAPI books service is built, run and measured, one stage at a time."
tags: [bits, api, webinar]
---

**In one line.** GraphQL lets the client name the fields it wants, so the server sends only those instead of the whole record.

:::note Source and status
- This chapter follows the GraphQL part of Webinar 1 of API Driven Cloud Native Solutions (S1-26_AIMLCZG549), held on 24 November 2026.
- It also uses the webinar's code package, folder `01_graphql_api`: Strawberry 0.235.0 and FastAPI 0.111.0, the versions pinned in the package's `requirements.txt`.
- Every code block here was run on Python 3.12.4 with those versions. Outputs are printed from the runs.
- The package's docstrings are left out of the listings, because the site shows code without comments. Nothing else in the code was changed.
- The package has no mutation and no subscription. Both are only discussed in the recording. A small mutation example is added and marked.
- The server was started once on a local port with `uvicorn`, and a request and the GraphiQL page were fetched from it. The GraphiQL page was not operated in a browser.
- The webinar had no quiz. The practice questions are added for this site.
:::

:::tip Before you start
- You should know what a REST endpoint and a JSON response are: see [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql).
- You should have seen the REST books API of this webinar: see [the REST chapter](/docs/bits/api-driven-cloud-architecture/webinar/web1/rest-api).
- Reading time: about 45 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - explain over-fetching and say when GraphQL removes it;
  - write a Strawberry schema and queries for it, in stages;
  - say what a GraphQL layer saves and what it does not.
:::

## In 30 seconds

- Everyday example: a shop page shows a book's title and author. The REST reply also carries ISBN, publish date and price, which the page never shows.
- With GraphQL the page asks for `title` and `author` only. The server sends back just those two.
- Analogy: a restaurant menu where you tick the dishes you want, against a waiter who brings the whole kitchen.
- GraphQL sits between the screen and the back end. The REST services behind it stay as they are.
- It saves bytes on the wire. It does not by itself make the database read smaller.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Over-fetching | The reply holds fields the client never uses | A page needs 2 fields and receives 6 |
| Under-fetching | One reply is not enough, so the client calls again | Profile first, then its posts |
| Schema | The server's list of types, fields and arguments | `type Book` with `title: String!` |
| Query | A GraphQL request that reads data | `{ books { title author } }` |
| Field | One named piece of data in a type | `title` |
| Resolver | A Python function that produces the value of a field | `def books(self)` |
| Strawberry | A Python library that builds a schema from classes and decorators | `@strawberry.type` |
| GraphiQL | A browser page for typing queries and reading answers | Opens at `/graphql` |
| Mutation | A GraphQL request that changes data | `mutation { addBook(...) }` |
| Subscription | A GraphQL request that keeps pushing updates | Live order status |

## The big picture

- Three kinds of API traffic appear in this webinar: REST, GraphQL and gRPC.
- This chapter is about the middle one: the layer between the screen and the back end.

```mermaid
flowchart LR
  UI["Screen<br/>wants title and author"] -->|"one query naming the fields"| GQL["GraphQL layer"]
  GQL -->|"reads or calls"| BE["Back-end services<br/>REST with CRUD"]
  BE -->|"full record"| GQL
  GQL -->|"only title and author"| UI
```

- Caption: the screen names the fields, the GraphQL layer trims the answer, and the back end is left alone.

## Where GraphQL sits among the three

- The three ways services talk are REST, GraphQL and gRPC (Google Remote Procedure Call).
- Most people know REST. GraphQL is the next step, and gRPC is for service to service traffic.
- REST is a simple, universal HTTP approach and is the default for public APIs.
- With REST, each operation has an endpoint: create, update, delete and fetch (the CRUD operations, create, read, update, delete).
- GraphQL is client driven: the request, and so the response, is shaped by the client. The client customises what it gets and takes only the exact information it needs.
- The REST and gRPC parts of the webinar are in [the REST chapter](/docs/bits/api-driven-cloud-architecture/webinar/web1/rest-api) and [the gRPC chapter](/docs/bits/api-driven-cloud-architecture/webinar/web1/grpc).

## Why a client should not fetch every field

- With RESTful services you get all the records with all the fields.
- Take a client application such as an e-commerce app. If it fetches all the records at one go, the server load goes up.
- Much of that data is never used, so it is an unnecessary load.
- If the client knows which fields the front-end (UI) layer displays, it can identify those fields.
- Only those fields should be fetched to the UI.
- Then the load falls, the latency (the delay before the reply) falls, and the UI loads very fast.
- This is the scenario for GraphQL: you select which fields are displayed in the UI.

### Worked example by hand

1. A book record has 6 fields: `id`, `title`, `author`, `isbn`, `publishedDate`, `price`.
2. The book page shows 2 of them: `title` and `author`.
3. A REST reply carries 6 fields. The page uses $2/6 = 33\%$ of them.
4. A GraphQL reply for the same page carries 2 fields, so 0% is wasted.

- In words: the waste is the share of fields you receive but never show.
- Failure case: if the page shows all 6 fields, GraphQL has nothing to trim. The numbers further down show it even costs a little more.

## The books example in the demo

- The same book entity is used. It has `id`, `title`, `author`, price and more.
- Fetching all the books at one go returns every field of every book.
- If you want only title and author of each book, you say so in the query. You can also ask for the price and the book details instead.
- So the query names particular fields, and only those are displayed in the UI.
- In the demo the list of all books returns `id`, `title`, author and price.
- When only particular fields are wanted, the query names just those. `title` and `author` alone can be displayed.

### The same demo as numbered steps

1. Start the books service on port 8001. The steps are in "Run the package, step by step" below.
2. Open `http://localhost:8001/graphql`. You should see the GraphiQL query page.
3. Type a query that names all fields: `{ books { id title author isbn publishedDate price } }`. You should see 2 books with 6 fields each.
4. Replace it with `{ books { title author } }`. You should see 2 books with 2 fields each.
5. If you see an error naming a field, check the spelling. A field that is not in the schema is rejected.

```mermaid
flowchart TB
  A["1. Start the service on port 8001"] --> B["2. Open /graphql"]
  B --> C["3. Query with all 6 fields"]
  C --> D["4. Query with title and author"]
  D --> E{"5. Error in the answer?"}
  E -->|"yes"| F["Check the field spelling<br/>against the schema"]
  E -->|"no"| G["Compare the two answers"]
```

- Caption: the numbered demo steps from start to comparing the two answers.

## How the back end does it: first pass

- The GraphQL service is also built with FastAPI.
- The client names the fields it wants in the query. The server returns only those exact fields.
- This is how it is managed in the GraphQL API of the package.
- The sections below rebuild the service from 4 lines to the package's own code.

## The same demo again: what is lost when every field is fetched

- With a get-all call you fetch all the records of the books. In each record you fetch the title, author, ID, publish date and price.
- The demo entity has about 6 fields. Imagine an entity with more than 100 fields.
- Fetching the whole entity from the UI, for display, then costs a lot of latency, because every field is fetched at one go.
- Often the requirement is to display only 5 to 10 fields. The rest are not required by the UI.
- The GraphQL layer solves this: the UI asks only for the fields it needs to display for the user.
- An entity has many other entries, such as a modified date or other meta fields. These are needed for monitoring, but not for the user's screen.
- So the client requires only the title, author and some useful information.
- GraphQL queries only the required, exact fields. The UI is not loaded with unnecessary data, and there is no extra delay getting the data from the back end.
- That is where GraphQL takes its place.

### A wide record, measured

- The next block builds an entity with 100 fields and 20 records, then asks for 2, 10 and 100 fields.
- It compares each reply with the REST-style reply that holds every field.

```python
import json
from dataclasses import make_dataclass

import strawberry

FIELDS = ["id", "title", "author"] + [f"meta{i}" for i in range(97)]
Wide = strawberry.type(make_dataclass("Wide", [(name, str) for name in FIELDS]))
RECORDS = [Wide(**{name: f"{name}-value-{row}" for name in FIELDS}) for row in range(20)]


@strawberry.type
class Query:
    @strawberry.field
    def entities(self) -> list[Wide]:
        return RECORDS


schema = strawberry.Schema(query=Query)

rest_body = json.dumps([r.__dict__ for r in RECORDS]).encode()
print("fields per entity:", len(FIELDS), " entities:", len(RECORDS))
print("REST-style body, every field:", len(rest_body), "bytes")

for wanted in (["title", "author"], FIELDS[:10], FIELDS):
    text = "{ entities { " + " ".join(wanted) + " } }"
    body = json.dumps(schema.execute_sync(text).data).encode()
    share = 100 * len(body) / len(rest_body)
    print("asks for %3d fields: %6d bytes (%5.1f%% of REST body); query text %d bytes" % (len(wanted), len(body), share, len(text)))
```

**Reading the output.**

```text
fields per entity: 100  entities: 20
REST-style body, every field: 56440 bytes
asks for   2 fields:   1154 bytes (  2.0% of REST body); query text 29 bytes
asks for  10 fields:   5274 bytes (  9.3% of REST body); query text 74 bytes
asks for 100 fields:  56454 bytes (100.0% of REST body); query text 701 bytes
```

- Asking for 2 of 100 fields gives 1,154 bytes, which is 2.0% of 56,440. That matches the hand share $2/100 = 2\%$.
- Asking for 10 fields gives 9.3%, close to $10/100$.
- Asking for all 100 fields gives 56,454 bytes, 14 bytes more than REST. GraphQL adds a wrapper, so there is no gain when you want everything.
- The query itself is tiny when it names 2 fields (29 bytes). It grows to 701 bytes when it names all 100.
- These are sizes of the data only, not of the HTTP headers.

**Line by line.**

- `make_dataclass` builds a class with 100 string fields at run time, and `strawberry.type(...)` turns it into a GraphQL type.
- `FIELDS[:10]` is the first 10 field names, so the middle query asks for 10 fields.
- `execute_sync` runs a query on the schema in the same process, without a web server.

## Questions about where the GraphQL layer sits

### Where does the backend logic go?

**A reader would ask: Is the backend logic written in a generic way, fetching all the attributes, with a GraphQL query layer on top that filters what is required?**

- The REST APIs are the common approach in which all the back-end services are written.
- In all the back-end microservices you use REST with the CRUD operations.
- You create all the methods, API flows, service layer and implementation in REST only.
- Between the back end and the UI is where GraphQL takes place.
- Take one employee's information or one book's information. The REST API with all its fields is already written in the back end.
- GraphQL optimises the load as a middle layer between the UI and the back end.
- Whenever the UI calls, the GraphQL layer is triggered. It checks what is really required from the client side.
- The REST API from the back end stays as it is and is not disturbed.
- GraphQL decides what is displayed in the UI and what is unnecessary load, so the latency decreases.
- This is the layer that comes between the UI and the back end.

### Can one query join two services?

**A reader would ask: With one REST API for a customer's basic details (name, gender, date of birth) and another for address details (city, state, country, pin code), can one GraphQL query combine both, or fetch only the required output from each?**

- Yes, exactly. It is a layer that identifies what is required from the UI, and only that is fetched for the UI.

```mermaid
sequenceDiagram
  participant UI as Screen
  participant G as GraphQL layer
  participant C as Customer REST service
  participant A as Address REST service
  UI->>G: one query: name and city
  G->>C: GET customer
  C-->>G: name, gender, date of birth
  G->>A: GET address
  A-->>G: city, state, country, pin code
  G-->>UI: name and city only
```

- Caption: one query from the screen, one call to each REST service, and a trimmed reply.

### Are both REST APIs triggered, and is the output filtered afterwards?

**A reader would ask: Are both REST APIs triggered, their JSON or XML output collected, and only then the required part extracted?**

- No. While the API is triggered, GraphQL extracts what is required.
- The UI triggers one call, such as a get call. GraphQL looks at which fields are to be displayed in the UI.
- From there it fetches from the back end only the data required.
- With a traditional REST API directly, all the fields are returned. The UI gets all the metadata and data of the complete JSON as the response.
- With a GraphQL layer in between, whenever the UI triggers a call, the layer filters the response with the required fields, and only then is it displayed.
- So GraphQL optimises there and then. It does not fetch and then filter. It filters and then fetches.

:::note Correction
- What GraphQL really does is run only the resolvers for the fields in the query. A field the query does not name is never computed, and a nested service the query does not name is never called.
- The data a resolver already loaded is not narrowed: the customer REST service still returns every one of its fields to the GraphQL layer. The trimming is of what goes to the client.
- Two measured runs are below.
:::

### Measured: which resolvers run

- The next block gives `Book` two computed fields, `title` and `price`, and counts how often each resolver runs.
- `load_book` stands for the data read.

```python
import json
import strawberry

calls = {"load_book": 0, "price": 0, "title": 0}
RECORD = {"id": 1, "title": "To Kill a Mockingbird", "author": "Harper Lee", "price": 799}


def load_book():
    calls["load_book"] += 1
    return RECORD


@strawberry.type
class Book:
    id: int
    author: str

    @strawberry.field
    def title(self) -> str:
        calls["title"] += 1
        return RECORD["title"]

    @strawberry.field
    def price(self) -> int:
        calls["price"] += 1
        return RECORD["price"]


@strawberry.type
class Query:
    @strawberry.field
    def book(self) -> Book:
        record = load_book()
        return Book(id=record["id"], author=record["author"])


schema = strawberry.Schema(query=Query)

for text in ["{ book { title author } }", "{ book { price } }", "{ book { id } }"]:
    for key in calls:
        calls[key] = 0
    data = schema.execute_sync(text).data
    print(text, "->", data, calls)
```

**Reading the output.**

```text
{ book { title author } } -> {'book': {'title': 'To Kill a Mockingbird', 'author': 'Harper Lee'}} {'load_book': 1, 'price': 0, 'title': 1}
{ book { price } } -> {'book': {'price': 799}} {'load_book': 1, 'price': 1, 'title': 0}
{ book { id } } -> {'book': {'id': 1}} {'load_book': 1, 'price': 0, 'title': 0}
```

- The `title` resolver ran once when `title` was asked for, and zero times otherwise. The same is true for `price`.
- That is the true part of "filter, then fetch": a field that is not named is not fetched.
- `load_book` ran once for every query. The parent record was always read, because the `book` field itself was asked for.
- So the saving is in the reply and in the fields you compute, not in the first read.

**Line by line.**

- `calls` is a counter dictionary, one slot per resolver.
- `title` and `price` are fields with their own resolver methods. `id` and `author` are plain attributes, set when `Book(...)` is built.
- The loop resets the counters before each query, so each printed line shows one query only.

### Measured: a customer and an address service

- This block is added for this site.
- It builds the customer and address services from the question as two small FastAPI apps. A GraphQL layer calls them, and a log records each call.

```python
import strawberry
from fastapi import FastAPI
from fastapi.testclient import TestClient

customer_api = FastAPI()
address_api = FastAPI()


@customer_api.get("/customers/{cid}")
def customer(cid: int):
    return {"id": cid, "name": "Asha Rao", "gender": "F", "dateOfBirth": "1990-04-02"}


@address_api.get("/addresses/{cid}")
def address(cid: int):
    return {"city": "Pune", "state": "MH", "country": "India", "pinCode": "411001"}


customer_http = TestClient(customer_api)
address_http = TestClient(address_api)
log = []


def call(client, path):
    response = client.get(path)
    log.append((path, sorted(response.json()), len(response.content)))
    return response.json()


@strawberry.type
class Address:
    city: str
    state: str
    country: str
    pinCode: str


@strawberry.type
class Customer:
    id: int
    name: str
    gender: str
    dateOfBirth: str

    @strawberry.field
    def address(self) -> Address:
        return Address(**call(address_http, f"/addresses/{self.id}"))


@strawberry.type
class Query:
    @strawberry.field
    def customer(self, id: int) -> Customer:
        return Customer(**call(customer_http, f"/customers/{id}"))


schema = strawberry.Schema(query=Query)

for text in ["{ customer(id: 7) { name } }", "{ customer(id: 7) { name address { city } } }"]:
    log.clear()
    data = schema.execute_sync(text).data
    print(text)
    print("  GraphQL answer :", data)
    for path, keys, size in log:
        print("  REST call      :", path, "returned", len(keys), "fields,", size, "bytes")
```

**Reading the output.**

```text
{ customer(id: 7) { name } }
  GraphQL answer : {'customer': {'name': 'Asha Rao'}}
  REST call      : /customers/7 returned 4 fields, 66 bytes
{ customer(id: 7) { name address { city } } }
  GraphQL answer : {'customer': {'name': 'Asha Rao', 'address': {'city': 'Pune'}}}
  REST call      : /customers/7 returned 4 fields, 66 bytes
  REST call      : /addresses/7 returned 4 fields, 65 bytes
```

- A query for `name` makes 1 REST call. The address service is not called at all.
- A query for `name` and `address { city }` makes 2 REST calls, one per service.
- Each REST call still returns all of its 4 fields. The client gets 1 and 2 fields.
- One query reaches two services. That is the combining the reader asked about.
- Failure case: if a resolver always called the address service, the second call would happen even for `name` alone. The saving depends on how the resolvers are written.

**Line by line.**

- `TestClient(customer_api)` calls a FastAPI app inside the same process, so no port is opened.
- The `address` field of `Customer` is a resolver, so it runs only when the query names `address`.
- `log` collects the path, the field names and the size of every REST call.

### The service in the demo

- The service is called GraphQL Books API.
- For the demo, only a get call is written. From the get call you fetch whatever fields you want for the UI.

### One layer between UI and back end, one between services

- GraphQL is a layer between the UI and the back end.
- gRPC is completely different: it is service to service communication.
- Example: an order service and a payment service continuously need information from each other. That is the topic of [the gRPC chapter](/docs/bits/api-driven-cloud-architecture/webinar/web1/grpc).

## The back-end code, built in stages

- Each stage adds one idea and is run before the next.
- The last stage is the package's own code.

```mermaid
flowchart LR
  S1["Stage 1<br/>one field"] --> S2["Stage 2<br/>Book type"]
  S2 --> S3["Stage 3<br/>list, argument, data"]
  S3 --> S4["Stage 4<br/>mounted on FastAPI"]
  S4 --> S5["Stage 5<br/>the package files"]
```

- Caption: five stages, each adds one idea, and the fifth equals the package.

### Stage 1: the smallest schema

- The goal is one field that returns a fixed string, queried without a server.

```python
import strawberry


@strawberry.type
class Query:
    @strawberry.field
    def title(self) -> str:
        return "To Kill a Mockingbird"


schema = strawberry.Schema(query=Query)
result = schema.execute_sync("{ title }")
print(result.data)
print(result.errors)
```

**Reading the output.**

```text
{'title': 'To Kill a Mockingbird'}
None
```

- `result.data` mirrors the query: you asked for `title` and got `title`.
- `result.errors` is `None`. A wrong query would fill it, as stage 3 shows.

**Line by line.**

- `@strawberry.type` turns a Python class into a GraphQL object type. The class named `Query` is the root every query starts from.
- `@strawberry.field` marks a method as a field. The return annotation `-> str` becomes the field's type.
- `strawberry.Schema(query=Query)` builds the schema from the classes. The Strawberry documentation says the type name defaults to the class name, and Python snake_case names become camelCase.

### Stage 2: a Book type with several fields

- The goal is a `Book` type, so the same request can ask for different fields.

```python
import strawberry


@strawberry.type
class Book:
    id: int
    title: str
    author: str
    price: int


@strawberry.type
class Query:
    @strawberry.field
    def book(self) -> Book:
        return Book(id=1, title="To Kill a Mockingbird", author="Harper Lee", price=799)


schema = strawberry.Schema(query=Query)

for text in ["{ book { title } }", "{ book { title author } }", "{ book { id title author price } }"]:
    result = schema.execute_sync(text)
    print(text, "->", result.data)

print(schema)
```

**Reading the output.**

```text
{ book { title } } -> {'book': {'title': 'To Kill a Mockingbird'}}
{ book { title author } } -> {'book': {'title': 'To Kill a Mockingbird', 'author': 'Harper Lee'}}
{ book { id title author price } } -> {'book': {'id': 1, 'title': 'To Kill a Mockingbird', 'author': 'Harper Lee', 'price': 799}}
type Book {
  id: Int!
  title: String!
  author: String!
  price: Int!
}

type Query {
  book: Book!
}
```

- The resolver always builds a full `Book` with all 4 fields. Each reply holds only the fields that the query names.
- `print(schema)` shows the schema in GraphQL's own language. `Int!` means an integer that is never null.

**Line by line.**

- The class attributes `id`, `title`, `author` and `price` are the fields. Their annotations are the types.
- `Book(id=1, ...)` is an ordinary Python object. GraphQL picks fields from it afterwards.

### Stage 3: a list, an argument, data and a bad query

- The goal is two books in a list, a lookup by id with a default, and a look at a wrong query.
- The data is the package's `book.json`, held in a list here.

```python
import strawberry

BOOKS = [
    {"id": 1, "title": "To Kill a Mockingbird", "author": "Harper Lee", "isbn": "978-0-06-112008-4", "publishedDate": "1960-07-11", "price": 799},
    {"id": 2, "title": "1984", "author": "George Orwell", "isbn": "978-0-452-28423-4", "publishedDate": "1949-06-08", "price": 10},
]


@strawberry.type
class Book:
    id: int
    title: str
    author: str
    isbn: str
    publishedDate: str
    price: int


@strawberry.type
class Query:
    @strawberry.field
    def books(self) -> list[Book]:
        return [Book(**record) for record in BOOKS]

    @strawberry.field
    def book(self, id: int = 1) -> Book:
        matches = [b for b in BOOKS if b["id"] == id]
        if not matches:
            return Book(id=id, title="Not Found", author="", isbn="", publishedDate="", price=0)
        return Book(**matches[0])


schema = strawberry.Schema(query=Query)

queries = [
    "{ books { id title author price } }",
    "{ books { title author } }",
    "{ book { title } }",
    "{ book(id: 2) { title publishedDate } }",
    "{ book(id: 99) { id title price } }",
    "{ book(id: 2) { title colour } }",
]
for text in queries:
    result = schema.execute_sync(text)
    print(text)
    print("  data  :", result.data)
    print("  errors:", [e.message for e in result.errors] if result.errors else None)
```

**Reading the output.** A log line from Strawberry about the last query appears first on the error stream. The printed lines were:

```text
{ books { id title author price } }
  data  : {'books': [{'id': 1, 'title': 'To Kill a Mockingbird', 'author': 'Harper Lee', 'price': 799}, {'id': 2, 'title': '1984', 'author': 'George Orwell', 'price': 10}]}
  errors: None
{ books { title author } }
  data  : {'books': [{'title': 'To Kill a Mockingbird', 'author': 'Harper Lee'}, {'title': '1984', 'author': 'George Orwell'}]}
  errors: None
{ book { title } }
  data  : {'book': {'title': 'To Kill a Mockingbird'}}
  errors: None
{ book(id: 2) { title publishedDate } }
  data  : {'book': {'title': '1984', 'publishedDate': '1949-06-08'}}
  errors: None
{ book(id: 99) { id title price } }
  data  : {'book': {'id': 99, 'title': 'Not Found', 'price': 0}}
  errors: None
{ book(id: 2) { title colour } }
  data  : None
  errors: ["Cannot query field 'colour' on type 'Book'."]
```

- `books` returns a list, and each book is trimmed to the named fields.
- `book` with no argument gives book 1, because the default is `id: int = 1`.
- `book(id: 99)` does not fail. It returns a placeholder with the title "Not Found" and price 0. A caller must check the title, because there is no error to catch.
- A field that is not in the schema (`colour`) is rejected before any resolver runs. `data` is `None` and `errors` says why.

**Line by line.**

- `Book(**record)` unpacks a dictionary into the keyword arguments of `Book`. The dictionary keys must equal the field names, which is why `publishedDate` is written in camel case in the class.
- `list[Book]` as a return type becomes `[Book!]!` in the schema.
- The `if not matches` branch is the placeholder. It keeps a live demo from crashing on a bad id.

### Stage 4: mount it on a web server

- The goal is to answer real HTTP requests: a `POST` with a JSON body and a `GET` that opens the query page.

```python
import json
import strawberry
from fastapi import FastAPI
from fastapi.testclient import TestClient
from strawberry.fastapi import GraphQLRouter


@strawberry.type
class Query:
    @strawberry.field
    def title(self) -> str:
        return "To Kill a Mockingbird"


schema = strawberry.Schema(query=Query)
app = FastAPI()
app.include_router(GraphQLRouter(schema), prefix="/graphql")

client = TestClient(app)
body = {"query": "{ title }"}
response = client.post("/graphql", json=body)
print(response.status_code)
print(response.headers["content-type"])
print(response.json())
print("request body bytes :", len(json.dumps(body).encode()))
print("response body bytes:", len(response.content))
page = client.get("/graphql", headers={"accept": "text/html"})
print(page.status_code, page.headers["content-type"], "GraphiQL" in page.text)
```

**Reading the output.**

```text
200
application/json
{'data': {'title': 'To Kill a Mockingbird'}}
request body bytes : 22
response body bytes: 44
200 text/html; charset=utf-8 True
```

- The query travels as JSON in the body of a `POST` to `/graphql`. The answer is JSON with a `data` key.
- A browser `GET` to the same address returns an HTML page that contains "GraphiQL". That is the query editor.
- There is one URL for every query. In REST each operation has its own path.

**Line by line.**

- `GraphQLRouter(schema)` wraps the schema as a FastAPI router. `include_router(..., prefix="/graphql")` puts it at `/graphql`.
- The `accept: text/html` header is what a browser sends, and it makes the router return the editor page.

### Stage 5: the package's own code

- The goal is the real files of `01_graphql_api`, split by job, run through one script.
- The script writes the files into a temporary folder, so it needs nothing else. The data is the package's `book.json`.
- It then repeats the queries and prints each reply's size and the number of file reads.

```python
import json
import sys
import tempfile
from pathlib import Path

FILES = {
    ".env.example": "GRAPHQL_HOST=0.0.0.0\nGRAPHQL_PORT=8001\nGRAPHQL_DATA_FILE=book.json\nENABLE_GRAPHIQL=true\n",
    "config.py": """import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    HOST: str = os.getenv("GRAPHQL_HOST", "0.0.0.0")
    PORT: int = int(os.getenv("GRAPHQL_PORT", "8001"))
    DATA_FILE: str = os.getenv("GRAPHQL_DATA_FILE", "book.json")
    ENABLE_GRAPHIQL: bool = os.getenv("ENABLE_GRAPHIQL", "true").lower() == "true"


settings = Settings()
""",
    "book_data.py": """import json
import os
from typing import List, Dict

from config import settings


def _resolve_data_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, settings.DATA_FILE)


def load_books() -> List[Dict]:
    with open(_resolve_data_path(), "r") as f:
        data = json.load(f)
    return data.get("book", [])


def get_book_by_id(book_id: int) -> Dict:
    matches = [b for b in load_books() if b["id"] == book_id]
    return matches[0] if matches else {}
""",
    "schema.py": """from typing import List
import strawberry

from book_data import load_books, get_book_by_id


@strawberry.type
class Book:
    id: int
    title: str
    author: str
    isbn: str
    publishedDate: str
    price: int


@strawberry.type
class Query:
    @strawberry.field
    def book(self, id: int = 1) -> Book:
        record = get_book_by_id(id)
        if not record:
            return Book(id=id, title="Not Found", author="", isbn="", publishedDate="", price=0)
        return Book(**record)

    @strawberry.field
    def books(self) -> List[Book]:
        return [Book(**record) for record in load_books()]


schema = strawberry.Schema(query=Query)
""",
    "main.py": """from fastapi import FastAPI
from strawberry.fastapi import GraphQLRouter

from config import settings
from schema import schema

graphql_app = GraphQLRouter(schema, graphiql=settings.ENABLE_GRAPHIQL)

app = FastAPI(title="GraphQL Books API")
app.include_router(graphql_app, prefix="/graphql")


@app.get("/")
def root():
    return {"service": "graphql-books-api", "status": "ok", "graphql_endpoint": "/graphql"}
""",
}
DATA = {"book": [
    {"id": 1, "title": "To Kill a Mockingbird", "author": "Harper Lee", "isbn": "978-0-06-112008-4", "publishedDate": "1960-07-11", "price": 799},
    {"id": 2, "title": "1984", "author": "George Orwell", "isbn": "978-0-452-28423-4", "publishedDate": "1949-06-08", "price": 10},
]}

folder = Path(tempfile.mkdtemp())
for name, text in FILES.items():
    (folder / name).write_text(text)
(folder / "book.json").write_text(json.dumps(DATA))
sys.path.insert(0, str(folder))

import book_data
import schema as schema_module
from fastapi.testclient import TestClient
from main import app

reads = {"count": 0}
original = book_data.load_books


def counting_load():
    reads["count"] += 1
    return original()


book_data.load_books = counting_load
schema_module.load_books = counting_load


@app.get("/rest-books")
def rest_books():
    return book_data.load_books()


client = TestClient(app)
print(client.get("/").json())
print(schema_module.schema)

cases = [
    "{ books { title author } }",
    "{ books { id title author isbn publishedDate price } }",
    "{ book(id: 2) { title } }",
    "{ book { title } }",
    "{ book(id: 7) { title price } }",
]
for text in cases:
    reads["count"] = 0
    response = client.post("/graphql", json={"query": text})
    print("%-56s %3d bytes, file reads %d" % (text, len(response.content), reads["count"]))
    print("   ", response.json())

reads["count"] = 0
rest = client.get("/rest-books")
print("%-56s %3d bytes, file reads %d" % ("GET /rest-books (every field)", len(rest.content), reads["count"]))

bad = client.post("/graphql", json={"query": "{ book { rating } }"})
print(bad.status_code, bad.json()["errors"][0]["message"])

names = schema_module.schema.execute_sync("{ __schema { types { name } } }").data["__schema"]["types"]
print([t["name"] for t in names if not t["name"].startswith("__")])
```

**Reading the output.** Strawberry again logs the failed query on the error stream before these lines.

```text
{'service': 'graphql-books-api', 'status': 'ok', 'graphql_endpoint': '/graphql'}
type Book {
  id: Int!
  title: String!
  author: String!
  isbn: String!
  publishedDate: String!
  price: Int!
}

type Query {
  book(id: Int! = 1): Book!
  books: [Book!]!
}
{ books { title author } }                               127 bytes, file reads 1
    {'data': {'books': [{'title': 'To Kill a Mockingbird', 'author': 'Harper Lee'}, {'title': '1984', 'author': 'George Orwell'}]}}
{ books { id title author isbn publishedDate price } }   292 bytes, file reads 1
    {'data': {'books': [{'id': 1, 'title': 'To Kill a Mockingbird', 'author': 'Harper Lee', 'isbn': '978-0-06-112008-4', 'publishedDate': '1960-07-11', 'price': 799}, {'id': 2, 'title': '1984', 'author': 'George Orwell', 'isbn': '978-0-452-28423-4', 'publishedDate': '1949-06-08', 'price': 10}]}}
{ book(id: 2) { title } }                                 37 bytes, file reads 1
    {'data': {'book': {'title': '1984'}}}
{ book { title } }                                        54 bytes, file reads 1
    {'data': {'book': {'title': 'To Kill a Mockingbird'}}}
{ book(id: 7) { title price } }                           54 bytes, file reads 1
    {'data': {'book': {'title': 'Not Found', 'price': 0}}}
GET /rest-books (every field)                            248 bytes, file reads 1
200 Cannot query field 'rating' on type 'Book'.
['Query', 'Book', 'Int', 'String', 'Boolean']
```

- The schema printed from the package matches the one built by hand in stages 2 and 3. The package adds `isbn` and `publishedDate`.
- The reply for `title` and `author` is 127 bytes. The REST-style reply with every field is 248 bytes. That is $127/248 = 51\%$ with only 2 books, and the share falls as records grow.
- The reply for all 6 fields is 292 bytes, larger than the 248 of REST. The extra 44 bytes are 19 for the `data` and `books` wrapper and 25 for spaces after colons and commas (computed from the same data).
- Every query read the JSON file once and in full, even `book(id: 2) { title }`. GraphQL trimmed the reply, not the read.
- Book 7 does not exist and the reply is still a normal answer, with title "Not Found".
- A bad field gives HTTP status 200 and an `errors` list. A client must look at the body, not only at the status.
- `__schema` is the built-in way a client asks the server what it supports. The printed names are the types of this schema.

**Line by line.**

- `config.py` reads four settings from the environment, with defaults. `.env.example` lists the same four. Copy it to `.env` to change them.
- `book_data.py` keeps file access in one place. Its docstring says the GraphQL layer should not know whether the data is a file or a database.
- `schema.py` holds the `Book` type, the `Query` type and the schema. The `book` resolver calls `get_book_by_id`, and `books` calls `load_books`.
- `main.py` builds the router with `graphiql=settings.ENABLE_GRAPHIQL`, so the editor page can be switched off. It also adds a `/` health check.
- The counting lines (`counting_load`, the two assignments, and `/rest-books`) are only for measuring. They are not in the package.
- Patching `schema_module.load_books` as well is needed because `schema.py` imported the name directly.

:::note Correction
- The package's `README.md` shows a code flow with a hand-typed data list, port 8000 and `strawberry.asgi.GraphQL`. The code does read `book.json`, listens on port 8001 and uses `GraphQLRouter`.
- Trust the code. Use port 8001, as in the README's run commands.
:::

## Run the package, step by step

- These steps use the package folder `01_graphql_api`. The README gives Windows commands, so the activation line differs on macOS and Linux.

1. Create a virtual environment: `python3 -m venv myenv`, then activate it (`source myenv/bin/activate` on macOS and Linux).
   - Check: the prompt shows the environment name.
2. Install the packages pinned in `requirements.txt`: `fastapi`, `uvicorn`, `pydantic`, `strawberry-graphql[fastapi]`, `graphql-core` and `python-dotenv`.
   - Check: `pip list` shows Strawberry 0.235.0.
3. Copy `.env.example` to `.env`: `cp .env.example .env`.
   - Check: the file holds `GRAPHQL_PORT=8001`. Without a `.env` the same defaults apply.
4. Start the server from inside the folder: `uvicorn main:app --reload --port 8001`.
   - Check: the log says the app is running on port 8001. If it says the port is in use, pick another and use it in the URLs.
5. Open `http://localhost:8001/graphql`.
   - Check: the GraphiQL page appears. If you see only JSON, the browser did not send `accept: text/html`, or `ENABLE_GRAPHIQL` is `false`.
6. Paste a query and run it, for example `{ books { title author } }`.
   - Check: the right-hand pane shows the `data` object.
7. Open `http://localhost:8001/` for the health reply.
   - Check: it shows `"status": "ok"`.

```mermaid
flowchart TB
  A["1. Create the virtual environment"] --> B["2. Install the pinned packages"]
  B --> C["3. Copy .env.example to .env"]
  C --> D["4. uvicorn main:app on port 8001"]
  D --> E["5. Open /graphql"]
  E --> F["6. Run a query"]
  F --> G["7. Open / for the health reply"]
```

- Caption: the seven setup steps, matching the numbered list above.

- A server started this way with the package files returned the same reply as the test client: status 200, JSON `data`, and an HTML page for the browser `GET`.

### What happens on one request

1. The browser opens `/graphql` and receives the GraphiQL editor.
2. You press run. The page sends a `POST /graphql` with a JSON body `{"query": "..."}`.
3. The router parses the query text and checks it against the schema.
4. For each field named in the query, the matching resolver runs.
5. A resolver calls the data layer and returns `Book` objects.
6. Strawberry keeps only the fields named in the query and writes the JSON `{"data": ...}`.
7. If the check in step 3 fails, no resolver runs and an `errors` list comes back.

```mermaid
sequenceDiagram
  participant B as Browser
  participant R as GraphQLRouter
  participant S as Schema
  participant Q as Query resolver
  participant D as book_data
  B->>R: POST /graphql with the query text
  R->>S: parse and validate
  S-->>R: valid, or errors and stop
  R->>Q: run books or book
  Q->>D: load_books or get_book_by_id
  D-->>Q: records from book.json
  Q-->>R: Book objects
  R-->>B: JSON with only the named fields
```

- Caption: one request from the browser, through validation, the resolver and the data layer, and back.

## GraphQL beside REST and gRPC

- REST is for public APIs and for the CRUD operations. All back-end service implementations use REST.
- On top of REST you use GraphQL for client-driven aggregation: only the exact information the user needs.
- Between microservices you use gRPC for internal service to service communication.
- The payload in REST and in GraphQL is JSON. gRPC uses a binary protocol buffer, which is used in serialisation.
- The transport is HTTP/1.1 for REST. GraphQL is also HTTP/1.1 in this comparison, and gRPC uses HTTP/2.
- Over-fetching and under-fetching are a common issue for REST.
  - The CRUD operations and the back-end service are ready, but the client needs only some data.
  - Loading all the data for the UI is the common problem.
- GraphQL solves this by design, with a client-driven approach. The user fetches whatever is required from the UI.
- The row on fixed messages does not apply to gRPC, because gRPC is an internal communication between services.
- Streaming: with REST, any API call fetches all the data and there is no connection reuse.
  - A front-end call fetches all the data automatically.
  - Such an approach makes many calls to the database, which can break and add latency for every service.
- For GraphQL, subscription is the extension used for streaming. For gRPC, streaming is native and two-way between services.

| Point | REST | GraphQL | gRPC |
| --- | --- | --- | --- |
| Used for | Public APIs, CRUD, back-end services | Client-driven aggregation | Internal service to service |
| Payload | JSON | JSON | Protocol buffers (binary) |
| Transport | HTTP/1.1 | HTTP/1.1 | HTTP/2 |
| Over-fetching and under-fetching | Common | Solved by design, client chooses fields | Not a concern, internal calls |
| Streaming | No connection reuse | Subscription extension | Native, two-way |

:::note Correction
- REST replies are not always JSON. The same resource can be returned as XML, as the REST and GraphQL chapter of session 1 shows. JSON is the usual choice.
- Under-fetching means one reply is too little, so the client calls again (the N plus one problem, in the session 1 chapter). GraphQL fixes it by letting one query reach several sources, as in the customer and address example.
:::

## Beyond the package

### Added for this site: a mutation

:::note Added for this site
- The package has queries only. The recording says CRUD operations stay in REST.
- GraphQL also has the `mutation` operation for changing data. This block adds one to show the shape.
:::

```python
import strawberry

BOOKS = [
    {"id": 1, "title": "To Kill a Mockingbird", "author": "Harper Lee", "price": 799},
    {"id": 2, "title": "1984", "author": "George Orwell", "price": 10},
]


@strawberry.type
class Book:
    id: int
    title: str
    author: str
    price: int


@strawberry.type
class Query:
    @strawberry.field
    def books(self) -> list[Book]:
        return [Book(**b) for b in BOOKS]


@strawberry.type
class Mutation:
    @strawberry.mutation
    def add_book(self, title: str, author: str, price: int) -> Book:
        record = {"id": max(b["id"] for b in BOOKS) + 1, "title": title, "author": author, "price": price}
        BOOKS.append(record)
        return Book(**record)


schema = strawberry.Schema(query=Query, mutation=Mutation)

created = schema.execute_sync('mutation { addBook(title: "Dune", author: "Frank Herbert", price: 450) { id title } }')
print(created.data)
print(schema.execute_sync("{ books { id title } }").data)
print(schema.execute_sync('query { addBook(title: "x", author: "y", price: 1) { id } }').errors[0].message.splitlines()[0])
```

**Reading the output.**

```text
{'addBook': {'id': 3, 'title': 'Dune'}}
{'books': [{'id': 1, 'title': 'To Kill a Mockingbird'}, {'id': 2, 'title': '1984'}, {'id': 3, 'title': 'Dune'}]}
Cannot query field 'addBook' on type 'Query'.
```

- The mutation returned the new book with the fields asked for: `id` and `title`.
- A later query lists 3 books, so the change is stored for this run.
- The Python method `add_book` appears as `addBook` in the query. Strawberry converts snake_case to camelCase.
- A mutation cannot be called inside a `query`. The third line is the rejection.

### Subscriptions

- A subscription keeps the connection open and pushes updates, such as a live order status.
- This is the extension the recording names for streaming in GraphQL. It is not in the package and was not run here.

## Common mistakes

1. **Thinking GraphQL replaces the REST back end.**
   - Why it feels right: the client talks to GraphQL only, so REST seems gone.
   - Do instead: keep REST for the CRUD services and use GraphQL as the layer for screens.
2. **Believing the database read gets smaller.**
   - Why it feels right: "filter first, then fetch" sounds like a smaller query.
   - Do instead: measure. The package read the whole file for every query. The saving is in the reply and in unneeded field and service calls.
3. **Using GraphQL when every field is wanted.**
   - Why it feels right: it is the newer style.
   - Do instead: with all 6 fields the reply was 292 bytes against 248 for REST. Pick GraphQL for screens that need different slices.
4. **Trusting the HTTP status to show a failed query.**
   - Why it feels right: REST uses 404 and 400 for failures.
   - Do instead: read the `errors` list in the body. A bad field came back with status 200.
5. **Expecting an error for an unknown id.**
   - Why it feels right: REST would give 404.
   - Do instead: this package returns a "Not Found" placeholder. Check the title, or change the resolver to raise an error.

## Practice questions

:::note Added for this site
- The webinar had no quiz. These questions are written for this site and use the numbers printed above.
:::

<details>
<summary><strong>Q1 (Easy).</strong> A page shows 5 of 100 fields of a record. What share of a REST reply does it use?</summary>

- The share is $5/100 = 5\%$.
- The other 95% is over-fetching.
- A GraphQL query naming the 5 fields would send about that 5%, plus the wrapper.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What does the query `{ books { title author } }` return for the package's data?</summary>

- A `data` object with a `books` list of 2 items.
- Each item holds only `title` and `author`.
- The reply is 127 bytes, as printed in stage 5.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Why did the all-fields GraphQL reply (292 bytes) come out larger than the REST reply (248 bytes)?</summary>

- GraphQL wraps the list in a `data` object and a `books` key, which is 19 bytes.
- Strawberry's JSON has spaces after colons and commas, which is 25 bytes.
- Together that is 44 extra bytes when nothing is trimmed.
- GraphQL pays off only when the client leaves fields out.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A query asks only for `name`. Is the address service called? What if the query also names `address`?</summary>

- With only `name`, 1 REST call is made, to the customer service.
- With `name` and `address { city }`, 2 calls are made.
- The nested `address` resolver runs only when named.
- This holds only if the resolver is written that way.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> The recording says GraphQL filters and then fetches. In the package, how many times was the file read for `{ book(id: 2) { title } }`, and what does that say?</summary>

- The file was read once, in full.
- The data layer loaded every book and picked one.
- So filtering happened at the reply, not at the read.
- "Filter then fetch" is true for resolvers of unnamed fields, as the counter block showed.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> A caller sends `book(id: 99)` and gets status 200. How would you tell that the book does not exist, and how would you change the package to signal it as an error?</summary>

- Today you check that `title` equals "Not Found" and `price` equals 0.
- To make it an error, raise an exception in the `book` resolver when `get_book_by_id` returns an empty dictionary.
- The `book` field is non-null, so Strawberry returns `data` as `null` and fills `errors`.
- Choosing between a placeholder and an error is a design decision. Raising an error is easier for callers to handle.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> The README flow says port 8000 and the code says 8001. Which do you follow, and how do you confirm it?</summary>

- Follow the code: `config.py` defaults to 8001, and the README's run command also uses `--port 8001`.
- Confirm by running the server and reading the port in the log line.
- The REST books service uses port 8000, so two services can run side by side.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Give one case where you would keep a plain REST call even though a GraphQL layer exists.</summary>

- A write operation such as creating a book. The recording keeps CRUD in REST, and the package has no mutation.
- A call from one internal service to another, where gRPC or REST is the choice.
- Any client that always needs the whole record, where GraphQL only adds the wrapper.

</details>

## Go deeper

- Queries | GraphQL, `https://graphql.org/learn/queries/`, opened 1 December 2026: fields, arguments, aliases and the `query`, `mutation` and `subscription` operation types.
- Object types | Strawberry, `https://strawberry.rocks/docs/types/object-types`, opened 1 December 2026: `@strawberry.type`, type names from class names and camelCase conversion.
- The package's `01_graphql_api/README.md` and its four Python files, read for this chapter.
- Session 1 of the course: [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql), for the N plus one problem, introspection and AppSync.

## Check yourself

- I can explain over-fetching with a numeric example.
- I can write a Strawberry type and a `Query` with a field and an argument.
- I can write a query that returns only 2 of 6 fields.
- I can run the books service on port 8001 and open GraphiQL.
- I can say what GraphQL trims (the reply) and what it does not (the data read).
- I can explain how one query can reach two REST services.
- I can name the three layers: REST for services, GraphQL for screens, gRPC between services.

## Where to go next

- Next chapter in this webinar: [the DataOps pipeline tasks](/docs/bits/api-driven-cloud-architecture/webinar/web1/dataops-tasks), where the data steps of the webinar start.
- Related: [the gRPC calculator](/docs/bits/api-driven-cloud-architecture/webinar/web1/grpc), for service to service calls.
- Class chapters: [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql) and [gRPC and versioning](/docs/bits/api-driven-cloud-architecture/session-1/grpc-and-versioning).
