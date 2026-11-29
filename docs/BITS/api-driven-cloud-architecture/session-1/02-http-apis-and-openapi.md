---
id: bits-api-s1-http-openapi
title: "HTTP APIs and the OpenAPI specification"
sidebar_label: "2 · HTTP APIs and OpenAPI"
sidebar_position: 2
slug: /bits/api-driven-cloud-architecture/session-1/http-apis-and-openapi
description: "HTTP API components, endpoints, requests and responses, status codes, and the OpenAPI specification with the first lifecycle steps of a bookstore API."
tags: [bits, api]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** An HTTP API is a set of URLs that a client calls with a method such as GET or POST and that answers with a status code and usually JSON, and OpenAPI is the standard file format that describes such an API so that people and tools can use it.

:::tip Before you start
- You should know what an API is and why applications expose one: see [API basics](/docs/bits/api-driven-cloud-architecture/session-1/api-basics).
- Reading time: about 25 minutes, plus a few minutes to run the two demos.
- After this chapter you can name the parts of an HTTP API, read a status code, explain why OpenAPI exists, and walk the first two lifecycle steps (requirements and design) for a bookstore API.
:::

## In brief

- An **HTTP API** lets a client (browser, mobile app, backend service) ask a server for data or an action using the same protocol as the web.
- It has three components: the **endpoint** (where), the **request** (what you want) and the **response** (the result).
- A search for laptops on a shopping site is a `GET` to `/products` with a query string, and the answer is a `200` with a JSON body.
- **OpenAPI** is a specification, not an API: it describes endpoints, verbs, parameters, formats and status codes in a machine-readable file.
- A bookstore API shows the lifecycle: requirements first, then design of endpoints, then configure, publish, develop, test and deploy.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| HTTP API | An API that is called over HTTP | A browser sending `GET /products` |
| Endpoint | The URL where an API capability can be reached | `https://shop.example.com/products/10` |
| Request | A message asking the server to do something | `GET /books/10` |
| Response | The server's reply: status code, headers, optional body | `200` and a JSON book |
| Status code | A number saying what happened | `404` means not found |
| CRUD | Create, read, update, delete: the four basic data operations | `POST`, `GET`, `PUT`/`PATCH`, `DELETE` |
| OpenAPI | A standard format that describes an HTTP API | A YAML file listing `/books` and its methods |
| Swagger UI | A tool that turns an OpenAPI file into interactive documentation | A web page where you try `GET /books` |

## HTTP APIs

- **HTTP** stands for hypertext transfer protocol.
- HTTP APIs are a standard way for applications to communicate over the web, using the HTTP protocol.
- They define rules and conventions for sending and receiving requests and responses between clients (browsers, mobile apps) and servers.
- Typical case, browser to server: when you open a website, the browser sends HTTP requests to retrieve the content you asked for.
- Another case: when you use an app, it may send an HTTP request to retrieve your account information. That is also an HTTP API.

<Infographic src="/img/bits-api/s1-http-openapi-client-server.jpeg" alt="A client on the left sends a request arrow to a server labelled API on the right, and a response arrow comes back." caption="Follow the two arrows: the request goes out, the response comes back." />

- Reading the figure: the client asks, the server behind the API answers, and every HTTP API interaction has exactly this two-way shape.

```mermaid
sequenceDiagram
    participant C as Client<br/>(browser, app)
    participant S as Server<br/>(behind the API)
    C->>S: "GET /products?category=laptop"
    S->>S: "Process the request"
    S-->>C: "200 OK + JSON body (id, name, price)"
```

### How an HTTP API works: the laptop search

- You open an e-commerce site such as Amazon and search for a laptop.
- The application sends a request. In this case it is a **GET** request.
- The request has a path such as `/products`.
- It has a query string, here `category=laptop`, and the host name is added in front.
- The server processes whatever the `GET` request asks for.
- It returns a response with HTTP status `200` if it succeeded.
- The body is JSON: for the laptop, an ID, the product name and the price.

### Terminology

- **Client**: the software that starts the request, such as a browser, a mobile application or a backend service.
- **Server**: receives and processes the request.
- **HTTP request**: a message asking the server to perform an operation.
- **HTTP response**: the server's reply to that request.

### Why HTTP is so widely used

- It is supported by browsers.
- It is supported by many programming languages.
- It is supported by cloud platforms and many development tools.
- HTTP is **stateless**: each request can be interpreted independently of the others.
- **HTTPS** is HTTP protected by TLS encryption (transport layer security), which makes it very secure.
- HTTPS is the preferred way of secure communication.

## Components of an HTTP API

- An HTTP API has three components: API endpoints, API request and API response.
- Example with a student management application: you want information about the student with ID 101.
  - The endpoint is a URL of the form `/students/101`: a slash, `students`, a slash, then the student ID.
  - The request is `GET /students/101`.
  - The server processes it and returns a `200` response.
- The **endpoint** identifies the resource or the operation.
- The **request** specifies what the client wants: GET, PUT, POST or DELETE.
- The **response** communicates the result.

## API endpoints

- An endpoint is the address through which a client accesses a particular API.
- For HTTP APIs, endpoints are generally URLs, so an HTTP API always has a URL.
- The parts of the URL, in order:
  - `https`: the secure HTTP protocol.
  - The server host name, for example `amazon.com`.
  - `/products`: a resource collection name.
  - The specific identifier, for example a product ID.
- Put together: an API endpoint is an address through which the client reaches one API capability.
- Endpoints are the "doors" or "paths" through which a client application sends HTTP requests to the API server.
- Endpoints are simple URLs that represent either a **collection of objects** (`/products`) or a **single object** (`/products/10`).
- Each endpoint is a URL designed to perform a single function by accessing the required resources.
- The resources usually live on the server, and the endpoint is used to send the request to them.
- Endpoints also give a **predictable way** to reach functionality:
  - Information about one customer: `/customers/` followed by the customer ID.
  - Orders follow the same pattern.
- Each path identifies a resource or a resource collection.
  - With `GET` it retrieves the details.
  - With `DELETE` it deletes that product with that ID, or that order: `DELETE /orders/` followed by the order ID deletes that order.

## API requests

- An API request shows how a client sends an HTTP request: a browser or mobile client sends it to a specific endpoint.
- The purpose is to request data or perform a specific operation.
- Every request begins with choosing the right HTTP method (verb).

| Method | Purpose | Example |
| --- | --- | --- |
| `GET` | Retrieve data, request information | `GET /book/10` returns book number 10 |
| `POST` | Submit data, and so create a new resource | `POST /books` with a title and author: the server creates a new book record |
| `PUT` | Update or replace data | Creates or replaces the state of the resource at a given URI, depending on the API design |
| `DELETE` | Delete data | `DELETE /book/10` deletes the book with ID 10 |
| `PATCH` | Partial update (an addition: a common extra verb) | Change only one field of a book |

- Summary of the verbs: `POST` for creating, `GET` for reading, `PUT` or `PATCH` for updating, `DELETE` for deleting.
- That is what is called **CRUD**: create, read, update, delete, the four fundamental data operations.
- Everyday examples of apps that work this way: Facebook or YouTube.

## API responses

- After receiving a request, the server returns a response.
- The response has a **status code**, **response headers** and an optional **response body**.
- Two common data formats for the body: **JSON** and **XML**.

<Infographic src="/img/bits-api/s1-http-openapi-status-codes.png" alt="Stacked blocks labelled 1XX informational, 2XX success, 3XX redirection, 4XX client error and 5XX server error under the title HTTP Status Codes." caption="Read the first digit: it tells you whose side the outcome belongs to." />

- Reading the figure: the first digit groups every code into a family, so `2xx` is good news, `4xx` is the client's fault and `5xx` is the server's fault.

### Important status codes

| Code | Meaning | Detail |
| --- | --- | --- |
| `200` | OK | The request was successful and the server returns the requested data |
| `201` | Created | A new resource was created, for example a new record with student ID 201 |
| `400` | Bad request | The client's request is malformed or contains errors |
| `401` | Unauthorized | Authentication credentials are missing or invalid |
| `403` | Forbidden | The server understands the request but refuses access, because the client lacks the necessary permission |
| `404` | Not found | The requested resource does not exist |
| `500` | Internal server error | Unexpected server failure |

- Anything starting with `2` (the 200 series) is successful.
- `3xx` is redirection (an addition).
- `4xx` are client-side request errors.
- `5xx` are server-side errors.
- Status codes tell you the outcome of a request.

```mermaid
flowchart TD
    R["Request arrives"] --> A{"Request well formed?"}
    A -->|"no"| E400["400 Bad request"]
    A -->|"yes"| B{"Credentials valid?"}
    B -->|"no"| E401["401 Unauthorized"]
    B -->|"yes"| C{"Allowed to access it?"}
    C -->|"no"| E403["403 Forbidden"]
    C -->|"yes"| D{"Resource exists?"}
    D -->|"no"| E404["404 Not found"]
    D -->|"yes"| F{"Server failure?"}
    F -->|"yes"| E500["500 Internal server error"]
    F -->|"no"| OK["200 OK, or 201 Created for a new resource"]
```

:::note Added for this site
The decision order above is a common way to think about the codes, not a rule from the course material. Real servers may check in a different order.
:::

## Try it with curl, Swagger or Postman

- You can try an HTTP API yourself from a terminal. The request is a `GET` to `https://jsonplaceholder.typicode.com/posts`.
- The command is `curl -X GET "https://jsonplaceholder.typicode.com/posts"`: paste it and see the result.
  - HTTP request: `GET`.
  - HTTP endpoint: `https://jsonplaceholder.typicode.com/posts`.
  - HTTP response: posts in JSON format.
- **curl** is a command-line tool for transferring data using protocols such as HTTP and HTTPS. It is useful for API testing.
- Other tools: **Swagger**, **Postman**, and the Fiddler application.

## The OpenAPI specification

- **OpenAPI** is a standard for describing HTTP APIs in a more structured, machine-readable format.
- An API gives you the functionality. OpenAPI describes that functionality.
- It was previously associated with the name **Swagger specification**.
- It gives a formal way to describe APIs, especially REST-style HTTP APIs.
- The standard also allows this: people understand how an API works and how a sequence of APIs work together, and tools can generate client code, create tests and apply design standards.
- The home page of the specification is `openapis.org`.

### Why OpenAPI was needed

- REST APIs already existed, so why OpenAPI?
- Take two teams: one develops an API and another wants to consume it.
- Without documentation, the consuming team does not know:
  - which URLs are available,
  - which methods are available,
  - what request data is required,
  - which authentication mechanism is necessary.
- An OpenAPI document addresses these problems. It supports:
  - automatic documentation,
  - client SDK generation,
  - server stubs,
  - contract validation,
  - test generation,
  - API design reviews.
- **Swagger UI** can turn an OpenAPI definition into interactive documentation.
- As a developer you can understand and test those APIs without writing every documentation page by hand.

## The API development lifecycle

<Infographic src="/img/bits-api/s1-http-openapi-lifecycle.png" alt="A flow of six green boxes: Requirements (what should my API do), Design (what does my API look like), Configure (configure my API infrastructure), Publish (create experience for developers), Develop (implement API based on design), then Deploy (provide the API to consumers) and Test (ensure the API functions correctly)." caption="Read top to bottom: Requirements, Design, Configure, then the lower rows." />

- Reading the figure: it is the broader API development process, which includes frameworks, servers, storage and cloud.
- In a typical API development:
  - **Requirements** come first: what your API should do.
  - **Design** follows: what the API should look like.
  - **Configure** your API infrastructure.
  - **Publish** the API contract.
  - After publishing comes the **development** phase, where you implement the API based on the design.
  - Then there are deployment and testing.
- The figure shows how you move from a business requirement to a functioning, documented, tested and deployed API.
- In the figure, **Configure** (framework, server, storage, cloud and so on) feeds both **Publish** and **Develop**, and **Test** hands over to **Deploy**.

```mermaid
flowchart TD
    Rq["Requirements<br/>What should my API do?"] --> Ds["Design<br/>What does my API look like?"]
    Ds --> Cf["Configure<br/>Framework, server, storage, cloud"]
    Cf --> Pb["Publish<br/>Create experience for developers"]
    Cf --> Dv["Develop<br/>Implement API based on design"]
    Cf --> Ts["Test<br/>Ensure the API functions correctly"]
    Dv --> Ts
    Pb --> Dp["Deploy<br/>Provide the API to consumers"]
    Ts --> Dp
```

## The bookstore scenario

- The worked example is an HTTP API for an online book management system, built with Python and FastAPI.

### 1. Requirements

- The API must let users perform CRUD operations on books:
  - **Create**: add a new book.
  - **Read**: retrieve book details.
  - **Update**: update book information.
  - **Delete**: delete books.
- Who needs what:
  - A library administrator registers a new book.
  - A student searches for a book.
  - An administrator corrects the title of a book.
  - An administrator removes a book that is obsolete.
- These are the **functional requirements**: the individual items above.
- Why they matter: they determine which operations the API must expose.
- Designing endpoints without understanding the requirements can create unnecessary operations or omit essential functionality.

### 2. Design

- Design translates the requirements into API endpoints:

| Endpoint | Purpose |
| --- | --- |
| `GET /books` | Retrieve books |
| `POST /books` | Add a book |
| `GET /books/{id}` | Retrieve the book with a specific ID |
| `PUT /books/{id}` | Update the book with this ID |
| `DELETE /books/{id}` | Delete the book with this ID |

- The sample data model for a book:

```json
{
  "id": 10,
  "title": "string",
  "author": "string",
  "isbn": "string",
  "publishedDate": "string",
  "price": 450
}
```

- In the example, `id` and `price` are integers and the other four fields are strings. The values above are only placeholders.

**A reader would ask: what is the difference between an API and OpenAPI, and why was OpenAPI created?**

- OpenAPI is a **specification**, a language-agnostic format for describing RESTful APIs.
- It is not an API.
- First benefit: documentation. Tools such as Swagger turn OpenAPI files into interactive web pages, so you get automated documentation and testing.
- The second benefit is the other uses listed earlier: client SDKs, stubs, validation and test generation.

**A reader would ask: is OpenAPI a standard interface that normal APIs lack, so that customisation is needed?**

- OpenAPI is standardised, but it is not an API. It is a format for describing HTTP APIs.
- You can call it a guideline: an API should have endpoints, HTTP verbs, request parameters, a response format (JSON or XML) and status codes in the 200, 400 and 500 series.
- OpenAPI is the standardised way to describe all that.

**A reader would ask: HTTP APIs are called by URL with post or get, so what is a RESTful API?**

- A RESTful API is also an HTTP API, but HTTP stands for hypertext transfer protocol while REST stands for **representational state transfer**.
- It also lets a client and server interact, and it uses the same verbs: `GET`, `PUT`, `POST`, `PATCH`, `DELETE`.
- The difference is that it follows the principles of REST.
- REST suits a client-server architecture where the two have different responsibilities: the client handles the UI and the server processes the request.

**A reader would ask: searching a laptop price is an HTTP API call, so where are RESTful APIs used?**

- A food delivery app such as Swiggy or Zomato is a REST API case.
  - The mobile application is the client and sends the request.
  - A REST API in between handles the HTTP request and responds.
  - Behind it there may be a server, a database or another API.
  - A website can use a REST API in the same way.
- In microservices the same holds, because most food-ordering applications today are microservice-based, with many separate backend services that exchange information.
  - An order service may ask an inventory service for information.
  - Those calls also use REST APIs.
- GraphQL and gRPC are the other options, covered later.
  - Use **GraphQL** when you want selected data, not every field.
  - Use **gRPC** when you want strongly typed communication.
  - Use REST or plain HTTP for simple data operations.

**A reader would ask: between HTTP API and REST API, how do I choose?**

- Both use the same verbs, and you can use either.
- HTTP is a communication protocol. REST is an architectural style, not a protocol.
- The rule of thumb given: for details such as all products, an HTTP API is fine; for a specific detail of a specific product by ID, and for more resource-oriented things, use a REST API.
- The same point, stated more carefully: the choice depends on how you structure the API, and you can use both.
  - Simple operations such as retrieving products, adding students or updating an order work with either.
  - HTTP is the communication way. RESTful is the better fit when the design is resource-oriented.

:::note Correction
HTTP API and REST API are not two rival choices. HTTP is the protocol every web API uses. REST is a set of design rules (resources named by URLs, standard verbs, stateless calls) layered on top. A "retrieve one product by ID" call and a "retrieve all products" call can both be RESTful. The next chapter covers the REST principles.
:::

**A reader would ask: is the OpenAPI specification written for JSON only, or XML as well?**

- Responses are generally JSON or XML.
- The OpenAPI document itself is mainly written in **JSON and YAML**, and both are supported: OpenAPI in YAML, OpenAPI in JSON.
- There is no standard OpenAPI format for XML, so XML is not supported for the description document.

:::note Correction
The OpenAPI document format (YAML or JSON) is separate from the formats an API sends in its responses. An API described by OpenAPI can still return XML. What is not offered is an XML version of the description file itself.
:::

### 3. Configure and 4. Publish

- Configuring means choosing the building blocks:
  - **FastAPI** as the framework, a Python framework for building HTTP APIs.
  - **Uvicorn** as the web server, the server that can run a FastAPI application.
  - **JSON** for storing the book details.
- Then you publish the API.
- The documentation is auto-generated by FastAPI and available at `/docs`, at `localhost:8000/docs`.

### 5. Develop, 6. Test and 7. Deploy

- **Develop**: implement the API endpoints with FastAPI, with all the HTTP methods: `GET`, `POST`, `PUT` and `DELETE`.
- **Test**: use `pytest` or `unittest`, either framework, to verify that the API behaves correctly.
- **Deploy**: make the application available. Typical platforms: Heroku, AWS and Google Cloud.
- REST APIs and how they differ from HTTP APIs come next, in the next chapter.

## More from the course material

- HTTP APIs are described as "Browser to Server" communication and uses the same definition given above.
- The OpenAPI definition adds: a formal standard for describing HTTP APIs, mainly RESTful APIs, so that people can understand how an API works, how a sequence of APIs work together, generate client code, create tests and apply design standards.
- The bookstore example has five endpoints, a six-field book model, FastAPI with Uvicorn, auto-generated documentation at `/docs`, `pytest` or `unittest` for tests and Heroku, AWS or Google Cloud for deployment. All of these appear in the sections above.

## Code you can run

Both demos use Python 3.12 with the standard library, plus PyYAML (`pip install pyyaml`) for the second. They run offline.

### A tiny HTTP server and client

We start a server on a free local port with a `GET` and a `POST` endpoint, then call it with `urllib` to see the method, path, status code, header and JSON body.

```python
import json
import threading
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

PRODUCTS = [
    {"id": 1, "name": "Laptop A", "category": "laptop", "price": 55000},
    {"id": 2, "name": "Laptop B", "category": "laptop", "price": 72000},
    {"id": 3, "name": "Phone C", "category": "phone", "price": 30000},
]


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path == "/products":
            wanted = dict(p.split("=") for p in query.split("&") if p)
            items = [p for p in PRODUCTS if p["category"] == wanted.get("category", p["category"])]
            return self.reply(200, items)
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        size = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(size))
        except ValueError:
            return self.reply(400, {"error": "bad request"})
        item = {"id": len(PRODUCTS) + 1, **body}
        PRODUCTS.append(item)
        self.reply(201, item)

    def log_message(self, *args):
        pass


server = HTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{server.server_port}"


def call(method, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(base + path, data=data, method=method)
    if data:
        req.add_header("Content-Type", "application/json")
    print(f"--> {req.get_method()} {path} HTTP/1.1")
    try:
        resp = urllib.request.urlopen(req)
    except urllib.error.HTTPError as err:
        resp = err
    print(f"<-- {resp.status} {resp.reason}")
    print("    Content-Type:", resp.headers["Content-Type"])
    print("    body:", json.loads(resp.read()))


call("GET", "/products?category=laptop")
call("POST", "/products", {"name": "Tablet D", "category": "tablet", "price": 25000})
call("GET", "/orders")
server.shutdown()
```

**Reading the output**

- The first call is `GET /products?category=laptop`: status `200 OK`, a JSON list with the two laptops (ids 1 and 2). The phone is filtered out by the query string.
- The `POST /products` call returns `201 Created` and the new item gets id `4`, because three products existed.
- `GET /orders` has no handler, so the server answers `404 Not Found` with an error body.
- A wrong value would be, for example, `200` for the `POST`: the server would be reporting success without saying a record was created.

**Line by line**

- `HTTPServer(("127.0.0.1", 0), Handler)`: port `0` asks the operating system for any free port, and `server.server_port` tells us which.
- `do_GET` and `do_POST` are the methods that `BaseHTTPRequestHandler` calls for each verb.
- `self.path.partition("?")` splits the path from the query string.
- `reply` sends the status line, the `Content-Type` and `Content-Length` headers, then the body.
- The `--> GET ... HTTP/1.1` line is printed by our client to show the request line. `urllib` raises `HTTPError` for 4xx and 5xx, which we treat as a normal response.

### An OpenAPI document for the bookstore

Here we build a small OpenAPI 3 document as a Python dict, dump it to YAML, load it back and walk its paths, methods and response codes.

```python
import yaml

book = {
    "type": "object",
    "properties": {
        "id": {"type": "integer"},
        "title": {"type": "string"},
        "author": {"type": "string"},
        "isbn": {"type": "string"},
        "publishedDate": {"type": "string"},
        "price": {"type": "integer"},
    },
}


def answer(code, text, with_body=True):
    out = {"description": text}
    if with_body:
        out["content"] = {"application/json": {"schema": {"$ref": "#/components/schemas/Book"}}}
    return {code: out}


id_param = [{"name": "id", "in": "path", "required": True, "schema": {"type": "integer"}}]
doc = {
    "openapi": "3.0.3",
    "info": {"title": "Bookstore API", "version": "1.0.0"},
    "paths": {
        "/books": {
            "get": {"summary": "List books", "responses": answer("200", "OK")},
            "post": {"summary": "Add a book", "responses": answer("201", "Created")},
        },
        "/books/{id}": {
            "parameters": id_param,
            "get": {"summary": "Get one book", "responses": {**answer("200", "OK"), **answer("404", "Not found", False)}},
            "put": {"summary": "Update a book", "responses": {**answer("200", "OK"), **answer("404", "Not found", False)}},
            "delete": {"summary": "Delete a book", "responses": answer("204", "Deleted", False)},
        },
    },
    "components": {"schemas": {"Book": book}},
}

text = yaml.safe_dump(doc, sort_keys=False)
print("YAML size:", len(text.splitlines()), "lines")
print("\n".join(text.splitlines()[:9]))

loaded = yaml.safe_load(text)
print("\nTitle:", loaded["info"]["title"], loaded["info"]["version"])
for path, item in loaded["paths"].items():
    for method, op in item.items():
        if method == "parameters":
            continue
        codes = ", ".join(op["responses"])
        print(f"{method.upper():6} {path:14} {op['summary']:14} -> {codes}")
print("Book fields:", list(loaded["components"]["schemas"]["Book"]["properties"]))
```

**Reading the output**

- The YAML is 75 lines long, and the listing prints its first lines: `openapi: 3.0.3`, then `info` and the start of `paths`.
- The walk prints the five operations from the design step: `GET` and `POST` on `/books`, and `GET`, `PUT`, `DELETE` on `/books/{id}`.
- `GET` and `PUT` on `/books/{id}` list `200, 404`. `POST` lists `201`. `DELETE` lists `204`.
- The six book fields match the data model from the design step.

**Line by line**

- `"$ref": "#/components/schemas/Book"` points to one shared definition of a book, so the six fields are written once.
- The `parameters` list under `/books/{id}` is shared by the three methods of that path.
- `yaml.safe_dump(..., sort_keys=False)` keeps the keys in the order we wrote them, which is how humans read an OpenAPI file.
- The loop skips the key `parameters` because it is not a method.

:::note Added for this site
The `204` for `DELETE` and the `404` responses are choices made for this demo. The example lists only the endpoints, not their response codes. The `$ref` pointer is standard OpenAPI 3 syntax.
:::

## Common mistakes

- **Treating OpenAPI as an API.** It feels right because the names are close. OpenAPI is a description format. Write the description, then build or document the API that matches it.
- **Treating HTTP API and REST API as rivals.** Both use the same verbs, so they look alike. HTTP is the protocol, REST is an architectural style on top. Ask whether your design is resource-oriented, not which word to pick.
- **Designing endpoints before requirements.** Jumping to URLs feels productive. You may add operations nobody needs or leave out one that is essential. List the CRUD needs of each user first.
- **Returning `200` for everything.** It is simple, but clients cannot tell success from failure. Use `201` for creation, `4xx` for client errors and `5xx` for server faults.
- **Assuming OpenAPI means XML is impossible.** The description file is YAML or JSON, but the API it describes may return XML.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Which status code family means the client made a mistake, and which means the server failed?</summary>

`4xx` is the client family (for example `400` bad request, `401` unauthorized, `403` forbidden, `404` not found). `5xx` is the server family (for example `500` internal server error). The first digit tells you whose side to investigate.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Name the four CRUD operations and the HTTP method that usually matches each.</summary>

Create is `POST`, read is `GET`, update is `PUT` (replace) or `PATCH` (partial), and delete is `DELETE`.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Two teams build and consume an API with no documentation. List four things the consumers cannot know, and say how OpenAPI helps.</summary>

They cannot know which URLs exist, which methods are allowed, what request data is needed or which authentication is required. An OpenAPI document states all of these in one machine-readable file, and tools such as Swagger UI turn it into interactive documentation, client SDKs, stubs and tests.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Write the five endpoints for a bookstore API from the requirements add, retrieve (all and one), update and delete.</summary>

`GET /books`, `POST /books`, `GET /books/{id}`, `PUT /books/{id}`, `DELETE /books/{id}`.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Why is "use an HTTP API for all products and a REST API for one product" a poor rule?</summary>

HTTP is a protocol and REST is a style, so they are not alternatives. Both calls travel over HTTP, and both can follow REST rules: `/products` names a collection and `/products/10` names one resource. The real decision is how you structure the API around resources.

</details>

## Check yourself

- I can name the three components of an HTTP API and say what each does.
- I can read the URL of an endpoint in parts: protocol, host, collection, identifier.
- I can match GET, POST, PUT, PATCH and DELETE to CRUD.
- I can say what 200, 201, 400, 401, 403, 404 and 500 mean.
- I can explain why OpenAPI was needed and that it describes an API rather than being one.
- I can list the lifecycle steps from requirements to deployment for the bookstore API.

## Where to go next

- Next: [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql), where the REST principles behind the HTTP versus REST question are explained.
- Related: [API basics](/docs/bits/api-driven-cloud-architecture/session-1/api-basics), for what an API is before it is called over HTTP.
