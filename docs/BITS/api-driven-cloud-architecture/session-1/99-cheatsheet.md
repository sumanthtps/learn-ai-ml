---
id: bits-api-s1-cheatsheet
title: "Session 1 cheatsheet: APIs, HTTP, OpenAPI, REST, GraphQL, gRPC and versioning"
sidebar_label: "Cheatsheet"
sidebar_position: 99
slug: /bits/api-driven-cloud-architecture/session-1/cheatsheet
description: "Revision sheet for session 1: what an API is, synchronous and asynchronous APIs, HTTP and OpenAPI, REST, GraphQL, gRPC and semantic versioning, chapter by chapter."
tags: [bits, cheatsheet]
---

**In one line.** An API is a contract between a client and a service; it can be called synchronously or asynchronously, over HTTP described by OpenAPI, in the REST, GraphQL or gRPC style, and it must be versioned so that changes do not break clients.

## The session on one page

```mermaid
flowchart TD
  A["API = contract<br/>hides implementation"] --> S["Synchronous<br/>caller waits"]
  A --> N["Asynchronous<br/>broker, queue, topic"]
  S --> H["HTTP API<br/>endpoint, request, response"]
  H --> O["OpenAPI<br/>describes the API"]
  H --> R["REST<br/>resources and methods"]
  R -->|"N plus one problem"| G["GraphQL<br/>one query, chosen fields"]
  S --> P["gRPC<br/>proto file, stubs"]
  R --> V["Versioning<br/>X.Y.Z"]
  G --> V
  P --> V
```

## Chapter 1: What is an API, synchronous and asynchronous APIs

### In brief and words you will meet

| Term | Meaning in one line | Remember with |
| --- | --- | --- |
| API | Contract and set of rules for how software talks to software | Banking app asks for a balance |
| Client | Program that makes the request | A mobile app |
| Synchronous (blocking) | Caller waits for the task to finish | Waiting at the restaurant table |
| Asynchronous (non-blocking) | Caller carries on while the task is pending | Notification when food is ready |
| Message broker | Software between services that receives, routes, queues and delivers messages | RabbitMQ, Apache Kafka, Amazon SQS |
| Producer / consumer | Service that sends / service that receives and processes a message | Order service sends, restaurant service receives |
| Queue | Stores messages until they are consumed | Order request queue |
| Topic | Category or channel messages are published to | Order-created topic |
| Event | Record that something happened | Order created |
| HTTP | Hypertext transfer protocol, application layer protocol between client and server | Browser opening a website |

- Why it matters: three slow services called one after another have their delays add up; independent calls together cut the wait.

### What an API is

- Often described as a layer over databases to fetch data; better: a contract defining how client and service interact.
- Banking example: request the balance with GET, pass the account ID, the server fetches it, response comes back maybe as JSON.
- The contract specifies: the operation (GET, PUT, POST), which operations exist, what the client must send, what the server returns, how errors look.
- The contract covers both the request and the expected response format.
- Definition: a set of rules and protocols, a structured way for software to communicate.
- The rules specify: HTTP method, URL, authentication requirements, request parameters, data format.
- Figure: Client, API, Server in a row; the client never touches the server directly, every request goes through the contract.

### APIs hide the implementation details

- Weather example: GET for a city; the data may come from a database, another API or a forecasting system.
- The client needs only the documented interface, not how the server is built.
- The API is not necessarily a separate physical component; it is an interface through which the server exposes its functionality.

### Two execution models

- Two fundamental models: synchronous and asynchronous execution.

#### Synchronous execution

- An operation waits for another to finish before it proceeds.
- Restaurant: place the order, wait until the food arrives, only then continue. This is blocking execution.

#### Asynchronous execution

- One program initiates an operation and other work carries on while it is pending.
- Restaurant: place the order, continue your work, get a notification when ready.
- Python uses the keywords `async` and `await`.
- Figure: sync timeline, Process A pauses at the call; async timeline, Process A never stops.

#### Blocking and non-blocking

- Synchronous = caller waits = blocking. Asynchronous = caller continues = non-blocking.
- Rule of thumb: event-driven system, go asynchronous; direct request-response system, go synchronous.

### Synchronous APIs

- Client sends `POST` to the order service; the order service calls the consumer service with `GET /consumer/ID` and the restaurant service with `GET`, then processes and responds.
- Downstream services are the consumer and restaurant services; the order service waits for them before completing its response.
- Synchronous technologies: REST, gRPC and GraphQL (they can also be used with asynchronous programming patterns).

#### When the delays add up

- Three slow dependencies: delays accumulate even if calls are sequential; three services respond slower than two.
- If downstream calls are independent, concurrent execution reduces the total wait.
- Performance and service dependencies matter in a distributed application; that is why asynchronous APIs exist.

### Asynchronous APIs

- Contrast: synchronous means the order service waits for both services, calls are sequential.
- Built on message brokers (RabbitMQ, Apache Kafka, Amazon SQS = Simple Queue Service).
- A broker receives messages from a producer and makes them available to consumers; the service publishes a message instead of calling and waiting.
- Figure: client request goes to the order request channel (queue); the order service consumes it and sends messages through a consumer request channel and a restaurant request channel; each service answers on its own reply channel, and the order service replies to the client on a client reply channel.
- Choosing: an event-driven system gets an asynchronous API (message broker, caller carries on, several operations start and finish concurrently); a direct request-response system gets a synchronous API (REST, gRPC, GraphQL, caller waits, the next call starts after the previous one finishes).
- Online shopping: 10,000 orders in a short span; a queue holds the work, services consume at a manageable rate.
- Benefit: better resilience, components decoupled.

#### Terminology of asynchronous processing

| Term | Meaning |
| --- | --- |
| Producer | Sends the messages |
| Consumer | Receives and processes the messages |
| Queue | Stores messages until consumed |
| Event | Something that happened (client creates an order: order-created event) |
| Message broker | Infrastructure that manages delivery |

- Brokers differ in delivery and storage model, but all support asynchronous architecture.

### HTTP APIs (in this chapter)

- HTTP = hypertext transfer protocol, application layer protocol between client and server.
- Open a website: browser sends a request, server sends a response (detail in the next chapter).
- Synchronous order flow in sequence: client `POST /orders` to the order service; it calls `GET /consumers/id`, waits for the consumer details; calls `GET /restaurant/id`, waits for the restaurant details; then sends the order response.

### Broker questions answered

- A broker is software between services that helps them communicate asynchronously; brokers appear only in asynchronous communication.
- Without a broker (Swiggy order): order service contacts restaurant, payment, notification services and waits for all of them.
- With a broker: the order service sends messages that others process independently; no waiting.
- Producer creates the "order placed" message; the broker routes it to the right queue or subscriber and holds it until consumers process it.
- Broker is a software layer, not a server: it routes messages, holds them until processed, buffers bursts.
- Amazon example: 10,000 other orders at the same moment, you are not waiting, you get a notification in a few seconds.
- Summary: a middle layer for asynchronous communication by receiving, routing, queuing and delivering messages.
- Note: the software runs on servers (in Kafka, a cluster of servers); "not a server" means the idea is a software layer.
- Topic: a channel messages are published to (order service publishes an order-created event to the order-created topic).
- One broker can hold multiple topics and queues.
- Sync versus async reply: synchronous request and reply share one channel (that makes it blocking); asynchronous has a separate request channel and reply channel.
- Sync flow: consumer and restaurant services finish, respond to the order service, which responds to the client.

### More from the course material

- Agenda: introduction to APIs, HTTP APIs, OpenAPI, REST/GraphQL/gRPC, versioning and semantic versioning, examples (Google Maps API, Rapid API, a conference API).
- API = Application Programming Interface; contract between a service and its clients; set of rules and protocols; the application is exposed as a set of APIs (API-first approach); lets systems exchange data without the user knowing the code.
- Sync execution: first task must finish before the next [blocked]. Async: a second task starts in parallel [non-blocked].
- Synchronous API examples: REST, gRPC, GraphQL. Asynchronous API examples: RabbitMQ, Apache Kafka, SQS.

### Chapter 1 demos

- Three calls (customer 1.0 s, restaurant 1.5 s, payment 0.5 s): sum of delays 3.0; synchronous 3.0 s; asynchronous 1.5 s; saving 1.5 s; same results in the same order.
- Wrong value: asynchronous time near 3.0 s means calls did not overlap.
- `time.sleep` blocks; `await asyncio.sleep` hands control back; `asyncio.gather` starts all at once and returns results in the order given; `asyncio.run` starts the event loop; `time.perf_counter()` measures elapsed time.
- Warning: only independent calls overlap; if restaurant needs the customer answer first, the two run one after the other.
- Local server demo: `GET /accounts/42` returns `200 OK`, `application/json`, body with id and balance 1250.5; `GET /accounts/99` returns `404 Not Found` with `{'error': 'not found'}`.
- The contract also says how errors are represented; the client never sees how the balance is found.
- Port `0` asks the OS for a free port; `Content-Length` says how many body bytes to read; `log_message` overridden to keep output clean.

## Chapter 2: HTTP APIs and the OpenAPI specification

### In brief and words you will meet

| Term | Meaning in one line | Remember with |
| --- | --- | --- |
| HTTP API | An API called over HTTP | Browser sending `GET /products` |
| Endpoint | URL where an API capability is reached | `https://shop.example.com/products/10` |
| Request | Message asking the server to do something | `GET /books/10` |
| Response | Reply: status code, headers, optional body | `200` and a JSON book |
| Status code | Number saying what happened | `404` not found |
| CRUD | Create, read, update, delete | `POST`, `GET`, `PUT` or `PATCH`, `DELETE` |
| OpenAPI | Standard format that describes an HTTP API (not an API) | YAML file listing `/books` |
| Swagger UI | Turns an OpenAPI file into interactive docs | Page where you try `GET /books` |

- Three components: endpoint (where), request (what), response (result).
- Bookstore shows the lifecycle: requirements, design, configure, publish, develop, test, deploy.

### HTTP APIs

- Standard way for applications to communicate over the web using HTTP; rules for requests and responses between clients (browsers, mobile apps) and servers.
- Browser to server: opening a website sends HTTP requests; an app fetching your account info is also an HTTP API.
- Figure: client sends request arrow, server (API) returns response arrow; every interaction has this shape.
- Sequence: client sends `GET /products?category=laptop`, the server processes the request, then replies `200 OK` with a JSON body (id, name, price).

#### How it works: the laptop search

- Search "laptop" on an e-commerce site: a `GET` with path `/products`, query string `category=laptop`, host in front.
- Server processes and returns status `200`; body is JSON with an ID, product name and price.

#### Terminology

- Client: browser, mobile app or backend service that starts the request. Server: receives and processes it.
- HTTP request: message asking for an operation. HTTP response: the reply.

#### Why HTTP is so widely used

- Supported by browsers, many languages, cloud platforms and tools.
- Stateless: each request is interpreted independently.
- HTTPS = HTTP protected by TLS (transport layer security) encryption; the preferred secure way.

### Components of an HTTP API

- Student example: `/students/101`, request `GET /students/101`, server returns `200`.
- Endpoint identifies the resource or operation; request says what the client wants (GET, PUT, POST, DELETE); response communicates the result.

### API endpoints

- Address through which a client reaches an API; generally a URL, so an HTTP API always has a URL.
- URL parts in order: `https` protocol, host name (`amazon.com`), collection (`/products`), identifier (product ID).
- Endpoints are the "doors" or "paths" to the API server; each is a URL for a single function on the required resources.
- An endpoint is a simple URL that stands for either a collection of objects (`/products`) or a single object (`/products/10`).
- Predictable: `/customers/` plus ID; orders follow the same pattern.
- `GET` retrieves details; `DELETE /orders/` plus ID deletes that order.

### API requests

- Sent by a browser or mobile client to an endpoint to request data or perform an operation; begin by choosing the HTTP method (verb).

| Method | Purpose | Example |
| --- | --- | --- |
| `GET` | Retrieve data | `GET /book/10` returns book 10 |
| `POST` | Submit data, create a resource | `POST /books` with title and author |
| `PUT` | Update or replace data | Creates or replaces state at a URI, depending on design |
| `DELETE` | Delete data | `DELETE /book/10` |
| `PATCH` | Partial update (common extra verb) | Change one field |

- Summary: `POST` create, `GET` read, `PUT` or `PATCH` update, `DELETE` delete = CRUD (apps like Facebook or YouTube work this way).

### API responses

- Parts: status code, response headers, optional response body; common body formats JSON and XML.
- Figure: first digit groups codes: `1xx` informational, `2xx` success, `3xx` redirection, `4xx` client error, `5xx` server error.
- Decision order (a common way to think about it, not a course rule; real servers may check in a different order): malformed gives `400`; invalid credentials give `401`; not allowed gives `403`; missing resource gives `404`; server failure gives `500`; otherwise `200`, or `201` for a new resource.

| Code | Meaning | Detail |
| --- | --- | --- |
| `200` | OK | Success, requested data returned |
| `201` | Created | New resource created (e.g. student ID 201) |
| `400` | Bad request | Malformed request or errors |
| `401` | Unauthorized | Credentials missing or invalid |
| `403` | Forbidden | Understood but refused, no permission |
| `404` | Not found | Resource does not exist |
| `500` | Internal server error | Unexpected server failure |

### Try it with curl, Swagger or Postman

- `curl -X GET "https://jsonplaceholder.typicode.com/posts"`: request `GET`, endpoint that URL, response posts in JSON.
- curl = command-line tool for transferring data over HTTP and HTTPS, useful for API testing. Others: Swagger, Postman, Fiddler.

### The OpenAPI specification

- Standard for describing HTTP APIs in a structured, machine-readable format; an API gives functionality, OpenAPI describes it.
- Previously the Swagger specification; mainly for REST-style HTTP APIs; home page `openapis.org`.
- Allows people to understand how an API (and a sequence of APIs) works; tools generate client code, create tests, apply design standards.

#### Why OpenAPI was needed

- Two teams, no documentation: consumers do not know available URLs, methods, request data, authentication.
- OpenAPI supports: automatic documentation, client SDK generation, server stubs, contract validation, test generation, API design reviews.
- Swagger UI turns the definition into interactive docs without hand-writing every page.

### The API development lifecycle

- Requirements (what should it do), Design (what does it look like), Configure (infrastructure), Publish (contract and developer experience), Develop (implement the design), Test (works correctly), Deploy (provide to consumers).
- Figure shows the move from business requirement to a functioning, documented, tested, deployed API; includes frameworks, servers, storage and cloud.
- Shape of the figure: Configure (framework, server, storage, cloud) feeds both Publish and Develop; Test hands over to Deploy. In the figure Publish is "create experience for developers", Develop is "implement API based on design", Test is "ensure the API functions correctly" and Deploy is "provide the API to consumers".

### The bookstore scenario (Python and FastAPI)

#### 1. Requirements

- CRUD on books: create (add), read (details), update (information), delete.
- Who needs what: administrator registers a book; student searches; administrator corrects a title; administrator removes an obsolete book.
- These are functional requirements; they decide the operations. Skipping them can add needless operations or omit essential ones.

#### 2. Design

| Endpoint | Purpose |
| --- | --- |
| `GET /books` | Retrieve books |
| `POST /books` | Add a book |
| `GET /books/{id}` | Retrieve one book |
| `PUT /books/{id}` | Update that book |
| `DELETE /books/{id}` | Delete that book |

- Book model: `id` (integer, e.g. 10), `title`, `author`, `isbn`, `publishedDate` (strings), `price` (integer, e.g. 450); six fields.

#### Reader questions on OpenAPI, REST and HTTP

- OpenAPI is a specification, language-agnostic, not an API; benefits: documentation (Swagger turns it into interactive pages, automated testing) plus SDKs, stubs, validation, test generation.
- OpenAPI is standardised but is a format for describing HTTP APIs; a guideline: endpoints, verbs, request parameters, response format (JSON or XML), status codes in the 200, 400, 500 series.
- RESTful API is also an HTTP API; REST = representational state transfer; same verbs (`GET`, `PUT`, `POST`, `PATCH`, `DELETE`); difference is following REST principles; suits client-server with split duties (client UI, server processing).
- Where REST is used: Swiggy or Zomato (mobile client, REST API, server, database or other API); microservices (order service asks inventory service).
- GraphQL for selected fields, not every field; gRPC for strongly typed communication; REST or plain HTTP for simple data operations.
- HTTP versus REST: HTTP is a communication protocol, REST an architectural style, not a protocol; both use same verbs; for simple operations (retrieve products, add students, update an order) either works; RESTful is the better fit when the design is resource-oriented.
- Correction: not rivals; HTTP is the protocol every web API uses, REST is design rules on top (resources named by URLs, standard verbs, stateless calls); both "all products" and "one product by ID" can be RESTful.
- OpenAPI document is mainly JSON and YAML (both supported); API responses are JSON or XML; no XML version of the description file.
- Correction: description format (YAML or JSON) is separate from response formats; an OpenAPI-described API can still return XML.

#### 3. Configure and 4. Publish

- FastAPI (Python framework for HTTP APIs), Uvicorn (web server), JSON to store book details.
- Docs auto-generated by FastAPI at `localhost:8000/docs`.

#### 5. Develop, 6. Test and 7. Deploy

- Develop endpoints with `GET`, `POST`, `PUT`, `DELETE`; test with `pytest` or `unittest`; deploy to Heroku, AWS or Google Cloud.

### More from the course material (ch. 2)

- HTTP API slide: "Browser to Server"; OpenAPI slide: formal standard mainly for RESTful APIs; bookstore slides: five endpoints, six-field model, FastAPI with Uvicorn, docs at `/docs`, `pytest` or `unittest`, Heroku, AWS or Google Cloud.

### Chapter 2 demos

- HTTP server demo: `GET /products?category=laptop` returns `200 OK` and two laptops (ids 1 and 2); phone filtered out.
- `POST /products` returns `201 Created`, new id `4` (three products existed); wrong value would be `200` for the POST.
- `GET /orders` has no handler: `404 Not Found` with error body.
- `self.path.partition("?")` splits path from query string; `urllib` raises `HTTPError` for 4xx and 5xx.
- OpenAPI demo: `openapi: 3.0.3`; YAML is 75 lines; operations: `GET` and `POST` on `/books`, `GET`, `PUT`, `DELETE` on `/books/{id}`.
- Response codes: `GET` and `PUT` list `200, 404`; `POST` lists `201`; `DELETE` lists `204`; six book fields match the model.
- `"$ref": "#/components/schemas/Book"` writes the book once; `parameters` under `/books/{id}` is shared by three methods; `yaml.safe_dump(..., sort_keys=False)` keeps key order.
- Note: `204` and `404` are demo choices; the slides list only endpoints.

## Chapter 3: REST and GraphQL

### In brief and words you will meet

| Term | Meaning in one line | Remember with |
| --- | --- | --- |
| Resource | Anything the API exposes that a URI identifies | Student, book, order |
| URI | Uniform Resource Identifier, a resource's name | `/students/123` |
| Representation | Exchange format of a resource | JSON or XML |
| N plus one problem | One request, then N more for related items | 1 profile, then 1 per post |
| Schema | Server's types, fields and operations | `type Book` with `title`, `author` |
| Query | GraphQL read, like `GET` | `query { books { title } }` |
| Mutation | GraphQL change, like `POST`, `PUT`, `PATCH`, `DELETE` | `mutation { renameUser(...) }` |
| Resolver | Function that fetches data for one field | Reads `title` from a database |
| AppSync | AWS fully managed GraphQL service | Calls DynamoDB and Lambda |
| Subscription | GraphQL live updates | "Your order is being prepared" |

- REST: architectural style, everything a resource with a URI; example `GET /students/101`, `DELETE /students/101`.
- REST drawback: profile, posts and comments need several `GET`s, each adds latency.
- GraphQL: one query naming the fields; server returns only those; schema published and every query checked.
- AWS: AppSync managed; Apollo Server and similar self-managed.

### REST

- Representational State Transfer; widely used style for web APIs; introduced in 2000 by Roy Fielding; the architectural style of the web, every piece of content a resource.

#### The building blocks

- Resource: student, customer, book, order, product, photograph, document; anything identified by a URI.
- Representation: JSON or XML (same student can be either).
- Methods: `GET`, `POST`, `PUT`, `DELETE`. Constraints an API must follow.

#### Architecture of a REST system

- Student portal example. Figure: clients (Android app, iPhone app, browser) exchange JSON or XML via HTTP methods with load-balanced app servers (HTTP or HTTPS).
- Three parts: clients, servers holding resources, representations between them.
- Flow: browser asks for student 101, server identifies the resource, retrieves from the database (`GET`), may use any verb, returns the response.
- Request path: client sends `GET /institute/students/101`, the API server identifies the resource (student 101), reads it from the database, and answers `200` with JSON or XML.

#### REST examples

| Method | URI | Operation |
| --- | --- | --- |
| `GET` | `/institute/students` | Fetch all students |
| `GET` | `/institute/students/123` | Fetch student 123 |
| `POST` | `/institute/students` | Submit student information |
| `PUT` | `/institute/students/123` | Update student 123 |
| `DELETE` | `/institute/students/123` | Delete student 123 |

#### Guidelines for a good REST API

- Resource-oriented paths (`/students`, `/students/123`); proper HTTP methods; meaningful status codes (200, 400 and so on); consistent error messages.

#### Real-world example: food delivery

- Services: order, restaurant (kitchen), delivery, accounting, notification; figure shows an API gateway, adapters for Stripe, Twilio and Amazon SES.
- Steps: retrieve restaurants, retrieve menu, create order, retrieve order status, update delivery status.
- Request flow: user to API gateway, gateway routes to the right service, service fetches and returns.
- Each service has its own REST API and private data.

#### Benefits and drawbacks of REST

- Benefits: mature and widely adopted; easy to test (`curl`, Postman, Swagger); request-response model; no mandatory message broker; any language can call it (C, JavaScript, Python, Java, Go).
- Drawback: Instagram or Facebook screen needs profile, posts, comments, so several `GET`s; latency and complex client logic; poor fit, the need for GraphQL.

### Why GraphQL: the limits of REST

- Need profile, posts, comments on each post: three kinds of `GET`; with 50 posts the client requests profile, posts, then comments per post.
- Each request carries overhead: connection handling, processing, latency.
- REST path: 1 `GET /users/userId` (profile), 2 `GET /users/userId/posts` (posts), 3 `GET /posts/postId/comments` once per post. GraphQL path: one query on `/graphql`, one JSON reply with profile, posts and comments.
- N plus one problem: one initial request triggers N more (20 posts: profile, posts, then comments per post).

### GraphQL

- A client requests related information with a single query; e.g. one student's name and department only; REST returns all information, GraphQL only what was asked.
- Retrieves data and performs operations that change data; widely used in real-time cases.

#### How a GraphQL server works

- Figure: client (laptop, phone) sends a query by HTTP POST; the server reaches a legacy system, microservices and a REST API, each with its database.
- Schema describes types, fields, relationships and operations; data returned as JSON.
- Example: type `Book` with `title`, `author`, `publishedDate`; `String` is a value type, `ID` the identifier.
- Steps: 1 server defines schema; 2 client sends operation by HTTP `POST`; 3 server checks query against schema; 4 server returns response.
- Handling: the client sends an HTTP `POST` with a GraphQL operation; if it is not valid against the schema an error returns and no resolver runs; if valid, resolvers fetch data from databases and services and the JSON response holds only the requested fields.
- Introspection query describes the schema; the server knows types, field names and field types.
- Client sends e.g. "books: title, author, published date"; server validates; resolvers (functions that fetch data) fetch it; only requested fields return (no ISBN or price).
- The server already has a pre-configured schema and checks queries, fields and types against it, then fetches data (publisher or store data may sit in another database).

#### REST and GraphQL compared

- Figure: REST has a request, endpoint and handler per operation (POST create, DELETE delete, GET retrieve, PUT update); GraphQL has one `/graphql` endpoint and the request object picks the handler (createProject, deleteProject, getProject, updateProject).
- REST fetches users with `GET /users`; GraphQL writes a query against the schema.
- GraphQL does not use `PUT`; it uses a mutation. Query = `GET`; mutation covers `POST`, `PUT`, `PATCH`, `DELETE`.

### GraphQL on AWS

- Organisation has customer, inventory, order and payment services; instead of every front end calling each, expose one GraphQL interface that coordinates the data.
- Figure: one JSON answer with parts from DynamoDB (profiles), API Gateway (order service), Lambda (inventory), Aurora (pricing).
- Two options: AppSync (fully managed) and self-managed.

#### Option 1: AWS AppSync, fully managed

- Managed GraphQL server coordinating front-end requests with back ends; provider manages infrastructure.
- Team focuses on schema, data sources, resolvers, behaviour.
- Mobile app sends a query; resolvers pull from DynamoDB, Lambda or HTTP services; results assembled into one response.
- Less operational work: no provisioning, availability or scaling to worry about.

#### Option 2: self-managed GraphQL

- Organisation hosts and runs its own server: Apollo Server, GraphQL Java; figure shows Apollo on Lambda behind API Gateway.
- Managed: less administration, more integrated managed services. Self-managed: you manage the server, greater control and customisation.
- Control means infrastructure control (use another database instead of DynamoDB, any services).

#### The AWS real example, field by field

- Source cited on the slide: the AWS Architecture Blog article "What to consider when modernizing APIs with GraphQL on AWS".
- One JSON answer: `data` holds `profile` (`id` `133434as434d`, `name` Ada Lovelace, `username` adal) and `order`, a list of items: upc `1`, Table, price 899, `inStock` true, `shippingEstimate` 50; upc `2`, Couch, price 1299, `inStock` false, `shippingEstimate` 0.

| Part of the answer | Back end that supplies it |
| --- | --- |
| `profile` | Amazon DynamoDB (user profiles) |
| `order` (the order items) | Amazon API Gateway (order service) |
| `inStock` | AWS Lambda (inventory service) |
| `price` | Amazon Aurora (pricing) |

- API consumers are front-end clients or other back-end services; they make one request and the GraphQL layer fills each field from its own service.
- The slide marks the arrows for `inStock` and `price` to Lambda and Aurora, so one order item is assembled from several services.

#### Managed against self-managed, point by point

| Point | Fully managed (AppSync) | Self-managed (Apollo Server on Lambda, GraphQL Java) |
| --- | --- | --- |
| Who runs the GraphQL server | The cloud provider | Your organisation |
| Infrastructure work | Little: no provisioning, availability or scaling to handle | You manage the server |
| Front door in the AWS example | AppSync itself | Amazon API Gateway, then AWS Lambda running Apollo Server |
| Control and customisation | Lower | Greater |
| Team focus | Schema, data sources, resolvers, behaviour | Those, plus operating the server |

#### Further reader questions

- GraphQL works outside AWS (Azure, GCP, own server, multi-cloud); AWS is used because the course takes it as the cloud; on Azure use App Service and API Management.
- GraphQL is another way of fetching data like REST; when you want specific data go GraphQL; not fetching all data can be faster; more control and customisation.
- Both REST and GraphQL can be synchronous or asynchronous; asynchronous gives live updates (food order: "ready to prepare", "preparing"); GraphQL subscriptions give live order updates.
- Correction: normal query or mutation is request and response over HTTP, like REST; subscription is what suits live updates; sync or async is how the client calls, not a GraphQL property.

### More from the course material (ch. 3)

#### REST on the slides

- Architecture of the web (Fielding, 2000); everything a resource (pages, images, videos, PDFs, business data) with a URI; JSON or XML.
- CRUD: `GET` retrieve, `POST` create, `PUT` update, `DELETE` delete; suitable permissions needed for `POST`, `PUT`, `DELETE`.
- Same user in XML (`<user>` with id, name, profession) and JSON (`{"id": 1, "name": "Shreyas", "profession": "Teacher"}`).
- Sample curl: `curl -X GET https://www.bits.edu/institute/students` and `.../students/123`.
- Guidelines in a freeCodeCamp article; the benefits slide adds a drawback: reduced availability.

#### Why RESTful APIs matter for this course

- Most AI services from AWS, Azure, GCP support REST. Amazon Bedrock builds generative AI apps with foundation models: List models `https://bedrock.us-west-2.amazonaws.com/models` and model inference `.../models/{model-id}/invoke`, both with access tokens, JSON response.
- HuggingFace, LangChain and Prefect also support RESTful APIs.

#### Demo topics

- REST demo: Bookstore. GraphQL demo: Strawberry library, code-first; `@strawberry.type` maps types to Python classes; `@strawberry.field` exposes a method as a field.

#### GraphQL on the slides

- Scenario: profile, posts, comments. REST: `GET /users/{userId}`, `GET /users/{userId}/posts`, `GET /posts/{postId}/comments`; multiple resources need multiple requests.
- Facebook came up with GraphQL in 2015; versatile query language pulling data from several sources in a single call; single request, all-inclusive reply.
- `query` fetches; `mutation` inserts, updates, deletes.
- Server: map to schema definition in SDL (Schema Definition Language), a blueprint for server and client; validation, execution on `/graphql`, JSON response.
- Slide query `books { title author publishedDate }` returns three books (To Kill a Mockingbird, Harper Lee, July 11, 1960; 1984, George Orwell, June 8, 1949; The Great Gatsby, F. Scott Fitzgerald, April 10, 1925); `isbn` and `price` not returned. Book model: `id`, `price` integers; others strings.
- One nested query (`user(id: "123")` with `posts` and `comments`) replaces the three REST calls.

### Chapter 3 demos

- REST demo: `GET /students` 200 (list); `GET /students/123` 200 with all fields incl. `email`; `POST` 201 with new ID 124; `PUT` 200, only `department` changed to AI; `DELETE` 204; next `GET` 404.
- Wrong code, such as 200 on a missing student, breaks the meaningful-status guideline.
- `self.path.rsplit("/", 1)[1]` takes the ID; `urllib` raises on 404.
- GraphQL demo (`graphql-core` 3.2 or later): "name only" returns `{'user': {'name': 'Asha'}}`, resolvers `['user']`.
- "nested" returns profile, both posts and comments in one request; resolvers `user, posts, comments, comments`; REST would need $1 + 1 + 2 = 4$ requests against 1.
- "mutation" renames to "Asha K" under `mutation`, not `PUT`; "bad field" (`email`) rejected in validation with no resolver run.
- `ID!` means never null; each field has its own resolver; `graphql_sync` validates then executes.
- Note: class demo used Strawberry (code-first); `graphql-core` shows schema-first.

## Chapter 4: gRPC, API versioning and API examples

### In brief and words you will meet

| Term | Meaning in one line | Remember with |
| --- | --- | --- |
| RPC | Remote Procedure Call, call a procedure on another machine | `Add(2, 3)` runs on the server |
| Stub | Generated code that packs a call and unpacks the reply | Client stub, server stub |
| Protocol Buffers | Compact binary message format defined in a proto file | `message AddRequest` |
| `protoc` | Protocol buffer compiler that generates code | Python, Java, Go classes |
| HTTP/2 | Newer HTTP version used by gRPC | One connection, many calls |
| Breaking change | Change that makes clients fail | Renaming a field |
| Semantic versioning | Version numbers X.Y.Z with fixed meaning | `2.11.1` |
| Patch | Backward-compatible bug fix | 1.1.0 to 1.1.1 |

- gRPC = Google's open-source RPC framework, Protocol Buffers over HTTP/2 instead of JSON over HTTP; proto file is the contract.
- Calculator: `Add(2, 3)` gives `5`. Versioning: breaking change needs a new major version; movie API 1.0.0, 1.1.0, 1.1.1, 2.0.0.
- Note: this chapter follows the course deck (the slides carry material beyond what the contact session reached).

### RPC

- Communication between client and remote server in distributed client-server applications.
- Figure: caller sends a request with the parameters; callee waits, receives, executes, replies with the result and waits for the next request; caller waits, then resumes.

#### How a call travels

- Client node makes a procedure call, client stub packages it into a message and sends it over the network.
- Network carries messages between stubs.
- Server stub unpacks and passes the call to the server node; the result returns via the server stub and the network to the client stub, which unpacks it for the client node.
- Figure: steps 1 to 10, down the client, across the network (3), up the server (4, 5), back (6 to 10).
- Sequence: client node calls a procedure, for example `Add(2, 3)`; client stub sends a packed request message over the network; server stub unpacks the call for the server node; the result goes back to the server stub, a packed reply crosses the network, and the client stub unpacks it so the caller resumes.

### gRPC

- Created by Google in 2015; robust open-source RPC framework for scalable APIs.
- Protocol Buffers instead of JSON; HTTP/2 instead of HTTP; `protoc` is the compiler.
- 10 or more languages: C# (.NET), C++, Dart, Go, Java, Kotlin, Node, Objective-C, PHP, Python, Ruby.
- Figure: C++ service, Ruby client, Android-Java client, each with a generated stub, messages in protocol buffers.

#### The proto file (API definition)

- Figure: `Greeter` service with `SayHello`; `HelloRequest` has a string `name`, `HelloReply` a string `message`; `= 1` is the field number in the binary message.
- `protoc` generates classes and methods to create and parse messages, plus client and server stubs.
- Defines the API in a language- and platform-neutral way.
- Flow: `calculator.proto` (the contract) goes to `protoc`, which produces message classes (create and parse messages), a client stub and a server stub; the client can be Python, Ruby or Java, the server C++, Go or Python.

#### The calculator proto file

- `syntax = "proto3"`; `service Calculator` with `Add` and `Multiply`; `AddRequest` two integers `a` and `b`, `AddResponse` one integer `result`; `MultiplyRequest` two doubles, `MultiplyResponse` one double.
- Correction: no plain `int` type, use `int32` or `int64`; the response is `MultiplyResponse`, matching the service.

#### gRPC demo

- Quickstart at grpc.io; `calculator.proto`; Python server listens on a port; Python client sends requests and gets results.

#### Advantages and disadvantages

- Advantages: simple well-defined interfaces and schema; polyglot; lightweight and fast; best for inter-service communication.
- Disadvantages: may not suit external-facing services; browser and mobile support early (grpc-Web for a limited set of browsers).

#### Comparison of REST, GraphQL and gRPC

| Feature | Best API type |
| --- | --- |
| Ubiquitous web standard | REST |
| Data fetch | GraphQL |
| Browser support | REST and GraphQL |
| Request caching | REST |
| Code generation | gRPC native (10 or more languages); GraphQL Code Generator (third party); REST Swagger (third party) |
| Payload | GraphQL JSON; REST JSON and XML; gRPC Protocol Buffers |

### API versioning

- Managing changes without disrupting clients; a good strategy communicates changes and lets consumers upgrade at their own pace.
- Why: third parties build integrations expecting stability; careless change forces them to change their software and can break their applications.

#### When to version an API

- Versioning costs effort for consumers and developers; consider it for a breaking change (client applications fail).
- The deck takes this list from a HubSpot article on API versioning.
- Breaking: change request or response format (JSON to XML); change a data type (string to integer); rename a resource; remove resources, properties or methods or change functionality; add a new required field to requests.

#### Semantic versioning

- Meaningful numbers `X.Y.Z`: non-negative integers, no leading zeroes; X major, Y minor, Z patch; each increases numerically. Examples `1.9.0`, `2.11.1`.
- Google Maps JavaScript API: 3.63.10a (13 January 2026 on the deck); 3.63 major and minor series, 10 patch, letters a, d, b sub-patch identifiers.

| Part | Meaning | Rule |
| --- | --- | --- |
| Major | Incompatible API changes | New API; version in the URI routes to the correct host |
| Minor | New, non-breaking functionality | Update the change logs |
| Patch | Backward-compatible bug fix | No new features |

#### Semantic versioning example: a movies API

| Version | What changed |
| --- | --- |
| 1.0.0 | Initial: title, director, release year, plot summary |
| 1.1.0 | Search by genre or actor |
| 1.1.1 | Patch: bug fixes |
| 2.0.0 | Major: new data format or endpoints; clients must update |
| 2.1.0 | New features, backward compatible |
| 2.1.1 | Patch: bug fixes |

- Endpoints: `/api/v1.0.0/movies`, `/api/v1.1.0/movies/search`, `/api/v2.0.0/movies`, `/api/v2.1.0/movies/search`.

### API examples (self study)

- PetStore API: Swagger Petstore, OpenAPI 3.0, at editor.swagger.io (JSON based structure).
- RapidAPI: largest public API marketplace, rapidapi.com.
- Conference API: from "Mastering API Architecture: Design, Operate and Evolve API-Based Systems" (J. Gough and others, O'Reilly, 2023).
- AsyncAPI specification: asyncapi.com, mainly for event-driven architectures.

### Chapter 4 demos

- Contract has 8 lines; `Add(2, 3)` gives `{'result': 5}`; `Multiply(1.5, 4.0)` gives `{'result': 6.0}`; `Divide(1, 2)` gives `{'error': 'unimplemented Divide'}` (not in the contract).
- Stub packs the call as a JSON line; handler plays the server stub (`getattr` finds the method). Real gRPC: binary protocol buffers replace JSON, HTTP/2 replaces the raw socket; `protoc` generates the code.
- Version demo: 1.0.0 to 1.1.0 minor; 1.1.0 to 1.1.1 patch; 1.1.1 to 2.0.0 major; 2.0.0 to 2.1.0 minor; 2.1.0 to 2.1.1 patch.
- Sorted as numbers `['1.9.0', '2.9.0', '2.11.1']`; as text `['1.9.0', '2.11.1', '2.9.0']` (wrong).
- `01.2.3`, `1.2`, `1.x.0` rejected; `3.63.10a` is rejected on purpose (letter outside X.Y.Z).
- `p == "0" or not p.startswith("0")` allows lone zero but not leading zeroes; tuple comparison is semantic order.

## Formulas and numbers to remember

```text
synchronous total = sum of the delays
asynchronous total = the longest single delay
```

In words: calls one after another add up; independent overlapping calls cost only the slowest.

- Example: 1.0, 1.5, 0.5 s gives 3.0 s against 1.5 s (saving 1.5 s). Example: 1 s, 2 s, 1 s gives 4 s against 2 s.

```text
REST requests = 1 (profile) + 1 (posts) + N (comments per post)
```

In words: one request each for profile and posts, then one comments request per post; GraphQL needs one query.

- Example: 20 posts gives $1 + 1 + 20 = 22$. Demo with 2 posts: 4 REST requests against 1 query.

```text
X.Y.Z = major.minor.patch
```

In words: non-negative integers, no leading zeroes, compared part by part as numbers.

- Example: `1.0.0` to `1.1.0` minor, `1.1.0` to `1.1.1` patch, `1.1.1` to `2.0.0` major.

| Item | Value |
| --- | --- |
| Status families | 1xx info, 2xx success, 3xx redirection, 4xx client error, 5xx server error |
| `200` / `201` / `204` | OK / Created / Deleted, no content (demo choice) |
| `400` / `401` / `403` / `404` / `500` | bad request / unauthorized / forbidden / not found / server error |
| REST introduced | 2000, Roy Fielding |
| GraphQL origin | Facebook, 2015 |
| gRPC created | Google, 2015 |
| gRPC languages | 10 or more |
| Bookstore API | 5 endpoints, 6 book fields |
| Orders burst example | 10,000 orders in a short span |
| AWS GraphQL example | `profile` from DynamoDB, `order` from API Gateway, `inStock` from Lambda, `price` from Aurora |
| Lifecycle | Requirements, Design, Configure, Publish, Develop, Test, Deploy |
| Local demo accounts | `42` gives balance 1250.5; `99` gives 404 |
| Student demo | ID 123 exists; POST gives ID 124 |

## Flows and diagrams

Synchronous API: the order service waits for its downstream calls.

```mermaid
flowchart LR
  C["Client"] -->|"POST /orders"| O["Order service"]
  O -->|"GET /consumers/id"| CS["Consumer service"]
  O -->|"GET /restaurant/id"| RS["Restaurant service"]
  CS -->|"reply"| O
  RS -->|"reply"| O
  O -->|"response"| C
```

Asynchronous API: every arrow passes through a channel.

```mermaid
flowchart LR
  C["Client"] -->|"create order"| Q1["Order request channel"]
  Q1 --> O["Order service"]
  O -->|"message"| Q2["Consumer request channel"]
  O -->|"message"| Q3["Restaurant request channel"]
  Q2 --> CS["Consumer service"]
  Q3 --> RS["Restaurant service"]
  CS -->|"reply"| P2["Consumer reply channel"]
  RS -->|"reply"| P3["Restaurant reply channel"]
  P2 --> O
  P3 --> O
  O -->|"reply"| P1["Client reply channel"]
  P1 --> C
```

API development lifecycle:

```mermaid
flowchart TD
  RQ["Requirements"] --> D["Design"] --> CF["Configure<br/>framework, server, storage, cloud"]
  CF --> PB["Publish<br/>experience for developers"]
  CF --> DV["Develop<br/>implement the design"]
  CF --> T["Test"]
  DV --> T
  PB --> DP["Deploy"]
  T --> DP
```

How a GraphQL query is handled:

```mermaid
flowchart LR
  D["1. Server defines schema"] --> P["2. Client sends operation<br/>HTTP POST to /graphql"]
  P --> V["3. Server validates<br/>against schema"]
  V -->|"valid"| X["Resolvers fetch data"]
  V -->|"field not in schema"| E["Error, no resolver runs"]
  X --> J["4. JSON response<br/>only requested fields"]
```

How an RPC call travels:

```mermaid
flowchart LR
  CN["Client node"] --> CST["Client stub<br/>packs call"]
  CST -->|"network"| SST["Server stub<br/>unpacks"]
  SST --> SN["Server node<br/>runs procedure"]
  SN --> SST
  SST -->|"reply over network"| CST
  CST --> CN
```

Which HTTP status code a request gets (a common order of thinking, not a course rule):

```mermaid
flowchart TD
  R["Request arrives"] --> A{"Well formed?"}
  A -->|"no"| E400["400 Bad request"]
  A -->|"yes"| B{"Credentials valid?"}
  B -->|"no"| E401["401 Unauthorized"]
  B -->|"yes"| C{"Allowed to access it?"}
  C -->|"no"| E403["403 Forbidden"]
  C -->|"yes"| D{"Resource exists?"}
  D -->|"no"| E404["404 Not found"]
  D -->|"yes"| F{"Server failure?"}
  F -->|"yes"| E500["500 Internal server error"]
  F -->|"no"| OK["200 OK, or 201 Created"]
```

A REST request path:

```mermaid
flowchart LR
  C["Client"] -->|"GET /institute/students/101"| S["API server"]
  S -->|"identify resource"| R["Student 101"]
  R -->|"read"| D[("Database")]
  D -->|"data"| S
  S -->|"200 and JSON or XML"| C
```

REST against GraphQL for one screen:

```mermaid
flowchart TB
  subgraph REST["REST: 1 + 1 + N requests"]
    A1["Client"] -->|"1. GET /users/userId"| A2["Profile"]
    A1 -->|"2. GET /users/userId/posts"| A3["Posts"]
    A1 -->|"3. comments, once per post"| A4["Comments"]
  end
  subgraph GQL["GraphQL: 1 request"]
    B1["Client"] -->|"one query on /graphql"| B2["GraphQL server"]
    B2 --> B3["Profile, posts, comments in one reply"]
  end
```

Managed or self-managed GraphQL on AWS:

```mermaid
flowchart LR
  M{"Who runs the<br/>GraphQL server?"} -->|"provider"| AS["AWS AppSync"]
  M -->|"you"| AG["API Gateway"] --> AL["Lambda with Apollo Server"]
  AS --> B["DynamoDB, order service, Lambda inventory, Aurora pricing"]
  AL --> B
```

From proto file to stubs:

```mermaid
flowchart LR
  P["calculator.proto<br/>the contract"] --> C["protoc"]
  C --> M["Message classes"]
  C --> CS["Client stub"]
  C --> SS["Server stub"]
  CS --> L1["Client: Python, Ruby, Java"]
  SS --> L2["Server: C++, Go, Python"]
```

Which version part goes up:

```mermaid
flowchart TD
  CH["Change to the API"] --> Q1{"Can existing clients fail?"}
  Q1 -->|"yes: format, type, name,<br/>removal, new required field"| MA["Breaking change:<br/>major, new X"]
  Q1 -->|"no"| Q2{"New backward-compatible feature?"}
  Q2 -->|"yes"| MI["Minor: new Y"]
  Q2 -->|"no, bug fix only"| PA["Patch: new Z"]
```

## Compare and choose

| | Synchronous API | Asynchronous API |
| --- | --- | --- |
| Caller | Waits (blocking) | Carries on (non-blocking) |
| Examples | REST, gRPC, GraphQL | RabbitMQ, Apache Kafka, Amazon SQS |
| Channels | One request and reply channel | Separate request and reply channels |
| Use when | Direct request-response system | Event-driven system |

| | REST | GraphQL | gRPC |
| --- | --- | --- | --- |
| Best for | Ubiquitous web standard, caching | Data fetch of chosen fields | Inter-service communication |
| Browser support | Yes | Yes | Limited (grpc-Web) |
| Code generation | Swagger (third party) | GraphQL Code Generator (third party) | Native |
| Payload | JSON and XML | JSON | Protocol Buffers |
| Protocol | HTTP | HTTP `POST` to one `/graphql` endpoint | HTTP/2 |
| Endpoints | One per resource and method | One | Calls in the proto service |

| | HTTP API | REST API |
| --- | --- | --- |
| What it is | Protocol every web API uses | Design style on top of HTTP |
| Relation | Not rivals: a RESTful API is also an HTTP API | Resources named by URLs, standard verbs, stateless calls |

| | AWS AppSync | Self-managed GraphQL |
| --- | --- | --- |
| Who runs it | Provider manages infrastructure | Your organisation |
| Examples | Managed GraphQL service | Apollo Server, GraphQL Java |
| Trade-off | Less operational work | More control and customisation |

| | With a broker | Without a broker |
| --- | --- | --- |
| Order service | Sends messages, does not wait | Calls each service and waits for all |

| | Fully managed (AppSync) | Self-managed (Apollo, GraphQL Java) |
| --- | --- | --- |
| Infrastructure work | Little, no provisioning or scaling | You manage the server |
| Front door in the AWS example | AppSync itself | API Gateway, then Lambda running Apollo Server |
| Control and customisation | Lower | Greater |
| Team focus | Schema, data sources, resolvers, behaviour | Those, plus operating the server |

| REST | GraphQL | Meaning |
| --- | --- | --- |
| `GET` | query | Read |
| `POST`, `PUT`, `PATCH`, `DELETE` | mutation | Change data |

- Choice flow: open to browsers and the public web with request caching gives REST; open and the client picks the data it fetches gives GraphQL; calls between internal services give gRPC.
- Pick: REST for public API with caching, GraphQL for a mobile screen needing five sources, gRPC for internal microservice calls.

## Traps and common mistakes

- API is a layer over a database → it is a contract; data may come from a database, another API or a forecaster.
- Asynchronous is faster → each call takes the same time; the saving comes from overlapping independent calls (and only independent ones).
- A broker is a server → it is a software layer that routes, holds and buffers messages.
- REST cannot be used asynchronously → REST, gRPC and GraphQL are synchronous APIs but can also be used with asynchronous patterns.
- Mixing queue and topic → queue stores messages until consumed; topic is a channel messages are published to.
- OpenAPI is an API → it is a description format; YAML or JSON, but the API it describes can return XML.
- HTTP API versus REST API as rivals → HTTP is the protocol, REST is a style on top.
- Designing endpoints before requirements → list the CRUD needs of each user first.
- Returning `200` for everything → use `201` for creation, `4xx` for client errors, `5xx` for server faults.
- Verbs in the URI such as `/getStudent` → name resources: `GET /students/123`.
- GraphQL replaces verbs one for one → it has one `/graphql` endpoint reached by `POST`; reads are queries, changes are mutations.
- GraphQL queries are asynchronous by nature → a normal query is request and response; live updates come from a subscription.
- Choosing GraphQL when one simple resource is enough → REST is mature and easy to test.
- Forgetting the schema is the contract → a field not in the schema is rejected; change the schema first, then the clients.
- gRPC for public web APIs → browser support is limited; use it between services.
- Renaming a field and calling it a patch → breaking change, new major version.
- Versioning every change → version only for breaking changes; use minor and patch for the rest.
- Comparing versions as text → compare each part as an integer.
- Changing a proto field number → it identifies the field in the binary message and breaks old clients.
- Treating the status-code decision order as a course rule → it is a common way to think about the codes; real servers may check in a different order.
- Reading the lifecycle as a straight line → Configure feeds both Publish and Develop, and Test hands over to Deploy.
- Calculator proto written with `int` → use `int32` or `int64`, and match `MultiplyResponse`.

## Likely questions

<details>
<summary><strong>Q1.</strong> What does an API contract specify?</summary>

The operation (GET, PUT, POST), which operations exist, what the client must send, what the server returns, and how errors are represented.

</details>

<details>
<summary><strong>Q2.</strong> Three independent services take 1 s, 2 s and 1 s. What is the wait synchronously and asynchronously?</summary>

4 s synchronously (delays add up), 2 s asynchronously (the slowest call).

</details>

<details>
<summary><strong>Q3.</strong> Why does a broker help when 10,000 orders arrive at once?</summary>

It queues the messages and buffers them. Consumers take them at a manageable rate, components are decoupled, and resilience improves.

</details>

<details>
<summary><strong>Q4.</strong> Which status code families mean client error and server error?</summary>

`4xx` is client error (`400`, `401`, `403`, `404`). `5xx` is server error (`500`).

</details>

<details>
<summary><strong>Q5.</strong> Why was OpenAPI needed?</summary>

Without documentation consumers do not know the URLs, methods, request data or authentication. An OpenAPI file states them and supports documentation, client SDKs, server stubs, contract validation, test generation and design reviews.

</details>

<details>
<summary><strong>Q6.</strong> Write the five bookstore endpoints.</summary>

`GET /books`, `POST /books`, `GET /books/{id}`, `PUT /books/{id}`, `DELETE /books/{id}`.

</details>

<details>
<summary><strong>Q7.</strong> What is the N plus one problem and how does GraphQL fix it?</summary>

One request triggers N more (20 posts need $1 + 1 + 20 = 22$ REST requests). GraphQL fetches profile, posts and comments in one query.

</details>

<details>
<summary><strong>Q8.</strong> Which GraphQL keyword replaces `GET`, and which replaces `POST`, `PUT`, `PATCH` and `DELETE`?</summary>

`query` replaces `GET`. `mutation` replaces the four that change data.

</details>

<details>
<summary><strong>Q9.</strong> What does a GraphQL server do before fetching data?</summary>

It validates the query against the schema. A field not in the schema is rejected and no resolver runs.

</details>

<details>
<summary><strong>Q10.</strong> What do the client stub and server stub do in gRPC?</summary>

The client stub packs the call into a message, sends it and unpacks the reply. The server stub unpacks the message, passes it to the server node and packs the result back.

</details>

<details>
<summary><strong>Q11.</strong> Choose REST, GraphQL or gRPC: public API with caching, mobile screen needing five sources, internal microservice calls.</summary>

REST, GraphQL, gRPC, in that order.

</details>

<details>
<summary><strong>Q12.</strong> A new optional response field, then a new required request field. Which version part changes?</summary>

The optional field is non-breaking: minor (1.1.0 to 1.2.0). The required request field is breaking: major (1.2.0 to 2.0.0).

</details>

<details>
<summary><strong>Q13.</strong> AppSync or self-managed GraphQL for a small team with no one to run servers?</summary>

AppSync, the fully managed option. You give up some control and customisation, such as free choice of server framework.

</details>

<details>
<summary><strong>Q14.</strong> Why does the `Divide` demo call fail, and how would real gRPC catch it earlier?</summary>

The server has no `Divide` method. With real gRPC the stub is generated from the same proto file, so a method not in the file is not generated.

</details>

<details>
<summary><strong>Q15.</strong> In the AWS example, which service supplies the `price` field of an order item, and which supplies `inStock`?</summary>

`price` comes from Amazon Aurora (pricing) and `inStock` from AWS Lambda (inventory service). One GraphQL request hides this from the client.

</details>

<details>
<summary><strong>Q16.</strong> Why does REST need four endpoints for create, delete, retrieve and update of a project, while GraphQL needs one?</summary>

REST gives each operation its own method and URI, each with a handler. GraphQL has a single `/graphql` endpoint, and the request object says which handler (create, delete, get or update) runs.

</details>

## Code patterns

Overlap independent calls (printed 3.0 s against 1.5 s):

```python
async def async_call(name):
    await asyncio.sleep(DELAYS[name])
    return name


async def run_asynchronous():
    start = time.perf_counter()
    results = await asyncio.gather(*(async_call(name) for name in DELAYS))
    return results, time.perf_counter() - start
```

One GraphQL query instead of three REST calls:

```graphql
query {
  user(id: "123") {
    id
    name
    posts {
      id
      title
      comments {
        id
        content
      }
    }
  }
}
```

Semantic version parse and classify:

```python
def parse(text):
    parts = text.split(".")
    if len(parts) != 3 or not all(p.isdigit() and (p == "0" or not p.startswith("0")) for p in parts):
        raise ValueError(f"{text} is not X.Y.Z")
    return tuple(int(p) for p in parts)

def change_kind(old, new):
    a, b = parse(old), parse(new)
    if b <= a:
        return "not an upgrade"
    if b[0] > a[0]:
        return "major: breaking change, clients must update"
    if b[1] > a[1]:
        return "minor: new features, backward compatible"
    return "patch: bug fixes only"
```

The calculator contract (corrected types):

```protobuf
service Calculator {
  rpc Add (AddRequest) returns (AddResponse) {}
  rpc Multiply (MultiplyRequest) returns (MultiplyResponse) {}
}

message AddRequest {
  int32 a = 1;
  int32 b = 2;
}
```

## Read more

- [API basics](/docs/bits/api-driven-cloud-architecture/session-1/api-basics): contract, hiding, synchronous against asynchronous, brokers, queues and topics.
- [HTTP APIs and OpenAPI](/docs/bits/api-driven-cloud-architecture/session-1/http-apis-and-openapi): endpoints, methods, status codes, OpenAPI and the bookstore lifecycle.
- [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql): resources, the N plus one problem, schema, queries, mutations, AppSync.
- [gRPC, API versioning and API examples](/docs/bits/api-driven-cloud-architecture/session-1/grpc-and-versioning): RPC, proto files, comparison table, semantic versioning.
