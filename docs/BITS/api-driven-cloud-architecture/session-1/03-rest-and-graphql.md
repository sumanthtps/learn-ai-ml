---
id: bits-api-s1-rest-graphql
title: "REST and GraphQL"
sidebar_label: "3 · REST and GraphQL"
sidebar_position: 3
slug: /bits/api-driven-cloud-architecture/session-1/rest-and-graphql
description: "REST resources, methods and constraints, why GraphQL exists (the N plus one problem), GraphQL schemas, queries and mutations, and how the two compare, with runnable demos."
tags: [bits, api]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** REST models an API as resources reached with HTTP methods, and GraphQL lets the client ask for exactly the fields it wants, from several sources, in one request.

:::tip Before you start
- You should know what an endpoint, a request and a response are: [API basics](/docs/bits/api-driven-cloud-architecture/session-1/api-basics).
- You should know the HTTP methods and status codes: [HTTP APIs and OpenAPI](/docs/bits/api-driven-cloud-architecture/session-1/http-apis-and-openapi).
- Reading time: about 25 minutes, plus the demos.
- After this chapter you can explain REST resources and methods, state the N plus one problem, read a GraphQL schema and query, and choose between REST and GraphQL.
:::

## In brief

- **REST** is an architectural style for web APIs. Everything is a resource with a URI, and HTTP methods act on it.
- **Example**: in a student portal, `GET /students/101` returns one student, and `DELETE /students/101` removes that student.
- **REST drawback**: a social media screen needs a profile, posts and comments, so the client sends several `GET` requests. Each one adds latency.
- **GraphQL** fixes this. The client sends one query that names the fields it wants, and the server returns only those.
- **Schema first**: a GraphQL server publishes a schema of types and fields, and checks every query against it.
- **Managed or self-managed**: on AWS, AppSync is the managed GraphQL service. Apollo Server and similar frameworks are the self-managed option.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Resource | Anything the API makes available and a URI identifies | A student, a book, an order |
| URI | Uniform Resource Identifier, the name of a resource | `/students/123` |
| Representation | The exchange format of a resource | JSON or XML |
| N plus one problem | One request, then N more requests for the related items | 1 profile request, then 1 request per post |
| Schema | The server's list of types, fields and operations | `type Book` with `title` and `author` |
| Query | GraphQL read operation, the equivalent of `GET` | `query { books { title } }` |
| Mutation | GraphQL operation that changes data, the equivalent of `POST`, `PUT`, `PATCH` and `DELETE` | `mutation { renameUser(...) }` |
| Resolver | A function that fetches the data for one field | Reads `title` from a database |
| AppSync | AWS fully managed GraphQL service | Front end calls it, it calls DynamoDB and Lambda |
| Subscription | GraphQL operation that pushes live updates | "Your order is being prepared" |

## REST

- **REST** stands for Representational State Transfer.
- It is one of the most widely used architectural styles for web APIs.
- REST was introduced in 2000 by Roy Fielding.
- It is described as the architectural style of the web: every piece of content is treated as a resource.

### The building blocks

- **Resource**: what the API makes available.
  - A student, a customer, a book, an order, a product, a photograph, a document.
  - Anything identified by a URI is a resource.
- **Resource representation**: the exchange format used to send a resource.
  - It may be JSON or XML.
- **Methods**: REST uses the HTTP methods, the same ones seen in HTTP: `GET`, `POST`, `PUT`, `DELETE`.
- **Constraints**: REST also has a set of constraints that an API must follow.
- **Response format**: the same student can be returned as XML or as JSON (see the sections below).

### Architecture of a REST system

- Take a student portal, a student management system, as the running example.

<Infographic src="/img/bits-api/s1-rest-graphql-rest-architecture.jpeg" alt="REST clients (Android app, iPhone app, browser) exchange JSON or XML with the HTTP methods GET, POST, PUT and DELETE, which reach load-balanced app servers over HTTP or HTTPS" caption="Read left to right: clients, the HTTP methods in the middle, the server group on the right." />

- Reading of the figure:
  - Left: the REST clients. These may be an Android app, an iPhone (iOS) app, or a browser or web application.
  - Middle: the HTTP methods carry JSON or XML between client and server.
  - Right: the load-balanced application servers that hold the resources.
- The clients, the servers (which hold the resources) and the representations exchanged between them are the three parts.
- A request flows like this:
  - Someone uses a browser to retrieve the information of the student with ID 101.
  - The API server identifies the requested resource.
  - It retrieves the relevant data from the database. This is where `GET` is used.
  - It may use any verb, depending on the operation wanted.
  - It communicates through the defined API and returns the response.

```mermaid
flowchart LR
  C["Client<br/>browser or mobile app"] -->|"GET /institute/students/101"| S["API server"]
  S -->|"identify the resource"| R["Resource: student 101"]
  R -->|"read"| D[("Database")]
  D -->|"student data"| S
  S -->|"200 and JSON or XML"| C
```

### REST examples

- **`GET`**: fetching information. With an ID in the path, it fetches that particular student.
- **`POST`**: submitting new information.
- **`PUT`**: updating.
- **`DELETE`**: deleting.

| Method | URI | Operation |
| --- | --- | --- |
| `GET` | `/institute/students` | Fetch all students |
| `GET` | `/institute/students/123` | Fetch the student with ID 123 |
| `POST` | `/institute/students` | Submit the student information |
| `PUT` | `/institute/students/123` | Update the student with ID 123 |
| `DELETE` | `/institute/students/123` | Delete the student with ID 123 |

### Guidelines for a good REST API

- Use **resource-oriented paths**: `/students`, or a student with an ID such as `/students/123`.
- Use **proper HTTP methods**: `GET`, `PUT`, `POST`, `DELETE`.
- Return **meaningful status codes**: 200, 400 and so on, depending on what the operation did. The response should match the outcome.
- Provide **consistent error messages**.

### A real-world example: food delivery

<Infographic src="/img/bits-api/s1-rest-graphql-food-delivery.png" alt="A food delivery application as REST services: couriers, consumers and restaurants reach an API gateway and a restaurant web UI, which call the order, restaurant, kitchen and delivery services, which feed the accounting and notification services through adapters for Stripe, Twilio and Amazon SES" caption="Every service has a REST API, and each service keeps its own data private." />

- This is a food delivery application built with RESTful APIs.
- It has several services: order service, restaurant (kitchen) service, delivery service, accounting service and notification service.
- The flow, step by step:
  - First the user retrieves the restaurants.
  - The restaurant retrieves the menu.
  - The order is created.
  - Once the order exists, the user can retrieve the order status.
  - The delivery status is updated.
- This is a RESTful API based application.
- A request flows like this:
  - The user's request goes to the API gateway.
  - The API gateway routes it, based on the request, to the particular service.
  - That service fetches the information and returns the response.
- Reading of the figure: each hexagon is a service with its own REST API and its own database, and the notes at the bottom say that services have APIs and a service's data is private.

### Benefits and drawbacks of REST

- **Benefits**
  - **Mature and widely adopted**: it is supported by a large number of tools and frameworks.
  - **Easy to test**: use `curl`, Postman, Swagger and other HTTP testing tools.
  - **Request-response communication**: it supports the request-response model.
  - **No mandatory message broker**: you do not need RabbitMQ, Kafka or another broker for HTTP interactions.
  - **Broad language support**: C, JavaScript, Python, Java, Go and any other language can call a REST API.
- **Drawbacks**
  - Take a social media application such as Instagram or Facebook. You want the user profile, the user's posts, and the comments on those posts.
  - That needs several `GET` requests.
  - The multiple requests create latency, and the client logic becomes complex.
  - This is where REST is a poor fit, and it is the need for GraphQL.

## Why GraphQL: the limits of REST

- Take any social media application.
  - You want the user's profile.
  - You want the user's posts.
  - You want the comments that user got on each post.
- That needs three kinds of `GET` request.
- If the user has 50 posts, the client first requests the profile, then the posts, then the comments for each individual post.
- Depending on the API design, this can mean several network requests.
- Each network request carries overhead: connection handling, request processing and network latency.
- This is known as the **N plus one problem**.
  - There is one initial request, but it triggers N more requests.
  - Example: a user has 20 posts. First the profile is requested, then the posts for that profile, then for each post all its comments.
- REST APIs are not useful in these cases. GraphQL was introduced to overcome this drawback of REST.

```mermaid
flowchart TB
  subgraph REST["REST: 1 + 1 + N requests"]
    direction TB
    A1["Client"] -->|"1. GET /users/userId"| A2["Profile"]
    A1 -->|"2. GET /users/userId/posts"| A3["Posts"]
    A1 -->|"3. GET /posts/postId/comments, once per post"| A4["Comments"]
  end
  subgraph GQL["GraphQL: 1 request"]
    direction TB
    B1["Client"] -->|"one query on /graphql"| B2["GraphQL server"]
    B2 --> B3["Profile, posts and comments in one JSON reply"]
  end
```

## GraphQL

- **Main idea**: GraphQL lets a client request related information with a single query.
- **Example**: you want a particular student, in a particular department, with a particular ID, and you only want the name and department.
  - You fetch just that. You need not get the complete information.
  - With REST you get all the information. With GraphQL you get only the particular information you asked for.
- GraphQL retrieves data and also performs the operations that change data.
- It is widely used in real-time use cases.

### How a GraphQL server works

<Infographic src="/img/bits-api/s1-rest-graphql-server-flow.png" alt="A client (laptop and phone) sends a query as an HTTP POST to a GraphQL server, which reaches a legacy system, microservices and a REST API, each with its own database" caption="One entry point on the left, many data sources on the right." />

- Reading of the figure: the client sends one query by HTTP POST, and the GraphQL server fans out to a legacy system, microservices and REST services, each with a database.
- The GraphQL server has a **schema**.
  - The schema describes the available types, fields, relationships and operations.
  - Data is returned in JSON format.
- Example schema: the type is `Book`.
  - Its fields are `title`, `author` and `publishedDate`.
  - `String` is a data type, a string value.
  - `ID` is the identifier.
- **Step 1**: the server defines the schema (types, fields, relationships, operations).
- **Step 2**: the client sends the GraphQL operation through an HTTP `POST`.
- **Step 3**: the server checks the query against the schema.
- **Step 4**: the server returns the response.

```mermaid
flowchart LR
  Q["Client sends HTTP POST<br/>with a GraphQL operation"] --> V{"Valid against<br/>the schema?"}
  V -->|"no"| E["Error returned,<br/>no resolver runs"]
  V -->|"yes"| X["Resolvers fetch data<br/>from databases and services"]
  X --> J["JSON response with<br/>only the requested fields"]
```

**A reader would ask: How is the schema information retrieved, and how does the server know which schema to fetch the data from?**

- GraphQL servers answer a special **introspection query** that describes the schema. A developer does not need to worry about it.
- The server defines the schema: the available types, the names of the fields and the type of each field.
- The client sends a query such as "books: title, author, published date".
- The server validates the query against the schema and checks that the query is valid.
- Once it is valid, the **resolvers** fetch the data.
  - A resolver is a function that fetches the data.
  - For the book example it fetches the title, the author and the published date.
- Only the requested fields come back. If you ask for title, author and published date, you do not get ISBN or price.

**A reader would ask: When a request arrives, does the GraphQL server know up front which schemas and databases to use? For example, the publisher or store information may sit in a different database.**

- Yes. When the client sends a query, the server already has a pre-configured schema.
- It checks the available queries, fields and types against that schema, and finally fetches the requested data.

### REST and GraphQL compared

<Infographic src="/img/bits-api/s1-rest-graphql-rest-vs-graphql.jpeg" alt="Left: REST has one request and endpoint per operation, such as POST to create, DELETE to delete, GET to retrieve and PUT to update, each with its own handler function. Right: GraphQL has one request object sent to the single /graphql endpoint, which dispatches to createProject, deleteProject, getProject and updateProject" caption="REST: four endpoints and four methods. GraphQL: one endpoint, and the request object says which handler runs." />

- Reading of the figure: REST needs a request, an endpoint and a handler for each operation. GraphQL has a single `/graphql` endpoint and the handler is chosen by what the request object asks for.
- To fetch a user profile in REST you call `GET /users`. In GraphQL the schema is different and you write a query against it.

**A reader would ask: Is GraphQL only for fetching data, or can I also put (update) data with it?**

- GraphQL does not use the HTTP `PUT` to update data. It uses a different operation called a **mutation**.
- A **query** is equivalent to `GET`.
- For creating (`POST`), updating (`PUT`, `PATCH`) and deleting (`DELETE`), the keyword changes to **mutation**.
- So mutations cover `POST`, `PUT`, `PATCH` and `DELETE`, and `GET` becomes a query.

## GraphQL on AWS

- In an organisation there are different services: customer data, inventory, order data and payment.
- Instead of requiring every front-end application to call each service, the organisation can expose a **GraphQL interface**.
- The GraphQL layer coordinates the requested data.

<Infographic src="/img/bits-api/s1-rest-graphql-aws-sources.png" alt="API consumers send one GraphQL request, and the response combines data from Amazon DynamoDB (user profiles), Amazon API Gateway (order service), AWS Lambda (inventory service) and Amazon Aurora (pricing)" caption="Follow the blue arrows from each field of the JSON on the right to the service that supplies it." />

- Reading of the figure: each part of one JSON answer (profile, order items, stock flag, price) comes from a different AWS backend.
- There are two options: fully managed GraphQL using AWS AppSync, and self-managed GraphQL.

### Option 1: AWS AppSync, fully managed

<Infographic src="/img/bits-api/s1-rest-graphql-appsync.png" alt="Users call AWS AppSync, which reaches Amazon DynamoDB (user profile), Amazon API Gateway (order service), AWS Lambda (inventory service) and Amazon Aurora (pricing) inside the AWS Cloud" caption="AppSync is the single front door; the four services sit behind it." />

- **AWS AppSync** is a managed service that provides GraphQL APIs. It is a managed GraphQL server that coordinates front-end requests with back-end services.
- **Fully managed** means the cloud provider manages the underlying API infrastructure.
- The development team focuses on the schema design, the data sources, the resolvers and the application behaviour.
- Example: a mobile application sends a GraphQL query to AppSync.
  - Resolvers retrieve the information from several services, for example DynamoDB, Lambda or HTTP-based services.
  - The results are assembled into one GraphQL response.
- It is a managed approach that reduces the operational work: no infrastructure provisioning, availability or scaling to worry about.

### Option 2: self-managed GraphQL

<Infographic src="/img/bits-api/s1-rest-graphql-self-managed.png" alt="Users call Amazon API Gateway, which calls AWS Lambda running an Apollo Server, which reaches DynamoDB, API Gateway (order service), Lambda (inventory service) and Aurora (pricing)" caption="The GraphQL server (Apollo on Lambda here) is now your own component." />

- Instead of a fully managed service, the organisation hosts and operates its own GraphQL server.
- Examples: Apollo Server, GraphQL Java, or other GraphQL server frameworks.
- With managed GraphQL, AWS manages the infrastructure: less infrastructure administration and more integrated managed services.
- With self-managed GraphQL, the organisation manages the server.
- You get greater control and more customisation flexibility.

| Point | Fully managed (AppSync) | Self-managed (Apollo Server on Lambda, GraphQL Java) |
| --- | --- | --- |
| Who runs the GraphQL server | The cloud provider | Your organisation |
| Infrastructure work | Little: no provisioning, availability or scaling to handle | You manage the server |
| Front door in the AWS example | AppSync itself | Amazon API Gateway, then AWS Lambda running Apollo Server |
| Control and customisation | Lower | Greater |
| Team focus | Schema, data sources, resolvers, behaviour | Those, plus operating the server |

```mermaid
flowchart LR
  U["Users"] --> M{"Who runs the<br/>GraphQL server?"}
  M -->|"provider: AppSync"| AS["AWS AppSync"]
  M -->|"you: Apollo Server"| AG["API Gateway"] --> AL["Lambda with<br/>Apollo Server"]
  AS --> B["DynamoDB, API Gateway order service,<br/>Lambda inventory service, Aurora pricing"]
  AL --> B
```

**A reader would ask: What kind of control does self-managed give?**

- Infrastructure control.
- For example, instead of DynamoDB you can use some other database. You can use any services.

**A reader would ask: Can GraphQL be used outside AWS, for example on Azure or another cloud?**

- Yes. GraphQL works with Azure, GCP, or your own server. It is not tied to AWS.
- AWS is used for the examples because the course takes AWS as the cloud provider.
- On Azure you would use Azure App Service and API Management instead of the AWS resources.
- The same answer covers multi-cloud architecture: GraphQL can be used with any cloud.

**A reader would ask: Is GraphQL just another way of fetching data from databases, like REST?**

- Yes, in that sense. When you want specific data and not all the data, you go for GraphQL.
- Because you do not fetch all the data, GraphQL can be faster.
- With GraphQL there is more control and more customisation.

**A reader would ask: Are RESTful and GraphQL APIs synchronous or asynchronous?**

- Both are possible, synchronous and asynchronous.
- Primarily, asynchronous is used in production. Otherwise the caller has to wait for the response and the processing. With asynchronous calls it need not wait.
- Asynchronous also gives **live updates**. Example: you order food, the status changes to "ready to prepare" and then "preparing", and you get each update.
- GraphQL supports **subscriptions**, and with them it is possible to receive live updates about your order.

:::note Correction
A normal GraphQL query or mutation is an ordinary request and response over HTTP, like REST. What makes GraphQL suit live updates is the separate **subscription** operation. Asynchronous or not is a choice in how the client calls the API (blocking or non-blocking code), not a property of GraphQL itself.
:::

## More from the course material

### REST in the course material

- **Architectural style**: REST is the architecture of the web, proposed by Roy Fielding in 2000.
- **Everything is a resource**: web pages, images, videos, PDFs and dynamic business data, each identified by a URI.
- **Representation formats**: JSON or XML.
- **CRUD (create, read, update, delete) mapping**:
  - `GET`: retrieve a representation of the resource.
  - `POST`: create a new resource.
  - `PUT`: update or modify an existing resource.
  - `DELETE`: delete an existing resource.
- Suitable permissions are required for `POST`, `PUT` and `DELETE`.
- The same user in two formats:

```xml
<user>
  <id>1</id>
  <name>Shreyas</name>
  <profession>Teacher</profession>
</user>
```

```json
{
  "id": 1,
  "name": "Shreyas",
  "profession": "Teacher"
}
```

- Sample curl commands:

```bash
curl -X GET https://www.bits.edu/institute/students
curl -X GET "https://www.bits.edu/institute/students/123"
```

- Guidelines for REST API design are listed in a freeCodeCamp article on REST API best practices and endpoint design examples.
- One further drawback is reduced availability (an addition).

### Why RESTful APIs matter for this course

- Most AI services from AWS, Azure or GCP support RESTful APIs.
- Example: Amazon Bedrock is a tool to build generative AI apps with foundation models. Two of its APIs:
  - **List models**: `https://bedrock.us-west-2.amazonaws.com/models`. Pass the request with access tokens, and the response is JSON.
  - **Model inference**: `https://bedrock.us-west-2.amazonaws.com/models/{model-id}/invoke`. Pass the request with access tokens, and the response is JSON.
- The same is true for HuggingFace, LangChain and Prefect, which support RESTful APIs.

### Demo topics

- **REST demo**: a Bookstore application using RESTful APIs.
- **GraphQL demo**: a GraphQL query using the Strawberry GraphQL library in Python with the code-first approach.
  - `@strawberry.type`: a decorator that defines GraphQL types that map to Python classes.
  - `@strawberry.field`: marks a method that should be exposed as a field in the GraphQL schema, so a GraphQL client can query it directly.

### GraphQL in the course material

- **Scenario**: fetch a user profile, their posts and the comments on the posts, from a social media application.
- **REST**:
  1. Fetch the user profile: `GET /users/{userId}`.
  2. Fetch the user's posts: `GET /users/{userId}/posts`.
  3. Fetch comments on posts: `GET /posts/{postId}/comments`.
  - Drawback: fetching multiple resources needs multiple HTTP requests.
- **Origin**: Facebook came up with GraphQL in 2015 to overcome the drawbacks of REST.
- **What it is**: a versatile query language that lets developers build requests that pull data from multiple data sources (several endpoints or databases) in a single API call.
- **Single request and an all-inclusive reply.**
- **Operations**: `query` fetches data. `mutation` inserts, updates or deletes data.
- **Server steps** (client request arrives as an HTTP `POST`):
  - **Map to schema definition**: before processing requests, the server defines a schema in the GraphQL Schema Definition Language (SDL). It lists the data types clients can query and the relationships between them, and acts as a blueprint that server and client both understand.
  - **Validation, execution and response**: the server validates the request against the schema so it only asks for supported data. It executes the request on the `/graphql` endpoint, talks to the databases or data sources, and forms a JSON response.

The query, the data model and the response:

```graphql
query {
  books {
    title
    author
    publishedDate
  }
}
```

- The book data model has `id` (integer), `title`, `author`, `isbn`, `publishedDate` (strings) and `price` (integer).
- The query asks only for `title`, `author` and `publishedDate`, so the JSON `data.books` list holds those three fields for each of three books: "To Kill a Mockingbird" by Harper Lee (July 11, 1960), "1984" by George Orwell (June 8, 1949) and "The Great Gatsby" by F. Scott Fitzgerald (April 10, 1925). `isbn` and `price` are not returned.

REST against GraphQL for the social media scenario:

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

- One query replaces the three REST calls.

### The AWS real example, field by field

The AWS architecture blog example (the source is the AWS Architecture Blog article "What to consider when modernizing APIs with GraphQL on AWS") shows one JSON answer whose parts come from different back ends:

```json
{
  "data": {
    "profile": { "id": "133434as434d", "name": "Ada Lovelace", "username": "adal" },
    "order": [
      { "upc": "1", "name": "Table", "price": 899, "inStock": true, "shippingEstimate": 50 },
      { "upc": "2", "name": "Couch", "price": 1299, "inStock": false, "shippingEstimate": 0 }
    ]
  }
}
```

| Part of the answer | Back end that supplies it |
| --- | --- |
| `profile` | Amazon DynamoDB (user profiles) |
| `order` (the order items) | Amazon API Gateway (order service) |
| `inStock` | AWS Lambda (inventory service) |
| `price` | Amazon Aurora (pricing) |

- The API consumers are front-end clients or other back-end services.
- They make one request, and the GraphQL layer fills each field from its own service.
- The diagram marks the arrows for `inStock` and `price` to Lambda and Aurora, so one order item is assembled from several services.

## Code you can run

Both demos use the Python standard library, except the GraphQL one, which needs `pip install graphql-core` (version 3.2 or later).

### A REST resource with GET, POST, PUT and DELETE

We run a small in-memory server and call it with `urllib`, so you can see each status code and body.

```python
import json, threading, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

students = {123: {"id": 123, "name": "Asha", "department": "CS", "email": "asha@bits.edu"}}

class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body=None):
        data = json.dumps(body).encode() if body is not None else b""
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def body(self):
        return json.loads(self.rfile.read(int(self.headers["Content-Length"])))

    def sid(self):
        return int(self.path.rsplit("/", 1)[1])

    def do_GET(self):
        if self.path == "/students":
            return self.reply(200, list(students.values()))
        item = students.get(self.sid())
        self.reply(200, item) if item else self.reply(404, {"error": "not found"})

    def do_POST(self):
        item = self.body()
        item["id"] = max(students) + 1
        students[item["id"]] = item
        self.reply(201, item)

    def do_PUT(self):
        if self.sid() not in students:
            return self.reply(404, {"error": "not found"})
        students[self.sid()].update(self.body())
        self.reply(200, students[self.sid()])

    def do_DELETE(self):
        self.reply(204) if students.pop(self.sid(), None) else self.reply(404, {"error": "not found"})

    def log_message(self, *args):
        pass

server = HTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{server.server_port}"

def call(method, path, payload=None):
    data = json.dumps(payload).encode() if payload else None
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            code, text = r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        code, text = e.code, e.read().decode()
    print(method, path, "->", code, text)

call("GET", "/students")
call("GET", "/students/123")
call("POST", "/students", {"name": "Ravi", "department": "EEE"})
call("PUT", "/students/123", {"department": "AI"})
call("DELETE", "/students/123")
call("GET", "/students/123")
server.shutdown()
```

Printed output:

```text
GET /students -> 200 [{"id": 123, "name": "Asha", "department": "CS", "email": "asha@bits.edu"}]
GET /students/123 -> 200 {"id": 123, "name": "Asha", "department": "CS", "email": "asha@bits.edu"}
POST /students -> 201 {"name": "Ravi", "department": "EEE", "id": 124}
PUT /students/123 -> 200 {"id": 123, "name": "Asha", "department": "AI", "email": "asha@bits.edu"}
DELETE /students/123 -> 204 
GET /students/123 -> 404 {"error": "not found"}
```

- **Reading the output**
  - `GET` on the student returns the whole record, including `email`. REST returns every field the server decided to send.
  - `POST` returns 201 (created) and the new ID 124, chosen by the server.
  - `PUT` returns 200 with the updated record. Only `department` changed.
  - `DELETE` returns 204 (no content). The next `GET` on the same URI returns 404, so the resource is gone.
  - A wrong status code, such as 200 on a missing student, would break the "meaningful status code" guideline.
- **Line by line**
  - `HTTPServer(("127.0.0.1", 0), Handler)`: port 0 asks the operating system for a free port, and `server.server_port` reads it back.
  - `do_GET`, `do_POST`, `do_PUT` and `do_DELETE`: the handler method name is the HTTP method, so each method maps to one operation on the resource.
  - `self.path.rsplit("/", 1)[1]`: takes the last part of the URI as the student ID.
  - `except urllib.error.HTTPError`: `urllib` raises an error on 404, and the code reads the status and body from it.

### One GraphQL request asks for exactly the fields it wants

We build a schema with `graphql-core`, attach resolvers, and count which resolvers run for each query.

```python
from graphql import build_schema, graphql_sync

schema = build_schema("""
type Comment { id: ID! content: String }
type Post { id: ID! title: String comments: [Comment] }
type User { id: ID! name: String posts: [Post] }
type Query { user(id: ID!): User }
type Mutation { renameUser(id: ID!, name: String!): User }
""")

users = {"123": {"id": "123", "name": "Asha"}}
posts = {"123": [{"id": "p1", "title": "Hello"}, {"id": "p2", "title": "Again"}]}
comments = {"p1": [{"id": "c1", "content": "Nice"}], "p2": []}
calls = []

def user(info, id):
    calls.append("user")
    return users.get(id)

def user_posts(u, info):
    calls.append("posts")
    return posts[u["id"]]

def post_comments(p, info):
    calls.append("comments")
    return comments[p["id"]]

def rename(info, id, name):
    users[id]["name"] = name
    return users[id]

schema.query_type.fields["user"].resolve = lambda root, info, id: user(info, id)
schema.type_map["User"].fields["posts"].resolve = lambda u, info: user_posts(u, info)
schema.type_map["Post"].fields["comments"].resolve = lambda p, info: post_comments(p, info)
schema.mutation_type.fields["renameUser"].resolve = lambda root, info, id, name: rename(info, id, name)

def run(label, source):
    calls.clear()
    result = graphql_sync(schema, source)
    print(label, result.data, result.errors, "resolvers:", calls)

run("name only:", '{ user(id: "123") { name } }')
run("nested:", '{ user(id: "123") { name posts { title comments { content } } } }')
run("mutation:", 'mutation { renameUser(id: "123", name: "Asha K") { name } }')
run("bad field:", '{ user(id: "123") { email } }')
```

Printed output:

```text
name only: {'user': {'name': 'Asha'}} None resolvers: ['user']
nested: {'user': {'name': 'Asha', 'posts': [{'title': 'Hello', 'comments': [{'content': 'Nice'}]}, {'title': 'Again', 'comments': []}]}} None resolvers: ['user', 'posts', 'comments', 'comments']
mutation: {'renameUser': {'name': 'Asha K'}} None resolvers: []
bad field: None [GraphQLError("Cannot query field 'email' on type 'User'.", locations=[SourceLocation(line=1, column=21)])] resolvers: []
```

- **Reading the output**
  - "name only" returns just `name`. The REST record in the first demo also carried `department` and `email`. Here one request fetched exactly one field, and only the `user` resolver ran.
  - "nested" returns the profile, both posts and their comments in one request. In REST that is 1 request for the profile, 1 for the posts and 2 for the comments (one per post), so 4 requests against 1. The resolver list `user, posts, comments, comments` shows the server did the same work behind a single entry point.
  - "mutation" changes the name and returns the new value. It runs under the `mutation` keyword, not `PUT`.
  - "bad field" asks for a field that is not in the schema. The server rejects it during validation, before any resolver runs (the resolver list is empty).
- **Line by line**
  - `build_schema(...)`: reads the schema written in the Schema Definition Language.
  - `ID!`: the `!` means the field is never null.
  - `schema.query_type.fields["user"].resolve = ...`: attaches the function that fetches the data for that field. Each field has its own resolver.
  - `graphql_sync(schema, source)`: validates the query against the schema, then executes it.

:::note Added for this site
The two demos use the Python standard library and `graphql-core` so they run offline. A code-first alternative for GraphQL is Strawberry; `graphql-core` shows the same ideas schema-first and was run with the versions installed in the course environment.
:::

## Common mistakes

- **Using `GET` for everything, or returning 200 for every outcome.** It feels simpler, but clients then cannot tell success from failure. Use the proper method and a meaningful status code.
- **Putting verbs in the URI, such as `/getStudent`.** It reads naturally, but REST paths name resources. Use `/students/123` with `GET`.
- **Thinking GraphQL replaces `GET`, `POST`, `PUT` and `DELETE` with the same verbs.** A GraphQL server usually has one `/graphql` endpoint reached by `POST`. Reads are queries and changes are mutations.
- **Choosing GraphQL when one resource is enough.** It feels more modern. If the client needs one simple resource, REST is mature, easy to test and well supported. Use GraphQL when a screen needs related data from several sources.
- **Forgetting that the schema is the contract.** A field not in the schema is rejected. Change the schema first, then the clients.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Which HTTP method creates a new student, and which URI does it use?</summary>

`POST` to the collection, `/institute/students`. `PUT` and `DELETE` need an ID because they act on one existing student.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A user has 20 posts. How many REST requests does it take to show the profile, the posts and the comments?</summary>

With one request for the profile, one for the posts, and one comments request per post, it is 1 + 1 + 20 = 22 requests. This is the N plus one problem. In GraphQL it is one query.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Which GraphQL keyword replaces `PUT`, `PATCH`, `POST` and `DELETE`, and which replaces `GET`?</summary>

`mutation` replaces the four that change data. `query` replaces `GET`.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> What does the server do with a query before it fetches any data?</summary>

It validates the query against the schema. If the query asks for a field the schema does not have, the server rejects it and no resolver runs, as the "bad field" run showed.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Your organisation has a small team and no one to run servers. Which GraphQL option on AWS fits, and what do you give up?</summary>

AWS AppSync, the fully managed option. The provider handles provisioning, availability and scaling. You give up some control and customisation, for example free choice of server framework, which the self-managed option (Apollo Server and others) allows.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> In the AWS example, which service supplies the `price` field of an order item, and which supplies `inStock`?</summary>

`price` comes from Amazon Aurora (pricing) and `inStock` from AWS Lambda (inventory service). One GraphQL request hides this from the client.

</details>

<details>
<summary><strong>Q7 (Medium).</strong> Why does REST need four endpoints for create, delete, retrieve and update of a project, while GraphQL needs one?</summary>

REST gives each operation its own method and URI, each with a handler. GraphQL has a single `/graphql` endpoint, and the request object says which handler (create, delete, get or update) runs.

</details>

## Check yourself

- I can explain what a resource, a URI and a representation are.
- I can map `GET`, `POST`, `PUT` and `DELETE` to operations on `/students` and `/students/123`.
- I can describe the N plus one problem with the social media example.
- I can read a GraphQL schema, a query and a mutation.
- I can say when to choose AppSync and when to self-manage a GraphQL server.

## Where to go next

- Next chapter: [gRPC, API versioning and API examples](/docs/bits/api-driven-cloud-architecture/session-1/grpc-and-versioning).
- Related: [HTTP APIs and OpenAPI](/docs/bits/api-driven-cloud-architecture/session-1/http-apis-and-openapi), for the methods and status codes REST relies on.
