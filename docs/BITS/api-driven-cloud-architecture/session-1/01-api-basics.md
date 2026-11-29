---
id: bits-api-s1-api-basics
title: "What is an API: synchronous and asynchronous APIs"
sidebar_label: "1 · API basics"
sidebar_position: 1
slug: /bits/api-driven-cloud-architecture/session-1/api-basics
description: "What an API is, why applications expose them, and how synchronous and asynchronous APIs differ."
tags: [bits, api]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** An API is a contract that says how a client and a service talk to each other, and it can be used in two ways: waiting for each answer (synchronous) or carrying on while the answer is pending (asynchronous).

:::tip Before you start
- Read the [course map](/docs/bits/api-driven-cloud-architecture/course-map) first to see where this session sits.
- Reading time: about 20 minutes, plus 5 minutes to run the two demos.
- After this chapter you can define an API as a contract, explain why it hides implementation details, tell synchronous from asynchronous APIs, and say what a message broker, producer, consumer, queue, topic and event are.
:::

## In brief

- **API**: a contract between a client and a service. It says which operations exist, what the client sends, what the server returns and how errors look.
- **Hiding**: the client only needs the documented interface. It never needs to know how the server is built.
- **Synchronous**: you place an order at a restaurant and wait at the table until the food comes. Nothing else happens meanwhile.
- **Asynchronous**: you place the order, carry on with your work, and get a notification when the food is ready.
- **Message broker**: the software layer between services that holds, routes and delivers messages in the asynchronous style.
- **Why it matters**: when a service calls three slow services one after another, the delays add up. Calling independent services together cuts the total wait.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| API | A contract and set of rules for how software talks to software | A banking app asks for an account balance |
| Client | The program that makes the request | A mobile app |
| Synchronous (blocking) | The caller waits for the task to finish | Waiting at the restaurant for your food |
| Asynchronous (non-blocking) | The caller carries on while the task is pending | Food ordered, notification arrives later |
| Message broker | Software between services that receives, routes, queues and delivers messages | RabbitMQ, Apache Kafka, Amazon SQS |
| Producer / consumer | The service that sends a message / the service that receives and processes it | The order service sends, the restaurant service receives |
| Queue | Stores messages until they are consumed | An order request queue |
| Topic | A category or channel that messages are published to | An order-created topic |
| Event | A record that something happened | Order created |
| HTTP | Hypertext transfer protocol, the application layer protocol between client and server | A browser opening a website |

## What an API is

- **Starting question**: what do you mean by an API? Many of you already use APIs.
- **An answer from the room, refined**: an API is often described as a layer built over databases that helps us fetch data. It is better described as a contract: a layer that defines how the client and the service interact.
- **A banking application**: as a user I request my account balance. The client sends a request, and the service replies.
- **The contract specifies**:
  - what the operation is: the HTTP operations such as GET, PUT and POST;
  - which operations are available;
  - what information the client must send;
  - what response the server will return;
  - how errors are represented.
- **The account balance example, made concrete**:
  - requesting a balance is a GET operation;
  - I pass the account ID;
  - based on that, the server fetches the answer;
  - the response comes back maybe in JSON format.
- **The API contract describes both** the request and the expected response format.
- **Definition**: an API is a set of rules and protocols, a structured way for software to communicate.
- **The rules specify**:
  - the HTTP method;
  - the URL;
  - the authentication requirements;
  - the request parameters;
  - the data format.

<Infographic src="/img/bits-api/s1-api-basics-client-api-server.jpeg" alt="Three boxes in a row, Client, API and Server, joined by arrows pointing right" caption="The API sits between the client and the server." />

- **Reading the figure**: the client never touches the server directly. Every request goes through the API box, which stands for the contract.

### APIs hide the implementation details

- **Weather example**: to get the weather of a particular city, I send a GET request.
  - The client need not know how the server is implemented.
  - The server collects the weather information. That may come from a database, from another API, or from a forecasting system.
- **What the client needs**: only the documented API interface. It does not need to know how the server is implemented.
- **So we say**: APIs hide the implementation detail.
- **A layer between client and server**: the client accesses the server's functionality through the API contract.
- **Not a separate physical thing**: an API is not necessarily a separate physical component. It is an interface through which the server exposes its functionality.

## Two execution models: synchronous and asynchronous

- **Two fundamental execution models** are used with APIs: synchronous and asynchronous execution.

### Synchronous execution

- **Definition**: an operation waits for another operation to finish before it proceeds.
- **Restaurant example**: you go to a restaurant and place an order as a customer.
  - You wait until the food is prepared.
  - Only after you receive the food do you continue with another activity.
- **This is blocking execution.**

### Asynchronous execution

- **Definition**: one program initiates an operation, and another piece of work carries on while that operation is still pending.
- **Restaurant example**: you place a food order and the restaurant begins preparing it.
  - You may continue your work.
  - Once the food is ready, you receive a notification.
- **This is asynchronous execution**: a program initiates an operation and continues with other work while the operation is pending.
- **Python keywords**: asynchronous programming in Python uses two keywords, `async` and `await`.

<Infographic src="/img/bits-api/s1-api-basics-sync-vs-async.png" alt="Two timelines. Left, synchronous: Process A calls Process B, waits for the response, then continues. Right, asynchronous: Process A calls Process B, keeps working, and gets the response later" caption="Compare the red bar of Process A on each side: on the left it breaks while it waits, on the right it never stops." />

- **Reading the figure**: in the synchronous side Process A pauses at the call, waits for Process B, then gets the response and continues. In the asynchronous side Process A keeps working on its own task while Process B runs, and takes the response when it arrives.

### Blocking and non-blocking

- **Synchronous**: the caller waits for the task to complete. It is blocking.
- **Asynchronous**: the caller can continue other work. It is non-blocking.
- **Rule of thumb**:
  - in an event-driven system, go for the asynchronous approach;
  - in a direct request-response system, go for the synchronous approach.

```mermaid
flowchart TD
    Q["How do the parts of the system talk?"]
    Q -->|"Direct request and response"| S["Synchronous API<br/>REST, gRPC, GraphQL<br/>caller waits (blocking)"]
    Q -->|"Event driven"| A["Asynchronous API<br/>message broker<br/>caller carries on (non-blocking)"]
    S --> S2["Next call starts after the previous one finishes"]
    A --> A2["Several operations start and finish concurrently"]
```

## Synchronous APIs

- **The picture**: the client communicates with an order service, and the order service in turn communicates with two other services, a consumer service and a restaurant service.

<Infographic src="/img/bits-api/s1-api-basics-sync-order-service.png" alt="Client sends POST /orders to the Order Service, which sends GET /consumers/id to the Consumer Service and GET /restaurant/id to the Restaurant Service" caption="Follow the arrows from left to right: one POST fans out into two GET calls." />

- **Reading the figure**: three requests, all in the one request-response style, and the first cannot finish until the other two return.
- **The steps**:
  - the client sends a `POST` to the order service, a "post order";
  - the order service needs information about the customer, so it calls the consumer service with a `GET`, written `GET /consumer/ID`;
  - the order service also calls the restaurant service, again with a `GET`, because it is retrieving information;
  - the order service then processes the information and returns the response to the client.

```mermaid
sequenceDiagram
    participant C as Client
    participant O as Order Service
    participant U as Consumer Service
    participant R as Restaurant Service
    C->>O: POST /orders
    O->>U: GET /consumers/id
    U-->>O: consumer details
    O->>R: GET /restaurant/id
    R-->>O: restaurant details
    O-->>C: order response
```
- **The important point**: a service may have to wait for its downstream API calls to return before it completes its own response.
  - Downstream means the consumer service and the restaurant service that the order service calls.
  - The order service has to wait for those calls to return before completing its own response.
- **Which technologies are synchronous**: REST, gRPC and GraphQL.
  - They can also be used with asynchronous programming patterns.

### When the delays add up

- **Suppose the order service depends on three services**, and each one responds slowly.
  - Even if the calls are sequential, the delays accumulate.
  - The order service needs to wait until each downstream call is processed before it can answer the client.
  - With three services instead of two, it responds more slowly.
- **If the downstream calls are independent**, concurrent execution reduces the total waiting time.
- **So in a distributed application** performance and service dependencies matter.
  - That is the reason asynchronous APIs exist.

## Asynchronous APIs

- **Contrast with the synchronous case**: there the order service waits until the consumer and restaurant services finish and only then answers the client, and the calls are sequential.
- **Asynchronous APIs are built on message brokers**: RabbitMQ, Apache Kafka and Amazon SQS (Amazon Simple Queue Service).
- **Message broker**: a system that receives information or messages from a producer and makes them available to consumers.
- **The idea**: instead of calling another service and waiting for its response, the service publishes a message.

<Infographic src="/img/bits-api/s1-api-basics-async-order-service.png" alt="Client, Order Service, Consumer Service and Restaurant Service joined by message channels: order request channel, consumer request channel, restaurant request channel, their reply channels, and a client reply channel" caption="Notice that every arrow passes through a channel, and that requests and replies use separate channels." />

- **Reading the figure**:
  - the client sends a create-order request that is placed in the order request channel (the order request queue);
  - the order service consumes that request and sends messages to the consumer service and the restaurant service, one arrow each;
  - those two services process the messages, and after processing, replies go through a response channel;
  - there are separate request and reply channels, whereas in the synchronous picture there is a single request and response.

```mermaid
flowchart LR
    C["Client"] -->|"create order"| Q1["Order request channel"]
    Q1 --> O["Order Service"]
    O -->|"message"| Q2["Consumer request channel"]
    O -->|"message"| Q3["Restaurant request channel"]
    Q2 --> U["Consumer Service"]
    Q3 --> R["Restaurant Service"]
    U -->|"reply"| P2["Consumer reply channel"]
    R -->|"reply"| P3["Restaurant reply channel"]
    P2 --> O
    P3 --> O
    O -->|"reply"| P1["Client reply channel"]
    P1 --> C
```
- **Online shopping**: any e-commerce site, Amazon or Flipkart, may receive 10,000 orders in a very short span of time.
  - A queue holds the incoming work.
  - The processing services consume the messages at some manageable rate.
- **What this buys**: online shopping applications improve their resilience, and the asynchronous processing decouples the different components.

### Terminology of asynchronous processing

| Term | Meaning |
| --- | --- |
| Producer | The service that sends the messages |
| Consumer | The service that receives and processes the messages |
| Queue | Stores the messages until they are consumed |
| Event | Something that happened: when the client creates an order, it is an order-created event |
| Message broker | The infrastructure that manages message delivery |

- **Brokers**: RabbitMQ, Apache Kafka and SQS differ in their delivery and storage model, but all of them support asynchronous architecture.

## HTTP APIs

- **HTTP** stands for hypertext transfer protocol. It is an application layer protocol used for communication between the client and the server.
- **What happens when you open a website or any application**: the browser sends a request to the server, and the server sends a response back. The next session goes into this in detail.

**A reader would ask: what is a broker? Is it server details, or something similar?**

- A **message broker** is software that sits between your applications or services and helps them communicate asynchronously.
- Message brokers come in only in asynchronous communication.
- It is an intermediary between the application services.
- **Without a broker** (placing an order on Swiggy):
  - the order goes to the order service;
  - the order service might need to contact the restaurant service;
  - it might also contact the payment service, or the notification service;
  - it has to wait until the processing of all these services completes.
- **With a broker**: the order service can still send messages that other services process independently. It does not have to wait.
- **What the producer does**: when you create an order, the order service creates a message saying that the order was placed. That is the work of a producer.
- **What the broker does**: it receives that message and routes it to the appropriate queue or subscriber. It sends the message to the correct consumer or destination, and it holds the message until the consumers process it.

**A reader would ask: is a broker a server, a cluster, or a software layer?**

- It is software. It is not a server; it is a software layer used in asynchronous communication.
- **Its functions**:
  - message routing: it sends each message to the correct consumer or destination;
  - holding the messages until the consumers process them;
  - acting as a buffer when a large number of messages arrive.
- **Amazon example**: when you place an order, 10,000 other orders may be placed at the same moment. Until you get the notification, which takes a few seconds, you are not waiting, and the whole internet does not wait for the processing to finish.
  - Once you place the order and check out, you get the notification that your order is placed.
- **Summary**: a broker is a middle layer that facilitates asynchronous communication between distributed applications by receiving, routing, queuing and delivering messages.

:::note Added for this site
The broker is software, but that software runs on servers, and in Apache Kafka it runs as a cluster of servers. "Not a server" means the idea is the software layer, not a particular machine.
:::

**A reader would ask: are a topic and a queue the endpoints where messages are consumed?**

- A **topic** is a channel that messages are published to.
- Example: the order service is the producer. It publishes an order-created event, and that order-created event channel is a topic.
- **Definition to remember**: a topic is a category or channel used to publish messages.
- **Several at once**: on one broker you can have multiple topics and queues. Yes, that is possible.

**A reader would ask: in the synchronous diagram, where is the reply? How is that different from the asynchronous one?**

- In the synchronous picture the request and the reply travel on the same channel.
- In the asynchronous picture there is a separate request channel and a separate reply channel.
- In the synchronous case the order service has to wait until the consumer service and the restaurant service complete their processing.
  - Only then do they send a response to the order service.
  - Finally the order service sends the response to the client, which you see in the UI or whatever you have configured.
- It is a single channel, and that is what makes it blocking.

## More from the course material

- **Agenda of the course unit**:
  - introduction to APIs;
  - HTTP APIs;
  - the OpenAPI specification;
  - REST, GraphQL and gRPC based APIs;
  - API versioning and semantic versioning;
  - examples of APIs: the Google Maps API, Rapid API, a conference API and others.
- **API**: the acronym for Application Programming Interface.
- **Definitions in the course material**:
  - an API is a contract between a service and its clients;
  - it is a set of rules and protocols for building and interacting with software applications, and the application is exposed as a set of APIs (the API-first approach);
  - APIs let different software systems communicate, allowing data exchange and functional integration without the end user needing to understand the underlying code.
- **Synchronous execution**: the first task in a program must finish processing before the next task runs [blocked].
- **Asynchronous execution**: a second task can begin executing in parallel, without waiting for an earlier task to finish [non-blocked].
- **Synchronous API**: each request must wait for the previous one to complete before the next can start. Examples: REST, gRPC, GraphQL. The figure shows an order service invoking other services using REST APIs.
- **Asynchronous API**: multiple operations can be initiated and potentially completed concurrently, without waiting for each to finish before starting the next. Examples: message brokers such as RabbitMQ, Apache Kafka and SQS. The figure shows the client and order service invoking other services through message brokers.

## Code you can run

Both demos use the standard library of Python 3.12 and run offline.

### Three slow calls, one after another and then together

Here the three calls stand for the order service asking the customer, restaurant and payment services, which take 1.0, 1.5 and 0.5 seconds. The first run makes them one after another, the second makes them together.

```python
import asyncio
import time

DELAYS = {"customer": 1.0, "restaurant": 1.5, "payment": 0.5}


def blocking_call(name):
    time.sleep(DELAYS[name])
    return name


async def async_call(name):
    await asyncio.sleep(DELAYS[name])
    return name


def run_synchronous():
    start = time.perf_counter()
    results = [blocking_call(name) for name in DELAYS]
    return results, time.perf_counter() - start


async def run_asynchronous():
    start = time.perf_counter()
    results = await asyncio.gather(*(async_call(name) for name in DELAYS))
    return results, time.perf_counter() - start


sync_results, sync_time = run_synchronous()
async_results, async_time = asyncio.run(run_asynchronous())

print("sum of delays  :", sum(DELAYS.values()))
print("synchronous    :", sync_results, round(sync_time, 1), "s")
print("asynchronous   :", async_results, round(async_time, 1), "s")
print("saving         :", round(sync_time - async_time, 1), "s")
```

Printed:

```text
sum of delays  : 3.0
synchronous    : ['customer', 'restaurant', 'payment'] 3.0 s
asynchronous   : ['customer', 'restaurant', 'payment'] 1.5 s
saving         : 1.5 s
```

- **Reading the output**:
  - the synchronous run took 3.0 s, exactly the sum of the three delays (1.0 plus 1.5 plus 0.5): the delays accumulate;
  - the asynchronous run took 1.5 s, the longest single delay: independent calls overlap, so the total is the slowest one;
  - both return the same results in the same order, so only the waiting changed;
  - a wrong value would be an asynchronous time near 3.0 s, which means the calls were not really overlapping.
- **Line by line**:
  - `time.sleep` blocks the whole program, while `await asyncio.sleep` hands control back so other calls can run;
  - `asyncio.gather(*(...))` starts all three calls at once and returns their results in the order given, not the order they finish;
  - `asyncio.run` starts the event loop that runs the asynchronous part;
  - `time.perf_counter()` is a steady clock suited to measuring elapsed time.

:::warning Only independent calls overlap
This saving exists because the three calls do not depend on each other. If the restaurant call needed the customer's answer first, the two would still run one after the other, and the total would be the sum of those two.
:::

### One request and one response over a local server

Picture a client sending a GET with an account ID and getting JSON back. This demo starts a tiny server on a free local port and makes that request, then asks for an account that does not exist to show how an error is represented.

```python
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from http.client import HTTPConnection


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parts = self.path.strip("/").split("/")
        if len(parts) == 2 and parts[0] == "accounts" and parts[1] == "42":
            body = json.dumps({"id": "42", "balance": 1250.5}).encode()
            self.send_response(200)
        else:
            body = json.dumps({"error": "not found"}).encode()
            self.send_response(404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


server = HTTPServer(("127.0.0.1", 0), Handler)
port = server.server_address[1]
threading.Thread(target=server.serve_forever, daemon=True).start()

for path in ["/accounts/42", "/accounts/99"]:
    conn = HTTPConnection("127.0.0.1", port)
    conn.request("GET", path, headers={"Accept": "application/json"})
    response = conn.getresponse()
    print("request line :", "GET", path, "HTTP/1.1")
    print("status       :", response.status, response.reason)
    print("content-type :", response.getheader("Content-Type"))
    print("body         :", json.loads(response.read()))
    conn.close()

server.shutdown()
```

Printed:

```text
request line : GET /accounts/42 HTTP/1.1
status       : 200 OK
content-type : application/json
body         : {'id': '42', 'balance': 1250.5}
request line : GET /accounts/99 HTTP/1.1
status       : 404 Not Found
content-type : application/json
body         : {'error': 'not found'}
```

- **Reading the output**:
  - the first request, for account 42, comes back as `200 OK` with the balance as JSON: the contract (method GET, path with the account ID, JSON response) is kept;
  - the second, for an account that does not exist, comes back as `404 Not Found` with an error body: the contract also says how errors are represented;
  - the client never sees how the server finds the balance, which is the hiding of implementation details.
- **Line by line**:
  - `HTTPServer(("127.0.0.1", 0), Handler)` asks the operating system for any free port, and the demo reads it back from `server_address`;
  - `do_GET` is the server side of the contract: it checks the path and chooses the status;
  - `Content-Length` tells the client how many body bytes to read;
  - `log_message` is overridden to keep the output clean;
  - the thread lets the server and the client run in one script.

## Common mistakes

- **Mistake**: thinking an API is a layer over a database. It feels right because many APIs return stored data. Instead, think of the API as a contract: the data may come from a database, another API or a forecasting system, and the client should not care.
- **Mistake**: calling asynchronous code "faster". It feels right because the demo above is faster. Instead, remember each call took the same time; the saving comes from overlapping independent calls.
- **Mistake**: calling a message broker a server. It feels right because brokers run on servers. Instead, think of it as a software layer that routes, holds and buffers messages.
- **Mistake**: assuming REST means it cannot be used asynchronously. It feels right because REST calls wait for replies. Instead, REST, gRPC and GraphQL are synchronous APIs, but they can also be used with asynchronous programming patterns.
- **Mistake**: mixing up a queue and a topic. Instead: a queue stores messages until consumed, a topic is a channel or category to which messages are published.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> What five things does an API contract specify?</summary>

The operation (such as GET, PUT, POST), which operations are available, what information the client must send, what response the server returns, and how errors are represented.

</details>

<details>
<summary><strong>Q2 (Medium).</strong> An order service calls the customer service (1 s), restaurant service (2 s) and payment service (1 s), all independent. How long does the order service wait in a synchronous style and in an asynchronous style?</summary>

Synchronously it waits 1 plus 2 plus 1, which is 4 seconds. If the three calls overlap it waits for the slowest, 2 seconds. This is the same pattern as the 3.0 s against 1.5 s in the demo.

</details>

<details>
<summary><strong>Q3 (Stretch).</strong> Why does a broker help when 10,000 orders arrive in a short time?</summary>

The broker queues the messages and acts as a buffer. Consumers take them at a manageable rate, so the order service does not wait for all processing, and the components are decoupled, which improves resilience.

</details>

## Check yourself

- I can define an API as a contract and list what it specifies.
- I can explain why the client does not need to know how the server is implemented.
- I can explain synchronous and asynchronous execution with an everyday example.
- I can say which of REST, gRPC, GraphQL and message brokers are synchronous and which are asynchronous.
- I can define producer, consumer, queue, topic, event and message broker.

## Where to go next

- Next: [HTTP APIs and OpenAPI](/docs/bits/api-driven-cloud-architecture/session-1/http-apis-and-openapi).
- Related: [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql), which are synchronous APIs.
