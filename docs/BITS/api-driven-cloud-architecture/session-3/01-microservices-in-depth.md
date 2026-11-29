---
id: bits-api-s3-microservices
title: "Microservices in depth: API-first design, pipelines per service and the shift back"
sidebar_label: "1 · Microservices in depth"
sidebar_position: 1
slug: /bits/api-driven-cloud-architecture/session-3/microservices-in-depth
description: "Application architecture, API-first design, the CI/CD pipeline of a monolith against a pipeline per service, FTGO monolithic hell, and when a team moves back to a monolith."
tags: [bits, api, microservices, monolith, cicd]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS S1-26_AIMLCZG549, Cloud native applications

**In one line.** A microservice application splits one business into small services that talk through agreed APIs and ship through their own pipelines, so one team's bug does not hold back everyone else, at the price of more pipelines, more network calls and more monitoring.

:::tip Before you start
- You should know the difference between cloud-enabled, cloud-based and cloud-native: see [Cloud-enabled, cloud-based and cloud-native](/docs/bits/api-driven-cloud-architecture/session-2/cloud-enabled-based-and-native).
- You should know what a REST endpoint and an HTTP method are: see [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql).
- Reading time about 30 minutes, plus 5 minutes to run three small programs.
- After this chapter you can explain API-first design with `POST /orders`, compare the pipeline of a monolith with a pipeline per service, describe "monolithic hell" with five teams, and say when a team should choose a monolith.
:::

## In 30 seconds

Think of a food delivery app such as Swiggy or Zomato. Login, restaurant search, ordering, payment, delivery tracking and notifications are all parts of one product. In a monolith (one piece) they ship together, like one big lorry: if one parcel is damaged, the lorry waits. In a microservice design each function is its own small van with its own driver, so one broken van does not stop the rest. The vans still need clear delivery instructions, and those instructions are the API contract. The price is more vans to manage, and sometimes (as one large video service found) a single lorry is cheaper after all.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Application architecture | How the parts of an application are organised, how they communicate and how they work together | Order, restaurant and kitchen parts that call each other |
| Monolith | The whole application built, tested and deployed as one unit | One build for login, payment, order and delivery |
| Microservice | A small autonomous service for one business capability, deployed on its own | A payment service with its own pipeline |
| API-first design | Design the interfaces first, before building the services behind them | `POST /orders` agreed before the order code exists |
| API contract | The endpoints and methods a client may use, with the request and response shapes | `POST /orders` returns an order ID and a status |
| CI (continuous integration) | Code changes are built and tested automatically | A commit starts a build and the unit tests |
| CD (continuous delivery) | Tested changes are prepared and released | A passing build is packaged and deployed |
| Pipeline per service | Every service has its own build, test and deploy pipeline | Payment pipeline, order pipeline, delivery pipeline |
| Monolithic hell | The pain of a large, tightly coupled application that many teams share | Five teams, one release, one failing test |
| Operational complexity | The extra work of running many services, pipelines and monitors | Five pipelines to watch instead of one |

## The big picture

```mermaid
flowchart LR
    A["Application architecture<br/>how parts are organised"] --> B["Microservices<br/>one service per function"]
    B --> C["API-first design<br/>contract before code"]
    C --> D["Pipeline per service<br/>independent releases"]
    D --> E["Gain: release velocity<br/>and deployment independence"]
    D --> F["Cost: more pipelines<br/>and operational complexity"]
    E --> G["Choose by requirements:<br/>some workloads return to a monolith"]
    F --> G
```

## The idea in plain words

Imagine five teams building one food ordering product: customers, restaurants, orders, payments and delivery. If they share one code base and one pipeline, the slowest or most broken team sets the pace for all five. If each team owns a service and a pipeline, the teams still depend on each other's interfaces, but a failure stays inside its own lane. The rest of this chapter follows that idea in the order a reader meets it: what an application architecture is, how services agree on interfaces, how their pipelines differ from a monolith pipeline, and why the answer is not always "more microservices".

## Worked example, step by step

Five teams: customer, restaurant, order, payment and delivery. Each merged 3 changes today. The payment team's change fails a test.

1. **Monolith.** All $5 \times 3 = 15$ changes go into one build. One failing test stops the one release. Teams released: 0 of 5. Changes waiting: 15.
2. **Pipeline per service.** Each team has its own build. The payment build fails. The other four pipelines finish and deploy. Teams released: 4 of 5. Changes waiting: 3.
3. **Pipelines to maintain.** The monolith has 1. The per-service design has 5.
4. **Read the trade.** Release independence rose from 0 of 5 teams shipping to 4 of 5. The number of pipelines rose from 1 to 5, and that is the operational complexity.

In words: independence is bought with more pipelines. The code in the section "Code you can run" reproduces these exact numbers.

## Recap: where the previous chapter ended

- **Cloud-enabled, cloud-based and cloud-native were compared.** The differences between these three were covered in the previous session.
- **This chapter moves on to microservice-based architecture.** Everything below builds on the idea that a modern application is built from parts that can be changed and scaled on their own.

## Application architecture and the food delivery example

- **Application architecture** describes how the different parts of an application are organised, how they communicate and how they work together. This holds for whatever application an organisation builds.
- **Take a food delivery application such as Swiggy or Zomato.** It has user login, registration, restaurant searching, food ordering, payment processing, delivery tracking and notifications.
- **In a microservice-based architecture these functionalities are implemented as separate services.**
  - There is an order service, a restaurant service, a kitchen service and a delivery service.
  - The order service communicates with an accounting service.
  - The restaurant service communicates with a notification service.

```mermaid
flowchart LR
    C["Mobile or web client"] --> G["API gateway"]
    G --> O["Order service"]
    G --> R["Restaurant service"]
    O --> K["Kitchen service"]
    O --> D["Delivery service"]
    O --> A["Accounting service"]
    R --> N["Notification service"]
```

- **Each function becomes one box that can change without the others.** How they are called, and what they return, is the next topic.

<Infographic src="/img/bits-api/s2-microservices-food-delivery.png" alt="Food delivery microservices: courier, consumer and restaurant clients reach an API gateway and a Restaurant Web UI, which call REST APIs on Order, Restaurant, Kitchen, Delivery, Accounting and Notification services, each with its own database, and adapters to Stripe, Twilio and AWS SES" caption="Notice that each service has its own database; a service's data is private to it." />

- **Reading the figure**: the gateway routes client requests to services. Services follow business capabilities. Every service has an API, and a service's data is private to it. Adapters connect to outside services for payments (Stripe), messaging (Twilio) and email (AWS SES).

## API-first design

- **API-first design means designing the interfaces through which the services communicate before implementing the services themselves.**
- **Example for the food delivery application.** The order service exposes an API: `POST /orders`.
  - The caller sends the order details: the user ID, the restaurant ID, the item and the quantity.
  - The order service creates the order and returns a response in JSON.
  - The response holds an order ID and a status, for example confirmed or not confirmed.
- **The mobile application does not need to know how the order service processes or stores the order internally.**
  - It only needs the API contract, which is the set of methods: `POST`, `GET` and `PUT`.
  - It only needs the endpoints.
  - How the order service processes or stores the order is hidden.

```mermaid
sequenceDiagram
    participant M as Mobile app
    participant G as API gateway
    participant O as Order service
    participant D as Order database
    M->>G: "POST /orders: user, restaurant, item, quantity"
    G->>O: route the request
    O->>D: store the order
    O-->>G: "JSON: order ID and status"
    G-->>M: "order ID, status confirmed"
```

- **Benefits of API-first design**
  - Different teams can work independently, because the services are separate.
  - The development of the services can be done independently.
  - Different services can use different programming languages.
  - Front-end and back-end development can happen in parallel.
  - The same API can be used by a mobile application, a web application or any other type of application.
- **In short**, API-first design establishes a clear communication contract between the services. That supports loose coupling and independent development.

```python title="api_contract.py"
import json

order_request = {"user_id": 7, "restaurant_id": 12, "item": "dosa", "quantity": 2}

def post_orders(request):
    required = {"user_id", "restaurant_id", "item", "quantity"}
    if not required <= set(request):
        return 400, {"error": "missing " + ", ".join(sorted(required - set(request)))}
    return 201, {"order_id": 1001, "status": "confirmed"}

for payload in [order_request, {"user_id": 7}]:
    code, body = post_orders(payload)
    print(code, json.dumps(body))
```

**Reading the output.** The first call prints `201 {"order_id": 1001, "status": "confirmed"}` and the second prints a 400 error that lists the three missing fields. The client only ever saw these two shapes, the contract, and never the inside of `post_orders`. If the mobile app had to know how orders are stored, the contract would be leaking.

## CI/CD pipeline: monolith versus microservices

- **This compares software deployment in two architectures.** Start with the two terms.
  - **CI** is continuous integration: the code changes are automatically built and tested.
  - **CD** is more about preparing and releasing those changes.
- **In a monolith there is a single build pipeline.**
  - Suppose the application has login, payment, ordering and delivery functions.
  - If only one module changes, for example the payment code, the application still has to be built and deployed as one unit.
  - So a monolith has a single build pipeline and one deployable unit.
- **In microservices each service has its own pipeline.** This is the **pipeline per service** pattern.
  - The payment service has its own payment pipeline.
  - The order service has an order pipeline.
  - Delivery has a delivery pipeline.
- **If there is a bug in one service, for example payment, the developers fix only that service and redeploy it independently.**
  - Each service can be deployed on its own and released independently.
  - The only catch is that there are more pipelines to manage.
- **Microservices improve release velocity and give deployment independence.** They also add operational complexity, because every service has an individual pipeline.

:::note Correction
The spoken explanation attaches the name "pipeline per service" to the monolith by slip. The pattern belongs to microservices: a monolith has a single build pipeline.
:::

<Infographic src="/img/bits-api/s2-microservices-cicd-compare.png" alt="Left: teams A to D feed one release candidate that is blocked from production by a failing team. Right: each team has its own release lane to production" caption="Find the red crosses: on the left one failure blocks the shared release candidate, on the right it blocks only its own lane." />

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

## FTGO: the monolithic hell pipeline

- **FTGO is also a food ordering application.** It serves here as an architectural example.
- **"Monolithic hell" names the difficulties that appear when a monolithic application becomes very large and tightly coupled.**
- **Consider five teams on the food ordering system**: a customer team, a restaurant team, an order team, a payment team and a delivery team.
  - All the teams work on the same application.
  - One team may have finished its work while another team has introduced a bug.
  - The code and the deployment pipeline are shared between the different services, so a bug in any one service blocks the release of everyone else's changes.
- **That creates several problems**
  - **Release bottleneck**: the teams have to wait for each other.
  - **Testing complexity**: a change can affect modules that look unrelated.
  - **A defect affects the whole application.**
  - **Coordination becomes difficult.**
- **A small change in one service means the application has to be rebuilt and retested**, because for one change the entire code needs rebuilding and retesting.
- **The monolithic pipeline becomes a bottleneck when many teams develop and release features simultaneously.** That is why it is called the monolithic hell pipeline.

<Infographic src="/img/bits-api/s2-microservices-ftgo-monolith-pipeline.png" alt="A large FTGO development organisation with order, restaurant and delivery management teams all committing to one source code repository, feeding one deployment pipeline of Jenkins CI, backlog and manual testing, ending in one FTGO application in production" caption="Notice the single source repository and the manual testing queue in the middle of the pipeline." />

- **Reading the figure**: a large development organisation commits to a single source code repository. The path from code commit to production is long and arduous, and changes wait in a queue until they can be tested manually. The application is large, complex, unreliable and difficult to maintain.

### The microservices pipeline for the same application

- **Compare this with microservices.** Instead of one application pipeline there is a separate pipeline for every service: order management, restaurant, delivery and so on.
- **Each microservice gets its own build, test and deployment process.**
- **The stages for one service, for example order management**
  1. For any code change, a build runs.
  2. After the build, unit tests run.
  3. A container image is created.
  4. The service is deployed.
- **The same happens for payment, order, restaurant and delivery.** The pipelines operate independently.

```mermaid
flowchart LR
    A["Code change"] --> B["Build"] --> C["Unit tests"] --> D["Container image"] --> E["Deploy this service"]
    E -->|"failure"| F["Roll back only this service"]
```

- **Each pipeline is subject to compatibility and integration requirements.**
  - Suppose a developer fixes a bug in the restaurant service.
  - Only that service has to be rebuilt and redeployed.
  - This holds if its interfaces and dependencies remain compatible.
- **The advantages**
  - Faster release.
  - Independent deployment.
  - If a failure happens, that particular service can be rolled back easily.
  - Better ownership, because each team develops its own service.
  - Reduced risk that unrelated changes block releases.
- **Microservices pipelines support independent development and deployment, and they help teams deliver features more frequently.**

<Infographic src="/img/bits-api/s2-microservices-ftgo-microservices-pipeline.png" alt="Order, restaurant and delivery management teams each with their own source repository and deployment pipeline running Jenkins CI to their own service in production" caption="Compare with the previous figure: three teams, three repositories, three pipelines." />

- **Reading the figure**: small, autonomous, loosely coupled teams. Each service has its own source code repository and its own automated deployment pipeline. The result is small, simple, reliable services that are easy to maintain.

## Recent shift back towards a monolith

- **Most organisations have moved from monolithic to microservices, but microservices are not always better.**
- **Example: the Amazon Prime Video workload.** It moved from a microservices-and-serverless approach to a more consolidated, monolithic architecture. This is the opposite of the usual direction.
  - The course material says the move vastly improved the workload's cost and scalability.
  - The team moved all the components into a single process, hosted on Amazon EC2 and Amazon ECS.
  - The course material claims a 90 percent reduction in operational costs.

:::note Not verified
The 90 percent figure is the course material's claim. It was not checked against the original articles for this site. The lesson, that microservices are a choice with costs and not a rule, is the point.
:::

### Why the change happened

- **Microservices have many benefits, but they also create overhead.**
- **Picture a video processing system made of several small services.**
  - One service receives a video as input.
  - Another analyses it.
  - Another checks the result.
  - Another stores the information.
- **If these services continuously exchange large amounts of data, the system pays for it.**
  - A huge network communication cost, with data transfer over the network.
  - Additional infrastructure cost.
  - Increased latency, because several services have to communicate.
  - More complex monitoring and debugging.
- **The team combined the components into one process** instead of communicating between many independently deployed components. They ran it on Amazon EC2 and ECS. That reduced the unnecessary communication and infrastructure overhead, and the workload moved from a microservices-and-serverless model to a more consolidated, monolithic architecture.
- **This example is not a claim that all of Prime Video became monolithic.** It is one workload.

### When to use which

- **Use a monolith** for a small or moderately sized application with simple deployment requirements and small teams. There is less distributed-system overhead.
- **Use microservices** for a large, complex system with independent domains, multiple autonomous teams and more independent releases. Different services can also have different scaling needs, and they can be scaled independently.
- **The architecture should be selected based on application requirements.** Microservices give flexibility, but they also introduce distributed-level complexity and cost.

```mermaid
flowchart TD
    Q["Choose by requirements"] --> S{"Small or moderate app,<br/>small team, simple deployment?"}
    S -->|"yes"| MONO["Monolith: simpler, less distributed overhead"]
    S -->|"no"| L{"Large system, independent domains,<br/>autonomous teams, different scaling?"}
    L -->|"yes"| MS["Microservices: accept distributed complexity and cost"]
    L -->|"no"| R["Re-check the requirements"]
```

**What comes next.** After microservices, the course looks at how applications can run without the developers directly managing servers. That is serverless computing, in [Serverless computing and AWS Lambda](/docs/bits/api-driven-cloud-architecture/session-3/serverless-and-lambda).

## More from the course material

The course material covers these points further. They define the vocabulary used above.

### What a monolithic architecture is

- **Monolith** means composed all in one piece.
- **Monoliths** are typically complex applications that encompass several tightly coupled functions.
- **When all functionality in a system has to be deployed together, we consider it a monolith.**

<Infographic src="/img/bits-api/s2-microservices-ftgo-monolith.png" alt="Food delivery application as one hexagonal monolith with REST API, web UI, order, restaurant and delivery management, notification, billing and payments modules, a MySQL adapter, and adapters to Twilio, AWS SES and Stripe" caption="Look at how many functions sit inside one hexagon, and that only the adapters at the edge reach outside services." />

- **Reading the figure**: couriers, consumers and restaurants reach the application through a REST API and a web UI. Order management, delivery management, restaurant management, notification, billing and payments are modules of one application, with one MySQL adapter for the database.

### Monolithic limitations

- **Technology barrier**: embracing new technologies means the application needs to be rewritten.
- **Scalability**: the only option is scaling the whole application, because the components cannot be scaled independently.
- **Size**: as the application grows, complexity grows, and it may become unmanageable.
- **Difficult to understand**: every new joiner must understand the entire application, not just their own modules, because of dependencies. This is the maintenance project problem.

### What microservices are

- **An architectural style.**
- **Microservices are autonomous, loosely coupled and independently deployable services modelled around a business domain.**
- **Each microservice can focus on a single business capability.**
- **Robert C. Martin's single responsibility principle**: gather together the things that change for the same reasons, and separate those things that change for different reasons.

<Infographic src="/img/bits-api/s2-microservices-business-domain.png" alt="Hexagonal cells labelled Microservice 1 to 4 and N arranged around a central Business Domain" caption="Each hexagon is one service; the business domain sits at the centre." />

### Why microservices are required

- **Use case: a shopping cart application (Amazon, Flipkart and similar).** The problems with building the cart as a monolith fall into four scenarios.

<Infographic src="/img/bits-api/s2-microservices-shopping-cart-scenarios.png" alt="Use case: shopping cart application as a monolith, with four scenarios: agility, hybrid technologies, fault tolerance and scalability" caption="Read the four scenario headings; each is one pain of a monolith." />

| Scenario | Problem in a monolith |
| --- | --- |
| Agility | Any immediate change needs the entire code to be rebuilt, however small (version management) |
| Hybrid technologies | Developers have varying skills, such as C#, Java and Python, but are forced to build the cart with a single technology |
| Fault tolerance | If a feature such as the cart amount debit is not working, the fix means the entire application is rebuilt, retested and redeployed |
| Scalability | The application cannot be scaled selectively; new instances of the same application are needed every time a new feature is developed or deployed |

- **Deployment frequency of large companies**, as given in the course material

| Company | Deployments |
| --- | --- |
| Amazon | 23,000 per day |
| Google | 5,500 per day |
| Netflix | 500 per day |
| Twitter | 3 per week |

These are the course material's figures, not checked against a current source.

<Infographic src="/img/bits-api/s2-microservices-monolith-architecture.png" alt="Monolithic architecture: a box holding UI, Business Logic and Data Access Layer, connected to one Database" caption="Everything in one box means one build and one deployment." />

### Example architecture

- **Service decomposition**: the application is separated into multiple back-end services, and each service is accessed through APIs.
- **The request flow**: the client application calls the API gateway, which is the common entry point and routes each request to the appropriate service. Services communicate through APIs or asynchronous messaging, and each service may have its own database.
- **The benefit**: application capabilities are managed independently.

<Infographic src="/img/bits-api/s2-microservices-example-architecture.png" alt="A client calls an API gateway, which routes to five microservices, each with its own database" caption="Follow the arrows from the gateway to each service and then down to its own database." />

### The cloud microservices market

<Infographic src="/img/bits-api/s2-microservices-market.jpg" alt="Cloud Microservices Market chart from Mordor Intelligence: USD 1.33 billion in 2023 rising to USD 3.72 billion in 2028, CAGR 22.88 percent, fastest growing Asia Pacific, largest North America" caption="Compare the two bars: the market is projected to nearly triple in five years." />

- **Reading the figure**: market size USD 1.33 billion (2023) to USD 3.72 billion (2028), a compound annual growth rate (CAGR) of 22.88 percent. Asia Pacific is the fastest growing region and North America the largest. Major players listed: IBM, Microsoft, AWS, Tata Consultancy Services and Salesforce. The source named on the figure is Mordor Intelligence. These are the source's projections, not figures verified for this site.

### Pipeline guidance source

- **The course material points to the Microsoft Azure Architecture Center guidance on CI/CD for microservices** for the monolith and pipeline-per-service comparison. Its two summary points: a monolith has a single build pipeline where bug fixing delays the release of features, and microservices follow one service, one pipeline, which gives high release velocity and reliability.

## Code you can run

Three small programs make the contrast concrete. They use only the Python 3 standard library. The first is a monolith, one process where orders, payment and delivery sit in one code path. Payment trouble is injected on purpose, so the output repeats exactly.

```python title="mono.py"
import time

class Monolith:
    def __init__(self, payment_mode):
        self.payment_mode = payment_mode
        self.alive = True
        self.orders = []

    def menu(self, restaurant):
        return {"R1": ["biryani", "dosa"]}[restaurant]

    def pay(self, amount):
        if self.payment_mode == "slow":
            time.sleep(0.3)
        if self.payment_mode == "down":
            self.alive = False
            raise RuntimeError("payment module crashed the process")
        return "paid"

    def place_order(self, restaurant, item):
        if not self.alive:
            return "process is down: nothing works"
        assert item in self.menu(restaurant)
        order = {"id": len(self.orders) + 1, "item": item}
        order["payment"] = self.pay(250)
        order["delivery"] = "rider assigned"
        self.orders.append(order)
        return order

    def search(self, term):
        if not self.alive:
            return "process is down: nothing works"
        return [d for d in self.menu("R1") if term in d]

for mode in ["ok", "slow", "down"]:
    app = Monolith(mode)
    start = time.perf_counter()
    try:
        result = app.place_order("R1", "dosa")
    except RuntimeError as err:
        result = "error: " + str(err)
    took = time.perf_counter() - start
    print(mode, "| order:", result, "| took %.1fs" % took)
    print(mode, "| search 'bir':", app.search("bir"))
```

**Reading the output**

```text
ok | order: {'id': 1, 'item': 'dosa', 'payment': 'paid', 'delivery': 'rider assigned'} | took 0.0s
ok | search 'bir': ['biryani']
slow | order: {'id': 1, 'item': 'dosa', 'payment': 'paid', 'delivery': 'rider assigned'} | took 0.3s
slow | search 'bir': ['biryani']
down | order: error: payment module crashed the process | took 0.0s
down | search 'bir': process is down: nothing works
```

- **Slow payment**: the order took 0.3 s because the caller waits inside the same code path. Nothing in the monolith can give up early on the payment piece.
- **Payment down**: the payment failure killed the whole process, so even restaurant search, which has nothing to do with payment, stops working.
- **A wrong value would look like**: search still working in the `down` row. That would mean the modules are isolated, which a shared process does not give you.

**Line by line**

- `self.alive` stands for the one process: when payment fails, the flag turns false for every module. This is how the simulation represents a crash.
- `place_order` calls `menu`, then `pay`, then sets delivery in one sequence, the workflow of the monolith.
- `time.sleep(0.3)` is the injected slowness.

The second program uses three small HTTP services on 127.0.0.1 with free ports: orders, payment and delivery. The order service calls the others over HTTP with a short timeout.

```python title="micro.py"
import json, threading, time, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

def serve(handler_fn):
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            code, body = handler_fn(self.path)
            data = json.dumps(body).encode()
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(data)
            except BrokenPipeError:
                pass
        def log_message(self, *args):
            pass
    server = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server

def call(server, path, timeout=0.1):
    url = "http://127.0.0.1:%d%s" % (server.server_port, path)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, json.load(r)
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        return 503, {"error": type(err).__name__}

def run(mode):
    def payment(path):
        if mode == "slow":
            time.sleep(0.3)
        return 200, {"payment": "paid"}
    pay = serve(payment)
    if mode == "down":
        pay.shutdown(); pay.server_close()
    delivery = serve(lambda p: (200, {"delivery": "rider assigned"}))
    def order(path):
        status, body = call(pay, "/pay?amount=250")
        if status != 200:
            return 202, {"order": "saved as pending", "payment": body["error"]}
        status, rider = call(delivery, "/assign")
        return 200, {"order": "confirmed", **body, **rider}
    orders = serve(order)
    start = time.perf_counter()
    print(mode, "| order:", call(orders, "/place", timeout=1)[1], "| took %.1fs" % (time.perf_counter() - start))
    print(mode, "| delivery still up:", call(delivery, "/assign")[1])

for mode in ["ok", "slow", "down"]:
    run(mode)
```

**Reading the output**

```text
ok | order: {'order': 'confirmed', 'payment': 'paid', 'delivery': 'rider assigned'} | took 0.0s
ok | delivery still up: {'delivery': 'rider assigned'}
slow | order: {'order': 'saved as pending', 'payment': 'TimeoutError'} | took 0.1s
slow | delivery still up: {'delivery': 'rider assigned'}
down | order: {'order': 'saved as pending', 'payment': 'URLError'} | took 0.0s
down | delivery still up: {'delivery': 'rider assigned'}
```

- **Slow payment**: the order service gave up after its 0.1 s timeout and saved the order as pending. The monolith waited 0.3 s.
- **Payment down**: the call failed with a connection error, the order was still accepted as pending, and the delivery service kept working. This is fault isolation.
- **The cost**: there is now a network call that can time out or fail. That is the extra communication and monitoring cost named in the Prime Video discussion. A pending order with an unknown payment needs safeguards such as idempotency keys (a repeated request has no repeated effect) and compensating transactions (an action that undoes an earlier one). This demo does not implement them.

**Line by line**

- `serve` starts an `HTTPServer` on port 0, so the operating system picks a free port, and runs it in a background thread.
- `call` turns any network failure into a `503` result instead of raising, so the caller can decide what to do.
- `pay.shutdown(); pay.server_close()` simulates a payment service that is down.
- The `BrokenPipeError` handler hides noise from the slow case, where the client had already given up before the server wrote its answer.

The third program reproduces the five-team arithmetic of the worked example: one failing payment change, released as a monolith and as services.

```python title="release.py"
teams = ["customer", "restaurant", "order", "payment", "delivery"]
failing = {"payment"}

def monolith_release(teams, failing):
    if failing:
        return {t: "blocked" for t in teams}
    return {t: "released" for t in teams}

def per_service_release(teams, failing):
    return {t: ("blocked" if t in failing else "released") for t in teams}

for name, fn in [("monolith", monolith_release), ("per service", per_service_release)]:
    result = fn(teams, failing)
    shipped = sum(1 for v in result.values() if v == "released")
    print(name, "| shipped", shipped, "of", len(teams), "|", result)

print()
changes_per_team = 3
print("changes waiting in a blocked monolith release:", changes_per_team * len(teams))
print("changes waiting with one broken service:", changes_per_team)
pipelines_mono, pipelines_micro = 1, len(teams)
print("pipelines to maintain: monolith", pipelines_mono, "| per service", pipelines_micro)
```

**Reading the output**

```text
monolith | shipped 0 of 5 | {'customer': 'blocked', 'restaurant': 'blocked', 'order': 'blocked', 'payment': 'blocked', 'delivery': 'blocked'}
per service | shipped 4 of 5 | {'customer': 'released', 'restaurant': 'released', 'order': 'released', 'payment': 'blocked', 'delivery': 'released'}

changes waiting in a blocked monolith release: 15
changes waiting with one broken service: 3
pipelines to maintain: monolith 1 | per service 5
```

- **0 of 5 against 4 of 5** is the release independence gained. **15 against 3** waiting changes is the cost of the shared release. **1 against 5** pipelines is the operational complexity paid for it.
- **A wrong value would look like** the per-service row shipping 5 of 5. That would mean the failing change was not held back at all.
- This is a counting model, not a measurement of a real pipeline. It does not model compatibility between services, which still matters when interfaces change.

**Line by line**

- `monolith_release` returns "blocked" for every team as soon as `failing` is not empty. That one condition is the shared pipeline.
- `per_service_release` checks only the team's own name against `failing`, which is the pipeline per service.

Run them with `python mono.py`, `python micro.py` and `python release.py` on Python 3 with the standard library only. The timings in the first two programs are rounded to 0.1 s.

## Common mistakes

- **"Pipeline per service is how a monolith works."** It feels right because both words appear together in the explanation. A monolith has one build pipeline; the pattern belongs to microservices.
- **"Microservices are always better than a monolith."** It feels right because most organisations moved that way. One video workload moved back to a single process because the network, infrastructure and monitoring cost of chatty services was too high. Choose by requirements.
- **"One bug fix touches only one service, so nothing else is checked."** It feels right because pipelines are independent. Interfaces and dependencies must stay compatible, so each pipeline still carries compatibility and integration tests.
- **"The client must know how the order service stores orders."** It feels right when one team builds both sides. With API-first design the client needs only the contract, the endpoints and methods.
- **"More pipelines mean less work."** It feels right because each one is simpler. There are more pipelines to manage, which is the operational complexity.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> What does API-first design mean?</summary>

It means designing the interfaces through which the services communicate before implementing the services themselves. For the order service the contract is `POST /orders` with the user, restaurant, item and quantity in, and an order ID and status out. It establishes a clear communication contract and supports loose coupling and independent development.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Name three benefits of API-first design.</summary>

Different teams work independently. Services can use different programming languages. Front-end and back-end development run in parallel. The same API serves mobile, web or any other client. Any three are correct.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> What do CI and CD stand for, and what does each do?</summary>

CI is continuous integration: code changes are built and tested automatically. CD is continuous delivery: the changes are prepared and released.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Five teams share one monolith pipeline. One team introduces a bug. What happens, and why is it called monolithic hell?</summary>

The code and the pipeline are shared, so the bug blocks the release of everyone else's finished changes. It causes a release bottleneck, testing complexity, a defect that can affect the whole application and difficult coordination. Even a small change needs the entire code rebuilt and retested. With many teams releasing at once, the pipeline becomes the bottleneck.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> In the pipeline of one microservice, what are the stages after a code change?</summary>

Build, then unit tests, then a container image is created, then the service is deployed. A failure means only that service is rolled back.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> What is the price of a pipeline per service?</summary>

There are more pipelines to manage. Release velocity and deployment independence improve, but operational complexity rises because every service has an individual pipeline.

</details>

<details>
<summary><strong>Q7 (Medium).</strong> A video system is split into services that continuously exchange large amounts of data. What costs appear, and what was done in the Prime Video example?</summary>

Network communication and data transfer cost, extra infrastructure, higher latency and more complex monitoring and debugging. The team combined the components into one process hosted on Amazon EC2 and ECS, which removed the unnecessary communication and infrastructure overhead. This is one workload, not a claim that all of Prime Video became a monolith.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> A start-up has four developers and a simple deployment. Which architecture, and why?</summary>

A monolith is a good fit: a small or moderately sized application, simple deployment requirements and a small team, with less distributed-system overhead. Microservices pay off for large systems with independent domains, autonomous teams, independent releases and different scaling needs.

</details>

<details>
<summary><strong>Q9 (Medium).</strong> Name the four limitations of a monolith listed in the course material.</summary>

Technology barrier (new technology means a rewrite), scalability (only the whole application can be scaled), size (complexity grows and may become unmanageable) and difficult to understand (every new joiner must understand the whole application because of dependencies).

</details>

## Go deeper

- Microsoft Azure Architecture Center, CI/CD for microservices: the guidance the course material cites for the pipeline comparison. Not re-opened for this site.
- The two articles the course material cites for the Prime Video move (devops.com and nordicapis.com). Not re-opened for this site; treat the 90 percent figure as unverified.
- Mordor Intelligence, cloud microservices market figures, as printed on the course figure. Not re-checked for this site.

## Check yourself

- I can explain application architecture and name the services of a food delivery application.
- I can explain API-first design with `POST /orders` and list its benefits.
- I can say what CI and CD each do.
- I can compare a monolith pipeline with a pipeline per service and name the cost.
- I can describe monolithic hell with five teams and its four problems.
- I can list the stages of one microservice pipeline and say what is rolled back on failure.
- I can explain why one video workload moved back to a single process and when a monolith is the better choice.

## Where to go next

- Next: [Serverless computing and AWS Lambda](/docs/bits/api-driven-cloud-architecture/session-3/serverless-and-lambda).
- Related: [DevOps and CI/CD](/docs/bits/api-driven-cloud-architecture/session-3/devops-and-ci-cd), which covers the pipelines in more depth.
- Previous: [Cloud-enabled, cloud-based and cloud-native](/docs/bits/api-driven-cloud-architecture/session-2/cloud-enabled-based-and-native).
