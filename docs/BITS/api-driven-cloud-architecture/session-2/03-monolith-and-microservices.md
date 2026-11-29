---
id: bits-api-s2-microservices
title: "Monolithic and microservices architecture"
sidebar_label: "3 · Microservices"
sidebar_position: 3
slug: /bits/api-driven-cloud-architecture/session-2/monolith-and-microservices
description: "Why one big deployable hurts at scale, what microservices change, and how a CI/CD pipeline differs between a monolith and microservices."
tags: [bits, api, microservices, monolith, cicd]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** A monolith ships every business function as one deployable unit; microservices split the same functions into independently deployed services, which buys independent scaling, faster releases and fault isolation at the price of distributed-system complexity.

:::tip Before you start
- You should know what cloud-native means: see [Cloud-enabled, cloud-based and cloud-native](/docs/bits/api-driven-cloud-architecture/session-2/cloud-enabled-based-and-native).
- You should know what an API gateway and a REST endpoint are: see [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql).
- Reading time about 25 minutes, plus 5 minutes to run the two demo programs.
- After this chapter you can explain why large events break naive systems, list the limits of a monolith, define a microservice, describe API-first design, and compare a monolith pipeline with a pipeline per service.
:::

## In brief

- **Big sales break weak systems.** Millions of users hit the same products at once, and scaling alone does not fix coordination between services and databases.
- **A monolith** packages every module as one deployable application. It is easy to build at first and hard to live with once it is large and tightly coupled.
- **Four monolith limits**: technology barrier, scalability, complexity and difficult maintenance.
- **Microservices** are autonomous, loosely coupled, independently deployable services, each owning one business capability.
- **A food-delivery app** shows the contrast. In a monolith, restaurant search and payment live in one process. As microservices, each is its own service behind an API gateway.
- **Pipelines follow the architecture.** One build and release pipeline for a monolith; one pipeline per service for microservices.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Monolith | Application packaged and deployed as one unit | Customer, order and payment modules in one deployable |
| Microservice | Small, autonomous service for one business capability | A payment service with its own database |
| Loose coupling | Services talk through well-defined interfaces and depend on each other little | Order service only knows the payment API, not its code |
| Idempotency key | A key that makes a repeated operation produce no duplicate effect | Retrying a payment does not charge twice |
| API gateway | Common entry point that routes requests to the right service | The client calls one URL; the gateway picks the service |
| API-first design | Define the interface that services use before or alongside the internals | `GET /orders/123` agreed before the order code exists |
| CDN | Content delivery network: servers near users that serve content | Video chunks served from a nearby city |
| Pipeline per service | Each service has its own build, test and deployment pipeline | A bug in delivery does not block the payment release |

## Case study: Flipkart's big billion sale

- **The event**: the sale was launched on 6 October and opened at 8 am.
  - Discounts were offered across more than 70 categories.
  - There were flash sales and promotional offers.
- **Why take this case**: an ordinary e-commerce application has relatively predictable traffic. A major sale does not.
  - Millions of customers open the same product pages.
  - They check availability, add products and proceed to checkout.
  - All of this generates a huge number of requests to back-end services.
- **If the application is not designed for such traffic**, the server, the database and other resources become overloaded.
- **Many services must stay consistent.** A visit flows from the product catalogue to inventory, from inventory to order, and from order to payment.
- **Large-scale events need** capacity planning, performance testing and a resilient architecture.

### What went wrong

- **Symptoms**
  - The website crashed during high traffic.
  - Products suddenly disappeared from the cart.
  - Some products appeared sold out, even after recovery.
  - In some cases money was deducted without the order being completed.
  - Customers complained and faced difficulties.
- **Problem 1, insufficient capacity**
  - At one point the application handles 10,000 concurrent requests; suddenly it is 100,000, and the server overloads.
  - The application should be scalable: add more application instances and distribute requests with a load balancer.
- **Problem 2, database bottlenecks**
  - Thousands of customers may buy the same product, so the inventory database must handle simultaneous reads and writes.
  - If inventory updates are not coordinated, the application shows inconsistent stock: a product already sold out still appears to have stock.
  - The solution: transactional updates, concurrency control and inventory reservation.
- **Problem 3, shopping cart inconsistency**
  - If cart data is stored only in the memory of one application server and that server fails, the cart disappears.
  - Carts should preserve user sessions across multiple application instances.
- **Problem 4, payment and order coordination**
  - A customer initiates payment and the payment provider processes it, but the order service suddenly becomes unavailable, so the customer sees no order.
  - This is a distributed transaction problem.
  - Safeguards:
    - **Idempotency keys**: repeating an operation does not produce duplicate effects.
    - **Durable event queues**.
    - **Compensating transactions**.
  - Example: if the same payment is requested twice, the customer must not be charged twice.
- **The lesson**: scaling is not enough. An application also needs reliable coordination between different services and databases.

## Case study: Hotstar and 25 million concurrent users

**A reader would ask: what steps did Hotstar take to handle 25 million concurrent users, so that it did not end up like Flipkart?**

- **Predict and prepare.** They predicted the traffic, did stress testing and had compute and scaling ready, because peak season would bring high streaming demand.
- **Scale on load.** Monitor the workload and spin up more nodes in parallel. If the load roughly doubles, a cluster of 100 nodes might add another 100 at peak and shrink back when the load falls.
- **The architectural pieces**: auto scaling and observability (monitoring) were named in the discussion. The full list follows.

| Technique | What it did |
| --- | --- |
| CDN | Distributes content through servers located closer to users instead of one central server, which reduces load on the origin infrastructure, so concurrent users can view content without interruption |
| Load balancing | Redistributes incoming requests across multiple application instances |
| Auto scaling | Adds instances when traffic rises, for example during a major sports event |
| Caching | Frequently requested information is stored in a cache, reducing repeated database operations |
| Monitoring | Latency, error rate, CPU utilisation and throughput are watched |
| Adaptive bit rate streaming | A user with a fast connection receives high resolution video; another receives a lower bit rate. Quality adjusts to the viewer's network, which reduces buffering |

- **They anticipated these challenges and implemented the techniques before the event.**
- **These are general techniques for large-scale streaming**, and together they handled 25 million users.

## Monolithic architecture

- **Application architecture** describes how the different parts of an application are organised, how they communicate and how they work together.
- **Definition**: a monolithic application is packaged and deployed as one unit, one piece.
  - It may have separate services or modules, but finally it is one deployable application.
- **Characteristics**
  - Modules call each other directly inside the application.
  - It is easy to deploy because it is one unit.
  - A change to one module means rebuilding and redeploying the whole application.
- **Why organisations used it first**: it was easy to develop and test.
- **When it hurts**: when the application becomes very large and tightly coupled.

<Infographic src="/img/bits-api/s2-microservices-monolith-layers.png" alt="A monolith drawn as three stacked layers, User Interface, Business Layer and Data Interface, over one database" caption="Look at the single database cylinder under all the layers: one unit, one data store." />

- **Reading the figure**: the user interface, business layer and data interface sit in one stack, and everything reads and writes the same database.

### Food delivery as a monolith

- **Take Swiggy and Zomato as the example.** These are the business functions: customer management, restaurant management, menu browsing, order placement, payment processing and delivery tracking.
- **A food delivery application has many functionalities**: user login, registration, restaurant searching, food ordering, payment processing, delivery tracking and notifications.
- **In a monolith, all of these are part of one deployable system.**
- **The workflow when a customer places an order**
  - The application checks the restaurant menu.
  - It creates the order.
  - It processes the payment.
  - It updates the delivery information.
- **Logically these functions are different, but they execute within the same application deployment.**
- **A bug fix means rebuilding, testing and deploying the entire application.**
- **Well-organised modules still share a deployment boundary.**

```mermaid
flowchart TD
  C["Customer places an order"] --> M
  subgraph M["One deployable application"]
    A["Check restaurant menu"] --> B["Create the order"]
    B --> P["Process the payment"]
    P --> D["Update delivery information"]
  end
  M --> F["Bug fix in any module"]
  F --> R["Rebuild, test and deploy the entire application"]
```

<Infographic src="/img/bits-api/s2-microservices-ftgo-monolith.png" alt="Food delivery application as one hexagonal monolith with REST API, web UI, order, restaurant and delivery management, notification, billing and payments modules, a MySQL adapter, and adapters to Twilio, AWS SES and Stripe" caption="Look at how many functions sit inside one hexagon, and that only the adapters at the edge reach outside services." />

- **Reading the figure**: couriers, consumers and restaurants reach the application through a REST API and a web UI. Inside, order management, delivery management, restaurant management, notification, billing and payments are modules of one application. A MySQL adapter connects the database. Adapters call external cloud services for messaging (Twilio), email (AWS SES) and payments (Stripe).

### Limitations of a monolith

- **1. Technology barrier**
  - An application is first developed in Java; later the team wants Python, for example to add machine learning features.
  - Integrating a different technology into the same application is very difficult. It has a different runtime and environment, and everything is tightly integrated.
  - Microservices allow different services to use different technology stacks.
- **2. Scalability**
  - In a shopping application, search may receive far more traffic than user registration.
  - In a monolith the whole application has to be scaled, including modules that did not need it.
  - Even when only the search functionality changes, the whole application is redeployed. This wastes resources.
- **3. Complexity**
  - As the application grows, the code contains thousands of classes, functions and dependencies.
  - Understanding how one change affects another module becomes very difficult.
- **4. Difficult maintenance**
  - A new developer has to understand a large portion of the application, not only his or her own modules.
  - A change to shared code also affects unrelated functionality.

<Infographic src="/img/bits-api/s2-microservices-monolith-architecture.png" alt="Monolithic architecture: a box holding UI, Business Logic and Data Access Layer, connected to one Database" caption="Everything in one box means one build and one deployment." />

## What microservices are

- **An architectural style** with these properties:
  - **Autonomous**: each service controls its own implementation and operation.
  - **Loosely coupled**: services communicate through well-defined interfaces, which minimises dependencies.
  - **Independently deployable**: a service can be released without the entire application.
  - **Organised around a business domain**: each service is built around a business capability.
- **They follow the single responsibility principle (SRP)**, the S in the SOLID principles.
  - Each microservice focuses on a single business capability.
  - The principle: gather together the things that change for the same reasons, and separate the things that change for different reasons.
  - Example: restaurant rules and payment rules are not related. They change for different business reasons, so they become different services.
- **In short, a microservice is an independently manageable business capability.**

<Infographic src="/img/bits-api/s2-microservices-business-domain.png" alt="Hexagonal cells labelled Microservice 1 to 4 and N arranged around a central Business Domain" caption="Each hexagon is one service; the business domain sits at the centre." />

- **Reading the figure**: each service is a cell around the business domain, and services are numbered 1 to N because the number grows with the domain.

### Why microservices are needed

- **They help when an application needs independent scaling, faster releases and fault isolation.**
- **Independent scaling**: the food delivery app may receive a large number of restaurant search requests. Restaurant search can be scaled on its own, without scaling the other services.
- **Faster releases**: a new recommendation algorithm can be deployed without touching the rest.
- **Fault isolation**: if the recommendation service fails, the system continues to support the other services.
- **They are not free of disadvantages**
  - Network communication.
  - Data consistency challenges.
  - Additional infrastructure.
  - Operational complexity.
- **Still, if you want independent development and scaling, that benefit outweighs the complexity of distributed systems.** That is where microservices are required.

```mermaid
flowchart TD
  Q{"Need independent scaling,<br/>faster releases or fault isolation?"}
  Q -->|"yes"| W{"Does the benefit outweigh<br/>distributed-system complexity?"}
  Q -->|"no"| MONO["A monolith can be simpler,<br/>faster and cheaper"]
  W -->|"yes"| MS["Microservices are required"]
  W -->|"no"| MONO
  MS --> COST["Accept the costs:<br/>network communication, data consistency,<br/>extra infrastructure, operational complexity"]
```

### Example architecture

- **Service decomposition**: the application is separated into multiple back-end services, and each service is accessed through APIs.
- **The request flow**
  - The client application calls the API gateway.
  - The API gateway is the common entry point and routes each incoming request to the appropriate service.
  - Five microservices are listed in the figure.
  - Services communicate through APIs or asynchronous messaging.
  - Each service may have its own database or data model.
- **The benefit**: application capabilities are managed independently.

```mermaid
flowchart TD
  CL["Client application"] --> GW["API gateway<br/>common entry point"]
  GW -->|"routes the request"| S1["Service 1"]
  GW -->|"routes the request"| S2["Service 2"]
  GW -->|"routes the request"| S3["Service 3"]
  S1 --> D1[("Own database")]
  S2 --> D2[("Own database")]
  S3 --> D3[("Own database")]
  S1 <-->|"APIs or asynchronous messaging"| S2
```

<Infographic src="/img/bits-api/s2-microservices-example-architecture.png" alt="A client calls an API gateway, which routes to five microservices, each with its own database" caption="Follow the red arrows from the gateway to each service and then down to its own database." />

- **Reading the figure**: client at the top, API gateway as the single entry point, five services below it, and one database under each service.

### The market for cloud microservices

- **Organisations adopted cloud and microservice technologies** to improve their ability to develop and operate complex software.
- **Three reasons**
  - Faster feature releases.
  - Support for changing traffic patterns.
  - Fewer dependencies between engineering teams.
- **Cloud infrastructure makes it easier to provision resources.**
- **Microservices do not require the cloud.** They can run on-premises as well, and a monolith can also run in the cloud.

<Infographic src="/img/bits-api/s2-microservices-market.jpg" alt="Cloud Microservices Market chart from Mordor Intelligence: USD 1.33 billion in 2023 rising to USD 3.72 billion in 2028, CAGR 22.88 percent, fastest growing Asia Pacific, largest North America" caption="Compare the two bars: the market is projected to nearly triple in five years." />

- **Reading the figure**: market size USD 1.33 billion (2023) to USD 3.72 billion (2028), a compound annual growth rate (CAGR) of 22.88 percent. Asia Pacific is the fastest growing region and North America the largest. Major players listed: IBM, Microsoft, AWS, Tata Consultancy Services and Salesforce. Source on the figure: Mordor Intelligence. These are the source's projections, not figures verified for this site.

### Food delivery as microservices

- **Decompose the application into services**: customer, restaurant, kitchen, order and payment.
- **API-first design**: define the interface through which services communicate before or alongside implementing their internal functionality.
- **Example, the order service exposes endpoints**
  - `GET /orders/123`: get the order with order ID 123.
  - `POST /orders`: create an order.
- **These API contracts differ per service.**
- **Benefits**
  - Other teams can develop against these contracts without knowing the internal implementation.
  - It reduces integration ambiguity.
  - Teams can develop independently.

- The request body, the response and the parallel-team benefits of API-first design are in [Microservices in depth](/docs/bits/api-driven-cloud-architecture/session-3/microservices-in-depth).

<Infographic src="/img/bits-api/s2-microservices-food-delivery.png" alt="Food delivery microservices: courier, consumer and restaurant clients reach an API gateway and a Restaurant Web UI, which call REST APIs on Order, Restaurant, Kitchen, Delivery, Accounting and Notification services, each with its own database, and adapters to Stripe, Twilio and AWS SES" caption="Notice that each service has its own database; the note says a service's data is private." />

- **Reading the figure**: the gateway routes mobile requests to services. Services follow business capabilities (domain-driven design subdomains). Every service has an API, and a service's data is private to it.

## CI/CD pipeline: monolith versus microservices

- **Monolith**: one build and one release pipeline.
  - If some module has a critical bug, the organisation has to delay the complete release until that bug is fixed.
- **Microservices**: each service has its own pipeline.
  - A problem in one pipeline does not prevent other services from being released.
  - This is the **pipeline per service** pattern: each service is independently deployable with its own build, test and deployment process.
- **Advantages of independent releases**
  - Deployment frequency increases.
  - The scope of each release is reduced.
  - Failures are easier to isolate.
```mermaid
flowchart LR
  subgraph MO["Monolith: one pipeline"]
    direction TB
    T1["Teams A to D merge changes"] --> B1["One build"]
    B1 --> X{"Critical bug<br/>in some module?"}
    X -->|"yes"| H["Delay the complete release"]
    X -->|"no"| REL["One release"]
  end
  subgraph MI["Microservices: pipeline per service"]
    direction TB
    S1["Service 1 pipeline"] --> L1["Release 1"]
    S2["Service 2 pipeline"] --> Y{"Problem in<br/>this pipeline?"}
    Y -->|"yes"| HOLD["Only this service waits"]
    Y -->|"no"| L2["Release 2"]
  end
```

- What CI and CD mean, the example per architecture and the stages of a service pipeline are in [Microservices in depth](/docs/bits/api-driven-cloud-architecture/session-3/microservices-in-depth).

<Infographic src="/img/bits-api/s2-microservices-cicd-compare.png" alt="Left: teams A to D feed one release candidate that is blocked from production by a failing team. Right: each team has its own release lane to production" caption="Find the red crosses: on the left one failure blocks the shared release candidate, on the right it blocks only its own lane." />

- **Reading the figure**: in the monolith, teams A to D merge into one release candidate, so a failure from one team stops production for all. With microservices, each team releases separately, so a failure in one lane leaves the other lanes free.

## Code you can run

Two programs on one machine make the contrast concrete. Both are simulations: payment trouble is injected on purpose, so the output is repeatable. The first program is a monolith, one process where orders, payment and delivery sit in one code path.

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

- **Slow payment**: the order took 0.3 s because the caller waits inside the same code path; nothing in the monolith can give up early on the payment piece.
- **Payment down**: the payment failure killed the whole process, so even restaurant search, which has nothing to do with payment, stops working.
- **A wrong value would look like**: search still working in the `down` row. That would mean the modules are isolated, which a shared process does not give you.

**Line by line**

- `self.alive` stands for the one process: when payment fails, the flag turns false for every module. This is how the simulation represents a crash.
- `place_order` calls `menu`, then `pay`, then sets delivery in one sequence, the workflow described above.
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
- **The cost**: there is now a network call that can time out or fail, which is the network communication and data consistency challenge named above. A pending order with an unknown payment is exactly the situation that idempotency keys and compensating transactions exist for. This demo does not implement them.

**Line by line**

- `serve` starts an `HTTPServer` on port 0, so the operating system picks a free port, and runs it in a background thread.
- `call` turns any network failure into a `503` result instead of raising, so the caller can decide what to do.
- `pay.shutdown(); pay.server_close()` simulates a payment service that is down.
- The `BrokenPipeError` handler hides noise from the slow case, where the client had already given up before the server wrote its answer.

Run both with `python mono.py` and `python micro.py` using Python 3.12 and only the standard library. Timings are rounded to 0.1 s and were identical across two runs.

## More from the course material

The course material covers these points further.

### Monolith definition and limitations

- **Monolith** means composed all in one piece.
- **Monoliths** are typically complex applications that encompass several tightly coupled functions.
- **When all functionality in a system has to be deployed together, we consider it a monolith.**
- **Limitations** as stated: technology barrier (adopting new technology means rewriting the application), scalability (the only option is scaling the whole application), size (complexity grows with size and may become unmanageable) and difficult to understand (every new joiner must understand the whole application because of dependencies, the maintenance-project problem).

### Why microservices: shopping cart use case

<Infographic src="/img/bits-api/s2-microservices-shopping-cart-scenarios.png" alt="Use case: shopping cart application as a monolith, with four scenarios: agility, hybrid technologies, fault tolerance and scalability" caption="Read the four scenario headings; each is one pain of a monolith." />

- **Agility**: any change, however small, needs the entire application to be rebuilt (version management).
- **Hybrid technologies**: developers have different skills, such as C#, Java and Python, but are forced to build the cart with a single technology.
- **Fault tolerance**: if a feature such as the cart amount debit is not working, the fix means rebuilding, retesting and redeploying the entire application.
- **Scalability**: the application cannot be scaled selectively; new instances of the whole application are needed every time a new feature is developed.

### Deployment frequency of large companies

| Company | Deployments |
| --- | --- |
| Amazon | 23,000 per day |
| Google | 5,500 per day |
| Netflix | 500 per day |
| Twitter | 3 per week |

- **These are the course material's figures**, not checked against a current source.

### FTGO pipelines

<Infographic src="/img/bits-api/s2-microservices-ftgo-monolith-pipeline.png" alt="A large FTGO development organisation with order, restaurant and delivery management teams all committing to one source code repository, feeding one deployment pipeline of Jenkins CI, backlog and manual testing, ending in one FTGO application in production" caption="Notice the single source repository and the manual testing queue in the middle of the pipeline." />

- **Monolithic hell**: a large development organisation commits to a single source code repository. This creates communication and coordination overhead.
- **The path from code commit to production is long and arduous.** Changes wait in a queue until they can be manually tested.
- **The application is large, complex, unreliable and difficult to maintain.**
- **Why it is called monolithic hell**: operational difficulties arise when the application becomes large and tightly coupled.
  - Picture five teams, for customers, restaurants, orders, payments and delivery, all contributing to one application.
  - A release needs every change integrated into a shared build, and the application must pass all the required tests.
  - If one test fails, or one team introduces a bug while another team has finished, the release is blocked for everyone.

<Infographic src="/img/bits-api/s2-microservices-ftgo-microservices-pipeline.png" alt="Order, restaurant and delivery management teams each with their own source repository and deployment pipeline running Jenkins CI to their own service in production" caption="Compare with the previous figure: three teams, three repositories, three pipelines." />

- **Microservices pipeline**: small, autonomous, loosely coupled teams.
  - Each service has its own source code repository.
  - Each service has its own automated deployment pipeline.
  - The result is small, simple, reliable services that are easy to maintain.
- **Contract and integration tests** in the independent pipelines reduce tight coupling.
- **Benefit**: a team that changes its service builds, tests and deploys just that service, without redeploying the others.
- The stage-by-stage pipeline, compatibility rules and rollback are in [Microservices in depth](/docs/bits/api-driven-cloud-architecture/session-3/microservices-in-depth).

### Recent shift back towards a monolith

- **Amazon Prime Video's streaming service** moved away from a microservices-plus-serverless model to a monolithic architecture, according to the course material.
- **It reports** that the workload's cost and scalability improved vastly.
- **The team moved all components into a single process**, hosted on EC2 and ECS.
- **It claims a 90 percent reduction in operational costs.**
- **This challenges the assumption that microservices are always better.** The workload was a video monitoring (processing) system that had been built from microservices and was redesigned into a more consolidated architecture.
- **Why microservices can be expensive**: picture a video system with several small services. One receives the video, another analyses it, another checks the result and another stores it. If they continuously exchange large amounts of data, the system pays for:
  - network communication and data transfer, including serialization;
  - additional infrastructure;
  - increased latency, because several services must communicate;
  - more complex monitoring and debugging, and extra operational complexity.
- **What changed**: the components were combined into one process hosted on Amazon EC2 and ECS. Components that run together exchange information in memory instead of through remote calls, so data transfer, communication and infrastructure overhead fall.
```mermaid
flowchart LR
  subgraph BEFORE["Before: microservices"]
    direction LR
    A1["Receive video"] -->|"network and serialization"| A2["Analyse"]
    A2 -->|"network and serialization"| A3["Check result"]
    A3 -->|"network and serialization"| A4["Store"]
  end
  subgraph AFTER["After: one process on EC2 and ECS"]
    direction LR
    B1["Receive video"] -->|"in memory"| B2["Analyse"]
    B2 -->|"in memory"| B3["Check result"]
    B3 -->|"in memory"| B4["Store"]
  end
  BEFORE ==>|"consolidated"| AFTER
```

- **Choose the architecture by requirements.** A monolith can be simpler, faster and cheaper than a distributed microservice design, as in this case. When to use which is worked through in [Microservices in depth](/docs/bits/api-driven-cloud-architecture/session-3/microservices-in-depth).

:::note Not verified
The course material cites two articles for this. The figure and the details were not checked against the original source for this site. Treat the lesson, that microservices are a choice with costs and not a rule, as the point.
:::

## Common mistakes

- **"Scaling out fixes any big-event failure."** It feels right because the first symptom is overload. Check coordination too: stock updates, cart storage and payment-order consistency need concurrency control, shared session storage and idempotency keys.
- **"Microservices only run in the cloud, and monoliths only on-premises."** It feels right because the two arrived together. Either architecture runs in either place.
- **"A well-organised monolith is already independent modules."** Modules still share one deployment boundary, so one bug fix still means rebuilding and redeploying everything.
- **Splitting services without agreed interfaces.** It feels productive. Define API contracts first, so teams can build against them without knowing internals.
- **Ignoring the cost of distribution.** The demo shows a call that can time out. Plan for timeouts, retries and consistency before splitting.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name the four limitations of a monolith.</summary>

Technology barrier, scalability, complexity and difficult maintenance. Each follows from one deployable unit with tightly coupled modules.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is the single responsibility principle in microservices terms?</summary>

Gather together the things that change for the same reasons and separate the things that change for different reasons. Restaurant rules and payment rules change for different reasons, so they are different services.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A customer paid, but the order service was down and no order exists. Which safeguards help, and why?</summary>

Idempotency keys let a retry avoid a second charge. Durable event queues keep the order request until the order service returns. Compensating transactions undo or fix a payment that has no order.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> In the demo, why did search stop in the monolith when payment failed, but delivery kept working in the microservices version?</summary>

In the monolith, all modules share one process, so a payment crash ends everything. In the microservices version, each service is its own server, and the order service handles the payment failure by saving a pending order.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> When would you keep a monolith even though you know microservices?</summary>

When you do not need independent scaling, fast independent releases or fault isolation, the benefit may not outweigh the network, consistency and operational complexity of a distributed system. The Prime Video example, as cited, points the same way.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Why can a team see a monolith pipeline block a release even when only one team made a mistake?</summary>

All teams share one code base, one build and one deployment pipeline. One failing test or bug stops the shared release, so every other team's finished work waits. With a pipeline per service, only the failing service is held back.

</details>

<details>
<summary><strong>Q7 (Medium).</strong> A video system split into many services spends heavily on moving data between them. What can be done, and what does it show?</summary>

Combine the chatty components into one process, as one Prime Video workload did on EC2 and ECS. It removes network transfer, serialization and extra infrastructure. It shows that architecture should be chosen from requirements, not by default.

</details>

## Check yourself

- I can explain why a major sale breaks a system even when capacity is added.
- I can list the techniques used to serve 25 million concurrent users.
- I can name the four limits of a monolith with an example of each.
- I can define a microservice by its four properties and the single responsibility principle.
- I can explain API-first design with `GET /orders/123`.
- I can compare a monolith pipeline with a pipeline per service.
- I can say when a monolith is the better choice and why.

## Where to go next

- Next: [Serverless computing](/docs/bits/api-driven-cloud-architecture/session-2/serverless-computing).
- Related: [DevOps and CI/CD](/docs/bits/api-driven-cloud-architecture/session-3/devops-and-ci-cd), which covers the pipelines in depth.
