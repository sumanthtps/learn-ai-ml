---
id: bits-api-s2-cheatsheet
title: "Session 2 cheatsheet: requirements, cloud-native, microservices and serverless"
sidebar_label: "Cheatsheet"
sidebar_position: 99
slug: /bits/api-driven-cloud-architecture/session-2/cheatsheet
description: "One-page revision sheet for session 2 (31 October): modern application requirements, cloud-enabled, cloud-based and cloud-native, monolith and microservices, and an introduction to serverless. DevOps, GitOps and containers are in session 3."
tags: [bits, cheatsheet]
---

**In one line.** Modern platforms need zero downtime, fast feedback, multi-device support and data-driven design at huge scale, which pushes teams from one monolith on a rented server to independently deployed services and sometimes serverless functions. DevOps, GitOps and containers continue in the [session 3 cheatsheet](/docs/bits/api-driven-cloud-architecture/session-3/cheatsheet).

## The session on one page

```mermaid
flowchart TB
  R["1 Requirements<br/>4 general + 11 quality attributes"] --> S["2 Four shifts<br/>monolith to microservices<br/>on-prem to cloud<br/>VM to container<br/>old CI/CD to cloud-native CI/CD"]
  S --> M["2 Three models<br/>cloud-enabled, cloud-based, cloud-native"]
  M --> MS["3 Monolith<br/>vs microservices"]
  MS --> SL["4 Serverless intro<br/>FaaS, Lambda, exam style"]
  M --> CN["2 CNCF ecosystem"]
  SL -.-> S3["Session 3 cheatsheet<br/>DevOps, GitOps, containers, AWS"]
```



## Chapter 1: Modern application requirements

### Welcome and the plan for session 2

- Session 1 covered API and cloud basics; session 2 covers why particular technologies are used.
- Agenda in order:
  - Modern application requirements (Netflix, Amazon Prime Video, Disney Hotstar).
  - Why cloud-native came about and how it evolved.
  - Cloud-enabled vs cloud-based vs cloud-native.
  - Ecosystem: microservices, service mesh, serverless. DevOps, GitOps, containers and Kubernetes follow in session 3 (see the [session 3 cheatsheet](/docs/bits/api-driven-cloud-architecture/session-3/cheatsheet)).
- The course outline adds: introducing cloud-native software, examples of cloud-native apps, the CNCF (Cloud Native Computing Foundation) landscape, and a closing case study that analyses a cloud-native application architecture.

### The platforms and the two groups of requirements

- Platforms: streaming and OTT (over the top), social media, e-commerce. All serve millions of users at once.
- Two groups: general requirements, and quality attributes (non-functional requirements).
- Reference for the requirements: the book Cloud Native Patterns by Cornelia Davis (Manning, 2019).
- Platform groups on the slide: streaming and OTT, e-commerce apps, social media apps, data deluge.

### Zero downtime

- Downtime = the period when the application is unavailable.
- Zero downtime = keep it available continuously, including during updates or patching.
- Example: a banking app stays usable while a developer deploys a new version.
- Techniques: redundant instances, load balancers, rolling deployments.
- No guarantee. It is a design objective, not a promise.

### Streaming and OTT platforms

- Examples: Netflix, Amazon Prime Video, Disney Hotstar. Millions open the app at the same time.
- Must handle: authentication, video delivery, subscriptions, recommendations, playback requests.
- Needs: high availability, low latency (videos are streamed), scalability.
- Latency = delay between request and response. Buffering is a symptom of insufficient delivery performance.

### Social media applications

- Examples: Instagram, Facebook, Twitter.
- Users continuously upload photos, post messages, send notifications, interact.
- Sudden spikes: a celebrity posts and millions react. The system must absorb the surge.
- Must store enormous content and retrieve it efficiently.

### E-commerce applications

- Functions: browsing, inventory, carts, orders, payments, shipping.
- Big sale (such as the Big Billion Day): traffic rises dramatically and continuously.
- If the payment service fails, users cannot buy although the rest works.
- Lesson: separate responsibilities so one failure does not stop everything.

### Data deluge

- Data deluge = extremely large, continuously growing data volume.
- Infographic "Every Minute of the Day (2020)": each wedge is one service's activity in one minute (messages, videos, searches, transactions).
- Consequence: scalable, efficient processing, reliable data management, without losing reliability or performance.

### General requirements (the four)

| Requirement | Point | Example |
| --- | --- | --- |
| Zero downtime | Always available, even during updates | Redundant instances, load balancer, rolling deployment. Not a guarantee |
| Shortened feedback cycles | Release often so problems and customer needs surface early | Release every few months becomes frequent releases |
| Mobile and multi-device | Back end serves web, phone, tablet, laptop | Several front ends share the same back-end APIs |
| Data-driven | Collected data guides decisions | Netflix recommends from viewing behaviour; e-commerce from purchase and viewing history (bought or viewed earlier, similar products appear) |

### Shortened feedback cycles: deploy frequency table

| Company | Deploy frequency | Per year |
| --- | --- | --- |
| Amazon | 23,000 a day | 8,395,000 |
| Google | 5,500 a day | 2,007,500 |
| Netflix | 500 a day | 182,500 |
| Facebook | 1 a day | 365 |
| Twitter | 3 a week | 156 |
| Typical enterprise | once every 9 months | about 1.3 |

- The enterprise waits 274 days between releases, with lead times of months or more and low or medium reliability and customer feedback.
- Amazon releases about 6.3 million times as often as the enterprise $(8,395,000 / 1.33)$. Hours between Amazon releases: $24 / 23000 = 0.0010$.
- Wrong unit trap: 3 per week read as 3 per day would give 1,095 instead of 156.
- Table figures are quoted from the slide, not independently checked.

### Quality attributes (non-functional requirements, eleven)

| Attribute | Meaning | Example |
| --- | --- | --- |
| Scalability | Handle increasing workload | A sale brings more users |
| Performance | Speed and efficiency | A product page that does not load quickly is not acceptable |
| Availability | Accessible when needed | Banking reachable around the clock |
| Reliability | Operates correctly over time | A placed order is processed consistently |
| Interoperability | Works with other systems | A payment API integrated with the bank |
| Testability | Ease of testing | Test an individual service |
| Usability | Ease of use | A simple checkout |
| Modifiability | Easy to change functionality | Update the recommendation logic |
| Security | Protection against unauthorised access | Authentication, encryption, authorisation |
| Portability | Easy to move between environments | A container on different hosts |
| Maintainability | Easy to improve or update | Update one small service independently |

- General requirements plus quality attributes together describe what any modern application is expected to do.

### Flipkart Big Billion Dollar Day

- Launched 6 October 2014 and opened at 8 am. Big discounts in 70+ categories, flash sales, promotional offers, a lucky draw; Nokia Lumia 525 and Samsung Galaxy Tabs sold at throw-away prices; three lakh orders in 6 hours.
- Opening time correction: 8 am is the value used. The recorded discussion is garbled at this word, and the course material says 8 am. Treat the exact hour as unverified outside the course material.
- Why this case: ordinary e-commerce traffic is fairly predictable, a major sale is not. Millions open the same product pages, check availability, add products, go to checkout, all generating huge numbers of requests.
- If not designed for it, the server, database and other resources overload.
- Services must stay consistent: catalogue, then inventory, then order, then payment.
- Large events need capacity planning, performance testing and a resilient architecture.
- Negatives: site crash under traffic; selected products vanished from carts or showed sold out after recovery; money deducted but order not executed; big complaints, reviews hidden, no refund, no cancellation.
- Question asked: from an architecture view, what could have gone wrong?

| Problem | Cause | Fix |
| --- | --- | --- |
| 1 Insufficient capacity | 10,000 concurrent requests suddenly 100,000 | Add application instances, load balancer |
| 2 Database bottleneck | Thousands buy the same product, simultaneous reads and writes, stock inconsistent (sold out still shows stock) | Transactional updates, concurrency control, inventory reservation |
| 3 Cart inconsistency | Cart only in memory of one server, server fails | Store so the user's session survives across instances |
| 4 Payment without order | Provider processes payment, order service becomes unavailable, customer sees no order. A distributed transaction problem: one business action spans services | Idempotency keys, durable event queues, compensating transactions |

```mermaid
sequenceDiagram
  participant Cu as Customer
  participant Pay as Payment provider
  participant Or as Order service
  Cu->>Pay: Pay for the cart
  Pay-->>Cu: Money deducted
  Pay->>Or: Create the order
  Or--xPay: Unavailable
  Cu->>Cu: Sees no order
```

- Safeguards:
  - Idempotency key: a repeated operation has no duplicate effect; a key sent with each payment request lets the system recognise a repeat.
  - Durable event queue: events survive a crash and are processed when the failed service returns.
  - Compensating transaction: undoes an earlier step, such as refunding a payment whose order failed.
- Worked situation: same payment requested twice, customer not charged twice.
- Lesson: scaling is not enough; reliable coordination between services and database is also needed.

```mermaid
flowchart TD
  R["Payment request with key K"] --> Q{"Key K already processed?"}
  Q -- "Yes" --> Same["Return the earlier result<br/>no second charge"]
  Q -- "No" --> Ch["Charge once and record K"]
  Ch --> Ev["Publish event to a durable queue"]
  Ev --> Ord{"Order created?"}
  Ord -- "Yes" --> OK["Done"]
  Ord -- "No, retry exhausted" --> Comp["Compensating transaction:<br/>refund the payment"]
```

- Architecture reading (an addition, not a post-mortem): crash = scalability and availability; vanished carts and sold-out items = reliability; money without order = consistency between payment and order.

### Hotstar and 25.3 million concurrent users

- Question: what did the Hotstar cloud architects do to handle 25.3 million concurrent users?
- Concurrency chart: day one peak 13.9 million (New Zealand batting); day two 16.2 million then 25.3 million (India batting), then a sharp fall. Demand is spiky and follows events, so scale up fast and down afterwards.
- First guesses (correct, part of the full answer): predict traffic and stress test with compute and scaling ready; monitor and add nodes (100 running at peak, spin up another 100, shrink when load falls; the peak was almost double); auto scaling and observability.
- The architects first understood the challenges of many concurrent users in one period. Steps: CDN (servers closer to users, less origin load, uninterrupted viewing), load balancing, auto scaling, caching, monitoring (latency, error rate, CPU utilisation, throughput), adaptive bit rate streaming (fast connection gets high resolution, others lower bit rate, less buffering).
- All prepared in advance; they are general large-scale streaming techniques.

```mermaid
flowchart LR
  V["Viewers"] --> CDN["CDN edge servers<br/>near the viewer"]
  CDN -- "Cache miss" --> LB["Load balancer"]
  LB --> A1["App instance 1"]
  LB --> A2["App instance 2"]
  LB --> AN["More instances<br/>added by auto scaling"]
  A1 --> Ca["Cache"]
  A2 --> Ca
  AN --> Ca
  Ca --> DB["Database"]
  M["Monitoring:<br/>latency, errors, CPU, throughput"] -.-> LB
```

| Flipkart problem (our summary, not course material) | Hotstar technique for the same class |
| --- | --- |
| Insufficient capacity | Auto scaling and load balancing |
| Database bottleneck | Caching |
| Traffic hitting one origin | CDN |
| Surprises found only in production | Stress testing and monitoring |

### The four shifts of the last 6 to 7 years

- Monolith to microservices: a monolith combines users, products, orders, cart, payments, notifications in one deployable unit; microservices make each a service, updated and scaled independently.
- On-premises to cloud (AWS, Azure, GCP): own infrastructure and physical servers become rented capacity, infrastructure and managed services on demand.
- VM to container deployment: a VM has its own guest OS; a container packages the app with dependencies and shares the host OS. Lighter, starts in seconds (VM may take minutes), suits microservices.
- Traditional CI/CD (one pipeline for a monolith) to cloud-native CI/CD (one pipeline per service). Rebuild only the changed service. Pipelines are taught in session 3.
- Together: architecture, infrastructure, packaging and deployment practices change.

- Evolution of the cloud-native application: Agile + DevOps + Microservices + Containers + Cloud, an overall engineering approach. Four dimensions: development process (waterfall, agile, DevOps), architecture (monolith, three-tier of presentation, business and data access layers, microservices), deployment and packaging (physical servers, VMs, containers; more flexibility each time), infrastructure (data centre, hosted, cloud). Source of the figure: Oracle's explainer on cloud native. The grid is in chapter 2.

### Chapter 1 demos

- Releases per year: Amazon $23,000 \times 365 = 8,395,000$; Twitter $3 \times 52 = 156$; enterprise $12 / 9$ = about 1.3.
- Fixed servers vs scaling (invented numbers, 100 requests per second per server, demand 200 to 1,500 over 10 seconds):
  - 4 fixed servers (capacity 400) dropped 1,100, 1,100, 800 and 100 in seconds 5 to 8 $= 3,100$ of 6,400.
  - Scaling dropped 0, with up to 15 servers at the peak (`scaled_servers` rounds up).
  - Server-seconds paid: fixed 40, scaled 64. Scaling costs more during the spike but fixed loses about half the sale traffic at the peak.
  - Numbers are made up, not from Flipkart or Hotstar.

:::tip What is examined (chapter 1)
Scenario questions describe a failure in a sale or streaming system and ask for the cause (capacity, database contention, session loss, distributed transaction) and the matching safeguard.
:::

## Chapter 2: Cloud-enabled, cloud-based and cloud-native

### The four shifts

| Shift | From | To | Key point |
| --- | --- | --- | --- |
| 1 | Monolith: users, products, orders, cart, payments, notification in one deployable unit | Microservices: each is a separate service | Update independently; scale only the service that needs capacity |
| 2 | On-premises: own infrastructure, own physical servers | Cloud (AWS, Azure, GCP): infrastructure and managed services on demand | Rent capacity instead of buying a server |
| 3 | VM with its own guest OS | Container: app plus dependencies, shares host OS | No OS of its own, so lighter. Starts in seconds, VM may take minutes. Good for packaging microservices |
| 4 | One build and deploy pipeline | Independent pipeline per service (order, payment, notification) | Rebuild only the changed service |

- Overall: cloud-native changes architecture, infrastructure, packaging and deployment practices.

### Evolution of cloud-native applications

| Era | Development process | Architecture | Deployment and packaging | Infrastructure |
| --- | --- | --- | --- | --- |
| About 1980 to 1990 | Waterfall | Monolithic | Physical server | Data centre |
| About 2000 | Agile | N-tier | Virtual servers | Hosted |
| About 2010 | DevOps | Microservices | Containers | Cloud |

- Waterfall: sequential stages (requirements, design, implementation, testing).
- Agile: short iterations, two or three week sprints, continuous feedback.
- DevOps: connects development and operations, automates the whole process.
- N-tier example: presentation, business and data access layers.
- Microservices: business capabilities divided into independently deployable services.
- Cloud-native = agile + DevOps + microservices + containers + cloud, an overall engineering approach.

### Three cloud application models

- **Cloud-enabled**: existing legacy application that uses some cloud capabilities.
  - Bank example: banking apps are generally legacy; the mainframe app calls cloud-hosted services through APIs. Bank teller UI and Account API are cloud-native; the mainframe module with balances is not, and is reached only through the Account API.
  - On-premises organisation example: stores images in S3 or sends notifications through a cloud service.
  - Rule: if only some parts use cloud services and the main app still runs on its own infrastructure, it is cloud-enabled.
  - Slide: built traditionally as a monolith, depends on local resources and hardware, cannot exploit scalability because the architecture stays monolithic (mainframe applications).
- **Cloud-based**: the same app moved to cloud infrastructure with no redesign (on-premises to EC2 or Azure); the internal architecture does not change.
  - Benefits: no worry about managing resources, servers or backup; scale up and down, auto scaling; high availability such as 99.99 per cent; pay for what is used. Slide: no redesign, zero downtime.
  - Correction: zero downtime and 99.99 per cent are targets the cloud makes easier, not guarantees. It is still monolithic, so scaling depends on design.
- **Cloud-native**: redesigned as services (product, payment, user, order, cart, notification), each developed, deployed and scaled independently.
  - Scaling example: more product traffic than user traffic, so scale only the product service.
  - Typical technologies: containers and an orchestrator (session 3).
  - Definition: designing and operating software to take advantage of cloud computing, hosted in the cloud and using all its capabilities, not only hosted there.
- Order of evolution: cloud-enabled, then cloud-based, now cloud-native.
- One-liners: enabled uses some cloud services, based runs fully on cloud infrastructure, native is designed for all cloud capabilities.

```mermaid
flowchart TD
  Q1["Does the core application still run on your own servers or a mainframe?"]
  Q1 -->|"yes, only a few features call cloud APIs"| E["Cloud-enabled"]
  Q1 -->|"no, it runs on cloud infrastructure"| Q2["Redesigned into independent services<br/>packaged as containers?"]
  Q2 -->|"no, same monolith moved to EC2 or Azure"| B["Cloud-based"]
  Q2 -->|"yes, services, containers, CI/CD"| N["Cloud-native"]
  E -->|"lift and shift"| B
  B -->|"redesign for the cloud"| N
```

### What cloud-native means

- Built and operated to use cloud capabilities: scalability, elasticity, resilience, automated deployment. Architected to run in cloud environments.
- Uses continuous integration, a containerised approach, orchestrators and container engines.
- Definitions on the slide: Red Hat, small independent loosely coupled services; VMware, exploits the cloud delivery model; IBM, less about where it resides and more about how it is built and deployed.
- Summary: cloud-native is born in the cloud. Cloud is where we compute, cloud-native is how.
- Cloud-native apps: architected for a public cloud (AWS, GCP, Azure), built with cloud technologies, accessible and scalable, let developers deliver new services continuously, more quickly and easily.

### Technologies pyramid (base to top)

- Cloud services at the bottom: infrastructure with compute and storage (Azure, AWS, Google Cloud).
- Containers: app packaged with dependencies.
- Microservices: architecture and code in smaller capabilities.
- DevOps at the top: development, test and release automation through CI/CD.
- Relationship: develop independently, package as a container, run on cloud infrastructure, deploy by automated pipeline.

### Cloud-native compared with cloud-based

- Design:
  - Cloud-native explicitly considers failure (many services, networking, databases, infrastructure components, any can fail).
  - Resilient design: retries, circuit breakers, timeouts, redundant instances.
  - Circuit breaker stops repeated requests to a failing service, avoiding cascading failures.
  - Cloud-based was designed for availability.
- Implementation:
  - Cloud-native: containers and automated pipelines make deployment faster and more consistent; build an image and deploy; dependencies are not installed by hand.
  - Cloud-based: migrated without redesign, so still needs configuration, software set-up or hardware provisioning, which is slower.
- Pricing:
  - Cloud-native: consumption-based (serverless charges by requests and resources used). Not always cheaper: container clusters and microservices have operational cost.
  - Cloud-based: pay as you go.
  - No approach is always cheaper; differences lie in architecture, deployment automation, flexibility, utilisation.
  - Correction: the slide says cloud-based costs more because the team owns the whole stack (compute such as EC2, storage, monitoring and logging). Read with the above: cost depends on how it is built and used, so measure.
- Focus areas slide: design (think about failure, reliability), implementation (container images), pricing (consumption-based).

### Examples of cloud-native applications

| Company | Points |
| --- | --- |
| Netflix | Delivers video to many users. Separate authentication, recommendations, playback, billing. If recommendations fail, users keep watching: fault isolation. Went cloud-native in 2016 and shifted to microservices |
| Uber | Rider, driver, location tracking, trip matching, pricing, payments as separate services. Prometheus collects and analyses metrics. Pricing can change without touching others. Over 4,000 independent microservices |
| Airbnb | Reservations, payments, listings separated as it grew so teams develop and deploy independently. Operates in 65,000 cities and, as of 2017, deploys 3,500 microservices per week (slide figures) |

- What they show: microservices let large organisations develop, scale and deploy independently.

### CNCF

- Cloud Native Computing Foundation, part of the Linux Foundation, vendor neutral (not controlled by one cloud provider), an ecosystem across platforms.
- 24 graduated projects (stable in production):

| Project | What it does |
| --- | --- |
| Kubernetes | Orchestrates containerised applications |
| Prometheus | Collects metrics |
| Helm | Manages and packages Kubernetes applications |
| Envoy | High-performance proxy, used in a service mesh |
| Argo CD | GitOps-based continuous delivery |

- Incubating (slide says 37):

| Project | What it does |
| --- | --- |
| gRPC | Service communication, alternative to REST |
| Thanos | Long-term storage and querying for Prometheus |
| OpenTelemetry | Standard for traces, metrics, logs |

- Summary: an ecosystem of tools to build and operate cloud-native systems. Next: application architecture, how the components are organised.

### Chapter 2 demos

- Classifier with three yes/no questions (on-premises, redesigned, containers): on-prem mainframe calling an account API gives cloud-enabled; in-house web app moved to EC2 gives cloud-based; microservices in containers on the cloud gives cloud-native. The check order mirrors the evolution. Real apps sit on a spectrum.
- Circuit breaker (threshold 3, cooldown 4, 10 ticks, recommendations always failing):
  - Playback streams on every tick (fault isolation).
  - Ticks 1 to 3 reach the failing service; breaker opens after the third failure.
  - Ticks 4 to 6 rejected without sending; tick 7 retries after cooldown, fails three more times, opens again.
  - 6 of 10 requests reached the failing service (10 of 10 without the breaker).
  - Longer cooldown means fewer requests reach it, but recovery is noticed later.
  - `RuntimeError` (request not sent) is caught apart from `ConnectionError` (request failed).
  - The retry-after-cooldown design is the common one, not necessarily the exact algorithm taught.

## Chapter 3: Monolithic and microservices architecture

### Case study: Flipkart's big billion sale

- Launched 6 October and opened at 8 am; 70+ categories, flash sales, promotional offers.
- Why take this case: ordinary e-commerce load is predictable, a major sale is not. Millions open the same product pages, check availability, add products, go to checkout.
- Overloaded server, database and resources if not designed for it.
- Flow of consistency: catalogue, then inventory, then order, then payment.
- Large events need capacity planning, performance testing and resilient architecture.
- Symptoms: crash, products vanished from carts, sold out even after recovery, money deducted without order, complaints.
- Problems and fixes are the four in chapter 1: capacity (10,000 to 100,000, instances and load balancer), database (transactional updates, concurrency control, inventory reservation), cart (preserve sessions across instances), payment and order (idempotency keys, durable event queues, compensating transactions; same payment twice, not charged twice).
- Lesson: scaling is not enough; reliable coordination between services and databases is also needed.

### Case study: Hotstar and 25 million concurrent users

- Reader question: what did Hotstar do so it did not end up like Flipkart?
- Predict and prepare: predicted traffic, stress tested, had compute and scaling ready (peak season, high streaming demand).
- Scale on load: watch the workload and add nodes in parallel; if load roughly doubles, a 100-node cluster may add another 100 at peak, then shrink.
- Auto scaling and observability were named; the full list is the six techniques: CDN, load balancing, auto scaling, caching, monitoring, adaptive bit rate streaming (same meanings as chapter 1).
- Anticipated and implemented before the event; general large-scale streaming techniques that together handled 25 million users.

### Monolithic architecture

- Application architecture = how the parts are organised, communicate and work together.
- A monolith is packaged and deployed as one unit. May have modules but is one deployable application.
- Modules call each other directly; easy to deploy; a change to one module means rebuild and redeploy everything.
- Used first because easy to develop and test; hurts when very large and tightly coupled.
- Layers figure: user interface, business layer, data interface over one database (one unit, one data store).
- "Monolith" means composed all in one piece; typically complex applications with several tightly coupled functions. If all functionality must be deployed together, it is a monolith.

### Food delivery as a monolith

- Swiggy and Zomato as the example. Functions: customer management, restaurant management, menu browsing, order placement, payment processing, delivery tracking; also login, registration, restaurant searching, food ordering, notifications.
- Order workflow: check menu, create order, process payment, update delivery.
- Logically different, but one deployment. A bug fix means rebuild, test, deploy the whole app. Well-organised modules still share a deployment boundary.
- Hexagon figure: couriers, consumers and restaurants reach it through a REST API and web UI; order, restaurant and delivery management, notification, billing, payments are modules in one app; MySQL adapter; adapters to Twilio (messaging), AWS SES (email), Stripe (payments).

### Limitations of a monolith

| Limit | Point | Example |
| --- | --- | --- |
| 1 Technology barrier | New technology means a different runtime and environment, tightly integrated. Slide: adopting new technology means rewriting the application. Microservices allow a stack per service | Java app, later Python for machine learning |
| 2 Scalability | Whole application scales, including modules that did not need it; redeploy everything for a search change, wasting resources | Search gets far more traffic than registration |
| 3 Complexity (size) | Thousands of classes, functions, dependencies; effects of a change hard to see; may become unmanageable | Grows unmanageable |
| 4 Difficult maintenance | New developer learns a large part, not only own modules; shared code changes hit unrelated features | Maintenance-project problem |

- Shopping cart use case, four scenarios: agility (any change rebuilds all, version management), hybrid technologies (C#, Java, Python skills forced into one), fault tolerance (a broken cart amount debit means rebuild, retest, redeploy all), scalability (cannot scale selectively; whole new instances for each new feature).

### What microservices are

- Four properties: autonomous (controls its own implementation and operation), loosely coupled (well-defined interfaces, minimal dependencies), independently deployable (release without the whole application), organised around a business domain.
- Single responsibility principle (the S in SOLID): gather what changes for the same reasons, separate what changes for different reasons. Restaurant rules and payment rules change for different business reasons, so separate services.
- In short: an independently manageable business capability.
- Hexagon figure: services 1 to N around a business domain; number grows with the domain.

### Why microservices are needed

- Independent scaling (scale restaurant search alone), faster releases (new recommendation algorithm without touching the rest), fault isolation (recommendation fails, others continue).
- Costs: network communication, data consistency challenges, extra infrastructure, operational complexity.
- If you need independent development and scaling, the benefit outweighs distributed-system complexity.

### Example architecture

- Service decomposition into back-end services, each reached through APIs.
- Client calls the API gateway (common entry point), which routes to the right service. Five services in the figure.
- Services talk through APIs or asynchronous messaging; each may have its own database or data model.
- Benefit: capabilities managed independently.

### The market for cloud microservices

- Reasons for adoption: faster feature releases, support for changing traffic, fewer dependencies between teams.
- Cloud makes provisioning easier. Microservices do not require the cloud (can run on-premises); a monolith can run in the cloud.
- Mordor Intelligence projection: USD 1.33 billion (2023) to USD 3.72 billion (2028), CAGR 22.88 percent; Asia Pacific fastest growing, North America largest; players IBM, Microsoft, AWS, Tata Consultancy Services, Salesforce. Source's projections, not verified.

### Food delivery as microservices and API-first design

- Services: customer, restaurant, kitchen, order, payment (figure adds delivery, accounting, notification). The order service talks to accounting, the restaurant service to notification.
- API-first design: define the interface before or alongside the internals. Order service: `GET /orders/123` gets order 123, `POST /orders` creates an order. Contracts differ per service.
- `POST /orders` carries user ID, restaurant ID, item and quantity; returns JSON with an order ID and a status such as confirmed.
- The mobile app needs only the contract (endpoints and methods GET, POST, PUT), not how the order is processed or stored.
- Benefits: other teams build against contracts without internals, less integration ambiguity, independent development, different languages per service, front end and back end in parallel, one API serves mobile, web or any client; clear contract supports loose coupling.
- A service's data is private to it; each has its own database.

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

### CI/CD pipeline: monolith versus microservices

- CI = continuous integration (changes built and tested automatically); CD = continuous delivery (changes prepared and released).
- Monolith: one build and release pipeline; one critical bug delays the whole release. If only payment code changes, the whole app is still built and deployed. Teams A to D merge into one release candidate.
- Microservices: pipeline per service (payment, order, delivery), own build, test, deploy; a bug in payment is fixed and only that service redeployed; one failure blocks only its lane. Price: more pipelines to manage; release velocity and deployment independence improve, operational complexity increases.
- Advantages: higher deployment frequency, smaller release scope, easier failure isolation.
- Correction: pipeline per service belongs to microservices; a monolith has a single build pipeline (not the other way round).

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


### Recent shift back towards a monolith

- Deck: Amazon Prime Video streaming moved from microservices plus serverless to a monolith; cost and scalability improved vastly; all components in one process on EC2 and ECS; claims 90 percent reduction in operational costs.
- Challenges the assumption that microservices are always better. The workload was a video monitoring (processing) system. Not a claim that all of Prime Video became monolithic.
- Why microservices cost: with services that receive, analyse, check and store video and exchange large data, you pay for network communication and data transfer including serialisation, extra infrastructure, higher latency, harder monitoring and debugging, operational complexity.
- Change: components combined in one process; they exchange information in memory instead of remote calls, so overhead falls.
- When to use which: monolith for a small or moderate app, simple deployment, small teams (simpler, faster, cheaper, less distributed overhead); microservices for a large complex system with independent domains, autonomous teams, independent releases, different scaling per service (flexibility, but distributed complexity and cost).
- Not verified against the original source. Lesson: microservices are a choice with costs, not a rule.

- Decision rule: pick a monolith for a small or moderate app, a small team and simple deployment; pick microservices for a large system with independent domains, autonomous teams and different scaling per service. The longer decision guide is in session 3.

### Chapter 3 demos (Python 3.12, standard library)

| Mode | Monolith | Microservices |
| --- | --- | --- |
| ok | Order confirmed, search works | Order confirmed, delivery up |
| slow payment (0.3 s) | Order waits 0.3 s, cannot give up | Order service times out at 0.1 s, saves order as pending (TimeoutError) |
| payment down | Whole process dies, search also fails ("process is down: nothing works") | Order saved as pending (URLError), delivery still up |

- Cost of distribution: a network call can time out or fail. A pending order with unknown payment is what idempotency keys and compensating transactions solve (not implemented in the demo).
- `self.alive` stands for the one process; `call` turns any network failure into a 503 result; `pay.shutdown()` simulates a payment service that is down. Timings rounded to 0.1 s, identical across two runs.

## Chapter 4: Serverless computing and the questions

### Monolithic hell and the same system as microservices

- Monolithic hell = operational difficulty when a large application is tightly coupled: several teams, one code base, one shared build, one failing test can block everyone's release.
- As microservices, each service has its own pipeline and a team deploys its own service without redeploying others. The FTGO detail and the stages of a pipeline are in the [session 3 cheatsheet](/docs/bits/api-driven-cloud-architecture/session-3/cheatsheet).

### Challenging the assumption: shift back towards a monolith

- Assumption challenged: microservices are always better.
- Video monitoring workload at Amazon Prime Video: from microservices (a distributed design) to a consolidated architecture; 90 percent reduction in operational cost (figure as stated in the class, not rechecked; based on a public engineering write-up).
- Why microservices cost: data between services over the network, communication overhead, serialisation, infrastructure, operational complexity.
- Change: processing components in a single process, hosted on ECS (Elastic Container Service). Removed unnecessary distributed communication; components exchange information directly, so data transfer drops.
- Gist: choose architecture from requirements; sometimes a monolith is simpler, faster and cheaper.

### Serverless computing

- Definition: run application code without directly managing servers. Servers still exist; the provider handles provisioning, scaling and the rest.
- From a VM to a function: instead of a VM processing images, a function runs automatically on a scenario such as a new image upload. That is function as a service (FaaS).
- Slide definition: deployment paradigm that runs on demand, consuming only the resources needed; build and run without managing infrastructure; focus on the core product. AWS Lambda, Google Cloud Functions (GCF), Azure Functions are FaaS. Example: thumbnail or medium image made on upload.
- S3 trigger figure: input source (S3 bucket), trigger, Lambda, output (resized image in another bucket).

### Serverless in everyday terms

- Instead of buying a server to run some Python code, upload the function to AWS Lambda; AWS runs it whenever needed.
- General picture: a user or application makes a request or generates an event; it goes to the provider, which triggers the function; some data is stored.
- Online form: a customer submits a form, a Lambda function validates the data and saves it to the database. The developer writes only business logic; AWS handles infrastructure.
- Thumbnails: traditional deployment has a server running all day checking for uploads, consuming resources even when nobody uploads. Serverless: the upload is an event that triggers a function which makes the thumbnail or medium image, stores it and completes. Nothing runs between uploads.
- Name: the developer uploads individual functions, each executes in response to an event.
- Gains: reduced infrastructure management, automatic scaling, usage-based pricing. Most serverless apps are event-driven (execution begins when an event occurs).

### The serverless workflow

- Input source = a user or client. Build from managed services instead of maintaining an application server.
- Request path: client request, HTTP gateway, routes to function (Lambda), function queries database, returns response.
- Developer focuses on application logic; provider manages infrastructure. Developers can use Azure Functions, Google Cloud Functions or AWS Lambda; Lambda is the example.
- Lambda flow figure: 1 your code, 2 event sources (S3, API Gateway, DynamoDB, SNS, Kinesis, CloudFront, SES, CloudTrail, mobile app), 3 Lambda, 4 copies run in parallel, 5 pay only for what ran.
- Focus figure: layers from business logic, API, messaging and orchestration, storage and databases, compute, down to physical infrastructure. Serverless hands the lower layers to the provider.

### The AWS Lambda example

- User uploads a document, it lands in an S3 bucket, the upload event triggers Lambda, Lambda processes it and stores metadata in a database (maybe DynamoDB). No running VM to maintain. This is the basic serverless architecture.
- Serverless is more than compute: it also needs a data store and a gateway. The service-by-service tour and the five steps of Lambda are in [Serverless and Lambda](/docs/bits/api-driven-cloud-architecture/session-3/serverless-and-lambda).

### The serverless stack

- Three core components: compute (Lambda, Fargate), database service (DynamoDB, S3, Aurora Serverless), gateway service (API gateway).
- Call chain: client, API gateway, Lambda, database, and back (Lambda retrieves the profile and returns it through the gateway). Lambda = business logic, database = storage, gateway = routing.
- Examples: Lambda calculates an order's total price; the database holds customer names, order details, payment status (DynamoDB is NoSQL, RDS is managed relational, serverless configurations exist for some relational workloads); `GET /product` goes to the product service, `GET /order/1234` fetches order 1234. The client may be a web or mobile app.
- Slide: Lambda integrates with many AWS services (API Gateway, DynamoDB, RDS form the basis) and supports many languages and runtimes.

```mermaid
flowchart LR
  C[Client] --> G["API gateway<br/>routing"]
  G --> L["Lambda<br/>business logic"]
  L --> D[("Database<br/>storage")]
  D --> L
  L --> G
  G --> C
```

### Is the function a feature, or a replacement for a microservice?

- Inside the function: any code, such as sending an e-mail or resizing an image.
- Deploy: write in Java, Python or another language and deploy to Lambda.
- Triggers: an HTTP request, a file upload, a queue message. Lambda runs the function and processes the event.

### Can a function be stateful?

- Lambda is stateless by default: each request is processed independently.
- State lives in external storage (S3, RDS, DynamoDB), shared across invocations. Example: one request stores an order, another retrieves it.
- Correction: a warm container may be reused, so in-memory values can survive. Never rely on it; treat each invocation as fresh.

### Function as a service, recap

- You write a function; a trigger event occurs; Lambda receives it; the environment runs the function; the result returns.
- A simple worked example is covered in a separate webinar session; the chapter demo shows the idea.

### If cloud-based is a monolith on cloud, why is there hardware effort?

- Infrastructure (hardware) is managed by the provider in both cases.
- Cloud-native: provider takes care of everything. Cloud-based: you deploy your application code (a monolith) and the provider manages hardware.
- Auto scaling exists for cloud-based, but depends on architecture. A monolith can be cloud-based; microservices can be too. Effort depends on application design.

### Course administration

- Slides for session 1 are uploaded; session 2 slides and a handout follow.

### What kind of questions come in the exam?

- Situation (scenario) based: given a scenario, answer from it. Example: identify monolithic vs microservice and which performs better. The same course for other AI and ML batches is also scenario based.
- No numericals in this course. Small code snippets may appear, perhaps in a coming session.
- Configuration files or Python to debug? This is the very initial part. Later the course covers NLP-based APIs, then machine learning APIs: RAG chatbots, computer vision and speech APIs. These first sessions are the basics.
- Overlap with an earlier course: initial content is the basics, so some portions are similar; going forward the course is on machine-learning-based APIs. Exam pattern stays scenario-based.

:::tip What is examined (chapter 4)
Scenario questions, for example identify a monolith or microservice design and say which performs better. No numericals; a few small code snippets may appear later.
:::

### Drawbacks of serverless

- Long-running work: not the best scenario, no control over the environment; Lambda has execution time limits and a managed runtime. A computation that runs continuously for many hours does not suit one invocation; use containers or VMs.
- Vendor lock-in: dependence on one provider. With Lambda, API Gateway, DynamoDB and AWS IAM (identity and access management), moving to Azure may need changes to code, configuration and infrastructure, raising migration cost and effort.
- Cold start: Lambda must initialise a new execution environment before running the function (initialise environment, load code and runtime, then execute). Warm start reuses the environment, then executes. The extra time is added latency. Lambda keeps containers alive for a while (slide: 30 to 45 minutes).
- Warning: keep-alive time is not a guarantee; reuse depends on how AWS manages environments. Design as if any call may be cold.

```mermaid
flowchart LR
  R["Request arrives"] --> Q{"Warm environment<br/>available?"}
  Q -->|"yes: warm start"| X["Execute function"]
  Q -->|"no: cold start"| I["Initialise environment"]
  I --> C["Load code and runtime"]
  C --> X
```

### MCQs on serverless

| Question | Answer |
| --- | --- |
| Main advantage of serverless | A: reduced manual server management |
| NOT a component of the AWS serverless stack | C: virtual machine service |
| Main role of Lambda | B: the compute service (the gateway handles HTTP) |
| A drawback of serverless | B: vendor lock-in (scaling is automatic, little configuration) |
| What happens in a cold start | B: a new container is created because no warm one exists |

### Chapter 4 demo (toy dispatcher)

| Setting | Cold | Warm | local_counter | Result |
| --- | --- | --- | --- | --- |
| keep_warm = False | 4 (c1 to c4) | 0 | 1 in every container | fetch of `o1` still 200 from the external store |
| keep_warm = True | 1 | 3 | climbs to 4 in c1 | memory looks like it works until a cold start |

- Order `o9` returns 404 in both: the store has no such order; the function did not fail.
- `DATABASE` is module level on purpose, it plays DynamoDB or S3. `local_counter` is the in-container state you must not rely on.

## Formulas and numbers to remember


```text
releases per year = releases per day x 365
servers needed    = ceil(requests per second / capacity per server)
uptime            = hours running / total hours
```

In words: convert every deployment rate to one unit before comparing, round server counts up, and read uptime as the share of time the service works.

Worked example: Amazon 23,000 per day gives $23,000 \times 365 = 8,395,000$ a year. An enterprise releasing once every 9 months gives $12 / 9$ = about 1.3 a year, which is 274 days between releases. At 100 requests per second per server, 1,500 requests need 15 servers. A VM up 98 of 100 hours has 98 percent uptime.

| Item | Number |
| --- | --- |
| General requirements, quality attributes | 4 and 11 |
| Fixed fleet demo | 3,100 of 6,400 dropped; scaling 0 |
| Server-seconds paid | Fixed 40, scaled 64 |
| Circuit breaker demo | 6 of 10 reached the failing service |
| Hotstar peaks | 13.9, 16.2, 25.3 million concurrent; 100 nodes plus another 100 |
| Flipkart | 6 October 2014, opened 8 am, 70+ categories, three lakh orders in 6 hours, 10,000 to 100,000 requests |
| Prime Video | 90 percent cost cut (deck figure, not verified) |
| Lambda keep-alive | 30 to 45 minutes on the slide, not guaranteed |
| CNCF | 24 graduated, 37 incubating (slide) |
| Serverless demo | No reuse 4 cold; reuse 1 cold, 3 warm |
| Market (projection) | USD 1.33 billion (2023) to USD 3.72 billion (2028), CAGR 22.88 percent |
| Uber, Airbnb, Netflix | 4,000 microservices; 3,500 deploys a week in 65,000 cities (2017); cloud-native in 2016 |
| Exam | Scenario based, no numericals |

Session 3 numbers (uptime, CI workflow steps, GitOps demo, Kubernetes example, Lambda five steps) are in the [session 3 cheatsheet](/docs/bits/api-driven-cloud-architecture/session-3/cheatsheet).

## Flows and diagrams

### Evolution, pyramid and request path in words

- Evolution: waterfall, monolith, physical server, data centre (about 1980 to 1990); agile, N-tier, virtual servers, hosted (about 2000); DevOps, microservices, containers, cloud (about 2010).
- Pyramid, base to top: cloud services, containers, microservices, DevOps with CI/CD.
- Request path: client, API gateway, order or payment service, each with its own database.

### Circuit breaker

```mermaid
flowchart LR
  C["Closed<br/>calls pass"] -- "3 failures" --> O["Open<br/>calls rejected"]
  O -- "cooldown over" --> T["Try the service again"]
  T -- "success" --> C
  T -- "failure" --> O
```

## Compare and choose


### Three cloud application models

| Aspect | Cloud-enabled | Cloud-based | Cloud-native |
| --- | --- | --- | --- |
| Architecture | Generally legacy | Generally monolithic, only running on the cloud | Generally microservices |
| Scalability | Limited | Limited, depends on design | Flexible |
| Deployment | Traditional or hybrid | Cloud deployment | Automated, CI/CD, containerised |
| Example | Bank mainframe calling a cloud API | Web shop moved to EC2 | Product, payment, order services in containers |

### Cloud-native against cloud-based

| Area | Cloud-native | Cloud-based |
| --- | --- | --- |
| Design | Plans for failure | Designed for availability |
| Implementation | Container image, automated pipeline | Migrated, still needs set-up |
| Pricing | Consumption-based, with operational cost | Pay as you go |

### Monolith against microservices

| | Monolith | Microservices |
| --- | --- | --- |
| Deployable | One unit | Each service on its own |
| Scaling | Whole application | Only the busy service |
| Technology | One stack | Different stack per service |
| Pipeline | One shared | One per service |
| Failure | One bug can block or crash all | Fault isolation |
| Best for | Small or moderate app, small team, simple deployment | Large system, independent domains, autonomous teams |
| Cost | Simple at first, hard when large | Network, consistency, infrastructure, operations |

### Serverless against a server you run

| | Server running all day | Serverless function |
| --- | --- | --- |
| Idle time | Consumes resources with no uploads | Nothing runs between events |
| Scaling | You manage it | Provider scales, copies run in parallel |
| Long jobs | Fine | Poor fit, no control over environment |

For DevOps, GitOps, VM against container and delivery against deployment, see the [session 3 cheatsheet](/docs/bits/api-driven-cloud-architecture/session-3/cheatsheet).

## Traps and common mistakes

- Zero downtime is a guarantee → it is a design objective; plan for failure.
- Latency equals throughput → latency is the delay of one request; more servers do not fix a slow path alone.
- Everything in one failure domain → separate responsibilities so payment failing does not stop browsing.
- Listing quality attributes as features → they are non-functional and must be designed in.
- Quoting a Flipkart opening time other than 8 am → the course material says 8 am; treat it as unverified outside the course.
- Calling a moved monolith cloud-native → check services, containers and pipelines.
- Cloud-enabled equals cloud-based → enabled calls a few cloud services; based runs the whole app on the cloud.
- Cloud-native is always cheaper → compare for your workload.
- Ignoring failure in design → add timeouts, retries, circuit breakers, redundancy.
- Scaling out fixes any big-event failure → also fix stock updates, cart storage, payment-order coordination.
- Microservices only in the cloud → either architecture runs in either place.
- A well-organised monolith is independent modules → still one deployment boundary.
- Splitting without agreed interfaces → define API contracts first.
- Ignoring the cost of distribution → plan timeouts, retries, consistency.
- Pipeline per service belongs to the monolith → it belongs to microservices; a monolith has one pipeline.
- Microservices always better → the video monitoring case saved 90 percent after consolidating.
- "Serverless means no servers" → the provider manages them.
- Serverless is just Lambda → it also needs a data store and a gateway, and more services.
- State inside the function → vanishes at a cold start; use DynamoDB, S3, RDS.
- Serverless for long-running work → pick another model.
- Ignoring lock-in and cold starts → plan for both; keep-alive time is not a guarantee.
- DevOps, GitOps and container traps are in the [session 3 cheatsheet](/docs/bits/api-driven-cloud-architecture/session-3/cheatsheet).

## Likely questions

<details>
<summary><strong>Q1.</strong> Name the four general requirements of a modern application.</summary>

Zero downtime, shortened feedback cycles, mobile and multi-device support, data-driven.

</details>

<details>
<summary><strong>Q2.</strong> Name the four shifts behind cloud-native.</summary>

Monolith to microservices, on-premises to cloud, VMs to containers, traditional CI/CD to cloud-native CI/CD.

</details>

<details>
<summary><strong>Q3.</strong> A bank mainframe calls a cloud account API. Which model?</summary>

Cloud-enabled: a legacy core using some cloud services through APIs.

</details>

<details>
<summary><strong>Q4.</strong> Give the four limits of a monolith.</summary>

Technology barrier, scalability, complexity, difficult maintenance.

</details>

<details>
<summary><strong>Q5.</strong> A customer paid but no order exists. Which safeguards help?</summary>

Idempotency keys, durable event queues, compensating transactions.

</details>

<details>
<summary><strong>Q6.</strong> Why did a video monitoring workload move back to one process?</summary>

No network data between services, so less overhead, serialisation and infrastructure cost. The 90 percent cut is a deck figure, not verified. Choose from requirements.

</details>

<details>
<summary><strong>Q7.</strong> How can a stateless Lambda store an order and fetch it later?</summary>

Write to external storage (DynamoDB, S3, RDS) and read it back in a later invocation.

</details>

<details>
<summary><strong>Q8.</strong> What is a cold start, and what are the other serverless drawbacks?</summary>

A new container is created when no warm one exists, adding latency. Others: vendor lock-in and poor fit for long-running work.

</details>

<details>
<summary><strong>Q9.</strong> Why does a payment crash stop search in the monolith demo but not in microservices?</summary>

The monolith shares one process. Microservices are separate servers, and the order service saves a pending order.

</details>

<details>
<summary><strong>Q10.</strong> How is the exam set?</summary>

Scenario based, for example monolith or microservices and which performs better. No numericals; small code snippets possible later.

</details>

<details>
<summary><strong>Q11.</strong> The same payment request arrives twice. How is the customer protected?</summary>

An idempotency key sent with the request lets the system recognise the repeat and return the earlier result, so there is no second charge. If the order then fails, a compensating transaction refunds the payment.

</details>

<details>
<summary><strong>Q12.</strong> Which techniques let Hotstar serve 25.3 million concurrent users?</summary>

CDN, load balancing, auto scaling, caching, monitoring and adaptive bit rate streaming, prepared in advance after predicting traffic and stress testing.

</details>

<details>
<summary><strong>Q13.</strong> Why does a monolith pipeline block a release when only one team made a mistake?</summary>

One code base, one build and one pipeline: a single failing test stops the shared release. With a pipeline per service only the failing service is held back.

</details>

<details>
<summary><strong>Q14.</strong> Is serverless a good fit for a six-hour nightly job?</summary>

Probably not: no control over the environment suits it badly. A container or VM fits better.

</details>

<details>
<summary><strong>Q15.</strong> Under what conditions is a monolith the better choice?</summary>

A small or moderate application, simple deployment needs and small teams: simpler, faster, cheaper, with less distributed-system overhead.

</details>

## Code patterns

Circuit breaker:

```python
class CircuitBreaker:
    def __init__(self, threshold, cooldown):
        self.threshold = threshold
        self.cooldown = cooldown
        self.failures = 0
        self.opened_at = None

    def call(self, func, tick):
        if self.opened_at is not None:
            if tick - self.opened_at < self.cooldown:
                raise RuntimeError("circuit open")
            self.opened_at = None
            self.failures = 0
        try:
            result = func()
            self.failures = 0
            return result
        except ConnectionError:
            self.failures += 1
            if self.failures >= self.threshold:
                self.opened_at = tick
            raise
```

Lambda-style handler with external state:

```python
DATABASE = {}

def handler(event, context):
    context.local_counter += 1
    order_id = event["order_id"]
    if event["action"] == "store":
        DATABASE[order_id] = event["item"]
        return {"status": 200, "body": "stored " + order_id}
    item = DATABASE.get(order_id)
    code = 200 if item else 404
    return {"status": code, "body": item}
```

## Read more

- [Modern application requirements](/docs/bits/api-driven-cloud-architecture/session-2/modern-application-requirements): general requirements, quality attributes, Flipkart and Hotstar slides.
- [Cloud-enabled, cloud-based and cloud-native](/docs/bits/api-driven-cloud-architecture/session-2/cloud-enabled-based-and-native): four shifts, three models, pyramid, CNCF.
- [Monolith and microservices](/docs/bits/api-driven-cloud-architecture/session-2/monolith-and-microservices): sale failures, Hotstar techniques, monolith limits, microservice properties, pipelines.
- [Serverless computing](/docs/bits/api-driven-cloud-architecture/session-2/serverless-computing): FaaS, Lambda, stack, state, cold start, exam style.
- [Session 3 cheatsheet](/docs/bits/api-driven-cloud-architecture/session-3/cheatsheet): DevOps, CI/CD, GitOps, containers, Docker, Kubernetes, FTGO pipelines, AWS serverless services and the five steps of Lambda.
