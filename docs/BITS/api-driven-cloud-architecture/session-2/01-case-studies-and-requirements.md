---
id: bits-api-s2-requirements
title: "Modern application requirements"
sidebar_label: "1 · Modern requirements"
sidebar_position: 1
slug: /bits/api-driven-cloud-architecture/session-2/modern-application-requirements
description: "What modern applications such as streaming, social media and e-commerce platforms must deliver: zero downtime, short feedback cycles, multi-device support, data-driven design and the quality attributes."
tags: [bits, api]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Streaming, social media and e-commerce platforms share four general requirements and eleven quality attributes, and meeting them at the scale of millions of users is why cloud-native architecture exists.

:::tip Before you start
- You should know what an API is and how clients call servers: see [API basics](/docs/bits/api-driven-cloud-architecture/session-1/api-basics).
- Reading time: about 15 minutes. The demos run offline in under a second.
- After this chapter you can name the four general requirements and eleven quality attributes of a modern application, say what each means with an example, and explain what went wrong architecturally when a sale site crashed under load.
:::

## In brief

- **Session 2 plan**: modern application requirements, cloud-native evolution, cloud-enabled versus cloud-based versus cloud-native, microservices, serverless, DevOps and GitOps, containers and Kubernetes.
- **Platforms**: streaming and OTT (over-the-top) services, social media apps and e-commerce apps all serve millions of users at once.
- **Two groups of requirements**: general requirements (zero downtime, shortened feedback cycles, multi-device support, data-driven) and quality attributes (also called non-functional requirements).
- **Everyday example**: during a big sale, if the payment service fails, users cannot complete purchases even though the rest of the site works. Separating responsibilities limits such damage.
- **Why it matters**: these needs push teams away from one big application towards small services running on the cloud.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Downtime | The period when an application is unavailable | A bank app that is offline while a new version is deployed |
| Latency | The delay between a request and its response | Video buffering is a symptom of poor delivery performance |
| Rolling deployment | Updating instances a few at a time so the service stays up | Replacing 1 of 4 servers, then the next |
| Feedback cycle | The time between building something and learning how it behaves | Releasing weekly instead of every few months |
| Non-functional requirement | A quality the system must have, not a feature | Scalability, security |
| Interoperability | Ability to work with other systems | A payment API that talks to a bank |
| Data deluge | An extremely large and continuously growing volume of data | Messages, videos and searches created every minute |
| OTT | Streaming delivered over the internet | Netflix, Amazon Prime Video, Disney Hotstar |

## Welcome and the plan for session 2

- **Recap of session 1**: the first session covered the basics of APIs and the cloud.
- **This session** goes through why particular technologies are used.
- **Agenda in order**:
  - Modern application requirements, with use cases of Netflix, Amazon Prime Video and Disney Hotstar.
  - Why the need for cloud-native came about, and how cloud-native evolved.
  - The difference between cloud-enabled, cloud-based and cloud-native applications.
  - The cloud-native ecosystem: microservices, service mesh, serverless computing, DevOps, GitOps.
  - A few things on containers and Kubernetes.
- **The course outline lists further items** for this block: introducing cloud-native software, examples of cloud-native apps, the CNCF (Cloud Native Computing Foundation) landscape, and a closing case study that analyses a cloud-native application architecture.

## Modern application requirements: the platforms

- **Platforms considered**: streaming and OTT platforms, social media apps, e-commerce.
- **Two groups**: general requirements, and quality attributes.

### Zero downtime

- **General requirement of all these platforms**: there should be zero downtime.
- **Downtime**: the period when the application is unavailable.
- **Zero downtime** is the goal of keeping the application available continuously, including during updates.
  - Example: a banking application should stay usable even when a developer is deploying a new version.
- **Techniques that support the goal**:
  - Redundant instances.
  - Load balancers.
  - Rolling deployments.
- **No guarantee**: even with these techniques it is difficult to guarantee zero downtime, so it is an important design objective rather than a promise.

### Streaming and OTT platforms

- **Examples**: Netflix, Amazon Prime Video, Disney Hotstar. Millions of users open the application at the same time.
- **What the system must handle**: user authentication, video delivery, subscriptions, recommendations, playback requests.
- **These requirements need**:
  - High availability.
  - Low latency, because videos are streamed.
  - Scalability.
- **Latency**: if there is a delay between a request and its response, that is latency.
- **Buffering**: for a video streaming platform, buffering is a symptom of insufficient delivery performance.
- **Summary for streaming and OTT**: highly available, low latency, scalable.

```mermaid
flowchart LR
  U["Millions of users<br/>open the app together"] --> A["Authentication"]
  A --> S["Subscriptions"]
  S --> R["Recommendations"]
  R --> P["Playback request"]
  P --> V["Video delivery"]
  V --> Q["Needs: high availability,<br/>low latency, scalability"]
```

### Social media applications

- **Examples**: Instagram, Facebook, Twitter.
- **What users do**: continuously upload photos, post messages, send notifications, and interact with other users.
- **Sudden spikes**: a celebrity uploads a post and millions of people react to it. The system should process that sudden increase in requests.
- **Storage**: social media applications are expected to store enormous amounts of content and retrieve it efficiently.

### E-commerce applications

- **Functions**: browsing products, inventory management, shopping carts, orders, payments, shipping.
- **Big sale traffic**: during a major sale such as the Big Billion Day, traffic increases dramatically and continuously.
- **Failure example**: if the payment service fails during the sale, users cannot complete their purchases.
- **Lesson**: separating application responsibilities is useful here, so that one failing part does not stop everything.

### Data deluge

- **Data deluge**: an extremely large and continuously growing volume of data.
- **What the infographic shows**: the scale of internet activity within one minute. Users create messages, upload videos, perform searches and generate transactions.

<Infographic src="/img/bits-api/s2-requirements-data-deluge.png" alt="A circular infographic titled Every Minute of the Day (2020) showing how much content people create, share, stream and buy on Zoom, Facebook, Instagram, YouTube, Netflix and other services in one minute" caption="Pick any wedge: each one is a count of activity in a single minute." />

- **Reading the figure**: each wedge is one service with the amount of activity it handles in one minute, which is the scale a modern application must absorb.
- **Consequence**: modern applications need to be scalable, with efficient processing and reliable data management.
- **Goal**: support an enormous number of users and store a large amount of data without sacrificing reliability or performance.

## General requirements

- **The four general requirements**: zero downtime, shortened feedback cycles, mobile and multi-device support, data-driven.

### Zero downtime (again)

- **Goal**: keep the application available continuously, even if updates or patching are going on.
- **Techniques**: redundant instances, load balancing, rolling deployments.
- **No absolute guarantee**: it is an important design objective.

### Shortened feedback cycles

- **Feedback cycle** example: an organisation releases software every few months.
- **With automated development and deployment practices**, teams now release much more frequently.
- **Why shorter cycles help**:
  - Developers discover problems earlier.
  - They can respond to customer requirements sooner.

<Infographic src="/img/bits-api/s2-requirements-deploy-frequency.jpg" alt="Table comparing deploy frequency, deploy lead time, reliability and customer feedback for Amazon, Google, Netflix, Facebook, Twitter and a typical enterprise" caption="Compare the deploy frequency column: from 23,000 a day down to once every 9 months." />

- **Reading the figure**:
  - Amazon deploys 23,000 times a day, Google 5,500 a day, Netflix 500 a day, Facebook once a day, Twitter 3 a week.
  - A typical enterprise deploys once every 9 months, with lead times of months or more and low or medium reliability and customer feedback.

### Mobile and multi-device support

- **Users reach applications** through the web, mobile phones, tablets, laptops and other devices.
- **The back end must support all of them**: a mobile application, and access through tablets, laptops and other devices.
- **APIs help**: multiple front-end applications communicate with the same back-end services. Later chapters show how APIs help in each case.

### Data-driven

- **Data-driven applications** use collected data to guide decisions.
- **Netflix example**: it analyses viewing behaviour to recommend content to the user.
- **E-commerce example**: product recommendations come from analysing a user's purchase history and viewing behaviour.
  - If you purchased something in the past, or viewed a product earlier without buying it, similar products come up as recommendations.
- **These four are the general requirements** for any modern application.

## Quality attributes

- **Quality attributes** are non-functional requirements. There are eleven here, and they are also part of the modern application requirements.

| Attribute | Meaning | Example given |
| --- | --- | --- |
| Scalability | Ability to handle increasing workload | A sale brings more users to the application |
| Performance | Speed and efficiency | An e-commerce product page that does not load quickly is not acceptable |
| Availability | Accessible when needed | Banking services stay reachable around the clock |
| Reliability | Operates correctly over time | A placed order is processed consistently |
| Interoperability | Ability to work with other systems | A payment API integrated with the bank |
| Testability | Ease of testing | Testing an individual service |
| Usability | Ease of use, a simple experience | A simple checkout |
| Modifiability | Changes in functionality are easy | Updating the recommendation logic |
| Security | Protection against unauthorised access | Authentication, encryption, authorisation |
| Portability | Easy to move between environments | Running a container on different hosts |
| Maintainability | Ease of improving or updating the software | Updating one small service independently |

- **Summary**: the general requirements and software quality attributes together describe what any modern application is expected to do.
- **What comes next**: over the last six to seven years there have been four major changes in software engineering, covered in the [next chapter](/docs/bits/api-driven-cloud-architecture/session-2/cloud-enabled-based-and-native).

## More from the course material

### Case study: Flipkart Big Billion Dollar Day sale

- **Launched** on 6 October 2014 and opened at 8 am.
- **Offers**: big discounts in 70+ categories, flash sales, promotional offers and a lucky draw.
- **Sold** large numbers of units of the Nokia Lumia 525 and Samsung Galaxy Tabs at throw-away prices.
- **Result**: three lakh orders in 6 hours.

:::note Correction: the opening time
The course material gives the opening time as 8 am. No other source confirms or contradicts it. The sources do not support midnight, so 8 am is the value used here. Treat the exact hour as unverified outside the course material, and do not rely on it for anything that matters.
:::

#### Why this case was chosen

- **An ordinary e-commerce application** sees relatively predictable traffic.
- **A major sale is different**: millions of customers open the same product pages, check availability, add products and proceed to checkout.
- **All of these operations** generate a huge number of requests to the back-end services.
- **If the application is not designed for such traffic**, the server, the database and other resources become overloaded.
- **Many services must work together**: a customer moves from the product catalogue to inventory, from inventory to the order, and from the order to payment. All of these services must remain consistent.
- **Large-scale events therefore need** capacity planning, performance testing and a resilient architecture.

```mermaid
flowchart LR
  C["Product catalogue"] --> I["Inventory"]
  I --> O["Order"]
  O --> Pay["Payment"]
  Pay --> Done["Order confirmed"]
```

#### Negatives

- The website crashed due to huge traffic and footfalls.
- Products already selected vanished from carts after recovery, or appeared as sold out.
- Money was deducted from the account, but the order was not executed.
- Big complaints from customers. Reviews were hidden, with no refund and no cancellation of orders.
- **Question to answer**: from an architecture perspective, what could have gone wrong?

#### What went wrong, problem by problem

- **Problem 1, insufficient capacity.**
  - At one moment the application handles 10,000 concurrent requests. Suddenly 10,000 becomes 100,000 and the server is overloaded.
  - **Fix**: make the application scalable. Add more application instances and distribute the requests with a load balancer.
- **Problem 2, database bottlenecks.**
  - Thousands of customers may buy the same product, so the inventory database must handle simultaneous reads and writes.
  - If inventory updates are not coordinated, the application shows inconsistent stock: a product already sold out still appears to have stock left.
  - **Fix**: transactional updates, concurrency control and inventory reservation.
- **Problem 3, inconsistent shopping cart.**
  - If cart data is stored only in the memory of one application server and that server fails, the cart disappears.
  - **Fix**: store the cart so that the user's session survives across multiple application instances.
- **Problem 4, payment without an order.**
  - A customer starts a payment and the payment provider processes it, but the order service suddenly becomes unavailable. The customer sees no order.
  - This is a distributed transaction problem: one business action spans several services and a failure can leave them disagreeing.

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

#### Safeguards

- **Idempotency keys**: an idempotent operation, if repeated, does not produce duplicate effects. A key sent with each payment request lets the system recognise a repeat.
- **Durable event queues**: events survive a crash and can be processed once the failed service returns.
- **Compensating transactions**: an action that undoes an earlier step, such as refunding a payment whose order failed.
- **Worked situation**: if the same payment is requested twice, the customer must not be charged twice.
- **Main lesson**: scaling alone is not enough. An application also needs reliable coordination between the different services and the database.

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

:::note Added for this site
Reading the negatives against this chapter's requirements: the crash points to scalability and availability, the vanished carts and sold-out items to reliability, and the deducted money without an order to consistency between the payment and order parts. This is our reading, not a post-mortem of the real system.
:::

:::tip What is examined
Expect scenario questions that describe a failure in a sale or streaming system and ask you to name the cause (capacity, database contention, session loss, distributed transaction) and the matching safeguard.
:::

### Case study: Hotstar

- **Question to answer**: what steps did the Hotstar cloud architects take to handle 25.3 million concurrent users?

<Infographic src="/img/bits-api/s2-requirements-hotstar-concurrency.png" alt="Line chart of concurrent viewers over two days with peaks of 13.9 million, 16.2 million and 25.3 million, labelled New Zealand batting and India batting" caption="Follow the line up on day two: the peak is 25.3 million." />

- **Reading the figure**: the chart is titled the concurrency pattern. Day one peaks at 13.9 million while New Zealand bats. Day two reaches 16.2 million and then 25.3 million while India bats, and falls sharply afterwards.
- **What it shows**: demand is spiky and follows events, so the architecture must scale up quickly and scale down afterwards.

#### First guesses a reader might make

- **Predict the traffic and stress test it**, with compute and scaling ready in advance, because a peak season is expected.
- **Monitor the workload and add nodes**: if a fleet of 100 nodes is running at the peak, spin up another 100 and bring them down once the load falls. The peak here was almost double the earlier level.
- **At architecture level**: auto scaling and observability (monitoring). Both are correct and are part of the full answer below.

#### The steps they took

- **The architects understood the architectural challenges first**, because many concurrent users arrive in the same period.
- **CDN (content delivery network)**: content is served from servers located closer to the users, instead of from one central server. It reduces the load on the origin infrastructure, so viewers watch without interruption even with many concurrent users.
- **Load balancing**: a load balancer redistributes the incoming requests across multiple application instances.
- **Auto scaling**: during a major sports event more instances are needed, so capacity increases when traffic rises.
- **Caching**: frequently requested information is kept in a cache, which reduces repeated database operations.
- **Monitoring**: latency, error rate, CPU utilisation and throughput are watched.
- **Adaptive bit rate streaming**: a user on a fast connection receives a high-resolution video and another user receives a lower bit rate. Video quality adjusts to each viewer's network connection, which reduces buffering.
- **All of these were prepared in advance** so that 25 million users could be served. They are general techniques for large-scale streaming.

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

| Flipkart problem | Hotstar technique that targets the same class of problem |
| --- | --- |
| Insufficient capacity | Auto scaling and load balancing |
| Database bottleneck | Caching |
| Traffic hitting one origin | CDN |
| Surprises found only in production | Stress testing and monitoring |

:::note Added for this site
The comparison table is our summary of the two cases and is not from the course material.
:::

### Reference and platform examples

- **Reference**: the requirements come from the book Cloud Native Patterns by Cornelia Davis (Manning, 2019).
- **Platform groups**: streaming and OTT, e-commerce apps, social media apps, and the data deluge infographic.

### Shift in the last 6-7 years

Four major changes took place in software engineering over this period.

- **1. Monolith to microservices.**
  - A monolith combines different functionalities into one application. In an e-commerce application that means users, products, orders, cart, payments and notifications all in one deployable unit.
  - In microservices, each functionality becomes a separate service. Teams can update a service on its own and scale a specific service independently.
- **2. On-premises to cloud (AWS, Azure, GCP) for hosting applications.**
  - On-premises means the organisation runs its own infrastructure and buys and maintains its physical servers.
  - Most organisations now use the infrastructure and managed services of cloud platforms on demand. They rent computing capacity instead of buying a physical server.
- **3. Virtual machine based deployment to container based deployment.**
  - A VM has its own guest operating system. Containers package the application with its dependencies and share the host operating system.
  - So containers are lighter and faster to start: seconds for a container, possibly minutes for a VM. That makes them very useful for packaging and deploying microservices.
- **4. Traditional CI/CD to cloud-native CI/CD.**
  - Traditional approach (monolith, cloud-based or cloud-enabled apps, VM deployment): a single build and deployment pipeline.
  - Cloud-native approach (microservices, Docker, Kubernetes): each microservice has its own independent pipeline. The order service, the payment service and the notification service each have one.
  - To update one service you rebuild only that service, not the entire application.
- **Together**, cloud-native development changes the architecture, the infrastructure, the packaging and the deployment practices.

```mermaid
flowchart LR
  subgraph Before
    M1["Monolith"]
    P1["On-premises servers"]
    V1["Virtual machines"]
    C1["One pipeline"]
  end
  subgraph Now
    M2["Microservices"]
    P2["Cloud: AWS, Azure, GCP"]
    V2["Containers"]
    C2["Pipeline per service"]
  end
  M1 --> M2
  P1 --> P2
  V1 --> V2
  C1 --> C2
```

### Evolution of the cloud-native application

- **Cloud-native app = Agile + DevOps + Microservices + Containers + Cloud.** It is an overall engineering approach that combines all of these, not any one of them.
- **Four dimensions evolved**:
  - **Development process**: waterfall, then agile, then DevOps. Waterfall ran in sequential stages: requirements, design, implementation, testing. Agile uses shorter iterations, such as two-week or three-week sprints, with more continuous feedback. DevOps extends collaboration by connecting development and operations and automates the complete process.
  - **Application architecture**: monolith, often as a three-tier design with a presentation layer, a business layer and a data access layer, then microservices, which divide business capabilities into independently deployable services.
  - **Deployment and packaging**: physical servers, then VMs (virtual servers), then containers. At each stage there is more flexibility in resource allocation and deployment.
  - **Application infrastructure**: data centre based, then hosted infrastructure, then cloud.
- **Next**: three cloud application models (cloud-enabled, cloud-based, cloud-native) and why cloud-native appeared, in the [next chapter](/docs/bits/api-driven-cloud-architecture/session-2/cloud-enabled-based-and-native). The evolution grid itself is drawn there.

```mermaid
flowchart LR
  W["Waterfall"] --> Ag["Agile"] --> Dv["DevOps"]
  Mo["Monolith"] --> Ms["Microservices"]
  Ph["Physical servers"] --> Vm["VMs"] --> Co["Containers"]
  Dc["Data centre"] --> Ho["Hosted"] --> Cl["Cloud"]
  Dv --> CN["Cloud-native"]
  Ms --> CN
  Co --> CN
  Cl --> CN
```

- **Source of the evolution figure**: Oracle's explainer on what cloud native is (oracle.com, cloud-native section).

## Code you can run

### Releases per year from the deploy frequency table

The first block turns the deploy frequency figure into releases per year, so the gap between the companies is a number rather than an impression.

```python
rows = [
    ("Amazon", "23000 per day", 23000 * 365),
    ("Google", "5500 per day", 5500 * 365),
    ("Netflix", "500 per day", 500 * 365),
    ("Facebook", "1 per day", 1 * 365),
    ("Twitter", "3 per week", 3 * 52),
    ("Typical enterprise", "once every 9 months", 12 / 9),
]
print(f"{'Company':<20}{'Deploy frequency':<22}{'Releases per year':>18}")
for name, text, per_year in rows:
    print(f"{name:<20}{text:<22}{per_year:>18,.1f}")
enterprise = rows[-1][2]
amazon = rows[0][2]
print()
print(f"Amazon releases {amazon / enterprise:,.0f} times as often as a typical enterprise")
print(f"Days between enterprise releases: {365 / enterprise:.0f}")
print(f"Hours between Amazon releases: {24 / 23000:.4f}")
```

- **Reading the output**:
  - Amazon works out to 8,395,000 releases a year at 23,000 a day, against about 1.3 for an enterprise releasing once every 9 months.
  - The enterprise waits 274 days between releases. That is a feedback cycle of most of a year.
  - A wrong unit, for example reading 3 per week as 3 per day, would inflate Twitter from 156 to 1,095.
- **Line by line**:
  - The third tuple item is the yearly figure, so each row is comparable.
  - `12 / 9` is releases per year when one release takes 9 months.
  - The last three prints use the first and last rows as the extremes.

:::note Added for this site
The figure comes from the course material's table. The yearly arithmetic is ours, and the table's numbers are quoted as given, not independently checked.
:::

### Fixed servers against scaling

The second block shows why scalability matters, using made-up numbers. No traffic figure for Flipkart or Hotstar is used.

```python
import math

PER_SERVER = 100
FIXED_SERVERS = 4
demand = [200, 300, 300, 400, 1500, 1500, 1200, 500, 300, 200]

def scaled_servers(requests):
    return max(1, math.ceil(requests / PER_SERVER))

print(f"Each server handles {PER_SERVER} requests per second")
print(f"{'second':>6}{'demand':>8}{'fixed served':>14}{'fixed dropped':>15}{'scaled servers':>16}{'scaled dropped':>16}")
fixed_dropped_total = 0
scaled_dropped_total = 0
for second, requests in enumerate(demand, start=1):
    fixed_capacity = FIXED_SERVERS * PER_SERVER
    fixed_served = min(requests, fixed_capacity)
    fixed_dropped = requests - fixed_served
    servers = scaled_servers(requests)
    scaled_dropped = max(0, requests - servers * PER_SERVER)
    fixed_dropped_total += fixed_dropped
    scaled_dropped_total += scaled_dropped
    print(f"{second:>6}{requests:>8}{fixed_served:>14}{fixed_dropped:>15}{servers:>16}{scaled_dropped:>16}")

print()
print(f"Total demand: {sum(demand)}")
print(f"Dropped with {FIXED_SERVERS} fixed servers: {fixed_dropped_total}")
print(f"Dropped with scaling: {scaled_dropped_total}")
print(f"Server-seconds paid, fixed: {FIXED_SERVERS * len(demand)}")
print(f"Server-seconds paid, scaled: {sum(scaled_servers(r) for r in demand)}")
```

- **Reading the output**:
  - With 4 fixed servers (capacity 400 requests per second), seconds 5 to 8 drop 1,100, 1,100, 800 and 100 requests. Total dropped is 3,100 of 6,400.
  - Scaling to demand drops nothing, with up to 15 servers at the peak.
  - Scaling paid 64 server-seconds against 40 for the fixed fleet. It costs more during the spike, but the fixed fleet loses half of its sale traffic at the peak.
- **Line by line**:
  - `scaled_servers` rounds up, so 1,500 requests at 100 per server needs 15.
  - `fixed_dropped` is demand above the fixed capacity, which is the lost sale.

:::note Added for this site
The per-server capacity of 100 and the demand numbers are invented to illustrate the idea. They are not figures from any real company.
:::

## Common mistakes

- **Treating zero downtime as a guarantee**: redundant instances, load balancing and rolling deployments help, but it stays a design objective. Plan for failure as well.
- **Confusing latency with throughput**: latency is the delay between one request and its response, and buffering is its symptom. More servers do not fix a slow response path by themselves.
- **Putting everything in one failure domain**: a failing payment service should not stop browsing. Separate responsibilities.
- **Listing quality attributes as features**: scalability or security are not things users click. They are non-functional requirements and must be designed in.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name the four general requirements of a modern application.</summary>

Zero downtime, shortened feedback cycles, mobile and multi-device support, and data-driven.

</details>

<details>
<summary><strong>Q2 (Medium).</strong> Why does a payment service failing during a sale justify separating application responsibilities?</summary>

If payments sit in a separate service, its failure stops purchases but not browsing, carts or orders already placed. Failure is contained, and the team can scale or fix that one service.

</details>

<details>
<summary><strong>Q3 (Stretch).</strong> In the capacity demo the scaled fleet paid for more server-seconds than the fixed fleet. Why is it still the better choice for a sale?</summary>

The fixed fleet dropped 3,100 of 6,400 requests, which are lost orders. The extra 24 server-seconds are only paid while the spike lasts, then capacity falls again.

</details>

## Check yourself

- I can explain zero downtime and the three techniques that support it.
- I can define latency and say why buffering signals a delivery problem.
- I can describe the four general requirements with an example each.
- I can list the quality attributes and give one example of each.
- I can say what likely went wrong architecturally when a big sale site crashed.

## Where to go next

- Next: [Cloud-enabled, cloud-based and cloud-native applications](/docs/bits/api-driven-cloud-architecture/session-2/cloud-enabled-based-and-native).
- Related: [API basics](/docs/bits/api-driven-cloud-architecture/session-1/api-basics), for how multiple front ends share the same back-end APIs.
