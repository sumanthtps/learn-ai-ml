---
id: bits-api-s2-cloud-native
title: "Cloud-enabled, cloud-based and cloud-native applications"
sidebar_label: "2 · Cloud-native"
sidebar_position: 2
slug: /bits/api-driven-cloud-architecture/session-2/cloud-enabled-based-and-native
description: "The four shifts behind cloud-native, how cloud-enabled, cloud-based and cloud-native applications differ, the technologies pyramid, real examples and the CNCF."
tags: [bits, api]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Cloud-native is about how an application is built and run, not just where it runs: small services in containers, delivered by automated pipelines, designed for failure.

:::tip Before you start
- You should know the requirements that push applications to the cloud: see [Case studies and modern application requirements](/docs/bits/api-driven-cloud-architecture/session-2/modern-application-requirements).
- Reading time: about 20 minutes. The demos run offline in under a second.
- After this chapter you can explain the four shifts, tell a cloud-enabled, cloud-based and cloud-native application apart with an example of each, describe the pyramid, and name the main CNCF projects and what each does.
:::

## In brief

- **Four shifts** over the last six to seven years: monolith to microservices, on-premises to cloud, virtual machines to containers, traditional CI/CD to cloud-native CI/CD.
- **Three application models**: cloud-enabled (legacy app using a few cloud services), cloud-based (the same app moved to the cloud), cloud-native (redesigned as services for the cloud).
- **Everyday example**: a bank with a mainframe that calls a cloud API is cloud-enabled. The same web shop moved to EC2 is cloud-based. A shop split into product, payment and order services in containers is cloud-native.
- **Cloud-native** combines agile, DevOps, microservices, containers and the cloud.
- **CNCF** (Cloud Native Computing Foundation) hosts the open-source tools of this ecosystem.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Monolith | All functions combined in one deployable unit | Users, products, orders, cart and payments in one application |
| On-premises | Running on infrastructure the organisation owns | Purchased and maintained physical servers |
| Container | An application plus its dependencies sharing the host operating system | Starts in seconds |
| Circuit breaker | Stops repeated requests to a failing service | Avoids cascading failures |
| Fault isolation | One failing service does not stop the others | Netflix plays video with recommendations down |
| Consumption-based pricing | Pay for the requests and resources consumed | Serverless services |
| CNCF | Vendor-neutral foundation for cloud-native projects, part of the Linux Foundation | Kubernetes, Prometheus |
| Orchestrator | Runs and manages many containers | Kubernetes |

## The four shifts

### Shift 1: monolith to microservices

- **Monolithic architecture**: different functionalities are combined into one application.
  - E-commerce example: users, products, orders, cart, payments, notification.
  - All components are part of one deployable unit.
- **Microservices**: each of these functionalities becomes a separate service.
  - Teams can update services independently.
  - If a service needs more capacity, only that service is scaled.

### Shift 2: on-premises to cloud

- **On-premises**: the organisation operates in its own infrastructure and buys and maintains its own physical servers.
- **Earlier**: most applications were managed by the organisation on its own infrastructure.
- **Now**: most organisations use cloud platforms such as AWS, Azure or GCP, with the platform's infrastructure and managed services on demand.
- **Instead of buying a physical server**, the organisation rents cloud computing capacity.

### Shift 3: virtual machines to containers

- **A VM has its own guest operating system.**
- **A container packages the application and its dependencies and shares the host operating system.**
  - It has no separate OS of its own, so it is lighter.
  - It starts in a few seconds, while a VM may take a few minutes.
- **Why it matters**: packaging and deploying microservices in containers is very useful.

### Shift 4: traditional CI/CD to cloud-native CI/CD

- **Traditional applications** had a single build and deployment pipeline.
- **With microservices**, each service has its own independent pipeline: the order service, the payment service and the notification service each have one.
- **Benefit**: to update one service, rebuild only that service, not the whole application.
- **Overall**: cloud-native development changes the architecture, the infrastructure, the packaging and the deployment practices.

## Evolution of cloud-native applications

<Infographic src="/img/bits-api/s2-cloud-native-evolution.jpg" alt="Grid of four columns (development process, application architecture, deployment and packaging, application infrastructure) across three eras from about 1980 to 2010" caption="Read each column top to bottom to see one dimension evolve." />

- **Reading the figure**:

| Era | Development process | Application architecture | Deployment and packaging | Application infrastructure |
| --- | --- | --- | --- | --- |
| About 1980 to 1990 | Waterfall | Monolithic | Physical server | Data centre |
| About 2000 | Agile | N-tier | Virtual servers | Hosted |
| About 2010 | DevOps | Microservices | Containers | Cloud |

- **Development process**:
  - Earlier it was waterfall, with sequential stages: requirements, then design, then implementation, then testing.
  - Agile has shorter iterations, such as two-week or three-week sprints, and more continuous feedback.
  - DevOps extends collaboration by connecting development and operations, and automates the complete process.
- **Application architecture**:
  - Earlier a monolith, then an N-tier architecture, for example a presentation layer, a business layer and a data access layer.
  - Then microservices, where business capabilities are divided into independently deployable services.
- **Deployment and packaging**: physical server, then virtual servers (VMs), then containers. Each step brings flexibility in resource allocation and deployment.
- **Application infrastructure**: data-centre based, then hosted, and nowadays cloud.
- **Cloud-native** is a combination of agile, DevOps, microservices, containers and cloud. It is an overall engineering approach that includes all of these.

## Three cloud application models

- **Three models** are part of cloud computing. The next sections look at each and at why cloud-native came into the picture.

### Cloud-enabled

- **Cloud-enabled application**: an existing, legacy application that already uses some cloud capabilities.

**A reader would ask: can you give an example of a cloud-enabled application?**

- **Banking example**: banking applications are generally quite legacy.
  - The application runs on a mainframe.
  - It communicates with some cloud-hosted services through APIs.
  - That is cloud-enabled: a legacy application that somewhere communicates with cloud-hosted services through APIs.
- **On-premises organisation example**: an organisation runs its application on its own on-premises server, then starts using some cloud services for certain features.
  - It may store images in S3.
  - It may send notifications through a cloud service.
- **Rule**: if only some parts use cloud services and the main application still runs on its own infrastructure, it is cloud-enabled.

<Infographic src="/img/bits-api/s2-cloud-native-cloud-enabled-bank.png" alt="Banking software: a user uses a bank teller UI, which calls an Account API, which reaches a mainframe application holding account balances" caption="Follow the arrows from the user down to the mainframe: the dashed box is the legacy part." />

- **Reading the figure**:
  - The bank teller UI and the Account API are cloud-native apps.
  - The mainframe application with account balances is a non-cloud-native module reached only through the Account API.
- **Walkthrough of the example**:
  - It is a legacy application, developed many years ago, running on a mainframe, and some parts are monolithic.
  - Some portion integrates with cloud-native applications, calling the account API and using cloud-based services.
  - That is a cloud-enabled application.

### Cloud-based

- **Example**: an organisation has an e-commerce application on its own servers and later moves it to AWS.
  - Instead of buying and maintaining physical servers, it runs the application on cloud infrastructure.
  - The application is still monolithic, and the architecture does not change.
  - It moves from on-premises to an EC2 instance, or to Azure.
- **Definition**: the application runs on cloud infrastructure, but its internal architecture is not changing.
- **Benefits**:
  - No worry about management of resources, maintaining servers or backup.
  - It can scale up and down, and there is auto scaling.
  - High availability is possible, such as 99.99 per cent.
  - Pay for what is used.

:::note Correction
Zero downtime and 99.99 per cent availability are targets that the cloud makes easier to approach, not guarantees. Because the application itself is still monolithic, how well it scales depends on its design.
:::

### Cloud-native

- **Example**: an organisation redesigns its application into separate services.
  - E-commerce: product service, payment service, user service, order service, cart service, notification service.
  - Each service can be developed, deployed and scaled independently.
- **Scaling example**: if the product service receives more traffic than the user service, the organisation increases the capacity of the product service without scaling the other services.
- **Technologies used**: Docker, Kubernetes.
- **Definition**: designing and operating software to take advantage of cloud computing. It is hosted in the cloud and also uses all the cloud capabilities, rather than only being hosted there.

### The three compared

- **Cloud-enabled** uses just some cloud services.
- **Cloud-based** runs completely on cloud infrastructure.
- **Cloud-native** is designed for all the cloud capabilities.

| Aspect | Cloud-enabled | Cloud-based | Cloud-native |
| --- | --- | --- | --- |
| Architecture | Generally legacy | Generally monolithic, only running on the cloud | Generally microservices |
| Scalability | Limited | Limited, depends on application design | Flexible |
| Deployment | Traditional, or hybrid | Cloud deployment | Automated, CI/CD, containerised |

- **Evolution**: cloud-enabled first, then cloud-based, now cloud-native. That is why cloud-native applications came into the picture.

```mermaid
flowchart TD
    Q1["Does the core application still run on your own servers or a mainframe?"]
    Q1 -->|"yes, only a few features call cloud APIs"| E["Cloud-enabled"]
    Q1 -->|"no, it runs on cloud infrastructure"| Q2["Was it redesigned into independent services<br/>packaged as containers?"]
    Q2 -->|"no, same monolith moved to EC2 or Azure"| B["Cloud-based"]
    Q2 -->|"yes, services, containers, CI/CD"| N["Cloud-native"]
    E -->|"lift and shift"| B
    B -->|"redesign for the cloud"| N
```

## What cloud-native means

- **Cloud-native** is how applications use the cloud: they are built and operated to use cloud computing capabilities.
  - Capabilities: scalability, elasticity, resilience, automated deployment.
- **Architected** to run in cloud environments.
- **Cloud-native technologies** use continuous integration, a containerised approach, orchestrators and container engines.

### The cloud-native technologies pyramid

<Infographic src="/img/bits-api/s2-cloud-native-pyramid.png" alt="Pyramid with Azure, AWS and Google Cloud at the bottom, then containerised hosting, then microservices architecture based coding, then CI-CD enabled DevOps processes at the top" caption="Read from the base up: each layer sits on the one below." />

- **Reading the figure**, bottom to top:
  - **Cloud services at the bottom**: the infrastructure, with compute and storage resources (Azure, AWS, Google Cloud).
  - **Containers**: applications packaged with their dependencies.
  - **Microservices**: the architecture and code organised into smaller capabilities.
  - **DevOps at the top**: development, testing and release automation through CI/CD.
- **Relationship between layers**: the application is developed independently, packaged as a container, run on cloud infrastructure and finally deployed using an automated pipeline.

```mermaid
flowchart LR
    A["Develop a service<br/>independently"] --> B["Package it as a<br/>container image"]
    B --> C["Run it on cloud<br/>infrastructure"]
    C --> D["Deploy through an<br/>automated pipeline"]
```

## Cloud-native compared with cloud-based

- **Focus** of the course is cloud-native. The comparison covers three areas: design, implementation, pricing.

### Design

- **Cloud-native** explicitly considers failures because it is a distributed application.
  - There are multiple services, networking, databases and infrastructure components, and any of them can fail.
- **Resilient design** may use:
  - A retry mechanism.
  - Circuit breakers.
  - Timeouts.
  - Redundant instances.
- **Circuit breaker**: prevents repeated requests to a service that is failing, so that cascading failures are avoided.

```mermaid
flowchart LR
    C["Closed:<br/>requests pass through"] -->|"failures reach the threshold"| O["Open:<br/>requests rejected, none sent"]
    O -->|"cooldown ends"| T["Try the service again"]
    T -->|"success"| C
    T -->|"failure"| O
```
- **Cloud-based** was designed for availability.

### Implementation

- **Cloud-native**: containers and automated pipelines make deployment faster and more consistent.
  - The team creates a container image and deploys it.
  - Everything is packaged in the container, so the application dependencies are not installed manually.
- **Cloud-based**: migrated without redesign, so it still needs some configuration, software setup or hardware provisioning.
  - That makes it slower than cloud-native.

### Pricing

- **Cloud-native** uses consumption-based pricing.
  - Serverless services charge according to the number of requests and the resources consumed.
- **Cloud-native is not always cheaper**: container clusters and microservices have operational cost.
- **Cloud-based** is pay-as-you-go.
- **No guarantee** that one approach is always cheaper than another. The differences are in architecture, deployment automation, flexibility and utilisation.

:::note Correction
The course material says cloud-based costs more because the team owns the whole stack: compute such as EC2, storage, and monitoring and logging services. Read this together with the point above: cost depends on how the application is built and used, so measure it rather than assume.
:::

## Examples of cloud-native applications

- **Three use cases**: Netflix, Uber, Airbnb. All three moved towards microservices.

### Netflix

- **Purpose**: deliver video content to a large number of users.
- **Separate responsibilities**: user authentication, recommendations, playback management, billing.
- **Resilient architecture**: if one service fails, users can continue watching videos even if recommendations are not available.
- **This is fault isolation**: if one service is not working, the other services continue to work.

```mermaid
flowchart LR
    U["Viewer"] --> P["Playback service"]
    U --> R["Recommendation service"]
    U --> A["Authentication service"]
    U --> Bi["Billing service"]
    P -->|"works"| V["Video keeps streaming"]
    R -.->|"down"| X["Recommendations missing,<br/>nothing else affected"]
```

### Uber

- **Many functions**: rider management, driver management, location tracking, trip matching, pricing, payments. Each is implemented as a separate service.
- **Monitoring**: Uber uses Prometheus, a monitoring tool, to collect and analyse application metrics.
- **Benefit**: if pricing must change, the pricing service can be modified without affecting the other services.

### Airbnb

- **Functions**: reservations, payments, property listings.
- **As the application grew**, these capabilities were separated so teams can develop and deploy the services independently.

### What they show

- **Microservices help large organisations manage their applications**: independent development, scaling and deployment.

## CNCF

- **CNCF**: Cloud Native Computing Foundation, a part of the Linux Foundation.
- **Vendor neutral**: it is not controlled by any one cloud provider.
- **An ecosystem** that includes projects across different platforms.
- **24 graduated projects** (stable in production environments). The ones named:

| Project | What it does |
| --- | --- |
| Kubernetes | Orchestrates containerised applications |
| Prometheus | Collects metrics |
| Helm | Manages and packages Kubernetes applications |
| Envoy | A high-performance proxy, used in a service mesh |
| Argo CD | GitOps-based continuous delivery |

- **Incubating projects** (the course material says 37):

| Project | What it does |
| --- | --- |
| gRPC | Communication between services, an alternative to REST |
| Thanos | Extends Prometheus monitoring with long-term storage and querying |
| OpenTelemetry | A standard for collecting telemetry: traces, metrics, logs |

- **Summary**: CNCF is an ecosystem of tools that organisations use to build and operate cloud-native systems.
- **What comes next**: the application architecture, which is how the different components of the system are organised, in [the next chapter](/docs/bits/api-driven-cloud-architecture/session-2/monolith-and-microservices).

## More from the course material

- **Cloud-enabled**: legacy applications, built traditionally in a monolithic fashion, depending on local resources and hardware (on-premises), integrating with services hosted on the cloud. They cannot take advantage of factors like scalability because the underlying architecture remains monolithic. Example: mainframe applications.
- **Cloud-based**: applications moved to the cloud to use its capabilities, with no redesign needed. Advantages: pay for what is used, scale up and down, zero downtime.
- **Definitions of cloud-native** quoted in the course material:
  - Red Hat: a collection of small, independent and loosely coupled services.
  - VMware: an approach to building and running applications that exploits the advantages of the cloud computing delivery model.
  - IBM: less about where an application resides and more about how it is built and deployed.
  - Summary: cloud-native is born in the cloud. Cloud is about where we compute, cloud-native is about how.
- **Cloud-native applications are**: architected to run in a public cloud (AWS, GCP, Azure), built using cloud-based technologies, accessible and scalable, and let developers deliver new services continuously, more quickly and easily.
- **Example figures**:
  - Netflix decided to go cloud-native in 2016 and shifted to microservices.
  - Uber has over 4,000 independent microservices, monitored with Prometheus.
  - Airbnb operates in 65,000 cities and, as of 2017, deploys 3,500 microservices per week.
- **Focus areas**: design (cloud-native must think about failure, reliability), implementation (container images), pricing (consumption-based).

## Code you can run

### The three models side by side

The first block stores the course's statements about the three models in a table and prints it. A tiny classifier then applies the same ideas to three example applications.

```python
KINDS = {
    "cloud-enabled": {
        "architecture": "legacy, monolithic",
        "runs on": "own on-premises servers or mainframe",
        "cloud use": "calls a few cloud services through APIs",
        "scaling": "limited, the core stays monolithic",
        "deployment": "traditional or hybrid",
    },
    "cloud-based": {
        "architecture": "monolithic, not redesigned",
        "runs on": "cloud infrastructure such as EC2 or Azure",
        "cloud use": "whole application moved, provider manages servers",
        "scaling": "depends on the application design",
        "deployment": "cloud deployment",
    },
    "cloud-native": {
        "architecture": "microservices",
        "runs on": "containers on cloud infrastructure",
        "cloud use": "designed for the cloud from the start",
        "scaling": "flexible, per service",
        "deployment": "automated with CI/CD, containerised",
    },
}

attributes = ["architecture", "runs on", "cloud use", "scaling", "deployment"]
names = list(KINDS)
width = 54
print(f"{'':<14}" + "".join(f"{n:<{width}}" for n in names))
for attribute in attributes:
    print(f"{attribute:<14}" + "".join(f"{KINDS[n][attribute]:<{width}}" for n in names))

def classify(on_premises, redesigned, containers):
    if not on_premises and redesigned and containers:
        return "cloud-native"
    if not on_premises:
        return "cloud-based"
    return "cloud-enabled"

print()
print("on-prem mainframe calling an account API ->", classify(True, False, False))
print("in-house web app moved to EC2 ->", classify(False, False, False))
print("microservices in containers on the cloud ->", classify(False, True, True))
```

- **Reading the output**:
  - Each row is one aspect and each column one model, matching the table above.
  - The classifier returns cloud-enabled for the mainframe, cloud-based for the application moved to EC2, and cloud-native for containerised microservices on the cloud.
  - A wrong answer here would be calling the moved monolith cloud-native: where it runs is not enough.
- **Line by line**:
  - `classify` checks the application in the order on-premises, redesigned, containerised. That order mirrors the evolution.
  - `width = 54` only sets the column width of the printout.

:::note Added for this site
The classifier is a teaching shortcut with three yes/no questions. Real applications sit on a spectrum, for example an application can be partly redesigned.
:::

### A circuit breaker and fault isolation

The second block shows Netflix-style fault isolation. Recommendations fail, playback continues, and a circuit breaker stops repeated calls to the failing service.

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

calls_to_recommendations = 0

def recommendations():
    global calls_to_recommendations
    calls_to_recommendations += 1
    raise ConnectionError("recommendation service is down")

def playback():
    return "video streaming"

breaker = CircuitBreaker(threshold=3, cooldown=4)
for tick in range(1, 11):
    try:
        suggestions = breaker.call(recommendations, tick)
    except ConnectionError:
        suggestions = "none (service failed)"
    except RuntimeError:
        suggestions = "none (circuit open, request not sent)"
    print(f"tick {tick:>2}: playback={playback()}, recommendations={suggestions}")

print()
print(f"Requests that actually reached the failing service: {calls_to_recommendations} of 10")
```

- **Reading the output**:
  - Playback streams on every tick, even though recommendations fail on all ten. That is fault isolation.
  - Ticks 1 to 3 reach the failing service, and the breaker opens after the third failure.
  - Ticks 4 to 6 are rejected without sending a request. Tick 7 tries again after the cooldown, fails three more times, and the breaker opens again.
  - In all, 6 of the 10 requests reached the failing service. Without the breaker it would be 10 of 10.
- **Line by line**:
  - `threshold=3` is the number of consecutive failures that opens the circuit.
  - `cooldown=4` is how many ticks the breaker stays open before trying the service again.
  - Catching `RuntimeError` separately from `ConnectionError` tells apart "request not sent" from "request failed".

:::note Added for this site
The retry-after-cooldown behaviour is the common design of a circuit breaker. The course names the breaker and its purpose, not this exact algorithm.
:::

## Common mistakes

- **Calling a lifted-and-shifted monolith cloud-native**: it feels right because it runs on AWS. Cloud-native is about how it is built, so check for services, containers and automated pipelines.
- **Assuming cloud-native is always cheaper**: serverless and consumption pricing feel cheaper, but container clusters and microservices have operational cost. Compare for your workload.
- **Ignoring failure in design**: with many services, something is always failing. Add timeouts, retries, circuit breakers and redundant instances.
- **Treating cloud-enabled and cloud-based as the same**: the first only calls a few cloud services from an on-premises core. The second runs the whole application on cloud infrastructure.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> A bank's mainframe application calls a cloud account API. Which model is it?</summary>

Cloud-enabled. It is a legacy application that uses some cloud-hosted services through APIs, while its core stays on the mainframe.

</details>

<details>
<summary><strong>Q2 (Medium).</strong> An in-house web application is moved unchanged to EC2. What do you gain and what stays the same?</summary>

You gain managed infrastructure, no server maintenance or backup worries, scaling up and down, and pay for what you use. The application is still monolithic, so how well it scales depends on its design.

</details>

<details>
<summary><strong>Q3 (Stretch).</strong> In the circuit breaker demo only 6 of 10 requests reached the failing service. What happens to that number if the cooldown is longer?</summary>

Fewer requests reach the failing service, because the breaker stays open for more ticks. The trade-off is that the service is retried less often, so recovery is noticed later.

</details>

## Check yourself

- I can explain the four shifts and why containers suit microservices.
- I can say whether an application is cloud-enabled, cloud-based or cloud-native, with a reason.
- I can describe the layers of the cloud-native technologies pyramid.
- I can compare cloud-native and cloud-based on design, implementation and pricing.
- I can name what Kubernetes, Prometheus, Helm, Envoy, Argo CD, gRPC, Thanos and OpenTelemetry do.

## Where to go next

- Next: [Monolith and microservices](/docs/bits/api-driven-cloud-architecture/session-2/monolith-and-microservices).
- Related: [Case studies and modern application requirements](/docs/bits/api-driven-cloud-architecture/session-2/modern-application-requirements), for the needs that drive these shifts.
