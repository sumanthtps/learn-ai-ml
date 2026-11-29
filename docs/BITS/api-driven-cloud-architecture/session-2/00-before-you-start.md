---
id: bits-api-s2-prereqs
title: "Before you start: requirements, cloud-native, microservices and serverless"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/api-driven-cloud-architecture/session-2/before-you-start
description: "Plain-language background on servers, uptime, load balancing, state, virtual machines and containers, plus a refresher of session 1, so the 31 October class holds no surprises."
tags: [bits, prerequisites]
---

**In one line.** This page explains, in simple words and with small numbers, the ideas that session 2 takes for granted and refreshes the two or three ideas from session 1 that it leans on.

:::tip Before you start
- Reading time: about 20 minutes. Session 1 helps but the refreshers below are enough.
- After this page you can explain what a server, a load balancer and a container are, and work out how much downtime a percentage allows.
- After this page you can also say what "stateless" means and why a container is lighter than a virtual machine.
:::

:::note Added for this site
The background on this page is added to support the session. It is not class material, and the session chapters do not repeat it.
:::

## What the session builds on

Session 2 asks how big applications such as a streaming service or a sale-day shop are built so they stay up. The answer rests on a few simple ideas about servers, scaling and packaging.

```mermaid
flowchart LR
  A["Servers and the cloud"] --> Q["Modern application<br/>requirements"]
  B["Uptime percentages"] --> Q
  C["Load balancer and scaling"] --> M["Monolith and<br/>microservices"]
  S1["Session 1: APIs and HTTP"] --> M
  D["State and databases"] --> SL["Serverless"]
  S2["Session 1: sync, async, queues"] --> SL
  E["Virtual machine and container"] --> CN["Cloud-native"]
  Q --> CN
  M --> CN
```

| Prerequisite | One line | Where it is taught |
| --- | --- | --- |
| Servers, data centres and the cloud | Rented computers instead of owned ones | General background |
| Uptime percentages | How much downtime a percentage allows | General background |
| Load balancer and scaling out | Share requests across copies | General background |
| APIs and HTTP | A contract and a request and response | [What is an API](/docs/bits/api-driven-cloud-architecture/session-1/api-basics) |
| Synchronous, asynchronous, queues | Wait, or carry on and be told later | [What is an API](/docs/bits/api-driven-cloud-architecture/session-1/api-basics) |
| State and databases | Where facts are remembered | General background |
| Virtual machine and container | Two ways to package an application | General background |

## Servers, data centres and the cloud

**In simple words.** A server is just a computer that answers requests all day. A **data centre** is a building full of them. **On-premises** means you own and look after the machines yourself, like owning a car. The **cloud** means you rent machines from a provider by use, like taking a taxi.

**A tiny example.** Say a shop needs a server for a one-hour sale each day.

- Owned: the machine sits there for 24 hours and works for 1 hour, so it is busy $1/24$, about 4% of the time.
- Rented by the hour: you pay for 1 hour and give the rest back.

**Why this session needs it.** The shift from on-premises to the cloud is one of the four shifts in [Cloud-enabled, cloud-based and cloud-native applications](/docs/bits/api-driven-cloud-architecture/session-2/cloud-enabled-based-and-native).

**Check yourself.** Which one is on-premises: a server in your own office, or a rented one in a provider's region?

<details>
<summary><strong>Answer.</strong></summary>

The server in your own office. The rented one is cloud.

</details>

## Uptime percentages

**In simple words.** Availability says how much of the time a service works. A shop open 99 days out of 100 sounds good, but the one closed day might be the sale day. Small differences in the percentage mean big differences in downtime.

**A tiny example.** A year has $365 \times 24 \times 60 = 525,600$ minutes.

| Availability | Allowed downtime per year |
| --- | --- |
| 99% | 5,256 minutes, about 3.65 days |
| 99.9% | 525.6 minutes, about 8.76 hours |
| 99.99% | 52.56 minutes |

Each extra 9 cuts the allowed downtime to a tenth.

**Why this session needs it.** Zero downtime and availability are central to [Modern application requirements](/docs/bits/api-driven-cloud-architecture/session-2/modern-application-requirements).

**Check yourself.** How many minutes of downtime a year does 99.9% allow?

<details>
<summary><strong>Answer.</strong></summary>

525.6 minutes, which is 0.1% of $525,600$.

</details>

## Load balancer and scaling out

**In simple words.** Picture a supermarket with several checkouts and one person at the door pointing each customer to a short queue. That person is the **load balancer**. **Scaling out** means opening more checkouts (more copies of the application). Scaling up means buying one bigger machine, which has a limit.

**A tiny example.** Each copy handles 250 requests a second.

1. Four copies handle $4 \times 250 = 1,000$ requests a second.
2. A sale sends 3,000 requests a second.
3. You need $3,000 / 250 = 12$ copies, and the load balancer spreads the requests across them.
4. When the sale ends, the extra copies are removed. Doing this automatically is called auto scaling.

**Why this session needs it.** Both sale-day case studies in [Monolithic and microservices architecture](/docs/bits/api-driven-cloud-architecture/session-2/monolith-and-microservices) use load balancing and auto scaling.

**Check yourself.** One copy handles 100 requests a second. How many copies for 450 requests a second?

<details>
<summary><strong>Answer.</strong></summary>

Five, because $450 / 100 = 4.5$ and you cannot run half a copy.

</details>

## Refresher: APIs and HTTP

**In simple words.** An API is a contract that lets one program ask another for something, like a menu at a restaurant. Over HTTP, the client sends a request, such as `GET /orders/123`, and the server sends a response with a status code such as `200` (fine) or `404` (not found).

**A tiny example.** The food app asks the order service.

```text
GET /orders/123
```

```json
{"id": 123, "status": "preparing"}
```

**Why this session needs it.** Services, gateways and functions in [Monolithic and microservices architecture](/docs/bits/api-driven-cloud-architecture/session-2/monolith-and-microservices) all talk through such requests. Session 1 teaches it in [HTTP APIs and OpenAPI](/docs/bits/api-driven-cloud-architecture/session-1/http-apis-and-openapi).

**Check yourself.** What does an API gateway receive, and from whom?

<details>
<summary><strong>Answer.</strong></summary>

It receives the clients' requests and routes each one to the right service.

</details>

## Refresher: synchronous, asynchronous and queues

**In simple words.** A synchronous call waits for the reply. An asynchronous call carries on, and the result arrives later. A **queue** is a line of messages waiting to be handled, so a busy service is not flooded. A function in session 2 is often started by such an event.

**A tiny example.** An order is placed.

1. The order service puts "order 123 created" on a queue and returns at once.
2. The kitchen service takes messages off the queue when it has time.
3. If the kitchen is slow, the queue grows but the order service is never blocked.

**Why this session needs it.** Triggers in [Serverless computing](/docs/bits/api-driven-cloud-architecture/session-2/serverless-computing) are events. The full teaching is in [What is an API](/docs/bits/api-driven-cloud-architecture/session-1/api-basics).

**Check yourself.** Why does a queue protect a slow service?

<details>
<summary><strong>Answer.</strong></summary>

Messages wait in line instead of arriving all at once, so the service handles them at its own pace.

</details>

## State and databases

**In simple words.** **State** is what a program remembers between two requests, like a waiter who remembers your earlier order. A **stateless** program remembers nothing and gets all it needs from each request or from a database. A **database** is the shared notebook where facts are kept safely.

**A tiny example.** A counter function adds 1 each time it is called.

| Where the count lives | Call 1 | Call 2 | Call 3 | Problem |
| --- | --- | --- | --- | --- |
| In the function's memory | 1 | 2 | 3 | Lost if another copy answers or the copy is removed |
| In a database | 1 | 2 | 3 | None: every copy reads the same notebook |

**Why this session needs it.** Functions in [Serverless computing](/docs/bits/api-driven-cloud-architecture/session-2/serverless-computing) are stateless, so data lives in a database.

**Check yourself.** Why is it safe to run ten copies of a stateless function?

<details>
<summary><strong>Answer.</strong></summary>

None of them holds private memory, so any copy can answer any request.

</details>

## Virtual machine and container

**In simple words.** An **operating system** (OS) is the base software, such as Linux, that runs a computer. A **virtual machine** (VM) is a pretend computer with its own full OS, like a flat in a building with its own kitchen. A **container** shares the host's OS and carries only the application and what it needs, like a room in a shared flat. It is lighter and starts faster.

**A tiny example.** Suppose an OS copy takes 2 GB and each application takes 0.5 GB. This is a made-up size, only to show the idea.

| Packaging | Calculation | Total |
| --- | --- | --- |
| 3 VMs | $3 \times (2 + 0.5)$ | 7.5 GB |
| 3 containers on one shared OS | $2 + 3 \times 0.5$ | 3.5 GB |

**Why this session needs it.** The move from virtual machines to containers is one of the four shifts in [Cloud-enabled, cloud-based and cloud-native applications](/docs/bits/api-driven-cloud-architecture/session-2/cloud-enabled-based-and-native). Session 3 returns to containers in [Containers, Docker and Kubernetes](/docs/bits/api-driven-cloud-architecture/session-3/containers-docker-and-kubernetes).

**Check yourself.** What does a container share with its neighbours that a VM does not?

<details>
<summary><strong>Answer.</strong></summary>

The host operating system.

</details>

## Words you will meet in this session

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Downtime | Time when an application is unavailable | A bank app offline during an update |
| Latency | Delay between a request and its response | Video buffering |
| Monolith | All functions in one deployable unit | Users, orders and payments together |
| Microservice | A small service for one business capability | A payment service with its own database |
| API gateway | One entry point that routes requests | The client calls one URL |
| Cloud-native | Built to run well in the cloud | Containers and serverless functions |
| Serverless | Running code without managing servers | A function that runs when an image arrives |
| Cold start | Extra delay when a new container must start | Slow first request after a quiet period |
| Pipeline | A fixed series of automatic steps that delivers a change | Build, test, deploy; each service has its own |
| Container | An application plus what it needs, sharing the host OS | Starts in seconds |
| Vendor lock-in | Your design depends on one provider | Code written around one function service |

## Quick self-test

<details>
<summary><strong>Q1.</strong> What does 99.99% availability allow in a year?</summary>

About 52.56 minutes of downtime.

</details>

<details>
<summary><strong>Q2.</strong> What does a load balancer do?</summary>

It spreads incoming requests across several copies of an application.

</details>

<details>
<summary><strong>Q3.</strong> Why does a monolith have to be scaled as a whole?</summary>

It is one deployable unit, so the busy module cannot be copied alone.

</details>

<details>
<summary><strong>Q4.</strong> What does stateless mean?</summary>

The program remembers nothing between requests. Facts live in a database.

</details>

<details>
<summary><strong>Q5.</strong> Why is a container lighter than a virtual machine?</summary>

It shares the host's operating system instead of carrying its own.

</details>

<details>
<summary><strong>Q6.</strong> What does a trigger do for a function?</summary>

It is the event, such as a file upload or an HTTP request, that starts the function.

</details>

<details>
<summary><strong>Q7.</strong> What is the difference between a queue and a direct synchronous call?</summary>

A queue lets the sender carry on while messages wait. A direct call makes the sender wait for the reply.

</details>

## Start here

- First chapter: [Modern application requirements](/docs/bits/api-driven-cloud-architecture/session-2/modern-application-requirements)
- One-page summary of the whole session: [Session 2 cheatsheet](/docs/bits/api-driven-cloud-architecture/session-2/cheatsheet)
- Next class: [Session 3, before you start](/docs/bits/api-driven-cloud-architecture/session-3/before-you-start)
