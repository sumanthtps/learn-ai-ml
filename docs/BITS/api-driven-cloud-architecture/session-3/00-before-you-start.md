---
id: bits-api-s3-prereqs
title: "Before you start: microservices, serverless, DevOps, GitOps and containers"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/api-driven-cloud-architecture/session-3/before-you-start
description: "Plain-language background on Git, pipelines, environments, declared state, virtual machines versus containers and images, plus a refresher of session 2, so the 21 November class holds no surprises."
tags: [bits, prerequisites]
---

**In one line.** This page explains, in simple words and with small numbers, the ideas that session 3 takes for granted, and refreshes the ideas from session 2 that it builds on.

:::tip Before you start
- Reading time: about 25 minutes. Session 2 helps, but the refreshers below are enough.
- After this page you can say what Git and a pipeline are, tell a virtual machine from a container, and explain "desired state" against "actual state".
- After this page you can also say in one sentence what a monolith, a microservice and a serverless function are.
:::

:::note Added for this site
The background on this page is added to support the session. It is not class material, and the session chapters do not repeat it.
:::

## What the session builds on

Session 3 goes deeper into microservices and serverless, then asks how changes reach users safely and automatically: DevOps, CI/CD, GitOps and containers. Each topic leans on one or two simple ideas.

```mermaid
flowchart LR
  S2A["Session 2: monolith<br/>and microservices"] --> M["Microservices<br/>in depth"]
  S2B["Session 2: serverless<br/>and state"] --> L["Serverless<br/>and Lambda"]
  G["Git and<br/>version control"] --> D["DevOps<br/>and CI/CD"]
  P["Pipelines and<br/>environments"] --> D
  D --> O["GitOps"]
  DS["Declared and<br/>actual state"] --> O
  V["VM versus<br/>container"] --> C["Containers, Docker<br/>and Kubernetes"]
  O --> C
```

| Prerequisite | One line | Where it is taught |
| --- | --- | --- |
| Monolith and microservices | One unit against many small services | [Monolithic and microservices architecture](/docs/bits/api-driven-cloud-architecture/session-2/monolith-and-microservices) |
| Serverless and state | Code that runs on an event and keeps nothing | [Serverless computing](/docs/bits/api-driven-cloud-architecture/session-2/serverless-computing) |
| Cloud-native | Built for the cloud, not just hosted there | [Cloud-enabled, cloud-based and cloud-native applications](/docs/bits/api-driven-cloud-architecture/session-2/cloud-enabled-based-and-native) |
| Git and version control | A kept history of every change | General background |
| Pipelines and environments | Automatic steps, and places to try a change | General background |
| Virtual machine and container | Two ways to package an application | General background |
| Declared and actual state | What you asked for against what exists | General background |

## Git and version control

**In simple words.** **Git** is a tool that records every change to a set of files, like a book whose every earlier edition is kept. Each saved change is a **commit**. You can see who changed what, and go back to any earlier version. A **repository** (repo) is the folder with its whole history. A **branch** is a side copy where you try a change without touching the main line. A **merge** brings the branch back in.

**A tiny example.** A file has three commits.

```text
v1  created the order service
v2  added payment
v3  broke the checkout
```

You go back to v2 and checkout works again. Now two people work at once. Asha branches to add discounts. Ravi branches to fix a typo. Both merge into `main`, the shared line. Neither saw the other's work until the merge, and the history still shows 3 + 2 = 5 commits, each with its author.

**Why this session needs it.** [DevOps and CI/CD](/docs/bits/api-driven-cloud-architecture/session-3/devops-and-ci-cd) starts every pipeline from a commit, and [GitOps](/docs/bits/api-driven-cloud-architecture/session-3/gitops) keeps the whole system's description in a repository.

**Check yourself.** Why is it safe to try a risky change on a branch?

<details>
<summary><strong>Answer.</strong></summary>

The main line is untouched until you merge, and you can drop the branch if the change fails.

</details>

## Pipelines and automation

**In simple words.** A **pipeline** is a fixed series of automatic steps, like a car-wash line. Each step runs after the last, and a failure stops the line. Automation matters because a person repeating the same ten steps by hand will sooner or later skip one.

**A tiny example.** A pipeline runs `build`, then `test`, then `deploy`.

| Case | build | test | deploy | Result |
| --- | --- | --- | --- | --- |
| All good | pass | pass | runs | New version live |
| A test fails | pass | fail | never runs | Old version stays live |
| The build fails | fail | never runs | never runs | Old version stays live |

If each step takes 2 minutes, a good run takes $3 \times 2 = 6$ minutes and a failed build stops after 2.

**Why this session needs it.** The pipeline is the centre of [DevOps and CI/CD](/docs/bits/api-driven-cloud-architecture/session-3/devops-and-ci-cd), and [Microservices in depth](/docs/bits/api-driven-cloud-architecture/session-3/microservices-in-depth) gives each service its own pipeline.

**Check yourself.** In a pipeline of build, test and deploy, what happens to deploy if test fails?

<details>
<summary><strong>Answer.</strong></summary>

It never runs, so users keep the old version.

</details>

## Environments: development, staging and production

**In simple words.** Software is tried in stages, like a play that has a rehearsal before opening night. **Development** is where developers work. **Staging** is a copy built to resemble the real thing, used for a last check. **Production** is the live system real users see.

**A tiny example.** A payment change passes its tests in development. In staging, a fake order is placed and fails because the staging database is missing one column. Fixing it there costs a few minutes. Finding the same fault in production would mean failed real payments.

**Why this session needs it.** Delivery and deployment in [DevOps and CI/CD](/docs/bits/api-driven-cloud-architecture/session-3/devops-and-ci-cd) differ in how a change moves from staging to production.

**Check yourself.** Why test in staging when development tests passed?

<details>
<summary><strong>Answer.</strong></summary>

Staging resembles production, so it can show faults that the developer's own machine hides.

</details>

## Virtual machine and container

**In simple words.** An **operating system** (OS) is the base software, such as Linux, that runs a computer. A **virtual machine** (VM) is a pretend computer with its own full OS, like a flat in a building with its own kitchen. A **container** shares the host's OS and carries only the application and what it needs, like a room in a shared flat. It is lighter and starts faster.

**A tiny example.** Suppose an OS copy takes 2 GB and each application takes 0.5 GB. These are made-up sizes, only to show the idea.

| Packaging | Calculation | Total |
| --- | --- | --- |
| 3 VMs | $3 \times (2 + 0.5)$ | 7.5 GB |
| 3 containers on one shared OS | $2 + 3 \times 0.5$ | 3.5 GB |

**Why this session needs it.** [Containers, Docker and Kubernetes](/docs/bits/api-driven-cloud-architecture/session-3/containers-docker-and-kubernetes) compares the two in detail.

**Check yourself.** What does a container share with its neighbours that a VM does not?

<details>
<summary><strong>Answer.</strong></summary>

The host operating system.

</details>

## Image and container: recipe and cake

**In simple words.** An application can work on one laptop and fail on another because a library differs. A **container image** is a sealed package holding the application and everything it needs, like a recipe card with all ingredients listed. A **container** is a running copy made from the image, like a cake baked from the recipe. One image can start many containers.

**A tiny example.** You build one image of the order service. You start it 3 times, so you have 1 image and 3 containers. Remove one container and the image is still there, so you can start another in seconds.

**Why this session needs it.** Docker is the common tool that builds images and runs containers in [Containers, Docker and Kubernetes](/docs/bits/api-driven-cloud-architecture/session-3/containers-docker-and-kubernetes).

**Check yourself.** If you start the same image five times, how many images and how many containers do you have?

<details>
<summary><strong>Answer.</strong></summary>

One image and five containers.

</details>

## Declared state and actual state

**In simple words.** **Declarative** means you write down what you want, not the steps to get there. "Three copies of the web app should run" is declarative. "Start a copy, then another, then another" is step by step. The wanted result is the **desired state**. What really runs now is the **actual state**. A **reconcile** loop compares the two and fixes any gap.

**A tiny example.** Desired: 3 copies. Actual: 2, because one crashed.

1. Compare: 3 wanted, 2 running, gap of 1.
2. Start 1 copy.
3. Compare again: 3 wanted, 3 running, gap of 0. Done.

Like a thermostat: you set 21 degrees, and it keeps heating or cooling until the room matches.

**Why this session needs it.** [GitOps](/docs/bits/api-driven-cloud-architecture/session-3/gitops) keeps the desired state in Git, and Kubernetes in [Containers, Docker and Kubernetes](/docs/bits/api-driven-cloud-architecture/session-3/containers-docker-and-kubernetes) runs the reconcile loop.

**Check yourself.** Desired is 5 copies and 3 are running. What does a reconcile loop do?

<details>
<summary><strong>Answer.</strong></summary>

It starts 2 more, because the gap is 5 - 3 = 2.

</details>

## Refresher: monolith and microservices

**In simple words.** A **monolith** is one deployable unit holding users, orders and payments together, like one big shop. **Microservices** split that into small services, one per business capability, each with its own data and often its own team, like a street of specialist shops. An API gateway is the one entry point that routes each request.

**A tiny example.** Payments are 10% of the traffic on a sale day, and each copy handles 250 requests a second. For 3,000 requests a second, payments need $300 / 250 = 1.2$, so 2 copies. A monolith must copy everything: $3,000 / 250 = 12$ whole copies. Microservices copy only the busy part.

**Why this session needs it.** [Microservices in depth](/docs/bits/api-driven-cloud-architecture/session-3/microservices-in-depth) continues from session 2's [Monolithic and microservices architecture](/docs/bits/api-driven-cloud-architecture/session-2/monolith-and-microservices).

**Check yourself.** Why does a monolith have to be scaled as a whole?

<details>
<summary><strong>Answer.</strong></summary>

It is one deployable unit, so the busy module cannot be copied alone.

</details>

## Refresher: serverless and state

**In simple words.** **Serverless** means you run code without managing servers. A function starts when an event arrives, such as a file upload or an HTTP request, and you pay while it runs. A function is **stateless**: it remembers nothing between calls, so any facts live in a database. A **cold start** is the extra delay when a new container must start for the first request after a quiet period.

**A tiny example.** A photo is uploaded, which triggers a function that makes a thumbnail and stores it. Ten photos arrive at once, so ten functions can run side by side, and none needs to know about the others.

**Why this session needs it.** [Serverless computing and AWS Lambda](/docs/bits/api-driven-cloud-architecture/session-3/serverless-and-lambda) builds on [Serverless computing](/docs/bits/api-driven-cloud-architecture/session-2/serverless-computing) from session 2.

**Check yourself.** Why is it safe to run ten copies of a stateless function?

<details>
<summary><strong>Answer.</strong></summary>

None of them holds private memory, so any copy can answer any request.

</details>

## Refresher: cloud-native

**In simple words.** Cloud-native is about how an application is built and run, not only where. A shop moved unchanged onto rented servers is cloud-based. A shop redesigned as small services in containers, delivered by automatic pipelines, is cloud-native. Session 2 named four shifts: monolith to microservices, on-premises to cloud, virtual machines to containers, and traditional to cloud-native CI/CD. Session 3 digs into the last three.

**Why this session needs it.** The whole of session 3 is the detail behind these shifts. Read [Cloud-enabled, cloud-based and cloud-native applications](/docs/bits/api-driven-cloud-architecture/session-2/cloud-enabled-based-and-native) if the four shifts are not fresh.

**Check yourself.** Is a monolith moved unchanged onto EC2 cloud-native?

<details>
<summary><strong>Answer.</strong></summary>

No. It is cloud-based. Cloud-native needs the application to be built and delivered in the cloud way.

</details>

## Words you will meet in this session

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Commit | One saved change in Git | "Added payment" |
| Branch | A side copy of the code for a change | Discounts branch |
| Pipeline | Automatic steps that deliver a change | Build, test, deploy |
| CI/CD | Automatic build, test and release | Push, test, deploy |
| Staging | A copy of production for a last check | A fake order placed before release |
| Production | The live system real users see | The shop on sale day |
| DevOps | Development and operations working as one, with automation | One team builds and runs the payment service |
| GitOps | Git holds the wanted state and automation matches it | Edit a file, the cluster follows |
| Desired state | What you declared you want | 3 copies |
| Actual state | What really runs | 2 copies |
| Container image | A sealed package of an application and what it needs | The order service package |
| Container | A running copy of an image | One of three order services |
| Docker | A common tool to build images and run containers | `docker run` |
| Kubernetes | A tool that runs and scales containers | Keeps 3 copies running |
| Cold start | Extra delay when a new container must start | Slow first request after a quiet period |
| Vendor lock-in | Your design depends on one provider | Code written around one function service |

## Quick self-test

<details>
<summary><strong>Q1.</strong> What does a pipeline do when a test step fails?</summary>

It stops, so later steps such as deploy do not run.

</details>

<details>
<summary><strong>Q2.</strong> What does a Git history give you?</summary>

Every earlier version, who changed what, and a way to go back.

</details>

<details>
<summary><strong>Q3.</strong> Why is a container lighter than a virtual machine?</summary>

It shares the host's operating system instead of carrying its own.

</details>

<details>
<summary><strong>Q4.</strong> What is the difference between an image and a container?</summary>

An image is the sealed package. A container is a running copy made from it.

</details>

<details>
<summary><strong>Q5.</strong> What does a reconcile loop do?</summary>

It compares desired state with actual state and closes the gap.

</details>

<details>
<summary><strong>Q6.</strong> What does GitOps keep in Git?</summary>

The declared wanted state of the system. Automation makes reality match it.

</details>

<details>
<summary><strong>Q7.</strong> Why does each microservice get its own pipeline?</summary>

One team can build, test and deploy its service without waiting for the others.

</details>

<details>
<summary><strong>Q8.</strong> What is a cold start?</summary>

The delay when a new container must start for a function that was idle.

</details>

## Start here

- First chapter: [Microservices in depth](/docs/bits/api-driven-cloud-architecture/session-3/microservices-in-depth)
- One-page summary of the whole session: [Session 3 cheatsheet](/docs/bits/api-driven-cloud-architecture/session-3/cheatsheet)
- Previous class: [Session 2, before you start](/docs/bits/api-driven-cloud-architecture/session-2/before-you-start)
