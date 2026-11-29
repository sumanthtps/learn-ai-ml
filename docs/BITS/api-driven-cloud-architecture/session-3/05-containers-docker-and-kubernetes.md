---
id: bits-api-s3-containers
title: "Containers, Docker and Kubernetes"
sidebar_label: "5 · Containers and Kubernetes"
sidebar_position: 5
slug: /bits/api-driven-cloud-architecture/session-3/containers-docker-and-kubernetes
description: "Why containers exist, what Docker packages, how containers differ from virtual machines, and what Kubernetes does to run many containers, with a small orchestrator simulation."
tags: [bits, api, containers, docker, kubernetes]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS S1-26_AIMLCZG549, Cloud native applications

**In one line.** A container carries an application together with everything it needs, so it runs the same on any compatible host, and Kubernetes keeps many containers running as you asked.

:::tip Before you start
- You should know why microservices are deployed as separate units: [Microservices in depth](/docs/bits/api-driven-cloud-architecture/session-3/microservices-in-depth).
- You should know what GitOps and its tooling table are: [GitOps](/docs/bits/api-driven-cloud-architecture/session-3/gitops).
- Reading time about 20 minutes, plus 3 minutes for the demos.
- After this chapter you can explain what problem containers solve, describe the Docker image and container, contrast containers with virtual machines, and list what Kubernetes does.
:::

## In 30 seconds

Think of a singer who finds the microphone broken at one concert and the speakers broken at the next. He buys his own microphone and speakers and carries them everywhere. A container does that for software: the application brings its own libraries, runtime and settings, so the server it lands on cannot break it. Docker builds these packages. Kubernetes is the manager that starts, counts, restarts and updates hundreds of them, like a stage manager for the whole tour.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Dependency | Something the application needs to run: a library, package, runtime, config file | Flask for a Python web app |
| Container | A standard package holding code, runtime, system tools, libraries and settings | The login service and all it needs |
| Docker | A popular container technology: lightweight, portable, self-sufficient | `docker run app-name` |
| Image | A template with the application files and dependencies | The thing `docker build` makes |
| Virtual machine (VM) | A software-based computer running its own guest operating system | One VM per application |
| Hypervisor | Software that shares physical hardware among several VMs | Sits under the VMs |
| Orchestration | Coordinating and managing many containers | 10 login containers kept running |
| Kubernetes (K8s) | A container orchestration platform that deploys, scales and operates containers | Keep 5 order containers alive |
| Pod | The smallest deployable unit in Kubernetes, usually one main container | One order container in a pod |

## The big picture

Two ideas sit in this section. Containerisation packages one application. Orchestration manages many packages. Docker belongs to the first, Kubernetes to the second, and both are used in cloud-native architecture.

```mermaid
flowchart LR
  P["Problem:<br/>works on my laptop,<br/>fails on the server"] --> C["Container:<br/>app plus dependencies<br/>in one package"]
  C --> D["Docker:<br/>build, package, run"]
  D --> M["Many containers<br/>for many microservices"]
  M --> K["Kubernetes:<br/>deploy, scale, heal, update"]
```

## The idea in plain words

An application rarely runs alone. It leans on a language runtime, libraries, packages and config files. On the developer's laptop those are all installed, so everything works. On a fresh server one library may be missing, and the application fails. The code did not change. The environment did.

A container removes that gap by shipping the application with its environment. The server only has to be able to run containers.

## Worked example, step by step

Use a small Python web application that needs three things beyond its own code: a Python runtime, the Flask framework and a config file.

1. **Without containers.** Each server needs a Python runtime, Flask and the config file installed by hand. With 3 servers that is 3 runtimes + 3 Flask installs + 3 config files = 9 manual installs, and any one of them can differ.
2. **With a container.** Build one image that holds the code, the runtime, Flask and the config file. That is 1 build.
3. **Run it anywhere.** Each of the 3 servers runs `docker run app-name`. That is 3 identical starts from 1 image, so there is nothing to install by hand and nothing to drift.
4. **Scale it.** With Kubernetes, the food delivery application might need 10 login containers, 20 order containers, 5 payment containers and 6 delivery containers. That is 10 + 20 + 5 + 6 = 41 containers to keep alive. Counting and restarting 41 by hand is the job Kubernetes takes over.

In words: package once, run many times, and let a manager hold the count.

## The singer analogy

- A singer is invited to a concert. He goes there and the microphone does not work.
- He is invited to a second concert, where the speakers do not work.
- Even a talented singer cannot perform as expected when the venue's equipment fails.
- The singer now invests in his own microphone and speakers and takes them to whichever concert he goes to.
- This way the vagaries of the environment (microphone, speakers) are avoided. His setup is consistent and depends less on the equipment each venue provides.

```mermaid
flowchart TB
  A["Concert 1:<br/>microphone fails"] --> B["Concert 2:<br/>speakers fail"]
  B --> C["Singer buys own<br/>microphone and speakers"]
  C --> D["Every concert works:<br/>environment no longer matters"]
```

:::note Correction
The spoken version of the second concert was garbled in the recording. The course material states it plainly: at the second concert the speakers do not work.
:::

### Relating it to software

- Treat the singer as the application. The microphone and speakers are its **dependencies**.
- **A reader would ask: what are the dependencies of an application?** Libraries, packages, the programming language runtime, required packages, config files and specific versions.
- An application may work on a laptop because those dependencies are already installed there. Moved to another server, it may fail because one library is missing.
- Containers solve this by packaging the application together with all the dependencies it needs.
- That makes the application more portable across compatible environments, and it reduces environment-related problems.

## What are containers

- A software container is a standardised package of software.
- Everything needed for the software to run is inside the container.
- The software code, runtime, system tools, system libraries and settings are all inside a single container.
- Container-based deployment is favoured for microservices.

```mermaid
flowchart TB
  subgraph Container
    A[Software code]
    B[Runtime]
    C[System tools]
    D[System libraries]
    E[Settings]
  end
```

- **Example.** A Python web application needs a Python runtime, the Flask framework, some Python packages and config files.
  - Without containers, these dependencies must be installed manually on every deployment server.
  - With a container, the application and its dependencies are packaged into one container image, and that image runs the application in different environments.
- The container holds the source code, the language runtime and the required dependency libraries.
- A container shares the host operating system kernel instead of including a complete guest operating system. That is why it is called lightweight compared with a virtual machine.
- **Why containers suit microservices.** Each microservice can be packaged and deployed independently. The login service can be container A, the payment service container B and the order service container C. Each container holds the dependencies its own service requires.

## Docker

- Docker is a popular container technology.
- It is a lightweight, portable and self-sufficient container.
  - **Lightweight.** It uses fewer resources than a virtual machine, mainly because it shares the host operating system kernel.
  - **Portable.** The container image can be moved between compatible environments. For example, build an image on a development machine, push it to a registry and run it in the cloud.
  - **Self-sufficient.** The application and its dependencies are packaged together.

<Infographic src="/img/bits-api/s2-devops-docker-layers.png" alt="Layers from the bottom: infrastructure, operating system, Docker container engine, then several apps each with their own dependencies" caption="Read from the bottom up: all apps share the engine and the operating system, but each carries its own dependencies." />

- **Reading the figure.** Infrastructure is at the bottom, then the operating system, then the Docker container engine, then App I to App N, each with its own dependencies.

### Docker: a container to package software

<Infographic src="/img/bits-api/s3-containers-docker-package-slide69.png" alt="Three inputs, dependencies, binaries (a JAR file) and code (a Python file kept in Git), each with an arrow into one open box labelled application bundle, carrying the Docker whale" caption="Follow the three arrows into the box: dependencies, binaries and code become one application bundle." />

- Docker packages the software. The three inputs are code, binaries and dependencies, and the output is the application bundle.
  - **Code.** What the developer writes.
  - **Binaries.** Executable files and compiled components, for example a compiled Java application packed as a JAR, or a native library.
  - **Dependencies.** External libraries, packages and runtime components.
  - **Application bundle.** The collection of all of these that is required to execute the application.
- Docker packages all of these into an **image**.
  - A Docker image is a template that contains the application files and its dependencies.
  - A Docker container is the running instance created from that image.

```mermaid
flowchart LR
  S["Code, binaries,<br/>dependencies"] -->|"docker build -t app-name ."| I["Image<br/>(template)"]
  I -->|"docker run app-name"| R["Container<br/>(running instance)"]
  R -->|"docker ps"| L["List of<br/>running containers"]
```

- The three commands to remember:
  - `docker build -t app-name .` builds an image and names it.
  - `docker run app-name` runs a container from that image.
  - `docker ps` lists the containers.

:::note Added for this site
The commands above were not run on this machine, because no Docker engine was available while writing. They follow the standard Docker command line. The `.` at the end of `docker build` means "use the current folder as the build context".
:::

## Virtual machines versus containers

<Infographic src="/img/bits-api/s2-devops-vm-vs-container.png" alt="Left: containerised applications A to F on Docker over a host operating system over infrastructure. Right: three virtual machines, each with an application and a guest operating system, over a hypervisor over infrastructure" caption="Count the operating systems: one shared on the left, one per virtual machine on the right." />

- Both VMs and containers run applications, but they work differently.
- A **virtual machine** is a software-based computer that runs its own guest operating system.
  - It uses a **hypervisor** to share the physical hardware among multiple virtual machines.
  - Each VM contains its own application, libraries and guest operating system.
- A **container** packages the application and its dependencies, but it shares the host operating system. It does not need a complete guest operating system.
- Because the container shares the host OS kernel:
  - It is lightweight.
  - Its start-up time is faster.
  - It has more process-level isolation.
  - Its resource usage is lower.
- Because each VM has its own guest OS, its resource usage is always higher and its start-up time is slower.

```mermaid
flowchart TB
  subgraph VMs
    direction TB
    V1["VM: app + libraries + guest OS"]
    V2["VM: app + libraries + guest OS"]
    H["Hypervisor"]
    V1 --> H
    V2 --> H
    H --> HW1["Infrastructure"]
  end
  subgraph Containers
    direction TB
    C1["Container: app + libraries"]
    C2["Container: app + libraries"]
    E["Docker engine"]
    O["Host OS"]
    C1 --> E
    C2 --> E
    E --> O
    O --> HW2["Infrastructure"]
  end
```

| | Virtual machine | Container |
| --- | --- | --- |
| Operating system | One guest OS per VM | Shares the host OS kernel |
| Layer between app and hardware | Hypervisor | Container engine (Docker) |
| Start-up | Slower | Faster |
| Resource usage | Higher | Lower |
| Isolation | Whole machine | Process level |

:::note Added for this site
The course material states that containers are lighter, start faster and use fewer resources, but gives no sizes or timings. None were measured here, so this chapter prints no such numbers.
:::

## Kubernetes (K8s)

- Kubernetes is a container orchestration tool that manages applications and services available on a container platform like Docker.
- It was developed by Google labs and later donated to the CNCF (Cloud Native Computing Foundation).
- It is open source and written in Golang (Go).
- It manages the deployment, scaling and operation of application containers.
- **Orchestration** means coordinating and managing multiple containers.
  - A food delivery application may have 10 login service containers, 20 order service containers, 5 payment service containers and 6 delivery service containers.
  - Managing that many containers by hand would be very difficult. Kubernetes manages all of them automatically.

### What Kubernetes does

- **Deployment management.** It deploys containers according to the configuration you specify.
- **Scaling.** It increases or decreases the number of replicas (identical copies).
  - With normal traffic an application may run 5 replicas. If traffic suddenly rises it may need 10.
  - Scaling can be manual or automatic, based on whatever metrics are configured.
- **Self-healing.** If a container crashes, Kubernetes restarts or replaces it according to the workload configuration.
- **Load balancing.** It distributes traffic across the replicas of an application.
- **Rolling updates.** It replaces old application replicas with new ones.

```mermaid
flowchart LR
  W["You declare:<br/>order = 5 replicas"] --> K["Kubernetes compares<br/>wanted with running"]
  K -->|"fewer running"| S["Start more"]
  K -->|"more running"| T["Stop extra"]
  K -->|"a container crashed"| H["Replace it"]
  S --> K
  T --> K
  H --> K
```

### Pods, nodes and the cluster

- A **pod** is the smallest deployable unit in Kubernetes. A pod usually holds one main application container.
- A Kubernetes cluster has a control plane and worker nodes. The worker nodes hold the pods.
- Containers in a pod share networking and storage resources.

```mermaid
flowchart TB
  K["Kubernetes cluster<br/>(control plane)"] --> W1["Worker node 1"]
  K --> W2["Worker node 2"]
  W1 --> P1["Pod: login container"]
  W1 --> P2["Pod: payment container"]
  W2 --> P3["Pod: order container"]
  W2 --> P4["Pod: delivery container"]
```

### A reader would ask: how is uptime measured for virtual machines and for containers?

- Uptime means availability: how much of the time something is available.
- **Virtual machine.** If a VM is observed for 100 hours and is down for 2, uptime is 98 hours, which is 98 percent.
  - The question is whether the VM is running, reachable and responding correctly, including when it boots, shuts down or fails.
- **Container.** The question moves to the status of each container and the health of the application.
  - If an application has four container replicas and three are healthy while one fails, the application is still available. That is its uptime.
  - How long each container stays healthy, and how long the application is accessible and functioning for users, are both considered.
- So the metric changes from how long the hardware is running to how long the service is available as an application. The base of the metric changes.

```mermaid
flowchart LR
  Q["Uptime question"] --> V["VM:<br/>is the machine running<br/>and reachable?"]
  Q --> C["Container:<br/>is each container healthy<br/>and is the app serving users?"]
  V --> VA["Measured on the machine"]
  C --> CA["Measured on the application"]
```

:::tip What is examined
Remember the contrast: a VM carries its own guest operating system and uses a hypervisor, a container shares the host kernel and is lighter and faster to start. Expect to name what Docker packages (code, binaries, dependencies), the difference between an image and a container, and the Kubernetes functions: deployment, scaling, self-healing, load balancing and rolling updates.
:::

## Code you can run

Both demos use only the Python standard library and run offline. They were run with Python 3 on 21 November 2026.

The first demo is a small stand-in for what Kubernetes does. It keeps a declared count of pods per service on two worker nodes. It is a simulation of the idea, not the real Kubernetes, which runs the same compare-and-fix loop against real containers. We use it to see deployment, self-healing and scaling in numbers.

```python
import itertools

counter = itertools.count(1)

class Cluster:
    def __init__(self, nodes):
        self.nodes = {n: [] for n in nodes}

    def start(self, service):
        node = min(self.nodes, key=lambda n: len(self.nodes[n]))
        pod = service + "-" + str(next(counter))
        self.nodes[node].append(pod)
        return pod

    def pods(self, service):
        return [p for pods in self.nodes.values() for p in pods if p.startswith(service + "-")]

    def kill(self, pod):
        for pods in self.nodes.values():
            if pod in pods:
                pods.remove(pod)

    def stop_one(self, service):
        self.kill(self.pods(service)[0])

def reconcile(cluster, desired):
    started, stopped = [], []
    for service, want in desired.items():
        while len(cluster.pods(service)) < want:
            started.append(cluster.start(service))
        while len(cluster.pods(service)) > want:
            victim = cluster.pods(service)[0]
            cluster.kill(victim)
            stopped.append(victim)
    return started, stopped

def show(title, cluster, started=(), stopped=()):
    print(title)
    print("  started:", list(started), "stopped:", list(stopped))
    for node, pods in cluster.nodes.items():
        print("  %-7s %s" % (node, pods))

cluster = Cluster(["node-1", "node-2"])
desired = {"login": 2, "order": 3}
show("1 deploy", cluster, *reconcile(cluster, desired))

cluster.kill(cluster.pods("order")[1])
print("2 crash: order has", len(cluster.pods("order")), "pod(s) left")
show("3 self-healing", cluster, *reconcile(cluster, desired))

desired["order"] = 5
show("4 scale up to 5", cluster, *reconcile(cluster, desired))

desired["order"] = 2
show("5 scale down to 2", cluster, *reconcile(cluster, desired))

total = sum(len(p) for p in cluster.nodes.values())
print("total pods:", total, "available order pods:", len(cluster.pods("order")))
```

Output:

```text
1 deploy
  started: ['login-1', 'login-2', 'order-3', 'order-4', 'order-5'] stopped: []
  node-1  ['login-1', 'order-3', 'order-5']
  node-2  ['login-2', 'order-4']
2 crash: order has 2 pod(s) left
3 self-healing
  started: ['order-6'] stopped: []
  node-1  ['login-1', 'order-3', 'order-6']
  node-2  ['login-2', 'order-4']
4 scale up to 5
  started: ['order-7', 'order-8'] stopped: []
  node-1  ['login-1', 'order-3', 'order-6', 'order-8']
  node-2  ['login-2', 'order-4', 'order-7']
5 scale down to 2
  started: [] stopped: ['order-3', 'order-6', 'order-8']
  node-1  ['login-1']
  node-2  ['login-2', 'order-4', 'order-7']
total pods: 4 available order pods: 2
```

- **Reading the output**
  - Step 1 starts 2 login and 3 order pods. The least busy node takes each new pod, so node-1 gets 3 and node-2 gets 2.
  - Step 2 kills one order pod. Only 2 remain, so the declared count of 3 is broken.
  - Step 3 starts exactly one new pod, `order-6`. That is self-healing: the manager notices the gap and fills it.
  - Step 4 changes the declared count to 5, so 2 more start. Step 5 changes it to 2, so 3 stop.
  - A wrong result would be an extra start in step 3, which would mean the loop acts without comparing first.
- **Line by line**
  - `min(self.nodes, key=lambda n: len(self.nodes[n]))` picks the node with the fewest pods, a simple form of placement.
  - `reconcile` uses `while` loops, so it fixes any size of gap in one call, up or down.
  - `desired` is the only thing you edit. Nothing in the code says how to scale, only what the end state is.

:::note What this demo does not show
It has no real containers, no health checks and no networking. It shows only the count-matching idea behind deployment, scaling and self-healing.
:::

The second demo turns the uptime example into numbers: 98 hours of 100 for a VM, and 3 healthy replicas of 4 for an application.

```python
vm_total_hours = 100
vm_down_hours = 2
vm_uptime = vm_total_hours - vm_down_hours
print("VM uptime hours:", vm_uptime)
print("VM availability: %.1f%%" % (100 * vm_uptime / vm_total_hours))

replicas = {"web-1": True, "web-2": True, "web-3": True, "web-4": False}
healthy = [name for name, ok in replicas.items() if ok]
print("healthy replicas:", len(healthy), "of", len(replicas))
print("application available:", len(healthy) >= 1)
print("replica health: %.0f%%" % (100 * len(healthy) / len(replicas)))

replicas = {name: False for name in replicas}
print("all replicas down, application available:", any(replicas.values()))
```

Output:

```text
VM uptime hours: 98
VM availability: 98.0%
healthy replicas: 3 of 4
application available: True
replica health: 75%
all replicas down, application available: False
```

- **Reading the output**
  - The VM was down 2 hours of 100, so uptime is 98 hours, or 98.0 percent.
  - With 3 of 4 replicas healthy, the application is still available. Replica health is 75 percent, but availability is a yes.
  - Only when every replica is down is the application unavailable.
- **Line by line**
  - `len(healthy) >= 1` is the application-level test: one healthy replica is enough to serve users.
  - The last two lines mark all replicas unhealthy and use `any(...)` to confirm the application is then down.

## Common mistakes

- **Thinking a container is a small virtual machine.** It feels right because both isolate applications. A container shares the host operating system kernel, while a VM carries its own guest operating system under a hypervisor. Think of a container as a package, not a machine.
- **Confusing an image with a container.** Both appear in the same commands. The image is the template. The container is the running instance made from it.
- **Assuming "it works on my laptop" means it works everywhere.** The laptop quietly holds installed dependencies. Package them in the container so the server needs nothing but the container engine.
- **Measuring container uptime like VM uptime.** Counting machine hours feels familiar. For containers, measure application health: three healthy replicas out of four still means the application is up.
- **Treating Docker and Kubernetes as rivals.** Docker builds and runs a container. Kubernetes manages many containers. They work together in cloud-native architecture.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> What problem does the singer analogy illustrate, and what is the fix?</summary>

The performance depends on the venue's microphone and speakers, which can fail. The fix is to bring your own. For software, the environment's libraries and runtime are the venue, and a container brings its own.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Name the three properties of Docker.</summary>

Lightweight (it shares the host kernel and uses fewer resources than a VM), portable (the image moves between compatible environments) and self-sufficient (the application and dependencies are packaged together).

</details>

<details>
<summary><strong>Q3 (Easy).</strong> What is the difference between a Docker image and a Docker container?</summary>

The image is a template holding the application files and dependencies. The container is a running instance created from that image.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Give two reasons a container starts faster and uses fewer resources than a virtual machine.</summary>

A container shares the host operating system kernel, so it has no complete guest operating system to boot or hold in memory. A VM carries its own guest OS and runs on a hypervisor, so its start-up is slower and its resource usage higher.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> An application runs 4 container replicas and one fails. Is it down? How does this differ from a VM?</summary>

No. Three healthy replicas keep it available. For containers the metric follows application health and the status of each container. For a VM it follows whether the machine is running, reachable and responding.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> List the five things Kubernetes does for containers.</summary>

Deployment management, scaling (manual or automatic), self-healing, load balancing and rolling updates.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> In the simulation, the declared order count is 3 and one pod is killed. Why does the code start exactly one pod, not three?</summary>

It compares the declared count with the running count first. Two are running and three are wanted, so the gap is one. Acting without comparing would start too many.

</details>

## Go deeper

- Kubernetes project documentation on pods and workloads, for the real objects behind the demo. Not opened while writing this chapter, so check the current version before relying on details.
- Docker documentation on images and containers, for the full command reference. Not opened while writing this chapter.
- The tooling table in [GitOps](/docs/bits/api-driven-cloud-architecture/session-3/gitops) lists Docker Hub, AWS ECR and GHCR (the container registries), Helm and Kubernetes in context.

## Check yourself

- I can explain the singer analogy and map the singer, microphone and speakers to the application and its dependencies.
- I can list what a container holds: code, runtime, system tools, system libraries and settings.
- I can say what Docker packages and tell an image from a container.
- I can state the three Docker commands and what each does.
- I can contrast a VM (guest OS, hypervisor) with a container (shared host kernel).
- I can name what Kubernetes does and what a pod is.
- I can explain how uptime is measured differently for VMs and containers.

## What comes next in the course

- Sessions 1 to 3 are the basics: cloud, microservices, serverless, DevOps, GitOps and containers.
- From the fourth session the course moves to the API-driven part: APIs for machine learning and LSTMs.
- Later come APIs for NLP, computer vision and speech recognition, then small and large language models.
- RAG models are in the tenth and eleventh sessions.
- The last topics are APIs for IoT and data analytics.

## Where to go next

- Previous: [GitOps](/docs/bits/api-driven-cloud-architecture/session-3/gitops), where Git holds the wanted state that Kubernetes then makes real.
- Related: [Microservices in depth](/docs/bits/api-driven-cloud-architecture/session-3/microservices-in-depth), the reason each service gets its own container.
- Related: [Serverless and Lambda](/docs/bits/api-driven-cloud-architecture/session-3/serverless-and-lambda), the other way to run a service without managing servers.
