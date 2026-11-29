---
id: bits-api-s2-devops-containers
title: "DevOps, CI/CD, GitOps and containers"
sidebar_label: "5 · DevOps and containers"
sidebar_position: 5
slug: /bits/api-driven-cloud-architecture/session-2/devops-gitops-containers
description: "Why DevOps exists, continuous integration and delivery, GitOps, containers, Docker and Kubernetes, with a toy pipeline and a GitOps reconcile loop."
tags: [bits, api, devops, gitops, containers]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** DevOps joins development and operations through automation, GitOps keeps the wanted state in Git, and containers package software so it runs the same everywhere.

:::tip Before you start
- You should know why microservices need separate build and release pipelines: [Monolith and microservices](/docs/bits/api-driven-cloud-architecture/session-2/monolith-and-microservices).
- You should have seen function as a service and where deployment fits: [Serverless computing](/docs/bits/api-driven-cloud-architecture/session-2/serverless-computing).
- Reading time about 25 minutes, plus 5 minutes for the demos.
- After this chapter you can explain DevOps and CI/CD, tell continuous delivery from continuous deployment, describe GitOps, and say how containers differ from virtual machines.
:::

## In brief

- **DevOps** closes the gap between the people who build software and the people who run it.
- **CI/CD** is a pipeline: every change is built, tested and moved towards production automatically, in small pieces.
- **GitOps** uses Git as the single source of truth for the wanted state of applications and infrastructure.
- **Containers** pack code and everything it needs into one unit. Docker makes them, Kubernetes runs many of them.
- **Everyday example**: a singer who carries his own microphone and speakers to every concert, so no venue can spoil the show.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| DevOps | Aligning IT development and operations with better communication | One team owns build and run |
| CI (continuous integration) | Merge small changes often, build and test them automatically | Push several times a day |
| Continuous delivery | Every change is ready to ship, release needs manual approval | Staging tests, then a click |
| Continuous deployment | Every passing change goes to production with no approval | Merge, wait, live |
| GitOps | Git holds the declared state, automation makes reality match | Edit a file, the cluster follows |
| Infrastructure as code | Servers and networks described in files | A Terraform or CloudFormation file |
| Container | A standard package of code, runtime, tools, libraries and settings | A Docker image running |
| Kubernetes (K8s) | A tool that deploys, scales and operates containers | Three copies of a web container |

## Need for DevOps

- DevOps stands for development plus operations.
- Traditionally, software development and operations are handled by separate teams.
  - The development team writes the software.
  - The operations team deploys it, monitors it and maintains it.
- DevOps aims to improve the collaboration between these teams, and it automates the software delivery process.
- **The objective**: release software faster, more reliably and with continuous feedback.
- Picture a company that builds an online shopping application. In the traditional workflow:
  - Developers write the code and send it to the testing team.
  - The testing team finds defects, and the developers fix them.
  - The operations team then deploys the application.
  - If a deployment problem appears, it is sent back to the developers.
- Every hand-over in that chain involves delay, a possible communication gap and possible manual errors.

```mermaid
flowchart LR
  D["Developers<br/>write code"] -->|"send build"| T["Testing team"]
  T -->|"defects found"| D
  T -->|"tested build"| O["Operations team<br/>deploys"]
  O -->|"deployment problem"| D
```

- **The real problems of the traditional approach**:
  1. Releases were slow: a new feature took weeks or months to reach users.
  2. Communication gaps: developers say it works on their system, while operations say it fails on the production server.
  3. Manual deployment errors: copying files by hand and changing the configuration by hand can introduce mistakes.
  4. Delayed feedback: bugs are discovered long after the code was written.
- **What DevOps changes**: it encourages shared responsibility. The team together develops, builds, tests, releases and deploys, then monitors and feeds back. With shared responsibility, automation, and continuous testing and monitoring, it becomes a continuous improvement process.
- DevOps is needed to reduce the gap between development and operations, and it improves software delivery.

<Infographic src="/img/bits-api/s2-devops-wall-of-confusion.png" alt="Business, development and operations as three groups separated by a wall of conflict, with agile fixing the gap between business and development and DevOps fixing the gap between development and operations" caption="Find the wall between development and operations. That wall is what DevOps removes." />

- **Reading the figure**: the business asks for product enhancement with agility and stability. Development wants to change quickly (change agility). Operations wants things to stay steady (change stability).
  - Agile fixes the gap between business and development.
  - DevOps fixes the gap between development and operations.
  - The wall of conflict stands between development and operations, because one side wants change and the other wants stability.

## DevOps: definition

- **Definition 1**: DevOps is the process of aligning IT development and maintenance operations with better and improved communication.
- **Definition 2** (Microsoft): DevOps is the "union of people, process, and products to enable continuous delivery of value to the customers".
  - **People** means culture. DevOps needs collaboration between developers, testers, operations engineers and other stakeholders. Instead of blaming another team when something fails, everyone works together to solve the problem.
  - **Process** means the DevOps methodology. It defines how software is developed, tested, released and maintained: continuous integration, continuous delivery, automated testing, infrastructure as code and so on.
  - **Products** means tools, which help automate the DevOps process.
    - Git for version control.
    - Jenkins and GitHub Actions for CI/CD automation.
    - Docker for containerisation.
    - Kubernetes for orchestration.
    - Prometheus and Grafana for monitoring.
- So DevOps combines people, process and products to improve collaboration and to enable continuous delivery of customer value.

## DevOps dimensions

<Infographic src="/img/bits-api/s2-devops-dimensions.png" alt="Three overlapping circles for people, process and tools, with the overlaps labelled scale, share and automate and the centre labelled win" caption="The centre where all three overlap is the goal." />

- DevOps is a philosophy.
- The dimensions enhance collaboration.
- It involves people, process and tools.
- **Reading the figure**:
  - **People**: who is doing, and sharing responsibility.
  - **Process**: how we are doing it.
  - **Tools**: what we use.
  - The overlaps are named scale, share and automate, and where all three meet is a win.
- **The three dimensions in other words**:
  - People: who is doing the work, and sharing the responsibility.
  - Process: workflows and automation.
  - Products: the tools that support them.
- An organisation needs collaborative teams and effective delivery processes. Successful DevOps needs people, process and tools, and all three must work together.

## DevOps process

<Infographic src="/img/bits-api/s2-devops-process.png" alt="An infinity loop with Dev on the left (plan, code, build, test) and Ops on the right (release, deploy, operate, monitor), surrounded by supporting practices" caption="Follow the loop: what is monitored in operations feeds the next plan." />

- **Reading the figure**: the loop has two halves.
  - **Dev**: plan, code, build, test.
  - **Ops**: release, deploy, operate, monitor.
  - Around it sit the supporting practices: source code, version control, infrastructure as code, provisioning, configuration management, development, automation, quality control, continuous integration and continuous delivery or deployment, visualisations, logging, virtualisation and containerisation.

- **The stages of the loop** (the lifecycle is continuous, not a one-time process):
  - **Plan**: decide which features or fixes are needed.
  - **Code**: developers write the application code.
  - **Build**: convert the source code into an executable application or deployable artefacts.
  - **Test**: automatically verify that the software behaves as expected.
  - **Release**: prepare and approve a version for deployment.
  - **Deploy**: release the application into the target environment.
  - **Operate**: keep the application running and manage the operational requirements.
  - **Monitor**: check the logs and observe performance and failures.
- The monitoring results give feedback to the next development cycle, so there is continuous feedback that improves each round.

## CI/CD practices in DevOps

- **Continuous Integration, Continuous Delivery and Continuous Deployment (CI/CD)** are DevOps practices for producing software in short cycles between merging source code changes and updating applications.
- **The ultimate goal** of these practices:
  - Reduce the costs.
  - Save time.
  - Mitigate risks by delivering software in small pieces.
- There are three practices: continuous integration, continuous delivery and continuous deployment. All three aim to deliver software through short development cycles.
- **Why short cycles matter**: imagine a company that releases once every six months. During those months developers make thousands of changes. If something breaks at release, finding the cause is very difficult. A company that integrates and tests changes frequently has small changes, which are easier to validate.
  - Release time is reduced.
  - Bugs are detected earlier.
  - Deployment risk is lower.
  - Feedback cycles improve, so problems are detected and changes released faster.

### Automation, the core of CI/CD

- **Automation** means using software tools to perform repetitive tasks without a person executing every step by hand.
- **Example**: a developer pushes code to GitHub. The CI/CD tool then automatically:
  1. downloads the latest code,
  2. installs the dependencies,
  3. compiles and builds the application,
  4. runs the unit tests,
  5. runs additional quality checks,
  6. creates an artefact,
  7. deploys it to a testing environment.
- Only if all checks pass is the software eligible for production deployment. If one test fails, the pipeline stops and reports the failure.
- **Example with a shopping application**: the total is the price of an item times the quantity. If someone changes the calculation incorrectly, an automated unit test detects it before the application reaches production.
- Automation makes delivery faster, more consistent and less dependent on manual work. That is why it is the core component of CI/CD.

<Infographic src="/img/bits-api/s2-devops-cicd-stages.png" alt="Three rows of pipeline stages. Continuous integration: code changes, build, unit tests, deploy to staging. Continuous delivery adds acceptance tests, manual approval, deploy to production and smoke tests. Continuous deployment is the same without manual approval" caption="Compare the three rows: only the manual approval box separates delivery from deployment." />

- **Reading the figure**: all three practices are automated.
  - **Continuous integration**: code changes, build, unit tests, deploy to staging.
  - **Continuous delivery**: code changes, build, unit tests, deploy to staging, acceptance tests, manual approval, deploy to production, smoke tests.
  - **Continuous deployment**: the same as delivery, with no manual approval step.

## Continuous Integration (CI)

- **Definition**: a software development practice in which developers regularly commit and push their local changes back to the shared repository (such as Git), usually several times a day.
- **Local check**: before each commit, developers can run unit tests locally on their source code as an extra check before integrating.
- **The CI service**: automatically builds and runs unit tests on the new source code changes, to catch any errors immediately.
- In short, CI is a development practice in which developers frequently merge code changes into the shared repository, and automated builds and tests validate those changes.
- **The steps of CI**, with three developers on an e-commerce application (one on login, one on the product module, one on the payment module):
  1. Developers write code.
  2. Developers commit the changes. Each developer commits to a version control repository, and the commit records that set of changes.
  3. Developers push the code to a shared repository such as GitHub.
  4. The CI pipeline starts. A tool such as Jenkins or GitHub Actions automatically detects the change.
  5. Build and tests run. The pipeline checks that the application builds successfully and that the automated tests pass. If something fails, the developer receives feedback.
- **Why it matters**: without CI, developers work independently and meet conflicts only when they combine their changes at the end. With CI, changes are integrated frequently, so problems are detected earlier. CI focuses on frequent code integration and automated validation.

## CI workflow

<Infographic src="/img/bits-api/s2-devops-ci-workflow.png" alt="A cycle of five numbered steps between the developer, source control, the CI server, build and test" caption="Follow the numbers 1 to 5 clockwise; steps 4a and 4b are the two outcomes." />

- **Reading the figure**:
  1. The developer checks out code from source control.
  2. The developer commits changes.
  3. The CI server initiates a build.
  4. 4a: a clean build triggers unit and integration tests. 4b: on a failure the developer is notified of the build failure.
  5. The developer is notified of the test results.
- **The same flow in plain terms**: step 1 is local development, where the developer checks out the code and changes it. Committing and pushing to Git, the shared repository, follows. Then the CI pipeline (Jenkins or GitHub Actions) builds and compiles the application, packages it and runs automated tests to check correctness. A pass means the artefact is ready for the next stage. A failure means the developer is notified to fix the issue.

```mermaid
flowchart LR
  A["Developer commits<br/>and pushes to Git"] --> B["CI server<br/>starts a build"]
  B --> C["Compile and package"]
  C --> D["Automated tests"]
  D -->|"pass"| E["Artefact ready<br/>for next stage"]
  D -->|"fail"| F["Developer notified<br/>to fix"]
  F --> A
```

- **Build artefact**: the output produced by the build process.
  - For a Java application it is a `.jar` file.
  - For a web application it is the compiled files.
  - For a containerised application it is a Docker image.
- Artefacts can be tested or deployed later. CI ends with successful integration: built and validated code. Production deployment is handled by the delivery or deployment process that follows.

## Continuous Delivery (CD)

- Source code changes are automatically prepared for deployment to a production instance.
- After a build, the build artefact with the new changes is deployed to a staging instance, where advanced tests run: integration, acceptance, load, end-to-end and so on.
- If needed, the build artefact is deployed to the production instance after manual approval.
- CD is an extension of CI. It prepares software changes for release so that they can be deployed to production whenever the release is approved.
- **How it works**:
  1. Developers commit the code.
  2. CI builds the application and automated tests run.
  3. The build artefact is deployed to staging.
  4. Integration, acceptance, load or end-to-end tests may run.
  5. The software is then ready for a production release, and authorised personnel approve the deployment.
- **Staging** is a test environment designed to resemble the production environment.
- **Example**: an e-commerce company has a new payment feature. Before exposing it to real customers it deploys it to staging and tests the complete workflow. If the tests pass, the release is approved for production.
- Continuous delivery keeps the software in a deployable state.

## Continuous Deployment (CD)

- It extends continuous delivery: source code changes are automatically deployed to a production instance.
- **The difference** between continuous delivery and continuous deployment is the presence of manual approval.
  - With continuous delivery, deployment to production occurs automatically after manual approval.
  - With continuous deployment, deployment to production occurs automatically without manual approval.
- **Example**: a minor bug is fixed. The code is committed, built and tested, and it is deployed automatically. If all required checks pass, the new version reaches production without a person approving the release.
- Everything else is almost the same as delivery. Continuous delivery is ready to deploy, with possible manual approval. Continuous deployment is deployed automatically after the required checks pass.
- The "CD" in "CI/CD" can stand for either continuous delivery or continuous deployment.

:::tip A reader would ask: is there a time requirement for delivery or deployment?
No. There is no fixed interval for either. It does not have to happen every second, minute or hour. With continuous delivery, a release happens whenever it is needed and approved. With continuous deployment, a release happens whenever a change passes the pipeline. A company that deploys once a week can still practise continuous deployment.
:::

| | Continuous Integration | Continuous Delivery | Continuous Deployment |
| --- | --- | --- | --- |
| Build and unit tests | Automatic | Automatic | Automatic |
| Staging with advanced tests | Staging deploy only | Automatic | Automatic |
| Production release | None | After manual approval | Automatic, no approval |

## CI/CD pipeline

- A CI/CD pipeline is a series of steps that must be performed in order to deliver a new version of software. It is a sequence of automated steps used to build, test and deliver a new version.
- **Example**: the login feature has to change.
  1. The source code is committed to Git.
  2. The application is built and unit tests run.
  3. Integration tests may also run.
  4. The deployable artefact is created.
  5. It is deployed to staging.
  6. After the release is approved, it is deployed to production, and the application is monitored.

```mermaid
flowchart LR
  A["Commit to Git"] --> B["Build"]
  B --> C["Unit and<br/>integration tests"]
  C -->|"pass"| D["Create artefact"]
  C -->|"fail"| X["Stop and report"]
  D --> E["Deploy to staging"]
  E --> F["Approve release"]
  F --> G["Deploy to production"]
  G --> H["Monitor"]
  X -->|"developer fixes,<br/>runs again"| A
```

- If any test fails, the pipeline must prevent the failing build moving to the next stage. The developer fixes the issue and runs the pipeline again. This avoids releasing known defective changes.
- CI/CD automates the steps between a source code change and the software release.

<Infographic src="/img/bits-api/s2-devops-pipeline.png" alt="A pipeline that moves from source control through build and staging to production, with continuous integration, continuous delivery and continuous deployment marked along it" caption="Read left to right: source control, build, staging, production." />

- **Reading the figure**: the four points are source control, build, staging and production. Continuous integration covers the first part, continuous delivery reaches production with an approval, and continuous deployment reaches it automatically.
- The source is an Amazon Web Services page on continuous integration as its source.

## Team formation

<Infographic src="/img/bits-api/s2-devops-team-models.png" alt="Two organisation charts under IT: the traditional model with separate Development, Quality and Operations teams, and the DevOps model with Team 1, Team 2 and Team 3 each holding all the roles" caption="Compare how the people are grouped: by function on the left, by product team on the right." />

- **Traditional organisational model**: IT is split into Development, Quality and Operations. The development team writes the code, the testing team tests it, and the operations team deploys and maintains the application. These divisions can create delays when the teams have conflicting priorities.
- **DevOps organisational model**: IT is split into Team 1, Team 2 and Team 3. Each is a cross-functional team of developers, testers and operations specialists with other roles. The team collectively takes responsibility for delivering and operating the software.
- That collective responsibility for each team is the difference between the traditional model and the DevOps model.

## GitOps

- DevOps improves collaboration and automates software delivery. GitOps builds on that.
- **A reader would ask: what does Git itself give us?** Git is a version control system that tracks changes to files. It records what changed, when it changed and what the previous version of a file was, in the file history. GitOps uses these capabilities to manage the deployed application and the infrastructure.
- **Origin**: the term was coined in 2017 in a series of blogs by Alexis Richardson, co-founder and CEO of Weaveworks.
- **Where used**: in the cloud-native community and the Kubernetes community.
- **Definition**: GitOps is a set of best practices and principles for managing application and infrastructure configuration. It uses Git as the single source of truth for declarative configuration and version control.
- **Developer-centric experience** for managing applications, with fully automated pipelines or workflows.
- **The four key words** in the definition:
  - **Single source of truth**: Git holds the desired configuration. Suppose a Kubernetes application must run with three replicas. The YAML file states `replicas: 3` under the spec, and Git records that the desired number is 3. If someone changes the system to two replicas, the GitOps controller detects the difference and restores the desired state. Git is the single source of truth because the desired configuration is 3, whatever someone does to the system.
  - **Declarative configuration**: you specify what the desired result should be, not each step needed to reach it. Writing `replicas: 3` means "I want three replicas running". You do not start each replica by hand. Kubernetes and the GitOps controller work together to reach that state.
  - **Version control**: the configuration is stored in Git, so changes can be reviewed and previous versions can be restored.
  - **Automated pipelines**: GitOps tools automatically apply approved configuration changes to the target environment.
- Together, GitOps uses Git as the source of truth for declarative infrastructure configuration, and it enables automated and auditable deployment workflows.
- **Further viewing**: a recommended 10-minute video: "What is GitOps and How it Works".

### GitOps definitions

- **Atlassian**: "code-based infrastructure and operational procedures that rely on Git as a source control system".
- **GitLab**: an operational framework that takes DevOps best practices used for application development, such as version control, collaboration, compliance and CI/CD, and applies them to infrastructure automation.
- In simple words, the first definition means that instead of configuring infrastructure by hand, the configuration is represented as code and tracked in Git.
- **Why GitOps is useful**: because the configuration lives in Git as the single source of truth:
  - Changes are traceable.
  - Teams can review changes before deployment.
  - Rollbacks are easier, because the history is there.
  - Configuration drift can be detected.

### GitOps and infrastructure as code (IaC)

<Infographic src="/img/bits-api/s2-devops-gitops-flow.png" alt="A GitOps flow: a branch with a pull or merge request, a CI pipeline, approval of changes, a CD pipeline, then deployment to an environment such as Kubernetes or AWS" caption="Follow the numbered boxes on the left: 1 create the request, 2 run CI, 3 approve, 4 run CD." />

- **Reading the figure**:
  - 1. Create a pull or merge request against the main branch.
  - 2. Run the CI pipeline.
  - 3. Approve the changes.
  - 4. Run the CD pipeline.
  - The result is deployed to an environment, for example Kubernetes or AWS.

<Infographic src="/img/bits-api/s2-devops-gitops-nutshell.png" alt="GitOps in a nutshell: infrastructure code, configuration management and application code held in Git, which triggers a CI/CD pipeline that updates the runtime environment" caption="Git on the left is the source of truth; the runtime environment on the right is made to match it." />

- **Desired state and actual state**: the desired state is what Git says the system should look like. The actual state is what currently runs in the infrastructure. Suppose Git specifies 3 replicas but Kubernetes has only 2 running. The GitOps controller identifies the mismatch and works to bring the actual state back to 3. If someone changes the deployment manually, that change is also reverted. This prevents **configuration drift**, the gap between the actual environment and the approved configuration.

```mermaid
flowchart LR
  G["Git<br/>desired state: 3 replicas"] --> C["GitOps controller<br/>compares states"]
  R["Cluster<br/>actual state: 2 replicas"] --> C
  C -->|"mismatch found"| F["Restore 3 replicas"]
  F --> R
  M["Manual change"] -.-> R
```

- **Reading the figure**: infrastructure as code, configuration management and application code all sit in Git. Git is the source of truth for the declared state. An update to the source triggers a pipeline, and the pipeline updates the runtime environment to match the source.

## GitOps tooling

| Tooling type | Example |
| --- | --- |
| Git code repository | Git |
| Git management tool | Bitbucket, GitHub, GitLab |
| Continuous integration tool | CircleCI, Jenkins, Jenkins X, GitHub Actions |
| Continuous delivery tool | ArgoCD, FluxCD, Spinnaker |
| Container registry | Docker Hub, AWS ECR, GHCR |
| Infrastructure provisioning | AWS CloudFormation, Pulumi, Terraform, AWS SAM |
| Configuration manager | Ansible, Chef, Puppet, Helm charts (configuration specific to Kubernetes) |
| Container orchestration | Kubernetes, Nomad |

- **What each type does**:
  - Git is the version control. Bitbucket, GitHub and GitLab host the repositories.
  - Continuous integration tools (Jenkins, CircleCI, GitHub Actions) build and test the code.
  - Continuous delivery tools (ArgoCD, FluxCD, Spinnaker) manage application delivery.
  - Container registries (Docker Hub, AWS ECR, GHCR) store the container images.
  - Infrastructure provisioning tools (Terraform, CloudFormation, AWS SAM) define and provision the infrastructure.
  - Configuration managers (Ansible, Chef, Puppet, Helm) manage configuration and deployment.
  - Kubernetes manages containers and workflows.

## Containers: Docker and Kubernetes

Two main concepts sit in this section: containerisation and orchestration. Docker builds, packages and runs an application in a container. Kubernetes is used for orchestration: it deploys, manages and maintains containerised applications. Both are used in cloud-native architecture. First, why are containers needed, and what problem do they solve?

### Singer analogy

- A singer is invited to a concert. He goes there and the mike does not work.
- He is invited to a second concert, where the speakers do not work.
- The singer now invests in his own mike and speakers, and takes them to whichever concert he goes to.
- This way the vagaries of the environment (mike, speaker) are avoided.
- Even a talented singer cannot perform properly when the venue's equipment fails. With his own microphone and speakers at every concert, he has a more consistent setup and depends less on what the venue provides.
- **Relating it to software**: the singer is the application, and the microphone and speakers are its dependencies.
- **A reader would ask: what are an application's dependencies?** Libraries, packages, the programming language runtime, required packages, config files and specific versions. An application may work on a laptop because those are already installed there, then fail on another server because one library is missing.
- Containers solve this by packaging the application together with all the dependencies it needs, so it is portable across compatible environments and environment-related problems drop.
- **The point**: a container is the singer's own equipment. The software brings what it needs, so the environment cannot break it.

### What are containers

- A software container is a standardised package of software.
- Everything needed for the software to run is inside the container.
- The software code, runtime, system tools, system libraries and settings are all inside a single container.
- Container-based deployment is favoured for microservices.
- **Example**: a Python web application needs a Python runtime, the Flask framework, some Python packages and config files. Without containers these dependencies must be installed manually on every deployment server. With a container, the application and its dependencies are packaged into one container image, and that image runs the application in different environments.
- A container shares the host operating system kernel instead of including a complete guest operating system. That is why it is lightweight compared with a virtual machine.
- **Why containers suit microservices**: each microservice can be packaged and deployed independently. The login service can be container A, the payment service container B and the order service container C. Each container holds the dependencies that service needs.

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

### Docker

- Docker is a popular container technology.
- It is lightweight, portable and self-sufficient.
  - **Lightweight**: it uses fewer resources than a virtual machine, mainly because it shares the host operating system kernel.
  - **Portable**: the container image can be moved between compatible environments. For example, build an image on a development machine, push it to a registry and run it in the cloud.
  - **Self-sufficient**: the application and its dependencies are packaged together.

<Infographic src="/img/bits-api/s2-devops-docker-layers.png" alt="Layers from the bottom: infrastructure, operating system, Docker container engine, then several apps each with their own dependencies" caption="Read from the bottom up: all apps share the engine and the operating system, but each carries its own dependencies." />

- **Reading the figure**: infrastructure at the bottom, then the operating system, then the Docker container engine, then App I to App N, each with its own dependencies.

### Docker: a container to package software

- The application bundle is made of the code, the binaries and the dependencies.
- Docker packs these into one container, so the same bundle runs wherever Docker runs.
  - For example, a Python application with its libraries, or a Java application packed as a JAR with its binaries.
- **The parts of the bundle**:
  - **Code**: what the developer writes.
  - **Binaries**: executable files and compiled components, such as a compiled Java application or a native library.
  - **Dependencies**: external libraries, packages and runtime components.
  - **Application bundle**: the collection of all of these that is required to execute the application.
- Docker packages these components into an **image**. A Docker image is a template that contains the application files and its dependencies. A Docker container is a running instance created from that image.
- The three commands to remember:
  - `docker build -t app-name .` builds an image and gives it a name.
  - `docker run app-name` runs a container from the image.
  - `docker ps` lists the containers.

### Virtual machines versus containers

<Infographic src="/img/bits-api/s2-devops-vm-vs-container.png" alt="Left: containerised applications A to F on Docker over a host operating system over infrastructure. Right: three virtual machines, each with an application and a guest operating system, over a hypervisor over infrastructure" caption="Count the operating systems: one shared on the left, one per virtual machine on the right." />

- **Reading the figure**:
  - **Containers**: apps A to F run on Docker, on one host operating system, on the infrastructure.
  - **Virtual machines**: each VM holds an app and its own guest operating system. A hypervisor sits between the VMs and the infrastructure.
- **Difference**: containers share the host operating system. VMs each carry a full guest operating system.
- A **virtual machine** is a software-based computer that runs its own guest operating system. A **hypervisor** shares the physical hardware among multiple virtual machines. Each VM contains its own application, libraries and guest operating system.
- A **container** packages the application and its dependencies but shares the host operating system kernel, with no complete guest operating system. Therefore:
  - It is lightweight.
  - Start-up is faster.
  - There is more process-level isolation.
  - Resource usage is lower.
- A VM has its own guest OS, so its resource usage is higher and its start-up is slower.

| | Virtual machine | Container |
| --- | --- | --- |
| Operating system | One guest OS per VM | Shares the host OS |
| Layer between app and hardware | Hypervisor | Container engine (Docker) |
| Weight | Heavier | Lightweight |

:::note Added for this site
The weight row is the usual consequence of the figure (one operating system against many). The course material states only that Docker is lightweight, so the exact size and start-up gain was not measured here.
:::

### Kubernetes (K8s)

- Kubernetes is a container orchestration tool. It manages applications and services available on a container platform like Docker.
- It was developed by Google labs and later donated to the CNCF (Cloud Native Computing Foundation).
- It is open source.
- It is written in Golang.
- Kubernetes manages the deployment, scaling and operation of application containers.
- **Orchestration** means coordinating and managing many containers. A food delivery application might have 10 login service containers, 20 order service containers, 5 payment service containers and 6 delivery service containers. Managing that many by hand would be very difficult, so Kubernetes manages all of them automatically.
- **What Kubernetes does**:
  - **Deployment management**: it deploys containers according to the specified configuration.
  - **Scaling**: it increases or decreases the number of replicas. With normal traffic an application may run 5 replicas, and a sudden increase may need 10. Scaling can be manual or automatic, based on the configured metrics.
  - **Self-healing**: if a container crashes, Kubernetes restarts or replaces it according to the workload configuration.
  - **Load balancing**: it distributes traffic across the replicas of an application.
  - **Rolling updates**: it replaces old application replicas with new ones.
- **Pod**: the smallest deployable unit in Kubernetes. A pod usually holds one main application container. A cluster has worker nodes, and the worker nodes hold the pods. Containers in a pod share networking and storage resources.

```mermaid
flowchart TB
  K["Kubernetes cluster"] --> W1["Worker node 1"]
  K --> W2["Worker node 2"]
  W1 --> P1["Pod: login container"]
  W1 --> P2["Pod: payment container"]
  W2 --> P3["Pod: order container"]
  W2 --> P4["Pod: delivery container"]
```

:::tip A reader would ask: how is uptime measured for virtual machines and for containers?
Uptime is availability. If a VM runs for 100 hours and is down for 2, uptime is 98 hours, or 98 percent. For a VM the question is whether the machine is running, reachable and responding correctly, including when it boots, shuts down or fails.
For containers the question moves to the status of each container and the health of the application. If an application has four container replicas and three are healthy, the application is still available. So the base of the metric shifts from how long the hardware is running to how long the service is accessible and functioning for users.
:::

## What comes next in the course

- Sessions 1 to 3 are the basics: cloud, microservices, serverless, DevOps, GitOps and containers.
- From the fourth session the course moves to the API-driven part: APIs for machine learning and LSTMs.
- Later come APIs for NLP, computer vision and speech recognition, then small and large language models.
- RAG models are in the tenth and eleventh sessions.
- The last topics are APIs for IoT and data analytics.

## Code you can run

Two small, offline demos. The first is a toy CI pipeline: the four stages are functions, the run stops at the first failure, and a table lists each stage. It uses only the standard library.

```python
class StageFailed(Exception):
    pass

def lint(ctx):
    bad = [n for n, src in ctx["files"].items() if "\t" in src]
    if bad:
        raise StageFailed("tabs in " + ", ".join(bad))
    return str(len(ctx["files"])) + " files clean"

def test(ctx):
    failed = [name for name, ok in ctx["tests"].items() if not ok]
    if failed:
        raise StageFailed("failing: " + ", ".join(failed))
    return str(len(ctx["tests"])) + " tests passed"

def build(ctx):
    ctx["artifact"] = "app-" + ctx["version"] + ".tar"
    return "built " + ctx["artifact"]

def deploy(ctx):
    ctx["deployed"] = ctx["artifact"]
    return "deployed " + ctx["deployed"]

STAGES = [("lint", lint), ("test", test), ("build", build), ("deploy", deploy)]

def run_pipeline(ctx):
    rows = []
    stopped = False
    for name, fn in STAGES:
        if stopped:
            rows.append((name, "SKIPPED", "earlier stage failed"))
            continue
        try:
            rows.append((name, "PASS", fn(ctx)))
        except StageFailed as err:
            rows.append((name, "FAIL", str(err)))
            stopped = True
    return rows

def show(title, ctx):
    print(title)
    print("%-7s %-8s %s" % ("stage", "result", "detail"))
    for row in run_pipeline(ctx):
        print("%-7s %-8s %s" % row)
    print("deployed:", ctx.get("deployed"))
    print()

good = {"version": "1.0", "files": {"a.py": "x = 1", "b.py": "y = 2"},
        "tests": {"t_add": True, "t_sub": True, "t_mul": True}}
bad = {"version": "1.1", "files": {"a.py": "x = 1", "b.py": "y = 2"},
       "tests": {"t_add": True, "t_sub": False, "t_mul": True}}
show("commit 1", good)
show("commit 2", bad)
```

Output:

```text
commit 1
stage   result   detail
lint    PASS     2 files clean
test    PASS     3 tests passed
build   PASS     built app-1.0.tar
deploy  PASS     deployed app-1.0.tar
deployed: app-1.0.tar

commit 2
stage   result   detail
lint    PASS     2 files clean
test    FAIL     failing: t_sub
build   SKIPPED  earlier stage failed
deploy  SKIPPED  earlier stage failed
deployed: None
```

- **Reading the output**
  - Commit 1 passes all four stages and ends with an artefact deployed.
  - Commit 2 fails at `test` because `t_sub` fails. `build` and `deploy` are marked SKIPPED, and `deployed` stays `None`. A broken change never reaches production.
  - This is also the difference between delivery and deployment. Here the deploy runs without any approval, so it models continuous deployment. Adding an approval flag before `deploy` would make it continuous delivery.
- **Line by line**
  - `StageFailed` is the signal a stage uses to say "stop".
  - `STAGES` is an ordered list. The order is the pipeline.
  - `stopped` in `run_pipeline` turns every later stage into SKIPPED after the first failure.
  - The shared `ctx` dictionary carries the artefact from `build` to `deploy`, like a build artefact moving through a pipeline.

The second demo is a GitOps reconcile loop. The desired state stands for what Git declares. The actual state stands for what runs. Each cycle prints the differences and fixes them.

```python
desired = {"web": {"image": "shop:2.0", "replicas": 3},
           "api": {"image": "api:1.4", "replicas": 2},
           "cache": {"image": "redis:7", "replicas": 1}}

actual = {"web": {"image": "shop:1.9", "replicas": 3},
          "api": {"image": "api:1.4", "replicas": 1},
          "old-job": {"image": "job:0.1", "replicas": 1}}

def diff(desired, actual):
    changes = []
    for name in sorted(set(desired) | set(actual)):
        want, have = desired.get(name), actual.get(name)
        if want is None:
            changes.append(("delete", name, have, None))
        elif have is None:
            changes.append(("create", name, None, want))
        elif want != have:
            changes.append(("update", name, have, want))
    return changes

def apply(change, actual):
    kind, name, _, want = change
    if kind == "delete":
        del actual[name]
    else:
        actual[name] = dict(want)

for cycle in range(1, 4):
    changes = diff(desired, actual)
    print("cycle", cycle, "differences:", len(changes))
    for c in changes:
        print("  %-6s %-8s %s -> %s" % c)
        apply(c, actual)
    if cycle == 2:
        actual["api"]["replicas"] = 5
        print("  manual change: api replicas set to 5")
print("in sync:", actual == desired)
```

Output:

```text
cycle 1 differences: 4
  update api      {'image': 'api:1.4', 'replicas': 1} -> {'image': 'api:1.4', 'replicas': 2}
  create cache    None -> {'image': 'redis:7', 'replicas': 1}
  delete old-job  {'image': 'job:0.1', 'replicas': 1} -> None
  update web      {'image': 'shop:1.9', 'replicas': 3} -> {'image': 'shop:2.0', 'replicas': 3}
cycle 2 differences: 0
  manual change: api replicas set to 5
cycle 3 differences: 1
  update api      {'image': 'api:1.4', 'replicas': 5} -> {'image': 'api:1.4', 'replicas': 2}
in sync: True
```

- **Reading the output**
  - Cycle 1 finds four differences: an api with too few replicas, a missing cache, a leftover job and an old web image. All are fixed.
  - Cycle 2 finds none, so the system is in sync.
  - A manual change (api set to 5 replicas) is undone in cycle 3, because Git says 2. The declared state wins, which is why GitOps says Git is the single source of truth.
- **Line by line**
  - `diff` compares the union of names in both dictionaries, so it finds items to create, update and delete.
  - `apply` copies the desired entry (`dict(want)`) so the two states never share one object.
  - The loop is the whole idea: compare, then act, repeat. Tools such as ArgoCD and FluxCD run this loop continuously against a real cluster.

## Common mistakes

- **Confusing continuous delivery with continuous deployment.** Both end with a production release. Delivery waits for manual approval, deployment does not.
- **Treating DevOps as a tool you buy.** Tools are one third of it. People (culture) and process (methodology) are the other two.
- **Changing production by hand under GitOps.** It feels faster. The next reconcile reverts it. Change the file in Git instead.
- **Thinking a container is a small virtual machine.** A container shares the host operating system. A VM carries its own guest operating system.
- **Skipping local unit tests before the commit.** The CI service will catch the error, but a quick local run saves the shared build.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> What is the only difference between continuous delivery and continuous deployment?</summary>

Manual approval. With delivery, production deployment happens after a manual approval. With deployment, it happens with no approval.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What are the three dimensions of DevOps?</summary>

People (culture), process (DevOps methodology) and products or tools.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Someone edits the live cluster by hand to run 5 copies of a service, but Git says 2. What happens in a GitOps setup, and why?</summary>

The reconcile loop sees actual differ from desired and sets the service back to 2. Git is the single source of truth for declarative configuration.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why is the singer analogy a good picture of a container?</summary>

The singer carries his own mike and speakers, so the venue cannot break the show. A container carries its code, runtime, tools, libraries and settings, so the environment cannot break the software.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> In the pipeline demo, how would you change it to model continuous delivery?</summary>

Add a stage before `deploy` that waits for manual approval, for example by checking an `approved` flag in `ctx` and failing or pausing when it is false. Then production is reached only after approval.

</details>

## Check yourself

- I can define DevOps in the two ways the course gives.
- I can name the three dimensions and map them to culture, methodology and tools.
- I can draw the five CI workflow steps and the two outcomes of step 4.
- I can tell continuous delivery from continuous deployment.
- I can say what GitOps means and name tools for each tooling type.
- I can explain a container with the singer analogy.
- I can contrast virtual machines and containers, and say what Kubernetes adds.

## Where to go next

- Next: the later chapters of this course move on to machine learning APIs. Return to the [course map](/docs/bits/api-driven-cloud-architecture/course-map) for the order.
- Related: [Serverless computing](/docs/bits/api-driven-cloud-architecture/session-2/serverless-computing) for the other deployment model in this session.
