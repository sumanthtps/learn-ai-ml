---
id: bits-api-s2-serverless
title: "Serverless computing and exam questions"
sidebar_label: "4 · Serverless"
sidebar_position: 4
slug: /bits/api-driven-cloud-architecture/session-2/serverless-computing
description: "Monolithic hell against microservice pipelines, the move back to a monolith, an introduction to serverless and function as a service with AWS Lambda, and the exam pattern."
tags: [bits, api, serverless]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Serverless means you write a function and the cloud provider runs it, scales it and bills it per event, so you manage no servers at all.

:::tip Before you start
- You should know what a monolith and a microservice are: [Monolith and microservices](/docs/bits/api-driven-cloud-architecture/session-2/monolith-and-microservices).
- You should know the difference between cloud-enabled, cloud-based and cloud-native: [Cloud-enabled, cloud-based and cloud-native](/docs/bits/api-driven-cloud-architecture/session-2/cloud-enabled-based-and-native).
- Reading time about 15 minutes.
- After this chapter you can explain function as a service, name the three parts of a serverless stack, explain why Lambda is stateless, and say how the exam is set. The service-by-service tour, the five steps of Lambda, the demo and the drawbacks in detail are in [Serverless and Lambda](/docs/bits/api-driven-cloud-architecture/session-3/serverless-and-lambda).
:::

## In brief

- **Monolith pain**: five teams share one code base, one build and one pipeline, so one failing test can block everyone's release.
- **Microservice gain**: each service has its own pipeline, so one team builds, tests and deploys alone.
- **Not always better**: a video monitoring workload moved from microservices back to one process and cut operational cost by 90 percent.
- **Serverless**: servers still exist, but the provider provisions and scales them. You write only the function.
- **Everyday example**: a photo is uploaded, and a function resizes it. No machine sits idle waiting for photos.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Serverless | Running code without managing servers | A function runs when an image arrives |
| FaaS (function as a service) | You deploy a function, the provider runs it on demand | AWS Lambda |
| Trigger | The event that starts a function | A file upload, an HTTP request, a queue message |
| API gateway | The front door that routes a request to the right function | Client calls the gateway, the gateway calls Lambda |
| Stateless | The function keeps nothing between requests | Order data lives in DynamoDB, not in the function |
| Cold start | The extra delay when a new container must be created | First request after a quiet period is slower |

## Monolithic hell: the food ordering example

- **Setting**: the FTGO (food to go) food ordering application is used to see the problems of a monolithic architecture.
- **Monolithic hell**: the operational difficulties that arise when an application becomes tightly coupled.
- **The teams**: take five teams, for example restaurant management, payments, food and order delivery.
  - All five teams contribute to one application.
- **A release**: all changes must be integrated into a shared build.
  - The application must pass all the required tests.
  - If one test fails, the release may be blocked.
- **The large single code base** creates communication and coordination overhead, and it is very difficult to maintain.
- **One deployment pipeline**: the figure shows a single pipeline (a Jenkins CI backlog and testing). There is only one.

## The same system as microservices

- **Separate pipelines**: instead of one pipeline, each service (restaurant, delivery, order) has its own.
  - Each is built independently, tested independently and deployed independently.
  - The order service is released on its own. So are the restaurant and delivery services.
  - There is no single large application pipeline.
- **Why it helps**: when the restaurant team changes some functionality, that team builds and tests only that service.
  - It deploys the new version without redeploying the other services.
- **Contract and integration tests**: microservices include contract tests and integration tests in their independent pipelines.
  - That also reduces tight coupling.
- These are the benefits of moving from a monolith to microservices.

## Challenging the assumption: the recent shift back towards a monolith

- **The assumption**: that microservices are always better. Here it is challenged.
- **Use case**: a video monitoring workload at Amazon Prime Video.
  - It was first built as microservices (a distributed design).
  - It was converted to a more consolidated architecture.
  - The conversion to a monolith gave a 90 percent reduction in operational cost.
- **Why microservices can be expensive**:
  - Each service sends data to another service over the network.
  - There is communication overhead and serialisation.
  - There are infrastructure costs.
  - There may be extra operational complexity.
- **What the team changed**: they consolidated the processing components into a single process and used ECS (Elastic Container Service) for hosting.
  - That removed unnecessary distributed communication.
  - This is a recent shift back towards the monolith, for performance and cost.
- **Why it is faster and cheaper**: components that run together exchange information directly instead of making remote calls, so data transfer drops.
- **The gist**: choose the architecture from the requirements.
  - Sometimes a monolith is simpler, faster and cheaper than a distributed, microservice-based design, as in this case.

:::note Added for this site
This case comes from a public engineering write-up by the Prime Video team. The 90 percent figure is the one stated in the course; it was not rechecked here.
:::


## Serverless computing

- **Definition**: serverless computing is a model in which developers run application code without directly managing the servers.
- **Servers still exist**: serverless does not mean there are no physical servers.
  - The cloud provider manages provisioning, scaling and the rest.
- **From a VM to a function**: suppose a VM is processing images.
  - Instead, the developer creates a function that runs automatically on some scenario, for example whenever a new image is uploaded, and does the processing.
- **Function as a service (FaaS)**: this is where the idea comes from. The developer creates a function that runs automatically when a new image is uploaded.

<Infographic src="/img/bits-api/s2-serverless-s3-trigger.jpg" alt="An image arrives in an Amazon S3 bucket, triggers an AWS Lambda function, and the resized image goes to a second S3 bucket" caption="Follow the arrow labelled trigger: the upload, not a person, starts the function." />

- **Reading the figure**: input source (S3 bucket), then the trigger, then the Lambda function, then the output (resized image in another S3 bucket).


## Serverless workflow and the document example

- **Input source**: think of it as a user or client.
- **Managed services**: the application can be constructed from managed services instead of maintaining an application server.
- **The request path**:
  - A client sends a request, for example to retrieve some details.
  - The request goes to the HTTP gateway.
  - The gateway routes the request to the function (maybe a Lambda function).
  - The function queries the database and returns the response.
- **Division of work**: the developer's focus is only the application logic. The provider manages the infrastructure.
- **Focus on the core product**: developers can use Azure Functions, Google Cloud Functions or AWS Lambda. AWS Lambda is the example here.
- **The document scenario**: a user uploads a document.
  - The document is stored in an S3 bucket.
  - The upload event triggers AWS Lambda.
  - Lambda processes the document and stores the metadata in a database, maybe DynamoDB.
- **Benefit**: the developer does not maintain a running VM for the processing.

```mermaid
flowchart LR
  U["User uploads a document"] --> S["S3 bucket"]
  S -->|"upload event"| L["AWS Lambda<br/>processes the document"]
  L --> D[("DynamoDB<br/>metadata")]
```

For the full list of AWS serverless services and the five steps of a Lambda function, see [Serverless and Lambda](/docs/bits/api-driven-cloud-architecture/session-3/serverless-and-lambda).

## The serverless stack

- **Three core components** of a serverless web application:
  - **Compute**: holds and executes your application logic. Examples: AWS Lambda or Fargate.
  - **Database service (data store)**: stores and retrieves your data. Examples: DynamoDB, S3 or Aurora Serverless.
  - **Gateway service**: receives the request and routes it to the backend function. Example: the API gateway.
- **The call chain**: the client calls the API gateway, the API gateway calls Lambda, and Lambda calls the database.
  - Lambda retrieves the profile and returns the result through the API gateway.
- **Who does what**: Lambda executes the business logic, the database handles data storage, and the API gateway handles the routing.

```mermaid
flowchart LR
  C[Client] --> G[API gateway<br/>routing]
  G --> L[Lambda<br/>business logic]
  L --> D[(Database<br/>storage)]
  D --> L
  L --> G
  G --> C
```

## A reader would ask: is the function a feature, or a replacement for a microservice?

- **What goes inside the function**: whatever code you write, like a normal function.
  - It could be code that executes something, or sends an e-mail.
  - For example, an AWS Lambda function can send an e-mail, or resize an image.
- **How it is deployed**: write the function in Java, Python or another scripting language, and deploy it to AWS Lambda.
- **Triggers**: there are different triggers.
  - An HTTP request.
  - A file upload.
  - A message arriving in a queue.
- **Result**: Lambda runs the function and processes the event. Lambda executes the application logic.

## A reader would ask: can a function be stateful, or must it change a resource?

- **Stateless by design**: AWS Lambda is always stateless, because it does not depend on data stored in that execution.
- **Example**: one request stores an order, another request retrieves the order.
  - Lambda remembers state through external storage services, such as S3, RDS or DynamoDB.
  - That gives persistent storage shared across different requests or invocations.
- **By default** Lambda is stateless. Each request is processed independently.

:::note Correction
A warm container may be reused for a later request, so values kept in memory can sometimes survive. Never rely on that. Treat every invocation as if it started fresh, and keep shared data in external storage. The experiment below shows both.
:::

## Function as a service, recap

- **What you write**: a function.
- **What happens**: a trigger event occurs. AWS Lambda receives that event.
- **Execution**: the environment runs the function. The function processes the input and the result is returned.
- This is why it is called function as a service.

## A reader would ask: is there a simple example?

- A full worked example is given in [Serverless and Lambda](/docs/bits/api-driven-cloud-architecture/session-3/serverless-and-lambda).
- The experiment in this chapter ([below](#code-you-can-run)) also shows the idea.

## A reader would ask: if cloud-based is a monolith deployed on cloud, why is there hardware effort?

- **The question**: cloud-based was described as a monolith deployed on the cloud. Yet effort was also mentioned to provision software or hardware. If it is on the cloud, hardware should be managed automatically.
- **Answer**: yes, in the cloud the infrastructure is managed by the cloud provider.
  - In cloud-native, everything is taken care of by the cloud provider.
  - In cloud-based, the deployed thing is your application code (a monolith). The hardware, that is the infrastructure, is still managed by the cloud provider.
- **Is it auto-scaled?** Yes, auto scaling is there because it is cloud-based.
  - But it depends on the architecture. A monolith can be cloud-based, and microservices can be cloud-based too.
  - So it depends on the architecture or application design.
- **Effort**: the effort is decided accordingly, by the architecture and the application design.

## A reader would ask: what kind of questions come in the exam?

- **Style**: situation based, which means scenario based. The same course for other AI and ML batches is also scenario based.
- **What it looks like**: a scenario is given, and you answer based on it.
  - For example, architecture questions such as identifying monolithic versus microservice and which would perform better.
- **Numericals**: this course does not have the numerical questions that other courses had.
  - Some portion of code may appear: small code snippets. Perhaps in a coming session.
- **Configuration files or Python to debug?** This is the very initial part.
  - Later the course covers NLP-based APIs.
  - The basics come first. Then machine learning APIs: RAG chatbots, and APIs used in computer vision and speech processing.
  - The coming sessions focus on those. These first sessions are the very basics.

:::tip What is examined
Expect scenario-based questions: a situation is given and you answer from it, for example identify a monolith or a microservice design and say which would perform better. There are no numericals, and a few small code snippets may appear in later sessions.
:::

## A reader would ask: this overlaps an earlier course. Will it continue like that? Is the exam the same pattern?

- **Overlap**: the initial content is the basics, so the course starts there. Some portions are similar to the earlier course.
- **Going forward**: the course is more on machine-learning-based APIs.
- **Exam pattern**: as already said, it is scenario-based.

## Closing remarks

- **What comes next**: the content so far is the basics. Going forward the course turns to machine learning APIs, such as RAG chatbots and the APIs used in computer vision and speech processing.
- **Next session**: [Microservices in depth](/docs/bits/api-driven-cloud-architecture/session-3/microservices-in-depth) continues the architecture topics.

## More from the course material

The material below adds detail to the chapter, for revision.

- **Serverless computing, definition**
  - An application deployment paradigm that lets applications run on demand, consuming only the resources required to execute them.
  - Build and run applications and services without managing infrastructure.
  - Developers can focus on their core product.
  - AWS Lambda, Google Cloud Functions (GCF) and Azure Functions are examples of FaaS.
  - Example: a thumbnail or medium-sized image is made when a new image is uploaded.

<Infographic src="/img/bits-api/s2-serverless-focus.png" alt="A stack of layers from business logic and API down to compute and physical infrastructure, with serverless removing the lower layers" caption="Focus on the top layers, which create business value. The provider takes the heavy lifting below." />

- **Reading the figure**: the layers run from business logic, API, messaging and orchestration, storage and databases, compute, down to physical infrastructure. Serverless hands the lower layers to the provider.

- **Serverless stack**
  - When building serverless applications, AWS Lambda is one of the main candidates for running the application code.
  - To complete a serverless stack you need a compute service, a database service and an HTTP gateway service.
  - Lambda fills the primary role of the compute service on AWS.
  - It integrates with many other AWS services. With API Gateway, DynamoDB and RDS it forms the basis of serverless solutions on AWS.
  - Lambda supports many popular languages and runtimes, so it fits a wide range of serverless developers.

- **Demo of a serverless application**
  - AWS Lambda (Get and Post functions) is the serverless compute.
  - Amazon DynamoDB is the serverless database.
  - Amazon API Gateway is the HTTP gateway service.
  - A tool called Fiddler is used to send the requests.

<Infographic src="/img/bits-api/s2-serverless-demo-arch.png" alt="A client application sends an HTTP request to Amazon API Gateway, which routes a GET to one Lambda function and a POST to another, both reading and writing Amazon DynamoDB" caption="One gateway, two functions (GET and POST), one table." />

- **Reading the figure**: the client sends an HTTP request and gets an HTTP response. The gateway sends GET (REST API) to one function and POST (REST API) to another. Both use DynamoDB. The walk-through of the demo is in [Serverless and Lambda](/docs/bits/api-driven-cloud-architecture/session-3/serverless-and-lambda).

- **Drawbacks of serverless deployment**
  - It is not the best scenario for long-running applications, because you have no control over the environment.
  - Vendor lock-in.
  - Cold start.
    - AWS Lambda typically keeps containers alive for a while (the course material says 30 to 45 minutes).
    - For a new request, if the function is not running in a warmed container, a new container is created. That is the cold start.
    - The cost is latency: more time to execute the request.
  - Each drawback is explained in [Serverless and Lambda](/docs/bits/api-driven-cloud-architecture/session-3/serverless-and-lambda).

:::warning Keep-alive time is not a guarantee
The course material gives 30 to 45 minutes. The provider can change how long it keeps a container, and the documentation does not promise a fixed time. Design as if any call may be cold.
:::

### Some MCQs on serverless

1. **What is the main advantage of serverless computing?**
   - A) Reduced manual server management. B) Enhanced data security. C) Increased physical infrastructure. D) Enhanced UI/UX design.
   - **Answer: A.** The provider manages the servers.
2. **Which is NOT a component typically required to complete a serverless stack on AWS?**
   - A) Compute service. B) Database service. C) Virtual machine service. D) HTTP gateway service.
   - **Answer: C.** A virtual machine is what serverless avoids.
3. **What is the main role of AWS Lambda in a serverless stack?**
   - A) A database service. B) The compute service. C) Manages HTTP requests. D) Handles networking.
   - **Answer: B.** The API gateway handles HTTP requests.
4. **Which is a drawback of serverless deployment?**
   - A) High cost of operation. B) Vendor lock-in. C) Difficulty in scaling. D) Complex manual configuration.
   - **Answer: B.** Scaling is automatic and there is little configuration.
5. **What happens during a cold start in AWS Lambda?**
   - A) The function runs instantly without delay. B) A new container is created because there is no existing warm container. C) The function fails. D) The function is triggered several times.
   - **Answer: B.**


## Code you can run

The experiment is a toy dispatcher. It has a handler function, like a Lambda handler, and it starts a fresh container for each event unless warm reuse is switched on. It prints which container served each event, so you can see cold starts, warm reuse and statelessness. It uses only the standard library.

```python
import json

class Container:
    def __init__(self, name):
        self.name = name
        self.invocations = 0
        self.local_counter = 0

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

class Dispatcher:
    def __init__(self, keep_warm):
        self.keep_warm = keep_warm
        self.pool = []
        self.cold = 0
        self.warm = 0
        self.log = []

    def invoke(self, event):
        if self.keep_warm and self.pool:
            container = self.pool[0]
            self.warm += 1
            kind = "warm"
        else:
            container = Container("c" + str(self.cold + 1))
            self.cold += 1
            self.pool = [container]
            kind = "cold"
        container.invocations += 1
        result = handler(event, container)
        self.log.append((event["action"], container.name, kind,
                         container.local_counter, result["status"]))
        return result

events = [
    {"action": "store", "order_id": "o1", "item": "pizza"},
    {"action": "fetch", "order_id": "o1"},
    {"action": "fetch", "order_id": "o1"},
    {"action": "fetch", "order_id": "o9"},
]

for keep_warm in (False, True):
    DATABASE.clear()
    d = Dispatcher(keep_warm)
    for e in events:
        d.invoke(e)
    print("keep_warm =", keep_warm, "cold =", d.cold, "warm =", d.warm)
    print("action  container  kind  local_counter  status")
    for row in d.log:
        print("%-7s %-10s %-5s %-13d %d" % row)
    print("rows in external store:", json.dumps(DATABASE))
    print()
```

Output:

```text
keep_warm = False cold = 4 warm = 0
action  container  kind  local_counter  status
store   c1         cold  1             200
fetch   c2         cold  1             200
fetch   c3         cold  1             200
fetch   c4         cold  1             404
rows in external store: {"o1": "pizza"}

keep_warm = True cold = 1 warm = 3
action  container  kind  local_counter  status
store   c1         cold  1             200
fetch   c1         warm  2             200
fetch   c1         warm  3             200
fetch   c1         warm  4             404
rows in external store: {"o1": "pizza"}
```

- **Reading the output**
  - With no reuse, four events cause four cold starts (c1 to c4). Every container's counter is 1, so nothing is remembered inside a container.
  - The fetch of order `o1` still returns 200 from containers c2 and c3, because the order lives in the external `DATABASE`, which stands for DynamoDB or S3.
  - With reuse, one cold start and three warm calls. The counter climbs to 4, which shows a warm container does keep memory. That is why in-memory state looks like it works until a cold start arrives.
  - Order `o9` returns 404 in both runs: the data store has no such order, and the function itself did not fail.
- **Line by line**
  - `handler(event, context)` has the shape of a Lambda handler. It gets the event and the execution context.
  - `DATABASE` is module level on purpose. It plays the external store that every invocation shares.
  - `invoke` decides cold or warm. Only a warm run reuses `self.pool[0]`.
  - The counter `local_counter` is the in-container state you must not rely on.

## Common mistakes

- **"Serverless means no servers."** It feels right because you never see one. Servers exist. The provider manages them.
- **Keeping state inside the function.** It works on a warm container, then vanishes at a cold start. Use DynamoDB, S3 or RDS.
- **"Microservices are always better."** The video monitoring case saved 90 percent after consolidating. Choose from requirements.
- **Using serverless for long-running work.** You have no control over the environment. Choose another model for long jobs.
- **Ignoring lock-in and cold starts.** They are the two other named drawbacks. Plan for both, as explained in [Serverless and Lambda](/docs/bits/api-driven-cloud-architecture/session-3/serverless-and-lambda).

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name the three parts of a serverless stack on AWS and an example of each.</summary>

Compute (AWS Lambda or Fargate), a database service (DynamoDB, S3 or Aurora Serverless) and a gateway service (the API gateway).

</details>

<details>
<summary><strong>Q2 (Medium).</strong> One request stores an order and the next one fetches it. How can a stateless Lambda do this?</summary>

The first invocation writes the order to external storage such as DynamoDB, S3 or RDS. The second invocation reads it back. The storage is shared across invocations, so the function itself keeps nothing.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Why did moving a video monitoring workload from microservices to one process cut cost?</summary>

Services no longer sent data to each other over the network. That removed communication overhead, serialisation and some infrastructure cost, so it was faster and cheaper.

</details>

<details>
<summary><strong>Q4 (Stretch).</strong> A scenario: a nightly job runs for six hours. Is serverless a good fit? Why?</summary>

Probably not. Serverless is not the best scenario for long-running applications because you have no control over the environment. A container or VM suits it better.

</details>

## Check yourself

- I can explain why a release in a monolith can be blocked by one failing test.
- I can say why separate pipelines help microservice teams.
- I can explain that serverless still uses servers, run by the provider.
- I can describe the request path from client to gateway to function to database.
- I can explain why Lambda is stateless and where state goes.
- I can define cold start and name the other two drawbacks from the course material.
- I can say how the exam is set: scenario based, with small code snippets possible later.

## Where to go next

- Next: [Microservices in depth](/docs/bits/api-driven-cloud-architecture/session-3/microservices-in-depth).
- Related: [Serverless and Lambda](/docs/bits/api-driven-cloud-architecture/session-3/serverless-and-lambda) and [Monolith and microservices](/docs/bits/api-driven-cloud-architecture/session-2/monolith-and-microservices).
