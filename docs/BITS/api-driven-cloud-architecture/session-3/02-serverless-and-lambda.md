---
id: bits-api-s3-serverless
title: "Serverless computing and AWS Lambda: functions, events and the serverless stack"
sidebar_label: "2 · Serverless and Lambda"
sidebar_position: 2
slug: /bits/api-driven-cloud-architecture/session-3/serverless-and-lambda
description: "Function as a service, event-driven triggers, the AWS serverless services, the five steps of AWS Lambda, the three-part serverless stack, an employee API demo and the three drawbacks."
tags: [bits, api]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Serverless means you write a function and the cloud provider runs it, scales it and bills it only when an event arrives, so you never manage a server.

> **Source:** BITS S1-26_AIMLCZG549, Cloud native applications

:::tip Before you start
- You should know what a monolith and a microservice are: [Microservices in depth](/docs/bits/api-driven-cloud-architecture/session-3/microservices-in-depth).
- You should know what an HTTP request, a GET and a POST are: [HTTP APIs and OpenAPI](/docs/bits/api-driven-cloud-architecture/session-1/http-apis-and-openapi).
- Reading time about 25 minutes, plus 5 minutes to run the two demos.
- After this chapter you can explain function as a service, list the five steps of AWS Lambda, name the three parts of a serverless stack, and state the three drawbacks of serverless deployment.
:::

## In 30 seconds

Think of a taxi against owning a car. A car sits in your garage all day and you pay for it whether you drive or not. A taxi comes when you call and you pay for the ride. Serverless is the taxi. You hand the provider a small function. The provider starts it when an event arrives, for example a photo upload, runs it, and stops it. Servers still exist, but they are the provider's problem.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Serverless computing | Running code while the provider manages the underlying servers | You upload a Python function to AWS Lambda |
| FaaS (function as a service) | You deploy individual functions that run in response to events | AWS Lambda, Google Cloud Functions, Azure Functions |
| Event-driven | Execution begins when a particular event occurs | A file arrives in S3 |
| Trigger | The thing that decides when the function runs | An HTTP request reaching the API gateway |
| API gateway | The HTTP front door that routes each request to a back-end service | `GET /product` goes to the product service |
| Cold start | The delay while a new execution environment is set up | The first request after a quiet period |
| Vendor lock-in | Dependence on the technology and services of one cloud provider | Lambda plus API Gateway plus DynamoDB plus IAM |

## The big picture

```mermaid
flowchart LR
  U["User or application<br/>makes a request<br/>or generates an event"] --> C["Cloud provider"]
  C --> F["Serverless function<br/>your code is triggered"]
  F --> S[("Data stored")]
```

- **The whole idea in one line**: the developer writes the business logic, and the provider handles the infrastructure responsibilities.

## Serverless computing

- **Where the class moves next**: from microservices to how applications can run without the developers directly managing the servers.
- **The name**: serverless does not mean that servers do not exist.
  - It means the cloud provider manages the underlying server infrastructure.
- **Instead of buying a server**: to run some Python code you do not purchase or manage a server.
  - You upload the function to AWS Lambda.
  - AWS then executes it whenever it is needed.
  - That is what is called serverless computing.
- **The names to know**: AWS Lambda, GCF (Google Cloud Functions) and Azure Functions.
  - All of them are function as a service (FaaS).
- **The definition**: an application deployment paradigm that lets applications run on demand, consuming only the resources required to execute them.
  - Build and run applications and services without managing infrastructure.
  - Developers can focus on their core product.

<Infographic src="/img/bits-api/s2-serverless-focus.png" alt="A stack of layers from business logic and API at the top, through messaging and orchestration, storage and databases and compute, down to physical infrastructure, with serverless taking over the lower layers" caption="The customer focuses on the top two layers, which create business value. AWS removes the heavy lifting of the lower layers." />

- **Reading the figure**: business logic and the API belong to the customer. Messaging and orchestration, storage and databases, compute and physical infrastructure are the "serverless everything" part that the provider handles.

## How a request becomes a function call

- **The diagram**: a user or an application makes a request, or generates an event.
  - The request or event goes to the cloud provider.
  - The cloud provider calls the serverless function, which means the code is triggered.
  - The result is some data stored.
- **Example, an online form**: a customer submits an online form.
  - A Lambda function validates the data.
  - The same function saves the data to the database.
- **The split of work**: the developer only writes the business logic. AWS handles the infrastructure responsibilities.

```mermaid
flowchart LR
  A["Customer submits<br/>online form"] --> L["Lambda function<br/>validates the data"]
  L --> D[("Database<br/>data saved")]
```

## Example: thumbnails from image uploads

- **The scenario**: a user uploads some images, and the system automatically creates a thumbnail.
- **Traditional deployment**: you might have to keep a server running all day to check for new uploads.
  - If no one is uploading any image, that server still consumes resources.
- **Serverless**: the user uploads an image.
  - The upload event triggers a cloud function.
  - The function generates a thumbnail or a medium-sized image.
  - The thumbnail is stored, and the function completes its execution.
- **What you no longer manage**: a continuously running application server. AWS takes care of that.
  - When nobody uploads an image, nothing consumes resources.

<Infographic src="/img/bits-api/s2-serverless-s3-trigger.jpg" alt="An image arrives in an Amazon S3 bucket, triggers an AWS Lambda function, and the resized image goes to a second S3 bucket" caption="Follow the arrow labelled trigger: the upload, not a person, starts the function." />

- **Reading the figure**: input source (an S3 bucket), then the trigger (a new image upload), then the Lambda function, then the output (a resized image, thumbnail or medium-sized, in another S3 bucket).

```mermaid
flowchart LR
  T["Traditional<br/>server runs all day<br/>and checks for uploads"] --> W["Idle server still<br/>consumes resources"]
  S["Serverless<br/>upload event"] --> G["Cloud function<br/>makes thumbnail"]
  G --> E["Thumbnail stored<br/>function completes"]
```

## Why it is called function as a service

- **The name**: the developer can upload individual functions, and each one executes in response to events.
- **What you gain**:
  - reduced infrastructure management,
  - automatic scaling,
  - usage-based pricing.
- **Event-driven**: serverless applications are mostly event-driven.
  - Execution begins when a particular event occurs.
  - That is why serverless is also called event-driven.

## AWS serverless services

- **The point**: AWS provides multiple services that work together to create a serverless application.
- **The list of important services**:

| Group | Service | What it does |
| --- | --- | --- |
| Compute | AWS Lambda | Executes your code, for example processing an order |
| Compute | AWS Fargate | Runs containers without you managing servers |
| Data stores | Amazon S3 | Stores objects, for example uploaded images |
| Data stores | Amazon DynamoDB | Stores NoSQL data, for example customer details |
| Data stores | Aurora Serverless | A serverless relational database |
| Integration | Amazon SNS | Sends notifications |
| Integration | Amazon SQS | A queuing system that processes orders asynchronously |
| Integration | AWS Step Functions | Coordinates workflows, for example a multi-step order process |
| Integration | Amazon API Gateway | Exposes HTTP APIs and receives application requests |

<Infographic src="/img/bits-api/s2-serverless-more-than-compute.png" alt="AWS serverless services in three bands: compute (Lambda, Fargate), data stores (S3, Aurora Serverless, DynamoDB) and integration (EventBridge, API Gateway, SQS, SNS, Step Functions, AppSync)" caption="Read the three bands from top to bottom: compute, data stores, integration." />

- **Reading the figure**: serverless is more than compute. It also covers storage and the services that connect the parts.
- **S3, SNS, SQS, Step Functions and DynamoDB**: the services used most often when creating a serverless application.
  - S3 stores objects. DynamoDB stores NoSQL data.
  - SQS processes orders asynchronously, so it is more of a queuing system.
  - Step Functions coordinates workflows, such as a multi-step order process.
  - API Gateway exposes the HTTP APIs and takes care of the application requests.

### Online shopping: the services working together

- A customer places an order using a mobile application.
- The request reaches API Gateway, which invokes AWS Lambda.
- Lambda processes the order and saves the details, for example in DynamoDB.
- The event triggers additional processing, for example a notification that has to be sent.
- **The point**: a serverless application is created by integrating multiple managed cloud services. It is not just AWS Lambda.

```mermaid
flowchart LR
  M["Mobile app<br/>customer places order"] --> G["API Gateway"]
  G --> L["Lambda<br/>processes the order"]
  L --> D[("DynamoDB<br/>order details")]
  L --> E["Event<br/>additional processing"]
  E --> N["SNS<br/>notification"]
```

## AWS Lambda in five steps

- **What Lambda is**: a compute service that executes code in response to events.
  - Because it executes code, you first have to write that code.
- **Step 1, write the function.**
  - It receives an event, because it has to execute in response to some event, and it returns a response.
  - Any Python function that takes the event and returns a response is an example.
- **Step 2, upload or deploy the code to AWS Lambda.**
  - Lambda supports several programming languages, for example Python, Java and Go.
- **Step 3, configure a trigger.**
  - The trigger determines when the function executes.
  - Examples: an HTTP request reaching the API gateway, a file uploaded to S3, a scheduled event, or messages arriving for processing.
- **Step 4, AWS executes the function.**
  - AWS provides the execution environment and also runs the code.
- **Step 5, AWS measures the usage.**
  - Lambda charges depend on the number of requests and the execution duration, subject to the pricing model and the free tier.
  - Other services have separate charges.
  - Lambda configuration can also incur some additional cost.

```mermaid
flowchart LR
  W["1 Write function<br/>event in, response out"] --> U["2 Deploy to Lambda"]
  U --> T["3 Configure trigger<br/>HTTP, S3, schedule, queue"]
  T --> X["4 AWS runs the function<br/>environment and code"]
  X --> B["5 AWS measures usage<br/>requests and duration"]
```

<Infographic src="/img/bits-api/s2-serverless-lambda-flow.png" alt="Numbered flow: code, event sources such as S3, API Gateway, DynamoDB, SNS, Kinesis, CloudFront, SES, CloudTrail and a mobile app, then AWS Lambda, then many parallel function copies, then a dollar sign for billing" caption="Many different event sources can feed one Lambda function, and the provider runs as many copies as the load needs." />

- **Reading the figure**: 1 your code, 2 the event sources that can trigger it, 3 Lambda, 4 copies of the function running in parallel, 5 you pay for what ran.

### The image example as an event-driven workflow

- The image is uploaded and saved to S3.
- The upload is the event, and Lambda performs the processing: it creates a thumbnail and stores it.
- This is an event-driven workflow, because the file upload is the event and Lambda does the processing.
- That is why Lambda is also known as function as a service.

## The serverless stack

- **Three main components** of a basic serverless application:
  1. a compute service,
  2. a database service,
  3. an HTTP gateway.
- **Compute is Lambda.** AWS Lambda executes the application code and the business logic.
  - Example: calculating the total price of an order.
- **The database service** is either DynamoDB or RDS.
  - It stores and retrieves the application data, such as customer names, order details and payment status.
  - DynamoDB is a NoSQL database. RDS is a managed relational database.
  - Serverless configurations are available for some relational database workloads as well.
- **The HTTP gateway** is Amazon API Gateway.
  - It receives the HTTP request from users or applications and routes it to the appropriate back-end service.
  - `GET /product` goes to the product service and retrieves the product details.
  - `GET /order/1234` retrieves the details of the order with ID 1234.
- **The client** may be a web application or a mobile application.
  - It sends an HTTP request to API Gateway, which goes to the compute service (Lambda), which finally stores data in DynamoDB or another database service.
- **Lambda as the main candidate**: it fills the primary role of the compute service on AWS.
  - It integrates with many other AWS services. Together with API Gateway, DynamoDB and RDS it forms the basis for serverless solutions on AWS.
  - It supports many of the most popular languages and runtimes, so it fits a wide range of serverless developers.

```mermaid
flowchart LR
  C["Client<br/>web or mobile app"] -->|"HTTP request"| G["API Gateway<br/>routing"]
  G --> L["Lambda<br/>business logic"]
  L --> D[("Database<br/>DynamoDB or RDS")]
  D --> L
  L --> G
  G -->|"HTTP response"| C
```

## A serverless application: the employee API demo

- **The setup**: an example application with AWS Lambda (a GET function and a POST function) as the serverless compute, Amazon DynamoDB as the serverless database and Amazon API Gateway as the HTTP gateway service.
- **Fiddler**: a tool to inspect and test HTTP traffic. Here it tests the APIs.

<Infographic src="/img/bits-api/s2-serverless-demo-arch.png" alt="A client application sends an HTTP request to Amazon API Gateway, which routes a GET to one Lambda function and a POST to another, both reading and writing Amazon DynamoDB" caption="One gateway, two functions (GET and POST), one table." />

- **Storing an employee (POST)**: Fiddler sends `POST /employees` with the data, for example employee ID, name and department.
  - The request goes to API Gateway.
  - API Gateway invokes the POST Lambda function.
  - The Lambda function writes the employee record to DynamoDB.
- **Retrieving an employee (GET)**: Fiddler sends `GET /employee/1234`, because the details of the employee with that ID are wanted.
  - The request goes to API Gateway.
  - API Gateway invokes the GET Lambda function.
  - Lambda queries DynamoDB for that employee and returns the employee details as the HTTP response.
- **Roles in one line**: API Gateway receives, Lambda processes, DynamoDB stores.

```mermaid
sequenceDiagram
  participant F as Fiddler
  participant G as API Gateway
  participant P as POST Lambda
  participant R as GET Lambda
  participant D as DynamoDB
  F->>G: POST /employees with id, name, department
  G->>P: invoke
  P->>D: write employee record
  F->>G: GET /employee/1234
  G->>R: invoke
  R->>D: query employee 1234
  D-->>R: employee details
  R-->>G: details
  G-->>F: HTTP response
```

## Drawbacks of serverless deployment

- **Three drawbacks**: long-running work, vendor lock-in and cold start.

### Drawback 1: not ideal for long-running applications

- Lambda has some execution time limits, and it has a managed runtime environment. You have no control over the environment.
- **Example**: a computation that must run continuously for many hours does not suit a single Lambda invocation.
- **Alternatives**: container-based deployment or virtual machines. In those cases Lambda is not the right option.

### Drawback 2: vendor lock-in

- **Meaning**: you become dependent on the technology or services of one cloud provider.
- **Example**: the application uses AWS Lambda, API Gateway, DynamoDB and AWS IAM (identity and access management).
  - Moving to another provider, for example from AWS to Azure, may require changes to the application code, the configuration and the infrastructure.
  - That increases the migration cost and effort.

### Drawback 3: cold start

- **Meaning**: a cold start happens whenever Lambda has to initialise a new execution environment before it can execute the function.
- **Cold start path**: initialise the environment, then load the code (the runtime), then execute the function.
- **Warm start path**: reuse the existing environment, then execute the function.
- **The cost**: initialisation takes time, so a cold start adds latency compared with a warm start.
- **Keep-alive**: Lambda typically keeps a container alive for a reuse period of about 30 to 45 minutes. A new request that finds no warmed container gets a new container, which is the cold start.
- **No guarantee**: Lambda does not guarantee a fixed lifetime for a warm environment. Reuse depends on how AWS manages its execution environments.

```mermaid
flowchart LR
  R["Request arrives"] --> Q{"Warm environment<br/>available?"}
  Q -->|"yes: warm start"| X["Execute function"]
  Q -->|"no: cold start"| I["Initialise environment"]
  I --> C["Load code and runtime"]
  C --> X
```

:::warning Keep-alive time is not a guarantee
The course material gives 30 to 45 minutes. The provider can change how long it keeps a container, and the documentation does not promise a fixed time. Design as if any call may be cold.
:::

```mermaid
flowchart TD
  D["Serverless drawbacks"] --> A["Long-running work<br/>time limits, managed runtime"]
  D --> B["Vendor lock-in<br/>migration cost and effort"]
  D --> K["Cold start<br/>extra latency"]
  A --> A2["Use containers or VMs"]
```

:::note Added for this site
Lambda keeps no memory between calls that you can rely on, so shared data such as an order or an employee record belongs in an external store such as DynamoDB, S3 or RDS. A warm container may keep values in memory, which makes the first demo below look as if state works. It stops working at the next cold start.
:::

## Code you can run

Both demos use only the standard library, with Python 3. The first is a toy dispatcher with a handler shaped like a Lambda handler. It starts a fresh container for each event unless warm reuse is on, and it prints which container served each event.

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

**Reading the output**

- With no reuse, four events cause four cold starts (c1 to c4). Every container counter is 1, so nothing is remembered inside a container.
- The fetch of order `o1` still returns 200 from containers c2 and c3, because the order lives in the external `DATABASE`, which stands for DynamoDB or S3.
- With reuse, there is one cold start and three warm calls. The counter climbs to 4. A warm container does keep memory, which is why in-memory state seems to work until a cold start arrives.
- Order `o9` returns 404 in both runs. The data store has no such order. The function itself did not fail.

**Line by line**

- `handler(event, context)` has the shape of a Lambda handler: it receives the event and the execution context and returns a response.
- `DATABASE` sits at module level on purpose. It plays the external store that every invocation shares.
- `invoke` decides cold or warm. Only a warm run reuses `self.pool[0]`.
- `local_counter` is the in-container state you must not rely on.

The second demo reproduces the employee API: a gateway routes `POST /employees` to one function and `GET /employee/<id>` to another, and both share one table that stands for DynamoDB.

```python
import json

TABLE = {}

def post_employee(event):
    body = json.loads(event["body"])
    TABLE[body["id"]] = {"name": body["name"], "department": body["department"]}
    return {"statusCode": 201, "body": json.dumps({"stored": body["id"]})}

def get_employee(event):
    employee_id = event["path"].rsplit("/", 1)[1]
    item = TABLE.get(employee_id)
    if item is None:
        return {"statusCode": 404, "body": json.dumps({"error": "not found"})}
    return {"statusCode": 200, "body": json.dumps(dict(item, id=employee_id))}

ROUTES = {
    ("POST", "/employees"): post_employee,
    ("GET", "/employee"): get_employee,
}

def api_gateway(method, path, body=None):
    prefix = "/" + path.strip("/").split("/")[0]
    function = ROUTES.get((method, prefix))
    if function is None:
        return {"statusCode": 404, "body": "no route"}
    event = {"httpMethod": method, "path": path, "body": body}
    return function(event)

requests = [
    ("POST", "/employees", json.dumps({"id": "1234", "name": "Asha", "department": "Sales"})),
    ("GET", "/employee/1234", None),
    ("GET", "/employee/9999", None),
    ("DELETE", "/employees", None),
]

for method, path, body in requests:
    response = api_gateway(method, path, body)
    print("%-6s %-16s -> %d %s" % (method, path, response["statusCode"], response["body"]))
print("rows in table:", len(TABLE))
```

Output:

```text
POST   /employees       -> 201 {"stored": "1234"}
GET    /employee/1234   -> 200 {"name": "Asha", "department": "Sales", "id": "1234"}
GET    /employee/9999   -> 404 {"error": "not found"}
DELETE /employees       -> 404 no route
rows in table: 1
```

**Reading the output**

- The POST returns 201 and stores one row. The GET for `1234` finds it and returns 200 with the employee details.
- The GET for `9999` returns 404 from the function: the table has no such employee.
- The DELETE returns 404 "no route" from the gateway, before any function runs. The gateway only forwards methods and paths it knows.

**Line by line**

- `ROUTES` maps a method and the first part of the path to a function. This is the routing job of the API gateway.
- `get_employee` takes the ID from the end of the path, the way `GET /employee/1234` carries it.
- `TABLE` is shared by both functions and is the only place data lives, like DynamoDB.

## Common mistakes

- **"Serverless means there are no servers."** It feels right because you never see one. Servers exist. The provider manages them.
- **Keeping state inside the function.** It works on a warm container, then vanishes at a cold start. Keep shared data in DynamoDB, S3 or RDS.
- **Using one Lambda invocation for work that runs for hours.** It feels right because Lambda is "compute". Lambda has execution time limits and a managed runtime, so use containers or virtual machines.
- **Treating Lambda as the whole serverless application.** It feels right because Lambda runs the code. The stack also needs a database service and an HTTP gateway.
- **Ignoring lock-in and cold starts.** They are two of the three named drawbacks. Plan for both.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> What is the main advantage of serverless computing? A) Reduced manual server management. B) Enhanced data security. C) Increased physical infrastructure. D) Enhanced UI/UX design.</summary>

A. The provider manages the servers, so the developer concentrates on the code.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which is NOT a component typically required to complete a serverless stack on AWS? A) Compute service. B) Database service. C) Virtual machine service. D) HTTP gateway service.</summary>

C. A virtual machine is what serverless avoids. The stack is compute, database and HTTP gateway.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> What is the main role of AWS Lambda in a serverless stack? A) A database service. B) The compute service. C) Manages HTTP requests. D) Handles networking.</summary>

B. Lambda executes the application code and business logic. The API gateway handles the HTTP requests.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Which is considered a drawback of serverless deployment? A) High cost of operation. B) Vendor lock-in. C) Difficulty in scaling. D) Complex manual configuration.</summary>

B. Scaling is automatic and there is little configuration. Lock-in, cold start and long-running work are the named drawbacks.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> What happens during a cold start in AWS Lambda? A) The function runs instantly without delay. B) A new container is created because there is no existing warm container. C) The function fails. D) The function is triggered several times.</summary>

B. Lambda initialises a new execution environment and loads the code before it runs the function, so there is extra latency.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> A customer places an order in a mobile app. Name the services in order and what each does.</summary>

The request reaches API Gateway, which invokes Lambda. Lambda processes the order and saves the details in DynamoDB. The event then triggers additional processing, such as an SNS notification.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> A nightly job runs continuously for six hours. Is a single Lambda invocation a good fit? What would you use?</summary>

No. Lambda has execution time limits and a managed runtime, and you have no control over the environment. Use a container-based deployment or a virtual machine.

</details>

## Go deeper

- Course material for this session, serverless computing and AWS Lambda slides (BITS S1-26_AIMLCZG549).
- The AWS Lambda developer guide describes triggers, runtimes, limits and pricing. The 30 to 45 minute keep-alive figure comes from the course material and is not a documented guarantee. Not rechecked against the live documentation for this chapter.

## Check yourself

- I can explain that serverless still uses servers, run by the provider.
- I can describe the thumbnail example as an event-driven workflow.
- I can list the five steps of AWS Lambda and say what Lambda charges for.
- I can name the three parts of a serverless stack and give an example of each.
- I can trace a request from client to API gateway to Lambda to DynamoDB.
- I can state the three drawbacks and say when a cold start happens.

## Where to go next

- Previous: [Microservices in depth](/docs/bits/api-driven-cloud-architecture/session-3/microservices-in-depth).
- Next: [DevOps and CI/CD](/docs/bits/api-driven-cloud-architecture/session-3/devops-and-ci-cd).
- Related: [Containers, Docker and Kubernetes](/docs/bits/api-driven-cloud-architecture/session-3/containers-docker-and-kubernetes), the alternative for long-running work.
