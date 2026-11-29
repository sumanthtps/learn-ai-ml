---
id: bits-api-s1-grpc-versioning
title: "gRPC, API versioning and API examples"
sidebar_label: "4 · gRPC and versioning"
sidebar_position: 4
slug: /bits/api-driven-cloud-architecture/session-1/grpc-and-versioning
description: "RPC and gRPC with protocol buffers, how REST, GraphQL and gRPC compare, API versioning and semantic versioning, and well-known API examples."
tags: [bits, api]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** gRPC calls a function on a remote server through a typed contract, and versioning lets an API change without breaking the clients that depend on it.

:::note Not covered yet in class
The course deck covers this material, and the class had not reached it. The notes below follow the deck, slide by slide, and add a few small runnable demos.
:::

:::tip Before you start
- You should know what REST and GraphQL are: [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql).
- You should know what an API and an endpoint are: [API basics](/docs/bits/api-driven-cloud-architecture/session-1/api-basics).
- Reading time: about 20 minutes, plus the demos.
- After this chapter you can explain how an RPC call travels, read a proto file, choose between REST, GraphQL and gRPC, and decide whether a change needs a new major version.
:::

## In brief

- **RPC** (Remote Procedure Call) lets a client call a procedure on a remote server as if it were a local function.
- **gRPC** is Google's open-source RPC framework. It sends Protocol Buffers over HTTP/2 instead of JSON over HTTP.
- **A proto file** is the contract. From it, the compiler `protoc` generates client and server code in many languages.
- **Example**: a calculator service has `Add` and `Multiply`. The client calls `Add(2, 3)` and gets `5`.
- **Versioning**: when you change an API, clients must not break. A breaking change needs a new major version.
- **Semantic versioning**: X.Y.Z, meaning major, minor and patch. A movie API goes 1.0.0, 1.1.0, 1.1.1, 2.0.0.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| RPC | Remote Procedure Call, calling a procedure on another machine | `Add(2, 3)` runs on the server |
| Stub | Generated code that packs a call into a message and unpacks the reply | Client stub and server stub |
| Protocol Buffers | A compact binary format for messages, defined in a proto file | `message AddRequest` |
| `protoc` | The protocol buffer compiler that generates code | Produces Python, Java or Go classes |
| HTTP/2 | The newer HTTP version gRPC uses as its protocol | One connection, many calls |
| Breaking change | A change that makes client applications fail | Renaming a field |
| Semantic versioning | Version numbers X.Y.Z with fixed meaning | 2.11.1 |
| Patch | A backward-compatible bug fix | 1.1.0 to 1.1.1 |

## RPC

- **Remote Procedure Call (RPC)** is communication between a client and a remote server.
- It is used for distributed, client-server applications.

<Infographic src="/img/bits-api/s1-grpc-versioning-rpc-model.png" alt="Timeline of a remote procedure call: the caller (client process) sends a request message with the parameters, waits for the reply; the callee (server process) receives the request, executes the procedure and sends a reply message with the result; the caller then resumes execution" caption="Read top to bottom: the caller waits while the callee works, then resumes." />

- Reading of the figure:
  - The caller sends a request message that contains the remote procedure's parameters.
  - The callee waits for requests, receives one, starts the procedure and executes it.
  - The callee sends a reply with the result, then waits for the next request.
  - The caller waits for the reply, then resumes execution.

### How a call travels

<Infographic src="/img/bits-api/s1-grpc-versioning-rpc-stubs.jpeg" alt="A client node and client stub on the left, a server stub and server node on the right, joined through the network; numbered steps 1 to 10 show the call going down the client side, across, up the server side and the reply coming back" caption="Follow the numbers 1 to 10: down the client, across the network (3), up the server (4, 5), then back (6 to 10)." />

- **Client node and client stub**: the client node makes a procedure call, which is handled by the client stub. The stub packages the call into a message and sends it over the network.
- **Network**: the network carries the messages between the client and server stubs.
- **Server stub and server node**: the server stub receives the message, unpacks it and passes the call to the server node.
  - The server node processes the request and returns the result through the server stub.
  - The server stub sends it back over the network to the client stub.
- **Client node**: finally the client stub receives the response, unpacks it and delivers it to the client node.

```mermaid
sequenceDiagram
    participant CN as Client node
    participant CS as Client stub
    participant SS as Server stub
    participant SN as Server node
    CN->>CS: "Procedure call, for example Add(2, 3)"
    CS->>SS: "Packed request message over the network"
    SS->>SN: "Unpacked call"
    SN-->>SS: "Result"
    SS-->>CS: "Packed reply over the network"
    CS-->>CN: "Unpacked response, caller resumes"
```

## gRPC

- gRPC was initially created by Google in 2015.
- It is a robust open-source RPC framework to build scalable APIs.
- **Protocol Buffers** are used for data exchange, instead of JSON.
- It uses **HTTP/2** as the protocol, instead of HTTP.
- **`protoc`** is the compiler.
- It supports 10 or more languages: C# (.NET), C++, Dart, Go, Java, Kotlin, Node, Objective-C, PHP, Python and Ruby.

<Infographic src="/img/bits-api/s1-grpc-versioning-grpc-clients.png" alt="A gRPC server in a C++ service exchanges proto requests and proto responses with a gRPC stub in a Ruby client and a gRPC stub in an Android-Java client" caption="One server, clients in different languages, each with its own stub." />

- Reading of the figure: the service is written in C++, one client in Ruby and one in Android-Java. Every client uses a generated gRPC stub, and the messages in between are protocol buffers.

### The proto file (API definition)

<Infographic src="/img/bits-api/s1-grpc-versioning-proto-file.png" alt="A proto file defining service Greeter with one rpc SayHello that takes a HelloRequest and returns a HelloReply, a HelloRequest message with a string name, and a HelloReply message with a string message" caption="A service lists its calls. Each message lists its fields with numbers." />

- Reading of the figure: the `Greeter` service has one call, `SayHello`. The request carries a `name`, the reply carries a `message`. The `= 1` after a field is the field's number in the binary message.
- Once the proto file is defined, the protocol buffer compiler `protoc` generates code in the programming language you prefer.
- The generated code includes:
  - the classes and methods that create and parse the messages defined in the proto file;
  - client and server stubs that can be used to call the methods defined in the file.
- With a gRPC proto file you define the API in a language- and platform-neutral way, then generate code for several programming languages.

```mermaid
flowchart LR
    P["calculator.proto<br/>(the contract)"] --> C["protoc compiler"]
    C --> M["Message classes<br/>create and parse messages"]
    C --> CS["Client stub"]
    C --> SS["Server stub"]
    CS --> L1["Client in Python, Ruby, Java ..."]
    SS --> L2["Server in C++, Go, Python ..."]
```

### The calculator proto file

```protobuf
syntax = "proto3";
package calculator;

service Calculator {
  rpc Add (AddRequest) returns (AddResponse) {}
  rpc Multiply (MultiplyRequest) returns (MultiplyResponse) {}
}

message AddRequest {
  int32 a = 1;
  int32 b = 2;
}

message AddResponse {
  int32 result = 1;
}

message MultiplyRequest {
  double a = 1;
  double b = 2;
}

message MultiplyResponse {
  double result = 1;
}
```

- `syntax = "proto3"` selects the protocol buffers version 3 language.
- `service Calculator` lists two remote calls: `Add` and `Multiply`.
- `AddRequest` has two integers, `a` and `b`. `AddResponse` has one integer, `result`.
- `MultiplyRequest` has two doubles (decimal numbers). `MultiplyResponse` has one double.

:::note Correction
The calculator proto in the course material writes the type as `int` and names the last message `MultipleResponse`. Protocol buffers have no plain `int` type: use `int32` or `int64`. The response type must also match the name used in the service, so it is `MultiplyResponse`. The block above is the corrected version.
:::

### gRPC demo

- Reference: the gRPC Python quickstart at grpc.io.
- The proto file is `calculator.proto`.
- The server logic, implemented in Python, listens on a port.
- The client logic, implemented in Python, sends requests to the server and gets back the calculator results.

### Advantages and disadvantages

- **Advantages**
  - Simple, well-defined service interfaces and schema.
  - Polyglot: it supports multiple languages.
  - Lightweight and fast API.
  - Best for inter-service communication.
- **Disadvantages**
  - It may not be suitable for external-facing services.
  - Support for gRPC in browsers and mobile applications is still in the early stages. The grpc-Web extension is available for a limited set of browsers.

### Comparison of REST, GraphQL and gRPC

| Feature | Best API type |
| --- | --- |
| Ubiquitous standard for the web | REST |
| Data fetch | GraphQL |
| Browser support | REST and GraphQL |
| Request caching | REST |
| Code generation | gRPC has native support for 10 or more languages. GraphQL uses GraphQL Code Generator (third party). REST uses Swagger (third party). |
| Payload data structure | GraphQL: JSON. REST: JSON and XML. gRPC: Protocol Buffers. |

```mermaid
flowchart TD
    Q["What does the API need?"] --> W{"Open to browsers<br/>and the public web?"}
    W -->|"Yes, with request caching"| R["REST"]
    W -->|"Yes, client picks the data it fetches"| G["GraphQL"]
    W -->|"No, calls between internal services"| P["gRPC"]
```

## API versioning

- **API versioning** is the practice of managing changes to an API and making sure the changes do not disrupt clients.
- A good versioning strategy:
  - clearly communicates the changes made;
  - lets API consumers decide when to upgrade to the latest version, at their own pace.
- **Why it matters**
  - A third-party developer builds an integration on your API and expects it to be stable.
  - If you change the API without thinking of clients, you force them to change their own software.
  - Otherwise their applications can break when the updates are not accounted for.

### When to version an API

- Versioning is costly, in cost and effort, for API consumers and for developers.
- It is best to consider it for a **breaking change**: a change in the API that causes client applications to fail.
- Breaking changes are:
  - changing the format of request or response data, for example switching from JSON to XML;
  - changing the data type of a resource, for example from a string to an integer;
  - changing the name of a resource;
  - removing one or more resources, removing or changing properties or methods of a resource, or any other change to API functionality;
  - adding a new required field to client HTTP requests.
- This list comes from a HubSpot article on API versioning.

```mermaid
flowchart TD
    A["Change to the API"] --> B{"Can existing clients<br/>fail because of it?"}
    B -->|"Yes: format, type, name, removal,<br/>new required field"| C["Breaking change:<br/>new major version, X goes up"]
    B -->|"No, new feature"| D["Minor version, Y goes up"]
    B -->|"No, bug fix only"| E["Patch version, Z goes up"]
```

### Semantic versioning

- **Semantic versioning** is a versioning scheme that uses meaningful version numbers.
- A normal version number must take the form **X.Y.Z**, where X, Y and Z are non-negative integers and must not contain leading zeroes.
- X is the **major** version, Y is the **minor** version and Z is the **patch** version. Each element must increase numerically.
- Examples: `1.9.0` and `2.11.1`.
- **A real example**: the Google Maps JavaScript API. The course material lists the current version as 3.63.10a, dated 13 January 2026.
  - 3.63 is the major and minor version series.
  - 10 is the patch version within that series.
  - Letters such as a, d and b are sub-patch identifiers for minor updates and bug-fix builds.
  - The releases page is at developers.google.com/maps/documentation/javascript/releases.

| Part | Meaning | Rule |
| --- | --- | --- |
| Major | Incompatible API changes | A new major version means creating a new API. The version number is used in the URI to route to the correct host. |
| Minor | New, non-breaking functionality | Update the change logs so consumers know of the new functionality or bug fixes. |
| Patch | A fix for existing bugs, backward compatible | Introduces no new features. |

### Semantic versioning example: a movies API

| Version | What changed |
| --- | --- |
| 1.0.0 | Initial release. Basic movie information: title, director, release year and plot summary. |
| 1.1.0 | New features: users can search movies by genre or actor. |
| 1.1.1 | Patch: fixes bugs in 1.1.0. No new features. |
| 2.0.0 | Major release with significant changes, for example a new data format or new endpoints. It may not be backward compatible, so clients must update their code. |
| 2.1.0 | New features on 2.0.0, still backward compatible. |
| 2.1.1 | Patch: fixes bugs in 2.1.0. No new features. |

- Each version is reachable through its own endpoint:
  - `/api/v1.0.0/movies`: basic movie information in version 1.0.0.
  - `/api/v1.1.0/movies/search`: search by specific criteria in version 1.1.0.
  - `/api/v2.0.0/movies`: movie data in version 2.0.0.
  - `/api/v2.1.0/movies/search`: search in version 2.1.0.

## API examples (self study)

- **PetStore API**: Swagger Petstore, OpenAPI 3.0, at editor.swagger.io. Observe the JSON based API structure.
- **RapidAPI**: the world's largest public API marketplace, at rapidapi.com. Explore the APIs.
- **Conference API**: from the reference book "Mastering API Architecture: Design, Operate and Evolve API-Based Systems" by J. Gough and others, O'Reilly, 2023.
- **AsyncAPI specification**: at asyncapi.com. Mainly used for event-driven architectures.

## Code you can run

### A contract and a tiny RPC with the standard library

Real gRPC needs generated code and extra packages. This demo keeps the idea: a text contract, a server that exposes `Add` and `Multiply`, and a client stub that sends each call as one JSON line over a socket.

```python
import json, socketserver, threading

CONTRACT = """
service Calculator {
  rpc Add (AddRequest) returns (AddResponse)
  rpc Multiply (MultiplyRequest) returns (MultiplyResponse)
}
message AddRequest { int a = 1; int b = 2; }
message AddResponse { int result = 1; }
message MultiplyRequest { double a = 1; double b = 2; }
message MultiplyResponse { double result = 1; }
"""

class Calculator:
    def Add(self, a, b):
        return {"result": int(a) + int(b)}

    def Multiply(self, a, b):
        return {"result": float(a) * float(b)}

class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        for line in self.rfile:
            call = json.loads(line)
            method = getattr(Calculator(), call["method"], None)
            if method is None:
                reply = {"error": "unimplemented " + call["method"]}
            else:
                reply = method(**call["args"])
            self.wfile.write((json.dumps(reply) + "\n").encode())

socketserver.ThreadingTCPServer.daemon_threads = True
server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()

class Stub:
    def __init__(self, port):
        import socket
        self.file = socket.create_connection(("127.0.0.1", port)).makefile("rwb")

    def call(self, method, **args):
        self.file.write((json.dumps({"method": method, "args": args}) + "\n").encode())
        self.file.flush()
        return json.loads(self.file.readline())

stub = Stub(server.server_address[1])
print(len(CONTRACT.strip().splitlines()), "lines in the contract")
print("Add(2, 3) ->", stub.call("Add", a=2, b=3))
print("Multiply(1.5, 4.0) ->", stub.call("Multiply", a=1.5, b=4.0))
print("Divide(1, 2) ->", stub.call("Divide", a=1, b=2))
server.shutdown()
```

Printed output:

```text
8 lines in the contract
Add(2, 3) -> {'result': 5}
Multiply(1.5, 4.0) -> {'result': 6.0}
Divide(1, 2) -> {'error': 'unimplemented Divide'}
```

- **Reading the output**
  - `Add(2, 3)` returns 5 and `Multiply(1.5, 4.0)` returns 6.0. The caller wrote an ordinary-looking call and the server did the work, which is the RPC idea.
  - `Divide` is not in the contract, so the server answers with an error. A missing method is how a client and server drift apart when they do not share one contract.
  - A wrong result here, such as `Add` returning a string, would mean the server and the contract disagree.
- **Line by line**
  - `CONTRACT` is only text. In real gRPC `protoc` reads this file and generates the code. Here the client and server are written by hand, so nothing enforces it.
  - `Stub.call` plays the part of the client stub: it packs the call into a message (one JSON line), sends it over the network and unpacks the reply.
  - `Handler.handle` plays the server stub: it unpacks each line, finds the method by name with `getattr`, runs it and sends the reply.
  - `("127.0.0.1", 0)` asks the operating system for a free port.
  - Real gRPC differs in two ways: binary protocol buffers replace JSON, and HTTP/2 replaces the raw socket.

### Comparing semantic versions

Each part of X.Y.Z must be a non-negative integer with no leading zeroes. This function enforces that rule and classifies each upgrade of the movies API.

```python
def parse(text):
    parts = text.split(".")
    if len(parts) != 3 or not all(p.isdigit() and (p == "0" or not p.startswith("0")) for p in parts):
        raise ValueError(f"{text} is not X.Y.Z")
    return tuple(int(p) for p in parts)

def change_kind(old, new):
    a, b = parse(old), parse(new)
    if b <= a:
        return "not an upgrade"
    if b[0] > a[0]:
        return "major: breaking change, clients must update"
    if b[1] > a[1]:
        return "minor: new features, backward compatible"
    return "patch: bug fixes only"

releases = ["1.0.0", "1.1.0", "1.1.1", "2.0.0", "2.1.0", "2.1.1"]
for old, new in zip(releases, releases[1:]):
    print(f"{old} -> {new}: {change_kind(old, new)}")

print(sorted(["2.11.1", "2.9.0", "1.9.0"], key=parse))
print(sorted(["2.11.1", "2.9.0", "1.9.0"]))
for bad in ["01.2.3", "1.2", "1.x.0"]:
    try:
        parse(bad)
    except ValueError as e:
        print("rejected:", e)
for v in ["1.0.0", "1.1.0", "2.0.0", "2.1.0"]:
    print(f"/api/v{v}/movies")
```

Printed output:

```text
1.0.0 -> 1.1.0: minor: new features, backward compatible
1.1.0 -> 1.1.1: patch: bug fixes only
1.1.1 -> 2.0.0: major: breaking change, clients must update
2.0.0 -> 2.1.0: minor: new features, backward compatible
2.1.0 -> 2.1.1: patch: bug fixes only
['1.9.0', '2.9.0', '2.11.1']
['1.9.0', '2.11.1', '2.9.0']
rejected: 01.2.3 is not X.Y.Z
rejected: 1.2 is not X.Y.Z
rejected: 1.x.0 is not X.Y.Z
/api/v1.0.0/movies
/api/v1.1.0/movies
/api/v2.0.0/movies
/api/v2.1.0/movies
```

- **Reading the output**
  - The five upgrades of the movies API come out as minor, patch, major, minor and patch, matching the table.
  - Sorted as numbers, `2.9.0` comes before `2.11.1`. Sorted as plain text, `2.11.1` comes first, which is wrong, because the character `1` sorts before `9`. Always compare each part as an integer.
  - `01.2.3`, `1.2` and `1.x.0` break the X.Y.Z rule and are rejected.
- **Line by line**
  - `p == "0" or not p.startswith("0")` allows a lone zero but forbids leading zeroes such as `01`.
  - `b <= a` compares two tuples part by part, left to right, which is exactly the semantic version order.
  - The final loop prints the version-in-the-URI pattern from the course material.

:::note Added for this site
Google Maps 3.63.10a has a letter after the patch number, so it is not strict X.Y.Z. The `parse` function above rejects it on purpose. The letter is treated as a sub-patch identifier outside the X.Y.Z rule.
:::

## Common mistakes

- **Treating gRPC as a drop-in for public web APIs.** It is fast, so it feels like the best choice everywhere. Browser support is limited, so use it between services and keep REST or GraphQL for external clients.
- **Changing a field name and calling it a patch.** The change looks small. Renaming a resource or field is a breaking change, so it needs a new major version.
- **Versioning every change.** It feels safe, but each version costs consumers and developers effort. Version only for breaking changes, and use minor and patch for the rest.
- **Comparing versions as text.** `2.9.0` looks bigger than `2.11.1` as a string. Compare each part as a number.
- **Changing field numbers in a proto file.** It looks like a harmless rename. The number identifies the field in the binary message, so changing it breaks old clients.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> What is the job of the client stub and the server stub in an RPC call?</summary>

The client stub packs the call into a message and sends it over the network, and unpacks the reply. The server stub unpacks the message, passes the call to the server node, and packs the result back.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Name three differences between gRPC and REST.</summary>

gRPC sends Protocol Buffers instead of JSON, uses HTTP/2, and generates client and server code from a proto file with `protoc`.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> An API adds a new optional field to a response, and later adds a new required field to requests. Which version part changes each time?</summary>

The optional response field is non-breaking, so the minor version goes up (1.1.0 to 1.2.0). A new required request field makes existing clients fail, so it is a breaking change and the major version goes up (1.2.0 to 2.0.0).

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Pick REST, GraphQL or gRPC for each: public web API with caching, a mobile screen that needs data from five sources, calls between internal microservices.</summary>

REST for the public API with caching, GraphQL for the mobile screen, gRPC for the internal microservice calls. This follows the comparison table.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Why does the demo's `Divide` call fail, and how would a real gRPC setup catch this earlier?</summary>

The server has no `Divide` method. With real gRPC the client stub is generated from the same proto file as the server, so a call to a method not in the file fails to compile or is not generated at all, instead of failing when the call is made.

</details>

## Check yourself

- I can trace an RPC call through the client stub, the network and the server stub.
- I can read a proto file and name its service, calls and messages.
- I can state two advantages and two disadvantages of gRPC.
- I can choose between REST, GraphQL and gRPC for a given feature.
- I can say whether a change needs a major, minor or patch increase.

## Where to go next

- Next chapter: [Modern application requirements](/docs/bits/api-driven-cloud-architecture/session-2/modern-application-requirements).
- Related: [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql), for the two styles gRPC is compared with.
