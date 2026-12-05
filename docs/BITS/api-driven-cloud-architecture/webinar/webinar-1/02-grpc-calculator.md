---
id: bits-api-web1-grpc
title: "gRPC: Protocol Buffers and the calculator service, from proto file to client"
sidebar_label: "Webinar 1 · gRPC calculator"
sidebar_position: 3
slug: /bits/api-driven-cloud-architecture/webinar/web1/grpc
description: "What gRPC is for, how a proto file becomes server and client code, a calculator service built in small stages and run, why one open connection beats repeated calls, and a three-style comparison."
tags: [bits, api, webinar]
---

**In one line.** gRPC lets one service call a function on another service as if it were local, using a contract file, a compact binary format and one long-lived connection.

:::note Source and status
- Webinar 1 of API-driven Cloud Native Solutions (S1-26_AIMLCZG549), 24 November 2026.
- This chapter covers the gRPC part: the idea, the proto file, the calculator server and client, why one connection matters, and the closing comparison of REST, GraphQL and gRPC.
- The GraphQL part that sits in the middle of the webinar is in its own chapter, linked at the end.
- All code ran on Python 3.12.4 with `grpcio 1.64.1`, `grpcio-tools 1.64.1` and `protobuf 5.29.6`, the versions pinned in the package. Servers ran on the local machine and were stopped after each run.
- The package files `calculator_server.py` and `calculator_client.py` are shown without their docstrings and comments. The shown copies were run against the package's own generated files.
- Timings and byte counts are from one machine and one run each. The pattern is what to trust.
- The package README of this module mentions a `safe_call()` helper in the client. The client file has no such function.
- Added for this site: the byte counts through a counting relay, the timing of one connection against many, and a short streaming example.
- The webinar had no quiz. The practice questions at the end are added for this site.
:::

:::tip Before you start
- You should know what REST is and what a status code is: [Webinar 1, REST books API](/docs/bits/api-driven-cloud-architecture/webinar/web1/rest-api).
- You should know the idea of an RPC (calling a function in another program): [gRPC, API versioning and API examples](/docs/bits/api-driven-cloud-architecture/session-1/grpc-and-versioning).
- Reading time: about 45 minutes, plus 10 minutes to run the code.
- After this chapter you can:
  - write a `.proto` file and say what each line gives you;
  - generate the code, then write and run a gRPC server and client;
  - explain what the first and the repeat call cost in bytes, and compare the three API styles.
:::

## In 30 seconds

- Everyday example: a shop's till (order service) must tell the stock room (inventory service) the moment something sells.
- Calling the stock room by letter each time (a new HTTP request) is slow when thousands of sales come in.
- gRPC is a phone line that stays open. Both sides agree in advance, in a contract, what each message looks like.
- The messages are short binary codes, not readable text, so they are smaller and faster to read by machines.
- Analogy: REST is a public counter with a printed menu, gRPC is a private intercom between two rooms of the same kitchen.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| RPC | Remote procedure call: calling a function that runs in another program | `stub.Add(request)` |
| Protocol Buffers (protobuf) | A compact binary format for structured data | `Request(a=10, b=20)` becomes 4 bytes |
| `.proto` file | The contract: the messages and the functions two services share | `calculator.proto` |
| Stub | Generated client-side object with one method per RPC | `CalculatorStub(channel)` |
| Servicer | Generated server-side base class you fill in | `CalculatorServicer` |
| Channel | The long-lived connection from client to server | `grpc.insecure_channel(...)` |
| HTTP/2 | A newer HTTP that multiplexes many calls on one connection | Several calls in flight on one socket |
| Multiplexing | Many calls sharing one connection at the same time | Two requests, one socket |
| Streaming | A call that sends or receives a series of messages | Ticks arriving one by one |
| Serialisation | Turning an object into bytes to send it | `SerializeToString()` |

## Why gRPC exists

- gRPC is a framework for remote procedure calls. The project's own FAQ expands the name as "gRPC Remote Procedure Calls".
- Imagine a large application built from several microservices: an order service, a payment service, an inventory service and a notification service.
- GraphQL is a layer between the user interface and the back end. gRPC is a different thing: communication from service to service.
- Example: an e-commerce application during a festival sale. Orders are triggered continuously.
- The payment service is triggered again and again, each time an order is placed.
- When two or more services need a mutual, immediate and continuous exchange of information, gRPC is the tool.

```mermaid
flowchart LR
  O["Order service"] -- "gRPC call" --> P["Payment service"]
  O -- "gRPC call" --> I["Inventory service"]
  O -- "gRPC call" --> N["Notification service"]
  UI["User interface"] -. "GraphQL or REST<br/>(not gRPC)" .-> O
```

- Caption: the order service fans out to three services over gRPC; the user interface talks to it with a different style.

:::note Correction
- The FAQ of the project spells the name as "gRPC Remote Procedure Calls". The `g` is not tied to a company name there.
:::

## What gRPC uses instead of HTTP resources

- REST exposes HTTP resources and defined operations on them.
- gRPC does not. It works with Protocol Buffers, often called protobuf.
- Protobuf is a serialisation format that gRPC commonly uses.
- REST APIs commonly exchange JSON. JSON is text that serialises structured data.
- Protobuf is a binary representation. It reduces the message size, and serialisation happens inside it.
- A `.proto` file is the contract between a client and a server.
- One side is the client and the other is the server. Every service you have is added through a `.proto` file.
- The transport is HTTP/2, with multiplexing and native streaming.

**Worked example (measured).** The request "a is 10, b is 20" in JSON and in protobuf.

1. JSON text `{"a":10,"b":20}` is 15 bytes.
2. Protobuf needs a tag byte and a value byte for each field: `08 0a` for a, `10 14` for b. That is 4 bytes.
3. The tag byte says "field number, type", and the number 10 is `0a` in hex.

- In words: the field names are not sent. Both sides learned them from the contract.

## The contract and the code it makes

- The calculator example has a server and a client. There is no user interface: it is service-to-service communication.
- The server holds the logic. It has four methods: add, subtract, multiply and divide.
- The client calls these server methods. The client holds no logic of its own.
- The `.proto` file is the main file: it describes the request coming from the client and the response coming from the server.
- Many services can be described in the same `.proto` file.

:::note Correction
- The `.proto` file declares the calls and the message shapes. It does not hold the calculation. The logic lives in the server code, in `calculator_server.py`.
:::

```mermaid
flowchart TB
  P["calculator.proto<br/>(the contract)"] -- "protoc" --> A["calculator_pb2.py<br/>(message classes)"]
  P -- "protoc plus gRPC plugin" --> B["calculator_pb2_grpc.py<br/>(Stub and Servicer)"]
  A --> S["calculator_server.py<br/>(you write the logic)"]
  B --> S
  A --> C["calculator_client.py<br/>(you write the calls)"]
  B --> C
```

- Caption: one contract file produces the two generated files, and both programs import them.

## Build the calculator in stages

```mermaid
flowchart LR
  G1["1 contract and bytes"] --> G2["2 generated code"]
  G2 --> G3["3 Add only, server and client"]
  G3 --> G4["4 four methods and errors"]
  G4 --> G5["5 the package's own files"]
  G5 --> G6["6 one connection"]
  G6 --> G7["7 streaming (added)"]
```

- Caption: each stage adds one idea and ends at the package's own server and client.

### Stage 1: the contract and what goes on the wire

- The smallest step: write the contract, generate code from it, and look at the bytes of one message.
- The block writes `calculator.proto` into a temporary folder and runs the protobuf compiler `protoc` from Python.

```python
import json
import os
import sys
import tempfile

from grpc_tools import protoc

PROTO = """syntax = "proto3";

package calculator;

service Calculator {
  rpc Add (Request) returns (Response) {}
  rpc Subtract (Request) returns (Response) {}
  rpc Multiply (Request) returns (Response) {}
  rpc Divide (Request) returns (Response) {}
}

message Request {
  int32 a = 1;
  int32 b = 2;
}

message Response {
  int32 result = 1;
}
"""

folder = tempfile.mkdtemp()
with open(os.path.join(folder, "calculator.proto"), "w") as f:
    f.write(PROTO)
code = protoc.main(["protoc", "-I" + folder, "--python_out=" + folder, "--grpc_python_out=" + folder, os.path.join(folder, "calculator.proto")])
print("protoc exit code", code)
print(sorted(os.listdir(folder)))

sys.path.insert(0, folder)
import calculator_pb2

request = calculator_pb2.Request(a=10, b=20)
wire = request.SerializeToString()
print("protobuf bytes", wire, len(wire))
as_json = json.dumps({"a": 10, "b": 20}, separators=(",", ":"))
print("json text", as_json, len(as_json.encode()))

back = calculator_pb2.Request.FromString(wire)
print("decoded", back.a, back.b)
print("zero is not sent:", calculator_pb2.Request(a=0, b=20).SerializeToString())
print("big values:", calculator_pb2.Request(a=2_000_000_000, b=-1).SerializeToString().hex())
```

**Reading the output.**

```text
protoc exit code 0
['calculator.proto', 'calculator_pb2.py', 'calculator_pb2_grpc.py']
protobuf bytes b'\x08\n\x10\x14' 4
json text {"a":10,"b":20} 15
decoded 10 20
zero is not sent: b'\x10\x14'
big values: 0880a8d6b90710ffffffffffffffffff01
```

- Exit code `0` means `protoc` succeeded. It wrote two Python files next to the proto file.
- The request is `08 0a 10 14`: 4 bytes. The same data as JSON is 15 bytes.
- Decoding the bytes returns `10 20`.
- A field equal to zero is not sent at all: with `a=0` only `10 14` appears.
- Large values and negative values are longer. `-1` in a 32-bit integer takes 10 bytes.

**Line by line.**

- `message Request` with `int32 a = 1;` means: field number 1 is the integer `a`. The number, not the name, goes on the wire.
- `service Calculator` lists four calls. Each takes a `Request` and gives back a `Response`.
- `protoc.main([...])` is the same program as the command `python -m grpc_tools.protoc`.
- `--grpc_python_out` is what produces the second file, with the stub and the servicer.

### Stage 2: what the generated code contains

- Before writing a server, look at what the generator made.

```python
import json
import os
import sys
import tempfile

from grpc_tools import protoc

PROTO = """syntax = "proto3";

package calculator;

service Calculator {
  rpc Add (Request) returns (Response) {}
  rpc Subtract (Request) returns (Response) {}
  rpc Multiply (Request) returns (Response) {}
  rpc Divide (Request) returns (Response) {}
}

message Request {
  int32 a = 1;
  int32 b = 2;
}

message Response {
  int32 result = 1;
}
"""

folder = tempfile.mkdtemp()
with open(os.path.join(folder, "calculator.proto"), "w") as f:
    f.write(PROTO)
protoc.main(["protoc", "-I" + folder, "--python_out=" + folder, "--grpc_python_out=" + folder, os.path.join(folder, "calculator.proto")])
sys.path.insert(0, folder)
import calculator_pb2
import calculator_pb2_grpc

service = calculator_pb2.DESCRIPTOR.services_by_name["Calculator"]
print("service", service.full_name)
for method in service.methods:
    print("  rpc", method.name, method.input_type.name, "->", method.output_type.name, "path /%s/%s" % (service.full_name, method.name))
for name in ("Request", "Response"):
    message = calculator_pb2.DESCRIPTOR.message_types_by_name[name]
    print("message", name, [(f.name, f.number, f.type) for f in message.fields])
print([n for n in dir(calculator_pb2_grpc) if n.startswith("Calculator") or n.startswith("add_")])
print([n for n in vars(calculator_pb2_grpc.CalculatorServicer) if n[0].isupper()])
try:
    calculator_pb2_grpc.CalculatorServicer().Add(calculator_pb2.Request(a=1, b=2), None)
except Exception as error:
    print(type(error).__name__, error)
```

**Reading the output.**

```text
service calculator.Calculator
  rpc Add Request -> Response path /calculator.Calculator/Add
  rpc Subtract Request -> Response path /calculator.Calculator/Subtract
  rpc Multiply Request -> Response path /calculator.Calculator/Multiply
  rpc Divide Request -> Response path /calculator.Calculator/Divide
message Request [('a', 1, 5), ('b', 2, 5)]
message Response [('result', 1, 5)]
['Calculator', 'CalculatorServicer', 'CalculatorStub', 'add_CalculatorServicer_to_server']
['Add', 'Subtract', 'Multiply', 'Divide']
AttributeError 'NoneType' object has no attribute 'set_code'
```

- The service is `calculator.Calculator`, with four calls. Each call has a path such as `/calculator.Calculator/Add`. That path is what the client sends on the wire to say which function it wants.
- `Request` has fields `a` (number 1) and `b` (number 2). Type `5` is the code for a 32-bit integer.
- The grpc file offers `CalculatorStub` for clients, `CalculatorServicer` for servers and `add_CalculatorServicer_to_server`.
- The base `CalculatorServicer.Add` does nothing useful. It tries to set an error code on a missing context, which is why the last line fails with an `AttributeError` here. On a real server it would answer "unimplemented".

**Line by line.**

- `DESCRIPTOR.services_by_name["Calculator"]` reads the service description out of the generated module.
- `vars(CalculatorServicer)` shows the four methods you are expected to override.

### Stage 3: the smallest working server and client

- One method, `Add`, a server on a free local port and a client that calls it, in one script.

```python
import json
import os
import sys
import tempfile

from grpc_tools import protoc

PROTO = """syntax = "proto3";

package calculator;

service Calculator {
  rpc Add (Request) returns (Response) {}
  rpc Subtract (Request) returns (Response) {}
  rpc Multiply (Request) returns (Response) {}
  rpc Divide (Request) returns (Response) {}
}

message Request {
  int32 a = 1;
  int32 b = 2;
}

message Response {
  int32 result = 1;
}
"""

folder = tempfile.mkdtemp()
with open(os.path.join(folder, "calculator.proto"), "w") as f:
    f.write(PROTO)
from concurrent import futures

import grpc

protoc.main(["protoc", "-I" + folder, "--python_out=" + folder, "--grpc_python_out=" + folder, os.path.join(folder, "calculator.proto")])
sys.path.insert(0, folder)
import calculator_pb2
import calculator_pb2_grpc


class CalculatorServicer(calculator_pb2_grpc.CalculatorServicer):
    def Add(self, request, context):
        return calculator_pb2.Response(result=request.a + request.b)


server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
calculator_pb2_grpc.add_CalculatorServicer_to_server(CalculatorServicer(), server)
port = server.add_insecure_port("127.0.0.1:0")
server.start()
print("server listening on a free local port")

with grpc.insecure_channel("127.0.0.1:%d" % port) as channel:
    stub = calculator_pb2_grpc.CalculatorStub(channel)
    response = stub.Add(calculator_pb2.Request(a=10, b=20), timeout=5)
    print("Add: 10 + 20 =", response.result)
    try:
        stub.Subtract(calculator_pb2.Request(a=20, b=10), timeout=5)
    except grpc.RpcError as error:
        print("Subtract:", error.code(), "-", error.details())

server.stop(0)
```

**Reading the output.**

```text
server listening on a free local port
Add: 10 + 20 = 30
Subtract: StatusCode.UNIMPLEMENTED - Method not implemented!
```

- `Add: 10 + 20 = 30`: the client called a function that ran in the server.
- `Subtract` was not written, so the server answers with `StatusCode.UNIMPLEMENTED` and the text "Method not implemented!".
- A wrong value would be a hang with no output. That happens if the server is not started or the port is wrong. The `timeout=5` makes a call fail instead of waiting for ever.

**Line by line.**

- `class CalculatorServicer(calculator_pb2_grpc.CalculatorServicer)` keeps the generated methods, and `Add` replaces one of them.
- `add_insecure_port("127.0.0.1:0")` asks the system for a free port and returns it. "Insecure" means no encryption, which is fine on one machine.
- `with grpc.insecure_channel(...)` opens the long-lived connection and closes it at the end.
- `stub.Add(...)` looks like a local call. The stub serialises the request, sends it and decodes the reply.

### Stage 4: all four methods, and what happens when a call fails

- Add the other three methods, the divide-by-zero guard and a helper that turns errors into text.

```python
import json
import os
import sys
import tempfile

from grpc_tools import protoc

PROTO = """syntax = "proto3";

package calculator;

service Calculator {
  rpc Add (Request) returns (Response) {}
  rpc Subtract (Request) returns (Response) {}
  rpc Multiply (Request) returns (Response) {}
  rpc Divide (Request) returns (Response) {}
}

message Request {
  int32 a = 1;
  int32 b = 2;
}

message Response {
  int32 result = 1;
}
"""

folder = tempfile.mkdtemp()
with open(os.path.join(folder, "calculator.proto"), "w") as f:
    f.write(PROTO)
from concurrent import futures

import grpc

protoc.main(["protoc", "-I" + folder, "--python_out=" + folder, "--grpc_python_out=" + folder, os.path.join(folder, "calculator.proto")])
sys.path.insert(0, folder)
import calculator_pb2
import calculator_pb2_grpc


class CalculatorServicer(calculator_pb2_grpc.CalculatorServicer):
    def Add(self, request, context):
        return calculator_pb2.Response(result=request.a + request.b)

    def Subtract(self, request, context):
        return calculator_pb2.Response(result=request.a - request.b)

    def Multiply(self, request, context):
        return calculator_pb2.Response(result=request.a * request.b)

    def Divide(self, request, context):
        if request.b == 0:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details("Division by zero")
            return calculator_pb2.Response()
        return calculator_pb2.Response(result=int(request.a / request.b))


server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
calculator_pb2_grpc.add_CalculatorServicer_to_server(CalculatorServicer(), server)
port = server.add_insecure_port("127.0.0.1:0")
server.start()


def call(stub, name, a, b):
    try:
        reply = getattr(stub, name)(calculator_pb2.Request(a=a, b=b), timeout=5)
        return reply.result
    except grpc.RpcError as error:
        return "%s: %s" % (error.code().name, error.details())


with grpc.insecure_channel("127.0.0.1:%d" % port) as channel:
    stub = calculator_pb2_grpc.CalculatorStub(channel)
    print("Add 10 20 ->", call(stub, "Add", 10, 20))
    print("Subtract 20 10 ->", call(stub, "Subtract", 20, 10))
    print("Multiply 10 20 ->", call(stub, "Multiply", 10, 20))
    print("Divide 20 5 ->", call(stub, "Divide", 20, 5))
    print("Divide 7 2 ->", call(stub, "Divide", 7, 2))
    print("Divide -7 2 ->", call(stub, "Divide", -7, 2))
    print("Divide 1 0 ->", call(stub, "Divide", 1, 0))
    print("Add 2147483647 1 ->", call(stub, "Add", 2147483647, 1).split(":")[0])
    try:
        calculator_pb2.Request(a=2**31, b=0)
    except ValueError as error:
        print("client side:", error)

server.stop(0)
```

**Reading the output.**

```text
Add 10 20 -> 30
Subtract 20 10 -> 10
Multiply 10 20 -> 200
Divide 20 5 -> 4
Divide 7 2 -> 3
Divide -7 2 -> -3
Divide 1 0 -> INVALID_ARGUMENT: Division by zero
Add 2147483647 1 -> UNKNOWN
client side: Value out of range: 2147483648
```

- The four first lines are the demonstration's four calls with the same numbers: 30, 10, 200 and 4.
- `Divide 7 2` gives `3` and `Divide -7 2` gives `-3`. The server divides as floats and cuts the result with `int()`, so the fraction is lost.
- `Divide 1 0` is refused with `INVALID_ARGUMENT` and the message "Division by zero". The server sets the status instead of crashing.
- `Add 2147483647 1` gives `UNKNOWN`. The sum, 2147483648, does not fit in a 32-bit integer, so building the `Response` fails inside the server.
- The client refuses `2**31` before sending: `Value out of range`.

**Line by line.**

- `context.set_code(...)` and `context.set_details(...)` are how a server reports an error without raising one.
- `error.code().name` and `error.details()` read the status on the client side. `grpc.RpcError` is the exception type for every failed call.
- `getattr(stub, name)` picks the method by its name, so one helper serves all four calls.

### Stage 5: the package's own server and client

- The package's files are the stage 4 code plus settings from `.env`, logging and a `serve()` function.
- The settings file reads the host (`[::]`), the port (50051), the client target (`localhost:50051`) and the number of worker threads (10).

```python
import os

from dotenv import load_dotenv

load_dotenv()


class Settings:
    GRPC_HOST: str = os.getenv("GRPC_HOST", "[::]")
    GRPC_PORT: int = int(os.getenv("GRPC_PORT", "50051"))
    GRPC_CLIENT_TARGET: str = os.getenv("GRPC_CLIENT_TARGET", "localhost:50051")
    MAX_WORKERS: int = int(os.getenv("GRPC_MAX_WORKERS", "10"))


settings = Settings()
```

```python
from concurrent import futures
import logging

import grpc
import calculator_pb2
import calculator_pb2_grpc
from config import settings

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("calculator_server")


class CalculatorServicer(calculator_pb2_grpc.CalculatorServicer):
    def Add(self, request, context):
        result = request.a + request.b
        logger.info("Add(%s, %s) = %s", request.a, request.b, result)
        return calculator_pb2.Response(result=result)

    def Subtract(self, request, context):
        result = request.a - request.b
        logger.info("Subtract(%s, %s) = %s", request.a, request.b, result)
        return calculator_pb2.Response(result=result)

    def Multiply(self, request, context):
        result = request.a * request.b
        logger.info("Multiply(%s, %s) = %s", request.a, request.b, result)
        return calculator_pb2.Response(result=result)

    def Divide(self, request, context):
        if request.b == 0:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details("Division by zero")
            return calculator_pb2.Response()
        result = request.a / request.b
        logger.info("Divide(%s, %s) = %s", request.a, request.b, result)
        return calculator_pb2.Response(result=int(result))


def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=settings.MAX_WORKERS))
    calculator_pb2_grpc.add_CalculatorServicer_to_server(CalculatorServicer(), server)
    bind_address = f"{settings.GRPC_HOST}:{settings.GRPC_PORT}"
    server.add_insecure_port(bind_address)
    logger.info("Starting Calculator gRPC server on %s", bind_address)
    server.start()
    server.wait_for_termination()


if __name__ == "__main__":
    serve()
```

```python
import grpc
import calculator_pb2
import calculator_pb2_grpc
from config import settings


def run():
    with grpc.insecure_channel(settings.GRPC_CLIENT_TARGET) as channel:
        stub = calculator_pb2_grpc.CalculatorStub(channel)

        response = stub.Add(calculator_pb2.Request(a=10, b=20))
        print("Add: 10 + 20 =", response.result)

        response = stub.Subtract(calculator_pb2.Request(a=20, b=10))
        print("Subtract: 20 - 10 =", response.result)

        response = stub.Multiply(calculator_pb2.Request(a=10, b=20))
        print("Multiply: 10 * 20 =", response.result)

        response = stub.Divide(calculator_pb2.Request(a=20, b=5))
        print("Divide: 20 / 5 =", response.result)


if __name__ == "__main__":
    run()
```

- To run them: copy `.env.example` to `.env`, start the server in one terminal with `python calculator_server.py`, then run `python calculator_client.py` in another.

**Reading the output.**

- The client prints:

```text
Add: 10 + 20 = 30
Subtract: 20 - 10 = 10
Multiply: 10 * 20 = 200
Divide: 20 / 5 = 4
```

- The server prints:

```text
INFO Starting Calculator gRPC server on [::]:50051
INFO Add(10, 20) = 30
INFO Subtract(20, 10) = 10
INFO Multiply(10, 20) = 200
INFO Divide(20, 5) = 4.0
```

- The four client lines match the four calls of the demonstration, with `a` as 10 and `b` as 20 from the client side.
- The server log shows `Divide(20, 5) = 4.0`: it computed a float, then sent `4` as an integer.
- No user interface is involved. This is one program calling another.

**Line by line.**

- `ThreadPoolExecutor(max_workers=settings.MAX_WORKERS)` lets the server handle up to 10 calls at once.
- `server.wait_for_termination()` keeps the process alive until you press Ctrl+C.
- The `*_pb2.py` and `*_pb2_grpc.py` files are generated. Never edit them. Regenerate them after any change to the proto file with `python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. calculator.proto`.

:::note Added for this site
- The package files for this module were run unmodified apart from the removal of docstrings and comments, with the pinned `grpcio 1.64.1`.
:::

## Many REST calls against one gRPC connection

- Consider REST polling: many microservices keep asking a server for information.
- Every time an API call is triggered, the client fetches from the server again.
- That makes many open connections. Many calls bring latency.
- A server can also break between so many calls. In bigger applications, calls that are not closed in time can bring the application or the server down.
- gRPC avoids this. When two services communicate, the connection is made once.
- Events arrive continuously over it. The connection stops only when the application stops sending requests.
- Until then, the `.proto` serialisation carries every request and response between client and server.
- So, instead of a new connection from client to server each time, one connection and one serialised conversation is used.

```mermaid
sequenceDiagram
  participant C as Client
  participant S as Server
  Note over C,S: One connection, opened once
  C->>S: call 1 (full headers, 408 bytes sent)
  S-->>C: reply 1
  C->>S: call 2 (headers mostly reused)
  S-->>C: reply 2
  C->>S: call 3 (62 bytes sent)
  S-->>C: reply 3
  Note over C,S: Closed only when the work stops
```

- Caption: the first call carries the set-up; later calls reuse it. The byte numbers are from the relay run below.

**Worked example.** Time 200 calls on one channel, then 200 calls that each open a new channel.

1. One channel: the connection is paid for once.
2. A new channel per call: every call pays for the connection and the set-up.
3. Compare the milliseconds per call.

```python
import json
import os
import sys
import tempfile

from grpc_tools import protoc

PROTO = """syntax = "proto3";

package calculator;

service Calculator {
  rpc Add (Request) returns (Response) {}
  rpc Subtract (Request) returns (Response) {}
  rpc Multiply (Request) returns (Response) {}
  rpc Divide (Request) returns (Response) {}
}

message Request {
  int32 a = 1;
  int32 b = 2;
}

message Response {
  int32 result = 1;
}
"""

folder = tempfile.mkdtemp()
with open(os.path.join(folder, "calculator.proto"), "w") as f:
    f.write(PROTO)
import time
from concurrent import futures

import grpc

protoc.main(["protoc", "-I" + folder, "--python_out=" + folder, "--grpc_python_out=" + folder, os.path.join(folder, "calculator.proto")])
sys.path.insert(0, folder)
import calculator_pb2
import calculator_pb2_grpc


class CalculatorServicer(calculator_pb2_grpc.CalculatorServicer):
    def Add(self, request, context):
        return calculator_pb2.Response(result=request.a + request.b)


server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
calculator_pb2_grpc.add_CalculatorServicer_to_server(CalculatorServicer(), server)
port = server.add_insecure_port("127.0.0.1:0")
server.start()
target = "127.0.0.1:%d" % port
request = calculator_pb2.Request(a=10, b=20)

for round_number in (1, 2):
    n = 200
    with grpc.insecure_channel(target) as channel:
        stub = calculator_pb2_grpc.CalculatorStub(channel)
        stub.Add(request, timeout=5)
        start = time.perf_counter()
        for _ in range(n):
            stub.Add(request, timeout=5)
        reuse = (time.perf_counter() - start) / n * 1000
    start = time.perf_counter()
    for _ in range(n):
        with grpc.insecure_channel(target) as channel:
            calculator_pb2_grpc.CalculatorStub(channel).Add(request, timeout=5)
    fresh = (time.perf_counter() - start) / n * 1000
    print("round %d: one channel %.3f ms per call | a new channel per call %.3f ms per call | ratio %.1f" % (round_number, reuse, fresh, fresh / reuse))

server.stop(0)
```

**Reading the output.**

```text
round 1: one channel 0.202 ms per call | a new channel per call 0.505 ms per call | ratio 2.5
round 2: one channel 0.127 ms per call | a new channel per call 0.498 ms per call | ratio 3.9
```

- With one channel a call takes between 0.1 and 0.2 ms. With a new channel each time it is between 2 and 4 times slower in these runs.
- This is a loopback test on one machine. Over a real network each new connection also costs round trips, so the gap would be larger.
- Run it again and the numbers move. Trust the ratio, not the exact milliseconds.

**Line by line.**

- The first `stub.Add` before the timer is a warm-up, so the set-up of the first channel is not counted.
- `fresh` builds a channel and stub inside the loop. That is the "many connections" case.

:::note Added for this site
- HTTP/1.1 clients can also reuse a connection (keep-alive). The first REST chapter measured three calls on one socket, each costing the same 73 bytes up and 256 down.
- The bigger difference is per-call cost. HTTP/1.1 sends full text headers every time. HTTP/2 remembers headers, so repeat gRPC calls shrink.
:::

- The next block counts the bytes through a small relay that sits between the client and the server.

```python
import json
import os
import sys
import tempfile

from grpc_tools import protoc

PROTO = """syntax = "proto3";

package calculator;

service Calculator {
  rpc Add (Request) returns (Response) {}
  rpc Subtract (Request) returns (Response) {}
  rpc Multiply (Request) returns (Response) {}
  rpc Divide (Request) returns (Response) {}
}

message Request {
  int32 a = 1;
  int32 b = 2;
}

message Response {
  int32 result = 1;
}
"""

folder = tempfile.mkdtemp()
with open(os.path.join(folder, "calculator.proto"), "w") as f:
    f.write(PROTO)
import socket
import threading
import time
from concurrent import futures

import grpc

protoc.main(["protoc", "-I" + folder, "--python_out=" + folder, "--grpc_python_out=" + folder, os.path.join(folder, "calculator.proto")])
sys.path.insert(0, folder)
import calculator_pb2
import calculator_pb2_grpc


class CalculatorServicer(calculator_pb2_grpc.CalculatorServicer):
    def Add(self, request, context):
        return calculator_pb2.Response(result=request.a + request.b)


class Relay:
    def __init__(self, target_port):
        self.up = 0
        self.down = 0
        self.target_port = target_port
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(5)
        self.port = self.listener.getsockname()[1]
        threading.Thread(target=self.accept, daemon=True).start()

    def accept(self):
        while True:
            client, _ = self.listener.accept()
            upstream = socket.create_connection(("127.0.0.1", self.target_port))
            threading.Thread(target=self.pump, args=(client, upstream, "up"), daemon=True).start()
            threading.Thread(target=self.pump, args=(upstream, client, "down"), daemon=True).start()

    def pump(self, source, sink, direction):
        try:
            while True:
                data = source.recv(65536)
                if not data:
                    break
                setattr(self, direction, getattr(self, direction) + len(data))
                sink.sendall(data)
        except OSError:
            pass

    def snapshot(self):
        time.sleep(0.15)
        return self.up, self.down


server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
calculator_pb2_grpc.add_CalculatorServicer_to_server(CalculatorServicer(), server)
port = server.add_insecure_port("127.0.0.1:0")
server.start()
relay = Relay(port)

with grpc.insecure_channel("127.0.0.1:%d" % relay.port) as channel:
    stub = calculator_pb2_grpc.CalculatorStub(channel)
    before = relay.snapshot()
    for call in range(1, 7):
        stub.Add(calculator_pb2.Request(a=10, b=20), timeout=5)
        after = relay.snapshot()
        print("call %d: client sent %d bytes, server sent %d bytes" % (call, after[0] - before[0], after[1] - before[1]))
        before = after

print("message sizes: request", len(calculator_pb2.Request(a=10, b=20).SerializeToString()), "response", len(calculator_pb2.Response(result=30).SerializeToString()))
server.stop(0)
```

**Reading the output.**

```text
call 1: client sent 408 bytes, server sent 250 bytes
call 2: client sent 96 bytes, server sent 100 bytes
call 3: client sent 81 bytes, server sent 83 bytes
call 4: client sent 96 bytes, server sent 83 bytes
call 5: client sent 62 bytes, server sent 83 bytes
call 6: client sent 96 bytes, server sent 83 bytes
message sizes: request 4 response 2
```

- Call 1: the client sent 408 bytes and the server sent 250. That includes the HTTP/2 set-up, settings and the first copies of all headers.
- Call 3 onwards: 62 bytes up and 83 down. Calls 4 and 6 send 34 bytes more. These are probably housekeeping frames; the run does not identify them.
- The messages themselves are 4 bytes and 2 bytes. The rest is framing, which is small and fixed.
- A REST `GET` in the previous chapter sent 73 bytes of request and 126 bytes of response headers on every call. HTTP/1.1 does not compress them.

**Line by line.**

- `Relay` accepts the client connection, opens one to the real server and copies bytes both ways, adding up the sizes.
- `snapshot` waits 0.15 s so late frames are counted before the numbers are read.

## Streaming on the same connection

- The same connection can carry a stream. The server sends several messages for a single request.
- This is what native streaming means: the answer arrives as a series, not as one response.

:::note Added for this site
- The webinar package has only simple one-request, one-response calls. Its README lists streaming as a future enhancement.
- The block below is a separate small service with a server-streaming call, so you can see the idea run.
:::

```python
import os
import sys
import tempfile
import time
from concurrent import futures

import grpc
from grpc_tools import protoc

PROTO = """syntax = "proto3";

package ticker;

service Ticker {
  rpc Count (Limit) returns (stream Tick) {}
}

message Limit {
  int32 upto = 1;
}

message Tick {
  int32 n = 1;
}
"""

folder = tempfile.mkdtemp()
with open(os.path.join(folder, "ticker.proto"), "w") as f:
    f.write(PROTO)
protoc.main(["protoc", "-I" + folder, "--python_out=" + folder, "--grpc_python_out=" + folder, os.path.join(folder, "ticker.proto")])
sys.path.insert(0, folder)
import ticker_pb2
import ticker_pb2_grpc


class TickerServicer(ticker_pb2_grpc.TickerServicer):
    def Count(self, request, context):
        for n in range(1, request.upto + 1):
            time.sleep(0.1)
            yield ticker_pb2.Tick(n=n)


server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
ticker_pb2_grpc.add_TickerServicer_to_server(TickerServicer(), server)
port = server.add_insecure_port("127.0.0.1:0")
server.start()

with grpc.insecure_channel("127.0.0.1:%d" % port) as channel:
    stub = ticker_pb2_grpc.TickerStub(channel)
    start = time.perf_counter()
    for tick in stub.Count(ticker_pb2.Limit(upto=5), timeout=10):
        print("tick %d arrived after %.1f s" % (tick.n, time.perf_counter() - start))

server.stop(0)
```

**Reading the output.**

```text
tick 1 arrived after 0.1 s
tick 2 arrived after 0.2 s
tick 3 arrived after 0.3 s
tick 4 arrived after 0.4 s
tick 5 arrived after 0.5 s
```

- One request produced five ticks, each arriving about 0.1 s after the previous one, not all at the end.
- The client loop printed each tick as it came. A normal unary call would have waited 0.5 s and returned one reply.

**Line by line.**

- `returns (stream Tick)` in the proto turns the call into a server stream.
- `yield` in the servicer sends a message each time it runs, instead of `return` once.

```mermaid
sequenceDiagram
  participant C as Client
  participant S as Server
  C->>S: Count(upto=5), one request
  S-->>C: Tick 1
  S-->>C: Tick 2
  S-->>C: Tick 3
  S-->>C: Tick 4
  S-->>C: Tick 5
  Note over C,S: Same connection, five replies
```

- Caption: one request, many replies, no new connection.

## REST, GraphQL and gRPC side by side

- REST is used for public APIs and CRUD operations, and for back-end service implementations.
- GraphQL is used on top, for client-driven aggregation: only the exact information the user needs.
- Between multiple microservices we use gRPC for internal service-to-service communication.

| Question | REST | GraphQL | gRPC |
| --- | --- | --- | --- |
| Where it is used | Public APIs, CRUD, back-end services | On top of REST, for what the client needs | Internal service to service |
| Payload | JSON | JSON | Protocol Buffers, binary |
| Transport | HTTP/1.1 (and 2) | HTTP/1.1 | HTTP/2 |
| Over-fetching and under-fetching | A common problem | Solved by design: the client picks fields | Messages are fixed by the contract; not a concern between internal services |
| Streaming | One call fetches all the data; no connection reuse in the call model | Subscriptions, an extension | Native and bi-directional |

- Over-fetching and under-fetching are common issues for REST.
  - Once the CRUD operations and the back-end service are ready, the client may need only part of the data.
  - Loading all the data for the UI is then a common problem.
- GraphQL solves this by design, with a client-driven approach: users fetch whatever they require.
- The fixed-message point does not apply to gRPC, because it is internal communication between services.
- For REST streaming, a call fetches all the data, and there is no connection reuse in that call.
  - Such an approach means many calls to the database. It will break under load, with latency for every service.
- GraphQL streams through subscriptions, an extension.
- gRPC streams natively and in both directions, between service and service. The second service gets only what it needs.

:::note Correction
- HTTP/2 can also carry REST, and GraphQL can run over it. The table shows the usual set-up, not a rule.
- "Fixed messages" means the proto fixes the shape of each message. A client cannot ask for fewer fields unless the contract defines a smaller message.
:::

```mermaid
flowchart TD
  Q{"Who is calling?"} -- "public clients, many kinds" --> R["REST"]
  Q -- "UI that needs a few fields from several sources" --> G["GraphQL on top"]
  Q -- "internal service, many calls, speed matters" --> RPC["gRPC"]
  R --> D["Data pipeline of those records: DataOps"]
  G --> D
  RPC --> D
```

- Caption: choose by caller; the three styles often live in the same system, and DataOps handles the records that result.

**Worked example (from the lab).** The same "title and author of book 1" request.

- REST: 73 bytes up and 256 down on every call.
- GraphQL: 144 up and 203 down on every call.
- gRPC, first call: 383 up and 319 down. Repeat call: 59 up and 152 down.
- Ten calls on one connection: REST 3290, GraphQL 3470, gRPC 2601 bytes.
- The gRPC saving appears only on a connection that stays open.
- Open the lab in [the REST chapter](/docs/bits/api-driven-cloud-architecture/webinar/web1/rest-api) and change the controls to test your own case.

- With that, the three services have been compared. The next part of the webinar is DataOps, covered in [the data-science tasks chapter](/docs/bits/api-driven-cloud-architecture/webinar/web1/dataops-tasks).

## Common mistakes

- **Opening a new channel for every call.**
  - Why it feels right: each call looks independent.
  - Do instead: create one channel, keep it, and reuse the stub. The run above showed a 2 to 4 times cost.
- **Editing the generated `_pb2` files.**
  - Why it feels right: the error is in the generated file.
  - Do instead: change the `.proto` file and regenerate.
- **Reusing a field number for something new.**
  - Why it feels right: the old field is unused.
  - Do instead: pick a new number. Old clients still read the old number as the old field.
- **Putting the logic in the proto file.**
  - Why it feels right: the file "defines the service".
  - Do instead: the proto declares calls and messages only. The server code does the work.
- **No timeout on a call.**
  - Why it feels right: it is local, so it will answer.
  - Do instead: pass `timeout=`, so a dead server gives an error and not a hang.

## Practice questions

:::note Added for this site
- The webinar had no quiz. These questions are added for practice.
:::

<details>
<summary><strong>Q1 (Easy).</strong> What is a `.proto` file for?</summary>

- It is the contract between client and server.
- It declares the messages and the calls, and is used to generate code for both sides.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> The request with a=10 and b=20 was 4 bytes in protobuf and 15 in JSON. Why is protobuf smaller?</summary>

- It sends field numbers and numbers in binary, not field names and punctuation.
- Both sides know the names from the contract.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> `Divide(7, 2)` returned 3 and `Divide(-7, 2)` returned -3. Why?</summary>

- The server divides to a float (3.5 and -3.5), then cuts it with `int()`.
- `int()` drops the fraction towards zero, so 3.5 becomes 3 and -3.5 becomes -3.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> `Add(2147483647, 1)` gave status `UNKNOWN`. Explain.</summary>

- The sum 2147483648 does not fit in `int32`.
- Building the `Response` raises an error in the server, and the client sees an unknown error.
- Use a wider type such as `int64` in the proto, or check the range and return `INVALID_ARGUMENT`.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> In the relay run, call 1 sent 408 bytes and call 3 sent 62. What happened to the other 346?</summary>

- The first call carries the connection set-up, the settings frames and the full headers.
- Later calls use headers the server already stored, so they send only short references.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> When is a new channel per call acceptable?</summary>

- When calls are very rare, such as one call a minute, and keeping a connection open has no benefit.
- For frequent calls, reuse one channel.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> A mobile app wants only the title of a book from a gRPC service that returns a full `Book` message. What can you do?</summary>

- Define a smaller message, such as `BookSummary`, and a second call that returns it.
- In the lab this "message with only the wanted fields" costs 175 bytes on a repeat call, against 211 for the full message.
- The cost is one more call in the contract to maintain.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Which of REST, GraphQL and gRPC would you choose for (a) a public weather API, (b) a dashboard that needs five fields from three services, (c) an order service telling inventory about every sale? Give one reason each.</summary>

- (a) REST: simple, universal HTTP, easy for outside developers.
- (b) GraphQL: one query for exactly the fields needed, from several sources.
- (c) gRPC: internal, frequent calls where a compact format and one open connection pay off.

</details>

## Go deeper

- gRPC FAQ, `https://grpc.io/docs/what-is-grpc/faq/` (opened 1 December 2026): explains that gRPC runs over HTTP/2, supports full-duplex streaming and uses Protocol Buffers by default.
- Protocol Buffers and gRPC package documentation for Python, installed with `grpcio-tools`.
- Course chapter: [gRPC, API versioning and API examples](/docs/bits/api-driven-cloud-architecture/session-1/grpc-and-versioning).

## Check yourself

- I can explain what a `.proto` file is and what two files it generates.
- I can write a server that fills in a servicer and a client that calls a stub.
- I can name three status codes a failed call can carry and when each appears.
- I can say why one open channel is cheaper than a new one for each call.
- I can read byte counts for the first and the repeat call.
- I can pick between REST, GraphQL and gRPC for a given caller.

## Where to go next

- Next chapter: [GraphQL: schema, resolvers and queries](/docs/bits/api-driven-cloud-architecture/webinar/web1/graphql).
- Related: [REST and GraphQL](/docs/bits/api-driven-cloud-architecture/session-1/rest-and-graphql), the class chapter that explains why GraphQL exists.
