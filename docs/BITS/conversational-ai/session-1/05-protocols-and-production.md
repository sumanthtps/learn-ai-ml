---
id: bits-conv-s1-protocols-production
title: "Protocols and production concerns"
sidebar_label: "5 · Protocols and production"
sidebar_position: 5
slug: /bits/conversational-ai/session-1/protocols-and-production
description: "Why agents need standard protocols (MCP, A2A), what to observe in production, and how a demo becomes reliable."
tags: [bits, conversational-ai]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Agents need standard ways to reach tools and other agents (protocols such as MCP and A2A), and a system that works in a demo only counts once it is observable, affordable, fast, safe and reliable under all conditions.

:::tip Before you start
- Earlier in this session: [what conversational AI is](/docs/bits/conversational-ai/session-1/what-is-conversational-ai), the [agent lifecycle](/docs/bits/conversational-ai/session-1/agent-lifecycle) and the [weather agent hands-on](/docs/bits/conversational-ai/session-1/weather-agent-hands-on).
- Reading time: about 20 minutes, plus 5 minutes to run the two demos.
- After this chapter you can say why agents need protocols, tell MCP, A2A and ANP apart, and name the production concerns (observability, cost, latency budgets, safety, reliability) with the targets used in class.
:::

## In brief

- **Protocols**: early agents used custom integrations. A standard way to connect to tools, memory and other agents removes the custom work, like HTTP did for the web.
- **MCP and A2A**: MCP connects an agent to tools and data. A2A connects an agent to other agents. They complement each other.
- **Production**: building the system is not enough. It must be tracked, affordable, fast, safe and reliable.
- **Everyday example**: a weather agent that answers once in the demo is fine. The same agent must answer correctly, in under a few seconds, every time, for every user.
- **Mindset**: AI is no longer judged by intelligence alone, but by reliability.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Protocol | An agreed message shape and set of rules for two parties | HTTP between browser and server |
| MCP | Model Context Protocol: a standard way for an LLM or agent to reach data sources and tools | An agent reads a database and a file through one interface |
| A2A | Agent-to-Agent protocol: a standard way for agents to talk to each other | A travel agent delegates to a payments agent from another vendor |
| ANP | Agent Network Protocol: emerging peer-to-peer agent discovery | Agents in two organisations find each other |
| Observability | Tracking the whole flow from input to output | Logging every tool call and how long it took |
| Latency budget | The time a step is allowed to take | Chat reply under 2 seconds |
| PII | Personally identifiable information | Name, e-mail ID, account number |
| Guardrail | A check placed at a stage of the system to limit bad behaviour | Blocking a prompt injection at the input |
| Human in the loop | A person approves critical actions | A manager signs off a refund |

## Recap of the session so far

- **Last session**: we started with what a conversational system is.
- **Topics covered**:
  - introduction to conversational AI and its evolution, from rule-based chatbots;
  - the building blocks;
  - the agent lifecycle, request and response;
  - the use case "Find me a good Italian restaurant near my office";
  - the hands-on with a simple conversational agent.
- **Next topic**: protocols and production concerns.

## Why agents need protocols

- **Where it started**: when agents began, there were no protocols. There were only custom integrations.
- **The pattern from the web**:
  - HTTP is the protocol for communication;
  - the W3C (World Wide Web Consortium) works behind such standards;
  - now everything has become standardised.
- **The same thing is happening for agents**: the evolution of agents created the requirement for protocols.
- **The need**: a standard way to connect with tools, memory and other agents.

### Without standards and with standards

- **Without standards**:
  - every vendor has a custom API;
  - agents cannot interoperate;
  - there is vendor lock-in;
  - integration effort is duplicated.
- **With standards**: you get plug-and-play interactions.
  - **Plug and play**: a tool exposed once works with any compatible agent.
  - **Multi-agent collaboration**: agents can delegate to each other across vendors.
    - The multi-agent collaboration and its orchestration patterns get detailed discussion later.
    - Agents and multi-agent systems are covered over two to three sessions.
  - **Vendor flexibility**: a model or a platform can be swapped without redoing the integrations.
  - **Ecosystem growth**: tool and agent builders can reuse each other's work.
- **Where protocols are taught**: there is one dedicated session on MCP and A2A and the related standards.

## The protocol landscape

- **What this is**: the basic landscape required for now.

<Infographic src="/img/bits-conv/s1-protocols-landscape.png" alt="Six cards: MCP, A2A, OpenAI Responses API, custom REST and GraphQL APIs, LangGraph and ANP, each with who made it and what it is for" caption="Read each card as: name, owner, purpose, then the orange line for the typical use. The note at the bottom says many production systems still use custom APIs." />

- **Reading the figure**: each card names a standard or framework, who owns it, what it standardises and where it is used.

### MCP, the Model Context Protocol

- **Who and when**: developed by Anthropic in 2024.
- **What it is**: a standard way for an LLM or agent to reach data sources and tools.
- **In practice**: an agent can access databases, files and APIs through one consistent interface.
- **Where it sits**: between the model and the external tools, databases or APIs.

```mermaid
flowchart LR
  M["LLM or agent"] <-->|"MCP"| S["MCP server"]
  S --> D["Databases"]
  S --> F["Files"]
  S --> API["APIs"]
```

**Figure: MCP position.** One consistent interface sits between the model and many tools.
- **A website for MCP**: there is a site where you can find who is available under MCP, meaning who has standardised their communications.

### A2A, the Agent-to-Agent protocol

- **Why it came**: agents were evolving and wanted to communicate with other agents.
- **Who and when**: Google, in 2025, with a standard way for agents to talk with each other.
- **What it does**: agents from different vendors collaborate.
- **A website for A2A**: there is a site for A2A as well. Google are the pioneers here.
- **Open source**: both MCP and A2A are open source and easy to access.

### MCP Market

- **What it is**: a website where vendors of databases, APIs, Excel and other file systems come and announce that they are available with the standard.
- **How to use it**: before using any tool, check the MCP market and see what is listed there.

### OpenAI Responses API

- **What it offers**: built-in tools for web search, file search and code interpreter.
- **History**: the successor to the Assistants API, coming in 2025.
- **Not a protocol**: it is a vendor product, one of the standards in the landscape.

### Custom REST and GraphQL APIs

- **What it is**: ordinary web-service integration.
- **Where it is used**: enterprise systems and legacy interactions.
- **Role**: the baseline. Custom REST and GraphQL are the baselines.

### LangGraph

- **What it is**: a framework (from LangChain) for building agent workflows as a graph with managed state.
- **Related**: LangChain and CrewAI are other frameworks. This is a very useful framework and it is open source.
- **Framework, not protocol**: it is more a framework than a protocol.

### ANP, the Agent Network Protocol

- **What it is**: an emerging open standard for peer-to-peer agent discovery and communication.
- **Reach**: not only within an organisation. You can interact with agents across organisations too.
- **Why**: decentralised agent ecosystems and cross-platform interoperability.

### Summing up the landscape

- **Protocols**: MCP, A2A and ANP.
- **Vendor product**: the OpenAI Responses API.
- **Framework**: LangGraph, more a framework than a protocol.
- **Baseline**: custom REST and GraphQL.
- **Trend**: the landscape is evolving fast. MCP and A2A are gaining adoption, but many production systems still use custom APIs.
- **Later**: all of these are discussed in detail in the coming sessions.

:::note Correction
Only MCP, A2A and ANP are protocols in the strict sense. The Responses API is a product interface, LangGraph is a framework, and REST and GraphQL are general-purpose API styles. The landscape is a map of standards and tools around agents, not a list of rival protocols.
:::

## Questions from the room on the landscape

**A reader would ask: is the term typed in the chat (apparently an authorisation standard) also a protocol, and is it part of MCP?**

- **Answer**: that is an authorisation matter.
- **Is it part of MCP?** Not sure. To be explored and confirmed.

:::note Added for this site
The spoken word was unclear in the recording. If the question was about OAuth, it is an authorisation standard, a different layer from the protocols above. Check the current MCP documentation for how authorisation is handled before relying on this.
:::

**A reader would ask: A2A is agent to agent, MCP is for tools and resources. What about the OpenAI one and the custom ones? Are they all the same, or do they cover other functions?**

- **Answer**: there is no single protocol here. It is a landscape, a standards landscape. The slide title says landscape.
- **The reader's follow-up**: so all of them are different contexts? Yes.
- **Security and encryption**: each has its own encryption levels. Everything has them. These standards are only for accessing external systems.

**A reader would ask: how do the standards fit together?**

- **Picture**: agent one and agent two.
  - Between them you want a common protocol for communication: that is the A2A protocol.
  - Agent one may need to access some APIs, and agent two may access other APIs. Here they need MCP.
- **They are not rivals**: every standard here is a complement to the others.
- **Summary of the reader's version**:
  - each agent does a different task and has its own tools and resources;
  - the user's request is routed to the right agent, for example one for temperature and one for personal information;
  - the agents get tool results through MCP and talk to each other through A2A.
- **Confirmed**: that is correct. They are not competitive. They are the standards needed to build a system with standard communication.
- **Coming up**: a webinar on MCP and A2A is already planned. Two to three sessions cover agents, multi-agent systems, the study of the protocols and implementing them.

The picture described above, drawn out:

```mermaid
flowchart TB
  U["User request"] --> R["Router"]
  R --> A1["Agent one<br/>temperature"]
  R --> A2["Agent two<br/>personal information"]
  A1 <-->|"A2A"| A2
  A1 -->|"MCP"| T1["Tools and APIs<br/>for agent one"]
  A2 -->|"MCP"| T2["Tools and databases<br/>for agent two"]
```

**Figure: how the standards fit together.** MCP connects an agent to its tools and data. A2A connects agents to each other. They complement, not compete.

### A minimal tool exchange

- **What the demo shows**: when the message shape is standard, the client needs no custom code per tool. It asks the server what tools exist, then calls one.
- **Why it matters**: a tool exposed once works with any compatible agent.

The following stub follows the JSON-RPC (a simple request and reply format in JSON) style that MCP uses. It is a hand-written in-process stand-in, not the real MCP library or its full message set.

```python
import json


class StubWeatherServer:
    def __init__(self):
        self.tools = {
            "get_weather": {
                "description": "Current temperature for a city",
                "inputSchema": {"type": "object", "required": ["city"]},
                "handler": lambda args: {"city": args["city"], "temp_c": {"Bangalore": 24, "Delhi": 31}.get(args["city"])},
            }
        }

    def handle(self, raw):
        request = json.loads(raw)
        method = request["method"]
        if method == "tools/list":
            result = {"tools": [{"name": n, "description": t["description"], "inputSchema": t["inputSchema"]} for n, t in self.tools.items()]}
        elif method == "tools/call":
            name = request["params"]["name"]
            if name not in self.tools:
                return json.dumps({"jsonrpc": "2.0", "id": request["id"], "error": {"code": -32601, "message": "unknown tool " + name}})
            result = {"content": self.tools[name]["handler"](request["params"]["arguments"])}
        else:
            return json.dumps({"jsonrpc": "2.0", "id": request["id"], "error": {"code": -32601, "message": "unknown method"}})
        return json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result})


class Client:
    def __init__(self, server):
        self.server = server
        self.next_id = 1

    def call(self, method, params=None):
        message = {"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params or {}}
        self.next_id += 1
        print("->", json.dumps(message))
        reply = self.server.handle(json.dumps(message))
        print("<-", reply)
        return json.loads(reply)


client = Client(StubWeatherServer())
listing = client.call("tools/list")
tool = listing["result"]["tools"][0]["name"]
client.call("tools/call", {"name": tool, "arguments": {"city": "Bangalore"}})
client.call("tools/call", {"name": "get_stock", "arguments": {"symbol": "X"}})
print("same client code, any server:", type(client.server).__name__)
```

**Reading the output**

- **Three requests**: each line starting `->` is a request and each `<-` is the reply with the same `id`, so a client can match replies to requests.
- **`tools/list`**: the server describes its tool, `get_weather`, with an input schema. The client learned this at run time, not from custom code.
- **`tools/call`**: calling `get_weather` for Bangalore returned 24, a made-up value in the stub.
- **Unknown tool**: a call to `get_stock` returns an `error` object instead of a `result`. The shape of errors is standard too.
- **A wrong sign**: a reply with neither `result` nor `error`, or with a different `id`, would mean the server breaks the contract.

**Line by line**

- `self.server.handle(json.dumps(message))`: the client sends only text. Swap in any other server that accepts the same messages and the client does not change.
- `next_id`: a counter that gives each request its own `id`.
- `"error": {"code": -32601, ...}`: the stub reuses the JSON-RPC code for "method not found". The code is the stub's own choice here.
- This run is the whole point of the section: without the standard, each tool would need its own client code.

## Production concerns for conversational AI

- **Not only building**: building an AI system is not enough. Building a reliable system is very much required.
- **Everything is a cost**:
  - good compute resources;
  - a good token budget;
  - so token economics come into play.
- **Reliable system, first basic thing**: observability.

### Components, not just the LLM

- **Observability means tracking the complete system**: whenever we talk about an AI system, it is not only the LLM.
- **Look at the architecture**: what are all the components needed to build an AI system, and how are they connected with an LLM?
- **The LLM is the base requirement, that is it.** Everything does not depend only on the LLM.
- **Other parts to manage**:
  - the memory;
  - the user interface;
  - access to tools and databases.
- **Reasoning**: how do you make the LLM a good reasoning model, or do you rely on one single LLM?

### Model choice and cost

- **Agents**: for building agents, the best way is usually an SLM (small language model), because agents are implemented to do a specific task.
  - For a specific task you do not want an LLM. An LLM is a good reasoning model.
  - Deploying only an LLM for all the tasks is not recommended.
- **Careful selection of models**: choose to fit the requirement.
- **Optimisation and cost management**:
  - model routing: go for smaller models;
  - when it is very much required, go for large language models;
  - or go for a mixture of experts.
- **The question to ask**: how do you choose the models for your particular requirement? Look into this when building a production system.

:::note Correction
An SLM suits a narrow, well-defined task, not every agent. When the task needs broad reasoning, a larger model is the right choice. Routing sends each request to the cheapest model that can do it.
:::

### Observability, track from input to output

- **Track at every stage**: from the input to the output, how the components are interconnected and how they work.
- **Track the complete flow and monitor tool invocation**:
  - how much time each call takes;
  - how many times the LLM calls a tool;
  - whether the tool returns a successful answer or the tool connection itself fails.
- **How do you measure that?** Whether each tool call is successful or not.
- **Every external system**: whenever the LLM connects with an external system, such as a database, a memory or any other API, check that all of it happens successfully.

### Latency budgets

- **Think of patience**: when internet bandwidth was very slow, think of how we worked then. Now we want the answer before we even press enter.
- **Today**: systems start processing before we finish typing the query and give the answer immediately.
- **So a system needs latency budgets**:
  - chat responses should take under 2 seconds;
  - a tool call, for example fetching today's weather in Bangalore, under 5 seconds;
  - a complex query with complex reasoning, under 30 seconds.
- **Plan everything**: decide what the user expects.
- **Progress indicators**: set user expectations with them (slide).

```mermaid
flowchart LR
  Q["User query"] --> K{"What kind?"}
  K -->|"chat"| C["Under 2 s"]
  K -->|"tool call"| T["Under 5 s"]
  K -->|"complex reasoning"| R["Under 30 s"]
  T --> P["Show a progress indicator"]
  R --> P
```

**Figure: latency budgets.** The slower the kind of request, the more the user needs to be told what is happening.

### Other concerns

- **Beyond cost management and observability**, there are more concerns. The next one is ethics, safety and security.

| Concern | What to track or do | Target or example from the slides |
| --- | --- | --- |
| Observability | Conversation flows, tool invocations, token use per conversation, latencies and error traces | Tools named: LangSmith, Arize Phoenix, OpenTelemetry |
| Cost management | Prompt caching, model routing, token budgets per user or session, efficient retrieval | Prompt caching up to 90% lower input cost; customer support about \$0.02 to \$0.10 per conversation |
| Latency budgets | Chat, tool and reasoning times | Under 2 s, under 5 s, under 30 s |
| Safety and security | Input validation, PII redaction, output filtering, human in the loop | Never rely on a single safety layer |

## Safety, security and guardrails

- **Defence mechanisms**: how to protect the AI systems.
  - **Prompt injection**: how to avoid it.
  - **Information theft**: how to handle attempts to steal information through the AI.
- **PII (personally identifiable information)**: how to safeguard it.
  - **Medical systems**: when an individual's reports are used for study, the patient's name is usually masked.
  - **Banking**: when you access bank transactions, the usernames and account numbers must not be disclosed.
  - **E-mail ID and account number**: should never be disclosed when typed.
  - **Redaction strategies**: decide how to handle personal information.
- **Bias**: how to handle it.
- **Uncontrollable output**: an AI is a very good reasoning model, and its responses can go uncontrollable.
- **Guardrails at every stage**:
  - from the input;
  - between agent steps;
  - to the output response;
  - limit the toxicity the AI can generate;
  - reduce the hallucinations.
- **Human in the loop**: for safety and security, even though it is costly, it is very much required.
- **Principle**: never rely on a single safety layer.
- **Later**: safety and security get one complete session on the available mechanisms and guardrails.
- **Third-party guardrails**: many third-party tools can set guardrails for the system we develop, and we can also set guardrails ourselves.

```mermaid
flowchart LR
  I["User input"] --> G1["Input guardrail<br/>validation, PII redaction"]
  G1 --> S1["Agent step"]
  S1 --> G2["Guardrail between steps"]
  G2 --> S2["Next agent step or tool"]
  S2 --> G3["Output guardrail<br/>toxicity, hallucination checks"]
  G3 -->|"risky"| H["Human in the loop"]
  G3 -->|"safe"| O["Response to the user"]
  H --> O
```

**Figure: guardrails at every stage.** No single layer is trusted: input, between steps and output each have a check, with a person as the last resort.

## Reliability, from demo to production

- **Always look at reliability**: any conversational AI system must give reliable solutions.
- **Failure rate**: it should be as low as possible, very, very low.
- **So we do not only ask whether the chatbot works**, or whether it gives an answer. It must always be reliable.
- **AI is no longer judged by intelligence, but also by reliability.**

<Infographic src="/img/bits-conv/s1-protocols-demo-to-production.png" alt="Two panels: the old mindset my chatbot works, and the new mindset my agent works correctly, repeatedly, under all conditions" caption="Left panel is the old mindset: it replies. Right panel is the new mindset: correctness, consistency, repeatability and robustness." />

- **Reading the figure**: the old mindset counts a reply as success (simple response, low complexity, binary success). The new mindset asks for correctness (accurate data), consistency (reliable performance), repeatability (consistent output) and robustness (handles edge cases).

- **The new mindset**: my agent works correctly, repeatedly, under all conditions.
  - Every time, at every instance, will my agent work? That is the real challenge.
- **The old mindset**: earlier chatbots had very low complexity and were mostly rule based.
- **Now**: not only correctness. The output must be consistent every time.
  - AI is very good at hallucination.
  - Every time it generates a sentence it will not be the same. The content and context may be the same, but the phrase will differ.
  - So look at the consistency of the response: is it the same meaningful output?

:::note Correction
Wording that varies is not the real problem. Sampling makes phrasing differ on purpose. What must stay consistent is the meaning and the facts, and what you can pin down is the temperature, the prompt and the checks around the answer.
:::

## Measuring latency and tool success

- **What the demo does**: records a fixed list of simulated calls (chat, tool and reasoning) and reports p50 and p95 against the budgets above.
- **p50 and p95**: the time under which 50% and 95% of calls finish. A mean hides slow calls.

All numbers are invented, deterministic stand-ins for a real trace. They are not measurements of any service.

```python
import statistics

BUDGET_S = {"chat": 2.0, "tool": 5.0, "reasoning": 30.0}

calls = [
    ("chat", 0.8, True), ("chat", 1.1, True), ("chat", 1.4, True), ("chat", 2.6, True), ("chat", 0.9, True),
    ("tool", 1.2, True), ("tool", 2.0, True), ("tool", 4.8, True), ("tool", 6.5, False), ("tool", 3.1, True),
    ("tool", 0.7, True), ("tool", 5.4, False),
    ("reasoning", 12.0, True), ("reasoning", 18.5, True), ("reasoning", 33.0, True), ("reasoning", 9.2, True),
]


def percentile(values, q):
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


print(f"{'kind':10} {'n':>2} {'p50':>6} {'p95':>6} {'budget':>6} {'over':>4} {'tool ok':>8}")
for kind in BUDGET_S:
    rows = [(s, ok) for k, s, ok in calls if k == kind]
    times = [s for s, _ in rows]
    over = sum(1 for s in times if s > BUDGET_S[kind])
    success = sum(1 for _, ok in rows if ok) / len(rows)
    print(f"{kind:10} {len(rows):>2} {percentile(times, 0.5):>6.2f} {percentile(times, 0.95):>6.2f} {BUDGET_S[kind]:>6.1f} {over:>4} {success:>8.0%}")

tool_rows = [(s, ok) for k, s, ok in calls if k == "tool"]
print("tool mean:", round(statistics.mean(s for s, _ in tool_rows), 2), "s")
print("tool calls failing:", sum(1 for _, ok in tool_rows if not ok), "of", len(tool_rows))
```

**Reading the output**

- **Chat**: p50 is 1.10 s and p95 is 2.36 s. One of five chat calls (2.6 s) went over the 2 s budget, so the median looks fine while the tail breaks the target.
- **Tool**: p50 is 3.10 s but p95 is 6.17 s against a 5 s budget. Two of seven calls are over, and the same two failed, so the success rate is 71%.
- **Reasoning**: p50 is 15.25 s, p95 is 30.82 s. One call at 33 s is over the 30 s budget.
- **Tool mean 3.39 s**: it sits under the 5 s budget and hides the two failures. A mean alone says the tool is healthy.
- **A wrong value**: a p95 below the p50 would mean the percentile function sorts incorrectly.

**Line by line**

- `percentile`: sorts the values and interpolates between the two nearest ranks. With 7 tool times, p95 sits at position 5.7, between 5.4 and 6.5.
- `BUDGET_S`: the three targets from the class, in seconds.
- `over`: counts calls above the budget, which is how a budget becomes a number to track.
- Success is tracked separately from speed, because a tool call can return fast and still fail.

## Explainability: the room's discussion

**A reader would ask: why is explainability not on the list? Where the AI explains why it took an action?**

- **Answer, first view**:
  - explainability may matter for the builder, the AI architect or the designer;
  - for the end user we look at consistency, accuracy and reliable performance.
  - Example: with ChatGPT we check whether it gives reliable performance and accurate data each time we open it. We have no access to its internal explainability.
- **The reader's point**: to build a system you need the holistic view.
  - Observability for the architect comes under explainability.
- **The reader's further point**: AI systems today are bound to explain their actions. If an agent scores something, a client can ask why it scored 5.3.
- **Clarification**: explainability in the sense of how the model works internally, and explainability in the sense of why it took an action are different.
  - The model will not give its internal explanation of the score.
- **Reader's example**: ask an agent to compose an e-mail and score how well it did, say 8.8. You can always ask why 8.8 and what the basis for the scoring is. Claude does give an explanation.
- **Resolution**: that works in context. If you insist on giving reasons, that is chain-of-thought reasoning (or tree-of-thought), a prompting technique.
  - Ask how it came to the conclusion and what the reasoning was, and it will tell you.
- **Where it is covered**: in the sessions on this topic. The session is behind schedule, so the discussion was brief.
- **Why the confusion**: the earlier thought was about machine-learning algorithms that look into how an architecture works and why a result comes out.

:::note Correction
Two ideas are mixed here. Interpretability asks how the model computes internally. A self-explanation is text the model generates when asked, in context, often with chain-of-thought prompting. It is useful and often reasonable, but it is not a guaranteed view of the real internal cause. Treat it as an explanation to check, and log inputs, tool calls and outputs so a decision can be audited without trusting the model's own account.
:::

## More from the course material

- **From the slide on production**: a few details were on the slide and not spoken.
  - Observability tools: LangSmith, Arize Phoenix, OpenTelemetry (listed above).
  - Cost: prompt caching (up to 90% lower input cost), model routing, token budgets per user or session, efficient retrieval to reduce context size.
  - Cost example: customer support about \$0.02 to \$0.10 per conversation, as stated on the slide.
  - Safety layers: input validation (prompt injection defence), PII detection and redaction, output filtering for toxicity and hallucinations, human in the loop for critical actions.
- **Banner on the slide**: working in development is not enough. Agents must work reliably at scale.
- **Landscape note**: MCP and A2A are covered in Module 4.

## Common mistakes

- **Treating the landscape as rival protocols**: it feels right because they appear on one slide. MCP is for tools and data, A2A for agent-to-agent, so use them together.
- **Using one large model for everything**: it feels safe. Route simple tasks to a small model and keep the large one for hard reasoning.
- **Reporting only the mean or only success**: a mean latency under budget can hide a slow tail and failed calls. Track p50, p95 and success rate.
- **One safety layer**: one filter looks enough. Put guardrails at input, between steps and at output, with a human for critical actions.
- **Calling a demo that worked once "done"**: it feels done because it replied. Test for the same correct result repeatedly and under edge cases.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name two things a standard protocol gives an agent builder.</summary>

Plug and play (a tool exposed once works with any compatible agent) and vendor flexibility (swap a model or platform without redoing integrations). Multi-agent collaboration and ecosystem growth are also valid.

</details>

<details>
<summary><strong>Q2 (Medium).</strong> Two agents from different vendors must share a task, and each uses its own database. Which protocol links the agents and which links each agent to its database?</summary>

A2A links the agents to each other. MCP links each agent to its database. They complement each other.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> In the demo, tool p50 is 3.10 s, under the 5 s budget. Why is the tool still not healthy?</summary>

The p95 is 6.17 s, over the budget, and two of seven calls failed (71% success). A median hides the slow tail and the failures.

</details>

<details>
<summary><strong>Q4 (Stretch).</strong> A client asks the model "why did you score 8.8?" and gets a fluent reason. Is that explainability? What would you add?</summary>

It is a generated explanation in context, close to chain-of-thought. It may be reasonable but need not be the real cause. Add logging of inputs, tool calls and outputs, and checks on the answer, so the decision can be audited independently.

</details>

## Check yourself

- I can say why agents need standard protocols and list the four benefits.
- I can place MCP, A2A, ANP, the Responses API, LangGraph and REST in the landscape.
- I can explain how MCP and A2A work together in one example.
- I can state the three latency targets and compute p50 and p95 for a list of calls.
- I can list the safety layers and explain why one is never enough.

## Where to go next

- Next: the [Session 1 cheatsheet](/docs/bits/conversational-ai/session-1/cheatsheet) revises all five chapters. Session 2 then starts with [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows).
- Related: the [weather agent hands-on](/docs/bits/conversational-ai/session-1/weather-agent-hands-on), where a tool call is made for real.
