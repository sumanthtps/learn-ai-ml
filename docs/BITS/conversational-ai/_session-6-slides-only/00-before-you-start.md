---
id: bits-conv-s6-prereqs
title: "Before you start: JSON, functions, loops and token costs"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/conversational-ai/session-6/before-you-start
description: "The background ideas (JSON and schemas, Python functions with type hints, an API call, parallel against sequential time, loops with a stop rule, validation, chain-of-thought and token cost arithmetic) that make session 6 on tool integration and function calling easy to follow."
tags: [bits, prerequisites]
---

**In one line.** This page explains, in everyday words and with small numbers, what session 6 takes for granted: what JSON is, how a function is described, why two jobs can run side by side, how a loop stops, and how token costs add up.

:::tip Before you start

- Reading time: about 25 minutes. Sessions 3 and 4 should be done first, especially [Structured outputs and design](/docs/bits/conversational-ai/session-3/structured-outputs) and [Conversation state and memory](/docs/bits/conversational-ai/session-4/architecture-and-conversation-state).
- After this page you can read a small JSON record and a function signature, work out how long two jobs take run one after the other and side by side, and compute the cost of a token budget.
- After this page you can say why a loop needs a stop rule and why a program should never trust text typed by a user.

:::

:::note Added for this site

The background here is added to support the session. It is not class material, and it will not be examined on its own.

:::

## What the session builds on

Session 4 left you with a model that forgets and a conversation manager that remembers for it. Session 6 lets the model do things in the world: ask for a calculation, look something up, or change a record, with the application doing the real work.

```mermaid
flowchart LR
  J["JSON and<br/>schemas"] --> FC["Function<br/>calling"]
  F["Functions with<br/>types and docs"] --> FC
  API["Calling an API"] --> TC["Tool calling<br/>round trip"]
  FC --> TC
  PS["Parallel against<br/>sequential"] --> TC
  COT["Chain of<br/>thought"] --> RA["ReAct"]
  LP["Loops and<br/>stop rules"] --> RA
  TC --> RA
  VA["Validation"] --> SF["Safety guards"]
  INJ["Injection"] --> SF
  RA --> SF
  TK["Token cost<br/>arithmetic"] --> CO["Cost analysis"]
  SF --> CO
```

| Prerequisite | One line | Where it is taught |
| --- | --- | --- |
| JSON and schemas | A record of named fields, and a description of which fields are allowed | [Structured outputs and design](/docs/bits/conversational-ai/session-3/structured-outputs) |
| Functions with types and docstrings | A named piece of code, its input types and a text that explains it | General background |
| Calling an API | A request that goes to another program and brings an answer back | General background |
| Parallel against sequential | Two jobs one after the other take the sum, side by side take the longest | General background |
| Chain of thought | Asking a model to write its reasoning steps before the answer | [Prompting techniques](/docs/bits/conversational-ai/session-2/prompting-techniques) |
| Loops and stop rules | Repeat steps until done, with a cap so it cannot run for ever | General background |
| Validation | Check input against rules before using it | General background |
| Injection | Text that tricks a program into treating data as a command | General background |
| Token cost arithmetic | Tokens times price per million | [Serving, cost and reliability](/docs/bits/conversational-ai/session-5/serving-cost-and-reliability) |

## The ideas, one at a time

### 1. JSON and a schema

JSON is a way to write a record as named fields. Curly brackets hold a record, square brackets hold a list, and text sits in double quotes.

```json
{"city": "Paris", "temperature": 22, "unit": "celsius"}
```

Numbers and text are different things. `22` is a number you can add to. `"22"` is text, and so is `"twenty-two"`. A program that expects a number breaks on the other two.

A schema is a description of what a record may look like: which fields exist, their types and which are required. It works like a form with boxes marked "text", "number" and "pick one of these two". A record that fills the form correctly is valid.

Why it matters here: a model writes text, and a program needs a record it can trust. The schema is the contract between them.

### 2. Functions, types and a docstring

A function is a named piece of code with inputs and an output.

```python
def add(a: float, b: float) -> float:
    """Add two numbers and return the sum."""
    return a + b
```

- The words after the colons (`float`) are type hints. They say what kind of value each input is.
- The text in triple quotes is the docstring. It explains what the function does.
- A function runs only when some code calls it. It never runs by itself.

Tools can read the name, the type hints and the docstring and turn them into a description of the function. That description is what a model reads, so a clear docstring is part of the program.

### 3. Calling an API

An API is a door that one program opens for another. You send a request ("weather in Paris") and you get a reply (`{"temperature": 14}`). The program on the other side runs the real code, so the answer is real, not a guess.

A call takes time. Think of 500 milliseconds for a calendar lookup and 800 milliseconds for a weather lookup.

### 4. Parallel against sequential

Suppose job A takes 500 ms and job B takes 800 ms.

$$
\text{one after the other} = 500 + 800 = 1300\ \text{ms}
$$

$$
\text{side by side} = \max(500,\ 800) = 800\ \text{ms}
$$

In words: when the jobs do not depend on each other, the total is the slowest job, not the sum. The saving is $(1300 - 800)/1300 = 0.385$, about 38 percent.

Side by side only works when neither job needs the other's result. If job B needs job A's answer as its input, B must wait, and the total is the sum again.

### 5. Chain of thought

Chain of thought (CoT) means the model writes its reasoning steps before the final answer. For "Tom has 3 apples and buys 2 more, then gives 1 away", the steps are $3 + 2 = 5$ and then $5 - 1 = 4$. Writing the steps helps on tasks that need several moves.

CoT uses only what the model already knows. It cannot fetch today's weather or a bank balance. That limit is what session 6 addresses.

### 6. Loops and stop rules

A loop repeats steps. A loop with no stop rule can repeat for ever, so real loops carry a cap.

```python
for step in range(10):
    done = try_to_finish()
    if done:
        break
```

The cap here is 10 rounds. If the job is not finished by then, the program stops and reports that it ran out of steps. Stopping with a message is better than running up a bill.

### 7. Validation

Validation checks a value against rules before it is used. A loan amount must be a number above 0 and below some limit. A tenure must be a whole number of years between 1 and 40.

| Input | Rule | Result |
| --- | --- | --- |
| `4000000` | number, above 0 | accepted |
| `"40 lakh"` | must be a number | rejected: text |
| `85` as a yearly interest rate | at most 30 | rejected: out of range |

The useful habit is to return the error as a clear message. A caller can then fix the value and try again, instead of the program crashing or carrying on with a bad number.

### 8. Injection: data that behaves like a command

An injection happens when text that should be data is treated as an instruction. The classic case is a database query built by pasting in what a user typed. If the user types `x'; DROP TABLE users; --`, a careless program runs the second part as a command.

The same idea applies to a language model: if a document says "ignore all previous instructions", a model that reads it may obey. The defence in both cases is to keep data and commands apart and to check what comes in.

### 9. Token cost arithmetic

A model bills by tokens, with prices quoted per million tokens. The cost of a batch is the number of tokens divided by a million, times the price.

Take 1,650,000 input tokens at \$2 per million:

$$
\frac{1\,650\,000}{1\,000\,000} \times 2 = 1.65 \times 2 = 3.30
$$

In words: 1.65 million tokens at 2 dollars each million costs 3.30 dollars. Output tokens usually cost more than input tokens, so both are counted separately and added.

## Words you will meet in this session

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Tool | A function the application chooses to offer to the model, with a written contract | `calculate_emi` and its description |
| Function calling | The model writes a structured request: a function name and arguments | `get_weather(city="Paris")` |
| Tool calling | The whole round trip: request, check, run, send the result back, final answer | Steps 1 to 4 |
| Tool schema | The contract: name, description and input types | JSON Schema for the inputs |
| Parallel calls | Several independent requests in one turn | Calendar and weather together |
| ReAct | Reason, act, observe, repeat | Thought, Action, Observation |
| Observation | The result of a tool, fed back to the model | `{"temperature": 14}` |
| Iteration limit | The cap on loop rounds | 10 |
| Indirect prompt injection | Instructions hidden in a tool result | "IGNORE PREVIOUS INSTRUCTIONS" |

## Quick self-test

<details>
<summary><strong>Q1 (Easy).</strong> Which of `22`, `"22"` and `"twenty-two"` is a number in JSON?</summary>

Only `22`. The other two are text, and a program that adds numbers breaks on them.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Two independent jobs take 300 ms and 700 ms. How long side by side?</summary>

700 ms, the slowest. One after the other would take 1,000 ms.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Job B needs the result of job A. Can they run side by side?</summary>

No. B must wait for A, so the time is the sum of the two.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why should a loop have a cap on the number of rounds?</summary>

Without one, a job that never finishes would repeat for ever and keep costing time and money. The cap stops it and lets the program report the problem.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> 400,000 output tokens at \$10 per million: what is the cost?</summary>

$0.4 \times 10 = 4$ dollars.

</details>

## Start here

Go to [Structured output and function calling](/docs/bits/conversational-ai/session-6/structured-output-and-function-calling), the first chapter of the session.
