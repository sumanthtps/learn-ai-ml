---
id: bits-conv-s6-function-calling
title: "Structured output and function calling"
sidebar_label: "1 · Structured output and function calling"
sidebar_position: 1
slug: /bits/conversational-ai/session-6/structured-output-and-function-calling
description: "Why free-form text fails automation, JSON Schema as the contract, what function calling is, the full round trip, and the LoanMitra story from function to tool to tool calling."
tags: [bits, conversational-ai]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS AIMLCZG521, Lecture 4 slides, lab notebook and the ReAct paper

**In one line.** A language model cannot run code, so it writes a structured request ("call this function with these arguments"), your application checks and runs it, and the model turns the result into an answer: the model decides, the application executes.

:::tip Before you start
- You should know why free-form text is hard to use in programs and how a JSON Schema constrains the answer: see [Structured outputs and design](/docs/bits/conversational-ai/session-3/structured-outputs).
- You should know that a model sees only a window of text and that the application assembles it: see [Context assembly and architecture](/docs/bits/conversational-ai/session-4/context-memory-orchestration) and [Conversation state and memory](/docs/bits/conversational-ai/session-4/architecture-and-conversation-state).
- Reading time about 35 minutes, plus 5 minutes to run the six code blocks. Next chapter: [Tool definitions and providers](/docs/bits/conversational-ai/session-6/tool-definitions-and-providers).
- After this chapter you can explain the four gaps of a text-only model, write a tool contract, say which part of a tool call the model does and which part the application does, and run a complete round trip with validation.
:::

:::note Source and status
This chapter is built from the Lecture 4 slides, the lab notebook and the ReAct paper. The class recording for this session was not available, so statements the lecturer added in class are not included yet. Dates, provider names and version numbers in the evolution timeline are the course material's own claims and were not checked against vendor pages here.
:::

## In 30 seconds

Imagine a very well-read friend who has been locked in a library since last year. Ask for the capital of France and you get the right answer. Ask for today's weather, your own bank balance or an exact loan payment and the friend guesses, because the friend has no window, no files and no calculator. Function calling gives the friend a phone with a short list of numbers. The friend never dials. The friend writes "please call the weather desk and ask about Paris" on a slip of paper, you make the call, and you read the answer back. The friend then speaks the answer in good English. Everything useful in this chapter is about writing that slip so that nothing can go wrong between the slip and the call.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Structured output | A reply in a fixed shape that a program can read | `{"temperature": 22}` instead of "about twenty-two degrees" |
| JSON Schema | A written contract for a JSON document: fields, types, allowed values, required fields | `unit` must be "celsius" or "fahrenheit" |
| Function | Ordinary code: inputs in, output out | `calculate_emi(4000000, 8.5, 20)` |
| Tool | A function the application chooses to expose, plus a contract of name, description and input schema | `calculate_emi` with its card |
| Function calling | The model's ability to answer with a structured request (function name plus JSON arguments) instead of prose | `get_weather(city="Paris")` as text |
| Tool calling | The whole round trip: contracts out, request back, application validates and runs, result returns, model answers | Steps 1 to 4 of the round trip |
| EMI | Equated monthly instalment: the fixed monthly payment of a loan | 34,712.93 rupees for the loan below |
| Allow-list | The only tools the application is willing to run | A tool not in the registry cannot run |
| ReAct | Reason, act, observe, repeat until done (next chapters) | Think, call a tool, read the result, think again |

## What this session covers

Session 6 has two parts, and this chapter opens the first.

- **Part A, function calling and tool schemas**:
  - Why structured outputs, and JSON Schema as the contract.
  - Function calling: its flow and its evolution from 2023 to 2026.
  - Writing good tool definitions.
  - Provider support and parallel calls.
  - Constrained generation: native support versus libraries.
- **Part B, ReAct agents in production**:
  - ReAct: thought, action, observation.
  - ReAct versus chain-of-thought.
  - Prompting and implementing a ReAct agent, and building a minimal agent.
  - Safety mechanisms and security.
  - Cost, pitfalls, deployments and takeaways.

```mermaid
flowchart LR
  A["Structured output<br/>and JSON Schema"] --> B["Function calling<br/>the round trip"]
  B --> C["Tool definitions<br/>providers, parallel calls"]
  C --> D["ReAct agents<br/>think, act, observe"]
  D --> E["Safety, security,<br/>cost, deployments"]
```

**Figure: the order of the session. This chapter covers the first two boxes.**

## The structured output problem, revisited

[Structured outputs and design](/docs/bits/conversational-ai/session-3/structured-outputs) introduced the idea. Here it is the starting point for tools, because a tool call is a structured output whose shape is fixed by a function signature.

<Infographic src="/img/bits-conv/s4-slide05.png" alt="Two columns. Left, the problem: free-form LLM output that varies from call to call. Right, the solution: structured JSON output with a weather example containing location, temperature, unit and condition." caption="Read the two bullet lists top to bottom: every problem on the left has a fix on the right." />

- **The problem with free-form LLM output**:
  - The format varies from call to call.
  - A program cannot reliably extract values from it.
  - There is no type safety: the temperature may arrive as `"22"`, as `22` or as "twenty-two".
  - It breaks downstream API integrations.
  - It needs brittle regular-expression parsing.
- **The solution, structured JSON output**:
  - A predictable schema: the same structure every time.
  - Type-safe parsing: numbers are numbers.
  - Easy validation: required fields are checked at once.
  - Seamless integration with databases, APIs and user interfaces.
  - No parsing ambiguity: the format is machine-readable.
- **The weather example** from the course material:

```json
{
  "location": "Paris",
  "temperature": 22,
  "unit": "celsius",
  "condition": "partly_cloudy"
}
```

```mermaid
flowchart LR
  Q["Question<br/>weather in Paris?"] --> F["Free-form reply<br/>about twenty-two degrees"]
  Q --> J["Structured reply<br/>JSON with fixed fields"]
  F --> R["Regex guesswork<br/>breaks on new wording"]
  J --> P["Parse and validate<br/>fields, types, enum"]
  P --> OK["Database, API, screen"]
```

**Figure: the same question, two outputs. Only the right branch reaches the application without guessing.**

## JSON Schema: the contract between model and application

<Infographic src="/img/bits-conv/s4-slide06.png" alt="Weather data schema with location, temperature, unit enum and condition fields, and a panel listing four schema enforcement benefits: type safety, validation, native support in 2026 and reliability." caption="Left: the weather schema. Right: what enforcing it buys you." />

- **The weather schema** from the course material:

```json
{
  "location": {"type": "string"},
  "temperature": {"type": "number"},
  "unit": {"enum": ["celsius", "fahrenheit"]},
  "condition": {"type": "string"},
  "required": ["location", "temperature", "unit"]
}
```

- **What each enforcement benefit means**:
  - **Type safety**: numbers are guaranteed to be numbers, so `temperature` is never text.
  - **Validation**: enum constraints prevent invalid values, so `unit` can only be "celsius" or "fahrenheit".
  - **Native support (2026)**: OpenAI, Anthropic and Google enforce schemas, with a strict mode.
  - **Reliability**: the output is schema-valid, but you still check business rules. A temperature of 2200 is a valid number and an impossible reading.

:::note Correction
In a complete JSON Schema document, `required` is a sibling of `properties`, not a field inside it, and the fields sit under `properties` of an object. The complete form is `{"type": "object", "properties": {...}, "required": ["location", "temperature", "unit"]}`. The fragment above is the shorthand used in the course material.
:::

**What the schema does and does not guarantee.** Code block 1 below validates six replies against this schema with Pydantic (a Python validation library). Strict mode rejects the text `"22"`, while the default mode quietly converts it to 22.0. Neither mode rejects 2200 degrees.

## What function calling is

<Infographic src="/img/bits-conv/s4-slide07.png" alt="Function calling APIs: a definition panel and an evolution timeline from 2023 Q2 to 2025 to 2026." caption="Left: the three-line definition. Right: the timeline." />

- **Definition**:
  - The model returns a structured call: a function name plus JSON arguments.
  - Your application executes it and returns the result.
  - The model uses the result to continue or answer.
- **Evolution timeline, from JSON calls to a tool standard** (the course material's claims, not checked here):

| When | What happened |
| --- | --- |
| 2023 Q2 | OpenAI launches function calling (GPT-4, GPT-3.5 Turbo) |
| 2023 Q4 | OpenAI adds parallel calls; the Gemini API ships with function calling |
| 2024 Q2 | Anthropic tool use is generally available for Claude 3 (in beta since Claude 2.1) |
| 2024 Q3 | OpenAI Structured Outputs: strict JSON Schema for tools |
| 2024 Q4 | Anthropic open-sources the Model Context Protocol (MCP) |
| 2025 to 2026 | MCP moves to the Linux Foundation; strict tools and tool search spread |

- **Reading the timeline**:
  - First came free-form JSON (2023), then parallel calls, then guaranteed schemas (2024), then a shared protocol so one tool server works with many models.
  - The mechanism did not change: the model writes a request, the application executes it.
  - Schick et al. (2023) is the research source named for the idea that a model can learn to call tools.

## The full round trip: who does what

<Infographic src="/img/bits-conv/s4-slide08.png" alt="Three lanes: User, Application (your code) and Model (LLM), with four numbered arrows: prompt and function declarations, function name and JSON arguments, result from the API, final answer." caption="Follow the numbered circles 1 to 4. Only step 2 and step 4 happen inside the model." />

- **The user asks, the model decides, the application executes.**
- **The four steps**:
  1. The application sends the prompt plus the function declarations (name, description, parameters).
  2. The model picks a function and returns its name plus JSON arguments. It runs nothing.
  3. The application validates the arguments, runs the function or API, and sends the result back.
  4. The model uses the result to write the final answer, and the application returns it to the user.
- **Key idea: the model decides, the application executes.**
- **Course terms**: step 2 alone is **function calling**; steps 1 to 4 together are **tool calling**.

```mermaid
sequenceDiagram
  participant U as User
  participant A as Application
  participant M as Model
  U->>A: Asks a question
  A->>M: 1. Prompt plus function declarations
  M-->>A: 2. Function name plus JSON arguments
  Note over A: Validates, then runs the function or API
  A->>M: 3. Result from the API
  M-->>A: 4. Final answer as text
  A-->>U: Response
```

**Figure: the same four steps as a sequence. The note box is the only place where real work happens, and it belongs to your code.**

- **Why the split matters**:
  - Because the model only writes text, a wrong request cannot delete data by itself. Your validation step is the gate.
  - Because you run the function, you can log it, rate-limit it, ask the user to confirm it and refuse it.
  - Vendors use the words loosely. OpenAI and Gemini say "function calling", Anthropic says "tool use", and many SDKs say "tool calls". The mechanics are the same. This course keeps the words apart to separate the request (done by the model) from the round trip (run by the application).

## The function-calling flow in five steps

<Infographic src="/img/bits-conv/s4-slide09.png" alt="Five numbered boxes: tool definitions plus messages, tool calls, execute function code, results, final response, shown with the get_weather Paris example." caption="The same flow as the four steps, with step 3 split into running the code and sending the result back." />

- **Tool definitions plus messages**: the application sends the tool schemas (for example `get_weather`) and the user's question.
- **Tool calls**: the model returns a call: `get_weather(city="Paris")`.
- **Execute function code**: the application runs the real API and gets `{"temperature": 14}`.
- **Results**: the application sends the tool result back with the conversation history.
- **Final response**: the model answers: "It's currently 14°C in Paris."

```mermaid
flowchart LR
  S1["1. Send schemas<br/>and the question"] --> S2["2. Model returns<br/>get_weather(city=Paris)"]
  S2 --> S3["3. App runs the API<br/>gets temperature 14"]
  S3 --> S4["4. App sends the result<br/>with the history"]
  S4 --> S5["5. Model answers<br/>14 degrees in Paris"]
```

**Figure: five steps, three owners. Steps 1, 3 and 4 belong to the application, steps 2 and 5 to the model.**

Code block 5 reproduces this exact flow and prints the message history after each step.

## LoanMitra: the lab story

The lab follows one person. Riya is a software engineer and a WILP (work-integrated learning programme) student. She is buying her first 2BHK flat in Whitefield, Bengaluru. Her bank's relationship manager quotes "40 lakh rupees, 8.5 percent, 20 years" (1 lakh is 100,000). Riya wants to know her EMI and whether she can afford it, so she builds a small assistant, **LoanMitra**. The five ideas of this session appear one at a time as she builds it. The sample banks and rates in the lab are fictional and for teaching only.

| Act | What Riya hits | Idea |
| --- | --- | --- |
| 0 | A text-only model is asked about today's weather | The problem |
| 1 | A calculator that cannot read | Idea 1, function |
| 2 | A chatbot that cannot count | Free-form text fails |
| 3 | Writing a contract for the calculator | Idea 2, tool |
| 4 | The model raises its hand | Idea 3, function calling |
| 5 | The application does the work | Idea 4, tool calling |
| 6 and 7 | Two questions at once; the question that breaks the pipeline | Parallel calls, then why one call is not enough (next chapter) |
| 8 and 9 | LoanMitra becomes a detective; seat belts | ReAct and safety (chapters 3 to 5) |

The lab runs on small open-weight Qwen models (Apache-2.0 licence) through the Transformers library, on a Colab notebook with a T4 GPU, and needs no API keys. That path cannot be run on this site. Every demo below therefore uses a clearly named scripted stand-in for the model, and the chapter says what that stand-in does and does not prove.

### The problem: an LLM cannot do everything

A language model is a text predictor. It was trained on a large, fixed snapshot of text, and given some text it predicts the most likely next words. That makes it excellent with language and leaves four gaps that no clever prompt can close.

| Gap | Why it happens | Example from Riya's week |
| --- | --- | --- |
| No live data | Its knowledge is frozen at the training cutoff | "What's the weather in Bengaluru right now?" "What is today's home-loan rate?" |
| No reliable exact calculation | It predicts digits as tokens; it does not run arithmetic | "What is the EMI on 40 lakh at 8.5% for 20 years?" |
| No private data | It has never seen your systems | "What is my outstanding loan balance?" |
| No actions in the world | Its only output is text | "Submit my loan application." |

- **A bigger model does not remove these gaps.** They are closed by letting the model ask your code to do what it cannot do itself.
- **Text-only model**: it answers from memory, that is, whatever was in its training data. For today's weather or today's rates that memory is stale or empty, so the model either refuses or makes something up.
- **Tool-using model**: it is told which tools exist. When it needs one, it asks for it. Your application runs real code and hands the result back, and the model answers from that result.

```mermaid
flowchart TB
  subgraph T["Text-only"]
    direction LR
    U1["User"] --> L1["Model"] --> A1["Answer from memory<br/>stale or invented"]
  end
  subgraph W["Tool use"]
    direction LR
    U2["User"] --> P2["Application"] --> L2["Model<br/>asks for get_weather"]
    L2 --> R2["Application runs it<br/>temp 24, raining"]
    R2 --> L3["Model answers<br/>from the result"]
  end
```

**Figure: the left path ends in a guess, the right path ends in an answer built from a real value.**

### The five ideas

| # | Idea | One-line meaning | Who is responsible |
| --- | --- | --- | --- |
| 1 | Function | Ordinary code that does the work | Python |
| 2 | Tool | A function the application chooses to expose, plus a contract (name, description, input schema) | Developer |
| 3 | Function calling | The model writes a structured request: which tool, with which arguments | Model |
| 4 | Tool calling | The application checks and runs that request, then returns the result to the model | Application |
| 5 | ReAct | Repeat 3 and 4 in a loop (think, act, observe) until the task is done | Application and model |

```mermaid
flowchart LR
  F["1. Function<br/>code that works"] --> T["2. Tool<br/>function plus contract"]
  T --> FC["3. Function calling<br/>model writes the request"]
  FC --> TC["4. Tool calling<br/>app validates and runs"]
  TC --> R["5. ReAct<br/>loop until done"]
```

**Figure: each idea adds one piece to the one before. Chapters 1 and 2 build ideas 1 to 4, chapter 3 builds idea 5.**

### Act 0: ask a text-only model about today's weather

The model gets no tools, only the question "What is the weather in Bengaluru right now? Give me the current temperature in degrees Celsius." One of two answers appears, and both prove the same point.

- **An honest refusal**: "I don't have access to real-time data." The model knows its limits and still cannot help.
- **A confident, invented answer**: "It's 27 degrees and sunny." This is worse, because it looks real.
- Either way the model answers from training memory, and today's weather is not in it. The weather question returns in idea 3.

### Act 1, idea 1: a Python function

Riya's friend Arjun, a finance graduate, sends her the EMI formula.

$$
\text{EMI} = P \times \frac{r\,(1+r)^{n}}{(1+r)^{n} - 1}, \qquad r = \frac{\text{annual rate}}{12 \times 100}, \qquad n = \text{years} \times 12
$$

In words: the monthly payment is the loan amount $P$ times a factor that depends only on the monthly interest rate $r$ and the number of monthly instalments $n$.

- A function is ordinary code: inputs in, output out. At this point it is just code. The model does not know it exists.
- **Three properties of a function**:

| Property | Meaning | Evidence |
| --- | --- | --- |
| Exact | It applies the real formula every time, with no approximation or guessing | 34,712.93 to the paisa |
| Deterministic | The same inputs always give the same output | Three runs, three identical lines |
| Passive | It runs only when some code calls it. It never runs by itself and cannot decide when it is needed | It ran only because the loop called it |

- **The flip side of "exact" is "strict".** A function accepts only the inputs it was written for. It cannot read English: calling it with a sentence raises a `TypeError`.

**Worked example, step by step.** The quote is 4,000,000 rupees at 8.5 percent for 20 years.

1. Monthly rate: $r = 8.5 / 12 / 100 = 0.00708333$.
2. Number of instalments: $n = 20 \times 12 = 240$.
3. Growth factor: $(1 + r)^{n} = 1.00708333^{240} = 5.441243$.
4. Top of the fraction: $4\,000\,000 \times 0.00708333 \times 5.441243 = 154\,168.54$.
5. Bottom of the fraction: $5.441243 - 1 = 4.441243$.
6. EMI: $154\,168.54 / 4.441243 = 34\,712.93$.
7. Total paid: $34\,712.93 \times 240 = 8\,331\,103.04$. Total interest: $8\,331\,103.04 - 4\,000\,000 = 4\,331\,103.04$.

In words: Riya pays about 34,713 rupees every month for 240 months, and the interest costs more than the flat's loan itself.

**Tool-ready functions.** Not every function makes a good tool. A tool-ready function has four properties.

| Property | Why it matters | In `calculate_emi` |
| --- | --- | --- |
| Does one clear job | It is easy to describe in one sentence, so the model knows when to use it | Computes an EMI, nothing else |
| Takes simple inputs (numbers, strings, lists) | The model must be able to write the inputs as JSON | Three numbers |
| Returns structured data (a dict), not printed text | The result goes back to the model as JSON, so it must be machine-readable | `{"emi": ..., "total_interest": ..., "currency": "INR"}` |
| Handles edge cases instead of crashing | The model will sometimes send unusual values | 0% interest is handled separately |

- **Counter-examples**: a function that prints its answer (the model never sees the output), one that takes a pandas DataFrame (the model cannot write that as JSON), or one that does five unrelated things (it is hard to describe, so the model will not know when to use it).
- **The edge case**: with a rate of 0 the formula divides by zero. The `if r == 0` branch returns principal divided by $n$ instead. For 1,000,000 over 10 years that is 8,333.33 per month and 0 interest.

> **Idea 1: Function** = code that does the work. It is exact, deterministic and passive. It needs exact, structured inputs, and it has no understanding of language.

### Act 2: the chatbot that cannot count

Riya tries the opposite: she asks a language model directly, "What is the monthly EMI for a 40 lakh home loan at 8.5% annual interest for 20 years? Reply with just the EMI amount." The model understands her English perfectly well. Can it do the maths?

- **Three attempts**: one greedy (temperature 0) and two sampled (temperature 0.8), each compared with the Python ground truth of 34,712.93.
- **Using the answers in a program**, for example to save them in a database, needs a regular expression, which is the brittle parsing described above.
- **What Riya observes**:
  - The number may be wrong, because language models predict tokens and do not run arithmetic. Even when it is close, she cannot verify it.
  - The format changes from call to call: "34,713", "Rs 34712.93", "approximately 34.7k".
  - Getting the value out needs a fragile regex.
- **Two half-heroes.** The function can count but cannot read. The model can read but cannot reliably count. The rest of the lab makes them work together.

Code block 2 shows what the regex does to four answer styles. The strings are illustrative formats from the lab text, not output of a real model.

### Act 3, idea 2: a tool

**A tool is a function that your application has decided to expose to the model, packaged with a contract that says what it does and what inputs it accepts.** Two parts of that definition matter most.

1. **The application decides, not the model.** The developer chooses which functions become tools. The model cannot discover functions in your codebase or add tools for itself. Riya's app might also contain `delete_customer()`, but it is invisible to the model unless she exposes it.
2. **The model receives the contract, never the code.** The model only ever sees text, so the contract is all it knows about the tool.

**The contract has three parts.**

| Part | Question it answers for the model | In `calculate_emi` |
| --- | --- | --- |
| Name | What do I call? | `calculate_emi` |
| Description | What does it do, and when should I use it? | "Calculate the monthly EMI... Use this whenever the user wants an EMI..." |
| Input schema (JSON Schema) | Which inputs, what types and formats, and which are required? | `principal`: number, `annual_rate`: number, `years`: integer, all required |

- **Function versus tool**: `calculate_emi` the function is the same Python code as before. It becomes a tool only once the application pairs it with this contract and offers it to the model. Tool = function + contract + the application's decision to expose it.
- **The contract can be written from the function itself.** The Transformers library derives it from the type hints (which give the types) and the docstring (which gives the description and the parameter descriptions). Code block 3 does the same with a small standard-library function.

| Contract part | Comes from |
| --- | --- |
| Name | `def calculate_emi(...)` |
| Description | The first paragraph of the docstring |
| Types (`number`, `integer`) | The type hints `float` and `int` |
| Parameter descriptions | The `Args:` section of the docstring |
| `required` | Parameters without default values |

- **The docstring is no longer just documentation. It is the prompt the model reads.**
- **The intern test.** Could a new intern call this tool correctly using only the contract? Check that it has a clear name (`calculate_emi`, not `do_thing`), a description that says when to use it, each parameter's format with an example (`4000000` for 40 lakh, `8.5` for 8.5%), and every needed parameter marked `required`.
- **What the model receives.** The contract is pasted straight into the prompt as text. The body of `calculate_emi` never reaches the model: searching the prompt for `principal * r` finds nothing. This is why the wording of the contract matters so much.

> **Idea 2: Tool** = a function the application chooses to expose + a contract (name, description, input schema). The developer decides what is exposed. The model only reads the contract.

### Act 4, idea 3: function calling

**Key idea: the model does not execute Python code.** Given the user's question and the tool contracts, the model does two things:

1. It chooses a suitable tool, or decides that none is needed.
2. It writes structured arguments for that tool, as JSON.

Its output is still just text. Running the code is someone else's job. That is a strong claim, so the lab proves it with three experiments. A spy wrapper counts every real execution of `calculate_emi`.

- **Experiment 1: we ask; does the function run?** The model gets the question and the contract.
  - The output is a string, with a request wrapped in `<tool_call>` tags.
  - The function ran 0 times. The model wrote a call; it did not make one.
  - There is no EMI number anywhere in the output.
- **Experiment 2: what exactly did the model produce?** The two jobs of function calling are choosing the tool and writing the arguments.
  - The model turned the English "40 lakh ... 8.5% ... 20 years" into `{"principal": 4000000, "annual_rate": 8.5, "years": 20}`.
  - It used the contract's descriptions ("4000000 for 40 lakh") to get the format right.
  - The numbers are numbers, not strings: that is the type safety promised by structured output.
  - This is the part only a language model can do: turn language into a structured request. The function cannot, as Act 1 showed.
- **Experiment 3: the tool does not even exist.** The weather question from Act 0 returns. A contract is written by hand for `get_current_weather`, but no Python function stands behind it anywhere.
  - The model happily "calls" `get_current_weather(city="Bengaluru", ...)` although no such function exists.
  - Unlike Act 0 it no longer refuses or invents a temperature. It asks for the data it needs.
  - So the model works purely from the contract. It never needed the code, never looked for it and never ran it. Whether a real weather API runs after this is entirely up to the application.

| Function calling is | Function calling is not |
| --- | --- |
| The model choosing a tool from the contracts it was given | The model running Python, calling an API or touching a database |
| The model writing arguments as structured JSON | A guarantee that the arguments are valid (the application must still check them) |
| A request: "please call X with these inputs" | The result: the model does not know the answer yet |

> **Idea 3: Function calling** = the model's ability to respond with a structured request (tool name + JSON arguments) instead of free text. The request is just text. Nothing has been executed yet.

### Act 5, idea 4: tool calling

Act 4 ended with a request and no result. Someone has to act on it: Riya's Python application. Tool calling is the complete round trip the application runs around the model's request.

```mermaid
sequenceDiagram
  participant U as User (student)
  participant A as Application (Python)
  participant M as Model (text in, text out)
  U->>A: EMI for 40 lakh?
  A->>M: question plus tool cards
  M-->>A: please call calculate_emi(...)
  Note over A: checks the request, then RUNS calculate_emi
  A->>M: result with emi 34712.93
  M-->>A: Your EMI is 34,712.93
  A-->>U: Your EMI is ...
```

**Figure: the lab's round trip with its real tool. The note box is the only place where the formula runs.**

- **First the application checks the request.** The model's arguments are untrusted input, so the application validates them with Pydantic before running anything.
  - `principal` must be above 0 and at most 100,000,000 (10 crore rupees).
  - `annual_rate` must be at least 0 and below 30. A rate of 0 is allowed because the function handles it.
  - `years` must be an integer from 1 to 40.
- **The registry is an allow-list.** `TOOLS` maps a name to a function and its argument model. It is the only set of tools the application is willing to run.
- **`run_tool` never raises.** An unknown tool, invalid arguments and a crash inside the function all come back as a dictionary with an `error` key. That error goes back to the model as a result, so it can fix its arguments and try again.
- **The number in the answer now comes from Python, not from token prediction.** The spy counter went from 0 in Act 4 to 1: the function ran exactly once, and the application ran it.

**The four terms side by side.**

| Term | What it is | Who does it | In Riya's story |
| --- | --- | --- | --- |
| Function | Ordinary code that does the work | Python | `calculate_emi()` and its formula |
| Tool | A function the application chooses to expose, plus its contract | Developer | The `emi_card` of Act 3 |
| Function calling | The model's capability to choose a tool and write a structured request instead of prose. It executes nothing | Model | The `<tool_call>` text; spy count 0 |
| Tool calling | The end-to-end round trip: contracts out, request back, application validates and runs, result returns, model answers | Application and model | `tool_calling_once()`; spy count 1 |

:::note Vendor terms
In practice vendors use these words interchangeably. OpenAI and Gemini say "function calling", Anthropic says "tool use", and many SDKs say "tool calls". The API mechanics are the same. This course keeps the words apart to separate the request (function calling, done by the model) from the round trip (tool calling, orchestrated by the application). The application, not the model, runs every tool.
:::

## Code you can run

All blocks use Python 3.12 and Pydantic 2.14.4, run in a clean virtual environment on 21 November 2026. They need no model and no network. Where the lab uses a real Qwen model, the blocks below use a `ScriptedModel` (a stand-in that returns the exact text a model produces for this question). What that proves: the application-side mechanics, validation and counting. What it does not prove: that a real model chooses the right tool or writes good arguments.

### Block 1: the EMI function, by hand and by loop

We first compute the EMI exactly as the worked example did, then check it by paying the loan off month by month, then show the zero-rate edge case and what happens when the function is given a sentence.

```python
def calculate_emi(principal: float, annual_rate: float, years: int) -> dict:
    r = annual_rate / 12 / 100
    n = years * 12
    if r == 0:
        emi = principal / n
    else:
        emi = principal * r * (1 + r) ** n / ((1 + r) ** n - 1)
    return {
        "emi": round(emi, 2),
        "total_payment": round(emi * n, 2),
        "total_interest": round(emi * n - principal, 2),
        "currency": "INR",
    }


r = 8.5 / 12 / 100
n = 20 * 12
growth = (1 + r) ** n
print(f"r = {r:.8f}   n = {n}   (1+r)^n = {growth:.6f}")
top = 4_000_000 * r * growth
bottom = growth - 1
print(f"top = {top:,.2f}   bottom = {bottom:.6f}   top / bottom = {top / bottom:,.2f}")

for _ in range(3):
    print(calculate_emi(4_000_000, 8.5, 20))

balance = 4_000_000.0
emi = calculate_emi(4_000_000, 8.5, 20)["emi"]
for month in range(n):
    balance = balance * (1 + r) - emi
print(f"balance after {n} payments of {emi}: {balance:.2f}")

print("0% interest:", calculate_emi(1_000_000, 0, 10))

try:
    calculate_emi("EMI for 40 lakh at 8.5% for 20 years?")
except TypeError as error:
    print("TypeError:", error)

try:
    calculate_emi("40 lakh", 8.5, 20)
except TypeError as error:
    print("TypeError:", error)
```

**Reading the output**

- `r = 0.00708333`, `n = 240` and `(1+r)^n = 5.441243` are the numbers of the worked example. `top / bottom = 34,712.93` matches the lab's figure.
- The three identical dictionaries show that the function is deterministic: `emi` 34712.93, `total_payment` 8331103.04, `total_interest` 4331103.04.
- The balance after 240 payments is -0.42 rupees, not 0. The EMI is rounded to the paisa, so 240 payments overshoot by under half a rupee. A balance of thousands would mean a wrong formula.
- The 0% case prints `emi` 8333.33 and `total_interest` 0.0. Without the branch the call would divide by zero.
- A sentence as the only argument gives `TypeError: calculate_emi() missing 2 required positional arguments`. The string `"40 lakh"` in the first slot gives a different and more confusing error, `can't multiply sequence by non-int of type 'float'`, which is a hint that a bad value can fail deep inside the function. Validate before calling.

**Line by line**

- `r = annual_rate / 12 / 100`: percent per year becomes a fraction per month.
- `top = 4_000_000 * r * growth` and `bottom = growth - 1` are the two halves of the fraction, printed so you can follow them with a pencil.
- `balance = balance * (1 + r) - emi` adds a month of interest and subtracts one payment. It is an independent check, not a copy of the formula.

### Block 2: why a regular expression is not a parser

The next block runs the lab's regex on four answer styles, to show how a fragile parse silently produces a wrong number.

```python
import re

texts = ["₹34,713", "Rs 34712.93", "approximately 34.7k", "about 34,700 per month"]
pattern = re.compile(r"\d[\d,]*\.?\d*")
for text in texts:
    found = pattern.findall(text)
    print(f"{text!r:28} regex found {found}")

parsed = []
for text in texts:
    first = pattern.findall(text)[0].replace(",", "")
    parsed.append(float(first))
print("parsed as numbers:", parsed)
truth = 34712.93
for value in parsed:
    print(f"{value:>10,.2f} off by {value - truth:>10,.2f}")
```

**Reading the output**

- Two answers parse close to the truth: 34,713 is 0.07 away and 34,712.93 is exact.
- "approximately 34.7k" parses as 34.7, wrong by 34,678.23. No error is raised. The program saves a number that is 1,000 times too small.
- "about 34,700" parses to 34,700, wrong by 12.93, and it still looks plausible.
- This is the quiet failure that structured output removes: the wrong value is not an exception, it is data.

**Line by line**

- `\d[\d,]*\.?\d*` takes the first run of digits, commas and one decimal point. It cannot see the letter `k`.
- `.replace(",", "")` is needed because `float("34,713")` fails.

### Block 3: schema validation of the weather reply

This block validates six replies against the weather schema, once in Pydantic's default mode and once in strict mode.

```python
import json
from typing import Literal

from pydantic import BaseModel, ValidationError


class Weather(BaseModel):
    location: str
    temperature: float
    unit: Literal["celsius", "fahrenheit"]
    condition: str | None = None


good = '{"location": "Paris", "temperature": 22, "unit": "celsius", "condition": "partly_cloudy"}'
cases = {
    "valid": good,
    "temperature as text": '{"location": "Paris", "temperature": "22", "unit": "celsius"}',
    "temperature in words": '{"location": "Paris", "temperature": "twenty-two", "unit": "celsius"}',
    "unit outside the enum": '{"location": "Paris", "temperature": 22, "unit": "kelvin"}',
    "required field missing": '{"location": "Paris", "unit": "celsius"}',
    "valid but absurd": '{"location": "Paris", "temperature": 2200, "unit": "celsius"}',
}

for mode in (False, True):
    print("strict mode" if mode else "default (lax) mode")
    for label, text in cases.items():
        try:
            item = Weather.model_validate_json(text, strict=mode)
            print(f"  {label:24} accepted -> temperature={item.temperature!r}")
        except ValidationError as error:
            first = error.errors()[0]
            print(f"  {label:24} rejected: {first['loc'][0]} {first['type']}")

hot = Weather.model_validate_json(cases["valid but absurd"])
print("business rule still needed:", hot.temperature > 60)
```

**Reading the output**

- Default mode accepts `"22"` and converts it to 22.0. It rejects "twenty-two", `"kelvin"` and the missing `temperature`.
- Strict mode also rejects `"22"`. Use strict validation whenever a downstream system expects a real number.
- The integer 22 is stored as 22.0 because the field is a `float`, matching JSON Schema's `number`.
- Both modes accept 2200 degrees and the last line prints `True` for the business-rule check. Schema-valid is not the same as true.

**Line by line**

- `Literal["celsius", "fahrenheit"]` is the enum of the schema.
- `condition: str | None = None` makes the field optional, as it is absent from `required`.
- `strict=mode` is passed to `model_validate_json`, so the same model is tried both ways.

### Block 4: the tool contract from type hints and a docstring

This block builds a contract from a function with the standard library only, and compares it with a poorly documented function.

```python
import inspect
import json
import re

JSON_TYPES = {float: "number", int: "integer", str: "string", bool: "boolean"}


def calculate_emi(principal: float, annual_rate: float, years: int) -> dict:
    """
    Calculate the monthly EMI (equated monthly instalment) for a home loan.
    Use this whenever the user wants an EMI, a monthly payment, or the total interest on a loan.

    Args:
        principal: Loan amount in rupees as a plain number, e.g. 4000000 for 40 lakh (1 lakh = 100000).
        annual_rate: Annual interest rate in percent, e.g. 8.5 for 8.5% per year.
        years: Loan tenure in whole years, e.g. 20.
    """
    return {}


def make_card(func):
    doc = inspect.getdoc(func)
    description, _, args_block = doc.partition("Args:")
    arg_docs = dict(re.findall(r"^\s*(\w+):\s*(.+)$", args_block, flags=re.M))
    properties, required = {}, []
    for name, param in inspect.signature(func).parameters.items():
        properties[name] = {"type": JSON_TYPES[param.annotation]}
        if name in arg_docs:
            properties[name]["description"] = arg_docs[name]
        if param.default is inspect.Parameter.empty:
            required.append(name)
    return {
        "type": "function",
        "function": {
            "name": func.__name__,
            "description": " ".join(description.split()),
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


card = make_card(calculate_emi)
print("NAME        :", card["function"]["name"])
print("DESCRIPTION :", card["function"]["description"])
print("INPUT SCHEMA:")
print(json.dumps(card["function"]["parameters"], indent=2))

prompt_text = json.dumps(card)
print("body of the function in the contract?", "principal * r" in prompt_text)
print("contract size:", len(prompt_text), "characters")

def calc(a: float, b: float, c: int) -> dict:
    """Compute loan thing."""
    return {}


bad = make_card(calc)
print(json.dumps(bad["function"]))
print("bad contract size:", len(json.dumps(bad)), "characters")
print("parameter descriptions:", sum("description" in p for p in bad["function"]["parameters"]["properties"].values()))
```

**Reading the output**

- The name, the description (the docstring's first paragraph on one line) and the schema all come from the function. `required` lists all three parameters because none has a default.
- `body of the function in the contract? False` confirms that the model never sees `principal * r`.
- The good contract is 678 characters. The bad one for `calc(a, b, c)` is 243 characters and has 0 parameter descriptions. The model would have to guess that `a` is rupees, `b` a percent and `c` years.
- This is exercise 1 of the lab: the bad card may still work on a strong model and fail on a small one. The block shows how little information the bad card carries, not how a model reacts to it, because no model was run.

**Line by line**

- `inspect.getdoc` returns the cleaned docstring, and `partition("Args:")` splits the description from the parameter lines.
- `JSON_TYPES` maps Python types to JSON Schema types: `float` to `number`, `int` to `integer`.
- `inspect.Parameter.empty` marks a parameter with no default, which is what `required` means.

### Block 5: the three experiments and the round trip

This longer block proves that the function runs only when the application runs it. It uses the `ScriptedModel` stand-in, a spy counter, Pydantic validation and an allow-list.

```python
import functools
import json
import re
from collections import Counter

from pydantic import BaseModel, Field, ValidationError

RUN_COUNT = Counter()


def spy(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        RUN_COUNT[func.__name__] += 1
        return func(*args, **kwargs)

    return wrapper


@spy
def calculate_emi(principal: float, annual_rate: float, years: int) -> dict:
    r, n = annual_rate / 1200, years * 12
    emi = principal / n if r == 0 else principal * r * (1 + r) ** n / ((1 + r) ** n - 1)
    return {"emi": round(emi, 2), "total_payment": round(emi * n, 2), "currency": "INR"}


class EMIArgs(BaseModel):
    principal: float = Field(gt=0, le=100_000_000)
    annual_rate: float = Field(ge=0, lt=30)
    years: int = Field(ge=1, le=40)


TOOLS = {"calculate_emi": (calculate_emi, EMIArgs)}
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


class ScriptedModel:
    def __call__(self, messages, tools=None):
        if messages[-1]["role"] == "tool":
            result = json.loads(messages[-1]["content"])
            return f"Your EMI is Rs {result['emi']:,.2f} a month."
        question = messages[-1]["content"].lower()
        names = [t["function"]["name"] for t in tools or []]
        if "emi" in question and "calculate_emi" in names:
            call = {"name": "calculate_emi", "arguments": {"principal": 4000000, "annual_rate": 8.5, "years": 20}}
        elif "weather" in question and "get_current_weather" in names:
            call = {"name": "get_current_weather", "arguments": {"city": "Bengaluru", "unit": "celsius"}}
        else:
            return "I do not have access to real-time data."
        return "<tool_call>\n" + json.dumps(call) + "\n</tool_call>"


def parse_reply(text):
    calls = []
    for raw in TOOL_CALL_RE.findall(text):
        obj = json.loads(raw)
        calls.append({"name": obj["name"], "arguments": obj["arguments"]})
    return TOOL_CALL_RE.sub("", text).strip(), calls


def run_tool(name, arguments):
    if name not in TOOLS:
        return {"error": f"Unknown or unauthorised tool '{name}'. Available: {list(TOOLS)}"}
    func, schema = TOOLS[name]
    try:
        valid = schema(**arguments)
    except ValidationError as error:
        return {"error": f"Invalid arguments for {name}: {error.errors()[0]['msg']}"}
    return func(**valid.model_dump())


model = ScriptedModel()
emi_card = {"function": {"name": "calculate_emi"}}
weather_card = {"function": {"name": "get_current_weather"}}
question = "What's my EMI for a 40 lakh home loan at 8.5% for 20 years?"
messages = [{"role": "user", "content": question}]

raw = model(messages, tools=[emi_card])
print("Experiment 1: raw output ->", repr(raw))
print("type:", type(raw).__name__, "| times calculate_emi ran:", RUN_COUNT["calculate_emi"])

content, calls = parse_reply(raw)
call = calls[0]
print("Experiment 2: tool", call["name"], "| arguments", call["arguments"])
print("argument types:", {k: type(v).__name__ for k, v in call["arguments"].items()})

raw_w = model([{"role": "user", "content": "What is the weather in Bengaluru right now?"}], tools=[weather_card])
print("Experiment 3: raw output ->", raw_w)
print("function get_current_weather exists?", "get_current_weather" in globals())

print("without any tool card:", model([{"role": "user", "content": "weather in Bengaluru?"}]))

result = run_tool(call["name"], call["arguments"])
print("the application runs the tool:", result, "| runs:", RUN_COUNT["calculate_emi"])
messages += [{"role": "assistant", "content": raw}, {"role": "tool", "content": json.dumps(result)}]
print("final answer:", model(messages, tools=[emi_card]))

print("rejected:", run_tool("calculate_emi", {"principal": "40 lakh", "annual_rate": 8.5, "years": 20}))
print("rejected:", run_tool("get_current_weather", {"city": "Bengaluru"}))
print("runs after the two rejected calls:", RUN_COUNT["calculate_emi"])
```

**Reading the output**

- Experiment 1: the raw output is a `str` and the counter shows 0 runs. The request exists, the execution does not.
- Experiment 2: the arguments are `principal` 4000000 (int), `annual_rate` 8.5 (float), `years` 20 (int). All are numbers.
- Experiment 3: `get_current_weather` exists as a request while the check `"get_current_weather" in globals()` prints `False`.
- Without any tool card the stand-in answers "I do not have access to real-time data", the refusal of Act 0.
- After `run_tool` the counter is 1 and the final answer is "Your EMI is Rs 34,712.93 a month."
- Two bad requests are rejected: the string `"40 lakh"` fails as "Input should be a valid number", and `get_current_weather` is "Unknown or unauthorised". The counter stays at 1.

**Line by line**

- `spy` wraps a function so that every real execution adds one to `RUN_COUNT`. Rejected calls never reach the wrapper.
- `TOOL_CALL_RE` extracts the JSON between `<tool_call>` tags, the format Qwen models use.
- `ScriptedModel.__call__` looks at the last message: a `tool` role means "write the final answer", otherwise it returns a request.
- `run_tool` never raises. It returns `{"error": ...}` so the model can read the problem as an observation.

### Block 6: the five-step weather flow

The last block follows the weather example step by step and prints the message history, which is the thing the application sends back in step 4.

```python
import json

from pydantic import BaseModel


class WeatherArgs(BaseModel):
    city: str


def get_weather(city: str) -> dict:
    return {"temperature": 14}


TOOLS = {"get_weather": (get_weather, WeatherArgs)}
declarations = [{"name": "get_weather", "description": "Current temperature in a city", "parameters": {"city": "string"}}]


def fake_model(messages, tools):
    if messages[-1]["role"] == "tool":
        data = json.loads(messages[-1]["content"])
        return {"role": "assistant", "content": f"It's currently {data['temperature']}°C in Paris."}
    return {"role": "assistant", "tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}]}


messages = [{"role": "user", "content": "What is the weather in Paris?"}]
print("step 1  app -> model  :", messages[-1]["content"], "| tools:", [d["name"] for d in declarations])

reply = fake_model(messages, declarations)
call = reply["tool_calls"][0]
messages.append(reply)
print("step 2  model -> app  :", f"{call['name']}(city={call['arguments']['city']!r})")

func, schema = TOOLS[call["name"]]
result = func(**schema(**call["arguments"]).model_dump())
messages.append({"role": "tool", "content": json.dumps(result)})
print("step 3  app runs it   :", result)
print("step 4  app -> model  : history now has", len(messages), "messages:", [m["role"] for m in messages])

final = fake_model(messages, declarations)
messages.append(final)
print("step 5  model -> user :", final["content"])
print("roles in order:", [m["role"] for m in messages])
```

**Reading the output**

- After step 3 the history has 3 messages with the roles `user`, `assistant` and `tool`. The model needs the earlier request in the history to understand the result.
- The final history is `user`, `assistant`, `tool`, `assistant`: four entries for one answer.
- The final text is "It's currently 14°C in Paris."

**Line by line**

- `schema(**call["arguments"]).model_dump()` validates the arguments and passes only validated values to the function.
- The `tool` message carries the result as JSON text, because the model only reads text.

## The same experiment with a real model (not run on this site)

:::warning Not run on this site
The code below is the lab's real-model path, with its comments removed. It needs a Colab T4 GPU, the Transformers library, an internet connection to download the Qwen weights, and about 8 GB of GPU memory for the 4B model. It was not executed here, so the exact wording of the replies, whether the model calls the tool, and the argument values are unverified.
:::

```python
import json, re, time, hashlib
from collections import Counter
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.utils import get_json_schema

GPU = torch.cuda.is_available()
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507" if GPU else "Qwen/Qwen2.5-1.5B-Instruct"
dtype = torch.float16 if GPU else torch.float32
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype, device_map="auto")
model.eval()

def generate(messages, tools=None, max_new_tokens=512, temperature=0.0):
    prompt = tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False)
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    if temperature > 0:
        sampling = dict(do_sample=True, temperature=temperature, top_p=0.9)
    else:
        sampling = dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             pad_token_id=tok.eos_token_id, **sampling)
    text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)
    for junk in ("<|im_end|>", "<|endoftext|>"):
        text = text.replace(junk, "")
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return text.strip()

def make_card(func):
    card = get_json_schema(func)
    card["function"].pop("return", None)
    return card

emi_card = make_card(calculate_emi)
messages = [{"role": "user", "content": "What's my EMI for a 40 lakh home loan at 8.5% for 20 years?"}]
raw = generate(messages, tools=[emi_card])
print(raw)
```

- **Two model sizes**: the 4B model suits the multi-step acts and needs a T4 GPU. The 1.5B model is light and fast, fine for acts 1 to 6, and shakier on multi-step ReAct.
- **`generate`** is the only way the notebook talks to the model: text in, text out. The chat template pastes the tool cards into the prompt, which is the "contract pasted into the prompt" of Act 3.
- **`temperature=0.0`** switches sampling off so the same question gives the same reply, which makes the experiments repeatable.

## Common mistakes

1. **"The model called the function."** It feels true because the answer arrives with a correct number. In fact the model wrote a request and your code executed it. Treat every request as untrusted input: validate it, log it, and run it only if the name is on the allow-list.
2. **Trusting a schema-valid argument.** A value that passes the type check can still break a business rule (an annual rate of 85, a loan of 10 crore). Add range limits to the argument model and check business rules after the schema.
3. **Parsing free text with a regex.** It works on the three answers you tried and fails silently on the fourth, as "34.7k" did. Ask for structured output and validate it.
4. **Exposing a function with a thin contract.** A name like `calc`, no parameter descriptions and no example values force the model to guess. Write the docstring for the model, with formats and examples.
5. **Using "function calling" and "tool calling" as if the vendors agreed.** They do not, so check what a term means in the document you are reading. In this course function calling is the model's request and tool calling is the whole round trip.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> In the four steps of the round trip, which steps does the model perform and which does the application perform?</summary>

The model performs step 2 (choose a function and write its JSON arguments) and step 4 (write the final answer). The application performs step 1 (send the prompt and declarations) and step 3 (validate, run, and send the result back). By the course terms, step 2 alone is function calling and steps 1 to 4 together are tool calling.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why does the model receive the contract and never the code of the function?</summary>

A model only reads text, and the contract is the text that tells it what the tool is for and what inputs it takes. The body of the function would add nothing the model can use and would leak implementation detail. The block that searched the prompt for `principal * r` found nothing, which confirms it.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A reply is `{"location": "Paris", "temperature": "22", "unit": "celsius"}`. Is it valid, and what decides the answer?</summary>

It depends on the validation mode. In default mode Pydantic converts the text `"22"` to 22.0 and accepts it. In strict mode it rejects the reply, because the schema says number and a string is not a number. If a downstream system needs a real number, validate in strict mode, or convert on purpose.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> The function ran 0 times after the model replied. Name two other facts that the three experiments showed.</summary>

First, the model's output is a string that contains a request, and it contains no EMI number. Second, the model wrote a call for `get_current_weather` although no such function exists, so it works from the contract alone. A third fact: the numbers in the arguments are numbers, not strings.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> By hand, what is the monthly EMI when the loan is 1,000,000 rupees at 0 percent for 10 years, and why is a special branch needed?</summary>

With $r = 0$ the formula has $(1+r)^n - 1 = 0$ in the denominator and cannot be evaluated. At 0 percent the payment is simply the principal spread evenly: $1\,000\,000 / 120 = 8\,333.33$. The block printed this value with total interest 0.0.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Lab exercise 1: copy `calculate_emi` as `calc(a: float, b: float, c: int)` with a one-line docstring and no argument descriptions. Does the model still map 40 lakh, 8.5% and 20 years to the right parameters?</summary>

This needs a real model and was not run here. The comparison that was run shows what the model loses: the good contract is 678 characters and the bad one 243, with no parameter descriptions. Without "4000000 for 40 lakh" the model has to guess whether `a` is 40, 4000000 or 4. Expect a strong model to often recover from the three types, and a small model to swap or mis-scale arguments. Run it with both Qwen sizes and count correct calls.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> The model sends `{"principal": 4000000, "annual_rate": 8.5, "years": 20.5}`. What happens in the registry, and what should the model see?</summary>

`years` is declared as an integer and 20.5 is not a whole number, so Pydantic rejects it. `run_tool` returns `{"error": "Invalid arguments for calculate_emi: ..."}` and the function does not run. That dictionary goes back as the observation, so the model can retry with 20 or 21. The tenure field says "in whole years", which is also what the contract tells the model.

</details>

## Go deeper

The course material names these sources for this part. They were not opened again for these notes, so check the details in the originals.

- Schick et al. (2023), Toolformer: language models can teach themselves to use tools.
- OpenAI (2026), function-calling guide and Structured Outputs guide.
- Anthropic (2026), tool-use documentation.
- Google (2026), Gemini API function-calling guide.
- JSON Schema (2020), specification.
- Model Context Protocol (2025), announcement and specification.

## Check yourself

- I can name the four gaps of a text-only model and give an example of each.
- I can say what a JSON Schema enforces and what it cannot, such as business rules.
- I can write the three parts of a tool contract and say where each comes from in a Python function.
- I can say which of the four round-trip steps are done by the model and which by the application.
- I can explain with evidence why the model executes nothing.
- I can use "function calling" and "tool calling" in the course sense and know how vendors use them.
- I can write an allow-list registry that validates arguments and returns errors instead of raising.

## Where to go next

- Next chapter: [Tool definitions and providers](/docs/bits/conversational-ai/session-6/tool-definitions-and-providers), on writing contracts the model uses correctly, comparing providers and running calls in parallel.
- Related: [Structured outputs and design](/docs/bits/conversational-ai/session-3/structured-outputs), where the schema and validation loop were first built.
- The ReAct loop that fixes the one-shot pipeline: [ReAct agents](/docs/bits/conversational-ai/session-6/react-agents).
