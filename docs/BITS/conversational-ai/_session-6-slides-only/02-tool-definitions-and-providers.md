---
id: bits-conv-s6-tool-definitions
title: "Tool definitions, providers and parallel calls"
sidebar_label: "2 · Tool definitions and providers"
sidebar_position: 2
slug: /bits/conversational-ai/session-6/tool-definitions-and-providers
description: "How to write tool definitions a model uses correctly, how providers compare, when calls can run in parallel, native versus library constrained generation, and why a dependency chain breaks a one-shot pipeline."
tags: [bits, conversational-ai]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS AIMLCZG521, Lecture 4 slides, lab notebook and the ReAct paper

**In one line.** A model uses a tool only as well as its definition lets it, independent tool calls should run at the same time so the wait is the slowest call and not the sum, and a question whose steps depend on each other cannot be answered by a single round trip.

:::tip Before you start
- You should know the four steps of the tool-calling round trip and who performs each: see [Structured output and function calling](/docs/bits/conversational-ai/session-6/structured-output-and-function-calling).
- You should know the structured-output toolbox (schemas, validation loops, constrained decoding): see [Structured outputs and design](/docs/bits/conversational-ai/session-3/structured-outputs).
- You should know what a request costs in latency and money: see [Serving, cost and reliability](/docs/bits/conversational-ai/session-5/serving-cost-and-reliability) and [Choosing models](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts).
- Reading time about 35 minutes, plus 5 minutes to run the five code blocks. Next chapter: [ReAct agents](/docs/bits/conversational-ai/session-6/react-agents).
- After this chapter you can review a tool definition against the course rules, choose between native function calling and a library, say when calls run in parallel, compute the time saved, and explain why a dependency chain needs a loop.
:::

:::note Source and status
This chapter is built from the Lecture 4 slides, the lab notebook and the ReAct paper. The class recording for this session was not available, so statements the lecturer added in class are not included yet. The provider table and all version names in it are the course material's October 2026 claims. They were not checked against vendor pages here, and limits change often.
:::

## In 30 seconds

Think of a new intern handed a phone list. If the list says "Dept 4: stuff", the intern guesses and phones the wrong person. If it says "Accounts, for invoice questions, give the invoice number, for example INV-1042", the intern gets it right the first time. A tool definition is that phone list for the model. When the intern has two independent calls to make, say the calendar office and the weather desk, a smart intern dials both and waits for the slower one. When the second call needs the first call's answer, the intern must wait. Last, a dependent question such as "find the cheapest bank, then work out my payment there" cannot be done in one pass at all, because the second call is unknown until the first answer arrives.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Tool definition | The name, description and parameter schema the model reads | `search_customer_by_email` with an email parameter |
| Intern test | Could a person call the tool correctly from the schema alone? | A schema with examples passes, "do_thing" fails |
| Enum | A list of allowed values | `status` is "pending" or "approved" |
| Parallel function calling | The model requests several independent tools in one turn and the application runs them together | Calendar and weather at once |
| Sequential calling | One call after another because a later call needs an earlier result | Search the database, then email the results |
| Constrained generation | Limiting which tokens the model may produce so the output fits a grammar or schema | Outlines, XGrammar |
| Instructor | A Python library that wraps API calls with Pydantic validation and retries | A failed validation triggers another call |
| Dependency chain | A task where each step needs the previous step's output | Rates, then EMI, then affordability |
| FOIR | Fixed obligation to income ratio: the share of income a bank lets go to loan payments | EMI of at most 40% of take-home pay |

## Tool definition best practices

<Infographic src="/img/bits-conv/s4-slide10.png" alt="Two columns of rules for tool definitions: DOs on the left and DON'Ts on the right, with a critical insight about the intern test below." caption="Read each DO against the DON'T on the same row: every rule has a failure that it prevents." />

The rules for reliable function calling in production, in pairs.

| DO | DON'T |
| --- | --- |
| Use clear, descriptive names such as `search_customer_by_email` | Use vague names such as `do_thing` or `process_data` |
| Write detailed parameter descriptions with the expected format and examples | Skip parameter descriptions: the model guesses and makes errors |
| Use enums for constrained values, such as `status: [pending, approved]` | Use free-text strings where the values are fixed |
| Mark required and optional parameters explicitly | Forget to mark required fields: the model may omit them |
| Add validation ranges (minimum and maximum) for numeric inputs | Expose dozens of tools at once (fewer than 20 is advised) |

- **Critical insight: detailed descriptions are the biggest factor in correct tool use.**
- **The intern test**: could a person call the tool from the schema alone? If a new intern would have to ask a question, the model will guess the answer.
- **Why each rule works**:
  - A descriptive name tells the model when the tool fits before it reads anything else.
  - A description with an example removes ambiguity such as rupees against lakh, or 8.5 against 0.085.
  - An enum turns an open guess into a choice, so "approved" can never arrive as "Approved!".
  - Required marking tells the model which arguments it must ask the user for, instead of inventing them.
  - A range lets the validation step reject a wild number before the function sees it.
  - Many tools compete for the model's attention and for context space, so choose the few that matter.

```mermaid
flowchart LR
  D["Draft tool<br/>definition"] --> T{"Intern test:<br/>callable from the<br/>schema alone?"}
  T -->|no| FIX["Add name, examples,<br/>enum, range, required"]
  FIX --> T
  T -->|yes| C{"Fewer than 20<br/>tools exposed?"}
  C -->|no| TRIM["Remove or group tools"]
  TRIM --> C
  C -->|yes| SHIP["Expose to the model"]
```

**Figure: a definition goes round the loop until the intern test passes, then the tool count is checked.**

## Provider comparison, October 2026

<Infographic src="/img/bits-conv/s4-slide11.png" alt="Provider comparison table with columns provider, feature, max tools, parallel and strict schema for OpenAI, Anthropic Claude, Gemini and open models served with vLLM." caption="Read across a row: what each provider offers for tool calling, and whether strict schemas are enforced." />

:::warning Verify before you rely on it
The course material says "limits change often, verify in official docs". The table below is its October 2026 claim, reproduced as given. It was not checked against any vendor page for these notes.
:::

| Provider | Feature | Max tools | Parallel | Strict schema |
| --- | --- | --- | --- | --- |
| OpenAI GPT-6.x | Function calling | No cap; fewer than 20 advised | Yes | Yes, `strict: true` |
| Claude Sonnet 5.5 | Tool use | Thousands (tool search) | Yes | Yes, `strict: true` |
| Gemini 4 / 3.x | Function calling | Not published | Yes | Yes, JSON Schema |
| Open models (vLLM) | Tool-call parsers | Context-limited | Model-dependent | Grammar (XGrammar) |

- **What to take from it**:
  - The three hosted providers all support parallel calls and a strict schema mode, so the same tool definition works across them with small changes of syntax.
  - "No cap" on the number of tools is not a licence to expose many: fewer than 20 is the advice, and tool search is the answer when you truly have thousands.
  - Open models served by a library such as vLLM need a parser for the tool-call text, and parallel calls depend on the model. Strictness comes from grammar-constrained decoding, not from the model alone.
- **Sources named**: OpenAI (2026), Anthropic (2026), Google (2026) and Dong et al. (2024).

## Parallel function calling

<Infographic src="/img/bits-conv/s4-slide12.png" alt="Parallel function calling: latency is about the slowest call, not the sum. Two columns: when parallel calling is used and when sequential calling is required." caption="Left: the three cases where calls are independent. Right: the cases that force an order." />

**Run independent tools at once: latency is about the slowest call, not the sum.** When the model needs several independent tools it can request them in one turn, and your application runs them concurrently. All major providers support this.

| When parallel calling is used | When sequential is required |
| --- | --- |
| Independent operations, such as fetching weather and a stock price at the same time | Dependent operations: tool 2 needs the output of tool 1 |
| Batch data retrieval, such as several database queries running concurrently | State-dependent actions: operations that must happen in order |
| Multi-source aggregation, such as a CRM and analytics together | Example: search the database, then send the results by email |

- **The test is simple**: does call B need any value that call A returns? If not, run them together.
- **The model decides what to request together, your code decides how to run it.** The model returns several calls in one reply. The application may run them one by one or with threads or async code. Only the application can make them concurrent.

```mermaid
flowchart TB
  Q["User question"] --> M["Model returns<br/>two tool calls"]
  M --> A["Tool 1<br/>check calendar"]
  M --> B["Tool 2<br/>get weather"]
  A --> W["Wait for all results"]
  B --> W
  W --> F["Model writes<br/>the final answer"]
```

**Figure: both calls start together, and the answer waits for the slower one.**

### Sequential versus parallel timing

<Infographic src="/img/bits-conv/s4-slide13.png" alt="Two flows for the query check my calendar and get the weather: sequential with the calendar call of 500 ms then weather of 800 ms for a total of about 1300 ms, and parallel with both together for about 800 ms, about 38 percent faster." caption="Compare the TOTAL boxes: 1,300 ms against 800 ms. The timings are illustrative." />

- **Sequential, about 1,300 ms in total**: call tool 1, check the calendar (500 ms), wait for the response, call tool 2, get the weather (800 ms).
- **Parallel, about 800 ms in total**: tool 1 (500 ms) and tool 2 (800 ms) start together, and the application waits for all responses.
- **The saving**: about 38 percent faster.
- **These timings are illustrative.** Parallel only works when the calls are independent, with no output-to-input dependency.

**Worked example by hand.**

1. Sequential time is the sum: $500 + 800 = 1\,300$ ms.
2. Parallel time is the maximum: $\max(500, 800) = 800$ ms.
3. Time saved: $1\,300 - 800 = 500$ ms.
4. Fraction saved:

$$
\frac{1300 - 800}{1300} = \frac{500}{1300} = 0.3846
$$

In words: you save the time of the shorter call, here 500 ms, which is 38.46 percent of the sequential total. If the two calls took the same time, parallel would halve the wait. If one call were far slower than the other, parallel would save almost nothing.

## Constrained generation libraries, revisited

<Infographic src="/img/bits-conv/s4-slide14.png" alt="Table of four constrained generation libraries: Instructor, Outlines, Guidance and LMQL, with approach, best use case and 2026 status." caption="Look at the 2026 status column last: three libraries are active, LMQL is mostly a research tool." />

These are alternative approaches, mainly for local or open-source models.

| Library | Approach | Best use case | 2026 status |
| --- | --- | --- | --- |
| Instructor | Pydantic wrapper for API calls with automatic validation and retry logic | OpenAI or Anthropic structured outputs with type safety | Production-ready |
| Outlines | Grammar-guided generation: formal grammars constrain token selection | Local models; vLLM and SGLang also offer built-in guided decoding | Active |
| Guidance | Template-based control with interleaved generation and logic | Templates mixing generation and control logic | Active (guidance-ai) |
| LMQL | A query language for LLMs with SQL-like syntax for constraints | Complex constraints, research applications | Research tool, little recent activity |

- **Sources named**: Pydantic (2026) and Instructor; Willard and Louf (2023) for Outlines; Guidance (2026); Beurer-Kellner et al. (2023) for LMQL; Dong et al. (2024).
- **Two different ideas hide in this table**:
  - A **validate-and-retry** wrapper (Instructor) checks the finished answer and asks again if it fails.
  - **Constrained decoding** (Outlines, Guidance) controls which tokens are possible while the model writes, so an invalid answer cannot be produced.

## Decision matrix: native or library

<Infographic src="/img/bits-conv/s4-slide15.png" alt="Decision matrix with six scenarios, the recommended approach and the reason for each." caption="Read each row as: if this is my situation, choose this approach, because this reason." />

| Scenario | Recommended approach | Reason |
| --- | --- | --- |
| Using OpenAI, Anthropic or Gemini APIs | Native function calling | Lowest latency, official support, strict mode |
| Large Pydantic-heavy codebase and type safety | Instructor library | Excellent developer experience, automatic validation, less boilerplate |
| Self-hosted open models (Qwen, Llama, gpt-oss) | Outlines | Guarantees valid output when native support is weak |
| Complex validation beyond basic schemas | Native plus Pydantic | Full control over the validation pipeline and custom business logic |
| Multi-agent orchestration systems | Native (with LangGraph) | Better state management, workflow control and agent coordination |
| Research or prototyping phase | Any approach | Flexibility matters more than optimisation in the early stages |

```mermaid
flowchart TD
  S["Start"] --> H{"Hosted API<br/>OpenAI, Anthropic, Gemini?"}
  H -->|yes| N["Native function calling<br/>add Pydantic for<br/>business rules"]
  H -->|no| L{"Self-hosted<br/>open model?"}
  L -->|yes| O["Outlines or built-in<br/>guided decoding"]
  L -->|no| P{"Pydantic-heavy<br/>codebase?"}
  P -->|yes| I["Instructor"]
  P -->|no| ANY["Any approach<br/>prototype first"]
```

**Figure: a simplified path through the matrix. Multi-agent systems stay on native calling with an orchestration framework.**

## Overhead trade-offs and the general principle

<Infographic src="/img/bits-conv/s4-slide16.png" alt="Three columns of overhead for native function calling, constrained generation on local models and the Instructor wrapper, with the general principle: start with native function calling." caption="Read the three columns, then the principle in the box at the bottom." />

- **Native function calling**: no extra calls and provider-optimised, with the lowest added latency and official support.
- **Constrained generation (local)**: per-token masking while decoding. The cost is small with modern engines (XGrammar) and needs self-hosting.
- **Instructor wrapper**: parsing cost is negligible, but each failed validation is another full LLM call.
- **General principle: start with native function calling. Add a library only for a specific need: local models, custom validation or developer experience.**
- **Overhead depends on the model, the schema and the workload**: benchmark before production. Sources named: Dong et al. (2024) and Pydantic (2026) with Instructor.

Code block 5 shows the cost of the retry design in numbers: each failed validation is one more model call and one more wait.

## LoanMitra, Act 6: two questions at once

Riya adds a second tool: a mock bank-rate service for LoanMitra's partner banks. She then asks two independent things in one message.

- **The new tool** is `get_home_loan_rates`. It takes no arguments and returns the annual floating rates of three fictional partner banks and an `as_of` field. The rates are illustrative, and a real application would call a live service here.

| Partner bank | Annual rate (percent) |
| --- | --- |
| Sahyadri Bank | 8.40 |
| Ganga Housing Finance | 8.75 |
| Deccan Co-op Bank | 8.95 |

- **The question**: "Two separate things: (1) show me today's partner-bank home-loan rates, and (2) my EMI for 40 lakh at 8.5% for 20 years, which is what my RM quoted."
- **The simulated latencies** mimic the earlier timing figure: 0.5 seconds for the rate service and 0.8 seconds for the EMI tool.
- **What the lab does**:
  - The model replies with two calls in one turn.
  - The application runs the two calls sequentially and then in parallel, with a thread pool, and prints both times.
  - The parallel time is about the slowest call, not the sum.
  - The results go back to the model, which writes one answer covering both parts.
- **If the model made only one call, that is a useful observation too.** Smaller models parallelise less reliably. Try the 4B model on a GPU.

> **Parallel works only when the calls are independent.** The next act breaks exactly this assumption.

Code block 3 runs this act with a scripted request of two calls, and code block 1 times the generic calendar and weather case.

## LoanMitra, Act 7: the question that breaks the pipeline

Riya's real question is not "what is the EMI at 8.5%?". It is this.

> "I take home 1,10,000 rupees a month. I need 40 lakh for 20 years. Which partner bank is cheapest, what would my EMI be there, and can I afford it?"

Banks typically cap the EMI at about 40 percent of take-home pay, the FOIR rule. Riya adds an affordability tool.

- **`check_affordability(emi, monthly_income)`** multiplies the income by the 0.40 ratio to get the limit, and returns whether the EMI is within it, the limit and the EMI as a percentage of income. Its docstring says "Call this AFTER you know the EMI" and gives an example EMI of 34712.93.
- **Its argument model** requires both numbers to be above 0.
- The question goes to the same one-round `tool_calling_once()` that worked in the previous chapter. Something goes wrong. Usually it is one of three things:
  - **(a)** After the rates arrive, the model asks for `calculate_emi`, but the pipeline has no loop, so it stops.
  - **(b)** The model guesses the missing numbers: an EMI or a verdict that no tool produced. That is a hallucination dressed up as an answer.
  - **(c)** In the first turn it calls `calculate_emi` with a made-up rate, before it knows which bank is cheapest.

**Why? The task is a dependency chain.** Each step needs the previous step's output.

```mermaid
flowchart LR
  R["get_home_loan_rates<br/>no arguments"] --> C["cheapest bank<br/>8.40 percent"]
  C --> E["calculate_emi<br/>4,000,000, 8.40, 20"]
  E --> EM["EMI"]
  EM --> A["check_affordability<br/>EMI, 110,000"]
  A --> V["verdict"]
```

**Figure: the chain from the lab. No arrow can be removed, so none of the steps can run in parallel.**

- **These calls cannot run in parallel.** Step 2 needs the result of step 1. This is the "dependent operations, so sequential" row of the parallel table.
- **We do not know in advance how many steps a question needs.** Sometimes it is one, sometimes four, and sometimes the path depends on an answer ("if not affordable, then...").
- **A fixed "call the model, run the tool, answer" pipeline cannot handle this.** LoanMitra needs to think, act, look at the result and think again, in a loop. That loop has a name: **ReAct**, the subject of the next chapter.

**Worked example by hand.**

1. Cheapest rate: the smallest of 8.40, 8.75 and 8.95 is 8.40 (Sahyadri Bank).
2. EMI at 8.40 percent for 240 months on 4,000,000: $r = 8.40 / 1200 = 0.007$, and the same formula as before gives 34,460.18.
3. Limit: $0.40 \times 110\,000 = 44\,000$.
4. Check: $34\,460.18 \le 44\,000$, so the EMI is affordable. It is 31.3 percent of income.
5. What a guess costs: if the model had used the quoted rate of 8.5 percent in the first turn, the EMI would read 34,712.93, wrong by 252.75 a month, which is 60,660.00 over 240 months.

In words: the EMI cannot be written down before the cheapest rate is known, so the question forces at least three tool rounds and one final answer.

## Code you can run

All blocks use Python 3.12 and Pydantic 2.14.4, run in a clean virtual environment on 21 November 2026. They need no model and no network. Where a model would choose the calls, the blocks hard-code the calls the lab shows the model returning, so only the application side is tested here. Timings depend on your machine by a few milliseconds.

### Block 1: parallel timing with a real thread pool

We run the 500 ms and 800 ms calls first one after the other, then together, three times each, and compare the best times with the arithmetic above.

```python
import time
from concurrent.futures import ThreadPoolExecutor


def check_calendar():
    time.sleep(0.5)
    return "2 meetings"


def get_weather():
    time.sleep(0.8)
    return "24 C, raining"


def timed(label, runner):
    start = time.perf_counter()
    results = runner()
    elapsed = (time.perf_counter() - start) * 1000
    print(f"{label:10} {elapsed:7.0f} ms  {results}")
    return elapsed


def sequential():
    return [check_calendar(), get_weather()]


def parallel():
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(check_calendar), pool.submit(get_weather)]
        return [f.result() for f in futures]


seq_runs, par_runs = [], []
for round_number in range(3):
    seq_runs.append(timed("sequential", sequential))
    par_runs.append(timed("parallel", parallel))

seq_best, par_best = min(seq_runs), min(par_runs)
print(f"best sequential {seq_best:.0f} ms, best parallel {par_best:.0f} ms")
print(f"faster by {(seq_best - par_best) / seq_best * 100:.1f} percent")
print(f"slide arithmetic: 500 + 800 = {500 + 800}, max = {max(500, 800)}, "
      f"saving = {(1300 - 800) / 1300 * 100:.2f} percent")

for workers in (1, 2):
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda f: f(), [check_calendar, get_weather]))
    print(f"{workers} worker(s): {(time.perf_counter() - start) * 1000:.0f} ms")
```

**Reading the output**

- Sequential runs print about 1,309 to 1,310 ms. Parallel runs print about 804 to 806 ms. The few extra milliseconds are thread start-up and the clock.
- The best times 1,309 and 804 give a saving of 38.6 percent, close to the slide arithmetic of 38.46 percent.
- The last loop is the lesson: with one worker the two calls queue up (about 1,306 ms), with two workers they overlap (about 805 ms). A thread pool of size 1 gives no speed-up, so the pool size matters.
- Both runners return the same results, in the same order.

**Line by line**

- `time.sleep` stands in for waiting on a network call. Threads suit this because the program is waiting, not computing.
- `pool.submit` starts the call and `f.result()` blocks until it is done, in the order of the list.
- `min` over three runs removes one-off scheduler delays.

### Block 2: Act 6 with the real registry and validation

This block runs the lab's two tools through an allow-list registry with Pydantic validation, sequentially and in parallel, using the lab's simulated latencies.

```python
import json
import time
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel, Field, ValidationError

BANK_RATES = {"Sahyadri Bank": 8.40, "Ganga Housing Finance": 8.75, "Deccan Co-op Bank": 8.95}
SIMULATED_LATENCY = {"get_home_loan_rates": 0.5, "calculate_emi": 0.8}


def get_home_loan_rates() -> dict:
    return {"rates_percent": BANK_RATES, "as_of": "today"}


def calculate_emi(principal: float, annual_rate: float, years: int) -> dict:
    r, n = annual_rate / 1200, years * 12
    emi = principal / n if r == 0 else principal * r * (1 + r) ** n / ((1 + r) ** n - 1)
    return {"emi": round(emi, 2), "total_payment": round(emi * n, 2), "currency": "INR"}


class NoArgs(BaseModel):
    pass


class EMIArgs(BaseModel):
    principal: float = Field(gt=0, le=100_000_000)
    annual_rate: float = Field(ge=0, lt=30)
    years: int = Field(ge=1, le=40)


TOOLS = {"get_home_loan_rates": (get_home_loan_rates, NoArgs), "calculate_emi": (calculate_emi, EMIArgs)}


def run_tool(name, arguments):
    if name not in TOOLS:
        return {"error": f"Unknown or unauthorised tool '{name}'"}
    func, schema = TOOLS[name]
    try:
        valid = schema(**arguments)
    except ValidationError as error:
        return {"error": f"Invalid arguments for {name}: {error.errors()[0]['msg']}"}
    time.sleep(SIMULATED_LATENCY.get(name, 0))
    return func(**valid.model_dump())


calls = [
    {"name": "get_home_loan_rates", "arguments": {}},
    {"name": "calculate_emi", "arguments": {"principal": 4000000, "annual_rate": 8.5, "years": 20}},
]
print("the model requested", len(calls), "tool calls in one turn:", [c["name"] for c in calls])

start = time.perf_counter()
seq_results = [run_tool(c["name"], c["arguments"]) for c in calls]
t_seq = time.perf_counter() - start

start = time.perf_counter()
with ThreadPoolExecutor() as pool:
    par_results = list(pool.map(lambda c: run_tool(c["name"], c["arguments"]), calls))
t_par = time.perf_counter() - start

print(f"sequential {t_seq * 1000:,.0f} ms | parallel {t_par * 1000:,.0f} ms")
print("same results either way:", seq_results == par_results)
print("order of results follows order of calls:", [list(r)[0] for r in par_results])
print(json.dumps(par_results[0]))
print(par_results[1])
```

**Reading the output**

- Two calls come from one turn: `get_home_loan_rates` and `calculate_emi`.
- Sequential 1,309 ms, parallel 806 ms. This is the first block's saving applied to LoanMitra's own tools.
- `same results either way: True`. Parallel changes the time, not the answer.
- `pool.map` returns results in the order of the calls, so each result can be matched to its call with `zip`.
- The rate dictionary holds the three bank rates and the EMI is 34,712.93.

**Line by line**

- `NoArgs` is an empty Pydantic model: a tool with no parameters still gets a schema, so a stray argument is rejected.
- `SIMULATED_LATENCY.get(name, 0)` makes only the tools in the dictionary slow.
- `lambda c: run_tool(...)` passes each whole call, not only its arguments, so the name travels with it.

### Block 3: the dependency chain and what a one-shot pipeline can do

We now compute the Act 7 chain step by step, then count what a two-call pipeline can run.

```python
BANK_RATES = {"Sahyadri Bank": 8.40, "Ganga Housing Finance": 8.75, "Deccan Co-op Bank": 8.95}
MAX_EMI_RATIO = 0.40


def calculate_emi(principal, annual_rate, years):
    r, n = annual_rate / 1200, years * 12
    return round(principal * r * (1 + r) ** n / ((1 + r) ** n - 1), 2)


def check_affordability(emi, monthly_income):
    limit = MAX_EMI_RATIO * monthly_income
    return {"affordable": emi <= limit, "emi_limit": round(limit, 2),
            "emi_to_income_pct": round(100 * emi / monthly_income, 1)}


income = 110_000
print("step 1: rates ->", BANK_RATES)
cheapest = min(BANK_RATES, key=BANK_RATES.get)
rate = BANK_RATES[cheapest]
print(f"step 2: cheapest = {cheapest} at {rate}%")
emi = calculate_emi(4_000_000, rate, 20)
print(f"step 3: EMI at {rate}% = {emi:,.2f}")
print("step 4:", check_affordability(emi, income))

guessed_rate = 8.5
guessed_emi = calculate_emi(4_000_000, guessed_rate, 20)
print(f"\none-shot guess: the model must write the rate before it sees any rate: {guessed_rate}%")
print(f"guessed EMI {guessed_emi:,.2f} against real {emi:,.2f}, wrong by {guessed_emi - emi:,.2f} a month")
print(f"over 240 months that is {240 * (guessed_emi - emi):,.2f}")

first_turn = ["get_home_loan_rates"]
needed = ["get_home_loan_rates", "calculate_emi", "check_affordability"]
print("\ncalls a one-shot pipeline can run from the first turn:", first_turn)
print("calls the question needs:", needed)
print("calls with no way to run:", [name for name in needed if name not in first_turn])
print("model calls the chain needs:", len(needed) + 1, "(three tool requests and the final answer)")
print("model calls a one-shot pipeline makes: 2")
```

**Reading the output**

- Cheapest bank: Sahyadri Bank at 8.4 percent. EMI 34,460.18. Limit 44,000.0. EMI to income 31.3 percent. Affordable is `True`.
- With the guessed rate of 8.5 percent the EMI is 34,712.93, which is 252.75 too high each month and 60,660.00 over 240 months. A wrong rate does not break the program. It produces a confident wrong number.
- From the first turn a one-shot pipeline can run only `get_home_loan_rates`. The other two calls have no way to run, because their inputs are not known yet.
- The chain needs 4 model calls (three tool requests and the final answer) and a one-shot pipeline makes 2.

**Line by line**

- `min(BANK_RATES, key=BANK_RATES.get)` returns the bank name with the smallest rate.
- `emi <= limit` is the whole business rule. The tool also returns the limit so the model can explain the verdict.
- `first_turn` is hard-coded because no tool result exists before the first model call.

### Block 4: a tool definition checker for the course rules

We turn the DOs and DON'Ts into a small checker and run it on a good and a bad definition. It is a teaching aid, not a replacement for judgement.

```python
import re

VAGUE = {"do_thing", "process_data", "run", "handle", "tool", "calc"}


def intern_test(card, tools_exposed=1):
    fn = card["function"]
    params = fn["parameters"]
    problems = []
    if fn["name"] in VAGUE or not re.search(r"_", fn["name"]):
        problems.append("name is vague, use verb_object such as search_customer_by_email")
    if len(fn.get("description", "").split()) < 8:
        problems.append("description is too short to say when to use the tool")
    for name, prop in params["properties"].items():
        if "description" not in prop:
            problems.append(f"parameter {name}: no description")
        elif not re.search(r"e\.g\.|for example|such as", prop["description"]):
            problems.append(f"parameter {name}: no example value")
        if prop["type"] == "string" and name in ("status", "unit", "currency") and "enum" not in prop:
            problems.append(f"parameter {name}: free text where values are fixed, use enum")
        if prop["type"] in ("number", "integer") and "minimum" not in prop and "maximum" not in prop:
            problems.append(f"parameter {name}: no range")
    if not params.get("required"):
        problems.append("no required fields marked")
    if tools_exposed >= 20:
        problems.append("20 or more tools exposed, advice is fewer than 20")
    return problems


good = {"function": {
    "name": "search_customer_by_email",
    "description": "Find one customer record by exact email address. Use when the user gives an email.",
    "parameters": {"type": "object", "required": ["email", "status"], "properties": {
        "email": {"type": "string", "description": "Full address, e.g. riya@example.com"},
        "status": {"type": "string", "enum": ["pending", "approved"], "description": "Filter, e.g. pending"},
    }}}}
bad = {"function": {
    "name": "do_thing", "description": "Does stuff",
    "parameters": {"type": "object", "properties": {
        "status": {"type": "string"}, "amount": {"type": "number", "description": "the amount"}}}}}

for label, card in (("good", good), ("bad", bad)):
    found = intern_test(card)
    print(f"{label}: {len(found)} problem(s)")
    for item in found:
        print("  -", item)
print("good card with 25 tools exposed:", intern_test(good, tools_exposed=25))
```

**Reading the output**

- The good definition (`search_customer_by_email`) has 0 problems.
- The bad one (`do_thing`, "Does stuff") has 7: a vague name, a short description, a parameter without a description, free text where an enum belongs, a described parameter with no example and no range, and no required fields.
- Exposing 25 tools makes even the good card trigger one problem: "20 or more tools exposed". The advice is fewer than 20.
- A passing check does not prove the intern test: a human or a model still has to read the schema.

**Line by line**

- `re.search(r"e\.g\.|for example|such as", ...)` looks for an example in the description.
- The enum rule only triggers on parameter names `status`, `unit` and `currency`, a deliberate limit of a small checker.
- Numeric parameters with neither `minimum` nor `maximum` are flagged because the DO list asks for ranges.

### Block 5: the price of validate-and-retry

This block models the retry design of a validation wrapper with a scripted model that fails twice and then succeeds. Each reply costs one call of 1.2 seconds, an assumed figure, not a measurement.

```python
import json

from pydantic import BaseModel, Field, ValidationError


class Ticket(BaseModel):
    priority: int = Field(ge=1, le=3)
    team: str


class CountingModel:
    def __init__(self, replies, seconds_per_call):
        self.replies = list(replies)
        self.calls = 0
        self.seconds_per_call = seconds_per_call

    def __call__(self, prompt):
        self.calls += 1
        return self.replies.pop(0)


def extract_with_retry(model, prompt, max_attempts=3):
    for attempt in range(1, max_attempts + 1):
        raw = model(prompt)
        try:
            return Ticket.model_validate_json(raw), attempt
        except ValidationError as error:
            prompt = f"{prompt}\nPrevious reply was invalid: {error.errors()[0]['msg']}"
    raise RuntimeError("gave up")


replies = ['{"priority": 7, "team": "billing"}', '{"priority": "high", "team": "billing"}',
           '{"priority": 2, "team": "billing"}']
for label, queue in (("first reply valid", replies[2:]), ("two failures first", replies)):
    model = CountingModel(queue, seconds_per_call=1.2)
    ticket, attempts = extract_with_retry(model, "Classify: card declined twice")
    print(f"{label:20} model calls {model.calls}, wall time {model.calls * model.seconds_per_call:.1f} s, "
          f"result {ticket.model_dump()}")

one = 1.2
print(f"two failures multiply the calls and the time by {3 * one / one:.0f}")
```

**Reading the output**

- With a valid first reply the wrapper makes 1 model call and takes 1.2 s.
- When the first two replies are invalid (priority 7 is out of range, "high" is not an integer), it makes 3 calls and takes 3.6 s. The result is the same ticket.
- Two failures multiply the calls and the wait by 3. This is why the course says each failed validation is another full LLM call, and why constrained decoding, which prevents the bad reply, can be cheaper when failures are common.
- The 1.2 s per call is an assumption chosen for round numbers. Real latency depends on the model and prompt, which the course tells you to benchmark.

**Line by line**

- `Field(ge=1, le=3)` limits the priority to 1, 2 or 3, so 7 fails by value and "high" fails by type.
- The retry appends the validation message to the prompt, the usual way to give the model a chance to repair its answer.
- `max_attempts=3` is the cap that stops a retry loop from running forever.

## Common mistakes

1. **Writing the tool description for people, not for the model.** A description such as "EMI calculator" feels complete to its author. The model needs when to use it, the formats of the inputs and an example of each. Apply the intern test.
2. **Exposing every function you have.** More tools feel more capable. They compete for the model's attention and the context. Fewer than 20 is the advice; group or search when you have more.
3. **Running independent calls one by one.** The model returned two calls, so the loop over them feels natural. The sum of the times is paid for no reason. Run independent calls in parallel, and keep results in call order.
4. **Parallelising dependent calls.** Speed feels good until call 2 needs call 1. When one call needs another's output, run sequentially, or let the model decide in a loop.
5. **Adding a library first.** Instructor or Outlines feel more robust than the API's own feature. Start native and add a library for local models, custom validation or developer experience, because every failed validation costs another model call.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Give three DOs for a tool definition and the failure each prevents.</summary>

Use a descriptive name, so the model can tell when the tool fits. Add parameter descriptions with examples, so it does not guess formats. Use an enum for fixed values, so it cannot invent one. Other valid answers: mark required fields so it does not omit them, and add numeric ranges so a wild value is rejected.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is the intern test?</summary>

Could a person call the tool correctly from its schema alone, without asking questions? If a new intern would need to ask what a parameter means or what format it takes, the model will guess, and the description needs more detail.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Calendar takes 500 ms, weather 800 ms and a stock quote 300 ms, all independent. What are the sequential and parallel totals and the saving?</summary>

Sequential is $500 + 800 + 300 = 1\,600$ ms. Parallel is $\max = 800$ ms. The saving is $800 / 1600 = 50$ percent. The slowest call sets the parallel time, so adding a faster independent call costs nothing.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Which of these pairs can run in parallel: (a) search a database and email the results, (b) fetch the weather and fetch a stock price, (c) get the cheapest rate and compute the EMI at that rate?</summary>

Only (b). In (a) the email needs the search results, and in (c) the EMI needs the cheapest rate, so both are dependent and must be sequential. In (b) neither call needs the other's output.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> You use a hosted API and a Pydantic-heavy codebase. Native calling or Instructor?</summary>

The decision matrix gives native function calling for hosted APIs (lowest latency, official support, strict mode), and Instructor for a large Pydantic-heavy codebase that wants type safety with less boilerplate. The general principle breaks the tie: start native, and add Instructor if the Pydantic wiring is costing you real developer time. Pydantic can still validate business rules after a native call.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> A validation wrapper fails 30 percent of the time and each call takes 1.2 s. What is the expected number of calls with unlimited retries?</summary>

Each attempt succeeds with probability 0.7, so the expected number of calls is $1 / 0.7 = 1.43$ and the expected wait is about 1.7 s. This assumes failures are independent, which is optimistic: a prompt that fails once often fails again. The block with two scripted failures took 3 calls, 3.6 s.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Why can the question "cheapest bank, EMI there, can I afford it" not be answered by asking the model for all three calls in the first turn?</summary>

The second call needs the rate returned by the first, and the third needs the EMI returned by the second. In the first turn none of these values exists, so the model has to invent them, which is failure (b) or (c). A loop fixes it: each call is chosen after the previous result is seen.

</details>

## Go deeper

The course material names these sources for this part. They were not opened again for these notes, so check the details in the originals.

- Anthropic (2026), tool-use documentation, including parallel tool use.
- OpenAI (2026), function-calling guide.
- Google (2026), Gemini API function-calling guide.
- Dong et al. (2024), on constrained decoding for structured generation.
- Willard and Louf (2023), efficient guided generation for large language models (Outlines).
- Beurer-Kellner et al. (2023), prompting is programming: a query language for large language models (LMQL).
- Pydantic (2026) and Instructor documentation; Guidance (2026).

## Check yourself

- I can review a tool definition against the five DOs and five DON'Ts and apply the intern test.
- I can say which provider features are claims to verify rather than facts.
- I can say when tool calls can run in parallel and when they must be sequential.
- I can compute the time saved by parallel calls and say why it depends on the slowest call.
- I can choose between native function calling, Instructor and Outlines for a given scenario.
- I can explain with the LoanMitra chain why a one-shot pipeline fails on dependent steps.

## Where to go next

- Previous chapter: [Structured output and function calling](/docs/bits/conversational-ai/session-6/structured-output-and-function-calling).
- Next chapter: [ReAct agents](/docs/bits/conversational-ai/session-6/react-agents), the loop that handles the dependency chain.
- Related: [Serving, cost and reliability](/docs/bits/conversational-ai/session-5/serving-cost-and-reliability), for latency and the cost of each extra model call.
