---
id: bits-conv-s4-context-orchestration
title: "Context, memory and orchestration"
sidebar_label: "3 · Context, memory, orchestration"
sidebar_position: 3
slug: /bits/conversational-ai/session-4/context-memory-orchestration
description: "How a context window is split into a token budget, three ways to carry conversation history, the layers of a reference architecture, and the choice between workflow, router and agent loop."
tags: [bits, conversational-ai, context, memory, orchestration]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Every turn, the system fills a fixed token budget with the right pieces, decides how much history to carry, and hands the turn to the simplest orchestration pattern that does the job.

:::note Source and status
This chapter follows class meeting 4 (21 November 2026) and the Lecture 3 slides, from the question about output tokens to the lecture map that closes Part A. The pictures are the slides' own. The three code demos, the practice questions and the notes marked "Added for this site" are not from the class. The demos were run with numpy 2.5.5. The slide's eight-step request lifecycle was not presented in this part of the class, so it is not covered here. Anthropic's article on workflow patterns, which the slides cite, was not opened for these notes.
:::

:::tip Before you start
- You should know what a context window is: see [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows).
- You should know why the application, not the model, keeps conversation state: see [Architecture and conversation state](/docs/bits/conversational-ai/session-4/architecture-and-conversation-state) and [State and the turn loop](/docs/bits/conversational-ai/session-4/state-and-the-turn-loop).
- Reading time about 25 minutes, plus 5 minutes to run the three demos.
- After this chapter you can split a window into a token budget, compare buffer, window and summary memory by tokens sent per turn, name the layers of the reference architecture, and choose between a workflow, a router and an agent loop.
:::

## In 30 seconds

A context window is like a suitcase with a weight limit. The passport (system prompt) must go in. The books (old turns) can be trimmed. You also leave room to bring souvenirs home (the model's reply). Each turn, the system packs the suitcase again.

Long chats do not fit forever, so there are three ways to carry history: send all of it, send only the last few turns, or send a short running summary. Around that sits a stack of layers, and one of them, the orchestrator, decides what happens next. Usually a fixed workflow is enough. An agent is the expensive exception.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Token budget | How the context window is divided between the parts of a prompt | 300 of 1,000 tokens for retrieved knowledge |
| Conversation buffer | The whole history goes into every prompt | Turn 12 sends turns 1 to 12 |
| Windowed buffer | Only the last $k$ turns go in (first in, first out) | $k = 4$ drops turn 1 at turn 5 |
| Conversation summary | A second model keeps a short running summary of the history | 500 tokens of history shrink to 50 |
| Conversation manager | The layer that loads and saves state and assembles context each turn | Builds the prompt from state |
| Orchestrator | The layer that decides the next step | A workflow, a router or an agent loop |
| Workflow | Fixed steps with fixed input and output, no agentic behaviour | Classify, then fill a template |
| Router | Assigns each task to the model (or path) that suits it | Billing question to the billing path |
| Agent loop | The LLM chooses the next action, again and again | Plan, call a tool, observe, repeat |

## Why output tokens usually cost more than input tokens

**Question.** In the token counts of the example turn, the output (58 tokens) is smaller than the input. Should output not be bigger than input?

No, not necessarily. The numbers in that example are toy numbers. A user can send a long paragraph and get a one-word answer. Input and output sizes depend on the application and on the interaction.

The 58 is small for a reason. The user's preferences in that example said "answer style: concise". If you tell a model you want a concise answer, it writes fewer tokens. Output tokens are costlier than input tokens, so a concise-answer preference lowers the bill. If 58 looks too small, put 580. The point of the example is the shape, not the number.

Demo 3 below prints a toy bill for both sizes.

## Context assembly: the token budget

A context window may be 2 million tokens, 1 million or 10,000. Whatever the size, users see only what they type and what the chat replies. Behind the screen, several parts are set up and packed into the window each turn.

<Infographic src="/img/bits-conv/s4-context-token-budget.png" alt="Bar chart of the token budget: system prompt and policies 10 percent, task state and summary 10 percent, retrieved knowledge 30 percent, recent turns 30 percent, user message 5 percent, reserved for output 15 percent" caption="Look at the two long bars: retrieved knowledge and recent turns take 30 percent each, while the user's own message takes only 5 percent." />

- The system prompt takes about 10% of the window.
- Task state and summary take about 10%.
- Retrieved knowledge takes about 30%.
- Recent turns take about 30%.
- The user message takes about 5%.
- 15% is reserved for the output.
- Every token sent costs money and adds latency.
- So decide what is mandatory, what should be trimmed, and what is fetched on demand. Then the context holds the most useful information.

This is a high-level view. The percentages are an illustrative split, so they change from system to system. Tune them on your own evaluation set.

### Worked example: a 1,000-token window

Take a context window of 1,000 tokens.

1. System prompt: 10% of 1,000 is 100 tokens.
2. Task state and summary: 10% is 100 tokens.
3. Retrieved knowledge: 30% is 300 tokens.
4. Recent turns: 30% is 300 tokens.
5. User message: 5% is 50 tokens. This slot holds the user's query.
6. Reserved for output: 15% is 150 tokens.
7. Check: $100 + 100 + 300 + 300 + 50 + 150 = 1{,}000$.

In words: the window is a budget, and the reply needs its own share before you start packing the input.

:::note Correction
The retrieved-knowledge slot is 300 tokens (30% of 1,000), not 30 tokens.
:::

## Memory types and strategies

A window of 1,000 tokens is small. To keep a good conversation inside it, there are three memory strategies.

### Conversation buffer

The whole history goes into every prompt. Nothing is lost, but the prompt grows to the token limit. You keep adding, and the model's window fills. Then the product tells you the conversation is closed and asks you to start a new session. Most people have met this.

**Question.** Does this still happen? In recent products one conversation can hold a lot.

It was a frequent problem in older versions. Today good summarisation algorithms and filtering algorithms work behind the screen, and that is why a chat can run for a long time. Context windows are also growing in every model.

### Windowed conversation buffer

The windowed buffer cuts the history. In the example, turn 1 is cut, and turns 2 and 3 stay. This is a filtering technique: only the last $k$ turns are sent. A fact given in turn 1 is gone by turn 4. If a new question depends on turn 1, the model cannot answer it.

### Conversation summary

Because of that loss, there is a third strategy: a summariser. All previous turns are summarised. Suppose the previous turns used 500 tokens. They are summarised into about 50 tokens, and that short history is what goes in the prompt.

Memory is discussed in detail in a later lecture (Lecture 5 of the course), so only the outline is given here. The detail is taught in session 6: [Short-term memory and long-term memory](/docs/bits/conversational-ai/session-6/memory-types) and [Context engineering, personalisation and privacy](/docs/bits/conversational-ai/session-6/context-engineering).

:::note Lecture numbers
"L4", "L5" and so on in this chapter are the course's own lecture numbers. They are not the same as the class meeting numbers used on this site.
:::

### Tokens sent per turn

<Infographic src="/img/bits-conv/s4-memory-strategies-tokens.png" alt="Line chart of history tokens in the prompt for turns 1 to 12: full buffer rises to 1800, window of last 4 turns flattens at 600, rolling summary flattens near 400, with a pros and cons table for the three memory types" caption="Follow the red line first: it climbs every turn, while the yellow and blue lines go flat." />

The chart plots history tokens in the prompt against the turn number, for 150 tokens per turn.

- The red line is the full buffer. It consumes the window very quickly: as the turns grow, the prompt tokens grow with them.
- The yellow line is the window. It deletes the oldest turns, first in, first out. All the first conversations are removed, so the line stops growing.
- The blue line is the rolling summary. You summarise and remove tokens, so the context holds for many turns. In the chart's 12 turns the summary line stays flat while the full buffer reaches the top.

| Memory type | Pros | Cons |
| --- | --- | --- |
| Conversation buffer | Simplest. No loss inside the context window. | More tokens and slower. Needs a large context. |
| Windowed buffer | Small prompts. No loss over the last k turns. | Only the last k turns. No compression. |
| Conversation summary | Whole history in few tokens. Long chats work. | Extra LLM call per turn. Depends on summary quality. |

In short: the buffer is the simplest and loses nothing inside the window. The windowed buffer gives smaller prompts. The summary holds the whole history in few tokens, which is very good for long chats.

:::tip
Keep key facts as structured state, so a summary cannot drop them.
:::

## Reference architecture: layers

<Infographic src="/img/bits-conv/s4-architecture-layers.png" alt="Seven stacked layers from channels at the top to state and memory stores at the bottom, with a cross-cutting column listing guardrails, observability and evaluation, and security and governance" caption="Read from top to bottom: a user message enters at the channels and the state and memory stores sit at the bottom." />

This is the reference architecture for an AI system, from the top.

- **Channels.** The front interface: a web page, a mobile app, WhatsApp or voice.
- **API gateway.** Authentication, rate limits, the session ID and streaming.
- **Conversation manager.** A must. It loads and saves the dialogue history, the task, the personalisation and the metadata, and assembles the context each turn.
- **Orchestrator.** Who divides the work among all these parts? The orchestrator. It can be a workflow, a router or an agent loop, and it decides the next step.
- **LLM layer.** Which LLM answers, with its prompts and structured outputs.
- **Tools and retrieval.** APIs, databases and retrieval. These are covered in later lectures (L4, L6 to L8).
- **State and memory stores.** State is nothing but memory: session cache, database, vector store. It is covered in a later lecture (L5): see [Short-term memory and long-term memory](/docs/bits/conversational-ai/session-6/memory-types).
- **Cross-cutting concerns** touch every layer: guardrails (L12), observability and evaluation (L11, L13), and security and governance (L15 to L16).

This repeats the content of the earlier chapters, now placed in one stack. Each layer has one job, so you can swap a channel, a model or a store without rewriting the others.

## Orchestration: workflow, router or agent loop

<Infographic src="/img/bits-conv/s4-orchestration-table.png" alt="Table comparing workflow, router and agent loop by how each works, what it is best for, and what to watch out for" caption="Read the last column first: each pattern's risk tells you when not to use it." />

Whenever you build an AI system with an LLM, the architectural pattern is either a workflow or an agent. The workflow-versus-agent distinction is set out in Anthropic's website material, which also explains what a workflow, a router and an agent each are. You should know the difference.

:::note Correction
The word "workflow" is older than that material. What the Anthropic article contributes is the way of contrasting fixed-path workflows with agents that choose their own path.
:::

- **Workflow.** Use it when the purpose has a very clear goal and the system is deterministic: fixed input, fixed output, a fixed number of steps. There is no agent and no agentic mechanism. A workflow fits regulated, form-like tasks. It is rigid when requests vary. The LLM fills slots or drafts text.
- **Router.** Suppose you have many tasks. A router is like a project manager: it knows which task can be given to which LLM. It picks the flow or the model. It suits many request types behind one entry point. Watch for misrouting, and keep a fallback.
- **Agent loop.** Use it when the solution is open: the LLM chooses the next action repeatedly, and you do not know in advance which path it must search. It suits open-ended, multi-step problems. Cost and latency vary, and it is harder to test. Agent loops are covered in lectures 9 and 10.

People think every system needs an agent. Absolutely not. Decide carefully and strategically whether you need an agentic AI system or simply a workflow. When the solution is closed, and you know that this input gives this answer (a deterministic system), build a workflow with an LLM.

**The key takeaway.** For every application you build with an LLM, there is no need to build an agent. If you reach for an agent for every task, you pay in latency and in token consumption, which is an economics problem. If the task is simple, build a workflow with an LLM.

Rule: start with the simplest pattern that meets the requirement, and add autonomy only where the task varies.

Demo 3 below counts the calls and tokens for a workflow and for an agent loop on the same toy question.

### Common workflow patterns (named only)

<Infographic src="/img/bits-conv/s4-workflow-patterns.png" alt="Six cards naming the common LLM workflow patterns: prompt chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer, agent loop" caption="These six names are all you need for now; each gets its own chapter later." />

Some common workflow patterns follow Anthropic's names: prompt chaining, routing, parallelisation, orchestrator-workers, evaluator-optimiser and agent loop. Only the names are given here. Each pattern has its own definition and architecture, and they are studied later, not now.

| Pattern | One-line meaning |
| --- | --- |
| Prompt chaining | The output of one call feeds the next |
| Routing | Classify the request and send it to a specialised path |
| Parallelisation | Run independent calls at once, then merge |
| Orchestrator-workers | A lead LLM splits the task and delegates |
| Evaluator-optimiser | One call drafts, another critiques, and the loop repeats |
| Agent loop | The LLM plans, acts with tools, observes and repeats |

## Questions on the architecture

**Question.** The workflow, router and agent split looks like the L1, L2 and L3 levels from the first lecture (plain LLM, then agent). Is it the same thing?

The two ideas sit close together, but they answer different questions. The first lecture's levels describe how capable a system is. The workflow, router and agent split describes how the orchestrator decides the next step. A system at any level still needs an orchestrator pattern. The detailed discussion of this split belongs to the lectures on planning and orchestration.

:::note Added for this site
The distinction between capability levels and orchestration patterns is this site's own reading, so check it against the first chapters of session 1.
:::

**Question.** An LLM can act as an orchestrator and a planner. If it produces a plan, is that plan task state? What belongs in task state?

If the LLM is the decision maker for a task whose steps are not known in advance, the plan it produces is stored as task state, in the 10% bucket for "task state and summary". Do not confuse this with a workflow, where the steps are fixed.

**Question.** Is one LLM enough, or do you need several?

Both are possible. Take a chatbot built on a single LLM. Intent classification and entity recognition are done by that LLM, and the results are stored in memory. That is an added component of the system, and you must set it up. With several LLMs, an orchestrator sits above LLM 1, LLM 2 and LLM 3. Which LLM does which job is your design choice. One of them will do the intent classification and entity recognition, and the results are stored in the same way.

**Question.** How does the router decide? Is it rule based? Which agent gets a request, given each has its own tools and resources?

That is also a design choice. It is a full session's worth of material, so it is covered in detail later. Planning and orchestration for workflows and agentic systems are in Lecture 10.

## Where this chapter's topics are taught

Part A has been a fundamental overview. Wherever a topic was deferred, a later lecture takes it:

- Tools and function calling, for example fetching a calendar to check the date of a mid-semester exam registration: a later class covers it, in [Function calling and JSON schema](/docs/bits/conversational-ai/session-5/function-calling) and [ReAct and production agents](/docs/bits/conversational-ai/session-5/react-agents).
- Memory (state) in Lecture 5: [Short-term memory and long-term memory](/docs/bits/conversational-ai/session-6/memory-types).
- Vector databases, the long-term memory, in Lecture 6.
- Planning and orchestration in Lectures 9 and 10.

The router question has a detailed treatment waiting in those lectures.

## Code you can run

All three demos use only numpy or the standard library, are deterministic and need no model. They are offline stand-ins for the numbers above.

### Demo 1: a token-budget packer

We build the 1,000-token budget from the worked example, then trim an over-long prompt in a fixed order, keeping the system prompt and the user message whole.

```python
WINDOW = 1000
SHARES = [
    ("System prompt and policies", 10),
    ("Task state and summary", 10),
    ("Retrieved knowledge", 30),
    ("Recent turns", 30),
    ("User message", 5),
    ("Reserved for output", 15),
]
print("shares add up to", sum(p for _, p in SHARES), "percent")
budget = {name: WINDOW * pct // 100 for name, pct in SHARES}
for name, tokens in budget.items():
    print(f"{name:28s} {tokens:4d}")

wanted = {
    "System prompt and policies": 90,
    "Task state and summary": 130,
    "Retrieved knowledge": 410,
    "Recent turns": 330,
    "User message": 40,
}
room = WINDOW - budget["Reserved for output"]
print("\nwanted", sum(wanted.values()), "room for input", room)

used = dict(wanted)
for name in ["Retrieved knowledge", "Recent turns", "Task state and summary"]:
    over = sum(used.values()) - room
    if over <= 0:
        break
    floor = min(used[name], budget[name])
    cut = min(over, used[name] - floor)
    used[name] -= cut
    print(f"trim {name}: -{cut}")

print("\nsent")
for name, tokens in used.items():
    print(f"{name:28s} {tokens:4d}")
total = sum(used.values()) + budget["Reserved for output"]
print("input", sum(used.values()), "+ output reserve", budget["Reserved for output"], "=", total, "of", WINDOW)
```

**Reading the output**

- The shares add up to 100 percent and give 100, 100, 300, 300, 50 and 150 tokens, the hand numbers above.
- The wanted prompt is 1,000 tokens, but only 850 fit once 150 are reserved for the output. So 150 tokens must go.
- The packer cuts 110 from retrieved knowledge (410 to 300), then 30 from recent turns (330 to 300), then 10 from task state (130 to 120). The system prompt (90) and user message (40) are untouched.
- The total is exactly 1,000: 850 of input plus 150 reserved. A wrong value would be a total above 1,000, because the reply would then be cut off.

**Line by line**

- `WINDOW * pct // 100` uses integer division, so each share is a whole number of tokens.
- The list in the `for name in [...]` line is the "what is trimmed first" decision, written down as data.
- `floor = min(used[name], budget[name])` stops a part being trimmed below its own budget share, so saving tokens in one part does not wipe out another.

### Demo 2: tokens sent per turn for each memory strategy

We rebuild the 12-turn chart: 150 tokens per turn, a window of the last 4 turns, and a summary that levels off near 400 tokens (the 400 is read off the chart, so it is approximate).

```python
TOKENS_PER_TURN = 150
K = 4
SUMMARY_TOKENS = 400
TURNS = 12

def full_buffer(t):
    return TOKENS_PER_TURN * t

def windowed(t):
    return TOKENS_PER_TURN * min(t, K)

def summary(t):
    return TOKENS_PER_TURN if t == 1 else SUMMARY_TOKENS

print("turn  full  window  summary")
for t in range(1, TURNS + 1):
    print(f"{t:4d} {full_buffer(t):5d} {windowed(t):7d} {summary(t):8d}")

for name, fn in [("full buffer", full_buffer), ("window", windowed), ("summary", summary)]:
    print(f"{name:12s} total history tokens over {TURNS} turns:", sum(fn(t) for t in range(1, TURNS + 1)))

turns = ["my order number is 4471"] + [f"small talk {i}" for i in range(2, TURNS + 1)]

def seen_by_model(strategy, t, k=3):
    if strategy == "buffer":
        return turns[:t]
    return turns[max(0, t - k):t]

for strategy in ["buffer", "window"]:
    for t in (3, 4):
        found = any("4471" in x for x in seen_by_model(strategy, t))
        print(f"{strategy:6s} at turn {t}: order number still visible = {found}")
```

**Reading the output**

- The full buffer grows by 150 each turn and reaches 1,800 at turn 12. The window stops at 600 from turn 4. The summary sits at 400 from turn 2.
- Over 12 turns the three strategies send 11,700, 6,300 and 4,550 history tokens in total.
- The last four lines show the cost of forgetting. With a window of 3, the order number from turn 1 is visible at turn 3 and gone at turn 4. The full buffer still has it.
- A wrong value would be a window total that keeps growing after turn 4.

**Line by line**

- `SUMMARY_TOKENS = 400` is a reading from the chart, not a measurement. A real summary's size depends on the summariser.
- `turns[max(0, t - k):t]` is the first-in, first-out rule: it keeps only the last `k` turns up to turn `t`.
- This demo counts history tokens only. A summary strategy also makes one extra model call per turn, which a token count does not show.

### Demo 3: output tokens, and a workflow against an agent loop

We price a toy turn at two output sizes, then count the calls and tokens a two-step workflow and a five-step agent loop need for one question. The prices (\$3 per million input tokens, \$15 per million output tokens) are toy numbers chosen so that output costs five times as much per token.

```python
PRICE_IN, PRICE_OUT = 3.0, 15.0

def cost(tokens_in, tokens_out):
    return (tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1_000_000

long_answer = cost(200, 580)
short_answer = cost(200, 58)
print(f"200 in, 580 out: ${long_answer:.5f}")
print(f"200 in,  58 out: ${short_answer:.5f}")
print("output share of the long bill:", round(580 * PRICE_OUT / (200 * PRICE_IN + 580 * PRICE_OUT), 3))

def workflow():
    return [("classify", 150, 10), ("fill answer template", 300, 80)]

def agent(steps=5):
    calls = []
    context = 300
    for i in range(steps):
        calls.append((f"think and act, step {i + 1}", context, 120))
        context += 120 + 150
    return calls

costs = {}
for name, plan in [("workflow", workflow()), ("agent loop", agent())]:
    t_in = sum(c[1] for c in plan)
    t_out = sum(c[2] for c in plan)
    costs[name] = cost(t_in, t_out)
    print(f"{name:10s} calls={len(plan)} input={t_in:5d} output={t_out:4d} cost=${costs[name]:.5f}")
print("agent loop costs", round(costs["agent loop"] / costs["workflow"], 1), "times the workflow")
```

**Reading the output**

- The same 200-token question costs \$0.00930 with a 580-token answer and \$0.00147 with a 58-token answer. In the long bill, output tokens are 93.5% of the cost although the input is 200 tokens. This is why a "concise" preference lowers cost.
- The workflow makes 2 calls with 450 input and 90 output tokens, at \$0.00270.
- The agent loop makes 5 calls, and each call re-sends the growing context: 4,200 input and 600 output tokens, at \$0.02160. That is 8.0 times the workflow.
- These are toy numbers. They show the shape of the cost, not the price of any real model. A wrong value would be an agent bill below the workflow's, which would mean the context is not being re-sent.

**Line by line**

- `context += 120 + 150` grows the context by the model's last output (120) plus an assumed 150 tokens of tool result, so every later call carries the earlier ones.
- The `workflow()` steps are fixed in advance. The agent's number of steps is a parameter, because in a real agent loop the model decides when to stop.

## Common mistakes

- **Giving every part an equal share.** It feels fair. Retrieved text and recent turns usually need the most room, and the output needs a reserve. Tune the shares on your own evaluation set.
- **Forgetting the output reserve.** The prompt fits, then the reply is cut off. Subtract the reserve before packing.
- **Sending the whole history forever.** It is the simplest and loses nothing, until cost and latency grow every turn. Use a window or a summary, and keep key facts as structured state.
- **Trusting a summary to keep every detail.** A summary compresses, so a name or number can drop out. Store key facts separately.
- **Building an agent for every task.** Autonomy feels modern, but it adds latency and token cost, and it is harder to test. Start with a workflow, add a router when requests vary, and use an agent loop only for open-ended tasks.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> A context window is 1,000 tokens. How many tokens go to recent turns, and how many are reserved for output?</summary>

Recent turns take 30%, which is 300 tokens. The output reserve is 15%, which is 150 tokens.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is lost by a windowed buffer with $k = 3$ at turn 4?</summary>

Turn 1. Only turns 2, 3 and 4 are sent, so a fact given in turn 1 is gone.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> With 150 tokens per turn, how many history tokens do a full buffer and a window of the last 4 turns send at turn 10?</summary>

The full buffer sends $10 \times 150 = 1{,}500$. The window sends $4 \times 150 = 600$. The printed table shows the same values.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Previous turns used 500 tokens and are summarised into 50. Does the summary strategy always use fewer model calls than the buffer?</summary>

No. The prompt shrinks by 450 tokens, but a second model call is needed to write the summary, so a summary strategy makes two calls per turn where the buffer makes one. The saving is in prompt size, not in call count.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A clerk's tool must always ask for a name, then an amount, then a confirmation. Which orchestration pattern fits, and why not an agent?</summary>

A workflow. The steps and the input and output are fixed, so there is nothing for an agent to decide. An agent would add latency and token cost, and make the behaviour harder to test.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> A chatbot sends 200 tokens in and gets 580 out. Prices are \$3 and \$15 per million for input and output. What fraction of the bill is output, and what does a concise reply of 58 tokens save?</summary>

Input costs 200 tokens at \$3 per million, which is \$0.0006. Output costs 580 tokens at \$15 per million, which is \$0.0087. Output is 0.0087 / 0.0093, or 93.5%, of the bill. With 58 output tokens the bill is \$0.00147, a saving of about 84%. The prices are toy numbers.

</details>

## Go deeper

- The slides cite Alammar and Grootendorst (2024), Chapters 3, 6 and 7, for context assembly and orchestration, Anthropic (2024) for the workflow pattern names, and Li (2025) and Yao et al. (2023) for orchestration. None of these was opened for these notes.
- The patterns and agent loops come back in Lectures 9 and 10 of the course.

## Check yourself

- I can split a context window into the six budget parts and compute each in tokens.
- I can say what a buffer, a windowed buffer and a summary each keep and lose.
- I can name the layers of the reference architecture and say what the conversation manager and orchestrator do.
- I can choose between workflow, router and agent loop, and say why not every application needs an agent.
- I can name the six common workflow patterns.

## Where to go next

- **Next chapter**: [Choosing models and mixture of experts](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts), which is Part B of the lecture.
- **Related**: [State and the turn loop](/docs/bits/conversational-ai/session-4/state-and-the-turn-loop), which defines the state this chapter loads and saves each turn.
