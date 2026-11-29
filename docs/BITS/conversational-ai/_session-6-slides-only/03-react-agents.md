---
id: bits-conv-s6-react
title: "ReAct agents: reasoning and acting in a loop"
sidebar_label: "3 · ReAct agents"
sidebar_position: 3
slug: /bits/conversational-ai/session-6/react-agents
description: "ReAct as think, act, observe in a loop: how it differs from chain-of-thought, when to use each, prompts that make it reliable, two traced LoanMitra runs and what the original paper measured."
tags: [bits, conversational-ai]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS AIMLCZG521, Lecture 4 slides, lab notebook and the ReAct paper

**In one line.** One round of tool calling cannot answer a question whose next step depends on the last result, so ReAct puts the model in a loop of think, act, observe, and repeats it until the answer is ready or a step limit stops it.

:::note Source and status
This chapter is built from the Lecture 4 slides, the lab notebook and the ReAct paper (Yao et al., ICLR 2023, arXiv 2210.03629). The class recording for this session was not available, so statements the lecturer added in class are not included yet. Every number from the paper was read from the paper's text on 21 November 2026. Model names, prices and dates on the slides were not checked against any vendor page.
:::

:::tip Before you start
- You should know what a tool contract is and how a model asks for a call: see [Structured output and function calling](/docs/bits/conversational-ai/session-6/structured-output-and-function-calling).
- You should know how tools are described and how independent calls run in parallel: see [Tool definitions and providers](/docs/bits/conversational-ai/session-6/tool-definitions-and-providers).
- You should know why a model needs a validated, structured reply: see [Structured outputs and design](/docs/bits/conversational-ai/session-3/structured-outputs).
- You should know how a conversation keeps state across turns: see [Conversation state and memory](/docs/bits/conversational-ai/session-4/architecture-and-conversation-state) and [Context assembly and architecture](/docs/bits/conversational-ai/session-4/context-memory-orchestration).
- Reading time about 40 minutes, plus 5 minutes to run the three code blocks.
- After this chapter you can write the loop of a ReAct agent, explain when ReAct beats chain-of-thought and when it does not, write a prompt that makes the loop reliable, and quote what the ReAct paper did and did not show.
:::

## In 30 seconds

Imagine asking a friend to find the cheapest flight and then check whether you can afford it. A good friend looks up the prices, sees the cheapest, works out the total and only then tells you. A bad friend answers from memory without looking anything up. A one-shot tool call is the second friend with one phone call allowed. ReAct is the first friend: look, think, look again. The model writes a short thought, asks for one tool, reads the result and decides the next step from that result.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| ReAct | Reasoning plus acting: think, act, observe, repeat | Find the cheapest bank, then its EMI |
| Thought | One line of reasoning that changes nothing outside the model | "I need today's rates first" |
| Action | A request to run a tool, written as a name and arguments | `calculate_emi(4000000, 8.4, 20)` |
| Observation | The tool's result, added back to the conversation | `{"emi": 34460.18}` |
| Chain-of-thought (CoT) | Step-by-step reasoning that uses only what the model already knows | A maths word problem |
| Loop control | The rule that ends the loop: a final answer or a step limit | `max_steps = 8` |
| Few-shot example | A worked sample of the pattern placed in the prompt | A weather question with its tool call |
| Trajectory | The full record of thoughts, actions and observations for one task | The 4 steps of Riya's run |

## Big picture

```mermaid
flowchart LR
  Q["Question"] --> T1["Thought<br/>what I know,<br/>what I still need"]
  T1 --> A["Action<br/>call one tool"]
  A --> O["Observation<br/>the result comes back"]
  O --> T2["Thought<br/>plan the next step"]
  T2 -->|"more needed"| A
  T2 -->|"done"| F["Final answer"]
  T2 -->|"limit reached"| S["Stop and tell the user"]
```

**Figure: the loop that the whole chapter builds. The two exits on the right are the only ways out, so every loop needs both.**

## The ReAct framework

- **ReAct** (Yao et al., 2023) interleaves reasoning traces with tool actions: think, act, observe, repeat until the task is done.
  - Reasoning alone cannot fetch a fact it does not hold. Acting alone does not plan.
  - Putting them in one stream lets each help the other: the thought chooses the action, the observation corrects the thought.
- **Reasoning plus acting** is the foundation of agentic systems, where a model chooses its own next step.

<Infographic src="/img/bits-conv/s4-slide17.png" alt="Slide titled The ReAct Framework showing a multi-hop question about the 2024 Best Picture, with Thought, Action, Observation and Answer rows" caption="Read the five rows from the top: question, thought, action, observation, answer." />

### A simple multi-hop question

A multi-hop question needs two or more facts, each found from the last.

| Row | Content |
| --- | --- |
| Question | Who directed the film that won Best Picture at the 2024 Oscars? |
| Thought | I first need the 2024 Best Picture winner, then its director. |
| Action | `search("Best Picture 2024 Oscars")` |
| Observation | Oppenheimer, directed by Christopher Nolan, won Best Picture. |
| Answer | Christopher Nolan |

- **The thought states a plan with two hops**: the winner, then the director.
- **The action asks for one fact**: the search query names only the first hop.
- **The observation arrived with both facts**, so the second hop needed no second search.
- **Without the search, the model could only answer from memory**, which may be stale or wrong for a recent event.

:::note Added for this site
The result of the first search already named the director, so one action was enough. A question whose first result named only the film would need a second action such as `search("Oppenheimer director")`. The loop handles both cases the same way: it reads the observation and decides.
:::

## Core components: the ReAct loop

<Infographic src="/img/bits-conv/s4-slide18.png" alt="Slide titled The ReAct Framework with four stacked boxes Thought, Action, Observation, Thought, then Final Answer, and a right column describing Thought, Action, Observation and Loop Control" caption="Left: the order of the boxes. Right: what each box means. Loop control is the last box on the right." />

1. **Thought**: internal reasoning about what to do next. It states what the agent knows and what it still needs.
2. **Action**: execute a tool or function call, such as a database search, an API call or a calculator.
3. **Observation**: receive and process the result. The agent adds the tool result to its context.
4. **Thought**: analyse the observation and plan the next step.
5. **Final answer**: given when nothing more is needed.
6. **Loop control**: repeat until the task is done or the iteration limit is hit.

Points that make the loop work:

- **A thought changes nothing outside the model.** The paper says a thought does not affect the external environment, so it produces no observation. It only updates the context for later steps.
- **An observation is data, not an instruction.** It is what the application got back from running the tool. Chapter 5 shows what goes wrong when an observation carries instructions.
- **The application, not the model, runs every action.** Function calling is how the model asks, and the application checks and runs the call, as in the [first chapter of this session](/docs/bits/conversational-ai/session-6/structured-output-and-function-calling).

## ReAct versus chain-of-thought

<Infographic src="/img/bits-conv/s4-slide19.png" alt="Table comparing Chain-of-Thought and ReAct on primary focus, tool interaction, process structure, best use case, information source and error handling" caption="Compare the two columns row by row: the third row, process structure, is the one the diagrams below redraw." />

| Aspect | Chain-of-thought (CoT) | ReAct |
| --- | --- | --- |
| Primary focus | Internal reasoning only: break complex problems into steps | Reasoning plus external actions: combine thinking with tool use |
| Tool interaction | No tool or function calling capability | Can call functions, APIs and external tools throughout reasoning |
| Process structure | Think, think, think, answer (a linear chain) | Think, act, observe, think, act, observe (an iterative loop) |
| Best use case | Maths problems and logic puzzles, where reasoning alone suffices | Multi-step tasks that need external data, APIs or real-world interaction |
| Information source | Internal knowledge only: the model's training data | External data sources: databases, APIs, web searches, file systems |
| Error handling | No recovery mechanism: wrong reasoning means a wrong answer | Can adapt: if an action fails, try alternative approaches |

```mermaid
flowchart TB
  subgraph C["Chain-of-thought: a straight line"]
    direction LR
    c1["Think"] --> c2["Think"] --> c3["Think"] --> c4["Answer"]
  end
  subgraph R["ReAct: a loop with the world in it"]
    direction LR
    r1["Think"] --> r2["Act"] --> r3["Observe"] --> r4["Think"] --> r5["Act"] --> r6["Observe"] --> r7["Answer"]
  end
```

**Figure: the same word "think" appears in both rows. The difference is that ReAct leaves the model between thoughts to fetch something real.**

- **Why the error row matters**: a wrong step in a chain flows into every later step and into the answer. A wrong or empty observation in a loop shows up as data, so the next thought can notice it and try something else.
- **Where chain-of-thought fails in the lab**: asking a model for an EMI from memory gives a number that cannot be verified. Reasoning in words does not run the formula.

## When to use ReAct and when to use CoT

<Infographic src="/img/bits-conv/s4-slide20.png" alt="Slide titled When to Use ReAct vs CoT with a key insight box stating ReAct equals CoT plus tool use and two lists, When to Use CoT and When to Use ReAct" caption="The key insight box is at the top. Under it, the left list needs no outside data and the right list does." />

The rule is to choose by whether the task needs external information.

| Use chain-of-thought when | Use ReAct when |
| --- | --- |
| Maths word problems | Database queries are needed |
| Logic puzzles and riddles | API integration is required |
| Analysis of provided text | Web search is necessary |
| Reasoning about hypotheticals | Multi-step workflows |
| No external data is needed | Real-time data access |

**Key insight: ReAct = CoT + tool use.**

- ReAct is chain-of-thought reasoning plus external tool use.
- Yao et al.: +34% (ALFWorld) and +10% (WebShop) absolute success over imitation and reinforcement-learning baselines. On HotpotQA and FEVER, fewer hallucinations, and best when combined with CoT.
- The section [What the ReAct paper reports](#what-the-react-paper-reports) re-reads these figures against the paper's tables.

## Prompt engineering for reliability

<Infographic src="/img/bits-conv/s4-slide21.png" alt="Slide titled Prompt Engineering for Reliability with three columns: few-shot examples, reason before acting and structured output, each with a sample and an impact line" caption="Read left to right: each column has a sample on top and its effect at the bottom." />

Three techniques make an agent more reliable in production.

### 1. Few-shot examples

Provide 2 to 3 examples of correct tool usage patterns.

```text
Q: Weather in New York?
Thought: Use weather tool.
Action: get_weather(location="New York City")
Observation: 18°C, sunny
Answer: 18°C and sunny.
```

- **Impact**: it shows the expected call pattern, so there are fewer wrong tools.
- **Why it works**: the model copies the shape it sees. The example fixes the argument name (`location`) and the value style (`"New York City"`, not `"NYC"`).
- **The paper's use**: the paper's main results rely on this alone. It writes a few full trajectories by hand (6 for HotpotQA, 3 for FEVER) and puts them in the prompt.

### 2. Reason before acting

Ask for a short plan. Reasoning models do this natively.

```text
Analysis:
- What is being asked?
- What info do I have?
- What info do I need?
Plan: Which tool? What params? Why?
```

- **Impact**: fewer premature or wrong tool calls.
- **Why it works**: writing "what I still need" before the call forces the model to notice a missing input, such as the rate in the EMI call, instead of guessing it.

### 3. Structured output

Use JSON format for predictable parsing.

```json
{
  "reasoning": ["User wants X", "Need to call Y"],
  "next_action": {"tool": "search", "confidence": 0.9},
  "alternative_plan": {"if_fails": "try_Z"}
}
```

- **Impact**: no parsing errors, and it enables programmatic validation.
- **Why it works**: the application can check the object against a schema before running anything, as the [structured outputs chapter](/docs/bits/conversational-ai/session-3/structured-outputs) explains.

**Trade-off.** More tokens per request, usually offset by fewer failed retries. Chapter 5 puts a price on those tokens.

## The idea in plain words

A one-shot pipeline asks the model once, runs whatever tools it named, and asks again for the answer. That works when the plan is known in advance. It breaks when step two needs the output of step one, because the model has to write the arguments of step two before it has seen step one's result. In the lab this shows up as a guessed rate, a missing verdict or a refusal to continue.

ReAct fixes this by moving the decision to after each result. The model sees the observation, then picks the next action. How many steps a question needs is not known in advance, so the loop ends when the model stops asking for tools or when the application's step limit hits.

## Worked example, step by step

Riya earns 110,000 a month and wants a loan of 4,000,000 for 20 years from the cheapest partner bank. The rates are fictional, taken from the lab: Sahyadri Bank 8.40%, Ganga Housing Finance 8.75%, Deccan Co-op Bank 8.95%. The bank allows an EMI of at most 40% of take-home pay.

1. **Step 1, rates.** The model cannot know today's rates, so its thought says it needs them. It calls `get_home_loan_rates` and learns the three rates. The cheapest is 8.40%.
2. **Step 2, EMI.** The model can now write the arguments. The monthly rate is $r = 8.40 / (12 \times 100) = 0.007$ and the number of instalments is $n = 20 \times 12 = 240$.

$$
EMI = P \cdot \frac{r(1+r)^n}{(1+r)^n - 1}
$$

In words: the monthly payment is the loan times a fixed fraction that depends only on the monthly rate and the number of months.

3. **Compute the fraction.** $(1.007)^{240} = 5.334245$, so the fraction is $0.007 \times 5.334245 / 4.334245 = 0.0086150$. Multiplying $4\,000\,000$ by the unrounded fraction gives an EMI of $34\,460.18$.
4. **Step 3, affordability.** The limit is $0.40 \times 110\,000 = 44\,000$. Since $34\,460.18 \le 44\,000$ the loan is affordable. The EMI is $34\,460.18 / 110\,000 = 31.3\%$ of income.
5. **Arjun, income 80,000.** The limit is $0.40 \times 80\,000 = 32\,000$. Since $34\,460.18 > 32\,000$ the loan is not affordable (43.1% of income). The model must now change its plan, because the user also asked for the largest loan possible.
6. **Largest loan for Arjun.** The largest EMI is 32,000, so the largest loan is $32\,000 / 0.0086150 = 3\,714\,432$, which the tool rounds to $3\,714\,000$.

In words: Riya's path ends after three tool calls. Arjun's path has a fourth call, and no fixed pipeline could know that before seeing the verdict.

```mermaid
flowchart TB
  S["Start: question and income"] --> R["get_home_loan_rates"]
  R --> E["calculate_emi at the cheapest rate"]
  E --> V["check_affordability"]
  V -->|"affordable (Riya)"| D1["Final answer"]
  V -->|"not affordable (Arjun)"| M["max_affordable_loan"]
  M --> D2["Final answer with the largest loan"]
```

**Figure: the fork after the verdict is the whole point. The path depends on an observation, not on the question.**

## The loop in the lab: LoanMitra

The lab turns the loop into code. It has the same shape as the minimal agent in chapter 4: the model asks through function calling, the application runs the tool and feeds back the observation, and the loop repeats until there is no tool call or until `max_steps` is reached. The model is also asked to say its thought aloud before each action ("reason before acting"), so a reader can watch it reason.

The system prompt used by the lab:

```text
You are LoanMitra, a home-loan assistant for Indian customers. Use the tools for every calculation or live number; never guess numbers. 1 lakh = 100000. Show money in rupees.

Work in a loop of Thought, Action, Observation:
- Before EVERY tool call, write ONE short line starting with "Thought:" that says what you know and what you still need.
- Then call exactly ONE tool. Wait for its result (the Observation) before deciding the next step.
- Never invent rates, EMIs or verdicts. Get them from tools.
- When you have everything, write a line starting with "Final Answer:" and make no tool call.
```

- **One short Thought per call** keeps the trace readable and the token cost low.
- **Exactly one tool at a time** is what forces the model to wait for the observation. Parallel calls (chapter 2) are for independent work, which this task is not.
- **"Never invent"** closes the gap that the one-shot pipeline leaves open.
- **A line starting with "Final Answer:"** lets the application tell the end of the loop from a thought.

### Scene 8a: Riya's question, solved

The model's reply in this loop is plain text with an optional `<tool_call>` block. The application splits it into the thought and the list of calls, validates each call, runs it and appends the observation.

### Scene 8b: Arjun's turn, the path depends on the observation

Arjun asks for the cheapest bank, his EMI, whether he can afford it and, if not, the maximum loan. After the verdict says `"affordable": false` the agent calls a fourth tool that Riya's run never used. A fixed pipeline cannot do this.

### What just happened

| | One-shot tool calling | ReAct |
| --- | --- | --- |
| Model calls | 2 (request, then answer) | As many as needed, up to `max_steps` |
| Next action decided | Upfront | After each observation |
| Dependent steps (A's output is B's input) | Breaks | Natural |
| Branching ("if not affordable...") | Not possible | Possible |
| Cost | Lowest | More tokens per question (see chapter 5) |

**ReAct versus chain-of-thought, in the lab.** CoT is think, think, answer, using only what the model already knows. That is why asking for an EMI from memory fails. ReAct is think, act, observe, think, and it pulls real data at every step. ReAct = CoT + tool use.

### Mapping to the Course Assistant

The Course Assistant walkthrough is the same loop with different tools: `get_exam_calendar` and `register_makeup` take the place of `get_home_loan_rates` and `calculate_emi`.

```mermaid
flowchart LR
  U["Student: I missed my mid-sem.<br/>Can I take the makeup?"] --> T1["Thought<br/>need the makeup date"]
  T1 --> A1["Action<br/>get_exam_calendar"]
  A1 --> O1["Observation<br/>makeup 2026-11-14, open"]
  O1 --> T2["Thought<br/>registering changes records,<br/>confirm first"]
  T2 --> R["Reply, no tool call<br/>turn 1 ends"]
  R --> A2["After yes, medical:<br/>register_makeup"]
  A2 --> O2["Observation<br/>registered, ref MK-1042"]
```

**Figure: a loop can pause in the middle. A reply with no tool call ends the turn and waits for the user, which is how a record-changing action gets confirmed first. The next chapter walks through this table in full.**

## What the ReAct paper reports

This section re-reads the paper's own text and tables. It is the evidence behind the line "ReAct = CoT + tool use".

### The prompting setup

- **Model and method.** The main experiments prompt a frozen PaLM-540B with few-shot examples. Each example is a human-written trajectory of thoughts, actions and observations. No weights are trained for the main results.
- **Two styles of thought.** For question answering and fact checking (Table 1), thoughts and actions alternate at every step. For long decision-making tasks, thoughts "only need to appear sparsely" where they matter, and the model decides when.
- **Number of examples.** 6 trajectories for HotpotQA and 3 for FEVER. The paper notes that more examples did not improve performance.
- **Action space for HotpotQA and FEVER.** A small Wikipedia interface with three actions: `search[entity]` returns the first 5 sentences of the page, or suggests similar entities; `lookup[string]` returns the next sentence containing the string; `finish[answer]` ends the task. The paper stresses this is weaker than modern retrievers on purpose, to force retrieval through reasoning in language.
- **Baselines.** Standard prompting (no thoughts, actions or observations), CoT (thoughts only), CoT-SC (21 sampled CoT runs at temperature 0.7, majority vote) and Act (actions only, no thoughts).

```mermaid
flowchart TB
  subgraph A["ReAct then CoT-SC"]
    direction LR
    a1["Run ReAct"] --> a2["Answer in 7 steps (HotpotQA)<br/>or 5 steps (FEVER)?"]
    a2 -->|"yes"| a3["Use it"]
    a2 -->|"no"| a4["Back off to CoT-SC"]
  end
  subgraph B["CoT-SC then ReAct"]
    direction LR
    b1["Run n CoT-SC samples"] --> b2["Majority answer in at least n/2 samples?"]
    b2 -->|"yes"| b3["Use it"]
    b2 -->|"no"| b4["Back off to ReAct"]
  end
```

**Figure: the two ways the paper combines internal and external knowledge. The first trusts the tool first, the second trusts the model first.**

### HotpotQA and FEVER (Table 1, PaLM-540B)

HotpotQA is multi-hop question answering over two or more Wikipedia passages, scored by exact match. FEVER is fact verification, scored by accuracy: each claim is supported, refuted or lacks enough information. Both were used in a question-only setup, with no support passages given.

| Method | HotpotQA (exact match) | FEVER (accuracy) |
| --- | --- | --- |
| Standard | 28.7 | 57.1 |
| CoT | 29.4 | 56.3 |
| CoT-SC | 33.4 | 60.4 |
| Act | 25.7 | 58.9 |
| ReAct | 27.4 | 60.9 |
| CoT-SC then ReAct | 34.2 | 64.6 |
| ReAct then CoT-SC | 35.1 | 62.0 |

- **ReAct beats Act on both tasks** (+1.7 and +2.0 here). The paper reads this as the value of reasoning to guide acting.
- **ReAct against CoT is split.** ReAct is better on FEVER (60.9 against 56.3) and slightly worse on HotpotQA (27.4 against 29.4).
- **The best prompting method on each task is a combination**: ReAct then CoT-SC on HotpotQA (35.1) and CoT-SC then ReAct on FEVER (64.6).
- **Combination is also cheaper in samples.** The paper reports that the combined methods reach CoT-SC's 21-sample performance with only 3 to 5 samples.

### Why CoT and ReAct fail differently (Table 2)

The authors labelled 50 correct and 50 incorrect trajectories for each of ReAct and CoT on HotpotQA, 200 in total.

| Type | ReAct | CoT |
| --- | --- | --- |
| Success, true positive (correct reasoning and facts) | 94% | 86% |
| Success, false positive (hallucinated reasoning or facts) | 6% | 14% |
| Failure, reasoning error | 47% | 16% |
| Failure, search result error | 23% | not applicable |
| Failure, hallucination | 0% | 56% |
| Failure, label ambiguity | 29% | 28% |

- **Hallucination is the major CoT failure**: 56% of its failures, and a 14% false-positive rate among its successes, against 6% for ReAct.
- **ReAct's own failure modes are different.** Its reasoning error rate is higher because the rigid think, act, observe structure is less flexible. The paper names one frequent pattern: the model repeats its previous thoughts and actions and fails to jump out of the loop. This is the case the repetition guard in chapter 5 exists for.
- **Empty or useless searches matter.** 23% of ReAct's failures came from a search that returned nothing useful, which derails the next thoughts.

### ALFWorld and WebShop (Tables 3 and 4)

ALFWorld is a text game with 6 task types in a simulated household, evaluated on 134 unseen games. A task can have more than 50 locations and take an expert more than 50 steps. WebShop is a shopping site with 1.18 million real products and 12 thousand human instructions, evaluated on 500 test instructions.

| ALFWorld method | Overall success (%) |
| --- | --- |
| Act (best of 6) | 45 |
| ReAct (average) | 57 |
| ReAct (best of 6) | 71 |
| ReAct-IM (average) | 48 |
| ReAct-IM (best of 6) | 53 |
| BUTLER (best of 8) | 37 |

| WebShop method | Score | Success rate (%) |
| --- | --- | --- |
| Act | 62.3 | 30.1 |
| ReAct | 66.6 | 40.0 |
| Imitation learning (IL) | 59.9 | 29.1 |
| IL plus reinforcement learning | 62.4 | 28.7 |
| Human expert | 82.1 | 59.6 |

- **The course material's two numbers come from here.** ALFWorld: the best ReAct trial reaches 71% against 37% for the best BUTLER trial, a gap of 34 points. WebShop: success rate 40.0 against 29.1 for the best imitation baseline, which the paper states as an absolute 10% improvement (the printed gap is 10.9).
- **Few examples were enough.** ReAct used one or two in-context examples per task, while the BUTLER agent was trained on 100,000 expert trajectories per task type. The WebShop IL method used 1,012 human-annotated trajectories, and IL plus reinforcement learning added 10,587 training instructions.
- **Thoughts matter even when sparse.** Act, which has the same actions but no thoughts, scores 45 against 71 on ALFWorld. Without thoughts it fails to break the goal into subgoals or loses track of the state.
- **The comparison with reaction-only reasoning.** ReAct-IM, whose thoughts only restate environment feedback, scores 53 against 71. The paper says it often misjudged when a subgoal was done and could not decide where an item was likely to be.
- **Still below humans.** The paper notes that expert humans explore more products and rewrite their queries more, which prompting handles poorly.

:::note Reading the +34% and +10% precisely
The "+34%" and "+10%" are percentage points of success rate, not relative gains, and the 34 compares the best ReAct trial with the best baseline trial. The average ReAct trial on ALFWorld scored 57, which is also above the best BUTLER trial (37) and the best Act trial (45). The paper reports that even the worst ReAct trial (48) beat the best trial of both Act and BUTLER. On HotpotQA, ReAct alone does not beat CoT, which is why "best when combined with CoT" is the accurate reading.
:::

### The same method on another model, and what the paper says about limits

- **Another model.** Table 5 in the appendix runs ReAct on GPT-3 (text-davinci-002, greedy decoding). It scores 30.8 on a 500-question HotpotQA subset and 78.4 on ALFWorld, against 29.4 and 70.9 for PaLM-540B in that table. The authors read this as ReAct prompting working across models.
- **Fine-tuning.** With PaLM-8B and 62B, prompting ReAct was the worst of the four methods, because both reasoning and acting are hard to learn from a few examples. After fine-tuning on 3,000 correct trajectories, ReAct became the best of the four, and fine-tuned PaLM-8B ReAct beat all PaLM-62B prompting methods.
- **A stated limit.** Complex tasks with large action spaces need more demonstrations than the input length of in-context learning allows.
- **A stated risk.** Connecting a model to the web or to real systems can look up private information or take harmful actions. The paper limited its experiments to Wikipedia and a shopping benchmark with no purchase possible.
- **What it did not test.** Modern tool-calling APIs, small open models and the safety guards of chapter 5 were not part of it. It shows that interleaving thoughts and actions helps, not that any particular production agent is safe or cheap.

## Code you can run

The runner needs no model. A scripted stand-in plays the part of the model: it reads the last observation and chooses the next action, writes its reply in the same text format a Qwen model uses (a thought line, then a `<tool_call>` JSON block), and the loop parses, validates with Pydantic and runs the real tools. It is not a language model, so it shows the loop and the tools, not how well a real model reasons. Chapter 4 swaps in the real model path.

The experiment runs five scenes: Riya, Arjun, a step limit of 2, a one-shot pipeline with a guessed rate, and a model that repeats itself.

```python
import json
import re
import hashlib
from collections import Counter
from pydantic import BaseModel, Field, ValidationError

BANK_RATES = {"Sahyadri Bank": 8.40, "Ganga Housing Finance": 8.75, "Deccan Co-op Bank": 8.95}
MAX_EMI_RATIO = 0.40


def factor_for(annual_rate, years):
    r, n = annual_rate / 1200, years * 12
    return r * (1 + r) ** n / ((1 + r) ** n - 1)


def get_home_loan_rates():
    return {"rates_percent": BANK_RATES, "as_of": "today"}


def calculate_emi(principal, annual_rate, years):
    n = years * 12
    emi = principal / n if annual_rate == 0 else principal * factor_for(annual_rate, years)
    return {"emi": round(emi, 2), "total_payment": round(emi * n, 2), "currency": "INR"}


def check_affordability(emi, monthly_income):
    limit = MAX_EMI_RATIO * monthly_income
    return {"affordable": emi <= limit, "emi_limit": round(limit, 2),
            "emi_to_income_pct": round(100 * emi / monthly_income, 1)}


def max_affordable_loan(monthly_income, annual_rate, years):
    max_emi = MAX_EMI_RATIO * monthly_income
    return {"max_emi": round(max_emi, 2),
            "max_loan": round(max_emi / factor_for(annual_rate, years), -3)}


class NoArgs(BaseModel):
    pass


class EMIArgs(BaseModel):
    principal: float = Field(gt=0, le=100_000_000)
    annual_rate: float = Field(ge=0, lt=30)
    years: int = Field(ge=1, le=40)


class AffordArgs(BaseModel):
    emi: float = Field(gt=0)
    monthly_income: float = Field(gt=0)


class MaxLoanArgs(BaseModel):
    monthly_income: float = Field(gt=0)
    annual_rate: float = Field(gt=0, lt=30)
    years: int = Field(ge=1, le=40)


TOOLS = {
    "get_home_loan_rates": (get_home_loan_rates, NoArgs),
    "calculate_emi": (calculate_emi, EMIArgs),
    "check_affordability": (check_affordability, AffordArgs),
    "max_affordable_loan": (max_affordable_loan, MaxLoanArgs),
}


def run_tool(name, arguments):
    if name not in TOOLS:
        return {"error": f"Unknown or unauthorised tool '{name}'. Available: {list(TOOLS)}"}
    func, ArgModel = TOOLS[name]
    try:
        valid = ArgModel(**(arguments or {}))
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())
        return {"error": f"Invalid arguments for {name}: {problems}. Fix them and call again."}
    return func(**valid.model_dump())


TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


def parse_reply(text):
    calls = []
    for raw in TOOL_CALL_RE.findall(text):
        obj = json.loads(raw)
        calls.append({"name": obj["name"], "arguments": obj.get("arguments", {})})
    return TOOL_CALL_RE.sub("", text).strip(), calls


def tool_text(thought, name, arguments):
    return f"{thought}\n<tool_call>\n{json.dumps({'name': name, 'arguments': arguments})}\n</tool_call>"


class ScriptedModel:
    def __init__(self, income, wants_max_loan):
        self.income = income
        self.wants_max_loan = wants_max_loan

    def __call__(self, messages):
        tools_seen = [m for m in messages if m["role"] == "tool"]
        if not tools_seen:
            return tool_text("Thought: I need today's partner-bank rates before I can pick the cheapest.",
                             "get_home_loan_rates", {})
        last = tools_seen[-1]
        data = json.loads(last["content"])
        if last["name"] == "get_home_loan_rates":
            bank = min(data["rates_percent"], key=data["rates_percent"].get)
            rate = data["rates_percent"][bank]
            return tool_text(f"Thought: {bank} is cheapest at {rate}%. Next I need the EMI at that rate.",
                             "calculate_emi", {"principal": 4000000, "annual_rate": rate, "years": 20})
        if last["name"] == "calculate_emi":
            return tool_text(f"Thought: The EMI is {data['emi']:,.2f}. Now I must check it against the income limit.",
                             "check_affordability", {"emi": data["emi"], "monthly_income": self.income})
        if last["name"] == "check_affordability":
            if not data["affordable"] and self.wants_max_loan:
                rate = json.loads([m for m in tools_seen if m["name"] == "get_home_loan_rates"][0]["content"])
                best = min(rate["rates_percent"].values())
                return tool_text("Thought: Not affordable. The user also asked for the largest loan they can take.",
                                 "max_affordable_loan",
                                 {"monthly_income": self.income, "annual_rate": best, "years": 20})
            verdict = "affordable" if data["affordable"] else "not affordable"
            return f"Final Answer: The loan is {verdict}; the limit is {data['emi_limit']:,.2f}."
        return f"Final Answer: The largest loan you can take is {data['max_loan']:,.0f}."


def react_agent(model, question, max_steps=8, verbose=True):
    messages = [{"role": "user", "content": question}]
    seen = Counter()
    calls_made = 0
    for step in range(1, max_steps + 1):
        thought, calls = parse_reply(model(messages))
        calls_made += 1
        if not calls:
            if verbose:
                print(f"{thought}")
            return thought, calls_made
        if verbose:
            print(f"-- step {step}\n{thought}")
        messages.append({"role": "assistant", "content": thought})
        for c in calls:
            key = hashlib.md5(f"{c['name']}{json.dumps(c['arguments'], sort_keys=True)}".encode()).hexdigest()
            seen[key] += 1
            obs = {"error": "Same call repeated 3 times."} if seen[key] >= 3 else run_tool(c["name"], c["arguments"])
            if verbose:
                print(f"Action: {c['name']}({json.dumps(c['arguments'])})")
                print(f"Observation: {json.dumps(obs)}")
            messages.append({"role": "tool", "name": c["name"], "content": json.dumps(obs)})
    return f"Stopped: step limit ({max_steps}) reached.", calls_made


riya_q = "Income 110000, 40 lakh, 20 years: cheapest bank, EMI, affordable?"
arjun_q = "Income 80000, 40 lakh, 20 years: cheapest bank, EMI, affordable, and if not the maximum loan?"

print("=== Scene 8a: Riya, income 110,000 ===")
_, riya_calls = react_agent(ScriptedModel(110_000, False), riya_q)
print(f"\nmodel calls for Riya: {riya_calls}")

print("\n=== Scene 8b: Arjun, income 80,000 ===")
_, arjun_calls = react_agent(ScriptedModel(80_000, True), arjun_q)
print(f"\nmodel calls for Arjun: {arjun_calls}")

print("\n=== Iteration limit of 2 for Riya ===")
msg, used = react_agent(ScriptedModel(110_000, False), riya_q, max_steps=2)
print(msg)


def one_shot_pipeline(question):
    first = tool_text("Thought: I will guess the usual 8.5% rate.", "calculate_emi",
                      {"principal": 4000000, "annual_rate": 8.5, "years": 20})
    thought, calls = parse_reply(first)
    results = [run_tool(c["name"], c["arguments"]) for c in calls]
    return results, 2


print("\n=== One-shot pipeline versus ReAct for Riya ===")
shot_results, shot_calls = one_shot_pipeline(riya_q)
true_emi = calculate_emi(4_000_000, min(BANK_RATES.values()), 20)["emi"]
print(f"one-shot EMI at the guessed 8.5 %  : {shot_results[0]['emi']:,.2f}  (model calls: {shot_calls})")
print(f"ReAct EMI at the cheapest 8.40 %   : {true_emi:,.2f}  (model calls: {riya_calls})")
print(f"difference per month               : {shot_results[0]['emi'] - true_emi:,.2f}")
print(f"difference over 240 months         : {240 * (shot_results[0]['emi'] - true_emi):,.2f}")


class StuckModel:
    def __call__(self, messages):
        return tool_text("Thought: Let me look at the rates again.", "get_home_loan_rates", {})


print("\n=== A model that repeats itself, repetition guard at the 3rd identical call ===")
msg, used = react_agent(StuckModel(), "Which bank is cheapest?", max_steps=6)
print(msg, "| model calls used:", used)
```

**Reading the output.**

Riya's run, trimmed to the thoughts, actions and observations:

```text
-- step 1
Thought: I need today's partner-bank rates before I can pick the cheapest.
Action: get_home_loan_rates({})
Observation: {"rates_percent": {"Sahyadri Bank": 8.4, "Ganga Housing Finance": 8.75, "Deccan Co-op Bank": 8.95}, "as_of": "today"}
-- step 2
Thought: Sahyadri Bank is cheapest at 8.4%. Next I need the EMI at that rate.
Action: calculate_emi({"principal": 4000000, "annual_rate": 8.4, "years": 20})
Observation: {"emi": 34460.18, "total_payment": 8270443.16, "currency": "INR"}
-- step 3
Thought: The EMI is 34,460.18. Now I must check it against the income limit.
Action: check_affordability({"emi": 34460.18, "monthly_income": 110000})
Observation: {"affordable": true, "emi_limit": 44000.0, "emi_to_income_pct": 31.3}
Final Answer: The loan is affordable; the limit is 44,000.00.
model calls for Riya: 4
```

- **The EMI 34,460.18 and the limit 44,000.00 match the hand arithmetic.** 31.3% of income is the printed share.
- **4 model calls for 3 tool calls.** Each tool call needs a model call to request it, and the last call writes the final answer.
- **Each thought quotes the previous observation.** "Sahyadri Bank is cheapest at 8.4%" appears only after step 1's result. If a thought mentions a number that no observation contains, the model is guessing.

Arjun's run differs from step 3:

```text
Observation: {"affordable": false, "emi_limit": 32000.0, "emi_to_income_pct": 43.1}
-- step 4
Thought: Not affordable. The user also asked for the largest loan they can take.
Action: max_affordable_loan({"monthly_income": 80000, "annual_rate": 8.4, "years": 20})
Observation: {"max_emi": 32000.0, "max_loan": 3714000.0}
Final Answer: The largest loan you can take is 3,714,000.
model calls for Arjun: 5
```

- **The limit is 32,000 and the share is 43.1%.** The loan is not affordable.
- **The fourth action only exists because of the observation.** Arjun needed 5 model calls and Riya 4, with the same code and the same first three steps.
- **The largest loan is 3,714,000**, which matches the hand figure rounded to the nearest thousand.

The other three scenes:

| Scene | What printed | What it means |
| --- | --- | --- |
| Step limit of 2 for Riya | After the EMI observation: `Stopped: step limit (2) reached.` | The loop stops after two actions with no verdict. The user gets a clear message instead of a partial answer. |
| One-shot with a guessed 8.5% rate | EMI 34,712.93 against 34,460.18, a gap of 252.75 a month, or 60,660.00 over 240 months | A single round had to guess the rate, so the number is exact for the wrong input. |
| A model that repeats itself | The same call three times, then `Same call repeated 3 times.` as the observation, but the model keeps asking until step 6 and `Stopped: step limit (6) reached.` | The repetition guard changes the observation but cannot end the loop alone. The iteration cap does. |

- **The one-shot result is a disappointing sort of success.** It runs without errors and returns a precise number. Nothing in the output flags the guess, which is why a wrong rate is harder to catch than a crash.
- **The repetition guard needs the cap.** A model that ignores the error message keeps looping. That is why the lab has both guards, and why chapter 5 lists them as separate mechanisms.

**Line by line.**

- `TOOLS = {...}` is the allow-list. A name that is not a key cannot run, however the model words its request.
- `run_tool` returns `{"error": ...}` for an unknown tool or invalid arguments instead of raising. The error becomes the next observation so the model can fix its call.
- `parse_reply` splits the reply into the thought text and the JSON inside `<tool_call>` tags. This is how a text reply carries a structured call.
- `ScriptedModel.__call__` reads `tools_seen[-1]`, the latest tool message. Choosing the next action from the last observation is the whole point of ReAct.
- `seen[key] >= 3` hashes the tool name and its sorted arguments, so the same call with the same arguments counts as a repeat even if the thought differs.
- The loop returns `step limit` after the `for` ends. A `for` loop with a bound is how the cap is guaranteed.

The paper numbers in the previous section were recomputed in a second script from the paper's tables. It printed the gaps used above: ReAct minus CoT is -2.0 on HotpotQA and +4.6 on FEVER, ReAct best minus BUTLER best is 34, and ReAct success rate minus the best imitation baseline on WebShop is 10.9.

```python
hotpot = {"Standard": 28.7, "CoT": 29.4, "CoT-SC": 33.4, "Act": 25.7, "ReAct": 27.4,
          "CoT-SC -> ReAct": 34.2, "ReAct -> CoT-SC": 35.1}
fever = {"Standard": 57.1, "CoT": 56.3, "CoT-SC": 60.4, "Act": 58.9, "ReAct": 60.9,
         "CoT-SC -> ReAct": 64.6, "ReAct -> CoT-SC": 62.0}

print("Table 1, PaLM-540B prompting (HotpotQA exact match, FEVER accuracy)")
for name in hotpot:
    print(f"{name:18s} {hotpot[name]:5.1f} {fever[name]:5.1f}")
print("best on HotpotQA:", max(hotpot, key=hotpot.get), "| best on FEVER:", max(fever, key=fever.get))
print(f"ReAct minus CoT on HotpotQA: {hotpot['ReAct'] - hotpot['CoT']:+.1f}")
print(f"ReAct minus CoT on FEVER   : {fever['ReAct'] - fever['CoT']:+.1f}")
print(f"ReAct minus Act on HotpotQA: {hotpot['ReAct'] - hotpot['Act']:+.1f}")
print(f"ReAct minus Act on FEVER   : {fever['ReAct'] - fever['Act']:+.1f}")

alf = {"Act (best of 6)": 45, "ReAct (avg)": 57, "ReAct (best of 6)": 71, "ReAct-IM (avg)": 48,
       "ReAct-IM (best of 6)": 53, "BUTLERg (best of 8)": 22, "BUTLER (best of 8)": 37}
print("\nTable 3, ALFWorld overall success rate (%)")
for k, v in alf.items():
    print(f"{k:22s} {v}")
print("ReAct best minus BUTLER best :", alf["ReAct (best of 6)"] - alf["BUTLER (best of 8)"])
print("ReAct best minus Act best    :", alf["ReAct (best of 6)"] - alf["Act (best of 6)"])
print("ReAct best minus ReAct-IM best:", alf["ReAct (best of 6)"] - alf["ReAct-IM (best of 6)"])

web = {"Act": (62.3, 30.1), "ReAct": (66.6, 40.0), "IL": (59.9, 29.1), "IL+RL": (62.4, 28.7), "Human expert": (82.1, 59.6)}
print("\nTable 4, WebShop (score, success rate)")
for k, (s, sr) in web.items():
    print(f"{k:13s} {s:5.1f} {sr:5.1f}")
best_prev = max(web["IL"][1], web["IL+RL"][1])
print(f"ReAct SR minus best IL or IL+RL SR: {web['ReAct'][1] - best_prev:.1f}")
print(f"ReAct SR minus Act SR             : {web['ReAct'][1] - web['Act'][1]:.1f}")

modes = {"True positive": (94, 86), "False positive": (6, 14), "Reasoning error": (47, 16),
         "Search result error": (23, None), "Hallucination": (0, 56), "Label ambiguity": (29, 28)}
print("\nTable 2, 50 + 50 hand-labelled HotpotQA trajectories per method (percent)")
print(f"{'type':20s} {'ReAct':>6s} {'CoT':>6s}")
for k, (a, b) in modes.items():
    print(f"{k:20s} {a:6d} {'-' if b is None else b:>6}")
print("success column adds up:", 94 + 6, 94 + 6 == 100 and 86 + 14 == 100)
print("failure column ReAct:", 47 + 23 + 0 + 29, "| CoT:", 16 + 56 + 28)
```

**Reading the output.** It lists Tables 1 to 4 as typed from the paper and prints the differences. The Table 2 failure column for ReAct adds to 99, not 100, which is the paper's rounding. The check `ReAct best minus ReAct-IM best: 18` is 71 minus 53.

**Line by line.**

- The dictionaries are the paper's numbers copied by hand, not computed. If a value is mistyped the differences will be wrong, so compare them with the tables above.
- `best_prev = max(...)` takes the better of the two imitation baselines, the comparison the paper makes.

## Common mistakes

- **Mistake: letting the model decide the whole plan in one go.** It feels right because modern models can write a plan. A plan written before the first observation contains guesses, such as the 8.5% rate. Let the model choose one action, read the result and then choose the next.
- **Mistake: ending the loop only when the model says it is done.** It feels right because a good model stops by itself. A model can repeat a call forever, and the paper names this as a frequent ReAct failure. Always add a step cap and a repetition check.
- **Mistake: using ReAct for a task that needs no outside data.** It feels right because ReAct includes reasoning. On a maths word problem the extra calls cost tokens and add chances to go wrong. Use CoT when the task needs only reasoning.
- **Mistake: trusting a fluent thought.** It feels right because the thought sounds like a plan. A thought is text, so it can be wrong or invented. Check that the numbers in a thought appear in an earlier observation.
- **Mistake: reading "+34%" as a relative gain.** It feels right because of the percent sign. It is 34 percentage points of success rate, best trial against best trial.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name the four things in one pass of the ReAct loop, and say which of them changes something outside the model.</summary>

Thought, action, observation, then a new thought. Only the action touches the outside world, because it runs a tool. A thought changes only the model's own context. The observation is the result of the action, added back to the context.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which would you use: a tool-using ReAct agent or chain-of-thought for (a) a logic puzzle, (b) today's exchange rate, (c) a summary of a pasted paragraph?</summary>

(a) CoT, the puzzle holds everything needed. (b) ReAct, because an exchange rate is live data. (c) CoT, since the text to analyse is already in the prompt.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> In the worked example, why must the EMI call wait for the rates call, and why can the two not run in parallel?</summary>

The EMI call needs the cheapest rate, 8.40%, as an argument, and that value exists only after the rates call returns. Calls can run in parallel only when neither needs the other's output.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Arjun's EMI is 34,460.18 and his income is 80,000. Show by hand that the loan is not affordable and find the percentage.</summary>

The limit is $0.40 \times 80\,000 = 32\,000$. Since 34,460.18 exceeds 32,000 the loan is not affordable. The share is $34\,460.18 / 80\,000 = 43.1\%$.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> The scripted run of the repeating model hits the 3rd-repeat guard at step 3 but still runs to step 6. Why, and what does that tell you about guard design?</summary>

The guard replaced the observation with an error, but the scripted model ignores observations and asks again. Only the iteration cap ends the loop. Guards work in layers: a smart model reacts to the error message, a stubborn one needs the cap.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> The one-shot pipeline gave 34,712.93 and ReAct gave 34,460.18. Which is "wrong" and by how much?</summary>

The one-shot figure is exact for 8.5% but the loan is at 8.40%, so it is wrong for the real choice. The gap is 252.75 a month, or 60,660.00 over 240 months.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Using the paper's tables, argue why "ReAct is better than chain-of-thought" is not a fair summary.</summary>

On FEVER ReAct scores 60.9 against 56.3 for CoT, but on HotpotQA it scores 27.4 against 29.4. Table 2 explains it: CoT hallucinates (56% of its failures) while ReAct makes more reasoning errors (47%) and suffers from useless searches (23%). The best results came from combining the two (35.1 and 64.6).

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Lab exercise 5 asks you to run the agent with a 1.5B model and a 4B model and count steps and failures. What would you expect to see, and what would count as "good enough"?</summary>

This chapter did not run either model, so it cannot report numbers. The lab itself says the smaller model is "shakier on multi-step ReAct". Count steps, validation errors and wall-clock time on the same questions, and call the small model good enough only if it matches the larger one on the answers and stays within your step limit on the questions you care about.

</details>

## Go deeper

The titles below are the sources named for this part. The paper's text was opened on 21 November 2026 and the numbers above were read from it. The others were not reopened.

- Yao, S. et al. (2023), ReAct: Synergizing reasoning and acting in language models, ICLR, arXiv:2210.03629 (opened).
- Wei, J. et al. (2022), Chain-of-thought prompting elicits reasoning in large language models, NeurIPS.
- Brown, T. et al. (2020), Language models are few-shot learners, NeurIPS.
- Anthropic (2024), Building effective agents.

## Check yourself

- I can write the ReAct loop as thought, action, observation and name its two exits.
- I can explain why a question with dependent steps breaks a one-shot tool pipeline.
- I can say when to choose ReAct and when to choose chain-of-thought, and why ReAct = CoT + tool use.
- I can write a few-shot, plan-first, structured prompt and name the token trade-off.
- I can read the ReAct paper's tables and say what they show for HotpotQA, FEVER, ALFWorld and WebShop.
- I can name the loop failure the paper reports and the two guards that handle it.

## Where to go next

- Next: [Build your first agent: the LoanMitra lab](/docs/bits/conversational-ai/session-6/build-your-first-agent-lab) turns this loop into the full lab with the real model path, safety demos and exercises.
- Related: [Safety, security, cost and deployments](/docs/bits/conversational-ai/session-6/safety-security-cost-and-deployments) covers the guards and the token bill of a loop.
- Back: [Tool definitions and providers](/docs/bits/conversational-ai/session-6/tool-definitions-and-providers).
