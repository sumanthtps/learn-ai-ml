---
id: bits-conv-s3-cheatsheet
title: "Session 3 cheatsheet: reasoning prompts, response control, structured outputs, design patterns and chat memory"
sidebar_label: "Cheatsheet"
sidebar_position: 99
slug: /bits/conversational-ai/session-3/cheatsheet
description: "Full revision sheet for session 3: in-context learning, chain-of-thought, tree-of-thought, APE, temperature and top-p, JSON schema, validation and constrained sampling, message roles, history and window arithmetic, conversation patterns, and conversation state, memory and context."
tags: [bits, cheatsheet]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** You steer a frozen, stateless model with examples and reasoning prompts, shape its randomness with temperature and top-p, make its reply safe for programs with a schema, validation or constrained decoding, design the dialogue with roles, patterns and a managed history, and give a chat product memory by storing state outside the model.

This sheet covers every chapter of the session, in chapter order. Each part links back to its chapter. Start with [Before you start](/docs/bits/conversational-ai/session-3/before-you-start) if a background idea is missing.

## The session on one page

```mermaid
flowchart LR
  A["1 Reasoning prompts<br/>zero, one, few shot,<br/>CoT, ToT, APE"] --> B["2 Response control<br/>temperature, top-p"]
  B --> C["2 Structured outputs<br/>schema, validate, constrain"]
  C --> D["3 Design patterns<br/>roles, history,<br/>four patterns, five intents"]
  D --> E["4 Memory and state<br/>demo, bank complaints,<br/>state, memory, context"]
  E --> F["Next class meeting<br/>architecture and state"]
```

<Infographic src="/img/bits-conv/s3-intro-outline.png" alt="Outline of the architecture material that follows: Part A, building the system, and Part B, choosing and running models" caption="The outline that chapter 4 opens: Part A builds the system, Part B chooses and runs models. Both continue in the next class meeting." />

## Key terms in one table

| Term | Meaning in one line | Remember with |
| --- | --- | --- |
| In-context learning | Teach the model inside the prompt; no weight changes | "Actions speak louder than words" |
| Zero-, one-, few-shot | No, one, or several worked examples | Sentiment of "I think the food was OK" |
| Chain-of-thought (CoT) | Steps before the answer | 23 - 20 = 3, then 3 + 6 = 9 |
| Zero-shot CoT | One added sentence, no examples | "Let's think step by step" |
| Tree-of-thought (ToT) | Generate, evaluate, prune, expand several paths | Game of 24 |
| BFS, DFS | A level at a time; one branch to its end | Search orders for ToT |
| Pruning | Drop a branch that cannot succeed | `{10, 13, 13}` |
| APE | An LLM writes and scores candidate prompts | N = 10 to 50 |
| Meta-prompt | A prompt telling one model how to write prompts | "You are an expert prompt engineer" |
| Temperature | Reshapes the whole distribution | Low: same tokens; high: diverse |
| Top-p (nucleus) | Keep the smallest top set whose running total reaches p | 0.50 + 0.20 reaches 0.70 |
| Cumulative probability | Running total from the most likely token down | 0.50, 0.70, 0.85, 0.93 |
| JSON schema | A contract: types, enum, required | `unit` is "C" or "F" |
| Enum | A fixed list of allowed values | accept or deny |
| Business rule | A check that depends on the business | days at most 30 |
| Validation | Check schema and business rules after generation | Retry once, then escalate |
| Constrained sampling | Only legal tokens at each decoding step | "amazing" blocked |
| Message role | Who is speaking | System, user, assistant |
| Turn | One query and its response | One round trip |
| Single, multi turn | Each request alone; context carries across turns | "Translate this" against "What about its fees?" |
| Reference resolution | Working out what a word points back to | "its", "From Chennai" |
| Stateless | The model keeps nothing between calls | History resent each call |
| Context window | Tokens the model can see at once | 200-token toy window |
| Conversation pattern | A reusable way to handle a moment | Clarify, confirm, fall back, admit doubt |
| Augmented LLM | Model plus memory plus tool calling | A chat product |
| Slot | A field a task needs filled | destination, departure, date, time, tickets |
| Conversation state | Kept by the application for the session | History, task, fields, identity |
| Memory | Preferences and facts recalled later | Window seat |
| Context | What the model sees on this call | Rebuilt every turn |
| Short-term, long-term memory | This conversation; across conversations | Slots; preferences |

## Chapter 1: In-context learning and reasoning prompts

Chapter: [In-context learning and reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts).

### Where it sits, and the recaps

- Prompt engineering already covered the basic prompt, the instruction prompt and the structure framework. Still to come in the part: in-context learning in full, CoT, ToT, APE, response control and structured outputs, then conversational design patterns.
- **Basic prompt:** no instruction; the query is the prompt. "The sky is" is completed as "The sky is blue." An LLM is built to predict the next word.
- **Instruction prompt:** an instruction plus data, for example "classify the text into negative or positive" plus the text. Also called instruction-based prompting.
- **Structure framework:** works behind the screen; you define how the model acts. Settable parts: a persona, style and tone, language level and clarity, and the fallback when the model does not know.
- **System or user prompt:** the user can set these in the user prompt; the system side can set them in the background. Error handling is generally set on the system side.
- **Financial analyst example:** priming (persona), style and tone (clear, concise, no jargon, formal, objective), error handling (decline politely if unrelated to quarterly earnings), output format ("Summary: your response"), content (the user question about Apple's Q3 report). Five parts join into one prompt.

### In-context learning

- Examples sit in the context window and nothing in the model changes. That is why it is "in context".
- **Zero-shot:** instruction plus data. Same thing as instruction-based prompting.
- **One-shot:** exactly one example. **Few-shot:** more than one example. Think of a model question paper with solutions.
- The purpose of all three: help the model understand the task and answer it.

<Infographic src="/img/bits-conv/s2-prompting-shots.png" alt="Zero-shot, one-shot and few-shot prompts for classifying the sentiment of 'I think the food was okay.'" caption="Left column: zero-shot above, one-shot below. Right column: few-shot with three labelled examples. All three end with the same unlabelled text." />

| Prompt | Examples | Words in the run | Cost |
| --- | --- | --- | --- |
| Zero-shot | 0 | 16 | Lowest |
| One-shot | 1 | 22 | Higher |
| Few-shot | 3 | 34 | Higher again |

- Each labelled example added six words in the run. Real examples are longer, so cost grows with every example.
- The final prompt ends at `Sentiment:` with the label left empty. Putting the real label in the prompt gives the answer away.
- Code pattern: one `build(shots)` function takes any list of examples; zero-shot is an empty list; `"\n\n".join(parts)` separates blocks. `split()` counts words, not tokens.
- Trap: examples that all share one label make the model copy that label. Show each label at least once.

### Chain-of-thought

- Aim: make the model a reasoning model, one that produces reasons before the answer. "Think before you speak."
- CoT improves tasks whose answer needs several steps: arithmetic, logic, symbolic reasoning, common sense. It has a base in the ReAct framework, which is also a base for AI agents.
- Simple view: work step by step, like step marks in maths. Technical view: a sequence of intermediate reasoning steps breaks a complex problem into smaller operations, and a model that jumps to the answer misses steps.
- It is about steps inside one answer, not about chaining separate prompts.

| Prompt | What the example shows | Result on the cafeteria question |
| --- | --- | --- |
| Standard (one-shot) | Roger: question and answer 11 | 27, wrong |
| Chain-of-thought | Roger: question, steps, answer 11 | 9, right |
| Zero-shot CoT | No example; "Let's think step by step" | Writes its own steps, then 9 |

- Roger: 5 balls, 2 cans of 3 is 6, and 5 + 6 = 11.
- Cafeteria: 23 apples, 20 used, 6 bought. Step 1: 23 - 20 = 3. Step 2: 3 + 6 = 9. The answer 27 is wrong, by 18.
- A wrong early step carries into every later step, so check the steps when it matters.
- Code pattern: `step2` reuses `step1`; each step feeds the next, as a chain does.

<Infographic src="/img/bits-conv/s2-prompting-cot.png" alt="Standard prompting gives the answer 27, which is wrong; chain-of-thought prompting shows the working and gives 9" caption="Left: the standard prompt and its wrong answer 27. Right: the same question with a worked example, answered correctly as 9." />

### Zero-shot chain-of-thought

- CoT was developed by Wei et al. (2022). The standard CoT prompt is one-shot: one question with one reasoning example.
- Zero-shot CoT (Kojima et al., 2022): give the question and add only "Let's think step by step". It primes the model to write its reasoning first.
- What it shows: a large gain on reasoning with no examples. What it does not show: that it always beats few-shot CoT. Test both.

<Infographic src="/img/bits-conv/s2-prompting-zero-shot-cot.png" alt="Zero-shot chain-of-thought: the question, then 'Let's think step-by-step', then a reasoning process ending in the answer 9" caption="Top to bottom: the instruction, the priming phrase, then the reasoning and the answer 9." />

- CoT can sit in the user prompt as well as the system prompt.

### Tree-of-thought

- ToT extends CoT for complex problems with several possible routes. The model explores several reasoning paths, evaluates (rates) intermediate thoughts, and prunes the weaker ones.
- Search strategy: breadth-first (a whole level first) or depth-first (one branch to the end). Keeping the best few nodes per level is another option.
- **Chain against tree:** CoT is one road. ToT is a junction with several roads, which you explore one by one, compare and choose from.
- Scheduling example: approach A (prioritise constraints), B (prioritise deadlines), C (optimise overall cost); weak paths are rejected, the promising one is developed.
- Technically: a tree of intermediate states (thoughts); each node is a possible step; branches are alternatives; the model generates candidates, evaluates them and searches with BFS or DFS.
- Single-prompt ToT style: "explore at least three different approaches, evaluate pros, cons and likelihood of success, then recommend the best".

```mermaid
flowchart TB
    subgraph CHAIN["Chain-of-thought: one road"]
        direction LR
        C0["Question"] --> C1["Step 1"] --> C2["Step 2"] --> C3["Answer"]
    end
    subgraph TREE["Tree-of-thought: several roads"]
        direction TB
        T0["Problem"] --> TA["Approach A"]
        T0 --> TB1["Approach B"]
        T0 --> TC["Approach C"]
        TA --> TX["Rejected"]
        TC --> TX2["Rejected"]
        TB1 --> TS["Promising:<br/>keep developing"]
    end
```

### The Game of 24

- Problem: use 4, 9, 10 and 13, each once, with plus, minus, times and divide, to make 24. Any order is allowed. The problem is from the ToT paper (Yao et al.).
- First thoughts: A is 13 - 9 = 4, leaving `{4, 4, 10}`. B is 10 - 4 = 6, leaving `{6, 9, 13}`. C is 4 + 9 = 13, leaving `{10, 13, 13}`.
- Evaluate: A is sure (10 - 4 = 6, then 6 x 4 = 24). B is sure (13 - 9 = 4, then 6 x 4 = 24). C is impossible, so it is pruned.
- Expand B: B1 is 13 - 9 = 4, leaving `{6, 4}`, and 6 x 4 = 24. B2 is 13 + 9 = 22, leaving `{6, 22}`, which fails. B3 is 9 - 6 = 3, leaving `{3, 13}`, which fails.
- Solution: $(10 - 4) \times (13 - 9) = 6 \times 4 = 24$.
- The loop: generate, evaluate, prune, expand.
- Counts from the run: 48 first thoughts (12 ordered pairs times 4 operators), 8 keep 24 reachable, 40 pruned, and 9204 complete calculation paths. Five in six first thoughts are dead ends.
- Why 12 ordered pairs: `a - b` and `b - a` are different thoughts.
- Reported result: GPT-4 solved 74 per cent of Game of 24 puzzles (4 per cent to 74 per cent against plain prompting). Not re-checked and not reproduced; a brute-force solver always finds a solution. ToT is about finding one with few model calls.
- Code pattern: `Fraction` keeps division exact; `if b != 0` skips division by zero; `any(...)` stops at the first route that works.

```mermaid
flowchart TB
    R["Start<br/>4, 9, 10, 13"] --> A["A: 13 - 9 = 4<br/>left 4, 4, 10<br/>sure"]
    R --> B["B: 10 - 4 = 6<br/>left 6, 9, 13<br/>sure"]
    R --> C["C: 4 + 9 = 13<br/>left 10, 13, 13<br/>impossible, pruned"]
    B --> B1["B1: 13 - 9 = 4<br/>left 6, 4<br/>6 x 4 = 24"]
    B --> B2["B2: 13 + 9 = 22<br/>fails"]
    B --> B3["B3: 9 - 6 = 3<br/>fails"]
```

### When ToT pays off

- Good for puzzles, planning, mathematics, logical reasoning and decision making, where you want alternatives compared rather than the first path followed.
- These are value-based approaches: the model rates each partial result.
- For a very simple problem, use zero-shot. Do not decide on tokens alone; the kind of problem matters.
- CoT and ToT make output tokens exceed input tokens. You can control it through the prompt: ask for a short working or a fixed number of steps. For ToT you must tell the model to think in alternative paths.
- Hosted models (Claude, ChatGPT, Gemini) apply their own undisclosed strategies. When you build and deploy your own conversational system, you apply the techniques yourself.
- Entity extraction (the skill a user mentions, what the user wants) is a typical few-shot task.

### Automatic prompt engineer (APE)

- From Zhou et al. (2023): instead of humans finding the perfect wording, an LLM acts as prompt engineer, writes and scores candidates, and the best is selected.
- Steps: instruction generation (task plus a few examples gives candidate instructions), prompt evaluation (run candidates through a target model, score with metrics), selection (best score wins).
- Pipeline: demonstrations, then N candidates (N from 10 to 50), run each on a validation set with the target LLM, score by accuracy, deploy the highest.
- Meta-prompt guidelines: define the persona ("You are an expert prompt engineer"); describe the task with 5 to 10 high-quality demonstrations; state the criteria (clarity, specificity, correct output format); ask for diversity ("Generate 10 distinct prompt instructions"); iterate ("Refine your best candidate using these failure cases").
- Key result: APE prompts matched or beat human-written prompts on 24 of 24 Instruction Induction tasks. Repeated from the course material, not re-checked.

<Infographic src="/img/bits-conv/s2-prompting-ape.png" alt="The APE pipeline: instruction generation, prompt evaluation and selection" caption="Follow the three blue boxes top to bottom: generate candidates, test them on a target model, keep the best." />

### Choosing a technique

| Technique | Best for | Cost | Evidence of gain (course material) | Example uses |
| --- | --- | --- | --- | --- |
| Zero-shot | Simple, familiar tasks | Low | Baseline | FAQs, translation |
| Few-shot | Domain formats and labels | Low | Grows with model size | Review sentiment, entity extraction |
| Chain-of-thought | Multi-step reasoning | Medium | GSM8K: 18% to 57% (PaLM 540B) | Maths word problems, debugging |
| Tree-of-thought | Search and planning | High (many calls) | Game of 24: 4% to 74% (GPT-4) | Puzzles, planning, crosswords |
| APE | Unclear best wording | Medium | Matches or beats human prompts on 24 of 24 tasks | Optimising production prompts |

- No technique is always best: match task complexity, cost and latency.
- Simple questions and a wish to save tokens: zero-shot. Complicated questions, a particular answer type and a budget that allows it: few-shot. A model you run yourself: one-shot or few-shot is also fine.
- The percentages come from the course material and cited papers (Wei 2022, Yao 2023, Zhou 2023). Not re-checked. The cost column is a rule of thumb.

### Chapter 1 traps

| Trap | Why it feels right | Fix |
| --- | --- | --- |
| All few-shot examples share one label | One easy case feels safe | Show each label at least once |
| Trusting "think step by step" output | The answer looks reasoned | Check steps that matter |
| ToT for a simple question | It feels thorough | Zero-shot is as good and cheaper |
| Quoting paper numbers as yours | They look authoritative | Measure on your own data |
| Choosing by tokens alone | Zero-shot is cheapest | Match the problem and the budget |

## Chapter 2: Response control and structured outputs

Chapter: [Response control and structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs).

### What the chapter covers

- Response control: temperature and top-p. Structured outputs: why, and JSON. JSON schema and validation. Why prompts alone cannot guarantee a format, and constrained sampling. How to validate and constrain, using libraries.
- Prompting is one way to control a reply; sampling parameters are another.

### Temperature

- Temperature controls randomness: how often less probable tokens are chosen. Low end 0 or 0.2, high end 0.8 for example.
- Stories: high. A focused, repeatable answer: very low.
- The model gives a probability for every token in its vocabulary (50,000 is a round example; real sizes differ).
- Higher temperature flattens the distribution; lower sharpens it. The ranking never changes, only the gaps.

$$
p_i(T) = \frac{p_i^{1/T}}{\sum_j p_j^{1/T}}
$$

In words: raise every probability to the power $1/T$, then rescale so they add up to 1.

- Hand example: 0.6 and 0.4 at $T = 0.5$. The power is 2, giving 0.36 and 0.16, which add to 0.52. Dividing gives 0.692 and 0.308. At $T = 1$ nothing changes. As $T$ grows towards infinity, all tokens become equally likely.

<Infographic src="/img/bits-conv/s2-structured-temperature.png" alt="Two bar charts of next-token probabilities for car, truck, ellipsis, elephant, with a temperature arrow from low to high" caption="Compare the bar lengths on the left (low temperature) with the right (high temperature)." />

- Six-token run (mat 0.45, sofa 0.25, floor 0.15, roof 0.08, moon 0.05, elephant 0.02): at $T = 0.2$ `mat` is 0.946; at $T = 1.0$ it is 0.450; at $T = 1.5$ it falls to 0.353 and `elephant` rises from 0.020 to 0.044.
- Code pattern: `np.log(p) / t` then exponentiate and rescale. A divisor below 1 stretches gaps; above 1 shrinks them.

### Top-p (nucleus sampling)

- Temperature reshapes the whole distribution; top-p cuts off the unlikely tail.
- Guideline: use either temperature or top-p, not both. An expert may keep one fixed, vary the other, watch, then swap.
- Higher top-p means a larger candidate pool; lower means only the top few.

$$
S_p = \text{the smallest set of tokens with } \sum_{i \in S_p} p_i \ge p
$$

In words: add tokens from the most likely downwards until the running total reaches p, then stop and draw only from those.

| Token | Probability | Cumulative |
| --- | --- | --- |
| blue | 0.50 | 0.50 |
| clear | 0.20 | 0.70 |
| cloudy | 0.15 | 0.85 |
| dark | 0.08 | 0.93 |
| other (the rest) | 0.07 | 1.00 |

| Top-p | Tokens kept | Why |
| --- | --- | --- |
| 0.1 | 1 (blue) | The top token alone already reaches 0.1 |
| 0.7 | 2 (blue, clear) | 0.50 + 0.20 = 0.70 |
| 0.8 | 3 | 0.70 is not enough; 0.85 is |
| 0.9 | 4 | 0.85 is below 0.9; adding dark gives 0.93 |
| 1.0 | All 5 | Everything is available |

- Top-p 1 is not greedy decoding: a low-probability word such as "dark" (0.08) can still appear.
- At top-p 0.8 the survivors are renormalised to 0.588, 0.235 and 0.176. The tail's mass is shared among the rest.
- Small case: probabilities 0.5 and 0.4 give running totals 0.5 and 0.9; with p = 0.8, two tokens are selected.
- 10,000 draws at top-p 1.0 included `dark` 787 times and `other` 680 times. At top-p 0.7 only `blue` (7105) and `clear` (2895) appeared.
- Code pattern: `np.searchsorted(cum, top_p - 1e-9)` finds the first position where the total reaches p (the tiny subtraction guards against floating-point error); `p[kept] / p[kept].sum()` renormalises.

<Infographic src="/img/bits-conv/s2-structured-top-p.png" alt="Two bar charts of next-token probabilities with a top_p arrow from low to high; darker bars are the tokens that can be selected" caption="Count the dark bars: few on the left (low top-p), many on the right (high top-p)." />

- Why not set both: temperature adds no constraint on the pool; top-p does. The same top-p keeps a different pool after a temperature change. In the run, after $T = 1.5$ four tokens were needed to reach 0.8 (roof joined), where top-p 0.8 alone needed three.
- Top-p 0.8 alone on the six tokens keeps `mat`, `sofa`, `floor` with `mat` at 0.529 (0.45 divided by 0.85).
- For structured output: usually a low temperature, or a low top-p alone. Change in small steps and compare on the same prompt.

### Choosing temperature and top-p

| Use case | Temperature | Top-p | Effect |
| --- | --- | --- | --- |
| Brainstorming | High | High | High randomness over a large pool: diverse ideas |
| Email generation | Low | High | Probable tokens: predictable, focused text |
| Creative writing | High | Low | Randomness within a small pool: creative yet coherent |
| Translation | Low | High | Probable tokens from a wide pool: coherent, varied wording |

- This is a guideline, not a rule, from Alammar and Grootendorst (2024). The table sets both, so read it for the direction of each setting; in practice change one, test, then touch the other.

### Why structured outputs

- Analogy: a paper sheet against a web form. Free text ("I am Priya from Chennai", "Name is Arjun, lives in Pune") cannot be read reliably. A form with a drop-down and a numbers-only age field gives the same shape every time.
- When an LLM feeds APIs, databases or pipelines, it must produce machine-parsable output.
- Free-form problems: the format varies, values are hard to extract, no type safety (22 against twenty-two), downstream APIs break, parsing needs fragile regular expressions.
- Structured JSON strengths: same schema each time, type safety (a number stays a number), required fields easy to check, plugs into databases, APIs and interfaces, no parsing ambiguity.
- Paris example: `{ "location": "Paris", "temperature": 22, "unit": "C", "condition": "partly_cloudy" }`.

### JSON schema

- JSON is JavaScript Object Notation. JSON schema is a vocabulary to annotate and validate JSON documents; for LLMs it is a formal specification the output must follow.
- Weather schema: type object; `location` string; `temperature` number; `unit` enum "C" or "F"; `condition` string; required are `location`, `temperature` and `unit` (`condition` is optional).
- Enforces types, enums and required fields. OpenAI, Anthropic and Google APIs accept JSON schema. It returns later in the course for function calling.

### Contracts between components

- Credit card example: `action` extend_due_date, `card_last4` "4417", `days` 7, `needs_confirmation` true, `confidence` 0.92.
- Model confidence is not well calibrated; do not proceed on it alone. Take the user's confirmation.
- Rules: ask for JSON matching a schema; validate schema and business rules before acting; never let free text trigger an action directly; version prompts and schemas like code.
- Business rules analogy: a cheque at a bank (signature present, genuine, money in the account). Example: "age at least 21": a schema says "number", not "at least 21".

<Infographic src="/img/bits-conv/s2-structured-contract-pipeline.png" alt="A prompt plus schema goes to the LLM, then a validate step for schema and rules, then act; on failure retry once with the error message, then escalate" caption="Read left to right: prompt and schema, model, validation, action. A failure goes back once with the error message, then escalates." />

- Flow: prompt plus schema, LLM, validate (schema and business rules), act. On failure retry once with the error message, then escalate.
- Run: attempt 1 prose, rejected as not valid JSON; attempt 2 valid JSON but "twenty-two" is not a number; attempt 3 accepted with 22 as a number. Card payloads: the first passes both; the second (days 90) passes the schema and fails the business rule ("days must be between 1 and 30"); the third fails the schema in two places (`action` and `card_last4`).
- Code pattern: `Literal["extend_due_date"]` is the enum; `Field(pattern=r"^\d{4}$")` requires exactly four digits; `iter_errors` lists every error so the retry message names all of them; the business rule returns a message or `None`.

### The three layers

| Layer | When it acts | What it gives | Cost |
| --- | --- | --- | --- |
| Guide (instructions, few-shot) | Before generation, in the prompt | A request, no guarantee | None extra |
| Validate | After generation | Catches mistakes, retry chance | An extra call per retry |
| Constrain | During decoding | Format guaranteed | Needs access to token probabilities |

<Infographic src="/img/bits-conv/s2-structured-three-layers.png" alt="Three boxes: 1 Guide with instructions and few-shot examples, 2 Validate with check the output and retry, 3 Constrain with only valid tokens while decoding" caption="Left to right the layers get stronger: a request, a check after the fact, a rule applied while the answer is produced." />

- A production application must verify what the LLM produces; one malformed answer can break what sits downstream.
- Prompts guide but cannot forbid invalid output. Verification alone is not enough, so add validation; if that is not enough, constrain. Sometimes use both.
- The layers show when each acts (before, after, during), not a pipeline every request passes through in order.

### Output validation

- Another process checks the answer: another LLM, an algorithm or plain rules. A pass goes out; a fail calls the LLM again, which uses tokens. The output is fed back as a new prompt and checked against guardrails.
- Tools named: Guardrails, Guidance, LMQL.
- A checker made of rules is faster and cheaper than an LLM checker, which redoes the task again and again.
- Validation catches the mistake after it happens; it is a safety net, not a guarantee. With a hosted proprietary model this is the layer you can reach.

<Infographic src="/img/bits-conv/s2-structured-validation-loop.png" alt="A prompt goes to an LLM; the answer goes to a check 'does the text adhere to the JSON format'; if not, it loops back through the LLM; if yes it is the output" caption="The answer returns to the model until the check passes; in practice the loop has a retry limit." />

### Constrained sampling

- Example: classify "What a great movie" as positive, neutral or negative. The expected answer is "positive", but a model may say "amazing", or repeat the sentence.
- A grammar or rule set is applied at each decoding step; only legal tokens can be chosen. Illegal tokens are removed even when they are very likely.
- Analogy: a drop-down box in a form.
- It resembles top-p but the cut is by rule, not by probability. Top-p removes the unlikely; constrained sampling removes the invalid.
- Sampling inside the allowed set is still affected by temperature and top-p.
- Constraint guarantees the format only. Correctness still needs evaluation.
- Acts at each decoding step, not "before generation"; the prompt is what comes before.

<Infographic src="/img/bits-conv/s2-structured-constrained-sampling.png" alt="A prompt asking to classify what a great movie as positive, neutral or negative, and a bar chart of token probabilities where only positive, neutral and negative are highlighted as legal" caption="The dark bars on the right are the only tokens that can be sampled. Words such as amazing or awful are blocked." />

- Run on eight tokens (amazing 0.30, positive 0.26, great 0.14, neutral 0.10, horrible 0.08, negative 0.06, awful 0.04, movie 0.02):

| Quantity | Value |
| --- | --- |
| Free greedy pick | `amazing` (illegal) |
| Probability mass on the three legal tokens | 0.42 |
| After constraint: positive, neutral, negative | 0.619, 0.238, 0.143 |
| Constrained greedy pick | `positive` |
| Illegal replies, free sampling, 10,000 draws | 5825 (about 58 per cent, which is 1 minus 0.42) |
| Illegal replies, constrained, any temperature | 0 |
| $T = 0.3$: `positive` | 0.953 |
| $T = 3.0$: the three labels | 0.427, 0.311, 0.262 |

- Code pattern: `np.where(mask, p, 0.0)` zeroes illegal tokens, then divide to rescale. Temperature first, then mask, so the mask has the last word.
- A wrong but legal label (for example "neutral" for a happy sentence) still gets through.

### The libraries

| Library | Approach | Best use case | Layer |
| --- | --- | --- | --- |
| Instructor | Pydantic class, automatic validation and retries | Typed outputs from API models (OpenAI, Anthropic) | Validate |
| Outlines | Regex, grammar or JSON-schema-guided token sampling | Local open models (Llama, Mistral) | Constrain |
| Guidance | Templates interleaving generation, constraints and code | Fine-grained control of prompt and output | Template control |
| LMQL | Query language with declarative constraints | Research and complex constraints | Research tool |

- Instructor works only on outputs, so it suits closed API models; Outlines needs direct access to token probabilities, so it suits local models only.
- Analogies: Instructor marks the paper and asks for a rewrite; Outlines gives a drop-down; Guidance is a half-filled form; LMQL writes the form's rules in a separate language.
- The most used: Instructor (validate) and Outlines (constrain).
- Correction: Instructor is not limited to OpenAI and Anthropic. It wraps any client where you can get the text back. What no API model allows is constrained decoding yourself.
- Provider "strict" structured-output modes constrain on the provider's servers. Format is guaranteed, content is not, so business rules still need checking. Not tested against a live provider.

```mermaid
flowchart TD
  Q{"Can you reach the<br/>model's token probabilities?"}
  Q -->|"no, API model"| I["Validate after generation<br/>Instructor, or a provider strict mode"]
  Q -->|"yes, local model"| O["Constrain during decoding<br/>Outlines"]
  Q -->|"want template control"| G["Guidance"]
  Q -->|"research"| M["LMQL"]
```

### Recap and the temperature-0 question

- Control a response by prompting, by temperature and top-p, and by verifying the output with validation or constrained sampling. Constrained sampling is deployed through Python packages.
- Temperature 0 makes output more repeatable, not valid or correct. Even at 80 or 90 per cent accuracy, the failing 10 to 20 per cent is unpredictable, so you still need the layers. Alignment and fine-tuning exist for the same reason.
- Business rules: Instructor-style validation can check them and retry. With proprietary models you cannot act before generation, so validate. For deterministic output, keep the temperature low.
- Not measured on a live model.

### Chapter 2 traps

| Trap | Why it feels right | Fix |
| --- | --- | --- |
| Extreme temperature and top-p together | Double control | Change one, test, then the other |
| "Reply with JSON only" as a guarantee | The instruction is clear | Validate or constrain |
| Trusting the `confidence` field | 0.92 looks precise | Ask the user to confirm before acting |
| Checking only the schema | `days: 90` is valid JSON | Add business rules separately |
| Expecting temperature 0 to give valid output | Deterministic feels correct | It is repeatable, not correct |

## Chapter 3: Conversational design patterns

Chapter: [Conversational design patterns](/docs/bits/conversational-ai/session-3/conversational-design-patterns).

### What it covers

- A conversational system needs a clear message structure, a managed memory of what was said, and sensible behaviour when things are unclear or go wrong.
- Five topics in order: message roles; turns, single against multi; managing context and history; the four conversation patterns; responses for user intents.
- A habit: watch how ChatGPT, Claude and Gemini manage context, history, clarification, confirmation, fallback and uncertainty.

### Message roles

| Role | Purpose | Example |
| --- | --- | --- |
| System | Persona, rules, scope and format for the whole conversation | "You are a BITS course assistant. Answer only course-related queries." |
| User | The end user's input for this turn | "When is the mid-semester exam?" |
| Assistant | The model's reply; earlier replies are kept as history | "The schedule is on the course portal. Shall I share the link?" |

- A user can try to override a persona or a scope ("You are an expert"). Critical rules need enforcement outside the prompt: validation or permission checks in the application.
- Assistant messages need not come from the model; the application can write them into the history.
- Each message sent to an API has a `role` and a `content`. Some APIs take the system prompt as a separate parameter (Anthropic's has a `system` field).
- The whole list of messages is sent again on every turn.

### Single turn and multi turn

| Single turn | Multi turn |
| --- | --- |
| One request, one response | Context carries across turns |
| No memory of earlier exchanges | Resolves references such as "What about its fees?" |
| "Translate this sentence." | Booking, troubleshooting, tutoring |

- A turn is one query and one response.
- Reference resolution (an NLP term): working out that "its" points back to an earlier subject.

### Stateless, and the cost of resending

- A language model is stateless (memoryless). The application resends the system, user and assistant messages on every call.
- Three consequences: more tokens, more cost and latency, and the history can exceed the window.

```mermaid
sequenceDiagram
  participant U as User
  participant A as Application
  participant M as Model
  U->>A: Turn 1 question
  A->>M: system + turn 1 question
  M-->>A: answer 1
  A-->>U: answer 1
  U->>A: Turn 2 question
  A->>M: system + turn 1 + answer 1 + turn 2 question
  M-->>A: answer 2
  A-->>U: answer 2
```

- Toy numbers: system prompt 75 tokens, query 8, answer 12, so a full turn is 20. Call 1 sends 75 + 8 = 83. Call 2 sends 75 + 20 + 8 = 103. Each later call adds 20.

| Call | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| Tokens sent | 83 | 103 | 123 | 143 | 163 | 183 |
| Messages sent | 2 | 4 | 6 | 8 | 10 | 12 |

- Total over six calls: 798 tokens. A model that remembered would need 6 x 83 = 498. The extra 300 tokens are the price of statelessness.
- A flat 83 on every call would mean the history was not resent.
- Code pattern: the user message is appended before the call and the assistant message after it, so an answer is in the history for the next call but not its own. Counting by role mirrors summing token counts per message.

### The context window by hand

- The context window is all the tokens the model can see at once, shared by system prompt, turns, any uploaded document and the reply.

$$
\text{whole turns} = \left\lfloor \frac{\text{window} - \text{fixed part}}{\text{tokens per turn}} \right\rfloor
$$

In words: pay the fixed text first, then divide what is left by the size of a turn and round down.

- Window 200, fixed 75: 200 - 75 = 125 left. 125 / 20 = 6.25, so 6 whole turns with 5 tokens left over (not five, not seven).
- Turn 7 needs 20 and only 5 remain, so trim, summarise or retrieve.
- Sliding window of the last 3 turns (turns 4, 5, 6): 75 + 60 = 135 tokens, flat cost instead of growing.
- A 60-token document leaves 65 tokens, room for only 3 turns. One upload halves the conversation.
- Wrong values: 5 turns means the 5 spare tokens were mistaken for a turn boundary; 7 means the fixed part was forgotten.
- Code pattern: test `used + PER_TURN > WINDOW` before each turn is added; `kept[-3:]` keeps the newest three turns.
- Real windows are far larger and change often; check the provider. The same arithmetic applies.

### What limits the window

- The number of tokens (not top-k). Each model has its own limit.
- The tokens include input, output and system tokens, the provider's built-in background prompts and personal details. Input and output tokens are priced separately.
- Example quoted: a window of 2 million tokens means up to 2 million tokens visible at once. Check the provider for today's value.
- A large window only moves the limit. Cost and latency grow with tokens sent long before the limit.

### Strategies for managing the window

| Strategy | Idea |
| --- | --- |
| Keep key facts as structured state | Store slots, not the whole chat |
| Summarise older turns | A short running summary |
| Sliding window | Keep the last k turns |
| Retrieve relevant turns | Send only past turns that matter |

- The first two were named in the class. The last two were added for this site and not tested on a real model.

### The four conversation patterns

| Pattern | When to use | Example response |
| --- | --- | --- |
| Clarification | Ambiguous or details missing | "Do you mean the mid-semester or the comprehensive exam?" |
| Confirmation | Before an irreversible or costly action | "Submit Assignment 1 now? You cannot edit it afterwards." |
| Graceful fallback | Out of scope or not understood; also the route to escalate | "I cannot handle fee refunds, but Student Services can." |
| Uncertainty-aware response | Low confidence and no supporting evidence | "I could not find this in the course handout; please confirm with the instructor." |

```mermaid
flowchart TD
  U["User request"] --> S{"In scope and<br/>understood?"}
  S -->|"no"| F["Graceful fallback"]
  S -->|"yes"| A{"Ambiguous or<br/>details missing?"}
  A -->|"yes"| C["Clarify"]
  C --> A
  A -->|"no"| E{"Evidence and<br/>confidence enough?"}
  E -->|"no"| UN["Uncertainty-aware reply"]
  E -->|"yes"| X{"Irreversible<br/>or costly?"}
  X -->|"yes"| CF["Confirm, then act"]
  X -->|"no"| R["Answer or act"]
```

- The order is a design choice, not a rule.

### Designing for user intent

| Intent | Response strategy | Example user message |
| --- | --- | --- |
| Informational | Direct, concise answer; cite the source | "What is top_p?" |
| Transactional | Collect required details, confirm, then act | "Register me for the makeup exam." |
| Troubleshooting | Step-by-step guidance; check each result | "I cannot log in to the LMS." |
| Complaint | Acknowledge, apologise, escalate to a human | "This is the third time my query is unanswered!" |
| Out of scope | Brief friendly reply; steer back to scope | "Tell me a joke." |

- Restaurant analogy: asking the special (answer briefly); booking a table (ask party size and time, then act); cold food (apologise, call the manager).
- The intent decides the strategy before any wording is chosen.

### Chapter 3 traps

| Trap | Why it feels right | Fix |
| --- | --- | --- |
| System prompt as a lock | The model usually obeys | Enforce outside the prompt |
| Assuming the model remembers | The chat looks continuous | The application must resend history |
| Counting only the visible chat | It is all you see | System, provider prompts, documents and the reply count |
| Rounding 6.25 to 5 or 7 | Fractions feel loose | Round down for whole turns |
| Skipping confirmation | Acting at once is faster | Confirm before submit, booking or payment |

## Chapter 4: A chat product with memory, and the system behind it

Chapter: [Memory demo and conversation state](/docs/bits/conversational-ai/session-3/memory-demo-and-state).

### The flight scenario

- Turn 1: "Find a flight to Delhi". The assistant offers to compare prices, timings and airlines, asks whether the user is flying from Bengaluru and on which date, and mentions a direct flight of roughly 2 hours 10 minutes.
- In a second chat: "I prefer window seats". It will prioritise window seats.
- Back in the first chat: "Book from Chennai" is read as Chennai to Delhi. Turn 2 gives only the new part. This is multi turn with reference resolution.
- "Book a ticket": the assistant asks one-way or return. That is clarification (a detail is missing) and confirmation (the choice is checked before booking).
- With memory disabled the window-seat preference was not used. After memory was enabled and the preference stated again, the booking request used both direct flights and the window seat. The preference came from memory, not from the request.

```mermaid
sequenceDiagram
    participant U as User
    participant A as Assistant
    U->>A: Find a flight to Delhi
    A-->>U: Flying from Bengaluru? Which date?
    U->>A: From Chennai
    A-->>U: Flights from Chennai to Delhi
    U->>A: Book a ticket
    A-->>U: One-way or return?
```

### The model is stateless; the product is augmented

- An augmented LLM is a language model plus memory plus function or tool calling. A model alone holds only what it learned in training, and can use only what the prompt carries.
- The memory sits outside the model. The kinds of memory and where each is stored come in a later session.
- Nothing in the model's parameters changes when a product "remembers" a preference. The product saves a note and adds it to a later prompt.

```mermaid
flowchart LR
    LLM["Model alone<br/>trained weights only"] --> AUG["Augmented LLM"]
    MEM["Memory"] --> AUG
    TOOLS["Function calling<br/>tool calling"] --> AUG
    AUG --> PROD["Chat product"]
```

### Privacy and control

- Personalisation can be enabled or disabled. The preference stays while personalisation is enabled, and you can clear it.
- Settings show an overview of what the product learned, let you manage and delete saved memories, and remove uploads.
- Short-term memory: what the conversation holds while it runs. Long-term memory: what lasts beyond one conversation. Where each is stored is deferred.
- Providers say stored data is not used for training, but check per product. Names for the feature differ between products.
- Habit: read the preference settings of every model you use.

### Run: memory off and on

| Observation | Memory off | Memory on |
| --- | --- | --- |
| `seat=window` in later contexts | Never | Turn 1, turn 2 and a new chat |
| Long-term store | Empty dictionary | `{'seat': 'window'}` |
| Missing slots after turn 1 | departure, date, time, tickets (four) | Same |
| Missing slots after "From Chennai" | date, time, tickets (three) | Same |
| Slots in a new chat | All empty | All empty |

- State belongs to one chat; memory crosses chats. A new chat still holding Delhi and Chennai would mean state leaked between sessions.
- Code pattern: `remember` does nothing when memory is disabled (the single switch); `build_context` puts recalled memory ahead of the history; the model sees only what the application places in that list.

### From demo to production: the bank chatbot

<Infographic src="/img/bits-conv/s3-demo-to-production-complaints.png" alt="Three complaints about a retail bank assistant: it forgets my account type, replies take 12 seconds, the bill is 3 times the forecast, each with its cause." caption="Read left to right: each card is a complaint in the user's words with its cause underneath. A good notebook demo does not make a good system." />

| Complaint | Cause |
| --- | --- |
| "It forgets my account type" | No managed state; history overflows the context window |
| "Replies take 12 seconds" | Large model on every turn, no streaming, no timeouts |
| "The bill is 3 times the forecast" | Long histories resent every turn, no routing or caching |

- None of the complaints says the answers are wrong. Three weeks after launch, many more problems follow.
- Open questions: how to give a stateless model a memory, and how to handle the token use of a large model.

### Conversation state, memory and context

- **Conversation state:** what the application keeps for the session: history, task, collected fields, identity. It survives between turns. Short-term memory.
- **Slots** for "Book a flight to Delhi": destination (Delhi, filled), departure, date, time and number of tickets (open until given).
- **Memory:** preferences and facts, recalled later. Long-term; works across sessions. The window-seat preference is personalisation and is not part of the conversation.
- **Context:** what the model sees on this call.

| | Context | Conversation state | Memory |
| --- | --- | --- | --- |
| What | Tokens sent on this call | History, task progress, fields, identity | Preferences and facts recalled later |
| Lifetime | Rebuilt every turn | Survives between turns | Across sessions |
| Type | Short-term (this call) | Short-term (this session) | Long-term (across sessions) |

<Infographic src="/img/bits-conv/s3-context-state-memory-flight.png" alt="Three cards, context, conversation state and memory, beside a flight-booking example, turn by turn" caption="Left, the three ideas. Right, the same flight chat turn by turn: read the Context, State and Memory lines in each box and see which one changes." />

- The model API is stateless, so the application decides what to resend on each call.
- Test state, latency and cost before launch, not only answer quality.

### Where the architecture goes next

- The architecture session covers the layers of a production system, context against state, long-term memory and token budgets, the context window and its optimisation, and the workflow router.
- Part A builds the system (demo to production; context, state and memory; state types, turn loop and token budget; layers and request lifecycle; orchestration as workflow, router or agent). Part B chooses and runs models (large against small models, mixture of experts, state-space models, optimisation techniques).
- Continue with [Why architecture and conversation state](/docs/bits/conversational-ai/session-4/architecture-and-conversation-state).

### Chapter 4 traps

| Trap | Why it feels right | Fix |
| --- | --- | --- |
| Thinking the model remembers | The product seems to | The note is outside the model; weights never change |
| Mixing state and memory | Both hold user facts | Ask: should it survive a new chat? |
| Judging by the demo | Every demo answer is right | Test state, latency and cost |
| Memory on by default | It is convenient | A privacy choice: read and delete |
| Booking without all slots | Guessing is quicker | Clarify the missing ones, then confirm |

## Compare tables

### Zero-shot, one-shot, few-shot, CoT, zero-shot CoT

| Property | Zero-shot | One-shot | Few-shot | CoT | Zero-shot CoT |
| --- | --- | --- | --- | --- | --- |
| Examples | 0 | 1 | 2 or more | Examples contain steps | 0 |
| Added text | Instruction | One labelled example | Several labelled examples | Worked steps | "Let's think step by step" |
| Weights change | No | No | No | No | No |
| Best for | Simple tasks | Showing a format | Domain labels, formats | Multi-step reasoning | Cheap reasoning boost |

### Chain-of-thought against tree-of-thought

| | CoT | ToT |
| --- | --- | --- |
| Shape | One chain | Tree of thoughts |
| Calls | One answer | Many calls |
| Key step | Show the steps | Generate, evaluate, prune, expand |
| Search order | Not applicable | BFS or DFS |
| Cost | Medium | High |
| Example | Cafeteria apples | Game of 24 |

### Temperature against top-p

| | Temperature | Top-p |
| --- | --- | --- |
| What it changes | The gaps between all probabilities | Which tokens are allowed |
| Limits the pool | No | Yes |
| Low value | Sharp: top token dominates | Few tokens |
| High value | Flat: unlikely tokens likelier | Many tokens |
| Effect on ranking | None | Drops the tail |
| Advice | Tune one at a time | Tune one at a time |

### Top-p against constrained sampling

| | Top-p | Constrained sampling |
| --- | --- | --- |
| Removes tokens by | Probability (the unlikely tail) | Rule (illegal tokens) |
| Can remove a likely token | No | Yes ("amazing", 0.30) |
| Guarantees format | No | Yes |
| Needs token access | Yes, as a sampling setting | Yes, direct access |

### State, memory and context at a glance

| | State | Memory | Context |
| --- | --- | --- | --- |
| Kept by | Application, per session | Application, across sessions | Built each call |
| Example | destination Delhi | window seat | The prompt |
| Cleared | When the conversation ends | When the user deletes it | Every turn |

## Decision guides

### Choosing a prompting technique

```mermaid
flowchart TB
    S["New task"] --> Q1{"Simple and familiar?"}
    Q1 -->|yes| Z["Zero-shot"]
    Q1 -->|no| Q2{"Wording unclear?"}
    Q2 -->|yes| AP["APE"]
    Q2 -->|no| Q3{"Needs a domain format<br/>or labels?"}
    Q3 -->|yes| FS["Few-shot"]
    Q3 -->|no| Q4{"Multi-step reasoning?"}
    Q4 -->|yes| CT["Chain-of-thought"]
    Q4 -->|"several paths to compare"| TT["Tree-of-thought"]
```

| Situation | Choose | Why |
| --- | --- | --- |
| Translate a sentence, answer an FAQ | Zero-shot | Cheapest, task is familiar |
| Label reviews in your own scheme | Few-shot | Examples fix the labels and format |
| Maths word problem, debugging | CoT, or zero-shot CoT | Steps catch slips |
| Puzzle, planning, many routes | ToT | Compare and prune paths |
| You cannot find good wording | APE | Let an LLM write and score prompts |
| Budget is tight | Zero-shot first, add only what fails | Every example and step costs tokens |

This path is a rule of thumb added for this site; real tasks often combine two techniques.

### Choosing temperature and top-p

| Task | Direction | Note |
| --- | --- | --- |
| Structured output, extraction, translation | Low temperature | Or low top-p alone, not both |
| Email | Low temperature | Predictable text |
| Creative writing | High temperature | Imagination needs many tokens in play |
| Brainstorming | High temperature, large pool | Diverse ideas |
| Need a hard guarantee | Neither | Constrain or validate |

### Choosing a control layer for structured output

| Situation | Choose |
| --- | --- |
| You only have a closed API | Validate (Instructor) or the provider's strict mode |
| You run a local open model | Constrain (Outlines) |
| You need business rules | Validate, whatever else you use |
| You want a half-filled template | Guidance |
| Research with complex constraints | LMQL |

### Choosing a conversation pattern

| Signal | Pattern |
| --- | --- |
| Details missing or ambiguous | Clarification |
| Irreversible or costly step ahead | Confirmation |
| Out of scope, or a human needed | Graceful fallback |
| No evidence, low confidence | Uncertainty-aware response |

## Matching traps

| If you see | Think |
| --- | --- |
| "Let's think step by step" with no examples | Zero-shot CoT; does not prove it beats few-shot CoT |
| Dead end `{10, 13, 13}` | Pruning |
| Top-p 0.8 on 0.50, 0.20, 0.15, 0.08, 0.07 | Three tokens kept, 0.85 is the first total at or above 0.8 |
| "amazing" blocked though it is the most likely | Constrained sampling |
| `days: 90` passes the schema | Business rule needed |
| 0.92 confidence in a payload | Do not act on it alone; ask the user |
| History resent each call | Stateless model |
| 125 / 20 = 6.25 | 6 whole turns |
| "its", "From Chennai" | Reference resolution in a multi-turn chat |
| "One-way or return?" | Clarification and confirmation together |
| New chat with empty slots but a window-seat note | State is per chat; memory crosses chats |
| 12-second replies, 3 times the bill | Large model every turn, no routing or caching |

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> What is the difference between zero-shot, one-shot and few-shot prompts?</summary>

The number of worked examples in the prompt: none, exactly one, or more than one. The task and query stay the same, and no weight changes. In the run, the three prompts held 16, 22 and 34 words, so each example adds cost.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A model answers 27 to the cafeteria question. What is the correct answer and what prompt change helps?</summary>

The correct answer is 9: 23 - 20 = 3, then 3 + 6 = 9. The answer 27 is off by 18. Give a worked example with steps (CoT) or add "Let's think step by step" so that the model writes the steps first.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> Which sentence is added in zero-shot CoT?</summary>

"Let's think step by step". There are no examples.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> In the Game of 24, why is thought C (4 + 9 = 13) pruned?</summary>

It leaves `{10, 13, 13}`, and no combination of those three numbers with plus, minus, times and divide gives 24. The exhaustive check printed `False`. Pruning it saves every later call on that branch.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Of 48 first thoughts in the Game of 24, how many keep 24 reachable, and what does it teach?</summary>

Eight keep 24 reachable and 40 are dead ends. Most of the tree is useless, so a good evaluation that prunes early is what makes ToT efficient. A poor rating that keeps bad branches wastes calls, and one that drops good branches loses the answer.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Why are there 48 first thoughts and not 24?</summary>

Subtraction and division are not symmetric, so `a - b` and `b - a` are different thoughts. There are 12 ordered pairs of numbers, times 4 operators, giving 48.

</details>

<details>
<summary><strong>Q7 (Medium).</strong> Describe the APE pipeline and name three guidelines for its meta-prompt.</summary>

Give an APE model demonstrations; it writes N candidate instructions (10 to 50); each runs on a validation set with the target model; each is scored (for example by accuracy); the best is deployed. Guidelines: define the persona; give 5 to 10 demonstrations; state the criteria (clarity, specificity, output format); ask for diverse candidates; iterate with failure cases.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Choose a technique for translating a sentence, debugging a function and planning a timetable with many clashes.</summary>

Translation is simple and familiar: zero-shot, low cost. Debugging is multi-step reasoning: chain-of-thought, medium cost. The timetable has many constraints and several routes: tree-of-thought, accepting many calls, or one prompt that asks for three approaches and a recommendation if the budget is small. The rule is to match complexity, cost and latency, not to use the strongest technique everywhere.

</details>

<details>
<summary><strong>Q9 (Easy).</strong> What does temperature change, and what does top-p change?</summary>

Temperature reshapes the probabilities of all tokens: low sharpens, high flattens. Top-p cuts the pool to the smallest top set whose running total reaches p, dropping the unlikely tail.

</details>

<details>
<summary><strong>Q10 (Easy).</strong> Tokens have probabilities 0.50, 0.20, 0.15, 0.08 and 0.07. Which does top-p 0.8 keep?</summary>

The running totals are 0.50, 0.70, 0.85. The total first reaches 0.8 at the third token, so the first three are kept. They renormalise to 0.588, 0.235 and 0.176.

</details>

<details>
<summary><strong>Q11 (Medium).</strong> Why is top-p 0.1 risky?</summary>

The top token alone, at 0.50, already reaches 0.1, so only that token remains. The model has no liberty to choose, which is the same as greedy decoding.

</details>

<details>
<summary><strong>Q12 (Medium).</strong> Why do we tune temperature or top-p, not both?</summary>

Both control randomness, but they act differently: temperature reshapes every probability and sets no limit on the pool, while top-p cuts the pool. They interact. In the run, after $T = 1.5$ the flatter distribution needed four tokens to reach 0.8 where top-p 0.8 alone needed three, so the same top-p kept a different pool.

</details>

<details>
<summary><strong>Q13 (Medium).</strong> Why is "age: twenty-two" a problem, and what fixes it?</summary>

A program expects a number, and words break downstream code or force fragile parsing. A schema with `"type": "number"` states the contract. Validation rejects the reply and a retry asks for a number.

</details>

<details>
<summary><strong>Q14 (Medium).</strong> A reply passes the schema but has `days: 90` where the business allows at most 30. Which check catches it?</summary>

The business-rule check. The schema says `days` is an integer and cannot express a limit that the business chooses. The run printed "days must be between 1 and 30, got 90".

</details>

<details>
<summary><strong>Q15 (Medium).</strong> Why is constrained sampling not the same as top-p?</summary>

Both remove tokens, on different grounds. Top-p removes by probability, the unlikely tail. Constrained sampling removes by rule, the illegal tokens, even when they are very likely: "amazing" had the highest probability (0.30) and was blocked.

</details>

<details>
<summary><strong>Q16 (Medium).</strong> In the constrained run, why is the constrained greedy pick `positive`?</summary>

Only three tokens are legal and they hold 0.42 of the mass. Dividing by 0.42 gives `positive` 0.619, `neutral` 0.238 and `negative` 0.143, so `positive` is highest. Free greedy picked `amazing` (0.30), which is not a label.

</details>

<details>
<summary><strong>Q17 (Medium).</strong> Roughly how often does free sampling give an illegal label in that run, and why?</summary>

5825 of 10,000 draws, about 58 per cent. That equals 1 minus 0.42, the mass on illegal tokens. With the constraint the count was 0 at every temperature.

</details>

<details>
<summary><strong>Q18 (Stretch).</strong> You call a closed hosted model and need guaranteed valid JSON. What are your options, and what does each not guarantee?</summary>

You cannot constrain decoding yourself because token probabilities are not exposed, so Outlines is out. You can validate and retry (for example with Instructor), which catches a bad reply after it happens at the price of an extra call. Or you can use the provider's strict structured-output mode, which constrains for you. Either way the format is covered and correctness is not, so check business rules and keep a retry limit and an escalation path.

</details>

<details>
<summary><strong>Q19 (Stretch).</strong> If temperature is 0, do you still need validation?</summary>

Yes. Temperature 0 makes output more repeatable, not valid or correct. Even a model that is 80 to 90 per cent accurate behaves unpredictably in the remaining 10 to 20 per cent, so the output still needs control.

</details>

<details>
<summary><strong>Q20 (Easy).</strong> Name the three message roles and what each carries.</summary>

System carries the developer's rules (persona, scope, format). User carries the user's request. Assistant carries the model's reply, including earlier replies kept as history.

</details>

<details>
<summary><strong>Q21 (Easy).</strong> Which pattern fits "Do you want to book two tickets?" and which "Submit now? You cannot edit afterwards"?</summary>

The first is clarification, since a detail is missing. The second is confirmation, since an irreversible action is next.

</details>

<details>
<summary><strong>Q22 (Medium).</strong> Why does the cost of a chat grow each turn even though each question is short?</summary>

The model is stateless, so the application resends the system prompt and the whole history on every call. In the run each call was 20 tokens larger than the last: 83, 103, 123, up to 183. Six calls sent 798 tokens against 498 if nothing were resent.

</details>

<details>
<summary><strong>Q23 (Medium).</strong> A window holds 200 tokens, the fixed part is 75 and each turn is 20. How many turns fit, and what happens at turn 7?</summary>

200 - 75 = 125, and 125 / 20 = 6.25, so 6 whole turns with 5 tokens left. Turn 7 needs 20 and only 5 remain, so trim, summarise or retrieve.

</details>

<details>
<summary><strong>Q24 (Medium).</strong> What does a 60-token document do to the room for turns in that window?</summary>

It leaves 200 - 75 - 60 = 65 tokens, room for 3 turns (65 divided by 20 is 3.25). One upload halves the conversation.

</details>

<details>
<summary><strong>Q25 (Stretch).</strong> A user writes "this is the third time my query is unanswered". Which intent is this, and which patterns appear in a good reply?</summary>

It is a complaint. A good reply acknowledges and apologises, then escalates to a human. Escalation is the graceful-fallback route, because the assistant cannot resolve the problem alone.

</details>

<details>
<summary><strong>Q26 (Stretch).</strong> Why can a 2-million-token window still run out of room in a chat?</summary>

Everything shares one budget: system prompt, provider prompts, documents, every earlier turn and the reply. A large window only moves the limit. Cost and latency grow with the tokens sent long before the limit.

</details>

<details>
<summary><strong>Q27 (Medium).</strong> In the flight chat, "Find a flight to Delhi" is followed by "From Chennai". What is this, and why does the assistant understand?</summary>

It is a multi-turn conversation with reference resolution. The application sends the earlier turn along with the new one, so "From Chennai" is read as Chennai to Delhi.

</details>

<details>
<summary><strong>Q28 (Medium).</strong> In the memory run, why are the slots empty in a new chat even with memory on?</summary>

Slots are conversation state, which belongs to one chat. Memory stores only the preference, which crosses chats. A new chat starts a fresh booking with empty fields, while the recalled `seat=window` is added to its context.

</details>

<details>
<summary><strong>Q29 (Stretch).</strong> A bank bot gave correct answers in the demo, yet customers complain. Name the three complaints and their causes.</summary>

"It forgets my account type": no managed state and a history that overflows the window. "Replies take 12 seconds": a large model on every turn, with no streaming and no timeouts. "The bill is 3 times the forecast": long histories resent every turn, with no routing or caching.

</details>

<details>
<summary><strong>Q30 (Stretch).</strong> Separate context, conversation state and memory using the flight example.</summary>

The context is the tokens sent on this call, rebuilt every turn. The conversation state is what the application keeps for the session: destination Delhi, departure Chennai, and the other slots. The memory is the window-seat preference, which lasts across sessions and shows up in a new chat that has empty slots.

</details>

## Go deeper

- The papers named in the chapters: Wei et al. (2022) on chain-of-thought, Kojima et al. (2022) on zero-shot CoT, Yao et al. (2023) on tree-of-thought, Zhou et al. (2023) on APE. None was re-opened for this site.
- For response control and constrained sampling: Alammar and Grootendorst (2024), Willard and Louf (2023) and Beurer-Kellner et al. (2023). Not re-opened either.
- Revisit earlier material: [Prompting techniques](/docs/bits/conversational-ai/session-2/prompting-techniques) and [Generation, training and limits](/docs/bits/conversational-ai/session-2/generation-training-and-limits).

## Check yourself

- I can build a zero-, one- and few-shot prompt and say what each costs.
- I can explain CoT, zero-shot CoT, ToT and APE, and choose among them for a task.
- I can follow the Game of 24 by hand, including the pruned thought and the 48, 8 and 40 counts.
- I can work out a top-p cut from cumulative probabilities and say why not to tune it with temperature.
- I can write a JSON schema and separate schema checks from business rules.
- I can say when guide, validate and constrain act, and which library fits an API model or a local model.
- I can compute how many turns fit a window and explain what resending costs.
- I can choose between the four conversation patterns and the five intent strategies.
- I can separate context, conversation state and memory in a flight booking.

## Where to go next

- Back to the chapters: [In-context learning and reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts), [Response control and structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs), [Conversational design patterns](/docs/bits/conversational-ai/session-3/conversational-design-patterns), [Memory demo and conversation state](/docs/bits/conversational-ai/session-3/memory-demo-and-state).
- Next class meeting: [Why architecture and conversation state](/docs/bits/conversational-ai/session-4/architecture-and-conversation-state). Later class meetings have no recording yet.
