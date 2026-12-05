---
id: bits-conv-s4-cheatsheet
title: "Session 4 cheatsheet: architecture, conversation state, context, orchestration and choosing models"
sidebar_label: "99 · Cheatsheet"
sidebar_position: 99
slug: /bits/conversational-ai/session-4/cheatsheet
description: "Full-coverage revision sheet for session 4: why architecture matters, the four kinds of conversation state, the six-step turn loop, token budgets, memory strategies, reference architecture layers, workflow router and agent, model selection, attention and mixture of experts, with decision guides and practice questions."
tags: [bits, cheatsheet, conversational-ai]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** The model forgets everything between calls, so the application keeps four kinds of state in separate stores, rebuilds a budgeted context every turn, hands the turn to the simplest orchestration pattern that works, and picks a model by testing quality, speed, cost, context, privacy and deployment on its own task.

## The session on one page

```mermaid
flowchart TB
  A["1 Why architecture<br/>3 complaints, stateless model,<br/>conversation manager, 4 kinds of state"] --> B["2 State in detail<br/>6-step turn loop, history, task,<br/>profile, runtime metadata"]
  B --> C["3 Context, memory, orchestration<br/>token budget, buffer / window / summary,<br/>7 layers, workflow / router / agent"]
  C --> D["4 Models and MoE<br/>6 criteria, 5 families,<br/>attention, dense vs experts"]
  PRE["Before you start"] -. "background" .-> A
```

Pages: [Before you start](/docs/bits/conversational-ai/session-4/before-you-start), [1 Architecture and state](/docs/bits/conversational-ai/session-4/architecture-and-conversation-state), [2 State and the turn loop](/docs/bits/conversational-ai/session-4/state-and-the-turn-loop), [3 Context, memory, orchestration](/docs/bits/conversational-ai/session-4/context-memory-orchestration), [4 Models and mixture of experts](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts).

## Before you start: the ideas to know

Page: [Before you start](/docs/bits/conversational-ai/session-4/before-you-start).

| Idea | One line | Number to remember |
| --- | --- | --- |
| Stateless | Every call is brand new; the call must carry everything | Call 2 alone carries 1 message; with history it carries 3 |
| Cache and TTL | Fast copy that expires | 30-minute TTL: gone at minute 31, the database copy is not |
| Token budget | Window shared out in percent | 30% of 2,000 is 600; 15% is 300 |
| Slots | Named blanks of a form | 1 of 3 blank means ask for that one |
| Trace and spans | A timed record of one request | Spans 10, 80 and 10 ms make 100 ms |
| Softmax | Scores to shares that sum to 1 | Scores 2, 1, 0 give 0.665, 0.245, 0.090 |
| Weighted average | Mix values by shares | Values 10, 20, 30 mix to 14.25 |
| Parameters | One learned number per connection | $4096 \times 4096 = 16{,}777{,}216$ |
| Sparse, top-k | Use the $k$ best-scored parts | 16 of 64 neurons is 0.25 of the layer |

$$
\text{share}_i = \frac{e^{s_i}}{\sum_j e^{s_j}}
$$

In words: raise $e$ to each score and divide by the total, so shares are positive and sum to 1.

## Chapter 1: Why architecture matters

Chapter: [Why architecture matters](/docs/bits/conversational-ai/session-4/architecture-and-conversation-state).

### Key terms

| Term | Meaning in one line | Remember with |
| --- | --- | --- |
| Stateless | Keeps nothing between calls | Name given one turn earlier is forgotten |
| Context window | Tokens the model can see in one call | Example size 8,096 (real sizes are powers of two, such as 8,192) |
| Conversation manager | Loads state, calls the model, saves state | The clerk's assistant who hands over the file |
| State store | Where state sits: buffer, cache or database | Cache plus database |
| Slot | A field the task needs filled | from, to, date, tickets |
| TTL | Time to live of a cache entry | 30 minutes |
| Dialogue history | What was said | 6 messages after 3 turns |
| Task state | Where we are in the job | Step: collect the reason |
| User profile | Who this is, kept across sessions | Language en-IN |
| Runtime metadata | How the system produced the answer | Trace id, model, latency |
| PII | Personally identifiable information | Email, phone number, name |
| System prompt | Hidden instruction set the model reads before every reply | Versioned: v1, v2, v3 |

### How the topic fits the course

- Module 2 augments the model: connect it to the outside world and give it short-term and long-term memory. That needs the limitations in detail.
- The topic has Part A (building the system: why architecture, context, state and memory, state types, turn loop, token budget, layers, request lifecycle, orchestration) and Part B (choosing and running models: selection, landscape, attention, mixture of experts, state-space models, small models and routing; precision, KV cache, GPU memory; latency, cost, self-hosting; reliability).
- Learning objectives: describe the layers and trace a request; tell context, state and memory apart and assemble context within a budget; choose workflow, router or agent loop; evaluate models on quality, latency, reliability and cost; design a reference architecture.
- Course map used in class: Module 1 (L1 agents, L2 models and prompting, L3 architecture), Module 2 (L4 tools, L5 memory, L6 embeddings and vector databases, L7 and L8 retrieval), Module 3 (L9 planning, L10 multi-agent orchestration, L11 evaluation and cost), Module 4 (L12 security, L13 deployment, L14 MCP, L15 and L16 ethics). L3 is the map: each box is opened later.

### Three complaints that a demo hides

<Infographic src="/img/bits-conv/s4-arch-three-complaints.png" alt="Three cards headed It forgets my account type, Replies take 12 seconds and Bill is 3 times the forecast, each with a one-line cause underneath." caption="Each card is a user complaint, with the engineering cause underneath." />

| What the user says | Cause | Fixed later by |
| --- | --- | --- |
| "It forgets my account type" | No managed state; history overflows the window | State stores, history strategies, a token budget |
| "Replies take 12 seconds" | Large model every turn, no streaming, no timeouts | Streaming, model tiers, timeouts |
| "Bill is 3 times the forecast" | Long histories resent, no routing, no caching | Routing, caching, history limits |

- A good notebook demo does not make a good system. None of the three complaints says an answer was wrong.
- Latency grows as the window fills. Streaming sends the reply as produced; a timeout gives up on a slow call.
- Token economics: every token sent and received costs money. The keyword is redundant data resent every turn. Routing sends easy questions to a small model; caching keeps small copies of repeated work.
- Long-term memory stops you resending your name, your style or an uploaded PDF each time.
- "Three times" is a toy number. Large windows are about 1 to 2 million tokens, not 12 million.
- Trap: an unlisted fourth complaint will come. The three are examples, not the full list.

### Context, conversation state and memory

<Infographic src="/img/bits-conv/s4-state-context-vs-state-vs-memory.png" alt="Three cards on the left, Context, Conversation state and Memory, each listing what it holds, its lifetime and its type. On the right a flight-booking example in three stages." caption="Compare the cards with the three stages: the same booking has different context, state and memory at each stage." />

| | Context | Conversation state | Memory |
| --- | --- | --- | --- |
| Holds | Tokens sent on this call | History, task progress, fields, identity, kept by the application for the session | Preferences and facts, recalled later |
| Lifetime | Rebuilt every turn | Survives between turns | Across sessions |
| Limit | Window, cost, latency | Storage and expiry | Consent and privacy |
| Type | Short-term (this call) | Short-term (this session) | Long-term (across sessions) |

Flight example:

1. Turn 1, "I want to book a flight to Delhi": context is instructions plus this message; state is destination Delhi, departure unknown; memory holds window seat.
2. Turn 2, "From Chennai, tomorrow": context adds earlier turns; state is Delhi, Chennai, tomorrow; the preference is used if relevant.
3. New conversation, "Book another flight": context is instructions, message and recalled memory; state is a new booking with empty fields; memory returns window seat.

- In words: context is what one call carries, state is what the application keeps for the conversation, memory is what survives into the next one.
- A model cannot be the base of an application as it is, because applications must remember earlier conversations and personal details.

### Stateless model, stateful system

<Infographic src="/img/bits-conv/s4-state-stateless-model-stateful-system.png" alt="A flow from a user message through a conversation manager to an LLM, then to a reply, with a state store below the manager and load and save arrows." caption="Top row: one turn. The load and save arrows are the memory the model lacks." />

1. The user message arrives at the conversation manager.
2. The manager **loads** state from the state store.
3. It sends the model everything needed.
4. The model replies and the manager **saves** the updated state.

- Each call must carry everything the model needs: instructions, state, retrieved text, recent turns.
- Without memory the model forgets a name given one turn earlier.
- The model is replaceable (Claude Sonnet, Fable, Gemini, GPT, Llama, Qwen). The state store is the product's memory.
- Personalisation switch = the user-facing control for this memory.
- Printed: bare calls each see 1 message; manager turn 2 sends 3 messages; 4 messages stored after two turns; a swapped model sees 5.

### Why state lives outside the model

<Infographic src="/img/bits-conv/s4-state-why-outside-model.png" alt="A user connects to a load balancer, which fans out to three stateless servers, one of which calls an LLM API. A box below lists the shared state stores: cache, database and logs." caption="Whichever server answers, it reads and writes the same shared stores." />

- Model APIs are stateless; each call sees only its messages.
- Application servers are stateless too, so any server can handle the next turn and servers can be added freely.
- State goes in shared stores: cache, database, logs. Every request carries a session id.
- Benefits: resume after a crash or device switch, audit every decision, scale horizontally.
- Slots: the pre-designed fields a task needs (from, to, date, tickets); they are where extracted entities are stored. A missing slot makes the system ask.
- Printed: three servers served one chat, 3 history entries, all four slots filled by server 3; server-9 confirms the same booking; a new session starts with all four missing.

### The four kinds of conversation state

<Infographic src="/img/bits-conv/s4-state-what-and-where.png" alt="A table with four rows, Dialogue history, Task state, User profile and Runtime metadata, and columns for purpose, examples, store and lifetime." caption="The lifetime column is what forces four different stores." />

| Kind | What it is | Store | Lifetime |
| --- | --- | --- | --- |
| Dialogue history | What was said | Cache plus database | The session |
| Task state | Where we are in this job | Database | Until the task completes |
| User profile | Who this is | Database (long-term memory) | Long-lived |
| Runtime metadata | How the answer was produced | Logs and traces | The audit period |

- Why four: one blob means you cannot delete a user's history without deleting their booking, nor keep audit logs without the chat text.
- Principle: keep state outside the model so conversations can be resumed, audited and scaled across servers.
- Printed: with one blob, erasing the chat text leaves `None`; with four stores the booking and the trace `t-5c9a` survive.

### Product documents (as described in class)

- Chat product memory page: when memory is on, the assistant can remember relevant preferences and details; it does not retain every detail; it decides what is relevant; memory can change; review under settings, personalisation, memory, and delete what you wish; turning memory off does not delete past chats.
- Model API conversation-state guide: create a conversation, then every request names it by id; each message has a role and content; the same pattern works with open models such as Ollama.

```text
conversation = client.conversations.create()
client.responses.create(model=..., input=[{"role": "user", "content": "..."}], conversation=conversation.id)
```

- Not run: needs an account and key. Check the current guide.

### Reader questions on state

- Agent events and chat history: history is stored once rather than resent; events the model must see next sit in the history as tool messages; traces of the same events are runtime metadata in logs.
- A new session loses the earlier chat unless long-term memory is on; keeping state also cuts tokens.

### Worked example: three turns of a course assistant

<Infographic src="/img/bits-conv/s4-state-after-turn-3.png" alt="The three turns in a box on top and four boxes below: dialogue history, task state, user profile and runtime metadata, with a banner about a server restart." caption="Each box is one kind of state with its store in the heading. The banner is the payoff." />

| Record | Store | Values after turn 3 |
| --- | --- | --- |
| Dialogue history | Cache plus database | 6 messages (3 user, 3 assistant); cache TTL 30 minutes renewed |
| Task state | Database | Intent register makeup exam; slots course and exam; step collect reason |
| User profile | Database | Language en-IN, tier M.Tech WILP, store-history consent true; unchanged this turn |
| Runtime metadata | Traces | Trace `t-5c9a`, prompt version 12, 1,240 input tokens, 58 output tokens, 820 ms, no personal data |

- A prompt version records which system prompt produced which answer.
- If the server restarts, any server reloads the four records and asks for the reason.
- Printed: cache 6 messages, database 6 rows, step `collect_reason`; after 31 idle minutes the cache returns `None` and the database rebuilds all 6 messages.
- Trap: TTL is "time to live", not "time to leave".

### Chapter 1 traps

| Trap | Instead |
| --- | --- |
| Treating the model as the memory | Keep state in a store and send what is needed |
| One blob for all state | Split by lifetime |
| State in the application server | Shared stores plus a session id |
| Judging a system by its demo | Plan for latency, cost and forgetting before launch |
| Personal data in logs | Mask before it reaches the trace |

## Chapter 2: State in detail and the turn loop

Chapter: [State in detail and the turn loop](/docs/bits/conversational-ai/session-4/state-and-the-turn-loop).

### Key terms

| Term | Meaning | Example |
| --- | --- | --- |
| Session id | Names the conversation, same every turn | `s-81f2` |
| Trace id | Names one turn, new every turn | `t-5c9a` |
| Role | Who a message is from: system, user, assistant, tool | `{"role": "user", ...}` |
| Reference resolution | What "he" or "that exam" points to | "he" is Ram |
| Intent | The action the user wants done (a verb) | Register a makeup exam |
| Slots | The entities (nouns) the action needs | Course, exam, reason |
| Pruning | Dropping old turns to fit | Keep the last 6 |
| Pending confirmation | System asked "shall I go ahead?" | `true` |
| Guardrails | Security mechanisms that keep personal data from being saved or shown | Built into some models |
| Privacy by design | Collect and show as little personal data as possible | Consent flag first |
| Span | One timed step in a trace | `llm.chat`, 550 ms |
| Observability | Seeing what the system did from its records | Trace of a turn |

### Questions after the worked example

- Retention: the dialogue history is short-term; once the session closes it goes. A new chat is a fresh context. With personalisation off, nothing from session one is used in session two.
- Memory does not store every sentence verbatim: products summarise and remember main entities (nouns, places, names, organisations).
- What is stored is governed by personalisation and memory settings and the product's own rules, not by a sentence typed in chat.
- Task state is extracted by the language model itself, with no separate intent or entity model. Intent is the action (verb); slots are the nouns.
- The conversation manager orchestrates each state on every turn. PII such as an email is kept out by guardrails; some models filter personal names by default, but test on your own data and filter documents before upload.

### The six steps of every turn

<Infographic src="/img/bits-conv/s4-state-per-turn-loop.png" alt="Six boxes in a row: receive, load, build prompt, generate, update, log, with the course assistant at turn 3 underneath." caption="Blue pair gets ready, yellow pair calls the model, green pair saves." />

| Step | Group | Reads or writes |
| --- | --- | --- |
| 1 Receive | Get ready | Message and session id; creates a new trace id |
| 2 Load | Get ready | History, task state, profile |
| 3 Build the prompt | Call the model | System prompt, profile, recent history, task state |
| 4 Generate | Call the model | Calls the model, and tools if needed |
| 5 Update | Save | Appends the turn, updates slots and step (the system's state, not the model) |
| 6 Log | Save | Model, version, tokens, latency |

- Profile effect: with personalisation on, a profile that says Python makes a code request come back in Python unless you say Java.
- Pruning example: of 40 turns, old ones are deleted and only recent ones kept.
- Turn 3 replay: receive "Yes, the mid-sem one", session `s-81f2`, trace `t-5c9a`; load (step `collect_exam`, language English); prompt of system plus last six turns plus task JSON; generate fills `exam = mid-sem`; update sets `step = collect_reason`; log 1,240 input, 58 output, 820 ms.
- Printed: 7 messages in the prompt, history length 6.
- Update after the call, so a failed call leaves the stores unchanged.

### Dialogue history

<Infographic src="/img/bits-conv/s4-state-dialogue-history.png" alt="Three bullets on dialogue history, a message list with roles system, user, assistant and tool, and three ways to shrink a history." caption="The list is in conversation order; the three boxes are the ways to cope when it outgrows the window." />

- An ordered transcript stored as a message list; each message has a role and content.
- Roles: `system` (persona, "You are a course assistant"), `user` (the query), `assistant` (the reply), `tool` (a tool name such as `exam_calendar` and its result).
- Why keep it: reference resolution ("Ram went to Bangalore. He ..."; "that exam" is the mid-sem).
- Where: a cache for the active session (short-term, fast), a database for the durable transcript (long-term).
- When it grows (even a 2-million-token window fills; a 1,000-token one fills in a few turns):

| Strategy | What it does | How it can fail |
| --- | --- | --- |
| Sliding window | Keep the last k turns | Loses an old fact |
| Summarise | Replace old turns with a running summary (750 tokens to about 100) | Summary can drop a fact |
| Retrieve | Embed past turns, fetch the relevant ones | Depends on ranking and k |

Printed (35 turns, 290 words):

| Strategy | Words | Keeps the course code? |
| --- | --- | --- |
| Last 6 turns | 51 | No |
| Summary plus last 6 | 67 | Yes |
| Retrieve top 2 plus last 6 | 65 | No |
| Retrieve top 3 plus last 6 | 70 | Yes |

- Retrieval scores: turn 1 scored 0.442, turn 0 scored 0.33, turn 2 (the answer) 0.301. The turn with the answer ranked third.
- No strategy is free. Test on your own questions.

### Task state

<Infographic src="/img/bits-conv/s4-state-task-state.png" alt="Dialogue state tracking is intent plus slots plus the current step. A JSON task state and a flow from collect slots through confirm and execute to done." caption="Slots are collected until none is missing, then confirm, execute, done. A no sends it back." />

- Classic dialogue state tracking: intent plus slots plus current step. Explicit, not inferred from history, so the flow is reliable, resumable and testable.
- Fields: `intent` (`register_makeup_exam`), `step` (`confirm`), `slots` (course, exam, reason), `pending_confirmation` (`true`), `expires_at` (task expires if the user leaves).
- Paper form analogy: title is the intent, fields are slots (blanks not yet filled), the step is progress. To ask "what is missing?" look at the form, not the transcript.
- Printed: after turn 3, `reason: [blank]`, step `collect_reason`; after the reason, `medical` and step `confirm`; a check at time 2000 against `expires_at` 1800 prints `True`.

### User profile

<Infographic src="/img/bits-conv/s4-state-user-profile.png" alt="An example profile record with consent flags, and four cards: consent first, minimise, erase on request, never in logs." caption="The consent flags decide what the system may do; the cards are the rules that follow." />

- Stable facts and preferences that persist across sessions (what personalisation switches on); personal data kept long.
- Why: personalisation (language, level) and access control (tier, permissions).
- Load selectively: only fields relevant to this turn go into the prompt, after checking consent. Fewer tokens, lower cost.
- Example flags: store history true, personalise true, analytics false (analytics false means no consent to analytics use).
- Privacy by design: 1 consent first, 2 minimise, 3 erase on request, 4 never in logs.
- Printed: the model gets only `{"language": "en-IN"}`; four fields held and not sent (`consent`, `preferences`, `tier`, `user_id`); with personalisation off, `{}`. Mask turns an email into `<email>` and a ten-digit phone into `<phone>`; real systems need a proper PII detector.

### Runtime metadata

<Infographic src="/img/bits-conv/s4-state-runtime-metadata.png" alt="A table of trace attributes and a waterfall of one trace over 820 ms with spans for load state, retrieve docs, llm chat with a tool call inside, and save state plus log." caption="The top bar is the whole turn; the longest inner bar is the model call." />

- Operational data about each turn, not conversation content, for engineers and auditors: debug failures, track cost and latency, reproduce answers, satisfy audits.
- Standard: OpenTelemetry (its generative-AI conventions were in Development status).

| Attribute | Example |
| --- | --- |
| `trace_id` | `t-5c9a...` |
| `gen_ai.request.model` | a model name |
| `prompt_version` | `course-assist v12` |
| `gen_ai.usage.input_tokens` | 1240 |
| `gen_ai.usage.output_tokens` | 58 |
| `latency_ms` | 820 |

- One trace per turn, one span per step: `load_state`, `retrieve_docs`, `llm.chat` (longest; `exam_calendar` tool call inside), `save_state` plus log. Together 820 ms.
- Printed illustration: 60, 130, 550 and 80 ms. Only the 820 ms total is from the example.

### Chapter 2 traps

| Trap | Instead |
| --- | --- |
| Inferring task state from the transcript each turn | Keep an explicit record: intent, slots, step |
| Sending the whole profile | Check consent, load only needed fields |
| Trusting a fixed window | Combine with summary or retrieval, and test |
| Message text in the trace | Keep operational data, mask personal data |
| Mixing session id and trace id | Session id per conversation, trace id per turn |

## Chapter 3: Context, memory and orchestration

Chapter: [Context, memory and orchestration](/docs/bits/conversational-ai/session-4/context-memory-orchestration).

### Key terms

| Term | Meaning | Example |
| --- | --- | --- |
| Token budget | Window shared between prompt parts | 300 of 1,000 for retrieved knowledge |
| Conversation buffer | Whole history in every prompt | Turn 12 sends turns 1 to 12 |
| Windowed buffer | Only the last $k$ turns, first in first out | $k = 4$ drops turn 1 at turn 5 |
| Conversation summary | A second model keeps a short summary | 500 tokens become 50 |
| Orchestrator | Decides the next step | Workflow, router or agent loop |
| Workflow | Fixed steps, fixed input and output, no agent | Classify, then fill a template |
| Router | Sends each task to the model or path that suits it | Billing to the billing path |
| Agent loop | The LLM picks the next action repeatedly | Plan, act, observe, repeat |

### Output tokens

- Output (58) smaller than input is not a rule. Sizes depend on the application. The "answer style: concise" preference makes the model write fewer tokens, and output tokens cost more than input tokens, so concise lowers the bill. The point is the shape, not the number.
- Printed (toy prices \$3 and \$15 per million): 200 in and 580 out costs \$0.00930; 200 in and 58 out costs \$0.00147; output is 93.5% of the long bill.

$$
\text{cost} = \frac{\text{in} \times \text{price}_\text{in} + \text{out} \times \text{price}_\text{out}}{1{,}000{,}000}
$$

In words: tokens times price per million, summed for input and output.

### The token budget

<Infographic src="/img/bits-conv/s4-context-token-budget.png" alt="Bar chart of the token budget: system prompt and policies 10 percent, task state and summary 10 percent, retrieved knowledge 30 percent, recent turns 30 percent, user message 5 percent, reserved for output 15 percent." caption="Retrieved knowledge and recent turns take 30 percent each; the user message takes 5 percent." />

| Part | Share | Tokens of 1,000 |
| --- | --- | --- |
| System prompt and policies | 10% | 100 |
| Task state and summary | 10% | 100 |
| Retrieved knowledge | 30% | 300 |
| Recent turns | 30% | 300 |
| User message | 5% | 50 |
| Reserved for output | 15% | 150 |
| Total | 100% | 1,000 |

- Every token costs money and latency. Decide what is mandatory, what is trimmed, what is fetched on demand.
- The split is illustrative. Tune on your own evaluation set. Window sizes range from 10,000 to 2 million.
- In words: the reply needs its own share before you pack the input.
- Printed packer: wanted 1,000 but room for input is 850 (1,000 less 150). Trim order: retrieved knowledge 410 to 300 (-110), recent turns 330 to 300 (-30), task state 130 to 120 (-10). System prompt (90) and user message (40) untouched. Total 850 + 150 = 1,000.
- A floor stops one part being cut below its own share.
- Correction: retrieved knowledge is 300 tokens, not 30.

### Memory strategies

- **Conversation buffer.** Whole history every turn. Simplest, no loss inside the window, but the prompt grows until the product asks for a new session. Older products hit this often; today summarisation and filtering work behind the screen and windows are growing.
- **Windowed buffer.** Last $k$ turns, first in first out. A fact from turn 1 is gone by turn 4 (with $k = 3$).
- **Conversation summary.** All earlier turns summarised (500 tokens to about 50).

<Infographic src="/img/bits-conv/s4-memory-strategies-tokens.png" alt="Line chart of history tokens for turns 1 to 12: full buffer rises to 1800, window of last 4 turns flattens at 600, rolling summary flattens near 400, with a pros and cons table." caption="The full-buffer line climbs every turn; the window and the summary go flat." />

| Memory type | Pros | Cons |
| --- | --- | --- |
| Buffer | Simplest; no loss inside the window | More tokens, slower, needs a large context |
| Windowed buffer | Small prompts; no loss over last k turns | Only last k turns; no compression |
| Summary | Whole history in few tokens; long chats work | Extra LLM call per turn; depends on summary quality |

Printed (150 tokens per turn, window of 4, summary near 400, read off the chart):

| Turn | Full | Window | Summary |
| --- | --- | --- | --- |
| 4 | 600 | 600 | 400 |
| 12 | 1,800 | 600 | 400 |
| Total over 12 turns | 11,700 | 6,300 | 4,550 |

- With a window of 3, the order number from turn 1 is visible at turn 3 and gone at turn 4. The full buffer keeps it.
- Tip: keep key facts as structured state so a summary cannot drop them.
- The token count hides the extra model call per turn of the summary strategy.
- Memory is covered in detail in L5. "L4", "L5" are course lecture numbers, not class meeting numbers.

### Reference architecture: layers

<Infographic src="/img/bits-conv/s4-architecture-layers.png" alt="Seven stacked layers from channels at the top to state and memory stores at the bottom, with a cross-cutting column listing guardrails, observability and evaluation, and security and governance." caption="A message enters at the channels; state and memory stores are at the bottom." />

| Layer | Job |
| --- | --- |
| Channels | Web page, mobile app, WhatsApp, voice |
| API gateway | Authentication, rate limits, session id, streaming |
| Conversation manager | Must exist; loads and saves history, task, personalisation, metadata; assembles context each turn |
| Orchestrator | Divides the work; workflow, router or agent loop; decides the next step |
| LLM layer | Which LLM answers, with prompts and structured outputs |
| Tools and retrieval | APIs, databases, retrieval (L4, L6 to L8) |
| State and memory stores | Session cache, database, vector store (L5) |
| Cross-cutting | Guardrails (L12), observability and evaluation (L11, L13), security and governance (L15 to L16) |

- Each layer has one job, so a channel, model or store can be swapped without rewriting the rest.
- The slide's eight-step request lifecycle was not presented in class, so it is not covered.

### Orchestration: workflow, router, agent loop

<Infographic src="/img/bits-conv/s4-orchestration-table.png" alt="Table comparing workflow, router and agent loop by how each works, what it is best for, and what to watch out for." caption="Read the last column first: the risk tells you when not to use the pattern." />

| | Workflow | Router | Agent loop |
| --- | --- | --- | --- |
| How it works | Fixed steps, fixed input and output; LLM fills slots or drafts text | Picks the flow or model, like a project manager | LLM chooses the next action repeatedly |
| Best for | Regulated, form-like tasks with a clear goal | Many request types behind one entry point | Open-ended, multi-step problems |
| Watch out | Rigid when requests vary | Misrouting; keep a fallback | Cost and latency vary; harder to test |

- Key takeaway: not every application needs an agent. Using one for every task costs latency and tokens. Rule: start with the simplest pattern that meets the requirement, add autonomy only where the task varies.
- Printed: workflow 2 calls, 450 in, 90 out, \$0.00270; agent loop 5 calls, 4,200 in, 600 out, \$0.02160; 8.0 times the workflow, because each call resends the growing context.
- Anthropic's article contrasts fixed-path workflows with agents; the word "workflow" is older.

<Infographic src="/img/bits-conv/s4-workflow-patterns.png" alt="Six cards naming the common LLM workflow patterns: prompt chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer, agent loop." caption="Six names for now; each gets its own chapter later." />

| Pattern | One line |
| --- | --- |
| Prompt chaining | Output of one call feeds the next |
| Routing | Classify, then send to a specialised path |
| Parallelisation | Independent calls at once, then merge |
| Orchestrator-workers | A lead LLM splits and delegates |
| Evaluator-optimiser | One drafts, another critiques, repeat |
| Agent loop | Plan, act with tools, observe, repeat |

### Architecture questions

- Capability levels (plain LLM, agent) answer how capable a system is; workflow, router and agent answer how the orchestrator picks the next step. Any level needs an orchestrator. This reading is the site's own.
- A plan an LLM produces for a task with unknown steps is stored as task state, in the "task state and summary" bucket. A workflow has fixed steps.
- One LLM or several: a single LLM can do intent classification and entity recognition and store results; with several, an orchestrator sits above them and assigns jobs. Design choice.
- How a router decides (rules or otherwise) is a design choice, covered in L10.
- Deferred: tools and function calling ([Function calling and JSON schema](/docs/bits/conversational-ai/session-5/function-calling)), memory (L5, taught in session 6: [Short-term memory and long-term memory](/docs/bits/conversational-ai/session-6/memory-types)), vector databases (L6), planning and orchestration (L9, L10).

### Chapter 3 traps

| Trap | Instead |
| --- | --- |
| Equal share for every part | Give most room to retrieved text and recent turns; tune on your own set |
| Forgetting the output reserve | Subtract it before packing, or the reply is cut off |
| Sending the whole history forever | Window or summary, plus structured key facts |
| Trusting a summary to keep every detail | Store key facts separately |
| An agent for every task | Workflow first, router when requests vary, agent only if open-ended |

## Chapter 4: Choosing models and mixture of experts

Chapter: [Choosing models and mixture of experts](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts).

### Key terms

| Term | Meaning | Example |
| --- | --- | --- |
| Dense | Every weight active for every token | 31B dense runs all 31B |
| Mixture of experts (MoE) | Feed-forward part split into experts; a router picks some per token | 1 of 4 experts |
| Router (gating network) | Small network inside the model scoring experts per token | Not an agent |
| SLM | Small language model, up to 15 billion parameters | Gemma, Ministral, Phi |
| SSM | State space model; no attention; RNN family | Mamba, Jamba |
| Query, key, value | Roles of a token in attention | Q asks, K is matched, V carries content |
| Parameter or weight | One learned number | 100 million weights |
| TTFT | Time to first token | Quick for a FAQ bot |
| MMLU-Pro | Multiple-choice exam benchmark (Massive Multitask Language Understanding), not "multimodality" | 89 to 92% for frontier |

### Choosing a model: six criteria

1. **Task quality** on your own evaluation set, not only public benchmarks.
2. **Latency**: time to first token and tokens per second; a FAQ bot must answer fast.
3. **Cost**: price per input and output token at your volume; budget or open-source only.
4. **Context length** your system needs.
5. **Privacy and residency**: where data goes and how it is controlled; contractual and regulatory limits.
6. **Deployment**: self-host an open-weight model or use a proprietary managed API.

- In words: a model that fails one filter is out, whatever its benchmark score.
- Chat products show the problem: Claude tiers (Sonnet, Fable, Haiku), many GPT versions, many Gemini models.
- Part B themes: landscape, architectures and routing (this chapter); precision, KV cache, GPU memory; costing, latency, self-hosting, reliability (later meetings).

### The landscape, October 2026

<Infographic src="/img/bits-conv/s4-models-landscape.png" alt="Table of five model families as of October 2026: frontier APIs, open mixture-of-experts, open dense transformers, small language models of up to 15 billion parameters, and hybrid state space or linear attention models." caption="Read the first column down, then compare MMLU-Pro and price: higher scores cost more." />

| Family | Examples | Scores and prices (as printed) | Notes |
| --- | --- | --- | --- |
| Frontier APIs | GPT Astra, GPT 6.1, Claude Opus, Gemini | About 1M context; 89 to 92%; input \$2 to \$10, output \$10 to \$50 per million | Architecture undisclosed; hard reasoning, agents, coding; check prices monthly |
| Open mixture of experts | DeepSeek, Qwen, GLM, Kimi K3 | 87 to 89%; from \$0.30 in and \$1.20 out per million | Competitive with frontier, far cheaper |
| Open dense | Gemma, Qwen, Llama | Ordinary LLMs | A family can appear in several rows; the row follows size |
| SLM | Gemma, Ministral, Phi (Phi-4) | Small context | Edge and mobile; can act as the router among LLMs |
| Hybrid SSM or linear attention | Mamba, Jamba; Qwen 3.5 (DeltaNet layer) | 78 to 87% | Open only so far; keep some attention layers; no big transformer stack |

- Dense LLMs, MoE and SLMs are all attention-based transformers; MoE evolved from the same kind of model.
- SSMs: research into smaller models led back to the RNN family (recurrent neural network, the sequence model before transformers). Quadratic attention cost and state space maths come in a later class.
- Corrections: the SLM limit is 15 billion, not 15 million; the hybrid row is 78 to 87%, not 70 to 87.

### Attention in four steps

<Infographic src="/img/bits-conv/s4-models-attention-formula.png" alt="Self-attention explained with query, key and value roles, the scaled dot-product formula, and four steps: score, scale, normalise, aggregate." caption="Formula first, then the four steps left to right." />

$$
\text{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d_k}}\right) V
$$

In words: score every pair of tokens, shrink the scores, turn each row into percentages, and use them to mix the value vectors. Here $d_k$ is the width of the key vectors.

| Step | Operation | Why |
| --- | --- | --- |
| 1 Score | $QK^{\top}$, an $n \times n$ matrix | Raw relevance |
| 2 Scale | Divide by $\sqrt{d_k}$ | Stops the softmax saturating at large $d_k$ |
| 3 Normalise | Softmax over each row | Probabilities between 0 and 1 |
| 4 Aggregate | Multiply by $V$ | Weighted sum, a context-aware output |

- Query: what am I looking for. Key: what do I contain. Value: what information do I have.
- Same Q, K and V in LLMs, SLMs and MoE.
- Hand example ("the" is (1, 0), "cat" (0, 1), "sat" (1, 1)): row for "the" is (1, 0, 1); scaled by $\sqrt{2} \approx 1.414$ it is (0.707, 0, 0.707); softmax gives (0.401, 0.198, 0.401); aggregate gives (0.802, 0.599).
- Printed: score rows (1, 0, 1), (0, 1, 1), (1, 1, 2); rows sum to 1. Biggest weight without and with scaling: $d_k = 4$ 0.304 against 0.204; $d_k = 64$ 1.000 against 0.461; $d_k = 1024$ 1.000 against 0.567.
- The demo uses the embeddings as Q, K and V; real models use three learned projections.

### Parameters and where they sit

- "100 million parameters" means 100 million learnable weights, not 100 million training items.
- Q, K and V matrices are large (for example $4096 \times 4096$), several sets because of several heads. Each layer also has a feed-forward network; about 60 to 70 percent of the parameters sit there.
- Printed for $d = 4096$: one matrix 16,777,216 weights; four attention matrices 67,108,864; feed-forward (4096 to 16384 to 4096) 134,217,728; feed-forward share 0.667. The four-times-wide feed-forward is an assumption.

### Mixture of experts

<Infographic src="/img/bits-conv/s3-models-moe-figures.png" alt="Left: the transformer architecture with the feed-forward blocks boxed. Right: a standard decoder block next to a mixture-of-experts block where the feed-forward network is replaced by a router and several experts." caption="Only the feed-forward part changes." />

- Everything else is the same (input, positional encoding, multi-head attention, layer normalisation). Only the feed-forward layer is cut into experts.
- Toy example: 64 neurons in four sets of 16; one expert runs, so 16 of 64, a quarter. Real models pick top-$k$ ($k = 2$ in Mixtral, 8 in DeepSeek-V3).
- The router is trained in training; at inference it applies what it learned. Which neurons suit which query emerges in training; "number expert" is an intuition, not a promise.
- Routing step: score every expert with a small linear layer, keep the top $k$, softmax over the kept scores, add the chosen outputs using those weights.
- Repeats at every decoder block; each layer chooses its own expert per token.
- Printed toy: ten tokens split 4, 3, 1, 2 over four experts (uneven, hence balancing in training); 256 expert weights stored, 64 active, fraction 0.25.

$$
\text{compute saving} = 1 - \frac{\text{active}}{\text{total}} = 1 - \frac{37}{671} = 94.5\%
$$

In words: DeepSeek-V3 has 671B parameters, picks the top 8 of 256 routed experts plus 1 shared expert, and uses 37B (5.5%) per token.

- Memory does not shrink: all 671B stay loaded, about 671 GB in FP8 (one byte per weight), rounded to 700 GB on the slide. The 37B sets speed; the 671B sets how many GPUs you need.
- You cannot know in advance which experts a token needs, so every expert stays in memory.
- Weights are updated only in training (gradient descent). In use there is only a forward pass; MoE saves multiplications in the forward pass and in the training backward pass.

$$
w_\text{new} = w_\text{old} - \eta \, \frac{\partial L}{\partial w}
$$

In words: nudge each weight against the direction in which the error grows. A neuron computes $y = ax + b$, one multiplication and one addition; the output $y$ is its activation. A weight is stored; an activation is computed per token.

### Questions on mixture of experts

| Question | Answer |
| --- | --- |
| Is only one expert active at a time? | In the toy, one per layer; real models use top-$k$ |
| Is MoE different only in the feed-forward layer? | Yes |
| Is MoE a kind of SLM? | Not by definition: SLM is about size, MoE is about the feed-forward layer; both can apply |
| Are Claude and GPT MoE or dense? | Architecture undisclosed; certainly not SLM or SSM |
| Is the router an agent? | No. It is a gate inside one model; the orchestration router picks models or paths |
| Does MoE need less memory? | No, only less compute per token |

### Chapter 4 traps

| Trap | Instead |
| --- | --- |
| Choosing by a public benchmark alone | Build your own evaluation set; check latency and cost at your volume |
| Calling Claude or GPT dense | Say "undisclosed" |
| Reading "37B active" as a 37B model | Active sets speed; total (671B) sets memory |
| Mixing the two routers | Gate inside a model against a model-or-path chooser |
| Applying a training idea to inference | Weights change only in training |

## Compare tables

### Context, state and memory

See the table in chapter 1 above: context is one call, state is one session, memory is across sessions.

### The four kinds of state

| | Dialogue history | Task state | User profile | Runtime metadata |
| --- | --- | --- | --- | --- |
| Question it answers | What was said | Where the job stands | Who this is | How the answer was made |
| Store | Cache plus database | Database | Database | Logs and traces |
| Lifetime | Session | Until the task completes | Long-lived | Audit period |
| Personal data in it | Chat text | Slots | Yes | Must be masked out |
| Example | 6 messages | Step `collect_reason` | Language en-IN | 820 ms |

### Buffer, window and summary

| | Buffer | Window | Summary |
| --- | --- | --- | --- |
| History sent at turn 12 (150 per turn) | 1,800 | 600 | About 400 |
| Loses | Nothing inside the window | Everything older than $k$ turns | Detail the summary drops |
| Extra cost | Growing prompt | None | One more model call per turn |

### Workflow, router and agent

| | Workflow | Router | Agent loop |
| --- | --- | --- | --- |
| Who decides the path | The designer | The router, among known paths | The LLM, at run time |
| Calls (toy example) | 2 | Not measured | 5 |
| Cost and latency | Lowest | Low | Highest and variable |
| Testing | Easiest | Test routes and fallback | Hardest |

### Dense, MoE, SLM and SSM

| | Dense | MoE | SLM | SSM or hybrid |
| --- | --- | --- | --- | --- |
| Uses attention | Yes | Yes | Yes | No in pure form; hybrids keep some attention layers |
| Weights active per token | All | Only the routed experts | All | No experts |
| Memory | All weights | All experts stored | Fewer than 15B parameters | Not covered in this session |
| Typical use | General LLM | Competitive open models at low prices | Edge, mobile, routing | Research, open releases |
| MMLU-Pro (as printed) | Frontier APIs 89 to 92% | 87 to 89% | Small context window | 78 to 87% |

## Decision guides

### Choosing a model

1. Write the task and build a small evaluation set from your own conversations.
2. Filter by privacy and residency, then deployment (managed API or self-hosted open weights).
3. Filter by context length and by the latency your users accept (time to first token, tokens per second).
4. Shortlist from the families: frontier for hard reasoning, agents and coding; open MoE for strong and cheap; small models for edge, mobile and routing.
5. Test the shortlist on your set. Check price per input and output token at your volume.
6. Remember MoE saves compute, not memory, and check prices again whenever a vendor releases a new model.

### Choosing an orchestration pattern

| If the task is | Use |
| --- | --- |
| Closed, deterministic, form-like | Workflow |
| Many request types behind one entry | Router (with a fallback) |
| Open, with unknown steps | Agent loop |
| One task split into independent parts | Parallelisation or orchestrator-workers |
| Needs a draft checked and improved | Evaluator-optimiser |

Always start with the simplest and add autonomy only where the task varies.

### Choosing a history strategy

| If | Use |
| --- | --- |
| Chats are short and the window is large | Buffer |
| Only recent turns matter | Window |
| Long chats, early facts matter | Summary, with key facts as structured state |
| The needed fact is far back and findable by meaning | Retrieval, tested for k |

## Matching traps

| Symptom | Likely cause | First fix |
| --- | --- | --- |
| Bot asks the user's name twice | No managed state, or the history was not loaded | Load and save state around every call |
| Next turn reaches a server that knows nothing | State kept in the server | Shared stores and a session id |
| Delete chat also deletes the booking | One blob for all state | Four stores by lifetime |
| Reply cut off | No output reserve | Subtract the reserve first |
| Bill grows each turn | Whole history resent | Window, summary, caching |
| Course code lost in a long chat | Window or top-2 retrieval | Summary, structured state, test k |
| Slow replies | Large model, no streaming | Model tiers, streaming, timeouts |
| Agent too slow and costly | Agent for a fixed task | Workflow |
| MoE model needs many GPUs | Total, not active, parameters set memory | Plan memory for all experts |

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> What are the three complaints a demo hides, and one cause each?</summary>

It forgets my account type (no managed state), replies take 12 seconds (a large model every turn, no streaming) and the bill is 3 times the forecast (long histories resent, no routing, no caching).

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why is the model replaceable but the state store is not?</summary>

The model keeps nothing, so a different model can read the same loaded state. The store holds the product's memory, and replacing it loses the conversations.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> Name the four kinds of conversation state and the store of each.</summary>

Dialogue history (cache plus database), task state (database), user profile (database, long-term) and runtime metadata (logs and traces).

</details>

<details>
<summary><strong>Q4 (Easy).</strong> What is the difference between a session id and a trace id?</summary>

The session id names the whole conversation and is the same every turn. The trace id names one turn and is new every turn.

</details>

<details>
<summary><strong>Q5 (Easy).</strong> List the six steps of a turn.</summary>

Receive, load, build the prompt, generate, update, log.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> A cache with a 30-minute TTL is read after 31 idle minutes. What does a restarted server do?</summary>

The cache returns nothing. The server rebuilds the history from the database transcript (6 messages in the example), loads the task state, and asks the next question, the reason.

</details>

<details>
<summary><strong>Q7 (Medium).</strong> Why does one blob for all state fail a request to delete the chat text?</summary>

It has one key and one lifetime, so deleting the text deletes the booking and the audit trace too. Four stores let you delete one and keep the others.

</details>

<details>
<summary><strong>Q8 (Medium).</strong> Why can servers be added freely when the model is stateless?</summary>

Each request carries a session id and every server loads state from shared stores. No server holds anything another lacks.

</details>

<details>
<summary><strong>Q9 (Medium).</strong> In "Ram went to Bangalore. He took a train", what resolves "he", and which state supports it?</summary>

Reference resolution links "he" to Ram. The dialogue history, kept in order, lets the model do it for "that exam" too.

</details>

<details>
<summary><strong>Q10 (Medium).</strong> Is intent a noun or a verb? What are slots?</summary>

Intent is the action wanted (a verb, "register a makeup exam"). Slots are the nouns the action needs: course, exam and reason.

</details>

<details>
<summary><strong>Q11 (Medium).</strong> A profile holds six fields. The turn needs only the language and the user turned personalisation off. What is sent?</summary>

Nothing. Consent is checked first, so the result is `{}`. With consent, only the language field is sent and the other fields are held back.

</details>

<details>
<summary><strong>Q12 (Medium).</strong> Spans of 60, 130, 550 and 80 ms make one turn. How long is it, and where do you look to speed it up?</summary>

$60 + 130 + 550 + 80 = 820$ ms. The 550 ms model call, `llm.chat`, is the largest.

</details>

<details>
<summary><strong>Q13 (Stretch).</strong> Retrieval with the top 2 turns missed the course code and the top 3 found it. What does that teach?</summary>

Two turns that talk about the code scored above the turn that states it (0.442 and 0.33 against 0.301). Retrieval ranks by similarity, not by usefulness, so pick k by testing real questions and weigh each extra turn against its token cost.

</details>

<details>
<summary><strong>Q14 (Easy).</strong> A 1,000-token window: how many tokens for retrieved knowledge, recent turns and output?</summary>

300, 300 and 150.

</details>

<details>
<summary><strong>Q15 (Medium).</strong> A prompt wants 1,000 tokens in a 1,000-token window with a 150-token reserve. How much must go?</summary>

Room for input is $1000 - 150 = 850$, so 150 tokens must go. The packer cut 110, 30 and 10 from retrieved knowledge, recent turns and task state, and left the system prompt and user message whole.

</details>

<details>
<summary><strong>Q16 (Medium).</strong> With 150 tokens per turn, how many history tokens do a full buffer and a window of 4 send at turn 10?</summary>

Full: $10 \times 150 = 1{,}500$. Window: $4 \times 150 = 600$.

</details>

<details>
<summary><strong>Q17 (Medium).</strong> Does a summary always use fewer model calls than the buffer?</summary>

No. The prompt shrinks (500 tokens to 50), but writing the summary is a second model call, so it takes two calls per turn against one. The saving is prompt size.

</details>

<details>
<summary><strong>Q18 (Medium).</strong> A tool always asks for name, then amount, then confirmation. Which orchestration pattern, and why?</summary>

A workflow. The steps and inputs are fixed, so there is nothing for an agent to decide, and an agent would add cost and be harder to test.

</details>

<details>
<summary><strong>Q19 (Stretch).</strong> With prices of \$3 and \$15 per million, a call has 200 tokens in and 580 out. What share of the bill is output, and what does a 58-token answer save?</summary>

Input costs \$0.0006 and output \$0.0087, so the bill is \$0.0093 and output is 93.5%. With 58 tokens out the bill is \$0.00147, a saving of about 84%. Toy prices.

</details>

<details>
<summary><strong>Q20 (Stretch).</strong> Why does the agent loop cost 8.0 times the workflow in the toy example?</summary>

It makes 5 calls instead of 2, and each call resends the growing context, so input rises to 4,200 tokens against 450, and output to 600 against 90.

</details>

<details>
<summary><strong>Q21 (Easy).</strong> Name the six model selection criteria.</summary>

Task quality on your own set, latency, cost, context length, privacy and residency, and deployment.

</details>

<details>
<summary><strong>Q22 (Easy).</strong> What does "100 million parameters" mean?</summary>

100 million learnable weights. It does not describe the training data size.

</details>

<details>
<summary><strong>Q23 (Medium).</strong> A small language model has how many parameters, and what is it good for?</summary>

Up to 15 billion. It suits edge and mobile devices, and it can act as the router that picks among several larger models.

</details>

<details>
<summary><strong>Q24 (Medium).</strong> The raw score row for "the" is (1, 0, 1). What are the weights after scaling and softmax?</summary>

Scaling by $\sqrt{2}$ gives (0.707, 0, 0.707); softmax gives (0.401, 0.198, 0.401), which sum to 1.

</details>

<details>
<summary><strong>Q25 (Medium).</strong> Why scale by $\sqrt{d_k}$?</summary>

Without it, at $d_k = 64$ the biggest weight was 1.000, so one key took all the attention. With scaling it was 0.461. Scaling stops the softmax saturating.

</details>

<details>
<summary><strong>Q26 (Medium).</strong> A feed-forward layer has 64 neurons in 4 experts and uses 1 per token. How many neurons are active?</summary>

16 of 64, a quarter.

</details>

<details>
<summary><strong>Q27 (Medium).</strong> A MoE model has 671B parameters and 37B active. Which number sets the memory, and which the compute?</summary>

The 671B sets memory (about 671 GB in 8-bit form), because every expert is loaded. The 37B sets compute per token, a saving of about 94.5%.

</details>

<details>
<summary><strong>Q28 (Stretch).</strong> A friend says a MoE is cheaper to run because it updates fewer weights per token. What is wrong?</summary>

Weights are updated only in training. Running a trained model is a forward pass with no updates. A MoE is cheaper because the forward pass multiplies fewer weights per token. Memory is not saved.

</details>

<details>
<summary><strong>Q29 (Stretch).</strong> Is the router in a MoE the same as the router in orchestration?</summary>

No. The MoE router is a gating network inside one model that sends tokens to feed-forward experts. The orchestration router assigns a whole task to a model or path. They share only a name.

</details>

<details>
<summary><strong>Q30 (Stretch).</strong> Why call the architecture of a frontier model "undisclosed" rather than dense?</summary>

The vendors do not publish it. It may be dense or a mixture of experts. It is certainly not a small model or a state space model, but beyond that nobody outside the vendor knows.

</details>

## Where to go next

- Revision order: [Before you start](/docs/bits/conversational-ai/session-4/before-you-start), then the four chapters.
- Next, in session 5: [Efficient models and model tiering](/docs/bits/conversational-ai/session-5/efficient-models), [Quantisation, KV cache and paged attention](/docs/bits/conversational-ai/session-5/quantization-and-kv-cache), [Token economics and self-hosting](/docs/bits/conversational-ai/session-5/token-economics), [Function calling and JSON schema](/docs/bits/conversational-ai/session-5/function-calling) and [ReAct and production agents](/docs/bits/conversational-ai/session-5/react-agents). Memory follows in session 6 ([Short-term memory and long-term memory](/docs/bits/conversational-ai/session-6/memory-types)). Revision sheet: [Session 5 cheatsheet](/docs/bits/conversational-ai/session-5/cheatsheet).
