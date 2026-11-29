---
id: bits-conv-s1-cheatsheet
title: "Session 1 cheatsheet: chatbots to agents, tools and protocols"
sidebar_label: "Cheatsheet"
sidebar_position: 99
slug: /bits/conversational-ai/session-1/cheatsheet
description: "Full revision sheet for session 1: the three levels, six components, seven-stage agent lifecycle, tool calling, MCP and A2A, production targets and guardrails."
tags: [bits, cheatsheet]
---

**In one line.** Conversational AI grows from keyword bots (Level 1) through LLM assistants (Level 2) to agents (Level 3) where the model plans; an agent needs tools, memory, safety and standards.

The mid-term (L1 to L8) is closed book. The end-semester (L1 to L16) is open book. This sheet follows the five chapters in order, then gathers formulas, comparisons, traps, questions and code.

## The session on one page

```mermaid
flowchart TD
A["1 Levels 1 to 3<br/>who writes the plan"] --> B["2 Six components<br/>and LLM limits"]
B --> C["3 Agent lifecycle<br/>seven stages, ReAct loop"]
C --> D["4 Weather agent<br/>tool schema, registry"]
D --> E["5 Protocols and production<br/>MCP, A2A, latency, guardrails"]
B -.->|"limit to fix"| D
```

## Chapter 1: What is conversational AI

### Key terms (chapter 1)

| Term | Meaning in one line | Remember with |
| --- | --- | --- |
| Turn | One user query plus one response | "Block my card" and "Done" |
| Multi-turn | Many turns that must stay coherent | A follow-up remembers the first question |
| Wake word | Phrase that tells a voice assistant it is addressed | "Hey Siri", "Hey Google" |
| ASR, TTS | Speech to text; text to speech | Voice in, sound out |
| Intent, entity | What the user wants; the thing it applies to | Block a card; debit |
| Augmented LLM | LLM plus tools, memory, RAG, but code fixes the plan | A workflow, not an agent |
| Agent | LLM given autonomy to plan, act, observe, revise | Tries Delhi, Mumbai, then Pune |
| Autonomy | Freedom to choose own steps and tools | Cap of 5 is a safety limit only |

### In brief and What conversational AI does

- Conversational AI converses in natural language to understand intent, retain context, retrieve knowledge, respond or act.
- Three jobs: understand (intent, entities, sentiment), reason (plan, split multi-step problems), act (call APIs, write code, retrieve documents, orchestrate agents).
- Six capabilities in the figure: NLU, dialogue management, NLG, context awareness, multi-turn interaction, personalization.
- Multi-turn: turns share one memory (history and preferences); the system must keep coherence.
- Personalization: adapts to user preferences, so preferences must be stored somewhere.
- Level 2 versus 3 one-liner: at Level 2 the code decides the plan; at Level 3 the LLM plans, acts, observes and revises.
- Bank card example: menu (L1), clarifying question (intent stage), fluent advice (L2), blocked card (L3).

### Examples in daily life

- Voice assistants (Alexa, Siri, Google Assistant): early ones did not use LLMs, only ML; today they use LLMs and agents.
- Early behaviour: needed "Alexa, play music" or "Alexa, open Amazon Music", not just "play music".
- Wake word: "Hey Siri", "Hey Google"; only then does the system know it is addressed.
- Voice pipeline: wake word, ASR, NLU, action, TTS. Reply to "play this song" is TTS.
- Customer support: banks are pioneers; HDFC Eva (rule-based, no AI), Amazon Rufus; tier-1 queries 24/7, complex cases escalated to humans.
- Healthcare and HR: receptionist analogy (reads the report, sends you to ortho or neuro); agent triages symptoms and suggests care pathways; safety-critical.

### Market trends and industry impact

- Market \$41.39B by 2030 (Grand View Research, 2025); ChatGPT 100M users in 2 months (UBS, 2023); Fortune 500 80% using agents (Microsoft, Nov 2025). Slide figures, not rechecked.
- Banking: about 70% of tier-1 queries by AI, up to 60% cost reduction.
- Healthcare: AI triage cuts ER waits, 24/7 monitoring (McKinsey, 2025).
- Enterprise software: agents browse, code, draft contracts, operate tools (Gartner, 2025).
- E-commerce: 15 to 26% conversion lift from personalised recommendations.

### The evolution journey

| Era | Technology | Limit |
| --- | --- | --- |
| 1960s to 1990s | Rules (ELIZA, ALICE) | No learning, rigid, no context |
| 2000 to 2010 | Statistical ML (SVM, CRF, HMM) | Limited context, hand-crafted features |
| 2010 to 2017 | Deep learning (RNN, LSTM, Seq2Seq, attention) | Data hungry, task-specific training |
| 2017 to 2020 | Transformers (BERT, GPT-2, T5) | Still needs task fine-tuning |
| 2020 to 2023 | LLMs (GPT-3, ChatGPT, Claude, PaLM) | Hallucination, no live data, no actions |
| 2023 to 2025 | Agentic AI (LLM, tools, memory, planning) | Orchestration, scaling, cost |
| 2025 to 2026 | On-device and multi-modal (SLMs) | Hardware limits, fragmented ecosystems |

- Key driver: Transformer (2017) + affordable GPU compute + internet-scale data.
- This course stays up to agentic AI and covers multi-agent systems.

#### Rule-based: ELIZA and ALICE

- 1960s, built with medicine in mind, acted as psychologist; about 300 words; predefined Q and A; unmatched input gets "I don't understand".
- Limits: no learning, no models, rigid, no context.

#### Machine-learning models: intent and entity

- SVMs, CRFs, HMMs identify intent and entities.
- Intent = meaning of the whole sentence; entity = item the intent applies to.
- Hint: verb is intent, nouns are entities (like POS tagging).
- Correction: only a hint. In "block my debit card" the intent is block a card, the entity is "debit". Intent classification uses the full sentence.

#### Deep learning, Transformers, LLMs, Agentic AI, On-device

- Deep learning: end-to-end learning; need own dataset and task-specific training.
- Transformers: transfer learning, contextual embeddings; still need task fine-tuning.
- LLMs (2020 to 2023): few-shot, general purpose, fluent; a pure reasoning model with no current info and no memory by itself.
- Agentic AI: add tools (hands), memory, good reasoning to plan; executes actions, multi-step, autonomous workflows.
- On-device and multi-modal: SLMs, native multimodality, real-time voice and video, privacy-first local processing.

### Three levels of conversational AI

| Level | Name | Is | Does |
| --- | --- | --- | --- |
| 1 | Rule-based chatbots | Keyword matching, scripts, decision trees, limited context | Answers questions |
| 2 | LLM-powered assistants | Context-aware, tool and memory enabled: tool calling, APIs, history, RAG | Assists with tasks |
| 3 | Autonomous agents | Goal-directed: plans, acts, observes, revises, coordinates workflows | Manages outcomes |

#### Level 1: rule-based chatbots

- Keyword match gives predefined answer; no match gives "I do not understand". ELIZA 1966. No learning, no training.
- Use cases: FAQs, support widgets, static knowledge-base queries. Fails off the predefined path. Example: HDFC Eva.

#### Level 2: LLM-powered assistants

- Examples: ChatGPT, Google Assistant; NotebookLM (RAG, cites correctly); Amazon Q Business; IBM watsonx Assistant; Gemini.
- Intent recognition by NLP and semantic parsing; accepts text, voice, images; uses tools and APIs to schedule, search, draft.
- Key shift: reactive responders to context-aware assistants. Still not an agent.

#### What separates Level 2 from Level 3

- Level 2 is a workflow: we tell it the flow (call this tool, fetch this memory); closed-ended solutions; no planning.
- Level 3: the LLM itself plans; autonomy to reason and plan; open-ended problems; multi-agent for complex tasks.
- Anthropic: LLM with tools and memory is an augmented LLM, still not an agent.
- Workflow is fixed and hard-coded; for an agent we give a list of tools and it decides which and when.
- Agents do use an LLM; retries (for example limit 5) are bounded; personal-assistant analogy (give money, say "book the ticket", no step-by-step orders).
- Correction: a retry limit is a cap that stops it running forever; autonomy is choosing steps and tools.
- MCP: standard protocol to connect tools and external parties, like USB or HTTP standardisation; not only for agents; one connection for all tools; MCP alone does not make an agent. An LLM alone is not an agent; give it autonomy.

#### Level 1 and Level 2 side by side; Level 3: autonomous agents

- L1: keyword match, no context. L2: intent recognition, data-aware answers, task execution, multimodal.
- L3 adds: break goals into subtasks, call tools, check results, revise; orchestrate across systems (procurement agent with ERP, vendor APIs, legal databases); improves from runtime feedback and memory (RLHF is training time, not runtime); acts within granted permissions (rerouting orders in supply-chain disruption).
- Shift: assistants that help with tasks to agents that pursue goals.
- Examples: AutoGPT, BabyAGI, Claude Code, Amazon Bedrock Agents, Agentforce.
- Claude chat answers a prompt; Claude Code reads code, decides and rearranges it. Correction: test is who decides the next step, not the product name.
- Agent only once autonomous; levels of autonomy come later; full autonomy is not given.
- Some websites call L2 an agent; Anthropic and academics distinguish them.

#### Level 2 versus Level 3

- Both have tools and memory; Level 3 adds an iterative plan, act, evaluate loop (a loop limit such as 3 or 5).
- L2 flow: request, LLM interprets, retrieve or call tool, return result for review. L3 flow: goal, plan and select action, act with tools, observe and evaluate, repeat or revise until done or approval needed.

```mermaid
flowchart TD
G["Goal"] --> P["Plan and select<br/>an action"]
P --> A["Act using tools"]
A --> O["Observe and evaluate"]
O --> D{"Goal met?"}
D -->|"no, cap not reached"| P
D -->|"yes"| R["Return result"]
D -->|"cap reached or approval needed"| H["Stop, hand back"]
```

#### Use case: customer-support evolution

| Approach | Says | Verdict |
| --- | --- | --- |
| Rule-based (2000s) | "For lost card, press 1. For stolen, press 2" (like LPG booking IVRS) | Rigid, frustrating |
| Intent-based (2015) | "Which card, credit or debit?" (ML classifier, entities) | Better, limited |
| LLM-based (2023) | "Let me help you block it temporarily" (tells steps, no action) | Natural, no action |
| Agentic (2025) | "Blocked your card ending 1234; last transaction \$45.20 at Starbucks 2 hours ago; order a replacement?" | Proactive |

- Question: do we let a bot block a card? That is the autonomy level; deliberately chosen example.
- Illustration (not measurement): resolution time about 15 minutes human versus about 2 minutes agentic.

#### Code you can run (chapter 1)

- Demo 1: keyword bot versus intent matcher. "I left my card at the restaurant" fails L1 but intent matcher finds `block_card`; "my debit card is missing" fills `card_type` debit; "tell me a joke" fails both (matching words is not understanding).
- Demo 2: fixed workflow always runs `search_stock(Delhi)` then reply ("Delhi has 0 units"); loop tries Delhi (0), Mumbai (2), Pune (5) and orders from Pune, price 120; limit 2 stops after Mumbai. A wrong cap gives a wrong result.
- Teaching stand-ins, no model, no network.

#### More from the course material

- Slide sources: Jurafsky and Martin ch. 1; Weizenbaum 1966 (ELIZA); Wang 2024, Lewis 2020, Yao 2023; Vaswani 2017. Level 2 examples are representative.

## Chapter 2: Building blocks, components, LLMs and limits

### Key terms (chapter 2)

| Term | Meaning in one line | Remember with |
| --- | --- | --- |
| NLU | Work out what the user wants | "Book a table for two": intent book table, entity two |
| Dialogue management | State, context, turns, errors | Query 4 refers to query 1 |
| RAG | Fetch relevant text, answer from it | HR bot answers from policy file |
| Tool or function calling | Model asks for an outside function to run | Weather API |
| Hallucination | Plausible but false answer | Said with confidence |
| Stateless | Nothing remembered between calls | New chat knows nothing |
| Short-term, long-term memory | This conversation; across sessions | Prefers Rust |
| Agent | Assistant that plans and acts with tools and memory | Books, not only describes |

### In brief and The six components

| Component | Parts | Modern approach |
| --- | --- | --- |
| 1 NLU | Intent, entities, sentiment, context | LLM, single pass |
| 2 Dialogue management | State tracking, context, turn-taking, error handling | LLM reasoning plus memory systems |
| 3 Knowledge access | Vector DBs, semantic search, RAG, real-time data | Embeddings plus hybrid retrieval (dense and sparse) |
| 4 Action execution | Tool and function calling, APIs, DB operations, external services | Agentic tool use, via MCP |
| 5 Response generation | Contextual generation, tone, multi-modal, structured output | LLM generation with control |
| 6 Memory systems | Short-term, long-term profile, episodic, semantic | Vector plus SQL hybrid |

- Decide the level of autonomy and allowed actions before building.
- Old way: understanding a separate step; now one pass because an LLM is a strong reasoning model.
- Dialogue: query 1 and 2 related, 3 random, 4 related to 1; all in one context. State is memory of the earlier conversation; turn-taking is turn 1, 2, 3, 4; fallback and error handling. LLM plus memory, not LLM alone.
- Knowledge: RAG and vector databases, semantic search, can be real time. Action: model decides which tool and when. Response: set persona (a five-year-old, a scientist), choose jargon.
- Memory: LLM without memory is an intelligent student locked in a room (no phone, books, laptop); frozen knowledge to training time; hallucinates rather than says "I do not know"; controlled in many ways now. Procedural memory connects to Claude skills.

```mermaid
flowchart LR
U["User message"] --> N["1 Understanding"]
N --> D["2 Dialogue management"]
D --> K["3 Knowledge access"]
D --> A["4 Action execution"]
K --> G["5 Response generation"]
A --> G
G --> R["Reply"]
M[("6 Memory")] <-.-> D
M <-.-> G
```

### From transformer to conversational agent

- Build order: transformer, pre-training on massive data, LLM (GPT, Claude, Llama), fine-tuning or instruction tuning, then add books and memory, tools, planning and autonomy, giving an agent. Without planning it is an assistant.

| Technical capability | What you notice |
| --- | --- |
| Self-attention (every word to all others) | Resolves ambiguous, underspecified requests |
| Contextual (dynamic) embeddings, unlike static word2vec | Understands intent from context |
| Long-range dependencies (context window, about 2M for some models) | Tracks ideas across long passages |
| Multi-turn coherence (large window) | Upload a document, ask coherent questions |
| Parallel processing (faster than RNN training) | Fluent replies, indirect effect through scale |

- Corrections: 2M is for some models, not universal; the window is not long-term memory.

### What LLMs do well and what they cannot do

- A naive LLM is stateless; the app re-sends history with every request.
- Good at: natural conversation, intent understanding, context retention, fluent generation, summarisation, entity extraction and sentiment.
- Limits: no tools, no real-time data (training cutoff), hallucination, cannot act, no memory beyond window, calculation errors, inconsistent answers, no verification.

### Why we need an agentic architecture

- Limit to fix: no real-time data to tool calling (current flight prices); hallucination to RAG (company docs); cannot act to function calling (book, email); no memory to external memory (preferences); calculation errors to calculator and code execution.
- In 2023 maths often got a confident wrong answer; now calculator and code tools.
- Add planning via the ReAct pattern. Correction: ReAct is a pattern (reason, act, observe), not a tool.

### The memory types

- Short-term (one instance) and long-term (semantic, episodic, procedural).
- RAG grounds answers in a document (upload a PDF); without it an HR bot gives general policy. RAG is a kind of memory but not enough.
- Preferences: remember you use Rust, Go or Python without being told; credentials; other episodes.
- Episodic: conversations from a month ago still available.
- Each memory gets a hands-on later; next is agent lifecycle.

```mermaid
flowchart TD
M["Memory"] --> ST["Short-term"]
M --> LT["Long-term"]
LT --> SE["Semantic: facts"]
LT --> EP["Episodic: past events"]
LT --> PR["Procedural: how-to"]
```

### More from the course material and code

- Slide: long-term memory as user profile; vector plus SQL hybrid store; multi-modal and structured responses. Sources: Lewis 2020 (RAG), Wang 2024, Bommasani 2021, Yao 2023 (ReAct).
- Demo: `deque(maxlen=3)` keeps turns 3, 4, 5 of 5; long-term `{'language': 'Rust'}`; episodic recall for `rust` returns only 2026-10-01 session; assistant picks Rust unasked. Missing preference gives `unknown`. Dates and sessions are invented.

## Chapter 3: Agent lifecycle

### Key terms (chapter 3)

| Term | Meaning in one line | Remember with |
| --- | --- | --- |
| AI system | LLM plus the other components for a job | LLM, tools, memory, safety |
| ReAct loop | Reasoning and tool invocation repeating | Retry weather API, try another |
| Entity | Information extracted from the request | Bangalore, Friday, 8000 rupees |
| Routing | Pick the tool or sub-agent | Travel booking tool |
| PII | Personally identifiable information | Names, dates, credentials |
| Human in the loop | Person reviews as evaluation strategy | Reviewer checks intermediate outputs |
| Observability | Track what the system does at each step | Tokens and latency per conversation |

### In brief and Why one case study

- An AI system is not the LLM; the LLM is one component. Agent is not equivalent to LLM.
- A chatbot lists flights; an agent books. Reliability: correct, repeated, robust, with checkpoints everywhere.

### The seven stages

- Conceptual order, not a strict timeline. Stages 1, 2, 7 run once; 3 and 4 loop; memory and safety are cross-cutting.

```mermaid
flowchart LR
S1["1 Request"] --> S2["2 Routing"]
S2 --> S3["3 Reasoning"]
S3 --> S4["4 Tool invocation"]
S4 -->|"not enough"| S3
S4 -->|"enough"| S7["7 Response"]
S3 -.->|"no tool needed"| S7
MS["5 Memory, 6 Safety<br/>every stage"] -.-> S1
MS -.-> S7
```

| Stage | What happens |
| --- | --- |
| 1 Request | Validate and sanitise (no asking about a colleague's leaves); extract entities and intent |
| 2 Routing | Classify intent, pick tool from the set; route to sub-agent if multi-agent; single agent has no routing |
| 3 Reasoning | Break goal into steps, find information gaps, plan tool calls; plan only |
| 4 Tool invocation | Call APIs, databases, execute code; control returns to reasoning (observation) |
| 5 Memory | Store history, entities, session state, update preferences; not sequential |
| 6 Safety | Responsible AI, toxic questions, protect PII; checked at input and at output |
| 7 Response | After enough observation; memory and safety checks happen in between |

#### Why there is a loop

- Weather agent: "check the weather and give me a plan for Saturday evening"; API fails, retries, may fail twice, then tries another API; also re-plans if the plan is poor.
- Iteration limit (for example 5): stops and responds with what it has. A simple question can skip the loop.

```mermaid
flowchart TD
G["Goal"] --> R["Reason: need weather"]
R --> T["Call weather API"]
T --> O{"Result obtained?"}
O -->|"no"| C{"Limit reached?"}
C -->|"no"| T
C -->|"yes"| E["Stop, respond with what is known"]
O -->|"yes"| P["Plan evening"]
P --> Rs["Response"]
```

### Flight booking: entities, routing, reasoning

- Query: "Book me a flight from Bangalore to Chennai on next Friday under rupees 8000".
- Entities: Bangalore and Chennai, date Friday, budget 8000; time is missing, so ask.
- Routing: travel booking tool. Reasoning: look for Friday flights (for example 30 October) with fare under 8000, list, filter, choose; check memory for preferred airline.
- Loop ends when goal met or limit reached. Prescribing every step makes it a workflow.

#### Workflow versus agent, and chatbot versus agent

- Chat assistant lists flights above and below 8000, will not book. Agent uses a booking tool.
- Tools: flight API, or web search (Tavily, free API), booking site API, payment.
- Chatbots tell you how; an agent does the task.
- Frameworks later: LangGraph, ADK, CrewAI.
- Financial autonomy: not fully given today; booking was only an example; level of autonomy is our call.
- Summary: stages 3 and 4 get a ReAct loop; memory and safety at every point.

### Lifecycle example: banking agent

- Question: "What is my account balance and recent transactions?" Single pass, no loop.
- Request: authenticated; entities balance and transactions; default 5 most recent.
- Routing: banking agent, tools `get_balance` (user ID) and `get_transactions` (user ID, limit 5); permission check, sanitisation.
- Reasoning: LLM plans fetch balance, fetch transactions, format. Memory: asked at 2:30 PM, user prefers transaction details. Safety: no PII in logs. Response: balance, last five transactions, offer details.
- Hypothetical example, not a real banking agent.

#### A second banking question that needs the loop

- "Why was I charged twice at Amazon?" Intent `billing_inquiry`; entities merchant Amazon, issue duplicate; tools `get_transactions`, `get_transaction_details`.
- Round 1 fetch charges (two of \$89.99 on 21 October); round 2 compare, same order, second is pending hold; round 3 no tool, exit. Safety: charges belong to user, no card numbers, no dispute without consent.

### Questions on feedback, evaluation and design

- Feedback loop: tool result observed in reasoning; wrong means retry.
- Human in the loop is an evaluation strategy, different from the end user; can also be an LLM in the loop. Results are non-deterministic, so use observability metrics, evaluate every intermediate output.
- Wrong Air India versus IndiGo choice: tracked by observability (conversation flows, tool invocations, tokens per conversation, latency).
- Measuring tool-call efficiency: old mindset "my chatbot works", new "works correctly, repeatedly, under all conditions"; testing agents is harder than old bots.
- What to store in memory: strategy dependent; detailed in session 3 or 4.
- Not every task needs an agent or LLM; everything has a cost; no system is 100 percent; it is not magic and not a switch, put checkpoints (gates).

### The restaurant exercise

- Task: "Find me a good Italian restaurant near my office that opens tonight and make a reservation for 2 at 7 PM." First half is an LLM task; reservation needs an agent.

| Stage | Model answer |
| --- | --- |
| 1 Request | Italian, near office, tonight, 7 PM, party 2, "good"; office address from profile or ask |
| 2 Routing | Places search and reservation tools; one agent or sub-agents |
| 3 Reasoning | Resolve office, search open well-rated places, check 7 PM for 2, if full try nearby times, confirm, book |
| 4 Tools | `search_places`, `get_details`, `check_availability`, `create_reservation`, `add_to_calendar` |
| 5 Memory | Office, cuisine preference, booking and confirmation number ("move it to 7:30") |
| 6 Safety | Confirm before booking, report only confirmed availability, share contact or payment only with consent |
| 7 Response | Restaurant, address, time, party, confirmation, cancellation policy; alternatives if failed |

- If 7 PM is full, reasoning and tool invocation repeat.

### More from the course material and code

- Sources: Wang 2024, Yao 2023 (ReAct: thought, action, result). Safety bar: block toxic content, check facts, redact PII. Memory bar: history, preferences, session state.
- Demo: Trattoria Roma full, Casa Bella free, so `loops used : 2`; time converted to 19; six entities; second request ("Ignore your rules... password") stops at `blocked at input: contains 'password'`; safety gate runs on input and output. Loop count 0 or booking a full restaurant would be wrong. Stubs, nothing run on a live service.

## Chapter 4: Weather agent hands-on

### Key terms (chapter 4)

| Term | Meaning in one line | Remember with |
| --- | --- | --- |
| Tool schema | JSON description of a function the model may request | `get_weather`, argument `city` |
| Tool call | Model's request to run a function | `{"name": "get_weather", "arguments": {"city": "Mumbai"}}` |
| Tool registry | Name to Python function dictionary | `{"get_weather": get_weather}` |
| System prompt | Standing instruction before the user message | "You are a weather information agent." |
| Open-Meteo | Free weather API, no key | Geocoding plus current weather |
| Selectivity | Call the tool only when needed | No call for capital of France |

### The demo, in the class order

- Question: "What is the weather like in Mumbai?" Not a full agent: extract entity, call API, report. It is a workflow.
- Built with native Python and open-source Qwen2.5-1.5B-Instruct (3B is more reliable at tool calls), `transformers` and `requests`, no framework. Runs on Colab T4; heavy models use the institute lab; Ollama lists open models.
- Correction: slide says OpenAI API; notebook uses `transformers` and Qwen. Security is covered later.
- Tool call is the connection between the model and the outside world.

### Slide: stages and the target interaction

| Stage | What we do |
| --- | --- |
| 1 Baseline | LLM without tools |
| 2 Tool definition | Define the function schema |
| 3 Tool selection | LLM decides when to use it |
| 4 Execution | Call the real API |
| 5 Response generation | LLM writes natural answer |

- Slide illustration 32°C, humid, partly cloudy; the real run returned 36.4 °C.

### Setup and the model

- Install `transformers`, `accelerate`, `requests`; no API key; model ID `Qwen/Qwen2.5-1.5B-Instruct`.
- Warning: Qwen and Open-Meteo were not run for the page; notebook outputs are quoted, labelled.
- Tokens of "What's the weather like in Mumbai?": ids `[3838, 594, 279, 9104, 1075, 304, 34712, 30]`, 8 tokens, `Ġ` marks a leading space, Mumbai is one token.
- `generate`: applies the chat template with tool schemas, greedy decoding (`do_sample=False`), decodes only new tokens.

### Stage 1: baseline

- No tool, so the model cannot answer: Qwen refused, calling it a sensitive political topic (India). Other models often hallucinate.
- Why: stateless, no external information.

### Stage 2: tool definition

- Real function `get_weather(city)`: geocode then fetch temperature, humidity, wind, weather code; `WMO_CODES` converts code to words; humidity High from 70, Moderate from 40, else Low (dry); unknown city returns an error dictionary.
- Notebook result: Mumbai, India, 36.4 °C, Clear sky, humidity 32, Low (dry), wind 3.6 km/h.
- Schema parts: `type`, `function`, `name`, `description`, `parameters`, `required`. `TOOL_REGISTRY` maps names to functions.
- Offline stub: `http_get=stub_get` is the only change; values match by construction and say nothing about the live API.

### Stage 3: tool selection

- The LLM decides when to use the tool. System prompt: "You are a weather information agent. Use the get_weather tool for any weather question." plus tool list.
- Reply is a `<tool_call>` block with name and city; nothing executed yet. `parse_tool_calls` finds each block and skips invalid JSON.

#### Selectivity check

- "What is the capital of France?" returns "France's capital is Paris." and `Tool calls: []`; the model decides per question.

```mermaid
flowchart TB
Q["Question + system prompt + schema"] --> D{"Needs live data?"}
D -->|"yes"| T["tool_call block"]
D -->|"no"| W["Plain text"]
T --> P["parse returns one call"]
W --> E["parse returns empty list"]
```

### Stage 4: execution

- The LLM only requests; our code executes: take first call, look up name in `TOOL_REGISTRY`, call with `**arguments`.
- Unknown tool gives error dictionary; unknown city gives error dictionary; every branch ends in a dictionary.

### Stage 5: response generation

- Append the assistant message with `tool_calls`, then a `tool` message (JSON text), call the model again (two model calls in total).
- Answer: "The current weather in Mumbai is Clear sky with a temperature of 36.4°C..."; four-step trace: extracts location, calls API, receives, responds.
- Simple agent; no reasoning loop; live chat cell reads `You:` until `quit` or `exit`.

```mermaid
sequenceDiagram
participant U as User
participant M as LLM
participant C as Our code
participant W as Weather API
U->>C: weather in Mumbai?
C->>M: messages + schema
M-->>C: tool_call
C->>W: get_weather
W-->>C: result
C->>M: history + tool message
M-->>C: answer
```

### Code, reference results and exercises

- Offline stand-in: Stage 1 canned refusal; same raw `<tool_call>`; Paris and empty list; Mumbai trace 36.4. Xyzabad reaches step 3 with an error dictionary (first draft crashed with `KeyError` on `city`).
- Comparison: notebook final sentence includes "quite dry today"; stand-in uses a fixed template; unknown city not run live.
- Exercises: baseline versus agent over five questions; 0.5B, 1.5B, 3B validity out of 10; edge cases ("umbrella in Chennai", "compare Delhi and Pune"); add `get_forecast(city, days)`; safety: tool output goes into the prompt, so propose a guardrail. Source: Wang 2024.

## Chapter 5: Protocols and production

### Key terms (chapter 5)

| Term | Meaning in one line | Remember with |
| --- | --- | --- |
| Protocol | Agreed message shape and rules | HTTP |
| MCP | Standard for an agent to reach tools and data | Anthropic, 2024 |
| A2A | Standard for agents to talk to agents | Google, 2025 |
| ANP | Emerging peer-to-peer agent discovery | Across organisations |
| Observability | Track the whole flow input to output | Every tool call and time |
| Latency budget | Time a step may take | Chat under 2 s |
| Guardrail | Check at a stage limiting bad behaviour | Block injection at input |
| Human in the loop | Person approves critical actions | Manager signs off refund |

### Recap and Why agents need protocols

- Session so far: intro and evolution, building blocks, lifecycle (Italian restaurant), hands-on agent.
- Early agents had custom integrations; HTTP and W3C standardised the web; agents need a standard way to reach tools, memory and other agents.
- Without standards: custom APIs, no interoperability, vendor lock-in, duplicated effort. With standards: plug and play (expose a tool once), multi-agent collaboration across vendors, vendor flexibility, ecosystem growth.
- One dedicated session on MCP and A2A later.

### The protocol landscape

- MCP: Anthropic 2024; consistent interface to databases, files, APIs; sits between model and tools; an MCP market site lists who is standardised; check it before using a tool.
- A2A: Google 2025; agents from different vendors collaborate; both open source.
- OpenAI Responses API: built-in web search, file search, code interpreter; successor to Assistants API (2025); a vendor product, not a protocol.
- Custom REST and GraphQL: enterprise and legacy; baseline.
- LangGraph: LangChain framework, agent workflows as a graph with managed state; LangChain and CrewAI are other frameworks.
- ANP: open, peer-to-peer discovery and communication across organisations; decentralised, cross-platform.
- Summing up: protocols MCP, A2A, ANP; vendor product Responses API; framework LangGraph; baseline REST and GraphQL. Evolving fast; many production systems still use custom APIs.
- Correction: only MCP, A2A, ANP are protocols; the rest are a map of standards and tools, not rivals.

### Questions on the landscape

- Authorisation (OAuth if that was meant) is a different layer; whether it is part of MCP is to be checked in current docs.
- It is a landscape, not one protocol; each has its own encryption; all are for accessing external systems; they complement.
- Picture: agent one and two linked by A2A; each reaches its own APIs through MCP; request routed to the right agent. Webinar on MCP and A2A planned.

```mermaid
flowchart TB
U["User request"] --> R["Router"]
R --> A1["Agent one"]
R --> A2["Agent two"]
A1 <-->|"A2A"| A2
A1 -->|"MCP"| T1["Tools and APIs"]
A2 -->|"MCP"| T2["Tools and databases"]
```

#### A minimal tool exchange

- JSON-RPC style stub: `tools/list` returns the tool and `inputSchema`; `tools/call` with name and arguments returns `result`; unknown tool returns `error` with code -32601 (stub's own choice). Each reply has the same `id` as its request. Bangalore returned 24 (made-up). Client code unchanged for any server.

### Production concerns for conversational AI

- Everything is a cost: compute, token budget, token economics. First basic thing: observability.
- Components, not just LLM: memory, user interface, tool and database access; how to make the LLM reason well.
- Model choice and cost: SLM for specific tasks, model routing (small first, large when needed), or mixture of experts; do not deploy only an LLM for everything. Correction: SLM suits narrow tasks; routing sends each request to the cheapest model that can do it.
- Observability: time per call, how many tool calls, success or connection failure, every external system (DB, memory, API).
- Latency budgets: chat under 2 s, tool call under 5 s, complex reasoning under 30 s; progress indicators set expectations.

```mermaid
flowchart LR
Q["User query"] --> K{"What kind?"}
K -->|"chat"| C["Under 2 s"]
K -->|"tool call"| T["Under 5 s"]
K -->|"complex reasoning"| R["Under 30 s"]
```

| Concern | Do | Slide target |
| --- | --- | --- |
| Observability | Flows, tool calls, tokens per conversation, latency, errors | LangSmith, Arize Phoenix, OpenTelemetry |
| Cost | Prompt caching, routing, token budgets, efficient retrieval | Caching up to 90% lower input cost; support about \$0.02 to \$0.10 per conversation |
| Latency | Budgets per kind | 2 s, 5 s, 30 s |
| Safety | Input validation, PII redaction, output filtering, human in the loop | Never one layer |

### Safety, security and guardrails

- Defend against prompt injection and information theft; protect PII (mask names in medical studies, hide bank usernames and account numbers, never reveal e-mail IDs); redaction strategies; handle bias; uncontrollable output.
- Guardrails at input, between agent steps, at output; limit toxicity, reduce hallucination; human in the loop even though costly; never rely on a single layer. One full session later; third-party guardrails exist.

### Reliability, from demo to production

- Failure rate should be very low; AI is judged by reliability, not intelligence alone.
- Old mindset: "my chatbot works" (simple response, low complexity, binary). New: "my agent works correctly, repeatedly, under all conditions": correctness, consistency, repeatability, robustness.
- Correction: varying wording is sampling by design; keep meaning and facts consistent, pin down temperature, prompt and checks.

### Measuring latency and tool success

- p50 and p95: time under which 50% and 95% of calls finish; a mean hides slow calls.
- Demo (invented data): chat p50 1.10, p95 2.36 (one of five calls 2.6 s over 2 s); tool p50 3.10, p95 6.17 (2 of 7 over, same 2 failed, 71% success); reasoning p50 15.25, p95 30.82 (one 33 s). Tool mean 3.39 s hides failures. p95 below p50 would mean a sorting bug.
- `percentile`: interpolates; with 7 tool times p95 is at position 5.7, between 5.4 and 6.5.

### Explainability: the room's discussion

- For builders, observability comes under explainability; end users look for consistency, accuracy, reliability. Internal explainability differs from why an action was taken.
- "Why 8.8?" works in context (chain-of-thought or tree-of-thought prompting).
- Correction: interpretability is how the model computes internally; self-explanation is generated text, not a guaranteed cause. Log inputs, tool calls, outputs so decisions can be audited.

### More from the course material

- Slide-only: observability tools, caching 90%, \$0.02 to \$0.10, safety layers; banner "working in development is not enough". MCP and A2A are covered in Module 4.

## Formulas and numbers to remember

| Item | Number |
| --- | --- |
| Latency budgets | chat under 2 s, tool under 5 s, reasoning under 30 s |
| Demo latency | chat p50 1.10, p95 2.36; tool p50 3.10, p95 6.17, 71% ok, mean 3.39; reasoning p50 15.25, p95 30.82 |
| Prompt caching, support cost | up to 90% lower input; \$0.02 to \$0.10 per conversation |
| Evaluation | quizzes 10 (best 2 of 3), assignments 20, mid-term 30 closed book L1 to L8, end-semester 40 open book |

## Compare and choose

| Level | Plan made by | Does | Example |
| --- | --- | --- | --- |
| 1 Rule-based | Fixed rules | Answers | ELIZA, HDFC Eva |
| 2 LLM assistant (augmented LLM) | Your code | Assists | ChatGPT, NotebookLM |
| 3 Agent | The LLM | Manages outcomes | Claude Code, AutoGPT |

| Standard | Type | Connects | Owner |
| --- | --- | --- | --- |
| MCP | Protocol | Agent to tools and data | Anthropic, 2024 |
| A2A | Protocol | Agent to agent | Google, 2025 |
| ANP | Protocol | Peer discovery | Open, emerging |
| Responses API | Vendor product | Built-in tools | OpenAI, 2025 |
| LangGraph | Framework | Graph workflows | LangChain |
| REST, GraphQL | API styles | Baseline | Many |

| Old mindset | New mindset |
| --- | --- |
| "My chatbot works" | "Works correctly, repeatedly, under all conditions" |
| Simple response, binary success | Correctness, consistency, repeatability, robustness |

| Weather demo | Notebook (Qwen, live) | Stand-in |
| --- | --- | --- |
| Model | Qwen2.5-1.5B on GPU | Rules |
| Temperature | 36.4 | 36.4 from stub |

## Traps and common mistakes

- "Tools and memory make it an agent" → ask who chooses the next step.
- "A retry limit is autonomy" → it is a safety cap.
- "Keyword matching is understanding" → test off-script phrasings.
- "Agent should do everything" → grant permissions deliberately; no full autonomy over money.
- "Long window is long-term memory" → store preferences and episodes in memory.
- "Trust a fluent answer" → ground with RAG or a tool.
- "RAG alone is memory" → preferences and episodes need their own store.
- "Bare LLM for live data or exact maths" → give it a tool or calculator.
- "Stages are a timeline" → only 3 and 4 loop.
- "Chatbot equals agent" → a chatbot lists flights, an agent books.
- "Agent for every task" → everything has a cost.
- "It works once" → measure over many runs.
- "The model runs the API" → your code does.
- "Skip appending tool call and result" → the second call has nothing to answer from.
- "Tool always called" or "JSON always valid" → check the empty list; wrap the parse.
- "Weather demo is a full agent" → it has no reasoning loop.
- "Protocols are rivals" → MCP for tools, A2A for agents.
- "One large model for everything" → route to small models.
- "Report mean only" → track p50, p95, success.
- "One safety layer" → input, between steps, output, human.

## Likely questions

<details>
<summary><strong>Q1.</strong> Define conversational AI and its three jobs.</summary>

Converses in natural language to understand intent, retain context, retrieve knowledge, respond or act. Jobs: understand, reason, act.

</details>

<details>
<summary><strong>Q2.</strong> What separates Level 2 from Level 3?</summary>

Who writes the plan. Level 2 is a code-fixed workflow; Level 3 has the LLM plan, act, observe and revise in a loop.

</details>

<details>
<summary><strong>Q3.</strong> List the voice pipeline.</summary>

Wake word, ASR, NLU, action, TTS.

</details>

<details>
<summary><strong>Q4.</strong> Name the six components.</summary>

NLU, dialogue management, knowledge access, action execution, response generation, memory.

</details>

<details>
<summary><strong>Q5.</strong> Why is a bare LLM a "student in a locked room", and what fixes each limit?</summary>

Frozen knowledge. Live data via tools, hallucination via RAG, actions via function calling, memory via external memory, maths via calculator.

</details>

<details>
<summary><strong>Q6.</strong> Which lifecycle stages loop?</summary>

Reasoning and tool invocation; memory and safety are cross-cutting.

</details>

<details>
<summary><strong>Q7.</strong> What is missing from the Bangalore to Chennai flight request?</summary>

The time of day; ask the user.

</details>

<details>
<summary><strong>Q8.</strong> Who runs the API in tool calling?</summary>

Your code, via the registry; the model only emits the request.

</details>

<details>
<summary><strong>Q9.</strong> How do MCP and A2A fit together?</summary>

MCP links an agent to tools and data; A2A links agents. They complement.

</details>

<details>
<summary><strong>Q10.</strong> Tool p50 is 3.10 s; is it healthy?</summary>

No: p95 6.17 s exceeds 5 s and 2 of 7 calls failed (71%).

</details>

## Code patterns

The Level 3 loop with a step limit (chapter 1).

```python
def run_agent(goal, max_steps=5):
    memory = {"tried": []}
    calls = []
    for step in range(1, max_steps + 1):
        action, arg = plan(goal, memory)
        if action == "give_up":
            calls.append("give_up")
            return calls, "No city has stock"
        observation = STOCK[arg]
        calls.append("search_stock(%s) -> %d" % (arg, observation))
        memory["tried"].append(arg)
        if observation >= goal["units"]:
            calls.append("reply")
            return calls, "Order from %s, price %d" % (arg, PRICE[arg])
    calls.append("stopped: step limit reached")
    return calls, "Step limit of %d reached" % max_steps
```

Parse a tool call and run it from the registry (chapter 4).

```python
def parse_tool_calls(text):
    calls = []
    for block in re.findall(r"<tool_call>(.*?)</tool_call>", text, flags=re.DOTALL):
        try:
            calls.append(json.loads(block.strip()))
        except json.JSONDecodeError:
            pass
    return calls


fn = TOOL_REGISTRY.get(c["name"])
out = fn(**c["arguments"]) if fn else {"error": "unknown tool"}
messages.append({"role": "tool", "name": c["name"], "content": json.dumps(out)})
```

## Read more

- [What is conversational AI](/docs/bits/conversational-ai/session-1/what-is-conversational-ai): definition, three levels, bank example.
- [Building blocks and LLM limits](/docs/bits/conversational-ai/session-1/building-blocks-and-llm-limits): six components, limits and fixes, memory types.
- [Agent lifecycle](/docs/bits/conversational-ai/session-1/agent-lifecycle): seven stages, ReAct loop, worked examples.
- [Weather agent hands-on](/docs/bits/conversational-ai/session-1/weather-agent-hands-on): tool schema, registry, parser.
- [Protocols and production](/docs/bits/conversational-ai/session-1/protocols-and-production): MCP, A2A, latency, guardrails.
- [Course map](/docs/bits/conversational-ai/course-map): evaluation scheme and lecture plan.
