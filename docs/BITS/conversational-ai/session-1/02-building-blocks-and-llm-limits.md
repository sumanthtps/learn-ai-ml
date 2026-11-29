---
id: bits-conv-s1-building-blocks
title: "Building blocks: components, LLMs and their limits"
sidebar_label: "2 · Building blocks and LLM limits"
sidebar_position: 2
slug: /bits/conversational-ai/session-1/building-blocks-and-llm-limits
description: "The six components of a conversational system, how a transformer becomes an agent, what LLMs do well and badly, and why agents add tools, memory and retrieval."
tags: [bits, conversational-ai]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** A conversational system needs six components (understanding, dialogue, knowledge, action, response, memory); an LLM covers some of them by itself, and the gaps (no live data, no actions, no memory, made-up facts) are why we wrap it in an agent.

:::tip Before you start
- Read [what is conversational AI](/docs/bits/conversational-ai/session-1/what-is-conversational-ai) first: this chapter builds on its levels of conversational systems.
- Reading time: about 20 minutes, plus 3 minutes for the memory demo.
- After this chapter you can name the six components and their modern implementation, explain why a bare LLM is an "intelligent student locked in a room", list its strengths and limits, match each limit to its fix, and tell short-term, semantic, episodic and procedural memory apart.
:::

## In brief

- **Six components**: understanding, dialogue management, knowledge access, action execution, response generation and memory.
- **Modern shortcut**: an LLM does understanding, dialogue and response generation in a single pass, so we no longer build them as separate modules.
- **Everyday picture**: a bare LLM is an intelligent student locked in a room with no books, no phone and no laptop. He answers only from what he learned.
- **Limits**: frozen knowledge, hallucination, no actions, no memory, weak arithmetic, inconsistent answers, no fact checking.
- **Fix**: augment the LLM with tools, RAG, function calling, external memory and a calculator or code runner. An LLM plus planning, tools and memory becomes an agent.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| NLU (natural language understanding) | Working out what the user wants | "Book a table for two" has the intent book table and the entity two |
| Dialogue management | Keeping track of the conversation: state, context, turns, errors | Query 4 refers back to query 1 |
| RAG (retrieval-augmented generation) | Fetching relevant text and answering from it | An HR bot answering from your company policy file |
| Tool or function calling | The model asks for an outside function to be run | A weather API call |
| Hallucination | A confident answer that is plausible but false | A made-up fact stated without doubt |
| Stateless | Nothing is remembered between calls unless you resend it | A new chat window knows nothing |
| Short-term memory | What was said in this conversation | The last few turns |
| Long-term memory | What persists across sessions: semantic, episodic, procedural | "This user programs in Rust" |
| Agent | An assistant that also plans and acts using tools and memory | Books the appointment, not only describes it |

## The six components

- **Level of autonomy**: before building, decide what level of autonomy the agent gets and what kind of actions it may take.
- **Heading of this part**: building blocks for an AI agent, conversational AI components and their limits.
- **Six components are required**: these are the components an AI system needs.
- **Starting point**: the very first slide of the course showed the first one, that the AI has to understand natural language.
- **Old and new**: understanding used to be done as a separate step. Nowadays LLMs work in a single pass, so we do not do it separately.
- **Why a single pass works**: an LLM is a very good reasoning model.
- **Slide summary**, split over three slides:

| Component | Role | Parts | Modern approach |
| --- | --- | --- | --- |
| 1. Natural language understanding | Understand what the user wants | Intent classification, entity extraction, sentiment analysis, context understanding | LLM-based, single pass |
| 2. Dialogue management | Manage conversation flow | State tracking, context maintenance, turn-taking, error handling | LLM reasoning plus memory systems |
| 3. Knowledge access | Retrieve relevant information | Vector databases, semantic search, RAG, real-time data access | Embeddings plus hybrid retrieval |
| 4. Action execution | Take actions on behalf of the user | Tool and function calling, API integrations, database operations, external service invocation | Agentic tool use |
| 5. Response generation | Generate natural responses | Contextual generation, personality and tone, multi-modal output, structured responses | LLM generation with control |
| 6. Memory systems | Remember user context | Short-term (conversation), long-term (user profile), episodic, semantic | Vector plus SQL hybrid |

Here is how a user message passes through the six components.

```mermaid
flowchart LR
U["User message"] --> N["1 Understanding<br/>intent, entities,<br/>sentiment"]
N --> D["2 Dialogue<br/>management<br/>state, turns, errors"]
D --> K["3 Knowledge access<br/>RAG, search"]
D --> A["4 Action execution<br/>tools, APIs"]
K --> G["5 Response<br/>generation"]
A --> G
G --> R["Reply"]
M[("6 Memory<br/>short-term and<br/>long-term")]
M <-.-> D
M <-.-> G
```

**Figure: memory sits beside the flow and is read and written by the other components.**

### 1. Natural language understanding

- **Done by the LLM itself**: it does intent classification by itself, plus entity extraction, sentiment and context understanding. This is the modern approach.

### 2. Dialogue management

- **The LLM manages the dialogue**: you converse with it.
- **Example with a chat assistant in one session**:
  - you ask query 1 and the assistant responds;
  - you ask query 2, which may be related to query 1, and it responds;
  - query 3 might be unrelated, a random question;
  - query 4 is again related to query 1.
  - All four belong to one context, and the assistant has to manage that conversation.
- **State tracking**: it has to remember the first conversation even at query 4.
  - When you stop and come back to the same session, it remembers what you chatted about.
  - State is the memory of what happened in the previous conversation.
- **Context maintenance**: it has to maintain the context.
- **Turn-taking**: query 1 is turn 1, then turn 2, turn 3, turn 4.
  - The second session returns to what turn-taking means.
- **Fallback and error handling**: how to handle errors.
- **Why learn it anyway**: with an LLM we do not build these separately, but if you build your own system you should know what has to happen inside a conversation.
- **Who does it**: an LLM with good reasoning, plus memory systems, does all of this. (LLM plus memory systems, not the LLM alone.)
- **Level of detail**: this is the high-level view. Each component is covered in detail in the coming sessions.

### 3. Knowledge access

- **How knowledge access happens**: we use a RAG system and vector databases.
- **Retrieval**: relevant content is retrieved using semantic search, and this can also happen in real time.
- **Embeddings and hybrid retrieval**: hybrid means both dense and sparse search.

### 4. Action execution

- **What it covers**: if you want the LLM to execute an action: tool and function calling, API integrations, database operations, external services.
- **MCP**: nowadays this happens through MCP, a protocol.
- **Agentic tool use**: we give the model a bunch of tools and the model decides which tool to use, and when.

### 5. Response generation

- **Goal**: any AI system should answer in good natural language, whether formal, funny or friendly. We can control the way the response comes.
- **Personality and tone**: set the personality, for example answer a five-year-old, a scientist or a finance person, and decide what jargon to use.
- **Why we can**: LLM generation comes with response control.

### 6. Memory systems

- **Without memory, an LLM is an intelligent student locked in a room.** The word "intelligent" is chosen carefully.
  - Imagine he has all his learned knowledge.
  - He has no phone, no communication with anyone, no books, no laptop, no external connection.
  - Whatever you ask, he answers from what he learned on his own.
- **Frozen knowledge**: an LLM is very similar. It always has frozen knowledge, up to the time it was trained.
- **Rule to remember**: whenever you look at an LLM, remember the intelligent student locked in a room. He can answer only what he has learned so far.
- **Hallucination, the funny quality**:
  - even when it does not know the answer, it does not say "I do not know";
  - it answers one way or another, and very smartly;
  - three or four years back this was a big problem: wrong answers given very confidently.
  - Hallucinations are now controlled in many ways.
- **How we give memory and access to books**:
  - a short-term memory;
  - a long-term memory, which is episodic, semantic or procedural.
- **Procedural memory and skills**: procedural memory connects to Claude skills. Such tools have built-in skills, and we can add our own.
- **Where this sits**: these are the Conversational AI components, spread over three slides, six components in all.

## From transformer to conversational agent

<Infographic src="/img/bits-conv/s1-blocks-transformer-to-agent.png" alt="Pipeline from transformer to pre-training to LLM to fine-tuning to tools, memory and planning to conversational agent, with four technical capabilities mapped to four effects on conversations" caption="Read the top row left to right for the pipeline, then the two columns for how each internal capability shows up in conversation." />

- **Reading the figure**: the top row is the build order (transformer, pre-training, LLM, fine-tuning, tools plus memory plus planning, agent); the left column is what the transformer can do internally and the right column is what you notice as a user.

- **Building the system**: to make a conversational AI system we need an LLM.
- **How LLMs are made**: LLMs are built from transformers.
  - On the transformer we do pre-training on massive data.
  - A transformer trained on a very large amount of data becomes an LLM: GPT, Claude, Llama or any other model.
- **Fine-tuning**: pre-training alone is not sufficient, so we do fine-tuning or instruction tuning. This is detailed later.
- **Still not enough**: the fine-tuned model is the intelligent student in a closed room.
  - You give it extra books and memory.
  - You give it planning, which is reasoning, and autonomy.
  - Then it becomes a conversational agent.
- **Assistant versus agent**: without this planning it is called an assistant, not an agent.

The build order: transformer, pre-training, fine-tuning, then augmentation.

```mermaid
flowchart LR
T["Transformer"] --> P["Pre-training<br/>on massive data"]
P --> L["LLM<br/>GPT, Claude, Llama"]
L --> F["Fine-tuning or<br/>instruction tuning"]
F --> I["The intelligent student<br/>in a closed room"]
I --> Au["Add books and memory,<br/>tools, planning"]
Au --> Ag["Conversational agent"]
I -.->|"without planning"| As["Assistant"]
```

**Figure: what has to be added before a fine-tuned model becomes an agent.**

### Technical capabilities and what they give a conversation

- **Self-attention**: it relates every word to all the others in the input.
  - You will have come across self-attention several times when studying the transformer architecture.
  - It resolves ambiguity, meaning unclear and underspecified requests.
- **Contextual understanding**: embeddings here are contextual and dynamic.
  - Older methods such as word2vec give static embeddings, not contextual ones. Here the word meaning depends on the context.
  - This helps the model understand the intent.
- **Long-range dependencies**: connecting ideas across very long passages. This relates to the context window.
  - Many proprietary models now have context windows of about 2 million tokens, so the LLM can see 2 million tokens at a time.
  - This is the limit of how much it holds in the window.
- **Multi-turn coherence**: the large window helps here.
  - Example: you open a chat window, upload a document and ask questions on it.
  - Within the 2 million tokens it remembers everything, so you can have a coherent multi-turn conversation.
  - So it remembers and tracks earlier parts of a conversation.
- **Parallel processing**: faster training than RNNs. This is the transformer's capability, and it lets the model understand and generate fluent, human-like replies. The effect on conversation is indirect, through scale.
- **Key insight**: each internal capability of the transformer shows up as a visible conversational behaviour. Technical capabilities make AI conversations better and more efficient.

:::note Correction
- A window of "2 million tokens" is the figure for some current models, not a universal one. Window sizes differ by model and change over time, so check the model's own documentation.
- Long-term memory is not the same as the context window. A window is what the model sees in one request; remembering across sessions needs a memory system (see the memory types below).
:::

## What LLMs do well and what they cannot do

- **Goal**: ultimately we want to build a conversational agent, so we ask in which areas LLMs are good and what their limits are.
- **A naive LLM is stateless**: it does not remember anything. To make it remember earlier things you must give it a memory. An LLM is always stateless.
- **But it is a very well trained model**: very good reasoning capability, and that capability comes from training.

Because the model is stateless, memory has to be sent back with every request.

```mermaid
sequenceDiagram
participant U as User
participant A as App
participant M as LLM
U->>A: Query 1
A->>M: Query 1
M-->>A: Response 1
U->>A: Query 2
Note over A,M: The model kept nothing,<br/>so the app adds history
A->>M: History + Query 2
M-->>A: Response 2
```

**Figure: a stateless model sees only what each request contains.**

### What LLMs do well

- **Natural conversation**: it can generate human-like dialogue.
- **Intent understanding**: it understands intent.
- **Context retention**: because of long-range dependencies and a quite large context window it remembers multi-turn conversations.
- **Generation**: fluent and contextual replies.
- **Summarisation**: it summarises content and information by itself.
- **Entity extraction and sentiment analysis**: by default, because an LLM is a good reasoning model.

### LLM limitations

- **Tools**: it does not have access to tools on its own.
- **No real-time data**: there is a training cutoff date. A model trained until 2025 knows only what happened until 2025.
- **Hallucinations**: plausible but false output.
- **Cannot act**: no access to external systems.
- **No memory**: it forgets after the context window.
- **Calculation errors**: it struggles with maths.
- **Inconsistency**: varying answers to one question.
- **No verification**: it cannot check facts.

## Why we need an agentic architecture

- **Why we augment the LLM**: these are the limitations, so we connect the LLM to the external world through tools and give it memory to remember what happened.
- **Solution**: augment the LLM with external capabilities.

| LLM limitation | Agentic solution | Example |
| --- | --- | --- |
| No real-time data | Tool calling (APIs, search) | Check current flight prices |
| Hallucinations | RAG (retrieval-augmented generation) | Ground answers in company docs |
| Cannot take actions | Function calling, also called tool use | Book an appointment, send an email |
| No memory | External memory systems | Remember user preferences |
| Calculation errors | Calculator tool, code execution | Precise maths computations |

- **Calculations example**: in 2023, a maths question to ChatGPT often got a confidently wrong answer. Now the model can use a calculator tool and code execution to do precise computations.
- **Plus reasoning power**: planning, in the pattern called ReAct: reasoning and acting capability for LLMs.

Each limitation has a matching fix, and together the fixes make the augmented LLM.

```mermaid
flowchart LR
L["LLM"] --> X1["No real-time data"] --> S1["Tool calling<br/>APIs, search"]
L --> X2["Hallucinations"] --> S2["RAG"]
L --> X3["Cannot act"] --> S3["Function calling"]
L --> X4["No memory"] --> S4["External memory"]
L --> X5["Weak arithmetic"] --> S5["Calculator,<br/>code execution"]
S1 --> AG["Augmented LLM"]
S2 --> AG
S3 --> AG
S4 --> AG
S5 --> AG
AG -->|"plus planning<br/>(ReAct)"| AGT["Agent"]
```

**Figure: from limitation to fix to agent.**

:::note Correction
ReAct is a pattern (reason, then act, then observe), not a tool. The agent lifecycle chapter covers it.
:::

## The memory types

**A reader would ask: what does "external memory" mean, other than RAG?**

- **Two broad classes**: short-term and long-term memory.
- **Long-term has three kinds**: semantic memory, episodic memory and procedural memory.
- **RAG as a memory**: RAG, a storing-and-retrieval mechanism, can serve as one way to hold memory (procedural memory too). We still want these other kinds of memory.
- **Episodic memory**: what happened in previous conversations.
  - If you chat with Claude or ChatGPT, you will have conversations from a month ago. They are still available and it still remembers them.
- **RAG, the grounding case**: answers are grounded in a document.
  - Example: you upload a PDF to ChatGPT and ask a query on it. The answer comes from that PDF.
  - Two scenarios: a company HR bot built on an LLM that is not given your HR documents; and a chatbot asked something very specific.
  - Without the document, the HR bot may answer with general HR policy, not your company's policy, and a chatbot gives a general reasoning answer.
  - When you upload the PDF, the model refers to it and answers from what is in the PDF. This is RAG.
- **RAG alone is not sufficient**: it grounds the answer in the attached document. We need other memories too.
- **Remembering the user**:
  - say you always do Rust programming; whenever you ask a chatbot to write a program for a use case, it gives you Rust without asking which language;
  - this did not happen in the past: you had to say "write the code in this language" every time;
  - now user preferences, for example that you generally use Rust, Go or Python, are stored in the memory.
- **RAG is a kind of memory, but**: its job is to ground answers in a particular document. You also need memory systems that remember user preferences, what happened in other instances, and your credentials.
- **For that we need external memory systems**:
  - short-term memory for one instance or one episode;
  - memory that remembers the user and the procedures, and spans sessions and episodes.
- **Hands-on later**: every one of these gets a hands-on session.
- **Next**: a small case study on the agent lifecycle: reasoning, planning and action loops.

| Memory | Holds | Example |
| --- | --- | --- |
| Short-term | The current conversation | The last few turns |
| Semantic | Facts and preferences about the user | Prefers Rust |
| Episodic | What happened in earlier conversations | A parser built a month ago |
| Procedural | How to do things | Skills the assistant can load |

The memory types form a small tree.

```mermaid
flowchart TD
M["Memory"] --> ST["Short-term<br/>the current conversation"]
M --> LT["Long-term<br/>across sessions"]
LT --> SE["Semantic<br/>facts and preferences"]
LT --> EP["Episodic<br/>what happened before"]
LT --> PR["Procedural<br/>how to do things"]
```

**Figure: short-term and long-term memory, and the three kinds of long-term memory.**

## More from the course material

- **User profile**: the slide lists long-term memory as a user profile, and the modern approach as a vector plus SQL hybrid store.
- **Sources named on the slides**: Lewis et al. (2020) for RAG; Wang et al. (2024) for agents; Bommasani et al. (2021) on foundation model limits; Yao et al. (2023) for ReAct.
- **Multi-modal and structured responses**: part of response generation on the slide, in addition to tone.

## Code you can run

The class discussed memory in words. This demo makes the three memory ideas concrete in plain Python: a short-term window, a long-term preference store and an episodic log, all offline.

```python
from collections import deque


class ShortTerm:
    def __init__(self, window):
        self.turns = deque(maxlen=window)

    def add(self, who, text):
        self.turns.append((who, text))

    def context(self):
        return [f"{who}: {text}" for who, text in self.turns]


class LongTerm:
    def __init__(self):
        self.preferences = {}

    def remember(self, key, value):
        self.preferences[key] = value


class Episodes:
    def __init__(self):
        self.sessions = []

    def close_session(self, date, summary):
        self.sessions.append((date, summary))

    def recall(self, word):
        return [(d, s) for d, s in self.sessions if word in s.lower()]


short = ShortTerm(window=3)
for i, text in enumerate(["hi", "write a parser", "in Rust", "add tests", "thanks"], 1):
    short.add("user", f"turn {i}: {text}")
print("short-term kept:", short.context())

long_term = LongTerm()
long_term.remember("language", "Rust")
print("long-term:", long_term.preferences)

episodes = Episodes()
episodes.close_session("2026-10-01", "Built a CSV parser in Rust")
episodes.close_session("2026-10-08", "Reviewed an HR leave policy")
print("episodic recall 'rust':", episodes.recall("rust"))

request = "write a program for this use case"
language = long_term.preferences.get("language", "unknown")
print("assistant picks:", language, "for:", request)
```

- **Reading the output**:
  - Short-term kept only turns 3, 4 and 5. The window is 3, so turns 1 and 2 fell out, which is what "forgets after the context window" means.
  - Long-term holds `{'language': 'Rust'}`, which survives however many turns pass.
  - Episodic recall for `rust` returns only the 2026-10-01 session. The HR session does not match.
  - The final line shows the payoff: the assistant picks Rust without being asked, because the preference was stored.
  - A wrong result would be Rust being absent from the long-term store, in which case the answer would be `unknown`.
- **Line by line**:
  - `deque(maxlen=window)` drops the oldest item automatically when full; this is the whole mechanism of a sliding context.
  - `LongTerm` is a plain dictionary here. In practice it would be a vector or SQL store, as the slide says.
  - `recall` is a keyword match. A real episodic store would use embeddings.
  - `long_term.preferences.get("language", "unknown")` shows the fallback when nothing has been remembered.

:::note Added for this site
The sessions, dates and preference in this demo are invented for illustration. They are not from the class.
:::

## Common mistakes

- **Mistake**: treating a long context window as long-term memory. **Why it feels right**: the model remembers everything in the chat. **Instead**: the window resets with each session; store preferences and past episodes in a memory system.
- **Mistake**: trusting a fluent answer. **Why it feels right**: the model sounds sure. **Instead**: remember hallucination: ground the answer with RAG or a tool.
- **Mistake**: calling any LLM chat an agent. **Why it feels right**: it converses well. **Instead**: without tools, memory and planning it is an assistant.
- **Mistake**: thinking RAG alone is memory. **Why it feels right**: both store and retrieve. **Instead**: RAG grounds answers in documents; user preferences and past episodes need their own memory.
- **Mistake**: asking a bare LLM for live data or exact arithmetic. **Why it feels right**: it answers anyway. **Instead**: give it a tool or a calculator.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name the six components of a conversational system.</summary>

Natural language understanding, dialogue management, knowledge access, action execution, response generation and memory systems.

</details>

<details>
<summary><strong>Q2 (Medium).</strong> A user asks, "What is the price of a flight tomorrow?" Which limits of a bare LLM show up and what fixes them?</summary>

No real-time data (training cutoff) and a risk of hallucination. Tool calling to a flight-price API fixes both: the answer comes from current data instead of the model's frozen knowledge.

</details>

<details>
<summary><strong>Q3 (Stretch).</strong> Why is RAG alone not enough for an assistant that should write code in your usual language?</summary>

RAG grounds answers in documents. Knowing that you prefer Rust is a user preference (semantic memory) that must persist across sessions, so a long-term memory store is needed as well.

</details>

## Check yourself

- I can list the six components and the modern approach for each.
- I can explain "intelligent student locked in a room" and what it says about frozen knowledge and hallucination.
- I can match each LLM limit to its agentic fix.
- I can tell short-term, semantic, episodic and procedural memory apart.

## Where to go next

- Next: [agent lifecycle](/docs/bits/conversational-ai/session-1/agent-lifecycle), the reasoning, planning and action loop.
- Related: [hands-on weather agent](/docs/bits/conversational-ai/session-1/weather-agent-hands-on), where the tool-calling fix is built.
