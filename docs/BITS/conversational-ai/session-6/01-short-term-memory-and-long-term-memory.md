---
id: bits-conv-s6-memory-types
title: "Memory Mechanisms for Conversational Agents: short-term memory, long-term memory and where memory lives"
sidebar_label: "1 · Memory types and stores"
sidebar_position: 1
slug: /bits/conversational-ai/session-6/memory-types
description: "Why an agent needs memory after a ReAct episode ends, a chat product with memory off and on, short-term memory and the context window, episodic, semantic and procedural memory with worked numbers, and where each kind of memory lives."
tags: [bits, conversational-ai, memory, agents]
---

import Infographic from '@site/src/components/Infographic';
import BitsMemoryRecallLab from '@site/src/components/viz/BitsMemoryRecallLab';

**In one line.** A language model forgets everything between calls, so an agent keeps short-term memory in the context window and long-term memory (what happened, what is true, how to do things) in stores that it reads and writes.

:::tip Before you start
- You should know what a context window is: see [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows).
- You should know the ReAct loop: see [ReAct and production agents](/docs/bits/conversational-ai/session-5/react-agents).
- You should know why the application, not the model, keeps state: see [Context, memory and orchestration](/docs/bits/conversational-ai/session-4/context-memory-orchestration) and [State and the turn loop](/docs/bits/conversational-ai/session-4/state-and-the-turn-loop).
- Reading time about 45 minutes, plus 15 minutes for the code and the lab.
- After this chapter you can name the memory types of an agent and say which one a fact belongs to. You can score a memory stream by recency, importance and relevance by hand. You can say where each kind of memory should live.
:::

:::note Source and status
- This chapter follows the first part of the class of 5 December 2026 (memory mechanisms) and pages 1 to 18 of the memory-mechanisms slide deck. It keeps the order of the meeting: the chat scenario, why agents need memory, short-term memory, the three kinds of long-term memory, then where memory lives.
- The pictures are the deck's own, credited as the deck credits them. New crops are marked in their captions.
- The code, the lab, the practice questions and every part marked "Added for this site" are not from the recording. The code was run on 5 December 2026 with Python 3.12.4 and numpy 2.5.5.
- The papers the deck cites were not read for these notes. The scoring details of the memory stream come from a web-search summary of the generative-agents paper (arXiv 2304.03442) read on 28 November 2026, not from the paper itself.
- The two Voyager code listings are not run, because they need a game server. A runnable skill library in Python is built instead.
- The reader questions about where short-term memory is stored are answered in [the next chapter](/docs/bits/conversational-ai/session-6/context-engineering), at the point where they came up.
:::

## In 30 seconds

- A model is like a very clever colleague who loses their memory after every conversation.
- Give that colleague a notebook and the whole desk remembers.
- Short-term memory is the page on the desk: the conversation so far.
- Long-term memory is the filing cabinet. It holds diary entries (episodic), reference books (semantic) and recipes (procedural).
- Real systems keep the page in the model's window and the cabinet outside it.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Stateless | Nothing persists between calls | A model asked "what is my name?" with no history |
| Short-term (working, trajectory) memory | The conversation history sent with every call | The last 3 turns |
| Long-term memory | Memory that persists across sessions | Last week's task run |
| Episodic memory | What happened, in order, with time stamps | "Discussed the election with Maria at 09:30" |
| Semantic memory | What is true, whenever it was learned | The user prefers Python |
| Procedural memory | How to do things | A saved skill, or a custom instruction |
| Model-native memory | Memory inside the context window or the weights | The prompt itself |
| External-tool memory | Memory in a separate system the model calls | A vector database |
| Memory stream | A time-stamped log of observations in natural language | Four diary lines for one day |

## Big picture

<Infographic src="/img/bits-conv/s6-memory-hybrid-architecture.png" alt="A table with four rows. Trajectory, short-term, model-native, because the context window is the working memory. Episodic, long-term, usually external, a vector database stores raw experiences and the agent retrieves the top-k by similarity. Semantic, long-term, usually external, facts and reflections stored externally. Procedural, long-term, either, an external skill library or fine-tuned weights. A rule of thumb says keep what is read every step model-native and move what must scale, persist and stay inspectable to external stores" caption="Where to look: 1. The first column lists the four memories. 2. The third column is the home of each. 3. The dark box at the bottom is the rule of thumb the whole chapter builds toward. Figure: the deck, page 18." />

- This is the whole chapter in one table.
- Each section below explains one row, in the order of the meeting.

## The idea in plain words

- A **ReAct episode** is one run of Thought, Action, Observation, repeated until the task is solved.
- When the episode ends, its trace is thrown away. The next task starts from zero.
- **Memory** keeps the useful parts of a finished episode, so later episodes can recall them.
- Two questions follow. What kinds of memory are there? Where does each kind live?

## Worked example, step by step

- A character has lived one day.
- Four things were written into its memory stream, each with an importance from 1 to 10.
- At 18:00 someone asks: "What should I do this week?"

1. The four lines are: 07:00 woke up and brewed coffee (importance 1), 09:30 discussed the election with Maria (8), 11:00 reviewed the grocery list (2), 14:00 Maria mentioned a Friday town hall (7).
2. Recency: the more recent, the higher. The hours before the query are 11, 8.5, 7 and 4. Use a decay of 0.995 per hour. The raw values are $0.995^{11} = 0.9464$, $0.9583$, $0.9655$ and $0.9801$.
3. Scale each of the three marks to run from 0 (lowest in the stream) to 1 (highest). For the 09:30 line, recency becomes $(0.9583 - 0.9464) / (0.9801 - 0.9464) = 0.353$.
4. Importance, scaled the same way: $(8 - 1) / (8 - 1) = 1$ for 09:30, and $(7 - 1) / 7 = 0.857$ for 14:00.
5. Relevance: how close the memory is to the query, as the cosine of two vectors. With the toy vectors used below, the 14:00 line scores 0.9692 and the coffee line 0.2456. After scaling they become 1 and 0.
6. Add the three scaled marks. The 14:00 line gets $1 + 0.857 + 1 = 2.857$. The 09:30 line gets $0.353 + 1 + 0.609 = 1.962$. The grocery list gets 0.946 and the coffee line 0.
7. Take the top two: both Maria memories. The coffee and the groceries stay out.

$$
\text{score}_i = \alpha_r \cdot \text{recency}_i + \alpha_i \cdot \text{importance}_i + \alpha_c \cdot \text{relevance}_i
$$

In words: each memory gets three marks between 0 and 1, each mark has a weight, and the weighted marks add up. The query retrieves the memories with the highest totals.

:::note Added for this site
- The decay of 0.995 per hour, the scaling to 0 and 1, and cosine similarity for relevance follow a web-search summary of the generative-agents paper, read on 28 November 2026.
- That summary also reports weights of 1 in the paper's released code. This was not confirmed.
- The topic vectors that stand in for an embedding model are invented for this page.
:::

## Memory in a chat product: the same request with memory off and on

The meeting opened with a chat product (a free account of a popular assistant). The scenario is written here as a conversation with an assistant, because the exact replies change with every release.

### One chat: filling the slots

- Say: "Book a flight." The prompt is not complete, because the slots are empty.
- A **slot** is a field the task needs: destination, departure, date, airline, passengers, seat.
- The assistant helps with the flight to Delhi, then asks where you are flying from. It may offer options such as Bangalore or Mumbai.
- It asks the date. Say a date, for example the 26th, flying from Bangalore.
- It finds two options, say Akasa Air and Air India. It asks one way or round trip.
- Say Air India. It answers that Air India is selected and that you can book directly on the Air India site, and asks one way or return.
- It asks how many passengers. Say 4.
- Say you prefer window seats. It answers that a window seat is preferred for all the passengers, and the booking is done.
- That is how a conversational system works: it keeps asking until every slot is filled.
- All of this happened inside **one instance** (one chat window). The model remembers the whole conversation there.
- Session 3 shows the same flight scenario with the state in detail: [A chat product with memory, and the system behind it](/docs/bits/conversational-ai/session-3/memory-demo-and-state).

### A new chat: the answers are different

- Open a new chat and say you need to book a flight to Delhi.
- The new instance asks the departure again, then the travel date, then the passengers and class.
- The answers are all different from the first chat, because nothing carried over.

### Memory switched on

- In the settings, go to personalisation and enable memory. Then return to the chat and type the same request.
- Before this, the saved memories list is empty. Memory was not enabled earlier, so nothing was stored.
- If memory personalisation is disabled and you start a conversation, the assistant may not remember. If it is enabled, the conversations you have are stored.
- Use the word "remember" in a message, for example: "Remember that I prefer window seats." The assistant shows a notice that the memory was updated.
- Open the notice and you see a memory summary. It says you enjoy window seats on trains, buses and flights. It also records a recent flight plan: Bangalore to Delhi on 30 December with Air India.
- This long-lived summary is **semantic memory**.

### Custom instructions: the procedural memory

- Under personalisation there is also a place for **custom instructions**.
- Custom instructions work like procedural memory, similar to a skill. You can give instructions on how you want a kind of task done.
- The assistant stores these procedures, and you can name a procedure. Whenever you ask for such a task, it recalls the procedure. Examples: writing code, or analysing an Excel sheet.
- To use it: settings, personalisation, custom instructions, then enable it.
- In humans, procedural memory is implicit. If you learn to ride a bike or to swim, it stays in memory, learned during training.
- For these models it is different. You state a procedure to follow, and for any later prompt that fits it, the assistant looks up the procedure and follows it.
- This is one kind of procedural memory. It is very similar to a **skill** in Claude.
- Your semantic memories (who you are and what you did) are stored in the memory part of the same page. The page can also manage and summarise them.
- Other assistants have the same ideas with different names. Google Gemini has its own, and so does Claude.

### Three kinds of memory in the scenario

- By default, the conversation inside one instance is **short-term memory**. It is also called working memory or trajectory memory.
- The facts and preferences that persist (window seats, Bangalore to Delhi) are **semantic memory**.
- Custom instructions are **procedural memory**.
- What happened across several chats (instance one, instance two) is **episodic memory**.
- Where this memory is located, how it is managed and how the context is managed are the topics of this session.
- The opening of the meeting gave the same list: the trajectory (working) memory and the long-term memory, with the three long-term kinds episodic, semantic and procedural. Claude's skills are procedural memory.

:::note Correction
- The reply wording, memory notices and menu names differ from release to release. Treat the steps as a pattern: enable memory, state a preference, read the saved memories, open custom instructions.
- The date in the memory (30 December) is the example's own. Whether a product stores it as one summary or as several entries is not disclosed by providers.
:::

## Why agents need memory

- The earlier class covered ReAct: reason and act, for several iterations.
- When the loop runs several iterations, it must know what happened in the earlier ones. If the iteration limit is 10, it has to remember iterations 1 to 9 while it runs iteration 10.
- An LLM on its own is **stateless**. It cannot have any memory.
- So whenever you build an agent, you give the LLM a memory. It then looks at what happened in earlier results.
- The plan of the session, in this order:
  1. The short-term memory, the context window, and the basic algorithms that manage it.
  2. The long-term memory, which has three types: episodic, semantic and procedural.
  3. How memory is organised in general: model-native, external, or a hybrid.
  4. Context engineering, and how the context window is managed.

### The consultant with no memory

- Imagine a consultant whose memory is wiped after every project. Every new client starts from scratch.
- It is the same with an agent. Memory gives the agent a **project diary**.
- In a ReAct episode there are Thought, Action and Observation, repeated until the task is done. To book a flight, the agent decides a plan, searches with the tools it was given, reads the results and acts again.
- When the episode ends, the trace is normally lost. Memory selects the useful parts and stores them, so a later task can reuse them.
- Without memory, the trace of the finished episode is discarded and the next task starts from zero. With memory, the useful parts of the finished episode stay available to future episodes.

<Infographic src="/img/bits-conv/s6-memory-react-to-memory.png" alt="A row of three boxes, Thought, Action and Observation, joined by arrows, with a note that it repeats until the task is solved. Below a dashed line titled Episode ends are two boxes. The gap: the trace is discarded and the next task starts from zero. Memory fills the gap: memory keeps the useful parts of a finished episode so future episodes can recall them" caption="Where to look: 1. The three boxes at the top are one pass of the loop. 2. The dashed line is the end of the episode. 3. The right box is what memory adds. Figure: the deck, page 5, sources Yao et al. (2023) and Du (2026)." />

```mermaid
flowchart LR
  T["Thought"] --> A["Action"] --> O["Observation"]
  O -->|"repeats until the task is solved"| T
  O --> E["Episode ends"]
  E --> G["Without memory: the trace is discarded,<br/>the next task starts from zero"]
  E --> M["With memory: the useful parts are kept<br/>for future episodes"]
```

### The augmented LLM

- To make this work we add the memory component as an **external component** to the large language model.
- Tools were covered in the last session: they give the model access to interact with the real world.
- Once you add the LLM together with the tools and the memory, it is called the **augmented LLM**. The name is Anthropic's.

<Infographic src="/img/bits-conv/s5-memory-augmented-llm.png" alt="A box labelled Large Language Model with two-way arrows to Tools, for example a calculator, and Memory, for example conversational memory" caption="Where to look: the two dotted arrows. Tools and memory both sit outside the model and connect to it both ways. Figure: the deck, page 6, credited to Grootendorst (2025), concept from Anthropic (2024)." />

- LLMs are stateless: nothing passes between calls.
- A locally run LLM cannot recall your name unless it has a separate memory component.
- ChatGPT, Claude and Gemini feel stateful because memory and tools are wrapped around the model.
- So memory is a key component that turns an LLM into an agent.

### The agent architecture

<Infographic src="/img/bits-conv/s5-memory-agent-architecture.png" alt="A cartoon of an AI agent: a tall box holding an LLM with Reasoning (planning, reflection) and Prompt (task, role), with arrows to a Memory box (short term, long term) and a Tools box (vector search, web search, API)" caption="Where to look: 1. The left box is the reasoning model. 2. The two right boxes are what is attached to it: memory and tools. Figure: the deck, page 7, credited to R. K. Tiwari." />

- The LLM is a reasoning model. With the added components, memory and tools, it can act as a complete agent with iterations.
- Given a prompt, the prompt is converted into a task. The agent has a role.
- Given the task, it makes a plan. Because the LLM is itself a reasoning model, it then acts step by step.
- It also **reflects**: it checks the results. If the results are not right, it goes back and does it again.
- So an agent is the LLM (the reasoning core) plus three modules: reasoning (the LLM itself), memory and tools.
- An agent uses an LLM to reason, tools to act, and memory to learn from past actions.
- The loop is: query, reason, act, observe, answer.

## Types of memory: short-term and long-term

<Infographic src="/img/bits-conv/s5-memory-short-vs-long.png" alt="Two panels feeding an LLM agent: short-term memory is one list of recent questions, tool calls and answers; long-term memory is many sessions stored as vectors in a database" caption="Where to look: 1. The left list is the window the model reads on every call. 2. The right database is searched only when needed. Figure: the deck, page 8, credited to Grootendorst (2025), taxonomy from Sumers et al. (2024) (CoALA)." />

- Memory is broadly classified into **short-term** and **long-term**.
- Short-term memory lives inside the conversation. Look at one instance in the figure: a user query, the model's response, a tool access, and the response again. Several turns can happen in one instance, inside the context window.
- Short-term memory is also the **working memory**. It is the conversation history sent with every call.
- It is limited by the context window. The size of the window decides how long the conversation can go on.
- If the history exceeds the window, something has to give. The next sections say what.
- Long-term memory persists across sessions. Nearly every proprietary model offers an option to enable or disable it.
- If you want your details, personalised answers, reasoning and data kept, you can enable it. The choice is yours.
- Because it persists across sessions, there must be an extra data store. The figure shows session one, session two and session three as separate instances.
- The stored sessions are kept as vectors in a **vector database**.
- How a conversation is stored matters a lot. The system may summarise it, extract the entities and the intent, and store those as a vector. Or it may store the full conversation. Each model picks its own algorithm.
- The design choice: keep in short-term memory only what the model needs at every step. Fetch the rest from long-term memory when needed.

### The cost of each

- Short-term memory costs **input tokens on every call**. The prompt is sent again each time.
- Long-term memory costs **storage plus retrieval**.
- Retrieval is built in. Based on the question, the system works out the intent, goes to the vector database and fetches the content.
- So the cost is not only tokens. It is also the storage of the vector database and the way you retrieve from it.
- Retrieval-augmented generation (RAG) is covered in the next meetings. It builds on the earlier NLP course. In short: documents are split into chunks, each chunk is embedded as a vector and stored, and the query is embedded and matched against them.

## Short-term memory and the context window

- Short-term memory is also called the working memory or the trajectory memory.
- The conversation history is sent with the call, and the window is finite.
- Take a context window of 8192 tokens, and suppose an average turn takes 150 tokens.
- How many turns fit? The first answer is $8192 / 150 = 54.6$, so 54 whole turns.
- One turn is one user query plus one response.
- This count is an upper bound. The window holds more than the user's turns: the system prompt, the earlier prompts and everything else also take tokens.
- The code below computes this.

### An assembled window with numbers

<Infographic src="/img/bits-conv/s6-context-assembled-window.png" alt="Six rows with token estimates: system and instructions about 120, tools about 80, long-term memory about 60 for the top two past episodes, conversation history about 300 for the last three turns, retrieved knowledge about 250 for relevant functions, current task about 40. Total about 850 tokens, a tiny share of a one million token window" caption="Where to look: 1. The six rows are the six sources. 2. The right column holds their sizes. 3. The last row is the user's own task. Figure: the deck, page 22, illustrative example, source Anthropic (2025). New crop for this site." />

- A toy example of a real window, with 850 tokens in total:
  - System and instructions: 120 tokens.
  - Tools, to access them: 80 tokens.
  - Long-term memory, the top two past episodes: about 60 tokens.
  - Conversation history, the last three turns of questions about this code base: 300 tokens.
  - Retrieved knowledge, functions from the code base: 250 tokens.
- Add them: $120 + 80 + 60 + 300 + 250 = 810$ tokens.
- So the current task has only **40 tokens** left to handle it. The call is 850 tokens in all.
- If the window is 8192 tokens, the call is about 10 percent of it.
- If the window is 1 million tokens, 850 tokens is a very small share.
- A small conversation is a tiny share of such a window. A small window with a lengthy conversation, or with a RAG system where PDF documents are uploaded, is a problem.
- So how is the window managed in an optimised way? Basic algorithms follow.

:::warning Not confirmed
- It was stated that some assistants now have windows of around 2 million tokens. I did not check any provider's current window size.
- Context sizes change by model and by date. Read the figure from the provider's documentation on the day you build.
:::

:::note Correction
- The sum was stated as a chain of rounded amounts and the window as "8092". The correct numbers are $120 + 80 + 60 + 300 + 250 = 810$ and a window of 8192.
:::

### Trimming, summarisation and compaction

There are three basic ways to manage the window.

1. **Trimming** simply prunes the old turns. It keeps only the last two conversation turns, so the window stays manageable. It was the early, pioneering method.
2. **Summarisation** replaces older turns with a summary. An algorithm summarises the first 10 turns into one summary, then the next 10 turns into another.
3. **Compaction**: the APIs now summarise or clear the old context automatically.

<Infographic src="/img/bits-conv/s5-memory-trimming-window.png" alt="Four conversation turns; turns 1 and 2 are struck through, turns 3 and 4 go to the LLM, with the note only keep the last 2 conversation turns" caption="Where to look: the two struck-through turns are gone, and only turns 3 and 4 reach the model. Figure: the deck, page 9, credited to Grootendorst (2025)." />

- Summaries save tokens. If turn one takes 150 tokens, its summary may take about 30 tokens.
- The next turn is also 150 tokens and also summarised to about 30. You keep summarising the conversation as it grows.

<Infographic src="/img/bits-conv/s5-memory-rolling-summary.png" alt="Turn 1 through turn n each pass through an LLM to give summary 1 through summary n, which combine into one full summary" caption="Where to look: each turn is folded into a running summary, so the prompt carries the summary instead of every turn. Figure: the deck, page 9, credited to Grootendorst (2025)." />

- These are the basic techniques for the window. They are only introduced here, not worked in detail.
- The challenge in the deck: the window is finite. Even 1M-token windows fill up, cost more per call, and recall drops as context grows. This drop is called "lost in the middle".
- **Recap.** The strategies for carrying history (full buffer, windowed buffer, rolling summary) and their tokens per turn are taught in [Context, memory and orchestration](/docs/bits/conversational-ai/session-4/context-memory-orchestration).
- In words: trimming caps the cost but forgets the oldest turns for good. A summary caps the cost and can keep the gist, but it can drop a detail.

## Long-term memory: three kinds

- Long-term memory comes in three kinds: **episodic**, **semantic** and **procedural**.
- **Procedural** memory is the one shown above as custom instructions, or the skills in Claude. It is how to act, or how to do something.
- **Semantic** memory is what is true. If it is your account, it knows about you: your preferences and the things about yourself.
- **Episodic** memory is what happened before. It looks at the conversation instances.
- The human analogue for episodic: specific past events, like your last birthday party. For agents: past interactions and task runs.
- For agents, whenever you deploy a ReAct framework or an agent, the episodic memory is used, because the agent should know what happened before.
- Semantic memory is about whole knowledge, or about yourself, what is true. For agents it is a knowledge base such as Wikipedia or a code base.
- Procedural memory for agents: the proprietary models have their own default procedures, and you can customise your own. Forms: the system prompt, a skill library, or the model weights.
- Nowadays Claude has come with the concept of skills. Many agentic concepts can now be built from skills. This is a current trend, and you can read about it on Anthropic's pages.

<Infographic src="/img/bits-conv/s5-memory-vector-database.png" alt="Conversation 1, 2 and 3 each pass through an embedding model and become rows of numbers, which are stored together in a vector database" caption="Where to look: follow one row. A conversation goes through the embedding model, becomes a row of numbers, and joins the vector database. Figure: the deck, page 10, credited to Grootendorst (2025)." />

- The common approach is this: every conversation is summarised and converted by an **embedding model** into a vector. The vectors are stored in a vector database.
- An **embedding** is a list of numbers that places a text in space so that similar texts sit close together.

<Infographic src="/img/bits-conv/s5-memory-four-types-in-one-agent.png" alt="A query goes through an LLM, a load from semantic memory and a store to episodic memory, with procedural memory under the LLM and working memory holding chat history, then an answer" caption="Where to look: 1. Semantic memory is loaded into the call. 2. Episodic memory is stored from it. 3. Procedural memory sits under the model. 4. Working memory holds the chat history. Figure: the deck, page 10, credited to Grootendorst (2025)." />

- In this diagram, given the query (the prompt) to the LLM, the LLM answers by looking at the **procedural memory**.
- That procedural memory is its own default procedures, plus the personalised procedures you build. Your own procedure memory sits on top.
- Whenever the LLM responds, the responses are stored in the **episodic memory**.
- The facts about yourself, or true concepts about the world, are stored in the **semantic memory**.
- The query and the answer, the turns, are kept in the **working memory**, which is the context window.

:::note Correction
- The figure was spoken of as the work of a different author. The deck credits it to Grootendorst (2025), and it is credited that way here.
:::

## Episodic memory: stores experience

- Episodic memory records what happened to the agent: events, observations and dialogue turns, in order.
- The agent recalls past experience instead of starting fresh.
- The human analogue: "I remember yesterday's meeting". It is personal and time-stamped.
- The mechanism: log experiences as they happen, and reflect periodically to extract insights and store them back.
- The reference is the generative-agents work (Park et al., 2023), which has three parts: the **memory stream**, **retrieval** and **reflection**.
- Memory stream: each character logs time-stamped observations in natural language.
- Retrieval: memories are scored by recency, importance and relevance.
- Reflection: the agent periodically turns memories into higher-level insights that guide its plans.

### A memory stream in action

<Infographic src="/img/bits-conv/s6-memory-stream-example.png" alt="A memory stream for one day: 07:00 woke up and brewed coffee, importance 1; 09:30 discussed the election with Maria, importance 8; 11:00 reviewed the grocery list, importance 2; 14:00 Maria mentioned a Friday town hall, importance 7. An 18:00 query asks what should I do this week, and retrieval by recency plus importance plus relevance surfaces the two Maria memories. A reflection box shows the insight: I should attend Maria's town hall on Friday and offer to help with her campaign" caption="Where to look: 1. The four dated lines on the left are the stream. 2. The query at the bottom asks the question. 3. The right box shows the reflection that is written back. Figure: the deck, page 12, illustrative example in the style of Park et al. (2023). New crop for this site." />

- The example is a toy. The question is which information to store in the database, because you cannot store the whole conversation or all the episodes.
- The day's events are logged: at 07:00 woke up and brewed coffee, at 09:30 discussed the election with Maria, at 11:00 reviewed the grocery list, at 14:00 Maria mentioned a Friday town hall.
- A classification algorithm runs behind this. It scores the **importance** of each event on a scale of 1 to 10.
- Here: discussing the election with Maria is 8. The Friday town hall is 7. Waking up and brewing coffee has no importance, so it is 1. Reviewing the grocery list is 2.
- Someone has to do the scoring. A classifier is trained so that, given a task or a sentence, it can tell whether it is important or not.
- At 18:00 a query arrives: "What should I do this week?"
- Retrieval uses **recency**, **importance** and **relevance**. It surfaces the two Maria memories, not the coffee and not the groceries.
- The answer: "I should attend Maria's town hall on Friday and offer to help with her campaign."
- The agent turns the retrieved memories into an insight. This is how memories work in an optimised way: what has to be remembered, and what is ignored. A good model has to plan that.
- Recency is how much the memory has decayed. It is a decay rate per hour since the memory was last accessed.
- Importance is the score on the scale of 1 to 10.
- Relevance comes from an embedding model plus the cosine similarity between the query vector and each memory vector.
- How recency, importance and relevance are used together to retrieve content can be a session of its own. This is the broad picture of memory streams.
- The reflection is written back to the stream, so future queries can retrieve it directly.
- The worked example above computes these marks by hand, and the code and the lab below reproduce them.

:::note Added for this site
- The importance values and the 6 PM query are the example's own. The recency decay, the scaling and the toy topic vectors are added so that the scores can be computed.
- Only the ranking claim is the example's: both Maria memories are retrieved.
- Reflection is not run here, because it needs a language model to write the insight.
- The importance score was described as coming from a trained classifier. The generative-agents paper was not opened, so how it produces that score is not confirmed here. A classifier and a prompt to a language model are both plausible sources.
:::

## Semantic memory: stores knowledge

- Episodic memory answers "what happened". **Semantic memory** answers "what do I know".
- It stores general knowledge that is not tied to one event. It is what I know, not what I lived through.
- It typically holds four kinds of thing:
  1. User preferences, profile and goals. In your own assistant account, it stores your preferences.
  2. Domain facts and entity relationships.
  3. Definitions, policies and reference documents.
  4. Prior research outputs that remain valid.
- If you keep these in conversations, the system retains all the semantic knowledge about "what I know".
- In practice it is a **searchable notebook of facts**.
- The human analogue: "Paris is the capital of France". It is general, context-free knowledge.

### Questions a reader would ask

**Are domain facts and entity relationships also part of RAG?**

- Yes, indirectly. In these assistants, RAG works behind the memory.
- If personalisation is on, your facts are stored. When you ask a new query, the embedding of the query searches those stored embeddings.
- Policies, reference documents and all your semantic concepts are stored in that store too. So RAG is there by default in the proprietary models, to fetch the long-term memory.

**Is the answer saved somewhere, and is there a mapping between each question and its answer?**

- The answer is saved only if memory is enabled. If it is not enabled, it is not stored.
- There is no question-to-answer mapping. It is **similarity search**.
- Whatever you type as a query is stored in an optimised form, not exactly as your conversation. An algorithm runs behind it, and the content may be stored in the form of slots.
- Everything is stored in the vector database.

**If you and I ask the same question, do we get the same answer?**

- No, if memory is enabled. The answers differ, because each answer is personalised from your memory, your conversations and the skills you adopted.
- The query goes to your long-term memory. The system searches for relevant content about you: who you are, what you do and what you prefer. Then it answers.

### Episodic against semantic, in practice

- Episodic entries sometimes expire or get compressed.
- Semantic facts are curated and updated in place.
- If you say you moved from Bangalore to Chennai, the memory replaces "Bangalore" with "Chennai". It does not add a second fact that says you live in Bangalore.
- Semantic memory is also a bridge to RAG: it is a searchable notebook of facts, exactly what a vector store over documents provides.
- RAG is the basic framework in these proprietary models to fetch long-term memory. How RAG works for conversational AI is the next topic.

### A worked case: preferences that save a question

- A person called Asha Rao is an ML engineer and prefers Python. This is stored in semantic memory.
- On ChatGPT you can open personalisation and see two kinds of memory: custom instructions (procedures and skills) and the memory (semantic).
- The semantic store holds how Asha communicates, who she is, that she prefers Python and that she always works on ML pipelines. This is her short profile and her preferences.
- The deck shows such a store as a JSON file, `semantic_memory.json`.
- When Asha asks "write a code for something", the assistant does not ask which language. It writes Python directly, because the preference is stored.
- If you do not want your preferences stored in any of these models, go to the settings and remove the memory. It is your choice.

```json
{
  "user.name": "Asha Rao",
  "user.role": "ML Engineer",
  "user.pref.language": "Python",
  "project.repo": "ml-pipeline",
  "project.test_framework": "pytest",
  "project.style_guide": "PEP8 + type hints"
}
```

**Looking up facts mid-task (the deck's request).** "Write a test for `normalize_scores()`", with no other instructions.

1. Retrieve facts: pytest, and PEP 8 with type hints.
2. Apply them silently: the agent writes a pytest test with type hints, unprompted.

```text
import pytest

def test_normalize_scores() -> None:
    result = normalize_scores([10, 20, 30])
    assert result == [0.0, 0.5, 1.0]
```

- Without semantic memory, the agent would have to ask the user for these conventions, or guess.

:::note Correction
- The JSON file is the deck's illustration of a store, not a claim about how any product keeps its memories. Providers do not disclose the exact format.
:::

## Procedural memory: stores skills

- Procedural memory holds how to do things: skills, routines and procedures the agent can execute.
- It is like how to drive a car, swim or ride a bicycle. For a person these are already there in the learned parameters.
- Here, you update the procedure. In Claude it is a markdown file. In ChatGPT it is the custom instructions.
- The contrast with semantic memory: semantic memory knows pytest is a testing framework. Procedural memory knows how to write a pytest test case.
- The human analogue: "I know how to ride a bike". The skill is used without conscious recall.
- The models have certain built-in procedures. You can also write your own procedures and keep them.
- In practice, for language agents it is an external library of tested code, prompts or workflows, not only model weights.
- Whenever you ask a question, you can instruct the assistant to follow a procedure always. That is possible in Claude and ChatGPT.
- The reference is **Voyager** (Wang et al., 2023), which talks about a skill library, with simple and complex skills.
  - **Skill library.** A Minecraft agent writes JavaScript for new behaviours and saves working programs as named skills.
  - **Composition.** Simple skills ("mine wood") combine into complex ones ("craft a stone pickaxe").
  - **Result.** The library grows, so the agent tackles harder tasks without retraining.

### Composing skills, Voyager-style

The two listings are illustrative code in the style of Voyager, not taken from its code base. A base skill:

```js
async function mineWoodLog(bot) {
  const tree = bot.findNearest("oak_log");
  await bot.pathfinder.goto(tree);
  await bot.dig(tree);
}
```

A composed skill:

```js
async function craftStonePickaxe(bot) {
  await mineWoodLog(bot);
  await craftPlanksAndSticks(bot);
  await mineCobblestone(bot);
  await craftItem(bot, "stone_pickaxe");
}
```

- `craftStonePickaxe()` reuses `mineWoodLog()` instead of relearning how to get wood. Each new skill can call earlier ones.
- Early on there are a few basic skills. Mid-game, skills combine. Late in the game, complex tasks are done by reuse.
- The skill code is the memory, and composing it is reuse.

:::tip
A skills file is the same idea in everyday tools: a repeated procedure saved in a file and loaded when needed. How to describe a tool or procedure to a model is taught in [Function calling and JSON schema](/docs/bits/conversational-ai/session-5/function-calling).
:::

:::note Correction
- The file type was transcribed as ".empty". It is a markdown file (`.md`).
:::

## Where does agent memory live?

- So there are three kinds of long-term memory (semantic, procedural, episodic) and one short-term memory. Where does each live?
- There are two approaches.
  - **Model-native memory** lives inside the context window, or in the fine-tuned weights. Sometimes the procedural memory is built into the model, or the model was fine-tuned on it already.
  - **External-tool memory** lives in a separate system the model calls as a tool: a vector database, a key-value store, an index, or a file system that the agent reads and writes.
- Model-native memory has no external system. Examples: the prompt, long-context models, facts fine-tuned into the weights.
- The context window is finite and costly, because it depends on tokens. That is the token economics.
- So long-term memory is pushed outside the model, into external stores, always. Examples from the deck: vector databases (FAISS, Pinecone), retrieval APIs, MemGPT archival storage, the Claude memory tool.

### A hybrid memory architecture

- Each memory has a natural home. Research agents and today's assistants combine both. The big-picture table at the top of this chapter is this slide.
- **Trajectory** (short-term) is model-native. The context window is the working memory, and no external call is needed. You have the current chat.
- **Episodic** is long-term and usually external. A vector database stores the raw experiences, and the agent retrieves the top K by similarity.
- **Semantic** is long-term and usually external. Facts, relations and reflections are stored externally. Reflections are distilled from the episodes.
- **Procedural** is long-term and either model-native or external. Sometimes the procedures are fine-tuned. The skills you add are stored in an external data store. It is a combination.
- **Rule of thumb.** Keep what is read at every step (the trajectory) model-native. Move what must scale, persist and stay inspectable to external stores.
- With the memory types done, the session moves on to context engineering, which is the next chapter.

## Code you can run

All the blocks use Python with numpy or the standard library, are deterministic and need no model or network. They are small stand-ins for the ideas above, built one stage at a time. Each block is complete and runs alone.

### Stage A: a model that forgets, and an assistant with memory off and on

First, show that a model sees only what is sent. The toy model reads the messages of one call and nothing else.

```python
def toy_model(messages):
    text = " ".join(m["content"] for m in messages)
    if "what is my name" in messages[-1]["content"].lower():
        if "my name is" in text.lower():
            return "Your name is " + text.lower().split("my name is ")[1].split()[0].title()
        return "I do not know your name."
    return "ok"

first = [{"role": "user", "content": "My name is Asha"}]
second = [{"role": "user", "content": "What is my name?"}]
print("call 2 alone      :", toy_model(second))
print("call 2 with call 1:", toy_model(first + second))
```

**Reading the output**

- Call 2 alone prints "I do not know your name." The name is not in the call.
- Call 2 with call 1 prints "Your name is Asha". The application resent the earlier message.
- A wrong value would be a correct name without the history. That would mean the model keeps state, which it does not.

**Line by line**

- `messages[-1]` is the question of this call. The name comes from `text`, which joins every message sent in the call.
- The model keeps no variable between calls. Everything it knows is in the argument.

Next, the scenario that opened the chapter. Five slots must be filled for a flight. Memory off asks all of them in a new chat. Memory on asks only what it has not saved.

```python
SLOTS = ["from", "date", "airline", "passengers", "seat"]

class Assistant:
    def __init__(self, memory_enabled, saved_memories):
        self.memory_enabled = memory_enabled
        self.saved = dict(saved_memories)

    def new_chat(self):
        self.chat = {}
        if self.memory_enabled:
            self.chat.update(self.saved)

    def tell(self, slot, value, remember=False):
        self.chat[slot] = value
        if remember and self.memory_enabled:
            self.saved[slot] = value

    def missing(self):
        return [s for s in SLOTS if s not in self.chat]

off = Assistant(memory_enabled=False, saved_memories={})
off.new_chat()
off.tell("seat", "window", remember=True)
off.new_chat()
print("memory off, new chat, still to ask:", off.missing())

on = Assistant(memory_enabled=True, saved_memories={})
on.new_chat()
on.tell("seat", "window", remember=True)
on.tell("from", "Bangalore", remember=True)
on.new_chat()
print("memory on, new chat, still to ask :", on.missing())
print("saved memories:", on.saved)
on.saved.clear()
on.new_chat()
print("after deleting the memories, to ask:", on.missing())
```

**Reading the output**

- Memory off asks all 5 slots again, even though a seat was told in the first chat.
- Memory on asks 3 slots: `date`, `airline` and `passengers`. The saved `from` and `seat` were loaded.
- After the saved memories are cleared, it asks all 5 again. Deleting the memory is the user's switch.
- The remember flag mimics the keyword "remember" in the scenario. Only a message with it saves a slot.

**Line by line**

- `self.chat` is the short-term memory. It is rebuilt in `new_chat`.
- `self.saved` is the long-term memory. It survives `new_chat`.

### Stage B: the token arithmetic of short-term memory

We reproduce the 54 turns first.

```python
window = 8192
turn = 150
print("turns if the whole window held only turns:", window / turn)
print("whole turns:", window // turn)
```

The output is `54.61333333333334` and `54`. Whole turns only, so 54.

Now the budget of the assembled window. One part is added at a time, then the shares are read.

```python
parts = {
    "System and instructions": 120,
    "Tools": 80,
    "Long-term memory": 60,
    "Conversation history": 300,
    "Retrieved knowledge": 250,
}
task = 40
used = sum(parts.values())
total = used + task
print("used by the system:", used)
print("left for the current task:", task)
print("whole call:", total)
for window in (8192, 1_000_000):
    print(f"window {window:>9,}: call is {100 * total / window:.3f} percent of it")
print("task share of the call:", round(100 * task / total, 1), "percent")
for name, n in parts.items():
    print(f"{name:25s}{n:4d}{100 * n / total:7.1f} %")
```

**Reading the output**

- The system uses 810 tokens and 40 are left. The whole call is 850.
- That is 10.376 percent of an 8192 window and 0.085 percent of a 1M window.
- The task is 4.7 percent of the call. Conversation history (35.3 percent) and retrieved knowledge (29.4 percent) are the biggest parts.

**Line by line**

- `{window:>9,}` right-aligns the window size and adds thousands separators.
- The loop prints each part's share of the call, so the biggest consumer is visible.

Last, trimming and summarising, with the example's numbers: a turn is 150 tokens and its summary 30.

```python
window = 8192
turn = 150
summary = 30
n_turns = 10

full = n_turns * turn
trimmed = 2 * turn
summarised = n_turns * summary
print("10 turns, full buffer      :", full, "tokens")
print("keep only the last 2 turns :", trimmed, "tokens")
print("one summary per turn       :", summarised, "tokens")
print("saving from summaries      :", round(100 * (1 - summary / turn)), "percent per turn")
print("turns that fit in 8192, full     :", window // turn)
print("turns that fit in 8192, summaries:", window // summary)

history = [f"turn {i}" for i in range(1, 5)]
kept = history[-2:]
print("trimming a 4-turn history keeps:", kept, "and loses:", history[:-2])
```

**Reading the output**

- Ten full turns cost 1500 tokens. Keeping only the last two costs 300. Ten one-per-turn summaries also cost 300.
- A summary saves 80 percent per turn. In an 8192 window, 273 summaries fit against 54 full turns.
- Trimming a 4-turn history keeps turns 3 and 4 and loses turns 1 and 2 for good.
- **Where it fails.** The summaries here are a fixed 30 tokens. A real summary can drop a detail that the later question needs. The count says nothing about quality.

**Line by line**

- `history[-2:]` is the trimming rule: the last two items.
- `window // summary` uses integer division, because a half summary cannot fit.

### Stage C: retrieval from a memory stream, one mark at a time

Stage 1 uses recency alone. Raw recency is the decay raised to the hours since the memory.

```python
import numpy as np

lines = ["07:00 coffee", "09:30 election", "11:00 groceries", "14:00 town hall"]
hours = np.array([11.0, 8.5, 7.0, 4.0])
raw = 0.995 ** hours
print("raw recency:", np.round(raw, 4))
best = np.argsort(-raw)[:2]
print("top 2 by recency alone:", [lines[i] for i in best])
```

The output has the hand numbers `[0.9464 0.9583 0.9655 0.9801]`. Recency alone picks the town hall and the groceries, not the election chat.

Stage 2 scales each mark to 0 to 1 and adds importance.

```python
import numpy as np

lines = ["07:00 coffee", "09:30 election", "11:00 groceries", "14:00 town hall"]
hours = np.array([11.0, 8.5, 7.0, 4.0])
importance = np.array([1, 8, 2, 7], dtype=float)

def min_max(x):
    span = x.max() - x.min()
    return np.zeros_like(x) if span == 0 else (x - x.min()) / span

recency = min_max(0.995 ** hours)
imp = min_max(importance)
print("recency scaled   :", np.round(recency, 3))
print("importance scaled:", np.round(imp, 3))
score = recency + imp
print("recency + importance:", np.round(score, 3))
order = np.argsort(-score, kind="stable")[:2]
print("top 2:", [lines[i] for i in order])
```

The scaled recency `[0. 0.353 0.567 1.]` matches the 0.353 of the worked example. With two marks, the top two are already the two Maria memories (1.857 and 1.353). The grocery list scores 0.71.

Stage 3 adds relevance: the cosine of each memory vector with the query vector.

```python
import numpy as np

lines = ["07:00 coffee", "09:30 election", "11:00 groceries", "14:00 town hall"]
hours = np.array([11.0, 8.5, 7.0, 4.0])
importance = np.array([1, 8, 2, 7], dtype=float)
vectors = np.array([
    [0.0, 0.1, 0.9, 0.2],
    [0.9, 0.3, 0.0, 0.0],
    [0.0, 0.2, 0.5, 0.8],
    [0.5, 0.9, 0.0, 0.0],
])
query = np.array([0.4, 0.8, 0.1, 0.2])

def min_max(x):
    span = x.max() - x.min()
    return np.zeros_like(x) if span == 0 else (x - x.min()) / span

def cosine(M, q):
    return M @ q / (np.linalg.norm(M, axis=1) * np.linalg.norm(q))

raw_rel = cosine(vectors, query)
print("raw relevance (cosine):", np.round(raw_rel, 4))
recency = min_max(0.995 ** hours)
imp = min_max(importance)
rel = min_max(raw_rel)
score = recency + imp + rel
print("scaled relevance      :", np.round(rel, 3))
print("total score           :", np.round(score, 3))
order = np.argsort(-score, kind="stable")[:2]
print("retrieved:", [lines[i] for i in order])
```

The raw relevance of the 14:00 line is 0.9692 and of the coffee line 0.2456. The totals are `[0. 1.962 0.946 2.857]`, exactly the hand numbers.

Stage 4 is the full function with weights, so that each mark can be switched on alone.

```python
import numpy as np

stream = [
    ("07:00", "Woke up and brewed coffee", 11.0, 1, [0.0, 0.1, 0.9, 0.2]),
    ("09:30", "Discussed the election with Maria", 8.5, 8, [0.9, 0.3, 0.0, 0.0]),
    ("11:00", "Reviewed the grocery list", 7.0, 2, [0.0, 0.2, 0.5, 0.8]),
    ("14:00", "Maria mentioned a Friday town hall", 4.0, 7, [0.5, 0.9, 0.0, 0.0]),
]
query = np.array([0.4, 0.8, 0.1, 0.2])

hours = np.array([m[2] for m in stream])
importance = np.array([m[3] for m in stream], dtype=float)
vectors = np.array([m[4] for m in stream])

def min_max(x):
    span = x.max() - x.min()
    return np.zeros_like(x) if span == 0 else (x - x.min()) / span

def cosine(M, q):
    return M @ q / (np.linalg.norm(M, axis=1) * np.linalg.norm(q))

def retrieve(w, decay=0.995, k=2):
    recency = min_max(decay ** hours)
    imp = min_max(importance)
    rel = min_max(cosine(vectors, query))
    score = w[0] * recency + w[1] * imp + w[2] * rel
    order = np.argsort(-score, kind="stable")[:k]
    return score, order

score, order = retrieve((1, 1, 1))
print("equal weights:", np.round(score, 3))
print("retrieved:", [stream[i][1] for i in order])

for name, w in [("recency only", (1, 0, 0)), ("importance only", (0, 1, 0)),
                ("relevance only", (0, 0, 1)), ("equal weights", (1, 1, 1))]:
    score, order = retrieve(w)
    print(f"{name:16s}", [stream[i][0] for i in order], np.round(score, 3))

score, order = retrieve((1, 1, 1), decay=0.9)
print("decay 0.9, equal ", [stream[i][0] for i in order], np.round(score, 3))
```

**Reading the output**

- Equal weights give `[0. 1.962 0.946 2.857]` and retrieve the two Maria lines, as in the example.
- **The surprise.** Recency alone retrieves 14:00 and 11:00, the grocery list (0.567), not the election chat. Importance alone retrieves 09:30 and 14:00.
- Relevance alone also finds 14:00 and 09:30, the two Maria memories. In this tiny stream relevance is enough. In a real stream with hundreds of lines, a relevant but unimportant line would also come up.
- A decay of 0.9 changes the 09:30 total from 1.962 to 1.885 and the grocery total from 0.946 to 0.859. The ranking does not change.
- **Where it fails.** Scaling four items makes the lowest memory score 0 on every mark, so the coffee line always scores 0 here. That is a side effect of scaling, not a verdict that the coffee memory is worthless.

**Line by line**

- `min_max` returns zeros when every value is equal, to avoid dividing by zero.
- `kind="stable"` makes ties go to the earlier memory, so every run gives the same output.
- `w[0] * recency + w[1] * imp + w[2] * rel` is the formula of the worked example.

### Stage D: semantic memory is updated in place, episodic memory is appended

First the example of moving city.

```python
semantic = {"user.city": "Bangalore"}
episodic = []

def move_to(city, when):
    episodic.append((when, "moved to " + city))
    semantic["user.city"] = city

move_to("Chennai", "2026-12-01")
print("semantic facts:", semantic, "| count:", len(semantic))
print("episodic log  :", episodic, "| count:", len(episodic))
move_to("Pune", "2026-12-20")
print("semantic facts:", semantic, "| count:", len(semantic))
print("episodic log  :", episodic, "| count:", len(episodic))
```

**Reading the output**

- After the first move there is 1 semantic fact (`Chennai`) and 1 episodic entry. After the second move there is still 1 semantic fact (`Pune`), and 2 episodic entries.
- Semantic memory always holds the current truth. Episodic memory grows with each event.

**Line by line**

- The dictionary assignment overwrites the old value. The list append keeps every event.

Now the stored profile of Asha Rao. A missing preference means a question to the user.

```python
import json

semantic_memory = json.loads("""
{
  "user.name": "Asha Rao",
  "user.role": "ML Engineer",
  "user.pref.language": "Python",
  "project.repo": "ml-pipeline",
  "project.test_framework": "pytest",
  "project.style_guide": "PEP8 + type hints"
}
""")

def recall(prefix):
    return {k: v for k, v in semantic_memory.items() if k.startswith(prefix)}

def answer_language(memory):
    language = memory.get("user.pref.language")
    return language if language else "ask the user which language"

print("keys stored:", len(semantic_memory))
print("user facts:", recall("user."))
print("write a code ->", answer_language(semantic_memory))
print("empty memory ->", answer_language({}))
```

- Six keys are stored and three begin with `user.`.
- "Write a code" gives `Python` with no question. With an empty memory the assistant has to ask.

Last, the deck's request, "write a test for `normalize_scores()`", uses two project facts. Then one fact changes.

```python
import json

semantic_memory = json.loads("""
{
  "user.name": "Asha Rao",
  "user.role": "ML Engineer",
  "user.pref.language": "Python",
  "project.repo": "ml-pipeline",
  "project.test_framework": "pytest",
  "project.style_guide": "PEP8 + type hints"
}
""")

def recall(prefix):
    return {k: v for k, v in semantic_memory.items() if k.startswith(prefix)}

def plan_test(function_name):
    project = recall("project.")
    framework = project["project.test_framework"]
    style = project["project.style_guide"]
    hints = "type hints" in style
    header = "import pytest" if framework == "pytest" else "import unittest"
    signature = f"def test_{function_name}() -> None:" if hints else f"def test_{function_name}():"
    return header, signature

print("project facts:", recall("project."))
header, signature = plan_test("normalize_scores")
print(header)
print(signature)

semantic_memory["project.test_framework"] = "unittest"
header, signature = plan_test("normalize_scores")
print("after the fact changes:", header)

empty = {}
missing = [k for k in ("project.test_framework", "project.style_guide") if k not in empty]
print("without memory the agent must ask about:", missing)
```

**Reading the output**

- The plan is `import pytest` and a function with `-> None`, the deck's generated test.
- After one fact is overwritten, the header changes to `import unittest`. Memory is a table that can be edited, which is why a stale fact is a real risk.
- With an empty memory, two questions must be asked of the user.

**Line by line**

- `recall("project.")` is a prefix lookup. A real store would find facts by embedding similarity.
- `"type hints" in style` treats the style guide as free text. A stricter store would keep separate fields.

### Stage E: a skill library that composes

Stage 1 registers one skill and calls it.

```python
library = {}

def skill(name):
    def register(fn):
        library[name] = fn
        return fn
    return register

@skill("mineWoodLog")
def mine_wood_log(log):
    log.append("find oak_log, walk to it, dig it")

log = []
library["mineWoodLog"](log)
print(log)
print("skills in library:", len(library))
```

The output is the one step and `skills in library: 1`. The decorator stores the function under its name.

Stage 2 adds the list of skills each one uses, so that a skill can be composed from others, and counts the reuse.

```python
library = {}

def skill(name, uses=()):
    def register(fn):
        library[name] = {"fn": fn, "uses": tuple(uses)}
        return fn
    return register

@skill("mineWoodLog")
def mine_wood_log(log):
    log.append("find oak_log, walk to it, dig it")

@skill("craftPlanksAndSticks")
def craft_planks_and_sticks(log):
    log.append("craft planks and sticks")

@skill("mineCobblestone")
def mine_cobblestone(log):
    log.append("mine cobblestone")

@skill("craftStonePickaxe", uses=("mineWoodLog", "craftPlanksAndSticks", "mineCobblestone"))
def craft_stone_pickaxe(log):
    for dep in library["craftStonePickaxe"]["uses"]:
        library[dep]["fn"](log)
    log.append("craft stone_pickaxe")

@skill("craftStoneSword", uses=("mineWoodLog", "mineCobblestone"))
def craft_stone_sword(log):
    for dep in library["craftStoneSword"]["uses"]:
        library[dep]["fn"](log)
    log.append("craft stone_sword")

def reach(name):
    seen, stack = set(), [name]
    while stack:
        n = stack.pop()
        if n not in seen:
            seen.add(n)
            stack.extend(library[n]["uses"])
    return seen

log = []
library["craftStonePickaxe"]["fn"](log)
for step in log:
    print("-", step)
print("skills in library:", len(library))
for name in library:
    users = [k for k, v in library.items() if name in v["uses"]]
    print(f"{name:22s} calls {len(library[name]['uses'])} skills, called by {len(users)}")
print("craftStonePickaxe reaches", sorted(reach("craftStonePickaxe")))
```

**Reading the output**

- Running the pickaxe prints four steps in order: wood, planks, cobblestone, craft. Each is a saved skill, not new code.
- The library has 5 skills. `mineWoodLog` and `mineCobblestone` are each called by 2 skills, so the sword cost almost nothing to add.
- The pickaxe reaches 4 skills in total, itself included.
- A wrong value would be a skill that shows 0 callers although a composed skill uses it. That means the `uses` list and the function body disagree.

**Line by line**

- `skill(...)` is a decorator that records the function and the names it uses. Keeping `uses` as data makes the library inspectable.
- The loop over `uses` is composition: the composed skill runs its parts in order.

### Stage F: where a memory lives, and reading an external store by similarity

We print the hybrid table, then build a store of 1,000 random unit vectors and recall one from a noisy query. This shows how an external memory is read (by similarity, top 3) and when it fails.

```python
import numpy as np

memory_types = [
    ("trajectory", "short-term", "model-native"),
    ("episodic", "long-term", "external"),
    ("semantic", "long-term", "external"),
    ("procedural", "long-term", "either"),
]
for name, kind, home in memory_types:
    print(f"{name:11s} {kind:10s} {home}")

rng = np.random.default_rng(7)
dim = 8
store = rng.normal(size=(1000, dim))
store /= np.linalg.norm(store, axis=1, keepdims=True)

def recall(noise, target=123, k=3):
    q = store[target] + noise * rng.normal(size=dim)
    q /= np.linalg.norm(q)
    sims = store @ q
    order = np.argsort(-sims)
    rank = int(np.where(order == target)[0][0]) + 1
    return order[:k].tolist(), np.round(sims[order[:k]], 3).tolist(), rank

for noise in (0.05, 0.5, 1.5):
    ids, sims, rank = recall(noise)
    print(f"query noise {noise}: top-3 ids {ids} similarity {sims} rank of true memory {rank}")

hits = sum(recall(1.0, target=t)[2] <= 3 for t in range(200))
print("true memory inside top 3 at noise 1.0:", hits, "of 200")
print("fraction of the store returned per query:", 3 / len(store))
```

**Reading the output**

- The first four lines are the table: only the trajectory is model-native.
- With a nearly clean query (noise 0.05) the true memory ranks first, at similarity 0.984.
- At noise 0.5 it drops to rank 29, and at 1.5 to rank 674. At noise 1.0 the true memory lands in the top 3 in only 4 of 200 trials.
- Each query returns 3 of 1,000 memories, 0.3 percent of the store. That is the point of external memory: the window gets only what matches.
- These are random 8-number vectors. Real embeddings have hundreds of numbers, and their failures look different. The block shows only that retrieval quality depends on the query.

**Line by line**

- `store /= np.linalg.norm(...)` makes every row length 1, so a dot product is a cosine.
- `np.argsort(-sims)` sorts from the most to the least similar.
- `rng` is called inside `recall`, so the noise differs per call but is repeatable for a fixed seed.

## Lab: score a memory stream

- Press Play to score the four memories one by one.
- The bar for each memory is split into three coloured parts, one for each mark, multiplied by its weight.
- The two longest bars are outlined: they are the retrieved memories.
- The default settings reproduce the printed 2.857 and 1.962.

<BitsMemoryRecallLab />

**What each control does.**

- **Play, Step, Reset** reveal the memories in time order, one per step, then show the ranking. Reset shows everything.
- **recency weight, importance weight, relevance weight** set $\alpha_r$, $\alpha_i$ and $\alpha_c$ from 0 to 2.
- **decay per hour** sets the base of the recency mark, from 0.800 to 0.999. A lower value forgets faster.
- **scaling** switches between the 0 to 1 scaling of the worked example and raw values (importance divided by 10, recency and relevance as computed).

**Try it yourself.**

1. Leave the defaults. The 14:00 memory scores 2.857 and 09:30 scores 1.962. Drag decay to 0.900. The scores become 2.857 and 1.885, and the grocery list falls from 0.946 to 0.859. The ranking does not change.
2. Set the importance weight and the relevance weight to 0, so only recency counts. The two retrieved memories are 14:00 (1.000) and 11:00, the grocery list (0.567). Recency alone pulls in the groceries and drops the election chat.
3. Return to the defaults and switch scaling to raw values. The coffee line, which was 0, now scores 1.292, and the others score 2.444, 1.582 and 2.649. The two Maria lines still win, but the gap to the third memory is smaller. Scaling decides how big the gaps look, not who wins here.

## Common mistakes

- **Treating memory as one thing.** It feels simpler. A diary entry, a fact and a recipe are read in different ways. Name the type first, then choose the store.
- **Keeping everything in the window.** It needs no extra system. The window is finite, costs more per call, and recall drops as it fills. Keep only what is read every step there, and move the rest to long-term stores.
- **Retrieving by recency alone.** Recent memories feel relevant. In the example, recency alone retrieves the grocery list over the election chat. Combine recency, importance and relevance.
- **Adding a second fact instead of updating the first.** Appending "lives in Chennai" next to "lives in Bangalore" feels safe. The assistant then holds two contradicting facts. Update semantic facts in place and keep the history in episodic memory.
- **Believing the assistant remembers because the model does.** The continuity feels like the model's. The model is stateless, and the application around it resends the history and the memory. Memory is a component you design.

## Practice questions

:::note Added for this site
The recording had no quiz, and the deck has none. These questions were written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> A model is asked "What is my name?" with no history and no memory. Why can it not answer?</summary>

- An LLM is stateless: nothing persists between calls.
- Only the text sent in the current call is visible, and the name is not in it.
- Memory has to be supplied by the application around the model.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Put each into short-term or long-term memory: the last three turns, last week's support ticket, the company's refund policy.</summary>

- The last three turns are short-term (working) memory.
- Last week's ticket is long-term, episodic.
- The refund policy is long-term, semantic.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Which of episodic, semantic and procedural memory holds each of these? (a) "the user prefers pytest", (b) "on Tuesday the deploy failed because of a missing key", (c) a saved routine that adds an endpoint with tests.</summary>

- (a) is semantic, a fact that stays true.
- (b) is episodic, an event with a time.
- (c) is procedural, a skill the agent can run.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A window holds 8192 tokens. A turn averages 150 tokens and its summary 30. How many whole turns fit without and with summaries, and why is the first number an upper bound?</summary>

- Without summaries: $8192 / 150 = 54.6$, so 54 turns.
- With summaries: $8192 / 30 = 273.07$, so 273.
- The window also holds the system prompt, tools, memory and retrieved text, so fewer turns fit in practice.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A memory has recency 0.5, importance 0.8 and relevance 0.2 after scaling. What is its score with weights 1, 1 and 1, and with weights 0, 1 and 2?</summary>

- With equal weights the score is $0.5 + 0.8 + 0.2 = 1.5$.
- With weights 0, 1 and 2 it is $0 \times 0.5 + 1 \times 0.8 + 2 \times 0.2 = 1.2$.
- Changing the weights changes which memories rank first, so the weights are a design choice to tune.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> A user says they moved from Bangalore to Chennai. Say what happens in semantic memory and in episodic memory, and why.</summary>

- Semantic memory replaces "Bangalore" with "Chennai". It holds the current truth, and a second fact would contradict the first.
- Episodic memory appends an event: "moved to Chennai" with a date.
- Episodic entries may later expire or be compressed. The semantic fact is curated in place.

</details>

<details>
<summary><strong>Q7 (Medium).</strong> Why is the trajectory model-native, while episodic memory is usually external?</summary>

- The trajectory is read at every step, so keeping it in the context window needs no extra call.
- Episodic memory grows with every task and must persist across sessions.
- The window is finite and costly, so episodic memory is stored externally and only the top matches are loaded.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> In the top-k experiment the true memory fell to rank 674 at noise 1.5. What does that suggest for an agent that builds its recall query from a vague user message?</summary>

- Retrieval quality depends on the query.
- A vague message may not land near the stored memory, and the agent then gets confident-looking but wrong memories.
- Rewrite the query from the task first, and keep the number of retrieved memories small enough to inspect.

</details>

## Go deeper

The deck cites these. None was opened for these notes except where stated.

- Park et al. (2023), Generative agents: interactive simulacra of human behavior, arXiv 2304.03442. The scoring details above come from a web-search summary read on 28 November 2026 and are not confirmed.
- Sumers et al. (2024), Cognitive architectures for language agents (CoALA), for the memory taxonomy.
- Wang et al. (2023), Voyager, arXiv 2305.16291, for the skill library.
- Packer et al. (2023), MemGPT, arXiv 2310.08560, and Zhong et al. (2024), MemoryBank, for external memory.
- Liu et al. (2024), Lost in the middle, for the drop in recall as context grows.
- Course readings (R2): Liu et al. (2024), the RAISE memory-enhanced agent (arXiv 2401.02777), and Du (2026), a survey of memory for autonomous LLM agents (arXiv 2603.07670).

## Check yourself

- I can say why an LLM is stateless and what turns it into an agent.
- I can name short-term, episodic, semantic and procedural memory and give an example of each.
- I can count how many turns fit in a window, and what a summary saves.
- I can score a small memory stream by recency, importance and relevance by hand.
- I can say what trimming, summarisation and compaction each keep and lose.
- I can say which memory types live in the model and which in external stores, and why.

## Where to go next

- **Next chapter**: [Context engineering, personalisation and privacy](/docs/bits/conversational-ai/session-6/context-engineering), which decides which memory enters each call and how to govern what is stored.
- **Related**: [Context, memory and orchestration](/docs/bits/conversational-ai/session-4/context-memory-orchestration), which compares a buffer, a window and a summary by tokens per turn.
