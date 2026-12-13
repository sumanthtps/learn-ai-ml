---
id: bits-conv-course-map
title: "Conversational AI: course map"
sidebar_label: "0 · Course map"
sidebar_position: 0
slug: /bits/conversational-ai/course-map
description: "The module plan, the 16 lectures, outcomes, evaluation scheme, prerequisites and first-session outline for the BITS course S1-26_AIMLCZG521, Conversational AI."
tags: [bits, conversational-ai]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** This course teaches how to design, build, evaluate and safely ship conversational agents that understand language, remember, use tools and retrieve knowledge, over 16 lectures in 4 modules.

:::tip Before you start
- You should already know the basics of natural language processing and deep neural networks. If tokens and embeddings feel rusty, see [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization) and [Embeddings](/docs/bits/llm-for-gen-ai/session-1/embeddings).
- Reading time: about 12 minutes.
- After this chapter you can name the four modules and what each lecture covers, state how marks are split and which rules are strict, and list what you must know before starting.
:::

## In brief

- **The subject**: how to build a system that understands natural language and generates it.
- **The course description**: design and build real conversational AI agents that can think, plan and act on their own.
- **The method**: start from large language models, then augment them with memory, tools and information retrieval.
- **The target**: production-ready skills, from architecture and security to ethics, defences and monitoring.
- **The shape**: 16 sessions, 4 modules, 2 assignments, quizzes, a closed-book mid-term and an end-semester exam.
- **Everyday picture**: a very good reasoning model is like a brilliant person locked in a room with no phone and no notebook. This course gives it hands (tools) and a memory.

## How these notes map to class meetings

The sessions on this site follow the class meetings in order, one recording each. The lecture decks use their own numbering, so the table gives both.

| Site session | Class meeting | What it covers | Lecture deck |
| --- | --- | --- | --- |
| [Session 1](/docs/bits/conversational-ai/session-1/what-is-conversational-ai) | 24 Oct 2026 | Conversational AI, building blocks, agent life cycle, protocols, tokens | Lecture 1 |
| [Session 2](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows) | 31 Oct 2026 | Tokenisation, embeddings, transformers, generation, prompt structure | Lecture 2 (first half) |
| [Session 3](/docs/bits/conversational-ai/session-3/reasoning-prompts) | 14 Nov 2026 | Reasoning prompts, structured outputs, design patterns, memory demo, start of Lecture 3 | Lecture 2 (second half) and the start of Lecture 3 |
| [Session 4](/docs/bits/conversational-ai/session-4/architecture-and-conversation-state) | 21 Nov 2026 | Conversation state, the turn loop, context, memory, orchestration, model choice, mixture of experts | Lecture 3 |
| [Session 5](/docs/bits/conversational-ai/session-5/efficient-models) | 28 Nov 2026 | Efficient models and tiering, quantisation, KV cache, token economics, function calling, ReAct agents | Lecture 3 (end) and Lecture 4 |
| [Session 6](/docs/bits/conversational-ai/session-6/memory-types) | 5 Dec 2026 | Memory types, context engineering and privacy, encoders and embeddings, vector search (IVF, HNSW, PQ); BM25, hybrid search and vector databases from the deck | Memory deck and the embeddings and vector databases deck |
| [Session 7](/docs/bits/conversational-ai/session-7/product-quantization) | 12 Dec 2026 | Product quantization, BM25 and reciprocal rank fusion, vector databases, why RAG, chunking and the exam structure | Embeddings deck (end) and the RAG deck (first half) |

Session 5 has five chapters: [Efficient models and model tiering](/docs/bits/conversational-ai/session-5/efficient-models), [Quantisation, KV cache and paged attention](/docs/bits/conversational-ai/session-5/quantization-and-kv-cache), [Token economics and self-hosting](/docs/bits/conversational-ai/session-5/token-economics), [Function calling and JSON schema](/docs/bits/conversational-ai/session-5/function-calling) and [ReAct and production agents](/docs/bits/conversational-ai/session-5/react-agents), with a [revision sheet](/docs/bits/conversational-ai/session-5/cheatsheet).

The session 5 pages carry interactive labs: model tiering, quantisation, KV cache, tool call and ReAct loop.

Session 6 has six chapters: [Short-term memory and long-term memory](/docs/bits/conversational-ai/session-6/memory-types), [Context engineering, personalisation and privacy](/docs/bits/conversational-ai/session-6/context-engineering), [Encoder models and embeddings](/docs/bits/conversational-ai/session-6/encoders-embeddings), [Vector search with HNSW, IVF and PQ](/docs/bits/conversational-ai/session-6/vector-search), [Sparse retrieval, BM25 and hybrid search](/docs/bits/conversational-ai/session-6/bm25-hybrid) and [Vector databases and the enterprise pipeline](/docs/bits/conversational-ai/session-6/vector-databases), with a [background page](/docs/bits/conversational-ai/session-6/before-you-start) and a [revision sheet](/docs/bits/conversational-ai/session-6/cheatsheet). The recording covers the memory chapters, the encoders and the vector-search material. The BM25 and vector database chapters follow the slide deck, because the recording ended before them.

The session 6 pages carry interactive labs: memory recall, pooling, HNSW search, IVF probes and hybrid fusion. They have not been opened in a browser yet.

Session 7 has five chapters: [Product quantization and the exact-code problem](/docs/bits/conversational-ai/session-7/product-quantization), [BM25 and hybrid search with RRF](/docs/bits/conversational-ai/session-7/bm25-hybrid), [Vector databases and what they store](/docs/bits/conversational-ai/session-7/vector-databases), [Why RAG, and the RAG framework](/docs/bits/conversational-ai/session-7/why-rag) and [Chunking strategies and chunk arithmetic](/docs/bits/conversational-ai/session-7/chunking), with a [background page](/docs/bits/conversational-ai/session-7/before-you-start) and a [revision sheet](/docs/bits/conversational-ai/session-7/cheatsheet). The class finished the embeddings session first, then started RAG and reached chunking. Re-ranking, grounding, evaluation and agentic RAG are the next class. The chunking pages carry two interactive labs.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| **Conversational AI** | An AI system that converses in natural language | A support chatbot that answers across many turns |
| **Agent** | A system that can plan and act on its own using tools | A bot that books a meeting after checking a calendar |
| **Augmented LLM** | A language model given memory, tools and retrieval | A model that can look up a document before answering |
| **RAG** | Retrieval-augmented generation: fetch content first, then answer from it | Pulling a policy paragraph from a vector database into the prompt |
| **Embedding** | A list of numbers that stands for the meaning of text | Two similar sentences get nearby vectors |
| **EC** | Evaluation component: a block of marks | EC-1 is quizzes plus assignments |
| **Guardrail** | A check placed at a point in the flow to block unwanted behaviour | A filter that stops personal data leaving the system |
| **MCP / A2A** | Standard protocols for tools and for agent-to-agent talk | A tool server that any agent can call the same way |

## The course handout

- **Welcome**: this is the first session of Conversational AI.
- **Prerequisite**: you have already learned what natural language processing is and what deep neural networks are.
- **Materials**: the course handout, the session slides and the hands-on are shared on the course portal.
- **The subject is state of the art**: the question it asks is how to design a system that can understand and generate natural language.

### Course description

- **Goal**: design and build real conversational AI agents that can think, plan and act autonomously.
- **Skills**: develop intelligent systems using large language models.
- **Augmentation**: augment the LLMs using memory, using tools and using information retrieval.
- **Relation to the LLM for Gen AI elective**:
  - Many of you will have taken that elective, and a few will not have. Both cases are fine.
  - The two courses are independent.
  - Wherever a prerequisite is needed, the course gives a quick brush-up.
  - If you have not taken that elective, there is a quick revision of the techniques used for building conversational systems.
- **Production focus**: the course drives towards production-ready skills.
  - System architecture.
  - Security.
  - Ethical considerations: how to build a responsible AI system.
  - Defence: which defence mechanisms are required.
  - Monitoring: how to monitor these systems.
- **Design work**: you will also design certain systems, implement them and evaluate them.

### Structure and books

- **Sessions**: the course is spread across 16 sessions.
- **Modules**: there are 4 modules, detailed further below.
- **Textbook 1**:
  - It is the book you already used for natural language processing, Speech and Language Processing.
  - The 2026 edition is openly available, so you can download it.
  - It is not shared on the portal because of its size.
- **Textbook 2**:
  - It is also freely available: a practical approach to RAG.
  - It is an open online e-book.
  - It is useful for building RAG pipelines, creating embeddings and storing them in vector databases. All such things are discussed in it.
- **Papers**:
  - Some openly available journal and conference papers are discussed across all the sessions.
  - Any paper that is used is shared during the lecture where it is needed.
  - The URLs of freely available resources across the web are included in the slides, so you can always access them.
- **Reference books**:
  - The third book is freely available online, so you can download it.
  - The other three books can be bought if you want them.
- **Core research papers**: they are shared as the course goes on.
- **Why so many papers**: this is an evolving subject, and you need the current state of the art whenever you build an AI system or choose a model.

## The 16 lectures at a glance

- **Lecture 1: Foundations of Conversational and Agentic AI**.
  - The evolution of bots.
  - What an agent is, and so on.
- **Lecture 2: LLM foundations for conversational agents**.
- **Lecture 3: concepts for building conversational systems**, by the plan as spoken:
  - How to hold a conversation.
  - Which part is the memory that stores the conversation states and instances, and very important information, and where it is used.
  - How the components of an AI system communicate with each other in a structured way.
  - The various prompting strategies: what prompt engineering is and the various prompt techniques.
  - How to control the response. This is important and interesting: all LLMs can generate content, by and large text, and now images, audio and video are coming up too. The techniques available for response control come in this part.
  - Orchestration: how we do it when we build any system.
    - A high-level view of it is discussed in Lecture 3.
    - That view connects to the other sessions, and this is made clear in the Session 3 slides.
- **Lecture 4: tool integration and function calling**, a structured way of connecting the components.
- **Lecture 5: memory mechanisms** in augmented LLMs and in agentic concepts.
  - What working memory, or short-term memory, is.
  - How user preferences are stored in long-term memory.
  - What context engineering is.
  - What short-term memory is, and how the context window is managed.
  - What long-term memory is.
- **Lecture 6: embeddings**.
  - You learned embeddings in NLP, as static embeddings using continuous bag of words and GloVe representations.
  - LLMs use contextual embeddings instead.
  - We learn how static embeddings are taken forward into contextual embeddings, and how these embeddings are stored.
- **Vector databases and RAG** (the lectures that follow embeddings).
  - Different vector databases and how content is retrieved from them.
  - From there, RAG: what exactly it is and what the different kinds of RAG are.
  - Advanced RAG, all the way up to agentic RAG, is discussed here.
- **The mid-semester exam** comes after this.
- **After the mid-semester: the agent**.
  - How to build an AI agent.
  - How to plan the workflow for completing the task.
  - If the task is very complex: how to break it into smaller tasks and assign them to multiple agents.
  - How to bring in multiple agents, and the different orchestration techniques. These are carried out in Lecture 10.
- **Evaluation and reliability**:
  - By now we know what an LLM is, what an augmented LLM is and what agentic AI is, and how to build the AI system.
  - The question is how we know it works fine, and how we check that. So we look at evaluation.
  - A new word comes in: **reliability**. How reliable is your AI system, continuously?
  - AI models can keep learning, so the adaptation of the model keeps changing. Building a reliable system is the most important point.
  - Evaluating and testing an AI system is very different from traditional software. We learn how it differs and how to do it.
- **Cost and token economics**:
  - The whole AI system depends on consuming tokens.
  - That is why we buy the Pro versions of ChatGPT, Claude or Gemini. Even Claude Code needs a Pro version.
  - How to use tokens efficiently, and how to manage them, is covered under cost and token economics.
  - How to choose models is also widely discussed.
- **Lecture 12: guardrails**.
  - How to set up guardrails and guard the system.
  - How to create a defence mechanism that prevents data leakage and unwanted access, and protects the most important data.
  - Red-teaming strategies and the safety filters we will use.
  - Guardrails at every point in the flow of the AI system.
- **Production deployment** (the next lecture): continuous integration and deployment, and the rollout strategies.
- **Integration and protocols** (Lecture 14):
  - The standard communication mechanisms and protocols available, such as the Model Context Protocol (MCP) and A2A.
  - How agent-to-agent communication is set up.
  - How agents in a pool across the network, including third-party agents, are accessed. This is the Agent Network Protocol.
- **Lecture 15: responsible AI**.
  - How to build it and how to incorporate ethics.
  - How to mitigate bias.
  - End-to-end deployment.
- **Lecture 16**: revision sessions.

The lecture plan reads as one path from basics to production.

```mermaid
flowchart LR
A["L1 to L3<br/>foundations"] --> B["L4 to L8<br/>tools, memory,<br/>embeddings, RAG"]
B --> C["Mid-semester exam"]
C --> D["L9 to L11<br/>agents, evaluation,<br/>cost"]
D --> E["L12 to L16<br/>guardrails, deployment,<br/>protocols, responsible AI,<br/>revision"]
```

**Figure: the lecture path, with the mid-semester exam after the RAG lectures.**

:::note Correction
The spoken plan names lectures out of step in a few places, and at one point counts "12 lectures" for the four modules. The module table in the next section is the reliable map: 16 lectures in total, grouped L1 to L3, L4 to L8, L9 to L11 and L12 to L16.
:::

## Evaluation scheme

- **EC-1 carries 30%**.
  - **Quizzes**: generally 3 quizzes are conducted, and the best 2 are taken for the final marks. Some of you will miss one quiz, so the extra quiz gives a chance. Together the quizzes carry 10%.
  - **Assignments**: there are two. One is before the mid-semester and the other is after it. Each carries 10%, so together they carry 20%.
  - **Total**: put together, EC-1 is 30 marks.
- **EC-2**: the mid-semester exam, as usual closed book, carries 30 marks.
- **EC-3**: the end-semester exam, after the mid-semester content, carries 40 marks.

<Infographic src="/img/bits-conv/course-map-evaluation.png" alt="Evaluation scheme: quizzes 10 percent, assignments 20 percent, mid-term 30 percent closed book on L1 to L8, end-semester 40 percent open book on L1 to L16" caption="Read the four coloured rows top to bottom, then the dark strip of rules at the bottom." />

- **Reading the figure**: quizzes 10% and assignments 20% make EC-1; the mid-term is 30% closed book on L1 to L8; the end-semester is 40% open book on L1 to L16; the exam dates follow the calendar. The quizzes and assignments are open book.

### Rules to follow strictly

- **Deadlines**: many reminders will be given, but submit your quizzes and assignments by the deadline given.
- **No extensions**: no more extension will be given, because a large pool of students makes it very hard to monitor and control otherwise.
- **No make-ups**: strictly no make-ups for quizzes and assignments.
- **Late work**: all submissions after the announced deadline are not considered for evaluation.
- **Difficulties**: if you face any difficulty, tell the teaching team well in advance.
- **Plagiarism** (from the course material): zero marks and disciplinary action.
- **Webinars**: for experiential learning there are 4 webinars. The dates and the proforma will be shared.
- **Dates still to come**: roughly when the quizzes open, when the assignments open and when the webinars happen will be shared soon, and uploaded on the course portal.
- **Hands-on in class**: some hands-on is done in the class.
- **Tentative plan**: all of this is tentative and can change as the requirement changes.

**A reader would ask: is the assignment in a group or individual?**

- **Group**: it is a group assignment.
- **Forming groups**: you get a chance to form your own group, and a timeline is given. If you do not form a group, the team makes the group for you.

**A reader would ask: will there be a dedicated lab, as in earlier semesters?**

- **Lab access**: yes, you get access very quickly.
- **Use it for**: the webinars and the hands-on.
- **Notebooks**: sometimes the hands-on uses Colab, but the lab can be kept open and used because Colab takes time to load.
- **Assignments**: you can use the lab for assignments too.
- **Why**: open-source lightweight models do not satisfy the user requirement. If you want a very good open-source LLM of your choice, use the lab resource. All of you are urged to use it.

## The four modules

<Infographic src="/img/bits-conv/course-map-architecture.png" alt="Course architecture: four modules and 16 lectures. Foundations L1 to L3, Core Building Blocks L4 to L8, Autonomous Agents L9 to L11, Production Ecosystem L12 to L16" caption="Start at the pink banner, then read the four cards left to right and top to bottom." />

- **Reading the figure**: each card is one module with its lecture range and topics. The banner says conversational AI has moved from rule-based systems to autonomous agents.

| Module | Lectures | Topics |
| --- | --- | --- |
| **1 Foundations** | L1 to L3 | Foundations of conversational and agentic AI and LLM foundations; prompting techniques, structured outputs and response control; system architecture for conversational AI |
| **2 Core building blocks** | L4 to L8 | Tool integration, function calling and the ReAct framework; agent memory, short-term, long-term and hybrid; embeddings and vector databases; RAG pipelines with chunking, re-ranking and contextual retrieval |
| **3 Autonomous agents** | L9 to L11 | Agent planning and multi-agent systems; state management and hierarchical architectures; RAG and agent evaluation with LLM-as-judge; cost optimisation and model routing |
| **4 Production ecosystem** | L12 to L16 | Security: prompt injection, PII and red-teaming; MCP deep dive: client-server, resources and tools; A2A protocol and agent interoperability; ethics, governance and bias mitigation |

The four modules build on each other, as the diagram shows.

```mermaid
flowchart LR
M1["<b>1 Foundations</b><br/>L1 to L3<br/>LLMs, prompting,<br/>system architecture"] --> M2["<b>2 Core building blocks</b><br/>L4 to L8<br/>tools, memory,<br/>embeddings, RAG"]
M2 --> M3["<b>3 Autonomous agents</b><br/>L9 to L11<br/>planning, state,<br/>evaluation, cost"]
M3 --> M4["<b>4 Production ecosystem</b><br/>L12 to L16<br/>security, MCP, A2A,<br/>ethics and governance"]
```

**Figure: the four modules in teaching order, from foundations to production.**

### Module 1: Foundations

- **Where the course stands**: the 16 lectures are split into four modules, and the first module is the foundations, Lecture 1 to Lecture 3.

### Module 2: Building blocks

- **Idea**: the second set is about the building blocks, that is, how to augment the LLM.
- **The limitation**:
  - An LLM by itself, even a very good reasoning model, does not have access to the real world.
  - It does not have a memory to remember what happened before.
- **Hands, called tools**: we have to give it hands to access the real world, and those tools must be accessed in a standard, structured way.
- **Memory**:
  - The model has a naive, built-in memory, or we add an extra memory to the model.
  - We discuss short-term and long-term memories.
  - We discuss embeddings in detail: how to get the contextual embedding and where it is stored.
  - We discuss RAG pipelines in detail. You will have met RAG in NLP, so you already have a good introduction.

Module 2 augments the LLM, step by step.

```mermaid
flowchart LR
L["LLM alone<br/>no real world,<br/>no memory"] --> T["Add tools<br/>hands with standard,<br/>structured access"]
T --> Me["Add memory<br/>short-term and long-term"]
Me --> E["Add embeddings<br/>and a vector database"]
E --> R["Add RAG<br/>retrieve, then answer"]
R --> A["Augmented LLM"]
```

**Figure: what Module 2 adds to a bare LLM.**

### Module 3: Agents

- **Agents**: what an AI agent is, how you plan the flow for an AI agent and when you go for multi-agent systems.
- **Patterns**:
  - In networking you have different patterns.
  - In multi-agent systems too there are different orchestration patterns, and these are discussed.
- **Evaluation**: model evaluation and system evaluation, two different categories of evaluation.
- **Cost optimisation**.
- **Lectures**: this module is L9 to L11.

### Module 4: Production ecosystem

- **Safety mechanisms**.
- **Protocols**: MCP and A2A.
- **Ethical AI**: how to build it.
- **Regulation**: how to follow the various government rules, the Indian rules, the US rules, the UK rules and so on.

## Learning outcomes

- **Where it is stated**: the learning outcomes and the evaluation plan were discussed in the handout and are on the slides.
- **LO1, end-to-end conversational AI systems**: design agents that use vector databases for retrieval, function calling for tools and graph-based workflows for complex reasoning.
- **LO2, cost-effective production solutions**: apply prompt caching, model routing and efficient retrieval to cut token costs by up to 90%, as the course material states.
- **LO3, secure and observable agents**: defend against prompt injection, protect PII and monitor performance, cost and errors.
- **LO4, ethical and governed AI agents**: mitigate bias, keep humans in the loop for critical decisions and comply with AI regulations such as the EU AI Act.

## Prerequisites

- **Python**: used extensively. Functions, classes and basic libraries.
- **ML basics**: what training, inference and evaluation are. These key terms you already know.
- **Neural networks**: you know how a neural network is formed.
  - What parameters mean.
  - What training means.
- **Transformers**: a basic understanding.
- **API basics**:
  - To connect with tools, structured data is used, specifically JSON.
  - REST calls and JSON handling. See [API basics](/docs/bits/api-driven-cloud-architecture/session-1/api-basics).
- **Basic statistics**: the very basic fundamental metrics, precision and recall, and a little probability.
- **Check the portal regularly**.

### Tips from the course material

- **Code every lecture**: run the demo code and change one thing.
- **Use the references**: for the ReAct, DPR and DPO papers, read the abstract and the results.
- **Get an API key or use open-source models**: OpenAI, Anthropic or Google Gemini; low-cost tiers cover the demos.
- **Start assignments early**: there are no extensions.
- **Ask on Canvas**: peer discussion is encouraged.

## Outline of Session 1

- **What conversational AI is**, and the **evolution of chatbots**.
- **Why agents**: today chatbots are built using agents, so why agents are required is discussed.
- **Building blocks**: the components for building chatbots and agentic chatbots.
- **The agentic life cycle** and the different protocols, at a high level.
- **NLP foundations: tokenization**.
  - You did tokenization with NLTK in NLP, word by word.
  - Here we do not use word-wise tokenization. The tokenization is completely different.
- **The context window**, and the database.

Session 1 moves from what conversational AI is to the context window.

```mermaid
flowchart LR
S1["What conversational AI is<br/>and how chatbots evolved"] --> S2["Why agents"]
S2 --> S3["Building blocks<br/>of a chatbot or agent"]
S3 --> S4["Agentic life cycle<br/>and protocols"]
S4 --> S5["Tokenization"]
S5 --> S6["Context window"]
```

**Figure: the outline of Session 1 in order.**

### Introduction to conversational AI

- **Definition**: an AI system that converses in natural language to understand intent, retain context, retrieve knowledge, respond or take action, and generate output in natural language.
- **Scope**: since this is conversational AI, the generative system here is limited to text.
  - Multimodality such as images and generated videos is not discussed.
- **Core capabilities expected** of the conversational system being built:
  - Understand natural language, the first one.
  - Generate natural language: human-like responses.
  - Manage the conversational flow and the context during the conversation, meaning which topic is being discussed with the bot.
  - Remember the conversation history.
- **Multi-turn interaction**:
  - A conversation is not a single one-word question and answer.
  - A conversational system is continuous: a lot of queries and a lot of responses.
  - For every query, the AI system gives a response.

A multi-turn conversation is a loop of query and response, with the context carried along.

```mermaid
flowchart LR
Q["User query<br/>(turn n)"] --> S["AI system<br/>understands, uses<br/>the context so far"]
S --> R["Response<br/>(turn n)"]
R --> C["Conversation history<br/>and context updated"]
C -->|"next query"| Q
```

**Figure: one turn is one query plus one response, and the history feeds the next turn.**
- **What comes next**: the first topic is covered in [What is conversational AI?](/docs/bits/conversational-ai/session-1/what-is-conversational-ai).

## Common mistakes

- **Mistake**: skipping a quiz because only the best 2 of 3 count. **Why it feels right**: one miss is allowed. **Instead**: treat the third as a safety net for illness, not a plan.
- **Mistake**: asking for an extension close to the deadline. **Why it feels right**: it is a normal request in many courses. **Instead**: tell the team well in advance, because late submissions are not evaluated and there are no make-ups.
- **Mistake**: waiting for others to form the assignment group. **Why it feels right**: groups seem to form on their own. **Instead**: form your group in the given timeline, or one is made for you.
- **Mistake**: treating the mid-term like the open-book quizzes. **Why it feels right**: the quizzes and assignments are open book. **Instead**: the mid-term on L1 to L8 is closed book.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> How are the 100 marks split, and which parts are closed book?</summary>

EC-1 is 30: quizzes 10 (best 2 of 3) and two assignments of 10 each. EC-2, the mid-term on L1 to L8, is 30 and closed book. EC-3, the end-semester on L1 to L16, is 40 and open book. Only the mid-term is closed book.

</details>

<details>
<summary><strong>Q2 (Medium).</strong> A student misses the deadline for Assignment 2 by one hour. What happens, and what should they have done?</summary>

The submission is not considered, since there are no extensions or make-ups. They should have told the team well in advance of the deadline if they had any difficulty.

</details>

<details>
<summary><strong>Q3 (Stretch).</strong> Why does the course place embeddings and vector databases before RAG, and RAG before agents?</summary>

An LLM alone has no access to the real world and no memory. Tools and memory fix that. RAG needs embeddings and a store to retrieve from, so those come first. Agents then plan and use all of these pieces together, which is why they come after the mid-term.

</details>

## Check yourself

- I can name the four modules and the lecture range of each.
- I can state the marks for quizzes, assignments, mid-term and end-semester, and which are closed book.
- I can list the strict rules about deadlines, make-ups and plagiarism.
- I can list the prerequisites and check which ones I need to revise.

## Where to go next

- **Next chapter**: [What is conversational AI?](/docs/bits/conversational-ai/session-1/what-is-conversational-ai) starts Session 1 with the definition and the evolution of chatbots.
- **Related**: [Intro to LLMs](/docs/bits/llm-for-gen-ai/session-1/intro-to-llms) refreshes the language-model background used from Lecture 2 onwards.
