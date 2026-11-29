---
id: bits-conv-s1-what-is-conv-ai
title: "What is conversational AI, and how it evolved from chatbots to agents"
sidebar_label: "1 · What is conversational AI"
sidebar_position: 1
slug: /bits/conversational-ai/session-1/what-is-conversational-ai
description: "Definition, everyday examples, market trends and the three levels from rule-based bots to autonomous agents, with two offline demos."
tags: [bits, conversational-ai]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Conversational AI is a system that talks in natural language to understand, reason and act, and it has grown from keyword-matching chatbots (Level 1) through LLM-powered assistants (Level 2) to autonomous agents (Level 3), where the model itself plans the work.

:::tip Before you start
- Read the [course map](/docs/bits/conversational-ai/course-map) to see where this session sits.
- Reading time: about 25 minutes, plus 5 minutes to run the two demos.
- After this chapter you can define conversational AI, name its core capabilities, place a system at Level 1, 2 or 3, and explain why "tools and memory" alone do not make an agent.
:::

## In brief

- **Conversational AI**: a system that converses in natural language to understand intent, retain context, retrieve knowledge, and respond or take action.
- **Three jobs**: understand, reason, act.
- **Everyday examples**: voice assistants (Alexa, Siri, Google Assistant), customer-support bots, and virtual agents in healthcare and HR.
- **Three levels**: rule-based chatbots answer questions, LLM-powered assistants help with tasks, autonomous agents manage outcomes.
- **The dividing line**: at Level 2 the code decides the plan. At Level 3 the LLM decides the plan, acts, observes and revises in a loop.
- **A bank example**: "I lost my card" gets a menu at Level 1, a clarifying question at the intent stage, fluent advice at Level 2 and a blocked card at Level 3.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Turn | One user query plus one response | "Block my card" and "Done" is one turn |
| Multi-turn | A conversation of many turns that must stay coherent | You ask a follow-up and the bot remembers the first question |
| Wake word | The phrase that tells a voice assistant you are talking to it | "Hey Google" |
| ASR, TTS | Automatic speech recognition (speech to text), text to speech | Your voice becomes text, the reply becomes sound |
| Intent, entity | What the user wants; the thing it applies to | Intent: block a card. Entity: the credit card |
| Augmented LLM | An LLM with tools, memory and retrieval (RAG), but with a plan fixed by code | A support assistant that always searches, then answers |
| Agent | An LLM that is given autonomy to plan, act, observe and revise | A bot that tries three cities until it finds stock |
| Autonomy | How much freedom the model has to choose its own steps | Retry up to five times, choosing the tools itself |

## What conversational AI does

- **Multi-turn**: a conversation is made of turns.
  - **Turn**: one user query and one response. That pair is one turn.
  - Our conversation with any of these AI systems is multi-turn: there are many queries, not one.
  - We do not close the window after one answer. We ask the next, related question.
  - The system must **maintain coherence** across those turns.

Every turn leaves something behind for the next one.

```mermaid
flowchart LR
U1["Turn 1<br/>query + response"] --> U2["Turn 2<br/>query + response"]
U2 --> U3["Turn 3<br/>query + response"]
H[("History and<br/>user preferences")]
U1 -.-> H
U2 -.-> H
U3 -.-> H
H -.->|"keeps it coherent"| U3
```

**Figure: turns share one memory, which is what keeps the conversation coherent.**
- **Personalization**: adapting to user preferences.
  - When you open Claude you are always signed in with your credentials, and it remembers you: your profile, which programming language you use, your name and your history.
  - Every bot that is built adapts to its user, so a question follows: how are those user preferences stored?
- **The core capabilities of any AI system**: understand, reason and act. These are the three main objectives.

<Infographic src="/img/bits-conv/s1-intro-definition.png" alt="Definition of conversational AI with six core capabilities and the three jobs understand, reason, act" caption="Read the yellow definition first, then the six capability boxes, then the three jobs along the bottom." />

- **Reading the figure**: the six boxes are NLU (intent and entities), dialogue management (flow and context), NLG (human-like responses), context awareness (conversation history), multi-turn interaction and personalization. Along the bottom, understand covers intent, entities and sentiment, reason covers planning and decomposing multi-step problems, and act covers calling APIs, writing code, retrieving documents and orchestrating agents.

## Examples in daily life

- **Voice assistants**: we talk to Alexa, Siri and Google Assistant.
  - **Early days**: when Alexa came, an LLM was not used in the beginning. It adapted machine-learning concepts.
  - **Today**: Alexa, Google Assistant and Siri use LLMs and agents.
  - **Early behaviour**: you could not just say "play music" and expect it to play. You had to say "Alexa, play music", or "Alexa, open Amazon Music".
- **Wake word**: every time you use the word "Alexa", only then does Alexa understand you are communicating with it.
  - For Siri we say "Hey Siri". For Google we say "Hey Google". That keyword is the **wake word** (or wake-up word).
  - Once the wake word is given, the system understands that we are communicating with it.
- **Speech, not text**: this is not a text chat. Automatic speech recognition (ASR) converts the speech.
- **The voice pipeline**: wake word, then ASR (speech to text), then NLU (natural language understanding), then action, then TTS (text to speech).
  - Example: "Alexa, please open Amazon Music". The system understands that the user is asking to open the Amazon Music app, and opens it.
  - You can tell it further: "play this song", "play this genre". It replies again, and the reply is TTS.
- **Customer support**: a second example. A bank is a pioneer here.
  - **A reader would ask: what are the well-known support bots?** HDFC has Eva. Amazon's shopping assistant is Rufus.
  - There are banking chatbots and e-commerce help.
  - **Eva is rule-based**: HDFC Eva does not have an AI system. It is only a rule-based one.
  - Tier-1 queries are handled 24/7, and complex cases are escalated to humans.
- **Healthcare and HR virtual agents**: healthcare virtual agents and HR assistants are in use.
  - **Analogy, the receptionist**: in healthcare there is a receptionist. She looks at the report and tells you which section to go to: ortho, neuro and so on.
  - **Triage**: in the same way, the agent looks at the symptoms and does the triaging, then suggests care pathways. This is safety-critical.

## Market trends and industry impact

- **Audience knowledge**: the market side is known well already, so it was not discussed at length.
- **What the figures cover**: the conversational AI market by 2030, the growth of ChatGPT users every month, and Fortune 500 companies using AI agents.
- **Figures as stated on the slide** (the sources are the ones the slide names, not checked again here):
  - **Market**: \$41.39B by 2030 (Grand View Research, 2025).
  - **ChatGPT users**: 100M in 2 months, the fastest-growing consumer app (UBS, 2023).
  - **Fortune 500**: 80% using AI agents (Microsoft, November 2025).
- **Industry applications**:
  - **Banking and finance**: about 70% of tier-1 queries handled by AI, up to 60% cost reduction (CoinLaw, AutomationEdge, 2025).
  - **Healthcare**: AI triage cuts emergency-room wait times and enables 24/7 remote monitoring (McKinsey, 2025).
  - **Enterprise software**: agents browse, code, draft contracts and operate tools (Gartner, 2025; DigitalDefynd).
  - **E-commerce**: a 15 to 26% conversion lift from AI-personalised recommendations (Barilliance, MindStudio).

## The evolution journey: from rule-based chatbots to autonomous agents

- **The question now**: how did chatbots evolve, from rule-based chatbots to autonomous agents? This is the evolution journey.

| Era | Technology | Capabilities | Limitations |
| --- | --- | --- | --- |
| 1960s to 1990s | Rule-based (ELIZA, ALICE) | Pattern matching, keyword detection, simple scripted Q&A | No learning, rigid, no context |
| 2000 to 2010 | Statistical ML (SVMs, CRFs, HMMs) | Intent classification, entity extraction | Limited context, hand-crafted features |
| 2010 to 2017 | Deep learning (RNNs, LSTMs, Seq2Seq, attention) | End-to-end learning, better context understanding | Data hungry, task-specific training |
| 2017 to 2020 | Transformers (BERT, GPT-2, T5) | Transfer learning, contextual embeddings | Still needs task-specific fine-tuning |
| 2020 to 2023 | LLMs and generative AI (GPT-3, ChatGPT, Claude, PaLM) | Few-shot learning, general purpose, fluent generation | Hallucinations, no real-time data, no actions |
| 2023 to 2025 | Agentic AI (LLMs, tools, memory, planning) | Execute actions, multi-step reasoning, autonomous workflows | Complex orchestration, scaling challenges, cost optimisation |
| 2025 to 2026 | On-device and multi-modal (SLMs, native multimodality) | Real-time voice and video, privacy-first local processing | Hardware constraints, fragmented ecosystems |

- **Key driver** (stated on the slide): the Transformer (2017), affordable GPU compute and internet-scale data together made LLMs possible.

The table above is easier to read as one timeline.

```mermaid
flowchart LR
A["1960s to 1990s<br/>rule-based<br/>ELIZA, ALICE"] --> B["2000 to 2010<br/>statistical ML<br/>intent and entities"]
B --> C["2010 to 2017<br/>deep learning<br/>RNN, LSTM, Seq2Seq"]
C --> D["2017 to 2020<br/>transformers<br/>BERT, GPT-2, T5"]
D --> E["2020 to 2023<br/>LLMs and<br/>generative AI"]
E --> F["2023 to 2025<br/>agentic AI"]
F --> G["2025 to 2026<br/>on-device and<br/>multi-modal"]
```

**Figure: the evolution journey, one era after another.**

### Rule-based: ELIZA and ALICE

- **ELIZA and ALICE**: you may have met them in an NLP course. They are rule-based.
- **First chatbots**: they came in the 1960s. They were built with medicine in mind, and both acted as a psychologist.
- **Capabilities**: they had predefined questions and answers.
  - If the human's input does not match any stored question, the bot says, very politely, "I don't understand".
  - They had only about 300 words. Keyword detection and simple scripted question and answer were all there was.
- **Limitations**: there is no learning at all. No models, no neural networks, nothing. It is very rigid and has no context.

### Machine-learning models: intent and entity

- **Machine-learning models** such as SVMs, conditional random fields and hidden Markov models came next.
- **What they do**: they identify the intent and the entities in a sentence.
- **A reader would ask: what is an intent and what is an entity?**
  - **Intent**: what the user wants. It is the meaning of the whole sentence.
  - **Entity**: the category or item the intent applies to. It connects the intent to something specific, like an entity relationship of that intent.
  - **Rough rule**: you can think of the verb as the intent and the nouns as the entities, which is the same idea as part-of-speech tagging. Entity extraction is how the intent is tied to the thing.

:::note Correction
The verb-and-noun rule is only a hint. In "block my debit card" the intent is the whole goal (block a card) and the entity is "debit". Intent classification works on the full sentence, not on one word.
:::

### Deep learning

- **Deep learning** with RNNs, LSTMs and sequence-to-sequence models followed.
- **Capabilities**: end-to-end learning.
- **Limitation**: you have to build the dataset and do task-specific training, whether it is a simple question answering or a detailed one.

### Transformers

- **Transformers** then came, with transfer learning and contextual embeddings.
- **Limitation**: they still require task-specific fine-tuning.

### LLMs and generative AI (2020 to 2023)

- **LLMs** (2020 to 2023) are built from transformers.
- **Limitations**: hallucinations, no real-time data and no actions.
- **LLM as a pure reasoning model**: it is intelligent, but it does not know current information and, by itself, it has no memory. It answers whatever it has been trained on so far.
- **Capabilities**: few-shot learning, general purpose, and very fluent, natural responses.

### Agentic AI

- **That was not sufficient**, so agentic AI came.
- **The recipe**: add tools (hands) to the LLM, give it memory to remember, and give it very good reasoning to plan how to execute the task.
- **Capabilities**: it can execute actions, do multi-step reasoning and run autonomous workflows.

### On-device and multi-modal

- **Active research**: a lot of discussion and research is going on in on-device and multi-modal chatbots, using small language models and natively multi-modal models.
- **Capabilities**: real-time voice and video, and privacy-first local processing.
- **Limitations**: hardware constraints and fragmented ecosystems.
- **Where the course stops**: this course stays up to agentic AI, and also covers how to build multi-agent systems.

## Three levels of conversational AI

- **The evolution compressed**: the steps of the journey (1, 2, 3, 4, 5, 6, 7) are put together into three levels.

<Infographic src="/img/bits-conv/s1-intro-three-levels.png" alt="Three level cards: rule-based chatbots, LLM-powered assistants, autonomous AI agents" caption="Read left to right: each level gives the system more initiative and control. The bottom label of each card is what it does." />

- **Reading the figure**: Level 1 (blue) answers questions, Level 2 (green) assists with tasks, Level 3 (orange) manages outcomes. The levels differ in how much initiative and control the system has.

| Level | Name | What it is | Does |
| --- | --- | --- | --- |
| 1 | Rule-based chatbots | Rule-driven and reactive: keyword matching, scripts and decision trees, limited conversational context | Answers questions |
| 2 | LLM-powered assistants | Context-aware, tool-enabled and memory-enabled: LLM understanding and generation, tool calling and API integration, conversation history, memory and RAG | Assists with tasks |
| 3 | Autonomous AI agents | Goal-directed and adaptive: plans and decomposes goals, acts, observes and revises, coordinates multi-step workflows | Manages outcomes |

### Level 1: rule-based chatbots

- **Rule-driven**: it answers based on the keyword. No learning, no training, nothing.
- **Built on**: scripts and decision trees, with limited conversational context. It answers the questions.
- **Eliza, 1966**: keyword match.
  - If the user query matches the keyword, it gives the predefined answer.
  - If the user question does not match any keyword, it says "I do not understand". That is a rule-based chatbot.
- **Use cases**: frequently asked questions, support widgets and static knowledge-base queries.
- **Limitation**: no context. It fails when the input leaves the predefined paths.
- **Example**: the HDFC bot Eva works this way.

A Level 1 bot is a keyword lookup with a fixed fallback.

```mermaid
flowchart TD
Q["User query"] --> M{"Keyword matches<br/>a rule?"}
M -->|"yes"| A["Return the<br/>predefined answer"]
M -->|"no"| F["Reply: I do not<br/>understand"]
```

**Figure: the whole decision path of a rule-based chatbot, with no learning and no context.**

### Level 2: LLM-powered assistants

- **What it is**: context-aware, with LLM-based understanding and generation.
- **Tools and memory**: here there is tool calling and there is memory. It also has RAG, so it can retrieve content.
- **Examples**: ChatGPT and Google Assistant.
- **Intent recognition**: it has intent-recognition capability, through NLP and semantic parsing.
- **Multimodal input**: it accepts text, voice and images. In ChatGPT you can now give voice or an image, so it understands all these modalities (also Gemini).
- **Data-aware answers**: NotebookLM is one example. It uses RAG, because it cites correctly. Amazon Q Business and IBM watsonx Assistant also come under LLM-powered assistants.
- **Task assistance**: it uses tools and APIs to schedule, search and draft (Gemini, Amazon Q Business).
- **Key shift**: from reactive responders to context-aware assistants.
- **Still not an agent**: even with tools, memory and RAG, this is an ML-powered assistant. Why is it not called an agent?

### What separates Level 2 from Level 3

- **A reader would ask: what is the difference between these two levels?**
  - **A learner's answer**: an LLM-powered assistant is used for specific output rendering. After retrieving from RAG, we combine the system prompt and the user's intent with the RAG response, and it generates an output. An autonomous agent is itself an agent with some specific rule or agent card, triggered from an orchestrator or another agent based on the intent the user gave.
  - **The sharper answer**: the LLM-powered assistant is really a **workflow**.
    - We tell it the flow. Such assistants are used for closed-ended solutions.
    - No reasoning is at work, and it cannot plan on its own: **no planning**. We have to tell the plan: call this tool, fetch this memory, give this response.
  - **For an agent**: the LLM itself plans how to execute. That is the difference between an LLM-powered assistant (an LLM workflow) and an AI agent.
- **Autonomy**: autonomy is given to the LLM to do the planning and the reasoning to complete the task. That is the fundamental difference.
- **Augmented LLM**: whenever you have an LLM with tools and memory, Anthropic defines it as an **augmented LLM**, but still not an agent.
  - As the user, through the code, we say: do this at this time, call this tool at this time, retrieve from memory for this, and give the response. The plan is made by us.
- **When it becomes an agent**: when you make the LLM itself do the plan, you give it autonomy to do the reasoning. Then the LLM-powered assistant becomes an agent.
  - It plans and decomposes the goals.
  - It acts, observes and revises.
  - For a complex task you can go for multi-agents, and it coordinates multi-step workflows.
  - It manages the outcomes.
- **Open-ended problems**: for these we generally go for agents.
- **In one sentence**: here the plan is done by the code. There the plan is done by the LLM itself. That is the fundamental difference between an augmented LLM (or LLM-powered assistant) and an autonomous AI agent. The autonomy is given to the LLM.

The difference between Levels 2 and 3 is who writes the plan.

```mermaid
flowchart LR
subgraph L2["Level 2: LLM-powered assistant"]
direction LR
C2["Code fixes the plan:<br/>call this tool, fetch<br/>this memory"] --> X2["LLM generates<br/>the response"]
end
subgraph L3["Level 3: autonomous agent"]
direction LR
G3["Goal given"] --> P3["LLM plans<br/>and reasons"]
P3 --> X3["LLM chooses tools<br/>and acts"]
end
```

**Figure: at Level 2 the code plans and the LLM fills in; at Level 3 the LLM plans.**

**A reader would ask: in an LLM-powered assistant, is the workflow fixed?**

- **Yes, hard-coded**: the workflow is fixed. If this kind of request comes, you call this tool. We do not let the LLM decide which tool to call.
- **For an agent**: we give the list of tools, and the agent decides which tool to call and when.
- **For the assistant**: we tell it, at this step call this tool, in the code.

**A reader would ask: do autonomous agents use an LLM?**

- **Yes**: the LLM does the reasoning and the planning.
- **How it is set up**: we give the list of tools and a memory, and make the LLM decide the sequence of actions. It does the planning and the reasoning.
- **Retries**: if it goes wrong, it goes and tries again several times. If I set the iteration limit to five, that is autonomy.
- **Given the facility**: the agent thinks for itself and does actions, given the facility. I give a set of tools and say what task I want done. That is it.
- **Analogy, the personal assistant**: you give the money and say "book the ticket, plan this". You do not direct "come at 8:00, take the vehicle, go here, go there". He does the actions on his own. That complete instruction is not given.

:::note Correction
A retry limit such as five is a safety cap on the loop, not what makes the system autonomous. Autonomy is that the model chooses the steps and the tools. The cap only stops it from running forever.
:::

**A reader would ask: does an MCP server make a system an agent? RAG enriches the context, but with an MCP server we define the tools.**

- **MCP**: it is a standard protocol to connect with tools and other external parties.
- **Analogy**: HTTP is standardised, and then the MCP protocol came. You can use that protocol anywhere.
- **Analogy, USB**: MCP is like your USB. It is a standardised way of connecting with your tools. You do not write separate code for each tool or a separate strategy for each access. You standardise through MCP, and that is all.
- **Not only for agents**: it is not used only for AI agents. For any LLM that needs to access tools, I use a plugin called MCP. With one connection I can connect all the tools.
- **The follow-up**: once the MCP server and tools are defined, and the client is the LLM interacting, the LLM decides which tool to call. Is that an agent?
  - **An LLM alone is not an agent**: an LLM is purely a model.
  - **How an agent is built**: through an LLM I can build an AI agent. I give the LLM the autonomy to behave in a certain way, and that is called autonomy.
  - **For the architecture question**: if we give only the command or written text, and the LLM decides how to resolve it with the tools we predefined, without our telling it to call this, then this, then this, it behaves as an agent.
  - **Coming later**: autonomy is discussed in every session. A demo with code will show how an LLM-powered assistant becomes an autonomous agent.

## Level 1 and Level 2 side by side

- **Rule-based chatbots (Eliza, 1966)**: keyword match gives the predefined answer. No match gives "I do not understand". Frequently asked questions, support widgets and static knowledge-base queries, with no context.
- **LLM-powered assistants**: ChatGPT and Google Assistant, with intent recognition (NLP and semantic parsing), data-aware assistance and task execution.
  - They use tools and APIs, and they have multi-modal interfaces.
  - They give data-aware answers (NotebookLM), and they use RAG because it cites correctly.
  - Amazon Q Business and IBM Watson Assistant now come under LLM-powered assistants.
  - Tools and APIs let them schedule, search and draft.

## Level 3: autonomous AI agents

- **What it adds**: the components of Level 2 are context-aware and augmented. Level 3 gives some autonomy to the LLM, because the LLM is itself a reasoning model.
- **Planning and tool use**: it breaks goals into subtasks, calls tools (of course, we give the list of tools), checks the results and revises the plan. If it does not get the result, it does the task again.
- **Orchestration**: it coordinates tasks across systems, for example a procurement agent using ERP, vendor APIs and legal databases. Whatever you want, you can use.
- **Learning and adaptation**: it improves through runtime feedback and memory. RLHF applies at model-training time, not at runtime.
- **Enterprise integration**: it acts inside workflows within the granted permissions, for example rerouting orders during supply-chain disruptions.
- **Paradigm shift**: from assistants that help with tasks to agents that pursue goals.
- **Examples**: AutoGPT, BabyAGI, Claude Code, Amazon Bedrock Agents, Agentforce.
- **Claude chat versus Claude Code**: Claude chat is not an agent. Claude Code is agentic.
  - Claude Code takes the task, looks into the code, makes a decision, and rearranges the code on its own as you ask. That has agentic power.
  - The Claude chat interface does not. Whatever you give as a prompt, it gives you a response. You are not giving it the power to change or alter anything.
  - That is the fundamental difference. You will have interacted with both.
- **Permissions**: it acts inside the workflows within the granted permissions. That is the kind of autonomy we give.
- **Planning and reasoning**: here the planning and reasoning are given to the model by autonomy. At Level 2 there is no planning and reasoning: we have to plan.
- **Why "workflow" matters**: workflow is a key term in Anthropic's writing. LLM-based agents and AI agents are one thing. LLM-powered assistants (LLM workflows) are another.
- **Websites versus academics**: some websites claim an LLM workflow is an agent. Anthropic and the academics distinguish clearly when an LLM workflow becomes an AI agent. Look at this particular module for the difference.

:::note Correction
Chat products keep gaining tools, so "Claude chat is not an agent" describes the plain chat interface that only answers a prompt. The test is not the product name: ask who decides the next step, the code or the model.
:::

**A reader would ask: is a system an agent only once it becomes autonomous, otherwise it stays an assistant?**

- **Yes**: that is the difference.
- **Levels of autonomy**: how much liberty to give the reasoning model, and up to what level, is a topic for later.
- **Full autonomy**: we cannot give full autonomy to agents. That is discussed separately, not now.

## Level 2 versus Level 3

- **Why it matters**: understand this well, because many websites claim that Level 2 is also an AI agent. That is not true.
- **Tools and memory exist at both levels.** Level 3 adds an iterative plan, act, evaluate loop. That is the autonomy.

<Infographic src="/img/bits-conv/s1-intro-level2-vs-level3.png" alt="Level 2 as a straight line of four steps and Level 3 as a loop of plan, act, observe" caption="Level 2 on the left runs once from request to result. Level 3 on the right repeats until done." />

- **Reading the figure**: on the left, user request, LLM interprets context, retrieve information or call a tool, return the result for user review. It is often request-driven and the user guides the task. On the right, the user specifies a goal, plan and select an action, act using tools, observe and evaluate the result, then repeat or revise until done or approval is needed.
- **Level 2 flow**: the user request comes in, and the LLM interprets the context.
  - It retrieves information or calls a tool.
  - It returns the result for user review.
- **Level 3 flow**: the user specifies the goal. I want to complete one task.
  - The LLM plans and selects an action.
  - It retrieves information or calls a tool, and acts using tools.
  - It observes the result. If it is not correct, it goes again and repeats.
- **The loop**: Level 2 has no loop. At Level 3 it acts, observes, and if it is not correct it repeats. There is a loop.
- **The deciding difference**: both levels have tools and memory. What differs is whether we give the LLM the autonomy, reasoning and planning power, and set several iterations.
  - You can set a loop limit: try this again and again, five times or three times, until it succeeds.
- **Names**: an LLM with tools and memory is called an **augmented LLM**. This is how Anthropic's writing refers to it. The loop version is an **AI agent**.

The Level 3 loop in words: plan, act, observe, and repeat until done or an iteration cap is hit.

```mermaid
flowchart TD
G["User specifies a goal"] --> P["Plan and select<br/>an action"]
P --> A["Act using tools"]
A --> O["Observe and<br/>evaluate the result"]
O --> D{"Goal met?"}
D -->|"no, and cap not reached"| P
D -->|"yes"| R["Return the result"]
D -->|"cap reached or<br/>approval needed"| H["Stop and hand<br/>back to the user"]
```

**Figure: the loop that separates an agent from an augmented LLM; the cap is a safety limit, not the source of autonomy.**

## Use case: customer-support evolution

- **Scenario**: banking customer support.

<Infographic src="/img/bits-conv/s1-intro-banking-evolution.png" alt="Four rows from rule-based to agentic AI showing the same lost-card message and the bot's replies" caption="Read down the rows: the same card problem gets a more capable answer at each stage." />

- **Reading the figure**: each row is one approach, with its capabilities, a sample dialogue and a verdict. The last row blocks the card itself.

| Approach | What it does | User says | Bot says | Verdict |
| --- | --- | --- | --- | --- |
| Rule-based (2000s) | FAQ matching, keyword detection, fixed responses | "I lost my card" | "For lost card, press 1. For stolen, press 2" | Rigid, frustrating |
| Intent-based (2015) | Intent classification, entity extraction, dialogue flow | "I lost my card" | "I'll help you block your card. Which card, credit or debit?" | Better, but limited |
| LLM-based (2023) | Natural conversation, context understanding, fluent responses | "I think I left my card at the restaurant" | "I understand. Let me help you block it temporarily while you check..." | Natural, but no action |
| Agentic AI (2025) | Everything above, plus access to the banking system, executing transactions, multi-step actions | "I lost my card at City Mall" | "I've immediately blocked your card ending in 1234. I see recent transactions at City Mall, the last one was \$45.20 at Starbucks 2 hours ago. Should I order a replacement card to your home address?" | Proactive, action-oriented |

The same lost-card message gets a more capable path at each stage.

```mermaid
flowchart LR
R1["Rule-based<br/>press 1 for lost,<br/>press 2 for stolen"] --> R2["Intent-based<br/>asks which card,<br/>credit or debit"]
R2 --> R3["LLM-based<br/>explains how to<br/>block it, no action"]
R3 --> R4["Agentic AI<br/>blocks the card,<br/>checks transactions,<br/>offers a replacement"]
```

**Figure: from menu, to question, to advice, to action.**

- **Rule-based**: the user says "I lost my card". The bot replies "for lost card, press 1".
  - We do the same even now when booking LPG gas: for gas booking press 1, for any complaint press 2.
  - That is rule-based. Beyond that we cannot interact with the IVRS system.
  - Similarly, "for stolen, press 2". It is rigid and frustrating: fixed responses, keyword detection.
- **Intent-based**: a machine-learning model does the classification, and entity extraction comes in.
  - The user says "I lost my card". The bot says "I will help you block your card. Which card? What are the last four digits?" and so on.
  - It is better, but limited.
- **LLM-based**: a natural conversation. It understands the context and gives fluent responses, but it takes no action.
  - The user says "I think I left my card at the restaurant". The bot says "I understand, let me help you block it temporarily". It tells the steps for blocking it. It does not go and do it.
- **Agentic AI**: everything above, plus access to the banking system, executing transactions and multi-step actions.
  - The user says "I lost my card at City Mall". The bot says "I have immediately blocked your card ending 1234".
  - It then notes the recent transaction at City Mall, two hours ago, and asks whether to order a replacement card to your home address. It is proactive and action-oriented.
- **The question of autonomy**: are we going to let a bot block the card? That is where the level of autonomy comes into the picture.
  - Blocking a card by an agent has not really come into practice yet. That is why this example was added on purpose.
- **Illustrative impact** (on the slide): resolution time drops from about 15 minutes with a human agent to about 2 minutes with agentic AI, with higher customer satisfaction. This is an illustration, not a measurement.

## Code you can run

:::warning What runs here
Both demos are small, offline and deterministic. They use no model and no network. They are teaching stand-ins written for this site, not code from the class: the intent matcher is a word-overlap scorer, not a trained classifier, and the plan function in the second demo is a plain function standing in for what an LLM would decide.
:::

### Level 1 against the intent stage

The first demo puts a keyword bot next to an intent-and-entity matcher, using the lost-card example.

```python
import re

TREE = {
    "start": ("Press 1 for a lost card, press 2 for a stolen card.", {"1": "lost", "2": "stolen"}),
    "lost": ("Your card is being blocked as lost.", {}),
    "stolen": ("Your card is being blocked as stolen.", {}),
}
KEYWORDS = {"lost": "lost", "stolen": "stolen"}


def rule_bot(text):
    for word, node in KEYWORDS.items():
        if word in text.lower().split():
            return TREE[node][0]
    return "I do not understand."


INTENTS = {
    "block_card": {"lost", "left", "stolen", "missing", "misplaced", "block"},
    "check_balance": {"balance", "much"},
}
CARD_TYPES = {"credit", "debit"}


def intent_bot(text):
    words = set(re.findall(r"[a-z]+", text.lower()))
    scores = {name: len(words & vocab) for name, vocab in INTENTS.items()}
    intent = max(scores, key=scores.get)
    if scores[intent] == 0:
        return "unknown", {}, "I do not understand."
    entities = {"card_type": sorted(words & CARD_TYPES)[0]} if words & CARD_TYPES else {}
    if intent == "block_card" and not entities:
        return intent, entities, "I will help you block your card. Credit or debit?"
    if intent == "check_balance":
        return intent, entities, "Your balance is being fetched."
    return intent, entities, "Blocking your " + entities["card_type"] + " card."


tests = [
    "lost",
    "I lost my card",
    "I think I left my card at the restaurant",
    "my debit card is missing",
    "what is my balance",
    "tell me a joke",
]
for t in tests:
    print("USER:", t)
    print("  level 1 :", rule_bot(t))
    intent, ent, reply = intent_bot(t)
    print("  intent  :", intent, ent, "->", reply)
```

- **Reading the output**:
  - "lost" and "I lost my card" both work for the keyword bot, because the word `lost` is on its list.
  - "I think I left my card at the restaurant" has no listed keyword, so Level 1 prints "I do not understand." The intent matcher still finds `block_card`, because `left` is one of its words, and asks which card.
  - "my debit card is missing" fills the entity `card_type` with `debit`, so the reply is final: "Blocking your debit card."
  - "what is my balance" is a different intent, `check_balance`, which the keyword bot cannot see at all.
  - "tell me a joke" matches nothing in either bot, so both say they do not understand. Matching words is not understanding: an unseen phrasing fails here too.
- **Line by line**:
  - `word in text.lower().split()` is the whole of Level 1: a keyword is either in the sentence or it is not.
  - `scores = {name: len(words & vocab) ...}` counts how many of an intent's words appear in the sentence. The highest count wins.
  - `if scores[intent] == 0` is the off-script guard. Without it, the first intent would win by default.
  - `entities` holds the thing the intent applies to. The intent says what to do, the entity says to what.

### Level 2 against Level 3

The second demo contrasts a fixed workflow with a plan, act, observe loop on a toy goal: find three units of an item.

```python
STOCK = {"Mumbai": 2, "Delhi": 0, "Pune": 5}
PRICE = {"Mumbai": 100, "Delhi": 80, "Pune": 120}


def fixed_workflow(goal):
    calls = ["search_stock(Delhi)", "reply"]
    result = "Delhi has %d units" % STOCK["Delhi"]
    return calls, result


def plan(goal, memory):
    for city in goal["cities"]:
        if city not in memory["tried"]:
            return ("search_stock", city)
    return ("give_up", None)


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


goal = {"units": 3, "cities": ["Delhi", "Mumbai", "Pune"]}
print("GOAL: find 3 units")
calls, result = fixed_workflow(goal)
print("level 2 fixed workflow:", calls, "=>", result)
calls, result = run_agent(goal)
print("level 3 loop, limit 5 :", calls, "=>", result)
calls, result = run_agent(goal, max_steps=2)
print("level 3 loop, limit 2 :", calls, "=>", result)
```

- **Reading the output**:
  - The fixed workflow always runs the same two calls, `search_stock(Delhi)` then `reply`, and reports "Delhi has 0 units". The code decided the plan, so it cannot adapt.
  - The loop tries Delhi (0), then Mumbai (2), then Pune (5), and stops with "Order from Pune, price 120". Each observation changes what it does next.
  - With a step limit of 2 the loop stops after Mumbai and reports that the limit was reached. The limit is a safety cap, and a wrong cap gives a wrong result.
- **Line by line**:
  - `fixed_workflow` never reads the result before choosing the next call. That is Level 2.
  - `plan(goal, memory)` returns the next action from what has been tried. In a real agent an LLM would make this choice.
  - `memory["tried"]` is the agent's memory: it stops the loop from asking Delhi again.
  - `for step in range(1, max_steps + 1)` is the iteration limit. Without it a bad plan could loop for ever.

## More from the course material

- **Slide-only content**: the slide on daily-life examples shows three examples with the wake word pipeline (`Wake word, ASR, NLU, Action, TTS`), tier-1 support handled 24/7 with escalation to humans, and safety-critical triage. These are covered above.
- **Sources named on the slides**: Jurafsky and Martin, Chapter 1 (the textbook T1); Weizenbaum (1966) for ELIZA; Wang et al. (2024), Lewis et al. (2020) and Yao et al. (2023) for the assistant and agent levels; Vaswani et al. (2017) for the Transformer.
- **Slide note**: examples of Level 2 products are representative, and capabilities vary by version and configuration.

## Common mistakes

- **"Tools and memory make it an agent."**
  - Why it feels right: the system calls APIs and remembers things, which looks like acting on its own.
  - What to do instead: ask who chooses the next step. If your code fixes the order of calls, it is an augmented LLM (a workflow). If the model chooses, loops and revises, it is an agent.
- **"Any chatbot with an LLM is an agent."**
  - Why it feels right: some websites label LLM workflows as agents.
  - What to do instead: use the Level 2 and Level 3 test (a loop that plans, acts and observes).
- **"A retry limit of five is what makes it autonomous."**
  - Why it feels right: the loop is visible in the code.
  - What to do instead: treat the limit as a cap. Autonomy is the model's choice of steps and tools.
- **"Keyword matching is understanding."**
  - Why it feels right: it works on the phrasing you test.
  - What to do instead: try off-script phrasings, as demo 1 does. A Level 1 bot fails the moment the input leaves the predefined path.
- **"An agent should be allowed to do everything."**
  - Why it feels right: more autonomy sounds like more help.
  - What to do instead: grant permissions deliberately. Blocking a card is the example: full autonomy is not given.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name the three core objectives of a conversational AI system.</summary>

Understand, reason and act. Understanding covers intent, entities and sentiment. Reasoning covers planning and splitting multi-step problems. Acting covers calling APIs, writing code, retrieving documents and orchestrating agents.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A voice assistant hears "Hey Siri, open the music app". List the pipeline stages in order.</summary>

Wake word, then speech recognition (ASR), then natural language understanding (NLU), then the action (open the app), then text to speech (TTS) for the reply.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A support assistant always runs three fixed steps: search the knowledge base, draft a reply with the LLM, send it. Is it an agent? Why?</summary>

No. It is an augmented LLM, a workflow. The code fixes the plan, so the LLM never chooses the steps. It becomes an agent only when the LLM decides which tool to call, observes the result and revises in a loop.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Which Level does each bank reply belong to: "Press 1 for a lost card", "Which card, credit or debit?", "I understand, here is how to block it", "I have blocked your card"?</summary>

In order: Level 1 rule-based, intent-based (between Level 1 and Level 2, with a machine-learning classifier), Level 2 LLM-based, Level 3 agentic. Only the last one takes an action in the banking system.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> In demo 2, change the goal to need 10 units. What does the loop print, and what does that say about a step limit?</summary>

No city has 10 units, so after Delhi, Mumbai and Pune the plan function has nothing left to try and the loop ends with "No city has stock". A step limit of 5 is high enough here. A limit of 2 would stop earlier with a different message. The limit changes the outcome, so choose it with care.

</details>

## Check yourself

- I can define conversational AI and name its core capabilities.
- I can describe the voice-assistant pipeline from wake word to text to speech.
- I can place a system at Level 1, 2 or 3 and justify it.
- I can explain why an augmented LLM is not an agent.
- I can explain what MCP is, and why using it does not by itself make a system an agent.
- I can tell the four bank-support stages apart.

## Where to go next

- **Next**: [building blocks and the limits of LLMs](/docs/bits/conversational-ai/session-1/building-blocks-and-llm-limits).
- **Related**: [introduction to LLMs](/docs/bits/llm-for-gen-ai/session-1/intro-to-llms) for the model that sits inside Level 2 and Level 3.
