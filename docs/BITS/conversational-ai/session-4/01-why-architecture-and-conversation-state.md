---
id: bits-conv-s4-architecture-state
title: "Why architecture matters: building a stateful system from a stateless model"
sidebar_label: "1 · Architecture and state"
sidebar_position: 1
slug: /bits/conversational-ai/session-4/architecture-and-conversation-state
description: "Why a good demo is not a good system, how a conversation manager turns a stateless model into a stateful application, why state lives outside the model, and the four kinds of conversation state with their stores."
tags: [bits, conversational-ai]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** A language model remembers nothing between calls, so a real chatbot needs a conversation manager that loads and saves the conversation state, in four separate stores, around every call.

:::note Source and status
This chapter follows the class meeting of 21 November 2026 and the Lecture 3 slides (system architecture for conversational AI), from the start of the meeting to the worked example "state after turn 3". The second half of the same topic is in [State in detail and the turn loop](/docs/bits/conversational-ai/session-4/state-and-the-turn-loop). All five code blocks were run with Python 3.12, numpy 2.5.5, scikit-learn 1.9.1 and the standard library. The model in every block is a scripted stand-in, because a real model needs an account and a network. The two product documentation pages named below were not re-opened for this chapter, so what is said about them is as described in class.
:::

:::tip Before you start
- You should know that a model has a finite context window: see [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows).
- You should have seen a chat product with memory switched off and then on: see [Memory demo and conversation state](/docs/bits/conversational-ai/session-3/memory-demo-and-state).
- Reading time about 30 minutes, plus 5 minutes to run the code.
- After this chapter you can name the three complaints that a demo hides, explain why the state must live outside the model, name the four kinds of conversation state with their stores and lifetimes, and read the four records left behind by a three-turn conversation.
:::

## In 30 seconds

Imagine a bank clerk who loses their memory every time you leave the counter. You check your balance, step away, come back to transfer money, and the clerk asks who you are again. A language model is that clerk. To build a useful assistant, you hire a second person, the conversation manager, who keeps a file on every customer and hands the clerk the right pages before each visit. The clerk can then be swapped for a different clerk at any time. The file is what the customer really deals with.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Stateless | Keeps nothing from one call to the next | A call that sends only "What is my name?" gets "I do not know" |
| Context window | The number of tokens the model can see in one call | An example size of 8,096 tokens |
| Conversation manager | The application part that loads state, calls the model and saves state | The clerk's assistant who hands over the file |
| State store | The place where the saved state sits: a buffer, a cache or a database | A key-value cache for the live chat |
| Slot | A field the task needs filled | from, to, date, tickets for a flight |
| TTL (time to live) | How long a cache entry lives before it expires | 30 minutes |
| Dialogue history | What was said, turn by turn | "I missed my mid-sem." |
| Task state | Where we are in the job | Step: collect the reason |
| User profile | Who this is, kept across sessions | Language en-IN |
| Runtime metadata | How the system produced the answer | Trace id, model, latency |

## The big picture

<Infographic src="/img/bits-conv/s4-state-stateless-model-stateful-system.png" alt="A flow from a User message box through a Conversation manager box to an LLM box with the label no memory between calls, then to a Reply box. A State store box labelled cache plus database sits below the conversation manager, with a load arrow down into it and a save arrow back up." caption="Follow the top row left to right for one turn; the load and save arrows below the conversation manager are the memory the model does not have." />

## How this class fits the course

The topics of this class are the real-world behaviour of a language model and how it is augmented to build conversational AI systems such as Claude and ChatGPT. The class discusses what a language model is and what its limitations are. Earlier classes covered both, so this one looks at them in detail.

This class is the base for the later modules, so the discussion here is fundamental:

- **Module 2** shows how to augment a language model: how to connect it with the external world, and how to give it extra memory, short-term and long-term. To understand that, you must know the limitations in detail.
- **Modules 3 and 4** carry the same ideas forward.

| Module | Classes |
| --- | --- |
| 1 | L1 agents and action loops; L2 language models, prompting, structured outputs; L3 system architecture (this topic) |
| 2 | L4 tools and function calling; L5 memory; L6 embeddings and vector databases; L7 and L8 retrieval-augmented generation and agentic retrieval |
| 3 | L9 planning; L10 multi-agent orchestration; L11 evaluation, reliability, cost |
| 4 | L12 security and guardrails; L13 deployment and AgentOps; L14 MCP; L15 and L16 ethics and governance |

L3 is the map: each box in today's architecture is opened up in a later class.

The class is divided into two parts:

- **Part A, building the system.** Why architecture matters (from demo to production); context, conversation state and memory; state types, the turn loop and the token budget; architecture layers and the request lifecycle; orchestration (workflow, router or agent).
- **Part B, choosing and running models.** Model selection criteria and the landscape; attention, mixture of experts, state-space models, small models and routing; precision, the KV cache and GPU memory; latency, token cost and self-hosting; reliability, a case study and takeaways.

The learning objectives of the whole topic are to describe the layers of a production system and trace one request through them; to tell context, conversation state and long-term memory apart and assemble context within a token budget; to choose between a workflow, a router and an agent loop; to evaluate model options on quality, latency, reliability and cost; and to design and defend a reference architecture for an enterprise scenario.

## Recap: context, state and memory

Last time the class asked three questions: what the context is, what the conversation state is, and what memory is.

In the chat product, the personalisation switch lets you create a long-term memory that remembers your details. In that demo a multi-turn conversation about booking a flight to Delhi carried the earlier turns forward, and personalisation made the model remember things from other conversations. The sections below build the architecture that makes all that possible.

## Why architecture matters: three complaints

Take a bank that builds an assistant. A user talks to the banking bot. In the first turn the user asks for an account balance. In the second turn the user asks to transfer funds. The bot asks again who the user is, what the account number is and how the money should be managed. It has forgotten what the first turn established.

<Infographic src="/img/bits-conv/s4-arch-three-complaints.png" alt="Three cards headed It forgets my account type, Replies take 12 seconds and Bill is 3 times the forecast, each with a one-line cause underneath. A caption says a good notebook demo does not make a good system." caption="Read the three cards left to right: each is a complaint a user makes, and the line under it names the engineering cause." />

A good notebook demo does not make a good system. Three complaints show up after launch, and none of them says that an answer was wrong.

### Complaint 1: it forgets my account type

- **Cause: no managed state, and the history overflows the context window.**
- A language model, as its name says, has no memory at all. This is the point to repeat until it is habit. Only then can you think about building an effective AI system.
- **What is a context window?** It is the number of tokens the model can see at one moment. Some current Claude models have windows of about one or two million tokens. If a window is, for example, 8,096 tokens, the model can use only what sits in the window at that moment. Beyond that it cannot remember. That is one of the fundamental limitations.

:::note Correction
Context windows usually have power-of-two sizes such as 8,192. The 8,096 above is only an illustrative size. The point is the limit, not the exact figure.
:::

### Complaint 2: replies take 12 seconds

- **Cause: a large model on every turn, no streaming, no timeouts.**
- A system built on one big model takes 12 seconds to return each turn. Twelve seconds is a long time for a person to wait.
- Latency also grows as the context window fills, so a longer history makes it worse. Streaming (sending the reply as it is produced) and timeouts (giving up on a slow call) are the missing pieces.

### Complaint 3: the bill is 3 times the forecast

- **Cause: long histories resent every turn, no routing, no caching.**
- This is token economics, the cost of every token sent and received. If you keep long histories and consume a very large window, and you keep resending the same things, the number of tokens grows. The "three times" is only a toy number. Real bills can be higher.
- Think about what you send repeatedly. Your name, your personal information and your style of interacting with the bot can be stored in long-term memory, so you do not send them again. If long-term memory is enabled and you upload a PDF, the PDF sits in long-term memory. When you ask a question, the system refers to that document, like retrieval-augmented generation, and you do not upload the document again each time.
- Uploading the same document again and again makes token consumption grow. The keyword to remember is redundant data resent every turn.
- Without routing (sending easy questions to a small model) and without caching (keeping small copies of repeated work), token use grows.

:::note Correction
Large context windows are about one to two million tokens, not 12 million. The point is that a full large window, resent every turn, is what drives the cost.
:::

Only three complaints are listed here. A retail-bank assistant that works well at demo level meets many more over time. That is why architecture matters.

| What the user says | Cause | Fixed later by |
| --- | --- | --- |
| "It forgets my account type" | No managed state; history overflows the window | State stores, history strategies, a token budget |
| "Replies take 12 seconds" | Large model every turn, no streaming, no timeouts | Streaming, model tiers, timeouts |
| "Bill is 3 times the forecast" | Long histories resent, no routing, no caching | Routing, caching, history limits |

## Context, conversation state and memory

<Infographic src="/img/bits-conv/s4-state-context-vs-state-vs-memory.png" alt="Three cards on the left, Context, Conversation state and Memory, each listing what it holds, its lifetime and its type. On the right a flight-booking chatbot example in three stages: turn 1, turn 2 and a new conversation later, each stage listing the user message, the context, the state and the memory." caption="Compare the left cards with the three stages on the right: the same booking has different context, state and memory at each stage." />

Exactly what is the difference between these three terms?

| | Context | Conversation state | Memory |
| --- | --- | --- | --- |
| What it holds | Tokens sent to the model on this call | History, task progress, collected fields, identity, kept by the application for the session | Preferences and facts, recalled later |
| Lifetime | Ephemeral, rebuilt every turn | Survives between turns | Across sessions |
| Limit | Window, cost and latency | Storage and expiry | Consent and privacy |
| Type | Short-term (this call) | Short-term (this session) | Long-term (across sessions) |

Worked through the flight example:

1. **Turn 1.** The user says "I want to book a flight to Delhi." The context is the system instructions plus this message. The state is destination = Delhi, departure city unknown. The memory holds a saved preference, window seat.
2. **Turn 2.** The user says "From Chennai, tomorrow." The context is the instructions, the earlier turns and this message. The state is destination = Delhi, departure city = Chennai, date = tomorrow. The memory preference is used if relevant.
3. **A new conversation later.** The user says "Book another flight." The context is the instructions, this message and the recalled memory. The state is a new booking with empty fields. The memory returns the window-seat preference from the earlier chat.

In words: the context is what this one call carries, the state is what the application keeps for the conversation, and the memory is what survives into the next conversation.

Say it again: the language model is a stateless component. If the model does not remember anything, you cannot build an application on it as it is, because any application has to remember earlier conversations and personal details.

## Stateless model, stateful system

If the model stays stateless, a component called the **conversation manager** makes the whole system stateful. It gives the system a good memory by loading and saving the state around every call. This is the memory portion of a product such as ChatGPT or Claude. The personalisation switch from last time is the user-facing control for it.

Read the first picture of this chapter from left to right:

1. The user message arrives at the conversation manager.
2. The manager **loads** the conversation state from the **state store**. Dialogue history and the other state sit there. The store can be a buffer, a cache or a database. When to use a database and when to use a cache comes later.
3. The manager sends the model everything it needs. The model has no memory between calls.
4. The model replies, and the manager **saves** the updated state.

Three points follow:

- **Each call must carry everything the model needs**: instructions, state, retrieved text and recent turns.
- **Without memory, the model forgets even a name given one turn earlier.** This was shown in the previous class and it is very important.
- **The model is replaceable.** It can be Claude Sonnet, Fable, a Gemini model, GPT-6 or any open-source model such as Llama or Qwen. The state store is the product's memory.

This is the high-level architecture that turns a memoryless model into a stateful system by adding a memory component.

## Why state lives outside the model

Why does the memory live outside the model? There are four reasons.

- **Language model APIs are stateless.** Think of ChatGPT, Claude, Gemini or Microsoft Copilot. The model used behind these APIs is stateless, and each call sees only the messages sent with it.
- **Application servers are stateless too.** Any server can handle the next turn, so servers can be added freely.
- **State goes in shared stores:** a cache, a database, logs.
- **Benefits:** resume after a crash or a device switch, audit every decision, and scale horizontally.

<Infographic src="/img/bits-conv/s4-state-why-outside-model.png" alt="A user box connects to a load balancer, which fans out to Server 1, Server 2 and Server 3, each marked stateless. One server connects to an LLM API box. Below, a wide box labelled Shared state stores lists cache, database and logs. A note says every request carries a session id and state is loaded per turn." caption="Follow the arrows from the user through the load balancer: whichever server answers, it reads and writes the same shared stores at the bottom." />

### The Delhi example with slots

Take the flight request. The user says "Book a flight to Delhi". This query may go to server 1. The destination, Delhi, and the intent are stored in the shared state. The system answers by asking when. In the second turn the user says "Book a flight to Delhi from Chennai, tomorrow". Chennai is stored in the shared store too, and so are the logs.

In a conversation system these fields are called **slots**. To book a train or flight ticket the slots are the place you travel from, the place you travel to and the date. The number of tickets is another slot.

In the background the model checks which slots are filled. Delhi is filled. Chennai is filled. The date is "tomorrow, 22 November". If the user has not told the number of tickets, that slot stays unfilled and the system asks for it. Slots are pre-designed when the application is built: they are the information needed to complete the task, and they are where the extracted entities are stored.

## Conversation state, what and where

You have seen the word "state" many times. Now open the box: it is not one thing but four. Mixing them up is a common design mistake.

<Infographic src="/img/bits-conv/s4-state-what-and-where.png" alt="A table with four rows, Dialogue history, Task state, User profile and Runtime metadata, and columns for what it is for, examples, where it is stored and its lifetime. A box below states the principle: keep state outside the model so conversations can be resumed, audited and scaled across servers." caption="Read each row left to right: purpose, examples, store and lifetime. The lifetime column is what forces four different stores." />

- **Dialogue history** is what was said. Two people talk to each other, here the user and the chatbot. This history is the dialogue.
- **Task state** is where we are in this particular job.
- **User profile** is who this is.
- **Runtime metadata** is how the system produced that answer.

Why separate the state into four parts? If you store everything as one blob, you cannot delete a user's history without deleting their booking, and you cannot keep audit logs without keeping the personal chat text. Everything has a different lifetime, and different lifetimes need different stores:

- the dialogue is stored only during that session;
- the task state lives until the task is complete;
- the user profile, such as a username and password, is stored long-term;
- the runtime metadata goes into logs and traces and is kept for the audit period.

If everything shared one lifetime in one data store, deleting one thing would lose everything.

You can see this arrangement in ChatGPT, Claude and Copilot. Open the user settings, look around and work out how each product arranges the dialogue history, task state, user profile and runtime metadata.

**The principle is to keep the state (the memory) outside the model, so conversations can be resumed, audited and scaled across servers.**

## Two product documents to read

Two documentation pages show how a major provider arranges conversation state.

**The memory page of the chat product.** The points it makes:

- When memory is enabled, the assistant can remember relevant preferences and details from your chats and other available resources. This helps you pick up where you left off and spend less time repeating yourself.
- Memory does not retain every detail from every conversation. That is important.
- The assistant decides which available information is relevant to a response, and memory can change as your context changes.
- To review the controls, open the settings, select personalisation, then memory. Look at what is saved. You can open the saved memories, manage them and delete whichever content you wish.
- Turning memory off does not delete your past chats.

When you build your own conversational system you can take this as a model and a guide. Go through both pages.

**The conversation-state guide of the model API.** It answers what conversation state is, how it is managed during a model interaction and how to manage it manually. It uses very simple Python code. Using it, you create a conversation, and then every request names that conversation by its id. Each message has a role, such as user, and a content. The same pattern works with other open models, for example through Ollama, with the model name changed. In the guide's example the newest model is named GPT-6.2 Astra.

```text
conversation = client.conversations.create()
client.responses.create(model=..., input=[{"role": "user", "content": "..."}], conversation=conversation.id)
```

The conversation id is the handle under which the stored conversation is found. The four kinds of state in the previous section are how an application organises what hangs off such an id. The hands-on session uses this call.

:::warning Not run
The two lines above are a sketch of the guide's pattern and were not run here, because they need a provider account and key. Check the current guide before you rely on the exact names.
:::

## Questions readers ask

**Q. In an agent framework, messages arrive one by one as events, and there is also the chat history of requests and responses. Is it a good idea to keep the chat history and the agent events in the same memory? Where should the session memory live?**

Every time you re-send information it costs tokens, so what has already been said should be kept as history, rather than fed in again and again from scratch. The question is where each part lives, and there are different kinds of memory for that. The four kinds of conversation state in this chapter are the answer: history, task state, profile and runtime metadata each get a store that matches their lifetime.

:::note Added for this site
Agent events (a tool call and its result, a step the agent decided to take) belong to what the model must see next, so they sit in the dialogue history as tool messages. Runtime traces of the same events, kept for debugging, are runtime metadata and belong in the logs. They are two different records with two different lifetimes.
:::

**Q. Does the chat memory depend on the session? If I open a new session, is the earlier chat gone?**

Yes. The conversation of one session is held as short-term memory. If you want to carry information across many sessions, you must store it in long-term memory. In the chat products this is controlled by the settings. This is also why keeping state helps cut tokens: the model does not have to read the whole previous context again. Short-term and long-term memory are discussed in detail in this class and in the coming ones.

**Q. How is a single session conversation stored?**

The tokens of a single session conversation are held in short-term memory. Across many sessions, the content has to be in long-term memory. The next section shows how this looks for a real conversation.

## Worked example: a course assistant over three turns

A real conversation from this course, three turns long, in one session:

- **Turn 1.** User: "I missed my mid-sem." Assistant: "Would you like a makeup exam?"
- **Turn 2.** User: "Yes, for AIMLCZG521." Assistant: "Which exam: mid-sem or comprehensive?" This is a confirmation question.
- **Turn 3.** User: "The mid-sem one." The assistant answers next, and its reply will ask the reason.

There are four kinds of conversation state: dialogue history, task state, user profile and runtime metadata. Why not dump everything in one memory store? Think of your own laptop. Small single-shot files you refer to often stay on the desktop. Some things go to a OneDrive and a few to the cloud or Dropbox. Each file goes where its use requires. Here, too, the placement is planned.

<Infographic src="/img/bits-conv/s4-state-after-turn-3.png" alt="The three turns of the conversation in a box on top. Below, four boxes: Dialogue history in cache plus database with 6 messages, cache TTL renewed to 30 minutes and a database copy; Task state in the database with intent register makeup exam, slots course and exam and step collect reason; User profile in the database with language en-IN, tier M.Tech WILP and consent store history true, unchanged this turn; Runtime metadata in traces with trace id, model and prompt version 12, 1,240 input and 58 output tokens, 820 ms and no personal data in logs. A banner says if the server restarts now any server can reload these four records and ask for the reason." caption="Read the four boxes one by one: each holds one kind of state, with its store named in the heading. The banner at the bottom is the payoff." />

### Dialogue history: cache and database

- The dialogue history has two kinds of store, a cache and a database.
- The cache is the short-term memory. If you do not want to keep something for long, keep it here.
- There are six messages: three from the user and three from the assistant.
- The cache has a **TTL** (time to live) of 30 minutes. It is a temporary memory. When you build the system you can change that figure.
- Some of this is copied to the database. That is the other part of the dialogue history.

:::note Correction
TTL stands for "time to live", not "time to leave".
:::

### Task state: the job in progress

- The task is the job to be done. What kind of job it is, is the **intent**. For a flight booking the intent is to book. Here the intent is to register for a makeup exam.
- To register, certain details are required. These are the **slots**: the course name and the exam (mid-sem). The next step is to collect the reason the exam was missed.
- So the job's details are stored as the task state. This is the second part of the conversation state.

### User profile: long-term memory

- The user profile is stored in long-term memory. For any AI system the profile is kept in long-term memory.
- It holds which language the user prefers to converse in, and the programme the user belongs to, for example the M.Tech cohort.
- It also holds the consent flags, such as the store-history flag, which is true here.
- It is unchanged this turn, because it is updated automatically only when something about the person changes. This is the permanent, long-term part.

### Runtime metadata: the logs

- Runtime metadata is the logs. The trace has one identifier, a random-looking id such as `t-5c9a`, plus the model and the prompt version, here version 12.
- Every turn has its own trace id. Everything the system does for the turn is recorded under that id, with the timing of each step.
- In this turn the whole thing took 820 milliseconds: 1,240 input tokens went in (the user messages plus the instructions) and the bot answered with 58 output tokens.
- **What is a prompt version?** Every chatbot has a hidden instruction set, written by the developers, that the model reads before every reply. It is called the **system prompt**. For a course assistant it sets a persona, for example "you are a course assistant". Version 1 might say only that. Version 2 adds "answer politely". Version 3 adds "always confirm the form before registering". So you can version the prompt, and the trace records which version produced which answer.
- **No personal data in the logs.** Personal data of this kind is called personally identifiable information (PII).

:::note Correction
The trace identifier and the prompt version in this example are illustrative values for the course assistant. Real products have their own prompt versions and identifiers, and they version their system prompts in the same spirit.
:::

### If the server restarts

If the server restarts now, any server can reload these four records and ask for the reason. That is how any conversational AI system keeps these things stored.

## Code you can run

All the blocks use a scripted stand-in model, so the numbers come from the code and the example, not from a real model.

### A stateless model and a conversation manager

We first show that a bare call forgets the name and that a manager with a store does not. We then swap in a different model, to show that the model is replaceable.

```python
seen = []


def stub_llm(messages):
    seen.append(len(messages))
    last = messages[-1]["content"].lower()
    if "what is my name" in last:
        for m in messages:
            if m["content"].lower().startswith("my name is "):
                return "Your name is " + m["content"][11:].strip(".") + "."
        return "I do not know your name."
    return "Noted."


class ConversationManager:
    def __init__(self, model):
        self.model = model
        self.store = {}

    def turn(self, session_id, text):
        history = self.store.setdefault(session_id, [])
        history.append({"role": "user", "content": text})
        reply = self.model(list(history))
        history.append({"role": "assistant", "content": reply})
        return reply


print("bare call, turn 1:", stub_llm([{"role": "user", "content": "My name is Asha."}]))
print("bare call, turn 2:", stub_llm([{"role": "user", "content": "What is my name?"}]))
print("messages seen by the bare calls:", seen)

seen.clear()
manager = ConversationManager(stub_llm)
print("manager turn 1:", manager.turn("s-1", "My name is Asha."))
print("manager turn 2:", manager.turn("s-1", "What is my name?"))
print("messages seen by the model:", seen)
print("messages stored for s-1:", len(manager.store["s-1"]))

other = ConversationManager(lambda messages: "Model B saw " + str(len(messages)) + " messages.")
other.store = manager.store
print("swap the model:", other.turn("s-1", "And now?"))
```

**Reading the output.**

- The two bare calls each see 1 message, so the second one answers `I do not know your name.` That is complaint 1 in miniature.
- With the manager, turn 2 sends 3 messages (the name, the reply, the question) and the model answers `Your name is Asha.`
- The manager stores 4 messages for the session after two turns.
- The swapped model sees 5 messages, because the old history plus the new question is 5. It answers from the same store, so the model is replaceable and the store is not.

**Line by line.**

- `list(history)` hands the model a copy, so the model cannot change the stored history by accident.
- `other.store = manager.store` is the whole point: the second manager has no state of its own and borrows the first manager's store.

### Stateless servers sharing one store

Three servers handle one flight conversation, and a fourth handles it afterwards. The slots are from, to, date and tickets.

```python
import json

SHARED = {"history": {}, "slots": {}}
REQUIRED = ("from", "to", "date", "tickets")


class Server:
    def __init__(self, name):
        self.name = name

    def turn(self, session_id, text):
        history = SHARED["history"].setdefault(session_id, [])
        slots = SHARED["slots"].setdefault(session_id, {})
        history.append(text)
        lowered = text.lower()
        if "to delhi" in lowered:
            slots["to"] = "Delhi"
        if "from chennai" in lowered:
            slots["from"] = "Chennai"
        if "tomorrow" in lowered:
            slots["date"] = "22 November"
        if "two tickets" in lowered:
            slots["tickets"] = 2
        missing = [s for s in REQUIRED if s not in slots]
        if missing:
            return self.name + " asks for: " + ", ".join(missing)
        return self.name + " confirms: " + json.dumps(slots)


servers = [Server("server-1"), Server("server-2"), Server("server-3")]
turns = ["Book a flight to Delhi", "From Chennai tomorrow", "Two tickets"]
for server, text in zip(servers, turns):
    print(server.turn("chat-A", text))

print("slots:", json.dumps(SHARED["slots"]["chat-A"]))
print("history entries:", len(SHARED["history"]["chat-A"]))
print("another server, same session:", Server("server-9").turn("chat-A", "thanks"))
print("a new session starts empty:", Server("server-1").turn("chat-B", "hello"))
```

**Reading the output.**

- Server 1 sees only the destination and asks for `from, date, tickets`. Server 2 sees the departure city and date and asks only for `tickets`. Server 3 completes the booking: `{"to": "Delhi", "from": "Chennai", "date": "22 November", "tickets": 2}`.
- Three servers served one chat, 3 history entries were kept and the slots survived, because the state was in `SHARED` and not in any server.
- A brand new server, `server-9`, confirms the same booking. A new session, `chat-B`, starts with all four slots missing.

**Line by line.**

- `setdefault` creates a record on first use and returns the stored one afterwards, so a server needs no memory of its own.
- The missing list is built from `REQUIRED`: the system asks only for what is absent, which is the clarification pattern.

### Why four stores, not one blob

Here we compare one record per session with separate stores when a user asks to erase the chat text.

```python
blob_store = {
    "s-81f2": {
        "history": ["I missed my mid-sem.", "Yes, for AIMLCZG521."],
        "task": {"intent": "register_makeup_exam", "slots": {"course": "AIMLCZG521"}},
        "trace": {"trace_id": "t-5c9a", "latency_ms": 820},
    }
}
del blob_store["s-81f2"]
print("one blob, erase the chat text -> booking left:", blob_store.get("s-81f2", {}).get("task"))

history = {"s-81f2": ["I missed my mid-sem.", "Yes, for AIMLCZG521."]}
task = {"s-81f2": {"intent": "register_makeup_exam", "slots": {"course": "AIMLCZG521"}}}
traces = [{"session": "s-81f2", "trace_id": "t-5c9a", "latency_ms": 820}]
del history["s-81f2"]
print("four stores, erase the chat text -> booking left:", task["s-81f2"]["slots"])
print("four stores, audit trace still there:", traces[0]["trace_id"])

lifetimes = [
    ("dialogue history", "session"),
    ("task state", "until the task completes"),
    ("user profile", "long-lived"),
    ("runtime metadata", "audit period"),
]
for name, life in lifetimes:
    print(name.ljust(18), life)
```

**Reading the output.**

- With one blob, erasing the chat text leaves `None`: the booking went with it.
- With separate stores, the booking `{'course': 'AIMLCZG521'}` and the audit trace `t-5c9a` both survive.
- The four lifetimes print as session, until the task completes, long-lived and audit period.

**Line by line.**

- The blob can only be deleted whole, because it has one key. That is the design fault, not a coding slip.

### The four records after turn 3

We replay the three turns into a cache with a 30-minute TTL, an in-memory SQLite database and a log list. Then we let the cache expire and rebuild the history from the database, as a restarted server would.

```python
import json
import sqlite3


class Clock:
    def __init__(self):
        self.now = 0.0


class Cache:
    def __init__(self, clock, ttl):
        self.clock, self.ttl, self.items = clock, ttl, {}

    def put(self, key, value):
        self.items[key] = (value, self.clock.now + self.ttl)

    def get(self, key):
        value, expires = self.items.get(key, (None, 0))
        return value if self.clock.now < expires else None


clock = Clock()
cache = Cache(clock, ttl=30 * 60)
db = sqlite3.connect(":memory:")
db.execute("create table transcript (session text, role text, content text)")
db.execute("create table task (session text primary key, state text)")
db.execute("create table profile (user text primary key, record text)")
logs = []

turns = [
    ("user", "I missed my mid-sem."), ("assistant", "Would you like a makeup exam?"),
    ("user", "Yes, for AIMLCZG521."), ("assistant", "Which exam: mid-sem or comprehensive?"),
    ("user", "The mid-sem one."), ("assistant", "What is the reason you missed it?"),
]
history = []
for role, content in turns:
    history.append({"role": role, "content": content})
    cache.put("s-81f2", list(history))
    db.execute("insert into transcript values (?, ?, ?)", ("s-81f2", role, content))

task = {"intent": "register_makeup_exam", "step": "collect_reason",
        "slots": {"course": "AIMLCZG521", "exam": "mid-sem"}}
db.execute("insert into task values (?, ?)", ("s-81f2", json.dumps(task)))
profile = {"language": "en-IN", "tier": "M.Tech WILP", "consent": {"store_history": True}}
db.execute("insert into profile values (?, ?)", ("u-2291", json.dumps(profile)))
logs.append({"trace_id": "t-5c9a", "prompt_version": "v12",
             "input_tokens": 1240, "output_tokens": 58, "latency_ms": 820})

print("cache messages:", len(cache.get("s-81f2")))
print("db transcript rows:", db.execute("select count(*) from transcript").fetchone()[0])
print("task step:", json.loads(db.execute("select state from task").fetchone()[0])["step"])
print("log:", json.dumps(logs[0]))

clock.now = 31 * 60
print("after 31 idle minutes, cache:", cache.get("s-81f2"))
rows = db.execute("select role, content from transcript where session = ?", ("s-81f2",)).fetchall()
print("restart, history rebuilt from db:", len(rows), "messages")
print("last message:", rows[-1][1])
```

**Reading the output.**

- The cache holds 6 messages, the database transcript has 6 rows, and the task step is `collect_reason`. These match the four records.
- The log line carries 1,240 input tokens, 58 output tokens and 820 ms. A missing log line would mean a turn that cannot be audited or costed.
- After 31 idle minutes the cache returns `None`, because the 30-minute TTL has passed. The database still holds all 6 messages, so a restarted server rebuilds the history and the next question is the reason, `What is the reason you missed it?`

**Line by line.**

- The `Clock` object makes time a number we control, so the TTL test is deterministic and needs no waiting.
- `self.clock.now < expires` is the whole TTL rule. A cache is a database with an expiry date on every row.

## Common mistakes

- **Treating the model as the memory.** It feels right because a chat seems to remember. The model sees only the messages sent with each call. Keep the state in a store and send what is needed.
- **Storing all state in one blob.** One record is easy to write. Erasing the chat text then also erases the booking, and keeping an audit log also keeps personal text. Split by lifetime.
- **Keeping state in the application server.** It works with one server. With three servers the next turn may reach one that knows nothing. Put state in shared stores and carry a session id.
- **Judging a system by its demo.** A demo has one user and short chats. Latency, cost and forgetting appear only at scale. Plan for all three before launch.
- **Putting personal data in logs.** Logs feel harmless. They live for the audit period and many people read them. Mask personal data before it reaches the trace.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name the three complaints a bank assistant gets after launch and the cause of each.</summary>

"It forgets my account type" (no managed state, history overflows the window), "Replies take 12 seconds" (a large model every turn, no streaming, no timeouts) and "The bill is 3 times the forecast" (long histories resent every turn, no routing, no caching).

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which kind of conversation state is stored in the cache with a 30-minute TTL, and why is a copy also kept in a database?</summary>

The dialogue history. The cache is fast and temporary. The database copy is the durable transcript, so a restarted server can rebuild the history after the cache entry has expired.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A user asks you to delete their chat text but not their pending registration. Why does one blob fail, and what design fixes it?</summary>

The blob has one lifetime, so deleting the text deletes the registration with it. Keep dialogue history, task state, profile and metadata in separate stores with their own lifetimes. Then deleting the history leaves the task state and the audit trace alone, as the third code block shows.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why can an application add servers freely if the model is stateless?</summary>

Each call carries the session id, and every server loads the state from shared stores. No server holds anything that another does not, so any server can handle the next turn.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> A turn costs 1,240 input tokens and 58 output tokens. The history grows by about 40 words per turn and is resent whole. What happens to the input cost over a long chat, and which two fixes from this chapter target it?</summary>

The input tokens grow with every turn, because the whole history is resent, while the output stays small. The cost per turn rises steadily. Fixes: keep only the recent turns and summarise or retrieve the rest (history strategies, covered next), and keep stable facts in long-term memory so they are not resent.

</details>

## Go deeper

- The memory page of the chat product: how memory is enabled, what is saved, how to manage and delete it. Not re-opened for this chapter.
- The conversation-state guide of the model API: conversations, ids and message roles. Not re-opened for this chapter.
- Vajjala et al. (2020), chapters 1 and 2, from an NLP pipeline to deployment and monitoring, the source cited for the three complaints.
- Jurafsky and Martin (2025) and Packer et al. (2023), the sources cited for context, state and memory.

## Check yourself

- I can explain why a model that stores nothing still lets a chatbot hold a conversation.
- I can name the three complaints and their causes.
- I can tell context, conversation state and memory apart, with a flight-booking example.
- I can name the four kinds of conversation state, where each is stored and how long each lives.
- I can say what a TTL is and why a cache entry is also copied to a database.
- I can explain why a restarted server can carry on the conversation.

## Where to go next

- **Next chapter**: [State in detail and the turn loop](/docs/bits/conversational-ai/session-4/state-and-the-turn-loop), which opens each of the four kinds of state and runs the six steps of one turn.
- **Related**: [Memory demo and conversation state](/docs/bits/conversational-ai/session-3/memory-demo-and-state), the personalisation and memory demo that this chapter builds on. Classes after this one have no recording yet.
