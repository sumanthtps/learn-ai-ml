---
id: bits-conv-s3-memory-demo
title: "A chat product with memory, and the system behind it"
sidebar_label: "4 · Memory demo and state"
sidebar_position: 4
slug: /bits/conversational-ai/session-3/memory-demo-and-state
description: "A flight-booking chat with memory off and on, why the model itself stays stateless, the demo-to-production story of a bank chatbot, and the first three ideas: conversation state, memory and context."
tags: [bits, conversational-ai]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** A chat product feels like it remembers you, but the model does not: the application keeps the conversation state for the session and a memory across sessions, and rebuilds the context on every call.

:::note Source and status
This chapter follows the end of the 14 November 2026 class meeting (Session 3) and the first slides of the Lecture 3 deck on system architecture. The chat demo is written up as a scenario in a general chat product with a memory setting; the exact wording of any real product's replies changes with product versions and was not re-run for this chapter. The code block was run for this site (Python 3.12, no third-party library) and is a miniature model of the idea, not how any real product is built. The meeting ended while the first three concepts were being introduced, so the rest of the architecture is in the next session. The memory kinds and where each is stored were deferred in the meeting and are not covered here.
:::

:::tip Before you start
- You should know the message roles, single turn versus multi turn, and why the history is resent: see [Conversational design patterns](/docs/bits/conversational-ai/session-3/conversational-design-patterns).
- You should know that a language model is stateless: see [Generation, training and limits](/docs/bits/conversational-ai/session-2/generation-training-and-limits).
- Reading time about 30 minutes, plus 5 minutes to run the code block.
- After this chapter you can explain why a chat product with memory still has a stateless model underneath, say what the three bank complaints reveal about a demo, define conversation state, memory and context, and list the slots a flight booking needs.
:::

## In 30 seconds

You tell a travel assistant "find a flight to Delhi", then just "from Chennai". It understands, because the application sends the first message again with the second. In a second chat you say "I prefer window seats". Next week, in a third chat, it already offers window seats. That works only if the application saved a note outside the model and slipped it into the new request.

Think of a hotel receptionist with a notebook. The receptionist forgets everything the moment you leave, but the notebook remembers. The model is the receptionist, and the application owns the notebook.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Turn | One user query and one response | "Find a flight to Delhi" and the reply |
| Multi-turn conversation | Later turns lean on earlier ones | "From Chennai" after the Delhi question |
| Reference resolution | Working out what a bare phrase points back to | "From Chennai" means Chennai to Delhi |
| Augmented LLM | A language model plus memory and tool calling | A chat product with personalisation |
| Slot | A field the task needs filled | destination, departure, date, time, tickets |
| Conversation state | What the application keeps for the session | History, task, collected fields, identity |
| Memory | Preferences and facts recalled later | "Prefers window seats" |
| Context | What the model sees on this call | Instructions, earlier turns, new message |

## A chat product with memory: the scenario

Before the architecture, here is what memory feels like. The scenario uses a general chat product with a personalisation setting, first with memory off, then on.

### First turn and second turn

In the first chat, the user types "Find a flight to Delhi".

- The assistant offers to find flights to Delhi and to compare prices, timings and airlines.
- It asks whether the user is flying from Bengaluru and on what date.
- It assumed Bengaluru because that place was already known to it. It adds that a direct flight from Bengaluru takes roughly 2 hours 10 minutes, on an airline such as IndiGo.

In a second, new chat, the user types "I prefer window seats". The assistant replies that it will prioritise window seats when helping with travel and seat reservations.

Back in the first chat, the user types only "Book from Chennai". The assistant takes it as a flight from Chennai to Delhi.

- "Find a flight to Delhi" is the first turn: one query and one response.
- "From Chennai" is the second turn. The user did not give the detail again, only the new part.
- This is a multi-turn conversation with reference resolution: the assistant referred back to the previous turn.

Then the user types "Book a ticket". The assistant asks whether it is a one-way or a return ticket.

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

### Which conversation pattern is this?

**A reader would ask: the assistant is asking for more detail before it books. Which of the four patterns from the previous chapter is that?**

Two of them:

- **Clarification**: "one-way or return?" asks for a detail that is missing.
- **Confirmation**: it checks the choice before the booking is made.

The four patterns are clarification, confirmation, graceful fallback and uncertainty-aware response. Here the first two appear together.

### Memory disabled, then enabled

The window-seat preference was given in the other chat. In the flight chat the assistant did not take it into account when asked to book, and it did not ask about a window seat.

The reason is in the personalisation settings: memory was disabled there.

Now memory is enabled. The user goes back to a chat and states the preference again: "I prefer window seats". The assistant acknowledges it. Then the user asks it to book a ticket from Chennai to Delhi. This time the reply says it will prioritise direct flights and the window-seat preference.

The window preference was not in that request. It came from memory. The assistant had no such line when memory was off.

### The model is stateless; the product is augmented

The models keep being described as stateless: a language model has no memory. The chat products people use, ChatGPT or any similar one, are **augmented LLMs**: language models with memory added, and with function calling or tool calling added so that they can connect to the outside world.

- A language model alone is a trained model. It holds the knowledge it learned by heart from its training data.
- It does not remember what was said in this conversation. It can answer only from what is in its parameters, plus whatever the application puts in the prompt.

```mermaid
flowchart LR
    LLM["Model alone<br/>trained weights only"] --> AUG["Augmented LLM"]
    MEM["Memory"] --> AUG
    TOOLS["Function calling<br/>tool calling"] --> AUG
    AUG --> PROD["Chat product"]
```

**A reader would ask: if the model is stateless, where does this memory sit?**

In an external memory. The product keeps a memory outside the model. The kinds of memory, which sits on your own machine and which comes from the cloud, belong to a later session on memory.

### Privacy and control

Personalisation is a privacy matter, so it can be enabled or disabled. You may not want your data to go into ChatGPT or any proprietary model, and you always have that control. With memory enabled, the product remembers your preferences.

Two kinds of memory appear here:

- **Short-term memory**: what the conversation holds while it runs.
- **Long-term memory**: what lasts beyond one conversation. There are three different kinds, and where each is stored (a database, the cloud, the local machine) is deferred to a later session because it takes time.

A habit to build: whenever you use a model such as Gemini or Claude, observe how it takes your data. Go to the preference settings and read them. Experimenting with these settings is the way to learn how conversational systems with memory are built.

### Single turn and multi turn, and the second chat

Recap of the demo:

- The first message was a single turn. The "From Chennai" message made it a multi-turn conversation, because the assistant took the earlier conversation into account. The previous conversation is used to resolve the reference.
- The window preference was given in another chat, not in this one. Once personalisation was enabled, it was captured and used here.

**A reader would ask: is the preference kept only for the session, or does it stay after the chat ends?**

It stays for as long as personalisation is enabled. You can clear it at any time.

- The settings show an overview of what the product has learned about you.
- You can manage the saved memories and delete them.
- You can remove anything you uploaded.

### Memory does not change the model

The model does not remember you. Nothing is updated in the model's parameters when the product "remembers" a preference.

A caution: providers claim the stored data is not used for training, but data kept in a memory may later be taken for training. Check this for each product. The same feature has different names in the different proprietary products, so go through the general settings of each and see how its memory is managed.

:::note Added for this site
The recall in the scenario is a product feature, not learning. The product saves a short note such as "prefers window seats" in a store outside the model and adds it to the prompt of a later chat. The weights do not change. The block below builds this idea in miniature.
:::

### Code you can run: memory off and on

First we build a tiny chat product with a switch for memory. It keeps per-chat state (the history and the five flight slots) and one long-term store. We replay the scenario with memory off and then on, and print what the model would be sent.

```python
class ChatProduct:
    def __init__(self, memory_enabled):
        self.memory_enabled = memory_enabled
        self.long_term = {}

    def new_chat(self):
        return {"history": [], "slots": {"destination": None, "departure": None,
                                         "date": None, "time": None, "tickets": None}}

    def remember(self, key, value):
        if self.memory_enabled:
            self.long_term[key] = value

    def build_context(self, state, message):
        recalled = [f"{k}={v}" for k, v in self.long_term.items()]
        return ["system instructions"] + recalled + state["history"] + [message]

    def turn(self, state, message, **slots):
        context = self.build_context(state, message)
        state["history"].append(message)
        state["slots"].update(slots)
        missing = [k for k, v in state["slots"].items() if v is None]
        return context, missing

for enabled in (False, True):
    print("memory enabled:", enabled)
    product = ChatProduct(enabled)
    chat_a = product.new_chat()
    chat_b = product.new_chat()
    product.turn(chat_b, "I prefer window seats")
    product.remember("seat", "window")

    context, missing = product.turn(chat_a, "Find a flight to Delhi", destination="Delhi")
    print("  turn 1 context:", context)
    print("  turn 1 missing slots:", missing)
    context, missing = product.turn(chat_a, "From Chennai", departure="Chennai")
    print("  turn 2 context:", context)
    print("  turn 2 missing slots:", missing)
    print("  slots now:", chat_a["slots"])

    later = product.new_chat()
    context, missing = product.turn(later, "Book another flight")
    print("  new chat context:", context)
    print("  new chat slots empty:", all(v is None for v in later["slots"].values()))
    print("  long-term memory:", product.long_term)
```

**Reading the output**

- With memory off, no context ever contains `seat=window`, and the long-term memory prints as an empty dictionary. The preference said in chat B was lost.
- With memory on, every later context holds `seat=window`: turn 1, turn 2 and the new chat all carry it, and the long-term memory prints `{'seat': 'window'}`.
- Turn 1 leaves four slots missing: departure, date, time, tickets. After "From Chennai" three remain: date, time, tickets. The assistant knows what to ask next.
- In the new chat the slots are all empty (`True`) in both runs. State belongs to one chat; memory crosses chats. Only memory carried the preference over.
- A wrong value would be a new chat that still holds Delhi and Chennai. That would mean state leaked between sessions.

**Line by line**

- `state` is a plain dictionary per chat. A second `new_chat()` gets a fresh one, which is why the state does not cross.
- `remember` does nothing when memory is disabled. This is the single switch the personalisation setting controls.
- `build_context` puts recalled memory ahead of the history. The model never reads `long_term` directly: it only sees what the application places in this list.

## Opening of the system architecture session

With the demo done, the session turns to the system architecture for a real-world conversational AI. The point of the demo was to show the difference between a context and a conversation state, which the architecture formalises.

The session covers:

- the layers of a production conversational system built on a language model;
- the difference between a context and a conversation state, which the demo has just shown;
- what long-term memory is, and how to assemble a context within a token budget;
- the context window, how its tokens are distributed, and how to optimise them;
- the workflow router, which comes next.

This is a baseline, and it is very fundamental. Later modules of the course build on it, so it matters to get it right now.

### Outline: part A and part B

The session has two parts.

**Part A, building the system:**

- from demo to production;
- context, conversation state and memory;
- state types, the turn loop and the token budget;
- architecture layers and the request lifecycle;
- orchestration: workflow, router or agent.

**Part B, choosing and running models:** how to choose a model. Many models exist, so this part gives some high-level inputs:

- whether to always go for a large language model, or for a small language model, a mixture of experts or a state-space model;
- the optimisation techniques that are available.

<Infographic src="/img/bits-conv/s3-intro-outline.png" alt="Session outline. Part A, building the system: why architecture matters, context conversation state and memory, state types turn loop and token budget, architecture layers and request lifecycle, orchestration. Part B, choosing and running models: model selection, attention MoE SSM SLMs and routing, precision KV cache and GPU memory, latency token cost and self-hosting, reliability case study and takeaways." caption="Left, the blue box is Part A, building the system. Right, the teal box is Part B, choosing and running models. The numbers in brackets are page references in the lecture deck." />

## From demo to production

In the practical work, most of the learning happens in a notebook, and that works fine. Is a demo enough to build a system? Definitely not. What are the shortcomings?

Imagine a bank builds a chatbot. In the demo it answers every question very well, and the management approves it. Three weeks after launch, complaints arrive. Notice that none of them says the answers are wrong.

<Infographic src="/img/bits-conv/s3-demo-to-production-complaints.png" alt="Three complaints about a retail bank assistant: it forgets my account type, replies take 12 seconds, the bill is 3 times the forecast, each with its cause." caption="Read left to right: each card is a complaint in the user's words with its cause underneath. A good notebook demo does not make a good system." />

**Complaint 1: "It forgets my account type."** The cause is that there is no managed state, and the history overflows the context window.

- This raises the question of how to manage the history.
- Suppose a long conversation runs against a very limited context window. Some of the earlier turns would have been deleted. How can that be managed efficiently? What optimisation techniques exist?

**Complaint 2: "Replies take 12 seconds."** This is latency. When a chatbot is built on a large model, with a very large number of parameters, every query takes a long time to answer. The cause is a large model on every turn, no streaming and no timeouts. The reply takes 12 seconds.

**Complaint 3: "The bill is 3 times the forecast."** The cause is long histories resent every turn, with no routing and no caching.

| What the user says | Cause |
| --- | --- |
| "It forgets my account type" | No managed state; history overflows the context window |
| "Replies take 12 seconds" | Large model on every turn, no streaming, no timeouts |
| "The bill is 3 times the forecast" | Long histories resent every turn, no routing or caching |

Only three problems are listed. A retail-bank assistant works well at demo level, and over time many more problems come up beyond these three.

So how do you handle all of this?

- How do you give a memory to a model that has no state?
- A large model has a large number of parameters, and its token consumption is very high.

To start, we need a clear separation of three ideas: what a context is, what a conversation state is, and what a memory is.

## Conversation state, memory and context

### Conversation state

**Conversation state** is what the application keeps for the session. It holds the history, the task, the collected fields and the identity. It survives between turns. The type of memory used for it is **short-term memory**.

Take the flight chat. The user said "Book a flight to Delhi" and did not give a place to leave from. Later the user gave Chennai.

When the user says "Book a flight to Delhi", the system creates slots. The destination is Delhi, so that slot is filled. A booking needs more, so the other slots are open:

- **Destination**: Delhi. Filled.
- **Departure**: needed for a booking, not given yet. The slot is incomplete.
- **Date**: also not given, so the slot is incomplete. To book, the model needs a date.
- **Time**: the model needs a time to book.
- **Number of tickets**: how many.

These are all the slots. To book any ticket, the system needs this information. The slots must be held in memory: destination Delhi, then the departure, the date, the time and so on.

It is a multi-turn conversation, so the assistant can also recall the earlier part of it. That is the definition: kept by the application for the session.

### Memory

**Memory** is preferences and facts, recalled later.

- The window-seat preference was given in another chat. It is not part of the conversation. It is a personal preference, which is personalisation. It should be stored in memory.
- The open question is how to give a model a memory that remembers all of a user's preferences.
- When the user starts a new conversation later and says "Book another flight", the system goes and checks the memory. That memory is the **long-term memory**.
- Long-term memory means it works across sessions.

The demo had two chats: one for booking the flight and one for the window seat. The preference crossed from one to the other across sessions, and that kind of memory is called long-term memory. Within one instance of two, three or four turns of conversation, what is kept is the **conversation state**, and it is stored in short-term memory.

### Context

Then there is the **context**, which is what the model sees on this call. We now have three concepts: the context, the conversation state (the status within a session) and the memory.

| | Context | Conversation state | Memory |
| --- | --- | --- | --- |
| What | Tokens sent to the model on this call | History, task progress, collected fields, identity | Preferences and facts, recalled later |
| Lifetime | Rebuilt every turn | Survives between turns | Across sessions |
| Type | Short-term (this call) | Short-term (this session) | Long-term (across sessions) |

<Infographic src="/img/bits-conv/s3-context-state-memory-flight.png" alt="Three cards, context, conversation state and memory, beside a flight-booking example. Turn 1: I want to book a flight to Delhi, state destination Delhi and departure unknown, saved preference window seat. Turn 2: from Chennai tomorrow, state destination Delhi, departure Chennai, date tomorrow. New conversation later: book another flight, state a new booking with fields empty, memory recalls the window-seat preference." caption="Left, the three ideas. Right, the same flight chat turn by turn: read the Context, State and Memory lines in each box and see which one changes." />

:::note Added for this site
The table and the figure add one fact from the course material that was not spoken in the meeting: the model API is stateless, so the application decides what to resend on each call, and long-term memory is treated in full in a later session. The context column also carries "limited by window, cost and latency".
:::

The meeting ended at this point, with the three concepts introduced. The architecture itself, state types, the turn loop and the token budget begin in the next session.

## Common mistakes

1. **Thinking the model remembers because the product seems to.** The note about window seats feels like the model's knowledge. It is a note in a store outside the model, added to the prompt. The weights never change.
2. **Mixing up state and memory.** Both hold facts about the user, so they feel like one thing. State lives for one session (the flight slots); memory lasts across sessions (window seats). Ask: should this survive a new chat?
3. **Judging a chatbot by its demo.** In the demo every answer is right. The bank complaints are about forgetting, 12-second replies and a 3 times bill, not wrong answers. Test state, latency and cost before launch.
4. **Leaving memory on by default.** It is convenient. It is also a privacy decision: check the setting, read what the product has stored, and delete what you do not want kept.
5. **Booking without asking for every slot.** It feels quicker to guess. A booking needs destination, departure, date, time and tickets, so clarify the missing ones and confirm before acting.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> In the chat, "Find a flight to Delhi" is followed by "From Chennai". What is this called, and why does the assistant understand?</summary>

It is a multi-turn conversation with reference resolution. The assistant understands because the application sends the earlier turn along with the new one, so "From Chennai" is read as Chennai to Delhi.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> List the five slots a flight booking needs.</summary>

Destination, departure, date, time and number of tickets.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> The user said "I prefer window seats" in one chat and the product ignored it in another. Give two possible reasons.</summary>

Memory may be disabled in the personalisation settings, so nothing was stored. Or the preference was said inside another chat and only conversation state, not long-term memory, was kept. In the scenario, the cause was the disabled setting: after it was enabled and the preference was restated, the later request used it.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Is the preference kept only for the session? How can a user remove it?</summary>

No. It lasts as long as personalisation is enabled. The user can view what the product has learned, manage the saved memories, delete them, and remove uploaded files.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> A bank bot's answers were all correct in the demo, yet customers complain. Name the three complaints and the cause of each.</summary>

"It forgets my account type": no managed state, and the history overflows the window. "Replies take 12 seconds": a large model on every turn, with no streaming and no timeouts. "The bill is 3 times the forecast": long histories resent every turn, with no routing or caching.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> In the code block, why are the slots empty in a new chat even with memory on?</summary>

Slots are conversation state, which belongs to one chat. Memory stores only the preference, which crosses chats. A new chat starts a fresh booking, so its fields are empty while the recalled `seat=window` is added to its context.

</details>

## Go deeper

- Production conversational systems from NLP pipeline to deployment and monitoring (Vajjala et al., 2020, chapters 1 and 2). Not re-opened for this chapter.
- Conversation, dialogue state and slots (Jurafsky and Martin, 2025). Not re-opened for this chapter.
- Memory management for language models (Packer et al., 2023). Not re-opened for this chapter.

## Check yourself

- I can explain why a chat product with memory still has a stateless model underneath.
- I can say which part of the flight demo was conversation state and which was long-term memory.
- I can name the five slots of a flight booking and tell which are still missing after a given turn.
- I can give the three bank complaints and their causes.
- I can define context, conversation state and memory in one line each.
- I can say where a user can switch memory off and how to delete what was stored.

## Where to go next

The next class meeting continues from here with why architecture matters and the state in detail: [Why architecture and conversation state](/docs/bits/conversational-ai/session-4/architecture-and-conversation-state).

Related: [Conversational design patterns](/docs/bits/conversational-ai/session-3/conversational-design-patterns) for the clarification and confirmation patterns seen in the demo. Later class meetings have no recording yet.
