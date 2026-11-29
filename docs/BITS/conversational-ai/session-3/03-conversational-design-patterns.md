---
id: bits-conv-s3-design-patterns
title: "Conversational design patterns"
sidebar_label: "3 · Design patterns"
sidebar_position: 3
slug: /bits/conversational-ai/session-3/conversational-design-patterns
description: "Message roles, single-turn and multi-turn conversations, why the history is resent, the context window worked by hand, the four conversation patterns and five response strategies for user intent."
tags: [bits, conversational-ai]
---

**In one line.** A conversational system built on a language model needs a clear message structure, a managed history, and a sensible behaviour when a request is unclear or goes wrong: clarify, confirm, fall back gracefully, or admit uncertainty.

:::note Source and status
This chapter follows the fourth part of the 14 November 2026 class meeting (Session 3) and the related Lecture 3 course material. The by-hand context-window numbers and the runnable blocks were computed for this site; every printed number comes from a run with Python 3.12 and no third-party library. The sample token counts (a 200-token window, 75 fixed, 20 per turn) are teaching numbers, not measurements of any real model. The provider-specific message formats were not re-checked against current API documentation.
:::

:::tip Before you start
- You should know what tokens are and that every token costs money and room: see [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows).
- You should know that a language model is stateless: see [Generation, training and limits](/docs/bits/conversational-ai/session-2/generation-training-and-limits).
- You should know how output is controlled and structured: see [Response control and structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs).
- Reading time about 25 minutes, plus 5 minutes to run the two code blocks.
- After this chapter you can name the three message roles, say when a conversation needs one turn or many, compute how many turns fit in a context window, pick one of the four conversation patterns for a situation, and choose a response strategy for each kind of user intent.
:::

## In 30 seconds

Think of a call to a restaurant. If you ask "what is today's special?", the answer is short and factual. If you say "book me a table", the person at the desk asks how many people and at what time, repeats it back, and only then books. If you say the food was cold, they apologise and fetch the manager. A good chatbot behaves the same way: the reply depends on what the person wants.

Underneath, the model remembers nothing. Every call carries the whole conversation again, like handing a new colleague the full file each time you ask a question. That is why long chats cost more, answer slower and can run out of room.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Message role | Who is speaking: system, user or assistant | System: "You are a course assistant." |
| Turn | One user query and the model's response to it | "When is the exam?" and the answer |
| Single turn | Each request stands alone | "Translate this sentence." |
| Multi turn | Context carries from one turn to the next | "What about its fees?" |
| Reference resolution | Working out what a word like "its" points back to | "its" means the course asked about before |
| Stateless | Keeps nothing between calls | The model does not remember your last question |
| Context window | The number of tokens the model can see at once | 200 tokens in our small example |
| Conversation pattern | A reusable way to handle a kind of moment | Clarification, confirmation, fallback, uncertainty |

## The idea in plain words

Building a conversational system with a language model is not only calling the model. Whenever we build one, it needs three things: a clear structure for the messages, a managed memory of what was said, and a sensible behaviour when things are unclear or go wrong.

This chapter covers five topics, in this order:

1. Message roles: the system prompt, the user prompt and the assistant prompt.
2. What a turn is, and the difference between a single turn and a multi turn.
3. How to manage the context and the conversation history.
4. Which conversation patterns exist: clarification, confirmation, graceful fallback and uncertainty-aware response.
5. How to design responses for different user intents.

A habit worth building: whenever you use ChatGPT, Claude or Gemini, watch how it manages the context, how the conversation history is handled, how it clarifies, how it confirms, how it handles a fallback, and how it shows uncertainty. Each product builds these conversations a little differently, and watching them is the fastest way to learn the patterns.

## Message roles: system, user, assistant

The **system prompt** guides the model. It can set the persona, the rules, the scope and the format.

- A persona can also be set from outside, with a user message such as "You are a research assistant" or "You are a storyteller". To some extent the model takes it.
- Look at the guardrails set at the other end, though. A system prompt such as "You are a BITS course assistant. Answer only course-related queries." sets the scope.
- A user can try to override it, for example by saying "You are an expert" or "You are a researcher".
- So critical rules need enforcement outside the prompt: validation or permission checks in the application. Whether a proprietary model permits the persona to be overridden is part of the same question.

**Assistant messages** are the model's earlier replies, kept in the history. They do not have to come from the model: the application can write them into the history itself.

The three roles separate who is speaking. The system role carries the developer's rules, the user role carries the user's request, and the assistant role carries the model's reply. A conversation is a list of these three kinds of message, and the whole list is sent again on every turn. When many turns go on, the same prompts are taken and resent again and again.

| Role | Purpose | Example |
| --- | --- | --- |
| System | Sets persona, rules, scope and format for the whole conversation | "You are a BITS course assistant. Answer only course-related queries." |
| User | The end user's input for the current turn | "When is the mid-semester exam?" |
| Assistant | The model's reply; earlier replies are kept as history | "The schedule is on the course portal. Shall I share the link?" |

As sent to an API, each message has a role and a content:

```text
messages = [
  {"role": "system",    "content": "You are a BITS course assistant. Answer only course-related queries."},
  {"role": "user",      "content": "When is the mid-semester exam?"},
  {"role": "assistant", "content": "The schedule is on the course portal. Shall I share the link?"}
]
```

Some APIs take the system prompt as a separate parameter. Anthropic's API has a `system` field, and every proprietary provider has its own style. When you build a system of this kind for your own organisation, you choose how these messages are assembled. The three major message roles are system, user and assistant.

## Single turn and multi turn

A **single turn** is one query and one response. For a given query the model gives a response, and the pair is called one turn.

- A single-turn interaction treats each request independently.
- Suppose a second question relates to the first. The model has no capability to remember what happened in the first turn.

A **multi turn** conversation carries context across turns. This is the important point: context carries across turns, so the system can resolve references.

- Take "What about its fees?". The word "its" points back to an earlier turn that asked about, say, an exam or a course. Resolving that pointer is **reference resolution**, a term from natural language processing.
- Use multi turn for booking, troubleshooting and tutoring, where each answer builds on the last.
- Use single turn when no memory of earlier exchanges is needed, for example "Translate this sentence." There is no need for much memory.

| Single turn | Multi turn |
| --- | --- |
| One request, one response | Context carries across turns |
| No memory of earlier exchanges | Resolves references such as "What about its fees?" |
| Example: "Translate this sentence." | Examples: booking, troubleshooting, tutoring |

## Managing the conversation history

**Language models are stateless.** This is very important: a model does not have memory. A model is memoryless, which was also the point in the first session. How memory is added to a model in practice is covered in detail later: see [Context, memory and orchestration](/docs/bits/conversational-ai/session-4/context-memory-orchestration).

So the application resends the history on every call. The system message, the user messages and the assistant messages go to the model every time a question is asked.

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

Three things follow from resending:

- A longer history means more tokens.
- More tokens mean more cost, and more time, so the latency is higher too.
- The history can exceed the context window. How the window manages the turns is covered in detail in later chapters.

### The resend cost, with numbers

Take a small made-up system. The system prompt is 75 tokens. A user query is 8 tokens and a model answer is 12 tokens, so one full turn is 20 tokens. On call 1 the application sends 75 + 8 = 83 tokens. On call 2 it sends the system prompt, turn 1 in full (20), and the new query: 75 + 20 + 8 = 103. Each later call adds 20 more.

In words: each call is 20 tokens bigger than the one before, because everything said so far goes again.

Now we run this: build the message list the way an application would, count what is sent on each of six calls, and compare with a model that did not need the history.

```python
SYSTEM = {"role": "system", "content": "You are a BITS course assistant. Answer only course-related queries."}
SYSTEM_TOKENS = 75
QUERY_TOKENS = 8
ANSWER_TOKENS = 12

history = []
total_sent = 0
for call in range(1, 7):
    history.append({"role": "user", "content": f"question {call}"})
    messages = [SYSTEM] + history
    users = sum(1 for m in messages if m["role"] == "user")
    answers = sum(1 for m in messages if m["role"] == "assistant")
    sent = SYSTEM_TOKENS + users * QUERY_TOKENS + answers * ANSWER_TOKENS
    total_sent += sent
    print(f"call {call}: {len(messages)} messages, {sent} tokens sent")
    history.append({"role": "assistant", "content": f"answer {call}"})

print("total tokens sent over 6 calls:", total_sent)
print("if the model remembered and nothing were resent:", 6 * (SYSTEM_TOKENS + QUERY_TOKENS))
```

**Reading the output**

- Calls 1 to 6 send 83, 103, 123, 143, 163 and 183 tokens. The first value matches the hand figure of 83, the second matches 103.
- The six calls send 798 tokens in total. A model that remembered would need only 6 x 83 = 498. The extra 300 tokens are the price of statelessness.
- The message count goes 2, 4, 6 and so on up to 12: one more user message and one more assistant message per call.
- A wrong value would look like a flat 83 on every call. That means the history was not resent, so the model would have nothing to resolve "its" against.

**Line by line**

- `history.append(...)` for the user happens before the call, and the assistant message is appended after it, so the answer is in the history for the next call but not for its own call.
- `users * QUERY_TOKENS + answers * ANSWER_TOKENS` counts the history by role, which is how a real application would sum token counts per message.

### How many turns fit in a context window: by hand

A **context window** is the place where the model can see the tokens at once: all the tokens it can see. A window of 200 tokens means the model can see at most 200 tokens at that moment.

Suppose the window is 200 tokens. Today's windows are millions of tokens, but a tiny one makes the arithmetic visible. One turn takes 20 tokens. How many turns can the window hold?

The space is shared. The window must carry the system prompt, then turn one (query and answer), then turn two, and so on. A turn has input tokens (the query) and output tokens (the model's response), and put together all of it must fit in the 200 tokens.

1. Some of the 200 tokens are already taken by the system prompt and other fixed text. Suppose that takes 75 tokens.
2. What remains is 200 - 75 = 125 tokens for the turns.
3. Each turn takes 20, so 125 / 20 = 6.25, which is 6 whole turns with 5 tokens to spare.
4. If a document is also uploaded, it takes tokens from the same 125.

In words: the window is one shared budget. Fixed text is paid first, and the turns share what is left.

:::note Correction
Six whole turns fit, not five: 125 divided by 20 is 6.25, and a turn cannot be split. The window size of a real model changes often and is not quoted here; check the provider's page for the current figure.
:::

The same arithmetic holds for a large model. A Claude model such as Sonnet has a window far larger than 200 tokens, but it still carries the system prompt, the user prompts and the assistant prompts, and they still share the window.

```mermaid
flowchart LR
  W["Context window<br/>200 tokens"] --> F["Fixed part<br/>75 tokens"]
  W --> T["Room for turns<br/>125 tokens"]
  T --> N["20 tokens per turn<br/>6 whole turns fit"]
  N --> X["Turn 7 does not fit:<br/>trim, summarise or retrieve"]
```

Next we reproduce those hand numbers, add a sliding window of the last three turns, and add a 60-token document to see what an upload does to the room left.

```python
WINDOW = 200
FIXED = 75
PER_TURN = 20

left = WINDOW - FIXED
print("window", WINDOW, "| fixed part", FIXED, "| left for turns", left)
print("whole turns that fit:", left // PER_TURN, "| tokens left over:", left % PER_TURN)

used = FIXED
kept = []
for turn in range(1, 9):
    if used + PER_TURN > WINDOW:
        print(f"turn {turn}: needs {PER_TURN}, only {WINDOW - used} left, so trim or summarise")
        break
    kept.append(turn)
    used += PER_TURN
    print(f"turn {turn}: sent {used} of {WINDOW}")

window_turns = kept[-3:]
print("sliding window of the last 3 turns:", window_turns)
print("tokens sent with that window:", FIXED + PER_TURN * len(window_turns))

DOCUMENT = 60
left_with_doc = WINDOW - FIXED - DOCUMENT
print("with a 60-token document: left", left_with_doc, "| whole turns", left_with_doc // PER_TURN)
```

**Reading the output**

- 125 tokens are left after the 75-token fixed part, and `125 // 20` is 6 whole turns with 5 tokens left over. These match the hand figures.
- Turn 7 fails: only 5 tokens are left, so something must be trimmed, summarised or retrieved.
- A sliding window of turns 4, 5 and 6 sends 75 + 60 = 135 tokens, the same as the cost after turn 3. Cost stays flat instead of growing.
- A 60-token document leaves 65 tokens, which is room for only 3 turns. One upload halves the conversation.
- A wrong value would be 5 or 7 turns. Five means the 5 spare tokens were mistaken for a turn boundary. Seven means the fixed part was forgotten.

**Line by line**

- `used + PER_TURN > WINDOW` is the test before each turn is added, so the window is never overfilled.
- `kept[-3:]` keeps the newest three turns, which is what a sliding window does.

### Strategies for managing the window

Context management by ChatGPT, Claude and Gemini improves day by day. Compared with two or three years ago, or even a month ago, they manage the window far more efficiently: how they summarise and how they use the space. A detailed treatment comes later under context engineering. The strategies named here are:

- Keep the key facts as structured state.
- Summarise older turns.

:::note Added for this site
Two more strategies from the course material complete the usual list: a sliding window over the last k turns, and retrieving only the past turns that are relevant to the new message. The sliding window is the one run above. None of the four is tested against a real model here.
:::

For now, remember what a single turn and a multi turn are, and always remember that a language model is memoryless: that is what stateless means.

## Conversational design patterns

Think of talking over the phone, or with a friend, or booking something. Different moments call for different kinds of conversation.

- When you book a ticket, the booking side clarifies: "Do you want to book two tickets?"
- Once the details are in, it confirms.
- If something is not handled, an error mechanism, a graceful fallback, must take over.
- Sometimes the model has to accept uncertainty and say that it could not find the answer.

These are the four patterns to design into your own chatbots: **clarification**, **confirmation**, **graceful fallback** and **uncertainty-aware response**.

- **Clarification.** Use it when the request is ambiguous or details are missing. Ask for what is missing.
- **Confirmation.** Use it before an irreversible or costly action. The system asks "Do you want to submit?" and the user says yes.
- **Graceful fallback.** Use it when the request is out of scope or not understood. It is also the route when you want to escalate to someone else.
- **Uncertainty-aware response.** Use it when the model's confidence is very low and there is no supporting evidence.

| Pattern | When to use | Example response |
| --- | --- | --- |
| Clarification | Request is ambiguous or missing details | "Do you mean the mid-semester or the comprehensive exam?" |
| Confirmation | Before an irreversible or costly action | "Submit Assignment 1 now? You cannot edit it afterwards." |
| Graceful fallback | Out of scope or not understood | "I cannot handle fee refunds, but Student Services can. Here is their contact." |
| Uncertainty-aware response | Low confidence or no supporting evidence | "I could not find this in the course handout; please confirm with the instructor." |

:::note Added for this site
The flow below is one way to order the four patterns. The order is a design choice, not a rule.
:::

```mermaid
flowchart TD
  U["User request"] --> S{"In scope and<br/>understood?"}
  S -->|"no"| F["Graceful fallback<br/>say what you cannot do,<br/>point to who can, escalate"]
  S -->|"yes"| A{"Ambiguous or<br/>details missing?"}
  A -->|"yes"| C["Clarify"]
  C --> A
  A -->|"no"| E{"Evidence and<br/>confidence enough?"}
  E -->|"no"| UN["Uncertainty-aware reply<br/>say what is not found"]
  E -->|"yes"| X{"Irreversible<br/>or costly?"}
  X -->|"yes"| CF["Confirm, then act"]
  X -->|"no"| R["Answer or act"]
```

## Designing responses for user intent

A restaurant shows the five intents.

- **Information.** Ask the waiter what today's special is. The waiter answers briefly: these are the dishes available. Give a direct, concise answer and cite the source.
- **Transactional.** Phone the same restaurant and say "book me a table". The person at the desk asks how many people and at what time. Collect the required details, confirm, then act.
- **Complaint and escalation.** At the same restaurant, say the food was cold. The waiter apologises and calls the manager. Acknowledge, apologise, and escalate to a human.
- **Troubleshooting.** When someone says something is not working, give step-by-step guidance and check each result.
- **Out of scope.** When the system does not know the answer, it should say so gracefully and reply briefly, steering back to what it can do.

| Intent | Response strategy | Example user message |
| --- | --- | --- |
| Informational | Direct, concise answer; cite the source | "What is top_p?" |
| Transactional | Collect required details, confirm, then act | "Register me for the makeup exam." |
| Troubleshooting | Step-by-step guidance; check each result | "I cannot log in to the LMS." |
| Complaint | Acknowledge, apologise, escalate to a human | "This is the third time my query is unanswered!" |
| Out of scope | Brief friendly reply; steer back to scope | "Tell me a joke." |

```mermaid
flowchart LR
  I["User message"] --> K{"Which intent?"}
  K -->|"informational"| A1["Short answer<br/>and source"]
  K -->|"transactional"| A2["Collect details<br/>confirm, then act"]
  K -->|"troubleshooting"| A3["Step by step<br/>check each result"]
  K -->|"complaint"| A4["Acknowledge, apologise<br/>escalate to a human"]
  K -->|"out of scope"| A5["Brief friendly reply<br/>steer back"]
```

The intent decides the strategy before any wording is chosen.

## What limits the context window

**A reader would ask: if the context window has no fixed length, what limits it? The number of tokens, or something like top-k?**

The number of tokens. A context window is measured in tokens, and every model has its own token limit.

- Those tokens include input tokens, output tokens and system tokens. It is not only the conversation.
- When you chat with a product such as ChatGPT, the window holds your query and the model's response, and also the built-in prompts the provider has placed in the background.
- Input tokens and output tokens are priced separately: the provider calculates the cost of input and the cost of output on their own.
- The simple definition: the context window is the number of tokens the model can see at once. If a model has a window of 2 million tokens (a figure quoted for one current model; check the provider for today's value), it can see up to 2 million tokens at the same time.
- Among those tokens are the user query, the system prompts, the tokens the model gives back as its response, and any other details such as your own personalised information. All of them count as tokens.

Later, in the chapters on context engineering, the picture of how the window is managed and what makes a good system prompt is filled in.

## Common mistakes

1. **Trusting the system prompt as a lock.** It feels safe because the model usually obeys it. A user can try to override a persona or a scope, so enforce critical rules outside the prompt with validation and permission checks.
2. **Assuming the model remembers the last turn.** It feels natural because the chat looks continuous. The application resends the history on every call; if it does not, the second question stands alone.
3. **Counting only the visible chat against the window.** It feels right because that is all you see. System prompts, provider prompts, uploaded documents and the reply all count too.
4. **Treating the arithmetic as whole turns only when it is not.** 125 / 20 = 6.25 gives six turns, not five or seven. Always round down for whole turns.
5. **Skipping the confirmation before an irreversible action.** It feels faster to act at once. Ask before a submit, a booking or a payment, as the restaurant desk repeats the table back.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name the three message roles and say what each carries.</summary>

System carries the developer's rules: persona, scope, format. User carries the user's request. Assistant carries the model's reply, including earlier replies kept as history. The three separate who is speaking.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which pattern fits "Do you want to book two tickets?" and which fits "Submit now? You cannot edit afterwards"?</summary>

The first is clarification: a detail is missing or ambiguous. The second is confirmation: an irreversible action is about to happen.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A window is 300 tokens, the fixed part is 90 and each turn is 25. How many whole turns fit, and how many tokens are left over?</summary>

300 - 90 = 210 tokens for turns. 210 / 25 = 8.4, so 8 whole turns, using 200 tokens, with 10 left over.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why does the cost of a chat grow with each turn although each new question is short?</summary>

The model is stateless, so the application resends the system prompt and the whole history on every call. In our example each call is 20 tokens larger than the one before: 83, 103, 123 and so on.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> A user writes "this is the third time my query is unanswered". Which intent is this, and which two patterns appear in a good reply?</summary>

It is a complaint. A good reply acknowledges and apologises, then escalates to a human. Escalation is the graceful fallback route, because the assistant cannot resolve it alone.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Why can a 2-million-token window still run out of room in a chat?</summary>

Everything shares one budget: system prompt, provider prompts, uploaded documents, every earlier turn and the reply being generated. A large window only moves the limit further away. The same arithmetic applies, and cost and latency grow with the tokens sent long before the limit is reached.

</details>

## Go deeper

- Course material on conversational design patterns and intent handling (Jurafsky and Martin, 2025; OpenAI, 2025; Anthropic, 2025). Not re-opened for this chapter.
- Lost-in-the-middle behaviour of long contexts (Liu et al., 2024), relevant to why a bigger window is not always better. Not re-opened for this chapter.
- Uncertainty in language models (Kuhn et al., 2022; Kadavath et al., 2022), behind the uncertainty-aware pattern. Not re-opened for this chapter.

## Check yourself

- I can name the three message roles and say why critical rules belong outside the prompt.
- I can say when a task needs single turn and when it needs multi turn.
- I can explain why the application resends the history and what that costs.
- I can work out how many turns fit in a window from the window size, the fixed part and the turn size.
- I can choose between clarification, confirmation, graceful fallback and an uncertainty-aware response.
- I can pick a response strategy for informational, transactional, complaint, troubleshooting and out-of-scope messages.

## Where to go next

The next chapter shows these ideas in a live chat product with memory off and on, and then opens the system architecture: [Memory demo and conversation state](/docs/bits/conversational-ai/session-3/memory-demo-and-state).

Related: [Response control and structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs) for making replies machine-readable, and [Context, memory and orchestration](/docs/bits/conversational-ai/session-4/context-memory-orchestration) for how history and memory are managed in a production system.
