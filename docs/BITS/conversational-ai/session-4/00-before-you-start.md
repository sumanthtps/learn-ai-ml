---
id: bits-conv-s4-prereqs
title: "Before you start: state, budgets, attention and sparse models"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/conversational-ai/session-4/before-you-start
description: "Plain-language background on stateless and stateful systems, caches and databases, percentages and token budgets, forms with slots, logs and traces, attention as a weighted average, parameters, and sparse routing, ahead of session 4."
tags: [bits, prerequisites]
---

**In one line.** This page explains, in simple words, the small ideas that the four chapters of session 4 take for granted, each with a tiny worked example you can check with a pencil.

:::tip Before you start
Reading time: about 25 minutes. Sessions 1 to 3 should be done, in particular the idea that a model is stateless ([Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows)) and the memory demo ([Memory demo and conversation state](/docs/bits/conversational-ai/session-3/memory-demo-and-state)).

After this page you can:
- say what stateless and stateful mean, and what a cache, a database and a time to live are;
- split a window into percentages of tokens, and read a form with blank slots;
- say what a log and a trace record;
- work out a three-number softmax and a weighted average by hand;
- say why a 4096 by 4096 layer has 16.8 million weights, and what sparse routing to the top 2 means.
:::

:::note Added for this site
The background here is added to support the session. It is not class material. The numbers on this page were computed by a short script, or are plain arithmetic you can repeat by hand.
:::

## What the session builds on

```mermaid
flowchart LR
  A["Stateless and stateful"] --> C1["Chapter 1<br/>architecture and state"]
  B["Cache, database, TTL"] --> C1
  F["A form with slots"] --> C2["Chapter 2<br/>state and the turn loop"]
  L["Logs and traces"] --> C2
  P["Percentages and budgets"] --> C3["Chapter 3<br/>context, memory, orchestration"]
  A --> C3
  W["Weighted average, softmax"] --> C4["Chapter 4<br/>models and mixture of experts"]
  PA["Parameters as weights"] --> C4
  SP["Sparse, dense, top-k"] --> C4
```

| Prerequisite | One line | Used in |
| --- | --- | --- |
| Stateless and stateful | Stateless forgets between calls; stateful keeps something | [Chapter 1](/docs/bits/conversational-ai/session-4/architecture-and-conversation-state) |
| Cache, database, TTL | A fast short-lived copy against a slow durable store | [Chapter 1](/docs/bits/conversational-ai/session-4/architecture-and-conversation-state) |
| A form with slots | Named blanks that are filled in step by step | [Chapter 2](/docs/bits/conversational-ai/session-4/state-and-the-turn-loop) |
| Log and trace | A record of what happened, and a timed record of one request | [Chapter 2](/docs/bits/conversational-ai/session-4/state-and-the-turn-loop) |
| Percentages and token budgets | A window shared out in percent, then in tokens | [Chapter 3](/docs/bits/conversational-ai/session-4/context-memory-orchestration) |
| Softmax and weighted average | Scores to shares, shares to a mixture | [Chapter 4](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts) |
| Parameters as weights | One learned number per connection | [Chapter 4](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts) |
| Sparse against dense, top-k routing | Use some of the parts, chosen by score | [Chapter 4](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts) |

## Stateless and stateful

**In simple words.** A **stateless** thing treats every request as brand new. It keeps nothing from the last one. A **stateful** thing remembers. A language model is stateless: it sees only the messages sent with the current call.

**A tiny example.** A person at a help desk who loses their memory after every visitor is stateless. You say "My name is Asha" and walk away. You return and ask "What is my name?" and the person cannot tell you. Now give the person a notebook. Before each visitor they read the notebook, and after each visitor they write in it. The person is still forgetful, but the desk as a whole is stateful, because the notebook holds the memory.

Count it. Call 1 sends 1 message: "My name is Asha." Call 2 sends only "What is my name?", which is again 1 message, so the name is not there. If the application resends the earlier messages, call 2 carries 3 messages (the name, the reply, the question) and the answer is possible.

In words: stateless means the call carries everything it needs; stateful means something outside the call keeps the rest.

**Why session 4 needs it.** The whole of [chapter 1](/docs/bits/conversational-ai/session-4/architecture-and-conversation-state) is about building the notebook around a forgetful model.

**Check yourself.**

<details>
<summary><strong>Q.</strong> A model gets "My name is Asha" in one call and "What is my name?" in the next call, with nothing else sent. Can it answer?</summary>

No. The second call carries only one message, and the name is not in it. The application must resend the earlier message.

</details>

## Cache, database and time to live

**In simple words.** A **database** keeps data for a long time on disk. It is durable, and it is slower. A **cache** keeps a copy in fast memory, so reading it is quick, but a copy can be lost. A cache entry usually has a **time to live** (TTL): a count of minutes after which it expires and is removed.

**A tiny example.** A cache entry with a 30-minute TTL is saved at minute 0, so it expires at minute 30.

- Read at minute 20: 20 is less than 30, so the entry is still there.
- Read at minute 31: 31 is more than 30, so the entry is gone and the cache returns nothing.

If a copy was also saved in the database, the data is still there at minute 31. The system reads it from the database, and may put it back in the cache.

In words: a cache is a database with an expiry date on every row, traded for speed.

**Why session 4 needs it.** The dialogue history of a chat is kept in a cache for the live session and copied to a database, so a restarted server can rebuild it.

**Check yourself.**

<details>
<summary><strong>Q.</strong> A cache has a TTL of 30 minutes. A user comes back after 45 idle minutes. Is the cache entry still there?</summary>

No, 45 is more than 30, so it has expired. Only a copy in the database could still be read.

</details>

## Percentages and token budgets

**In simple words.** A **percentage** is a share out of 100. To find 30% of a number, multiply by 0.30. A **token** is a small chunk of text, and a **token budget** shares the tokens of a context window between the parts of a prompt.

**A tiny example.** A window holds 2,000 tokens. You give 30% to retrieved text and 15% to the reply.

1. 30% of 2,000 is $0.30 \times 2000 = 600$ tokens.
2. 15% of 2,000 is $0.15 \times 2000 = 300$ tokens.
3. Together they take 900 tokens, so 1,100 tokens are left for everything else.

In words: reserve the reply's share first, then pack the input into what remains.

**Why session 4 needs it.** [Chapter 3](/docs/bits/conversational-ai/session-4/context-memory-orchestration) splits a 1,000-token window into six parts and trims an over-long prompt to fit.

**Check yourself.**

<details>
<summary><strong>Q.</strong> What is 10% of a 1,000-token window, and what is left after you reserve 15% for the reply?</summary>

10% of 1,000 is 100 tokens. Reserving 15% takes 150 tokens, so 850 tokens are left for the input.

</details>

## A form with slots

**In simple words.** A **slot** is a named blank in a form: the field a task needs filled. A **step** says how far along the form is. You can read what is still missing by looking at the blanks, without rereading the conversation.

**A tiny example.** A makeup-exam form has three slots: course, exam and reason.

| Slot | Value after turn 3 |
| --- | --- |
| course | AIMLCZG521 |
| exam | mid-sem |
| reason | (blank) |

One of three slots is blank, so the next question is the reason. Once the reason is filled in, no slot is blank and the form can be confirmed.

In words: the blanks tell the system what to ask next.

**Why session 4 needs it.** The task state of [chapter 2](/docs/bits/conversational-ai/session-4/state-and-the-turn-loop) is exactly such a form.

**Check yourself.**

<details>
<summary><strong>Q.</strong> A flight form has four slots: from, to, date and tickets. Only "to" is filled. How many questions are still open?</summary>

Three: from, date and tickets.

</details>

## A log and a trace

**In simple words.** A **log** is a record of something that happened, written as the system runs. A **trace** follows one request from start to end. It is made of **spans**: one timed step each, such as "load state" or "call the model". Engineers read logs and traces to find faults and to count cost.

**A tiny example.** One request took 100 ms in total, made of three spans.

| Span | Time |
| --- | --- |
| Load state | 10 ms |
| Call the model | 80 ms |
| Save state | 10 ms |

The spans add up to 100 ms, and the longest span, the model call, is where to look first when a request is slow. A trace has an id, so everything recorded for that request can be found together.

In words: a trace tells you where the time went.

**Why session 4 needs it.** Runtime metadata, the fourth kind of state in [chapter 2](/docs/bits/conversational-ai/session-4/state-and-the-turn-loop), is a log and a trace per turn.

**Check yourself.**

<details>
<summary><strong>Q.</strong> A trace has spans of 20, 60 and 20 ms. How long was the request, and which span is the slowest?</summary>

$20 + 60 + 20 = 100$ ms. The 60 ms span is the slowest.

</details>

## Attention as a weighted average

**In simple words.** A **weighted average** mixes values using shares that add up to 1. A bigger share means more influence. **Softmax** turns any list of scores into such shares: raise $e$ (about 2.718) to each score, then divide each result by the total.

**A tiny example.** Three tokens have scores 2, 1 and 0, and values 10, 20 and 30.

1. Exponentials: $e^{2} = 7.389$, $e^{1} = 2.718$, $e^{0} = 1$. The total is 11.107.
2. Shares: $7.389 / 11.107 = 0.665$, $2.718 / 11.107 = 0.245$, $1 / 11.107 = 0.090$. They add up to 1.
3. Mix the values: $0.665 \times 10 + 0.245 \times 20 + 0.090 \times 30 = 14.25$.

$$
\text{share}_i = \frac{e^{s_i}}{\sum_j e^{s_j}}
$$

In words: the highest score gets the biggest share, every share is positive, and the shares sum to 1. The result, 14.25, leans towards the first value because its score was highest.

**Why session 4 needs it.** Attention in [chapter 4](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts) scores every token against every other, runs this softmax on each row, and mixes the value vectors with the shares.

**Check yourself.**

<details>
<summary><strong>Q.</strong> Scores 0, 0 and 0 go through softmax. What are the three shares?</summary>

Each exponential is 1 and the total is 3, so every share is $1/3$, about 0.333. Equal scores give equal shares.

</details>

## Parameters as weights

**In simple words.** A **parameter**, or **weight**, is one learned number. A layer that connects 4096 inputs to 4096 outputs has one weight for every pair, so it holds $4096 \times 4096$ of them.

**A tiny example.** Start small. A layer with 3 inputs and 2 outputs has $3 \times 2 = 6$ weights. Each output multiplies every input by its own weight and adds the results.

Now scale up: $4096 \times 4096 = 16{,}777{,}216$ weights, which is about 16.8 million, for one matrix. A transformer layer has several such matrices, and a model has dozens of layers, so the counts reach billions.

In words: "100 million parameters" means 100 million learned numbers. It does not describe how much training text was used.

**Why session 4 needs it.** [Chapter 4](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts) counts where a layer keeps its weights and what a mixture of experts leaves unused.

**Check yourself.**

<details>
<summary><strong>Q.</strong> How many weights does a layer with 10 inputs and 10 outputs have?</summary>

$10 \times 10 = 100$.

</details>

## Sparse against dense, and top-k routing

**In simple words.** A **dense** layer uses all its weights for every input. A **sparse** layer uses only some of them for each input. **Routing** picks which parts to use by giving each part a score. **Top-k** means keeping the $k$ highest scores.

**A tiny example.** A layer has 64 neurons, cut into 4 groups of 16. A router scores the four groups for one input: 0.1, 2.5, 1.2 and 0.4.

1. Keep the top $k = 2$ scores: group 2 (2.5) and group 3 (1.2).
2. Softmax over just those two: $e^{2.5} = 12.18$ and $e^{1.2} = 3.32$, so the shares are 0.786 and 0.214.
3. The output is 0.786 of group 2's answer plus 0.214 of group 3's answer. Groups 1 and 4 do no work for this input.

With $k = 1$ only 16 of 64 neurons would run, which is $16/64 = 0.25$ of the layer, so 75% of the work is skipped. With $k = 2$ the share is 0.5.

In words: sparse routing spends compute only where the scores are high. The unused groups still sit in memory, ready for the next input.

**Why session 4 needs it.** A mixture of experts in [chapter 4](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts) is a sparse feed-forward layer with this kind of router. Keep the name "router" apart from the orchestration router of [chapter 3](/docs/bits/conversational-ai/session-4/context-memory-orchestration), which picks a model or a path for a whole request.

**Check yourself.**

<details>
<summary><strong>Q.</strong> Scores 5, 1, 4 and 0 with $k = 2$. Which two parts run?</summary>

The parts with scores 5 and 4, which are the first and the third.

</details>

## Quick self-test

<details>
<summary><strong>Q1.</strong> Why can a stateless model sit inside a stateful application?</summary>

Because something outside the model, a store, keeps the state. The application loads it before each call, sends what the model needs, and saves the result afterwards.

</details>

<details>
<summary><strong>Q2.</strong> Why copy a cache entry to a database?</summary>

The cache is fast but its entries expire. The database copy is durable, so the data survives expiry or a restart.

</details>

<details>
<summary><strong>Q3.</strong> A 4,000-token window reserves 15% for the reply. How many tokens remain for the input?</summary>

15% of 4,000 is 600, so 3,400 tokens remain.

</details>

<details>
<summary><strong>Q4.</strong> Softmax gives shares 0.5, 0.3 and 0.2 to values 10, 20 and 30. What is the mixed value?</summary>

$0.5 \times 10 + 0.3 \times 20 + 0.2 \times 30 = 5 + 6 + 6 = 17$.

</details>

<details>
<summary><strong>Q5.</strong> A layer routes each input to 1 of 8 equal groups. What fraction of the layer works per input, and what fraction must be stored?</summary>

One eighth works, and all eight groups must be stored. Routing saves compute, not storage.

</details>

## Start here

Begin with [Why architecture matters: building a stateful system from a stateless model](/docs/bits/conversational-ai/session-4/architecture-and-conversation-state). The chapters then run in order: [State in detail and the turn loop](/docs/bits/conversational-ai/session-4/state-and-the-turn-loop), [Context, memory and orchestration](/docs/bits/conversational-ai/session-4/context-memory-orchestration) and [Choosing models and mixture of experts](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts). The revision sheet is at [Session 4 cheatsheet](/docs/bits/conversational-ai/session-4/cheatsheet).
