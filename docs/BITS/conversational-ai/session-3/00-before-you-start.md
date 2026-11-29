---
id: bits-conv-s3-prereqs
title: "Before you start: probability, JSON, search trees and state"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/conversational-ai/session-3/before-you-start
description: "Plain-language background on cumulative probabilities, JSON, validation, trees and search order, token budgets, stateless services and short-term against long-term storage, ahead of session 3."
tags: [bits, prerequisites]
---

**In one line.** This page explains, in simple words, the small ideas that session 3 takes for granted: running totals of probabilities, the shape of JSON, checking a form, walking a tree, a token budget, a service that forgets, and storage that lasts for different lengths of time.

:::tip Before you start
Reading time: about 25 minutes. Sessions 1 and 2 should be done.

After this page you can:
- work out a running total of probabilities and say which items a cut-off keeps;
- read a small JSON document and say what each type means;
- tell a shape check from a business-rule check;
- list the order in which breadth-first and depth-first search visit a small tree;
- work out how many whole turns fit in a token budget;
- say what a stateless service is and why a short-term store and a long-term store are different.
:::

:::note Added for this site
The background here is added to support the session. It is not class material.
:::

## What the session builds on

```mermaid
flowchart LR
  S2["Sessions 1 and 2<br/>tokens, stateless calls,<br/>sampling, prompt structure"] --> C1["Reasoning prompts<br/>chapter 1"]
  TR["Trees and search order"] --> C1
  PR["Running totals and<br/>powers of probabilities"] --> C2["Structured outputs<br/>chapter 2"]
  JS["JSON basics"] --> C2
  VA["Validation as<br/>checking a form"] --> C2
  TB["Token budgets"] --> C3["Design patterns<br/>chapter 3"]
  SL["Stateless service"] --> C3
  SL --> C4["Memory demo and state<br/>chapter 4"]
  ST["Short-term and<br/>long-term storage"] --> C4
```

| Prerequisite | One line | Where it is taught |
| --- | --- | --- |
| Running totals and powers | Add probabilities from the top down; raise to a power and rescale | General background |
| JSON basics | Named fields holding text, numbers, true or false, lists or nested objects | General background |
| Validation | Check a reply against a form before using it | General background |
| Trees and search order | Level by level, or one branch to the end | General background |
| Token budget | One shared allowance of tokens, spent in order | [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows) |
| Stateless service | A service that keeps nothing between calls | [Generation, training and limits](/docs/bits/conversational-ai/session-2/generation-training-and-limits) |
| Short-term and long-term storage | One for a conversation, one for across conversations | General background |

### Probabilities and running totals

**In simple words.** A model gives every candidate next token a probability, a number from 0 to 1, and all the probabilities add up to 1. A running total (a cumulative sum) lists them from the most likely downwards and adds as you go. A cut-off such as 0.7 means: walk down the list and stop at the first place where the running total reaches 0.7.

**A tiny example.** Three tokens have probabilities 0.5, 0.3 and 0.2. The running totals are 0.5, then 0.5 + 0.3 = 0.8, then 0.8 + 0.2 = 1.0. With a cut-off of 0.7 the first total (0.5) is too small and the second (0.8) is enough, so the first two tokens are kept and the third is dropped.

```python
import numpy as np

probs = np.array([0.5, 0.3, 0.2])
print(np.cumsum(probs))
```

This prints `[0.5 0.8 1. ]`.

**A second small idea: powers and rescaling.** Raising a number below 1 to a power above 1 makes it smaller, and a larger number shrinks less in relative terms. Take 0.6 and 0.4 and square them: 0.36 and 0.16. They now add to 0.52, not 1, so divide each by 0.52 to rescale: 0.692 and 0.308. The leader grew from 0.6 to 0.692. That is how a temperature setting sharpens or flattens a distribution.

**Why this session needs it.** [Response control and structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs) cuts a list of tokens by running total (top-p) and reshapes it with a power (temperature).

**Check yourself.**

<details>
<summary><strong>Q.</strong> Probabilities are 0.4, 0.3, 0.2 and 0.1. How many tokens does a cut-off of 0.8 keep?</summary>

The running totals are 0.4, 0.7, 0.9 and 1.0. The total first reaches 0.8 at the third token (0.9), so three tokens are kept.

</details>

### JSON basics

**In simple words.** JSON (JavaScript Object Notation) is a plain-text way to write data. An object is a set of named fields inside curly braces. Each value is one of a few types: text (in double quotes), a number, true or false, null (nothing), a list (in square brackets) or another object.

**A tiny example.**

```json
{"name": "Priya", "age": 22, "cities": ["Chennai", "Pune"], "member": true, "note": null}
```

The value of `name` is text, `age` is the number 22, `cities` is a list of two texts, `member` is true and `note` is empty. The number 22 and the text "22" are different things: a program can add to the first and not to the second.

```python
import json

data = json.loads('{"name": "Priya", "age": 22, "cities": ["Chennai", "Pune"]}')
print(data["age"] + 1, data["cities"][1])
```

This prints `23 Pune`. If `age` had arrived as the text "twenty-two", the same line would fail.

**Why this session needs it.** [Response control and structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs) asks a model to reply in JSON so that a program can read the fields.

**Check yourself.**

<details>
<summary><strong>Q.</strong> In `{"count": "5"}`, is `count` a number?</summary>

No. The quotes make it text. A number would be written `{"count": 5}`.

</details>

### Validation: checking a form

**In simple words.** Validation means checking something against rules before you accept it, like a clerk who looks over a form. There are two kinds of rule. A shape rule says what the form must look like: age is a number, city is one of a fixed list, name is present. A business rule says what the business allows, and depends on the situation: a loan extension is at most 30 days.

**A tiny example.** A form says `days: 90`. The shape check passes, because 90 is a whole number. The business rule "at most 30" fails. The same form with `days: "ninety"` fails the shape check at once.

```python
reply = {"days": 90}
print(isinstance(reply["days"], int), 1 <= reply["days"] <= 30)
```

This prints `True False`: the first value is the shape check, the second is the business rule.

**Why this session needs it.** [Response control and structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs) separates a schema (shape) from business rules and retries when a check fails.

**Check yourself.**

<details>
<summary><strong>Q.</strong> Is "age must be at least 21" a shape rule or a business rule?</summary>

A business rule. The shape rule only says age is a number; the number 21 is whatever the business decides.

</details>

### Trees and search order

**In simple words.** A tree is a start point (the root) with branches. Each branch leads to a node, and a node can have branches of its own. A node with no branches is a leaf. To search a tree you must choose an order. Breadth-first search (BFS) visits every node at one level before going down. Depth-first search (DFS) follows one branch to its end, then backs up and tries the next.

**A tiny example.** The root R has two children, A and B. A has two children, A1 and A2. B has one child, B1.

- BFS visits R, then A and B, then A1, A2 and B1: `R, A, B, A1, A2, B1`.
- DFS visits R, then A, then A1 and A2 (the end of A's branch), then B and B1: `R, A, A1, A2, B, B1`.

**Pruning** means dropping a branch that cannot lead to the goal, so that nothing below it is visited.

**Why this session needs it.** [In-context learning and reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts) explores several reasoning paths as a tree and prunes the weak ones.

**Check yourself.**

<details>
<summary><strong>Q.</strong> In the tree above, which search visits A1 before B, and which visits B before A1?</summary>

Depth-first visits A1 (third) before B (fifth). Breadth-first visits B (third) before A1 (fourth).

</details>

### Token budgets

**In simple words.** A context window is the number of tokens a model can see in one call, and everything shares it: the system prompt, the history, any uploaded document and the reply. Fixed text is paid first; the turns share what is left. A turn cannot be split, so round down.

**A tiny example.** A window of 200 tokens holds a 75-token fixed part. That leaves 200 - 75 = 125 tokens. A turn takes 20 tokens, and 125 / 20 = 6.25, so 6 whole turns fit with 5 tokens left over.

```python
window, fixed, per_turn = 200, 75, 20
left = window - fixed
print(left, left // per_turn, left % per_turn)
```

This prints `125 6 5`.

**Why this session needs it.** [Conversational design patterns](/docs/bits/conversational-ai/session-3/conversational-design-patterns) works this sum by hand and in code.

**Check yourself.**

<details>
<summary><strong>Q.</strong> A window is 100 tokens, the fixed part is 40 and a turn takes 25. How many whole turns fit?</summary>

100 - 40 = 60 tokens for turns. 60 / 25 = 2.4, so 2 whole turns.

</details>

### Stateless services

**In simple words.** A stateless service keeps nothing between calls. Each call must carry everything the service needs, like handing a new clerk the full file every time you visit. A language model behaves this way: it has no memory of the last call. The application around it remembers, and sends the history again.

**A tiny example.** Call 1 sends "Find a flight to Delhi". Call 2 must send the first message again together with "From Chennai", or the model will see only "From Chennai" and not know what it means.

**Why this session needs it.** [Conversational design patterns](/docs/bits/conversational-ai/session-3/conversational-design-patterns) shows what resending costs, and [Memory demo and state](/docs/bits/conversational-ai/session-3/memory-demo-and-state) shows where the remembering is done.

**Check yourself.**

<details>
<summary><strong>Q.</strong> If a model is stateless, how can a chat look continuous?</summary>

The application stores the conversation and sends the earlier messages along with each new one.

</details>

### Short-term and long-term storage

**In simple words.** Some things need to live only as long as one conversation, such as the destination you just typed. Others should last across conversations, such as "prefers window seats". The first is kept in short-term storage, which is cleared when the conversation ends. The second is kept in long-term storage, which survives and can be read by later conversations.

**A tiny example.** A hotel desk has a whiteboard and a guest book. The whiteboard holds today's room requests and is wiped each evening. The guest book holds each guest's likes and stays from year to year.

```python
guest_book = {"Priya": {"seat": "window"}}
whiteboard = {"destination": "Delhi"}
whiteboard.clear()
print(guest_book, whiteboard)
```

This prints `{'Priya': {'seat': 'window'}} {}`: the whiteboard is empty and the guest book is untouched.

**Why this session needs it.** [Memory demo and state](/docs/bits/conversational-ai/session-3/memory-demo-and-state) separates conversation state (short-term) from memory (long-term).

**Check yourself.**

<details>
<summary><strong>Q.</strong> Which store should hold "the user wants a flight to Delhi today" and which "the user is vegetarian"?</summary>

The flight request belongs in short-term storage, since it matters only to this conversation. The diet belongs in long-term storage, since it should apply to later conversations too.

</details>

## Words you will meet in this session

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| In-context learning | Teaching a model with examples inside the prompt | Three labelled reviews before the real one |
| Chain-of-thought | Asking for the steps before the answer | "23 - 20 = 3, then 3 + 6 = 9" |
| Tree-of-thought | Trying several reasoning paths and pruning weak ones | Game of 24 |
| Temperature, top-p | Randomness setting, and a cut of the unlikely tail | Top-p 0.7 keeps 0.50 and 0.20 |
| JSON schema | A contract for the shape of a JSON reply | `unit` must be "C" or "F" |
| Constrained sampling | Only legal tokens can be chosen while writing | "amazing" blocked |
| Message role | Who is speaking: system, user or assistant | System sets the rules |
| Conversation state, memory, context | Kept for the session; kept across sessions; sent on this call | Slots; window seat; the prompt |

## Quick self-test

<details>
<summary><strong>Q1.</strong> Probabilities 0.50, 0.20, 0.15, 0.08 and 0.07. Which tokens does a cut-off of 0.9 keep?</summary>

The running totals are 0.50, 0.70, 0.85, 0.93 and 1.00. The total first passes 0.9 at the fourth token, so four tokens are kept.

</details>

<details>
<summary><strong>Q2.</strong> Why is `{"age": "22"}` a problem for a program that adds 1 to the age?</summary>

The quotes make 22 text, not a number, so adding fails or gives the wrong result.

</details>

<details>
<summary><strong>Q3.</strong> A reply passes the shape check but breaks "at most 30 days". Is it accepted?</summary>

No. Both the shape check and the business rules must pass before an action is taken.

</details>

<details>
<summary><strong>Q4.</strong> A tree has the root R with children A and B only. In what order does breadth-first search visit them?</summary>

R, then A and B.

</details>

<details>
<summary><strong>Q5.</strong> A window of 300 tokens has a fixed part of 90 and each turn takes 25. How many whole turns fit?</summary>

300 - 90 = 210, and 210 / 25 = 8.4, so 8 whole turns.

</details>

<details>
<summary><strong>Q6.</strong> Why does a chat that is already 10 turns long cost more per call than one that is 2 turns long?</summary>

The service is stateless, so every call carries the whole history again, and a longer history means more tokens.

</details>

<details>
<summary><strong>Q7.</strong> Where should a note that "the user prefers window seats" be stored if it must apply next week?</summary>

In long-term storage, outside the conversation.

</details>

## Start here

- First chapter: [In-context learning and reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts).
- Revision sheet for the whole session: [Session 3 cheatsheet](/docs/bits/conversational-ai/session-3/cheatsheet).
