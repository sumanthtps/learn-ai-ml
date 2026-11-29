---
id: bits-conv-s5-prereqs
title: "Before you start: bytes, quadratic cost, prices, schemas and memory scores"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/conversational-ai/session-5/before-you-start
description: "Plain-language background on bytes per number, how cost grows with the square of length, price per million tokens, JSON and function signatures, similarity scores and scaling, ahead of session 5."
tags: [bits, prerequisites]
---

**In one line.** This page explains, in simple words, the small ideas that the seven chapters of session 5 take for granted, each with a tiny worked example you can check with a pencil.

:::tip Before you start
Reading time: about 25 minutes. Sessions 1 to 4 should be done, in particular the context window ([Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows)) and the token budget and memory strategies ([Context, memory and orchestration](/docs/bits/conversational-ai/session-4/context-memory-orchestration)).

After this page you can:
- say how many bytes a model needs for a given number of parameters and a given precision;
- say what happens to the cost of attention when the text gets twice as long;
- price a call from a price per million tokens;
- read a JSON object and a function signature with typed parameters;
- compute a cosine similarity and scale a list of scores to 0 to 1.
:::

:::note Added for this site
The background here is added to support the session. It is not class material. The numbers were computed by a short script, or are plain arithmetic you can repeat by hand. The prices on this page are invented for practice. Live prices differ.
:::

## What the session builds on

```mermaid
flowchart LR
  B["Bytes per number"] --> C2["Chapter 2<br/>quantisation and KV cache"]
  Q["Quadratic growth"] --> C1["Chapter 1<br/>efficient models"]
  Q --> C2
  P["Price per million tokens"] --> C3["Chapter 3<br/>token economics"]
  J["JSON and function signatures"] --> C4["Chapter 4<br/>function calling"]
  L["A loop with a stop rule"] --> C5["Chapter 5<br/>ReAct and production"]
  S["Cosine and scaling to 0 to 1"] --> C6["Chapter 6<br/>memory types and stores"]
  P --> C7["Chapter 7<br/>context engineering and privacy"]
```

| Prerequisite | One line | Used in |
| --- | --- | --- |
| Bytes per number | A bigger number format takes more memory | [Chapter 2](/docs/bits/conversational-ai/session-5/quantization-and-kv-cache) |
| Rounding and precision | Fewer digits, smaller storage, small error | [Chapter 2](/docs/bits/conversational-ai/session-5/quantization-and-kv-cache) |
| Quadratic growth | Twice the text, four times the pairs | [Chapter 1](/docs/bits/conversational-ai/session-5/efficient-models) |
| Price per million tokens | Cost is tokens divided by a million, times the price | [Chapter 3](/docs/bits/conversational-ai/session-5/token-economics) |
| JSON and function signatures | A data format, and a named function with typed inputs | [Chapter 4](/docs/bits/conversational-ai/session-5/function-calling) |
| A loop with a stop rule | Repeat steps, but stop at a limit | [Chapter 5](/docs/bits/conversational-ai/session-5/react-agents) |
| Cosine similarity | How close two lists of numbers point | [Chapter 6](/docs/bits/conversational-ai/session-5/memory-types) |
| Scaling to 0 to 1 | Put different scores on one scale before adding | [Chapter 6](/docs/bits/conversational-ai/session-5/memory-types) |
| Personal data and deletion | Records about a person need rules | [Chapter 7](/docs/bits/conversational-ai/session-5/context-engineering) |

## Bytes per number

**In simple words.**

- A computer stores each number in a fixed number of **bytes**.
- A **parameter** is one learned number inside a model.
- More bytes per number means more precision and more memory.

**A tiny example.** A model has 7 billion parameters.

1. At 4 bytes each (32-bit floats) it needs $7 \times 10^9 \times 4 = 28$ GB.
2. At 2 bytes each (16-bit) it needs 14 GB.
3. At 1 byte each (8-bit integers) it needs 7 GB.
4. At half a byte each (4-bit) it needs 3.5 GB.

In words: memory is parameters times bytes per parameter, so halving the bytes halves the memory.

**Why session 5 needs it.** [Chapter 2](/docs/bits/conversational-ai/session-5/quantization-and-kv-cache) shrinks a model by storing each weight in fewer bytes.

**Check yourself.**

<details>
<summary><strong>Q.</strong> A model has 70 billion parameters stored in 2 bytes each. How many GB is that?</summary>

$70 \times 10^9 \times 2 = 140$ GB.

</details>

## Rounding and precision

**In simple words.** **Precision** is how many digits you keep. Keeping fewer digits saves space, and it adds a small error.

**A tiny example.** Store three weights 0.12, -0.5 and 0.31 as whole numbers from -127 to 127.

1. The biggest size is 0.5, so one step is $0.5 / 127 = 0.003937$.
2. Divide each weight by the step and round: 30, -127 and 79.
3. Turn them back by multiplying by the step: 0.1181, -0.5000 and 0.3110.
4. The first weight came back as 0.1181 instead of 0.12, an error of about 0.002.

In words: you trade a little accuracy for a smaller number to store. Chapter 2 shows how much accuracy is lost at each width.

**Check yourself.**

<details>
<summary><strong>Q.</strong> A weight of 0.25 is stored with step 0.1 and rounded to a whole number of steps. What comes back?</summary>

- $0.25 / 0.1 = 2.5$.
- A round-half-to-even rule gives 2, so 0.2 comes back.
- A round-half-up rule gives 3, so 0.3 comes back.
- Either way the error is 0.05.

</details>

## Quadratic growth

**In simple words.** Attention compares every token with every other token. For $n$ tokens that is $n \times n$ pairs, so the work grows with the **square** of the length.

**A tiny example.**

| Tokens | Pairs |
| --- | --- |
| 1,000 | 1,000,000 |
| 2,000 | 4,000,000 |
| 4,000 | 16,000,000 |

Doubling the text multiplies the pairs by 4. Doubling it again multiplies by 4 again.

In words: long inputs get expensive faster than they get long. That is the reason for the efficiency tricks in [chapter 1](/docs/bits/conversational-ai/session-5/efficient-models).

**Check yourself.**

<details>
<summary><strong>Q.</strong> By what factor does the number of pairs grow if the text becomes 10 times longer?</summary>

$10 \times 10 = 100$ times.

</details>

## Price per million tokens

**In simple words.** A **token** is a small chunk of text. Providers quote a price per million tokens, with one price for input and a higher one for output.

**A tiny example.** An invented price list: \$2 per million input tokens and \$10 per million output tokens. One call sends 3,000 tokens in and gets 500 out.

1. Input: $3000 / 1{,}000{,}000 \times 2 = 0.006$ dollars.
2. Output: $500 / 1{,}000{,}000 \times 10 = 0.005$ dollars.
3. Total: \$0.011.

In words: divide the tokens by a million and multiply by the price, once for input and once for output. A model that writes less can cost less than one that reads less.

**Why session 5 needs it.** [Chapter 3](/docs/bits/conversational-ai/session-5/token-economics) compares models and self-hosting by cost, and [chapter 7](/docs/bits/conversational-ai/session-5/context-engineering) shows why a focused window is cheaper.

**Check yourself.**

<details>
<summary><strong>Q.</strong> With the same invented prices, what does a call with 10,000 tokens in and 200 out cost?</summary>

- Input $10{,}000 / 10^6 \times 2 = 0.02$ dollars.
- Output $200 / 10^6 \times 10 = 0.002$ dollars.
- Total \$0.022.

</details>

## JSON and function signatures

**In simple words.**

- **JSON** is a plain-text format for data: curly braces hold named fields, such as `"unit": "celsius"`.
- A **function signature** names a function and lists its inputs with their types.
- A **schema** is a description of which fields are allowed, which are required and what type each has.

**A tiny example.** A weather function takes a location (text) and an optional unit. It returns:

```json
{"location": "Paris", "temperature": 22, "unit": "celsius"}
```

- `location` and `temperature` are required in the answer, `unit` may be left out.
- `temperature` must be a number. The text `"twenty-two"` is the wrong type.
- A reply without `location` is invalid, because a required field is missing.

In words: a schema lets a program check a reply before using it.

**Why session 5 needs it.** [Chapter 4](/docs/bits/conversational-ai/session-5/function-calling) has the model fill in a function's inputs as JSON that follows a schema.

**Check yourself.**

<details>
<summary><strong>Q.</strong> A schema requires `location` and `temperature`. Is `{"temperature": 22}` valid?</summary>

No. The required field `location` is missing.

</details>

## A loop with a stop rule

**In simple words.** An agent repeats a cycle until it is done. A **guardrail** is a rule that stops the cycle when something goes wrong, such as a limit on the number of rounds.

**A tiny example.** An agent may try at most 5 rounds. Each round costs 1,000 tokens.

1. If the task is done in round 3, it costs 3,000 tokens.
2. If it never finishes, it stops at round 5, and the bill is 5,000 tokens.
3. Without the limit, a stuck agent would spend tokens without end.

In words: a stop rule turns an unbounded cost into a bounded one.

**Check yourself.**

<details>
<summary><strong>Q.</strong> What is the most a 4-round limit at 800 tokens per round can cost?</summary>

$4 \times 800 = 3{,}200$ tokens.

</details>

## Cosine similarity

**In simple words.** A text can be turned into a list of numbers (a **vector**) so that similar texts have vectors that point in similar directions. **Cosine similarity** measures this: 1 means the same direction, 0 means unrelated.

**A tiny example.** Take $a = [1, 0]$ and $b = [1, 1]$.

1. Dot product: $1 \times 1 + 0 \times 1 = 1$.
2. Lengths: $|a| = 1$ and $|b| = \sqrt{2} = 1.414$.
3. Cosine: $1 / (1 \times 1.414) = 0.707$.

$$
\cos(a, b) = \frac{a \cdot b}{|a|\,|b|}
$$

In words: multiply matching numbers and add, then divide by the two lengths so that long vectors do not win just by being long.

**Why session 5 needs it.** [Chapter 6](/docs/bits/conversational-ai/session-5/memory-types) finds the memories closest to a query with this measure.

**Check yourself.**

<details>
<summary><strong>Q.</strong> What is the cosine of $[1, 0]$ and $[0, 1]$?</summary>

The dot product is $0$, so the cosine is 0. The two vectors are at right angles.

</details>

## Scaling scores to 0 to 1

**In simple words.** Scores on different scales cannot be added fairly. **Min-max scaling** maps the smallest value to 0 and the largest to 1, and the rest in between.

**A tiny example.** Four importance scores are 1, 8, 2 and 7.

1. Smallest 1, largest 8, so the range is 7.
2. Each score becomes $(x - 1) / 7$: 0, 1, 0.143 and 0.857.

In words: subtract the minimum, divide by the range. After scaling, a 0.2 in one score means the same as a 0.2 in another, so a weighted sum is meaningful.

**Why session 5 needs it.** [Chapter 6](/docs/bits/conversational-ai/session-5/memory-types) scales recency, importance and relevance before adding them.

**Check yourself.**

<details>
<summary><strong>Q.</strong> Scores 2, 5 and 10 are scaled to 0 to 1. What does 5 become?</summary>

$(5 - 2) / (10 - 2) = 0.375$.

</details>

## Personal data and deletion

**In simple words.** **Personal data** is anything that identifies or describes a person: a name, an email address, a habit. A memory that stores it must be allowed by the person, kept only as long as needed and deletable on request.

**A tiny example.**

- A store keeps rows for two users with a 30-day limit.
- A row written on day 0 is readable on day 29 and gone on day 31.
- If the user asks for deletion on day 3, the row goes at once.

In words: the limit is a maximum, and the user's request comes first.

**Why session 5 needs it.** [Chapter 7](/docs/bits/conversational-ai/session-5/context-engineering) lists five duties for any agent that stores such records.

**Check yourself.**

<details>
<summary><strong>Q.</strong> A row is 45 days old and the limit is 30. Should it still be readable?</summary>

No. It is past the limit and should have been deleted.

</details>

## Quick self-test

<details>
<summary><strong>Q1.</strong> Why does halving the bytes per weight halve a model's memory?</summary>

Memory is parameters times bytes per parameter, and the parameter count does not change.

</details>

<details>
<summary><strong>Q2.</strong> Text goes from 500 tokens to 1,500. By how much do the attention pairs grow?</summary>

The text is 3 times longer, so the pairs grow $3 \times 3 = 9$ times.

</details>

<details>
<summary><strong>Q3.</strong> Why is the output price usually higher than the input price?</summary>

In the invented list it is 5 times higher. Output tokens are produced one at a time, so they cost more to make than input tokens that are read in one pass.

</details>

<details>
<summary><strong>Q4.</strong> Why check a model's JSON reply against a schema before using it?</summary>

A missing field or a wrong type would break the program that uses the reply, and the check catches it early.

</details>

<details>
<summary><strong>Q5.</strong> Why scale scores to 0 to 1 before adding them with weights?</summary>

Without scaling, a score that runs from 1 to 10 would drown a score that runs from 0.94 to 0.98, whatever the weights say.

</details>

## Start here

Begin with [Efficient models and model tiering](/docs/bits/conversational-ai/session-5/efficient-models). The chapters then run in order: [Quantisation and KV cache](/docs/bits/conversational-ai/session-5/quantization-and-kv-cache), [Token economics](/docs/bits/conversational-ai/session-5/token-economics), [Function calling](/docs/bits/conversational-ai/session-5/function-calling), [ReAct and production agents](/docs/bits/conversational-ai/session-5/react-agents), [Memory types and stores](/docs/bits/conversational-ai/session-5/memory-types) and [Context engineering and privacy](/docs/bits/conversational-ai/session-5/context-engineering).
