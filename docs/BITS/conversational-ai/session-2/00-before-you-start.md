---
id: bits-conv-s2-prereqs
title: "Before you start: tokens, transformers and prompting basics"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/conversational-ai/session-2/before-you-start
description: "Plain-language background on text as numbers, lookup tables, token costs, dot products, probabilities, sampling and learning by error, plus a refresher of session 1, ahead of session 2."
tags: [bits, prerequisites]
---

**In one line.** This page explains, in simple words, the maths and ideas that session 2 relies on, so tokens, attention and sampling feel familiar before you meet them.

:::tip Before you start
Reading time: about 25 minutes. Session 1 should be done.

After this page you can:
- say how text becomes numbers, read an embedding table and price a call per million tokens;
- multiply a vector by a matrix and take a dot product by hand;
- turn scores into probabilities and say what temperature and top_p change;
- explain training as a loop of guess, measure the error and nudge.
:::

:::note Added for this site
The background here is added to support the session. It is not class material.
:::

## What the session builds on

```mermaid
flowchart LR
  S1["Session 1<br/>stateless calls,<br/>tool calls"] --> TK["Tokenization and<br/>context windows<br/>chapter 1"]
  TX["Text as numbers"] --> TK
  LT["Lists of numbers<br/>and lookup tables"] --> TK
  CP["Cost per million tokens"] --> TK
  TK --> T["Transformer architecture<br/>chapter 2"]
  D["Dot product"] --> T
  M["Matrix times vector"] --> T
  SM["Softmax"] --> T
  SM --> G["Generation and limits<br/>chapter 3"]
  L["Learning by error"] --> G
  P["Sampling and cumulative<br/>probability"] --> G
  G --> PR["Prompting techniques<br/>chapter 4"]
```

| Prerequisite | One line | Where it is taught |
| --- | --- | --- |
| Session 1 refresher | Statelessness and tool calls | [Building blocks](/docs/bits/conversational-ai/session-1/building-blocks-and-llm-limits) |
| Text as numbers | Computers store every character as a number | General background |
| Lists and lookup tables | A vector is a list of numbers; a table holds one row per item | General background |
| Cost per million tokens | A bill is a count times a price | General background |
| Dot product | Multiply pairs, add up: a similarity score | General background |
| Matrix times vector | Each output is a dot product of one row with the input | General background |
| Softmax | Turns any scores into probabilities that sum to 1 | General background |
| Sampling and top_p | Draw at random by weight; keep the top slice | General background |
| Learning by error | Nudge a number so the error shrinks | General background |

### What session 1 gave you

**In simple words.** The model is stateless, so the application resends the history on every call, and a tool call is a request for an outside function to run. This session starts from the next step: how text becomes tokens (chunks of text), each with an ID, and how each ID is swapped for a row of numbers called an embedding.

**A tiny example.** "I love cats" might become the IDs 5, 9, 2. Each ID picks one row of the embedding table, so the model receives three lists of numbers.

**Why this session needs it.** [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows) builds those tokens and embeddings, and [Transformer architecture](/docs/bits/conversational-ai/session-2/transformer-architecture) starts from them; [Building blocks](/docs/bits/conversational-ai/session-1/building-blocks-and-llm-limits) explains why statelessness matters for chat.

**Check yourself.**

<details>
<summary><strong>Q.</strong> Why must a chat app resend earlier turns?</summary>

The model is stateless and remembers nothing between calls.

</details>

### Text as numbers

**In simple words.** A computer cannot store a letter, only a number. So every character has an agreed code number, like a locker number for each letter. A model goes one step further and gives numbers to whole chunks of text.

**A tiny example.** The word `hug` has three characters. In the standard character table (Unicode, a worldwide list of character codes) they are 104, 117 and 103. A tokenizer, which chops text into chunks, might instead give `hug` the single ID 7. Either way the model only ever sees numbers.

```python
print([ord(c) for c in "hug"])
```

This prints `[104, 117, 103]`.

**Why this session needs it.** [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows) builds a vocabulary and token IDs from this idea.

**Check yourself.**

<details>
<summary><strong>Q.</strong> What does the model receive when you type "hug"?</summary>

A list of numbers (token IDs), never the letters themselves.

</details>

### Lists of numbers and lookup tables

**In simple words.** A vector is just a list of numbers, like the coordinates (3, 4) of a spot on a map. A table (a matrix) stacks several such lists, one per row, like a hotel board with one row per room. To look something up, you jump to its row number.

**A tiny example.** A table of three tokens, each described by two numbers:

| Row | Numbers |
| --- | --- |
| 0 | 0.1, 0.9 |
| 1 | 0.4, 0.2 |
| 2 | 0.7, 0.5 |

Looking up row 1 gives the list `[0.4, 0.2]`. That is all an embedding lookup does: token ID in, one row of numbers out.

**Why this session needs it.** The "static embedding" section of [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows) uses exactly this table.

**Check yourself.**

<details>
<summary><strong>Q.</strong> Using the table above, what do you get for token ID 2?</summary>

The row `[0.7, 0.5]`.

</details>

### Cost per million tokens

**In simple words.** A bill is a count multiplied by a price, like a taxi fare: distance times rate. Language models count tokens (chunks of text) and quote a price for every million of them. Tokens you send and tokens the model writes are priced separately.

**A tiny example.** Use the course prices of \$2.50 per 1M input tokens and \$10 per 1M output tokens. A call with 2,000 input and 500 output tokens costs:

- input: $2\,000 / 1\,000\,000 \times 2.50 = \char36 0.005$
- output: $500 / 1\,000\,000 \times 10 = \char36 0.005$
- total: \$0.01

In words: divide the count by a million, then multiply by the price.

**Why this session needs it.** The token economics example in [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows) uses this arithmetic.

**Check yourself.**

<details>
<summary><strong>Q.</strong> What do 4,000 input tokens cost at \$2.50 per 1M?</summary>

$4\,000 / 1\,000\,000 \times 2.50 = \char36 0.01$.

</details>

### Dot product

**In simple words.** A dot product measures how well two lists of numbers point the same way. Multiply the numbers in matching positions, then add the results. A big result means a good match, like two shoppers who like the same items.

**A tiny example.** Let the query be $[1, 2]$. Compare it with two keys:

- key $[3, 1]$: $1 \times 3 + 2 \times 1 = 5$
- key $[0, 1]$: $1 \times 0 + 2 \times 1 = 2$

The first key matches the query better (5 against 2). In words: multiply in pairs and add.

**Why this session needs it.** Attention scores in [Transformer architecture](/docs/bits/conversational-ai/session-2/transformer-architecture) are dot products between a query and keys.

**Check yourself.**

<details>
<summary><strong>Q.</strong> What is the dot product of $[2, 0]$ and $[5, 7]$?</summary>

$2 \times 5 + 0 \times 7 = 10$.

</details>

### Matrix times vector

**In simple words.** A matrix is a grid of numbers. Multiplying it by a vector (a list) produces a new list: each new number is the dot product of one grid row with the list. It is a recipe card that remixes the inputs into new ones.

**A tiny example.** Take the grid with rows $[1, 0]$ and $[2, 1]$ and the list $[3, 4]$:

- row 1: $1 \times 3 + 0 \times 4 = 3$
- row 2: $2 \times 3 + 1 \times 4 = 10$

The result is $[3, 10]$.

**Why this session needs it.** The query, key and value vectors of a token, and the split into heads, come from matrices applied to the embedding; see [Transformer architecture](/docs/bits/conversational-ai/session-2/transformer-architecture).

**Check yourself.**

<details>
<summary><strong>Q.</strong> Multiply rows $[1, 1]$ and $[0, 2]$ by the list $[3, 4]$.</summary>

$[7, 8]$: $3 + 4 = 7$ and $0 + 8 = 8$.

</details>

### Probability and softmax

**In simple words.** A probability says how likely something is, between 0 and 1, and all the options together make 1 (like slices of one pie). Softmax is a recipe that turns any list of scores into such slices. Raise $e$ (about 2.718) to each score, then divide each result by the total.

**A tiny example.** Scores $[2, 1, 0]$ give $e$ to the powers 7.389, 2.718 and 1. Their total is 11.107, so the probabilities are 0.665, 0.245 and 0.090. They sum to 1. In words: a higher score takes a bigger slice, but no option drops to zero.

**Why this session needs it.** [How an LLM generates, how it is built, and where it fails](/docs/bits/conversational-ai/session-2/generation-training-and-limits) picks the next token from such probabilities, and attention weights in chapter 1 use the same recipe.

**Check yourself.**

<details>
<summary><strong>Q.</strong> Can softmax output the values 0.7, 0.5 and 0.3?</summary>

No. They sum to 1.5, and probabilities must sum to 1.

</details>

### Temperature and sampling

**In simple words.** Sampling means drawing at random, weighted by probability, like a raffle where likelier tokens hold more tickets. Greedy decoding always takes the biggest slice. Temperature changes the slices before the draw: divide every score by the temperature, then apply softmax.

**A tiny example.** Take the same scores $[2, 1, 0]$. At temperature 1 the probabilities are 0.665, 0.245, 0.090. At temperature 0.5 the scores become $[4, 2, 0]$ and the probabilities 0.867, 0.117, 0.016. A low temperature sharpens the choice; a high one flattens it.

**Why this session needs it.** The sampling section of [How an LLM generates](/docs/bits/conversational-ai/session-2/generation-training-and-limits) and the transformer visualiser in [Transformer architecture](/docs/bits/conversational-ai/session-2/transformer-architecture) rest on this. Session 3 builds the full temperature and top_p discussion on it; see [Response control and structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs).

**Check yourself.**

<details>
<summary><strong>Q.</strong> Does a lower temperature make the top token more or less likely?</summary>

More likely, as the example shows (0.665 rises to 0.867).

</details>

### Cumulative probability and top_p

**In simple words.** Cumulative means a running total. Top_p sorts the options from most to least likely, keeps adding until the total reaches p, then throws away the rest. It is like ordering from the most popular dishes until they cover most of the diners.

**A tiny example.** Probabilities 0.50, 0.30, 0.10, 0.07, 0.03 and $p = 0.75$. The running total goes 0.50, then 0.80, which passes 0.75, so only the first two stay. Rescale them to sum to 1: $0.50 / 0.80 = 0.625$ and $0.30 / 0.80 = 0.375$.

**Why this session needs it.** The sampling section of [How an LLM generates](/docs/bits/conversational-ai/session-2/generation-training-and-limits) and the visualiser in [Transformer architecture](/docs/bits/conversational-ai/session-2/transformer-architecture) both show top_p. Session 3 compares it with temperature in [Response control and structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs).

**Check yourself.**

<details>
<summary><strong>Q.</strong> With $p = 0.5$ in the same example, how many options stay?</summary>

One, because 0.50 already reaches 0.5.

</details>

### Learning by error

**In simple words.** Training is a loop: guess, measure how wrong the guess is, nudge each parameter in the direction that shrinks the error, repeat. The error measure is the loss. The slope that says which way to nudge and by how much is the gradient, found with a derivative (a rate of change).

**A tiny example.** Model: $\text{prediction} = w \times x$, with $w = 2$, $x = 3$ and target 9. The prediction is 6, the error is -3 and the loss (squared error) is 9. The gradient of the loss with respect to $w$ is $2 \times (6 - 9) \times 3 = -18$. With a step size of 0.05, $w$ becomes $2 - 0.05 \times (-18) = 2.9$. The new prediction is 8.7 and the loss falls to 0.09.

**Why this session needs it.** [How an LLM generates, how it is built, and where it fails](/docs/bits/conversational-ai/session-2/generation-training-and-limits) describes pretraining as updating parameters.

**Check yourself.**

<details>
<summary><strong>Q.</strong> In the example, why did $w$ go up?</summary>

The prediction was too low, so the gradient was negative, and subtracting a negative step raises $w$.

</details>

## Words you will meet in this session

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Token, vocabulary | The unit the model reads; the set of all units it knows | `ug`, `hug` |
| Context window | The tokens the model can see at once | 128K, 200K, 1M |
| Self attention | Each token looks at the others in its own sequence | "bank" looks at "river" |
| Query, key, value | What I look for, what I offer, what I hand over | The query of "bank" matches the key of "river" |
| Multi-head attention | Several attention heads in parallel | 4 heads of width 16 for a vector of 64 |
| Causal mask | Hides future tokens | When "I" is processed, "love" is blocked |
| Autoregressive | One token at a time, feeding its output back in | "I", then "love", then "cats" |
| Greedy decoding | Always take the most probable token | Always "from" |
| Foundation model | Pretrained only; completes text | Does not follow orders |
| Prompt | The input text that steers the model | "The sky is" |
| Persona | The role the model is told to play | "You are a financial analyst" |

## Quick self-test

<details>
<summary><strong>Q1.</strong> What is the vector for row 0 of the lookup table above?</summary>

`[0.1, 0.9]`.

</details>

<details>
<summary><strong>Q2.</strong> What would 500 output tokens cost at \$10 per 1M?</summary>

\$0.005.

</details>

<details>
<summary><strong>Q3.</strong> Dot product of $[1, 3]$ and $[2, 2]$?</summary>

$1 \times 2 + 3 \times 2 = 8$.

</details>

<details>
<summary><strong>Q4.</strong> Do softmax outputs always sum to 1?</summary>

Yes, that is the point of dividing by the total.

</details>

<details>
<summary><strong>Q5.</strong> What does top_p = 0.75 keep for probabilities 0.5, 0.3, 0.2?</summary>

The first two (running total 0.8 passes 0.75).

</details>

<details>
<summary><strong>Q6.</strong> What does greedy decoding do?</summary>

Always picks the highest-probability token.

</details>

<details>
<summary><strong>Q7.</strong> What is a loss?</summary>

A number measuring how wrong the prediction is; training tries to shrink it.

</details>

<details>
<summary><strong>Q8.</strong> Why is a causal mask needed when generating?</summary>

While generating, the future tokens do not exist yet, so each token may use only earlier ones.

</details>

## Start here

- First chapter: [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows).
- Revision sheet for the whole session: [Session 2 cheatsheet](/docs/bits/conversational-ai/session-2/cheatsheet).
