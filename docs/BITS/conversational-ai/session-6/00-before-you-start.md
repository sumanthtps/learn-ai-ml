---
id: bits-conv-s6-prereqs
title: "Before you start: vectors, averages, logs, counting and ranks for retrieval"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/conversational-ai/session-6/before-you-start
description: "Plain-language background on cosine and dot product, mean and max over vectors, exponentials and logs, centroids, scan cost, bytes per vector, word counts, diminishing returns, reciprocal ranks and recall, ahead of session 6."
tags: [bits, prerequisites]
---

**In one line.** This page explains, in simple words, the small ideas that the chapters of session 6 take for granted, each with a tiny worked example you can check with a pencil.

:::tip Before you start
Reading time: about 30 minutes. Sessions 1 to 5 should be done, in particular what an embedding is ([Embeddings](/docs/bits/llm-for-gen-ai/session-1/embeddings)).

After this page you can:
- compute a cosine, a dot product and a mean and max over vectors;
- turn scores into probabilities with exponentials, and read a log;
- find the nearest of a few centroids and count the cost of scanning every vector;
- compute a word-count score, a diminishing-returns score and a reciprocal rank;
- compute recall for a list of results;
- scale a list of scores to 0 to 1, and say how long a personal record may be kept.
:::

:::note Added for this site
The background here is added to support the session. It is not class material. Every number is plain arithmetic, checked with a short script on 5 December 2026.
:::

## What the session builds on

```mermaid
flowchart LR
  V["Vectors, cosine, dot product"] --> C3["Chapter 3<br/>encoders and embeddings"]
  M["Mean and max over vectors"] --> C3
  X["Exponentials and logs"] --> C3
  D["Centroids and distance"] --> C4["Chapter 4<br/>vector search"]
  S["Cost of a scan, bytes per vector"] --> C4
  R["Recall"] --> C4
  W["Word counts and logs"] --> C5["Chapter 5<br/>BM25 and hybrid search"]
  H["Diminishing returns"] --> C5
  K["Reciprocal ranks"] --> C5
  N["Scaling to 0 to 1"] --> C1["Chapter 1<br/>memory types"]
  PD["Personal data and deletion"] --> C2["Chapter 2<br/>context engineering and privacy"]
  C5 --> C6["Chapter 6<br/>vector databases"]
  C4 --> C6
```

| Prerequisite | One line | Used in |
| --- | --- | --- |
| Cosine and dot product | Two ways to compare two lists of numbers | [Chapter 3](/docs/bits/conversational-ai/session-6/encoders-embeddings) |
| Mean and max over vectors | Squeeze many vectors into one | [Chapter 3](/docs/bits/conversational-ai/session-6/encoders-embeddings) |
| Exponentials and logs | Turn scores into shares, and shares into a loss | [Chapter 3](/docs/bits/conversational-ai/session-6/encoders-embeddings) |
| Centroid and nearest centroid | The middle of a group, and the closest middle | [Chapter 4](/docs/bits/conversational-ai/session-6/vector-search) |
| Cost of a scan and bytes per vector | How many multiplications, how many bytes | [Chapter 4](/docs/bits/conversational-ai/session-6/vector-search) |
| Recall | The share of true answers found | [Chapter 4](/docs/bits/conversational-ai/session-6/vector-search) |
| Word counts and the log of a ratio | Rare words carry more information | [Chapter 5](/docs/bits/conversational-ai/session-6/bm25-hybrid) |
| Diminishing returns | Each repeat adds less | [Chapter 5](/docs/bits/conversational-ai/session-6/bm25-hybrid) |
| Reciprocal ranks | Score by position, not by raw score | [Chapter 5](/docs/bits/conversational-ai/session-6/bm25-hybrid) |
| Scaling to 0 to 1 | Put different scores on one scale before adding | [Chapter 1](/docs/bits/conversational-ai/session-6/memory-types) |
| Personal data and deletion | Records about a person need rules | [Chapter 2](/docs/bits/conversational-ai/session-6/context-engineering) |

## Cosine and dot product

**In simple words.**
- A **vector** is a list of numbers.
- The **dot product** multiplies matching numbers and adds them.
- **Cosine similarity** divides the dot product by both lengths, so only direction counts. 1 means the same direction, 0 unrelated.

**A tiny example.** Take $a = [1, 0]$ and $b = [1, 1]$.

1. Dot product: $1 \times 1 + 0 \times 1 = 1$.
2. Lengths: $|a| = 1$ and $|b| = \sqrt{2} = 1.414$.
3. Cosine: $1 / 1.414 = 0.7071$.

$$
\cos(a, b) = \frac{a \cdot b}{|a|\,|b|}
$$

In words: multiply and add, then divide by the two lengths so that a long vector does not win by length alone. If both vectors have length 1, the dot product already is the cosine.

**Why session 6 needs it.** [Chapter 3](/docs/bits/conversational-ai/session-6/encoders-embeddings) compares sentence vectors this way.

**Check yourself.**

<details>
<summary><strong>Q.</strong> What is the cosine of $[2, 0]$ and $[5, 0]$?</summary>

- Dot product: $2 \times 5 = 10$.
- Lengths: 2 and 5, which multiply to 10.
- Cosine: $10 / 10 = 1$. Same direction, whatever the length.

</details>

## Mean and max over vectors

**In simple words.**
- To squeeze several vectors into one, work column by column.
- The **mean** adds the column and divides by how many.
- The **max** keeps the biggest number in the column.

**A tiny example.** Two vectors, $[1, 2]$ and $[3, 0]$.

1. First column: mean $(1 + 3)/2 = 2$, max 3.
2. Second column: mean $(2 + 0)/2 = 1$, max 2.
3. Mean vector $[2, 1]$, max vector $[3, 2]$.

In words: the mean blends all the vectors, and the max keeps the strongest signal in each column.

**Why session 6 needs it.** Pooling in [chapter 3](/docs/bits/conversational-ai/session-6/encoders-embeddings) is exactly this.

**Check yourself.**

<details>
<summary><strong>Q.</strong> What are the mean and max of $[0.2, 0.4]$ and $[0.6, 0.0]$?</summary>

- Mean: $[0.4, 0.2]$.
- Max: $[0.6, 0.4]$.

</details>

## Exponentials and logs

**In simple words.**
- $e^x$ turns any number into a positive one, and it grows fast.
- Dividing each $e^x$ by the sum gives shares that add up to 1.
- $\ln$ (the natural log) undoes $e^x$. A share near 1 has a log near 0.

**A tiny example.** Three scores: 2, 1 and 0.

1. Exponentials: $e^2 = 7.389$, $e^1 = 2.718$, $e^0 = 1$.
2. Their sum is 11.107.
3. Shares: 0.665, 0.245 and 0.090.
4. The loss for the first score is $-\ln 0.665 = 0.408$.

In words: the biggest score gets the biggest share, and a loss is small when the right answer already has most of the share.

**Why session 6 needs it.** The contrastive loss in [chapter 3](/docs/bits/conversational-ai/session-6/encoders-embeddings) is this calculation.

**Check yourself.**

<details>
<summary><strong>Q.</strong> What share does a score of 0 get among scores 0 and 0?</summary>

- Each exponential is 1, and the sum is 2.
- The share is $1/2 = 0.5$.

</details>

## Centroids and the nearest centroid

**In simple words.**
- A **centroid** is the mean of a group of points, the middle of the group.
- To find which group a point belongs to, measure the straight-line distance to each centroid and pick the smallest.

**A tiny example.** Group 1 has the points $(1, 1)$ and $(2, 1)$. Group 2 has the single point $(8, 8)$.

1. Centroid of group 1: $(1.5, 1.0)$. Centroid of group 2: $(8, 8)$.
2. A query at $(2, 2)$ is $\sqrt{0.5^2 + 1^2} = 1.118$ from the first centroid.
3. It is $\sqrt{6^2 + 6^2} = 8.485$ from the second.
4. The nearest centroid is group 1, so only group 1 needs a careful look.

In words: compare the query with a few centroids first, then search only the winning group. [Chapter 4](/docs/bits/conversational-ai/session-6/vector-search) uses this to skip most vectors.

**Check yourself.**

<details>
<summary><strong>Q.</strong> What is the centroid of $(0, 0)$, $(4, 0)$ and $(2, 6)$?</summary>

- First coordinate: $(0 + 4 + 2)/3 = 2$.
- Second coordinate: $(0 + 0 + 6)/3 = 2$.
- The centroid is $(2, 2)$.

</details>

## The cost of a scan, and bytes per vector

**In simple words.**
- Comparing a query with one stored vector of $d$ numbers costs about $d$ multiply-adds.
- Comparing it with $n$ vectors costs $n \times d$.
- A float32 number takes 4 bytes.

**A tiny example.** A store holds 10 million vectors of 768 numbers.

1. One query costs $10{,}000{,}000 \times 768 = 7{,}680{,}000{,}000$ multiply-adds.
2. A core doing $10^9$ per second needs 7.68 seconds.
3. One 128-number float32 vector takes $128 \times 4 = 512$ bytes.
4. If it were stored as 4 one-byte codes, it would take 4 bytes, $512 / 4 = 128$ times less.

In words: the cost grows in step with the count and the length, and storage grows with the bytes per number.

**Check yourself.**

<details>
<summary><strong>Q.</strong> How many multiply-adds does a scan of 1 million vectors of 384 numbers cost?</summary>

$1{,}000{,}000 \times 384 = 384{,}000{,}000$.

</details>

## Recall

**In simple words.** **Recall** is the share of the true answers that a search returned.

**A tiny example.** The true 10 nearest vectors are known. A fast search returns 8 of them.

1. Recall is $8 / 10 = 0.8$.
2. The two missed ones are the price of the speed.

In words: recall says how much a shortcut lost. A recall of 1 means nothing was lost.

**Check yourself.**

<details>
<summary><strong>Q.</strong> A search returns 9 of the true 10 nearest vectors, plus one wrong vector. What is the recall?</summary>

- 9 of the 10 true ones were found.
- Recall is 0.9.

</details>

## Word counts and the log of a ratio

**In simple words.**
- **Term frequency** is how often a word appears in one document.
- **Document frequency** is how many documents contain the word.
- A word found in few documents says more about a document than one found everywhere.

**A tiny example.** There are 1,000 documents.

1. A word in 10 of them: $\ln(1000/10) = \ln 100 = 4.605$.
2. A word in 500 of them: $\ln(1000/500) = 0.693$.
3. A word in all 1,000: $\ln 1 = 0$.

In words: the rarer the word, the bigger the number, and a word in every document counts for nothing.

**Why session 6 needs it.** [Chapter 5](/docs/bits/conversational-ai/session-6/bm25-hybrid) scores documents with this idea.

**Check yourself.**

<details>
<summary><strong>Q.</strong> With 100 documents, which word is rarer, one in 5 documents or one in 50?</summary>

- $\ln(100/5) = 3.0$ and $\ln(100/50) = 0.69$.
- The word in 5 documents is rarer and scores higher.

</details>

## Diminishing returns

**In simple words.** Each repeat of a word should add less than the one before. A score that flattens out is said to **saturate**.

**A tiny example.** Use the score $f \times 2.2 / (f + 1.2)$ for a word that appears $f$ times.

1. $f = 1$ gives $2.2 / 2.2 = 1.000$.
2. $f = 2$ gives $4.4 / 3.2 = 1.375$.
3. $f = 10$ gives $22 / 11.2 = 1.964$.
4. As $f$ grows the score approaches 2.2 and never passes it.

In words: ten repeats are worth less than twice as much as two. [Chapter 5](/docs/bits/conversational-ai/session-6/bm25-hybrid) calls this the saturation of BM25.

**Check yourself.**

<details>
<summary><strong>Q.</strong> Going from 1 to 2 repeats added 0.375. Does going from 2 to 3 add more or less?</summary>

- $f = 3$ gives $6.6 / 4.2 = 1.571$.
- The gain is $1.571 - 1.375 = 0.196$, which is less.

</details>

## Reciprocal ranks

**In simple words.** A **rank** is a position in a list: 1 is first. Scoring by $1/(k + \text{rank})$ rewards a high position and ignores the raw score.

**A tiny example.** Let $k = 60$.

1. Rank 1 scores $1/61 = 0.016393$.
2. Rank 2 scores $1/62 = 0.016129$.
3. A document at rank 1 in one list and rank 2 in another scores $0.016393 + 0.016129 = 0.032522$.

In words: a document ranked high in several lists beats one ranked first in a single list. This is how [chapter 5](/docs/bits/conversational-ai/session-6/bm25-hybrid) merges two lists.

**Check yourself.**

<details>
<summary><strong>Q.</strong> With $k = 60$, what does rank 3 score?</summary>

$1/63 = 0.015873$.

</details>

## Scaling scores to 0 to 1

**In simple words.** Scores on different scales cannot be added fairly. **Min-max scaling** maps the smallest value to 0 and the largest to 1, and the rest in between.

**A tiny example.** Four importance scores are 1, 8, 2 and 7.

1. Smallest 1, largest 8, so the range is 7.
2. Each score becomes $(x - 1) / 7$: 0, 1, 0.143 and 0.857.

In words: subtract the minimum, divide by the range. After scaling, a 0.2 in one score means the same as a 0.2 in another, so a weighted sum is meaningful.

**Why session 6 needs it.** [Chapter 1](/docs/bits/conversational-ai/session-6/memory-types) scales recency, importance and relevance before adding them.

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

**Why session 6 needs it.** [Chapter 2](/docs/bits/conversational-ai/session-6/context-engineering) lists five duties for any agent that stores such records.

**Check yourself.**

<details>
<summary><strong>Q.</strong> A row is 45 days old and the limit is 30. Should it still be readable?</summary>

No. It is past the limit and should have been deleted.

</details>

## Where to go next

- Start with [Encoder models and embeddings](/docs/bits/conversational-ai/session-6/encoders-embeddings).
