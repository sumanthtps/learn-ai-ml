---
id: bits-llm-s5-attention-numerics
title: "Attention: numerical examples"
sidebar_label: "6 · Attention worked examples"
sidebar_position: 6
slug: /bits/llm-for-gen-ai/session-5/attention-numerical-examples
description: "Self-attention and multi-head attention traced by hand on tiny matrices (Cats eat fish with 2-dimensional vectors, then two tokens with 4 dimensions and 2 heads), with every number reproduced in Python."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';

:::note Source and status

- This chapter follows the attention numerical-examples slides (deck 4 of the course). The lecturer uploaded them for the revision session.
- They have not been discussed in a recording, so there is no spoken commentary to follow. Every step below comes from the slides alone.
- The slide pictures are reused as figures. All numbers were recomputed in Python (numpy 2.5.5, run 28 Nov 2026) and compared with the slide values.
- Beyond the slides: the "In words" lines, the rounding and correction notes, the scaling and causal-mask experiments, the practice questions and the Go deeper list. Each is marked.
- Not verified: no live model was run. The numbers are toy matrices chosen so the arithmetic is easy to follow.

:::

**In one line.** Attention is four small matrix steps (make Q, K, V; score; softmax; blend the values), and these two worked examples let you check every one of them with a pencil.

:::tip Before you start

- Matrix shapes and the dot product: [Before you start](/docs/bits/llm-for-gen-ai/session-5/before-you-start).
- What query, key and value mean: [Attention and multi-head review](/docs/bits/llm-for-gen-ai/session-4/attention-and-multi-head-review).
- Softmax and the language-model head: [LM head and context length](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length).

Reading time: about 35 minutes. After this chapter you can:

- compute Q, K, V, the scores, the attention matrix and the output of self-attention for a 3-token sentence by hand;
- split a projected matrix across heads, run each head, concatenate and apply the output projection;
- say which numbers on a page come from exact arithmetic and which from rounding.

:::

## In 30 seconds

- Picture three people at a table: "Cats", "eat", "fish". Each one asks a question and holds up a label.
- Each person scores how well their question matches every label, turns the scores into shares that add to 100 per cent, and then takes that mix of everyone's content.
- After one round, "eat" is no longer just "eat". It carries 25 per cent of "Cats", 25 per cent of itself and 50 per cent of "fish".
- Multi-head attention runs several such rounds at once with different questions, then pastes the answers side by side and mixes them with one more matrix.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| $N$ | Sequence length: how many tokens | 3 for Cats eat fish |
| $d_{model}$ | Width of each token vector | 2 here, 4096 in a real model |
| $d_k$ | Width of each query, key and value | 2 here, 128 in a real model |
| Scores | Query times key dot products, one per token pair | $QK^T$ is a 3 by 3 table |
| Attention matrix $A$ | Softmax of the scaled scores; each row adds to 1 | Row for "eat": 0.25, 0.25, 0.50 |
| Head | One independent attention run on a slice of Q, K, V | $h = 2$ heads of width 2 |
| Concatenate | Place the head outputs side by side | Two 2 by 2 pieces become 2 by 4 |
| $W_O$ | Final matrix that mixes the heads | A 4 by 4 matrix |

## Big picture

```mermaid
flowchart LR
  X["X<br/>token vectors"] --> P["Q = XWq<br/>K = XWk<br/>V = XWv"]
  P --> S["Scores<br/>QK^T"]
  S --> D["Divide by<br/>sqrt of d_k"]
  D --> M["Softmax<br/>per row"]
  M --> B["Blend V<br/>A times V"]
  B --> O["New token<br/>vectors"]
```

- The first example uses one head and walks every box above.
- The second example adds three steps: split the columns across heads, run the box chain per head, then concatenate and mix with $W_O$.

## The idea in plain words

- A token wants to update itself using the other tokens.
- Its query asks "who is useful to me?". Each token's key answers "this is what I am". The dot product measures the match.
- A softmax turns the matches into shares. The token then builds a weighted mix of the values.
- In words: the output of a token is a blend of every token's value, weighted by how well the token's query matches their keys.

## Worked example, step by step

The sentence is "Cats eat fish". The sizes are chosen so the arithmetic is transparent.

| Symbol | Meaning | Value here |
| --- | --- | --- |
| $N$ | Sequence length | 3 tokens (Cats, eat, fish) |
| $d_{model}$ | Embedding dimension | 2 |
| $d_k$ | Query, key and value dimension | 2 |

:::note Correction

- A real model does not use sizes this small. Typical large models use a model width in the thousands (4096 is a common figure) and a per-head width of 128, and they apply a causal mask so tokens only look backwards.
- Which sizes GPT-4 or Gemini use is not published, so treat 4096 and 128 as typical orders of magnitude, not as figures for those two systems.
- This example uses full bidirectional self-attention, so every word interacts with every other word. A causal-mask version is computed later in this chapter.

:::

### Step 1: start with token embeddings

- Each word becomes a 2-number vector, its initial embedding:
  - "Cats" is $[1, 0]$.
  - "eat" is $[0, 1]$.
  - "fish" is $[1, 1]$.
- Stacked together, the input matrix $X$ has shape $3 \times 2$:

$$
X = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}
$$

In words: one row per token, one column per embedding number.

<Infographic src="/img/bits-llm/s5-attn-3.png" alt="The Cats eat fish setup: N = 3, d_model = 2, d_k = 2, and the input matrix X with rows 1 0, 0 1 and 1 1." caption="Setup and Step 1. Read the three sizes first, then the matrix X." />

### Step 2: compute Q, K and V with learned weight matrices

- Pre-training teaches the model three weight matrices, $W_Q$, $W_K$ and $W_V$. Suppose it has learned these simple $2 \times 2$ matrices:

$$
W_Q = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix},\quad
W_K = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix},\quad
W_V = \begin{bmatrix} 2 & 0 \\ 0 & 3 \end{bmatrix}
$$

- Multiply $X$ by each weight matrix: $Q = XW_Q$, $K = XW_K$, $V = XW_V$.
- Queries: $W_Q$ is the identity, so $Q = X$.

$$
Q = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}
\quad \begin{matrix} \leftarrow \text{Cats} \\ \leftarrow \text{eat} \\ \leftarrow \text{fish} \end{matrix}
$$

- Keys: for "fish", $[1, 1]\,W_K = [1\cdot 1 + 1\cdot 0,\ 1\cdot 1 + 1\cdot 1] = [1, 2]$.

$$
K = \begin{bmatrix} 1 & 1 \\ 0 & 1 \\ 1 & 2 \end{bmatrix}
$$

- Values: $W_V$ doubles the first number and triples the second.

$$
V = \begin{bmatrix} 2 & 0 \\ 0 & 3 \\ 2 & 3 \end{bmatrix}
$$

In words: the same token vector is turned into three different vectors, a question, a label and a content.

<Infographic src="/img/bits-llm/s5-attn-4.png" alt="Step 2: the weight matrices Wq, Wk, Wv and the products Q, K and V, one row per token." caption="Check one row by hand: fish times Wk gives the key 1, 2." />

### Step 3: compute the raw attention scores, $QK^T$

- Every token's query takes a dot product with every token's key, to measure similarity. In matrix form that is $Q \times K^T$.

$$
QK^T = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}
\begin{bmatrix} 1 & 0 & 1 \\ 1 & 1 & 2 \end{bmatrix}
= \begin{bmatrix} 1 & 0 & 1 \\ 1 & 1 & 2 \\ 2 & 1 & 3 \end{bmatrix}
$$

- Look at row 2 ("eat", query $[0, 1]$):
  - Dot product with the Cats key $[1, 1]$: $(0 \times 1) + (1 \times 1) = 1$.
  - Dot product with the eat key $[0, 1]$: $(0 \times 0) + (1 \times 1) = 1$.
  - Dot product with the fish key $[1, 2]$: $(0 \times 1) + (1 \times 2) = 2$.

In words: row $i$, column $j$ of the table says how well token $i$'s question matches token $j$'s label.

### Step 4: scale by the square root of $d_k$

- Dot products can grow too large in high dimensions, which would make gradients vanish after the softmax.
- So every score is divided by $\sqrt{d_k}$. Here $d_k = 2$, so $\sqrt{2} \approx 1.414$.

$$
\frac{QK^T}{\sqrt{2}} = \begin{bmatrix} 0.71 & 0.00 & 0.71 \\ 0.71 & 0.71 & 1.41 \\ 1.41 & 0.71 & 2.12 \end{bmatrix}
$$

In words: shrink all the scores by the same factor so the softmax does not become a hard 0 or 1 choice. A test of this claim is in the code section below.

<Infographic src="/img/bits-llm/s5-attn-5.png" alt="Step 3 and Step 4: the score matrix QK transposed and the same matrix divided by the square root of 2." caption="Row 2 is worked out in full; the other rows follow the same pattern." />

### Step 5: apply softmax to get the attention matrix

- Softmax runs row by row, so that all weights in a row are positive and sum to 1.00:

$$
\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

- Row 1 (Cats): $[e^{0.71}, e^{0.00}, e^{0.71}] = [2.03, 1.00, 2.03]$. Divide by 5.06 to get $[0.40, 0.20, 0.40]$.
- Row 2 (eat): $[e^{0.71}, e^{0.71}, e^{1.41}] = [2.03, 2.03, 4.10]$. Divide by 8.16 to get $[0.25, 0.25, 0.50]$.
- Row 3 (fish): $[e^{1.41}, e^{0.71}, e^{2.12}] = [4.10, 2.03, 8.33]$. Divide by 14.46 to get $[0.28, 0.14, 0.58]$.

| Token | Pays attention to Cats | Pays attention to eat | Pays attention to fish | Row sum |
| --- | --- | --- | --- | --- |
| Cats | 0.40 | 0.20 | 0.40 | 1.00 |
| eat | 0.25 | 0.25 | 0.50 | 1.00 |
| fish | 0.28 | 0.14 | 0.58 | 1.00 |

- This is the self-attention matrix $A$.
- Notice that "eat" places 50 per cent of its attention on "fish", 25 per cent on "Cats" and 25 per cent on itself.

:::note Rounding

- The sums above (5.06, 8.16, 14.46) come from exponentials of already rounded scores, and the row 2 and row 3 sums differ slightly from exact arithmetic.
- The exact values are 4.11 and 8.34 for the larger exponentials and 8.17 and 14.48 for the sums. The weights agree to two decimals, so the attention matrix is the same.
- The code below prints both sets.

:::

<Infographic src="/img/bits-llm/s5-attn-6.png" alt="Step 5: softmax applied to each row, with the exponentials, the row sums and the attention matrix." caption="Follow one row from scores to exponentials to shares." />

### Step 6: compute the contextualised output (attention times V)

- Each word builds its new, context-aware vector by taking a weighted blend of the value vectors, using its row of attention weights:

$$
\text{Output} = A \times V
= \begin{bmatrix} 0.40 & 0.20 & 0.40 \\ 0.25 & 0.25 & 0.50 \\ 0.28 & 0.14 & 0.58 \end{bmatrix}
\begin{bmatrix} 2 & 0 \\ 0 & 3 \\ 2 & 3 \end{bmatrix}
$$

- The new vector for "eat" (row 2):

$$
\text{Output}_{eat} = 0.25 \cdot [2, 0] + 0.25 \cdot [0, 3] + 0.50 \cdot [2, 3]
= [0.50, 0.00] + [0.00, 0.75] + [1.00, 1.50] = [1.50, 2.25]
$$

- Repeating for all three rows gives the updated representations:

$$
\text{Output} = \begin{bmatrix} 1.60 & 1.80 \\ 1.50 & 2.25 \\ 1.72 & 2.16 \end{bmatrix}
\quad \begin{matrix} \leftarrow \text{Cats (now aware of eating fish)} \\ \leftarrow \text{eat (now aware of cats and fish)} \\ \leftarrow \text{fish (now aware of being eaten by cats)} \end{matrix}
$$

- Before self-attention, "eat" was represented purely by the generic vector $[0, 1]$.
- After one pass of self-attention it becomes $[1.50, 2.25]$, a blended representation infused with who is eating (Cats) and what is being eaten (fish).

In words: the new vector is a weighted average of value vectors, so a token with high attention on "fish" ends up looking like the value of "fish".

:::note Rounding

- These output numbers use the attention weights rounded to two decimals. With the exact weights the output is slightly different: "eat" is $[1.5035, 2.2552]$ and "fish" is $[1.7199, 2.1480]$.
- At two decimals that reads 2.26 and 2.15 where the table above shows 2.25 and 2.16. Both are correct to the precision of the inputs; the table follows the rounded weights so a reader can verify it by hand.

:::

<Infographic src="/img/bits-llm/s5-attn-7.png" alt="Step 6: the attention matrix times V, the full sum for eat, and the three output rows." caption="The sum for eat is the one to repeat on paper: 0.25 of Cats, 0.25 of eat, 0.50 of fish." />

## Multi-head attention

- Multi-head attention (MHA) runs multiple independent self-attention operations in parallel.
- Rather than forcing a single attention matrix to capture grammar, coreference and semantics all at once, MHA projects the embeddings into $h$ smaller subspaces, so each head can specialise in a different type of relationship.
- A crucial detail in modern Transformers: the raw word embeddings are not literally sliced into pieces. The full embeddings are projected through $W_Q$, $W_K$, $W_V$ first, and the resulting Q, K, V matrices are then split along their feature dimension.

| Symbol | Meaning | Value here |
| --- | --- | --- |
| $N$ | Sequence length | 2 tokens ("Red", "apple") |
| $d_{model}$ | Embedding dimension | 4 |
| $h$ | Number of heads | 2 |
| $d_k = d_{model}/h$ | Dimension per head | $4/2 = 2$ |

<Infographic src="/img/bits-llm/s5-attn-8.png" alt="Multi-head attention introduction: the idea of parallel heads and the setup N = 2, d_model = 4, h = 2, d_k = 2." caption="The setup: project first, split second." />

### Step 1: start with input embeddings

- Each word starts as a 4-dimensional vector, so $X$ has shape $2 \times 4$:
  - "Red" is $[1, 0, 2, 1]$.
  - "apple" is $[0, 1, 1, 3]$.

$$
X = \begin{bmatrix} 1 & 0 & 2 & 1 \\ 0 & 1 & 1 & 3 \end{bmatrix}
$$

### Step 2: project into full Q, K and V matrices

- In practice, frameworks multiply $X$ ($2 \times 4$) by three full learned weight matrices $W_Q$, $W_K$, $W_V$ (each $4 \times 4$) in a single matrix multiplication.
- Assume those multiplications produce the following $2 \times 4$ matrices. The vertical bar marks where the 4 columns will be split between Head 1 and Head 2.

$$
Q = \left[\begin{array}{cc|cc} 2 & 0 & 1 & 1 \\ 0 & 2 & 3 & 0 \end{array}\right],\quad
K = \left[\begin{array}{cc|cc} 1 & 2 & 2 & 0 \\ 2 & 1 & 0 & 2 \end{array}\right],\quad
V = \left[\begin{array}{cc|cc} 1 & 0 & 4 & 2 \\ 0 & 3 & 1 & 5 \end{array}\right]
$$

In words: the weight matrices are not shown in this example. Only their products are given, so the example starts from Q, K and V directly.

<Infographic src="/img/bits-llm/s5-attn-9.png" alt="Multi-head steps 1 and 2: the 2 by 4 input X and the projected Q, K and V with a bar between column 2 and column 3." caption="The bar in each matrix is where the heads will be cut." />

### Step 3: split Q, K and V across the 2 heads

- Reshape each $2 \times 4$ matrix into two $2 \times 2$ slices: columns 0 and 1 go to Head 1, columns 2 and 3 go to Head 2.
- Head 1 slices (each $2 \times 2$):

$$
Q_1 = \begin{bmatrix} 2 & 0 \\ 0 & 2 \end{bmatrix},\quad
K_1 = \begin{bmatrix} 1 & 2 \\ 2 & 1 \end{bmatrix},\quad
V_1 = \begin{bmatrix} 1 & 0 \\ 0 & 3 \end{bmatrix}
$$

- Head 2 slices (each $2 \times 2$):

$$
Q_2 = \begin{bmatrix} 1 & 1 \\ 3 & 0 \end{bmatrix},\quad
K_2 = \begin{bmatrix} 2 & 0 \\ 0 & 2 \end{bmatrix},\quad
V_2 = \begin{bmatrix} 4 & 2 \\ 1 & 5 \end{bmatrix}
$$

In words: a head sees only its own two columns of each matrix, and no head sees the other's columns.

<Infographic src="/img/bits-llm/s5-attn-10.png" alt="Multi-head step 3: the six 2 by 2 slices Q1, K1, V1 for Head 1 and Q2, K2, V2 for Head 2." caption="Left two columns go to Head 1, right two columns to Head 2." />

### Step 4: run scaled dot-product attention independently in each head

- Each head computes

$$
\text{softmax}\!\left(\frac{Q_i K_i^T}{\sqrt{d_k}}\right) V_i
$$

on its own $2 \times 2$ slices, with $\sqrt{d_k} = \sqrt{2} \approx 1.414$.

**Head 1 computation** (an example label: it captures a modifier-noun link).

1. Scores:

$$
Q_1 K_1^T = \begin{bmatrix} 2 & 0 \\ 0 & 2 \end{bmatrix}\begin{bmatrix} 1 & 2 \\ 2 & 1 \end{bmatrix} = \begin{bmatrix} 2 & 4 \\ 4 & 2 \end{bmatrix}
$$

2. Scale by $\sqrt{2}$ and softmax:

$$
\frac{1}{1.414}\begin{bmatrix} 2 & 4 \\ 4 & 2 \end{bmatrix} = \begin{bmatrix} 1.41 & 2.83 \\ 2.83 & 1.41 \end{bmatrix}
\xrightarrow{\text{softmax}} A_1 = \begin{bmatrix} 0.20 & 0.80 \\ 0.80 & 0.20 \end{bmatrix}
$$

3. Multiply by $V_1$:

$$
\text{Head}_1 = A_1 V_1 = \begin{bmatrix} 0.20 & 0.80 \\ 0.80 & 0.20 \end{bmatrix}\begin{bmatrix} 1 & 0 \\ 0 & 3 \end{bmatrix} = \begin{bmatrix} 0.20 & 2.40 \\ 0.80 & 0.60 \end{bmatrix}
$$

<Infographic src="/img/bits-llm/s5-attn-11.png" alt="Multi-head step 4, Head 1: scores, scaled scores with softmax giving A1, and the head output." caption="Head 1 puts 0.80 of each token's attention on the other token." />

**Head 2 computation** (an example label: it captures self-identity).

1. Scores:

$$
Q_2 K_2^T = \begin{bmatrix} 1 & 1 \\ 3 & 0 \end{bmatrix}\begin{bmatrix} 2 & 0 \\ 0 & 2 \end{bmatrix} = \begin{bmatrix} 2 & 2 \\ 6 & 0 \end{bmatrix}
$$

2. Scale by $\sqrt{2}$ and softmax:

$$
\frac{1}{1.414}\begin{bmatrix} 2 & 2 \\ 6 & 0 \end{bmatrix} = \begin{bmatrix} 1.41 & 1.41 \\ 4.24 & 0.00 \end{bmatrix}
\xrightarrow{\text{softmax}} A_2 = \begin{bmatrix} 0.50 & 0.50 \\ 0.99 & 0.01 \end{bmatrix}
$$

3. Multiply by $V_2$:

$$
\text{Head}_2 = A_2 V_2 = \begin{bmatrix} 0.50 & 0.50 \\ 0.99 & 0.01 \end{bmatrix}\begin{bmatrix} 4 & 2 \\ 1 & 5 \end{bmatrix} = \begin{bmatrix} 2.50 & 3.50 \\ 3.97 & 2.03 \end{bmatrix}
$$

- Notice how the two heads produced completely different attention maps ($A_1$ against $A_2$) for the exact same input sentence.

:::note Correction

- The labels "modifier-noun link" for Head 1 and "self-identity" for Head 2 are illustrative. Weights here are hand-picked, so no head has learned anything.
- Head 1 does fit its label: each token puts 0.80 on the other token. Head 2 does not fit it: the second token ("apple") puts 0.99 on the first token ("Red"), not on itself. The first token splits 0.50 and 0.50.
- The point that stands is the one the numbers show: different heads give different attention maps.

:::

<Infographic src="/img/bits-llm/s5-attn-12.png" alt="Multi-head step 4, Head 2: scores, scaled scores with softmax giving A2, and the head output." caption="Compare A2 with A1 from the previous figure." />

### Step 5: concatenate the head outputs

- Stitch $\text{Head}_1$ ($2 \times 2$) and $\text{Head}_2$ ($2 \times 2$) side by side along the feature axis to restore the original $2 \times 4$ shape:

$$
Z = \text{Concat}(\text{Head}_1, \text{Head}_2) = \left[\begin{array}{cc|cc} 0.20 & 2.40 & 2.50 & 3.50 \\ 0.80 & 0.60 & 3.97 & 2.03 \end{array}\right]
$$

### Step 6: mix information with the output projection $W_O$

- Right now columns 0 and 1 only contain Head 1's findings and columns 2 and 3 only contain Head 2's findings, so they have not interacted yet.
- To blend the insights across heads, multiply $Z$ ($2 \times 4$) by one final learned projection matrix $W_O$ ($4 \times 4$):

$$
W_O = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 0 \\ 1 & 0 & 0 & 1 \\ 0 & 1 & 0 & 1 \end{bmatrix}
$$

$$
\text{MHA Output} = Z \times W_O = \begin{bmatrix} 2.70 & 5.90 & 0.20 & 6.00 \\ 4.77 & 2.63 & 0.80 & 6.00 \end{bmatrix}
$$

- Check one entry: output column 0 of the first row is $0.20 \cdot 1 + 2.40 \cdot 0 + 2.50 \cdot 1 + 3.50 \cdot 0 = 2.70$. It adds a Head 1 number (0.20) to a Head 2 number (2.50).

In words: each output column is a weighted sum of all four columns of $Z$, so the heads' findings finally mix.

<Infographic src="/img/bits-llm/s5-attn-13.png" alt="Multi-head steps 5 and 6: the concatenated matrix Z, the matrix W_O and the product Z times W_O." caption="Z has the bar between the heads. After W_O the bar is gone." />

### Step 7: the shapes at each stage

| Stage | Tensor shape ($N \times d$) | Purpose |
| --- | --- | --- |
| Input $X$ | $2 \times 4$ | Initial token embeddings |
| Projected $Q$, $K$, $V$ | $2 \times 4$ | Linearly projected queries, keys and values |
| Per-head $Q_i$, $K_i$, $V_i$ | $2 \times (2 \times 2)$ | Split across $h = 2$ heads of width $d_k = 2$ |
| Concatenated $Z$ | $2 \times 4$ | Parallel head outputs stitched back together |
| Final output ($ZW_O$) | $2 \times 4$ | Cross-head features mixed and ready for the residual connection |

<Infographic src="/img/bits-llm/s5-attn-14.png" alt="Table of the tensor shape and purpose at each stage of multi-head attention." caption="The shape comes back to 2 by 4, so the output can be added to the input." />

:::note Rounding

- The attention weights above are rounded to two decimals, and the head outputs follow from the rounded weights. With exact weights, $A_1$ is $[0.1956, 0.8044]$ in the first row, and the heads and the final output change in the second decimal.
- Exact figures: $\text{Head}_1$ is $[0.20, 2.41; 0.80, 0.59]$, $\text{Head}_2$ is $[2.50, 3.50; 3.96, 2.04]$, and the final output is $[2.70, 5.91, 0.20, 6.00; 4.76, 2.63, 0.80, 6.00]$.
- Nothing is wrong with the shown numbers. They are the hand-checkable version.

:::

## Code you can run

- Run order: self-attention first, multi-head second, extra experiments third.
- Interpreter used: numpy 2.5.5, fixed seed.

### Self-attention on Cats eat fish

We build the matrices from the worked example and print every intermediate number, so you can compare them with the steps above.

```python
import numpy as np

X = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
W_Q = np.array([[1, 0], [0, 1]], dtype=float)
W_K = np.array([[1, 1], [0, 1]], dtype=float)
W_V = np.array([[2, 0], [0, 3]], dtype=float)

Q = X @ W_Q
K = X @ W_K
V = X @ W_V
print("Q", Q.tolist())
print("K", K.tolist())
print("V", V.tolist())

scores = Q @ K.T
print("QK^T", scores.tolist())

d_k = 2
scaled = scores / np.sqrt(d_k)
print("sqrt(d_k) %.4f" % np.sqrt(d_k))
print("scaled\n", np.round(scaled, 2))

exp = np.exp(scaled)
sums = exp.sum(axis=1)
print("exp\n", np.round(exp, 2))
print("row sums", np.round(sums, 2))
A = exp / sums[:, None]
print("A\n", np.round(A, 2))
print("A row sums", A.sum(axis=1))

A_hand = np.array([[0.40, 0.20, 0.40], [0.25, 0.25, 0.50], [0.28, 0.14, 0.58]])
out_exact = A @ V
out_hand = A_hand @ V
print("output exact\n", np.round(out_exact, 4))
print("output from rounded A\n", np.round(out_hand, 4))
print("eat parts", (0.25*V[0]).tolist(), (0.25*V[1]).tolist(), (0.5*V[2]).tolist())
print("eat exact", np.round(out_exact[1], 4))
```

**Reading the output**

- `Q`, `K` and `V` match Step 2 exactly (they are whole numbers).
- `QK^T` is $[[1, 0, 1], [1, 1, 2], [2, 1, 3]]$, matching Step 3. `scaled` rounds to $0.71, 0.00, 0.71 / 0.71, 0.71, 1.41 / 1.41, 0.71, 2.12$, matching Step 4.
- The exponentials print as $2.03, 1.00, 2.03 / 2.03, 2.03, 4.11 / 4.11, 2.03, 8.34$. The row sums print $5.06, 8.17, 14.48$. These are the exact values mentioned in the rounding note. The matrix `A` rounds to the hand-table values and every row sums to 1.
- The output from exact weights is $[1.6044, 1.7967]$, $[1.5035, 2.2552]$, $[1.7199, 2.148]$. The output from the two-decimal weights is $[1.6, 1.8]$, $[1.5, 2.25]$, $[1.72, 2.16]$, which is the table in Step 6.
- A wrong value would show up as a row of `A` that does not sum to 1 (a missing softmax axis) or a shape error (a missing transpose).

**Line by line**

- `scores = Q @ K.T`: the transpose turns the keys into columns, so entry $(i, j)$ is query $i$ dotted with key $j$.
- `exp.sum(axis=1)` and `sums[:, None]`: sum along each row, then keep the sums as a column so division works row by row.
- `A_hand`: the two-decimal weights typed in, to reproduce the hand table exactly.

### Multi-head attention on Red apple

The next block takes the given Q, K and V, cuts them into two heads, and reproduces every number of the second example.

```python
import numpy as np

X = np.array([[1, 0, 2, 1], [0, 1, 1, 3]], dtype=float)
Q = np.array([[2, 0, 1, 1], [0, 2, 3, 0]], dtype=float)
K = np.array([[1, 2, 2, 0], [2, 1, 0, 2]], dtype=float)
V = np.array([[1, 0, 4, 2], [0, 3, 1, 5]], dtype=float)
W_O = np.array([[1, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 1], [0, 1, 0, 1]], dtype=float)
h, d_k = 2, 2

def softmax(z):
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

heads, maps = [], []
for i in range(h):
    s = slice(i * d_k, (i + 1) * d_k)
    Qi, Ki, Vi = Q[:, s], K[:, s], V[:, s]
    raw = Qi @ Ki.T
    scaled = raw / np.sqrt(d_k)
    A = softmax(scaled)
    head = A @ Vi
    print("head", i + 1)
    print(" Qi", Qi.tolist(), "Ki", Ki.tolist(), "Vi", Vi.tolist())
    print(" raw", raw.tolist())
    print(" scaled", np.round(scaled, 2).tolist())
    print(" A", np.round(A, 2).tolist())
    print(" A exact", np.round(A, 4).tolist())
    print(" head out", np.round(head, 2).tolist())
    A_r = np.round(A, 2)
    print(" head out from rounded A", np.round(A_r @ Vi, 4).tolist())
    heads.append(head)
    maps.append(A)

Z = np.concatenate(heads, axis=1)
print("Z", np.round(Z, 2).tolist())
print("Z exact", np.round(Z, 4).tolist())
out = Z @ W_O
print("out", np.round(out, 2).tolist())
Z_hand = np.array([[0.20, 2.40, 2.50, 3.50], [0.80, 0.60, 3.97, 2.03]])
print("out from hand Z", np.round(Z_hand @ W_O, 4).tolist())
print("shapes", X.shape, Q.shape, Z.shape, out.shape)
```

**Reading the output**

- Head 1: raw scores $[[2, 4], [4, 2]]$, scaled $[[1.41, 2.83], [2.83, 1.41]]$, weights $[[0.2, 0.8], [0.8, 0.2]]$ (exact 0.1956 and 0.8044).
- Head 2: raw scores $[[2, 2], [6, 0]]$, scaled $[[1.41, 1.41], [4.24, 0.0]]$, weights $[[0.5, 0.5], [0.99, 0.01]]$ (exact 0.9858 and 0.0142).
- Head outputs from the rounded weights match the hand values: $[[0.2, 2.4], [0.8, 0.6]]$ and $[[2.5, 3.5], [3.97, 2.03]]$. The exact outputs are $[[0.2, 2.41], [0.8, 0.59]]$ and $[[2.5, 3.5], [3.96, 2.04]]$.
- `Z exact` has shape $2 \times 4$. The final output prints as $[[2.7, 5.91, 0.2, 6.0], [4.76, 2.63, 0.8, 6.0]]$, and feeding the hand-typed $Z$ gives $[[2.7, 5.9, 0.2, 6.0], [4.77, 2.63, 0.8, 6.0]]$, the hand result.
- The shapes line prints $(2, 4)$ four times: every stage keeps the model width.

**Line by line**

- `slice(i * d_k, (i + 1) * d_k)` picks the head's columns. Head 0 takes columns 0 and 1, head 1 takes columns 2 and 3.
- `np.concatenate(heads, axis=1)` glues the heads along the feature axis, not along the token axis.
- `keepdims=True` in `softmax` keeps the row sums as a column so each row is divided by its own sum.

### Extra experiments: scaling, the causal mask and split-then-project

:::note Added for this site

- The block below is not in the source material. It tests three claims the example makes in passing.
- It shows what the scale factor does, what a causal mask does to the Cats eat fish matrix, and that projecting once and then splitting equals giving each head its own weight columns.

:::

```python
import numpy as np

def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

Q = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
K = np.array([[1, 1], [0, 1], [1, 2]], dtype=float)
V = np.array([[2, 0], [0, 3], [2, 3]], dtype=float)
raw = Q @ K.T

print("with scaling\n", np.round(softmax(raw / np.sqrt(2)), 3))
print("without scaling\n", np.round(softmax(raw), 3))

mask = np.triu(np.ones((3, 3), dtype=bool), k=1)
masked = np.where(mask, -np.inf, raw / np.sqrt(2))
A_causal = softmax(masked)
print("causal A\n", np.round(A_causal, 3))
print("causal output\n", np.round(A_causal @ V, 3))

rng = np.random.default_rng(0)
d, dk, h = 8, 4, 2
big = rng.normal(size=(1000, dk))
print("dot product spread, d_k=4: %.3f" % (big[:500] * big[500:]).sum(axis=1).std())
big = rng.normal(size=(1000, 128))
print("dot product spread, d_k=128: %.3f" % (big[:500] * big[500:]).sum(axis=1).std())

X = rng.normal(size=(2, d))
W = rng.normal(size=(d, d))
whole = X @ W
split_then = np.concatenate([X @ W[:, i * dk:(i + 1) * dk] for i in range(h)], axis=1)
print("project then split equals per-head projection:", np.allclose(whole, split_then))
```

**Reading the output**

- With scaling the first row is $[0.401, 0.198, 0.401]$. Without scaling it is $[0.422, 0.155, 0.422]$, and the last row climbs from $[0.284, 0.140, 0.576]$ to $[0.245, 0.090, 0.665]$. The unscaled softmax is sharper.
- With 2 dimensions the effect is small. With 128 dimensions, random dot products have a spread (standard deviation) of 11.535 against 2.056 with 4 dimensions. The spread grows as $\sqrt{d_k}$ (2.0 for 4, 11.3 for 128), and dividing by $\sqrt{d_k}$ pulls it back to about 1.
- The causal matrix is $[[1, 0, 0], [0.5, 0.5, 0], [0.284, 0.14, 0.576]]$. "Cats" can only look at itself, so its output is its own value $[2, 0]$. "eat" splits 0.5 and 0.5 and gets $[1, 1.5]$. "fish" sees everything, so its row is unchanged at $[1.72, 2.148]$.
- The last line prints `True`: one big projection followed by a column split gives the same numbers as separate per-head projections.

**Line by line**

- `np.triu(..., k=1)` marks the cells above the diagonal, the future tokens. They are set to $-\infty$ before the softmax, so they get weight 0.
- `z - z.max(...)` inside `softmax` is a standard guard against overflow. It does not change the result.
- The spread test draws two sets of random vectors and takes the standard deviation of their dot products.

:::warning What this does not show

- The spread experiment uses random Gaussian vectors, not trained queries and keys. It shows why the scale factor exists, not how large scores are in a real model.
- The scaling difference on 3 tokens is small, so it will not change which token wins here.

:::

## Common mistakes

1. **Forgetting the transpose.** It feels right to multiply $Q$ by $K$ because both are $3 \times 2$. Instead, check the shapes: $(3 \times 2)(2 \times 3) = 3 \times 3$ needs $K^T$.
2. **Softmax over the wrong axis.** Running the softmax down columns gives numbers that do not sum to 1 along a row. Instead, every row (one token's query) must sum to 1, as the row-sum column in the table shows.
3. **Slicing the raw embeddings per head.** It feels right because each head has "its own" part. Instead, project the full $X$ first and split Q, K and V afterwards. The code check shows the two are the same maths, but the first is how weights are stored.
4. **Treating the concatenated heads as the answer.** The heads have not yet talked to each other. Instead, apply $W_O$ so each output column depends on all heads.
5. **Trusting the second decimal of a hand table.** Rounded weights give slightly different outputs from exact ones (2.25 against 2.2552). Instead, say which version you are quoting, and keep more digits when you check your own code.

## Practice questions

:::note Added for this site

These questions are written for the site. They are not from the source material.

:::

<details>
<summary><strong>Q1 (Easy).</strong> What is the shape of $QK^T$ for 3 tokens with $d_k = 2$?</summary>

$Q$ is $3 \times 2$ and $K^T$ is $2 \times 3$, so the product is $3 \times 3$: one score for each pair of tokens.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> The query of "Cats" is $[1, 0]$ and the keys are $[1, 1]$, $[0, 1]$ and $[1, 2]$. What are the three raw scores?</summary>

$1 \cdot 1 + 0 \cdot 1 = 1$, then $1 \cdot 0 + 0 \cdot 1 = 0$, then $1 \cdot 1 + 0 \cdot 2 = 1$. The row is $[1, 0, 1]$, the first row of $QK^T$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Compute the new vector for "Cats" from the weights $0.40, 0.20, 0.40$ and the values $[2, 0]$, $[0, 3]$, $[2, 3]$.</summary>

$0.40 \cdot [2, 0] + 0.20 \cdot [0, 3] + 0.40 \cdot [2, 3] = [0.8, 0] + [0, 0.6] + [0.8, 1.2] = [1.6, 1.8]$. This is the first row of the output table.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> In the multi-head example, why is each head's output $2 \times 2$ and not $2 \times 4$?</summary>

Each head works on $d_k = d_{model}/h = 4/2 = 2$ columns. The two $2 \times 2$ outputs are concatenated to restore width 4.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> How many learned numbers do $W_Q$, $W_K$, $W_V$ and $W_O$ hold in the multi-head example?</summary>

Each is $4 \times 4 = 16$ numbers, so four matrices hold 64. The number of heads does not change this count, because the heads share the same big matrices by splitting their columns.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> With a causal mask, what is the output of the first token in Cats eat fish, and why?</summary>

It can only attend to itself, so its row is $[1, 0, 0]$ and its output is its own value $[2, 0]$.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Why do the scores need dividing by $\sqrt{d_k}$ as the width grows?</summary>

- A dot product adds $d_k$ products, so its spread grows like $\sqrt{d_k}$.
- The run printed 2.056 for width 4 and 11.535 for width 128.
- Large scores make the softmax almost one-hot, and its gradient then nearly vanishes.
- Dividing by $\sqrt{d_k}$ keeps the spread near 1.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> In the multi-head example, what would the output be if $W_O$ were the identity matrix, and what does that tell you about its role?</summary>

The output would equal $Z$, so each column would still hold one head's finding only. $W_O$ is what mixes the heads.

</details>

## Go deeper

- The lecture slides used here (attention numerical examples, deck 4 of the course), read 28 Nov 2026.
- [Attention and multi-head review](/docs/bits/llm-for-gen-ai/session-4/attention-and-multi-head-review) for the shapes and the roles of Q, K, V.
- The original Transformer paper introduced the scaled dot-product form. It was not opened for this chapter, so check the paper itself before quoting it.

## Check yourself

- I can compute Q, K and V from X and three weight matrices.
- I can build the score table $QK^T$ and read one row of it.
- I can scale, apply softmax per row and read the attention matrix.
- I can blend the value vectors with a row of weights to get a new token vector.
- I can split projected matrices across heads, run each head, concatenate and apply $W_O$.
- I can say when a hand-table number is rounded and when it is exact.

## Where to go next

- Back to the start of the session: [Before you start](/docs/bits/llm-for-gen-ai/session-5/before-you-start).
- Related: [Attention and multi-head review](/docs/bits/llm-for-gen-ai/session-4/attention-and-multi-head-review) and the session 5 chapters on [rotary position embedding](/docs/bits/llm-for-gen-ai/session-5/rope), which rotates queries and keys before the score step shown here.
