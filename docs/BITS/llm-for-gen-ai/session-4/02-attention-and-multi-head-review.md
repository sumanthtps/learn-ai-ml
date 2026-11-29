---
id: bits-llm-s4-attention-review
title: "Attention and multi-head attention: a review"
sidebar_label: "2 · Attention review"
sidebar_position: 2
slug: /bits/llm-for-gen-ai/session-4/attention-and-multi-head-review
description: "A review of self-attention, masked and cross attention, the query, key and value vectors, every matrix shape from X to the multi-head output, and why the output projection W_O exists."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS AIMLCZG536, Module 3 (LLM architecture)

**In one line.** Self-attention lets every token ask a question of the tokens before it, and multi-head attention runs several such questions in parallel and joins the answers back into a vector of the original size.

:::tip Before you start

- What a token embedding is and why every token becomes a vector ([Embeddings](/docs/bits/llm-for-gen-ai/session-1/embeddings)).
- How a language-model head turns the last vector into a next-token prediction ([LM head and context length](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length)).
- Matrix multiplication: an $a \times b$ matrix times a $b \times c$ matrix gives an $a \times c$ matrix.

Reading time: about 45 minutes. After this chapter you can:

- explain the roles of query, key and value and compute attention for one token by hand;
- derive every matrix shape in multi-head attention from the matrix-multiplication rule, without memorising them;
- say why the output projection $W_O$ is a learnable matrix and why the heads are concatenated, not added.

:::

## In 30 seconds

Imagine reading the sentence "My name is Maarten" word by word. When you reach "Maarten", you glance back at the earlier words to decide which matter. That glance is attention. The query is the question "what am I looking for?". Each earlier word holds up a key, "this is what I contain". The words that match best lend you their value, "this is what I contribute". Multi-head attention is several readers doing this at once, each looking for a different pattern, then pooling their notes.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Query (Q) | What the current token is looking for | Token 3 asks every earlier token |
| Key (K) | What each token says it contains | Compared with the query by a dot product |
| Value (V) | What a token contributes once it is judged relevant | Blended by the attention weights |
| $n$ | Input sequence length | 4 tokens |
| $d$ | Model (embedding) dimension, the length of a token vector | 512 |
| $d_k$, $d_v$ | Length of a query or key vector, and of a value vector | 64 |
| $h$ | Number of heads | 8 |
| Masked attention | Attention that may not look at later tokens | Used in a decoder |
| Cross attention | Extra attention from the decoder to the encoder output | Only in encoder-decoder models |
| $W_O$ | The learnable output projection after the heads are joined | $512 \times 512$ here |

## Big picture

```mermaid
flowchart LR
  X["Token vectors X<br/>n by d"] --> P["Project to Q, K, V<br/>for each head"]
  P --> S["Q K^T divided by sqrt d_k<br/>n by n scores"]
  S --> M["Softmax<br/>attention weights"]
  M --> V["Weights times V<br/>n by d_v"]
  V --> C["Concatenate heads<br/>n by h d_v"]
  C --> O["Times W_O<br/>n by d"]
```

## The idea in plain words

A token on its own is just a vector. After attention it becomes a context-aware vector: a blend of the values of the tokens it paid attention to. The blend weights come from how well the token's query matches each key. Everything else in this chapter is bookkeeping about shapes, so that this blend runs for all tokens and all heads in a few matrix multiplications.

## Worked example, step by step

We process token 3 in a three-token sentence. Use $d_k = 2$ so the numbers stay small. The query of token 3 and the keys and values of tokens 1 to 3 are

$$q_3 = \begin{bmatrix} 1 & 0 \end{bmatrix},\quad k_1 = \begin{bmatrix} 1 & 1 \end{bmatrix},\; k_2 = \begin{bmatrix} 0 & 2 \end{bmatrix},\; k_3 = \begin{bmatrix} 2 & 0 \end{bmatrix},\quad v_1 = \begin{bmatrix} 1 & 0 \end{bmatrix},\; v_2 = \begin{bmatrix} 0 & 1 \end{bmatrix},\; v_3 = \begin{bmatrix} 1 & 1 \end{bmatrix}$$

1. Dot products of the query with each key.

$$q_3 \cdot k_1 = 1,\qquad q_3 \cdot k_2 = 0,\qquad q_3 \cdot k_3 = 2$$

2. Scale by $\sqrt{d_k} = \sqrt{2} = 1.4142$.

$$\left(\tfrac{1}{1.4142}, \tfrac{0}{1.4142}, \tfrac{2}{1.4142}\right) = (0.7071,\; 0,\; 1.4142)$$

3. Softmax. The exponentials are $e^{0.7071} = 2.0281$, $e^{0} = 1$ and $e^{1.4142} = 4.1133$, which sum to $7.1414$.

$$a = \left(\tfrac{2.0281}{7.1414}, \tfrac{1}{7.1414}, \tfrac{4.1133}{7.1414}\right) = (0.284,\; 0.140,\; 0.576)$$

4. Multiply each weight by its value and add.

$$
\begin{aligned}
\text{output} &= 0.284\, v_1 + 0.140\, v_2 + 0.576\, v_3\\
&= (0.284, 0) + (0, 0.140) + (0.576, 0.576) = (0.860,\; 0.716)
\end{aligned}
$$

In words: the token scores every earlier token, turns the scores into weights that sum to 1, and takes the weighted blend of their values. Token 3 attends most to token 3 itself (0.576) and least to token 2 (0.140).

## The module map

- So far the course has given the building blocks of an LLM, so the bigger picture is clear: what is an LLM.
- On the input side there is a token embedding layer, then a position embedding layer.
- Then there is the transformer architecture, and then a language-modelling head. The language-modelling head is clear by now.
- The pre-training objective is also clear.
- Then came the input side again: what we do with data pre-processing.
- Pre-training is standard neural network training, but with a different objective.
- Then fine-tuning. That is the entire cycle of model building, up to fine-tuning.
- Model use, how to use the model, is the inference part. It starts from the next module.
- In between, this module covers the architecture, the transformer architecture.
- Attention and transformer review comes first, so it can be finished quickly. It is very important to understand the transformer when you talk about AI, generative AI, LLMs or any other course.
- Then normalisation. The vanilla transformer has layer norm, which changed to RMS norm, and then how the normalisation is placed.
- Then positional encoding: RoPE, which is more popular today.
- Then some of the advanced activation functions, and mixture of experts. In the literature, these are what today's LLMs use.

```mermaid
flowchart TD
  A["Attention and transformer review"] --> B["Normalisation<br/>LayerNorm, RMSNorm, placement"]
  B --> C["Positional encoding<br/>RoPE, NoPE"]
  C --> D["Advanced activations<br/>GELU, Swish, GLU"]
  D --> E["Mixture of experts"]
```

### A question about model merging and ensembling

- Model merging resembles ensemble learning. Basically you ensemble different models, adding their weights together with some mechanism.
- In machine learning language, we call it ensembling whether you perform an average, take a max or take a mean over different models. In LLM language we call it model merging.
- Theoretically you can say they are the same.
- The difference: here we are not performing learning. Learning is a learning technique with algorithms, which is why it is called learning.
- Here we already have a learned model with learned parameters, and we merge their weights together. There is no learning happening in the merge.

## Attention: where it sits

- Self-attention is the centre of the transformer architecture.
- Compared with the RNN, this is why it has become so popular.
- It was introduced with the transformer paper in 2017, by Vaswani et al.
- The original 2017 transformer was an encoder-decoder, used for the machine translation task.
- In generative AI today we use decoder-only models.

### Self-attention in the encoder and the decoder

**Do all of encoder, decoder and encoder-decoder use self-attention, and what differs?**

- Self-attention is the central mechanism. It is used in both the encoder and the decoder.
- The encoder uses bidirectional self-attention.
- The decoder uses masked self-attention. Masked attention uses previous tokens only: you cannot see the next one, and you can only take tokens up to the one you are processing.
- Both use self-attention, because the decoder is autoregressive in nature. It predicts the next word, and when it predicts the next word we do not want it to look into the future of the training data set. So we mask.
- In the masked positions we put infinity (negative infinity before the softmax). That is called masking.
- The first word, when the decoder produces it, does not look at future words for the attention computation.
- Then the second word, "name", is processed. It can look at the past words but not the future ones. That is masking. It looks at the past words, computes self-attention and gets the output.
- Cross attention exists only when we have an encoder-decoder architecture. It is not relevant for decoder-only models, but remember it.
- Cross attention is an additional attention in the encoder-decoder architecture. An encoder-decoder still uses self-attention in both halves. The only addition is cross attention, connecting the two.

<Infographic
  src="/img/bits-llm/s4-s05-1.png"
  alt="A four by four attention matrix for the words My, name, is, Maarten. Only the lower triangle is shaded, so each word attends to itself and the words before it"
  caption="Look at the empty upper triangle: a token has no weight on tokens that come after it"
/>

:::note Correction
The mask value is negative infinity, added to the score before the softmax, so the weight becomes exactly 0. Positive infinity would make the masked token dominate.
:::

### The original transformer diagram

- The classical diagram is from Vaswani et al. On the encoder side there are input embeddings, which are token embeddings, then position encoding.
- Then there are $N$ layers of the encoder. In each, the multi-head attention block is self-attention, bidirectional in the encoder.
- Then there is a classical feed-forward network.
- A connection goes from the encoder over to the decoder. The attention block it feeds is the cross attention: a cross attention between encoder and decoder.
- On the decoder side there is first a masked attention block, not a bidirectional one.
- Then comes one multi-head (cross) attention block, then one feed-forward network, and so on.
- In a decoder-only architecture, we do not have this cross attention layer.

```mermaid
flowchart LR
  subgraph Enc["Encoder, N layers"]
    E1["Bidirectional<br/>self-attention"] --> E2["Feed-forward"]
  end
  subgraph Dec["Decoder, N layers"]
    D1["Masked<br/>self-attention"] --> D2["Cross attention"]
    D2 --> D3["Feed-forward"]
  end
  Enc -->|"encoder output"| D2
```

### The GPT-1 architecture

- Learners often meet this architecture only briefly, so here it is. It is a simplified architecture.
- First there is the text token embedding and the position embedding.
- Then masked multi-head self-attention, then a layer normalisation, then a skip connection. This is the first sub-layer: the attention sub-layer.
- Then the second sub-layer, the feed-forward sub-layer.
- Finally there are the heads: a text prediction head and a task classifier head. In general you can call this the LLM head, the language-modelling head. A generalised LLM architecture has the language-modelling head.
- These are the blocks of a decoder-only architecture. Each is reviewed again in the chapters that follow.

```mermaid
flowchart TD
  T["Token embedding<br/>plus position embedding"] --> A["Masked multi-head<br/>self-attention"]
  A --> N1["Layer norm<br/>plus skip connection"]
  N1 --> F["Feed-forward sub-layer"]
  F --> N2["Layer norm<br/>plus skip connection"]
  N2 --> H["Text prediction head<br/>and task classifier head"]
```

## Self-attention: query, key and value

- What is self-attention? Start from an input and tokenise it. Every token becomes a vector.
- Suppose the input word is "mat". How is it given to the transformer? We convert it into a token embedding. That gives one vector input $X$.
- From $X$ we create a query, a key and a value.
- Take the dot product between the query and the key. Scale the dot product. The scaled dot product is the attention score.
- Pass the scores through a softmax, and we get the attention weights.
- Multiply the weights by the values, and we get a final weighted sum. You can call it the output or the context vector.

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d_k}}\right) V$$

In words: score every query against every key, scale, turn the scores into weights with a softmax, and use the weights to blend the values.

- After this we have a context-aware representation of "mat".
- Query: the current token asking a question to every previous token. In layman's terms, "what I am looking for".
- Key: "what do I contain". Each past token advertises its relevance to the query. You are finding out how relevant the current token is to each past token.
- Value: "what do I contribute". From each past token, what to pull out for the computation.

### Token 3 as the example

- Say the sentence has three tokens and we are processing token 3. The current query is query 3.
- Take a dot product between $q_3$ and $k_1$, and between $q_3$ and $k_2$ (and with $k_3$, the token itself). This is the same one-by-one view as the by-hand example above.
- The equation in attention form is vectorised, in matrix format, but per token the dot products are these.
- Then we scale, apply the softmax, and multiply by the values: the first weight goes with $v_1$, the second with $v_2$, and so on.
- That is done for every token. The token being processed provides the query, and the dot product is computed with all the keys up to that token.

**Do we also use $q_1$ and $q_2$ when processing token 3?**

- The same token is converted into a query, key and value. When token 1 and token 2 were processed, their own queries were used. Token 3 needs only $q_3$ against the keys of tokens 1 to 3.

## Dimensions

- $n$ is the input sequence length. When we talk about one token it is a single vector, but in practice we do matrix computations on the whole sequence.
- $d$ is the model dimension, which is the embedding dimension: the length of the vector that every token is converted into. The embedding dimension becomes the model dimension.
- In multi-head attention, the input is divided among heads. Each head has a query dimension $d_k$ and a value dimension $d_v$, and $h$ is the number of heads.
- The input is $X$, of shape $n \times d$. For every token we have its embedding.
- From the same $X$ we multiply by the projection matrices $W_Q$, $W_K$, $W_V$ to get $Q$, $K$ and $V$. They are the QKV projection matrices: they turn one vector into three.

$$X \in \mathbb{R}^{n \times d},\quad W_Q, W_K \in \mathbb{R}^{d \times d_k},\quad W_V \in \mathbb{R}^{d \times d_v}$$

$$Q = X W_Q \in \mathbb{R}^{n \times d_k},\quad K = X W_K \in \mathbb{R}^{n \times d_k},\quad V = X W_V \in \mathbb{R}^{n \times d_v}$$

In words: the first dimension, the sequence length, stays the same, and the model dimension $d$ shrinks to $d_k$ or $d_v$.

- Why is $W_Q$ of shape $d \times d_k$? $X$ is $n \times d$, and we want $Q$ to be $n \times d_k$. Matrix one times matrix two gives matrix three, so the middle size $d$ must match and the second matrix must be $d \times d_k$. The same holds for $W_K$, and for $W_V$ it is $d \times d_v$.
- You do not need to memorise any dimensions. If you understand the rule from the start, they are easy.
- Generally the query and key dimensions are the same, and the value dimension can differ. That is why the slides show $d_k$ twice and $d_v$ once.
- Now the scores. $Q$ is $n \times d_k$ and $K^\top$ is $d_k \times n$.

$$Q K^{\top} : (n \times d_k)(d_k \times n) = n \times n$$

In words: the scaled dot product is an $n \times n$ table with one score for every pair of tokens.

- The softmax does not change the size: it is still $n \times n$.
- Finally the softmax matrix is multiplied by $V$, giving $n \times d_v$.

### Real configurations

- In the original transformer (Vaswani et al.), the model dimension was $d = 512$.
- It used 8 attention heads and made $d_k$ and $d_v$ the same: $d/h = 64$. Each of $Q$, $K$ and $V$ has length 64 per head.
- For Llama 3 8B, $d = 4096$ and $h = 32$, and it also kept $d_k$ and $d_v$ the same, so each is 128.
- $d_k$ and $d_v$ are not necessarily the same length. Every model has its own configuration, and they differ in their architecture.

$$d_k = \frac{d}{h} = \frac{512}{8} = 64 \qquad\qquad d_k = \frac{4096}{32} = 128$$

In words: each head works with a smaller slice of the model dimension, so the heads together cost about the same as one big head.

:::note Correction
GPT-2 is not a 512-dimension model. The 512 is the original transformer. GPT-2 small uses a model dimension of 768 with 12 heads (from the GPT-2 paper, not re-checked for this chapter).
:::

## Multi-head attention

- Recap, again with the vanilla transformer. The input length is $n$ tokens, and 512 is the embedding dimension.
- Each head has its own query, key and value. That is the idea.
- Each head works on certain aspects of the input. In language terms, one head may work on syntax (the language rules), another on semantics. Every head tries to learn some pattern of the language.
- The vanilla transformer has 8 parallel attention heads, with $d_k = d_v = 512/8 = 64$.
- So $W_Q$ for a head is $512 \times 64$, and the same for $W_K$ and $W_V$.
- How do we get the output of the multi-head layer? We simply concatenate the output of each head: head one output, head two output, and so on. Then we multiply the concatenated result by another output projection matrix. That is $W_O$.

$$\text{MultiHead}(X) = \left(\text{head}_1 \oplus \text{head}_2 \oplus \dots \oplus \text{head}_h\right) W_O,\qquad \text{head}_i = \text{Attention}(X W_Q^i,\, X W_K^i,\, X W_V^i)$$

In words: run attention in each head with its own matrices, glue the head outputs side by side (the symbol $\oplus$ means concatenate, not add), and mix them with $W_O$.

<Infographic
  src="/img/bits-llm/s4-s08-1.png"
  alt="Multi-head attention layer. Input vectors x1 to xn feed four heads, each with its own W Q, W K and W V. The head outputs are concatenated and passed through W O to give y n"
  caption="Follow the arrows from X up: four separate heads, then one concatenation, then one W O"
/>

<Infographic
  src="/img/bits-llm/s4-s09-1.png"
  alt="Formulas: Q i equals X W Q i, K i equals X W K i, V i equals X W V i, head i equals softmax of mask of Q i K i transpose over square root d k times V i, and multi-head attention equals the concatenation of the heads times W O"
  caption="The same formula, with the mask inside the softmax for a decoder"
/>

### Why the output projection W_O

**Why do we multiply by a matrix at all?**

- In LoRA we also met an up projection and a down projection, and in adapters a bottleneck layer. The idea is a general linear algebra idea: up projection, down projection. You will see it in many places.
- Here the concatenated output is brought to the same dimension as the input. The input is $n \times 512$. After concatenating all heads we may not get $n \times 512$.
- This is the multi-head attention layer: the input and output dimensions should be the same. So we use a projection to get back to the size we need.
- Why a matrix, and not just reduce or delete dimensions? $W_O$ is a learnable matrix. When we reduce or increase a dimension, we do not want to simply delete or add a few bits. We want some interaction between the dimensions to be preserved.
- That is why, in transformers and large language models, up and down projection matrices are learnable matrices.
- The learnable matrices in an attention layer are $W_Q$, $W_K$, $W_V$ and $W_O$. Four learnable weights.

:::note Correction
$W_O$ is a down projection only when $h\, d_v$ is larger than $d$. In the vanilla transformer $h\, d_v = 8 \times 64 = 512 = d$, so $W_O$ is square, $512 \times 512$. It still earns its place: it mixes the information of different heads, which concatenation alone does not.
:::

:::tip What is examined
The class said not to memorise any dimension. Be able to derive every shape from the matrix-multiplication rule, as in the worked example here, and to say which matrices in an attention layer are learnable.
:::

## The worked shape example

The example uses an input of sequence length 4, model dimension 512 and 8 attention heads, for the vanilla transformer. Then $d_k = d_v = d/h = 512/8 = 64$. Each head works not with the whole 512 dimensions of a token but with a smaller, 64-dimensional vector.

| Object | Shape | Why |
| --- | --- | --- |
| Input $X$ | $4 \times 512$ | $n \times d$ |
| Each $W_Q^i$, $W_K^i$, $W_V^i$ | $512 \times 64$ | $d \times d_k$ |
| Each $Q_i$, $K_i$, $V_i$ | $4 \times 64$ | $n \times d_k$ |
| One head output | $4 \times 64$ | $n \times d_v$ |
| Eight heads concatenated | $4 \times (8 \times 64) = 4 \times 512$ | $n \times h d_v$ |
| $W_O$ | $(8 \times 64) \times 512 = 512 \times 512$ | $h d_v \times d$ |
| Final output | $4 \times 512$ | $n \times d$ |

$$\underbrace{(4 \times 512)}_{\text{concatenated}} \cdot \underbrace{(512 \times 512)}_{W_O} = 4 \times 512$$

In words: the output has the same shape as the input, so the layer can be stacked.

- Go through this at home with pen and paper. If you notice something, say so in the next class.
- This is a summary of the last few slides. If you start with the basics of the attention dimensions, the rest of the dimensions become very intuitive.

### A question about concatenation

**Is concatenating 8 heads the same as adding them?**

- No. Concatenation and addition are different. You are not adding the heads. The symbol in the formula is the concatenation symbol, not the plus sign.
- Adding eight $4 \times 64$ matrices would give $4 \times 64$. Concatenating them gives $4 \times 512$.

### Closing the review

- If you do these three or four slides with pen and paper, with the dimensions, your idea of query, key and value, and of its dimensions, will be very clear. You may not use it from scratch, but it will help.
- To understand the advanced architectures and optimisations that follow, your idea of QKV should be very clear.
- You should be very clear about dimensions: the problem always comes when dimensions mismatch, if you build anything from scratch.
- The intuition for why different heads learn different patterns was given at the end of the class. It is in [Activations and gated feed-forward layers](/docs/bits/llm-for-gen-ai/session-4/activations-and-gated-ffn).

## Slide-only content

:::note Not covered yet in class
These points are on the slides but were not said in the recording.

- Self-attention is a major reason LLMs work so well. It gives an uncompressed view of the whole sequence with fast training. It builds a matrix comparing each token with every token that came before, and the weights in the matrix say how relevant the pairs are. During training this matrix is created in one go, which allows parallelisation and speeds training up tremendously.
- The dot product answers "how similar is the query to each key", and higher means more relevant. The scale $\sqrt{d_k}$ keeps the scores from blowing up and destabilising the softmax. The weighted sum blends the values by how much attention each token deserves.
- $W_O$ mixes the heads: concatenation only stacks them, while $W_O$ combines all heads in every output dimension. It also restores $d_{\text{model}}$ so the residual add works.
:::

## Code you can run

All five blocks ran in one Python 3.12 environment with NumPy 2.5.5, offline, on 21 November 2026. Torch was not needed.

### Every shape in the worked example

We build a full multi-head attention layer with random weights at the real sizes, so each shape from the table is printed.

```python
import numpy as np

rng = np.random.default_rng(0)
n, d, h = 4, 512, 8
dk = dv = d // h

X = rng.normal(size=(n, d))
WQ = [rng.normal(size=(d, dk)) * 0.05 for _ in range(h)]
WK = [rng.normal(size=(d, dk)) * 0.05 for _ in range(h)]
WV = [rng.normal(size=(d, dv)) * 0.05 for _ in range(h)]
WO = rng.normal(size=(h * dv, d)) * 0.05

def softmax(s):
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

heads = []
for i in range(h):
    Q, K, V = X @ WQ[i], X @ WK[i], X @ WV[i]
    scores = Q @ K.T / np.sqrt(dk)
    A = softmax(scores)
    heads.append(A @ V)

concat = np.concatenate(heads, axis=-1)
summed = np.sum(heads, axis=0)
Y = concat @ WO

print("d_k = d / h =", d, "/", h, "=", dk)
print("X:", X.shape, "| W_Q (one head):", WQ[0].shape)
print("Q:", Q.shape, "| K:", K.shape, "| V:", V.shape)
print("Q K^T / sqrt(d_k):", scores.shape, "| softmax:", A.shape)
print("one head output A V:", heads[0].shape)
print("concatenate 8 heads:", concat.shape)
print("add 8 heads instead:", summed.shape)
print("W_O:", WO.shape)
print("final output:", Y.shape, "| same as input:", Y.shape == X.shape)
print("row sums of softmax:", np.round(A.sum(axis=1), 6))
```

Output:

```text
d_k = d / h = 512 / 8 = 64
X: (4, 512) | W_Q (one head): (512, 64)
Q: (4, 64) | K: (4, 64) | V: (4, 64)
Q K^T / sqrt(d_k): (4, 4) | softmax: (4, 4)
one head output A V: (4, 64)
concatenate 8 heads: (4, 512)
add 8 heads instead: (4, 64)
W_O: (512, 512)
final output: (4, 512) | same as input: True
row sums of softmax: [1. 1. 1. 1.]
```

**Reading the output.** Every shape matches the table: $4 \times 64$ per head, $4 \times 512$ after concatenation, $4 \times 512$ out. Adding the heads would give $4 \times 64$, which answers the concatenation question. Softmax rows summing to 1 is the sanity check: a row not summing to 1 means the softmax ran over the wrong axis.

**Line by line.**

- `dk = dv = d // h` is the vanilla choice: each head gets a slice of the model size.
- `s - s.max(...)` keeps the exponentials from overflowing and does not change the result.
- `np.concatenate(heads, axis=-1)` glues heads side by side; `np.sum(heads, axis=0)` is the wrong alternative shown for contrast.

### Token 3 by hand, in code

This block reproduces steps 1 to 4 of the worked example.

```python
import numpy as np

q3 = np.array([1.0, 0.0])
K = np.array([[1.0, 1.0], [0.0, 2.0], [2.0, 0.0]])
V = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
dk = 2

dots = K @ q3
scaled = dots / np.sqrt(dk)
exp = np.exp(scaled)
weights = exp / exp.sum()
out = weights @ V

print("dot products q3.k1, q3.k2, q3.k3:", dots)
print("divided by sqrt(2):", np.round(scaled, 4))
print("exponentials:", np.round(exp, 4), "sum", round(float(exp.sum()), 4))
print("attention weights:", np.round(weights, 4), "sum", round(float(weights.sum()), 4))
print("output = w1*v1 + w2*v2 + w3*v3:", np.round(out, 4))
```

Output:

```text
dot products q3.k1, q3.k2, q3.k3: [1. 0. 2.]
divided by sqrt(2): [0.7071 0.     1.4142]
exponentials: [2.0281 1.     4.1133] sum 7.1414
attention weights: [0.284 0.14  0.576] sum 1.0
output = w1*v1 + w2*v2 + w3*v3: [0.86  0.716]
```

**Reading the output.** All five lines equal the hand arithmetic: weights $0.284, 0.140, 0.576$ and output $(0.860, 0.716)$.

**Line by line.**

- `K @ q3` computes all three dot products at once, which is the vectorised form of the three hand products.
- `weights @ V` is the weighted sum of the value rows.

### The causal mask

This block masks the future and shows the softmax rows, as in the decoder.

```python
import numpy as np

rng = np.random.default_rng(1)
n, dk = 4, 64
Q = rng.normal(size=(n, dk))
K = rng.normal(size=(n, dk))

scores = Q @ K.T / np.sqrt(dk)
mask = np.triu(np.ones((n, n), dtype=bool), k=1)
masked = np.where(mask, -np.inf, scores)
e = np.exp(masked - masked.max(axis=1, keepdims=True))
weights = e / e.sum(axis=1, keepdims=True)

np.set_printoptions(precision=3, suppress=True)
print("scores before the mask:")
print(scores)
print("scores after the mask:")
print(masked)
print("softmax rows:")
print(weights)
print("row sums:", weights.sum(axis=1))
print("weights above the diagonal are all zero:", bool((weights[mask] == 0).all()))
print("first row attends only to itself:", weights[0])
```

Output:

```text
scores before the mask:
[[-0.596  0.315 -0.725  0.866]
 [ 0.663  1.361 -1.535  0.352]
 [ 1.267 -1.262 -0.053 -0.733]
 [ 0.17  -0.301  0.13  -0.594]]
scores after the mask:
[[-0.596   -inf   -inf   -inf]
 [ 0.663  1.361   -inf   -inf]
 [ 1.267 -1.262 -0.053   -inf]
 [ 0.17  -0.301  0.13  -0.594]]
softmax rows:
[[1.    0.    0.    0.   ]
 [0.332 0.668 0.    0.   ]
 [0.743 0.059 0.198 0.   ]
 [0.328 0.205 0.315 0.153]]
row sums: [1. 1. 1. 1.]
weights above the diagonal are all zero: True
first row attends only to itself: [1. 0. 0. 0.]
```

**Reading the output.** The first token can attend only to itself, so its row is $(1, 0, 0, 0)$. Row 2 spreads weight over tokens 1 and 2 only ($0.332$ and $0.668$). The last row sees everything. Every row still sums to 1, so masking removes the future without breaking the softmax. If a row summed to less than 1, the mask was applied after the softmax instead of before.

**Line by line.**

- `np.triu(..., k=1)` marks the cells above the diagonal, the future positions.
- `-np.inf` becomes exactly 0 after the exponential, which is why it is negative infinity and not a large negative number chosen by hand.

### Parameters per attention layer

This block counts the attention weights for the two configurations in the class.

```python
configs = {
    "Original Transformer": dict(d=512, h=8),
    "Llama-3-8B": dict(d=4096, h=32, dk=128),
}

for name, c in configs.items():
    d, h = c["d"], c["h"]
    dk = c.get("dk", d // h)
    wq = d * (h * dk)
    wk = d * (h * dk)
    wv = d * (h * dk)
    wo = (h * dk) * d
    total = wq + wk + wv + wo
    print(name)
    print("  d =", d, " h =", h, " d_k = d_v =", dk, " h*d_k =", h * dk)
    print("  W_Q per head:", (d, dk), "all heads:", wq)
    print("  W_O:", (h * dk, d), "=", wo)
    print("  attention weights per layer:", total, "= 4 * d^2 =", 4 * d * d)
    print("  score matrix for n = 4:", 4 * 4, "numbers per head")
```

Output:

```text
Original Transformer
  d = 512  h = 8  d_k = d_v = 64  h*d_k = 512
  W_Q per head: (512, 64) all heads: 262144
  W_O: (512, 512) = 262144
  attention weights per layer: 1048576 = 4 * d^2 = 1048576
  score matrix for n = 4: 16 numbers per head
Llama-3-8B
  d = 4096  h = 32  d_k = d_v = 128  h*d_k = 4096
  W_Q per head: (4096, 128) all heads: 16777216
  W_O: (4096, 4096) = 16777216
  attention weights per layer: 67108864 = 4 * d^2 = 67108864
  score matrix for n = 4: 16 numbers per head
```

**Reading the output.** With $h \, d_k = d$ the four matrices hold $4d^2$ weights: $1{,}048{,}576$ for the original and $67{,}108{,}864$ for Llama-3-8B. The number of heads does not change the total, which is why more heads are a free choice of pattern count, not of size. This counts a plain multi-head layer where every head has its own keys and values; we did not check whether Llama-3-8B shares them.

**Line by line.**

- `(h * dk)` is the joined width of all heads, the quantity that must equal $d$ for the vanilla design.
- `4 * d * d` is the shortcut that the printed total confirms.

### Why the scale is the square root of d_k

This block tests the slide-only claim that scaling keeps the softmax stable.

```python
import numpy as np

rng = np.random.default_rng(2)
dk = 64
q = rng.normal(size=(20000, dk))
k = rng.normal(size=(20000, dk))
dots = (q * k).sum(axis=1)

print("std of q.k without scaling:", round(float(dots.std()), 3), "(sqrt(64) = 8)")
print("std of q.k divided by sqrt(d_k):", round(float((dots / np.sqrt(dk)).std()), 3))

def softmax(s):
    e = np.exp(s - s.max())
    return e / e.sum()

q1 = rng.normal(size=dk)
keys = rng.normal(size=(5, dk))
raw = keys @ q1
print("raw scores:", np.round(raw, 2))
print("softmax of raw scores:", np.round(softmax(raw), 3))
print("softmax of scaled scores:", np.round(softmax(raw / np.sqrt(dk)), 3))
print("largest weight, raw vs scaled:", round(float(softmax(raw).max()), 3), round(float(softmax(raw / np.sqrt(dk)).max()), 3))
```

Output:

```text
std of q.k without scaling: 8.027 (sqrt(64) = 8)
std of q.k divided by sqrt(d_k): 1.003
raw scores: [-12.93   6.06  -8.12  -8.59 -10.8 ]
softmax of raw scores: [0. 1. 0. 0. 0.]
softmax of scaled scores: [0.06  0.647 0.11  0.104 0.079]
largest weight, raw vs scaled: 1.0 0.647
```

**Reading the output.** Dot products of 64-dimensional random vectors have a spread of about 8, which is $\sqrt{64}$. Dividing by $\sqrt{d_k}$ brings it back to about 1. Without the scale, the softmax puts weight $1.0$ on one token and rounds the rest to 0, so the model cannot blend. With the scale the largest weight is $0.647$ and the others stay alive. This uses random unit-variance vectors, not trained ones, so it shows the size effect, not what a trained model does.

**Line by line.**

- `(q * k).sum(axis=1)` computes 20,000 dot products at once.
- The two softmax lines use the same raw scores, so the only change is the division.

## When it does not help

- Attention costs an $n \times n$ table per head, so the cost grows with the square of the sequence length. The shape example is tiny ($4 \times 4$); at long contexts this table is the problem.
- More heads do not mean more parameters here, but each head gets a smaller slice. With $d = 512$ and 64 heads, $d_k$ would be 8, and a head that small may represent too little.
- Treating heads as separate "syntax" and "semantics" experts is a useful picture, not a measured fact for every head. We did not test what any head learns.

## Common mistakes

1. **Memorising shapes.** It feels safe, but one forgotten detail breaks everything. Derive them: the first matrix's last size must equal the second matrix's first size.
2. **Adding the heads instead of concatenating.** It feels right because attention outputs are "summed" over tokens. Heads are side by side, giving $n \times h d_v$, and $W_O$ then mixes them.
3. **Saying only the encoder uses self-attention.** It feels right because "encoder" sounds like understanding. Both encoder and decoder use it. The encoder is bidirectional, the decoder masked, and only an encoder-decoder adds cross attention.
4. **Masking after the softmax.** It feels right to zero the future weights. Then the row no longer sums to 1. Mask the scores with negative infinity before the softmax.
5. **Calling $W_O$ a plain reshape.** It feels right because it restores the size. It is learnable, so it mixes information between heads.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> What do the query, key and value each stand for?</summary>

The query is what the current token is looking for. The key is what each past token says it contains. The value is what a token contributes once it is judged relevant.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is the shape of $Q K^{\top}$ for a sequence of 4 tokens and $d_k = 64$?</summary>

$Q$ is $4 \times 64$ and $K^\top$ is $64 \times 4$, so the product is $4 \times 4$. The softmax keeps it $4 \times 4$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> With $d = 4096$ and $h = 32$, what is $d_k$, and what are the shapes of $W_Q^i$ and $W_O$?</summary>

$d_k = 4096/32 = 128$. Each $W_Q^i$ is $4096 \times 128$. The joined heads have width $32 \times 128 = 4096$, so $W_O$ is $4096 \times 4096$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why is a mask value of negative infinity used, and what happens to row 1 of a 4-token attention matrix?</summary>

$e^{-\infty} = 0$, so masked tokens get exactly zero weight and the row still sums to 1 after the softmax. Row 1 can only see token 1, so its weights are $(1, 0, 0, 0)$.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Which layers appear in an encoder-decoder transformer but not in a decoder-only one?</summary>

The encoder stack and the cross-attention layer in the decoder, which attends to the encoder output.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Why is $W_O$ a learnable matrix instead of simply dropping dimensions?</summary>

Dropping or padding dimensions discards or invents values and keeps no interaction between the heads. A learnable matrix mixes all heads into every output dimension and restores the size $d$, so the layer's output can be stacked on its input.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Show that the four attention matrices hold $4 d^2$ weights when $h \, d_k = d$.</summary>

$W_Q$, $W_K$ and $W_V$ each hold $d \times h d_k = d^2$ weights across all heads, and $W_O$ holds $h d_v \times d = d^2$. The total is $4d^2$: $1{,}048{,}576$ for $d = 512$.

</details>

## Go deeper

Titles are as given on the course slides. Exact addresses and dates were not verified for this chapter.

- Attention Is All You Need (Vaswani et al., 2017), the original transformer.
- A Visual Guide to Mamba and State Space Models, from the Maarten Grootendorst newsletter, the source of the self-attention matrix figure.
- Speech and Language Processing, by Daniel Jurafsky and James H. Martin, the chapter on the transformer.

:::warning What was not verified
The GPT-2 dimension in the correction note comes from memory of the GPT-2 paper and was not re-opened. Whether Llama-3-8B shares keys and values across heads was not checked. No trained model was inspected: the code uses random weights to show shapes and the effect of scaling.
:::

## Check yourself

- I can explain query, key and value in one sentence each.
- I can compute attention for one token by hand, including the scale and the softmax.
- I can derive every shape in multi-head attention from $n$, $d$, $h$, $d_k$ and $d_v$.
- I can say what masked self-attention and cross attention add, and which models use them.
- I can say why the heads are concatenated and why $W_O$ is learnable.

## Where to go next

- Next chapter: [Layer norm and the feed-forward layer](/docs/bits/llm-for-gen-ai/session-4/layer-norm-and-feed-forward).
- Previous chapter: [QLoRA and model merging](/docs/bits/llm-for-gen-ai/session-4/qlora-and-model-merging).
- Related: [Embeddings](/docs/bits/llm-for-gen-ai/session-1/embeddings), where the token vectors $X$ come from.
