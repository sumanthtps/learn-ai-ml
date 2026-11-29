---
id: bits-llm-s5-rope
title: "Rotary position embedding (RoPE)"
sidebar_label: "2 · RoPE"
sidebar_position: 2
slug: /bits/llm-for-gen-ai/session-5/rope
description: "Why absolute position embeddings miss relative distance, how rotating the query and the key by their positions makes the attention score depend only on the gap between two tokens, how the 16-dimension example pairs features, and where NoPE layers and iRoPE fit."
tags: [bits, llm]
---

import BitsRopeLab from '@site/src/components/viz/BitsRopeLab';
import Infographic from '@site/src/components/Infographic';

> **Source:** BITS AIMLCZG536, Module 3 (LLM architecture), class meeting 5 (28 Nov 2026) and the lecture slides.

:::note Source and status
- This chapter follows class meeting 5 (28 Nov 2026) and the lecture slides, in the order of the class.
- The 2-D numbers, the check of the dot-product property, the frequency formula and the lab are added for this site. Each is marked `Added for this site`.
- The maths is kept at the level of intuition. The derivations are only sketched.
- All code ran on 2026-11-28 with numpy 2.5.5 on CPU. The lab `BitsRopeLab` was built in parallel and was not opened in a browser for this chapter.
- Not verified today: the statements about Llama 4, SmolLM3 and DeepSeek. They are the class statements, not re-read from the model reports.
:::

**In one line.** RoPE rotates each query and key by an angle that grows with its position, so their dot product depends only on how far apart the two tokens are.

:::tip Before you start

- Queries, keys, values and the attention score ([Attention and multi-head review](/docs/bits/llm-for-gen-ai/session-4/attention-and-multi-head-review)).
- The absolute position schemes (sinusoidal and learned) from [Positional encoding, LM head and context length](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length).
- How a model is trained on longer and longer contexts in stages ([Pre-training recipes](/docs/bits/llm-for-gen-ai/session-2/pre-training-recipes)).

Reading time: about 35 minutes. After this chapter you can:

- explain why a relative position idea suits language better than an absolute one;
- rotate a 2-D query and key by hand and show the score depends only on $n - m$;
- say which vectors RoPE rotates, how a 16-feature vector is paired, and what a NoPE layer is.

:::

## In 30 seconds

- "My daughter called her brother last night" and "Last night, my daughter called her brother" mean the same. The pair "daughter called" moves from positions 2 and 3 to 4 and 5.
- An absolute position embedding gives the pair different inputs in the two sentences. The pair is the same, so that is wasteful.
- RoPE keeps the idea of the pair: it measures the distance. It turns the query and the key like clock hands, by an angle set by each token's position.
- Two clock hands turned by different amounts differ by the gap between them. The dot product sees only that gap.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Absolute position embedding | A vector for "I am at position k", combined with the token embedding | Sinusoidal or learned table |
| Relative position | How many tokens apart two tokens are | "daughter" and "called": 1 |
| Rotation | Turning a vector by an angle; the length does not change | $(1, 0)$ turned by 90 degrees is $(0, 1)$ |
| Rotation matrix $R(\theta)$ | The $2 \times 2$ matrix that does the turning | Cosines and sines of $\theta$ |
| $m$ and $n$ | The position of the query token and of the key token | Query at 3, key at 2 |
| Frequency $\theta$ | The angle added per position step; fixed, not learned | 0.5 radians |
| Pair | Two features of a head, treated as one 2-D vector | $(A_0, B_0)$ |
| NoPE layer | A layer that adds no position information at all | Every 4th layer in some models |
| iRoPE | The name Llama 4 gives to its RoPE variant | Interleaved RoPE and NoPE layers |

## Big picture

```mermaid
flowchart LR
  T["token embedding<br/>no position added"] --> P["W_Q and W_K<br/>give q and k"]
  P --> R["rotate q by m x theta<br/>rotate k by n x theta"]
  R --> D["dot product<br/>depends on n minus m"]
  D --> S["softmax,<br/>weights on v"]
  T --> V["W_V gives v<br/>not rotated"]
  V --> S
```

- Position enters inside attention, not at the input.
- Only the query and the key are rotated.

## The idea in plain words

- Every language has many phrases that keep their meaning wherever they appear.
- The attention score between "daughter" and "called" should not depend on where the phrase sits.
- So RoPE removes the separate position vector and changes the attention score instead.
- A vector can be rotated without changing its length. The rotation angle can carry the position.
- When two rotated vectors are multiplied, the two angles combine into their difference. The difference is the distance.

## Worked example, step by step

- Added for this site.
- Use the 2-D vectors $q = (1.0, 0.5)$ and $k = (0.8, 0.6)$ with $\theta = 0.5$ radians per position.
- The query sits at $m = 3$ and the key at $n = 2$, so the gap is $n - m = -1$.

1. Score with no rotation: $1.0 \times 0.8 + 0.5 \times 0.6 = 0.8 + 0.3 = 1.1$.
2. Two helper numbers: the dot product $q \cdot k = 1.1$, and the cross term $q_x k_y - q_y k_x = 1.0 \times 0.6 - 0.5 \times 0.8 = 0.2$.
3. Rotate the query by $m\theta = 1.5$ and the key by $n\theta = 1.0$. The gap angle is $(n - m)\theta = -0.5$.
4. Closed form for the rotated score: $\text{dot} \cdot \cos(\text{gap angle}) - \text{cross} \cdot \sin(\text{gap angle})$.
5. With $\cos(-0.5) = 0.8776$ and $\sin(-0.5) = -0.4794$: $1.1 \times 0.8776 - 0.2 \times (-0.4794) = 0.9653 + 0.0959 = 1.0612$.
6. Move both tokens up by two places: $m = 5$, $n = 4$. The gap is still $-1$, so the score is still $1.0612$.

In words: the score depends on the gap, not on the places. The code below reproduces these numbers.

## Why absolute positions are not enough

- In the original transformer the position embedding is absolute. Whichever method is used, sinusoidal or learned, they are all absolute position embeddings.
- Example: "My daughter called her brother last night." and "Last night, my daughter called her brother." Both are valid English.
- In the first sentence "daughter" and "called" sit at positions 2 and 3. In the second they sit at positions 4 and 5.
- With absolute positions, the position embedding of each word differs between the two sentences.
- The meaning of "daughter called" does not change. The phrase means the same wherever it comes.
- Language has many such dependencies that are relative sequences of words, which we call phrases. Even outside phrases, "daughter called" keeps its meaning when its position changes.
- So the idea moves away from absolute positions. RoPE captures the relative distance: how many tokens apart two tokens are.
- For every token we want the relative position, not the absolute one.
- Attention is computed between pairs of words. We want attention between "daughter" and "called" whatever their absolute positions in the sentence.
- The original transformer adds the position embedding to the token embedding, then runs attention. Relative position embedding is a different category of algorithm.
- Earlier relative methods are skipped here. RoPE is the one that is popular today, and almost all current models have adopted it.
- Now there is no separate position embedding. There is just the token embedding.

The code below shows the contrast. The same two words, shifted along the sentence, get a different absolute-embedding score and an identical RoPE score.

## Rotating a vector

- A token embedding is a vector, so go back to linear algebra.
- Take a 2-D vector. It has a direction and a length, also called the magnitude.
- Rotate it by an angle $\theta$. The length is not changed, only the angle.
- In linear algebra the magnitude is preserved. In our terms, the meaning of the vector is preserved.
- That angle is what RoPE uses to carry position.

Rotating the point $(x, y)$ by $\theta$ gives the new point $(x', y')$:

$$
\begin{aligned}
x' &= x\cos\theta - y\sin\theta \\
y' &= x\sin\theta + y\cos\theta
\end{aligned}
$$

In words: the new $x$ mixes $x$ and $y$ with a cosine and a sine, and so does the new $y$.

- These two equations come from trigonometry. The derivation is skipped; a video on vector rotation is the place to see it.

<Infographic
  src="/img/bits-llm/s4-s21-4.png"
  alt="A point x, y and the point x prime, y prime obtained by turning it by the angle theta about the origin O."
  caption="The angle theta between the two arrows: the length stays the same"
/>

- The same two equations in matrix form:

$$
\begin{bmatrix} x' \\ y' \end{bmatrix} = \underbrace{\begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}}_{R(\theta)} \begin{bmatrix} x \\ y \end{bmatrix}
$$

In words: $R(\theta)$ holds the cosine and sine of the rotation angle $\theta$, and multiplying it by the vector turns the vector.

- Check it with pen and paper: multiply the matrix by the vector and the two equations come back.

<Infographic
  src="/img/bits-llm/s4-s21-3.png"
  alt="The rotation in matrix form: the column x prime, y prime equals R of theta times the column x, y, with R of theta having cos theta and minus sin theta in the first row and sin theta and cos theta in the second."
  caption="Right side: the rotation matrix R(theta), cosines on the diagonal, sines off it"
/>

- This rotation changes only the angle and not the length. That was for one vector.

## The dot-product property

- Take two vectors. Rotate the first by angle $a$ and the second by angle $b$. Then take their dot product.
- The result involves the rotation $R(b - a)$ only, where $a$ and $b$ are the angles the two vectors were rotated by.
- The derivation is skipped. This is the property RoPE uses.

<Infographic
  src="/img/bits-llm/s4-s21-2.png"
  alt="The identity R of a transposed times R of b equals R of b minus a."
  caption="Rotating by a and by b leaves only the difference b minus a"
/>


Written out, with $x$ and $y$ two vectors:

$$
\big(R(a)\,x\big)^{\top}\big(R(b)\,y\big) = x^{\top} R(b - a)\, y
$$

In words: turning one vector by $a$ and the other by $b$ is the same as turning only the second by the difference $b - a$.

Reader question: which two vectors in attention can use this?

- Rotate one vector by one angle, rotate another by a second angle.
- The two vectors are the query and the key.
- Self-attention has three vectors: query, key and value. The dot product is taken between query and key.
- So RoPE is a mechanism inside the attention mechanism.
- The query is rotated by one angle and the key by another, then their dot product is taken. That is the idea RoPE adopts.

Reader question: what is the advantage of this angular change? The rotation depends on position, so the position information is already encoded in the score.

## Query at position $m$, key at position $n$

- The attention score is the dot product of a query and a key.
- The query sits at position $m$ and the key at position $n$.
- In the first sentence: "daughter" at 2 and "called" at 3. In the second: "daughter" at 4 and "called" at 5.
- When "called" is the query, the earlier tokens are keys, and attention is computed between the query and each earlier token. So "called" at 3 attends to "daughter" at 2.
- We want to keep the relative distance. We are already calculating the attention between "daughter" and "called". Now the score itself changes.
- Rotate the query by the rotation matrix times the original query. The angle is $m\theta$, where $\theta$ is a fixed angle, a fixed frequency, and $m$ is the position of the query.
- Rotate the key the same way, with the angle $n\theta$ and $n$ the position of the key.
- Then take the dot product of the two rotated vectors. The rotation angle of each vector represents its absolute position.
- The rotated query is $R(m\theta)\,q$ and the rotated key is $R(n\theta)\,k$.
- After a few skipped steps of algebra, the product reduces to the original query transposed, a rotation matrix, and the original key:

<Infographic
  src="/img/bits-llm/s4-s22-1.png"
  alt="The equation: rotated query transposed times rotated key equals q transposed R of m theta transposed R of n theta k equals q transposed R of the quantity n minus m times theta k"
  caption="Read left to right: the two rotations merge into one rotation by (n - m) times theta"
/>


$$
\tilde{q}_m^{\top}\tilde{k}_n = q^{\top} R(m\theta)^{\top} R(n\theta)\, k = q^{\top} R\big((n - m)\theta\big)\, k
$$

In words: the two rotations merge into one rotation by the gap $(n - m)\theta$. The query and the key are variable; $\theta$ is fixed per pair; the matrix depends only on the position difference $n - m$.

- First example: positions 2 and 3, so the distance is 1. Second example: positions 4 and 5, so the distance is also 1.
- We are capturing the relative distance inside the dot product itself.
- This changes the attention mechanism itself. That is why RoPE appears inside attention in the architecture diagram: it is a modified attention mechanism.

:::note Correction
Each vector is rotated by an angle that encodes its own absolute position, and the product keeps only the difference. Both statements hold. The sign matters: the score uses $(n - m)\theta$ with $n$ the key and $m$ the query. A gap of $+1$ and a gap of $-1$ give different scores (see the code below).
:::

## Where RoPE sits in the attention block

- Start with the original token.
- Multiply it by the query, key and value projection matrices.
- Rotate only the query and the key, by $m\theta$ and $n\theta$.
- Then compute the attention score.
- The value vector is not rotated.

Reader question: why are values not rotated?

- The attention is computed between the query and the key.
- The score goes through softmax and becomes the attention weight.
- The value acts like the content that the weights mix.
- The position matters only in the query and key interaction, so that is where it is placed.
- We embed the relative distance between the query and the key, not the absolute position of either.
- Position is encoded where it matters most, not before and not after.

- RoPE was proposed in the RoFormer paper in 2021.
- It became popular in LLMs only in the last couple of years.
- The earlier LLMs did not use RoPE embeddings.

## A 16-dimension token, two heads, and pairs

The maths is heavy, so only the high-level picture is kept. The aim is the intuition, not memorising the maths.

<Infographic
  src="/img/bits-llm/s4-s24-1.png"
  alt="The token fox goes through an embedding lookup to give a token embedding of 16 features, then through earlier blocks that keep the size, to give a hidden state of 16 features"
  caption="The vector keeps its size, so the pairing can be applied at any layer"
/>

<Infographic
  src="/img/bits-llm/s4-s25-1.png"
  alt="The hidden state of 16 features goes into two learned 16 by 16 matrices, W Q and W K. Each gives a 16-feature vector that is reshaped into two heads of 8 features."
  caption="Left query, right key: both are reshaped into 2 heads of 8 features, and the values do not change"
/>


1. A token has a 16-dimension embedding.
2. Transformer blocks keep the size, so the hidden state is also 16 dimensions. It can be called features or the hidden state.
3. The embedding is multiplied by the query projection and by the key projection. Both are $16 \times 16$. This gives a query $q$ and a key $k$, each of 16 dimensions.
4. Multi-head attention divides each into heads. For simplicity use two heads.
5. The first 8 features go to head 0. The next 8 go to head 1. This is how features are spread across heads.
6. The same happens to the key.
7. RoPE is applied per head. Each head is an independent entity and processes the token independently. What follows for head 0 repeats for every head, and for the keys too.
8. Head 0 has 8 features. Split them into a first half and a second half.
9. Take a pair: the first feature of the first half with the first feature of the second half. Name the first half $A_0, A_1, A_2, A_3$ and the second half $B_0, B_1, B_2, B_3$.
10. The pairs are $(A_0, B_0)$, $(A_1, B_1)$, $(A_2, B_2)$, $(A_3, B_3)$. This is done for every query, every key and every head.

<Infographic
  src="/img/bits-llm/s4-s26-1.png"
  alt="A query head with eight numbers split into two halves, and the four pairs formed by taking the number at the same place in each half"
  caption="Pair i takes the i-th number of the first half and the i-th of the second half. The figure's lowercase a and b are the A and B of the text"
/>


```mermaid
flowchart TD
  X["token embedding<br/>16 features"] --> Q["q = 16 features"]
  Q --> H0["head 0: 8 features"]
  Q --> H1["head 1: 8 features"]
  H0 --> A["first half A0 A1 A2 A3"]
  H0 --> B["second half B0 B1 B2 B3"]
  A --> PR["pairs (A0,B0) (A1,B1)<br/>(A2,B2) (A3,B3)"]
  B --> PR
  PR --> RT["each pair rotated by<br/>m x its own theta"]
```

- Each pair becomes one 2-D vector. Rotate it.
- Pair $(A_0, B_0)$ becomes $(A_0', B_0')$. These are the same equations as the 2-D rotation above.
- $A_1, B_1$ rotate together, $A_2, B_2$ together, $A_3, B_3$ together.
- The angle of pair $i$ is $m\theta_i$, where $\theta_i$ is the frequency of that pair and $m$ is the position of the query.
- The rotated query is then dotted with the rotated key. The result already holds the relative position inside the attention.

<Infographic
  src="/img/bits-llm/s4-s27-1.png"
  alt="Pair 0 of a query, the point a0, b0, is rotated by the angle phi equal to m times theta 0 to give a0 prime, b0 prime, written back into the original slots. Below, q prime dot k prime is the unscaled attention score."
  caption="One pair, one angle: m times theta for that pair. Different pairs use different theta values"
/>


:::note Added for this site
The paper pairs neighbouring features, $(x_1, x_2)$, $(x_3, x_4)$ and so on. The pairing above, feature $i$ with feature $i + 4$, is the half-and-half split many implementations use. The two differ only by a reordering of features, and the score property is the same. The code uses the half-and-half split.
:::

## Different frequency for each pair

Reader question: is $m$ the same for all pairs of one query, and is the angle the same?

- $m$ is the position of the query, and it is the same for every pair of that query.
- $\theta_0$ is different from $\theta_1$, $\theta_2$ and $\theta_3$. The pairs have different frequencies.
- So the angle $m\theta_i$ differs from pair to pair, although $m$ is the same.
- How the thetas are calculated is related to the sinusoidal embedding. That part was skipped.
- Together this builds a giant rotation matrix. The matrix was skipped too.
- The thetas are called the pair frequencies.

:::note Added for this site
The common choice, from the RoFormer paper, is $\theta_i = 10000^{-2i/d}$ with $d$ the head size and $i = 0, 1, \dots, d/2 - 1$. For a head of 8 features this gives $1, 0.1, 0.01, 0.001$ (printed below). The first pair turns fast and the last turns slowly. The paper writes the exponent as $2(i-1)/d$ with $i$ counting from 1, which gives the same set of values as $2i/d$ counting from 0.
:::

## Every head, query and key

- Everything is done for every head. Every vector is rotated.
- Head 0's key and head 1's key are separate. Head 0's query and head 1's query are separate.
- The original query is divided into several heads, so these are independent queries and independent keys.
- For head 0 and head 1, keys and queries are independent. That is the multi-head idea.
- A recent article explains this in detail with the maths. The picture above is enough to understand RoPE.

Reader question: does the key use the same $\theta$ as the query, with $n$ in place of $m$?

:::note Correction
The key uses the same frequencies $\theta_i$ as the query. Only the position changes: the query's angle is $m\theta_i$ and the key's angle is $n\theta_i$. The RoFormer paper (opened 2026-11-28) writes one rotation matrix for both, $f_{q,k}(x_m, m) = R_{\Theta,m} W_{q,k} x_m$, and sets the frequency set of the query equal to that of the key. Only the learned projections $W_q$ and $W_k$ differ. This also has to hold for the merge to work: the product $R(m\theta)^{\top}R(n\theta)$ reduces to $R((n-m)\theta)$ only if both rotations use the same $\theta$.
:::

## Why many models adopted RoPE

- Position is placed in the attention itself. The score uses relative positions, not absolute ones.
- The rotation algebra is the thing being exploited.
- Position is encoded where it matters most, in the query and key interaction.
- Long-context behaviour is the other advantage.

### Long-context behaviour

- Training is staged. A model is first trained on 4K tokens, then 8K, then 32K and so on.
- With absolute position embeddings, a 4K model has a position table of only 4K positions.
- To process 8K together, the table has to grow. That needs a lot of change and makes training for a new context length difficult.
- With RoPE the long-context behaviour is simple. There is no table to grow.
- That is the reason models that use RoPE can tolerate longer contexts, and why their training is staged.
- Llama 3 8B is an example of a model that uses RoPE.

<Infographic
  src="/img/bits-llm/s4-s28-1.png"
  alt="Architecture of Llama 3 8B: 32 repeated blocks of RMSNorm, grouped-query attention with RoPE, RMSNorm and a feed-forward layer, with a context length of 8192 tokens and 32 heads."
  caption="Left of the attention box: RoPE is applied inside attention in every one of the 32 blocks"
/>


:::note Added for this site
Simple does not mean free. Angles larger than any seen in training can still hurt quality, so models that stretch their context also adjust the frequencies and train further. The code shows only that RoPE has no table to resize.
:::

## NoPE layers and other variants

- There are other design choices. One is no position embedding at all.
- Many models use a hybrid architecture. In some layers RoPE is added, and in other layers no position embedding is added. These are called NoPE layers.
- Example: Llama 4 adds no positional information in every 4th layer. That is a NoPE layer.
- SmolLM3 does the same. Other models also have NoPE layers in between.
- The idea is that position can be inferred from the causal mask. This is for better length generalisation.
- So NoPE and RoPE hybrids exist. Each component can be skipped in any layer. The model's design or technical report says which layers.
- RoPE can likewise be skipped in any of the layers, and some models do.

Reader question: with no position embedding, how does the layer know the order?

- A causal language model already has some position inside it.
- Each query attends to all the past keys only, so some amount of position is already built in.
- The designers said: the causal model carries position, so skip the encoding in some layers.
- They ran experiments and it worked well.
- RoPE also complicates training, so they skip it in some layers.
- The aim is to optimise every component. Not every component is needed in every layer.
- The papers give the rationale where it is published.

### iRoPE

Reader question: what is iRoPE?

- It is a variant. The basic RoPE is the mechanism proposed in the RoFormer paper.
- In nearly every paper the authors vary this RoPE a little. Llama 4 calls its version iRoPE; see the Llama 4 report for details.
- What changes can differ: sometimes the frequencies, sometimes other parts.

:::note Correction
Both Llama 4 and SmolLM3 have NoPE layers. The model name is SmolLM3. Llama 4 is also the model whose RoPE variant is called iRoPE.
:::

### The MLA remark

- DeepSeek uses multi-head latent attention (MLA).
- It is very difficult to put RoPE into that attention, so DeepSeek made its own version of RoPE. The mathematics is complex.
- "Latent" means a hidden variable. MLA is also complex and is taken later in the course.

## Summary of the architecture part

- The attention block covers self-attention, which all decoder blocks use, and cross-attention, which is the encoder-decoder attention.
- Self-attention itself has variants: multi-head, latent and other attention mechanisms, taken later.
- That closes the architecture details: training, building blocks, fine-tuning, transformer architectures, and the components found in most current LLMs.

## Code you can run

- Run each block separately with numpy 2.5.5.
- All four ran on 2026-11-28 and take under a second.
- Nothing needs a download.

First, the 2-D check from the worked example: rotate the query by $m\theta$ and the key by $n\theta$ for several pairs and confirm that the score depends only on $n - m$.

```python
import numpy as np

def rotate(vec, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([vec[0] * c - vec[1] * s, vec[0] * s + vec[1] * c])

q = np.array([1.0, 0.5])
k = np.array([0.8, 0.6])
theta = 0.5
print("plain q . k:", round(float(q @ k), 4))
print("length of q before and after rotating by 1.5:", round(float(np.linalg.norm(q)), 4), round(float(np.linalg.norm(rotate(q, 1.5))), 4))
print()
print(" m  n  n-m   rotated score")
for m, n in [(3, 2), (5, 4), (10, 9), (0, -1), (2, 3), (5, 3), (0, 5), (7, 12)]:
    score = rotate(q, m * theta) @ rotate(k, n * theta)
    print(f"{m:>2} {n:>2} {n - m:>4}   {score:.6f}")

dot = q @ k
cross = q[0] * k[1] - q[1] * k[0]
for gap in (-1, 1, 5):
    print("closed form, gap", gap, ":", round(float(dot * np.cos(gap * theta) - cross * np.sin(gap * theta)), 6))

spread = [rotate(q, m * theta) @ rotate(k, (m + 3) * theta) for m in range(10)]
print("spread over ten pairs with n-m=3:", f"{np.ptp(spread):.1e}")

for t in (1.0, 0.1):
    print("theta", t, "m=3 n=2:", round(float(rotate(q, 3 * t) @ rotate(k, 2 * t)), 6))
print("m=n=4, theta 0.5:", round(float(rotate(q, 4 * theta) @ rotate(k, 4 * theta)), 6))
```

Output:

```text
plain q . k: 1.1
length of q before and after rotating by 1.5: 1.118 1.118

 m  n  n-m   rotated score
 3  2   -1   1.061226
 5  4   -1   1.061226
10  9   -1   1.061226
 0 -1   -1   1.061226
 2  3    1   0.869456
 5  3   -2   0.762627
 0  5    5   -1.000952
 7 12    5   -1.000952
closed form, gap -1 : 1.061226
closed form, gap 1 : 0.869456
closed form, gap 5 : -1.000952
spread over ten pairs with n-m=3: 1.8e-16
theta 1.0 m=3 n=2: 0.762627
theta 0.1 m=3 n=2: 1.114471
m=n=4, theta 0.5: 1.1
```

**Reading the output.**

- The length of $q$ is 1.118 before and after the rotation. Rotation does not change length.
- The score for the gap $-1$ is $1.061226$ at (3, 2), (5, 4), (10, 9) and (0, -1). That equals the hand value $1.0612$.
- The gap $+1$ gives $0.869456$, a different number. The sign of the gap matters: the key before the query is not like the key after it.
- A gap of 5 gives $-1.000952$ for both (0, 5) and (7, 12).
- The spread over ten pairs with the same gap is $1.8 \times 10^{-16}$, which is rounding error. A wrong rotation, for example angles applied to the wrong vector, would show a visible spread here.
- With the same position for query and key ($m = n$) the score is the plain $1.1$: the two rotations cancel.

**Line by line.**

- `rotate` writes $R(\text{angle})\,\text{vec}$ as the two trigonometric equations.
- `dot` and `cross` are the two helper numbers of step 2 of the worked example. The closed form uses a minus before the sine, matching $q^{\top}R(\varphi)k$.
- `np.ptp` is the largest value minus the smallest, which measures how much the score moves.

Second, the contrast that opens the chapter. We add a sinusoidal position vector to the embeddings before the query and key projections (the absolute way) and compare it with RoPE for the same two words moved along the sentence.

```python
import numpy as np

rng = np.random.default_rng(3)
d = 8
half = d // 2
freq = 10000.0 ** (-2 * np.arange(half) / d)
daughter = rng.standard_normal(d)
called = rng.standard_normal(d)
W_q = rng.standard_normal((d, d)) / 3
W_k = rng.standard_normal((d, d)) / 3

def sinusoidal(pos):
    ang = pos * freq
    return np.concatenate([np.sin(ang), np.cos(ang)])

def rope(vec, pos):
    a, b = vec[:half], vec[half:]
    ang = pos * freq
    return np.concatenate([a * np.cos(ang) - b * np.sin(ang), a * np.sin(ang) + b * np.cos(ang)])

print("positions (daughter, called)   absolute   RoPE")
for pd, pc in [(2, 3), (4, 5), (9, 10), (30, 31)]:
    q = W_q @ (called + sinusoidal(pc))
    k = W_k @ (daughter + sinusoidal(pd))
    absolute = q @ k
    r = rope(W_q @ called, pc) @ rope(W_k @ daughter, pd)
    print(f"        ({pd:>2}, {pc:>2})             {absolute:8.4f}  {r:8.4f}")
```

Output:

```text
positions (daughter, called)   absolute   RoPE
        ( 2,  3)               3.1668    4.7880
        ( 4,  5)               4.2798    4.7880
        ( 9, 10)               4.8009    4.7880
        (30, 31)              -0.6287    4.7880
```

**Reading the output.**

- The same two words at a gap of 1 get four different absolute scores: $3.1668$, $4.2798$, $4.8009$ and $-0.6287$. The phrase "daughter called" is scored differently depending on where it sits.
- RoPE gives $4.7880$ every time.
- The absolute column sits near the RoPE value at positions 9 and 10 only by chance. Nothing in the absolute scheme makes it do so.
- The random weights make the exact numbers meaningless. The pattern, constant against varying, is the result.

**Line by line.**

- `sinusoidal` is the added position vector. It is added to the embedding before the projection.
- `rope` rotates the already projected vector. The embedding itself is unchanged.

Third, the 16-dimension token with two heads and the four pairs $A_0 \dots A_3$, $B_0 \dots B_3$.

```python
import numpy as np

rng = np.random.default_rng(0)
d_model, n_heads = 16, 2
d_head = d_model // n_heads
half = d_head // 2

x = rng.standard_normal(d_model)
W_q = rng.standard_normal((d_model, d_model)) / 4
q = W_q @ x
print("token embedding features:", d_model, "query features:", q.shape[0])

heads = q.reshape(n_heads, d_head)
print("head 0 features:", np.round(heads[0], 3))

A = heads[:, :half]
B = heads[:, half:]
print("head 0 A0..A3:", np.round(A[0], 3))
print("head 0 B0..B3:", np.round(B[0], 3))

i = np.arange(half)
freq = 10000.0 ** (-2 * i / d_head)
print("frequencies theta_i for i=0..3:", np.round(freq, 4))

m = 5
angle = m * freq
print("angles m*theta_i for m=5:", np.round(angle, 4))

A_rot = A * np.cos(angle) - B * np.sin(angle)
B_rot = A * np.sin(angle) + B * np.cos(angle)
rot = np.concatenate([A_rot, B_rot], axis=1).reshape(-1)
print("length before:", round(float(np.linalg.norm(q)), 6), "after:", round(float(np.linalg.norm(rot)), 6))
print("pair 0 of head 0:", np.round([A[0,0], B[0,0]], 4), "->", np.round([A_rot[0,0], B_rot[0,0]], 4))
print("pair 3 of head 0 moved by only", round(float(angle[3]), 4), "rad:", np.round([A[0,3], B[0,3]], 4), "->", np.round([A_rot[0,3], B_rot[0,3]], 4))
```

Output:

```text
token embedding features: 16 query features: 16
head 0 features: [ 0.618 -0.703 -0.479 -0.125  0.346  1.304  0.593 -0.466]
head 0 A0..A3: [ 0.618 -0.703 -0.479 -0.125]
head 0 B0..B3: [ 0.346  1.304  0.593 -0.466]
frequencies theta_i for i=0..3: [1.    0.1   0.01  0.001]
angles m*theta_i for m=5: [5.    0.5   0.05  0.005]
length before: 3.41832 after: 3.41832
pair 0 of head 0: [0.6181 0.3464] -> [ 0.5076 -0.4944]
pair 3 of head 0 moved by only 0.005 rad: [-0.1253 -0.4658] -> [-0.123  -0.4664]
```

**Reading the output.**

- The 16-feature embedding gives a 16-feature query. `reshape(2, 8)` gives two heads of 8, and the head splits into $A_0 \dots A_3$ and $B_0 \dots B_3$.
- The four frequencies are $1, 0.1, 0.01, 0.001$. At position 5 the four pairs turn by $5, 0.5, 0.05, 0.005$ radians.
- Pair 0 turns a lot: $(0.6181, 0.3464)$ becomes $(0.5076, -0.4944)$. Check by hand: $0.6181 \cos 5 - 0.3464 \sin 5 = 0.1753 + 0.3322 = 0.5075$.
- Pair 3 hardly moves: $(-0.1253, -0.4658)$ becomes $(-0.123, -0.4664)$.
- The vector length is $3.41832$ before and after. Only angles change.

**Line by line.**

- `heads[:, :half]` takes the first half of each head, the $A$ values, and `heads[:, half:]` the $B$ values.
- `10000.0 ** (-2 * i / d_head)` is the added frequency formula with $d$ equal to the head size, 8.
- `angle` has shape of 4 and broadcasts over both heads, so both heads use the same four frequencies at the same position.

Fourth, the full per-pair rotation applied to a query and a key of two heads, tested over many positions, with the value left alone.

```python
import numpy as np

rng = np.random.default_rng(1)
n_heads, d_head = 2, 8
half = d_head // 2
freq = 10000.0 ** (-2 * np.arange(half) / d_head)

def rope(vec, pos):
    h = vec.reshape(n_heads, d_head)
    A, B = h[:, :half], h[:, half:]
    ang = pos * freq
    out_a = A * np.cos(ang) - B * np.sin(ang)
    out_b = A * np.sin(ang) + B * np.cos(ang)
    return np.concatenate([out_a, out_b], axis=1).reshape(-1)

q = rng.standard_normal(n_heads * d_head)
k = rng.standard_normal(n_heads * d_head)

print("plain score:", round(float(q @ k), 6))
print(" m   n  n-m   RoPE score")
for m, n in [(2, 3), (4, 5), (10, 11), (100, 101), (1000, 1001), (7, 5), (50, 45)]:
    print(f"{m:>4} {n:>4} {n - m:>3}   {rope(q, m) @ rope(k, n):.6f}")

diffs = []
for gap in range(-6, 7):
    vals = [rope(q, m) @ rope(k, m + gap) for m in range(0, 400, 7)]
    diffs.append(max(vals) - min(vals))
print("largest spread over positions at a fixed gap:", f"{max(diffs):.2e}")

scores = [rope(q, 0) @ rope(k, n) for n in [0, 1, 2, 5, 20, 100, 1000]]
print("score of q at 0 against k at n=0,1,2,5,20,100,1000:", np.round(scores, 3))
```

Output:

```text
plain score: -4.034789
 m   n  n-m   RoPE score
   2    3   1   -1.834852
   4    5   1   -1.834852
  10   11   1   -1.834852
 100  101   1   -1.834852
1000 1001   1   -1.834852
   7    5  -2   -4.268410
  50   45  -5   -1.409395
largest spread over positions at a fixed gap: 6.22e-15
score of q at 0 against k at n=0,1,2,5,20,100,1000: [-4.035 -1.835 -0.577 -4.81   0.146 -2.223  2.928]
```

**Reading the output.**

- A gap of 1 gives $-1.834852$ at positions 2 and 3 and also at 1000 and 1001.
- Over 13 gaps from $-6$ to $6$ and 58 starting positions each, the largest spread is $6.2 \times 10^{-15}$. The property holds at every position tested, for both heads at once.
- When $m = n = 0$ the score is the plain score, $-4.035$. All rotations are zero.
- Surprise: the score does not shrink steadily as the gap grows. It goes $-1.835, -0.577, -4.81, 0.146, -2.223, 2.928$. This is random data, and the pairs with slow frequencies barely turn in 1000 steps. A smooth fall with distance is not guaranteed for random queries and keys. It is a statement about the frequencies, not about every vector.
- There is no position table. Position 1000 was used without any resizing.

**Line by line.**

- `rope` rotates both heads at once. The same `freq` is used for the query and the key, as the Correction note requires.
- `rope(k, m + gap)` fixes the gap and slides the start position. The sweep is the numerical proof of the property.
- The value vector never appears: only $q$ and $k$ are rotated.

## The lab

- Added for this site.
- `BitsRopeLab` shows the 2-D query $q = (1.0, 0.5)$ and key $k = (0.8, 0.6)$ on a unit circle.
- Its defaults are $m = 3$, $n = 2$ and $\theta = 0.5$, so it opens at the score $1.0612$ printed above.

<BitsRopeLab />

**What each control does.**

- **Query position m (0 to 12):** turns the query to $m\theta$.
- **Key position n (0 to 12):** turns the key to $n\theta$.
- **Theta (0.1 to 1.0):** the angle added per position step.
- **Animate:** sweeps $n$ so the score changes while the gap changes.
- **Show absolute-embedding comparison:** shows the contrast with an absolute scheme.
- **Frequency view:** four pairs with $\theta_i = 10000^{-2i/8}$ for $i = 0..3$, the common choice (added).

**Try it yourself.** All numbers come from the Python block above.

1. Keep $\theta = 0.5$. Set $m = 3$, $n = 2$, then $m = 5$, $n = 4$. Both give $1.0612$ for the score after rotation. Both gaps are $-1$, and only the gap enters the score. Before rotation the score is $1.1$ throughout.
2. Set $m = 3$, $n = 2$ and raise $\theta$ to $1.0$. The score falls to $0.7626$. The gap angle is now $-1.0$ instead of $-0.5$, so the key sits further from the query direction. Lower $\theta$ to $0.1$ and the score rises to $1.1145$, near the plain $1.1$.
3. Set $m = 4$, $n = 4$. The score returns to exactly $1.1$ for every $\theta$. With equal positions the two rotations cancel. Then set $m = 0$, $n = 5$ and see $-1.0010$. The gap of 5 turns the key by $2.5$ radians against the query.

## Common mistakes

- **Rotating the value as well.** It feels complete: "position should be everywhere". The value carries content. Position acts through the query and key score, so leave the value alone.
- **Thinking RoPE adds a vector to the embedding.** It feels like the old scheme. RoPE adds nothing at the input; it rotates the query and key after their projections.
- **Using one angle for every pair of features.** It feels simpler. Each pair has its own frequency $\theta_i$. Only $m$ is shared by the pairs of one query.
- **Giving the key a different frequency set from the query.** The merge into $R((n - m)\theta)$ needs the same $\theta$ for both. Only the positions differ.
- **Reading "NoPE" as "the model cannot tell order".** It feels logical. The causal mask already gives each query a view of the past only, so some order information survives.

## Practice questions

:::note Added for this site
The questions below were written for this site. They are not from the class.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Why is "daughter called" a problem for absolute position embeddings?</summary>

- The phrase sits at positions 2 and 3 in one sentence and 4 and 5 in another.
- Each word gets a different position embedding, so the score for the pair changes although the meaning does not.
- RoPE gives the same score because the gap is 1 in both.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which vectors does RoPE rotate, and which does it leave alone?</summary>

- It rotates the query and the key.
- It leaves the value alone.
- Position is needed in the query and key interaction that forms the attention weights, and the value carries content.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> A query at position 6 and a key at position 4 use $\theta = 0.5$. What is the gap angle?</summary>

The gap is $n - m = 4 - 6 = -2$, so the gap angle is $-2 \times 0.5 = -1.0$ radians. The score is the same for any query and key positions that are two apart with the key first.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> With $q = (1.0, 0.5)$, $k = (0.8, 0.6)$ and $\theta = 0.5$, compute the score for $m = 5$, $n = 3$.</summary>

- The gap is $-2$ and the gap angle is $-1.0$.
- The dot is $1.1$ and the cross term is $0.2$.
- The score is $1.1\cos(-1) - 0.2\sin(-1) = 1.1 \times 0.5403 + 0.2 \times 0.8415 = 0.5943 + 0.1683 = 0.7626$.
- The code prints $0.762627$.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A head has 8 features. Name the pairs and say how many different frequencies there are.</summary>

- Split into $A_0..A_3$ and $B_0..B_3$.
- The pairs are $(A_0, B_0)$ to $(A_3, B_3)$, four pairs and four frequencies, $\theta_0$ to $\theta_3$.
- All four pairs of one query share the position $m$, so the angles $m\theta_i$ differ only through $\theta_i$.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Why does the merge of $R(m\theta)^{\top}R(n\theta)$ into $R((n-m)\theta)$ need the same $\theta$ for query and key?</summary>

- Rotations with the same base angle add and subtract.
- $R(a)^{\top}R(b) = R(b - a)$.
- If the query used $\theta_q$ and the key $\theta_k$, the result would be a rotation by $n\theta_k - m\theta_q$, which depends on both positions and not only on the gap.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Why is a model with RoPE easier to train on a longer context than one with a learned absolute table?</summary>

- A learned table has one row per position.
- A longer context needs new rows, which have no trained values.
- RoPE has no table: the angle for any position is just $m\theta_i$.
- The model still sees angles it never met in training, so staged training and frequency adjustments are used, but nothing has to be resized.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> How can a NoPE layer know about order at all?</summary>

- The causal mask lets each query attend only to earlier keys.
- A token at position 5 sees five keys and a token at position 50 sees fifty.
- That count is a form of position information.
- Layers that keep RoPE supply the finer relative distances.

</details>

## Go deeper

- RoFormer: Enhanced Transformer with Rotary Position Embedding, Su et al., arXiv 2104.09864. Opened 2026-11-28 (HTML version 5): Sections 3.2 to 3.4 give the rotation matrix, the frequencies and the same-$\Theta$ statement.
- A recent article on RoPE with 16-dimension diagrams, and a video on vector rotation. Not opened for this chapter.
- Sebastian Raschka, the architecture comparison and the position-embedding article. Not opened for this chapter.

## Check yourself

- I can explain, with the daughter and call example, why absolute positions miss relative distance.
- I can write the 2-D rotation equations and the rotation matrix.
- I can show that the rotated query and key give a score that depends only on $n - m$.
- I can say that the key uses the same frequencies as the query, and that the value is not rotated.
- I can pair the features of a head into $(A_i, B_i)$ and say why every pair has its own frequency.
- I can say what a NoPE layer is and why RoPE helps long-context training.

## Where to go next

Next: [Autoregressive generation and prompt templates](/docs/bits/llm-for-gen-ai/session-5/autoregressive-generation), where the finished model is used to generate text. Related: [Mixture of experts](/docs/bits/llm-for-gen-ai/session-5/mixture-of-experts), the other architecture topic of this class, and [Attention and multi-head review](/docs/bits/llm-for-gen-ai/session-4/attention-and-multi-head-review) for the query and key that RoPE rotates.
