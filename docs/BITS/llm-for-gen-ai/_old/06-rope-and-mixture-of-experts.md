---
id: bits-llm-s4-rope-moe
title: "Rotary position embedding and mixture of experts"
sidebar_label: "6 · RoPE and mixture of experts"
sidebar_position: 6
slug: /bits/llm-for-gen-ai/session-4/rope-and-mixture-of-experts
description: "How RoPE rotates queries and keys so attention depends only on relative distance, and how a mixture-of-experts layer replaces one feed-forward layer with many experts and a router so a model holds hundreds of billions of parameters but runs only a few billion per token."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS AIMLCZG536, Module 3 (LLM architecture)

:::note Not covered yet in class
This whole chapter follows the course slides. The recording of the session stopped before RoPE and mixture of experts, and both were deferred to the next session. The chapter will be matched to the recording, statement by statement, once that recording exists. Until then it holds the slide content, explained and run, and nothing here is a record of what was said aloud.
:::

**In one line.** RoPE puts position into attention by rotating each query and key by an angle that grows with its position, so the score depends only on how far apart two tokens are, and a mixture of experts replaces the one feed-forward layer with many, of which a router lets each token use only a few.

:::tip Before you start

- Queries, keys and attention scores ([Attention and multi-head review](/docs/bits/llm-for-gen-ai/session-4/attention-and-multi-head-review)).
- Why a model needs position information, and the sinusoidal encoding ([Layer norm and feed-forward](/docs/bits/llm-for-gen-ai/session-4/layer-norm-and-feed-forward)).
- The gated feed-forward layer, SwiGLU ([Activations and gated FFN](/docs/bits/llm-for-gen-ai/session-4/activations-and-gated-ffn)).

Reading time: about 45 minutes. After this chapter you can:

- explain why rotating queries and keys makes the attention score depend only on the distance between tokens;
- say where RoPE is applied (queries and keys, never values, in every layer) and what NoPE layers are;
- explain what a router, top-k, capacity and an auxiliary loss do in a mixture-of-experts layer;
- tell active parameters from total parameters, and say which one drives memory and which drives speed.

:::

## In 30 seconds

A clock hand points to a time. Turn two clock hands by different amounts, and the angle between them is the difference of the two turns, whatever the starting position. RoPE uses exactly that: each token turns its query and key by an amount set by its place in the sentence, so the attention score "sees" only the gap between two tokens. A mixture of experts is a hospital with many specialist doctors and one receptionist. The receptionist (the router) sends each patient (token) to the two or three doctors that fit, so the hospital can employ hundreds of doctors but each patient meets only a few.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| RoPE | Rotary position embedding: rotate query and key by an angle set by position | Position 3 turns by $3\theta$ |
| Relative position | The distance between two tokens, not where either one sits | Positions 2 and 3 are 1 apart |
| $\theta$ | The fixed angle per position step; not learned | $\theta = 0.3$ radians |
| NoPE | A layer with no position encoding; position comes from the causal mask | Every 4th layer in Llama 4 |
| Expert | One feed-forward network inside a mixture-of-experts layer | A full SwiGLU layer |
| Router | A small network that scores the experts for each token | Probabilities such as 0.45, 0.19, 0.05, 0.31 |
| Top-k | Send each token to the k best-scoring experts | Mixtral: k = 2 |
| Active parameters | The parameters used for one token | 13B of 47B in Mixtral |
| Auxiliary loss | A training penalty that grows when the router overloads a few experts | Pushes tokens to spread out |
| Shared expert | An expert every token always uses | DeepSeek-V3 has 1 |

## Part 1. Rotary position embedding (RoPE)

### Why absolute positions are not enough

- **Absolute encodings add a position vector to each token: "I am at position k".** The distance between two tokens is never represented directly.
- **RoPE's idea: each pair of tokens should implicitly know "we are k tokens apart".**
- **Attention between "daughter" and "called" should be unchanged when the whole sentence is shifted.**
- **Linguistic motivation.** Many dependencies, such as adjective and noun, pronoun and the word it refers to, or verb and subject, are relative. They are not tied to a fixed absolute position.
- **Rotation captures relative distance.**

The example sentence is "last night, my daughter called her brother", numbered from "my" = 1 to "night" = 7. "Daughter" and "called" sit at positions 2 and 3, a distance of 1. "Her" and "brother" sit at positions 4 and 5, also a distance of 1. A model with relative information treats those two pairs alike.

```mermaid
flowchart LR
  A["Absolute encoding<br/>add position vector<br/>to the input"] --> B["Score depends on<br/>both positions"]
  C["RoPE<br/>rotate q and k<br/>inside attention"] --> D["Score depends on<br/>the distance only"]
```

### The rotation fact

In basic trigonometry, rotating a point $(x, y)$ around the origin in 2D by an angle $\theta$ gives

$$
\begin{aligned}
x' &= x \cos\theta - y \sin\theta \\
y' &= x \sin\theta + y \cos\theta
\end{aligned}
$$

In matrix form, with $R(\theta)$ the rotation matrix:

$$
\begin{bmatrix} x' \\ y' \end{bmatrix} = \underbrace{\begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}}_{R(\theta)} \begin{bmatrix} x \\ y \end{bmatrix}
$$

In words: a rotation turns the point and leaves its distance from the origin alone.

- **Rotation changes only the angle, never the length.**
- **Key property: rotate one vector by $a$ and another by $b$, and their dot product depends only on $b - a$.**
- **RoPE exploits exactly this property.**
- **RoPE uses the token's position to rotate its query and key vectors before their dot product. The value vectors bypass this rotation.**

<Infographic
  src="/img/bits-llm/s4-s22-1.png"
  alt="The equation: rotated query transposed times rotated key equals q transposed R of m theta transposed R of n theta k equals q transposed R of the quantity n minus m times theta k"
  caption="Read left to right: the two rotations merge into one rotation by (n - m) times theta"
/>

For a query at position $m$ and a key at position $n$, multiply each by a rotation set by its position:

$$
\tilde{q}_m^{\top} \tilde{k}_n = q_m^{\top} R(m\theta)^{\top} R(n\theta)\, k_n = q_m^{\top} R\big((n-m)\theta\big)\, k_n
$$

In words: turning the query by $m\theta$ and the key by $n\theta$ is the same as turning the key alone by the gap $(n-m)\theta$. Here $m$ is the position of the query token, $n$ the position of the key token, and $\theta$ the fixed rotation angle for one position step, which is not learned. Example from the slide: "called" at $m = 3$ attending to "daughter" at $n = 2$ gives an offset $n - m = -1$.

### Worked example by hand

Take $q = (1, 2)$, $k = (0.5, -1)$ and $\theta = 0.3$ radians. Without rotation the score is $1 \cdot 0.5 + 2 \cdot (-1) = -1.5$. With RoPE, put the query at $m = 2$ and the key at $n = 3$, so the gap is 1. By the rule above the score equals $q^{\top} R(0.3)\, k$. Since $\cos 0.3 = 0.9553$ and $\sin 0.3 = 0.2955$:

$$
R(0.3)\,k = \begin{bmatrix} 0.9553 & -0.2955 \\ 0.2955 & 0.9553 \end{bmatrix}\begin{bmatrix} 0.5 \\ -1 \end{bmatrix} = \begin{bmatrix} 0.4777 + 0.2955 \\ 0.1478 - 0.9553 \end{bmatrix} = \begin{bmatrix} 0.7732 \\ -0.8075 \end{bmatrix}
$$

$$
q^{\top} R(0.3)\,k = 1 \cdot 0.7732 + 2 \cdot (-0.8075) = -0.8418
$$

In words: the same two vectors give $-0.8418$ at any positions that are one apart, and $-1.5$ with no rotation. The code below prints $-0.841964$ for the pairs (2, 3), (4, 5), (10, 11) and (0, 1).

### Where RoPE sits

```mermaid
flowchart TD
  T1["token m"] --> WQ["W_Q gives q"] --> RQ["rotate by m times theta"]
  T2["token n"] --> WK["W_K gives k"] --> RK["rotate by n times theta"]
  T2 --> WV["W_V gives v<br/>no rotation"]
  RQ --> S["score q . k"]
  RK --> S
  S --> SM["softmax"]
  SM --> O["weighted sum of v"]
  WV --> O
```

- **Applied to the query and key only, never to the value.** Position decides who attends to whom. Values carry content.
- **Applied after the query and key projections, in every layer and every head.**
- **No learned parameters.** The angles are fixed by position and by `rope_theta`, a base number in the model's configuration.
- **Nothing is added at the input embedding.** This is unlike the sinusoidal encoding of the original Transformer or the learned encodings of GPT-2 and BERT.
- **Introduced in RoFormer (Su et al., 2021).**

### How the features are paired

A query or key has many numbers, so the rotation works on pairs of them. Follow one token, "fox", at position $m$, with 16 features. Transformer blocks keep the embedding size, so the hidden state still has 16 features.

<Infographic
  src="/img/bits-llm/s4-s24-1.png"
  alt="The token fox goes through an embedding lookup to give a token embedding of 16 features, then through earlier blocks that keep the size, to give a hidden state of 16 features"
  caption="The vector keeps its size, so the pairing can be applied at any layer"
/>

One query head with 8 features is split into a first half (1 to 4) and a second half (5 to 8). Pair the numbers at the same place in each half: (1, 5), (2, 6), (3, 7), (4, 8). The same pairing is applied independently to every query and key head at every token position.

<Infographic
  src="/img/bits-llm/s4-s26-1.png"
  alt="A query head with eight numbers split into two halves, and the four pairs formed by taking the number at the same place in each half"
  caption="Pair i takes the i-th number of the first half and the i-th of the second half"
/>

Each pair is a point in 2D, and it is rotated by an angle $\varphi = m\,\theta_i$: the token position $m$ times that pair's own frequency $\theta_i$. The rotated query $q'$ and rotated key $k'$ are then dot-multiplied to give the unscaled attention score.

<Infographic
  src="/img/bits-llm/s4-s27-1.png"
  alt="Pair 0 of a query, the point a0, b0, is rotated by the angle phi equal to m times theta 0 to give a0 prime, b0 prime, written back into the original slots. Below, q prime dot k prime is the unscaled attention score."
  caption="One pair, one angle: m times theta for that pair. Different pairs use different theta values"
/>

### Why many models moved away from learned absolute positions

- **Better handling of relative distances.** RoPE makes the attention interaction itself position-aware.
- **Better long-context behaviour.** It is often easier to extend or adapt RoPE-based models to larger context windows.
- **Cleaner integration with attention.** Position is encoded where it matters most, in the query and key interaction.
- **Typical models:** Llama, Qwen, GPT-OSS, DeepSeek, GLM-4.5, Mistral and Gemma.
- **Llama 4 (called iRoPE) and SmolLM3 use NoPE in every 4th layer.** There is no positional encoding in that layer. Position is inferred from the causal mask. The aim is better length generalisation.

## Part 2. Mixture of experts (MoE)

### Dense versus MoE

- **A dense model uses all its feed-forward parameters for every token.**
- **An MoE layer replaces the single feed-forward network with many feed-forward networks, called experts, plus a router. Each token uses only a few.**
- **Only the feed-forward layer is replaced. Attention stays dense.**
- **Each expert is a full SwiGLU feed-forward layer.**
- **Result: many more parameters at roughly the same cost per token.** MoE saves floating-point operations (FLOPs) by activating only a few experts.
- **A technique that uses many different sub-models, the experts, to improve the quality of LLMs.**

<Infographic
  src="/img/bits-llm/s4-s32-1.png"
  alt="Left, a dense decoder block with layer norm, masked self-attention, add, layer norm, one feed-forward network and add. Right, a sparse decoder where the single feed-forward network is replaced by four feed-forward networks, each called an expert."
  caption="Compare the purple block at the bottom of each decoder: one network on the left, four experts on the right"
/>

```mermaid
flowchart TD
  X["token vector"] --> A["Attention<br/>dense, unchanged"]
  A --> R["Router"]
  R --> E1["Expert 1"]
  R --> E2["Expert 2"]
  R --> EN["Expert N"]
  E1 --> SUM["weighted sum"]
  E2 --> SUM
  EN --> SUM
```

<Infographic
  src="/img/bits-llm/s4-s33-1.png"
  alt="A sparse model reading the sentence What is 1 plus 1. Four expert groups are labelled Punctuation, Verbs, Conjunctions and Numbers. Only the Numbers group is activated and the answer is 2."
  caption="Only the selected expert runs, so capacity grows while the work per token stays small"
/>

:::note Correction
The labels in that figure are illustrative. Real experts do not specialise by human-readable topic. The Mixtral paper finds that routing follows token and syntax patterns rather than domains. Only the selected expert or experts run, which gives more model capacity at roughly fixed compute per token.
:::

### Routing is per token and per layer

- **Every MoE layer makes a fresh routing decision for every token.** Different tokens take different paths.
- **Expert 1 in layer 1 and Expert 1 in layer 2 are unrelated networks.** The numbering is per layer.
- **The total capacity is large, but each token's active path stays small.**

<Infographic
  src="/img/bits-llm/s4-s34-1.png"
  alt="Three passes of the prompt What is MoE. In each pass the token path goes through one expert in each of four layers. The chosen experts differ between passes."
  caption="Follow the purple boxes in each column: every pass takes a different path through the same experts"
/>

### The router

- **The router, also called the gate network, is also a feed-forward network. It chooses the expert for a given input.**
- **It outputs probabilities and uses them to pick the best-matching expert.**
- **The expert layer returns the output of the selected expert multiplied by the gate value (the selection probability).**
- **There are other ways to build the router. It can be a single linear layer, without any hidden layer.**

<Infographic
  src="/img/bits-llm/s4-s35-1.png"
  alt="An MoE layer. A router with a feed-forward network and a softmax gives probabilities 0.45, 0.19, 0.05 and 0.31 for four experts. Expert 1 is activated, the others are not, and its output is multiplied by 0.45."
  caption="Follow the dotted line: the chosen expert's output is scaled by its probability, 0.45"
/>

### Top-1 versus top-k

- **Token choice: each token picks its experts.**
- **Top-1 sends a token to one expert.** Used by Switch Transformer and Llama 4.
- **Top-k sends a token to k experts.** Mixtral uses top-2, and DeepSeek-V3 uses top-8.
- **With top-k, the experts' outputs are weighted by their gate values and summed.**

<Infographic
  src="/img/bits-llm/s4-s36-1.png"
  alt="Top-2 routing for two tokens, What and is. For What the router picks experts 1 and 3. For is it picks experts 2 and 3. Each chosen output is multiplied by its gate value and the two are added."
  caption="Two tokens, two different pairs of experts, but expert 3 serves both"
/>

### Load balancing

- **It is not only which experts are used, but how much they are used.** If the router keeps sending most tokens to a few experts, the others learn little and the busy ones become a bottleneck.
- **Expert capacity limits the number of tokens a given expert can handle.**
- **When an expert reaches capacity, the extra tokens go to the next expert.**
- **Token overflow: if both experts have reached capacity, the token is processed by no expert and is sent on to the next layer.**
- **The auxiliary loss is an extra training penalty that grows whenever the router sends too much traffic to a few experts.** To keep the penalty small, the router learns to spread tokens across all experts.

<Infographic
  src="/img/bits-llm/s4-s37-1.png"
  alt="Six tokens routed by a router. Most go to expert 1 and expert 4. A seventh token, Summarize, finds experts 1 and 4 at capacity and is sent to the next layer."
  caption="The last token on the right is the overflow: both of its experts are full"
/>

```mermaid
flowchart TD
  T["token arrives"] --> P["router picks best expert"]
  P --> F{"expert<br/>at capacity?"}
  F -->|no| RUN["expert processes token"]
  F -->|yes| N["try next best expert"]
  N --> F2{"also full?"}
  F2 -->|no| RUN
  F2 -->|yes| SKIP["token overflow:<br/>skips the layer's experts"]
```

### Dense MoE versus sparse MoE

- **Dense MoE: all experts run, weighted by the router probabilities. There is no compute saving.**
- **Sparse MoE: only the top-k experts run. This is what LLMs use.**
- **Recent designs vary how sparse the layer is and how experts are organised.**
  - Qwen3-Next-80B-A3B: 512 experts, 10 routed plus 1 shared, about 3B active, paired with hybrid attention (Gated DeltaNet plus gated attention).
  - Llama 4 Maverick: 128 experts, top-1 plus 1 shared, 17B active, with dense and MoE layers alternating.
- **The number of active experts is fixed per model. It does not change between chat and thinking modes.**

<Infographic
  src="/img/bits-llm/s4-s38-1.png"
  alt="Two routers with three experts. On the left, dense MoE, all three experts run and are weighted. On the right, sparse MoE, expert 2 is greyed out and only experts 1 and 3 run."
  caption="Compare the middle expert: it runs on the left and sleeps on the right"
/>

### Shared and routed experts

- **Shared experts are always active.** They capture common knowledge and reduce redundancy across the routed experts.
- **Routed experts are fine-grained: many small experts instead of a few large ones.**
- **DeepSeek-V3: 256 routed plus 1 shared, top-8, 671B total and 37B active.**
- **Individual sub-experts can hyper-specialise in narrow micro-capabilities,** such as Python syntax, mathematical logic, code indentation or creative nuance.
- **With shared experts:** DeepSeek-V3, Kimi K2, GLM-4.5 and Llama 4.
- **Without:** Qwen3 MoE, Mixtral and GPT-OSS. Shared experts are a design choice, not a requirement.
- **Modern MoE means shared plus routed experts.**

<Infographic
  src="/img/bits-llm/s4-s39-1.png"
  alt="Architecture diagram of DeepSeek-V3 with 671 billion parameters: 61 blocks, RoPE inside attention, RMSNorm before each sub-layer, a router choosing among 256 routed experts plus one shared expert, and a SwiGLU expert with an intermediate width of 2048. Only 37 billion parameters are active per step."
  caption="Right half: the router, 256 feed-forward experts and the shared one. The first 3 blocks use a dense feed-forward layer"
/>

### Memory versus compute, and deployment

- **Memory: all experts must be resident, so total parameters drive memory.** Mixtral 8x7B needs about 47B in memory and uses about 13B active.
- **Compute: active parameters drive FLOPs per token.**
- **Different tokens hit different experts, so many experts' weights are loaded anyway. The speed advantage grows with batch size.**
- **The KV cache is unaffected, because attention is dense.**
- **Expert parallelism: experts are sharded across GPUs. All-to-all communication sends tokens to their experts and back** (vLLM exposes this as `--enable-expert-parallel`).
- **Quantisation: experts hold most of the weights, so they are quantised first.** GPT-OSS ships its MoE weights in MXFP4, so the 120B model fits on one 80 GB GPU.

### Benefits and issues

| Benefits | Issues |
| --- | --- |
| Scaling efficiency: capacity grows with total parameters while compute follows active parameters | Training: load imbalance or router collapse, which needs an auxiliary loss or bias balancing |
| Experts learn different patterns, and the router learns which to use for each token | Fine-tuning is harder: overfitting and router drift |
| | Systems: all-to-all communication between GPUs, memory for every expert, more complex serving |
| | Inference: total parameters must fit in GPU memory. Active parameters drive speed, total parameters drive memory |

### The MoE design spectrum

The slide's own table, dated by the slide "verified Nov 2026". It was not checked independently for this chapter, so treat every figure as the slide's claim.

| Design | Model (release) | Total / Active | Experts, top-k | Shared | What to notice |
| --- | --- | --- | --- | --- | --- |
| Coarse experts | Mixtral 8x7B, Dec 2023 | 47B / 13B | 8, top-2 | none | Historical baseline |
| Few big experts plus dense | Llama 4 Maverick, Apr 2025 | 400B / 17B | 128, top-1 | 1 | Dense and MoE layers alternate |
| Fine-grained plus shared | DeepSeek-V4-Pro, Apr 2026 | 1.6T / 49B | 384, top-6 | 1 | Sparse attention (CSA plus HCA) |
| (DeepSeek blueprint) | DeepSeek-V4-Flash, Apr 2026 | 284B / 13B | 256, top-6 | 1 | Same design, smaller |
| | Kimi K2.6, Apr 2026 | 1T / 32B | 384, top-8 | 1 | V3 layout, more experts |
| | GLM-5, Feb 2026 | 744B / 40B | 256, top-8 | 1 | Adds DeepSeek Sparse Attention |
| | Sarvam-105B, Mar 2026 | 105B / 10.3B | 128, top-8 | 1 | Indian model; MLA attention |
| Fine-grained, no shared | GPT-OSS-120B, Aug 2025 | 117B / 5.1B | 128, top-4 | none | MXFP4, fits one 80 GB GPU |
| | Qwen3-235B-A22B, Apr 2025 | 235B / 22B | 128, top-8 | none | Shared experts are optional |
| Ultra-sparse plus hybrid | Kimi K3, Jul 2026 | 2.8T / 104B | 896, top-16 | 2 | 69 KDA plus 24 Gated MLA layers (linear attention) |
| | Qwen3.5-397B-A17B, Feb 2026 | 397B / 17B | 512, top-10 | 1 | Gated DeltaNet hybrid |
| | Qwen3.6-35B-A3B, Apr 2026 | 35B / 3B | 256, top-8 | 1 | Runs locally; good lab model |

- **Trend:** experts got more numerous and smaller (8 to 896). Most designs route 6 to 16 per token and add a shared expert.
- **MoE cuts feed-forward compute, not the KV cache,** so newer models add efficient attention (MLA, sparse, linear).

:::warning Unverified table
The release dates and sizes in this table come from the course slide and were not confirmed against the model cards for this chapter. The Mixtral, Llama 4 Maverick, DeepSeek-V3 and GPT-OSS figures also appear in the text slides above and agree with each other. Check any figure against the model's own card before you rely on it.
:::

### Worked example: active versus total by hand

Mixtral 8x7B has 8 experts, uses 2 per token, and the published figures are 47B total and 13B active. Call one expert's size $E$ and everything shared (attention, embeddings) $S$, both in billions:

$$
\begin{aligned}
S + 8E &= 47 \\
S + 2E &= 13
\end{aligned}
\quad\Longrightarrow\quad 6E = 34,\quad E = 5.67,\quad S = 47 - 8 \cdot 5.67 = 1.67
$$

In words: subtracting the equations removes the shared part and leaves the cost of the 6 experts a token does not use. One expert is 5.67B and the shared part is 1.67B. So the naive "8 times 7B = 56B" is wrong: the attention is shared, and 47B is smaller.

:::note Added for this site
The two-equation solve and the sizes $E$ and $S$ are my own arithmetic on the slide's 47B and 13B, not numbers from a model card.
:::

## Code you can run

The blocks use numpy 2.5.5 on CPU with seeded random numbers and ran on 2026-11-21. Each takes under a second.

First, the RoPE property: rotate a query by $m\theta$ and a key by $n\theta$ for several position pairs, and check that the score depends only on $n - m$.

```python
import numpy as np

def rotate(vec, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([vec[0] * c - vec[1] * s, vec[0] * s + vec[1] * c])

theta = 0.3
q = np.array([1.0, 2.0])
k = np.array([0.5, -1.0])
print("plain q . k:", round(float(q @ k), 4))
print("length of q before and after rotation:", round(float(np.linalg.norm(q)), 4), round(float(np.linalg.norm(rotate(q, 1.7))), 4))
print()
print(" m  n  n-m   rotated score")
for m, n in [(2, 3), (4, 5), (10, 11), (0, 1), (3, 2), (7, 5), (1, 6), (5, 10)]:
    score = rotate(q, m * theta) @ rotate(k, n * theta)
    print(f"{m:>2} {n:>2} {n - m:>4}   {score:.6f}")
```

Output:

```text
plain q . k: -1.5
length of q before and after rotation: 2.2361 2.2361

 m  n  n-m   rotated score
 2  3    1   -0.841964
 4  5    1   -0.841964
10 11    1   -0.841964
 0  1    1   -0.841964
 3  2   -1   -2.024045
 7  5   -2   -2.367288
 1  6    5   1.888884
 5 10    5   1.888884
```

**Reading the output.** The length of $q$ stays 2.2361 after a rotation, so rotation never changes length. The score for the gap 1 is $-0.841964$ in four different places (2 and 3, 4 and 5, 10 and 11, 0 and 1), which is the hand value $-0.8418$ to four decimals. A gap of 5 gives $1.888884$ for both (1, 6) and (5, 10). A gap of $-1$ gives a different number ($-2.024045$), so direction matters: before and after are not alike. If the score varied between the equal-gap rows, the rotation would be wrong, for example angles applied to the wrong vector.

**Line by line.**

- `rotate` is the matrix form $R(\text{angle})\,\text{vec}$ written out as the two formulas.
- `m * theta` and `n * theta` are the position-dependent angles. Note that there is nothing to learn: `theta` is a constant.
- The pairs list mixes equal gaps at different heights (2 and 3 against 10 and 11) to show shift invariance.

Second, a top-k router on random tokens, printing the load on each expert, how many assignments pass a capacity, and an auxiliary loss.

```python
import numpy as np

rng = np.random.default_rng(0)
n_tokens, n_experts, top_k, d = 1000, 8, 2, 16

x = rng.standard_normal((n_tokens, d))
router = rng.standard_normal((d, n_experts))
logits = x @ router
logits[:, 0] += 1.0
probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)

chosen = np.argsort(-probs, axis=1)[:, :top_k]
load = np.bincount(chosen.ravel(), minlength=n_experts)
print("one token, probabilities:", np.round(probs[0], 3))
print("one token, chosen experts:", chosen[0], "gate values", np.round(probs[0, chosen[0]], 3))
print("tokens per expert:", load)
print("sum of loads:", load.sum(), "= tokens x top_k =", n_tokens * top_k)
print("share per expert:", np.round(load / load.sum(), 3))
print("even share would be:", 1 / n_experts)

capacity = int(1.25 * n_tokens * top_k / n_experts)
print("capacity per expert (1.25 x even share):", capacity)
print("assignments over capacity:", int(np.maximum(load - capacity, 0).sum()))

mean_prob = probs.mean(axis=0)
frac = load / load.sum()
aux = n_experts * float((frac * mean_prob).sum())
print("auxiliary loss, n x sum(f x p):", round(aux, 4), "(1.0 when perfectly even)")
```

Output:

```text
one token, probabilities: [0.922 0.002 0.003 0.071 0.    0.    0.002 0.   ]
one token, chosen experts: [0 3] gate values [0.922 0.071]
tokens per expert: [335 258 230 208 273 256 260 180]
sum of loads: 2000 = tokens x top_k = 2000
share per expert: [0.168 0.129 0.115 0.104 0.136 0.128 0.13  0.09 ]
even share would be: 0.125
capacity per expert (1.25 x even share): 312
assignments over capacity: 23
auxiliary loss, n x sum(f x p): 1.0372 (1.0 when perfectly even)
```

**Reading the output.** The first token gives expert 0 a probability of 0.922, so it is sent to experts 0 and 3, with gate values 0.922 and 0.071. Over 1000 tokens and top-2 the loads add up to 2000. An even share would be 0.125 per expert, but expert 0 gets 0.168 and expert 7 only 0.09. We added 1.0 to expert 0's logits on purpose, so this is a router that has started to favour one expert. With a capacity of 312 (1.25 times the even share), expert 0 has 335 tokens and 23 assignments are over capacity: they would overflow. The auxiliary loss is 1.0372, a little above its floor of 1.0 for a perfectly even router. A wrong, collapsed router would show one share near 1.0 and a loss near the number of experts.

**Line by line.**

- `logits[:, 0] += 1.0` plants the imbalance, so there is something for the capacity and loss to catch.
- `np.argsort(-probs, axis=1)[:, :top_k]` picks the k largest probabilities per token.
- `np.bincount(chosen.ravel(), ...)` counts how many assignments each expert received.
- The loss line is the form from the Switch Transformer paper: number of experts times the sum of (share of tokens) times (mean probability).

:::note Added for this site
The slide describes the auxiliary loss in words only. The formula in the code, the capacity factor 1.25 and the planted imbalance are additions for the demonstration.
:::

Third, active against total parameters from the slide numbers.

```python
total_b = 47.0
active_b = 13.0
experts, top_k = 8, 2

expert_b = (total_b - active_b) / (experts - top_k)
shared_b = total_b - experts * expert_b
print(f"one expert: ({total_b} - {active_b}) / ({experts} - {top_k}) = {expert_b:.2f} B")
print(f"everything else (attention, embeddings): {total_b} - {experts} x {expert_b:.2f} = {shared_b:.2f} B")
print(f"check active: {shared_b:.2f} + {top_k} x {expert_b:.2f} = {shared_b + top_k * expert_b:.2f} B")
print(f"active share of total: {active_b / total_b:.1%}")
print(f"naive 8 x 7B = {8 * 7} B, which is more than {total_b} B because attention is shared")

d, d_ff, layers = 4096, 14336, 32
heads, kv_heads, d_head = 32, 8, 128
attn = d * heads * d_head + 2 * d * kv_heads * d_head + heads * d_head * d
expert = 3 * d * d_ff
print(f"cross-check with assumed config: total {layers * (attn + experts * expert) / 1e9:.1f} B, active {layers * (attn + top_k * expert) / 1e9:.1f} B")

designs = [("Mixtral 8x7B", 47, 13), ("Llama 4 Maverick", 400, 17), ("DeepSeek-V3", 671, 37), ("GPT-OSS-120B", 117, 5.1), ("Qwen3-235B-A22B", 235, 22)]
for name, t, a in designs:
    print(f"{name:<16} total {t:>5} B, active {a:>5} B, active share {a / t:.1%}")

params = 117e9
for bits in [16, 8, 4]:
    print(f"GPT-OSS-120B weights at {bits} bits: {params * bits / 8 / 1e9:.1f} GB (one GPU has 80 GB)")
```

Output:

```text
one expert: (47.0 - 13.0) / (8 - 2) = 5.67 B
everything else (attention, embeddings): 47.0 - 8 x 5.67 = 1.67 B
check active: 1.67 + 2 x 5.67 = 13.00 B
active share of total: 27.7%
naive 8 x 7B = 56 B, which is more than 47.0 B because attention is shared
cross-check with assumed config: total 46.4 B, active 12.6 B
Mixtral 8x7B     total    47 B, active    13 B, active share 27.7%
Llama 4 Maverick total   400 B, active    17 B, active share 4.2%
DeepSeek-V3      total   671 B, active    37 B, active share 5.5%
GPT-OSS-120B     total   117 B, active   5.1 B, active share 4.4%
Qwen3-235B-A22B  total   235 B, active    22 B, active share 9.4%
GPT-OSS-120B weights at 16 bits: 234.0 GB (one GPU has 80 GB)
GPT-OSS-120B weights at 8 bits: 117.0 GB (one GPU has 80 GB)
GPT-OSS-120B weights at 4 bits: 58.5 GB (one GPU has 80 GB)
```

**Reading the output.** The 47B and 13B figures give an expert of 5.67B and a shared part of 1.67B, and the check returns 13.00B active. Mixtral uses 27.7% of its parameters per token, against 4.2% for Llama 4 Maverick, 5.5% for DeepSeek-V3 and 4.4% for GPT-OSS-120B, so newer designs are far sparser. The memory line shows why quantisation matters: 117B weights need 234 GB at 16 bits, 117 GB at 8 bits and 58.5 GB at 4 bits, which is the only one below 80 GB. The cross-check from an assumed configuration (4096 wide, 14336 hidden, 32 layers) gives 46.4B and 12.6B, close to the slide.

**Line by line.**

- `(total_b - active_b) / (experts - top_k)` is the subtraction of the two equations.
- The configuration values in the cross-check are my assumption of the published Mixtral setup and were not opened for this chapter, so that last line is a plausibility check only, and it leaves out the embedding matrices.

## Common mistakes

1. **Thinking RoPE adds a vector to the embedding.** Older encodings do, so it feels natural. RoPE adds nothing: it rotates the query and key inside attention, in every layer.
2. **Rotating the value too.** The score is built from query and key, so it seems all three should turn. The value carries content, and rotating it would mix position into what is passed on. Rotate only $q$ and $k$.
3. **Believing the expert names.** Labels such as "numbers" or "verbs" look convincing in the figure. Real routing follows token and syntax patterns, not topics.
4. **Reading 671B as the cost per token.** It is the memory cost. The compute cost follows the 37B active. Quote both.
5. **Assuming MoE speeds up everything.** It cuts feed-forward compute, not the KV cache, and all experts must still sit in memory. The speed gain grows with batch size.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Which vectors does RoPE rotate, and which does it leave alone?</summary>

It rotates the query and the key, after their projections, in every layer and head. It leaves the value alone, because position decides who attends to whom while the value carries content.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is the difference between active and total parameters?</summary>

Total parameters are all weights, including every expert, and they decide memory. Active parameters are those used for one token, and they decide compute per token.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A query at position 3 attends to a key at position 2. What offset does RoPE use?</summary>

$n - m = 2 - 3 = -1$. The score is $q^{\top} R(-\theta)\, k$, so it depends only on this offset and not on the two positions.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> What is token overflow, and what limits it?</summary>

When an expert reaches its capacity, extra tokens go to the next expert. If both experts are full, the token goes through no expert and is sent on to the next layer. An auxiliary loss pushes the router to spread tokens so that overflow is rare.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Mixtral has 8 experts, uses 2, and has 47B total and 13B active. How large is one expert?</summary>

Subtract the equations: $6E = 47 - 13 = 34$, so $E = 5.67$B, and the shared part is $47 - 8 \cdot 5.67 = 1.67$B.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Why does a model with 671B parameters need all of them in GPU memory even though only 37B run per token?</summary>

The router chooses experts per token and per layer, so across a batch nearly all experts are used and any of them may be asked at any time. They cannot be fetched fast enough from slower memory, so all must be resident. Only compute follows the active share.

</details>

## Go deeper

Titles from the slide reference list. These were not opened for this chapter.

- Hands-On Large Language Models, Jay Alammar and Maarten Grootendorst, Chapter 3.
- LLMs from scratch, chapter 4 (Sebastian Raschka).
- The big LLM architecture comparison and the LLM architecture gallery (Sebastian Raschka).
- Understanding positional embeddings (Sebastian Raschka).
- A visual guide to mixture of experts, and a visual guide to Mamba and state space models (Maarten Grootendorst).
- A video on vector rotation, and a second video from the same playlist.
- Self-Attention with Relative Position Representations.
- GAUSSIAN ERROR LINEAR UNITS (GELUS), and GLU Variants Improve Transformer.
- RoFormer: Enhanced Transformer with Rotary Position Embedding.

## Check yourself

- I can show with a rotation that the RoPE score depends only on the distance between two tokens.
- I can say where RoPE is applied, and that it has no learned parameters.
- I can explain what a NoPE layer is.
- I can describe a router, top-k, capacity, overflow and the auxiliary loss.
- I can compute the share of parameters active per token and say what it drives.

## Where to go next

Previous: [Activations and gated FFN](/docs/bits/llm-for-gen-ai/session-4/activations-and-gated-ffn), whose SwiGLU layer is each expert here. Related: [Attention and multi-head review](/docs/bits/llm-for-gen-ai/session-4/attention-and-multi-head-review) for the queries and keys that RoPE rotates.
