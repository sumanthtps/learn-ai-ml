---
id: bits-conv-s4-models-moe
title: "Choosing models and mixture of experts"
sidebar_label: "4 · Models and mixture of experts"
sidebar_position: 4
slug: /bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts
description: "Six criteria for choosing a model, the October 2026 model landscape, attention in four steps, where a transformer keeps its parameters, and how a mixture of experts activates only part of them."
tags: [bits, conversational-ai, model-selection, mixture-of-experts]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Choose a model by measuring quality, speed, cost, context, privacy and deployment on your own task, and know the five model families, because "dense" and "mixture of experts" differ in how many weights work on each token.

:::note Source and status
This chapter follows class meeting 4 (21 November 2026) and the Lecture 3 slides, from the start of Part B to the end of the mixture-of-experts discussion. The pictures are the slides' own. The code demos, practice questions and notes marked "Added for this site" are not from the class. The demos were run with numpy 2.5.5. Model names, scores and prices are the slides' own, as printed in October 2026, and were not checked elsewhere. The visual guide to mixture of experts that was shown for interest was not opened for these notes.
:::

:::tip Before you start
- You should know how a transformer is built: see [Transformer architecture](/docs/bits/conversational-ai/session-2/transformer-architecture).
- You should know what a context window is: see [Context, memory and orchestration](/docs/bits/conversational-ai/session-4/context-memory-orchestration) and [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows).
- Reading time about 30 minutes, plus 5 minutes to run the two demos.
- After this chapter you can list the model selection criteria, name the five model families, write the attention formula and run its four steps by hand, say where a transformer keeps most of its weights, and explain why a mixture of experts needs less compute per token but not less memory.
:::

## In 30 seconds

Choosing a model is like choosing a vehicle. A bus, a scooter and a van are all "transport", but the right one depends on the road, the load and the budget. For a language model, the road is your task, so test on your own examples.

Most large models are dense: every weight (a learned number) works on every token. A mixture of experts splits one part of the network into several "experts" and uses only a few for each token, like cutting a cake and serving one slice. That saves compute. It does not save the storage, because the whole cake stays in the fridge.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Dense model | Every weight is active for every token | A 31B dense model runs all 31B per token |
| Mixture of experts (MoE) | The feed-forward part is split into experts and a router picks some per token | 1 of 4 experts runs |
| Router (gating network) | A small network inside the model that scores the experts for each token | Not an agent |
| Small language model (SLM) | A model of up to 15 billion parameters | Gemma, Ministral, Phi |
| State space model (SSM) | A non-transformer model with no attention, in the RNN family | Mamba, Jamba |
| Query, key, value | The three roles a token plays in attention | Q asks, K is matched, V carries content |
| Parameter or weight | One learned number in the network | 100 million weights |
| Time to first token (TTFT) | How long until the first output token appears | A FAQ bot should be quick here |

## Choosing models: why it needs a method

To build an AI system with an LLM, many off-the-shelf models are available, and you must decide which one to use. Chat products already show the problem. Claude offers several tiers (Sonnet, Fable, Haiku). ChatGPT has many GPT versions. Gemini has many models too. Most people have a fair idea of these from using them. When you build your own system, which model do you go for?

Part B of the lecture covers this in three themes:

- The model landscape and its architectures, and routing between models, including the lighter small-model side.
- Optimisation techniques: precision, the KV cache and GPU memory.
- Costing, latency, self-hosting and reliability.

The second and third themes are in later class meetings. See the last section of this chapter.

### A formula you will recognise

**Question.** In a transformer there is the expression $QK^{T}$ divided by the square root of $d$, then a softmax, then times $V$. What is it, and what are Q, K and V?

It is the attention calculation, the attention mechanism of a transformer. Q, K and V are the query, the key and the value. The key and the value are the part that the optimisation techniques of the second theme work on, which is why it is mentioned here. The formula is unpacked below.

## Model selection criteria

There are six angles to look at.

1. **Task quality.** Judge it on your own evaluation set, not only on public benchmarks. Many benchmarks publish a model, a version number and a size. But you must start from your own requirement: what the AI system is for and what it will do.
2. **Latency.** How quick must it be? A frequently-asked-questions chatbot must answer very fast. Measure the time to first token (TTFT) and the tokens per second.
3. **Cost.** Do you have a budget for tokens, or must you use open-source models only? Look at the price per input token and per output token at your volume.
4. **Context length.** How long a context does your system need?
5. **Privacy and residency.** Where does the data go, and how will you control it? There can be contractual and regulatory limits.
6. **Deployment.** Will you self-host an open-weight model, or use a proprietary model through a managed API?

In words: a model that fails one of these filters is out, whatever its benchmark score.

## The LLM landscape, October 2026

<Infographic src="/img/bits-conv/s4-models-landscape.png" alt="Table of five model families as of October 2026: frontier APIs, open mixture-of-experts, open dense transformers, small language models of up to 15 billion parameters, and hybrid state space or linear attention models, with key models, context window, MMLU-Pro score, price per million tokens and best use" caption="Read the first column down, then compare the MMLU-Pro and price columns: higher scores cost more." />

The table shows five model families as of October 2026. Dense means all weights are active per token. Mixture of experts (MoE) means only the routed experts run.

:::note Correction
MMLU-Pro is a benchmark of multiple-choice exam questions across many subjects. MMLU stands for Massive Multitask Language Understanding. It is not a measure of "multimodality". The output price range for frontier APIs in the table is \$10 to \$50 per million tokens.
:::

### Dense models

LLMs are generally dense models. In a dense model, when a query comes in, every parameter and every weight in the model is active for every token. That is what "dense" means.

### Frontier APIs

The first family is the frontier APIs, from GPT Astra and GPT 6.1 to Claude Opus, Gemini and others. The table lists only a few. Their context window is about 1 million tokens. On the benchmark, a model answers a standard set of exam questions, and almost all of these models score 89 to 92 percent. They are the best models. The prices are indicative list prices, so check them every month, or whenever a vendor releases a new model. Input costs \$2 to \$10 and output costs \$10 to \$50 per million tokens. Best uses are hard reasoning, agents and coding.

### Mixture of experts (open)

A famous alternative is the mixture of experts, written MoE. It is one of the optimised designs, and only the routed experts run. DeepSeek, Qwen, GLM and Kimi K3 are open mixture-of-experts models. What a mixture of experts is comes below. These open models are highly competitive with the proprietary frontier models: they score 87 to 89 percent, and cost far less. Prices start from \$0.30 for input and \$1.20 for output per million tokens.

### Dense open models and small language models

Open dense models include Gemma and Qwen, and Llama is another example. An open family can appear in both the dense row and the small row, because the row is set by the model's size. Dense models are the ordinary LLMs.

Apart from LLMs, we have small language models (SLMs). A model is an SLM when it has fewer than 15 billion parameters. Gemma, Ministral and Phi are examples. Their context window is pretty low, but they suit edge devices and mobile devices. An SLM can also act as the router when you have several LLMs: when you route tasks, a small model can pick the model for each. Routing comes back in later class meetings.

:::note Correction
The size limit for a small language model is 15 billion parameters, not 15 million. The Microsoft model in the table is Phi-4. Models in the same family (for example Qwen) can appear in the dense, small and hybrid rows, depending on size and version.
:::

### State space models

Transformers use attention and multi-head attention, and the models become very big. That is why they are called large. Research now asks whether they can be made smaller, and that has led back to a family close to the RNN (recurrent neural network, the sequence model that came before transformers). These are state space models (SSMs). They are non-transformer architectures: no attention and no multi-head attention, so none of the giant transformer stack. Mamba and Jamba are SSM models, and Qwen 3.5 is a hybrid with a DeltaNet layer. A lot of research is going on here. They are still released only as open models, not as proprietary products. They are less competitive: the table gives 78 to 87 percent.

:::note Correction
The hybrid row in the table scores 78 to 87 percent, not 70 to 87. The hybrids named there keep some attention layers alongside the state-space layers, which is why the row is called "hybrid SSM / linear attention". Quadratic attention cost and state space maths come in a later class.
:::

### Attention for dense models, SLMs and MoE

The first three families, dense LLMs, mixture of experts and SLMs, are all attention-based models. They are all transformer architectures. All LLMs have an attention mechanism by default. LLMs and SLMs are the same kind of model, as studied from session 1, and the mixture of experts evolved from them.

## Attention mechanism fundamentals

<Infographic src="/img/bits-conv/s4-models-attention-formula.png" alt="Self-attention explained with Query, Key and Value roles, the scaled dot-product attention formula, and four steps: score, scale, normalise, aggregate" caption="Read the formula in the middle first, then the four steps below it from left to right." />

The attention formula is:

$$
\text{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d_k}}\right) V
$$

In words: score every pair of tokens, shrink the scores, turn each row into percentages, and use those percentages to mix the value vectors.

Here $d_k$ is the width of the key vectors. The three roles of a token are:

- **Query (Q).** What am I looking for? The query is compared with all the keys to produce attention scores.
- **Key (K).** What do I contain? It is matched against the query to score relevance.
- **Value (V).** What information do I have? The value, the information every token holds, is aggregated by the attention weights into the output.

The four steps:

1. **Score.** Compute $QK^{\top}$. The dot product gives raw attention scores in an $n \times n$ matrix.
2. **Scale.** Divide by $\sqrt{d_k}$. This stops the softmax saturating when $d_k$ is large.
3. **Normalise.** Take a softmax over each row. This converts the scores into a probability distribution between 0 and 1.
4. **Aggregate.** Multiply by $V$. This gives a weighted sum of the values, a context-aware output.

This is the fundamental mechanism of LLMs, SLMs and the mixture of experts. The same Q, K and V and the same attention work in all three.

### Worked example: three tokens, by hand

Take three tokens with two-number embeddings: "the" is (1, 0), "cat" is (0, 1) and "sat" is (1, 1). For simplicity, use the embeddings as Q, K and V.

1. Score row for "the": its dot product with "the" is 1, with "cat" 0, with "sat" 1. So the row is (1, 0, 1).
2. Scale: $\sqrt{d_k} = \sqrt{2} \approx 1.414$. The row becomes (0.707, 0, 0.707).
3. Softmax: $e^{0.707} \approx 2.03$, $e^{0} = 1$, so the weights are $2.03 / 5.06 \approx 0.401$, $1 / 5.06 \approx 0.198$, $0.401$. They sum to 1.
4. Aggregate: $0.401 \times (1, 0) + 0.198 \times (0, 1) + 0.401 \times (1, 1) = (0.802, 0.599)$.

In words: "the" pays 40% attention to itself, 20% to "cat" and 40% to "sat", and its new vector is that mixture.

## Transformer recap, parameters and where they sit

A transformer has an encoder and a decoder. In the encoder, the input embedding (with positional encoding added) goes to multi-head attention and then to the feed-forward layer.

**Question.** If a model is said to have 100 million parameters, what does that mean?

It does not mean a training corpus of 100 million items. It means 100 million learnable weights. Think of a neuron connected to another by a weight, W1, W2 and so on: the model has 100 million of them.

In a transformer, every token vector is multiplied by the query matrix, the key matrix and the value matrix. These matrices are very large, for example 4096 by 4096, which is $4096 \times 4096$ weights each. There are several sets of them, because there are several attention heads. Beside the attention matrices, each layer has a feed-forward network, and the number of neurons in it is very large compared with the attention matrices. About 60 to 70 percent of the parameters sit in the feed-forward network.

Demo 1 below counts this for a 4096-wide layer.

## Mixture of experts

<Infographic src="/img/bits-conv/s3-models-moe-figures.png" alt="Left: the transformer architecture with the two feed-forward blocks boxed and labelled 'MoE goes here'. Right: a standard decoder block next to a mixture-of-experts decoder block in which the single feed-forward network is replaced by a router and several experts." caption="Compare the two decoder blocks on the right: only the feed-forward part changes." />

In a mixture of experts the input layer is the same, positional encoding is added the same way, and the multi-head attention and layer normalisation are the same too. The difference is in the feed-forward network: it is divided into separate boxes called experts.

Take a toy example in which one feed-forward layer has 64 neurons. (Real layers have millions or billions.) The neurons are divided in powers of two, here into four sets of 16. You are cutting the cake into four pieces.

- When a query comes, not all neurons need to be active. Only a part is active.
- A **router** is modelled so that, for one query, only some neurons in the feed-forward network are needed. For a second query, a different set is needed. Only those neurons are activated.
- So the number of neurons active for a particular query is reduced. In the toy example one expert of four runs: 16 of 64 neurons, a quarter.

Dense means all the weights are active for every token, for every word you give. In a mixture of experts the weights still exist, but fewer are active for each token.

### Dense against mixture of experts, with the arithmetic

:::note Correction
In a dense model all weights are *used* for every token. A "weight update" (gradient descent, a new weight computed from the old one) happens only in training, not when you query a trained model. In use, a model only does the forward pass. So the saving of a mixture of experts is, first, compute per token (fewer multiplications), and also less work in the backward pass during training. The weights of every expert still have to be stored. Demo 2 prints the numbers.
:::

**Question.** Does a mixture of experts need less memory than a dense model of the same size?

No. Take DeepSeek-V3 as the example: it has 671B parameters in total, picks the top 8 of 256 routed experts (plus 1 shared expert) per token, and uses 37B active parameters per token. That is 5.5% active, a saving of 94.5% in compute. But all 671B stay in GPU memory, about 700 GB in FP8 (8-bit numbers, one byte each). The 37B sets the speed, and the 671B sets how many GPUs you need.

:::note Added for this site
The DeepSeek-V3 figures come from the deck's own slide on the router mechanism, which was not presented in this part of the class. The routing step there is: score every expert with a small linear layer, keep the top $k$, apply softmax over the kept scores, and add the chosen experts' outputs using those weights. Mixtral uses $k = 2$.
:::

### What an expert learns, and the router

Which neurons suit which query? A common intuition is this. If the query is "what is 1 + 1?", it is a mathematical question, and some neurons are good with numbers. Other neurons are for punctuation, conjunctions or articles. For the number question only the number neurons are activated, and the other neurons do no work.

The structure repeats across layers. The feed-forward network sits in every decoder block: decoder block 1, block 2, block 3 and so on. For each token, the router chooses an expert in each layer. In the first layer expert 1 might be selected, in the second layer expert 3, in the third layer expert 2. On the next pass, other choices are made. So at each layer only part of the neurons is activated. It is a complex architecture.

**Question.** At any one time, is only one expert active?

In the toy example, one expert is active per layer. Real models usually pick a small number, called top-$k$ ($k$ = 2 in Mixtral, 8 in DeepSeek-V3).

**Question.** How does the router know which experts to send a token to?

The router is trained during the training stage. At inference time, the router simply applies what it learned.

:::note Added for this site
What each expert specialises in is not designed by hand. It emerges in training. Treat "number expert" and "punctuation expert" as an intuition, not a promise about any given model.
:::

### Is Claude or GPT a mixture of experts?

**Question.** Are new models all mixtures of experts? Are Claude and GPT transformers, or mixtures of experts? Do they activate all parameters even for "how are you?".

The architectures of the frontier APIs are not disclosed. They may be dense transformers or mixtures of experts, and nobody outside the vendors knows. They are certainly not small language models, and they are not state space models, but beyond that it is not known. For that reason the slide has a separate row for "frontier APIs, architecture undisclosed". Earlier editions of this table listed these models under dense transformers. The current table separates them.

:::note Correction
It is not correct to say that a named frontier model is a pure dense model. The correct statement is that its architecture is undisclosed.
:::

**Question.** The mixture of experts differs from an LLM only in the feed-forward layer?

Yes. Everything else is the same. Only the feed-forward layer changes. The neurons are still there, but fewer are active at a time. So less compute is spent per token.

**Question.** Is a mixture of experts a kind of SLM?

Not by definition. The two properties are independent: "small language model" describes size, and "mixture of experts" describes how the feed-forward layer works. Both can apply to the same model.

### The router is not an agent

**Question.** Is "expert 1" like an agent, and is the router like an agent router?

No. Agents do not appear here at all. This is the architecture of the transformer. You build agents on top of an LLM, which is a different thing. The router in a mixture of experts is a gating network: it determines which tokens are sent to which experts. It has nothing to do with the router of the orchestration chapter, which assigns tasks to models or paths. Experts are simply sets of neurons that are activated for a specific token.

### A visual guide, for interest

A visual guide to mixture of experts is a very good page to read. It shows how the router works and how the experts are collected. It contrasts dense layers with sparse layers: in a dense layer the whole feed-forward network is used, and in a sparse layer only some experts are. It also shows dense and sparse mixture of experts side by side.

This is for interest and is not in the syllabus. The syllabus has no space for more of it. There are many new topics to cover in building a conversational AI system.

## Weights, activations and the forward and backward pass

**Question.** What exactly do we save? The model is still large.

Go back to deep neural networks. Every input goes through a forward propagation. In it, each neuron computes $y = ax + b$: one multiplication and one addition. Here $x$ is the input, $a$ is the weight and $b$ is the bias. The value $y$ that comes out is the neuron's activation. A weight is stored in the model. An activation is computed for each token.

In training, there is also a backward propagation. A weight is updated by gradient descent: $w_\text{new} = w_\text{old} - \eta \, \partial L / \partial w$, where $L$ is the loss and $\eta$ is the learning rate.

In words: nudge each weight against the direction in which the error grows.

The weights are not ten or twenty in number. They are billions upon billions. Matrix multiplication, a tensor multiplication, is the most expensive part, and multiplication costs more than addition. So the saving is that fewer multiplications are needed. The experts are chosen so that, for questions of a given kind, only some neurons are used and, in training, updated. The forward pass and backward pass take much time, and this selective computation cuts that time.

To think about it: whenever a neuron has a weight, a forward and a backward pass touch it. A mixture of experts touches fewer weights per token.

## Code you can run

Both demos use numpy and are deterministic.

### Demo 1: the four attention steps, and why scaling matters

We reproduce the hand example above, then show what happens without the scaling step as the key width grows.

```python
import numpy as np

x = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
Q, K, V = x, x, x
d_k = Q.shape[1]

raw = Q @ K.T
print("1 score, Q K^T:\n", raw)
scaled = raw / np.sqrt(d_k)
print("2 scale, divide by sqrt(2) =", round(float(np.sqrt(d_k)), 4), "\n", np.round(scaled, 3))
shifted = np.exp(scaled - scaled.max(axis=1, keepdims=True))
weights = shifted / shifted.sum(axis=1, keepdims=True)
print("3 normalise, softmax per row:\n", np.round(weights, 3))
print("row sums:", np.round(weights.sum(axis=1), 3).tolist())
print("4 aggregate, weights times V:\n", np.round(weights @ V, 3))

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

rng = np.random.default_rng(0)
for dk in (4, 64, 1024):
    q = rng.normal(size=dk)
    keys = rng.normal(size=(8, dk))
    s = keys @ q
    print(f"d_k={dk:5d} biggest weight unscaled {softmax(s).max():.3f}, scaled {softmax(s / np.sqrt(dk)).max():.3f}")
```

**Reading the output**

- Step 1 gives the score matrix with rows (1, 0, 1), (0, 1, 1) and (1, 1, 2). Step 2 divides by 1.4142.
- After softmax, the first row is (0.401, 0.198, 0.401), the weights in the hand example, and every row sums to 1.0.
- The aggregated first row is (0.802, 0.599), as worked by hand.
- In the last three lines, with $d_k = 64$ and no scaling, the biggest weight is 1.000: one key takes all the attention and the others get almost nothing. With scaling it is 0.461. At $d_k = 1024$ the unscaled value is still 1.000 and the scaled one is 0.567. That is the saturation the scale step prevents. At $d_k = 4$ the difference is small (0.304 against 0.204).

**Line by line**

- `Q, K, V = x, x, x` is a simplification. Real models use three separate learned projections of the embeddings.
- `scaled.max(axis=1, keepdims=True)` is subtracted before `exp` so the exponentials cannot overflow. It does not change the softmax.
- The random keys in the last loop are eight random vectors per width, with a fixed seed, so the printed numbers repeat.

### Demo 2: where the parameters sit, and what a mixture of experts saves

We count the weights of one 4096-wide transformer layer, then route ten random tokens to four toy experts, then repeat the DeepSeek-V3 arithmetic.

```python
import numpy as np

d = 4096
attention = 4 * d * d
ffn = 2 * d * (4 * d)
print("one 4096 x 4096 matrix:", d * d, "weights")
print("attention matrices (Q, K, V, output):", attention)
print("feed-forward network (4096 -> 16384 -> 4096):", ffn)
print("feed-forward share of the layer:", round(ffn / (ffn + attention), 3))

rng = np.random.default_rng(3)
n_experts, top_k, width = 4, 1, 8
router = rng.normal(size=(n_experts, width))
experts = [rng.normal(size=(width, width)) for _ in range(n_experts)]
tokens = rng.normal(size=(10, width))

counts = np.zeros(n_experts, dtype=int)
for x in tokens:
    scores = router @ x
    chosen = np.argsort(scores)[::-1][:top_k]
    counts[chosen] += 1
    y = sum(experts[i] @ x for i in chosen)
print("tokens handled by each of the 4 experts:", counts.tolist())

stored = n_experts * width * width
active = top_k * width * width
print("expert weights stored:", stored, "active per token:", active, "fraction:", active / stored)

total_b, active_b = 671, 37
print("DeepSeek-V3: active share", round(active_b / total_b * 100, 1), "percent, compute saving", round((1 - active_b / total_b) * 100, 1), "percent")
print("memory in FP8, 1 byte per weight:", total_b, "GB; if only active weights were loaded:", active_b, "GB")
```

**Reading the output**

- One 4096 by 4096 matrix has 16,777,216 weights. The four attention matrices together have 67,108,864. A feed-forward network that expands to four times the width and back has 134,217,728. So the feed-forward share of the layer is 0.667, inside the usual 60 to 70 percent range.
- The ten tokens split over the four experts as 4, 3, 1 and 2. The split is uneven. This is an early picture of why real mixture-of-experts models add a balancing step in training.
- The toy layer stores 256 expert weights and uses 64 per token, a fraction of 0.25: the "one slice of four" from the cake example.
- For DeepSeek-V3, 37 of 671 is 5.5% active and a 94.5% compute saving. At one byte per weight the full model needs 671 GB, which the slide rounds to about 700 GB. Loading only the active 37B would need 37 GB, but you cannot know in advance which experts a token needs, so every expert stays in memory.

**Line by line**

- `attention = 4 * d * d` counts the query, key, value and output matrices, each $d \times d$. The "four times wider" feed-forward network is a common design choice and is an assumption here.
- `np.argsort(scores)[::-1][:top_k]` sorts the scores ascending, reverses them so the best is first, and keeps `top_k`.
- `y = sum(experts[i] @ x for i in chosen)` runs only the chosen experts. The other three matrices are never multiplied for this token.

## Common mistakes

- **Choosing by a public benchmark score alone.** It looks objective. But the benchmark is mostly vendor self-reported, and a plain MMLU is saturated. Build a small evaluation set from your own conversations and test the shortlist, then check latency and cost at your volume.
- **Calling Claude or GPT a dense model.** It feels natural, because "LLM" is often taken to mean dense. Their architectures are undisclosed. Say "undisclosed".
- **Reading "37B active" as a 37B-sized model.** Active parameters set the speed. The total parameters, 671B, set the memory you need.
- **Mixing up the two routers.** The router in a mixture of experts is a gate inside one model, between feed-forward experts. The router in orchestration chooses between models or paths. They share a name only.
- **Applying a training-time idea to inference.** Weights are updated only in training. In use, a model runs the forward pass only, and a mixture of experts saves compute in it.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name the six model selection criteria.</summary>

Task quality on your own evaluation set, latency (time to first token and tokens per second), cost (price per input and output token at your volume), context length, privacy and residency, and deployment (self-hosted open-weight model or managed API).

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What does "100 million parameters" mean?</summary>

It means 100 million learnable weights in the network. It does not describe the size of the training data.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> In the worked attention example, the raw score row for "the" is (1, 0, 1). What are the weights after scaling and softmax, and why do they sum to 1?</summary>

Scaling by $\sqrt{2}$ gives (0.707, 0, 0.707). Softmax gives (0.401, 0.198, 0.401). A softmax divides each exponential by the sum of all of them, so a row always sums to 1.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A feed-forward layer has 64 neurons, split into 4 experts, and each token uses 1 expert. How many neurons are active, and what fraction of the layer?</summary>

Each expert holds 16 neurons, so 16 are active, which is 16 of 64, or a quarter.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A mixture-of-experts model has 671B parameters and 37B active. Which number sets the memory you need, and which sets the compute per token?</summary>

The total (671B) sets memory, because every expert must be loaded; in 8-bit form that is about 671 GB. The active count (37B) sets the compute per token. The compute saving is $1 - 37/671$, about 94.5%.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> A friend says "weights are updated for every token you send, in a dense model, so a mixture of experts must be cheaper to run because it updates fewer weights". What is wrong, and what is the correct reason?</summary>

Weights are updated only during training. When you send a token to a trained model, only the forward pass runs, and no weight changes. A mixture of experts is cheaper to run because the forward pass multiplies fewer weights per token. It also makes the training backward pass cheaper, but memory is not saved, because all experts stay loaded.

</details>

## Go deeper

- The slides cite Tunstall et al. (2022), Chapters 3 and 8, and Vaswani et al. (2017) for attention. They cite Shazeer et al. (2017), Jiang et al. (2024) and DeepSeek-AI (2024) for mixture of experts. None of these was opened for these notes.
- The model names, scores and prices in the landscape table are the slides' own (BenchLM 2026 and vendor pricing pages). Check current prices before using them.

## Check yourself

- I can list the six criteria for choosing a model and say which can rule a model out.
- I can name the five model families and what each is best at.
- I can write the attention formula, state what Q, K and V are, and run the four steps by hand.
- I can say where most of a transformer's parameters sit.
- I can explain that a mixture of experts saves compute per token but not memory, and why its router is not an agent.
- I can say why the architecture of Claude or GPT should be called undisclosed.

## Where to go next

The material here stops before the KV cache, number precision and GPU memory. Those, with latency, cost, self-hosting and reliability, are the rest of Part B. Those topics come in a later class.

- **Coming next**: [Efficient models and model tiering](/docs/bits/conversational-ai/session-5/efficient-models), [Quantisation, KV cache and paged attention](/docs/bits/conversational-ai/session-5/quantization-and-kv-cache), [Token economics and self-hosting](/docs/bits/conversational-ai/session-5/token-economics), then [Function calling and JSON schema](/docs/bits/conversational-ai/session-5/function-calling) and [ReAct and production agents](/docs/bits/conversational-ai/session-5/react-agents). Memory follows in session 6 ([Short-term memory and long-term memory](/docs/bits/conversational-ai/session-6/memory-types)).
- **Related**: [Conversation state and the turn loop](/docs/bits/conversational-ai/session-4/state-and-the-turn-loop), where the context is assembled that these choices serve.
