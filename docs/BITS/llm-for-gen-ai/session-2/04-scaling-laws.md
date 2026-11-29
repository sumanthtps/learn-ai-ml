---
id: bits-llm-scaling-laws
title: "Scaling Laws"
sidebar_label: "4 · Scaling laws"
sidebar_position: 4
slug: /bits/llm-for-gen-ai/session-2/scaling-laws
description: "How to choose model size and training tokens for a fixed compute budget: C = 6ND, parameter counting, Kaplan versus Chinchilla, tokens per parameter, overtraining for cheap inference, and fitting a power law to real small-model runs."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';
import BitsComputeAllocatorLab from '@site/src/components/viz/BitsComputeAllocatorLab';

> **Source:** BITS AIMLCZG536, Module 2 (LLM Training)

**In one line.** Before a pre-training run that costs millions and happens once, you fit how loss falls on cheap small models, then use that curve to choose how big the model should be and how many tokens it should read.

:::tip Before you start

- You know what pre-training does and why datasets are counted in tokens ([Pre-training objectives](/docs/bits/llm-for-gen-ai/session-2/pre-training-objectives) and [Pre-training data](/docs/bits/llm-for-gen-ai/session-2/pre-training-data)).
- You know what the model dimension d and the number of layers are ([Embeddings](/docs/bits/llm-for-gen-ai/session-1/embeddings) and [The LM head and context length](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length)).
- You are comfortable with powers of ten and logarithms.

Reading time: about 30 minutes. After this chapter you can:

- estimate the training compute of a dense model from $C = 6ND$ and its parameter count from $12 \times \text{layers} \times d^2$;
- split a compute budget into model size and training tokens under the Kaplan and Chinchilla rules;
- explain why modern small models are trained on far more than 20 tokens per parameter.

:::

## In 30 seconds

You have a fixed budget for a once-only project, say building a single bridge. Spend it on a wider bridge and you have less left for foundations; spend it on foundations and the bridge is narrower. Training an LLM is the same: compute buys either a bigger model or more training text. Scaling laws are the engineer's test models: build small versions cheaply, measure how they behave, draw the curve, and read off the best split for the real thing. Like any extrapolation, the curve is an estimate, not a promise.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| N | Number of model parameters | GPT-3: 175B |
| D | Number of training tokens (total, not unique) | GPT-3: 300B |
| C | Training compute in floating-point operations (FLOPs) | $6 \times 70\text{B} \times 1.4\text{T} = 5.88 \times 10^{23}$ |
| FLOP | One floating-point operation, such as one multiply or one add | A multiply-add is 2 FLOPs |
| Scaling law | A smooth, predictable rule for how loss falls as N, D or C grows | Loss falls 16% per 10x parameters (Kaplan) |
| Power law | $y = a x^{-\alpha}$, a straight line on log-log axes | $L = (N_c / N)^{0.076}$ |
| $\alpha$ (alpha) | The fitted exponent: how fast loss falls with scale | 0.05 to 0.1 in Kaplan's fits |
| Tokens per parameter | $D$ divided by $N$ | Chinchilla: $1.4\text{T} / 70\text{B} = 20$ |
| Compute-optimal | The cheapest split of compute that reaches a given loss | About 20 tokens per parameter |
| Overtraining | Training well past the compute-optimal token count | Llama 3 8B: about 1,900 tokens per parameter |

<Infographic
  src="/img/bits-llm/scaling-laws-big-picture.svg"
  alt="Planning a training run: a fixed budget C = 6ND, small models, fitted power-law loss curves and an extrapolation lead to a locked recipe and one big run; a table compares Kaplan's 5.37x model and 1.86x data with Chinchilla's 3.16x each for ten times the compute"
  caption="Follow the green row left to right, then down to the one big run; the purple table shows the two rules for spending ten times the compute"
/>

Read left to right: every box before "One big run" is cheap, and its job is to stop the expensive box from being a guess.

## The idea in plain words

Picture the person who signs the cheque for a training run. They ask two questions: how big is the model, and how much will it read? A bigger model and more data both buy capability, but both cost money, and the run happens once. If you choose a huge model with too little data, train it and find poor results, the money is gone.

The way out is to measure on small, cheap models first. Loss falls smoothly as models and data grow. Fit that curve, extend it, and read off the answer for the big run.

Two rules came out of such fits. Kaplan and colleagues (2020) said: grow the model much faster than the data. Hoffmann and colleagues (2022, the Chinchilla paper) said: grow them equally, about 20 tokens per parameter. The second rule showed that most big models of its day were undertrained. Today labs go further still and train small models far past 20 tokens per parameter, because a small model is cheaper to run once it is deployed.

## Worked example, step by step

1. **Compute of a known run.** Chinchilla has $N = 70\text{B}$ parameters and read $D = 1.4\text{T}$ tokens. $C = 6 \times 70 \times 10^9 \times 1.4 \times 10^{12} = 588 \times 10^{21} = 5.88 \times 10^{23}$ FLOPs.
2. **Split a new budget.** Take $C = 1.2 \times 10^{21}$ FLOPs and the rule $D = 20 \times N$. Substitute: $C = 6 \times N \times 20N = 120 N^2$. So $N = \sqrt{1.2 \times 10^{21} / 120} = \sqrt{10^{19}} = 3.16 \times 10^9$, about 3.2B parameters, and $D = 20 \times 3.16 \times 10^9 = 63.2 \times 10^9$, about 63B tokens.
3. **Ten times the budget.** With a fixed ratio, $C = 6rN^2$, so $N$ grows as the square root of $C$. Ten times the compute gives $\sqrt{10} = 3.16$ times the model and, because $D = rN$, 3.16 times the data. $3.16 \times 3.16 \approx 10$. That is the Chinchilla split.
4. **What 10 times the model buys (Kaplan).** Kaplan's fit is $L = (N_c / N)^{0.076}$. Multiply $N$ by 10 and $L$ is multiplied by $10^{-0.076} = 0.839$: about 16% lower loss for ten times the parameters.

In words: compute is parameters times tokens times six; a fixed tokens-per-parameter rule makes both grow as the square root of compute; and each tenfold increase in scale buys a modest, predictable drop in loss.

<Infographic
  src="/img/bits-llm/scaling-laws-worked-example.svg"
  alt="Four cards: Chinchilla's compute 6 x 70e9 x 1.4e12 = 5.88e23 FLOPs; a 1.2e21 budget split into 3.2B parameters and 63B tokens; ten times the budget scaling model and data by 3.16 each; and Kaplan's tenfold model giving a loss factor of 0.839"
  caption="Start at step 1, top left, and follow the arrows; each card holds one line of the arithmetic above"
/>

## The problem: one expensive run

Suppose you have a very large model. It can hold many capabilities. Or suppose you train a model on a very large dataset, with a huge number of training tokens, and it also gains many capabilities. Bigger models and more data both buy capability. So the question is how to come up with the two numbers N and D:

- **N** is the number of parameters of the model: 7B, 8B, 80B or 400B.
- **D** is the number of training tokens, the amount of text it reads.

You would like both to be very high, but you need money for that, because compute costs money. Training a large LLM costs millions of dollars and runs once. For a conventional dense Transformer, the research literature gives this rough estimate:

```text
C ≈ 6 × N × D   FLOPs
```

In words: training compute is about six floating-point operations per parameter per training token. That is two for the forward pass and four for the backward pass. It is a rough estimate for a conventional dense Transformer.

Now fix the budget. The money is fixed, so you have a choice. Either have a larger model, with more parameters, and less data. Or have a smaller model and train it on a larger dataset. How do you decide? Scaling laws answer that.

Before BERT and GPT-2, people were not thinking of training their own models. Once they started to, the cost forced the question, and scaling laws were worked out by experiment as research papers. The first scaling law came from Kaplan and colleagues in 2020. It gave the relation between loss and N, D and C. Many papers on scaling laws followed, but this is the first big one, and GPT-3 was developed on the basis of it.

**A reader would ask: what does "conventional dense Transformer" exclude?** In a dense model every parameter takes part in processing every token. In a mixture-of-experts (MoE) model only some experts run for each token, so N in $6ND$ should be the active parameters, not the total. The [pre-training costs](/docs/bits/llm-for-gen-ai/session-2/pre-training-recipes) chapter uses exactly that for DeepSeek-V3 (37B active of 671B).

## The solution: scaling laws

Why do we need scaling laws? Suppose you decide on a very large model with too little data, train it, and then find the performance is not good. The budget is gone, crores of rupees with it. Scaling laws let us predict the error when we change N, D or C. The equations let us extrapolate: we first train smaller models and observe their performance, then use the equations to predict the loss if we chose a bigger model, a bigger dataset or more compute.

Researchers found that loss (prediction error) drops in a smooth, predictable way as N, D or C grows. That rule is a scaling law.

- **Test cheap on small models.** Before you invest the whole budget in a larger model or a larger dataset or both, run smaller experiments. A loss curve from small experiments shows how loss behaves as N, D and C increase.
- **Lock the recipe before the big run.** Fix your design from those smaller experiments: model size, data mix and token budget, with confidence.

Scaling laws turn large-scale pre-training from largely empirical trial and error into a more systematic, data-driven optimisation process. But their predictions remain estimates, not guarantees.

## Kaplan et al., 2020: the first scaling laws

Kaplan and colleagues wrote the loss as power laws in N, D and C, each with its own constant exponent. The paper holds a lot of mathematical detail; only the important parts are kept here. GPT-3 followed this law.

**How to read these.** L is the loss (lower is better), measured against the number of parameters N, the number of training tokens D and the compute budget C. Each law has the form:

```text
L(N) = (N_c / N) ^ alpha_N
L(D) = (D_c / D) ^ alpha_D
L(C) = (C_c / C) ^ alpha_C
```

In words: a fixed constant divided by your scale, raised to a small power. Bigger N, D or C gives a smaller fraction, and so a lower loss. The equation describes how the loss behaves when you increase the parameters, the tokens or the compute. You can measure that on smaller experiments, as a loss curve, and then work out how many parameters and how many tokens the big run should have.

$\alpha$ (alpha) is the exponent fitted from experiments. It measures how fast loss falls as you scale up: a bigger $\alpha$ means faster improvement. Here $\alpha$ is small, about 0.05 to 0.1, so returns diminish. Each gain needs much more scale, but the gains are predictable. The paper's own fits are $\alpha_N = 0.076$ with $N_c = 8.8 \times 10^{13}$ (non-embedding parameters), $\alpha_D = 0.095$, and $\alpha_C = 0.050$ for compute-efficient training.

With those numbers the first code block prints `L(N)` for 100M, 1B, 10B and 100B parameters: 2.830, 2.376, 1.994 and 1.674. Each step is a factor of 0.839.

### Counting parameters

Each Transformer layer holds about $12 d^2$ weights: attention has $4d^2$ (the query, key, value and output matrices, each $d \times d$) and the feed-forward network has $8d^2$ (two matrices of $d \times 4d$). Multiply by the number of layers.

This is how GPT-3's size was counted under the Kaplan law. GPT-3 has 96 layers, and its embedding dimension is $d = 12{,}288$: every token is represented by a vector of 12,288 numbers.

```text
12 × 96 × 12,288² = 173,946,175,488 ≈ 174B
```

In words: twelve times the layer count times the model width squared.

:::note Correction
The formula gives 173.9B, not exactly 175B. $12 \times \text{layers} \times d^2$ counts only the attention and feed-forward weight matrices. It leaves out the token embedding table, position embeddings, biases and layer norms, which add the rest. Kaplan's paper uses this non-embedding count on purpose.
:::

### GPT-3 under the Kaplan law

The count above comes to about 175 billion parameters. The Kaplan law then settled GPT-3 at 175 billion parameters trained on only 300 billion tokens. That is about 1.7 tokens per parameter ($300\text{B} / 175\text{B} = 1.71$).

How exactly the paper's fits lead to that figure is left to the reader of the paper. What matters here is the order of decisions: first fix the number of parameters, then decide, from that, how many training tokens there should be. This was an important milestone. It was the first time scaling laws were developed, and GPT-3 was built with them.

**A reader would ask: the training ratio looks very low, is it?** Yes, 1.7 tokens per parameter is very low. That is how GPT-3 came out under this law.

:::note Correction
The 1.7 tokens per parameter is a consequence of the choices, not a constant inside Kaplan's law. Hoffmann et al. describe it this way: following Kaplan et al. and GPT-3's setup, many large models were trained on about 300 billion tokens, in line with increasing model size first. The paper itself does not give a tokens-per-parameter figure.
:::

- **Model size matters most.** Depth versus width barely matters.
- The approach fixed the parameter count first and then decided the tokens. So industry built huge models on little data.


## Chinchilla scaling (Hoffmann et al., 2022)

Chinchilla, a 2022 paper, ran its own experiments and reached a different answer. The Kaplan rule says: if you increase compute by 10 times, increase the model size by about 5 times but the data size by only about 2 times. The paper's exponents are $N \propto C^{0.73}$ and $D \propto C^{0.27}$; the code prints $10^{0.73} = 5.37$ and $10^{0.27} = 1.86$, which round to 5 and 2.

Follow the Kaplan rule from Chinchilla's budget for three more tenfold steps and the tokens per parameter fall from 20 to 6.93, 2.40 and 0.83 (second code block). The rule pushes towards ever larger models that each see less data.

Now ask the question. Today you have a budget of ₹1 crore, and tomorrow it is ₹10 crore, ten times as much. How will you change the number of parameters and the dataset size?

Chinchilla did the experiments and the mathematical derivation, and said: scale both equally. If your compute budget grows 10 times, increase both the dataset and the parameter count by about 3.2 times.

| Rule | 10× compute buys |
| --- | --- |
| Kaplan | 5× model, 2× data |
| Chinchilla | Scale both equally: about 3.2× each |

The 3.2 is the square root of 10: $10^{0.5} = 3.1623$, and $3.16 \times 3.16 \approx 10$.

**Rule of thumb: about 20 training tokens per parameter is compute-optimal.** Compute-optimal means "the cheapest route to a given loss", not a minimum loss. Given a loss target, it says how much compute you need to reach it. Train longer and the loss keeps falling; you just pay more per unit of improvement than a different split would.

The paper showed this with a model of its own, Chinchilla: 70 billion parameters, a small model compared with GPT-3's 175 billion, but trained on 1.4 trillion tokens. That applies the 20-tokens-per-parameter rule ($70\text{B} \times 20 = 1.4\text{T}$). Compare it with the 175 billion model trained on just 300 billion tokens. A smaller model trained on more tokens gave equal performance, and sometimes better, than these bigger models. This paper is another milestone in scaling laws. It holds a lot of mathematics, and how its numbers were derived is not needed here.

:::note Correction
The paper's headline is "for every doubling of model size, double the training tokens". The figure 20 is the ratio at Chinchilla's own size ($1.4\text{T} / 70\text{B}$), not a separate law. Its three estimation methods give exponents of about 0.46 to 0.54 for both N and D, so "3.2 times each" is a rounding of $10^{0.5}$. The same paper quotes Kaplan's advice for ten times the compute as about 5.5 times the model and 1.8 times the tokens; the exponents give 5.37 and 1.86. Sources opened 2026-11-08.
:::

**Existing large models were undertrained.** Chinchilla (70B) used the same compute as Gopher (280B) and beat it, as well as GPT-3 and MT-NLG. A smaller model with more data matched or beat bigger ones.

| Model | Parameters | Training tokens | Tokens per parameter |
| --- | --- | --- | --- |
| GPT-3 | 175B | 300B | 1.7 |
| Gopher | 280B | 300B | 1.1 |
| MT-NLG | 530B | 270B | 0.5 |
| Chinchilla | 70B | 1.4T | 20 |

The table is adapted from Hoffmann et al. (2022), Table 1, as also used in UMass CS685 teaching material. The ratios are printed by the first code block. Only the takeaway matters here; the paper's maths is not needed.

:::note Correction
"The same compute" is approximate. By $6ND$, Gopher's run is $5.04 \times 10^{23}$ FLOPs and Chinchilla's $5.88 \times 10^{23}$, a ratio of 1.17 (first code block). The paper quotes Gopher's budget as $5.76 \times 10^{23}$ FLOPs, because it counts FLOPs in more detail than $6ND$.
:::

## What the scaling laws leave you with, and what changed

The takeaway from the scaling laws dates from 2022, and practice is changing. Chinchilla says 20 training tokens per parameter. If your model is 8 billion parameters, that means 20 tokens per parameter, 160 billion training tokens ($8 \times 10^9 \times 20 = 1.6 \times 10^{11}$).

Today that is not what happens. Llama 3 8B was trained on 15 trillion tokens, about 1,900 tokens per parameter ($15 \times 10^{12} / (8 \times 10^9) = 1{,}875$), against Chinchilla's 20. People are evolving and building their own scaling laws. The Llama 3 research paper is very long, more than 100 pages, and explains the scaling-law experiments its authors ran and used.

There is also a scaling law for **test-time compute**. Reasoning models introduce thinking tokens, so you must decide how much compute, how much thinking, to allow during inference. Reasoning models of this kind (OpenAI o1, then DeepSeek-R1) started this line.

:::note Correction
The names for the first reasoning models were garbled in transcription. The family began with OpenAI o1 (2024), and DeepSeek-R1 followed in 2025 with an open recipe. Neither was opened for this chapter; only the order of events is stated.
:::

When you use a reasoning model for a reasoning task, you see the thinking traces during inference. How many of them should be allowed? Every token is counted, so the test-time-compute papers do what the older ones did: they run small experiments and extrapolate to larger ones.

Then there is **RL training compute**: how much training budget to give reinforcement learning (RL). Those papers again ran their own experiments and scaling laws. The DeepSeek-R1 paper is a good paper to look for on this.

So the idea of scaling laws is the same each time. You perform smaller-scale experiments and get the performance, trying all the permutations and combinations you like. Then you extrapolate to predict the loss, and from that you design the model: how many parameters and how many training tokens. That is the idea of scaling laws.

## Which organisations use a model like GPT-3?

Hardly any. A 175 billion parameter dense model is very bulky. Later chapters cover the optimisations, and what infrastructure you need even to load a 175B model.

**A reader would ask: what is a conventional dense Transformer versus a more modern one?** The answer is the one given where $6ND$ first appeared: in a dense model every parameter works on every token, while a mixture-of-experts model activates only part of its parameters per token, so its compute is counted on active parameters.

## Three ways to build a domain LLM

The scaling laws are about the minimum you need to understand how LLMs are pre-trained. What is more relevant is how to create a domain LLM, for finance, healthcare and similar fields. There are three different ways.

1. **Regular pre-training.** Create your own pre-training dataset and design your own LLM architecture, using scaling laws to settle the architectural details. Initialise the LLM with random weights and start a training loop on that dataset, D1. All the foundation models we see have gone through regular pre-training.
2. **Continued pre-training.** Start from an LLM already pre-trained on some dataset. You have your own domain-specific dataset, and you perform pre-training again on it. Pre-training from scratch is too resource-hungry for most teams, so you take an existing model whose weights are available, take your small domain corpus and continue training. A hands-on exercise in this course walks through exactly this.
3. **Retraining on combined data.** Retrain on D1 and your domain data D2 together. This is much less popular today.

The [next chapter](/docs/bits/llm-for-gen-ai/session-2/domain-adaptation) takes continued pre-training in detail.

## More from the course material

Scaling laws are not only about size. Meta trained smaller models on different data mixtures and used scaling laws to identify promising mixtures and predict downstream performance.

A scaling law, in general, says: spend more of X and Y improves smoothly and predictably, usually as a straight line on a log scale. Pre-training size is no longer the only X.

| Axis | Spend more of ... | ... and this improves | Real example |
| --- | --- | --- | --- |
| Pre-training (overtraining) | Training tokens, well beyond about 20 per parameter (Chinchilla-optimal) | Loss keeps falling with diminishing returns, and the smaller model is cheaper to serve | Llama 3 8B was trained on about 15T tokens, about 1,900 tokens per parameter |
| Test-time compute | Thinking tokens or repeated attempts at inference | Accuracy on reasoning tasks rises roughly with $\log(\text{compute})$ | o1 and DeepSeek-R1 improve as they are allowed to think longer |
| RL training compute (emerging) | Reinforcement-learning (RL) steps on verifiable tasks such as maths and code | Reasoning accuracy; responses also grow longer | DeepSeek-R1-Zero's response length grew steadily during RL |

Why overtrain? Chinchilla minimises training compute only. A deployed model is then run for every user request, and each generated token costs about `2N` FLOPs (one forward pass). A smaller model that reached the same loss by reading more tokens costs more to train but less every time it is used. The fourth code block puts numbers on this: under the Chinchilla paper's fitted loss formula, an 8B model needs 36.56T tokens to match a 32B compute-optimal model, and the extra training pays for itself after about 24T served tokens.

**Why it matters:** the same method, small-scale experiments and then extrapolation, now plans how much to spend on thinking and on RL, not just on model size.

## Code you can run

All blocks run on CPU with Python 3.12.4, numpy 2.5.4 and torch 2.15.0. Blocks 1, 2 and 4 take under a second; block 3 trains five small models and takes about 25 seconds on a laptop CPU. Constants not printed by the code come from Kaplan et al. (2020) and Hoffmann et al. (2022), opened 2026-11-07 and again on 2026-11-08.

### Parameter count and compute table

First we compute GPT-3's parameter count exactly, the compute and tokens per parameter of five well-known runs, and Kaplan's loss at four model sizes.

```python
import numpy as np

layers, d = 96, 12_288
n_gpt3 = 12 * layers * d**2
print(f"12 x {layers} x {d:,}^2 = {n_gpt3:,}  ({n_gpt3 / 1e9:.1f}B)")
print(f"per layer: attention 4d^2 = {4 * d**2:,}  FFN 8d^2 = {8 * d**2:,}")

models = ["GPT-3", "Gopher", "MT-NLG", "Chinchilla", "Llama 3 8B"]
N = np.array([175e9, 280e9, 530e9, 70e9, 8e9])
D = np.array([300e9, 300e9, 270e9, 1.4e12, 15e12])
C = 6 * N * D
ratio = D / N

print(f"\n{'model':12} {'N':>8} {'D':>8} {'tokens/param':>13} {'C = 6ND':>10}")
for m, n, t, r, c in zip(models, N, D, ratio, C):
    print(f"{m:12} {n / 1e9:7.0f}B {t / 1e9:7.0f}B {r:13.1f} {c:10.2e}")

g, ch = C[1], C[3]
print(f"\nChinchilla / Gopher compute by 6ND: {ch / g:.2f}")
print(f"10**0.5 = {10**0.5:.4f}   so 3.16 x 3.16 = {10**0.5 * 10**0.5:.1f}")
print(f"Kaplan split: 5 x 2 = {5 * 2}")
print(f"Kaplan exponents: 10**0.73 = {10**0.73:.2f}  10**0.27 = {10**0.27:.2f}")

alpha_N, N_c = 0.076, 8.8e13
for n in (1e8, 1e9, 1e10, 1e11):
    print(f"Kaplan L(N) = (N_c / N)^alpha_N at N = {n:.0e}: {(N_c / n) ** alpha_N:.3f}")
print(f"each 10x in N multiplies loss by 10**-0.076 = {10 ** -alpha_N:.3f}")
```

```text
12 x 96 x 12,288^2 = 173,946,175,488  (173.9B)
per layer: attention 4d^2 = 603,979,776  FFN 8d^2 = 1,207,959,552

model               N        D  tokens/param    C = 6ND
GPT-3            175B     300B           1.7   3.15e+23
Gopher           280B     300B           1.1   5.04e+23
MT-NLG           530B     270B           0.5   8.59e+23
Chinchilla        70B    1400B          20.0   5.88e+23
Llama 3 8B         8B   15000B        1875.0   7.20e+23

Chinchilla / Gopher compute by 6ND: 1.17
10**0.5 = 3.1623   so 3.16 x 3.16 = 10.0
Kaplan split: 5 x 2 = 10
Kaplan exponents: 10**0.73 = 5.37  10**0.27 = 1.86
Kaplan L(N) = (N_c / N)^alpha_N at N = 1e+08: 2.830
Kaplan L(N) = (N_c / N)^alpha_N at N = 1e+09: 2.376
Kaplan L(N) = (N_c / N)^alpha_N at N = 1e+10: 1.994
Kaplan L(N) = (N_c / N)^alpha_N at N = 1e+11: 1.674
each 10x in N multiplies loss by 10**-0.076 = 0.839
```

**Reading the output.** GPT-3's weight matrices hold 173,946,175,488 parameters, of which each layer's feed-forward part is twice its attention part. The tokens-per-parameter column reproduces 1.7, 1.1, 0.5 and 20. Llama 3 8B comes out at 1,875, which is the "about 1,900". The surprise is the last compute figure: by $6ND$, the 8B model's 15T-token run (7.20e23) used more compute than Chinchilla 70B (5.88e23). Small does not mean cheap to train. If the GPT-3 count had come out near 1.7 trillion, you would have squared the layer count instead of d.

**Line by line.**

- `d**2` with `d = 12_288` stays an exact Python integer, so the full 12-digit count prints without rounding.
- `(N_c / n) ** alpha_N` is Kaplan's `L(N)`; the loss is in nats per token on Kaplan's training text, so it can only be compared with other numbers from that paper.

### A budget allocator

Next we write the allocator from the worked example, $N = \sqrt{C / (6r)}$ and $D = rN$, and check it against Chinchilla's own numbers and against the Kaplan rule.

```python
import math


def allocate(C, r):
    N = math.sqrt(C / (6 * r))
    return N, r * N


def show(label, C, r):
    N, D = allocate(C, r)
    print(f"{label:28} C {C:.2e}  N {N / 1e9:7.1f}B  D {D / 1e12:6.2f}T  6ND {6 * N * D:.2e}")
    return N, D


show("hand example, r = 20", 1.2e21, 20)
C_chin = 6 * 70e9 * 1.4e12
print(f"Chinchilla budget 6 x 70B x 1.4T = {C_chin:.3e} FLOPs")
show("Chinchilla rule, r = 20", C_chin, 20)
show("GPT-3 ratio, r = 1.7", C_chin, 1.7)
show("Llama 3 8B ratio, r = 1875", C_chin, 1875)
show("Gopher budget, r = 20", 5.76e23, 20)

print("\nTen times the compute:")
n1, d1 = allocate(C_chin, 20)
n10, d10 = allocate(10 * C_chin, 20)
print(f"  fixed ratio (Chinchilla): model x{n10 / n1:.2f}  data x{d10 / d1:.2f}")

kN, kD = 0.73, 0.27
print(f"  Kaplan exponents N~C^{kN}, D~C^{kD}: model x{10**kN:.2f}  data x{10**kD:.2f}")
N_k, D_k = n1, d1
for step in range(1, 4):
    N_k, D_k = N_k * 10**kN, D_k * 10**kD
    print(f"  after {10**step:>5}x compute, Kaplan path: N {N_k / 1e9:8.0f}B  "
          f"D {D_k / 1e12:5.2f}T  tokens/param {D_k / N_k:5.2f}")
```

```text
hand example, r = 20         C 1.20e+21  N     3.2B  D   0.06T  6ND 1.20e+21
Chinchilla budget 6 x 70B x 1.4T = 5.880e+23 FLOPs
Chinchilla rule, r = 20      C 5.88e+23  N    70.0B  D   1.40T  6ND 5.88e+23
GPT-3 ratio, r = 1.7         C 5.88e+23  N   240.1B  D   0.41T  6ND 5.88e+23
Llama 3 8B ratio, r = 1875   C 5.88e+23  N     7.2B  D  13.56T  6ND 5.88e+23
Gopher budget, r = 20        C 5.76e+23  N    69.3B  D   1.39T  6ND 5.76e+23

Ten times the compute:
  fixed ratio (Chinchilla): model x3.16  data x3.16
  Kaplan exponents N~C^0.73, D~C^0.27: model x5.37  data x1.86
  after    10x compute, Kaplan path: N      376B  D  2.61T  tokens/param  6.93
  after   100x compute, Kaplan path: N     2019B  D  4.85T  tokens/param  2.40
  after  1000x compute, Kaplan path: N    10842B  D  9.04T  tokens/param  0.83
```

**Reading the output.** The hand example comes back as 3.2B parameters and 0.06T (63B) tokens. Feeding in Chinchilla's budget of about $5.9 \times 10^{23}$ FLOPs with $r = 20$ returns exactly 70.0B and 1.40T, so the allocator inverts $6ND$ correctly. The same budget at GPT-3's ratio would have bought a 240B model on 0.41T tokens, which is close to Gopher's shape; at Llama 3 8B's ratio, a 7.2B model on 13.56T tokens.

Gopher's quoted budget with $r = 20$ gives 69.3B and 1.39T; the Chinchilla paper's own table gives 67B and 1.5T for that budget, so the rule of thumb is close but not exact. The $6ND$ column must always equal $C$; if it did not, `allocate` would be wrong.

**Line by line.**

- `N = math.sqrt(C / (6 * r))` comes from substituting $D = rN$ into $C = 6ND$, which gives $C = 6rN^2$.
- `N_k * 10**kN` applies Kaplan's exponents one tenfold step at a time. Because $0.73 + 0.27 = 1$, each step keeps $6ND$ equal to ten times the previous budget.

### Fit a power law to real small models

Now we measure a scaling curve ourselves: five character-level Transformers of increasing width, each trained for the same 300 steps on the source code of Python's `json` module, then a straight-line fit of log loss against log parameters.

```python
import inspect
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(4)
text = inspect.getsource(json)
chars = sorted(set(text))
data = torch.tensor([chars.index(c) for c in text])
split = int(0.9 * len(data))
train, val = data[:split], data[split:]
V, CTX, STEPS = len(chars), 64, 300
print(f"characters: {len(data):,}  vocabulary: {V}")


def batch(src, g, size=32):
    i = torch.randint(0, len(src) - CTX - 1, (size,), generator=g)
    x = torch.stack([src[j:j + CTX] for j in i])
    return x, torch.stack([src[j + 1:j + CTX + 1] for j in i])


class CharLM(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.emb, self.pos = nn.Embedding(V, d), nn.Embedding(CTX, d)
        layer = nn.TransformerEncoderLayer(d, max(1, d // 16), 4 * d, 0.0, batch_first=True)
        self.body = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(d, V)
        self.mask = nn.Transformer.generate_square_subsequent_mask(CTX)

    def forward(self, x):
        h = self.emb(x) + self.pos(torch.arange(x.shape[1]))
        return self.head(self.body(h, mask=self.mask, is_causal=True))


sizes, losses = [], []
for d in (8, 16, 32, 64, 96):
    torch.manual_seed(0)
    model, g = CharLM(d), torch.Generator().manual_seed(1)
    n = sum(p.numel() for name, p in model.named_parameters() if "emb" not in name and "pos" not in name)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(STEPS):
        x, y = batch(train, g)
        loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        gv = torch.Generator().manual_seed(2)
        vl = np.mean([F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1)).item()
                      for x, y in (batch(val, gv) for _ in range(20))])
    sizes.append(n)
    losses.append(vl)
    print(f"d={d:3d}  non-embedding params {n:7,}  validation loss {vl:.3f}")

for k in (5, 4):
    lx, ly = np.log(sizes[:k]), np.log(losses[:k])
    slope, intercept = np.polyfit(lx, ly, 1)
    r2 = 1 - np.sum((ly - (intercept + slope * lx)) ** 2) / np.sum((ly - ly.mean()) ** 2)
    print(f"fit on {k} models: L = {np.exp(intercept):.2f} * N^-{-slope:.3f}   R^2 (log scale) {r2:.3f}")
print(f"first-four fit predicts {np.exp(intercept) * sizes[4] ** slope:.3f} for d=96; measured {losses[4]:.3f}")
```

```text
characters: 14,020  vocabulary: 83
d=  8  non-embedding params   2,491  validation loss 2.747
d= 16  non-embedding params   7,971  validation loss 2.420
d= 32  non-embedding params  28,147  validation loss 2.167
d= 64  non-embedding params 105,363  validation loss 1.839
d= 96  non-embedding params 231,731  validation loss 1.876
fit on 5 models: L = 5.49 * N^-0.090   R^2 (log scale) 0.962
fit on 4 models: L = 6.27 * N^-0.105   R^2 (log scale) 0.995
first-four fit predicts 1.707 for d=96; measured 1.876
```

**Reading the output.** The first four models fall on a near-perfect power law: R squared 0.995 on log axes, with exponent 0.105. That is in the same 0.05 to 0.1 range as Kaplan's exponents, though on a toy this small the match is partly luck.

Then the method fails, usefully. Extrapolating the four-model line to the largest model predicts 1.707, but it measured 1.876, worse than the $d = 64$ model. The largest model read the same 614,400 character positions as the others (300 steps of 32 windows of 64), which is 2.65 positions per parameter, and the training text is only 12,618 characters, so it saw each character about 49 times. It is limited by data and training steps, not by size.

That is the Chinchilla lesson in miniature: a fixed token budget caps what a bigger model can show. We did not test whether the $d = 96$ model is undertrained or overfitting; training it longer and comparing training with validation loss would tell them apart.

**Line by line.**

- `inspect.getsource(json)` reads a text that ships with Python, so the block needs no download. The text differs between Python versions; these numbers are for 3.12.4.
- `if "emb" not in name and "pos" not in name` counts parameters the way Kaplan does, without the embedding tables.
- `np.polyfit(lx, ly, 1)` fits a straight line to log loss against log N. The slope is minus alpha, and the exponential of the intercept is the constant $a$ in $L = a N^{-\alpha}$.

### Why overtraining small models pays at inference

Last, we use the Chinchilla paper's fitted loss formula, $L(N, D) = 1.69 + \dfrac{406.4}{N^{0.34}} + \dfrac{410.7}{D^{0.28}}$, to find the compute-optimal model at Chinchilla's budget, then ask how many tokens smaller models need to reach the same loss.

```python
import numpy as np

E, A, B, alpha, beta = 1.69, 406.4, 410.7, 0.34, 0.28


def loss(N, D):
    return E + A / N**alpha + B / D**beta


def tokens_for(target, N):
    gap = target - E - A / N**alpha
    return np.inf if gap <= 0 else (B / gap) ** (1 / beta)


print(f"Gopher     280B on 0.3T: L = {loss(280e9, 300e9):.4f}")
print(f"Chinchilla  70B on 1.4T: L = {loss(70e9, 1.4e12):.4f}")

C = 6 * 70e9 * 1.4e12
Ns = np.logspace(9.5, 12, 2000)
Ls = loss(Ns, C / (6 * Ns))
best = Ns[np.argmin(Ls)]
print(f"\nAt C = {C:.2e}: lowest fitted loss at N = {best / 1e9:.0f}B, "
      f"D = {C / (6 * best) / 1e12:.2f}T, tokens/param {C / (6 * best) / best:.0f}, L = {Ls.min():.4f}")

target, N0 = Ls.min(), best
print(f"\nSame loss {target:.4f} from smaller, longer-trained models:")
print(f"{'N':>6} {'D needed':>9} {'tok/param':>9} {'train C':>9} {'FLOPs/token served':>19}")
for N in (N0, 16e9, 8e9):
    D = tokens_for(target, N)
    print(f"{N / 1e9:5.0f}B {D / 1e12:8.2f}T {D / N:9.0f} {6 * N * D:9.2e} {2 * N:19.1e}")

N1 = 8e9
extra = 6 * N1 * tokens_for(target, N1) - C
saved = 2 * N0 - 2 * N1
print(f"\n8B costs {extra:.2e} more FLOPs to train and saves {saved:.1e} per served token")
print(f"break-even after serving {extra / saved / 1e12:.0f}T tokens")
```

```text
Gopher     280B on 0.3T: L = 1.9933
Chinchilla  70B on 1.4T: L = 1.9366

At C = 5.88e+23: lowest fitted loss at N = 32B, D = 3.02T, tokens/param 93, L = 1.9300

Same loss 1.9300 from smaller, longer-trained models:
     N  D needed tok/param   train C  FLOPs/token served
   32B     3.02T        93  5.88e+23             6.5e+10
   16B     7.47T       467  7.17e+23             3.2e+10
    8B    36.56T      4571  1.76e+24             1.6e+10

8B costs 1.17e+24 more FLOPs to train and saves 4.9e+10 per served token
break-even after serving 24T tokens
```

**Reading the output.** The formula agrees that Chinchilla beats Gopher (1.9366 against 1.9933) on similar compute. The surprise is the next line. At Chinchilla's own budget, this fitted formula puts the lowest loss at a 32B model on 3.02T tokens, 93 tokens per parameter, not at 70B and 20. The Chinchilla paper used three estimation methods; the 20-tokens rule matches the other two (its Table 3 gives 67B for Gopher's budget), and this formula is the third. Treat "20 tokens per parameter" as a rule of thumb with real uncertainty, not a constant of nature.

The rest of the table is the overtraining argument. Halving the model to 16B costs 22% more training compute ($7.17 \times 10^{23}$ against $5.88 \times 10^{23}$) and halves the cost of every served token. Going to 8B needs 36.56T tokens and three times the training compute, but once the model has generated about 24T tokens for users, the cheaper inference has paid for it. A model used by many people passes that point quickly.

**Line by line.**

- `tokens_for` solves $L(N, D) = \text{target}$ for $D$. If the target is below what infinite data can give at that N ($E + A / N^\alpha$), no $D$ is enough and it returns infinity.
- `2 * N` is the approximate forward-pass cost per token, $2N$: one multiply and one add per parameter. Training's $6N$ adds the backward pass.

:::warning
The overtraining numbers rest on one fitted formula and on `2N` FLOPs per served token. They ignore memory, batching and hardware, and the formula was fitted on models from 70 million to just over 16 billion parameters, trained on 5 to 500 billion tokens. The 36.56T-token figure is far outside that range, so it is an extrapolation. Use the code to reason about the trade-off, not to plan a real run.
:::

## Try it in the lab

Move the compute budget and switch the rule, and watch N and D, because a fixed tokens-per-parameter rule grows both as the square root of compute, while Kaplan's rule grows the model much faster than the data.

<BitsComputeAllocatorLab />

**What each control does.**

- **compute** sets the budget $C$ as a multiple of Chinchilla's $5.88 \times 10^{23}$ FLOPs, from 0.001x to 1000x in steps of a quarter power of ten (1.78x per step).
- **rule** picks how C is split: Chinchilla's 20 tokens per parameter, Kaplan's exponents ($N$ as $C^{0.73}$, $D$ as $C^{0.27}$, starting from Chinchilla's 70B and 1.4T), GPT-3's 1.7 or Llama 3 8B's 1,875 tokens per parameter.

**Try it yourself.**

1. Leave the defaults: 1x and the Chinchilla rule. The lab gives 70.0B parameters and 1.40T tokens, 20 tokens per parameter, the numbers the allocator block printed. Open "show data" to see all four rules at this budget: every row's $6ND$ is $5.88 \times 10^{23}$.
2. Switch the rule to the GPT-3 ratio, then to the Llama 3 8B ratio. The same budget buys 240.1B parameters on 0.41T tokens, then 7.2B on 13.56T. The compute is identical; only the split changes.
3. Pick Kaplan and move compute to 10x. The model jumps to 375.9B on 2.61T tokens, 6.93 tokens per parameter. At 1000x it reaches 10,841.7B on 9.04T, 0.83 tokens per parameter. Switch to Chinchilla at 10x for contrast: 221.4B on 4.43T, 3.16 times each, and the ratio stays at 20.

## Common mistakes

- **Reading "compute-optimal" as "best model".** The word "optimal" suggests the lowest loss. It means the cheapest compute for a given loss; train longer and loss keeps falling, as Llama 3 8B's 1,875 tokens per parameter shows.
- **Using total parameters for an MoE model in $6ND$.** The headline number is the total. Compute is spent only by the active parameters, so use those (37B, not 671B, for DeepSeek-V3).
- **Counting unique tokens as D.** Unique tokens make up the vocabulary. D counts every training token, repeats included.
- **Extrapolating a fit past the point where it bends.** A clean line on four small models feels like a law. The fifth model above missed the extrapolation by 0.169 because its data was too small; always check that the largest small-scale runs still sit on the line before trusting the extrapolation.
- **Treating 20 tokens per parameter as exact.** It is a rule of thumb. The Chinchilla paper's own fitted formula prefers about 93 at the same budget, and inference costs push real models far higher.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> A dense model has 7B parameters and is trained on 2T tokens. What is its training compute, and how many tokens per parameter did it see?</summary>

$C = 6 \times 7 \times 10^9 \times 2 \times 10^{12} = 8.4 \times 10^{22}$ FLOPs. Tokens per parameter: $(2 \times 10^{12}) / (7 \times 10^9) = 286$, far beyond Chinchilla's 20, so the model is overtrained in the Chinchilla sense.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A model has 32 layers and $d = 4{,}096$. Roughly how many non-embedding parameters does it have?</summary>

$12 \times 32 \times 4{,}096^2 = 12 \times 32 \times 16{,}777{,}216 = 6{,}442{,}450{,}944$, about 6.4B. The embedding table and other small pieces come on top, which is why such a model is usually called 7B.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> You have $10^{24}$ FLOPs and follow the 20-tokens rule. What $N$ and $D$ do you choose? What would Kaplan's rule do with 10 times that budget?</summary>

$N = \sqrt{10^{24} / 120} = \sqrt{8.33 \times 10^{21}} \approx 9.1 \times 10^{10}$, about 91B, and $D = 20N \approx 1.8\text{T}$. With 10 times the compute, the 20-tokens rule scales both by 3.16. Kaplan's exponents would scale the model by 5.37 and the data by 1.86, so the tokens per parameter would drop from 20 to about 6.9.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why did Chinchilla 70B beat Gopher 280B with about the same compute?</summary>

Gopher spent its compute on parameters and read only 300B tokens, about 1.1 per parameter, so it was undertrained. Chinchilla spent the same budget on a quarter of the parameters and almost five times the tokens. Under a scaling law where loss depends on both N and D, the balanced split reaches a lower loss: 1.9366 against 1.9933 by the paper's fitted formula.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> A company will serve its model to millions of users. Why might it train an 8B model on 15T tokens instead of a compute-optimal larger model, and what would make that choice wrong?</summary>

Training cost is paid once; inference cost is paid for every token served, at about `2N` FLOPs. A smaller model trained longer can match a larger model's loss, and every request then costs a fraction as much. With enough traffic, the extra training compute is repaid (about 24T served tokens in the fourth code block). The choice is wrong when the model will serve little traffic, when the training data runs out (repeated data teaches less), or when the target loss is below what the small model can reach at any data size.

</details>

## Go deeper

- Jared Kaplan et al., *Scaling Laws for Neural Language Models* (2020), arXiv 2001.08361, opened 2026-11-07 and 2026-11-08 (exponents, $N_c$, $12 \times \text{layers} \times d^2$, $C \approx 6N$ per token, $N \propto C^{0.73}$).
- Jordan Hoffmann et al., *Training Compute-Optimal Large Language Models* (2022), arXiv 2203.15556, opened 2026-11-07 and 2026-11-08 (exponents 0.46 to 0.54 against Kaplan's 0.73 and 0.27, Table 1 sizes and tokens, Gopher budget $5.76 \times 10^{23}$ FLOPs, Table 3, fitted loss formula).
- Listed in the course material and not re-opened: *The Llama 3 Herd of Models* (Meta, 2024); the DeepSeek-R1 paper; *A Survey of Large Language Models* (arXiv 2303.18223); Hugging Face, "The Smol Training Playbook".

## Check yourself

- [ ] I can estimate the training compute of a dense model from N and D.
- [ ] I can count a Transformer's non-embedding parameters from its layers and width, and say what the count leaves out.
- [ ] I can split a compute budget into N and D for a given tokens-per-parameter rule.
- [ ] I can explain the difference between Kaplan's 5x-and-2x and Chinchilla's 3.2x-each split, and why 3.2 is the square root of 10.
- [ ] I can explain why "compute-optimal" is not "lowest loss", and why small models are overtrained on purpose.
- [ ] I can fit a power law to measured losses and spot when the extrapolation breaks.
- [ ] I can name the two newer scaling axes, test-time compute and RL training compute.

## Where to go next

- Next: [Domain adaptation and continued pre-training](/docs/bits/llm-for-gen-ai/session-2/domain-adaptation), where scaling laws size BloombergGPT to its finance data.
- Related: [Pre-training recipes, costs and what comes out](/docs/bits/llm-for-gen-ai/session-2/pre-training-recipes), which applies $6ND$ to Llama 3.1 405B and DeepSeek-V3.
