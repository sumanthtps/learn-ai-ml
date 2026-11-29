---
id: bits-conv-s5-efficient-models
title: "Efficient models and model tiering"
sidebar_label: "1 · Efficient models and tiering"
sidebar_position: 1
slug: /bits/conversational-ai/session-5/efficient-models
description: "Why attention gets expensive as inputs grow, how state space models avoid it, what small language models are for, and how a router, a validator and a fallback keep a cheap model in front of an expensive one."
tags: [bits, conversational-ai, efficiency, model-tiering]
---

**In one line.** Attention cost grows with the square of the input length, so efficient systems use cheaper architectures, small models for easy questions, and a cascade that escalates to a large model only when needed.

:::note Source and status
This chapter follows class meeting 5 (28 November 2026), from the opening recap to the start of quantisation. Model names, sizes and the "15 billion" boundary are as given in class. Where the speech recording garbled a name or number, a Correction note gives the intended idea. The cascade simulation, the practice questions and the notes marked "Added for this site" are not from the class. The code was run with numpy 2.5.5. No pictures are reused, because this part of the class had no slide figures that could be matched to it.
:::

:::tip Before you start
- You should know the model landscape and mixture of experts: see [Choosing models and mixture of experts](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts). This chapter only recaps it.
- You should know what attention and a token are: see [Transformer architecture](/docs/bits/conversational-ai/session-2/transformer-architecture).
- Reading time about 25 minutes, plus 5 minutes to run the two code blocks.
- After this chapter you can show why attention cost is quadratic, say what a state space model keeps instead, say when a small model is enough, and size the saving of a router and validator cascade.
:::

## In 30 seconds

- Think of a hospital.
- A cold goes to the nurse, a rare case goes to the specialist.
- Nobody pays a specialist to check every cold.

- Language models work the same way.
- Attention makes long inputs costly, so we try cheaper designs.
- Most questions are simple, so a small, fast, cheap model answers them.
- A checker sends the hard or doubtful ones to the large model.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Quadratic complexity | Work grows with the square of the input length | Double the tokens, four times the scores |
| State space model (SSM) | A model that carries a fixed-size state, with no attention | Mamba |
| Small language model (SLM) | A language model with fewer than 15 billion parameters | A 1.1 billion parameter model on a phone |
| Router | A small model that decides who answers | Simple question to the small model |
| Validator | A check on schema and confidence before the answer is sent | Is the JSON valid? Is the model sure? |
| Fallback | Switching model or provider on an error, timeout or rate limit | Provider A times out, provider B answers |
| Model tiering | Several models in layers: cheap first, expensive last | Small, then large |
| Quantisation | Storing weights in fewer bits | Next chapter |

## Recap: the model landscape

- Last class ended with mixture of experts.
- The full lesson is in [Choosing models and mixture of experts](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts).
- Here is the short version, in the order it was recapped.

- There are **frontier APIs**: the proprietary models such as Claude, Gemini and the GPT family.
- There are **mixture of experts** models, mostly open source.
- There are **open transformer models**, such as Gemma, in various versions and sizes. Qwen 3.5 and many others are listed too. Ollama also lists many models. They can be used for assignments and for building your own AI systems.
- A language model is called a **small language model** when it has fewer than 15 billion parameters. TinyLlama is very small, only 1.1 billion parameters.
- Small language models run on devices such as mobile phones. Apple has its own small language models too.
- Frontier APIs, mixture of experts, open transformers and small language models are all based on the **transformer architecture**.
- Under research are **state space models**, and there is a **hybrid** approach. Mamba, Jamba and Qwen 3.5 were named as examples. Some models combine transformer and state space layers.

:::note Correction
The recording renders "LLM" as "MLM" and "LSTM", Claude as "Cloud", Ollama as "Olama", and "Gemma" as "Gemmark". The model names "20.8" and "Qwen 3.5" were not confirmed against a source, and which Qwen release is a hybrid was not checked. Treat the examples as: TinyLlama (a transformer, 1.1 billion parameters), Mamba (a state space model) and Jamba (a hybrid of Mamba and transformer layers).
:::

:::warning Not confirmed
The class named Qwen 3.5 among the state space or hybrid models. This was not verified against the model's documentation. Check the architecture of any model you plan to use.
:::

## Why transformers are costly: the quadratic problem

So what is the main disadvantage of the transformer? It must compute attention, and attention has **quadratic complexity**.

### The attention formula

Attention is computed as:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^{T}}{\sqrt{d}}\right) V
$$

In words: compare every token's query with every token's key, turn the comparison scores into weights, and mix the values with those weights.

- $Q$ (queries) has shape $n \times d$, where $n$ is the number of tokens and $d$ is the model dimension.
- $K^{T}$ (keys, turned on their side) has shape $d \times n$.
- The product $QK^{T}$ has shape $n \times n$. That is the expensive step.

### A worked example with a pencil

Take the three tokens "I love cats". Every token is compared with all three, including itself.

1. The scores form a $3 \times 3$ table, which is 9 numbers.
2. With 6 tokens the table is $6 \times 6$, which is 36 numbers.
3. Doubling from 3 to 6 tokens made the table four times larger.
4. At 512 tokens there are 262,144 scores. At 2,048 tokens there are 4,194,304.

In words: every token looks at all tokens, so the work grows as the length times itself.

This is the picture of $O(n^2 \cdot d)$ ("big O of n squared times d"): $n^2$ scores, each needing a $d$-sized dot product.

- **Token visibility.** Every token sees all the tokens. As the token length increases, the number of comparisons increases with it.
- **Decoding.** During generation the sequence keeps getting longer. Each new token has to be compared with all earlier ones, so the cost of the query-key step keeps rising.
- **Context scaling.** With a 120K-token context window, computing attention means every token looks at about 120 thousand others.
- **Different sizes.** The model dimension can change from model to model. With 512, 2K, 8K or 128K tokens the cost grows large very quickly.

So research is going on: can another architecture reduce this quadratic complexity?

:::note Correction
Matrix multiplication of two square $n \times n$ matrices costs about $n^3$ multiply-adds, so a $2 \times 2$ product costs $2^3 = 8$. The $QK^{T}$ product is not square: it multiplies $n \times d$ by $d \times n$. It costs $n \cdot n \cdot d$ multiply-adds and produces $n^2$ scores. That is why attention is called quadratic in the length $n$. Also, 2K tokens means 2,048 tokens, and 2,048 squared is 4,194,304 (not "2,480 squared"). "85 tokens" in the recording is a garble; the point is that the square grows fast.
:::

## Code you can run: the cost of attention

We first print the score counts for the lengths above, check the shapes, and then compare attention with a simple left-to-right scan that does a fixed amount of work per token.

```python
import numpy as np

lengths = np.array([512, 2048, 8192, 128000])
scores = lengths.astype(np.int64) ** 2
for n, s in zip(lengths, scores):
    print(f"n={n:>7,}: n x n = {s:>15,} scores")

d = 64
q = np.ones((4, d))
k = np.ones((4, d))
print("Q shape", q.shape, "K^T shape", k.T.shape, "QK^T shape", (q @ k.T).shape)
print("multiply-adds for n x d times d x n:", 4 * d * 4, "= n*n*d")

for n in (1, 2, 4, 8):
    print(f"square {n} x {n} times itself: {n**3} multiply-adds (n cubed)")

print("doubling n multiplies n^2 by", (2048 * 2) ** 2 // 2048 ** 2)
print("one 128,000 x 128,000 matrix in fp16:", round(128000 ** 2 * 2 / 1e9, 1), "GB")

A, B, C, D = 0.9, 0.5, 1.0, 0.0
h = 0.0
ys = []
for xt in [1.0, 0.0, 0.0, 0.0, 0.0]:
    h = A * h + B * xt
    ys.append(C * h + D * xt)
print("SSM outputs:", np.round(ys, 4).tolist())

d_state = 16
print("n      attention n*n*d     scan n*d*d_state     ratio")
for n in (512, 2048, 8192, 32768, 128000):
    a = n * n * d
    s = n * d * d_state
    print(f"{n:>6,} {a:>18,} {s:>18,} {a / s:>9.1f}x")
```

**Reading the output**

- The four score counts are 262,144, 4,194,304, 67,108,864 and 16,384,000,000. At 128,000 tokens one score matrix has 16.4 billion entries.
- `QK^T shape (4, 4)` confirms the $n \times n$ result. The multiply-add count for the rectangular product is $4 \cdot 4 \cdot 64 = 1{,}024$, which is $n \cdot n \cdot d$.
- The square products cost 1, 8, 64 and 512 multiply-adds: the cube. This is the cost of a square multiply, not of attention.
- Doubling the length multiplies the score count by 4.
- Storing one 128,000 by 128,000 matrix in 16-bit numbers takes 32.8 GB. That is for one matrix.
- The scan outputs are 0.5, 0.45, 0.405, 0.3645 and 0.3281. An input seen once fades by 0.9 each step.
- The last table is the work of attention divided by the work of the scan, with the toy rules $n^2 d$ and $n \cdot d \cdot d_\text{state}$. The ratio equals $n / d_\text{state}$, from 32 times at 512 tokens to 8,000 times at 128,000. It is a toy count, not a speed test.

**Line by line**

- `h = A * h + B * xt` is one step of the state equation in the next section, with a one-number state.
- `q @ k.T` is the $QK^{T}$ product. `np.ones` is only there to give the shapes numbers to multiply.

## State space models: a fixed-size state instead of attention

- To reduce the $O(n^2 \cdot d)$ cost, the state space model (SSM) was introduced.
- Mamba is very popular.
- Its cost is reduced to $O(n \cdot d)$, big O of $n$ times $d$.
- There is **no attention mechanism** in it.
- This is still an area of active research.

### It looks like an RNN

A state space model is close to a recurrent network (RNN):

- An RNN is a chain of cells. Each cell takes an input $x_1, x_2, x_3, \dots$ and also the hidden state from the previous cell, and it produces an output.
- The previous hidden state flows into the next cell, so each step needs only the input and the one state before it.
- The state space model copies this idea. $h_{t-1}$ is the previous hidden state, and $x_t$ is the current input.

The state space equations are:

$$
h_t = A\,h_{t-1} + B\,x_t
$$

$$
y_t = C\,h_t + D\,x_t
$$

In words: the new state is the old state scaled by $A$ plus the new input scaled by $B$, and the output reads the state through $C$ and the input through $D$.

- $h_t$ is the hidden state, a summary of everything seen so far.
- $A, B, C, D$ are learned parameters.
- Popular models in this family are Mamba, S4 and Mamba 2.

### Worked example with small numbers

Let $A = 0.9$, $B = 0.5$, $C = 1$, $D = 0$ and a single input of $x_1 = 1$ followed by zeros.

1. $h_1 = 0.9 \cdot 0 + 0.5 \cdot 1 = 0.5$, so $y_1 = 0.5$.
2. $h_2 = 0.9 \cdot 0.5 + 0 = 0.45$.
3. $h_3 = 0.9 \cdot 0.45 = 0.405$, and so on.
4. The state is always one number, however many tokens went by.

- In words: the model never looks back at old tokens.
- It only carries a small, slowly fading summary, which is why the work grows in a straight line with the length.
- The code above printed these same values.

The only objective of these designs is to reduce the complexity of the models. A few models have recently appeared in this family, so a lot of research is going on to reduce this complexity.

:::note Added for this site
A fixed-size state means details far back can fade. This lossy recall is why hybrid models keep a few attention layers. The class named hybrids but did not describe this trade-off, so this note is our addition.
:::

## Small language models

- Small language models were defined above: fewer than 15 billion parameters.
- They are generally employed as **specialists**.
- They are the models of the current day, because to build agentic systems (AI agents) more of these small language models are very useful.

Examples with their sizes, as given:

| Family | Maker | Parameters (as given) |
| --- | --- | --- |
| Gemma | Google | 12 billion |
| Qwen | Alibaba | 0.8 to 9 billion |
| Granite | IBM | 3 to 8 billion |
| Phi | Microsoft | 3.8 billion, and many other versions |

Only a few are listed. Many more are available.

- They can be used mainly on phones and laptops.
- They can be downloaded easily.
- They can be fine-tuned on GPUs.

:::warning Sizes not confirmed
The sizes in the table are as stated in class. They were not checked against model cards today. Read the card of the exact version before you rely on a size, and note that each family has several versions.
:::

### Why a small model: the customer support picture

- Imagine a customer support system. 80% of the incoming questions are simple.
- You do not need a GPT-4-class model for those.
- You need a fast, cheap and accurate model.
- That is where small language models (SLMs) shine.

A production tip comes with this: calculate the saving. The calculation is done in this chapter's cascade section and again with real prices in [Token economics and self-hosting](/docs/bits/conversational-ai/session-5/token-economics).

## Model tiering: a cascade with a fallback

Whenever we build an AI system we can use **several models**. For a proprietary model you pay for the tokens, so using the right model for each request matters.

How the cascade works:

1. A request arrives.
2. A **router**, a small model, looks at it.
3. If it is a very simple question, the small model answers by itself.
4. If it cannot answer, the request goes to the **large model**.
5. A **validator** checks the answer: the schema and the confidence.
6. Good answers go to the user.

So you get good latency on the easy traffic.

There is also a **fallback** mechanism: switch the model or the provider on errors, timeouts or rate limits.

```mermaid
flowchart TB
    R["Request"] --> RT["Router<br/>small model"]
    RT --> SM["Small model<br/>answers"]
    SM --> V{"Validator<br/>schema and confidence"}
    V -->|"pass"| U["Reply to user"]
    V -->|"invalid or low confidence"| LG["Large model"]
    LG --> U
    SM -.->|"error, timeout, rate limit"| FB["Fallback:<br/>switch model or provider"]
    FB --> LG
```

**Figure: the cascade.**

- Read from the top.
- The solid path is the normal one.
- The dotted path is the fallback for failures.

### Worked example: what the cascade saves

Say the large model costs 1 unit per query and the small model costs 1/20 of that, 0.05. Say 80% of the queries are easy and go to the small model.

1. Small share: $0.8 \times 0.05 = 0.04$.
2. Large share: $0.2 \times 1 = 0.2$.
3. Total: $0.04 + 0.2 = 0.24$ units per query, so the saving is $1 - 0.24 = 76\%$.

In words: the bill is the weighted average of the two prices, and the large model's 20% still dominates it.

- Now add the validator.
- Suppose the small model is right on 95% of easy and 40% of hard queries, the large model is right 97% of the time, and the validator catches 70% of wrong small answers and sends them up.
- Wrong small answers: $0.8 \times 0.05 = 0.04$.
- Escalated: $0.04 \times 0.7 = 0.028$.
- Cost: $0.24 + 0.028 = 0.268$.

:::note Added for this site
The 1/20 price ratio, the 80% easy share and the accuracies above are our toy inputs. The class gave the idea of the cascade, not these numbers. The 76% figure is arithmetic on them, not a measurement.
:::

## Code you can run: a cascade you can measure

We compute the cost and quality of a cascade from the formulas above, then simulate 100,000 queries with a seeded random generator to check the formulas.

```python
import numpy as np

E, P, R, QE, QH, L = 0.8, 0.8, 0.05, 0.95, 0.40, 0.97

def tier(e, p, r, c, qe=QE, qh=QH, big=L):
    easy_sent = min(p, e)
    hard_sent = p - easy_sent
    wrong = easy_sent * (1 - qe) + hard_sent * (1 - qh)
    escalated = wrong * c
    cost = p * r + escalated + (1 - p)
    right = easy_sent * qe + hard_sent * qh + escalated * big + (1 - p) * big
    return cost, right

for c in (0.0, 0.7):
    cost, right = tier(E, P, R, c)
    print(f"catch rate {c}: cost {cost:.3f} saving {1 - cost:.1%} quality {right:.4f}")

print("all large: cost 1.000 quality", L)
print("all small: cost", R, "quality", round(E * QE + (1 - E) * QH, 4))
for p in (0.5, 0.8, 0.95, 1.0):
    cost, right = tier(E, p, R, 0.0)
    print(f"share to small {p:.2f}: saving {1 - cost:.1%} quality {right:.4f}")

rng = np.random.default_rng(7)
n = 100000
easy = rng.random(n) < E
to_small = np.zeros(n, dtype=bool)
order = np.argsort(~easy, kind="stable")
to_small[order[: int(P * n)]] = True
p_right = np.where(easy, QE, QH)
small_right = rng.random(n) < p_right
caught = rng.random(n) < 0.7
escalate = to_small & ~small_right & caught
big_right = rng.random(n) < L
cost = np.where(to_small, R, 0) + np.where(to_small, 0, 1) + escalate
right = np.where(to_small & ~escalate, small_right, big_right)
print("simulated cost", round(cost.mean(), 3), "quality", round(right.mean(), 4))
print("escalated share", round(escalate.mean(), 4))
```

**Reading the output**

- With no validator the cost is 0.240 and the saving 76.0%, as in the hand example. Quality is 0.9540, below the large model's 0.97.
- With a validator catching 70% of wrong answers, the cost rises to 0.268 (saving 73.2%) and quality rises to 0.9812.
- Sending more traffic to the small model saves more and costs quality: at 95% it saves 90% but quality falls to 0.8685. At 100% (all small) the saving is 95.0% and quality is 0.8400.
- The simulation prints cost 0.267 against 0.268 from the formula, and escalated share 0.0273 against 0.028. The small gaps are sampling noise from the seeded generator.

**A surprise worth keeping.**

- The cascade with a validator scores 0.9812, which is higher than the large model alone at 0.97.
- That is an artefact of the toy: it lets the large model try again on an independent roll.
- Real errors are correlated, because a hard question stays hard.
- Measure your own router and validator before believing a saving.

**Line by line**

- `min(p, e)` sends easy queries to the small model first. Only when `p` is larger than the easy share do hard queries go there too.
- `escalated = wrong * c` is the share of wrong small answers that the validator catches, and each one is paid for twice.
- `np.argsort(~easy, kind="stable")` lists easy queries first, so `to_small` marks the easiest ones.

## Lab: route queries between two models

Use the lab to change who answers and watch the cost and quality move. Its defaults give the 76.0% saving above.

import BitsModelTierLab from '@site/src/components/viz/BitsModelTierLab';

<BitsModelTierLab />

**What each control does**

- **easy share**: the fraction of queries that are simple.
- **sent to small**: the fraction the router sends to the small model.
- **small costs 1/N of large**: the price ratio. 20 means the small model costs 5% of the large one.
- **validator catch rate**: the fraction of wrong small answers that go up to the large model.
- **Play, Step, Reset**: reveal the ten queries one by one with their cost.

**Try it yourself**

1. Keep the defaults. The saving is 76.0% and answers right are 95.40%.
2. Set **sent to small** to 90%. The saving rises to 85.5% but answers right fall to 89.70%, because some hard queries now go to the small model.
3. Set **validator catch rate** to 70% with the defaults. The saving drops to 73.2% and answers right rise to 98.12%. You pay for some questions twice.
4. Set **easy share** to 50% with 80% sent to small. The saving stays at 76.0%, but answers right fall to 78.90%. The bill hides the quality loss, so you must measure both.

## Shrinking models: distillation, quantisation, pruning

- Shrinking a model is another way to make it cheaper: **distillation**, **quantisation** and **pruning**.
- These are taken up later.
- Quantisation comes next.

## Optimisation techniques: quantisation, the setup

- The next optimisation technique is quantisation.
- To learn quantisation we should first know what a **floating point format** is.
- Quantisation is how we make the models efficient.

- A floating point value is a decimal number, such as 5.68123.
- Deep neural networks have **weights**, which are the same as parameters.
- The values of the weights are such decimal numbers, and each can be positive or negative.

- We want to store them with high precision.
- We do not want to store 0.568 as a rounded 0.567: with the rounding the precision is lower, and with the exact value it is high.
- The full treatment of floating point formats and memory is in [Quantisation, KV cache and paged attention](/docs/bits/conversational-ai/session-5/quantization-and-kv-cache).

## Common mistakes

- **Calling any big matrix product cubic.** It feels right because square matrices cost $n^3$. Attention multiplies $n \times d$ by $d \times n$, which costs $n^2 d$. Use the shapes, not the slogan.
- **Treating the 15 billion line as a standard.** It feels precise, but it is a convention used in class. Compare models by the task, speed and memory you need.
- **Reading the cascade saving as a free lunch.** The router, the validator and the escalations cost money and time. Measure cost and quality together, as the lab shows.
- **Trusting the validator to be perfect.** A validator that checks the format passes a wrong answer in valid JSON. Add a confidence check and test it on your own data.

## Practice questions

:::note Added for this site
The recording had no quiz. These questions are written for the site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> How many attention scores does a sequence of 2,048 tokens produce per matrix?</summary>

$2{,}048^2 = 4{,}194{,}304$ scores. Each token is compared with every token, itself included.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What defines a small language model in class?</summary>

Fewer than 15 billion parameters. They are used as specialists, on phones and laptops, and in agentic systems.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> What happens to the score count when the context goes from 8K to 16K tokens?</summary>

It grows four times, since $(2n)^2 = 4n^2$. From 67,108,864 to 268,435,456.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> With $A = 0.9$, $B = 0.5$, $C = 1$, $D = 0$ and input $1, 0, 0$, what are $y_1, y_2, y_3$?</summary>

- $h_1 = 0.5$, so $y_1 = 0.5$.
- $h_2 = 0.9 \times 0.5 = 0.45$.
- $h_3 = 0.9 \times 0.45 = 0.405$.
- The old input fades but never grows the state.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A router sends 90% of traffic to a model that costs 1/20 of the large one. What share of the all-large cost remains?</summary>

$0.9 \times 0.05 + 0.1 \times 1 = 0.145$, so 14.5% remains and the saving is 85.5%. That matches the lab when quality is ignored.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Why can the simulation's cascade beat the large model on quality, and why should you not trust that?</summary>

- The toy gives the large model an independent second try on escalated queries, so two attempts beat one.
- Real errors are correlated: a hard question is hard for both models.
- Measure on real data.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> When should the fallback fire, and how is it different from the validator escalation?</summary>

The fallback fires on errors, timeouts or rate limits: the call failed. The validator escalation fires when the call worked but the answer is invalid or low confidence.

</details>

## Go deeper

- The original attention formula and architecture are in [Transformer architecture](/docs/bits/conversational-ai/session-2/transformer-architecture) and [Choosing models and mixture of experts](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts).
- No outside source was opened for this chapter. State space model papers (Mamba, S4) and the model cards named above were not read today.

## Check yourself

- I can explain why attention cost grows with the square of the length.
- I can say which matrix shapes appear in $QK^{T}$.
- I can write the state space update and say why its state does not grow.
- I can say when a small model is enough and sketch a router, validator and fallback.
- I can compute the cost saving of a cascade for a given share and price ratio.

## Where to go next

- **Next**: [Quantisation, KV cache and paged attention](/docs/bits/conversational-ai/session-5/quantization-and-kv-cache), for smaller number formats and the memory a running model needs.
- **Related**: [Token economics and self-hosting](/docs/bits/conversational-ai/session-5/token-economics), which prices the cascade.
