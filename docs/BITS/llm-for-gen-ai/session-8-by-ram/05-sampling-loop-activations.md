---
id: bits-llm-ram-s8-sampling
title: "Top-k against top-p, the generation loop and stop rules, and GELU, Swish and gated activations"
sidebar_label: "5 · Sampling, loop, activations"
sidebar_position: 5
slug: /bits/llm-for-gen-ai/session-8-by-ram/sampling-loop-activations
description: "Sample questions 6, 7 and 8 worked in full: a distribution where top-k and top-p diverge, the four steps of the autoregressive loop, three stop criteria and the binding limit for a 4,096-token window, and why modern models use GELU, Swish and gated units instead of ReLU."
tags: [bits, llm, revision, decoding]
---

import Infographic from '@site/src/components/Infographic';
import BitsDecodingLab from '@site/src/components/viz/BitsDecodingLab';

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 8 · Prof. Prasad P. Ramanathan · 12 December 2026.

**In one line.** Top-k keeps a fixed number of tokens while top-p keeps a fixed share of probability, generation is a four-step loop with three ways to stop, and smooth gated activations let a feed-forward layer learn how much signal to pass.

:::tip Before you start

- [Decoding: greedy, top-k and top-p](/docs/bits/llm-for-gen-ai/session-5/decoding) and [autoregressive generation](/docs/bits/llm-for-gen-ai/session-5/autoregressive-generation) from Session 5.
- [Activations and the gated feed-forward network](/docs/bits/llm-for-gen-ai/session-4/activations-and-gated-ffn) from Session 4.
- Reading time: about 35 minutes. After this chapter you can:
  - construct a distribution where top-k and top-p diverge and say which is stricter;
  - list the four loop steps and the three stop criteria, and compute the binding token limit;
  - explain ReLU against GELU, Swish and SwiGLU in a few lines.

:::

:::note Source and status

- Follows the class of 12 December 2026 from the top-k question to the activation question, with slides 15 to 18 of the sample-question deck.
- Code ran with Python 3.12 and NumPy. The decoding lab is an existing lab from Session 5.

:::

## In 30 seconds

- A talent show lets through "the top 3 acts" (top-k) or "enough acts to cover 80% of the audience votes" (top-p). If one act wins 85% of votes, the second rule lets in only that act.
- Writing a reply is a loop: read the text so far, pick the next word, add it, check whether to stop.
- An activation is a dimmer switch. ReLU is an on and off switch. A gated unit learns how bright to go.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Top-k | Keep the $k$ most likely tokens | $k = 3$ keeps 3 |
| Top-p | Keep the fewest top tokens whose probabilities reach $p$ | $p = 0.80$ |
| Autoregressive loop | Predict, pick, append, check, repeat | Four steps |
| Stop token | A special token that ends the reply | End of turn |
| `max_new_tokens` | The user's cap on generated tokens | 1,800 |
| Context window | The model's total token limit, prompt plus reply | 4,096 |
| GELU, Swish | Smooth curves that replace ReLU | $x\,\sigma(x)$ for Swish |
| SwiGLU | A Swish branch multiplied by a second linear branch | Gate times value |

## Sample question 6: top-k against top-p

- The question: construct, or describe, a distribution where **top-k and top-p diverge**, and explain which is **more restrictive** in that case.
- Draw the distribution as bars for the probabilities. The picture does the work.

### Sharply peaked

- In top-p you pick tokens, each with a probability, and look at the **cumulative probability**. Choose only the tokens needed to reach a threshold, say 0.80.
- The top token has 0.85. Its own cumulative probability already exceeds 0.80, so top-p keeps **just that one token**.
- If you chose top-k with $k = 3$, you would keep the top three: 0.85, 0.08 and 0.04. Two more tokens enter, including some low-probability ones.
- So in a sharply peaked distribution **top-p is more restrictive**.

### Very flat

- Every token has a tiny probability. The cumulative sum reaches 0.80 only after many tokens, so top-p keeps a **larger set**.
- Top-k with $k = 3$ still keeps only three.
- So in a flat distribution **top-k is more restrictive**.

<Infographic
  src="/img/bits-llm-ram-s8/topk-topp.svg"
  alt="Two cards. A sharply peaked distribution 0.85, 0.08, 0.04: top-k with k 3 keeps 3 tokens, top-p with p 0.80 keeps 1, so top-p is more restrictive. A flat distribution of ten tokens at 0.10: top-k keeps 3, top-p keeps 8, so top-k is more restrictive."
  caption="Where to look: 1. the two middle lines of each card: how many tokens each rule keeps. 2. the last line: which rule is stricter. 3. the footer: count against mass."
/>

- Summary: a fixed count ($k$) ignores the shape of the distribution. A fixed probability mass ($p$) follows it.

## Sample question 7: the autoregressive loop, stop criteria and chat templates

- The question starts with the loop, the stop criteria and the **chat templates** that providers expect: the formats of ChatML and similar.

### (a) The four steps of the loop

1. **Input tokens.** The prompt is tokenised with **chat-template formatting** applied and loaded into the context window. These tokens are the model's only input.
   - The template adds markers, such as beginning and end of sentence, and any other structure that a provider such as OpenAI or Anthropic expects.
2. **Compute probabilities.** The model does a forward pass and produces a **next-token probability distribution** over the whole vocabulary. That is the end of the language-model head.
   - The path: tokenise, embed, apply the K and V weights, compute attention (divide by $\sqrt{d_k}$, softmax), get logits, then a probability distribution.
3. **Select a token.** A decoding strategy (greedy, top-k, top-p) picks **one** token. It is **appended** to the context window.
4. **Stop or continue?** Check whether a stop condition is met. If none is, **loop back** to step 2. Otherwise emit the generated text and stop.

### (b) Three stopping criteria

1. **Stop token emitted**: the selected token is the model's end-of-turn or end-of-sentence token, for example `<|im_end|>` in the ChatML template.
2. **Maximum new tokens reached**: the number of generated tokens has reached the user's `max_new_tokens`.
3. **Maximum context reached**: the **total** size, prompt plus generated tokens, has reached the model's context window.

### (c) The binding limit

- A model has a context window of **4,096** tokens. The prompt already has **2,400** tokens. The user's `max_new_tokens` is **1,800**. Compute the most tokens this generation can produce and say which limit binds.
- Check both limits:
  1. The user's limit: 1,800.
  2. The window's limit on new tokens: $4096 - 2400 = 1{,}696$.
- The maximum is the **smaller** of the two:

$$
\min(1800,\; 1696) = 1696
$$

- In words: the window runs out first, so the **context-window limit is binding**.
- There could be another case where the user's limit is the smaller one. Then it binds.

:::note Correction

- On the recording's slide the answer reads like a list "1, 1800, 1, 696". It is **one** number: $\min(1800, 1696) = 1696$, the minimum of 1,800 and 1,696.

:::

<Infographic
  src="/img/bits-llm-ram-s8/stop-limit.svg"
  alt="Two cards: the user limit, max new tokens equals 1,800, and the window limit, 4,096 minus 2,400 equals 1,696. Below: the maximum is min of 1,800 and 1,696, which is 1,696, and the window limit is binding."
  caption="Where to look: the two cards are the two limits. The green line takes the smaller one."
/>

## Sample question 8: why GELU or SwiGLU instead of ReLU

- ReLU is the most common activation from a deep-learning class: $\text{ReLU}(x) = \max(0, x)$.
- ReLU has a corner at zero, so computations are smoother with alternatives such as **GELU** or **Swish**.
- Modern LLMs go further. The feed-forward layer has a **gated** form. The input goes through a linear layer followed by a GELU or Swish. A second branch carries the input directly to the output of that function and **combines** with it. This acts like a **gate**.
- With GELU in the gated form it is called **GeGLU**, and with Swish it is called **SwiGLU**. GLU stands for **gated linear unit**.

The feed-forward layer, in the slide's notation:

$$
\text{FFN}(x) = W_2\; g(W_1 x), \qquad \text{SwiGLU}(x) = \text{Swish}(W_a x) \odot (W_b x)
$$

- In words: one branch is passed through Swish and acts as a gate, the other branch is the value, and they are multiplied entry by entry.
- The model does not merely pass the information forward. It also **learns how much information should pass**.
- It acts like a **valve** that controls the strength of the signal. This gives the feed-forward layer extra capability.
- **Intuition:** ReLU is an on and off switch. SwiGLU is a smart valve that controls the strength of the signal.
- **Model answer in one line:** advanced activations improve non-linear representation capacity, give smoother gradients, and add information gating.

:::note Correction

- The recording says the bypass is "added". In SwiGLU the two branches are **multiplied** element by element, which is what the symbol $\odot$ means. The recording also says ReLU is "discontinuous at 0". ReLU is continuous there. It has a **corner**, so its slope jumps from 0 to 1.

:::

## Code you can run

First top-k and top-p on the two distributions, then the token limit.

```python
import numpy as np

def top_k(p, k):
    keep = np.argsort(p)[::-1][:k]
    return sorted(keep.tolist())

def top_p(p, mass):
    order = np.argsort(p)[::-1]
    total, keep = 0.0, []
    for i in order:
        keep.append(int(i))
        total += p[i]
        if total >= mass - 1e-12:
            break
    return sorted(keep)

peaked = np.array([0.85, 0.08, 0.04, 0.02, 0.01])
flat = np.full(10, 0.10)
for name, p in (("peaked", peaked), ("flat", flat)):
    print(name, "top-k 3 keeps", len(top_k(p, 3)), "top-p 0.8 keeps", len(top_p(p, 0.8)))

kept = peaked[:3]
print("top-k renormalised", (kept / kept.sum()).round(4))

window, prompt, max_new = 4096, 2400, 1800
room = window - prompt
print("room in the window", room, "max_new_tokens", max_new, "maximum generated", min(room, max_new))
```

**Reading the output.**

- `peaked top-k 3 keeps 3 top-p 0.8 keeps 1`: the first case. Top-p is stricter.
- `flat top-k 3 keeps 3 top-p 0.8 keeps 8`: the second case. Top-k is stricter. Eight tokens of 0.10 reach 0.80.
- `top-k renormalised [0.8763 0.0825 0.0412]`: after the cut the three probabilities, which added to 0.97, are divided by 0.97 so they sum to 1.
- `room in the window 1696 ... maximum generated 1696`: the window limit binds.

**Line by line.**

- `total >= mass - 1e-12` keeps adding tokens until the running total reaches $p$. The token that crosses the line stays in.
- The tiny `1e-12` stops floating-point error from dropping the eighth flat token.

Now the activation numbers and a small gated unit by hand.

```python
import numpy as np

x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
relu = np.maximum(0, x)
sigmoid = 1 / (1 + np.exp(-x))
swish = x * sigmoid
print("x    ", x)
print("relu ", relu)
print("swish", swish.round(4))

a = np.array([1.0, -2.0])
Wa = np.array([[1.0, 0.5], [0.5, 1.0]])
Wb = np.array([[1.0, 0.0], [0.0, 2.0]])
za = a @ Wa
zb = a @ Wb
gate = za / (1 + np.exp(-za))
print("a", a, "Wa x", za, "swish", gate.round(4))
print("Wb x", zb, "swiglu output", (gate * zb).round(4))
```

**Reading the output.**

- ReLU gives `0 0 0 1 2`: negatives are cut to exactly zero.
- Swish gives `-0.2384 -0.2689 0 0.7311 1.7616`: negatives are squashed, not cut. A small negative signal survives.
- For the gated unit: $W_a x = [0, -1.5]$ and its Swish is `[0, -0.2736]`. The value branch is $W_b x = [1, -4]$. The product is `[0, 1.0946]`.
- The first output is 0 because the gate for the first entry is 0: the valve is shut. The second is a small gate times a large value: partly open.

**Line by line.**

- `za / (1 + np.exp(-za))` is Swish: $z\,\sigma(z)$.
- `gate * zb` is the element-wise product, the $\odot$ of SwiGLU.

## Lab: the decoding rules

<BitsDecodingLab />

**What each control does.**

- **Method**: greedy, random, top-k or top-p.
- **k**: the number of words top-k keeps (1 to 8, default 3).
- **p**: the cumulative threshold for top-p (0.1 to 1.0, default 0.80).
- **Temperature**: left at 1.0 for this chapter.
- **Sample** draws one word; **Draw 1000** draws a thousand and shows frequencies; **Reset** clears.

**Try it yourself.**

1. Set the method to top-k and k to 3. The window is `gold`, `a`, `treasure` with renormalised probabilities 0.5, 0.3125 and 0.1875, which are 0.40, 0.25 and 0.15 divided by 0.80.
2. Set the method to top-p with p = 0.80 and note the same three words. Raise p to 0.90: `an` joins and the probabilities become 0.4444, 0.2778, 0.1667 and 0.1111.
3. Set top-k and move k to 1: only `gold`, which is greedy. Move k to 8: the window is all eight words, which is pure random sampling.

## Common mistakes

1. **Reading top-p as "keep while the sum stays below p".**
   - It feels right because "threshold" sounds like a ceiling.
   - Instead: keep adding until the sum reaches $p$. The token that crosses $p$ stays in.
2. **Saying top-k is always the stricter rule.**
   - It feels right because a fixed count looks small.
   - Instead: on a peaked distribution top-p can keep just one token.
3. **Forgetting the context-window limit.**
   - It feels right because `max_new_tokens` is what the user set.
   - Instead: the maximum is the **minimum** of the user's cap and the window left over.
4. **Saying SwiGLU adds the two branches.**
   - It feels right because both branches meet.
   - Instead: they are multiplied element by element, the first acts as a gate.

## Practice questions

:::note Added for this site

- The class gave questions 6, 7 and 8. These extra questions are written for this site.

:::

<details>
<summary><strong>Q1 (Easy).</strong> Probabilities 0.5, 0.3, 0.1, 0.05, 0.05. How many tokens does top-p with $p = 0.8$ keep?</summary>

- Running total: 0.5, 0.8. It reaches 0.8 after two tokens. Keep 2.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> The window is 8,192, the prompt is 6,000 and `max_new_tokens` is 4,000. What is the maximum generated and which limit binds?</summary>

- Window room: $8192 - 6000 = 2{,}192$. User cap: 4,000.
- $\min(2192, 4000) = 2192$. The window binds.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Name the four steps of the loop.</summary>

- Tokenise with the template, compute next-token probabilities, select and append a token, check stop or continue.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Compute Swish at $x = 1$ and $x = -1$.</summary>

- $\sigma(1) = 0.7311$, so Swish$(1) = 0.7311$.
- $\sigma(-1) = 0.2689$, so Swish$(-1) = -0.2689$.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Why can a gated unit learn something ReLU cannot?</summary>

- ReLU passes or blocks a signal with a fixed rule. The gate is a learned function of the input, so the unit learns how much of the value branch to let through.

</details>

## Go deeper

- The slides credit the GELU, Swish and GLU-variant papers only by name. They were not re-opened for this page.

## Check yourself

- I can build a distribution where top-k and top-p diverge and name the stricter rule.
- I can list the loop steps and stop criteria and compute the binding limit.
- I can explain SwiGLU as a gate times a value.

## Where to go next

- Next: [The KV cache, numerically](/docs/bits/llm-for-gen-ai/session-8-by-ram/kv-cache-numerical).
- Related: [Activations and gated feed-forward layers](/docs/bits/llm-for-gen-ai/session-4/activations-and-gated-ffn).
