---
id: bits-conv-s5-efficient-models
title: "Efficient models: quadratic attention, state space models, cascades and quantization"
sidebar_label: "1 · Efficient models and quantization"
sidebar_position: 1
slug: /bits/conversational-ai/session-5/efficient-models-and-quantization
description: "Why attention cost grows with the square of the length, how state space models avoid it, small-model cascades, floating point formats and quantization, with two offline demos."
tags: [bits, conversational-ai, quantization, model-selection]
---

**In one line.** Attention gets expensive as inputs grow, so cheaper designs (state space models, small-model cascades) and smaller number formats (BF16, FP8, INT8, 4-bit) cut what it costs to run a model.

:::note Source and status
This chapter covers the rest of the Lecture 3 slides. The class recording for it was not available, so statements the lecturer added in class are not included yet. The content comes from the course slides and the sources listed at the end. Model names, sizes, scores and prices are the deck's own, as printed in October 2026; they are attributed to the course material and not checked elsewhere.
:::

:::tip Before you start
- You should know the four attention steps, the mixture of experts and the small-model tier: see [Choosing models](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts).
- You should know what a context window is and how bytes and number formats work: see [Before you start](/docs/bits/conversational-ai/session-5/before-you-start).
- Reading time about 20 minutes, plus 5 minutes to run the two demos.
- After this chapter you can show why attention cost grows with the square of the length, explain what a state space model keeps instead of all tokens, sketch a small-model-first cascade, and size a model in each number format.
:::

## In brief

- **Attention is the expensive part.** Every token looks at every other token, so cost grows with the square of the length.
- **A state space model keeps a fixed-size state.** It scales to very long inputs but forgets some detail, so hybrids keep a few attention layers.
- **Cascades save money.** Let a cheap model answer the easy traffic and escalate the rest, with a validator in between.
- **Fewer bits per weight shrink the model.** INT8 halves BF16, and 4-bit halves it again, for a small quality loss.
- **Everyday example.** A hospital sends a cold to the nurse and a rare case to the specialist. A cascade does the same for questions.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Quadratic cost | Work grows with the square of the input | Double the tokens, four times the scores |
| State space model (SSM) | A model that carries a fixed-size state instead of attending to all tokens | Mamba-2 |
| Cascade | A cheap model answers first; a larger one handles failures | Small model, validator, large model |
| Fallback | Switch model or provider on an error, timeout or rate limit | Small model times out, large model answers |
| BF16, FP8, INT8, NF4 | Number formats for weights, 16, 8, 8 and 4 bits | BF16 is 2 bytes per weight |
| Quantization | Storing weights in fewer bits | 70B in INT8 is 70 GB |

## Transformer's quadratic complexity problem

- **Why attention is expensive for long sequences**: its cost is $O(n^2 \cdot d)$, where $n$ is the sequence length and $d$ is the model dimension.
- **Memory requirements**, one attention-score matrix:

| Sequence length | Attention scores |
| --- | --- |
| 512 tokens | $512^2 = 262\text{K}$ |
| 2K tokens | $2\,048^2 = 4.2\text{M}$ |
| 8K tokens | $8\,192^2 = 67\text{M}$ |
| 128K tokens | $128\,000^2 = 16.4\text{B}$ (impractical) |

- **It grows quadratically**: every token attends to every other token. $QK^{T}$ is $[n \times d] \cdot [d \times n]$, giving an $[n \times n]$ matrix.
- **For $L$ layers** the total is $L \times n^2$ scores. With 96 layers at $n = 128\text{K}$ that is $96 \times 16.4\text{B}$, about 1.6 trillion scores per head.
- **Conclusion**: naive attention on inputs of 100K tokens or more is impractical.
- **Ways out**: FlashAttention cuts memory while compute stays $O(n^2)$; sparse attention and SSMs cut compute.
- **Sources**: Vaswani et al. (2017); Dao et al. (2022); Dao (2023); Shah et al. (2024).

**Course material: why a longer input costs so much more**

```mermaid
flowchart LR
    N["Sequence length n"] --> M["n by n<br/>score matrix"]
    M --> C["Compute and memory<br/>grow as n squared"]
    C --> F["FlashAttention<br/>less memory, same compute"]
    C --> SP["Sparse attention<br/>and SSMs<br/>less compute"]
```

**Figure: doubling the length quadruples the matrix. The two remedies attack different parts of the cost.**

## State space models: linear complexity

- **How SSMs address the quadratic problem**, side by side:

| | Transformer attention | State space model (Mamba-2) |
| --- | --- | --- |
| Complexity | $O(n^2 \cdot d)$ | $O(n \cdot d)$ |
| Token visibility | Every token sees all tokens | Sequential state propagation |
| Memory at 128K | About 33 GB per head per layer (FP16) | Constant per step, $O(d_\text{state})$ |
| Context scaling | Impractical beyond 128K tokens | 1M+ tokens efficiently |

- **The state space representation** (Mamba, S4, Mamba-2):
  - $h_t = A \cdot h_{t-1} + B \cdot x_t$
  - $y_t = C \cdot h_t + D \cdot x_t$
  - In words: the new state is the old state, scaled, plus the new input; the output reads the state.
- **The symbols**:
  - $h_t$ is the hidden state, a fixed-size summary of history ($d_\text{state} = 16$ in Mamba; 64 to 256 in Mamba-2).
  - $x_t$ is the current input token embedding, of model dimension $d$.
  - $A, B, C, D$ are learned parameters. Mamba makes $B$, $C$ and the step $\Delta$ depend on the input (a selective SSM).
- **Key insight**: a fixed-size state gives $O(n)$ time and $O(1)$ memory per step.
- **Trade-off**: recall is lossy, so hybrid models keep a few attention layers.
- **Sources**: Gu and Dao (2023); Dao and Gu (2024).

**Course material: the state carries history forward**

```mermaid
flowchart LR
    H0["State h(t-1)<br/>fixed size"] --> U["h(t) = A h(t-1) + B x(t)"]
    X["Token x(t)"] --> U
    U --> H1["State h(t)"]
    U --> Y["y(t) = C h(t) + D x(t)"]
    H1 -.->|"next step"| H0
```

**Figure: nothing here grows with n. A transformer would keep every earlier token instead.**

## Model tiering: cascade with fallback

- **The flow**: a request goes to a small router model. The small model answers. A validator checks schema and confidence. If it passes, reply to the user. If it is invalid or low confidence, send the request to the large model, then reply.
- **Fallback**: switch model or provider on errors, timeouts or rate limits.
- **Self-hosting**: shrink models (distillation, quantization, pruning, ONNX) and benchmark quality, latency and memory before and after.
- **Measure the router itself**: it must be cheap and mostly right.
- **Sources**: Chen et al. (2023); Ong et al. (2024); Tunstall et al. (2022), Chapter 8.

**Course material: the cascade**

```mermaid
flowchart TB
    R["Request"] --> RT["Router<br/>small model"]
    RT --> SM["Small model<br/>answers"]
    SM --> V{"Validator<br/>schema + confidence"}
    V -->|"pass"| U["Reply to user"]
    V -->|"invalid or low confidence"| LG["Large model"]
    LG --> U
    SM -.->|"error, timeout, rate limit"| FB["Fallback:<br/>switch model or provider"]
    FB --> LG
```

**Figure: the saving depends on how often the validator lets the small answer through. The demo below shows the 76% falling to 56% if one small answer in four is escalated and the small call is still paid for.**

:::note Added for this site
The course material gives the 76% figure for a router that sends 80% of traffic to the small tier. It does not say what happens when the validator rejects some small answers. The 56% figure in the demo is our own illustration of that case: we assumed a 25% rejection rate, and the small call is still charged before the large call is made. It is arithmetic on the deck's inputs, not a measurement.
:::

## Floating point formats

- **Understanding precision trade-offs**: the deck's title for this slide is "Why BF16 won the LLM era".
- **Each format splits its bits into a sign, an exponent (range) and a mantissa (precision)**:

| Format | Sign | Exponent | Mantissa | Notes |
| --- | --- | --- | --- | --- |
| FP32 (Float32) | 1 | 8 | 23 | Standard for pre-training. Range $\pm 3.4 \times 10^{38}$. 4 bytes per weight; a 70B model is 280 GB |
| BF16 (BFloat16) | 1 | 8 | 7 | Same exponent range as FP32 (no overflow risk). Preferred for LLM inference on H100 and A100. 2 bytes per weight; 70B is 140 GB |
| FP16 (Float16) | 1 | 5 | 10 | Max value ±65,504, so there is overflow risk. Used in mixed-precision training with loss scaling. 2 bytes but a narrower range than BF16 |

- **FP8, on Hopper (H100) and later GPUs**:
  - **E4M3** (weights, activations): 4-bit exponent, 3-bit mantissa; max 448. More precision, less range.
  - **E5M2** (gradients): 5-bit exponent, 2-bit mantissa; max 57,344. More range, less precision.
  - H100 FP8 tensor cores give up to 2× BF16 peak throughput.
- **Sweet spot**: BF16 as the inference default; FP8 on H100-class GPUs; NF4 for QLoRA or consumer GPUs.
- **Sources**: Micikevicius et al. (2022); NVIDIA (2023).

**Course material: choosing a format**

```mermaid
flowchart TB
    S["What are you doing?"] --> T{"Pre-training?"}
    T -->|"yes"| F32["FP32 weights,<br/>mixed precision"]
    T -->|"no, inference"| G{"GPU class?"}
    G -->|"H100 or B200"| F8["FP8"]
    G -->|"A100, memory allows"| B16["BF16 default"]
    G -->|"A10G, V100"| I8["INT8"]
    G -->|"consumer GPU,<br/>QLoRA, edge"| Q4["NF4 or INT4"]
```

**Figure: this decision path is assembled from the "best use" column of the next section's table and the slide's "sweet spot" line. Keep BF16 when memory allows.**

## Quantization: making models efficient

- **Lower precision means smaller, faster models.**
- **Table from the course material** (Sources: Dettmers et al. (2022); Frantar et al. (2022); Lin et al. (2024); Micikevicius et al. (2022)):

| Precision | Bits per parameter | Memory (7B) | Memory (70B) | Quality | Speed | Best use |
| --- | --- | --- | --- | --- | --- | --- |
| FP32 | 32 | 28 GB | 280 GB | 100% | 1× | Training from scratch |
| BF16 | 16 | 14 GB | 140 GB | about 99.9% | 1.5 to 2× | LLM inference standard (H100, A100) |
| FP8 (E4M3/E5M2) | 8 | 7 GB | 70 GB | about 99.5% | 2 to 3× | H100/B200 native (Transformer Engine); current default |
| INT8 (LLM.int8) | 8 | 7 GB | 70 GB | about 99% | 1 to 1.5× | Production inference on A10G, V100, A100 |
| NF4 / GPTQ-4bit | 4 | 3.5 GB | 35 GB | about 98% | 3 to 6× | QLoRA fine-tuning and edge deployment |
| INT4 / AWQ | 4 | 3.5 GB | 35 GB | about 98.5% | 4 to 6× | Mobile and edge; best quality at 4-bit |

- **Production rule**:
  - INT8 halves BF16 memory (and is 4× smaller than FP32) for about 1% quality loss.
  - 4-bit halves it again; 4-bit methods (GPTQ, AWQ) cost about 1 to 2% quality.
  - Use FP8 on H100-class GPUs; keep BF16 when memory allows.
- **Memory is parameters times bytes per weight**: $7\text{B} \times 4 \ \text{bytes} = 28$ GB for FP32; $7\text{B} \times 0.5 \ \text{bytes} = 3.5$ GB for 4-bit. The demo below prints the whole table.
- **Quality and speed columns** are the slide's figures; the demo does not measure them.

## Code you can run

The two demos run offline with numpy and the standard library, and use no model weights. They reproduce the deck's arithmetic and show the mechanisms on toy numbers.

### Demo 1: attention cost against a linear scan

We count the score entries of full attention, repeat the slide's table, compare operation counts with a state-space scan, and run a tiny state space model.

```python
import numpy as np

for n in (512, 2048, 8192, 128000):
    print(f"n={n:>7,}: n^2 = {n * n:>18,} attention scores")
n = 128000
print(f"96 layers at n=128,000: {96 * n * n:,} = {96 * n * n / 1e12:.2f} trillion")
print(f"one n x n matrix in FP16: {n * n * 2 / 1e9:.1f} GB")

def attention_ops(n, d):
    return n * n * d

def scan_ops(n, d, d_state):
    return n * d * d_state

d, d_state = 64, 16
print("\nsequence  attention ops   scan ops    ratio")
for n in (512, 2048, 8192, 32768):
    a, s = attention_ops(n, d), scan_ops(n, d, d_state)
    print(f"{n:>8,}  {a:>13,}  {s:>10,}  {a / s:>7.1f}x")

A, B, C, D = 0.9, 0.5, 1.0, 0.0
h = 0.0
ys = []
for xt in [1.0, 0.0, 0.0, 0.0, 0.0]:
    h = A * h + B * xt
    ys.append(C * h + D * xt)
print("\nssm state after each step:", np.round(ys, 4).tolist())
print("state size stays 1 number; input at step 1 fades by 0.9 each step")
```

**Reading the output**

- The first four lines are the slide's table, exactly: 262,144 (the slide's 262K), 4,194,304 (4.2M), 67,108,864 (67M) and 16,384,000,000 (16.4B).
- 96 layers at 128,000 tokens is 1,572,864,000,000, which is 1.57 trillion (the slide's "about 1.6 trillion").
- One $128\,000 \times 128\,000$ matrix in FP16 (2 bytes per score) is 32.8 GB, which matches the slide's "about 33 GB per head per layer".
- The operation counts use a toy rule, $n^2 \cdot d$ for attention and $n \cdot d \cdot d_\text{state}$ for the scan, with $d = 64$ and $d_\text{state} = 16$. The ratio is simply $n$ divided by $d_\text{state}$: $32\times$ at 512 tokens, $2\,048\times$ at 32,768. The ratio itself is exact for this rule; real kernels differ by constants, so treat it as the shape of the growth, not a speed test.
- The SSM state after the first token is 0.5, then it fades by 0.9 each step ($0.45, 0.405, 0.3645, 0.3281$). That fade is the "lossy recall" trade-off in miniature: the old input is still in the state, but weaker.

**Line by line**

- `scan_ops` uses the toy rule $n \cdot d \cdot d_\text{state}$, so the ratio to `attention_ops` is exactly $n / d_\text{state}$.
- `h = A * h + B * xt` is the slide's $h_t = A \cdot h_{t-1} + B \cdot x_t$ with one-number state; `ys.append(C * h + D * xt)` is the output equation.

### Demo 2: bytes per weight and the cascade saving

We turn bits per weight into gigabytes for 7B and 70B models, then reproduce the 76% routing saving and see how it shifts.

```python
formats = [
    ("FP32", 32),
    ("BF16", 16),
    ("FP8", 8),
    ("INT8", 8),
    ("NF4", 4),
    ("INT4", 4),
]

def gigabytes(params_billion, bits):
    return params_billion * 1e9 * (bits / 8) / 1e9

print(f"{'format':<6} {'bits':>4} {'bytes':>5} {'7B GB':>7} {'70B GB':>7}")
for name, bits in formats:
    print(f"{name:<6} {bits:>4} {bits / 8:>5.1f} {gigabytes(7, bits):>7.1f} {gigabytes(70, bits):>7.1f}")

print("\nINT8 vs BF16:", gigabytes(70, 8) / gigabytes(70, 16))
print("INT8 vs FP32:", gigabytes(70, 8) / gigabytes(70, 32))

def blended_cost(small_share, small_price_ratio):
    return small_share * small_price_ratio + (1 - small_share) * 1.0

cost = blended_cost(0.8, 1 / 20)
print(f"\ncascade cost vs all-large: {cost:.2f}, saving {1 - cost:.0%}")
for share in (0.5, 0.8, 0.95):
    print(f"small share {share:.0%}: saving {1 - blended_cost(share, 1 / 20):.1%}")

def with_validator(small_share, ratio, fail_rate):
    small_calls = small_share
    escalated = small_share * fail_rate
    return small_calls * ratio + escalated * 1.0 + (1 - small_share) * 1.0

print("if 25% of small answers fail validation and go to the large model:",
      f"{1 - with_validator(0.8, 1 / 20, 0.25):.1%} saving")
```

**Reading the output**

- The table matches the slide: FP32 is 4 bytes and 28 GB or 280 GB; BF16 is 2 bytes and 14 or 140 GB; FP8 and INT8 are 1 byte and 7 or 70 GB; NF4 and INT4 are 0.5 bytes and 3.5 or 35 GB.
- INT8 against BF16 prints 0.5 and INT8 against FP32 prints 0.25: the "halves" and "4× smaller" in the production rule.
- With 80% of traffic on a model at 1/20 of the price, cost is 0.24 of the all-large cost, a 76% saving, as the routing tip says.
- The saving moves with the share the small model handles: 47.5% at 50%, 76.0% at 80%, 90.2% at 95%. The tip's figure is only as good as the 80%.
- With a validator that rejects one small answer in four, and the small call still paid, the saving falls to 56.0%. That is our illustration, not a number from the course material.

**Line by line**

- `params_billion * 1e9 * (bits / 8) / 1e9` is parameters times bytes per weight, expressed in gigabytes (1 GB taken as 10⁹ bytes, which is what the slide's round numbers use).
- `blended_cost` expresses prices relative to the large model (1.0), so 0.24 reads as "24% of what the large model alone would cost".
- `with_validator` charges the small call for every request it handles, then adds a large call for each rejected one.

## Common mistakes

- **Assuming a bigger context window is free.** Attention cost grows with the square of the length, and 128K tokens is 16.4B scores per matrix. Send what the turn needs (see [Context assembly and architecture](/docs/bits/conversational-ai/session-4/context-memory-orchestration)) and treat the maximum as a limit, not a target.
- **Quoting the 76% cascade saving without checking the router.** It assumes the small tier handles 80% of traffic at 1/20 of the price and ignores the cost of the router and the validator. Measure the router itself: it must be cheap and mostly right.
- **Quantizing without re-benchmarking.** A 1 to 2% average loss can hide a larger drop on your task. Benchmark quality, latency and memory before and after, as the cascade slide advises.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> A 70B model is stored in INT8. How much memory do the weights need, and how does that compare with BF16 and FP32?</summary>

70 billion weights at 1 byte each is 70 GB. BF16 uses 2 bytes, so 140 GB: INT8 is half. FP32 uses 4 bytes, so 280 GB: INT8 is a quarter.

</details>

<details>
<summary><strong>Q2 (Medium).</strong> By what factor does the attention score matrix grow when the context goes from 8K to 128K tokens?</summary>

The slide's lengths are 8,192 and 128,000 tokens, a ratio of 15.6. The matrix grows with the square of that: about 244 times. The slide's rounded counts agree: 16.4 billion divided by 67 million is about 244. Had the second length been 131,072 (exactly 16 times), the growth would be exactly 256 times.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A router sends 90% of requests to a small model at 1/20 of the price. What fraction of the all-large cost remains, ignoring the router and the validator?</summary>

$0.9 \times (1/20) + 0.1 \times 1 = 0.045 + 0.1 = 0.145$, so about 14.5% of the cost remains, a saving of 85.5%.

</details>

<details>
<summary><strong>Q4 (Stretch).</strong> Why does a state space model scale to 1M tokens when attention does not, and what does it give up?</summary>

It carries a fixed-size hidden state, updated once per token, so time is $O(n)$ and memory per step is constant. Attention keeps an $n \times n$ score matrix. The price is lossy recall: the state is a summary, and details from far back fade. That is why hybrid models keep a few attention layers.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Why is FP16 riskier than BF16 for large models, although both use 2 bytes?</summary>

FP16 has a 5-bit exponent, so its largest value is ±65,504 and values can overflow. BF16 keeps FP32's 8-bit exponent, so its range is the same as FP32, at the cost of a 7-bit mantissa (less precision). Range matters more than precision for LLM inference, which is why BF16 became the default.

</details>

## Go deeper

- Vaswani et al. (2017) and Dao et al. (2022), Dao (2023), attention and FlashAttention; Gu and Dao (2023) and Dao and Gu (2024), state space models.
- Chen et al. (2023) and Ong et al. (2024), model cascades and routing; Tunstall et al. (2022), Chapter 8, benchmarking quality, latency and memory.
- Micikevicius et al. (2022), Dettmers et al. (2022), Frantar et al. (2022) and Lin et al. (2024), number formats and quantization.
- These are the deck's own references. They were not opened for these notes.

## Check yourself

- I can show why attention cost is quadratic, and compute the score count for a given length.
- I can explain what a state space model keeps instead of all tokens, and what it loses.
- I can sketch a small-model-first cascade with a validator and a fallback.
- I can compute the memory of a model in FP32, BF16, INT8 and 4-bit.

## Where to go next

- **Previous**: [Choosing models](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts), for the selection criteria, attention, mixture of experts and small models.
- **Next**: [Serving, cost and reliability](/docs/bits/conversational-ai/session-5/serving-cost-and-reliability), for the KV cache, GPU memory, latency, token economics, self-hosting and reliability.
