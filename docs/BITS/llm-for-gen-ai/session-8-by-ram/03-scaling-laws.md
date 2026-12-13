---
id: bits-llm-ram-s8-scaling
title: "Scaling laws: Kaplan against Chinchilla, and why modern models are over-trained"
sidebar_label: "3 · Scaling laws"
sidebar_position: 3
slug: /bits/llm-for-gen-ai/session-8-by-ram/scaling-laws
description: "Sample question 3 worked in full: how Kaplan and Chinchilla split ten times more compute between model size and data, the twenty-tokens-per-parameter rule, the ratio for Llama 3 8B, why practice over-trains, and what test-time compute adds."
tags: [bits, llm, revision, scaling-laws]
---

import BitsScalingRecipeLab from '@site/src/components/viz/BitsScalingRecipeLab';

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 8 · Prof. Prasad P. Ramanathan · 12 December 2026.

**In one line.** When you get ten times more compute, Kaplan says grow the model about five times and the data two times, Chinchilla says grow both about three times, and a handy rule is twenty training tokens per parameter.

:::tip Before you start

- [Scaling laws](/docs/bits/llm-for-gen-ai/session-2/scaling-laws) from Session 2.
- Reading time: about 25 minutes. After this chapter you can:
  - state the Kaplan and Chinchilla recommendations for a tenfold compute increase;
  - compute the compute-optimal token count for any model size;
  - explain over-training and test-time compute in two lines each.

:::

:::note Source and status

- Follows the class of 12 December 2026 from the compute-allocation hypotheses to the test-time compute question, with slides 10 to 12 of the sample-question deck.
- All arithmetic was run in Python. The lab was type-checked and cross-checked against the Python numbers. It was not opened in a browser.
- The two schools are still competing. Nothing here claims one is proven right.

:::

## In 30 seconds

- You have a bigger kitchen budget. You can hire a much better chef (a bigger model) or buy many more ingredients (more data).
- One school says hire the best chef and buy a little more food. Another says grow both evenly.
- A modern twist: cook the same dish many more times than the old rule says, because a smaller chef is cheaper to run every day.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Compute budget | The total training work you can afford | Ten times more |
| Kaplan recipe | Put most of extra compute into model size | 5 times model, 2 times data |
| Chinchilla recipe | Scale model and data at the same rate | About 3.1 times each |
| Tokens per parameter | Training tokens divided by model parameters | 20 |
| Compute-optimal | The best data size for a given model size, by Chinchilla | $20 \times$ parameters |
| Over-training | Training on far more tokens than compute-optimal | Llama 3 8B |
| Test-time compute | Extra compute spent at inference to improve answers | Chain of thought |

## The question

- There were rules of thumb, in an early lecture, for what to do when more compute becomes available. For example you buy an H200 and now have twice the memory. Should you increase the **model size**, or the **amount of data** that goes through the same model?
- A research team plans to train a Transformer language model and wants to choose between the **Kaplan (2020)** and **Chinchilla (2022)** recipes.

### (a) Kaplan's conclusion

- The Kaplan group says **model size is what matters most**. It does not matter whether depth or width is bigger.
- With **10 times** more compute: make the model **5 times** bigger and use only **2 times** more data.
- Check: $5 \times 2 = 10$.
- This school led to very large models trained on comparatively small data. **GPT-3** has 175 billion parameters and was trained on only about 300 billion tokens.

### (b) Chinchilla's revised recommendation

- Chinchilla says **scale both equally**. With 10 times compute, increase model parameters by about **3.2** and data by about **3.2**. (The slide writes 3.1.)
- Check: $\sqrt{10} = 3.162$, and $3.162 \times 3.162 = 10$. Both are approximations of that root.
- Chinchilla also claimed that existing large models were **under-trained**: smaller models trained on more data could do better.
- There is **no statement** that one is better. They are two competing hypotheses that are still open.

### (c) The rule of thumb: 20 tokens per parameter

- Chinchilla's rule is about **20 training tokens per parameter**.
- For a 70 billion parameter model: $70 \times 20 = 1{,}400$ billion, that is **1.4 trillion** tokens.
- For the question's 8 billion parameter model:

$$
\text{compute-optimal tokens} = 8\text{ B} \times 20 = 160\text{ billion tokens}
$$

- In words: multiply the parameter count by 20 to get the number of tokens.

### (d) Llama 3 8B against the Chinchilla number

- Llama 3 (8B) was trained on **15 trillion** tokens. 15 trillion is $15{,}000$ billion.

$$
\text{ratio} = \frac{15{,}000\text{ B}}{160\text{ B}} = 93.75
$$

- In words: the model saw nearly **94 times** the Chinchilla-optimal number of tokens, close to 100 times.
- **Why does modern practice deliberately over-train?** A smaller model trained for longer is **cheaper to serve**: lower memory and lower latency. So the extra training compute is traded for inference savings, which pays back when the model is deployed at scale.
- If the error has not yet stabilised, more training keeps bringing it down, and the smaller model gets better. The focus is on deployment: lower latency and lower inference compute.

:::note Correction

- The recording says "15 trillion parameters divided by 160 billion". Fifteen trillion is the number of **tokens**. The parameter count is 8 billion.
- The recording says "93" and the slide says 93.75. The exact quotient is $93.75$.

:::

### (e) What the modern view says about test-time compute

- The modern view: **accuracy can also improve by spending more compute at inference**, not only at training.
- What does more compute at inference mean? If you give the model a **chain-of-thought** prompt, or an instruction that makes it go through each step of its inference, you use more compute time at inference. The slide also lists multi-sample sampling and search.
- So scaling laws now involve **both** the pre-training scale **and** the test-time compute.
- The point is to use compute judiciously: not only for the pre-trained model to answer, but also to leave room for additional work at inference time.

## Code you can run

Do all the arithmetic of the question in one place.

```python
import math

print("sqrt of 10", round(math.sqrt(10), 3), "squared", round(math.sqrt(10) ** 2, 3))
print("Kaplan 5 x 2 =", 5 * 2)
print("8B x 20 tokens per parameter =", 8e9 * 20 / 1e9, "billion tokens")
print("70B x 20 =", 70 * 20 / 1000, "trillion tokens")
print("15T / 160B =", 15000 / 160)
print("GPT-3: 300B tokens / 175B parameters =", round(300 / 175, 2), "tokens per parameter")
print("Llama 3 8B: 15T / 8B =", round(15000 / 8, 1), "tokens per parameter")
```

**Reading the output.**

- `sqrt of 10 3.162 squared 10.0`: this is why Chinchilla scales both by about 3.16.
- `Kaplan 5 x 2 = 10`: the two factors multiply to the compute increase.
- `8B x 20 ... = 160.0 billion tokens` and `70B x 20 = 1.4 trillion`: the optimal counts.
- `15T / 160B = 93.75`: the ratio of the question.
- GPT-3 saw about `1.71` tokens per parameter, far under the Chinchilla 20. Llama 3 8B saw `1875.0`, far over it. That contrast is the whole story of the two schools and of over-training.

**Line by line.**

- `15000 / 160` converts both numbers to billions first.

## Lab: grow the model, grow the data

<BitsScalingRecipeLab />

**What each control does.**

- **compute multiple**: the factor by which compute grows, from 2 to 100.
- **model size**: 1, 8, 70 or 175 billion parameters.
- **tokens trained on**: from 1 to 30 trillion.
- **show data**: the factors and the compute-optimal token count.

**Try it yourself.**

1. Keep the defaults. Kaplan grows the model by 5.00 and the data by 2.00. Chinchilla grows both by 3.16. For 8 billion parameters the compute-optimal count is 160 B tokens and 15 T tokens is 93.75 times that.
2. Set the compute multiple to 100. Kaplan now grows the model 25 times and the data 4 times, since $25 \times 4 = 100$. Chinchilla grows both 10 times. The gap between the recipes widens with the budget.
3. Set the model size to 70 B. The compute-optimal count becomes 1,400 B, and 15 T tokens is only 10.71 times that. Then try 1 B: the optimal count is 20 B and 15 T is 750 times that. The smaller the model, the more extreme the over-training.

:::note Added for this site

- The lab generalises the class's rule. Kaplan: model grows as $c^{0.7}$ and data as $c^{0.3}$, which gives $5$ and $2$ at $c = 10$. Chinchilla: both grow as $c^{0.5}$. These exponents are derived from the class's two numbers. They are not quoted from the papers.

:::

## Common mistakes

1. **Saying Chinchilla grows both by 10 times.**
   - It feels right because compute grows 10 times.
   - Instead: $3.16 \times 3.16 = 10$. Each grows by about 3.16.
2. **Saying 15 trillion parameters.**
   - It feels right because the number is huge.
   - Instead: 15 trillion is tokens. The model has 8 billion parameters.
3. **Treating the 20 tokens per parameter rule as a law of nature.**
   - It feels right because it is simple.
   - Instead: it is a rule of thumb from one school. Modern practice goes far beyond it for good reasons.
4. **Believing over-training is a mistake.**
   - It feels right because it spends compute past the optimum.
   - Instead: it is chosen on purpose to make the deployed model cheaper to serve.

## Practice questions

:::note Added for this site

- The class gave parts (a) to (e). These extra questions are written for this site.

:::

<details>
<summary><strong>Q1 (Easy).</strong> State the Chinchilla compute-optimal number of tokens for a 13 billion parameter model.</summary>

- $13\text{ B} \times 20 = 260\text{ B}$ tokens.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Compute grows 10 times. By how much do model size and data grow under Kaplan?</summary>

- Model about 5 times, data about 2 times.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A 70B model is trained on 2 trillion tokens. Compare with the Chinchilla rule.</summary>

- Optimal: $70 \times 20 = 1{,}400$ B. Trained: $2{,}000$ B.
- Ratio: $2000 / 1400 = 1.43$. Slightly above optimal.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Give one reason a company trains a small model on many more tokens than Chinchilla suggests.</summary>

- A small model trained longer is cheaper to serve: less memory and lower latency.
- The extra training cost is spent once, and the serving saving repeats with every request.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> What does "test-time compute" add to scaling laws?</summary>

- A second place to spend compute: at inference, for example with chain-of-thought reasoning.
- So accuracy depends on both pre-training scale and the compute used at inference.

</details>

## Go deeper

- The slides cite the Kaplan (2020) and Chinchilla (2022) papers. They were not re-opened for this page.

## Check yourself

- I can state both recipes for a tenfold compute increase.
- I can compute compute-optimal tokens and the over-training ratio.
- I can say why practice over-trains, and what test-time compute is.

## Where to go next

- Next: [Prefill, decode and memory fragmentation](/docs/bits/llm-for-gen-ai/session-8-by-ram/prefill-decode-fragmentation).
- Related: [Scaling laws](/docs/bits/llm-for-gen-ai/session-2/scaling-laws) in Session 2.
