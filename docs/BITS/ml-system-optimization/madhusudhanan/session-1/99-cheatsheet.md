---
id: bits-mlsom-s1-cheatsheet
title: "Session 1 Cheatsheet"
sidebar_label: "99 · Cheatsheet"
sidebar_position: 99
slug: /bits/mlso-madhusudhanan/session-1/cheatsheet
description: "One-page formulas, definitions and quick questions for the introduction to ML system optimisation, memory, parallelism, complexity, throughput, latency and Amdahl's Law."
tags: [bits, ml-system-optimization]
---

**In one line.** Everything in session 1 on one page, then quick questions.

:::note Source and status
- Class of Prof. Madhusudhanan B, 25 October 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Covers the five chapters of this session. Deck: Ses-1 2.pptx, by Praveenkumar Gopagoni. Chapters 4 and 5 come from the slides, not yet covered in class.
- The recording had no quiz, so there is no class quiz section. The questions below are written for this site.
:::

## Formulas and definitions

| Topic | Formula or fact |
| --- | --- |
| ML system optimisation | Faster, cheaper, lower memory |
| Token bill | tokens in millions $\times$ price per million (about 12 dollars quoted) |
| GPUs needed | $\lceil\text{memory}/\text{GPU memory}\rceil$ |
| Weights memory | parameters $\times$ bytes per parameter |
| Euclidean distance | $\sqrt{\sum(x_i-y_i)^2}$ |
| Cosine similarity | $\mathbf a\cdot\mathbf b/(\lVert\mathbf a\rVert\lVert\mathbf b\rVert)$ |
| Next-token prediction | $P(\text{next}\mid\text{so far})$ |
| Big O, Omega, Theta | upper, lower, tight bound |
| Growth order | $1<\log n<n<n\log n<n^2<2^n<n!$ |
| Space | $S=S_{\text{in}}+S_{\text{aux}}+S_{\text{stack}}$ |
| Throughput | tasks per second |
| Latency | finish time minus start time |
| Little's Law | $L=\lambda W$ |
| M/M/1 wait | $W=1/(\mu-\lambda)$ |
| Speedup | $T_{\text{serial}}/T_{\text{parallel}}$ |
| Amdahl | $S=1/((1-P)+P/N)$ |
| Ceiling | $1/(1-P)$ |
| Efficiency | $S/N=1/(N(1-P)+P)$ |

## Quick questions

<details>
<summary><strong>Q1.</strong> What is a token?</summary>

- A piece of text the model reads: a word or part of a word.

</details>

<details>
<summary><strong>Q2.</strong> Why are unseen words split?</summary>

- The vocabulary cannot hold every word, so rare words are rebuilt from known sub-words.

</details>

<details>
<summary><strong>Q3.</strong> What is an embedding?</summary>

- A vector of numbers that stands for a token, for example 768 numbers.

</details>

<details>
<summary><strong>Q4.</strong> How is closeness of two vectors measured?</summary>

- Euclidean distance (small means close) and cosine similarity (1 means very close).

</details>

<details>
<summary><strong>Q5.</strong> What does an LLM do?</summary>

- It predicts the next token, over and over.

</details>

<details>
<summary><strong>Q6.</strong> Why was attention needed?</summary>

- Older vector methods could not hold context, such as which "orange" is meant.

</details>

<details>
<summary><strong>Q7.</strong> Weights of a 3 trillion parameter model at 1 byte?</summary>

- 3 TB, which is 3000 GB. At 2 bytes it is 6 TB.

</details>

<details>
<summary><strong>Q8.</strong> GPUs of 100 GB for 3000 GB?</summary>

- 30 (not 300). With 80 GB GPUs it is 38.

</details>

<details>
<summary><strong>Q9.</strong> What is the KV cache?</summary>

- Stored keys and values of earlier tokens, for faster generation. 2 GB per user times 100,000 users is 200 TB.

</details>

<details>
<summary><strong>Q10.</strong> What is a router?</summary>

- It sends each question to the right small specialist model. Inside one large model the idea is a mixture of experts.

</details>

<details>
<summary><strong>Q11.</strong> Which parallelises easily: random forest or boosting?</summary>

- Random forest (embarrassingly parallel). Boosting needs the previous model's error.

</details>

<details>
<summary><strong>Q12.</strong> When is an AI system not worth adopting?</summary>

- When its running cost exceeds the saving, for example 15 lakh cost against 8 lakh saved.

</details>

<details>
<summary><strong>Q13.</strong> Name the three optimisation targets of the course.</summary>

- Hardware, algorithm and process optimisation.

</details>

<details>
<summary><strong>Q14.</strong> What are the three GPU choke points?</summary>

- Compute, memory and network bandwidth.

</details>

<details>
<summary><strong>Q15.</strong> Complexity of binary search and merge sort?</summary>

- $O(\log n)$ and $O(n\log n)$.

</details>

<details>
<summary><strong>Q16.</strong> Bubble sort of a million items, at $10^9$ operations per second?</summary>

- $10^{12}$ operations, about 1000 s, about 17 minutes.

</details>

<details>
<summary><strong>Q17.</strong> What does space complexity add?</summary>

- Input, auxiliary and stack space; keep the dominant term.

</details>

<details>
<summary><strong>Q18.</strong> Throughput of 100 tasks at 0.25 s each, sequentially?</summary>

- 25 s in total, so 4 tasks per second.

</details>

<details>
<summary><strong>Q19.</strong> Does higher throughput mean lower latency?</summary>

- No. Batching raises throughput and latency together.

</details>

<details>
<summary><strong>Q20.</strong> State Little's Law.</summary>

- $L=\lambda W$: tasks in the system equal arrival rate times time in system.

</details>

<details>
<summary><strong>Q21.</strong> What happens to latency as $\lambda\to\mu$?</summary>

- $W=1/(\mu-\lambda)$ grows without bound.

</details>

<details>
<summary><strong>Q22.</strong> 100 s becomes 30 s on 4 cores. Speedup?</summary>

- 3.33, below 4, so there is overhead.

</details>

<details>
<summary><strong>Q23.</strong> Amdahl for $P=0.8$, $N=4$?</summary>

- $1/(0.2+0.2)=2.5$.

</details>

<details>
<summary><strong>Q24.</strong> Ceiling for $P=0.8$ and for $P=0.9$?</summary>

- 5 and 10.

</details>

<details>
<summary><strong>Q25.</strong> Video render, 200 min, $P=0.7$, $N=8$?</summary>

- $S=2.58$, time 77.5 min, sequential floor 60 min.

</details>

<details>
<summary><strong>Q26.</strong> Efficiency for $P=0.8$, $N=4$ and $N=64$?</summary>

- 62.5 percent and 7.35 percent.

</details>

## Where to go next

- Next: [Session 2 prerequisites](/docs/bits/mlso-madhusudhanan/session-2/before-you-start).
