---
id: bits-mlsom-s6-cheatsheet
title: "Session 6 Cheat Sheet: SVM, Gradient Descent and SGD"
sidebar_label: "99 · Cheat sheet"
sidebar_position: 99
slug: /bits/mlso-madhusudhanan/session-6/cheatsheet
description: "One page of formulas, numbers, flows and likely questions for session 6: the SVM dual and kernel, the kernel memory wall, SMO caching, cascades and random features, gradient descent, data-parallel all-reduce and synchronous SGD."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Find the independent units in the mathematics, then make the reduction that joins them as cheap and as rare as possible.

## The session on one page

<Infographic
  src="/img/bits-mlso-m/s6-three-shapes-of-work.png"
  alt='Three diagrams: kernel with every pair connected, gradient with every worker reporting to one headquarters, SGD with only a sampled few reporting.'
  caption="Where to look: 1. kernel: n squared pairs, limited by memory. 2. gradient: n to one sum, limited by the network. 3. SGD: a sample, limited by noise."
/>

| Shape | Grows with | Limit | Fix |
| --- | --- | --- | --- |
| Kernel (SVM) | $n^2$ | memory | cache, cascade, random features, FP16 |
| Gradient descent | $n$, workers | network | data parallel, ring all-reduce |
| SGD | batch size | gradient noise | mini-batch, scale $\eta$, critical batch |

## 1. SVM, dual and kernel

- Primal: minimise $\tfrac12\lVert w\rVert^2 + C\sum\xi_i$ subject to $y_i(w\cdot x_i + b) \ge 1 - \xi_i$.
- Large $C$: narrow margin, few errors, overfit risk. Small $C$: wide margin, more errors.
- Dual: maximise $\sum\alpha_i - \tfrac12\sum\sum\alpha_i\alpha_j y_i y_j K_{ij}$. One $\alpha$ per sample; concave for a PSD kernel.
- RBF: $K = e^{-\gamma\lVert x-x'\rVert^2}$. $x = (1,2)$, $x' = (2,0)$, $\gamma = 0.5$: distance$^2$ 5, $K = 0.082$.
- Only support vectors ($\alpha_i > 0$) predict: 5,000 evaluations instead of 100,000.

## 2. Kernel memory and tiles

- Memory $8n^2$ bytes (FP64): $10^4$ gives 0.8 GB, $10^5$ gives 80 GB, $10^6$ gives 8 TB. FP32 halves it, FP16 quarters it.
- One million samples in FP64 needs 100 GPUs of 80 GB.
- A $4 \times 4$ tile grid has 10 unique tiles. Per processor $n^2 D/(2P)$: $n = 10^5$, $D = 100$, $P = 8$ gives $6.25\times10^{10}$.
- Distance: $\lVert x_i - x_j\rVert^2 = \lVert x_i\rVert^2 + \lVert x_j\rVert^2 - 2x_i^{\top}x_j$.

## 3. SMO, cache, cascade, random features

- SMO updates two $\alpha$ at a time: sequential outer loop, parallel inner work.
- Cache rows $R = M_{\text{cache}}/(S\,n)$. $n = 10^5$ FP32: a row is 0.4 MB, 4 GB holds 10,000 rows. Recompute $2(1-h)nD$: $2\times10^7$ falls to $2\times10^6$ at $h = 0.9$.
- LRU: cache 1, 3, 5, need 8, evict the least recent (5): 1, 3, 8.
- Cascade, $n = 10^6$, $D = 100$, $P = 16$: $10^{14}$ down to $3.9\times10^{11}$ per partition ($P^2 = 256$ times), $16$ times in total.
- Random features, $D = 1000$: $10^{14}$ to $10^{11}$ compute (1,000 times), 8 TB to 4 GB memory (2,000 times). Error about $1/\sqrt{D}$.
- Exact kernel needed: cascade. Approximation fine: random features.

## 4. Gradient descent

- $\theta_{t+1} = \theta_t - \eta\nabla J$. Stable if $\eta < 2/L$.
- $J = \theta^2$: factor $1 - 2\eta$. $\eta = 0.1$: 0.8, 0.64, 0.512. $\eta = 0.5$: one step. $\eta = 0.95$: oscillates. $\eta = 1.05$: diverges.
- Iterations $\approx \kappa\ln(1/\varepsilon)$: $\kappa = 1000$, $\varepsilon = 10^{-6}$ gives 13,816 (an upper bound).
- One linear-regression iteration: $4nd$ operations, $4\times10^9$ for $n = 10^6$, $d = 10^3$.

## 5. Data-parallel SGD

- Batch 1,024 on 4 processors: 256 each, sum the local sums, divide by $n$ once.
- $T_{\text{iter}} = T_{\text{grad}}/P + 2\frac{P-1}{P}\frac{m}{B}$. $T_{\text{grad}} = 1$, $m = 4$ GB, $B = 50$: $P = 64$ gives 0.173 s, speedup 5.78, 91% communication.
- Ring $2(G-1)M/(GB)$; server $2GM/(SB)$. $M = 400$ MB, $G = 32$, $B = 10$ GB/s: ring 0.0775 s; server 2.56 s, 0.32 s and 0.08 s for $S = 1, 8, 32$.
- Mini-batch: unbiased, variance $\sigma^2/B$. Steps per epoch $N/B$: 40,037, 5,005, 157 for $B$ = 32, 256, 8,192.
- Linear scaling: $\eta = k\eta_0$ with warm-up. ResNet-50: batch 8,192 on 256 GPUs.
- Sync step $0.3 + 0.14 = 0.44$ s. Half the batch: 0.29 s (1.5 times). Overlap: $0.1 + \max(0.2, 0.14) = 0.30$ s. FP16: 70 ms. 1-bit: 4.4 ms.

## Flow: which fix for which problem

```mermaid
flowchart TD
  A["Training is slow"] --> B{"What dominates?"}
  B -->|"memory of the n x n matrix"| C["cache, cascade, random features, FP16"]
  B -->|"all-reduce time"| D["overlap, compress, local SGD"]
  B -->|"too many iterations"| E["scale features to lower kappa, check eta below 2/L"]
  B -->|"slowest worker"| F["balance load, or go asynchronous"]
```

## Traps

- Ten times the data is 100 times the kernel memory, not 10.
- More GPUs shorten an iteration, not the number of iterations.
- Average the local sums, not the local averages.
- $\eta$ above $2/L$ diverges; the bound $\kappa\ln(1/\varepsilon)$ is not a count.
- A cache's hit rate depends on the access pattern.

## Likely questions

<details>
<summary><strong>Q1.</strong> Kernel memory for $10^{5}$ samples in FP64?</summary>

- $10^{10}$ entries times 8 bytes is 80 GB, a whole H100.

</details>

<details>
<summary><strong>Q2.</strong> How many 80 GB GPUs for a million-sample FP64 matrix, and in FP16?</summary>

- 100 GPUs in FP64 (8 TB), 25 in FP16 (2 TB).

</details>

<details>
<summary><strong>Q3.</strong> Compute the RBF kernel for $x = (1,2)$, $x' = (2,0)$, $\gamma = 0.5$.</summary>

- Distance squared 5, $K = e^{-2.5} = 0.082$.

</details>

<details>
<summary><strong>Q4.</strong> Cascade: $n = 10^{6}$, $D = 100$, $P = 16$. Work per partition?</summary>

- $62{,}500^2 \times 100 = 3.9\times10^{11}$, 256 times less than $10^{14}$.

</details>

<details>
<summary><strong>Q5.</strong> Random features with $D = 1000$ against the exact kernel?</summary>

- Compute $10^{11}$ against $10^{14}$, memory 4 GB against 8 TB.

</details>

<details>
<summary><strong>Q6.</strong> Cache holds rows 1, 3, 5; row 8 needed; 5 is least recent. Result?</summary>

- 1, 3, 8.

</details>

<details>
<summary><strong>Q7.</strong> $J = \theta^2$, $\eta = 0.1$, $\theta_0 = 1$: first three iterates?</summary>

- 0.8, 0.64, 0.512.

</details>

<details>
<summary><strong>Q8.</strong> Iterations for $\kappa = 1000$, $\varepsilon = 10^{-6}$, and time at 25 ms?</summary>

- 13,816 iterations and 345 s.

</details>

<details>
<summary><strong>Q9.</strong> Ring against a single parameter server: $M = 400$ MB, $G = 32$, $B = 10$ GB/s.</summary>

- 0.0775 s against 2.56 s.

</details>

<details>
<summary><strong>Q10.</strong> $T_{\text{fb}} = 0.3$ s, $T_{\text{AR}} = 0.14$ s: step, and step with half the batch?</summary>

- 0.44 s and 0.29 s, a 1.5 times speedup.

</details>

<details>
<summary><strong>Q11.</strong> Overlapped step for $T_f = 0.1$, $T_b = 0.2$, $T_{\text{AR}} = 0.14$?</summary>

- $0.1 + \max(0.2, 0.14) = 0.30$ s.

</details>

<details>
<summary><strong>Q12.</strong> Learning rate after growing the batch 32 times from $\eta_0 = 0.1$?</summary>

- $3.2$, with warm-up.

</details>

## Where to go next

- Session 7: [Async SGD, staleness and critical batch size](/docs/bits/mlso-madhusudhanan/session-7/async-sgd-critical-batch) and parallel k-means.
- Chapters of this session: [SVM](/docs/bits/mlso-madhusudhanan/session-6/svm-dual-kernel), [kernel memory](/docs/bits/mlso-madhusudhanan/session-6/kernel-memory-tiles), [SMO and cascade](/docs/bits/mlso-madhusudhanan/session-6/smo-cache-cascade-features), [gradient descent](/docs/bits/mlso-madhusudhanan/session-6/gradient-descent-learning-rate), [data-parallel SGD](/docs/bits/mlso-madhusudhanan/session-6/data-parallel-sgd).
