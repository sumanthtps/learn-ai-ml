---
id: bits-mlsom-s7-cheatsheet
title: "Session 7 Cheat Sheet: Async SGD, Critical Batch and Parallel k-Means"
sidebar_label: "99 · Cheat sheet"
sidebar_position: 99
slug: /bits/mlso-madhusudhanan/session-7/cheatsheet
description: "One page of formulas, numbers, flows and likely questions for session 7: the polynomial kernel example, asynchronous SGD and staleness, the critical batch size, and parallel k-means with Lloyd, k-means++, Elkan, mini-batch and Hartigan-Wong."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Skip, sample or move one point at a time: each k-means variant attacks a different cost of the same two-step loop.

## The session on one page

<Infographic
  src="/img/bits-mlso-m/s7-delivery-hubs-frames.png"
  alt='Three scatter plots of customers coloured by delivery hub, from random hubs to settled hubs.'
  caption="Where to look: 1. left, random hubs. 2. middle, two rounds in. 3. right, settled hubs in the middle of their customers."
/>

| Method | Idea | Cost | Output |
| --- | --- | --- | --- |
| Lloyd | Assign to nearest, average, repeat | $NKD$ per round | Standard |
| Elkan | Skip distances using the triangle inequality | $\varphi NKD$, extra memory $NK$ | Same as Lloyd |
| Mini-batch | Update from a random sample | batch $\times KD$ | Noisier, a little worse |
| Hartigan-Wong | Move one point if $\Delta J < 0$ | sequential | Can beat Lloyd |

## 1. The kernel trick by example

- $A = (2,3)$, $B = (4,5)$. Lift $\phi(x_1,x_2) = (1, \sqrt2 x_1, \sqrt2 x_2, x_1^2, \sqrt2 x_1x_2, x_2^2)$: $\phi(A)\cdot\phi(B) = 1 + 16 + 30 + 64 + 240 + 225 = 576$.
- Kernel: $(A\cdot B + 1)^2 = 24^2 = 576$. About 13 operations against a dot product and a square.
- Ring: after $2(G-1)$ passes every worker holds the total. One 30% slow worker among 1,024 leaves 76.9% useful work.

## 2. Async SGD and critical batch

- Sync: wait for the slowest. Async: no barrier, stale gradients $\tau \approx G - 1$.
- Four workers, three at 1.0 s and one at 1.5 s: sync 2.67, async 3.67 updates/s, +37.5%.
- Hogwild overlap $s^2/m$: $100^2/10^6 = 1\%$.
- $B_{\text{noise}} = \operatorname{tr}(\Sigma)/\lVert G\rVert^2$. $S = S_{\min}(1 + B_{\text{noise}}/B)$, $E = E_{\min}(1 + B/B_{\text{noise}})$. At $B_{\text{noise}} = 1000$: $B = 100, 1000, 10000$ give steps 11, 2, 1.1 and samples 1.1, 2, 11.
- 64 GPUs, local batch 64, $B_{\text{noise}} = 4096$: step 0.2315 s, 313 steps per epoch, 72.5 s. 256 GPUs: 1.6 times fewer steps, 2.5 times more samples.

## 3. k-means objective

- $\mu_j = \frac{1}{|S_j|}\sum x_i$. $J = \sum_j\sum_{i\in S_j}\lVert x_i - \mu_j\rVert^2$.
- $(7,5), (5,6)$ give centroid $(6, 5.5)$.
- Splits of $N$ points: $2^{N-1}$: 512 for 10, $\approx 10^{30}$ for 100. So two steps: assign, then average.
- $10^7$ customers, 8 hubs: $NK = 8\times10^7$ checks, $NKD = 1.6\times10^8$ for $D = 2$, communication $K(D+1) = 24$.

## 4. Lloyd in parallel and seeding

- $T_{\text{par}} \approx 3NKD/(PF) + T_{\text{reduce}}$. The 3: subtract, multiply, add. $N = 10^7$, $K = 8$, $D = 16$: $3.84\times10^9$ operations.
- k-means++: $P(x_i) = D(x_i)^2/\sum D^2$, guarantee $8(\ln K + 2)$.
- Exam: know the Euclidean distance and $O(NKD)$; equations are not given.

## 5. Elkan, mini-batch, Hartigan-Wong

- Triangle: $d(b,c) \ge 2d(x,b) \Rightarrow d(x,c) \ge d(x,b)$. House 3 km, other hub 10 km from its hub: at least 7 km.
- Safety radius $s(c) = \tfrac12\min d(c,c')$: hubs 10 km apart give 5 km.
- Bounds: $u_i \le s(c)$ skips all. Update $u_i \leftarrow u_i + \delta$, $l_{ij} \leftarrow l_{ij} - \delta$. Memory $NK$; Hamerly keeps two bounds per point.
- Mini-batch $\mu_j \leftarrow (1-\eta_j)\mu_j + \eta_j\bar x$, $\eta_j = n_j/v_j$. Variance $\sigma^2/n_j$: 100, 10, 1. Break-even at 30,000 points (0.05 ms per 10,000 against 0.15 ms).
- Hartigan-Wong $\Delta J = \frac{n_B}{n_B+1}\lVert x-\mu_B\rVert^2 - \frac{n_A}{n_A-1}\lVert x-\mu_A\rVert^2$. $A=\{0,4\}$, $B=\{5..9\}$: $7.5 - 8 = -0.5$.

## 6. Shared memory and assignment

- Chunk $C = N/W$. Processes avoid the GIL. Row-major: $1,2,3,4,5,6$ with 4-byte offsets 0 to 20. A cache line is fetched together.
- Z-score: 20, 30, 40, 50 give $-1.342, -0.447, 0.447, 1.342$.
- Amdahl: $S(W) = 1/(f + (1-f)/W)$. $f = 0.2$: 1.67, 2.50, 3.33 for $W = 2, 4, 8$.
- Work per point $3KD + K = 14$ for $K = D = 2$.

## Flow: which k-means variant?

```mermaid
flowchart TD
  A["k-means is slow"] --> B{"What is the problem?"}
  B -->|"too many distance checks, clusters far apart"| C["Elkan: exact, needs memory N x K"]
  B -->|"too many points"| D["mini-batch: cheaper, accept about 7-9 percent more error"]
  B -->|"stuck above the best error"| E["k-means++ start, then Hartigan-Wong sweeps"]
  B -->|"features on different scales"| F["standardise with z-scores first"]
```

## Traps

- Elkan is exact, not an approximation.
- Bounds use plain distances, not squared.
- Sending points instead of sums and counts.
- Unscaled features: the largest numbers decide.
- Averaging local averages instead of sums.
- Past $B_{\text{noise}}$, extra GPUs mostly add samples.

## Likely questions

<details>
<summary><strong>Q1.</strong> Compute the polynomial kernel for $A = (2,3)$, $B = (4,5)$.</summary>

- $A\cdot B = 23$, $(23+1)^2 = 576$.

</details>

<details>
<summary><strong>Q2.</strong> Sync against async updates per second: 1.0, 1.0, 1.0, 1.5 s.</summary>

- $4/1.5 = 2.67$ and $3 + 1/1.5 = 3.67$, 37.5% more.

</details>

<details>
<summary><strong>Q3.</strong> $B_{\text{noise}} = 1000$, $B = 10000$: steps and samples?</summary>

- $1.1\,S_{\min}$ and $11\,E_{\min}$.

</details>

<details>
<summary><strong>Q4.</strong> Hogwild overlap for $s = 100$, $m = 10^6$?</summary>

- $s^2/m = 1\%$.

</details>

<details>
<summary><strong>Q5.</strong> Centroid of $(7,5)$ and $(5,6)$?</summary>

- $(6, 5.5)$.

</details>

<details>
<summary><strong>Q6.</strong> Why is exhaustive clustering impossible?</summary>

- $2^{N-1}$ splits: about $10^{30}$ for $N = 100$.

</details>

<details>
<summary><strong>Q7.</strong> $3NKD$ for $N = 10^7$, $K = 8$, $D = 16$?</summary>

- $3.84\times10^9$ operations.

</details>

<details>
<summary><strong>Q8.</strong> Why the 3 in $3NKD/(PF)$?</summary>

- Subtract, multiply and add per feature.

</details>

<details>
<summary><strong>Q9.</strong> House 3 km from its hub, another hub 10 km from that hub: bound and safety radius?</summary>

- At least 7 km to the other hub. Safety radius $10/2 = 5$ km.

</details>

<details>
<summary><strong>Q10.</strong> If Elkan eliminates 90% of distances, $\varphi$ and the output?</summary>

- $\varphi = 0.1$, output identical to Lloyd's.

</details>

<details>
<summary><strong>Q11.</strong> Hartigan-Wong $\Delta J$ for point 4 moving to $B = \{5..9\}$ from $A = \{0, 4\}$?</summary>

- $\frac56\times9 - \frac21\times4 = -0.5$: move it.

</details>

<details>
<summary><strong>Q12.</strong> Amdahl $f = 0.2$, $W = 8$?</summary>

- $1/(0.2 + 0.1) = 3.33$.

</details>

## Where to go next

- Chapters: [kernel trick and SGD recap](/docs/bits/mlso-madhusudhanan/session-7/kernel-trick-sgd-recap), [async SGD](/docs/bits/mlso-madhusudhanan/session-7/async-sgd-critical-batch), [k-means objective](/docs/bits/mlso-madhusudhanan/session-7/kmeans-objective), [Lloyd in parallel](/docs/bits/mlso-madhusudhanan/session-7/lloyd-parallel-seeding), [Elkan, mini-batch, Hartigan-Wong](/docs/bits/mlso-madhusudhanan/session-7/elkan-minibatch-hartigan), [shared memory and assignment](/docs/bits/mlso-madhusudhanan/session-7/kmeans-shared-memory-standardise).
- Earlier: [Session 6 cheat sheet](/docs/bits/mlso-madhusudhanan/session-6/cheatsheet).
