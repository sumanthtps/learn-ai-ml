---
id: bits-mlsom-num-svm-gd-sgd
title: "SVM, gradient descent and distributed training numericals"
sidebar_label: "6 · SVM, GD, SGD (Session 6)"
sidebar_position: 6
slug: /bits/mlso-madhusudhanan/numericals/svm-gd-sgd
description: "All numerical problems from the Session 6 deck of ML System Optimization (RBF kernel, kernel memory, tiling, SMO row cache, cascade SVM, random features, learning-rate stability, iterations to accuracy, data-parallel GD, parameter server vs ring, mini-batch noise, critical batch, synchronous SGD, overlap, compression, Hogwild, asynchronous SGD, a 64-GPU plan) plus practice on SSP and ring all-reduce."
tags: [bits, ml-system-optimization, exam]
---

**In one line.** Kernel SVMs hit an n² memory wall; gradient methods hit an all-reduce wall; every problem here measures one of the two.

:::tip Before you start

- [Clusters and scaling](/docs/bits/mlso-madhusudhanan/session-5/clusters-and-scaling) for the α–β model.
- [Slides: k-means, SVM, GD and CNN](/docs/bits/mlso-madhusudhanan/session-4/slides-kmeans-svm-gd-cnn) for the algorithms.
- Reading time: about 60 minutes. After this page you can:
  - decide whether a kernel matrix fits and pick cascade or random features;
  - compute step time for synchronous data-parallel SGD, with and without overlap;
  - compare a parameter server with a ring all-reduce in seconds.

:::

:::note Source and status
- Problems are the worked examples and two "Given / Find" problems of `MLSO_Session_6.pptx`, rewritten as full questions.
- Topic 15 practice (SSP, ring all-reduce, stragglers) follows EC-3 Q1, Q2 and Q4. Those topics are not in the Session 1 to 6 decks.
- Every number was recomputed with Python 3.9.6 and numpy 1.26.4 on 11 December 2026.
:::

## In 30 seconds

- An SVM compares every pair of samples: $n^2$ work and memory.
- Gradient descent asks every worker for a report each step: the all-reduce is the cost.
- Like a company: comparing every customer with every other is a memory problem; collecting reports from every branch is a network problem; polling a sample of branches (SGD) is cheaper but noisier.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| RBF kernel | $e^{-\gamma\lVert x - x'\rVert^2}$ | 0.082 for distance² 5, γ = 0.5 |
| SMO | SVM solver that updates two multipliers at a time | reads 2 kernel rows per step |
| Condition number κ | Largest over smallest curvature | 1 000 |
| Ring all-reduce | Sum across G workers in $2(G-1)$ steps | 0.078 s for 400 MB on 32 |
| Parameter server | Workers push gradients to servers and pull weights | 2.56 s with one server |
| Critical batch $B_{noise}$ | Batch beyond which more workers mostly add cost | 4 096 |

## The idea in plain words

- Ring all-reduce per worker link: $T = 2\frac{G-1}{G}\frac{m}{B}$, nearly constant in G.
- Parameter server per server link: $T = \frac{2 G m}{S B}$, growing with G.

### Worked example, step by step

1. m = 400 MB, G = 32 workers, B = 10 GB/s.
2. Ring: $2 \times \frac{31}{32} \times \frac{0.4}{10} = 0.0775$ s.
3. PS with one server: $2 \times 32 \times 0.4 / 10 = 2.56$ s.
4. PS with 32 shards: 0.08 s, matching the ring only with one shard per worker.

$$
T_{ring} = 2\,\frac{G-1}{G}\,\frac{m}{B}, \qquad T_{PS} = \frac{2\,G\,m}{S\,B}
$$

- In words: the ring spreads the bytes over every link; the server funnels them into S links.

## Topic 13: Kernel SVM at scale

**Marks if asked:** 3 to 6. **Chance:** mid-sem 30%, compre 40%.

### Problem 13.1 (Dual Problem and Kernel Trick)

> x = (1, 2), x′ = (2, 0), γ = 0.5. Compute the RBF kernel value.

**Solution.** $\lVert x - x'\rVert^2 = 1 + 4 = 5$; $K = e^{-2.5} = 0.082$.

### Problem 13.2 (Cost of the Kernel Matrix)

> FP64 kernel memory for n = 10⁴, 10⁵ and 10⁶.

**Solution.** $8n^2$: 0.8 GB, 80 GB, 8 TB. Ten times the data needs 100 times the memory.

### Problem 13.3 (Parallel Kernel Computation)

> n = 10⁵, d = 100: distance terms using symmetry, and per GPU on P = 8.

**Solution.** $n^2 d/2 = 5 \times 10^{11}$; $6.25 \times 10^{10}$ per GPU.

### Problem 13.4 (Kernel Row Caching in SMO)

> n = 10⁵, d = 100, FP32. Size of one kernel row; rows in a 4 GB cache; recomputation per iteration (two rows) with hit rate h = 0.9.

**Solution.** Row 0.4 MB; 10 000 rows (10% of n). Recompute $2(1-h)nd = 2 \times 10^6$ instead of $2 \times 10^7$, plus $2hn = 1.8 \times 10^5$ cached reads.

### Problem 13.5 (Cascade SVM in Detail)

> n = 10⁶, d = 100, P = 16 partitions, 10% support vectors. Kernel cost of the full problem, one partition, all partitions, and one layer-2 SVM.

**Solution.**

1. Full: $n^2 d = 10^{14}$. One partition: $62\,500^2 \times 100 = 3.9 \times 10^{11}$ ($P^2 = 256$× less).
2. All 16: $6.25 \times 10^{12}$ ($P = 16$× less in total).
3. Layer 2 merges 2 × 6 250 = 12 500 SVs: $12\,500^2 \times 100 = 1.6 \times 10^{10}$.

### Problem 13.6 (Beyond the Kernel: Random Features)

> n = 10⁶, d = 100, D = 1 000 random features. Compute and memory against the exact kernel.

**Solution.** Exact $10^{14}$ and 8 TB; random features $nDd = 10^{11}$ and $4nD = 4$ GB: 1 000× less compute, 2 000× less memory.

### Problem 13.7 (Scaling an RBF SVM to 10⁶ Samples)

> Given: n = 10⁶ samples, 100 features, RBF kernel, FP32; 8 GPUs, each 80 GB and 20 TFLOP/s effective; each kernel entry costs 2d FLOPs.
> Find: (a) does the exact kernel fit; (b) the time to compute it; (c) does a 16-way cascade fit; (d) the cost of random features with D = 2 000; (e) a recommendation.

**Solution.**

1. (a) $4n^2 = 4$ TB against $8 \times 80 = 640$ GB: 6.25× too large.
2. (b) Unique entries $n(n+1)/2 = 5 \times 10^{11}$, × 200 FLOPs = $10^{14}$ FLOPs, over 160 TFLOP/s = 0.625 s. Compute is not the problem; memory is.
3. (c) $62\,500^2 \times 4$ B = 15.6 GB per partition; two per GPU = 31.3 GB: fits.
4. (d) $nD \times 4$ B = 8 GB (one GPU); building z: $2nDd = 4 \times 10^{11}$ FLOPs = 0.02 s; each epoch $2nD = 4 \times 10^9$ FLOPs.
5. (e) Random features for speed; a cascade when exact-kernel accuracy is needed.

## Topic 14: Gradient descent and SGD

**Marks if asked:** 4 to 8. **Chance:** mid-sem 35%, compre 80% (EC-3 Q4d and Q5).

### Problem 14.1 (Update Rule and Learning Rate)

> For J(θ) = θ², gradient descent multiplies θ by (1 − 2η) each step. Describe η = 0.1, 0.45, 0.5, 0.95 and 1.05, and give the stability limit.

**Solution.** Factors 0.8 (slow), 0.1 (fast), 0 (one step), −0.9 (oscillates, converges), −1.1 (diverges). Stable if $|1 - 2\eta| < 1$, that is $0 < \eta < 1$; in general $\eta < 2/L$ with L = 2 here.

### Problem 14.2 (Iterations to Accuracy)

> κ = 1 000, ε = 10⁻⁶, η = 1/L. Iterations, and time at 25 ms per iteration on 16 workers? And for κ = 10?

**Solution.** $t \approx \kappa \ln(1/\varepsilon) = 1\,000 \times 13.8 = 13\,816$ iterations, 345 s. For κ = 10, about 138 iterations.

### Problem 14.3 (Why Gradient Descent Is Heavy; Parallel Time per Iteration)

> Linear regression, n = 10⁶, d = 10³: operations per iteration (Xθ and Xᵀr at 2nd each)? At 10 GFLOP/s, time serially and on P = 16? Then a deep net with $T_{grad}$ = 1 s, m = 4 GB, B = 50 GB/s on P = 64: compute, all-reduce, speedup and communication share.

**Solution.**

1. $4nd = 4 \times 10^9$ operations; 0.4 s; 25 ms on 16 (the 4 KB gradient all-reduce is microseconds).
2. Deep net: compute $1/64 = 0.016$ s; all-reduce $2 \times \frac{63}{64} \times \frac{4}{50} = 0.158$ s; $S = 1/0.174 = 5.8$; communication 91% of the step.

### Problem 14.4 (Parameter Server vs Ring All-Reduce)

> m = 400 MB, G = 32, B = 10 GB/s. Ring time; PS with S = 1, 8, 32.

**Solution.** Ring 0.078 s; PS 2.56 s, 0.32 s, 0.08 s (worked above).

### Problem 14.5 (Stochastic Gradient Descent; Choosing the Batch Size)

> Gradient noise falls as $\sigma/\sqrt{|B|}$: noise at |B| = 256? Steps per epoch for n = 1 281 167 at |B| = 32, 256, 8 192?

**Solution.** $\sigma/16$. Steps $\lceil n/|B| \rceil$: 40 037, 5 005, 157.

### Problem 14.6 (The Critical Batch Size)

> $S = S_{min}(1 + B_{noise}/B)$, $E = E_{min}(1 + B/B_{noise})$, $B_{noise}$ = 1 000. Steps and samples at B = 100, 1 000, 10 000.

**Solution.** B = 100: 11 $S_{min}$, 1.1 $E_{min}$. B = 1 000: 2 and 2. B = 10 000: 1.1 $S_{min}$, 11 $E_{min}$.

### Problem 14.7 (Synchronous Data-Parallel SGD; Reducing Communication in SGD)

> 1B parameters in FP32 (m = 4 GB), 8 nodes at 50 GB/s, forward + backward 0.3 s (forward 0.1, backward 0.2). Find the all-reduce time, step time, the step with half the local batch, the overlapped step, and the all-reduce with FP16 and with 1-bit gradients.

**Solution.**

1. $T_{AR} = 2 \times \frac78 \times \frac{4}{50} = 0.14$ s; step 0.44 s (one third communication).
2. Half batch: $0.15 + 0.14 = 0.29$ s, only 1.5× faster; the all-reduce is now 48% of the step.
3. Overlap: $0.1 + \max(0.2, 0.14) = 0.30$ s, 1.47× faster.
4. FP16: 0.07 s (fully hidden). 1-bit: 4 GB/32 = 0.125 GB, 4.4 ms.

### Problem 14.8 (Asynchronous SGD and Staleness)

> (a) Hogwild: each update touches s = 100 of m = 10⁶ parameters; overlap chance? (b) Four workers: three take 1.0 s per update, one 1.5 s. Updates per second, sync vs async?

**Solution.** (a) $s^2/m = 10^4/10^6 = 1\%$. (b) Sync: 4 updates per 1.5 s = 2.67/s. Async: $3 + 1/1.5 = 3.67$/s, 37.5% more.

### Problem 14.9 (Data-Parallel SGD on 64 GPUs)

> Given: 10⁸ parameters, FP32 gradient m = 400 MB; per GPU local batch b = 64, forward + backward 0.2 s (forward 1/3, backward 2/3); G = 64 GPUs, ring all-reduce at 25 GB/s; n = 1 281 167; $B_{noise}$ = 4 096.
> Find: (a) step time without and with overlap; (b) global batch vs $B_{noise}$; (c) epoch time; (d) the gain from 256 GPUs at the same b; (e) a parameter server with S = 8.

**Solution.**

1. (a) $T_{AR} = 2 \times \frac{63}{64} \times \frac{0.4}{25} = 31.5$ ms; serial step 0.2315 s; overlapped $0.067 + \max(0.133, 0.0315) = 0.200$ s.
2. (b) $|B| = 64 \times 64 = 4\,096 = B_{noise}$: $S = 2S_{min}$, $E = 2E_{min}$.
3. (c) $\lceil 1\,281\,167/4\,096 \rceil = 313$ steps: 72.5 s, or 62.6 s with overlap.
4. (d) 256 GPUs: |B| = 16 384, $S = 1.25 S_{min}$: 1.6× fewer steps for 4× GPUs (efficiency 40%) and $E = 5E_{min}$.
5. (e) $2 \times 64 \times 0.4/(8 \times 25) = 0.256$ s: 8× the ring and longer than the compute.

## Topic 15: Distributed training practice (SSP, ring, stragglers)

**Marks if asked:** 4 to 10. **Chance:** mid-sem 10%, compre 85% (EC-3 Q1, Q2, Q4: 22 marks).

- The past-paper versions are solved in [Past-paper numericals](/docs/bits/mlso-madhusudhanan/numericals/past-papers). The practice questions below vary them.

## Code you can run

This script recomputes the Session 6 problems.

```python
import math
import numpy as np

print("13.1", round(math.exp(-0.5 * ((1 - 2) ** 2 + (2 - 0) ** 2)), 4))
print("13.2", [8 * n**2 / 1e9 for n in (1e4, 1e5, 1e6)])
print("13.3", 1e5**2 * 100 / 2, 1e5**2 * 100 / 16)
print("13.4", 1e5 * 4 / 1e6, 4e9 / 4e5, 2 * 0.1 * 1e5 * 100, 2 * 0.9 * 1e5)
print("13.5", 1e6**2 * 100, 62500**2 * 100, 16 * 62500**2 * 100, 12500**2 * 100)
print("13.6", 1e6 * 1000 * 100, 4 * 1e6 * 1000 / 1e9)
print("13.7", 4e12 / 640e9, round(1e6 * (1e6 + 1) / 2 * 200 / 160e12, 3), 62500**2 * 4 / 1e9, 1e6 * 2000 * 4 / 1e9, 2 * 1e6 * 2000 * 100 / 20e12)

print("14.1", [round(1 - 2 * e, 2) for e in (0.1, 0.45, 0.5, 0.95, 1.05)])
print("14.2", round(1000 * math.log(1e6)), round(13816 * 0.025, 1), round(10 * math.log(1e6)))
ar = 2 * 63 / 64 * 4 / 50
print("14.3", 4 * 1e6 * 1e3, 4e9 / 1e10, round(ar, 4), round(1 / (1 / 64 + ar), 2), round(ar / (1 / 64 + ar), 2))
print("14.4", 2 * 31 / 32 * 0.4 / 10, [2 * 32 * 0.4 / (s * 10) for s in (1, 8, 32)])
print("14.5", 1 / math.sqrt(256), [math.ceil(1281167 / b) for b in (32, 256, 8192)])
print("14.6", [(1 + 1000 / b, 1 + b / 1000) for b in (100, 1000, 10000)])
ar8 = 2 * 7 / 8 * 4 / 50
print("14.7", ar8, 0.3 + ar8, 0.15 + ar8, round(ar8 / (0.15 + ar8), 2), 0.1 + max(0.2, ar8), ar8 / 2, round(ar8 / 32 * 1e3, 2))
print("14.8", 100**2 / 1e6, round(4 / 1.5, 2), round(3 + 1 / 1.5, 2), round((3 + 1 / 1.5) / (4 / 1.5) - 1, 3))
t = 2 * 63 / 64 * 0.4 / 25
steps = math.ceil(1281167 / 4096)
print("14.9", t, 0.2 + t, round(0.2 / 3 + max(0.4 / 3, t), 3), 64 * 64, steps, round(steps * (0.2 + t), 1), round(steps * 0.2, 1), (1 + 1) / (1 + 0.25), 2 * 64 * 0.4 / (8 * 25))

rng = np.random.default_rng(0)
g = rng.normal(size=(4096, 1))
print("noise check", round(float(g[:256].mean()), 3), round(1 / math.sqrt(256), 4))
```

**Reading the output.**

- `13.7 6.25 0.625 15.625 8.0 0.02`: memory, not compute, rules out the exact kernel.
- `14.3 ... 5.78 0.91`: 64 workers give under 6× when the all-reduce is 91% of the step.
- `14.9 0.0315 0.2315 0.2 4096 313 72.5 62.6 1.6 0.256`: the full 64-GPU plan.
- `noise check`: one mean of 256 unit-variance draws; it should sit within about ±0.0625 (one standard deviation) of 0 most of the time.

**Line by line.**

- `1 + b / 1000` is samples over the minimum, the price of a large batch.
- `0.2 / 3 + max(0.4 / 3, t)` is forward plus the larger of backward and the all-reduce.
- `rng.normal(...)` with seed 0 is a quick sanity check of the $1/\sqrt{B}$ noise rule.

## Common mistakes

- Using $8n^2$ when the question says FP32. FP32 is $4n^2$.
- Halving the batch and expecting half the step time. The all-reduce depends on model size, not batch size.
- Forgetting the factor 2 in the parameter server: every worker pushes and pulls.
- Taking κ ln(1/ε) as exact. It is an upper bound; a well-conditioned problem can converge in one step.

## Practice questions

:::note Added for this site
- These problems are written for this site, in the style of EC-3.
:::

<details>
<summary><strong>Q1 (Easy).</strong> FP32 kernel matrix for n = 2 × 10⁵. Memory? Does it fit 4 GPUs of 80 GB?</summary>

- $4n^2 = 4 \times 4 \times 10^{10} = 160$ GB; 4 × 80 = 320 GB: fits, at 40 GB per GPU, leaving 40 GB each for everything else.

</details>

<details>
<summary><strong>Q2 (Medium).</strong> A 350M-parameter FP16 model on 16 GPUs at 100 GB/s ring bandwidth. All-reduce time? With one parameter server at 100 GB/s?</summary>

- $m = 0.7$ GB. Ring: $2 \times \frac{15}{16} \times 0.7/100 = 13.1$ ms.
- PS, S = 1: $2 \times 16 \times 0.7/100 = 224$ ms, 17× slower.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> SSP with s = 4 and six workers at iterations 30, 33, 35, 31, 29, 34. Staleness, in bounds?, and what happens if the worker at 35 tries to start 36?</summary>

- $35 - 29 = 6 > 4$: out of bounds; the largest allowed is $29 + 4 = 33$.
- The worker at 35 (and the one at 34) must block until the slowest reaches at least $36 - 4 = 32$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Ring all-reduce of 200 MB over 4 GPUs at 300 GB/s inside a node, then 4 nodes at 50 GB/s. Total communication, hierarchical, no overlap.</summary>

- Intra: $2 \times \frac34 \times 0.2/300 = 1.0$ ms.
- Inter: $2 \times \frac34 \times 0.2/50 = 6.0$ ms. Total 7.0 ms.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Synchronous step: forward 0.05 s, backward 0.1 s, all-reduce 0.12 s. Serial step, overlapped step, and the all-reduce with FP16?</summary>

- Serial $0.05 + 0.1 + 0.12 = 0.27$ s.
- Overlapped $0.05 + \max(0.1, 0.12) = 0.17$ s (0.02 s still exposed).
- FP16: 0.06 s, hidden: step $0.15$ s.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> 32 workers, one straggler at 2× time. Sync throughput relative to normal, and async update rate relative to normal?</summary>

- Sync: every step waits for the straggler: 50% of normal.
- Async: $(31 + 0.5)/32 = 98.4\%$ of normal, with the straggler's gradients staler.

</details>

## Go deeper

- P. Goyal et al., "Accurate, large minibatch SGD", arXiv:1706.02677 (cited in the deck).
- S. McCandlish et al., "An empirical model of large-batch training", arXiv:1812.06162.
- H. P. Graf et al., "Parallel support vector machines: the cascade SVM", NIPS 2005.

## Check yourself

- I can decide whether a kernel fits and choose cascade or random features.
- I can compute ring and parameter-server all-reduce times.
- I can compute synchronous step time with overlap and compression.
- I can apply the critical batch formulas.

## Where to go next

- Next: [Distributed K-Means numericals](/docs/bits/mlso-madhusudhanan/numericals/kmeans).
- Related: [Model paper 2 (comprehensive)](/docs/bits/mlso-madhusudhanan/numericals/model-paper-2).
