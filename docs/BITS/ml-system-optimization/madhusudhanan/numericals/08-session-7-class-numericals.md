---
id: bits-mlsom-num-session-7
title: "Session 7 numericals: kernel trick, asynchronous SGD, critical batch and parallel K-Means"
sidebar_label: "8 · Session 7 class numericals"
sidebar_position: 8
slug: /bits/mlso-madhusudhanan/numericals/session-7-class
description: "Every numerical worked in the 13 December class, with full question text, step-by-step solutions, marks and code: the polynomial kernel trick, asynchronous SGD and staleness, the critical batch size, and parallel K-Means with Lloyd, Elkan, mini-batch and Hartigan-Wong."
tags: [bits, ml-system-optimization, exam]
---

**In one line.** Fifteen problems from the Session 7 class, each solved with every step shown, because the lecturer said the polynomial kernel example is an exam question and that marks go for the formula and the steps.

:::tip Before you start
- [Session 7 chapters](/docs/bits/mlso-madhusudhanan/session-7/kmeans-objective) hold the explanations. This page is for practice.
- [SVM, gradient descent and SGD numericals](/docs/bits/mlso-madhusudhanan/numericals/svm-gd-sgd) holds the problems from the deck of Session 6. This page does not repeat them.
- Reading time: about 40 minutes, plus 3 minutes to run the code. After this page you can:
  - compute a polynomial kernel and show it equals the dot product in a larger space;
  - compare synchronous and asynchronous throughput, and read the critical batch size;
  - price one parallel K-Means iteration and prune with the triangle inequality.
:::

:::note Source and status
- Source: the class of 13 December 2026 and the problems the lecturer worked or set for self-practice. The numbers are the class's, unless a problem says "added for this site".
- Every number was recomputed in one script with Python 3.9.6 (standard library only), printed at the end of this page.
- The lecturer's hints for the exam: the paper is half mathematical and half theory from the slides; write the formula and every step; a slip in the arithmetic is not what is judged; long equations are not printed in the paper, but know the basic ones (Euclidean distance) and the cost of K-Means, order of NKD. A K-Means deck was not supplied, so the K-Means problems follow the recording.
- Percentage chances are not given here. Past papers do not cover these topics, and a guess would be false precision. The polynomial kernel example is the one the lecturer named as an exam question.
:::

## In 30 seconds

- Kernel trick: take the dot product of two points, add one and square. It equals the dot product after a map into six dimensions.
- Asynchronous SGD: nobody waits for the slow worker, so more updates per second, but each update is stale.
- Critical batch size: past it, more samples buy almost no fewer steps.
- Parallel K-Means: split the points, assign locally, send back only the centroid sums.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Kernel trick | A dot product in a big space from a cheap formula | (A·B + 1)² |
| Staleness | How many updates the shared model gained while a worker computed | 3 with 4 workers |
| Critical batch size | The batch after which more GPUs add cost, not speed | 1,000 |
| Inertia | Total squared distance of points to their centroids | 53.6 |
| Triangle inequality | d(x,c) is at least d(b,c) minus d(x,b) | 10 − 3 = 7 |
| Safety radius | Half the distance to the nearest other centroid | 5 km |

## The ideas in plain words

- The kernel trick gets the dot product of two lifted points without lifting them.
- Asynchronous SGD removes the barrier. The price is staleness.
- K-Means has two steps: assign each point to its nearest centroid, then move each centroid to the mean of its points.
- Each Lloyd iteration costs about N·K·D distance terms, and a point's distance to a far centroid can be skipped when the triangle inequality proves it cannot win.

### Worked example, step by step

1. Two points A = (2, 3) and B = (4, 5). Their dot product is 2×4 + 3×5 = 23.
2. Add one and square: (23 + 1)² = 24² = **576**.
3. Lift both points to six dimensions with the map below. Their dot product in the six dimensions is also 576.

$$
\varphi(x_1, x_2) = (1,\ \sqrt{2}x_1,\ \sqrt{2}x_2,\ x_1^2,\ \sqrt{2}x_1x_2,\ x_2^2), \qquad K(A,B) = (A \cdot B + 1)^2
$$

- In words: the kernel gives the dot product in the lifted space from one dot product, one addition and one square.

## Topic 17: Session 7 class problems

### Problem 17.1 (Polynomial Kernel Trick) · 6 marks

> A = (2, 3) and B = (4, 5) are two points that are not linearly separable in two dimensions. The map is φ(x₁, x₂) = (1, √2·x₁, √2·x₂, x₁², √2·x₁x₂, x₂²). (a) Compute φ(A)·φ(B). (b) Compute K(A, B) = (A·B + 1)². (c) Compare the work.

**Solution.**

1. φ(A) = (1, 2.828, 4.243, 4, 8.485, 9). φ(B) = (1, 5.657, 7.071, 16, 28.284, 25).
2. Multiply term by term: 1 + 16 + 30 + 64 + 240 + 225.
   - √2·2 × √2·4 = 2 × 8 = 16. √2·3 × √2·5 = 2 × 15 = 30.
   - 4 × 16 = 64. √2·6 × √2·20 = 2 × 120 = 240. 9 × 25 = 225.
3. The sum is **576**.
4. K(A, B) = (2×4 + 3×5 + 1)² = (23 + 1)² = 24² = **576**. The two agree.
5. Work: lifting needs 6 values for A and 6 for B, then 6 products and 5 additions, about 13 operations or more. The kernel needs one dot product, one addition and one square.
6. With 500 features the lifted space has about 125,000 numbers per point. The kernel still needs one dot product of length 500.

### Problem 17.2 (Synchronous against Asynchronous Throughput) · 4 marks

> Four workers update a shared model. Three take 1.0 s per update and one takes 1.5 s. Find the updates per second if every round waits for the slowest worker (synchronous), and if no worker waits (asynchronous). By how much is asynchronous faster?

**Solution.**

1. Synchronous: each round of 4 updates takes 1.5 s. 4 / 1.5 = **2.67** updates per second.
2. Asynchronous: each worker runs at its own speed. 3 × (1 / 1.0) + 1 / 1.5 = 3 + 0.67 = **3.67** updates per second.
3. Gain: 3.667 / 2.667 = 1.375, so **37.5 per cent** faster.
4. The cost: the slow worker's gradient is stale.

**Added for this site (follow-up).** 1,024 workers, 1,000 take 1.0 s and 24 take 1.3 s. Synchronous: 1,024 / 1.3 = 787.7. Asynchronous: 1,000 + 24 / 1.3 = 1,018.5. Gain: 29.3 per cent.

### Problem 17.3 (Staleness and Hogwild) · 4 marks

> (a) While one worker computes a gradient, about G − 1 other workers update the model. Give the staleness τ for G = 4, 16 and 64. (b) In Hogwild, each update touches s = 100 of m = 10⁶ parameters. The overlap chance is about s²/m. Compute it, and compute it again for s = 1,000.

**Solution.**

1. τ ≈ G − 1: **3**, **15** and **63**. Staleness grows with the number of workers.
2. s²/m = 100² / 10⁶ = 10⁴ / 10⁶ = **0.01, one per cent**.
3. For s = 1,000: 10⁶ / 10⁶ = **1**. The formula says an overlap is certain: sparse updates are the condition for Hogwild.
4. Hogwild suits sparse models, such as recommendation engines, where speed matters.

### Problem 17.4 (Critical Batch Size) · 6 marks

> Take the gradient noise scale B_noise = 1,000. Use S/S_min = 1 + B_noise/B and E/E_min = 1 + B/B_noise (steps and samples to reach a target loss). (a) Compute both ratios for B = 100, 1,000 and 10,000. (b) Which batch is the sweet spot? (c) Added for this site: at a fixed point in training, the gradient norms squared are 5.0 at B_s = 64 and 1.5 at B_b = 1,024. Estimate B_noise.

**Solution.**

| B | S/S_min | E/E_min |
| --- | --- | --- |
| 100 | 11 | 1.1 |
| 1,000 | 2 | 2 |
| 10,000 | 1.1 | 11 |

1. At 100 the steps are 11 times the minimum, but the samples are 1.1 times: too few samples per step.
2. At 10,000 the steps are almost minimal, but the samples are 11 times: GPU-hours wasted.
3. At B = B_noise both ratios are 2, the balanced point. The class says "Goldilocks": bigger gives no value, smaller is noisy.
4. For (c): |G|² ≈ (B_b·‖G_Bb‖² − B_s·‖G_Bs‖²) / (B_b − B_s) = (1536 − 320) / 960 = **1.267**.
5. tr(Σ) ≈ (‖G_Bs‖² − ‖G_Bb‖²) / (1/B_s − 1/B_b) = 3.5 / 0.014648 = **238.9**.
6. B_noise = tr(Σ) / |G|² = 238.9 / 1.267 = **188.6**.

### Problem 17.5 (Centroid and the Number of Partitions) · 4 marks

> (a) Two customers sit at P6 = (7, 5) and P8 = (5, 6). Find their centroid and the sum of squared distances to it. (b) How many ways can n points be split into two non-empty clusters? Evaluate for n = 10 and n = 100.

**Solution.**

1. Centroid = ((7 + 5)/2, (5 + 6)/2) = **(6, 5.5)**.
2. P6: (7−6)² + (5−5.5)² = 1 + 0.25 = 1.25. P8: (5−6)² + (6−5.5)² = 1 + 0.25 = 1.25. Sum **2.5**.
3. Splits into two non-empty clusters: 2^(n−1) − 1. For n = 10: 2⁹ − 1 = **511**. The class says "about 500".
4. For n = 100: 2⁹⁹ − 1 ≈ **6.3 × 10²⁹**, about 10³⁰. Trying every split is impossible, so K-Means is solved in two repeated steps instead.

:::note Correction
- The class writes 2^(n−1). Counting an exact split into two non-empty clusters gives 2^(n−1) − 1. The size of the argument is unchanged.
:::

### Problem 17.6 (Delivery Hubs: Distance Checks and Communication) · 4 marks

> A retailer has N = 10 million customers, K = 8 delivery hubs and D = 2 coordinates. Count the distance checks per iteration, the distance terms, and the numbers each worker must communicate.

**Solution.**

1. Distance checks: N × K = 10⁷ × 8 = **8 × 10⁷**.
2. Distance terms (each check has D = 2 coordinates): N·K·D = **1.6 × 10⁸**.
3. Communication: K(D + 1) = 8 × 3 = **24 numbers**: for each hub the D coordinate sums and a count.
4. Computation is large and communication is tiny, so the problem parallelises well.

### Problem 17.7 (Parallel Lloyd Iteration Time) · 6 marks

> N = 10⁷, K = 8, D = 16. Each distance needs 3 operations per feature. 32 workers each run at 10 GFLOPS. The reduce takes 2 ms. Use T = 3NKD / (P·F) + T_reduce. Find the sequential time, the parallel time, the speedup and the efficiency.

**Solution.**

1. Work = 3 × 10⁷ × 8 × 16 = **3.84 × 10⁹** operations.
2. Sequential time on one worker = 3.84 × 10⁹ / 10¹⁰ = **0.384 s**.
3. Parallel time = 3.84 × 10⁹ / (32 × 10¹⁰) + 0.002 = 0.012 + 0.002 = **0.014 s**.
4. Speedup = 0.384 / 0.014 = **27.4**.
5. Efficiency = 27.4 / 32 = **0.857, 86 per cent**. The reduce is the serial part that costs the rest.

### Problem 17.8 (Elkan, Mini-Batch and Memory) · 6 marks

> Same N, K, D as 17.7. (a) Elkan's algorithm skips 90 per cent of the distance work. Find the operations. (b) A mini-batch of 1,000 points is used per iteration. Find the operations. (c) Elkan stores N × K lower bounds and N upper bounds as 4-byte values. How much memory? (d) A variant stores two bounds per point: how much?

**Solution.**

1. (a) The fraction φ is 0.1. Work = 0.1 × 3.84 × 10⁹ = **3.84 × 10⁸**. Elkan gives the same answer as Lloyd, not an approximation.
2. (b) Mini-batch work = 3 × 1,000 × 8 × 16 = **3.84 × 10⁵**, ten thousand times less. The accuracy may suffer.
3. (c) Lower bounds: 10⁷ × 8 × 4 = 320 MB. Upper bounds: 10⁷ × 4 = 40 MB. Total **360 MB**.
4. (d) Two bounds per point: 2 × 10⁷ × 4 = **80 MB**. That is the idea of the later algorithm that keeps two bounds instead of K.
5. Elkan saves computation but costs memory. Use it only when memory is large, and when the centroids are far apart.

:::note Correction
- The class says the mini-batch figure is "10⁵" against 3.84 × 10⁹. With a batch of 1,000 the exact count is 3.84 × 10⁵.
:::

### Problem 17.9 (Triangle Inequality, Safety Radius and Bounds) · 6 marks

> A customer x is 3 km from its hub b. Another hub c is 10 km from b. (a) Find a lower bound on d(x, c). (b) Find the safety radius of b. (c) If the upper bound on d(x, b) is 4 km, can every other centroid be skipped? (d) After the hubs move, b by 1 km and c by 2 km, update the bounds and test again.

**Solution.**

1. (a) d(x, c) ≥ d(b, c) − d(x, b) = 10 − 3 = **7 km**. The other hub cannot be closer.
2. (b) Safety radius s(b) = ½ × the distance to the nearest other centroid = ½ × 10 = **5 km**.
3. (c) The upper bound 4 km is at most 5 km. Every other centroid is skipped. This is the global test.
4. (d) Upper bound grows by its own centroid's move: 4 + 1 = **5**. Lower bound falls by the other centroid's move: 7 − 2 = **5**.
5. Test: upper ≤ lower, 5 ≤ 5, so the other hub is still skipped. This is the local test.
6. The worst case is assumed: the own centroid moved away, the other moved closer.

### Problem 17.10 (When Is Parallel Mini-Batch Worth It?) · 6 marks

> A batch of 10,000 points needs 0.05 ms of compute on one core. Spreading it over 512 cores adds 0.15 ms of communication. (a) Is the parallel version faster? (b) How large must the batch be, if compute grows in proportion to the batch, for the parallel version to win?

**Solution.**

1. (a) Parallel time = 0.05 / 512 + 0.15 = 0.0001 + 0.15 = **0.15 ms**, three times slower than the 0.05 ms serial run. Parallel loses.
2. (b) The parallel version wins when compute × (1 − 1/512) exceeds 0.15 ms. Compute must exceed 0.15 / (1 − 1/512) = **0.1503 ms**.
3. That is 0.1503 / 0.05 = 3.006 times the batch, about **30,059 points**.
4. The lesson: the communication cost is fixed per iteration, so a small batch is dominated by it. Increase the batch before adding cores.

### Problem 17.11 (Hartigan–Wong Move) · 6 marks

> Cluster A = {0, 4} and cluster B = {5, 6, 7, 8, 9}, in one dimension. The point x = 4 belongs to A. (a) Find the centroids. (b) Does Lloyd's rule move x? (c) Compute the change in total error if x moves to B: ΔJ = n_B/(n_B + 1)·d(x, μ_B)² − n_A/(n_A − 1)·d(x, μ_A)². (d) Verify by computing the total error before and after.

**Solution.**

1. (a) μ_A = (0 + 4)/2 = **2**. μ_B = (5 + 6 + 7 + 8 + 9)/5 = **7**.
2. (b) d(x, μ_A) = 2 and d(x, μ_B) = 3. Lloyd keeps x in A, because A is closer.
3. (c) ΔJ = (5/6) × 3² − (2/1) × 2² = 7.5 − 8 = **−0.5**.
4. The negative value says moving x lowers the total error, so Hartigan–Wong moves it.
5. (d) Before: A has (0−2)² + (4−2)² = 8, B has 4 + 1 + 0 + 1 + 4 = 10. Total **18**.
6. After: A = {0}, error 0. B = {4, 5, 6, 7, 8, 9}, mean 6.5, error 6.25 + 2.25 + 0.25 + 0.25 + 2.25 + 6.25 = 17.5. Total **17.5**.
7. 17.5 − 18 = −0.5. It matches.

### Problem 17.12 (Why Standardise?) · 4 marks

> Customers are described by age (10 to 90 years) and annual income (10,000 to 1,000,000). Customer A is (25, 50,000) and B is (55, 60,000). (a) Compute their Euclidean distance. (b) Standardise with z = (value − mean) / standard deviation, taking age mean 50 and standard deviation 20, income mean 200,000 and standard deviation 150,000. Recompute the distance.

**Solution.**

1. (a) √(30² + 10,000²) = √(900 + 100,000,000) = **10,000.045**. The age gap of 30 years barely shows.
2. (b) Z-scores for A: age (25 − 50)/20 = −1.25, income (50,000 − 200,000)/150,000 = −1.0.
3. For B: age (55 − 50)/20 = 0.25, income (60,000 − 200,000)/150,000 = −0.933.
4. Distance = √((0.25 + 1.25)² + (−0.933 + 1.0)²) = √(2.25 + 0.0044) = **1.501**.
5. Now age carries most of the distance. Without standardisation the income would dominate, because its numbers are larger.

*The means and standard deviations are added for this site; the class gives only the two ranges.*

### Problem 17.13 (Shared Memory, Chunks and Row-Major Storage) · 4 marks

> Eight workers share one copy of a data set of N = 10⁷ rows with D = 2 float32 features. (a) Give each worker's chunk size C = N / W. (b) With row-major storage, find the byte offset of row 1,000,000. (c) How many rows fit in a 64-byte cache line?

**Solution.**

1. (a) C = 10⁷ / 8 = **1,250,000** rows each.
2. (b) Row-major stores all features of row 1, then of row 2. The offset of row i is i × D × 4 bytes = 10⁶ × 2 × 4 = **8,000,000 bytes**.
3. (c) A row is 2 × 4 = 8 bytes. 64 / 8 = **8 rows** per cache line (assuming a 64-byte line, which is typical).
4. Contiguous storage means a worker reads whole cache lines, so the cache hit rate rises. One shared copy is more memory-efficient than a copy per worker.

### Problem 17.14 (Amdahl for Parallel Assignment) · 4 marks

> Five per cent of a K-Means iteration is sequential. Find the speedup on 2, 4 and 8 workers, and the ceiling.

**Solution.**

1. S(W) = 1 / (f + (1 − f)/W) with f = 0.05.
2. W = 2: 1 / (0.05 + 0.475) = **1.905**.
3. W = 4: 1 / (0.05 + 0.2375) = **3.478**.
4. W = 8: 1 / (0.05 + 0.11875) = **5.926**.
5. Ceiling: 1 / 0.05 = **20**. The speedup is not uniform.

### Problem 17.15 (Parallel Assignment by Hand) · 8 marks

> Ten standardised points on a line: P0 = 1, P1 = 2, P2 = 3, P3 = 6, P4 = 8, P5 = 7, P6 = 9, P7 = 12, P8 = 13, P9 = 14. Take P1 and P8 as the starting centroids. Worker 0 holds P0 to P4 and worker 1 holds P5 to P9. (a) Assign every point. (b) Update the centroids. (c) Repeat until nothing changes. (d) Find the inertia. *(Points added for this site; the setup follows the class.)*

**Solution.**

1. Starting centroids: c₁ = 2, c₂ = 13.
2. Worker 0 compares its points with both centroids and needs no message from worker 1.
   - P0 = 1 → c₁. P1 = 2 → c₁. P2 = 3 → c₁.
   - P3 = 6: distances 4 and 7 → c₁. P4 = 8: distances 6 and 5 → c₂.
3. Worker 1: P5 = 7: distances 5 and 6 → c₁. P6 = 9: distances 7 and 4 → c₂. P7 = 12, P8 = 13, P9 = 14 → c₂.
4. Only the labels go back to the main process.
5. Clusters: {1, 2, 3, 6, 7} and {8, 9, 12, 13, 14}.
6. New centroids: (1 + 2 + 3 + 6 + 7)/5 = **3.8** and (8 + 9 + 12 + 13 + 14)/5 = **11.2**.
7. Second pass: P3 = 6 is 2.2 from 3.8 and 5.2 from 11.2 → cluster 1. P5 = 7 is 3.2 and 4.2 → cluster 1. P4 = 8 is 4.2 and 3.2 → cluster 2. Nothing changes, so it has converged.
8. Inertia: cluster 1 gives 7.84 + 3.24 + 0.64 + 4.84 + 10.24 = 26.8, and cluster 2 gives 10.24 + 4.84 + 0.64 + 3.24 + 7.84 = 26.8. Total **53.6**.

## Code you can run

The script recomputes every number of this page.

```python
import math

A, B = (2, 3), (4, 5)
phi = lambda p: (1, math.sqrt(2) * p[0], math.sqrt(2) * p[1], p[0] ** 2, math.sqrt(2) * p[0] * p[1], p[1] ** 2)
dot = sum(x * y for x, y in zip(phi(A), phi(B)))
print("17.1 phi dot", round(dot, 6), "kernel", (A[0] * B[0] + A[1] * B[1] + 1) ** 2)

times = [1.0, 1.0, 1.0, 1.5]
print("17.2 sync", round(len(times) / max(times), 3), "async", round(sum(1 / t for t in times), 3))
print("17.2 gain", round(sum(1 / t for t in times) / (len(times) / max(times)) - 1, 3))
print("17.3 hogwild overlap", 100 ** 2 / 1e6)

for b in (100, 1000, 10000):
    print("17.4 B", b, "steps x", 1 + 1000 / b, "samples x", 1 + b / 1000)
g2 = (1024 * 1.5 - 64 * 5.0) / (1024 - 64)
tr = (5.0 - 1.5) / (1 / 64 - 1 / 1024)
print("17.4 G2", round(g2, 4), "trace", round(tr, 2), "Bnoise", round(tr / g2, 1))

print("17.5 centroid", ((7 + 5) / 2, (5 + 6) / 2), "partitions", 2 ** 9 - 1, "%.2e" % (2 ** 99 - 1))
N, K, D = 10 ** 7, 8, 2
print("17.6 checks", N * K, "NKD", N * K * D, "comm", K * (D + 1))

N, K, D, P, F, T_R = 10 ** 7, 8, 16, 32, 1e10, 0.002
work = 3 * N * K * D
t1, tp = work / F, work / (P * F) + T_R
print("17.7 flops", work, "t1", t1, "tP", tp, "speedup", round(t1 / tp, 2), "efficiency", round(t1 / tp / P, 3))
print("17.8 mini-batch flops", 3 * 1000 * K * D, "elkan 90%", 0.1 * work)
print("17.8 memory MB: elkan", N * K * 4 / 1e6 + N * 4 / 1e6, "two-bound", 2 * N * 4 / 1e6)

print("17.9 lower bound", 10 - 3, "safety radius", 10 / 2, "bounds", 4 + 1, 7 - 2)
print("17.10 break-even compute ms", round(0.15 / (1 - 1 / 512), 4), "batch points", round(10000 * 0.15 / (1 - 1 / 512) / 0.05))

mA, mB = 2.0, 7.0
print("17.11 delta J", 5 / 6 * (4 - mB) ** 2 - 2 / 1 * (4 - mA) ** 2)
J = lambda c: sum((p - sum(c) / len(c)) ** 2 for p in c)
print("17.11 J before", J([0, 4]) + J([5, 6, 7, 8, 9]), "after", J([0]) + J([4, 5, 6, 7, 8, 9]))

za = ((25 - 50) / 20, (50000 - 200000) / 150000)
zb = ((55 - 50) / 20, (60000 - 200000) / 150000)
print("17.12 raw", round(math.hypot(30, 10000), 3), "z-scored", round(math.hypot(za[0] - zb[0], za[1] - zb[1]), 3))
print("17.13 chunk", 10 ** 7 // 8, "offset", 10 ** 6 * 2 * 4, "rows per 64 B line", 64 // 8)
print("17.14 amdahl", [round(1 / (0.05 + 0.95 / w), 3) for w in (2, 4, 8)], "ceiling", 1 / 0.05)

pts, c = [1, 2, 3, 6, 8, 7, 9, 12, 13, 14], [2, 13]
for it in (1, 2):
    lab = [min((abs(p - cc), j) for j, cc in enumerate(c))[1] for p in pts]
    cl = [[p for p, l in zip(pts, lab) if l == j] for j in (0, 1)]
    c = [sum(x) / len(x) for x in cl]
    print("17.15 iteration", it, cl, c)
print("17.15 inertia", round(sum((p - c[l]) ** 2 for p, l in zip(pts, lab)), 2))
```

Output:

```text
17.1 phi dot 576.0 kernel 576
17.2 sync 2.667 async 3.667
17.2 gain 0.375
17.3 hogwild overlap 0.01
17.4 B 100 steps x 11.0 samples x 1.1
17.4 B 1000 steps x 2.0 samples x 2.0
17.4 B 10000 steps x 1.1 samples x 11.0
17.4 G2 1.2667 trace 238.93 Bnoise 188.6
17.5 centroid (6.0, 5.5) partitions 511 6.34e+29
17.6 checks 80000000 NKD 160000000 comm 24
17.7 flops 3840000000 t1 0.384 tP 0.014 speedup 27.43 efficiency 0.857
17.8 mini-batch flops 384000 elkan 90% 384000000.0
17.8 memory MB: elkan 360.0 two-bound 80.0
17.9 lower bound 7 safety radius 5.0 bounds 5 5
17.10 break-even compute ms 0.1503 batch points 30059
17.11 delta J -0.5
17.11 J before 18.0 after 17.5
17.12 raw 10000.045 z-scored 1.501
17.13 chunk 1250000 offset 8000000 rows per 64 B line 8
17.14 amdahl [1.905, 3.478, 5.926] ceiling 20.0
17.15 iteration 1 [[1, 2, 3, 6, 7], [8, 9, 12, 13, 14]] [3.8, 11.2]
17.15 iteration 2 [[1, 2, 3, 6, 7], [8, 9, 12, 13, 14]] [3.8, 11.2]
17.15 inertia 53.6
```

**Reading the output.**

- 17.1 prints 576 twice: the lifted dot product and the kernel agree.
- 17.2 shows 2.667 against 3.667, a 37.5 per cent gain. A wrong run would show the same number for both, which means the slow worker was not left out.
- 17.4 reproduces the table: 11 and 1.1, then 2 and 2, then 1.1 and 11.
- 17.7 gives a speedup of 27.43 on 32 workers, an efficiency of 0.857.
- 17.11 shows −0.5 from the formula and 18 to 17.5 from the direct totals. The two must agree.
- 17.15 converges after one assignment: both iterations print the same clusters.

**Line by line.**

- `phi` builds the six-dimension lift. The code never lifts for the kernel line.
- `sum(1 / t for t in times)` is the asynchronous rate: each worker contributes its own rate.
- `min((abs(p - cc), j) ...)[1]` picks the nearest centroid's index.

## Common mistakes

- **Squaring before adding one.** K = (A·B + 1)², not A·B² + 1. Add one first, then square.
- **Applying the synchronous rate to asynchronous SGD.** Asynchronous is the sum of each worker's rate, not the count divided by the slowest time.
- **Forgetting the plus one in the chunk count and the inertia sign.** Keep the formula in front of you and write each step.
- **Using the Elkan lower bound as the exact distance.** It is only a bound: 7 km means "at least 7".
- **Not standardising.** Income swamps age, and the clusters become clusters of income only.
- **Assuming parallel is always faster.** When communication is larger than compute, as in 17.10, more cores slow the job.

## Practice questions

:::note Added for this site
- These problems are written for this site, in the style of the class examples.
:::

<details>
<summary><strong>Q1 (Easy).</strong> A = (1, 2) and B = (3, 1). Compute (A·B + 1)².</summary>

- A·B = 3 + 2 = 5. Add one: 6. Square: **36**.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Five workers take 1.0 s per update except one at 2.0 s. Synchronous and asynchronous updates per second?</summary>

- Synchronous: 5 / 2.0 = 2.5.
- Asynchronous: 4 × 1 + 1/2 = 4.5.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> B_noise = 2,000. Compute S/S_min and E/E_min for B = 500.</summary>

- S/S_min = 1 + 2000/500 = 5. E/E_min = 1 + 500/2000 = 1.25.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> N = 5 × 10⁶, K = 10, D = 4, 3 operations per feature, 16 workers at 5 GFLOPS, reduce 1 ms. Parallel time and speedup?</summary>

- Work = 3 × 5×10⁶ × 10 × 4 = 6 × 10⁸. Serial time = 6×10⁸ / 5×10⁹ = 0.12 s.
- Parallel = 0.12 / 16 + 0.001 = 0.0075 + 0.001 = 0.0085 s.
- Speedup = 0.12 / 0.0085 = 14.1.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A point is 2 km from its hub. The nearest other hub is 6 km from that hub. Can every other hub be skipped?</summary>

- Safety radius = 6/2 = 3 km. The point is within 2 km, which is under 3, so yes.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Cluster A = {1, 3, 5}, cluster B = {8, 10}. Should the point 5 move to B by the Hartigan–Wong rule?</summary>

- μ_A = 3, μ_B = 9. d(5, μ_A)² = 4, d(5, μ_B)² = 16.
- ΔJ = (2/3) × 16 − (3/2) × 4 = 10.667 − 6 = +4.667.
- Positive, so moving raises the error. Keep it in A.

</details>

## Go deeper

- The explanations behind these problems: [Session 7 chapters](/docs/bits/mlso-madhusudhanan/session-7/kmeans-objective).
- The earlier K-Means problems from the webinar deck: [Distributed K-Means numericals](/docs/bits/mlso-madhusudhanan/numericals/kmeans).

## Check yourself

- I can show that (A·B + 1)² equals the dot product after the six-dimension lift.
- I can compute throughput for synchronous and asynchronous SGD.
- I can read the critical batch size from the two ratios.
- I can price a parallel Lloyd iteration and apply Elkan's bounds.

## Where to go next

- Next: [Model paper 1 (mid-semester)](/docs/bits/mlso-madhusudhanan/numericals/model-paper-1).
- Related: [SVM, gradient descent and SGD numericals](/docs/bits/mlso-madhusudhanan/numericals/svm-gd-sgd).
