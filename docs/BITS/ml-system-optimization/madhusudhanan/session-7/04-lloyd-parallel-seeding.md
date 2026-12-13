---
id: bits-mlsom-s7-lloyd-parallel
title: "Lloyd in Parallel, Seeding and the Faster Variants"
sidebar_label: "4 · Lloyd in parallel"
sidebar_position: 4
slug: /bits/mlso-madhusudhanan/session-7/lloyd-parallel-seeding
description: "The three variants compared at a glance, Lloyd's loop and its cost, 32 analysts sharing 10 million customers, the parallel time formula and its all-reduce, and k-means++ seeding."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Lloyd's round costs $NKD$; each worker can take a slice of the customers and send back only a few sums, and a smarter start (k-means++) saves rounds.

:::tip Before you start
- The objective, centroids and the two steps: [Parallel k-Means: Hubs, the Objective and Two Steps](/docs/bits/mlso-madhusudhanan/session-7/kmeans-objective).
- All-reduce and communication share: [Data-parallel SGD](/docs/bits/mlso-madhusudhanan/session-6/data-parallel-sgd).
- Reading time: about 40 minutes, plus 3 minutes to run the code. After this chapter you can:
  - write the parallel time of one round and say why the factor is 3;
  - show that per-worker sums and counts give the same new hubs;
  - explain what k-means++ changes and why it helps.
:::

:::note Source and status
- Class of Prof. Madhusudhanan B, 13 December 2026 (morning). No k-means deck was supplied; the chapter follows the recording.
- Two code blocks were run with Python 3.9.6 and numpy 1.26.4. The speed $F = 10$ GFLOP/s and the 0.2 ms reduce time are assumptions for illustration.
- There was no quiz. The class said equations would not be given in the exam, and that the time complexity must be remembered.
:::

## In 30 seconds

- Lloyd's cost is $N$ points times $K$ hubs times $D$ features, every round.
- Everyday example: 32 analysts each get a slice of 10 million customer records, find the nearest hub for each, and send back only per-hub totals.
- Analogy: counting votes in 32 booths, then adding 32 small sheets.
- Result: compute divides by the number of analysts; the small combine step does not.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Work, span, communication | The three things that decide parallel speed | Compute, longest chain, data moved |
| $F$ | Speed of one worker, in operations per second | 10 GFLOP/s |
| $T_{\mathrm{reduce}}$ | Time to combine the partial results | 0.2 ms (assumed) |
| Seeding | Choosing the first hub positions | Random or k-means++ |
| Elbow method | Pick $K$ where the error stops falling fast | Plot $J$ against $K$ |

## The Methods Side by Side

- Elkan's logic: say I have a centroid here, and I am associated with it. Someone more than 5 km from the hub can be assumed not to belong to it.
- The moment I say that, I need not do that computation. At the end of the day it is all about computation.
- Take Instamart: if your location is far, there is no need to compute every time how far you are. I can have a cut-off and say: beyond this I will not even do the computation.
- K-means computes the distance for every point, every time. Elkan says: that customer is far away, do not even bother.
- Mini-batch: instead of looking at 10 million customers, examine only a small number. That is the mini-batch.
- Hartigan-Wong: instead of reassigning everyone simultaneously, look at one data point at a time. Move the data point if the transfer reduces the total clustering error after adjusting both affected centroids. It will be covered in detail.

### A comparison

- Take $N = 10^{7}$, $K = 8$ centroids, 16 features, and $P = 1000$ workers.
- Lloyd's might have the highest computation, in billions. $3NKD = 3 \times 10^{7} \times 8 \times 16 = 3.84 \times 10^{9}$.
- Elkan can eliminate unnecessary distance terms, which might save, say, 30 or 40 percent of the computation.
- Mini-batch: select a very small mini-batch. Instead of 1 crore, or 10 million records, select only 100,000 records. The computation comes down, but that can be an accuracy challenge.
- Hartigan-Wong approximates.
- This is the big picture. Each is covered in detail, starting with Lloyd's.

## Lloyd's Algorithm

- Lloyd's algorithm was learnt in the machine learning class or an introduction course. It has to be covered fast.
- The major disadvantage is the computation.
  - Select initial centroids, randomly.
  - Assign every point to its nearest centre.
  - Calculate the new centroid positions.
  - See whether the centroids have stabilised. This can be seen with the elbow method.
- Every iteration needs $N \times K$ distance calculations, so the complexity is order $NK$; adding the features $D$, it is $O(NKD)$.
- If the centroids stabilise, with no movement, stop automatically.
- So the cost per iteration is $O(NKD)$.

## Parallelising Lloyd

- How can this be parallelised? It depends on three components: work, span and communication.
- Say there are 32 analysts. Why 32? Because it is a multiple of two.
- Take the task of identifying the nearest delivery hub for 10 million customers, the classic example of what Swiggy or Instamart do.
- Each analyst receives a portion of the customer records and performs the calculations independently.
- Finally they all combine to identify the new hub locations.
- With 10 million customers, 32 analysts hold 312,500 customers each.

$$T_{\mathrm{par}} \approx \frac{3\,N\,K\,D}{P\,F} + T_{\mathrm{reduce}}$$

- In words: $N$ records, $K$ clusters, $D$ features and $P$ parallel workers; $F$ is the computing speed of each worker. $T_{\mathrm{reduce}}$ is the time to combine the partial results.
- The speed of each worker is in the formula because the GPUs might be heterogeneous.
- Why the 3? There are three operations per feature: a subtraction, a multiplication and an addition. That is all the nearest-distance work.
- The parallel results are combined with an all-reduce. It also ensures a data point is not put in more than one cluster.
- Each worker computes its sums per hub, and the totals give the new centroids.
- This reduces the load, with a good amount of savings in moving the data. Ultimately, moving the data is the communication bottleneck.

<Infographic
  src="/img/bits-mlso-m/s7-parallel-lloyd-reduce.png"
  alt='A banner for 10 million customers and 8 hubs, five analyst boxes each with 312,500 customers and a grey box standing for 32 analysts, arrows down to a green all-reduce bar of 24 numbers per worker.'
  caption="Where to look: 1. every analyst gets the same eight hub positions. 2. each works on its own slice. 3. the green bar adds the small per-hub sums."
/>

### Worked example, step by step

1. $N = 10^{7}$, $K = 8$ and $D = 16$ features.
2. Work per round: $3NKD = 3 \times 10^{7} \times 8 \times 16 = 3.84 \times 10^{9}$ operations.
3. With $F = 10$ GFLOP/s (assumed) and $P = 1000$, the compute is $3.84 \times 10^{9}/(1000 \times 10^{10}) = 0.384$ ms.
4. Add the reduce. With 8 hubs and 16 features each worker sends $8 \times 17 = 136$ numbers: tiny.

```python
import numpy as np

rng = np.random.default_rng(0)
centres = np.array([[2, 2], [8, 2], [5, 8], [12, 8]])
x = np.vstack([c + rng.normal(0, 1.0, (250, 2)) for c in centres])
k, d = 4, 2
cent = x[rng.choice(len(x), k, replace=False)].copy()

labels = np.linalg.norm(x[:, None] - cent[None], axis=2).argmin(1)
serial = np.array([x[labels == j].mean(0) for j in range(k)])

p = 4
chunks = np.array_split(np.arange(len(x)), p)
sums = np.zeros((p, k, d))
counts = np.zeros((p, k))
for w, idx in enumerate(chunks):
    lab = np.linalg.norm(x[idx][:, None] - cent[None], axis=2).argmin(1)
    for j in range(k):
        sums[w, j] = x[idx][lab == j].sum(0)
        counts[w, j] = (lab == j).sum()
total_sums, total_counts = sums.sum(0), counts.sum(0)
parallel = total_sums / total_counts[:, None]
print(f"{p} workers, each sends K x (D + 1) = {k * (d + 1)} numbers: {k * d} coordinate sums and {k} counts")
print("new hubs from the all-reduce equal the serial hubs:", bool(np.allclose(parallel, serial)))
print("points counted once each:", int(total_counts.sum()), "of", len(x))

n, kk, dd = 10_000_000, 8, 16
work = 3 * n * kk * dd
print(f"\nN = 10^7, K = 8, D = 16: 3NKD = {work:.2e} floating point operations per round")
f = 1e10
for workers in (1, 32, 1000):
    print(f"  P = {workers:>4}, F = 10 GFLOP/s each: compute {work / (workers * f) * 1000:8.3f} ms (plus the reduce)")
```

Output:

```text
4 workers, each sends K x (D + 1) = 12 numbers: 8 coordinate sums and 4 counts
new hubs from the all-reduce equal the serial hubs: True
points counted once each: 1000 of 1000

N = 10^7, K = 8, D = 16: 3NKD = 3.84e+09 floating point operations per round
  P =    1, F = 10 GFLOP/s each: compute  384.000 ms (plus the reduce)
  P =   32, F = 10 GFLOP/s each: compute   12.000 ms (plus the reduce)
  P = 1000, F = 10 GFLOP/s each: compute    0.384 ms (plus the reduce)
```

**Reading the output.**

- Four workers, each sending 12 numbers (8 coordinate sums and 4 counts), give the same new hubs as the serial computation. Every point is counted exactly once.
- $3NKD = 3.84 \times 10^{9}$ operations: 384 ms on one worker, 12 ms on 32 and 0.384 ms on 1,000, before the reduce.
- A wrong total of points, say 1,001 of 1,000, would mean a point had fallen into two workers' slices.

**Line by line.**

- Each worker returns sums and counts, never the points. Dividing the total sums by the total counts at the end gives the average.

<Infographic
  src="/img/bits-mlso-m/s7-parallel-lloyd-time.png"
  alt='A log-log plot of time per round against workers: the compute line falls with slope minus one while the line with a fixed 0.2 millisecond reduce flattens at the red dashed floor.'
  caption="Where to look: 1. the blue line falls as 1 over P. 2. beyond a few thousand workers the orange line flattens. 3. the red dashed line is the reduce that does not shrink."
/>

## Seeding

- Lloyd's algorithm depends on the initial random centroids selected, so that also becomes important.
- One loop run is shown for random seeding: pick random seeds and go from there. It has been learnt multiple times in the course.
- K-means++ tries to solve the starting-centroid problem by spreading the seeds out. The probability of picking a point is proportional to its squared distance from the nearest centroid already selected.

$$P(x_i) = \frac{D(x_i)^{2}}{\sum_{l} D(x_l)^{2}}, \qquad \mathbb{E}[J] \le 8\,(\ln K + 2)\,J_{\mathrm{opt}}$$

- In words: $D(x_i)$ is the distance of point $i$ from its nearest already chosen centroid. The numerator is the squared distance of one point and the denominator is the sum of the squared distances of all points. Distant points receive greater preference.
- $J_{\mathrm{opt}}$ is the global optimal clustering error and $\mathbb{E}[J]$ is the expected error from the initialisation. The guarantee is that the start is within $8(\ln K + 2)$ times the optimum.
- This is the standard seeding method.

:::note Correction
- The recording reads the factor as "log log K + 2". The k-means++ guarantee is $8(\ln K + 2)$.
:::

<Infographic
  src="/img/bits-mlso-m/s7-seeding-comparison.png"
  alt='Two scatter plots of six clouds of points with six red star seeds: on the left a bad random choice that puts two stars in one cloud and misses another, on the right k-means++ seeds one in each cloud.'
  caption="Where to look: 1. left, two seeds share a cloud and one cloud has none. 2. right, one seed per cloud. 3. the titles give the starting error."
/>

```python
import math

import numpy as np


def lloyd(x, cent, rounds=100):
    for it in range(rounds):
        lab = np.linalg.norm(x[:, None] - cent[None], axis=2).argmin(1)
        new = np.array([x[lab == j].mean(0) if (lab == j).any() else cent[j] for j in range(len(cent))])
        if np.allclose(new, cent):
            break
        cent = new
    return cent, it + 1


def inertia(x, cent):
    return float((np.linalg.norm(x[:, None] - cent[None], axis=2).min(1) ** 2).sum())


def seed_random(x, k, rng):
    return x[rng.choice(len(x), k, replace=False)].copy()


def seed_pp(x, k, rng):
    cent = [x[rng.integers(len(x))]]
    for _ in range(k - 1):
        d2 = (np.linalg.norm(x[:, None] - np.array(cent)[None], axis=2).min(1)) ** 2
        cent.append(x[rng.choice(len(x), p=d2 / d2.sum())])
    return np.array(cent)


rng = np.random.default_rng(0)
centres = np.array([[2, 2], [8, 2], [5, 8], [12, 8], [3, 13], [10, 13]], float)
x = np.vstack([c + rng.normal(0, 0.9, (80, 2)) for c in centres])
k = 6
print(f"{len(x)} points, K = {k}; 8 (ln K + 2) = {8 * (math.log(k) + 2):.1f} is the k-means++ guarantee factor")
for name, seed in [("random seeding", seed_random), ("k-means++ seeding", seed_pp)]:
    start, final, rounds = [], [], []
    for s in range(40):
        c0 = seed(x, k, np.random.default_rng(100 + s))
        start.append(inertia(x, c0))
        c, r = lloyd(x, c0)
        final.append(inertia(x, c))
        rounds.append(r)
    print(f"{name:>18}: inertia at the start {np.mean(start):8.0f}, after Lloyd mean {np.mean(final):7.1f}, worst {np.max(final):7.1f}, best {np.min(final):7.1f}, rounds {np.mean(rounds):4.1f}")
```

Output:

```text
480 points, K = 6; 8 (ln K + 2) = 30.3 is the k-means++ guarantee factor
    random seeding: inertia at the start     5886, after Lloyd mean  1348.1, worst  2089.5, best   730.4, rounds  8.0
 k-means++ seeding: inertia at the start     2409, after Lloyd mean   980.0, worst  2070.5, best   730.4, rounds  4.6
```

**Reading the output.**

- Random seeding starts with an inertia of 5,886 on average. K-means++ starts with 2,409.
- After Lloyd's loop the mean inertia is 1,348.1 for random seeds and 980.0 for k-means++, and it needs fewer rounds: 4.6 against 8.0.
- Both methods can still end badly (the worst is about 2,070 to 2,090), and both reach the best value of 730.4 sometimes. Seeding improves the odds, it does not guarantee the optimum.
- The guarantee factor for $K = 6$ is $8(\ln 6 + 2) = 30.3$: a loose bound, far from what was seen.

**Line by line.**

- `rng.choice(len(x), p=d2 / d2.sum())` draws the next seed with probability proportional to the squared distance to the nearest seed so far.

## Questions About Parallelising and the Exam

- Is the improvement in computation coming from distributing Lloyd's algorithm to many workers? Yes. Lloyd's is the normal algorithm; the computation is improved by distributing it.
- You are master's students: remembering everything is not expected, but you should understand how to read it. If you can explain it in theory, you will get the marks.
- The equations will not be provided in the question paper. But have the basic Euclidean distance and the like. You cannot say you do not remember it.
- K-means++ in particular will not be asked in anything complex. But remember the time complexity, order of $NKD$: you cannot say you do not know that.
- Parallel seeding additionally reduces synchronisation overhead: ordinary k-means++ picks its $K$ seeds one after another, and the parallel variant picks many candidates per round. The recording's figure for the number of rounds is garbled and was not checked.

## Common mistakes

- **Dropping the 3.** The distance has three operations per feature: subtract, multiply, add.
- **Expecting speedup to grow with $P$ forever.** The reduce does not shrink, so it sets the floor.
- **Sending points instead of sums.** Workers send $K(D + 1)$ numbers, not their data.
- **Believing k-means++ always finds the optimum.** It improves the start. The output can still be bad.

## Practice questions

:::note Added for this site
- The class had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> What is the cost of one Lloyd iteration?</summary>

- $O(NKD)$: $N$ points, $K$ clusters, $D$ features.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> $N = 10^{7}$, $K = 8$, $D = 16$. How many operations does $3NKD$ give?</summary>

- $3 \times 10^{7} \times 8 \times 16 = 3.84 \times 10^{9}$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Why is the factor 3 in $3NKD/(PF)$?</summary>

- Each feature needs a subtraction, a multiplication and an addition for the squared distance.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Compute the time on $P = 1000$ workers at $F = 10$ GFLOP/s.</summary>

- $3.84 \times 10^{9}/(1000 \times 10^{10}) = 3.84 \times 10^{-4}$ s, 0.384 ms, plus the reduce.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> What does each worker send back, and what is combined?</summary>

- For each hub, the sum of each feature and the count of points: $K(D + 1)$ numbers. The all-reduce adds them and divides to get the new centroids.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Explain the k-means++ rule and why it helps.</summary>

- The next seed is picked with probability proportional to its squared distance from the nearest seed so far. Distant points are preferred, so every cloud tends to get a seed and fewer rounds are needed.

</details>

## Go deeper

- The scikit-learn `KMeans` documentation (version 1.6.1) describes `init="k-means++"`.

## Check yourself

- I can write the parallel time of a Lloyd round and explain each term.
- I can show that sums and counts give the same hubs as the serial method.
- I can explain k-means++ and its guarantee.

## Where to go next

- Next: [Elkan, Mini-Batch and Hartigan-Wong](/docs/bits/mlso-madhusudhanan/session-7/elkan-minibatch-hartigan).
- Related: [Parallel k-means objective](/docs/bits/mlso-madhusudhanan/session-7/kmeans-objective).
