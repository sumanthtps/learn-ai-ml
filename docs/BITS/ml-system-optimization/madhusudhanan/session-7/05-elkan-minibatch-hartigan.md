---
id: bits-mlsom-s7-elkan-minibatch-hw
title: "Elkan, Mini-Batch and Hartigan-Wong"
sidebar_label: "5 · Elkan, mini-batch, Hartigan-Wong"
sidebar_position: 5
slug: /bits/mlso-madhusudhanan/session-7/elkan-minibatch-hartigan
description: "Skipping distances with the triangle inequality and bounds (exact, but memory-hungry), mini-batch k-means with its noise and communication trade-off, and Hartigan-Wong's move-one-point test that can beat Lloyd."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';
import MlsomKmeansLab from '@site/src/components/viz/MlsomKmeansLab';

**In one line.** Elkan skips distances it can prove are unnecessary and gives the same answer as Lloyd; mini-batch trades accuracy for far less work; Hartigan-Wong moves one point at a time when that lowers the error.

:::tip Before you start
- Lloyd's round and its cost: [Lloyd in Parallel, Seeding and the Faster Variants](/docs/bits/mlso-madhusudhanan/session-7/lloyd-parallel-seeding).
- The objective $J$: [Parallel k-Means: Hubs, the Objective and Two Steps](/docs/bits/mlso-madhusudhanan/session-7/kmeans-objective).
- Reading time: about 50 minutes, plus 3 minutes to run the code. After this chapter you can:
  - apply the triangle inequality, the safety radius and the bounds to skip distances;
  - explain the noise and communication trade-off of a mini-batch;
  - compute the Hartigan-Wong change $\Delta J$ for moving one point.
:::

:::note Source and status
- Class of Prof. Madhusudhanan B, 13 December 2026 (morning). No k-means deck was supplied; the chapter follows the recording. The Elkan code is a simplified version: the safety-radius test and the centroid-distance test, without per-point lower bounds.
- Three code blocks were run with Python 3.9.6 and numpy 1.26.4. The lab was type-checked and its counts printed from the same logic.
- The compute and communication times of the mini-batch example (0.05 ms and 0.15 ms) are the class's illustration values.
- There was no quiz.
:::

## In 30 seconds

- Elkan's idea: if the nearest hub is 3 km away and another is 10 km from it, the other is at least 7 km from you. Do not compute it.
- Everyday example: an interview process. 300 people apply for 5 posts, so a simple first test removes 250 before the careful interviews.
- Analogy: skip the far hubs, poll a few customers, or try moving one customer at a time.
- Result: Elkan gives exactly Lloyd's answer with fewer distances; mini-batch is cheaper but noisier; Hartigan-Wong can find a lower error than Lloyd.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Triangle inequality | A direct path is no longer than a detour | $d(x, c) \ge d(b, c) - d(x, b)$ |
| Upper bound $u_i$ | The distance to the own hub is at most this | 3 km |
| Lower bound $l_{ij}$ | The distance to another hub is at least this | 7 km |
| Safety radius $s(c)$ | Half the distance to the nearest other hub | 5 km |
| Mini-batch | A small random sample of customers per round | 1,000 customers |
| Hartigan-Wong | Move a point if that lowers the total error | $\Delta J < 0$ |

## Elkan: Skip the Far Hub

- Imagine 10 million customers and some delivery hubs. Your house is 3 km from the current delivery hub. Another hub is 10 km away from your hub.
- Do you really want to calculate the exact distance from your house to the other hub? Not required. Whether it is 10, 10.5 or 11 km, nobody is bothered.
- We already know it is at least 7 km more, and your own hub is only 3 km. Measuring as the crow flies, the other centroid is 10 km from your hub and your hub is 3 km from you: so it is at least 7 km from you.
- This is the principle of Elkan's algorithm. It looks at the triangle inequality.

<Infographic
  src="/img/bits-mlso-m/s7-elkan-triangle.png"
  alt='A line with hub B at the left and hub C at the right 10 km away, an orange house 3 km from B, a red arrow of at least 7 km from the house to C, and a green dashed circle of radius 5 km around B.'
  caption="Where to look: 1. the orange house is 3 km from B. 2. C is at least 10 minus 3 equals 7 km away. 3. the dashed circle is the 5 km safety radius."
/>

- Let $x$ be the data point, $b$ its currently assigned centre, and $c$ another centroid. $b$ and $c$ are both centroids.
- The distance between $x$ and $b$ is the ordinary Euclidean distance between two locations.
- In the example $d(b, c) = 10$ and $d(x, b) = 3$, so the distance from $x$ to $c$ is at least 7 km.

$$d(b, c) \ge 2\,d(x, b) \ \Longrightarrow\ d(x, c) \ge d(x, b)$$

- In words: if the other hub is at least twice as far from my hub as I am, it cannot be closer to me than my hub is. Check: $10 \ge 2 \times 3$.

### Upper and lower bounds

- So can there be an upper bound and a lower bound?
- The upper bound $u_i \ge \lVert x_i - \mu_{a(i)} \rVert$, where $\mu_{a(i)}$ is the current centroid: the distance to the own centroid is at most $u_i$.
- The lower bound $l_{ij} \le \lVert x_i - \mu_j \rVert$ for another centroid $j$.
- An upper bound of 3 means the actual distance cannot exceed 3. The hub is at most 3 km away. A lower bound of 7 means the actual distance cannot be less than 7.
- The exact distances are not needed to make the decision.
- The far hub is very far away, so why compute it?
- Elkan's algorithm saves computation by avoiding unnecessary distances. But it consumes additional memory to store the upper and lower bounds.
- The bounds use the actual distance. The squared Euclidean distance is not used, because subtracting is only valid for the plain distance.
- Elkan is a good bet if the data set is small or if there is a large amount of memory. With a large data set the bounds need a huge storage: $N \times K$ lower bounds.

### The interview analogy

- How does the cut-off test work? Say you take interviews. 300 people apply for a job, and there are only 5 positions.
- You hold a preliminary exam to eliminate people. Not done thoroughly: 300 people, 5 wanted. Eliminate 250 with a simple test, assuming at least 250 will fail it.
- The test is designed so that it meets your objectives.

### The safety radius

$$s(c) = \tfrac{1}{2}\,\min_{c' \ne c}\ d(c, c')$$

- In words: $c$ is a centroid and $c'$ another centroid; the safety radius is half the distance to the nearest other centroid.
- In the example my centroid is here, another centroid is 10 km away, and half of the minimum is $10/2 = 5$ km. So $s(c) = 5$ km.
- Any point strictly within this 5 km radius cannot be closer to another centroid. That is the logic.

### Global and local pruning

1. **Global test:** if $u_i \le s(c)$, all alternatives can be eliminated at once. Say the upper bound is 4 and the safety radius is 5: eliminate all alternative centroids immediately.
2. **Local test:** if $u_i \le l_{ij}$, that one alternative is out. If the current centroid is at most 6 km away and another is at least 8 km away, the alternative cannot be closer.
3. **Tighten the upper bound:** suppose the bound is 7 but the actual distance to the current centroid is only 4. Calculate the actual distance once and replace the upper bound with 4. A tighter bound lets more rows be eliminated.
- The global test asks whether all alternatives can be eliminated. The local test asks whether one particular alternative can be.

<Infographic
  src="/img/bits-mlso-m/s7-elkan-safety-circles.png"
  alt='Customers around eight hubs; points inside the dashed circle of each hub, with radius half the distance to the nearest other hub, are green and skipped; points outside are grey and must be checked.'
  caption="Where to look: 1. each dashed circle is a safety radius. 2. green points inside need no other distance. 3. only the grey points near the borders must be checked."
/>

### Bounds when the centroids move

- There is a problem: the centroid moves after every iteration. That is the basic foundation, since the centroids are initially random and keep moving.
- Recomputing all the bounds would defeat the purpose of the algorithm.
- Instead, adjust the existing bounds by the distance moved by each centroid. $\delta$ represents the distance moved by the centroid.

$$u_i \leftarrow u_i + \delta(\mu_{a(i)}), \qquad l_{ij} \leftarrow l_{ij} - \delta(\mu_j)$$

- In words: for the upper bound assume the worst case, that the own centroid moved further away. For the lower bound assume that the other centroid moved closer. It is simple arithmetic.

### Cost, and who wins

- The challenge is not the computation. The challenge is the memory.
- In 2010 a variant (Hamerly's) reduced the memory by keeping only two bounds per point instead of $K$ bounds, where $K$ is the number of clusters. The pruning may then be weaker.
- Elkan's cost is about $\varphi\,N K D$, where $\varphi$ is the fraction of distances that still must be calculated.
- In Lloyd's algorithm $\varphi = 1$, because everything is calculated. If Elkan eliminates 90% of the computation, $\varphi = 0.1$.
- That is almost a 90% saving. And the best part: Elkan's algorithm produces the same output as Lloyd's. It is not an approximation.
- It works well when the cluster centroids are far apart. If the data points overlap, it does little.

:::note Correction
- The recording calls the 2010 variant "Amberly's algorithm". It is Hamerly's algorithm.
:::

```python
import numpy as np

print("triangle inequality: house 3 km from hub B, hub C 10 km from B")
print("  lower bound to C: 10 - 3 =", 10 - 3, "km; the safety radius of B is 10 / 2 =", 10 / 2, "km")
print("  d(B, C) >= 2 d(x, B)?", 10 >= 2 * 3, "-> C cannot be closer, skip it")

rng = np.random.default_rng(0)
centres = np.array([[2, 2], [9, 2], [5, 8], [13, 8], [3, 14], [11, 14], [7, 20], [16, 18]], float)
x = np.vstack([c + rng.normal(0, 1.2, (150, 2)) for c in centres])
k = len(centres)
cent = x[rng.choice(len(x), k, replace=False)].copy()


def lloyd_assign(cent):
    return np.linalg.norm(x[:, None] - cent[None], axis=2).argmin(1), len(x) * k


def pruned_assign(cent, prev):
    between = np.linalg.norm(cent[:, None] - cent[None], axis=2)
    safety = np.array([np.min(np.delete(between[i], i)) / 2 for i in range(k)])
    labels = np.empty(len(x), int)
    evaluated = 0
    for i, p in enumerate(x):
        best_j = prev[i]
        best_d = np.linalg.norm(p - cent[best_j])
        evaluated += 1
        if best_d > safety[best_j]:
            for j in range(k):
                if j == best_j or between[best_j, j] >= 2 * best_d:
                    continue
                evaluated += 1
                d = np.linalg.norm(p - cent[j])
                if d < best_d:
                    best_j, best_d = j, d
        labels[i] = best_j
    return labels, evaluated


prev = lloyd_assign(cent)[0]
total_l = total_p = 0
for it in range(1, 7):
    cent = np.array([x[prev == j].mean(0) if (prev == j).any() else cent[j] for j in range(k)])
    lab_l, n_l = lloyd_assign(cent)
    lab_p, n_p = pruned_assign(cent, prev)
    total_l += n_l
    total_p += n_p
    print(f"round {it}: Lloyd {n_l:,} distances, pruned {n_p:,} ({n_p / n_l:.0%}), identical labels: {bool((lab_l == lab_p).all())}")
    prev = lab_l
print(f"total: Lloyd {total_l:,}, pruned {total_p:,}; fraction still computed phi = {total_p / total_l:.2f}")
```

Output:

```text
triangle inequality: house 3 km from hub B, hub C 10 km from B
  lower bound to C: 10 - 3 = 7 km; the safety radius of B is 10 / 2 = 5.0 km
  d(B, C) >= 2 d(x, B)? True -> C cannot be closer, skip it
round 1: Lloyd 9,600 distances, pruned 1,787 (19%), identical labels: True
round 2: Lloyd 9,600 distances, pruned 1,709 (18%), identical labels: True
round 3: Lloyd 9,600 distances, pruned 1,695 (18%), identical labels: True
round 4: Lloyd 9,600 distances, pruned 1,692 (18%), identical labels: True
round 5: Lloyd 9,600 distances, pruned 1,661 (17%), identical labels: True
round 6: Lloyd 9,600 distances, pruned 1,642 (17%), identical labels: True
total: Lloyd 57,600, pruned 10,186; fraction still computed phi = 0.18
```

**Reading the output.**

- 3, 10 and 7 km reproduce the story: $10 \ge 2 \times 3$, so the far hub is skipped. The safety radius is 5 km.
- In every round the pruned version makes the same labels as Lloyd: `identical labels: True`.
- Only 17% to 19% of the distances are still computed ($\varphi \approx 0.18$): 10,186 of 57,600 over six rounds. Well-separated clusters make pruning work.
- A pruned result that differed from Lloyd's would show a bug, because the tests are exact.

**Line by line.**

- `between[best_j, j] >= 2 * best_d` is the triangle test: the other hub is at least twice as far from my hub as I am.
- `best_d > safety[best_j]` is the global test written the other way round: if I am inside the safety radius no other distance is computed.

Check the same effect in the lab, with pruning switched on.

<MlsomKmeansLab />

**Try it yourself.**

1. Keep $K = 8$ and switch pruning on (it is off by default). Round 1 computes 1,004 of 1,920 distances, and by round 8 only 346. The total over 8 rounds is 4,054 against 15,360 without pruning.
2. Compare the inertia column in the table view with and without pruning: the values are identical, because the labels are identical.
3. Set $K = 2$. Pruning saves less, because two hubs offer only one alternative per point: 2,999 distances against 3,840 over 8 rounds.

## Mini-Batch k-Means

- Take the interview analogy again: instead of interviewing everyone, take a random set of people.
- Let $\mu_j$ be the existing centre, $n_j$ the number of new samples assigned to cluster $j$, $v_j$ the cumulative count, and $\bar{x}$ the average of the new points.

$$\mu_j \leftarrow (1 - \eta_j)\,\mu_j + \eta_j\,\bar{x}, \qquad \eta_j = \frac{n_j}{v_j}$$

- In words: this acts as a learning rate. The new points pull the centre a little, and the pull shrinks as the centre has seen more points. It adds the new average as a local update.
- The number of floating-point operations is significantly reduced. Lloyd needs $3.84 \times 10^{9}$; with a small mini-batch it needs far fewer.
- But the accuracy need not be very high.

:::note Correction
- The recording quotes about $10^{5}$ operations for the mini-batch. A mini-batch of 1,000 points gives $3 \times 1000 \times 8 \times 16 = 3.84 \times 10^{5}$.
:::

### Challenges

- The biggest challenge in mini-batch is noise if the right batch is not chosen. If the batch is extremely small it is going to be bad. You cannot take feedback from five people and take a decision.
- If you try to parallelise it there is one more challenge: the communication overhead.
- So both the statistical noise and the communication overhead have to be handled.

### Noise: the variance of a cluster mean

- Let $\bar{x}$ be the estimated cluster mean, $\sigma^{2}$ the variance of the points belonging to cluster $j$ and $n_j$ the number of sample points assigned to the cluster.

$$\mathrm{Var}(\bar{x}) = \frac{\sigma^{2}}{n_j}$$

- In words: the larger the sample, the smaller the variance of the estimated centre.
- Take $\sigma^{2} = 100$. With a sample size of 1 the variance is 100. With a sample of 10 it comes down to 10. With 100 it comes to 1.
- As the batch sample size increases, the variance decreases, and the centroid updates become more stable.

### Communication: when parallel pays

- The example is computed for 512 cores. With only 10,000 points, parallelising gives no benefit at all: the compute time is 0.05 ms but the communication overhead is 0.15 ms.
- What if the batch size increases? Then the advantage appears slowly.
- The communication remains fixed, but the utilisation is much better and the computation is much better.
- With a 10,000-point batch most of the time is spent communicating. This is a classic example where the communication bottleneck depends on the batch size, so it depends on many parameters.

<Infographic
  src="/img/bits-mlso-m/s7-minibatch-variance-comm.png"
  alt='Left: bars of variance 100, 10 and 1 for batch sizes 1, 10 and 100. Right: a log-log plot where compute time rises with points while the communication of 0.15 ms stays flat, crossing at 30,000 points.'
  caption="Where to look: 1. left, variance falls as one over the batch. 2. right, compute rises along the blue line. 3. the break-even is at 30,000 points."
/>

```python
import numpy as np

rng = np.random.default_rng(0)
centres = np.array([[2, 2], [9, 2], [5, 8], [13, 8], [3, 14], [11, 14], [7, 20], [16, 18]], float)
x = np.vstack([c + rng.normal(0, 1.2, (1250, 2)) for c in centres])
k = len(centres)


def inertia(c):
    return float((np.linalg.norm(x[:, None] - c[None], axis=2).min(1) ** 2).sum())


def seed_pp(r):
    c = [x[r.integers(len(x))]]
    for _ in range(k - 1):
        d2 = np.linalg.norm(x[:, None] - np.array(c)[None], axis=2).min(1) ** 2
        c.append(x[r.choice(len(x), p=d2 / d2.sum())])
    return np.array(c)


def lloyd(start, rounds=30):
    c = start.copy()
    for _ in range(rounds):
        lab = np.linalg.norm(x[:, None] - c[None], axis=2).argmin(1)
        c = np.array([x[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
    return c


def minibatch(start, batch, rounds=60):
    c, v, r = start.copy(), np.zeros(k), np.random.default_rng(1)
    for _ in range(rounds):
        pts = x[r.integers(0, len(x), batch)]
        lab = np.linalg.norm(pts[:, None] - c[None], axis=2).argmin(1)
        for j in range(k):
            mine = pts[lab == j]
            if len(mine):
                v[j] += len(mine)
                eta = len(mine) / v[j]
                c[j] = (1 - eta) * c[j] + eta * mine.mean(0)
    return c


starts = [seed_pp(np.random.default_rng(s)) for s in range(10)]
rows = {"Lloyd, 30 rounds on all 10,000 points": [inertia(lloyd(s)) for s in starts]}
for b in (50, 500, 2000):
    rows[f"mini-batch {b}, 60 rounds"] = [inertia(minibatch(s, b)) for s in starts]
print("inertia over 10 k-means++ starts")
for name, vals in rows.items():
    print(f"  {name:<40} mean {np.mean(vals):>8,.0f}  best {min(vals):>8,.0f}  worst {max(vals):>8,.0f}")
for b in (50, 500, 2000):
    print(f"distance checks, mini-batch {b}: {60 * b * k:>9,} against Lloyd's {30 * len(x) * k:,}")

n, kk, d = 10**7, 8, 16
print(f"\n3NKD = {3 * n * kk * d:.2e}; mini-batch of 1,000 points: {3 * 1000 * kk * d:.2e}; of 100,000: {3 * 100000 * kk * d:.2e}")
sigma2 = 100
print("variance of a cluster mean, sigma^2 = 100:", {m: sigma2 / m for m in (1, 10, 100)})
per_point = 0.05 / 10_000
print("compute at 10,000 points: 0.05 ms; communication fixed 0.15 ms; break-even at", round(0.15 / per_point), "points")
```

Output:

```text
inertia over 10 k-means++ starts
  Lloyd, 30 rounds on all 10,000 points    mean   32,672  best   28,245  worst   50,573
  mini-batch 50, 60 rounds                 mean   35,595  best   28,294  worst   53,860
  mini-batch 500, 60 rounds                mean   35,420  best   28,252  worst   53,599
  mini-batch 2000, 60 rounds               mean   34,856  best   28,246  worst   53,579
distance checks, mini-batch 50:    24,000 against Lloyd's 2,400,000
distance checks, mini-batch 500:   240,000 against Lloyd's 2,400,000
distance checks, mini-batch 2000:   960,000 against Lloyd's 2,400,000

3NKD = 3.84e+09; mini-batch of 1,000 points: 3.84e+05; of 100,000: 3.84e+07
variance of a cluster mean, sigma^2 = 100: {1: 100.0, 10: 10.0, 100: 1.0}
compute at 10,000 points: 0.05 ms; communication fixed 0.15 ms; break-even at 30000 points
```

**Reading the output.**

- Lloyd's 30 rounds make 2,400,000 distance checks. A mini-batch of 50 makes 24,000, a hundredth of that, and a batch of 2,000 makes 960,000.
- The price: over ten k-means++ starts the mean inertia is 32,672 for Lloyd and 34,856 to 35,595 for mini-batch, about 7% to 9% worse. All methods can reach the best value of about 28,245 from a good start, and all can end near 50,000 from a bad one.
- The surprise: a bigger batch barely helps here (35,420 for 500 against 35,595 for 50). The error floor comes from the starting hubs, not the sample size.
- The variance table gives 100, 10 and 1. With 0.05 ms of compute per 10,000 points against 0.15 ms of communication, parallel work breaks even at 30,000 points.

**Line by line.**

- `eta = len(mine) / v[j]` is the learning rate $n_j / v_j$: the first batch replaces the centre, later batches nudge it.

## Hartigan-Wong: Move One Point

- Lloyd's algorithm assigns every customer to the nearest delivery hub and then updates all the hub locations.
- Hartigan-Wong asks a simple question: what happens to the overall clustering error if we transfer one customer to another hub and immediately recalculate both hub locations?
- I just move the customer and then look at the result. How is that done? Find out the clustering error change.
- Let $x_i$ be the point considered for transfer, $A$ the original cluster and $B$ the destination cluster. $n_A$ and $n_B$ are the numbers of points in each, $\mu_A$ and $\mu_B$ the existing centroids, and $\Delta J$ the change in the total clustering error.

$$\Delta J = \frac{n_B}{n_B + 1}\,\lVert x_i - \mu_B \rVert^{2} - \frac{n_A}{n_A - 1}\,\lVert x_i - \mu_A \rVert^{2}$$

- In words: the first term is the extra error of adding the point to $B$, the second is the error saved by removing it from $A$. Move the point when $\Delta J < 0$.
- Lloyd's compares existing distances. Hartigan-Wong compares the change in the overall objective.
- The main advantage is local refinement, which is very good.
- The disadvantage is a lot of sequential dependencies: each move changes two centroids.
- Hartigan-Wong can produce a better clustering solution, sometimes better than Lloyd's itself.

### Worked example, step by step

1. Cluster $A$ holds the points 0 and 4. Cluster $B$ holds 5, 6, 7, 8 and 9.
2. $\mu_A = (0 + 4)/2 = 2$. For $B$: $5 + 6 = 11$, $11 + 7 = 18$, $18 + 8 = 26$, $26 + 9 = 35$, and $35/5 = 7$. So $\mu_B = 7$.
3. Consider the point at 4. Its distance from $A$'s centre is $|4 - 2| = 2$. Its distance from $B$'s centre is $|7 - 4| = 3$.
4. Lloyd's algorithm keeps the point in $A$, because it is closer to centroid $A$.
5. Hartigan-Wong asks the more interesting question: what happens to the overall error if the point moves and both centroids are recalculated?
6. $\Delta J = \frac{5}{6} \times 3^{2} - \frac{2}{1} \times 2^{2} = 7.5 - 8 = -0.5$.
7. The value is negative, which tells us that moving the point improves the overall solution.
8. One way of running it: use Lloyd's algorithm for convergence, then use Hartigan-Wong to fine-tune.

<Infographic
  src="/img/bits-mlso-m/s7-hartigan-wong-line.png"
  alt='A number line from 0 to 9 with blue points 0 and 4 in cluster A with mean 2, orange points 5 to 9 in cluster B with mean 7, and an arc moving point 4 to B; below, delta J equals 7.5 minus 8 equals minus 0.5.'
  caption="Where to look: 1. the blue triangle at 2 is A's mean. 2. the orange triangle at 7 is B's mean. 3. the arc moves point 4 and lowers the error by 0.5."
/>

```python
import numpy as np

a = np.array([0.0, 4.0])
b = np.array([5.0, 6.0, 7.0, 8.0, 9.0])
mu_a, mu_b = a.mean(), b.mean()
x = 4.0
print("mu_A =", mu_a, " mu_B =", mu_b)
print("distance of point 4 to A:", abs(x - mu_a), " to B:", abs(x - mu_b), "-> Lloyd keeps it in A")
delta = len(b) / (len(b) + 1) * (x - mu_b) ** 2 - len(a) / (len(a) - 1) * (x - mu_a) ** 2
print("Hartigan-Wong delta J = 5/6 * 9 - 2/1 * 4 =", round(delta, 3))


def j(*clusters):
    return sum(float(((c - c.mean()) ** 2).sum()) for c in clusters)


print("error before:", j(a, b), " after moving the point:", j(np.array([0.0]), np.append(b, x)))

rng = np.random.default_rng(8)
centres = [[0, 0], [3, 0], [1.5, 2.6], [4.5, 2.6], [3, 5.2]]
pts = np.vstack([rng.normal(c, 1.0, (40, 2)) for c in centres])
k = 5
cent = pts[rng.choice(len(pts), k, replace=False)].copy()
for _ in range(100):
    lab = np.linalg.norm(pts[:, None] - cent[None], axis=2).argmin(1)
    new = np.array([pts[lab == i].mean(0) if (lab == i).any() else cent[i] for i in range(k)])
    if np.allclose(new, cent):
        break
    cent = new


def inertia(lab):
    return sum(float(((pts[lab == i] - pts[lab == i].mean(0)) ** 2).sum()) for i in range(k) if (lab == i).any())


print(f"\nLloyd converged: inertia {inertia(lab):.2f}")
for sweep in range(1, 11):
    moved = 0
    for i in range(len(pts)):
        ai = lab[i]
        na = int((lab == ai).sum())
        if na <= 1:
            continue
        loss = na / (na - 1) * ((pts[i] - pts[lab == ai].mean(0)) ** 2).sum()
        best, target = 0.0, None
        for jx in range(k):
            if jx == ai:
                continue
            nb = int((lab == jx).sum())
            gain = nb / (nb + 1) * ((pts[i] - pts[lab == jx].mean(0)) ** 2).sum() - loss
            if gain < best - 1e-12:
                best, target = gain, jx
        if target is not None:
            lab[i] = target
            moved += 1
    print(f"Hartigan-Wong sweep {sweep}: {moved} points moved, inertia {inertia(lab):.2f}")
    if not moved:
        break
```

Output:

```text
mu_A = 2.0  mu_B = 7.0
distance of point 4 to A: 2.0  to B: 3.0 -> Lloyd keeps it in A
Hartigan-Wong delta J = 5/6 * 9 - 2/1 * 4 = -0.5
error before: 18.0  after moving the point: 17.5

Lloyd converged: inertia 350.54
Hartigan-Wong sweep 1: 6 points moved, inertia 348.62
Hartigan-Wong sweep 2: 10 points moved, inertia 341.51
Hartigan-Wong sweep 3: 1 points moved, inertia 341.41
Hartigan-Wong sweep 4: 4 points moved, inertia 340.73
Hartigan-Wong sweep 5: 2 points moved, inertia 340.30
Hartigan-Wong sweep 6: 0 points moved, inertia 340.30
```

**Reading the output.**

- The hand numbers are reproduced: $\mu_A = 2$, $\mu_B = 7$, distances 2 and 3, $\Delta J = -0.5$. Recomputing the error confirms it: 18.0 before and 17.5 after.
- On a data set of five overlapping clusters, Lloyd's converged inertia is 350.54. Hartigan-Wong sweeps move 6, 10, 1, 4 and 2 points and reach 340.30: about 3% lower.
- The gain is real but modest. On well-separated clusters, Lloyd's solution is usually already stable and no point moves.

**Line by line.**

- `na / (na - 1) * ...` is the saving from removing the point from its own cluster, and `nb / (nb + 1) * ...` is the cost of adding it to another.
- `gain < best - 1e-12` ignores differences that are only rounding.

### A question about the slide

- What is $J$ in the slide? $J$ is the initial global error being looked at. $\Delta J$ helps in the transfer, because it measures the change of the global error.

## Common mistakes

- **Thinking Elkan is an approximation.** It gives exactly Lloyd's labels. The saving is only in skipped distances.
- **Using squared distances in the bounds.** Subtracting bounds is valid only for plain distances.
- **Using a very small mini-batch.** Noise can dominate; five samples cannot represent a million customers.
- **Parallelising a tiny batch.** With 10,000 points the communication (0.15 ms) is three times the compute (0.05 ms).
- **Expecting Hartigan-Wong to help every data set.** It helps most with overlapping clusters.

## Practice questions

:::note Added for this site
- The class had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> A house is 3 km from its hub and another hub is 10 km from that hub. What is the least distance to the other hub?</summary>

- $10 - 3 = 7$ km.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is the safety radius of a hub whose nearest other hub is 10 km away?</summary>

- $10/2 = 5$ km.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> The upper bound is 4 and the safety radius is 5. What can be skipped?</summary>

- All alternative centroids, by the global test $u_i \le s(c)$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> If Elkan eliminates 90% of the distance terms, what is $\varphi$ and how does the output compare with Lloyd's?</summary>

- $\varphi = 0.1$. The output is identical to Lloyd's, because the pruning is exact.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> $A = \{0, 4\}$, $B = \{5, 6, 7, 8, 9\}$. Compute $\Delta J$ for moving the point 4 to $B$.</summary>

- $\mu_A = 2$, $\mu_B = 7$.
- $\Delta J = \frac{5}{6} \times 9 - \frac{2}{1} \times 4 = 7.5 - 8 = -0.5$, so the move improves the solution.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> When does parallelising a mini-batch not pay, and what is the break-even in the class example?</summary>

- When the communication overhead exceeds the compute. With 0.05 ms compute per 10,000 points and 0.15 ms of communication, the two are equal at 30,000 points.

</details>

## Go deeper

- The scikit-learn `KMeans` documentation (version 1.6.1) describes the `elkan` algorithm option. Hartigan-Wong is not part of scikit-learn.

## Check yourself

- I can apply the triangle inequality, the safety radius and the bounds.
- I can explain the noise and communication trade-off of a mini-batch.
- I can compute the Hartigan-Wong $\Delta J$ for one move.

## Where to go next

- Next: [Shared Memory, Standardisation and Parallel Assignment](/docs/bits/mlso-madhusudhanan/session-7/kmeans-shared-memory-standardise).
- Related: [Lloyd in parallel](/docs/bits/mlso-madhusudhanan/session-7/lloyd-parallel-seeding).
