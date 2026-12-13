---
id: bits-mlsom-s7-kmeans-objective
title: "Parallel k-Means: Delivery Hubs, the Objective and Two Steps"
sidebar_label: "3 · k-means objective"
sidebar_position: 3
slug: /bits/mlso-madhusudhanan/session-7/kmeans-objective
description: "Clustering as placing delivery hubs for ten million customers, the notation of clusters and centroids, the inertia objective, why trying every split is hopeless, and the two-step method that Lloyd's algorithm repeats."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';
import MlsomKmeansLab from '@site/src/components/viz/MlsomKmeansLab';

**In one line.** K-means places $K$ centres so that every point is close to its own centre; trying every split is impossible, so it alternates two easy steps, assign and average, each of which can only lower the error.

:::tip Before you start
- Euclidean distance and the mean: [Before you start](/docs/bits/mlso-madhusudhanan/session-6/before-you-start) and [Parallel kNN](/docs/bits/mlso-madhusudhanan/session-5/parallel-knn).
- Work, span and reductions: [Data-parallel SGD](/docs/bits/mlso-madhusudhanan/session-6/data-parallel-sgd).
- Reading time: about 40 minutes, plus 2 minutes to run the code. After this chapter you can:
  - write the k-means objective and compute a centroid and a squared error by hand;
  - explain why exhaustive search is impossible and why the two-step method converges;
  - count the distance checks and the communication of one round.
:::

:::note Source and status
- Class of Prof. Madhusudhanan B, 13 December 2026 (morning). No deck for k-means was supplied with this class; this chapter follows the recording and was cross-checked by computation.
- Three code blocks were run with Python 3.9.6, numpy 1.26.4 and scikit-learn 1.6.1. The lab was type-checked and its numbers printed from the same code.
- The class worked a 10-point example whose coordinates are not in the recording (its inertia was 39.25). The 10-point example in this chapter is written for this site.
- There was no quiz.
:::

:::warning Deck not supplied
- The file named as the session 7 deck was a slide set from another course (middleware). It was not used. The k-means topics here come from the recording only.
:::

## In 30 seconds

- A retailer has 10 million customers and wants 8 delivery hubs. Where should the hubs go so that deliveries are fastest?
- Everyday example: the hubs of quick-delivery grocery apps, which serve only a few kilometres around.
- Analogy: each hub is a magnet; each customer goes to the nearest magnet; then each magnet slides to the middle of its customers.
- Result: repeat until nothing moves. Each repeat costs $N \times K$ distance checks.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Clustering | Grouping similar objects without a class label | Customers into hubs |
| Centroid $\mu_j$ | The average position of cluster $j$ | $(6, 5.5)$ |
| Membership | Which cluster a point belongs to | One hub per customer |
| Inertia $J$ | Total squared distance to the own centroid | Smaller is more compact |
| Lloyd's algorithm | Assign, average, repeat | The gold standard |
| $N, K, D$ | Points, clusters, features | $10^{7}$, 8, 2 |

## Today's Plan

- Today is about how to optimise k-means clustering for parallel processing.
- We will understand k-means again, with its variations: mini-batch, Hartigan-Wong, Elkan, and Lloyd. Lloyd's is the gold standard.
- Then parallel k-means, and which technique should be selected.
- Clustering is the process of grouping similar objects without knowing a class label.

## The Delivery-Hub Story

- A retailer has 10 million customers and wants 8 delivery hubs. Today that is the game: who can deliver faster.
- You want to buy an iPhone. You look at Flipkart and at Amazon. There is a 200 rupee difference on something worth 90,000 rupees.
- What do you do? You look at the delivery time. Amazon says next-day delivery, Flipkart says two days.
- You are more interested in getting it tomorrow. Even though we are so senior, we still behave like young kids when we want to buy.
- So there are 10 million customers and 8 hubs. Each customer is assigned to the nearest hub.
- What is the algorithm doing? It performs two simple operations repeatedly.
  - Every customer is assigned to the nearest centroid.
  - Then each centroid moves to the average position of the customers assigned to it.
- Picture a city with eight delivery hubs. That is how Instamart, Zepto and Swiggy all work. They are given an area. The distance is not going to be more than five or six kilometres, because delivery is 10 or 12 minutes.
- Initially it started with 10 minutes. Today deliveries are as slow as 30 minutes, and many times a hub says it has too many orders and does not want new ones.
- So the location of the hub becomes very important.

### The business numbers

1. With 10 million customers and 8 hubs, one round makes $N \times K = 10^{7} \times 8 = 8 \times 10^{7}$ distance checks.
2. With the coordinates of each customer (two numbers), the computational requirement is $N \times K \times D$: $10^{7} \times 8 \times 2 = 1.6 \times 10^{8}$ operations.
3. $K$ is the number of delivery hubs (8), $N$ the number of customers and $D$ the number of features.
4. Can we sample the customers instead? That is also OK.
5. But the communication requirement is $K \times (D + 1)$ numbers per worker, which cannot be avoided. With $K = 8$ and $D = 2$ coordinates that is $8 \times 3 = 24$ numbers.

### The four methods in one line each

- Elkan's algorithm says: skip customers who obviously stay put. A centroid moves with each iteration, but a customer who is 2 km to the north, south, east or west of the hub is not bothered. Can I identify and remove them?
- Mini-batch: use a sample, the same idea as stochastic gradient descent.
- Hartigan-Wong uses a slightly different algorithm. It says: this customer is here; put him in a different hub altogether and see whether the solution improves.
- Lloyd's is the standard method.

## Notation

- $X$ represents the complete data set and $N$ the number of data points.
- $x_i$ is an individual data point with $D$ features. If written out it looks like $x_{1A}, x_{1B}, x_{1C}, x_{2A}, \dots$
- Say there are 10 customers and two features: the data matrix is 10 rows and 2 columns.
- The data must be partitioned so that each data point goes to only one centroid.
- $S_j$ and $S_l$ are the sets of data points of clusters $j$ and $l$. Their intersection must be empty: one data point lies in only one cluster.
- Each cluster is managed by its centre.

$$\mu_j = \frac{1}{|S_j|} \sum_{i \in S_j} x_i$$

- In words: the centroid is the average of the points assigned to it.

### Worked example, step by step

1. Take two points $P_6 = (7, 5)$ and $P_8 = (5, 6)$ in one cluster.
2. First coordinate: $(7 + 5)/2 = 6$.
3. Second coordinate: $(5 + 6)/2 = 5.5$.
4. The centroid is $\mu = (6, 5.5)$.

### The distance

- Use the Euclidean distance $\lVert x_i - \mu_j \rVert$. The square symbol on the norm means the angle is not looked at, only the value.
- Written feature by feature:

$$\lVert x_i - \mu_j \rVert^{2} = \sum_{f=1}^{D} \big(x_{if} - \mu_{jf}\big)^{2}$$

- In words: $i$ identifies the data point, $j$ the cluster and $f$ a particular feature. $x_{if}$ is the feature value of the point and $\mu_{jf}$ the same feature of the centroid.
- Example: from $P_6 = (7, 5)$ to $\mu = (6, 5.5)$ the squared distance is $1^2 + 0.5^2 = 1.25$.

## The Objective

- The objective function $J$ is the total clustering error. It is also called inertia.

$$J = \sum_{j=1}^{K} \sum_{i \in S_j} \lVert x_i - \mu_j \rVert^{2}$$

- In words: the inner sum adds the squared distances of all points within a cluster. The outer sum adds the errors of all clusters.
- A smaller $J$ generally shows compact clusters.
- Computing the objective needs $N \times D$ feature-level calculations: $N$ is the number of rows and $D$ the number of columns.

:::warning Not reproduced
- The class applied this formula to a 10-point data set and got $J = 39.25$. The coordinates of those points are not in the recording, so that figure was not checked. The example below uses 10 points written for this site.
:::

```python
n, k, d = 10_000_000, 8, 2
print(f"distance checks per round: N x K = {n * k:,}")
print(f"feature-level work: N x K x D = {n * k * d:,}")
print(f"numbers every worker sends: K x (D + 1) = {k * (d + 1)}")

p6, p8 = (7, 5), (5, 6)
mu = tuple((a + b) / 2 for a, b in zip(p6, p8))
print("centroid of P6 = (7, 5) and P8 = (5, 6):", mu)
print("squared distance from P6 to it:", sum((a - m) ** 2 for a, m in zip(p6, mu)))

for points in (10, 100):
    print(f"N = {points:>3}: ways to split into two non-empty clusters = 2^(N-1) = {2 ** (points - 1):.3e}")

pts = [(1, 1), (2, 1), (1, 2), (2, 2), (7, 5), (5, 6), (6, 6), (6, 5), (7, 6), (5, 5)]
clusters = {"A": pts[:4], "B": pts[4:]}
total = 0.0
for name, c in clusters.items():
    cx = sum(p[0] for p in c) / len(c)
    cy = sum(p[1] for p in c) / len(c)
    j = sum((p[0] - cx) ** 2 + (p[1] - cy) ** 2 for p in c)
    print(f"cluster {name}: centroid ({cx}, {cy}), squared error {j}")
    total += j
print("inertia J =", total)
print("indicator matrix N x K entries:", n * k, "against one label per point:", n)
```

Output:

```text
distance checks per round: N x K = 80,000,000
feature-level work: N x K x D = 160,000,000
numbers every worker sends: K x (D + 1) = 24
centroid of P6 = (7, 5) and P8 = (5, 6): (6.0, 5.5)
squared distance from P6 to it: 1.25
N =  10: ways to split into two non-empty clusters = 2^(N-1) = 5.120e+02
N = 100: ways to split into two non-empty clusters = 2^(N-1) = 6.338e+29
cluster A: centroid (1.5, 1.5), squared error 2.0
cluster B: centroid (6.0, 5.5), squared error 5.5
inertia J = 7.5
indicator matrix N x K entries: 80000000 against one label per point: 10000000
```

**Reading the output.**

- $N \times K = 80{,}000{,}000$ distance checks, $1.6 \times 10^{8}$ feature-level operations and 24 numbers to communicate: the business numbers above.
- The centroid of $P_6$ and $P_8$ is $(6.0, 5.5)$, and the squared distance from $P_6$ is 1.25.
- For the 10 points written for this site, cluster A has squared error 2.0 and cluster B 5.5, so $J = 7.5$.
- Storing a $N \times K$ indicator matrix would take 80 million entries. One label per point takes 10 million.

**Line by line.**

- `sum(... for a, m in zip(p6, mu))` is the feature-level sum $\sum_f (x_{if} - \mu_{jf})^{2}$.

## Two Problems at Once

- We are trying to solve two problems simultaneously.
  - Which cluster each data point belongs to.
  - Where the centroid of each cluster should be located.
- Changing one can affect the other.
- The optimisation objective is to find the best membership $S$ and the best centroid positions $\mu$ together; the star marks the optimal solution and $\arg\min$ asks for the value that produces the minimum error.

$$(S^{*}, \mu^{*}) = \arg\min_{S,\,\mu} J(S, \mu)$$

- In words: pick the membership and the hub positions that make the total error as small as possible.
- To represent the membership use an indicator $r_{ij}$. It is like a switch with a value of 1 or 0: 1 when point $i$ belongs to cluster $j$, and 0 otherwise.
- This allows each data point to reside in exactly one cluster: $\sum_j r_{ij} = 1$.

### Why not try every split?

- The number of possible ways to divide $N$ points into two non-empty clusters is about $2^{N-1}$.
- With 10 data points: $2^{9} = 512$, about 500.
- With $N = 100$: $2^{99}$, roughly $10^{30}$ possible partitions. Absolutely crazy: you cannot even think of doing it.
- So it is an NP-hard problem. Perhaps it will be solved when quantum computing arrives.

<Infographic
  src="/img/bits-mlso-m/s7-partitions-growth.png"
  alt='A straight line on a log axis showing 2 to the N minus 1 ways to split N points: 512 ways for 10 points and about 6 times 10 to the 29 ways for 100 points.'
  caption="Where to look: 1. the log axis climbs 30 powers of ten. 2. 10 points have 512 splits. 3. 100 points have about 6 x 10^29."
/>

## The Two-Step Method

- Instead of solving it as an NP-hard problem, solve it in two steps.
  - Fix the centroids and update the membership.
  - Fix the membership and update the centroids.
- Keep doing this until the system becomes stable.
- So instead of storing the whole membership matrix of $N \times K$ zeros and ones, store just one cluster label per data point.
- With each step the error $J$ is lowest it can be for that step. K-means repeatedly assigns points to centroids and then calculates new centroids by averaging.

### Why the average is the best centroid

- Differentiate: start from $\sum_{i \in S_j} \lVert x_i - \mu_j \rVert^{2}$ and take the partial derivative with respect to $\mu_j$.

$$\frac{\partial J_j}{\partial \mu_j} = -2 \sum_{i \in S_j} (x_i - \mu_j) = 0 \quad\Longrightarrow\quad \mu_j = \frac{1}{|S_j|} \sum_{i \in S_j} x_i$$

- In words: set the slope of the cluster's error to zero and the solution is the average of its points. $J_j$ is the error of cluster $j$.
- So we can prove that the average is the best centroid.

<Infographic
  src="/img/bits-mlso-m/s7-mean-is-best.png"
  alt='A U-shaped curve of squared error against the position of a cluster centre, with a red dot at the bottom marking the average of the points.'
  caption="Where to look: 1. the blue curve is the error as the centre slides. 2. the red dot at the bottom is the average. 3. every other position is higher."
/>

### Why the system converges

- Assigning every point to its nearest centroid can only decrease the error (it cannot increase it).
- Moving the centroids to their cluster averages also decreases the error. It cannot increase it.
- So it becomes iterative steps, just iterating to take it forward.

<Infographic
  src="/img/bits-mlso-m/s7-two-step-error.png"
  alt='A falling zigzag of the total squared error over eight rounds, with orange points after each assignment and blue points after each hub move.'
  caption="Where to look: 1. orange points follow the assignment. 2. blue points follow the hub move, always lower. 3. the curve flattens at round 8."
/>

```python
import numpy as np
from sklearn.cluster import KMeans

rng = np.random.default_rng(0)
centres = np.array([[2, 2], [8, 2], [5, 8], [12, 8]])
x = np.vstack([c + rng.normal(0, 1.0, (60, 2)) for c in centres])
cent = x[rng.choice(len(x), 4, replace=False)].copy()
start = cent.copy()

previous = None
for it in range(1, 9):
    d = np.linalg.norm(x[:, None] - cent[None], axis=2)
    labels = d.argmin(1)
    j_assign = float((d[np.arange(len(x)), labels] ** 2).sum())
    cent = np.array([x[labels == j].mean(0) if (labels == j).any() else cent[j] for j in range(4)])
    j_update = float(((x - cent[labels]) ** 2).sum())
    flag = "" if previous is None or j_assign <= previous + 1e-9 else "  INCREASED"
    print(f"round {it}: error after assigning {j_assign:8.2f}, after moving hubs {j_update:8.2f}{flag}")
    previous = j_update

km = KMeans(n_clusters=4, init=start, n_init=1, algorithm="lloyd", max_iter=300, tol=0).fit(x)
print("scikit-learn inertia from the same start:", round(float(km.inertia_), 2), " ours:", round(previous, 2))
```

Output:

```text
round 1: error after assigning  2706.91, after moving hubs  1546.02
round 2: error after assigning  1468.47, after moving hubs  1421.56
round 3: error after assigning  1412.40, after moving hubs  1410.58
round 4: error after assigning  1408.83, after moving hubs  1407.45
round 5: error after assigning  1407.13, after moving hubs  1406.93
round 6: error after assigning  1406.76, after moving hubs  1406.42
round 7: error after assigning  1406.20, after moving hubs  1406.13
round 8: error after assigning  1406.13, after moving hubs  1406.13
scikit-learn inertia from the same start: 1406.13  ours: 1406.13
```

**Reading the output.**

- In every round the error after assigning is no higher than the error after the previous hub move, and the hub move lowers it again. Nothing printed `INCREASED`.
- The total falls from 2,706.91 to 1,406.13 and then stops changing.
- scikit-learn's Lloyd gives the same final inertia, 1,406.13, from the same start.

**Line by line.**

- `d.argmin(1)` is the assignment step: for each point, the nearest hub.
- `x[labels == j].mean(0)` is the update step: the average of the points of hub $j$.

```python
import numpy as np

rng = np.random.default_rng(2)
pts = rng.normal(0, 2, (30, 2)) + [5, 3]
mean = pts.mean(0)


def j(c):
    return float(((pts - c) ** 2).sum())


print("error at the mean:", round(j(mean), 3))
worse = 0
for _ in range(1000):
    c = mean + rng.normal(0, 0.5, 2)
    worse += j(c) > j(mean)
print("random moves of the centre that made it worse:", worse, "of 1000")
grad = -2 * (pts - mean).sum(0)
print("derivative of the error at the mean:", grad.round(10))
```

Output:

```text
error at the mean: 237.076
random moves of the centre that made it worse: 1000 of 1000
derivative of the error at the mean: [0. 0.]
```

**Reading the output.**

- At the average the cluster's error is 237.076. All 1,000 random moves of the centre made it worse.
- The derivative at the average is zero in both coordinates, as the algebra says.

**Line by line.**

- `-2 * (pts - mean).sum(0)` is $\partial J / \partial \mu$ evaluated at $\mu$ = the mean. The points' deviations from their own mean add up to zero.

## Lloyd's Algorithm and Its Cost

- Lloyd's algorithm is the gold standard. It is implemented in scikit-learn.
- The computation work is $N K D$, where $N$ is the number of rows, $D$ the number of columns or features and $K$ the number of clusters.

<MlsomKmeansLab />

**What each control does.**

- Play, Step and Reset: run the 8 rounds of assign and average on 240 customers.
- hubs K: from 2 to 8 hubs.
- Elkan pruning: switch the skip rule on or off (off by default). It is covered in the next chapters; leave it off here.

**Try it yourself.**

1. Keep pruning off and $K = 8$ (the defaults). Every round computes $240 \times 8 = 1{,}920$ distances, and the inertia falls from 2,306.3 in round 1 to 867.1 in round 8.
2. Set $K = 4$. Every round computes 960 distances and the inertia ends at 1,957.0: fewer hubs, a larger error, and half the work.
3. Set $K = 2$. Each round computes 480 distances. The inertia is 5,917.7 and then 4,736.5, and from round 3 it stays at 4,736: the hubs have settled.

<Infographic
  src="/img/bits-mlso-m/s7-delivery-hubs-frames.png"
  alt='Three scatter plots of customers coloured by hub with hubs as white squares: at the start, after two rounds and after eight rounds, the hubs settling into the middles of the clouds.'
  caption="Where to look: 1. left, hubs placed at random. 2. middle, they drift towards the clouds. 3. right, each hub sits in the middle of its customers."
/>

## Common mistakes

- **Trying to compare all partitions.** $2^{N-1}$ is astronomically large. Use the two-step method.
- **Using the angle instead of the distance.** The square of the Euclidean norm measures size, not direction.
- **Storing an $N \times K$ membership matrix.** One label per point is enough.
- **Assuming the final answer is the global optimum.** Each step lowers the error, but the result depends on the starting hubs. That is why seeding matters, in the next chapter.

## Practice questions

:::note Added for this site
- The class had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Centroid of $(7, 5)$ and $(5, 6)$?</summary>

- $((7 + 5)/2,\ (5 + 6)/2) = (6, 5.5)$.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> $N = 10^{7}$, $K = 8$, $D = 2$. How many distance checks and operations per round?</summary>

- $NK = 8 \times 10^{7}$ distance checks. $NKD = 1.6 \times 10^{8}$ operations.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> How many numbers does each worker communicate per round for $K = 8$, $D = 2$?</summary>

- $K(D + 1) = 8 \times 3 = 24$: for each hub the sum of each coordinate and a count.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> How many ways are there to split 10 points into two non-empty clusters, and 100 points?</summary>

- About $2^{9} = 512$ and $2^{99} \approx 6 \times 10^{29}$.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Show that the best centre of a cluster is its average.</summary>

- Take $\partial/\partial \mu_j$ of $\sum \lVert x_i - \mu_j \rVert^{2}$, which gives $-2\sum(x_i - \mu_j)$.
- Set it to zero: $\mu_j$ is the mean of the points.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Why can the error never increase from one round to the next?</summary>

- Assigning each point to its nearest centroid cannot increase the error, and moving each centroid to its cluster's average cannot increase it either. The error is bounded below by 0, so it settles.

</details>

## Go deeper

- The scikit-learn `KMeans` documentation (version 1.6.1, used here) describes the `lloyd` and `elkan` options.

## Check yourself

- I can write the objective and compute a centroid and a squared error by hand.
- I can explain why exhaustive search is impossible.
- I can explain why the two-step method converges.
- I can count the distance checks and the communication of one round.

## Where to go next

- Next: [Lloyd in Parallel, Seeding and the Faster Variants](/docs/bits/mlso-madhusudhanan/session-7/lloyd-parallel-seeding).
- Related: [Parallel kNN](/docs/bits/mlso-madhusudhanan/session-5/parallel-knn), the other distance-heavy algorithm.
