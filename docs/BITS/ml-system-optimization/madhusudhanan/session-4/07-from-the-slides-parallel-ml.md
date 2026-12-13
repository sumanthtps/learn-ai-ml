---
id: bits-mlsom-s4-slides-parallel-ml
title: "From the Slides: Parallel kNN, k-Means, Decision Trees, SVM, Gradient Descent and CNN"
sidebar_label: "7 · From an earlier deck: kNN to CNN"
sidebar_position: 7
slug: /bits/mlso-madhusudhanan/session-4/slides-kmeans-svm-gd-cnn
description: "Slide-only notes on parallel kNN, k-means, decision tree criteria and cost, random forest, SVM kernels, gradient descent and SGD, and CNN convolution, with the cost formulas, hand examples and a comparison table of how well each algorithm parallelises."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Each algorithm splits into an independent part that parallelises almost perfectly (distances, kernel entries, per-sample gradients, output pixels) and a combining step (top-k merge, centroid sum, gradient sum) that limits the speedup.

:::note Source and status
- Class of Prof. Madhusudhanan B, 29 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Deck file `29-11-2026.pptx` (Praveenkumar Gopagoni), slides 4 to 64. **This chapter is from an earlier deck file, not the deck taught in this class.** The class of 29 November 2026 followed `MLSO_Session_5_new.pptx` (Parallel Trees and Forests). Parallel kNN is now taught in [Session 5](/docs/bits/mlso-madhusudhanan/session-5/parallel-knn); SVM and gradient descent are the topic of the next deck. The recording reached the random forest bootstrap; k-means, SVM, gradient descent, SGD and CNN were announced but not taught, and the kNN and tree-criterion slides were not read out. The random forest slides (34 to 37) sit in [the previous chapter](/docs/bits/mlso-madhusudhanan/session-4/random-forest-at-scale).
- Many slide formulas are embedded images. They are retyped here in KaTeX. Some embedded chart images came out blank on extraction; their content is written out in the bullets.
- Code run with Python 3.12.4 and numpy 2.5.5, seeded. The worked numbers in the code (the six-point k-means set, the gradient communication figures) are chosen for the site and marked as such.
- Time estimates (10 GFLOP/s per core, 67 TFLOPS GPU) are the deck's assumed or ideal figures, not measurements.
- **Quiz:** the recording contained no quiz, poll or end-of-class question list, and the deck has none. The practice questions below are written for the site.
:::

:::note Now taught in class
- Support vector machines, gradient descent and stochastic gradient descent are taught from the class recordings in [Session 6](/docs/bits/mlso-madhusudhanan/session-6/before-you-start) and [Session 7](/docs/bits/mlso-madhusudhanan/session-7/before-you-start), which also cover parallel k-means. Prefer those chapters; this page keeps the earlier deck's version.
:::

:::tip Before you start
- Reading time: about 50 minutes, plus 5 minutes to run the code.
- You should know the work, span and Brent bound from [the first chapter](/docs/bits/mlso-madhusudhanan/session-4/work-span-brent), and Gini impurity from [the second](/docs/bits/mlso-madhusudhanan/session-4/split-search-and-growth).
- After this chapter you can:
  - give the sequential cost and the parallel strategy of kNN, k-means, a tree, SVM, gradient descent and a CNN layer;
  - compute the entropy and information gain of a split;
  - read the comparison table of parallel suitability.
:::

## In 30 seconds

- Each algorithm here repeats a small calculation many times on different data. That repetition is what you can share among workers.
- Everyday example: marking 1000 exam scripts. Ten markers each take 100. The totalling of marks at the end cannot be shared.
- Analogy: an orchestra. The players (distances, kernel entries, pixels) play at once; the conductor (merge, sum) keeps time.
- The plan: for each algorithm, find the independent part, then the combining step.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Lazy learning | No model is built; work happens at prediction | kNN |
| WCSS | Within-cluster sum of squares, the k-means objective | 10.667 |
| Entropy | $-\sum p \log_2 p$, impurity of a node | 1.0 for 50:50 |
| Information gain | Entropy before minus weighted entropy after a split | 0.4591 |
| Kernel matrix | $n \times n$ table of pairwise similarities | $10^{10}$ entries |
| Learning rate $\eta$ | Step size of gradient descent | 0.05 |
| Mini-batch | A small random subset used for one update | 64 of 1024 |
| Convolution | A kernel slid over an image, a sliding dot product | 3 by 3 |

## The plan of the deck

- Module M2 is distributed machine learning, with five algorithm families:
  1. k-means: fundamentals, clustering process, complexity, assignment parallelism, centroid-update parallelism, parallel reduction, distributed k-means.
  2. Decision trees and random forests: fundamentals, construction, splitting criteria, complexity, forest fundamentals, ensembles, parallel training, parallel prediction, performance analysis.
  3. SVM: fundamentals, hyperplane optimisation, kernel computation, complexity, parallel kernel computation, parallel training, scalable training, data-level and task-level parallelism.
  4. Gradient descent and SGD: gradient-based optimisation, loss, gradient computation, parameter update, complexity, parallel gradient computation, aggregation, performance analysis, stochastic gradient descent, distributed training, communication model.
  5. CNN: architecture, convolution, feature extraction, layers, complexity, parallelism, memory bandwidth, intra-layer, data and model parallelism.
- Before them, kNN is the first parallel algorithm of the module.

## Parallel k-nearest neighbours

:::note Now taught in class
- Parallel kNN was taught in the class of 6 December 2026. The full chapter is [Parallel kNN](/docs/bits/mlso-madhusudhanan/session-5/parallel-knn); this section keeps the slide-only summary.
:::

- Parts of this module were also taught in the other set: [Parallel kNN](/docs/bits/ml-system-optimization/session-4/parallel-knn).
- kNN is a supervised, non-parametric, instance-based, lazy learning algorithm for classification and regression.
- The idea: similar data points tend to have similar outputs.
- kNN builds no explicit model. It stores the training data and does most of its work when a new point must be predicted.
- Classification: majority voting among the nearest neighbours. Regression: the mean of the $k$ values.

<Infographic src="/img/bits-mlso-m/s4-knn-scatter-k6.png" alt='Scatter of 30 training points in two classes, blue and red, with a star for the query point and K equal to 6' caption="The query star takes the class of the majority of its 6 nearest points." />

- Steps: (1) compute the distance to all training samples, (2) sort, (3) select the $k$ smallest.
- Prediction is "repeated for every query"; training is cheap.

$$d(x, x_i) = \sum_{j=1}^{d} (x_j - x_{ij})^2$$

- $x \in \mathbb{R}^d$: the test sample.
- $x_i$: the $i$-th training sample; $x_{ij}$: its $j$-th feature.
- $d(x, x_i)$: squared Euclidean distance, which ranks the same as Euclidean distance and needs no square root.
- In words: add up the squared differences feature by feature.

$$\hat y = \frac{1}{k}\sum_{i \in N_k(x)} y_i$$

- $N_k(x)$: the $k$ nearest neighbours of $x$. $y_i$: their target values.
- In words: for regression, average the neighbours' values.

### Cost

- With full sorting: $O(nd + n\log n)$.
- With partial selection (heap or quickselect): $O(nd)$.
- Training costs $O(1)$: the data is only stored.
- Distance calculation: $O(n \times d)$. Full sorting: $O(n \log n)$.
- kNN has negligible training cost and expensive prediction, especially for large $n$ and high dimension.
- With $n = 10^6$ and $d = 100$: $10^8$ distance terms per prediction, about $2 \times 10^8$ FLOPs at 2 FLOPs per term.
- At an assumed 10 GFLOP/s per core: 20 ms per query. $10^4$ queries take 200 s on one core, about 12.5 s on 16 cores ideally.
- This must be repeated for every test sample and is impractical for real-time systems, so parallel or approximate methods become necessary.

### Parallel strategy

- Each distance $d(x, x_i)$ depends only on the test sample and one training sample, so kNN is embarrassingly parallel.
- Data-level parallelism: if $P$ processors each take $n/P$ training samples,

$$T_{\text{parallel}} \approx \frac{n\,d}{P}$$

- In words: each processor computes distances for $n/P$ samples, so the time divides by $P$.
- Selecting the top $k$ can become a bottleneck. Each processor keeps a local top-$k$, and the lists are merged in a tree of $\log_2 P$ rounds.
- Only $P \times k$ candidates move, never all $n$ distances.
- Example: $n = 10^6$, $k = 10$, $P = 16$: each processor selects from 62 500 distances; the merge handles 160 candidates in 4 rounds.
- A picture of the idea: 20 distances on 4 cores take 5 steps against 20 sequentially. With two merge rounds costing about one step each (assumed), the time is $5 + 2 = 7$ steps, a speedup of 2.86 and not 4: the merge does not divide by $P$ (Amdahl's law).

### Hardware choice and matrix multiplication

| Component | Best hardware | Reason |
| --- | --- | --- |
| Distance computation | GPU | Massive independent arithmetic |
| Small datasets | Multi-core CPU | Lower overhead |
| Data beyond one device | Cluster | Distributes the training data |

- Small data stays on the CPU: copying data to a GPU or over a network has a fixed cost (the $\alpha$ term and the PCIe transfer). For small $n$ the distance work is too small to repay it.
- Expanding the squared distance:

$$\|x - x_i\|^2 = \|x\|^2 + \|x_i\|^2 - 2\, x \cdot x_i$$

- The norms are computed once per vector.
- The dot products for a batch of queries against all $n$ samples form one matrix multiplication: queries ($Q \times d$) times training ($d \times n$) gives dot products ($Q \times n$).
- kNN becomes GEMM, the operation GPUs and TPUs are built for. GPU libraries such as FAISS use this for billion-scale search (Johnson, Douze and Jegou, 2021, cited in the deck, not re-opened).
- Example: $Q = 1000$, $n = 10^6$, $d = 100$: $2Qnd = 2 \times 10^{11}$ FLOPs as one GEMM, about 3 ms at 67 TFLOPS (H100 FP32, ideal) against about 20 s on one CPU core at 10 GFLOP/s.
- A single GPU suffices while the data fits its memory. For very large $n$, approximate search often beats exhaustive search.

```python
import math
import numpy as np

n, d, k, P = 10**6, 100, 10, 16
terms = n * d
flops = 2 * terms
per_query = flops / 10e9
print("distance terms per prediction:", terms)
print("FLOPs at 2 per term:", flops, " time per query at 10 GFLOP/s: %.0f ms" % (per_query * 1e3))
print("10^4 queries: %.0f s on one core, %.1f s on 16 cores (ideal)" % (1e4 * per_query, 1e4 * per_query / 16))
print("per processor:", n // P, "distances; merge handles", P * k, "candidates in", int(math.log2(P)), "rounds")
print("20 distances on 4 cores: sequential 20 steps, parallel 5; with 2 merge rounds: 5 + 2 = 7 steps, speedup %.2f (not 4)" % (20 / 7))
Q = 1000
gemm = 2 * Q * n * d
print("1000 queries as one GEMM: %.0e FLOPs, %.1f ms at 67 TFLOPS, %.0f s on one core at 10 GFLOP/s" % (gemm, gemm / 67e12 * 1e3, gemm / 10e9))
rng = np.random.default_rng(0)
X = rng.normal(size=(2000, 20))
q = rng.normal(size=(5, 20))
direct = ((q[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
expanded = (q**2).sum(1)[:, None] + (X**2).sum(1)[None, :] - 2 * q @ X.T
print("direct and matrix-multiplication distances agree to", float(np.abs(direct - expanded).max()))
print("same 3 nearest:", bool((np.argsort(direct, 1)[:, :3] == np.argsort(expanded, 1)[:, :3]).all()))
```

**Reading the output**

- $10^8$ distance terms, $2 \times 10^8$ FLOPs and 20 ms per query: the deck's numbers. 200 s for $10^4$ queries on one core, 12.5 s on 16.
- 62 500 distances per processor, 160 candidates, 4 rounds.
- The speedup with two merge rounds is $20/7 = 2.86$.
- The GEMM example: $2 \times 10^{11}$ FLOPs, 3.0 ms at 67 TFLOPS and 20 s on one core.
- The expanded formula and the direct distances agree to $4 \times 10^{-14}$, and the three nearest neighbours are the same.
- Failure case: for tiny $n$ the 3 ms is dwarfed by the cost of copying to the GPU.

**Line by line**

- `(q**2).sum(1)[:, None] + (X**2).sum(1)[None, :] - 2 * q @ X.T` is the GEMM form for all query-sample pairs at once.

## k-means clustering

- k-means is an unsupervised clustering algorithm. It partitions $n$ points into $k$ clusters by minimising the within-cluster sum of squares (WCSS):

$$J = \sum_{i=1}^{n}\ \min_{k}\ \|x_i - \mu_k\|^2$$

- $x_i$: data point $i$.
- $\mu_k$: centroid (centre) of cluster $k$.
- $\|x_i - \mu_k\|^2$: squared Euclidean distance.
- In words: every point pays the squared distance to its nearest centroid, and the total is minimised.

<Infographic src="/img/bits-mlso-m/s4-kmeans-assign-update.png" alt='Left panel: three groups of points with k equals 3 random initial centroids; right panel: an empty plot of WCSS over iterations' caption="Starting state of the k-means animation: three groups of points, and a WCSS curve that will fall over the iterations." />

### The two steps

1. Assignment step: assign each point $x_i$ to the nearest centroid $\mu_k$ by squared Euclidean distance.
2. Update step: recompute each centroid as the mean of its points.

$$\mu_k = \frac{1}{|C_k|}\sum_{x_i \in C_k} x_i$$

- $C_k$: the set of points assigned to cluster $k$. $|C_k|$: how many points it holds.
- In words: move each centroid to the average position of its points.
- Repeat until the centroids stop changing and the clusters converge.
- WCSS measures how close points are to their centroids and decreases as the clustering improves.
- Key idea: assign points, update centroids, reduce WCSS, converge.

### Cost

- Assignment: $O(nkd)$. For each of $n$ points, compute the distance to each of $k$ centroids, each costing $O(d)$.
- Update: $O(nd)$. Sum all points of each cluster and average.
- Overall: $O(nkd \times \text{iterations})$. The run time depends on the number of iterations.

### Parallel strategy

- Step 1, assignment (data parallelism). The distances $\|x_i - \mu_k\|^2$ for all $i$ and $k$ are independent, so they run in parallel over cores or GPU threads.
- Step 2, centroid update (parallel reduction):
  1. split the cluster's points among threads;
  2. each thread computes a local sum;
  3. combine the partial sums;
  4. divide by $|C_k|$.
- Recomputing centroids is efficiently parallel with reduction operations on multi-core CPUs and GPUs.
- Why it helps:
  - challenges: large datasets ($n \gg 10^5$) make sequential work slow, and high dimension ($d \gg 10$) makes each distance expensive;
  - assignment uses data-level parallelism, update uses reduction-level parallelism;
  - in a cluster, data batches are spread over nodes and local centroid updates are combined globally.

```python
import numpy as np

X = np.array([[1.0, 1.0], [1.5, 2.0], [3.0, 4.0], [5.0, 7.0], [3.5, 5.0], [4.5, 5.0]])
mu = np.array([[1.0, 1.0], [5.0, 7.0]])
for it in range(3):
    d2 = ((X[:, None, :] - mu[None, :, :]) ** 2).sum(axis=2)
    label = d2.argmin(axis=1)
    wcss = float(d2.min(axis=1).sum())
    print("iteration", it, "labels", label.tolist(), "WCSS %.3f" % wcss)
    mu = np.array([X[label == c].mean(axis=0) for c in range(2)])
    print("  new centroids", mu.round(3).tolist())

rng = np.random.default_rng(2)
pts = rng.normal(size=(10**5, 2))
lab = rng.integers(0, 3, 10**5)
serial = np.array([pts[lab == c].mean(axis=0) for c in range(3)])
parts = np.array_split(np.arange(10**5), 8)
sums = sum(np.array([pts[i][lab[i] == c].sum(axis=0) for c in range(3)]) for i in parts)
counts = sum(np.array([(lab[i] == c).sum() for c in range(3)]) for i in parts)
print("8 threads, partial sums combined, equal to serial means:", bool(np.allclose(sums / counts[:, None], serial)))
n, k, d = 10**6, 10, 100
print("assignment n*k*d =", n * k * d, " update n*d =", n * d, " ratio", n * k * d // (n * d))
```

**Reading the output**

- Six points and two starting centroids converge in one pass: labels `[0, 0, 0, 1, 1, 1]`, WCSS falls from 24.750 to 10.667 and stays there.
- New centroids: (1.833, 2.333) and (4.333, 5.667).
- Summing partial sums over 8 threads and dividing by the counts gives the same centroids as the serial mean.
- With $n = 10^6$, $k = 10$, $d = 100$: assignment $10^9$, update $10^8$, a ratio of 10.
- Failure case: a poor start can leave a cluster empty. Divide by zero is then possible; real code guards for it.

**Line by line**

- `d2.argmin(axis=1)` is the assignment step. `X[label == c].mean(axis=0)` is the update.
- `np.array_split` plays the part of the thread partition. `sums / counts[:, None]` is the final divide.

## Decision trees: criteria and cost

- A decision tree is a supervised learning algorithm for classification and regression.
- It recursively partitions the data into subsets by feature values, aiming to maximise class purity at each split.
- At each node choose the feature that gives the best separation.
- How it works: start with the whole data set at the root, select the best feature, create child nodes by the split condition, repeat until a stopping criterion is met.

### Entropy and information gain

$$H(S) = -\sum_{i=1}^{c} p_i \log_2 p_i$$

- $S$: a data set with $c$ classes. $p_i$: probability of class $i$ in $S$.
- $H(S) = 0$ means a pure node. Maximum entropy means a uniform distribution.
- In words: entropy measures impurity.

$$IG(S, A) = H(S) - \sum_{v \in \text{Values}(A)} \frac{|S_v|}{|S|}\, H(S_v)$$

- $S_v$: the subset where feature $A$ takes value $v$. $|S_v|/|S|$: its weight.
- $H(S_v)$: entropy after the split.
- In words: information gain is the drop in entropy after splitting, and the feature with the largest gain is chosen.

### Cost

- At each node: evaluate all $d$ features, examine possible split points for each, compute impurity (entropy or Gini) for each split.
- Per node: $O(nd)$, where $n$ is the number of samples at that node.
- Whole tree of depth $h$: about $O(ndh)$, since each level evaluates $d$ features over the available $n$ samples.
- Balanced tree, $h \approx \log n$: $O(nd\log n)$.
- Skewed tree, worst case $h \approx n$: $O(n^2 d)$, since unbalanced splits repeatedly process nearly the whole data set.

```python
import numpy as np

def entropy(counts):
    p = np.array(counts, dtype=float)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log2(p)).sum()) + 0.0

print("pure node H:", entropy([4, 0]), " balanced node H:", entropy([3, 3]))
parent = entropy([3, 3])
left, right = entropy([2, 0]), entropy([1, 3])
gain = parent - 2 / 6 * left - 4 / 6 * right
print("split after Rs 20K: H(left) = %.4f, H(right) = %.4f, information gain = %.4f" % (left, right, gain))
left, right = entropy([2, 1]), entropy([1, 2])
print("split after Rs 25K: information gain = %.4f" % (parent - 0.5 * left - 0.5 * right))
n, d = 10**6, 100
h = int(np.ceil(np.log2(n)))
print("balanced: n d h =", n * d * h, "with h =", h)
print("skewed worst case: n d h = %.1e with h = n" % (n * d * n))
```

**Reading the output**

- A pure node has entropy 0 and a balanced node 1.0.
- On the six labelled transactions: the cut at Rs 20K has $H(\text{left}) = 0$, $H(\text{right}) = 0.8113$ and information gain 0.4591; the cut at Rs 25K gives 0.0817.
- The ranking agrees with the Gini ranking from the earlier chapter: 20K is better than 25K.
- $ndh = 2 \times 10^9$ for $n = 10^6$, $d = 100$, $h = 20$. In the skewed worst case the same data costs $10^{14}$.

**Line by line**

- `p[p > 0]` drops zero probabilities, because $0 \log 0$ is taken as 0.
- `+ 0.0` turns a negative zero into 0.0.

## SVM

- A support vector machine is a supervised algorithm for classification and regression.
- Goal: find the hyperplane that separates the two classes with the maximum margin while allowing some misclassification $\xi_i$.

$$\min_{w,b}\ \frac12\|w\|^2 + C\sum_{i=1}^{n}\xi_i \qquad\text{subject to}\qquad y_i(w\cdot x_i + b) \ge 1 - \xi_i,\ \ \xi_i \ge 0$$

- $w$: weight vector (normal to the hyperplane). $b$: bias.
- $\xi_i$: slack variables allowing margin violations.
- $C$: regularisation parameter (penalty for misclassification).
- $x_i, y_i$: training samples and labels.
- In words: make the margin wide, but pay a penalty $C$ for every point on the wrong side.
- Kernel matrix: $K(x_i, x_j)$ for all pairs. Size $n \times n$, time $O(n^2)$.
- It dominates the cost for large data, and parallelising across kernel entries cuts the time.
- Why parallelism is needed: datasets of $n \sim 10^5$ to $10^6$ make an $n \times n$ matrix huge in memory and computation; sequential work is slow and memory-hungry.
- Parallel kernel computation: the values $K(x_i, x_j)$ are independent. Compute blocks of the matrix in parallel over cores or GPUs, so the time drops from $O(n^2)$ to about $O(n^2/P)$ on $P$ processors.
- Training: methods such as SMO (sequential minimal optimisation) update support vectors iteratively. Parts of the work, gradient updates and kernel blocks, can run at the same time. Mini-batch or distributed SVMs allow more parallelism.
- Benefits: faster kernel evaluation, efficient gradient updates, scalable training on clusters or GPU farms.
- Summary: SVM training benefits from data-level parallelism (kernel computation) and task-level parallelism (optimisation steps).

| Component | Complexity | Parallelisation potential |
| --- | --- | --- |
| Kernel matrix computation | $O(n^2)$ | High (compute independent blocks) |
| Training (SMO/QP) | Depends on iterations | Partial (gradient and kernel computations) |

```python
for n in [10**4, 10**5, 10**6]:
    entries = n * n
    print("n = %-8d kernel entries %.0e, memory %.4g GB at 8 bytes" % (n, entries, entries * 8 / 1e9))
n, P = 10**5, 16
print("n^2 / P with P = 16: %.3g entries per processor" % (n * n / P))
import numpy as np
rng = np.random.default_rng(4)
X = rng.normal(size=(600, 5))
gamma = 0.5
sq = (X**2).sum(1)
full = np.exp(-gamma * (sq[:, None] + sq[None, :] - 2 * X @ X.T))
blocks = np.array_split(np.arange(600), 3)
assembled = np.block([[np.exp(-gamma * (sq[bi][:, None] + sq[bj][None, :] - 2 * X[bi] @ X[bj].T)) for bj in blocks] for bi in blocks])
print("kernel computed in 3 x 3 independent blocks equals the full matrix:", bool(np.allclose(full, assembled)))
```

**Reading the output**

- Kernel entries: $10^8$ at $n = 10^4$ (0.8 GB), $10^{10}$ at $10^5$ (80 GB), $10^{12}$ at $10^6$ (8000 GB), at 8 bytes per entry (an assumption).
- With 16 processors and $n = 10^5$ each handles $6.25 \times 10^8$ entries.
- A 600-sample kernel computed in $3 \times 3$ independent blocks equals the full matrix.
- Failure case: parallelising the kernel does not remove the memory wall. The full matrix at $n = 10^6$ is 8000 GB.

**Line by line**

- `np.block` assembles the independent blocks into the full matrix.
- `sq[bi][:, None] + sq[bj][None, :] - 2 * X[bi] @ X[bj].T` is the same expansion trick as in kNN.

## Gradient descent and SGD

- Gradient descent trains almost all modern models: the aim is to minimise a loss by adjusting the parameters in the direction that reduces error.

$$J(\theta) = \frac1n\sum_{i=1}^{n} L\big(f(x_i,\theta),\, y_i\big) \qquad\qquad \theta^{*} = \arg\min_{\theta} J(\theta)$$

- $\theta$: model parameters (weights). $n$: number of training samples.
- $x_i$: input. $y_i$: true label. $f(x_i, \theta)$: model prediction.
- $L$: loss function. $J(\theta)$: the average training error (cost).
- In words: find the parameters with the smallest average error.
- The gradient $\nabla J(\theta)$ points in the direction of steepest increase, so move the opposite way:

$$\theta_{t+1} = \theta_t - \eta\,\nabla J(\theta_t)$$

- $\eta$ (eta): learning rate. $t$: iteration number. The update repeats until convergence.
- In words: take a step downhill of size $\eta$ times the slope.
- Almost all modern models are trained with gradient descent or its variants (SGD, Adam, RMSProp). Deep learning is built on it, with millions or billions of parameters.
- Why computation is huge:
  - large data sets ($N$ samples): the gradient is computed over massive data;
  - a high-dimensional parameter space ($d$ parameters): each update needs partial derivatives for all of them;
  - deep networks: forward and backward propagation, with cost growing with depth and width.
- The gradient of the loss:

$$\nabla J(\theta) = \frac1n\sum_{i=1}^{n}\nabla L_i$$

- It needs, for each sample, a forward pass (the prediction) and a backward pass ($\nabla L_i$), then a sum over all sample gradients.
- Cost is high when $n$ is in millions and $\theta$ in millions of parameters: total cost is proportional to $n \times$ model size.

### Parallel gradient computation

- In batch gradient descent the per-sample gradients $\nabla L_1, \dots, \nabla L_n$ are independent.
- Strategy: distribute the data set over processors or GPUs.
- Example: batch size $B = 1024$ on 4 processors, so each processes 256 samples.
- With $P$ processors the data is split into $D_1, \dots, D_P$ and

$$\nabla J(\theta) = \frac1n\sum_{p=1}^{P}\ \sum_{i \in D_p}\nabla L_i$$

- Each processor does a forward pass and a backward pass for its samples and forms a local gradient sum. A parallel reduction then sums the local gradients across processors.
- In words: each worker sums the gradients of its own samples, and the workers add their sums.
- Parallel time:

$$T_{\text{parallel}} = \frac{T_{\text{compute}}}{P} + T_{\text{communication}}$$

- Increasing $P$ reduces the compute time per processor.
- The communication time may dominate if too many processors are used. Optimal speedup balances computation against communication.

### Stochastic gradient descent

- Instead of the whole data set, use a mini-batch $B$:

$$\theta_{t+1} = \theta_t - \eta\,\frac{1}{|B|}\sum_{i \in B}\nabla L_i$$

- $B$: the mini-batch. $|B|$: its size. $\eta$: learning rate.
- In words: estimate the slope from a few samples and step on that.
- Advantages: less computation per iteration, faster and more frequent updates, works with large data sets.
- By using a small subset per update, SGD trades exact gradient accuracy for faster, more scalable training.

### Distributed training and the $\alpha$-$\beta$ model

$$T_{\text{total}} = T_{\text{compute}} + T_{\text{communication}} \qquad\qquad T_{\text{comm}} = \alpha + \beta m$$

- $\alpha$: latency, the fixed overhead per message.
- $\beta$: transfer time per byte.
- $m$: gradient size (the number of parameters, times the bytes each takes).
- Large models give large $m$, so communication dominates training time.
- Reducing communication, with gradient compression and all-reduce, is crucial for scalable distributed training.

```python
import numpy as np

rng = np.random.default_rng(6)
B, dim = 1024, 5
X = rng.normal(size=(B, dim))
true_w = np.array([1.0, -2.0, 0.5, 3.0, 0.0])
y = X @ true_w + 0.1 * rng.normal(size=B)
w = np.zeros(dim)
grad_full = (2 / B) * X.T @ (X @ w - y)
shards = np.array_split(np.arange(B), 4)
print("shard sizes:", [len(s) for s in shards])
local = [X[s].T @ (X[s] @ w - y[s]) * 2 for s in shards]
grad_parallel = sum(local) / B
print("full gradient equals the reduced local gradients:", bool(np.allclose(grad_full, grad_parallel)))
eta = 0.05
for step in range(200):
    idx = rng.choice(B, 64, replace=False)
    g = (2 / 64) * X[idx].T @ (X[idx] @ w - y[idx])
    w = w - eta * g
print("after 200 mini-batch steps of 64: weights", w.round(2).tolist(), " true", true_w.tolist())

t_compute, params = 10.0, 10**9
alpha, beta = 5e-6, 1 / 10e9
t_comm = alpha + beta * params * 4
print("communication per step: alpha + beta m = %.3f s" % t_comm)
for P in [1, 2, 4, 16, 64, 1024]:
    t = t_compute / P + (t_comm if P > 1 else 0)
    print("P=%-5d T=%.3f s speedup %.2f" % (P, t, t_compute / t))
```

**Reading the output**

- Four shards of 256 samples: the reduced local gradients equal the full-batch gradient.
- 200 mini-batch steps of 64 on a synthetic linear problem recover the weights (1.0, -1.99, 0.5, 3.0, 0.0) against the true (1.0, -2.0, 0.5, 3.0, 0.0).
- With an assumed $10^9$ parameters at 4 bytes, 10 s of compute per step and $\alpha = 5\,\mu$s, $\beta = 1/(10\ \text{GB/s})$: one message costs 0.400 s.
- Time per step: 10.000 s on 1 processor, 5.400 on 2, 2.900 on 4, 1.025 on 16, 0.556 on 64, 0.410 on 1024.
- Speedup: 1.85, 3.45, 9.76, 17.98 and 24.40, never above $10/0.4 = 25$.
- Failure case: more processors cannot beat the fixed communication cost. This is the Amdahl view applied to training.

**Line by line**

- `X[s].T @ (X[s] @ w - y[s]) * 2` is the local gradient sum of the squared error on one shard.
- `t_compute / P + (t_comm if P > 1 else 0)` applies the model $T_{\text{compute}}/P + T_{\text{comm}}$.

## Convolutional neural networks

- A CNN is a deep learning architecture for grid-structured data, especially images.
- An image is $X \in \mathbb{R}^{H \times W \times C}$: $H$ height, $W$ width, $C$ channels (3 for RGB).
- CNNs extract spatial features by convolution instead of fully connected layers.
- Instead of connecting every neuron to all pixels, a CNN uses:
  - local receptive fields: each neuron sees a small region, for example 3 by 3;
  - weight sharing: the same kernel slides across the image.

$$Y_{i,j} = \sum_{m=0}^{k-1}\sum_{n=0}^{k-1} X_{i+m,\,j+n}\cdot W_{m,n}$$

- $X$: input. $W$: kernel of size $k \times k$. $Y_{i,j}$: output feature at position $(i,j)$.
- In words: at every output position take a $k \times k$ patch, multiply each element by the kernel weight and add up. Convolution is a sliding dot product.
- The result is feature maps that detect edges, textures and patterns.

### Structure

- Convolution layers: apply learnable filters to extract features (edges, textures, patterns).
- Activation (ReLU): introduces non-linearity by turning negative values to zero.
- Pooling: reduces the spatial size of feature maps, cutting computation and controlling overfitting.
- Fully connected layers: combine the extracted features for the final classification or prediction.
- Multiple convolution layers give a hierarchy: early layers find edges, middle layers shapes, deep layers objects.

### Multi-channel convolution and cost

$$Y = \sum_{c=1}^{C} X_c * W_c$$

- $C$: number of input channels. $X_c$: channel $c$ of the input. $W_c$: its kernel. $*$: convolution.
- In words: each channel gives a partial output, and the channels are summed into the final feature map.
- One output pixel of one filter costs $C \times k^2$ operations. The whole feature map costs $H \times W \times C \times k^2$. For $F$ filters:

$$\text{Complexity} = O(H\,W\,C\,k^2\,F)$$

- $H, W$: spatial size. $C$: input channels. $k$: kernel size. $F$: number of filters.

### Why parallelism is required

- Cost: large models have millions to billions of parameters and billions of FLOPs, so sequential CPU execution is extremely slow.
- Independence: each output pixel $Y_{i,j}$ is independent of $Y_{p,q}$.
  - different pixels can be computed at once;
  - different filters can run in parallel;
  - different images in a batch can run in parallel.
- Training repeats forward pass, backward pass, gradient computation and parameter updates. For millions of images, training takes weeks or months without parallelism and hours or days with parallel hardware.
- Memory bandwidth: CNN operations involve large tensor multiplications and frequent memory access. GPUs give high memory bandwidth and thousands of threads, which matches the workload.
- Convolution is a structured matrix multiplication, which is highly parallelisable, optimised on GPUs and efficient on clusters. CNN efficiency grows with parallel compute resources.
- Intra-layer parallelism: thousands of GPU threads compute different output pixels at once, with no dependency between locations, which matches GPU architecture.

```python
import numpy as np

H = W = 224
C, k, F = 3, 3, 64
print("one output pixel of one filter: C k^2 =", C * k * k)
print("one layer H W C k^2 F =", H * W * C * k * k * F)
rng = np.random.default_rng(8)
X = rng.integers(0, 5, (5, 5)).astype(float)
K = rng.integers(-1, 2, (3, 3)).astype(float)
out = 5 - 3 + 1
Y = np.array([[sum(X[i + m, j + n] * K[m, n] for m in range(3) for n in range(3)) for j in range(out)] for i in range(out)])
cols = np.array([X[i:i + 3, j:j + 3].ravel() for i in range(out) for j in range(out)])
Y2 = (cols @ K.ravel()).reshape(out, out)
print("sliding dot product equals matrix-vector product:", bool((Y == Y2).all()))
print(Y.astype(int).tolist())
Xc = rng.integers(0, 5, (2, 5, 5)).astype(float)
Kc = rng.integers(-1, 2, (2, 3, 3)).astype(float)
parts = []
for c in range(2):
    colsc = np.array([Xc[c, i:i + 3, j:j + 3].ravel() for i in range(out) for j in range(out)])
    parts.append((colsc @ Kc[c].ravel()).reshape(out, out))
print("two channel outputs summed:", (parts[0] + parts[1]).astype(int).tolist())
```

**Reading the output**

- One output pixel of one filter: $C k^2 = 27$ operations. One layer of $224 \times 224 \times 3$ input, 3 by 3 kernels and 64 filters: $86\,704\,128$ multiply-adds.
- The sliding dot product equals the matrix-vector form, which is why convolution maps onto matrix multiplication.
- Two channel outputs summed give the multi-channel result `[[0, -1, -9], [-10, -4, -10], [-1, -7, -5]]`.
- Failure case: the index form assumes no padding, so the output is $(H-k+1) \times (W-k+1)$, here $3 \times 3$ from $5 \times 5$.

**Line by line**

- `cols` stacks every $3 \times 3$ patch as a row, so one matrix-vector product replaces the double loop.

## How well does each algorithm parallelise?

| Algorithm | Data parallelism | Task parallelism | Cluster-friendly | GPU-friendly |
| --- | --- | --- | --- | --- |
| CNN | Excellent | Moderate | Excellent | Excellent |
| GD / SGD | Excellent | Moderate | Excellent | Excellent |
| SVM | Moderate | Limited | Moderate | Limited |
| k-Means | Excellent | Limited | Good | Excellent |
| kNN | Excellent | Limited | Good | Excellent |
| Decision Trees | Moderate | Good | Good | Moderate |
| Random Forest | Excellent | Excellent | Excellent | Moderate |

## Common mistakes

- Mistake: calling kNN fast because training is $O(1)$.
  - Why it feels right: nothing is learned.
  - Do instead: count the prediction cost, $O(nd)$ per query.
- Mistake: expecting 4 times speedup from 4 cores in kNN.
  - Why it feels right: the distances are independent.
  - Do instead: add the merge rounds. The example gives 2.86.
- Mistake: stopping k-means after one pass.
  - Why it feels right: the labels no longer change.
  - Do instead: stop when the centroids stop changing; WCSS shows it.
- Mistake: adding processors to a gradient step without counting $m$.
  - Why it feels right: the per-sample gradients are independent.
  - Do instead: compare $T_{\text{compute}}/P$ with $\alpha + \beta m$.

## Practice questions

:::note Added for this site
- The recording had no quiz. These questions are written for the site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> What is the prediction cost of kNN with partial selection?</summary>

- $O(nd)$: one distance of $d$ terms to each of $n$ samples.
- Full sorting adds $O(n\log n)$.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which k-means step is a reduction?</summary>

- The centroid update: the sum of each cluster's points, formed by partial sums.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Compute the entropy of a node with 1 positive and 3 negatives.</summary>

- $p = 0.25$ and $0.75$.
- $H = -0.25\log_2 0.25 - 0.75\log_2 0.75 = 0.5 + 0.3113 = 0.8113$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> An SVM has $n = 2 \times 10^5$. How many kernel entries, and how many per processor on 20 processors?</summary>

- $n^2 = 4 \times 10^{10}$.
- Per processor: $2 \times 10^9$.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> With a compute time of 10 s per step and a communication time of 0.4 s, what is the best possible speedup?</summary>

- Even with unlimited processors the time stays at least 0.4 s.
- Speedup at most $10 / 0.4 = 25$.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> A CNN layer has input $56 \times 56 \times 64$, 3 by 3 kernels and 128 filters. Give the multiply-adds.</summary>

- $H W C k^2 F = 56 \times 56 \times 64 \times 9 \times 128$.
- $3136 \times 64 = 200\,704$; times 9 is $1\,806\,336$; times 128 is $231\,211\,008$.

</details>

## Go deeper

- Parallel kNN in the other set: [Parallel k-nearest neighbours](/docs/bits/ml-system-optimization/session-4/parallel-knn).
- The cost of messages: [Clusters](/docs/bits/ml-system-optimization/session-4/clusters).
- Matrix multiplication hardware: [TPU](/docs/bits/ml-system-optimization/session-4/tpu).

## Check yourself

- I can state the sequential cost of kNN, k-means, a tree, an SVM kernel, a gradient step and a CNN layer.
- I can name the independent part and the combining step of each.
- I can compute entropy and information gain for a split.

## Where to go next

- Back to the start of the session: [Work, span and Brent's theorem](/docs/bits/mlso-madhusudhanan/session-4/work-span-brent).
- Summary of the whole session: [Cheat sheet](/docs/bits/mlso-madhusudhanan/session-4/cheatsheet).
- Related: [Clusters](/docs/bits/ml-system-optimization/session-4/clusters).
