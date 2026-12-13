---
id: bits-mlsom-s5-parallel-knn
title: "Parallel ML Algorithms: k-Nearest Neighbours (kNN)"
sidebar_label: "5 · Parallel ML Algorithms: kNN"
sidebar_position: 5
slug: /bits/mlso-madhusudhanan/session-5/parallel-knn
description: "Why k-nearest neighbours puts all its cost in prediction, how much one query costs, how to split the distances across workers (by samples or by features), how a tree merge of local top-k lists gives the exact answer, and why a GPU turns kNN into matrix multiplication."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';
import MlsomKnnShardLab from '@site/src/components/viz/MlsomKnnShardLab';

**In one line.** kNN learns nothing in training and does all its work at prediction, but every distance is independent, so the work splits perfectly across workers and only a small top-k merge has to be shared.

:::tip Before you start
- Data-level parallelism and the reduction tree: [Data-level parallelism](/docs/bits/mlso-madhusudhanan/session-2/data-level-parallelism).
- Communication cost and the alpha-beta model: [Scaling Clusters](/docs/bits/mlso-madhusudhanan/session-5/clusters-and-scaling).
- Reading time: about 35 minutes, plus 5 minutes to run the code. After this chapter you can:
  - predict with kNN by hand for classification and regression;
  - estimate the cost of one query and of a batch of queries;
  - split kNN across workers and merge local top-k lists into the exact global answer.
:::

:::note Source and status
- Class of Prof. Madhusudhanan B, 6 December 2026, with the deck `MLSO_Session_4.pptx`, slides 37 to 45.
- Five code blocks were run with Python 3.9.6, numpy 2.0.2 and scikit-learn 1.6.1. Every number is printed by a block or taken from the slides. Timing lines vary by machine and are quoted as ranges.
- The 10 GFLOP/s per core and 67 TFLOPS GPU rates are the slides' assumed figures, not measurements.
- The earlier slide-only notes on kNN are in [From the slides: parallel ML](/docs/bits/mlso-madhusudhanan/session-4/slides-kmeans-svm-gd-cnn); this chapter follows the taught version.
- There was no quiz. The practice questions are written for this site.
:::

## In 30 seconds

- kNN predicts by looking at the $k$ most similar stored examples and letting them vote (or averaging their values).
- Everyday example: to price a flat, find the five most similar flats sold nearby and average their prices.
- Analogy: a library with no catalogue. Every question means walking every shelf, but ten librarians can each walk one aisle and then compare their best finds.
- The walk splits perfectly. The comparison at the end is small, but it cannot be split away.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| kNN | Predict from the $k$ nearest stored samples | $k = 3$, two say B: predict B |
| Lazy learner | Stores data; does the work at prediction | No training step |
| Squared Euclidean distance | Sum of squared feature differences | $(3-2.5)^2 + (5-4)^2 = 1.25$ |
| Top-k | The $k$ smallest distances | 3 nearest of 6 |
| Embarrassingly parallel | Pieces need nothing from each other | Each distance alone |
| Horizontal split | Each worker gets some samples | 62,500 of $10^6$ each |
| Vertical split | Each worker gets some features | 25 of 100 features each |
| GEMM | General matrix multiply | 1000 queries times all samples |

## The big picture

```mermaid
flowchart LR
  Q["Query x"] --> W1["Worker 1<br/>n/P samples<br/>local top-k"]
  Q --> W2["Worker 2<br/>local top-k"]
  Q --> W3["Worker 3<br/>local top-k"]
  Q --> W4["Worker 4<br/>local top-k"]
  W1 --> M1["merge"]
  W2 --> M1
  W3 --> M2["merge"]
  W4 --> M2
  M1 --> G["global top-k<br/>vote or average"]
  M2 --> G
```

- Where to look: the same query goes to every worker; only $P \times k$ candidates travel to the merge, never all $n$ distances.

## Parallel ML Algorithms

- This starts the distributed ML part of the course with a classic algorithm: k-nearest neighbours.
- Can it be parallelised? How? What is the design paradigm? Think horizontally.
- The goal of kNN is classification (or regression): one answer per query. That final answer is not what you split.
- What you parallelise is the distance computation.
- With 1000 features, one distance is

$$\sqrt{(x_1 - y_1)^2 + (x_2 - y_2)^2 + \dots + (x_{1000} - y_{1000})^2}$$

- In words: subtract feature by feature, square, add all 1000 terms and take the square root.

### Could the k-value processing be split across systems instead?

- It is an interesting open question. The usual answer splits the distances, then merges candidates; splitting the selection of $k$ itself is the merge step described below.

## k-Nearest Neighbours (kNN)

<Infographic
  src="/img/bits-mlso-m/s5-knn-lazy-learning.png"
  alt="Lazy learning: training only stores n samples (cheap); prediction takes the query, computes the distance to all n, keeps the k nearest and votes or averages."
  caption="Where to look: 1. the green training box is cheap. 2. the four prediction steps carry all the cost. 3. that cost repeats for every query."
/>

- kNN is supervised, non-parametric, instance-based and lazy. The idea: similar data points tend to have similar outputs.
- It builds no explicit model. It stores the training data and does most of its work when a new point must be predicted.

## Distance and Prediction

$$d(\mathbf{x}, \mathbf{x}_i) = \sum_{j=1}^{d} (x_j - x_{ij})^2$$

- In words: the squared distance adds the squared difference of each feature. It ranks neighbours exactly as the true distance does, so the square root can be skipped.
- Prediction steps: compute distances to all training samples, sort them, select the $k$ smallest.
- Classification: majority vote. Regression: the mean of the $k$ values.

$$\hat{y} = \frac{1}{k} \sum_{i \in N_k(\mathbf{x})} y_i$$

- In words: the regression prediction is the average target of the $k$ nearest samples.

<Infographic
  src="/img/bits-mlso/s4-knn-classification-regression.png"
  alt="Two scatter plots: on the left two classes and a query decided by majority vote, on the right points coloured by target value and a query predicted by averaging neighbours."
  caption="Where to look: 1. left, the majority class among the nearest decides. 2. right, colour shows the target and the prediction is the neighbours' mean. 3. both start with every distance."
/>

### Worked example, step by step

Six training points: A at (1,1), (2,1), (1,3); B at (4,4), (5,3), (3,5). Query (2.5, 4.0), $k = 3$.

1. (3,5): $0.5^2 + 1^2 = 1.25$.
2. (4,4): $1.5^2 + 0^2 = 2.25$.
3. (1,3): $1.5^2 + 1^2 = 3.25$.
4. The other three: (5,3) gives 7.25, (2,1) gives 9.25, (1,1) gives 11.25.
5. The 3 nearest are B, B, A. The vote is 2 to 1: predict B.
6. With prices 32, 30 and 11 on those three points, regression predicts $(32 + 30 + 11)/3 = 24.33$.

```python
from collections import Counter

train = [((1, 1), "A"), ((2, 1), "A"), ((1, 3), "A"), ((4, 4), "B"), ((5, 3), "B"), ((3, 5), "B")]
query = (2.5, 4.0)
dists = []
for (x1, x2), label in train:
    d = (x1 - query[0]) ** 2 + (x2 - query[1]) ** 2
    dists.append((d, label, (x1, x2)))
    print(f"point {(x1, x2)} label {label}: squared distance {d}")
k = 3
nearest = sorted(dists)[:k]
print("3 nearest:", [(p, lab, d) for d, lab, p in nearest])
votes = Counter(lab for _, lab, _ in nearest)
print("vote:", dict(votes.most_common()), "->", votes.most_common(1)[0][0])
```

Output:

```text
point (1, 1) label A: squared distance 11.25
point (2, 1) label A: squared distance 9.25
point (1, 3) label A: squared distance 3.25
point (4, 4) label B: squared distance 2.25
point (5, 3) label B: squared distance 7.25
point (3, 5) label B: squared distance 1.25
3 nearest: [((3, 5), 'B', 1.25), ((4, 4), 'B', 2.25), ((1, 3), 'A', 3.25)]
vote: {'B': 2, 'A': 1} -> B
```

**Reading the output.**

- The six distances match the hand steps; the nearest three are 1.25, 2.25 and 3.25.
- The vote is B by 2 to 1.
- If two distances tied at the cut-off, the result would depend on tie-breaking. That is why this example uses a query with six different distances.

**Line by line.**

- `sorted(dists)[:k]` is the full sort followed by "keep the first $k$".
- `Counter(...).most_common(1)` returns the majority label.

The same example with scikit-learn's kNN, a real library, for both classification and regression:

```python
import numpy as np
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

X = np.array([[1, 1], [2, 1], [1, 3], [4, 4], [5, 3], [3, 5]])
y = np.array(["A", "A", "A", "B", "B", "B"])
clf = KNeighborsClassifier(n_neighbors=3, algorithm="brute").fit(X, y)
dist, idx = clf.kneighbors([[2.5, 4.0]])
print("neighbour indices:", idx[0].tolist(), "distances:", np.round(dist[0] ** 2, 3).tolist())
print("predicted class:", clf.predict([[2.5, 4.0]])[0])
prices = np.array([10.0, 12.0, 11.0, 30.0, 28.0, 32.0])
reg = KNeighborsRegressor(n_neighbors=3, algorithm="brute").fit(X, prices)
print("regression prediction (mean of 3 neighbours):", round(reg.predict([[2.5, 4.0]])[0], 3))
```

Output:

```text
neighbour indices: [5, 3, 2] distances: [1.25, 2.25, 3.25]
predicted class: B
regression prediction (mean of 3 neighbours): 24.333
```

**Reading the output.**

- Indices 5, 3 and 2 are (3,5), (4,4) and (1,3): the same three as by hand.
- scikit-learn returns true distances; squaring them gives 1.25, 2.25 and 3.25.
- The regression is 24.333, the hand mean.

**Line by line.**

- `algorithm="brute"` forces the plain all-distances method taught here, rather than a tree index.
- `.fit` only stores the data: the lazy learner's "training".

## The Cost of kNN

- What is the cost of kNN? That is its biggest challenge.
- kNN is a lazy learner: as the data set grows, the computation at prediction grows with it.
- Model fitting is negligible: kNN stores the samples instead of learning parameters. Loading and storing the data set still takes $O(n\,d)$ time and storage.
- So kNN has a negligible fitting cost but an expensive prediction, especially for large $n$ and high-dimensional data. It scales poorly with data size, so parallel or approximate methods become necessary.
- There are several techniques to cut it.

:::note Correction
- Lloyd's algorithm belongs to k-means clustering, not to kNN. kNN's speed-ups come from indexes (k-d trees, ball trees), approximate search (for example graph or inverted-file indexes) and parallel hardware.
:::

$$T_{\text{dist}} = O(n\,d)$$

- In words: one query computes $n$ distances, each over $d$ features.

$$T = O(n\,d + n \log n)$$

- In words: with a full sort of the $n$ distances, the sort adds $n \log n$.
- Partial selection does not sort all of them: $O(n\,d + n \log k)$ with a heap, or expected $O(n\,d + n)$ with quickselect. For small, fixed $k$ this is usually written $O(n\,d)$.
- The training data has to be kept in memory. With a very large data set, that is a challenge of its own.

<Infographic
  src="/img/bits-mlso/s4-knn-full-sort-vs-partial.png"
  alt="Prediction phase of kNN: training takes order one, every query computes a distance to every training sample, and full sorting grows faster than partial selection."
  caption="Where to look: 1. training is only storing data. 2. one distance per training sample. 3. the full sort curve rises above partial selection as n grows."
/>

## Why kNN Becomes Expensive

1. Take $n = 10^6$ training samples and $d = 100$ features.
2. One query needs $n \times d = 10^6 \times 100 = 10^8$ distance terms.
3. At 2 floating-point operations per term (a subtract and a multiply-add), that is $2 \times 10^8$ FLOPs per prediction.
4. It must be repeated for every test sample. Put a model in production that needs $10^8$ computations per request and it is painful.
5. At an assumed 10 GFLOP/s per core: 20 ms per query; $10^4$ queries take 200 s on one core, about 12.5 s on 16 cores in the ideal case.

- When people say "the system is slow", often the system is fine and the algorithm is not efficient.
- A plot of prediction time shows the same thing: it rises as the number of features grows, and as the number of test samples grows.

<Infographic
  src="/img/bits-mlso/s4-knn-cost-at-scale.png"
  alt="kNN at scale: total prediction time grows with the number of test samples, with lines for 1, 4, 16, 64 and 256 cores against a real-time budget."
  caption="Where to look: 1. time grows linearly with test samples. 2. more cores shift the lines down. 3. they cut time per prediction, not the total work."
/>

## Parallelizing kNN

- Parallelising kNN is very easy: split the data, compute, and merge.
- Each distance $d(\mathbf{x}, \mathbf{x}_i)$ depends only on the query and one training sample, so it is independent of the others. kNN is embarrassingly parallel.
- This is data-level parallelism.

$$T_{\text{parallel}} \approx \frac{n\,d}{P}$$

- In words: with $P$ processors each taking $n/P$ samples, the distance time divides by $P$.
- The merge at the end is a classic MapReduce pattern: map computes distances on each shard, reduce combines the candidates.

### Parallel reduction for k selection

<Infographic
  src="/img/bits-mlso-m/s5-knn-sharding.png"
  alt="Sharding the training set across four workers, each with n over 4 samples and n d over 4 work."
  caption="Where to look: 1. the four coloured shards. 2. each worker's n d / 4 work. 3. every worker gets the same query and returns its local top-k."
/>

- After all distances are computed, the $k$ smallest must be chosen. Distance computation is parallel, but selecting the top $k$ can become the bottleneck.
- If $k = 5$, keep the five smallest distances. If four of them say class A and one says B, the answer is A: the mode (majority).
- Each processor keeps a local top-$k$. The lists are merged in a tree of $\log_2 P$ rounds.

$$T_{\text{select}} \approx \frac{n}{P}\log k + k \log_2 P$$

- In words: each processor selects from its own $n/P$ distances, then $\log_2 P$ merge rounds each handle about $k$ candidates.
- Only $P \times k$ candidates move, never all $n$ distances.

<Infographic
  src="/img/bits-mlso-m/s5-knn-tree-merge.png"
  alt="Tree merge for four processors: P0 to P3 each give a local top-k, pairs merge, and the two merged lists give the global top-k."
  caption="Where to look: 1. the four local lists at the top. 2. two merge boxes. 3. the global top-k after log2 4 = 2 rounds."
/>

### Worked example, step by step

1. $n = 10^6$, $k = 10$, $P = 16$.
2. Each processor selects from $10^6/16 = 62\,500$ distances.
3. The merge handles $16 \times 10 = 160$ candidates.
4. It takes $\log_2 16 = 4$ rounds.

### Two ways to split: horizontal and vertical

- Horizontal split: break the data set into parts by samples. With 4 workers, each gets a quarter of the samples and computes full distances for them.
- Vertical split: break it by features. Each worker computes the partial sum of squared differences for its share of the features; the partial sums are added before selecting the top $k$.
- Both work. The horizontal split sends only $k$ candidates per worker; the vertical split must send a partial sum for every sample, so it moves far more data.

```mermaid
flowchart TB
  subgraph H["Horizontal: split samples"]
    H1["W1: rows 1 to n/4"] --> HM["merge local top-k<br/>P x k values"]
    H2["W2: rows n/4 to n/2"] --> HM
  end
  subgraph V["Vertical: split features"]
    V1["W1: features 1 to 50<br/>partial sums for all n"] --> VS["add partial sums<br/>n values per worker"]
    V2["W2: features 51 to 100<br/>partial sums for all n"] --> VS
  end
```

## Sequential vs Parallel kNN

<Infographic
  src="/img/bits-mlso/s4-knn-sequential-vs-parallel.png"
  alt="Left: twenty points coloured by the core computing their distance, four cores times five points. Right: sequential takes twenty steps on one core, parallel takes five on four."
  caption="Where to look: 1. each colour is one core's share. 2. sequential needs 20 steps, parallel 5. 3. both compute all 20 distances: parallelism cuts time, not work."
/>

$$S = \frac{20}{5 + 2} \approx 2.9$$

- In words: 20 distances on 4 cores take 5 steps, plus 2 merge rounds ($\log_2 4$), if each round costs about one distance step. The speedup is about 2.9, not 4: the merge does not divide by $P$ (Amdahl's law again).

### Does splitting change the answer?

- If each worker searches only $n/P$ samples, can the $k$ nearest come out different? No.
- The global $k$ nearest are each the nearest within their own shard, so each one is in some worker's local top-$k$. The merged result equals the serial one. The third code block checks this.

## Choosing Hardware for kNN

<Infographic
  src="/img/bits-mlso-m/s5-knn-distance-gemm.png"
  alt="Queries of size Q by d times the training matrix d by n equals the dot products Q by n."
  caption="Where to look: 1. the query block. 2. the training block. 3. the Q by n result: then add the norms and pick the top k per row."
/>

| Component | Best hardware | Reason |
| --- | --- | --- |
| Distance computation | GPU | Massive independent arithmetic |
| Small data sets | Multi-core CPU | Lower overhead |
| Data beyond one device | Cluster | Distributes the training data |

- For distance computation, a GPU is the best bet.
- For smaller data sets, a multi-core CPU: copying data to a GPU or across a network has a fixed cost (the $\alpha$ of the message model and the PCIe transfer), and small jobs cannot repay it.
- For very large data sets, a cluster.
- On a GPU the distance becomes matrix multiplication, by expanding the square:

$$\lVert \mathbf{x} - \mathbf{y} \rVert^2 = \lVert \mathbf{x} \rVert^2 + \lVert \mathbf{y} \rVert^2 - 2\,\mathbf{x}^{\top}\mathbf{y}$$

- In words: a squared distance is two squared lengths, computed once per vector, minus twice a dot product. For a batch of queries against all samples, the dot products form one matrix multiplication (GEMM), the operation GPUs and TPUs are built for. Libraries such as FAISS use this for billion-scale search.

### Worked example: 1,000 queries at once

1. $Q = 1000$ queries, $n = 10^6$ samples, $d = 100$ features.
2. FLOPs: $2 \times Q \times n \times d = 2 \times 10^{11}$, as one GEMM.
3. At 67 TFLOPS (an H100's FP32 figure, ideal): $2 \times 10^{11} / 67 \times 10^{12} \approx 3$ ms.
4. On one CPU core at an assumed 10 GFLOP/s: 20 s.

## Where the Time Goes

| Setting | Where the time or energy goes | What helps |
| --- | --- | --- |
| Cluster | Communication: $\alpha + \beta m$ per message, growing with $N$ | Fewer, larger messages; weak scaling |
| TPU | Feeding the systolic array from memory | Weight reuse; higher HBM bandwidth |
| Heterogeneous chip | Moving data: a DRAM read is about 173 float multiplies | On-chip SRAM; the right engine |
| Resource management | The slowest processor | Even load; good scheduling |
| kNN | $n \cdot d$ distances per query, then the top-k merge | Data parallelism; GEMM on GPUs |

- At every scale, machine learning performance is decided by data movement. Optimising how data moves is extremely important.
- The common answer: keep data close to compute, move it in large batches, and divide work evenly.

## Code you can run

The third block checks that a 16-worker split with a tree merge gives exactly the serial top-10 on 10,000 random samples.

```python
import heapq
import numpy as np

rng = np.random.default_rng(42)
n, d, k, P = 10_000, 100, 10, 16
X = rng.standard_normal((n, d))
q = rng.standard_normal(d)
full = ((X - q) ** 2).sum(axis=1)
global_top = np.argsort(full)[:k]
shards = np.array_split(np.arange(n), P)
local = []
for ids in shards:
    dd = ((X[ids] - q) ** 2).sum(axis=1)
    best = ids[np.argsort(dd)[:k]]
    local.append([(full[i], i) for i in best])
rounds = 0
while len(local) > 1:
    local = [heapq.nsmallest(k, a + b) for a, b in zip(local[0::2], local[1::2])]
    rounds += 1
merged = [i for _, i in local[0]]
print("samples per worker:", len(shards[0]))
print("candidates entering the merge:", P * k, "merge rounds:", rounds)
print("parallel top-k equals serial top-k:", merged == global_top.tolist())
```

Output:

```text
samples per worker: 625
candidates entering the merge: 160 merge rounds: 4
parallel top-k equals serial top-k: True
```

**Reading the output.**

- 625 samples per worker, 160 candidates, 4 rounds: the slide's pattern at a smaller $n$.
- `True`: the parallel answer is exactly the serial one, as argued above.
- If it printed False, a worker kept fewer than $k$ candidates, or the merge dropped some.

**Line by line.**

- `np.array_split(np.arange(n), P)` is the horizontal split into 16 shards.
- `heapq.nsmallest(k, a + b)` merges two local lists and keeps the best $k$: one node of the merge tree.
- `local[0::2]` and `local[1::2]` pair the lists, halving their number each round.

The fourth block computes distances for 200 queries one at a time and as a single GEMM, and checks both agree.

```python
import time
import numpy as np

rng = np.random.default_rng(0)
n, d, Q = 20_000, 100, 200
X = rng.standard_normal((n, d)).astype(np.float32)
Qm = rng.standard_normal((Q, d)).astype(np.float32)
t0 = time.perf_counter()
loop = np.stack([((X - q) ** 2).sum(axis=1) for q in Qm])
t_loop = time.perf_counter() - t0
with np.errstate(all="ignore"):
    t0 = time.perf_counter()
    gemm = (Qm ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None, :] - 2 * Qm @ X.T
    t_gemm = time.perf_counter() - t0
print("max difference:", float(np.abs(loop - gemm).max()))
print("same 5 nearest for every query:", bool((np.argsort(loop, 1)[:, :5] == np.argsort(gemm, 1)[:, :5]).all()))
print(f"one query at a time: {t_loop*1e3:.0f} ms   one GEMM: {t_gemm*1e3:.0f} ms   ratio {t_loop / t_gemm:.1f}x")
```

Example output (times vary by machine):

```text
max difference: 0.0001220703125
same 5 nearest for every query: True
one query at a time: 141 ms   one GEMM: 7 ms   ratio 19.9x
```

**Reading the output.**

- The two methods differ by about 0.0001, rounding in 32-bit floats, and give the same 5 nearest for all 200 queries.
- Three runs on one laptop CPU gave 138 to 141 ms against 4 to 7 ms: about 20 to 32 times faster, with no GPU at all.
- The surprise is the small error: the norm expansion subtracts large numbers, so in low precision it can reorder near-ties. Check rankings, not only distances, when you switch.

**Line by line.**

- `(Qm ** 2).sum(1)[:, None]` makes the query norms a column, and `(X ** 2).sum(1)[None, :]` the sample norms a row, so they broadcast to a $Q \times n$ table.
- `Qm @ X.T` is the GEMM: all $Q \times n$ dot products at once.
- `np.errstate(all="ignore")` hides spurious warnings some macOS numpy builds print for matrix products.

The last block reproduces every cost figure of the chapter.

```python
import math

n, d = 10**6, 100
terms = n * d
flops = 2 * terms
rate = 10e9
per_query = flops / rate
print(f"distance terms per query: {terms:.0e}, FLOPs: {flops:.0e}")
print(f"one core at 10 GFLOP/s: {per_query * 1e3:.0f} ms per query, 10^4 queries: {per_query * 1e4:.0f} s")
print(f"16 cores, ideal: {per_query * 1e4 / 16:.1f} s")
k, P = 10, 16
print(f"each of {P} workers scans {n // P:,} distances; merge sees {P * k} candidates in {int(math.log2(P))} rounds")
Q = 1000
gemm_flops = 2 * Q * n * d
print(f"1000 queries as one GEMM: {gemm_flops:.0e} FLOPs = {gemm_flops / 67e12 * 1e3:.1f} ms at 67 TFLOPS, {gemm_flops / rate:.0f} s on one core")
steps_seq, steps_par = 20, 20 // 4 + int(math.log2(4))
print(f"20 distances on 4 cores: {steps_seq} steps vs {steps_par}, speedup {steps_seq / steps_par:.2f}")
print(f"cost model: full sort n log2 n = {n * math.log2(n):.2e}, heap n log2 k = {n * math.log2(k):.2e}")
```

Output:

```text
distance terms per query: 1e+08, FLOPs: 2e+08
one core at 10 GFLOP/s: 20 ms per query, 10^4 queries: 200 s
16 cores, ideal: 12.5 s
each of 16 workers scans 62,500 distances; merge sees 160 candidates in 4 rounds
1000 queries as one GEMM: 2e+11 FLOPs = 3.0 ms at 67 TFLOPS, 20 s on one core
20 distances on 4 cores: 20 steps vs 7, speedup 2.86
cost model: full sort n log2 n = 1.99e+07, heap n log2 k = 3.32e+06
```

**Reading the output.**

- Every figure of the worked examples: $10^8$ terms, 20 ms, 200 s, 12.5 s, 62,500, 160 candidates, 4 rounds, 3 ms, 20 s and a speedup of 2.86.
- The sort term ($2 \times 10^7$) is small next to $n\,d = 10^8$, so distances dominate; a heap cuts the selection six-fold again.

**Line by line.**

- `2 * Q * n * d` counts one multiply and one add per feature, per pair.
- `20 // 4 + int(math.log2(4))` is 5 distance steps plus 2 merge rounds.

## Lab: sharded kNN

<MlsomKnnShardLab />

**What each control does.**

- Play, Step, Reset: one step computes one distance on every worker; the last steps are merge rounds.
- workers P: 1, 2, 4 or 5 workers; points are dealt to workers in turn.
- k: the number of neighbours kept by each worker and by the merge.

**Try it yourself.**

1. Keep 4 workers and play to the end. It takes 7 steps (5 distance steps and 2 merge rounds) instead of 20: a speedup of 2.86, as printed.
2. Switch to 2 workers. It takes $10 + 1 = 11$ steps, a speedup of 1.82.
3. Switch to 5 workers. The speedup stays at 2.86: the distance steps fall to 4, but the merge needs $\lceil \log_2 5 \rceil = 3$ rounds. A worker count that is not a power of two wastes part of the merge tree.

## Common mistakes

- Mistake: thinking kNN is cheap because it has no training.
  - Why it feels right: `fit` returns instantly.
  - Instead: the cost moves to prediction, $O(n\,d)$ for every query.
- Mistake: gathering all $n$ distances to one machine to sort them.
  - Why it feels right: sorting is easiest in one place.
  - Instead: each worker keeps its local top-$k$; only $P \times k$ values travel.
- Mistake: expecting a speedup of $P$.
  - Why it feels right: the distances split perfectly.
  - Instead: the merge rounds and data copies do not divide by $P$; for small data a CPU can beat a GPU.
- Mistake: taking the square root of every distance.
  - Why it feels right: it is the "real" distance.
  - Instead: squared distance gives the same ranking at lower cost.

## Practice questions

:::note Added for this site
- There was no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Why is kNN called a lazy learner?</summary>

- It does no work in training: it only stores the samples.
- All the computation happens when a query arrives.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> With n = 500,000 and d = 40, how many distance terms does one query need?</summary>

- $n \times d = 2 \times 10^7$ terms, about $4 \times 10^7$ FLOPs.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> k = 5 and the five nearest labels are A, A, B, A, B. What is predicted? What if k = 4 and the first four are A, A, B, B?</summary>

- $k = 5$: three A and two B, so A.
- $k = 4$: a tie. Use an odd $k$ for two classes, or break ties by distance.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> n = 10^6, k = 20, P = 32. How many distances per worker, candidates in the merge, and merge rounds?</summary>

- $10^6/32 = 31\,250$ distances each.
- $32 \times 20 = 640$ candidates.
- $\log_2 32 = 5$ rounds.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why does the horizontal split move less data than the vertical one?</summary>

- Horizontal: each worker sends only its $k$ best candidates.
- Vertical: each worker holds a partial sum for every sample, so $n$ values per worker must be combined before any selection.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> 500 queries, n = 2 × 10^6, d = 64. FLOPs as one GEMM, and time at 67 TFLOPS and at 10 GFLOP/s?</summary>

- $2 \times 500 \times 2 \times 10^6 \times 64 = 1.28 \times 10^{11}$ FLOPs.
- 67 TFLOPS: about 1.9 ms. 10 GFLOP/s: 12.8 s.

</details>

## Go deeper

- T. Cover and P. Hart (1967), "Nearest neighbor pattern classification", and J. Johnson, M. Douze and H. Jégou (2021), "Billion-scale similarity search with GPUs": cited on the slides; not re-opened for these notes.
- scikit-learn 1.6.1 documentation for `KNeighborsClassifier`, the version used in the code above.
- The same deck taught by another lecturer: [Parallel kNN](/docs/bits/ml-system-optimization/session-4/parallel-knn).

## Check yourself

- I can predict with kNN by hand for classification and regression.
- I can estimate the cost of a query and of a batch of queries.
- I can explain local top-$k$ plus tree merge and why it is exact.
- I can say when kNN belongs on a CPU, a GPU or a cluster.

## Exam and the assignment

- The final exam is 50% mathematical and 50% theory from the slides.
- In the mathematical part, show all the steps, write the right formula and take the right steps. Marks are for the method; a slip in the arithmetic is not what is being judged.
- It is very difficult to fail the final exam.
- Questions slightly outside the syllabus are welcome after the class; they are answered if the answer is known.
- The next session takes support vector machines and stochastic gradient descent.

:::warning Not verified
- The recording is unclear about the exam date and time. Check the official schedule.
:::

## Where to go next

- Next: [Session 5 cheatsheet](/docs/bits/mlso-madhusudhanan/session-5/cheatsheet).
- Related: [From the slides: parallel ML](/docs/bits/mlso-madhusudhanan/session-4/slides-kmeans-svm-gd-cnn) for k-means, SVM, gradient descent and CNNs.
