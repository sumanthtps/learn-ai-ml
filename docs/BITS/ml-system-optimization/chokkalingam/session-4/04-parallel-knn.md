---
id: bits-mlso-s4-parallel-knn
title: "Parallel k-Nearest Neighbours: Distance Sharding, Top-k Merge and GEMM"
sidebar_label: "4 · Parallel kNN"
sidebar_position: 4
slug: /bits/ml-system-optimization/session-4/parallel-knn
description: "What k-nearest neighbours does, why all its cost sits in prediction, how to split distances across processors, merge local top-k lists in a tree, why the merge limits speedup, and how a GPU turns the distances into one matrix multiplication."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** k-nearest neighbours learns nothing in training and does all its work at prediction by measuring a distance to every stored sample, so it parallelises almost perfectly across data, and only the top-k merge and the data transfer limit the speedup.

:::note Source and status
- Class of Prof. S P Chokkalingam.
- Follows class meeting 4 (22 November 2026) and deck 4, slides 36 to 45. The recording ends after this module and the closing summary.
- The four code blocks were run with Python 3.12.4 and numpy 2.5.5, with fixed seeds. The kNN data is synthetic and tiny.
- Time estimates (10 GFLOP/s per core, 67 TFLOPS GPU) are assumed or ideal figures from the deck, not measurements.
- Cover and Hart (1967) and Johnson, Douze and Jegou (2021) are cited from the deck and were not re-opened.
:::

:::note Correction
- A spoken line mentioned "1 billion samples" for a million training samples. The correct figure: $n = 10^6$ samples with $d = 100$ features give $10^8$ distance terms.
- The merge example was spoken with "P = 60"; the deck uses $P = 16$, giving 62,500 distances per processor, 160 candidates and 4 rounds.
:::

:::tip Before you start
- Data-level parallelism: [Session 2](/docs/bits/ml-system-optimization/session-4/before-you-start) lists where it is taught.
- Speedup and Amdahl's law: Session 1; re-stated briefly here.
- Reading time: about 35 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - run kNN by hand for classification and regression;
  - state the prediction cost with full sorting and with partial selection;
  - shard the data, merge local top-k lists in a tree and compute the speedup including the merge;
  - rewrite kNN distances as a matrix multiplication.
:::

## In 30 seconds

- Imagine moving to a new town and asking the five nearest neighbours which shop is best. You stored nobody's opinion beforehand; you just ask whoever is closest.
- kNN is that: it keeps all the data and, for a new point, finds the nearest stored points and lets them vote.
- The cost: for every question you must measure the distance to every neighbour.
- Analogy: a library with no catalogue. Cheap to shelve books, costly to find one.
- Parallel fix: give each librarian a section; each reports their best few; one person merges.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| kNN | Predict from the k nearest stored samples | k = 6 |
| Lazy learning | No model is fitted; work happens at prediction | Store 30 samples |
| Non-parametric | No equation or parameters are learned | No weights |
| Majority vote | Class chosen by most neighbours | 4 against 2 |
| Squared Euclidean distance | Sum of squared feature differences | Same ranking, no square root |
| Embarrassingly parallel | Independent tasks, no communication | Each distance alone |
| Sharding | Splitting the training set across workers | n/4 per worker |
| Top-k merge | Combining local top-k lists in a tree | log2 P rounds |
| GEMM | General matrix multiplication | Q x d times d x n |
| Approximate search | Faster search that may miss the exact nearest | Used beyond one device |

## What k-nearest neighbours is

- **Idea**
  - kNN (Cover and Hart, 1967) is a supervised, non-parametric, instance-based, lazy learning algorithm for classification and regression.
  - The guiding idea: similar data points tend to have similar outputs.
  - It builds no explicit model. It stores the training data and does most of its work when a new point must be predicted.
- **Training:** stores the available training data.
- **Prediction:** finds the nearest training samples and uses them.
- **No explicit model:** no equation or parameters are learned.
- For classification, kNN uses majority voting among the nearest neighbours.
- **Why "lazy"?** It does not build an explicit model during training. It stores the data and does the computation during prediction only.
- **Where the work happens**
  1. Training: store $n$ samples. This is cheap.
  2. For a query $x$: compute the distance to all $n$ samples.
  3. Keep the $k$ nearest.
  4. Vote or average.
  5. All the cost is in prediction, repeated for every query.
- **Worked example: fruit**
  1. A new fruit must be classified; take its 5 nearest fruits.
  2. They contain 3 apples and 2 oranges.
  3. The majority is apples, so the new fruit is an apple.
- **Worked example: $k = 6$** (30 training samples, 2 features, two classes)
  1. Compute the distance to all 30 samples. Each is independent.
  2. Sort and keep the $k = 6$ nearest.
  3. Count the labels: class 0 gets 2 votes, class 1 gets 4.
  4. Predicted class: class 1, the majority.

<Infographic src="/img/bits-mlso/s4-knn-k6-query.png" alt="Scatter plot of two classes with a query star and a dashed circle around its six nearest neighbours; final vote is class 0 equals 2 and class 1 equals 4" caption="The query point (star) with its six nearest neighbours circled in green. Final vote: class 0 gets 2, class 1 gets 4, so the prediction is class 1." />

- **Takeaway:** kNN fits no model; almost all its cost moves to prediction.

## Distance and prediction

- For a test sample $\mathbf{x} \in \mathbb{R}^d$, compute its distance to every training sample $\mathbf{x}_i$:

$$d(\mathbf{x}, \mathbf{x}_i) = \sum_{j=1}^{d} (x_j - x_{ij})^2$$

- **In words:** square each feature gap and add them up.
- Symbols:
  - $\mathbf{x} \in \mathbb{R}^d$: the test sample; $\mathbf{x}_i$: the $i$-th training sample.
  - $x_j$ and $x_{ij}$: the $j$-th feature of the test and training sample.
  - $d(\mathbf{x}, \mathbf{x}_i)$: the squared Euclidean distance. It ranks points the same as Euclidean distance and needs no square root.
- Prediction steps:
  1. Compute the distances to all training samples.
  2. Sort them.
  3. Select the $k$ smallest.
- Classification takes a majority vote among the $k$ labels. Regression takes the mean of the $k$ values:

$$\hat{y} = \frac{1}{k} \sum_{i \in N_k(\mathbf{x})} y_i$$

- **In words:** average the targets of the $k$ nearest neighbours, $N_k(\mathbf{x})$.
- With $k = 3$ the algorithm considers the three closest training samples.
- Classification and regression:
  - Left: the most common class among the nearest neighbours decides. In the example, 3 neighbours of class 1 against 2 of class 0, so class 1.
  - Right: colour shows target values; the prediction is the neighbours' average. With $k = 5$ the mean of five neighbours is 27.79.
  - Both start the same way: distances to all samples, then the $k$ smallest.

<Infographic src="/img/bits-mlso/s4-knn-classification-regression.png" alt="Two scatter plots: classification by majority vote with five neighbours, regression by the mean of five neighbours' targets" caption="Left: classification by majority vote (class 1, 3 against 2). Right: regression, the mean of five neighbours' target values (27.79)." />

- **Takeaway:** classification votes and regression averages, but both need every distance first.

## Code you can run: kNN by hand

- We build 30 two-feature samples, find the six nearest and vote, then average five neighbours for regression and check that dropping the square root changes nothing.

```python
import numpy as np

rng = np.random.default_rng(4)
n, d, k = 30, 2, 6
class0 = rng.normal([2.0, 2.0], 0.8, (15, d))
class1 = rng.normal([5.0, 5.0], 0.8, (15, d))
X = np.vstack([class0, class1])
y = np.array([0] * 15 + [1] * 15)
query = np.array([3.7, 3.7])

dist = ((X - query) ** 2).sum(axis=1)
order = np.argsort(dist)
nearest = order[:k]
print("distances computed:", len(dist))
print("k nearest indices:", nearest.tolist())
print("their labels:", y[nearest].tolist())
votes = np.bincount(y[nearest], minlength=2)
print("votes class 0, class 1:", votes.tolist())
print("predicted class:", int(votes.argmax()))

target = 20 + 3 * X[:, 0] + rng.normal(0, 1, n)
print("regression, k=5 mean:", round(float(target[order[:5]].mean()), 2))

sq = dist[nearest]
eu = np.sqrt(dist)[nearest]
print("same ranking with and without sqrt:", bool((np.argsort(np.sqrt(dist))[:k] == nearest).all()))
print("squared:", np.round(sq, 2).tolist())
print("euclidean:", np.round(eu, 2).tolist())
```

**Reading the output**

- 30 distances are computed, one per training sample.
- The six nearest hold labels 1, 1, 1, 0, 1, 0: votes `[2, 4]`, predicted class 1, the same 2-against-4 split as the worked example.
- The regression mean of five neighbours is 32.21 on this synthetic target (the 27.79 above is a different dataset).
- Squared and plain distances rank identically: `True`, so the square root is wasted work.
- Failure case: with a tie, for example $k = 4$ and two votes each, `argmax` silently picks class 0. Use an odd $k$ for two classes.

**Line by line**

- `dist = ((X - query) ** 2).sum(axis=1)` computes all 30 distances in one step, without a square root.
- `np.bincount(y[nearest], minlength=2)` counts votes per class.

## The cost of kNN

- **Training phase**
  - Model fitting is negligible: kNN stores the samples instead of learning parameters.
  - Loading and storing the dataset still takes $O(nd)$ time and storage.
- **Prediction phase**
  - For each test sample, compute the distance to all $n$ training samples, each costing $O(d)$:

$$T_{dist} = O(nd)$$

  - **In words:** $n$ distances times $d$ features each.
  - With full sorting of the $n$ distances:

$$T = O(nd + n \log n)$$

  - **In words:** the distance work plus sorting all $n$ of them.
  - With partial selection: $O(nd + n \log k)$ with a heap, or expected $O(nd + n)$ with quickselect. For small, fixed $k$ this is commonly written $O(nd)$.
- kNN has negligible fitting cost but expensive prediction, especially for large $n$ and high-dimensional data.
- Example: with 1 million training samples, the algorithm must compare the test sample with all 1 million before selecting the nearest neighbours.
- **Full sorting against partial selection**
  - The training phase only stores data. There is one distance per training sample, costing $O(nd)$.
  - Full sort costs $O(n \log n)$; partial selection (heap or quickselect) is cheaper for large $n$.
  - In the operation-count picture with $d = 8$ and $n = 1991$: full sort is 37,748 operations, partial selection is 15,928, a saving of 21,820.

<Infographic src="/img/bits-mlso/s4-knn-full-sort-vs-partial.png" alt="Training is O(1); distances computed for n = 40 samples with 8 features; full sort O(nd + n log n) in red against partial select O(nd) in green; at n = 1991 full sort is 37,748 operations and partial select 15,928" caption="At n = 1991 and d = 8: full sort 37,748 operations, partial selection 15,928, saving 21,820. Prediction costs about O(nd) per query." />

- **Takeaway:** prediction costs about $O(nd)$ per query; kNN fits no model.

## Why kNN becomes expensive

- kNN becomes expensive when the dataset has a large number of samples and features.
- Each test sample needs many distance calculations. If the number of test samples grows, the total cost grows too. Real-time prediction becomes hard for large datasets.
- **Example scenario:** $n = 10^6$ training samples, $d = 100$ features. One test sample needs:

$$n \times d = 10^6 \times 100 = 10^8 \text{ distance terms}$$

- **In words:** a hundred million subtract-square-add terms for a single prediction.
- Why this is heavy:
  - $10^8$ distance terms per prediction, about $2 \times 10^8$ FLOPs at 2 FLOPs per term.
  - It must be repeated for every test sample.
  - It becomes impractical for real-time systems.
- **Estimate** (assumed 10 GFLOP/s effective per core)
  1. One query: $2 \times 10^8 / 10^{10} = 20$ ms.
  2. $10^4$ queries on one core: 200 s.
  3. On 16 cores in the ideal case: about 12.5 s.
- Parallel processing helps because it divides the tasks evenly among processors.
- **kNN at scale**
  - One prediction costs $10^8$ distance terms; the total time grows linearly with the number of test samples.
  - More cores cut the time per prediction, not the total work.

<Infographic src="/img/bits-mlso/s4-knn-cost-at-scale.png" alt="Total prediction time against number of test samples on a log scale for 1, 4, 16, 64 and 256 cores, with a 10 ms real-time budget line; even 256 cores only delay the problem" caption="n = 1,000,000 and d = 100 gives 100,000,000 operations per prediction. Even 256 cores only delay the problem: parallelism alone does not fix the O(nd) growth." />

- **Takeaway:** kNN scales poorly with data size, so parallel or approximate methods become necessary.

## Code you can run: operation counts and time estimates

- We count operations for full sort against partial selection and rebuild the 20 ms, 200 s and 12.5 s estimates.

```python
import math

d = 8
print("n     full sort  partial(heap)  saving")
for n in [40, 500, 1991]:
    base = n * d
    full = base + n * math.log2(n)
    heap = base + n * math.log2(6)
    quick = base + n
    print(f"{n:<5} {full:9.0f} {heap:13.0f} {quick:9.0f}  {full - quick:7.0f}")
n = 1991
print("n*d:", n * d)
print("full sort total:", round(n * d + n * math.log2(n)))
print("partial selection line O(n d):", n * d)
print("saving of partial selection:", round(n * math.log2(n)))

n, d = 10 ** 6, 100
terms = n * d
flops = 2 * terms
rate = 10e9
t = flops / rate
print("distance terms:", f"{terms:.0e}", "FLOPs:", f"{flops:.0e}")
print("time per query (ms):", t * 1000)
print("10^4 queries on 1 core (s):", 10 ** 4 * t)
print("on 16 cores ideal (s):", 10 ** 4 * t / 16)
print("one sort of 10^6 distances: n log2 n =", f"{n * math.log2(n):.2e}", "vs n*d =", f"{terms:.0e}")
```

**Reading the output**

- At $n = 1991$ and $d = 8$ the full sort prints 37,748, equal to the picture; $n \cdot d$ is 15,928; the sorting part alone is 21,820.
- With a heap and $k = 6$ the total is 21,075; with quickselect it is 17,919. Both are below the full sort.
- One query costs 20.0 ms; $10^4$ queries cost 200 s, or 12.5 s on 16 cores in the ideal case.
- For $n = 10^6$ and $d = 100$, sorting is $2 \times 10^7$ against $10^8$ for the distances: the distance work dominates anyway, which is why the deck writes $O(nd)$.
- Failure case: the 12.5 s assumes perfect division with no merge and no data transfer; the later sections show why that is optimistic.

**Line by line**

- `n * math.log2(6)` is the heap cost of keeping only the best 6 per insertion.
- `quick = base + n` is the expected cost of quickselect.

## Parallelising kNN

- Each distance $d(\mathbf{x}, \mathbf{x}_i)$ depends only on the test sample $\mathbf{x}$ and one training sample $\mathbf{x}_i$, so it is independent of the others: kNN is embarrassingly parallel.
- Each training sample can be compared with the test sample on its own, so the distance phase is highly parallelisable.
- **Data-level parallelism**
  - The training set is split into smaller partitions. If $P$ processors each take $n/P$ training samples:

$$T_{parallel} \approx \frac{nd}{P}$$

  - **In words:** the distance work is divided by the processor count.
  - $n$ is the number of training samples, $d$ the feature dimension, $P$ the number of processors and $T_{parallel}$ the parallel prediction time.
  - Each processor computes the distances for its own $n/P$ samples, then finds its local top-$k$ nearest neighbours.
  - The local results are merged to obtain the global top-$k$.
- **Sharding the training set** ($P = 4$)
  1. Four workers each hold $n/4$ samples.
  2. Each does $nd/4$ work.
  3. The same query goes to all workers.
  4. Each returns its local top-$k$ for the merge.
- **Parallel reduction for $k$ selection**
  - After computing all distances we must select the $k$ smallest.
  - Distance computation is parallel, but selecting the top-$k$ can become a bottleneck.
  - Each processor keeps a local top-$k$; the lists are merged in a tree of $\log_2 P$ rounds:

$$T_{select} \approx \frac{n}{P}\log k + k \log_2 P$$

  - **In words:** each processor selects from its $n/P$ distances, then the $k$-sized lists are merged over $\log_2 P$ rounds.
  - Only $P \times k$ candidates move, never all $n$ distances.
- **Worked example:** $n = 10^6$, $k = 10$, $P = 16$.
  1. Each processor selects from $10^6 / 16 = 62{,}500$ distances.
  2. The merge handles $16 \times 10 = 160$ candidates.
  3. It takes $\log_2 16 = 4$ rounds.
- **Tree merge of local top-k** ($P = 4$): P0 and P1 merge, P2 and P3 merge, then those two merge into the global top-$k$: $\log_2 4 = 2$ merge rounds.
- Efficient parallel selection is required for scalability.
- **Takeaway:** distances parallelise perfectly; the top-$k$ selection must be parallelised too.

## Code you can run: sharding and a tree merge

- We split 10,000 samples over 16 shards, take each shard's local top-10, merge in a tree and compare with a single-machine answer.

```python
import numpy as np

rng = np.random.default_rng(1)
n, d, k, P = 10_000, 16, 10, 16
X = rng.normal(size=(n, d))
q = rng.normal(size=d)

dist = ((X - q) ** 2).sum(axis=1)
global_top = np.sort(np.argpartition(dist, k)[:k])

shards = np.array_split(np.arange(n), P)
local = []
for ids in shards:
    local_dist = ((X[ids] - q) ** 2).sum(axis=1)
    top = np.argpartition(local_dist, k)[:k]
    local.append(list(zip(local_dist[top], ids[top])))
print("shard size:", len(shards[0]), "candidates per shard:", k)

rounds = 0
while len(local) > 1:
    merged = []
    for a in range(0, len(local), 2):
        pair = sorted(local[a] + local[a + 1])[:k]
        merged.append(pair)
    local = merged
    rounds += 1
print("merge rounds:", rounds, "log2 P:", int(np.log2(P)))
tree_top = np.sort([i for _, i in local[0]])
print("tree merge equals single machine:", bool((tree_top == global_top).all()))
print("candidates moved:", P * k, "instead of", n, "distances")

print("deck example n=10^6, k=10, P=16:", 10 ** 6 // 16, "distances per processor,", 16 * 10, "candidates,", int(np.log2(16)), "rounds")
steps_seq, steps_par, merge = 20, 5, 2
print("speedup 20 / (5 + 2) =", round(steps_seq / (steps_par + merge), 2), "not", steps_seq // steps_par)
```

**Reading the output**

- Each shard holds 625 samples and sends 10 candidates.
- The tree takes 4 rounds, the same as $\log_2 16$.
- The merged result equals the single-machine top-10: `True`. Sharding changes nothing about the answer, only the time.
- Only 160 candidates move instead of 10,000 distances.
- The deck example prints as 62,500 distances per processor, 160 candidates and 4 rounds.
- The final line previews the next section: $20/(5+2) = 2.86$, not 4.
- Failure case: a shard that kept fewer than $k$ candidates could drop a true neighbour. Each shard must keep a full $k$, because the global top-$k$ may all come from one shard.

**Line by line**

- `np.argpartition(local_dist, k)[:k]` selects the $k$ smallest without a full sort.
- `sorted(local[a] + local[a + 1])[:k]` is one merge: two lists of $k$ become one list of $k$.

## Sequential against parallel kNN

- Sequential: one processor calculates all the distances one after another; the others wait.
- Parallel: multiple processors calculate different distances at the same time. Both compute the same distances.
- Parallel processing reduces execution time, but the total computational work stays the same. Merging the local top-$k$ results may limit the overall speedup.
- **Each distance is independent: 20 distances on 4 cores**
  1. Distances are assigned to 4 cores; each core computes 5.
  2. Sequential takes 20 steps on one core.
  3. Parallel takes 5 steps on four cores.
  4. Both compute all 20 distances: parallelism cuts time, not work.

<Infographic src="/img/bits-mlso/s4-knn-sequential-vs-parallel.png" alt="Left: 20 points coloured by the core computing each distance; right: a timeline where the sequential row takes 20 steps and each of four parallel cores takes 5" caption="Left: points coloured by the core computing their distance (4 cores, 5 points each). Right: sequential takes 20 steps on one core, parallel takes 5 steps on four." />

- With selection: merging four local top-$k$ lists takes $\log_2 4 = 2$ merge rounds. If each round costs about one distance step (assumed):

$$S = \frac{20}{5 + 2} \approx 2.9$$

- **In words:** the 20 sequential steps divided by 5 parallel steps plus 2 merge steps.
- The speedup is not 4: the merge does not divide by $P$ (the Amdahl effect). The real round cost depends on $k$ and on communication.
- **Takeaway:** parallel kNN computes the same distances in less time; the merge limits the speedup.

## Choosing hardware for kNN

| Component | Best hardware | Reason |
| --- | --- | --- |
| Distance computation | GPU | Massive independent arithmetic |
| Small datasets | Multi-core CPU | Lower overhead |
| Data beyond one device | Cluster | Distributes the training data |

- **Why small data stays on the CPU**
  - Copying data to a GPU or across a network has a fixed cost: the $\alpha$ of the alpha-beta model and the PCIe transfer.
  - For small $n$, the distance work is too small to repay it.
- **Distances as matrix multiplication.** Expanding the squared distance:

$$\lVert \mathbf{x} - \mathbf{y} \rVert^2 = \lVert \mathbf{x} \rVert^2 + \lVert \mathbf{y} \rVert^2 - 2\,\mathbf{x}^\top \mathbf{y}$$

- **In words:** two norms plus a dot product; the norms are computed once per vector.
- The dot products of a batch of queries against all $n$ samples form one matrix multiplication:
  - Queries: $Q \times d$.
  - Training: $d \times n$.
  - Result: dot products, $Q \times n$.
- Then add the norms and select the top-$k$ per row.
- kNN becomes GEMM, the operation GPUs and TPUs are built for. GPU libraries such as FAISS use this for billion-scale search.
- **Example: 1,000 queries at once**
  1. $Q = 1000$, $n = 10^6$, $d = 100$.
  2. FLOPs: $2 \cdot Q \cdot n \cdot d = 2 \times 10^{11}$, as one GEMM.
  3. About 3 ms at 67 TFLOPS (H100 FP32, ideal).
  4. Against about 20 s on one CPU core at an assumed 10 GFLOP/s.
- A single GPU suffices while the data fits its memory. For very large $n$, approximate search often beats exhaustive search.
- **Takeaway:** on a GPU, kNN distance computation becomes a matrix multiplication.

## Code you can run: distances as one matrix multiplication

- We compute a small batch of distances with a triple loop and with the GEMM identity, then redo the 1,000-query estimate.

```python
import numpy as np

rng = np.random.default_rng(2)
Q, n, d = 5, 2000, 32
queries = rng.normal(size=(Q, d))
train = rng.normal(size=(n, d))

brute = np.zeros((Q, n))
for a in range(Q):
    for b in range(n):
        brute[a, b] = ((queries[a] - train[b]) ** 2).sum()

q_norm = (queries ** 2).sum(axis=1)[:, None]
t_norm = (train ** 2).sum(axis=1)[None, :]
gemm = q_norm + t_norm - 2 * queries @ train.T
print("max abs difference brute vs GEMM:", float(np.abs(brute - gemm).max()))
print("same nearest neighbour for every query:", bool((brute.argmin(1) == gemm.argmin(1)).all()))
print("shapes: Q x d =", queries.shape, " d x n =", train.T.shape, " result Q x n =", gemm.shape)

Q, n, d = 1000, 10 ** 6, 100
flops = 2 * Q * n * d
print("GEMM FLOPs:", f"{flops:.0e}")
print("GPU at 67 TFLOPS (ms):", round(flops / 67e12 * 1000, 2))
print("one CPU core at 10 GFLOP/s (s):", flops / 10e9)
print("ratio:", round(flops / 10e9 / (flops / 67e12)))
```

**Reading the output**

- The largest difference between the loop and GEMM is about $3 \times 10^{-14}$: rounding only.
- Both give the same nearest neighbour for every query: `True`.
- Shapes are $5 \times 32$ times $32 \times 2000$ giving $5 \times 2000$, the $Q \times d$ times $d \times n$ picture.
- The estimate prints $2 \times 10^{11}$ FLOPs, 2.99 ms on the GPU and 20.0 s on one CPU core.
- The ratio is 6,700, which is only the ratio of the two assumed rates (67 TFLOPS against 10 GFLOP/s). It is an ideal bound, not a measured speedup.
- Failure case: the GEMM form needs the whole $Q \times n$ result in memory. For very large $n$ it is computed in blocks, or approximate search is used.

**Line by line**

- `q_norm` has shape $Q \times 1$ and `t_norm` shape $1 \times n$, so adding them broadcasts to $Q \times n$.
- `queries @ train.T` is the single matrix multiplication.

## Where the time goes

| Setting | Where the time or energy goes | What helps | Key equation |
| --- | --- | --- | --- |
| Cluster | Communication: $\alpha + \beta m$ per message, growing with $N$ | Fewer, larger messages; weak scaling | message cost, strong-scaling time |
| TPU | Feeding the systolic array from memory | Weight reuse; higher HBM bandwidth | peak and ridge point |
| Heterogeneous chip | Moving data: a DRAM read is about 170 float multiplies | On-chip SRAM; the right engine | $E = P \times t$ |
| Resource management | The slowest processor | Even load; good scheduling | $\max(T_i)$ |
| kNN | $n d$ distances per query, then the top-$k$ merge | Data parallelism; GEMM on GPUs | $nd/P$, distance expansion |

- Summary:
  - Cluster performance is affected by communication.
  - TPU and GPU performance depends on computation and on supplying data efficiently.
  - Heterogeneous processors improve efficiency by matching workloads to suitable hardware.
  - Resource management helps distribute work evenly.
  - kNN can be parallelised because the distance calculations are independent.
- The common answer: keep data close to compute, move it in large batches and divide work evenly.
- **Takeaway:** at every scale, ML performance is decided by data movement, not arithmetic.
- The next class continues with distributed machine learning on trees and forests, in a later class.

## Common mistakes

- Mistake: expecting kNN to be slow to train.
  - Why it feels right: most models are.
  - Instead: training only stores data; all the cost is in prediction.
- Mistake: expecting $P$ processors to give a speedup of $P$.
  - Why it feels right: the distances are independent.
  - Instead: the merge adds $\log_2 P$ rounds ($20/(5+2) = 2.9$, not 4).
- Mistake: sending all distances to one node for the top-$k$.
  - Why it feels right: the merge looks simple.
  - Instead: send only $P \times k$ candidates (160 here, not $10^6$).
- Mistake: using a GPU for tiny datasets.
  - Why it feels right: GPUs are fast.
  - Instead: the transfer cost ($\alpha$ and PCIe) is not repaid at small $n$.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Why is kNN called lazy?</summary>

- It builds no model in training; it stores the data.
- All computation happens at prediction.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A query's 5 nearest fruits are 3 apples and 2 oranges. What is predicted?</summary>

- Majority vote: apple.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> How many distance terms does one query cost for $n = 10^6$ and $d = 100$, and how long at 10 GFLOP/s?</summary>

- $n \times d = 10^8$ terms, about $2 \times 10^8$ FLOPs.
- $2 \times 10^8 / 10^{10} = 20$ ms.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> With $n = 10^6$, $k = 10$ and $P = 16$, how many distances does each processor handle and how much moves in the merge?</summary>

- $10^6 / 16 = 62{,}500$ distances each.
- The merge moves $16 \times 10 = 160$ candidates in $\log_2 16 = 4$ rounds.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why is the speedup $20/(5+2)$ and not 4?</summary>

- Distances split perfectly into 5 steps per core.
- The two merge rounds do not divide by $P$, so the time is $5 + 2 = 7$ steps.
- $S = 20/7 \approx 2.9$.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Show that squared distance becomes a matrix product.</summary>

- $\lVert \mathbf{x} - \mathbf{y} \rVert^2 = \lVert \mathbf{x} \rVert^2 + \lVert \mathbf{y} \rVert^2 - 2\mathbf{x}^\top \mathbf{y}$.
- The cross term for $Q$ queries against $n$ samples is a $Q \times d$ by $d \times n$ product; the norms are computed once and added by broadcasting.

</details>

## Go deeper

- T. Cover and P. Hart, "Nearest neighbor pattern classification", IEEE Transactions on Information Theory, vol. 13, no. 1, 1967, pp. 21 to 27.
- J. Johnson, M. Douze and H. Jegou, "Billion-scale similarity search with GPUs", IEEE Transactions on Big Data, vol. 7, no. 3, 2021, pp. 535 to 547.
- Both cited from the deck; neither was re-opened.

## Check yourself

- I can predict with kNN by hand, for classification and regression.
- I can state the cost of prediction with and without full sorting.
- I can shard the data and merge local top-$k$ lists in a tree.
- I can compute a speedup that includes the merge.
- I can write kNN distances as a GEMM and say when a GPU is worth it.

## Where to go next

- The next class continues with distributed machine learning on trees and forests, in a later class.
- Related: [Scaling clusters](/docs/bits/ml-system-optimization/session-4/clusters) (the $\alpha$ cost of moving the data).
