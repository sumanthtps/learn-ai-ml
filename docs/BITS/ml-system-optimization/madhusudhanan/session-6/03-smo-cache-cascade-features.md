---
id: bits-mlsom-s6-smo-cache-cascade
title: "SMO, Caching, Cascade SVM and Random Features"
sidebar_label: "3 · SMO, cascade, random features"
sidebar_position: 3
slug: /bits/mlso-madhusudhanan/session-6/smo-cache-cascade-features
description: "Why SVM training is a sequential loop of parallel steps, how a row cache with least-recently-used eviction speeds it up, how a cascade of SVMs cuts kernel work, and how random Fourier features make the cost linear in the data."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** SVM training is a sequential loop of parallel steps; caching, cascades and random features each attack the memory wall in a different way.

:::tip Before you start
- The kernel matrix and the memory wall: [Kernel Matrix Memory and Parallel Tiles](/docs/bits/mlso-madhusudhanan/session-6/kernel-memory-tiles).
- Amdahl's law: [Speedup, Amdahl's law and efficiency](/docs/bits/mlso-madhusudhanan/session-1/speedup-amdahl-efficiency).
- Reading time: about 45 minutes, plus 3 minutes to run the code. After this chapter you can:
  - explain why SMO is sequential and where its parallel work sits;
  - compute a cache's capacity, and say how the hit rate changes the work;
  - cost a cascade and a random-feature SVM for a million samples, and choose between them.
:::

:::note Source and status
- Class of Prof. Madhusudhanan B, 12 December 2026, with the deck `MLSO_Session_6.pptx`.
- Three code blocks were run with Python 3.9.6, numpy 1.26.4 and scikit-learn 1.6.1 (installed into the shared environment for this chapter).
- The 20 TFLOP/s per GPU and the 10% support-vector share are assumed values from the deck, not measurements.
- There was no quiz.
:::

## In 30 seconds

- SVM training picks two multipliers at a time, updates them, then picks again. Each step needs the last step's result.
- Everyday example: a library that keeps the most recently borrowed books on the front desk. Fetching a book from the stacks (the full computation) is slow; fetching from the desk (the cache) is fast.
- Analogy: a cascade is a knockout tournament. Local rounds run in parallel and only the winners (the support vectors) go forward.
- Random features replace pairs with a fixed set of random waves, so the work stops growing with the square.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| SMO | Sequential minimal optimisation: update two $\alpha$ at a time | Pair $(\alpha_i, \alpha_j)$ |
| Kernel row | One row of the kernel matrix | Row $i$ holds $K(x_i, x_1 \dots x_n)$ |
| Cache hit rate $h$ | Share of requested rows already in the cache | $h = 0.9$ |
| LRU | Least recently used: the row to throw out | Row 5 in the class example |
| Cascade SVM | Train partitions, then train on their support vectors | 16, 8, 4, 2, 1 |
| Random Fourier features | A random cosine map that approximates the RBF kernel | $D = 1000$ cosines |

## Sequential Minimal Optimisation

- Does a parallel kernel mean the SVM training procedure is equally parallel? Definitely not.
- The optimisation has dependencies between successive iterations. This is where SMO comes into the picture.
- SMO breaks the large dual problem into smaller subproblems that involve two alpha variables at a time, $\alpha_i$ and $\alpha_j$.
- The constraint stays $\sum_i \alpha_i y_i = 0$.
- The gradient update is iterative. For every sample $k$:

$$\nabla_k \leftarrow \nabla_k + y_k\,\big(\Delta\alpha_i\, y_i\, K_{ik} + \Delta\alpha_j\, y_j\, K_{jk}\big)$$

- In words: after two multipliers change, every sample's gradient moves by a term from kernel row $i$ and a term from kernel row $j$.
- That is a simple way to update the gradient. With $P$ processes the complexity comes down significantly.

### Connection to Amdahl's law

- This has a connection to Amdahl's law. What percentage of the execution can be made sequential?
- With 8 processes, or 8 GPUs, the speedup will not be 8 times. It depends on the amount of work that is sequential.

### The parallelism profile

| Component | Complexity | Parallel potential |
| --- | --- | --- |
| Kernel matrix | $O(n^2 D)$ | High: independent $T \times T$ tiles |
| Kernel rows and gradient update | $O(nD) + O(n)$ | High: split over the samples |
| SMO outer loop | iterations $\times\ O(nD)$ | Low: sequential, so it needs caching |
| Cascade (partitions) | per partition | Medium: a tree of merges |

- SVM training combines data-level parallelism (kernel tiles, gradient updates) with task-level parallelism (partitions in a cascade).
- The challenge with the kernel matrix is memory. If the data set is very large, it becomes a big challenge.

## Caching Kernel Rows

- Although the logical kernel matrix might contain billions of entries, SMO needs only two kernel rows for a typical gradient update, not the entire matrix.
- It calculates the rows when required and retains the frequently used rows. That is the principle of caching.
- Cache capacity is the cache size divided by the size of a row. $S$ is the number of bytes to store one value (FP32 needs 4 bytes) and $n$ is the number of training samples.

$$R = \frac{M_{\mathrm{cache}}}{S\,n} \ \text{rows}, \qquad C_{\mathrm{iter}} = 2\,(1 - h)\,n\,D$$

- In words: the cache holds $R$ rows. Each iteration reads two rows, and only the fraction $(1 - h)$ that miss must be recomputed at $nD$ operations each.
- The cache hit rate $h$ is critical: the right data has to be present in the cache for the computation.

### Worked example, step by step

1. $n = 10^{5}$ samples, $D = 100$ features, FP32.
2. One row is $10^{5} \times 4$ bytes $= 0.4$ MB.
3. A 4 GB cache holds $4\ \text{GB} / 0.4\ \text{MB} = 10{,}000$ rows, which is 10% of the $10^{5}$ rows.
4. With no cache every iteration recomputes two rows: $2 \times 10^{5} \times 10^{2} = 2 \times 10^{7}$ operations.
5. With a hit rate of $h = 0.9$ this drops to $2 \times 10^{6}$, plus $2hn = 1.8 \times 10^{5}$ reads of cached values.

### Least recently used

- SMO checks for a specific row. If it is in the cache there is no problem.
- If it is not in the cache, evict the least recently used row (LRU) and bring the new one in.
- Say the cache holds rows 1, 3 and 5, but row 8 is needed, and row 5 is the least recently used. The cache becomes 1, 3 and 8. Row 8 comes in and row 5 is eliminated.
- LRU ensures that the row thrown out is the one that has been least used recently. Cache management becomes very important.

<Infographic
  src="/img/bits-mlso-m/s6-lru-strip.png"
  alt='Three frames of a three-row cache: holding rows 1, 3 and 5; row 8 requested and missing; then row 5 evicted so the cache holds 1, 3 and 8.'
  caption="Where to look: 1. the top frame holds three rows. 2. the red row is the least recently used. 3. the bottom frame has swapped it for row 8."
/>

<Infographic
  src="/img/bits-mlso-m/s6-cache-hit-miss-lru.png"
  alt='A decision flow: SMO needs a row, checks the cache; a hit reads the row at cost n reads, a miss computes the row at cost n times d and evicts the least recently used row. Below, four rows ordered from most recent to evicted next.'
  caption="Where to look: 1. the green branch is a hit. 2. the red branch is a miss that costs n times d. 3. the row strip is the LRU order."
/>

```python
from collections import OrderedDict

import numpy as np


class LruRows:
    def __init__(self, capacity):
        self.capacity = capacity
        self.rows = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, i):
        if i in self.rows:
            self.hits += 1
            self.rows.move_to_end(i)
            return True
        self.misses += 1
        if len(self.rows) >= self.capacity:
            self.rows.popitem(last=False)
        self.rows[i] = True
        return False


cache = LruRows(3)
for r in [1, 3, 5]:
    cache.get(r)
print("holding:", list(cache.rows))
cache.get(8)
print("after asking for row 8:", list(cache.rows), "(row 1 was used longest ago in this order)")

cache = LruRows(3)
for r in [1, 3, 5, 1, 3]:
    cache.get(r)
cache.get(8)
print("after using 1 and 3 again, asking for row 8:", list(cache.rows), "(row 5 evicted)")

rng = np.random.default_rng(0)
n, rows = 10_000, 1000
uniform = rng.integers(0, n, 60_000)
near_margin = rng.choice(n, size=300, replace=False)
skewed = np.where(rng.random(60_000) < 0.9, rng.choice(near_margin, 60_000), rng.integers(0, n, 60_000))
for name, seq in [("uniform", uniform), ("skewed to a few rows near the margin", skewed)]:
    c = LruRows(rows)
    for i in seq:
        c.get(int(i))
    print(f"{name}: cache of {rows} rows = {rows / n:.0%} of {n}, hit rate {c.hits / (c.hits + c.misses):.2f}")

nrows, d = 10**5, 100
print("one FP32 row:", nrows * 4 / 1e6, "MB; 4 GB holds", int(4e9 / (nrows * 4)), "rows")
for h in (0.0, 0.9):
    print(f"h = {h}: recomputation {2 * (1 - h) * nrows * d:.1e}, cached reads {2 * h * nrows:.1e}")
```

Output:

```text
holding: [1, 3, 5]
after asking for row 8: [3, 5, 8] (row 1 was used longest ago in this order)
after using 1 and 3 again, asking for row 8: [1, 3, 8] (row 5 evicted)
uniform: cache of 1000 rows = 10% of 10000, hit rate 0.10
skewed to a few rows near the margin: cache of 1000 rows = 10% of 10000, hit rate 0.90
one FP32 row: 0.4 MB; 4 GB holds 10000 rows
h = 0.0: recomputation 2.0e+07, cached reads 0.0e+00
h = 0.9: recomputation 2.0e+06, cached reads 1.8e+05
```

**Reading the output.**

- The class example gives the cache 1, 3, 8 with row 5 evicted, when rows 1 and 3 were used again after 5.
- With the same 10% cache, random row requests give a hit rate of 0.10. When 90% of the requests fall on a few hundred rows near the margin, the hit rate is 0.90.
- The sizes match the example: 0.4 MB per row, 10,000 rows in 4 GB, and $2 \times 10^{7}$ falling to $2 \times 10^{6}$ operations.

**Line by line.**

- `OrderedDict.move_to_end` marks a row as just used, and `popitem(last=False)` removes the oldest.
- A cache is not magic: it works because SMO keeps coming back to the few $\alpha_i$ near the margin.

:::note From the slides
- Solvers also shrink the problem by setting aside samples whose $\alpha_i$ has settled at 0 or $C$. That shortens every row and raises the hit rate.
:::

## Cascade SVM

- Can the work be partitioned? Partition the training data and train each part individually. Take data 1, data 2, data 3 and data 4.
- Then consolidate. The support vectors trained on data 1 are joined (unioned) with those of data 2. The same happens for data 3 and 4, and in the final layer there is a union of everything.
- The advantage: cascading reduces the data in the computation, and it can easily be distributed.
- Take $P = 16$: 16 partitions because there are 16 processes. The kernel cost of the whole problem is $n^2 D$.
- With $10^{6}$ samples and 100 features, $n^2 D = 10^{14}$. Divide the $10^{6}$ samples among 16 processors: $10^{6}/16$ is roughly 62,500.
- Then $62{,}500^2 \times 100 \approx 3.9 \times 10^{11}$ per partition.
- The 16 become 8, the 8 become 4, the 4 become 2 and the 2 become 1. The depth keeps increasing.
- The kernel work is reduced by $P^2$ per partition.

$$T_{\mathrm{cascade}} \approx \left(\frac{n}{P}\right)^{2} D + \sum_{l=1}^{\log_2 P} \left(2\,n_{\mathrm{SV},l}\right)^{2} D$$

- In words: the first layer costs one partition's kernel, and each merge layer trains on the support vectors of two partners.

<Infographic
  src="/img/bits-mlso-m/s6-cascade-tree.png"
  alt='Four SVMs on partitions D1 to D4 feed two merge SVMs and a final SVM, with a dashed red feedback arrow from the final SVM back to the first layer.'
  caption="Where to look: 1. the top row trains in parallel. 2. each merge takes the union of two support-vector sets. 3. the dashed arrow feeds the final support vectors back."
/>

<Infographic
  src="/img/bits-mlso-m/s6-cascade-cost-bars.png"
  alt='Log-scale bars for kernel cost: full kernel 10 to the 14, one partition 3.9 times 10 to the 11, one layer-2 SVM 1.6 times 10 to the 10.'
  caption="Where to look: 1. the red bar is the full problem. 2. the blue bar is one first-layer partition. 3. the green bar is a merge layer, cheap by comparison."
/>

```python
n, d, p = 10**6, 100, 16
full = n * n * d
part = (n / p) ** 2 * d
print(f"full kernel work   : {full:.2e}")
print(f"one partition      : {part:.2e}  ({full / part:.0f}x less)")
print(f"all {p} together     : {p * part:.2e}  ({full / (p * part):.0f}x less in total)")
layers, parts = [], p
while parts >= 1:
    layers.append(parts)
    parts //= 2
print("layers (SVMs per layer):", layers)
for sv in (0.1, 0.5):
    size = 2 * sv * n / p
    print(f"SV fraction {sv:.0%}: a layer-2 SVM sees {size:,.0f} samples, cost {size ** 2 * d:.1e}")
```

Output:

```text
full kernel work   : 1.00e+14
one partition      : 3.91e+11  (256x less)
all 16 together     : 6.25e+12  (16x less in total)
layers (SVMs per layer): [16, 8, 4, 2, 1]
SV fraction 10%: a layer-2 SVM sees 12,500 samples, cost 1.6e+10
SV fraction 50%: a layer-2 SVM sees 62,500 samples, cost 3.9e+11
```

**Reading the output.**

- One partition costs $3.9 \times 10^{11}$, which is $P^2 = 256$ times less than the full kernel. All 16 together cost $6.25 \times 10^{12}$, $P = 16$ times less in total.
- With 10% support vectors a layer-2 SVM sees 12,500 samples and costs $1.6 \times 10^{10}$. With 50% it sees 62,500 samples and costs as much as layer 1.
- Cascades pay off only when support vectors are few.

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.svm import SVC

x, y = make_classification(n_samples=3000, n_features=20, n_informative=10, class_sep=1.2, flip_y=0.05, random_state=0)
xtr, ytr, xte, yte = x[:2400], y[:2400], x[2400:], y[2400:]
full = SVC(kernel="rbf", gamma=0.05, C=1.0).fit(xtr, ytr)
print(f"one SVM on {len(xtr)} samples: {len(full.support_)} support vectors ({len(full.support_) / len(xtr):.0%}), test accuracy {full.score(xte, yte):.3f}")

parts = np.array_split(np.arange(len(xtr)), 4)
level1 = []
for idx in parts:
    m = SVC(kernel="rbf", gamma=0.05, C=1.0).fit(xtr[idx], ytr[idx])
    level1.append(idx[m.support_])
    print(f"  partition of {len(idx)}: {len(m.support_)} support vectors")
level2 = []
for a, b in [(0, 1), (2, 3)]:
    idx = np.concatenate([level1[a], level1[b]])
    m = SVC(kernel="rbf", gamma=0.05, C=1.0).fit(xtr[idx], ytr[idx])
    level2.append(idx[m.support_])
    print(f"  merge of {len(idx)}: {len(m.support_)} support vectors")
idx = np.concatenate(level2)
final = SVC(kernel="rbf", gamma=0.05, C=1.0).fit(xtr[idx], ytr[idx])
print(f"final SVM trained on {len(idx)} samples: test accuracy {final.score(xte, yte):.3f}")

def rff(x, dim, gamma, seed):
    r = np.random.default_rng(seed)
    w = r.normal(0, np.sqrt(2 * gamma), (x.shape[1], dim))
    b = r.uniform(0, 2 * np.pi, dim)
    return np.sqrt(2 / dim) * np.cos(x @ w + b)

for dim in (100, 1000, 10000):
    z = rff(xte[:150], dim, 0.05, seed=3)
    approx = z @ z.T
    exact = np.exp(-0.05 * ((xte[:150, None, :] - xte[None, :150, :]) ** 2).sum(-1))
    print(f"D = {dim:>5}: mean absolute error of the kernel {np.abs(approx - exact).mean():.4f}")
```

Output:

```text
one SVM on 2400 samples: 1562 support vectors (65%), test accuracy 0.927
  partition of 600: 527 support vectors
  partition of 600: 524 support vectors
  partition of 600: 522 support vectors
  partition of 600: 528 support vectors
  merge of 1051: 926 support vectors
  merge of 1050: 912 support vectors
final SVM trained on 1838 samples: test accuracy 0.928
D =   100: mean absolute error of the kernel 0.0787
D =  1000: mean absolute error of the kernel 0.0250
D = 10000: mean absolute error of the kernel 0.0080
```

**Reading the output.**

- The surprise: on this noisy data 65% of the samples are support vectors, so the cascade trains its final SVM on 1,838 of 2,400 samples and saves only about a quarter. The accuracy is the same (0.927 and 0.928).
- A cascade is exact only in the sense that it ends at the same kind of solution. The saving depends on how many support vectors there are.
- The random-feature error falls from 0.0787 to 0.0250 to 0.0080 as $D$ grows 10 times each step: about $1/\sqrt{10}$ per step, which is the $1/\sqrt{D}$ rule.

**Line by line.**

- `idx[m.support_]` maps a model's support-vector positions back to the original sample numbers, so only those rows travel up the tree.
- `rff` draws its random waves from a seed. Every worker must use the same seed, otherwise their features would not be comparable.

:::note From the slides
- Partition the data randomly, or stratified by class, so each part sees the same class mix and yields a similar number of support vectors.
- Only support vectors move up the tree, $n_{\mathrm{SV},l}\,D$ values per merge, never the full $n D$ data.
- Feeding the final support vectors back to layer 1 and repeating reaches the global optimum, usually in a few passes.
:::

- Caching and cascade SVM are two different ideas. Caching depends on the hit rate. Cascade is all about partitioning the data. Both preserve the kernel formulation.

## Random Fourier Features

- Can we avoid comparing every sample with every other sample? That is where random Fourier features come in.
- They approximate the RBF kernel with a finite-dimensional feature map. Then a linear model is trained in that transformed space.

$$z(x) = \sqrt{\frac{2}{D}}\,\big[\cos(\omega_1^{\top}x + b_1),\ \dots,\ \cos(\omega_D^{\top}x + b_D)\big], \qquad z(x)^{\top} z(x') \approx K(x, x')$$

- In words: pass each sample through $D$ random cosines. The dot product of two such vectors approximates the kernel of the two samples.
- $D$ is the number of random features. The map is a sinusoidal function.
- After the map, train a linear SVM. The training step is a stochastic subgradient step, and the weight is updated with a regularisation term $\lambda$.

<Infographic
  src="/img/bits-mlso-m/s6-random-features-pipeline.png"
  alt='A pipeline of five boxes: x in R to the d, omega transpose x plus b, cosine, z of x in R to the D, then a linear SVM.'
  caption="Where to look: 1. the sample enters on the left. 2. random projections and a cosine make the features. 3. a plain linear SVM finishes."
/>

### Worked example, step by step

1. 1 million records and 100 features. The exact kernel costs $n^2 D$.
2. $n^2 = 10^{12}$. Times 100 features: $10^{14}$.
3. With $D = 1000$ random features, the cost is $n \cdot D \cdot d = 10^{6} \times 10^{3} \times 10^{2} = 10^{11}$. That is 1,000 times less compute.
4. Memory: the exact matrix needs 8 terabytes, but the random-feature matrix needs only $4\,n D = 4$ GB. That is 2,000 times less.
5. The best part: the scaling is linear, not quadratic.

:::note Correction
- The recording says "capital $D = 100$" for the random-feature count. The numbers it quotes ($10^{11}$ operations, 4 GB) belong to $D = 1000$.
:::

- Parallelism comes from kernel tiles or from data-parallel stochastic gradient descent. With random features it is easily parallel over samples.
- How do you set $D$? It is a hyperparameter, and a little experimentation is needed.
- With simple random features it is possible not to get 100% accuracy, but a good percentage of accuracy, with linear scaling.
- If the validation accuracy is insufficient, increase $D$.
- The error scales as $1/\sqrt{D}$: about 0.100 at $D = 100$, 0.032 at 1,000 and 0.010 at 10,000 (illustrative values from the deck).
- An alternative is the Nyström method, which builds a low-rank approximation of $K$ from sampled columns.

## Exact Kernel, Cascade or Random Features

- Take one million samples, 100 features, an exact kernel on FP32, with 8 GPUs of 80 GB each at 20 TFLOP/s. A kernel entry by GEMM costs $2D$ operations.
- Exact kernel: 4 TB of FP32. Total GPU memory is $8 \times 80 = 640$ GB, so it is 6.25 times too large.
- Time to compute: $\frac{n(n+1)}{2} \cdot 2D / (8 \times 2 \times 10^{13}) \approx 0.63$ s. Compute is not the problem; memory is, so rows would be recomputed on every SMO pass.
- Cascade of 16: a partition is $62{,}500^2 \times 4$ bytes $= 15.6$ GB. Two per GPU is 31.3 GB, which fits.
- Random features with $D = 2000$: $n D \times 4$ bytes $= 8$ GB, which fits on one GPU. Building the features costs $2nDd = 4 \times 10^{11}$ operations, about 0.02 s, and an SGD epoch only $2nD = 4 \times 10^{9}$.

<Infographic
  src="/img/bits-mlso-m/s6-memory-needed-bars.png"
  alt='Log-scale bars of memory needed: exact kernel 4 TB, all 8 GPUs 640 GB, cascade per GPU 31.3 GB, random features 8 GB.'
  caption="Where to look: 1. only the red bar passes the grey 640 GB line. 2. the cascade bar and the random-feature bar both fit."
/>

- Whether to choose cascade or random features depends on how accurate the kernel has to be. It is an engineering design decision at the end of the day.
- If the exact RBF kernel is a requirement, consider cascade, with appropriate feedback and memory planning.
- If an approximation is acceptable, random features become attractive.
- Accuracy, training time and inference requirements decide the optimal method.

<Infographic
  src="/img/bits-mlso-m/s6-exact-or-random-decision.png"
  alt='A decision: Need exact-kernel accuracy? yes leads to cascade SVM, no leads to random features.'
  caption="Where to look: 1. the question at the top. 2. yes branches to cascade. 3. no branches to random features."
/>

## SVM in Summary

- Support vector machines are embarrassingly parallel as far as the kernel is concerned.
- The biggest challenge lies in memory management. The memory grows quadratically, and that is what has to be managed.
- SVMs are best used when there is a large number of features and fewer training samples: the cost is $n^2 D$, so it is quadratic in the samples but only linear in the features.

## Common mistakes

- **Expecting 8 GPUs to give 8 times.** SMO's outer loop is sequential, so Amdahl's law caps the gain.
- **Expecting any cache to help.** The hit rate depends on the access pattern: 10% of rows cached gave 0.10 on random requests and 0.90 on skewed ones.
- **Using a cascade on data with many support vectors.** If 50% or more of the samples are support vectors every merge layer costs as much as layer 1.
- **Giving each worker its own random seed for random features.** The features then differ between workers and cannot be combined.

## Practice questions

:::note Added for this site
- The class had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> How many kernel rows fit in a 4 GB cache for $n = 10^{5}$ in FP32?</summary>

- One row is $10^{5} \times 4 = 0.4$ MB.
- $4\ \text{GB} / 0.4\ \text{MB} = 10{,}000$ rows, 10% of the data.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> The cache holds rows 1, 3 and 5, with 5 least recently used. Row 8 is needed. What is in the cache afterwards?</summary>

- Row 5 is evicted: the cache holds rows 1, 3 and 8.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> $n = 10^{5}$, $D = 100$, $h = 0.9$. How many operations does recomputation need per iteration, and how many without a cache?</summary>

- Without a cache: $2 \times 10^{5} \times 100 = 2 \times 10^{7}$.
- With $h = 0.9$: $2 \times 0.1 \times 10^{5} \times 100 = 2 \times 10^{6}$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Cascade with $n = 10^{6}$, $D = 100$, $P = 16$. How much less kernel work does one partition do than the full problem?</summary>

- Full: $10^{14}$. One partition: $(62{,}500)^2 \times 100 = 3.9 \times 10^{11}$.
- That is $P^2 = 256$ times less per partition.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Compare exact kernel and random features ($D = 1000$) for $10^{6}$ samples and 100 features.</summary>

- Compute: $10^{14}$ against $10^{11}$, 1,000 times less.
- Memory: 8 TB against 4 GB, 2,000 times less.
- The price is a small loss of accuracy.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> When would you choose a cascade over random features, and when would the cascade be a poor choice?</summary>

- Choose a cascade when the exact RBF kernel is required, with feedback and memory planning.
- It is poor when a large share of the samples are support vectors, because each merge then costs as much as layer 1.

</details>

## Go deeper

- Graf, Cosatto, Bottou, Durdanovic and Vapnik, "Parallel support vector machines: the cascade SVM", NIPS 2005.
- Rahimi and Recht, "Random features for large-scale kernel machines", NIPS 2007.
- Chang and Lin, "LIBSVM: a library for support vector machines", 2011, for kernel-row caching.

## Check yourself

- I can explain why SMO is sequential and where its parallel work sits.
- I can compute a cache's capacity and the effect of the hit rate.
- I can cost a cascade and a random-feature SVM for a million samples.
- I can choose between them from the accuracy requirement.

## Where to go next

- Next: [Gradient Descent and the Learning Rate](/docs/bits/mlso-madhusudhanan/session-6/gradient-descent-learning-rate).
- Related: [Parallel trees and forests](/docs/bits/mlso-madhusudhanan/session-4/work-span-brent), another place where independent pieces are joined by one reduction.
