---
id: bits-mlso-s5-forests-inference-and-boosting
title: "Parallel Trees and Forests: forests at scale, inference and boosting"
sidebar_label: "3 · Forests and boosting"
sidebar_position: 3
slug: /bits/ml-system-optimization/session-5/forests-inference-and-boosting
description: "Four ways to parallelise a forest, Poisson bootstrap weights, feature subsampling, planning a 500-tree forest, replicate versus shard, oblivious trees for fast inference, out-of-bag error in parallel, forests versus boosting and the combined cost model."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Trees in a forest are independent, so a forest parallelises across trees almost for free if the data is replicated; boosting trees depend on one another, so parallelism lives only inside each tree.

:::note Source and status
- This chapter follows deck 5 only, slides 15 to 26. There is no recording for this session yet.
- It will be rebuilt in class order when the recording is available.
- All seven code blocks were run with Python 3, numpy and scikit-learn. Printed numbers equal the deck's worked numbers; the out-of-bag block uses a synthetic data set generated for this page.
- All timings and throughputs are model-based estimates from the given assumptions, not measured hardware performance.
:::

:::note Added for this site
- The Poisson-versus-true-bootstrap simulation, the real-tree out-of-bag reduction on synthetic data and the search for the 50 percent efficiency point in code are additions.
:::

:::tip Before you start
- Read [Parallel tree building](/docs/bits/ml-system-optimization/session-5/parallel-tree-building) for histograms, all-reduce and level-wise growth.
- Read [Before you start](/docs/bits/ml-system-optimization/session-5/before-you-start) for bootstrap and out-of-bag rows.
- Reading time: about 60 minutes, plus 6 minutes to run the code.
- After this chapter you can:
  - name the four levels of forest parallelism and what each communicates;
  - draw a bootstrap with Poisson weights and say why it needs no data copy;
  - plan a 500-tree forest on a cluster and find where efficiency is lost;
  - choose replicate or shard from the memory and traffic formulas;
  - explain oblivious trees and compute CPU versus GPU inference time;
  - compute out-of-bag error as one reduction;
  - explain why boosting stops scaling near 21 workers in the worked example.
:::

## In 30 seconds

- A random forest is a committee of trees that never talk to each other while training.
- Give each tree to a different worker and nobody waits.
- Everyday example: 500 students each write an exam paper on their own; the marks are combined at the end.
- Boosting is different: each tree is fitted to what the previous trees got wrong.
- Analogy: a forest is an assembly of independent painters; boosting is one painting passed from hand to hand.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Forest | Many independent trees whose votes are combined | 500 trees |
| Poisson weight | A random copy count for a sample, mean 1 | Weight 0, 1, 2, ... |
| Out-of-bag (OOB) | Samples a given tree never saw | About 36.8 percent of rows |
| Feature subsampling | Try only $m$ features per split | $m = \sqrt{400} = 20$ |
| Replicate | Every node holds the full data | 1.6 GB per node |
| Shard | Each node holds a slice | 1/4 of the data per node |
| Oblivious tree | Every node of a level shares one test | 3 tests describe a depth-3 tree |
| Warp efficiency | Useful steps over steps a warp waits | 8 of 12 = 66.7 percent |
| Boosting | Trees fitted in sequence to residuals | $F_m = F_{m-1} + \nu h_m$ |

## Four ways to parallelise a forest

- Maximum useful parallelism at each level:

$$P_{\text{tree}} \le T, \qquad P_{\text{node}} \le 2^\ell, \qquad P_{\text{feat}} \le m \approx \sqrt{d}$$

$$P_{\text{hybrid}} = P_{\text{tree}} \times P_{\text{inside}}$$

- Definitions:
  - $T$: trees in the forest.
  - $2^\ell$: nodes open at level $\ell$.
  - $m$: features tried per split, about $\sqrt{d}$ in random forests; $d$: total features.
  - $P_{\text{inside}}$: workers used inside one tree (node-, feature- or data-level).
- **In words:** each level of the forest has its own ceiling on useful workers, and a hybrid multiplies two of them.
- Typical hybrid: trees across cluster nodes (no communication while training), node- or data-level parallelism across the cores or GPU inside each node.
- Example: on an 8-node by 16-core cluster, trees across 8 nodes times subtrees across 16 cores per node gives $P_{\text{hybrid}} = 8 \times 16 = 128$.
  - Node 1 trains trees 1 to 250 and node 2 trains trees 251 to 500, each core handling subtrees.
  - Feature-level parallelism is weak here: $d = 400$ gives $m = 20$.
- Comparison:

| Level | Limit | Communication | Memory per worker |
| --- | --- | --- | --- |
| Tree | $T$ | None until vote | Whole dataset |
| Node | Open nodes | Sample index lists | Node's samples |
| Feature | $m \approx \sqrt{d}$ | Best-split reduce | All rows, $m$ columns |
| Data | $n/P$ rows | Histogram all-reduce | $n/P$ rows |

- Each row is one way to cut the forest.
  - Tree-level is the cheapest to communicate but the most expensive in memory, since every worker needs all the data.
  - Data-level is the reverse.
  - Node- and feature-level sit in between and are limited by the shape of each tree.
- Forests parallelise at four levels; hybrids multiply them.

## Bootstrap via Poisson weights

- The count $K_i$ of sample $i$ in a size-$n$ bootstrap tends to Poisson(1):

$$P(K_i = k) = \binom{n}{k}\left(\frac{1}{n}\right)^{k}\left(1 - \frac{1}{n}\right)^{n-k} \ \xrightarrow{\,n\to\infty\,}\ \frac{e^{-1}}{k!}$$

- Definitions:
  - $K_i$: copies of sample $i$ in one bootstrap; $k = 0, 1, 2, \dots$.
  - $n$ draws, each picking sample $i$ with probability $1/n$.
  - The limit is the Poisson pmf (probability mass function) with mean 1.
- **In words:** each sample's number of copies is a binomial that settles to a Poisson with mean 1.
- Each worker draws an independent Poisson(1) weight per sample from its own seed and uses it inside the histograms (Oza and Russell, 2001):
  - no data copy;
  - no coordination;
  - it works on sharded data.
- Memory:

$$M_{\text{bootstrap}}: \quad n\,d\,s \text{ bytes (copy)} \ \to\ n \text{ bytes (weights)}$$

- Definitions: $s$ is bytes per feature value; a one-byte weight holds counts up to 255, and $P(K_i > 9) < 10^{-6}$.
- **In words:** a weight per row replaces a copy of the whole data matrix.
- Per-tree bootstrap memory for $n = 10^6$, $d = 400$, FP32: row copy $10^6 \times 400 \times 4$ B $= 1.6$ GB, weights $10^6 \times 1$ B $= 1$ MB (1600 times less).
- Probability that a sample receives weight $k$:
  - 36.8 percent get weight 0: the out-of-bag set ($P(0) = e^{-1}$);
  - 36.8 percent weight 1, 18.4 percent weight 2, 6.1 percent weight 3;
  - the mean weight is 1, so the expected bootstrap size is still $n$.
- Each worker turns its own seed into a Poisson(1) weight vector over the same rows (seed 1 gives tree 1's weights, seed 2 tree 2's, and so on); zeros are that tree's out-of-bag samples.
- Poisson weights give every worker its own bootstrap without copying data.

<Infographic src="/img/bits-mlso/s5-forests-poisson-weights.png" alt="Bar chart of the probability that a sample receives weight k: 0.368, 0.368, 0.184, 0.061, 0.015, 0.003 for k = 0 to 5, with k = 0 highlighted" caption="Probability that a sample receives each weight k. The red bar at k = 0 is the out-of-bag set." />

### Code you can run: Poisson weights against a true bootstrap

The block compares Poisson draws with a real bootstrap on one million rows and prints the memory saving.

```python
import math
import numpy as np

n = 10**6
rng = np.random.default_rng(1)
w = rng.poisson(1.0, n)
exact = np.bincount(rng.integers(0, n, n), minlength=n)
for k in range(5):
    p = math.exp(-1) / math.factorial(k)
    print("k=%d theory %.4f  poisson draw %.4f  true bootstrap %.4f" % (k, p, (w == k).mean(), (exact == k).mean()))
print("out-of-bag share %.4f, distinct share %.4f (1 - e^-1 = %.4f)" % ((w == 0).mean(), (w > 0).mean(), 1 - math.exp(-1)))
print("mean weight %.4f, bootstrap size %d" % (w.mean(), w.sum()))
tail = 1 - sum(math.exp(-1) / math.factorial(k) for k in range(10))
print("P(K > 9) = %.2e, max weight seen %d" % (tail, w.max()))
d, s = 400, 4
print("row copy %.1f GB, weights %.0f MB, ratio %.0fx" % (n * d * s / 1e9, n / 1e6, n * d * s / n))
```

**Reading the output**

- For $k = 0$ the theory gives 0.3679, Poisson draws 0.3677 and the true bootstrap 0.3681: all agree to three decimals.
- The same agreement holds for $k = 1$ to 4 (0.1839 at $k = 2$, 0.0613 at $k = 3$).
- Out-of-bag share is 0.3677 and distinct share 0.6323, matching $1 - e^{-1} = 0.6321$.
- The mean weight is 1.0003, so the bootstrap size is 1 000 295, about $n$ but not exactly $n$.
- $P(K > 9) = 1.11 \times 10^{-7}$ is below $10^{-6}$, and the largest weight seen was 9, so a one-byte weight is ample.
- Memory: 1.6 GB against 1 MB, 1600 times less.
- Failure case: Poisson bootstrap sizes vary a little between trees (here 295 rows over); with a true bootstrap the size is exactly $n$.

**Line by line**

- `rng.poisson(1.0, n)` draws one weight per row with no coordination between workers.
- `np.bincount(rng.integers(0, n, n), ...)` counts copies in a real bootstrap for comparison.

## What feature subsampling saves

- Per node the scan touches $m$ features instead of $d$, over the about $0.632\,n$ distinct samples with nonzero weight:

$$C_{\text{tree}} \approx \kappa \cdot 0.632\,n \cdot m \cdot h$$

- Definitions:
  - $\kappa$: time per sample-feature update.
  - $0.632\,n$: distinct samples in a bootstrap ($1 - e^{-1}$).
  - $m$: features tried per split; $h$: depth.
- **In words:** the cost is the number of distinct samples times the features tried times the levels.
- The saving:

$$\frac{C_{\text{tree}}(d)}{C_{\text{tree}}(m)} = \frac{d}{m} = \sqrt{d} \qquad (m = \sqrt{d})$$

- $d = 400$ gives 20 times less work per tree, but also less feature-level parallelism.
- 500 trees, $n = 10^6$, $d = 400$, $h = 20$, $\kappa = 2$ ns:
  - all features ($m = 400$): 5056 s;
  - $m = \sqrt{d} = 20$: 253 s;
  - serial training time of the whole forest, a 20 times saving before any parallelism.
- One tree:

$$C_{\text{tree}} = 2\ \text{ns} \times 632{,}000 \times 20 \times 20 = 0.506\ \text{s}$$

- The forest: $500 \times 0.506 = 252.8$ s.
- Subsampling to $\sqrt{d}$ features makes each tree $\sqrt{d}$ times cheaper.
- Each node draws its own $m = 20$ of the $d = 400$ features, a fresh random subset at every node.
  - Each scan reads 1/20 of the columns.
  - Different trees split on different features, which decorrelates them.
- Cost and correlation:

| $m$ per split | Cost | Tree correlation |
| --- | --- | --- |
| small ($\sqrt{d}$) | low | low: diverse trees |
| large ($d$) | high | high: similar trees |

- Common defaults (Breiman, 2001): $m = \sqrt{d}$ for classification and $d/3$ for regression.
- Smaller $m$ is both cheaper and lowers the correlation $\rho$ in the forest variance.

## Worked problem: planning a 500-tree forest

- Given (assumed):
  - $T = 500$ trees, $n = 10^6$, $d = 400$ FP32 features, $m = \sqrt{d} = 20$, depth $h = 20$, $\kappa = 2$ ns.
  - Cluster: 8 nodes by 16 cores $= 128$ workers, tree-level parallelism.
  - Data replicated to every node: pipelined broadcast at 10 GB/s.
  - Per core: Poisson weights (1 B per sample), sample indices (4 B per sample).
- Find:
  - (a) time per tree and serial forest time;
  - (b) rounds and training time;
  - (c) total time, speedup, efficiency;
  - (d) where the efficiency is lost;
  - (e) trees that can be added at no cost;
  - (f) memory per node.

### Solution

1. **(a)** $C_{\text{tree}} = 0.506$ s; serial $= 500 \times 0.506 = 252.8$ s.
2. **(b)** Rounds:

$$\left\lceil \frac{500}{128} \right\rceil = 4 \text{ rounds} \ \Rightarrow\ 4 \times 0.506 = 2.02\ \text{s}$$

   - $\lceil\cdot\rceil$: a partly filled round still takes a full tree time.
   - Round 4 trains $500 - 384 = 116$ trees: 12 workers idle.
   - **In words:** you pay for full rounds, so the last half-empty round wastes workers.
3. **(c)** Broadcast $10^6 \times 400 \times 4$ B $= 1.6$ GB at 10 GB/s is about 0.16 s, so the total is 2.18 s.
   - $S = 252.8 / 2.18 = 116$ and $E = S/128 = 90.5$ percent.
4. **(d)** The efficiency splits into two factors:

$$E = \underbrace{\frac{500}{512}}_{97.7\%} \times \underbrace{\frac{2.02}{2.18}}_{92.7\%} = 90.5\%$$

   - 500/512: useful share of the 4 full rounds.
   - 2.02/2.18: training share of the total time.
   - **In words:** efficiency is lost to the half-empty last round and to the broadcast.
5. **(e)** 4 rounds hold 512 trees: 12 more trees are free.
6. **(f)** Memory per node: $1.6$ GB $+ 16 \times (1\ \text{MB} + 4\ \text{MB}) \approx 1.68$ GB.
- Timeline: a 0.16 s broadcast, then 4 rounds of 0.506 s each; round 4 trains 116 trees.
- **Answer (idealised model):** 2.18 s, speedup 116; losses from the last round and the broadcast.
- The model assumes equal tree times, no stragglers and data that fits in memory.

### Code you can run: the forest plan

The block recomputes the saving from subsampling and parts (a) to (f).

```python
import math

kappa, n, d, h, T = 2e-9, 10**6, 400, 20, 500
m = int(math.sqrt(d))
c_all = kappa * 0.632 * n * d * h
c_sub = kappa * 0.632 * n * m * h
print("m = %d: tree all features %.2f s, sqrt(d) features %.3f s, ratio %.0f" % (m, c_all, c_sub, c_all / c_sub))
print("forest serial: all %.0f s, sqrt(d) %.1f s" % (T * c_all, T * c_sub))

workers, bw = 8 * 16, 10e9
rounds = math.ceil(T / workers)
train = rounds * c_sub
bcast = n * d * 4 / bw
total = bcast + train
speed = T * c_sub / total
print("rounds %d, last round trains %d trees, idle workers %d" % (rounds, T - (rounds - 1) * workers, rounds * workers - T))
print("train %.2f s, broadcast %.2f s, total %.2f s" % (train, bcast, total))
print("speedup %.0f, efficiency %.1f%%" % (speed, 100 * speed / workers))
print("factors: %.1f%% x %.1f%%" % (100 * T / (rounds * workers), 100 * train / total))
print("free trees:", rounds * workers - T)
mem = n * d * 4 + 16 * (n * 1 + n * 4)
print("memory per node %.2f GB" % (mem / 1e9))
print("hybrid: 8 nodes x 16 cores =", 8 * 16, "; feature level limit m =", m)
print("replicate 1.6 GB once vs shard 1 MB x 20 levels x 500 trees = %.0f GB" % (1e6 * 20 * 500 / 1e9))
```

**Reading the output**

- $m = 20$: all features cost 10.11 s per tree and subsampled 0.506 s, a ratio of 20; the forest is 5056 s against 252.8 s.
- 4 rounds; the last trains 116 trees, so 12 workers idle.
- Train 2.02 s, broadcast 0.16 s, total 2.18 s; speedup 116 and efficiency 90.5 percent.
- The factors are 97.7 percent times 92.7 percent.
- 12 trees are free; memory per node is 1.68 GB.
- The last line compares the broadcast with sharding: 10 GB of histograms against 1.6 GB sent once.
- Failure case: if tree times differ (stragglers), the real round time is the slowest tree, not 0.506 s, and the efficiency falls below 90.5 percent.

**Line by line**

- `rounds * workers - T` is the number of idle slots in the last round.
- `n * 1 + n * 4` is the Poisson weight byte plus the 4-byte index per sample, per core.

## Replicate or shard the data

- Replicate: one broadcast, then silence.

$$T_{\text{bcast}} \approx \frac{D}{B} + \alpha \log_2 N$$

- Definitions:
  - $D$: dataset size in bytes; $B$: link bandwidth.
  - $\alpha$: per-message latency; $N$: nodes.
  - $\log_2 N$: steps of a broadcast tree, with the data pipelined through it.
- **In words:** the data size over the bandwidth, plus a few latency steps.
- Shard: traffic in every tree.

$$V_{\text{shard}} \approx T \sum_{\ell=0}^{h-1} V_h(\ell)$$

- $T$: trees; $h$: depth; $V_h(\ell)$: histogram all-reduce volume of level $\ell$ (from the row-partitioning formula).
- **In words:** every level of every tree sends a histogram.
- The memory rule:

$$\text{replicate if } D \le M_{\text{node}} - M_{\text{work}}, \text{ else shard}$$

- $M_{\text{node}}$: memory of one node; $M_{\text{work}}$: memory the training itself needs (weights, index arrays, histograms).
- Example: if sharding moved even 1 MB of histograms per level, 20 levels times 500 trees is 10 GB, against one 1.6 GB broadcast.
- Two placements of the same data:
  - replicate: a full copy of $D$ per node, so $N \times D$ memory, one broadcast, then no traffic while trees train;
  - shard: $D/N$ per node, so $D$ in total, but every level of every tree needs a histogram all-reduce across nodes.
- If the data fits, replicate it: one broadcast beats $T$ trees of all-reduces.

## Fast inference with oblivious trees

- Scoring cost:

$$W_{\text{inf}} = Q \cdot T \cdot h \ \text{ node visits}$$

- $Q$: queries to score; $T$: trees; $h$: depth, the node visits on one root-to-leaf path.
- **In words:** every query visits $h$ nodes in every tree.
- In an ordinary tree the 32 threads of a GPU warp follow different paths: scattered node loads, and the warp waits for its deepest path.
- Oblivious trees (as in CatBoost; Prokhorenkova et al., 2018): every node of a level applies the same test.

$$\text{leaf}(x) = \sum_{k=0}^{h-1} 2^k\,[\,x_{f_k} > t_k\,]$$

- Definitions:
  - $f_k$, $t_k$: the one feature and threshold shared by every node of level $k$.
  - $[\cdot]$: 1 if true, else 0.
  - $2^k$: places that bit in the leaf index (0 to $2^h - 1$).
- **In words:** each level contributes one bit, and the bits together are the leaf number.
- Example: results $(1, 0, 1)$ give $1 + 0 + 4 = $ leaf 5.
  - The split parameters $(f_k, t_k)$ are shared by all threads (a broadcast load).
  - Each thread still loads its own $x_{f_k}$.
  - No branches.
- Depth-3 tree: level 0 tests $x_{f_0} > t_0$, and all nodes at a level apply the same test. Leaf 5 is binary 101: test 0 true, test 1 false, test 2 true.
- Oblivious trees turn traversal into $h$ branch-free comparisons.
- Storage:
  - ordinary, $h = 12$: 4095 split nodes;
  - oblivious, $h = 12$: 12 shared splits (plus 4096 leaves in both);
  - split parameters to store: $2^h - 1$ nodes against $h$ levels.
- Oblivious trees fit in cache and broadcast to every thread.
- The whole traversal:

```text
idx = 0
for k in 0..h-1: idx |= (x[f[k]] > t[k]) << k
```

- That is $h$ comparisons and shifts, no branches, then `leaf[idx]`.

## Worked problem: inference throughput, CPU versus GPU

- Given (assumed):
  - $Q = 10^6$ queries, $T = 300$ trees, depth $h = 12$.
  - CPU: 32 cores, 5 ns per node visit; each core follows its own query's path (no lockstep).
  - GPU: 2000 warps in flight, 32 queries each; a warp step costs 400 ns with scattered node loads, 100 ns when all threads share the node's split parameters.
  - Ordinary trees: average leaf depth 8, deepest path in a warp 12.
- Find: (a) CPU time; (b) GPU time with ordinary trees; (c) warp efficiency; (d) GPU time with oblivious trees; (e) queries per second for each.

### Solution (hypothetical, model-based)

1. **(a)** $Q \cdot T \cdot \bar h$ visits with $\bar h = 8$, the average path, times 5 ns, divided by 32 cores:

$$\frac{10^6 \cdot 300 \cdot 8 \cdot 5\ \text{ns}}{32} = 0.375\ \text{s}$$

2. **(b)** Warp tasks: $QT/32 = 9.375 \times 10^6$, each 12 steps $\times$ 400 ns $= 4.8$ µs:

$$\frac{9.375 \times 10^6 \times 4.8\ \mu\text{s}}{2000} = 22.5\ \text{ms} \ (16.7\times)$$

   - Divided by 2000 because warps run concurrently.
3. **(c)** Useful steps are 8 of 12: warp efficiency 66.7 percent.
4. **(d)** Oblivious: $12 \times 100$ ns $= 1.2$ µs per task, giving 5.6 ms.
   - That is 66.7 times the CPU and 4 times ordinary GPU trees.
5. **(e)** Queries per second, $Q/\text{time}$: CPU 2.7 M/s; GPU ordinary 44 M/s (16.7 times); GPU oblivious 178 M/s.
- **Answer (model-based), against the CPU:** GPU 16.7 times with ordinary trees, 66.7 times with oblivious trees; oblivious is 4 times ordinary GPU.
- In a warp, each lane has its own useful steps (blue) and waits for the deepest lane at 12 steps (grey).

### Code you can run: oblivious traversal and inference time

The block traverses the leaf-5 example and recomputes parts (a) to (e).

```python
import numpy as np

def leaf_index(x, f, t):
    idx = 0
    for k in range(len(f)):
        idx |= int(x[f[k]] > t[k]) << k
    return idx

f = [0, 1, 2]
t = [0.5, 0.9, 0.2]
x = np.array([0.7, 0.3, 0.6])
print("bits:", [int(x[f[k]] > t[k]) for k in range(3)], "-> leaf", leaf_index(x, f, t))

h = 12
print("split params: ordinary", 2**h - 1, "oblivious", h)

Q, T, hbar, hmax = 10**6, 300, 8, 12
cpu = Q * T * hbar * 5e-9 / 32
tasks = Q * T / 32
gpu_ord = tasks * hmax * 400e-9 / 2000
gpu_obl = tasks * hmax * 100e-9 / 2000
print("CPU %.3f s" % cpu)
print("GPU ordinary: %.2e tasks, %.1f us each, %.1f ms" % (tasks, hmax * 400e-3, gpu_ord * 1e3))
print("warp efficiency %.1f%%" % (100 * hbar / hmax))
print("GPU oblivious %.1f ms" % (gpu_obl * 1e3))
print("speedups: ordinary %.1fx, oblivious %.1fx, oblivious vs ordinary %.1fx" % (cpu / gpu_ord, cpu / gpu_obl, gpu_ord / gpu_obl))
print("queries/s: CPU %.1f M, ordinary %.1f M, oblivious %.1f M" % (Q / cpu / 1e6, Q / gpu_ord / 1e6, Q / gpu_obl / 1e6))
```

**Reading the output**

- The bits are $[1, 0, 1]$ and the leaf is 5, as in the example.
- Split parameters to store: 4095 ordinary against 12 oblivious.
- CPU 0.375 s; GPU ordinary $9.38 \times 10^6$ tasks of 4.8 µs, 22.5 ms; warp efficiency 66.7 percent; oblivious 5.6 ms.
- Speedups 16.7, 66.7 and 4.0; throughput 2.7, 44.4 and 177.8 million queries per second.
- Failure case: the 4 times gain comes from the assumed 100 ns against 400 ns step cost and a deepest-path wait of 12. A shallow, balanced ordinary tree would show much less gain.

**Line by line**

- `idx |= int(x[f[k]] > t[k]) << k` sets bit $k$ of the leaf index from test $k$.
- `tasks = Q * T / 32` counts warp-level jobs, because one warp scores 32 queries together.

## Out-of-bag error in parallel

- Each worker $p$ holds the trees $T_p$ and fills a local vote matrix:

$$V_p[i, c] = \sum_{t \in T_p} \big[K_i^{(t)} = 0\big]\,\big[f_t(x_i) = c\big]$$

$$\text{OOB} = \frac{1}{n}\sum_{i=1}^{n}\big[\arg\max_c V[i, c] \ne y_i\big]$$

- Definitions:
  - $T_p$: trees on worker $p$.
  - $K_i^{(t)} = 0$: sample $i$ is out-of-bag for tree $t$.
  - $f_t(x_i)$: tree $t$'s predicted class.
  - $V_p[i,c]$: worker $p$'s votes for class $c$ on sample $i$; $V = \sum_p V_p$ is the reduced total.
  - $\arg\max_c V[i,c]$: the forest's out-of-bag vote for sample $i$; $y_i$: its true label; OOB is the fraction misclassified.
- **In words:** each tree votes only on the samples it did not train on; add the votes and compare the winner with the label.
- Each sample is out-of-bag for about $0.368\,T$ trees: $T = 500$ gives about 184 votes.
- One reduction of $n \times c$ counts per forest: $n = 10^6$, $c = 2$, 4 B gives 8 MB.
- Example: $V[i] = (120, 64)$ but $y_i$ is class 2: misclassified, adding $1/n$ to the OOB error.
- Local votes, one sum, OOB error:
  1. Workers W1 to W4 each fill a local vote matrix from their own trees, with no communication.
  2. One reduction sums the matrices ($V = \sum_p V_p$; 8 MB here).
  3. One pass over the $n$ samples compares each majority vote with the label.
- A tree reduction sums $P$ vote matrices in $\log_2 P$ steps (V1+V2 and V3+V4, then the two sums).
- OOB error is one 8 MB reduction per forest: validation at almost no cost.
- Held-out validation trains on 80 percent and validates on 20 percent.
- OOB trains on 100 percent; each tree is validated on its about 36.8 percent.
- OOB needs no data set aside and no extra training run: validation comes from samples each tree never saw.

### Code you can run: a parallel out-of-bag reduction

The block trains 4 simulated workers with 10 real decision trees each on synthetic data and sums their vote matrices once.

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier

X, y = make_classification(n_samples=2000, n_features=20, n_informative=8, random_state=0)
n, classes = len(y), 2
workers, trees_each = 4, 10
local_votes = []
for p in range(workers):
    rng = np.random.default_rng(100 + p)
    votes = np.zeros((n, classes), dtype=np.int32)
    for t in range(trees_each):
        weight = rng.poisson(1.0, n)
        tree = DecisionTreeClassifier(max_features="sqrt", random_state=int(rng.integers(1e6)))
        tree.fit(X, y, sample_weight=weight)
        pred = tree.predict(X)
        oob = weight == 0
        votes[np.where(oob)[0], pred[oob]] += 1
    local_votes.append(votes)
    print("worker", p, "vote matrix", votes.shape, "total votes", int(votes.sum()))

total = sum(local_votes)
has_vote = total.sum(axis=1) > 0
pred = total.argmax(axis=1)
print("votes per sample: mean %.1f (expected 0.368 x 40 = %.1f)" % (total.sum(axis=1).mean(), 0.368 * 40))
print("samples with no vote:", int((~has_vote).sum()))
print("OOB error: %.4f" % (pred[has_vote] != y[has_vote]).mean())
print("reduction size n x c x 4 B = %d bytes" % (n * classes * 4))
print("T=500, n=1e6, c=2: %.0f votes per sample, %.0f MB" % (0.368 * 500, 1e6 * 2 * 4 / 1e6))
```

**Reading the output**

- Each worker's vote matrix is $2000 \times 2$ and holds about 7400 votes.
- The mean is 14.7 votes per sample, equal to the expected $0.368 \times 40 = 14.7$.
- Every sample received at least one vote.
- The out-of-bag error is 0.0910 on this synthetic data (a property of this data, not of forests in general).
- The reduction here is 16 000 bytes; for $T = 500$, $n = 10^6$, $c = 2$ it is 184 votes per sample and 8 MB.
- Failure case: with very few trees, some samples would have no out-of-bag vote and must be left out of the error.

**Line by line**

- `sample_weight=weight` trains the tree on a Poisson bootstrap without copying the data.
- `votes[np.where(oob)[0], pred[oob]] += 1` adds one vote for the predicted class on every out-of-bag row.
- `sum(local_votes)` is the one reduction.

## Forests versus boosting: the dependency

- Boosting adds trees in sequence:

$$F_m(x) = F_{m-1}(x) + \nu\,h_m(x)$$

$$r_i^{(m)} = -\left.\frac{\partial L\big(y_i, F(x_i)\big)}{\partial F(x_i)}\right|_{F = F_{m-1}}$$

- Definitions:
  - $F_m$: the model after $m$ trees; $h_m$: the $m$-th tree.
  - $\nu$: learning rate (shrinkage), typically 0.01 to 0.3 (Friedman, 2001).
  - $r_i^{(m)}$: the residual (negative gradient) that tree $m$ is fitted to; $L$: loss; $y_i$: label of sample $i$.
  - For squared loss $r_i = y_i - F_{m-1}(x_i)$.
- **In words:** each new tree learns the mistakes of the model so far, then is added with a small weight.
- The span with unlimited workers:

$$T_\infty^{RF} \approx t_{\text{tree}}, \qquad T_\infty^{GB} \ge M \cdot t_{\text{serial}}$$

- $T_\infty$: time with unlimited workers (the span); $t_{\text{tree}}$: one tree's time; $M$: boosting rounds; $t_{\text{serial}}$: the non-parallel part of one tree.
- **In words:** a forest finishes in about one tree's time; boosting needs at least $M$ serial parts one after another.
- $M = 256$ and $t_{\text{serial}} \ge 1$ s: boosting can never finish in under 256 s.
- Two dependency graphs:
  - Forest: trees 1 to 5 have no edges between them, so $P$ workers train $P$ trees at once.
  - Boosting: $h_1 \to h_2 \to \dots \to h_M$; each tree needs the residuals left by the previous one, a chain of length $M$.
- Workers can only share one boosting tree at a time, and its serial part and reductions cap the speedup (Amdahl's law).
- With enough workers a forest finishes in about one tree's time; boosting still runs its $M$ trees one after another.
- Inside each boosting tree all the earlier techniques still apply:
  - histograms: data-parallel;
  - split search: feature-parallel;
  - nodes of a level: node-parallel.
- Only the across-tree level is lost.
- Forests parallelise across trees; boosting only within each tree.

## Worked problem: forest versus boosting on 64 workers

- Given (assumed): forest $T = 256$ trees; boosting $M = 256$ rounds; one tree takes 40 s on one worker.
- Boosting tree time on $P$ workers:

$$T_{\text{tree}}(P) = 1 + \frac{39}{P} + 0.2\,\log_2 P \ \text{ s}$$

- Definitions: 1 s is serial bookkeeping; $39/P$ is parallel histogram work; $0.2\log_2 P$ is reductions, one per doubling of workers.
- Find: (a) forest time and speedup on $P = 64$; (b) boosting time, speedup, efficiency on $P = 64$; (c) the $P$ minimising $T_{\text{tree}}(P)$; (d) the largest $P$ with efficiency at least 50 percent; (e) a recommendation.

<Infographic src="/img/bits-mlso/s5-boosting-efficiency-vs-workers.png" alt="Efficiency against workers: forest stays near 100 percent with a sawtooth, boosting falls below 50 percent after 21 workers and is 22 percent at 64" caption="Efficiency against workers. The forest stays near 100 percent; boosting falls below 50 percent after P = 21 and is 22 percent at P = 64." />

### Solution

1. **(a)** $\lceil 256/64 \rceil \times 40 = 160$ s; $S = 10\,240/160 = 64$ ($E = 100$ percent).
2. **(b)** $T_{\text{tree}}(64) = 1 + 0.609 + 1.2 = 2.809$ s, so $256 \times 2.809 = 719.2$ s.
   - $S = 14.2$ and $E = S/64 = 22$ percent.
3. **(c)** Differentiate and set to zero:

$$\frac{dT}{dP} = -\frac{39}{P^2} + \frac{0.2}{P\ln 2} = 0 \ \Rightarrow\ P^* = \frac{39\ln 2}{0.2} \approx 135$$

   - $d/dP$ of $0.2\log_2 P$ is $0.2/(P\ln 2)$.
   - $T_{\text{tree}}(135) = 2.70$ s, only about 4 percent faster than at 64.
   - **In words:** past about 135 workers, adding more makes a tree slower, because reductions cost more than the work they save.
4. **(d)** Efficiency:

$$E(P) = \frac{40}{P\,T_{\text{tree}}(P)}: \quad E(21) = 51.0\%,\ E(22) = 49.6\%$$

   - 40 divided by $P\,T_{\text{tree}}$: serial time over total worker-time; the largest $P$ with $E \ge 50$ percent is 21.
5. **(e)** On 64 workers the forest is 4.5 times faster; run boosting on about 21 workers and give the rest to other jobs.
- Worker-time (cost): forest on 64 uses 10 240 worker-seconds; boosting on 64 uses 46 029; boosting on 21 uses 20 083.
- 21 workers take 956 s but use under half the worker-time of 64.
- **Answer (model-based):** forest 160 s against boosting 719.2 s; boosting is efficient only up to 21 workers.

### Code you can run: forest versus boosting

The block recomputes every number of the problem and searches for the 50 percent point.

```python
import math

M, t1 = 256, 40
ttree = lambda p: 1 + 39 / p + 0.2 * math.log2(p)
P = 64
forest = math.ceil(256 / P) * t1
print("forest on %d: %d s, speedup %.0f, efficiency %.0f%%" % (P, forest, 256 * t1 / forest, 100 * 256 * t1 / forest / P))
t64 = ttree(P)
boost = M * t64
print("Ttree(64) = 1 + %.3f + 1.2 = %.3f s; boosting %.1f s" % (39 / 64, t64, boost))
print("boosting speedup %.1f, efficiency %.0f%%" % (M * t1 / boost, 100 * M * t1 / boost / P))
pstar = 39 * math.log(2) / 0.2
print("P* = %.1f, Ttree(135) = %.2f s, only %.1f%% faster than at 64" % (pstar, ttree(135), 100 * (1 - ttree(135) / t64)))
eff = lambda p: t1 / (p * ttree(p))
for p in [21, 22]:
    print("E(%d) = %.1f%%" % (p, 100 * eff(p)))
best = max(p for p in range(1, 257) if eff(p) >= 0.5)
print("largest P with E >= 50%%: %d" % best)
print("forest vs boosting on 64: %.1fx faster" % (boost / forest))
for name, p, t in [("forest, 64", 64, forest), ("boosting, 64", 64, boost), ("boosting, 21", 21, M * ttree(21))]:
    print("%-13s time %.0f s, worker-seconds %.0f" % (name, t, p * t))
print("floor: boosting never under M x 1 s = %d s" % (M * 1))
```

**Reading the output**

- Forest on 64 workers: 160 s, speedup 64, efficiency 100 percent.
- $T_{\text{tree}}(64) = 1 + 0.609 + 1.2 = 2.809$ s; boosting 719.2 s, speedup 14.2, efficiency 22 percent.
- $P^* = 135.2$ and $T_{\text{tree}}(135) = 2.70$ s, which is 3.7 percent faster than at 64 (the "about 4 percent").
- $E(21) = 51.0$ percent and $E(22) = 49.6$ percent; the search confirms 21.
- The forest is 4.5 times faster on 64 workers.
- Worker-seconds: 10 240, 46 029 and 20 083; 21 workers take 956 s.
- The floor $M \times 1$ s is 256 s, well below the achieved 719 s, so here the reductions and the shared work, not only the serial bookkeeping, set the time.
- Failure case: the whole analysis depends on the assumed cost $1 + 39/P + 0.2\log_2 P$; a different serial share moves the 21-worker point.

**Line by line**

- `ttree = lambda p: ...` is the boosting tree time model.
- `max(p for p in range(1, 257) if eff(p) >= 0.5)` scans for the last $P$ that still meets the target.

## Summary: strategies and their costs

| Strategy | Parallelism | Communication | Key formula |
| --- | --- | --- | --- |
| Split scan within a feature | $n/P$ per worker | Block offsets, $O(\log P)$ | scan cost $O(n/P + \log P)$ |
| Rows (horizontal) | $n/P$ | Histograms, doubling per level | $V_h(\ell)$, halved by subtraction |
| Columns (vertical) | $d/P$ | $n/8$-byte bitmap per level | $V_v = n/8$ |
| Subtrees | Open subtrees | None; load balance matters | LPT bound |
| Whole trees (forest) | $T$ | One broadcast, one OOB reduction | $T_{\text{bcast}}$, OOB votes |
| Inference | $Q \times T$ | None; warp divergence on GPUs | oblivious leaf index |
| Boosting | Inside each tree only | Reductions every level | $T_{\text{tree}}(P)$ |

- Parallelism: the largest number of workers the strategy can keep busy ($n$ samples, $d$ features, $T$ trees, $Q$ queries).
- Communication: what must cross between workers.
- Key formula: the equation in this session that prices it.
- Inside a tree: plenty of work, one reduction per level; across trees: almost free, if the data is replicated.
- Choose the cut (rows, columns, subtrees, trees) by what it forces you to communicate.

## Choosing a strategy

1. Does the data fit in node memory?
   - Yes: replicate it and put trees across nodes.
   - No: shard rows with subtraction, or columns.
2. Inside each node: LPT subtrees or GPU privatised histograms.
3. Serving on GPU: oblivious trees.
4. Boosting: only as many workers as keep $E \ge 50$ percent.
- What the worked examples showed:
  - Partitioning: subtraction makes row partitioning fastest (at most 0.57 s).
  - Subtree scheduling: LPT within 7 percent of optimal (15 against 14 s).
  - 500-tree forest: 90.5 percent efficiency on 128 cores.
  - Inference: oblivious trees 66.7 times the CPU, 4 times ordinary GPU.
  - Forest versus boosting: boosting efficient only up to 21 workers.
- Tree learning has huge work, short span: choose what to cut by what it costs to communicate.

## The cost model of parallel tree learning

$$T_P \approx \frac{W}{P} + S + T_{\text{comm}} + T_{\text{imb}}$$

- **In words:** Brent's bound extended with communication and load imbalance.
- Each technique targets one term:
  - $W/P$: more workers; $\sqrt{d}$ features; Poisson weights.
  - $S$: level-wise growth; $O(\log n)$ scans.
  - $T_{\text{comm}}$: subtraction; replicate data; column bitmaps.
  - $T_{\text{imb}}$: LPT subtrees; $\lceil T/P \rceil$ rounds; oblivious trees.

## Common mistakes

- Mistake: sharding a forest's data when it fits in memory.
  - Why it feels right: it saves memory.
  - Do instead: replicate; one 1.6 GB broadcast beats 10 GB of histograms.
- Mistake: copying the data for each bootstrap.
  - Why it feels right: that is what bootstrap means.
  - Do instead: draw Poisson weights per worker; 1 MB instead of 1.6 GB.
- Mistake: giving boosting all 64 workers.
  - Why it feels right: forests scale, so it should too.
  - Do instead: stop near 21 workers where efficiency drops below 50 percent.
- Mistake: counting tree number as the only parallelism.
  - Why it feels right: forests are independent.
  - Do instead: remember the last round: 500 trees on 128 workers wastes 12 workers.
- Mistake: trusting the modelled GPU speedups as measurements.
  - Why it feels right: the arithmetic is exact.
  - Do instead: remember it is exact only for the assumed step costs.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Why is a forest easier to parallelise than boosting?</summary>

- Forest trees have no dependency edges; boosting tree $m$ needs the residuals of tree $m-1$.
- A forest's span is about one tree; boosting's is at least $M \cdot t_{\text{serial}}$.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What share of samples is out-of-bag for a tree?</summary>

- $e^{-1} \approx 36.8$ percent get weight 0.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Why 4 rounds for 500 trees on 128 workers, and what is wasted?</summary>

- $\lceil 500/128 \rceil = 4$; the last round trains 116, leaving 12 idle.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Break the 90.5 percent efficiency into its two losses.</summary>

- $500/512 = 97.7$ percent (last round) times $2.02/2.18 = 92.7$ percent (broadcast).

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why does replicating beat sharding in the example?</summary>

- One broadcast is 1.6 GB; sharding moves 1 MB $\times$ 20 levels $\times$ 500 trees $= 10$ GB.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Compute the CPU time for scoring $10^6$ queries with 300 trees of average depth 8.</summary>

- $10^6 \times 300 \times 8 \times 5$ ns $/\, 32 = 0.375$ s.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> How does an oblivious tree remove warp divergence?</summary>

- All nodes of a level share one test, so all threads compute the same $h$ comparisons.
- The leaf index is built from the bits, so there is no branch and no waiting for the deepest lane.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Why does the best $P$ for a boosting tree stop near 135?</summary>

- $T_{\text{tree}}(P) = 1 + 39/P + 0.2\log_2 P$ has its minimum where $39/P^2 = 0.2/(P\ln 2)$.
- Past it the reductions cost more than the shared work saves.

</details>

<details>
<summary><strong>Q9 (Stretch).</strong> Why is OOB validation cheaper than a held-out set?</summary>

- It needs no data set aside and no extra training run.
- It costs one reduction of $n \times c$ counts (8 MB in the example).

</details>

## Go deeper

- Breiman, "Random forests", Machine Learning, 2001.
- Oza and Russell, "Online bagging and boosting", AISTATS, 2001.
- Prokhorenkova et al., "CatBoost: Unbiased boosting with categorical features", NeurIPS, 2018.
- Friedman, "Greedy function approximation: A gradient boosting machine", Annals of Statistics, 2001.
- These four citations come from the deck's reference list and were not re-opened for this chapter.

## Check yourself

- I can name the four levels of forest parallelism and their limits.
- I can explain Poisson bootstrap weights and their memory saving.
- I can plan a forest on a cluster and find where efficiency is lost.
- I can choose replicate or shard from memory and traffic.
- I can compute leaf indices and inference time for oblivious trees.
- I can compute out-of-bag error as one reduction.
- I can explain why boosting scales only inside each tree.

## Where to go next

- Next: the [Session 5 cheatsheet](/docs/bits/ml-system-optimization/session-5/cheatsheet).
- Related: [Parallel tree building](/docs/bits/ml-system-optimization/session-5/parallel-tree-building).
