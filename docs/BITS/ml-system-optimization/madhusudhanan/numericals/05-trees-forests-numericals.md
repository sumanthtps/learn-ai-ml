---
id: bits-mlsom-num-trees-forests
title: "Parallel trees and forests numericals"
sidebar_label: "5 · Trees and forests (Session 5)"
sidebar_position: 5
slug: /bits/mlso-madhusudhanan/numericals/trees-forests
description: "All numerical problems from the Session 5 deck of ML System Optimization (work and span of tree learning, Gini by prefix scan, level-wise vs leaf-wise synchronisation, row vs column partitioning, histogram subtraction, LPT subtree scheduling, GPU histogram collisions, Poisson bootstrap, feature subsampling, a 500-tree forest plan, oblivious-tree inference, OOB error and forest vs boosting), solved step by step."
tags: [bits, ml-system-optimization, exam]
---

**In one line.** Tree learning has huge work and a short critical path, so every numerical here is about what must be communicated or balanced.

:::tip Before you start

- [Work, span and Brent](/docs/bits/mlso-madhusudhanan/session-4/work-span-brent) and [Partitioning and histograms](/docs/bits/mlso-madhusudhanan/session-4/partitioning-and-histograms).
- [Random forests at scale](/docs/bits/mlso-madhusudhanan/session-4/random-forest-at-scale).
- Reading time: about 60 minutes. After this page you can:
  - work the five "Given / Find" problems of the deck without notes;
  - compare row and column partitioning for one tree;
  - plan a forest on a cluster and compare it with boosting.

:::

:::note Source and status
- Problems are the worked examples and the five "Given / Find" problems of `MLSO_Session_5_new.pptx`. On this site that deck's class is written up as session 4.
- EC-2 Q4 (7 marks) asked for pseudocode to train m bootstrap models in parallel. It has no numbers, but Problems 12.8 to 12.10 are its numerical side.
- Every number was recomputed with Python 3.9.6 and numpy 1.26.4 on 11 December 2026.
:::

## In 30 seconds

- A tree level is n × d independent updates followed by one reduction. That is wide and short.
- Like an audit: a million invoices checked by a thousand clerks, then one meeting per round to decide the next split.
- What slows it: the meetings (synchronisation), uneven files (imbalance) and moving documents (communication).

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Gini impurity | $1 - \sum p_c^2$ | 0.5 for a 50/50 node |
| Prefix scan | Running totals in one pass | 1, 2, 2, 3, 3, 3 |
| Histogram | Per-bin, per-class counts for a node | $d \times b \times c$ table |
| Makespan | When the last core finishes | 15 s with LPT |
| Bootstrap | Sample n rows with replacement | Poisson(1) weights |
| OOB | Rows a tree never saw | ≈ 36.8% per tree |

## The idea in plain words

- Brent: $T_P \le W/P + S$. Tree learning has $W/S$ in the millions.
- So the limits are communication per level and imbalance between workers.

### Worked example, step by step

1. n = 10⁶, d = 100, h = 20 levels.
2. $W = n d h = 2 \times 10^9$; $S = h \log_2 n = 20 \times 20 = 400$.
3. P = 1 000: $W/P = 2 \times 10^6$; the span adds 400, that is 0.02%.

$$
\max\!\left(\frac{W}{P}, S\right) \le T_P \le \frac{W}{P} + S
$$

- In words: below $P = W/S$ every processor helps; beyond it the span is the floor.

## Topic 12: Parallel trees and random forests

**Marks if asked:** 4 to 8. **Chance:** mid-sem 50%, compre 40% (EC-2 Q4 asked bootstrap design).

### Problem 12.1 (Split Search as a Parallel Prefix Sum)

> Six samples sorted by x have labels 1, 1, 0, 1, 0, 0. Using the class-1 prefix count, compute the weighted Gini G(k) for every split k = 1 to 5, and pick the best.

**Solution.**

1. Prefix count $N_1(k)$: 1, 2, 2, 3, 3, 3. Parent Gini: 0.5.
2. k = 1: left {1}, G = 0; right 2 of 5 class 1, $1 - 0.4^2 - 0.6^2 = 0.48$; weighted $\frac56 \times 0.48 = 0.40$.
3. k = 2: left 0; right 1 of 4: 0.375; weighted $\frac46 \times 0.375 = 0.25$.
4. k = 3: 2 of 3 and 1 of 3, both 0.444; weighted 0.444.
5. k = 4: left 3 of 4: 0.375; right 0; weighted 0.25. k = 5: 0.40.
6. Best: k = 2 or k = 4, both 0.25, halving the parent.

### Problem 12.2 (Level-Wise vs Leaf-Wise Growth)

> A tree with L = 256 leaves. Synchronisations for level-wise and leaf-wise growth? Each costs 0.31 ms on 32 workers. Latency per tree?

**Solution.** Level-wise $\log_2 256 = 8$; leaf-wise $L - 1 = 255$. Latency 2.5 ms against 79 ms.

### Problem 12.3 (Row vs Column Partitioning)

> n = 10⁷, d = 200, b = 256 bins, c = 2 classes, s = 4 bytes. Row partitioning all-reduces $V_h(\ell) = 2^\ell d b c s$ per level; column partitioning broadcasts an n/8-byte bitmap. From which level do rows move more?

**Solution.**

1. $d b c s = 200 \times 256 \times 2 \times 4 = 409.6$ KB, so $V_h(\ell) = 2^\ell \times 409.6$ KB.
2. $V_v = 10^7/8 = 1.25$ MB.
3. Rows cost more when $2^\ell > 1.25/0.4096 = 3.05$, that is from $\ell = 2$.

### Problem 12.4 (Partitioning a Tree Level by Level)

> Given: n = 10⁷, d = 200, b = 256, c = 2, s = 4 B; P = 32 workers, depth h = 12 (levels 0 to 11); histogram update 1 ns; ring all-reduce with α = 5 µs, B = 10 GB/s.
> Find: (a) histogram time per level, rows; (b) all-reduce time at level ℓ; (c) the level ℓ* where communication overtakes compute; (d) total tree time; (e) the same with columns; (f) rows with histogram subtraction.

**Solution.**

1. (a) $n d / P = 6.25 \times 10^7$ updates × 1 ns = 62.5 ms per level.
2. (b) $T_{AR}(\ell) = 2\frac{31}{32}\frac{2^\ell \times 409.6\text{ KB}}{10\text{ GB/s}} + 62 \times 5$ µs. Level 6: 5.4 ms. Level 11: 162.8 ms.
3. (c) Solve $T_{AR}(\ell) = 62.5$ ms: $\ell^* \approx 9.6$.
4. (d) $12 \times 62.5 + \sum_\ell T_{AR}(\ell) = 750 + 329 = 1\,079$ ms = 1.08 s.
5. (e) Columns: $\lceil 200/32 \rceil = 7$ features each, $10^7 \times 7 \times 1$ ns = 70 ms; bitmap 1.25 MB at 10 GB/s plus 5 tree steps of 5 µs = 0.15 ms. Total $12 \times 70.15 = 842$ ms = 0.84 s.
6. (f) Subtraction: after the root only the smaller child is built and all-reduced. Histograms $1 + \sum_{\ell=1}^{11} 2^{\ell-1} = 2\,048$. Traffic $2\frac{31}{32} \times 2\,048 \times 409.6$ KB / 10 GB/s = 162.5 ms, plus latency $12 \times 0.31 = 3.7$ ms. Compute at most $62.5 + 11 \times 31.25 = 406$ ms. Total about 0.57 s.
7. Answer: rows with subtraction are fastest (0.57 s), then columns (0.84 s), then plain rows (1.08 s).

### Problem 12.5 (The Histogram Subtraction Trick)

> A parent of 1 000 samples splits 300 / 700. Which child is scanned? Bins of the parent are 9, 6, 12, 3 and of the small child 4, 1, 5, 0. Find the large child's bins. Memory kept per parent (d = 200, b = 256, c = 2, s = 4)?

**Solution.** Scan only the 300-sample child. Large child: 5, 5, 7, 3. Memory 409.6 KB per parent histogram.

### Problem 12.6 (Balancing Subtrees: LPT Scheduling; Scheduling Eight Subtrees)

> Given: top 3 levels take 6 s serially, run feature-parallel on 3 cores at 80% efficiency; then 8 independent subtrees of 9, 7, 6, 5, 5, 4, 3, 3 s (total 42 s) on P = 3 cores.
> Find: (a) the lower bound; (b) the round-robin makespan in the given order; (c) the LPT makespan, checked against Graham's bound; (d) the optimal makespan; (e) the whole-tree speedup for each schedule, $S = (6 + 42)/(2.5 + C)$.

**Solution.**

1. Top levels: $6/(3 \times 0.8) = 2.5$ s.
2. (a) $C^* \ge \max(42/3, 9) = 14$ s.
3. (b) Round-robin: P1 = 9 + 5 + 3 = 17, P2 = 7 + 5 + 3 = 15, P3 = 6 + 4 = 10. Makespan 17 s.
4. (c) LPT: 9→P1, 7→P2, 6→P3, 5→P3 (11), 5→P2 (12), 4→P1 (13), 3→P3 (14), 3→P2 (15). Makespan 15 s. Bound $(4/3 - 1/9) \times 14 = 1.22 \times 14 = 17.1$ s, and 15 is within it.
5. (d) {9, 5}, {7, 4, 3}, {6, 5, 3}: all 14 s, so $C^* = 14$ s.
6. (e) $48/19.5 = 2.46$, $48/17.5 = 2.74$, $48/16.5 = 2.91$.

### Problem 12.7 (Building Histograms on a GPU)

> A warp of k = 32 threads updates a feature with b = 256 bins at once. Expected colliding pairs?

**Solution.** $\binom{32}{2}/256 = 32 \times 31/512 = 1.94$ pairs per round. Skewed features are worse.

### Problem 12.8 (Bootstrap via Poisson Weights)

> Give the share of samples with weight 0, 1, 2, 3 under Poisson(1). Compare a row copy of n = 10⁶ samples × 400 FP32 features with one-byte weights.

**Solution.** 36.8%, 36.8%, 18.4%, 6.1%. Copy 1.6 GB; weights 1 MB: 1 600× less.

### Problem 12.9 (What Feature Subsampling Saves)

> 500 trees, n = 10⁶, d = 400, h = 20, κ = 2 ns per update, 0.632n distinct rows per bootstrap. Cost per tree with m = √d = 20 features per split, and forest time with m = 20 and m = 400?

**Solution.** $C_{tree} = 2 \times 10^{-9} \times 632\,000 \times 20 \times 20 = 0.506$ s; forest 252.8 s; with all 400 features, 5 056 s (20× more).

### Problem 12.10 (Planning a 500-Tree Forest)

> Given: T = 500 trees, n = 10⁶, d = 400 FP32 features, m = 20, h = 20, κ = 2 ns; 8 nodes × 16 cores = 128 workers, tree-level parallelism; data replicated to every node by pipelined broadcast at 10 GB/s; per core, Poisson weights (1 B/sample) and sample indices (4 B/sample).
> Find: (a) time per tree and serial forest time; (b) rounds and training time; (c) total time, speedup, efficiency; (d) where efficiency is lost; (e) trees that can be added at no cost; (f) memory per node.

**Solution.**

1. (a) 0.506 s per tree; serial 252.8 s.
2. (b) $\lceil 500/128 \rceil = 4$ rounds; $4 \times 0.506 = 2.02$ s.
3. (c) Broadcast $1.6$ GB / 10 GB/s = 0.16 s; total 2.18 s; $S = 252.8/2.18 = 116$; $E = 116/128 = 90.5\%$.
4. (d) The last round trains only 116 trees (12 cores idle) and the broadcast is not parallel.
5. (e) $4 \times 128 - 500 = 12$ trees free.
6. (f) $1.6 \text{ GB} + 16 \times (1 + 4) \text{ MB} = 1.68$ GB per node.

### Problem 12.11 (Replicate or Shard the Data?)

> Sharding moves 1 MB of histograms per level. For 20 levels and 500 trees, total traffic? Compare with one 1.6 GB broadcast.

**Solution.** $1 \times 20 \times 500 = 10$ GB against 1.6 GB: replicate if it fits.

### Problem 12.12 (Inference Throughput: CPU vs GPU)

> Given: Q = 10⁶ queries, T = 300 trees, depth 12. CPU: 32 cores, 5 ns per node visit. GPU: 2 000 warps in flight, 32 queries each; a warp step costs 400 ns with scattered loads, 100 ns with shared split parameters. Ordinary trees: average depth 8, deepest path in a warp 12.
> Find: (a) CPU time; (b) GPU time, ordinary trees; (c) warp efficiency; (d) GPU time, oblivious trees; (e) queries per second for each.

**Solution.**

1. (a) $10^6 \times 300 \times 8 \times 5 \text{ ns} / 32 = 0.375$ s.
2. (b) Warp tasks $QT/32 = 9.375 \times 10^6$, each $12 \times 400$ ns = 4.8 µs; $/2\,000$ = 22.5 ms.
3. (c) 8 useful steps of 12: 66.7%.
4. (d) $12 \times 100$ ns = 1.2 µs per task: 5.6 ms.
5. (e) CPU 2.7 M/s; GPU ordinary 44.4 M/s (16.7×); GPU oblivious 177.8 M/s (66.7× CPU, 4× ordinary).

### Problem 12.13 (Out-of-Bag Error in Parallel)

> T = 500 trees, n = 10⁶, c = 2, 4-byte counts. Votes per sample, and size of the one vote reduction?

**Solution.** $0.368 \times 500 \approx 184$ votes per sample; $10^6 \times 2 \times 4 = 8$ MB.

### Problem 12.14 (Forests vs Boosting: The Dependency; Forest vs Boosting on 64 Workers)

> Given: forest T = 256 trees; boosting M = 256 rounds; one tree takes 40 s on one worker. Boosting tree time on P workers: $T_{tree}(P) = 1 + 39/P + 0.2\log_2 P$ s.
> Find: (a) forest time and speedup on P = 64; (b) boosting time, speedup and efficiency on P = 64; (c) the P minimising $T_{tree}$; (d) the largest P with efficiency ≥ 50%; (e) a recommendation.

**Solution.**

1. (a) $\lceil 256/64 \rceil \times 40 = 160$ s; $S = 10\,240/160 = 64$, $E = 100\%$.
2. (b) $T_{tree}(64) = 1 + 0.609 + 1.2 = 2.809$ s; total $256 \times 2.809 = 719.2$ s; $S = 14.2$; $E = 22\%$.
3. (c) $-39/P^2 + 0.2/(P \ln 2) = 0$ gives $P = 39 \ln 2 / 0.2 = 135$; $T_{tree}(135) = 2.70$ s, only 4% better than 64.
4. (d) $E(P) = 40/(P\,T_{tree}(P)) \ge 0.5$: largest P = 21 ($E = 51.0\%$; at 22, 49.6%).
5. (e) The forest is 4.5× faster on 64 workers. Run boosting on about 21 workers (956 s, 20 083 worker-seconds against 46 029 at 64) and give the rest to other jobs.

## Code you can run

This script recomputes the Session 5 problems.

```python
import math
import numpy as np

y = np.array([1, 1, 0, 1, 0, 0])
gini = lambda v: 0.0 if len(v) == 0 else 1 - v.mean() ** 2 - (1 - v.mean()) ** 2
print("12.1", np.cumsum(y).tolist(), [round(k / 6 * gini(y[:k]) + (6 - k) / 6 * gini(y[k:]), 3) for k in range(1, 6)])
print("12.2", math.log2(256), 255, round(8 * 0.31, 2), round(255 * 0.31, 1))
V, P, B, a = 200 * 256 * 2 * 4, 32, 10e9, 5e-6
tar = lambda l: 2 * (P - 1) / P * 2**l * V / B + 2 * (P - 1) * a
comp = 1e7 * 200 / P * 1e-9
lstar = math.log2((comp - 2 * (P - 1) * a) / (2 * (P - 1) / P * V / B))
rows = 12 * comp + sum(tar(l) for l in range(12))
cols = 12 * (1e7 * math.ceil(200 / P) * 1e-9 + 1.25e6 / B + 5 * a)
sub = 2 * (P - 1) / P * 2048 * V / B + 12 * 62 * a + (62.5 + 11 * 31.25) / 1e3
print("12.3/4", V, round(1.25e6 / V, 2), comp, round(tar(6) * 1e3, 2), round(tar(11) * 1e3, 1), round(lstar, 2), round(rows, 3), round(cols, 3), round(sub, 3))
print("12.5", (np.array([9, 6, 12, 3]) - np.array([4, 1, 5, 0])).tolist())

def lpt(tasks, P):
    loads = np.zeros(P)
    for t in sorted(tasks, reverse=True):
        loads[np.argmin(loads)] += t
    return loads.tolist()

st = [9, 7, 6, 5, 5, 4, 3, 3]
rr = [sum(st[i::3]) for i in range(3)]
print("12.6", 6 / 2.4, rr, lpt(st, 3), [round(48 / (2.5 + c), 2) for c in (17, 15, 14)])
print("12.7", 32 * 31 / 512)
print("12.8", [round(math.exp(-1) / math.factorial(k), 3) for k in range(4)])
ct = 2e-9 * 632000 * 20 * 20
tot = math.ceil(500 / 128) * ct + 1.6e9 / 10e9
print("12.9/10", ct, 500 * ct, 500 * ct * 20, round(tot, 2), round(500 * ct / tot), round(500 * ct / tot / 128, 3))
cpu = 1e6 * 300 * 8 * 5e-9 / 32
g1 = 1e6 * 300 / 32 * 12 * 400e-9 / 2000
g2 = g1 / 4
print("12.12", cpu, g1, g2, round(1 / cpu, 2), round(1 / g1, 1), round(1 / g2, 1))
tt = lambda P: 1 + 39 / P + 0.2 * math.log2(P)
E = lambda P: 40 / (P * tt(P))
print("12.14", round(tt(64), 3), round(256 * tt(64), 1), round(10240 / (256 * tt(64)), 1), round(39 * math.log(2) / 0.2), max(P for P in range(1, 300) if E(P) >= 0.5))
```

**Reading the output.**

- `12.1 ... [0.4, 0.25, 0.444, 0.25, 0.4]`: the two best splits tie at 0.25.
- `12.3/4 ... 9.61 1.079 0.842 0.572`: the crossover level and the three tree times.
- `12.6 2.5 [17, 15, 10] [13.0, 15.0, 14.0] [2.46, 2.74, 2.91]`: round-robin, LPT and the three speedups.
- `12.14 2.809 719.2 14.2 135 21`: the boosting answers.

**Line by line.**

- `sum(st[i::3])` deals the subtrees round-robin in the given order.
- `g2 = g1 / 4` reflects 100 ns instead of 400 ns per warp step.
- `max(P ... if E(P) >= 0.5)` searches for the efficiency cut-off.

## Common mistakes

- Comparing histograms per level with the bitmap once. The bitmap is per level too; compare level by level.
- Forgetting the 2.5 s top-level phase in the speedup. The deck's speedup uses $(6 + 42)/(2.5 + C)$.
- Dividing T by P for a forest without the ceiling. 500 trees on 128 workers is 4 rounds, not 3.9.
- Expecting boosting to scale like a forest. Trees are a chain; only work inside each tree is shared.

## Practice questions

:::note Added for this site
- These problems are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Labels sorted by x: 0, 0, 0, 1, 1. Best split and its weighted Gini?</summary>

- k = 3: left 0 of 3 class 1 (G = 0), right 2 of 2 (G = 0). Weighted Gini 0. A perfect split.

</details>

<details>
<summary><strong>Q2 (Medium).</strong> Subtrees 8, 6, 6, 5, 4, 3 on 2 cores. LPT makespan, lower bound, optimum.</summary>

- LPT: 8→A, 6→B, 6→B (12), 5→A (13), 4→B (16), 3→A (16). Makespan 16.
- Lower bound $\max(32/2, 8) = 16$: LPT is optimal.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> 1 000 trees, each 0.8 s, on 6 nodes × 32 cores, broadcast 4 GB at 20 GB/s. Total time, speedup, efficiency, free trees.</summary>

- 192 workers: $\lceil 1000/192 \rceil = 6$ rounds = 4.8 s; broadcast 0.2 s; total 5.0 s.
- Serial 800 s: $S = 160$, $E = 83.3\%$. Free trees $6 \times 192 - 1\,000 = 152$.

</details>

<details>
<summary><strong>Q4 (Stretch).</strong> Boosting with T_tree(P) = 2 + 48/P + 0.1 log₂ P and 50 s serial per tree. Largest P with E ≥ 50%?</summary>

- $E(P) = 50/(P\,T_{tree}(P))$.
- P = 12: $T = 2 + 4 + 0.358 = 6.358$, $E = 0.655$. P = 18: $T = 2 + 2.667 + 0.417 = 5.084$, $E = 0.546$. P = 20: $T = 4.832$, $E = 0.517$. P = 21: $T = 4.725$, $E = 0.504$. P = 22: $T = 4.628$, $E = 0.491$.
- Largest P = 21.

</details>

## Go deeper

- G. Ke et al., "LightGBM", NIPS 2017, and T. Chen and C. Guestrin, "XGBoost", KDD 2016 (cited in the deck).
- L. Breiman, "Random forests", Machine Learning, 2001.

## Check yourself

- I can compute Gini for every split from a prefix count.
- I can compare row and column partitioning level by level.
- I can schedule subtrees with LPT and quote the bounds.
- I can plan a forest on a cluster and explain the lost efficiency.

## Where to go next

- Next: [SVM, gradient descent and distributed SGD numericals](/docs/bits/mlso-madhusudhanan/numericals/svm-gd-sgd).
- Related: [Past-paper numericals](/docs/bits/mlso-madhusudhanan/numericals/past-papers).
