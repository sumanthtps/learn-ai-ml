---
id: bits-mlso-s5-parallel-tree-building
title: "Parallel Trees and Forests: building one tree in parallel"
sidebar_label: "1 · Parallel tree building"
sidebar_position: 1
slug: /bits/ml-system-optimization/session-5/parallel-tree-building
description: "Work and span of tree learning, split search as a parallel scan, level-wise versus leaf-wise growth, row versus column partitioning, the histogram subtraction trick and a fully worked partitioning problem."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Training one tree has enormous work but a short chain of dependent decisions, so it parallelises well; what limits it is communication and uneven load, not lack of parallel work.

:::note Source and status
- This chapter follows deck 5 (parallel trees and forests) only, slides 4 to 11. There is no recording for this session yet.
- It will be rebuilt in class order when the recording is available.
- All six code blocks were run with Python 3 and numpy. Every number in the prose is printed by a block or taken from the deck's own worked numbers, and the two agree.
- The timings are model-based estimates, not measurements on real hardware.
:::

:::tip Before you start
- Read [Before you start](/docs/bits/ml-system-optimization/session-5/before-you-start) for ceilings, logarithms, Gini impurity and running totals.
- Reading time: about 45 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - compute work, span and the largest useful number of workers for tree learning;
  - run a split search as a scan and find the best threshold by hand;
  - choose between level-wise and leaf-wise growth by counting synchronisations;
  - choose between row and column partitioning from the traffic formulas;
  - use histogram subtraction to halve work and traffic;
  - solve the six-part partitioning problem.
:::

## In 30 seconds

- Training a tree is like a large audit.
  - A million invoices are checked against 100 criteria each round.
  - Then managers meet to decide the next split, and nobody can skip that meeting.
- The checking is shareable: give each analyst a pile.
- The meetings are not: there are about 20 of them, one after another.
- So one analyst needing 2 days is replaced by 1000 analysts needing about 3 minutes, as long as the meetings stay cheap.
- Analogy: many hands can carry the bricks, but the wall still goes up one course at a time.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Work $W$ | Total operations, the time on one processor | $2 \times 10^9$ checks |
| Span $S$ | Longest chain of dependent steps | 20 rounds of about 20 steps |
| Brent's bound | Time on $P$ processors is at most $W/P + S$ | $2 \times 10^6 + 400$ |
| Scan (prefix sum) | Running total of a sequence | 1, 2, 2, 3, 3, 3 |
| Level-wise growth | Split every node of a level in one pass | 3 passes for 7 nodes |
| Leaf-wise growth | Split only the best leaf each time | 7 passes for 7 nodes |
| Histogram | Per-feature, per-bin class counts | A $d \times b \times c$ table |
| All-reduce | Every worker ends with the sum of all workers' data | Summing histograms |
| Subtraction trick | Larger child = parent minus smaller child | $9 - 4 = 5$ |

## Tree learning as an audit

- Training a tree is like a large audit.
  - 1 million invoices (samples) are checked against 100 criteria (features).
  - Every round, all invoices are checked: this is shareable work.
  - Then managers meet and decide the next split: a meeting nobody can skip.
  - There are 20 rounds (tree levels), one after another.
- The business case:
  - Suppose one analyst needs 2 days of checking.
  - Then 1000 analysts need about 3 minutes in principle ($2$ days $\div$ $1000$), because checking dwarfs the 20 meetings.
- What erodes the gain:
  - coordination: every meeting needs everyone's results;
  - uneven teams: some files are much bigger;
  - moving files: sharing documents costs time (communication).
- Two numbers decide the speed:
  - **Work:** $2 \times 10^9$ checks, shared by all analysts. It is wide: more people help.
  - **Span:** 20 rounds in sequence. It is tall: more people do not help.
- Tree learning is very wide and very short, which is why it parallelises so well.
- Same cost, sooner answer:
  - 1 analyst $\times$ 48 h = 48 worker-hours.
  - 1000 analysts $\times$ 2.9 min = 48 worker-hours.
  - Worker-hours stay at 48; elapsed time drops by about 1000 times, provided the meetings stay cheap.
- What erodes the gain, in the technical words:
  - meetings are synchronisation;
  - unequal workloads are load imbalance;
  - sharing documents is communication.

## Work and span of tree learning

- Brent's theorem bounds the time on $P$ processors:

$$T_P \le \frac{W}{P} + S$$

- Definitions:
  - $T_P$: time on $P$ processors.
  - $W$ (work): total operations, i.e. the time on one processor.
  - $S$ (span): length of the longest chain of dependent steps.
  - $P$: number of processors.
- **In words:** the time is at most the shared work divided among the processors, plus the chain you cannot share.
- The most workers that still help:

$$\text{parallelism} = \frac{W}{S}$$

- $W/S$ is the largest $P$ for which adding processors still reduces time; beyond it the span term dominates.
- **In words:** work divided by span is how many workers the job can keep busy.

### Level-wise tree learning

- With $n$ samples, $d$ features and $h$ levels:

$$W = O(n\,d\,h), \qquad S = O(h \log n), \qquad \frac{W}{S} = O\!\left(\frac{n\,d}{\log n}\right)$$

- Definitions:
  - $n$: samples; $d$: features; $h$: levels.
  - $W$ is a simplified model: about $n \cdot d$ updates per level times $h$ levels.
  - $\log n$: depth of the in-level scans.
- **In words:** every level does $n \cdot d$ independent updates, and each level ends with a reduction whose depth is $\log n$.
- Work is wide, span is short:
  - level 0 has $n \cdot d$ independent updates, and so do levels 1, 2 and the rest, over $h$ levels;
  - the span is $h$ levels times $O(\log n)$;
  - levels must run in order, and each ends with an $O(\log n)$ reduction.
- Worked example with $n = 10^6$, $d = 100$, $h = 20$:
  1. $W \approx 10^6 \times 100 \times 20 = 2 \times 10^9$.
  2. $S \approx 20 \times 20 = 400$.
  3. $W/S \approx 5 \times 10^6$.
- Brent's bound at $P = 1000$:
  1. $W/P = 2 \times 10^6$.
  2. $S = 400$ is invisible next to $W/P$.
  3. The span adds 0.02 percent, so $T_P \approx W/P$.
- Two regimes:
  - $P \ll W/S$: linear speedup.
  - $P \gg W/S$: span-bound, no gain.
- Rule: $\text{speedup} \le \min(P, W/S)$. Below $W/S$ each processor helps; beyond it the span sets the floor.
- Tree learning has millions-fold parallelism; communication and balance limit it.

### Code you can run: work, span and Brent's bound

The block below evaluates Brent's bound for the audit numbers and shows where speedup stops growing.

```python
n, d, h, P = 10**6, 100, 20, 1000
work = n * d * h
span = h * 20
print("W =", work, " S =", span, " W/S =", work / span)
print("W/P =", work / P, " span share of W/P = %.4f%%" % (100 * span / (work / P)))
for p in [1, 10, 1000, 10**5, 5 * 10**6, 10**8]:
    tp = work / p + span
    print("P=%-10d T_P=%-14.1f speedup=%-12.1f min(P, W/S)=%.0f" % (p, tp, work / tp, min(p, work / span)))
hours_one = 48
print("1000 analysts:", hours_one * 60 / 1000, "minutes each; worker-hours =", 1000 * hours_one / 1000)
```

**Reading the output**

- $W = 2\,000\,000\,000$, $S = 400$, $W/S = 5\,000\,000$: the numbers from the worked example.
- At $P = 1000$ the span is 0.0200 percent of $W/P$, and the speedup is 999.8: almost perfect.
- At $P = 5 \times 10^6 = W/S$ the speedup is 2 500 000, half of $P$: the span now costs as much as the shared work.
- At $P = 10^8$ the speedup is 4 761 904.8, below $W/S = 5 \times 10^6$: more workers no longer help.
- The audit: 1000 analysts take 2.88 minutes each, and the worker-hours stay at 48.

**Line by line**

- `span = h * 20` takes $\log n \approx 20$ for $n = 10^6$.
- `min(p, work / span)` is the ceiling on speedup that the bound predicts.

## Split search as a parallel prefix sum

- Idea: sort the samples by feature $j$; the class counts left of position $k$ are prefix sums.

$$N_c(k) = \sum_{i=1}^{k} \big[\, y_{(i)} = c \,\big]$$

- Definitions:
  - $y_{(i)}$: label of the $i$-th sample in sorted order.
  - $[\cdot]$: 1 if true, else 0.
  - $N_c(k)$: samples of class $c$ among the first $k$.
- **In words:** walk down the sorted list and keep a running count of each class.
- The impurity of the split after position $k$:

$$G(k) = \frac{k}{n}\,G_L(k) + \frac{n-k}{n}\,G_R(k)$$

$$G_L(k) = 1 - \sum_c \left(\frac{N_c(k)}{k}\right)^2$$

- Definitions:
  - $G(k)$: impurity of the split after position $k$.
  - $G_L$, $G_R$: Gini of the left and right sides.
  - $k/n$ and $(n-k)/n$: their sample shares.
  - $G_R$ uses the counts $N_c(n) - N_c(k)$ over $n - k$.
- **In words:** each side's Gini, weighted by how many samples it holds.
- The scan cost, after the feature is sorted (or pre-sorted once before training):

$$T_{\text{scan}}(P) = O\!\left(\frac{n}{P} + \log P\right)$$

- Definitions:
  - $n/P$: each processor scans its block.
  - $\log P$: the tree combining block totals (Blelloch's scan).
- **In words:** every worker scans its own block, then a short tree combines the block totals.

### Worked example: 6 samples sorted by $x$

1. Labels in sorted order: 1, 1, 0, 1, 0, 0.
2. Running class-1 count $N_1(k)$: 1, 2, 2, 3, 3, 3 (one inclusive scan).
3. The parent has $G = 0.5$ (three of each class).
4. Each split row applies the formulas to the scan counts:

| Split after $k$ | Left | Right | $G(k)$ |
| --- | --- | --- | --- |
| 2 | 2 of class 1: $G = 0$ | 1 of 4: $G = 0.375$ | 0.250 |
| 3 | 2 of 3: $G = 0.444$ | 1 of 3: $G = 0.444$ | 0.444 |
| 4 | 3 of 4: $G = 0.375$ | 0 of 2: $G = 0$ | 0.250 |

5. Worked line for $k = 2$: $\tfrac{2}{6}\times 0 + \tfrac{4}{6}\times 0.375 = 0.250$.
6. The two best thresholds are $k = 2$ and $k = 4$; each halves the parent's 0.5.
- One scan prices all $n - 1$ thresholds.
- **In words:** after sorting, the counts for every threshold come from one pass.
- Split search is a parallel scan: $O(n/P + \log P)$ per feature.

### How the parallel scan runs

1. Local scans: each of $P$ workers scans its block, cost $n/P$.
2. Scan the block totals, cost $\log P$.
3. Add each block's offset to its local results, cost $n/P$.
- Features are scanned independently (one per worker or thread block).
- Each feature yields its best threshold; a max over $d$ candidates picks the split.

### Code you can run: the scan and the Gini table

The block reproduces the six-sample table and checks that a three-block scan equals the plain scan.

```python
import numpy as np

y = np.array([1, 1, 0, 1, 0, 0])
n = len(y)
n1 = np.cumsum(y)
print("N1(k) =", n1.tolist())

def gini(n_pos, total):
    if total == 0:
        return 0.0
    p = n_pos / total
    return 1 - p**2 - (1 - p) ** 2

print("parent G =", gini(y.sum(), n))
for k in range(1, n):
    left = gini(n1[k - 1], k)
    right = gini(n1[-1] - n1[k - 1], n - k)
    print("k=%d GL=%.3f GR=%.3f G=%.3f" % (k, left, right, k / n * left + (n - k) / n * right))

def blocked_scan(values, p):
    blocks = np.array_split(values, p)
    local = [np.cumsum(b) for b in blocks]
    totals = np.array([b[-1] if len(b) else 0 for b in local])
    offsets = np.concatenate(([0], np.cumsum(totals)[:-1]))
    return np.concatenate([b + o for b, o in zip(local, offsets)]), totals, offsets

scan, totals, offsets = blocked_scan(y, 3)
print("3 blocks: totals", totals.tolist(), "offsets", offsets.tolist(), "scan", scan.tolist())
print("equals plain scan:", bool((scan == n1).all()))
```

**Reading the output**

- `N1(k) = [1, 2, 2, 3, 3, 3]` matches the hand scan.
- The parent Gini is 0.5.
- $G(2) = G(4) = 0.250$ and $G(3) = 0.444$: the table's numbers. Thresholds $k = 1$ and $k = 5$ give 0.400.
- With 3 blocks the block totals are 2, 1, 0 and the offsets are 0, 2, 3.
- The blocked scan equals the plain scan, so the three-step method is correct.
- Failure case: a wrong offset (for example forgetting block 2's offset of 2) makes the right side's counts wrong and picks a bad split.

**Line by line**

- `np.array_split(values, p)` cuts the array into $p$ nearly equal blocks, one per worker.
- `offsets` is the running total of block totals, shifted by one, so block $i$ receives the sum of all earlier blocks.

## Level-wise versus leaf-wise growth

- Level-wise (depth-wise, used by XGBoost): expand every node of a level in one data pass.
  - $h$ passes for depth $h$; all $2^\ell$ nodes of level $\ell$ are processed together.
- Leaf-wise (best-first, used by LightGBM): split the one leaf with the largest gain.
  - Lower training loss for a fixed leaf count (not guaranteed better generalisation).
  - One pass per split.
- Synchronisations (cross-worker reductions) to grow $L$ leaves:

$$N_{\text{sync}}^{\text{level}} = \log_2 L, \qquad N_{\text{sync}}^{\text{leaf}} = L - 1$$

- Definitions:
  - $L$: number of leaves in the finished tree.
  - $N_{\text{sync}}$: number of passes, each ending in a reduction that pays at least the latency $\alpha$.
  - $\log_2 L$ assumes a complete tree, $L$ a power of 2.
- **In words:** level-wise pays one reduction per level; leaf-wise pays one per split.
- $L = 256$: 8 versus 255 synchronisations. Leaf-wise trades parallel efficiency for accuracy.
- Passes for 7 nodes:
  - level-wise, the pass in which each node is split: 1, 2, 2, 3, 3, 3, 3 (3 passes, one reduction each);
  - leaf-wise: 1 to 7 (7 passes, 7 reductions), and the tree can grow deep and lopsided where the gain is largest.
- Latency of synchronisations for $L = 256$, $P = 32$ (0.31 ms each, as in the partitioning example):
  - level-wise: $8 \times 0.31 = 2.5$ ms;
  - leaf-wise: $255 \times 0.31 = 79$ ms.
- This is pure latency per tree, before any data moves: leaf-wise pays it 32 times more often.
- The trade-off runs from "more parallel" (level-wise: parallel, balanced trees) to "lower training loss per leaf" (leaf-wise: lower loss, deep).
- Leaf-wise growth is usually capped with a maximum depth or leaf count, which also bounds its synchronisations.
- Background for the latency $\alpha$: the ring all-reduce and the alpha-beta model come from earlier sessions of this course, and Amdahl's law from Session 1.

### Code you can run: counting synchronisations

The block computes both counts and the latency bill for several tree sizes.

```python
import math

alpha = 5e-6
sync_cost = 62 * alpha
print("one reduction latency: %.2f ms" % (sync_cost * 1e3))
for L in [8, 64, 256, 1024]:
    level = int(math.log2(L))
    leaf = L - 1
    print("L=%-5d level-wise=%-3d leaf-wise=%-5d level latency=%.2f ms leaf latency=%.1f ms ratio=%.1f"
          % (L, level, leaf, level * sync_cost * 1e3, leaf * sync_cost * 1e3, leaf / level))

def passes_level(nodes):
    out, level, i = [], 1, 0
    while len(out) < nodes:
        out += [level] * min(2**i, nodes - len(out))
        level += 1
        i += 1
    return out

print("level-wise passes for 7 nodes:", passes_level(7))
print("leaf-wise passes for 7 nodes: ", list(range(1, 8)), "(one per split)")
```

**Reading the output**

- One reduction costs 0.31 ms because it is $62\alpha$ with $\alpha = 5$ µs ($62 = 2(P-1)$ for $P = 32$).
- For $L = 256$: 8 versus 255 synchronisations, 2.48 ms versus 79.0 ms, ratio 31.9.
- The ratio grows with the tree: 2.3 at $L = 8$, 102.3 at $L = 1024$.
- Pass lists for 7 nodes match the picture: 1, 2, 2, 3, 3, 3, 3 and 1 to 7.

**Line by line**

- `passes_level` fills each level with $2^i$ nodes until all nodes are placed.
- `int(math.log2(L))` is exact only when $L$ is a power of 2, matching the assumption of the formula.

## Row versus column partitioning

- Horizontal (rows): all-reduce histograms.
  - Each worker holds $n/P$ rows with all $d$ features.
  - It builds full histograms for its rows; the workers then add them.

$$V_h(\ell) = N_\ell\, d\, b\, c\, s \ \text{ bytes (doubles per level)}$$

- Definitions:
  - $N_\ell = 2^\ell$: nodes at level $\ell$.
  - $d$: features; $b$: bins per feature; $c$: classes; $s$: bytes per count.
- **In words:** one $d \times b \times c$ table per node, and the number of nodes doubles each level.
- Vertical (columns): broadcast a bitmap.
  - Each worker holds $d/P$ features for all $n$ samples.
  - It ranks thresholds only for its own features.

$$V_v = \frac{n}{8} \ \text{ bytes per level (constant)}$$

- $n/8$: one bit per sample (left or right), sent by the owner of the winning feature.
- **In words:** after the winner is known, one bit per sample tells everyone which child each sample goes to.
- Example with $n = 10^7$, $d = 200$, $b = 256$, $c = 2$, $s = 4$ B:
  1. One histogram is $200 \times 256 \times 2 \times 4 = 409.6$ KB.
  2. $V_h(\ell) = 2^\ell \times 409.6$ KB.
  3. $V_v = 10^7/8 = 1.25$ MB.
  4. Rows move more from $\ell = 2$, because $2^\ell > 3.05$.
- Same data matrix, two cuts:
  - rows go to workers: W1 to W4 each hold $n/4 \times d$;
  - columns go to workers: W1 to W4 each hold a block of columns for every sample.
- Comparison:

| | Horizontal | Vertical |
| --- | --- | --- |
| Traffic per level | Grows as $2^\ell$ | $n/8$, constant |
| Memory per worker | $nd/P$ | $nd/P$ + all labels |
| Balance | Even rows | Uneven if $P \nmid d$ |

- Rows win on memory and balance; columns win on traffic in deep levels.
- Rows move histograms that double per level; columns move one bit per sample.
- Traffic per level (MB), rows: 0.41, 0.82, 1.64, 3.28, 6.55, 13.11 for $\ell = 0$ to 5, against a flat 1.25 MB for the column bitmap.
- References for the two systems: LightGBM (Ke et al., 2017) and XGBoost (Chen and Guestrin, 2016).

### Code you can run: traffic per level

The block prints both volumes for levels 0 to 7 and the break-even point.

```python
n, d, b, c, s = 10**7, 200, 256, 2, 4
hist_bytes = d * b * c * s
bitmap = n / 8
print("one histogram: %.1f KB, bitmap: %.2f MB" % (hist_bytes / 1e3, bitmap / 1e6))
print("level  rows MB  columns MB  cheaper")
for lvl in range(0, 8):
    rows = 2**lvl * hist_bytes
    print("%-6d %-8.2f %-11.2f %s" % (lvl, rows / 1e6, bitmap / 1e6, "rows" if rows < bitmap else "columns"))
print("break-even 2^l =", round(bitmap / hist_bytes, 2))
```

**Reading the output**

- One histogram is 409.6 KB and the bitmap is 1.25 MB.
- Rows are cheaper at levels 0 and 1 (0.41 and 0.82 MB) and more expensive from level 2 (1.64 MB).
- The break-even value $2^\ell = 3.05$ lies between levels 1 and 2, so level 2 is the first where columns win.
- By level 7 the rows send 52.43 MB, about 42 times the bitmap.
- Failure case: columns look better on traffic, but a worker with 7 of 200 features while another has 4 leaves the cluster unbalanced, and every worker must hold all labels.

**Line by line**

- `2**lvl * hist_bytes` is $V_h(\ell)$ and `n / 8` is $V_v$.
- `bitmap / hist_bytes` gives 3.05, the level-independent break-even for $2^\ell$.

## The histogram subtraction trick

- Histograms are additive: each parent sample goes to exactly one child, so

$$H_{\text{large}} = H_{\text{parent}} - H_{\text{small}}$$

- Definitions:
  - $H$: a node's histogram, a $d \times b \times c$ table of per-bin class counts.
  - small/large: the child with fewer/more samples.
  - Subtraction is bin by bin.
- **In words:** the larger child's counts are what the parent had minus what the smaller child took.
- The cost of a level with subtraction:

$$C_{\text{level}} \le \frac{n\,d}{2} + N_\ell\, d\, b\, c$$

- Definitions:
  - $nd/2$: at most half the sample-feature updates, because only the smaller children are scanned.
  - $N_\ell\,d\,b\,c$: one subtraction per bin for each of the $N_\ell$ nodes.
- **In words:** scan at most half the data, then pay one cheap subtraction per bin.
- Three effects:
  - Compute: at most half the histogram work per level.
  - Traffic (row partitioning): only the smaller child is all-reduced, so it also halves.
  - Cost: the parent's histogram stays in memory until both children are done.
- Worked example: parent of 1000 samples splits into 300 and 700.
  1. Build the 300-sample child's histogram by scanning 300 samples.
  2. Derive the 700-sample child with zero samples scanned.
  3. Four example bins: $9-4=5$, $6-1=5$, $12-5=7$, $3-0=3$.
  4. Samples read: 300 instead of 1000 for both children.
- Build the smaller child, subtract for the larger: half the work and half the traffic.
- Rule per split:
  1. The split is done, so $n_L$ and $n_R$ are known.
  2. Build the child with $\min(n_L, n_R)$ samples by scanning its rows.
  3. Derive the other as parent minus built, with $d \cdot b \cdot c$ subtractions.
- Memory price: keep the parent's $d \cdot b \cdot c \cdot s = 409.6$ KB histogram ($d = 200$, $b = 256$, $c = 2$, $s = 4$ B) until both children exist.
- In a tree, each split scans the smaller child (built, B) and derives the other (derived, D); the root R is built once.

### Code you can run: subtraction

The block checks subtraction on the four example bins and on a random split, then evaluates the update bound.

```python
import numpy as np

parent = np.array([9, 6, 12, 3])
small = np.array([4, 1, 5, 0])
large = parent - small
print("large child bins:", large.tolist(), "check sum:", parent.sum(), "=", small.sum(), "+", large.sum())

rng = np.random.default_rng(0)
n, bins = 1000, 4
x = rng.integers(0, bins, n)
go_left = rng.random(n) < 0.3
h_parent = np.bincount(x, minlength=bins)
h_small = np.bincount(x[go_left], minlength=bins)
h_large_direct = np.bincount(x[~go_left], minlength=bins)
print("direct large == parent - small:", bool((h_large_direct == h_parent - h_small).all()))
print("samples scanned: both children", n, "vs only smaller", int(go_left.sum()))

d, b, c, s, nn = 200, 256, 2, 4, 10**7
for lvl in [1, 5, 11]:
    nodes = 2**lvl
    full = nn * d
    half = nn * d / 2 + nodes * d * b * c
    print("level %-2d update bound: full=%.2e subtraction<=%.2e" % (lvl, full, half))
```

**Reading the output**

- The large child's bins come out as 5, 5, 7, 3, the same as the hand subtraction, and the sums agree: $30 = 10 + 20$.
- On a random split the derived histogram equals the directly built one.
- 304 samples are scanned instead of 1000.
- At level 1 and level 5 the update bound halves from $2.00 \times 10^9$ to $1.00 \times 10^9$.
- At level 11 the bound is $1.21 \times 10^9$: the $N_\ell\,d\,b\,c$ term has grown, because there are 2048 nodes.
- Failure case: if one child holds nearly all samples (say 99 percent), the smaller child is tiny and the saving is close to 100 percent; if the split is perfectly even, you still save half. The trick never loses.

**Line by line**

- `np.bincount(x[go_left], minlength=bins)` builds the small child's histogram from only its rows.
- `h_parent - h_small` is the whole trick: no pass over the large child.

## Worked problem: partitioning a tree level by level

- Given (assumed):
  - $n = 10^7$ samples, $d = 200$ features, $b = 256$ bins, $c = 2$ classes, $s = 4$-byte counts.
  - $P = 32$ workers, depth $h = 12$ (levels $\ell = 0 \dots 11$).
  - Histogram update: 1 ns; ring all-reduce with $\alpha = 5$ µs latency and $B = 10$ GB/s.
- Find:
  - (a) histogram time per level, rows;
  - (b) all-reduce time at level $\ell$;
  - (c) the level $\ell^*$ where communication overtakes compute;
  - (d) total tree time;
  - (e) the same with columns;
  - (f) rows with subtraction.

<Infographic src="/img/bits-mlso/s5-trees-rows-vs-columns-time.png" alt="Bar chart per tree level: blue histogram build stays at 62.5 ms, red all-reduce time doubles each level and passes it near level 9.6" caption="Blue: histogram time per level, constant at 62.5 ms. Red: all-reduce time, doubling per level; it crosses blue at level 9.6." />

### Solution (model-based estimates, not measurements)

1. **(a)** $nd/P = 10^7 \times 200 / 32 = 6.25 \times 10^7$ updates, times 1 ns, gives 62.5 ms per level.
2. **(b)** The volume is

$$V(\ell) = 2^\ell \cdot d\,b\,c\,s = 2^\ell \cdot 409.6\ \text{KB}$$

$$T_{AR}(\ell) = 2 \cdot \frac{31}{32} \cdot \frac{V(\ell)}{B} + 62\,\alpha = 0.0794 \cdot 2^\ell + 0.31\ \text{ms}$$

   - $2(P-1)/P = 2 \cdot 31/32$ is the ring bandwidth factor; $62\alpha = 2(P-1)\alpha$ is the latency steps.
   - $\ell = 6$: 5.4 ms; $\ell = 11$: 162.8 ms.
   - **In words:** a ring all-reduce sends almost twice the data once, plus $62$ latency hops.
3. **(c)** Set communication equal to compute:

$$0.0794 \cdot 2^{\ell^*} = 62.5 \ \Rightarrow\ \ell^* = \log_2 788 \approx 9.6$$

   - **In words:** communication overtakes compute at about level 9.6, so the deepest levels are communication-bound.
4. **(d)** Total $= 12 \times 62.5 + \sum_\ell T_{AR}(\ell) = 750 + 329$ ms $= 1.08$ s.
5. **(e)** Columns:
   - $\lceil 200/32 \rceil = 7$ features per worker, so 70 ms per level;
   - the bitmap $n/8 = 1.25$ MB takes 0.15 ms per level;
   - total 0.84 s.
6. **(f)** Rows with subtraction (after the root only the smaller child is built and all-reduced):
   - histograms: $1 + \sum_{\ell=1}^{11} 2^{\ell-1} = 2048$;
   - traffic: $2 \cdot \tfrac{31}{32} \cdot 2048 \cdot 409.6\ \text{KB} / B = 162.5$ ms, plus $12 \times 0.31$ ms latency, giving 166 ms;
   - compute at most $62.5 + 11 \times 31.25 = 406$ ms;
   - total at most 0.57 s.
- **Answer (model-based):** subtraction makes row partitioning fastest (at most 0.57 s against 0.84 s for columns and 1.08 s for plain rows).

### Code you can run: the whole problem

The block recomputes parts (a) to (f) from the given numbers.

```python
import math

n, d, b, c, s, P, h = 10**7, 200, 256, 2, 4, 32, 12
upd, alpha, B = 1e-9, 5e-6, 10e9
hist = d * b * c * s
comp = n * d / P * upd
ar = lambda v: 2 * (P - 1) / P * v / B + 2 * (P - 1) * alpha
print("(a) compute per level: %.1f ms" % (comp * 1e3))
print("(b) all-reduce l=6: %.1f ms, l=11: %.1f ms" % (ar(2**6 * hist) * 1e3, ar(2**11 * hist) * 1e3))
coef = 2 * (P - 1) / P * hist / B
print("    coefficient %.4f ms, latency %.2f ms" % (coef * 1e3, 2 * (P - 1) * alpha * 1e3))
lstar = math.log2(comp / coef)
print("(c) crossover l* = log2(%.0f) = %.2f" % (comp / coef, lstar))
rows = h * comp + sum(ar(2**l * hist) for l in range(h))
print("(d) rows total: %.0f + %.0f = %.2f s" % (h * comp * 1e3, sum(ar(2**l * hist) for l in range(h)) * 1e3, rows))
bcast = n / 8 / B + alpha * math.log2(P)
cols = h * (math.ceil(d / P) * n * upd + bcast)
print("(e) columns: %d features -> %.0f ms, bitmap %.2f ms -> %.2f s" % (math.ceil(d / P), math.ceil(d / P) * n * upd * 1e3, bcast * 1e3, cols))
hists = 1 + sum(2 ** (l - 1) for l in range(1, h))
traffic = 2 * (P - 1) / P * hists * hist / B + h * 2 * (P - 1) * alpha
compute = comp + (h - 1) * comp / 2
print("(f) histograms %d, traffic %.1f ms, compute <= %.0f ms, total <= %.2f s" % (hists, traffic * 1e3, compute * 1e3, traffic + compute))
```

**Reading the output**

- (a) 62.5 ms; (b) 5.4 ms at level 6 and 162.8 ms at level 11, with coefficient 0.0794 ms and latency 0.31 ms.
- (c) $\log_2 788 = 9.62$, matching the chart.
- (d) $750 + 329 = 1.08$ s.
- (e) 7 features, 70 ms, bitmap 0.15 ms, total 0.84 s.
- (f) 2048 histograms, 166.2 ms of traffic, at most 406 ms of compute, total at most 0.57 s.
- Surprise: plain rows lose to columns here (1.08 s against 0.84 s), but rows with subtraction beat both.
- Not verified: these are model numbers, not timings on a cluster.

**Line by line**

- `ar = lambda v: ...` is the ring all-reduce time for $v$ bytes.
- `bcast` uses the broadcast form $D/B + \alpha \log_2 P$, which gives the 0.15 ms of part (e).
- `hists = 1 + sum(2 ** (l - 1) ...)` counts one root histogram plus one smaller child per split.

## Common mistakes

- Mistake: assuming more workers always help a tree.
  - Why it feels right: the work is huge.
  - Do instead: compare $P$ with $W/S$ and with the communication term.
- Mistake: choosing leaf-wise growth for speed.
  - Why it feels right: it gives lower loss per leaf.
  - Do instead: count the $L - 1$ reductions; it is the more accurate, less parallel choice.
- Mistake: partitioning by columns because the traffic is constant.
  - Why it feels right: a bitmap is tiny.
  - Do instead: check balance ($P \nmid d$) and that every worker must hold all labels.
- Mistake: skipping subtraction because it adds code.
  - Why it feels right: the saving seems small.
  - Do instead: remember it halves compute and row traffic, at the price of keeping the parent's histogram.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Why can 1000 analysts finish a 2-day audit in about 3 minutes?</summary>

- Checking is shareable: $2$ days $\div$ $1000$ is about 2.9 minutes.
- The 20 meetings are tiny next to the checking.
- Worker-hours stay at 48; only elapsed time drops.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> With $W = 2 \times 10^9$ and $S = 400$, what is the largest useful $P$?</summary>

- $W/S = 5 \times 10^6$.
- Beyond that the span term dominates and extra workers do not help.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> For labels 1, 1, 0, 1, 0, 0, which thresholds are best and why?</summary>

- $G(2) = G(4) = 0.250$ and $G(3) = 0.444$.
- Splits after 2 and after 4 halve the parent's 0.5.
- $k = 2$ isolates a pure left side; $k = 4$ isolates a pure right side.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> For $L = 256$ and 0.31 ms per reduction, how much latency does each growth rule pay?</summary>

- Level-wise: $8 \times 0.31 = 2.5$ ms.
- Leaf-wise: $255 \times 0.31 = 79$ ms, 32 times more.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> From which level do rows send more than the bitmap, and what does that predict?</summary>

- $2^\ell \times 409.6$ KB exceeds 1.25 MB when $2^\ell > 3.05$, so from level 2.
- Deep levels favour columns on traffic; rows favour memory and balance.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> A parent has bins 9, 6, 12, 3 and its smaller child has 4, 1, 5, 0. Give the larger child and the saving.</summary>

- Larger child: 5, 5, 7, 3.
- Only the 300-sample child is scanned instead of 1000 samples read for both children.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Why does plain row partitioning lose to columns in the worked problem, yet rows with subtraction win?</summary>

- Plain rows: 750 ms compute plus 329 ms all-reduce gives 1.08 s; columns need 0.84 s.
- Subtraction halves compute after the root (at most 406 ms) and sends only 2048 histograms (166 ms), so at most 0.57 s.

</details>

## Go deeper

- Brent, "The parallel evaluation of general arithmetic expressions", J. ACM, 1974.
- Blelloch, "Prefix sums and their applications", CMU technical report, 1990.
- Ke et al., "LightGBM: A highly efficient gradient boosting decision tree", NIPS, 2017.
- Chen and Guestrin, "XGBoost: A scalable tree boosting system", KDD, 2016.
- These four citations come from the deck's reference list; none was re-opened for this chapter.

## Check yourself

- I can compute work, span and $W/S$ for tree learning.
- I can run a split search as a scan and read off the best threshold.
- I can count the synchronisations of level-wise and leaf-wise growth.
- I can compare row and column traffic and find the break-even level.
- I can use histogram subtraction and say what it costs in memory.
- I can solve the partitioning problem from the given numbers.

## Where to go next

- Next: [Scheduling subtrees and GPU histograms](/docs/bits/ml-system-optimization/session-5/scheduling-and-gpu-histograms).
- Related: [Forests, inference and boosting](/docs/bits/ml-system-optimization/session-5/forests-inference-and-boosting).
