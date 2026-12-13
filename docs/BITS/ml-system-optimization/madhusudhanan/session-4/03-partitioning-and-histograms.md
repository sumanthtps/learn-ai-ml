---
id: bits-mlsom-s4-partitioning-histograms
title: "Row vs Column Partitioning, the Histogram Subtraction Trick and Partitioning a Tree Level by Level"
sidebar_label: "3 · Row vs Column Partitioning"
sidebar_position: 3
slug: /bits/mlso-madhusudhanan/session-4/partitioning-and-histograms
description: "How to split a huge training table across workers by rows or by columns, why communication and locality matter more than compute, and how the smaller-child histogram trick and a ring all-reduce cost model decide the time of each tree level."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** At billions of records the question is no longer how fast a worker computes but where the data lives and how much must travel, and splitting by rows or by columns, with the histogram trick, decides that.

:::note Source and status
- Class of Prof. Madhusudhanan B, 29 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Deck `MLSO_Session_5_new.pptx` ("ML System Optimization, Session 5: Parallel Trees and Forests"). The class read slides 5 to 16. This chapter covers slides 9 to 11 (Row vs Column Partitioning, The Histogram Subtraction Trick, Partitioning a Tree Level by Level).
- Code run with Python 3.12.4 and numpy 2.5.5. The cost model uses the recording's sizes ($10^7$ records, 200 features, 256 bins, 2 classes, 4-byte counts, 32 workers, depth 12, 1 ns per update).
- The recording says "bandwidth is also defined" and gives no values for the latency $\alpha$ and the bandwidth. The chapter assumes $\alpha = 5\,\mu$s and 10 GB/s; with them the model reproduces the totals the recording quotes, 1.08 s and 0.84 s. This is an assumption.
- The row-against-column traffic table and the whole-tree total with subtraction are additions marked below.
- The recording has no quiz.
:::

:::note Correction
- The recording's per-worker figure was spoken as "about six million". The correct value is $2 \times 10^9 / 32 = 6.25 \times 10^7$ histogram updates, which at 1 ns each is 62.5 ms per level (spoken as 60 ms, then 62.5 ms).
- The growth of the broadcast with depth in row partitioning was spoken as "$2^M$". The correct statement: the number of nodes at level $\ell$ is $2^{\ell}$, so the histograms to exchange grow with $2^{\ell}$.
- The smaller-child saving was spoken with the sizes "300 plus 100". The consistent figures are 300 and 700, which sum to 1000.
:::

:::tip Before you start
- Reading time: about 40 minutes, plus 5 minutes to run the code.
- You should know the split search from [the previous chapter](/docs/bits/mlso-madhusudhanan/session-4/split-search-and-growth) and the $\alpha$-$\beta$ communication model from [Session 4 of the other set](/docs/bits/ml-system-optimization/session-4/clusters).
- After this chapter you can:
  - partition a table by rows and by columns and state what each worker holds;
  - compare the traffic of the two partitions level by level;
  - use the histogram subtraction trick and cost one tree level.
:::

## In 30 seconds

- A tree learner reads a table with ten million rows and 200 columns. One machine is too slow, so the table must be shared.
- Share by rows: each worker holds a slice of the rows, all columns. Share by columns: each worker holds all rows, a few columns.
- Analogy: a library split among librarians. Splitting by shelves (rows) means everyone must pool their notes. Splitting by subject (columns) means everyone must see the same list of readers.
- The cost that decides the winner is communication, not arithmetic.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Horizontal partitioning | Each worker holds some rows | 25 of 100 records |
| Vertical partitioning | Each worker holds some columns | 5 of 20 features |
| Locality | Data sits near the worker that uses it | Same rack |
| Histogram | Per-bin class counts of one feature | 4 bins, 2 classes |
| Smaller-child trick | Scan only the smaller child, subtract for the other | 300 scanned, 700 derived |
| Makespan | Time until the last worker finishes | See the next chapter |
| Ring all-reduce | Workers pass partial sums around a ring | 2(P-1) steps |
| Crossover level | Depth where communication overtakes compute | Level about 9.6 |

## Row vs Column Partitioning

- Take a table with $10^7$ records and 200 features.
- It can be partitioned horizontally, by rows, or vertically, by columns.
- Horizontal with 100 workers: each worker holds 100 000 records.
- Horizontal with 4 workers: 10 million records divided by 4, so each stores 2.5 million records.
- Vertical: each worker holds all rows but a share of the columns. With 4 workers and 200 features, each stores 50 features.
- Small hand example:
  - 100 records, 4 workers, horizontal: workers get records 1 to 25, 26 to 50, 51 to 75, 76 to 100;
  - 20 features, 4 workers, vertical: every worker gets all rows, with features 1 to 5, 6 to 10, 11 to 15 and 16 to 20.
- Aim: parallelism at billions of records.

### Where does the data live?

- With billions of records the first worry is the data set itself. How do we store it?
- In one central location: no big storage challenge, but communication will kill the run.
- Store it distributed instead, and achieve locality.
- Locality means data sits close to the compute that uses it.
  - Imagine two racks, or four workers in different geographic places.
  - Moving 10 billion records between them must be optimised.
- Here the concern is not compute. It is memory and communication.
- Parallelisation covers parallel compute and parallel data storage, with little communication between the workers.
- Example: 4 systems in different locations. Systems 1 and 3 are joined by a 1 GB Ethernet link.
  - Moving data over that link takes time.
  - If the next step needs that data, the receiver waits for the whole transfer. The GPUs may sit idle.
  - That is the last thing wanted. The target is about 90 percent of memory and 90 percent of compute busy at any moment.
- So parallelisation is not only storing. It is using the data effectively to cut the latency.

### Row against column: what each costs

<Infographic
  src="/img/bits-mlso-m/s4-row-column-cuts.png"
  alt="The same data matrix cut two ways: four horizontal blocks of rows, W1 to W4 each n over 4 by d, and four vertical blocks of columns, W1 to W4."
  caption="Where to look: 1. rows to workers on the left. 2. columns to workers on the right. 3. a row worker can build full histograms; a column worker ranks only its own features."
/>

<Infographic
  src="/img/bits-mlso-m/s4-row-column-traffic.png"
  alt="Bars of row-partitioning traffic per level doubling from 0.41 MB at level 0 to 13.11 MB at level 5, against a flat red dashed line of 1.25 MB for the column bitmap."
  caption="Where to look: 1. the blue bars double each level. 2. the red dashed line stays at 1.25 MB. 3. rows cost more from level 2."
/>

- Vertical partitioning: the traffic per level is much smaller. Only a small broadcast is needed.
- Horizontal partitioning: the histograms to exchange grow with the number of nodes, $2^{\ell}$ at level $\ell$.
- Vertical takes more memory, because every worker holds all rows.
- Load balance:
  - horizontal: each worker has the same amount of rows, so it is easier to balance;
  - vertical: slightly harder to balance, since features differ in cost.

:::note Added for this site
- Sizes in the table below are computed from the recording's numbers. One histogram is $d \times b \times c \times s = 200 \times 256 \times 2 \times 4 = 409\,600$ bytes. In vertical partitioning, what moves is a bit-map of which side each of the $10^7$ rows went to: $10^7 / 8 = 1.25$ MB per level.
:::

```python
import numpy as np

n, d = 10**7, 200
print("horizontal, 100 workers: rows per worker =", n // 100)
print("horizontal, 4 workers: rows per worker =", n // 4, " features each =", d)
print("vertical, 4 workers: rows per worker =", n, " features each =", d // 4)
print("records 100, 4 workers, horizontal:", [25] * 4, " features 20 vertical:", [5] * 4)

rng = np.random.default_rng(3)
rows, feats = 4000, 8
X = rng.integers(0, 4, size=(rows, feats))
y = (X[:, 5] >= 2).astype(int) ^ (rng.random(rows) < 0.1)

def hist(Xs, ys):
    return np.stack([np.stack([np.bincount(Xs[:, f][ys == c], minlength=4) for c in (0, 1)]) for f in range(Xs.shape[1])])

def best_feature(h):
    score = []
    for f in range(h.shape[0]):
        tot = h[f].sum()
        g = 0
        for b in range(4):
            cnt = h[f, :, b].sum()
            if cnt:
                p = h[f, 1, b] / cnt
                g += cnt / tot * (1 - p**2 - (1 - p) ** 2)
        score.append(g)
    return int(np.argmin(score)), score

full = hist(X, y)
parts = np.array_split(np.arange(rows), 4)
merged = sum(hist(X[i], y[i]) for i in parts)
print("row partition: summed local histograms equal the global one:", bool((merged == full).all()))
cols = np.array_split(np.arange(feats), 4)
local_best = [(best_feature(hist(X[:, c], y))[1]) for c in cols]
flat = [s for sc in local_best for s in sc]
print("column partition: workers hold features", [c.tolist() for c in cols])
print("global best feature (single machine):", best_feature(full)[0], " from column workers:", int(np.argmin(flat)))
print("weighted Gini per feature:", [round(float(v), 3) for v in best_feature(full)[1]])

d_, b, c, s = 200, 256, 2, 4
hist_bytes = d_ * b * c * s
bitmap = n / 8
print("one histogram: %.1f KB; bitmap: %.2f MB" % (hist_bytes / 1e3, bitmap / 1e6))
for lvl in range(0, 8):
    rows_mb = 2**lvl * hist_bytes / 1e6
    print("level %d: rows send %.2f MB, columns send %.2f MB" % (lvl, rows_mb, bitmap / 1e6))
print("break-even 2^l = %.2f" % (bitmap / hist_bytes))
```

**Reading the output**

- Horizontal with 100 workers: 100 000 rows each. With 4 workers: 2 500 000 rows each, all 200 features.
- Vertical with 4 workers: all $10^7$ rows each, 50 features each.
- The hand example matches: 25 records each and 5 features each.
- Summing the four row workers' local histograms gives exactly the global histogram, so row partitioning loses nothing.
- Column workers hold features 0-1, 2-3, 4-5, 6-7. Each finds a best local split, and the best of the four equals the single-machine best (feature 5, weighted Gini 0.164).
- One histogram is 409.6 KB and the bit-map is 1.25 MB.
- Rows send 0.41 MB at level 0 and 0.82 MB at level 1, cheaper than 1.25 MB. From level 2 (1.64 MB) the columns win. At level 7 rows send 52.43 MB, about 42 times the bit-map.
- Break-even: $2^{\ell} = 3.05$, between levels 1 and 2.
- Failure case: columns look cheaper but every worker must hold all labels, and balancing 200 features over 32 workers leaves some with 7 and some with 6.

**Line by line**

- `np.array_split(np.arange(rows), 4)` makes the four row slices. The column version splits `np.arange(feats)`.
- `hist(X[i], y[i])` is the per-worker table of class counts per bin. Adding the four tables is the all-reduce.

## A credit card example

- A credit-card fraud check uses, say, about 40 features per transaction.
- The features go through a decision tree, a neural network, a support vector machine or whichever algorithm has been parallelised.
- Suppose 10 million transactions arrive every hour.
- UPI payments run to about a billion transactions a day (a rough figure).
- One easy rule: set a threshold, for example Rs 500. Transactions below it are not examined; larger ones are.
  - The same applies to a card: a very small amount is not checked, but a foreign transaction on an international card is.
  - A card may suddenly be blocked. An AI model flags it, then a human in the loop must act, call the cardholder, and settle it within about a minute.
  - That is the pace at which the algorithm must run.
- Splitting the data:
  - by card number, for all cards issued by the bank;
  - by region, so that each region's GPUs work in parallel.
- Splitting by region is horizontal partitioning with a group-by on a feature. The load may not balance.
  - Suppose people in the south spend less after 8 pm and people in the north spend more.
  - Some GPUs then have little work and sit idle.
- So the question: split horizontally, as in zones, or vertically?
- Continuous features, such as an amount between Rs 10 and Rs 11 or between Rs 10 and Rs 13: the best optimisation, using common sense, is to avoid work.
- The same ideas apply to edge devices, with massive scale on both sides.

## The Histogram Subtraction Trick

### The situation

- A parent node holds 1000 samples. A binary tree gives it two children.
- Suppose the environment is heterogeneous: the GPU specifications differ.
- Then the 1000 jobs can be divided unequally, say 300 to a weaker compute unit and 700 to a stronger one. Ways to do this are covered later in the course.
- Horizontal partitioning is logically easy, especially with a group-by, but its communication overhead is high.
- Vertical partitioning has lower communication.

### The relation

<Infographic
  src="/img/bits-mlso-m/s4-histogram-subtraction.png"
  alt="A parent histogram of 1,000 samples split into a small child of 300 samples that is built by scanning and a large child of 700 derived as parent minus small, with four example bins and a small tree marking built and derived children."
  caption="Where to look: 1. only the green 300-sample child is scanned. 2. the orange 700-sample child is parent minus small, bin by bin. 3. in the tree, B is built and D is derived at every split."
/>

<Infographic
  src="/img/bits-mlso-m/s4-subtraction-rule.png"
  alt="Rule per split: split done, build the smaller child by scanning its rows, then other equals parent minus built."
  caption="Where to look: 1. compare the two child sizes. 2. scan only the smaller. 3. derive the larger with d times b times c subtractions."
/>

$$H_{\text{parent}} = H_{\text{small}} + H_{\text{large}} \qquad\Longrightarrow\qquad H_{\text{large}} = H_{\text{parent}} - H_{\text{small}}$$

- $H$: the number of samples (or the per-bin counts) of a node.
- small and large: the child with fewer and more samples.
- With 300 and 700: $H_{\text{parent}} = 300 + 700 = 1000$ and $H_{\text{large}} = 1000 - 300 = 700$.
- Why write it mathematically: a program has to be written, and writing it needs the algorithm.
- In words: the larger child's counts are what the parent had, minus what the smaller child took.

### The saving

- Conventional scanning processes 1000 samples (300 for one child and 700 for the other).
- Optimised scanning processes only the smaller child, 300 samples: a 70 percent saving.
- Speedup: $1000 / 300 = 3.33$.
- From this we see the smaller child never needs more than half the parent's sample scan.
- The idea: put the values into buckets (bins) so that counting becomes cheaper. This reduces compute.

```python
parent, small = 1000, 300
large = parent - small
print("H_large = H_parent - H_small =", parent, "-", small, "=", large)
print("scan 1000 vs scan", small, "saves %.0f%%, speedup %.2f" % (100 * (1 - small / parent), parent / small))
print("smaller child is at most half the parent:", min(small, large) <= parent / 2)

import numpy as np
parent_h = np.array([9, 6, 12, 3])
small_h = np.array([4, 1, 5, 0])
print("bins of the larger child:", (parent_h - small_h).tolist())

for f in [0.5, 0.3, 0.1, 0.01]:
    print("smaller child fraction %.2f: scanned fraction %.2f, saving %.0f%%" % (f, f, 100 * (1 - f)))
```

**Reading the output**

- $H_{\text{large}} = 1000 - 300 = 700$. Scanning 300 instead of 1000 saves 70 percent, a speedup of 3.33.
- The smaller child is at most half the parent.
- A parent histogram of bins `[9, 6, 12, 3]` minus a small child `[4, 1, 5, 0]` gives `[5, 5, 7, 3]` for the large child.
- The saving is 50 percent in the worst (balanced) case, 90 percent when the small child is 10 percent, 99 percent at 1 percent. The trick never loses.

**Line by line**

- `parent_h - small_h` is the entire trick: no pass over the large child.
- The loop prints the saving as a function of the smaller child's share.

### Histograms and communication

- In row-partitioned learning, workers reduce the smaller child's local histograms.
- If every worker retains the global parent histogram, it derives the larger child locally. No extra communication is needed for it.
- If one bucket (one node's histogram) is about 400 KB, sending only the smaller child's histograms cuts the communication by about 50 percent.
- The price: a histogram needs temporary memory.

## Partitioning a Tree Level by Level

### The setting

- Records: $N = 10^7$. Features: $d = 200$. Bins: 256. Classes: 2 (fraud, not fraud).
- Each count takes 4 bytes (32-bit).
- Workers: $P = 32$. Depth: levels 0 to 11 (12 levels in all).
- One histogram update takes 1 ns.
- $\alpha$ is the latency and the bandwidth is fixed (values assumed, see the status note).

### Compute, row partitioning

- Updates per level: $N \times d = 2 \times 10^9$.
- Per worker: $2 \times 10^9 / 32 = 6.25 \times 10^7$.
- At 1 ns per update: 62.5 ms per level.
- Over 12 levels: $12 \times 62.5 = 750$ ms.

### Communication, row partitioning

- The histograms are combined with a ring all-reduce.

$$T_{\text{ring}}(m) = 2(P-1)\,\alpha + 2\,\frac{P-1}{P}\,\frac{m}{B}$$

- $P$: number of workers.
- $\alpha$: latency of one message.
- $m$: bytes in the histograms exchanged.
- $B$: bandwidth in bytes per second.
- In words: a ring needs $2(P-1)$ message steps, and each byte crosses the wire about twice.
- At level $\ell$ the volume is $m = 2^{\ell} \times 409\,600$ bytes.

### The communication crossover

<Infographic
  src="/img/bits-mlso-m/s4-level-by-level-chart.png"
  alt="Bar chart per tree level 0 to 11: blue histogram build time constant at 62.5 ms, red all-reduce time doubling per level and crossing blue near level 9.6."
  caption="Where to look: 1. the flat blue bars at 62.5 ms. 2. the red bars doubling. 3. the crossover near level 9.6."
/>

- At shallow levels communication is hardly felt.
- Deeper in the tree it dominates. This is the communication crossover: the depth where communication costs more than compute.
- Seen in the numbers, the burden starts to show at around the 7th or 8th level.
- You cannot define the overhead in one step. Go level by level.

### Column partitioning

- The same cost can be computed for column partitioning.
- Each worker holds $\lceil 200 / 32 \rceil = 7$ features, so it scans $7 \times 10^7$ samples-features: 70 ms per level.
- The per-level message is a small bit-map broadcast.
- Totals for this example: row partitioning about 1.08 s, column partitioning about 0.84 s.

```python
import math

n, d, b, c, s, P, depth = 10**7, 200, 256, 2, 4, 32, 12
update, alpha, bandwidth = 1e-9, 5e-6, 10e9
hist = d * b * c * s
updates = n * d
per_worker = updates / P
compute = per_worker * update
print("N*d =", updates, " per worker =", per_worker, " compute per level = %.1f ms" % (compute * 1e3))

def ring(v):
    return 2 * (P - 1) / P * v / bandwidth + 2 * (P - 1) * alpha

print("histogram bytes: %d (%.1f KB)" % (hist, hist / 1e3))
for lvl in [0, 6, 11]:
    print("all-reduce at level %d: %.2f ms" % (lvl, ring(2**lvl * hist) * 1e3))
coef = 2 * (P - 1) / P * hist / bandwidth
print("crossover: 2^l = %.0f, l = %.2f" % (compute / coef, math.log2(compute / coef)))
comm_rows = sum(ring(2**l * hist) for l in range(depth))
rows_total = depth * compute + comm_rows
print("row partition: compute %.0f ms + communication %.0f ms = %.2f s" % (depth * compute * 1e3, comm_rows * 1e3, rows_total))
feats_per_worker = math.ceil(d / P)
col_compute = feats_per_worker * n * update
bitmap_time = n / 8 / bandwidth + alpha * math.log2(P)
cols_total = depth * (col_compute + bitmap_time)
print("column partition: %d features per worker, %.0f ms compute, bitmap %.3f ms per level, total %.2f s" % (feats_per_worker, col_compute * 1e3, bitmap_time * 1e3, cols_total))
```

**Reading the output**

- Compute per level: 62.5 ms. One histogram is 409 600 bytes.
- All-reduce time: 0.39 ms at level 0, 5.39 ms at level 6, 162.84 ms at level 11.
- The crossover is at $2^{\ell} = 788$, so $\ell = 9.62$: from level 10 communication costs more than compute. Before that it is smaller but already growing.
- Row total: $750 + 329 = 1.08$ s, matching the total above.
- Column total: 7 features per worker, 70 ms compute, 0.150 ms for the bit-map, total 0.84 s, matching the totals above.
- Failure case: if $\alpha$ and $B$ differ from the assumed values the totals shift. Check them for your own cluster.

**Line by line**

- `ring(v)` is the all-reduce time of $v$ bytes on the ring.
- `math.log2(compute / coef)` solves "compute per level equals the bandwidth term" for the level.
- `bitmap_time` uses a broadcast of $n/8$ bytes plus a latency term $\alpha \log_2 P$.

:::note Added for this site
- Putting the smaller-child trick into the row model: only 2048 histograms are exchanged instead of 4095, and at most half the updates are done per level after the root.
:::

```python
n, d, b, c, s, P, depth = 10**7, 200, 256, 2, 4, 32, 12
update, alpha, bandwidth = 1e-9, 5e-6, 10e9
hist = d * b * c * s
compute = n * d / P * update
latency = 2 * (P - 1) * alpha
per_byte = 2 * (P - 1) / P / bandwidth
all_nodes = sum(2**l for l in range(depth))
small_only = 1 + sum(2 ** (l - 1) for l in range(1, depth))
print("histograms exchanged without subtraction:", all_nodes)
print("histograms exchanged with subtraction:   ", small_only, "(%.1f%% of the first)" % (100 * small_only / all_nodes))
comm_full = per_byte * all_nodes * hist + depth * latency
comm_sub = per_byte * small_only * hist + depth * latency
comp_full = depth * compute
comp_sub = compute + (depth - 1) * compute / 2
print("communication: %.1f ms -> %.1f ms" % (comm_full * 1e3, comm_sub * 1e3))
print("compute: %.0f ms -> at most %.1f ms" % (comp_full * 1e3, comp_sub * 1e3))
print("total: %.2f s -> at most %.2f s" % (comp_full + comm_full, comp_sub + comm_sub))
```

**Reading the output**

- Exchanged histograms halve from 4095 to 2048.
- Communication falls from 328.7 ms to 166.2 ms.
- Compute falls from 750 ms to at most 406.2 ms.
- Total: 1.08 s becomes at most 0.57 s, below even the column partitioning (0.84 s).
- Surprise: plain row partitioning loses to columns, but row partitioning with the trick beats both.
- Not verified: these are model numbers. No timing was run on a cluster.

**Line by line**

- `small_only` counts the root plus one smaller child per split.
- `comp_sub` is the root level in full plus half of every other level.

### Choosing the communication pattern

- Once the data is partitioned, the partial results must be shared. Share the computed outcomes.
- The ring topology is the easiest to implement. A tree-based scheme is the other common option.
- You do not need to write the algorithm. You state whether you want a tree-based or a ring-based scheme.
- Topologies seen earlier in the course: ring, grid, one-to-all.
  - Ring: the easiest to build.
  - Grid: good for small grids, but needs physical links between the workers, like a grid of separate hardware units integrated together.
- You decide, when the data set has a large number of features. The deciding parameters are memory, compute, communication overhead and the number of workers.
- As the number of workers rises, the number of racks rises, and with it the communication challenge.

## Common mistakes

- Mistake: choosing row or column partitioning by memory alone.
  - Why it feels right: memory is the first limit one meets.
  - Do instead: compare per-level traffic. Rows win only at the first one or two levels in this example.
- Mistake: quoting a total with no latency and bandwidth.
  - Why it feels right: the compute is the part you can count.
  - Do instead: state $\alpha$ and $B$ and compute the crossover level.
- Mistake: scanning both children of a node.
  - Why it feels right: each child needs its own histogram.
  - Do instead: scan the smaller child and subtract.
- Mistake: splitting by region and assuming balance.
  - Why it feels right: equal territories look equal.
  - Do instead: measure the load per region. Spending patterns differ.

## Practice questions

:::note Added for this site
- The recording had no quiz. These questions are written for the site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> A table has $10^6$ rows and 40 features. With 8 workers, how many rows or features does each hold under each partition?</summary>

- Horizontal: $10^6 / 8 = 125\,000$ rows each, 40 features.
- Vertical: $40 / 8 = 5$ features each, $10^6$ rows.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A parent has 1000 samples and the smaller child 300. How many samples are scanned and what is the speedup?</summary>

- Scan only the 300.
- Speedup is $1000 / 300 = 3.33$, a saving of 70 percent.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Why is the smaller child never more than half the parent?</summary>

- The two children together hold all parent samples.
- The smaller of two numbers that sum to $n$ is at most $n/2$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> With $N = 10^7$, $d = 200$ and $P = 32$, find the histogram updates per worker per level and the time at 1 ns each.</summary>

- $N d = 2 \times 10^9$; divided by 32 is $6.25 \times 10^7$.
- Time: 62.5 ms per level.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> One histogram is 409 600 bytes and the bit-map is 1.25 MB. At which level do columns become cheaper than rows in traffic?</summary>

- Rows send $2^{\ell} \times 0.4096$ MB.
- Equal at $2^{\ell} = 3.05$. At level 2 rows send 1.64 MB, more than 1.25 MB. So level 2.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Why can the smaller-child trick still help when one child holds 99 percent of the samples?</summary>

- The smaller child holds 1 percent, so only 1 percent is scanned.
- The saving is 99 percent. The worst case is a perfectly even split, which still saves 50 percent.

</details>

## Go deeper

- The ring all-reduce and the $\alpha$-$\beta$ model: [Clusters](/docs/bits/ml-system-optimization/session-4/clusters) in the other set.
- Strong scaling with this cost model: lab `MlsoStrongScalingLab` on that page.

## Check yourself

- I can partition a table by rows or columns and say what each worker stores.
- I can use $H_{\text{large}} = H_{\text{parent}} - H_{\text{small}}$ and state the saving.
- I can cost one tree level with a compute term and a ring all-reduce term.

## Where to go next

- Next: [Balancing subtrees and GPU histogram contention](/docs/bits/mlso-madhusudhanan/session-4/balancing-and-gpu-histograms).
- Related: [Clusters](/docs/bits/ml-system-optimization/session-4/clusters) for the $\alpha$-$\beta$ cost of a message.
