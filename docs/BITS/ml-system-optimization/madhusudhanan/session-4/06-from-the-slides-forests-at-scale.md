---
id: bits-mlsom-s4-slides-forests-at-scale
title: "From the Slides: Feature Subsampling, Planning a 500-Tree Forest, Oblivious Trees, Out-of-Bag Error and Forests vs Boosting"
sidebar_label: "6 · From the slides: forests at scale"
sidebar_position: 6
slug: /bits/mlso-madhusudhanan/session-4/slides-forests-at-scale
description: "Slide-only notes for the rest of the Parallel Trees and Forests deck: what feature subsampling saves, a 500-tree forest on 128 cores, replicating or sharding data, oblivious trees for fast inference, CPU against GPU scoring, out-of-bag error in parallel, and why boosting parallelises only within each tree."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** A forest's trees are independent, so it scales across machines almost for free once the data is replicated, while boosting chains its trees and can only use parallelism inside each one.

:::note From the slides, not yet covered in class
- Deck `MLSO_Session_5_new.pptx` ("ML System Optimization, Session 5: Parallel Trees and Forests"), slides 17 to 26.
- The class of 29 November 2026 stopped around slides 16 and 17 and said the rest would continue in a later class. These notes follow the slides in their order. When that class happens, this page should be rebuilt to follow it.
- Four code blocks were run with Python 3.9.6 (standard library only). Every number is printed by a block and matches the slide.
- All times are the slides' model-based estimates (assumed costs such as 2 ns per update), not measurements.
:::

:::tip Before you start
- Random forests, the four ways to parallelise them and Poisson weights: [Four Ways to Parallelize a Forest](/docs/bits/mlso-madhusudhanan/session-4/random-forest-at-scale).
- Ring all-reduce and histogram traffic: [Row vs Column Partitioning](/docs/bits/mlso-madhusudhanan/session-4/partitioning-and-histograms).
- Reading time: about 30 minutes, plus 3 minutes to run the code. After this chapter you can:
  - plan the time, speedup and memory of a forest on a cluster;
  - explain why oblivious trees score fast on GPUs;
  - say why boosting stops scaling where a forest keeps going.
:::

## In 30 seconds

- A forest is 500 separate trees. Give every core one tree and the job is over in a few rounds.
- Everyday example: 500 exam papers marked by 128 teachers. Each marks about four; nobody waits for anybody.
- Boosting is different: each tree corrects the mistakes of the one before, like a relay race. More runners do not shorten the relay.
- Analogy: copy the textbook to every teacher once (replicate) rather than passing pages around for every paper (shard).

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Feature subsampling | Each split tries only $m$ of the $d$ features | $m = \sqrt{400} = 20$ |
| Round | One batch of trees trained at once, one per worker | 128 trees per round |
| Replicate | Every node holds the whole data set | 1.6 GB on each of 8 nodes |
| Shard | Each node holds a part | 0.4 GB each on 4 nodes |
| Oblivious tree | Every node of a level uses the same test | Leaf index from 12 bits |
| Warp | 32 GPU threads that step together | 32 queries at once |
| Out-of-bag (OOB) | Samples a tree never saw (weight 0) | About 184 of 500 trees per sample |
| Boosting | Trees trained in sequence, each fitting the last one's errors | 256 rounds |

## The big picture

<Infographic
  src="/img/bits-mlso-m/s4-choosing-strategy.png"
  alt="Decision flow: if the data fits in node memory, replicate it and spread trees across nodes; if not, shard rows with histogram subtraction or columns. Inside each node use LPT subtrees or GPU privatised histograms, serve with oblivious trees, and run boosting only on as many workers as keep efficiency at 50% or more."
  caption="Where to look: 1. the first question, does the data fit. 2. the two branches. 3. the bottom box: boosting gets only as many workers as stay efficient."
/>

## What Feature Subsampling Saves

- Per node the scan touches $m$ features instead of $d$, over the about $0.632\,n$ distinct samples with nonzero weight.

$$C_{\text{tree}} \approx \kappa \cdot 0.632\,n \cdot m \cdot h$$

- In words: a tree costs the time per update $\kappa$, times the distinct samples in its bootstrap, times the features tried per split, times the depth.

$$\frac{C_{\text{tree}}(d)}{C_{\text{tree}}(m)} = \frac{d}{m} = \sqrt{d} \quad (m = \sqrt{d})$$

- In words: trying $\sqrt{d}$ features instead of all $d$ makes each tree $\sqrt{d}$ times cheaper; $d = 400$ gives 20 times less work per tree, but also less feature-level parallelism.
- Each node draws its own random subset, so different trees split on different features, which decorrelates them.
- Common defaults: $m = \sqrt{d}$ for classification, $d/3$ for regression. Smaller $m$ is cheaper and makes the trees less alike.

<Infographic
  src="/img/bits-mlso-m/s4-subsampling-cost.png"
  alt="Bars of serial training time for 500 trees: 5,056 s with all 400 features, 253 s with 20 features."
  caption="Where to look: 1. the red bar, all features: 5,056 s. 2. the blue bar, m = 20: 253 s. 3. a 20 times saving before any parallelism."
/>

<Infographic
  src="/img/bits-mlso-m/s4-subsampling-subsets.png"
  alt="Three nodes of a tree, each scanning a different random set of 20 of the 400 features."
  caption="Where to look: 1. each node has its own feature set. 2. each scans 1/20 of the columns. 3. different trees end up splitting on different features."
/>

```python
import math

n, d, h, kappa, T = 10**6, 400, 20, 2e-9, 500
distinct = 0.632 * n
for m in [d, round(math.sqrt(d))]:
    c_tree = kappa * distinct * m * h
    print(f"m = {m:>3}: one tree {c_tree:.3f} s, forest of {T} trees {T * c_tree:,.1f} s")
print("saving factor d/m =", d / round(math.sqrt(d)))
```

Output:

```text
m = 400: one tree 10.112 s, forest of 500 trees 5,056.0 s
m =  20: one tree 0.506 s, forest of 500 trees 252.8 s
saving factor d/m = 20.0
```

**Reading the output.**

- One tree costs 10.112 s with all features and 0.506 s with 20; the forest goes from 5,056 s to 252.8 s, as on the slide.
- If the saving printed 400, the code divided by $m$ squared instead of $m$.

**Line by line.**

- `0.632 * n` is the number of distinct samples a bootstrap uses ($1 - e^{-1}$ of them).
- `round(math.sqrt(d))` is the usual $m$ for classification.

## Planning a 500-Tree Forest

- Given (assumed): $T = 500$ trees, $n = 10^6$, $d = 400$ FP32 features, $m = 20$, depth $h = 20$, $\kappa = 2$ ns.
- Cluster: 8 nodes by 16 cores = 128 workers, tree-level parallelism.
- Data replicated to every node with a pipelined broadcast at 10 GB/s. Per core: Poisson weights (1 byte per sample) and sample indices (4 bytes per sample).

$$T_{\text{train}} = \left\lceil \frac{500}{128} \right\rceil \times 0.506 = 4 \times 0.506 = 2.02\ \text{s}$$

- In words: four rounds of trees, and a partly filled round still costs a full tree's time.

$$E = \underbrace{\frac{500}{512}}_{97.7\%} \times \underbrace{\frac{2.02}{2.18}}_{92.7\%} = 90.5\%$$

- In words: efficiency is lost twice, once to the half-empty last round and once to the broadcast.

<Infographic
  src="/img/bits-mlso-m/s4-forest-plan-timeline.png"
  alt="Timeline of the forest: a grey 0.16 s broadcast, then four training rounds of 0.506 s each; the last round trains 116 trees and leaves 12 cores idle."
  caption="Where to look: 1. the grey broadcast. 2. rounds 1 to 3, full. 3. round 4, part empty."
/>

```python
import math

T, workers, c_tree = 500, 8 * 16, 0.5056
serial = T * c_tree
rounds = math.ceil(T / workers)
train = rounds * c_tree
broadcast = 10**6 * 400 * 4 / 10e9
total = train + broadcast
speedup = serial / total
print(f"serial {serial:.1f} s, rounds {rounds}, training {train:.2f} s, broadcast {broadcast:.2f} s, total {total:.2f} s")
print(f"speedup {speedup:.0f}, efficiency {speedup / workers:.1%}")
print(f"last round trains {T - (rounds - 1) * workers} trees; free extra trees {rounds * workers - T}")
print(f"memory per node: {1.6 + 16 * (1 + 4) / 1000:.2f} GB")
print(f"sharding with 1 MB per level: {20 * 500 * 1} MB of traffic against one 1.6 GB broadcast")
```

Output:

```text
serial 252.8 s, rounds 4, training 2.02 s, broadcast 0.16 s, total 2.18 s
speedup 116, efficiency 90.5%
last round trains 116 trees; free extra trees 12
memory per node: 1.68 GB
sharding with 1 MB per level: 10000 MB of traffic against one 1.6 GB broadcast
```

**Reading the output.**

- Total 2.18 s, speedup 116 on 128 workers, efficiency 90.5%.
- The last round trains 116 trees, so 12 more trees could be added at no cost.
- Each node needs about 1.68 GB: the 1.6 GB data plus 5 MB per core.

**Line by line.**

- `math.ceil(T / workers)` counts rounds, rounding a partial round up.
- `10**6 * 400 * 4 / 10e9` is the broadcast time: bytes over bandwidth.

## Replicate or Shard the Data?

$$T_{\text{bcast}} \approx \frac{D}{B} + \alpha \log_2 N$$

- In words: replicating costs one broadcast, the data size over the bandwidth plus a latency per step of the broadcast tree.

$$V_{\text{shard}} \approx T \sum_{\ell=0}^{h-1} V_h(\ell)$$

- In words: sharding moves histogram traffic at every level of every tree.
- Rule: replicate if $D \le M_{\text{node}} - M_{\text{work}}$ (the data fits next to the training's own memory); otherwise shard.
- Example: if sharding moved even 1 MB of histograms per level, 20 levels times 500 trees is 10 GB, against one 1.6 GB broadcast.

<Infographic
  src="/img/bits-mlso-m/s4-replicate-vs-shard.png"
  alt="Left: four nodes each holding the whole data set D. Right: four nodes each holding a quarter, D/4."
  caption="Where to look: 1. replicate: N times D memory and one broadcast. 2. shard: D memory in total. 3. but sharding needs a histogram all-reduce at every level of every tree."
/>

## Fast Inference: Oblivious Trees

$$W_{\text{inf}} = Q \cdot T \cdot h \ \text{node visits}$$

- In words: scoring $Q$ queries with $T$ trees of depth $h$ visits $Q \times T \times h$ nodes.
- In an ordinary tree the 32 threads of a GPU warp follow different paths: node loads are scattered, and the warp waits for its deepest path.
- In an oblivious tree every node of a level shares one feature and threshold $(f_k, t_k)$.

$$\text{leaf}(x) = \sum_{k=0}^{h-1} 2^{k}\,[x_{f_k} > t_k]$$

- In words: each level's test gives one bit, and the bits form the leaf number. Results (1, 0, 1) give $1 + 0 + 4 =$ leaf 5. No branches.
- Split parameters to store: $2^h - 1$ nodes for an ordinary tree, $h$ levels for an oblivious one, so oblivious trees fit in cache.

<Infographic
  src="/img/bits-mlso-m/s4-oblivious-tree.png"
  alt="A depth-3 oblivious tree: every level applies the same test, and the eight leaves are numbered 0 to 7, with leaf 5 marked."
  caption="Where to look: 1. one test per level. 2. leaf 5 in red is binary 101. 3. the code below: h comparisons and shifts, then leaf[idx]."
/>

<Infographic
  src="/img/bits-mlso-m/s4-oblivious-split-nodes.png"
  alt="Bars of split parameters for depth 12: 4,095 split nodes for an ordinary tree, 12 shared splits for an oblivious tree."
  caption="Where to look: 1. the long red ordinary bar. 2. the tiny green oblivious bar."
/>

## Inference Throughput: CPU vs GPU

- Given (assumed): $Q = 10^6$ queries, $T = 300$ trees, depth $h = 12$.
- CPU: 32 cores, 5 ns per node visit, each core follows its own query's path.
- GPU: 2,000 warps in flight, 32 queries each. A warp step costs 400 ns with scattered node loads, 100 ns when all threads share the split parameters.
- Ordinary trees: average leaf depth 8, deepest path in a warp 12.

<Infographic
  src="/img/bits-mlso-m/s4-inference-warp-lanes.png"
  alt="Eight lanes of one warp: blue bars of steps on each lane's own path and grey bars of waiting for the deepest lane at 12 steps."
  caption="Where to look: 1. the blue useful steps. 2. the grey waiting. 3. every lane is held to 12 steps."
/>

<Infographic
  src="/img/bits-mlso-m/s4-inference-throughput.png"
  alt="Bars of modelled throughput: CPU 2.7 million queries per second, GPU with ordinary trees 44.4 million, GPU with oblivious trees 177.8 million."
  caption="Where to look: 1. the CPU bar. 2. ordinary GPU, 16.7 times. 3. oblivious GPU, 66.7 times; modelled, not measured."
/>

```python
Q, T, cores = 10**6, 300, 32
cpu = Q * T * 8 * 5e-9 / cores
tasks = Q * T / 32
gpu_ordinary = tasks * 12 * 400e-9 / 2000
gpu_oblivious = tasks * 12 * 100e-9 / 2000
for name, t in [("CPU", cpu), ("GPU ordinary", gpu_ordinary), ("GPU oblivious", gpu_oblivious)]:
    print(f"{name:<14} {t * 1000:8.1f} ms  {Q / t / 1e6:6.1f} M queries/s  {cpu / t:5.1f}x the CPU")
print(f"warp efficiency (8 useful of 12 steps): {8 / 12:.1%}")
h = 12
print(f"split parameters: ordinary {2**h - 1} nodes, oblivious {h} levels")
bits = [1, 0, 1]
print("results (1, 0, 1) -> leaf", sum(b << k for k, b in enumerate(bits)))
```

Output:

```text
CPU               375.0 ms     2.7 M queries/s    1.0x the CPU
GPU ordinary       22.5 ms    44.4 M queries/s   16.7x the CPU
GPU oblivious       5.6 ms   177.8 M queries/s   66.7x the CPU
warp efficiency (8 useful of 12 steps): 66.7%
split parameters: ordinary 4095 nodes, oblivious 12 levels
results (1, 0, 1) -> leaf 5
```

**Reading the output.**

- CPU 375 ms, ordinary GPU 22.5 ms, oblivious GPU 5.6 ms for a million queries.
- The warp wastes a third of its steps waiting (66.7% efficiency); oblivious trees remove the waiting and the scattered loads, a further 4 times.

**Line by line.**

- `Q * T / 32` counts warp tasks: one task scores 32 queries on one tree.
- `sum(b << k ...)` builds the leaf index from the test bits.

## Out-of-Bag Error in Parallel

$$V_p[i, c] = \sum_{t \in T_p} [K_i^{(t)} = 0]\,[f_t(x_i) = c]$$

- In words: each worker counts, for every sample, the class votes of its own trees that did not see that sample.

$$\text{OOB} = \frac{1}{n} \sum_{i=1}^{n} \left[\arg\max_c V[i, c] \neq y_i\right]$$

- In words: after one reduction $V = \sum_p V_p$, the out-of-bag error is the fraction of samples whose majority out-of-bag vote is wrong.
- Each sample is out-of-bag for about $0.368\,T$ trees: 184 votes for $T = 500$.
- One reduction of $n \times c$ counts: $n = 10^6$, $c = 2$, 4 bytes gives 8 MB.
- Example: $V[i] = (120, 64)$ but the true label is class 2: misclassified, adding $1/n$ to the error.

<Infographic
  src="/img/bits-mlso-m/s4-oob-reduction.png"
  alt="Four workers each fill a local vote matrix from their own trees, one reduction sums them, and argmax against the label gives the out-of-bag error."
  caption="Where to look: 1. local votes with no communication. 2. one 8 MB reduction. 3. a tree of log2 P steps at the bottom."
/>

<Infographic
  src="/img/bits-mlso-m/s4-oob-vs-holdout.png"
  alt="Two bars: a held-out set trains on 80% and validates on 20%; out-of-bag trains on 100% and validates each tree on about 36.8%."
  caption="Where to look: 1. the held-out split wastes 20% of the data. 2. OOB uses all of it."
/>

## Forests vs Boosting: The Dependency

$$F_m(x) = F_{m-1}(x) + \nu\,h_m(x)$$

- In words: boosting adds one tree $h_m$ at a time, scaled by a learning rate $\nu$ (typically 0.01 to 0.3).

$$r_i^{(m)} = -\left.\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right|_{F = F_{m-1}}$$

- In words: tree $m$ is fitted to the residuals the previous model left; for squared loss $r_i = y_i - F_{m-1}(x_i)$.

$$T_\infty^{\text{RF}} \approx t_{\text{tree}}, \qquad T_\infty^{\text{GB}} \ge M \cdot t_{\text{serial}}$$

- In words: with unlimited workers a forest takes about one tree's time, while boosting still runs its $M$ trees one after another.
- With $M = 256$ and at least 1 s of serial work per tree, boosting can never finish in under 256 s.
- Inside each boosting tree all of this session's techniques still apply: data-parallel histograms, feature-parallel split search, node-parallel levels. Only the across-tree level is lost.

<Infographic
  src="/img/bits-mlso-m/s4-forest-vs-boosting-graphs.png"
  alt="Two dependency graphs: five forest trees with no edges, and five boosting trees in a chain, plus the three kinds of parallelism still available inside each boosting tree."
  caption="Where to look: 1. forest trees are independent. 2. boosting trees form a chain. 3. the three blue bars: what still parallelises inside a tree."
/>

<Infographic
  src="/img/bits-mlso-m/s4-forest-vs-boosting-span.png"
  alt="Elapsed time with unlimited workers: the forest finishes in one tree's time, boosting runs trees h1 to hM one after another."
  caption="Where to look: 1. the single green forest bar. 2. the long red boosting chain."
/>

## Forest vs Boosting on 64 Workers

- Given (assumed): forest $T = 256$ trees, boosting $M = 256$ rounds, one tree = 40 s on one worker.

$$T_{\text{tree}}(P) = 1 + \frac{39}{P} + 0.2 \log_2 P \ \text{s}$$

- In words: a boosting tree on $P$ workers has 1 s of serial bookkeeping, 39 s of histogram work shared by $P$, and a reduction cost that grows with each doubling of workers.

$$P^* = \frac{39 \ln 2}{0.2} \approx 135, \qquad E(P) = \frac{40}{P\,T_{\text{tree}}(P)}$$

- In words: one boosting tree is fastest on about 135 workers, but efficiency, serial time over total worker-time, falls much earlier.

<Infographic
  src="/img/bits-mlso-m/s4-boosting-efficiency.png"
  alt="Efficiency against workers: the forest stays near 100%, boosting falls below 50% after 21 workers and reaches 22% at 64."
  caption="Where to look: 1. the flat forest line. 2. the falling boosting curve. 3. the points at P = 21 (51%) and P = 64 (22%)."
/>

<Infographic
  src="/img/bits-mlso-m/s4-boosting-worker-time.png"
  alt="Worker-seconds: forest on 64 workers 10,240, boosting on 64 workers 46,029, boosting on 21 workers 20,083."
  caption="Where to look: 1. the green forest bar. 2. boosting on 64 uses 4.5 times the forest's worker-time. 3. boosting on 21 uses less than half of that."
/>

```python
import math

T, n, c = 500, 10**6, 2
print(f"out-of-bag votes per sample: {math.exp(-1) * T:.0f}")
print(f"vote matrix to reduce: {n * c * 4 / 1e6:.0f} MB")

def boost_tree(p):
    return 1 + 39 / p + 0.2 * math.log2(p)

P, M, t1 = 64, 256, 40
forest = math.ceil(256 / P) * t1
boosting = M * boost_tree(P)
print(f"forest on {P}: {forest} s, speedup {256 * t1 / forest:.0f}")
print(f"boosting tree on {P}: {boost_tree(P):.3f} s, total {boosting:.1f} s, speedup {256 * t1 / boosting:.1f}, efficiency {t1 / (P * boost_tree(P)):.0%}")
best = 39 * math.log(2) / 0.2
print(f"best P for one boosting tree: {best:.0f}, time {boost_tree(best):.2f} s")
last = max(p for p in range(1, 200) if t1 / (p * boost_tree(p)) >= 0.5)
print(f"largest P with efficiency >= 50%: {last} (E = {t1 / (last * boost_tree(last)):.1%})")
print(f"worker-seconds: forest {P * forest}, boosting 64 {P * boosting:.0f}, boosting 21 {21 * M * boost_tree(21):.0f}")
print(f"boosting can never finish under {M * 1} s (M trees x 1 s serial each)")
```

Output:

```text
out-of-bag votes per sample: 184
vote matrix to reduce: 8 MB
forest on 64: 160 s, speedup 64
boosting tree on 64: 2.809 s, total 719.2 s, speedup 14.2, efficiency 22%
best P for one boosting tree: 135, time 2.70 s
largest P with efficiency >= 50%: 21 (E = 51.0%)
worker-seconds: forest 10240, boosting 64 46029, boosting 21 20083
boosting can never finish under 256 s (M trees x 1 s serial each)
```

**Reading the output.**

- Forest on 64 workers: 160 s, speedup 64, perfect.
- Boosting: 2.809 s per tree, 719.2 s in total, speedup 14.2, efficiency 22%.
- One boosting tree is fastest at about 135 workers (2.70 s), only 4% faster than at 64.
- The largest $P$ with efficiency of 50% or more is 21. Run boosting on about 21 workers and give the rest to other jobs.
- The surprise: on 64 workers the forest is 4.5 times faster, although each tree is the same 40 s of work. Only the dependency differs.

**Line by line.**

- `39 * math.log(2) / 0.2` sets the derivative $-39/P^2 + 0.2/(P \ln 2)$ to zero.
- `max(p for p in range(1, 200) if ...)` finds the last worker count that keeps half the worker-time useful.

## Summary: Strategies and Their Costs

<Infographic
  src="/img/bits-mlso-m/s4-strategies-summary.png"
  alt="Table of strategies: split scan within a feature, rows, columns, subtrees, whole trees, inference and boosting, with their parallelism, communication and key formula."
  caption="Where to look: 1. the parallelism column: n/P, d/P, T, Q times T. 2. the communication column. 3. boosting: inside each tree only, reductions every level."
/>

## Choosing a Strategy

- Does the data fit in node memory? Yes: replicate it and spread trees across nodes. No: shard rows with histogram subtraction, or columns.
- Inside each node: LPT for subtrees, or GPU privatised histograms.
- Serving on GPUs: oblivious trees.
- Boosting: only as many workers as keep efficiency at 50% or more.
- What the worked examples showed:
  - partitioning: subtraction makes row partitioning fastest (0.57 s or less);
  - subtree scheduling: LPT within 7% of optimal (15 against 14 s);
  - 500-tree forest: 90.5% efficiency on 128 cores;
  - inference: oblivious trees 66.7 times the CPU, 4 times ordinary GPU trees;
  - forest against boosting: boosting efficient only up to 21 workers.

$$T_P \approx \frac{W}{P} + S + T_{\text{comm}} + T_{\text{imb}}$$

- In words: Brent's bound extended with communication and load imbalance; each technique of the session targets one term.

## Common mistakes

- Mistake: sharding data that fits in memory.
  - Why it feels right: sharding sounds more scalable.
  - Instead: one broadcast beats an all-reduce at every level of every tree.
- Mistake: giving boosting every available worker.
  - Why it feels right: it worked for the forest.
  - Instead: boosting's trees form a chain; past about 21 workers here, extra workers mostly wait.
- Mistake: ignoring the last partial round.
  - Why it feels right: 500/128 is "about 3.9".
  - Instead: round up; the fourth round costs a full tree time, so 12 trees are free.
- Mistake: comparing modelled GPU throughput with a measured CPU number.
  - Why it feels right: both are queries per second.
  - Instead: compare like with like; these are model estimates.

## Practice questions

:::note Added for this site
- These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> How many rounds does a 300-tree forest need on 128 workers, and how many trees are free?</summary>

- $\lceil 300/128 \rceil = 3$ rounds.
- $3 \times 128 - 300 = 84$ trees could be added at no cost.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> An oblivious tree of depth 4 gives test results (0, 1, 1, 0). Which leaf?</summary>

- $0 \times 1 + 1 \times 2 + 1 \times 4 + 0 \times 8 = 6$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> With d = 900, how much cheaper is a tree that tries √d features per split?</summary>

- $m = 30$, so $d/m = 30$ times cheaper.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Using the boosting model, what is the efficiency on 8 workers?</summary>

- $T_{\text{tree}}(8) = 1 + 39/8 + 0.2 \times 3 = 6.475$ s.
- $E = 40 / (8 \times 6.475) = 77\%$.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Why can a forest's out-of-bag error be computed with almost no extra cost?</summary>

- Each worker already knows which samples each of its trees left out (weight 0).
- It fills a local vote matrix without communication; one 8 MB reduction and one pass over the samples give the error. No hold-out set and no extra training run.

</details>

## Go deeper

- L. Breiman (2001), "Random forests"; L. Prokhorenkova et al. (2018), CatBoost; J. H. Friedman (2001), gradient boosting: cited on the slides; not re-opened for these notes.

## Check yourself

- I can plan rounds, time, speedup and memory for a forest on a cluster.
- I can decide between replicating and sharding.
- I can explain why oblivious trees suit GPUs.
- I can say why boosting stops scaling where a forest keeps going.

## Where to go next

- Back to [Four Ways to Parallelize a Forest](/docs/bits/mlso-madhusudhanan/session-4/random-forest-at-scale).
- Next session: [Scaling Clusters](/docs/bits/mlso-madhusudhanan/session-5/clusters-and-scaling).
