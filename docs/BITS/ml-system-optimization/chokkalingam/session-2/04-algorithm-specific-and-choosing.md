---
id: bits-mlso-s2-algorithm-specific-and-choosing
title: "Algorithm-specific parallelism and choosing a paradigm"
sidebar_label: "4 · Algorithm-specific and choosing"
sidebar_position: 4
slug: /bits/ml-system-optimization/session-2/algorithm-specific-and-choosing
description: "How merge sort, block matrix multiplication and Strassen's algorithm expose parallelism, why work and span cap the speedup, how a combine step acts like Amdahl's sequential part, how to choose between DLP, TLP and ASP, and the 15 review questions."
tags: [bits, ml-system-optimization]
---

**In one line.** An algorithm's own structure shows which parts run at once and which must wait; the work divided by the span caps the speedup, and one question flow picks between DLP, TLP and ASP.

:::note Source and status
- Class of Prof. S P Chokkalingam.
- This chapter follows the class meeting of 1 November 2026 and deck 2 (algorithm-specific parallelism, the comparison, the decision flow and the 15-question review).
- The four code blocks were run with Python 3.12 and numpy.
- The text of the 15 review questions is reconstructed from how they were discussed; where the answer options were not recorded only the correct answer is given.
- Strassen's seven products are checked numerically on random 8 by 8 matrices, not timed.
:::

:::tip Before you start
- You should know the overhead model and the Amdahl-style sequential part: see [Overhead and best N](/docs/bits/ml-system-optimization/session-2/overhead-model).
- You should know merge sort and the Master Theorem from Session 1: see the [Session 1 cheatsheet](/docs/bits/ml-system-optimization/session-1/cheatsheet).
- You should know DLP and TLP: see [Data-level parallelism](/docs/bits/ml-system-optimization/session-2/data-level-parallelism) and [Task-level parallelism](/docs/bits/ml-system-optimization/session-2/task-level-parallelism).
- Reading time: about 50 minutes, plus 10 minutes to run the code.
- After this chapter you can:
  - trace a parallel merge sort and compute its speedup;
  - compute work, span and the parallelism limit for a computation;
  - choose between DLP, TLP and ASP for a workload and answer the review questions.
:::

## In 30 seconds

- Everyday example: sorting a huge log across 3 machines. Each sorts its own shard, but the result is not in one global order until the shards are merged.
- Algorithm-specific parallelism (ASP) uses the algorithm's own mathematics to decide how to split and how to combine.
- Analogy: building a bridge from both banks. The two halves go up at once, but the final joining span needs both finished.
- The joining step plays the role of the sequential part in Amdahl's law, and it sets the ceiling.
- A three-question flow tells you whether a problem is data-level, task-level or algorithm-specific.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| ASP | Algorithm-specific parallelism: structure decides the split | Merge sort halves |
| Divide and conquer | Split, solve the pieces, combine | Merge sort, FFT |
| Work $W$ | Total cost of all operations | $n \log_2 n$ for merge sort |
| Span $D$ | Cost of the longest chain of dependent operations | About $2n$ for merge sort |
| Parallelism $W/D$ | Upper bound on speedup | $(\log_2 n)/2$ |
| Combine step | The part that needs all sub-results | The final merge |
| Block (tile) | A sub-matrix | $A_{11}$ in a 2 by 2 split |
| Strassen | Matrix product with 7 block products instead of 8 | Exponent 2.81 |

## Let the algorithm decide the split

- Sorting a 1 TB training log by timestamp across 3 machines shows why splitting the data arbitrarily is not enough.
- Sorting three separate shards is not enough: their results must still be combined into one global order.
- There are two standard ways: merge the sorted shards afterwards, or range-partition the data first so each machine holds one key range (Spark uses the second).
- Algorithm-specific parallelism (ASP) uses the mathematical structure of the algorithm itself to decide how to split the work and how to combine the partial results.
- The algorithm finds the work that can run concurrently, instead of splitting the data in an arbitrary way.
- It looks for independent sub-problems. The algorithm may also contain steps that must wait for earlier results, and those dependencies limit the speedup.
- DLP and TLP are standard terms in computer architecture. ASP is this course's category for parallelism exposed by an algorithm's structure, common in scientific computing and signal processing.

**Four structures to look for.**

- Recurrence: merge sort solves $T(n) = 2T(n/2) + O(n)$, two independent halves per level.
- Block decomposition: matrix multiplication splits into products of sub-blocks.
- Algebraic independence: output blocks $C_{ij}$ can be computed separately.
- Divide and conquer: the FFT splits a transform into even-indexed and odd-indexed halves.

```mermaid
flowchart TB
  A["Shard 1<br/>sort on M1"] --> D["Merge in timestamp order"]
  B["Shard 2<br/>sort on M2"] --> D
  C["Shard 3<br/>sort on M3"] --> D
```

- Only the final merge needs all three results. The shards sort independently.

## Parallel merge sort, step by step

- Merge sort splits the input in half, sorts each half recursively and merges the results.
- The two halves are independent, which is exactly the structure ASP uses.
- The merge starts only after both halves are sorted. This is independent work followed by a combining step.

**Steps for $n = 8$ numbers on $N = 2$ processors.**

1. Split into two halves of 4.
2. Sort both halves at once, one per processor.
3. Merge on one processor in this simple version: compare the two front items and output the smaller, one step per output element, after both halves are sorted.

**Example data.**

- Input: 38 27 43 3 9 82 10 5.
- P1 sorts 38 27 43 3 to get 3 27 38 43.
- P2 sorts 9 82 10 5 to get 5 9 10 82.
- Merge: compare 3 with 5 and take 3; compare 27 with 5 and take 5; compare 27 with 9 and take 9; and so on, giving 3 5 9 10 27 38 43 82.

**Counting steps.** Assume sorting $k$ elements costs $k \log_2 k$ steps. Then

$$T_{\text{serial}} = n\log_2 n, \qquad T_2 = \frac{n}{2}\log_2\frac{n}{2} + n$$

- In words: two halves sorted at the same time, plus one sequential merge of $n$ steps.
- For $n = 8$: $T_{\text{serial}} = 8 \times 3 = 24$ steps. $T_2 = 4 \times 2 + 8 = 16$ steps (8 for each half at the same time, plus 8 for the merge).
- Speedup $= 24/16 = 1.5$, not 2.
- The sequential merge is what holds the speedup down.

### Why merge sort speeds up only by $O(\log n)$

- Merge sort repeatedly divides the data, creating sub-problems, solving them and then merging.
- The number of levels grows as $\log_2 n$.
- Even with many processors, the dependency between sorting levels and the final merge limits the speedup. More processors cannot remove steps that must wait for earlier results.
- With unlimited processors every pair of subarrays at every level sorts concurrently, so only the merges take time, and each level waits for the one below. With one step per merged element:

$$T_\infty(n) = T_\infty\!\left(\frac{n}{2}\right) + n = n + \frac{n}{2} + \frac{n}{4} + \cdots < 2n$$

- In words: only one $T_\infty(n/2)$ term appears because the two halves run concurrently; the merge costs are a geometric series below $2n$.

| Level | Merges in parallel | Time |
| --- | --- | --- |
| Top | 1 of size $n$ | $n$ |
| 2nd | 2 of size $n/2$ | $n/2$ |
| 3rd | 4 of size $n/4$ | $n/4$ |
| Total | | less than $2n$ |

- Serially every level costs $n$ and there are $\log_2 n$ levels, giving $n\log_2 n$. In parallel each level costs only its largest merge.

$$S = \frac{n\log_2 n}{2n} = \frac{\log_2 n}{2}$$

- In words: with a sequential merge, parallel merge sort gains only a factor of $(\log_2 n)/2$.
- For $n = 2^{20} \approx 10^6$: $\log_2 n = 20$ and $S \approx 10$, even with up to $n$ processors.
- Faster parallel sorts also parallelize the merge itself (Cole, 1988).

import MlsoMergeSortLab from '@site/src/components/viz/MlsoMergeSortLab';

## Watch merge sort run on two processors

<MlsoMergeSortLab />

**What each control does**

- **Play, Step, Reset:** move through split, parallel sort and the merge, one output per tick.

**Try it yourself**

1. Step twice.
   - Both halves are sorted at the same time, so 8 steps pass for one half's worth of time.
2. Keep stepping through the merge.
   - Each output takes one step on one processor, so 8 more steps pass.
3. Read the final counter.
   - 16 steps in parallel against 24 serially gives a speedup of 1.5, not 2.

## Work, span and parallelism

- Work is the total amount of computation across all operations. It is the time on one processor.
- Span is the time along the longest chain of dependent operations. It is the time with unlimited processors.
- Parallelism is the ratio work divided by span.
- A large ratio means the algorithm has more opportunity to use multiple processors. A small ratio means less.

**Model.** Draw a computation as a directed acyclic graph: nodes are operations and edges are dependencies. The work $W$ is the total cost of all nodes. The span $D$ is the cost of the longest path. On $p$ processors:

$$T_p \ge \frac{W}{p}, \qquad T_p \ge D$$

- In words: you cannot beat the work spread over $p$ processors, and you cannot beat the longest chain.

$$T_p \le \frac{W}{p} + D$$

- In words: a good scheduler gets within the sum of the two (Brent's bound).
- Hence the speedup is at most the parallelism $W/D$, whatever the number of processors.
- For merge sort $W = n\log_2 n$ and $D \approx 2n$, so $W/D = (\log_2 n)/2$, matching the speedup above.

**Merge-sort graph for $n = 8$.**

- Eight leaf nodes feed four "merge 2" nodes, then two "merge 4" nodes, then one "merge 8" node.
- Each internal node merges its two children at a cost equal to its output size, and it is ready only when both children complete.
- $W = 3 \text{ levels} \times 8 = 24 = n\log_2 n$.
- $D = 2 + 4 + 8 = 14 \approx 2n$ along the longest path.
- $W/D \approx 1.7$.

**Worked example.** $p = 4$ and $n = 2^{20}$, so $W = 20n$.

1. Brent: $T_4 \le 20n/4 + 2n = 7n$.
2. The speedup is at least $20/7 \approx 2.9$.
3. The ceiling is $W/D = 10$.

## Matrix multiplication: blocks that never collide

- Matrix multiplication is the core operation of neural-network layers. GPU libraries compute it in blocks, also called tiles.
- Matrix multiplication can be divided into smaller block calculations. Some of these run concurrently because they calculate separate parts of the result.
- A block still needs the correct input data, and the partial results may need to be combined.
- Efficient implementations also consider memory use and communication between processors.
- Each output block is a sum of block products:

$$C_{ij} = \sum_k A_{ik}B_{kj}$$

- In words: output block $(i,j)$ is block row $i$ of $A$ times block column $j$ of $B$, summed over $k$.
- For a 2 by 2 block grid:

$$\begin{pmatrix} C_{11} & C_{12} \\ C_{21} & C_{22} \end{pmatrix} = \begin{pmatrix} A_{11}B_{11} + A_{12}B_{21} & A_{11}B_{12} + A_{12}B_{22} \\ A_{21}B_{11} + A_{22}B_{21} & A_{21}B_{12} + A_{22}B_{22} \end{pmatrix}$$

- In words: four output blocks, each needing two block products, eight products in total.
- None of the eight products needs another's result.
- With 4 processors, one per output block, each computes its two products and adds them locally. No two processors write the same block, so no locks and no synchronization are needed while multiplying.
- With 8 processors, one per product, the two products of each block come from different processors and must be added across processors. That is a small reduction step.
- $C_{11}$ depends only on block row 1 of $A$ and block column 1 of $B$. The other blocks follow the same pattern.

## Strassen's algorithm and parallelism

- Strassen's algorithm divides the matrix multiplication problem itself into smaller matrix operations.
- Its key idea is to use 7 recursive multiplications instead of the 8 of the basic block method.
- The seven products can be calculated independently, so they expose parallel work. They are formed from sums and differences of blocks, at the cost of extra block additions.
- The results are then combined using additions and subtractions.

**The seven products.**

$$\begin{aligned} M_1 &= (A_{11}+A_{22})(B_{11}+B_{22}) & M_5 &= (A_{11}+A_{12})B_{22} \\ M_2 &= (A_{21}+A_{22})B_{11} & M_6 &= (A_{21}-A_{11})(B_{11}+B_{12}) \\ M_3 &= A_{11}(B_{12}-B_{22}) & M_7 &= (A_{12}-A_{22})(B_{21}+B_{22}) \\ M_4 &= A_{22}(B_{21}-B_{11}) & & \end{aligned}$$

**The four output blocks.**

$$\begin{aligned} C_{11} &= M_1 + M_4 - M_5 + M_7 & C_{12} &= M_3 + M_5 \\ C_{21} &= M_2 + M_4 & C_{22} &= M_1 - M_2 + M_3 + M_6 \end{aligned}$$

- In words: each $M$ is one block multiplication; the output blocks are plain sums and differences of them.
- The recurrence is seven half-size subproblems plus a quadratic amount of addition work:

$$T(n) = 7\,T\!\left(\frac{n}{2}\right) + O(n^2)$$

- Distributing the 7 top-level products over $N \le 7$ processors:

$$T_N(n) = \left\lceil \frac{7}{N} \right\rceil T\!\left(\frac{n}{2}\right) + O(n^2)$$

- In words: with $N = 7$ the top level costs one product time instead of seven, while the $O(n^2)$ block additions that combine the results remain.
- Seven products and 18 block additions replace 8 products and 4 additions.
- The saving repeats at every level. For $n = 1{,}024$ (10 levels), $(7/8)^{10} \approx 0.26$, about 3.8 times fewer scalar multiplications.
- The products $M_1, \dots, M_7$ are mutually independent, so Strassen reduces the total work while keeping the parallelism.

### The complexity advantage

- Ordinary matrix multiplication has time complexity $O(n^3)$.
- Strassen's algorithm reduces the exponent to about 2.81 by reducing the number of recursive multiplications.
- The improvement can be significant for larger matrices.
- The actual performance still depends on three things: the implementation, the memory movement and the overhead.

**Derivation.** Unroll the recurrence with the additions costing $c\,n^2$ at the top. Level $i$ has $7^i$ subproblems of size $n/2^i$:

$$\text{cost of level } i = 7^i\,c\left(\frac{n}{2^i}\right)^2 = c\,n^2\left(\frac{7}{4}\right)^i$$

- In words: each level costs 7/4 times the level above it.
- Summing over the levels is a geometric series with ratio $7/4 > 1$, dominated by its last term:

$$T(n) = c\,n^2\sum_{i=0}^{\log_2 n}\left(\frac{7}{4}\right)^i = \Theta\!\left(n^{\log_2 7}\right) \approx \Theta\!\left(n^{2.81}\right)$$

- In words: the leaf level dominates, since $n^2 (7/4)^{\log_2 n} = n^{\log_2 7}$. This agrees with the Master Theorem. With 8 subproblems the same steps give $\Theta(n^3)$.
- For $n = 1{,}024$: $n^3 \approx 1.07 \times 10^9$ against $n^{2.81} \approx 2.8 \times 10^8$, a 3.8 times reduction.
- Saving one product per split compounds down the tree: $n^3$ becomes $n^{2.81}$.

## The split-and-combine pattern

- Merge sort and Strassen share one pattern: solve independent subproblems in parallel, then combine.
- With subproblem work $W_{\text{sub}}$ spread over $N$ processors:

$$T_{\text{parallel}} = \frac{W_{\text{sub}}}{N} + T_{\text{combine}}$$

- Since $T_{\text{combine}}$ does not shrink with $N$:

$$S = \frac{T_{\text{serial}}}{T_{\text{parallel}}} \le \frac{T_{\text{serial}}}{T_{\text{combine}}}$$

- In words: no matter how many processors, the speedup cannot exceed the serial time divided by the combine time.
- $T_{\text{combine}}$ plays the role of the sequential term $(1-P)\,T_{\text{serial}}$ in Amdahl's law.

| Algorithm | Parallel subproblems | Combine step |
| --- | --- | --- |
| Merge sort | Sort the two halves | Merge, $O(n)$ |
| Strassen | 7 block products | Block additions, $O(n^2)$ |
| FFT | Even and odd halves | Butterflies, $O(n)$ |

- The subproblems are independent and divide across processors. The combine step needs all their results, so it sets the ceiling.
- A caution: not every structured algorithm has a single combine step. In general the limit is the whole dependency structure, the critical path or span, which may include several dependency levels, synchronization points and communication.

### ASP in practice

| Algorithm | Parallel strategy |
| --- | --- |
| Merge sort | Sort halves concurrently, then merge |
| FFT | Recursive even-odd decomposition |
| Matrix multiplication | Block multiplication, Strassen |
| Numerical PDE solvers | Domain decomposition: each processor owns a region of the grid |

**What efficiency depends on.**

- Number of subproblems: processors help only while there are enough independent subproblems to keep them busy.
- Combine time: the combine step sets the speedup ceiling.
- Granularity: splitting further pays only while each subproblem outweighs its overhead.
- The rule: choose the split so that subproblems outnumber the processors, yet each still outweighs its overhead.

## Comparing the three paradigms

| Paradigm | Concept | Example | Hardware | Typical limit |
| --- | --- | --- | --- | --- |
| Data-level (DLP) | Same operation on many data elements | Vector addition, image filter | GPUs, SIMD units | Data movement, dependencies |
| Task-level (TLP) | Different tasks executed concurrently | Data loading during training | Multi-core CPUs, clusters | Number of tasks, longest task, imbalance |
| Algorithm-specific (ASP) | Parallelism from problem structure | Merge sort, FFT, Strassen | CPUs, GPUs, clusters | Critical path, combine steps, communication |

- DLP scales with data size, TLP with the number of tasks and ASP with the algorithm's structure.
- These are typical limits, not the only ones. Every paradigm can also be limited by memory bandwidth, overhead and dependencies.
- Use DLP to repeat the same task again and again, for example blurring every pixel of an image.
- Use TLP when there are many tasks to run at the same time.
- Use ASP when the model or computation has an algorithmic structure to exploit.

## Which paradigm fits your problem?

```mermaid
flowchart TB
  Q1{"Same operation on<br/>many data elements?"} -->|yes| DLP["DLP: split the data;<br/>watch memory bandwidth"]
  Q1 -->|no| Q2{"Several independent<br/>tasks?"}
  Q2 -->|yes| TLP["TLP: run concurrently;<br/>balance and schedule"]
  Q2 -->|no| Q3{"Recursive or algebraic<br/>structure?"}
  Q3 -->|yes| ASP["ASP: split along the structure;<br/>watch the combine step"]
```

**One training step uses all three.**

| Component | What it does | Paradigm |
| --- | --- | --- |
| CPU workers | Load and preprocess batch $k+1$ while the GPU trains on batch $k$ | TLP |
| GPU kernels | Element-wise operations on every tensor entry; matrix products computed in tiles | DLP and ASP |
| Interconnect | Gradient all-reduce: per-position sums combined over a reduction tree | DLP plus reduction |

- These are ways of exposing parallelism, not mutually exclusive categories. One workload often uses several.
- The big idea returns: the structure of the problem decides how it can be parallelized.

## Code you can run

- Block 1 counts the steps of the two-processor merge sort on the example data and shows how the unlimited-processor speedup grows only as $\log_2 n / 2$.

```python
import math

def t_serial(n):
    return n * math.log2(n)

def t_two(n):
    return (n / 2) * math.log2(n / 2) + n

n = 8
print("n=8: T_serial =", t_serial(n), " T_2 =", t_two(n), " S =", t_serial(n) / t_two(n))

def merge(left, right, counter):
    out = []
    i = j = 0
    while i < len(left) and j < len(right):
        counter[0] += 1
        if left[i] <= right[j]:
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    out.extend(left[i:]); out.extend(right[j:])
    return out

def msort(a, counter):
    if len(a) <= 1:
        return a
    mid = len(a) // 2
    return merge(msort(a[:mid], counter), msort(a[mid:], counter), counter)

data = [38, 27, 43, 3, 9, 82, 10, 5]
left = msort(data[:4], [0]); right = msort(data[4:], [0])
print("halves sorted on two processors:", left, right)
c = [0]
print("merged:", merge(left, right, c), " comparisons:", c[0])

def t_inf(n):
    return n if n == 1 else t_inf(n // 2) + n

print()
print("      n   T_serial=n*log2(n)   T_inf   S=T_serial/T_inf   log2(n)/2")
for k in (3, 10, 20):
    n = 2 ** k
    print(f"{n:8d}  {t_serial(n):18.0f}  {t_inf(n):6d}  {t_serial(n) / t_inf(n):15.2f}  {k / 2:9.1f}")
levels = [2 ** 20 / 2 ** i for i in range(21)]
print()
print("sum of level costs for n=2^20 / (2n):", round(sum(levels) / (2 * 2 ** 20), 6))
```

**Reading the output.**

- For $n = 8$, $T_{\text{serial}} = 24.0$, $T_2 = 16.0$ and $S = 1.5$. The halves sort to [3, 27, 38, 43] and [5, 9, 10, 82], and the merge gives 3 5 9 10 27 38 43 82 in 7 comparisons.
- The unlimited-processor time here is $T_\infty = 2n - 1$ (15, 2047 and 2097151), because the leaf costs one step. The speedup is 1.60, 5.00 and 10.00, against $\log_2 n / 2$ of 1.5, 5.0 and 10.0.
- For $n = 2^{20}$ the speedup is 10.00, not a million, even with unlimited processors.
- The level costs sum to $2n$ in the limit (the ratio prints 1.0).
- A wrong merge would not give a sorted list; a wrong recurrence would not match $\log_2 n / 2$.

**Line by line.**

- `merge` counts one comparison per loop step; the leftover tails need no comparison.
- `t_inf(n)` is the recurrence $T_\infty(n) = T_\infty(n/2) + n$.
- The last two lines add the geometric series $n + n/2 + \dots$ and divide by $2n$.

Block 2 builds the merge-sort graph and computes work, span and Brent's bounds.

```python
import math

def merge_sort_dag(n):
    nodes = {}
    def build(lo, size):
        if size == 1:
            nodes[(lo, size)] = (0, [])
            return (lo, size)
        a = build(lo, size // 2)
        b = build(lo + size // 2, size // 2)
        nodes[(lo, size)] = (size, [a, b])
        return (lo, size)
    root = build(0, n)
    return nodes, root

def work_span(nodes, root):
    work = sum(c for c, _ in nodes.values())
    memo = {}
    def depth(k):
        if k not in memo:
            c, kids = nodes[k]
            memo[k] = c + (max(depth(x) for x in kids) if kids else 0)
        return memo[k]
    return work, depth(root)

nodes, root = merge_sort_dag(8)
w, d = work_span(nodes, root)
print("n=8 DAG: work W =", w, " span D =", d, " W/D =", round(w / d, 2), " n*log2(n) =", 8 * 3)
print("span path 2 + 4 + 8 =", 2 + 4 + 8)

print()
n = 2 ** 20
W = n * math.log2(n)
D = 2 * n
for p in (4, 64, 10**6):
    lower = max(W / p, D)
    upper = W / p + D
    print(f"p={p:8d}  lower bound={lower / n:6.2f} n  Brent upper={upper / n:6.2f} n  speedup >= {W / upper:5.2f}  <= {W / lower:5.2f}")
print("parallelism W/D =", W / D)
```

**Reading the output.**

- For $n = 8$: $W = 24$, $D = 14$ and $W/D = 1.71$, matching the hand values.
- For $n = 2^{20}$ the parallelism $W/D$ is 10.0.
- With $p = 4$ the speedup lies between 2.86 and 4.00 (Brent gives $T_4 \le 7n$).
- With $p = 64$ it lies between 8.65 and 10.00. With a million processors both ends are 10.00.
- Doubling processors beyond the point where $W/p$ drops below $D$ changes nothing.

**Line by line.**

- Leaves cost 0 (they are inputs); an internal node costs its output size, as in the graph above.
- `depth(k)` is the longest cost path from node `k` down to a leaf; memoised so each node is visited once.
- `lower` is $\max(W/p, D)$ and `upper` is $W/p + D$.

Block 3 checks that both the 8-product and the 7-product block methods equal the ordinary product.

```python
import numpy as np

rng = np.random.default_rng(0)
A = rng.integers(-5, 6, (8, 8)).astype(float)
B = rng.integers(-5, 6, (8, 8)).astype(float)

def blocks(M):
    h = M.shape[0] // 2
    return M[:h, :h], M[:h, h:], M[h:, :h], M[h:, h:]

A11, A12, A21, A22 = blocks(A)
B11, B12, B21, B22 = blocks(B)
C11 = A11 @ B11 + A12 @ B21
C12 = A11 @ B12 + A12 @ B22
C21 = A21 @ B11 + A22 @ B21
C22 = A21 @ B12 + A22 @ B22
C = np.block([[C11, C12], [C21, C22]])
print("8 block products match A @ B:", np.allclose(C, A @ B))

M1 = (A11 + A22) @ (B11 + B22)
M2 = (A21 + A22) @ B11
M3 = A11 @ (B12 - B22)
M4 = A22 @ (B21 - B11)
M5 = (A11 + A12) @ B22
M6 = (A21 - A11) @ (B11 + B12)
M7 = (A12 - A22) @ (B21 + B22)
S = np.block([[M1 + M4 - M5 + M7, M3 + M5], [M2 + M4, M1 - M2 + M3 + M6]])
print("7 Strassen products match A @ B:", np.allclose(S, A @ B))

def mults(n, branches):
    return 1 if n == 1 else branches * mults(n // 2, branches)

print()
n = 1024
print("n=1024 scalar multiplications: 8-way", mults(n, 8), " 7-way", mults(n, 7))
print("ratio 8-way / 7-way:", round(mults(n, 8) / mults(n, 7), 2), " (7/8)^10 =", round((7 / 8) ** 10, 3))
print("n^3 =", n ** 3, " n^log2(7) =", round(n ** np.log2(7)), " log2(7) =", round(float(np.log2(7)), 4))

levels = [(7 / 4) ** i for i in range(11)]
print("level costs / (c n^2):", [round(x, 2) for x in levels[:4]], "... last", round(levels[-1], 1))
print("ratio of consecutive levels:", levels[1] / levels[0])
print("last level share of total:", round(levels[-1] / sum(levels), 3))
```

**Reading the output.**

- Both the 8-block method and the 7-product Strassen method match `A @ B`.
- For $n = 1024$ the scalar multiplications are $1{,}073{,}741{,}824$ (8-way) and $282{,}475{,}249$ (7-way). The ratio is 3.8 and $(7/8)^{10} = 0.263$.
- $\log_2 7 = 2.8074$.
- Level costs grow by 1.75 per level (1.0, 1.75, 3.06, 5.36, up to 269.4), and the last level is 43 per cent of the total.
- A wrong sign in the $M$ formulas would make `allclose` print False.

**Line by line.**

- `blocks` slices a matrix into its four quadrants.
- `np.block` reassembles four blocks into one matrix.
- `mults(n, branches)` counts scalar multiplications for a recursion with that many sub-products per level.

Block 4 shows the combine-step ceiling and runs the decision flow on four cases.

```python
def speedup_ceiling(t_serial, t_combine):
    return t_serial / t_combine

def split_combine_speedup(w_sub, t_combine, n_proc):
    t_serial = w_sub
    t_par = w_sub / n_proc + t_combine
    return t_serial / t_par

print("merge-like: W_sub = 1000, T_combine = 100")
print("  N    S      ceiling Tserial/Tcombine")
for n_proc in (2, 4, 16, 256, 10**6):
    print(f"{n_proc:7d}  {split_combine_speedup(1000.0, 100.0, n_proc):6.3f}  {speedup_ceiling(1000.0, 100.0):.1f}")

def choose(same_op_on_many, independent_tasks, recursive_structure):
    if same_op_on_many:
        return "DLP"
    if independent_tasks:
        return "TLP"
    if recursive_structure:
        return "ASP"
    return "none: dependencies dominate"

cases = {
    "1000 independent numbers, same operation": (True, False, False),
    "CPU loads next batch while GPU trains": (False, True, False),
    "sort by splitting then merging": (False, False, True),
    "chain where each step needs the last": (False, False, False),
}
print()
for name, flags in cases.items():
    print(f"{name:45s} -> {choose(*flags)}")
```

**Reading the output.**

- With $W_{\text{sub}} = 1000$ and $T_{\text{combine}} = 100$ the speedup climbs 1.667, 2.857, 6.154, 9.624 and reaches 10.000, the ceiling.
- The four cases map to DLP, TLP, ASP and no paradigm. A chain where each step needs the last offers no parallelism.
- Failure case: no number of processors lifts the speedup above 10.

**Line by line.**

- `split_combine_speedup` is $W_{\text{sub}} / (W_{\text{sub}}/N + T_{\text{combine}})$ with $T_{\text{serial}} = W_{\text{sub}}$.
- `choose` mirrors the three questions in order: DLP first, then TLP, then ASP.

## Common mistakes

1. **Sorting the shards and stopping.**
   - Why it feels right: each shard is sorted.
   - What to do: the shards must still be merged, or range-partitioned first.
2. **Expecting a parallel merge sort to scale with processors.**
   - Why it feels right: the halves are independent.
   - What to do: with a sequential merge the speedup is only $(\log_2 n)/2$, about 10 for a million elements.
3. **Believing Strassen is always faster in practice.**
   - Why it feels right: the exponent is lower.
   - What to do: implementation, memory movement and overhead decide real speed.
4. **Putting 8 processors on 8 block products and ignoring the extra add.**
   - Why it feels right: eight products, eight processors.
   - What to do: with one processor per output block no synchronization is needed; with one per product, add a small reduction.
5. **Treating the three paradigms as exclusive.**
   - Why it feels right: the flow chart gives one answer.
   - What to do: one training step uses all three.

## Practice questions

- The 15 review questions come first, with their answers and reasoning. Three added questions follow.

<details>
<summary><strong>Q1 (Easy).</strong> What is the main goal of parallelization?</summary>

- To divide work among multiple processors.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why can adding more processors sometimes make a program slower?</summary>

- Coordination and communication add overhead.
- Once the compute saved by one more processor is smaller than the overhead it adds, the time rises.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> What does DLP stand for?</summary>

- Data-level parallelism.

</details>

<details>
<summary><strong>Q4 (Easy).</strong> In data-level parallelism, what is processed in parallel?</summary>

- Many data elements, using a similar operation on each.

</details>

<details>
<summary><strong>Q5 (Easy).</strong> Which is a common example of data-level parallelism: applying the same filter to every image pixel, writing a report one sentence at a time, waiting for a file to download, or executing unrelated tasks one after another?</summary>

- Applying the same filter to every image pixel.
- It repeats the same operation across many independent elements.

</details>

<details>
<summary><strong>Q6 (Easy).</strong> What does TLP stand for?</summary>

- Task-level parallelism.

</details>

<details>
<summary><strong>Q7 (Medium).</strong> In task-level parallelism, what happens when independent tasks run concurrently?</summary>

- They can execute at the same time on different processors.
- They do not have to wait for each other, they do not merge into one data element, and the independent tasks all belong to the same program.

</details>

<details>
<summary><strong>Q8 (Medium).</strong> Two independent tasks take 4 s and 7 s. What is the ideal parallel completion time when they run together?</summary>

- 7 s. Do not add them to get 11.
- They run simultaneously, so the longest task sets the time.

</details>

<details>
<summary><strong>Q9 (Easy).</strong> What is load balancing in parallel computing?</summary>

- Distributing the work fairly across processors, so every processor carries a roughly equal load.

</details>

<details>
<summary><strong>Q10 (Medium).</strong> Why might a system schedule more tasks than it has processors?</summary>

- To keep processors busy as tasks finish.
- A free processor immediately takes the next waiting task, so none sits idle.

</details>

<details>
<summary><strong>Q11 (Easy).</strong> What is a major cost of coordination in parallel programs?</summary>

- Communication and synchronization time.
- The other options (complete removal of memory, guaranteed faster execution with automatic removal of dependencies) are not costs at all.

</details>

<details>
<summary><strong>Q12 (Easy).</strong> What does ASP stand for in this topic?</summary>

- Algorithm-specific parallelism.
- The option text "algorithmic structural parallelism" was a typo and is not the correct name.

</details>

<details>
<summary><strong>Q13 (Easy).</strong> Which sorting algorithm is used to explain parallel split and combine work?</summary>

- Merge sort.
- It splits the array into halves, sorts the halves first, then merges the two sorted halves into one array.

</details>

<details>
<summary><strong>Q14 (Medium).</strong> In parallel algorithm analysis, what does work generally represent?</summary>

- The total number of operations performed.
- Span is the longest chain of dependent operations, and work divided by span is the parallelism.

</details>

<details>
<summary><strong>Q15 (Medium).</strong> Which statement best describes parallel matrix multiplication using blocks?</summary>

- Independent block calculations can be assigned to different processors.
- The matrix is divided into blocks, each output block depends only on its own block row and column, and each processor gets independent blocks.

</details>

<details>
<summary><strong>Q16 (Stretch, added).</strong> Why is the speedup of a split-and-combine algorithm bounded by $T_{\text{serial}} / T_{\text{combine}}$?</summary>

- $T_{\text{parallel}} = W_{\text{sub}}/N + T_{\text{combine}} \ge T_{\text{combine}}$, because $W_{\text{sub}}/N$ is not negative.
- Dividing $T_{\text{serial}}$ by that gives the bound. With $W_{\text{sub}} = 1000$ and $T_{\text{combine}} = 100$ the ceiling is 10.

</details>

<details>
<summary><strong>Q17 (Stretch, added).</strong> For merge sort with $n = 2^{20}$ and $p = 4$, what are the bounds on the speedup?</summary>

- $W = 20n$ and $D = 2n$. Brent gives $T_4 \le 5n + 2n = 7n$, so $S \ge 20/7 \approx 2.9$.
- The lower bound on $T_4$ is $\max(5n, 2n) = 5n$, so $S \le 4$.

</details>

<details>
<summary><strong>Q18 (Stretch, added).</strong> Why do Strassen's seven products save work at every level, not just the top?</summary>

- Each of the 7 sub-products is itself a half-size multiplication that can use the same trick.
- Saving one product out of eight compounds: $(7/8)^{10} \approx 0.26$ for $n = 1024$, about 3.8 times fewer multiplications.

</details>

## Go deeper

- Graham (1966, 1969), Brent (1974), Cole (1988), Strassen (1969), Cooley and Tukey (1965) and Zaharia et al. (2012) are the sources behind this chapter, and Cormen, Leiserson, Rivest and Stein cover work, span and merge sort. They are cited in the deck and were not re-opened for these notes.
- Set `branches` to 6 in block 3's `mults` and see what exponent it implies; that is the "what if I could save one more product" question.

:::note Added for this site
The numerical check of Strassen's seven products, the work and span graph code, the unlimited-processor speedup table and the decision-flow function were added for these notes. Questions Q16 to Q18 were added.
:::

## Check yourself

- I can trace a parallel merge sort on 8 numbers and get a speedup of 1.5.
- I can compute work, span and the parallelism limit, and use Brent's bound.
- I can write the 2 by 2 block product and say how many processors need no synchronization.
- I can explain where $n^{2.81}$ comes from.
- I can pick between DLP, TLP and ASP with the three-question flow.

## Where to go next

- Next: [Session 3 before you start](/docs/bits/ml-system-optimization/session-3/before-you-start), where the same ideas meet real hardware: cores, caches, threads and GPUs.
- Related: [Overhead and best N](/docs/bits/ml-system-optimization/session-2/overhead-model) for the Amdahl-style limit that the combine step re-creates.
