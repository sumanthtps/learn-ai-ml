---
id: bits-mlso-s5-scheduling-and-gpu-histograms
title: "Parallel Trees and Forests: scheduling subtrees and GPU histograms"
sidebar_label: "2 · Scheduling and GPU"
sidebar_position: 2
slug: /bits/ml-system-optimization/session-5/scheduling-and-gpu-histograms
description: "Balancing uneven subtrees with longest-processing-time-first scheduling, a worked eight-subtree makespan problem, and building histograms on a GPU with privatised per-block copies."
tags: [bits, ml-system-optimization]
---

**In one line.** Below the top levels a tree splits into independent subtrees of very uneven size, so the scheduling rule decides the finish time, and on a GPU the enemy is atomic contention on shared histogram bins.

:::note Source and status
- This chapter follows deck 5 only, slides 12 to 14. There is no recording for this session yet.
- It will be rebuilt in class order when the recording is available.
- Both code blocks were run with Python 3 and numpy. Printed numbers equal the deck's worked numbers.
- The GPU timing model is not measured on hardware. The power-law skew and the 100-block count in the second block are choices made for this page.
:::

:::note Added for this site
- The brute-force check of the optimal makespan, the small-first versus largest-first demonstration in code, the simulation of colliding pairs and the skewed case are additions. The deck gives only the formulas and the worked numbers.
:::

:::tip Before you start
- Read [Parallel tree building](/docs/bits/ml-system-optimization/session-5/parallel-tree-building) for work, span and level-wise growth.
- Reading time: about 30 minutes, plus 4 minutes to run the code.
- After this chapter you can:
  - state the lower bound on the finish time of uneven tasks;
  - run LPT by hand and check it against the 4/3 bound;
  - compute a whole-tree speedup from a makespan;
  - estimate colliding atomic updates on a GPU and say how privatisation removes them.
:::

## In 30 seconds

- After the top levels, a tree is a pile of independent subtrees.
- They are not the same size, like moving boxes of very different weights.
- If you hand the heavy boxes out last, one mover is stuck holding the heaviest while others wait.
- Hand the heavy ones out first and the small ones even out the ends.
- On a GPU, thousands of threads add into the same histogram; threads that hit the same bin must take turns.
- Analogy: many cashiers writing in one shared ledger line, versus each cashier keeping a private page and adding the pages at the end.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Makespan $C$ | Time when the last processor finishes | 15 s |
| Round-robin | Deal tasks to P1, P2, P3, P1, ... in the given order | Tasks 9, 7, 6, 5, ... |
| LPT | Longest Processing Time first: biggest task to the least-loaded processor | 9, 7, 6, then 5 to P3 |
| Atomic add | An update that cannot be interrupted; clashing updates take turns | Two threads adding to bin 2 |
| Warp | 32 GPU threads that run together | 32 queries at once |
| Privatised histogram | A per-block copy in fast shared memory | One copy per thread block |
| Shared memory | Fast on-chip memory of one thread block | Low latency |

## Balancing subtrees: LPT scheduling

- Below the top levels, subtrees are independent tasks with very uneven work.
- For $P$ processors, the optimal makespan satisfies:

$$C^* \ge \max\!\left(\frac{1}{P}\sum_j w_j,\ \max_j w_j\right)$$

- Definitions:
  - $w_j$: work (seconds) of subtree $j$.
  - $C^*$: optimal makespan, the finish time of the last processor.
  - $\sum_j w_j / P$: perfect sharing.
  - $\max_j w_j$: no task can be split.
- **In words:** you cannot beat perfect sharing, and you cannot beat the biggest single task.
- Longest Processing Time first (LPT):
  1. Sort subtrees by work, largest first.
  2. Assign each to the least-loaded processor.
- Its guarantee:

$$C_{\text{LPT}} \le \left(\frac{4}{3} - \frac{1}{3P}\right) C^*$$

- Definitions:
  - $C_{\text{LPT}}$: makespan of the LPT schedule.
  - The factor is Graham's worst-case ratio: 1.22 for $P = 3$, approaching 1.33 for large $P$.
- **In words:** LPT is never more than a third worse than the best possible schedule.
- LPT keeps subtree scheduling within 4/3 of optimal.
- Greedy step: next task goes to the least-loaded processor.
  - Loads are P1 = 9, P2 = 7, P3 = 6 and the next task is 5 s.
  - The 5 s task joins P3, the least loaded, giving 11.
  - Placing large tasks first leaves small tasks to even out the ends.
- Implementation cost:
  1. Sort tasks: $O(k \log k)$.
  2. Keep a min-heap of the $P$ loads.
  3. Pop the minimum, add the task, push back: $O(\log P)$ each.
- LPT costs $O(k \log k + k \log P)$ for $k$ subtrees: negligible next to building them.
- Order matters. Tasks 5, 1, 1, 1, 1, 1 on $P = 2$ (optimum 5):
  - small first: the five 1s fill both processors to 2 and 3 and the 5 lands last, giving makespan 7;
  - large first (LPT): the 5 goes to P1 and the 1s go to P2, giving makespan 5, optimal.
- Rule: a big task last means a big makespan.

## Worked problem: scheduling eight subtrees

- Given:
  - Top 3 levels: 6 s serial. Feature-parallel on 3 cores at 80 percent efficiency gives $6/(3 \times 0.8) = 2.5$ s.
  - Then 8 independent subtrees with $w$ = 9, 7, 6, 5, 5, 4, 3, 3 s (sum 42 s).
  - $P = 3$ cores.
- Find:
  - (a) the lower bound;
  - (b) the round-robin makespan in the given order;
  - (c) the LPT makespan, checked against the 4/3 bound;
  - (d) the optimal makespan;
  - (e) the whole-tree speedup for each schedule.
- Terms:
  - Makespan $C$: time when the last core finishes.
  - Round-robin: tasks dealt to P1, P2, P3, P1, ... in the given order.
  - Speedup $S = $ serial time $/$ parallel time $= (6 + 42)/(2.5 + C)$.

### Solution

1. **(a)** $C^* \ge \max(42/3,\ 9) = 14$ s.
2. **(b)** Round-robin: P1 = 9+5+3 = 17, P2 = 7+5+3 = 15, P3 = 6+4 = 10, so the makespan is 17 s.
3. **(c)** LPT: 9 to P1, 7 to P2, 6 to P3, 5 to P3 (11), 5 to P2 (12), 4 to P1 (13), 3 to P3 (14), 3 to P2 (15), so 15 s.
   - Check against the guarantee:

$$15 \le \left(\frac{4}{3} - \frac{1}{9}\right) 14 = 17.1$$

   - **In words:** 15 is comfortably under the 17.1 ceiling.
4. **(d)** The partition $\{9, 5\}$, $\{7, 4, 3\}$, $\{6, 5, 3\}$ gives 14, 14, 14, so $C^* = 14$ s, meeting the bound.
5. **(e)** Whole-tree speedup:

$$S = \frac{6 + 42}{2.5 + C}: \quad \text{RR } 2.46,\ \text{LPT } 2.74,\ \text{opt } 2.91$$

   - **In words:** the serial 48 s divided by the serial top part plus the makespan.
- Loads per core (seconds):

| Schedule | P1 | P2 | P3 |
| --- | --- | --- | --- |
| Round-robin | 17 | 15 | 10 |
| LPT | 13 | 15 | 14 |
| Optimal | 14 | 14 | 14 |

- LPT is 1 s above optimal; round-robin leaves P3 idle for 7 s.
- **Answer:** LPT cuts the makespan from 17 to 15 s; the speedup goes from 2.46 to 2.74 (optimum 2.91).

### Code you can run: LPT, round-robin and the optimum

The block implements LPT with a heap, brute-forces the optimal schedule over all $3^8$ assignments and recomputes every number above.

```python
import heapq
import itertools

def lpt(tasks, p):
    loads = [(0, i) for i in range(p)]
    heapq.heapify(loads)
    assign = [[] for _ in range(p)]
    for w in sorted(tasks, reverse=True):
        load, i = heapq.heappop(loads)
        assign[i].append(w)
        heapq.heappush(loads, (load + w, i))
    return sorted(sum(a) for a in assign), assign

def small_first(tasks, p):
    loads = [0] * p
    for w in tasks:
        loads[loads.index(min(loads))] += w
    return max(loads)

print("tasks 5,1,1,1,1,1 on P=2: small first", small_first([1, 1, 1, 1, 1, 5], 2), " LPT", max(lpt([5, 1, 1, 1, 1, 1], 2)[0]))

w = [9, 7, 6, 5, 5, 4, 3, 3]
P = 3
rr = [sum(w[i::P]) for i in range(P)]
loads, assign = lpt(w, P)
best = min(max(sum(w[i] for i in range(8) if lab[i] == p) for p in range(P)) for lab in itertools.product(range(P), repeat=8))
print("lower bound", max(sum(w) / P, max(w)))
print("round-robin loads", rr, "makespan", max(rr))
print("LPT assignment", assign, "makespan", max(loads))
print("optimal makespan", best)
print("Graham bound (4/3 - 1/(3P)) * C* = %.1f" % ((4 / 3 - 1 / (3 * P)) * best))
for name, C in [("RR", max(rr)), ("LPT", max(loads)), ("OPT", best)]:
    print(name, "speedup %.2f" % ((6 + 42) / (2.5 + C)))
print("LPT within %.1f%% of optimal" % (100 * (max(loads) / best - 1)))
```

**Reading the output**

- Small first gives makespan 7 and LPT gives 5 on the tasks 5, 1, 1, 1, 1, 1.
- The lower bound is 14.0 and the round-robin loads are 17, 15, 10 (makespan 17).
- LPT's assignment is `[[9, 4], [7, 5, 3], [6, 5, 3]]` with makespan 15; the loads sort to 13, 15, 14 in the table.
- Brute force over 6561 assignments finds the optimum 14.
- The bound $(4/3 - 1/9) \times 14 = 17.1$ is respected.
- Speedups 2.46, 2.74, 2.91 equal the answer, and LPT is 7.1 percent above optimal (the "within 7 percent" of the summary).
- Failure case: LPT is not optimal here. It finishes at 15 while an exact partition reaches 14, because greedy placement cannot undo an early choice.

**Line by line**

- `heapq.heappop(loads)` returns the least-loaded processor, which is exactly the LPT rule.
- `itertools.product(range(P), repeat=8)` tries every labelling of the 8 tasks; it is only affordable because there are 8 tasks.
- `w[i::P]` deals tasks round-robin starting at core 0.

## Building histograms on a GPU

- Each thread increments the bin of its sample with an atomic add; simultaneous updates to one bin serialise.
- Expected colliding pairs (the birthday problem):

$$\mathbb{E}[\text{collisions}] = \frac{k(k-1)}{2b}$$

- Definitions:
  - $k$: threads updating at the same instant (a warp, 32).
  - $b$: bins of the feature.
  - It assumes updates spread uniformly over the bins.
- **In words:** there are $k(k-1)/2$ pairs of threads, and each pair lands in the same bin with chance $1/b$.
- $k = 32$, $b = 256$: about 1.9 colliding pairs per round.
- Skewed features concentrate updates in few bins and make it worse.
- The picture: threads t1 and t3 hit bin b2, and t5 and t7 hit bin b4; those atomic adds take turns.

### Privatised histograms

- Each thread block keeps its own histogram in fast shared memory, then one merge combines them:

$$T \approx \frac{n\,d}{N_{\text{threads}}}\, t_{\text{atomic}} + N_{\text{blocks}}\, d\, b\, c\, t_{\text{merge}}$$

- Definitions:
  - $N_{\text{threads}}$: threads running.
  - $t_{\text{atomic}}$: cost of one shared-memory atomic add.
  - $N_{\text{blocks}}$: thread blocks, each with a private $d \times b \times c$ histogram.
  - $t_{\text{merge}}$: cost to add one bin into the global histogram.
- **In words:** updates are spread over all threads and cheap, and then there is one merge of $N_{\text{blocks}}\,d\,b\,c$ bins.
- Global versus privatised:
  - Global: all threads of all blocks update one histogram in global memory, so collisions happen across the whole GPU.
  - Privatised: each block updates a private histogram in fast shared memory, so collisions stay inside the block.
- Memory levels:
  - global memory (HBM): off-chip, high latency;
  - shared memory: on-chip, per block, low latency.
- Privatised histograms put the hot atomic updates in on-chip shared memory and touch global memory only once per bin, in the merge.
- This is the generic per-block scheme; GPU tree-boosting systems use shared-memory histogram variants of it (Zhang, Si and Hsieh, 2017).
- On GPUs the enemy is atomic contention; private per-block histograms remove most of it.

### Code you can run: collisions and merge cost

The block simulates colliding pairs for uniform and skewed bin choices and counts the merge work for an example block count.

```python
import numpy as np

k, b = 32, 256
print("expected colliding pairs k(k-1)/(2b) = %.4f" % (k * (k - 1) / (2 * b)))
rng = np.random.default_rng(7)

def mean_pairs(probs, rounds=20000):
    total = 0
    for _ in range(rounds):
        bins = rng.choice(b, size=k, p=probs)
        counts = np.bincount(bins, minlength=b)
        total += (counts * (counts - 1) // 2).sum()
    return total / rounds

uniform = np.full(b, 1 / b)
skew = np.arange(1, b + 1, dtype=float) ** -1.5
skew /= skew.sum()
print("simulated uniform: %.3f" % mean_pairs(uniform))
print("simulated skewed (power law): %.3f" % mean_pairs(skew))

d, c, blocks = 200, 2, 100
print("merge cost for %d blocks: %d bin additions" % (blocks, blocks * d * b * c))
print("global updates that can collide: all n*d; privatized: only within a block")
```

**Reading the output**

- The formula gives 1.9375 colliding pairs per warp round.
- The simulation with uniform bins gives 1.946, close to the formula, so the model fits.
- With a power-law skew (exponent 1.5, chosen for this page) the simulation gives 96.688 colliding pairs: about 50 times worse.
- The merge for 100 blocks is $100 \times 200 \times 256 \times 2 = 10\,240\,000$ bin additions: a fixed cost paid once, not per sample.
- Failure case: with very many blocks and few samples per block, the merge term can outweigh the saved contention.
- Not verified: no GPU was used; this is a counting model.

**Line by line**

- `counts * (counts - 1) // 2` counts the colliding pairs within each bin.
- `rng.choice(b, size=k, p=probs)` draws the bin for each of the 32 threads under the given distribution.

## Common mistakes

- Mistake: dealing subtrees out in the order they appear.
  - Why it feels right: it needs no sorting.
  - Do instead: sort largest first; here that changes 17 s to 15 s.
- Mistake: expecting LPT to be optimal.
  - Why it feels right: it looks the most careful greedy rule.
  - Do instead: trust the 4/3 guarantee and check against the lower bound.
- Mistake: dividing the serial time by the makespan alone for the speedup.
  - Why it feels right: the subtrees are the big part.
  - Do instead: add the top levels' 2.5 s to the denominator.
- Mistake: using one global histogram on a GPU.
  - Why it feels right: it is the simplest code.
  - Do instead: privatise per block and merge once.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Tasks 9, 7, 6, 5, 5, 4, 3, 3 on 3 processors. What is the lower bound on the makespan?</summary>

- $\max(42/3, 9) = 14$ s.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why does large-first help on tasks 5, 1, 1, 1, 1, 1?</summary>

- The big task starts on one processor while the 1s fill the other, finishing together at 5.
- Placing it last gives 7.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Compute the whole-tree speedup for round-robin.</summary>

- $S = 48/(2.5 + 17) = 2.46$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> What is the Graham factor for $P = 3$?</summary>

- $4/3 - 1/9 = 1.22$; times 14 gives 17.1.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> How many colliding pairs does a warp of 32 expect on 256 bins?</summary>

- $32 \times 31 / (2 \times 256) = 1.9375$.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Why does skew hurt atomic updates so much?</summary>

- The pair count grows with the square of how many threads land in each bin.
- Concentrating updates in a few bins makes those squares large, so the simulation gave 96.7 pairs instead of 1.9.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> What does privatisation trade away?</summary>

- It adds a merge of $N_{\text{blocks}}\,d\,b\,c$ bins and uses shared memory for the private copies.
- It removes most atomic contention across the GPU.

</details>

## Go deeper

- Graham, "Bounds on multiprocessing timing anomalies", SIAM J. Applied Mathematics, 1969.
- Zhang, Si and Hsieh, "GPU-acceleration for large-scale tree boosting", 2017.
- Both citations come from the deck's reference list and were not re-opened for this chapter.

## Check yourself

- I can state the two lower bounds on makespan.
- I can run LPT by hand and compare it with round-robin.
- I can turn a makespan into a whole-tree speedup.
- I can compute expected colliding pairs for a warp.
- I can explain privatised histograms and their merge cost.

## Where to go next

- Next: [Forests, inference and boosting](/docs/bits/ml-system-optimization/session-5/forests-inference-and-boosting).
- Related: [Parallel tree building](/docs/bits/ml-system-optimization/session-5/parallel-tree-building).
