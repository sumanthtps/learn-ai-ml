---
id: bits-mlso-s2-data-level-parallelism
title: "Data-level parallelism: one kernel, many data elements"
sidebar_label: "2 · Data-level parallelism"
sidebar_position: 2
slug: /bits/ml-system-optimization/session-2/data-level-parallelism
description: "How the same operation applied to independent elements splits across processors, what the ideal speedup is, why uneven shares and memory bandwidth cap it, and why summing needs a reduction tree."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** When every output depends only on its own inputs, split the elements evenly and the speedup is N, until uneven shares, memory bandwidth or a final reduction step cap it.

:::note Source and status
- Class of Prof. S P Chokkalingam.
- This chapter follows the class meeting of 1 November 2026 and deck 2 (data-level parallelism), from the vector-addition example to the list of where DLP shows up.
- The three code blocks were run with Python 3.12 and numpy; printed numbers are quoted.
- The bandwidth figures (1 TB/s, 1 ns per operation, 12 bytes per element) are assumed values from the deck, not measurements of a real GPU.
:::

:::tip Before you start
- You should know the three kinds of work and the overhead model: see [Overhead and best N](/docs/bits/ml-system-optimization/session-2/overhead-model).
- You should know what a log base 2 is: see [Session 2 before you start](/docs/bits/ml-system-optimization/session-2/before-you-start).
- Reading time: about 35 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - decide whether a workload is data-parallel by asking whether outputs depend on each other;
  - compute the ideal, uneven and bandwidth-limited speedups;
  - compute the time and efficiency of a parallel sum.
:::

## In 30 seconds

- Everyday example: a teacher hands 12 identical worksheets to 3 helpers, 4 each. Each helper marks their own pile and never needs the others' marks.
- That is data-level parallelism: the same operation (marking) on different data.
- Analogy: a printing press stamps the same page on thousands of sheets; more presses means more sheets per minute, until the paper feed cannot keep up.
- Two things stop the gain: uneven piles (someone finishes early and waits) and the paper feed (memory bandwidth).
- Combining all the marks into one total needs an extra step, a reduction, that does not parallelize perfectly.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| DLP | Data-level parallelism: same operation on many elements | $C_i = A_i + B_i$ for every $i$ |
| Kernel | The function a GPU runs on many threads at once | One vector-add kernel |
| Independence | Output $i$ needs no other output | $C_1$ does not need $C_2$ |
| Balanced work | Processors get nearly equal shares | 4, 4, 4 elements |
| Memory-bound | Limited by data movement, not computation | 12 bytes moved per addition |
| Arithmetic intensity | Operations per byte moved | 1 add per 12 bytes |
| Reduction | Combining many values into one | A sum or a loss |
| Combining tree | Pairs of partial sums added in rounds | 4 sums need 2 rounds |

## One kernel, many data elements

- Data-level parallelism (DLP) means one kernel and many data elements.
- The same operation is applied independently to many data elements. It is the idea behind SIMD-style computation (one instruction on many values).
- On a GPU, one kernel launches many threads, each working on different elements.
- Take two input arrays, A and B, and an output array C that adds corresponding elements. For every index $i$:

$$C_i = f(A_i, B_i), \quad i = 1, \dots, n \qquad\text{with } f(a, b) = a + b$$

- In words: the output at position $i$ is the same function applied to the inputs at position $i$.
- The operation is the same every time. Only the inputs change from one element to the next.
- If one processor handles all $n$ elements, each taking time $t_{\text{op}}$, it needs

$$T_{\text{serial}} = n\,t_{\text{op}}$$

- In words: serial time grows linearly with the number of elements.

### Why this can be parallelized

- Computing $C_1$ does not require the result of $C_2$. Computing $C_2$ does not require $C_3$.
- Each output can be computed from its own corresponding inputs, with no earlier step needed.
- So the $n$ operations can be handed to different processors or GPU threads.

### The two conditions

- **Independence.** Each output must be computable without waiting for another output.
- **Balanced work.** If one processor gets many more elements than the others, the faster ones finish early and then sit idle.

### A contrast: the recurrent network

- In a recurrent neural network (RNN), the hidden state at time $t$ depends on the hidden state at $t-1$: $h_t = f(W h_{t-1} + U x_t)$.
- The time steps therefore form a dependency chain. They cannot all be computed fully in parallel.
- The matrix operations inside one time step can still use data-level parallelism.
- The point is not that an RNN has no parallelism. The point is that the time steps depend on each other.

### Example: vector addition with n = 12 and N = 3

- 12 elements, 3 processors, so each gets $12/3 = 4$ contiguous elements.
- P1 computes $C_1$ to $C_4$.
- P2 computes $C_5$ to $C_8$.
- P3 computes $C_9$ to $C_{12}$.
- Every processor does the same kind of addition on its own block of data.

**Reader question.** Does processor 1 need to wait for processor 2's output before it can finish its four outputs?

- No. Each output is independent, so P1 never needs P2's or P3's results.
- All 12 additions proceed concurrently, without synchronization.
- This independence is what we call data-level parallelism.
- Parallelism comes from the data: the more independent elements, the more processors can be kept busy.

## How much faster does DLP get?

- Ignore communication and other overheads. Divide the $n$ elements equally among $N$ processors.
- Each processor handles $n/N$ elements and the processors run concurrently:

$$T_{\text{parallel}} = \frac{n}{N}\,t_{\text{op}}$$

- In words: parallel time is the serial time divided by N.
- Divide the serial time by the parallel time:

$$S(N) = \frac{T_{\text{serial}}}{T_{\text{parallel}}} = \frac{n\,t_{\text{op}}}{(n/N)\,t_{\text{op}}} = N$$

- In words: $n$ and $t_{\text{op}}$ cancel, so with equal shares and no overhead the speedup depends only on N.

**Worked example.**

1. Take $n = 10^6$ elements and $t_{\text{op}} = 1$ ns.
2. $T_{\text{serial}} = 10^6 \times 1\ \text{ns} = 1$ ms.
3. On $N = 4$ processors each handles 250,000 elements, so $T_{\text{parallel}} = 0.25$ ms.
4. $S = 1 / 0.25 = 4$, exactly the ideal $S = N$.

- The ideal formula is the baseline. It is not guaranteed.

### When n is not a multiple of N

- Some processors then receive one more element than others, and the largest share sets the completion time:

$$T_{\text{parallel}} = \left\lceil \frac{n}{N} \right\rceil t_{\text{op}}$$

- In words: round $n/N$ up, because the busiest processor decides when everyone is done.
- The symbol $\lceil x \rceil$ is the ceiling: the smallest integer that is at least $x$.

**Worked example, n = 10 and N = 4.**

1. $10 / 4 = 2.5$, so two processors get 3 elements and two get 2.
2. P1 and P2 take 3 time units. P3 and P4 take 2 units and then sit idle for 1.
3. $T_{\text{parallel}} = 3\,t_{\text{op}}$, so $S = 10/3 \approx 3.3$.
4. Efficiency $E = S/N = 3.33/4 \approx 83\%$.

- The imbalance matters because the number of elements per processor is small. With 1 million elements and 4 processors, one extra element on a processor is negligible. With 10 elements it is significant.
- A bound: since $\lceil n/N \rceil < n/N + 1$, the speedup obeys

$$S = \frac{n}{\lceil n/N \rceil} > \frac{n}{n/N + 1} = \frac{nN}{n + N}$$

- In words: the uneven-division loss shrinks as $n$ grows. For $n = 10^6$ and $N = 4$, $S > 3.99998$.
- Ideal DLP speedup equals the number of processors. Uneven splitting and overhead can reduce it, and uneven division matters mainly for small $n/N$.

## DLP at its limit: one processor per element

- Set $N = n$ in the formulas above, giving one processor per element. Every processor performs exactly one operation:

$$T_{\text{parallel}} = t_{\text{op}}, \qquad S_{\max} = n$$

- In words: in the idealized model the whole job takes one operation time and the speedup is $n$.
- The computation can finish very quickly. That is the advantage of one processor per element.
- This limit is not achievable in practice, because processing the elements also requires moving data through the memory hierarchy.

### The memory bound

- In vector addition each element needs 2 reads and 1 write.
- Once the memory bandwidth is fully used, adding more processors does not make the task much faster.
- The computation needs at least $(n/N)\,t_{\text{op}}$.
- Moving $n b$ bytes through memory of bandwidth $B$ needs at least $nb/B$, where $b$ is the bytes moved per element.

$$T_{\text{parallel}} \ge \max\!\left(\frac{n}{N}\,t_{\text{op}},\ \frac{n\,b}{B}\right)$$

- In words: the job takes at least as long as the slower of the compute and the memory traffic. The memory term does not depend on N.
- Divide the serial time $n\,t_{\text{op}}$ by this bound:

$$S \le \min\!\left(N,\ \frac{B\,t_{\text{op}}}{b}\right)$$

- In words: the speedup is at most the smaller of the processor count and a bandwidth ceiling.
- The first term is the processor-count limit. The second is the memory-bandwidth limit.
- This is called the memory-bound workload: performance depends on both processing power and data movement.

**Worked example.**

1. Take $b = 12$ bytes (two 4-byte reads and one 4-byte write), $B = 1$ TB/s and $t_{\text{op}} = 1$ ns.
2. $B\,t_{\text{op}}/b = (10^{12})(10^{-9})/12 \approx 83.3$.
3. So $S \le 83.3$ for any N.
4. For $N < 83.3$ bandwidth is enough and $S$ grows about as N. Beyond that it stays near 83.

<Infographic src="/img/bits-mlso/s2-dlp-bandwidth-ceiling.png" alt="Log-log chart of speedup against the number of processors from 1 to one million. A dashed grey line shows ideal speedup S equals N. A solid dark line follows it up to about 83 processors, then flattens into a horizontal ceiling of about 83 labelled memory-bound. The region to the left of N about 83 is labelled compute-bound." caption="Read it on log scales: the solid line follows the dashed ideal until N is about 83, then goes flat. A million processors give the same speedup as a hundred." />

- Raising the ceiling needs more bandwidth or higher arithmetic intensity (more operations per byte moved), not more processors.
- This is the key idea of the roofline model.
- In practice, data movement can cap DLP speedup at $B\,t_{\text{op}}/b$, however many processors are added. The word "can" is used because other bottlenecks may impose an even lower ceiling.
- Plain vector addition needs no combining step, since each output is written once. Combining outputs into one value, such as a sum or a loss, adds a reduction.

## Summing n numbers in parallel

- Many ML computations need a reduction: a batch loss may require summing per-example losses, and data-parallel training combines gradients across GPUs.
- Set-up: $n$ numbers, $N$ processors, $N$ a power of two that divides $n$, and $t_{\text{op}}$ the time of one addition.
- One processor needs $n - 1$ additions.

**Two phases.**

1. **Local sums.** Each processor adds its own $n/N$ numbers, all at the same time, in $(n/N - 1)\,t_{\text{op}}$.
2. **Combining tree.** The partial sums are added in pairs, halving their number each round. Starting from N partial sums this takes $\log_2 N$ rounds.

$$T_{\text{parallel}} = \left(\frac{n}{N} - 1 + \log_2 N\right) t_{\text{op}}, \qquad S(N) = \frac{n - 1}{n/N - 1 + \log_2 N}$$

- In words: parallel time is the local work plus one round per tree level; the speedup is serial additions divided by that.

**Reader question.** What are the two phases?

- Local summation (each processor sums its own share) and then combining the partial sums.
- The final answer is the combination of the two phases. The second phase is called the reduction.

:::note Correction
A local sum adds the numbers up. It is not an average. The partial sums are then added, not averaged.
:::

**Worked example, n = 16 and N = 4.**

1. The 16 numbers are dealt 4 per processor.
2. Each processor adds its 4 numbers in 3 steps, concurrently.
3. The 4 partial sums are reduced in $\log_2 4 = 2$ rounds.
4. $T_{\text{parallel}} = (3 + 2)\,t_{\text{op}} = 5\,t_{\text{op}}$, against $15\,t_{\text{op}}$ serially.
5. $S = 3$ and $E = 75\%$.

```mermaid
flowchart TB
  A["P1: 3 adds"] --> E["round 1: +"]
  B["P2: 3 adds"] --> E
  C["P3: 3 adds"] --> F["round 1: +"]
  D["P4: 3 adds"] --> F
  E --> G["round 2: total"]
  F --> G
```

- As N grows, the local work $n/N - 1$ falls while the tree cost $\log_2 N$ rises. The reduction becomes a larger part of the total and efficiency falls.

**The table for $n = 1{,}024$** (efficiency $E = S/N$):

| N | S(N) | E(N) |
| --- | --- | --- |
| 4 | 3.98 | 99.5% |
| 64 | 48.7 | 76.1% |
| 1,024 | 102.3 | 10.0% |

- Even with one processor per number, the speedup is only about $n / \log_2 n$, roughly 102 for 1,024 numbers, not 1,024.
- The tree creates a dependency depth of $\log_2 N$ rounds. Additions within a round run in parallel, but each round waits for the previous one.

## Where DLP shows up

- To spot DLP, ask three questions: what is the element, what is the operation, and why can elements be processed independently?
- Independence is the critical condition. If computing output $i$ requires output $j$, DLP cannot be applied directly.

| Application | Element | Operation $f$ | Why independent |
| --- | --- | --- | --- |
| Image blur | Each output pixel | Weighted average of neighbours | Each output is written once; no output reads another |
| ReLU activation | Each tensor entry $x$ | $\max(0, x)$ | No entry depends on any other entry's value |
| Batch inference | Each sample in a batch | Forward pass with shared weights | Samples do not interact in the forward pass |
| Gradient reduction | Each gradient position | Sum of partial gradients at that position | Different positions are reduced independently |

- The gradient row needs care. Each position is summed independently, which is data-parallel. The full all-reduce also combines those sums over a reduction tree with communication, so the whole is DLP plus a reduction, not pure DLP.
- DLP applies whenever each element's result depends only on its own inputs, not on other outputs.
- If you want a model to repeat the same operation independently 100 times, DLP is the right paradigm.

## Code you can run

- Block 1 reproduces the DLP speedups by hand: the 12-element split, the 10-element imbalance and the large-n bound.

```python
import math

def speedup_even(n_items, n_proc):
    return n_items / math.ceil(n_items / n_proc)

blocks = [(i * 4 + 1, i * 4 + 4) for i in range(3)]
print("vector add, n=12, N=3 blocks of C:", blocks)

t_op = 1e-9
for n_items, n_proc in [(10**6, 4), (12, 3), (10, 4), (10**6, 3)]:
    t_serial = n_items * t_op
    t_par = math.ceil(n_items / n_proc) * t_op
    s = t_serial / t_par
    print(f"n={n_items:>8} N={n_proc}  T_serial={t_serial*1e3:.4f} ms  "
          f"T_parallel={t_par*1e3:.6f} ms  S={s:.5f}  E={s/n_proc:.4f}")

print()
loads = [math.ceil(10 / 4) if i < 10 % 4 else 10 // 4 for i in range(4)]
print("n=10, N=4 shares:", loads, " idle time units:", [max(loads) - x for x in loads])

print()
print("lower bound n*N/(n+N) versus actual")
for n_items, n_proc in [(10, 4), (10**6, 4)]:
    print(n_items, n_proc, round(n_items * n_proc / (n_items + n_proc), 5),
          round(speedup_even(n_items, n_proc), 5))

import numpy as np
a = np.arange(12.0)
b = np.arange(12.0) * 10
c = np.concatenate([a[s - 1:e] + b[s - 1:e] for s, e in blocks])
print()
print("block-wise result equals a + b:", np.array_equal(c, a + b))
```

**Reading the output.**

- The 12-element split gives blocks (1,4), (5,8), (9,12), matching the hand split.
- $n = 10^6$ on 4 processors gives $S = 4.00000$ and $E = 1$.
- $n = 10$ on 4 processors gives $S = 3.33333$ and $E = 0.8333$, the 83 per cent of the hand example. Shares are [3, 3, 2, 2]; the last two processors idle for one unit.
- The bound $nN/(n+N)$ is 2.85714 for $n = 10$ (actual 3.33333) and 3.99998 for $n = 10^6$ (actual 4.0). The actual value is always above the bound.
- The block-wise result equals $a + b$, so no block needed another block's data.
- A wrong run would show blocks overlapping or a speedup above N.

**Line by line.**

- `math.ceil(n_items / n_proc)` is the ceiling of $n/N$: the busiest processor.
- `loads` gives the first `n % N` processors one extra element, which is how a real split deals out the remainder.
- `np.concatenate` of per-block sums is the independent-blocks check.

Block 2 prints the bandwidth ceiling and shows it does not move when N grows.

```python
def speedup_ceiling(n_proc, bandwidth, t_op, bytes_per):
    return min(n_proc, bandwidth * t_op / bytes_per)

B = 1e12
T_OP = 1e-9
BYTES = 12

ceiling = B * T_OP / BYTES
print("ceiling B*t_op/b =", round(ceiling, 2))
print()
print("       N   speedup   regime")
for n_proc in [1, 10, 50, 83, 84, 100, 10**3, 10**4, 10**6]:
    s = speedup_ceiling(n_proc, B, T_OP, BYTES)
    regime = "compute-bound" if n_proc < ceiling else "memory-bound"
    print(f"{n_proc:8d}  {s:8.2f}   {regime}")

print()
n_items = 10**6
t_serial = n_items * T_OP
t_mem = n_items * BYTES / B
print("T_serial =", t_serial, "s   memory time n*b/B =", t_mem, "s")
for n_proc in (4, 83, 1000):
    t_comp = n_items / n_proc * T_OP
    t_par = max(t_comp, t_mem)
    print(f"N={n_proc:5d}  compute={t_comp:.2e}  memory={t_mem:.2e}  S={t_serial / t_par:.2f}")

print()
print("doubling bandwidth moves the ceiling to", round(2 * B * T_OP / BYTES, 2))
print("halving bytes per element moves it to", round(B * T_OP / (BYTES / 2), 2))
```

**Reading the output.**

- The ceiling is 83.33.
- Speedup tracks N up to 83 (S = 83.00) and is 83.33 from N = 84 on, even at a million processors.
- At N = 83 the compute time and memory time are equal ($1.20 \times 10^{-5}$ s). That is the crossover.
- At N = 1000 compute is $1.00 \times 10^{-6}$ s but memory still needs $1.20 \times 10^{-5}$ s, so the memory term decides.
- Doubling bandwidth, or halving the bytes per element, moves the ceiling to 166.67. More processors do not.
- Failure case: buying more processors for a memory-bound kernel gives nothing.

**Line by line.**

- `min(n_proc, bandwidth * t_op / bytes_per)` is the bandwidth-limited speedup.
- `max(t_comp, t_mem)` is the lower bound on parallel time.

Block 3 checks the parallel sum and its table, then runs the two phases on real numbers.

```python
import math

def reduce_time(n_items, n_proc):
    return n_items / n_proc - 1 + math.log2(n_proc)

def reduce_speedup(n_items, n_proc):
    return (n_items - 1) / reduce_time(n_items, n_proc)

print("n=16, N=4: local", 16 // 4 - 1, "adds + tree", int(math.log2(4)), "rounds =",
      reduce_time(16, 4), "steps vs serial", 16 - 1)
s = reduce_speedup(16, 4)
print("speedup", s, " efficiency", s / 4)

print()
print("n = 1024")
print("   N    S(N)    E(N)")
for n_proc in (4, 64, 1024):
    s = reduce_speedup(1024, n_proc)
    print(f"{n_proc:5d}  {s:6.2f}  {100 * s / n_proc:5.1f}%")

print()
print("n / log2 n for 1024:", round(1024 / math.log2(1024), 1))

def tree_sum(values):
    rounds = 0
    while len(values) > 1:
        values = [values[i] + values[i + 1] for i in range(0, len(values), 2)]
        rounds += 1
    return values[0], rounds

import numpy as np
data = np.arange(1, 17)
partial = [int(chunk.sum()) for chunk in np.split(data, 4)]
total, rounds = tree_sum(partial)
print()
print("local sums:", partial, " tree result:", total, " rounds:", rounds, " np.sum:", int(data.sum()))
```

**Reading the output.**

- $n = 16$, $N = 4$: 3 local adds plus 2 rounds is 5 steps against 15 serially, so $S = 3.0$ and $E = 0.75$.
- The $n = 1024$ table is 3.98 and 99.5%, 48.71 and 76.1%, 102.30 and 10.0%, matching the deck.
- $n / \log_2 n = 102.4$, close to the 102.30 for $N = 1024$.
- The partial sums [10, 26, 42, 58] combine in 2 tree rounds to 136, equal to `np.sum`.
- A wrong tree would take more than $\log_2 N$ rounds or give a different total.

**Line by line.**

- `reduce_time` is the two-phase formula: local adds plus tree rounds.
- `tree_sum` halves the list each round by adding neighbouring pairs; `rounds` counts the halvings.
- `np.split(data, 4)` deals the 16 numbers into 4 equal chunks, one per processor.

## Common mistakes

1. **Calling any loop "data-parallel".**
   - Why it feels right: it repeats the same operation.
   - What to do: check independence. If iteration $i$ needs iteration $i-1$, as in an RNN time step, it is not.
2. **Expecting speedup $S = N$ on small inputs.**
   - Why it feels right: the ideal formula says $S = N$.
   - What to do: with $n = 10$ and $N = 4$ you get 3.3, not 4. Use the ceiling formula.
3. **Adding processors to a memory-bound kernel.**
   - Why it feels right: more processors compute faster.
   - What to do: compute $B\,t_{\text{op}}/b$ first. Above that count only bandwidth or arithmetic intensity helps.
4. **Treating a sum as perfectly parallel.**
   - Why it feels right: addition is simple.
   - What to do: add the $\log_2 N$ tree rounds. Efficiency fell to 10 per cent at $N = n = 1024$.
5. **Averaging local sums.**
   - Why it feels right: "combining" sounds like averaging.
   - What to do: add the partial sums.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name the two conditions for data-level parallelism.</summary>

- Independence: each output is computable without waiting for another.
- Balanced work: processors get roughly equal shares, or the faster ones sit idle.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> 12 elements, 3 processors. What does each get, and does P1 wait for P2?</summary>

- Each gets $12/3 = 4$ elements: $C_1$ to $C_4$, $C_5$ to $C_8$, $C_9$ to $C_{12}$.
- P1 does not wait for P2, because each output depends only on its own inputs.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> $n = 10$ and $N = 4$. What are $S$ and $E$?</summary>

- $\lceil 10/4 \rceil = 3$, so $T_{\text{parallel}} = 3\,t_{\text{op}}$.
- $S = 10/3 \approx 3.3$ and $E = 3.33/4 \approx 83\%$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> With $B = 1$ TB/s, $t_{\text{op}} = 1$ ns and $b = 12$ bytes, what is the speedup ceiling and how can it be raised?</summary>

- Ceiling $= 10^{12} \times 10^{-9} / 12 \approx 83.3$.
- Raise it with more bandwidth or fewer bytes per operation (higher arithmetic intensity), not more processors.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Why is the speedup of summing 1,024 numbers on 1,024 processors only about 102?</summary>

- The local phase takes zero further adds ($n/N - 1 = 0$), but the tree needs $\log_2 1024 = 10$ dependent rounds.
- Serial additions are 1,023, parallel steps are 10, so $S = 1023/10 = 102.3$ and $E = 10\%$.

</details>

## Go deeper

- Flynn (1972) on computer organizations and Hillis and Steele (1986) on data-parallel algorithms are the sources for SIMD-style computation and the reduction tree. The Roofline paper (Williams, Waterman and Patterson, 2009) is the source of the compute-bound and memory-bound picture. They are cited in the deck and were not re-opened for these notes.
- Change `BYTES` in block 2 to 4 and predict the new ceiling before you run it.

:::note Added for this site
The code blocks, the check that block-wise addition equals `a + b`, and the crossover check at N = 83 were added for these notes.
:::

## Check yourself

- I can tell whether a workload is data-parallel by asking whether outputs depend on each other.
- I can compute the ideal, uneven-division and bandwidth-limited speedups.
- I can compute the time, speedup and efficiency of a parallel sum.
- I can say why an RNN's time steps are not data-parallel while its matrix products are.

## Where to go next

- Next: [Task-level parallelism](/docs/bits/ml-system-optimization/session-2/task-level-parallelism), where different jobs run at the same time.
- Related: [Overhead and best N](/docs/bits/ml-system-optimization/session-2/overhead-model) for how overhead limits any speedup.
