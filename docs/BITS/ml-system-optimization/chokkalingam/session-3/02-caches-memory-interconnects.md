---
id: bits-mlso-s3-caches-memory
title: "Caches, main memory, interconnects, cache coherence and false sharing"
sidebar_label: "2 · Caches and memory"
sidebar_position: 2
slug: /bits/ml-system-optimization/session-3/caches-memory-interconnects
description: "How L1, L2 and L3 caches work, how hit rate sets effective memory access time, why DRAM bandwidth is shared, how on-chip interconnects scale, and how false sharing slows threads."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** A core is only as fast as its cache hit rate, memory bandwidth is shared by every core, and threads that write neighbouring data can slow each other without sharing anything.

:::note Source and status
- Class of Prof. S P Chokkalingam.
- Follows the class meeting of 15 November 2026 and deck 3, from cache memory to cache coherence and false sharing.
- Every code block was run with Python 3 and numpy; every printed number is quoted from that run.
- The cache-line miss counter and the false-sharing counter are simulations written for these notes (marked below); the miss cost of 40 ns is an assumption within the deck's "tens of ns".
- The two-level example uses the deck's values (4 ns and 0.2 for the second level); a `:::note Correction` below records the fix to the figures heard in class.
:::

:::tip Before you start
- You should know what a core, a shared L2 and main memory are: see [Multi-core CPUs](/docs/bits/ml-system-optimization/session-3/multicore-cpus).
- You should know the roofline idea of a bandwidth bound: see [Session 2 chapters](/docs/bits/ml-system-optimization/session-2/before-you-start).
- Reading time: about 35 minutes, plus 10 minutes to run the code.
- After this chapter you can:
  - trace one memory access through L1, L2, L3 and RAM;
  - compute effective memory access time (EMAT) from hit rates;
  - find the core count at which memory bandwidth saturates;
  - compare ring and mesh interconnects by hop count;
  - spot and fix false sharing.
:::

## In 30 seconds

- A cache is a small, fast memory next to the core that keeps what the core used recently.
- Everyday example: keep the book you are reading on your desk (cache), not in the library across town (RAM).
- Analogy: the memory hierarchy is a desk, a shelf, a cupboard and a warehouse, each bigger and slower than the last.
- Because a miss costs about 100 hits, a few percent of misses dominate the average access time.
- All cores draw from one pool of memory bandwidth, so memory-bound code stops scaling long before the cores run out.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Cache line | The block of memory moved between levels, typically 64 bytes | 16 floats |
| Hit / miss | Data found / not found at a cache level | L1 hit |
| Locality | Programs reuse nearby or recent data | Loop variables |
| LLC | Last-level cache, the final cache before DRAM | Usually L3 |
| EMAT | Effective memory access time, the average | 1.99 ns |
| NUMA | Non-uniform memory access: own socket's RAM is faster | Two-socket server |
| Hop | One step of data from one core to a neighbour | Core A to B |
| False sharing | Different variables in one cache line cause invalidations | Two counters |

## Big picture

```mermaid
flowchart LR
  CORE["Core"] --> L1["L1I and L1D<br/>private, about 1 ns"]
  L1 -->|"miss"| L2["L2<br/>core or cluster"]
  L2 -->|"miss"| L3["L3 (LLC)<br/>all cores"]
  L3 -->|"miss"| MC["Memory controller"]
  MC --> RAM["DRAM channels"]
```

## Cache memory: L1 and L2

### The idea

- Cache memory is a small, high-speed memory that stores frequently accessed instructions and data.
- It reduces access time compared with main memory.
- Data moves in cache lines, typically 64 bytes.
- Caches work because programs show locality, a principle about how programs touch memory.

### Temporal and spatial locality

- Temporal locality: a word used now is likely to be used again soon.
  - Instead of fetching the same data from RAM repeatedly, the CPU keeps frequently used data in the cache.
  - Examples: loop variables, or weights reused across a batch.
- Spatial locality: the neighbours of a word are likely to be used next.
  - The cache fetches a block of nearby data, not just one value.
  - Example: sequential array traversal.

### The path of one access

1. The core issues a load (for data) or a fetch (for an instruction).
2. L1I (instruction cache) or L1D (data cache) answers at once if the line is present: a cache hit.
3. On an L1 miss, the request goes to L2; if L2 has the line, it supplies it and refills L1.
4. On an L2 miss, the request moves to L3, then RAM.
   - A hit in L3 refills L2, then the data goes to the core.
   - If no cache level has it, the data comes from RAM.
- A hit rate is measured at the level where the data was found.

### L1 cache (level 1)

- Integrated within each core and private to it.
- Fastest level, lowest latency; 32 to 128 KB per core.
- Split in two:
  - L1I holds instructions that the program uses often;
  - L1D holds data that the program uses often.
- Purpose: minimise the time to fetch instructions and data.

### L2 cache (level 2)

- Larger: 256 KB to several MB per core or cluster.
- Moderate speed: slower than L1, much faster than RAM.
- Dedicated to one core or shared by a small group of cores.
- Holds what L1 lacks; it buffers between L1 and L3 or RAM.
- Purpose: supply L1 faster than main memory could.
- L1 is private and fastest; L2 catches what L1 misses.

## L3 and the last-level cache

### L3 cache (shared)

- Shared by all cores, which enables efficient data sharing across the CPU.
- The largest on-chip cache: several MB to tens of MB (hundreds in large servers).
- Higher latency than L1 and L2, still much faster than RAM.
- It reduces RAM accesses for data not found in L1 or L2.
- It serves all cores: it supplies data to several cores and reduces DRAM (dynamic RAM) traffic.
- Coherence protocols keep copies in private caches consistent.

### Last-level cache (LLC)

- The LLC is the final cache level checked before main memory.
- It depends on the architecture:
  - typically it is the L3;
  - where an optional L4 exists, the L4 becomes the LLC.
- Rule: the highest cache level present is the LLC.
- It is usually shared by all cores.
- It raises the overall hit rate and so lowers memory access time.

### Typical characteristics

| Level | Scope | Size | Latency |
| --- | --- | --- | --- |
| L1I / L1D | Private | 32 to 128 KB | about 4 to 5 cycles |
| L2 | Core or cluster | 256 KB to a few MB | about 12 to 16 cycles |
| L3 (LLC) | All cores | MBs to 100s of MB | about 40 to 70 cycles |
| DRAM | All cores | GBs to TBs | about 80 to 120 ns |

- These are order-of-magnitude values for current server cores.
- 100 ns is about 300 cycles at 3 GHz.
- Why the hierarchy pays off: if most accesses hit in L1 or L2, the core sees close to L1 latency while still addressing gigabytes of DRAM.
- The last-level cache is the final stop before DRAM, shared by all cores.

## Memory hierarchy impact

### The idea

- CPU performance depends heavily on cache behaviour.
- Access times grow down the hierarchy:

$$
t_{L1} < t_{L2} < t_{L3} < t_{\text{DRAM}}
$$

- In words: each level you fall to costs more time.
- Data found in L1 is fastest.
- On an L1 miss the request goes to L2; a hit there takes longer than an L1 hit.
- On an L2 miss it goes to L3, longer again, and finally to RAM, the slowest.
- Since RAM is much slower, cache performance dominates CPU speed.

### Effective memory access time

With hit rate $H$:

$$
\text{EMAT} = H \cdot T_{\text{cache}} + (1 - H) \cdot T_{\text{memory}}
$$

- $T_{\text{cache}}$ and $T_{\text{memory}}$: the cache and RAM access times.
- $1 - H$: the miss rate, the share of accesses where the data is not found at that level.
- In words: the average time is the hit time weighted by hits plus the memory time weighted by misses.
- Higher $H$ means a lower average delay.

### Worked example

1. Take $T_{\text{cache}} = 1$ ns and $T_{\text{memory}} = 100$ ns.
2. $H = 0.99$: $0.99 \times 1 + 0.01 \times 100 = 0.99 + 1 = 1.99$ ns.
3. $H = 0.95$: $0.95 + 0.05 \times 100 = 0.95 + 5 = 5.95$ ns.
4. $H = 0.90$: $0.90 + 10 = 10.90$ ns.
5. The line is $\text{EMAT} = 100 - 99H$: straight, because EMAT is linear in $H$.

<Infographic src="/img/bits-mlso/s3-cache-emat-vs-hit-rate.png" alt="Line chart of effective memory access time falling from about 21 ns at hit rate 0.80 to 1 ns at hit rate 1.0, with points at 0.90, 0.95 and 0.99" caption="EMAT = 100 minus 99H. Points: H 0.90 gives 10.90 ns, H 0.95 gives 5.95 ns, H 0.99 gives 1.99 ns. The dashed floor is 1 ns, reached only with no misses." />

- The slope: each point of hit rate lost adds about 1 ns, because one miss costs as much as 100 hits.
- The dashed floor of 1 ns is reached only with no misses; at $H = 0.95$ EMAT is already about 6 times above it.
- In ML: dense layers reuse weights and sit at the right of the chart; embedding lookups into tables larger than the LLC sit far left.
- A few percent of misses dominate the average access time.

### Several levels

$$
T = T_{L1} + m_1\,\bigl(T_{L2} + m_2\, T_{\text{memory}}\bigr)
$$

- $m_1$: the L1 miss rate; $m_2$: the L2 miss rate.
- In words: every access pays the L1 time; the fraction $m_1$ that misses also pays the L2 time; the fraction $m_2$ of those also pays memory.
- Worked example with $T_{L1} = 1$ ns, $T_{L2} = 4$ ns, $m_1 = 0.05$, $m_2 = 0.2$:
  1. Inner term: $4 + 0.2 \times 100 = 24$ ns.
  2. Outer term: $1 + 0.05 \times 24 = 2.2$ ns.
  3. Without the L2: $1 + 0.05 \times 100 = 6$ ns.
- So the L2 cuts the average from 6 ns to 2.2 ns.

:::note Correction
- The values that reproduce the 2.2 ns and 6 ns results are $T_{L2} = 4$ ns, $m_1 = 0.05$ and $m_2 = 0.2$.
- A second-level miss rate of 0.02 would give a different result, $1 + 0.05(4 + 0.02 \times 100) = 1.3$ ns.
:::

### Code you can run: EMAT

The next block computes EMAT for several hit rates and the two-level example.

```python
def emat(h, t_cache=1.0, t_mem=100.0):
    return h * t_cache + (1.0 - h) * t_mem

def emat_two_level(t_l1, t_l2, t_mem, m1, m2):
    return t_l1 + m1 * (t_l2 + m2 * t_mem)

print("hit rate  EMAT (ns)")
for h in (0.90, 0.95, 0.99, 1.00):
    print(f"{h:8.2f}  {emat(h):9.2f}")

print("linear form 100 - 99H at H = 0.95:", round(100 - 99 * 0.95, 2))
print("slope per point of hit rate lost:", round(emat(0.94) - emat(0.95), 2), "ns")
print("H = 0.95 against the all-hit floor:", round(emat(0.95) / 1.0, 2), "times")

with_l2 = emat_two_level(1.0, 4.0, 100.0, 0.05, 0.2)
without_l2 = 1.0 + 0.05 * 100.0
print("with L2:", round(with_l2, 2), "ns   without L2:", round(without_l2, 2), "ns")
```

```text
hit rate  EMAT (ns)
    0.90      10.90
    0.95       5.95
    0.99       1.99
    1.00       1.00
linear form 100 - 99H at H = 0.95: 5.95
slope per point of hit rate lost: 0.99 ns
H = 0.95 against the all-hit floor: 5.95 times
with L2: 2.2 ns   without L2: 6.0 ns
```

**Reading the output**

- 0.90, 0.95, 0.99 give 10.90, 5.95 and 1.99 ns, matching the hand arithmetic.
- The slope is 0.99 ns per point of hit rate, about 1 ns.
- At $H = 0.95$ EMAT is 5.95 times the 1 ns floor.
- The two-level calculation gives 2.2 ns with the L2 and 6.0 ns without.
- A wrong value would be an EMAT below the cache time of 1 ns.

**Line by line**

- `h * t_cache + (1.0 - h) * t_mem` is the EMAT formula.
- `t_l1 + m1 * (t_l2 + m2 * t_mem)` nests the miss rates in the order of the levels.

**Failure case**

- The model assumes independent, constant miss rates.
- Real miss rates depend on the access pattern; the next section shows a loop whose miss count differs 16 times between two orders.

### Locality example: loop order

- Row-major storage: a matrix of $n \times n$ floats is stored row after row.
- A 64-byte line holds 16 floats.
- A row walk uses all 16 floats of each line it fetches.
- A column walk uses one float per line before moving on.

$$
Q_{\text{row}} = \frac{n^2}{16}, \qquad Q_{\text{col}} = n^2
$$

- $Q$: the number of cache lines fetched.
- In words: a column walk fetches 16 times as many lines for the same arithmetic.
- Worked example, $n = 4096$:
  1. $n^2 = 16\,777\,216$.
  2. Row walk: $16\,777\,216 / 16 = 1\,048\,576$ lines, about 1.05 million.
  3. Column walk: 16.8 million lines.
  4. Ratio: 16 times the traffic.

:::note Added for this site
The next block simulates a small cache of 64 lines (least-recently-used replacement) and counts misses for both walks on a 256 by 256 matrix. It checks the formulas; it is not a model of any specific CPU.
:::

```python
from collections import OrderedDict

def misses(order, n, line_floats=16, capacity_lines=64):
    cache = OrderedDict()
    miss = 0
    if order == "row":
        pairs = ((i, j) for i in range(n) for j in range(n))
    else:
        pairs = ((i, j) for j in range(n) for i in range(n))
    for i, j in pairs:
        line = (i * n + j) // line_floats
        if line in cache:
            cache.move_to_end(line)
        else:
            miss += 1
            cache[line] = True
            if len(cache) > capacity_lines:
                cache.popitem(last=False)
    return miss

n = 256
row = misses("row", n)
col = misses("column", n)
print("n =", n, " row walk misses:", row, " column walk misses:", col, " ratio:", col // row)
print("formula n^2/16 =", n * n // 16, " formula n^2 =", n * n)

big = 4096
print("n = 4096: row lines", big * big // 16, " column lines", big * big, " ratio", (big * big) // (big * big // 16))
```

```text
n = 256  row walk misses: 4096  column walk misses: 65536  ratio: 16
formula n^2/16 = 4096  formula n^2 = 65536
n = 4096: row lines 1048576  column lines 16777216  ratio 16
```

**Reading the output**

- The row walk misses 4,096 times, exactly $n^2/16$.
- The column walk misses 65,536 times, exactly $n^2$.
- The ratio is 16, as in the formula; for $n = 4096$ the formula gives 1,048,576 against 16,777,216 lines.
- A wrong value would be a ratio near 1, which would mean the cache holds a whole column.

**Line by line**

- `(i * n + j) // line_floats` is the cache line of element `(i, j)` in row-major order.
- `OrderedDict` with `move_to_end` and `popitem(last=False)` implements least-recently-used eviction.

**Failure case**

- If the cache could hold all 256 lines of a column walk, the column order would also hit; the 16 times gap appears when the working set of the walk exceeds the cache.

### Check the idea: a question to answer

- Reader question: what are L1I and L1D?
  - L1I is the level 1 instruction cache; it stores instructions used frequently by the program.
  - L1D is the level 1 data cache; it stores data used frequently by the program.

## Main memory and its controller

### Main memory (RAM)

- RAM stores the programs and data required by all cores during execution; it is the processor's primary working memory.
- Shared: accessible by all processor cores.
- Large capacity: far more storage than the caches.
- Higher latency: slower than L1, L2 and L3.
- Accessed on a cache miss: only when the data is not in any cache.
- Concurrent access: several cores can access memory simultaneously.
- Consistency: memory-consistency and cache-coherence mechanisms give all cores an up-to-date view of shared data.

### Memory controller

- It manages communication between the CPU and RAM, for efficient and reliable transfers.
- It handles memory requests from the cores.
- Address management: it translates and manages addresses.
- Access scheduling: it orders reads and writes.
- DRAM control: timing, synchronisation and refresh.
- Bandwidth optimisation for efficient transfer.
- It has been integrated on the CPU die since the AMD Opteron (2003) and Intel Nehalem (2008).
  - Result: lower latency, higher bandwidth and better overall performance.

### Path of a last-level cache miss

1. The core misses in the LLC.
2. The controller queues the request and schedules DRAM commands.
3. DRAM channels serve it.

## DRAM bandwidth is shared

### The idea

- Peak bandwidth of one memory channel:

$$
B_{\text{channel}} = \text{transfer rate} \times \text{bus width}
$$

- In words: how many transfers per second times how many bytes each transfer carries.
- DDR5 (double data rate, generation 5) is a type of DRAM that transfers data faster and more efficiently.

### Worked example

1. DDR5-4800 with an 8-byte channel: $4800 \times 10^6 \times 8\ \text{B} = 38.4$ GB/s.
2. A 12-channel server CPU: $12 \times 38.4 = 460.8$ GB/s, shared by all its cores.
3. If one core alone can stream $B_{\text{core}}$, a memory-bound kernel's speedup is limited to

$$
S \le \min\!\left(N,\ \frac{B_{\text{mem}}}{B_{\text{core}}}\right)
$$

- $N$: the number of cores.
- In words: speedup is the smaller of the core count and the number of cores the memory system can feed.
- This is the CPU form of the memory-bandwidth bound of the roofline model.

### A streaming kernel on a 96-core CPU

- Dashed line: ideal scaling, $S = N$.
- Blue line: bound with $B_{\text{mem}} = 460.8$ GB/s and an assumed $B_{\text{core}} = 20$ GB/s.
- Red line at $N \approx 23$: the cores together demand all the bandwidth; the idealised limit is about 23 times.
- Beyond it, more cores give little benefit unless the kernel's memory traffic changes, for example through cache reuse.
- Real kernels bend earlier or later.

<Infographic src="/img/bits-mlso/s3-bandwidth-saturation-96-cores.png" alt="Speedup against active cores for a streaming kernel: rises on the ideal line to about 23 cores then flattens at 23" caption="Bound min(N, 460.8 / 20): the curve follows S = N up to N of about 23, then stays at about 23 to 96 cores." />

```python
import numpy as np

transfer_rate = 4800e6
bus_bytes = 8
b_channel = transfer_rate * bus_bytes / 1e9
channels = 12
b_mem = channels * b_channel
b_core = 20.0

print("one DDR5-4800 channel:", round(b_channel, 1), "GB/s")
print("12 channels:", round(b_mem, 1), "GB/s")

knee = b_mem / b_core
print("cores that saturate the bus:", round(knee, 2))

print("cores  ideal  bound")
for n in (1, 8, 16, 23, 24, 48, 96):
    bound = min(n, b_mem / b_core)
    print(f"{n:5d}  {n:5d}  {bound:5.2f}")

print("if cache reuse halves the traffic, the knee moves to", round(b_mem / (b_core / 2), 1), "cores")
```

```text
one DDR5-4800 channel: 38.4 GB/s
12 channels: 460.8 GB/s
cores that saturate the bus: 23.04
cores  ideal  bound
    1      1   1.00
    8      8   8.00
   16     16  16.00
   23     23  23.00
   24     24  23.04
   48     48  23.04
   96     96  23.04
if cache reuse halves the traffic, the knee moves to 46.1 cores
```

**Reading the output**

- One channel gives 38.4 GB/s; twelve give 460.8 GB/s.
- The knee is $460.8/20 = 23.04$ cores.
- At 23 cores the bound is 23.00; at 24 and beyond it is 23.04: extra cores add nothing.
- If cache reuse halves the traffic per core, the knee moves to 46.1 cores.
- A wrong value would be a bound that keeps rising after the knee.

**Line by line**

- `min(n, b_mem / b_core)` is the bound.
- The last line halves `b_core` to model cache reuse that halves the traffic per unit of work.

**Failure case**

- A compute-bound kernel (for example one with high reuse in the cache) has a much smaller $B_{\text{core}}$ and keeps scaling; the bound applies to streaming, memory-bound code.

### NUMA

- NUMA means non-uniform memory access.
- Example: a two-socket (two-CPU) server where each CPU has its own memory controller and DRAM.
- Accessing its own RAM is faster.
- Accessing the other CPU's RAM is slower, because the data crosses an inter-socket link.
- Takeaway: DRAM bandwidth is shared, so memory-bound code stops scaling long before the cores run out.

## On-chip interconnects

### The idea

- The interconnection network connects cores, shared caches, memory controllers and other components.
- Its jobs:
  - transfer data between cores;
  - connect cores to shared caches;
  - route memory requests;
  - maintain cache coherence;
  - support synchronisation.

### The four kinds

- Crossbar: direct paths between all components.
  - Very fast, very low latency, but expensive: hardware grows as $N^2$ crosspoints.
- Ring bus: cores sit on a circle; data travels around the ring to its destination.
  - Simple and efficient for moderate core counts (Intel client CPUs since 2011).
- 2D mesh: cores sit on a grid; data is routed through neighbouring cores.
  - Highly scalable; supports many cores (Intel Xeon Scalable since 2017).
- Network-on-chip (NoC): treats the processor like a miniature computer network, with routers and links carrying packets.
  - Highly scalable; widely used in many-core processors.

### Hops

- A hop is one step: the data moving from one core to the next through the interconnect.
- Example: three cores A, B, C connected in a line. A to B is one hop, B to C is another, so A to C is two hops.
- For $N$ nodes, the average distance in hops is roughly

$$
\bar h_{\text{ring}} \approx \frac{N}{4}, \qquad \bar h_{\text{mesh}} \approx \frac{2\sqrt{N}}{3}
$$

- In words: on a ring the distance grows in proportion to $N$; on a mesh it grows only as $\sqrt N$.
- Mesh networks scale because the number of steps grows approximately with the square root of $N$ instead of $N$.

### Scaling to $N = 64$

| Topology | Links | Average hops |
| --- | --- | --- |
| Crossbar | 4,096 crosspoints | 1 |
| Ring | 64 | about 16 |
| 8 by 8 mesh | 112 | about 5.3 |

- A ring of 8 nodes has 8 links; a 4 by 4 mesh has 16 nodes and 24 links.
- Mesh-based networks keep the hop count growing only as $\sqrt N$, so they scale to many cores.

```python
import itertools
import numpy as np

def ring_avg(n):
    d = []
    for i, j in itertools.permutations(range(n), 2):
        k = abs(i - j)
        d.append(min(k, n - k))
    return np.mean(d)

def mesh_avg(side):
    nodes = list(itertools.product(range(side), repeat=2))
    d = [abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in itertools.permutations(nodes, 2)]
    return np.mean(d)

n = 64
side = 8
print("topology    links  formula  exact average")
print(f"crossbar  {n * n:7d}  {1:7.1f}  {1.0:13.2f}")
print(f"ring      {n:7d}  {n / 4:7.1f}  {ring_avg(n):13.2f}")
print(f"8x8 mesh  {2 * side * (side - 1):7d}  {2 * np.sqrt(n) / 3:7.2f}  {mesh_avg(side):13.2f}")

print("N     ring N/4   mesh 2*sqrt(N)/3")
for m in (16, 64, 256, 1024):
    print(f"{m:4d}  {m / 4:8.1f}  {2 * np.sqrt(m) / 3:10.2f}")
```

```text
topology    links  formula  exact average
crossbar     4096      1.0           1.00
ring           64     16.0          16.25
8x8 mesh      112     5.33           5.33
N     ring N/4   mesh 2*sqrt(N)/3
  16       4.0        2.67
  64      16.0        5.33
 256      64.0       10.67
1024     256.0       21.33
```

**Reading the output**

- The exact average for 64 nodes: ring 16.25 against the formula 16; 8 by 8 mesh 5.33, equal to the formula.
- Links: ring 64, mesh 112, crossbar 4,096.
- Going from 64 to 1,024 nodes: the ring goes from 16 to 256 hops, the mesh from 5.33 to 21.33.
- A wrong value would be a ring that scales better than a mesh.

**Line by line**

- `itertools.permutations(range(n), 2)` lists every ordered pair of distinct nodes.
- `min(k, n - k)` is the shorter way round the ring.
- `abs(a[0] - b[0]) + abs(a[1] - b[1])` is the Manhattan distance on the grid.

**Failure case**

- Average hops ignore contention; many cores talking at once queue up on shared links.

## Cache coherence and false sharing

### Cache coherence (MESI)

- When several cores cache the same line, a write by one core must not leave stale copies elsewhere.
- Protocols such as MESI mark each cached line with one of four states:
  - M, Modified: the data in this cache has been changed.
  - E, Exclusive: only this cache holds the line.
  - S, Shared: several caches hold the line.
  - I, Invalid: this cache's copy is no longer valid.
- Before a core writes a shared line, the other copies are invalidated over the interconnect.

### False sharing

- Coherence acts on whole lines.
- If threads update different variables that sit in the same line, every write still invalidates the line in the other caches, although no data is really shared.
- With line size $L$ and element size $s$, one line holds

$$
k = \frac{L}{s}
$$

- In words: the number of variables that share one cache line.
- Worked example: per-thread 8-byte counters stored in one array give $k = 64/8 = 8$ threads contending for one line.
- Each update then misses to the interconnect (tens of ns) instead of hitting L1 (about 1 ns).

### Two threads, one cache line

1. Core 0 updates variable `c0` and core 1 updates variable `c1` in the L1 caches.
2. Both variables lie in the same 64-byte line, so both L1 caches hold that line.
3. Core 0 writes only `c0`, core 1 only `c1`.
4. Each write invalidates the other core's copy.
5. The line ping-pongs over the interconnect and every update misses.
6. Result: repeated cache misses and slower performance.

### The fix: give each counter its own line

- Padding gives each counter a line of its own (`alignas(64)` in C++).
- Padding means adding unused bytes, extra memory, so the variables no longer share a line.
- Each core then writes a line it holds alone, so updates stay L1 hits.
- Another fix: sum locally in each thread and write once at the end.
- Threads that write neighbouring data can slow each other down without sharing anything.

:::note Added for this site
- The block simulates two cores that each write their own counter 1,000 times.
- A core must fetch the line (a miss) whenever the other core has invalidated its copy.
- The 40 ns miss cost is an assumption inside the deck's "tens of ns"; the 1 ns hit cost is the deck's.
:::

```python
def run(shared_line, writes=1000):
    holders = {0: set(), 1: set()}
    misses = [0, 0]
    for _ in range(writes):
        for core in (0, 1):
            line = "L0" if shared_line else f"L{core}"
            if holders[core].isdisjoint({line}):
                misses[core] += 1
                holders[core].add(line)
            for other in (0, 1):
                if other != core:
                    holders[other].discard(line)
    return misses

line_bytes, var_bytes = 64, 8
print("variables per line k = L/s =", line_bytes // var_bytes)

same = run(True)
padded = run(False)
print("same line   misses per core:", same)
print("padded      misses per core:", padded)

t_hit, t_miss = 1.0, 40.0
print("time per core, same line (ns):", same[0] * t_miss + (1000 - same[0]) * t_hit)
print("time per core, padded (ns):", padded[0] * t_miss + (1000 - padded[0]) * t_hit)
```

```text
variables per line k = L/s = 8
same line   misses per core: [1000, 1000]
padded      misses per core: [1, 1]
time per core, same line (ns): 40000.0
time per core, padded (ns): 1039.0
```

**Reading the output**

- With 8-byte counters in a 64-byte line, $k = 8$.
- Same line: every one of the 1,000 writes per core misses.
- Padded: each core misses once (the first fetch) and then hits.
- Time per core: 40,000 ns against 1,039 ns, about 38 times slower when the line is shared.
- A wrong value would be a shared-line run with fewer misses than writes under alternating writes.

**Line by line**

- `holders[other].discard(line)` models the invalidation of the other core's copy.
- `line = "L0" if shared_line else f"L{core}"` puts both counters in one line or in separate lines.

**Failure case**

- If only one thread writes, or writes are rare, the line does not ping-pong and false sharing costs little; the damage grows with the write rate.

## Common mistakes

- Mistake: "Hit rate 95% is nearly as good as 99%."
  - Why it feels right: the gap is only 4 points.
  - Do instead: compute EMAT; 5.95 ns against 1.99 ns is three times slower.
- Mistake: "More cores always speed up my loop."
  - Why it feels right: more workers.
  - Do instead: check whether the loop is memory bound; the bound $\min(N, B_{\text{mem}}/B_{\text{core}})$ caps it at about 23 here.
- Mistake: "Different variables mean no interference between threads."
  - Why it feels right: no data is shared.
  - Do instead: check whether they sit in one 64-byte line, and pad or accumulate locally.
- Mistake: "Walk the matrix in whichever order is convenient."
  - Why it feels right: same arithmetic either way.
  - Do instead: walk in storage order; the column walk fetched 16 times more lines.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> What do L1I and L1D hold?</summary>

- L1I: instructions the program uses often.
- L1D: data the program uses often.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is the last-level cache?</summary>

- The final cache level checked before main memory.
- Usually the L3; if an L4 exists, the L4.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> $T_{\text{cache}} = 2$ ns, $T_{\text{memory}} = 80$ ns, $H = 0.97$. Find EMAT.</summary>

1. $0.97 \times 2 = 1.94$.
2. $0.03 \times 80 = 2.4$.
3. EMAT $= 4.34$ ns.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A server has 8 channels of DDR5-4800 (8 bytes each) and one core can stream 24 GB/s. At how many cores does a streaming kernel stop scaling?</summary>

1. One channel: $38.4$ GB/s; eight: $307.2$ GB/s.
2. Knee: $307.2/24 = 12.8$ cores.
3. Beyond about 13 cores, extra cores add nothing.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why does a ring scale worse than a mesh?</summary>

- Average hops: ring about $N/4$, mesh about $2\sqrt N/3$.
- For $N = 64$ that is 16 against 5.33; for $N = 1024$ it is 256 against 21.33.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Four threads each increment their own 4-byte counter in an int array. How many threads share one 64-byte line, and what would you change?</summary>

- $k = 64/4 = 16$, so all four share one line.
- Pad each counter to its own 64-byte line, or accumulate in a local variable and write once.

</details>

## Go deeper

- Hennessy and Patterson, Computer Architecture: A Quantitative Approach, 6th edition, 2017: locality, hierarchy, memory systems.
- Papamarcos and Patel, "A low-overhead coherence solution for multiprocessors with private cache memories", ISCA 1984: the MESI protocol.
- Dally and Towles, "Route packets, not wires: on-chip interconnection networks", Design Automation Conference 2001.
- Williams, Waterman and Patterson, "Roofline: an insightful visual performance model for multicore architectures", Communications of the ACM, 2009.
- These are the sources cited in the deck; they were not re-opened for these notes.

## Check yourself

- I can follow one load through L1, L2, L3 and RAM and say where hits and misses occur.
- I can compute EMAT for one and two cache levels.
- I can compute the core count at which memory bandwidth saturates.
- I can compare ring, mesh, crossbar and NoC.
- I can explain false sharing and give two fixes.

## Where to go next

- Next: [Threads, pipelining, SIMD and MIMD](/docs/bits/ml-system-optimization/session-3/threads-pipelines-simd-mimd).
- Related: [Multi-core CPUs](/docs/bits/ml-system-optimization/session-3/multicore-cpus).
