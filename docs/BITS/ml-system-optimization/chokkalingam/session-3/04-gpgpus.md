---
id: bits-mlso-s3-gpgpus
title: "GPGPUs: SIMT execution, GPU memory hierarchy, bandwidth and when a GPU pays off"
sidebar_label: "4 · GPGPUs"
sidebar_position: 4
slug: /bits/ml-system-optimization/session-3/gpgpus
description: "How a GPU is built for throughput, how SIMT threads, warps and branch divergence work, how tiling, coalescing, bank conflicts and occupancy affect memory performance, and when moving work to a GPU pays off."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** A GPU keeps many threads in flight to hide memory latency, so it wins on large, uniform, high-intensity work with well-structured memory access and loses when branches diverge, access is strided or the data must cross a slow link.

:::note Source and status
- Class of Prof. S P Chokkalingam.
- Follows the class meeting of 15 November 2026 and deck 3, from "GPGPUs: built for throughput" to "when does a GPU pay off".
- Every code block was run with Python 3 and numpy; every printed number is quoted from that run.
- The figures for the H100 (132 SMs, 2,048 threads per SM, 67 TFLOPS FP32, 3.35 TB/s, 80 GB, 65,536 registers per SM) and the CPU column (96 cores, 460.8 GB/s) are the deck's, taken from NVIDIA's H100 white paper and an AMD EPYC 9004 class part; they were not re-checked against the sources.
- The bank-conflict simulation and the tiled matrix multiplication counter are written for these notes.
- Two terms were garbled in the class audio (coalescing, and a stride list); the correct forms are used, with a `:::note Correction`.
:::

:::tip Before you start
- You should know SIMD and lanes: see [Threads, pipelining, SIMD and MIMD](/docs/bits/ml-system-optimization/session-3/threads-pipelines-simd-mimd).
- You should know cache lines, bandwidth and the roofline bound: see [Caches, memory and interconnects](/docs/bits/ml-system-optimization/session-3/caches-memory-interconnects).
- You should know Little's law (concurrency equals rate times latency): see [Session 1 chapters](/docs/bits/ml-system-optimization/session-1/before-you-start).
- Reading time: about 50 minutes, plus 10 minutes to run the code.
- After this chapter you can:
  - compute the thread index and the number of blocks for a kernel;
  - compute the cost of a divergent branch;
  - compute the global-memory traffic of naive and tiled matrix multiplication;
  - compute coalescing efficiency and bank-conflict degree for a stride;
  - compute the warps needed to hide latency;
  - decide whether offloading to a GPU pays off.
:::

## In 30 seconds

- A GPU runs thousands of simple threads at once and switches to another group whenever one waits for memory.
- Everyday example: a restaurant with one master chef (CPU) makes one dish very fast; a canteen with thousands of cooks (GPU) serves a huge crowd, but each plate takes a bit longer.
- Analogy: threads are runners in a relay of thousands; when one is waiting for the baton (memory), another starts.
- The price: threads move in groups of 32 (warps), so if they disagree on a branch or read scattered memory, the group slows down.
- Data usually starts on the CPU side and must cross a slow link first.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| GPGPU | General-purpose GPU: GPU used for computing, not only graphics | Training a network |
| SM | Streaming multiprocessor: group of GPU cores that runs many threads | 132 on an H100 |
| Warp | A group of 32 threads that run together | 8 warps per 256-thread block |
| Kernel | A function launched over a grid of threads | `C[i] = A[i] + B[i]` |
| Branch divergence | Threads of a warp take different paths and run one after another | even/odd branch |
| Coalescing | Adjacent threads read adjacent memory | thread $i$ reads element $i$ |
| Bank conflict | Threads hit different words of one shared-memory bank | stride 32 |
| Occupancy | Active threads over the maximum an SM supports | 20 of 64 warps |
| Arithmetic intensity | FLOPs performed per byte moved | 1/12 for vector add |

## Big picture

```mermaid
flowchart TD
  K["Kernel launched on a grid"] --> B["Blocks of threads"]
  B --> SM["One block runs on one SM"]
  SM --> W["Warps of 32 threads"]
  W --> M["Memory: registers, shared, L2, HBM"]
  M --> L["Latency hidden by switching warps"]
  L --> R["Limits: divergence, strided access, occupancy, bandwidth"]
```

## GPGPUs: built for throughput

### The idea

- A GPGPU (general-purpose graphics processing unit) is a GPU used for general computing tasks, not just graphics.
- It is designed for massive parallel throughput computing.
- It contains thousands of lightweight cores, organised into streaming multiprocessors (SMs).
- An SM is a group of GPU processing units; each SM executes many threads concurrently.
- Definitions:
  - throughput: the amount of work completed per second;
  - latency: the time taken to complete only one task;
  - resident threads: threads currently available on the GPU for execution.
- Where a CPU core spends its area on caches, branch prediction and out-of-order logic to make one thread fast, a GPU keeps many threads in flight to hide memory latency.
- The H100 can support up to $132 \times 2048 = 270\,336$ resident threads; the actual residency depends on resource limits.
- GPU threads are lightweight execution contexts, so this number is not directly comparable with a CPU's 192 hardware threads.

### The bandwidth ratio

$$
\frac{B_{\text{GPU}}}{B_{\text{CPU}}} = \frac{3.35\ \text{TB/s}}{0.4608\ \text{TB/s}} \approx 7.3
$$

- In words: the GPU has about 7.3 times the memory bandwidth of the CPU.

### CPU against GPU

| Aspect | CPU | GPU (H100 SXM) |
| --- | --- | --- |
| Cores | Few, powerful (96) | Thousands, simpler (16,896) |
| Optimised for | Low latency | High throughput |
| Control logic | Complex | Minimal |
| Cache | Large (L3, 100s of MB) | Smaller (L2, 50 MB) |
| Bandwidth | 460.8 GB/s (DDR5) | 3.35 TB/s (HBM3) |
| Capacity | Up to TBs | 80 GB |
| Peak FP32 | A few TFLOPS | 67 TFLOPS |

- The CPU column is a 12-channel DDR5-4800 server part such as the AMD EPYC 9004 series.
- A CPU makes one thread fast; a GPU makes many threads fast together.

## SIMT execution model

### The idea

- SIMT means single instruction, multiple threads; SIMD was single instruction, multiple data.
- In SIMT, one instruction is executed by many threads simultaneously.
- Example: $C[i] = A[i] + B[i]$ with $n$ elements and $T$ threads.
  - Each thread computes one index independently.
  - Since the operations are independent, they execute in parallel.
- SIMT is ideal when the same operation applies to different data elements.
- A GPU program launches a kernel over a grid of threads, grouped into blocks.
- The vocabulary:
  - grid: the collection of thread blocks;
  - block: a group of threads; each block runs on one SM;
  - warp: a group of 32 threads; an SM executes warps.

### The thread index

$$
i = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}
$$

- `blockIdx.x`: the block number.
- `blockDim.x`: the number of threads per block.
- `threadIdx.x`: the thread number inside the block.
- $i$: the index of the data element this thread handles.
- In words: skip over all the earlier blocks, then add the position inside this block.
- Covering $n$ elements with block size $b$ needs $\lceil n/b \rceil$ blocks.
- Worked example: $n = 10^6$ and $b = 256$ give $\lceil 10^6/256 \rceil = 3907$ blocks, each of $256/32 = 8$ warps.

### Branch divergence

- It happens when threads of the same warp take different paths because of a condition.
- The warp executes each taken path in turn, masking off the others (masking means the inactive threads wait).
- The total warp time is the sum of the path times:

$$
T_{\text{warp}} = \sum_{p \,\in\, \text{paths taken}} T_p
$$

- In words: every path taken by any thread costs the whole warp its time.
- Worked example: `if (i % 2 == 0) A(); else B();` with 10-cycle paths.
  1. Cycles 1 to 10: the even lanes execute A; the odd lanes are masked.
  2. Cycles 11 to 20: the odd lanes execute B; the even lanes are masked.
  3. Total: 20 cycles for 10 cycles of work: 50% efficiency.
  4. Every lane idles half the time.
- A warp-uniform condition keeps all 32 lanes on one path: `(i / 32) % 2` gives one pass.
- SIMT gives each thread scalar code, but divergent branches within a warp run one after another.

```python
import math

b_gpu, b_cpu = 3350.0, 460.8
print("bandwidth ratio B_GPU / B_CPU =", round(b_gpu / b_cpu, 2))
print("H100 resident threads: 132 x 2048 =", 132 * 2048)

n, b = 10 ** 6, 256
blocks = math.ceil(n / b)
print("blocks for n = 10^6, b = 256:", blocks, " warps per block:", b // 32)

def global_index(block_idx, block_dim, thread_idx):
    return block_idx * block_dim + thread_idx

print("block 2, thread 5, block size 256 -> element", global_index(2, 256, 5))

def warp_cycles(paths, path_cycles=10):
    return len(set(paths)) * path_cycles

lanes = list(range(32))
even_odd = ["A" if i % 2 == 0 else "B" for i in lanes]
uniform = ["A" if (i // 32) % 2 == 0 else "B" for i in lanes]
print("even/odd branch: cycles", warp_cycles(even_odd), " efficiency", 10 / warp_cycles(even_odd))
print("warp-uniform branch: cycles", warp_cycles(uniform), " efficiency", 10 / warp_cycles(uniform))

masked = {"A": [i for i in lanes[:8] if i % 2 == 0], "B": [i for i in lanes[:8] if i % 2 == 1]}
print("lanes 0-7 active in pass A:", masked["A"], " in pass B:", masked["B"])
```

```text
bandwidth ratio B_GPU / B_CPU = 7.27
H100 resident threads: 132 x 2048 = 270336
blocks for n = 10^6, b = 256: 3907  warps per block: 8
block 2, thread 5, block size 256 -> element 517
even/odd branch: cycles 20  efficiency 0.5
warp-uniform branch: cycles 10  efficiency 1.0
lanes 0-7 active in pass A: [0, 2, 4, 6]  in pass B: [1, 3, 5, 7]
```

**Reading the output**

- Bandwidth ratio 7.27, rounded to 7.3; resident threads 270,336.
- 3,907 blocks of 8 warps for $n = 10^6$.
- Block 2, thread 5, block size 256 handles element 517.
- Even/odd branch: 20 cycles and efficiency 0.5; warp-uniform branch: 10 cycles, efficiency 1.0.
- In lanes 0 to 7, pass A has lanes 0, 2, 4, 6 active and pass B has 1, 3, 5, 7.
- A wrong value would be a divergent warp finishing in 10 cycles.

**Line by line**

- `block_idx * block_dim + thread_idx` is the index formula.
- `len(set(paths)) * path_cycles` counts one pass per distinct path in the warp.

**Failure case**

- Divergence costs nothing if a whole warp takes the same path: a condition that differs only between warps is free.
- Not tested: nested divergence, where cost multiplies across paths.

## Memory hierarchy: CPU and GPU

### The idea

- Purpose: bridge the speed gap between fast processors and slow memory.
- Hierarchy levels:
  - registers: the fastest and smallest, specific to the processor;
  - caches: on-chip, progressively larger and slower;
    - CPU: L1, L2 and often L3;
    - GPU: L1 or shared memory per SM and a shared L2, with no conventional L3 on the H100;
    - details depend on the architecture;
  - main memory (RAM): shared DRAM, slower than cache;
  - disk or SSD: persistent storage with very high latency.
- GPU-specific levels:
  - shared memory: fast, limited, controlled by the programmer;
  - global memory: accessible by all threads, high latency;
  - constant and texture memory: specialised, cached memory for specific access patterns.

### A CPU and a GPU side by side

- CPU: a few cores, each with its own control logic and L1, sharing L2 and L3 and DRAM.
- GPU: many streaming multiprocessors of simple cores sharing an L2 and their own DRAM.
- The two connect over PCI Express.
- Both hierarchies bridge the processor-memory speed gap; the GPU exposes more levels to the programmer.

<Infographic src="/img/bits-mlso/s3-cpu-gpu-side-by-side.png" alt="Block diagram: a CPU with four cores each with ALU, control and L1, a shared L2 and L3 cache and DRAM, linked through PCI-Express to a GPU with four streaming multiprocessors, an L2 cache and its own DRAM" caption="CPU on the left, GPU on the right, linked by PCI-Express. The CPU has few cores with control logic and L1 each; the GPU has many streaming multiprocessors of simple ALUs sharing an L2 and its own DRAM." />

## GPU memory in numbers

- GPU performance depends strongly on memory behaviour.
- The H100 memory levels, from fastest and smallest to slowest and largest:

| Level | Scope | Size |
| --- | --- | --- |
| Registers | Per thread | 256 KB per SM; 65,536 32-bit values per SM |
| Shared memory or L1 | Per block | Up to 228 KB per SM |
| L2 cache | All SMs | 50 MB |
| Global memory (HBM3) | All threads | 80 GB at 3.35 TB/s |

- HBM means high bandwidth memory; H100 names an NVIDIA GPU of the Hopper architecture.
- The width of the pyramid grows downward with capacity: 256 KB of registers per SM up to 80 GB of HBM3.
- Latency grows from about one cycle for registers to hundreds of cycles for HBM.
- Registers and shared memory sit inside each SM; only the L2 and HBM are shared by all 132 SMs.
- Each level up is faster but smaller, so tiling stages data upward and reuses it there.
- Keep data in registers and shared memory; each trip to global memory costs hundreds of cycles.

### Naive and tiled matrix multiplication

- For $C = AB$ with $n \times n$ matrices:
  - the naive method reads the same data from global memory again and again; it needs $2n$ global values per output;
  - the tiled method loads $T \times T$ tiles into shared memory and reuses each value $T$ times.

$$
Q_{\text{naive}} = 2n^{3}, \qquad Q_{\text{tiled}} = \frac{2n^{3}}{T}
$$

- $Q$: the number of global-memory loads.
- $2$: one value from $A$ and one from $B$.
- $n^3$: the total number of multiply-add steps.
- $T$: the tile size.
- In words: tiling divides global traffic by the tile size.
- With $T = 32$ that is 32 times less traffic.
- This is block (tiled) matrix decomposition, sized to fit shared memory.

```python
import numpy as np

def tiled_matmul(a, b, t):
    n = a.shape[0]
    c = np.zeros((n, n))
    loads = 0
    for i0 in range(0, n, t):
        for j0 in range(0, n, t):
            acc = np.zeros((t, t))
            for k0 in range(0, n, t):
                tile_a = a[i0:i0 + t, k0:k0 + t]
                tile_b = b[k0:k0 + t, j0:j0 + t]
                loads += tile_a.size + tile_b.size
                acc += tile_a @ tile_b
            c[i0:i0 + t, j0:j0 + t] = acc
    return c, loads

rng = np.random.default_rng(0)
n = 64
a, b = rng.random((n, n)), rng.random((n, n))
naive = 2 * n ** 3
print("n = 64, naive loads 2n^3 =", naive)
for t in (1, 4, 8, 16, 32):
    c, loads = tiled_matmul(a, b, t)
    ok = np.allclose(c, a @ b)
    print(f"T = {t:2d}: loads {loads:7d}  formula 2n^3/T {naive // t:7d}  reduction {naive / loads:5.1f}x  correct {ok}")

print("n = 1024, T = 32:", 2 * 1024 ** 3 // 32, "loads against", 2 * 1024 ** 3)
```

```text
n = 64, naive loads 2n^3 = 524288
T =  1: loads  524288  formula 2n^3/T  524288  reduction   1.0x  correct True
T =  4: loads  131072  formula 2n^3/T  131072  reduction   4.0x  correct True
T =  8: loads   65536  formula 2n^3/T   65536  reduction   8.0x  correct True
T = 16: loads   32768  formula 2n^3/T   32768  reduction  16.0x  correct True
T = 32: loads   16384  formula 2n^3/T   16384  reduction  32.0x  correct True
n = 1024, T = 32: 67108864 loads against 2147483648
```

**Reading the output**

- For $n = 64$ the naive count is $2n^3 = 524{,}288$ loads.
- The measured tiled counts equal $2n^3/T$ exactly: 131,072 for $T = 4$, 65,536 for $T = 8$, 16,384 for $T = 32$.
- The product is correct in every case (`correct True`).
- For $n = 1024$ and $T = 32$: 67,108,864 loads against 2,147,483,648.
- A wrong value would be a tiled count that does not shrink with $T$.

**Line by line**

- `loads += tile_a.size + tile_b.size` counts the values loaded for one tile pair.
- `acc += tile_a @ tile_b` accumulates the partial product over the shared dimension, so the result equals the full product.

**Failure case**

- $T$ is limited by shared memory: $T = 32$ needs two tiles of 32 by 32 floats (8 KB) per block, fine on an H100; very large $T$ would not fit.
- Tiling does not help when there is no reuse (such as vector add).

## Coalescing and bank conflicts

### Memory coalescing

- Memory coalescing: adjacent threads should access adjacent memory locations, so the hardware needs fewer transactions.
- Example: thread 0 reads element 0, thread 1 reads element 1, thread 2 reads element 2, thread 3 reads element 3.
- Global memory is read in 32-byte sectors.
- A warp reading 32 consecutive floats needs $32 \times 4 = 128$ bytes, exactly 4 sectors.
- If thread $j$ reads element $s \cdot j$ (stride $s$), the efficiency is

$$
\eta = \frac{1}{\min(s, 8)}
$$

- $s$: the stride, the distance in elements between the addresses read by consecutive threads.
- In words: stride 2 wastes half the bandwidth; any stride of 8 or more uses only 4 bytes of each 32-byte sector, that is 12.5%.
- Stride 1 reads 0, 1, 2, 3, ...; stride 2 reads 0, 2, 4, 6, ...; stride 4 reads 0, 4, 8, 12, ...
- A strided pattern wastes memory bandwidth.

:::note Correction
- The list 0, 4, 8, 12 is stride 4; stride 3 reads 0, 3, 6, 9.
- The efficiency formula is $1/\min(s, 8)$.
- The correct term is coalescing, not "coercing".
:::

### Coalesced against strided access

- Stride 1: threads T0 to T7 read consecutive floats 0 to 7, all inside one 32-byte sector: one fetch, every byte used, $\eta = 1$.
- Stride 2: the same threads read floats 0, 2, 4, ..., 14, spread over two sectors: twice the bytes fetched, half unused, $\eta = 1/2$.
- A full warp touches 4 sectors at stride 1 and 8 at stride 2.
- Neighbouring threads should touch neighbouring addresses.

### Shared-memory bank conflicts

- Shared memory has 32 banks of 4-byte words.
- Threads that hit different words of one bank are serialised: this is a bank conflict.
- Multiple threads accessing different words in the same bank may need to run one after another.
- For a warp accessing words with stride $s$, the conflict degree is

$$
d = \gcd(s,\ 32)
$$

- $d$: the number of threads that collide in one bank, so the access takes $d$ passes.
- $\gcd$: the greatest common divisor.
- In words: a stride sharing a large factor with 32 puts many threads in the same bank.
- Worked examples:
  1. Stride 32 (a column of a 32 by 32 tile): $\gcd(32, 32) = 32$, a 32-way conflict.
  2. Stride 33: $\gcd(33, 32) = 1$, no conflict.
- The fix is padding: add one extra word to each row, so rows are 33 words wide.
  - Padding means adding unused memory space to avoid bank conflicts.

```python
import math
import numpy as np

SECTOR = 32
WARP = 32

def sectors_touched(stride, elem=4):
    addresses = np.arange(WARP) * stride * elem
    return len(set(addresses // SECTOR))

def efficiency(stride):
    return 1.0 / min(stride, 8)

print("stride  sectors  bytes used / fetched  formula 1/min(s,8)")
for s in (1, 2, 3, 4, 8, 16, 32):
    sec = sectors_touched(s)
    print(f"{s:6d}  {sec:7d}  {WARP * 4 / (sec * SECTOR):20.3f}  {efficiency(s):18.3f}")

def conflict_degree(stride):
    banks = np.arange(WARP) * stride % 32
    return int(np.bincount(banks, minlength=32).max())

print("stride  gcd(s,32)  measured conflict degree")
for s in (1, 2, 4, 8, 16, 32, 33):
    print(f"{s:6d}  {math.gcd(s, 32):9d}  {conflict_degree(s):24d}")
```

```text
stride  sectors  bytes used / fetched  formula 1/min(s,8)
     1        4                 1.000               1.000
     2        8                 0.500               0.500
     3       12                 0.333               0.333
     4       16                 0.250               0.250
     8       32                 0.125               0.125
    16       32                 0.125               0.125
    32       32                 0.125               0.125
stride  gcd(s,32)  measured conflict degree
     1          1                         1
     2          2                         2
     4          4                         4
     8          8                         8
    16         16                        16
    32         32                        32
    33          1                         1
```

**Reading the output**

- Stride 1 touches 4 sectors and uses all the bytes fetched (1.000); stride 2 touches 8 sectors (0.500); stride 4 gives 16 sectors (0.250).
- From stride 8 on, the warp touches 32 sectors and the efficiency floors at 0.125.
- The measured formula column equals $1/\min(s, 8)$ for every stride.
- The measured conflict degree equals $\gcd(s, 32)$: 1, 2, 4, 8, 16, 32 and 1 for stride 33.
- A wrong value would be a conflict degree of more than 1 at stride 33.

**Line by line**

- `addresses // SECTOR` maps each thread's byte address to its 32-byte sector.
- `np.arange(WARP) * stride % 32` is the bank each thread hits; `np.bincount(...).max()` is the worst collision.

**Failure case**

- The efficiency floor of 12.5% assumes 4-byte elements and 32-byte sectors; other sizes change the numbers.
- Two threads reading the same word of a bank are served together (a broadcast), which is not a conflict; this block does not model it.

## Occupancy and latency hiding

### The idea

- A GPU hides memory latency by switching among resident warps: while one waits for global memory, another issues.
- Occupancy is the share of the maximum thread capacity that is active:

$$
\text{occupancy} = \frac{\text{active threads}}{\text{maximum supported threads}}
$$

- The maximum on the H100 is 2,048 threads, which is 64 warps per SM (a warp is 32 threads).
- Higher occupancy hides more latency.
- By Little's law, if a load takes $\ell$ cycles and each warp computes for $c$ cycles between loads, the warps needed are

$$
W \ge \frac{\ell}{c}
$$

- In words: to keep the SM busy during one load, enough other warps must have $\ell$ cycles of work between them.
- Worked example: $\ell = 400$ and $c = 20$ need $400/20 = 20$ warps, an occupancy of $20/64 = 31\%$.
- Registers limit how many warps fit: with $r$ registers per thread and 65,536 per SM,

$$
W_{\max} = \left\lfloor \frac{65\,536}{32\, r} \right\rfloor
$$

- In words: each warp of 32 threads needs $32 r$ registers; divide the register file by that.
- The formula ignores register allocation granularity.

### Resident warps against registers

| Registers per thread $r$ | Resident warps | Occupancy | Enough for 20 warps? |
| --- | --- | --- | --- |
| 32 | 64 | 100% | yes |
| 64 | 32 | 50% | yes |
| 96 | 21 | 32.8% | yes |
| 128 | 16 | 25% | no |
| 255 | 8 | 12.5% | no |

- At $r = 64$ the SM holds 32 warps, more than enough.
- At $r = 128$ it holds 16, below the 20 needed, so the SM stalls on memory.
- Shared memory per block limits occupancy the same way.
- Enough resident warps hide memory latency; registers and shared memory decide how many fit.

<Infographic src="/img/bits-mlso/s3-warps-vs-registers.png" alt="Bar chart of resident warps per SM against registers per thread: 64, 32, 21, 16 and 8 warps for 32, 64, 96, 128 and 255 registers, with a dashed line at the 20 warps needed" caption="Resident warps against registers per thread. Bars below the dashed line at l / c = 20 (128 and 255 registers) leave the SM stalled on memory." />

```python
import math

LATENCY, COMPUTE = 400, 20
MAX_THREADS, MAX_WARPS, REGS_SM = 2048, 64, 65536

warps_needed = math.ceil(LATENCY / COMPUTE)
print("warps needed l/c =", warps_needed, " occupancy =", round(warps_needed / MAX_WARPS * 100, 2), "%")

print("registers/thread  resident warps  occupancy  enough?")
for r in (32, 64, 96, 128, 255):
    warps = min(MAX_WARPS, REGS_SM // (32 * r))
    print(f"{r:16d}  {warps:14d}  {warps / MAX_WARPS * 100:8.1f}%  {warps >= warps_needed}")

def occupancy(active_threads):
    return active_threads / MAX_THREADS

print("1024 active threads:", occupancy(1024))
```

```text
warps needed l/c = 20  occupancy = 31.25 %
registers/thread  resident warps  occupancy  enough?
              32              64     100.0%  True
              64              32      50.0%  True
              96              21      32.8%  True
             128              16      25.0%  False
             255               8      12.5%  False
1024 active threads: 0.5
```

**Reading the output**

- Warps needed: 20; occupancy 31.25%, rounded to 31%.
- 32 and 64 registers per thread: 64 and 32 warps; 96: 21 warps; 128: 16 warps; 255: 8 warps.
- Only 128 and 255 registers fall short of 20 warps.
- A wrong value would be more than 64 resident warps.

**Line by line**

- `min(MAX_WARPS, REGS_SM // (32 * r))` caps the register-limited warps at the hardware limit.
- `math.ceil(LATENCY / COMPUTE)` rounds up, because a fraction of a warp is not a warp.

**Failure case**

- Maximum occupancy is not the goal: a kernel with high reuse of registers can run faster at low occupancy if each warp has long compute between loads, since $c$ is then large and $W$ small.

## Memory bandwidth considerations

### The idea

- Memory bandwidth is the maximum rate at which data can move between memory and processors.
- High computation speed is meaningless without fast data access.
- Multi-core CPUs: bandwidth is shared among cores, so contention is possible; caches reduce memory access latency.
- GPGPUs: very high theoretical bandwidth, but sensitive to access patterns; coalesced access is critical.

### The roofline model

- Arithmetic intensity:

$$
I = \frac{\text{FLOPs performed}}{\text{bytes moved to or from memory}}
$$

- In words: how much arithmetic you do for each byte you fetch.
- Attainable performance with peak compute $F$ and bandwidth $B$:

$$
P = \min(F,\ I \cdot B)
$$

- In words: you are limited either by compute or by bandwidth, whichever is lower.
- The H100 ridge point is $67\ \text{TFLOPS} / 3.35\ \text{TB/s} = 20$ FLOP per byte.
  - Below 20 FLOP per byte a kernel is limited by bandwidth; above it, by compute.
- Bandwidth, not FLOPs, limits low-intensity kernels on both CPUs and GPUs.

### Bandwidth of high-end consumer GPUs

- The chart shows consumer (GeForce and Titan) cards from 2008 to 2025 on a log scale, from about 128 GB/s to 1.8 TB/s.
- Data-centre GPUs are higher: H100 3.35 TB/s, H200 4.8 TB/s, B200 8 TB/s.
- By the roofline formula:
  - vector add gains the bandwidth ratio, 7.3 times;
  - GEMM (general matrix multiplication) gains the compute ratio, 13.4 times (with the CPU assumed at 5 TFLOPS).
- These are idealised, peak-based estimates.

<Infographic src="/img/bits-mlso/s3-gpu-bandwidth-over-years.png" alt="Line chart on a log scale of memory bandwidth in GB/s of high-end NVIDIA consumer GPUs from GTX 280 in 2008 to RTX 5090 around 2025" caption="Bandwidth of high-end NVIDIA consumer GPUs, 2008 to 2025, log scale: about 128 GB/s for the GTX 280 up to the RTX 5090 at about 1.8 TB/s." />

## Optimising memory performance

- For multi-core CPUs:
  - use locality of reference to benefit from caches;
  - avoid false sharing by separating data written by different threads;
  - use cache-aware data structures.
- For GPGPUs:
  - align memory access for coalescing;
  - use shared memory to avoid global-memory latency;
  - minimise bank conflicts.
- General strategies:
  - balance compute against memory loads;
  - use pipelining and tiling techniques.
- Locality example, loop order: a row walk uses all 16 floats of each 64-byte line, a column walk only one per line.
  - $Q_{\text{row}} = n^2/16$ and $Q_{\text{col}} = n^2$; for $n = 4096$ that is 1.05 million lines against 16.8 million, 16 times the traffic for the same arithmetic (derived and simulated in [Caches, memory and interconnects](/docs/bits/ml-system-optimization/session-3/caches-memory-interconnects)).
- Most memory optimisations do one thing: use every byte that is moved.

### The GPU memory model

- Work-groups (blocks) run on compute units with registers and fast local memory.
- Global memory lives on the GPU device; host (CPU) main memory lies beyond it.
- Data is copied locally, and transfers overlap with compute.

<Infographic src="/img/bits-mlso/s3-gpu-memory-model.png" alt="Diagram of a GPU with compute units, each holding processing elements with registers, an instruction unit and local memory, linked to global memory on the GPU device and to host-side main memory" caption="Work-groups run on compute units with registers and fast local memory; global memory lives on the GPU device; host main memory lies beyond it. Data is copied locally and transfers overlap with compute." />

## When does a GPU pay off

### The idea

- Data usually starts in host memory and must cross PCIe to the GPU.
- For work $W$ (FLOPs), data volume $D$ and link bandwidth $B_{\text{link}}$:

$$
T_{\text{CPU}} = \frac{W}{F_{\text{CPU}}}, \qquad T_{\text{GPU}} = \frac{D}{B_{\text{link}}} + \frac{W}{F_{\text{GPU}}}
$$

- $F$: the attainable rate from the roofline formula.
- In words: the GPU time is the transfer time plus the kernel time; the CPU has no transfer.
- Assume $B_{\text{link}} = 25$ GB/s effective (PCIe 4.0 x16 peaks at 31.5 GB/s per direction).

### Worked examples

1. Vector add, $n = 10^8$:
   - $D = 3 \times 4 \times 10^8 = 1.2$ GB;
   - GPU: 48 ms transfer plus 0.36 ms kernel $= 48.4$ ms;
   - CPU: $1.2\ \text{GB} / 460.8\ \text{GB/s} = 2.6$ ms;
   - the CPU is faster by about 18 times.
2. GEMM, $n = 8192$:
   - $W = 2n^3 = 1.1 \times 10^{12}$ FLOPs and $D = 805$ MB;
   - GPU: $32.2 + 16.4 = 48.6$ ms;
   - CPU at 5 TFLOPS: 220 ms;
   - the GPU is faster by about 4.5 times.
- The link at 25 GB/s is 18 times slower than host DRAM and 134 times slower than HBM.
- Data crossing it for every kernel erases the GPU's advantage.
- All times here are idealised estimates; measured results vary with utilisation and implementation.

<details>
<summary><strong>Time breakdown in milliseconds</strong></summary>

| Case | CPU | GPU transfer | GPU compute | GPU total |
| --- | --- | --- | --- | --- |
| Vector add | 2.6 | 48 | 0.36 | 48.4 |
| GEMM | 220 | 32.2 | 16.4 | 48.6 |

</details>

```python
F_GPU, B_GPU = 67e12, 3.35e12
F_CPU, B_CPU = 5e12, 460.8e9
B_LINK = 25e9

def attainable(intensity, peak, bandwidth):
    return min(peak, intensity * bandwidth)

print("H100 ridge point:", round(F_GPU / B_GPU, 1), "FLOP/byte")
print("vector add intensity 1/12:", round(attainable(1 / 12, F_GPU, B_GPU) / 1e9), "GFLOPS on GPU,",
      round(attainable(1 / 12, F_CPU, B_CPU) / 1e9), "GFLOPS on CPU")

n = 10 ** 8
d = 3 * 4 * n
t_cpu = d / B_CPU
t_xfer = d / B_LINK
t_kernel = d / B_GPU
print("vector add: D =", d / 1e9, "GB")
print(f"  CPU {t_cpu * 1e3:.1f} ms | GPU {t_xfer * 1e3:.1f} + {t_kernel * 1e3:.2f} = {(t_xfer + t_kernel) * 1e3:.1f} ms | CPU faster by {(t_xfer + t_kernel) / t_cpu:.1f}x")

m = 8192
w = 2 * m ** 3
d = 3 * 4 * m * m
t_cpu = w / F_CPU
t_xfer = d / B_LINK
t_kernel = w / F_GPU
print(f"GEMM: W = {w:.3g} FLOPs, D = {d / 1e6:.0f} MB")
print(f"  CPU {t_cpu * 1e3:.0f} ms | GPU {t_xfer * 1e3:.1f} + {t_kernel * 1e3:.1f} = {(t_xfer + t_kernel) * 1e3:.1f} ms | GPU faster by {t_cpu / (t_xfer + t_kernel):.1f}x")
print("link vs host DRAM:", round(B_CPU / B_LINK), "x slower; vs HBM:", round(B_GPU / B_LINK), "x slower")
print("compute ratio F_GPU / F_CPU:", round(F_GPU / F_CPU, 1))
```

```text
H100 ridge point: 20.0 FLOP/byte
vector add intensity 1/12: 279 GFLOPS on GPU, 38 GFLOPS on CPU
vector add: D = 1.2 GB
  CPU 2.6 ms | GPU 48.0 + 0.36 = 48.4 ms | CPU faster by 18.6x
GEMM: W = 1.1e+12 FLOPs, D = 805 MB
  CPU 220 ms | GPU 32.2 + 16.4 = 48.6 ms | GPU faster by 4.5x
link vs host DRAM: 18 x slower; vs HBM: 134 x slower
compute ratio F_GPU / F_CPU: 13.4
```

**Reading the output**

- The ridge point is 20.0 FLOP per byte.
- Vector add has intensity $1/12$ (one add per 12 bytes: two reads and one write of 4 bytes); the roofline gives 279 GFLOPS on the GPU and 38 GFLOPS on the CPU.
- Vector add: CPU 2.6 ms; GPU $48.0 + 0.36 = 48.4$ ms; the CPU is 18.6 times faster (quoted as about 18 times by rounding down).
- GEMM: CPU 220 ms; GPU $32.2 + 16.4 = 48.6$ ms; the GPU is 4.5 times faster.
- The link is 18 times slower than host DRAM and 134 times slower than HBM; the compute ratio is 13.4.
- A wrong value would be a GPU time below the transfer time.

**Line by line**

- `min(peak, intensity * bandwidth)` is the roofline.
- `3 * 4 * n` counts three arrays of 4-byte floats; `3 * 4 * m * m` counts three matrices.

:::note Added for this site
- The intensity of vector add, $1/12$ FLOP per byte, is derived here from the three arrays.
- The source states the resulting times but not the intensity.
:::

**Failure case**

- The GPU also loses when the data are small: the fixed launch and transfer cost is not amortised.
- Offload when arithmetic intensity is high or the data already lives on the GPU.

### When GPUs perform best

- GPU performance comes from massive thread parallelism plus high memory bandwidth.
- Unlike latency-optimised CPUs, GPUs are throughput-optimised.
- They perform best with:
  - a large data size $n$ and a high parallel fraction $P$;
  - minimal branching;
  - well-structured memory access.

## Common mistakes

- Mistake: "A GPU is just a faster CPU."
  - Why it feels right: it has more cores and higher peak FLOPS.
  - Do instead: remember it optimises throughput; one thread is slower, and the GPU needs thousands of threads in flight.
- Mistake: "Branches cost nothing on a GPU."
  - Why it feels right: each thread has its own scalar code.
  - Do instead: make branch conditions uniform per warp; an even/odd split costs 20 cycles for 10 of work.
- Mistake: "Read a matrix column in each thread."
  - Why it feels right: it is the natural loop.
  - Do instead: have adjacent threads read adjacent addresses; stride 8 or more keeps only 12.5% of the bandwidth.
- Mistake: "Highest occupancy is always best."
  - Why it feels right: more warps hide more latency.
  - Do instead: compute $W \ge \ell/c$; beyond that, extra warps add nothing.
- Mistake: "Offload everything to the GPU."
  - Why it feels right: the GPU has 7.3 times the bandwidth.
  - Do instead: add the transfer time; vector add was 18.6 times slower on the GPU.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> What is a warp, and how many threads does it have?</summary>

- A group of 32 threads that execute the same instruction together.
- An SM executes warps.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What do `blockIdx.x`, `blockDim.x` and `threadIdx.x` give?</summary>

- `blockIdx.x`: the block number.
- `blockDim.x`: the threads per block.
- `threadIdx.x`: the thread number inside its block.
- The element index is $\text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> How many blocks of 128 threads cover $n = 5\,000\,000$ elements?</summary>

1. $5\,000\,000/128 = 39\,062.5$.
2. Round up: 39,063 blocks.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A kernel has $\ell = 600$ cycles of load latency and $c = 30$ cycles of compute per warp between loads. How many warps are needed, and how many registers per thread are the most that allow it?</summary>

1. $W \ge 600/30 = 20$ warps.
2. $\lfloor 65536/(32 r) \rfloor \ge 20$ gives $r \le 102.4$, so $r \le 102$ registers per thread.
3. $r = 96$ fits (21 warps); $r = 128$ does not (16 warps).

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A kernel reads shared memory with stride 6. What is the conflict degree, and what does stride 7 give?</summary>

1. $\gcd(6, 32) = 2$: a 2-way conflict.
2. $\gcd(7, 32) = 1$: no conflict.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> $n = 4096$ GEMM with tile size 16. How many global loads do the naive and the tiled kernels need?</summary>

1. Naive: $2n^3 = 2 \times 4096^3 = 137\,438\,953\,472$.
2. Tiled: divide by 16: $8\,589\,934\,592$.
3. The tiled kernel needs 16 times fewer loads.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Why did the vector add lose on the GPU although the GPU has 7.3 times the bandwidth?</summary>

- The data (1.2 GB) must cross a 25 GB/s link first: 48 ms.
- The kernel itself takes 0.36 ms, but the CPU does the whole job in 2.6 ms from its own memory.
- The arithmetic intensity (1/12 FLOP per byte) is far below the ridge point of 20, so there is no compute to amortise the transfer.

</details>

## Go deeper

- NVIDIA, "NVIDIA H100 Tensor Core GPU Architecture", white paper, 2022.
- NVIDIA, "CUDA C++ Best Practices Guide": coalescing, shared memory, occupancy.
- Nickolls, Buck, Garland and Skadron, "Scalable parallel programming with CUDA", ACM Queue, 2008.
- Lindholm, Nickolls, Oberman and Montrym, "NVIDIA Tesla: a unified graphics and computing architecture", IEEE Micro, 2008.
- Williams, Waterman and Patterson, "Roofline: an insightful visual performance model for multicore architectures", Communications of the ACM, 2009.
- These are the sources cited in the deck; they were not re-opened for these notes.

## Check yourself

- I can compute the thread index and the number of blocks for a kernel.
- I can compute the cost and efficiency of a divergent branch.
- I can compute global-memory loads for naive and tiled matrix multiplication.
- I can compute coalescing efficiency and bank-conflict degree for a stride, and fix a conflict by padding.
- I can compute the warps needed to hide latency and the warps that fit in the registers.
- I can use the roofline and the transfer-time model to decide whether to offload.

## Where to go next

- Next: [CPU and GPU clusters, GPU communication and resource management](/docs/bits/ml-system-optimization/session-3/clusters-and-resource-management).
- Related: [Caches, memory and interconnects](/docs/bits/ml-system-optimization/session-3/caches-memory-interconnects).
