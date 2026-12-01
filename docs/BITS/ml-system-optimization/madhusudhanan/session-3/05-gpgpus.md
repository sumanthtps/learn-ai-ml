---
id: bits-mlsom-s3-gpgpus
title: "GPGPUs: SIMT, the GPU memory hierarchy and the PCIe bottleneck"
sidebar_label: "5 · GPGPUs"
sidebar_position: 5
slug: /bits/mlso-madhusudhanan/session-3/gpgpus
description: "Streaming multiprocessors, warps and SIMT, the GPU memory hierarchy, coalescing, latency hiding with resident warps, locality against parallelism, and when a GPU pays off once the PCIe transfer is counted."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** A GPU makes many simple threads fast together, but its speed depends on how data is laid out and on how little has to cross the slow link between the host and the GPU.

:::note Source and status
- Class of Prof. Madhusudhanan B, 22 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Slides: the GPGPU, memory and PCIe slides of the session deck (`Ses-3.pptx` by Praveenkumar Gopagoni, read from the longer text version of the same deck).
- Every code block was run with Python 3; every printed number is quoted from that run.
- The architecture is given a light pass here, with the H100 to be explained in more detail later; the divergence, bank-conflict and roofline material is on the slides only and is marked.
- Related notes of the other set: [GPGPUs](/docs/bits/ml-system-optimization/session-3/gpgpus).
:::

:::warning Not confirmed
Memory sizes of newer NVIDIA parts and the market remarks about HBM prices are recollections; they were not checked against a source for these notes.
:::

:::tip Before you start
- You should know SIMD and pipelines: see [Pipelining, SIMD and MIMD](/docs/bits/mlso-madhusudhanan/session-3/pipelines-simd-mimd).
- You should know memory bandwidth: see [Cores, caches and memory bandwidth](/docs/bits/mlso-madhusudhanan/session-3/caches-memory-bandwidth).
- Reading time: about 45 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - count the resident threads and warps of an H100;
  - say why adjacent threads should touch adjacent memory;
  - decide how many warps are needed to hide a memory latency;
  - compute whether a job pays off on a GPU once the PCIe transfer is included.
:::

## In 30 seconds

- A GPU has thousands of simple threads; a CPU has a few very strong ones.
- Everyday example: adding a million numbers. A CPU with 96 threads works through them in turns; a GPU with 270,000 threads gives each thread a tiny share.
- Analogy: packing for a formal event. Shirt, trousers and jacket hang next to each other, so you pull them out in one go; scattered clothes take many trips. Memory works the same way.
- The data must first travel to the GPU, and that trip can cost more than the computation.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| GPGPU | General-purpose GPU, built for massive parallel throughput | H100 |
| Streaming multiprocessor (SM) | A group of GPU cores with its own threads and small memories | 132 SMs on an H100 |
| Warp | 32 threads that run one instruction together | 2048 threads give 64 warps |
| Kernel, grid, block | A GPU function, its threads, and their groups | A grid of blocks of 256 threads |
| HBM | High-bandwidth memory used as GPU global memory | 80 GB at 3.35 TB/s |
| Coalescing | Adjacent threads reading adjacent addresses | One fetch serves a warp |
| PCIe | The bus that links host and GPU | About 25 GB/s |
| Offloading | Moving data between GPU memory and host RAM | KV cache to DDR5 |

## What a GPGPU is

- A general-purpose GPU is designed for massive parallel throughput.
- It allows thousands of cores.
- These cores are organised into groups called streaming multiprocessors (SMs).
- Each SM has threads that run concurrently.
- One block of an SM tries to do one group of SIMT operations, so that the data is optimised.
- A CPU core, or a thread in a CPU, is far more powerful than a GPU thread.
  - A CPU has to focus on caches, branch prediction, input and output, and so on.
  - It can talk to the operating system, talk to input-output devices, and do complex computation.
- The H100 can support 132 streaming multiprocessors, and each SM has 2,048 threads.
  - A CPU server gives 48 cores, 96 threads; to add a million numbers the CPU has 96 threads, while the GPU has about 270,000.
- Those numbers are not directly comparable, since GPU threads are lightweight, yet on parallel work the GPU might finish sooner.
- The bandwidth seen before was 460 GB/s for the host; the GPU memory gives 3.35 TB/s, which is roughly seven times faster.
- A CPU makes one thread fast; a GPU makes many threads fast together.

| Aspect | CPU | GPU (H100 SXM) |
| --- | --- | --- |
| Cores | Few, powerful (96) | Thousands, simpler (16,896) |
| Optimised for | Low latency | High throughput |
| Control logic | Complex | Minimal |
| Cache | Large (L3, hundreds of MB) | Smaller (L2, 50 MB) |
| Bandwidth | 460.8 GB/s (DDR5) | 3.35 TB/s (HBM3) |
| Capacity | Up to TBs | 80 GB |
| Peak FP32 | A few TFLOPS | 67 TFLOPS |

:::note Correction
- The FP32 peak of the H100 SXM on the deck is 67 TFLOPS; a figure of 57 is a slip.
- By the numbers used here, 2,048 / 32 = 64 warps per SM and $132 \times 2048 = 270{,}336$ resident threads.
:::

## The SIMT model

- GPUs are designed for massive parallelisation, done with single instruction, multiple threads (SIMT).
- The core concept: each thread computes one index independently, so they act in true parallelism.
- With NVIDIA, CUDA programming launches a kernel, which is a grid of threads grouped into blocks.
- A warp is made of 32 threads.
- The hierarchy: an SM has 2,048 threads, broken into warps of 32 threads, grouped in blocks.
- That is why an Intel GPU running a CUDA program does not run effectively without some manipulation.
- The deck: thread $i$ finds its element by

$$
i = \text{blockIdx} \cdot \text{blockDim} + \text{threadIdx}
$$

- In words: a thread's global index is the block number times the block size plus its place in the block.
- Covering $n$ elements with block size $b$ needs $\lceil n/b \rceil$ blocks.
- The time chart of the deck is about idle time: later in the course it shows how to reduce it.

### Worked example: a million elements

1. $n = 10^6$ elements, block size $b = 256$.
2. Blocks: $\lceil 10^6/256 \rceil = 3{,}907$.
3. Each block holds $256/32 = 8$ warps.
4. The last block covers only 64 elements.

### Branch divergence (from the slides)

- If the threads of a warp take different branches, the warp executes each path in turn and masks the others.
- Example: `if (i % 2 == 0) A(); else B();` with 10-cycle paths.
  - Cycles 1 to 10: even lanes run A, odd lanes wait; cycles 11 to 20: the reverse.
  - 20 cycles for 10 of useful work: 50% efficiency.
- A warp-uniform condition keeps all 32 lanes on one path: one pass.

## The GPU memory architecture

- A CPU has ALUs, control and an L1 cache, which together make a core; here there are four cores, supported by L2 and L3 cache on the way to RAM.
- This is connected through a PCIe bus, which links the motherboard to the memory system and the other devices; a GPU can also be connected to the PCIe bus.
  - That is why it is called a general-purpose GPU.
- The GPU also has an L1 cache and an L2 cache.
  - The L1 cache is associated with a streaming multiprocessor.
  - The L2 cache is common to all SMs.
  - L1 is similar to the CPU's, but here it belongs to an SM with 2,048 threads.

<Infographic src="/img/bits-mlso-m/s3-cpu-gpu-side-by-side.png" alt="Block diagram: a CPU with four cores each with ALU, control and L1, a shared L2 and L3 cache and DRAM, linked through PCI-Express to a GPU with four streaming multiprocessors, an L2 cache and its own DRAM" caption="CPU on the left, GPU on the right, linked by PCI-Express. The CPU has few cores with control logic and L1 each; the GPU has many streaming multiprocessors of simple ALUs sharing an L2 and its own DRAM." />

### Sizes and speeds

- The H100 has 80 GB of memory, called VRAM here.
- Newer parts have more: a workstation Blackwell card with 96 GB, and parts with 141 GB and about 196 GB of VRAM were named (not confirmed).
- The H100 is nowadays one of the most popular architectures in data centres; its global memory is HBM, high-bandwidth memory.
- All the RAM manufacturers that make DRAM for commercial or laptop RAM are now also making HBM because the profits are higher, which is part of why RAM prices have gone up (a remark made in passing; not confirmed).
- The L2 cache is about 50 MB; bus speeds run from about 384 GB/s up to 3.35 TB/s, and newer architectures have crossed that.
- L1 and L2 are very small; registers are per thread, about 256 KB per SM.
  - Divide by 2,048 threads to see how little each thread gets: 128 bytes, 32 registers.
- The whole idea is to reduce the communication traffic.
  - Only global memory (VRAM) access hurts, so how do I minimise global memory access?
  - VRAM is thought of as very fast, but the computation is much faster still.
- How to use shared memory and registers effectively is the million-dollar question.
- Deck: shared memory is fast, limited and user-controlled; global memory is accessible by all threads with high latency; constant and texture memory are specialised cached memories.

| Level | Scope | Size on H100 |
| --- | --- | --- |
| Registers | Per thread | 256 KB per SM |
| Shared memory and L1 | Per block | up to 228 KB per SM |
| L2 cache | All SMs | 50 MB |
| Global memory (HBM3) | All threads | 80 GB at 3.35 TB/s |

<Infographic src="/img/bits-mlso-m/s3-gpu-memory-model.png" alt="Diagram of a GPU with compute units, each holding processing elements with registers and local memory, linked to global memory on the GPU device and to host main memory" caption="Work-groups run on compute units with registers and fast local memory; global memory lives on the GPU device; host memory lies beyond it. Data is copied locally and transfers overlap with compute." />

## Coalescing: neighbours read neighbours

- Coalescing is a very important component.
- If you are going to access data, you want everything close to each other.
  - For a formal dress, shirt and trousers are close together and the jacket is next to it; you pull them out, put them in a bag, and go.
  - For informal wear it is a separate section.
- In the same way, give adjacent threads adjacent memory: most probably adjacent threads do the same task.
  - The gain is less searching and faster iteration.
- Efficiency at stride $s$ (the thread reads element $s \cdot j$), with 8 floats per 32-byte sector:

$$
\eta = \frac{1}{\min(s, 8)}
$$

- In words: stride 2 wastes half of the bandwidth; any stride of 8 or more uses only 4 bytes of each 32-byte sector, which is 12.5%.
- There can also be conflicts, when threads access the same memory, especially in shared memory.
- Shared memory has 32 banks of 4-byte words; threads that hit different words of one bank are serialised.
  - For a warp with word stride $s$, the conflict degree is $\gcd(s, 32)$.
  - Stride 32 gives a 32-way conflict; padding rows to 33 words gives $\gcd(33, 32) = 1$.
- Picture: threads $T_0$ to $T_7$ read adjacent addresses; with a stride the same threads reach across more sectors.
- The GPU architecture is cleverly built so that memory latency is minimised.

## Resident warps hide latency

- The mechanism: keep resident warps and keep the execution units busy.
- On the H100, an SM has 2,048 threads, which is 64 warps.
- Each warp takes $c$ cycles to compute between loads, and a load takes $\ell$ cycles.
- Warps needed:

$$
W = \frac{\ell}{c}
$$

- In words: while one warp waits $\ell$ cycles for memory, enough other warps must be ready to fill that time with their own compute.
- Worked example: $\ell = 400$ cycles, $c = 20$ cycles.
  1. Warps needed: $400/20 = 20$.
  2. Occupancy: $20/64 = 31\%$.
- Registers limit residency: with $r$ registers per thread and 65,536 registers per SM, $\lfloor 65536/(32 r) \rfloor$ warps fit, up to 64.

```python
import math

sms = 132
threads_per_sm = 2048
warp = 32
print("resident threads:", sms * threads_per_sm)
print("warps per SM:", threads_per_sm // warp)
cpu_threads = 192
print("against 192 CPU hardware threads:", round(sms * threads_per_sm / cpu_threads), "times more")

registers_per_sm_bytes = 256 * 1024
print("register bytes per thread at full residency:", registers_per_sm_bytes // threads_per_sm)
print("32-bit registers per thread:", registers_per_sm_bytes // threads_per_sm // 4)

n, block = 10**6, 256
blocks = math.ceil(n / block)
print()
print(f"{n} elements, block {block}: {blocks} blocks, {block // warp} warps each")
print("last block covers", n - (blocks - 1) * block, "elements")

latency, compute = 400, 20
need = latency / compute
print()
print(f"warps needed to hide latency: {need:.0f}, occupancy {need / 64:.0%}")
print("regs per thread  warps that fit  hides latency")
for r in (32, 64, 96, 128, 255):
    fit = min(64, 65536 // (r * warp))
    print(f"{r:15d} {fit:15d}  {'yes' if fit >= need else 'no'}")
```

**Reading the output**

- Resident threads: 270,336; warps per SM: 64; against 192 CPU threads that is 1,408 times more.
- Registers per thread at full residency: 128 bytes, 32 registers.
- A million elements in blocks of 256: 3,907 blocks of 8 warps; the last block covers 64 elements.
- Warps needed 20 gives 31% occupancy.
- Warps fitting by registers: 64, 32, 21, 16 and 8 for 32, 64, 96, 128 and 255 registers per thread.
  - At 128 or 255 registers fewer than 20 warps fit, so the SM stalls on memory.
- A value above 64 warps would break the hardware limit.

**Line by line**

- `registers_per_sm_bytes // threads_per_sm` divides the register file among the resident threads.
- `min(64, 65536 // (r * warp))` caps residency at the 64-warp limit.

<Infographic src="/img/bits-mlso-m/s3-warps-vs-registers.png" alt="Bar chart of resident warps per SM against registers per thread: 64, 32, 21, 16 and 8 warps for 32, 64, 96, 128 and 255 registers, with a dashed line at the 20 warps needed" caption="Resident warps against registers per thread. Bars below the dashed line at 20 warps (128 and 255 registers) leave the SM stalled on memory." />

### Bandwidth over the years

- The biggest challenge is the memory bandwidth, and on a GPU it is insanely high.
- On an H100 the peak can theoretically reach tens of teraflops (67 for FP32).
- What becomes important is how effectively it is programmed.
- Over the last 15 years, from the GTX 580 in 2012 to gaming GPUs such as the RTX 4090 or 5090, the bandwidth went from about 128 GB/s to almost 2,048 GB/s.
- It was a one-lane road; it has become a ten-lane road.
- Again, the question is how to optimise the memory.
- A good textbook is Hennessy and Patterson (reference book 2); for CUDA programming, the CUDA C Best Practices Guide.

<Infographic src="/img/bits-mlso-m/s3-gpu-bandwidth-over-years.png" alt="Line chart on a log scale of memory bandwidth in GB per second of high-end NVIDIA consumer GPUs from 2008 to 2025" caption="Bandwidth of high-end NVIDIA consumer GPUs, 2008 to 2025, log scale: about 128 GB/s to about 1.8 TB/s." />

:::note Correction
- The ratio from 128 to 2,048 GB/s is 16 times, not 10 times; the deck's chart reaches about 1.8 TB/s.
:::

## Locality on a CPU, parallelism and tiling on a GPU

- In a multi-core system locality is the principle: data can be pushed quickly into the caches.
- On a GPGPU there is a massive number of threads, so the principle is parallelism, with tiling techniques; the H100 architecture will explain more later.
- Locality still helps. Take a row-major $n \times n$ array of floats.
  - A row walk uses all 16 floats of each 64-byte line.
  - A column walk uses one float per line.
  - That is $16$ times the traffic for the same arithmetic.
- Memory optimisation is all about using the data effectively and fetching it in the most efficient way.
- Deck: for $C = AB$ with $n \times n$ matrices, a naive kernel reads $2n$ global values per output; loading $T \times T$ tiles into shared memory reuses each value $T$ times, so global loads drop by $T$; with $T = 32$ that is 32 times less traffic.

```python
import math

def coalescing(stride, sector_floats=8):
    return 1 / min(stride, sector_floats)

def bank_conflict(stride, banks=32):
    return math.gcd(stride, banks)

print("stride  efficiency  sectors for a warp")
for s in (1, 2, 4, 8, 16):
    sectors = 32 * min(s, 8) // 8
    print(f"{s:6d} {coalescing(s):10.3f} {sectors:19d}")

print()
print("stride  bank conflict degree")
for s in (1, 2, 32, 33):
    print(f"{s:6d} {bank_conflict(s):10d}")

n, floats_per_line = 4096, 16
row_lines = n * n // floats_per_line
col_lines = n * n
print()
print("row walk lines:", row_lines, "column walk lines:", col_lines, "ratio:", col_lines // row_lines)

tile = 32
print("tiled matmul global loads per output: naive", 2 * 1024, "tiled", 2 * 1024 // tile)

print()
print("branch divergence: even lanes run A, odd lanes run B, 10 cycles each")
cycles = 20
print(f"cycles {cycles} for 10 of useful work, efficiency {10 / cycles:.0%}")
```

**Reading the output**

- Stride 1 gives efficiency 1.0 (4 sectors per warp); stride 2 gives 0.5 (8 sectors); stride 4, 0.25; strides 8 and 16, 0.125 (32 sectors).
- Bank conflicts: stride 1 gives 1, stride 2 gives 2, stride 32 gives 32, stride 33 gives 1.
- For $n = 4096$ a row walk touches 1,048,576 lines; a column walk 16,777,216 lines: 16 times more.
- Tiled matrix multiply: 2,048 global loads per output become 64 with $T = 32$ and $n = 1024$.
- Branch divergence: 20 cycles for 10 of work, 50%.
- If the column walk showed the same lines as the row walk, the matrix would be stored column-major.

**Line by line**

- `1 / min(stride, sector_floats)` is $\eta$.
- `math.gcd(stride, banks)` is the conflict degree.

## When does a GPU pay off?

- A GPU pays off when there are repeated tasks that can be put together in a streaming multiprocessor or in a warp.
- If a task is very small, try to put it in a warp.
- After a certain stage, if parallelisation cannot be achieved, the GPU is of no use.
- The host system has 460 GB/s with the latest DDR5.
- An SM-side memory has 3.35 TB/s, but the data has to be transferred, generally through the PCIe bus, which gives about 25 GB/s.
- That is where the bottleneck is: the PCIe transfer.
- Many ask why not just offload to the memory; this is offloading, a very interesting research area, also in large language models.
  - With about 2 TB of host RAM, how to do it? Sometimes the KV cache is offloaded, not the model weights.
  - With an inference engine, the KV cache is moved to RAM (DDR5); if a user logs in again and that memory is needed, the context is reloaded from RAM into the GPU.
  - These are optimisations; the details are out of scope here.
- The compute is very fast; the GEMM (general matrix multiplication) case, which will be taken up with the GEMM architecture, is where a GPU shows a huge advantage, because it can use its compute much better.
- GPU success comes from SIMT and from a bandwidth about seven times higher, as long as the data transfer between the two units is minimal.
- Moving data that sits in the GPU into DRAM is something to understand as well.

### Worked example from the deck

- Link: 25 GB/s effective for PCIe 4.0 x16 (peak 31.5 GB/s per direction).
- Vector add with $n = 10^8$ floats: data $3 \times 10^8 \times 4$ bytes $= 1.2$ GB.
  - GPU: 48.0 ms transfer plus 0.36 ms kernel, 48.4 ms.
  - CPU: $1.2/460.8 = 2.6$ ms.
  - The CPU is faster, because the arithmetic per byte is tiny.
- GEMM with $n = 8192$: $2n^3 = 1.1 \times 10^{12}$ FLOPs and 805 MB of data.
  - GPU: 32.2 ms transfer plus 16.4 ms compute, 48.6 ms.
  - CPU at 5 TFLOPS: 220 ms, so the GPU is 4.5 times faster.
- Roofline ridge point: $67 \times 10^{12} / 3.35 \times 10^{12} = 20$ FLOP per byte; below it a kernel is bandwidth-bound.

```python
def transfer_ms(gb, gb_per_s):
    return gb / gb_per_s * 1000

link = 25
host = 460.8
hbm = 3350

n = 10**8
d = 3 * n * 4 / 1e9
print(f"vector add n=1e8: data {d:.1f} GB")
gpu_move = transfer_ms(d, link)
gpu_kernel = transfer_ms(d, hbm)
cpu_time = transfer_ms(d, host)
print(f"GPU: {gpu_move:.1f} ms transfer + {gpu_kernel:.2f} ms kernel = {gpu_move + gpu_kernel:.1f} ms")
print(f"CPU: {cpu_time:.1f} ms, CPU is {(gpu_move + gpu_kernel) / cpu_time:.1f}x faster")

m = 8192
flops = 2 * m**3
d2 = 3 * m * m * 4 / 1e9
gpu_t = transfer_ms(d2, link) + flops / 67e12 * 1000
cpu_t = flops / 5e12 * 1000
print()
print(f"GEMM n=8192: {flops:.2e} FLOPs, data {d2 * 1000:.0f} MB")
print(f"GPU: {transfer_ms(d2, link):.1f} + {flops / 67e12 * 1000:.1f} = {gpu_t:.1f} ms")
print(f"CPU at 5 TFLOPS: {cpu_t:.0f} ms, GPU is {cpu_t / gpu_t:.1f}x faster")

print()
print("PCIe against host DRAM:", round(host / link, 1), "times slower;", "against HBM:", round(hbm / link), "times slower")
print("roofline ridge point:", 67e12 / 3.35e12, "FLOP per byte")
```

**Reading the output**

- Vector add: GPU 48.4 ms against CPU 2.6 ms; the CPU wins 18.6 times.
- GEMM: GPU 48.6 ms against CPU 220 ms; the GPU wins 4.5 times.
- PCIe is 18.4 times slower than host DRAM and 134 times slower than HBM.
- Ridge point 20 FLOP per byte.
- If the GPU time for the vector add were near the kernel time alone (0.36 ms), the transfer would have been forgotten.

**Line by line**

- `transfer_ms(gb, gb_per_s)` is the data size divided by the link speed, in milliseconds.
- `2 * m**3` is the FLOP count of a square matrix multiply.

- GPUs perform best with a large data size and high parallel fraction, minimal branching and well-structured memory access.
- Offload when arithmetic intensity is high or the data already lives on the GPU.

## Common mistakes

- Mistake: "A GPU thread is as strong as a CPU thread."
  - Why it feels right: both are called threads.
  - Instead: a GPU thread is a lightweight context; the strength comes from 270,336 of them.
- Mistake: "Move everything to the GPU."
  - Why it feels right: the compute is much faster.
  - Instead: the transfer over 25 GB/s PCIe can cost more than the computation, as in the vector add (48.4 ms against 2.6 ms).
- Mistake: "Any memory access pattern is fine, since the bandwidth is high."
  - Why it feels right: 3.35 TB/s sounds enough.
  - Instead: a stride of 8 uses 12.5% of each sector; keep neighbouring threads on neighbouring addresses.
- Mistake: "Use as many registers per thread as possible."
  - Why it feels right: registers are the fastest memory.
  - Instead: at 128 registers only 16 warps fit, below the 20 needed to hide latency.

## Practice questions

:::note Added for this site
The recording had no quiz; these questions were written for these notes.
:::

<details>
<summary><strong>Q1 (Easy).</strong> How many warps does an SM with 2,048 threads hold?</summary>

- $2048/32 = 64$ warps.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is the efficiency of a stride-4 access?</summary>

- $1/\min(4, 8) = 0.25$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A load takes 300 cycles and a warp computes 15 cycles between loads. How many warps hide the latency?</summary>

- $300/15 = 20$ warps, an occupancy of $20/64 = 31\%$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why does the vector add lose on the GPU while the matrix multiply wins?</summary>

- The vector add does very little arithmetic per byte, so the 25 GB/s transfer dominates: 48.4 ms against 2.6 ms.
- The matrix multiply does $2n^3$ FLOPs on $3n^2$ values, so its compute (16.4 ms) is comparable to the transfer and still beats the CPU's 220 ms.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> A model needs the KV cache of a user who logged in earlier to be reloaded from host RAM. How long does a 2 GB cache take over PCIe at 25 GB/s?</summary>

- $2/25 = 80$ ms.
- That is the price of offloading; it is acceptable when the alternative is recomputing the context.

</details>

## Go deeper

- Hennessy and Patterson, Computer Architecture: A Quantitative Approach (reference book 2 of the course; not re-opened).
- NVIDIA, CUDA C Best Practices Guide (a course reference; not re-opened).
- NVIDIA H100 architecture white paper, the source of the deck's H100 figures (not re-opened).
- See also the other set: [GPGPUs](/docs/bits/ml-system-optimization/session-3/gpgpus).

## Check yourself

- I can compute the resident threads and warps of an H100.
- I can compute coalescing efficiency and bank-conflict degree for a stride.
- I can compute warps needed to hide a latency, and how registers limit them.
- I can decide, with the PCIe transfer included, whether a job pays off on a GPU.

## Where to go next

- Next: [Clusters, GPU communication and resource management](/docs/bits/mlso-madhusudhanan/session-3/clusters-resource-management).
- Related: [Cores, caches and memory bandwidth](/docs/bits/mlso-madhusudhanan/session-3/caches-memory-bandwidth).
