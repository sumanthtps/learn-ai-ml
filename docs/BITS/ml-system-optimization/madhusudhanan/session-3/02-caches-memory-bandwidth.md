---
id: bits-mlsom-s3-caches
title: "Cores, caches and main memory: latency, hit rate and bandwidth"
sidebar_label: "2 · Caches and memory bandwidth"
sidebar_position: 2
slug: /bits/mlso-madhusudhanan/session-3/caches-memory-bandwidth
description: "How a server CPU is organised, what sits inside a core, the L1, L2 and L3 caches with their latencies, effective memory access time from the hit rate, and DDR5 bandwidth worked out in movies per second."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';
import MlsomCacheLab from '@site/src/components/viz/MlsomCacheLab';

**In one line.** A core is only as fast as the data reaching it: a hit in the small L1 cache costs a few cycles, a trip to RAM costs hundreds, so a few percent of misses decide the average speed.

:::note Source and status
- Class of Prof. Madhusudhanan B, 22 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Slides: the cache, memory-controller and bandwidth slides of the session deck (`Ses-3.pptx` by Praveenkumar Gopagoni, read from the longer text version of the same deck; the supplied file holds only its first sixteen slides).
- Every code block was run with Python 3 and numpy; every printed number is quoted from that run.
- The prices in rupees are a recollection of market prices; they were not checked.
- Related notes of the other set: [Caches, memory and interconnects](/docs/bits/ml-system-optimization/session-3/caches-memory-interconnects).
:::

:::tip Before you start
- You should know cores, threads and the cube law: see [Multi-core CPUs and the power wall](/docs/bits/mlso-madhusudhanan/session-3/multicore-power-wall).
- You should know weighted averages (General background).
- Reading time: about 35 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - draw the layers from register to RAM and give their latencies;
  - compute effective memory access time from a hit rate;
  - compute DDR5 bandwidth from the data rate and the channel count;
  - explain why the bandwidth of a server CPU is small for a transformer.
:::

## In 30 seconds

- Memory is organised in layers: tiny and fast near the core, big and slow far away.
- Everyday example: your desk, your shelf and the library. Papers on the desk take a second; a book from the library takes an hour.
- Analogy: the memory controller is a postman who sorts letters by street and door number so that one trip serves many houses.
- If 80 of 100 lookups hit the desk, the 20 trips to the library still dominate your day.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| L1, L2, L3 cache | Small fast memories on the chip, in three levels | L1 is a few KB per core |
| SRAM | The fast memory type used for the caches | L1 to L3 are SRAM |
| DRAM (RAM) | The large main memory | 256 GB on a server |
| Cache hit rate | Fraction of lookups found in the cache | 80 of 100 is 0.8 |
| EMAT | Effective memory access time, the average delay | 2 ns when every lookup hits |
| Memory controller | The unit that handles memory requests from the cores | The postman |
| Memory channel | A path on which data moves between RAM and CPU | DDR5-4800 gives 38.4 GB/s |
| Register | The fastest storage inside a core | Holds the two numbers being added |

## How a server CPU is organised

- Most servers today are multi-processor servers.
  - Do not confuse processors with cores: here there are two processors, processor 1 and processor 2.
- Each processor has its cores; in servers 48 cores is the bare minimum where one generally starts.
  - 48 cores give 96 threads on Intel.
  - Processor 1 has core 1 to core 48, and processor 2 has another 48.
  - So in all there are 96 cores from 2 processors, and 192 threads.
- Every core has its own L1 cache.
  - The beauty of it: it takes nanoseconds to move data from L1 into the arithmetic and logic unit (ALU).
- Example, adding two numbers A and B:
  1. If A and B are in the L1 data cache, they go to the private register.
  2. The instruction "add" comes from the L1 instruction cache.
  3. The ALU adds A and B.
- L1 therefore has two parts: L1 data and L1 instructions.
- L2 is the next cache, and it can be shared across cores: with 48 cores sharing, it is shared across 48.
- There may also be an L3, and some systems have an L4.
- All of these are built into the chip.
- Then comes the main memory, also called RAM; anything below RAM is not a concern for today.

### Why the levels matter: clock cycles

- Moving data from L1 into the ALU needs about 5 clock cycles.
- With the latest RAM it needs about 300 clock cycles.
- So L1 is faster than RAM by about 60 times.

### Sharing memory, and the bus between processors

- Shared memory brings its own challenges, and understanding the architecture is the first step.
- A bus connects processor 1 and processor 2.
- If you build an application where cores share data, keep that work inside one processor.
  - Use, say, cores 1 to 40 of processor 1 and keep the parallel work together.
  - That gives speed.
- It is possible to use some cores of processor 1 and some of processor 2, but then the system bus, though fast, becomes the limiting factor.
- Below the main memory (dynamic RAM) sits the SSD.

### What a bigger cache costs

- A 48-core system may cost about 1,00,000 to 1,10,000 rupees (a recollection).
- If L1 is $X$ and the machine has three times that cache, the motherboard price rises by 2 lakh, 2.5 lakh or 5 lakh, a huge difference.
  - This is a place to be careful: two vendors can differ hugely in price.
- Clock speed does have an impact, but the rule here is: compromise on clock speed, never on the L1 and L2 cache.
- The biggest challenge today is main memory.
  - Once a server happily held 1 TB of memory; today a start-up begins with 256 GB or 128 GB and grows.
  - Check that the motherboard has enough slots: 512 GB in each of two sets would be good, but budget constraints reduce it.
  - Make sure the motherboard can add more memory later, and also more GPUs.

## Inside a CPU core

- The ALU does the arithmetic and the basic AND and OR operations, along with addition and subtraction.
- The control unit ensures that the correct instructions are given.
- Registers store the data being worked on.
- The instruction pipeline tells what is to be done; there is a sequence to it, taken up in a later chapter.
- The L1 cache supplies data and instructions to the ALU through the control unit.
- The instruction decoder converts instructions into a format the machine understands.
- The load/store unit transfers data between registers and memory.
- The floating-point unit (FPU) does floating-point arithmetic.
- Each core is a complete processor, and cores work independently of each other.

| Component | Role |
| --- | --- |
| Arithmetic logic unit | Arithmetic and logical operations |
| Control unit | Directs and coordinates instruction execution |
| Registers | Fastest storage for temporary data and instructions |
| Instruction pipeline | Runs instruction stages concurrently |
| L1 cache | Small, fast, private cache |
| Branch prediction unit | Predicts branch outcomes to cut stalls |
| Instruction decoder | Converts machine instructions into internal operations |
| Load/store unit | Moves data between registers and memory |
| Floating-point unit | Floating-point arithmetic |

## The cache levels in detail

- L1 has two types: L1I holds instructions and L1D holds data.
- Data reaches L1 through L2.
  - From the RAM (the DRAM) data comes to L2; if there is an L3, data goes from DRAM to L3 and then to L2.
- Always remember that L1 is very small: KB today, while we speak of GB elsewhere, and it is split into instruction and data.
- L2 is larger, but do not get carried away.
  - If L2 is 256 KB and two cores share it, each may get only 128 KB.
  - It can also be made dedicated to one core.
- L3 comes next, then DRAM.
- Data flow on a lookup:
  1. An instruction needs some data and expects it in L1.
  2. If it is not in L1 (an L1 miss), L2 supplies it.
  3. If it is not in L2, the request goes to L3 and then DRAM.
  4. Each step makes the system noticeably slower; optimisation looks from this perspective.
- The measure is the cache hit rate: the fraction of lookups answered by the cache.

### Latencies by level

| Level | Scope | Size | Latency |
| --- | --- | --- | --- |
| L1I and L1D | Private | 32 to 128 KB | about 4 to 5 cycles |
| L2 | Core or cluster | 256 KB to a few MB | about 12 to 16 cycles |
| L3 (last-level cache) | All cores | MBs to hundreds of MB | about 40 to 70 cycles |
| DRAM | All cores | GBs to TBs | about 80 to 120 ns |

- Reading the table: L1 takes four to five cycles; L2 takes about three times more; L3 about ten times more than L1; DRAM is almost 20 times slower than L2.
- RAM takes about 80 to 120 nanoseconds.
  - If the data is not available as one contiguous block, the delay can exceed 120 ns and reach 300 ns.
- L4 can also exist, and from the RAM the next level is the SSD, the fastest disk easily available.
- The last-level cache is the final cache checked before main memory; usually that is the L3, but with an L4 present the L4 becomes the last-level cache.
- Caches work because programs show locality, and data moves in lines of 64 bytes:
  - Temporal locality: a word used now is likely to be used again soon, such as a loop variable or weights reused across a batch.
  - Spatial locality: the neighbours of a word are likely to be used next, such as walking an array in order.

:::note Correction
- "L1 is about 60 times faster than RAM" comes from 5 and 300 cycles; the exact ratio is $300/5 = 60$, and RAM against L2 (about 15 cycles) is $300/15 = 20$.
- Reading data from L1 was also described as "3 clock cycles" in one illustration; the table value is 4 to 5 cycles.
:::

## CPU performance depends on the cache

- Given a choice, look past the processor speed and give importance to the L1 and L2 cache, because access time grows from L1 to L2 and onwards.
- To squeeze out the maximum performance, check whether the data and the instructions arrive on time.
- That is captured by the effective memory access time, EMAT.
- The next component that needs to be fast is the RAM: speeds differ, prices vary, and the price view is just as important.

### What a clock cycle is

- Think of electricity at 50 hertz: AC at 50 cycles per second.
- Here the signal is more of a square wave.
- A clock of 1 GHz has $10^9$ such square waves each second.
- Each square wave is used to do one operation in the ALU.
- A 3 GHz processor can perform $3 \times 10^9$ operations per second.
  - An operation may be just reading data from the L1 cache.
- The period of one cycle is $1/f$, and one can see it as a time cycle or as a frequency; normally it is seen as a time cycle.

### Effective memory access time

- With hit rate $H$, cache time $T_{\text{cache}}$ and RAM time $T_{\text{memory}}$:

$$
\text{EMAT} = H \cdot T_{\text{cache}} + (1 - H)\, T_{\text{memory}}
$$

- In words: the average delay is the cache time on hits plus the RAM time on misses, weighted by how often each happens.
- Worked example: look up 100 items; 80 are in the L1 cache and 20 are not.
  1. Hit rate: $H = 0.8$; miss rate $0.2$.
  2. If every lookup hits, the cost is only about 2 ns.
  3. With 20% misses, the system degrades by roughly 20 ns.
  4. This is only an illustration.
- Check with $T_{\text{cache}} = 2$ ns and $T_{\text{memory}} = 100$ ns: $0.8 \times 2 + 0.2 \times 100 = 21.6$ ns.
- So what should be in L1?
  - That is what system-level programming is about: data must be continuously available across contiguous memory addresses.
- A classic ML case: the model weights.
  - If they are already in SRAM when the computation starts, it is great.
  - L1, L2 and L3 are also called SRAM.
  - What you call RAM is DRAM, dynamic RAM.

### With several levels

$$
\text{EMAT} = T_{L1} + m_1\,(T_{L2} + m_2\, T_{\text{memory}})
$$

- Here $m_1$ and $m_2$ are the miss rates of L1 and L2.
- In words: every access pays L1; a fraction $m_1$ continues to L2; a fraction $m_2$ of those continues to memory.
- Worked example: $T_{L1} = 1$, $T_{L2} = 4$, $T_{\text{memory}} = 100$ ns, $m_1 = 0.05$, $m_2 = 0.2$.
  1. Inside the bracket: $4 + 0.2 \times 100 = 24$.
  2. Multiply: $0.05 \times 24 = 1.2$.
  3. Add L1: $1 + 1.2 = 2.2$ ns.
  4. Without an L2: $1 + 0.05 \times 100 = 6$ ns.

```python
l1_cycles = 5
ram_cycles = 300
l2_cycles = 15
print("RAM against L1:", ram_cycles / l1_cycles, "times slower")
print("RAM against L2:", ram_cycles / l2_cycles, "times slower")

def emat(hit, t_cache, t_memory):
    return hit * t_cache + (1 - hit) * t_memory

print()
print("lecture example, T_cache = 2 ns, T_memory = 100 ns")
for hit in (1.0, 0.8):
    print(f"hit rate {hit:.2f}: EMAT {emat(hit, 2, 100):.1f} ns")

print()
print("deck example, T_cache = 1 ns, T_memory = 100 ns")
for hit in (0.99, 0.95, 0.90):
    print(f"hit rate {hit:.2f}: EMAT {emat(hit, 1, 100):.2f} ns")

t_l1, t_l2, m1, m2 = 1, 4, 0.05, 0.2
with_l2 = t_l1 + m1 * (t_l2 + m2 * 100)
without_l2 = t_l1 + m1 * 100
print()
print(f"two levels: {with_l2:.1f} ns, without L2: {without_l2:.1f} ns")
```

**Reading the output**

- RAM against L1 is 60 times slower; against L2 it is 20 times.
- Illustration numbers (cache 2 ns): hit rate 1.00 gives 2.0 ns, hit rate 0.80 gives 21.6 ns, close to the "about 20 ns" of the illustration.
- Deck numbers (cache 1 ns): 0.99 gives 1.99 ns, 0.95 gives 5.95 ns, 0.90 gives 10.90 ns.
- Two levels: 2.2 ns with the L2, 6.0 ns without it.
- A wrong EMAT would be near the average of the two times; the weights make it follow the hit rate.

**Line by line**

- `emat(hit, t_cache, t_memory)` is the formula above, in one line.
- `t_l1 + m1 * (t_l2 + m2 * 100)` nests the levels: only misses of L1 pay for L2.

<Infographic src="/img/bits-mlso-m/s3-cache-emat-vs-hit-rate.png" alt="Line chart of effective memory access time in nanoseconds against cache hit rate from 0.80 to 1.00, falling to a dashed floor of 1 ns, with points at 0.90, 0.95 and 0.99" caption="EMAT = 100 - 99H for a 1 ns cache and 100 ns memory. Each point of hit rate lost adds about 1 ns, because one miss costs as much as 100 hits; at H = 0.95 the time is already six times the floor." />

### Where the hit rate comes from: a small simulation

- A direct-mapped cache with 64-byte lines and 64 sets, driven by three access patterns of 4,096 float32 reads.

```python
import numpy as np

LINE_BYTES = 64
ITEM_BYTES = 4
SETS = 64

def hit_rate(addresses):
    tags = np.full(SETS, -1)
    hits = 0
    for a in addresses:
        line = a * ITEM_BYTES // LINE_BYTES
        s = line % SETS
        if tags[s] == line:
            hits += 1
        else:
            tags[s] = line
    return hits / len(addresses)

n = 4096
sequential = np.arange(n)
strided = (np.arange(n) * 16) % (n * 16)
repeat_small = np.tile(np.arange(256), n // 256)

for name, addr in (("sequential", sequential), ("stride 16 floats", strided), ("loop over 256 floats", repeat_small)):
    h = hit_rate(addr)
    print(f"{name:22s} hit rate {h:.4f}  EMAT {h * 2 + (1 - h) * 100:6.2f} ns")
```

**Reading the output**

- Sequential reads: 15 of every 16 four-byte floats share a 64-byte line, so the hit rate is $15/16 = 0.9375$ and EMAT is 8.12 ns.
- Stride 16 floats (one new line every read): hit rate 0.0, EMAT 100 ns, the full memory time.
- A loop over 256 floats that fits in the cache: hit rate 0.9961, EMAT 2.38 ns.
- The three patterns do the same number of reads; only the order differs.

**Line by line**

- `line = a * ITEM_BYTES // LINE_BYTES` finds which 64-byte line holds element `a`.
- `tags[s] == line` is a hit; otherwise the line is loaded and the old one is evicted.
- The simulation is a teaching model, not a measurement of a real CPU.

### Try the hit rate yourself

<MlsomCacheLab />

**What each control does**

- **Play, Step, Reset:** lower the hit rate one point at a time from 100% to 50%.
- **hit rate (%):** sets the hit rate directly.
- **cache time (ns):** the time of a hit.
- **memory time (ns):** the time of a miss.

**Try it yourself**

1. Leave the defaults (2 ns, 100 ns) and set the hit rate to 80%.
   - EMAT is 21.6 ns, 10.8 times the all-hits floor of 2 ns, and 93% of the time is spent on misses.
2. Set cache time to 1 ns and the hit rate to 95%.
   - EMAT is 5.95 ns, six times the floor, matching the deck.
3. Set the hit rate to 90% and raise memory time from 100 to 200 ns.
   - EMAT rises from 11.8 ns to 21.8 ns: slower RAM doubles the cost of every miss.

## The memory controller and DRAM bandwidth

- The RAM has a memory controller that handles memory requests from the cores.
- It does address management.
  - It is like a postman: a physical postman arranges the post by street, starting at door 32, going to door 64, then the next street with doors 1 to 31, and delivers in one trip.
  - The RAM manager, also called the memory controller, does the same for memory addresses.
- It must use all the components, read the data (a read), write data back (a write), and worry about synchronisation.
- The deck adds: the controller schedules reads and writes, controls DRAM timing and refresh, and is integrated on the CPU die since AMD Opteron (2003) and Intel Nehalem (2008), which gives lower latency and higher bandwidth.
- DRAM bandwidth is shared among the cores.
- The path on which data moves is called a memory channel.

### Worked example: DDR5-4800

- A system may specify DDR5-4800, or DDR5 at 6,400, and so on; a larger number means a larger channel.
- Peak bandwidth of one channel:

$$
B_{\text{channel}} = \text{data rate} \times \text{bytes per transfer} = 4800 \times 10^{6} \times 8\ \text{B} = 38.4\ \text{GB/s}
$$

- In words: millions of transfers per second times the bytes in each transfer.
- Capital B means bytes, small b means bits; one byte is 8 bits.
- Movie view: a high-resolution movie is about 1 GB, so one channel moves 38 movies in one second.
- That is not the end: count the channels.
  - Channels are CPU dependent; think of them, crudely, as the wiring that connects the memory to the CPU.
  - With 12 channels: $12 \times 38.4 = 460.8$ GB/s, so 460 movies move from RAM towards the L3 in one second.
- That may sound large, but it is very little for a transformer, which has to move billions of parameters.
  - We would like a bandwidth in terabytes per second, and at least five times faster than this.

```python
mt_per_s = 4800
bytes_per_transfer = 8
channel = mt_per_s * 1e6 * bytes_per_transfer / 1e9
print(f"one DDR5-4800 channel: {channel:.1f} GB/s")
print(f"movies of 1 GB per second: {int(channel)}")

channels = 12
server = channels * channel
print(f"{channels} channels: {server:.1f} GB/s, {int(server)} movies per second")

gpu_hbm = 3350
print(f"GPU HBM 3.35 TB/s against the host: {gpu_hbm / server:.2f} times")

b_core = 20
print(f"cores that saturate {server:.1f} GB/s when one core streams {b_core} GB/s: {server / b_core:.1f}")
cores = 96
share = server / cores
print(f"bandwidth per core when all {cores} cores stream: {share:.2f} GB/s")

for gb in (14, 140):
    print(f"moving {gb} GB of weights once: {gb / server * 1000:.0f} ms")
```

**Reading the output**

- One channel: 38.4 GB/s, 38 movies of 1 GB per second; twelve channels: 460.8 GB/s, 460 movies per second.
- A GPU at 3.35 TB/s is $3350/460.8 = 7.27$ times faster than the host memory.
- If one core can stream 20 GB/s, only $460.8/20 = 23$ cores saturate the memory (the 20 GB/s is an assumption of the deck).
- Spread over 96 cores, each gets 4.8 GB/s.
- Moving 14 GB of fp16 weights once takes 30 ms; 140 GB takes 304 ms.
- If the bandwidth per core rose with the core count, the 96-core line would be 96, not 23; memory-bound code stops scaling long before the cores run out.

**Line by line**

- `mt_per_s * 1e6 * bytes_per_transfer / 1e9` converts transfers per second to GB/s.
- `server / b_core` is the speedup bound of a memory-bound kernel.

<Infographic src="/img/bits-mlso-m/s3-bandwidth-saturation-96-cores.png" alt="Line chart of speedup against active cores for a streaming kernel on a 96-core CPU: it rises with ideal scaling and flattens at about 23 cores" caption="Dashed: ideal S = N. Solid: the bound from 460.8 GB/s with an assumed 20 GB/s per core. The line flattens at N of about 23: beyond it more cores give little unless the memory traffic changes, for example through cache reuse." />

## Common mistakes

- Mistake: "Choose the CPU by its clock speed."
  - Why it feels right: speed is the first number on the label.
  - Instead: look at the L1 and L2 cache and the memory channels; a compromise on clock is cheaper than one on cache.
- Mistake: "A 95% hit rate is good enough."
  - Why it feels right: it looks near 100%.
  - Instead: with 1 ns cache and 100 ns RAM, 95% gives 5.95 ns, six times the floor.
- Mistake: "Capital B and small b are the same."
  - Why it feels right: both are read as "b".
  - Instead: B is bytes, b is bits; one byte is 8 bits.
- Mistake: "All cores can use the full memory bandwidth."
  - Why it feels right: the label says 460.8 GB/s.
  - Instead: that bandwidth is shared by every core; 96 cores streaming get 4.8 GB/s each.

## Practice questions

:::note Added for this site
The recording had no quiz; these questions were written for these notes.
:::

<details>
<summary><strong>Q1 (Easy).</strong> What is the difference between L1I and L1D?</summary>

- L1I holds instructions and L1D holds data.
- Both are private to the core and small, a few KB to a few tens of KB.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A DDR5-4800 channel has 8 bytes per transfer. What is its peak bandwidth?</summary>

- $4800 \times 10^6 \times 8 = 38.4 \times 10^9$ bytes per second, 38.4 GB/s.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Cache 2 ns, memory 100 ns, hit rate 0.9. What is EMAT?</summary>

- $0.9 \times 2 + 0.1 \times 100 = 1.8 + 10 = 11.8$ ns.
- Nearly all of it comes from the 10% of misses.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why can a 2 MB L2 shared by two cores be worse than the label suggests?</summary>

- A shared cache is divided among the cores that use it.
- If both cores need the cache, each gets about half; the same arithmetic as 256 KB shared by two cores giving 128 KB each.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> A 7B-parameter fp16 model must be read once from RAM at 460.8 GB/s. How long does one read take, and what does that say about the token rate?</summary>

- Weights: $7 \times 10^9 \times 2 = 14$ GB; time $14/460.8 = 30$ ms.
- If every generated token reads all weights once, the host can make at best about 33 tokens per second, which is why GPU memory bandwidth matters.
- The 33 is derived here; it is not from the source.

</details>

## Go deeper

- Hennessy and Patterson, Computer Architecture: A Quantitative Approach, on caches and memory hierarchies (a course reference; not re-opened).
- See also the other set: [Caches, memory and interconnects](/docs/bits/ml-system-optimization/session-3/caches-memory-interconnects).

## Check yourself

- I can list the memory levels and their approximate latencies.
- I can compute EMAT from a hit rate.
- I can compute DDR5 bandwidth for one and for twelve channels.
- I can explain why caches matter more than the clock when buying a server.

## Where to go next

- Next: [NUMA, interconnects, cache coherence and threads](/docs/bits/mlso-madhusudhanan/session-3/numa-coherence-threads).
- Related: the cluster and PCIe limits in [Clusters and resource management](/docs/bits/mlso-madhusudhanan/session-3/clusters-resource-management).
