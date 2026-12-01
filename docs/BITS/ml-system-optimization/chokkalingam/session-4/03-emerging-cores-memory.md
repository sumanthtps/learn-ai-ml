---
id: bits-mlso-s4-emerging-cores-memory
title: "Emerging CPU Cores, Memory Architecture and Resource Management"
sidebar_label: "3 · Emerging cores and memory"
sidebar_position: 3
slug: /bits/ml-system-optimization/session-4/emerging-cores-memory
description: "Why CPUs became heterogeneous (P-cores, E-cores, GPU, NPU), why data movement costs more energy than arithmetic, how the memory hierarchy and the three buses work, and how resource management balances load and scheduling across CPUs, GPUs and clusters."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Modern chips combine different engines on one die and send each task to the engine with the lowest energy, because moving a byte costs far more than computing on it, and a resource manager must keep every engine evenly busy.

:::note Source and status
- Class of Prof. S P Chokkalingam.
- Follows class meeting 4 (22 November 2026) and deck 4, slides 27 to 35.
- The two code blocks were run with Python 3.12.4 and the standard library only.
- The energy figures are historical 45 nm values from the deck (Horowitz, 2014, not re-opened). The 15 W and 2 W NPU example uses assumed figures.
- The vendor table (Intel, AMD and others) is the deck's list; product names were not checked against current vendor pages.
- The greedy load-balancing example is added for this site.
:::

:::note Added for this site
- The greedy longest-task-first assignment in the load-balancing code block is not in the class material. It shows how a better schedule shrinks the makespan.
:::

:::tip Before you start
- Memory hierarchy (L1, L2, L3, DRAM): taught in Session 3; re-stated here in short.
- Makespan and load balance: taught in Session 2.
- Reading time: about 35 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - compute the energy of a task as $P \times t$ and choose between a CPU and an NPU;
  - say how many bytes $n$ address lines can reach;
  - explain load balancing and the completion-time formula, and name the hazards for CPUs, GPUs and clusters.
:::

## In 30 seconds

- Think of a phone that does three jobs at once: the CPU runs the app, the GPU draws graphics and the NPU tidies a photo with AI.
- A task sent to the wrong engine is slow or wasteful; sent to the right one it is quick and cheap.
- Analogy: a hospital sends a patient to the right specialist, not to a general doctor for everything.
- The surprise: fetching a number from main memory costs about 170 times as much energy as multiplying it.
- So the fast chip is the one whose data is nearby.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Heterogeneous | Different kinds of cores on one system | P-cores plus E-cores plus NPU |
| P-core | Performance core, for latency-sensitive work | Running an app in the foreground |
| E-core | Efficiency core, for background and parallel work | Syncing mail |
| SoC | System on chip: CPU, GPU, NPU on one die | A phone processor |
| NPU | Neural processing unit for AI inference | Photo clean-up |
| Energy | Power times time, $E = P \times t$ | 15 W for 40 ms is 600 mJ |
| Bus | Pathway connecting CPU, memory and I/O | Address, data, control |
| Load balancing | Spreading work evenly | 55 tasks each, not 100 and 10 |
| Makespan | Finish time of the last task | The slowest worker decides |
| Bottleneck | The part that cannot keep up | Memory bandwidth on a GPU |

## Why CPU architecture is changing

- For many years CPU performance improved mainly by:
  - increasing clock frequency;
  - increasing IPC (instructions per cycle);
  - adding more CPU cores;
  - increasing cache size;
  - improving branch prediction and pipelining.
- These approaches face limits:
  - Higher frequency increases power and heat (the power wall of Session 3).
  - More cores do not always give proportional performance.
  - AI workloads require massive parallel computation.
  - Systems need high performance and low energy together.
- A processor cannot simply increase its speed indefinitely, because heat and power consumption become major problems.
- Therefore processors are moving toward heterogeneous and specialised computing. Heterogeneous means combining different types of processing cores or architectures within a single system to match tasks to hardware.
- **Evolution of CPU cores**
  1. Single-core: one core executes instructions sequentially.
  2. Multi-core: multiple cores run independent tasks concurrently.
  3. P-cores (performance): high performance for latency-sensitive work.
  4. E-cores (efficiency): power-efficient background and parallel work.
  5. Heterogeneous: P-cores plus E-cores with workload-aware execution.
- **Key idea:** more cores are not better for every workload. Match the workload to the right core, considering performance, latency, parallelism and energy.

## Toward heterogeneous SoCs

- A system on chip (SoC) combines several kinds of compute engine on one chip:
  - a CPU with P-cores (performance) and E-cores (efficiency) for general workloads;
  - a GPU for highly parallel graphics and compute;
  - an NPU (neural processing unit) for AI and ML inference.
- The CPU handles general tasks, the GPU handles highly parallel tasks and the NPU accelerates AI workloads. The scheduler sends each task to the most efficient engine.
- Example: in a smartphone, the CPU may handle application control, the GPU may process graphics and the NPU may accelerate AI-based image processing, all at the same instant.
- From single core, to a multi-core CPU (cores 1 to 4), to a modern SoC (CPU with P and E cores, GPU, NPU): from one engine to several specialised ones.
- Energy for a task is power multiplied by time:

$$E = P \times t$$

- **In words:** a task costs the power it draws for as long as it runs.
- **Worked example** (assumed figures: an on-device model)
  1. On a CPU core at 15 W for 40 ms: $15 \times 0.040 = 0.6$ J, that is 600 mJ.
  2. On an NPU at 2 W for 10 ms: $2 \times 0.010 = 0.02$ J, that is 20 mJ.
  3. The NPU uses 30 times less energy.
  4. The ratio depends on workload, hardware and measurement; it is not universal.
- The NPU wins on both $P$ and $t$ because, like a TPU, it is built around the MAC.
- **Fundamental idea:** different workloads call for different hardware; choose the compute engine that is most efficient for the workload.
- **Takeaway:** heterogeneous chips save energy by running each task on the engine with the lowest $P \times t$.

## Emerging CPUs, GPUs and NPUs

| Family | CPU / SoC family | CPU architecture | GPU | AI accelerator |
| --- | --- | --- | --- | --- |
| Intel | Core Ultra | P-cores + E-cores | Intel Arc | Intel AI Boost NPU |
| AMD | Ryzen AI | Zen cores | Radeon | XDNA / XDNA 2 NPU |
| Qualcomm | Snapdragon X | Oryon CPU | Adreno | Hexagon NPU |
| Apple | Apple Silicon (M-series) | Performance + efficiency cores | Apple GPU | Neural Engine |
| Google | TPU / Cloud TPU | none (host CPU separate) | none | TPU |
| NVIDIA | Grace / Tegra / RTX / data centre | Arm CPU (Grace, Tegra); RTX pairs with x86 hosts | NVIDIA GPU | Tensor Cores |
| MediaTek | Dimensity | Arm CPU cores | Immortalis / Mali | APU (NPU) |
| Samsung | Exynos | Arm CPU cores | Xclipse (AMD RDNA-based) | NPU |
| Huawei | Kirin / Ascend | Arm CPU cores | Maleoon | NPU (Da Vinci); Ascend for data centres |

- Different companies use different names, but the basic architecture is similar: general cores for control, a GPU for parallel work and a MAC engine for AI.
- Client SoCs integrate CPU, GPU and NPU; data centres pair CPUs with discrete accelerators.

## Code you can run: energy per task and the cost of moving data

- We compute the CPU and NPU energies, the energy cost table in multiples of a float multiply, and how many bytes $n$ address lines reach.

```python
cpu_power_w, cpu_time_s = 15.0, 0.040
npu_power_w, npu_time_s = 2.0, 0.010
e_cpu = cpu_power_w * cpu_time_s
e_npu = npu_power_w * npu_time_s
print("CPU energy (mJ):", e_cpu * 1000)
print("NPU energy (mJ):", e_npu * 1000)
print("ratio:", round(e_cpu / e_npu, 1))
print("power ratio:", cpu_power_w / npu_power_w, "time ratio:", cpu_time_s / npu_time_s)

energy_pj = {
    "8-bit integer add": 0.03,
    "32-bit float multiply": 3.7,
    "32-bit read, 8 KB SRAM": 5,
    "32-bit read, DRAM": 640,
}
base = energy_pj["32-bit float multiply"]
for name, e in energy_pj.items():
    print(f"{name:<24} {e:7.2f} pJ  = {e / base:7.2f} x a float multiply")
print("DRAM read / float multiply:", round(640 / 3.7, 1))
print("DRAM read / SRAM read:", 640 / 5)

units = [("GiB", 2 ** 30), ("TiB", 2 ** 40), ("PiB", 2 ** 50)]
for n, (unit, size) in [(32, units[0]), (48, units[1]), (57, units[2])]:
    print("address lines", n, "->", 2 ** n // size, unit)
```

**Reading the output**

- CPU 600 mJ, NPU 20 mJ, ratio 30.0, as in the worked example. The NPU draws 7.5 times less power and takes 4 times less time; the ratios multiply to 30.
- A DRAM read costs 172.97 times a float multiply (about 170), and 128 times an SRAM read.
- An 8-bit integer add costs 0.01 of a multiply: arithmetic is nearly free next to a memory read.
- 32 address lines reach 4 GiB, 48 reach 256 TiB and 57 reach 128 PiB.
- Failure case: the NPU ratio of 30 depends on assumed power and time. A model that does not map to the NPU's supported operations gets no such saving.

**Line by line**

- `e_cpu / e_npu` divides energies, so units cancel.
- The `units` pairs divide $2^n$ by the size of one GiB, TiB or PiB to print whole numbers.

## Why memory architecture matters

- A processor continuously moves data along this path: storage, memory, cache, compute, cache, memory.
- Performance depends on both computation speed and data-movement speed. A fast processor can remain idle if data cannot be supplied quickly enough.
- A processor is only as effective as its ability to receive the data it needs.
- Reading data from DRAM consumes considerably more energy than performing many simple arithmetic operations. Efficient memory architecture is essential.
- Example: even a very fast processor cannot work efficiently if it waits continuously for data from memory.
- **Energy per operation** (historical 45 nm figures):

| Operation | Energy |
| --- | --- |
| 8-bit integer add | 0.03 pJ |
| 32-bit float multiply | 3.7 pJ |
| 32-bit read, 8 KB SRAM | 5 pJ |
| 32-bit read, DRAM | 640 pJ |

- At 45 nm a DRAM read cost about 170 times a floating-point multiply. Ratios differ on modern nodes, but moving data still dominates energy.
- **Memory hierarchy and data movement**
  - Storage (SSD or HDD): long-term persistence, highest capacity, lowest speed.
  - Main memory (DRAM): large capacity, holds the working dataset.
  - Cache (L3, then L2, then L1): fast access, reduces memory latency.
  - CPU or accelerator (CPU, GPU, NPU): computation, executes operations.
  - On the way back: the cache supports reuse and locality and feeds compute units; results are written back to main memory.
- Cache levels, from Session 3:
  - L1 is private to each core.
  - L2 and L3 are shared across the cores in this simple model (on many real CPUs L2 is per core).
  - A lookup tries L1 first, then L2, then L3, and only then main memory.
  - Main memory is much slower to fetch from than cache, and frequently used data is easy to reach if it stays in cache.
- Data moves down to the compute unit, then results return up to memory. Every level trades capacity for speed.
- **Takeaway:** moving a byte costs far more energy than computing on it.

## Bus architecture

- A bus is a communication pathway that connects components of a computer.

| Bus | Purpose | Direction | Carries |
| --- | --- | --- | --- |
| Data | Transfers actual data | Bidirectional | Instructions, operands, results |
| Address | Specifies the location | CPU to memory or I/O | Memory or I/O address |
| Control | Controls and coordinates | Bidirectional | Read, write, interrupt, control |

- The data bus transfers the data itself. The address bus identifies where data is read from or stored. The control bus carries signals such as read, write and interrupt.
- **Address bus width.** With $n$ address lines the processor can address:

$$\text{addressable memory} = 2^n \text{ bytes}$$

- **In words:** each added line doubles the reachable memory.
- Examples: $n = 32$ gives 4 GiB (the old 32-bit limit); 48 bits gives 256 TiB; some x86-64 systems support 57-bit virtual addresses (CPU and OS permitting).
- **One memory read on the bus**
  1. Address bus: the CPU places the address, for example `0x1000`.
  2. Control bus: the CPU asserts READ.
  3. Data bus: memory returns the value at `0x1000` to the CPU.

<Infographic src="/img/bits-mlso/s4-memory-system-bus.png" alt="System bus diagram: CPU, Memory and Input and Output all attach to the same control, address and data buses" caption="CPU, memory and I/O all attach to the same three buses. Address lines run one way, from the CPU outwards; data and control lines run both ways." />

- Reading the diagram:
  - The CPU, memory and I/O all attach to the same three buses.
  - Address lines go one way (CPU outwards); data and control lines go both ways.
- Modern chips replace the shared bus with point-to-point links and on-chip interconnects, but the three roles remain.
- **Takeaway:** the address bus width fixes how much memory a processor can reach.

## Resource management

- Modern GPU and CPU clusters must manage many resources:

| Resource | Where it matters |
| --- | --- |
| CPU cores | Multi-core CPUs |
| GPU threads | GPUs and accelerators |
| Memory | All systems: CPU, GPU, clusters |
| Network bandwidth | Clusters and distributed systems |
| Storage I/O | Datacenters and HPC systems |

- Poor resource management directly reduces scalability and efficiency.
- **The picture:** processes A and B and an AI task all go through the resource manager, which controls three groups:
  - Compute: CPU, GPU, NPU.
  - Memory: RAM, cache (with levels).
  - I/O: network, storage.
- **Functions of resource management** (five):
  1. Resource allocation and 2. load balancing: both give efficient resource use.
  3. Scheduling: gives maximum utilisation.
  4. Memory management and 5. memory optimisation: both give performance with efficiency.
  - Together they yield optimal system performance. Managers such as Slurm and Kubernetes implement them.

<Infographic src="/img/bits-mlso/s4-resource-management-functions.png" alt="Tree: Resource Management splits into allocation, load balancing, scheduling, memory management and memory optimisation, leading to efficient resource use, maximum utilisation, performance plus efficiency, and optimal system performance" caption="Five functions feed three outcomes, which together give optimal system performance." />

- **Takeaway:** every resource, from cores to storage, needs a manager, or scalability suffers.

## Balancing, scheduling and memory

- **Load balancing** distributes work evenly across processors. **Scheduling** determines which task runs and when. **Memory management** controls how memory is allocated and used.
- Platform focus:
  - CPU systems focus on thread distribution and cache efficiency.
  - GPU systems focus on thread blocks, memory access and utilisation.
  - Cluster systems focus on data distribution, network communication and node utilisation.
- The main goal: reduce waiting and maximise useful work.
- Example: if one processor has 100 tasks and another has only 10, the first takes longer because it runs more tasks. Load balancing spreads the work more evenly, because one processor holding the major share slows the whole job.
- Load balancing goal: if one processor takes longer, the whole system waits and efficiency drops. Minimise the slowest:

$$\min\ \max(T_1, T_2, \dots, T_N)$$

- **In words:** choose the assignment whose slowest processor finishes earliest.
- Scheduling objective: the last task decides.

$$T_{completion} = \max(\text{finish time of all tasks})$$

- **In words:** the job is done when the last task is done. $T_i$ is the execution time on processor $i$.
- By platform:

| Function | Multi-core CPU | GPU | CPU/GPU cluster |
| --- | --- | --- | --- |
| Load balancing | Spread threads evenly across cores | Enough even blocks for all SMs | Even data partitions across nodes |
| Scheduling | OS CPU scheduler: fewer idle cores, fewer context switches | Warp schedulers hide memory latency | Job schedulers: fewer idle nodes, less communication delay |
| Memory: minimise | Latency; coherence traffic, false sharing | Global-memory latency via shared memory | Remote access; distributed memory |
| Memory: maximise | Cache hit rate | Coalescing, cache hit rate | Locality of data to compute |
| Memory: avoid | Memory contention | Bandwidth saturation | Network bandwidth saturation |

- **Takeaway:** the goals are shared; only the hazards differ by platform.

## Code you can run: makespan and load balancing

- We show the 100-against-10 example, then compare a block split with a greedy longest-first split of the same twelve tasks.

```python
import heapq

def makespan(tasks, workers, strategy):
    loads = [0.0] * workers
    if strategy == "block":
        size = len(tasks) // workers
        for w in range(workers):
            loads[w] = sum(tasks[w * size:(w + 1) * size])
    elif strategy == "greedy":
        heap = [(0.0, w) for w in range(workers)]
        heapq.heapify(heap)
        for t in sorted(tasks, reverse=True):
            load, w = heapq.heappop(heap)
            loads[w] = load + t
            heapq.heappush(heap, (loads[w], w))
    return max(loads), loads

print("one processor has 100 tasks, another 10 (1 s each):")
print("completion:", max(100, 10), "s; even split would give", (100 + 10) / 2, "s")

tasks = [9, 8, 7, 6, 5, 4, 3, 2, 1, 1, 1, 1]
print("total work:", sum(tasks), "ideal on 4:", sum(tasks) / 4)
for s in ["block", "greedy"]:
    m, loads = makespan(tasks, 4, s)
    print(s, "loads:", loads, "makespan:", m, "efficiency:", round(sum(tasks) / 4 / m * 100, 1), "%")

per_node = 100 / 16
slow = per_node * 1.2
print("16 nodes: even share", per_node, "slowest node", slow, "extra wait", round(slow - per_node, 2))
```

**Reading the output**

- With 100 and 10 unit tasks the completion time is 100 s, while an even split would give 55 s.
- Twelve tasks total 48 s of work, so the ideal on four workers is 12 s.
- The block split (consecutive chunks) gives loads 24, 15, 6, 3: makespan 24 s, efficiency 50 percent.
- The greedy split gives 12, 12, 12, 12: makespan 12 s, efficiency 100 percent.
- The cluster example: even share 6.25 s, slowest node 7.5 s, so the others wait 1.25 s, as in the 16-node model.
- Failure case: greedy only helps when task sizes are known in advance. With unknown sizes, work stealing or dynamic scheduling is needed. This note is an addition.

**Line by line**

- `sorted(tasks, reverse=True)` places the biggest tasks first, so small ones fill gaps at the end.
- The heap always yields the least-loaded worker.

## Summary: CPU, GPU, cluster and TPU

| Feature | Multi-core CPU | GPU | Cluster | TPU |
| --- | --- | --- | --- | --- |
| Memory model | Shared | Shared (device memory) | Distributed | HBM + software-managed on-chip memory |
| Best for | Task parallelism | Data parallelism | Massive distributed workloads | Dense tensor operations |
| Core count | Few (4 to 64+) | Thousands | Thousands to millions | Tens of thousands of MACs per chip |
| Bottleneck | Cache and synchronisation | Memory bandwidth | Network communication | Memory bandwidth; supported operations |
| Latency | Low | Higher per thread | High (network) | Low and predictable for inference |
| Throughput | Moderate | Very high | Extremely high | Very high for supported workloads |

- A bottleneck is a point where the flow of work, data or processing becomes slow because one part cannot keep up with the others.
- Each design trades flexibility for throughput, and each is limited by moving data rather than computing on it.
- **Takeaway:** choose the platform whose bottleneck your workload avoids.

## Common mistakes

- Mistake: buying more cores for every workload.
  - Why it feels right: more cores sounded like more speed.
  - Instead: match the workload to the core; more cores are not better for every workload.
- Mistake: counting only arithmetic when estimating energy.
  - Why it feels right: arithmetic is what the program says.
  - Instead: a DRAM read costs about 170 float multiplies; count data movement.
- Mistake: splitting tasks into equal-count chunks.
  - Why it feels right: equal counts look fair.
  - Instead: balance by size; the block split above had 50 percent efficiency against 100 percent.
- Mistake: reading energy ratios as constants.
  - Why it feels right: 30 times sounds universal.
  - Instead: it depends on workload, hardware and measurement.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name the three buses and which one is one-way.</summary>

- Data, address and control.
- The address bus is one-way, from the CPU outwards; data and control are bidirectional.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> How much memory do 32 address lines reach?</summary>

- $2^{32}$ bytes, which is 4 GiB.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A CPU core uses 15 W for 40 ms; an NPU uses 2 W for 10 ms. Compare the energy.</summary>

- CPU: 600 mJ. NPU: 20 mJ.
- The NPU uses 30 times less.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> One processor has 100 tasks and another 10, one second each. What is the completion time, and what could it be?</summary>

- Completion is $\max(100, 10) = 100$ s.
- An even split would give 55 s each.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Why does a TPU still need a host CPU?</summary>

- Operations outside the TPU's supported set run poorly or stay on the host.
- The host also issues programs and input data through the TPU interface.

</details>

## Go deeper

- M. Horowitz, "Computing's energy problem (and what we can do about it)", ISSCC 2014 (the energy table; cited from the deck, not re-opened).
- The deck's vendor table (Intel, AMD, Qualcomm, Apple, Google, NVIDIA, MediaTek, Samsung, Huawei): check each vendor's current documentation before relying on product names.

## Check yourself

- I can explain why CPUs became heterogeneous.
- I can compute energy as $P \times t$ and compare engines.
- I can name the three buses and compute addressable memory.
- I can describe the five functions of resource management.
- I can write the makespan objective and spot an imbalance.

## Where to go next

- Next: [Parallel kNN](/docs/bits/ml-system-optimization/session-4/parallel-knn).
- Related: [Tensor Processing Units](/docs/bits/ml-system-optimization/session-4/tpu).
