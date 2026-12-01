---
id: bits-mlso-s3-clusters-scheduling
title: "CPU and GPU clusters, GPU communication, resource management and matching workloads to hardware"
sidebar_label: "5 · Clusters and scheduling"
sidebar_position: 5
slug: /bits/ml-system-optimization/session-3/clusters-and-resource-management
description: "CPU-only and GPU-accelerated clusters, memory per GPU, all-reduce time inside and across nodes, Slurm, Kubernetes and YARN, fragmentation, gang scheduling, MIG, topology-aware placement and a decision guide for matching workloads to hardware."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Clusters add memory capacity and throughput, but communication falls about nine times in speed at the node boundary and idle GPUs are wasted by poor placement, so heavy traffic stays inside a node and schedulers must place jobs, not just count GPUs.

:::note Source and status
- Class of Prof. S P Chokkalingam.
- Follows the class meeting of 15 November 2026 and deck 3, from "CPU and GPU clusters" to the final decision guide and the "one training step on the hardware" summary.
- Every code block was run with Python 3; every printed number is quoted from that run.
- The 16 bytes per parameter and the NVLink and InfiniBand figures are the deck's, taken from the ZeRO paper and NVIDIA material; they were not re-checked against the sources.
- The split of the 16 bytes into 2, 2 and 12, the MIG profile table beyond the 1g.10gb and 3g.40gb names, and the backfilling and placement toys are added for these notes and marked below.
- Four names were garbled in the class audio (CPU-only, NVLink, Slurm, YARN); the correct names are used, with `:::note Correction` boxes.
:::

:::tip Before you start
- You should know what a GPU, HBM and PCIe are: see [GPGPUs](/docs/bits/ml-system-optimization/session-3/gpgpus).
- You should know cores, shared memory and NUMA: see [Caches, memory and interconnects](/docs/bits/ml-system-optimization/session-3/caches-memory-interconnects).
- You should know all-reduce and the overhead model: see [Session 2 chapters](/docs/bits/ml-system-optimization/session-2/before-you-start).
- Reading time: about 40 minutes, plus 10 minutes to run the code.
- After this chapter you can:
  - compare CPU-only and GPU-accelerated clusters;
  - compute the memory needed to train a model and decide whether it fits;
  - compute all-reduce time inside and across nodes;
  - compute GPU utilisation and spot fragmentation;
  - explain gang scheduling, backfilling and MIG;
  - choose the right hardware layer for a workload.
:::

## In 30 seconds

- A cluster is many computers (nodes) joined by a network and managed as one pool.
- Everyday example: a shared university lab where students book machines; a free seat in each room does not help a group of eight that wants to sit together.
- Analogy: GPUs inside one node talk over a motorway (NVLink); between nodes they use a country road (InfiniBand), about nine times slower.
- So heavy communication stays inside the node.
- A resource manager (the scheduler) decides which job gets which GPUs and when.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Node | One computer in a cluster | 8 GPUs and 2 CPUs |
| Interconnect | Network between nodes | InfiniBand |
| NVLink | High-speed link between GPUs in one node | 900 GB/s per H100 |
| All-reduce | Every GPU combines results and gets the total | Summing gradients |
| Gradient | The values GPUs exchange in training | FP16 gradients |
| Gang scheduling | All workers of a job start together | 8 GPUs at once |
| Fragmentation | Enough free GPUs in total but not together | 12 free, 3 per node |
| MIG | Multi-Instance GPU: one GPU split into isolated parts | 7 slices |
| Affinity | Pin threads to cores | Keeps caches warm |

## Big picture

```mermaid
flowchart TD
  J["Job request"] --> RM["Resource manager<br/>Slurm, Kubernetes, YARN"]
  RM --> N1["Node 1<br/>CPUs, GPUs, NVLink"]
  RM --> N2["Node 2<br/>CPUs, GPUs, NVLink"]
  N1 -->|"InfiniBand"| N2
  N1 --> G["Gradient all-reduce"]
  N2 --> G
```

## CPU-only and GPU-accelerated clusters

### CPU-only clusters

- They consist solely of multi-core CPU nodes.
- Suited to:
  - control-heavy logic;
  - large in-memory databases;
  - distributed file systems;
  - ETL (extract, transform, load) pipelines.
- Benefits:
  - more memory per node;
  - well supported by Hadoop, Spark and MPI;
  - easier to manage and deploy.
- Limitations:
  - lower computational throughput;
  - slower on compute-intensive tasks such as deep learning.
- Inside a node: the CPUs share the node's memory (shared-memory MIMD); multi-socket nodes may show NUMA effects.
- Across nodes: an interconnect links the nodes and the shared disks; nodes exchange messages, for example with MPI.

<Infographic src="/img/bits-mlso/s3-cpu-only-cluster.png" alt="Five nodes, each with three CPUs and shared memory, connected by an interconnect and to shared disks" caption="CPU-only cluster: each node has several CPUs sharing the node's memory; an interconnect links the nodes, and shared disks sit below. Nodes exchange messages." />

### GPU-accelerated clusters

- Nodes with CPUs and one or more GPUs (NVIDIA, AMD).
- Ideal for:
  - training large deep-learning models (CNNs, Transformers);
  - image and video processing;
  - simulations.
- Benefits:
  - massive parallelism over thousands of CUDA cores;
  - faster GEMM and convolutions;
  - throughput in the TFLOPS range.
- Limitations:
  - lower memory per GPU;
  - needs GPU libraries (CUDA, NCCL, GPU builds of TensorFlow and PyTorch);
  - higher hardware and maintenance cost.
- Each GPU has its own caches and DRAM (HBM) and attaches over PCIe x16.
- Host cores with L1 and L2 and DRAM feed the GPUs; data crosses PCIe before kernels can use it.
- CPU clusters offer memory capacity and flexibility; GPU clusters offer throughput.

<Infographic src="/img/bits-mlso/s3-gpu-accelerated-node.png" alt="Two GPUs, each with cache, DRAM and PCI-Ex16 link, attached to two host cores with L1, a shared L2 and host DRAM" caption="GPU-accelerated node: each GPU has its own caches and DRAM and attaches over PCIe x16 to a host core; host cores with L1 and L2 and DRAM feed the GPUs." />

:::note Correction
- The first cluster type is the CPU-only cluster, not a TPU-only one.
- The contrast is with GPU-accelerated clusters.
:::

## Comparing cluster types

| Feature | CPU-only clusters | GPU-accelerated clusters |
| --- | --- | --- |
| Compute units | Multi-core CPUs | CPUs plus dedicated GPUs |
| Memory per node or device | High: hundreds of GB to TBs per node | Lower (80 GB HBM3 per H100) but far higher bandwidth |
| Interconnect | Ethernet or InfiniBand between nodes | NVLink inside nodes, InfiniBand between nodes |
| Programming model | Threading, MPI, Spark, Hadoop | CUDA, OpenCL, TensorFlow, PyTorch, NCCL |
| Power consumption | Lower | Higher: up to 700 W per H100 SXM |
| Ideal use cases | Control-heavy tasks, ETL, I/O-bound jobs | Deep learning, simulations, HPC |
| Cost | Lower | Higher: GPUs, cooling, high-speed network |

### Hybrid in practice

- Platforms usually run both.
- CPU partitions handle ETL, feature pipelines and validation.
- GPU partitions handle training and inference.
- GPU nodes still need CPU cores to load and preprocess data.
- Most ML platforms combine both: CPUs feed, GPUs compute.

### Why memory per GPU matters

- Mixed-precision Adam training keeps about 16 bytes per parameter $\Phi$:

$$
M_{\text{train}} \approx 16\,\Phi\ \text{bytes}
$$

- $\Phi$: the number of model parameters.
- In words: the memory for training is about 16 times the parameter count in bytes, before activations.
- Worked example: a 7B model needs $16 \times 7 \times 10^9 = 112$ GB, more than an 80 GB GPU.
- So training needs sharding, offloading or other memory-saving techniques (setup-dependent).

:::note Added for this site
- The 16 bytes are commonly split as 2 (FP16 weights), 2 (FP16 gradients) and 12 (FP32 master weights, momentum and variance).
- The split is recalled from the ZeRO paper and was not re-opened.
- The 16 itself is the deck's figure.
:::

```python
BYTES_PER_PARAM = 16

def training_gb(params):
    return BYTES_PER_PARAM * params / 1e9

for name, p in (("1B", 1e9), ("3B", 3e9), ("7B", 7e9), ("13B", 13e9)):
    need = training_gb(p)
    print(f"{name:4s} needs {need:6.0f} GB  fits in 80 GB: {need <= 80}")

need = training_gb(7e9)
for shards in (2, 4, 8):
    print(f"7B sharded over {shards} GPUs: {need / shards:5.1f} GB each, fits: {need / shards <= 80}")

print("breakdown of 16 bytes: 2 (FP16 weights) + 2 (FP16 gradients) + 12 (FP32 optimizer states)")
print("2 + 2 + 12 =", 2 + 2 + 12)
```

```text
1B   needs     16 GB  fits in 80 GB: True
3B   needs     48 GB  fits in 80 GB: True
7B   needs    112 GB  fits in 80 GB: False
13B  needs    208 GB  fits in 80 GB: False
7B sharded over 2 GPUs:  56.0 GB each, fits: True
7B sharded over 4 GPUs:  28.0 GB each, fits: True
7B sharded over 8 GPUs:  14.0 GB each, fits: True
breakdown of 16 bytes: 2 (FP16 weights) + 2 (FP16 gradients) + 12 (FP32 optimizer states)
2 + 2 + 12 = 16
```

**Reading the output**

- 1B needs 16 GB, 3B needs 48 GB: both fit in 80 GB.
- 7B needs 112 GB and 13B needs 208 GB: neither fits.
- Sharding the 7B model over 2, 4 and 8 GPUs gives 56, 28 and 14 GB each, which fits.
- A wrong value would be a 7B model that fits in 80 GB at 16 bytes per parameter.

**Line by line**

- `BYTES_PER_PARAM * params / 1e9` converts bytes to GB.
- The loop divides the total by the shard count; it ignores activations and communication buffers.

**Failure case**

- Activations, batch size and framework buffers add to the 16 bytes per parameter, so real needs are higher; the model is a lower bound.
- Not tested: offloading to CPU memory or disk.

## Communication between GPUs

### The idea

- Distributed training combines gradients every step.
- Gradients are the values GPUs exchange when they train one model together.
- Bandwidth falls sharply at the node boundary:
  - NVLink gives each H100 900 GB/s, which is 450 GB/s in each direction;
  - an InfiniBand NDR port carries 400 Gb/s, which is 50 GB/s.
- The three pieces of hardware and software:
  - NVLink: a high-speed connection between GPUs inside a node;
  - InfiniBand: a high-speed connection between servers;
  - all-reduce: the GPUs combine their results and share the final result with all GPUs.

:::note Correction
- The term is NVLink, not "NB link".
:::

### The all-reduce time

For ring all-reduce of $M$ bytes over $N$ GPUs, the bandwidth term is

$$
T_{\text{AR}} = \frac{2(N - 1)}{N} \cdot \frac{M}{B}
$$

- $N$: the number of GPUs.
- $M$: the amount of data transferred.
- $B$: the bandwidth, the transfer speed.
- $T_{\text{AR}}$: the all-reduce time.
- In words: each GPU sends and receives almost twice the message size, divided by the link speed.
- A fixed per-GPU overhead model captures only latency; for large models the message size dominates.

### Worked example

1. FP16 gradients of a 7B-parameter model: $M = 7 \times 10^9 \times 2 = 14$ GB (FP16 is a 16-bit floating-point number, 2 bytes).
2. Inside one node, $N = 8$, $B = 450$ GB/s: $T = 2 \times \dfrac{7}{8} \times \dfrac{14}{450} \approx 54$ ms.
3. Eight GPUs on eight nodes, $B = 50$ GB/s: $T = 490$ ms.
4. The ratio: $490/54 \approx 9$ times longer.

### All-reduce time as $N$ grows

- As $N$ grows, $2(N-1)/N$ approaches 2, so $T_{\text{AR}}$ approaches $2M/B$.
- More GPUs do not shorten the all-reduce.
- Hence:
  - tensor parallelism stays inside a node;
  - data parallelism spans nodes;
  - all-reduce overlaps the backward pass.
- Bandwidth drops about 9 times at the node boundary, so heavy communication stays inside the node.

<Infographic src="/img/bits-mlso/s3-allreduce-time-vs-gpus.png" alt="All-reduce time in milliseconds against number of GPUs for intra-node at 450 GB/s and inter-node at 50 GB/s, both flattening, with N = 8 marked at 54 ms and 490 ms" caption="Intra-node (B = 450 GB/s) stays near 54 to 62 ms; inter-node (B = 50 GB/s) rises to about 560 ms. At N = 8 the times are 54 ms and 490 ms." />

```python
def all_reduce_ms(n, m_gb, b_gb_s):
    return 2 * (n - 1) / n * m_gb / b_gb_s * 1e3

params = 7e9
m_gb = params * 2 / 1e9
print("FP16 gradients of a 7B model: M =", m_gb, "GB")

inside = all_reduce_ms(8, m_gb, 450)
across = all_reduce_ms(8, m_gb, 50)
print("8 GPUs in one node, B = 450 GB/s:", round(inside), "ms")
print("8 GPUs on 8 nodes,  B = 50 GB/s:", round(across), "ms")
print("ratio:", round(across / inside, 1), "x")

print("N   intra-node ms  inter-node ms")
for n in (2, 4, 8, 16, 64, 1024):
    print(f"{n:4d}  {all_reduce_ms(n, m_gb, 450):12.1f}  {all_reduce_ms(n, m_gb, 50):13.1f}")
print("limit 2M/B:", round(2 * m_gb / 450 * 1e3, 1), "ms and", round(2 * m_gb / 50 * 1e3, 1), "ms")
print("InfiniBand NDR 400 Gb/s =", 400 / 8, "GB/s; NVLink 900 GB/s total =", 900 / 2, "GB/s each way")
```

```text
FP16 gradients of a 7B model: M = 14.0 GB
8 GPUs in one node, B = 450 GB/s: 54 ms
8 GPUs on 8 nodes,  B = 50 GB/s: 490 ms
ratio: 9.0 x
N   intra-node ms  inter-node ms
   2          31.1          280.0
   4          46.7          420.0
   8          54.4          490.0
  16          58.3          525.0
  64          61.2          551.2
1024          62.2          559.5
limit 2M/B: 62.2 ms and 560.0 ms
InfiniBand NDR 400 Gb/s = 50.0 GB/s; NVLink 900 GB/s total = 450.0 GB/s each way
```

**Reading the output**

- $M = 14.0$ GB; 54 ms inside the node and 490 ms across nodes; ratio 9.0.
- The table: 31.1, 46.7, 54.4, 58.3, 61.2 and 62.2 ms inside the node for $N = 2, 4, 8, 16, 64, 1024$; across nodes 280.0 up to 559.5 ms.
- The limit $2M/B$ is 62.2 ms and 560.0 ms.
- Going from 8 to 1,024 GPUs adds only 8 ms inside the node and 70 ms across nodes.
- A wrong value would be an all-reduce time that keeps falling as $N$ grows.

**Line by line**

- `2 * (n - 1) / n * m_gb / b_gb_s * 1e3` is $T_{\text{AR}}$ in milliseconds.
- `400 / 8` converts gigabits per second to gigabytes per second.

**Failure case**

- The formula is the bandwidth term only; for small messages latency dominates and the time grows with $N$.
- Overlapping the all-reduce with the backward pass can hide part of it; that is not modelled here.

## Resource management

### The idea

- A resource manager decides which job runs where and when.
- It tracks free cores, memory, GPUs and nodes, queues requests, enforces limits and isolates jobs.
- Three common systems:
  - Slurm: a batch scheduler for HPC and GPU clusters; a job requests resources, for example `--gres=gpu:8`;
  - Kubernetes: orchestrates containers; GPUs appear as the resource `nvidia.com/gpu` through a device plugin;
  - YARN: allocates containers to Hadoop and Spark jobs on CPU clusters.

:::note Correction
- The names are Slurm and YARN, not "Slum" and "Yon".
:::

### GPU utilisation

$$
U = \frac{\sum_j g_j\, t_j}{G\, T}
$$

- $U$: GPU utilisation.
- $g_j$: the number of GPUs used by job $j$.
- $t_j$: the time job $j$ uses them.
- $G$: the total number of GPUs.
- $T$: the total time period.
- In words: GPU-hours used divided by GPU-hours available.
- Worked example: 1,100 GPU-hours used on 64 GPUs over 24 hours gives $U = 1100/1536 = 72\%$.
- The idle 28% is paid for but produces nothing.

### Fragmentation: 12 GPUs free, no room

- GPU fragmentation: enough GPUs are free in total, but they are spread over different nodes, so a job cannot get the GPUs it needs together.
- Picture: 4 nodes with 8 GPUs each.
  - In each node 5 GPUs are busy and 3 are free.
  - In total 12 GPUs are free.
  - A new job needs 8 GPUs on one NVLink node, and waits.
- Why: the free GPUs are scattered across nodes instead of available together on one node.
- The remedy: the resource manager must wait until 8 GPUs become free on the same node, or rearrange jobs when that is possible.
- Utilisation depends on where jobs are placed, not only on how many GPUs are free.

### Gang scheduling and backfilling

- Distributed training needs gang scheduling: all its workers must start together.
- Slurm allocates a job's resources as one unit.
- On Kubernetes this needs a gang-capable scheduler such as Volcano or the coscheduling plugin.
- Backfilling runs short jobs in the gaps that waiting for the big job leaves.

:::note Added for this site
- The queue below is a toy: the job names, GPU counts and hours are invented.
- Real backfilling also checks that the short jobs finish before the big job can start.
:::

```python
def utilisation(jobs, gpus, hours):
    return sum(g * t for g, t in jobs) / (gpus * hours)

print("1100 GPU-hours on 64 GPUs over 24 h:", round(1100 / (64 * 24) * 100, 1), "%")
print("same, from job list:", round(utilisation([(8, 50), (32, 10), (64, 5), (4, 15)], 64, 24) * 100, 1), "%")

nodes = {1: 3, 2: 3, 3: 3, 4: 3}

def place(free, need):
    for node, f in free.items():
        if f >= need:
            return node
    return None

print("free GPUs in total:", sum(nodes.values()))
print("largest block on one node:", max(nodes.values()))
print("8-GPU job placed on node:", place(nodes, 8))
print("3-GPU job placed on node:", place(nodes, 3))

def backfill(queue, free_total, deadline_hours):
    return [name for name, g, h in queue if g <= free_total and h <= deadline_hours]

queue = [("short-a", 3, 1), ("short-b", 2, 2), ("long-c", 3, 10), ("big-d", 8, 1)]
print("backfill candidates for 3 free GPUs and a 2 h gap:", backfill(queue, 3, 2))

def gang_start(workers_needed, free_gpus):
    return "start all" if free_gpus >= workers_needed else "wait, start none"

print("gang of 8 with 12 scattered free GPUs, 3 per node:", gang_start(8, max(nodes.values())))
print("gang of 8 with 8 free on one node:", gang_start(8, 8))
```

```text
1100 GPU-hours on 64 GPUs over 24 h: 71.6 %
same, from job list: 71.6 %
free GPUs in total: 12
largest block on one node: 3
8-GPU job placed on node: None
3-GPU job placed on node: 1
backfill candidates for 3 free GPUs and a 2 h gap: ['short-a', 'short-b']
gang of 8 with 12 scattered free GPUs, 3 per node: wait, start none
gang of 8 with 8 free on one node: start all
```

**Reading the output**

- 1,100 GPU-hours on 64 GPUs over 24 hours gives 71.6%, about 72%; the same total from a job list agrees.
- 12 GPUs free in total, but the largest block on any node is 3.
- An 8-GPU job finds no node (`None`); a 3-GPU job fits on node 1.
- Backfill candidates for 3 free GPUs and a 2-hour gap: `short-a` and `short-b`.
- The gang of 8 with scattered GPUs waits and starts none; with 8 free on one node it starts all.
- A wrong value would be an 8-GPU job placed on a node with 3 free.

**Line by line**

- `place(free, need)` is first-fit: it returns the first node with enough free GPUs.
- `gang_start` is all-or-nothing, which is what gang scheduling means.

**Failure case**

- First-fit packing creates fragmentation; a scheduler that packs small jobs together and keeps whole nodes free fragments less.
- Not tested: preemption and migration of running jobs, which are the other ways to defragment.

## Sharing nodes and GPUs

### Inside a CPU node

- Thread pinning (affinity): binding threads to cores keeps their caches warm and avoids migrations.
- NUMA-aware placement: allocate memory on the socket whose cores use it.
- Control groups (cgroups): container runtimes cap each job's cores and memory, so no job starves another.

### Sharing one GPU

- Many inference models need only a fraction of an 80 GB GPU.
- Multi-Instance GPU (MIG) on the A100 and H100 splits one physical GPU into up to 7 isolated instances.
- Each instance gets its own allocated GPU resources, so smaller AI models run independently.
- Worked example: a model using 9 GB alone would leave $1 - 9/80 = 89\%$ of an H100's memory idle; seven 1g.10gb instances serve seven such models.
- Time-slicing and the Multi-Process Service (MPS) share a GPU without hardware isolation.

### One H100 split into 7 MIG instances

- Seven equal slices, each named 1g.10gb.
- Each has a fixed share of the SMs, its own L2 slice and 10 GB of memory.
- This improves isolation and predictability; the shared host CPU, storage and network can still become bottlenecks.
- Fixed profiles: a larger model takes a bigger slice (for example 3g.40gb); sizes are chosen when the GPU is partitioned.

:::note Added for this site
- The profile table in the block below uses 1g.10gb, 2g.20gb, 3g.40gb and 7g.80gb.
- Only 1g.10gb and 3g.40gb appear in the deck.
- The other two names are recalled from NVIDIA's MIG documentation and were not re-opened; check the current list for your GPU.
:::

```python
GPU_GB = 80
slices, slice_gb = 7, 10

print("seven 1g.10gb slices use", slices * slice_gb, "GB of", GPU_GB, "GB")
model_gb = 9
print("one 9 GB model alone leaves", round((1 - model_gb / GPU_GB) * 100, 1), "% of the memory idle")
print("seven such models on seven slices: memory used", slices * model_gb, "GB")

def profile_for(model_gb, profiles=((1, 10), (2, 20), (3, 40), (7, 80))):
    for compute_slices, mem in profiles:
        if model_gb <= mem:
            return f"{compute_slices}g.{mem}gb"
    return None

for need in (9, 18, 35, 70, 90):
    print(f"model of {need} GB -> profile {profile_for(need)}")
```

```text
seven 1g.10gb slices use 70 GB of 80 GB
one 9 GB model alone leaves 88.8 % of the memory idle
seven such models on seven slices: memory used 63 GB
model of 9 GB -> profile 1g.10gb
model of 18 GB -> profile 2g.20gb
model of 35 GB -> profile 3g.40gb
model of 70 GB -> profile 7g.80gb
model of 90 GB -> profile None
```

**Reading the output**

- Seven slices use 70 GB of the 80 GB.
- A 9 GB model alone leaves 88.8% of the memory idle (rounded to 89%); seven such models use 63 GB.
- Profile choices: 9 GB gets 1g.10gb, 18 GB gets 2g.20gb, 35 GB gets 3g.40gb, 70 GB gets 7g.80gb; 90 GB gets none.
- A wrong value would be a profile smaller than the model.

**Line by line**

- `profile_for` returns the smallest profile whose memory holds the model, scanning in increasing order.

**Failure case**

- MIG partitions are fixed once the GPU is partitioned; a workload that changes size needs a repartition, which interrupts running jobs.

### Topology-aware placement

- A scheduler that knows the topology places a job's GPUs in one NVLink domain.
- It also places the job's CPU threads on the socket attached to those GPUs.
- That keeps the all-reduce traffic on the fastest links.
- Isolation and topology-aware placement let many jobs share hardware with predictable performance.

## Matching workloads to hardware

- Is the work branchy, latency-sensitive, or a few distinct tasks?
  - Yes: CPU. Use threads, avoid oversubscription, keep layouts cache-friendly.
- If not: is it the same operation on massive data with high intensity?
  - Yes: GPU. Coalesce accesses, tile in shared memory, keep enough warps resident.
- If not: does it exceed one device's memory or time budget?
  - Yes: cluster. Shard the state; keep heavy communication inside the node.
- If not: is the hardware shared by many jobs or users?
  - Yes: scheduler. Gang-schedule, pack, partition, place by topology.

```mermaid
flowchart TD
  Q1{"Branchy, latency-sensitive<br/>or few distinct tasks?"}
  Q1 -->|"yes"| CPU["CPU: threads, avoid oversubscription,<br/>cache-friendly layout"]
  Q1 -->|"no"| Q2{"Same operation on massive<br/>data, high intensity?"}
  Q2 -->|"yes"| GPU["GPU: coalesce, tile, keep<br/>enough warps resident"]
  Q2 -->|"no"| Q3{"Exceeds one device's memory<br/>or time budget?"}
  Q3 -->|"yes"| CL["Cluster: shard the state,<br/>communication inside the node"]
  Q3 -->|"no"| Q4{"Hardware shared by<br/>many jobs or users?"}
  Q4 -->|"yes"| SCH["Scheduler: gang-schedule, pack,<br/>partition, place by topology"]
```

### One training step on the hardware

| Layer | What it does in one step | Name |
| --- | --- | --- |
| CPU cores | Load and augment batch $k+1$ in worker processes | Multi-core CPU |
| GPU SMs | Forward and backward kernels, executed in warps of 32 threads | SIMT |
| HBM, shared memory | Tiled GEMMs reuse each loaded value from shared memory | Memory hierarchy |
| NVLink, InfiniBand | Gradient all-reduce, inside the node and then across nodes | Cluster network |
| Slurm or Kubernetes | Allocates the node and GPUs; gang scheduling starts all workers together | Resource manager |

- One workload uses every layer at once: match each part to the hardware that suits it.

```python
def choose(branchy, uniform_massive, exceeds_one_device, shared_by_many):
    if branchy:
        return "CPU: threads, avoid oversubscription, cache-friendly layout"
    if uniform_massive:
        return "GPU: coalesce, tile in shared memory, keep enough warps resident"
    if exceeds_one_device:
        return "Cluster: shard the state, keep heavy communication inside the node"
    if shared_by_many:
        return "Scheduler: gang-schedule, pack, partition, place by topology"
    return "Single CPU core is enough"

cases = {
    "web server": (True, False, False, False),
    "dense GEMM": (False, True, False, False),
    "70B training": (False, False, True, False),
    "shared lab queue": (False, False, False, True),
    "small script": (False, False, False, False),
}
for name, flags in cases.items():
    print(f"{name:17s} -> {choose(*flags)}")
```

```text
web server        -> CPU: threads, avoid oversubscription, cache-friendly layout
dense GEMM        -> GPU: coalesce, tile in shared memory, keep enough warps resident
70B training      -> Cluster: shard the state, keep heavy communication inside the node
shared lab queue  -> Scheduler: gang-schedule, pack, partition, place by topology
small script      -> Single CPU core is enough
```

**Reading the output**

- The web server goes to the CPU, dense GEMM to the GPU, 70B training to the cluster, the shared lab queue to the scheduler, and a small script needs only one CPU core.
- The order of the questions matters: a workload that is branchy goes to the CPU even if it is also large.
- A wrong value would be a branchy workload sent to the GPU.

**Line by line**

- The `if` chain is the decision flow in the same order as the questions.

**Failure case**

- Real workloads fall in several branches (a training job is GPU-bound, cluster-sized and scheduler-managed at once); the guide picks the first constraint to address, not the only one.

## Common mistakes

- Mistake: "GPU clusters make CPU nodes unnecessary."
  - Why it feels right: the GPUs do the compute.
  - Do instead: provision CPU cores to load and preprocess data; CPUs feed, GPUs compute.
- Mistake: "Adding GPUs always shortens all-reduce."
  - Why it feels right: more workers share the work.
  - Do instead: remember $T_{\text{AR}} \to 2M/B$; the bandwidth, not the count, sets the time.
- Mistake: "Spread tensor-parallel shards across nodes for balance."
  - Why it feels right: even load.
  - Do instead: keep heavy communication inside the node, where bandwidth is about 9 times higher.
- Mistake: "12 free GPUs means an 8-GPU job can start."
  - Why it feels right: 12 is more than 8.
  - Do instead: check free GPUs per node; 3 per node cannot form an NVLink domain of 8.
- Mistake: "A 7B model fits an 80 GB GPU for training."
  - Why it feels right: the weights are only 14 GB in FP16.
  - Do instead: count 16 bytes per parameter, 112 GB, then shard or offload.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name three resource managers and what each schedules.</summary>

- Slurm: batch jobs on HPC and GPU clusters.
- Kubernetes: containers, with GPUs as `nvidia.com/gpu`.
- YARN: containers for Hadoop and Spark on CPU clusters.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is GPU fragmentation?</summary>

- Enough GPUs are free in total, but they are spread across nodes.
- A job that needs them together on one node cannot start.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> 900 GPU-hours are used on 48 GPUs over 24 hours. What is the utilisation?</summary>

1. Available: $48 \times 24 = 1152$ GPU-hours.
2. $U = 900/1152 = 78\%$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> How much memory does training a 3B-parameter model need at 16 bytes per parameter, and does it fit an 80 GB GPU?</summary>

1. $16 \times 3 \times 10^9 = 48$ GB.
2. It fits, before activations.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Ring all-reduce of $M = 10$ GB over $N = 4$ GPUs at $B = 200$ GB/s. Find $T$.</summary>

1. $2(N-1)/N = 2 \times 3/4 = 1.5$.
2. $M/B = 10/200 = 0.05$ s.
3. $T = 1.5 \times 0.05 = 0.075$ s $= 75$ ms.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Why does the same all-reduce take about 9 times longer across eight nodes than inside one node?</summary>

- Inside a node NVLink gives 450 GB/s each way; across nodes an InfiniBand NDR port gives 50 GB/s.
- The ratio $450/50 = 9$ appears directly in $T_{\text{AR}} = \frac{2(N-1)}{N} M/B$.
- Hence tensor parallelism stays inside a node and data parallelism spans nodes.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Walk through the decision flow for a daily batch job that cleans 2 TB of log files with branching string logic.</summary>

1. Is it branchy and latency-insensitive with different tasks? The string logic is branchy: CPU.
2. Memory: 2 TB far exceeds one GPU's 80 GB, so a CPU-only cluster with large memory per node and Spark or MPI suits it.
3. If the cluster is shared, the scheduler (Slurm or YARN) decides placement; backfilling can fill gaps with this job.

</details>

## Go deeper

- Rajbhandari, Rasley, Ruwase and He, "ZeRO: memory optimizations toward training trillion parameter models", SC20, 2020: the 16 bytes per parameter.
- Patarasuk and Yuan, "Bandwidth optimal all-reduce algorithms for clusters of workstations", Journal of Parallel and Distributed Computing, 2009.
- Yoo, Jette and Grondona, "SLURM: simple Linux utility for resource management", JSSPP, 2003.
- Burns, Grant, Oppenheimer, Brewer and Wilkes, "Borg, Omega, and Kubernetes", ACM Queue, 2016.
- NVIDIA, Multi-Instance GPU User Guide.
- These are the sources cited in the deck; they were not re-opened for these notes.

## Check yourself

- I can list the benefits and limits of CPU-only and GPU-accelerated clusters.
- I can compute the training memory for a model and decide whether to shard.
- I can compute all-reduce time inside and across nodes, and explain the 9 times gap.
- I can compute GPU utilisation and spot fragmentation.
- I can explain gang scheduling, backfilling, affinity, cgroups, MIG and topology-aware placement.
- I can walk the decision guide for a new workload.

## Where to go next

- Next: [Session 4 prerequisites: distributed memory, the alpha-beta model and scaling](/docs/bits/ml-system-optimization/session-4/before-you-start).
- Related: [GPGPUs](/docs/bits/ml-system-optimization/session-3/gpgpus).
