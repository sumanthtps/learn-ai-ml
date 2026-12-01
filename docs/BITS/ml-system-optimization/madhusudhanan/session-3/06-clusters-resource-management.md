---
id: bits-mlsom-s3-clusters
title: "CPU and GPU clusters, communication between GPUs and resource management"
sidebar_label: "6 · Clusters and resource management"
sidebar_position: 6
slug: /bits/mlso-madhusudhanan/session-3/clusters-resource-management
description: "Nodes of CPUs and GPUs, why a 7B model needs about 112 GB to train, NVLink against InfiniBand with a ring all-reduce worked out, GPU utilisation and cost, and the resource manager that places jobs."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Past one machine, performance is set by how fast GPUs can talk to each other and by how well a resource manager keeps every GPU busy.

:::note Source and status
- Class of Prof. Madhusudhanan B, 22 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Slides: the cluster, GPU-communication and resource-management slides of the session deck (`Ses-3.pptx` by Praveenkumar Gopagoni, read from the longer text version of the same deck) and the resource-management slides of the next deck (`Ses-4 1.pptx`).
- Every code block was run with Python 3; every printed number is quoted from that run.
- The recording contains no quiz and no poll; the practice questions were written for these notes.
- Rupee prices of GPU rental and cost remarks are illustrative figures and were not checked.
- Related notes of the other set: [Clusters and resource management](/docs/bits/ml-system-optimization/session-3/clusters-and-resource-management).
:::

:::tip Before you start
- You should know GPU memory and PCIe: see [GPGPUs](/docs/bits/mlso-madhusudhanan/session-3/gpgpus).
- You should know speedup and efficiency: see [Session 1](/docs/bits/mlso-madhusudhanan/session-1/before-you-start).
- Reading time: about 40 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - compute the training memory of a model from its parameter count;
  - compute a ring all-reduce time inside a node and across nodes;
  - compute GPU utilisation from GPU-hours;
  - say what a resource manager decides.
:::

## In 30 seconds

- A cluster is many machines wired together; a GPU node typically holds eight GPUs joined by a very fast link.
- Everyday example: a restaurant chain. Cooks in one kitchen share a counter (NVLink); shipping ingredients between kitchens goes by road (InfiniBand), nine times slower.
- Analogy: the resource manager is a hotel receptionist deciding which guest gets which room; a bad assignment leaves rooms empty while guests wait.
- A GPU left idle still costs rent.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Node | One machine of the cluster | 8 GPUs and some CPUs |
| NVLink | The fast GPU-to-GPU link inside a node | 900 GB/s |
| InfiniBand | A fast network between nodes | 400 Gb/s port, 50 GB/s |
| All-reduce | Every GPU ends up with the sum of all gradients | Done every training step |
| GPU utilisation | Share of GPU time doing useful work | 72% |
| Resource manager | The system that decides which job runs where | Slurm, Kubernetes |
| Thread pool | Workers kept alive and reused | Threads kept warm |
| Horizontal scaling | Adding more machines instead of bigger ones | Overflow to a cloud provider |

## From one machine to a cluster

- A cluster of CPU machines can have several CPU nodes placed in a single rack, or in geographically separate locations.
- The same happens with GPUs.
- Typically eight GPUs are combined and called a node.
  - Each GPU is connected to the others with a high-speed link.
  - NVIDIA's NVLink, which helps in communicating between the products, is where NVIDIA really succeeds.
- A node figure may show two GPUs; a cluster can have hundreds, as in scalable machine learning, where loading data and a model on 256 GPUs is a separate topic.
- You should know how to use the GPU; if you cannot, the battle is lost.

### Two kinds of cluster

| Feature | CPU-only cluster | GPU-accelerated cluster |
| --- | --- | --- |
| Compute units | Multi-core CPUs | CPUs plus GPUs |
| Memory per device | High, hundreds of GB to TBs per node | Lower (80 GB HBM3 per H100) but far higher bandwidth |
| Interconnect | Ethernet or InfiniBand | NVLink inside a node, InfiniBand between nodes |
| Programming | Threads, MPI, Spark, Hadoop | CUDA, TensorFlow, PyTorch, NCCL |
| Power | Lower | Higher (up to 700 W per H100 SXM) |
| Best for | Control-heavy tasks, ETL, I/O-bound jobs | Deep learning, simulations |
| Cost | Lower | Higher: GPUs, cooling, fast network |

- Inside a CPU node, the CPUs share the node's memory (shared-memory MIMD); across nodes they exchange messages, for example with MPI.
- Each GPU in a GPU node has its own caches and HBM, and attaches over PCIe x16 to the host.
- Most platforms combine both: CPUs feed, GPUs compute.
- Choosing the device: knowing when to use the CPU and when the GPU, from the problem statement, is basic; sending the wrong work to the wrong device is a common engineering mistake.

<Infographic src="/img/bits-mlso-m/s3-cpu-only-cluster.png" alt="Five nodes, each with three CPUs and shared memory, connected by an interconnect and to shared disks" caption="CPU-only cluster: each node has several CPUs sharing the node's memory; an interconnect links the nodes, and shared disks sit below. Nodes exchange messages." />

<Infographic src="/img/bits-mlso-m/s3-gpu-accelerated-node.png" alt="Two GPUs, each with cache, DRAM and PCI-Ex16 link, attached to two host cores with L1, a shared L2 and host DRAM" caption="GPU-accelerated node: each GPU has its own caches and DRAM and attaches over PCIe x16 to a host core; host cores with L1 and L2 and DRAM feed the GPUs." />

## Why memory per GPU matters: a 7B model

- Take a 7 billion parameter model in FP16.
  - Loading the model alone needs 14 GB.
  - Do not assume 14 GB is enough to train it: the optimiser states and other things must be stored too.
- Mixed-precision Adam training keeps about 16 bytes per parameter $\Phi$:

$$
M_{\text{train}} \approx 16\,\Phi
$$

- In words: sixteen bytes per parameter, covering weights, gradients and optimiser states.
- Worked example: $16 \times 7 \times 10^9 = 112 \times 10^9$ bytes, 112 GB (stated as about 120 GB with extras).
- That needs at minimum two H100 GPUs, even with a very small batch size.
- Optimisation is a challenge, and communication between the GPUs is the next one.

## Communication between GPUs

- Options: 100 Gb Ethernet, which is very little; NVLink, which gives 900 GB/s; or InfiniBand.
- NVLink is extremely expensive, so servers are often bought NVLink enabled so that the upgrade can be used in the future when there is money.
- Worked example with FP16 gradients (they come from back-propagation):
  - A 7B-parameter model has $M = 14$ GB of FP16 gradients.
  - Ring all-reduce over $N$ GPUs with bandwidth $B$ moves

$$
T = \frac{2\,(N - 1)}{N}\cdot\frac{M}{B}
$$

- In words: each GPU sends and receives almost twice the message size; the factor $(N-1)/N$ approaches 1.
- Inside a node ($N = 8$, $B = 450$ GB/s, NVLink 900 GB/s counted both ways): $T = 2 \times 7/8 \times 14 / 450 = 54$ ms.
- Eight GPUs on eight nodes ($B = 50$ GB/s, one InfiniBand NDR port of 400 Gb/s): $T = 490$ ms.
- What could be done in 54 ms inside one node needs 490 ms across nodes, about 9 times more.

```python
params = 7e9
fp16_bytes = 2
print(f"fp16 weights: {params * fp16_bytes / 1e9:.0f} GB")
bytes_per_param = 16
need = params * bytes_per_param / 1e9
print(f"training state at {bytes_per_param} bytes per parameter: {need:.0f} GB")
gpu_gb = 80
print(f"80 GB GPUs needed at least: {need / gpu_gb:.2f} -> {-(-need // gpu_gb):.0f}")

for gpus in (2, 4, 8):
    print(f"{gpus} GPUs hold {gpus * gpu_gb} GB")

def ring_allreduce_ms(message_gb, gpus, gb_per_s):
    return 2 * (gpus - 1) / gpus * message_gb / gb_per_s * 1000

m = params * fp16_bytes / 1e9
print()
for name, b in (("NVLink 450 GB/s each way", 450), ("InfiniBand 50 GB/s", 50)):
    print(f"{name:26s} N=8: {ring_allreduce_ms(m, 8, b):6.1f} ms")
a = ring_allreduce_ms(m, 8, 450)
b = ring_allreduce_ms(m, 8, 50)
print(f"ratio {b / a:.1f}x")
for n in (2, 8, 64, 1024):
    print(f"N={n:5d} intra {ring_allreduce_ms(m, n, 450):6.1f} ms  inter {ring_allreduce_ms(m, n, 50):6.1f} ms")
```

**Reading the output**

- fp16 weights: 14 GB; training state at 16 bytes per parameter: 112 GB; at least 2 GPUs of 80 GB (1.40 rounds up to 2).
- 2, 4 and 8 GPUs hold 160, 320 and 640 GB.
- All-reduce at $N = 8$: 54.4 ms on NVLink, 490.0 ms on InfiniBand, a ratio of 9.0.
- As $N$ grows the time approaches $2M/B$: $N = 1024$ gives 62.2 ms inside and 559.5 ms across; more GPUs do not shorten it.
- A larger message or a smaller bandwidth would raise both times in the same proportion.

**Line by line**

- `-(-need // gpu_gb)` is a ceiling division for the GPU count.
- `2 * (gpus - 1) / gpus * message_gb / gb_per_s * 1000` converts seconds to milliseconds.

<Infographic src="/img/bits-mlso-m/s3-allreduce-time-vs-gpus.png" alt="All-reduce time in milliseconds against number of GPUs for intra-node at 450 GB/s and inter-node at 50 GB/s, both flattening, with N = 8 marked at 54 ms and 490 ms" caption="Intra-node stays near 54 to 62 ms; inter-node rises to about 560 ms. At N = 8 the times are 54 ms and 490 ms." />

- This becomes a design paradigm: minimum communication between two devices, and between GPUs.
- These are all optimisation problems; they are not taught in this course, but they are what is optimised in practice.
- The deck's reading: the bandwidth drops about 9 times at the node boundary, so tensor parallelism stays inside a node and data parallelism spans nodes; all-reduce overlaps the backward pass.

:::note Correction
- The 100 GB figure for Ethernet is 100 Gb/s (gigabits), which is 12.5 GB/s.
- The all-reduce arithmetic above uses 450 GB/s for NVLink (each direction of its 900 GB/s) and 50 GB/s for one InfiniBand NDR port.
:::

## Packing GPUs in a machine

- Multiple GPUs can be attached to one CPU; generally about four GPUs per CPU, which is called half a node.
- Pack as much as possible, but keep optimising.
- Example of one organisation:
  - boxes with 4 GPUs, giving 320 GB of GPU memory ($4 \times 80$);
  - boxes with 2 GPUs, giving 160 GB, for small language models, taken to production;
  - horizontal scaling: during peak load some of the work is offloaded to AWS, since it depends only on the number of concurrent users, and price is optimised.
- Costs can be large: a demo with many concurrent users once cost about one and a half lakh rupees per day.

## The resource manager

- Like the memory controller that allocates and manages memory, there is a resource manager that decides which system should run which job.
- The decision depends on several factors:
  - the bandwidth between GPUs;
  - whether there is an NVLink;
  - whether there is 100 Gb Ethernet;
  - whether there is InfiniBand.
- For deployment, one may dockerise the application, then scale it with Kubernetes; Kubernetes orchestrates all the components.
- The deck lists what the manager handles: CPU cores, GPU threads, memory, network bandwidth and storage I/O; poor resource management directly reduces scalability and efficiency.
- Five functions: allocation, load balancing, scheduling, memory management and memory optimisation, giving efficient use, maximum utilisation and performance with efficiency.

<Infographic src="/img/bits-mlso-m/s3-resource-management-functions.png" alt="Tree: Resource Management splits into allocation, load balancing, scheduling, memory management and memory optimisation, leading to efficient resource use, maximum utilisation, performance plus efficiency, and optimal system performance" caption="Five functions feed three outcomes, which together give optimal system performance." />

- Systems: Slurm (a batch scheduler for HPC and GPU clusters: a job requests resources, for example eight GPUs), Kubernetes (containers; GPUs appear as a resource through a device plugin), and YARN (containers for Hadoop and Spark jobs on CPU clusters).

### Utilisation and cost

- Every week the ML-operations engineer sends a report of GPU utilisation.
- If utilisation falls below 70%, that is the panic button.
- In an ideal scenario the aim is 90 to 92%.
- So much work goes into making sure the GPU is used effectively.
- Sometimes a GPU is used ineffectively because of partial memory; then the aim is to see how to offload.
- In training with several GPUs, all of them must stay in sync and run together so that utilisation is high.
- Utilisation over a period $T$ on $G$ GPUs, where job $j$ holds $g_j$ GPUs for $t_j$ hours:

$$
U = \frac{\sum_j g_j\, t_j}{G \cdot T}
$$

- In words: GPU-hours used divided by GPU-hours paid for.
- Worked example: 1,100 GPU-hours used on 64 GPUs over 24 hours: $U = 1100/1536 = 72\%$; the idle 28% is paid for and produces nothing.
- Renting 8 H100 (one node) for one month costs 10 to 13 lakh rupees; a typical set is 64 H100, which is 8 nodes, so about 1 crore ($8 \times 12 = 96$ lakh).

```python
used_gpu_hours = 1100
gpus = 64
hours = 24
capacity = gpus * hours
print(f"capacity {capacity} GPU-hours, used {used_gpu_hours}, utilisation {used_gpu_hours / capacity:.0%}")

for target in (0.70, 0.90):
    print(f"at {target:.0%} on {gpus} GPUs: {target * capacity:.0f} GPU-hours of useful work per day")

lakh = 1e5
low, high = 10 * lakh, 13 * lakh
nodes = 8
print()
print(f"one node of 8 H100 for a month: {low / lakh:.0f} to {high / lakh:.0f} lakh rupees")
print(f"64 H100 = {nodes} nodes: {nodes * low / lakh:.0f} to {nodes * high / lakh:.0f} lakh, about {nodes * 12 / 100:.2f} crore at 12 lakh per node")
idle = 1 - 0.72
print(f"idle share at 72% utilisation, paid for: {idle:.0%}, about {idle * nodes * 12:.1f} lakh of {nodes * 12} lakh")

free = [3, 3, 3, 3]
need = 8
print()
print("free GPUs per node:", free, "total", sum(free))
print("job needing 8 GPUs on one NVLink node can start:", any(f >= need for f in free))
```

**Reading the output**

- Capacity 1,536 GPU-hours, used 1,100: 72%.
- At 70% a 64-GPU cluster does 1,075 useful GPU-hours a day; at 90%, 1,382.
- One node costs 10 to 13 lakh a month; 8 nodes cost 80 to 104 lakh, about 0.96 crore at 12 lakh each.
- At 72% utilisation about 27 lakh of 96 lakh buys idle time.
- Fragmentation: four nodes with 3 free GPUs each have 12 free GPUs, yet a job that needs 8 GPUs on one NVLink node cannot start.

**Line by line**

- `capacity = gpus * hours` is the denominator of $U$.
- `any(f >= need for f in free)` asks whether one node alone can host the job.

### From the slides: fragmentation, sharing and gang scheduling

- Utilisation depends on where jobs are placed, not only on how many GPUs are free (the fragmentation case above).
- Distributed training needs gang scheduling: all of its workers must start together; backfilling runs short jobs in the gaps.
- Inside a CPU node: thread pinning keeps caches warm, NUMA-aware placement keeps memory on the right socket, and control groups cap each job's cores and memory.
- Sharing one GPU: Multi-Instance GPU splits an A100 or H100 into up to 7 isolated instances; a model that uses 9 GB would leave 89% of an 80 GB H100 idle, and seven 1g.10gb instances serve seven such models.
- Topology-aware placement keeps a job's GPUs in one NVLink domain.

### Load balancing, scheduling and memory by platform (next deck)

| Function | Multi-core CPU | GPU | CPU or GPU cluster |
| --- | --- | --- | --- |
| Load balancing | Spread threads evenly across cores | Enough even blocks for all SMs | Even data partitions across nodes |
| Scheduling | OS scheduler: fewer idle cores, fewer context switches | Warp schedulers hide memory latency | Job schedulers: fewer idle nodes, less communication delay |
| Memory: minimise | Latency, coherence traffic, false sharing | Global-memory latency | Remote access |
| Memory: maximise | Cache hit rate | Coalescing, cache hit rate | Locality of data to compute |
| Memory: avoid | Memory contention | Bandwidth saturation | Network bandwidth saturation |

- The goals are shared; only the hazards differ by platform.

## Keeping threads warm

- Earlier it was seen that once a thread completes its work it dies.
- One can instead keep threads alive and reuse them: threads kept warm in a pool avoid the cost of creating them again.
- The challenge overall: keep the CPU, the GPU, and the clusters of GPUs and CPUs all loaded so that they are fully and effectively used.

## The workflow to follow

- When to use a multi-core CPU, when to use SIMT, what to do about the memory component, how to place the cluster.
- The deck's decision order:
  1. Branchy, latency-sensitive or a few distinct tasks: use the CPU; use threads, avoid oversubscription, keep layouts cache friendly.
  2. The same operation on massive data with high intensity: use the GPU; coalesce, tile in shared memory, keep enough warps resident.
  3. More than one device's memory or time budget: use a cluster; shard the state and keep heavy communication inside the node.
  4. Hardware shared by many jobs: use a scheduler; gang-schedule, pack, partition and place by topology.
- One training step uses every layer at once: CPU workers load the next batch, GPU SMs run the kernels in warps, HBM and shared memory feed tiled matrix multiplies, NVLink and InfiniBand carry the all-reduce, and Slurm or Kubernetes allocates the nodes.
- The last five slides of the deck only help to understand the architecture; they belong to a scalable machine learning course, and the scope of this course does not reach them.

## From the slides, not yet covered

- The deck of the next meeting (`Ses-4 1.pptx`, 53 slides) runs on from here; this recording ends before it.
  - Distributed memory model, the alpha-beta communication model, strong and weak scaling, efficiency, a cluster performance model.
  - Tensor processing units: the multiply-accumulate unit, systolic array, TPU generations from v1 to the newest, edge TPU.
  - Emerging CPU cores, energy and AI cores, memory architecture and the three buses.
  - Parallel kNN (module M2).
- For these topics, read the notes on the other set while the recording catches up: [Clusters](/docs/bits/ml-system-optimization/session-4/clusters), [TPU](/docs/bits/ml-system-optimization/session-4/tpu), [Emerging cores and memory](/docs/bits/ml-system-optimization/session-4/emerging-cores-memory) and [Parallel kNN](/docs/bits/ml-system-optimization/session-4/parallel-knn).

## Common mistakes

- Mistake: "14 GB is enough to train a 7B model in FP16."
  - Why it feels right: 14 GB is the size of the weights.
  - Instead: gradients and optimiser states bring it to about 112 GB, so at least two 80 GB GPUs.
- Mistake: "All-reduce across nodes costs about the same as inside a node."
  - Why it feels right: it is the same operation.
  - Instead: the bandwidth drops 9 times at the node boundary, so 54 ms becomes 490 ms.
- Mistake: "More free GPUs means a job can start."
  - Why it feels right: free capacity looks sufficient.
  - Instead: 12 free GPUs spread as 3 per node cannot host an 8-GPU job that needs one NVLink node.
- Mistake: "Utilisation of 70% is fine."
  - Why it feels right: most of the capacity is working.
  - Instead: the idle 28% to 30% is paid for; the target is 90 to 92%.

## Practice questions

:::note Added for this site
The recording had no quiz; these questions were written for these notes.
:::

<details>
<summary><strong>Q1 (Easy).</strong> How much memory does it take to train a 3B-parameter model at 16 bytes per parameter?</summary>

- $3 \times 10^9 \times 16 = 48$ GB, which fits on one 80 GB GPU.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is the utilisation of 32 GPUs that did 500 GPU-hours in 24 hours?</summary>

- Capacity: $32 \times 24 = 768$ GPU-hours.
- $500/768 = 65\%$, below the 70% panic level.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Why does adding GPUs not shorten the all-reduce?</summary>

- The time approaches $2M/B$ as $N$ grows.
- At $N = 8$ it is 54.4 ms; at $N = 1024$ it is 62.2 ms.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why keep tensor-parallel work inside a node?</summary>

- It communicates every layer, and NVLink is 9 times faster than the InfiniBand between nodes.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> A cluster of 8 nodes of 8 GPUs shows 1,100 GPU-hours used in 24 hours. What is the utilisation, and what does it cost to rent at 12 lakh per node per month?</summary>

- Capacity $64 \times 24 = 1536$ GPU-hours; utilisation 72%.
- Rent: $8 \times 12 = 96$ lakh a month, of which about 27 lakh is paid for idle time.

</details>

## Go deeper

- NVIDIA H100 architecture white paper, for the NVLink and HBM figures (not re-opened for these notes).
- Rajbhandari et al., ZeRO: memory optimisations toward training trillion parameter models (SC20), source of the 16 bytes per parameter (not re-opened).
- Patarasuk and Yuan, bandwidth-optimal all-reduce algorithms (2009), source of the ring all-reduce formula (not re-opened).
- See also the other set: [Clusters and resource management](/docs/bits/ml-system-optimization/session-3/clusters-and-resource-management).

## Check yourself

- I can compute the training memory of a model from its parameter count.
- I can compute a ring all-reduce time for a given bandwidth.
- I can compute GPU utilisation from GPU-hours.
- I can explain why free GPUs can still leave a job waiting.

## Where to go next

- Next: [Before Session 4](/docs/bits/mlso-madhusudhanan/session-4/before-you-start), the following recording.
- Related: [GPGPUs](/docs/bits/mlso-madhusudhanan/session-3/gpgpus).
