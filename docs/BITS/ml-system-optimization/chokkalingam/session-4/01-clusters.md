---
id: bits-mlso-s4-clusters
title: "Scaling Clusters: Distributed Memory, the Alpha-Beta Model, Strong and Weak Scaling"
sidebar_label: "1 · Scaling clusters"
sidebar_position: 1
slug: /bits/ml-system-optimization/session-4/clusters
description: "How a cluster of nodes with private memory pays for communication, how to price a message with the alpha-beta model, why strong scaling stops paying, how weak scaling differs, and why efficiency falls as nodes are added."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** In a cluster every node has private memory, so every shared value travels as a message that costs a fixed startup plus a per-byte charge, and that communication cost, not arithmetic, decides how far adding nodes pays off.

:::note Source and status
- Class of Prof. S P Chokkalingam.
- Follows class meeting 4 (22 November 2026) and deck 4, slides 4 to 10.
- All five code blocks were run with Python 3.12.4 and numpy 2.5.5 (only the standard library is needed for these blocks).
- The numbers for latency, bandwidth, `2 log2 N` communication and "slowest node has 20 percent more work" are assumed illustration values, not measurements of a real cluster.
- Hockney (1994) and Gustafson (1988) are cited from the deck's own reference list; neither paper was re-opened.
:::

:::tip Before you start
- Speedup, efficiency and Amdahl's law: [Session 1](/docs/bits/ml-system-optimization/session-4/before-you-start) lists where these are taught; this chapter re-states what it needs.
- Reading time: about 35 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - price a message with $T_{comm} = \alpha + \beta m$ and find the message size where latency and bandwidth cost the same;
  - compute strong-scaling time, speedup and efficiency for a given communication model and find the best node count;
  - explain weak scaling and Gustafson's law, and why the cluster model adds an imbalance term.
:::

## What this session covers

- The session has four parts.
  - Part 1, scaling clusters: communication cost, strong scaling and weak scaling.
  - Part 2, tensor processing units: how systolic arrays do matrix work, and eight TPU generations.
  - Part 3, emerging cores and memory: heterogeneous CPUs, NPUs and data movement.
  - Part 4, parallel kNN: a first distributed machine-learning algorithm.
- The core question: how do clusters, accelerators and parallel algorithms scale ML beyond one machine?
- The big idea of the whole session:
  - Scale is limited by communication and data movement, not by arithmetic.
  - Clusters, TPUs and parallel algorithms all win by keeping data close to compute.

## In 30 seconds

- Picture four friends cooking in four separate kitchens. Each has their own fridge.
- If one needs an ingredient from another, someone must phone and carry it over. That trip is the communication cost.
- Two things set the cost of a trip: the time to get going (find keys, open the door) and the time per kilo carried.
- Adding friends shortens the chopping, but the phone calls and trips grow. Past some point the extra friends only add trips.
- Analogy: a cluster is a group of people who can only share by post. Small parcels waste the postage; huge parcels waste time in the post.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Cluster | Interconnected computing nodes | 4 nodes joined by a switch |
| Node | One machine: CPUs, maybe GPUs, its own RAM | Node 1 with 1 CPU, 1 GPU, M1 |
| Distributed memory | Each node's memory is private to it | Node 2 cannot read M1 directly |
| MIMD | Multiple instructions on multiple data | Each node runs its own program on its own data |
| Latency ($\alpha$) | Fixed startup cost per message | 2 microseconds |
| Inverse bandwidth ($\beta$) | Transfer time per byte | 0.02 ns per byte |
| Strong scaling | Fixed problem, more processors | 100 s job on 1, 2, 4 nodes |
| Weak scaling | Problem grows with processors | 1000 samples per node |
| Parallel efficiency | Speedup per node, $S(N)/N$ | 24 percent at 32 nodes |
| Imbalance | Waiting caused by uneven work | One node has 20 percent more |

## The distributed memory model

- **Idea**
  - A cluster is a collection of interconnected computing nodes (a group of computers called nodes joined by a high-speed network).
  - Each node contains:
    - one or more multi-core CPUs;
    - possibly one or more GPUs;
    - its own local memory (RAM).
  - Nodes are connected by a high-speed network, for example InfiniBand or Ethernet.
  - Unlike a shared-memory system, each node's memory is private: one node cannot directly access another node's memory.
- In maths, the memories are different spaces:

$$M_1 \neq M_2 \neq \dots \neq M_N$$

- **In words:** node 1 and node 2 do not see the same addresses; the same address means different data on each.
- To share data, it must be communicated explicitly over the network:

$$\text{Node}_i \xrightarrow{\text{message}} \text{Node}_j$$

- **In words:** sharing means node $i$ sends a message and node $j$ receives it.
- This is the distributed-memory MIMD model of clusters.
  - MIMD means multiple instructions, multiple data: a parallel architecture in which many processes execute different instructions on different data at the same time.
  - Multiple instruction: different processors can run different instructions.
  - Multiple data: each processor works on its own data.
- **Worked example: four computers**
  1. Four computers work together. Each processes its own data.
  2. Computer 1 needs a value held by computer 2.
  3. It cannot read that value directly. The value must be transmitted through the network.
  4. Only through the network can information pass between two nodes.

```mermaid
flowchart TB
  IC["Interconnect<br/>switched fabric"]
  N1["Node 1<br/>CPU + GPU<br/>M1 private"] --- IC
  N2["Node 2<br/>CPU + GPU<br/>M2 private"] --- IC
  N3["Node 3<br/>CPU + GPU<br/>M3 private"] --- IC
  N4["Node 4<br/>CPU + GPU<br/>M4 private"] --- IC
```

- Reading the four-node picture:
  - Node: its CPUs and GPUs compute only on data in their local memory.
  - $M_i$: a private address space; there is no load or store across nodes.
  - Interconnect: a switched fabric; data moves only as messages, and the cost is $\alpha + \beta m$.
- **Takeaway:** in a cluster, memory is private, so every shared value must travel over the network.
- Where the related ideas were taught earlier:
  - Amdahl's law, speedup and efficiency: Session 1.
  - Load balance, makespan and data-level parallelism: Session 2.
  - Memory hierarchy, roofline, clusters and resource managers: Session 3.

## The alpha-beta communication model

- **Idea**
  - The slide on this model explains the time needed to transfer data between two nodes.
  - Total execution time has two parts:

$$T_{total} = T_{computation} + T_{communication}$$

  - **In words:** a job's time is the time spent calculating plus the time spent exchanging data.
- The alpha-beta model (Hockney, 1994) prices one message of $m$ bytes:

$$T_{comm} = \alpha + \beta m$$

- **In words:** every message pays a fixed startup, then a charge for each byte.
- Symbols:
  - $\alpha$: latency, the fixed startup cost paid per message (the time needed to initiate a message).
  - $\beta$: transfer time per byte, equal to $1 / \text{bandwidth}$.
  - $m$: message size in bytes.
- Latency, as met in Session 1: the time taken to complete one instruction. Here it is the fixed time to start a message.
- Small messages are mainly affected by latency. Large messages are affected by bandwidth.
  - Sending a small message may take about as long to start as sending a larger one.
  - Once transmission begins, larger messages take longer to transfer.
- The two terms are equal at the crossover size:

$$m^{*} = \frac{\alpha}{\beta}$$

- **In words:** below $m^*$ the startup dominates; above it the bytes dominate.
- **Worked example** (assumed InfiniBand-class figures)
  1. $\alpha = 2\ \mu s$ and bandwidth $50$ GB/s, so $\beta = 1/50\text{e}9 = 0.02$ ns per byte.
  2. $m = 1$ KB: $2\ \mu s + 0.02\ \mu s = 2.02\ \mu s$. Latency-bound.
  3. $m = 100$ MB: $2\ \mu s + 2000\ \mu s \approx 2.0$ ms. Bandwidth-bound.
  4. $m^* = \alpha/\beta = 2\text{e-}6 / 0.02\text{e-}9 = 100{,}000$ bytes, that is 100 KB.

<Infographic src="/img/bits-mlso/s4-cluster-message-time-vs-size.png" alt="Log-log plot of message time against message size: a flat latency floor at 2 microseconds that bends into a straight rising line past m star equal to 100 KB" caption="Dark line is the total alpha + beta m, the dashed line is latency alpha = 2 microseconds, the dotted line is the bandwidth term beta m. The red vertical line marks m* = 100 KB." />

- Reading the chart:
  - Left of $m^*$ the flat latency floor dominates: send fewer, larger messages (for example, bucket gradients).
  - Right of $m^*$ time grows linearly with $m$: only more bandwidth or less data helps.
  - If $T_{comm}$ dominates $T_{total}$, adding nodes stops paying off.
- **Takeaway:** small messages pay latency; large messages pay bandwidth.

## Code you can run: pricing messages

- We compute $\beta$, $m^*$ and the time of three message sizes, then compare one big message with many small ones.

```python
alpha = 2e-6
bandwidth = 50e9
beta = 1 / bandwidth
m_star = alpha / beta
print("beta (ns per byte):", beta * 1e9)
print("m* (bytes):", m_star)
for label, m in [("1 KB", 1_000), ("100 KB", 100_000), ("100 MB", 100_000_000)]:
    latency_part = alpha
    bandwidth_part = beta * m
    total = latency_part + bandwidth_part
    kind = "latency-bound" if latency_part > bandwidth_part else "bandwidth-bound"
    if latency_part == bandwidth_part:
        kind = "equal"
    print(label, "total us:", round(total * 1e6, 3), "alpha us:", latency_part * 1e6, "beta*m us:", round(bandwidth_part * 1e6, 3), kind)

one_big = alpha + beta * 100_000_000
many_small = 1000 * (alpha + beta * 100_000)
print("one 100 MB message (ms):", round(one_big * 1e3, 3))
print("1000 messages of 100 KB (ms):", round(many_small * 1e3, 3))
print("1000 messages of 1 KB (ms):", round(1000 * (alpha + beta * 1_000) * 1e3, 3))
```

**Reading the output**

- `beta` prints 0.02 ns per byte and `m*` prints 100000 bytes, the same 100 KB as the worked example.
- 1 KB costs 2.02 microseconds, almost all of it $\alpha$: latency-bound.
- 100 MB costs 2002 microseconds, almost all of it $\beta m$: bandwidth-bound.
- At 100 KB both parts are 2.0 microseconds, so the total is 4.0.
- One 100 MB message takes 2.002 ms; sending the same bytes as 1000 messages of 100 KB takes 4.0 ms in this model if each message is charged $\alpha$ separately, double the cost, and the saving is exactly why gradients are bucketed.
- Failure case: 1000 messages of 1 KB carry only 1 MB in total yet cost 2.02 ms, as much as the single 100 MB message. Startup is paid per message, not per byte.

**Line by line**

- `m_star = alpha / beta` is the crossover formula, with no unit conversion because both are in seconds.
- `kind` is decided by comparing the two parts of the same message, which is the definition of latency-bound.
- `many_small` multiplies the whole per-message cost by 1000: the model has no sharing of startup between messages.

## Strong scaling

- **Idea**
  - Strong scaling keeps the problem size fixed while increasing the number of processors $N$.
  - The goal is to finish the same task faster with more processors.
  - Ideally, doubling the processors halves the execution time.
- Ideal case:

$$T(N) = \frac{T(1)}{N}, \qquad S(N) = N$$

- **In words:** ideal time is the one-node time divided by the node count, so speedup equals the node count.
- Example of the ideal: a task takes 100 seconds on one processor.
  - On two processors it should take 50 seconds.
  - On four it should take 25 seconds.
- Reality: communication overhead prevents perfect linear scaling.

$$T(N) = \frac{T(1)}{N} + T_{comm}(N)$$

- **In words:** the compute share shrinks as $1/N$ but the communication term is added on top, and it grows.
- Beyond a certain number of nodes, adding more processors may not improve performance.
- **Worked example** (assumed tree-shaped exchange: $T(1)=100$ s, $T_{comm}(N)=2\log_2 N$ s)
  1. $N = 8$: $100/8 + 2 \times 3 = 12.5 + 6 = 18.5$ s, so $S = 100/18.5 = 5.4$.
  2. $N = 32$: $100/32 + 2 \times 5 = 3.1 + 10 = 13.1$ s, so $S = 7.6$.
  3. $N = 64$: $1.6 + 12 = 13.6$ s. The time rises again.
  4. The minimum is near $N = 100 \ln 2 / 2 \approx 35$ nodes.

<Infographic src="/img/bits-mlso/s4-cluster-strong-scaling-time.png" alt="Time against nodes for a fixed problem: the ideal curve T(1)/N keeps falling, the curve with communication bottoms out at 35 nodes near 13.1 seconds and then rises" caption="Dashed: ideal T(1)/N. Solid: the illustrative model with communication. The red point is the optimum at N = 35, 13.1 s." />

- Reading the chart:
  - Dashed: ideal $T(1)/N$. Solid: the illustrative model; real $T_{comm}$ depends on topology, contention and message size.
  - Red point: the optimum, about 35 nodes; beyond it, more nodes make the job slower.
  - The compute share keeps shrinking while $T_{comm}$ keeps growing, which is the overhead behaviour of Amdahl's law.
- **Takeaway:** with a fixed problem, communication sets a best node count; beyond it, more nodes slow the job.

## Code you can run: strong scaling and its best node count

- We tabulate $T(N)$, $S(N)$ and $E(N)$, then search for the best $N$.

```python
import math

T1 = 100.0
print("N   T(N)   S(N)  E(N)  ideal")
best = None
for N in [1, 2, 4, 8, 16, 32, 35, 64]:
    comm = 2 * math.log2(N)
    T = T1 / N + comm
    S = T1 / T
    E = S / N
    print(f"{N:<3} {T:6.2f} {S:5.2f} {E*100:5.1f}% {T1/N:6.2f}")

times = {N: T1 / N + 2 * math.log2(N) for N in range(1, 257)}
best = min(times, key=times.get)
print("best N:", best, "time:", round(times[best], 2))
print("N=34:", round(times[34], 3), "N=35:", round(times[35], 3), "N=36:", round(times[36], 3))
print("analytic optimum 100*ln2/2:", round(T1 * math.log(2) / 2, 2))

for N in [8, 32]:
    r = N * 2 * math.log2(N) / T1
    print("N", N, "N*Tcomm/T1:", round(r, 3), "E = 1/(1+r):", round(1 / (1 + r) * 100, 1), "%")
```

**Reading the output**

- $N = 8$ gives 18.50 s and $S = 5.41$, as in the hand calculation; $N = 32$ gives 13.12 s and $S = 7.62$.
- At $N = 64$ the time is 13.56 s, above the 13.12 s at 32: more nodes now make the job slower.
- The search over 1 to 256 nodes returns $N = 35$ with 13.12 s. Nodes 34, 35 and 36 differ in the third decimal: the minimum is flat, so 32 nodes is almost as fast as 35.
- The analytic optimum $100 \ln 2 / 2$ prints 34.66, which rounds to 35.
- Efficiency at 8 nodes is 67.6 percent and at 32 nodes 23.8 percent: the last column of the next section.
- The last two lines show $E = 1/(1 + N T_{comm}/T(1))$ agrees with the table.

**Line by line**

- `times` is a dict from node count to time, so `min(times, key=times.get)` returns the node count, not the time.
- `T1 * math.log(2) / 2` comes from setting the derivative of $T_1/N + 2\log_2 N$ to zero.

import MlsoStrongScalingLab from '@site/src/components/viz/MlsoStrongScalingLab';

## Watch strong scaling happen

<MlsoStrongScalingLab />

**What each control does**

- **Play, Step, Reset:** add one node per tick, from 1 to 64.
- **nodes N:** jump to a node count.
- **single-node time:** the time on one node (100 s by default).
- **comm cost c:** seconds of communication per doubling of nodes (2 by default).

**Try it yourself**

1. Set N to 8. The time is 12.5 + 6 = 18.5 s, a speedup of 5.4.
2. Set N to 32, then 64. The time is 13.12 s at 32 and rises to 13.56 s at 64.
   - The dashed ideal line keeps falling, but the real curve turns up.
3. Raise c to 4 s and press Play.
   - The best node count falls to about 17, because the optimum is T(1) ln 2 / c = 100 × 0.693 / 4 = 17.3.

## Weak scaling

- **Idea**
  - Weak scaling increases both the number of processors and the problem size proportionally.
  - Each processor keeps handling about the same amount of work.
  - Ideally, execution time stays constant as the system grows.
- Ideal weak scaling, when the problem size per processor remains constant:

$$T(N) \approx T(1)$$

- **In words:** if each node always does the same amount, the finish time does not change as nodes are added.
- Real weak scaling still pays for communication, which may grow with $N$ and degrade performance:

$$T(N) = T_{comp} + T_{comm}(N)$$

- **In words:** the compute part stays flat, the communication part creeps up.
- Weak scaling matters for large machine-learning workloads, where the model or batch size grows with the hardware.
- **Worked example**
  1. One processor handles 1000 data samples.
  2. Four processors handle 4000 samples, 1000 per processor.
  3. This is weak scaling: more samples, more processors, same work each.
  4. With $T(1) = 100$ s and $T_{comm} = 2\log_2 N$: at $N = 64$ the time is $100 + 12 = 112$ s.
  5. Weak-scaling efficiency is $100/112 = 89$ percent.

<Infographic src="/img/bits-mlso/s4-cluster-weak-scaling-time.png" alt="Time against nodes when work per node is fixed: the ideal line is flat at 100 seconds, the curve with communication climbs slowly to 112 seconds at 64 nodes" caption="Dashed: ideal T(N) = T(1) = 100 s. Solid: 100 + 2 log2 N s with assumed communication. At N = 64 the time is 112 s." />

- Growing the batch or the model with the machine is why large training jobs scale better than fixed problems.
- Gustafson's law (1988) gives the scaled speedup for serial fraction $1 - P$:

$$S_{scaled}(N) = (1 - P) + P\,N$$

- **In words:** if the parallel part grows with the machine, the speedup grows almost linearly instead of hitting a ceiling.
- **Worked example:** $P = 0.95$, $N = 64$: $S = 0.05 + 60.8 = 60.9$.
  - Against the Amdahl limit for a fixed problem: $1/0.05 = 20$.
- **Takeaway:** weak scaling grows the problem with the machine; communication growth is what it must hide.

## Code you can run: weak scaling, Gustafson and the cluster model

- We compute weak-scaling efficiency, compare Gustafson with Amdahl, and evaluate the 16-node cluster model of the later section.

```python
import math

T1 = 100.0
for N in [1, 8, 64, 256]:
    T = T1 + 2 * math.log2(N)
    print("N", N, "T(N):", round(T, 2), "weak efficiency:", round(T1 / T * 100, 1), "%")

P = 0.95
N = 64
gustafson = (1 - P) + P * N
amdahl_limit = 1 / (1 - P)
amdahl_at_64 = 1 / ((1 - P) + P / N)
print("Gustafson scaled speedup:", round(gustafson, 2))
print("Amdahl limit:", round(amdahl_limit, 1))
print("Amdahl speedup at N=64:", round(amdahl_at_64, 2))

per_node = 1000
for nodes in [1, 4]:
    print(nodes, "node(s) x", per_node, "samples =", nodes * per_node, "samples in total")

T_compute = 100.0
N = 16
per = T_compute / N
T_comm = 3.0
T_imb = 0.2 * per
T_total = per + T_comm + T_imb
S = T_compute / T_total
E = S / N
print("per node:", per, "imbalance:", T_imb, "total:", T_total)
print("speedup:", round(S, 2), "efficiency:", round(E * 100, 1), "%")
print("useful share:", round(per / T_total * 100, 1), "%")
```

**Reading the output**

- Time at $N = 64$ is 112.0 s and efficiency 89.3 percent. At 256 nodes it is 116 s, 86.2 percent: it declines slowly, because $\log_2 N$ grows slowly.
- Gustafson prints 60.85 (the deck rounds to 60.9); the Amdahl limit prints 20.0.
- Failure case for comparison: Amdahl's law at $N = 64$ gives only 15.42 for the same $P = 0.95$. A fixed problem cannot use 64 nodes well; a grown problem can.
- The 1 node, 4 nodes lines are the 1000 and 4000 sample example.
- The last block is the 16-node example worked below: total 10.5 s, speedup 9.52, efficiency 59.5 percent.

**Line by line**

- `per = T_compute / N` is the even share, the first term of the cluster time equation.
- `T_imb = 0.2 * per` charges the slowest node's extra 20 percent as waiting for everyone else.

## Why efficiency falls with scale

- **Idea**
  - Parallel efficiency measures how effectively processors are used. Cluster efficiency is speedup per node:

$$E(N) = \frac{S(N)}{N}$$

  - **In words:** the fraction of the ideal $N$-fold speedup you actually get.
  - $S(N)$ is the speedup on $N$ nodes and $N$ the number of processors or nodes.
- As $N$ increases:
  - Communication increases: more messages, longer chains.
  - Synchronisation increases: more nodes wait for the slowest. Synchronisation means processors must wait for one another to complete certain tasks.
  - Network contention increases: more traffic shares the links.
- If processors spend more time waiting than computing, efficiency falls. So $E(N)$ decreases as $N$ increases.
- With the strong-scaling model:

$$E(N) = \frac{1}{1 + N\,T_{comm}(N)/T(1)}$$

- **In words:** the ratio $N\,T_{comm}/T(1)$ grows with $N$, so the efficiency must fall.
- **Worked example** (same model: $T(1)=100$ s, $T_{comm} = 2\log_2 N$)
  1. $N = 8$: ratio $= 8 \times 6 / 100 = 0.48$, so $E = 1/1.48 = 68$ percent.
  2. $N = 32$: ratio $= 32 \times 10/100 = 3.2$, so $E = 1/4.2 = 24$ percent.
  3. At 32 nodes the speedup is 7.6, yet the efficiency is only about 24 percent.

<Infographic src="/img/bits-mlso/s4-cluster-efficiency-falls.png" alt="Efficiency in percent against nodes: 100 percent at one node, 68 percent at 8 nodes, 24 percent at 32 nodes, then a slow tail toward zero" caption="Same strong-scaling model as before. Efficiency is 68 percent at 8 nodes and 24 percent at 32 nodes." />

- Reading the chart: most node-time is spent communicating or waiting.
- **Takeaway:** speedup alone does not tell whether the system is efficient. Report efficiency next to speedup: $S = 7.6$ sounds good until you see it took 32 nodes.
- Efficiency falls because overheads grow with $N$ while each node's share of work shrinks.

## A cluster performance model

- **Idea**
  - For distributed GPU and CPU clusters, overall performance can be modelled as a function of four things:

$$\text{Performance} = f(\text{compute},\ \text{memory},\ \text{communication},\ \text{load balance})$$

  - **In words:** these four are the key determinants of scalability and efficiency.
- Total compute power across all nodes:

$$C_{total} = N_{nodes} \times (\text{CPU}_{cores} + \text{GPU}_{cores})$$

- **In words:** add up the cores of every node; higher capacity raises raw throughput.
  - $\text{CPU}_{cores}$ and $\text{GPU}_{cores}$ are the compute power per node.
- Total execution time includes computation time, communication time and imbalance time:

$$T_{total} = \frac{T_{compute}}{N} + T_{comm} + T_{imbalance}$$

- **In words:** the even share of compute, plus data exchange, plus waiting for the slowest node.
- The three terms:
  - Computation time: the time spent performing actual calculations.
  - Communication time: the time spent exchanging data.
  - Imbalance time: occurs when some processors have more work than others; the slowest processor decides when the job finishes (the makespan effect of Session 2).
- **Worked example: 16 nodes**
  1. $T_{compute} = 100$ s, so each node gets $100/16 = 6.25$ s.
  2. $T_{comm} = 3$ s (assumed).
  3. One node has 20 percent more work: $T_{imbalance} = 0.2 \times 6.25 = 1.25$ s. The others wait for it.
  4. $T_{total} = 6.25 + 3 + 1.25 = 10.5$ s.
  5. $S = 100/10.5 = 9.5$ and $E = 9.5/16 = 60$ percent.

```mermaid
flowchart LR
  A["compute<br/>6.25 s"] --> B["communication<br/>3 s"] --> C["imbalance<br/>1.25 s"] --> D["total 10.5 s"]
```

- Only 60 percent of the time is useful compute; the rest is communication and waiting.
- Performance improves when:
  - compute capacity rises;
  - memory latency falls;
  - communication cost falls;
  - the workload is evenly distributed.
- **Takeaway:** at scale, cluster performance is limited by communication and imbalance, not computation.

## Common mistakes

- Mistake: reading a large speedup as proof of a good run.
  - Why it feels right: 7.6 times faster sounds excellent.
  - Instead: also compute $E = S/N$; here it is 24 percent on 32 nodes.
- Mistake: sending many tiny messages.
  - Why it feels right: each message is cheap.
  - Instead: remember $\alpha$ is paid per message; batch, as in gradient buckets.
- Mistake: assuming more nodes always shorten a fixed job.
  - Why it feels right: the compute share does shrink.
  - Instead: find the best $N$; past it the communication term makes the job slower (13.6 s at 64 against 13.1 s at 32).
- Mistake: comparing weak and strong scaling numbers directly.
  - Why it feels right: both report "speedup".
  - Instead: strong keeps the problem fixed (Amdahl, limit 20); weak grows it (Gustafson, 60.9).

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Why can one node not read another node's memory in a cluster?</summary>

- Each node's memory is private: $M_1 \neq M_2$.
- Data moves only as messages over the interconnect, costing $\alpha + \beta m$.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> With $\alpha = 2\ \mu s$ and bandwidth 50 GB/s, what is $m^*$?</summary>

- $\beta = 0.02$ ns per byte.
- $m^* = \alpha/\beta = 100{,}000$ bytes, that is 100 KB.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A job takes 100 s on one node and has $T_{comm}=2\log_2 N$. What are $T$, $S$, $E$ at $N=32$?</summary>

- $T = 100/32 + 10 = 13.1$ s.
- $S = 100/13.1 = 7.6$.
- $E = 7.6/32 = 24$ percent.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> In the 16-node example, what share of the 10.5 s is useful compute?</summary>

- Compute is 6.25 s of 10.5 s, which is 60 percent (59.5 exactly).
- The rest is 3 s of communication and 1.25 s of imbalance.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Why does weak scaling reach 60.9 where Amdahl allows 20 for the same $P = 0.95$?</summary>

- Amdahl fixes the problem, so the 5 percent serial part caps speedup at $1/0.05 = 20$.
- Gustafson grows the parallel work with $N$, so the serial part is a shrinking share: $0.05 + 0.95 \times 64 = 60.9$.

</details>

## Go deeper

- R. W. Hockney, "The communication challenge for MPP: Intel Paragon and Meiko CS-2", Parallel Computing, vol. 20, no. 3, 1994, pp. 389 to 398 (the alpha-beta model; cited from the deck, not re-opened).
- J. L. Gustafson, "Reevaluating Amdahl's law", Communications of the ACM, vol. 31, no. 5, 1988, pp. 532 to 533 (cited from the deck, not re-opened).

## Check yourself

- I can explain why distributed memory forces explicit messages.
- I can price a message with $\alpha + \beta m$ and find $m^*$.
- I can compute $T$, $S$ and $E$ for a strong-scaling model and say where adding nodes stops helping.
- I can state the difference between strong and weak scaling and use Gustafson's law.
- I can break a cluster run into compute, communication and imbalance.

## Where to go next

- Next: [Tensor Processing Units](/docs/bits/ml-system-optimization/session-4/tpu).
- Related: [Emerging cores, memory and resource management](/docs/bits/ml-system-optimization/session-4/emerging-cores-memory).
