---
id: bits-mlsom-s5-clusters-scaling
title: "Scaling Clusters"
sidebar_label: "1 · Scaling Clusters"
sidebar_position: 1
slug: /bits/mlso-madhusudhanan/session-5/clusters-and-scaling
description: "How a cluster of separate machines shares work, why the alpha-beta model makes communication the main cost, how strong and weak scaling differ, why efficiency falls with more nodes, and how communication and the slowest node set the total time."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';
import MlsomMessageSizeLab from '@site/src/components/viz/MlsomMessageSizeLab';
import MlsoStrongScalingLab from '@site/src/components/viz/MlsoStrongScalingLab';

**In one line.** When a job leaves one machine, the network becomes the bottleneck: every shared value is a message, and communication plus the slowest node decide how much the extra hardware is worth.

:::tip Before you start
- Speedup, efficiency and Amdahl's law: [Speedup, Amdahl's law and efficiency](/docs/bits/mlso-madhusudhanan/session-1/speedup-amdahl-efficiency).
- Clusters and resource managers in outline: [Clusters and resource management](/docs/bits/mlso-madhusudhanan/session-3/clusters-resource-management).
- Reading time: about 40 minutes, plus 5 minutes to run the code. After this chapter you can:
  - price one message with the alpha-beta model and say whether it is latency-bound or bandwidth-bound;
  - compute strong-scaling time, speedup and efficiency, and the best node count;
  - compare Amdahl and Gustafson, and split a cluster's time into compute, communication and imbalance.
:::

:::note Source and status
- Class of Prof. Madhusudhanan B, 6 December 2026. This class taught the deck `MLSO_Session_4.pptx` (the course's fourth deck, taken late), slides 4 to 10.
- Four code blocks were run with Python 3.9.6 (standard library only). Every number in the prose is printed by a block or stated on the slides.
- The latency of 2 µs, the bandwidth of 50 GB/s, the $2\log_2 N$ communication term and the "20 percent slower node" are assumed illustration values from the slides, not measurements.
- Prices of hardware and cloud time are the figures given in class (Indian rupees, late 2026). They were not checked against a price list.
- There was no quiz. Every practice question is written for this site.
:::

## In 30 seconds

- A cluster is several separate computers joined by a network. Each keeps its own memory, so sharing anything means sending a message.
- Everyday example: a team in four offices writing one report. The writing splits well. The phone calls to agree on each section do not.
- Analogy: a message is a lorry. Every trip has a fixed start-up cost (latency), and then the load takes time in proportion to its size (bandwidth).
- More nodes cut the compute share but add communication and waiting, so efficiency falls and there is a best node count.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Node | One computer in a cluster, with its own CPU, maybe GPUs, and its own memory | One server in a rack |
| Interconnect | The network and switch that join the nodes | InfiniBand or Ethernet |
| Latency $\alpha$ | Fixed start-up time paid by every message | 2 µs |
| Bandwidth | Bytes the link carries per second; $\beta = 1/\text{bandwidth}$ is time per byte | 50 GB/s, so $\beta$ = 0.02 ns per byte |
| Strong scaling | Same problem, more processors | 100 s of work on 8 then 32 nodes |
| Weak scaling | Problem grows with the processors | Each node always holds the same data |
| Efficiency $E(N)$ | Speedup divided by the number of nodes | Speedup 5.41 on 8 nodes is 67.6% |
| Makespan | Time until the last worker finishes | The slowest of 16 nodes |

## The big picture

<Infographic
  src="/img/bits-mlso-m/s5-cluster-four-nodes.png"
  alt="Four nodes, each with a CPU, a GPU and its own private memory M1 to M4, joined through one interconnect switch."
  caption="Where to look: 1. each node's memory is private. 2. the only path between nodes is the grey interconnect. 3. the notes under the figure: data moves only as messages costing alpha plus beta m."
/>

## Session Overview

- The central question: how do clusters, accelerators and parallel algorithms scale machine learning beyond one machine?
- Four topics:
  - scaling clusters, where communication cost is the biggest challenge, with strong and weak scaling;
  - tensor processing units (TPUs): how they evolved, and systolic arrays built from multiply-and-accumulate operations;
  - emerging cores and memory: heterogeneous CPUs and the neural processing units (NPUs) found in mobile phones;
  - a brief look at parallel k-nearest neighbours.
- The following class takes support vector machines (SVMs) and stochastic gradient descent. SVMs are also taught in the course on machine learning foundations.
- This class is the fourth session of the course, which was missed. The next week has an extra session, which covers what was due to be covered today as the sixth session.
- Today the focus is one specific hardware architecture. CPUs and GPUs in general were already seen. The TPU will become extremely critical going forward, so it needs to be understood in detail. From there the class looks at the challenges of using and scaling clusters, and at CPUs, NPUs and heterogeneous hardware.

### Assignment

- The assignment is a group assignment. The announcement comes from the course coordinator, Dr Satyavratan, today or this week.
- There are two ways to take it:
  - formulate your own problem, which earns marks for the problem formulation, and the solution is then judged on a genuine attempt rather than on the outcome;
  - receive a problem statement from the lecturer, as is usual.
- Formulating your own problem gives the advantage of exploring, and a good formulation earns additional marks.
- The class was asked which it preferred. Most chose to be given the problem, so the lecturer gives the problem statements. Group formation starts today.

## The Distributed Memory Model

- The first thing to look at in a cluster is the distributed memory model.
- A cluster is a set of individual computers. They can sit in geographically different places, or in the same data centre.
- The computers are independent of each other. This is not one machine with two cores or two processors.
- Picture a server rack holding some computers, and another rack beside it. Connect them, and they become a cluster.
- Each node may have one GPU or more, and the nodes are interconnected.
- Each node has its own local memory, because it is a standalone system. The memory sizes need not be the same on every node.

$$M_1 \neq M_2 \neq \dots \neq M_N$$

- In words: node $i$ has its own memory $M_i$. No node can load or store into another node's memory.

$$\text{Node}_i \xrightarrow{\ \text{message}\ } \text{Node}_j$$

- In words: to share a value, node $i$ must send it to node $j$ as a message over the network.
- Nodes are usually joined by InfiniBand. InfiniBand is expensive, so the other option is Ethernet, and Ethernet really slows the system down.
  - Reducing communication in such heterogeneous systems on Ethernet is the subject of the course on scalable machine learning systems.
  - An Ethernet link of 100 Gbps (gigabits per second) sounds fast, but it is small next to what large training needs: today the target is terabytes.
- A switch or interconnect joins all the nodes.
- The biggest challenge is communication.

## The α–β Communication Model

$$T_{\text{total}} = T_{\text{computation}} + T_{\text{communication}}$$

- In words: the job's time is the time spent computing plus the time spent moving data.

$$T_{\text{comm}} = \alpha + \beta\, m$$

- In words: one message of $m$ bytes costs a fixed latency $\alpha$, paid every time data is sent, plus $\beta$ seconds per byte times the number of bytes.
- $\alpha$ is the latency. It cannot be avoided: every transfer pays it.
- $\beta$ is the transfer time per byte, one divided by the bandwidth.
- $m$ is the total number of bytes to transfer.
- As the message size grows, the time grows too.

### Worked example, step by step

Take $\alpha$ = 2 µs (fixed) and a bandwidth of 50 GB/s, so $\beta = 1/(50 \times 10^9)$ s = 0.02 ns per byte.

1. A 1 KB message: $2 + 0.02 \times 10^{-3} \times 1000 = 2 + 0.02 = 2.02$ µs. Almost all of it is latency.
2. A 100 MB message: $2 + 0.02 \times 10^{-3} \times 10^8 = 2 + 2000 = 2002$ µs, about 2 ms. Almost all of it is transfer.
3. The two terms are equal where $\alpha = \beta m$.

$$m^{*} = \frac{\alpha}{\beta}$$

- In words: the crossover size is the latency divided by the time per byte. Here $m^* = 2 \times 10^{-6} \times 50 \times 10^{9} = 100\,000$ bytes, or 100 KB.

<Infographic
  src="/img/bits-mlso/s4-cluster-message-time-vs-size.png"
  alt="Log-log plot of message time against message size: flat at 2 microseconds for small messages, then rising linearly after the crossover at 100 KB."
  caption="Where to look: 1. the flat floor on the left is the latency alpha. 2. the dotted red line marks m* = 100 KB. 3. to the right, time grows in proportion to size."
/>

- At first the cost is hardly felt. The moment the bandwidth starts choking, the trouble begins.
- So should you send small messages or large ones? Each has pros and cons.
  - Many small messages: the latency $\alpha$ is always present, once per message.
  - Few large messages: the transfer term dominates.
- The best fit is to choose the message size from this curve, at or above the crossover.
- That raises a new design question: what if the data to send is smaller than the sweet spot?
  - Pack several pieces of data together until the message reaches the sweet spot, then send it. Gradient bucketing in distributed training is this idea.
- These are the design paradigms to focus on.

:::note Correction
- In this model the crossover is $m^* = \alpha/\beta$ = 100 KB, not 10 MB. Above 100 KB the time is already bandwidth-bound. A real system's best size also depends on topology and contention, so measure it on your own network.
:::

## Strong Scaling

- There are two kinds of scaling: strong and weak.
- Strong scaling: some task must be done, and it takes time $X$ on 8 processes. Run the same task on 16 processes instead.
- In strong scaling the task does not change. Only the amount of hardware increases.
- Amdahl's law and the communication cost both act on the result.
- With more nodes you reach a sweet spot, here between 20 and 30 nodes, after which there is no big advantage.

$$T(N) = \frac{T(1)}{N}, \qquad S(N) = N \quad \text{(ideal)}$$

- In words: in the ideal case $N$ processing units cut the time by $N$ and the speedup equals $N$.

$$T(N) = \frac{T(1)}{N} + T_{\text{comm}}(N)$$

- In words: in reality each unit's share of the compute shrinks, but a communication overhead is added that grows with $N$.

### Worked example, step by step

Take $T(1)$ = 100 s and $T_{\text{comm}}(N) = 2\log_2 N$ seconds (an assumed tree-shaped exchange).

1. $N = 8$: compute $100/8 = 12.5$ s, communication $2 \times 3 = 6$ s, total $18.5$ s, speedup $100/18.5 = 5.41$.
2. $N = 32$: compute $100/32 = 3.125$ s, communication $2 \times 5 = 10$ s, total $13.125$ s, speedup $7.62$.
3. From 8 to 32 nodes the time falls by only $18.5 - 13.125 = 5.375$ s, about 5 s, for four times the hardware. The gain is not linear.
4. $N = 64$: $1.5625 + 12 = 13.5625$ s. The time has gone up again.

<Infographic
  src="/img/bits-mlso/s4-cluster-strong-scaling-time.png"
  alt="Time against nodes for a fixed problem: the dashed ideal curve keeps falling, the solid curve with communication bottoms out at 13.1 seconds near 35 nodes and then rises."
  caption="Where to look: 1. the dashed line is the ideal T(1)/N. 2. the red point is the optimum, about 35 nodes. 3. right of it, more nodes make the job slower."
/>

- The optimum here is about 35 nodes. It can be taken lower: about 24 nodes still gives a decent result, since the curve is flat near the bottom.
- The ideal curve suggests that 80 nodes would give very good output. Communication and other overheads ensure you do not get it.
- Look at both views, compute and communication, before adding nodes.

## Weak Scaling

- The second scenario is weak scaling.
- In weak scaling you increase the processors and also increase the problem size in proportion.
- Instead of keeping the overall problem fixed, the problem grows with the number of processors. Each processor keeps handling the same local amount of work.

$$T(N) \approx T(1)$$

- In words: ideally the time stays constant, because each node always does the same amount of work.
- In reality there are communication overheads, and they may grow with $N$.
- Why it matters: weak scaling is what you use when training larger models or using larger data sets. You grow both sides together.
- This is where Gustafson's law comes in.

$$S_{\text{scaled}}(N) = (1 - P) + P\,N$$

- In words: the scaled speedup is the serial fraction plus the parallel fraction times the number of processors.
- $P$ here is not a probability. It is the parallel fraction: if 80% of the task can be parallelised, $P = 0.8$.
- As $P$ falls, adding compute does not really help: you hit the Amdahl limit very fast.
- Amdahl's law talks only about speedup for a fixed load. It does not include the other overheads.
- Gustafson's law talks about scaled speedup.
  - Amdahl's law fitted systems of 30 years ago, which were not clusters. Today's systems have high bandwidth and run on clusters.
  - Compare the formulas: Amdahl's is $1 / \big((1 - P) + P/N\big)$; Gustafson's is $(1 - P) + P N$. They look similar but answer different questions.

### Worked example, step by step

Take $P = 0.95$, so the serial fraction is $1 - P = 0.05$.

1. Amdahl's limit for a fixed problem: $1/0.05 = 20$. No number of nodes beats a speedup of 20.
2. Gustafson at $N = 20$: $0.05 + 0.95 \times 20 = 19.05$. There is still scope to grow.
3. Gustafson at $N = 64$: $0.05 + 0.95 \times 64 = 60.85$ (the slide rounds it to 60.9), against Amdahl's $15.42$ for the same 64 nodes.
4. Weak-scaling time with the same communication term: $T(64) = 100 + 2\log_2 64 = 112$ s, an efficiency of $100/112 = 89.3\%$.

<Infographic
  src="/img/bits-mlso/s4-cluster-weak-scaling-time.png"
  alt="Weak-scaling time against nodes: the ideal dashed line stays at 100 seconds while the solid line rises slowly to 112 seconds at 64 nodes."
  caption="Where to look: 1. the dashed line is the ideal constant time. 2. the red point marks 112 s at N = 64. 3. the curve rises because communication grows, not the work per node."
/>

- How much more you can squeeze also depends on the algorithm.
- Gustafson's law does not squeeze more out of the same problem. It says that parallelisation at scale pays when the problem grows with the machine.

### Why does the weak-scaling time rise and then level off?

- The time rises at first because the workload rises with the nodes, and communication with it.
- In the strong-scaling picture the workload was fixed. Here it changes in proportion.
- Amdahl's law is about a fixed load. Gustafson's law is about a load that grows, which is why it matters for large-scale scaling.

## Why Efficiency Falls with Scale

- Speedup alone does not tell you whether you use a cluster economically.
- Say a job runs about seven times faster on 32 nodes. You should also ask how well those 32 nodes are used.
- Amdahl's law gives the best count for a fixed load. When the work grows in proportion, a compromise is needed somewhere, and it comes on efficiency, because clusters are treated as if they were unlimited.

$$E(N) = \frac{S(N)}{N}$$

- In words: efficiency is speedup per node.
- In strong scaling, as the nodes increase:
  - communication increases: more messages and longer chains;
  - synchronisation increases: more nodes wait for each other;
  - slow workers hold everyone back;
  - network contention increases: many workers want the same network.

### Is Amdahl's law still relevant in strong scaling?

- Yes. In strong scaling Amdahl's law still plays a critical role, because the load is fixed.
- In weak scaling the load grows in proportion to the number of nodes. A weak-scaling graph often does not say so, but the phrase "weak scaling" implies it.

### The efficiency formula

- Efficiency depends on communication. Communication grows if you give proportionally more load, and even with a fixed load synchronisation is a big pain point.
- Ring architectures and network contention were seen earlier, in the hardware session.

$$E(N) = \frac{1}{1 + N\,T_{\text{comm}}(N)/T(1)}$$

- In words: efficiency falls as the total node-time spent on communication, $N\,T_{\text{comm}}$, grows next to the useful work $T(1)$.

### Worked example, step by step

1. $N = 8$: $N\,T_{\text{comm}} = 8 \times 6 = 48$; $E = 1/(1 + 48/100) = 1/1.48 = 67.6\%$, about 68%.
2. $N = 32$: $32 \times 10 = 320$; $E = 1/(1 + 3.2) = 23.8\%$, about 24%.
3. The speedup at 32 nodes is still 7.62. On its own, "7.6 times faster" sounds good until you see it took 32 nodes.

<Infographic
  src="/img/bits-mlso/s4-cluster-efficiency-falls.png"
  alt="Efficiency against nodes falling steeply: 68 percent at 8 nodes and 24 percent at 32 nodes."
  caption="Where to look: 1. the point at N = 8 shows 68%. 2. the point at N = 32 shows 24%. 3. the curve keeps falling, so report efficiency next to speedup."
/>

:::note Correction
- At 32 nodes the speedup is 7.6 times, not 7%. The efficiency at 32 nodes is about 24%.
:::

- Efficiency falls at 32 nodes because most workers spend their time communicating with each other.
- This matters when fine-tuning or post-training large language models: the job may not be running efficiently, and you need better algorithms.
- A decision is needed:
  - stay at 8 nodes and squeeze the most compute from every GPU; or
  - use more nodes and accept lower efficiency, which has its own advantages.

### The practical side: efficiency, cooling and the budget

- Lower utilisation makes cooling easier. At 68% efficiency the cooling worry is smaller, even though the total compute is the same.
- With workstations, memory at 70% is not a concern.
- High-end GPUs such as the H100 are also used in workstations, on the office floor rather than in a server room.
  - The floor may be set to 24 to 26 °C, where 20 °C is preferred for the machines.
  - GPU temperatures can reach 90 °C, and a workstation gets very hot.
- How is cooling measured? With GPU monitoring tools that read the temperature sensors. The efficiency model above does not measure heat; it only shows why low efficiency can be acceptable.
- If the air conditioning fails during an overnight run, someone has to be there.
  - A frugal standard procedure for a server room whose air conditioning fails: the MLOps team places table fans near the GPUs, then calls the people running jobs, even at 2:30 or 3:30 in the morning, to ask whether a process can be killed to cut the GPU load.
- Efficiency falls in clusters, mainly because of communication.
- With a fixed budget, say one crore rupees, most of it goes on GPUs.
  - Scarce GPUs such as the H200 sell out, so when a vendor has stock the decision is quick.
  - The usual compromise is RAM. Do not compromise on the CPU and the motherboard. Fast GPU links such as NVLink are often left to buy later.
- Many small systems interconnected work well for teams that use small language models.
- Cloud GPU time is expensive. Two client demos, each on rented systems for two days, cost about INR 1,40,000 and INR 1,90,000: about 3.3 lakh rupees for four days of compute.
- If you plan to buy GPUs, do not buy them in a laptop. Buy a workstation: it is cheaper for the compute it gives.
  - The model name can look the same (a gaming laptop and a workstation can both say 5090), but the workstation part is much more powerful. Read the specifications.
  - A gaming laptop of about 3.5 kg is painful to carry. Run hard at 90 to 95% load, the heat can damage the screen (lines appear) and you end up on an external monitor. In a hot city without air conditioning this gets worse.
  - A workstation also lets you build proofs of concept inside an organisation before it gives you GPUs.
  - A gaming-class GPU is sufficient; the professional cards are very expensive. A workstation with an RTX A6000 cost about 18 lakh rupees. The current card in that line is the RTX PRO 6000 Blackwell.
  - Workstation GPUs have their own temperature sensors, so the tools can watch cooling.
- A Mac Mini or a MacBook Pro also works. A MacBook Pro holds up better under load than a MacBook Air. An M2 Max is good; an M4 MacBook Pro costs about 4 lakh rupees, expensive but worth it. It runs macOS; Windows or Ubuntu give more options, and a virtual machine gives Linux on a Mac.
- Treat it as a one-time investment and think long-term. Whatever you buy, the size of model it can hold will be the limit you keep running into.
  - A MacBook Pro can run models up to about 26 billion parameters for a single user.

:::warning Not verified
- The prices above (cloud bills, workstation and laptop costs) are the figures given in class. They were not checked and they change quickly.
:::

## A Cluster Performance Model

$$\text{Performance} = f(\text{compute},\ \text{memory},\ \text{communication},\ \text{load balance})$$

- In words: four things decide how well a cluster performs.

$$C_{\text{total}} = N_{\text{nodes}} \times (\text{CPU}_{\text{cores}} + \text{GPU}_{\text{cores}})$$

- In words: total compute is the number of nodes times the compute per node, and a node can have several CPU cores (with their threads) plus GPU cores.
- CPU compute is useful too, not only GPU compute.
- Owning a workstation teaches frugal engineering (not "jugaad"): when you face a limit, you work out how to run the job on the hardware you have.
- The total time is also called the makespan: the time taken by the last worker to finish.
  - Cores C1, C2 and C3 may each take a different time. The time until the slowest finishes is the makespan.

$$T_{\text{total}} = \frac{T_{\text{compute}}}{N} + T_{\text{comm}} + T_{\text{imbalance}}$$

- In words: total time is the shared compute, plus communication, plus the extra time the slowest node needs.
- $T_{\text{imbalance}}$ is the delay from uneven work distribution.

### Worked example, step by step

Take 16 nodes, $T_{\text{compute}}$ = 100 s, $T_{\text{comm}}$ = 3 s (assumed), and a slowest node with 20% more work.

1. Compute per node: $100/16 = 6.25$ s.
2. Imbalance: $0.2 \times 6.25 = 1.25$ s.
3. Total: $6.25 + 3 + 1.25 = 10.5$ s.
4. Speedup $100/10.5 = 9.52$; efficiency $9.52/16 = 60\%$. Only 60% of the time is useful compute.

<Infographic
  src="/img/bits-mlso-m/s5-cluster-where-time-goes.png"
  alt="A bar split into compute 6.25 s, communication 3 s and imbalance 1.25 s, totalling 10.5 s."
  caption="Where to look: 1. the blue compute share is 6.25 s. 2. communication adds 3 s. 3. imbalance adds 1.25 s, so only 60% of the time is useful compute."
/>

- At scale, cluster performance is limited by communication and imbalance, not by computation.
- How do you solve it? This is where engineering skill comes in.
  - Reduce the slowest node's load until it matches the others. The objective is to reduce the makespan.
  - If communication is the problem (Ethernet and no NVLink), minimise the communication between nodes.
  - Use the CPU too. A very small model acting as a router can run on the CPU, which saves GPU time for the heavier compute.
- Study the imbalance. Dashboards such as Grafana show where each node spends its time.

:::note Correction
- To bring a node with 20% extra work back to the average share, cut its work by $0.2/1.2 \approx 16.7\%$, not 25%. Cutting it by 25% makes it the fastest node instead.
:::

- Performance improves when compute capacity rises, memory latency falls, communication cost falls and the workload is evenly spread.

## Code you can run

The first block prices messages of four sizes with the alpha-beta model, so you can see the switch from latency-bound to bandwidth-bound.

```python
alpha = 2e-6
bandwidth = 50e9
beta = 1 / bandwidth
for m in [1e3, 1e5, 1e7, 1e8]:
    t = alpha + beta * m
    print(f"m = {m:>11,.0f} B  latency {alpha*1e6:6.2f} us  transfer {beta*m*1e6:9.2f} us  total {t*1e6:9.2f} us")
print(f"crossover m* = alpha / beta = {alpha / beta:,.0f} bytes")
```

Output:

```text
m =       1,000 B  latency   2.00 us  transfer      0.02 us  total      2.02 us
m =     100,000 B  latency   2.00 us  transfer      2.00 us  total      4.00 us
m =  10,000,000 B  latency   2.00 us  transfer    200.00 us  total    202.00 us
m = 100,000,000 B  latency   2.00 us  transfer   2000.00 us  total   2002.00 us
crossover m* = alpha / beta = 100,000 bytes
```

**Reading the output.**

- 1 KB costs 2.02 µs, all but 0.02 µs of it latency: sending a thousand such messages wastes 2 ms on start-up alone.
- At 100 KB the two terms are equal (2 µs each): this is $m^*$.
- 100 MB costs 2002 µs, and the latency is now irrelevant.
- A wrong crossover (for example 10 MB) would show the transfer term still below 2 µs at 1 MB, which it is not: 1 MB already costs 20 µs of transfer.

**Line by line.**

- `beta = 1 / bandwidth` turns bandwidth into seconds per byte.
- `alpha / beta` is where the fixed cost equals the transfer cost.

The second block runs the strong-scaling model for several node counts and searches for the best whole number of nodes.

```python
import math

t1 = 100.0
def t_strong(n):
    return t1 / n + 2 * math.log2(n)

print(f"{'N':>4} {'compute':>8} {'comm':>6} {'T(N)':>7} {'speedup':>8} {'efficiency':>10}")
for n in [1, 2, 8, 16, 32, 35, 64]:
    t = t_strong(n)
    print(f"{n:>4} {t1/n:>8.2f} {2*math.log2(n):>6.2f} {t:>7.2f} {t1/t:>8.2f} {t1/t/n:>10.1%}")
best = min(range(1, 129), key=t_strong)
print("best whole N:", best, "time", round(t_strong(best), 3), "s; calculus says", round(t1 * math.log(2) / 2, 1))
print("gain from 8 to 32 nodes:", round(t_strong(8) - t_strong(32), 2), "s for 4x the hardware")
```

Output:

```text
   N  compute   comm    T(N)  speedup efficiency
   1   100.00   0.00  100.00     1.00     100.0%
   2    50.00   2.00   52.00     1.92      96.2%
   8    12.50   6.00   18.50     5.41      67.6%
  16     6.25   8.00   14.25     7.02      43.9%
  32     3.12  10.00   13.12     7.62      23.8%
  35     2.86  10.26   13.12     7.62      21.8%
  64     1.56  12.00   13.56     7.37      11.5%
best whole N: 35 time 13.116 s; calculus says 34.7
gain from 8 to 32 nodes: 5.38 s for 4x the hardware
```

**Reading the output.**

- 8 nodes: 18.50 s, speedup 5.41, efficiency 67.6%. These are the hand numbers.
- 32 and 35 nodes both print 13.12 s: the bottom of the curve is very flat, which is why 24 to 35 nodes are all reasonable.
- 64 nodes is slower (13.56 s) than 35: the speedup falls from 7.62 to 7.37.
- The best whole $N$ is 35; setting the derivative $-T(1)/N^2 + 2/(N \ln 2)$ to zero gives $N^* = T(1)\ln 2/2 = 34.7$.

**Line by line.**

- `min(range(1, 129), key=t_strong)` tries every node count up to 128 and keeps the fastest.
- `t1 * math.log(2) / 2` is the calculus optimum of this particular model.

The third block compares Amdahl and Gustafson at the same parallel fraction, then adds the weak-scaling time.

```python
import math

def amdahl(p, n):
    return 1 / ((1 - p) + p / n)

def gustafson(p, n):
    return (1 - p) + p * n

p = 0.95
print("Amdahl limit 1/(1-p):", round(1 / (1 - p), 2))
for n in [8, 20, 64]:
    print(f"N = {n:>2}: Amdahl {amdahl(p, n):6.2f}   Gustafson {gustafson(p, n):6.2f}")
for n in [1, 8, 64]:
    t = 100 + 2 * math.log2(n)
    print(f"weak scaling N = {n:>2}: time {t:6.1f} s, efficiency {100 / t:.1%}")
```

Output:

```text
Amdahl limit 1/(1-p): 20.0
N =  8: Amdahl   5.93   Gustafson   7.65
N = 20: Amdahl  10.26   Gustafson  19.05
N = 64: Amdahl  15.42   Gustafson  60.85
weak scaling N =  1: time  100.0 s, efficiency 100.0%
weak scaling N =  8: time  106.0 s, efficiency 94.3%
weak scaling N = 64: time  112.0 s, efficiency 89.3%
```

**Reading the output.**

- Amdahl caps the fixed problem at 20; at 64 nodes it gives only 15.42.
- Gustafson gives 60.85 at 64 nodes because the problem grew 64 times.
- Weak scaling keeps 89.3% efficiency at 64 nodes, where strong scaling had 11.5%.
- If Gustafson printed less than Amdahl, the formulas were swapped: scaled speedup is never below fixed-size speedup for the same $P$ and $N$.

**Line by line.**

- `(1 - p) + p * n` is Gustafson's scaled speedup.
- `100 + 2 * math.log2(n)` keeps the work per node at 100 s and adds the same communication term.

The last block splits a 16-node job into compute, communication and imbalance, then shows what balancing and faster links buy.

```python
def cluster_time(compute, n, comm, slow_extra):
    share = compute / n
    imbalance = slow_extra * share
    return share, imbalance, share + comm + imbalance

compute, n, comm = 100.0, 16, 3.0
for extra in [0.20, 0.10, 0.0]:
    share, imb, total = cluster_time(compute, n, comm, extra)
    s = compute / total
    print(f"slowest node +{extra:.0%}: compute {share:.2f} s, comm {comm:.2f} s, imbalance {imb:.2f} s, total {total:.2f} s, speedup {s:.2f}, efficiency {s/n:.0%}, useful share {share/total:.0%}")
for comm in [3.0, 1.0]:
    share, imb, total = cluster_time(compute, n, comm, 0.0)
    print(f"balanced, comm {comm:.0f} s: total {total:.2f} s, speedup {compute/total:.2f}")
```

Output:

```text
slowest node +20%: compute 6.25 s, comm 3.00 s, imbalance 1.25 s, total 10.50 s, speedup 9.52, efficiency 60%, useful share 60%
slowest node +10%: compute 6.25 s, comm 3.00 s, imbalance 0.62 s, total 9.88 s, speedup 10.13, efficiency 63%, useful share 63%
slowest node +0%: compute 6.25 s, comm 3.00 s, imbalance 0.00 s, total 9.25 s, speedup 10.81, efficiency 68%, useful share 68%
balanced, comm 3 s: total 9.25 s, speedup 10.81
balanced, comm 1 s: total 7.25 s, speedup 13.79
```

**Reading the output.**

- The first line is the slide's example: 10.50 s, speedup 9.52, efficiency 60%.
- Perfect balance removes the 1.25 s and lifts efficiency to 68%.
- The surprise: even perfectly balanced, 3 s of communication caps the speedup at 10.81 on 16 nodes. Cutting communication to 1 s is worth more (13.79) than any balancing.

**Line by line.**

- `imbalance = slow_extra * share` is the extra time the slowest node needs beyond the average share.
- The second loop keeps balance perfect and changes only the communication time.

## Lab: message size

<MlsomMessageSizeLab />

**What each control does.**

- Play, Step, Reset: sweep the message size from 100 bytes to 1 GB.
- latency alpha: the fixed cost per message.
- bandwidth: link speed in GB/s; $\beta$ is its inverse.

**Try it yourself.**

1. Keep the defaults and step to 1 KB, then to 100 MB. Watch the time go from about 2 µs to about 2002 µs: small messages pay latency, large ones pay bandwidth.
2. Set the bandwidth to 100 GB/s. The crossover moves from 100 KB to 200 KB: a faster link means you need bigger messages before bandwidth matters.
3. Set alpha to 10 µs (with 50 GB/s). The crossover moves to 500 KB, so packing small pieces into larger messages pays even more.

## Lab: strong scaling

<MlsoStrongScalingLab />

**What each control does.**

- Play, Step, Reset and the nodes slider: add nodes one at a time.
- single-node time: $T(1)$.
- comm cost c: the seconds of communication per doubling, $c \log_2 N$.

**Try it yourself.**

1. Keep $T(1)$ = 100 and c = 2, and move to N = 8 then N = 32. The time goes 18.50 to 13.12 s and the efficiency 68% to 24%, as in the worked example.
2. Set c = 4. The best N halves to about 17 ($100 \ln 2 / 4 = 17.3$), because each doubling of nodes now costs twice as much communication.
3. Set $T(1)$ = 50 with c = 2. The best N also falls to about 17: with less work per job, fewer nodes are worth having.

## Common mistakes

- Mistake: quoting speedup without efficiency.
  - Why it feels right: "7.6 times faster" is the number people want.
  - Instead: always give $E(N)$ too. 7.6 times on 32 nodes is 24% efficiency.
- Mistake: sending many tiny messages.
  - Why it feels right: each one is "only" a few bytes.
  - Instead: each pays $\alpha$. Batch them until they reach about $m^*$.
- Mistake: using Amdahl's law for a job whose data grows with the machine.
  - Why it feels right: Amdahl's law is the first scaling law people learn.
  - Instead: use Gustafson's scaled speedup for weak scaling.
- Mistake: assuming more nodes always help a fixed problem.
  - Why it feels right: the ideal curve $T(1)/N$ keeps falling.
  - Instead: find the best $N$; past it, communication makes the job slower.

## Practice questions

:::note Added for this site
- There was no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> With alpha = 5 µs and 10 GB/s, what is the crossover message size?</summary>

- $\beta = 1/(10 \times 10^9) = 10^{-10}$ s per byte.
- $m^* = \alpha/\beta = 5 \times 10^{-6} / 10^{-10} = 50\,000$ bytes, 50 KB.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is the difference between strong and weak scaling?</summary>

- Strong scaling keeps the problem fixed and adds processors.
- Weak scaling grows the problem in proportion to the processors, so each one keeps the same local work.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> With T(1) = 100 s and Tcomm = 2 log2 N, give the time, speedup and efficiency at N = 16.</summary>

- Compute $100/16 = 6.25$ s, communication $2 \times 4 = 8$ s, total $14.25$ s.
- Speedup $100/14.25 = 7.02$; efficiency $7.02/16 = 43.9\%$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> P = 0.9. Give Amdahl's and Gustafson's speedups at N = 10.</summary>

- Amdahl: $1/(0.1 + 0.9/10) = 1/0.19 = 5.26$.
- Gustafson: $0.1 + 0.9 \times 10 = 9.1$.
- Gustafson is higher because the problem grew ten times.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A 16-node job: 100 s of compute, 3 s communication, slowest node 20% more work. Which helps more: perfect balance or halving communication?</summary>

- Perfect balance: $6.25 + 3 = 9.25$ s.
- Halving communication (imbalance kept): $6.25 + 1.5 + 1.25 = 9.0$ s.
- Halving communication helps slightly more here; doing both gives $7.75$ s.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Why can a team accept 68% efficiency instead of squeezing every GPU?</summary>

- Spreading the same work over more nodes keeps each GPU cooler and less loaded.
- In workstations without server-room cooling, that lowers the risk of overheating and failed overnight runs.
- The cost is lower efficiency per node, which is a budget decision, not a mistake.

</details>

## Go deeper

- R. W. Hockney (1994), the alpha-beta model, and J. L. Gustafson (1988), "Reevaluating Amdahl's law": both are cited on the slides; neither paper was re-opened for these notes.
- The same deck taught by another lecturer: [Scaling clusters](/docs/bits/ml-system-optimization/session-4/clusters).

## Check yourself

- I can price a message with $\alpha + \beta m$ and find $m^*$.
- I can compute strong-scaling time, speedup and efficiency, and find the best node count.
- I can explain when Gustafson's law applies instead of Amdahl's.
- I can split a cluster's time into compute, communication and imbalance and say which to fix first.

## Where to go next

- Next: [Tensor Processing Units (TPU)](/docs/bits/mlso-madhusudhanan/session-5/tpu-mac-systolic).
- Related: [Speedup, Amdahl's law and efficiency](/docs/bits/mlso-madhusudhanan/session-1/speedup-amdahl-efficiency).
