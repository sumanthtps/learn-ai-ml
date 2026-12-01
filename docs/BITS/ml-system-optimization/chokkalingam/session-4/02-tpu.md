---
id: bits-mlso-s4-tpu
title: "Tensor Processing Units: MAC Units, Systolic Arrays and Eight TPU Generations"
sidebar_label: "2 · Tensor Processing Units"
sidebar_position: 2
slug: /bits/ml-system-optimization/session-4/tpu
description: "What a TPU is, why neural networks justify a domain-specific chip, how a weight-stationary systolic array works, what each TPU generation from v1 to TPU 8 changed, and how to read peak-compute and bandwidth figures with the roofline ridge point."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** A TPU is a chip built around one operation, the multiply-accumulate, arranged as a systolic array that reuses each value many times, and each of its eight generations is a race to keep memory bandwidth up with compute.

:::note Source and status
- Class of Prof. S P Chokkalingam.
- Follows class meeting 4 (22 November 2026) and deck 4, slides 11 to 26.
- The three code blocks were run with Python 3.12.4 and numpy 2.5.5. They use only arithmetic and a small simulation; nothing here ran on a real TPU.
- Every TPU specification below is quoted from the deck's tables (papers by Jouppi et al., Google Cloud documentation, Google blogs). None of those sources was re-opened for this chapter.
- TPU 8t and 8i figures are announced specifications (April 2026), not measured performance.
:::

:::note Correction
- Spoken references to a "GPU" in the part about why the chip was built, its first generation and its architecture mean the TPU. The corrected wording is used throughout.
- "HTPU" means Edge TPU, and "GDP" means TDP (thermal design power).
:::

:::tip Before you start
- Matrix multiplication and dot products: General background.
- Memory bandwidth and the roofline idea: taught in Session 3; this chapter re-states what it needs.
- Reading time: about 40 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - count the MACs in a matrix product and a layer, and compute a chip's peak operations per second;
  - trace a vector through a 3 by 3 weight-stationary array by hand;
  - compare TPU generations only at the same precision and unit, using the ridge point.
:::

## In 30 seconds

- Think of a general-purpose worker who can do any job in a factory, against a specialist who only ever tightens one kind of bolt, extremely fast.
- Neural networks mostly do one thing: multiply two numbers and add to a running total, billions of times.
- A TPU is a chip that is almost all bolt-tightening machines, with little hardware for anything else.
- Analogy: a production line where each worker does one small step and hands the work to the next. The result emerges after several stages.
- The catch: the specialist cannot do everything, so a general processor still runs beside it.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| TPU | Google's accelerator for tensor and matrix work | TPU v1, 2015 |
| MAC | Multiply-accumulate: acc becomes acc + w times x | 0 + 0.5 x 3 = 1.5 |
| Systolic array | Grid of processing elements through which data flows rhythmically | 256 by 256 in v1 |
| MXU | Matrix multiply unit: the array that does the matrix work | 65,536 MACs |
| HBM | High-bandwidth memory, stacked and fast | 16 GB at 600 GB/s |
| bfloat16 | 16-bit float with the exponent range of FP32 | Used from v2 |
| TOPS / TFLOPS | Trillions of operations or floating-point operations per second | 92 TOPS |
| TDP | Thermal design power, the power used to size cooling | 75 W |
| Ridge point | Operations per byte needed to keep the chip busy | 2,700 for v1 |
| Edge TPU | Small low-power TPU for on-device inference | 4 TOPS at 2 W |

## What a TPU is

- **Idea**
  - A TPU (Tensor Processing Unit) is a specialised AI accelerator developed by Google to execute machine-learning workloads efficiently, particularly operations on tensors and matrices.
  - It is hardware designed for the mathematics that dominates modern neural networks, which repeatedly computes:

$$Y = XW + b$$

  - **In words:** multiply the input by the weights, then add the bias.
  - $X$ is the input tensor, $W$ the weight matrix, $b$ the bias and $Y$ the output tensor.
- **One MAC unit**
  - Inputs: $x_i$ and $w_i$. The unit multiplies them and adds the result to an accumulator.
  - Each cycle: $acc \leftarrow acc + w_i x_i$.
  - A dot product of length $n$ takes $n$ MACs. A TPU has tens of thousands of these units.
- **Multiply-accumulate operations**
  - At the core are matrix multiplications built from MACs.
  - One output element is a dot product of a weight vector and an input vector:

$$y = \mathbf{w}^\top \mathbf{x} = \begin{bmatrix} w_1 & w_2 \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \end{bmatrix} = x_1 w_1 + x_2 w_2$$

  - **In words:** a dot product is a running total of products, one MAC per pair.
  - A typical network performs millions, billions or even trillions of these during training and inference.
  - CPUs handle broad workloads; GPUs add massive parallelism; TPUs go further by specialising the hardware for tensor and matrix operations.
- **Takeaway:** a TPU is a chip built around one operation, the multiply-accumulate.
- MACs per clock cycle at peak (precisions differ, so compare orders of magnitude only):

| Processor | MACs per cycle |
| --- | --- |
| CPU core (AVX-512, 2 FMA units) | 32 FP32 |
| H100 GPU (CUDA cores) | 16,896 FP32 |
| TPU v1 matrix unit | 65,536 INT8 |

## Why the TPU was developed

- Traditional processors such as CPUs run a wide variety of programs: operating systems, databases, web applications, scientific computation. That flexibility makes them general-purpose.
- Neural networks have a very different pattern. A large part of their computation is:
  - matrix multiplication;
  - vector operations;
  - multiply-accumulate (MAC) operations;
  - tensor transformations.
- An analogy: a CPU is like a general-purpose worker who can do many different jobs. A TPU is like a specialised worker, highly optimised for one kind of mathematical task.
- The aims: better performance, better energy efficiency and more AI processing capacity.
- Google reported that around 2013, serving even a few minutes of daily voice search per user on CPUs would have required doubling its datacenters.
- **Worked example: one layer**
  1. A layer is $Y = XW$ with $X, W \in \mathbb{R}^{1000 \times 1000}$.
  2. $Y$ has $1000 \times 1000$ elements, and each needs about 1000 multiplications.
  3. Total: $1000 \times 1000 \times 1000 = 10^9$, about 1 billion multiplications for one matrix product.
  4. This repeats for every layer, every input and every training step.
- **From one product to a workload** (illustrative):
  1. 1 product is $10^9$ MACs.
  2. Times 50 layers is $5 \times 10^{10}$.
  3. Times 1,000 inputs per second is $5 \times 10^{13}$ MAC/s.
  4. At 2 operations per MAC that is about 100 TOPS sustained: a whole TPU v1's peak.
- **Takeaway:** neural networks spend most of their time on matrix multiplication, at enormous scale.

## Why specialised hardware

- The important point is not just the number of operations but their regularity: the same operation repeated over thousands or millions of elements:

$$Y_{ij} = \sum_k X_{ik} W_{kj}$$

- **In words:** row $i$ of $X$ times column $j$ of $W$ gives one element $Y_{ij}$: the same $k$ MACs for every one of the elements.
- This makes neural-network workloads:
  - highly parallel;
  - highly repetitive;
  - dominated by matrix and tensor computation.
- A general-purpose CPU can run them, but much of its hardware is designed for flexibility rather than for this workload.
- As models became larger and were deployed at massive scale, Google needed hardware that computes neural networks:
  - faster;
  - more efficiently;
  - with lower energy;
  - at large scale.
- This led to the Tensor Processing Unit.
- On Google's production inference workloads, TPU v1 was on average 15 to 30 times faster than its contemporary CPU and GPU, with 30 to 80 times higher performance per watt.
- Where the chip area goes (conceptual, not to scale):
  - A CPU core spends area on control and out-of-order logic, caches and ALUs.
  - TPU v1 spends it on buffers and the MAC array. Its control logic is only about 2 percent of the die.
- **Takeaway:** regular, repetitive matrix math is what makes a domain-specific chip worthwhile.

## Code you can run: MACs, workload and peak

- We replay the MAC accumulation, recompute the workload arithmetic, compute the v1 peak, and check a hand-written triple loop against numpy.

```python
import numpy as np

x = np.array([3.0, 4.0])
w = np.array([0.5, 2.0])
acc = 0.0
for xi, wi in zip(x, w):
    acc = acc + wi * xi
    print("acc after MAC:", acc)
print("dot product:", float(w @ x), "MACs used:", len(x))

n = 1000
macs_per_product = n * n * n
print("MACs for 1000x1000 times 1000x1000:", f"{macs_per_product:.0e}")
layers = 50
inputs_per_s = 1000
macs_per_s = macs_per_product * layers * inputs_per_s
tops = macs_per_s * 2 / 1e12
print("MAC/s:", f"{macs_per_s:.0e}", "TOPS at 2 ops per MAC:", tops)

n_mac = 256 * 256
f = 700e6
peak = 2 * n_mac * f
print("MAC units:", n_mac, "peak TOPS:", round(peak / 1e12, 2))
print("TPU v1 MACs per cycle vs CPU core (32):", n_mac // 32)

rng = np.random.default_rng(0)
X = rng.integers(0, 5, (3, 4))
W = rng.integers(0, 5, (4, 2))
Y = np.zeros((3, 2), dtype=int)
for i in range(3):
    for j in range(2):
        for k in range(4):
            Y[i, j] += X[i, k] * W[k, j]
print("matches numpy:", bool((Y == X @ W).all()))
print("MACs per output element:", 4, "total:", 3 * 2 * 4)
```

**Reading the output**

- The accumulator goes 1.5 then 9.5: two MACs for a length-2 dot product, equal to `w @ x`.
- One 1000 by 1000 product is `1e+09` MACs; the workload is `5e+13` MAC/s, which is exactly 100.0 TOPS at 2 operations per MAC.
- 65,536 MAC units at 0.7 GHz gives 91.75 TOPS, which the deck rounds to 92.
- The matrix unit has 2,048 times the MACs of one 32-MAC CPU core, per cycle.
- The triple loop matches numpy; a $3 \times 4$ times $4 \times 2$ product uses 24 MACs, four per output element.
- Failure case: the 65,536 is a peak. It assumes every MAC has data every cycle, which the roofline section below shows is often false.

**Line by line**

- `2 * n_mac * f` counts a MAC as two operations, a multiply and an add.
- The 2 TOPS-per-MAC convention explains why "peak TOPS" is twice the MAC rate.

## The systolic array

- **Idea**
  - A systolic array is a grid of processing elements (PEs) through which data flows rhythmically, like blood pumped by the heart.
  - A PE is a small computational unit that performs basic maths such as multiplication and addition.
  - In a TPU's matrix unit:
    - each PE holds a weight that stays in place;
    - inputs flow in from the left, one PE per clock cycle;
    - each PE does one MAC: it multiplies its input by its weight and adds the partial sum from above;
    - partial sums flow down, and finished dot products leave at the bottom.
  - Weights can stay inside the PEs while input values flow through. Partial results pass from one PE to the next.
  - This allows data reuse and reduces repeated memory access.
- **Analogy:** a production line where each worker performs one small operation. The data moves from one worker to the next, and the final result appears only after several stages.
- Ideally each value fetched from memory is reused across a row or column of PEs, so the array performs many operations per byte read. Actual reuse depends on the mapping, and the dataflow varies by TPU generation.
- For $n_{MAC}$ MAC units at clock $f$, the peak is:

$$\text{Peak} = 2 \times n_{MAC} \times f = 2 \times 65{,}536 \times 0.7\ \text{GHz} \approx 92\ \text{TOPS}$$

- **In words:** twice the MAC count times the clock rate; the numbers are those of the TPU v1 (a 256 by 256 array at 700 MHz).
- **A 3 by 3 weight-stationary array**
  - Layout: nine PEs holding $w_{11} \dots w_{33}$, inputs $x_1, x_2, x_3$ entering from the left of rows 1 to 3, outputs $y_1, y_2, y_3$ leaving at the bottom of columns 1 to 3.
  - Weight-stationary: $w_{ij}$ is preloaded into each PE and reused for every input.
  - Inputs $x_i$ shift one PE right per clock.
  - Partial sums flow down; each PE adds $w_{ij} x_i$.
  - Outputs $y_j$ exit the bottom row once the pipeline fills.

```mermaid
flowchart LR
  x1["x1"] --> p11["PE w11"] --> p12["PE w12"] --> p13["PE w13"]
  x2["x2"] --> p21["PE w21"] --> p22["PE w22"] --> p23["PE w23"]
  x3["x3"] --> p31["PE w31"] --> p32["PE w32"] --> p33["PE w33"]
  p11 --> p21 --> p31 --> y1["y1"]
  p12 --> p22 --> p32 --> y2["y2"]
  p13 --> p23 --> p33 --> y3["y3"]
```

- **Worked example** (weights `[[1,2,3],[4,5,6],[7,8,9]]`, inputs $x = (1, 10, 100)$)
  1. $y_1 = w_{11}x_1 + w_{21}x_2 + w_{31}x_3 = 1 \times 1 + 4 \times 10 + 7 \times 100 = 741$.
  2. $y_2 = 2 + 50 + 800 = 852$.
  3. $y_3 = 3 + 60 + 900 = 963$.
  4. PE $(i, j)$ receives $x_i$ on clock $i + j - 1$ (counting from 1), so the three outputs leave on clocks 3, 4 and 5.
- **Takeaway:** a systolic array reuses operands across many PEs, so arithmetic outpaces memory traffic.

import MlsoSystolicLab from '@site/src/components/viz/MlsoSystolicLab';

## Watch the wavefront move

<MlsoSystolicLab />

**What each control does**

- **Play, Step, Reset:** advance the array one clock cycle.

**Try it yourself**

1. Step to cycle 1.
   - Only the top-left cell fires; the other cells wait for their inputs.
2. Step to cycle 3.
   - Three cells fire together along a diagonal, because a cell fires at row + column.
3. Step to cycle 6.
   - The outputs are y1 = 30, y2 = 36 and y3 = 42 for these weights and x = (1, 2, 3).

## Code you can run: a 3 by 3 systolic array

- We simulate the array clock by clock and compare the outputs with $W^\top x$.

```python
import numpy as np

W = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])
x = np.array([1, 10, 100])
n = 3

psum = np.zeros((n, n), dtype=int)
y = np.zeros(n, dtype=int)
macs = 0
for t in range(2 * n - 1):
    new = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            x_here = x[i] if t == i + j else 0
            from_above = psum[i - 1, j] if i > 0 else 0
            new[i, j] = from_above + W[i, j] * x_here
            macs += 1 if t == i + j else 0
    psum = new
    emitted = [int(v) if v else 0 for v in psum[n - 1]]
    print("clock", t + 1, "bottom row:", emitted)
    y += psum[n - 1]

print("outputs y:", y.tolist())
print("expected W^T x:", (W.T @ x).tolist())
print("useful MACs:", macs)
```

**Reading the output**

- Clocks 1 and 2 print zeros: the pipeline is still filling.
- Clock 3 emits 741, clock 4 emits 852, clock 5 emits 963, the hand results.
- The outputs match $W^\top x$ and the count of useful MACs is 9, one per PE.
- Failure case: the first two clocks produce nothing. A tiny input cannot repay that fill time; the array pays off when many vectors stream through back to back.

**Line by line**

- `t == i + j` is the skew: input $x_i$ reaches column $j$ after $j$ shifts, and starts at row $i$'s clock.
- `from_above` reads last clock's partial sum, which is how a sum flows one PE down per clock.

## TPU architecture

| Component | Primary function |
| --- | --- |
| Processing elements (PEs) | Execute multiplications and additions in parallel; many PEs together process large tensor data |
| Matrix multiply unit (MXU) | Performs the large matrix and tensor products of neural networks with many simultaneous MACs |
| Vector processing unit | Element-wise work on vectors and tensors: addition, multiplication, activation functions |
| Scalar unit | Individual values, control, address calculation and coordination |
| Memory hierarchy | Stores weights, inputs, activations and intermediate results; supplies compute units at different speeds |
| Interconnect | High-speed links between TPU devices for tensors, activations and gradients |

- The MXU performs the main mathematical work. Memory and the other units supply data and process the results.
- **High-level TPU architecture**
  - A host CPU issues programs and input data through the TPU interface.
  - HBM (high-bandwidth memory, met in Session 3) streams weights and activations into the MXU, the systolic array.
  - The vector and scalar units handle activations, element-wise operations and control.
  - These parts are connected to the TPU interconnect. Through it, multiple devices (TPU device 1, 2, 3, each with its own compute and memory) are linked for model-parallel and data-parallel training.

```mermaid
flowchart TB
  H["Host CPU"] --> I["TPU interface"]
  I --> HBM["HBM<br/>high-bandwidth memory"]
  HBM --> M["MXU<br/>systolic array"]
  M --> V["Vector / scalar<br/>element-wise, control"]
  V --> IC["TPU interconnect"]
  IC --> D1["TPU device 1"]
  IC --> D2["TPU device 2"]
  IC --> D3["TPU device 3"]
```

- **Takeaway:** the MXU does the matrix work; everything else feeds it or finishes its results.

## TPU against traditional processors

| Feature | CPU | GPU | TPU |
| --- | --- | --- | --- |
| Primary purpose | General computing | Parallel computing | AI/ML acceleration |
| Design philosophy | General-purpose | Massively parallel | Domain-specific |
| Parallelism | Relatively low | Very high | Optimised for tensor operations |
| Matrix operations | Good | Excellent | Excellent |
| Control-flow workloads | Excellent | Moderate | Limited |
| Neural networks | Good | Excellent | Excellent |
| Flexibility | Very high | High | More specialised |
| Energy efficiency for AI | Lower | High | Very high for supported workloads |

- What specialisation buys: hardware the workload does not need (branch prediction, out-of-order logic, large caches) is removed; the area goes to MACs and on-chip memory.
- What it costs: operations outside the supported set run poorly or stay on the host CPU, so a TPU always works beside a general-purpose processor.
- The trade is flexibility against specialisation: CPUs give flexibility and strong control-flow support; GPUs support a wide range of parallel workloads; TPUs give high efficiency for supported ML operations.
- **Takeaway:** TPUs trade flexibility for efficiency on the operations neural networks need.

## First generation: TPU v1

- Introduced in 2015, primarily for AI inference.
  - Inference means using an already trained model to make predictions. Example: a trained image-recognition model decides whether an image contains a dog or a cat.
  - Typical use: processing a voice search request quickly.
  - It was designed for inference, not training: it runs already-trained networks.
- Key idea: a large 256 by 256 systolic array of 65,536 8-bit MAC units.
- Key features:
  - 8-bit integer (INT8) computation, for fast, efficient AI arithmetic.
  - 65,536 MAC units performing multiply-accumulates at the same time.
  - 28 MiB of on-chip memory, keeping data close to the processing units.
  - 4 MiB of 32-bit accumulators for intermediate results at higher precision.
  - 700 MHz clock, giving a 92 TOPS peak by the peak formula.
  - Power: 75 W TDP; measured 28 W idle and 40 W busy.
  - PCIe 3.0 connects the TPU to the host CPU.
  - 8 GiB of DDR3 at 34 GB/s holds weights and data. DDR3 is the third generation of double data rate RAM, memory used to hold data temporarily for the processor. GiB is the binary gigabyte.
- **Datapath:** host CPU, PCIe 3.0, unified buffer (24 MiB), the 256 by 256 MXU, 4 MiB accumulators, the activation unit; DDR3 feeds a weight FIFO. Activations loop from the activation unit back to the unified buffer (24 + 4 = 28 MiB on chip).
- **Lesson learned**
  - The 34 GB/s DDR3 memory limited many workloads.
  - Google estimated that GPU-class GDDR5 memory would have tripled achieved performance: a bandwidth bound in the roofline sense.
- **Takeaway:** TPU v1 proved the idea, with 65,536 MACs at 75 W, limited mainly by memory bandwidth.

## TPU v2 and v3

- **TPU v2 (2017): training and inference**
  - Added high-bandwidth memory and floating-point computation, so the TPU suits both training and inference.
  - 16 GB HBM for faster data access, about 600 GB/s memory bandwidth.
  - About 45 TFLOPS per chip.
  - Floating point for the numerics of training.
  - bfloat16: a 16-bit float with FP32's exponent range, balancing speed, memory and range.
  - Neural-network training, unlike v1.
  - Multiple chips connect into TPU pods.
  - TDP 280 W.
- **TPU v3 (2018): more compute, memory and cooling**
  - Kept the architecture but increased compute and memory, suiting large-scale training.
  - About 123 TFLOPS, about 2.7 times v2's peak.
  - 32 GB HBM at 900 GB/s: larger models and faster data movement.
  - Better large-scale training support.
  - Liquid cooling removes the heat of 450 W per chip.
  - A v3 pod has up to 1,024 chips, about 8 times the pod-level performance of the previous generation.
- **Takeaway:** v2 added HBM and floating point for training; v3 scaled it up and needed liquid cooling.

## TPU v4 and v5

- **TPU v4 (2021): large-scale distributed AI**
  - Focus: connecting a large number of chips so they work together efficiently.
  - More than 2 times v3's performance: 275 TFLOPS.
  - Up to 4,096 chips per pod.
  - Higher interconnect bandwidth, with optical circuit switches that reconfigure the interconnect topology.
  - HBM for fast access to model data: 32 GB at 1,200 GB/s.
  - Large-scale training and inference, and advanced cooling for the heat.
  - Key innovation: scaling thousands of accelerators, not only a faster chip.
- **TPU v5 (2023): generative AI and transformers**
  - Higher compute, memory and bandwidth, faster chip-to-chip links and better scalability, in two variants for different cost and performance points:
    - v5e: cost-efficient training and inference for small and medium models; 197 TFLOPS BF16, 16 GB HBM.
    - v5p: large-scale training and LLMs; 459 TFLOPS BF16, 95 GB HBM at 2,765 GB/s, pods of 8,960 chips.
- **Takeaway:** from v4 on, the TPU story is about scaling pods, not only faster chips.

## Trillium (v6) and Ironwood (v7)

- **Trillium, TPU v6 (announced 2024)**
  - Designed for LLMs, transformers and generative AI.
  - About 4.7 times the peak compute per chip of v5e (918 TFLOPS BF16).
  - Larger matrix multiply units and a higher clock.
  - More HBM: 32 GB, double v5e, for larger models.
  - More HBM bandwidth: 1,640 GB/s.
  - Improved interconnect between chips.
- **Ironwood, TPU v7 (announced 2025)**
  - Google's first TPU built primarily for large-scale inference.
  - Up to 9,216 chips per pod, about 42.5 EFLOPS.
  - About 4,614 TFLOPS per chip in FP8; compare carefully with older BF16 or INT8 figures.
  - 192 GB HBM per chip, about 7.4 TB/s.
  - 2 times the performance per watt of Trillium (Google's figure).
  - Designed for LLMs, generative AI and reasoning models.
- Training is the process of teaching a model with data; inference is using the trained model to answer a question or make a prediction.
- **Takeaway:** Ironwood marks a turn from training to serving as the dominant TPU workload.

## TPU 8t and TPU 8i

- **TPU 8t: training**
  - Designed for large-scale AI training.
  - Up to 9,600 chips in a superpod.
  - 12.6 PFLOPS FP4 peak per chip.
  - 216 GB HBM3e at 6,528 GB/s.
- **TPU 8i: inference**
  - Designed for inference, reasoning and reinforcement learning, with low-latency serving of large models.
  - 10.1 PFLOPS FP4 peak per chip.
  - 288 GB HBM3e at 8,601 GB/s.
  - 384 MB on-chip SRAM to hold large KV caches.
- Both use high-performance memory and low-precision computation. The key idea: training and inference may need different hardware designs.
- Reading these numbers:
  - Announced in April 2026: these are Google's announced specifications; availability and realised performance depend on configuration and deployment.
  - They are FP4, so they are not directly comparable with FP8, BF16 or INT8 figures of earlier generations.
- **Takeaway:** generation eight splits training and inference into two different chips.

## TPU generations at a glance

| Specification | v1 | v2 | v3 | v4 | v5e | v5p | v6e | v7 | 8t / 8i |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Introduced | 2015 | 2017 | 2018 | 2021 | 2023 | 2023 | 2024 | 2025 | 2026 |
| Process node | 28 nm | 16 nm | 16 nm | 7 nm | n/p | n/p | n/p | n/p | n/p |
| Die size (mm squared) | 331 | under 625 | under 700 | under 400 | n/p | n/p | n/p | n/p | n/p |
| On-chip memory | 28 MiB | 32 MiB | 32 MiB VMEM + 5 MiB spMEM | 128 MiB CMEM + 32 MiB VMEM + 10 MiB spMEM | n/p | n/p | n/p | n/p | 384 MB (8i) |
| Clock | 700 MHz | 700 MHz | 940 MHz | 1,050 MHz | n/p | n/p | n/p | n/p | n/p |
| Memory | 8 GiB DDR3 | 16 GiB HBM | 32 GiB HBM | 32 GiB HBM | 16 GB HBM | 95 GB HBM | 32 GB HBM | 192 GB HBM | 216 / 288 GB HBM3e |
| Bandwidth | 34 GB/s | 600 GB/s | 900 GB/s | 1,200 GB/s | 819 GB/s | 2,765 GB/s | 1,640 GB/s | about 7.4 TB/s | 6.5 / 8.6 TB/s |
| Chip TDP | 75 W | 280 W | 450 W | n/p | n/p | n/p | n/p | n/p | n/p |
| Peak compute | 92 TOPS INT8 | 45 TFLOPS | 123 TFLOPS | 275 TFLOPS | 197 BF16 / 393 INT8 | 459 BF16 / 918 INT8 | 918 BF16 / 1,836 INT8 | 4,614 FP8 | 12,600 / 10,100 FP4 |
| Peak / TDP | 1.2 TOPS/W | 0.16 TF/W | 0.27 TF/W | n/p | n/p | n/p | n/p | 2 times v6e (Google) | n/p |

- Notes on the table:
  - Peak compute in TFLOPS unless stated. n/p means not published. 2026 figures are announced in April 2026.
  - Corrected from Google's papers: v1 peak is 92 TOPS and v3 TDP is 450 W.
  - Spoken statements: over time TPU memory, bandwidth and compute increased significantly, and the precision of computation also changed across generations.
  - TFLOPS, TOPS, BF16, FP8 and FP4 are not directly interchangeable between columns.
- Bandwidth grew about 250 times from v1 to TPU 8i, while the quoted precision fell from INT8 to FP4.

## Scaling trends and the roofline ridge point

- Peak compute capacity has increased across generations, and memory bandwidth has also increased to supply the processors with data.

<Infographic src="/img/bits-mlso/s4-tpu-peak-compute-per-chip.png" alt="Bar chart on a log scale of peak compute per chip from v1 to 8i, coloured by precision: INT8, BF16, FP8, FP4" caption="Colours show the quoted precision (INT8, BF16, FP8, FP4). Part of the growth comes from lower precision, so compare same-colour bars." />

<Infographic src="/img/bits-mlso/s4-tpu-memory-bandwidth-per-chip.png" alt="Bar chart on a log scale of memory bandwidth per chip from v1 at 34 GB/s to 8i at 8,601 GB/s" caption="Memory bandwidth per chip. Labelled bars: 34 GB/s (v1), 1,200 (v4), 7,370 (v7), 8,601 (8i)." />

- **Roofline** is a performance model used to understand whether a processor is limited by computational capacity or by memory bandwidth.
  - Computational capacity: how fast the processor performs calculations.
  - Memory bandwidth: how fast data can be moved from memory to the processor.
  - Picture a processor that calculates very quickly: if memory cannot supply data fast enough, it must wait and cannot reach its maximum performance.
  - The roofline model helps identify that limitation, so designers must balance compute capacity and memory bandwidth.
- The ridge point is the intensity needed to keep the chip busy:

$$I^{*} = \frac{F_{peak}}{B}$$

- **In words:** peak operations per second divided by bytes per second gives the operations each byte must feed.
- Values from the deck: v1 is 2,700, v4 is 230, v7 is 630 and 8i is 1,170 operations per byte.
- HBM brought the ridge down sharply; then FP8 and FP4 compute pushed it back up.
- **Takeaway:** each TPU generation is a race to keep bandwidth up with compute.

## Code you can run: ridge points and attainable performance

- We recompute the ridge points, then ask what the v1 can attain at several arithmetic intensities.

```python
tpus = {
    "v1": (92, 34, "INT8 TOPS"),
    "v4": (275, 1200, "TFLOPS"),
    "v7": (4614, 7400, "FP8 TFLOPS"),
    "8i": (10100, 8601, "FP4 TFLOPS"),
}
print("gen  ridge point I* = F_peak / B (ops per byte)")
for name, (peak_t, bw_gb, unit) in tpus.items():
    ridge = peak_t * 1e12 / (bw_gb * 1e9)
    print(f"{name:<4} {ridge:8.0f}   ({unit})")

print("bandwidth growth v1 -> 8i:", round(8601 / 34))

peak, bw = 92e12, 34e9
for intensity in [10, 100, 1000, 2706, 10000]:
    attainable = min(peak, intensity * bw)
    print("intensity", intensity, "attainable TOPS:", round(attainable / 1e12, 2),
          "bound by", "memory" if intensity * bw < peak else "compute")

print("v1 with 3x memory bandwidth, intensity 100:",
      round(min(peak, 100 * 3 * bw) / 1e12, 2), "TOPS vs", round(min(peak, 100 * bw) / 1e12, 2))
print("v3 peak / v2 peak:", round(123 / 45, 2))
print("v1 TOPS per watt at 75 W:", round(92 / 75, 2))
print("v2 TFLOPS per watt at 280 W:", round(45 / 280, 2))
print("v3 TFLOPS per watt at 450 W:", round(123 / 450, 2))
```

**Reading the output**

- Ridge points print 2706, 229, 624 and 1174: the deck's 2,700, 230, 630 and 1,170 after rounding.
- Bandwidth grew 253 times from v1 to 8i, matching "about 250 times".
- At 100 operations per byte the v1 attains only 3.4 TOPS of its 92: memory-bound.
- It reaches the full 92 TOPS only at about 2,706 operations per byte.
- Tripling the bandwidth at intensity 100 lifts 3.4 to 10.2 TOPS, the "GDDR5 would have tripled performance" lesson in numbers.
- The v3 to v2 ratio is 2.73, and performance per watt prints 1.23 (v1), 0.16 (v2) and 0.27 (v3). The deck's 1.2 for v1 is the same value rounded.
- Failure case: v7's ridge (624) is higher than v4's (229) even though v7 has far more bandwidth, because FP8 compute grew faster. A model that was compute-bound on v4 can turn memory-bound on v7.

**Line by line**

- `min(peak, intensity * bw)` is the roofline: the lower of the compute roof and the memory slope.
- `peak_t * 1e12 / (bw_gb * 1e9)` converts tera-operations and gigabytes to operations per byte.

## TPU terms and units

| Term | Full form | Explanation |
| --- | --- | --- |
| MiB | Mebibyte | Binary unit of memory capacity: 1 MiB = 1,048,576 bytes |
| GB | Gigabyte | Decimal unit: 1 GB = 1,000,000,000 bytes |
| VMEM | Vector Memory | On-chip memory for vector data |
| spMEM | Scratchpad memory | Small, software-managed on-chip memory for specific operations |
| CMEM | Common Memory | Shared on-chip memory |
| DDR3 | Double Data Rate 3 | Type of DRAM used as external memory |
| HBM | High Bandwidth Memory | Stacked memory with very high data-transfer bandwidth |
| GB/s | Gigabytes per second | Measures memory bandwidth |
| TOPS | Tera Operations Per Second | Trillion operations per second (often integer) |
| TFLOPS | Tera Floating-Point Operations Per Second | Trillion floating-point operations per second |
| BF16 | Brain Floating Point 16 | 16-bit float with FP32's exponent range |
| INT8 / FP8 / FP4 | 8-bit integer / 8-bit float / 4-bit float | Low-precision formats for efficient AI computation |
| TDP | Thermal Design Power | Power level used to design the cooling system |

- These units help judge memory capacity, processing capability and power needs.
- Compare TPU figures only at the same precision and unit.

## TPUs at the edge

- Edge computing means processing data close to where it is generated.
- Edge processing reduces network dependence and latency, and the need to send data to the cloud. Example: a smartphone processes image information locally instead of sending every image to a remote server.
- **Edge TPU (2018)**
  - A small, low-power ASIC for edge AI inference, designed for inference rather than training; usable in embedded devices and edge systems.
  - 4 TOPS at about 2 W.
  - 8-bit (INT8) computation, forward pass only.
  - Runtime: TensorFlow Lite. Quantisation to 8-bit models is required.
  - Comes as USB, M.2, PCIe and system-on-module forms.
- **Pixel Neural Core (2019)**
  - An Edge TPU-class accelerator in the Google Pixel 4.
  - AI acceleration of neural networks on the phone, with low latency and low power.
  - Camera-focused: computational photography. Camera data stays on the phone.
- **Google Tensor (2021)**
  - A custom system-on-chip with a TPU-class AI accelerator, for on-device inference on the smartphone.
  - Low-latency AI features and power efficiency: less work is sent to the cloud.
  - An integrated SoC: CPU, GPU and AI accelerator on one chip. First used in the Pixel 6 series.
- Where inference runs:

| Place | Example | Property |
| --- | --- | --- |
| Datacenter | TPU pods, up to 9,216 chips | Largest models |
| Edge device | Edge TPU, about 2 W | No network round trip |
| Phone | Pixel Neural Core, Tensor | Data stays on the device |

- Moving right trades compute for lower latency, lower power and privacy; models must shrink (quantised to 8 bits) to fit.
- **Takeaway:** the same matrix-engine idea runs from 9,000-chip pods down to a 2 W edge accelerator.

## Common mistakes

- Mistake: comparing 4,614 TFLOPS (FP8) with 459 TFLOPS (BF16) as a 10 times gain.
  - Why it feels right: both say TFLOPS.
  - Instead: compare same-colour bars; part of the growth is lower precision.
- Mistake: assuming peak MACs are always busy.
  - Why it feels right: 65,536 MACs times the clock gives 92 TOPS.
  - Instead: check the ridge point; below $I^*$ the chip waits for memory (3.4 TOPS at 100 ops per byte on v1).
- Mistake: thinking a TPU replaces the CPU.
  - Why it feels right: it is faster on neural networks.
  - Instead: unsupported operations stay on the host CPU.
- Mistake: reading "TPU" as only a datacenter chip.
  - Why it feels right: pods dominate the generations.
  - Instead: Edge TPU, Pixel Neural Core and Tensor use the same idea at about 2 W.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> How many MACs does a 1000 by 1000 times 1000 by 1000 product need?</summary>

- Each of the $10^6$ outputs needs 1000 MACs.
- Total $10^9$.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Compute the TPU v1 peak.</summary>

- $2 \times 65{,}536 \times 0.7\ \text{GHz} = 91.75$, about 92 TOPS.
- The factor 2 counts a multiply and an add.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> In the 3 by 3 weight-stationary array, on which clock does $y_2$ leave?</summary>

- PE $(3, 2)$ gets $x_3$ on clock $3 + 2 - 1 = 4$.
- So $y_2$ leaves on clock 4, between $y_1$ (clock 3) and $y_3$ (clock 5).

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Compute the ridge point of TPU 8i.</summary>

- $I^* = 10{,}100\ \text{TFLOPS} / 8{,}601\ \text{GB/s} = 1{,}174$, about 1,170 operations per byte.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Why did HBM lower the ridge point from v1 to v4, and why did it rise again by v7?</summary>

- v1 had 34 GB/s of DDR3, so $I^* = 2{,}706$.
- v4 has 1,200 GB/s of HBM with only 275 TFLOPS, so $I^* = 229$.
- v7 adds FP8 compute (4,614) faster than bandwidth (7.4 TB/s), so $I^*$ rises to about 630.

</details>

## Go deeper

- N. P. Jouppi et al., "In-datacenter performance analysis of a tensor processing unit", ISCA 2017 (v1 figures).
- N. P. Jouppi et al., "A domain-specific supercomputer for training deep neural networks", Communications of the ACM, 2020 (v2, v3).
- N. P. Jouppi et al., "Ten lessons from three generations shaped Google's TPUv4i", ISCA 2021.
- N. P. Jouppi et al., "TPU v4: an optically reconfigurable supercomputer", ISCA 2023.
- H. T. Kung, "Why systolic architectures?", Computer, 1982.
- Google Cloud TPU documentation, the Ironwood blog (April 2025) and the TPU 8t and 8i deep dive (April 2026).
- All cited from the deck; none was re-opened for this chapter.

## Check yourself

- I can explain a MAC and count MACs in a matrix product.
- I can compute a peak TOPS figure from MAC count and clock.
- I can trace a vector through a weight-stationary systolic array.
- I can say what changed in each TPU generation, and why v1 was memory-bound.
- I can compare generations at the same precision and use the ridge point.

## Where to go next

- Next: [Emerging cores, memory and resource management](/docs/bits/ml-system-optimization/session-4/emerging-cores-memory).
- Related: [Scaling clusters](/docs/bits/ml-system-optimization/session-4/clusters).
