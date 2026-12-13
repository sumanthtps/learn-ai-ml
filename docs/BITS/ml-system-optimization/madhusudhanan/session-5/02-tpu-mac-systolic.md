---
id: bits-mlsom-s5-tpu-mac-systolic
title: "Tensor Processing Units (TPU)"
sidebar_label: "2 · Tensor Processing Units (TPU)"
sidebar_position: 2
slug: /bits/mlso-madhusudhanan/session-5/tpu-mac-systolic
description: "Which model sizes fit which hardware, what a tensor is, why a TPU is built around the multiply-accumulate (MAC), how a weight-stationary systolic array computes a matrix product cycle by cycle, the parts of a TPU, and how it compares with CPUs and GPUs."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';
import MlsoSystolicLab from '@site/src/components/viz/MlsoSystolicLab';

**In one line.** Neural networks spend nearly all their time on multiply-and-add, so a TPU strips out general-purpose hardware and fills the chip with a grid of MAC units through which data flows like blood pumped by a heart.

:::tip Before you start
- What a GPU is and why it has thousands of cores: [GPGPUs](/docs/bits/mlso-madhusudhanan/session-3/gpgpus).
- Memory per parameter and why models are split across GPUs: [Memory, small models and parallelism](/docs/bits/mlso-madhusudhanan/session-1/memory-small-models-parallelism).
- Reading time: about 40 minutes, plus 5 minutes to run the code. After this chapter you can:
  - estimate the memory a model's weights need and pick a size for your hardware;
  - trace a 3 by 3 systolic array cycle by cycle and get the outputs;
  - say what each part of a TPU does and when a TPU beats a CPU or a GPU.
:::

:::note Source and status
- Class of Prof. Madhusudhanan B, 6 December 2026, with the deck `MLSO_Session_4.pptx`, slides 11 to 17.
- Five code blocks were run with Python 3.9.6 and numpy 2.0.2. Every number in the prose is printed by a block or stated on the slides. The timing block gives machine-dependent times, quoted as a range.
- The questions answered in this chapter (finance models, edge processors, quantum and neuromorphic computing, array size) were raised in class; they are written here as reader questions.
- Several figures given in class (power draws, training cluster size, qubit counts, data-centre counts) could not be confirmed. Each is marked where it appears.
:::

## In 30 seconds

- A neural network layer is mostly $Y = XW + b$: multiply inputs by weights and add them up.
- Everyday example: a cashier who only ever multiplies price by quantity and keeps a running total. Make thousands of such cashiers and seat them in a grid.
- Analogy: a systolic array works like a heart. Data is pumped through the grid in rhythm, and each cell does one multiply-and-add per beat.
- The result: far more arithmetic per byte read from memory, at much lower power than a general CPU.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Tensor | An array with more than two dimensions | 128 matrices of 256 by 256 |
| MAC | Multiply-accumulate: `acc = acc + w * x` | $1.5 + (-1)(2) = -0.5$ |
| Systolic array | Grid of processing elements passing data to neighbours each clock | 256 by 256 in TPU v1 |
| Processing element (PE) | One cell of the grid; does one MAC per cycle | Holds the weight $w_{11}$ |
| Weight-stationary | Weights stay in the cells; inputs and sums move | Load $W$ once, stream many $x$ |
| MXU | Matrix multiply unit, the systolic array of a TPU | 65,536 MACs |
| HBM | High-bandwidth memory stacked next to the chip | 16 GB in TPU v2 |
| INT8 | 8-bit integer numbers | TPU v1 arithmetic |

## The big picture

```mermaid
flowchart LR
  H["Host CPU"] --> I["TPU interface"]
  I --> M["HBM<br/>weights and activations"]
  M --> X["MXU<br/>systolic array of MACs"]
  X --> V["Vector and scalar units<br/>activations, control"]
  V --> M
  X <--> N["Interconnect<br/>to other TPU devices"]
```

- Where to look: the MXU does the matrix work; everything else feeds it or finishes its results.

## Tensor Processing Units (TPU)

- After CPUs and GPUs, TPUs are the next architecture to understand. They will become more popular; it is only a question of time. NVIDIA is under pressure, and TPUs will slowly come into the picture.
- Hardware is changing fast. If you plan to buy a laptop, desktop or workstation for AI, waiting a year may be worth it: Intel and AMD are both working on new systems with more memory for AI, and Intel may launch in the first or second quarter.
  - Some slim systems with large unified memory are already on sale. With more memory you can go up to about a 70-billion-parameter model, which is good.

### Which model size is worth running?

- A dream setup runs a model of about 120 billion parameters, which can do very good deep reasoning. That is optimisation rather than parallelisation, but it belongs to this course.
- What a 120-billion-parameter model does can often be squeezed into a 30-billion-parameter model with about as good (or as bad) results. Today about 30 billion parameters is a sweet spot.
- The next level, reasoning close to the large commercial assistants, needs models of about 600 billion parameters.
  - These are expensive to run. Even at 4-bit precision (FP4), 600 billion parameters need 300 GB of GPU memory for the weights alone.
  - That is at least four 80 GB H100s for the weights, and more in practice (6 to 8) for the key-value cache and activations.

:::note Correction
- The garbled phrases "30 million" and "70 million" parameters mean 30 billion and 70 billion: the surrounding sentences compare 13, 26, 30, 120 and 600 billion parameter models.
:::

### A TPU in one sentence

- A Tensor Processing Unit (TPU) is an AI accelerator developed by Google. It has existed since 2015, which shows how far ahead Google was thinking.

### A reader question: what size of model for a finance assistant?

- Models of 24 to 30 billion parameters can do remarkable work. For someone new to the field, 24 to 30 billion is sufficient.
- The use case decides. To read trial balances in financial documents, 13 billion parameters is sufficient and 26 billion is overkill.
  - A 26-billion-parameter model gives good results immediately. A 13-billion-parameter model needs more tweaking.
  - Expect two components: retrieval (RAG, which looks up the right documents) and fine-tuning, usually some supervised fine-tuning.
- Hardware decides too. If your organisation gives you GPUs, start at about 30 billion. If you buy a gaming laptop or workstation, start at 13 billion.
- Training from scratch (pre-training) a 30-billion-parameter model is not possible on a laptop; it needs a cluster of the order of a hundred H100s or more.

:::warning Not verified
- The figure of about 128 H100s for pre-training a 30-billion-parameter model was given in class and was not checked. The real number depends on the token count, the time budget and the parallelism used.
:::

- Why not train from scratch? An analogy:
  - Do not raise a child: teaching it language, the number system and then a whole commerce degree takes years.
  - Take a doctor instead. The doctor is an open-weight model from Hugging Face. If you build it for your organisation, check that the licence allows it (Apache or MIT, for example) and download the weights.
  - The doctor knows medicine, not finance. Make it "forget" the specialist years and bring it back to a school-leaver's level, then retrain it on commerce books. Open models such as Qwen are a good starting point.
  - This continual post-training teaches debit, credit, balance sheets and trial balances. Afterwards it answers accounting questions better than the general model.
  - In India there are two sets of accounting standards. Train on both, or start with one. Once trained, the model can pull the right part from manuals and documents when asked.
- What fits on an M2 Max with 32 GB of memory? A 26-billion-parameter model will not; a 13 or 15 billion model will. Even easier: start with 7 billion. That is a good place to experiment, and to fail safely.

The first code block checks these sizes with the rule "parameters times bits per weight, divided by 8".

```python
import math

def weights_gb(params_billion, bits):
    return params_billion * bits / 8

rows = [("7B", 7, 16), ("13B", 13, 16), ("26B", 26, 16), ("26B", 26, 8), ("30B", 30, 4), ("120B", 120, 4), ("600B", 600, 4)]
for name, p, bits in rows:
    gb = weights_gb(p, bits)
    print(f"{name:>5} at {bits:>2}-bit: {gb:6.1f} GB of weights, fits 32 GB: {gb <= 32}, 80 GB GPUs for weights alone: {math.ceil(gb / 80)}")
```

Output:

```text
   7B at 16-bit:   14.0 GB of weights, fits 32 GB: True, 80 GB GPUs for weights alone: 1
  13B at 16-bit:   26.0 GB of weights, fits 32 GB: True, 80 GB GPUs for weights alone: 1
  26B at 16-bit:   52.0 GB of weights, fits 32 GB: False, 80 GB GPUs for weights alone: 1
  26B at  8-bit:   26.0 GB of weights, fits 32 GB: True, 80 GB GPUs for weights alone: 1
  30B at  4-bit:   15.0 GB of weights, fits 32 GB: True, 80 GB GPUs for weights alone: 1
 120B at  4-bit:   60.0 GB of weights, fits 32 GB: False, 80 GB GPUs for weights alone: 1
 600B at  4-bit:  300.0 GB of weights, fits 32 GB: False, 80 GB GPUs for weights alone: 4
```

**Reading the output.**

- A 26-billion model in 16-bit needs 52 GB, so it does not fit 32 GB; a 13-billion model needs 26 GB and does, which matches the advice above.
- 600 billion at 4-bit is 300 GB: four 80 GB GPUs just to hold the weights.
- The 13-billion line leaves only 6 GB of a 32 GB machine for everything else, which is why 7 billion is the easy start.
- This counts weights only. If you see "fits" and still run out of memory, the key-value cache and activations are the cause.

**Line by line.**

- `params_billion * bits / 8` gives gigabytes, because one billion bytes is one gigabyte.
- `math.ceil(gb / 80)` rounds up to whole GPUs.

## What Is a TPU?

- A TPU is an AI accelerator designed to work efficiently on tensors.
- What is a tensor? A matrix has two dimensions. Anything with more than two dimensions is a tensor.
  - $256 \times 256 \times 128$ means 128 matrices, each 256 by 256. That depth is what you see in a convolutional neural network.
  - A tensor is $X \times Y \times Z$ (or more dimensions). A TPU is optimised for tensor operations and also handles plain matrices.
- What is the advantage? A TPU mainly does two things: multiply and add.
- A neural network layer is

$$Y = XW + b$$

- In words: the output is the input times the weights, plus a bias. $X$ is the input tensor, $W$ the weight matrix, $b$ the bias (how far the result is shifted from the origin) and $Y$ the output.

### A reader question: can edge AI run on an ARM processor?

- Yes. Edge devices do not have to use special chips; ARM processors can run models, and Intel is also bringing out edge devices.
- Tools such as TensorFlow Lite and ONNX make this fairly straightforward.

### The MAC unit

<Infographic
  src="/img/bits-mlso-m/s5-tpu-one-mac-unit.png"
  alt="One MAC unit: inputs x and w go into a multiplier, the product into an adder, and the sum into an accumulator that feeds back into the adder."
  caption="Where to look: 1. the multiply then the add. 2. the red feedback line from the accumulator: acc becomes acc plus w times x each cycle."
/>

- A TPU is built around the MAC unit. MAC stands for multiply and accumulate.
- Why? Take $Y = XW + b$ and drop the bias. What remains is weight times value: $\mathbf{w}^\top \mathbf{x}$.
- A neuron with inputs $x_1$ and $x_2$, joined by weights $w_1$ and $w_2$, computes a sum:

$$y = \mathbf{w}^{\top}\mathbf{x} = x_1 w_1 + x_2 w_2$$

- In words: multiply each input by its weight and add the products. The adding is the accumulate.
- Networks do this not billions but trillions of times.
- CPUs handle broad workloads. GPUs add parallelism. A TPU is deliberately elementary: it mainly multiplies and accumulates, using a special grid called a systolic array.

### Worked example, step by step

Take $\mathbf{x} = (3, 2)$ and $\mathbf{w} = (0.5, -1)$.

1. Start with the accumulator at 0.
2. First MAC: $0 + 0.5 \times 3 = 1.5$.
3. Second MAC: $1.5 + (-1) \times 2 = -0.5$.
4. The dot product is $-0.5$. A dot product of length $n$ takes $n$ MACs.

```python
x = [3.0, 2.0]
w = [0.5, -1.0]
acc = 0.0
for xi, wi in zip(x, w):
    acc = acc + wi * xi
    print(f"MAC: acc += {wi} * {xi} -> {acc}")
print("dot product w.x =", acc)
```

Output:

```text
MAC: acc += 0.5 * 3.0 -> 1.5
MAC: acc += -1.0 * 2.0 -> -0.5
dot product w.x = -0.5
```

**Reading the output.**

- Each line is one MAC; the accumulator goes 1.5 then $-0.5$, the hand numbers.
- If the last line printed $-2.0$, the accumulator was being overwritten instead of added to.

**Line by line.**

- `acc = acc + wi * xi` is the whole job of one MAC unit.

### MACs per Clock Cycle (Peak)

<Infographic
  src="/img/bits-mlso-m/s5-tpu-macs-per-clock.png"
  alt="Bars of peak MACs per clock: 32 FP32 for a CPU core, 16,896 FP32 for an H100 GPU, 65,536 INT8 for the TPU v1 matrix unit."
  caption="Where to look: 1. the CPU core's 32. 2. the H100's 16,896. 3. TPU v1's 65,536 in INT8; precisions differ, so compare orders of magnitude only."
/>

- A popular CPU has about 32 cores (or 64 threads).
- An H100 GPU has 16,896 FP32 CUDA cores.
- TPU v1 had 65,536 MAC units, but designed for one specific task, and in INT8 (8-bit integers).

<Infographic
  src="/img/bits-mlso/s4-tpu-peak-compute-per-chip.png"
  alt="Log-scale bars of peak compute per chip for TPU generations v1 to 8i, coloured by precision from INT8 to FP4."
  caption="Where to look: 1. the bars climb by orders of magnitude. 2. the colour changes from INT8 to BF16, FP8 and FP4. 3. compare only same-colour bars."
/>

:::note Correction
- The core counts were garbled. The H100 has 16,896 FP32 CUDA cores (not 68,896), and TPU v1 has 65,536 MAC units ($256 \times 256$). The slide compares 32 FP32 MACs per clock for one AVX-512 CPU core, 16,896 for the H100 and 65,536 INT8 for TPU v1; precisions differ, so compare orders of magnitude only.
:::

## Why Was the TPU Developed?

- Google worked at very large scale and was among the first to understand what scale means.
- Take any model, for example speech recognition. Deploying it to millions of users raises engineering challenges of its own.
- Every voice search needs a neural network computation. The model is already trained, so this is inference: give the input, multiply, add and get the output.
- Around 2013, Google estimated that if users spoke to voice search for only a few minutes a day, serving it on CPUs would have needed its data centres doubled.

:::warning Not verified
- Data-centre counts such as "100,000 to 500,000 CPUs" were mentioned in class and could not be confirmed. The doubling estimate is the one reported in Jouppi et al. (2017), cited on the slide.
:::

- This was an infrastructure, energy and economic problem, not an algorithmic one. The cause is the cost of matrix multiplication.

### Worked example: one layer

<Infographic
  src="/img/bits-mlso-m/s5-tpu-one-layer-workload.png"
  alt="Chain from one product of 10^9 MACs, times 50 layers giving 5 times 10^10, times 1,000 inputs per second giving 5 times 10^13 MACs per second."
  caption="Where to look: 1. one matrix product is 10^9 MACs. 2. 50 layers multiply it. 3. 1,000 inputs per second reach about 100 TOPS, a whole TPU v1."
/>

1. Take a $1000 \times 1000$ input and a $1000 \times 1000$ weight matrix, which is extremely common.
2. The output has $10^3 \times 10^3 = 10^6$ elements, each a dot product of 1000 MACs.
3. Total: $1000 \times 1000 \times 1000 = 10^9$, one billion multiplications for one matrix product. CPUs fail miserably at this volume.
4. A network with 50 layers repeats it 50 times: $5 \times 10^{10}$ MACs per input.

$$Y_{ij} = \sum_{k} X_{ik} W_{kj}$$

- In words: each output element is row $i$ of $X$ times column $j$ of $W$, the same $k$ MACs for every element.

### Worked example: a 7-billion-parameter model

1. A 7-billion-parameter model needs about two operations per parameter per token: about 14 billion operations per token.
2. Generating 10,000 tokens: $1.4 \times 10^{10} \times 10^4 = 1.4 \times 10^{14}$, about 140 trillion operations.
3. CPUs use vector instructions such as Intel's AVX to speed this up, but the count stays enormous.
4. Spread over 2, 4 or 8 nodes, the bandwidth between them becomes the challenge.

- Moving data is costly in time and effort as well. Transferring about 20 TB between two organisations can take a team a whole weekend. The same data can then serve for fine-tuning.

The next block counts these workloads and compares them with the TPU v1 peak.

```python
macs_one_product = 1000 * 1000 * 1000
per_input = macs_one_product * 50
per_second = per_input * 1000
print(f"one 1000x1000 product: {macs_one_product:.0e} MACs")
print(f"50 layers: {per_input:.0e} MACs per input")
print(f"1000 inputs per second: {per_second:.0e} MAC/s = {2 * per_second / 1e12:.0f} T ops/s at 2 ops per MAC")
peak_v1 = 2 * 256 * 256 * 700e6
print(f"TPU v1 peak: 2 x 65,536 MACs x 700 MHz = {peak_v1 / 1e12:.2f} T ops/s")
ops_per_token = 2 * 7e9
print(f"7B model: {ops_per_token:.1e} ops per token, 10,000 tokens: {ops_per_token * 1e4:.1e} ops")
```

Output:

```text
one 1000x1000 product: 1e+09 MACs
50 layers: 5e+10 MACs per input
1000 inputs per second: 5e+13 MAC/s = 100 T ops/s at 2 ops per MAC
TPU v1 peak: 2 x 65,536 MACs x 700 MHz = 91.75 T ops/s
7B model: 1.4e+10 ops per token, 10,000 tokens: 1.4e+14 ops
```

**Reading the output.**

- Serving 1000 inputs per second through 50 such layers needs 100 T ops/s sustained: about a whole TPU v1 (91.75 T ops/s peak).
- 140 trillion operations for 10,000 tokens of a 7-billion model is why CPUs struggle.
- If the peak printed 45.9, the factor 2 (one multiply plus one add per MAC) was left out.

**Line by line.**

- `2 * 256 * 256 * 700e6` is two operations per MAC, times the MAC count, times the clock rate.

## Why Specialized Hardware?

<Infographic
  src="/img/bits-mlso-m/s5-tpu-matrix-row-column.png"
  alt="Grids for X, W and Y: a highlighted row of X times a highlighted column of W gives one highlighted element of Y."
  caption="Where to look: 1. the blue row of X. 2. the blue column of W. 3. the single red element of Y they produce: the same k MACs for every element."
/>

- A horizontal row times a vertical column gives one value. That is all the hardware has to do.
- So the hardware does not need to be intelligent. It only needs to multiply and accumulate.
- Making something simple pays off: on Google's production inference, TPU v1 was on average 15 to 30 times faster than the CPUs and GPUs of its time, with 30 to 80 times better performance per watt. Today the TPU line is at its eighth generation.

:::warning Not verified
- Power figures quoted in class (about 500 W for an H100, about 300 W for another GPU, about 200 W for a TPU) are rough and depend on the model and form factor. TPU v1's design power was 75 W, from the slides.
:::

- A TPU calls its on-chip memory a buffer, where a CPU calls it a cache. Because the parallelism is massive and regular, the control logic is very small: about 2% of TPU v1's die.
- For repetitive MAC work, matrix engines are the way to go. Recent GPUs include such units too (NVIDIA calls them Tensor Cores).

<Infographic
  src="/img/bits-mlso-m/s5-tpu-chip-area.png"
  alt="Conceptual bars: a CPU core spends its area on control logic, caches and a few ALUs; TPU v1 spends it on buffers and a MAC array."
  caption="Where to look: 1. the grey control block that dominates the CPU. 2. the red MAC array that dominates TPU v1. 3. not to scale: TPU v1's control logic is about 2% of its die."
/>

## The Systolic Array

<Infographic
  src="/img/bits-mlso-m/s5-tpu-systolic-3x3.png"
  alt="A 3 by 3 grid of processing elements holding weights w11 to w33; inputs x1 to x3 enter from the left and outputs y1 to y3 leave at the bottom."
  caption="Where to look: 1. inputs move right along each row (blue). 2. partial sums move down each column (red). 3. outputs y1 to y3 exit the bottom row."
/>

- The heart of a TPU is the systolic array, a grid of processing elements.
- Version 1 used a 256 by 256 grid.
- Smaller arrays are used too, for example a 32 by 32 systolic array added beside a RISC-V processor core. Larger is faster, but chip design and fabrication bring their own challenges.
- How it works:
  - each processing element holds a weight that stays in place;
  - inputs flow in from the left, one element per clock cycle;
  - each element multiplies its input by its weight (for example $x_1 w_{11}$) and adds the partial sum from above;
  - partial sums flow down; finished dot products leave at the bottom.

:::note Correction
- In a systolic array each processing element talks only to its neighbours (right and below), not to every other element. That local wiring is what lets the grid grow to 256 by 256.
:::

### Worked example, step by step

Take a 3 by 3 array with weights $W = \begin{pmatrix}1&2&3\\4&5&6\\7&8&9\end{pmatrix}$ and input $\mathbf{x} = (1, 2, 3)$. Row $i$ holds row $i$ of $W$ and receives $x_i$; cell $(i, j)$ fires at cycle $i + j$.

1. Cycle 0: cell (0,0) computes $1 \times 1 = 1$.
2. Cycle 1: cell (0,1) computes $2 \times 1 = 2$; cell (1,0) adds $4 \times 2 = 8$ to the 1 from above: 9.
3. Cycle 2: cells (0,2), (1,1), (2,0) give $3$, $2 + 10 = 12$ and $9 + 21 = 30$.
4. Cycle 3: (1,2) gives $3 + 12 = 15$; (2,1) gives $12 + 24 = 36$.
5. Cycle 4: (2,2) gives $15 + 27 = 42$.
6. The bottom row outputs $(30, 36, 42)$ after $2n - 1 = 5$ cycles, using 9 MACs.

```python
W = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
x = [1, 2, 3]
n = len(x)
partial = [[0] * n for _ in range(n)]
fires = []
for cycle in range(2 * n - 1):
    for i in range(n):
        j = cycle - i
        if 0 <= j < n:
            above = partial[i - 1][j] if i > 0 else 0
            partial[i][j] = above + W[i][j] * x[i]
            fires.append((cycle, i, j, partial[i][j]))
for cycle, i, j, v in fires:
    print(f"cycle {cycle}: PE({i},{j}) adds w={W[i][j]} * x{i+1}={x[i]} -> partial sum {v}")
y = partial[n - 1]
print("outputs at the bottom row:", y)
print("check with plain loops:", [sum(W[i][j] * x[i] for i in range(n)) for j in range(n)])
print("cycles used:", 2 * n - 1, "MACs done:", len(fires))
```

Output:

```text
cycle 0: PE(0,0) adds w=1 * x1=1 -> partial sum 1
cycle 1: PE(0,1) adds w=2 * x1=1 -> partial sum 2
cycle 1: PE(1,0) adds w=4 * x2=2 -> partial sum 9
cycle 2: PE(0,2) adds w=3 * x1=1 -> partial sum 3
cycle 2: PE(1,1) adds w=5 * x2=2 -> partial sum 12
cycle 2: PE(2,0) adds w=7 * x3=3 -> partial sum 30
cycle 3: PE(1,2) adds w=6 * x2=2 -> partial sum 15
cycle 3: PE(2,1) adds w=8 * x3=3 -> partial sum 36
cycle 4: PE(2,2) adds w=9 * x3=3 -> partial sum 42
outputs at the bottom row: [30, 36, 42]
check with plain loops: [30, 36, 42]
cycles used: 5 MACs done: 9
```

**Reading the output.**

- Each line is one MAC in one processing element; up to three fire in the same cycle (the anti-diagonal).
- The bottom row gives 30, 36 and 42, and the plain loops agree.
- With one input vector, only 9 MACs happen in 5 cycles of a 9-cell grid. The array is full only when many input vectors stream in back to back, which is why TPUs want large batches.

**Line by line.**

- `j = cycle - i` picks the cell that fires in row $i$ at this cycle: the skew that delays row $i$ by $i$ cycles.
- `above + W[i][j] * x[i]` is the partial sum flowing down plus this cell's MAC.

<MlsoSystolicLab />

**What each control does.**

- Play, Step, Reset: advance the array one clock cycle at a time.
- The table view lists each output as its dot product.

**Try it yourself.**

1. Press Step once. Only the top-left cell is lit: cycle 0, partial sum 1, the first line of the printout.
2. Step to cycle 2. Three cells fire together on the anti-diagonal, and the bottom-left cell holds 30, the first output.
3. Step to the end (cycle 4). The bottom row reads 30, 36, 42; count the cycles: 5, which is $2n - 1$ for $n = 3$.

### A reader question: what about a chip for automobiles?

- For an automotive design, look at the systolic array inside the candidate ARM-based processor.
- Building such a chip takes time. Fabrication takes about six months and is expensive: after the design is sent for fabrication ("tape-out"), the chip is packaged, mounted on a board, tested and given drivers. It is building the whole system from scratch.

## TPU Architecture

- A TPU has processing elements that multiply and accumulate.
- It has a matrix multiply unit (MXU), whose many MACs are the processing elements.
- It has a vector processing unit. Why? Embedding vectors have sizes such as 768, 1024 or 2048, and element-wise work on them (additions, activation functions) is vector work.
- It has a scalar unit for single values, control and address calculation.
- It has high-bandwidth memory (HBM), which pushes weights and activations into the MXU.
- An interconnect links several TPU devices, each with its own compute and memory.

| Component | Primary function |
| --- | --- |
| Processing elements | Multiplications and additions in parallel |
| Matrix multiply unit (MXU) | Large matrix and tensor products with many simultaneous MACs |
| Vector processing unit | Element-wise work: addition, multiplication, activation functions |
| Scalar unit | Individual values, control, address calculation |
| Memory hierarchy | Weights, inputs, activations and intermediate results |
| Interconnect | High-speed links between TPU devices for tensors and gradients |

- A design can also skip HBM and use cheaper DDR4.
  - The first transfer is then slow. For inference that is acceptable: once the weights are in the processing elements they stay there, and only inputs flow.
- A host CPU is needed as well: it issues programs and input data through the TPU interface. In custom boards the host CPU often comes from a CPU vendor, and the accelerator board is attached to it.

<Infographic
  src="/img/bits-mlso-m/s5-tpu-architecture.png"
  alt="Host CPU feeds the TPU interface, which feeds HBM, the MXU systolic array and the vector and scalar units, all joined by a TPU interconnect to further TPU devices."
  caption="Where to look: 1. the MXU in the middle does the matrix work. 2. HBM feeds it from the left. 3. the interconnect links TPU devices 1 to 3."
/>

## TPU vs Traditional Processors

| Feature | CPU | GPU | TPU |
| --- | --- | --- | --- |
| Primary purpose | General computing | Parallel computing | AI and ML acceleration |
| Design philosophy | General-purpose | Massively parallel | Domain-specific |
| Matrix operations | Good | Excellent | Excellent |
| Control-flow workloads | Excellent | Moderate | Limited |
| Flexibility | Very high | High | More specialised |
| Energy efficiency for AI | Lower | High | Very high for supported workloads |

- A TPU is an ML accelerator. It is domain-specific.
- A GPU is massively parallel and general enough for other jobs, such as video editing.
- For matrix operations GPUs are very good. CPUs can do them, but the energy cost is high.
- The CPU remains the ultimate in flexibility. Its energy efficiency for AI is lower, and so is the throughput you can get from it.
- Systolic arrays are the way forward. For an automotive design: first check the list of ARM processors approved for automotive use, then the size of the systolic array (32 by 32, 64 by 64, 128 by 128; larger is better).

:::note Correction
- The garbled phrase "CPU becomes domain specific" refers to the TPU: the TPU is the domain-specific design, the GPU the massively parallel one, and the CPU the general-purpose one.
:::

## Questions after the break

### Does the design depend on training or inference?

- Yes. The architecture depends on whether you train or serve. TPUs, at least the older ones, were built for inference.
- The bottleneck is memory: the communication between memory and the compute units.

### Is quantum computing an extended TPU?

- No. Quantum computing is unrelated. It uses qubits, which can hold a superposition of states, not bits.
- Practical quantum computers are still small. Room-temperature machines with a handful of qubits exist in research.

:::warning Not verified
- The qubit counts mentioned in class (8 qubits at room temperature, a company in Germany with 4) were not checked and are not used elsewhere in these notes.
:::

- Besides quantum computing there is neuromorphic computing, which aims to cut the cost of inference.
  - The cost of inference comes from the model weights and, at a lower level, from compute and energy.
  - Neuromorphic chips use spiking neural networks: only the neurons (and weights) that need to fire, fire.
  - Experiments have produced tokens at about 2.7 to 2.9 W. Compare a data-centre GPU at hundreds of watts.

:::warning Not verified
- The 2.7 to 2.9 W figure and the "550 W" for an H100 were given in class and not checked. H100 power depends on the form factor.
:::

- The worry most people have about quantum computing is cryptography. Once large quantum computers exist, current public-key algorithms could break; that is why post-quantum cryptography matters, and why AI security and cybersecurity are worth learning.

:::note Correction
- Quantum attacks threaten public-key schemes such as RSA and elliptic curves (Shor's algorithm). AES-256 is not expected to "go for a toss": Grover's algorithm only halves its effective key length, leaving 128-bit security.
:::

### Is a TPU just MACs?

- It is MACs, but also how you feed the data, how you get the output out, where you store it and which memory you use (HBM or system RAM).
- A 256 by 256 array holds more weights at once. With a 32 by 32 array you must unload and reload new weights more often, which adds latency.

## Code you can run

Timing makes the case for matrix hardware. This block multiplies two 120 by 120 matrices with plain Python loops and with numpy, which calls an optimised matrix library.

```python
import time
import numpy as np

rng = np.random.default_rng(0)
n = 120
a = rng.standard_normal((n, n))
b = rng.standard_normal((n, n))
t0 = time.perf_counter()
c = [[sum(a[i, k] * b[k, j] for k in range(n)) for j in range(n)] for i in range(n)]
t_loop = time.perf_counter() - t0
with np.errstate(all="ignore"):
    d = a @ b
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        d = a @ b
        times.append(time.perf_counter() - t0)
t_blas = min(times)
print("same answer:", np.allclose(np.array(c), d))
print(f"MACs: {n**3:,}")
print(f"python loops: {t_loop:.3f} s   numpy matmul: {t_blas*1e3:.3f} ms   ratio about {t_loop / t_blas:,.0f}x")
```

Example output (times vary by machine):

```text
same answer: True
MACs: 1,728,000
python loops: 0.207 s   numpy matmul: 0.009 ms   ratio about 24,095x
```

**Reading the output.**

- Both give the same matrix, 1,728,000 MACs each.
- Three runs on one laptop gave 0.207 to 0.222 s for the loops, 0.009 ms for numpy, and ratios of about 23,700 to 24,500.
- The gap is the same story as CPU versus TPU at a smaller scale: hardware and libraries built for regular MACs win by orders of magnitude.
- If "same answer" is False, one of the index orders in the loop is wrong.

**Line by line.**

- `a @ b` hands the work to the optimised matrix library.
- `np.errstate(all="ignore")` hides spurious floating-point warnings that some macOS builds of numpy 2.0 print for matrix products; `allclose` confirms the result is correct.
- The first `a @ b` is a warm-up; the best of five timed runs is kept.

## Common mistakes

- Mistake: thinking a TPU is a faster CPU.
  - Why it feels right: both are chips that run programs.
  - Instead: a TPU is a MAC engine that needs a host CPU and runs only supported operations well.
- Mistake: counting only weights when choosing a model size.
  - Why it feels right: "13B at 16-bit is 26 GB, my GPU has 32 GB".
  - Instead: leave room for the key-value cache and activations; start smaller.
- Mistake: assuming each systolic cell talks to every other cell.
  - Why it feels right: the outputs depend on every input.
  - Instead: data moves only between neighbours, one step per cycle; that is why the grid scales.
- Mistake: comparing TPU and GPU numbers at different precisions.
  - Why it feels right: both are "operations per second".
  - Instead: compare INT8 with INT8, BF16 with BF16.

## Practice questions

:::note Added for this site
- There was no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> How many MACs does a dot product of length 256 need?</summary>

- 256: one multiply-accumulate per pair of elements.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> How many MAC units does a 128 by 128 systolic array have?</summary>

- $128 \times 128 = 16\,384$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A 2 by 2 array holds W = ((1, 2), (3, 4)) and receives x = (5, 6). What leaves the bottom row, and after how many cycles?</summary>

- Column 0: $1 \times 5 + 3 \times 6 = 23$. Column 1: $2 \times 5 + 4 \times 6 = 34$.
- $2n - 1 = 3$ cycles.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Peak of an array of 128 by 128 MACs at 1 GHz?</summary>

- $2 \times 16\,384 \times 10^9 = 3.28 \times 10^{13}$, about 32.8 T ops/s.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Will a 20-billion-parameter model in 16-bit fit a 32 GB machine?</summary>

- Weights: $20 \times 16 / 8 = 40$ GB. No.
- At 8-bit it is 20 GB, which fits with 12 GB to spare.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Why does a smaller systolic array add latency for large models?</summary>

- It holds fewer weights at once.
- The weights must be unloaded and reloaded from memory more often, and every reload waits on memory bandwidth.

</details>

## Go deeper

- N. P. Jouppi et al. (2017), "In-datacenter performance analysis of a tensor processing unit", and H. T. Kung (1982), "Why systolic architectures?": cited on the slides; not re-opened for these notes.
- The same deck taught by another lecturer: [Tensor processing units](/docs/bits/ml-system-optimization/session-4/tpu).

## Check yourself

- I can estimate weight memory from parameters and bits.
- I can say why a TPU is built around the MAC.
- I can trace a small systolic array and give its outputs and cycle count.
- I can list the parts of a TPU and what each does.

## Where to go next

- Next: [TPU Generations, Terms and Edge TPUs](/docs/bits/mlso-madhusudhanan/session-5/tpu-generations).
- Related: [GPGPUs](/docs/bits/mlso-madhusudhanan/session-3/gpgpus).
