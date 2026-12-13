---
id: bits-mlsom-s6-data-parallel-sgd
title: "Data-Parallel Gradients, All-Reduce and Synchronous SGD"
sidebar_label: "5 · Data-parallel SGD"
sidebar_position: 5
slug: /bits/mlso-madhusudhanan/session-6/data-parallel-sgd
description: "Splitting a batch across processors, the parallel time of one iteration, parameter server against ring all-reduce with numbers, mini-batch SGD, batch size and the linear scaling rule, synchronous SGD with stragglers, and three ways to cut communication."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';
import MlsomRingPsLab from '@site/src/components/viz/MlsomRingPsLab';

**In one line.** A gradient is a sum, so splitting the samples across processors is exact; what limits the speed is the all-reduce that joins the pieces, and three tricks (overlap it, shrink it, do it less often) fight that cost.

:::tip Before you start
- The α-β message cost and the ring: [Scaling Clusters](/docs/bits/mlso-madhusudhanan/session-5/clusters-and-scaling).
- Gradient descent and the learning rate: [Gradient Descent and the Learning Rate](/docs/bits/mlso-madhusudhanan/session-6/gradient-descent-learning-rate).
- Reading time: about 50 minutes, plus 3 minutes to run the code. After this chapter you can:
  - split a batch across processors and show the result equals the serial gradient;
  - compute the time of one parallel iteration and its communication share;
  - compare a parameter server with a ring for a given message size;
  - choose a batch size and scale the learning rate with it;
  - pick between overlap, compression and local SGD for a communication-bound step.
:::

:::note Source and status
- Class of Prof. Madhusudhanan B, 12 December 2026, with the deck `MLSO_Session_6.pptx`. The class ended while asynchronous SGD was being introduced; that topic continues in [Session 7](/docs/bits/mlso-madhusudhanan/session-7/async-sgd-critical-batch).
- Four code blocks were run with Python 3.9.6 and numpy 1.26.4. The lab was type-checked and its numbers were checked against block 2.
- The cluster numbers (50 GB/s links, 10 GB/s effective bandwidth, 0.3 s of compute) are the deck's assumed illustration values, not measurements.
- There was no quiz.
:::

## In 30 seconds

- To train on a batch of 1,024 samples with four processors, give each 256 samples. Each computes its own gradient, then they average.
- Everyday example: four clerks each add up a quarter of the day's receipts, then one person adds the four subtotals.
- Analogy: the clerks work alone, but the reporting costs time every period.
- Result: compute splits perfectly, the all-reduce does not shrink, so adding processors eventually buys nothing.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Data parallel | Each worker holds the whole model and a slice of the data | 4 workers, 256 samples each |
| SPMD | Same program, multiple data | Like SIMD, but for programs |
| All-reduce | Everyone sums everyone's gradient | Ring all-reduce |
| Parameter server | One central machine holds the weights | A star topology |
| Mini-batch | A small random group of samples | 1,024 |
| Straggler | The slowest worker | One worker 20% slow |
| Local SGD | Update locally, average the models now and then | Every $H$ steps |

## Data-Parallel Gradient Computation

- Can the gradient computation be data parallel? Yes. Take the first $N$ samples as data 1, split the rest as data 2, and so on.
- Convert the data into mini-batches. Say the batch size is 1,024 and it is distributed among four processes. Each one gets 256 samples.
- Each computes its forward propagation and its backward propagation.
- Then the results only have to be averaged. That is the reduce operation. After it, the update is done.
- This is the easiest, and one of the best, ways to parallelise the computation: distribute the data.
- It is also called SPMD, same program multiple data. It is similar to SIMD, single instruction multiple data, but the unit is a program instead of an instruction.

$$\nabla J(\theta) = \frac{1}{n} \sum_{p=1}^{P} \underbrace{\sum_{i \in D_p} \nabla L_i(\theta)}_{g_p}$$

- In words: each processor sums the gradients of its own samples, and the outer sum over processors is the all-reduce. The total is divided by $n$ once, at the end.

<Infographic
  src="/img/bits-mlso-m/s6-batch-on-four-processors.png"
  alt='A batch of 1,024 samples split into four shards of 256, each doing a forward and backward pass to give a local gradient, then an all-reduce that gives the same update on all four.'
  caption="Where to look: 1. four shards of 256 samples. 2. each makes a local gradient g1 to g4. 3. the all-reduce below joins them."
/>

```python
import numpy as np

rng = np.random.default_rng(0)
n, d = 1024, 5
x = rng.normal(size=(n, d))
y = x @ rng.normal(size=d) + 0.1 * rng.normal(size=n)
theta = rng.normal(size=d)


def local_sum(idx):
    xs, ys = x[idx], y[idx]
    return 2 * xs.T @ (xs @ theta - ys)


full = local_sum(np.arange(n)) / n
shards = np.array_split(np.arange(n), 4)
print("shard sizes:", [len(s) for s in shards])
reduced = sum(local_sum(s) for s in shards) / n
print("all-reduce of 4 local sums equals the full gradient:", bool(np.allclose(full, reduced)))

uneven = [np.arange(0, 100), np.arange(100, 400), np.arange(400, n)]
print("uneven shard sizes:", [len(s) for s in uneven])
exact = sum(local_sum(s) for s in uneven) / n
wrong = np.mean([local_sum(s) / len(s) for s in uneven], axis=0)
print("sum of local sums, divided by n once:  error", float(np.abs(exact - full).max()))
print("average of local averages (wrong):     error", round(float(np.abs(wrong - full).max()), 4))
```

Output:

```text
shard sizes: [256, 256, 256, 256]
all-reduce of 4 local sums equals the full gradient: True
uneven shard sizes: [100, 300, 624]
sum of local sums, divided by n once:  error 8.881784197001252e-15
average of local averages (wrong):     error 0.5271
```

**Reading the output.**

- Four shards of 256 samples give the same gradient as the serial computation: the regrouping is exact.
- Shards of 100, 300 and 624 samples also combine exactly when each local sum is added and the total is divided by $n$ once.
- Averaging the shards' local averages instead is wrong: the error is 0.53, because it over-weights the small shard.

**Line by line.**

- `local_sum` returns a sum, not a mean. That is what makes unequal shards safe.

## Parallel Time per Iteration

- What is the parallel time per iteration? There is a sequential component also.
- Double the number of GPUs, from 8 to 16. Will training become two times faster, with the training time reduced by 50%? The answer depends heavily on the communication component, not on the computation.
- Under a fixed workload each worker does less computation as more workers are added. But the gradient vector does not become smaller.
- The communication will eventually dominate.

$$T_{\mathrm{iter}}(P) = \frac{T_{\mathrm{grad}}}{P} + 2\,\frac{P-1}{P}\cdot\frac{m}{B}, \qquad r(P) = \frac{T_{\mathrm{grad}}/P}{2\,\frac{P-1}{P}\, m/B}$$

- In words: compute divides by $P$, and a ring all-reduce of an $m$-byte gradient over links of bandwidth $B$ is added. $r(P)$ is the compute-to-communication ratio, and $r < 1$ means the step is communication-bound.
- Small messages are latency-bound. Large messages are bandwidth-bound.
- This equation has no latency and no overlap. The latency for an all-reduce is negligible here.

### Worked example, step by step

Take a deep network with $T_{\mathrm{grad}} = 1$ s, a gradient of $m = 4$ GB and $B = 50$ GB/s.

1. $P = 4$: compute 0.25 s, all-reduce $2 \times \frac{3}{4} \times \frac{4}{50} = 0.12$ s, total 0.37 s, speedup 2.7.
2. $P = 16$: compute 0.0625 s, all-reduce 0.15 s, total 0.2125 s, speedup 4.71.
3. $P = 64$: compute 0.0156 s, all-reduce 0.1575 s, total 0.173 s, speedup 5.78. About 91% of each step is communication.
4. $r$ falls as $1/P$: the compute share shrinks, the all-reduce does not.
5. Contrast linear regression: 4,000 parameters give a microsecond-scale all-reduce, so compute dominates and the speedup is close to 16.

<Infographic
  src="/img/bits-mlso-m/s6-deep-net-step-time.png"
  alt='Stacked bars of time per iteration for P equal to 1, 4, 16 and 64 with blue compute shrinking and red all-reduce staying put, and speedups 1.0, 2.7, 4.7 and 5.8.'
  caption="Where to look: 1. the blue compute part halves with each step. 2. the red all-reduce part stays the same height. 3. at 64 the bar is almost all red."
/>

## Parameter Server or Ring All-Reduce

- Using a parameter server, the weights are held in one place and the management of the data becomes very easy.
- If the data is distributed, a star topology can be used where the parameter server is the centralised architecture. All the branches submit their data to the parameter server.
- Alternatively there is the ring architecture. Each has its own advantages.
- Communication model for the parameter server: $2GM/(SB)$, where $G$ is the number of workers, $S$ the number of shards, $M$ the message size and $B$ the bandwidth.
- For the ring: $2(G-1)M/(GB)$.

$$T_{\mathrm{PS}} = \frac{2\,G\,M}{S\,B}, \qquad T_{\mathrm{ring}} = \frac{2\,(G-1)\,M}{G\,B}$$

- In words: a parameter server's link must carry all $G$ gradients, so its time grows with $G$; a ring's link carries about $2M$ whatever $G$ is.

### Worked example, step by step

Message $M = 400$ MB, $G = 32$ workers, effective bandwidth $B = 10$ GB/s.

1. Ring: $2 \times 31 \times 0.4\ \text{GB} / (32 \times 10\ \text{GB/s}) = 0.0775$ s, about 0.078 s.
2. Parameter server with one shard: $2 \times 32 \times 0.4 / 10 = 2.56$ s.
3. With 8 shards: 0.32 s. With 32 shards: 0.08 s.
4. As the number of shards increases, the parameter server behaves like the ring.
5. Typically the ring is about 30 times faster than a single server (here $2.56 / 0.0775 = 33$).

<Infographic
  src="/img/bits-mlso-m/s6-star-vs-ring.png"
  alt='A star with a parameter server in the centre connected to six workers, and a ring where six workers connect only to their neighbours.'
  caption="Where to look: 1. in the star, all traffic meets at one box. 2. in the ring, each link carries only its neighbour's chunk."
/>

<Infographic
  src="/img/bits-mlso-m/s6-ps-vs-ring-time.png"
  alt='Horizontal bars: ring 0.078 seconds, parameter server with one shard 2.56 seconds, with 8 shards 0.32 seconds, with 32 shards 0.08 seconds.'
  caption="Where to look: 1. the green ring bar is tiny. 2. the red one-shard bar is 33 times longer. 3. only 32 shards matches the ring."
/>

<MlsomRingPsLab />

**What each control does.**

- workers G: how many machines combine a gradient.
- gradient size (MB): the message every worker must contribute.
- bandwidth (GB/s): the effective link speed.

**Try it yourself.**

1. Leave the defaults. The ring takes 0.078 s and one parameter-server shard 2.56 s: 33 times as long.
2. Raise the workers from 32 to 128. The ring barely moves (0.079 s) while the server climbs to 10.24 s, because the server link carries all $G$ gradients.
3. Return to 32 workers and compare the bar for S = 32 with the ring: the two are equal, because 32 shards give each worker its own server link.

```python
def t_iter(p, t_grad=1.0, m_gb=4.0, bw=50.0):
    compute = t_grad / p
    comm = 2 * (p - 1) / p * m_gb / bw
    return compute, comm


print("deep net: Tgrad = 1 s, m = 4 GB, B = 50 GB/s")
for p in (1, 4, 16, 64):
    c, k = t_iter(p)
    total = c + k
    print(f"P = {p:>2}: compute {c:.4f} s + all-reduce {k:.4f} s = {total:.4f} s, speedup {1 / total:.2f}, {k / total:.0%} communication")
print("linear regression: Tgrad = 0.4 s on 16 processors, compute per processor", 0.4 / 16, "s")

g, m, bw = 32, 0.4, 10.0
ring = 2 * (g - 1) * m / (g * bw)
print(f"\nring, G = {g}, m = 400 MB, B = 10 GB/s: {ring:.4f} s")
for s in (1, 8, 32):
    ps = 2 * g * m / (s * bw)
    print(f"parameter server, S = {s:>2}: {ps:.2f} s  ({ps / ring:.0f}x the ring)")
```

Output:

```text
deep net: Tgrad = 1 s, m = 4 GB, B = 50 GB/s
P =  1: compute 1.0000 s + all-reduce 0.0000 s = 1.0000 s, speedup 1.00, 0% communication
P =  4: compute 0.2500 s + all-reduce 0.1200 s = 0.3700 s, speedup 2.70, 32% communication
P = 16: compute 0.0625 s + all-reduce 0.1500 s = 0.2125 s, speedup 4.71, 71% communication
P = 64: compute 0.0156 s + all-reduce 0.1575 s = 0.1731 s, speedup 5.78, 91% communication
linear regression: Tgrad = 0.4 s on 16 processors, compute per processor 0.025 s

ring, G = 32, m = 400 MB, B = 10 GB/s: 0.0775 s
parameter server, S =  1: 2.56 s  (33x the ring)
parameter server, S =  8: 0.32 s  (4x the ring)
parameter server, S = 32: 0.08 s  (1x the ring)
```

**Reading the output.**

- The deep-net rows reproduce the worked example: the speedup stalls at 5.78 with 91% of the step in communication.
- Ring 0.0775 s, server 2.56 s, 0.32 s and 0.08 s reproduce the class numbers. The server with 32 shards is exactly as fast as the ring.
- If the ring time grew with $G$, the $(G-1)/G$ factor would have been dropped.

**Line by line.**

- `2 * (p - 1) / p * m_gb / bw` is the ring cost as bandwidth only.

:::note From the slides
- A parameter server still wins for sparse models, such as embedding tables: workers push only the rows they touched, so traffic follows the non-zeros. The ring is the default for dense gradients.
- Strong against weak scaling: with a fixed batch $T_{\mathrm{grad}}/P$ shrinks while the all-reduce does not, so $r(P)$ falls as $1/P$. Growing the batch with $P$ keeps $r(P)$ roughly fixed.
:::

## From Full Gradient to Stochastic Gradient

- Some of these problems of gradient descent are reduced by stochastic gradient descent.
- Full-batch gradient descent uses every sample before every parameter update.
- Do we really need all this huge amount of training data to know the direction of improvement? Not necessarily. A representative subset might still provide the direction. That is where stochastic gradient descent comes in.
- Traditionally, the classical SGD used only one sample. In modern training environments mini-batches are used for the update.

$$\theta_{t+1} = \theta_t - \eta\,\frac{1}{|B|} \sum_{i \in B} \nabla L_i(\theta_t), \qquad \mathbb{E}[g_B] = \nabla J(\theta), \qquad \mathrm{Var}[g_B] \approx \frac{\sigma^{2}}{|B|}$$

- In words: the mini-batch gradient is unbiased, meaning right on average, and its noise falls as one over the batch size. $\eta$ is the learning rate and $\sigma^{2}$ is the variance of one sample's gradient.
- The exact variance is $\sigma^{2}(N - |B|)/(|B|\,(N-1))$. When $|B| = N$ the variance is 0.

<Infographic
  src="/img/bits-mlso-m/s6-noise-vs-batch.png"
  alt='A falling curve of gradient noise divided by sigma against mini-batch size on a log axis, one at batch size 1 and one sixteenth at batch size 256.'
  caption="Where to look: 1. the curve falls fast at first. 2. at 256 the noise is sigma over 16 for 256 times the compute. 3. beyond that it flattens: diminishing returns."
/>

<Infographic
  src="/img/bits-mlso-m/s6-minibatch-scatter.png"
  alt='Three scatter plots of 150 gradient estimates from batches of 1, 32 and 1024 samples around a red star marking the true gradient; the cloud shrinks from spread 3.00 to 0.53 to 0.09.'
  caption="Where to look: 1. the star is the true full gradient. 2. batch 1 scatters widely. 3. batch 1024 sits almost on the star."
/>

```python
import math

import numpy as np

rng = np.random.default_rng(1)
n = 100_000
x = rng.normal(size=(n, 4))
true = np.array([1.0, -2.0, 0.5, 3.0])
y = x @ true + rng.normal(0, 2.0, n)
theta = np.zeros(4)
per_sample = 2 * x * (x @ theta - y)[:, None]
full = per_sample.mean(axis=0)
sigma = per_sample.std(axis=0).mean()
print("full gradient:", full.round(2), " one-sample std:", round(float(sigma), 2))

for b in (1, 32, 1024):
    est = np.array([per_sample[rng.integers(0, n, b)].mean(axis=0) for _ in range(2000)])
    print(f"B = {b:>4}: mean of estimates {est.mean(axis=0).round(2)} (unbiased), spread {est.std(axis=0).mean():.3f}, sigma/sqrt(B) = {sigma / math.sqrt(b):.3f}")
print("B = n:", n, "variance factor (n - B)/(n - 1) =", (n - n) / (n - 1))

print("steps per epoch for n = 1,281,167:", {b: math.ceil(1281167 / b) for b in (32, 256, 8192)})
b0, eta0 = 256, 0.1
print("linear scaling rule from B0 = 256, eta0 = 0.1:", {b: round(eta0 * b / b0, 3) for b in (256, 1024, 8192)})
```

Output:

```text
full gradient: [-2.01  4.02 -1.   -6.  ]  one-sample std: 9.32
B =    1: mean of estimates [-1.89  4.3  -1.04 -6.  ] (unbiased), spread 9.428, sigma/sqrt(B) = 9.324
B =   32: mean of estimates [-2.01  3.92 -0.93 -5.94] (unbiased), spread 1.632, sigma/sqrt(B) = 1.648
B = 1024: mean of estimates [-2.01  4.02 -0.99 -6.01] (unbiased), spread 0.289, sigma/sqrt(B) = 0.291
B = n: 100000 variance factor (n - B)/(n - 1) = 0.0
steps per epoch for n = 1,281,167: {32: 40037, 256: 5005, 8192: 157}
linear scaling rule from B0 = 256, eta0 = 0.1: {256: 0.1, 1024: 0.4, 8192: 3.2}
```

**Reading the output.**

- The mean of the estimates matches the full gradient for every batch size: the estimate is unbiased.
- The spread follows $\sigma/\sqrt{B}$: 9.43 against 9.32, 1.63 against 1.65, and 0.289 against 0.291. Four times the batch halves the noise.
- Steps per epoch for $n = 1{,}281{,}167$ are 40,037, 5,005 and 157 for batches of 32, 256 and 8,192.

**Line by line.**

- `per_sample` keeps one gradient per sample, so the batch estimate is a mean over randomly chosen rows.

## Choosing the Batch Size

- Larger batches expose more independent work, and they allow the GPU to do larger matrix operations efficiently.
- When the batch size is large, the gradient noise is also reduced.
- But this has a challenge: it reduces the number of optimiser updates per epoch. The number of steps per epoch is $N/B$.
- So the batch size becomes an important optimisation hyperparameter.
- Small batches give noisy updates. But large batches need more memory, which can be a challenge.

### Linear scaling rule

- Suppose a workable configuration has batch $B_0$ and learning rate $\eta_0$. If the batch grows by a factor $k$, the linear scaling rule proposes $\eta = k\,\eta_0$, where $k = B/B_0$.
- A larger learning rate at the start, with a gradual warm-up that then reduces it over time, helps.
- ResNet-50 was trained on the ImageNet data set with a batch size of 8,192 using 256 GPUs.
- If the batch size becomes extremely large, the accuracy may fall.
- Larger batch size helps, but the biggest challenge is the GPUs.
- Both extremes waste: tiny batches idle the hardware and huge ones waste samples.

| Batch | Steps per epoch ($n = 1{,}281{,}167$) | Parallel work per step |
| --- | --- | --- |
| 32 | 40,037 | 32 samples |
| 256 | 5,005 | 256 samples |
| 8,192 | 157 | 8,192 samples |

### More GPUs against a bigger batch

- Say 8 GPUs are bought, and then 8 more. Will the time to accuracy be halved?
- Doubling the hardware definitely doubles the processing throughput. But doubling the batch size does not double the learning efficiency.
- Once the gradient estimate is sufficiently accurate, adding more samples produces very little additional information.
- To measure the noise scale, take the squared gradient norm at a fixed parameter state using small and large batches. The expected squared norm is the signal squared plus the variance divided by the batch size.
- That gives the critical batch size, which is the subject of the next class: [Async SGD and the Critical Batch Size](/docs/bits/mlso-madhusudhanan/session-7/async-sgd-critical-batch).

## Synchronous Data-Parallel SGD

- In synchronous data-parallel SGD each GPU maintains a model replica and processes a different local batch.
- It computes its gradient, takes part in a collective reduction, and updates the parameters identically.
- This preserves replica consistency but requires synchronisation. The slowest worker can delay every other worker.
- The step time is the local forward and backward time on the local batch, plus the all-reduce time, which depends only on the gradient size.

$$T_{\mathrm{step}} = T_{\mathrm{fb}}(b) + T_{\mathrm{AR}}(m), \qquad T_{\mathrm{step}} = \max_k T^{(k)}_{\mathrm{fb}}(b) + T_{\mathrm{AR}}(m)$$

- In words: the second form says the slowest worker sets the pace for all. One worker 20% slow makes every step 20% slower in compute.

### Worked example, step by step

1. A model of 1 billion parameters in FP32: $m = 4$ GB.
2. 8 nodes at 50 GB/s: $T_{\mathrm{AR}} \approx 2 \times \frac{7}{8} \times \frac{4}{50} = 0.14$ s.
3. $T_{\mathrm{fb}}(b) = 0.3$ s, so the step is $0.3 + 0.14 = 0.44$ s, one third communication.
4. Halve the local batch: compute is 0.15 s but the all-reduce is still 0.14 s. The step is 0.29 s, only 1.5 times faster, not 2.

<Infographic
  src="/img/bits-mlso-m/s6-sync-step-bars.png"
  alt='Two stacked bars: forward and backward 0.30 seconds plus all-reduce 0.14 seconds, and below it half the local batch with 0.15 seconds plus the same 0.14 second all-reduce.'
  caption="Where to look: 1. the top bar is the full step, 0.44 s. 2. the bottom bar halves compute, but the red all-reduce stays. 3. the step falls only from 0.44 to 0.29 s."
/>

## Reducing Communication in SGD

- The million-dollar question: how to reduce communication, because it becomes the bottleneck.
- One easy way: if the gradients are in FP32, use FP16. If FP64, use FP32. That reduces the communication volume.
- Overlap communication with back propagation. The forward pass goes from input to output. The backward pass computes the gradients from the output towards the input.
- So the last layer's gradients become ready before the first layer's. Instead of waiting for all the gradients, start collective communication for the ready gradient buckets while the earlier layers are still computing.
- Compress the gradients.
- Or synchronise less often: that is local SGD. All workers start from the same parameters, do independent local optimiser updates, and then the model parameters are averaged.
- The challenge is to hide the communication, shrink the payload or synchronise less often.
- The three techniques multiply: overlap hides time, while compression and local SGD remove bytes.

$$T_{\mathrm{step}} \approx T_f + \max\big(T_b,\ T_{\mathrm{AR}}\big), \qquad T_{\mathrm{AR}} \propto m \cdot \frac{\text{bits per value}}{32}$$

- In words: with overlap, the all-reduce hides inside the backward pass as long as it is not longer than the backward pass.

<Infographic
  src="/img/bits-mlso-m/s6-overlap-timeline.png"
  alt='Two timelines: serial forward 0.1 s, backward 0.2 s, all-reduce 0.14 s ending at 0.44 s; overlapped where the all-reduce starts during the backward pass and everything ends at 0.30 s.'
  caption="Where to look: 1. the top row runs one stage after another. 2. in the bottom row the red all-reduce starts early. 3. the finish moves from 0.44 s to 0.30 s."
/>

```python
m_gb, bw, p = 4.0, 50.0, 8
t_ar = 2 * (p - 1) / p * m_gb / bw
t_fb = 0.3
print(f"all-reduce of a 1B-parameter FP32 gradient: {t_ar:.2f} s")
print(f"step = {t_fb} + {t_ar:.2f} = {t_fb + t_ar:.2f} s, communication share {t_ar / (t_fb + t_ar):.0%}")
half = 0.15 + t_ar
print(f"half the local batch: {half:.2f} s, speedup {(t_fb + t_ar) / half:.2f}x (not 2x), communication share {t_ar / half:.0%}")
slow = max(t_fb, t_fb * 1.2) + t_ar
print(f"one worker 20% slow: step {slow:.2f} s")

tf, tb = 0.1, 0.2
serial = tf + tb + t_ar
overlap = tf + max(tb, t_ar)
print(f"\nserial {serial:.2f} s, overlapped {overlap:.2f} s, {serial / overlap:.2f}x faster")
for name, bits in [("FP32", 32), ("FP16", 16), ("1-bit", 1)]:
    ar = t_ar * bits / 32
    print(f"{name:>5}: all-reduce {ar * 1000:6.1f} ms, hidden behind backward: {ar <= tb}")
```

Output:

```text
all-reduce of a 1B-parameter FP32 gradient: 0.14 s
step = 0.3 + 0.14 = 0.44 s, communication share 32%
half the local batch: 0.29 s, speedup 1.52x (not 2x), communication share 48%
one worker 20% slow: step 0.50 s

serial 0.44 s, overlapped 0.30 s, 1.47x faster
 FP32: all-reduce  140.0 ms, hidden behind backward: True
 FP16: all-reduce   70.0 ms, hidden behind backward: True
1-bit: all-reduce    4.4 ms, hidden behind backward: True
```

**Reading the output.**

- The first block repeats the worked example: 0.14 s all-reduce, 0.44 s step, one third communication, and 0.29 s for half the batch.
- Overlap brings 0.44 s to 0.30 s, 1.47 times faster, as long as the all-reduce is at most the backward time.
- FP16 halves the all-reduce to 70 ms and a 1-bit gradient with error feedback cuts it to 4.4 ms (the metadata of the compression is extra).

**Line by line.**

- `tf + max(tb, t_ar)` is the overlapped step: the forward pass, then whichever of the backward pass and the all-reduce is longer.

## What Comes Next

- Synchronous SGD avoids stale gradients, but its biggest challenge is the slowest worker.
- In asynchronous SGD the biggest challenge is the tail gradients: how to handle stale ones.
- Tail gradients are acceptable if the data set is extremely good and has no outliers, in which case lock-free updates can be used.
- Asynchronous methods are covered in the next session, along with the remaining material.
- The examples are slightly difficult, but the formulas are straightforward: practise the worked examples.

## Common mistakes

- **Averaging the local averages.** It feels right but over-weights small shards. Sum the local sums and divide by $n$ once.
- **Doubling GPUs and expecting half the time.** The all-reduce does not shrink with $P$. Compute the communication share first.
- **Using one parameter server for many workers.** Its link carries all $G$ gradients. Use shards or a ring.
- **Scaling the batch without the learning rate.** Follow $\eta = k\,\eta_0$ and warm up, or accuracy drops.
- **Overlapping a payload larger than the backward pass.** The all-reduce then sticks out; compress it too.

## Practice questions

:::note Added for this site
- The class had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> A batch of 1,024 on 4 processors: how many samples each, and what is reduced?</summary>

- 256 samples each. The four local gradient sums are reduced, and the total is divided by 1,024.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Ring versus one parameter-server shard for $M = 400$ MB, $G = 32$, $B = 10$ GB/s.</summary>

- Ring: $2 \times 31 \times 0.4 / (32 \times 10) = 0.0775$ s.
- Server: $2 \times 32 \times 0.4 / 10 = 2.56$ s, 33 times slower.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> $T_{\mathrm{grad}} = 1$ s, $m = 4$ GB, $B = 50$ GB/s, $P = 16$. Find the step time and speedup.</summary>

- Compute $1/16 = 0.0625$ s. All-reduce $2 \times \frac{15}{16} \times \frac{4}{50} = 0.15$ s.
- Step 0.2125 s, speedup 4.71.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> $T_{\mathrm{fb}} = 0.3$ s, $T_{\mathrm{AR}} = 0.14$ s. Halve the local batch. What is the new step and speedup?</summary>

- $0.15 + 0.14 = 0.29$ s against 0.44 s, a speedup of 1.5, not 2.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> $T_f = 0.1$, $T_b = 0.2$, $T_{\mathrm{AR}} = 0.14$ s. Find the overlapped step.</summary>

- $0.1 + \max(0.2, 0.14) = 0.30$ s, against the serial 0.44 s: 1.47 times faster.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> The batch grows from 256 to 8,192 with $\eta_0 = 0.1$ at 256. What learning rate does the linear scaling rule give, and what else is needed?</summary>

- $k = 8192/256 = 32$, so $\eta = 3.2$.
- A gradual warm-up over the first epochs, because the gradient changes quickly early in training.

</details>

## Go deeper

- Goyal et al., "Accurate, large minibatch SGD: training ImageNet in 1 hour", 2017: the linear scaling rule and warm-up.
- Li et al., "Scaling distributed machine learning with the parameter server", OSDI 2014.
- Seide et al., "1-bit stochastic gradient descent", Interspeech 2014: gradient compression.

## Check yourself

- I can split a batch and show the sum is exact.
- I can compute the time and communication share of one parallel iteration.
- I can compare a ring with a parameter server for a given message.
- I can choose a batch size and scale the learning rate.
- I can pick overlap, compression or local SGD for a communication-bound step.

## Where to go next

- Next session: [Async SGD, Staleness and the Critical Batch Size](/docs/bits/mlso-madhusudhanan/session-7/async-sgd-critical-batch).
- Related: [Strong and weak scaling](/docs/bits/mlso-madhusudhanan/session-5/clusters-and-scaling).
