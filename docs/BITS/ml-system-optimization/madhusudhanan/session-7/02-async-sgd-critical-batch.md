---
id: bits-mlsom-s7-async-critical-batch
title: "Async SGD, Staleness and the Critical Batch Size"
sidebar_label: "2 · Async SGD and critical batch"
sidebar_position: 2
slug: /bits/mlso-madhusudhanan/session-7/async-sgd-critical-batch
description: "Removing the barrier in SGD, why gradients go stale (the shared proposal), Hogwild, the critical batch size as an exit-poll sweet spot, a 64-GPU worked example, and which algorithms parallelise well and why."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';
import MlsomStalenessLab from '@site/src/components/viz/MlsomStalenessLab';
import MlsomCriticalBatchLab from '@site/src/components/viz/MlsomCriticalBatchLab';

**In one line.** Asynchronous SGD stops waiting for the slowest worker but works on stale parameters, and beyond the critical batch size extra GPUs buy samples, not speed.

:::tip Before you start
- Synchronous SGD, stragglers and the ring: [Data-parallel SGD](/docs/bits/mlso-madhusudhanan/session-6/data-parallel-sgd).
- Mini-batch noise: [kernel trick and SGD recap](/docs/bits/mlso-madhusudhanan/session-7/kernel-trick-sgd-recap).
- Reading time: about 45 minutes, plus 3 minutes to run the code. After this chapter you can:
  - explain staleness with an example and say how it grows with the workers;
  - compute the steps and samples at a given batch size from the noise scale;
  - say which algorithms are cluster-friendly or GPU-friendly, from the mathematics.
:::

:::note Source and status
- Class of Prof. Madhusudhanan B, 13 December 2026, with the deck `MLSO_Session_6.pptx`.
- Three code blocks were run with Python 3.9.6 and numpy 1.26.4. The two labs were type-checked and checked against the printed numbers.
- The exit-poll margins of error are computed for this site as an illustration; the class used the exit poll as a story, not with figures.
- There was no quiz.
:::

## In 30 seconds

- In asynchronous SGD no worker waits. Each pushes its update as soon as it finishes and pulls the latest model.
- Everyday example: five colleagues edit a 500-page proposal. If you work on your local copy for ten minutes, the file may already be version 5 when you upload.
- Analogy: an assembly line with no barrier. Faster, but some parts arrive made from last hour's blueprint.
- Result: 37.5% more updates per second for four workers with one slow, but gradients that are $\tau$ updates old.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Asynchronous SGD | No barrier: update the shared model immediately | Pull, compute, push |
| Staleness $\tau$ | Updates applied while a worker was computing | $\tau \approx G - 1$ |
| SSP | Stale synchronous parallel: wait only a bounded time | A compromise |
| Hogwild | Lock-free writes to shared memory | Sparse models |
| Noise scale $B_{\mathrm{noise}}$ | The batch size beyond which more samples add little | 1,000 |
| Critical batch size | The Goldilocks batch: the sweet spot | Same as $B_{\mathrm{noise}}$ |

## From Synchronous to Asynchronous

- Now take asynchronous SGD. I do not wait: I just keep updating. There is no barrier.
- In synchronous SGD I have to wait for the slow worker, and the others sit idle. In asynchronous SGD I do not bother about him.
- Take 1,024 GPUs where 24 are very slow. Among 1,024 GPUs, anything can go wrong with some of them.
- If it is synchronous, it waits. If it is asynchronous, it does not.
- There are other techniques as well, like SSP, where I wait for some time and then take a decision.
- The aim is to reduce the time the GPUs wait for other GPUs. It is like a no-waiting assembly line.
- There is no barrier. As soon as any worker finishes computing its gradient, it immediately updates the shared model parameters. It could use a ring architecture, but it is mostly a parameter server.
- It grabs the latest version to start its next batch. That means not all workers have updated the model: the model weights are in the parameter server.
- This worker finishes the job, pushes its work, pulls the next work and goes forward.
- The advantage is that it becomes faster. In the example, from 2.67 to 3.67 updates per second: about 37.5% more.

<Infographic
  src="/img/bits-mlso-m/s7-sync-vs-async-bars.png"
  alt='Two sets of bars for four workers: in synchronous mode the 1.5 second worker holds every round and the others show grey idle gaps; in asynchronous mode the three fast workers keep going without gaps.'
  caption="Where to look: 1. the red bar is the slow worker. 2. in sync mode the grey gaps are idle time. 3. in async mode the fast workers never wait."
/>

<MlsomStalenessLab />

**What each control does.**

- Play, Step and Reset: move the time cursor along six seconds.
- workers G: from 2 to 8 workers, the last one slow.
- slow worker time (s): how long the slow worker takes per update.

**Try it yourself.**

1. Leave the defaults (4 workers, the slow one at 1.5 s). The readout says synchronous 2.67, asynchronous 3.67: 37.5% more.
2. Set the slow worker to 1.0 s. Both rates equal 4.00 and the gain is 0%: with similar hardware there is nothing to gain.
3. Set 8 workers and the slow one to 3 s. Synchronous drops to 2.67 updates per second while asynchronous reaches 7.33: the slower the straggler, the more asynchrony helps.

## Staleness

- There is going to be something called staleness. I represent it with the value $\tau$.
- What does staleness mean? I still get my old, un-updated data.
- Take a simple example. Say you are working in Microsoft Office on a large proposal of 500 pages, shared, and five people are working on it at the same time.
- You work very slowly. The others work very fast and keep saving.
- You have a stale version. You started with version 1. Your four colleagues might be at version 2.5 by now.
- You try to update version 1 and someone else might have done the same work. You are just wasting your time doing the same thing.
- The same happens here. The shared model keeps changing while a worker is busy calculating its gradient.
- You download version 1, spend 10 minutes, and upload your changes only to realise that other editors have already put in versions 2, 3 and 4.

$$\theta_{t+1} = \theta_t - \eta\,\nabla L_{i_t}\big(\theta_{t - \tau_t}\big)$$

- In words: the gradient is computed at $t - \tau$, on parameters that are $\tau$ updates old, and then applied to today's parameters. $\tau = 0$ means a synchronous step.

<Infographic
  src="/img/bits-mlso-m/s7-shared-document-staleness.png"
  alt='A timeline: the reader downloads version 1 and edits for ten minutes while four colleagues each save versions 2, 3, 4 and 5; on upload the shared file is already version 5.'
  caption="Where to look: 1. the long red bar is the reader's slow edit. 2. the blue bars are four colleagues saving. 3. the dashed line is the upload, three versions late."
/>

- Staleness grows as the number of workers increases. From 8 GPUs to 800 GPUs the staleness keeps growing.
- With 4 GPUs the staleness is 3. With 16 GPUs it has increased, and it is not increasing four times, it has increased by five times (3 to 15). With 64 GPUs the staleness becomes very high.
- Applying gradients computed on old weights introduces noise and causes training to overshoot or destabilise. Sometimes the training diverges instead of converging.

<Infographic
  src="/img/bits-mlso-m/s7-staleness-grows.png"
  alt='Three horizontal bars: with 4 GPUs tau is about 3, with 16 GPUs about 15, with 64 GPUs about 63.'
  caption="Where to look: 1. the bars are the staleness for 4, 16 and 64 workers. 2. each is about G minus 1. 3. the red 64-worker bar is the longest."
/>

```python
import heapq

import numpy as np


def delayed(eta, tau, steps=200):
    theta = [1.0] * (tau + 1)
    for _ in range(steps):
        theta.append(theta[-1] - eta * 2 * theta[-1 - tau])
    return abs(theta[-1])


print("J = theta^2, gradient read tau updates ago, 200 steps from theta = 1")
for eta in (0.1, 0.3):
    print(f"  eta = {eta}: " + ", ".join(f"tau={t}: {delayed(eta, t):.2e}" for t in (0, 2, 4, 8)))


def mean_staleness(workers, updates=20000, seed=0):
    rng = np.random.default_rng(seed)
    version = 0
    read = [0] * workers
    queue = [(rng.exponential(1.0), w) for w in range(workers)]
    heapq.heapify(queue)
    taus = []
    for _ in range(updates):
        t, w = heapq.heappop(queue)
        taus.append(version - read[w])
        version += 1
        read[w] = version
        heapq.heappush(queue, (t + rng.exponential(1.0), w))
    return float(np.mean(taus))


print("mean staleness (updates applied while a worker computed):")
for g in (4, 16, 64):
    print(f"  G = {g:>2}: {mean_staleness(g):6.2f}   (G - 1 = {g - 1})")
```

Output:

```text
J = theta^2, gradient read tau updates ago, 200 steps from theta = 1
  eta = 0.1: tau=0: 4.15e-20, tau=2: 3.06e-29, tau=4: 2.66e-08, tau=8: 3.22e+00
  eta = 0.3: tau=0: 2.58e-80, tau=2: 1.69e-01, tau=4: 7.52e+06, tau=8: 9.11e+08
mean staleness (updates applied while a worker computed):
  G =  4:   3.00   (G - 1 = 3)
  G = 16:  14.99   (G - 1 = 15)
  G = 64:  62.79   (G - 1 = 63)
```

**Reading the output.**

- The same learning rate that is safe with fresh gradients breaks with stale ones. At $\eta = 0.1$ the run still converges at $\tau = 4$ but diverges at $\tau = 8$. At $\eta = 0.3$ it already diverges at $\tau = 4$.
- Measured staleness is 3.00, 14.99 and 62.79 for 4, 16 and 64 workers: very close to $G - 1$. Staleness grows with the workers.
- If a run converged at every $\tau$, the delayed gradient would have been read at the current step by mistake.

**Line by line.**

- `theta[-1 - tau]` is the parameter value $\tau$ updates ago, where the gradient was computed.
- `heapq` orders the workers by the time they finish, so each update records how many others updated while it computed.

:::note From the slides
- Convergence theory requires $\eta$ to shrink as the maximum staleness grows.
:::

## Hogwild

- Extreme asynchronous systems exist, such as Hogwild. Hogwild is an asynchronous system.
- It lets workers overwrite shared memory without using locks. Anybody can write anywhere, first come first served.
- This works very well when the models are sparse, as in a recommendation engine where speed is more important and outputs are needed in milliseconds.
- The question is whether two workers can collide on exactly the same parameter at the same time. The overlap is about $s^{2}/m$, where $s$ is the number of parameters one update touches and $m$ is the total number of parameters.
- With $s = 100$ and $m = 10^{6}$, the overlap probability is 1%.
- It works very well for recommender engines, where speed matters. Look at Amazon: a million users online. Someone last session searched for the concurrent users on Flipkart, and it is about 1 million users. You want to give recommendations to 500,000 people. That is the challenge.

## Synchronous or Asynchronous

- Synchronous SGD has a barrier at every step. Asynchronous SGD does not.
- In synchronous SGD one slow worker holds up everyone. In asynchronous SGD it is not bothered.
- $\tau = 0$ for synchronous SGD. For asynchronous there is a delay: stale data.
- When is synchronous SGD fine? When all your hardware is similar, then there is nothing to worry about.
- But if the hardware differs, then in synchronous SGD there is a very big challenge.

| | Synchronous | Asynchronous |
| --- | --- | --- |
| Barrier | every step | none |
| Stragglers | slow everyone | only themselves |
| Gradients | fresh ($\tau = 0$) | stale by $\tau$ |

```python
import numpy as np

times = [1.0, 1.0, 1.0, 1.5]
sync = len(times) / max(times)
asyn = sum(1 / t for t in times)
print(f"synchronous: {sync:.2f} updates/s, asynchronous: {asyn:.2f} updates/s, gain {asyn / sync - 1:.1%}")

s, m = 100, 1_000_000
print("Hogwild overlap probability s^2 / m =", s * s / m)
rng = np.random.default_rng(0)
trials, hits = 20000, 0
for _ in range(trials):
    a = rng.choice(m, s, replace=False)
    b = rng.choice(m, s, replace=False)
    hits += len(np.intersect1d(a, b)) > 0
print(f"measured over {trials} pairs of updates: {hits / trials:.4f}")
```

Output:

```text
synchronous: 2.67 updates/s, asynchronous: 3.67 updates/s, gain 37.5%
Hogwild overlap probability s^2 / m = 0.01
measured over 20000 pairs of updates: 0.0096
```

**Reading the output.**

- Four workers with one slow: 2.67 against 3.67 updates per second, 37.5% more.
- The measured chance that two sparse updates collide is 0.0096, close to the formula's 0.01.

## Worked Example: Data-Parallel SGD on 64 GPUs

- There is a worked example of data-parallel SGD on 64 GPUs. Everyone should work through this one.
- The setting: a model of $10^{8}$ parameters, so the FP32 gradient is $m = 400$ MB. Each GPU has a local batch $b = 64$ with a forward and backward time of 0.2 s. $G = 64$ GPUs on a ring all-reduce at 25 GB/s, and $n = 1{,}281{,}167$ samples. The noise scale is $B_{\mathrm{noise}} = 4{,}096$.

### Step by step

1. All-reduce: $2 \times \frac{63}{64} \times \frac{0.4}{25} = 31.5$ ms. Serial step: $0.2 + 0.0315 = 0.2315$ s.
2. With overlap: $0.067 + \max(0.133, 0.0315) = 0.200$ s. The all-reduce is fully hidden.
3. The global batch is $64 \times 64 = 4{,}096 = B_{\mathrm{noise}}$. So steps are 2 times the minimum and samples 2 times the minimum: the balanced point.
4. Steps per epoch: $\lceil 1{,}281{,}167 / 4{,}096 \rceil = 313$. Epoch time: $313 \times 0.2315 = 72.5$ s, or 62.6 s with overlap.
5. Going to 256 GPUs at the same local batch: the batch is 16,384, steps to target fall to $1.25 S_{\min}$: 1.6 times fewer for 4 times the GPUs, an efficiency of 40%.
6. Samples to target rise to $5\,E_{\min}$: past $B_{\mathrm{noise}}$, extra GPUs mostly add samples.
7. A parameter server with 8 shards instead of the ring: $2 \times 64 \times 0.4/(8 \times 25) = 0.256$ s, 8 times the ring and longer than the compute.

<Infographic
  src="/img/bits-mlso-m/s7-sixty-four-gpu-bars.png"
  alt='Bars of step time: serial compute 0.2 seconds with a small red all-reduce on the end, and the overlapped step at 0.2 seconds with the all-reduce hidden.'
  caption="Where to look: 1. the top bar is serial. 2. the small red piece is the 31.5 ms all-reduce. 3. in the bottom bar it is hidden behind the backward pass."
/>

## The Critical Batch Size

- Back to how many samples to take, the $B$ noise. Is it 5,000 people? Is it two people? Is it 10,000?
- The noise scale is the critical batch size. It is the exact tipping point where adding more data, or more GPUs, to each training step stops saving time and starts wasting money.
- It is the Goldilocks principle: too large a batch really does not give value, though a lot of computation is done. A smaller batch becomes very noisy.

### The exit-poll story

- Take the exit-poll example. Assume the critical batch size is 500 people.
- Take feedback from, say, one state election: call 500 people, a mix of college students, working people, young families and retired people. Ask whom they voted for. Say there are only two parties, A and B.
- Every time I double the number from 500 to 1,000, if my poll accuracy changes dramatically, I need far fewer rounds of polling to feel confident about the winner.
- Instead of 500 I do 1,000 and the accuracy increases. Then 500 was not my critical batch size; 1,000 is.
- From 1,000 I go to 2,000 and there is no change in accuracy. Then 2,000 is not my critical batch size; 1,000 is.
- So the critical batch size is nothing but the sweet spot.
- If I get almost the same results between 1,000 people and 10,000 people, why poll 10,000?

$$B_{\mathrm{noise}} = \frac{\operatorname{tr}(\Sigma)}{\lVert G \rVert^{2}}, \qquad S = S_{\min}\Big(1 + \frac{B_{\mathrm{noise}}}{B}\Big), \qquad E = E_{\min}\Big(1 + \frac{B}{B_{\mathrm{noise}}}\Big)$$

- In words: the numerator says how noisy and contradictory the individual training samples are. The denominator says how strong and clear the true downhill direction is, because $G$ is the gradient direction. $S$ is the steps to reach a target and $E = S\,B$ the samples processed.

### Worked example, step by step

Take $B_{\mathrm{noise}} = 1000$.

1. $B = 100$: steps $1 + 1000/100 = 11\,S_{\min}$, samples $1 + 100/1000 = 1.1\,E_{\min}$.
2. $B = 1000$: steps $2\,S_{\min}$ and samples $2\,E_{\min}$.
3. $B = 10{,}000$: steps $1.1\,S_{\min}$ but samples $11\,E_{\min}$.

<Infographic
  src="/img/bits-mlso-m/s6-critical-batch-curves.png"
  alt='Log-log curves of steps over minimum falling and samples over minimum rising with batch size, crossing near the dashed noise scale of 1,000.'
  caption="Where to look: 1. the blue curve is steps, falling. 2. the red curve is samples, rising. 3. they cross at the dashed noise-scale line."
/>

<MlsomCriticalBatchLab />

**What each control does.**

- noise scale $B_{\mathrm{noise}}$: 250 to 8,000, set by the problem and the training stage.
- batch size B: 10 to 100,000, on a log slider.

**Try it yourself.**

1. Leave the defaults. At $B = 1000$ both ratios are 2.00.
2. Move the batch to 100. Steps jump to 11 times the minimum while samples stay at 1.1 times: more GPUs pay here.
3. Move the batch to 10,000. Steps only fall to 1.1 times but samples reach 11 times: more GPUs now waste money.

```python
import numpy as np

print("exit poll: margin of error 1.96 * sqrt(0.25 / n)")
for n in (500, 1000, 2000, 10000):
    print(f"  n = {n:>6}: +/- {1.96 * np.sqrt(0.25 / n):.2%}")

b_noise = 1000
print("\nB_noise = 1000: steps S/Smin = 1 + B_noise/B, samples E/Emin = 1 + B/B_noise")
for b in (100, 1000, 10000):
    print(f"  B = {b:>6}: steps {1 + b_noise / b:5.2f} x min, samples {1 + b / b_noise:5.2f} x min")

rng = np.random.default_rng(0)
d = 50
g = rng.normal(0, 0.2, d)
sigma = 1.5
true_noise = d * sigma ** 2 / float(g @ g)
print(f"\nsynthetic gradients: true B_noise = tr(Sigma)/|G|^2 = {true_noise:.0f}")


def mean_sq_norm(batch, reps=4000):
    est = g + rng.normal(0, sigma / np.sqrt(batch), (reps, d))
    return float((est ** 2).sum(1).mean())


bs, bb = 32, 1024
ns, nb = mean_sq_norm(bs), mean_sq_norm(bb)
g2 = (bb * nb - bs * ns) / (bb - bs)
tr = (ns - nb) / (1 / bs - 1 / bb)
print(f"estimated from batches {bs} and {bb}: |G|^2 = {g2:.2f} (true {float(g @ g):.2f}), tr(Sigma) = {tr:.1f} (true {d * sigma ** 2:.1f}), B_noise = {tr / g2:.0f}")

b_noise, b = 4096, 64 * 64
t_ar = 2 * 63 / 64 * 0.4 / 25
step = 0.2 + t_ar
print(f"\n64 GPUs, b = 64: global batch {b}, all-reduce {t_ar * 1000:.1f} ms, serial step {step:.4f} s")
for gpus in (64, 256):
    big = 64 * gpus
    print(f"  {gpus:>3} GPUs: B = {big:>6}, steps to target x{1 + b_noise / big:.2f} Smin, samples x{1 + big / b_noise:.2f} Emin")
print("steps ratio 256 vs 64 GPUs:", round((1 + b_noise / 16384) / (1 + b_noise / 4096), 3), "-> about", round(1 / ((1 + b_noise / 16384) / (1 + b_noise / 4096)), 1), "times fewer")
print("samples ratio:", round((1 + 16384 / b_noise) / (1 + 4096 / b_noise), 2))
```

Output:

```text
exit poll: margin of error 1.96 * sqrt(0.25 / n)
  n =    500: +/- 4.38%
  n =   1000: +/- 3.10%
  n =   2000: +/- 2.19%
  n =  10000: +/- 0.98%

B_noise = 1000: steps S/Smin = 1 + B_noise/B, samples E/Emin = 1 + B/B_noise
  B =    100: steps 11.00 x min, samples  1.10 x min
  B =   1000: steps  2.00 x min, samples  2.00 x min
  B =  10000: steps  1.10 x min, samples 11.00 x min

synthetic gradients: true B_noise = tr(Sigma)/|G|^2 = 66
estimated from batches 32 and 1024: |G|^2 = 1.69 (true 1.69), tr(Sigma) = 113.5 (true 112.5), B_noise = 67

64 GPUs, b = 64: global batch 4096, all-reduce 31.5 ms, serial step 0.2315 s
   64 GPUs: B =   4096, steps to target x2.00 Smin, samples x2.00 Emin
  256 GPUs: B =  16384, steps to target x1.25 Smin, samples x5.00 Emin
steps ratio 256 vs 64 GPUs: 0.625 -> about 1.6 times fewer
samples ratio: 2.5
```

**Reading the output.**

- Each doubling of a poll's sample shrinks the margin by about 0.7: 4.4%, 3.1%, 2.2%. Twenty times the sample (500 to 10,000) cuts the margin only about 4.5 times, to 1.0%.
- The table reproduces 11, 2 and 1.1 times the minimum steps, and 1.1, 2 and 11 times the samples.
- The noise scale can be estimated from gradient norms at a small and a large batch. The synthetic problem's true value is 66; the two-batch estimate gives 67.
- The 64-GPU example gives an all-reduce of 31.5 ms and a global batch of 4,096, where both ratios are 2.00. At 256 GPUs they become 1.25 and 5.00: steps are 1.6 times fewer and samples 2.5 times more.

**Line by line.**

- `mean_sq_norm` averages the squared norm of many batch gradients. Its value is the signal squared plus the variance over the batch size, which is why two batch sizes separate the two.

:::note From the slides
- $B_{\mathrm{noise}}$ typically grows as training progresses and the loss falls, so the batch can grow during training.
- Both norms come free in data-parallel training: each worker's local gradient is the small-batch estimate and the all-reduced gradient is the large-batch estimate.
- Practical rule: train at or slightly below $B_{\mathrm{noise}}$.
:::

## Which Algorithms Parallelise Well?

- Data parallelism, task parallelism: is the algorithm cluster-friendly? We saw that if you can cluster, you save a good amount of time. And is it GPU-friendly?
- Gradient and stochastic gradient descent are great for data parallelism.
- A forest is also good. kNN is excellent, and will be studied later.
- A decision tree is moderate. A support vector machine is OK: it helps up to a certain stage, not beyond.

| Algorithm | Data parallelism | Task parallelism | Cluster-friendly | GPU-friendly | Why |
| --- | --- | --- | --- | --- | --- |
| GD / SGD | Excellent | Moderate | Excellent | Excellent | Gradient is a sum over samples |
| Random forest | Excellent | Excellent | Excellent | Moderate | Independent trees |
| kNN | Excellent | Limited | Good | Excellent | Independent distances |
| Decision tree | Moderate | Good | Good | Moderate | Sequential top levels |
| SVM | Moderate | Limited | Moderate | Limited | Sequential SMO and $n^2$ kernel memory |

- The ratings are qualitative and depend on the implementation.

### Where the parallelism comes from

- Where does the parallelism come from, and where must the workers synchronise? Synchronisation is a place where data has to be exchanged.
- In the support vector machine, SMO has to update every time. That creates a memory bottleneck and a bandwidth bottleneck. The compute is fast but the bandwidth is slow, so time is lost there.
- A classic example: anywhere the data has to be updated continuously. Gradient descent also has a bandwidth challenge.
- In that case, the memory has to be optimised.

| Algorithm | Independent unit | Must synchronise | Scaling limit |
| --- | --- | --- | --- |
| SVM | Kernel entries, gradient updates | Each SMO iteration | $n^2$ memory, sequential loop |
| GD | Per-sample gradients | Gradient all-reduce every iteration | Compute-to-communication ratio |
| SGD | Gradients within a mini-batch | All-reduce every step, slowest worker | Batch size, stragglers |

- The common lesson: find the independent units in the mathematics, then make the reduction that joins them as cheap and as rare as possible.
- This was the pending part of yesterday's class. Today's new topic is parallel k-means clustering.

## Common mistakes

- **Choosing async SGD for similar hardware.** With equal workers there is nothing to gain and staleness is added.
- **Keeping the same learning rate when staleness grows.** The rate that is safe at $\tau = 0$ can diverge at $\tau = 8$.
- **Adding GPUs past the critical batch size.** Samples grow linearly, steps barely fall.
- **Reading $\tau \approx G - 1$ as exact.** It is the average while one worker computes.

## Practice questions

:::note Added for this site
- The class had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Four workers take 1.0, 1.0, 1.0 and 1.5 s per update. Updates per second, sync and async?</summary>

- Sync: $4 / 1.5 = 2.67$.
- Async: $1 + 1 + 1 + 1/1.5 = 3.67$, which is 37.5% more.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is staleness?</summary>

- The number of updates applied to the shared model while a worker was computing its gradient. $\tau = 0$ means fresh.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> $B_{\mathrm{noise}} = 1000$. Find $S/S_{\min}$ and $E/E_{\min}$ at $B = 10{,}000$.</summary>

- $S/S_{\min} = 1 + 1000/10000 = 1.1$.
- $E/E_{\min} = 1 + 10000/1000 = 11$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Hogwild with $s = 100$ and $m = 10^{6}$: collision chance?</summary>

- $s^{2}/m = 10^{4}/10^{6} = 1\%$.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> 64 GPUs with local batch 64 and $B_{\mathrm{noise}} = 4096$. What is $S/S_{\min}$ and $E/E_{\min}$?</summary>

- The global batch is 4,096, equal to $B_{\mathrm{noise}}$, so both are 2.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Moving from 64 to 256 GPUs (same local batch) in that example: steps and efficiency?</summary>

- $S/S_{\min}$ goes from 2 to 1.25, so 1.6 times fewer steps for 4 times the GPUs, an efficiency of 40%.
- Samples rise from $2$ to $5\,E_{\min}$.

</details>

## Go deeper

- McCandlish, Kaplan, Amodei and the OpenAI Dota team, "An empirical model of large-batch training", 2018.
- Recht, Re, Wright and Niu, "Hogwild!", NIPS 2011.

## Check yourself

- I can explain staleness with an example and say how it grows.
- I can compute steps and samples at a batch size from the noise scale.
- I can say which algorithms are cluster- or GPU-friendly and why.

## Where to go next

- Next: [Parallel k-Means: Hubs, the Objective and Two Steps](/docs/bits/mlso-madhusudhanan/session-7/kmeans-objective).
- Related: [Data-parallel SGD](/docs/bits/mlso-madhusudhanan/session-6/data-parallel-sgd).
