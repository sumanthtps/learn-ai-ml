---
id: bits-mlsom-s7-kmeans-shared-memory
title: "Shared Memory, Standardisation and Parallel Assignment"
sidebar_label: "6 · Shared memory and assignment"
sidebar_position: 6
slug: /bits/mlso-madhusudhanan/session-7/kmeans-shared-memory-standardise
description: "One shared copy of the data for eight analysts, processes against the Python global interpreter lock, row-major storage and cache lines, why features must be standardised, a ten-point parallel assignment, and the Amdahl ceiling."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Give the workers one shared copy of the data, laid out so each worker reads a contiguous chunk, standardise the features so no feature dominates the distance, and expect Amdahl's law to cap the speedup.

:::tip Before you start
- Lloyd's round and its parallel time: [Lloyd in Parallel, Seeding and the Faster Variants](/docs/bits/mlso-madhusudhanan/session-7/lloyd-parallel-seeding).
- Caches and cache lines: [Caches and memory bandwidth](/docs/bits/mlso-madhusudhanan/session-3/caches-memory-bandwidth).
- Reading time: about 40 minutes, plus 3 minutes to run the code. After this chapter you can:
  - explain why processes with shared memory suit a Python k-means, and compute the chunk size;
  - lay out a matrix in row-major order and find any byte offset;
  - standardise features with the z-score and run a two-worker assignment;
  - bound the speedup with Amdahl's law.
:::

:::note Source and status
- Class of Prof. Madhusudhanan B, 13 December 2026 (morning). No k-means deck was supplied; the chapter follows the recording.
- Four code blocks were run with Python 3.9.6, numpy 1.26.4 and scikit-learn 1.6.1. The timings in the first block are example output and vary by machine.
- The class worked a 10-point example whose coordinates are not in the recording. The 10 points here, and the sequential fractions in the Amdahl example, are written for this site.
- The class said the standardisation example was straightforward and asked the students to work it out; it was presented as practice for the exam.
- There was no quiz.
:::

## In 30 seconds

- Eight employees need to look at the same 10 million records. Give each a private copy, or let them share one?
- Everyday example: age runs from 10 to 90 and income from 10,000 to 10,00,000. Measuring customers by raw distance would let income decide everything.
- Analogy: eight cooks at one counter share the same pantry rather than each buying their own.
- Result: one shared copy, laid out in rows, with each worker taking its own slice; the speedup is capped by whatever stays sequential.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Shared memory | One copy of the data that all workers can read | One array, eight readers |
| GIL | Python's global interpreter lock: one thread runs Python at a time | Use processes instead |
| Chunk | The slice one worker handles | $C = N/W$ |
| Row-major | All features of record 1, then record 2 | $1, 2, 3, 4, 5, 6$ |
| Cache line | The block the CPU fetches at once | 64 bytes |
| Z-score | $(x - \text{mean})/\text{standard deviation}$ | 20 becomes $-1.342$ |

## One Copy or Many?

- Eight employees require access to the same data set, say 10 million records, and each will analyse it.
- Could we give every employee a separate copy of the data? Should a copy be made for everyone? Or should everyone be allowed to access one common copy?
- Of course, maintaining one common copy is more memory efficient.
- That is the foundation of shared memory computing.
- So a Python program can be written to access the same data set. Each process independently handles a different portion of the data.
- Processes can be used to work around the restriction imposed by Python's Global Interpreter Lock (GIL).
- The chunk size is $C = N/W$, where $N$ is the number of data points and $W$ is the number of workers. It is the chunk on which each worker works.

<Infographic
  src="/img/bits-mlso-m/s7-shared-memory-chunks.png"
  alt='Left: bars comparing 25.6 megabytes for eight private copies with 3.2 megabytes for one shared copy. Right: four workers each owning 50,000 points of one shared array.'
  caption="Where to look: 1. left, eight copies cost eight times the memory. 2. right, one array is cut into four chunks. 3. each worker writes only its own labels back."
/>

## Row-Major Storage

- At the byte level of shared memory, what is important is that the data is stored in contiguous blocks. So a row-major storage can be used.
- What is row-major storage? All the features of the first data point are stored together, followed by all the features of the second data point.
- Take a simple example. The data set has rows $(1, 2)$, $(3, 4)$ and $(5, 6)$. This is feature one and feature two. How is it stored in memory? As $1, 2, 3, 4, 5, 6$.
- Why is this important? The offset can be found. If each value is 4 bytes, then the value 1 occupies the first 4 bytes of memory, the value 2 the next 4 bytes, and so on.
- In computer architecture this makes it easy to compute the exact location of a point, so it can be assigned directly to a worker.
- When the CPU retrieves information from memory, it typically retrieves an entire cache line rather than just one value. That is where the cache hit rate increases.

<Infographic
  src="/img/bits-mlso-m/s7-row-major-memory.png"
  alt='A three by two table of customers and features next to a strip of six memory cells 1 to 6 with byte offsets 0 to 20, and a green box around the strip marking one cache line.'
  caption="Where to look: 1. the table on the left is the data. 2. the strip is how it sits in memory, row after row. 3. the green box is one cache line fetched together."
/>

```python
import time

import numpy as np

x = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
print("array in row-major order, strides in bytes:", x.strides, "-> one row is", x.strides[0], "bytes")
print("memory order:", x.ravel(), "offsets in bytes:", [i * 4 for i in range(x.size)])
print("customer 2 starts at byte", 1 * x.strides[0], "and feature 2 of customer 3 at byte", 2 * x.strides[0] + 1 * x.strides[1])
print("a 64-byte cache line holds", 64 // 4, "float32 numbers")

n, d = 4000, 4000
big = np.random.default_rng(0).random((n, d), dtype=np.float32)


def best_of(fn, repeats=5):
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return min(times)


row_time = best_of(lambda: sum(float(big[i].sum()) for i in range(n)))
col_time = best_of(lambda: sum(float(big[:, j].sum()) for j in range(d)))
print(f"sum of {n * d:,} numbers: by rows {row_time * 1000:.0f} ms, by columns {col_time * 1000:.0f} ms, columns are {col_time / row_time:.1f}x slower (example timings; they vary by machine)")
```

Output:

```text
array in row-major order, strides in bytes: (8, 4) -> one row is 8 bytes
memory order: [1. 2. 3. 4. 5. 6.] offsets in bytes: [0, 4, 8, 12, 16, 20]
customer 2 starts at byte 8 and feature 2 of customer 3 at byte 20
a 64-byte cache line holds 16 float32 numbers
sum of 16,000,000 numbers: by rows 4 ms, by columns 26 ms, columns are 7.1x slower (example timings; they vary by machine)
```

**Reading the output.**

- Row-major storage with 4-byte numbers puts customer 2 at byte 8 and the second feature of customer 3 at byte 20: the offsets of the example.
- A 64-byte cache line holds 16 four-byte numbers, so walking along a row uses every number fetched.
- Summing along rows is several times faster than summing down columns: the printed ratio is the effect of the cache line. The exact milliseconds vary by machine; the direction of the effect does not.

**Line by line.**

- `x.strides` gives the bytes to step along each axis: 8 to the next row, 4 to the next feature.
- `big[i].sum()` reads one contiguous row; `big[:, j].sum()` jumps a whole row length each step.

## Standardise the Data

- Another point to consider: should the data be standardised? Today it should be.
- Say there are two features, age and income, and clustering is to be done on both. Age may range from 10 years to 90 years. Annual income may range from 10,000 to 10,00,000.
- If the Euclidean distance is calculated directly, income will dominate simply because its numerical values are larger.
- That is exactly where a worked example comes in. It is straightforward.
- Normalisation: find the mean, find the standard deviation, then use the z-score to compute the new values of $x$ and $y$. Work this one out yourself.

$$z = \frac{x - \bar{x}}{s}$$

- In words: subtract the feature's mean and divide by its standard deviation. Every feature then has mean 0 and spread 1.

### Worked example, step by step

1. Take four ages: 20, 30, 40, 50.
2. Mean: $(20 + 30 + 40 + 50)/4 = 35$.
3. Standard deviation: the squared differences are $225, 25, 25, 225$, which average to 125, and $\sqrt{125} = 11.18$.
4. z-scores: $(20 - 35)/11.18 = -1.342$, $(30 - 35)/11.18 = -0.447$, then $+0.447$ and $+1.342$.

<Infographic
  src="/img/bits-mlso-m/s7-standardise-age-income.png"
  alt='Two scatter plots of age against annual income: the left uses raw units with income stretched over a million and age squeezed between 20 and 80, the right uses z-scores with both axes on the same scale.'
  caption="Where to look: 1. left, the vertical income axis dwarfs age. 2. right, after standardising both axes have the same spread. 3. distances now use both features."
/>

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

vals = np.array([20.0, 30.0, 40.0, 50.0])
mean, std = vals.mean(), vals.std()
print("z-score of", vals, "with mean", mean, "and standard deviation", round(std, 3), "->", ((vals - mean) / std).round(3))

rng = np.random.default_rng(0)
n = 300
group = np.repeat([0, 1, 2], n // 3)
age = np.array([25, 45, 65])[group] + rng.normal(0, 4, n)
income = rng.uniform(10_000, 1_000_000, n)
x = np.c_[age, income]
print("age range", int(age.min()), "to", int(age.max()), "; income range", int(income.min()), "to", int(income.max()))
raw = KMeans(3, n_init=10, random_state=0).fit(x)
z = (x - x.mean(0)) / x.std(0)
std_fit = KMeans(3, n_init=10, random_state=0).fit(z)
print("agreement with the three age groups (adjusted Rand index, 1 is perfect):")
print("  raw features        :", round(adjusted_rand_score(group, raw.labels_), 3))
print("  standardised features:", round(adjusted_rand_score(group, std_fit.labels_), 3))
d_raw = np.linalg.norm(x[0] - x[1])
print("one pair of customers: raw distance", round(float(d_raw)), "of which age difference", round(abs(age[0] - age[1]), 1))
```

Output:

```text
z-score of [20. 30. 40. 50.] with mean 35.0 and standard deviation 11.18 -> [-1.342 -0.447  0.447  1.342]
age range 15 to 77 ; income range 14850 to 999506
agreement with the three age groups (adjusted Rand index, 1 is perfect):
  raw features        : 0.001
  standardised features: 0.443
one pair of customers: raw distance 290859 of which age difference 1.0
```

**Reading the output.**

- The z-scores of 20, 30, 40, 50 are $-1.342$, $-0.447$, $0.447$, $1.342$, as worked by hand.
- On three age groups with income that carries no information, raw k-means recovers the groups with an adjusted Rand index of 0.001 (no better than chance). After standardising the index is 0.443.
- Two customers differ by 1 year of age but 290,859 in raw distance: the income difference swamps the age.
- Standardising helps but is not perfect: the income noise still blurs the groups, so 0.443 and not 1.

**Line by line.**

- `(x - x.mean(0)) / x.std(0)` standardises each column separately, using that column's mean and spread.

## Parallel Assignment: a Worked Example

- Take 10 standardised data points, numbered 0 to 9. They are given to two workers, worker 0 and worker 1.
- Select initial centroids. Take $P_1$ as the first initial centroid and $P_8$ as the second. These are chosen randomly.
- Worker 0 receives the first five data points and worker 1 the remaining five.
- Compute the distances. Try computing these: it is a very straightforward Euclidean distance.
- There is no communication between the workers while the distances are calculated. That is the first thing to understand, and the reason the data was stored contiguously.
- Only the resulting labels are returned to the main process. That is the advantage.
- Then update the centroids. Do this for each and every iteration: the centroids after the first iteration, after the second, and so on.
- Can the convergence be checked? Measure it continuously. The clustering error is minimal, or the distance between the old and the new centroids is minimal.
- Eight more questions of this kind will be in practice: do the entire calculation, writing down each and every step.

<Infographic
  src="/img/bits-mlso-m/s7-parallel-assignment-two-workers.png"
  alt='Ten points in two groups: five blue points P0 to P4 near the origin for worker 0 and five orange points P5 to P9 near the top right for worker 1, with red rings on the starting hubs P1 and P8.'
  caption="Where to look: 1. blue points belong to worker 0's slice. 2. orange points belong to worker 1's slice. 3. the red rings are the two starting hubs."
/>

```python
import numpy as np

pts = np.array([
    [0.0, 0.2], [0.4, 0.1], [0.3, 0.6], [0.1, 0.5], [0.6, 0.4],
    [2.0, 2.1], [2.4, 1.8], [1.9, 1.6], [2.2, 2.5], [1.7, 2.0],
])
cent = pts[[1, 8]].copy()
print("initial hubs: P1 =", cent[0], " P8 =", cent[1])
halves = [pts[:5], pts[5:]]
labels = []
for w, part in enumerate(halves):
    d = np.linalg.norm(part[:, None] - cent[None], axis=2)
    lab = d.argmin(1)
    labels.append(lab)
    print(f"worker {w}: distances to the two hubs\n{d.round(2)}\n  labels {lab}")
labels = np.concatenate(labels)
print("labels returned to the main process:", labels)
for it in range(1, 4):
    new = np.array([pts[labels == j].mean(0) for j in range(2)])
    shift = float(np.linalg.norm(new - cent, axis=1).max())
    cent = new
    labels = np.linalg.norm(pts[:, None] - cent[None], axis=2).argmin(1)
    err = float(((pts - cent[labels]) ** 2).sum())
    print(f"iteration {it}: hubs {cent.round(3).tolist()}, largest hub move {shift:.3f}, error {err:.3f}")
```

Output:

```text
initial hubs: P1 = [0.4 0.1]  P8 = [2.2 2.5]
worker 0: distances to the two hubs
[[0.41 3.18]
 [0.   3.  ]
 [0.51 2.69]
 [0.5  2.9 ]
 [0.36 2.64]]
  labels [0 0 0 0 0]
worker 1: distances to the two hubs
[[2.56 0.45]
 [2.62 0.73]
 [2.12 0.95]
 [3.   0.  ]
 [2.3  0.71]]
  labels [1 1 1 1 1]
labels returned to the main process: [0 0 0 0 0 1 1 1 1 1]
iteration 1: hubs [[0.28, 0.36], [2.04, 2.0]], largest hub move 0.525, error 1.152
iteration 2: hubs [[0.28, 0.36], [2.04, 2.0]], largest hub move 0.000, error 1.152
iteration 3: hubs [[0.28, 0.36], [2.04, 2.0]], largest hub move 0.000, error 1.152
```

**Reading the output.**

- Worker 0 finds all five of its points closest to hub 0 and worker 1 all five closest to hub 1. Neither needs the other's data.
- The main process receives only the ten labels, then moves the hubs to $(0.28, 0.36)$ and $(2.04, 2.00)$ with a total error of 1.152.
- On the second iteration the hubs move by 0.000: the clustering has converged.

**Line by line.**

- `halves = [pts[:5], pts[5:]]` is the split into contiguous halves, one per worker.
- `shift` is the largest hub movement, the stopping signal: when it is zero the labels no longer change.

```python
from multiprocessing import Process, shared_memory

import numpy as np

N, D, K, W = 200_000, 2, 4, 4


def worker(name_x, name_l, cent, lo, hi):
    sx = shared_memory.SharedMemory(name=name_x)
    sl = shared_memory.SharedMemory(name=name_l)
    pts = np.ndarray((N, D), dtype=np.float64, buffer=sx.buf)
    lab = np.ndarray((N,), dtype=np.int64, buffer=sl.buf)
    lab[lo:hi] = np.linalg.norm(pts[lo:hi, None] - cent[None], axis=2).argmin(1)
    sx.close()
    sl.close()


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0], [6, 0], [0, 6], [6, 6]], float)
    data = np.vstack([c + rng.normal(0, 1, (N // K, D)) for c in centres])
    cent = data[rng.choice(N, K, replace=False)].copy()
    serial = np.linalg.norm(data[:, None] - cent[None], axis=2).argmin(1)

    sx = shared_memory.SharedMemory(create=True, size=data.nbytes)
    sl = shared_memory.SharedMemory(create=True, size=N * 8)
    np.ndarray((N, D), dtype=np.float64, buffer=sx.buf)[:] = data
    chunk = N // W
    print(f"{N:,} points, {W} workers: chunk C = N / W = {chunk:,} points each; one shared copy of {data.nbytes / 1e6:.1f} MB")
    procs = [Process(target=worker, args=(sx.name, sl.name, cent, i * chunk, (i + 1) * chunk)) for i in range(W)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    labels = np.ndarray((N,), dtype=np.int64, buffer=sl.buf).copy()
    print("labels from the workers equal the serial labels:", bool((labels == serial).all()))
    print("only the labels were written back:", labels.nbytes / 1e6, "MB of labels for", data.nbytes / 1e6, "MB of points")
    sx.close()
    sl.close()
    sx.unlink()
    sl.unlink()

    print("\nAmdahl: S(W) = 1 / (f + (1 - f) / W), f = fraction that stays sequential (assumed)")
    for f in (0.05, 0.2):
        print(f"  f = {f}: " + ", ".join(f"W={w}: {1 / (f + (1 - f) / w):.2f}" for w in (2, 4, 8)))
    print("work per point for K = 2, D = 2: 3KD + K =", 3 * 2 * 2 + 2)
```

Output:

```text
200,000 points, 4 workers: chunk C = N / W = 50,000 points each; one shared copy of 3.2 MB
labels from the workers equal the serial labels: True
only the labels were written back: 1.6 MB of labels for 3.2 MB of points

Amdahl: S(W) = 1 / (f + (1 - f) / W), f = fraction that stays sequential (assumed)
  f = 0.05: W=2: 1.90, W=4: 3.48, W=8: 5.93
  f = 0.2: W=2: 1.67, W=4: 2.50, W=8: 3.33
work per point for K = 2, D = 2: 3KD + K = 14
```

**Reading the output.**

- Four processes each handle 50,000 of the 200,000 points from one shared array of 3.2 MB. Their labels equal the serial labels exactly.
- Only 1.6 MB of labels are written back, half the size of the points.
- The Amdahl lines are the next section.

**Line by line.**

- `shared_memory.SharedMemory` creates the block, and each worker attaches to it by name and writes to its own slice `lab[lo:hi]`.
- Processes avoid the global interpreter lock; threads would take turns on it for Python code.

## Speedup and Amdahl's Law

- Amdahl's law can be used to see the speedup. The speedup will not be uniform.
- It is purely based on Amdahl's law, where $S(W)$ is the theoretical speedup, $W$ is the number of workers and $f$ is the fraction of the execution that is sequential in nature.

$$S(W) = \frac{1}{f + \dfrac{1 - f}{W}}$$

- In words: the sequential part never speeds up, so it sets the ceiling at $1/f$.
- Take two clusters and two features. The assignment work per point is $3KD + K$, as seen before: $3 \times 2 \times 2 + 2 = 14$ operations.
- Compute the speedup for $W = 2$, $W = 4$ and $W = 8$ workers, and see the subsequent speedups.

### Worked example, step by step

Take $f = 0.05$ (assumed).

1. $W = 2$: $1/(0.05 + 0.95/2) = 1/0.525 = 1.90$.
2. $W = 4$: $1/(0.05 + 0.2375) = 3.48$.
3. $W = 8$: $1/(0.05 + 0.11875) = 5.93$.
4. The ceiling for any $W$ is $1/0.05 = 20$.

<Infographic
  src="/img/bits-mlso-m/s7-amdahl-assignment.png"
  alt='Speedup against workers from 1 to 8: a grey dashed ideal line, a green curve for 5 percent sequential that bends below it, and a red curve for 20 percent sequential that bends sooner.'
  caption="Where to look: 1. the grey line is the ideal. 2. the green curve (5% sequential) stays close. 3. the red curve (20% sequential) flattens at about 3.3 for 8 workers."
/>

- With $f = 0.2$ the speedups are 1.67, 2.50 and 3.33: the larger the sequential share, the sooner the curve flattens (the block's printed output above shows both rows).

## Latency Against Data Set Size

- The latency and the inertia can also be measured with scikit-learn, just for your own understanding.
- Plotting latency against data set size on logarithmic scales on both axes, as the data set size increases the latency increases almost linearly.
- Initially it may not look linear. At some point there are challenges: the initial random centroids may not have been the best way.
- That is where k-means++ becomes important. See [Lloyd in parallel and seeding](/docs/bits/mlso-madhusudhanan/session-7/lloyd-parallel-seeding).
- The class will continue in the next session.

## Common mistakes

- **Copying the data for every worker.** It multiplies the memory by the number of workers. Share one copy.
- **Using threads for Python number crunching.** The GIL lets one thread run Python code at a time. Use processes, or code that releases the lock.
- **Clustering unscaled features.** The feature with the largest numbers decides every distance.
- **Walking a matrix against its storage order.** Column access on a row-major array was several times slower in the example.
- **Treating Amdahl's ceiling as a target.** It is the best case, before communication.

## Practice questions

:::note Added for this site
- The class had no quiz; it said the worked examples may be set in the exam. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> 10 million records and 8 workers. What is the chunk size?</summary>

- $C = N/W = 10{,}000{,}000/8 = 1{,}250{,}000$ records per worker.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> The data rows $(1, 2), (3, 4), (5, 6)$ with 4-byte values. Where does the value 4 sit?</summary>

- Row-major order is $1, 2, 3, 4, 5, 6$, so the value 4 is the fourth number, at byte offset 12.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Compute the z-scores of 20, 30, 40, 50.</summary>

- Mean 35, standard deviation $\sqrt{125} = 11.18$.
- $-1.342, -0.447, 0.447, 1.342$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why does raw age and income clustering ignore age?</summary>

- Income's values run to a million while age runs to ninety, so income dominates the Euclidean distance.
- Standardising makes both features count equally.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Amdahl with $f = 0.2$ and $W = 8$?</summary>

- $1/(0.2 + 0.8/8) = 1/0.3 = 3.33$.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> In a two-worker parallel assignment, what is communicated, and what is not?</summary>

- Not communicated: the points and the distances, computed independently by each worker on its own chunk.
- Returned to the main process: only the labels, from which the hubs are recomputed.

</details>

## Go deeper

- Python documentation for `multiprocessing.shared_memory` (Python 3.9, the version used here).
- Session 1 notes: [Speedup, Amdahl's law and efficiency](/docs/bits/mlso-madhusudhanan/session-1/speedup-amdahl-efficiency).

## Check yourself

- I can explain shared memory and why processes help with the GIL.
- I can lay out a matrix in row-major order and find offsets.
- I can standardise features and run a two-worker assignment.
- I can bound the speedup with Amdahl's law.

## Where to go next

- The cheat sheet: [Session 7 cheat sheet](/docs/bits/mlso-madhusudhanan/session-7/cheatsheet).
- Related: [Parallel kNN](/docs/bits/mlso-madhusudhanan/session-5/parallel-knn).
