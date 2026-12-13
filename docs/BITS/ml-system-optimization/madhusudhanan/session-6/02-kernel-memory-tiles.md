---
id: bits-mlsom-s6-kernel-memory-tiles
title: "Kernel Matrix Memory and Parallel Tiles"
sidebar_label: "2 · Kernel memory and tiles"
sidebar_position: 2
slug: /bits/mlso-madhusudhanan/session-6/kernel-memory-tiles
description: "How many bytes the kernel matrix needs for 10 thousand, 100 thousand and a million samples, why a million samples needs 100 GPUs, and how cutting the matrix into tiles shares the arithmetic with no communication."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';
import MlsomKernelWallLab from '@site/src/components/viz/MlsomKernelWallLab';

**In one line.** The kernel matrix has $n^2$ entries, so memory runs out long before arithmetic does, but each entry depends on only two samples, so the arithmetic splits into tiles with no talking between processors.

:::tip Before you start
- The kernel matrix and the RBF kernel: [SVM, dual and kernel](/docs/bits/mlso-madhusudhanan/session-6/svm-dual-kernel).
- Bytes per number (FP64, FP32, FP16): [TPU generations](/docs/bits/mlso-madhusudhanan/session-5/tpu-generations).
- Reading time: about 35 minutes, plus 2 minutes to run the code. After this chapter you can:
  - compute the memory of the kernel matrix for any $n$ and any precision, and the number of 80 GB GPUs it needs;
  - split the matrix into tiles and count the work per processor;
  - explain why computing the matrix is easy to parallelise even though training is not.
:::

:::note Source and status
- Class of Prof. Madhusudhanan B, 12 December 2026, with the deck `MLSO_Session_6.pptx`.
- Three code blocks were run with Python 3.9.6 and numpy 1.26.4. The lab was type-checked and its numbers were cross-checked against the code here.
- An H100 with 80 GB of memory is the GPU used in the examples. The 20 TFLOP/s figure used later is the deck's assumed value.
- There was no quiz.
:::

## In 30 seconds

- Storing every pairwise similarity for a million customers needs about 8 terabytes.
- Everyday example: a seating chart that records how well every guest knows every other guest. Add guests and the chart grows as the square.
- Analogy: the arithmetic is cheap and can be shared among helpers, but the chart is a wall that no single desk can hold.
- Result: a million samples in double precision needs 100 GPUs of 80 GB. Smaller numbers, tiles and caching are the way out.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Kernel matrix | The table of $K(x_i, x_j)$ for every pair | $n \times n$ numbers |
| FP64, FP32, FP16 | 8, 4 and 2 bytes per number | 4 bytes for FP32 |
| VRAM | The memory on a GPU | 80 GB on an H100 |
| Embarrassingly parallel | Pieces that need no talking | One kernel entry per pair |
| Tile | A rectangular block of the matrix | A $2 \times 2$ corner of the $4 \times 4$ grid |
| GEMM | General matrix multiplication | One tile is one GEMM plus an exponential |

## The Cost of the Kernel

- Understanding the cost of the kernel makes it easy to understand how many GPUs are required.
- The kernel matrix $K \in \mathbb{R}^{n \times n}$ has $n^2$ entries.
- With $D$ features per sample the time is $O(n^2 D)$ and the memory is $O(n^2)$.

$$T_K = O(n^2 D), \qquad M_K = O(n^2), \qquad M_K = 8\,n^2 \ \text{bytes in FP64}$$

- In words: the work is one distance over $D$ features for each of $n^2$ pairs, and the storage is one number per pair.
- Assume floating point 64 (FP64): one value takes 8 bytes. With FP32 one value takes 4 bytes.

### Worked example, step by step

1. $n = 10^{4}$ samples. The entries are $10^{4 \times 2} = 10^{8}$. At 8 bytes each that is $0.8$ GB.
2. $n = 10^{6}$ samples (10 lakh, or one million). The entries are $10^{12}$. At 8 bytes each that is about 8 terabytes.
3. A standard H100 GPU has 80 GB. With 10,000 samples the matrix fits.
4. With 100,000 samples the matrix needs 80 GB and the entire GPU is occupied. Once it is entirely occupied, working on it is not possible at all.
5. With 8 terabytes and 80 GB of VRAM per GPU, $8\ \text{TB} / 80\ \text{GB} = 100$ GPUs for a million records. That is not feasible.

<Infographic
  src="/img/bits-mlso-m/s6-kernel-memory-vs-n.png"
  alt='Log-log line of kernel matrix memory in gigabytes against training samples: 0.8 GB at 10 thousand samples, 80 GB at 100 thousand, 8 terabytes at a million, crossing the one 80 GB GPU line.'
  caption="Where to look: 1. the dashed line is one 80 GB GPU. 2. the curve crosses it at 10^5 samples. 3. at 10^6 the matrix is 8 TB."
/>

```python
GPU_GB = 80
print(f"{'samples':>9} {'entries':>10} {'FP64':>9} {'FP32':>9} {'FP16':>9}")
for n in [10**4, 10**5, 10**6]:
    row = [n * n * b / 1e9 for b in (8, 4, 2)]
    print(f"{n:>9,} {n*n:>10.0e} " + " ".join(f"{v:>7,.1f}GB" for v in row))
n = 10**6
for name, b in [("FP64", 8), ("FP32", 4), ("FP16", 2)]:
    total = n * n * b / 1e9
    print(f"{name}: {total:,.0f} GB needs {-(-total // GPU_GB):.0f} GPUs of {GPU_GB} GB")
```

Output:

```text
  samples    entries      FP64      FP32      FP16
   10,000      1e+08     0.8GB     0.4GB     0.2GB
  100,000      1e+10    80.0GB    40.0GB    20.0GB
1,000,000      1e+12 8,000.0GB 4,000.0GB 2,000.0GB
FP64: 8,000 GB needs 100 GPUs of 80 GB
FP32: 4,000 GB needs 50 GPUs of 80 GB
FP16: 2,000 GB needs 25 GPUs of 80 GB
```

**Reading the output.**

- FP64 reproduces 0.8 GB, 80 GB and 8,000 GB (8 TB), and 100 GPUs for a million samples.
- Each step to a smaller number format halves the bill: FP32 needs 50 GPUs and FP16 needs 25.
- A wrong value would be 10 times off at each row, which would mean the matrix was counted as $n \times D$ instead of $n \times n$.

**Line by line.**

- `-(-total // GPU_GB)` is a ceiling division: 8,000 GB over 80 GB is exactly 100, and any remainder would round up.

## How to Optimise

- How do I optimise it? Otherwise this is going to be very expensive.
- One way is to convert to FP32. The requirement comes down by 50%.
- It can go to FP16 too. For 1,000,000 records the memory requirement comes down to 2 terabytes.
- On a logarithmic graph the memory growth is almost quadratic. Quadratic memory growth can dominate system design.
- The arithmetic itself is highly parallelisable and so is each comparison. But the data growth is extremely high.

<MlsomKernelWallLab />

**What each control does.**

- samples n: 10^3 to about 3 million, on a log slider.
- precision: FP64, FP32 or FP16 for the full kernel matrix.
- cascade parts P: how many partitions the data is cut into (the next chapter explains cascades).
- random features D: the width of the random-feature map (also the next chapter).

**Try it yourself.**

1. Leave the defaults (one million samples, FP32). The full matrix is 4 TB, and the readout says 50 GPUs of 80 GB.
2. Switch the precision to FP16. The bar drops by half to 2 TB and the GPU count to 25.
3. Set P to 64 and the precision back to FP32. One cascade part falls from 15.6 GB (at P = 16) to about 1.0 GB, because a part has $(n/P)^2$ entries: four times more parts make each part 16 times smaller.

## Parallel Kernel Computation

- How do I parallelise this?
- Each kernel entry depends only on the two corresponding samples. The similarity between customer 1 and customer 2 can be computed independently of the similarity between customer 20 and customer 21.
- So this is an embarrassingly parallel piece of work. Comparison is not a challenge at all, because it is parallel.
- Divide the kernel matrix into rectangular tiles and assign each processor one or more tiles.
- Take a $4 \times 4$ tile layout split across 4 processes. Only the upper triangle needs to be computed; the others are mirrors.
- There are only 10 unique tiles instead of 16, because the grey tiles mirror the others.

<Infographic
  src="/img/bits-mlso-m/s6-kernel-tiling-four-processors.png"
  alt='A four by four grid of tiles coloured by processor P1 to P4 on and above the diagonal, with grey tiles marked mirror below the diagonal.'
  caption="Where to look: 1. ten coloured tiles do the work. 2. the six grey tiles are copies. 3. each processor owns two or three tiles."
/>

<Infographic
  src="/img/bits-mlso-m/s6-kernel-heatmap-tiles.png"
  alt='Left: a heat map of an RBF kernel matrix of 40 points in four clusters with dark blocks along the diagonal. Right: the four by four tile layout with ten computed tiles and six mirrors.'
  caption="Where to look: 1. the dark blocks on the left are similar points. 2. the black grid is the tile split. 3. only the coloured tiles on the right are computed."
/>

- Each tile gives one general matrix multiplication plus an element-wise operation.
- Per processor the work is $n^2 D / (2P)$, where $P$ is the number of processes. The 2 comes from the symmetry.
- Here $n$ is the number of rows and $D$ the number of features.

$$T_K(P) \approx \frac{n^2 D}{2P}$$

- In words: half the pairs, shared out evenly among $P$ processors.

### Worked example, step by step

1. $n = 100{,}000$ and $D = 100$ features. $n^2 D = 10^{10} \times 10^{2} = 10^{12}$.
2. Halved by symmetry: $5 \times 10^{11}$ distance terms.
3. With $P = 8$ GPUs: $5 \times 10^{11} / 8 = 6.25 \times 10^{10}$ per GPU.
4. Fortunately there is no communication until the tiles are used.

- The RBF distance is $\lVert x_i - x_j \rVert^2$, which expands to the norm of $x_i$ squared plus the norm of $x_j$ squared minus $2\,x_i^{\top} x_j$. There is a transpose when multiplying $x_i$ with $x_j$.

$$\lVert x_i - x_j \rVert^{2} = \lVert x_i \rVert^{2} + \lVert x_j \rVert^{2} - 2\,x_i^{\top} x_j$$

- In words: the two squared lengths are computed once per sample, and the cross term for a whole tile is one matrix product.
- This is the classic example where symmetry reduces the work. The computation is embarrassingly parallel: kernel construction is highly parallelisable.

```python
tiles = 4
unique = tiles * (tiles + 1) // 2
print("4 x 4 tiles:", tiles * tiles, "total,", unique, "unique,", tiles * tiles - unique, "mirrors")
n, d, p = 10**5, 100, 8
terms = n * n * d / 2
print(f"unique distance terms: {terms:.2e}")
print(f"per processor on P = {p}: {terms / p:.3e}")
n_big = 10**6
print(f"n = 10^6 on P = {p}: {n_big * n_big * d / 2 / p:.3e} per processor")
```

Output:

```text
4 x 4 tiles: 16 total, 10 unique, 6 mirrors
unique distance terms: 5.00e+11
per processor on P = 8: 6.250e+10
n = 10^6 on P = 8: 6.250e+12 per processor
```

```python
import numpy as np

rng = np.random.default_rng(1)
n, d, gamma = 600, 20, 0.05
x = rng.normal(size=(n, d))
direct = np.exp(-gamma * ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1))

norms = (x ** 2).sum(1)
gemm = np.exp(-gamma * (norms[:, None] + norms[None, :] - 2 * x @ x.T))
print("direct versus norm expansion, largest difference:", float(np.abs(direct - gemm).max()))

p = 4
cuts = np.linspace(0, n, p + 1).astype(int)
tiles = {}
for i in range(p):
    for j in range(i, p):
        xi, xj = x[cuts[i]:cuts[i + 1]], x[cuts[j]:cuts[j + 1]]
        ni, nj = (xi ** 2).sum(1), (xj ** 2).sum(1)
        tiles[(i, j)] = np.exp(-gamma * (ni[:, None] + nj[None, :] - 2 * xi @ xj.T))
print("tiles computed:", len(tiles), "of", p * p)

full = np.zeros((n, n))
for (i, j), t in tiles.items():
    full[cuts[i]:cuts[i + 1], cuts[j]:cuts[j + 1]] = t
    full[cuts[j]:cuts[j + 1], cuts[i]:cuts[i + 1]] = t.T
print("rebuilt from upper tiles and mirrors, largest difference:", float(np.abs(full - direct).max()))
print("entries computed:", sum(t.size for t in tiles.values()), "of", n * n)
```

Output:

```text
direct versus norm expansion, largest difference: 1.4432899320127035e-15
tiles computed: 10 of 16
rebuilt from upper tiles and mirrors, largest difference: 1.4432899320127035e-15
entries computed: 225000 of 360000
```

**Reading the output.**

- 10 of 16 tiles are unique, and 100,000 samples on 8 GPUs give $6.25 \times 10^{10}$ terms each, as in the worked example.
- The norm expansion matches the direct distances to about $10^{-15}$: only rounding differs.
- Rebuilding the whole matrix from the 10 upper tiles and their mirrors gives an identical matrix.
- The 10 tiles hold 225,000 of 360,000 entries, not 10/16 = 62.5% by luck: the four diagonal tiles are computed in full even though half of each is a mirror.

**Line by line.**

- `x @ x.T` is the GEMM for one whole tile. `norms[:, None] + norms[None, :]` adds the two squared lengths by broadcasting.
- `t.T` is the mirror tile placed below the diagonal.

:::note From the slides
- Load balance: diagonal tiles hold only about half as many unique entries, so a balanced split counts entries, not tiles.
- Tile size: a $t \times t$ tile reads $2td$ input values to produce $t^2$ outputs, so its arithmetic intensity grows with $t$. Larger tiles keep GPUs compute-bound until they no longer fit in memory.
:::

## Does Parallel Kernels Mean Parallel Training?

- We have shown that kernel construction is highly parallelisable.
- Does that mean the SVM training procedure is equally parallelisable? Definitely not.
- The optimisation has dependencies between successive iterations. That is the next chapter.

## Common mistakes

- **Sizing a GPU by arithmetic.** A GPU can do the arithmetic; the matrix is what does not fit. Check bytes first.
- **Assuming FP16 is free.** It cuts the memory to a quarter of FP64, but kernel values near 0 and 1 lose precision.
- **Computing the mirror tiles.** The matrix is symmetric, so computing both halves wastes half the work.
- **Balancing by tile count.** Diagonal tiles hold fewer unique entries, so equal counts of tiles are not equal work.

## Practice questions

:::note Added for this site
- The class had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> How much memory does a $10^{4} \times 10^{4}$ kernel matrix need in FP64?</summary>

- $10^{8}$ entries times 8 bytes is $0.8$ GB.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> How many 80 GB GPUs hold the full FP64 kernel matrix for a million samples?</summary>

- 8 TB divided by 80 GB is 100 GPUs.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Switching FP64 to FP16, what happens to the memory of a million-sample matrix?</summary>

- FP64 is 8 TB. FP32 is 4 TB. FP16 is 2 TB.
- That is a quarter of FP64, so 25 GPUs instead of 100.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A $4 \times 4$ tile layout is split across 4 processors. How many tiles are computed?</summary>

- Only the upper triangle including the diagonal: $4 \times 5 / 2 = 10$ tiles instead of 16.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> $n = 10^{5}$, $D = 100$, $P = 8$. How many distance terms does each GPU compute?</summary>

- Unique terms: $n^2 D / 2 = 5 \times 10^{11}$.
- Per GPU: $5 \times 10^{11} / 8 = 6.25 \times 10^{10}$.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Why does an easy-to-parallelise matrix not make SVM training easy to parallelise?</summary>

- Computing the entries is independent work. Training is an iteration where each step depends on the last.
- Memory also remains: the matrix must be stored or recomputed on demand.

</details>

## Go deeper

- The cost model: Platt, "Sequential minimal optimization", 1998.
- The norm expansion for distance matrices appears in the [Parallel kNN](/docs/bits/mlso-madhusudhanan/session-5/parallel-knn) chapter.

## Check yourself

- I can compute kernel-matrix memory for any $n$ and precision.
- I can say how many 80 GB GPUs a given matrix needs.
- I can split a matrix into tiles and count the unique ones.
- I can explain why computing entries is parallel but training is sequential.

## Where to go next

- Next: [SMO, Caching, Cascade and Random Features](/docs/bits/mlso-madhusudhanan/session-6/smo-cache-cascade-features).
- Related: [Strong and weak scaling](/docs/bits/mlso-madhusudhanan/session-5/clusters-and-scaling).
