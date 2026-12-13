---
id: bits-mlsom-num-kmeans
title: "Distributed K-Means numericals"
sidebar_label: "7 · Distributed K-Means (Webinar 2)"
sidebar_position: 7
slug: /bits/mlso-madhusudhanan/numericals/kmeans
description: "Numericals on distributed K-Means for ML System Optimization: cost per Lloyd iteration, MapReduce speedup with Amdahl, mini-batch speedup, partition memory, broadcast vs shuffle size, the k-means++ bound and GMM covariance size, from Webinar 2 and the comprehensive paper."
tags: [bits, ml-system-optimization, exam]
---

**In one line.** One Lloyd iteration costs about $2Nkd$ FLOPs, divides perfectly across workers, and leaves a small serial reduce that Amdahl turns into a hard ceiling.

:::tip Before you start

- [Speedup, Amdahl and efficiency](/docs/bits/mlso-madhusudhanan/session-1/speedup-amdahl-efficiency).
- [Slides: k-means, SVM, GD and CNN](/docs/bits/mlso-madhusudhanan/session-4/slides-kmeans-svm-gd-cnn).
- Reading time: about 25 minutes. After this page you can:
  - compute the time and speedup of one distributed K-Means iteration;
  - size the broadcast (centres) against the shuffle (points);
  - estimate the gain of mini-batch K-Means.

:::

:::note Source and status
- Sources: Webinar 2 deck `KMeans_Webinar2_v2.pdf`, `KMeans_Webinar3_Handout.docx` and the notebook `Webinar3_KMeans_CLZG516.ipynb` (the file names say Webinar 2 and Webinar 3 for the same session); EC-3 Q3 (24 May 2026).
- Webinar 1 (concurrency and Dask) was also read. It has no numerical problems, so it has no section here.
- Every number was recomputed with Python 3.9.6 and numpy 1.26.4 on 11 December 2026.
:::

## In 30 seconds

- Assign is cheap and parallel: each point finds its nearest centre with no communication.
- Update needs a shuffle or tree reduce: points of one cluster are on many machines.
- Like a sorting office: every clerk labels their own letters (map), but all letters for one street must meet in one bag (shuffle).

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| WSSSE | Sum of squared distances to the nearest centre | Lower is tighter |
| Lloyd iteration | Assign every point, then recompute every centre | Cost $O(Nkd)$ |
| Broadcast | Send the small centres to every worker | $k d$ numbers |
| Shuffle | Move data between workers to group by key | Points by cluster id |
| Mini-batch | Use b sampled points per iteration | $b \approx \sqrt n$ |

## The idea in plain words

- Per iteration: $N k$ distances of d dimensions, about $2Nkd$ FLOPs (a subtract and a multiply-add per dimension).
- Data parallelism divides this by p. Any serial part (driver work, the final reduce) caps speedup by Amdahl.

### Worked example, step by step

1. MNIST: n = 70 000, d = 784, k = 10.
2. Distance terms per iteration: $70\,000 \times 10 \times 784 = 5.49 \times 10^8$.
3. At about 2 FLOPs per term: $1.1 \times 10^9$ FLOPs per iteration.

$$
T_{iter} = \frac{2 N k d}{p \cdot F}
$$

- In words: total distance work divided by all processors' FLOP rate.

## Topic 16: Distributed K-Means

**Marks if asked:** 4 to 6. **Chance:** mid-sem 15%, compre 65% (EC-3 Q3, solved in [past papers](/docs/bits/mlso-madhusudhanan/numericals/past-papers)).

### Problem 16.1 (Lloyd's Algorithm, Step by Step)

> MNIST: n = 70 000 images, d = 784, k = 10. Distance terms per Lloyd iteration? With maxIter = 20, total terms?

**Solution.** $5.488 \times 10^8$ per iteration; $1.098 \times 10^{10}$ for 20 iterations.

### Problem 16.2 (Mini-Batch K-Means: Theory and Algorithm)

> Batch size b ≈ √n for MNIST. Find b and the per-iteration speedup over full Lloyd ($O(bkd)$ vs $O(nkd)$).

**Solution.** $\sqrt{70\,000} = 264.6$, so b ≈ 265; speedup $70\,000/265 = 264$, the "about 250×" figure, at a 2 to 5% WSSSE cost.

### Problem 16.3 (Tuning Distributed K-Means on Spark)

> Each partition holds about $(n/P) \times d \times 8$ bytes. MNIST with 16 partitions? And `spark.sql.shuffle.partitions` for 4 cores using the 2 to 4 × cores rule?

**Solution.** $70\,000/16 \times 784 \times 8 = 27.4$ MB (26.2 MiB) per partition. Shuffle partitions 8 to 16.

### Problem 16.4 (Spark Deployment Architecture: broadcast vs shuffle)

> k = 10 centres of d = 784 doubles are broadcast to 16 executors each iteration. Size of the broadcast vs the dataset (70 000 × 784 doubles)?

**Solution.** Centres $10 \times 784 \times 8 = 62\,720$ B (63 KB); sent to 16 executors, 1.0 MB in total. Dataset $70\,000 \times 784 \times 8 = 439$ MB, about 440 times the whole broadcast. Broadcasting centres is cheap; moving points is not.

### Problem 16.5 (K-Means++ Seeding; Gaussian Mixture Models)

> The k-means++ bound is $E[WSSSE] \le 8(\ln k + 2)\,OPT$. Value for k = 10? A full GMM covariance per component in d = 784 has how many entries?

**Solution.** $8(\ln 10 + 2) = 8 \times 4.30 = 34.4$. Covariance $784^2 = 614\,656$ entries per component; use diagonal covariance or PCA (784 → 50 keeps about 95% of variance).

## Code you can run

This script recomputes every number on this page and runs a tiny Lloyd iteration to show assign and update.

```python
import math
import numpy as np

n, d, k = 70_000, 784, 10
print("16.1", n * k * d, 20 * n * k * d)
b = round(math.sqrt(n))
print("16.2", round(math.sqrt(n), 1), b, round(n / b, 1))
print("16.3", round(n / 16 * d * 8 / 1e6, 2), round(n / 16 * d * 8 / 2**20, 2))
cent = k * d * 8
print("16.4", cent, cent * 16, round(n * d * 8 / 1e6, 1), round(n * d * 8 / (cent * 16)))
print("16.5", round(8 * (math.log(10) + 2), 2), d**2)
f = 2 * 4e8 * 100 * 128
print("EC3", f / 20e9, f / 20e9 / 400, round(1 / (0.05 + 0.95 / 400), 2))

rng = np.random.default_rng(42)
X = np.vstack([rng.normal(0, 0.5, (50, 2)), rng.normal(5, 0.5, (50, 2))])
C = X[[0, 99]].copy()
for it in range(3):
    dist = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
    lab = dist.argmin(axis=1)
    wssse = dist[np.arange(len(X)), lab].sum()
    C = np.array([X[lab == j].mean(axis=0) for j in range(2)])
    print("iter", it, "sizes", np.bincount(lab).tolist(), "WSSSE", round(float(wssse), 2))
```

**Reading the output.**

- `16.4 62720 1003520 439.0 438`: even counting all 16 copies, the broadcast is about 440 times smaller than the data.
- `EC3 512.0 1.28 19.09`: the past-paper answer again.
- `iter` lines: cluster sizes 50 and 50, and WSSSE that never increases, as Lloyd's monotone-decrease theorem says.

**Line by line.**

- `dist.argmin(axis=1)` is the assign (map) step: no other point is needed.
- `X[lab == j].mean(axis=0)` is the update (reduce) step: it needs every point of cluster j, which is why a cluster run needs a shuffle or tree reduce.

## Common mistakes

- Using $Nkd$ as FLOPs without the factor 2 when the question gives $2Nkd$. Use the formula the question states.
- Applying Amdahl to time instead of speedup. $S = 1/((1-P) + P/p)$; then $T = T_{seq}/S$.
- Saying K-Means "shuffles the centres". Centres are broadcast; points (or per-cluster partial sums) are shuffled or reduced.

## Practice questions

:::note Added for this site
- These problems are written for this site, in the style of EC-3 Q3.
:::

<details>
<summary><strong>Q1 (Easy).</strong> N = 10⁹, d = 64, k = 50, 2Nkd FLOPs, 25 GFLOPS per processor. T_seq?</summary>

- $2 \times 10^9 \times 50 \times 64 = 6.4 \times 10^{12}$ FLOPs; $/2.5 \times 10^{10} = 256$ s.

</details>

<details>
<summary><strong>Q2 (Medium).</strong> Same job on p = 200 with 2% serial work. Speedup at 200, at infinity, and the parallel time?</summary>

- $S = 1/(0.02 + 0.98/200) = 1/0.0249 = 40.2$; $S_\infty = 50$.
- $T = 256/40.2 = 6.37$ s.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Mini-batch K-Means on n = 10⁶ with b = √n. Per-iteration speedup over Lloyd?</summary>

- $b = 1\,000$; speedup $10^6/10^3 = 1\,000$× per iteration (more iterations are usually needed).

</details>

<details>
<summary><strong>Q4 (Stretch).</strong> Each worker sends k partial sums (d doubles each) and k counts (8 bytes) per iteration. k = 100, d = 128, 400 workers. Bytes to the reducer per iteration?</summary>

- Per worker $100 \times (128 \times 8 + 8) = 103\,200$ B.
- All workers $400 \times 103\,200 = 41.3$ MB, tiny next to the $4 \times 10^8 \times 128 \times 8 = 410$ GB of points.

</details>

## Go deeper

- D. Arthur and S. Vassilvitskii, "k-means++", SODA 2007; B. Bahmani et al., "Scalable k-means++", VLDB 2012 (both cited in the webinar deck).
- D. Sculley, "Web-scale k-means clustering", WWW 2010.

## Check yourself

- I can compute T_seq, T_parallel and the Amdahl ceiling for distributed K-Means.
- I can explain why assign is narrow and update is wide.
- I can estimate the speedup of mini-batch K-Means.

## Where to go next

- Next: [Model paper 1 (mid-semester)](/docs/bits/mlso-madhusudhanan/numericals/model-paper-1).
- Related: [Past-paper numericals](/docs/bits/mlso-madhusudhanan/numericals/past-papers).
