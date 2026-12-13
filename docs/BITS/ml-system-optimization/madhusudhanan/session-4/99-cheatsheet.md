---
id: bits-mlsom-s4-cheatsheet
title: "Cheat Sheet: Parallel Trees and Forests"
sidebar_label: "99 · Cheat sheet"
sidebar_position: 99
slug: /bits/mlso-madhusudhanan/session-4/cheatsheet
description: "One-page formulas and definitions for session 4, work and span, split search, partitioning, scheduling, histogram contention and random forests, followed by quick questions and answers."
tags: [bits, ml-system-optimization]
---

**In one line.** Share the independent work, count the dependent chain, and watch communication, load balance and contention.

:::note Source and status
- Class of Prof. Madhusudhanan B, 29 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Deck `MLSO_Session_5_new.pptx` (Parallel Trees and Forests); the class read slides 5 to 16. Slides 17 to 26 are in [From the slides: forests at scale](/docs/bits/mlso-madhusudhanan/session-4/slides-forests-at-scale). Notes from an earlier deck file (kNN to CNN) are in [the last chapter](/docs/bits/mlso-madhusudhanan/session-4/slides-kmeans-svm-gd-cnn).
- **Class quiz:** the recording contained no quiz, poll or list of end-of-class questions. The questions below are written for the site.
- Numbers come from the code in the chapters, run with Python 3.12.4 and numpy 2.5.5.
:::

## Formulas and definitions on one page

| Topic | Formula or definition | Example |
| --- | --- | --- |
| Work, span | $W$ total operations; $S$ longest dependent chain | $2 \times 10^9$ and 400 |
| Brent | $\max(W/P, S) \le T_P \le W/P + S$ | 2 000 000 to 2 000 400 |
| Average parallelism | $W/S$ | $5 \times 10^6$ |
| Cumulative count | $N_c(k) = \sum_{i \le k}[y_i = c]$ | 1, 2, 2, 3, 3, 3 |
| Gini | $1 - \sum p_c^2$ | 0.5 balanced |
| Weighted Gini | $\tfrac kn G_L + \tfrac{n-k}{n} G_R$ | 0.2500 at Rs 20K |
| Sync rounds | level-wise $\log_2 L$; leaf-wise $L - 1$ | 8 against 255 |
| Smaller child | $H_{\text{large}} = H_{\text{parent}} - H_{\text{small}}$ | 1000 - 300 = 700 |
| Ring all-reduce | $2(P-1)\alpha + 2\tfrac{P-1}{P}\tfrac mB$ | 5.39 ms at level 6 |
| Makespan bound | $C \ge \max(\max w, \sum w / P)$ | 14 for 9, 7, 6, 5, 5, 4, 3, 3 |
| LPT | longest first, least-loaded worker | 15 against 17 |
| Collisions | $\tfrac{k(k-1)}{2}\sum_b p_b^2$ | 1.9375 and 243.22 |
| Forest | $\hat y = \tfrac1T\sum_t f_t(x)$ | vote or average |
| Forest time | $T_{\text{parallel}} \approx T_{\text{serial}}/P$, $S_{\max} \approx P$ if $T \ge P$ | 1000 trees: 2000 s to 2 s |
| Poisson weight | $P(K=k) = e^{-1}/k!$ | 0.3679, 0.3679, 0.1839 |

## Quick questions and answers

<details>
<summary><strong>Q1.</strong> What are work and span?</summary>

- Work $W$ is the total number of unit operations.
- Span $S$ is the longest chain of dependent operations, the critical path.

</details>

<details>
<summary><strong>Q2.</strong> What does Brent's theorem say?</summary>

- $\max(W/P,\ S) \le T_P \le W/P + S$.
- The lower side is a floor no schedule beats; the upper side is reached by ideal scheduling that ignores network and memory cost.

</details>

<details>
<summary><strong>Q3.</strong> What is the average parallelism, and what happens above it?</summary>

- $W/S$.
- For $P \gg W/S$ the job is span bound and extra processors do not help.

</details>

<details>
<summary><strong>Q4.</strong> In the invoice audit, what are $W$ and the work per worker?</summary>

- $10^6 \times 100 \times 20 = 2 \times 10^9$ checks.
- With 1000 workers each does $2 \times 10^6$.

</details>

<details>
<summary><strong>Q5.</strong> Why sort once in a split search?</summary>

- The running class counts then give every threshold in one pass.
- Rescanning costs $n$ per threshold.

</details>

<details>
<summary><strong>Q6.</strong> What is the cumulative class count?</summary>

- $N_c(k) = \sum_{i \le k} [y_i = c]$, the count of class $c$ among the first $k$ sorted samples.

</details>

<details>
<summary><strong>Q7.</strong> What is Gini impurity and its two key values?</summary>

- $G = 1 - \sum p_c^2$.
- Pure node 0; balanced binary node 0.5.

</details>

<details>
<summary><strong>Q8.</strong> How is a split scored?</summary>

- Weighted Gini: $\tfrac{k}{n}G_L + \tfrac{n-k}{n}G_R$.
- The bigger child counts for more.

</details>

<details>
<summary><strong>Q9.</strong> What did the six-transaction example give?</summary>

- Cuts after Rs 10K to 50K score 0.4000, 0.2500, 0.4444, 0.2500, 0.4000.
- The best cut is Rs 20K (tied with 40K).

</details>

<details>
<summary><strong>Q10.</strong> Level-wise against leaf-wise growth?</summary>

- Level-wise splits all nodes of a depth together: $\log_2 L$ synchronisations.
- Leaf-wise splits the best leaf each time: up to $L - 1$.

</details>

<details>
<summary><strong>Q11.</strong> Synchronisations for 256 leaves?</summary>

- 8 against 255, a ratio of about 32.

</details>

<details>
<summary><strong>Q12.</strong> Why does the link between racks matter?</summary>

- NVLink makes synchronisation cheap; Ethernet makes it a bottleneck.
- Optimise within a rack where possible.

</details>

<details>
<summary><strong>Q13.</strong> Horizontal against vertical partitioning?</summary>

- Horizontal: each worker holds some rows and all features.
- Vertical: each worker holds all rows and some features.

</details>

<details>
<summary><strong>Q14.</strong> Which partition is easier to balance and which uses more memory?</summary>

- Horizontal is easier to balance.
- Vertical needs more memory because each worker holds all rows.

</details>

<details>
<summary><strong>Q15.</strong> What is locality?</summary>

- Storing data near the compute that uses it, to avoid moving it across slow links.

</details>

<details>
<summary><strong>Q16.</strong> State the smaller-child relation.</summary>

- $H_{\text{large}} = H_{\text{parent}} - H_{\text{small}}$.
- Scan only the smaller child, which has at most half the parent's samples.

</details>

<details>
<summary><strong>Q17.</strong> What is the saving for 300 and 700?</summary>

- Scan 300 not 1000: 70 percent saved, speedup 3.33.

</details>

<details>
<summary><strong>Q18.</strong> Compute per level for $10^7 \times 200$ on 32 workers?</summary>

- $6.25 \times 10^7$ updates per worker, 62.5 ms at 1 ns each.

</details>

<details>
<summary><strong>Q19.</strong> Ring all-reduce time?</summary>

- $2(P-1)\alpha + 2\tfrac{P-1}{P}\tfrac{m}{B}$.

</details>

<details>
<summary><strong>Q20.</strong> Row against column totals in the worked problem?</summary>

- About 1.08 s for rows and 0.84 s for columns (with $\alpha = 5\,\mu$s and 10 GB/s assumed).
- Rows with the smaller-child trick: at most 0.57 s.

</details>

<details>
<summary><strong>Q21.</strong> What is the makespan and its lower bound?</summary>

- Time of the last job to finish.
- $C \ge \max(\max_j w_j,\ \sum_j w_j / P)$.

</details>

<details>
<summary><strong>Q22.</strong> What is LPT?</summary>

- Sort tasks longest first and give each to the least-loaded worker.
- Cost: $K \log K$ for the sort plus $K \log P$ for the assignments.

</details>

<details>
<summary><strong>Q23.</strong> What did LPT do on 9, 7, 6, 5, 5, 4, 3, 3 over 3 workers?</summary>

- Makespan 15 against 17 for round robin; optimum 14; lower bound 14.

</details>

<details>
<summary><strong>Q24.</strong> What is a race condition on a histogram?</summary>

- Two threads read 10 and both write 11 instead of 12: one update is lost.
- Atomic add makes read-modify-write indivisible.

</details>

<details>
<summary><strong>Q25.</strong> Expected colliding pairs?</summary>

- $\tfrac{k(k-1)}{2}\sum_b p_b^2$.
- 32 threads over 256 uniform bins: 1.9375; with 70 percent in one bin: 243.22.

</details>

<details>
<summary><strong>Q26.</strong> What is a privatised histogram?</summary>

- Each block counts in fast local memory, then the local histograms are merged into the global one.

</details>

<details>
<summary><strong>Q27.</strong> How many nodes are at depth 40 of a complete binary tree?</summary>

- $2^{40} \approx 1.1 \times 10^{12}$ at the last level, $2^{41} - 1$ in all.

</details>

<details>
<summary><strong>Q28.</strong> What are the four levels of forest parallelism?</summary>

- Tree, node, feature and data level, plus hybrid combinations.
- Tree-level speedup stops at the number of trees $T$.

</details>

<details>
<summary><strong>Q29.</strong> What does a random forest predict?</summary>

- $\hat y = \tfrac1T\sum_t f_t(x)$: average for regression, majority vote for classification.

</details>

<details>
<summary><strong>Q30.</strong> What does the Poisson bootstrap give?</summary>

- Each row gets a weight with $P(K=k) = e^{-1}/k!$ instead of being copied.
- About 36.8 percent of rows have weight 0; the total weight is Poisson with mean $N$, not exactly $N$.

</details>

## Where to go next

- Back to [Before you start](/docs/bits/mlso-madhusudhanan/session-4/before-you-start) or the first chapter, [Work, span and Brent's theorem](/docs/bits/mlso-madhusudhanan/session-4/work-span-brent).
