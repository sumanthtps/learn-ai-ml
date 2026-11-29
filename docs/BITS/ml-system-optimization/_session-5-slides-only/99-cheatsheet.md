---
id: bits-mlso-s5-cheatsheet
title: "Session 5 cheatsheet: parallel trees and forests"
sidebar_label: "99 · Cheatsheet"
sidebar_position: 99
slug: /bits/ml-system-optimization/session-5/cheatsheet
description: "One-page formulas, definitions and 28 quick questions covering work and span, scans, partitioning, subtraction, LPT, GPU histograms, forests, inference, out-of-bag error and boosting."
tags: [bits, ml-system-optimization]
---

**In one line.** Tree learning has huge work and a short span; pick what to cut (rows, columns, subtrees, trees) by what it makes you communicate.

:::note Source and status
- Follows deck 5 only (no recording yet); to be rebuilt in class order when the recording is available.
- Numbers are the model-based values from the three chapters, each printed by a run.
:::

## Formulas and definitions

| Idea | Formula or rule | In words |
| --- | --- | --- |
| Brent's bound | $T_P \le W/P + S$ | Shared work plus the unshareable chain |
| Parallelism | $W/S$ | Most workers the job can keep busy |
| Level-wise tree | $W = O(ndh)$, $S = O(h\log n)$, $W/S = O(nd/\log n)$ | Wide and short |
| Class count scan | $N_c(k) = \sum_{i\le k}[y_{(i)} = c]$ | Running count per class |
| Split impurity | $G(k) = \tfrac{k}{n}G_L + \tfrac{n-k}{n}G_R$ | Weighted Gini of both sides |
| Scan cost | $O(n/P + \log P)$ | Local scans plus a combine tree |
| Synchronisations | level-wise $\log_2 L$, leaf-wise $L-1$ | One reduction per pass |
| Row traffic | $V_h(\ell) = N_\ell\,d\,b\,c\,s$ | Doubles per level |
| Column traffic | $V_v = n/8$ bytes | One bit per sample |
| Subtraction | $H_{\text{large}} = H_{\text{parent}} - H_{\text{small}}$ | Scan only the smaller child |
| Level cost with subtraction | $C \le nd/2 + N_\ell\,dbc$ | Half the scan plus cheap subtractions |
| Ring all-reduce | $2\tfrac{P-1}{P}\tfrac{V}{B} + 2(P-1)\alpha$ | Almost twice the data, plus latency hops |
| Makespan bound | $C^* \ge \max(\sum w_j/P, \max w_j)$ | Perfect sharing or the biggest task |
| LPT guarantee | $C_{\text{LPT}} \le (4/3 - 1/3P)\,C^*$ | Never a third worse |
| GPU collisions | $k(k-1)/(2b)$ | Pairs of threads times chance of the same bin |
| Privatised histogram | $\tfrac{nd}{N_{\text{threads}}}t_{\text{atomic}} + N_{\text{blocks}}dbc\,t_{\text{merge}}$ | Cheap updates plus one merge |
| Forest parallelism | $P_{\text{tree}} \le T$, $P_{\text{node}} \le 2^\ell$, $P_{\text{feat}} \le m$ | Ceiling per level |
| Hybrid | $P_{\text{tree}} \times P_{\text{inside}}$ | Multiply two levels |
| Poisson weight | $P(K=k) \to e^{-1}/k!$ | Bootstrap copy count |
| Tree cost | $C \approx \kappa\cdot 0.632n\cdot m\cdot h$ | Distinct samples times features times levels |
| Subsampling saving | $d/m = \sqrt{d}$ | 20 times for $d = 400$ |
| Broadcast | $D/B + \alpha\log_2 N$ | Replicate once |
| Shard traffic | $T\sum_\ell V_h(\ell)$ | Histograms in every tree |
| Inference work | $QTh$ | Node visits |
| Oblivious leaf | $\sum_k 2^k[x_{f_k} > t_k]$ | One bit per level |
| OOB votes | $V = \sum_p V_p$, error from $\arg\max_c V$ | One reduction |
| Boosting | $F_m = F_{m-1} + \nu h_m$ | Sequential trees |
| Spans | $T_\infty^{RF} \approx t_{\text{tree}}$, $T_\infty^{GB} \ge Mt_{\text{serial}}$ | Forest one tree, boosting $M$ serial parts |
| Cost model | $T_P \approx W/P + S + T_{\text{comm}} + T_{\text{imb}}$ | Four terms, one target each |

## Key numbers to remember

- Audit: $W = 2\times10^9$, $S = 400$, $W/S = 5\times10^6$, 48 worker-hours, 2.88 min with 1000 analysts.
- Scan example: $N_1 = 1,2,2,3,3,3$; $G(2) = G(4) = 0.250$, $G(3) = 0.444$.
- $L = 256$: 8 against 255 synchronisations, 2.5 ms against 79 ms.
- Rows against bitmap: 409.6 KB per histogram, 1.25 MB bitmap, break-even $2^\ell = 3.05$.
- Partitioning problem: 62.5 ms compute, crossover level 9.6, rows 1.08 s, columns 0.84 s, rows with subtraction at most 0.57 s.
- Eight subtrees: bound 14, round-robin 17, LPT 15, optimum 14; speedups 2.46, 2.74, 2.91.
- GPU: 1.9375 colliding pairs per warp round.
- Forest plan: 0.506 s per tree, 252.8 s serial, 4 rounds, 2.18 s total, speedup 116, efficiency 90.5 percent, 1.68 GB per node.
- Inference: CPU 0.375 s, GPU 22.5 ms, oblivious 5.6 ms; 16.7, 66.7 and 4 times.
- Boosting: 719.2 s against forest 160 s; best $P$ about 135; efficient up to $P = 21$.

## Quick questions

<details>
<summary><strong>Q1.</strong> What are work and span?</summary>

- Work: the total number of operations, the time on one processor.
- Span: the longest chain of dependent steps.

</details>

<details>
<summary><strong>Q2.</strong> State Brent's bound.</summary>

- $T_P \le W/P + S$.
- Shared work divided among workers, plus the chain you cannot share.

</details>

<details>
<summary><strong>Q3.</strong> What is the most workers that help?</summary>

- $W/S$. Beyond it the span term dominates.

</details>

<details>
<summary><strong>Q4.</strong> Why does tree learning parallelise well?</summary>

- Each level has $n \cdot d$ independent updates.
- Only about $h$ reductions must run in order.

</details>

<details>
<summary><strong>Q5.</strong> What erodes the gain?</summary>

- Synchronisation, load imbalance and communication.

</details>

<details>
<summary><strong>Q6.</strong> How does a scan find all split thresholds?</summary>

- Sort by the feature, keep running class counts, and compute Gini for every position from those counts.

</details>

<details>
<summary><strong>Q7.</strong> What are the three steps of a parallel scan?</summary>

- Local scans ($n/P$), scan of the block totals ($\log P$), add offsets ($n/P$).

</details>

<details>
<summary><strong>Q8.</strong> Level-wise or leaf-wise: which synchronises more?</summary>

- Leaf-wise: $L - 1$ against $\log_2 L$.

</details>

<details>
<summary><strong>Q9.</strong> Why is leaf-wise used anyway?</summary>

- Lower training loss for a fixed number of leaves; usually capped by depth or leaf count.

</details>

<details>
<summary><strong>Q10.</strong> What do rows communicate and what do columns communicate?</summary>

- Rows: histograms, doubling per level.
- Columns: a bitmap of $n/8$ bytes per level.

</details>

<details>
<summary><strong>Q11.</strong> When do rows send more than the bitmap?</summary>

- When $2^\ell \cdot 409.6$ KB exceeds 1.25 MB, from level 2 in the example.

</details>

<details>
<summary><strong>Q12.</strong> Which partitioning wins on memory and balance?</summary>

- Rows; columns can be uneven if $P$ does not divide $d$ and need all labels.

</details>

<details>
<summary><strong>Q13.</strong> What is the histogram subtraction trick?</summary>

- Build the smaller child, derive the larger as parent minus small.

</details>

<details>
<summary><strong>Q14.</strong> What does subtraction cost?</summary>

- The parent's histogram stays in memory until both children are done.

</details>

<details>
<summary><strong>Q15.</strong> At what level does communication overtake compute in the worked problem?</summary>

- $\ell^* = \log_2 788 \approx 9.6$.

</details>

<details>
<summary><strong>Q16.</strong> What are the two lower bounds on makespan?</summary>

- Perfect sharing $\sum w_j/P$ and the biggest task $\max w_j$.

</details>

<details>
<summary><strong>Q17.</strong> What is LPT?</summary>

- Sort tasks largest first; give each to the least-loaded processor.

</details>

<details>
<summary><strong>Q18.</strong> How good is LPT?</summary>

- Within $4/3 - 1/(3P)$ of optimal; 15 against 14 s in the example.

</details>

<details>
<summary><strong>Q19.</strong> Why do GPU histograms suffer?</summary>

- Atomic adds to the same bin take turns; about 1.9 colliding pairs per warp round, far more when skewed.

</details>

<details>
<summary><strong>Q20.</strong> What does privatisation do?</summary>

- Each block updates its own shared-memory histogram, and one merge combines them.

</details>

<details>
<summary><strong>Q21.</strong> What are the four levels of forest parallelism?</summary>

- Tree, node, feature and data.

</details>

<details>
<summary><strong>Q22.</strong> Why are Poisson weights used for bootstrap?</summary>

- No data copy and no coordination; 1 MB instead of 1.6 GB.

</details>

<details>
<summary><strong>Q23.</strong> What does feature subsampling save?</summary>

- $\sqrt{d}$ times the work per tree, 20 times for $d = 400$, and it decorrelates the trees.

</details>

<details>
<summary><strong>Q24.</strong> Replicate or shard?</summary>

- Replicate when $D \le M_{\text{node}} - M_{\text{work}}$; one broadcast beats trees of all-reduces.

</details>

<details>
<summary><strong>Q25.</strong> Where does the forest plan lose efficiency?</summary>

- The half-empty last round (97.7 percent) and the broadcast (92.7 percent).

</details>

<details>
<summary><strong>Q26.</strong> Why are oblivious trees fast on GPUs?</summary>

- Every node of a level shares one test, so a leaf index is $h$ branch-free comparisons.

</details>

<details>
<summary><strong>Q27.</strong> How is out-of-bag error computed in parallel?</summary>

- Local vote matrices, one sum, then argmax against labels; 8 MB in the example.

</details>

<details>
<summary><strong>Q28.</strong> Why does boosting stop scaling?</summary>

- Each tree needs the previous one, so only inside-tree parallelism remains.
- Serial parts and reductions cap the speedup; efficiency falls below 50 percent after 21 workers in the example.

</details>

## Where to go next

- Back to [Parallel tree building](/docs/bits/ml-system-optimization/session-5/parallel-tree-building).
