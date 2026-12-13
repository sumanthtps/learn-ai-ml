---
id: bits-mlsom-s4-split-search-growth
title: "Split Search as a Parallel Prefix Sum, and Level-Wise vs Leaf-Wise Growth"
sidebar_label: "2 · Split Search and Tree Growth"
sidebar_position: 2
slug: /bits/mlso-madhusudhanan/session-4/split-search-and-growth
description: "How to test many split thresholds by sorting once and keeping cumulative class counts, how Gini impurity scores a split, and why level-wise growth needs far fewer synchronisations than leaf-wise growth."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

import MlsomSplitScanLab from '@site/src/components/viz/MlsomSplitScanLab';

**In one line.** Sort the samples once, keep running class counts, and every threshold can be scored without rescanning, while growing a tree level by level needs about $\log_2 L$ synchronisations instead of $L - 1$.

:::note Source and status
- Class of Prof. Madhusudhanan B, 29 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Deck `MLSO_Session_5_new.pptx` ("ML System Optimization, Session 5: Parallel Trees and Forests"). The class read slides 5 to 16. This chapter covers slides 7 and 8 (Split Search as a Parallel Prefix Sum, Level-Wise vs Leaf-Wise Growth).
- Code run with Python 3.12.4 and numpy 2.5.5. The six transactions and their labels are an illustrative set built from the spoken label string `110100`; the amounts are chosen for the site.
- The lab `MlsomSplitScanLab` and its maths module were type-checked with `npx tsc --noEmit`. The page was not opened in a browser.
- Not verified: the ring all-reduce constant ($\alpha = 5$ microseconds) is an assumption.
:::

:::tip Before you start
- Reading time: about 25 minutes, plus 3 minutes for the code and the lab.
- You should know Gini impurity from a machine learning course, and Brent's bounds from [the previous chapter](/docs/bits/mlso-madhusudhanan/session-4/work-span-brent).
- After this chapter you can:
  - compute cumulative class counts and the weighted Gini of a split by hand;
  - explain why sorting once beats rescanning for every threshold;
  - compare level-wise and leaf-wise growth by counting synchronisations.
:::

## In 30 seconds

- A bank wants to catch fraud. It asks: "is a transaction suspicious if it is above Rs 25,000, or above Rs 40,000?".
- Testing each threshold by reading all transactions again wastes work. Sort once, then keep a running count of suspicious ones.
- Analogy: counting votes while walking down a sorted queue. At any position you already know how many suspicious people stood before it.
- Growing the tree has a second cost: every time nodes are split, the workers must agree. Fewer rounds of agreement means faster training.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Threshold | A cut value on one feature | Amount at most Rs 25,000 |
| Cumulative class count | Running count of one class along the sorted list | $N_1 = 1, 2, 2, 3, 3, 3$ |
| Gini impurity | $1 - \sum p^2$, zero when a node is pure | 0.5 for a 50:50 node |
| Weighted impurity | Child impurities weighted by child size | 0.2500 |
| Level-wise (depth-wise) | Split every node of one depth before going deeper | 1, 2, 4, 8 nodes |
| Leaf-wise | Always split the leaf that improves most | Asymmetric deep tree |
| Synchronisation | Workers agree before the next step | One all-reduce |
| Utilisation | Share of compute doing useful work | Aim near 90% |

## Split Search as a Parallel Prefix Sum

- A fraudulent transaction may be spotted by a threshold on the amount.
- Candidate thresholds: Rs 10,000, Rs 50,000, Rs 75,000.
- Repeatedly scanning all samples for each threshold is inefficient.
- Better: sort the samples once and compute cumulative class counts, so the counts can be reused.
- This is exactly what the tree learner does.

### The cumulative class count

<Infographic
  src="/img/bits-mlso-m/s4-split-scan-example.png"
  alt="Six samples sorted by x with labels 1, 1, 0, 1, 0, 0 and running class-1 counts 1, 2, 2, 3, 3, 3, and a table of the weighted Gini after k = 2, 3 and 4."
  caption="Where to look: 1. the top row of labels. 2. the running count below it, one scan. 3. the table: cuts after k = 2 and 4 halve the parent's Gini of 0.5 to 0.250."
/>

<Infographic
  src="/img/bits-mlso-m/s4-split-scan-steps.png"
  alt="Three steps of a parallel scan: local scans of n over P, a scan of block totals in log P, then adding offsets in n over P."
  caption="Where to look: 1. each processor scans its own block. 2. one short scan of the block totals. 3. each block adds its offset."
/>

<Infographic
  src="/img/bits-mlso-m/s4-split-scan-features.png"
  alt="Feature 1 to feature d each scanned independently, one per worker or thread block."
  caption="Where to look: 1. every feature has its own scan. 2. each gives its best threshold. 3. a maximum over d candidates picks the split."
/>

$$N_c(k) = \sum_{i=1}^{k} \mathbf{1}\,[\,y_i = c\,]$$

- $y_i$: the output label of the $i$-th sorted sample.
- $c$: a class label.
- $\mathbf{1}[\cdot]$ is 1 when the condition is true and 0 otherwise.
- $N_c(k)$: how many of the first $k$ sorted samples belong to class $c$.
- In words: walk down the sorted list and keep one running count per class.

### Labels and the dependency

- Take the labels `1 1 0 1 0 0`, with class 1 suspicious and class 0 normal.
- The thresholds in rupees (10K, 20K, 50K and so on) are chosen against these labels.
- Class labels can follow a parameter such as the transaction amount.
- That creates a dependency: the best split is only known once the sorted order and the running counts exist.

### Gini impurity of a split

$$G = 1 - \sum_{c} p_c^2 \qquad\qquad G_{\text{split}} = \frac{k}{n}\,G_L + \frac{n-k}{n}\,G_R$$

- $p_c$: fraction of a node's samples that belong to class $c$.
- $G_L$, $G_R$: Gini of the left and right child.
- $k$ and $n - k$: samples in the left and right child.
- A larger branch contributes proportionally more to the weighted impurity.
- A pure node has impurity 0.
- A balanced binary node has $G = 1 - 0.5^2 - 0.5^2 = 0.5$.
- In words: a split is good when both children are close to pure, and a bigger child counts for more.

### Worked example, step by step

1. Sort six transactions by amount: Rs 10K, 20K, 25K, 40K, 50K, 75K, with labels `1 1 0 1 0 0`.
2. Running count of class 1: $N_1(k) = 1, 2, 2, 3, 3, 3$.
3. Parent node: 3 suspicious of 6, so $G = 1 - 0.5^2 - 0.5^2 = 0.5$.
4. Cut after Rs 25K ($k = 3$): left has 2 of 3 suspicious, so $G_L = 1 - (2/3)^2 - (1/3)^2 = 0.444$. Right has 1 of 3, so $G_R = 0.444$. Weighted: $0.5 \times 0.444 + 0.5 \times 0.444 = 0.4444$.
5. Cut after Rs 20K ($k = 2$): left is pure ($G_L = 0$), right has 1 of 4 suspicious, so $G_R = 1 - 0.25^2 - 0.75^2 = 0.375$. Weighted: $\tfrac{2}{6} \times 0 + \tfrac{4}{6} \times 0.375 = 0.2500$.
6. The cut after Rs 40K gives the same 0.2500 by symmetry.

- In words: the cut at 25K is poor (0.4444), and the cuts at 20K and 40K tie at 0.2500.

```python
import numpy as np

amount = np.array([10, 20, 25, 40, 50, 75]) * 1000
y = np.array([1, 1, 0, 1, 0, 0])
n = len(y)
order = np.argsort(amount)
y = y[order]
amount = amount[order]
n1 = np.cumsum(y)
n0 = np.cumsum(1 - y)
print("sorted amounts:", amount.tolist())
print("labels:", y.tolist())
print("N1(k):", n1.tolist())
print("N0(k):", n0.tolist())

def gini(c1, total):
    if total == 0:
        return 0.0
    p = c1 / total
    return 1 - p**2 - (1 - p) ** 2

print("pure node Gini:", gini(4, 4), " balanced node Gini:", gini(2, 4))
print("parent Gini:", round(gini(n1[-1], n), 4))
best = None
for k in range(1, n):
    gl = gini(n1[k - 1], k)
    gr = gini(n1[-1] - n1[k - 1], n - k)
    g = k / n * gl + (n - k) / n * gr
    print("split after %6d: k=%d GL=%.3f GR=%.3f weighted=%.4f" % (amount[k - 1], k, gl, gr, g))
    if best is None or g < best[0] - 1e-12:
        best = (g, amount[k - 1])
print("best threshold:", best[1], "weighted Gini %.4f" % best[0])
thresholds = n - 1
print("rescan every threshold: %d x %d = %d reads" % (thresholds, n, thresholds * n))
print("sort once then scan: about n log2 n + n = %.1f" % (n * np.log2(n) + n))
```

**Reading the output**

- `N1(k)` is `[1, 2, 2, 3, 3, 3]`, the hand result. `N0(k)` is `[0, 0, 1, 1, 2, 3]`.
- Parent Gini is 0.5. A pure node scores 0.0 and a balanced node 0.5.
- The weighted Gini values are 0.4000, 0.2500, 0.4444, 0.2500, 0.4000 for $k = 1 \dots 5$.
- The best threshold is Rs 20,000 (first of the tied cuts). Rs 25,000 is the worst but one.
- Rescanning for 5 thresholds costs $5 \times 6 = 30$ reads here. Sorting once and scanning costs about $n \log_2 n + n = 21.5$. For large $n$ the gap is far wider: a rescan costs $n$ per threshold, the scan costs $n$ in total.
- Failure case: one split on this feature can never separate the labels `1 1 0 1 0 0` fully, because a 0 sits between two 1s.

**Line by line**

- `n1 = np.cumsum(y)` is the whole trick: after sorting, one pass gives every running count.
- `gini(n1[-1] - n1[k - 1], n - k)` gets the right side's positives by subtracting from the total, with no second scan.

<MlsomSplitScanLab />

**What each control does**

- Play, Step, Reset: move the cut one sample at a time.
- Cut position $k$: how many sorted samples fall on the left.
- Labels: which of three label strings is used.
- The status line gives the running counts, both child Gini values and the best weighted Gini.

**Try it yourself**

1. Keep labels `1 1 0 1 0 0`. Step to $k = 2$, then 3, then 4. The weighted Gini reads 0.2500, 0.4444, 0.2500: the cut at Rs 25,000 is worse than its neighbours.
2. Choose labels `1 1 1 0 0 0` and set $k = 3$. The weighted Gini is 0.0000, because both children are pure. A cleanly separable feature gives a perfect split.
3. Choose labels `1 0 1 0 1 0`. The best value is 0.4000 at $k = 1$ or 5, and $k = 2$ gives 0.5000, no better than the parent. Alternating labels cannot be separated by one threshold.

## Level-Wise vs Leaf-Wise Growth

### Level-wise (depth-wise)

<Infographic
  src="/img/bits-mlso-m/s4-level-vs-leaf-wise.png"
  alt="Two trees of seven nodes: level-wise splits all nodes of a level in the same pass (passes 1, 2, 2, 3, 3, 3, 3); leaf-wise splits one best leaf per pass (passes 1 to 7)."
  caption="Where to look: 1. the left tree needs 3 passes. 2. the right tree needs 7, one per split, and grows lopsided. 3. the bar below: more parallel to the left, lower training loss per leaf to the right."
/>

- Level-wise growth is also called depth-wise.
- It processes all eligible nodes at one depth before moving to the next.
- Once the root is split, two nodes can be processed at the same time.
- Then 4 nodes, then 8, and so on until the tree is complete.
- This gives full utilisation of compute.

### Leaf-wise

- Leaf-wise growth selects the available leaf with the largest improvement.
- So it picks the path that gives the largest gain in the objective.
- It may repeatedly expand a single branch and build a deep, asymmetric tree.
- The more important leaf gets split first, which is why the tree ends up lopsided.

```mermaid
flowchart TB
  subgraph LW["Level-wise: 3 rounds for 8 leaves"]
    R["root"] --> A1["node"]
    R --> A2["node"]
    A1 --> B1["2 leaves"]
    A1 --> B2["2 leaves"]
    A2 --> B3["2 leaves"]
    A2 --> B4["2 leaves"]
  end
```

### The synchronisation challenge

<Infographic
  src="/img/bits-mlso-m/s4-sync-latency.png"
  alt="Bars of synchronisation latency for 256 leaves on 32 workers: level-wise 8 times 0.31 ms = 2.5 ms, leaf-wise 255 times 0.31 ms = 79 ms."
  caption="Where to look: 1. the short green level-wise bar, 2.5 ms. 2. the long red leaf-wise bar, 79 ms. 3. this is pure latency, before any data moves."
/>

- Now comes the challenge: how do the workers synchronise?
- Assume a complete, balanced binary tree with $L$ leaves and one synchronisation per growth step.
- Level-wise growth needs $\log_2 L$ synchronisations. The base is 2 because the tree is binary.
- Leaf-wise growth, in the worst case, needs $L - 1$, one per split.
- Example with $L = 256$:
  - level-wise: $\log_2 256 = 8$ rounds;
  - leaf-wise worst case: $2^8 - 1 = 255$ rounds;
  - ratio: $255 / 8 \approx 32$.
- In words: building leaf by leaf makes the workers agree 32 times more often, and each agreement is a wait.
- The outcome of one node depends on computations happening in other nodes, which is why synchronisation is needed.
- Synchronisation becomes the bottleneck. Compare the principle of Amdahl's law: the part that cannot be overlapped limits the speedup.

```python
import math

for leaves in [8, 64, 256, 1024]:
    level_rounds = int(math.log2(leaves))
    leaf_rounds = leaves - 1
    print("leaves=%-5d level-wise rounds=%-3d leaf-wise rounds=%-5d ratio=%.1f" % (leaves, level_rounds, leaf_rounds, leaf_rounds / level_rounds))
print("nodes processed together per level (depth 0..4):", [2**l for l in range(5)])
alpha = 5e-6
sync = 2 * (32 - 1) * alpha
print("one synchronisation with ring all-reduce, P=32, alpha=5 us: %.3f ms" % (sync * 1e3))
print("256 leaves: level-wise %.2f ms, leaf-wise %.2f ms" % (8 * sync * 1e3, 255 * sync * 1e3))
```

**Reading the output**

- For 256 leaves: 8 level-wise rounds, 255 leaf-wise rounds, ratio 31.9.
- The ratio grows with the tree: 2.3 at 8 leaves, 10.5 at 64, 102.3 at 1024.
- Levels hold 1, 2, 4, 8, 16 nodes: the number of nodes that run side by side doubles per level.
- With an assumed $\alpha = 5\,\mu$s and a ring all-reduce over 32 workers, one synchronisation takes 0.310 ms. Then 8 rounds cost 2.48 ms and 255 rounds cost 79.05 ms.
- Failure case: leaf-wise growth can still win on accuracy for a fixed number of leaves, because it spends splits where they help most. The cost is speed, not quality.

**Line by line**

- `int(math.log2(leaves))` is exact only for a power of two, matching the balanced-tree assumption.
- `2 * (32 - 1) * alpha` is the latency part of a ring all-reduce over 32 workers.

### Where synchronisation hurts: racks and links

- Suppose rack A has 8 GPUs and rack B has another 8 GPUs. How can the two synchronise?
- If they are joined by a high-speed link such as NVLink, synchronising is cheap.
- If the link is Ethernet, it becomes a very big bottleneck.
- Then the question is whether the solution can be optimised within a rack.
- With trees this may not look very challenging.
- With neural networks it is far harder, because back-propagation (the gradient pass through the layers) has to be synchronised.

## Common mistakes

- Mistake: rescanning all samples for every threshold.
  - Why it feels right: each threshold looks like a separate question.
  - Do instead: sort once and reuse the running class counts.
- Mistake: scoring a split by the plain average of the two child impurities.
  - Why it feels right: both children are equal citizens.
  - Do instead: weight each child by its share of samples.
- Mistake: assuming leaf-wise growth is free because it makes the same number of splits.
  - Why it feels right: the work per split is the same.
  - Do instead: count synchronisations. 255 against 8 is the real cost.
- Mistake: ignoring the link between racks.
  - Why it feels right: the algorithm has no network term.
  - Do instead: ask whether the all-reduce crosses an NVLink or an Ethernet cable.

## Practice questions

:::note Added for this site
- The recording had no quiz. These questions are written for the site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> What is the Gini impurity of a node with 3 suspicious and 3 normal transactions?</summary>

- $p = 0.5$ for each class.
- $G = 1 - 0.25 - 0.25 = 0.5$.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why is a pure node's impurity 0?</summary>

- One class has $p = 1$ and the rest $p = 0$.
- $G = 1 - 1^2 = 0$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Cut the sorted labels `1 1 0 1 0 0` after the fourth sample. Compute the weighted Gini.</summary>

- Left: labels `1 1 0 1`, 3 of 4 suspicious, so $G_L = 1 - 0.75^2 - 0.25^2 = 0.375$.
- Right: labels `0 0`, pure, so $G_R = 0$.
- Weighted: $\tfrac{4}{6} \times 0.375 + \tfrac{2}{6} \times 0 = 0.2500$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A tree has 512 leaves. How many synchronisations does each growth order need at worst?</summary>

- Level-wise: $\log_2 512 = 9$.
- Leaf-wise: $512 - 1 = 511$.
- Ratio: $511 / 9 = 56.8$.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Why can leaf-wise growth still be the better choice for accuracy even though it synchronises more?</summary>

- Each split goes to the leaf with the largest gain, so a fixed budget of leaves is spent where it helps.
- Level-wise growth also splits poor leaves just to finish the level.
- The trade is accuracy per leaf against speed per tree.

</details>

## Go deeper

- Gini impurity and information gain are taught in any machine learning course. The entropy and information-gain slides are in [the final chapter](/docs/bits/mlso-madhusudhanan/session-4/slides-kmeans-svm-gd-cnn).
- Related: [Task-level parallelism](/docs/bits/ml-system-optimization/session-2/task-level-parallelism) for splitting independent jobs across workers.

## Check yourself

- I can build the cumulative class counts for a sorted list.
- I can compute the weighted Gini of a threshold by hand.
- I can count the synchronisations of level-wise and leaf-wise growth.

## Where to go next

- Next: [Distributing the data: row and column partitioning](/docs/bits/mlso-madhusudhanan/session-4/partitioning-and-histograms).
- Related: [Why more processors can make a step slower](/docs/bits/ml-system-optimization/session-2/overhead-model).
