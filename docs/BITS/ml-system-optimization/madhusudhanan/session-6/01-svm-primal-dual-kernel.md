---
id: bits-mlsom-s6-svm-dual-kernel
title: "Support Vector Machines: Primal, Dual and the Kernel Trick"
sidebar_label: "1 · SVM, dual and kernel"
sidebar_position: 1
slug: /bits/mlso-madhusudhanan/session-6/svm-dual-kernel
description: "What shape of work a kernel, a gradient and a stochastic gradient each hide, the SVM primal and dual problems, the RBF kernel with a worked number, and why only support vectors matter at prediction time."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** An SVM trades the width of the margin against mistakes, and its dual form turns every question into a comparison between pairs of samples, which is why its work grows with the square of the data.

:::tip Before you start
- Speedup and the cost of communication: [Scaling Clusters](/docs/bits/mlso-madhusudhanan/session-5/clusters-and-scaling).
- Distance between two points: [Parallel kNN](/docs/bits/mlso-madhusudhanan/session-5/parallel-knn).
- Reading time: about 35 minutes, plus 2 minutes to run the code. After this chapter you can:
  - say which of three algorithms grows with the square of the data, which with the data, and which with the batch size;
  - write the primal and dual SVM problems and say what C does;
  - compute an RBF kernel value by hand and explain why only support vectors are kept.
:::

:::note Source and status
- Class of Prof. Madhusudhanan B, 12 December 2026 (evening), with the deck `MLSO_Session_6.pptx`.
- Three code blocks were run with Python 3.9.6 and numpy 1.26.4. Every number in the text is printed by them, computed by hand, or given in class.
- The recording is a speech-to-text transcript with garbled equations. Garbled symbols were restored from the deck.
- There was no quiz. Practice questions are written for this site.
:::

## In 30 seconds

- Today's question: how do kernels and gradients split across processes?
- Everyday example: a shop with 100,000 customers that wants to know how similar each customer is to every other customer. That is 10 billion comparisons.
- Analogy: a kernel is a guest list where every guest shakes hands with every other guest. A gradient is a report from each branch office to headquarters. Stochastic gradient descent is a poll of a few branches.
- Result: the shape of the work tells you what will limit scaling, before you buy a single GPU.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Kernel | A similarity score for two samples | $K = 1$ for identical points, near 0 for far points |
| Margin | The empty gap between the two classes | Wider margin, fewer overfits |
| Slack variable $\xi$ | How far a point is on the wrong side of its margin | $\xi = 0$ means no violation |
| $C$ | The price of a violation | Large $C$: narrow margin, few errors |
| Lagrange multiplier $\alpha_i$ | One weight per training sample in the dual | $\alpha_i > 0$ marks a support vector |
| Support vector | A sample on or inside the margin | 5,000 of 100,000 |
| RBF kernel | $\exp(-\gamma \lVert x - x' \rVert^2)$ | $e^{-2.5} \approx 0.082$ |
| Ordered pairs | Every $(i, j)$ with order counted | 1,000 samples give 1,000,000 |

## What today covers

- How do kernels and gradients split across processes?
- First, revisit the support vector machine: the primal problem, the dual problem and the kernel trick.
- Then the methods that parallelise a support vector machine.
- The same questions for gradient descent, with a focus on the learning rate.
- Then how stochastic gradient descent works, compared with a full gradient iteration.
- Throughout: how many GPUs are required for many of the scenarios.
- The outline has four parts:
  - support vector machines: kernels, caching, cascades and random features;
  - gradient descent: convergence, all-reduce against parameter server;
  - stochastic gradient descent: the critical batch size, asynchronous updates and a worked plan;
  - choosing an algorithm: suitability, and the reductions that limit it.
- The big idea: each algorithm hides independent units of work (kernel entries, per-sample gradients), and the parallel speed is decided by the reductions that join them.

## Three Shapes of Work

- How does a support vector machine work, and how does the kernel work? Every item is compared with another item.
- Say the data holds items 1, 2, 3 and 4. Compare 1 with 2, 1 with 3 and 1 with 4. Then 2 with 3 and 2 with 4. Every unit is compared with the next unit.
- With $10^{5}$ customers that needs $10^{10}$ comparisons. It is just the square of the data.
- This is the problem in the SVM kernel that has to be optimised.
- Gradient descent is different. Different processes compute different gradients. They can all be consolidated and averaged to find the average gradient.
- The third scenario is stochastic gradient descent. Take a sample rather than the full system.
- With a sample of the gradients the accuracy may come down. If the quality of the data is very good, the accuracy reduction is minimal and you need not worry.
- The same three shapes as a business question:
  - an SVM kernel is like every customer being compared with every other customer;
  - gradient descent is like every branch office sending its monthly figures to headquarters, which adds them up: the branches work alone, but the reporting costs time every period;
  - stochastic gradient descent is like polling a sample of branches each period instead of all of them: a cheaper, noisier report, so decisions come faster.
- For each shape the question is: how much work can be handed out, and what must be gathered back? Pairwise comparisons strain memory, full reporting strains the network, and sampling trades accuracy for speed.

<Infographic
  src="/img/bits-mlso-m/s6-pairs-grid-growth.png"
  alt='Three complete graphs with 4, 6 and 8 customers showing 6, 15 and 28 comparisons, and a log-scale bar chart where 10 to the 3, 10 to the 4 and 10 to the 5 customers need 10 to the 6, 10 to the 8 and 10 to the 10 comparisons.'
  caption="Where to look: 1. every extra customer adds a line to every other customer. 2. the bars climb two powers of ten for each power of ten in the data. 3. 10^5 customers need 10^10 comparisons."
/>

### Worked example: when the data grows ten times

1. Start with 10,000 records. A kernel needs $10{,}000^2 = 10^8$ pairs.
2. Grow to 100,000 records. A kernel now needs $10^{10}$ pairs: 100 times more.
3. A full gradient visits every record once, so it grows 10 times.
4. A stochastic gradient step uses one batch, so only one summation and a cost set by the batch size, not the data.

<Infographic
  src="/img/bits-mlso-m/s6-three-shapes-of-work.png"
  alt='Three small diagrams: a kernel where every point connects to every other point, a gradient where every worker reports to one headquarters, and stochastic gradient descent where only a few sampled workers report.'
  caption="Where to look: 1. left, links between every pair: n squared. 2. middle, every worker reports to one sum. 3. right, only a sample reports."
/>

<Infographic
  src="/img/bits-mlso-m/s6-data-grows-ten-times.png"
  alt='Horizontal bars: when the data grows ten times, kernel work grows 100 times, gradient work 10 times, and one SGD step stays at 1 times.'
  caption="Where to look: 1. the red bar is the kernel at x100. 2. the blue bar is the full gradient at x10. 3. the green bar is one SGD step, unchanged."
/>

| Shape | Scales with | What limits it |
| --- | --- | --- |
| Pairs (SVM kernel) | the square of the samples | memory |
| Reports (gradient descent) | workers | network |
| Samples (SGD) | batch size | gradient noise |

```python
import math

for n in [4, 1000, 10**5, 10**6]:
    print(f"{n:>8} samples -> {n * n:>16,} ordered pairs, {n * (n - 1) // 2:>16,} unordered")
print("10x the data ->", (10**5) ** 2 // (10**4) ** 2, "x the pairs")
```

Output:

```text
       4 samples ->               16 ordered pairs,                6 unordered
    1000 samples ->        1,000,000 ordered pairs,          499,500 unordered
  100000 samples ->   10,000,000,000 ordered pairs,    4,999,950,000 unordered
 1000000 samples -> 1,000,000,000,000 ordered pairs,  499,999,500,000 unordered
10x the data -> 100 x the pairs
```

**Reading the output.**

- Four samples give 16 ordered pairs or 6 unordered pairs, the lines of the first picture.
- $10^{5}$ samples give $10^{10}$ ordered pairs. Ten times the data gave 100 times the pairs, as stated.
- A wrong value would show a factor of 10, not 100, which would mean the work was being counted per sample, not per pair.

**Line by line.**

- `n * n` counts ordered pairs, and `n * (n - 1) // 2` counts pairs without order. The kernel is symmetric, so half the work is saved but the growth stays quadratic.

## The Primal Problem

- A support vector machine is learnt in detail in the machine learning course. The goal is to minimise the following.

$$\min_{w,\,b,\,\xi}\ \tfrac{1}{2}\lVert w \rVert^{2} + C \sum_{i=1}^{n} \xi_i \quad \text{subject to} \quad y_i\,(w \cdot x_i + b) \ge 1 - \xi_i,\ \ \xi_i \ge 0$$

- In words: make the weight vector short, which makes the margin wide, and pay $C$ for every unit of violation.
- $w$ is the weight vector. Only its norm is taken, not its direction.
- $C$ is the regularisation parameter.
- $\xi$ (epsilon in the recording) is the slack variable.
- The output $y_i$ is either $+1$ or $-1$.
- The margin width is $2/\lVert w \rVert$, the gap between the two dashed boundaries $w \cdot x + b = \pm 1$.
- This is the support vector classifier. Support vector regression uses an $\varepsilon$-insensitive loss instead.
- Minimising $\lVert w \rVert$ maximises the margin, with $C$ pricing the violations.

<Infographic
  src="/img/bits-mlso-m/s6-max-margin-hyperplane.png"
  alt='Two groups of points separated by a solid line with two dashed margin lines. Outlined points sit on the margins and one point inside the margin is marked with slack greater than zero.'
  caption="Where to look: 1. the solid line is w.x + b = 0. 2. the dashed lines are the margin boundaries. 3. the outlined points are the support vectors."
/>

- A large $C$ places a greater penalty on violations and may lead to narrower margins. If $C$ is very large the margin becomes narrower so that the errors are lower.
- A small $C$ imposes strong regularisation. The margins are larger and there may be more errors.
- More errors on the training data is fairly good. In machine learning we do not want 100% accuracy: 100% accuracy can indicate that the model is overfitting the data.

## The Dual Problem

- We saw the primal problem. But when people talk about support vector machines they always use a Lagrangian, and the problem becomes a dual.
- The dual matters because it lets us use a nonlinear kernel without explicitly constructing a high-dimensional feature representation.

$$\max_{\alpha}\ \sum_{i=1}^{n} \alpha_i - \tfrac{1}{2} \sum_{i=1}^{n}\sum_{j=1}^{n} \alpha_i \alpha_j\, y_i y_j\, K(x_i, x_j) \quad \text{subject to} \quad 0 \le \alpha_i \le C,\ \ \sum_i \alpha_i y_i = 0$$

- In words: give every sample a weight $\alpha_i$, and reward pairs of samples that agree with their labels and look alike.
- $\alpha_i$ is the Lagrange multiplier. Each training sample has one Lagrange multiplier.
- The double summation reveals pairwise interactions.
  - With 1,000 samples it yields 1 million ordered pairs.
  - With 1 million samples it yields 1 trillion ordered pairs.
- The dual is a convex quadratic optimisation problem. For a valid positive semi-definite kernel, the objective to maximise is concave, so any local optimum is global.
- The dual has one variable $\alpha_i$ per sample, so its size is $n$ whatever the number of features.
- The data enter only through the kernel $K(x_i, x_j) = \phi(x_i) \cdot \phi(x_j)$. The high-dimensional map $\phi$ is never computed. That is the kernel trick.

<Infographic
  src="/img/bits-mlso-m/s6-circles-lifted-3d.png"
  alt='Left: circles inside a ring of stars in two dimensions, with no straight separating line. Right: the same points lifted to three dimensions by squaring, where a flat plane separates the low circles from the high stars.'
  caption="Where to look: 1. left, no straight line can split the circles from the stars. 2. right, squaring raises the far stars higher. 3. the green plane now separates them."
/>

<Infographic
  src="/img/bits-mlso-m/s6-kernel-trick-strip.png"
  alt='A flow from input space x through a feature map phi that is never formed to a kernel K computed directly, and below it points on a line that no threshold can split become separable after phi of x equals x and x squared.'
  caption="Where to look: 1. the middle box is never built. 2. the kernel is computed straight from the inputs. 3. below, a line of points becomes separable after adding x squared."
/>

## The RBF Kernel

$$K(x, x') = \exp\!\left(-\gamma\,\lVert x - x' \rVert^{2}\right)$$

- In words: the kernel is 1 when two points coincide and falls towards 0 as they move apart. $\gamma$ sets how local the similarity is.

### Worked example, step by step

1. Take $x = (1, 2)$, $x' = (2, 0)$ and $\gamma = 0.5$.
2. Squared distance: $(1-2)^2 + (2-0)^2 = 1 + 4 = 5$.
3. Exponent: $-\gamma \times 5 = -2.5$.
4. $K = e^{-2.5} \approx 0.082$.
5. If the points are identical, $K = 1$. If they are far apart, $K \to 0$.

```python
import math

x, xp, gamma = (1, 2), (2, 0), 0.5
d2 = sum((a - b) ** 2 for a, b in zip(x, xp))
print("squared distance:", d2)
print("K =", round(math.exp(-gamma * d2), 4))
print("identical points: K =", math.exp(0))
print("points 10 apart:  K =", math.exp(-gamma * 100))
n, sv = 100_000, 5000
print(f"prediction: {sv} kernel evaluations per query instead of {n}")
```

Output:

```text
squared distance: 5
K = 0.0821
identical points: K = 1.0
points 10 apart:  K = 1.9287498479639178e-22
prediction: 5000 kernel evaluations per query instead of 100000
```

**Reading the output.**

- Squared distance 5 and $K = 0.0821$ reproduce the hand numbers.
- Points 10 apart give $K \approx 2 \times 10^{-22}$: effectively zero, so far-away pairs add almost nothing.
- A wrong value, such as $K > 1$, would mean the sign of the exponent was lost.

**Line by line.**

- `zip(x, xp)` pairs the coordinates so the sum is the squared Euclidean distance. The square root is not taken.

## Only Support Vectors Matter

- We can convert the feature space and compute $K$ directly.
- Only support vectors, the samples with positive $\alpha$, contribute to a prediction.
- Say 5,000 of 100,000 training samples are support vectors. These are the samples that sit on or inside the margin.
- Inference then uses 5,000 kernel evaluations per query rather than 100,000.

$$f(x) = \operatorname{sign}\!\Big(\sum_{i \in \mathrm{SV}} \alpha_i\, y_i\, K(x_i, x) + b\Big)$$

- In words: a new point is classified by a weighted vote of the support vectors, each weighted by its similarity to the new point.
- Prediction costs $O(n_{\mathrm{SV}}\, d)$ per query, where $d$ is the number of features.
- Kernels avoid explicitly reconstructing high-dimensional features. The dual formulation exposes the quadratic pairwise work.
- The kernel trick creates a huge feature space as an $N \times N$ kernel matrix.
- Other kernels: linear $K = x \cdot x'$ and polynomial $K = (x \cdot x' + c)^{p}$. Each costs $O(d)$ per entry, so the $N \times N$ structure, and its cost, is the same.
- Knowing the cost of the kernel is what lets you work out how many GPUs are required. That is the next chapter.

```python
import numpy as np

rng = np.random.default_rng(0)
x = rng.normal(size=(6, 3))
y = np.array([1, 1, 1, -1, -1, -1])
alpha = rng.uniform(0, 1, 6)
gamma = 0.5
d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
k = np.exp(-gamma * d2)
dual = alpha.sum() - 0.5 * (alpha[:, None] * alpha[None, :] * y[:, None] * y[None, :] * k).sum()
print("kernel matrix shape:", k.shape, "entries:", k.size)
print("diagonal (each point with itself):", k.diagonal().round(2))
print("symmetric:", bool(np.allclose(k, k.T)))
print("eigenvalues all >= 0 (positive semi-definite):", bool(np.linalg.eigvalsh(k).min() > -1e-9))
print("dual objective for this alpha:", round(float(dual), 4))
```

Output:

```text
kernel matrix shape: (6, 6) entries: 36
diagonal (each point with itself): [1. 1. 1. 1. 1. 1.]
symmetric: True
eigenvalues all >= 0 (positive semi-definite): True
dual objective for this alpha: 1.6096
```

**Reading the output.**

- Six samples give a $6 \times 6$ matrix with 36 entries, and the diagonal is all ones: each point is identical to itself.
- The matrix is symmetric, so only half of it is new information.
- Every eigenvalue is non-negative, which is what "positive semi-definite" means and why the dual is concave.

**Line by line.**

- `d2` builds all pairwise squared distances at once. `k = np.exp(-gamma * d2)` turns them into kernel values.
- `np.linalg.eigvalsh` is for symmetric matrices. Its smallest value is checked against a tiny negative tolerance for rounding.

## Common mistakes

- **Thinking a bigger $C$ is always better.** It feels right because errors fall. A very large $C$ narrows the margin and can overfit. Tune $C$ on held-out data.
- **Treating the kernel trick as a speed-up of the pairs.** It avoids building the high-dimensional features, but the dual still needs an $n \times n$ matrix of pairs.
- **Counting all samples at prediction time.** Only the support vectors, those with $\alpha_i > 0$, take part.
- **Forgetting the square.** Ten times more data means 100 times more kernel work and memory, not 10.

## Practice questions

:::note Added for this site
- The class had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> 10,000 customers become 100,000. By what factor do the kernel work and the full-gradient work grow?</summary>

- Kernel work grows with the square, so 100 times.
- Full gradient work grows linearly, so 10 times.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Compute the RBF kernel for $x = (1, 2)$, $x' = (2, 0)$, $\gamma = 0.5$.</summary>

- Squared distance $= 1 + 4 = 5$.
- $K = e^{-0.5 \times 5} = e^{-2.5} \approx 0.082$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> What does a large $C$ do to the margin and to the training errors?</summary>

- A large $C$ prices violations heavily, so the margin narrows and training errors fall.
- Too large a $C$ risks overfitting, because 100% training accuracy may only mean the noise was fitted.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why is the dual convenient when the kernel is nonlinear?</summary>

- The data enter only through $K(x_i, x_j)$, so the high-dimensional map $\phi$ is never built.
- It has one variable per sample, and with a positive semi-definite kernel it is a concave maximisation, so a local optimum is global.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> 5,000 of 100,000 training samples are support vectors. How many kernel evaluations does one prediction need?</summary>

- 5,000, one for each support vector, instead of 100,000.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> The kernel matrix is symmetric. Why does exploiting that not remove the memory wall?</summary>

- Only $n(n+1)/2$ entries are unique, so the matrix halves in size.
- Halving a quadratic is still quadratic. Ten times the data still needs about 100 times the memory.

</details>

## Go deeper

- Cortes and Vapnik, "Support-vector networks", Machine Learning, 1995: the original soft-margin SVM.
- Platt, "Sequential minimal optimization", Microsoft Research technical report, 1998: the solver the next chapters use.

## Check yourself

- I can say which algorithm scales with the square of the data, which with the data and which with the batch.
- I can write the primal and dual SVM problems and say what each symbol means.
- I can compute an RBF kernel value by hand.
- I can explain why prediction needs only the support vectors.

## Where to go next

- Next: [Kernel Matrix Memory and Parallel Tiles](/docs/bits/mlso-madhusudhanan/session-6/kernel-memory-tiles), where the square becomes bytes and GPUs.
- Related: [Parallel kNN](/docs/bits/mlso-madhusudhanan/session-5/parallel-knn), another all-pairs distance computation.
