---
id: bits-mlsom-s7-kernel-trick-recap
title: "The Kernel Trick by Example, and Parameter Server, Ring and SGD Revisited"
sidebar_label: "1 · Kernel trick and SGD recap"
sidebar_position: 1
slug: /bits/mlso-madhusudhanan/session-7/kernel-trick-sgd-recap
description: "The SVM primal and dual cost for a million records, the kernel trick on a worked six-dimensional example where the answer is 576 both ways, and the hub-and-spoke, ring and survey pictures of parallel SGD."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** The kernel trick gets the dot product of two points in a huge space without ever building that space: a 6-dimensional lift and a one-line formula both give 576.

:::tip Before you start
- The SVM primal, dual and the RBF kernel: [SVM, dual and kernel](/docs/bits/mlso-madhusudhanan/session-6/svm-dual-kernel).
- The ring and the parameter server: [Data-parallel SGD](/docs/bits/mlso-madhusudhanan/session-6/data-parallel-sgd).
- Reading time: about 35 minutes, plus 2 minutes to run the code. After this chapter you can:
  - verify the polynomial kernel example by hand, which can be an exam question;
  - say why the dual works with few samples and many features;
  - describe a ring all-reduce, a hub-and-spoke parameter server and a straggler in your own words.
:::

:::note Source and status
- Class of Prof. Madhusudhanan B, 13 December 2026 (morning), recapping the class of the day before.
- Three code blocks were run with Python 3.9.6 and numpy 1.26.4. Every number is printed by them or computed by hand.
- The class was told the polynomial kernel example "can be an exam question" and to try it with pen and paper.
- There was no quiz.
:::

## In 30 seconds

- Yesterday's topics, in one breath: the SVM primal and dual, the kernel trick, the parameter server, the ring and stochastic gradient descent.
- Everyday example: instead of walking to every house to ask opinions, ask a small random group.
- Analogy: the kernel trick is a travel shortcut. You compute how far apart two places would be in a huge map without unrolling the map.
- Result: 576 from a 13-step lift, and 576 from one dot product and a square.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Primal | The SVM problem written in terms of the weights | Cost grows with features and records |
| Dual | The SVM problem written in terms of pairs of records | Only boundary points matter |
| Kernel trick | A shortcut for the dot product in a lifted space | $(A \cdot B + 1)^2$ |
| Hub and spoke | Every worker talks to one central server | Parameter server |
| Ring | Each worker passes chunks to its neighbour | 5 workers, 8 passes |
| Straggler | A worker slower than the rest | 30% slower |
| Mini-batch | A small random group used for each update | 5,000 customers |

## Yesterday in Brief

- Yesterday's class looked at the support vector machine. It covered the primal problem and the dual problem.
- This is a quick recap, and then the pending parts continue.

## The Primal Problem, Again

- In the primal problem take $N = 1000$ rows of data and $D = 500$ features, where $D$ is the number of columns. Look at it from a data set perspective.
- Each record has to be compared with every other value.
- That gives about $10^{3} \times 10^{3}$ pairs, and with the features $N^{2}D$ computations.
- Imagine 1 million records: $10^{12}$ computations if the number of features $D$ is ignored. $N^{2}D$ is the cost, and $D$ is ignored here because the number of features is assumed to be small.
- This was a big challenge. That is why it is always said that a support vector machine can have a high number of features but needs a small number of records.
- A small data set with lots of features is absolutely not a problem. It works. The challenge was overcome using the dual problem.

## The Dual Problem, Again

- Take data with two classes and draw a line between them.
- The dual problem asks: why compute for points that are very far away from the support vectors?
- It only looks at the data that is close to the support-vector line, and compares how close those points are to each other.
- So instead of processing thousands of details for every data point, only pairwise similarity scores between a few critical boundary points are stored.
- With a huge number of features and very few samples, this drastically shrinks the memory.
- Remember what $10^{12}$ computations costs in memory: if one value is stored as FP32, that is 4 bytes each. Yesterday's numbers showed what a huge problem that is.

## The Kernel Trick

- With very high dimensions, the kernel trick comes in. The dual problem looks at the similarity: the dot product between pairs of points.
- The kernel trick acts as a mathematical shortcut. It calculates what the similarity would be between two points in a massive higher dimension without even moving the points.
- Picture a data set where the class labels are stars and circles. A straight line cannot separate them in two dimensions.
- Call the axes $u_1$ and $u_2$. Now add a third coordinate by squaring: $u_3 = u_2^{2}$ (or the squared distance from the centre).
- The data change dimension. The third dimension lets a plane be drawn between the classes.
- If the circles are marbles, the moment they are squared they move up.
- The points are not actually moved and no new coordinates are stored. The new value is only computed. That is the biggest advantage.

<Infographic
  src="/img/bits-mlso-m/s6-circles-lifted-3d.png"
  alt='Left: circles inside a ring of stars in two dimensions. Right: the same points lifted to three dimensions by squaring, with a plane between the low circles and the high stars.'
  caption="Where to look: 1. left, no straight line works. 2. right, squaring lifts the outer stars. 3. the green plane separates the two classes."
/>

- Yesterday's material was found overwhelming by many, but with the machine learning course behind you it is easy.

### Worked example: the 6-dimensional lift, step by step

This is the one to try with a pen. You can expect it as an exam question.

1. Take point $A = (x_1, x_2) = (2, 3)$ and point $B = (y_1, y_2) = (4, 5)$. Two features each.
2. Assume the data is not linearly separable in two dimensions, like the marbles and stars of a circular layout.
3. Create a new function $\phi$ that maps to a larger dimension, here six dimensions:

$$\phi(x_1, x_2) = \big(1,\ \sqrt{2}\,x_1,\ \sqrt{2}\,x_2,\ x_1^{2},\ \sqrt{2}\,x_1 x_2,\ x_2^{2}\big)$$

4. Apply the same function to $B$, replacing $x_1$ by $y_1$ and $x_2$ by $y_2$.
5. Compute $\phi(A) \cdot \phi(B)$ by multiplying the matching entries and adding:

$$1 + (\sqrt{2}\cdot 2)(\sqrt{2}\cdot 4) + (\sqrt{2}\cdot 3)(\sqrt{2}\cdot 5) + 2^{2}\cdot 4^{2} + (\sqrt{2}\cdot 6)(\sqrt{2}\cdot 20) + 3^{2}\cdot 5^{2}$$

6. That is $1 + 16 + 30 + 64 + 240 + 225 = 576$.
7. Now apply the kernel trick: $K(A, B) = (A \cdot B + 1)^{2}$.
8. $A \cdot B = 2 \times 4 + 3 \times 5 = 8 + 15 = 23$.
9. $(23 + 1)^{2} = 24^{2} = 576$.

- In words: the same number, from one dot product and a square. You can try other combinations; it works.
- You need to derive the function $\phi$ for this to work; the derivation is not needed here.
- The 576 does not mean anything by itself. It only shows that converting to a higher dimension, here 6, and the kernel shortcut agree.
- Count the work: 6 computations for $A$, 6 for $B$, then multiplying: about 13 operations. The kernel needs only a dot product and a square.
- If $x_1, x_2$ were 500 features, the lift becomes extremely large. The kernel remains a dot product and a square. That is the computation and memory saving.

<Infographic
  src="/img/bits-mlso-m/s7-polynomial-kernel-example.png"
  alt='Two panels: lift A and B to six dimensions and add the products to get 576, with about 13 operations; or compute A dot B plus one, squared, which is 24 squared equal to 576.'
  caption="Where to look: 1. left, the six-dimensional route. 2. right, the kernel route in two dimensions. 3. both give 576."
/>

```python
import math

import numpy as np


def phi(p):
    x1, x2 = p
    r = math.sqrt(2)
    return np.array([1, r * x1, r * x2, x1 ** 2, r * x1 * x2, x2 ** 2])


a, b = (2, 3), (4, 5)
print("phi(A) =", phi(a).round(2))
print("phi(B) =", phi(b).round(2))
print("phi(A) . phi(B) =", round(float(phi(a) @ phi(b)), 6))
dot = a[0] * b[0] + a[1] * b[1]
print("A . B =", dot, " (A . B + 1)^2 =", (dot + 1) ** 2)

rng = np.random.default_rng(0)
ok = True
for _ in range(1000):
    p, q = rng.normal(size=2), rng.normal(size=2)
    ok = ok and math.isclose(float(phi(p) @ phi(q)), (p @ q + 1) ** 2, rel_tol=1e-9)
print("same value for 1000 random pairs:", ok)

for d in (2, 500):
    lifted = (d + 1) * (d + 2) // 2
    print(f"d = {d:>3}: lifted vector has {lifted:>7,} numbers; kernel needs {d} multiplications, {d - 1} additions, 1 add, 1 square")
```

Output:

```text
phi(A) = [1.   2.83 4.24 4.   8.49 9.  ]
phi(B) = [ 1.    5.66  7.07 16.   28.28 25.  ]
phi(A) . phi(B) = 576.0
A . B = 23  (A . B + 1)^2 = 576
same value for 1000 random pairs: True
d =   2: lifted vector has       6 numbers; kernel needs 2 multiplications, 1 additions, 1 add, 1 square
d = 500: lifted vector has 125,751 numbers; kernel needs 500 multiplications, 499 additions, 1 add, 1 square
```

**Reading the output.**

- The lifted vectors multiply to 576, and $(23 + 1)^2$ is 576: the hand example.
- The two routes agree for 1,000 random pairs, not just for $A$ and $B$.
- With 2 features the lifted vector has 6 numbers. With 500 features it has 125,751 numbers, while the kernel still needs only a 500-term dot product, a plus one and a square.
- A wrong answer in class would come from a slip in one of the six products. The check $(A \cdot B + 1)^{2}$ catches it.

**Line by line.**

- `math.sqrt(2)` multiplies the cross terms. Without it the six-dimensional product would not equal $(A \cdot B + 1)^{2}$.
- `(d + 1) * (d + 2) // 2` counts the numbers in the degree-2 lift of $d$ features.

## Hub and Spoke: the Parameter Server

- Yesterday also covered SGD and then the parameter server. The parameter server is more of a hub-and-spoke model.
- The parameter server sits in the middle. Everybody computes the data and sends it to the central system, which does the sum.
- This is great for sparse data. For a recommendation engine it works very well, because everybody computes and sends to the central one that does the all-reduce.
- The biggest disadvantage is that it becomes a bottleneck. Every worker tries to get the data from it at the same time: everybody wants the model data at once.
- If the system is running asynchronously, stale data cannot be avoided.

## The Ring

- Instead of that, there is also the ring model of computation. It was first seen for synchronous SGD, where all the data is awaited.
- Each worker does its stochastic gradient descent and passes a chunk to its neighbour.
- After the chunks have been passed around the circle twice, everybody ends up with the exact combined total.
- Think of 1,000 GPUs instead of the 5 drawn. Every GPU's network bandwidth is used equally.
- Everyone finishes the ring together, which means every GPU always works with the same, up-to-date model.
- If the work is asynchronous there is a challenge.
- The same problem as with the parameter server arises: stragglers. If one GPU lags by, say, 30%, every other GPU sits idle. All 1,024 GPUs have done their job and are just idle.

```python
import numpy as np

g = 5
rng = np.random.default_rng(0)
grads = rng.integers(1, 10, size=(g, g)).astype(float)
print("each worker's gradient, cut into", g, "chunks:\n", grads.astype(int))
total = grads.sum(axis=0)
buf = grads.copy()
for step in range(g - 1):
    for w in range(g):
        c = (w - step) % g
        buf[(w + 1) % g, c] += buf[w, c]
for step in range(g - 1):
    for w in range(g):
        c = (w + 1 - step) % g
        buf[(w + 1) % g, c] = buf[w, c]
print("after", 2 * (g - 1), "neighbour-to-neighbour passes, every worker holds the total:", bool(np.allclose(buf, total)))
print("the total:", total.astype(int))

for workers, slow in [(1024, 1.3), (8, 1.3), (8, 1.0)]:
    times = np.ones(workers)
    times[-1] = slow
    step = times.max()
    print(f"{workers:>4} workers, one {slow - 1:.0%} slower: every step takes {step:.1f}, useful work {times.mean() / step:.1%} of the time")
```

Output:

```text
each worker's gradient, cut into 5 chunks:
 [[8 6 5 3 3]
 [1 1 1 2 8]
 [6 9 5 6 9]
 [7 6 5 6 9]
 [3 8 7 1 4]]
after 8 neighbour-to-neighbour passes, every worker holds the total: True
the total: [25 30 23 18 33]
1024 workers, one 30% slower: every step takes 1.3, useful work 76.9% of the time
   8 workers, one 30% slower: every step takes 1.3, useful work 79.8% of the time
   8 workers, one 0% slower: every step takes 1.0, useful work 100.0% of the time
```

**Reading the output.**

- Five workers each cut their gradient into 5 chunks. After 8 neighbour-to-neighbour passes, $2(G-1)$ of them, every worker holds the same exact total. That is "around the circle twice".
- A worker 30% slower holds back all 1,024: useful work is 76.9% of the time.
- With 8 workers the loss is similar (79.8%), because the slowest worker sets the pace for everyone, however many there are.

**Line by line.**

- The first loop adds neighbour chunks round the ring (reduce). The second loop copies the finished chunks round (gather).

## Stochastic Gradient Descent: a Survey

- What is stochastic gradient descent? Think of an online store that takes feedback.
- How do you improve the service? Customers say this is good, this is bad. To improve you must take feedback.
- Say there are 1,000,000 customers. You could take feedback from all of them and slightly adjust the business strategy so that everybody is happy.
- That is very painful: one million customers, some responding, some not. So much data to compute.
- In regular gradient descent the update is based on every data point. In stochastic gradient descent, with its forward pass and backward pass, a small random group is selected instead.
- Instead of 1 million people take 500 people, or 5,000. The right number has to be found: too few cannot work. You cannot take the opinion of two people and say the population behaves like this.
- Taking 5,000 users is a mini-batch. The same is done with training data: take a small batch, look at it and adjust the gradients.
- The challenge: polling a small sample can be noisy and not precise. That is what is done in an exit poll after an election: a small sample tells who is going to win. An organisation's exit interview, by contrast, takes a view from everybody.
- So with a mini-batch the computation and memory reduce significantly.
- Back to the kernel trick: the six-dimensional data gave the same value as the shortcut. Using the kernel trick, computation and memory come down significantly. That matters when there is a very large number of features and a large data set.

```python
import numpy as np

rng = np.random.default_rng(0)
n = 1_000_000
satisfied = rng.random(n) < 0.62
print("all", f"{n:,}", "customers: true share of happy customers", round(float(satisfied.mean()), 4))
for size in (2, 500, 5000):
    estimates = np.array([satisfied[rng.integers(0, n, size)].mean() for _ in range(300)])
    print(f"poll of {size:>5}: estimates range {estimates.min():.2f} to {estimates.max():.2f}, typical error {np.abs(estimates - satisfied.mean()).mean():.3f}")
```

Output:

```text
all 1,000,000 customers: true share of happy customers 0.6198
poll of     2: estimates range 0.00 to 1.00, typical error 0.298
poll of   500: estimates range 0.57 to 0.68, typical error 0.017
poll of  5000: estimates range 0.60 to 0.64, typical error 0.006
```

**Reading the output.**

- The true share of happy customers is 0.6198 for all one million.
- A poll of 2 is useless: its typical error is 0.298, and the estimates swing from 0 to 1.
- A poll of 500 is typically off by 0.017 and a poll of 5,000 by 0.006. The error falls roughly as one over the square root of the sample size.
- This is exactly the trade of a mini-batch: a cheaper, noisier estimate.

**Line by line.**

- `satisfied[rng.integers(0, n, size)].mean()` draws a random sample of customers and averages it, repeated 300 times to see the spread.

## Common mistakes

- **Writing the lift without $\sqrt{2}$.** The cross terms need the $\sqrt{2}$ factors for the identity to hold.
- **Believing the kernel trick computes less per pair than a dot product.** It costs one dot product in the original space, then a plus one and a square. The saving is against building the lifted vectors.
- **Thinking the ring avoids stragglers.** A ring is synchronous, so the slowest worker holds everyone.
- **Polling too few.** A sample of two is noise. Choose the mini-batch by how much noise you can accept.

## Practice questions

:::note Added for this site
- The class said the kernel example may appear in the exam. These practice questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Compute $(A \cdot B + 1)^{2}$ for $A = (2, 3)$, $B = (4, 5)$.</summary>

- $A \cdot B = 8 + 15 = 23$.
- $(23 + 1)^{2} = 576$.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is the cost of the primal problem, in $N$ and $D$?</summary>

- $N^{2} D$. For a million records and a small $D$ that is about $10^{12}$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Why does the dual suit many features and few samples?</summary>

- It stores similarities between the few boundary points, so memory depends on the number of samples, not the number of features.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> The lift of $A = (2, 3)$ to six dimensions: write it.</summary>

- $\phi(A) = (1, 2\sqrt{2}, 3\sqrt{2}, 4, 6\sqrt{2}, 9) \approx (1, 2.83, 4.24, 4, 8.49, 9)$.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> In a ring of $G$ workers, how many neighbour-to-neighbour passes does an all-reduce take?</summary>

- $2(G - 1)$: $G - 1$ to add the chunks round the ring and $G - 1$ to copy the totals back. For 5 workers, 8 passes.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> 1,024 GPUs, one is 30% slower, in a synchronous ring. What share of the time is useful work?</summary>

- Every step takes 1.3. The average worker is busy for about 1.0 of it, 76.9%.

</details>

## Go deeper

- Cortes and Vapnik, "Support-vector networks", Machine Learning, 1995.
- Li et al., "Scaling distributed machine learning with the parameter server", OSDI 2014.

## Check yourself

- I can compute the polynomial kernel example both ways and get 576.
- I can explain why the dual suits many features and few samples.
- I can describe the ring, the hub and the straggler.
- I can say why a mini-batch is noisy but cheap.

## Where to go next

- Next: [Async SGD, Staleness and the Critical Batch Size](/docs/bits/mlso-madhusudhanan/session-7/async-sgd-critical-batch).
- Related: [SMO, cascade and random features](/docs/bits/mlso-madhusudhanan/session-6/smo-cache-cascade-features).
