---
id: bits-mlsom-s4-random-forest-scale
title: "Four Ways to Parallelize a Forest, and Bootstrap via Poisson Weights"
sidebar_label: "5 · Forests and Poisson Weights"
sidebar_position: 5
slug: /bits/mlso-madhusudhanan/session-4/random-forest-at-scale
description: "Why a deep tree has trillions of node computations, how a recommendation system's two-second deadline motivates parallelism, how a random forest can be parallelised across trees, nodes, features and data, and how Poisson weights replace copying rows in a bootstrap."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** A forest is many independent trees, so it parallelises across trees up to the number of trees, and beyond that across nodes, features and data, while Poisson weights give each tree its bootstrap sample without copying any rows.

:::note Source and status
- Class of Prof. Madhusudhanan B, 29 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Deck `MLSO_Session_5_new.pptx` ("ML System Optimization, Session 5: Parallel Trees and Forests"). The class read slides 5 to 16. This chapter covers slides 15 and 16 (Four Ways to Parallelize a Forest, Bootstrap via Poisson Weights). The deep-tree count, the recommendation example and the forest basics come from the class. The earlier deck file `29-11-2026.pptx` held four random forest slides (random forest, naturally parallel, parallel training, parallel prediction); they are kept where the class discusses the same ideas.
- Code run with Python 3.12.4 and numpy 2.5.5, seeded. The variance-against-correlation numbers are an addition marked below.
- Traffic figures such as five million daily transactions are the class's estimate and were not looked up.
- The class stopped at the Poisson bootstrap (slides 16 and 17). The remaining slides, 17 to 26 (feature subsampling, a 500-tree plan, replicate or shard, oblivious trees, inference throughput, out-of-bag error, forests against boosting), are in [From the slides: forests at scale](/docs/bits/mlso-madhusudhanan/session-4/slides-forests-at-scale).
- The recording has no quiz.
:::

:::note Correction
- The depth example was spoken as "a depth of 20" and then as $2^{40}$. The correct pairing: a tree of depth 40 has up to $2^{40}$ nodes at its last level, and a complete tree has $2^{41} - 1 \approx 2.2 \times 10^{12}$ nodes in all.
- The time for one system was spoken as "100 seconds" and "1000 seconds" while the arithmetic was in progress. The consistent figures are $1.1 \times 10^{12}$ operations at 1 ns each, 1100 s, and at 10 ns each, 10 995 s (3.05 hours).
- The user count was spoken as "10 billion users". The sentence before it says 10 million; the chapter uses 10 million.
- The bootstrap example string `A B B D E E` has six letters from five. The chapter prints seeded five-letter draws instead.
:::

:::tip Before you start
- Reading time: about 35 minutes, plus 5 minutes to run the code.
- You should know work, span and speedup from [the first chapter](/docs/bits/mlso-madhusudhanan/session-4/work-span-brent) and splitting from [the second](/docs/bits/mlso-madhusudhanan/session-4/split-search-and-growth).
- After this chapter you can:
  - estimate the node count and the time of a deep tree on one system;
  - name the four levels of forest parallelism and say what limits each;
  - draw a bootstrap sample with Poisson weights and explain the memory saving.
:::

## In 30 seconds

- A shop wants to suggest a phone case in under two seconds. A single deep tree with 200 features may need trillions of steps. One system cannot do that in time.
- A random forest is many trees voting. Each tree can be trained alone, like hundreds of cooks each making their own dish for the same dinner.
- Analogy: a panel of judges. Each judge sees a random part of the evidence, and the verdict is the majority.
- The limit: if there are only 1000 judges you cannot use 2000 helpers on the tree level. Then you split work inside each tree.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Ensemble | Many models combined | 500 trees |
| Bootstrap | Sample $N$ rows with replacement | ABCDE gives CDBEA |
| Majority voting | The class most trees choose | 5 of 8 say fraud |
| Tree-level parallelism | One tree per worker | 1000 trees, 1000 workers |
| Node-level parallelism | Independent nodes at one depth | $2^L$ nodes |
| Multiplicity | Copies of a row in a bootstrap | 0, 1, 2 ... |
| Poisson weight | Random copy count with mean 1 | $e^{-1}/k!$ |
| Cosine similarity | Angle-based closeness of two vectors | Used in recommendation |

## Why a single deep tree is already too big

- In an earlier course, a decision tree meant learning how to split: impurity, information gain and the Gini index. That is only the loss function.
- Now imagine a tree with 200 features and depth 40. The earlier data sets were very small.
- Assume a binary tree. Count the computations per level:
  - root: 1 node, $2^0$;
  - level 2: 2 nodes, $2^1$;
  - level 3: 4 nodes, $2^2$;
  - level 4: 8 nodes, and so on.
- At depth 40 the last level alone has $2^{40}$ nodes.
- $2^{40} = 1\,099\,511\,627\,776$, about 1.1 trillion. That is 12 zeros.
- Can a single system do this? If one operation takes 1 ns the time is 1100 s. If it takes 10 ns, about 3 hours.
- Using 10 systems divides the time by 10.

```python
two40 = 2**40
print("2^40 =", two40)
nodes = 2**41 - 1
print("nodes in a full tree to depth 40:", nodes)
for ns in [1, 10]:
    secs = two40 * ns * 1e-9
    print("%2d ns per operation: %.0f s = %.2f h on one system; 10 systems: %.0f s" % (ns, secs, secs / 3600, secs / 10))
print("sum 1+2+4+...+2^40 =", sum(2**i for i in range(41)))
n, p = 10**6, 1000
trees = 1000
secs_each = 2
print("1000 trees x 2 s each serial:", trees * secs_each, "s")
import math
for workers in [1, 10, 100, 1000, 2000]:
    rounds = math.ceil(trees / workers)
    print("workers=%-5d wall time=%-6d s speedup=%-7.1f" % (workers, rounds * secs_each, trees * secs_each / (rounds * secs_each)))
```

**Reading the output**

- $2^{40} = 1\,099\,511\,627\,776$. A complete tree to depth 40 has $2^{41} - 1 = 2\,199\,023\,255\,551$ nodes, the same as the sum $1 + 2 + 4 + \dots + 2^{40}$.
- At 1 ns per operation one system needs 1100 s (0.31 h). At 10 ns it needs 10 995 s (3.05 h), and 10 systems need 1100 s.
- A forest of 1000 trees at 2 seconds each takes 2000 s serially. With 10 workers 200 s, with 100 workers 20 s, with 1000 workers 2 s.
- With 2000 workers the time stays 2 s and the speedup stays 1000: no more than one tree per worker is possible at this level.
- Failure case: the 2 s per tree is an assumption that matches the 2000 s serial total; the per-tree time was not stated.

**Line by line**

- `math.ceil(trees / workers)` is the number of rounds of trees a worker must train.
- Speedup is serial time divided by that wall time, so it stops at 1000.

## Why the deadline is two seconds: a recommendation system

- Consider a recommender at a large online shop.
- How many users and transactions does it see? As a rough estimate, about 5 million transactions a day. Say 10 million users come online.
- Not everyone buys.
- A buyer of a new phone gets accessory suggestions, such as a case. The accessory margin is attractive: for example Rs 200 extra on a Rs 2000 product is 10 percent, against a phone margin of perhaps 8 percent.
- But the recommender is not only accessories.
  - It uses taste: one customer buys only three branded shirts a year, another buys ten non-branded.
  - Historical data shows the type of spender, so a suitable accessory can be recommended.
- The real money is in recommending items the customer probably buys: for example finding a 50 to 60 percent chance that a customer buys a pair of Nike shoes.
- A film service works the same way.
  - It does not only follow your genre.
  - It looks at many people who watched the same films as you, such as their age or sex, and finds a relationship.
  - Cosine similarity can be used to compare users.
- All of this has to happen in less than two seconds.
- So a time of 100 seconds does not help. The question is where all the parallelism can be found.

### Where else has the course gone to find speed?

- Hardware level: the arithmetic and logic unit, instruction fetch and decode, what happens in each clock cycle. Squeeze every bit.
- Threads, then multiple cores, then threads within cores.
- GPUs and their architecture, and where data should sit: L1, L2 or contiguous RAM.
- Now the algorithm level: machine learning algorithms.
  - Decision tree learning with information gain and the Gini index ignored the cost.
  - A tree costs $O(N \log N)$ (earlier an $O(N^2)$ worst case).
  - The target becomes $O\!\left(\dfrac{N \log N}{P}\right) + \text{latency}$, with $P$ workers.
- The course shows what is available, as a shoe shop shows running, marathon, walking and casual shoes, and leaves you to choose. You may be a jack of all, but you will understand the key terms and know which area can be optimised in practice.
- Someone may already have implemented this. If not, you may have to implement it.
- So the question goes below the tree view of information gain: how to parallelise it, concept first. That is why the formulas matter.

## The random forest

- A random forest trains multiple trees using bootstrap samples.
- Bootstrapping is a very popular technique for random forests.
- Each tree also uses randomly selected features.
- Predictions are combined by majority voting for classification and by averaging for regression.
- Diverse trees reduce the variance.

$$\hat y \;=\; \frac{1}{T}\sum_{t=1}^{T} f_t(x)$$

- $T$: number of trees.
- $f_t(x)$: prediction of tree $t$ for input $x$.
- $\hat y$: the aggregated output, the average for regression or the majority vote for classification.
- In words: ask every tree and take the average or the vote.
- Bootstrap sampling gives each tree a different subset of data. Random feature selection at each split adds diversity.

### Independence during training

- Each tree $f_1, f_2, \dots, f_T$ is trained independently on its own bootstrap sample and random feature subset.
- So there are no dependencies between trees: each can be trained on a separate processor or core without waiting.
- This allows linear scaling with the number of processors, up to $T$.
- Perfect for multi-core CPUs, GPUs or distributed clusters.

### The parallel training time

$$T_{\text{parallel}} \;\approx\; \frac{T_{\text{serial}}}{P}$$

- $T_{\text{serial}}$: time to train all trees on one processor.
- $P$: number of processors.
- Each processor trains one or more trees independently. No synchronisation is needed until the results are aggregated.
- Ideal speedup: $S_{\max} \approx P$ if the number of trees $T \ge P$.
- In words: the speedup is the number of processors, as long as there are at least as many trees as processors.

### Parallel prediction

- Assign each tree, or a group of trees, to a processor $p = 1, \dots, P$.
- Each processor computes $f_t(x)$ independently for the trees $t$ it holds, $T_p$ being its set of trees.
- Aggregation after all processors finish:

$$\hat y \;=\; \frac{1}{T}\sum_{p=1}^{P}\sum_{t \in T_p} f_t(x)$$

- In words: sum the votes inside each processor, then add the processors' sums.
- The ideal parallel time for prediction is again $T_{\text{serial}}/P$, with $S_{\max} \approx P$ if $T \ge P$.
- The only synchronisation is the aggregation, the voting or averaging.

```python
import numpy as np

rng = np.random.default_rng(1)
T = 8
preds_cls = np.array([1, 0, 1, 1, 0, 1, 1, 0])
print("classification votes:", preds_cls.tolist(), "-> majority", int(preds_cls.sum() > T / 2))
preds_reg = np.array([3.2, 2.8, 3.5, 3.0, 2.9, 3.4, 3.1, 3.0])
print("regression average: %.3f" % preds_reg.mean())
t_serial = 40.0
for P in [1, 2, 4, 8, 16]:
    trees_per = int(np.ceil(T / P))
    t_par = trees_per * t_serial / T
    print("P=%-2d T=8 trees: wall %.1f s speedup %.2f (Smax=min(P,T)=%d)" % (P, t_par, t_serial / t_par, min(P, T)))
var_single = 1.0
for corr in [0.0, 0.3, 0.6]:
    var_forest = corr * var_single + (1 - corr) * var_single / T
    print("T=8 trees, tree correlation %.1f: variance of average %.3f" % (corr, var_forest))
```

**Reading the output**

- Eight trees voting `[1, 0, 1, 1, 0, 1, 1, 0]` give a majority of 1. Eight regression outputs average to 3.112.
- With 40 s of serial time for 8 trees: 2 processors take 20 s, 4 take 10 s, 8 take 5 s (speedup 8). With 16 processors the time is still 5 s: the speedup is capped at $T = 8$.
- Failure case: more processors than trees give nothing at the tree level.

:::note Added for this site
- The last three lines use the standard variance of an average of $T$ identical-variance models with pairwise correlation $\rho$: $\rho\sigma^2 + (1-\rho)\sigma^2/T$. With $\sigma^2 = 1$ and $T = 8$ it gives 0.125 for $\rho = 0$, 0.387 for $\rho = 0.3$ and 0.650 for $\rho = 0.6$.
- This shows why diverse trees matter: the less correlated the trees, the more voting reduces variance. The recording states the effect without the formula.
:::

**Line by line**

- `int(np.ceil(T / P))` is the number of trees each processor trains; the wall time is that times the per-tree time.
- `preds_cls.sum() > T / 2` is majority voting for 0/1 labels.

## Four Ways to Parallelize a Forest

- Tree-level parallelism.
  - Typical forests in industry have about 500 trees. 1000 trees is also common.
  - Say each tree takes 2 seconds. Serial time is 2000 s.
  - With 10 workers the time falls, and so on.
  - With 1000 trees one may use 1000 CPUs or GPUs: this is the maximum concurrency.
  - With 2000 CPUs nothing more can be done at this level.
  - So tree-level concurrency is limited by the number of trees.
  - If the data set is 80 GB, this is not enough. The next levels handle it.
- Node-level parallelism.
  - At depth $L$ there are $2^L$ independent nodes.
  - The root is one node, and it goes on down.
  - Much more effective and much more complicated.
- Feature-level parallelism.
- Data-level parallelism.
- Hybrid parallelism: use several workers inside one tree.


$$P_{\text{tree}} \le T, \qquad P_{\text{node}} \le 2^{\ell}, \qquad P_{\text{feat}} \le m \approx \sqrt{d}, \qquad P_{\text{hybrid}} = P_{\text{tree}} \times P_{\text{inside}}$$

- In words: tree-level work is capped by the number of trees $T$, node-level by the $2^\ell$ nodes open at level $\ell$, feature-level by the $m \approx \sqrt{d}$ features tried per split, and a hybrid multiplies the outer and inner levels.
- Example from the slide: on an 8-node by 16-core cluster, trees across 8 nodes and subtrees across 16 cores give $8 \times 16 = 128$ workers. Feature-level parallelism is weak there: $d = 400$ gives $m = 20$.

<Infographic
  src="/img/bits-mlso-m/s4-forest-hybrid.png"
  alt="Two cluster nodes, node 1 with trees 1 to 250 and node 2 with trees 251 to 500, each with four cores working on subtrees."
  caption="Where to look: 1. trees are split across nodes, with no traffic while training. 2. inside each node, cores share subtrees. 3. the hybrid multiplies the two."
/>

```mermaid
flowchart TB
  F["Forest of T trees"] --> TL["Tree level: one tree per worker<br/>limit: T"]
  F --> NL["Node level: 2^L independent nodes<br/>limit: width of the tree"]
  F --> FL["Feature level: split candidate features<br/>limit: d"]
  F --> DL["Data level: split rows<br/>limit: n"]
  TL --> H["Hybrid: combine levels"]
  NL --> H
  FL --> H
  DL --> H
```

- There is no gold standard. Any combination may be used.
  - Use tree-level parallelism, plus subtree-level parallelism as a second layer.
  - Add vertical splitting of the data set, or horizontal splitting.
- Now the complications become clear.
- In an organisation the problem to solve is identified first. A scientist may show that a feature set gives a very good recommender. With many transactions, even 1 percent extra revenue makes six months of effort and \$1 million spent on a recommender worthwhile.
- If the maths feels overwhelming, ignore it temporarily. Go through it several times and it gets easier.
- Four formulas cover the four ways: tree, node, feature and data level.

## Bootstrap via Poisson Weights

### Bootstrapping

- Bootstrap sampling adds diversity by selecting $N$ samples with replacement.
- Take a data set `A B C D E`. Sampling with replacement may give `D E A E C`, or `B B C C A`, or `C D B E A`.
- Some rows appear twice, some not at all.
- Can the original data be kept as it is and only the multiplicity (number of copies) recorded, instead of copying feature rows? Yes, with the Poisson approximation.

### Poisson's approximation

<Infographic
  src="/img/bits-mlso-m/s4-poisson-weights.png"
  alt="Bar chart of Poisson(1) probabilities: 0.368 for 0 copies (red, the out-of-bag set), 0.368 for 1, 0.184 for 2, 0.061 for 3, 0.015 for 4, 0.003 for 5."
  caption="Where to look: 1. the red bar: 36.8% of samples get weight 0, the out-of-bag set. 2. the equal bar for weight 1. 3. the mean weight is 1, so the expected size is still n."
/>

<Infographic
  src="/img/bits-mlso-m/s4-poisson-seeds.png"
  alt="Three seeds each producing a Poisson weight vector over the same rows, each feeding its own tree."
  caption="Where to look: 1. each worker has its own seed. 2. each seed gives a weight per row. 3. zeros are that tree's out-of-bag samples."
/>

<Infographic
  src="/img/bits-mlso-m/s4-poisson-memory.png"
  alt="Bars comparing a row copy of 10^6 times 400 times 4 bytes = 1.6 GB with weights of 10^6 times 1 byte = 1 MB, 1,600 times less."
  caption="Where to look: 1. the long red row-copy bar. 2. the tiny green weights bar. 3. the 1,600 times saving per tree."
/>

- The probability that a given row is chosen in one draw is $1/N$.
- Over $N$ independent draws the number of copies $K$ follows a binomial distribution:

$$P(K=k) \;=\; \binom{N}{k}\left(\frac{1}{N}\right)^{k}\left(1-\frac{1}{N}\right)^{N-k} \;\xrightarrow{\;N\to\infty\;}\; \frac{e^{-1}}{k!}$$

- $K$: number of copies of one row in a bootstrap sample.
- $N$: number of rows.
- $e^{-1}/k!$: the Poisson probability with mean 1.
- In words: a row appears 0, 1, 2, ... times with probability 0.368, 0.368, 0.184, ... for large $N$.
- Advantage: memory savings. Each worker keeps its rows and only stores a small weight for each row.
- Each worker uses a reproducible seed to generate independent weights for its local samples, without exchanging feature rows.
- Difference from an ordinary bootstrap:
  - an ordinary fixed bootstrap has $\sum K_i = N$ exactly;
  - independent Poisson weights have a sum distributed as Poisson with mean $N$, so the total varies a little.
- That is the only difference, and it is where the savings come from.

```python
import numpy as np

rng = np.random.default_rng(5)
data = np.array(list("ABCDE"))
for _ in range(3):
    idx = rng.integers(0, 5, 5)
    print("bootstrap sample:", "".join(data[idx]), " unique:", len(set(idx.tolist())))

n = 10**6
exact = np.bincount(rng.integers(0, n, n), minlength=n)
poisson = rng.poisson(1.0, n)
from math import exp, factorial
print("k  theory e^-1/k!   true bootstrap   Poisson weights")
for k in range(5):
    print("%d  %.4f           %.4f           %.4f" % (k, exp(-1) / factorial(k), (exact == k).mean(), (poisson == k).mean()))
print("fraction of rows used at least once: %.4f (1 - 1/e = %.4f)" % ((exact > 0).mean(), 1 - exp(-1)))
print("true bootstrap total draws:", int(exact.sum()))
print("Poisson total weight:", int(poisson.sum()), " difference", int(poisson.sum()) - n)
sums = [rng.poisson(1.0, 1000).sum() for _ in range(20000)]
print("sum of 1000 Poisson(1) weights: mean %.1f variance %.1f (Poisson(1000) has both 1000)" % (np.mean(sums), np.var(sums)))
print("memory: copying rows 4 bytes x 200 features x 10^7 = %.0f GB; weights 1 byte x 10^7 = %.0f MB" % (4 * 200 * 10**7 / 1e9, 10**7 / 1e6))
```

**Reading the output**

- Three seeded bootstrap draws of `ABCDE` give `DEAEC` (4 unique rows), `CDBEA` (5) and `BBCCA` (3).
- For one million rows: copy counts 0, 1, 2, 3, 4 have theory 0.3679, 0.3679, 0.1839, 0.0613, 0.0153. The true bootstrap gives 0.3676, 0.3682, 0.1842, 0.0608, 0.0153 and the Poisson weights 0.3679, 0.3678, 0.1837, 0.0616, 0.0154.
- A fraction 0.6324 of rows is used at least once, close to $1 - 1/e = 0.6321$.
- The true bootstrap draws exactly 1 000 000 rows. The Poisson weights sum to 1 000 226, a difference of 226 (0.02 percent).
- The sum of 1000 Poisson(1) weights over 20 000 trials has mean 999.9 and variance 1000.9, close to Poisson(1000) with both 1000.
- Memory: copying $10^7$ rows of 200 four-byte features is 8 GB. Storing one byte of weight per row is 10 MB.
- Failure case: with a few rows the Poisson size varies noticeably. The approximation is for large $N$.

**Line by line**

- `rng.integers(0, n, n)` is a true bootstrap: $n$ draws with replacement. `np.bincount` turns them into copy counts.
- `rng.poisson(1.0, n)` draws one weight per row without coordination between workers.

## Common mistakes

- Mistake: assuming a bigger cluster always speeds up a forest.
  - Why it feels right: trees are independent.
  - Do instead: remember tree-level speedup stops at $T$. Add node, feature or data parallelism after that.
- Mistake: treating a two-second deadline like a batch job.
  - Why it feels right: the training and prediction pipelines look alike.
  - Do instead: set the latency budget first and then choose the parallelism.
- Mistake: copying rows for every bootstrap.
  - Why it feels right: the definition says "sample with replacement".
  - Do instead: store one small weight per row.
- Mistake: reading the Poisson weights as exact.
  - Why it feels right: they match the bootstrap closely.
  - Do instead: remember the total varies, and the match is for large $N$.

## Practice questions

:::note Added for this site
- The recording had no quiz. These questions are written for the site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> How does a random forest combine its trees for classification and for regression?</summary>

- Classification: majority vote.
- Regression: average of the tree outputs.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A forest has 500 trees at 4 s each. Serial training time?</summary>

- $500 \times 4 = 2000$ s.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> For that forest, give the wall time and speedup with 50 and with 1000 workers.</summary>

- 50 workers: 10 trees each, 40 s, speedup 50.
- 1000 workers: 1 tree each, 4 s, speedup 500 (only 500 trees exist).

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A depth-30 complete binary tree: how many nodes at the last level and in total?</summary>

- Last level: $2^{30} = 1\,073\,741\,824$.
- Total: $2^{31} - 1 = 2\,147\,483\,647$.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why does a fixed bootstrap have $\sum K_i = N$ exactly, but Poisson weights do not?</summary>

- A bootstrap draws exactly $N$ rows, so the counts must add to $N$.
- Independent Poisson weights each have mean 1, so their sum is Poisson with mean $N$ and varies.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> What fraction of rows is absent from a bootstrap, and why does that matter?</summary>

- $P(K = 0) = e^{-1} \approx 0.368$.
- Those rows are unseen by the tree and can be used to estimate its error.

</details>

## Go deeper

- Boosting versus regular forest methods was announced for this session but not reached; later material will continue from the bootstrap.
- Slides on k-means, SVM, gradient descent and CNNs: [the final chapter](/docs/bits/mlso-madhusudhanan/session-4/slides-kmeans-svm-gd-cnn).
- Related in the other set: [Task-level parallelism](/docs/bits/ml-system-optimization/session-2/task-level-parallelism).

## Check yourself

- I can count nodes in a deep complete tree and convert that to time.
- I can name the four levels of forest parallelism and their limits.
- I can draw a bootstrap with Poisson weights and say what it saves.

## Where to go next

- Next: [From the slides: forests at scale](/docs/bits/mlso-madhusudhanan/session-4/slides-forests-at-scale), the deck's slides 17 to 26.
- Related: [Data-level parallelism](/docs/bits/ml-system-optimization/session-2/data-level-parallelism).
