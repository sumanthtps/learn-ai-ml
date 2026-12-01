---
id: bits-mlso-s1-complexity
title: "Performance Metrics and Complexity Analysis: Time and Space Complexity"
sidebar_label: "1 · Time and space complexity"
sidebar_position: 1
slug: /bits/ml-system-optimization/session-1/complexity
description: "Why ML systems need performance numbers, how time complexity and the three asymptotic notations predict growth, how searching and sorting compare, and how space complexity decides whether a job fits in memory."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Time and space complexity turn "it feels slow" and "will it fit?" into growth rules you can predict before you run the job.

:::note Source and status
- Class of Prof. S P Chokkalingam.
- Follows class meeting 1 (25 October 2026) and deck 1, from the opening through space complexity.
- The next chapters cover throughput, latency and Little's Law, then speedup, Amdahl's Law and efficiency.
- All four code blocks were run with Python 3.12.4 and numpy 2.5.5. Every number printed in the text came from those runs.
- Nothing here was timed on a clock. All figures are operation counts or byte counts.
- Two spoken claims were corrected (the cases-versus-bounds mix-up and the linear search best case). Both are marked as `Correction` notes below.
:::

:::tip Before you start
- Reading time: about 35 minutes, plus 5 minutes to run the code.
- You should know what a loop, an array and a function call are. General background, no chapter needed.
- You should know what a logarithm is: $\log_2 n$ is the number of times you halve $n$ to reach 1. The hand examples below show it.
- After this chapter you can:
  - Say why an ML system needs performance numbers at all.
  - Read $O$, $\Omega$ and $\Theta$ and place the common growth rates in order.
  - Compare linear search, binary search, merge sort and bubble sort by counting operations.
  - Estimate the memory of an algorithm as input space plus auxiliary space plus stack.
:::

## In 30 seconds

- Everyday example: a streaming app suggests films from your watch history. If the catalogue doubles, will the suggestions take twice as long, or four times? Complexity answers that.
- Analogy: complexity is a recipe's scaling rule. Doubling a salad doubles the chopping. Doubling the number of handshakes in a room more than doubles them.
- Time complexity counts how the work grows with input size $n$.
- Space complexity counts how the memory grows with $n$.
- Both ignore the machine. That is why they predict well, and also why they are not the whole story.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Time complexity | How execution time grows with input size $n$ | Linear search takes about $n$ comparisons |
| Space complexity | How memory grows with input size $n$ | Merge sort needs one extra array of size $n$ |
| Big O, $O$ | Upper bound on growth | $T(n)=O(n^2)$ means "no worse than a constant times $n^2$" |
| Big Omega, $\Omega$ | Lower bound on growth | $T(n)=\Omega(1)$ means "at least a constant" |
| Big Theta, $\Theta$ | Tight bound: grows exactly like $f(n)$ | $\Theta(n\log n)$ for merge sort |
| Auxiliary space | Temporary memory the algorithm adds | The merge buffer |
| Recursion stack | Memory used by nested function calls | Depth $d$ gives $O(d)$ |
| Recurrence | A cost written in terms of a smaller copy of itself | $T(n)=2T(n/2)+O(n)$ |

## Why performance matters in ML

- Everyday machine learning (ML): video and shopping apps recommend items from your earlier watching and searching.
- The data is stored, and the recommendations follow from it.
- A second example is telling a cat from a dog.
  - Show a person 100 pictures of cats and dogs.
  - Show one new picture. They name it at once, because they have seen many examples.
  - That naming task is classification.
- Classification and regression sit inside the three learning styles. All three matter.

### The three learning styles

- Supervised learning: the data is labelled.
  - Give the model 100 pictures, each labelled "cat".
  - It learns from the labels and produces classification outputs.
- Unsupervised learning: the data has no labels.
  - The same 100 cat pictures go in with no label.
  - The model must find structure from the features alone.
- Reinforcement learning: the machine learns from an environment and interacts with it.
  - It does not learn alone from a fixed dataset.
  - It learns by acting and seeing what comes back.

:::note Correction
Reinforcement learning is not "half labelled". It has no labelled answers. The feedback is a reward signal from the environment, often delayed.
:::

### Metrics decide whether a model is worth releasing

- The question "is this model good enough to release?" is answered with metrics.
- Model-quality metrics include accuracy, recall, precision and the F1 score.
- Throughput also matters, and so does the cost of the algorithms. That is the subject of this module.
- If the metric value is low, the trained model is of no use and should not be deployed.
- Worked example (a medical case):
  1. A model must say whether a bone is affected by rheumatoid arthritis.
  2. The team fixes one data preparation method (augmentation, pre-processing) and trains for a long time.
  3. They then look at accuracy, recall and F1 on their data set.
  4. If everything suits the data set and the person is satisfied, the model is deployed.
  5. If accuracy is only 40 percent, it is not deployed. The classification would not be reliable.
  6. The work then goes back to the first steps: train on more data and repeat.
- Two families of numbers are in play:
  - Performance metrics: how well the machine was trained and how the data behaved.
  - Evaluation metrics: errors such as mean square error, used for regression, to improve the model.

:::note Added for this site
In the rest of this module, "performance" means speed and cost: time, memory, throughput, latency, speedup and efficiency. Accuracy, recall, precision, F1 and mean square error measure model quality and are a separate family. Keep the two apart when a number is quoted.
:::

## Why measure performance at all

- A machine costs money. We ask how its cost grows, how much it does per second, and how long one search takes.
- We also ask how many more machines or processors are needed.
- Each question has its own tool, shown in the picture.

<Infographic src="/img/bits-mlso/s1-why-four-questions.png" alt="Four cards. How does cost grow: data doubles from 1M to 2M rows, does training take 2 times or 4 times longer, answer time and space complexity. Work per second: a recommender gets 5,000 requests per second at peak, answer throughput. Time for one: a user taps search and anything over about 100 ms feels slow, answer latency. More machines: 8 processors but the job is only about 2.6 times faster, answer speedup and Amdahl's Law." caption="Read left to right: each question on the card maps to one metric. These four metrics are the whole of this session." />

- How does the cost grow? Use time and space complexity.
- Work per second? Use throughput: how many tasks per second the system finishes.
- Time for one thing? Use latency. Anything over about 100 ms feels slow to a user tapping "search".
- More machines? Use speedup and Amdahl's Law. Eight processors gave only about 2.6 times, not 8 times. The reason comes in the third chapter.
- These four are the main topics: time and space complexity, throughput, latency, and speedup with Amdahl's Law.

## The idea in plain words

- **Idea:** count the basic steps an algorithm takes, as a function of the input size $n$.
- **Idea:** keep only how the count grows. A growth rule outlives any one machine.
- **Worked example (hand count):**
  1. Look for a name in an unsorted list of 16 names.
  2. In the worst case you check all 16. That is $n$ checks.
  3. Look for a name in a sorted list of 16 by halving: 16, 8, 4, 2, 1. That is 5 looks.
  4. Double the list to 32. Linear search needs 32. Halving needs one more look, 6.
- **In words:** doubling the input doubles a linear cost but adds only one step to a halving cost.
- **Failure case:** complexity ignores the constant factor and the hardware. A slow $O(n)$ loop can lose to a fast $O(n \log n)$ one on a small $n$.

## Time complexity

- Time complexity measures how the execution time of an algorithm grows with the size of its input $n$.
- It is independent of hardware but depends on the structure of the algorithm.
- Running a program takes some time, and the structure of the code decides it: `for` loops, `while` loops and `if` conditions.
- Every such clause is counted, and the total count is the time complexity.
- $T(n)$ is the time taken to process an input of size $n$.

### What it is for

- It helps predict performance for large inputs.
- It allows a comparison between different algorithms solving the same problem.
- It guides optimisation in high-performance computing (HPC), where the aim is to go faster with a guarantee of accuracy.
- Comparison example: a random forest on one side and a support vector machine (SVM) on the other. Model-quality metrics compare their results. Time complexity compares their cost and tells you which is cheaper to run.
- Good optimisation means high performance, so the time complexity must be considered as much as the accuracy.

### The three asymptotic notations

- Asymptotic means "for large $n$".
- **Big O, $O$:** upper bound, used for the worst-case time.
- **Big Omega, $\Omega$:** lower bound, used for the best-case time.
- **Big Theta, $\Theta$:** tight bound, used for the average-case time.

$$
T(n)=O(f(n)) \;\Rightarrow\; T(n)\le c\cdot f(n)\ \text{for large } n
$$

- In words: from some size onwards, the time never exceeds a constant $c$ times $f(n)$.

$$
T(n)=\Omega(f(n)) \;\Rightarrow\; T(n)\ge c\cdot f(n)\ \text{for large } n
$$

- In words: from some size onwards, the time is never below a constant times $f(n)$.

$$
T(n)=\Theta(f(n)) \;\Rightarrow\; \text{the algorithm grows exactly like } f(n)
$$

- In words: the time is squeezed between two constant multiples of $f(n)$.

:::note Correction
The three symbols are bounds on a growth rate. They are not the same thing as the three cases. Best, average and worst case are three different inputs, and each can be bounded with $O$, $\Omega$ or $\Theta$. The usual pairing (O for worst, Omega for best, Theta for average) is a handy reading of the table below, not a definition.
:::

### Growth rates of the four classic algorithms

| Algorithm | Best case | Average case | Worst case |
| --- | --- | --- | --- |
| Linear search | $\Omega(1)$ | $\Theta(n)$ | $O(n)$ |
| Binary search | $\Omega(1)$ | $\Theta(\log n)$ | $O(\log n)$ |
| Merge sort | $\Omega(n\log n)$ | $\Theta(n\log n)$ | $O(n\log n)$ |
| Bubble sort | $\Omega(n)$ | $\Theta(n^2)$ | $O(n^2)$ |

- These are basic algorithms that work on an array.
- Use them to sort an array, to search for one value, or to count how many values exceed a threshold.
- To find something, you traverse the array, and these algorithms say how.

### Common growth classes

- $O(1)$: constant time, independent of $n$.
- $O(\log n)$: logarithmic, for example binary search.
- $O(n)$: linear, for example linear search or the sum of an array.
- $O(n\log n)$: log-linear, for example merge sort, and quicksort on average.
- $O(n^2)$: quadratic, for example bubble sort and insertion sort.
- $O(2^n)$ and $O(n!)$: exponential and factorial. Impractical for large $n$ because the code would take far too long to finish.

### The algorithm matters more than the hardware

<Infographic src="/img/bits-mlso/s1-growth-curves-sorting-million.png" alt="A line chart of operations against input size n for O(1), O(log n), O(n), O(n log n) and O(n squared), where the n squared curve shoots up first. On the right, sorting 1 million items on a machine doing about a billion simple operations per second: merge sort needs about 2 times 10 to the 7 operations, roughly 0.02 seconds; bubble sort needs about 10 to the 12 operations, roughly 17 minutes. A 10 times faster CPU turns 17 minutes into about 1.7 minutes, a better algorithm turns it into 0.02 seconds." caption="Look at the right-hand cards first: the same job costs 0.02 seconds or 17 minutes depending only on the algorithm." />

- The curves show that the algorithm masters more than the hardware does.
- Worked example (sort 1 million items, a machine doing $10^9$ simple operations per second):
  1. Merge sort needs about $n\log_2 n = 10^6 \times 19.93 \approx 2\times10^7$ operations.
  2. At $10^9$ operations per second that is about 0.02 seconds.
  3. Bubble sort needs about $n^2 = 10^{12}$ operations.
  4. At the same speed that is $10^{12}/10^9 = 1000$ seconds, about 17 minutes.
  5. A CPU ten times faster brings 17 minutes to about 1.7 minutes. A better algorithm brings it to 0.02 seconds.
- **In words:** a faster chip shaves a constant factor, a better algorithm changes the growth.
- **Failure case:** the picture assumes a clean count of simple operations. Real code has cache misses and overheads, so only the ratio is trustworthy, not the exact seconds.

## Code you can run: growth rates

The block below prints the work for a range of sizes and repeats the sorting estimate from the picture.

```python
import math

sizes = [10, 100, 1000, 10**6]
print("n, log2(n), n*log2(n), n^2")
for n in sizes:
    print(n, round(math.log2(n), 2), round(n * math.log2(n)), n * n)

n = 10**6
ops_per_second = 10**9
merge_ops = n * math.log2(n)
bubble_ops = n * n
print("merge sort ops", f"{merge_ops:.2e}", "seconds", round(merge_ops / ops_per_second, 3))
print("bubble sort ops", f"{bubble_ops:.2e}", "minutes", round(bubble_ops / ops_per_second / 60, 1))
print("10x faster CPU, bubble sort minutes", round(bubble_ops / (10 * ops_per_second) / 60, 2))
print("2^30 =", 2**30, " 20! =", math.factorial(20))
```

Output:

```text
n, log2(n), n*log2(n), n^2
10 3.32 33 100
100 6.64 664 10000
1000 9.97 9966 1000000
1000000 19.93 19931569 1000000000000
merge sort ops 1.99e+07 seconds 0.02
bubble sort ops 1.00e+12 minutes 16.7
10x faster CPU, bubble sort minutes 1.67
2^30 = 1073741824  20! = 2432902008176640000
```

**Reading the output**

- At $n=10^6$, $n\log_2 n$ is 19,931,569, about $2\times10^7$. That is the merge sort count.
- At the same size $n^2$ is $10^{12}$, about 50,000 times more.
- The estimate gives 0.02 seconds for merge sort and 16.7 minutes for bubble sort.
- A 10 times faster CPU gives 1.67 minutes, still far from 0.02 seconds.
- $2^{30}$ is already over a billion and $20!$ is about $2.4\times10^{18}$, which is why exponential and factorial rates are called impractical.

**Line by line**

- `n * math.log2(n)` is the merge sort count. The base of the logarithm is 2 because the problem is halved each time.
- `f"{merge_ops:.2e}"` prints in scientific notation so that the 1.99e+07 stays readable.
- The division by 60 turns seconds into minutes for the bubble sort line.

## Searching: linear and binary

- Linear search looks for an element in an array of size $n$.
- Worst case: $T(n)=\text{comparisons made}=n$, so $T(n)=O(n)$.
- If the element happens to be in the first place, one comparison is enough. That is $\Omega(1)$.
- We do not know where it sits, so in general we walk along the array, and the cost is about $n$.
- Binary search works on a sorted array.
  - Compare with the middle item and throw away the half that cannot hold the target.
  - Repeat on the half that is left.

$$
T(n)=1+1+\cdots+1 \;(\log_2 n\ \text{times}) = O(\log n)
$$

- In words: each look costs one comparison and there are about $\log_2 n$ looks, because every look halves the range.

:::note Correction
Linear search has a best case of $\Omega(1)$ (target in the first position) and a worst case of $O(n)$. It is wrong to say both cases are $O(n)$ or that the worst case is $O(1)$. Reading an array element by a known index is a different operation: it needs no search, so it is $O(1)$ always.
:::

- Binary search needs the data to be sorted first. Without that condition, halving is not valid.
- **Failure case:** if sorting costs more than the number of searches you will do, binary search does not pay for itself.

## Code you can run: counting comparisons in a search

The next block counts the comparisons for every possible target, so the best, worst and average are measured and not guessed.

```python
import math


def linear_search(items, target):
    comparisons = 0
    for value in items:
        comparisons += 1
        if value == target:
            return comparisons
    return comparisons


def binary_search(items, target):
    low, high, comparisons = 0, len(items) - 1, 0
    while low <= high:
        mid = (low + high) // 2
        comparisons += 1
        if items[mid] == target:
            return comparisons
        if items[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return comparisons


for n in [16, 1024, 4096]:
    data = list(range(n))
    linear_counts = [linear_search(data, t) for t in data]
    binary_counts = [binary_search(data, t) for t in data]
    print(n, "linear best", min(linear_counts), "worst", max(linear_counts), "average", sum(linear_counts) / n)
    print(n, "binary best", min(binary_counts), "worst", max(binary_counts), "floor(log2 n)+1 =", math.floor(math.log2(n)) + 1)
```

Output:

```text
16 linear best 1 worst 16 average 8.5
16 binary best 1 worst 5 floor(log2 n)+1 = 5
1024 linear best 1 worst 1024 average 512.5
1024 binary best 1 worst 11 floor(log2 n)+1 = 11
4096 linear best 1 worst 4096 average 2048.5
4096 binary best 1 worst 13 floor(log2 n)+1 = 13
```

**Reading the output**

- Linear search: best 1, worst $n$, average $(n+1)/2$. For $n=16$ that is 8.5. This matches $\Omega(1)$, $O(n)$ and $\Theta(n)$.
- Binary search: best 1, worst $\lfloor\log_2 n\rfloor+1$. For $n=16$ that is 5, the hand count above.
- Going from 1024 to 4096 (four times as much data) adds only 2 looks for binary search (11 to 13). Linear search grows four times.
- A wrong value would show the worst case above the formula, which would mean the loop does not halve the range.

**Line by line**

- `mid = (low + high) // 2` picks the middle. Integer division keeps the index whole.
- `if items[mid] < target: low = mid + 1` discards the lower half. The other branch discards the upper half.
- Counting happens before the equality test, so a hit on the first look counts as 1.

## Recursive algorithms and merge sort

- Time can be defined recursively. Merge sort splits the input in two halves, sorts each, and merges.

- The cost of merge sort satisfies a recurrence:

$$
T(n)=2\cdot T\!\left(\frac{n}{2}\right)+O(n)
$$

- In words: sorting $n$ items costs two sorts of $n/2$ items plus a merge pass of about $n$ steps.
- The Master theorem solves this kind of recurrence. For this one it gives $T(n)=O(n\log n)$.
- **Worked example (unrolled by hand, with $T(1)=0$ and a merge cost of exactly $n$):**
  1. $T(2)=2\times T(1)+2=2$.
  2. $T(4)=2\times T(2)+4=8$.
  3. $T(8)=2\times T(4)+8=24$.
  4. Compare: $8\log_2 8=24$. The recurrence equals $n\log_2 n$ at powers of two.
- **Why the Master theorem gives $n\log n$:**
  1. Here there are $a=2$ sub-problems, each of size $n/b$ with $b=2$.
  2. The merge cost is $f(n)=n$.
  3. Compare $f(n)$ with $n^{\log_b a}=n^{\log_2 2}=n$. They are equal.
  4. When they are equal, every level of the recursion costs about $n$, and there are $\log_2 n$ levels. The total is $n\log n$.
- **Failure case:** the recurrence is an upper count. Real merges stop early when one half runs out, so the measured comparisons are lower, as the next block shows.

## Code you can run: merge sort against bubble sort

The next block counts comparisons in a real merge sort and a real bubble sort, and compares them with the formulas.

```python
import math
import random


def merge_sort(items, counter):
    if len(items) <= 1:
        return items
    mid = len(items) // 2
    left = merge_sort(items[:mid], counter)
    right = merge_sort(items[mid:], counter)
    merged = []
    i = j = 0
    while i < len(left) and j < len(right):
        counter["compare"] += 1
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    counter["aux"] += len(merged)
    return merged


def bubble_sort(items):
    items = list(items)
    comparisons = 0
    for end in range(len(items) - 1, 0, -1):
        for k in range(end):
            comparisons += 1
            if items[k] > items[k + 1]:
                items[k], items[k + 1] = items[k + 1], items[k]
    return comparisons


def recurrence(n):
    if n <= 1:
        return 0
    return 2 * recurrence(n // 2) + n


random.seed(7)
print("n, merge compares, recurrence T(n), n*log2(n), bubble compares, n(n-1)/2")
for n in [8, 64, 512, 2048]:
    data = [random.random() for _ in range(n)]
    counter = {"compare": 0, "aux": 0}
    merge_sort(data, counter)
    print(n, counter["compare"], recurrence(n), round(n * math.log2(n)), bubble_sort(data), n * (n - 1) // 2)
```

Output:

```text
n, merge compares, recurrence T(n), n*log2(n), bubble compares, n(n-1)/2
8 17 24 24 28 28
64 309 384 384 2016 2016
512 3958 4608 4608 130816 130816
2048 19932 22528 22528 2096128 2096128
```

**Reading the output**

- The recurrence column equals $n\log_2 n$ exactly: 24, 384, 4608, 22528.
- Real merge sort used fewer comparisons: 17 against 24 at $n=8$, and 19,932 against 22,528 at $n=2048$. The recurrence is an upper count, as the failure case said.
- Bubble sort used exactly $n(n-1)/2$: 28, 2016, 130,816, 2,096,128.
- At $n=2048$, bubble sort needed about 105 times as many comparisons as merge sort (2,096,128 against 19,932).
- Going from 512 to 2048 (4 times the data) multiplied merge sort work by about 5 and bubble sort work by 16. That is $n\log n$ against $n^2$.

**Line by line**

- `counter["compare"] += 1` sits inside the merge loop, so it counts only element comparisons.
- `counter["aux"] += len(merged)` records the extra array that each merge builds. That is the auxiliary space of merge sort, used in the space section below.
- `bubble_sort` has no early exit, so it always does $n(n-1)/2$ comparisons. A version that stops when a pass makes no swap would reach the $\Omega(n)$ best case in the table, on already sorted input.
- `random.seed(7)` makes the run repeatable.

## Space complexity

- Space complexity measures how much memory an algorithm needs relative to the input size $n$.
- It has three parts:
  - Input space: the memory needed to store the inputs.
  - Auxiliary space: the temporary space the algorithm uses.
  - Function or recursion stack: the memory for recursion calls.

$$
S(n)=S_{\text{input}}+S_{\text{auxiliary}}+S_{\text{stack}}
$$

- In words: the three kinds of memory are all in use together, so you add them.
- A model that needs more of any of the three needs a bigger machine.

### Why it matters

- It helps predict the memory needed for a large data set.
- It prevents memory overflow in HPC and parallel systems.
- It guides the choice of algorithm on memory-constrained systems.

### Will it even fit in memory?

<Infographic src="/img/bits-mlso/s1-space-memory-quadratic.png" alt="A bar chart of memory needed against input size n with a dashed line at a 16 GB GPU memory limit: n of 10,000 needs 0.4 GB, 30,000 needs 4 GB, 50,000 needs 10 GB, 100,000 needs 40 GB and is the only bar above the limit. A card says: make n 10 times bigger and memory grows 100 times; when data will not fit the job crashes with an out-of-memory error; this is why ML systems use batching, sparse formats and in-place algorithms." caption="The bar for n = 100,000 crosses the dashed limit. A job that does not fit does not run slowly. It crashes." />

- Making $n$ ten times bigger makes the memory 100 times bigger when the cost is $n^2$.
- When the data does not fit, the job does not run slowly. It crashes with an out-of-memory error.
- That is why ML systems use batching, sparse formats and in-place algorithms.

### Space of the four examples

| Algorithm | Space | Reason |
| --- | --- | --- |
| Linear search | $S(n)=O(1)$ | A few variables for the index and the comparison |
| Merge sort | $S(n)=O(n)$ | One auxiliary array for merging, size $n$ |
| Quick sort (in place) | $S(n)=O(\log n)$ on average | Recursion stack of depth $\log n$ |
| Matrix multiplication of two $n\times n$ matrices | $S(n)=O(n^2)$ | The output matrix is stored |

### Adding the parts

- $k$ scalar variables take constant space each, so together $O(k)$.
- $n$ input elements make the space grow with the input, so $O(n)$.
- A recursion of depth $d$ uses stack space for each call, so $O(d)$.

$$
S(n)=O(n+k+d)
$$

- In words: all three memories are used together, so they add.
- In Big O we keep only the term that grows fastest.
- If $k$ is constant and $d\le n$, then $S(n)=O(n)$, because $n$ grows fastest and dominates the total.

## Code you can run: how much memory, and how deep is the stack

The next block turns the memory picture into numbers and measures the recursion depth of a quicksort.

```python
import numpy as np

limit_gb = 16
print("n, float32 bytes for n x n matrix, GB, fits in 16 GB?")
for n in [10_000, 30_000, 50_000, 100_000]:
    gb = n * n * 4 / 1e9
    print(n, n * n * 4, round(gb, 2), gb <= limit_gb)

a = np.ones((1000, 1000), dtype=np.float32)
print("1000 x 1000 float32 nbytes", a.nbytes)

def quicksort_depth(items, depth=1):
    if len(items) <= 1:
        return depth
    pivot = items[len(items) // 2]
    low = [x for x in items if x < pivot]
    high = [x for x in items if x > pivot]
    return max(quicksort_depth(low, depth + 1), quicksort_depth(high, depth + 1))

rng = np.random.default_rng(3)
for n in [1000, 10_000, 100_000]:
    data = rng.permutation(n).tolist()
    print("n", n, "recursion depth", quicksort_depth(data), "log2(n)", round(np.log2(n), 1))

n, k, d = 1_000_000, 5, 20
print("S(n) terms n + k + d =", n + k + d, "dominant share of n", round(n / (n + k + d), 6))
```

Output:

```text
n, float32 bytes for n x n matrix, GB, fits in 16 GB?
10000 400000000 0.4 True
30000 3600000000 3.6 True
50000 10000000000 10.0 True
100000 40000000000 40.0 False
1000 x 1000 float32 nbytes 4000000
n 1000 recursion depth 22 log2(n) 10.0
n 10000 recursion depth 34 log2(n) 13.3
n 100000 recursion depth 46 log2(n) 16.6
S(n) terms n + k + d = 1000025 dominant share of n 0.999975
```

**Reading the output**

- A float32 number takes 4 bytes. An $n\times n$ matrix therefore takes $4n^2$ bytes: 0.4 GB, 3.6 GB, 10 GB and 40 GB.
- The picture rounds 3.6 GB to 4 GB. Only the last row exceeds the 16 GB limit.
- From $n=10{,}000$ to $n=100{,}000$ the memory goes from 0.4 to 40 GB, which is 100 times. That is the "10 times bigger, 100 times more memory" rule.
- The measured array of 1,000 by 1,000 float32 values is 4,000,000 bytes, equal to $4\times 10^6$.
- Quicksort depth went 22, 34, 46 as $n$ grew tenfold each time. A constant step of 12 per tenfold growth is logarithmic growth.
- The depth is a few times $\log_2 n$ here, not $\log_2 n$ itself, because a middle element is not a perfect median. Big O hides that constant.
- With $n=10^6$, $k=5$ and $d=20$, the input term is 99.9975 percent of the total. That is why we write $O(n)$.

**Line by line**

- `n * n * 4 / 1e9` is bytes divided by $10^9$, which gives gigabytes in the decimal sense.
- `dtype=np.float32` fixes 4 bytes per entry. With float64 each figure would double.
- `quicksort_depth` returns the deepest chain of calls, which is the stack depth.
- `rng.permutation(n).tolist()` gives a shuffled list of the numbers 0 to $n-1$, so the pivots are not sorted.

## Common mistakes

1. Taking Big O as "the" running time.
   - Why it feels right: it is the number printed in every table.
   - Do instead: Big O is an upper bound. State the case (best, average, worst) and the bound together.
2. Saying binary search is always faster.
   - Why it feels right: $\log n$ is smaller than $n$.
   - Do instead: it needs sorted data. Include the cost of sorting if you search only a few times.
3. Counting only the input as memory.
   - Why it feels right: the data is what you load.
   - Do instead: add the auxiliary array and the recursion stack. Merge sort doubles the memory of the data.
4. Treating a faster machine as a fix for a bad algorithm.
   - Why it feels right: hardware upgrades are easy to buy.
   - Do instead: compare growth first. A 10 times faster CPU cut 17 minutes to 1.7. A better algorithm cut it to 0.02 seconds.
5. Believing a slow job and a crashed job are the same problem.
   - Why it feels right: both are "it does not finish".
   - Do instead: time grows gradually. Memory has a hard wall, and crossing it stops the job.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Which notation describes an asymptotic upper bound on an algorithm's growth rate?</summary>

- Big O.
- Big Omega is the lower bound.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which notation represents a tight asymptotic bound?</summary>

- Big Theta.
- It is read as "grows exactly like", and it is the notation used for the average case in the table.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> What is the time complexity of traversing an array of $n$ elements once?</summary>

- $O(n)$.
- Each element is visited one time. That is the same reasoning as in linear search.

</details>

<details>
<summary><strong>Q4 (Easy).</strong> What is the time complexity of two nested loops over $n$ elements?</summary>

- $O(n^2)$.
- One loop is $n$. A second loop inside it repeats that $n$ times, so $n\times n$.

</details>

<details>
<summary><strong>Q5 (Easy).</strong> What is the time complexity of accessing an array element by its index?</summary>

- $O(1)$.
- You know where the element is, so no traversal is needed.

</details>

<details>
<summary><strong>Q6 (Easy).</strong> What is the time complexity of linear search in the worst case?</summary>

- $O(n)$.
- The target may be last or absent, so every element is checked.
- The best case is $\Omega(1)$ (see the Correction note in the searching section).

</details>

<details>
<summary><strong>Q7 (Easy).</strong> What condition must hold for binary search to work correctly on a standard array?</summary>

- The array must be sorted.
- Without order, discarding a half is not safe.

</details>

<details>
<summary><strong>Q8 (Easy).</strong> What is the time complexity of binary search in the worst case?</summary>

- $O(\log n)$.
- The range halves at every look, so about $\log_2 n$ looks. The run above gave 13 for $n=4096$.

</details>

<details>
<summary><strong>Q9 (Easy).</strong> What is the typical time complexity of merge sort?</summary>

- $O(n\log n)$.
- There are $\log_2 n$ levels of splitting and each level does about $n$ work in merging.

</details>

<details>
<summary><strong>Q10 (Easy).</strong> What does space complexity describe?</summary>

- The memory an algorithm uses as the input size changes.

</details>

<details>
<summary><strong>Q11 (Easy).</strong> What is the auxiliary space of an algorithm that uses a fixed number of extra variables?</summary>

- $O(1)$.
- Fixed extra variables do not grow with $n$.

</details>

<details>
<summary><strong>Q12 (Easy).</strong> If an algorithm stores an additional array of $n$ elements, what is its extra space complexity?</summary>

- $O(n)$.
- Merge sort is the standard example.

</details>

<details>
<summary><strong>Q13 (Medium).</strong> Why is asymptotic analysis useful when comparing algorithms?</summary>

- It compares how the cost grows when the input becomes large.
- It removes machine speed from the comparison, so the result holds on any computer.

</details>

<details>
<summary><strong>Q14 (Medium).</strong> Two algorithms have the same asymptotic complexity. Which factor can still change their actual execution time?</summary>

- Hardware and implementation details.
- Constant factors, cache behaviour, the language and the compiler all change the clock time without changing the growth rate.

</details>

<details>
<summary><strong>Q15 (Easy).</strong> Which search algorithm repeatedly divides a sorted search space into halves?</summary>

- Binary search.
- Each look compares with the middle item and keeps one half. It does not scan the array one by one.

</details>

<details>
<summary><strong>Q16 (Medium).</strong> An $n\times n$ float32 matrix is stored on a 16 GB device. For which of $n=10{,}000$, $30{,}000$, $50{,}000$ and $100{,}000$ does it fit?</summary>

- The first three: 0.4, 3.6 and 10 GB.
- $n=100{,}000$ needs 40 GB and does not fit.
- The memory is $4n^2$ bytes, so it grows with the square of $n$.

</details>

<details>
<summary><strong>Q17 (Stretch).</strong> At $10^9$ operations per second, how long does an $O(n^2)$ sort of $10^6$ items take, and how much does a 10 times faster CPU help?</summary>

- $n^2=10^{12}$ operations, which is 1000 seconds, about 16.7 minutes.
- A 10 times faster CPU gives about 1.67 minutes.
- An $O(n\log n)$ sort needs about $2\times10^7$ operations, which is 0.02 seconds. The algorithm beats the hardware.

</details>

## Go deeper

- Standard textbook treatments of asymptotic notation and the Master theorem in any introductory algorithms book. This chapter's numbers come from the runs above and from the deck, not from a web source opened on the day of writing.
- Next in this session: [Throughput, latency and Little's Law](/docs/bits/ml-system-optimization/session-1/throughput-and-latency).

## Check yourself

- I can explain why a metric is needed before an ML model is released.
- I can say which question each of the four metrics answers.
- I can order $O(1)$, $O(\log n)$, $O(n)$, $O(n\log n)$, $O(n^2)$ and $O(2^n)$ from cheapest to dearest.
- I can unroll $T(n)=2T(n/2)+n$ for $n=8$ by hand and get 24.
- I can add input, auxiliary and stack space and say which term dominates.
- I can estimate whether an $n\times n$ matrix fits in a given amount of memory.

## Where to go next

- Next chapter: [Throughput, latency and Little's Law](/docs/bits/ml-system-optimization/session-1/throughput-and-latency).
- Related: [Speedup, Amdahl's Law and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency).
