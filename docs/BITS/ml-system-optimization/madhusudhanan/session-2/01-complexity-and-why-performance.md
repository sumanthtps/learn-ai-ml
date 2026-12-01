---
id: bits-mlsom-s2-complexity
title: "Why Performance Matters: Time and Space Complexity"
sidebar_label: "1 · Why performance, complexity"
sidebar_position: 1
slug: /bits/mlso-madhusudhanan/session-2/complexity
description: "Why training time and memory must be estimated before the compute budget is spent, how Big O, Omega and Theta describe growth, how searching and sorting compare, and how space complexity decides whether a job fits."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Before buying compute, estimate how time and memory grow with the data, because an algorithm that is fast on a small proof of concept can become unusable in production.

:::note Source and status
- Class of Prof. Madhusudhanan B, 1 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- This chapter follows the opening of that class (why performance matters, time complexity, space complexity). Deck: Ses-1 2.pptx by Praveenkumar Gopagoni supplies the formulas and the two pictures.
- Every code block was run with Python 3.12 and numpy; the printed numbers are the ones quoted.
- The 1,000,000-item sort times use an assumed machine of one billion simple operations per second. They are model arithmetic, not a benchmark.
- The 4 GB, 16 GB and 40 GB memory figures come from the deck and the class. The deck labels the 30,000 bar 4 GB; the exact value is 3.6 GB.
- Another view of the same topic by a different lecturer: [Time and space complexity](/docs/bits/ml-system-optimization/session-1/complexity).
:::

:::tip Before you start
- You should know what a list, a loop and a function call are. Data structures help, but the key ideas are rebuilt here: see [Before you start](/docs/bits/mlso-madhusudhanan/session-2/before-you-start).
- Reading time: about 35 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - estimate how training time changes when the number of records doubles;
  - read Big O, Omega and Theta and name the cost of linear search, binary search, merge sort and bubble sort;
  - say when a job will run out of memory and why that is different from running slowly.
:::

## In 30 seconds

- Everyday example: an Excel sheet feels fine at 50,000 rows, slows down around 500,000 rows and refuses more rows at about a million. The tool was never designed for that much data.
- Time complexity answers: if the data doubles, how much longer does the job take?
- Space complexity answers: if the data grows, will it still fit in memory?
- Analogy: a queue at a shop counter. One more customer adds a minute in a small shop and an hour in a very crowded one, and the shape of the growth is what you need to know.
- Both answers matter because compute is a bottleneck, and compute directly relates to cost.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Time complexity | How the running time of an algorithm grows with the input size $n$ | Bubble sort grows as $n^2$ |
| Space complexity | How the memory needed grows with $n$ | A merge sort needs an extra array of size $n$ |
| Big O | Upper bound, the worst case | Linear search is $O(n)$ |
| Omega ($\Omega$) | Lower bound, the best case | Linear search is $\Omega(1)$ |
| Theta ($\Theta$) | Tight bound, the average case | Binary search is $\Theta(\log n)$ |
| Scalar | One number, no direction | 56 |
| Vector | Several scalars grouped together | 20, 30, 40 |
| Memory overflow | The data does not fit, so the job crashes | 40 GB needed, 16 GB available |

## Why performance is a question at all

- Start with a small experience: put some data in an Excel sheet.
- As the number of rows grows toward 5 lakh (500,000), the sheet slowly gets slower.
- Excel is a spreadsheet and is not designed to handle huge amounts of data.
- At about 1 million records no more rows can be added, and beyond that the tool does not allow it at all.
- Other techniques are then needed.

### The doubling question

- Take a generic machine learning training job. It could be a neural network for prediction, a random forest or the training of a transformer model.
- Suppose the training records double, from 1,000,000 to 2,000,000.
- **What happens to the training time?** You should be able to estimate it.
- This matters because compute becomes a bottleneck, and compute directly relates to cost.
- Example: a compute budget of 45 lakhs or 50 lakhs. The estimate tells you whether the plan fits it.
- That is where time and space complexity come in.

### Training needs more than the data

- Training increases memory because it is not just the tokens.
- It also stores intermediate results, for example the optimizer state of the Adam optimizer.
- What exactly those are comes later in the course.
- Two questions to keep in mind:
  - how much time the algorithm might approximately take;
  - how much space it might require.
- This is something already met in a data structures course; here it is covered quickly.

### The four things this part covers

1. **Time and space complexity:** approximate time and memory as the data grows.
2. **Throughput:** how much work can be done per second.
3. **Latency:** how long one task takes from request to answer.
4. **Speedup:** how much faster $N$ processors are than one.

- Throughput and latency are worked out in [Throughput, latency and queues](/docs/bits/mlso-madhusudhanan/session-2/throughput-latency); speedup in [Speedup, Amdahl and efficiency](/docs/bits/mlso-madhusudhanan/session-2/amdahl).

## A first look at throughput, latency and speedup

### Throughput: the recommender example

- Throughput is how much work can be done per second.
- Example: an Amazon-style recommender system receiving 5,000 requests per second.
- A phone is put in the cart. What can it recommend? A screen cover, a case, a screen guard, and so on. These are things people buy with the phone.
- That is the logic: buying an iPhone for 1.5 lakh gets a recommended case of about 3,000 rupees.
- Even if the same case is 500 rupees cheaper on another site, people tend to buy it at the Apple store anyway. It is a known trick: the phone is already bought, so the extra spend feels small.
- A recommender goes beyond that and tries to understand patterns.
  - Someone buying a mobile phone or another high-value item may also buy a T-shirt.
  - "Profile" here means the recommender profile, or recommender cluster, and not age or gender.
  - A female who buys an Android phone and then a T-shirt or perfume may fit a male in the same bucket too.
- The recommendation must arrive within a time budget, about 100 milliseconds per request.
- Throughput question: can the server serve 5,000 requests per second and still answer each within 500 milliseconds?

### Latency: the time to the first answer

- Ask ChatGPT a question. If it takes a long time to give even the first word, that is latency.
- The time to get the first token out is the **time to first token**.
- Rules of thumb:
  - about 100 milliseconds is wanted when searching for a keyword;
  - an LLM doing basic recall should also be fast;
  - for advanced systems the first token or the solution can take 5 seconds.
- A deployed system can have its first token after 8 seconds on purpose. A different tool may deliver it in one second.
- The reason was to optimize the hardware and cut the hardware cost, because reducing latency needs some form of horizontal scaling.

### Speedup: a first estimate

- Take a training job that needs 45 days on a single GPU. What if 8 GPUs are used?
- Will it take $45/8 \approx 5.6$ days? It will be some factor faster, and the factor is not fixed by the GPU count alone.
- Amdahl's law (next chapters) finds it, by separating the components that must run serially from those that can run in parallel.

## Time complexity

### Never benchmark on one laptop

- Time complexity is the execution time of an algorithm.
- Do not benchmark it on your own CPU by running a program and noting that it took three seconds.
- Reason: the same program on a server may take less time, so the number depends on the machine.
- The time must be measured with a neutral mechanism, and the question is what happens as the data size increases.
- A common pattern when building with vibe coding:
  - the system seems very fast on a small data set;
  - as concurrent users and the data set grow, the system suddenly becomes useless.

### Asymptotic notation

- The neutral mechanism is the **asymptotic technique**. Big O notation is the most popular one.
- Big O always gives the worst-case time. The best case and the average case are also defined.
- Deck definitions:
  - $T(n)$ is the time taken to process an input of size $n$;
  - $T(n) = O(f(n))$ means the algorithm takes at most $c \cdot f(n)$ time for large $n$ (upper bound, worst case);
  - $T(n) = \Omega(f(n))$ means at least $c \cdot f(n)$ (lower bound, best case);
  - $T(n) = \Theta(f(n))$ means the algorithm grows exactly like $f(n)$ (tight bound, average case).
- Time complexity is independent of hardware. It depends on the structure of the algorithm.
- It helps predict performance for large inputs, compares algorithms that solve the same problem and guides optimization.

### Worked example: finding a number in a list

- Take the numbers 32, 48, 96, 64, 150, 115 and do a linear search.
- Search for 32: it is in the first record, so one step. This is the lower bound, **Omega**.
- Search for a number somewhere in the middle, for example 64: this is the average case, **Theta**.
- Search for 115, the last one: this is the worst case, **Big O**.
- With $n$ numbers the best case is a constant, $\Omega(1)$. The worst case is the last number, so $O(n)$.

```python
import math

def linear_search(xs, target):
    steps = 0
    for x in xs:
        steps += 1
        if x == target:
            break
    return steps

def binary_search(xs, target):
    lo, hi, steps = 0, len(xs) - 1, 0
    while lo <= hi:
        steps += 1
        mid = (lo + hi) // 2
        if xs[mid] == target:
            break
        if xs[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return steps

xs = list(range(1, 1025))
print("n = 1024")
print("linear best / middle / worst:", linear_search(xs, 1), linear_search(xs, 512), linear_search(xs, 1024))
print("binary worst over every target:", max(binary_search(xs, t) for t in xs))
print("log2(1024) + 1 =", int(math.log2(1024)) + 1)

nums = [32, 48, 96, 64, 150, 115]
print()
print("numbers:", nums)
print("search 32 (first):", linear_search(nums, 32), "step")
print("search 64 (middle-ish):", linear_search(nums, 64), "steps")
print("search 115 (last):", linear_search(nums, 115), "steps")
```

**Reading the output.**

- In a list of 1,024 numbers a linear search takes 1 step at best, 512 in the middle and 1,024 at worst.
- A binary search needs at most 11 steps for any of the 1,024 targets, which equals $\log_2 1024 + 1$.
- On the six-number list, 32 is found in 1 step, 64 in 4 steps and 115 in 6 steps.
- A wrong implementation of binary search would show a worst case close to 1,024.

**Line by line.**

- `linear_search` counts one step per element looked at and stops when the target is found.
- `binary_search` moves `lo` and `hi` towards the middle and counts each comparison. It needs a sorted list, which is why `xs` is built in ascending order.
- `max(... for t in xs)` tries every possible target and keeps the worst result.

### Linear search

- Linear search checks each element of a list in order to find a target value.
- It starts from the first element and continues until the target is found.
- Time complexity is $O(n)$. The deck writes $T(n) = $ number of comparisons $= n$ in the worst case.

### Binary search

- Instead of searching one number at a time, a binary search can be used when the numbers are many.
- It shows $O(\log n)$. Since $\log n$ is always smaller than $n$, binary search is much faster than linear search.
- Binary search efficiently finds an element in a sorted list by repeatedly dividing the search range into halves.
- Steps:
  1. Put the data in ascending (or descending) order and index it. It could be numbers, names, anything.
  2. Split the list in the middle and compare the target with the middle element.
  3. If the target is smaller, search the left half. Otherwise search the right half.
  4. Keep splitting the chosen half.
- The derivation of $O(\log n)$ is not needed here; it is covered in a data structures course. The deck writes $T(n) = 1 + 1 + \dots + 1 = O(\log n)$, with $\log_2 n$ ones.

### Merge sort

- Merge sort uses the divide and conquer strategy and has time complexity $O(n \log n)$.
- It repeatedly divides a list into two halves until each sublist contains one element.
- It then merges the smaller sublists while arranging their elements in sorted order.
- Why this matters: sometimes the data size is very large, for example the salaries of the whole population of India, ranging from zero to 200 crores.
- Instead of comparing neighbours again and again as in bubble sort, the list is divided into halves until the pieces are tiny, and these are merged.
- The deck gives the recursive form and notes that the Master Theorem solves it: $T(n) = 2T(n/2) + O(n)$ gives $T(n) = O(n \log n)$.
- A parallel version of merge sort is studied later in this course ([Session 2 slides](/docs/bits/mlso-madhusudhanan/session-2/data-level-parallelism)).

### Bubble sort

- Bubble sort arranges elements by repeatedly comparing adjacent elements.
- If two adjacent elements are in the wrong order (ascending or descending) they are swapped.
- After each complete pass the largest remaining element moves to its correct position.
- The process is iterative. It continues until no swaps are required.
- The time complexity is $O(n^2)$.

**What $O(n^2)$ means with numbers.**

- Let 10 elements need 5 seconds to sort.
- The time grows as $n^2$. Doubling the input multiplies the time by 4.
- So 20 elements need $5 \times 4 = 20$ seconds, and 30 elements need $5 \times 9 = 45$ seconds.
- It keeps increasing, and it is non-linear.

:::note Correction
Doubling an $O(n^2)$ input multiplies the time by 4, not by 5, so 10 elements at 5 seconds become 20 elements at 20 seconds and 30 elements at 45 seconds. A figure of 25 seconds for the doubled input does not follow from the rule.
:::

- This non-linear growth is extremely challenging to live with.
- When optimizing code, look at nested for loops and try to un-nest them.
- Two nested for loops give $O(n^2)$. Three give $O(n^3)$.
- The typical story: in a proof of concept with 1,000 records the code looks fast. Then it is deployed and people say the system is slow. In production it becomes a big challenge.

### The summary table

| Algorithm | Best case | Average case | Worst case |
| --- | --- | --- | --- |
| Linear search | $\Omega(1)$ | $\Theta(n)$ | $O(n)$ |
| Binary search | $\Omega(1)$ | $\Theta(\log n)$ | $O(\log n)$ |
| Merge sort | $\Omega(n \log n)$ | $\Theta(n \log n)$ | $O(n \log n)$ |
| Bubble sort | $\Omega(n)$ | $\Theta(n^2)$ | $O(n^2)$ |

- Common growth rates from the deck:
  - $O(1)$: constant, independent of $n$.
  - $O(\log n)$: logarithmic, for example binary search.
  - $O(n)$: linear, for example linear search or the sum of an array.
  - $O(n \log n)$: log-linear, for example merge sort or the average quicksort.
  - $O(n^2)$: quadratic, for example bubble sort or insertion sort.
  - $O(2^n)$ and $O(n!)$: exponential or factorial, impractical for large $n$.
- Operation counts for a given input size, for example $n = 20$, are read from the growth curves. Merge sort takes more operations than $O(n)$, and $O(1)$ is flat.

### One million items

- Take an input of 1,000,000 items on a machine doing $10^9$ operations per second.
- Merge sort needs about $n \log_2 n \approx 2 \times 10^7$ operations, which is about 0.02 seconds.
- Bubble sort needs about $n^2 = 10^{12}$ operations, which is about 17 minutes.
- On a machine ten times faster (a 10 GHz processor instead of a 1 GHz one):
  - bubble sort drops from 17 minutes to 1.7 minutes;
  - merge sort drops to 0.002 seconds, still extremely fast.
- The overwhelming difference is why so much importance is given to data structures.

<Infographic src="/img/bits-mlso-m/s2-complexity-growth-sorting-million.png" alt='Growth curves for O(1), O(log n), O(n), O(n log n) and O(n squared), with merge sort at about 0.02 seconds against bubble sort at about 17 minutes for one million items' caption="Left: growth of operations with input size. Right: sorting one million items. A faster CPU divides 17 minutes by 10, but a better algorithm makes it 0.02 seconds." />

```python
import math

def bubble_comparisons(n):
    return n * (n - 1) // 2

def merge_sort_comparisons_bound(n):
    return n * math.log2(n)

print("bubble sort, comparisons in the worst case")
for n in [10, 20, 30, 100]:
    print(f"n={n:4d}  comparisons={bubble_comparisons(n):6d}  ratio to n=10: {bubble_comparisons(n) / bubble_comparisons(10):6.1f}")

print()
print("time if n=10 takes 5 s and time grows as n squared")
for n in [10, 20, 30]:
    print(f"n={n}: {5 * (n / 10) ** 2:.0f} s")

n = 1_000_000
rate = 1e9
ops_merge = n * math.log2(n)
ops_bubble = n * n
print()
print(f"n = {n:,}, machine at {rate:.0e} simple operations per second")
print(f"merge sort  ~ {ops_merge:.2e} ops -> {ops_merge / rate:.3f} s")
print(f"bubble sort ~ {ops_bubble:.2e} ops -> {ops_bubble / rate:.0f} s = {ops_bubble / rate / 60:.1f} min")
print(f"10x faster machine: merge {ops_merge / rate / 10:.4f} s, bubble {ops_bubble / rate / 10 / 60:.2f} min")
print(f"bubble / merge ratio on the slow machine: {ops_bubble / ops_merge:,.0f}")

print()
print("double the training records, by complexity of the cost")
for name, f in [("O(n)", lambda n: n), ("O(n log n)", lambda n: n * math.log2(n)), ("O(n^2)", lambda n: n * n)]:
    print(f"{name:11s} 1M -> 2M multiplies the time by {f(2e6) / f(1e6):.2f}")
```

**Reading the output.**

- Bubble sort comparisons for $n = 10$, 20 and 30 are 45, 190 and 435. The ratios to $n = 10$ are 1.0, 4.2 and 9.7, close to the 1, 4 and 9 of a pure $n^2$ rule.
- With the 5-second model: 5 s, 20 s and 45 s. This is the corrected arithmetic from the note above.
- For one million items: merge sort 0.020 s, bubble sort 1,000 s which is 16.7 minutes.
- A 10 times faster machine gives 0.0020 s and 1.67 minutes.
- Bubble sort does about 50,172 times as many operations as merge sort on this input.
- Doubling the records from 1M to 2M multiplies the time by 2.00 for linear cost, 2.10 for $n \log n$ and 4.00 for quadratic cost. That answers the doubling question: it depends on the complexity of the training algorithm.

**Line by line.**

- `n * (n - 1) // 2` is the worst-case number of comparisons of bubble sort.
- `n * math.log2(n)` is the operation estimate for merge sort.
- The last loop passes small functions in a list and divides the cost at $2 \times 10^6$ by the cost at $10^6$.

:::warning What was not verified
The operation counts are the textbook formulas. Real sorting code has constants, caches and library tricks, so real timings differ. These numbers show the growth, not the speed of any machine.
:::

### Where to stop deriving

- Linear search, binary search and the other complexities are given here without derivation.
- The point is to show that the results exist and can be used. How they were derived is a data structures topic.

## Space complexity

### The second question

- Time is one question. The second is memory: the space complexity.
- When data is stored, will the storage increase non-linearly?
- It must be examined especially for very large data sets.
- If memory is not sufficient while computing, there will be memory overflows.
- By the end of the course the reader should be able to reason in questions like:
  - I have limited memory. I do not mind waiting 17 minutes.
  - This operation takes two days. Should I increase my memory?
- The course becomes more demanding around the eighth to tenth session. Knowing the keywords and what can be done is enough to use them in practical applications.

### Why it matters: the 16 GB example

- Initially the work uses a small data set: 10,000 records need 0.4 GB.
- The memory limit of the GPU, CPU or TPU does not bother anyone at 16 GB.
- Now suppose the data is 10 times larger in each dimension. That needs 40 GB, and there is no such memory.
- Making $n$ ten times bigger makes memory grow 100 times when memory grows as $n^2$.
- When the data does not fit, the job does not run slowly. It crashes with an out-of-memory error.
- How to optimize this: parallelization, clustering and multiple GPUs. That is what the course teaches.
- ML systems also use batching, sparse formats and in-place algorithms.

<Infographic src="/img/bits-mlso-m/s2-space-memory-limit-bars.png" alt='Bars of memory needed at n equal to 10,000, 30,000, 50,000 and 100,000 against a 16 GB GPU memory limit; only the 100,000 bar at 40 GB is over the limit' caption="Memory needed against a 16 GB GPU. The first three sizes fit; the last one needs 40 GB and the job crashes." />

```python
def gigabytes(n, bytes_per_value=4):
    return n * n * bytes_per_value / 1e9

print("n x n matrix of 4-byte numbers")
for n in [10_000, 30_000, 50_000, 100_000]:
    g = gigabytes(n)
    print(f"n={n:7,d}  {g:6.1f} GB  fits in 16 GB: {g <= 16}")
print("10x bigger n -> memory grows by", gigabytes(100_000) / gigabytes(10_000), "x")

def space(n_elements, k_scalars, depth):
    return n_elements + k_scalars + depth

print()
print("S(n) = n + k + d")
print("n=1,000,000  k=5  d=20 :", space(1_000_000, 5, 20))
print("dominant term share of n:", round(1_000_000 / space(1_000_000, 5, 20), 6))
print("k scalars of 1 byte, k=100,000 -> bytes:", 100_000)
```

**Reading the output.**

- For an $n \times n$ matrix of 4-byte numbers: 0.4 GB at $n = 10{,}000$, 3.6 GB at 30,000, 10.0 GB at 50,000 and 40.0 GB at 100,000.
- Only the last size does not fit in 16 GB.
- Ten times larger $n$ needs 100 times the memory.
- With $n = 1{,}000{,}000$, $k = 5$ and $d = 20$ the total is 1,000,025, and $n$ is 99.9975 per cent of it.

**Line by line.**

- `n * n * bytes_per_value / 1e9` is the size of a square matrix in gigabytes.
- `space` adds the three memory sources of the formula $n + k + d$.

### Space complexity of common algorithms

- The deck defines $S(n) = S_{\text{input}} + S_{\text{auxiliary}} + S_{\text{stack}}$:
  - input space: memory to store the inputs;
  - auxiliary space: temporary space used by the algorithm;
  - function or recursion stack: memory for recursion calls.
- It helps predict memory for large data sets, prevents memory overflows in parallel systems and guides the choice of algorithm for constrained systems.

| Algorithm | Extra memory | Space |
| --- | --- | --- |
| Linear search | A few variables for the index and comparison | $O(1)$ |
| Merge sort | An auxiliary array for merging | $O(n)$ |
| Quick sort (in place) | Recursion stack of depth about $\log n$ on average | $O(\log n)$ |
| Matrix multiplication of two $n \times n$ matrices | Stores the output matrix | $O(n^2)$ |

- Matrix multiplication is mentioned because that is where a GPU is really of use.
- An image can be represented as a matrix. Data can be represented as a matrix.
- This is exactly what happens in a transformer model, and most of the time it is a matrix multiplication.
- In a convolutional neural network the kernel keeps multiplying. In a transformer many multiplications are needed.
- GPUs are simple units that can only do basic mathematics, multiplication and addition. But the number of cores is very high.
- What a core is and how it helps comes when the hardware architectures are covered.

### Scalar and vector

- A scalar has only one value and no direction. The value 56 is a scalar.
- Several scalar values taken together become a vector, for example 20, 30, 40.
- A vector has magnitude plus direction, and it has multiple dimensions.
- This matters for the memory formula. Vectors are met again in transformer models.

### Adding the three sources

- If an algorithm uses $k$ scalar variables, each takes constant space, so the total is $O(k)$.
- If it uses $n$ input elements, space grows with the input size: $O(n)$.
- If recursion has depth $d$, each call uses stack space: $O(d)$.
- All of these happen together, so they add:

$$S(n) = O(n + k + d)$$

- In words: total memory is the input, plus the scalar variables, plus the recursion stack.
- Example: with only 5 scalar variables and no recursion, those terms are dropped and the result is $O(n)$.
- If the scalars are also very many, keep them: $O(n + k)$.
- In Big O the dominant growing term is kept. If $k$ is constant and $d \le n$ then $S(n) = O(n)$, because $n$ grows fastest.
- Generally $n$ is very, very large, so $O(n)$ is the basic starting point. It does not need more care than that.
- Example: $k$ values of one byte each, with $k = 100{,}000$, need 100,000 bytes. The memory is $O(k)$ and grows linearly.

## Common mistakes

- **Timing the code on one laptop and calling that its complexity.**
  - Why it feels right: the number is real and easy to get.
  - Do instead: count operations as a function of $n$, or time at several sizes and look at the growth.
- **Judging a method by a small proof of concept.**
  - Why it feels right: 1,000 records ran fast.
  - Do instead: check the growth rate. A quadratic method costs 100 times more at 10 times the data.
- **Treating "out of memory" like "slow".**
  - Why it feels right: both are about resources.
  - Do instead: compare the memory formula to the device limit first. A job over the limit does not run at all.
- **Keeping every term in $n + k + d$ forever.**
  - Why it feels right: all three really use memory.
  - Do instead: keep the dominant term in Big O, but keep $k$ when the scalars themselves are very many.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> A bubble sort of 10 elements takes 5 seconds. Estimate the time for 20 and 30 elements.</summary>

- The cost grows as $n^2$, so doubling the input gives 4 times the time: $5 \times 4 = 20$ seconds.
- For 30 elements the factor is $3^2 = 9$, so 45 seconds.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which is faster for a sorted list, linear search or binary search, and why?</summary>

- Binary search, because $O(\log n)$ is smaller than $O(n)$.
- It halves the search range at every step, so 1,024 numbers need at most 11 steps against 1,024.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Merge sort needs about $2 \times 10^7$ operations for a million items. How long does it take at $10^9$ operations per second?</summary>

- $2 \times 10^7 / 10^9 = 0.02$ seconds.
- On a machine 10 times faster it is 0.002 seconds.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Training cost grows as $n^2$ and the records double. By how much does the time grow?</summary>

- By a factor of 4, because $(2n)^2 = 4n^2$.
- For linear cost the factor is 2, and for $n \log n$ it is about 2.1.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> An $n \times n$ matrix of 4-byte values with $n = 100{,}000$ must fit on a 16 GB GPU. Does it?</summary>

- $10^{10}$ values times 4 bytes is 40 GB, so it does not fit.
- The job would stop with an out-of-memory error instead of running slowly.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> An algorithm uses 5 scalar variables, 1,000,000 input elements and a recursion depth of 20. Give its space complexity and say why the small terms may be dropped.</summary>

- $S(n) = O(n + k + d) = O(n + 5 + 20) = O(n)$; the exact count is 1,000,025.
- The input term is 99.9975 per cent of the total, so the other terms do not change the growth.

</details>

## Go deeper

- Cormen, Leiserson, Rivest and Stein, Introduction to Algorithms, for the derivation of $O(\log n)$ and the Master Theorem. Cited in the deck, not re-opened for these notes.
- Change the machine speed in the second code block from $10^9$ to $10^{10}$ and check that only the time changes, not the ratio between merge sort and bubble sort.

## Check yourself

- I can estimate how the time changes when the records double, for linear, $n \log n$ and quadratic costs.
- I can say what Big O, Omega and Theta mean and give the three cases of linear search.
- I can explain why a faster CPU helps less than a better algorithm.
- I can tell whether a job fits in memory from its $n$, element size and the device limit.
- I can write $S(n) = O(n + k + d)$ and explain each term.

## Where to go next

- Next: [Throughput, latency and queues](/docs/bits/mlso-madhusudhanan/session-2/throughput-latency).
- Related: [Speedup, Amdahl and efficiency](/docs/bits/mlso-madhusudhanan/session-2/amdahl) for the 45-day training question.
