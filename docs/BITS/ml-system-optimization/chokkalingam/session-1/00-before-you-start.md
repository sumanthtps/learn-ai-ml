---
id: bits-mlso-s1-prereqs
title: "Before You Start: What Session 1 Assumes"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/ml-system-optimization/session-1/before-you-start
description: "The small set of ideas needed for Session 1 of ML System Optimization: loops and counting steps, halving and logarithms, fractions and percentages, and ratios, each with a hand example."
tags: [bits, ml-system-optimization]
---

**In one line.** Session 1 needs only four school-level tools: counting loop steps, halving, fractions and ratios.

:::note Source and status
- Class of Prof. S P Chokkalingam.
- Prepared for class meeting 1 (25 October 2026) and deck 1. This page is an addition for this site: the deck lists no prerequisites.
- The one code block was run with Python 3.12.4. Every printed number below came from that run.
- Where a prerequisite is taught in a chapter of this session, the link says so. Otherwise it is marked as general background.
:::

:::tip Before you start
- Reading time: about 10 minutes, plus 2 minutes to run the code.
- After this page you can:
  - Count the steps of a loop and a loop inside a loop.
  - Say how many times a number can be halved before it reaches 1.
  - Turn a ratio such as $2.5/4$ into a percentage.
  - Tell a rate (per second) from a duration (seconds).
:::

## In 30 seconds

- Everyday example: counting how many cups of tea you make if each of 4 guests wants 4 refills. That is a loop inside a loop.
- Analogy: halving a phone book. You open the middle, discard half and repeat. You find a name in a few steps.
- A rate has "per second" in it. A duration is "seconds".
- A fraction of a job that can be shared sets how much a team can speed it up.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Step | One basic operation, such as one comparison | Check one name |
| Loop | A block that repeats | Visit every item of a list |
| Logarithm, $\log_2 n$ | How many times you halve $n$ to reach 1 | $\log_2 16=4$ |
| Fraction | Part of a whole | $0.8$ means 80 percent |
| Ratio | One number divided by another | $100/30=3.33$ |
| Rate | Amount per unit time | 4 tasks per second |

## Prerequisites in plain words

### 1. Counting steps in loops

- **Idea:** time depends on how many basic steps run.
- **Worked example:**
  1. A list has 4 items.
  2. One loop over it takes 4 steps.
  3. A loop inside a loop takes $4\times4=16$ steps.
- **In words:** a loop is $n$ steps, and a loop inside a loop is $n\times n$.
- Taught in: [Time and space complexity](/docs/bits/ml-system-optimization/session-1/complexity).
- **Failure case:** work outside any loop (a few assignments) does not grow with $n$, so it does not change the growth rate.

### 2. Halving and logarithms

- **Idea:** $\log_2 n$ counts the halvings from $n$ down to 1.
- **Worked example:**
  1. Start at 16.
  2. Halve: 8, 4, 2, 1. That is 4 halvings.
  3. So $\log_2 16=4$.
- **In words:** doubling $n$ adds just one halving.
- Taught in: [Time and space complexity](/docs/bits/ml-system-optimization/session-1/complexity).
- **Failure case:** a binary search of 16 items can need 5 looks, not 4, because the last look checks the single item left.

### 3. Fractions and percentages

- **Idea:** a fraction like 0.8 is 80 percent of a whole.
- **Worked example:**
  1. A job has a parallel share of 0.8 and a sequential share of $1-0.8=0.2$.
  2. Share the parallel part among 4 workers: $0.8/4=0.2$.
  3. The two shares now total $0.2+0.2=0.4$ of the original time.
- **In words:** only the shareable part gets divided.
- Taught in: [Speedup, Amdahl's Law and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency).
- **Failure case:** do not divide the whole job by $N$. Only the parallel share is divided.

### 4. Ratios and rates

- **Idea:** a ratio compares two numbers, and a rate is a ratio with time in the bottom.
- **Worked example:**
  1. A job takes 100 s alone and 30 s with four workers.
  2. The ratio is $100/30=3.33$, "3.33 times faster".
  3. A system finishing 100 tasks in 25 s has a rate of $100/25=4$ tasks per second.
- **In words:** a ratio has no unit, a rate carries its unit.
- Taught in: [Throughput, latency and Little's Law](/docs/bits/ml-system-optimization/session-1/throughput-and-latency).
- **Failure case:** a speedup of 3.33 is not "3.33 seconds". It has no unit.

### 5. Reading a table of cases

- **Idea:** an algorithm can take different amounts of work on different inputs, so we talk about best, average and worst cases.
- General background. The first chapter gives the table.

## Code you can run

The next block reproduces the hand examples above, so you can check each number.

```python
import math

n = 16
halvings = 0
size = n
while size > 1:
    size //= 2
    halvings += 1
print("halve 16 until 1:", halvings, "times; log2(16) =", math.log2(16))

array = [7, 3, 9, 4]
steps = 0
for value in array:
    steps += 1
print("one loop over", len(array), "items:", steps, "steps")

steps = 0
for a in array:
    for b in array:
        steps += 1
print("loop inside loop:", steps, "steps =", len(array) ** 2)

print("0.8 / 4 =", 0.8 / 4, "; 1 / 0.4 =", 1 / 0.4, "; 2.5 / 4 as percent =", 2.5 / 4 * 100)
print("100 s down to 30 s is", round(100 / 30, 2), "times faster")
```

Output:

```text
halve 16 until 1: 4 times; log2(16) = 4.0
one loop over 4 items: 4 steps
loop inside loop: 16 steps = 16
0.8 / 4 = 0.2 ; 1 / 0.4 = 2.5 ; 2.5 / 4 as percent = 62.5
100 s down to 30 s is 3.33 times faster
```

**Reading the output**

- Halving 16 takes 4 steps, equal to $\log_2 16$.
- One loop over 4 items is 4 steps. A loop inside a loop is 16.
- $0.8/4=0.2$ and $1/0.4=2.5$ are the two steps of the first speedup example in the third chapter.
- $2.5/4$ as a percentage is 62.5, the efficiency in the same chapter.
- A wrong value here, such as 8 steps for the nested loop, would mean the inner loop was not inside the outer one.

**Line by line**

- `size //= 2` is integer halving, which drops any remainder.
- The nested loop does not use `a` or `b`. It only counts how many times the inner body runs.

## Common mistakes

1. Treating $\log n$ as a number you can ignore.
   - Why it feels right: it grows very slowly.
   - Do instead: keep it, because slow growth is the whole reason binary search is fast.
2. Dividing a whole job by the number of workers.
   - Why it feels right: "four people, four times faster".
   - Do instead: divide only the shareable part.
3. Mixing a rate and a duration.
   - Why it feels right: both involve seconds.
   - Do instead: write the unit next to every number.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> How many steps does a loop inside a loop take over 10 items?</summary>

- $10\times10=100$ steps.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> How many times can 32 be halved before it reaches 1?</summary>

- 5 times: 16, 8, 4, 2, 1. So $\log_2 32=5$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A job has a parallel share of 0.5. Four workers share it. What fraction of the original time remains?</summary>

- Sequential share $1-0.5=0.5$. Parallel share $0.5/4=0.125$.
- Total $0.5+0.125=0.625$ of the original time.

</details>

## Go deeper

- These are school-level topics. Any introductory algebra and programming text covers them.

## Check yourself

- I can count steps in a loop and in a nested loop.
- I can compute $\log_2$ of a power of two by halving.
- I can turn a ratio into a percentage.
- I can say whether a number is a rate or a duration.

## Where to go next

- First chapter: [Time and space complexity](/docs/bits/ml-system-optimization/session-1/complexity).
- Related: [Speedup, Amdahl's Law and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency).
