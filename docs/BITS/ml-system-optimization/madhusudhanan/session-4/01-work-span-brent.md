---
id: bits-mlsom-s4-work-span-brent
title: "Parallel Trees: Work, Span and Brent's Theorem"
sidebar_label: "1 · Work, span and Brent"
sidebar_position: 1
slug: /bits/mlso-madhusudhanan/session-4/work-span-brent
description: "Why decision trees need parallel and distributed computing, how an invoice audit shows the difference between total work and the longest chain of dependent steps, and what Brent's theorem says about the time on P processors."
tags: [bits, ml-system-optimization]
---

**In one line.** Adding processors divides the total work, but it cannot shorten the longest chain of dependent steps, and Brent's theorem turns those two numbers into a time on $P$ processors.

:::note Source and status
- Class of Prof. Madhusudhanan B, 29 November 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Deck file `29-11-2026.pptx` (Praveenkumar Gopagoni). It holds kNN, k-means, decision tree, random forest, SVM, gradient descent, SGD and CNN slides. The work, span and Brent material of this chapter is not in that file, so the chapter follows the recording and adds computed numbers.
- The two code blocks were run with Python 3.12.4 and numpy 2.5.5. Every number in the prose is printed by a block or stated in the recording.
- The recording has no quiz. The practice questions are written for the site.
- Not verified: Brent's original 1974 paper was not re-opened.
:::

:::note Correction
- The recording states Brent's relation with "less than or equal to" and calls it a lower bound, then calls the ideal-scheduling result the upper bound. Both bounds exist. The correct pair is $\max(W/P,\ S) \le T_P \le W/P + S$: the left side cannot be beaten by any schedule, and the right side is reached by a greedy scheduler that ignores network and memory costs.
:::

:::tip Before you start
- Reading time: about 25 minutes, plus 3 minutes to run the code.
- You should know speedup and Amdahl's law; see [Speedup, Amdahl's law and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency).
- After this chapter you can:
  - split a job into total work $W$ and span $S$ and read off the average parallelism $W/S$;
  - state Brent's bounds and apply them for a given $P$;
  - say whether a job is limited by work or by span.
:::

## In 30 seconds

- A company checks one million invoices against 100 rules. That is a hundred million small checks per round.
- Give the checks to 1000 people and each does a thousandth of them. The total work is the same, only shared.
- But after each round a manager must decide what happens next. Round 2 cannot start before round 1 ends.
- Analogy: building a house. More workers speed up painting, but the concrete still needs to set before the walls go up.
- The longest unavoidable chain is the span. No number of workers goes below it.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Work $W$ | Total number of unit operations | $10^8$ checks per round |
| Span $S$ | Longest chain of dependent operations | 20 rounds, one after another |
| Critical path | The chain that sets the elapsed time | Same as the span |
| $P$ | Number of processors | 1000 |
| $T_P$ | Elapsed time on $P$ processors | 2 million steps |
| Average parallelism | $W/S$, the most processors that can stay busy | $2.5 \times 10^7$ |
| Ideal scheduling | Scheduling that ignores network and memory cost | Brent's upper bound |
| Tabular data | Rows and columns, such as invoices | Amount, GST number |

## Why trees, and what this class covers

- Decision trees are widely used for structured or tabular data (a table of rows and columns).
- Their best property: the output can be interpreted. A tree is explainable.
- Their biggest disadvantage: a single tree struggles to find non-linear relationships.
  - Feature scaling may be needed, or several decision trees can be used together.
- This session accelerates these algorithms with parallel and distributed computing, two separate ideas.
  - Parallel: many cores or GPUs inside one machine.
  - Distributed: many machines, each with its own memory, joined by a network.
- Topics, in order:
  - parallel tree building;
  - scheduling and hardware;
  - random forest at scale;
  - the advantage of boosting over regular forest methods.
- The wider plan of the session: fast trees first, then deep neural networks and convolutional neural networks, and a brief look at k-means clustering.

:::note Added for this site
- This session's five main chapters end at the random forest bootstrap. Boosting, neural networks, convolutional networks and k-means are covered only by the slides, in [the final chapter of this session](/docs/bits/mlso-madhusudhanan/session-4/slides-kmeans-svm-gd-cnn).
:::

## A practical example: auditing one million invoices

- Situation: an organisation produces about 1 million invoices.
- About 100 criteria must be checked on each invoice.
- Auditing and validation are classic uses of AI in an organisation.

### One criterion, step by step

- Take the criterion "is the GST number valid?". The workflow has to be followed in order.

```mermaid
flowchart LR
  A["Is a GST number<br/>present? (OCR)"] --> B["Is it readable?"]
  B --> C["Does it follow the basic rules?<br/>(for example the right length)"]
  C --> D["Is it genuine?<br/>(API call to the MCA portal)"]
```

- Step 1: check that a GST number exists. This needs an OCR component (reading text from the scanned image).
- Step 2: if it exists, check that it is readable.
- Step 3: if it is readable, check that it follows the basic rules, for example the expected number of digits.
- Step 4: if it follows the rules, check that it is real. This needs an API that connects to the MCA portal to confirm the number is genuine.
- This is one criterion. There can be 100 of them.
- This is a classic example for an agentic system (a system of programs that take decisions step by step).
- The work can be distributed. Humans can share it, and so can machines.

### Counting the work

- One round of checking: 1 million invoices is $10^6$.
- 100 criteria is $10^2$.
- Checks per round: $10^6 \times 10^2 = 10^8$.
- Assume 20 rounds must go through, so the total is $20 \times 10^8 = 2$ billion operations.
- One processor can do all 2 billion operations, but that does not help.
- With 1000 processors, each performs 2 million operations.
- The same analogy holds for 1000 people. In the analogy each person needs about 3 minutes per unit of checking.
- **Key idea:** adding processors divides the work. It does not eliminate the work.

### Counting the span

- After each round a manager must decide what happens next.
- So the next round depends on the previous decision.
- The longest chain of dependent operations is the span $S$. Span is the longest chain.
- Idea: I have the work and I am splitting it. The part that takes the longest is the span.
- The span is also the critical path.
- With 20 rounds of checking, there are 20 successive decision stages.
- Each stage includes span computation and aggregation (combining results).
- The same pattern applies to fraud detection with a tree:
  - workers evaluate statistics for, say, 1 million transactions using 100 features;
  - they combine the statistics, select a split, route the records and repeat.

## Worked example, step by step

1. Checks per round: $10^6 \times 100 = 10^8$.
2. Total work $W$ for 20 rounds: $20 \times 10^8 = 2 \times 10^9$.
3. Work per worker with $P = 1000$: $2 \times 10^9 / 1000 = 2 \times 10^6$.
4. Span $S$: the 20 rounds are a chain. Take 4 dependent checks per round (the GST workflow above), so $S = 20 \times 4 = 80$ steps.
5. Average parallelism $W/S = 2 \times 10^9 / 80 = 2.5 \times 10^7$.

- **In words:** there is enough independent work to keep 25 million workers busy, but the job still needs at least 80 steps in sequence.

:::note Added for this site
- The figure of 4 dependent checks per round is chosen from the four-step GST workflow. The recording gives only "20 successive decision stages". With one step per stage the span is 20 and the average parallelism is $10^8$.
:::

```python
invoices = 10**6
criteria = 100
rounds = 20
per_round = invoices * criteria
work = per_round * rounds
print("checks per round:", per_round, "= 10^%d" % 8)
print("checks in 20 rounds W:", work)
workers = 1000
print("per worker with 1000 workers:", work // workers)
chain = 4
span = rounds * chain
print("span S (4 dependent checks per round, 20 rounds):", span)
print("average parallelism W/S:", work / span)
```

**Reading the output**

- $10^8$ checks per round, $2 \times 10^9$ for 20 rounds: the two numbers from the recording.
- Each of 1000 workers gets 2 000 000 operations.
- $S = 80$ and $W/S = 25\,000\,000$: the span is tiny next to the work.
- Failure case: if you forget that rounds are dependent and set $S = 1$, you would claim $2 \times 10^9$ workers help. They do not.

**Line by line**

- `chain = 4` is the number of dependent checks inside one round. Change it to see how the span grows.
- `work // workers` uses integer division because every operation is whole.

## Brent's theorem

- Question: suppose an algorithm contains a billion operations. Can a billion processors make it a billion times faster?
- Answer: yes, only if every operation is independent.
- Brent's theorem relates three things: total work, the critical path and the available processors.
- Symbols:
  - $W$: total work, in unit-time operations.
  - $S$: span, the longest dependent chain.
  - $P$: number of processors.
  - $T_P$: elapsed time on $P$ processors.

$$\max\!\left(\frac{W}{P},\ S\right) \;\le\; T_P \;\le\; \frac{W}{P} + S$$

- In words: the time is at least the shared work or the span, whichever is larger, and a good scheduler needs no more than the shared work plus the span.
- The lower side reflects both the resources available and the dependencies.
- The upper side is the ideal scheduling result. Ideal scheduling does not include network and memory overheads.
- Average parallelism is $W/S$.
- Reading $P$ against $W/S$:
  - $P < W/S$: speedup is almost linear (each added processor still has work).
  - $P \gg W/S$ (very large next to $W/S$): the job is span bound. More processors change nothing.
- When there are, say, 50 levels in a tree, the critical path increasingly dominates the time.
- The engineering challenge: convert theoretical parallelism into measured speedup.
  - Balanced load and communication matter.
  - Network bandwidth is the bottleneck in many cases.

```python
work = 2 * 10**9
span = 80
print("W/S = %.3g" % (work / span))
print("%-12s %-14s %-14s %-12s %-s" % ("P", "lower bound", "W/P + S", "speedup", "P / (W/S)"))
for p in [1, 1000, 10**6, 2.5 * 10**7, 10**8, 10**9]:
    lower = max(work / p, span)
    upper = work / p + span
    print("%-12.4g %-14.6g %-14.6g %-12.4g %-.4g" % (p, lower, upper, work / upper, p / (work / span)))
print("billion operations, billion workers: speedup bound =", 10**9 / (1 + 80))
```

**Reading the output**

- $W/S = 2.5 \times 10^7$ for the audit.
- At $P = 1000$ the upper bound is $2\,000\,080$ steps and the speedup is 1000: linear.
- At $P = 10^6$ the speedup is $9.615 \times 10^5$, a little below $P$ because the span adds 80 steps.
- At $P = 2.5 \times 10^7 = W/S$ the speedup is $1.25 \times 10^7$, exactly half of $P$.
- At $P = 10^8$ and $10^9$ the speedup creeps from $2 \times 10^7$ to $2.439 \times 10^7$, never reaching $W/S$ (the ratio $2.5 \times 10^7$): more workers are wasted.
- A billion operations on a billion workers with span 80 gives a bound of only $1.23 \times 10^7$, not $10^9$.

**Line by line**

- `lower = max(work / p, span)` is the left side of Brent's relation.
- `p / (work / span)` shows how far $P$ is above or below the average parallelism.

## Common mistakes

- Mistake: assuming a billion processors give a billion-fold speedup.
  - Why it feels right: the work is a billion independent-looking operations.
  - Do instead: find the span first. Speedup cannot exceed $W/S$.
- Mistake: treating Brent's relation as one number.
  - Why it feels right: the textbook formula is one line.
  - Do instead: remember it is a pair of bounds, a floor no schedule beats and a ceiling a good scheduler reaches.
- Mistake: forgetting that ideal scheduling hides communication.
  - Why it feels right: the formula has no network term.
  - Do instead: treat Brent as the best case and subtract real communication time later in the session.

## Practice questions

:::note Added for this site
- The recording had no quiz. These questions are written for the site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> A job has $W = 10^6$ unit operations and span $S = 100$. What is the average parallelism?</summary>

- $W/S = 10^6 / 100 = 10^4$.
- Up to about 10 000 processors can stay busy.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why does adding processors not remove the work?</summary>

- The processors share the same total work $W$.
- Each does $W/P$. The sum of all their work is still $W$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> With $W = 2 \times 10^9$, $S = 80$ and $P = 1000$, give both Brent bounds.</summary>

- Lower: $\max(2 \times 10^6,\ 80) = 2\,000\,000$.
- Upper: $2 \times 10^6 + 80 = 2\,000\,080$.
- The two differ by only 0.004 percent, so the speedup is almost exactly 1000.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> For the same job, at what $P$ does the span cost as much as the shared work?</summary>

- Set $W/P = S$, so $P = W/S = 2.5 \times 10^7$.
- At that $P$ the upper bound is $S + S = 160$ and the speedup is half of $P$.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> A tree-training job has span 400 and work $10^9$. A cluster has $10^8$ processors. Is buying more worth it?</summary>

- $W/S = 2.5 \times 10^6$, far below $10^8$.
- The job is span bound. Extra processors cannot lower the time below 400 steps.
- Reduce the span instead, for example by shortening the dependent chain.

</details>

## Go deeper

- Brent's original paper (1974) is the source of the theorem; it was not re-opened for these notes.
- Related chapter in the other set: [Speedup, Amdahl's law and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency).

## Check yourself

- I can split a job into work and span.
- I can state both of Brent's bounds and compute them.
- I can say when more processors stop helping.

## Where to go next

- Next: [Training one tree: split search and growth order](/docs/bits/mlso-madhusudhanan/session-4/split-search-and-growth).
- Related: [Speedup, Amdahl's law and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency) for the serial-fraction view of the same limit.
