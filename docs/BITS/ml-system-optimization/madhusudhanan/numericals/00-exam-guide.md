---
id: bits-mlsom-num-exam-guide
title: "Numericals: exam pattern, marks and how likely each topic is"
sidebar_label: "0 · Exam pattern and likelihood"
sidebar_position: 0
slug: /bits/mlso-madhusudhanan/numericals/exam-guide
description: "How the ML System Optimization (AIMLCZG516) papers of 2025-26 Semester 2 were built, how many marks each numerical topic carried, and an estimated chance that each topic appears in the next mid-semester and comprehensive tests."
tags: [bits, ml-system-optimization, exam]
---

**In one line.** About half the marks in the recent papers were numericals, and they came from a small set of formulas that you can drill.

:::tip Before you start

- Know speedup and Amdahl's law ([Speedup, Amdahl and efficiency](/docs/bits/mlso-madhusudhanan/session-1/speedup-amdahl-efficiency)).
- Know throughput, latency and Little's law ([Complexity, throughput and latency](/docs/bits/mlso-madhusudhanan/session-1/complexity-throughput-latency)).
- Reading time: about 15 minutes. After this page you can:
  - say which numerical topics are worth the most marks;
  - plan revision around the topics most likely to appear;
  - lay out a numerical answer the way the papers expect.

:::

:::note Source and status
- Past papers read: `2025-2026_SEM_2_AIML_ZG516_ML_SYSTEM_OPTIMIZATION_EC2_REGULAR_NS_15-03-2026_AN.doc` (mid-semester, 15 March 2026) and `..._EC3_REGULAR_NS_24-05-2026_AN.doc` (comprehensive, 24 May 2026). These are the only papers of this course in the last two years that were available.
- The mid-semester paper header says "Second Semester 2024-2025" while its date is 15 March 2026 and its file name says 2025-26 Semester 2. The date and file name are taken as correct.
- Also read: Session 1 to 6 decks, Webinar 1 (concurrency and Dask) and Webinar 2 (distributed K-Means on Spark: deck PDF, handout, notebook).
- Web search on 11 December 2026 found no other AIMLCZG516 papers online.
- Every percentage below is an estimate built from two papers and the decks. It is not a statistic. Read the "Basis" column before trusting a number.
:::

## In 30 seconds

- The mid-semester test (EC-2) had 5 questions for 30 marks in 2 hours. The comprehensive test (EC-3) had 6 questions for 40 marks in 2.5 hours. Both were closed book.
- Numericals carried 17 of 30 marks in EC-2 and 20 of 40 in EC-3. The rest was "explain", "compare" and "write pseudocode".
- Think of the paper as a menu with a few fixed dishes: Little's law, Amdahl, reduction steps, the α–β message cost, ring all-reduce and SSP staleness. Each one comes back with new numbers.
- Each numerical sub-part was worth 1 to 2 marks. A full numerical question was worth 4 to 8 marks.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| EC-1, EC-2, EC-3 | Evaluation components: quizzes or assignments, mid-semester test, comprehensive test | EC-2 on 15 March 2026 |
| Weightage | Share of the final grade a component carries | Both papers printed 30% |
| Closed book | No notes allowed; formulas must be remembered | Both 2025-26 papers |
| Numerical | A question answered by computing a number | "Compute $T_{seq}$ in seconds" |
| Likelihood | Our estimate of the chance a topic appears | 70% means "more likely than not, not certain" |

## What the two papers looked like

| Paper | Date | Duration | Marks | Questions | Numerical marks |
| --- | --- | --- | --- | --- | --- |
| EC-2 mid-semester | 15 March 2026, 1 PM | 2 hours | 30 (6 + 6 + 6 + 7 + 5) | 5 | 17 (57%) |
| EC-3 comprehensive | 24 May 2026 | 2.5 hours | 40 (10 + 4 + 6 + 8 + 6 + 6) | 6 | 20 (50%) |

- Both papers printed "Weightage: 30%" and "Closed Book".
- The WILP education policy gives an indicative split of EC-1 30%, EC-2 30% and EC-3 40%, and says the split may vary by course. Older WILP pages and hall tickets describe some cycles as open book and online proctored. Check the announcement for your own semester on the eLearn portal.
- Each question opened with a short scenario (a fraud model, a 1-billion-parameter model on 64 workers, a ResNet-50 on 16 GPUs) and then asked lettered sub-parts.

### Question by question

| Paper and question | Topic | Marks | Numerical? |
| --- | --- | --- | --- |
| EC-2 Q1 | SIMD vs MIMD, GPGPU branch divergence and bandwidth | 6 | No |
| EC-2 Q2 | Throughput, Little's law, 70% utilisation, scaling plan | 6 | Yes |
| EC-2 Q3 | Distributed top-k: cost, items sent, bytes, merge | 6 | Yes |
| EC-2 Q4 | Pseudocode for training m bootstrap models in parallel | 7 | No (design) |
| EC-2 Q5 | Operation counts, reduction steps, message cost $t_s + m t_w$ | 5 | Yes |
| EC-3 Q1 | Parameter server: sync vs async SGD, bottleneck, straggler, ring vs PS | 10 | Part (c), 2 marks |
| EC-3 Q2 | Stale synchronous parallel: staleness and bounds | 4 | Yes |
| EC-3 Q3 | K-Means on MapReduce: time, speedup, Amdahl | 6 | Yes |
| EC-3 Q4 | Ring all-reduce, throughput, PS comparison | 8 | Yes |
| EC-3 Q5 | Barrier pseudocode, gradient averaging, async rewrite | 6 | No |
| EC-3 Q6 | D-SGD update rule, C-SGD vs D-SGD, FlexReduce | 6 | No |

:::warning Topics beyond the decks you have
- EC-3 asked about stale synchronous parallel (SSP), decentralised SGD (D-SGD) and FlexReduce. None of these is in the Session 1 to 6 decks. They belong to later sessions.
- This bank solves the SSP and ring all-reduce numericals from the paper and adds practice problems for them. D-SGD and FlexReduce are theory and are not covered here.
:::

## Marks and likelihood by topic

How to read the table:

- **Seen in** lists where the topic appeared in the two 2025-26 papers.
- **Marks if asked** is the range the papers used for that kind of question.
- **Mid-sem %** and **Compre %** are our estimates of the chance that at least one numerical sub-part on the topic appears.
- The estimate starts from the papers. A topic seen in the one mid-semester paper starts high for the mid-semester, not at 100%, because one paper is one draw.
- It is then moved up when the decks give a full "Given / Find" worked problem on the topic, and down when the topic sits after the mid-semester point or has no deck numerical.

| # | Topic | Seen in | Marks if asked | Mid-sem % | Compre % | Basis |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Operation counts, growth rates | EC-2 Q5a (2) | 2 | 60 | 20 | 1 of 1 mid-sem; short warm-up part |
| 2 | Throughput, latency, Little's law, utilisation | EC-2 Q2 (6) | 4 to 6 | 70 | 25 | 1 of 1 mid-sem as a full question |
| 3 | Speedup, Amdahl, efficiency, Gustafson | EC-3 Q3c (2) | 2 to 4 | 75 | 60 | Inside a compre question; core of Sessions 1 to 3 |
| 4 | Overhead model and best processor count | not seen | 3 to 5 | 35 | 15 | Deck worked example only |
| 5 | Reduction trees, data-level speedup | EC-2 Q5b (2) | 2 to 3 | 60 | 25 | 1 of 1 mid-sem |
| 6 | Load balance, LPT and round-robin schedules | not seen | 3 to 5 | 45 | 30 | Full worked problems in Sessions 2 and 5 decks |
| 7 | Work, span, Brent, merge sort, Strassen | not seen | 2 to 4 | 35 | 20 | Deck examples only |
| 8 | CPU and GPU hardware numbers (cache, pipeline, SIMD, GPU, roofline) | EC-2 Q1 (theory) | 2 to 4 | 50 | 20 | Hardware asked as theory; numericals plausible |
| 9 | α–β message cost, strong and weak scaling | EC-2 Q5b (1) | 1 to 4 | 55 | 35 | Message cost seen; scaling has deck examples |
| 10 | TPU peak, ridge point, energy | not seen | 2 to 3 | 25 | 15 | Mostly descriptive deck |
| 11 | Parallel kNN and distributed top-k | EC-2 Q3 (6) | 4 to 6 | 60 | 30 | 1 of 1 mid-sem as a full question |
| 12 | Parallel trees and random forests | EC-2 Q4 (design, 7) | 4 to 8 | 50 | 40 | Session 5 deck has five Given/Find problems |
| 13 | Kernel SVM at scale | not seen | 3 to 6 | 30 | 40 | Session 6 deck has a Given/Find problem |
| 14 | GD, SGD, batch size, PS vs ring cost | EC-3 Q4d, Q5 | 4 to 8 | 35 | 80 | Session 6 deck has a 64-GPU Given/Find problem |
| 15 | Ring all-reduce, sync vs async, SSP | EC-3 Q1, Q2, Q4 (22) | 4 to 10 | 10 | 85 | 3 of 6 compre questions |
| 16 | Distributed K-Means | EC-3 Q3 (6), Webinar 2 | 4 to 6 | 15 | 65 | 1 of 1 compre; a full webinar |
| 17 | Session 7 class problems: kernel trick, async SGD, critical batch, parallel K-Means | Class of 13 Dec; see [Session 7 numericals](/docs/bits/mlso-madhusudhanan/numericals/session-7-class) | 4 to 8 | not estimated | not estimated | The lecturer named the kernel example as an exam question; no past paper covers it |

:::note What the percentages are not
- Two papers cannot give a reliable frequency. A topic with 70% here could be absent from your paper.
- The mid-semester cut-off for your semester is unknown. If your mid-semester covers Session 6 (SVM and gradient descent), raise topics 13 and 14 for the mid-semester.
- Use the table to order revision, not to skip topics.
:::

## The idea in plain words

- A numerical in this course is a formula, a few given numbers and a sentence of interpretation.
- The interpretation sentence earns a mark of its own in most sub-parts: "the speedup is 19, not 400, because 5% is serial".
- Units decide most errors: MB vs MiB, GB/s vs Gb/s, ms vs µs, FLOPs vs FLOP/s.

### Worked example, step by step

The pattern that earns full marks, shown on EC-3 Q3(c) (2 marks):

1. State the formula: $S = \dfrac{1}{(1-P) + P/N}$.
2. Put the numbers in: $P = 0.95$, $N = 400$, so $S = 1/(0.05 + 0.002375)$.
3. Compute: $S = 1/0.052375 = 19.09$.
4. Limit: $N \to \infty$ gives $S = 1/0.05 = 20$.
5. One sentence: "400 processors give only 19× because the 5% serial part caps speedup at 20×."

- In words: formula, substitution, number with units, one-line meaning.

## How to write a numerical answer

- Write assumptions first, as the paper instructions ask ("Assumptions made if any, should be stated clearly at the beginning of your answer").
- Name the formula before using it.
- Keep units in every line, and convert once at the start (all bytes, all seconds).
- Round only at the end, to 2 or 3 significant figures.
- End with the meaning: which part dominates, what to change.

## Code you can run

This script recomputes the marks shares in the tables above from the question marks, so the percentages of numerical marks are reproducible.

```python
import numpy as np

ec2 = {"Q1": (6, 0), "Q2": (6, 6), "Q3": (6, 6), "Q4": (7, 0), "Q5": (5, 5)}
ec3 = {"Q1": (10, 2), "Q2": (4, 4), "Q3": (6, 6), "Q4": (8, 8), "Q5": (6, 0), "Q6": (6, 0)}

for name, paper in (("EC-2", ec2), ("EC-3", ec3)):
    marks = np.array([m for m, _ in paper.values()])
    num = np.array([n for _, n in paper.values()])
    print(name, "total", marks.sum(), "numerical", num.sum(), "share", round(num.sum() / marks.sum() * 100, 1))
```

**Reading the output.**

- `EC-2 total 30 numerical 17 share 56.7` and `EC-3 total 40 numerical 20 share 50.0`.
- A total other than 30 or 40 would mean a mark was copied wrongly from the papers.

**Line by line.**

- Each tuple is (question marks, numerical marks inside it).
- EC-3 Q1 counts 2 numerical marks, for the straggler part (c).

## Common mistakes

- Quoting the formula without units. It feels complete, but the papers mark the number with its unit. Carry units on every line.
- Mixing decimal and binary units. 8 KB as 8 000 or 8 192 bytes changes the third digit. State which one you use.
- Skipping the interpretation. The number feels like the answer, but a "comment on" or "justify" in the question needs a sentence.

## Practice questions

:::note Added for this site
- These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Which three topics carried the most numerical marks across the two papers?</summary>

- Distributed training communication (ring all-reduce and PS, 8 marks in EC-3 Q4, plus SSP 4 marks).
- Throughput and Little's law (6 marks, EC-2 Q2) and distributed top-k (6 marks, EC-2 Q3).
- K-Means with Amdahl (6 marks, EC-3 Q3).

</details>

<details>
<summary><strong>Q2 (Medium).</strong> Why is "70%" for Little's law in the mid-semester not "100%", when it appeared in the only mid-semester paper?</summary>

- One paper is a single sample. Setters rotate topics between papers.
- The estimate keeps it high because it was a full 6-mark question and it is a core Session 1 formula.

</details>

## Go deeper

- BITS Pilani WILP, "Education Policy", opened 11 December 2026: bits-pilani-wilp.ac.in/resource/education-policy.php.
- The two past papers listed in the source note.

## Check yourself

- I can name the marks and duration of both test formats.
- I can pick the five topics to drill first.
- I can lay out a numerical answer with assumptions, formula, numbers, units and meaning.

## Where to go next

- Next: [Past-paper numericals, solved](/docs/bits/mlso-madhusudhanan/numericals/past-papers).
- Related: [Model paper 1 (mid-semester)](/docs/bits/mlso-madhusudhanan/numericals/model-paper-1).
