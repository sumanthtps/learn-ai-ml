---
id: bits-mlsom-course-map
title: "ML System Optimization (Prof. Madhusudhanan B): course map"
sidebar_label: "0 · Course map"
sidebar_position: 0
slug: /bits/mlso-madhusudhanan/course-map
description: "How the ML System Optimization notes from the classes of Prof. Madhusudhanan B map to the seven recordings: introduction and metrics, paradigms, hardware, parallel trees, clusters, TPUs and parallel kNN, parallel SVM and SGD, and parallel k-means."
tags: [bits, ml-system-optimization]
---

**In one line.** These notes follow the seven class recordings of Prof. Madhusudhanan B for ML System Optimization (S1-26_AIMLCZG516), one site session per recording.

:::tip Before you start
- Reading time: about 4 minutes.
- After this page you can:
  - say what each session covers;
  - choose between this set and the notes of Prof. S P Chokkalingam.
:::

## Taught by

- Prof. Madhusudhanan B, ML System Optimization (S1-26_AIMLCZG516).
- The slide decks are by Praveenkumar Gopagoni.
- Sessions are numbered transcript by transcript, in date order. The lecturer's own count differs: the 29 Nov class is his fifth session.

## Sessions

| Site session | Class meeting | What it covers |
| --- | --- | --- |
| [Session 1](/docs/bits/mlso-madhusudhanan/session-1/before-you-start) | 25 Oct 2026 | Course introduction (the recording covers only the introduction; metrics from the slides) |
| [Session 2](/docs/bits/mlso-madhusudhanan/session-2/before-you-start) | 1 Nov 2026 | Complexity, throughput and latency, Amdahl, then paradigms, overhead and data-level parallelism |
| [Session 3](/docs/bits/mlso-madhusudhanan/session-3/before-you-start) | 22 Nov 2026 | Multi-core CPUs, caches, threads, pipelines, SIMD and MIMD, GPUs, clusters, resource management |
| [Session 4](/docs/bits/mlso-madhusudhanan/session-4/before-you-start) | 29 Nov 2026 | Parallel trees and forests: work and span, histograms, balancing, GPU contention, random forests |
| [Session 5](/docs/bits/mlso-madhusudhanan/session-5/before-you-start) | 6 Dec 2026 | The postponed fourth deck: communication cost, strong and weak scaling, TPUs and systolic arrays, TPU generations, heterogeneous chips, memory and buses, parallel kNN |
| [Session 6](/docs/bits/mlso-madhusudhanan/session-6/before-you-start) | 12 Dec 2026 | Parallel SVM and gradient descent: the dual and kernel trick, the kernel-matrix memory wall and tiles, SMO caching, cascades and random features, gradient descent and the learning rate, data-parallel gradients, all-reduce, mini-batch and synchronous SGD |
| [Session 7](/docs/bits/mlso-madhusudhanan/session-7/before-you-start) | 13 Dec 2026 | The kernel trick by example, asynchronous SGD and staleness, the critical batch size, then parallel k-means: objective, Lloyd, k-means++, Elkan, mini-batch, Hartigan-Wong, shared memory |

## How these notes work

- Each session follows one recording in spoken order, as bullets.
- Slides the class did not reach are added at the end of a chapter and labelled "From the slides, not yet covered in class".
- The recordings had no quiz. Every practice question is written for this site and marked as added.
- Labs animate the main ideas: Amdahl's ceiling, memory fit, caches, pipelines, scheduling, split scans, histogram collisions, message size, strong scaling, the systolic array, TPU ridge points, sharded kNN, the kernel memory wall, learning rates, ring against parameter server, staleness, the critical batch size and k-means with Elkan pruning.

## Numericals and model papers

- [Exam pattern and likelihood](/docs/bits/mlso-madhusudhanan/numericals/exam-guide): marks and an estimated chance for each numerical topic, from the 2025-26 Semester 2 papers.
- [Past-paper numericals](/docs/bits/mlso-madhusudhanan/numericals/past-papers), then topic pages for Sessions 1 to 6 and Webinar 2, each solved step by step, and the [Session 7 class numericals](/docs/bits/mlso-madhusudhanan/numericals/session-7-class) (kernel trick, asynchronous SGD, critical batch, parallel K-Means).
- [Model paper 1 (mid-semester)](/docs/bits/mlso-madhusudhanan/numericals/model-paper-1) and [model paper 2 (comprehensive)](/docs/bits/mlso-madhusudhanan/numericals/model-paper-2), with marking schemes.

## Another set of notes for the same course

- The same course, taught by Prof. S P Chokkalingam, has its own notes: [course map](/docs/bits/ml-system-optimization/course-map).
- The two sets cover the same course plan with different examples and order, so each page links to the matching page of the other set where one exists.

## Where to go next

- Start with [Session 1](/docs/bits/mlso-madhusudhanan/session-1/before-you-start).
