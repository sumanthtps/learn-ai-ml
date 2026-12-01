---
id: bits-mlso-course-map
title: "ML System Optimization: course map"
sidebar_label: "0 · Course map"
sidebar_position: 0
slug: /bits/ml-system-optimization/course-map
description: "How the ML System Optimization notes map to class meetings: performance metrics, parallelisation paradigms, modern hardware, clusters and TPUs, and parallel kNN."
tags: [bits, ml-system-optimization]
---

**In one line.** This course teaches how to measure, parallelise and place machine-learning work on CPUs, GPUs, clusters and TPUs so it runs fast and wastes little.

:::tip Before you start
- Reading time: about 5 minutes.
- After this page you can:
  - say what each session covers;
  - pick the session to read for a given question.
:::

## Taught by

- Prof. S P Chokkalingam, ML System Optimization (S1-26_AIMLCZG516).
- Sessions 1 to 4 below follow his class recordings of 25 Oct, 1 Nov, 15 Nov and 22 Nov 2026.

## Another set of notes for the same course

- Prof. Madhusudhanan B teaches the same course. His notes are in [his course map](/docs/bits/mlso-madhusudhanan/course-map).

## How these notes map to class meetings

- Each site session follows one class recording, in spoken order.
- The slide deck for that class supplies the formulas and figures.

| Site session | Class meeting | What it covers |
| --- | --- | --- |
| [Session 1](/docs/bits/ml-system-optimization/session-1/before-you-start) | 25 Oct 2026 | Time and space complexity, throughput and latency, speedup, Amdahl's law, efficiency |
| [Session 2](/docs/bits/ml-system-optimization/session-2/before-you-start) | 1 Nov 2026 | Overhead model and the best processor count, data-level, task-level and algorithm-specific parallelism |
| [Session 3](/docs/bits/ml-system-optimization/session-3/before-you-start) | 15 Nov 2026 | Multi-core CPUs, caches, threads, pipelines, SIMD and MIMD, GPUs, clusters, resource management |
| [Session 4](/docs/bits/ml-system-optimization/session-4/before-you-start) | 22 Nov 2026 | Distributed memory, alpha-beta model, strong and weak scaling, TPUs, emerging cores, parallel kNN |

## How the sessions connect

- Session 1 gives the measuring tools: complexity, speedup and efficiency.
- Session 2 uses them to split work across processors.
- Session 3 explains the hardware those processors live in.
- Session 4 scales to clusters and TPUs, then starts distributed ML with kNN.
- The next class continues with parallel trees and forests. Its pages are added when that recording is available.

## Animated labs

- Amdahl overhead and the best GPU count (session 2).
- Scheduling five trials on three GPUs (session 2).
- Parallel merge sort on two processors (session 2).
- A five-stage pipeline cycle by cycle (session 3).
- Strong scaling on more nodes (session 4).
- A systolic array computing a matrix-vector product (session 4).
