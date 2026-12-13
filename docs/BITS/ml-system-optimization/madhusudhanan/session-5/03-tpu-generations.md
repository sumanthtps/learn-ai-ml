---
id: bits-mlsom-s5-tpu-generations
title: "TPU Generations, Terms and Edge TPUs"
sidebar_label: "3 · TPU generations"
sidebar_position: 3
slug: /bits/mlso-madhusudhanan/session-5/tpu-generations
description: "How the TPU grew from an INT8 inference chip in 2015 to the training and inference pair of 2026: memory, bandwidth, precision, the roofline ridge point, the units used to describe accelerators, and TPUs at the edge."
tags: [bits, ml-system-optimization]
---

import Infographic from '@site/src/components/Infographic';
import MlsomRidgeLab from '@site/src/components/viz/MlsomRidgeLab';

**In one line.** Each TPU generation raised compute faster than memory bandwidth and lowered the number format to pack in bigger models, so the real race is keeping the chip fed with data.

:::tip Before you start
- MAC units and the systolic array: [Tensor Processing Units (TPU)](/docs/bits/mlso-madhusudhanan/session-5/tpu-mac-systolic).
- Bandwidth and the roofline ridge point: [GPGPUs](/docs/bits/mlso-madhusudhanan/session-3/gpgpus).
- Reading time: about 30 minutes, plus 3 minutes to run the code. After this chapter you can:
  - give the headline figures of each TPU generation and say what changed;
  - compute a chip's ridge point and say whether a workload is memory-bound on it;
  - read accelerator units (MiB, GB, TOPS, TFLOPS, BF16, TDP) without confusion.
:::

:::note Source and status
- Class of Prof. Madhusudhanan B, 6 December 2026, with the deck `MLSO_Session_4.pptx`, slides 18 to 26.
- Two code blocks were run with Python 3.9.6 (standard library only). Every number is printed by a block or taken from the slides.
- Chip figures are the slides' figures, which cite Google's papers and Google Cloud's pages (TPU 8t and 8i: announced April 2026). They were not re-checked against Google's current pages for these notes.
- FP4, FP8, BF16 and INT8 peaks are not comparable with each other. The text says which precision each number uses.
:::

## In 30 seconds

- TPU v1 (2015) did only 8-bit integer inference. Later chips added floating point, high-bandwidth memory, training, giant pods and finally a split into a training chip and an inference chip.
- Everyday example: a kitchen that keeps hiring faster cooks but has the same narrow door for deliveries. The cooks wait at the door.
- Analogy: the ridge point is "how many dishes must each delivery feed before the cooks stay busy".
- Lower precision (fewer bits per number) is the trick that lets a bigger model fit and run faster.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| HBM | High-bandwidth memory, stacked beside the chip | 32 GB at 900 GB/s in v3 |
| BF16 | 16-bit float with FP32's exponent range | Training format from v2 on |
| FP4 | 4-bit floating point | 200B parameters in 100 GB |
| TOPS / TFLOPS | Trillion (integer) operations, trillion floating-point operations per second | 92 TOPS INT8 for v1 |
| TDP | Thermal design power, the power the cooling must handle | 75 W for v1 |
| Pod | Many TPU chips joined by a fast interconnect | Up to 9,216 chips for v7 |
| Ridge point | Peak compute divided by bandwidth: operations needed per byte | About 2,706 for v1 |
| MiB versus MB | $2^{20}$ bytes versus $10^6$ bytes | 28 MiB = 29.4 MB |

## The big picture

```mermaid
flowchart LR
  A["v1 · 2015<br/>INT8 inference<br/>8 GiB DDR3"] --> B["v2, v3 · 2017-18<br/>HBM, floating point<br/>training"]
  B --> C["v4, v5 · 2021-23<br/>pods of thousands<br/>of chips"]
  C --> D["v6, v7 · 2024-25<br/>LLMs, FP8,<br/>192 GB HBM"]
  D --> E["8t and 8i · 2026<br/>separate training and<br/>inference chips, FP4"]
```

- Where to look: compute and memory grow at every step, but the format also shrinks from INT8 to FP4.

## First Generation: TPU v1

- The first TPUs had no floating-point arithmetic. They worked only on 8-bit integers (INT8).
- A 256 by 256 systolic array: $256 \times 256 = 65\,536$ MAC units.
- 28 MiB of on-chip memory.
- 4 MiB of 32-bit accumulators. Accumulators store the intermediate results, at higher precision than the 8-bit inputs.
- A 700 MHz clock, giving a peak of 92 TOPS, which looks small today.
- 75 W thermal design power; about 28 W when idle and 40 W busy.
  - Low-power processors, such as ARM designs, aim to push these numbers lower still.
- PCIe 3.0 connects it to the computer. A TPU needs a host computer: today GPGPUs and TPUs both need a CPU to control them.
- 8 GiB of DDR3 memory at 34 GB/s for the weights and data.
- It was built for inference, not training.

$$\text{Peak} = 2 \times n_{\text{MAC}} \times f = 2 \times 65\,536 \times 0.7\ \text{GHz} \approx 92\ \text{TOPS}$$

- In words: two operations per MAC, times the number of MACs, times the clock rate.
- Lesson learned: the 34 GB/s memory limited many workloads. Google estimated that GPU-class memory would have tripled the achieved performance. The chip was starved of data.

<Infographic
  src="/img/bits-mlso-m/s5-tpu-v1-datapath.png"
  alt="TPU v1 datapath: host CPU, PCIe 3.0, a 24 MiB unified buffer, the 256 by 256 MXU, 4 MiB of accumulators and the activation unit, with DDR3 8 GiB at 34 GB/s feeding a weight FIFO."
  caption="Where to look: 1. the MXU 256 by 256 in the middle. 2. the slow DDR3 at 34 GB/s feeding weights. 3. activations loop back to the unified buffer (24 + 4 = 28 MiB on chip)."
/>

## TPU v2 and TPU v3

- In 2017 TPU v2 arrived, and v3 followed closely in 2018.
- v2 added 16 GB of high-bandwidth memory (about 600 GB/s), floating point (about 45 TFLOPS per chip) and bfloat16. It was designed for training as well as inference, and several chips could connect into pods.
- v3 kept the architecture but increased compute and memory, which suits large-scale training. It doubled the memory to 32 GB at 900 GB/s and raised compute to about 123 TFLOPS, about 2.7 times v2.
- Liquid cooling removes the heat of 450 W per chip. A v3 pod reached up to 1,024 chips, with about 8 times the pod-level performance of the previous generation.
- In short: v2 added HBM and floating point for training; v3 scaled it up and needed liquid cooling.
- With 32 GB you can load a fairly large model. For inference on a single TPU, though, the key-value cache keeps growing with the conversation, so serving many users needs more.
- Between v2 and v3 the bandwidth and the power both change a lot: 280 W for v2, 450 W for v3, which needed liquid cooling.

:::note Correction
- A 26-billion-parameter model fits 32 GB only at 8-bit precision (26 GB). In BF16 it needs 52 GB. See the second code block.
:::

## TPU v4 and TPU v5

- v4 (2021) focused on connecting a large number of chips so that they work together efficiently: more than twice v3's performance at 275 TFLOPS BF16, 32 GB of HBM at 1,200 GB/s, and pods of up to 4,096 chips.
  - Higher interconnect bandwidth, with optical circuit switches that reconfigure the topology.
  - Used for large-scale training and inference, with advanced cooling for the heat.
  - The key innovation is scaling thousands of accelerators, not only a faster chip.
- v5 (2023) came in two variants:
  - v5e for cost-efficient training and inference of small and medium models: 197 TFLOPS BF16, 16 GB HBM;
  - v5p for large-scale training: 459 TFLOPS BF16, 95 GB of HBM at 2,765 GB/s, pods of 8,960 chips.
- The two variants target different cost and performance points. From v4 on, the TPU story is about scaling pods, not only faster chips.
- The compute is enormous.
- BF16 support matters: FP32 was already supported, and BF16 accuracy is almost as good as FP16 or FP32 for training. It is the go-to format for fine-tuning.

:::note Correction
- The 95 GB of HBM belongs to v5p, not v4 (v4 has 32 GB). Bfloat16 arrived with v2, not v4.
:::

## Trillium (v6) and Ironwood (v7)

- v6 (Trillium) was announced in 2024. It improves performance for LLMs, transformers and generative AI:
  - about 4.7 times the peak compute per chip of v5e (918 TFLOPS BF16), from larger matrix multiply units and a higher clock;
  - more HBM: 32 GB, double v5e, for larger models, at 1,640 GB/s;
  - an improved interconnect between chips.
- v7 (Ironwood) was announced in 2025. It is Google's first TPU built primarily for large-scale inference, designed for LLMs, generative AI and reasoning models:
  - up to 9,216 chips per pod, about 42.5 EFLOPS;
  - about 4,614 TFLOPS per chip in FP8, so compare carefully with older BF16 and INT8 figures;
  - 192 GB of HBM per chip at about 7.4 TB/s;
  - twice the performance per watt of Trillium (Google's figure).
- Ironwood marks a turn from training to serving as the dominant TPU workload.
- Peak compute went from 459 TFLOPS (v5p, BF16) to 4,614 TFLOPS (v7, FP8): about ten times, though part of that is the lower precision.
- HBM almost doubled, from 95 GB to 192 GB per chip.
- Bandwidth reached terabytes per second: from 2,765 GB/s to about 7.4 TB/s, almost three times, between 2023 and 2025.
- Ironwood is Google's first TPU built mainly for inference, with pods of up to 9,216 chips.
- Hardware becomes obsolete fast. It is the same as buying a phone or a laptop and feeling it is already obsolete: that is what Apple's processors do to you too.

## TPU 8t and TPU 8i

- Announced in April 2026: 8t for training and 8i for inference. The hardware is optimised separately for each job. Generation eight splits training and inference into two different chips.
- 8t is designed for large-scale AI training. 8i is designed for inference, reasoning and reinforcement learning, optimised for low-latency serving of large models.
- These are Google's announced specifications. Availability and realised performance depend on product configuration and deployment. The figures are FP4, so they are not directly comparable with the FP8, BF16 or INT8 figures of earlier generations.
- Compute has moved from tera to peta: 12.6 PFLOPS FP4 for 8t and 10.1 PFLOPS FP4 for 8i.
- 8t: 216 GB of HBM3e at 6,528 GB/s, up to 9,600 chips in a superpod.
- 8i: 288 GB of HBM3e at 8,601 GB/s, plus 384 MB of on-chip SRAM to hold large key-value caches.
- These are very large memories, comparable with or larger than current NVIDIA data-centre GPUs.

## TPU Generations at a Glance

| Specification | v1 | v2 | v3 | v4 | v5e | v5p | v6e | v7 | 8t / 8i |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Introduced | 2015 | 2017 | 2018 | 2021 | 2023 | 2023 | 2024 | 2025 | 2026 (announced) |
| Process node | 28 nm | 16 nm | 16 nm | 7 nm | not published | not published | not published | not published | not published |
| Die size (mm²) | 331 | under 625 | under 700 | under 400 | not published | not published | not published | not published | not published |
| On-chip memory | 28 MiB | 32 MiB | 32 MiB VMEM + 5 MiB spMEM | 128 MiB CMEM + 32 MiB VMEM + 10 MiB spMEM | not published | not published | not published | not published | 384 MB (8i) |
| Clock | 700 MHz | 700 MHz | 940 MHz | 1,050 MHz | not published | not published | not published | not published | not published |
| Memory | 8 GiB DDR3 | 16 GiB HBM | 32 GiB HBM | 32 GiB HBM | 16 GB HBM | 95 GB HBM | 32 GB HBM | 192 GB HBM | 216 / 288 GB HBM3e |
| Bandwidth | 34 GB/s | 600 GB/s | 900 GB/s | 1,200 GB/s | 819 GB/s | 2,765 GB/s | 1,640 GB/s | about 7.4 TB/s | 6.5 / 8.6 TB/s |
| Chip TDP | 75 W | 280 W | 450 W | not published | not published | not published | not published | not published | not published |
| Peak compute | 92 TOPS INT8 | 45 TFLOPS | 123 TFLOPS | 275 TFLOPS | 197 BF16 / 393 INT8 | 459 BF16 / 918 INT8 | 918 BF16 / 1,836 INT8 | 4,614 FP8 | 12,600 / 10,100 FP4 |
| Peak / TDP | 1.2 TOPS/W | 0.16 TF/W | 0.27 TF/W | not published | not published | not published | not published | 2 times v6e (Google) | not published |

- Peak compute is in TFLOPS unless stated.

### How much did ten years change?

- What once needed many TPU v1 chips can now be done by one eighth-generation chip. Figures such as "a thousand times more powerful" are illustrations, not measurements.
- Measured on the slides' peaks: v1's 92 TOPS INT8 against 8t's 12,600 TFLOPS FP4 is about 137 times, at a much lower precision.
- There was a strategic decision to split training and inference into separate chips.
- Bandwidth grew about 250 times (34 GB/s to 8,601 GB/s).
- Precision fell from INT8 to FP4. Why does FP4 matter? It lets a larger model fit into memory. A 200-billion-parameter model in FP4 needs only 100 GB.

:::warning Not verified
- Who fabricates TPUs was discussed in class but not confirmed for these notes. The general point stands: chip companies design the chips and use specialised fabrication plants. India does not yet have large leading-edge fabs, and even a fab at about 20 nm would be a big step; chip design, however, is done in India, and some Taiwanese firms make small quantities for designers.
:::

## TPU Scaling Trends

<Infographic
  src="/img/bits-mlso/s4-tpu-memory-bandwidth-per-chip.png"
  alt="Log-scale bars of memory bandwidth per TPU chip, from 34 GB/s for v1 to 8,601 GB/s for 8i."
  caption="Where to look: 1. v1 at 34 GB/s. 2. the jump with HBM in v2. 3. 7,370 to 8,601 GB/s for v7 and 8i."
/>

- From INT8 to BF16, then FP8, and now FP4.
- Bandwidth went from 34 to 8,601 GB/s.
- Compute keeps growing, as Moore's law would suggest, but the challenge is not compute. It is bandwidth.

### The ridge point

$$I^{*} = \frac{F_{\text{peak}}}{B}$$

- In words: the ridge point is peak compute divided by memory bandwidth, the number of operations a program must do per byte it reads to keep the chip busy.

### Worked example, step by step

1. v1: $92 \times 10^{12} / (34 \times 10^{9}) \approx 2706$ operations per byte. Almost nothing reaches that, so v1 was usually memory-bound.
2. v4: $275 \times 10^{12} / (1200 \times 10^{9}) \approx 229$. HBM brought the ridge down sharply.
3. v7: $4614 \times 10^{12} / (7400 \times 10^{9}) \approx 624$ (the slide rounds it to 630).
4. 8i: $10\,100 \times 10^{12} / (8601 \times 10^{9}) \approx 1174$. FP8 and FP4 compute pushed it back up.

## TPU Terms and Units

| Term | Full form | Meaning |
| --- | --- | --- |
| MiB | Mebibyte | Binary unit: $2^{20}$ = 1,048,576 bytes |
| GB | Gigabyte | Decimal unit: $10^9$ bytes |
| VMEM | Vector memory | On-chip memory for vector data |
| spMEM | Scratchpad memory | Small, software-managed on-chip memory |
| CMEM | Common memory | Shared on-chip memory |
| DDR3 | Double data rate 3 | External DRAM; DDR5 is current |
| HBM | High-bandwidth memory | Stacked memory with very high bandwidth |
| GB/s | Gigabytes per second | Memory bandwidth |
| TOPS | Tera operations per second | Usually integer operations |
| TFLOPS | Tera floating-point operations per second | Floating-point work; the usual measure today |
| BF16 | Brain floating point 16 | 16-bit float with FP32's exponent range |
| INT8 / FP8 / FP4 | 8-bit integer / 8-bit float / 4-bit float | Low-precision formats |
| TDP | Thermal design power | Power the cooling system is designed for |

- "MiB" is not a typo for "MB": one MiB is 1,048,576 bytes, about 4.9% more than one MB.
- DDR3 was used in early designs; DDR5 is current. Older DDR4 can be switched on only when needed, which saves energy in low-power inference boards.
- TOPS usually counts integer operations; TFLOPS counts floating-point ones. Today accelerators are usually rated in TFLOPS.
- TDP is the number to watch: it tells you how much heat the cooling must remove.
- Compare TPU figures only at the same precision and unit.

## TPUs at the Edge

- Edge devices are becoming popular, ARM processors among them.
- Edge TPUs are available too, but you may have to write the code from the ground up.
- Inference can run in data centres or at the edge.
- Edge TPU (2018): a small, low-power ASIC for edge AI inference, about 4 TOPS at about 2 W.
  - 8-bit (INT8) computation, inference-focused: the forward pass.
  - The runtime is TensorFlow Lite, and quantisation is required: models must be 8-bit.
  - Forms: USB, M.2, PCIe and system-on-module.
  - In practice boards like this run at about 2.7 W.
- Pixel Neural Core (2019): an Edge TPU-class accelerator in the Google Pixel 4. It accelerates neural networks on the phone with low latency for responsive features and low-power on-device computation. It is camera-focused (computational photography), and the camera data stays on the phone.
- Google Tensor (2021): a custom system-on-chip (SoC), where everything is built into one chip: CPU, GPU and AI accelerator. First used in the Pixel 6 series.
  - It brings a TPU-class AI accelerator for on-device inference, with low-latency AI features and better power efficiency, because less work is sent to the cloud.
- The same matrix-engine idea runs from 9,000-chip pods down to a 2 W edge accelerator.

<Infographic
  src="/img/bits-mlso-m/s5-tpu-where-inference-runs.png"
  alt="Three boxes from left to right: data centre TPU pods up to 9,216 chips, an Edge TPU at about 2 W, and a phone with the Pixel Neural Core or Tensor."
  caption="Where to look: 1. the data centre on the left. 2. the edge device in the middle. 3. the phone on the right: moving right trades compute for latency, power and privacy."
/>

## Code you can run

The first block lays the generations side by side and computes each ridge point and the growth factors quoted above.

```python
gens = [
    ("v1", 2015, 92, "INT8", 34, 8),
    ("v2", 2017, 45, "BF16", 600, 16),
    ("v3", 2018, 123, "BF16", 900, 32),
    ("v4", 2021, 275, "BF16", 1200, 32),
    ("v5p", 2023, 459, "BF16", 2765, 95),
    ("v6e", 2024, 918, "BF16", 1640, 32),
    ("v7", 2025, 4614, "FP8", 7400, 192),
    ("8t", 2026, 12600, "FP4", 6528, 216),
    ("8i", 2026, 10100, "FP4", 8601, 288),
]
print(f"{'gen':>4} {'year':>5} {'peak T':>7} {'prec':>5} {'GB/s':>6} {'HBM GB':>7} {'ridge ops/B':>11}")
for name, year, peak, prec, bw, mem in gens:
    ridge = peak * 1e12 / (bw * 1e9)
    print(f"{name:>4} {year:>5} {peak:>7} {prec:>5} {bw:>6} {mem:>7} {ridge:>11.0f}")
print(f"bandwidth v1 -> 8i: {8601 / 34:.0f}x")
print(f"bandwidth v5p -> v7: {7400 / 2765:.2f}x   peak v5p BF16 -> v7 FP8: {4614 / 459:.1f}x")
print(f"peak v2 -> v3: {123 / 45:.2f}x")
print(f"peak v1 INT8 -> 8t FP4: {12600 / 92:.0f}x")
```

Output:

```text
 gen  year  peak T  prec   GB/s  HBM GB ridge ops/B
  v1  2015      92  INT8     34       8        2706
  v2  2017      45  BF16    600      16          75
  v3  2018     123  BF16    900      32         137
  v4  2021     275  BF16   1200      32         229
 v5p  2023     459  BF16   2765      95         166
 v6e  2024     918  BF16   1640      32         560
  v7  2025    4614   FP8   7400     192         624
  8t  2026   12600   FP4   6528     216        1930
  8i  2026   10100   FP4   8601     288        1174
bandwidth v1 -> 8i: 253x
bandwidth v5p -> v7: 2.68x   peak v5p BF16 -> v7 FP8: 10.1x
peak v2 -> v3: 2.73x
peak v1 INT8 -> 8t FP4: 137x
```

**Reading the output.**

- v1's ridge of 2,706 operations per byte means almost every real workload left it waiting for DDR3.
- HBM in v2 dropped the ridge to 75; FP8 and FP4 pushed it back up to 624 (v7), 1,930 (8t) and 1,174 (8i).
- The surprise: the training chip 8t has a higher ridge (1,930) than the inference chip 8i (1,174). Inference reads weights and caches for every token, so the inference chip gets more bandwidth per unit of compute.
- Bandwidth grew 253 times; peak compute grew 137 times between the v1 and 8t figures, at a quarter of the bits.

**Line by line.**

- `peak * 1e12 / (bw * 1e9)` converts tera operations and gigabytes to plain units before dividing.
- Each tuple keeps the precision so the table cannot hide a format change.

The second block shows what precision does to memory, and the difference between MiB and MB.

```python
bits = {"FP32": 32, "BF16": 16, "INT8": 8, "FP8": 8, "FP4": 4}
for params in [26e9, 200e9]:
    row = ", ".join(f"{k} {params * b / 8 / 1e9:.0f} GB" for k, b in bits.items())
    print(f"{params/1e9:.0f}B parameters: {row}")
for hbm in [16, 32, 95, 192, 288]:
    print(f"{hbm:>3} GB HBM holds at most {hbm * 8 / 16:.0f}B parameters in BF16, {hbm * 8 / 4:.0f}B in FP4 (weights only)")
print(f"1 MiB = {2**20:,} bytes, 1 MB = {10**6:,} bytes, ratio {2**20 / 10**6:.4f}")
print(f"28 MiB = {28 * 2**20 / 1e6:.1f} MB")
```

Output:

```text
26B parameters: FP32 104 GB, BF16 52 GB, INT8 26 GB, FP8 26 GB, FP4 13 GB
200B parameters: FP32 800 GB, BF16 400 GB, INT8 200 GB, FP8 200 GB, FP4 100 GB
 16 GB HBM holds at most 8B parameters in BF16, 32B in FP4 (weights only)
 32 GB HBM holds at most 16B parameters in BF16, 64B in FP4 (weights only)
 95 GB HBM holds at most 48B parameters in BF16, 190B in FP4 (weights only)
192 GB HBM holds at most 96B parameters in BF16, 384B in FP4 (weights only)
288 GB HBM holds at most 144B parameters in BF16, 576B in FP4 (weights only)
1 MiB = 1,048,576 bytes, 1 MB = 1,000,000 bytes, ratio 1.0486
28 MiB = 29.4 MB
```

**Reading the output.**

- 200 billion parameters in FP4 is 100 GB, as stated above; in BF16 it would be 400 GB.
- 32 GB of HBM holds at most 16 billion BF16 parameters, so a 26-billion model needs 8-bit or lower on v3.
- An 8i chip (288 GB) holds up to 576 billion FP4 parameters before any cache, which is why FP4 matters for serving.
- If a line says 26 GB for 26B in BF16, the bits were divided by 16 instead of 8.

**Line by line.**

- `params * b / 8 / 1e9` is parameters times bits, to bytes, to gigabytes.
- `hbm * 8 / 16` inverts it: gigabytes to billions of 16-bit parameters.

## Lab: the ridge point of each generation

<MlsomRidgeLab />

**What each control does.**

- Play, Step, Reset and the intensity slider: sweep the operations per byte from 1 to 10,000 (log scale).
- generation: pick a TPU; the roofline and its ridge point change.

**Try it yourself.**

1. Keep v1 and set the intensity to 100. You get 3.4 T ops/s, about 4% of the 92 TOPS peak: memory-bound by far.
2. Switch to v4 at the same intensity. You get 120 T ops/s, 44% of its 275 TFLOPS: HBM moved the ridge from 2,706 to 229.
3. Switch to 8i and slide until the dot reaches the flat roof. It needs about 1,174 operations per byte; below that, the FP4 compute waits for memory.

## Common mistakes

- Mistake: comparing peak numbers across precisions.
  - Why it feels right: they are all "operations per second".
  - Instead: an FP4 PFLOPS is not an INT8 TOPS. Compare like with like.
- Mistake: mixing MiB and MB.
  - Why it feels right: the names look the same.
  - Instead: MiB is $2^{20}$ bytes, MB is $10^6$; the gap is almost 5%.
- Mistake: judging a chip by peak compute alone.
  - Why it feels right: the headline number is compute.
  - Instead: divide by bandwidth. Below the ridge point the chip is waiting for data.
- Mistake: assuming a model fits because its weights fit.
  - Why it feels right: weights are the big file you download.
  - Instead: the key-value cache grows with users and context; leave room for it.

## Practice questions

:::note Added for this site
- There was no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> What were TPU v1's array size, MAC count and clock?</summary>

- 256 by 256, 65,536 MACs, 700 MHz, giving about 92 TOPS INT8.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What does the "t" and the "i" stand for in TPU 8t and 8i?</summary>

- Training and inference: one chip optimised for each.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A chip has 400 TFLOPS and 2,000 GB/s. What is its ridge point?</summary>

- $400 \times 10^{12} / (2000 \times 10^9) = 200$ operations per byte.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> How many GB do 70 billion parameters take in BF16 and in FP4?</summary>

- BF16: $70 \times 16 / 8 = 140$ GB. FP4: $70 \times 4 / 8 = 35$ GB.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A kernel does 50 operations per byte on v4. What fraction of peak can it reach?</summary>

- Attainable: $50 \times 1200 \times 10^9 = 60 \times 10^{12}$, 60 TFLOPS.
- That is $60/275 = 22\%$ of peak.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Why does an inference chip get more bandwidth per unit of compute than a training chip?</summary>

- Generating each token reads all the weights and the key-value cache, with few operations per byte read.
- Training processes large batches, so each weight read serves many samples and the intensity is higher.
- So the inference chip needs a lower ridge point: more bytes per operation.

</details>

## Go deeper

- Jouppi et al. (2017, 2020, 2021, 2023) and Google Cloud's TPU documentation, cited on the slides; not re-opened for these notes.
- The same deck taught by another lecturer: [Tensor processing units](/docs/bits/ml-system-optimization/session-4/tpu).

## Check yourself

- I can describe what each TPU generation added.
- I can compute a ridge point and say whether a workload is memory-bound.
- I can convert parameters and precision into gigabytes.
- I can read MiB, GB, TOPS, TFLOPS, BF16, FP4 and TDP correctly.

## Where to go next

- Next: [Emerging CPU Cores, Energy and AI Cores](/docs/bits/mlso-madhusudhanan/session-5/emerging-cores-memory).
- Related: [Caches and memory bandwidth](/docs/bits/mlso-madhusudhanan/session-3/caches-memory-bandwidth).
