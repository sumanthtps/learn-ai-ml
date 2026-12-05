---
id: bits-llm-web1-prereqs
title: "Before you start: what Webinar 1 assumes you know"
sidebar_label: "Webinar 1 · Before you start"
sidebar_position: 1
slug: /bits/llm-for-gen-ai/webinar/web1/before-you-start
description: "The prerequisites for the first lab webinar, each in plain words with a hand example, a map of the whole lab, and a memory calculation for the 15 Gi volume."
tags: [bits, llm, webinar]
---

**In one line.** Webinar 1 is a lab walk-through, so you need a terminal, a little Python and the first idea of tokens and next-token training.

:::note Source and status
- This page prepares the reader for the whole of Webinar 1 of Large Language Models for Generative AI (S1-26_AIMLCZG536), held on 18 November 2026.
- The webinar was a live lab walk-through. It had no slide deck and no quiz.
- The calculation block was run with Python 3.12.4 on a laptop CPU. The lab platform was not used.
- The lab set-up screens were not captured, so the maps below follow the spoken order of the walk-through.
- The prerequisites and the practice calculation are added for this site.
:::

:::tip Before you start
- Reading time: about 20 minutes.
- After this page you can:
  - say which chapter of the webinar needs which background;
  - read the map of the whole lab;
  - compute how many checkpoints a 15 Gi volume holds.
:::

## In 30 seconds

- Everyday example: you borrow a workshop for two hours. You book it, rent a locker, collect a tool kit and then do the jobs.
- Analogy: the lab is a rented workshop. Your volume is the locker, and the notebooks are the jobs on the bench.
- You do not need to know Kubernetes or Docker. You need to type commands and read what they print.
- You do need the idea that a model reads numbers, not words, and that it is trained to guess the next one.

## The map of the whole webinar

- The webinar has four parts. They run in this order.
- Each part is one chapter of this set.

```mermaid
flowchart LR
    A["Chapter 1<br/>book a slot, make a volume,<br/>launch the server"] --> B["Chapter 2<br/>three files, venv, token"]
    B --> C["Chapter 3<br/>notebooks 0, 1, 2"]
    C --> D["Chapter 4<br/>notebooks 3, 4, 5"]
```

- The picture shows the order of the chapters.
- Chapters 1 and 2 are set-up. Chapters 3 and 4 run the notebooks.

## What you should already know

### 1. A Linux terminal

- You can type `cd`, `ls`, `pwd` and `df -h` and read the result.
- Worked example:
  1. `pwd` prints the folder you are in.
  2. `cd data` moves you into the folder `data`.
  3. `ls -la` lists its files, including hidden ones.
- In words: a terminal is a text way of doing what the file browser does.
- Where it is taught: General background. No chapter of the course teaches it.
- Used in: [Lab set-up, part 1](/docs/bits/llm-for-gen-ai/webinar/web1/lab-portal) and [part 2](/docs/bits/llm-for-gen-ai/webinar/web1/environment-labkit).

### 2. Python notebooks and virtual environments

- A notebook runs code in cells, and a kernel is the Python that runs them.
- A virtual environment is a private folder of Python packages.
- Worked example: two projects need different versions of one library. Each gets its own virtual environment, so they do not clash.
- Where it is taught: General background.
- Used in: [Lab set-up, part 2](/docs/bits/llm-for-gen-ai/webinar/web1/environment-labkit).

### 3. Containers and the idea of a platform

- A Docker image is a ready-made bundle of software. You start from it and install nothing from scratch.
- Kubernetes decides which machine runs your container and gives it a GPU.
- Kubeflow is a web page that sits on Kubernetes and lets you create volumes and notebook servers.
- Where it is taught: General background. Chapter 1 explains the three in plain words.
- Used in: [Lab set-up, part 1](/docs/bits/llm-for-gen-ai/webinar/web1/lab-portal).

### 4. Tokens and tokenisers

- A tokeniser cuts text into pieces and maps each piece to a number.
- Worked example: "I'm a short sentence" becomes 5 tokens with the SmolLM2 tokeniser: 57, 5248, 253, 1890 and 6330.
- In words: the model never sees letters, only these numbers.
- Where it is taught: [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization).
- Used in: [First model load, tokenisers and data preparation](/docs/bits/llm-for-gen-ai/webinar/web1/tokenizers-data) and [Packing and pre-training](/docs/bits/llm-for-gen-ai/webinar/web1/packing-model-pretraining).

### 5. Pre-training data and its cleaning

- Pre-training data is raw text with no labels. Cleaning removes short, repeated, duplicate and non-English documents.
- Worked example: a 30-character heading is dropped by a filter that keeps only documents of 50 or more characters.
- Where it is taught: [The pre-training data pipeline](/docs/bits/llm-for-gen-ai/session-2/pre-training-data).
- Used in: [First model load, tokenisers and data preparation](/docs/bits/llm-for-gen-ai/webinar/web1/tokenizers-data).

### 6. Next-token prediction and the loss

- A language model gives a probability to every token. Training raises the probability of the real next token.
- Worked example: if the real next token got probability 0.5, the loss is $-\ln 0.5 = 0.693$.
- In words: the loss is small when the model was confident and right.
- Where it is taught: [Pre-training objectives](/docs/bits/llm-for-gen-ai/session-2/pre-training-objectives) and [The language-model head](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length).
- Used in: [Packing and pre-training](/docs/bits/llm-for-gen-ai/webinar/web1/packing-model-pretraining).

### 7. Pre-training against fine-tuning

- Pre-training learns language from raw text. Fine-tuning teaches a behaviour from labelled pairs.
- Where it is taught: [Fine-tuning types](/docs/bits/llm-for-gen-ai/session-3/fine-tuning-types) and [Domain adaptation](/docs/bits/llm-for-gen-ai/session-2/domain-adaptation).
- Used in: the last part of [Packing and pre-training](/docs/bits/llm-for-gen-ai/webinar/web1/packing-model-pretraining).

### 8. A Hugging Face account

- You need a free account and one access token with read permission.
- Where it is taught: General background. [Lab set-up, part 2](/docs/bits/llm-for-gen-ai/webinar/web1/environment-labkit) walks through it.

```mermaid
flowchart TD
    T["Terminal basics"] --> C1["Chapter 1 and 2"]
    P["Python and venv"] --> C2["Chapter 2"]
    K["Tokens"] --> C3["Chapter 3 and 4"]
    D["Pre-training data"] --> C3
    L["Next-token loss"] --> C4["Chapter 4"]
    F["Pre-training and<br/>fine-tuning"] --> C4
    H["Hugging Face token"] --> C2
```

- The picture shows which background feeds which chapter.

## Run a first calculation: how much fits in 15 Gi

- The volume holds your environment, your model files and your checkpoints. It has a size limit of 15 Gi.
- Gi is the binary gibibyte, $2^{30}$ bytes. A gigabyte (GB) is $10^9$ bytes.
- The numbers you need:
  1. A float32 weight takes 4 bytes. A bfloat16 weight takes 2 bytes.
  2. A training checkpoint holds the weights plus the optimiser state, which is two more numbers per weight. So it is about 3 times the weights.
- The block prints the size of the volume and how many checkpoints of three models fit.

```python
GiB = 2**30
GB = 10**9
volume = 15 * GiB
print("15 Gi in bytes:", f"{volume:,}", " in GB: %.2f" % (volume / GB))

models = {"tiny demo (3.2M)": 3_219_776, "demo config (209M)": 208_920_000, "SmolLM2-360M": 361_821_120}
bytes_per = {"float32": 4, "bfloat16": 2}
print(f"{'model':<20}{'dtype':<10}{'weights MiB':>12}{'checkpoint MiB':>16}{'checkpoints in 15 Gi':>22}")
for name, n in models.items():
    for dtype, b in bytes_per.items():
        weights = n * b
        checkpoint = 3 * weights
        fits = int(volume // checkpoint)
        print(f"{name:<20}{dtype:<10}{weights / 2**20:>12.1f}{checkpoint / 2**20:>16.1f}{fits:>22}")
```

**Reading the output.**

```text
15 Gi in bytes: 16,106,127,360  in GB: 16.11
model               dtype      weights MiB  checkpoint MiB  checkpoints in 15 Gi
tiny demo (3.2M)    float32           12.3            36.8                   416
tiny demo (3.2M)    bfloat16           6.1            18.4                   833
demo config (209M)  float32          797.0          2390.9                     6
demo config (209M)  bfloat16         398.5          1195.4                    12
SmolLM2-360M        float32         1380.2          4140.7                     3
SmolLM2-360M        bfloat16         690.1          2070.4                     7
```

- 15 Gi is 16,106,127,360 bytes, about 16.11 GB. The two units differ by about 7%.
- The SmolLM2-360M weights in bfloat16 are 690.1 MiB, the size seen in the lab's file listing.
- A bfloat16 checkpoint of that model is about 2,070 MiB, so seven fit in the volume before anything else is stored. The environment, the cache and the data use space too.
- The "three times" rule was measured on a small float32 run: the optimiser file was exactly twice the weights file. It was not measured for bfloat16.

**Line by line.**

- `2**30` is the Gi. `10**9` is the GB.
- `3 * weights` is the weights plus two optimiser numbers per weight.
- `volume // checkpoint` is whole checkpoints that fit, with the rounding down.

## The files that move through the lab

- Six notebooks run in order. Each leaves a file for the next.

```mermaid
flowchart LR
    N0["Notebook 0<br/>token check"] --> N1["Notebook 1<br/>compare tokenisers"]
    N1 --> N2["Notebook 2<br/>clean text"]
    N2 --> F1["preprocessed_dataset.parquet"]
    F1 --> N3["Notebook 3<br/>pack"]
    N3 --> F2["packaged_pretrain_dataset.parquet"]
    N4["Notebook 4<br/>prepare model"] --> F3["model folder"]
    F2 --> N5["Notebook 5<br/>train 30 steps"]
    F3 --> N5
```

- The picture shows the order and the files passed between notebooks.
- Notebook 4 does not need notebook 3. Notebook 5 needs both.

## Common mistakes

- **Mistake:** skipping the check that the server mounts the volume.
  - **Why it feels right:** the notebook opens and works.
  - **Do instead:** run `df -h` and look for the 15 Gi volume before you build anything.
- **Mistake:** storing work in the notebook server's own folder.
  - **Why it feels right:** it is where the file browser opens.
  - **Do instead:** work inside the data volume folder, because the server's own storage is lost when it stops.
- **Mistake:** pasting the Hugging Face token into a notebook.
  - **Why it feels right:** it is the quickest way to make a cell run.
  - **Do instead:** store it as an environment variable in the terminal.

## Practice questions

:::note Added for this site
- The webinar had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Why is the notebook server's own storage a poor place for your work?</summary>

- It disappears when the server stops, crashes or is deleted.
- The persistent volume survives. Work there is still present at the next start.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is 15 Gi in bytes?</summary>

- $15 \times 2^{30} = 16{,}106{,}127{,}360$ bytes.
- That is about 16.11 GB, because Gi is binary and GB is decimal.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A model has 200 million parameters stored in bfloat16. How big are the weights in MiB?</summary>

- 2 bytes each gives 400,000,000 bytes.
- Divide by $2^{20}$: about 381.5 MiB.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Which two chapters need the idea of the next-token loss, and why?</summary>

- Chapter 4 needs it, because the training loop reports the cross-entropy loss.
- Chapter 3 touches tokens only. It does not train.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Your volume has 15 Gi. The environment and cache use 6 Gi. How many bfloat16 SmolLM2-360M checkpoints fit in the rest?</summary>

- The rest is 9 Gi, which is 9,216 MiB.
- One checkpoint is about 2,070.4 MiB by the three-times rule.
- $\lfloor 9216 / 2070.4 \rfloor = 4$ checkpoints.

</details>

## Go deeper

- The SmolLM2-360M model card, read on 1 December 2026 (licence Apache-2.0).
- The class chapters linked above.

## Check yourself

- I can name what each of the four chapters covers.
- I can say which background each chapter needs.
- I can convert Gi to bytes and bytes to MiB.
- I can say why the volume, not the server, holds my work.

## Where to go next

- Next: [Lab set-up, part 1: booking a slot, the storage volume, the GPU and the notebook server](/docs/bits/llm-for-gen-ai/webinar/web1/lab-portal).
- Related class chapter: [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization).
- Back to the [webinars overview](/docs/bits/llm-for-gen-ai/webinar/overview).
