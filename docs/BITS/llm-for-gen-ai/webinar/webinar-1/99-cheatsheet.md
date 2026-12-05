---
id: bits-llm-web1-cheatsheet
title: "Webinar 1 cheatsheet: the lab set-up and the first notebooks"
sidebar_label: "Webinar 1 · Cheatsheet"
sidebar_position: 99
slug: /bits/llm-for-gen-ai/webinar/web1/cheatsheet
description: "One page of settings, commands, file names and numbers from the first lab webinar, plus 28 quick questions and answers that cover every step."
tags: [bits, llm, webinar]
---

**In one line.** Book a slot, make a 15 Gi volume, launch one RTX 6000 server, build the venv, add your token, then run notebooks 0 to 5 in order.

:::note Source and status
- This sheet covers the whole of Webinar 1 of Large Language Models for Generative AI (S1-26_AIMLCZG536), held on 18 November 2026.
- Every value is taken from the four chapters of this set, which follow the recording and the lab files.
- The webinar had no quiz. The questions here are added for this site.
- Nothing here was run on the lab platform. The numbers for notebooks 3 to 5 were reproduced on a laptop CPU, as the chapters say.
- Settings that the recording gave unclearly are marked in the questions.
:::

:::tip Before you start
- Use this page after you have read the chapters, or while you follow the lab.
- Reading time: about 15 minutes.
- After this page you can:
  - recall every setting you type in the lab;
  - recall the order of the notebooks and what each writes;
  - answer the common questions without scrolling.
:::

## The lab in one picture

```mermaid
flowchart TD
    A["Book a slot<br/>10 sessions in total"] --> B["Start session<br/>Kubeflow home"]
    B --> C["Volume data<br/>15 Gi, NFS client,<br/>read-write once"]
    C --> D["Notebook server<br/>JupyterLab, custom image,<br/>1 NVIDIA GPU, RTX 6000"]
    D --> E["Upload 3 files<br/>setup_env.sh, check_env.py, labkit.py"]
    E --> F["bash setup_env.sh<br/>kernel Python (LLM venv)"]
    F --> G["HF token in ~/.bashrc"]
    G --> H["Notebooks 0 to 5"]
    H --> I["Stop the server"]
```

- The picture is the whole lab, from the booking to stopping the server.

## Settings table

| Step | Setting | Value |
| --- | --- | --- |
| Booking | Sessions in total | 10 |
| Booking | Windows seen | 6 PM to 8 PM, 8 PM to 10 PM, 10 PM to 12 AM |
| Volume | Name | `data` (use another name only if you change the paths) |
| Volume | Size | 15 Gi (the form default is 10) |
| Volume | Storage class | NFS client |
| Volume | Access mode | Read-write once |
| Server | Editor | JupyterLab |
| Server | Image | The course custom image (not the default) |
| Server | CPU | minimum 2, maximum 4 |
| Server | Memory | minimum 4 Gi, maximum 8 Gi |
| Server | GPU | 1, vendor NVIDIA |
| Server | Workspace volume | 6 Gi, mounted in the home directory |
| Server | Data volume | Attach the existing `data` volume |
| Server | Toleration group | RTX 6000 |
| Terminal | Persistence check | `df -h` on the data folder |
| Environment | Build | `bash setup_env.sh` |
| Environment | Verify | `./venv/bin/python ./check_env.py` |
| Environment | Kernel | Python (LLM venv) |
| Token | Where to keep it | `HF_TOKEN` in `~/.bashrc` |

## Notebook table

| Notebook | Purpose | Writes | Key numbers |
| --- | --- | --- | --- |
| 0 | Token check and a first model | nothing | GPT-2 on CPU |
| 1 | Compare tokenisers | nothing | six tokenisers |
| 2 | Pre-training data and four filters | `preprocessed_dataset.parquet` | 10,005 rows, 4,422 to 4,418 |
| 3 | Tokenise and pack | `packaged_pretrain_dataset.parquet` | 442 documents, 69,185 tokens, 2,162 blocks of 32 |
| 4 | Config, three starts, prune | model folder | 208,920,000; 361,821,120; 342,156,480 |
| 5 | Train for 30 steps | trained model, loss curve | batch 2, lr 5e-5, warm-up 10 |

```mermaid
flowchart LR
    N2["Notebook 2"] -->|"preprocessed_dataset.parquet"| N3["Notebook 3"]
    N3 -->|"packaged_pretrain_dataset.parquet"| N5["Notebook 5"]
    N4["Notebook 4"] -->|"SmolLM2-26L-pruned-init"| N5
    N5 --> OUT["trained model<br/>and loss curve"]
```

- The picture shows which notebook output feeds which notebook.

## If something fails

```mermaid
flowchart TD
    S["Something fails"] --> Q1{"Start session<br/>not clickable?"}
    Q1 -- "yes" --> A1["Wait for the slot time<br/>or book a later window"]
    Q1 -- "no" --> Q2{"Volume or server<br/>says forbidden?"}
    Q2 -- "yes" --> A2["Quota used up:<br/>reuse your existing volume"]
    Q2 -- "no" --> Q3{"Kernel missing<br/>from the menu?"}
    Q3 -- "yes" --> A3["Wait, then run<br/>bash setup_env.sh again"]
    Q3 -- "no" --> Q4{"File not found<br/>in a notebook?"}
    Q4 -- "yes" --> A4["Run the earlier notebook<br/>or fix the path"]
    Q4 -- "no" --> A5["Read the last error line<br/>and ask in the forum"]
```

- The picture shows the checks to make, in order.

## Formulas and rules

- Packing: blocks $= \lfloor T / B \rfloor$ and dropped $= T \bmod B$, for $T$ tokens and block size $B$.
  - Example: $69185 / 32$ gives 2,162 blocks and 1 dropped.
- Loss: $-\ln p$ for the probability $p$ given to the real next token.
  - Uniform guess over $V$ tokens: $\ln V$. For $V = 49152$ that is 10.8027.
- Learning rate with warm-up $w$, peak $p$, total $T$: $p \cdot s / w$ before $w$, then $p \cdot (T - s)/(T - w)$.
  - Example: step 3 gives 1.5e-05 and step 12 gives 4.5e-05.
- Weights in bytes: parameters times 2 for bfloat16, times 4 for float32.
  - SmolLM2-360M: 361,821,120 parameters, about 690 MiB in bfloat16.
- Checkpoint with AdamW: about 3 times the weights, because the optimiser file was measured at 2 times.

## Quick questions and answers

<details>
<summary><strong>Q1.</strong> What do you do first, before any lab work?</summary>

- Book a slot on the course portal, signed in with your course ID.
- Pick the date and a window, then confirm. At the slot time click Start session.

</details>

<details>
<summary><strong>Q2.</strong> How many sessions do you have?</summary>

- 10 in total. Each booking uses one, and the portal shows how many remain.

</details>

<details>
<summary><strong>Q3.</strong> A slot is not available. What now?</summary>

- Book a later window. Upcoming slots open again.
- Read the steps and prepare while you wait.

</details>

<details>
<summary><strong>Q4.</strong> What is Kubeflow, and how does it differ from MLflow?</summary>

- Kubeflow is an open-source platform that runs and manages ML projects on Kubernetes.
- MLflow is for experiment tracking, and it can run locally, on servers or in the cloud.

</details>

<details>
<summary><strong>Q5.</strong> What does Kubernetes do here?</summary>

- It manages the containers and the compute, GPU, memory and storage they use.

</details>

<details>
<summary><strong>Q6.</strong> Why create a persistent volume?</summary>

- The notebook server's own storage disappears when the server stops, crashes or is deleted.
- The volume keeps datasets, the venv, models and checkpoints.

</details>

<details>
<summary><strong>Q7.</strong> What values do you set on the volume form?</summary>

- Name `data`, size 15 Gi, storage class NFS client, access mode read-write once.

</details>

<details>
<summary><strong>Q8.</strong> Why not request a very large volume?</summary>

- A very large request throws an error at set-up time.
- A quota also caps what you can hold.

</details>

<details>
<summary><strong>Q9.</strong> Can you edit a volume after you create it?</summary>

- No. The edit option is not available. Create a different one instead.

</details>

<details>
<summary><strong>Q10.</strong> What is the difference between NFS and Longhorn?</summary>

- NFS is a shared network file system. Longhorn is distributed block storage designed for Kubernetes.
- The course uses NFS client.

</details>

<details>
<summary><strong>Q11.</strong> Creating a volume says forbidden. What does that mean?</summary>

- Your quota is used up. You already hold the volumes you may have.
- Use the one you have, or stop its server and delete a volume you do not need.

</details>

<details>
<summary><strong>Q12.</strong> Which GPU should you choose, and how many?</summary>

- One NVIDIA GPU, with the RTX 6000 toleration group.
- The lab code was tested on it. The L40S needs small code changes. Choosing more than one starves others.

</details>

<details>
<summary><strong>Q13.</strong> Why a custom image?</summary>

- It is a Docker image with Python, PyTorch and CUDA already installed.
- Everyone uses the same environment, so no one builds from scratch.

</details>

<details>
<summary><strong>Q14.</strong> What CPU and memory do you set?</summary>

- Minimum 2 CPUs and 4 Gi. Maximum 4 CPUs and 8 Gi.

</details>

<details>
<summary><strong>Q15.</strong> What is the workspace volume, and what is the data volume?</summary>

- The workspace volume is 6 Gi and is mounted in your home directory.
- The data volume is the existing `data` volume you attach, where your files live.

</details>

<details>
<summary><strong>Q16.</strong> After Launch there is a yellow triangle. Is that an error?</summary>

- No. The server is being created. Wait one to two minutes until Connect becomes active.

</details>

<details>
<summary><strong>Q17.</strong> Which sanity checks do you run first in the terminal?</summary>

- The Python version, `df -h` on the data folder, `cd` into it, `pwd` and `ls -l`.
- On a fresh volume `ls -l` shows `total 0`.

</details>

<details>
<summary><strong>Q18.</strong> Which three files do you upload, and where?</summary>

- `setup_env.sh`, `check_env.py` and `labkit.py`, into the data volume folder.
- On the volume they survive restarts.

</details>

<details>
<summary><strong>Q19.</strong> What does `bash setup_env.sh` do?</summary>

- It checks the GPU and Python, makes `./venv`, installs the pinned libraries and registers the kernel.
- Then it freezes the versions to a file. It takes about 2 to 4 minutes on the first run.

</details>

<details>
<summary><strong>Q20.</strong> How do you verify the environment?</summary>

- Run `./venv/bin/python ./check_env.py`. Every package should show OK and CUDA should be available.

</details>

<details>
<summary><strong>Q21.</strong> What does `labkit.py` do?</summary>

- It detects the environment and the GPU, points the Hugging Face cache at the volume and picks the device and dtype.
- Every notebook calls `labkit.setup()` first.

</details>

<details>
<summary><strong>Q22.</strong> How do you create and store the Hugging Face token?</summary>

- In your account settings open Access tokens and create a read token.
- Store it as `HF_TOKEN` in `~/.bashrc` from the terminal, never in a cell.

</details>

<details>
<summary><strong>Q23.</strong> Which of the three ways to give the token is best?</summary>

- Method 1, the environment variable. Method 2 asks at a hidden prompt. Method 3 writes it in the cell and is insecure.

</details>

<details>
<summary><strong>Q24.</strong> Which kernel do you select?</summary>

- Python (LLM venv). It appears after the set-up script has registered it.
- If it is missing, wait or run the script again.

</details>

<details>
<summary><strong>Q25.</strong> What does notebook 3 produce?</summary>

- It tokenises 442 documents (69,185 tokens) with BOS and EOS markers and packs them into 2,162 blocks of 32 ids.
- One token is dropped. It saves a parquet file.

</details>

<details>
<summary><strong>Q26.</strong> What are the three ways notebook 4 starts a model?</summary>

- Random initialisation, which gives gibberish.
- Continued pre-training from existing weights.
- Depth pruning, which removes the two middle layers (362 million to 342 million parameters).

</details>

<details>
<summary><strong>Q27.</strong> What does notebook 5 train, and for how long?</summary>

- The saved model, on the packed blocks, for 30 steps with batch 2, learning rate 5e-5 and 10 warm-up steps.
- The loss is cross-entropy for the next token.

</details>

<details>
<summary><strong>Q28.</strong> At the end, what do you do with the server, the volume and the assignments?</summary>

- Stop the server. You may delete it. The volume stays.
- Reuse the same volume for later slots. Run assignments in this lab, which is mandatory.
- Ask further questions in the forum.

</details>

## Where to go next

- Back to the chapters: [Lab set-up, part 1](/docs/bits/llm-for-gen-ai/webinar/web1/lab-portal), [part 2](/docs/bits/llm-for-gen-ai/webinar/web1/environment-labkit), [notebooks 0 to 2](/docs/bits/llm-for-gen-ai/webinar/web1/tokenizers-data) and [notebooks 3 to 5](/docs/bits/llm-for-gen-ai/webinar/web1/packing-model-pretraining).
- Prerequisites: [Before you start](/docs/bits/llm-for-gen-ai/webinar/web1/before-you-start).
- Back to the [webinars overview](/docs/bits/llm-for-gen-ai/webinar/overview).
