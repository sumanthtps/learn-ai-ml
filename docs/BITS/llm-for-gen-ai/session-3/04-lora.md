---
id: bits-llm-lora
title: "LoRA: low-rank adaptation of a frozen model"
sidebar_label: "4 · LoRA"
sidebar_position: 4
slug: /bits/llm-for-gen-ai/session-3/lora
description: "How LoRA rewrites a weight update as two thin matrices, why a rank-1 matrix needs only six numbers instead of nine, what rank r and alpha do, why B starts at zero, and how one frozen model serves many tasks with swappable adapters."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS AIMLCZG536, Module 2 (Pre-training and fine-tuning)

**In one line.** LoRA freezes the weight matrix $W$ and learns its change as the product of two thin matrices $B$ and $A$, so a $4096 \times 4096$ update of 16,777,216 numbers becomes 65,536 at rank 8.

:::tip Before you start

- The three PEFT families and the bottleneck adapter ([PEFT and adapters](/docs/bits/llm-for-gen-ai/session-3/peft-and-adapters)).
- What a forward pass and a gradient-descent weight update are.
- Matrix times vector, and what the shape of a matrix means (rows by columns).

Reading time: about 40 minutes. After this chapter you can:

- write the LoRA forward pass $h = Wx + (\alpha / r)\, B A x$ and say which parts are trained;
- compute the number of trainable parameters for a given $d$ and rank $r$;
- explain why $B$ starts at zero, what $\alpha$ does, and how many adapters can share one base model.

:::

## In 30 seconds

A school photo of a class is a big grid of numbers. A teacher who only wants to brighten it does not need to repaint every pixel. "Add a little light, more at the top" is a short instruction that fully describes the change. LoRA treats fine-tuning the same way. The change a model needs for one task is much simpler than the model itself, so we describe it with two thin matrices instead of one huge one. The big model stays untouched. Swap the two thin matrices, and the same model does a different task.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| LoRA | Low-Rank Adaptation: learn the weight change as a product of two thin matrices | $B$ is $d \times r$, $A$ is $r \times k$ |
| Weight update $\Delta W$ | The change fine-tuning makes to a weight matrix $W$ | $W$ after training $= W + \Delta W$ |
| Rank | The number of independent rows a matrix really has | The $3 \times 3$ matrix with rows 10 20 30, 20 40 60, 5 10 15 has rank 1 |
| $r$ (LoRA rank) | The inner size of the two thin matrices; a hyperparameter | $r = 8$ |
| $\alpha$ (alpha) | A scaling constant for how strongly the LoRA path contributes | $\alpha = 16$ |
| Frozen | Not updated by training | $W$ |
| Reparameterisation | Writing the same quantity in a different, smaller form | $\Delta W = BA$ |
| Multi-tenant serving | One base model serving many tasks, each with its own adapter | Adapter 1 for task 1, adapter 2 for task 2 |
| PCA and SVD | Methods that approximate a big matrix by a few directions | Keep the top singular values |

## Big picture

<Infographic
  src="/img/bits-llm/s3-s17-1.png"
  alt="Left: weight update in regular fine-tuning, a pretrained weight matrix W plus a full weight update matrix of the same size, both fed by inputs and added to give outputs. Right: weight update in LoRA, the pretrained weights plus two thin matrices B and A with a small inner dimension r that approximate the update"
  caption="Compare the two blue blocks: the full update on the left is as big as W, the pair B and A on the right is thin"
/>

```mermaid
flowchart LR
  X["Input x"] --> W["Frozen W<br/>d x k"]
  X --> A["A (r x k)<br/>trained"]
  A --> B["B (d x r)<br/>trained"]
  W --> S["Add"]
  B --> SC["Scale by<br/>alpha / r"]
  SC --> S
  S --> H["Output h"]
```

## The idea in plain words

Ordinary fine-tuning changes a weight matrix $W$ into $W + \Delta W$. The change $\Delta W$ has the same shape as $W$, so storing and training it costs as much as $W$ itself. LoRA makes a bet, supported by experiments: the change needed for one task has a simple structure, a low rank. A matrix of low rank can be written as two thin matrices multiplied together. So we freeze $W$, and we train only the two thin matrices.

Nothing is removed from the model. The output is the old output plus a small learned correction, and the correction is cheap to store because it is thin.

## Worked example, step by step

First, the regular update with tiny numbers. Let $W = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$ and $x = (1, 1)$.

1. Forward pass: $Wx = (1 + 2,\ 3 + 4) = (3, 7)$.
2. After backpropagation suppose the update is $\Delta W = \begin{bmatrix} 0.1 & 0 \\ 0 & -0.2 \end{bmatrix}$, so the new weights are $W + \Delta W = \begin{bmatrix} 1.1 & 2 \\ 3 & 3.8 \end{bmatrix}$.
3. Next forward pass: $(W + \Delta W)x = (1.1 + 2,\ 3 + 3.8) = (3.1, 6.8)$.
4. Split into two paths: $Wx = (3, 7)$ and $\Delta W x = (0.1, -0.2)$. The sum is $(3.1, 6.8)$. Same answer. In words: the output is the frozen path plus an update path.

Now the low-rank idea. Take the matrix with rows (10, 20, 30), (20, 40, 60), (5, 10, 15).

5. Row 2 is $2 \times$ row 1. Row 3 is $0.5 \times$ row 1. Only one row carries information, so the rank is 1.
6. Store it as a column $(1, 2, 0.5)$ times a row $(10, 20, 30)$. That is $3 + 3 = 6$ numbers instead of 9.
7. Check with $x = (1, 0, 2)$. The full matrix gives $(10 + 60,\ 20 + 120,\ 5 + 30) = (70, 140, 35)$. The factored form first computes the row times $x$: $10 + 60 = 70$, then multiplies by the column: $(70, 140, 35)$. Same result.

Now the size saving at a realistic scale.

8. $W$ is $4096 \times 4096$: $4096 \times 4096 = 16\,777\,216$ numbers.
9. With rank $r = 8$, $B$ is $4096 \times 8$ and $A$ is $8 \times 4096$. That is $32\,768 + 32\,768 = 65\,536$ numbers.
10. Share: $65\,536 / 16\,777\,216 = 0.39\%$, a reduction of 99.61%.

Finally the scale. With $r = 2$ and $\alpha = 4$, $\alpha / r = 2$.

11. Output $= Wx + 2 \times BAx$. When $B$ is all zeros, $BAx$ is zero, so the output is exactly $Wx$.

In words: LoRA adds a thin, scaled correction path to the frozen path, and the correction starts at zero.

## Regular fine-tuning, mathematically

- Before LoRA, look at what happens in regular fine-tuning. Run a forward pass, then a backward pass, in a classical neural network. Apply the input $x$. With the pre-trained weights $W$ the output, here an embedding, is $h = Wx$. This is the classical neural network equation: input multiplied by weights.
- Then we train. Backpropagation gives the weight update. The gradient-descent rule is: the new weight is the old weight plus $\Delta W$, where $\Delta W$ is the negative of the learning rate times the partial derivative of the loss with respect to each weight.
- Write this as $\Delta W = \alpha(-\nabla L_W)$ and $W' = W + \Delta W$. The notation $\Delta W$ only simplifies the writing: it is the learning rate times the negative partial derivative of the loss with respect to the weight.
- The next forward pass uses the updated weight $W' = W + \Delta W$, not $W$. So $h = (W + \Delta W)x$, which opens up to $Wx + \Delta W x$.
- Take-away: in every forward pass, $h$ is the original $Wx$ plus $\Delta W x$. You can think of two paths. The input goes to the pre-trained weights and gives $Wx$. The same input goes to the update and gives $\Delta W x$.
- The problem: $W$ is huge, for example $4096 \times 4096$, and the update $\Delta W$ has the same size. Training W directly is full fine-tuning.
- $\Delta W$ has the same size as $W$. We have separated the two paths: $W$ is fixed, while $\Delta W$ changes in every fine-tuning iteration. In regular fine-tuning the size of $\Delta W$ is the same as the size of $W$.

<Infographic
  src="/img/bits-llm/s3-s14-1.png"
  alt="Forward pass with updated model: the input x feeds both the pretrained weights W and the weight update delta W, and their outputs are added to give the embedding h"
  caption="Two paths from the same input: the grey one is frozen, the purple one is what training changes"
/>

```mermaid
flowchart TB
  X["Input x"] --> P1["Path 1: W x<br/>pre-trained weights"]
  X --> P2["Path 2: ΔW x<br/>weight update"]
  P1 --> H["h = W x + ΔW x"]
  P2 --> H
  P2 --> N["ΔW has the same size as W<br/>4096 x 4096"]
```

:::note Added for this site
Training updates are applied to the weights one step at a time, so $\Delta W$ is the sum of all steps taken so far. Writing $h = Wx + \Delta W x$ is exact after any number of steps: it is the same network, with the weight matrix split into the original part and the accumulated change. The split gives the same output; it does not approximate anything yet. The approximation begins in the next step, when $\Delta W$ is restricted to a low-rank form.
:::

## The second idea: low rank

- Look at this matrix: 10, 20, 30; 20, 40, 60; 5, 10, 15. The rows are linearly dependent: rows 2 and 3 are multiples of row 1.
- The rank of a matrix is the number of independent rows. Here the rank is one, because the useful information is in only one row. The other rows follow from it by a simple operation.
- Storing this matrix takes nine numbers, but looking closer, row 2 is exactly $2 \times$ row 1 and row 3 is exactly $0.5 \times$ row 1. There is only one unique row of information, $(10, 20, 30)$. The matrix is $3 \times 3$, but the rows are dependent, so its rank is 1.
- LoRA exploits this. It is related to principal component analysis (PCA) and singular value decomposition (SVD), where a high-dimensional matrix or dataset is approximated by a lower-dimensional representation. Those methods reduce a high-dimensional matrix to a low-dimensional one because the low-dimensional values contain the needed information.

<Infographic
  src="/img/bits-llm/s3-s15-1.png"
  alt="The matrix delta W with rows 10 20 30, 20 40 60 and 5 10 15"
  caption="Spot the pattern in the rows before reading the rank"
/>

- For weight updates, people ran experiments. The adaptation weights lie largely in a low-dimensional subspace. This was a theoretical assumption, and it was tested and shown to hold. The LoRA algorithm was developed on that assumption.
- It also makes sense in theory. Fine-tuning is not full pre-training. The pre-trained weights are not random: they have already learned general knowledge and language nuances. Only a small fine-tuning dataset drives the update, so the update does not need to happen in all dimensions. It happens in a low-dimensional space.
- Combining that research finding with the linear algebra trick gives the LoRA algorithm.

```mermaid
flowchart LR
  A1["3 x 3 matrix<br/>9 numbers"] --> A2["Rows are multiples<br/>of one row"]
  A2 --> A3["Rank 1"]
  A3 --> A4["Column x row<br/>3 + 3 = 6 numbers"]
  A4 --> A5["Same idea for ΔW:<br/>two thin matrices"]
```

## The LoRA decomposition

- In the second path, we have a huge $\Delta W$. LoRA divides it into two smaller matrices, $B$ and $A$.
- Matrix $B$ is initialised with zeros. Matrix $A$ is initialised with normally distributed random numbers.
- The sizes follow the slide. The pre-trained weight is a matrix of size $d \times k$. The update is $\Delta W = BA$, where $B$ is $d \times r$ and $A$ is $r \times k$. (The slide writes the same thing as two matrices $W_A$ and $W_B$.)
- $A$ is the down projection: it maps the input from $k$ numbers to $r$. $B$ is the up projection: it maps $r$ numbers back to $d$.
- The very large matrix of size $d \times k$ is replaced by two matrices of sizes $d \times r$ and $r \times k$. Here $r$ is a very small number, so the matrix size shrinks.
- The forward pass becomes $h = Wx + \Delta W x$, where $\Delta W$ is now the matrix product of the two smaller matrices.
- For an example: the original weight matrix $W$ is huge, and $\Delta W$ has the same size, so that many parameters need updating. Now $r$ is a hyperparameter (a setting you choose, not learned), called the LoRA rank, say 8. The sizes of $A$ and $B$ follow from $r$. Count the entries of the two small matrices: this is the number of parameters you update.
- You see a reduction in the number of parameters of 99.88%.
- The two matrices are called the LoRA adapter, and $A$ and $B$ are the LoRA weights.
- Multiplying $B$ ($d \times r$) by $A$ ($r \times k$) gives back a matrix of size $d \times k$. We return to the original size. That is the trick: two smaller matrices, but the product has the full shape. We change only the weights of those two smaller matrices.

:::note Correction
The 99.88% figure was worked out on a whiteboard example whose matrix size is not recoverable from the recording. For a square matrix of side $d$ the reduction is $1 - 2r / d$. At $d = 4096$ and $r = 8$ it is 99.61%, and 99.88% needs a side of about 13,300. The next code block prints 99.61% for 4096.
:::

<Infographic
  src="/img/bits-llm/s3-s16-1.png"
  alt="LoRA: the input x of width d feeds the pretrained weights W and also matrix A, initialised from a normal distribution, which goes through width r to matrix B, initialised to zero; the two outputs are added to give h"
  caption="Follow x up both sides: the left side is frozen, the right side narrows to r and widens again"
/>

## How a LoRA fine-tuning step works

- Create the two smaller matrices $A$ and $B$ with the initialisation above. Because $B$ is zero, the LoRA path is zero at the start of training. The model behaves exactly like the original pre-trained model.
- Wherever you attach the LoRA adapter, you must say which layers get one. In the forward pass there is the frozen path. There is another path, the LoRA path. Rather than $Wx + \Delta W x$, we compute $Wx$ plus $BAx$, the two smaller matrices multiplied by $x$.
- Additionally we introduce two constants. Both are hyperparameters. $r$ controls the rank, the LoRA rank. $\alpha$ (alpha) is a scaling constant: how much importance the updated weights get in the final output.
- In the backward pass, gradients run through both paths, but only $A$ and $B$ are optimised. The pre-trained weights stay frozen. $A$ and $B$ are very small compared with the entire $W$.
- The idea began as a theoretical, mathematical concept: such a large matrix can be decomposed into two smaller matrices whose multiplication gives it back. It was a mathematical trick.
- Sizes check: $B$ is $d \times r$ and $A$ is $r \times k$, so $BA$ is $d \times k$, the size of $\Delta W$.

```mermaid
flowchart TB
  S1["1. Create A random and B zero"] --> S2["2. Forward: h = W x + scale x B A x"]
  S2 --> S3["3. Loss on the task data"]
  S3 --> S4["4. Backward pass reaches A and B"]
  S4 --> S5["5. Update only A and B"]
  S5 --> S2
  S2 -. "W is never updated" .-> W["Frozen W"]
```

<Infographic
  src="/img/bits-llm/s3-s18-1.png"
  alt="The LoRA training diagram again: frozen pretrained weights W of size d by d on the left, matrix A drawn from a normal distribution and matrix B equal to zero on the right, inner size r, input x and output h"
  caption="The state at the first step: B is zero, so the right-hand path adds nothing"
/>

## Multi-tenant serving

- The adapter can be per layer. It can also be per task. That is multi-tenant LoRA. Suppose you have N different tasks to fine-tune for.
- Either you create N fully fine-tuned models, or you take one base model and N different LoRA adapters: adapter 1 for task 1, adapter 2 for task 2. For each task you fine-tune only the smaller LoRA matrices.
- This has become very popular, and you will see many LoRA adapters published.
- One frozen $W_0$ with $B_1 A_1$ gives task 1, and the same $W_0$ with $B_2 A_2$ gives task 2.

<Infographic
  src="/img/bits-llm/s3-s19-1.png"
  alt="Two rows: the same frozen matrix W0 of size d by k plus B1 times A1 gives task 1, and W0 plus B2 times A2 gives task 2, where B is d by r and A is r by k"
  caption="The grey W0 is the same in both rows; only the thin pair changes"
/>

```mermaid
flowchart TB
  B0["One frozen base model W0"] --> T1["Adapter 1<br/>B1 and A1"]
  B0 --> T2["Adapter 2<br/>B2 and A2"]
  B0 --> T3["Adapter N<br/>BN and AN"]
  T1 --> O1["Task 1"]
  T2 --> O2["Task 2"]
  T3 --> O3["Task N"]
```

## Question: are we adding parameters or removing them?

- The question: does LoRA reduce the initial weights of the model, or is it just an addition that removes none of the original weights?
- The answer is in the maths. We created two different terms mathematically: the first path, which is frozen, and the second path, $\Delta W$. The reason for the name reparameterisation is that one equation is rewritten as two paths.
- We are not adding anything in the equation itself. The first path is frozen. The second part is $\Delta W$, which came out of the mathematics, and its size equals $W$. To shrink it, use a linear algebra trick, and with that trick $\Delta W$ is replaced by two small matrices.
- Looked at as parameters, yes, two new matrices $A$ and $B$ are added, and their product is equivalent to $\Delta W$. So the model is not shrinking: the frozen weights stay, and the new matrices come on top of them.
- The comparison to make is not against the model size but against what you train. Training a $1024 \times 1024$ layer means $1024 \times 1024$ numbers. With a small rank the trained part is only a few thousand numbers. The number of parameters in the model increases a little, but the frozen weights are neither trained nor updated.
- You do not change the model size or the pre-trained weights: you are fine-tuning, and you do not want to change them. The maths divides the original path into two terms, $\Delta W$ is split into $B$ and $A$, and those two matrices are inserted.

## Question: is the PCA reasoning a proof?

- The PCA story is an intuition. PCA reduces the dimension of a large matrix by keeping the top eigenvectors (the main directions), which hold most of its information. The same concept is used here: reduce the matrix to a lower rank.
- That is why the adapters are called low-rank adapters. They mimic $\Delta W$.
- The training itself is empirical: the matrices are learned by backpropagation, and the result has been shown to match.

## Question: do A and B learn at the same time?

- Both matrices are updated in the same optimiser step. It does not matter whether the initialisation is zero or random, because the output uses $B$ times $A$.
- Even a random initialisation can produce zeros, and the update goes on.

:::note Correction
Both matrices are in the optimiser from the first step, but at the very first step only $B$ receives a non-zero gradient. The gradient of $A$ is proportional to $B$, and $B$ is zero. So $A$ starts to move from step 2. The second code block prints this: gradient norm of $B$ 2.2865 and of $A$ 0.0000 at step 1, and of $A$ 2.5562 at step 2.
:::

## Question: why alpha, when there is already a learning rate?

- The learning rate scales each optimiser step. Alpha ($\alpha$) is different: it is a scaling constant on the LoRA path in the forward pass, found empirically in the paper.
- In the equation, $\alpha$ controls how much weight the update gets in the final output: how much importance you give to the new adapter weights.
- Dividing by $r$ is a mathematical convenience. When you change the rank, say $r = 1, 2, 8$, in experiments, you want a controlled experiment where other things do not change. The paper gives a detailed explanation of why the division by $r$ is a convenience, while $\alpha$ decides how much importance the new weights get.
- With the scale below one, you reduce the importance of the second term. With a scale above one, you increase the importance of the updated weights in the output. It acts like a regulariser on how much the fine-tuned weights affect the output.

:::note Correction
In the LoRA paper and in the peft library the scale is $\alpha$ divided by $r$, applied to $BAx$. The code below uses exactly that. The scale is below one when $\alpha$ is smaller than $r$, and above one when $\alpha$ is larger than $r$.
:::

## Reading the adapter hub

- Open any model card on the Hugging Face model hub, for example the Llama 3 8B page, and look at its adapters. Many types of adapters have been published, including LoRA adapters and fine-tuned models. You also find LoRA and QLoRA adapters, which are community-driven.
- If you want to use something somebody has already done for your application, search for it there. You can also publish something there yourself.
- The filters on the left show how they were created. Quantisation, which QLoRA uses, comes in [QLoRA and model merging](/docs/bits/llm-for-gen-ai/session-4/qlora-and-model-merging).
- The page also lists merged models and the merge method used for each, such as slerp. Model merging is covered in session 4, in the same chapter.
- The hands-on use of LoRA with real models is taught in a later lab session.

## Code you can run

The four blocks use numpy 2.5.4, torch 2.15.0, transformers 5.23.0 and peft 0.21.3 on CPU with seeded random weights, so nothing is downloaded. They ran on 2026-11-15 and each takes seconds.

First, the rank idea with numpy: the rank of the $3 \times 3$ matrix, its factor form, and what noise does.

```python
import numpy as np

dW = np.array([[10, 20, 30], [20, 40, 60], [5, 10, 15]], dtype=float)
print("rank of the 3 x 3 matrix:", np.linalg.matrix_rank(dW))
print("row 2 / row 1:", dW[1] / dW[0], " row 3 / row 1:", dW[2] / dW[0])

col = np.array([[1.0], [2.0], [0.5]])
row = np.array([[10.0, 20.0, 30.0]])
rebuilt = col @ row
print("column (1, 2, 0.5) times row (10, 20, 30) rebuilds it:", np.array_equal(rebuilt, dW))
print("numbers stored: full", dW.size, " factored", col.size + row.size)

s = np.linalg.svd(dW, compute_uv=False)
print("singular values:", np.round(s, 4))

rng = np.random.default_rng(0)
noisy = dW + 0.5 * rng.standard_normal((3, 3))
print("rank after adding small noise:", np.linalg.matrix_rank(noisy))
s2 = np.linalg.svd(noisy, compute_uv=False)
print("noisy singular values:", np.round(s2, 4))

U, S, Vt = np.linalg.svd(noisy)
approx = S[0] * np.outer(U[:, 0], Vt[0])
err = np.linalg.norm(noisy - approx) / np.linalg.norm(noisy)
print(f"best rank-1 approximation keeps all but {err:.2%} of the matrix (relative error)")

big = rng.standard_normal((64, 3)) @ rng.standard_normal((3, 64))
print("64 x 64 matrix built from a 64 x 3 times a 3 x 64:", np.linalg.matrix_rank(big))
print("numbers stored: full", big.size, " factored", 64 * 3 + 3 * 64)
```

Output:

```text
rank of the 3 x 3 matrix: 1
row 2 / row 1: [2. 2. 2.]  row 3 / row 1: [0.5 0.5 0.5]
column (1, 2, 0.5) times row (10, 20, 30) rebuilds it: True
numbers stored: full 9  factored 6
singular values: [85.7321  0.      0.    ]
rank after adding small noise: 3
noisy singular values: [8.58825e+01 9.02400e-01 2.53000e-02]
best rank-1 approximation keeps all but 1.05% of the matrix (relative error)
64 x 64 matrix built from a 64 x 3 times a 3 x 64: 3
numbers stored: full 4096  factored 384
```

**Reading the output.** The hand result holds: rank 1, ratios 2 and 0.5, and 6 numbers instead of 9. The singular values (the "strengths" of each independent direction) are 85.7321 and then two zeros: one direction carries everything. The surprise is the noise case. Adding small noise makes the matrix technically full rank (3), because exact rank is fragile. Yet the singular values show two tiny ones (0.9024 and 0.0253) next to 85.8825, and the best rank-1 approximation still keeps all but 1.05% of the matrix. This is why LoRA does not need the update to be exactly low rank: "close to low rank" is enough. The last two lines show the saving at a larger scale: 384 numbers instead of 4,096 for a $64 \times 64$ matrix of rank 3.

**Line by line.**

- `np.linalg.matrix_rank(dW)` counts singular values above a tolerance, which is why the noisy matrix reports rank 3.
- `S[0] * np.outer(U[:, 0], Vt[0])` keeps only the top singular value and its two vectors. That is the best rank-1 approximation in the least-squares sense.
- `rng.standard_normal((64, 3)) @ rng.standard_normal((3, 64))` builds a matrix that is low rank by construction, the way B times A is.

Second, the parameter count of LoRA at several ranks for a $4096 \times 4096$ matrix.

```python
d = 4096
full = d * d
print(f"one {d} x {d} weight matrix: {full:,} parameters")
print()
print("rank r -> parameters in B (d x r) and A (r x d), share of the full matrix")
for r in [1, 2, 4, 8, 16, 32, 64, 256, 2048]:
    n = 2 * d * r
    print(f"  r = {r:4d}: {n:10,}  {n / full:8.3%}  reduction {1 - n / full:8.3%}")

r = 8
n = 2 * d * r
print()
print(f"r = 8: {n:,} trainable instead of {full:,}, reduction {100 * (1 - n / full):.2f}%")

layers = 32
per_layer = 2 * (2 * d * r)
print(f"32 layers, adapters on two matrices per layer: {layers * per_layer:,} parameters")
print(f"stored in 16 bits: {layers * per_layer * 2 / 1e6:.1f} MB")
print(f"the same two matrices fully fine-tuned: {layers * 2 * full:,}")

for dd in [1024, 4096, 8192, 12288]:
    print(f"d = {dd:5d}, r = 8: reduction {100 * (1 - 16 / dd):.2f}%")

print()
print("break-even rank, where 2 d r equals d x d:", d // 2)
```

Output:

```text
one 4096 x 4096 weight matrix: 16,777,216 parameters

rank r -> parameters in B (d x r) and A (r x d), share of the full matrix
  r =    1:      8,192    0.049%  reduction  99.951%
  r =    2:     16,384    0.098%  reduction  99.902%
  r =    4:     32,768    0.195%  reduction  99.805%
  r =    8:     65,536    0.391%  reduction  99.609%
  r =   16:    131,072    0.781%  reduction  99.219%
  r =   32:    262,144    1.562%  reduction  98.438%
  r =   64:    524,288    3.125%  reduction  96.875%
  r =  256:  2,097,152   12.500%  reduction  87.500%
  r = 2048: 16,777,216  100.000%  reduction   0.000%

r = 8: 65,536 trainable instead of 16,777,216, reduction 99.61%
32 layers, adapters on two matrices per layer: 4,194,304 parameters
stored in 16 bits: 8.4 MB
the same two matrices fully fine-tuned: 1,073,741,824
d = 1024, r = 8: reduction 98.44%
d = 4096, r = 8: reduction 99.61%
d = 8192, r = 8: reduction 99.80%
d = 12288, r = 8: reduction 99.87%

break-even rank, where 2 d r equals d x d: 2048
```

**Reading the output.** At rank 8 a $4096 \times 4096$ matrix needs 65,536 trainable numbers, 0.391% of 16,777,216. The saving is nearly flat for small ranks, 99.95% at r = 1 and 99.61% at r = 8, and it fades only as r grows: at r = 2048 the two thin matrices are as large as W and nothing is saved. A rank that high would be a mistake. With adapters on two matrices in each of 32 layers, 4,194,304 numbers are trained, which is 8.4 MB at 16 bits. The last block explains the whiteboard figure: 99.88% needs a matrix side near 13,300, since 12,288 gives 99.87%. This is a count of parameters only; it does not say how well a rank-8 update fits any task.

**Line by line.**

- `2 * d * r` is $B$ ($d \times r$) plus $A$ ($r \times d$) for a square matrix.
- `1 - 16 / dd` is $1 - 2r / d$ with $r = 8$, the closed-form reduction for a square matrix.
- `layers * 2 * full` counts two full matrices per layer for the comparison with full fine-tuning.

Third, the LoRA layer written from scratch in a few lines, to see $B = 0$, one update, the scale $\alpha / r$ and the merge.

```python
import torch

torch.manual_seed(0)
d, k, r, alpha = 6, 6, 2, 4
W = torch.randn(d, k)
A = (0.1 * torch.randn(r, k)).requires_grad_()
B = torch.zeros(d, r, requires_grad=True)
x = torch.randn(k)
target = torch.randn(d)
scale = alpha / r

h_base = W @ x
h_lora = W @ x + scale * (B @ (A @ x))
print("B = 0, output equals the frozen output exactly:", torch.equal(h_base, h_lora))

loss = ((h_lora - target) ** 2).sum()
loss.backward()
print(f"step 1 gradient norm of B: {B.grad.norm():.4f}")
print(f"step 1 gradient norm of A: {A.grad.norm():.4f}")

with torch.no_grad():
    B -= 0.05 * B.grad
    A -= 0.05 * A.grad
A.grad = None
B.grad = None
h2 = W @ x + scale * (B @ (A @ x))
loss2 = ((h2 - target) ** 2).sum()
loss2.backward()
print(f"loss before {loss.item():.4f}, after one step {loss2.item():.4f}")
print(f"step 2 gradient norm of A: {A.grad.norm():.4f}")
print("output changed after one update:", not torch.equal(h_base, h2))

with torch.no_grad():
    merged = W + scale * (B @ A)
    print("merged weight gives the same output:", torch.allclose(merged @ x, h2, atol=1e-6))
    print("rank of the update B @ A:", torch.linalg.matrix_rank(B @ A).item())

print()
for a in [0, 2, 4, 8, 16]:
    with torch.no_grad():
        hh = W @ x + (a / r) * (B @ (A @ x))
    print(f"alpha = {a:2d}, scale = {a / r:4.1f}, distance from frozen output: {(hh - h_base).norm():.4f}")
```

Output:

```text
B = 0, output equals the frozen output exactly: True
step 1 gradient norm of B: 2.2865
step 1 gradient norm of A: 0.0000
loss before 17.2539, after one step 16.9935
step 2 gradient norm of A: 2.5562
output changed after one update: True
merged weight gives the same output: True
rank of the update B @ A: 1

alpha =  0, scale =  0.0, distance from frozen output: 0.0000
alpha =  2, scale =  1.0, distance from frozen output: 0.0157
alpha =  4, scale =  2.0, distance from frozen output: 0.0315
alpha =  8, scale =  4.0, distance from frozen output: 0.0629
alpha = 16, scale =  8.0, distance from frozen output: 0.1259
```

**Reading the output.** With $B = 0$ the LoRA output equals the frozen output exactly, so training starts from the pre-trained model. After one update the loss drops from 17.2539 to 16.9935. The gradient of $A$ at step 1 is 0.0000 and becomes 2.5562 at step 2, which is the effect described in the correction above. The merged weight $W + \text{scale} \times BA$ gives the same output as the two-path form, so after training the adapter can be folded into $W$ and inference costs the same as the base. The rank of $BA$ is 1 after one step even though $r = 2$, because $B$ had only one step of change from zero: the rank of the update is at most $r$, not always $r$. The alpha table shows the scale acts linearly on the size of the correction: doubling $\alpha$ doubles the distance from the frozen output (0.0157, 0.0315, 0.0629, 0.1259). A wrong value here would make the output differ before any training.

**Line by line.**

- `A = (0.1 * torch.randn(r, k)).requires_grad_()` makes $A$ a small random leaf tensor. Calling `requires_grad_()` after the multiplication keeps $A$ a leaf, so its gradient is stored.
- `B @ (A @ x)` multiplies $A$ by $x$ first. That is a vector of $r$ numbers, so the $d \times k$ matrix $BA$ is never built during training.
- `B -= 0.05 * B.grad` inside `torch.no_grad()` is a plain gradient-descent step on $B$, without recording it in the graph.
- `merged = W + scale * (B @ A)` is the fold-in used when serving a single task.

Fourth, the same ideas with the peft library on a tiny Llama-style model: trainable count, the zero start, two adapters on one base, and merging.

```python
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from peft import LoraConfig, get_peft_model

cfg = LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=4, vocab_size=300, max_position_embeddings=64,
                  bos_token_id=0, eos_token_id=0)
torch.manual_seed(0)
base = LlamaForCausalLM(cfg)
ids = torch.randint(0, 300, (4, 12))
with torch.no_grad():
    ref = base(ids).logits.clone()

cfg_a = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], init_lora_weights=True)
model = get_peft_model(base, cfg_a, adapter_name="task_a")
total = sum(p.numel() for p in model.parameters())
train = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"total {total:,}, trainable {train:,} ({train / total:.2%})")

with torch.no_grad():
    out0 = model(ids).logits
print("fresh adapter, max difference from base logits:", (out0 - ref).abs().max().item())

def train_adapter(name, seed):
    model.set_adapter(name)
    g = torch.Generator().manual_seed(seed)
    data = torch.randint(0, 300, (4, 12), generator=g)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    first = None
    for _ in range(25):
        out = model(data, labels=data)
        opt.zero_grad()
        out.loss.backward()
        opt.step()
        first = first or out.loss.item()
    return first, out.loss.item()

print("task_a loss start and end: %.3f %.3f" % train_adapter("task_a", 1))
model.add_adapter("task_b", cfg_a)
print("task_b loss start and end: %.3f %.3f" % train_adapter("task_b", 2))

with torch.no_grad():
    model.set_adapter("task_a")
    la = model(ids).logits
    model.set_adapter("task_b")
    lb = model(ids).logits
    with model.disable_adapter():
        lbase = model(ids).logits
print("base logits unchanged by disabling adapters:", torch.allclose(lbase, ref, atol=1e-6))
print("task_a differs from base:", (la - ref).abs().max().item() > 1e-3)
print("task_a differs from task_b:", (la - lb).abs().max().item() > 1e-3)

model.set_adapter("task_a")
sd = {k: v for k, v in model.state_dict().items() if "lora_" in k and "task_a" in k}
size = sum(v.numel() * v.element_size() for v in sd.values())
base_size = sum(p.numel() * p.element_size() for p in base.parameters())
print(f"adapter file about {size / 1024:.1f} KiB (float32), whole model {base_size / 1024:.1f} KiB")

merged = model.merge_and_unload()
with torch.no_grad():
    lm = merged(ids).logits
print("merged model reproduces task_a logits:", torch.allclose(lm, la, atol=1e-4), (lm - la).abs().max().item())
```

Output:

```text
total 124,736, trainable 4,096 (3.28%)
fresh adapter, max difference from base logits: 0.0
task_a loss start and end: 5.725 5.056
task_b loss start and end: 5.721 5.030
base logits unchanged by disabling adapters: True
task_a differs from base: True
task_a differs from task_b: True
adapter file about 16.0 KiB (float32), whole model 503.2 KiB
merged model reproduces task_a logits: True 2.682209014892578e-07
```

**Reading the output.** The tiny model has 124,736 parameters and LoRA trains 4,096 of them: $2 \text{ layers} \times 2 \text{ matrices} \times (8 \times 64 + 64 \times 8) = 4\,096$. A fresh adapter changes the logits by exactly 0.0, the $B = 0$ start. Two adapters then train on different data on one base, and each lowers its own loss (5.725 to 5.056 and 5.721 to 5.030). Switching adapters changes the output, disabling them returns the exact base logits, and merging one into the weights reproduces its output to within 2.7e-07. The stored adapter is about 16.0 KiB against 503.2 KiB for the model: with a model this small the share is 3.2%, while the 4096 case above gives 0.39%. These losses are on random token data, so they show the mechanism and not the quality of a real fine-tune.

**Line by line.**

- `target_modules=["q_proj", "v_proj"]` chooses the layers that receive an adapter: here the query and value projections of attention. This is the "which layers" decision from the earlier section.
- `init_lora_weights=True` is the standard start: $A$ random, $B$ zero.
- `model.set_adapter(name)` activates one adapter at a time, which is multi-tenant serving in miniature.
- `model.disable_adapter()` is a context manager that runs the plain base model, which is how the exact base logits are checked.
- `merge_and_unload()` folds $BA$ into $W$ and returns an ordinary model with no adapter overhead.

:::warning What was not verified
The code uses randomly initialised tiny models, so no real task quality was measured. The claim that LoRA matches full fine-tuning comes from the course material and the paper and was not tested here. The hands-on with a real model is taught in a later lab session. The choice of attention layers for the adapters is a common default, not a rule from the slides.
:::

## Common mistakes

1. **"LoRA makes the model smaller."** The number of trained parameters falls, but the model keeps every original weight and adds a little. The saving is in training memory and in the per-task file size, not in the base model.
2. **"A higher rank is always better."** More capacity feels safer. The saving vanishes as $r$ grows, and $r = 2048$ on a 4096 matrix costs as much as full fine-tuning. Start small and raise $r$ only if the task needs it.
3. **"Alpha is another learning rate."** Both scale something, so they feel alike. The learning rate scales the optimiser step; $\alpha / r$ scales the output of the LoRA path in the forward pass. Change one at a time.
4. **"B starts at zero, so nothing can be learned."** It looks like a dead start. $B$ receives a gradient at step 1 and $A$ follows at step 2, as the code printed. The zero start is what lets training begin from the pre-trained behaviour.
5. **"Each task needs its own copy of the model."** That is true for full fine-tuning. With LoRA, one frozen base serves many tasks, each with its own small $A$ and $B$, or a single merged copy for one task.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> What is the rank of the matrix with rows (10, 20, 30), (20, 40, 60), (5, 10, 15), and how many numbers do you need to store it in factored form?</summary>

The rank is 1, since rows 2 and 3 are $2$ and $0.5$ times row 1. Factored as a column $(1, 2, 0.5)$ times a row $(10, 20, 30)$, it takes $3 + 3 = 6$ numbers instead of 9.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> In $h = Wx + (\alpha / r)\, B A x$, which matrices are trained?</summary>

Only $A$ and $B$. $W$ is frozen. The backward pass runs through both paths, but only the gradients of $A$ and $B$ are used for the update.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Compute the trainable parameters for a $4096 \times 4096$ matrix at $r = 16$ and the reduction.</summary>

$B$ is $4096 \times 16 = 65\,536$ and $A$ is $16 \times 4096 = 65\,536$, so 131,072 in total. Against 16,777,216 that is 0.781%, a reduction of 99.22%. The first table in the code section printed the same row.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why is $B$ set to zero and $A$ random, rather than the other way round?</summary>

With $B = 0$ the product $BA$ is zero at the start, so the model begins as exactly the pre-trained model. A random $A$ keeps the gradients of $B$ non-zero, so training can start. If both were zero, neither would ever get a gradient: the gradient of each is multiplied by the other.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> With $r = 8$ and $\alpha = 16$, what is the scale, and what happens if $\alpha$ is changed to 8?</summary>

The scale is $\alpha / r = 2$. With $\alpha = 8$ it is 1, so the LoRA path contributes half as much to the output for the same $A$ and $B$.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> A company serves 50 customers, each with a task-specific fine-tune of a 7B model. Compare full fine-tuning with LoRA for storage and serving.</summary>

Full fine-tuning gives 50 copies of 7 billion parameters, 50 times the base size, and each needs its own GPU memory when served. LoRA keeps one frozen base and 50 small adapter files. Each file is a fraction of a percent of the base, as the 4096 case showed (0.39% at $r = 8$ per matrix). A request picks its adapter, or the adapter is merged for a customer with heavy traffic. The cost to check before adopting this is quality: LoRA is reported to match full fine-tuning on many tasks, but test it on your own data.

</details>

## Go deeper

These come from the course reference list. They were not opened again for this chapter, so check each before you cite it.

- "LoRA: Low-Rank Adaptation of Large Language Models", the original paper, for the argument about rank and the choice of alpha.
- The Hugging Face PEFT documentation on LoRA, at huggingface.co/docs/peft/main/package_reference/lora, for the configuration options used above.
- The Lightning AI tutorial on LoRA for LLMs and Sebastian Raschka's article on practical tips for finetuning LLMs, both listed in the course references.
- "Hands-On Large Language Models" by Jay Alammar and Maarten Grootendorst, chapter 12, and "Speech and Language Processing" by Daniel Jurafsky and James Martin, chapters 7 and 10.

## Check yourself

- I can write the LoRA forward pass and say which matrices are frozen and which are trained.
- I can find the rank of a small matrix by looking at its rows.
- I can compute the trainable parameters of LoRA for a given size and rank.
- I can explain why $B$ starts at zero and what happens to the output at step 0.
- I can say what $\alpha / r$ does and how it differs from the learning rate.
- I can explain how one base model serves many tasks with swappable adapters.

## Where to go next

The next session shrinks the frozen base with quantisation and then combines models, starting with [QLoRA and model merging](/docs/bits/llm-for-gen-ai/session-4/qlora-and-model-merging). For the adapter idea LoRA builds on, go back to [PEFT and adapters](/docs/bits/llm-for-gen-ai/session-3/peft-and-adapters).
