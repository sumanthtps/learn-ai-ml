---
id: bits-llm-qlora-merging
title: "QLoRA, quantisation and model merging"
sidebar_label: "1 · QLoRA and merging"
sidebar_position: 1
slug: /bits/llm-for-gen-ai/session-4/qlora-and-model-merging
description: "How storing a frozen model in 4 bits makes LoRA fit on a small GPU (NF4, double quantisation, paged optimisers), why the forward pass still runs in 16 bits, and how model merging averages fine-tuned models into one."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS AIMLCZG536, Module 2 (Pre-training and fine-tuning)

**In one line.** QLoRA keeps the frozen base model in 4 bits and trains small LoRA matrices in 16 bits on top, and model merging averages the weights of fine-tuned models into one model that costs the same to run as a single one.

:::tip Before you start

- What LoRA adds to a frozen weight matrix, and why B starts at 0 ([LoRA](/docs/bits/llm-for-gen-ai/session-3/lora)).
- Why full fine-tuning is too costly and what the PEFT families are ([PEFT and adapters](/docs/bits/llm-for-gen-ai/session-3/peft-and-adapters)).
- The three stages of a model's life: pre-training, fine-tuning and inference ([Pre-training recipes](/docs/bits/llm-for-gen-ai/session-2/pre-training-recipes)).

Reading time: about 40 minutes. After this chapter you can:

- compute the memory of a model at 32, 16, 8 and 4 bits, and the overhead of the scale constants;
- explain what NF4, double quantisation and paged optimisers each fix, and how the QLoRA forward and backward pass runs;
- merge two fine-tuned models by weight averaging, and say when it works and when it does not.

:::

## In 30 seconds

A big model is like a huge atlas that will not fit in your bag. You can photocopy every page at lower quality and the atlas now fits, and you can still find your way. That is quantisation. QLoRA keeps the low-quality atlas frozen and lets you add sticky notes (the LoRA matrices) in full quality. Only the notes change. Your computer treats memory the way a desk treats paper: when the desk is full, the pages you are not reading go into a drawer and come back when needed. That is the idea behind paged optimisers. Model merging is a different trick: two people annotated the same atlas for different trips, and you blend their notes into one atlas. You carry one book, not two.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Quantisation | Storing each number with fewer bits, so the model is smaller | FP32 (32 bits) to INT8 (8 bits) |
| Data type | The format a number is stored in; the digits are its precision in bits | FP32, FP16, BF16, INT8, NF4 |
| NF4 | 4-bit NormalFloat: 16 levels placed to suit normally distributed weights | More levels near 0, where most weights sit |
| Dequantisation | Turning the 4-bit numbers back into 16-bit numbers for a computation | Done on the fly, then discarded |
| Double quantisation | Quantising the constants that quantisation itself needs | Overhead falls from 0.5 to about 0.127 bits per weight |
| Paged optimiser | Optimiser memory that moves between GPU RAM and CPU RAM on demand | A long sequence causes a memory spike |
| Unified memory | CPU RAM and GPU RAM used together as one pool | The operating-system idea of virtual memory |
| Model merging | Combining the weights of several models that share a base | Average two models layer by layer |
| Model Soups | The paper that first showed simple linear weight averaging | Better accuracy, same inference time |
| Merge kit | A library that implements merging algorithms | Used for the community merged models |

## Big picture

```mermaid
flowchart LR
  B["Pre-trained model<br/>16-bit"] --> Q["Quantise to 4-bit NF4<br/>frozen"]
  Q --> L["Add LoRA A and B<br/>BF16, trainable"]
  L --> T["Fine-tune<br/>only A and B update"]
  T --> M["Optionally merge<br/>with other fine-tunes"]
  M --> D["One deployable model"]
```

## The idea in plain words

LoRA already shrinks what we train. The frozen base model, however, still sits in memory in 16 bits. For a 65B model that is 130 GB before any training step. QLoRA attacks that second cost. It stores the frozen weights in 4 bits, so they take a quarter of the space, and keeps the small trainable part in 16 bits so the learning stays accurate.

Merging answers a different question. After fine-tuning you may hold several models that share one base: a chat model, a code model, a maths model. Deploying all of them costs several models' worth of memory. Merging combines the weights once, and inference runs a single model.

## Worked example, step by step

First, memory by hand. A weight in FP32 takes 32 bits, which is 4 bytes. A 7B model has $7 \times 10^9$ weights.

$$\text{memory in bytes} = \frac{\text{number of weights} \times \text{bits per weight}}{8}$$

In words: multiply the number of weights by the bits each one takes, then divide by 8 to get bytes.

$$
\begin{aligned}
\text{FP32:}\quad & 7\times10^9 \times 4 = 28\times10^9 \text{ bytes} = 28\text{ GB}\\
\text{BF16:}\quad & 7\times10^9 \times 2 = 14\text{ GB}\\
\text{INT8:}\quad & 7\times10^9 \times 1 = 7\text{ GB}\\
\text{4-bit:}\quad & 7\times10^9 \times 0.5 = 3.5\text{ GB}
\end{aligned}
$$

Each halving of the bits halves the model.

Next, quantise one block of four weights to 4 bits. The weights are $0.10, -0.04, 0.02, -0.20$.

1. The largest absolute value is the scale constant we must store.

$$s = \max(|0.10|, |-0.04|, |0.02|, |-0.20|) = 0.20$$

2. Divide every weight by it, so all values fall in $[-1, 1]$.

$$\frac{w}{s} = \left(\frac{0.10}{0.20}, \frac{-0.04}{0.20}, \frac{0.02}{0.20}, \frac{-0.20}{0.20}\right) = (0.5, -0.2, 0.1, -1.0)$$

3. A 4-bit code has $2^4 = 16$ levels. Spread them evenly over $-1$ to $1$. The gap between neighbours is

$$\text{gap} = \frac{2}{15} = 0.1333, \qquad \text{level } k = -1 + k \times 0.1333$$

4. Snap each scaled weight to the nearest level.

$$
\begin{aligned}
0.5 &\to k = \tfrac{0.5+1}{0.1333} = 11.25 \to 11 \to 0.4667\\
-0.2 &\to k = 6 \to -0.2 \text{ exactly}\\
0.1 &\to k = 8.25 \to 8 \to 0.0667\\
-1.0 &\to k = 0 \to -1.0
\end{aligned}
$$

5. Multiply back by $s = 0.20$ to dequantise.

$$(0.4667, -0.2, 0.0667, -1.0) \times 0.20 = (0.0933, -0.04, 0.0133, -0.20)$$

The errors against the originals are $-0.0067$, $0$, $-0.0067$ and $0$.

In words: we keep a small integer per weight plus one scale per block, and rebuild an approximation when we need the number.

Now see why the 16-bit LoRA path still matters. Take one weight $w = 0.10$, stored as level 11 with scale $0.20$, and an input $x = 3$.

6. The exact output is $0.10 \times 3 = 0.30$. The dequantised weight is $0.0933$, so the base alone gives $0.0933 \times 3 = 0.28$.
7. The LoRA path starts at $BAx = 0$, so the layer starts at $0.28$. If training makes the LoRA path produce $BAx = 0.02$, the layer outputs $h = 0.28 + 0.02 = 0.30$.

$$h = W_{\text{dequantised}}\,x + B A x$$

In words: the 4-bit base is slightly off, and the 16-bit adapter is free to learn the correction.

Last, the scale constants. With a block of 64 weights and one FP32 scale (32 bits) per block:

$$\frac{32}{64} = 0.5 \text{ bits per weight}$$

8. Quantise those scales to 8 bits: $\frac{8}{64} = 0.125$ bits per weight.
9. The 8-bit scales need their own FP32 constants, one per 256 scales: $\frac{32}{64 \times 256} = 0.002$ bits. The total is about $0.127$ bits per weight.

```mermaid
flowchart TD
  W["Weights in a block of 64"] --> S["Find absmax = scale"]
  S --> C["Snap scaled values<br/>to 16 levels"]
  C --> I["Store 4-bit indices<br/>plus the scale"]
  I --> R["Dequantise when needed<br/>index times scale"]
```

## Recap: LoRA, then QLoRA

- Fine-tuning started in the last session with instruction fine-tuning and parameter-efficient fine-tuning, and LoRA was covered there.
- LoRA has many variants, proposed in many research papers, but the idea remains the same.
- The idea: add two trainable matrices, called the LoRA matrices. During fine-tuning, only those trainable matrices are fine-tuned.
- The maths behind it is very simple, and it was explained in the last session ([LoRA](/docs/bits/llm-for-gen-ai/session-3/lora)).
- The variant for this session is QLoRA. It is about quantisation.
- Quantisation is a topic that returns in detail in the seventh session. Here is a brief introduction, just enough to understand QLoRA.
- QLoRA is nothing but quantised LoRA.

## Quantisation and data types

- Quantisation is a very old process. It is nothing new.
- Basically, we reduce the numbers from a higher precision to a lower precision.
- With respect to LLMs, we reduce the precision of the parameters.
- Conventionally, when models were not of huge size, every number was stored in a standard data type. FP32 is one such data type: floating point 32.
- In FP32, every number is stored in 32 bits that are reserved for it.
- Because it is floating point, some of those bits are reserved for the exponent and some for the mantissa. This is how data is stored in a general computing system.
- All the training used to happen in FP32, and all the model weights were stored in FP32.
- Models kept growing, so people experimented with newer data types. The more popular ones now are BF16 and FP16.
- How these data types were developed, how the numbers are represented and how they differ is not needed in detail here.
- What does matter: when you set up any model, even only for inference, you will meet names such as FP16, BF16, FP32, INT8 and NF4. All of them are data types, and the number is the precision in bits.
- NF4 is the one QLoRA uses. In fact, the QLoRA algorithm came with this new data type. Every number is stored at 4-bit precision.
- BF16 and FP16 are the popular ones for training and inference.
- There are other versions too. If you want to quantise further, you can use other data types.

| Data type | Bits per number | Where it shows up |
| --- | --- | --- |
| FP32 | 32 | Conventional training, early models |
| FP16 | 16 | Popular for training and inference |
| BF16 | 16 | Popular for training and inference |
| INT8 | 8 | Quantising further |
| NF4 | 4 | The QLoRA data type |

:::note Added for this site
The bit split inside the 16- and 32-bit types is standard, and the class did not cover it. FP32 uses 1 sign bit, 8 exponent bits and 23 mantissa bits. FP16 uses 1, 5 and 10. BF16 uses 1, 8 and 7, so it has the same range as FP32 but coarser steps. This is why BF16 is the default for the LoRA matrices and FP16 is the fallback on GPUs without BF16 support.
:::

```mermaid
flowchart LR
  F32["FP32<br/>32 bits"] --> F16["FP16 or BF16<br/>16 bits"]
  F16 --> I8["INT8<br/>8 bits"]
  I8 --> N4["NF4<br/>4 bits"]
```

## QLoRA: LoRA on a 4-bit base model

- QLoRA is LoRA. It adds exactly what LoRA adds: trainable adapters, trainable matrices.
- The difference is that they sit on a 4-bit quantised base model.
- This is about fine-tuning. We have a pre-trained base model, and we fine-tune it on some task or data set. That model is called the base model, and it is very huge.
- For example, you may fine-tune a Llama model or a Qwen model. Each comes in variants from 0.5 billion parameters up to some 300 to 400 billion. As the model size grows, it has more capacity.
- We use only LoRA on top, and we load the base model, the one we fine-tune, in 4 bits.
- The point of the technique is hardware. With the limited hardware you have, all the weights of the model have to be stored on your system. That means the weights have to be downloaded onto the system.
- If you fine-tune an 80 GB model or a 160 GB model, memory is the problem. The infrastructure side (even to load a model and make one inference, how much memory and what kind of GPU is required) comes in a couple of sessions.
- So that is QLoRA: the weights are stored in 4 bits, but the compute happens in 16 bits.
- During the forward pass, on the fly, the 4-bit weights are dequantised into 16-bit weights, the forward pass is computed, and the intermediate results are discarded.
- The weight is still stored in 4 bits.
- The result: even with a GPU smaller than the model's weights, you can still fine-tune that model. The entire process is explained below.

Memory arithmetic from the worked example shows the gain. A 65B model needs $65\times10^9 \times 2 = 130$ GB in BF16 and about $65\times10^9 \times 0.5 = 32.5$ GB in 4 bits.

## Three ideas QLoRA introduced

QLoRA introduced a new data type, and two more techniques.

### 4-bit NormalFloat (NF4)

- The new data type is normal float 4, NF4.
- People observed that when you look at the weights, they are generally normally distributed.
- That means they are clustered in the middle, near the mean.
- With 4 bits we can represent only 16 different levels.
- QLoRA introduced a technique so that the maximum information lies in this 4-bit representation, because of the characteristics of the weights: the values the weights can take are normally distributed.
- So that is a new data type: levels placed to match a normal distribution, with more levels near zero and fewer in the tails.

```mermaid
flowchart LR
  A["Weights cluster<br/>near the mean"] --> B["16 levels only<br/>with 4 bits"]
  B --> C["Place more levels<br/>where weights are"]
  C --> D["NF4"]
```

### Double quantisation

- When we reduce the precision of a weight, say from 32 bits to 16 bits or from 16 bits to 4 bits, we cannot simply chop it. There are algorithms, and the basic ones are shown in a later session.
- Those algorithms need some constants. Using those constants, you can reduce the precision of any number. The question is how to store the constants.
- The process: all the weights are divided into blocks of 64, and a constant is computed for every block.
- With billions of parameters, the block-wise constants are also huge in number.
- So the suggestion was to quantise those constants as well. That is double quantisation.
- The experiment in the QLoRA paper (Dettmers et al.) showed that about 3 GB is saved, which is a large amount.

$$\frac{32}{64} = 0.5 \;\to\; \frac{8}{64} + \frac{32}{64\times256} \approx 0.127 \text{ bits per weight}$$

In words: one FP32 constant per 64 weights costs half a bit per weight. Storing that constant in 8 bits, with a second small set of FP32 constants, costs a little over an eighth of a bit.

### Paged optimisers

- The third concept is paged optimisers.
- Recall the virtual memory concept from an operating system. If the physical memory is not enough, we can take help from other memory, the secondary storage.
- Memory is stored in pages. Whenever a page is required, it is loaded into memory and processed. Otherwise it is kept on the disk.
- Paging is the answer. Virtual memory is the unified memory.
- In operating-system and computing language it is called virtual memory. Here it is called unified memory. The concept is becoming very popular, although it is introduced here with respect to QLoRA, which first used it this way.
- The CPU RAM and the GPU RAM can be combined for training, fine-tuning or inference. That is called unified memory.
- You will meet it again with agents and other topics. Serving engines, covered when serving comes up, also use this unified memory concept.
- GPU RAM is small compared with CPU RAM, and we can combine them.
- So QLoRA uses paged optimisers: the same paging concept, where pages of weights can be loaded and unloaded on demand.
- Paged attention, covered later, uses the same concept.

```mermaid
flowchart LR
  G["GPU RAM<br/>small, fast"] -->|"memory spike:<br/>page out"| C["CPU RAM<br/>large"]
  C -->|"needed again:<br/>page in"| G
```

:::note Added for this site
In the QLoRA paper the paged state is the optimiser state (the running averages Adam keeps for each trainable weight). It sits in CUDA unified memory, and moves to CPU RAM when GPU memory spikes, for example on a long sequence. This prevents an out-of-memory crash.
:::

## The end-to-end process

For fine-tuning, we need a base model. These are the steps.

1. The pre-trained base model is quantised first and then kept frozen. It is in NF4 format.
2. QLoRA is essentially LoRA, so there are two parts: the pre-trained weights, which are not touched during fine-tuning, and the LoRA matrices.
3. Rather than storing the pre-trained weights in 16 bits or 32 bits, whichever precision they were trained in, we load them in 4-bit precision.
4. As usual, we attach the LoRA matrices. They are initialised the LoRA way: the B matrix with zeros and the A matrix with normally distributed random numbers.
5. The LoRA matrices are kept in BF16 or FP16, which is a 16-bit precision.
6. This is neural network training, so there is a forward pass and a backward pass. The full equations are not derived here because they are complex, but the standard layer equation is that the output equals the input times the weights.
7. In the forward pass, the weights stored in 4 bits are dequantised to 16 bits for the forward-pass computation, and we get the output. We do not need to store the dequantised weights.
8. The output becomes the input to the next layer, then the next layer, and so on, because it is a computational graph.
9. That is the trick QLoRA uses: the base weights are stored in 4 bits, but the forward pass is computed in 16 bits. The 4-bit copy stays in memory, so there is a large memory saving.
10. In the backward pass it is the standard LoRA mechanism. There are no gradient updates on the pre-trained weight path, only on the LoRA path. Those are the matrices we fine-tune, and the gradient updates happen only on that path.
11. Since we are not touching the pre-trained weights in the backward pass, we do not update them. That is a very simple QLoRA mechanism.

```mermaid
flowchart LR
  X["Input x"] --> W4["W: 4-bit NF4<br/>frozen"]
  X --> A["A: BF16<br/>trainable"]
  W4 -->|"dequantise to BF16"| H["Add: h"]
  A --> Bm["B: BF16<br/>starts at 0"]
  Bm --> H
```

```mermaid
flowchart TD
  F["Forward pass<br/>dequantise W, multiply"] --> L["Loss"]
  L --> G["Backward pass<br/>gradient only for A and B"]
  G --> U["Update A and B only"]
  U --> F
```

:::note Correction
The gradient updates reach only A and B, as stated. One detail for precision: to pass the error signal back to earlier layers, the backward pass still multiplies by the frozen weights, so an implementation dequantises them again for that product. What never happens is a gradient for, or an update of, the 4-bit weights themselves.
:::

## Questions about QLoRA

**Why do we need 16 bits in the forward pass if the weights are stored in 4 bits?**

- There is a loss of precision. Any information that can be stored in 16 bits is compressed into 4 bits, so some is lost.
- This is the standard understanding of a computing system: store a number in 4 bits and in 16 bits, and the 4-bit one has lost information.
- If you do calculations with 4-bit numbers that have already lost precision, the output will not be accurate. The difference between 16 bits and 4 bits is huge.
- So the computation is kept as if the original 16-bit weights were used during the forward pass. That is why the 4 bits are converted into 16 bits.
- This is not a plain conversion. It is dequantisation: whichever algorithm quantised 16 bits to 4 bits, the reverse process gets it back.
- It is not that you chop off the trailing 4 bits or the leading 4 bits of a 16-bit number. In the binary number system you cannot do that. Going to 4 bits needs an algorithm, and going back to 16 bits needs an algorithm.
- We do it because we do not want a loss of information during the forward pass.

**So the only advantage is memory saving?**

- Yes, memory saving is the whole advantage, and it is a huge advantage. Once you understand GPU memory statistics, you will see how huge.

**Is there anything in the assignment on this?**

- The assignment covers it, and the second webinar is on fine-tuning as well as decoding techniques.
- Implementation is not difficult. From the library point of view, you do not have to write all this code.
- There is a ready library for LoRA and for QLoRA. You only have to understand the hyperparameters and play around with them. The steps of the algorithm are not coded by hand.
- That is part of the assignment. You can choose option 1A or 1B. Both assignments include fine-tuning, but there is another difference between them.

**During the forward pass the pre-trained weights are in 16 bits too, so is physical memory already assigned for them in 16 bits?**

- No. See it this way: whatever you want to do with a model, you have to load the model. Loading means the weights get loaded. Even for inference or fine-tuning, the model has to be on your machine.
- Back-propagation is the standard LoRA way. We do not touch the pre-trained weights in back-propagation, only the LoRA adapters, and those get updated.
- Only the forward pass needs the pre-trained weights for its computation, and for that we do not store them in 16 bits. They are stored in 4 bits.
- During the computation, on the fly, we run the dequantisation algorithm, convert 4 bits to 16 bits, perform the forward-pass calculations, and discard the intermediate results. We do not need them.
- Each weight is stored in 4 bits. When it is picked up for the computation, it is first converted in the code to 16 bits, and then the computation is performed. You are not storing those 16-bit values. You use some temporary memory for the computation.

**Why are the LoRA weights not quantised as well?**

- That is where you complete the updates. That is where your fine-tuning knowledge is added, inserted and corrected.
- Quantisation definitely loses precision, so we do not quantise them.
- They are also very small in number. The reason for quantising is to save memory, and these matrices are tiny compared with the pre-trained weights, which are not updated anyway.
- Back-propagation is where your learning happens. So they are initialised in full precision, whatever the original precision of the model is. 16 bits is what is generally used nowadays.

**Will quantisation and dequantisation introduce speed issues during inference?**

- This is not inference. This is fine-tuning.
- Inference is a different story: when a model is fully trained and you use it only for inference, a 4-bit quantised model still loses some information.
- Experimentally, people have seen that the loss is not that large. It is always a trade-off. If you do not have that much infrastructure or investment, you have to work within the trade-off.
- That is where you do experiments and decide how much accuracy loss is acceptable for your application. You can try it in the assignment, when you use any decoding there.

**Is QLoRA meant for edge devices or small devices?**

- No. It is for fine-tuning. Even on a normal machine, you will not be able to fine-tune a very large model.
- You do not do fine-tuning on an edge device. Fine-tuning is an extension of training: you adapt a pre-trained model to your data set and your task. On the edge device you only deploy.
- The follow-up: the bits are lowered, so is it meant for edge devices? The question is reasonable, but it is not about QLoRA.
- If you use a model at a lower quantisation in your application, that means you perform inference, and you deploy it anywhere: a mobile device, an edge device, the cloud.
- There is always a memory constraint, because memory comes at a cost, whether on an edge device, on your own GPU servers or in the cloud. So you use quantisation, and it loses some information.
- There is no reduced computation, because inference is inference. Do not merge these two things together.
- QLoRA is fine-tuning, and fine-tuning is going to take time. Time is not the issue. Memory is the issue when you fine-tune.

**If the training is already done, how do we do a forward pass and a backward pass in fine-tuning?**

- There are three stages: pre-training, fine-tuning and inference. The topic here is fine-tuning.
- Fine-tuning is a name given. Essentially, training happens. In standard neural network training we do a forward pass and a backward pass, and the same happens here. What changes is that the backward pass does not touch the base weights.
- Fine-tuning is essentially training. Whenever we do a forward pass and a backward pass, it is training. We separate the objectives and data set that we use, and that is why it is called fine-tuning. In LLMs there is no separate name like "training": there is pre-training and there is fine-tuning.
- The data set is different. It is a supervised data set, so the type of training here is supervised training. And we do not start randomly: we start from the pre-trained checkpoint.
- Continued pre-training (CPT) is different. CPT uses self-supervised data and is domain-specific. Fine-tuning uses your own supervised data set.
- With a supervised data set, you have to create the labels, whichever way: examples with labels. That is the difference between CPT and fine-tuning.
- Fine-tuning is more controlled, because you know exactly which training samples are given.
- That is why we fine-tune on our own data set. If the existing model works well on your task and data, you would not need it. We fine-tune when it does not work well for our own task or data set.
- As an extension of training, it requires resources.

```mermaid
flowchart LR
  P["Pre-training<br/>self-supervised, huge data"] --> F["Fine-tuning<br/>supervised, labelled examples"]
  P --> C["Continued pre-training<br/>self-supervised, domain data"]
  F --> I["Inference<br/>use the model"]
```

## Model merging

- Model merging was introduced with one slide. There are many algorithms for it. Anyone interested can look further.
- There is a library called MergeKit.
- On Hugging Face you will see that the community has uploaded many merged models.
- The idea: take the same base model, different versions of the same model. For example a Llama 2 chat model, a maths variant and a code variant (Code Llama). All three are 7 billion parameter models.
- You merge them together and create a new model that has all of their capabilities: chat, maths and code.
- How can you combine them? Combining models means combining their weights, and weights are numbers. Model one has all its layers with certain weights, and so does model two.
- The question is how to combine the corresponding layer weights. There are different techniques and algorithms.
- The first time it was introduced was in the Model Soups paper, which showed simple linear weight averaging, as the diagram shows.
- In the diagram, two models have the weights $0.12$ and $0.06$, each with the coefficient $0.5$. Take the average.

$$0.12 \times 0.5 + 0.06 \times 0.5 = 0.06 + 0.03 = 0.09$$

In words: rather than a simple average, we take a weighted average, so every merged weight is the linearly weighted average of the matching weights of the two models.

$$W_{\text{merged}} = \alpha\, W_1 + (1 - \alpha)\, W_2$$

In words: alpha is the coefficient given to the first model, and the rest goes to the second. At $\alpha = 0.5$ it is a plain average.

- That is a very simple way, and it was the first experiment in model merging.
- The advantage: you get one model with many capabilities together, instead of deploying individual models.
- Suppose you develop an application and want to give some of the basics of all these capabilities, not an advanced capability, in that application. Either you use three different models and deploy them all, or you use model merging.
- Libraries like MergeKit exist. On Hugging Face, search for merged models.
- The community has applied many algorithms, merged models and published them. You can go through those, understand them and try them in your experiments.

<Infographic
  src="/img/bits-llm/s3-s23-1.jpg"
  alt="Two models each have layers with weight matrices; the merged model's matrices are the alpha 0.5 weighted combination of the matching matrices, for example 0.12 and 0.06 give 0.09"
  caption="Look at the matching entries: each merged weight is the alpha-weighted mix of the matching weights"
/>

<Infographic
  src="/img/bits-llm/s3-s23-2.png"
  alt="Three 7B models, Llama 2 chat, Llemma and CodeLlama, are merged into one 7B chat, code and maths model"
  caption="Three specialists of the same size go in; one model of the same size comes out"
/>

```mermaid
flowchart LR
  M1["Chat model"] --> MG["Merge<br/>average the weights"]
  M2["Code model"] --> MG
  M3["Maths model"] --> MG
  MG --> OUT["One model<br/>same size, same latency"]
```

:::note Added for this site
The diagram shows $\alpha = 0.5$ for two models. It shows 0.08 where $0.5 \times 0.07 + 0.5 \times 0.10 = 0.085$, so it has truncated rather than rounded. Model merging is most effective when the models share the same base architecture, and often the same base checkpoint.
:::

### Questions about merging

**Is it necessary that all the models have the same number of weights and layers?**

- For linear averaging, yes. It depends on which algorithm is used, and there are many.
- If you average with a weighted average for every number, the shapes have to be the same.
- But you can come up with your own algorithm. For example, merge only the layers that are important for certain tasks. In that case it does not matter if the weight sizes differ.
- People do a lot of research on this, including layer-wise analysis.
- In the simplest sense, yes: simple weighted averaging needs the same numbers.

```mermaid
flowchart TD
  Q["Merge these models?"] --> S{"Same shapes<br/>and layers?"}
  S -->|"no"| N["Linear averaging is not possible<br/>other algorithms may merge chosen layers"]
  S -->|"yes"| P{"Same base<br/>checkpoint?"}
  P -->|"yes"| G["Merge is most likely to work"]
  P -->|"no"| R["Possible but risky<br/>test it"]
```

**This looks like multiplying matrices and adding them. Can it be done on a normal GPU, not a heavy training GPU?**

- You need to load the weights, so the question is about GPUs and what counts as normal or heavy. This can be taken up in the next class.
- A GPU has VRAM and compute capability. If you merge 7 billion parameter models, you need at least that much RAM to load those 7 billion parameters. That is all.
- You can use CPU RAM too. Ultimately we need memory, and the classical computing fundamentals still apply: to load an application and run a computation, you need good CPU RAM. The same holds for a GPU: you need good GPU RAM.
- Why do we use GPUs for AI or LLM or generative AI loads at all? The answer is parallel processing. The GPU advantage over the CPU is parallel processing.
- A short description of what GPUs are and why they are used will be given when inference starts, in the next class, along with the CPU and GPU understanding.

### Merging versus ensembling

The class returned to this at the start of the architecture module, and the exact statements are in [Attention and multi-head review](/docs/bits/llm-for-gen-ai/session-4/attention-and-multi-head-review). In short, ensembling runs every model and combines their answers, while merging combines the weights once, so one model runs. Running all models in an ensemble costs several times the compute. Merging costs one model's compute.


## Code you can run

All six blocks ran in one Python 3.12 environment with PyTorch 2.15.0 and NumPy 2.5.5, offline, on CPU, on 21 November 2026. No real 4-bit library was used (bitsandbytes needs a GPU), so the quantiser is written by hand with the same idea.

### Quantise one block by hand, in code

We reproduce steps 1 to 5 of the worked example so the code and the pencil agree.

```python
import numpy as np

block = np.array([0.10, -0.04, 0.02, -0.20])
scale = np.abs(block).max()
scaled = block / scale
levels = np.linspace(-1, 1, 16)
idx = np.abs(scaled[:, None] - levels).argmin(axis=1)
restored = levels[idx] * scale

print("scale (absmax):", scale)
print("scaled to [-1, 1]:", np.round(scaled, 4))
print("level spacing:", round(float(levels[1] - levels[0]), 4))
print("level indices:", idx)
print("restored:", np.round(restored, 4))
print("errors:", np.round(restored - block, 4))
```

Output:

```text
scale (absmax): 0.2
scaled to [-1, 1]: [ 0.5 -0.2  0.1 -1. ]
level spacing: 0.1333
level indices: [11  6  8  0]
restored: [ 0.0933 -0.04    0.0133 -0.2   ]
errors: [-0.0067  0.     -0.0067  0.    ]
```

**Reading the output.** The indices $11, 6, 8, 0$ match the hand steps. The two errors of $-0.0067$ are the rounding cost of 4 bits. A wrong implementation that forgot the scale would give indices near the middle for every weight.

**Line by line.**

- `np.abs(block).max()` is the scale. The largest weight maps exactly to level 0 or 15, so it has no error.
- `scaled[:, None] - levels` builds a 4 by 16 table of distances, and `argmin(axis=1)` picks the nearest level per weight.
- `levels[idx] * scale` is the dequantise step: index, then scale.

### Memory and scale overhead

This block prints the memory table and the double-quantisation arithmetic, so we know what fits where.

```python
params_b = {"7B": 7e9, "65B": 65e9}
bits = {"FP32": 32, "BF16": 16, "INT8": 8, "NF4 (4-bit)": 4}

for name, n in params_b.items():
    print(name)
    for fmt, b in bits.items():
        gb = n * b / 8 / 1e9
        print(f"  {fmt:12s} {gb:7.1f} GB")

block = 64
single = 32 / block
second_block = 256
double = 8 / block + 32 / (block * second_block)
print("scale overhead, bits per weight")
print("  one level (FP32 scale per 64 weights):", round(single, 3))
print("  two levels (8-bit scale, FP32 per 256 scales):", round(double, 3))
saved = (single - double) * 65e9 / 8 / 1e9
print("  saved on 65B:", round(saved, 2), "GB")

total_bits = 4 + double
print("effective bits per weight with NF4 + double quant:", round(total_bits, 3))
print("65B weights at that rate:", round(65e9 * total_bits / 8 / 1e9, 1), "GB")
```

Output:

```text
7B
  FP32             28.0 GB
  BF16             14.0 GB
  INT8              7.0 GB
  NF4 (4-bit)       3.5 GB
65B
  FP32            260.0 GB
  BF16            130.0 GB
  INT8             65.0 GB
  NF4 (4-bit)      32.5 GB
scale overhead, bits per weight
  one level (FP32 scale per 64 weights):  0.5
  two levels (8-bit scale, FP32 per 256 scales): 0.127
  saved on 65B: 3.03 GB
  effective bits per weight with NF4 + double quant: 4.127
65B weights at that rate: 33.5 GB
```

**Reading the output.** The 7B column matches the hand numbers ($28, 14, 7, 3.5$ GB). The saving of $3.03$ GB on 65B agrees with the class's "about 3 GB". The 65B model in 4 bits needs $33.5$ GB for weights alone, which leaves room inside a 48 GB card for the LoRA matrices, their optimiser state and activations. We did not measure that total, so treat the "single 48 GB GPU" claim (from the QLoRA paper) as unverified here.

**Line by line.**

- `n * b / 8 / 1e9` converts bits to bytes, then to gigabytes (10^9 bytes).
- `32 / (block * second_block)` is the cost of the second-level constants: one FP32 value shared by 64 x 256 weights.

### NF4 against an even grid

Does placing levels at normal quantiles really help? We quantise normally distributed weights with both grids, block size 64.

```python
import numpy as np
from statistics import NormalDist

rng = np.random.default_rng(0)
w = rng.normal(0, 0.02, size=64 * 4096).astype(np.float32)
blocks = w.reshape(-1, 64)

uniform = np.linspace(-1, 1, 16)

nd = NormalDist()
probs = (np.arange(16) + 0.5) / 16
q = np.array([nd.inv_cdf(float(p)) for p in probs])
nf = q / np.abs(q).max()

def quantise(blocks, levels):
    scale = np.abs(blocks).max(axis=1, keepdims=True)
    scaled = blocks / scale
    idx = np.abs(scaled[..., None] - levels).argmin(axis=-1)
    return levels[idx] * scale

for name, levels in [("uniform 16 levels", uniform), ("normal-quantile 16 levels", nf)]:
    deq = quantise(blocks, levels)
    err = deq - blocks
    print(name)
    print("  mean squared error: %.3e" % np.mean(err ** 2))
    print("  mean absolute error: %.3e" % np.mean(np.abs(err)))

print("levels near zero (normal-quantile):", np.round(nf[6:10], 3))
print("levels near zero (uniform):", np.round(uniform[6:10], 3))
print("share of weights with |w| below 1 sigma:", round(float(np.mean(np.abs(w) < 0.02)), 3))
```

Output:

```text
uniform 16 levels
  mean squared error: 4.070e-06
  mean absolute error: 1.712e-03
normal-quantile 16 levels
  mean squared error: 3.362e-06
  mean absolute error: 1.451e-03
levels near zero (normal-quantile): [-0.127 -0.042  0.042  0.127]
levels near zero (uniform): [-0.2   -0.067  0.067  0.2  ]
share of weights with |w| below 1 sigma: 0.682
```

**Reading the output.** Normal-quantile levels cut the mean squared error from $4.07\times10^{-6}$ to $3.36\times10^{-6}$, about 17 percent, and the mean absolute error from $1.71\times10^{-3}$ to $1.45\times10^{-3}$. The levels near zero are closer together ($0.042$ and $0.127$ against $0.067$ and $0.2$), which is where 68 percent of the weights fall. The gain is modest, not dramatic.

**Line by line.**

- `probs = (np.arange(16) + 0.5) / 16` takes the middle of 16 equal slices of probability, and `inv_cdf` turns each into a normal quantile.
- `q / np.abs(q).max()` rescales the levels to -1 to 1 so they fit the absmax scaling.
- The `axis=1` and `[..., None]` shapes make every block use its own scale.

:::note Added for this site
Real NF4 uses a fixed table of 16 values that also contains an exact zero. The levels above are the plain quantile midpoints, so they show the idea but are not the exact NF4 table. The data are synthetic normal weights, and real weights have heavier tails, so the gain on a real model can differ.
:::

### One QLoRA layer: frozen 4-bit base, BF16 adapters

This block builds the layer from the end-to-end process: a 4-bit frozen W, trainable A and B in BF16, B = 0 at the start, and gradients that reach only A and B.

```python
import torch

torch.manual_seed(0)
d, k, r = 8, 8, 2
W = torch.randn(d, k) * 0.2
scale = W.abs().max()
levels = torch.linspace(-1, 1, 16)
idx = (W[..., None] / scale - levels).abs().argmin(-1)
W4 = idx.to(torch.uint8)
deq = (levels[W4.long()] * scale).to(torch.bfloat16)

A = torch.nn.Parameter((torch.randn(r, k) * 0.1).to(torch.bfloat16))
B = torch.nn.Parameter(torch.zeros(d, r, dtype=torch.bfloat16))
x = torch.randn(3, k).to(torch.bfloat16)
target = torch.randn(3, d).to(torch.bfloat16)

def forward(x):
    return x @ deq.T + (x @ A.T) @ B.T

base_out = x @ deq.T
print("stored base dtype:", W4.dtype, "| LoRA dtype:", A.dtype)
print("B = 0 output equals dequantised base:", torch.equal(forward(x), base_out))
print("quantisation error of base, max abs:", float((deq.float() - W).abs().max()))

loss = ((forward(x) - target) ** 2).mean()
loss.backward()
print("grad on A (all zero while B = 0):", bool(A.grad.abs().sum() == 0))
print("grad on B nonzero:", bool(B.grad.abs().sum() > 0))
print("base has grad:", deq.requires_grad)

with torch.no_grad():
    B -= 0.1 * B.grad
    A -= 0.1 * A.grad
print("after one update, output changed:", not torch.equal(forward(x), base_out))
print("trainable:", A.numel() + B.numel(), "of", W.numel(), "base weights")
```

Output:

```text
stored base dtype: torch.uint8 | LoRA dtype: torch.bfloat16
B = 0 output equals dequantised base: True
quantisation error of base, max abs: 0.046211183071136475
grad on A (all zero while B = 0): True
grad on B nonzero: True
base has grad: False
after one update, output changed: True
trainable: 32 of 64 base weights
```

**Reading the output.** With B = 0 the adapter adds nothing, so the layer starts exactly as the (quantised) base model. At that first step the gradient on A is zero, because A's gradient passes through B, which is zero; B gets a gradient, so after one update both move and the output changes. The base has no gradient: it is frozen. The last line is a toy size: with d = k = 8 and r = 2 the adapter is half the base. At real sizes, for example $d = k = 4096$ and $r = 8$, it is $2 \times 4096 \times 8 = 65{,}536$ against $4096^2 = 16{,}777{,}216$, which is 0.39 percent (computed by hand, not run).

**Line by line.**

- `idx.to(torch.uint8)` stores one small integer per weight. We keep it in a byte for clarity; real 4-bit storage packs two per byte.
- `deq` is rebuilt from the indices on every use in a real system, then discarded. Here we build it once to keep the code short.
- `(x @ A.T) @ B.T` is B A x written for row vectors.
- `base has grad: False` is the "frozen" claim, checked.

### Merging two fine-tuned models

Finally we test merging on a small regression problem. A base model is fine-tuned on task A (output depends on the first two inputs) and, separately, on task B (the last two inputs). Then we blend the weights.

```python
import torch
from torch import nn

def make(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 1))

torch.manual_seed(1)
X = torch.randn(400, 4)
task_a = X[:, 0] * 2 + X[:, 1]
task_b = X[:, 2] * 2 - X[:, 3]
Xa, ya = X[:200], task_a[:200, None]
Xb, yb = X[200:], task_b[200:, None]

def train(model, x, y, steps=300):
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(steps):
        opt.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
    return model

def mse(model, x, y):
    with torch.no_grad():
        return float(((model(x) - y) ** 2).mean())

def blend(m1, m2, alpha):
    out = make(0)
    s1, s2 = m1.state_dict(), m2.state_dict()
    out.load_state_dict({k: alpha * s1[k] + (1 - alpha) * s2[k] for k in s1})
    return out

base = train(make(0), X[:50], (task_a + task_b)[:50, None], steps=100)
fa = make(0)
fa.load_state_dict(base.state_dict())
fa = train(fa, Xa, ya, 150)
fb = make(0)
fb.load_state_dict(base.state_dict())
fb = train(fb, Xb, yb, 150)

print("task A loss: A-model %.3f  B-model %.3f" % (mse(fa, Xa, ya), mse(fb, Xa, ya)))
print("task B loss: A-model %.3f  B-model %.3f" % (mse(fa, Xb, yb), mse(fb, Xb, yb)))
mid = blend(fa, fb, 0.5)
print("same base, alpha 0.5 merge: A %.3f  B %.3f" % (mse(mid, Xa, ya), mse(mid, Xb, yb)))

other = train(make(7), Xb, yb, 250)
bad = blend(fa, other, 0.5)
print("different init, alpha 0.5 merge: A %.3f  B %.3f" % (mse(bad, Xa, ya), mse(bad, Xb, yb)))

for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
    m = blend(fa, fb, alpha)
    print("alpha %.2f  A %.3f  B %.3f" % (alpha, mse(m, Xa, ya), mse(m, Xb, yb)))
```

Output:

```text
task A loss: A-model 0.003  B-model 10.223
task B loss: A-model 10.669  B-model 0.003
same base, alpha 0.5 merge: A 2.615  B 2.785
different init, alpha 0.5 merge: A 3.899  B 3.093
alpha 0.00  A 10.223  B 0.003
alpha 0.25  A 5.809  B 0.693
alpha 0.50  A 2.615  B 2.785
alpha 0.75  A 0.646  B 6.227
alpha 1.00  A 0.003  B 10.669
```

**Reading the output.** Each specialist scores $0.003$ on its own task and above $10$ on the other. The 50-50 merge scores $2.6$ and $2.8$: far better than the wrong specialist, but far worse than the right one ($0.003$). Sliding alpha trades one task for the other almost smoothly: the merged model is a compromise, not a model that is good at both. The two tasks here pull the weights in different directions and the network is tiny, which is the hard case for merging.

The different-initialisation merge ($3.9$ and $3.1$) is worse than the same-base merge on task A, but on task B it is not far off. We did not run enough seeds to claim that different starting points always fail. The sound reading is: merging from a shared checkpoint is the safer bet, and that is the usual advice.

**Line by line.**

- `fa.load_state_dict(base.state_dict())` starts the A specialist from the same base. This shared start is the "same base checkpoint" condition.
- `blend` builds a new model whose every tensor is $\alpha$ times the first plus $(1 - \alpha)$ times the second. That is linear weight averaging.
- `other = train(make(7), ...)` is a model with a different starting point, to test the "same checkpoint" advice.

### Linear averaging against SLERP

:::note Added for this site
The class showed only linear averaging. SLERP (spherical linear interpolation) is a merge method that community model cards list. It is here as an extra, not as class content.
:::

We compute both on two small matrices that echo the figure's values.

```python
import numpy as np

m1 = np.array([[0.12, 0.07], [0.05, 0.11]])
m2 = np.array([[0.06, 0.10], [0.13, 0.09]])
print("linear, alpha 0.5:")
print(0.5 * m1 + 0.5 * m2)

def slerp(t, a, b):
    a_flat, b_flat = a.ravel(), b.ravel()
    cos = a_flat @ b_flat / (np.linalg.norm(a_flat) * np.linalg.norm(b_flat))
    theta = np.arccos(np.clip(cos, -1, 1))
    s = np.sin(theta)
    out = (np.sin((1 - t) * theta) / s) * a_flat + (np.sin(t * theta) / s) * b_flat
    return out.reshape(a.shape), theta

mid, theta = slerp(0.5, m1, m2)
print("angle between the two weight vectors (degrees):", round(float(np.degrees(theta)), 2))
print("slerp, t 0.5:")
print(np.round(mid, 4))
print("norms: m1 %.4f  m2 %.4f  linear %.4f  slerp %.4f" % (
    np.linalg.norm(m1), np.linalg.norm(m2),
    np.linalg.norm(0.5 * m1 + 0.5 * m2), np.linalg.norm(mid)))

a = np.array([1.0, 0.0])
b = np.array([0.0, 1.0])
lin = 0.5 * a + 0.5 * b
sl, _ = slerp(0.5, a, b)
print("orthogonal unit vectors: linear norm %.4f, slerp norm %.4f" % (np.linalg.norm(lin), np.linalg.norm(sl)))
```

Output:

```text
linear, alpha 0.5:
[[0.09  0.085]
 [0.09  0.1  ]]
angle between the two weight vectors (degrees): 32.23
slerp, t 0.5:
[[0.0937 0.0885]
 [0.0937 0.1041]]
norms: m1 0.1841  m2 0.1965  linear 0.1828  slerp 0.1903
orthogonal unit vectors: linear norm 0.7071, slerp norm 1.0000
```

**Reading the output.** The linear result $0.09, 0.085, 0.09, 0.10$ matches the figure's top row ($0.09$ and $0.085$). SLERP gives slightly larger values because it follows an arc and keeps the length of the vector close to that of the inputs ($0.1903$ against $0.1828$ for linear). For unit vectors at 90 degrees the effect is stark: linear averaging shrinks the length to $0.7071$, SLERP keeps it at $1.0$. We did not test whether this helps quality on a real model, so we cannot say SLERP merges are better, only that they behave differently.

**Line by line.**

- `cos` is the angle between the two weight matrices flattened into long vectors, and `theta` is that angle.
- The two sine factors are the SLERP weights. At $t = 0.5$ they are equal, and they sum to more than 1 when the angle is large, which restores the length.
- `np.clip(cos, -1, 1)` guards against a rounding error that would make `arccos` fail.


## When it does not help

- Quantisation cuts the memory of the base, not the work: the weights are dequantised at every matrix multiplication, so a 4-bit QLoRA step can be slower than a 16-bit LoRA step on a GPU that holds the model easily. We did not time it. If the 16-bit model fits, plain LoRA is the simpler choice.
- Rounding error is real: the toy block had errors of $0.0067$ on weights of $0.02$ to $0.10$. QLoRA relies on the trainable BF16 adapters learning to compensate.
- Merging two specialists gives a compromise ($2.6$ and $2.8$ against $0.003$ in the run above), not a model that is as good as each one. It works best when the fine-tunes are small changes from the same base.
- Merging models with different architectures is not possible by linear averaging, because the weight shapes do not match.

## Common mistakes

1. **Thinking QLoRA trains a 4-bit model.** It feels right because the model is stored in 4 bits. In fact only the frozen copy is 4-bit. The trainable A and B are BF16, and the forward pass runs on dequantised weights. Say "frozen 4-bit base, 16-bit adapters".
2. **Expecting QLoRA to be faster.** It feels right because the model is smaller. It saves memory, and the dequantise step adds work. Use it when the 16-bit model does not fit. Time is not the issue in fine-tuning; memory is.
3. **Mixing up fine-tuning memory savings with inference on edge devices.** It feels right because both lower the bits. QLoRA is for fine-tuning on limited GPU memory. Deploying a quantised model to a phone is inference, a separate decision with its own accuracy trade-off.
4. **Forgetting the scale constants.** It feels right to count 4 bits per weight. With 64 weights per block and an FP32 scale, the real figure is $4 + 0.5 = 4.5$ bits, or about $4.127$ with double quantisation. Count the constants.
5. **Treating merging as an ensemble, or merging unrelated checkpoints.** It feels right because several models go in and the shapes match. An ensemble runs all of them; a merge makes one set of weights, with a possible loss on each task, as the table of alphas showed. Matching shapes only means the code runs, so start from a shared base.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> How much memory do the weights of a 7B model need in BF16 and in 4 bits?</summary>

Memory is parameters times bits divided by 8. In BF16: $7\times10^9 \times 2 = 14$ GB. In 4 bits: $7\times10^9 \times 0.5 = 3.5$ GB. Add a little for the scale constants (about $0.127$ bits per weight with double quantisation).

</details>

<details>
<summary><strong>Q2 (Easy).</strong> In QLoRA, which parts are 4-bit and which are trained?</summary>

The base weights W are stored in 4-bit NF4 and are frozen. The LoRA matrices A and B are kept in BF16 (FP16 on GPUs without BF16) and are the only trained parts. During a forward pass the 4-bit weights are dequantised to 16 bits for the matrix multiplication and then discarded.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> Why can you not just chop a 16-bit number down to 4 bits?</summary>

Dropping the leading or trailing 4 bits of a binary number gives a meaningless value. Quantisation needs an algorithm (a scale constant and a set of levels), and getting back to 16 bits needs the reverse algorithm, which is dequantisation.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why does NF4 place its levels at normal quantiles, and what did we measure?</summary>

Weights are roughly normal, so most sit near zero. Putting more levels there reduces the rounding error where most weights are. In our run on synthetic normal weights, the mean squared error fell from $4.07\times10^{-6}$ (even grid) to $3.36\times10^{-6}$ (normal quantiles), about 17 percent.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A block of 64 weights has one FP32 scale. Show that quantising the scales to 8 bits saves about 0.37 bits per weight.</summary>

One FP32 scale per 64 weights is $32/64 = 0.5$ bits per weight. With 8-bit scales it is $8/64 = 0.125$, plus about $0.002$ for the second-level FP32 constants (one per 256 scales), so $0.127$. The saving is $0.5 - 0.127 = 0.373$ bits per weight, which is $3.03$ GB on 65B weights.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Two fine-tuned models have the weights 0.12 and 0.06 at the same position. What is the merged weight at alpha = 0.5, and at alpha = 0.75 for the first model?</summary>

Merged $= \alpha \times \text{first} + (1-\alpha) \times \text{second}$. At $0.5$: $0.06 + 0.03 = 0.09$. At $0.75$: $0.75\times0.12 + 0.25\times0.06 = 0.09 + 0.015 = 0.105$.

</details>

<details>
<summary><strong>Q7 (Medium).</strong> Is QLoRA training? How does it differ from continued pre-training?</summary>

Yes. Fine-tuning is training: a forward pass and a backward pass, starting from a pre-trained checkpoint. Fine-tuning uses a supervised data set with labels. Continued pre-training uses self-supervised, domain-specific data.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Why does merging cost nothing at inference, yet an ensemble does?</summary>

A merged model is one set of weights with the same shape as each source, so one forward pass costs the same as before. An ensemble must run every member and combine the outputs, so its cost grows with the number of models. The trade-off is quality: in our toy run the 50-50 merge was much worse on each task than its specialist.

</details>

<details>
<summary><strong>Q9 (Stretch).</strong> Why is a paged optimiser needed when the base model is already in 4 bits?</summary>

The optimiser state belongs to the trainable parameters and lives next to activations and gradients. A long sequence can spike activation memory beyond what the card holds. Paging moves the optimiser state to CPU RAM at that moment, so training slows down for a step instead of crashing with out-of-memory.

</details>

## Go deeper

Titles are as given on the course slides. Exact addresses, edition details and dates were not verified for this chapter, so search for the title.

- Research papers on the course list:
  - QLORA: Efficient Finetuning of Quantized LLMs.
  - LORA: Low-Rank Adaptation of Large Language Models.
  - Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time.
- Books on the course list:
  - Hands-On Large Language Models: Language Understanding and Generation, by Jay Alammar and Maarten Grootendorst.
  - Speech and Language Processing, by Daniel Jurafsky and James H. Martin.
- Web references on the course list: the Hugging Face documentation pages on transformers training, the PEFT LoRA package reference and the TRL SFT trainer; a Lightning AI template on efficient linear model merging for LLMs, which is the source of the merging figures; and the NVIDIA NeMo QLoRA documentation, which is the source of the QLoRA diagram.

:::warning What was not verified
The claims about 3 GB saved and about 65B on one 48 GB GPU come from the QLoRA paper as relayed in the course material; only the $3.03$ GB arithmetic was recomputed here. The code uses a hand-written 4-bit quantiser, not bitsandbytes, and no real model was quantised, merged or timed. The hands-on with real libraries is covered by the assignment on fine-tuning and decoding.
:::

## Check yourself

- I can compute the memory of a model at 32, 16, 8 and 4 bits, including the scale constants.
- I can explain NF4, double quantisation and paged optimisers in one sentence each.
- I can describe which QLoRA parts are 4-bit and frozen, and which are BF16 and trained, and why the forward pass dequantises.
- I can say why fine-tuning is training and how it differs from continued pre-training.
- I can merge two models by linear averaging and say when merging is likely to work.

## Where to go next

- Next chapter: [Attention and multi-head review](/docs/bits/llm-for-gen-ai/session-4/attention-and-multi-head-review), the first step of the architecture module.
- Back to the idea QLoRA builds on: [LoRA](/docs/bits/llm-for-gen-ai/session-3/lora).
- For the other ways of making fine-tuning cheap: [PEFT and adapters](/docs/bits/llm-for-gen-ai/session-3/peft-and-adapters).
