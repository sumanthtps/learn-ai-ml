---
id: bits-llm-peft-adapters
title: "Parameter-efficient fine-tuning and adapters"
sidebar_label: "3 · PEFT and adapters"
sidebar_position: 3
slug: /bits/llm-for-gen-ai/session-3/peft-and-adapters
description: "Why full fine-tuning does not scale, the three families of parameter-efficient fine-tuning (addition, selective, reparameterisation), and how a bottleneck adapter of 1024 to 24 to 1024 trains 49,152 parameters instead of 1,048,576."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS AIMLCZG536, Module 2 (Pre-training and fine-tuning)

**In one line.** Full fine-tuning copies and updates every weight of a huge model, so we freeze the model and train a small set of extra or chosen parameters instead; the adapter is the simplest way to see how.

:::tip Before you start

- What full fine-tuning is and how instruction data is built ([Types of fine-tuning](/docs/bits/llm-for-gen-ai/session-3/fine-tuning-types) and [Instruction fine-tuning](/docs/bits/llm-for-gen-ai/session-3/instruction-fine-tuning)).
- The shape of a transformer block: attention, fully connected layer, skip connection, layer normalisation.
- A fully connected layer is a weight matrix multiplied by the input, and the parameters are the numbers in that matrix.

Reading time: about 30 minutes. After this chapter you can:

- name the three PEFT families and give one technique for each;
- draw where a bottleneck adapter sits inside a transformer block and say which parts are frozen;
- count the parameters of an adapter by hand and compare them with the layer it sits next to.

:::

## In 30 seconds

Imagine a restaurant with a huge, perfect recipe book. A new customer wants the dishes a little spicier. You do not reprint the whole book for every customer. You clip a small card into the right pages. Parameter-efficient fine-tuning (PEFT) does the same: the big model stays frozen, and we train only a small card of new numbers. One card per customer is cheap to store and cheap to train, while one reprinted book per customer is not. The adapter is one kind of card, a tiny two-layer network clipped into every transformer block.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| PEFT | Parameter-efficient fine-tuning: adapt a big model by training only a small subset of parameters | Train 49,152 numbers instead of 1,048,576 |
| Addition | Add new trainable modules next to frozen weights | Adapters, prompt tuning, prefix tuning |
| Selective tuning | Pick some existing parameters and train only those | Layer freezing, BitFit, diff pruning |
| Reparameterisation | Rewrite the weight update in a smaller form and train that form | LoRA (next chapter) |
| Adapter | A small trainable module inserted into a frozen transformer | Down projection, activation, up projection |
| Bottleneck | A narrow middle layer between two wide ones | 1024, then 24, then 1024 |
| Frozen | Weights that are not updated during training | The pre-trained transformer layers |
| Residual (skip) connection | The input is added back to the output of a block | $\text{Output} = \text{input} + \text{adapter}(\text{input})$ |
| Open-weight model | A model whose weights are released, so you can train it | Llama; closed services cannot be fine-tuned |

## Big picture

<Infographic
  src="/img/bits-llm/s3-s12-1.jpg"
  alt="A pre-trained model with four frozen blue blocks is changed by delta tuning in three ways: addition adds one orange trainable block, specification turns one existing block orange, and reparameterisation replaces a block by two small orange blocks"
  caption="Blue is frozen, orange is trained. Read the three rows on the right: where do the orange parts come from?"
/>

```mermaid
flowchart LR
  P["Pre-trained model<br/>all weights frozen"] --> Q{"Which small set<br/>do we train?"}
  Q -->|"new modules"| A["Addition<br/>adapters, prompt tuning,<br/>prefix tuning"]
  Q -->|"chosen existing weights"| S["Selective tuning<br/>layer freezing, BitFit,<br/>diff pruning"]
  Q -->|"a smaller form of the update"| R["Reparameterisation<br/>LoRA"]
  A --> F["Small trainable part,<br/>same big frozen part"]
  S --> F
  R --> F
```

## The idea in plain words

A fine-tuned model is the same size as the model it started from. If you fine-tune a 405-billion-parameter model fully, you update and store 405 billion numbers for every task. Two bills arrive. The first is training: the weights, their gradients and the optimiser state must fit in GPU memory. The second is serving: ten tasks mean ten full copies of the model.

PEFT attacks both bills with one move. Keep the pre-trained weights frozen and train a small set of parameters. The trained part is tiny, so it fits on modest hardware and is stored as a small file next to one shared copy of the big model.

## Worked example, step by step

Take one fully connected layer of a transformer with 1,024 inputs and 1,024 outputs, and a bottleneck adapter with 24 nodes in the middle.

1. The layer is a $1024 \times 1024$ weight matrix. Training it directly means updating $1024 \times 1024 = 1\,048\,576$ numbers.
2. The adapter first shrinks the vector from 1,024 to 24 numbers. This is a $1024 \times 24$ matrix: 24,576 numbers.
3. A nonlinear activation, for example ReLU (keep positive numbers, turn negatives into 0), acts on the 24 numbers. It has no parameters.
4. The adapter then expands 24 numbers back to 1,024. This is a $24 \times 1024$ matrix: 24,576 numbers.
5. Add the two matrices: $24\,576 + 24\,576 = 49\,152$ trainable numbers.
6. Compare: $49\,152 / 1\,048\,576 = 0.0469$, about 4.7%, or 21.3 times fewer.

Now the residual connection with tiny numbers. Let the input be $x = (1, 2, 3, 4)$ and let the adapter produce $(2, -2, 1, 0)$ from it.

7. $\text{Output} = \text{input} + \text{adapter}(\text{input}) = (1 + 2,\ 2 - 2,\ 3 + 1,\ 4 + 0) = (3, 0, 4, 4)$.
8. If the adapter produced all zeros, the output would be $(1, 2, 3, 4)$: the block would pass the input through unchanged.

In words: the adapter learns a small correction that is added to what the frozen model already computes, and its width $m$ sets how many numbers it can use to describe that correction.

## Why full fine-tuning is infeasible

- Nobody does full fine-tuning of the large models nowadays. Parameter-efficient fine-tuning is a very effective method instead.
- The reason is that a fine-tuned model has the same size as the original pre-trained model.
- Take a Llama 3 model with 405 billion parameters. To fine-tune it fully you must fine-tune all 405 billion parameters. That is huge.
- Slide 11 puts it as "GPUs don't grow on trees": as models grow, full fine-tuning becomes infeasible on consumer hardware.
- The second cost is storing and deploying a separate fine-tuned model for every downstream task, because each one is as big as the pre-trained model.

## PEFT: the name and the scope

- The answer is PEFT, parameter-efficient fine-tuning. Over time many techniques have evolved.
- Not all of them are covered. The common and popular ones are the focus here, with a short overview of the rest.
- PEFT adapts a large pre-trained model by tuning only a small subset of parameters.

## Three categories: addition, selective tuning and reparameterisation

The techniques fall into three categories.

- **Addition** means adding trainable modules. In the slide the original pre-trained weights are blue and the added part is orange. Only a few additional parameters are added, and only these are fine-tuned on the fine-tuning dataset. There are several ways to add them: prompt tuning, prefix tuning and adapters.
- **Selective tuning** means selecting a few of the parameters of the existing pre-trained model and tuning only those. The selection can be done in several ways, such as layer freezing, BitFit (train only the bias terms) and diff pruning (learn a sparse difference from the pre-trained weights).
- **Reparameterisation** means learning efficient update forms. This is LoRA, the subject of the next chapter.

```mermaid
flowchart TB
  PEFT["PEFT<br/>tune a small subset"] --> ADD["Addition<br/>add trainable modules"]
  PEFT --> SEL["Selective tuning<br/>tune chosen existing parameters"]
  PEFT --> REP["Reparameterisation<br/>learn efficient update forms"]
  ADD --> a1["Prompt tuning"]
  ADD --> a2["Prefix tuning"]
  ADD --> a3["Adapters"]
  SEL --> s1["Layer freezing"]
  SEL --> s2["BitFit"]
  SEL --> s3["Diff pruning"]
  REP --> r1["LoRA"]
```

## The overall picture: pre-train, fine-tune, then PEFT

- Start with an unlabelled text corpus. Design the architecture, train on the corpus, and you get the pre-trained language model.
- Conventional fine-tuning takes a smaller target dataset and the pre-trained model, and gives a fine-tuned model. The drawbacks of full fine-tuning were covered above.
- In PEFT you have a smaller supervised dataset, take any pre-trained language model, and update only a small set of new parameters.
- The literature has many techniques, and even LoRA has many variants. All the variants are not covered; the basic concept is, and the rest is for you to explore.

```mermaid
flowchart LR
  C["Unlabelled text corpus"] --> PT["Pre-training"]
  PT --> M["Pre-trained model"]
  M --> FT["Conventional fine-tuning<br/>all weights change"]
  D["Smaller target dataset"] --> FT
  FT --> FM["Fine-tuned model<br/>full size copy"]
  M --> PF["PEFT<br/>only a small set changes"]
  D2["Smaller supervised dataset"] --> PF
  PF --> PM["Frozen model plus<br/>small trained part"]
```

## Question: must PEFT always add parameters?

- Not always. A question from the course asked whether PEFT must always be an addition, since existing parameters could also be fine-tuned.
- That is exactly what selective tuning does: it trains existing parameters.
- Reparameterisation, LoRA, does it in a very different way, covered in the next chapter.

## Question: can any model be fine-tuned?

- No. Closed models cannot be fine-tuned. Only open-weight models, whose weights have been released, can be.
- A hosted frontier model from a vendor, whatever its name or version, is a service you call. The vendor sells the service and does not hand over the weights, so you cannot train them.

## What an adapter is, inside a transformer block

- Go back to the transformer architecture. A regular block has multi-head self-attention followed by a fully connected layer, then a skip connection, then layer normalisation, then more fully connected layers, a skip connection and layer normalisation.
- To adapt it, we add certain adapter modules into this block. Only the adapters are trained during fine-tuning, and fine-tuning is just training, so we update the weights of the adapters only.
- Slide 13 shows a regular transformer block on the left and a block with adapters in the middle. An adapter sits after the fully connected layer in each of the two sublayers, inside the skip connection.
- The slide shows a general adapter layer. Many different adapter architectures are possible.

<Infographic
  src="/img/bits-llm/s3-s13-1.jpg"
  alt="Left: a regular transformer block with multi-head self-attention, fully connected layers, two skip connections and two layer norms. Middle: the same block with a red adapter after each fully connected layer, inside the skip connections. Right: the adapter itself, a fully connected layer, a nonlinear activation and a second fully connected layer with a skip connection around them"
  caption="Find the two red adapters in the middle block, then follow the line to the adapter's inside on the right"
/>

```mermaid
flowchart TB
  X["Input"] --> MH["Multi-head self-attention<br/>frozen"]
  MH --> FC1["Fully connected layer<br/>frozen"]
  FC1 --> AD1["Adapter<br/>trained"]
  AD1 --> ADD1["Add skip connection"]
  X --> ADD1
  ADD1 --> LN1["Layer norm"]
  LN1 --> FC2["Fully connected layers<br/>frozen"]
  FC2 --> AD2["Adapter<br/>trained"]
  AD2 --> ADD2["Add skip connection"]
  LN1 --> ADD2
  ADD2 --> LN2["Layer norm"]
```

## The bottleneck adapter and its parameter count

- The adapter is also known as a bottleneck layer. The idea is to add a smaller set of parameters that can learn the fine-tuned patterns of the fine-tuning dataset.
- We avoid full fine-tuning because the parameter count becomes very large.
- The adapter has a first fully connected layer, called the **down projection**; then a nonlinear activation; then another fully connected layer, called the **up projection**. Adapters are, in effect, a multi-layer perceptron (MLP, a network of fully connected layers), which you know from neural networks.
- Picture a classical network with an input, one hidden layer and an output. The input comes from the transformer's fully connected layer, say 1,024 nodes. The bottleneck layer has only 24 nodes. That is the down projection, 1,024 to 24.
- The up projection converts the 24 nodes back to 1,024. In between sits a nonlinear activation, for example ReLU; any activation function can go there.
- The advantage: without the adapter, you would update the whole fully connected layer, $1024 \times 1024$ parameters. With the bottleneck adapter and its residual connection (a standard skip connection) you update only the adapter.
- In matrix terms the input goes through a $1024 \times 24$ matrix and the output through a $24 \times 1024$ matrix. Just two layers, so only 49,152 parameters are updated, compared with 1,048,576 without the adapter.
- That is why it is called a bottleneck adapter: it reduces the size of the network whose weights you train.
- This is a general design: down projection, nonlinear activation, up projection. Implementations differ in details.
- LoRA uses this concept of adapters, which is why the literature talks about LoRA adapters.
- You are adding additional parameters on top of the pre-trained weights, but how you add them is the interesting part. It is mathematically strong, which is why LoRA-based fine-tuning performs on par with complete full fine-tuning.

:::note Correction
The adapter has 49,152 trainable weights, not "40,29,152", and the layer it sits beside is $1024 \times 1024$, not "104 into 1024". The sum is $1024 \times 24 + 24 \times 1024 = 49\,152$, which the first code block below prints. Bias vectors add $24 + 1024 = 1048$ more numbers if you include them, giving 50,200.
:::

:::note Added for this site
Because the adapter's last layer can start at zero, the whole block can start as an exact copy of the pre-trained model. The code below checks this. It is a common design choice, not something stated in the slides.
:::

## Question: the adapter picture shows two fully connected layers

- In the slide, the middle diagram shows a fully connected layer and then the adapter. The detailed adapter on the right also begins with a fully connected layer. Are there two consecutive fully connected layers?
- The transformer's own fully connected layer is the original and is untouched. The adapter is an additional module with its own layers. This is the adapter design; only the dimensions matter: 1,024 to 24 (down projection) and 24 to 1,024 (up projection).

## Question: does adding an adapter change the transformer's parameters?

- When the 1,024-node input enters the adapter and a 1,024-node output leaves it, how does the bottleneck change the total parameters? The adapter does not change any parameter of the traditional transformer. Those layers are frozen.
- Only the adapter, the red part in the slide, is fine-tuned. All other blocks are frozen.
- So the adapter learns the task-specific patterns.

## Question: who chose 24 nodes?

- The 24 is an example. The width of the bottleneck is a design choice, and the right value depends on the model and the task.
- A wider bottleneck means more trainable parameters and more room to learn; a narrower one means fewer parameters. The table in the first code block shows how the count grows with the width.

## Question: is the nonlinear activation the bottleneck?

- The activation is applied in the middle, but the bottleneck is the narrow layer of 24 nodes.
- The whole adapter is equivalent to a one-hidden-layer neural network: an input, a hidden layer and an output, an MLP.
- In neural network language the adapter is an MLP. In matrix language it is a down projection followed by an up projection.

## Code you can run

The three blocks use torch 2.15.0, transformers 5.23.0 and peft 0.21.3 on CPU, with random weights built from a small configuration, so nothing is downloaded. They ran on 2026-11-15 and each takes seconds.

First we reproduce the hand count of the worked example, and show how the adapter size grows with the bottleneck width.

```python
import torch
import torch.nn as nn

hidden, bottleneck = 1024, 24

full_layer = nn.Linear(hidden, hidden, bias=False)
down = nn.Linear(hidden, bottleneck, bias=False)
up = nn.Linear(bottleneck, hidden, bias=False)

count = lambda m: sum(p.numel() for p in m.parameters())
full_count = count(full_layer)
adapter_count = count(down) + count(up)
print(f"fully connected layer: {hidden} x {hidden} = {full_count:,}")
print(f"down projection: {hidden} x {bottleneck} = {count(down):,}")
print(f"up projection: {bottleneck} x {hidden} = {count(up):,}")
print(f"adapter total = {adapter_count:,}")
print(f"adapter / full = {adapter_count / full_count:.4f} ({full_count / adapter_count:.1f} times fewer)")

print()
print("bottleneck width -> adapter parameters, share of one 1024 x 1024 layer")
for m in [4, 8, 24, 64, 256, 512]:
    n = 2 * hidden * m
    print(f"  m = {m:3d}: {n:9,}  {n / full_count:7.2%}")

with_bias = nn.Sequential(nn.Linear(hidden, bottleneck), nn.ReLU(), nn.Linear(bottleneck, hidden))
print()
print(f"with the two bias vectors: {count(with_bias):,}")

torch.manual_seed(0)
x = torch.randn(2, hidden)
adapter = nn.Sequential(down, nn.ReLU(), up)
out = x + adapter(x)
print("input and output shapes:", tuple(x.shape), tuple(out.shape))
nn.init.zeros_(up.weight)
out0 = x + adapter(x)
print("with the up projection at zero, output equals input:", torch.equal(out0, x))
```

Output:

```text
fully connected layer: 1024 x 1024 = 1,048,576
down projection: 1024 x 24 = 24,576
up projection: 24 x 1024 = 24,576
adapter total = 49,152
adapter / full = 0.0469 (21.3 times fewer)

bottleneck width -> adapter parameters, share of one 1024 x 1024 layer
  m =   4:     8,192    0.78%
  m =   8:    16,384    1.56%
  m =  24:    49,152    4.69%
  m =  64:   131,072   12.50%
  m = 256:   524,288   50.00%
  m = 512: 1,048,576  100.00%

with the two bias vectors: 50,200
input and output shapes: (2, 1024) (2, 1024)
with the up projection at zero, output equals input: True
```

**Reading the output.** The totals match the hand count: $24\,576 + 24\,576 = 49\,152$, which is 4.69% of 1,048,576. The width table shows that the saving shrinks as the bottleneck widens: at $m = 512$ the adapter has exactly as many parameters as the layer it sits next to, so it saves nothing. A bottleneck is only a saving while $m$ is well below $d / 2$. The last line is the residual connection at work: with a zero up projection the block returns its input unchanged.

**Line by line.**

- `bias=False` keeps the count equal to the hand count. The with-bias line shows the real figure, 50,200, is only 2.1% larger.
- `count = lambda m: ...` adds up the number of elements in every parameter tensor of a module.
- `out = x + adapter(x)` is the residual connection: the adapter output is added to its input, so the shapes must match.
- `nn.init.zeros_(up.weight)` sets the up projection to zero, which makes the adapter output zero for any input.

Next we put adapters into a small transformer, freeze everything else, train, and check that the frozen part did not move.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
d, heads, m = 64, 4, 8


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(d, m)
        self.up = nn.Linear(m, d)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(torch.relu(self.down(x)))


class Block(nn.Module):
    def __init__(self, with_adapters):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.ad1 = Adapter() if with_adapters else nn.Identity()
        self.ad2 = Adapter() if with_adapters else nn.Identity()

    def forward(self, x):
        a, _ = self.attn(x, x, x)
        x = self.ln1(x + self.ad1(a))
        f = self.fc2(torch.relu(self.fc1(x)))
        return self.ln2(x + self.ad2(f))


model = nn.Sequential(*[Block(True) for _ in range(4)])
for name, p in model.named_parameters():
    p.requires_grad = ".ad" in name

total = sum(p.numel() for p in model.parameters())
train = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"total parameters {total:,}, trainable {train:,} ({train / total:.2%})")

frozen_before = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
x = torch.randn(8, 10, d)
target = torch.randn(8, 10, d)
base_out = model(x).detach()

opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-2)
losses = []
for step in range(30):
    loss = ((model(x) - target) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    losses.append(loss.item())
print(f"loss at step 0: {losses[0]:.4f}, at step 29: {losses[-1]:.4f}")

same = all(torch.equal(frozen_before[n], p) for n, p in model.named_parameters() if n in frozen_before)
print("frozen backbone unchanged after training:", same)
print("output moved by adapters, mean abs change:", f"{(model(x) - base_out).abs().mean().item():.4f}")
```

Output:

```text
total parameters 208,704, trainable 8,768 (4.20%)
loss at step 0: 2.0469, at step 29: 1.4489
frozen backbone unchanged after training: True
output moved by adapters, mean abs change: 0.8576
```

**Reading the output.** Four blocks with two adapters each have 8,768 trainable parameters out of 208,704, which is 4.20%. Each adapter has $64 \times 8 + 8 + 8 \times 64 + 64 = 1\,096$ numbers (weights plus biases), and 8 adapters give 8,768. The loss falls from 2.0469 to 1.4489 although 95.8% of the model never moves. The equality check prints `True`: every frozen tensor is bit-for-bit identical after training. A wrong implementation would show `False` here, for example if the optimiser had been given all parameters. The adapters moved the output by a mean absolute change of 0.8576, so a small trained part really does steer the frozen part. This is a toy regression on random data, so the numbers show the mechanism, not task quality.

**Line by line.**

- `p.requires_grad = ".ad" in name` freezes everything except the parameters whose name contains `.ad`, which are `ad1` and `ad2` in each block.
- `x + self.ad1(a)` puts the adapter inside the skip connection, as in the slide. It sits on the attention output, before layer normalisation.
- The `Adapter` class has a skip connection of its own (`x + ...`), the residual from the slide's right-hand diagram.
- `torch.optim.Adam([p for p in ... if p.requires_grad])` hands the optimiser only the trainable parameters, so no optimiser state is kept for the frozen ones. That is a memory saving on top of the parameter saving.
- `frozen_before` copies the frozen tensors first, so the equality check at the end compares the same numbers before and after.

Last, we count the trainable parameters of the three families on the same small GPT-2 style model.

```python
import torch
from transformers import GPT2Config, GPT2LMHeadModel
from peft import LoraConfig, get_peft_model

cfg = GPT2Config(n_embd=64, n_layer=2, n_head=4, vocab_size=500, n_positions=64,
                 bos_token_id=0, eos_token_id=0)


def counts(model):
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, train


def fresh():
    torch.manual_seed(0)
    return GPT2LMHeadModel(cfg)


base = fresh()
print(f"full fine-tuning: trainable {counts(base)[1]:,} of {counts(base)[0]:,}")

selective = fresh()
for name, p in selective.named_parameters():
    p.requires_grad = name.endswith(".bias")
t, k = counts(selective)
print(f"selective (biases only): trainable {k:,} of {t:,} ({k / t:.2%})")

layer_freeze = fresh()
for name, p in layer_freeze.named_parameters():
    p.requires_grad = name.startswith("transformer.h.1.")
t, k = counts(layer_freeze)
print(f"selective (last block only): trainable {k:,} of {t:,} ({k / t:.2%})")

lora = get_peft_model(fresh(), LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"], fan_in_fan_out=True))
t, k = counts(lora)
print(f"reparameterisation (LoRA r=4 on c_attn): trainable {k:,} of {t:,} ({k / t:.2%})")

added = fresh()
d, m = cfg.n_embd, 8
extra = cfg.n_layer * 2 * (2 * d * m + m + d)
t0 = counts(added)[0]
print(f"addition (2 adapters per block, m=8): trainable {extra:,}, total {t0 + extra:,} ({extra / (t0 + extra):.2%})")
```

Output:

```text
full fine-tuning: trainable 136,192 of 136,192
selective (biases only): trainable 1,472 of 136,192 (1.08%)
selective (last block only): trainable 49,984 of 136,192 (36.70%)
reparameterisation (LoRA r=4 on c_attn): trainable 2,048 of 138,240 (1.48%)
addition (2 adapters per block, m=8): trainable 4,384, total 140,576 (3.12%)
```

**Reading the output.** Every family cuts the trained part sharply, but not equally. Training only the biases touches 1.08% of the weights. Training the last block alone touches 36.70%, so "selective" says little about size: it depends on what you select. LoRA adds 2,048 parameters (1.48% of the new total). The addition row is computed from the adapter formula, $2 \text{ blocks} \times 2 \text{ adapters} \times (2 \times 64 \times 8 + 8 + 64) = 4\,384$; we did not build that model here, since the previous block already did. Parameter count is not quality: this block does not train any of these variants, so it says nothing about which one learns a task best.

**Line by line.**

- `name.endswith(".bias")` is the BitFit idea: only the bias terms are trainable.
- `name.startswith("transformer.h.1.")` is layer freezing in reverse: everything except the last block is frozen.
- `fan_in_fan_out=True` tells peft that GPT-2's `c_attn` layer stores its weight transposed, as an older-style convolution layer.
- The total for the LoRA row is larger than the others (138,240 against 136,192) because LoRA adds its new matrices next to the frozen ones.

:::warning What was not verified
Nothing here was trained on a real task. The block counts and the freeze check are exact, but the claim that adapters match full fine-tuning on quality comes from the course material and the literature, and was not tested in this chapter. The hands-on session with real models is taught in a later lab session.
:::

## Common mistakes

1. **"PEFT means adding parameters."** It feels right because the picture shows an orange block. Selective tuning adds nothing: it trains a chosen part of the existing weights. Ask "which numbers are trained?", not "what was added?".
2. **"A smaller bottleneck is always better."** Fewer parameters feel like a win. The adapter has less room to learn the task, and quality can drop. Treat the width as a setting to test, as the width table shows.
3. **"The frozen model has fewer parameters in total."** Total size does not shrink: the base is still there, and the adapter adds a little. The saving is in what you train and store per task.
4. **"Closed models can be adapted if I have enough data."** It feels like a data question. Without the weights you cannot train anything, so only open-weight models can be fine-tuned.
5. **"Without the residual connection the adapter is the same."** It looks like a detail. With the skip connection and a zero start, the block begins as the original model. Without it, a fresh adapter would damage the output before training begins.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name the three PEFT families and one technique in each.</summary>

Addition (adapters, prompt tuning, prefix tuning), selective tuning (layer freezing, BitFit, diff pruning) and reparameterisation (LoRA). The first adds new modules, the second picks existing weights, and the third rewrites the weight update in a smaller form.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> An adapter has a bottleneck of 24 between 1,024 and 1,024. How many weights does it have, ignoring biases?</summary>

$1024 \times 24$ for the down projection plus $24 \times 1024$ for the up projection: $24\,576 + 24\,576 = 49\,152$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Which parameters of the transformer change while an adapter is trained?</summary>

None of the original ones. The backbone is frozen and only the adapter parameters are updated. The second code block checks that every frozen tensor is identical after training.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> For which bottleneck width does a 1,024-wide adapter save nothing?</summary>

When $2 \times 1024 \times m$ equals $1024 \times 1024$, so $m = 512$. The table printed that row: 1,048,576, which is 100.00%. Any width below 512 saves something.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> A team has ten tasks and one 8-billion-parameter model. Compare storing ten fully fine-tuned copies with one shared base plus ten adapters.</summary>

Ten full copies mean ten times the base size. One shared base plus ten adapters means one base plus ten small files, each a fraction of a percent of the base for typical settings. The saving grows with each task you add. Serving is also simpler, because the single base stays in memory. The next chapter shows how LoRA does this with swappable adapters.

</details>

## Go deeper

These come from the course reference list. They were not opened again for this chapter, so check each one yourself before you cite it.

- "Parameter-Efficient Transfer Learning for NLP", the paper that introduced the bottleneck adapter.
- "Prefix-Tuning: Optimizing Continuous Prompts for Generation" and "The Power of Scale for Parameter-Efficient Prompt Tuning".
- "LLaMA-Adapter: Efficient Fine-Tuning of Large Language Models with Zero-Initialized Attention".
- The article on finetuning LLMs with adapters on Sebastian Raschka's magazine, which is the source of the slide's adapter picture, and the course notes "Large Language Models: Methods and Applications" (CMU), credited for the PEFT taxonomy picture.
- The Hugging Face PEFT documentation, huggingface.co/docs/peft.

## Check yourself

- I can explain in two sentences why a 405-billion-parameter model cannot be fully fine-tuned on one machine.
- I can name the three PEFT families and tell which one trains existing weights.
- I can draw a transformer block with adapters and mark what is frozen.
- I can count an adapter's parameters from its two widths and compare them with a full layer.
- I can say why only open-weight models can be fine-tuned.

## Where to go next

The next chapter shows the third family, reparameterisation, in detail: [LoRA, low-rank adaptation](/docs/bits/llm-for-gen-ai/session-3/lora). For a related look at what fine-tuning data looks like before any of this training, read [Instruction fine-tuning](/docs/bits/llm-for-gen-ai/session-3/instruction-fine-tuning).
