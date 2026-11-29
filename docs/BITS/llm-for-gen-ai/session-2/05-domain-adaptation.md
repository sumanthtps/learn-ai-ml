---
id: bits-llm-domain-adaptation
title: "Domain adaptation and continued pre-training"
sidebar_label: "5 · Domain adaptation"
sidebar_position: 5
slug: /bits/llm-for-gen-ai/session-2/domain-adaptation
description: "Three ways to build a domain LLM, how BloombergGPT and FinLLaMA mixed their data, why continued pre-training forgets, and how replay and a re-warmed learning rate stop it, with a torch experiment that measures the forgetting."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';
import BitsCptScheduleLab from '@site/src/components/viz/BitsCptScheduleLab';
import BitsReplayLab from '@site/src/components/viz/BitsReplayLab';

> **Source:** BITS AIMLCZG536, Module 2 (LLM training)

**In one line.** To make a general LLM good at finance or medicine, keep pre-training it on domain text mixed with some general text, and raise the learning rate again, or it will forget what it already knew.

:::tip Before you start

- How pre-training works: next-token prediction, cross-entropy loss and the learning-rate schedule ([Pre-training](/docs/bits/llm-for-gen-ai/session-2/pre-training-objectives)).
- How model size and token count are chosen ([Scaling laws](/docs/bits/llm-for-gen-ai/session-2/scaling-laws)).
- What a vocabulary and a tokenizer are ([Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization)).

Reading time: about 25 minutes. After this chapter you can:

- choose between regular pre-training, continued pre-training and domain pre-training from scratch for a given budget and corpus;
- compute a data mix (domain share, general share, ratio) from token counts;
- design a continued pre-training run that limits catastrophic forgetting with replay and a re-warmed schedule, and measure whether it worked.

:::

## In 30 seconds

A bank wants a model that reads earnings reports well. Training a new model from nothing costs a fortune, so the bank takes an open model and keeps training it on finance text. The danger is that the model gets better at finance and worse at everything else. Think of a doctor who spends a year reading only cardiology journals: if they stop reading anything else, they may forget the general medicine they once knew. The fix is to keep a slice of general reading in the mix, and to study at the right pace.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Domain | A field with its own vocabulary and facts | Finance, medicine, law, code |
| $D_1$, $D_2$ | $D_1$ is general pre-training data; $D_2$ is domain data | $D_1$ = web pages, $D_2$ = earnings call transcripts |
| Continued pre-training (CPT) | Keep pre-training an already trained model on new text, with the same next-token objective | Llama 3 8B trained further on 52B finance tokens |
| Domain pre-training from scratch | Start from random weights and train on D1 and D2 together | BloombergGPT |
| Catastrophic forgetting | New training overwrites what the model learned before | After finance-only training, the model can no longer answer "who is the Prime Minister of India" |
| Replay (data mixing) | Mix a share of the original general data into the new data | 25 general sequences in every 100 |
| Warm-up | Raise the learning rate from near 0 to its peak over the first steps | 0 to $3 \times 10^{-4}$ over 100 steps |
| Cosine decay | Lower the learning rate along half a cosine curve, from the peak towards 0 | $3 \times 10^{-4}$ falling to about 0 by the last step |
| Re-warm | Raise the learning rate again at the start of CPT, because pre-training ended near 0 | Back to the peak over 50 steps |
| LoRA / PEFT | Parameter-efficient fine-tuning: freeze the base weights and train small adapter matrices | Covered with fine-tuning |

<Infographic
  src="/img/bits-llm/domain-adaptation-three-ways.svg"
  alt="Three ways to get a domain LLM: regular pre-training on D1, continued pre-training on D2 plus some D1 starting from open weights, and domain pre-training from scratch on D1 and D2, with FinLLaMA and BloombergGPT as examples and three brakes on forgetting below"
  caption="Start with the middle column, the usual choice, then read the three brakes along the bottom"
/>

```mermaid
flowchart LR
  A["Regular pre-training<br/>random weights, D1 only"] --> G["General model<br/>no domain depth"]
  G --> C["Continued pre-training<br/>D2 plus some D1"]
  C --> M1["Domain model<br/>low cost"]
  S["Domain pre-training from scratch<br/>random weights, D1 + D2"] --> M2["Domain model<br/>very expensive"]
```

## The idea in plain words

A model's knowledge lives in its weights. Pre-training on D1 pushed those weights to values that predict general text well. Continued pre-training on D2 pushes them again, towards values that predict domain text well. Nothing in the loss on D2 asks the model to keep predicting D1 well, so the weights can drift away from what D1 needed.

That drift is catastrophic forgetting. There are three practical brakes. Replay keeps some D1 in every batch, so the loss itself keeps asking for general skill. A learning-rate schedule controls how far each step moves the weights. LoRA and PEFT freeze the original weights and train only small extra matrices, which forgets less but also learns less.

## Worked example, step by step

FinLLaMA's mix, done by hand. It used 52B finance tokens and 18B general tokens.

1. Total tokens: $52 + 18 = 70$B.
2. Ratio: $52 / 18 = 2.89$. So finance : general is about 2.89 : 1, which rounds to 3 : 1.
3. General share: $18 / 70 = 0.257$, or 25.7%. That is the "about 25% replay".
4. Check the rounding the other way: an exact 3 : 1 split of 70B is $70 / 4 = 17.5$B general tokens. The real 18B is close.
5. In a batch of 128 sequences with 25% replay, $128 \times 0.25 = 32$ sequences are general text and 96 are finance.

Now the learning-rate schedule, with a peak of $3 \times 10^{-4}$ and 100 warm-up steps over 1,000 steps.

6. Warm-up is a straight line: at step 49 the rate is $3 \times 10^{-4} \times (49 + 1) / 100 = 1.5 \times 10^{-4}$, half the peak.
7. Cosine decay starts at step 100. Progress is $(\text{step} - 100) / (1000 - 100)$. At step 550 progress is $450 / 900 = 0.5$, and the rate is $3 \times 10^{-4} \times 0.5 \times (1 + \cos(0.5\pi)) = 3 \times 10^{-4} \times 0.5 \times 1 = 1.5 \times 10^{-4}$.
8. At the last step progress is almost 1 and $\cos(\pi) = -1$, so the rate is almost 0.

In words: the mix is a share of tokens, and the schedule is a ramp up followed by a smooth slide down to nearly zero. Both numbers are reproduced by the code below.

<Infographic
  src="/img/bits-llm/domain-adaptation-worked-example.svg"
  alt="Steps 1 to 5 compute FinLLaMA's mix: 70B tokens, ratio 2.89 to 1, 25.7% general, 32 general sequences in a batch of 128. Steps 6 to 8 mark the schedule at step 49 and step 550 (1.5e-4) and step 999 (9.14e-10), followed by a re-warmed CPT stage"
  caption="Follow the left column top to bottom, then find steps 49, 550 and 999 on the curve"
/>

## Combine the general and the domain data, then retrain from scratch

The second way to a domain model is to combine the general dataset and the domain-specific dataset, put them together, and perform the retraining from scratch.

## Two examples: BloombergGPT and FinLLaMA

**BloombergGPT** was published in 2023. It performed domain pre-training from scratch and did not use any pre-trained model. Its size is 50 billion parameters. It used the Chinchilla scaling laws to decide the number of training tokens. It took 345 billion general tokens and 363 billion finance tokens, because it was built as a finance-specific model.

So there is no base model. It is pre-trained from scratch, and it is still called domain adaptation: the created model rests not on general knowledge alone but on general knowledge plus finance knowledge.

**FinLLaMA** was introduced in 2024. It used Llama 3 8B as its base model and continued pre-training on finance data. It used 18 billion general tokens and 52 billion finance tokens. It does not need more general data, because Llama 3 8B was already trained on general knowledge, so its domain dataset is very small by comparison.

When it continued pre-training, FinLLaMA mixed finance tokens and general tokens at 3 to 1.

| | BloombergGPT (2023) | FinLLaMA (2024) |
| --- | --- | --- |
| Starting point | Random weights, no base model | Llama 3 8B base |
| Parameters | 50B | 8B |
| Finance tokens | 363B | 52B |
| General tokens | 345B | 18B |
| Finance : general (printed below) | 1.05 : 1 | 2.89 : 1 |

:::note Correction
The lecture says BloombergGPT used "the Chinchilla loss" to decide its tokens. The paper says the model size is based on the Chinchilla scaling laws (Hoffmann et al., 2022), using their Approaches 1 and 2. It has 50.6B parameters, as listed in its Table 4. The corpus has about 709B tokens (363B finance plus 345B general, 51.27% and 48.73%), but the model saw 569B of them, about 80% of one epoch, over 139,200 steps. Opened 2026-11-08 (arXiv 2303.17564, v3). For FinLLaMA, the paper (arXiv 2408.11878, opened the same day) confirms the Llama 3 8B backbone, a 52B-token finance corpus, 18B tokens sampled from FineWeb as general data, and a finance to general mixture of about 3 to 1 chosen with the DoReMi method.
:::

## Two kinds of continued pre-training

These are two different examples that the lecture groups under continued pre-training (CPT). One starts from scratch. The other uses an already existing model: you create your own finance dataset (or any domain-specific dataset) and continue pre-training. You can build a model of this second type yourself.

:::note Correction
Strictly, continued pre-training means continuing from existing weights, as FinLLaMA did. BloombergGPT started from random weights, so it is domain pre-training from scratch.
:::

## Why include general tokens when the model already knows general text?

A reader would ask first: is "token size" the number of unique tokens? No. Unique tokens build your vocabulary. The other token sizes, in the table above, are the total token count of your dataset.

Now the main question. Llama 3 8B is already trained on general tokens and already has very good general knowledge. Why include general tokens when performing domain adaptation by continued pre-training on, for example, finance data for FinLLaMA?

Two answers combine. The first: the model will mug up all the finance tokens. The second: it relates to overfitting, which you met in machine learning. The recent data you are training on gets memorised, and the model forgets the general questions. That is known as **catastrophic forgetting**.

That is the reason a data mixture is built even during continued pre-training: some general tokens are added, so that your model does not mug up only finance data and does not forget general things, such as who is the Prime Minister of India. A simple question like that is exactly what the model would forget.

Catastrophic forgetting is also an important phenomenon during fine-tuning, so you see the same behaviour in both places.

## What happens to the weights

When a trained network learns new data, like the finance data above, the weight updates can override what it learned before. When we say the model "mugs up" the finance data, what actually happens is that the weights are being updated. The older weights, already trained, get overwritten, and sometimes the whole distribution of weight values changes.

## How to mitigate catastrophic forgetting

- **Data mixing.** This is what FinLLaMA does: it uses 25% general tokens.
- **A learning-rate schedule.** Together with the data mixing, this is used in practice.
- **LoRA and PEFT (Parameter-Efficient Fine-Tuning).** These fine-tuning techniques help reduce the effect of catastrophic forgetting. Fine-tuning comes in the next class.

## Recap: the learning-rate schedule

You know learning-rate decay. We define a learning-rate schedule for general training. In the pre-training part, we start with a smaller learning rate, then slowly warm up, increasing the rate to the maximum. That is the learning-rate warm-up.

Then we decay the learning rate slowly towards the end of training. That is the classical warm-up and decay schedule. Pre-training ends where the learning rate is very low.

Then we perform continued pre-training for domain adaptation. You can perform a re-warm-up and a re-decay, so the behaviour of the model during pre-training repeats during continued pre-training.

Towards the end of training we see a low learning rate, so the weight updates become smaller and training stabilises and converges. We want to stop where the weight updates are almost negligible. Hence every classical training run has this warm-up and decay schedule.

## Questions that come up about CPT

**Can you extend the token vocabulary during CPT?** Yes. If your existing vocabulary does not have some very specific tokens, you have to extend the vocabulary as well.

**Which components does fine-tuning affect, such as the vocabulary embedding and the model weights, and does the model become biased towards the new data?** Whichever weights are trainable get changed. The vocabulary embedding depends on the embedding matrix, so if the embedding matrix changes, the embeddings change too.

**Does CPT put a layer on top of the existing weights?** No. CPT does not add any layer. It uses the existing model and continues pre-training on a new dataset. If "layer" means a transformer layer, there is none: it is just continued pre-training on a different dataset.

**Does CPT reduce hallucination?** Hallucination is more of a test-time matter. Still, if you want to develop a domain-specific model and your general model hallucinates, continued pre-training is one way of doing it.

**What are the different types of fine-tuning?** Fine-tuning has several types, covered when fine-tuning is taught.

In continued pre-training we are not freezing the weights. Fine-tuning does different things, which come later.

## More from the course material

The sections below hold course-material content that the spoken explanation did not cover.

### Three ways to get a domain LLM

Write D1 for general pre-training data and D2 for domain data (finance, medicine, law, code and so on). There are three ways to end up with a model that knows a domain.

1. **Regular pre-training.** Start from random weights and train on D1 only. You choose your own dataset and your own architecture, using scaling laws to size it, and run the training loop on D1. Every foundation model was built this way. The result is a general model with no domain depth.
2. **Continued pre-training (CPT).** Take a model already pre-trained on D1 and keep pre-training it on D2, mixed with some D1. It is low cost and the most common choice. You take open weights and a domain corpus, which can be small, and continue. This is the realistic option for anyone who cannot pre-train from scratch.
3. **Domain pre-training from scratch.** Start from random weights and train on D1 and D2 together from the start. It is very expensive and needs a huge domain corpus, and it is rarely chosen today.

Building a domain model is where most readers will apply pre-training, and finance and healthcare are the common targets. Both finance models mix general data with domain data so general skills are not lost. CPT is the practical default. From scratch only pays off with a huge domain corpus and budget.

### The three brakes compared

| Method | Where it is used | How it works | Trade-off |
| --- | --- | --- | --- |
| LoRA / PEFT | Fine-tuning | Freeze the base weights; train only small adapter matrices | Forgets less, but also learns less new knowledge. Best for fine-tuning |
| Learning-rate schedule | In practice | Re-warm to the peak learning rate, then decay | A higher learning rate learns faster but forgets more. Pair it with replay to get both |
| Replay (data mixing) | In practice | Mix a share of the original general data into the new data | Most effective and standard. About 5% replay is often enough; FinLLaMA used about 25% |

The code section measures two of these brakes on a small model. Replay at 5% removed most of the forgetting there, which agrees with "about 5% is often enough". LoRA was not tested in this chapter.

### The recipe for the learning rate in CPT

Repeat the original schedule: re-warm the learning rate (LR) back up to its peak, then re-decay it, and add replay of general data.

- **Warm-up.** Start small and ramp up, so the first updates, made while the optimiser's statistics are still fresh and unreliable, do not destabilise training.
- **Decay (cosine).** Lower the rate gradually so the model settles into a good solution.
- **Why re-warm?** At the end of pre-training the learning rate is about 0, so the model can barely learn the new domain unless you raise it again. In the run below, the pre-training rate ends at 0.0003% of its peak.

A higher peak learning rate learns the new domain faster but forgets more. Replay of general data offsets the forgetting. Re-warm, re-decay and replay together can match retraining from scratch at a fraction of the cost.

```mermaid
flowchart LR
  W1["Warm-up"] --> D1["Cosine decay<br/>to about 0"] --> E["End of<br/>pre-training"] --> W2["Re-warm<br/>to the peak"] --> D2["Re-decay<br/>with replay"]
```

## Code you can run

All three blocks run on a laptop CPU in seconds. Versions used: Python 3 with numpy 2.5.4 and torch 2.15.0 (CPU), run on 2026-11-07.

First, the token arithmetic for both finance models, to check the ratios quoted above.

```python
import numpy as np

mixes = {
    "BloombergGPT": {"params_b": 50, "domain_b": 363, "general_b": 345},
    "FinLLaMA": {"params_b": 8, "domain_b": 52, "general_b": 18},
}
for name, m in mixes.items():
    domain, general = m["domain_b"], m["general_b"]
    total = domain + general
    print(f"{name}: total {total}B tokens")
    print(f"  domain : general = {domain / general:.2f} : 1")
    print(f"  domain share {100 * domain / total:.1f}%, general share {100 * general / total:.1f}%")
    print(f"  tokens per parameter = {total / m['params_b']:.1f}")

fin = np.array([52, 18])
print(f"an exact 3:1 split of {fin.sum()}B tokens would give {fin.sum() / 4:.1f}B general tokens")
print(f"FinLLaMA's {fin.sum()}B tokens are {fin.sum() / 15000:.2%} of a 15T-token pre-training run")
print(f"Chinchilla tokens for 50B parameters at 20 per parameter = {20 * 50}B")
print(f"BloombergGPT saw 569B of its tokens on 50.6B parameters = {569 / 50.6:.1f} tokens per parameter, {569 / 708:.0%} of the corpus")
```

Output:

```text
BloombergGPT: total 708B tokens
  domain : general = 1.05 : 1
  domain share 51.3%, general share 48.7%
  tokens per parameter = 14.2
FinLLaMA: total 70B tokens
  domain : general = 2.89 : 1
  domain share 74.3%, general share 25.7%
  tokens per parameter = 8.8
an exact 3:1 split of 70B tokens would give 17.5B general tokens
FinLLaMA's 70B tokens are 0.47% of a 15T-token pre-training run
Chinchilla tokens for 50B parameters at 20 per parameter = 1000B
BloombergGPT saw 569B of its tokens on 50.6B parameters = 11.2 tokens per parameter, 80% of the corpus
```

**Reading the output.** FinLLaMA's 52 : 18 prints as 2.89 : 1, so "about 3 : 1" is a fair rounding, and its general share is 25.7%, the "about 25%" replay. BloombergGPT is nearly half and half (1.05 : 1, 51.3% finance), a very different mix. Its 708B tokens over 50B parameters is 14.2 tokens per parameter, below the Chinchilla rule of 20 (1,000B tokens): the domain corpus, not the rule, limited the size. The paper's 569B tokens actually seen over 50.6B parameters is 11.2 per parameter, 80% of the corpus, lower still. FinLLaMA's 70B tokens are 0.47% of a 15T-token pre-training run, which is what "far fewer tokens" means. If the ratio printed above 3 for FinLLaMA, the "about 25%" replay figure would be wrong; it is not.

**Line by line.**

- `total / m['params_b']` is tokens per parameter. For BloombergGPT that is the training corpus over model size. For FinLLaMA it is only the CPT budget, not the base model's whole history, so it is not comparable with Chinchilla's 20.
- `fin.sum() / 4` splits 70 into 3 + 1 parts, the check from step 4 of the worked example.
- The 14.2 uses the corpus size from the source. How many of those tokens BloombergGPT actually trained on was not checked here.

Next, catastrophic forgetting for real, the data mixing the lecture describes. This longer, self-contained experiment pre-trains a tiny next-token model on one synthetic "language" A, continues on a second language B in five different ways, and measures the loss on A before and after.

```python
import math
import torch
import torch.nn as nn

torch.manual_seed(0)
V, CTX = 32, 3

def make_domain(lo, hi, seed):
    g = torch.Generator().manual_seed(seed)
    table = torch.full((V, V), -1e9)
    table[lo:hi, lo:hi] = 3.0 * torch.randn(hi - lo, hi - lo, generator=g)
    return table.softmax(-1), lo, hi

def sample(domain, n, seed):
    probs, lo, hi = domain
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(lo, hi, (n, 1), generator=g)
    for _ in range(CTX):
        x = torch.cat([x, torch.multinomial(probs[x[:, -1]], 1, generator=g)], 1)
    return x[:, :CTX], x[:, CTX]

A, B = make_domain(0, 20, 1), make_domain(12, 32, 2)
trainA, testA = sample(A, 20000, 10), sample(A, 4000, 11)
trainB, testB = sample(B, 20000, 20), sample(B, 4000, 21)

def make_model():
    return nn.Sequential(nn.Embedding(V, 16), nn.Flatten(), nn.Linear(16 * CTX, 64), nn.ReLU(), nn.Linear(64, V))

def loss_on(model, data):
    with torch.no_grad():
        return nn.functional.cross_entropy(model(data[0]), data[1]).item()

def lr_at(step, total, peak, warmup, schedule):
    if schedule == "flat":
        return peak
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))

def train(model, new, old, replay, steps, peak, schedule, seed):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=0.0)
    n_old = int(round(128 * replay))
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, steps, peak, 100, schedule)
        i = torch.randint(0, len(new[1]), (128 - n_old,), generator=g)
        j = torch.randint(0, len(old[1]), (n_old,), generator=g)
        x = torch.cat([new[0][i], old[0][j]])
        y = torch.cat([new[1][i], old[1][j]])
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model

def floor(domain, data):
    probs = domain[0][data[0][:, -1]]
    return -(probs * probs.clamp_min(1e-12).log()).sum(-1).mean().item()

print(f"best possible loss: A = {floor(A, testA):.3f}, B = {floor(B, testB):.3f}; uniform guess = {math.log(V):.3f}")
base = train(make_model(), trainA, trainA, 0.0, 2000, 3e-3, "cosine", 0)
print(f"after pre-training on A: loss A = {loss_on(base, testA):.3f}, loss B = {loss_on(base, testB):.3f}")
runs = [("B only, flat high LR", 0.00, 3e-3, "flat"),
        ("B only, re-warm + cosine", 0.00, 3e-3, "cosine"),
        ("B + 5% replay, re-warm + cosine", 0.05, 3e-3, "cosine"),
        ("B + 25% replay, re-warm + cosine", 0.25, 3e-3, "cosine"),
        ("B + 25% replay, low peak LR", 0.25, 3e-4, "cosine")]
for name, replay, peak, schedule in runs:
    model = make_model()
    model.load_state_dict(base.state_dict())
    train(model, trainB, trainA, replay, 2000, peak, schedule, 1)
    print(f"{name:34s} loss A = {loss_on(model, testA):.3f}  loss B = {loss_on(model, testB):.3f}")
```

Output (about 10 seconds on a laptop CPU, identical on every run):

```text
best possible loss: A = 1.115, B = 1.210; uniform guess = 3.466
after pre-training on A: loss A = 1.151, loss B = 7.932
B only, flat high LR               loss A = 6.296  loss B = 1.282
B only, re-warm + cosine           loss A = 4.856  loss B = 1.266
B + 5% replay, re-warm + cosine    loss A = 1.410  loss B = 1.270
B + 25% replay, re-warm + cosine   loss A = 1.200  loss B = 1.287
B + 25% replay, low peak LR        loss A = 1.419  loss B = 1.549
```

**Reading the output.** Lower loss is better. The best possible loss on A is 1.115, and a model guessing uniformly over 32 tokens scores 3.466. After pre-training on A, the model scores 1.151 on A, close to the best possible, and 7.932 on B, which it has never seen.

- **B only, flat high LR.** Loss on A jumps from 1.151 to 6.296. That is worse than uniform guessing: the model is now confidently wrong about A. This is catastrophic forgetting.
- **B only, re-warm + cosine.** Loss on A is 4.856. The decaying schedule makes later steps smaller, so it forgets less than a flat rate, but a schedule alone does not save the old skill.
- **5% replay.** Loss on A falls to 1.410, while B reaches 1.270, almost as good as the 1.266 without replay. Six sequences of A in every batch of 128 removed most of the damage.
- **25% replay.** Loss on A is 1.200, close to the original 1.151. B pays a little: 1.287 instead of 1.266. This is the trade-off in numbers.
- **25% replay, low peak LR ($3 \times 10^{-4}$).** B learns much worse (1.549), and A is not better protected (1.419 against 1.200). A lower rate did not buy safety here.

The surprising result is the last line. One would expect a gentler rate to forget less. With replay in the batch, a ten times smaller rate both learned B worse and kept A worse than the full rate. A plausible reading, not tested here, is that the low rate never moves far enough to fit A and B at the same time. Measure it on your own data before choosing a low rate "to be safe".

:::warning What this experiment does not show
This is a two-layer model on synthetic Markov-chain text, not an LLM. A and B share 8 of their tokens (12 to 19) and have opposite habits there, which forces interference. Real domains overlap far more, and real forgetting is milder and slower. LoRA and PEFT were not tested. Treat the numbers as an illustration of the mechanism, not as a recipe for the replay share.
:::

**Line by line.**

- `make_domain(0, 20, 1), make_domain(12, 32, 2)` builds two languages. A uses tokens 0 to 19, B uses 12 to 31, and they disagree on how to continue tokens 12 to 19.
- `table[lo:hi, lo:hi] = 3.0 * torch.randn(...)` makes each row of the transition table peaked, so the next token is fairly predictable and the best loss is low.
- `floor(...)` computes the entropy of the true next-token distribution, the lowest loss any model could reach.
- `n_old = int(round(128 * replay))` sets how many of the 128 sequences in each batch come from A. At 5% that is 6, at 25% it is 32.
- `model.load_state_dict(base.state_dict())` gives every CPT run the same starting weights, so the five rows differ only in the recipe.
- `torch.optim.AdamW(...)` is created fresh for each run, as happens when you load open weights without the original optimiser state. That fresh state is the reason warm-up exists.

Last, the learning-rate schedule recap: warm-up plus cosine decay for pre-training, then the same shape again for CPT.

```python
import numpy as np

def warmup_cosine(steps, peak, warmup, floor=0.0):
    t = np.arange(steps)
    warm = peak * (t + 1) / warmup
    progress = np.clip((t - warmup) / (steps - warmup), 0, 1)
    cosine = floor + (peak - floor) * 0.5 * (1 + np.cos(np.pi * progress))
    return np.where(t < warmup, warm, cosine)

pre = warmup_cosine(1000, 3e-4, 100)
cpt = warmup_cosine(500, 3e-4, 50)
full = np.concatenate([pre, cpt])
for step in [0, 49, 99, 100, 300, 550, 800, 999, 1000, 1024, 1049, 1200, 1499]:
    stage = "pre-training" if step < 1000 else "continued pre-training"
    print(f"step {step:5d}  {stage:24s} lr = {full[step]:.2e}")
print(f"lr at the end of pre-training is {pre[-1] / pre.max():.4%} of the peak")
print(f"mean lr over the CPT stage {cpt.mean():.2e}, without re-warming it would stay at {pre[-1]:.2e}")
```

Output:

```text
step     0  pre-training             lr = 3.00e-06
step    49  pre-training             lr = 1.50e-04
step    99  pre-training             lr = 3.00e-04
step   100  pre-training             lr = 3.00e-04
step   300  pre-training             lr = 2.65e-04
step   550  pre-training             lr = 1.50e-04
step   800  pre-training             lr = 3.51e-05
step   999  pre-training             lr = 9.14e-10
step  1000  continued pre-training   lr = 6.00e-06
step  1024  continued pre-training   lr = 1.50e-04
step  1049  continued pre-training   lr = 3.00e-04
step  1200  continued pre-training   lr = 2.25e-04
step  1499  continued pre-training   lr = 3.66e-09
lr at the end of pre-training is 0.0003% of the peak
mean lr over the CPT stage 1.51e-04, without re-warming it would stay at 9.14e-10
```

**Reading the output.** Step 49 prints $1.50 \times 10^{-4}$ and step 550 prints $1.50 \times 10^{-4}$, the two hand-computed values from the worked example. Step 999 is $9.14 \times 10^{-10}$: pre-training ends at 0.0003% of the peak. At step 1000 CPT starts and the rate climbs back to $3.00 \times 10^{-4}$ by step 1049, then decays again to $3.66 \times 10^{-9}$. Without the re-warm, CPT would run at $9.14 \times 10^{-10}$ the whole time, about 165,000 times lower than the mean CPT rate of $1.51 \times 10^{-4}$, and the model would learn almost nothing from D2. If step 1000 printed a value near $9 \times 10^{-10}$, the re-warm would be missing.

**Line by line.**

- `warm = peak * (t + 1) / warmup` is the straight-line ramp. The $+ 1$ makes step 0 a small positive rate instead of exactly 0.
- `np.clip((t - warmup) / (steps - warmup), 0, 1)` is the decay progress, 0 at the end of warm-up and 1 at the last step.
- `floor + (peak - floor) * 0.5 * (1 + np.cos(np.pi * progress))` is cosine decay. In words: the rate starts at the peak, falls slowly, then fast in the middle, then slowly again as it approaches the floor.
- `np.concatenate([pre, cpt])` glues the two schedules, which is exactly what "repeat the original schedule" means.

## Try it in the lab

Two labs, one for each brake that the code measured. Move the replay share and watch loss on A fall while loss on B barely moves, because a few old sequences in every batch keep the loss asking for the old skill. Then move the schedule controls and watch the mean CPT learning rate, because without a re-warm it stays at the tiny value pre-training ended on.

<BitsReplayLab />

**What each control does.**

- **replay share** sets the share of each batch of 128 taken from language A: 0%, 2%, 5%, 10%, 25% or 50%.
- **peak learning rate** picks the full peak, $3 \times 10^{-3}$, or the low one, $3 \times 10^{-4}$.
- **schedule** picks re-warm plus cosine decay, or a flat rate at the peak.

The lab shows real runs of the experiment above: the same model, data and seeds, rerun at six replay shares, two peaks and two schedules (24 runs). The five settings in the code's output reproduce its printed losses exactly.

**Try it yourself.**

1. Leave the defaults: 5% replay, peak $3 \times 10^{-3}$, re-warm plus cosine. Loss on A is 1.410 and loss on B is 1.270, the numbers printed above. Now set replay to 0%: loss on A jumps to 4.856. Set it to 2%: only 3 sequences in 128 come from A, and loss on A is already down to 1.622. Most of the protection comes from the first few replayed sequences.
2. Set replay to 25% and switch the peak between $3 \times 10^{-3}$ and $3 \times 10^{-4}$. At the full peak loss on A is 1.200 and loss on B 1.287; at the low peak they are 1.419 and 1.549, worse on both. Now set replay to 0% and switch again: the low peak gives 2.649 on A against 4.856. A low rate does protect a model trained without replay, but once replay is in the batch it only slows learning.
3. Set the schedule to flat with 0% replay: loss on A is 6.296, the worst row in the output. Now move replay to 5%: loss on A is 1.361, slightly better than the 1.410 with cosine, while loss on B is 1.288 against 1.270. With replay present, the schedule matters much less than the replay itself on this toy problem. This setting was not in the chapter's code; it comes from the same experiment rerun.

<BitsCptScheduleLab />

**What each control does.**

- **peak** sets the pre-training peak learning rate: $1.00 \times 10^{-4}$, $3.00 \times 10^{-4}$ or $1.00 \times 10^{-3}$.
- **warm-up** sets the pre-training warm-up length, from 10 to 500 steps.
- **re-warm for CPT** turns the CPT warm-up and decay on; unticked, CPT keeps the last pre-training rate.
- **CPT peak** sets the peak of the re-warm: $1.00 \times 10^{-4}$, $3.00 \times 10^{-4}$ or $1.00 \times 10^{-3}$.
- **CPT warm-up** sets the CPT warm-up length, from 10 to 250 steps.
- **inspect step** moves the marker along all 1,500 steps and reads the rate there.

**Try it yourself.**

1. Leave the defaults (peak $3.00 \times 10^{-4}$, warm-up 100, CPT warm-up 50). The marker at step 49 reads $1.50 \times 10^{-4}$. Move it to step 550: $1.50 \times 10^{-4}$ again, and to step 999: $9.14 \times 10^{-10}$. These are the worked example's values and the code's printed schedule.
2. Untick re-warm for CPT. The mean over CPT drops from $1.51 \times 10^{-4}$ to $9.14 \times 10^{-10}$, the same 165,000-fold gap the code printed: the model would barely move on the domain data.
3. Tick re-warm again and set the CPT peak to $1.00 \times 10^{-4}$. Step 1049 now reads $1.00 \times 10^{-4}$ and the mean over CPT is $5.02 \times 10^{-5}$, a third of the default. That is the gentler trade-off: less forgetting per step, but in the replay lab a low peak also learned B worse.

## Common mistakes

- **Calling every domain model "fine-tuned".** It feels natural because the weights start from a trained model. CPT is still pre-training: same objective, unlabelled text, no new layers. Fine-tuning comes later and usually uses labelled examples.
- **Continuing on domain text only.** The domain is what you care about, so mixing in general text feels wasteful. The experiment above shows loss on the old data going from 1.151 to 6.296 without replay. Keep at least about 5% general data and measure general skill after the run.
- **Starting CPT with the learning rate where pre-training left it.** It feels safe to "carry on". The rate ended near 0 ($9.14 \times 10^{-10}$ in the schedule above), so the model barely learns D2. Re-warm to the peak, then re-decay.
- **Choosing a low learning rate instead of replay to avoid forgetting.** Smaller steps sound safer. In the experiment, a ten times smaller rate learned B worse and still forgot more than full rate with 25% replay. Use replay as the main brake.
- **Training from scratch because the domain matters.** Owning the whole model is tempting. Unless you have a corpus in the hundreds of billions of tokens and the budget, CPT on open weights gives a domain model for a small fraction of the tokens.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> A team has an open 8B model and 20B tokens of legal text. Which of the three approaches should they use, and why?</summary>

Continued pre-training. 20B tokens is far too little to train a good model from random weights, while the open 8B model already knows general language. They should continue pre-training on the legal text mixed with some general text, re-warming the learning rate.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> FinLLaMA used 52B finance and 18B general tokens. What percentage of its CPT tokens was replay?</summary>

$18 / (52 + 18) = 18 / 70 = 25.7$%. That is the "about 25%" replay, and the ratio $52 / 18 = 2.89$ is the "about 3 : 1".

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A model finishes pre-training with a cosine schedule. You start CPT and keep its final learning rate. What happens, and what should you do?</summary>

Almost nothing is learned. The cosine schedule ends near 0 (in the printed schedule, $9.14 \times 10^{-10}$, or 0.0003% of the peak), so each update barely moves the weights. Re-warm the learning rate back to the peak over a short warm-up, decay it again, and add replay to control the extra forgetting a high rate causes.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> In the experiment, why is the loss on A after B-only training (6.296) worse than uniform guessing (3.466)?</summary>

A uniform guesser assigns probability 1/32 to every token. The forgotten model is not uncertain about A; it is confidently wrong. On the shared tokens 12 to 19 it now predicts B's continuations with high probability, so the correct A continuations get very low probability, and cross-entropy punishes confident mistakes heavily.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Why does LoRA forget less than full continued pre-training, and why is it still not the usual choice for adding a lot of domain knowledge?</summary>

LoRA freezes the base weights and trains only small adapter matrices, so the original weights that hold general knowledge cannot be overwritten, and the adapters have little capacity to drift far. The same small capacity limits how much new knowledge it can absorb. For a large domain corpus, full CPT with replay and a re-warmed schedule learns more, and the replay handles the forgetting.

</details>

## Go deeper

Sources opened on 2026-11-08 are marked; the rest are listed in the course material and were not re-opened.

- Sebastian Raschka, "Tips for LLM pretraining and evaluating reward models", magazine.sebastianraschka.com (source of the three-ways and schedule figures).
- Wu et al., "BloombergGPT: A Large Language Model for Finance", 2023 (arXiv 2303.17564, v3; opened 2026-11-08).
- Open-FinLLMs (FinLLaMA), 2024 (arXiv 2408.11878, v3; opened 2026-11-08).
- Sebastian Raschka, *Build a Large Language Model (From Scratch)*, chapters 2 and 5.
- Hoffmann et al., "Training Compute-Optimal Large Language Models" (Chinchilla), 2022.

## Check yourself

- [ ] I can explain the difference between continued pre-training and domain pre-training from scratch, and name an example of each.
- [ ] I can compute a data mix's ratio and replay share from token counts.
- [ ] I can explain catastrophic forgetting with the Prime Minister example and name three mitigations with their trade-offs.
- [ ] I can sketch a warm-up plus cosine schedule and explain why CPT re-warms it.
- [ ] I can run an experiment that measures forgetting, and read whether replay helped.

## Where to go next

- Next: [Pre-training recipes, costs and what comes out](/docs/bits/llm-for-gen-ai/session-2/pre-training-recipes)
- Related: [Scaling laws](/docs/bits/llm-for-gen-ai/session-2/scaling-laws), for how BloombergGPT's size was chosen.
