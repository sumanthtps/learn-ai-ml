---
id: bits-llm-ram-s7-distill
title: "Knowledge distillation: teaching a small student from a large teacher"
sidebar_label: "5 · Distillation"
sidebar_position: 5
slug: /bits/llm-for-gen-ai/session-7-by-ram/distillation
description: "How a large teacher model generates prompts and answers that train a small student, the difference from speculative decoding, response and logit distillation, the step-by-step rationale example, and when to choose distillation over prompting, RAG or fine-tuning."
tags: [bits, llm-inference, distillation]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 7 · Prof. Prasad P. Ramanathan · 6 December 2026.

**In one line.** Knowledge distillation asks a large teacher many questions, records its answers, and uses those prompt and answer pairs to train a small student that is cheap to serve and behaves like the teacher on that kind of question.

:::tip Before you start

- [Speculative decoding](/docs/bits/llm-for-gen-ai/session-6-by-ram/speculation-and-paging), so that you can tell the two apart.
- Supervised fine-tuning and cross-entropy from [instruction fine-tuning](/docs/bits/llm-for-gen-ai/session-3/instruction-fine-tuning).
- Reading time: about 30 minutes. After this chapter you can:
  - explain distillation and say how it differs from speculative decoding;
  - tell response distillation from logit distillation and say which works with a closed API;
  - choose between prompting, RAG, fine-tuning and distillation from the table.

:::

:::note Source and status

- Follows the end of the class of 6 December 2026, with slides 42 to 46.
- Model compression is **outside the mid-semester syllabus**, as announced on 12 December 2026.
- The toy code uses NumPy only. Its printed numbers come from a seeded run. The sample figures of the step-by-step slide are quoted from the slide.

:::

## In 30 seconds

- A master chef writes down answers to the hundred questions customers ask most. An apprentice studies the notes and can then answer those questions alone.
- The apprentice is cheaper and faster. They are good at those questions and weak outside them.
- That is distillation: the teacher is the chef, the student is the apprentice, and the notes are the training data.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Teacher | The large, expensive model | A frontier model |
| Student | The small model trained to imitate | A model a fraction of the size |
| Response distillation | Train on the teacher's final answers | Prompt and answer pairs |
| Logit distillation | Train to match the teacher's token probabilities | Minimise KL divergence |
| Synthetic data | Data created by a model, not by people | Teacher answers |
| Rationale | The teacher's reasoning written out | Chain-of-thought text |

## Distillation, and why not to confuse it with speculative decoding

- Distillation is a very interesting technique, and **significantly different** from speculative decoding.
- Speculative decoding, in a recap:
  - a **small model** produces a draft of the output using much less compute;
  - the **large target model** checks the draft tokens;
  - where the large model disagrees, a **biased coin toss** decides whether to replace the draft token with the real one;
  - if it is replaced, everything after it is discarded, and the small model drafts again from the revised token.
- In distillation there is also a large **teacher** and a small **student**. The approach is exceptionally different.
- You ask the teacher many questions and **record the answers**. Those questions and answers train the student with **supervised learning**.
- The teacher's inputs and outputs become the **training data**. The student is also called the **distilled model**.
- You transfer the knowledge from the expensive teacher into the smaller student while keeping most of the outcomes.
- If training is reasonably accurate, the same input gives the same output from the teacher and the student, because the student was trained on it.
- The idea: a large teacher produces outputs that the student learns to mimic. The student ends up **smaller, cheaper and specialised**.
- The goal on the slide: transfer knowledge from an expensive teacher into a smaller student while retaining its capabilities.
- **Self-distillation** uses a student of the **same size** as the teacher. It can still give better performance.

<Infographic
  src="/img/bits-llm-ram-s7/kd-vs-spec.svg"
  alt="Two cards. Speculative decoding: a small model drafts, a large model checks at serving time, both stay in use, the output matches the large model. Knowledge distillation: a large teacher answers prompts, the pairs train a small student, only the student is served, the output is close but not identical."
  caption="Where to look: 1. the third line of each card: which models are in use when the system runs. 2. the last line: whether the output matches the big model exactly."
/>

<Infographic
  src="/img/bits-llm-ram-s7/s7-kd-teacher-student.png"
  alt="A large teacher neural network on the left, a knowledge-transfer box in the middle, a smaller student network on the right, with a data store feeding both."
  caption="Where to look: 1. the big network is the teacher. 2. the small one is the student. 3. the arrows through the knowledge box show the transfer."
/>

## Two flavours

### Response distillation

- The teacher **generates a dataset**. The student is **fine-tuned** on it with the normal **cross-entropy loss**.
- You do **not** need access to the logits or the attention weights. You only need to know the **input** and the **output**.
- So it **works with any teacher, including closed-form APIs**. Even if you cannot see the weights of the latest large model, you can create a set of inputs and outputs with it and train your small model in the supervised way. You are likely to reproduce the behaviour of that model **for that set of inputs and outputs**.
- Why is this useful? For **specialised tasks**, not for general-purpose conversation.
- Example: in your setting, users typically ask 100 or 200 questions. You get these answered by the large model. You train your small model to answer **only those**.
- This is the flavour that most teams actually use. It was initially popularised by **sequence-level knowledge distillation** (EMNLP, 2016).

### Logit distillation

- The classical approach, from Geoffrey Hinton, uses the **output token probabilities** (logits). Those numbers train the smaller model with an error measure such as **KL divergence**, which is similar in spirit to cross-entropy.
- It needs **access to the teacher's logits**. It is useful in research, and for creating new small base models. It **cannot be used with closed APIs**.

## The data flow

- You give **prompts** to a teacher LLM. The teacher generates **outputs**.
- The outputs are **synthetic data**. Prompts together with outputs form a **labelled dataset**: for this prompt, this output.
- That dataset drives **supervised fine-tuning**. You train the student to predict the output given the prompt.

<Infographic
  src="/img/bits-llm-ram-s7/s7-kd-synthetic.png"
  alt="Top: prompts go into a teacher LM and outputs come out. Bottom: the same prompts together with the synthetic data go into supervised fine-tuning of a student LM, trained with next-token prediction."
  caption="Where to look: 1. top row: prompts to teacher to outputs. 2. bottom row: prompts plus synthetic data feed the student. 3. the note at the right: next-token prediction."
/>

### A worked example: distilling step by step

- Suppose the teacher is a **chain-of-thought** model: it gives the **rationale** behind each answer, not only the answer.
- Task one, topic-style judging: "A person on a horse jumps over a broken-down aeroplane." Hypothesis: "A person is training his horse for a competition."
  - The teacher writes the rationale: the person could be training the horse for a competition, but this is not necessarily the case.
  - There is no strong label such as true or false. The label here is **neutral**.
- Task two: "A gentleman is carrying equipment for golf. What is he likely to have: a club, an assembly hall or a meditation centre?"
  - The rationale: the answer must be something used for golf, and of the choices only a club is. The label is **club**.
- Task three: a maths problem. Luke scored 84 points after 2 rounds of a trivia game, with the same points each round. How many points per round?
  - The rationale: 84 points in 2 rounds, so $84 / 2 = 42$. The answer is 42.
- Every time a new query arrives, the **query, the rationale and the label** become training data for the smaller model.
- The student is trained with the label **plus** the data as input to predict the output, and with the rationale **plus** the data as input to predict the rationale. It learns to predict **both** the rationale and the label.

<Infographic
  src="/img/bits-llm-ram-s7/s7-kd-step-by-step.png"
  alt="Three rows of data (premise and hypothesis, question and choices, a maths word problem) go through an LLM that produces a rationale and a label. Below, the smaller model is trained with the label prefix and the rationale prefix to produce the label and the rationale."
  caption="Where to look: 1. top: data to LLM to rationale and label. 2. bottom: the small model gets two prefixes, label and rationale, and learns both outputs."
/>

- The slide's real examples: Llama-3.2 1B and 3B were distilled from larger Llama models; the DeepSeek-R1 distilled Qwen and Llama variants; Gemma-2 2B from a larger Gemma.

## A question that fixes what runs at serving time

- In real-time inference, the **small model** is used. Yes. The teacher is only needed to create the training data.
- In speculative decoding both models run at serving time. In distillation only the student does.

## When to use which approach

- **Prompt engineering**:
  - no additional training. At best a **zero-shot** setting, or a few short examples in the prompt;
  - some added latency from a longer prompt;
  - useful for **format control** and **rapid prototyping**.
- **Retrieval-augmented generation (RAG)**:
  - some compute, not huge: the documents must be turned into vector embeddings and chunked;
  - needs a **domain document corpus**;
  - the **highest latency**: there is a retrieval step and a longer context;
  - used for **private lookup** of information from a non-public corpus.
- **Supervised fine-tuning**:
  - medium to high compute;
  - needs a good set of instruction and response pairs: about 1,000 to 100,000 samples;
  - lower latency, because prompts can be short;
  - good for standardising tone, style and task behaviour without a teacher model.
- **Distillation**:
  - **high compute**, because you must generate the data and the labels, then train on that dataset;
  - the data it needs is a large set of prompts or raw teacher logits;
  - **lowest latency** and probably lower VRAM, because the student is small;
  - use it to compress a heavy, production-proven model into an efficient small one.

| Approach | Compute and training cost | Data needed | Latency and serving | Main use |
| --- | --- | --- | --- | --- |
| Prompt engineering | Zero | A few examples in the prompt | Higher per request | Prototyping, format control |
| RAG | Low | A document corpus | Highest | Private, live knowledge |
| Supervised fine-tuning | Medium to high | $10^{3}$ to $10^{5}$ labelled pairs | Lower | Tone, style, task behaviour |
| Distillation | High | Many prompts, or raw logits | Lowest, and lower VRAM | Compress a heavy model |

## Where the topic ends

- Summary of the topic so far: the autoregressive approach in Transformers produces a **prefill** activity and a **decode** activity. Techniques exist to speed up inference.
- The GPU architecture has limits. Session 7 covered FlashAttention, the KV cache, and the model-compression techniques, quantisation and distillation.
- **Content-wise, this is the last content for the mid-semester.** The next class is revision with sample questions and problems.
- Whatever was covered is the portion for the examination: **no objective questions**, but **numericals plus conceptual questions** that test understanding of the concepts.
- Some other sections may be a little behind. Topics left out of the paper are announced separately by the course team.

## Code you can run

First a toy teacher and student. The teacher is a small network. The student is a smaller one trained only on the teacher's answers to 300 prompts.

```python
import numpy as np

rng = np.random.default_rng(0)

def net(X, W1, b1, W2, b2):
    h = np.tanh(X @ W1 + b1)
    return (h @ W2 + b2).ravel(), h

T = [rng.normal(size=(2, 32)) * 1.5, rng.normal(size=32) * 0.5, rng.normal(size=(32, 1)), 0.0]
prompts = rng.uniform(-1, 1, size=(300, 2))
logit, _ = net(prompts, *T)
answers = (logit > np.median(logit)).astype(float)

hidden = 4
W1 = rng.normal(size=(2, hidden)) * 0.5
b1 = np.zeros(hidden)
W2 = rng.normal(size=(hidden, 1)) * 0.5
b2 = 0.0
for step in range(3000):
    out, h = net(prompts, W1, b1, W2, b2)
    p = 1 / (1 + np.exp(-out))
    g = (p - answers)[:, None] / len(prompts)
    gW2 = h.T @ g
    gh = (g @ W2.T) * (1 - h ** 2)
    W1 -= 0.5 * prompts.T @ gh
    b1 -= 0.5 * gh.sum(axis=0)
    W2 -= 0.5 * gW2
    b2 -= 0.5 * float(g.sum())

def student_says(X):
    return (net(X, W1, b1, W2, b2)[0] > 0).astype(float)

def teacher_says(X):
    return (net(X, *T)[0] > np.median(logit)).astype(float)

test = rng.uniform(-1, 1, size=(5000, 2))
print("teacher parameters", T[0].size + T[1].size + T[2].size + 1)
print("student parameters", W1.size + b1.size + W2.size + 1)
print("agreement on the 300 training prompts", round(float((student_says(prompts) == answers).mean()), 3))
print("agreement on new prompts of the same kind", round(float((student_says(test) == teacher_says(test)).mean()), 3))
print("agreement on prompts of a different kind", round(float((student_says(test * 4) == teacher_says(test * 4)).mean()), 3))
```

**Reading the output.**

- The teacher has 129 parameters and the student 17.
- The student agrees with the teacher on `0.993` of the 300 training prompts and `0.993` of new prompts of the same kind.
- On prompts of a **different kind** (inputs scaled by 4, far outside the training range), agreement falls to `0.934`.
- That drop is the point: a distilled student is good on the kind of question it was trained on and weaker outside it.

**Line by line.**

- `answers` is the "recorded teacher output". Only these labels, not the teacher's weights, are used to train the student.
- The loop is plain gradient descent on cross-entropy: response distillation.
- `test * 4` makes inputs the student never saw.

Now compare the two losses on one prediction.

```python
import numpy as np

teacher = np.array([0.70, 0.20, 0.10])
student = np.array([0.50, 0.30, 0.20])

hard_label = teacher.argmax()
cross_entropy_hard = -np.log(student[hard_label])
kl = float(np.sum(teacher * np.log(teacher / student)))
print("response distillation: teacher answer is token", int(hard_label), "loss", round(float(cross_entropy_hard), 4))
print("logit distillation: KL(teacher || student)", round(kl, 4))
print("KL when student equals teacher", round(float(np.sum(teacher * np.log(teacher / teacher))), 4))
```

**Reading the output.**

- Response distillation sees only the winning token (token 0) and scores the student's probability for it: loss `0.6931`.
- Logit distillation compares the **whole distribution**: KL is `0.0851`.
- KL is `0.0` when the student matches the teacher exactly.
- Logit distillation carries more information per example, which is why it needs the teacher's logits. Closed APIs do not give them.

**Line by line.**

- `-np.log(student[hard_label])` is cross-entropy against a one-hot label.
- The KL line weights each token's log-ratio by the teacher's probability.

## Common mistakes

1. **Confusing distillation with speculative decoding.**
   - It feels right because both use a big and a small model.
   - Instead: speculative decoding keeps both at serving time and keeps the output exact. Distillation serves only the student, trained on recorded answers.
2. **Expecting the student to match the teacher everywhere.**
   - It feels right because it "learned from" the teacher.
   - Instead: it matches on the kind of inputs it was trained on. Outside them it can drift, as the toy shows.
3. **Thinking logit distillation works with any API.**
   - It feels right because responses are available.
   - Instead: it needs the teacher's logits. Response distillation works with closed APIs.
4. **Choosing distillation for a general-purpose assistant.**
   - It feels right because the student is cheap.
   - Instead: it fits a narrow, repeated set of tasks.
5. **Forgetting that distillation costs a lot up front.**
   - It feels right because the student is small.
   - Instead: generating labels and training takes real compute. The saving comes at serving time.

## Practice questions

:::note Added for this site

- The class had no quiz on this part. These questions are written for this site.

:::

<details>
<summary><strong>Q1 (Easy).</strong> Which models run when a distilled system serves a request?</summary>

- Only the small student. The teacher was needed only to produce the training data.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which flavour of distillation works with a closed API, and why?</summary>

- Response distillation: it only needs the teacher's inputs and outputs.
- Logit distillation needs the teacher's token probabilities, which closed APIs do not expose.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A company needs a model to answer the 150 most common questions from its customers, privately, at very low latency. Rank prompting, RAG, fine-tuning and distillation.</summary>

- Distillation gives the lowest latency and VRAM, and the question set is narrow. It costs compute up front.
- Fine-tuning is the next option if the 150 questions have written answers already.
- RAG adds retrieval latency and is for changing private documents.
- Prompting has no training cost, but a longer prompt on every request.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> What extra information does the "distilling step by step" example give the student?</summary>

- The teacher's **rationale** as well as the label.
- The student learns to predict both, so it is taught the reasoning and not only the answer.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> In the toy, agreement fell from 0.993 to 0.934 on inputs of a different kind. What does that tell you about how to choose the prompts?</summary>

- The prompts should cover the range of questions the student will really meet.
- Questions outside that range are where the student and teacher will disagree most.

</details>

## Go deeper

- The slides cite the *Distilling step-by-step* paper and the sequence-level knowledge distillation paper. They were not re-opened for this page.

## Check yourself

- I can explain distillation in two sentences and say how it differs from speculative decoding.
- I can say why response distillation works with closed APIs and logit distillation does not.
- I can pick between prompting, RAG, fine-tuning and distillation from the table.

## Where to go next

- Next: the [Session 7 cheatsheet](/docs/bits/llm-for-gen-ai/session-7-by-ram/cheatsheet).
- Then: [Session 8, the revision class](/docs/bits/llm-for-gen-ai/session-8-by-ram/before-you-start).
