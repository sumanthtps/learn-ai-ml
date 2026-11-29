---
id: bits-llm-pre-training-recipes
title: "Pre-training recipes, costs and what comes out"
sidebar_label: "6 · Recipes, costs, base model"
sidebar_position: 6
slug: /bits/llm-for-gen-ai/session-2/pre-training-recipes
description: "How Llama 3, Qwen3, Gemma 2 and DeepSeek-V3 were pre-trained, what a run costs with C = 6ND, whether emergent abilities are real or a metric mirage, and why pre-training ends with a base model rather than an assistant."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';
import BitsMirageLab from '@site/src/components/viz/BitsMirageLab';

> **Source:** BITS AIMLCZG536, Module 2 (LLM training)

**In one line.** Every modern LLM is pre-trained with the same next-token objective; what differs is the data, the stages and the efficiency tricks, and what comes out is a base model that continues text rather than an assistant that answers.

:::tip Before you start

- Next-token prediction, data mixing and annealing ([Pre-training data](/docs/bits/llm-for-gen-ai/session-2/pre-training-data)).
- The compute formula $C = 6ND$ and tokens per parameter ([Scaling laws](/docs/bits/llm-for-gen-ai/session-2/scaling-laws)).
- Continued pre-training and the learning-rate schedule ([Domain adaptation](/docs/bits/llm-for-gen-ai/session-2/domain-adaptation)).
- What a Mixture-of-Experts model is ([Pre-training objectives and architecture families](/docs/bits/llm-for-gen-ai/session-2/pre-training-objectives)).

Reading time: about 30 minutes. After this chapter you can:

- read a lab's pre-training recipe and place each step in the checklist (filtering, synthetic data, mixing, long context, annealing, distillation, efficiency);
- estimate the compute and GPU-hours of a run from its active parameters and tokens;
- explain why an "emergent" jump can be an artefact of an all-or-nothing metric, and why a base model answers a question with more questions.

:::

## In 30 seconds

Four cooks bake the same kind of bread with the same oven. What makes the loaves different is the flour they choose, how they sift it, and the order and temperature of the stages. Modern LLM labs are the same: all of them train on next-token prediction, and the recipes differ in data, staging and efficiency. A big run costs tens of millions of GPU-hours, so labs use small cheap models to clean the data for the big one. And what comes out of the oven is a base model: ask it "What is the capital of France?" and it may reply with "What is the capital of Germany?".

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Recipe | The full set of data and training choices for a pre-training run | Filter, mix, three stages, anneal |
| Synthetic data | Training text written by an earlier model | Qwen2.5-Math writes worked maths problems |
| Model-as-judge filtering | A strong model labels a sample of documents; cheap classifiers learn those labels and score everything | Llama 2 labels a sample, fastText scores the web |
| Annealing | Decay the learning rate to 0 at the end while upsampling the best data | Llama 3's final 40M tokens |
| Knowledge distillation | A small model learns from a big teacher model's outputs | Gemma 2 2B and 9B learn from a larger teacher |
| Active parameters | The parameters actually used for one token; in a Mixture-of-Experts (MoE) model, fewer than the total | DeepSeek-V3: 37B active of 671B |
| GPU-hours | Number of GPUs times hours they ran | 2,048 GPUs for 57 days is about 2.8M |
| Emergent ability | An ability that smaller models lack and larger models have | Multi-digit arithmetic appearing at a large scale |
| Base model | The model straight out of pre-training; it continues text | Qwen3-8B-Base |
| Instruct model | A base model after post-training to follow instructions | Meta-Llama-3.1-8B-Instruct |

<Infographic
  src="/img/bits-llm/recipes-pipeline.svg"
  alt="Pre-training as a production line: raw data is filtered, mixed and staged, annealed and becomes a base model, then post-training makes an instruct model; earlier models extract PDF text, label documents for the filter and write synthetic data; a table compares the three stages of Llama 3 405B and Qwen3"
  caption="Read the middle row left to right, then see which earlier model feeds each step from the top band"
/>

```mermaid
flowchart LR
  D["Raw data"] --> F["Filter, de-duplicate,<br/>judge-model scoring"]
  F --> M["Mix and stage<br/>general, reasoning, long context"]
  M --> A["Anneal<br/>LR to 0, best data"]
  A --> B["Base model"]
  B --> P["Post-training<br/>instruct model"]
```

## The idea in plain words

Pre-training is now a production line, not a single training run. Earlier models help at every step: they extract text from PDFs, write synthetic textbooks, and label which documents are worth keeping. The model being trained still learns only one thing, predicting the next token, but it is fed a carefully staged diet.

The cost of that line is set by one product: active parameters times tokens. A dense 405B model pays for all 405B parameters on every token. A Mixture-of-Experts model with 37B active pays for 37B, even though it stores 671B. That difference is why two models of similar total size can differ by more than ten times in compute.

## Worked example, step by step

Compute with $C = 6 \times N \times D$, where $C$ is training compute in floating-point operations (FLOPs), $N$ is active parameters and $D$ is training tokens.

1. Llama 3.1 405B: $N = 405 \times 10^9$, $D = 15.6 \times 10^{12}$. First $6 \times 405 = 2{,}430$. Then $2{,}430 \times 15.6 = 37{,}908$. So $C = 37{,}908 \times 10^{21} = 3.79 \times 10^{25}$ FLOPs.
2. DeepSeek-V3: $N = 37 \times 10^9$ active, $D = 14.8 \times 10^{12}$. First $6 \times 37 = 222$. Then $222 \times 14.8 = 3{,}285.6$. So $C = 3.29 \times 10^{24}$ FLOPs.
3. Ratio: $3.79 \times 10^{25} / (3.29 \times 10^{24}) = 11.5$. Llama 3.1 405B used about 11.5 times the compute.
4. If DeepSeek-V3 used all 671B parameters per token: $6 \times 671 \times 14.8 = 59{,}584.8$, so $5.96 \times 10^{25}$ FLOPs, 18.1 times its real cost.

In words: compute is six times the active parameters times the tokens, so halving either halves the bill.

Now the metric mirage, by hand. A model gets each token of a 10-token answer right with probability p, and exact match needs all 10.

5. $p = 0.5$: exact match $= 0.5^{10} = 0.001$, so about 1 in 1,000.
6. $p = 0.9$: exact match $= 0.9^{10} = 0.349$.
7. $p = 0.98$: exact match $= 0.98^{10} = 0.817$.

In words: a per-token accuracy that rises steadily turns into an exact-match score that sits near zero and then shoots up.

<Infographic
  src="/img/bits-llm/recipes-worked-example.svg"
  alt="Steps 1 to 4 compute C = 6ND: 3.79e25 FLOPs for Llama 3.1 405B, 3.29e24 for DeepSeek-V3, a ratio of 11.5, and 5.96e25 if all 671B parameters were active. Steps 5 to 7 compare per-token accuracy 0.5, 0.9 and 0.98 with exact match 0.001, 0.349 and 0.817"
  caption="On the right, compare each blue bar with the orange bar under it: the gap is the mirage"
/>

## Continued pre-training does not freeze the weights

In continued pre-training we are not freezing the weights. Fine-tuning does different things, which come later.

## Comparing modern pre-training recipes

This table compares different criteria of modern pre-training. For example, synthetic data was not used in Gemma 2. Gemma 2 used filtering, data mixing and knowledge distillation. Gemma 2 is a model distilled from a larger teacher model. Distillation is covered in the model optimisation module. Knowledge distillation also appears in Qwen3, but there it was used during post-training.

| Step | What it means | Llama 3.1 | Qwen3 | Gemma 2 | DeepSeek-V3 |
| --- | --- | --- | --- | --- | --- |
| Filtering | Heuristics plus model-based quality scoring | ✓ | ✓ | ✓ | ✓ |
| Synthetic data | Text generated by earlier models | ✓ | ✓ | ✗ | In post-training |
| Data mixing | Tuned proportions of sources | ✓ | ✓ | ✓ | ✓ |
| Long-context stage | Extend the context near the end | ✓ | ✓ | ✗ | ✓ |
| High-quality final stage | Annealing on maths, code and reasoning | ✓ | ✓ | ✗ | — |
| Knowledge distillation | A small model learns from a big teacher | ✗ | In post-training | ✓ | In post-training |
| Training efficiency | MoE, multi-token prediction, FP8 | — | — | — | ✓ |

A dash means those papers do not talk about it, so we do not know. Is there a high-quality final stage in DeepSeek-V3? We do not know. For Qwen3 and Llama 3.1, a lot of detail is available, so it is nice to read those papers to learn how the models were developed. The checklist is adapted from S. Raschka.

:::note Correction
Gemma 2 was distilled from a larger teacher, but its report does not name the teacher for the released models; its ablations use a 7B teacher. Only the 2B and 9B models are distilled (the report says they are trained with distillation instead of next-token prediction); the 27B model is trained without it. Token counts in the report: 13T for 27B, 8T for 9B and 2T for 2B. Its pre-training section does not mention synthetic data, which agrees with the table. Source: Gemma 2 report, arXiv 2408.00118 (v1 31 July 2024), opened 2026-11-08.
:::

If you want to try a recipe from scratch, OLMo 2 is a model whose pre-training data, code and checkpoints are all published, and Hugging Face has a tutorial on it. Read the OLMo 2 tutorial there.

Next come two case studies: Llama 3 405B and Qwen3, both at a very high level.

## Case study: Llama 3 405B pre-training

Llama 3 405B had three stages of pre-training: initial pre-training, long-context pre-training and data annealing.

1. **Initial pre-training**, basically to capture general knowledge. It used 15.6 trillion tokens, so approximately 15 to 16 trillion. The context length was 8,000: the model can process 8K tokens together. The batch size was increased during training, from 4 million to 8 million to 16 million tokens.
2. **Long-context pre-training.** Llama 3 has a context length of 128K, but that capability was trained in the second stage, using only 800 billion tokens. In this stage they experimented and trained the model for long context.
3. **Data annealing**, the high-quality stage. The learning rate is reduced to 0, and the quantity of maths and code data is increased.

That is very high level. The paper has a lot of minor details, but a case study at this level shows the shape.

:::note Correction
The Llama 3 paper confirms 15.6T tokens, an initial context window of 8K, a batch size that starts at 4M tokens (with sequences of 4,096) and is doubled to 16M after 2.87T tokens, a long-context stage of about 800B tokens that reaches 128K in six stages, and a learning rate annealed linearly to 0 over the final 40M tokens. It reports that annealing helped the 8B model on maths benchmarks and had no notable effect on the 405B model. Source: "The Llama 3 Herd of Models", arXiv 2407.21783 (v3), opened 2026-11-08.
:::

## Data filtering with a model as judge

The very interesting part is how they filtered the data, with a model as judge. They started with web data: clean it, de-duplicate it, and apply a safety filter. All of this is heuristic-based filtering, and you can use it too.

Then they used Llama 2 to label the data coming out of the first stage, to check whether each document was high or low quality. So Llama 2 created a supervised dataset that labels high and low quality.

On that supervised dataset they trained cheap classifiers: a fastText classifier (a fast bag-of-words model) and a classifier distilled into a RoBERTa-style encoder (DistilRoBERTa), which is an embedding-based classifier. They used these two classifiers at different stages to score the full web corpus as high or low quality. This was their data-filtering pipeline.

They wanted to retain only high-quality data. How do you ensure that with minimal human involvement? This is a very interesting pipeline, at very high level: LLMs act as judges for data filtering. They used their own Llama 2 model on a small sample of documents to create a dataset of high and low quality with labels.

Today every lab has a lower version, a larger model and so on, each with its own purpose, and the labs use them on themselves.

The Llama 3 paper names Llama 2's chat model as the judge, with DistilRoBERTa scoring documents for efficiency and fastText as the fast classifier (arXiv 2407.21783, opened 2026-11-08). The code section builds this pipeline in miniature, including a case where it fails.

## A reader would ask: do other companies do the same?

They could be doing the same thing. But not every company gives us information about its pre-training recipe or its pre-training data, so unless it is disclosed, we do not know. You can still think about it: the data comes from the internet, from books and from open sources. How each lab does filtering, de-duplication and the rest varies.

There was a lot of buzz about data-centric AI: if garbage goes in, garbage comes out. A lot of effort goes into making sure the data is clean and of high quality, but not everybody publishes how they did it.

## Case study: Qwen3

Qwen3 also had a three-stage training. The first stage was general, the second reasoning, the third long context.

- **Stage 1, general.** It used 30 trillion tokens, which is very large. The context length was 4K. It has multilingual capability: they added 119 languages.
- **Stage 2, reasoning.** It used 5 trillion more tokens, from STEM, code and synthetic data: any reasoning-type data, mathematical, scientific or coding.
- **Stage 3, long context.** They increased the context from 4K to 32K. They developed a mixture for it.

| Stage | Tokens | Focus |
| --- | --- | --- |
| S1 General | 30T+ | 4K context, 119 languages |
| S2 Reasoning | About 5T more | More STEM, code and synthetic data |
| S3 Long context | Hundreds of billions | Context raised to 32K |

Overall, Qwen3 used 36 trillion tokens. Qwen2.5 used just 18 trillion tokens, and a capability of 29 languages. Qwen3 has a capability of 119 languages.

**PDF extraction.** They use the PDFs available. Qwen2.5 vision-language models read the PDF and convert it into text data. Because it is their own model, the cost is reduced.

**Synthetic data.** They had a Qwen2.5 maths version and a coder version. Using their own models, they generated synthetic data: question answering, coding problems, mathematical problems and the like.

**Labelled mixing.** Finally, they created a label-based data mixture: their own mixing ratio over labels such as educational value and safety.

This is again high level. The technical report for Qwen3 is available, with more detail.

:::note Correction
The Qwen3 report states 36T tokens over up to 119 languages and dialects (29 in Qwen2.5), a general stage of over 30T tokens at sequence length 4,096, a reasoning stage of about 5T tokens, and a long-context stage of hundreds of billions of tokens at 32,768. Qwen2.5-VL reads the PDF-like documents and Qwen2.5 refines the text. Qwen2.5, Qwen2.5-Math and Qwen2.5-Coder write the synthetic data. More than 30T tokens were annotated for educational value, field, domain and safety, and filtering and mixing happen per document. The Qwen2.5 report gives 18T tokens (up from 7T). The 36T total is the sum over all stages, not stage 1 alone. Sources: arXiv 2505.09388 (v1, 14 May 2025) and arXiv 2412.15115 (v2, 3 Jan 2025), opened 2026-11-08. The 29-language figure comes from the Qwen3 report's comparison, not from the Qwen2.5 report.
:::

That ends the case studies. Questions follow.

## More from the course material

Everything below was in the course material but not in the spoken walk-through above.

### DeepSeek-V3: efficiency

DeepSeek-V3 is a 671B MoE model with 37B active parameters, trained on 14.8T tokens. Multi-token prediction (MTP) predicts several future tokens at each position. FP8 (8-bit floating point) training and MTP brought the run to about 2.8M H800 GPU-hours. Next-token prediction is used everywhere else.

:::note From the course material
The 671B, 37B active, 14.8T tokens and about 2.788M H800 GPU-hours figures, and the multi-token prediction objective, match the DeepSeek-V3 abstract (arXiv 2412.19437, v1 27 December 2024, opened 2026-11-08). The FP8 claim and the 2,048-GPU, 57-day figures were not confirmed there. The Llama 3 GPU-hour figure in the cost table below also comes from the course material and was not re-checked.
:::

### Why these choices in the Llama 3 recipe

- **Batch size.** Small batches early are stable, and large batches later are efficient.
- **Annealing.** The last data seen at a low learning rate shapes the final weights, so the final 40M tokens carry the best data.
- **Why a judge model at all?** Running Llama 2 on trillions of tokens is too costly, so it labels a sample and small classifiers do the bulk scoring. Whether other labs filter the same way is unknown unless they publish it.

### More Qwen3 detail

The long-context stage used 75% of documents at 16K to 32K tokens and 25% at 4K to 16K. This figure comes from the course material and was not re-checked in the report. The takeaway: earlier models build the data for the next generation, by extracting, writing and labelling it.

### What pre-training costs

Using $C \approx 6 \cdot N \cdot D$, with $N$ the active parameters and $D$ the training tokens, real runs need thousands of GPUs for months.

| Model | Size | Tokens | Compute ($6ND$) | Hardware | GPU-hours | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Llama 3.1 405B | 405B dense | 15.6T | About $3.8 \times 10^{25}$ FLOPs | Up to 16K H100 | About 30.8M H100-hours | BF16 |
| DeepSeek-V3 | 671B MoE (37B active) | 14.8T | About $3.3 \times 10^{24}$ FLOPs | 2,048 H800 | About 2.8M H800-hours (2,048 GPUs x about 57 days) | FP8 mixed |

The compute column is recomputed in the code below (3.79e+25 and 3.29e+24). The GPU-hours come from the course material.

Why DeepSeek-V3 was compute-efficient: its Mixture-of-Experts architecture activates only about 37B of its 671B parameters per token. That cuts the computation per token compared with a dense model of similar total size. FP8 mixed-precision training further improves hardware efficiency.

#### Splitting the work across GPUs

No single GPU can hold or train these models, so the work is split five ways.

| Kind of parallelism | What is split |
| --- | --- |
| Data parallel | Each GPU group trains on different batches |
| Tensor parallel | Each matrix multiply is split across GPUs |
| Pipeline parallel | The layers are split across GPUs |
| Context parallel | One long sequence is split across GPUs |
| Expert parallel | MoE experts are placed on different GPUs |

In practice, Llama 3 combined tensor, context, pipeline and data parallelism to use 16K GPUs at once. DeepSeek-V3 used pipeline, expert and data parallelism, with no tensor parallelism.

### Emergent abilities of LLMs

An ability is called emergent if smaller models do not have it and larger models do (Wei et al., 2022). Such an ability cannot be predicted by extrapolating the performance of smaller models. The pattern: performance stays at random level until a certain scale, then rises well above random.

Two properties define it, as Schaeffer et al. (2023) describe the claim:

- **Sharpness**: the ability seems to switch from absent to present almost instantly.
- **Unpredictability**: it appears at scales nobody could foresee.

The counter-argument from Schaeffer et al.: alleged emergent abilities evaporate with different metrics or with better statistics, and may not be a fundamental property of scaling AI models. The worked example above shows the mechanism, and the code below shows it across nine model sizes. An all-or-nothing metric such as exact match turns a smooth improvement into a cliff. A small test set adds to it: with 100 questions, a true score of 0.2% almost always measures as 0.

### Emergent abilities and evolving capabilities

Three capabilities are usually discussed under this heading.

1. **In-context learning** (GPT-3, 2020). Given an instruction, a few examples in the prompt, or both, the model performs the task by generating a continuation. No gradient updates happen during inference; the weights stay unchanged.
2. **Instruction following** (instruction tuning). Fine-tuning on many varied instruction and response examples lets models follow new instructions, often with no examples in the prompt. This depends on the training data and post-training methods, not on model size alone.
3. **Step-by-step reasoning** (chain-of-thought prompting). Prompting a model to write intermediate reasoning steps can improve multi-step tasks such as maths word problems. Early studies found strong dependence on scale, with large gains on some tasks around 60B to 100B parameters. That is not a universal threshold. Modern small reasoning models such as Qwen3-4B and Qwen3-8B show that targeted training, reinforcement learning and distillation can improve reasoning without that scale.

### What pre-training produces: the base model

A base model learns language, facts and patterns through next-token prediction. Its default behaviour is to continue text, not to act reliably as a conversational assistant. It may follow an instruction or give a complete answer sometimes. It is not optimised for reliable instruction following, conversation or knowing when to stop.

| Prompt: "What is the capital of France?" | Typical output |
| --- | --- |
| Base model | "What is the capital of Germany? What is the capital of Italy? ..." (it continues a list of quiz questions) |
| Instruct model, after post-training | "The capital of France is Paris." |

The base model is not wrong by its own objective. On the web, a line like that is often one question in a quiz, so the most likely continuation is the next question.

On Hugging Face, base and instruction-tuned versions are often released separately, and the naming differs by family:

- Llama 3.1: `Meta-Llama-3.1-8B` is the base, `Meta-Llama-3.1-8B-Instruct` the instruct model.
- Qwen3: `Qwen3-8B-Base` is the pre-trained model, and the plain `Qwen3-8B` is the post-trained instruction and reasoning model.

:::warning
Read the model card before you download. With Qwen3 the name without a suffix is the post-trained model; with Llama 3.1 it is the base. Picking by name pattern alone will give you the wrong one for one of the two families.
:::

## Code you can run

The three blocks use numpy 2.5.4 only and run in under a second each (Python 3, run on 2026-11-07).

First, model-as-judge filtering in miniature, the pipeline from the Llama 3 case study. A "judge" labels 300 documents; a bag-of-words logistic regression, written in numpy, learns those labels and then scores a pool of 20,000 documents.

```python
import numpy as np

rng = np.random.default_rng(42)
common = "the a of and to in is that it for on with as was this".split()
good = "theorem proof analysis experiment equation dataset method result evidence derivation".split()
spam = "click free winner buy now offer cheap subscribe deal prize".split()
code = "def return import class lambda yield async tensor loop index".split()
vocab = sorted(set(common + good + spam + code))
index = {w: i for i, w in enumerate(vocab)}

def make_doc(kind):
    topic = {"good": good, "spam": spam, "code": code}[kind]
    words = [rng.choice(topic) if rng.random() < 0.3 else rng.choice(common) for _ in range(40)]
    if kind != "spam" and rng.random() < 0.2:
        words[:3] = list(rng.choice(spam, 3))
    return " ".join(words)

def bag(docs):
    X = np.zeros((len(docs), len(vocab)))
    for row, doc in enumerate(docs):
        for w in doc.split():
            X[row, index[w]] += 1
    return X / X.sum(1, keepdims=True)

def judge(kind):
    return 0.0 if kind == "spam" else 1.0

sample_kinds = rng.choice(["good", "spam"], 300)
X = bag([make_doc(k) for k in sample_kinds])
y = np.array([judge(k) for k in sample_kinds])
w, b = np.zeros(len(vocab)), 0.0
for _ in range(2000):
    p = 1 / (1 + np.exp(-(X @ w + b)))
    w -= 5.0 * (X.T @ (p - y) / len(y) + 1e-3 * w)
    b -= 5.0 * (p - y).mean()
print(f"labelled sample: {len(y)} docs, training accuracy {((p > 0.5) == y).mean():.3f}")

pool_kinds = rng.choice(["good", "spam", "code"], 20000, p=[0.45, 0.45, 0.10])
scores = 1 / (1 + np.exp(-(bag([make_doc(k) for k in pool_kinds]) @ w + b)))
keep = scores > 0.5
truth = np.array([judge(k) for k in pool_kinds]) == 1
print(f"pool: {len(keep)} docs, kept {keep.sum()} ({keep.mean():.1%})")
print(f"agreement with the judge on the pool: {(keep == truth).mean():.3f}")
for kind in ["good", "spam", "code"]:
    mask = pool_kinds == kind
    print(f"  {kind:4s}: {mask.sum():5d} docs, kept {keep[mask].mean():.1%}")
print(f"judge calls: {len(y)} instead of {len(keep)} ({len(y) / len(keep):.1%})")
```

Output:

```text
labelled sample: 300 docs, training accuracy 1.000
pool: 20000 docs, kept 10401 (52.0%)
agreement with the judge on the pool: 0.977
  good:  8889 docs, kept 100.0%
  spam:  9133 docs, kept 0.0%
  code:  1978 docs, kept 76.4%
judge calls: 300 instead of 20000 (1.5%)
```

**Reading the output.** The classifier fits its 300 labelled documents perfectly (1.000), a sign the toy task is easy. On the pool it keeps 10,401 of 20,000 documents (52.0%) and agrees with the judge on 0.977 of them. It keeps 100.0% of good documents and 0.0% of spam. The judge was called 300 times instead of 20,000, 1.5% of the work: that saving is the whole point of the method.

The failure is the code line. Code documents are high quality by the judge's rule, but none was in the labelled sample, so the classifier has never seen their words. It kept only 76.4% of them. A separate probe of the same trained classifier (not shown) found why. Code documents without spam words were kept 95% of the time, but the 20% that open with three spam words were all dropped. Across all code documents the average score was 0.51, barely above the 0.5 cut. Good documents with the same spam opening survived, because their quality words pushed the score up. A cheap classifier knows only what its labelled sample showed it. Sample from every source you plan to filter, or you will silently throw away a whole domain.

**Line by line.**

- `judge(kind)` stands in for the expensive model. In Llama 3 that role was played by Llama 2; here it is a rule, so we can count exactly where the classifier disagrees.
- `bag(docs)` turns each document into word frequencies over a fixed vocabulary, the same idea as fastText's bag of words without the embeddings.
- `w -= 5.0 * (X.T @ (p - y) / len(y) + 1e-3 * w)` is one step of gradient descent on the logistic loss with a small L2 penalty.
- `pool_kinds = rng.choice(["good", "spam", "code"], ...)` adds code, a kind the labelled sample never contained, at 10% of the pool.

:::warning What this does not show
The documents are synthetic word lists, so the task is far easier than real web text. fastText and DistilRoBERTa were not run; this is a logistic regression standing in for them. The Llama 3 thresholds and keep rates were not reproduced.
:::

Next, the cost arithmetic from the table, plus what the GPU-hours imply.

```python
import numpy as np

runs = {
    "Llama 3.1 405B": {"active": 405e9, "total": 405e9, "tokens": 15.6e12, "gpu_hours": 30.8e6},
    "DeepSeek-V3": {"active": 37e9, "total": 671e9, "tokens": 14.8e12, "gpu_hours": 2.8e6},
}
for name, r in runs.items():
    compute = 6 * r["active"] * r["tokens"]
    dense = 6 * r["total"] * r["tokens"]
    per_gpu = compute / (r["gpu_hours"] * 3600)
    print(f"{name}")
    print(f"  C = 6 x {r['active']:.3g} x {r['tokens']:.3g} = {compute:.2e} FLOPs")
    print(f"  if every parameter were active: {dense:.2e} FLOPs ({dense / compute:.1f}x more)")
    print(f"  implied useful work per GPU: {per_gpu / 1e12:.0f} TFLOP/s")

ratio = 6 * 405e9 * 15.6e12 / (6 * 37e9 * 14.8e12)
print(f"Llama 3.1 405B used {ratio:.1f}x the compute of DeepSeek-V3")
days = 2.8e6 / 2048 / 24
print(f"DeepSeek-V3: 2.8M GPU-hours on 2,048 GPUs = {days:.0f} days")
print(f"Llama 3.1: 30.8M GPU-hours on 16,384 GPUs = {30.8e6 / 16384 / 24:.0f} days if all ran all the time")
tokens_per_param = np.array([15.6e12 / 405e9, 14.8e12 / 37e9, 14.8e12 / 671e9])
print("tokens per parameter (405B dense, V3 active, V3 total):", np.round(tokens_per_param, 1))
```

Output:

```text
Llama 3.1 405B
  C = 6 x 4.05e+11 x 1.56e+13 = 3.79e+25 FLOPs
  if every parameter were active: 3.79e+25 FLOPs (1.0x more)
  implied useful work per GPU: 342 TFLOP/s
DeepSeek-V3
  C = 6 x 3.7e+10 x 1.48e+13 = 3.29e+24 FLOPs
  if every parameter were active: 5.96e+25 FLOPs (18.1x more)
  implied useful work per GPU: 326 TFLOP/s
Llama 3.1 405B used 11.5x the compute of DeepSeek-V3
DeepSeek-V3: 2.8M GPU-hours on 2,048 GPUs = 57 days
Llama 3.1: 30.8M GPU-hours on 16,384 GPUs = 78 days if all ran all the time
tokens per parameter (405B dense, V3 active, V3 total): [ 38.5 400.   22.1]
```

**Reading the output.** The two compute values, $3.79 \times 10^{25}$ and $3.29 \times 10^{24}$ FLOPs, match the table's "about $3.8 \times 10^{25}$" and "about $3.3 \times 10^{24}$" and the hand calculation. Llama 3.1 405B used 11.5 times the compute of DeepSeek-V3, although DeepSeek-V3 stores more parameters. Had every one of DeepSeek-V3's 671B parameters been active, it would have cost 18.1 times more. Dividing the compute by the GPU-hours gives 342 and 326 TFLOP/s (trillion operations per second) of useful work per GPU, the same order for both runs. 2.8M GPU-hours on 2,048 GPUs is 57 days, matching the table. Llama 3.1's 30.8M hours on 16,384 GPUs would be 78 days if every GPU ran the whole time. If the compute printed with N = 671e9 for DeepSeek-V3, you used total instead of active parameters.

**Line by line.**

- `compute = 6 * r["active"] * r["tokens"]` uses active parameters, as the formula requires for MoE models.
- `per_gpu = compute / (r["gpu_hours"] * 3600)` turns GPU-hours into GPU-seconds. The result is an average, and it assumes the GPU-hours cover the same run as the 6ND estimate, which was not checked.
- `tokens_per_param` prints 38.5 for Llama 3.1 405B, 400 for DeepSeek-V3 per active parameter and 22.1 per total parameter. All are above Chinchilla's 20.

Last, the metric mirage: a smooth per-token accuracy, scored two ways, over nine model sizes.

```python
import numpy as np

rng = np.random.default_rng(0)
params = np.array([1e8, 3e8, 1e9, 3e9, 1e10, 3e10, 1e11, 3e11, 1e12])
per_token = 0.50 + 0.48 * (np.log10(params) - 8) / 4
answer_len = 10
exact = per_token ** answer_len
n_test = 100
seen = rng.binomial(n_test, exact) / n_test

print(f"{'params':>8} {'per-token':>10} {'exact-match':>12} {'measured on 100':>16}")
for n, p, e, s in zip(params, per_token, exact, seen):
    print(f"{n:8.0e} {p:10.3f} {e:12.4f} {s:16.2f}")

steps_token = np.diff(per_token)
steps_exact = np.diff(exact)
print(f"per-token accuracy rises by at least {steps_token.min():.3f} at every step")
print(f"exact match rises by {steps_exact[0]:.4f} at the first step and {steps_exact[-1]:.4f} at the last")
first = np.argmax(seen > 0.10)
print(f"exact match first clears 10% at {params[first]:.0e} parameters")
```

Output:

```text
  params  per-token  exact-match  measured on 100
   1e+08      0.500       0.0010             0.00
   3e+08      0.557       0.0029             0.00
   1e+09      0.620       0.0084             0.00
   3e+09      0.677       0.0203             0.00
   1e+10      0.740       0.0492             0.07
   3e+10      0.797       0.1037             0.15
   1e+11      0.860       0.2213             0.23
   3e+11      0.917       0.4216             0.51
   1e+12      0.980       0.8171             0.92
per-token accuracy rises by at least 0.057 at every step
exact match rises by 0.0019 at the first step and 0.3955 at the last
exact match first clears 10% at 3e+10 parameters
```

**Reading the output.** Per-token accuracy climbs evenly from 0.500 to 0.980, by at least 0.057 per step. Exact match on a 10-token answer sits at 0.0010, 0.0029, 0.0084 and 0.0203 for the four smallest models, then jumps: it rises by 0.0019 at the first step and 0.3955 at the last. Measured on 100 questions, the four smallest models all score 0.00, and exact match first clears 10% at 3e+10 parameters. Plotted, that column looks like an ability that "appears" at 30B parameters. Nothing appeared: the underlying skill improved by the same amount at every size.

**Line by line.**

- `per_token = 0.50 + 0.48 * (np.log10(params) - 8) / 4` makes accuracy rise in a straight line with the logarithm of model size, a smooth improvement by construction.
- `exact = per_token ** answer_len` is the all-or-nothing score: every one of the 10 tokens must be right, and the chances multiply.
- `rng.binomial(n_test, exact) / n_test` simulates scoring on a finite test set of 100 questions. With an expected 0.2 correct answers, the count is usually 0.

## Try it in the lab

Move the answer length and watch the exact-match curve turn from a straight climb into a cliff, because exact match multiplies the per-token chance once for every token. Then switch the axis to a log scale and watch the cliff become a smooth curve again, because the underlying skill never jumped.

<BitsMirageLab />

**What each control does.**

- **answer length** sets how many tokens must all be right for exact match, from 1 to 30.
- **y axis** shows the scores on a linear scale (0 to 1) or a log scale ($10^{-10}$ to 1).

The per-token accuracy is the code's formula, $0.50 + 0.48 \times (\log_{10}(\text{params}) - 8) / 4$, over the same nine model sizes. The lab does not simulate the 100-question test set.

**Try it yourself.**

1. Leave the default, 10 tokens. The readout says exact match rises by 0.0019 at the first step and 0.3955 at the last, and per-token accuracy by at least 0.057 per step, the three numbers the code printed. The table's exact-match column matches the code's, from 0.0010 to 0.8171.
2. Set the answer length to 1. The two curves lie on top of each other, and exact match rises by 0.0573 at the first step and 0.0627 at the last. With one token there is nothing to multiply, so there is no cliff.
3. Set the answer length to 20. The first step rises by 0.0000 and the last by 0.4899; the $3 \times 10^{10}$ model scores only 0.0108. The "ability" now seems to appear even later. Switch the y axis to log: both curves are smooth rises, with no jump anywhere. The metric made the cliff, not the model.

## Common mistakes

- **Using total parameters in $C = 6ND$ for an MoE model.** The total is the number on the model card, so it feels right. Use active parameters: for DeepSeek-V3, total gives $5.96 \times 10^{25}$ FLOPs, 18.1 times the real $3.29 \times 10^{24}$.
- **Reading a sharp jump in an exact-match chart as a new ability.** The chart looks unambiguous. Check a smooth metric such as per-token accuracy or log-likelihood first; in the mirage demo, the same model family shows a steady climb.
- **Expecting a base model to answer like a chat assistant.** It came from a famous lab and is large, so it should be clever. A base model continues text; "What is the capital of France?" can return more quiz questions. Use the instruct model, or prompt the base model with a pattern it can complete.
- **Training the judge classifier on a sample from only some sources.** Labelling is the expensive step, so it is tempting to label whatever is at hand. The demo kept only 76.4% of a good domain it had never seen. Sample across every source.
- **Thinking the recipe tables say "no" where they show a dash.** A blank looks like an absence. It means the paper does not say, so the answer is unknown.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> A dense 70B model is trained on 2T tokens. Estimate its training compute.</summary>

$C = 6 \times 70 \times 10^9 \times 2 \times 10^{12} = 840 \times 10^{21} = 8.4 \times 10^{23}$ FLOPs. Six times parameters times tokens: $6 \times 70 = 420$, then $420 \times 2 = 840$.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> You load `Qwen3-8B` and `Meta-Llama-3.1-8B`. Which is a base model?</summary>

`Meta-Llama-3.1-8B`. For Llama 3.1 the plain name is the base and `-Instruct` is post-trained. For Qwen3 the plain `Qwen3-8B` is the post-trained model and `Qwen3-8B-Base` is the base.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Why did Llama 3 train fastText and DistilRoBERTa classifiers instead of running Llama 2 on every document?</summary>

Running a large model over trillions of tokens costs too much. Llama 2 labelled only a sample, which became training data for two cheap classifiers, and those scored the whole corpus. fastText is very fast; DistilRoBERTa is slower but more accurate. The weak point is coverage: a classifier only knows the kinds of documents its sample contained.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A model's per-token accuracy on 5-token answers goes from 0.6 to 0.8 to 0.95 across three sizes. What exact-match scores would you expect, and what would a chart of them suggest?</summary>

$0.6^5 = 0.078$, $0.8^5 = 0.328$, $0.95^5 = 0.774$. Exact match climbs much faster in the last step than per-token accuracy does, so the chart suggests a sudden ability. The underlying skill improved steadily; the multiplication of chances creates the curve.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Qwen3 reports 36T tokens in total, with 30T+ in stage 1 and about 5T in stage 2. What does that leave for stage 3, and why should you be careful with the answer?</summary>

$36 - 30 - 5 = 1$T at most, if the figures were exact. But "30T+" and "about 5T" are rounded, so the remainder is only an upper bound. The report states stage 3 as "hundreds of billions" of tokens, which fits under 1T. Use stated numbers only, and do not report a derived figure as if the source gave it.

</details>

## Go deeper

Sources marked as opened were read on 2026-11-08; the rest are from the course material and were not re-opened.

- "The Llama 3 Herd of Models", Meta, 2024 (arXiv 2407.21783 v3; opened).
- Gemma Team, "Gemma 2: Improving Open Language Models at a Practical Size", 2024 (arXiv 2408.00118; opened).
- "Qwen2.5 Technical Report", 2024 (arXiv 2412.15115 v2; opened).
- DeepSeek-AI, "DeepSeek-V3 Technical Report", 2024 (arXiv 2412.19437; abstract opened).
- "Qwen3 Technical Report", Qwen team, 2025 (arXiv 2505.09388 v1; opened).
- Wei et al., "Emergent Abilities of Large Language Models", 2022.
- Schaeffer et al., "Are Emergent Abilities of Large Language Models a Mirage?", 2023.
- Hugging Face, "The Smol Training Playbook" (huggingface.co/spaces/HuggingFaceTB/smol-training-playbook).
- Sebastian Raschka, "Tips for LLM pretraining and evaluating reward models", magazine.sebastianraschka.com (source of the recipe checklist).

## Check yourself

- [ ] I can fill in the recipe checklist for a model from its technical report, and say what a dash means.
- [ ] I can describe Llama 3's three stages and Qwen3's three stages with their token counts and context lengths.
- [ ] I can compute $C = 6ND$ with active parameters and turn GPU-hours into days on a given cluster.
- [ ] I can show with numbers how an exact-match metric makes a smooth improvement look emergent.
- [ ] I can tell a base model from an instruct model by its name and by its behaviour.

## Where to go next

- Next: [Session 2 questions](/docs/bits/llm-for-gen-ai/session-2/questions).
- Related: [Pre-training data](/docs/bits/llm-for-gen-ai/session-2/pre-training-data), for filtering, de-duplication and annealing in detail.
- Also: [Scaling laws](/docs/bits/llm-for-gen-ai/session-2/scaling-laws), for where $C = 6ND$ and tokens per parameter come from.
