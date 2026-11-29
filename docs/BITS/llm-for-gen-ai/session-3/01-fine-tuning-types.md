---
id: bits-llm-fine-tuning-types
title: "From base model to instruct model: the types of fine-tuning and in-context learning"
sidebar_label: "1 · Types of fine-tuning"
sidebar_position: 1
slug: /bits/llm-for-gen-ai/session-3/fine-tuning-types
description: "Why a base model continues a quiz list instead of answering, and how continued pre-training, full fine-tuning, PEFT, SFT, IFT and MLM fine-tuning differ, with zero-shot, one-shot and few-shot prompting as the no-training alternative."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS AIMLCZG536, Module 2 (Pre-training and fine-tuning)

**In one line.** Pre-training gives a base model that continues text; fine-tuning changes its weights so it follows instructions, and in-context learning gets part of the way by putting examples in the prompt without changing any weight.

:::tip Before you start

- Next-token prediction as the pre-training objective, and what a base model is ([Pre-training recipes](/docs/bits/llm-for-gen-ai/session-2/pre-training-recipes)).
- Continued pre-training and why the learning rate is lowered ([Domain adaptation](/docs/bits/llm-for-gen-ai/session-2/domain-adaptation)).
- Data annealing as a last stage of pre-training ([Pre-training data](/docs/bits/llm-for-gen-ai/session-2/pre-training-data)).

Reading time: about 35 minutes. After this chapter you can:

- explain, with the training objective, why a base model answers "What is the capital of France?" with more questions;
- place continued pre-training, full fine-tuning, PEFT, SFT, IFT and MLM fine-tuning on one map, each with an example model;
- decide when a few examples in the prompt are enough and when you need to change the weights.

:::

## In 30 seconds

A new employee has read every book in the library but has never been given a task. If you say "What is the capital of France?" they might read it as the first line of a quiz and carry on with "What is the capital of Germany?". Training on many solved tasks teaches them that a question is a request for an answer. That is fine-tuning. Showing them two or three solved examples just before the task is in-context learning: it works for that one request, and the examples must be shown again on the next one.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Base model | The model straight out of pre-training; it continues text | Meta-Llama-3.1-8B, Qwen3-8B-Base, GPT-2 |
| Instruct model | A base model after fine-tuning on instructions | Meta-Llama-3.1-8B-Instruct |
| Continued pre-training (CPT) | More pre-training on new unlabelled text with the same objective | BioBERT, from BERT plus biology text |
| Full fine-tuning | Update every weight of the model | Qwen/Qwen2.5-0.5B fully fine-tuned |
| PEFT (parameter-efficient fine-tuning) | Update only a small part of the model | Adaptations of the Llama family |
| SFT (supervised fine-tuning) | Train on labelled input and output examples | Llama 2-Chat |
| IFT (instruction fine-tuning) | SFT where the examples are instructions and responses | Llama 3.1 Instruct |
| In-context learning (ICL) | The model picks up a task from examples in the prompt, with no weight change | Three translated words before the word to translate |
| Zero-shot, one-shot, few-shot | Zero, one or a few worked examples in the prompt | "Translate English to French: cheese =>" |

## Why this chapter comes first

Pre-training ends with a base model. That is why it is called pre-training: it comes before the training that makes the model useful. This chapter names the stages that come next. The three that follow are about how instruction data is built ([Instruction fine-tuning](/docs/bits/llm-for-gen-ai/session-3/instruction-fine-tuning)) and how to train only a small part of the model ([PEFT and adapters](/docs/bits/llm-for-gen-ai/session-3/peft-and-adapters)).

```mermaid
flowchart LR
  PT["Pre-training<br/>next-token prediction"] --> B["Base model"]
  B --> S["Fine-tuning<br/>SFT or IFT"]
  S --> I["Instruct model"]
  I --> T["Task-specific<br/>fine-tuning"]
```

## The idea in plain words

A base model has one skill: given some tokens, it predicts the next token. If the prompt looks like the start of a quiz, the most likely next tokens are the next quiz question. It was never shown "this is a question, and the next thing must be its answer". Fine-tuning shows it exactly that, many times, until the pattern is the default.

## Worked example, step by step

Take a toy next-token model that looks at the last three tokens. Train it on five web-like lines. Two of them contain "what is the capital of france ?", and in both the next token is "what", because the line goes on with another question.

1. Count what follows "of france ?" in the base corpus: "what" twice, nothing else. $P(\text{what}) = 2 / 2 = 1.0$.
2. Fine-tune on three solved pairs ("what is the capital of france ? the capital of france is paris ." and two like it), repeated 20 times each, so 60 sequences. Each of the three questions is followed by "the", so "of france ?" is followed by "the" 20 times.
3. Counts after "of france ?" are now "what" 2 and "the" 20, 22 in all. $P(\text{the}) = 20 / 22 = 0.909$ and $P(\text{what}) = 2 / 22 = 0.091$.

In words: the base model is not wrong by its own objective, because a question was usually followed by another question in its data. Fine-tuning does not add knowledge of France; it changes which continuation is most likely.

Now count parameters by hand for a small GPT-2 style model with 4 layers and a width of 128.

4. LoRA (a method that adds two thin matrices to a layer) on the attention input matrix, which maps 128 numbers to $3 \times 128 = 384$, with rank $r = 4$: the thin matrices hold $128 \times 4 = 512$ and $4 \times 384 = 1\,536$ numbers, 2,048 per layer.
5. Four layers: $4 \times 2\,048 = 8\,192$ new trainable numbers. Chapter 4 explains why this works.
6. The final layer norm has a weight and a bias of 128 numbers each, 256 in all.

In words: full fine-tuning changes all 937,728 weights; the two small alternatives change 8,192 or 256.

## Why a base model continues instead of answering

At the end of pre-training the model is a base model. Take an example: Meta's Llama 3.1 8B, Qwen3 8B base, or an older one such as GPT-3 or GPT-2. Every model comes with a base version. Ask it: "What is the capital of France?"

- **Expected answer:** "The capital of France is Paris."
- **What a base model does:** it answers with "What is the capital of Germany? What is the capital of Italy?" and so on. You can run this small experiment yourself with GPT-2 or with a base Llama 3.1 8B. Try older models, because the training recipe of recent ones has changed. Wherever the model is labelled "base", you will see this behaviour.

Why does this happen? Three observations explain it.

- The model is not trained to answer.
- It is predicting the next token, and in its training text a question like this is followed by similar questions. The training corpus contains lists such as "What is the capital of France? What is the capital of Germany?".
- "Mimic" is a loose word. The precise reason is the pre-training objective: next-token prediction only, so similar tokens get predicted.

```mermaid
flowchart TD
  Q["Prompt:<br/>What is the capital of France?"] --> M["Base model<br/>predicts the next token"]
  M --> C["Likely continuation:<br/>another quiz question"]
  C --> X["What is the capital of Germany?"]
  Q --> N["Fine-tuned instruct model"]
  N --> A["The capital of France is Paris."]
```

What we want is the second behaviour, "The capital of France is Paris." After pre-training we want an instruct model, a model that follows the instruction. Here the instruction is: I give you the question, you give me the answer.

- A pre-trained model on its own is not very useful.
- The very important step after pre-training is a fine-tuning step.
- Eventually there is a downstream task, and that needs task-specific fine-tuning.
- In between sits a stage called supervised fine-tuning (SFT) or instruction fine-tuning (IFT). You fine-tune the model explicitly to follow instructions. Only then can it understand what your question is and what you expect.

Chapter 2 covers that stage. Why a base model cannot tell a question from a list is treated there.

## The roadmap of the module

This module covers, in order:

- fine-tuning, and instruction fine-tuning;
- how fine-tuning is implemented today, as parameter-efficient fine-tuning;
- the two popular algorithms, LoRA and QLoRA, although research papers show many variants (these two are still the popular ones in production);
- a small concept: model merging.

## The whole path in one picture

So far: pre-training data, then the architecture design (number of layers, the attention mechanism, the number of attention heads, the design of the fully connected layer), then training the LLM on the pre-training data. The result is the pre-trained model. After that you create fine-tuning data, generally for supervised fine-tuning, and you get a fine-tuned language model. Several similar-sounding terms appear, and you must keep their differences straight.

```mermaid
flowchart LR
  D["Pre-training data"] --> A["Architecture design<br/>layers, attention heads,<br/>fully connected layer"]
  A --> T["Train on the<br/>pre-training data"]
  T --> P["Pre-trained model"]
  P --> F["Create fine-tuning data<br/>generally supervised"]
  F --> L["Fine-tuned language model"]
```

<Infographic
  src="/img/bits-llm/s3-s07-2.png"
  alt="Stack of four boxes from bottom to top: random initialised model, pre-trained model, instruction tuned model, aligned model"
  caption="Read bottom to top: each box is the previous one after one more training stage"
/>

## The fine-tuning map

Slides 4 and 5 put the terms on one map. The first three are about which weights change. The last three are about what the data looks like.

```mermaid
flowchart TD
  FT["Adapting a pre-trained model"] --> W["Which weights change?"]
  FT --> K["What is the data?"]
  W --> CPT["Continued pre-training<br/>all weights, unlabelled text"]
  W --> FFT["Full fine-tuning<br/>all weights"]
  W --> PEFT["PEFT<br/>a small part of the weights"]
  K --> SFT["SFT<br/>labelled input and output"]
  SFT --> IFT["IFT<br/>instruction and response"]
  SFT --> MLMF["MLM fine-tuning<br/>BERT-style models"]
```

### Continued pre-training

- Continued pre-training is a training stage where a pre-trained model is further trained on new unlabelled text, with the original language-modelling objective.
- It is still pre-training. The objective is the same, masked language modelling or causal language modelling, but you continue on new unlabelled text. There is no label and no supervised data.
- The example is BioBERT. The BERT checkpoints were picked up and training continued on raw biology documents. BioBERT is one model created this way.
- It needs no labelling. You take an already-trained model and your own domain corpus and carry on. In the course this is one of the assignments, and the first lab session demonstrates the Hugging Face libraries for it.
- There are many such examples; you can search for them.

### Full fine-tuning

- You update all the model weights.
- In most of the literature, fine-tuning means supervised fine-tuning, although it can also be unsupervised.
- Qwen/Qwen2.5-0.5B fully fine-tuned is an example: all the parameters of the model are updated.
- Even in continued pre-training, all the parameters are updated.

### Parameter-efficient fine-tuning (PEFT)

- Not all the model parameters are updated, only a few.
- The Llama family has many adaptations of this kind. The module treats this in detail in chapters 3 and 4.

### SFT, IFT and MLM fine-tuning

- All fine-tuning today is supervised fine-tuning. SFT stands for supervised fine-tuning: training on labelled input and output examples.
- Llama 2-Chat is a model you can find on Hugging Face. Search for "Llama 2 chat" to get its page. It is a chat model, a chat application built on Llama 2: it starts from the Llama 2 base model and uses supervised conversational data.
- IFT is instruction fine-tuning. The Jurafsky and Martin NLP textbook defines instruction fine-tuning as SFT. Today all supervised fine-tuning is at least instruction fine-tuning: an instruction dataset that trains the model to follow instructions. Look for models such as Llama 3.1 Instruct.
- MLM fine-tuning is a less popular type. It adapts BERT-style models to a new domain, for example DistilBERT. The pre-training objective was still masked language modelling, and these are encoder-type models. It is still supervised fine-tuning when the task data are labelled, for instance conversational data.
- To feel the difference, run Llama 3.1 and Llama 3.1 Instruct on the same prompts and compare the answers. This is also useful for the assignment inference tasks.

| Term | What changes | Data | Example |
| --- | --- | --- | --- |
| Continued pre-training | All weights | Unlabelled text, same objective | BioBERT |
| Full fine-tuning | All weights | Usually labelled | Qwen/Qwen2.5-0.5B |
| PEFT | A small part of the weights | Usually labelled | Llama-family adaptations |
| SFT | Depends on the method | Labelled input and output | Llama 2-Chat |
| IFT (a type of SFT) | Depends on the method | Instruction and response | Llama 3.1 Instruct |
| MLM fine-tuning (a type of SFT) | Depends on the method | Domain data for BERT-style models | DistilBERT |

:::note Correction
Continued pre-training is self-supervised, not unsupervised: the text supplies its own targets (the next or the masked token). "Without labels" here means that no human annotated the data.
:::

### Two questions a reader would ask

**Does instruction fine-tuning extend the context length?** No. Its objective is that the LLM can follow instructions. Context length is a pre-training matter (the long-context stage in [Pre-training recipes](/docs/bits/llm-for-gen-ai/session-2/pre-training-recipes)).

**Is continued pre-training unsupervised?** It is self-supervised. The text itself gives the target, so no human labels are needed.

## In-context learning

In-context learning was introduced briefly earlier. Because of it, few-shot learning arrived. GPT-3 was the first model to show it: a language model can perform tasks beyond what it was trained on.

<Infographic
  src="/img/bits-llm/s3-s06-2.png"
  alt="Three prompts for translating English to French: zero-shot has the task description and the prompt cheese =>; one-shot adds the example sea otter => loutre de mer; few-shot adds three examples before cheese =>"
  caption="The prompt grows by one example line at a time; no weight changes in any of the three"
/>

- It uses zero-shot, one-shot and few-shot prompts, all inside the input.
- **Zero-shot:** you give a task description, "Translate English to French", and then the word you want translated.
- **One-shot:** you give the task description, then one example pair, an English word with its French word, and then the word you want translated.
- **Few-shot:** you give a few such examples, and then the word you want translated.
- If a model is trained to follow instructions, you write the instruction in the input and a few examples, and the model produces the output by in-context learning.

```mermaid
flowchart LR
  Z["Zero-shot<br/>task description + query"] --> O["One-shot<br/>+ 1 example"]
  O --> F["Few-shot<br/>+ a few examples"]
  F --> M["Same frozen model<br/>weights unchanged"]
```

### How it differs from fine-tuning

- Here you are not changing or updating any model parameter. You only give examples in the prompt, hence the name in-context learning.
- It is not fine-tuning. This is how you talk to Gemini or ChatGPT when you give a few examples and it follows them.

### The limit of in-context learning

- All the examples become part of your context. On the next LLM call they are forgotten, so you must write the examples again, and they use up the input context again.
- With a single chat this may not look serious. In agentic systems, which make many calls to the LLM, you would have to include the examples in every call, because the input is not preserved between calls. That is the limitation.
- Slide 6 states it in one line: the examples use context on every call and nothing persists in the weights. That is the case for fine-tuning.

### The GPT-3 chart

<Infographic
  src="/img/bits-llm/s3-s06-1.png"
  alt="Line chart of accuracy against the number of examples in context for GPT-3 models of 175 billion, 13 billion and 1.3 billion parameters, each with a natural-language-prompt line and a no-prompt line"
  caption="Follow the top blue pair of lines: the gap between prompt and no prompt closes as examples are added"
/>

- The model on the chart has 175 billion parameters (the blue lines), alongside smaller 13B and 1.3B models.
- The x axis is the number of examples in the context: zero-shot, one-shot, then few-shot.
- The solid line has a natural-language prompt; the dashed line has no prompt.
- As the number of examples grows, accuracy grows.
- With many examples, the lines with and without a prompt end up at about the same accuracy.
- The point: a model can reach a much higher accuracy on a task it was not trained on if a few examples are in the input prompt.

:::note Correction
Reading the picture, the 175B model starts near 8 per cent with a prompt and no examples, reaches about 46 per cent with one example and a prompt (about 26 per cent without the prompt), and ends near 65 per cent with many examples. The 13B model ends near 25 per cent and the 1.3B model near 4 per cent. These values are read off the chart by eye, so treat them as approximate. The slide does not name the task. The size of the model matters more than the prompt: the small models gain little from examples.
:::

```mermaid
flowchart TD
  N["Need a model behaviour"] --> Q{"Is the behaviour<br/>needed on every call?"}
  Q -->|"no, a few calls"| ICL["Few-shot prompt<br/>no training"]
  Q -->|"yes, many calls"| FT["Fine-tune<br/>the behaviour lives in the weights"]
  ICL --> L["Cost: examples resent<br/>on every call"]
  FT --> C["Cost: data and GPUs once"]
```

## Code you can run

The three blocks use Python 3.12 with torch 2.15.0, transformers 5.23.0 and peft 0.21.3 (run on 2026-11-15, CPU, offline, no weights downloaded). Each block is self-contained.

First, the worked example as code: a toy model that predicts the next word from the last three, trained on web-like lines and then on a few solved pairs.

```python
import random
from collections import defaultdict, Counter

web = [
    "what is the capital of france ? what is the capital of germany ? what is the capital of italy ?",
    "what is the capital of spain ? what is the capital of poland ? what is the capital of norway ?",
    "quiz : what is the capital of france ? what is the capital of japan ? what is the capital of egypt ?",
    "the capital of france is paris . paris is on the river seine .",
    "what is the capital of peru ? what is the capital of chile ? what is the capital of cuba ?",
]

def train(corpus):
    table = defaultdict(Counter)
    for text in corpus:
        toks = text.split()
        for a, b, c, d in zip(toks, toks[1:], toks[2:], toks[3:]):
            table[(a, b, c)][d] += 1
    return table

def continue_text(table, prompt, n, seed=3):
    rng = random.Random(seed)
    toks = prompt.split()
    for _ in range(n):
        counts = table.get(tuple(toks[-3:]))
        if not counts:
            break
        words, freq = zip(*sorted(counts.items()))
        toks.append(rng.choices(words, freq)[0])
    return " ".join(toks)

def probs(table):
    counts = table[("of", "france", "?")]
    total = sum(counts.values())
    return {w: round(c / total, 3) for w, c in sorted(counts.items())}

base = train(web)
prompt = "what is the capital of france ?"
print("BASE  :", continue_text(base, prompt, 16))
print("base  : P(next | ... france ?) =", probs(base))

sft = [
    "what is the capital of france ? the capital of france is paris .",
    "what is the capital of japan ? the capital of japan is tokyo .",
    "what is the capital of peru ? the capital of peru is lima .",
] * 20
instruct = train(web + sft)
print("INSTR :", continue_text(instruct, prompt, 7))
print("instr : P(next | ... france ?) =", probs(instruct))
```

Output:

```text
BASE  : what is the capital of france ? what is the capital of chile ? what is the capital of peru ? what is
base  : P(next | ... france ?) = {'what': 1.0}
INSTR : what is the capital of france ? the capital of japan is tokyo .
instr : P(next | ... france ?) = {'the': 0.909, 'what': 0.091}
```

**Reading the output.** The base model continues the quiz: after "france ?" it writes "what is the capital of chile ?" and goes on. The probability of "what" after "of france ?" is 1.0, the 2 of 2 from step 1. After fine-tuning, "the" has 0.909 (20 of 22) and "what" has 0.091 (2 of 22), the numbers from step 3. The sampled answer begins correctly ("the capital of") but then writes "japan is tokyo". This is a three-word memory that cannot tell France from Japan; a real model does not make that error because it sees the whole prompt, but the toy shows the surprise worth remembering: fine-tuning moved the probability, it did not make the toy correct. A wrong value would be a probability of "what" that stayed at 1.0, meaning the fine-tuning lines never reached the table.

**Line by line.**

- `table[(a, b, c)][d] += 1` stores how often token `d` follows the three tokens before it. This is the whole "model".
- `rng.choices(words, freq)` samples the next token in proportion to its count, as a real model samples from its output probabilities.
- `* 20` repeats the three solved pairs, so they outweigh the two quiz lines about france, as in step 2.

Second, count what each kind of fine-tuning would train, on a real GPT-2 style model built from a configuration with random weights.

```python
import torch
from transformers import GPT2Config, GPT2LMHeadModel
from peft import LoraConfig, get_peft_model

torch.manual_seed(0)
cfg = GPT2Config(n_layer=4, n_embd=128, n_head=4, vocab_size=1000, n_positions=128,
                 bos_token_id=0, eos_token_id=0)
model = GPT2LMHeadModel(cfg)

def count(m):
    total = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return total, trainable

total, trainable = count(model)
print(f"full fine-tuning : trainable {trainable:,} of {total:,} ({trainable / total:.1%})")

cpt = sum(p.numel() for p in model.parameters())
print(f"continued pre-training also updates all {cpt:,} weights")

for p in model.parameters():
    p.requires_grad = False
for name, p in model.named_parameters():
    if "ln_f" in name:
        p.requires_grad = True
total, trainable = count(model)
print(f"selective (final norm only): trainable {trainable:,} of {total:,} ({trainable / total:.3%})")

model = GPT2LMHeadModel(cfg)
lora = LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"], fan_in_fan_out=True, task_type="CAUSAL_LM")
peft_model = get_peft_model(model, lora)
total, trainable = count(peft_model)
print(f"PEFT (LoRA r=4)  : trainable {trainable:,} of {total:,} ({trainable / total:.2%})")
```

Output:

```text
full fine-tuning : trainable 937,728 of 937,728 (100.0%)
continued pre-training also updates all 937,728 weights
selective (final norm only): trainable 256 of 937,728 (0.027%)
PEFT (LoRA r=4)  : trainable 8,192 of 945,920 (0.87%)
```

**Reading the output.** Full fine-tuning and continued pre-training both train all 937,728 weights. Freezing everything except the final layer norm trains 256, which matches step 6 (0.027 per cent). LoRA at rank 4 trains 8,192, which matches step 5, and the total grows to 945,920 because the thin matrices are added next to the frozen weights, not instead of them. A wrong value here would be a trainable count equal to the total after `get_peft_model`: that means the base weights were not frozen.

**Line by line.**

- `p.requires_grad = False` freezes a weight, so the optimiser never changes it. Every selective or PEFT method is a different choice of what stays unfrozen.
- `"ln_f" in name` picks the final layer norm by its name in the GPT-2 implementation.
- `fan_in_fan_out=True` is needed because GPT-2 stores this layer transposed. Without it, peft warns and may wire the matrix the wrong way round.
- The base model is rebuilt before `get_peft_model` because the earlier loop had already frozen its weights.

Third, price in-context learning: how many words the prompt carries on every call.

```python
task = "Translate English to French:"
examples = [("sea otter", "loutre de mer"), ("peppermint", "menthe poivree"), ("plush giraffe", "girafe peluche")]
query = "cheese =>"

def build(k):
    lines = [task] + [f"{e} => {f}" for e, f in examples[:k]] + [query]
    return "\n".join(lines)

def size(text):
    return len(text.split())

calls = 1000
for name, k in [("zero-shot", 0), ("one-shot", 1), ("few-shot (3)", 3)]:
    prompt = build(k)
    print(f"{name:13s}: {size(prompt):2d} words per call, {size(prompt) * calls:,} words over {calls} calls")

print()
print(build(3))
weights_extra = 0
print("\nparameters changed by in-context learning:", weights_extra)
```

Output:

```text
zero-shot    :  6 words per call, 6,000 words over 1000 calls
one-shot     : 12 words per call, 12,000 words over 1000 calls
few-shot (3) : 21 words per call, 21,000 words over 1000 calls

Translate English to French:
sea otter => loutre de mer
peppermint => menthe poivree
plush giraffe => girafe peluche
cheese =>

parameters changed by in-context learning: 0
```

**Reading the output.** The prompt grows from 6 to 12 to 21 words as examples are added, and a thousand calls repeat that cost a thousand times (6,000, 12,000, 21,000 words). The examples are not remembered between calls. Words are only a rough stand-in for tokens; a real count uses the model's tokeniser. A realistic few-shot prompt has long examples, so the repeated cost is much larger than in this toy.

**Line by line.**

- `examples[:k]` is the only difference between the three prompts: how many solved pairs sit in front of the query.
- `weights_extra = 0` is a statement, not a measurement: nothing in this block can change a weight, which is the whole difference from fine-tuning.

## Common mistakes

1. **Judging a base model by its answers.** It feels fair to ask a base model a question and call the reply wrong. By its own objective the reply is right: the likeliest continuation of a question is often another question. Compare base and instruct versions of the same model, and use the Instruct one for answering.
2. **Calling continued pre-training "supervised".** It feels right because it is also training on data. It uses no human labels and the same objective as pre-training. Supervised fine-tuning needs input and output pairs.
3. **Treating PEFT as a different goal from fine-tuning.** It feels like another technique. It is fine-tuning that changes fewer weights; the data and objective can be the same SFT or IFT. The choice is about GPUs and storage.
4. **Using in-context learning as if it were remembered.** A few-shot prompt worked once, so it seems learned. Nothing was stored; the examples must travel with every call, which costs context and money in agent loops.
5. **Picking a model by its name.** It feels safe to trust a suffix. Families label base and instruct versions differently, so read the model card before you download.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> A base model is asked "What is 1 + 1?" and replies "What is 2 + 2?". Is the model broken?</summary>

No. Its objective is next-token prediction, and in text a question is often followed by more questions. It was never shown that a question should be followed by an answer. Instruction fine-tuning teaches that.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Name which of continued pre-training, full fine-tuning and PEFT update all the weights.</summary>

Continued pre-training and full fine-tuning update all of them. PEFT updates only a small part.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> An agent calls an LLM 50,000 times a day with a 20-example prompt. Why might fine-tuning be better than few-shot prompting?</summary>

The 20 examples are sent on every call because nothing persists in the weights. Over 50,000 calls that repeats the same long prefix, using context and cost each time. Fine-tuning pays once and puts the behaviour in the weights. Few-shot is still better when the behaviour is needed on only a few calls or changes often.

</details>

<details>
<summary><strong>Q4 (Stretch).</strong> In the toy model, after fine-tuning, $P(\text{the})$ is 0.909. What would it be if the three solved pairs were repeated only twice each?</summary>

Counting by hand: "the" follows "of france ?" in only one of the three pairs per repeat, so 2 times. "what" still follows 2 times. $P(\text{the}) = 2 / 4 = 0.5$. Fewer fine-tuning examples leave the base behaviour as likely as the new one, which is why the amount of instruction data matters.

</details>

## Go deeper

- Jurafsky and Martin, "Speech and Language Processing", chapters 7 and 10, from the course reading list.
- Alammar and Grootendorst, "Hands-On Large Language Models", chapter 12, from the course reading list.
- Hugging Face Transformers documentation, "Fine-tune a pretrained model" (huggingface.co/docs/transformers/training), from the course reading list.
- The GPT-3 paper, "Language Models are Few-Shot Learners", is the source of the in-context learning chart. It was not re-opened for this chapter.

The reading list is from the course material; none of these were re-checked on the day of writing.

## Check yourself

- I can say why a base model continues a quiz list and what changes after instruction fine-tuning.
- I can name the six fine-tuning terms and give an example model for each.
- I can tell continued pre-training from supervised fine-tuning by the data and the objective.
- I can write a zero-shot, a one-shot and a few-shot prompt, and say what they cost on every call.
- I can say why in-context learning does not replace fine-tuning in an agent loop.

## Where to go next

Next is [Instruction fine-tuning](/docs/bits/llm-for-gen-ai/session-3/instruction-fine-tuning), which builds the instruction data. A related chapter on the cost side is [PEFT and adapters](/docs/bits/llm-for-gen-ai/session-3/peft-and-adapters).
