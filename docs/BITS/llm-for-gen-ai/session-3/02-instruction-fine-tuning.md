---
id: bits-llm-instruction-tuning
title: "Instruction fine-tuning: building instruction data and teaching a model to follow it"
sidebar_label: "2 · Instruction fine-tuning"
sidebar_position: 2
slug: /bits/llm-for-gen-ai/session-3/instruction-fine-tuning
description: "How instruction datasets are written, converted, generated and filtered (Dolly-15K, FLAN, Alpaca, Self-Instruct), how one record is stored as JSONL and rendered into a model template, and why a base model needs this stage."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** BITS AIMLCZG536, Module 2 (Pre-training and fine-tuning)

**In one line.** Instruction fine-tuning trains a base model on many (instruction, input, output) records so that a question is followed by an answer, and the real work is building that dataset: by hand, by converting old datasets, by generating it with a stronger model, or by a mix.

:::tip Before you start

- Why a base model continues a quiz list instead of answering, and where SFT and IFT sit among the fine-tuning types ([Types of fine-tuning](/docs/bits/llm-for-gen-ai/session-3/fine-tuning-types)).
- Data annealing as a pre-training stage ([Pre-training data](/docs/bits/llm-for-gen-ai/session-2/pre-training-data)).
- Next-token prediction as the objective ([Pre-training objectives](/docs/bits/llm-for-gen-ai/session-2/pre-training-objectives)).

Reading time: about 40 minutes. After this chapter you can:

- write one training record in the instruction, input, output schema and render it into a model-specific template;
- name the four ways to build an instruction dataset and give a real dataset for each;
- explain why the loss is computed only on the response tokens, and why a tiny dataset overfits.

:::

## In 30 seconds

Think of a call-centre trainee who has read every manual but never answered a customer. To train them you do not hand over more manuals. You give them solved cases: "Customer said this, the right reply was that." Instruction fine-tuning is a pile of solved cases for a model. Each case has an instruction, sometimes an input, and the correct output. Writing thousands of cases by hand is slow and costly, so teams also convert old datasets into cases, or ask a stronger model to write them and then check the result.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Instruction | What the model is asked to do | "Rate this review" |
| Input | The material the instruction works on; may be empty | "This was a horrible place to eat!" |
| Output | The correct response the model should learn | "This is a negative review." |
| Schema | The agreed set of fields in every record | `instruction`, `input`, `output` |
| JSONL | One JSON record per line of a text file | 52,000 lines for 52,000 examples |
| Chat or instruction template | The model-specific tags that wrap a record into one string | `[INST] ... [/INST]` |
| Template conversion | Rewriting an existing labelled dataset into instruction format | SQuAD turned into instructions |
| Synthetic data | Training text written by a stronger model | Alpaca |
| Seed task | A hand-written starting task that a pipeline expands | 175 seed tasks in Self-Instruct |
| Loss mask | Ignoring prompt tokens when computing the loss | Only the answer tokens are scored |

## Why instruction fine-tuning

```mermaid
flowchart LR
  P["Prompt:<br/>What is 1 + 1?"] --> B["Base model<br/>observed: next-token prediction"]
  B --> W["Continuation:<br/>more quiz lines"]
  P --> I["Instruction-tuned model<br/>desired: instruction following"]
  I --> R["2"]
```

Take any pre-trained base model and ask "What is 1 + 1?". The expected answer is 2. Surprisingly, you may get something else, because the observed behaviour is next-token prediction. The behaviour we want is instruction following. How do we get it? We fine-tune the model, and for that we create a fine-tuning dataset made of instructions and outputs.

## The idea in plain words

An instruction record has two or three parts. The instruction says the task. The input, when there is one, gives the material. The output is the answer you want. After enough records, the model learns the pattern "text shaped like an instruction is followed by an answer". It then handles instructions it has not seen before, as long as they look like the ones it trained on.

## Worked example, step by step

One tiny training step by hand, with a character-level model, to see what "learn to answer" scores.

1. Take the pair ("2+2", "4"). Write the prompt as `Q:2+2` then a new line then `A:`. That prompt is 8 characters: `Q`, `:`, `2`, `+`, `2`, a new line, `A`, `:`.
2. The answer is `4` followed by a full stop, 2 characters. The whole training sequence is $8 + 2 = 10$ tokens.
3. Mark the 8 prompt tokens as "ignore" and keep the 2 answer tokens as targets. The loss is the average over those 2 tokens only, not over 10.
4. Why mask? The model should learn to produce answers, not to produce questions. If the 8 prompt tokens were scored, a model that gets good at writing "Q:" lines would look good for the wrong reason.

Then the dataset growth arithmetic for a hybrid pipeline.

5. Self-Instruct starts from 175 seed tasks and ends with 52,000 examples after filtering. $52\,000 / 175 = 297.1$, so each seed task fed about 297 final examples.
6. Alpaca's 52K examples came from one stronger model, text-davinci-003, with no human authoring of the records themselves.

In words: the loss counts only the answer, and the dataset can be grown about three hundred times from a small hand-made seed.

## What an instruction dataset looks like

The picture shows two records from the same dataset. Many tasks live in one dataset.

<Infographic
  src="/img/bits-llm/s3-s07-1.png"
  alt="Instruction data with many tasks: a question answering record with an instruction and an output, and a sentiment analysis record with an instruction, an input and an output"
  caption="The green record has no input; the purple record needs one, the review to rate"
/>

- Task one is question answering. The instruction is "What are large language models?" and the output is an answer.
- Task two is sentiment analysis. The instruction is "Rate this review", the input is "This was a horrible place to eat!", and the output is "This is a negative review."
- For every task you want your LLM to follow, you have to create such an instruction dataset, and then fine-tune. Likewise you can create any task.
- Every task can be executed by an LLM. Sentiment analysis is a classification task, not a generative task, but a generative model can do classical NLP tasks.
- There are other choices. You can use classical machine learning, deep learning, an encoder-based model, or an existing LLM that is fine-tuned on such an instruction dataset. You decide when you design an application, by what fits your use case better.

```mermaid
flowchart TD
  T["A task you want"] --> Q{"Task type?"}
  Q -->|"classification"| C["Classical ML, encoder model,<br/>or instruction-tuned LLM"]
  Q -->|"generation"| G["Instruction-tuned LLM"]
  C --> D["Pick by quality, cost,<br/>and what the application needs"]
  G --> D
```

### A question a reader would ask: are ChatGPT and Gemini tuned on every task?

They do many things, and the quality of the answer changes with the model type you choose. The providers publish what a model can do, as a selling point, not the tasks it was trained on. OpenAI, Anthropic and Google do not publish their training details, because they are selling a service. To learn how models are trained, look at open models: the Llama 3 and Qwen3 technical reports say how they were trained and why you get a given answer.

:::note Added for this site
A closed model's weights are not downloadable, so you cannot fine-tune them yourself in the sense used in this module. Some providers offer a hosted fine-tuning service for selected models, with their own rules. Check the provider's documentation for what is allowed.
:::

## How instruction datasets are built

The dataset has to be generated. There are four ways.

```mermaid
flowchart LR
  H["Human authoring<br/>Dolly-15K"] --> D["Instruction dataset"]
  C["Template conversion<br/>FLAN from NLP datasets"] --> D
  S["Synthetic generation<br/>Alpaca"] --> D
  Y["Hybrid pipeline<br/>Self-Instruct"] --> D
```

| Way | What happens | Example |
| --- | --- | --- |
| Human authoring | Experts or annotators write instruction and response pairs from scratch | Databricks Dolly-15K (15,000 examples) |
| Template conversion | An existing labelled NLP dataset, such as SQuAD, is rewritten into instruction format by a script | FLAN |
| Synthetic generation | A stronger teacher LLM, for example Llama 3.1 405B or GPT-4, writes instructions, answers, or both | Alpaca, 52K examples from text-davinci-003 |
| Hybrid pipeline | A small gold set, then synthetic expansion, then validation and filtering, then the final dataset | Self-Instruct, 175 seed tasks to 52K |

- Human authoring is the slow one.
- Template conversion uses data that already exist and rewrites it by scripting.
- For synthetic generation you take a stronger LLM. Alpaca is publicly available.
- The hybrid way creates a small gold dataset, perhaps by a human annotator, and expands it synthetically. Once an LLM creates the data you need to filter or validate it. Then you get the instruction fine-tuning dataset. Self-Instruct is both a paper and a dataset, and it uses this hybrid pipeline.
- IFT data is commonly stored as JSONL, one record per line, and loaded directly with the Hugging Face `load_dataset("json", ...)`.

## Template conversion: SQuAD 2.0 into instructions

SQuAD 2.0 is a question-answering dataset: a context, a question, and an answer. It is raw data. You can write a script that converts it into an instruction fine-tuning dataset.

```mermaid
flowchart LR
  R["Raw SQuAD 2.0 record<br/>context, question, answer"] --> S["Script"]
  S --> J["Stored JSON record<br/>model-agnostic"]
  J --> T["Template rendering<br/>model-specific"]
  T --> M["Training string"]
```

1. Choose one common instruction for all examples: "Answer the question using only the information in the context. If the answer is not present, say 'The answer is not present in the provided context.'"
2. The context becomes part of the input, and the question also goes in the input.
3. The output is the actual answer. For an unanswerable question the output is the fixed "not present" sentence.
4. Add the task type and the source dataset as two more fields. While scripting, you can convert any existing NLP dataset this way.

The raw record on the slide is: context "The Eiffel Tower is located in Paris, France. It was constructed between 1887 and 1889. It stands 330 metres tall.", question "When was the Eiffel Tower built?", answer "between 1887 and 1889". The stored record is a standard JSON format that anyone can use. It never changes, whichever model you train. The rendering is different for each model.

### JSON, JSONL and model templates

- This stored record is the standard, model-agnostic JSON format.
- A model-specific format is also possible, for instance Mistral Instruct. It does not use the JSON format. It uses its own format with start and end tags.
- JSON and JSONL both exist. JSONL, one record per line, is the more popular one, and many datasets on Hugging Face come that way.
- You can search Hugging Face datasets and pick one for any fine-tuning purpose. In the assignment the task is to pick a raw dataset and pre-process it.

:::warning
The Mistral tags in the block below follow the course slide. The exact tags and spaces differ between model versions, and the tokeniser's own chat template on the model card is the reference. They were not checked against the current Mistral model card for this chapter.
:::

## Self-Instruct, step by step

Self-Instruct is a semi-automated process for instruction-tuning a pre-trained language model using instructional signals from the model itself. The base model is GPT-3. The picture is in four steps.

<Infographic
  src="/img/bits-llm/s3-s10-1.png"
  alt="Self-Instruct pipeline: 175 seed tasks go into a task pool; step 1 generates an instruction; step 2 identifies whether it is a classification task; step 3 generates an instance output-first for classification or input-first otherwise; step 4 filters and returns the good ones to the task pool"
  caption="Follow the loop: the task pool grows each round with filtered tasks the model wrote itself"
/>

```mermaid
flowchart TD
  S["175 seed tasks<br/>1 instruction and 1 instance each"] --> P["Task pool"]
  P --> G1["Step 1: generate a new instruction"]
  G1 --> G2{"Step 2: classification task?"}
  G2 -->|"yes"| O["Step 3: output-first<br/>class label, then input"]
  G2 -->|"no"| I["Step 3: input-first<br/>input, then output"]
  O --> F["Step 4: filtering"]
  I --> F
  F --> P
```

- **Given:** 175 seed tasks, each with one instruction and one instance.
- **Objective:** generate new instructions, generate examples for each instruction, and classify whether the generated instruction is a classification task.
- **Step 1, instruction generation.** An LLM call, for each task, generates an instruction. Example: "Give me a quote from a famous person on this topic."
- **Step 2, task identification.** Is it a classification task or not? "Give me a quote from a famous person on this topic" is not a classification task, so it goes down the "no" branch.
- **Step 3, instance generation.** Another LLM call generates the instance. For the quote task, the instruction is "give me the quote on this topic", the input is the topic ("the importance of being honest") and the output is the generated quote. Instruction, input and output are created by multiple LLM calls: the first creates the instruction, the second creates an instance for the instruction.
- **The classification branch.** For "Find out if the given text is in favour of or against abortion", this is a classification task, so another LLM call creates a class label first and then an input that fits it.
- **Step 4, filtering.** The good ones go back to the task pool.
- The whole process is automated. The task pool was created by humans with these details, and the LLM creates the more synthetic data.
- Synthetic data generation is very common, and with a powerful LLM it is easy. You still have to think about validation, by scripting or by a pipeline. That is a separate topic.

:::note Correction
The talk describes step 2 as a simple machine-learning classifier. In the pipeline picture the model call is marked with an LM icon, so the identification may also be done by the language model itself with a few examples. The picture does not settle it, and the Self-Instruct paper was not opened for this chapter.
:::

### A question a reader would ask: how does zero-shot help if nothing is trained?

Zero-shot prompting is not training. It works because the model was trained to follow instructions: the instruction alone is often enough, and sometimes one or two examples make the answer better. That is called an emergent capability; it cannot be predicted, and people found it by experiment. It does not always give good results, but often it does. Look at the model's capabilities, and try zero-shot, one-shot and two-shot, all the combinations. More on this comes in the prompting module.

## Questions about the stage itself

**Why does a base model generate new questions instead of an answer?** Because of the next-token prediction behaviour. The corpus contains questions followed by questions, so that is a likely continuation. It is a probability, not a fixed outcome, and the quiz-list continuation is an example, not something that must always happen. To see it, pick a base model that is not trained on instruction following, an older one such as GPT-2. Nowadays models publish extended pre-training or fine-tuned versions only, unless they release "base" and "instruct" as separate variants. Today it is difficult to find the behaviour in recent models.

**Is it because of too little data?** No. It is that behaviour, next-token prediction, and nothing else. "What is 1 + 1?" is a question. How would the model know it is a question that it should answer? Pre-training takes raw data and converts it into tokens, and that is all. It does not keep the boundary "this is a question, this is the answer". Documents may contain question-and-answer text, but everything is turned into tokens, so a question-answer dataset is also running text. The model sees a sequence of words. It does not know that a question must be followed by an answer. That is why we have this fine-tuning stage.

```mermaid
flowchart LR
  R["Raw documents"] --> T["Tokens<br/>one running sequence"]
  T --> L["Next-token loss<br/>no question or answer boundary"]
  L --> B["Base model"]
  B --> F["Instruction fine-tuning<br/>records with an explicit output"]
  F --> I["Instruct model"]
```

**Is instruction fine-tuning one type of supervised fine-tuning?** Yes. The Jurafsky and Martin book calls instruction fine-tuning supervised fine-tuning. Today all supervised fine-tuning is instruction fine-tuning, and the models that are published are generally the instruction-tuned versions, so that you can ask a question and it understands that it has something to follow. The textbook says it like this: nowadays SFT is IFT.

**Is data annealing a post-training step?** No. It is a stage of pre-training, generally the third and last stage, but it varies from model to model. Llama 3 is the example, and it uses data annealing as part of pre-training. It is not post-training. You can borrow the concept in fine-tuning, because you must decide a data mixture there too, but it is generally not used, since fine-tuning data is supervised and already labelled.

**Can one recipe have several rounds in fine-tuning?** Yes. You can fine-tune first on outputs of a bigger model and afterwards on a very small, golden dataset. That is a recipe you can design. The standard data-handling steps are generally used for pre-training, but anything can be borrowed anywhere: Llama 3 used an LLM as a judge for data filtering, and synthetic data creation can be borrowed too.

**What is the ideal data size?** There is no rule of thumb. It should not be very small compared with your base model, and you have to think about overfitting. That is the reason nobody does full fine-tuning nowadays, and it is always parameter-efficient fine-tuning, which comes next.

## Why this leads to PEFT

Creating the dataset used to need human annotators, so it was expensive. Today you can pay a powerful LLM to write a lot of synthetic data, and the cost is not that high. The problem is the fine-tuning infrastructure. With a larger fine-tuning dataset and full fine-tuning you have to invest in GPUs. The models are very big, from 3 or 5 or 8 billion parameters up to GPT-3 with 175 billion, and full fine-tuning means that the whole model is updated over several epochs. The next chapter, [PEFT and adapters](/docs/bits/llm-for-gen-ai/session-3/peft-and-adapters), picks up here.

## Code you can run

Python 3.12 with torch 2.15.0 and transformers 5.23.0, run on 2026-11-15 on CPU. Every block is self-contained.

First, one record stored as a JSONL line and rendered into the Mistral-style template of the slide.

```python
import json

context = ("The Eiffel Tower is located in Paris, France. "
           "It was constructed between 1887 and 1889. It stands 330 metres tall.")
question = "When was the Eiffel Tower built?"
instruction = ("Answer the question using only the information in the context. "
               "If the answer is not present, say 'The answer is not present in the provided context.'")

record = {
    "instruction": instruction,
    "input": f"Context: {context}\n\nQuestion: {question}",
    "output": "The Eiffel Tower was built between 1887 and 1889.",
    "task_type": "question_answering",
    "source_dataset": "squad_v2",
}

def mistral(rec):
    return f"<s>[INST] {rec['instruction']}\n{rec['input']} [/INST]\n{rec['output']}</s>"

def alpaca(rec):
    return (f"### Instruction:\n{rec['instruction']}\n\n### Input:\n{rec['input']}\n\n"
            f"### Response:\n{rec['output']}")

line = json.dumps(record)
print("one JSONL line, characters:", len(line), "| newlines inside it:", line.count("\n"))
back = json.loads(line)
print("round trip equal:", back == record)
print()
print(mistral(record))
print()
print("Mistral template characters:", len(mistral(record)), "| Alpaca-style characters:", len(alpaca(record)))
print("same record, same keys:", sorted(record))
```

Output:

```text
one JSONL line, characters: 478 | newlines inside it: 0
round trip equal: True

<s>[INST] Answer the question using only the information in the context. If the answer is not present, say 'The answer is not present in the provided context.'
Context: The Eiffel Tower is located in Paris, France. It was constructed between 1887 and 1889. It stands 330 metres tall.

Question: When was the Eiffel Tower built? [/INST]
The Eiffel Tower was built between 1887 and 1889.</s>

Mistral template characters: 389 | Alpaca-style characters: 411
same record, same keys: ['input', 'instruction', 'output', 'source_dataset', 'task_type']
```

**Reading the output.** The record is 478 characters on one line, and the line holds no raw newline: `json.dumps` writes the line breaks inside the strings as `\n`, which is why one record can occupy exactly one line of a JSONL file. The round trip is equal, so nothing is lost on saving. The two templates wrap the same words differently, 389 and 411 characters, while the stored record, with its five keys, stays the same. A wrong value would be a newline count above zero: it would split one record across two lines and break `load_dataset("json", ...)`.

**Line by line.**

- `json.dumps(record)` is what makes one record one line. The newlines inside the input are escaped.
- `mistral(rec)` and `alpaca(rec)` read the same fields. Switching models changes only this function, never the stored data.
- `sorted(record)` prints the keys alphabetically, so the order shown is not the order stored.

Second, template conversion: a script that turns raw SQuAD-style records, including one with no answer, into instruction records.

```python
import json

INSTRUCTION = ("Answer the question using only the information in the context. "
               "If the answer is not present, say 'The answer is not present in the provided context.'")
MISSING = "The answer is not present in the provided context."

raw = [
    {"context": "The Eiffel Tower is in Paris. It was built between 1887 and 1889.",
     "question": "When was the Eiffel Tower built?",
     "answers": ["between 1887 and 1889"]},
    {"context": "The Eiffel Tower is in Paris. It was built between 1887 and 1889.",
     "question": "Who designed the Statue of Liberty?",
     "answers": []},
    {"context": "Mount Everest is 8,849 metres tall and lies on the border of Nepal and China.",
     "question": "How tall is Mount Everest?",
     "answers": ["8,849 metres"]},
]

def convert(item):
    answer = item["answers"][0] if item["answers"] else None
    output = f"{answer[0].upper()}{answer[1:]}." if answer else MISSING
    return {
        "instruction": INSTRUCTION,
        "input": f"Context: {item['context']}\n\nQuestion: {item['question']}",
        "output": output,
        "task_type": "question_answering",
        "source_dataset": "squad_v2",
    }

records = [convert(item) for item in raw]
text = "\n".join(json.dumps(r) for r in records)
lines = text.split("\n")
print("records:", len(records), "| lines in file:", len(lines))
for r in records:
    q = r["input"].split("Question: ")[1]
    print(f"{q:40s} -> {r['output']}")
unanswerable = sum(r["output"] == MISSING for r in records)
print("unanswerable records:", unanswerable, "of", len(records))
print("instruction is identical in all records:", len({r["instruction"] for r in records}) == 1)
```

Output:

```text
records: 3 | lines in file: 3
When was the Eiffel Tower built?         -> Between 1887 and 1889.
Who designed the Statue of Liberty?      -> The answer is not present in the provided context.
How tall is Mount Everest?               -> 8,849 metres.
unanswerable records: 1 of 3
instruction is identical in all records: True
```

**Reading the output.** Three raw records become three lines. The question about the Statue of Liberty has no answer in its context, so the output is the fixed refusal sentence. One of three records teaches the model to say "not present" instead of inventing something. The single shared instruction is the common instruction used for every example. If the refusal share were zero, a model trained on this data would never learn to decline. The answers read "Between 1887 and 1889." because the script only capitalises the extracted span; a better script would write a full sentence, as the slide record does.

**Line by line.**

- `item["answers"][0] if item["answers"] else None` handles the SQuAD 2.0 case of an empty answer list, which is what makes it "2.0".
- `answer[0].upper()` capitalises the span and the f-string adds the full stop. It is the smallest possible template, and it shows where you would put a better one.
- The final `set` comparison checks that the instruction field really is common to every record.

Third, the training step itself with a real library: a tiny GPT-2 style model built from a configuration, trained on six arithmetic pairs with the prompt tokens masked from the loss.

```python
import torch
from transformers import GPT2Config, GPT2LMHeadModel

torch.manual_seed(0)
pairs = [("1+1", "2"), ("2+2", "4"), ("3+3", "6"), ("4+4", "8"), ("5+5", "10"), ("6+3", "9")]
held_out = ("7+1", "8")
chars = sorted(set("".join(q + a for q, a in pairs + [held_out]) + "Q:A=\n."))
stoi = {c: i + 1 for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
PAD = 0

def encode(q, a):
    prompt = f"Q:{q}\nA:"
    ids_p = [stoi[c] for c in prompt]
    ids_a = [stoi[c] for c in a + "."]
    ids = torch.tensor([ids_p + ids_a])
    labels = torch.tensor([[-100] * len(ids_p) + ids_a])
    return ids, labels

cfg = GPT2Config(vocab_size=len(chars) + 1, n_positions=32, n_embd=64, n_layer=2, n_head=2,
                 bos_token_id=0, eos_token_id=0, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
model = GPT2LMHeadModel(cfg)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

def response_loss(q, a):
    ids, labels = encode(q, a)
    with torch.no_grad():
        return model(ids, labels=labels).loss.item()

def answer(q):
    ids = torch.tensor([[stoi[c] for c in f"Q:{q}\nA:"]])
    out = model.generate(ids, max_new_tokens=4, do_sample=False, pad_token_id=0)
    return "".join(itos.get(i, "?") for i in out[0, ids.shape[1]:].tolist())

ids, labels = encode("2+2", "4")
print("tokens in sequence:", ids.shape[1], "| scored by the loss:", int((labels != -100).sum()))
print("before: loss on training answers", round(sum(response_loss(*p) for p in pairs) / len(pairs), 3))
print("before: answer to '2+2' ->", repr(answer("2+2")))
for step in range(200):
    for q, a in pairs:
        ids, labels = encode(q, a)
        loss = model(ids, labels=labels).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
print("after : loss on training answers", round(sum(response_loss(*p) for p in pairs) / len(pairs), 3))
print("after : answer to '2+2' ->", repr(answer("2+2")))
print("after : answer to held-out '7+1' ->", repr(answer("7+1")), "(correct is '8.')")
print("after : loss on held-out answer", round(response_loss(*held_out), 3))
```

Output:

```text
tokens in sequence: 10 | scored by the loss: 2
before: loss on training answers 2.996
before: answer to '2+2' -> '::::'
after : loss on training answers 0.006
after : answer to '2+2' -> '4.42'
after : answer to held-out '7+1' -> '2...' (correct is '8.')
after : loss on held-out answer 7.642
```

**Reading the output.** The sequence has 10 tokens and the loss scores only 2, the 8 prompt and 2 answer split from steps 1 to 3. Before training the loss is 2.996 and the model prints a row of colons. After 200 passes the loss on the training answers is 0.006 and the answer to "2+2" starts with the right "4." This is the lesson of the stage: the model went from continuing to answering. Two warnings come with it. The answer to "2+2" continues with "42", because no stop token was trained, so the model does not know when to stop. And the held-out question "7+1" is answered "2..." with a loss of 7.642, so six pairs were memorised, not learned. A tiny dataset overfits. This is the data-size point: why a dataset should not be very small compared with the model.

**Line by line.**

- `labels = ... [-100] * len(ids_p) + ids_a` is the loss mask. The value `-100` is what the library ignores when it averages the loss, so only the answer tokens are scored.
- `a + "."` appends a full stop as the end marker. It is a poor stand-in for an end-of-sequence token, which is why generation does not stop.
- `resid_pdrop=0.0` and the other dropout settings are switched off so that the run is repeatable and the memorisation is easy to see.
- `do_sample=False` makes generation greedy, so the answer is the same on every run.

## Common mistakes

1. **Scoring the prompt as well as the answer.** It feels natural to train on the whole string. The model then spends capacity learning to write instructions. Mask the prompt so only the response counts.
2. **Treating the template as part of the data.** It feels simpler to store the rendered string. Then you cannot switch to another model without redoing the data. Store the model-agnostic record and render at training time.
3. **Trusting synthetic data without filtering.** A strong model wrote it, so it looks right. It also repeats itself and makes mistakes. Filter and validate, as in Self-Instruct step 4.
4. **Writing a dataset of only answerable questions.** Every record looks helpful. The model then never learns to say that the answer is not there. Include unanswerable records, as SQuAD 2.0 does.
5. **Expecting a few hundred records to generalise.** The loss goes down, so it seems learned. The held-out answer in the run above shows memorisation. Use more varied data, or train fewer weights.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Which fields does a record need for "Rate this review", and which one may be empty for "What are large language models?"</summary>

Instruction, input and output. The review text is the input. For the open question there is nothing to work on, so the input may be empty.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Match each dataset to its way of being built: Dolly-15K, FLAN, Alpaca, Self-Instruct.</summary>

Dolly-15K: human authoring. FLAN: template conversion of existing NLP datasets. Alpaca: synthetic generation from a stronger model. Self-Instruct: hybrid, a gold seed set expanded by a model and then filtered.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A sequence has 30 prompt tokens and 12 answer tokens. How many tokens does the loss average over, and why?</summary>

Twelve. The 30 prompt tokens are masked with the ignore value, so only the answer tokens count. The model is trained to produce the answer, not to reproduce the prompt.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why is one JSONL record always one line even when the text has line breaks?</summary>

JSON writes a line break inside a string as the two characters backslash and n. The count of real newline characters in the serialised line is therefore zero, and the file can be read line by line.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> A team fine-tunes on 5,000 hand-written records and sees the training loss near zero but poor answers on new questions. What happened, and what are two fixes?</summary>

The model memorised the records, as the held-out run above did. Fixes: add more varied data (for instance synthetic records, filtered), or train fewer weights with PEFT. Early stopping also helps. The fact that the loss on held-out data is high is the signal to check.

</details>

## Go deeper

- Jurafsky and Martin, "Speech and Language Processing", chapters 7 and 10 (the course reading list).
- Alammar and Grootendorst, "Hands-On Large Language Models", chapter 12.
- "SELF-INSTRUCT: Aligning Language Models with Self-Generated Instructions", and "Multitask Prompted Training Enables Zero-shot Task Generalization", from the paper list of the course material.
- "Super-NaturalInstructions: Generalization via Declarative Instructions on 1600+ NLP Tasks" and "Cross-task generalization via natural language crowdsourcing instructions", from the same list.
- Hugging Face TRL documentation, "SFT Trainer" (huggingface.co/docs/trl/sft_trainer), for training on records like these.

These titles are from the course material and were not re-opened on the day of writing, so the dataset sizes in this chapter are as given on the course slides.

## Check yourself

- I can write one instruction record with its three fields and the two extra fields.
- I can name the four ways to build an instruction dataset and one dataset for each.
- I can convert a question-answering record into the schema, including an unanswerable one.
- I can explain why a base model sees no boundary between question and answer.
- I can say why the loss is masked on the prompt and why a small dataset memorises.

## Where to go next

Next is [PEFT and adapters](/docs/bits/llm-for-gen-ai/session-3/peft-and-adapters), which cuts the cost of fine-tuning. A related chapter, if you want the first stage again, is [Types of fine-tuning](/docs/bits/llm-for-gen-ai/session-3/fine-tuning-types).
