---
id: bits-conv-s2-generation-limits
title: "How an LLM generates, how it is built, and where it fails"
sidebar_label: "3 · Generation, training and limits"
sidebar_position: 3
slug: /bits/conversational-ai/session-2/generation-training-and-limits
description: "Next-token generation and sampling, the three stages of building an LLM, and the limits (hallucination, knowledge cut-off, context window) that agents work around."
tags: [bits, conversational-ai]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** An LLM writes a response one token at a time by scoring every token in its vocabulary and picking one; it is built in stages (pretraining, fine-tuning, alignment), and because its weights are frozen afterwards it hallucinates, does not know recent events and sees only a limited context window, which is why agents give it tools.

:::tip Before you start
- You should know what a transformer stack and a token are: see [Transformer architecture](/docs/bits/conversational-ai/session-2/transformer-architecture) and [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows).
- You should have met the limits of LLMs once already: see [Building blocks and LLM limits](/docs/bits/conversational-ai/session-1/building-blocks-and-llm-limits).
- Reading time about 25 minutes, plus 5 minutes to run the two small demos.
- After this chapter you can trace one generation step from query to token, name the sampling strategies, list the stages of building an LLM, and explain each limitation with its mitigation.
:::

## In brief

- **Generation** is a loop: the query is tokenised, the model scores every token in its vocabulary, one token is picked, and the loop repeats.
- **Sampling strategy** decides which token is picked: greedy decoding, random sampling, top-k or top-p.
- **Building an LLM** has three stages: prepare data and implement the architecture, pretrain a foundation model, then fine-tune it into a classifier or an assistant.
- **A frozen model** is like an intelligent scholar kept in a closed room with no books, phone or laptop. It answers only from what it learned before the door was closed.
- **Limits**: hallucination, knowledge cut-off, a finite context window, inconsistent outputs and prompt injection. Each has a mitigation that later sessions teach.
- **Prompting** steers the model without touching its weights, unlike training and fine-tuning.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Next-token prediction | Choosing the token that should follow the text so far | "The sky is" then "blue" |
| Vocabulary | The full set of tokens the model knows | About 50,000 tokens |
| Greedy decoding | Always pick the token with the highest probability | Always "from" in the flamingo example |
| Sampling | Pick a token at random, weighted by its probability | "from" 54 times in 100, "the" 36 times |
| Foundation (base) model | A model after pretraining only, which can complete text | Writes the next word, does not follow orders |
| Fine-tuning | Further training on a labelled dataset for a task | A classifier or a personal assistant |
| Parameters | The learned weights of the model | Query, key, value and output matrices, feed-forward weights |
| Knowledge cut-off | The model knows nothing after its training data ends | It cannot say today's temperature |
| Hallucination | A confident but wrong answer | A wrong sum stated firmly |
| Context window | The amount of text the model can see at once | A prompt that must fit in it |

## How an LLM generates a response

- **Where this comes from**: the diagram is taken from the book Hands-On Large Language Models by Alammar and Grootendorst, which is freely available online and describes the basic concepts well.
- **Most of the time we use decoder-only architectures** for all kinds of generative models.
- **The query** is the input: "Why are flamingos pink?"
- **Step 1, tokenisation**: the query is split into tokens.
  - "Why" is one token.
  - "are" is another token.
  - "flamingo" is one token, and "s" is another.
  - "pink" is one token.
  - The question mark is one token.
  - There is no morphological analysis (no splitting of words by grammar rules): the tokeniser just cuts the text.
- **Step 2, the model**: the tokens go into a large language model, which has a stack of transformers and a language-model head.
- **The head** produces a probability distribution over every token in the vocabulary, as shown in the earlier illustration.
  - If the vocabulary has 50,000 tokens, it generates a probability for each of the 50,000.
  - The most probable tokens are the prominent ones.
  - In the diagram the token "from" has the highest probability, so the next token predicted is "from", and that is the output.
- **The loop**: the chosen token is appended to the input and the model runs again (autoregressive generation, meaning each output becomes part of the next input).

<Infographic src="/img/bits-conv/s2-generation-loop.png" alt="The generation pipeline: query, tokenizer, tokens, large language model, a bar chart of token probabilities and a single output token" caption="Read top to bottom: the bars show the probability of each vocabulary token; the tallest ('From') is the output." />

- **Reading the figure**: the query becomes tokens, the model gives each vocabulary token a probability (long bars are likely tokens, short bars like "TV" and "bike" are unlikely), and a sampling strategy picks one token from the top candidates.

The same steps drawn as a loop, with the feedback that makes generation autoregressive.

```mermaid
flowchart LR
  Q["Query<br/>Why are flamingos pink?"] --> TK["Tokenise"]
  TK --> M["Transformer stack<br/>+ language-model head"]
  M --> PR["Probability for every<br/>vocabulary token"]
  PR --> SP["Sampling strategy<br/>picks one token"]
  SP --> OUT["Output token"]
  OUT -->|"append to input"| TK
```

**Figure: the generation loop.**

## Sampling strategies

- **A sampling strategy** is how you choose a token from the top candidates.
- **There are different strategies.**
  - **Greedy decoding**: always choose the highest-probability token.
  - **Random sampling**: choose at random, weighted by the probabilities.
  - **Top-k and top-p**: restrict the choice to the top tokens first, as shown in the earlier illustration.
- **These are all different sampling strategies available**, and greedy decoding is the simplest of them.

How the strategies relate, following the correction below.

```mermaid
flowchart TB
  P["Token probabilities"] --> T["Temperature reshapes them"]
  T --> G["Greedy decoding:<br/>take the single best token"]
  T --> K["Top-k: keep the k best tokens"]
  T --> N["Top-p: keep the smallest set<br/>whose probabilities add up to p"]
  T --> R["Random sampling:<br/>weighted draw from all tokens"]
  K --> S["Sample from what is left"]
  N --> S
```

**Figure: sampling strategies.**

:::note Correction
Greedy decoding and sampling are not exclusive "pick from the top n" rules. Greedy takes the single best token. Top-k keeps the k best tokens, top-p keeps the smallest set of tokens whose probabilities add up to p, and both then sample from what is left. Temperature reshapes the probabilities before any of this.
:::

## Building an LLM: three stages

- **We have three stages to build an LLM.**
  - **Stage 1**: prepare the data and implement the architecture (data preparation and sampling, the attention mechanism).
  - **Stage 2**: pretrain the model on unlabelled text. Once pretrained, it is called a **foundation model** or **base model**.
  - **Stage 3**: train further on the base model. This is post-training, called **fine-tuning**.
- **Fine-tuning** lets you build the model, based on the requirement, as a classifier or as a personal assistant.
- **Based on the data**, the model can also be multi-modal (generating images as well), whatever you want.
- **Scope**: our discussion is about conversation, so it is limited to text.
- **In short**: prepare the data and implement the architecture, then pretrain on unlabelled text to get the foundation (base) model.

<Infographic src="/img/bits-conv/s2-generation-build-stages.png" alt="Three stages of building an LLM: building blocks, pretraining into a foundation model, and finetuning into a classifier or a personal assistant" caption="Follow the arrows left to right: Stage 1 builds, Stage 2 pretrains, Stage 3 finetunes into a classifier or a personal assistant." />

- **Reading the figure**: a classifier is fine-tuned with a dataset that has class labels; a personal assistant (chat model) is fine-tuned with an instruction dataset.

The three stages and what each produces.

```mermaid
flowchart LR
  S1["Stage 1<br/>Prepare data +<br/>implement architecture"] --> S2["Stage 2<br/>Pretrain on<br/>unlabelled text"]
  S2 --> FM["Foundation (base) model<br/>text completion"]
  FM --> S3["Stage 3<br/>Fine-tune"]
  S3 -->|"labelled classes"| CL["Classifier"]
  S3 -->|"instruction dataset"| PA["Personal assistant"]
```

**Figure: building an LLM in three stages.**

## What pretraining updates

- **When you pretrain, all the parameters are updated.** Parameters are all the weights, for example:
  - the query matrix, the key matrix, the value matrix and the output matrix of attention;
  - the feed-forward network.
  - Every one of these areas has neurons and weights.
- **The values of these weights are called parameters**, as you already know.
- **After pretraining the parameters are frozen.**
- **If you fine-tune, the parameters are updated once again**, and then frozen again.
- **Even so, the model is only updated with the dataset it was trained on.** It cannot have access to, for example, your Excel environment. That is one of the limitations of LLMs.

## From pretraining to capabilities

- **What data is used for training?**
  - Crawl the internet and extract the text.
  - Take datasets from books.
  - Extract text from Wikipedia.
  - Use research articles.
- **Trillions of words** are collected across these sources.
- **The data is pre-processed**: it is curated, redundancies are removed and it is filtered. All of this happens before pretraining.
- **That data is used to pretrain the LLM**, and the result is the foundation model.
- **Those models can only do text completion**: they generate the next word.
- **If you fine-tune again with a labelled dataset**, you get a fine-tuned model.
- **In the life of an LLM it undergoes different kinds of training**: pretraining, fine-tuning, then alignment.
  - Alignment uses reinforcement-style training.
  - There are many algorithms in this stage.
- **The capability at every stage is different.**
  - The base (pretrained) LLM has its own capabilities, which are not enough for any end use, so we fine-tune it.
  - Each stage is discussed one by one later, when it is required.

<Infographic src="/img/bits-conv/s2-generation-pretrain-capabilities.png" alt="Raw unlabelled text trains a pretrained foundation model with text completion and few-shot capabilities; labelled data trains a finetuned LLM for classification, summarisation, translation and assistants" caption="Left: raw text in. Middle: the foundation model. Right: the labelled dataset below it produces the finetuned model." />

- **Reading the figure**: pretraining gives text completion and few-shot ability; fine-tuning on a smaller labelled dataset adds classification, summarisation, translation and assistant skills.

The data path described in words, from sources to a fine-tuned model.

```mermaid
flowchart LR
  W["Web crawl, books,<br/>Wikipedia, research articles"] --> PP["Pre-process:<br/>curate, deduplicate, filter"]
  PP --> PT["Pretraining<br/>(all parameters updated)"]
  PT --> FM["Foundation model"]
  LD["Labelled dataset"] --> FT["Fine-tuning<br/>(parameters updated again)"]
  FM --> FT
  FT --> AL["Alignment"]
  AL --> FIN["Frozen model"]
```

**Figure: from raw data to a frozen model.**

:::note Added for this site
Alignment is usually done with reinforcement learning from human feedback or similar methods. The class only named it ("reinforcement alignment") and deferred the detail.
:::

## Limitations of LLMs

### ChatGPT then and now

- **Compare ChatGPT across its life**: 2022, 2023, 2024 and now. Its performance today is far, far better than in 2022.
- **In 2022** it gave wrong answers very confidently.
  - Even a simple maths problem got a confident wrong answer.
  - That is **hallucination**.
  - It had no access to the external world and no calculator.
- **Today it is far better** because of:
  - the kind of training it has gone through;
  - the kind of augmentation it has received;
  - access to external tools and APIs, so it can fetch data from the outside world;
  - memory, so it remembers.

### Hallucination

- **Hallucination**: a fluent, confident answer that is wrong or unsupported.

### Knowledge cut-off

- **Knowledge cut-off**: no knowledge of events after the training data ends.
- **Once training happens, all the parameters are frozen** because the model is no longer being updated.

### The scholar in a closed room

- **Analogy**: an LLM is like one bright, intelligent student.
  - Imagine that student kept in a closed room.
  - We have given no books, no mobile and no laptop, nothing.
  - Whenever we ask a question, the student answers whatever he has learned so far.
- **The LLM is very similar.** All its intelligence is in the frozen weights.
  - During training and fine-tuning the parameters get updated. That is how our brain is updated with knowledge.
  - Similarly the weights get updated with the knowledge in the input data.
- **A very intelligent scholar inside a closed room**, with no access to anyone: you give questions and he gives whatever answer he has learned so far. That is the knowledge cut-off.
- **Now ask Claude, a chatbot, or Google** "what is the temperature today".
  - It gives the temperature in Bangalore or Delhi today.
  - That does not come from what the model has learned. It has to access a weather API and fetch the answer.
- **In the analogy**, that means giving the scholar a mobile so he can call somebody, or a laptop so he can browse and bring back the answer.
  - When the current answer is needed, the model must be given access to tools and APIs, for example the weather API.
  - It goes and fetches the weather in Bangalore today and gives the answer.
- **A standalone LLM** is like an intelligent scholar in a closed room. It will not have any recent information.
- **Mitigation**: we give it hands, which means retrieval and tool calls.

The temperature question as a request path.

```mermaid
sequenceDiagram
  participant U as User
  participant M as LLM (frozen weights)
  participant W as Weather API
  U->>M: What is the temperature today?
  M->>W: Tool call: weather for Bangalore
  W-->>M: Current temperature
  M-->>U: Answer built from the tool result
```

**Figure: giving the scholar a phone.**

### Context window

- **Context window**: the place where the LLM can see data at once.
- **If the context window is small**, you cannot give detailed information. That is one limitation.
- **If it is large, that is also a problem** (more text to attend to, so details can be missed).
- **How to handle it**: there are many algorithms, and every proprietary model comes with its own.
  - They are discussed in a later session about memory management.

### Inconsistent outputs

- **Inconsistent outputs**: the same prompt can give different answers or formats.
- **This was a bigger problem before.** Now it gives more consistent outputs, but the wording of the sentence changes every time.

### Prompt injection

- **Prompt injection**: how to protect the LLM from it.
- **Related control question**: how to control the output of the AI, so that it does not answer every query. This is also very important.

### Mitigations

- **These are the limitations and these are the mitigations.** All of them are learned across the course: one session, one mitigation.

:::note Correction
Frozen weights explain the knowledge cut-off, but hallucination has a separate cause: the model is trained to produce the most likely next token, not to check facts. Retrieval and tools reduce it, they do not remove it. Context windows are also limited both ways: too small cannot hold the detail, and very long ones can still lose details in the middle.
:::

## Part 2 begins: prompting strategies

- **What is prompting?** The query, the instructions to the LLM.
- **There are different kinds of prompting techniques.** One of the questions is in what format you give the instructions.
- **Definition**: defining the input prompt to steer an LLM to produce the desired output, without changing the model weights.
- **No parameter update**: parameter (weight) updates take place whenever you see words like training or fine-tuning.
  - Those words mean the internal architecture, the weights and biases, will be updated.
  - In prompting nothing in the architecture is touched.
  - You have your trained, fine-tuned model, you ask the query, and the model gives the response.
Training and prompting side by side.

```mermaid
flowchart LR
  subgraph TR["Training and fine-tuning"]
    D["Dataset"] --> U["Weights updated"]
  end
  subgraph PR["Prompting"]
    Q["Query or instructions"] --> F["Frozen model"]
    F --> R["Response"]
  end
```

**Figure: training changes the weights, prompting changes only the input.**

- **Asking the query** is one way of prompting. The next chapter takes this up: [Prompting techniques](/docs/bits/conversational-ai/session-2/prompting-techniques).

## More from the course material

- **The limitations table**: the five limitations with what each means and the usual mitigation.

| Limitation | What it means | Typical mitigation |
| --- | --- | --- |
| Hallucination | Fluent but false or unsupported content | Ground answers with retrieval (RAG); validate outputs |
| Knowledge cut-off | No knowledge of events after the training data ends | Retrieval and tool calls (search, APIs) |
| Context-window limits | Finite tokens per call; mid-context details can be missed ("lost in the middle") | Summarise history; retrieve only the relevant chunks |
| Inconsistent outputs | The same prompt can give different answers or formats | Lower temperature; structured outputs; schema validation |
| Prompt injection | Malicious text in the input overrides instructions | Separate instructions from data; filter inputs; least-privilege tools |

- **Sources named on the slide**: Ji et al. (2023), Liu et al. (2024) and Greshake et al. (2023).
- **Generation, in the slide's words**:
  - At its core, an LLM predicts the next token given the input text.
  - A tokeniser splits the input into tokens (words or sub-words), so unseen words can still be handled.
  - The model scores every vocabulary token, and a sampling strategy picks one.
  - The chosen token is appended to the input and the loop repeats (autoregressive generation).
- **Building and capabilities**: the build and capability figures come from Raschka (2024).

## Code you can run

:::warning Offline stand-in
A real LLM cannot run here: it needs a downloaded model. The two programs below use a hand-made table of next-token probabilities, so they show the loop and the sampling rules, not a real model. All numbers come from running these programs.
:::

The first program builds a tiny bigram table (each token maps to the tokens that may follow it) and generates "why are ..." sentences greedily and by sampling.

```python
import random

bigram = {
    "why": {"are": 1.0},
    "are": {"flamingos": 0.7, "birds": 0.3},
    "flamingos": {"pink": 0.8, "tall": 0.2},
    "birds": {"pink": 0.5, "loud": 0.5},
    "pink": {"?": 0.6, "from": 0.4},
    "tall": {"?": 1.0},
    "loud": {"?": 1.0},
    "from": {"?": 1.0},
}

def next_token_greedy(token):
    options = bigram[token]
    return max(options, key=options.get)

def next_token_sampled(token, rng):
    options = bigram[token]
    return rng.choices(list(options), weights=list(options.values()))[0]

def generate(start, pick, limit=8):
    tokens = [start]
    while tokens[-1] != "?" and len(tokens) < limit:
        tokens.append(pick(tokens[-1]))
    return " ".join(tokens)

print("greedy 1:", generate("why", next_token_greedy))
print("greedy 2:", generate("why", next_token_greedy))

for seed in range(5):
    rng = random.Random(seed)
    print("sampled seed", seed, ":", generate("why", lambda t: next_token_sampled(t, rng)))

counts = {}
rng = random.Random(0)
for _ in range(1000):
    sentence = generate("why", lambda t: next_token_sampled(t, rng))
    counts[sentence] = counts.get(sentence, 0) + 1
for sentence, n in sorted(counts.items(), key=lambda kv: -kv[1]):
    print(n, sentence)
```

- **Reading the output**
  - Greedy decoding gives the same sentence every run: `why are flamingos pink ?`. The same prompt gives the same answer.
  - Sampling with seeds 0 to 4 gives different sentences, for example `why are birds pink ?` and `why are birds loud ?`.
  - Over 1000 sampled sentences the most common is `why are flamingos pink ?` (329). By hand its probability is $0.7 \times 0.8 \times 0.6 = 0.336$, and the count is close to that.
  - The least common, `why are birds pink from ?` (53), has probability $0.3 \times 0.5 \times 0.4 = 0.06$, so about 60 in 1000 is expected.
- **Line by line**
  - `bigram` is the stand-in for the language-model head: each token maps to a probability for the next token.
  - `next_token_greedy` takes the option with the highest probability.
  - `next_token_sampled` draws one option, weighted by those probabilities, using a seeded random generator so the run repeats.
  - `generate` appends the chosen token to the list and loops until the question mark. This is the autoregressive loop.

The second program turns four scores into probabilities and shows how temperature, top-k and top-p change which tokens can be chosen. The scores are made up to mimic the figure (from, the, TV, bike).

```python
import math
import random

scores = {"from": 3.0, "the": 2.6, "TV": 0.8, "bike": 0.2}

def softmax(scores, temperature):
    scaled = {t: s / temperature for t, s in scores.items()}
    peak = max(scaled.values())
    exps = {t: math.exp(v - peak) for t, v in scaled.items()}
    total = sum(exps.values())
    return {t: e / total for t, e in exps.items()}

for temperature in (0.5, 1.0, 2.0):
    probs = softmax(scores, temperature)
    print("temperature", temperature, {t: round(p, 3) for t, p in probs.items()})

def top_k(probs, k):
    kept = dict(sorted(probs.items(), key=lambda kv: -kv[1])[:k])
    total = sum(kept.values())
    return {t: p / total for t, p in kept.items()}

def top_p(probs, p):
    kept, running = {}, 0.0
    for t, q in sorted(probs.items(), key=lambda kv: -kv[1]):
        kept[t] = q
        running += q
        if running >= p:
            break
    total = sum(kept.values())
    return {t: q / total for t, q in kept.items()}

probs = softmax(scores, 1.0)
print("top_k 2:", {t: round(p, 3) for t, p in top_k(probs, 2).items()})
print("top_p 0.9:", {t: round(p, 3) for t, p in top_p(probs, 0.9).items()})
rng = random.Random(1)
draws = [rng.choices(list(top_k(probs, 2)), weights=list(top_k(probs, 2).values()))[0] for _ in range(1000)]
print({t: draws.count(t) for t in ("from", "the")})
```

- **Reading the output**
  - At temperature 1.0 the probabilities are from 0.543, the 0.364, TV 0.060, bike 0.033.
  - At temperature 0.5 the leader grows to 0.682. At temperature 2.0 it falls to 0.417 and the tail grows (bike 0.103). Low temperature is closer to greedy, high temperature is more random.
  - Top-k with $k = 2$ keeps from and the, renormalised to 0.599 and 0.401.
  - Top-p with $p = 0.9$ keeps the same two tokens, because $0.543 + 0.364 = 0.907$ is the first running total that reaches 0.9.
  - Drawing 1000 samples from the top-k set gives from 587 and the 413, close to 599 and 401.
- **Line by line**
  - `peak` is subtracted before `math.exp` so large scores cannot overflow; it does not change the result.
  - `top_p` adds tokens from the most likely downward and stops as soon as the running total reaches p.
  - Both filters divide by the kept total, so the probabilities sum to 1 again.

## Common mistakes

- **Thinking the model looks facts up.** It feels right because answers are fluent. The model predicts likely tokens from frozen weights, so give it retrieval or tools for current or checkable facts.
- **Expecting the same answer every time.** It feels right because computers are deterministic. With sampling the same prompt can differ; lower the temperature or use greedy decoding when you need repeatability.
- **Treating a foundation model as an assistant.** It feels right because both are "the LLM". A base model only completes text; fine-tuning and alignment make it follow instructions.
- **Calling prompting "training".** It feels right because the output changes. Prompting changes no weights; training and fine-tuning do.
- **Assuming a bigger context window solves memory.** It feels right because more text fits. Details can still be missed, so summarise history and retrieve only the relevant chunks.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> List the steps from a query to one output token.</summary>

The query is tokenised, the tokens go through the stack of transformers, and the language-model head gives a probability for every token in the vocabulary. A sampling strategy picks one token, which is the output. It is then appended to the input and the loop repeats.

</details>

<details>
<summary><strong>Q2 (Medium).</strong> Why can an LLM not tell you today's temperature, and how does a chatbot still answer?</summary>

Its weights were frozen when training ended, so it knows nothing after the cut-off. The chatbot answers by calling a tool, such as a weather API, and using the result. In the closed-room analogy, the scholar is given a phone or laptop.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> In the demo, greedy decoding always gives `why are flamingos pink ?`, yet sampling gives it only 329 times in 1000. Why?</summary>

Greedy takes the best token at every step. Sampling follows the probabilities, so the chain 0.7, 0.8, 0.6 has a joint probability of 0.336, which matches about 329 in 1000.

</details>

<details>
<summary><strong>Q4 (Stretch).</strong> Which parameters change during pretraining, during fine-tuning and during prompting?</summary>

During pretraining all the parameters change (attention query, key, value and output matrices and the feed-forward network), then are frozen. Fine-tuning updates them again. Prompting changes none of them: it only changes the input.

</details>

## Check yourself

- I can describe one generation step from query to token.
- I can name greedy decoding, random sampling, top-k and top-p.
- I can list the three stages of building an LLM and what each produces.
- I can explain the knowledge cut-off with the closed-room scholar.
- I can match each limitation to a mitigation.
- I can say why prompting does not change model weights.

## Where to go next

- Next: [Prompting techniques](/docs/bits/conversational-ai/session-2/prompting-techniques).
- Related: [Transformer architecture](/docs/bits/conversational-ai/session-2/transformer-architecture) for what happens inside the stack, and [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization) for how the query becomes tokens.
