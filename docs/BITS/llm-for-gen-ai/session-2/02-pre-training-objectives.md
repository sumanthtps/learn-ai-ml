---
id: bits-llm-pre-training-objectives
title: "Language models landscape and pre-training objectives"
sidebar_label: "2 · Landscape and objectives"
sidebar_position: 2
slug: /bits/llm-for-gen-ai/session-2/pre-training-objectives
description: "A map of language models, then how a large language model learns from raw text: self-supervised labels, the three pre-training objectives, teacher forcing, cross-entropy loss and perplexity."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';
import BitsAttentionMaskLab from '@site/src/components/viz/BitsAttentionMaskLab';

> **Source:** BITS AIMLCZG536, Module 2 (LLM Training)

**In one line.** Pre-training turns a huge pile of raw text into a model by asking it, trillions of times, to predict the next token; the labels come free from the text, and the loss and perplexity tell you how well it is doing.

:::tip Before you start

- You know what a token is and how a tokenizer turns text into IDs ([Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization)).
- You know how token embeddings and position embeddings feed a Transformer ([Embeddings and positions](/docs/bits/llm-for-gen-ai/session-1/embeddings)).
- You know what the LM head and the context length are ([LM head and context length](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length)).

Reading time: about 40 minutes. After this chapter you can:

- place a named model on the landscape and name the objective of each architecture family;
- turn raw text into (input, label) pairs and compute the cross-entropy loss and perplexity of a model on them, by hand and in PyTorch;
- explain why teacher forcing with a causal mask trains every position in one pass, and what happens without the mask.

:::

## In 30 seconds

A child learns a language by hearing it, long before anyone hands them a grammar book. Pre-training works the same way. The model reads enormous amounts of text and keeps guessing the next word; every wrong guess nudges its weights. Nobody writes labels, because the next word is already in the text. Think of it as a fill-in-the-blank workbook that writes itself: any sentence you find becomes a page of exercises, with the answers printed on the back.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Pre-training | The first, largest training stage: next-token prediction on a huge general corpus | A base model that only continues text |
| Post-training | Later stages that turn the base model into something useful | Instruction tuning, preference alignment |
| Self-supervised learning | Supervised learning where the labels are cut out of the input itself | Input "model", label "learns" |
| Training token | One token of the corpus, which is also one training example | A corpus of 14 tokens gives 13 examples |
| Masked language modelling (MLM) | Hide some tokens and predict them from both sides | "`[MASK]` quick brown fox" predicts "the" |
| Causal language modelling (CLM) | Predict the next token from the previous ones only | "the quick" predicts "brown" |
| Teacher forcing | In training, feed the true previous token at each position, not the model's own guess | Position 3 sees the real word 2 |
| Cross-entropy loss | Average of $-\log P(\text{true next token})$ over positions | True token got 0.5, loss 0.6931 |
| Perplexity | $\exp(\text{loss})$: how many equally likely choices the model is torn between | Loss 1.3863 gives perplexity 4 |
| Encoder-only, decoder-only, encoder-decoder | The three Transformer shapes | BERT, GPT and Llama, T5 |

<Infographic
  src="/img/bits-llm/landscape-three-families.svg"
  alt="The Transformer block wired three ways: encoder-only (bidirectional attention, MLM, BERT and RoBERTa), decoder-only (causal attention, CLM, GPT and Llama) and encoder-decoder (cross-attention, seq2seq and span corruption, T5 and BART), each with the tasks it is best at, above a separate row for the three openness levels."
  caption="Read each column top to bottom: one building block, three wirings, one objective each. The openness row at the bottom is independent of the architecture."
/>

## The idea in plain words

Imagine you are handed a library and told to build a model that writes like it. Nobody has time to label anything. So you invent a game: cover the next word of every sentence, ask the model to guess it, then uncover it. The covered word is the label. The text supplies its own answers.

The game is not the goal. Nobody needs a machine that only guesses next words. But to guess well, the model must learn grammar ("the cats" is followed by "are", not "is"), facts ("the capital of France is" is followed by "Paris") and meaning. Those are what we wanted.

Because every token position is a free exercise, the game scales to trillions of tokens. The same game can be played in three ways, one per Transformer shape. Hide a word in the middle and look at both sides (encoder-only). Hide a span and write it back (encoder-decoder). Hide everything to the right and write on (decoder-only). The rest of the chapter takes these in turn.

## Worked example, step by step

Two small calculations carry the chapter: the loss, and the three attention masks.

**Loss and perplexity by hand.**

1. Take three positions. The model gives the true next token probability 0.5, 0.25 and 0.125.
2. Loss at each position is $-\ln p$: $-\ln 0.5 = 0.6931$, $-\ln 0.25 = 1.3863$, $-\ln 0.125 = 2.0794$.
3. Average them: $(0.6931 + 1.3863 + 2.0794) / 3 = 1.3863$. That is $L$.
4. Perplexity is $\exp(1.3863) = 4.0$. The three inverse probabilities were 2, 4 and 8; their geometric mean is the cube root of 64, which is 4.

In words: perplexity 4 means the model is, on average, as unsure as if it had to pick uniformly among 4 tokens.

**Masks by hand.** Take the source "the cat sat down" (4 tokens) and the target "le chat assis" (3 tokens). A 1 means "may look at".

1. Encoder (bidirectional): every token sees every token, 16 visible pairs out of 16.
2. Decoder (causal): token $i$ sees tokens 0 to $i$, so $1 + 2 + 3 + 4 = 10$ of 16.
3. Cross: each of the 3 target tokens sees all 4 source tokens, 12 of 12.
4. Causal softmax for "cat": the scores against "the" and "cat" are 0 and 0.707, and the two future scores are minus infinity. The weights are $1 / (1 + 2.028) = 0.330$ and $0.670$, and exactly 0 for the hidden pair.

In words: a mask is a grid of permissions; a hidden score of minus infinity gets weight exactly zero, and the visible weights still add up to 1.

<Infographic
  src="/img/bits-llm/objectives-loss-worked-example.svg"
  alt="Left, 14 tokens of text cut into X and Y shifted by one, giving 13 pairs. Right, four steps from the true-token probabilities 0.5, 0.25 and 0.125 to a loss of 1.3863 and a perplexity of 4."
  caption="Read the right column top to bottom for the arithmetic; the left column shows where the labels come from."
/>

## Context length and the map of models

The context length is the maximum length of an input that the Transformer can process. Early models were small here: BERT had 512 tokens. Today we have very long context lengths, so many more input tokens can be processed simultaneously by the LLM. The LM head chapter says more about context length, and the prompt engineering module comes back to it.

:::note Correction
BERT's limit is 512 tokens. GPT-2's limit is 1,024 tokens. Both figures come from the original model papers and were not re-opened for this chapter.
:::

The landscape of language models runs in phases. First came the early foundation models, then the GPT-2 era, then the GPT-3 era, then the open models. Every month a few more models appear, so any list goes stale quickly; this one is from October 2026.

The recent models of that date are GPT-6, Gemini 4, Gemma 4 and Opus 5.5. Mistral has come up with Mistral Large 4 after a long gap. Some of these are open and some are closed.

You have to keep track of new models. A good way is Hugging Face. Each model has a model card, there are benchmarks, and you can see what is coming up every month. The detail of each phase and of the openness levels is in the section *More from the course material* below.

## Questions at the end of the first module

**A reader would ask: can I configure the context length?** No. The context length is not a configurable parameter. It is a fixed length that a given LLM offers. Input and output combined must fit in that length.

**A reader would ask: what is the shape of the output of the LM head?** For one token the output is $1 \times V$, where V is the vocabulary size. For a sequence of N tokens it is $N \times V$. The single-token picture is for understanding what happens in next-token prediction. When all the matrix multiplications run in parallel, which is what training does, the output has one row per position of the sequence. Module 3 shows the matrix shape at every layer. At inference you only perform next-token prediction, one token at a time, so the one-token picture makes more sense there.

**A reader would ask: when a capability is "decided by the model", who decides?** The capability is fixed during training, by the publisher of the model. If you use Meta's Llama, what is decided is what Meta did during training. Nothing is decided at run time.

**A reader would ask: why does this training look different from what I know?** Language modelling training is not special: the LM head is simply a separate named piece on top of the embeddings and the Transformer. You need to know Transformer training, and module 3 covers a little of it. In neural-network courses teacher forcing is taught: during training the previous hidden state is not fed back as input, as it is when running the model. If that is unfamiliar, go back and learn the Transformer end to end.

**A reader would ask: where do I find the maximum context length of a model?** On its model card. Search for the model card of any model, for example "Llama 3 model card". You will find it on Hugging Face or on the publisher's website.

## Building a large language model, end to end

The second module covers LLM pre-training, pre-training objectives, a little about pre-training data preparation, scaling laws, domain adaptation and some case studies of how real models were pre-trained. That gives an end-to-end view of how we build a large language model.

1. **Data preparation and sampling.** The next chapter takes this.
2. **The attention mechanism.** Mostly Transformer-based architectures are used in LLMs.
3. **Choice of attention mechanism.** This is a separate block because different LLMs use different kinds of attention. The classical attention of the Transformer is what you know, but over time even attention has changed.
4. **The LLM architecture**, built from that attention. It has a tokenizer, then the Transformer, then the language modelling head.
5. **Pre-training.** Once the data and the architecture decisions are made (number of hidden dimensions, number of layers, number of attention heads, type of attention, type of tokenizer), the model is pre-trained.
6. **The training loop**, with gradient-descent-based optimisers and the usual hyperparameters, then a **standard model evaluation**: once you train the model you test it.
7. **Loading and saving** the pre-trained weights.

**Why is it called pre-training and not just training?** In CNNs, RNNs and classical machine learning you simply call it training. Sometimes people call this training too, since it is training. But LLM training has two parts: pre-training and post-training.

- **Pre-training** takes large corpora and trains for next-token prediction. While doing this it captures general knowledge, or the language capability of the language. The result is not yet useful for any task.
- **Post-training** fine-tunes it further. The pre-trained model can be fine-tuned to behave as a classifier, or as a personal assistant, an instruction-following assistant or a chatbot.

That is why we say pre-training. Every foundation model is pre-trained on the same objective, next-token prediction, and as it is the result is not useful to us. Why not is the subject of instruction tuning, which comes later. This is the high-level plan for building a usable language model. Today's focus is a little pre-training and the data preparation and sampling.

## Self-supervised learning

You know supervised learning: we have X, the inputs, and Y, the labels. In classical machine learning or deep learning the labels are given, but how do we get them? People generate them, perhaps with the help of a tool. Then we use the labels with the inputs and call it supervised learning.

In the language modelling task, what is the input and what is the label? Suppose the text is "The model learns language". In the first iteration the input is "model" and the label is "learns". In the next iteration the input is "model learns" and the label is "language". That is X and that is Y.

So we do not need humans to create the labels. The labels are already there; it is only a matter of how we build the dataset. The labels come from the text itself, so this is called **self-supervised learning**. There is still a supervised signal, but humans did not generate it. It is already part of the data, and we just write a script to organise raw text into X and Y. The labels are implicit in the text.

Fine-tuning comes next. The pre-trained model is trained further, and for that we need training examples, which yields a fine-tuned model. In CNNs this idea was called transfer learning; here we call it fine-tuning. The general knowledge, or language capability, of the pre-trained model is transferred to the fine-tuning step. We do not create another model and we add no layers. We take the same model and train it further, which is the post-training or fine-tuning part, and we get a fine-tuned model.

Self-supervised learning is what happens in pre-training. For fine-tuning you will need to generate the labels. Fine-tuning comes later.

**Every token in the corpus is a free training example.** That is why the word "large" appears, and why every model has been trained on very many tokens. We do not size the dataset in rows, kilobytes, gigabytes or terabytes. We count **training tokens**: how many tokens were used to train this model, because every token is an example.

Compare other data. In a CSV file of structured data every row is a training example, and you count how many rows you have: 10,000, 50,000 or 1 lakh (100,000). For images you count images. For text you count tokens.

## The pre-training objectives

We have now said what kind of learning pre-training is: self-supervised. Every training has an objective. We define the objective function, from it we define the loss, and then we reduce the loss by backpropagation. That is why it is called the pre-training objective: you define an objective function, define the loss from it, and reduce it with a gradient-based method so that learning improves. This is the classical machine learning pipeline.

**Encoder-only models** (BERT-based) use **masked language modelling**. You take a text, mask out certain words and predict them. It is a fill in the blanks. It is language modelling because you predict tokens, but the tokens are masked in the input text. This course does not go into detail here, because it concentrates on generative AI with LLMs, and you have already done encoder-only models.

**Encoder-decoder models** came next, with the T5 architecture. The objective is quite similar to masked language modelling, but rather than a single token it blanks out several consecutive tokens, which we call a **span**, and predicts the span. This is **span corruption**: you corrupt, which means mask, a few consecutive tokens and predict them. It is also called the denoising objective.

**Decoder-only models.** Today almost every model we use is decoder-only. Large language models in particular are decoder-only, although there are hybrid architectures too. Their objective is **causal language modelling**, which is nothing but next-token prediction.

For example, the input is "second law of robotics :". Predict the next output. The output is appended to the input, "second law of robotics : a", and the next output is predicted. Every predicted token is appended to the input before the next token is predicted. That is causal language modelling.

**A reader would ask: can a masked blank be anywhere?** Yes. In MLM and span corruption it is a fill in the blank, and the blank can come anywhere in the text, at random.

MLM and CLM are both language modelling, because both predict tokens, words. In the masked case there are blanks, and the training objective is to predict those tokens. In the first iteration the wrong tokens are predicted. Over the iterations the model learns to predict the right ones. The blanks are made by masking tokens, hence the name. In causal language modelling the architecture is decoder-only, and the blank is only at the end: you predict the next token.

## Training a decoder-only LLM: inference versus teacher forcing

Take one Transformer. Say the input sentence is "So long and thanks for". This is a decoder-only LLM, so the objective is causal language modelling, or next-token prediction. Every position produces an output. The output at the first position is "long", and "long" is the input at the next position. Its output is "and", which is the input to the next position, whose output is "thanks", and so on.

During **inference** the predicted output Y-hat becomes the input to the next position, at every position. During **training** we do something else: **teacher forcing**.

The reason is parallel training. If we had to wait for the first token to be processed and its output generated, then feed that output to the second position to get another output, training would be very slow. At inference this is fine, because we do not have the words yet. In training we have the entire corpus. Take one sentence of the corpus: at every position the input is the true previous token, not the model's own guess. At inference the input at a position is the model's own prediction from the previous step. If we followed that in training, it would take a very long time.

So in training the connection from output to next input, drawn as a feedback arrow in the inference picture, is removed. We already have the inputs, so attention can be computed in parallel at every position, and Y-hat is generated in parallel. All the Transformer layers and attention computations run, and a Y-hat comes out at each position.

We also have the ground truth. We compute the loss between Y and Y-hat, the classical **cross-entropy loss** per token, and then take the average cross-entropy loss. The ground truth is already with us, so we can use it directly as the input to the next position. We do not wait for Y-hat to be generated and fed forward.

If you know the decoder-only architecture, you will remember that the output of the previous step becomes the input of the next step. Here we already have the output, the ground truth, so teacher forcing speeds up the training and lets it run in parallel.

The loss is still the classical cross-entropy, because the final layer is still a softmax layer, which produces Y-hat.

<Infographic
  src="/img/bits-llm/landscape-three-masks.svg"
  alt="Three attention masks as grids of ones and zeros: bidirectional with 16 of 16 visible, causal lower triangle with 10 of 16, cross-attention 3 by 4 with 12 of 12, and the softmax of the row for cat giving 0.330 and 0.670."
  caption="Compare the causal grid with the bidirectional one first, then follow the row of cat through the bottom panel."
/>

:::note Added for this site
Parallel training only works because of the causal mask. The grid above shows it: in the lower triangle, position $i$ sees tokens 0 to $i$ and nothing later. Remove the mask and every position can read its own answer. The code section prints this failure.
:::

## Cross-entropy loss and perplexity

For the predicted token we have the actual (ground-truth) token. We compute the negative log-likelihood loss per token, take the average, and during training try to reduce it. The formula is the cross-entropy loss over $T$ tokens, which is the negative log-likelihood of the next token. It is written probabilistically as the probability of the next token given all the previous tokens. That is the next-token prediction.

$$
L = -\frac{1}{T} \sum_{t=1}^{T} \log P(w_{t+1} \mid w_1, \dots, w_t)
$$

$$
\text{Perplexity} = \exp(L)
$$

In words: at each position, look up the probability the model gave to the true next token, take its negative log, and average over positions. Perplexity undoes the log.

Another number that is generally reported during training is **perplexity**, which is the exponential of the loss, $e$ raised to $L$. There are other formulas, but you can calculate perplexity from the loss, and it is nothing but $e^L$. The lower the perplexity, the better the next-token prediction. When you watch the training of models, perplexity is one of the numbers you want to look at: lower is better. Lower perplexity means lower loss.

That is the classical training. Teacher forcing was introduced in RNNs, which is why this chapter spends little time on it: it is a recap of what you have already done.

## The modern LLM development pipeline

So far this was the pre-training objective and how the loss is reduced. The entire LLM development pipeline has a pre-processing stage, a pre-training stage and a post-training stage, with optimisation across the stages.

**Pre-processing** is not the classical NLP clean-up of removing or keeping punctuation, lower-casing or keeping sentence case. Modern LLM pipelines add filtering, synthetic data generation and data mixing. The next chapter covers these.

**Pre-training is itself divided into stages**: long-context training, continued pre-training, a high-quality stage and knowledge distillation.

**Post-training** has fine-tuning, which is supervised fine-tuning, reinforcement learning with human feedback, and direct preference optimisation. The last two come after the mid-semester, in the module on preference alignment. Supervised fine-tuning is learned immediately after this module.

That is the modern LLM pipeline. Traditional and modern pre-training differ like this:

| | Traditional pre-training | Modern pre-training |
| --- | --- | --- |
| Data | Text only, from a simple pipeline. PDF files, web files, text and markdown must be combined into one training pipeline | Very different sources: books, web crawls, mathematics, code, multimodal data, synthetic data, and multimodal integration |
| Stages | One | Staged: first general knowledge, then reasoning, then long-context processing |
| Core objective | Next-token prediction | Next-token prediction |

Whether pre-training is traditional or modern, at every stage the objective stays the same: next-token prediction. After pre-training comes post-training, where instruction tuning and preference alignment happen.

## More from the course material

The detail below fills in the phases, the openness levels and the three families.

### Language models landscape

The models fall into three broad phases.

**Early foundation models (late 2010s).**

- **ELMo**: pre-training with LSTMs (long short-term memory networks, a kind of recurrent network). Fine-tuning the pre-trained model helps downstream tasks.
- **BERT**: pre-training with the Transformer. Fine-tuning again helps tasks.
- **Google's T5** (11B parameters): casts every task as text-to-text. Classification, translation and question answering all become "text in, text out".

The idea of this phase is "pre-train once, fine-tune per task". One model is pre-trained on general text, then adapted with a small labelled dataset for each task.

**Embracing scaling, and more closed.**

- **OpenAI's GPT-2** (1.5B): fluent text and the first signs of zero-shot ability, doing a task with no examples. It had a staged release: the full model was published only after smaller versions.
- **Scaling laws** gave hope and predictability for scaling. The Kaplan law showed that loss falls smoothly and predictably as model size, data and compute grow.
- **OpenAI's GPT-3** (175B): in-context learning, meaning the model learns a task from examples written in the prompt. It was closed.
- **Google's PaLM** (540B): massive scale, but undertrained.
- **DeepMind's Chinchilla** (70B): compute-optimal scaling laws. For a fixed compute budget, a smaller model trained on more tokens beats a larger model trained on fewer.

"Undertrained" is meant in Chinchilla's sense: for its size, PaLM saw fewer training tokens than a compute-optimal recipe would use. The [scaling laws chapter](/docs/bits/llm-for-gen-ai/session-2/scaling-laws) works through the arithmetic.

**Open models.**

- **EleutherAI**: open datasets (The Pile) and open models (GPT-J).
- **Meta's OPT** (175B): a replication of GPT-3, with lots of hardware issues during training.
- **Hugging Face and BigScience's BLOOM**: focused on careful data sourcing.
- **Meta's Llama models**, **Alibaba's Qwen models**, **DeepSeek's models** and **AI2's OLMo 2**.

### Levels of openness

"Open" is not one thing. Three levels are useful.

| Level | Examples | What you get |
| --- | --- | --- |
| Closed models | GPT, Gemini, Claude | API access only |
| Open-weight models | Llama, DeepSeek, Qwen | Weights available, a paper with architecture details, some training details, no data details |
| Open-source models | OLMo | Weights and data available, a paper with most details (but not necessarily the rationale or the failed experiments) |

The level decides what you can do. With a closed model you can call it, but you cannot inspect its tokenizer, change its weights or run it on your own hardware. With an open-weight model you can run it, fine-tune it and continue its pre-training, but you cannot check what it was trained on. Only an open-source model lets you study the data as well. Even then, the reasons behind design choices and the experiments that failed are usually missing.

### Recent models

The table lists recent releases as given in the course material, October 2026.

| Model family | Key release | Primary strength |
| --- | --- | --- |
| OpenAI | GPT-6 | Deep reasoning, tool use, and long-horizon research tasks |
| Google | Gemini 4 | Complex problem-solving, multimodal understanding, and tool-based workflows |
| Google | Gemma 4 | Open-weight reasoning, multimodal understanding, and agentic workflows |
| Anthropic | Claude Opus 5.5 | Long-context reasoning, coding, and sustained agentic work |
| Alibaba | Qwen3.x series | Open-weight dense and MoE models across sizes; a common base for fine-tuning |
| DeepSeek | DeepSeek V4.1 | Open-weight models; RL-driven reasoning lineage from DeepSeek-R1 |
| Mistral | Mistral Large 4 | Efficient sparse MoE design (public preview) |
| xAI | Grok 4.7 | Parallel multi-agent research and collaborative task execution |

MoE stands for mixture of experts: a model where each token is processed by only a few of many expert sub-networks, so only part of the parameters is active per token. RL stands for reinforcement learning.

:::note Not independently verified
The names, versions and strengths in this table are reported as listed in the course material, October 2026. They were not checked against the publishers' own pages for this chapter. This list changes every few months. Before you rely on a model, read its model card or release notes for its context length, vocabulary, licence and openness level.
:::

### The three objectives side by side

| Family | Example models | Objective | What it does |
| --- | --- | --- | --- |
| Encoder-only | BERT (Devlin et al., 2018) | Masked language modelling (MLM) | Hide about 15% of tokens; predict them using context on both sides |
| Encoder-decoder | T5 (Raffel et al., 2019) | Span corruption (denoising) | Replace spans with sentinels `<X>`, `<Y>`; the decoder generates the missing spans |
| Decoder-only | GPT-2/3, Llama 3, Qwen3, DeepSeek-V3 | Causal language modelling (CLM) | Predict the next token from the previous ones only, left to right |

Modern LLMs use CLM because next-token prediction trains generation directly, which MLM does not.

### Encoder-only models (for example BERT, RoBERTa)

Encoder-based models learn contextual understanding rather than free-form generation.

- **Architecture:** stacks of Transformer encoder blocks with bidirectional self-attention.
- **Training objective:** MLM. You randomly mask tokens and predict them using both the left and the right context.
- **Strengths:** excel at comprehension tasks such as classification, named entity recognition (NER, finding names of people, places and organisations) and sentiment analysis, because they build dense semantic representations.
- **Weaknesses:** not naturally generative. They need adapter heads or fine-tuning to produce a sequence as output.

Why does bidirectional context help understanding? In "I went to the bank to fish", the word that settles the meaning of "bank" comes after it. An encoder's vector for "bank" can use "fish". A decoder's vector for "bank" cannot, because "fish" is in its future. The failure case is generation: an encoder never learned to produce the next token from a left context alone, so asking it to write a paragraph does not work without an extra decoding component.

### Decoder-only models (for example GPT, Llama)

Decoder-based LLMs are trained to predict the next token given all previous ones. They generate a sequence of outputs one token after another, each new token conditioned on the ones before. This is called autoregression.

- **Architecture:** stacks of Transformer decoder blocks with causal masking that blocks access to future tokens.
- **Training objective:** CLM. You minimise the cross-entropy over next-token predictions.
- **Strengths:** outstanding at open-ended text generation, dialogue, code completion and story writing.
- **Weaknesses:** less efficient for classification or bidirectional reasoning.

A decoder trains on every position of a sequence at once. A 9-token sentence gives 8 next-token targets in a single pass, because the causal mask stops each position from seeing its own answer.

### Encoder-decoder models (for example T5, BART)

These models pair an encoder (MLM-like) with a decoder (CLM-like).

- **Architecture:** an encoder transforms the input into contextual representations. A decoder generates the output through cross-attention to them.
- **Training objective:** sequence-to-sequence learning, often translation or summarisation, and sometimes a span-corruption variant of MLM, as in T5.
- **Strengths:** effective for translation, summarisation and multimodal pipelines where the input and output domains differ.
- **Weaknesses:** two stacks increase training complexity and inference latency.

Span corruption differs from MLM in one way that matters. MLM hides single tokens and predicts each in place. Span corruption replaces a whole run of tokens with one sentinel token, such as `<extra_id_0>`, and the decoder writes out the hidden spans in order. The input gets shorter, and the model must produce several tokens per gap.

```mermaid
flowchart LR
  S["Source tokens<br/>the cat sat down"] --> EN["Encoder stack<br/>bidirectional self-attention"]
  EN --> H["Contextual vectors<br/>one per source token"]
  P["Target so far<br/>le chat"] --> DE["Decoder stack<br/>causal self-attention"]
  H -- "cross-attention" --> DE
  DE --> O["LM head<br/>next target token: assis"]
```

The encoder runs once over the whole source. The decoder runs once per generated token. Inside each decoder block, causal self-attention looks back over the target written so far, and cross-attention looks at every encoder vector. This is the original Transformer layout. Decoder-only models keep only the right-hand stack and drop the cross-attention.

### Are the training tokens unique?

**A reader would ask: are those tokens unique?** No. Unique tokens make up the vocabulary, which is built when the tokenizer is trained. A figure such as "15T tokens" counts every token in the data, so the word "the" counts every time it occurs. The first code block below prints both numbers for a 14-token text: 9 vocabulary entries, 14 training tokens.

## Code you can run

All blocks ran on 2026-11-08 with Python 3.12.4, torch 2.15.0, tokenizers 0.23.3 and numpy 2.5.4, on CPU in a few seconds. Each block is self-contained and seeded.

### Turn raw text into X and Y

First we cut labels out of raw text, word by word and then with a real word-level tokenizer from the `tokenizers` library.

```python
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

text = "The model learns language from text . The model learns grammar from text ."
words = text.split()

print("Word-level pairs (X -> Y):")
for t in range(1, len(words)):
    x = " ".join(words[:t])
    y = words[t]
    if t <= 4:
        print(f"  {x!r:32} -> {y!r}")
print("pairs from", len(words), "words:", len(words) - 1)

tok = Tokenizer(models.WordLevel(unk_token="[UNK]"))
tok.pre_tokenizer = pre_tokenizers.Whitespace()
trainer = trainers.WordLevelTrainer(special_tokens=["[UNK]"])
tok.train_from_iterator([text], trainer=trainer)

ids = tok.encode(text).ids
X = ids[:-1]
Y = ids[1:]
print("token ids:", ids)
print("X:", X)
print("Y:", Y)
print("vocabulary size (unique):", tok.get_vocab_size())
print("training tokens (total):", len(ids))
print("count of 'The' in the data:", ids.count(tok.token_to_id("The")))
```

```text
Word-level pairs (X -> Y):
  'The'                            -> 'model'
  'The model'                      -> 'learns'
  'The model learns'               -> 'language'
  'The model learns language'      -> 'from'
pairs from 14 words: 13
token ids: [2, 5, 4, 8, 3, 6, 1, 2, 5, 4, 7, 3, 6, 1]
X: [2, 5, 4, 8, 3, 6, 1, 2, 5, 4, 7, 3, 6]
Y: [5, 4, 8, 3, 6, 1, 2, 5, 4, 7, 3, 6, 1]
vocabulary size (unique): 9
training tokens (total): 14
count of 'The' in the data: 2
```

**Reading the output.** "The model" maps to "learns", exactly the self-supervised pair from the text. Fourteen tokens give 13 training examples, one per position except the last. Y is X shifted left by one. The vocabulary has 9 entries (8 words plus `[UNK]`), but the dataset has 14 training tokens, because "The" and five other words appear twice. If X and Y had the same first element you would have forgotten the shift, and the model would learn to copy its input.

**Line by line.**

- `X = ids[:-1]` and `Y = ids[1:]` are the whole trick: the label at position $t$ is the input at position $t + 1$.
- `WordLevelTrainer` builds the vocabulary from the text before any model exists, which is the order in real pipelines: tokenizer first, model second.

### The three objectives on one sentence

Next we turn one sentence into a training example for each objective: MLM, CLM and T5-style span corruption.

```python
import torch

words = "the quick brown fox jumps over the lazy dog".split()
n = len(words)
g = torch.Generator().manual_seed(11)

mlm_pick = torch.rand(n, generator=g) < 0.15
if not mlm_pick.any():
    mlm_pick[int(torch.randint(0, n, (1,), generator=g))] = True
mlm_input = ["[MASK]" if p else w for w, p in zip(words, mlm_pick)]
mlm_target = [w for w, p in zip(words, mlm_pick) if p]
print("MLM input :", " ".join(mlm_input))
print("MLM target:", mlm_target, "  positions:", mlm_pick.nonzero().flatten().tolist())

print("CLM pairs (context -> next token):")
for i in range(1, 4):
    print("   ", " ".join(words[:i]), "->", words[i])
print("    ... one prediction per position:", n - 1, "targets from", n, "tokens")

spans = [(2, 4), (6, 7)]
inp, tgt, last = [], [], 0
for s_id, (a, b) in enumerate(spans):
    inp += words[last:a] + [f"<extra_id_{s_id}>"]
    tgt += [f"<extra_id_{s_id}>"] + words[a:b]
    last = b
inp += words[last:]
tgt += [f"<extra_id_{len(spans)}>"]
print("span corruption input :", " ".join(inp))
print("span corruption target:", " ".join(tgt))
print("input length", len(inp), "vs original", n, "; target length", len(tgt))
```

```text
MLM input : [MASK] quick brown fox jumps over the [MASK] dog
MLM target: ['the', 'lazy']   positions: [0, 7]
CLM pairs (context -> next token):
    the -> quick
    the quick -> brown
    the quick brown -> fox
    ... one prediction per position: 8 targets from 9 tokens
span corruption input : the quick <extra_id_0> jumps over <extra_id_1> lazy dog
span corruption target: <extra_id_0> brown fox <extra_id_1> the <extra_id_2>
input length 8 vs original 9 ; target length 6
```

**Reading the output.** MLM hid 2 of the 9 tokens, "the" and "lazy". To predict "lazy" at position 7, an encoder may use "the" on its left and "dog" on its right. CLM turns the same 9 tokens into 8 next-token targets, each seeing only its left context. Span corruption replaced "brown fox" and the second "the" with two sentinels. The input shrank from 9 to 8 tokens, and the decoder must write 6 tokens, including the 2 hidden spans and a closing sentinel.

**Line by line.**

- `torch.rand(n, generator=g) < 0.15` picks each token with probability 0.15, the masking rate BERT used. With only 9 tokens this rate is noisy: other seeds pick none, which is why the fallback line forces at least one.
- `spans = [(2, 4), (6, 7)]` fixes the corrupted spans so the example is readable. T5 picks span positions at random during real pre-training.
- `tgt += [f"<extra_id_{len(spans)}>"]` adds a final sentinel that marks the end of the target.

:::note Added for this site
Real BERT pre-training does more than shown: of the chosen 15 percent, most are replaced by `[MASK]`, some by a random token and some are left unchanged, so the model cannot rely on seeing `[MASK]` at fine-tuning time. This block shows only the core idea.
:::

### The three attention masks

Now we build the three masks for "the cat sat down" and "le chat assis" and print what each token may see.

```python
import torch

src = ["the", "cat", "sat", "down"]
tgt = ["le", "chat", "assis"]
n, m = len(src), len(tgt)

bidirectional = torch.ones(n, n, dtype=torch.bool)
causal = torch.tril(torch.ones(n, n, dtype=torch.bool))
cross = torch.ones(m, n, dtype=torch.bool)

def show(name, mask, rows, cols):
    print(f"{name}  (rows = query token, columns = token it may look at)")
    print("        " + " ".join(f"{c:>6}" for c in cols))
    for r, row in zip(rows, mask.int().tolist()):
        print(f"{r:>6}  " + " ".join(f"{v:>6}" for v in row))
    print("visible pairs:", int(mask.sum()), "of", mask.numel())
    print()

show("Encoder self-attention: bidirectional", bidirectional, src, src)
show("Decoder self-attention: causal", causal, src, src)
show("Decoder cross-attention: target -> source", cross, tgt, src)

for i, word in enumerate(src):
    seen = [src[j] for j in range(n) if causal[i, j]]
    print(f"causal: {word!r:7} sees {seen}")
```

```text
Encoder self-attention: bidirectional  (rows = query token, columns = token it may look at)
           the    cat    sat   down
   the       1      1      1      1
   cat       1      1      1      1
   sat       1      1      1      1
  down       1      1      1      1
visible pairs: 16 of 16

Decoder self-attention: causal  (rows = query token, columns = token it may look at)
           the    cat    sat   down
   the       1      0      0      0
   cat       1      1      0      0
   sat       1      1      1      0
  down       1      1      1      1
visible pairs: 10 of 16

Decoder cross-attention: target -> source  (rows = query token, columns = token it may look at)
           the    cat    sat   down
    le       1      1      1      1
  chat       1      1      1      1
 assis       1      1      1      1
visible pairs: 12 of 12

causal: 'the'   sees ['the']
causal: 'cat'   sees ['the', 'cat']
causal: 'sat'   sees ['the', 'cat', 'sat']
causal: 'down'  sees ['the', 'cat', 'sat', 'down']
```

**Reading the output.** The three counts, 16, 10 and 12, are the hand counts from the worked example. The causal grid is the lower triangle: row "sat" has ones under "the", "cat" and "sat" and a zero under "down". The cross grid is $3 \times 4$, not square, because target tokens look at source tokens. If the causal grid had ones above the diagonal, a decoder could read its own answers during training.

**Line by line.**

- `torch.tril(...)` keeps the lower triangle, including the diagonal, and zeroes the rest. Each token may see itself.
- `cross = torch.ones(m, n, ...)` is all ones because the whole source exists before decoding starts. In batched code this grid would also hide padding tokens.

### The causal mask inside attention

Then we apply the causal mask by hand to a small score matrix, compare the result with PyTorch's built-in scaled dot-product attention, and change the last token to check that earlier outputs do not move.

```python
import torch
import torch.nn.functional as F

n, d = 4, 2
q = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, -0.5]])
k = q.clone()
v = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0], [-1.0, 3.0]])

scores = q @ k.T / d ** 0.5
print("raw scores q.k / sqrt(d):")
print(scores.numpy().round(3))

causal = torch.tril(torch.ones(n, n, dtype=torch.bool))
masked = scores.masked_fill(~causal, float("-inf"))
weights = torch.softmax(masked, dim=-1)
print("causal attention weights:")
print(weights.numpy().round(3))
print("weight on future positions:", weights[~causal].abs().sum().item())
print("row sums:", weights.sum(-1).numpy().round(3))

manual = weights @ v
builtin = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
print("manual output:")
print(manual.numpy().round(4))
print("matches F.scaled_dot_product_attention:", torch.allclose(manual, builtin, atol=1e-6))

v_changed = v.clone()
v_changed[3] = torch.tensor([100.0, -100.0])
k_changed = k.clone()
k_changed[3] = torch.tensor([50.0, 50.0])
after = F.scaled_dot_product_attention(q[None], k_changed[None], v_changed[None], is_causal=True)[0]
print("rows 0-2 unchanged after editing token 3:", torch.allclose(after[:3], builtin[:3]))
print("row 3 changed:", not torch.allclose(after[3], builtin[3]))

full = F.scaled_dot_product_attention(q[None], k_changed[None], v_changed[None])[0]
print("without the mask, row 0 changed:", not torch.allclose(full[0], builtin[0]))
print("row 0 without mask:", full[0].numpy().round(4))
```

```text
raw scores q.k / sqrt(d):
[[ 0.707  0.     0.707  0.354]
 [ 0.     0.707  0.707 -0.354]
 [ 0.707  0.707  1.414  0.   ]
 [ 0.354 -0.354  0.     0.354]]
causal attention weights:
[[1.    0.    0.    0.   ]
 [0.33  0.67  0.    0.   ]
 [0.248 0.248 0.503 0.   ]
 [0.313 0.154 0.22  0.313]]
weight on future positions: 0.0
row sums: [1. 1. 1. 1.]
manual output:
[[1.     0.    ]
 [0.3302 0.6698]
 [1.2552 1.2552]
 [0.4395 1.5327]]
matches F.scaled_dot_product_attention: True
rows 0-2 unchanged after editing token 3: True
row 3 changed: True
without the mask, row 0 changed: True
row 0 without mask: [ 100. -100.]
```

**Reading the output.** Row 1 of the weights is 0.33 and 0.67, the softmax of 0 and 0.707 from step 4 of the worked example. The total weight above the diagonal is exactly 0.0, and every row still sums to 1. The hand computation matches PyTorch's `scaled_dot_product_attention` with `is_causal=True`.

The last four lines are the real test. Changing token 3's key and value to huge numbers leaves outputs 0 to 2 untouched, because no earlier token may look at token 3. Without the mask, token 0 is swamped: its output becomes `[100, -100]`, the edited value. That is the leak the causal mask prevents during training.

**Line by line.**

- `scores.masked_fill(~causal, float("-inf"))` sets every hidden score to minus infinity. Since $e$ to the minus infinity is 0, softmax gives those positions zero weight.
- `q[None]` adds a batch dimension, because `scaled_dot_product_attention` expects a leading batch axis.
- `is_causal=True` asks PyTorch to build the same lower-triangular mask internally, so we do not pass one.

### Reproduce the hand-worked loss

Here we check the hand arithmetic, and that PyTorch's `cross_entropy` computes the same L.

```python
import math
import torch
import torch.nn.functional as F

p_true = torch.tensor([0.5, 0.25, 0.125])
print("per-token loss:", [round(v, 4) for v in (-torch.log(p_true)).tolist()])
L = (-torch.log(p_true)).mean().item()
print(f"L = {L:.4f}  perplexity = exp(L) = {math.exp(L):.4f}")

probs = torch.tensor([[0.5, 0.3, 0.2, 0.0],
                      [0.25, 0.25, 0.25, 0.25],
                      [0.125, 0.125, 0.125, 0.625]])
targets = torch.tensor([0, 2, 1])
logits = torch.log(probs + 1e-12)
print(f"F.cross_entropy on the same rows: {F.cross_entropy(logits, targets).item():.4f}")
```

```text
per-token loss: [0.6931, 1.3863, 2.0794]
L = 1.3863  perplexity = exp(L) = 4.0000
F.cross_entropy on the same rows: 1.3863
```

**Reading the output.** The three per-token losses and their mean are the numbers from the worked example. `F.cross_entropy` gives 1.3863 too, because each row's true token (index 0, 2, 1) has probability 0.5, 0.25 and 0.125; the other probabilities in a row do not enter the loss. If you saw 0.6021 you would have used log base 10 by mistake; perplexity is only $\exp(L)$ when $L$ uses the natural log.

**Line by line.**

- `logits = torch.log(probs + 1e-12)` turns probabilities into logits. Softmax of a log-probability row gives the row back, so this feeds known probabilities into a function that expects logits. The `1e-12` avoids `log(0)`.

### Teacher forcing: one masked pass equals a loop over positions

Now we train a tiny one-layer causal model with teacher forcing, then check that the single masked pass computes the same loss as 13 separate runs that each see only the prefix.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
words = "the model learns language from text . the model learns grammar from text .".split()
vocab = sorted(set(words))
ids = torch.tensor([vocab.index(w) for w in words])
V, d, T = len(vocab), 16, len(ids) - 1


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.pos = nn.Embedding(32, d)
        self.qkv = nn.Linear(d, 3 * d)
        nn.init.normal_(self.emb.weight, std=0.1)
        nn.init.normal_(self.pos.weight, std=0.1)

    def forward(self, x):
        n = x.shape[0]
        h = self.emb(x) + self.pos(torch.arange(n))
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        scores = q @ k.T / math.sqrt(d)
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        h = h + torch.softmax(scores, dim=-1) @ v
        return h @ self.emb.weight.T


model = TinyLM()
X, Y = ids[:-1], ids[1:]
print("vocabulary:", V, " positions:", T)
print(f"uniform guess: loss {math.log(V):.4f}  perplexity {V}")

opt = torch.optim.Adam(model.parameters(), lr=0.01)
for step in range(101):
    loss = F.cross_entropy(model(X), Y)
    if step in (0, 50, 100):
        print(f"step {step:2d}: loss {loss.item():.4f}  perplexity {math.exp(loss.item()):.3f}")
    opt.zero_grad()
    loss.backward()
    opt.step()

with torch.no_grad():
    parallel = F.cross_entropy(model(X), Y).item()
    per_pos = []
    for t in range(T):
        logits = model(X[: t + 1])[-1]
        per_pos.append(-torch.log_softmax(logits, dim=-1)[Y[t]].item())
    loop = sum(per_pos) / T

print(f"one masked pass : {parallel:.6f}")
print(f"{T} separate runs: {loop:.6f}")
print(f"difference      : {abs(parallel - loop):.1e}")
print("hardest position:", words[per_pos.index(max(per_pos))], "->", words[per_pos.index(max(per_pos)) + 1],
      f"loss {max(per_pos):.4f}")
```

```text
vocabulary: 8  positions: 13
uniform guess: loss 2.0794  perplexity 8
step  0: loss 2.1089  perplexity 8.239
step 50: loss 0.0162  perplexity 1.016
step 100: loss 0.0019  perplexity 1.002
one masked pass : 0.001866
13 separate runs: 0.001866
difference      : 0.0e+00
hardest position: learns -> grammar loss 0.0049
```

**Reading the output.** Before training the loss is 2.1089, close to the 2.0794 of a uniform guess over 8 words, which is what an untrained model should score. If step 0 were far above that, the initial weights would be too large. The masked pass and the 13 prefix runs agree to six decimals, so the mask really does stop each position from seeing later tokens.

The final perplexity of 1.002 is not a triumph: 13 positions, each with its own position embedding, are easy to memorise. The hardest position is "learns", the one word followed by two different words in the text; a model that had learned language rather than positions could not do better there than a loss of $\ln 2 = 0.693$.

**Line by line.**

- `torch.triu(..., diagonal=1)` marks every entry above the diagonal, that is, every key later than its query. Filling those with minus infinity makes their softmax weight exactly zero.
- `model(X[: t + 1])[-1]` runs the model on the prefix only and keeps the last position's prediction. That is how generation sees the text, so it is the honest reference.
- `return h @ self.emb.weight.T` is the LM head with tied weights: the embedding table, transposed, turns hidden states into logits.

### Inference: append each predicted token

Next we use the model just trained to generate, the way the "second law of robotics" example does: each predicted token is appended to the input before the next prediction.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
words = "the model learns language from text . the model learns grammar from text .".split()
vocab = sorted(set(words))
ids = torch.tensor([vocab.index(w) for w in words])
V, d, T = len(vocab), 16, len(ids) - 1


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.pos = nn.Embedding(32, d)
        self.qkv = nn.Linear(d, 3 * d)
        nn.init.normal_(self.emb.weight, std=0.1)
        nn.init.normal_(self.pos.weight, std=0.1)

    def forward(self, x):
        n = x.shape[0]
        h = self.emb(x) + self.pos(torch.arange(n))
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        scores = q @ k.T / math.sqrt(d)
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        h = h + torch.softmax(scores, dim=-1) @ v
        return h @ self.emb.weight.T


model = TinyLM()
X, Y = ids[:-1], ids[1:]

opt = torch.optim.Adam(model.parameters(), lr=0.01)
for step in range(101):
    loss = F.cross_entropy(model(X), Y)
    opt.zero_grad()
    loss.backward()
    opt.step()


def generate(prompt, steps):
    seq = [vocab.index(w) for w in prompt.split()]
    for _ in range(steps):
        with torch.no_grad():
            logits = model(torch.tensor(seq))[-1]
        nxt = int(logits.argmax())
        print(f"input: {' '.join(vocab[i] for i in seq):26} -> next: {vocab[nxt]}")
        seq.append(nxt)
    return " ".join(vocab[i] for i in seq)


print("final text:", generate("the model", 5))
print("same words, parallel (teacher forcing):", " ".join(vocab[i] for i in model(X).argmax(-1).tolist()))
```

```text
input: the model                  -> next: learns
input: the model learns           -> next: language
input: the model learns language  -> next: from
input: the model learns language from -> next: text
input: the model learns language from text -> next: .
final text: the model learns language from text .
same words, parallel (teacher forcing): model learns language from text . the model learns grammar from text .
```

**Reading the output.** Starting from "the model", each line feeds the whole text so far and takes the single most likely next token. Five steps give "the model learns language from text .". The last line shows the training view of the same model: one pass over the true tokens gives a prediction at every position at once, with no waiting.

**Line by line.**

- `logits = model(torch.tensor(seq))[-1]` runs the full sequence but keeps only the last position, because only the last position's prediction is new.
- `seq.append(nxt)` is the connection that teacher forcing removes in training.
- `logits.argmax()` is greedy choice: it always takes the most likely token. It is the simplest decoding rule, not the only one.

### What goes wrong without the mask

Last, the same kind of model is trained twice on random tokens, once with the causal mask and once without, and both are scored the way generation will see them.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

V, d, n = 8, 32, 16


class TinyLM(nn.Module):
    def __init__(self, causal):
        super().__init__()
        self.causal = causal
        self.emb = nn.Embedding(V, d)
        self.pos = nn.Embedding(n, d)
        self.qkv = nn.Linear(d, 3 * d)
        self.head = nn.Linear(d, V)

    def forward(self, x):
        h = self.emb(x) + self.pos(torch.arange(x.shape[-1]))
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        scores = q @ k.transpose(-1, -2) / math.sqrt(d)
        if self.causal:
            m = x.shape[-1]
            mask = torch.triu(torch.ones(m, m, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
        h = h + torch.softmax(scores, dim=-1) @ v
        return self.head(h)


print(f"best possible on random tokens: {math.log(V):.3f}")
for causal in (True, False):
    torch.manual_seed(0)
    model = TinyLM(causal)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for step in range(300):
        seq = torch.randint(0, V, (64, n + 1))
        loss = F.cross_entropy(model(seq[:, :-1]).reshape(-1, V), seq[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        seq = torch.randint(0, V, (256, n + 1))
        X, Y = seq[:, :-1], seq[:, 1:]
        train = F.cross_entropy(model(X).reshape(-1, V), Y.reshape(-1)).item()
        honest = sum(F.cross_entropy(model(X[:, : t + 1])[:, -1], Y[:, t]).item()
                     for t in range(n)) / n
    label = "causal mask" if causal else "no mask    "
    print(f"{label}: training-style loss {train:.3f}  loss with the future hidden {honest:.3f}")
```

```text
best possible on random tokens: 2.079
causal mask: training-style loss 2.083  loss with the future hidden 2.083
no mask    : training-style loss 0.146  loss with the future hidden 4.409
```

**Reading the output.** Random tokens cannot be predicted, so no honest model can beat 2.079. The masked model sits at 2.083 both ways. The unmasked model reports 0.146, an impossible score, because it learned to look one position ahead and copy the answer. When the future is hidden, as in generation, it scores 4.409: worse than guessing, because it never learned to predict. A training loss far below what the data allows is the signature of leaked labels.

**Line by line.**

- `seq = torch.randint(0, V, (64, n + 1))` draws fresh random sequences each step, so there is nothing to memorise; the only way to a low loss is to cheat.
- `model(X[:, : t + 1])[:, -1]` again scores each position from its prefix alone, for a batch of 256 sequences.

## Try it in the lab

Pick a mask and click a token to watch which positions it may attend to, because the three families, and teacher forcing, differ mainly in this one grid.

<BitsAttentionMaskLab />

**What each control does.**

- **mask** chooses bidirectional (encoder self-attention), causal (decoder self-attention), cross (the 3 target tokens looking at the 4 source tokens) or "causal written with triu", the upper-triangle bug from the common mistakes.
- **query token** buttons (or a click on a row of the grid) select the row whose visible positions and softmax weights are shown. For the self-attention masks the weights come from the four query vectors of the masks code block, with keys equal to queries.

**Try it yourself.**

1. Leave the defaults: causal mask, query "cat". The count reads 10 of 16, "cat" sees [the, cat], and its row shows 0.330, 0.670, 0 and 0, the weights from step 4 of the worked example. Click "down": 0.313, 0.154, 0.220 and 0.313, row 3 of the printed causal weights.
2. Switch to bidirectional: 16 of 16 visible, and the "cat" row becomes 0.174, 0.352, 0.352 and 0.122. Now "cat" puts as much weight on "sat", a later token, as on itself. Switch to cross: 12 of 12, three rows by four columns, with no scores because the target vectors are not defined in the code.
3. Switch to "causal written with triu". The count is again 10 of 16, so a count check cannot catch the bug. The rows give it away: "the" now sees all four tokens (0.313, 0.154, 0.313, 0.220) and "down" sees only itself (1.000). Each token reads the future and is blind to the past, which is why you print row 0 and check that it sees only itself.

## Common mistakes

- **Thinking "open" means "open-source".** Downloadable weights feel like full openness. Open-weight models usually publish no data details. Check which of the three levels a model is at before you promise anyone reproducibility or a data audit.
- **Counting unique tokens as the dataset size.** The vocabulary is what you remember from tokenizer training, so it feels like "the data". The 15T-style figures count every occurrence; count training tokens, as the first code block does (9 entries, 14 tokens).
- **Reading a very low training loss as success.** Lower is better, so near zero feels best. On a tiny text it means memorisation, and without a causal mask it means leaked labels (0.146 in training, 4.409 in generation). Always compare with the loss of a uniform guess, $\ln V$, and score on held-out text.
- **Computing perplexity with the wrong log.** Many libraries default to the natural log, but some report bits. $\exp(L)$ is only right when $L$ is in nats; if L is in bits, perplexity is $2^L$.
- **Writing the causal mask the wrong way round, or with zeros.** `triu` and `tril` look alike, and an upper triangle still looks like a mask. It lets each token see the future. Setting a hidden score to 0 feels like switching it off, but $e^0 = 1$; use minus infinity, or `is_causal=True`.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> A model gives the true next token probability 0.8 at one position and 0.2 at another. What are L and the perplexity?</summary>

Loss per position: $-\ln 0.8 = 0.2231$ and $-\ln 0.2 = 1.6094$. $L$ is their mean, 0.9163. Perplexity is $\exp(0.9163) = 2.5$. Check: the inverse probabilities are 1.25 and 5, and their geometric mean is the square root of 6.25, which is 2.5.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why is pre-training called self-supervised rather than unsupervised?</summary>

There is a supervised signal: every input has a label and the model is trained with cross-entropy against it. The labels simply come from the text itself (the next token), not from people. Unsupervised learning, such as clustering, has no label at all.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> How many visible pairs does a causal mask have for a 6-token sequence, and how many for a bidirectional one?</summary>

Causal: token $i$ (counting from 1) sees $i$ tokens, so $1 + 2 + 3 + 4 + 5 + 6 = 21$. Bidirectional: $6 \times 6 = 36$. In general the causal count is $n(n + 1)/2$, which for $n = 4$ gives the 10 printed above.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Which family would you pick for (a) tagging company names in contracts, (b) a coding assistant, (c) summarising long reports into a few lines? Why?</summary>

(a) Encoder-only: named entity recognition is a comprehension task and benefits from both left and right context. (b) Decoder-only: code completion is open-ended left-to-right generation. (c) Encoder-decoder is a classic fit, because the input and output differ in length and form; a large decoder-only model can also do it through a prompt, at a higher cost per call.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Explain why a decoder-only model can learn from every position of a sequence in one forward pass, but would learn nothing useful if the causal mask were removed during training.</summary>

With the mask, position $i$ sees only tokens 0 to $i$ and must predict token $i + 1$, which it cannot see. So all $n - 1$ predictions are honest and can be computed in parallel, and teacher forcing supplies the true tokens as inputs. Without the mask, position $i$ can attend to token $i + 1$, its own target. The model learns to copy it, reaching a low training loss.

At generation time the next token does not exist yet, so the copying trick fails. The code shows it: 0.146 in training and 4.409 with the future hidden, against 2.079 for guessing.

</details>

## Go deeper

These are listed in the course material's reference list. They were not re-opened for this chapter.

- Dan Jurafsky and James H. Martin, *Speech and Language Processing* (3rd edition draft, January 2026), chapters 2, 7 and 8.
- Sebastian Raschka, *Build a Large Language Model (From Scratch)*, chapters 1, 2 and 5.
- Sebastian Raschka, "Self-supervised learning" FAQ, sebastianraschka.com.
- Sebastian Raschka, "New LLM pre-training and post-training paradigms", magazine.sebastianraschka.com.
- Jay Alammar and Maarten Grootendorst, *Hands-On Large Language Models*, chapters 1 to 3.
- The PyTorch documentation for `torch.nn.functional.scaled_dot_product_attention` describes the `is_causal` flag used above; the behaviour was checked by running it with PyTorch 2.15.0, not by reading the page.

## Check yourself

- [ ] I can name the phases of the language model landscape with two models in each, and the three levels of openness.
- [ ] I can say what a training token is and why datasets are counted in tokens.
- [ ] I can turn a sentence into X and Y token lists and say how many training examples it gives.
- [ ] I can match encoder-only, decoder-only and encoder-decoder models to MLM, CLM and span corruption.
- [ ] I can explain teacher forcing and why one masked pass trains every position.
- [ ] I can compute cross-entropy loss and perplexity from the probabilities of the true tokens.
- [ ] I can name what changed in modern pre-training and post-training, and what stayed the same.

## Where to go next

- Next: [Pre-training data](/docs/bits/llm-for-gen-ai/session-2/pre-training-data) takes the data preparation and sampling stage: filtering, de-duplication, packing and mixing.
- Related: [LM head and context length](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length) covers the layer that produces the probabilities scored here.
