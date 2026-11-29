---
id: bits-llm-intro-to-llms
title: "Introduction to LLMs and Generative AI"
sidebar_label: "1 · LLMs and generative AI"
sidebar_position: 1
slug: /bits/llm-for-gen-ai/session-1/intro-to-llms
description: "What a probabilistic language model computes, how the chain rule links next-token prediction to sentence probability, what makes a language model large, how any NLP task becomes conditional generation, and the building blocks of a decoder-only LLM, with runnable bigram and PyTorch examples."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';
import BitsNextTokenLab from '@site/src/components/viz/BitsNextTokenLab';

> **Source:** BITS AIMLCZG536, Module 1 (Introduction to LLMs)

**In one line.** An LLM is a very large next-token probability model; predicting the next token well lets it score any sentence, and sampling from its predictions lets it write.

:::tip Before you start

- You know what a token, a vocabulary and a language model are ([NLP primer](/docs/bits/llm-for-gen-ai/nlp-primer)).
- You can read short Python and know what a probability distribution is.
- Reading time: about 35 minutes.

After this chapter you can:

- compute the probability of a sentence with the chain rule from next-token probabilities;
- explain the three meanings of "large" and why almost any NLP task can be written as next-token prediction;
- tell greedy decoding from sampling, and name the four building blocks of a decoder-only LLM.

:::

## In 30 seconds

Your phone's keyboard suggests the next word as you type. That is a tiny language model: it has seen lots of text and knows which word usually comes next. An LLM is the same idea built with a Transformer, billions of parameters and trillions of tokens of training text. Because it can guess the next word, it can also score whole sentences and, by guessing again and again, write new text. Think of an improvising musician: one note at a time, each choice shaped by everything played so far.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Probabilistic language model | A model that gives probabilities to token sequences | the real sentence scores higher than the scrambled one |
| Chain rule | Sentence probability as a product of next-token probabilities | $0.5 \times 1.0 \times 0.4 \dots$ |
| Context | The tokens the model conditions on | "I am teaching" is the context for "LLMs" |
| Self-supervised learning | Training where the label is the next token of the text itself | no human labels needed |
| Conditional generation | Producing text given a prompt | $P(\text{positive} \mid \text{prompt})$ |
| Decoding | Turning next-token probabilities into actual text | greedy or sampling |
| Greedy decoding | Always take the most probable next token | the same output every time |
| Sampling | Draw the next token at random by its probability | different outputs per run |

<Infographic
  src="/img/bits-llm/intro-to-llms-pipeline.svg"
  alt="The four building blocks of a decoder-only LLM in a row: tokenizer, embeddings, Transformer stack and LM head, followed by a decoding step (greedy or sampling) whose output is appended and fed back to the tokenizer."
  caption="Start at the tokenizer, follow the top row to the LM head, then the loop back on the left is generation."
/>

Read the diagram left to right: the first four boxes are the model's building blocks, and the loop back is generation, one token per pass.

## The idea in plain words

Imagine you are finishing someone's sentence. They say "All of a sudden I notice three guys standing on the". You would bet on "sidewalk" or "corner", not "banana". You did not look anything up. You have heard millions of sentences and you know which continuations are common.

A language model makes that bet with numbers. For every possible next token it gives a probability, and the probabilities add up to 1. Multiply the probabilities of each token given the ones before it and you get the probability of the whole sentence. So a model that predicts the next token well can also tell a good sentence from a scrambled one.

The same skill writes text. Pick a next token, append it, and ask again. Pick the most likely token every time and the output is always the same. Draw tokens at random by their probability and the output varies. That second step, choosing tokens from the probabilities, is called decoding, and it is what turns a predictor into a generator.

## Worked example, step by step

We build a bigram model (each word's probability depends only on the word before it) from four sentences, then score a sentence with the chain rule.

The corpus:

1. "all of a sudden i notice three guys standing on the sidewalk"
2. "i notice the bus standing on the corner"
3. "three guys walk on the sidewalk"
4. "all of a sudden the bus stops"

Each sentence gets a start marker `<s>` and an end marker `</s>`.

1. Count what follows `<s>`: "all" twice, "i" once, "three" once. So $P(\text{all} \mid \langle s \rangle) = 2 / 4 = 0.5$.
2. "all" is always followed by "of", "of" by "a" and "a" by "sudden": each probability is $1.0$.
3. "sudden" is followed by "i" once and "the" once: $P(\text{i} \mid \text{sudden}) = 1 / 2 = 0.5$.
4. "notice" is followed by "three" once and "the" once: $P(\text{three} \mid \text{notice}) = 0.5$. "guys" is followed by "standing" once and "walk" once: $P(\text{standing} \mid \text{guys}) = 0.5$.
5. "the" is followed by "sidewalk" twice, "bus" twice and "corner" once: $P(\text{sidewalk} \mid \text{the}) = 2 / 5 = 0.4$.
6. Every other step in sentence 1 has probability 1.0.
7. Multiply: $0.5 \times 0.5 \times 0.5 \times 0.5 \times 0.4 = 0.0625 \times 0.4 = 0.025$.

$$
P(w_1, \dots, w_n) = \prod_{i=1}^{n} P(w_i \mid w_1, \dots, w_{i-1})
$$

In words: the probability of a sentence is the probability of the first word, times the probability of the second given the first, and so on to the end. A bigram model shortens each condition to the single previous word.

The scrambled sentence "on guys all i of notice sidewalk three a sudden standing the" starts with `<s>` followed by "on", which never happens in the corpus. That factor is 0, so the whole product is 0. The code below prints 0.025 and 0.0.

<Infographic
  src="/img/bits-llm/intro-to-llms-chain-rule.svg"
  alt="A table of the bigram counts where the next word has a choice, and the five factors of the chain rule (0.5, 0.5, 0.5, 0.5 and 0.4) with the running product falling to 0.025."
  caption="Read the running product in the green pills from top to bottom: it falls only where a word had a real choice."
/>

## Language AI: text in, three kinds of output

This course takes text as its input. It does not cover audio or video as inputs. The reason is that you are going to learn the fundamentals here, and LLMs are designed for text input. Once you understand those fundamentals, they do not change when the input is audio, video or multimodal. So text is the example throughout, and the fundamentals are learned on it.

That is Language AI with text as the input. Three different categories of application start from text.

1. **Generative modelling.** Text in, text out. This course mostly focuses on it.
2. **Embeddings.** Text in, and the output is a vector for that text. The vector is called an embedding.
3. **Classification.** Text in, and the output is a simple label.

A reader would ask: what is an embedding? It is a list of numbers that stands for a piece of text. Deep-learning courses introduce the idea, and the [embeddings chapter](/docs/bits/llm-for-gen-ai/session-1/embeddings) develops it.

You know what classification is. In standard machine learning the data is structured, and you classify things like spam and not spam. Here the data is unstructured text, and it can be used for a classification task too.

| Family | Text in, what comes out | Classical tool (about 2019 to 2021) |
| --- | --- | --- |
| Generative modelling | text | GPT-style model |
| Embeddings | a vector | BERT-style encoder |
| Classification | a label | BERT plus a classification head |

By 2019 to 2021 each of these had its own model. For text output there were GPT models. For embeddings there was BERT and its variants. For classification there was again BERT, with a classification head on top. This was the classical Language AI.

Today all NLP tasks can be solved with LLMs by simply changing the prompt. Even so, BERT-based embeddings are still used. There are many embedding models today, such as OpenAI embeddings. BERT with a classification head is also still a good choice for your application, because these models are very lightweight.

:::note Correction
BERT was not the first model to produce text embeddings: word-embedding methods such as Word2Vec and GloVe came earlier. BERT was the first widely used Transformer encoder to produce contextual embeddings.
:::

As a generative AI application designer you have to choose by your budget, your infrastructure and your objective. You do not have to use an LLM everywhere.

When machine learning became popular, it was that kind of era: people used it even to calculate 2 + 2. You obviously do not need machine learning for 2 + 2. Over time people understood that classical AI with a simple heuristic is equally good, and machine learning settled down. The same is happening with LLMs. Every generative AI project has become a trend to use an LLM. You are a designer, and you will learn how to decide which component is required, because ultimately everything is tied to cost. That is why the classical models are still in place. You can use encoder-only models (the BERT family; this page assumes you know what they are, and they come back later).

## Probabilistic language models

We start with the very basic question: what is a probabilistic language model?

A language model assigns probabilities to a sequence of tokens. Take the example: "All of a sudden I noticed three guys standing on the sidewalk." That is an English sentence, and we can divide it into words.

Every sentence, in any language, is a sequence of words. The word "tokens" is used here and is explained later. In plain terms, a sentence in any language is a sequence of words.

We want the probability of a sequence of words. In other words, we want the probability of a sentence. Written mathematically, the probability of a sentence W, where W is made of many words and the order matters, is $P(W) = P(w_1, w_2, \dots, w_n)$.

Order matters. Compare two sentences with the same words. The first is "All of a sudden I noticed three guys standing on the sidewalk." The second is "On guys all I of notice sidewalk three are sudden standing there." By your knowledge of English, the second is not a properly ordered sentence. You cannot understand anything from it.

The language model's task is to assign a probability to all such sequences of words. The correct sentences should get a high probability, and the incorrect ones a low probability. That is the language modelling task.

We can rewrite this with the chain rule: $P(w_1, \dots, w_n) = \prod_i P(w_i \mid w_1, \dots, w_{i-1})$. In words: predict the next token well, and you can score any sentence.

The chain rule is how we write sentences. Write the first word, then the second, and so on. When I write "I am teaching", you can guess my next word: "LLMs". So you can predict any next word by looking at all the previous words. Mathematically that is the probability of the next word given all of the previous words. All of the previous words is what we call the **context**. "I am teaching" is the context, and now you can guess that the next word is "LLMs".

This kind of language modelling is not something new.

### How language models evolved

The first language models used the n-gram method. Next came neural language models built on a classical (feed-forward) neural network. They introduced the concept of learned embeddings, which we come back to. Then came the era of RNNs and LSTMs. Today the popular LLMs use Transformer-based architectures.

| Stage | Key idea |
| --- | --- |
| n-gram | count the last n − 1 words |
| Neural LM | learned embeddings |
| RNN / LSTM | sequential memory |
| Transformer | attention: GPT, Llama, Qwen |
| Hybrid | attention + Mamba (Jamba) |

We are also seeing a change of pattern in the agentic era: hybrid architectures that combine attention with a Mamba-type architecture. Mamba is another type of architecture, and a pointer is enough here. If time permits it is discussed later. It is based on a state space model (SSM) and does not use the attention mechanism. Its mechanism is quite similar to an RNN.

In the agentic era we talk about memory, and the Transformer-based architecture has certain drawbacks around memory. That is why hybrid architectures are coming up. To reduce overlap with other courses, hybrid architectures are introduced in the agent module.

The bigram model in the worked example is a 2-gram model. Its failure shows why the field moved on. The sensible sentence "the bus stops on the sidewalk" also gets probability 0, because no sentence in the corpus starts with "the" and "stops" is never followed by "on". Counts cannot generalise to combinations they have not seen. Learned embeddings let a neural model treat similar words similarly and give unseen but sensible sentences a non-zero score.

## What is large in a large language model?

Any architecture can be used to fulfil the language modelling objective. Today the Transformer is used. A reader would ask: why has the Transformer become so popular? The answer is self-attention, which is the core of the Transformer, and what self-attention buys is **parallelisation**. Memory usage is not the reason. Self-attention lets us process many tokens, many inputs, together.

LLMs are deep neural networks based on Transformers. They use self-supervised next-token prediction (next-word prediction). Self-supervised means the text supplies its own labels: every position in a document is a training example whose answer is simply the next token, so no human labelling is needed.

"Large" refers to these features.

1. **Parameters.** They are huge: billions of parameters. You know what parameters are.
2. **Training data.** For an LLM we measure training data in tokens. It is not given as a number of documents. It is given as trillions of tokens. In machine learning with structured data you ask how many rows are in the data set. With images you ask how many images. With text you count tokens.
3. **Context window.** In 2025 and 2026 the input that a model can process together has become very large.

That is the definition of large, and that is why we call it a large language model. If it just used a Transformer, we could have called it a Transformer-based language model, or an RNN-based language model. It is called large because of all of these features.

## Conditional generation of text

Take a classical NLP task: sentiment classification. You can use a BERT-based, encoder-based classifier. You can also do it with an LLM, by means of **conditional generation** of text.

The Transformer used in an LLM is a decoder-based architecture. There is no encoder part here. The decoder architecture is reviewed again in the third module.

Take the Transformer decoder and put a head on top of it, so that, given the input "The sentiment of the sentence 'I like Jackie Chan' is", the model outputs the sentiment. That input is called the **context**. Now ask: what is the probability that the language model outputs "positive", and what is the probability that it outputs "negative"?

- $P(\text{positive} \mid \text{"The sentiment of the sentence 'I like Jackie Chan' is:"})$
- $P(\text{negative} \mid \text{"The sentiment of the sentence 'I like Jackie Chan' is:"})$

The probability of the token "positive" is conditioned on the text, and here the text is that sentence. Likewise for "negative". That is called conditional generation of text. It converts sentiment classification into language modelling. The head here is the language-modelling head, which scores every token in the vocabulary. There is no separate classifier.

Question answering works the same way. Ask what goes into the context. It is "Q: Who wrote the book 'The Origin of Species'? A:". The "A:" is an indicator that the answer starts here. That whole text becomes the context, and the language model outputs the actual answer, one word after another.

Such applications can always be modelled with the language modelling objective, simply by designing a prompt.

That is the high-level idea: many NLP tasks can be solved with LLMs. As an application designer you still have to answer the question: do I really need an LLM? Do I need a large model, or a small one, or can I go ahead with a BERT-based model? The third code block below shows why the question matters: a tiny next-token model gets sentiment right on familiar phrasing and confidently wrong on a negation it never saw.

## Generative AI and decoding

Now we come to generative AI. Look at one step of a decoder-only Transformer. The input is "So long and thanks for". The next token has to be predicted, and it is "all". You know the Transformer has many layers and then an output. Here the Transformer is being used for a task, so this is inference, not training. In training you use teacher forcing: the model is given the true previous tokens. At inference, after the input tokens you predict the next word.

How does "all" come out of the final layer of the Transformer? A reader would answer: a softmax. Softmax gives the probabilities. This is covered in detail later.

Recap softmax from machine learning. With 10 classes in your data set, softmax gives a probability for each class, and you pick the class with the highest probability. In a language model the classes are the tokens. Treat words as tokens for now: each token in the vocabulary is a class. Softmax gives the probability of the next word given the context. Over what? Over the entire vocabulary: out of my vocabulary, which token should I choose next?

Think of the vocabulary as a dictionary: all the unique words that appear in it. Vocabulary is covered in more detail later. For each word in the vocabulary there is a probability, and softmax gives this probability distribution over all classes. We pick the highest probability, and that becomes the next-token prediction. So the model assigns a distribution over all the words of the vocabulary, not only the following words.

A small softmax by hand: three tokens with scores 2, 1 and 0. Exponentiate: $e^2 = 7.389$, $e^1 = 2.718$, $e^0 = 1$. The sum is $11.107$. Divide: $0.665$, $0.245$ and $0.090$.

$$
\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

In words: make every score positive by exponentiating it, then divide by the total so the results add up to 1.

:::note Correction
The classes of the softmax are the tokens of the vocabulary. The context is the prompt, meaning the words already given to the model, not the vocabulary. The vocabulary is also not the corpus: the vocabulary is the dictionary of unique tokens, and the corpus is the collection of training text.
:::

This is the standard language modelling objective, and we can tweak it. Why should we always pick the highest-probability word? Why not the second highest, or the third? Imagine a vocabulary of 50,000 words, as for the English language. Many of the words are synonyms of each other, so there is no reason to restrict ourselves to the highest-probability word.

In other words, we can sample any of the words from this probability distribution. That makes the language model a generative model. Sampling can pick a different word, for example not "all" but another one, so we can generate different kinds of text. That is generative AI.

The Transformer is a standard Transformer that performs next-token prediction, which is the language modelling objective. We add something at the end of the Transformer, called decoding or the sampling logic. It can sample not just the highest-probability word but any word, with different techniques. These sampling algorithms are part of inference, covered in the fourth module. Sampling algorithms such as temperature are the tools used there.

The process of generating natural-language text with LLMs is called **decoding**. Remember that it uses a Transformer. Transformers are still trained on the next-token prediction task, but how we use them in LLMs is different, and that process is decoding. Because of it we call the model a generative model.

If the Transformer can generate text, the LLM can generate text. Why not code, images, speech, audio? The idea that began with text input has been carried over to all kinds of inputs, multimodal inputs. That is the idea of generative AI.

A reader would ask several things at this point, and the answers come later. Context is the words in the prompt. Why the whole vocabulary is used, and why sampling methods such as temperature exist, are covered with inference. Vocabulary is not the corpus.

## Building blocks of an LLM

At the core of an LLM is the Transformer, which uses the attention mechanism. Those are architecture details.

Like any other neural network or machine learning model, an LLM needs an input, and the input should be numbers. A vector is a good way of putting it, but basically we need numbers. That is classical machine learning. Here, though, the input is text, and there are many documents: PDF documents, text documents, email documents, web documents. The next chapters take these documents and turn them into numbers, step by step.

## More from the course material

The course slides add the points below. They are kept apart so the part above keeps the order in which the ideas are introduced.

### Model sizes and context windows

As listed in the course material, Llama 3 used about 15T (trillion) tokens and Qwen3 about 36T.

- **Parameters.** Llama 3 comes in sizes from 8B to 405B. DeepSeek-V3 has 671B parameters in total, with about 37B active per token.
- **Context window.** It ranges from 2K tokens (GPT-3) to 128K and more (Llama 3.1, Qwen3), and it keeps growing.

:::note
"37B active per token" means DeepSeek-V3 is a mixture-of-experts model: each token passes through only some of its parameters. Mixture-of-experts architectures are covered in the [pre-training objectives chapter](/docs/bits/llm-for-gen-ai/session-2/pre-training-objectives). The model sizes and token counts above are as listed in the course material and were not re-checked against the model cards for this chapter.
:::

### The fundamental intuition, autoregressive models and teacher forcing

A model that can predict text, by assigning a distribution over the following words, can also generate text by sampling from that distribution. Sampling means choosing a word from a distribution. Such a model is called an autoregressive language model.

During training the model does not feed its own guesses back. It is given the true previous tokens at every position, which is called teacher forcing. Feeding its own output back is what happens at inference.

Output is generated one token at a time. Today's LLMs are fast, but the tokens are still produced one by one, and that fact matters for understanding inference speed. The idea of using computational models to generate text, code, speech, images, video and audio is the area called **Generative AI**.

### The four building blocks and the pipeline

The building blocks of an LLM are:

1. Tokenization: BPE and byte-level BPE.
2. Token embeddings and positional encoding.
3. The attention mechanism and the Transformer.
4. The language modelling head.

The full pipeline runs from documents to output. Documents (PDFs, text files, emails, web pages, handwritten notes, chat logs) are pre-processed into a **corpus**, a collection of pre-processed documents. Corpus is general NLP vocabulary that any model can use, and public corpora exist for training. Pre-processing is needed because raw documents include handwriting and meaningless chat logs.

The tokenizer turns text into tokens and token IDs. Neural networks need numbers, and token strings are not numbers yet, so token embeddings (plus positional information) turn IDs into vectors. These first two steps are input pre-processing. A stack of Transformer blocks, the core of the model, uses attention. The language modelling head turns the final vectors into next-token probabilities.

This chapter introduces the blocks. [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization) and [embeddings and positions](/docs/bits/llm-for-gen-ai/session-1/embeddings) work through them one at a time, and the [LM head](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length) comes with context length.

### The Transformer LLM

Generative LLMs are built from Transformers by using only the decoder. Three short phrases capture what happens inside each block:

- **Attention = talk between tokens.** Each token gathers information from earlier tokens.
- **FFN = think per token.** A feed-forward network then processes each token's vector on its own.
- **Residual stream = each sub-layer adds to X, never replaces it.** X is the running vector for each token; attention and the FFN each add their result to it.

The residual stream is why deep stacks train well. Every layer refines the same running vector instead of overwriting it, so information from the embedding survives to the top.

## Code you can run

:::note Added for this site
The three blocks below are not part of the source material. They make the chain rule, decoding and conditional generation concrete with NumPy 2.5.4 and PyTorch 2.15.0 (CPU), run on 2026-11-07. Each block is self-contained, seeded and runs offline in a few seconds.
:::

First, we build the bigram model from the worked example and score three sentences with the chain rule.

```python
from collections import Counter, defaultdict

corpus = [
    "all of a sudden i notice three guys standing on the sidewalk",
    "i notice the bus standing on the corner",
    "three guys walk on the sidewalk",
    "all of a sudden the bus stops",
]

pair_counts = defaultdict(Counter)
for line in corpus:
    words = ["<s>"] + line.split() + ["</s>"]
    for prev, nxt in zip(words, words[1:]):
        pair_counts[prev][nxt] += 1


def p_next(prev, nxt):
    total = sum(pair_counts[prev].values())
    return pair_counts[prev][nxt] / total if total else 0.0


def p_sentence(sentence, show=False):
    words = ["<s>"] + sentence.split() + ["</s>"]
    prob = 1.0
    for prev, nxt in zip(words, words[1:]):
        step = p_next(prev, nxt)
        prob *= step
        if show:
            print(f"  P({nxt!r:11} | {prev!r:9}) = {step:.3f}   running product = {prob:.6f}")
    return prob


print("next-word table after 'the':", dict(pair_counts["the"]))
print("P('sidewalk' | 'the') =", round(p_next("the", "sidewalk"), 3))
print("P('bus' | 'the') =", round(p_next("the", "bus"), 3))
print()
good = "all of a sudden i notice three guys standing on the sidewalk"
bad = "on guys all i of notice sidewalk three a sudden standing the"
print("chain rule for the real sentence:")
print("P(real) =", round(p_sentence(good, show=True), 6))
print("P(scrambled) =", p_sentence(bad))
print("P(sensible but unseen) =", p_sentence("the bus stops on the sidewalk"))
```

```text
next-word table after 'the': {'sidewalk': 2, 'bus': 2, 'corner': 1}
P('sidewalk' | 'the') = 0.4
P('bus' | 'the') = 0.4

chain rule for the real sentence:
  P('all'       | '<s>'    ) = 0.500   running product = 0.500000
  P('of'        | 'all'    ) = 1.000   running product = 0.500000
  P('a'         | 'of'     ) = 1.000   running product = 0.500000
  P('sudden'    | 'a'      ) = 1.000   running product = 0.500000
  P('i'         | 'sudden' ) = 0.500   running product = 0.250000
  P('notice'    | 'i'      ) = 1.000   running product = 0.250000
  P('three'     | 'notice' ) = 0.500   running product = 0.125000
  P('guys'      | 'three'  ) = 1.000   running product = 0.125000
  P('standing'  | 'guys'   ) = 0.500   running product = 0.062500
  P('on'        | 'standing') = 1.000   running product = 0.062500
  P('the'       | 'on'     ) = 1.000   running product = 0.062500
  P('sidewalk'  | 'the'    ) = 0.400   running product = 0.025000
  P('</s>'      | 'sidewalk') = 1.000   running product = 0.025000
P(real) = 0.025
P(scrambled) = 0.0
P(sensible but unseen) = 0.0
```

**Reading the output.** Each line is one factor of the chain rule, and the running product falls only when a word had a real choice (0.5 or 0.4). The final 0.025 is the hand result. The scrambled sentence scores exactly 0.0, which is what we want. The sensible but unseen sentence also scores 0.0, which is the bigram model's failure: one unseen pair zeroes the whole product. A model that scored the real and the sensible sentence the same would be useless for ranking; here the model cannot tell "unseen" from "wrong".

**Line by line.**

- `pair_counts[prev][nxt] += 1` builds the count table. A `Counter` returns 0 for a pair it has never seen, which is where the zeros come from.
- `["<s>"] + line.split() + ["</s>"]` adds the start and end markers, so the first word and the end of the sentence have probabilities too.
- `prob *= step` is the chain rule's product. Real models add log probabilities instead, because a product of thousands of small numbers underflows to 0.

Next, we decode from the same model in two ways: greedy (always the most probable next word) and sampling (draw by probability, seeded).

```python
from collections import Counter, defaultdict
import numpy as np

corpus = [
    "all of a sudden i notice three guys standing on the sidewalk",
    "i notice the bus standing on the corner",
    "three guys walk on the sidewalk",
    "all of a sudden the bus stops",
]
pair_counts = defaultdict(Counter)
for line in corpus:
    words = ["<s>"] + line.split() + ["</s>"]
    for prev, nxt in zip(words, words[1:]):
        pair_counts[prev][nxt] += 1


def distribution(prev):
    words = list(pair_counts[prev])
    counts = np.array([pair_counts[prev][w] for w in words], dtype=float)
    return words, counts / counts.sum()


def generate(rng=None, max_len=20):
    out, prev = [], "<s>"
    while len(out) < max_len:
        words, probs = distribution(prev)
        if rng is None:
            prev = words[int(np.argmax(probs))]
        else:
            prev = words[rng.choice(len(words), p=probs)]
        if prev == "</s>":
            break
        out.append(prev)
    return " ".join(out)


words, probs = distribution("the")
print("after 'the':", {w: round(float(p), 2) for w, p in zip(words, probs)})
print("greedy 1:", generate())
print("greedy 2:", generate())
rng = np.random.default_rng(0)
samples = [generate(rng) for _ in range(5)]
for i, s in enumerate(samples, 1):
    print(f"sample {i}:", s)
new = [s for s in samples if s not in corpus]
print("samples not in the corpus:", len(new), "of", len(samples))
```

```text
after 'the': {'sidewalk': 0.4, 'bus': 0.4, 'corner': 0.2}
greedy 1: all of a sudden i notice three guys standing on the sidewalk
greedy 2: all of a sudden i notice three guys standing on the sidewalk
sample 1: i notice three guys walk on the bus stops
sample 2: three guys walk on the sidewalk
sample 3: i notice three guys standing on the bus standing on the bus stops
sample 4: all of a sudden i notice the corner
sample 5: i notice the sidewalk
samples not in the corpus: 4 of 5
```

**Reading the output.** The distribution after "the" is the 0.4, 0.4, 0.2 of the worked example. Greedy decoding gives the same sentence twice, and it is simply the first training sentence again: the most probable path through the counts. Sampling gives five different outputs, four of them new sentences. That is generation in its smallest form.

It also shows what sampling costs. "i notice three guys walk on the bus stops" is new but ungrammatical, because a bigram model only checks one word back. Sampling buys variety; the model's quality decides whether the variety makes sense. If greedy runs ever differed from each other, the code would be drawing random numbers where it should not.

**Line by line.**

- `words[int(np.argmax(probs))]` is greedy decoding. When two words tie (sidewalk and bus at 0.4), `argmax` returns the first one, so ties are broken by the order the words were first counted.
- `rng.choice(len(words), p=probs)` is sampling: it draws an index with the given probabilities. The seeded `default_rng(0)` makes the five samples repeatable.
- `max_len=20` stops a loop that never reaches `</s>`; sample 3 shows how a bigram model can circle ("standing on the bus standing on the bus").

Finally, we cast sentiment classification as next-token prediction. A tiny PyTorch model is trained to predict the token after a sentiment prompt, over its whole vocabulary, and we compare $P(\text{positive})$ with $P(\text{negative})$.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
things = ["jackie chan", "this film", "the food", "rainy days", "my phone", "the music"]
good_verbs, bad_verbs = ["like", "love", "enjoy"], ["hate", "dislike", "detest"]
prompt = "the sentiment of the sentence ' i {} ' is :"
data = [(prompt.format(f"{v} {t}"), "positive") for v in good_verbs for t in things]
data += [(prompt.format(f"{v} {t}"), "negative") for v in bad_verbs for t in things]
tests = ["like jackie chan", "hate jackie chan", "do not like jackie chan"]

words = sorted({w for text, label in data for w in (text + " " + label).split()} |
               {w for phrase in tests for w in phrase.split()})
idx = {w: i for i, w in enumerate(words)}


class TinyLM(nn.Module):
    def __init__(self, vocab, d=16):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.head = nn.Linear(d, vocab)

    def forward(self, ids):
        return self.head(self.emb(ids).mean(dim=0))


def encode(text):
    return torch.tensor([idx[w] for w in text.split()])


model = TinyLM(len(words))
opt = torch.optim.Adam(model.parameters(), lr=0.05)
for epoch in range(60):
    for text, label in data:
        logits = model(encode(text)).unsqueeze(0)
        loss = nn.functional.cross_entropy(logits, torch.tensor([idx[label]]))
        opt.zero_grad()
        loss.backward()
        opt.step()

print("vocabulary size:", len(words), "training prompts:", len(data))
print("final training loss:", round(loss.item(), 4))
with torch.no_grad():
    for phrase in tests:
        probs = model(encode(prompt.format(phrase))).softmax(dim=0)
        top = words[int(probs.argmax())]
        print(f"i {phrase:24} P(positive)={probs[idx['positive']]:.3f} "
              f"P(negative)={probs[idx['negative']]:.3f} top next token={top!r}")
```

```text
vocabulary size: 28 training prompts: 36
final training loss: 0.0001
i like jackie chan         P(positive)=1.000 P(negative)=0.000 top next token='positive'
i hate jackie chan         P(positive)=0.000 P(negative)=1.000 top next token='negative'
i do not like jackie chan  P(positive)=0.998 P(negative)=0.002 top next token='positive'
```

**Reading the output.** The model's output is a probability over all 28 vocabulary tokens, not over two classes; "positive" and "negative" are just two of them. On "i like jackie chan" and "i hate jackie chan" the right label takes essentially all the probability, and it is the top next token. Both phrasings were in the 36 training prompts, so this checks the mechanism, not generalisation.

The third line is the failure. "i do not like jackie chan" gets $P(\text{positive}) = 0.998$. The training data never contained a negation, so "do" and "not" have untrained embeddings and "like" dominates the average. The model is confidently wrong. Real LLMs handle negation because their training corpus is full of it; a small model trained for one task knows only what its data showed. Measure on the phrasings your users actually write.

**Line by line.**

- `self.head = nn.Linear(d, vocab)` is a tiny language-modelling head: one score per vocabulary token. Softmax over those scores is the next-token distribution.
- `self.emb(ids).mean(dim=0)` averages the token vectors, which throws word order away. That is why the model cannot tell "not like" from "like not". Attention is what a real Transformer uses instead.
- `nn.functional.cross_entropy(logits, ...)` is the next-token training loss: it pushes up the probability of the true next token (the label word) against all 28 tokens.

## Try it in the lab

Move the temperature and watch the next-word probabilities sharpen or flatten, because temperature rescales the counts before they are normalised.

<BitsNextTokenLab />

:::note Added for this site
Temperature is covered in the module on LLM inference. Here it is applied to the bigram counts as $P(w) \propto \text{count}^{1/T}$, which is the same as dividing the log-scores by $T$ before softmax. At $T = 1$ the probabilities are the plain count ratios of the worked example.
:::

**What each control does.**

- **previous word** picks the context, one of the 17 words that are followed by something in the corpus (including `<s>`).
- **temperature** runs from 0.1 to 3.0 in steps of 0.1. Below 1 the most frequent words gain probability; above 1 the distribution flattens.
- **decoding** switches the sentence at the end of the controls between greedy and sampling. The bars always show the distribution and the greedy pick.
- **seed** (1 to 20) fixes the browser's random generator for the 1,000 draws and for the sampled sentence.

**Try it yourself.**

1. Leave the defaults: previous word "the", temperature 1.0, greedy. The bars read 0.400, 0.400 and 0.200, the distribution the second code block printed, and the greedy sentence is the first training sentence again. Sidewalk wins the tie with bus only because it was counted first. At seed 1 the 1,000 draws land 416, 395 and 189 times, close to 400, 400 and 200.
2. Set the temperature to 0.5: the bars become 0.444, 0.444 and 0.111. At 0.1 they are 0.500, 0.500 and 0.000. A low temperature removes "corner" but cannot break the tie, because sidewalk and bus have the same count. Pick previous word `<s>` at 0.1 and "all" takes 0.998. Greedy decoding gives the same sentence at every temperature, because rescaling never changes which word is largest.
3. Switch decoding to sampling at temperature 1.0 and step the seed. Seed 1 gives "i notice the corner" and seed 4 "three guys standing on the bus standing on the bus stops", a loop the bigram model cannot see. At temperature 3.0 the "the" row flattens to 0.358, 0.358 and 0.284, and seed 3 circles three times: "three guys standing on the bus standing on the bus standing on the bus stops". Variety rises with temperature, and so does nonsense.

## Common mistakes

- **Treating "the most probable token" as "the right answer".** Greedy decoding feels like the safest choice. It is deterministic and often repetitive, and it can pick one of several near-synonyms for no good reason. Decide on a decoding method on purpose; the inference module compares them.
- **Reading a probability of 0 as "impossible".** The bigram model gives 0 to the sensible sentence "the bus stops on the sidewalk". Zero there means "unseen", not "wrong". Count-based models need smoothing; neural models avoid hard zeros by sharing information through embeddings.
- **Measuring training data in documents.** Documents feel like the natural unit of a corpus. LLM data, prices and limits are all counted in tokens, and documents vary hugely in length. Always quote token counts.
- **Using an LLM because it can do the task.** One model for every task is convenient. A BERT-style classifier or a small model may be cheaper, faster and good enough. Choose by budget, infrastructure and objective, and measure.
- **Trusting confident probabilities.** $P(\text{positive}) = 0.998$ looks certain. The third code block shows that a model can be that confident and wrong on input unlike its training data. Probabilities describe the model's belief, not the truth.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Using the bigram counts from the worked example, what is $P(\text{sidewalk} \mid \text{the})$ and $P(\text{corner} \mid \text{the})$?</summary>

"the" is followed by sidewalk twice, bus twice and corner once, 5 times in all. $P(\text{sidewalk} \mid \text{the}) = 2 / 5 = 0.4$ and $P(\text{corner} \mid \text{the}) = 1 / 5 = 0.2$. The three probabilities $(0.4, 0.4, 0.2)$ add up to 1, as a next-token distribution must.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Name the three things "large" refers to in "large language model".</summary>

Parameters (billions, for example Llama 3 from 8B to 405B), training data (trillions of tokens) and, often implied, the context window (from 2K tokens for GPT-3 to 128K and more). A model is called large because of these features, not merely because it uses a Transformer.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> With the same bigram model, compute $P(\text{three guys walk on the sidewalk})$.</summary>

$P(\text{three} \mid \langle s \rangle) = 1 / 4 = 0.25$. $P(\text{guys} \mid \text{three}) = 1$. $P(\text{walk} \mid \text{guys}) = 1 / 2 = 0.5$. $P(\text{on} \mid \text{walk}) = 1$. $P(\text{the} \mid \text{on}) = 1$. $P(\text{sidewalk} \mid \text{the}) = 0.4$. $P(\langle /s \rangle \mid \text{sidewalk}) = 1$. The product is $0.25 \times 0.5 \times 0.4 = 0.05$. In words: only the three steps with a real choice reduce the probability.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Write sentiment classification and question answering as next-token prediction. What is the context in each case?</summary>

Sentiment: the context is "The sentiment of the sentence 'I like Jackie Chan' is:", and you compare $P(\text{positive} \mid \text{context})$ with $P(\text{negative} \mid \text{context})$. QA: the context is "Q: Who wrote the book 'The Origin of Species'? A:", and the model generates the answer tokens one by one. In both cases the prompt is the only task-specific part.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> A model gives next-token scores 2, 1 and 0 to three tokens. What are the greedy choice and the probabilities a sampler would use? Over 1,000 samples, roughly how often is the least likely token chosen?</summary>

Softmax gives $0.665$, $0.245$ and $0.090$. Greedy always picks the first token. A sampler picks the third about $0.090 \times 1000 = 90$ times out of 1,000. In words: sampling keeps less likely tokens in play in proportion to their probability, which is where variety comes from.

</details>

## Go deeper

These are listed in the course material and were not re-opened for this chapter.

- Dan Jurafsky and James H. Martin, *Speech and Language Processing*, 3rd edition draft (January 2026), chapters 2, 7 and 8.
- Jay Alammar and Maarten Grootendorst, *Hands-On Large Language Models*, chapters 1 to 3.
- Sebastian Raschka, *Build a Large Language Model (From Scratch)*, chapters 1 and 2.

## Check yourself

- [ ] I can compute a sentence probability from next-token probabilities with the chain rule, and explain why one zero factor zeroes it.
- [ ] I can name the stages from n-gram models to hybrids and say what each added.
- [ ] I can explain the three meanings of "large" and why training data is counted in tokens.
- [ ] I can rewrite a classification or QA task as a prompt plus next-token prediction.
- [ ] I can explain the difference between greedy decoding and sampling, and what teacher forcing means.
- [ ] I can list the four building blocks of an LLM and what attention, the FFN and the residual stream each do.

## Where to go next

- Next: [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization), the first building block, worked by hand and with real libraries.
- Related: [Embeddings](/docs/bits/llm-for-gen-ai/session-1/embeddings) and the [LM head](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length), where the softmax over the vocabulary comes from.
