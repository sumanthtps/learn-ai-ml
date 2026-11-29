---
id: bits-llm-tokenization
title: "Tokenization: BPE, Byte-level BPE"
sidebar_label: "2 · Tokenization"
sidebar_position: 2
slug: /bits/llm-for-gen-ai/session-1/tokenization
description: "How LLM tokenizers build a vocabulary: word, subword, character and byte tokens, the learner and segmenter phases, byte-pair encoding worked by hand on the hug/pug/pun/bun/hugs corpus, byte-level BPE, SentencePiece, which library to use, and the min-frequency and vocabulary-size hyperparameters, all reproduced with Hugging Face tokenizers, sentencepiece and tiktoken."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';
import BitsBpeMergeLab from '@site/src/components/viz/BitsBpeMergeLab';

> **Source:** BITS AIMLCZG536, Module 1 (Introduction to LLMs)

**In one line.** A tokenizer is trained once, before the model, by repeatedly merging the most frequent adjacent pair of symbols; starting those merges from bytes instead of characters means no input can ever be unknown.

:::tip Before you start

- You know what a token, a vocabulary and an OOV word are ([NLP primer](/docs/bits/llm-for-gen-ai/nlp-primer)).
- You know where the tokenizer sits among the building blocks of an LLM ([Introduction to LLMs and generative AI](/docs/bits/llm-for-gen-ai/session-1/intro-to-llms)).
- Reading time: about 40 minutes.

After this chapter you can:

- run byte-pair encoding by hand on a small corpus, with the pair counts weighted by word frequency, and segment new words with the learned merges;
- explain why a character-level BPE vocabulary produces `[UNK]` and a byte-level one cannot;
- train BPE, byte-level BPE and SentencePiece tokenizers with real libraries and choose the right library for a job.

:::

## In 30 seconds

Before a model sees any text, the text is cut into tokens, and each token gets a number. Common words like "the" get a token of their own; rare words are split into pieces, so "unhappiness" might become "un", "happi" and "ness". The pieces are learned from data by a simple rule: find the two symbols that sit next to each other most often, glue them together, and repeat. Think of a busy office that invents abbreviations: whatever phrase people write most often gets shortened first, and the shorthand grows from the most common phrases outward.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Subword | A piece of a word that is a token on its own | "un" in "unhappiness" |
| BPE (byte-pair encoding) | Build a vocabulary by repeatedly merging the most frequent adjacent pair | u + g becomes "ug" |
| Merge rule | One learned "glue these two" instruction, applied in order | (h, ug) becomes "hug" |
| Token learner | The training phase that runs BPE on a corpus, once | outputs vocabulary + merges |
| Token segmenter | The phase that applies the merges to new text, every time | "hugs" becomes hug, s |
| Byte-level BPE | BPE whose starting symbols are the 256 byte values | "m" is always byte 109 |
| Pre-tokenization | Splitting text into words before BPE runs | split on whitespace |
| Min frequency | A pair is merged only if it occurs at least this often | 16 keeps "ug" and "un" only |

```mermaid
flowchart LR
  subgraph T["Once, at training time"]
    A["Training corpus<br/>hug pug pun bun hugs"] --> B["Token learner<br/>runs BPE"]
    B --> C["Vocabulary<br/>+ merge rules"]
  end
  subgraph I["On every input, at inference"]
    D["New text<br/>hugs"] --> E["Token segmenter<br/>applies the rules"]
    E --> F["Tokens to IDs<br/>hug, s"]
  end
  C --> E
```

Read the left box first: it runs once and produces the rules. The right box reuses those rules on every input, forever.

<Infographic
  src="/img/bits-llm/tokenization-two-phases.svg"
  alt="Two phases of a tokenizer: the token learner turns the word counts hug 10, pug 5, pun 12, bun 4, hugs 5 into 10 symbols and the merges ug, un, hug; the token segmenter replays those merges to turn hugs into hug, s; below, mug becomes [UNK] ug with a character base and m ug with a byte base"
  caption="Start at the top left: the learner runs once and hands its rules to the segmenter on the right. The bottom row shows why the base alphabet matters."
/>

## The idea in plain words

Imagine you must send telegrams and pay per symbol. You notice that "ug" appears constantly in your messages, so you agree with the receiver that a new symbol means "ug". Then "un" is common, so it gets a symbol too. Then "h" followed by your new "ug" symbol is common, so "hug" gets one. Each new symbol saves money on every future message that contains it.

That is byte-pair encoding. The vocabulary starts as single characters. At each step, count every adjacent pair across the corpus, weighting each word by how often it appears. Merge the winning pair into one new symbol and add it to the vocabulary. Stop when the vocabulary reaches a target size.

The list of merges, in the order they were learned, is the tokenizer. To split a new word, start from its characters and replay the merges in that order. A word made of common pieces becomes few tokens; a strange word becomes many small ones.

The weak point is the starting alphabet. If a character was never in the corpus, no merge covers it and it becomes `[UNK]`. Byte-level BPE fixes this by starting from the 256 possible byte values. Every text in any language is a sequence of bytes, so nothing can be unknown.

## Worked example, step by step

The corpus, after pre-tokenizing into words and counting: ("hug", 10), ("pug", 5), ("pun", 12), ("bun", 4), ("hugs", 5).

1. **Start vocabulary.** The unique characters: b, g, h, n, p, s, u. That is 7 symbols.
2. **Count pairs, weighted by word frequency.**
   - $(u, g)$: hug 10 + pug 5 + hugs 5 $= 20$.
   - $(p, u)$: pug 5 + pun 12 $= 17$.
   - $(u, n)$: pun 12 + bun 4 $= 16$.
   - $(h, u)$: hug 10 + hugs 5 $= 15$.
3. **Merge the winner.** $(u, g)$ wins with $20$. Add "ug". Vocabulary: b, g, h, n, p, s, u, ug. The words are now h ug (10), p ug (5), p u n (12), b u n (4), h ug s (5).
4. **Recount.** $(u, n) = 12 + 4 = 16$. $(h, ug) = 10 + 5 = 15$. $(p, u)$ now occurs only in "pun", because "pug" has become p ug: $12$. Merge $(u, n)$ into "un".
5. **Recount.** $(h, ug) = 15$ beats $(p, un) = 12$. Merge $(h, ug)$ into "hug".
6. **Result.** 10 symbols: b, g, h, n, p, s, u, ug, un, hug. The words are hug (10), p ug (5), p un (12), b un (4), hug s (5).

In words: at each step, the pair that occurs most often across the corpus, counting each word as many times as it appears, becomes a new token, and the counts are recomputed on the updated words before the next choice.

:::note
At step 1, (p, u) at 17 beats (u, n) at 16, so it can look as if "pu" should be merged before "un". It should not. Merging "ug" turns "pug" into p ug, which removes 5 of the 17. At step 2, (p, u) has only 12 and "un" wins with 16. The merge order ug, un, hug is correct BPE. The first code block prints these counts.
:::

**Segmenting new words.** Apply the merges in learned order:

- "bug": b u g, then the ug rule gives b ug.
- "hugs": h u g s, then ug gives h ug s, then hug gives hug s.
- "mug": "m" is not in the vocabulary, so it becomes `[UNK]`, followed by ug.

The fix for "mug" is to start from the 256 bytes, not from characters. That is byte-level BPE.

<Infographic
  src="/img/bits-llm/tokenization-merge-steps.svg"
  alt="Three BPE steps on the toy corpus: step 1 counts (u, g) 20, (p, u) 17, (u, n) 16, (h, u) 15 and merges ug; step 2 recounts and merges un at 16; step 3 merges hug at 15; below, the segmentation of bug, hugs and mug and the merges kept at minimum frequencies 0, 16, 17 and 21"
  caption="Read the three columns left to right, and compare (p, u) in step 1 and step 2: it falls from 17 to 12 after the first merge."
/>

## From documents to a corpus

A collection of documents, once it has been pre-processed, becomes a **corpus**. So much pre-processing is needed because raw text is still only text: a pile of different sentences. It cannot be handed to an LLM or a transformer as it is. The documents may include handwritten pages and chat logs that make no sense, so you must be careful when you build the corpus.

"Corpus" is general NLP language, not LLM language. Any model can be trained on one. A corpus is a collection of documents, and it holds sentences or documents that must now become tokens.

In the simplest view, a token is a word. The sentence is converted into words, which the technical vocabulary calls tokens. A reader would ask: can each word be one token? Yes. "Building", "blocks", "office" and "LLMs" are each one token. This was the original idea of tokenization: treat each word as a token. NLP libraries such as NLTK do this.

## Where tokenization sits in the pipeline

Tokenization algorithms have evolved over time because each has pros and cons. The popular ones, and the ones this chapter covers, are byte-pair encoding (BPE) and byte-level BPE.

Remember what tokenization has and has not done. It has turned a series of sentences into tokens, but those tokens are still characters. They are not numbers. They must still be converted into token embeddings, and you cannot simply turn them into numbers by any rule. So tokenization is one process, and the embedding step follows it.

These two steps are the input steps: input pre-processing happens here. Then comes the transformer architecture, and on top of it the language modelling head (LM head). This chapter covers the first two steps and leads into the third.

You give input to an LLM such as ChatGPT, Claude or Gemini, and you get the output one piece at a time. You can see the output arrive one word at a time. Today's LLMs are so fast that it is hard to notice, but if you pay attention, they generate one by one.

Remember this: **output is generated one token at a time**. That is where inference, the way a trained model produces text, will make sense later. For now: the input goes through a tokenizer, then a standard stack of transformer blocks, then a language modelling head. The transformer architecture itself comes in a later module.

## What is tokenization, and how is the vocabulary built?

The complete training data set is the corpus, for example this one sentence: "The quick brown fox jumps over the lazy dog". Real corpora hold many such sentences. People build corpora from collections of documents and publish them, so you can use one to train your own models. A corpus is a collection of pre-processed documents, and you tokenize it.

Depending on the tokenization algorithm the tokens differ. For simplicity, say every word is a token: "The" is one token, "quick" is another, "brown" is another.

From the training corpus you build the **vocabulary** of unique words. Each unique word is given a **token ID**. This is the job of the tokenizer when you say you are training a tokenizer. The steps:

1. Create a corpus.
2. Tokenize the corpus with one of the tokenization algorithms.
3. Build the vocabulary of unique tokens.
4. Give each token an ID.

With 50,000 tokens in the vocabulary, the IDs run from 0 to 49,999. That is vocabulary building.

This English example works for any language: Thai, Marathi, English, or a medical or finance vocabulary, any jargon. Whether you change the language or the domain, the vocabulary depends only on your domain corpus and on nothing else. You then train your model on that vocabulary only.

There will always be words outside the vocabulary. How different organisations handle them is covered below, but the possibility is always there.

## Why not words as tokens? Subword models

So why tokenize into pieces at all? Why not simply use words as tokens? Because of the weaknesses of word-based structure, subword models became the popular choice.

| Kind of word | Example | Word vocabulary | Subword vocabulary |
| --- | --- | --- | --- |
| Common words | hat, learn | own entry | own entry |
| Variations | taaaaasty | a new entry of its own | taa## aaa## sty |
| Misspellings | laern | a new entry of its own | la## ern## |
| Novel items | Transformerify | missing: `[UNK]` | Transformer## ify |

"hat" is a word. In vocabulary mapping it gets one token, its own token ID, and then it is converted into an embedding. "learn" is a proper, legitimate English word: it can have its own token, its own ID and its own embedding.

"taaaaasty" is not a legitimate English word. With word-based tokens it would be an individual entry in the vocabulary, even though its meaning is still "tasty". What we care about is the semantic meaning of the tokens. Subword tokenization algorithms divide such a word into pieces: here "taaaaasty" becomes three tokens. Each of the three gets its own token ID, and three embeddings are generated. How the algorithm decides is shown below.

Now take a misspelling such as "laern". If the corpus contains such a misspelt word, you will of course pre-process and try to correct the spellings. If some misspellings remain, the word-based vocabulary learns the typo as a new token. With subword tokenization the word is split into pieces, here 2 tokens.

"Transformerify" is again just an adjective-like novel word. A subword tokenizer keeps "Transformer" and gives the ending its own embedding. This is what dividing words into subwords means.

**Notation.** `##` marks a continuation piece in WordPiece, the tokenizer used by BERT. Byte-level BPE (GPT, Llama, Qwen) marks a leading space instead: `Ġtasty` is "tasty" with a space before it.

## Types of tokens

We can have different types of tokens. Initially the idea started with words. Take the text "unhappiness!".

| Type | Tokens | Count |
| --- | --- | --- |
| Word | unhappiness, ! | 2 |
| Subword | un, happi, ness, ! | 4 |
| Character | u, n, h, a, p, p, i, n, e, s, s, ! | 12 |
| Byte | "Apple" is 65 112 112 108 101; one Hindi character "क" is 224 164 149 | 5 and 3 |

"Unhappiness" is one word, treated as one token, and the exclamation sign is another token. Classical static embedding algorithms such as word2vec use this kind of word-based tokenization. The problem is what happens with words you have never seen in your training corpus.

**What goes wrong with word tokens.** Your training data set is only as complete as your ability to collect and process all the documents. So it is highly likely that some words are not part of the vocabulary: they are out of vocabulary (OOV). If one arrives at inference time, an OOV token is produced and the application fails. It cannot generate a proper answer.

The other problem is duplicates: apology, apologise, apologist. The meaning is the same, yet in a word-based vocabulary each gets its own token. That increases the vocabulary size. More token IDs mean more embeddings, and so, indirectly, a larger input matrix going into the transformer. That consumes a lot of memory. It also causes generalisation problems, because all these words have similar semantic meaning. That is why word-level tokens are no longer popular. Instead we divide every word into subwords, and each subword is a token.

**Character tokens** are also possible, but not popular. They are used in some research models. CANINE is a character-level model.

**Byte-level tokens.** Take the word "apple". Text is stored in a Unicode character format, and every English character takes one byte, with a value from 0 to 255. Capital "A" is byte 65, and "p" is byte 112, and so on. So the word "Apple" produces 5 tokens. But the vocabulary has just 256 tokens, because there are 256 unique byte values, and combinations of bytes represent every word.

A Hindi character is different. It is represented in the computer by 3 bytes. In byte-level tokens that is three tokens for one character. ByT5 is a byte-level model.

:::note Correction
Text is stored as UTF-8 bytes, each with a value from 0 to 255. Unicode itself has far more than 256 characters: that is why a Hindi character takes 3 bytes. The vocabulary is 256 because it holds the 256 possible byte values, not 256 characters.
:::

These are the different ways to create tokens from a corpus. **Subword tokenization** is the popular method, and the types above are the example of it. Every modern LLM uses it. The subword split in the table is illustrative; real splits depend on the learned vocabulary. OpenAI's `cl100k_base` splits "unhappiness!" as un, h, appiness, ! (printed by the last code block). **Byte-level BPE** is subword merges built on top of bytes, used by Llama, Qwen, DeepSeek and gpt-oss.

## Subword algorithms and the two phases of a tokenizer

There are various algorithms for subword tokenization.

- WordPiece (Schuster and Nakajima, 2012), used before by BERT.
- Byte-pair encoding (BPE) (Sennrich et al., 2016).
- Unigram language modelling tokenization (Kudo, 2018).

A lot of models today are trained with BPE, or with packages that use BPE or a variant of it. So BPE is discussed in detail below.

:::note Correction
BPE became popular for language models through GPT-style models such as GPT-2. BERT does not use BPE: it uses WordPiece, which is where the `##` continuation marker comes from.
:::

At a very high level, a tokenizer has two parts.

1. **Token learner**, once, at training time. It starts from a training corpus, a collection of documents cut into sentences, and runs one of the tokenization algorithms. This step is called **tokenizer training**. It outputs the vocabulary (maybe 50,000 entries, up to about a million) and some **merge rules**. The collection of tokens is then ready as the vocabulary. This is done once, at training time.
2. **Token segmenter**, on every input, at inference. Once the model is trained with this tokenizer and is used for inference, new text arrives. The same tokenizer algorithm that was used during learning is used again. It segments the text into tokens.

For example, "hugs" is a word, and the BPE algorithm has learned two tokens for it: "hug" and "s". Each token gets its own ID, so "hugs" becomes [hug, s], for example IDs [12, 5].

In all three algorithms the vocabulary is built dynamically from the data. Frequent words get their own tokens, and rare words are split into subwords.

Whoever publishes a model also builds their own tokenizer: they train it, and use it to tokenize their corpus before feeding it to the transformer-based LLM. At inference you must use the same tokenizer to tokenize your text. That is the high-level idea. A different tokenizer produces IDs that point at the wrong embedding rows.

A reader would ask: do GPT models keep one vocabulary? No. The original GPT versions differ from later ones and it keeps changing. Trained models publish a model card, and every model's card is worth reading: it states the vocabulary size, which varies from model to model. Pick any latest model and read its card to find the vocabulary size and tokenizer.

## Byte-pair encoding, step by step

These are the steps in byte-pair encoding. The worked example earlier in this chapter does the same arithmetic.

1. **Pre-tokenize** the corpus: split it into words with a simple rule. You can use whitespace, or write a regular expression in code, and pre-tokenize into words.
2. **Construct a word dictionary with frequency counts.** In the corpus "hug" comes 10 times, "pug" 5 times, "pun" 12 times, "bun" 4 times, and so on. This is a toy example, and assume only these words are in the corpus: ("hug", 10), ("pug", 5), ("pun", 12), ("bun", 4), ("hugs", 5).
3. **Build the unique characters** of the corpus. Here there are 7: b, g, h, n, p, s, u. The initial vocabulary is all the unique single characters.
4. **Merge the most frequent pair** into a new token.
5. **Repeat**, and keep repeating.

To merge, look at which combinations occur the most. The pair "u" and "g" occurs 10 times in "hug", 5 times in "pug" and 5 times in "hugs": together 20 times. The same exercise is done for every pair of two characters: $(\text{p}, \text{u})$ gives pug 5 + pun 12 $= 17$; $(\text{u}, \text{n})$ gives pun 12 + bun 4 $= 16$; $(\text{h}, \text{u})$ gives hug 10 + hugs 5 $= 15$. "ug" occurs the most, at 20, so the vocabulary is extended with this two-character token.

| Iteration | Current vocabulary | Tokenization of words |
| --- | --- | --- |
| 1 | b, g, h, n, p, s, u | (h u g, 10), (p u g, 5), (p u n, 12), (b u n, 4), (h u g s, 5) |
| 2 | b, g, h, n, p, s, u, ug | (h ug, 10), (p ug, 5), (p u n, 12), (b u n, 4), (h ug s, 5) |
| 3 | b, g, h, n, p, s, u, ug, un | (h ug, 10), (p ug, 5), (p un, 12), (b un, 4), (h ug s, 5) |
| 4 | b, g, h, n, p, s, u, ug, un, hug | (hug, 10), (p ug, 5), (p un, 12), (b un, 4), (hug s, 5) |

So the vocabulary starts with all the unique characters. The first addition is the combination "ug", which came 20 times in the training corpus (10 plus 5 plus 5). Now "ug" is a new token. Repeat: which pair occurs most? "un": it occurs 12 plus 4, so 16 times. That becomes the next token. After that, the two-character combinations are done.

Now look at the three-character combination. "hug" occurs 10 times in "hug" and 5 times in "hugs": 15 in all, the maximum. One more token is added, "hug". "hug" is the merge of "h" with the token "ug", a pair like every other merge; it only looks like a three-character step.

Keep increasing the vocabulary until a number of iterations, or a target vocabulary size, is reached. The tokenizer trainer decides, for example, a vocabulary of 30,000 or 50,000 tokens. The trainer keeps iterating until it reaches that size. Here there are 10 tokens in the vocabulary: 7 characters plus ug, un and hug. That is how every model designer builds a vocabulary, up to for example 50,000 tokens.

**Merges and the first mistake to avoid.** The counts above are recounted after every merge: (p, u) falls from 17 to 12 once "ug" exists, which is why "un" (16) is chosen before "pu".

:::note Correction
The hand example speaks of two-character merges first and three-character merges after. In real BPE, every step merges the most frequent adjacent pair of current symbols, whatever their length. The merge order is ug (20), un (16), hug (15), and the code below prints it. (h, ug) is a pair of a character and a token.
:::

### What if the word is not in the vocabulary? "mug"

These are the only words in the corpus: hug, pug, pun, bun and hugs. During the application, at inference, the word "mug" is encountered. The letter "m" is not even in the vocabulary (b, g, h, n, p, s, u), and the word "mug" is not in the vocabulary either. In that case an unknown token is assigned to the word: `[UNK]`. **Segmenter:** bug becomes b u g, then b ug; hugs becomes h u g s, then h ug s, then hug s; mug becomes `[UNK]` ug.

That happens here because the corpus is tiny and the vocabulary has just 10 tokens. BPE on real corpora solves most out-of-vocabulary problems. But some tokens are still out of vocabulary: a new language or a new domain may bring characters the English corpus never had. For that there is an alternative, and many of today's models go towards byte-level BPE, explained below.

### The two hyperparameters

A reader would ask: "un" has a lower count than "ug", yet it is in the vocabulary. How? You are building the vocabulary step by step. There is a rule on top, a **minimum frequency**: you merge two symbols only if they occur together at least that many times, say 2, 3 or 5 times. It is not simply that the pairs with the maximum frequency go in: the minimum frequency is a hyperparameter.

A reader would also ask whether "pu" can be added, since it is the second most frequent pair at the start (17, and 12 once "ug" has merged). It could be added in the first iteration only if it had the highest count. With a minimum frequency of 5, any pair of characters that occurs 5 or more times qualifies, and "pu" at 12 is above that. If instead the minimum frequency is 15, "pu" at 12 does not become part of the vocabulary. So the minimum frequency decides whether any combination of characters is part of your vocabulary or not.

:::note Correction
A pair that qualifies by count is not always merged, because merging is greedy and counts are recomputed. After "ug" and then "un" are merged, "pun" is p un and "pug" is p ug, so no adjacent "p u" remains. The run below shows it: even with a minimum frequency of 5, the merges are ug, un, hug, pun, pug, hugs and "pu" never appears. The first code block also prints the "pun" merge that follows "hug".
:::

On the toy corpus, with a minimum frequency of 16, only ug (20) and un (16) qualify and training stops after 2 merges. With 17, only ug qualifies. With 21, nothing is merged at all. The second code block prints all four cases.

Order matters when counting. ("u", "g") is a pair only where "u" is immediately followed by "g". ("g", "u") is counted only if "g" is followed by "u" somewhere in the corpus, which never happens here. If a combination is not in the corpus, the algorithm never picks it up.

A reader would ask: how do we discard tokens that have no meaning in a language? There is no separate process. You take care during pre-processing, when you create the corpus. Generally nobody filters afterwards: you are just building a vocabulary. Nothing in a vocabulary is right or wrong: it is static, created in advance from corpus statistics.

The summary of the steps: pre-tokenize the corpus into words, count the frequency of each word, start the vocabulary with single characters, set the hyperparameter minimum frequency, then apply the merge rules starting with two-character combinations. The combination of ug is added because it comes 20 times, "un" because it comes 16 times. A reader would ask what minimum frequency would exclude "pu": 15 does, because 12 is below it.

**Maximum vocabulary size.** After the two-character merges you go on to the next merge, built on the previous iteration. "hug" has the highest count (15), so it becomes part of the vocabulary. You continue until you reach the desired number of tokens, which is again a hyperparameter: the maximum vocabulary size, in tokens.

A reader would ask how the same sequence, "hug", gets one count when it appears in many documents. The frequencies are combined over the whole corpus, across all documents. Counting per document and summing later gives the same total.

## Byte-level BPE

Byte-level BPE is a subtype of BPE that uses bytes instead of characters as the basic token component. Even when some characters are not part of the corpus, but appear later when the LLM is used with a search input, they can be handled. Many LLMs today, not all, use byte-level BPE. The vocabulary is based on bytes, not characters.

In plain BPE we started with characters and began merging characters. Here, take a byte. "u" is a character, represented as the byte 117. "g" is represented as the byte 103. If a merge rule says "ug" must be merged, the bytes 117 and 103 are merged, and the result must ultimately get a token ID: "ug" is given the next available token ID. For example "ID 256 = bytes [117 103] = ug"; later merges such as "hug" get the following IDs.

All these tokens, ug, hug and the rest, get their token IDs. So any unseen character has its own place. That is byte-level BPE.

Plain BPE does not use bytes. Byte-level BPE does, with a base range of 0 to 255: 256 base symbols, each an individual byte. A reader would ask whether this means 256 bytes. It means 256 byte values, 0 to 255, so every possible symbol is given an individual byte. Its tokens show a leading-space marker printed as `Ġ`.

This completely removes the possibility of unseen characters, and saves space when representing the individual elements (bytes) in the vocabulary.

:::note Correction
`[UNK]` belongs to vocabularies whose base symbols are characters (or words). A byte-level BPE vocabulary contains all 256 bytes, so every input can be encoded and there is no unknown token. The third code block shows "mug" encoded without `[UNK]`.
:::

## Advantages and limitations of BPE

**What is good about BPE:**

- Rare words are handled easily, because every word is divided into subword units. "Taaaaasty" is a rare word: it is divided into different subwords by the BPE algorithm, and that is how rare words are handled. For example, if runs like "aa" were never frequent in the corpus, it is tokenized as t, a, a, a, a, a, st, y or similar.
- It reduces the vocabulary size. The same word in a different form, a different lemma, needs no separate entry. Apology, apologise and apologist do not get three entries: they are divided into the subword "apolog" plus pieces such as "y", "ize" and "ist". That split is only a heuristic guess; the real split depends on the training corpus. Apologise and modernise do not get vocabulary entries of their own. "Reduces the vocabulary size" is relative to a word-level vocabulary that covers the same text.
- It helps generalisation, by breaking words down into subword units.

**Limitations:**

- Some languages get fragmented tokens. LLMs are now trained on many languages, and simple frequency-based rules are applied, with no linguistic rules. Other languages can have very complex morphology, that is, complex word-building rules, for example the South Indian languages or French. BPE may not suit them.
- It may not capture semantic meaning as effectively as other tokenization methods, and no standard grammatical rules are followed.

The last code block shows the cost side of fragmentation: a Hindi sentence of 15 characters takes 14 tokens in `cl100k_base`, against 5 for its English translation. Still, BPE or one of its variants is a very popular algorithm.

## Which library to use: SentencePiece, Hugging Face, tiktoken

When you build your own tokenizer you do not write such an algorithm yourself. Libraries do it.

**SentencePiece** is an open-source library developed by Google that implements BPE and the Unigram language-model algorithm, and you choose between them. Unigram uses single subword units scored by a unigram (1-gram) language model.

The key difference is how whitespace is handled. The BPE algorithm uses a pre-tokenizer step: a script divides "Tokenization matters" into two words, "Tokenization" and "matters". The SentencePiece library handles the space as a leading underscore, written `▁`. Different libraries deal with white space in different ways.

- Input: `Tokenization matters`
- Whitespace-marked: `▁Tokenization▁matters`
- Pieces: `▁Token`, `ization`, `▁matters`

The byte-level BPE algorithm used by the latest GPT, Llama and Qwen models also marks the leading space, by the character `Ġ`. That is the token that comes out, and you will see this output in the tokenizer demo code below.

**Which tokenizer framework should you use?** It depends on your objective. To train a new tokenizer or extend an existing one, use the open-source tokenizer in the Hugging Face library. Hugging Face is the platform where most open-source models are published, and this course uses it with PyTorch throughout.

A reader would ask why the vocabulary holds 0 to 255 and not 256 bytes. The byte values run 0 to 255, so there are 256 symbols. Plain BPE does not use bytes, byte-level BPE does, and every symbol gets an individual byte. A reader would also ask how rare words fare: "tasty" written as a rare word, with many repeated letters, is divided by the BPE algorithm into different subwords, and that is how rare words are handled.

The Hugging Face `tokenizers` library, in code: `from tokenizers import Tokenizer`, then `tokenizers.models.BPE`. The BPE algorithm is already available: you use it. You create a `Tokenizer` object and pass it the BPE model, then use a BPE trainer. The second and third code blocks do exactly that.

If you are building an open-source model pipeline, you are not training a tokenizer but developing an application on open-source models. There you also use the Hugging Face tokenizers, through the `transformers` library. If you use proprietary models such as OpenAI's, you use `tiktoken`, a library OpenAI has published.

Because OpenAI's tokenizer is public, you can use `tiktoken` to tokenize your own text. Its purpose is token counting, because you use their API and do not download any model. OpenAI's models are hosted, but `tiktoken` is the open-source library with which you can use OpenAI's tokenization. Claude and Gemini have their own APIs with which you can count tokens. These are proprietary models, so you cannot use them to build your own pipeline, download them, or extend their tokenizers. That is the landscape of tokenizer frameworks.

| Goal | Library | What it gives you |
| --- | --- | --- |
| Train a new tokenizer (or extend one) | Hugging Face `tokenizers` | custom BPE or Unigram training; normalisation and pre-tokenisation rules; your own vocabulary size |
| Build an open-source model pipeline | Hugging Face tokenizers (through `transformers`) | loads any Hugging Face Hub model's tokenizer; chat templates and special tokens |
| Work with OpenAI API models | OpenAI `tiktoken` | fast, exact token counting; API cost estimation; encode and decode only, cannot train |

With Hugging Face, you tokenize and then the model runs on your machine. With an API, the server tokenizes; you use `tiktoken` only to count tokens and trim text to fit. `tiktoken` is open source, but you download only its vocabulary, not the model.

## Tokenizing at inference, special tokens, and the lead-in to embeddings

That ends the tokenization algorithm. A vocabulary has been built as part of tokenizer training, and now it is used with the LLM. Whatever input goes into the LLM must be tokenized again, with the vocabulary already built during tokenizer training.

Take the sample text "The brown dog". "The" has token ID 7, "brown" has token ID 0, "dog" has token ID 1. Each word in the vocabulary gets a token ID, and those IDs are fixed.

You do not pass these token IDs to the transformer as they are. You pass them on to generate **token embeddings**. How embeddings are generated comes after first understanding what embeddings are.

First, one more point about the vocabulary. It is built from the domain corpus, and **context tokens** are also added: for example an unknown token, and an end-of-text token. Those tokens are added to the vocabulary and receive token IDs. For every model they are different: one set is Llama-style, Mistral uses another. So it is very important to use a model with its own vocabulary and its own tokenizer, because the model's makers have added their own helper tokens.

The complete flow: an input text is tokenized by the same tokenizer the model was trained on, which generates the token IDs, and then the token embeddings are generated.

:::note Correction
In the toy example the unknown token is also in the vocabulary, which is why `[UNK]` has ID 0 in the second code block. Special tokens are part of the vocabulary and take IDs like any other token.
:::

What are embeddings? A recap for those who do not know them. Take a word and convert it into a vector of numbers, in a meaningful way. Say these are the dimensions on which every word is rated: animal, newborn, human, plural. Each is a feature, and each word is given a number on each. "Cat" is an animal, so on the animal dimension it gets a high number. "House" is not an animal, so on that dimension it gets a low number.

That is the meaning of an embedding: every token is converted into an embedding, which has dimensions, and every dimension captures one particular characteristic of that token. What does it look like in an embedding space? That is the subject of the [next chapter](/docs/bits/llm-for-gen-ai/session-1/embeddings).

## More from the course material

Slide content that adds to the points above.

- The three common subword algorithms and their sources: BPE (Sennrich et al., 2016), Unigram language modelling tokenization (Kudo, 2018) and WordPiece (Schuster and Nakajima, 2012).
- SentencePiece is language-agnostic and needs no pre-tokenizer: it works on the raw text stream and treats the space as part of the text. That makes it effective for unsegmented languages such as Chinese, Japanese and Thai, which do not separate words with spaces. It served as the core tokenization backend for foundational models including Google's T5 and Gemma, and Meta's Llama 1 and 2.
- Hugging Face tokenizers load any Hub model's tokenizer, with chat templates and special tokens, for Llama 3, Qwen3, DeepSeek, gpt-oss and Gemma.
- Claude and Gemini have no full local tokenizer library, so you count tokens through their APIs. Proprietary tokenizers cannot be extended.

## Code you can run

:::note Added for this site
The five blocks below are not part of the source material. They reproduce the hand example and every claim above with Hugging Face `tokenizers` 0.23.3, `sentencepiece` 0.2.3 and `tiktoken` 0.14.0 on Python, run on 2026-11-07. Each block is self-contained and deterministic. The first four run offline. The last needs the network once: `tiktoken` downloads its `cl100k_base` vocabulary file (about 1.7 MB) on first use and caches it.
:::

First, we run BPE by hand in plain Python, printing the top four pair counts at every step so the merge order can be checked against the worked example.

```python
from collections import Counter

corpus = {("h", "u", "g"): 10, ("p", "u", "g"): 5, ("p", "u", "n"): 12, ("b", "u", "n"): 4, ("h", "u", "g", "s"): 5}


def count_pairs(words):
    pairs = Counter()
    for word, freq in words.items():
        for a, b in zip(word, word[1:]):
            pairs[(a, b)] += freq
    return pairs


def merge(words, pair):
    merged = {}
    for word, freq in words.items():
        out, i = [], 0
        while i < len(word):
            if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
                out.append(word[i] + word[i + 1])
                i += 2
            else:
                out.append(word[i])
                i += 1
        merged[tuple(out)] = freq
    return merged


vocab = sorted({ch for word in corpus for ch in word})
print("start vocab:", vocab)
words = dict(corpus)
rules = []
for step in range(1, 5):
    pairs = count_pairs(words)
    ranked = pairs.most_common(4)
    best = ranked[0][0]
    print(f"step {step}: top pairs {ranked}")
    words = merge(words, best)
    rules.append(best)
    vocab.append("".join(best))
    print("   merged", best, "->", "".join(best))
print("final vocab:", vocab)
print("words:", words)


def segment(text):
    pieces = list(text)
    for a, b in rules:
        i = 0
        while i < len(pieces) - 1:
            if (pieces[i], pieces[i + 1]) == (a, b):
                pieces[i:i + 2] = [a + b]
            else:
                i += 1
    return pieces


for w in ["bug", "hugs", "mug"]:
    pieces = segment(w)
    print(w, "->", pieces, "UNK" if any(p not in vocab for p in pieces) else "ok")
```

```text
start vocab: ['b', 'g', 'h', 'n', 'p', 's', 'u']
step 1: top pairs [(('u', 'g'), 20), (('p', 'u'), 17), (('u', 'n'), 16), (('h', 'u'), 15)]
   merged ('u', 'g') -> ug
step 2: top pairs [(('u', 'n'), 16), (('h', 'ug'), 15), (('p', 'u'), 12), (('p', 'ug'), 5)]
   merged ('u', 'n') -> un
step 3: top pairs [(('h', 'ug'), 15), (('p', 'un'), 12), (('p', 'ug'), 5), (('ug', 's'), 5)]
   merged ('h', 'ug') -> hug
step 4: top pairs [(('p', 'un'), 12), (('p', 'ug'), 5), (('hug', 's'), 5), (('b', 'un'), 4)]
   merged ('p', 'un') -> pun
final vocab: ['b', 'g', 'h', 'n', 'p', 's', 'u', 'ug', 'un', 'hug', 'pun']
words: {('hug',): 10, ('p', 'ug'): 5, ('pun',): 12, ('b', 'un'): 4, ('hug', 's'): 5}
bug -> ['b', 'ug'] ok
hugs -> ['hug', 's'] ok
mug -> ['m', 'ug'] UNK
```

**Reading the output.** Step 1 shows the four counts of the worked example: 20, 17, 16, 15. Step 2 shows (p, u) dropping from 17 to 12 after "ug" is merged, which is why "un" (16) comes next. Step 3 merges (h, ug) at 15. The script runs one step further than the worked example: the fourth merge would be (p, un) at 12, giving "pun". "bug" and "hugs" segment exactly as by hand, and "mug" contains "m", which is not in the vocabulary. If step 2 had merged (p, u), the counts would not have been recomputed after the first merge.

**Line by line.**

- `pairs[(a, b)] += freq` is the weighting: a pair inside "pun" counts 12 times because "pun" appears 12 times.
- `merged[tuple(out)] = freq` rewrites every word with the new symbol before the next count. Skipping this rewrite is the most common hand-calculation error.
- `for a, b in rules:` in `segment` replays merges in learned order. Applying them in a different order can give a different split.

Next, we train the same tokenizer with Hugging Face `tokenizers`, then repeat the training with four minimum-frequency settings.

```python
import json
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

counts = {"hug": 10, "pug": 5, "pun": 12, "bun": 4, "hugs": 5}
corpus = [w for w, n in counts.items() for _ in range(n)]


def train_bpe(vocab_size, min_frequency=0):
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=["[UNK]"],
        show_progress=False,
    )
    tok.train_from_iterator(corpus, trainer=trainer)
    return tok


tok = train_bpe(vocab_size=11)
print("vocab:", sorted(tok.get_vocab().items(), key=lambda kv: kv[1]))
print("merges:", json.loads(tok.to_str())["model"]["merges"])
for word in ["bug", "hugs", "mug"]:
    enc = tok.encode(word)
    print(f"{word:5} -> {enc.tokens} ids {enc.ids}")

for min_freq in [0, 16, 17, 21]:
    small = train_bpe(vocab_size=50, min_frequency=min_freq)
    merges = json.loads(small.to_str())["model"]["merges"]
    print(f"min_frequency={min_freq:2} -> {len(merges)} merges {merges}")
```

```text
vocab: [('[UNK]', 0), ('b', 1), ('g', 2), ('h', 3), ('n', 4), ('p', 5), ('s', 6), ('u', 7), ('ug', 8), ('un', 9), ('hug', 10)]
merges: [['u', 'g'], ['u', 'n'], ['h', 'ug']]
bug   -> ['b', 'ug'] ids [1, 8]
hugs  -> ['hug', 's'] ids [10, 6]
mug   -> ['[UNK]', 'ug'] ids [0, 8]
min_frequency= 0 -> 7 merges [['u', 'g'], ['u', 'n'], ['h', 'ug'], ['p', 'un'], ['p', 'ug'], ['hug', 's'], ['b', 'un']]
min_frequency=16 -> 2 merges [['u', 'g'], ['u', 'n']]
min_frequency=17 -> 1 merges [['u', 'g']]
min_frequency=21 -> 0 merges []
```

**Reading the output.** A library trained with a vocabulary size of 11 (10 symbols plus `[UNK]`) learns exactly the hand merges: ug, un, hug. The segmenter agrees too, and "mug" becomes `[UNK]` with ID 0 followed by "ug". "hugs" maps to IDs [10, 6] here rather than the [12, 5] used as an illustration earlier: IDs are just positions in this particular vocabulary.

The minimum-frequency lines show the hyperparameter at work. At 16, the second merge (un, 16) still qualifies and the third (hug, 15) does not. A surprise is the first line: asked for up to 50 tokens, training stops after 7 merges. By then every word in the corpus is a single token, so there are no pairs left to merge. The maximum vocabulary size is a ceiling, not a target the trainer must reach.

**Line by line.**

- `corpus = [w for w, n in counts.items() for _ in range(n)]` repeats each word by its count, so the library sees the same weighted frequencies as the hand example.
- `pre_tokenizers.Whitespace()` is step 1 of BPE: split into words first, so no merge can cross a word boundary.
- `json.loads(tok.to_str())["model"]["merges"]` reads the merge list from the saved tokenizer. The vocabulary plus this ordered list is the whole trained tokenizer.

Next, we train byte-level BPE on the same corpus and encode words with characters it never saw, including Hindi and an emoji.

```python
import json
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

counts = {"hug": 10, "pug": 5, "pun": 12, "bun": 4, "hugs": 5}
corpus = [w for w, n in counts.items() for _ in range(n)]

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=259,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    show_progress=False,
)
tok.train_from_iterator(corpus, trainer=trainer)

vocab = tok.get_vocab()
print("vocab size:", len(vocab))
print("merges:", json.loads(tok.to_str())["model"]["merges"])
print("new tokens:", sorted((i, t) for t, i in vocab.items() if i >= 256))
for text in ["hugs", "mug", "Apple", "क", "hug 🙂"]:
    enc = tok.encode(text)
    print(f"{text!r:9} bytes={len(text.encode('utf-8'))} tokens={enc.tokens} ids={enc.ids} back={tok.decode(enc.ids)!r}")
```

```text
vocab size: 259
merges: [['u', 'g'], ['u', 'n'], ['h', 'ug']]
new tokens: [(256, 'ug'), (257, 'un'), (258, 'hug')]
'hugs'    bytes=4 tokens=['hug', 's'] ids=[258, 82] back='hugs'
'mug'     bytes=3 tokens=['m', 'ug'] ids=[76, 256] back='mug'
'Apple'   bytes=5 tokens=['A', 'p', 'p', 'l', 'e'] ids=[32, 79, 79, 75, 68] back='Apple'
'क'       bytes=3 tokens=['à', '¤', 'ķ'] ids=[156, 97, 243] back='क'
'hug 🙂'   bytes=8 tokens=['hug', 'Ġ', 'ð', 'Ł', 'Ļ', 'Ĥ'] ids=[258, 220, 172, 253, 247, 224] back='hug 🙂'
```

**Reading the output.** The vocabulary is 256 bytes plus 3 merges, the same three as before, and the first merge "ug" gets ID 256 as described above. "mug" now encodes as m, ug with no unknown token, because "m" is one of the 256 bytes. The Hindi character becomes its 3 bytes and the emoji its 4 bytes (8 bytes in total with "hug" and the space). Every input decodes back to the original text exactly, which is the test that nothing was lost.

Two details differ from the source's illustration. First, the base IDs are not the raw byte values: "A" is byte 65 but ID 32 here, because the library numbers the 256 byte symbols in its own order. Second, "hug" is ID 258 here, not 257 as in the primer's illustration, because "un" was merged before it. IDs depend on the library and on merge order; only the mechanism is fixed.

**Line by line.**

- `initial_alphabet=pre_tokenizers.ByteLevel.alphabet()` puts all 256 byte symbols into the vocabulary before training, even bytes the corpus never uses. That is what removes `[UNK]`.
- `pre_tokenizers.ByteLevel(...)` maps each byte to a printable character, which is why the Hindi bytes print as à, ¤, ķ and the space as `Ġ`.
- `tok.decoder = decoders.ByteLevel()` reverses that mapping, so `decode` returns real text rather than the printable stand-ins.

Next, we train SentencePiece in both modes, BPE and Unigram, on a small English corpus and inspect the `▁` pieces.

```python
import io
import sentencepiece as spm

sentences = [
    "Tokenization matters for every language model.",
    "Token counts decide the price of a request.",
    "A tokenizer splits text into tokens.",
    "Tokenization of rare words produces more tokens.",
    "The organization trained its own tokenizer.",
    "Good tokenization keeps common words whole.",
    "These matters are settled before the model is trained.",
    "Every token maps to an integer ID.",
] * 20

for model_type in ["bpe", "unigram"]:
    buffer = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(sentences),
        model_writer=buffer,
        model_type=model_type,
        vocab_size=80,
        character_coverage=1.0,
        hard_vocab_limit=False,
        minloglevel=2,
    )
    sp = spm.SentencePieceProcessor(model_proto=buffer.getvalue())
    pieces = sp.encode("Tokenization matters", out_type=str)
    ids = sp.encode("Tokenization matters")
    print(f"{model_type:7} vocab={sp.get_piece_size()} pieces={pieces} ids={ids}")
    print(f"        decoded back: {sp.decode(ids)!r}")
    print(f"        unseen 'Zebra': {sp.encode('Zebra', out_type=str)} ids={sp.encode('Zebra')} unk_id={sp.unk_id()}")
```

```text
bpe     vocab=80 pieces=['▁Token', 'ization', '▁m', 'att', 'ers'] ids=[28, 20, 11, 38, 40]
        decoded back: 'Tokenization matters'
        unseen 'Zebra': ['▁', 'Z', 'e', 'b', 'ra'] ids=[47, 0, 48, 77, 23] unk_id=0
unigram vocab=74 pieces=['▁Token', 'iz', 'at', 'i', 'o', 'n', '▁ma', 'tt', 'er', 's'] ids=[26, 46, 13, 7, 6, 9, 18, 22, 11, 4]
        decoded back: 'Tokenization matters'
        unseen 'Zebra': ['▁', 'Z', 'e', 'b', 'ra'] ids=[3, 0, 8, 57, 65] unk_id=0
```

**Reading the output.** Both models mark word starts with `▁` and decode back to the exact input, spaces included, with no pre-tokenizer. The BPE model produces `▁Token` and `ization` as in the source's example, but splits "matters" into `▁m`, `att`, `ers`, because "matters" appears in only 2 of the 8 sentences. With a vocabulary of 80 and 160 lines of training text, there is not enough data to learn every word. The Unigram model splits more finely still, and stopped at 74 pieces.

The unseen word "Zebra" exposes the failure case. "Z" never occurs in the corpus, so it maps to ID 0, the unknown token, in both models. SentencePiece starts from characters, so it has the same `[UNK]` problem as character-level BPE. The library has a `byte_fallback` training option for this; it was not tested here.

**Line by line.**

- `model_writer=buffer` trains entirely in memory, so the block leaves no model files behind.
- `hard_vocab_limit=False` lets training stop below 80 pieces on a tiny corpus instead of failing, which is why Unigram reports 74.
- `sp.unk_id()` returns the ID reserved for unknown pieces; seeing that ID (0) inside an encoding means information was lost.

Finally, we count bytes and tokens with `tiktoken`, the counting library for OpenAI models, on English, Hindi and code.

```python
import tiktoken

texts = {
    "word": "unhappiness!",
    "English": "Where is the station?",
    "Hindi": "स्टेशन कहाँ है?",
    "code": "for i in range(10): print(i)",
}

print("bytes of 'Apple':", list("Apple".encode("utf-8")))
print("bytes of 'क':", list("क".encode("utf-8")))

enc = tiktoken.get_encoding("cl100k_base")
print("cl100k_base vocabulary size:", enc.n_vocab)
for name, text in texts.items():
    ids = enc.encode(text)
    pieces = [enc.decode_single_token_bytes(i).decode("utf-8", errors="replace") for i in ids]
    print(f"{name:8} chars={len(text):3} bytes={len(text.encode('utf-8')):3} tokens={len(ids):3} {pieces}")
```

```text
bytes of 'Apple': [65, 112, 112, 108, 101]
bytes of 'क': [224, 164, 149]
cl100k_base vocabulary size: 100277
word     chars= 12 bytes= 12 tokens=  4 ['un', 'h', 'appiness', '!']
English  chars= 21 bytes= 21 tokens=  5 ['Where', ' is', ' the', ' station', '?']
Hindi    chars= 15 bytes= 39 tokens= 14 ['स', '्�', '�', 'े�', '�', 'न', ' क', 'ह', 'ा�', '�', ' ह', '�', '�', '?']
code     chars= 28 bytes= 28 tokens= 10 ['for', ' i', ' in', ' range', '(', '10', '):', ' print', '(i', ')']
```

**Reading the output.** The byte values match the source exactly: "Apple" is 65 112 112 108 101 and "क" is 224 164 149. `cl100k_base` has 100,277 tokens. "unhappiness!" is 4 tokens, as in the illustration, but split differently (un, h, appiness, !). The English question is 5 tokens; its Hindi translation is 14 tokens for 15 characters, nearly three times as many. That ratio goes straight into price and context use. Several Hindi tokens print as `�` because they hold only part of a character's bytes: byte-level tokens need not end on a character boundary.

**Line by line.**

- `tiktoken.get_encoding("cl100k_base")` loads a fixed, published vocabulary. There is no training call, which is the "encode and decode only" limit in the framework table.
- `enc.decode_single_token_bytes(i)` returns the raw bytes of one token; `errors="replace"` prints `�` for a token that is not complete UTF-8 on its own.

## Try it in the lab

Move the merge slider and watch the corpus words fuse into longer tokens, because each merge rewrites every word before the next pair is counted.

<BitsBpeMergeLab />

**What each control does.**

- **merges applied** replays the first 0 to 7 learned merges (the maximum shrinks when the minimum frequency stops training earlier).
- **min frequency** sets the smallest pair count allowed to merge, from 0 to 25.

**Try it yourself.**

1. Leave the defaults, 3 merges and a minimum frequency of 0. The first history line is ug at 20 with runners-up 17, 16 and 15, the counts of the worked example. The vocabulary has 10 symbols, and the new words segment as b ug, hug s and `[UNK]` ug, exactly as the library printed.
2. Set merges applied to 7. Every corpus word is now a single token, the vocabulary has 14 symbols, and the status line says no pairs are left. This is the `min_frequency= 0 -> 7 merges` line of the second code block: the trainer stops below its maximum size because there is nothing left to merge. "hugs" is now one token.
3. Set min frequency to 16. The merge slider stops at 2 (ug and un), the status line reads "stopped: best pair (h, ug) 15 < min 16", and "hugs" falls back to h ug s. Move it to 17 for 1 merge and to 21 for none, matching the printed 2, 1 and 0 merges.

## Common mistakes

- **Forgetting to recount after each merge.** It feels natural to rank all pairs once and merge them in that order. The counts change after every merge: (p, u) falls from 17 to 12 once "ug" exists. Recount on the rewritten words every time.
- **Using a different tokenizer from the model's.** Two tokenizers both produce "tokens", so they seem interchangeable. Their IDs point at different rows of the embedding table, and special tokens differ between models. Always load the tokenizer published with the model.
- **Expecting byte-level IDs to equal byte values.** The bytes of "A" are 65, so it seems its ID must be 65. Libraries number the 256 base symbols in their own order; in the run above "A" is ID 32. Treat IDs as opaque positions in one specific vocabulary.
- **Assuming a subword tokenizer never produces `[UNK]`.** BPE and SentencePiece both split rare words into pieces, so OOV seems solved. If they start from characters, an unseen character ("m" in "mug", "Z" in "Zebra") is still unknown. Only a byte-level base (or a byte fallback) removes it.
- **Estimating cost in words.** English is close to one token per word, so word counts feel good enough. The Hindi sentence above costs 14 tokens for 15 characters. Count tokens with the model's tokenizer, or with the provider's counting API.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> With the merges ug, un, hug learned in order, how is "pugs" segmented, and is any piece unknown?</summary>

Start from p u g s. Apply ug: p ug s. Apply un: no "u n" pair. Apply hug: no "h ug" pair. The result is p, ug, s, and every piece is in the vocabulary, so nothing is unknown.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What do the token learner and the token segmenter each produce, and how often does each run?</summary>

The learner runs once, at training time, on the corpus and produces the vocabulary plus the ordered merge rules. The segmenter runs on every input, at inference, applies those rules and looks up the token IDs. The tokenizer is trained before the model, and the model must always be used with its own tokenizer.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Change the corpus to ("hug", 10), ("pug", 5), ("pun", 20), ("bun", 4), ("hugs", 5). Which pair is merged first, and which second?</summary>

Count: $(u, g) = 10 + 5 + 5 = 20$; $(p, u) = 5 + 20 = 25$; $(u, n) = 20 + 4 = 24$; $(h, u) = 10 + 5 = 15$. $(p, u)$ wins with $25$ and becomes "pu". Now "pug" is pu g and "pun" is pu n. Recount: $(u, g) = $ hug 10 + hugs 5 $= 15$; $(pu, n) = 20$; $(pu, g) = 5$; $(u, n) = $ bun 4; $(h, u) = 15$. $(pu, n)$ wins with $20$ and becomes "pun". In words: raising one word's count changed the first merge, and the recount then built on it.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> With byte-level BPE on the toy corpus, why does "mug" not produce an unknown token, and how many tokens does it use?</summary>

The vocabulary starts with all 256 byte values, so the byte for "m" is already there even though the corpus never used it. The merges then turn u g into "ug". "mug" becomes m, ug: 2 tokens, as printed in the third code block.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> You must count tokens for a Llama 3 model, a GPT model and a Claude model. Which tool do you use for each, and why is "count words and multiply" a poor substitute?</summary>

Llama 3: load its tokenizer from the Hugging Face Hub and encode locally. GPT: `tiktoken`, which counts exactly but cannot train. Claude: its token-counting API, because there is no full local library. Word counts are a poor substitute because tokens per word vary by language and content: in the last code block the English question was 5 tokens and its Hindi translation 14.

</details>

## Go deeper

These are listed in the course material and were not re-opened for this chapter, except where noted.

- Rico Sennrich, Barry Haddow and Alexandra Birch, "Neural Machine Translation of Rare Words with Subword Units" (2016), the BPE paper.
- Taku Kudo, "Subword Regularization" (2018), the Unigram language-model tokenizer.
- Mike Schuster and Kaisuke Nakajima, "Japanese and Korean Voice Search" (2012), the origin of WordPiece.
- "Neural Machine Translation with Byte-Level Subwords", the byte-level BPE paper listed in the course references.
- Hugging Face LLM course, chapter 6, section 5 (byte-pair encoding): https://huggingface.co/learn/llm-course/en/chapter6/5
- Dan Jurafsky and James H. Martin, *Speech and Language Processing*, 3rd edition draft (January 2026), chapter 2.
- Library versions tested on 2026-11-07: `tokenizers` 0.23.3, `sentencepiece` 0.2.3, `tiktoken` 0.14.0.

## Check yourself

- [ ] I can run BPE by hand on a small weighted corpus, recounting after every merge, and explain why "un" is merged before "pu" in the toy example.
- [ ] I can segment a new word by replaying merges in order, and say when the result contains `[UNK]`.
- [ ] I can explain how byte-level BPE removes unknown tokens, and why its IDs need not equal byte values.
- [ ] I can say what the min-frequency and maximum-vocabulary-size hyperparameters do, and predict the merges for a given min frequency.
- [ ] I can explain SentencePiece's `▁` whitespace handling and why it suits Chinese, Japanese and Thai.
- [ ] I can pick Hugging Face `tokenizers`, Hugging Face model tokenizers or `tiktoken` for a given job.

## Where to go next

- Next: [Embeddings and positions](/docs/bits/llm-for-gen-ai/session-1/embeddings), where token IDs become rows of the embedding table.
- Related: [NLP primer](/docs/bits/llm-for-gen-ai/nlp-primer), for the vocabulary and OOV terms this chapter builds on.
