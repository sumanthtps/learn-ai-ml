---
id: bits-llm-ram-s8-walk
title: "The revision walk through Sessions 1 to 7: byte-pair encoding, position embeddings and where the worked examples are"
sidebar_label: "7 · Revision walk"
sidebar_position: 7
slug: /bits/llm-for-gen-ai/session-8-by-ram/revision-walk
description: "How to revise from the slides: the byte-pair encoding worked example, token and position embeddings added together, a topic-by-topic map of Sessions 1 to 7 with links, and what to expect in the mid-semester paper."
tags: [bits, llm, revision]
---

import Infographic from '@site/src/components/Infographic';
import BitsBpeMergeLab from '@site/src/components/viz/BitsBpeMergeLab';

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 8 · Prof. Prasad P. Ramanathan · 12 December 2026.

**In one line.** Most mid-semester questions are worked examples that already sit inside the slides, so revise by redoing each example by hand, and use the map below to find the chapter for every topic.

:::tip Before you start

- [Sessions 1 to 7](/docs/bits/llm-for-gen-ai/course-map) as you have read them. This chapter points back to them.
- Reading time: about 30 minutes. After this chapter you can:
  - run byte-pair encoding by hand on a small corpus;
  - add token embeddings and position embeddings;
  - name the chapter to revise for every topic.

:::

:::note Source and status

- Follows the second half of the class of 12 December 2026: the byte-pair-encoding example, the slide-by-slide revision, and the closing remarks on the paper.
- The deck for the early sessions was not among the supplied files. The byte-pair-encoding counts below were recomputed in Python and agree with the numbers spoken in class.
- The size of the paper (about six questions of five marks) was said with hedging. It is not confirmed.

:::

## In 30 seconds

- A teacher who says "the exam uses the examples from the slides" is telling you where to look.
- Redo each slide example with a pencil until you get the same numbers.
- The topics are all taught. You only need to be analytical about spotting which example a question is built on.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Byte-pair encoding (BPE) | Build a vocabulary by merging the most frequent adjacent pair | $u, g \to ug$ |
| Merge | One step that joins the most frequent pair into a new token | Count 20 |
| WordPiece | A related method that marks continuation pieces with `##` | `##ug` |
| Unigram | A related method that prunes a large vocabulary by likelihood | A model over pieces |
| Token ID | The row number of a token in the vocabulary | quick is 6 |
| Position ID | The slot number of a token in the sentence | 0, 1, 2 |

## How to revise: look for examples inside the slides

- Some questions are examples that are **embedded in the slides**. For example, last year's paper had a question on **tokenisation**.
- Each slide that has an example is a potential question. Go through every slide **not only conceptually** but also to pick up the **illustrations**: the same examples can be checked in a test.
- Each such example is worth working to the end.

## Byte-pair encoding, worked

The slide's corpus: the words **hug, pug, pun, bun** and **hugs**, each with a count of how often it occurs. The counts: hug 10, pug 5, pun 12, bun 4, hugs 5.

The steps:

1. Start from the **single characters**: h, u, g, p, n, b, s. Each word is split into characters.
2. **Count adjacent pairs**, weighted by the word counts.
3. **Merge the most frequent pair** into a new token.
4. Repeat until the vocabulary reaches the target size.

Pair counts at the start:

| Pair | Where it occurs | Count |
| --- | --- | --- |
| $(u, g)$ | hug 10, pug 5, hugs 5 | $10 + 5 + 5 = 20$ |
| $(p, u)$ | pug 5, pun 12 | $5 + 12 = 17$ |
| $(u, n)$ | pun 12, bun 4 | $12 + 4 = 16$ |
| $(h, u)$ | hug 10, hugs 5 | $10 + 5 = 15$ |
| $(b, u)$ | bun 4 | $4$ |
| $(g, s)$ | hugs 5 | $5$ |

- **Merge 1**: $(u, g)$ at 20 becomes **ug**. The words are now h ug, p ug, p u n, b u n, h ug s.
- **Merge 2**: now $(u, n)$ at 16 is the best. It becomes **un**.
- **Merge 3**: $(h, ug)$ at 15 becomes **hug**. Now "hug" is a single token and "hugs" is hug followed by s.

<Infographic
  src="/img/bits-llm-ram-s8/bpe-merges.svg"
  alt="A table with three merges. Merge 1: u and g, count 20. Merge 2: u and n, count 16. Merge 3: h and ug, count 15. The last column shows the words after each merge."
  caption="Where to look: 1. the middle column: the best pair and its count at each step. 2. the right column: how the five words are split afterwards."
/>

- In words: always merge the pair that occurs most often across the whole corpus, counting each word as many times as it occurs.
- The "ug" count of 20 combines three words: 10 from hug, 5 from pug and 5 from hugs.

### Other tokenisers

- **WordPiece** marks a continuation with a double hash. In the exam-style version, you track three characters at a time and put a double hash after each chunk. The word need not be a real English word. You then go through the same merging steps: merge the most frequent pair into a new token and repeat until you cover the vocabulary.
- **Unigram** modelling is another method.

:::note Correction

- The recording spells one corpus word as "burn". The word on the slide is **bun**, and the counts above use it.
- In real WordPiece the `##` prefix marks a piece that continues a word, and merges are chosen by a score and not by raw pair count alone. The three-characters rule is the exam-style convention described in class.

:::

## Token embeddings plus position embeddings

- The slides show token embeddings and **position embeddings** being added. Each of these illustrations is a potential problem.
- A **token embedding** comes from the vocabulary and the width of the model.
- A **position embedding** can be the simple location of the token in the sentence. A **rotary** embedding (RoPE) is the alternative.
- There are two different numbers: a **position ID** 0, 1, 2 for the slots, and a **vocabulary-based token ID** for the word. For a sentence "brown dog" the positions are 0 and 1, while in the vocabulary brown may be row 0 and dog row 1.
- The two embeddings are **added** to give the model's input.

Worked example. Vocabulary in alphabetical order: brown 0, dog 1, fox 2, jumps 3, lazy 4, over 5, quick 6, the 7. The sentence "the quick brown" gives token IDs $7, 6, 0$ and position IDs $0, 1, 2$.

```python
import numpy as np

vocab = ["brown", "dog", "fox", "jumps", "lazy", "over", "quick", "the"]
ids = [vocab.index(w) for w in "the quick brown".split()]
print("token ids", ids, "position ids", [0, 1, 2])

token_table = np.arange(len(vocab) * 3).reshape(len(vocab), 3)
position_table = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]])
tok = token_table[ids]
print("token embeddings")
print(tok)
print("plus position embeddings")
print(tok + position_table)
```

**Reading the output.**

- `token ids [7, 6, 0] position ids [0, 1, 2]`: the IDs of the worked example, which match the course figure.
- The token embeddings are rows 7, 6 and 0 of the table: `[21 22 23]`, `[18 19 20]`, `[0 1 2]`.
- After adding the position rows the middle row is `[19 20 21]` and the last is `[2 3 4]`. The first row is unchanged because position 0 adds zeros.
- The tables hold plain integers so you can check by hand. Real tables are learned.

**Line by line.**

- `token_table[ids]` picks rows by token ID, the same row selection as the one-hot product of the first chapter.
- `tok + position_table` is a plain element-wise sum.

Run the byte-pair merges in code and compare with the table above.

```python
from collections import Counter

words = {"hug": 10, "pug": 5, "pun": 12, "bun": 4, "hugs": 5}
pieces = {w: list(w) for w in words}

for merge in range(1, 4):
    pairs = Counter()
    for w, f in words.items():
        p = pieces[w]
        for a, b in zip(p, p[1:]):
            pairs[(a, b)] += f
    (a, b), count = pairs.most_common(1)[0]
    print("merge", merge, "best pair", (a, b), count, "others", sorted(pairs.values(), reverse=True)[1:4])
    for w, p in pieces.items():
        out, i = [], 0
        while i < len(p):
            if i < len(p) - 1 and p[i] == a and p[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(p[i])
                i += 1
        pieces[w] = out
    print("  ", pieces)
```

**Reading the output.**

- Merge 1: `('u', 'g') 20`, with the next best pairs at 17, 16 and 15. These are the counts of the table.
- Merge 2: `('u', 'n') 16`. Merge 3: `('h', 'ug') 15`.
- After merge 3 the words are `hug`, `p ug`, `p un`, `b un` and `hug s`.

**Line by line.**

- `pairs[(a, b)] += f` weights every pair by the word's count.
- The inner `while` merges **every** occurrence of the best pair in a word, left to right.

## Lab: replay the merges

<BitsBpeMergeLab />

**What each control does.**

- **merges applied** replays the first 0 to 7 learned merges.
- **min frequency** sets the smallest pair count allowed to merge, from 0 to 25.

**Try it yourself.**

1. Leave the defaults, 3 merges and a minimum frequency of 0. The first history line is `ug` at 20 with runners-up 17, 16 and 15, the counts of the worked example.
2. Set merges applied to 7. Every corpus word is now a single token and the status line says no pairs are left.
3. Set min frequency to 16. The merge slider stops at 2 (`ug` and `un`), because the best pair `(h, ug)` at 15 is below 16, so `hugs` falls back to `h ug s`.

## The map: Sessions 1 to 7, topic by topic

Sessions 1 to 7, in order. Each row is a place where worked examples sit.

| Session | Topics named in the walk | Where to revise on this site |
| --- | --- | --- |
| 1 | Tokenisation, token embeddings, the language-model head | [Tokenisation](/docs/bits/llm-for-gen-ai/session-1/tokenization), [Embeddings](/docs/bits/llm-for-gen-ai/session-1/embeddings), [Questions](/docs/bits/llm-for-gen-ai/session-1/questions) |
| 2 | Scaling laws, domain adaptation (a general pre-trained model, continued pre-training for a finance or medical model, or domain pre-training from scratch), catastrophic forgetting, emergent abilities | [Scaling laws](/docs/bits/llm-for-gen-ai/session-2/scaling-laws), [Session 2 questions](/docs/bits/llm-for-gen-ai/session-2/questions) |
| 3 | Fine-tuning: continued pre-training, LoRA for parameter-efficient fine-tuning, masked language modelling, instruction fine-tuning (supervised fine-tuning), the shapes of the LoRA matrices | [LoRA](/docs/bits/llm-for-gen-ai/session-3/lora), [PEFT](/docs/bits/llm-for-gen-ai/session-3/peft-and-adapters) |
| 4 | QLoRA and quantised low-rank adaptation, the Transformer block, gated functions | [Session 4](/docs/bits/llm-for-gen-ai/session-4/before-you-start) |
| 5 | Types of position encoding, mixture of experts, the autoregressive loop, greedy, top-k, top-p, a temperature example | [Session 5](/docs/bits/llm-for-gen-ai/session-5/before-you-start) |
| 6 | KV cache numericals, PagedAttention, speculative decoding | [Session 6 by Ram](/docs/bits/llm-for-gen-ai/session-6-by-ram/before-you-start) |
| 7 | FlashAttention, MQA, GQA, MLA (in scope); quantisation and distillation (out of scope) | [Session 7 by Ram](/docs/bits/llm-for-gen-ai/session-7-by-ram/before-you-start) |

Remarks attached to the rows:

- **Tokenisation and embeddings** (Session 1): each token gets an ID from the vocabulary, and the embedding matrix is a stack of rows, one per token. The first sample question of this class is a question on exactly this.
- **Position embeddings** (Session 1): either the location of the token alone, or a rotary embedding. Each illustration in the slides, such as token embeddings plus position embeddings, is a potential problem.
- **Domain adaptation** (Session 2): you can start from a general pre-trained model and **continue pre-training** on a domain corpus, such as finance or medicine. Or you pre-train from scratch on general data plus domain data. The first path gives a model like **FinLlama** with continued pre-training. **Catastrophic forgetting** is the risk of continued training.
- **Fine-tuning** (Session 3): continued pre-training, **LoRA** for parameter-efficient fine-tuning, masked language modelling, and instruction fine-tuning, which is supervised fine-tuning. **QLoRA** (quantised low-rank adaptation) comes next. There are many examples in the slides.
- **Architecture** (Sessions 4 and 5): the types of position encoding, gated activation functions, and the mixture of experts.
- **Inference fundamentals** (Session 5): the autoregressive loop, greedy decoding, top-k and top-p, with examples.
- **Emergent abilities**: in-context learning, instruction fine-tuning and chain-of-thought reasoning were never planned when the first LLMs were built. With one or a few examples, things became possible that nobody had expected.
- **LoRA**: the most favourite kind of question is shapes: how LoRA shrinks a matrix and gives efficiency. Go through the examples in the slides to build intuition for the shapes.
- **Temperature**: there is a worked example in the slides that the revision class did not repeat. Revisit it.
- **KV cache**: numerical examples were covered earlier. Revisit them.

## What to expect

- Almost everything has been given to you. The task is to be **analytical** about the problems that are already inside the slides, and to prepare from those.
- The paper has **no objective-type questions**. It has numericals and conceptual questions.
- About **six questions of five marks each** are expected. This was said with hedging, so do not rely on it.
- The slides for some sessions differ slightly between the shared version and the course-portal version. Where they differ, the latest version will be uploaded.
- Content-wise the course is complete for the mid-semester. The rest of the sessions come afterwards.

:::warning Not confirmed

- The number of questions and marks is not confirmed. It was said as "I believe". Check the official paper instructions.

:::

## Common mistakes

1. **Counting a BPE pair once per word instead of once per occurrence.**
   - It feels right because the word list has five entries.
   - Instead: multiply by the word's count. $(u, g)$ is $10 + 5 + 5 = 20$.
2. **Merging a pair that is no longer adjacent.**
   - It feels right because the letters still appear in the word.
   - Instead: after a merge, recount on the new pieces.
3. **Using one ID for both token and position.**
   - It feels right because both are numbers.
   - Instead: the token ID comes from the vocabulary, the position ID from the slot.
4. **Revising only concepts.**
   - It feels right because concepts feel safer.
   - Instead: redo each slide's worked example, since the paper is built from them.

## Practice questions

:::note Added for this site

- The class gave the byte-pair example and the map. These extra questions are written for this site.

:::

<details>
<summary><strong>Q1 (Easy).</strong> In the corpus above, what is the count of the pair $(p, u)$ at the start?</summary>

- pug 5 and pun 12: $5 + 12 = 17$.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> After merge 1, how is "hugs" written?</summary>

- h ug s.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Add token ID $5$ ("over") and position ID $2$ using the integer tables of the example.</summary>

- Token row 5 is $[15, 16, 17]$. Position row 2 is $[2, 2, 2]$.
- Sum: $[17, 18, 19]$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Corpus: low 5, lower 2, newest 6, widest 3. Which pair merges first?</summary>

- Pairs: $(l, o)$ appears in low and lower: $5 + 2 = 7$. $(w, e)$: lower 2 and newest 6: $8$. $(e, s)$: newest 6 and widest 3: $9$. $(s, t)$: newest 6 and widest 3: $9$.
- $(e, s)$ and $(s, t)$ tie at 9, and $(e, s)$ appears first. Ties are broken by the rule of the question: say which rule you use.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Why is it advised to revise from the slide examples?</summary>

- Questions are written to test shapes and worked numbers that are already in the slides. Redoing those examples is the most direct preparation.

</details>

## Go deeper

- The sessions' own chapters, linked in the map, hold the sources. No new external source was opened for this page.

## Check yourself

- I can run byte-pair encoding by hand and get 20, 16 and 15 for the first three merges.
- I can add a token embedding and a position embedding.
- I can find the chapter to revise for each topic.

## Where to go next

- Next: the [Session 8 cheatsheet](/docs/bits/llm-for-gen-ai/session-8-by-ram/cheatsheet).
- Related: [Tokenisation](/docs/bits/llm-for-gen-ai/session-1/tokenization).
