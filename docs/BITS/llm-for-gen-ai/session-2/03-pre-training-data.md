---
id: bits-llm-pre-training-data
title: "Pre-training data pipeline and data annealing"
sidebar_label: "3 · Data pipeline"
sidebar_position: 3
slug: /bits/llm-for-gen-ai/session-2/pre-training-data
description: "Where pre-training data comes from and how a raw corpus becomes training batches: filtering, de-duplication with MinHash, removing personal information, tokenising and packing, then data mixture, curriculum and annealing in the last stage."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';
import BitsPackingLab from '@site/src/components/viz/BitsPackingLab';

> **Source:** BITS AIMLCZG536, Module 2 (LLM Training)

**In one line.** A model is only as good as the text it reads, so pre-training starts with a pipeline that turns a raw corpus into clean, de-duplicated, packed tokens, and a plan for which data to show at which stage.

:::tip Before you start

- You know what a token is and how a tokenizer turns text into IDs ([Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization)).
- You know that pre-training predicts the next token, and what the loss measures ([Pre-training objectives](/docs/bits/llm-for-gen-ai/session-2/pre-training-objectives)).
- You know what the context window (sequence length) of a model is ([LM head and context length](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length)).

Reading time: about 35 minutes. After this chapter you can:

- list the stages of a pre-training data pipeline and say what each one removes;
- pack documents into context windows and detect near-duplicate documents with MinHash;
- explain data mixture, data curriculum and data annealing, and why the learning rate goes to zero in the last stage.

:::

## In 30 seconds

Imagine you are going to teach a student from a pile of ten million photocopied pages. Some pages are in a language you do not teach. Some are junk. Hundreds are the same news story. A few carry someone's phone number. You would sort, remove copies and black out private details before you let the student read. Pre-training data is prepared the same way. Then you decide what the student reads first, and what the last, most careful pages are. Those last pages are read slowly, with small steps, so that nothing learned earlier is lost.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Corpus | A text data set used for pre-training | FineWeb, 15T tokens |
| Filtering | Dropping text that is spam, low quality or in the wrong language | Remove a page in a language you do not want |
| De-duplication | Keeping one copy of repeated text | The same news story on 50 sites |
| MinHash | A short signature of a document whose agreement estimates how much two documents overlap | Two news copies agree on 93% of 128 slots |
| Packing | Joining documents with an end-of-document token to fill each context window | `doc1 <eos> doc2 <eos> doc3` |
| Data mixture | The share of each data source | Web 50%, code 17% |
| Data curriculum | How the mixture changes across the stages of pre-training | Easy general data first, specialised data last |
| Annealing | The last stage: learning rate falls to zero while high-quality data is upsampled | Llama 3 final stage |
| Upsampling | Showing scarce, high-quality data more often than its natural share | Maths and code examples, repeated or synthesised |

<Infographic
  src="/img/bits-llm/pre-training-data-pipeline.svg"
  alt="The pre-training pipeline: a raw corpus passes through filtering, de-duplication, PII removal and tokenize-and-pack, then mixture and curriculum feed next-token pre-training, which yields a base model that post-training turns into an assistant"
  caption="Start at the raw corpus on the left and follow the arrows: four data stages, then the one objective that never changes"
/>

Read left to right: everything before "Pre-training" is about the data, and the objective at the end never changes.

## The idea in plain words

The model cannot read the open web as it is. Raw text is huge, repetitive, partly private and unevenly useful. So each stage of the pipeline takes something out before the model sees it: wrong-language text and spam, repeated paragraphs, personal details, and wasted space in the context window.

After cleaning comes a second question: in what proportion and in what order should the cleaned sources be shown? The proportion is the data mixture. The way it changes over the stages is the data curriculum. The final stage of that curriculum is annealing.

## Worked example, step by step

Two small calculations carry the chapter: the padding that packing removes, and what a learning rate that falls to zero does to the size of an update.

**Packing by hand.** The context window holds 1,000 tokens. You have three documents of 100, 250 and 750 tokens.

1. One document per window: three windows, 3,000 slots. Padding is $900 + 750 + 250 = 1{,}900$ slots, so 63% of the compute is spent on nothing.
2. Packed: write `doc1 <eos> doc2 <eos> doc3 <eos>`, which is $101 + 251 + 751 = 1{,}103$ tokens. Cut it into windows of 1,000: two windows, 2,000 slots, $2{,}000 - 1{,}103 = 897$ padding slots.
3. The first window is completely full. Only the tail of the last window is padded.

In words: packing leaves padding only at the very end of the stream, so with many documents the waste shrinks towards zero. The code below prints 0.0% for 2,000 documents.

**Annealing by hand.** Start from a learning rate of 0.3 and lower it in a straight line to zero over four steps:

$$
\text{lr}(s) = 0.3 \times \left(1 - \frac{s}{4}\right)
$$

1. Step 0: 0.3. Step 1: 0.225. Step 2: 0.15. Step 3: 0.075. Step 4: 0.
2. A weight update is the learning rate times the gradient. If the gradient stays at 2, the updates are 0.6, 0.45, 0.3, 0.15 and 0.
3. The updates shrink to nothing, so the weights settle instead of lurching on the last few examples.

In words: each step moves the weights a little less than the one before, and the last step does not move them at all.

<Infographic
  src="/img/bits-llm/pre-training-worked-example.svg"
  alt="Left, four steps from the true-token probabilities 0.5, 0.25 and 0.125 to a loss of 1.3863 and a perplexity of 4. Right, three documents in 1,000-token windows: 1,900 padding slots one per row, 897 when packed with end-of-document tokens"
  caption="Look at the right half: compare the grey padding in the two sets of rows. The left half is the loss calculation of the objectives chapter"
/>

## Where the data comes from: corpora

We need a corpus. A corpus is nothing but a text data set for pre-training. Many corpora are available. Older ones are BookCorpus and Project Gutenberg, with the year, the size and the sources of each (books, Common Crawl, Wikipedia and so on) listed in the course material.

Today's open corpora include FineWeb, RedPajama, Dolma and The Stack. Quite a few labs give out their pre-training data. Many others do not reveal which data they trained on. The publicly available ones are the ones you can use: FineWeb alone is 15 trillion tokens, and you can use it for pre-training.

## Building the raw corpus

Take the pre-training data processing pipeline. It starts from a raw corpus. Suppose that tomorrow you want to train your own model, you have a lot of resources and somebody is sponsoring you. You start by building a raw corpus: web crawl, books, code, papers, from any open source.

If the data is licensed, take care of the licensing information. A lot of issues are happening now: the news reports blame, and carry court proceedings against, big organisations that used data without regard to privacy. So it is very important to use open data and to check the licensing requirements.

## Stage 1: filtering

Next you apply filters. You are simply collecting data from open sources. You cannot hand-pick every document or validate every web page, so you design filters.

Examples of what a filter removes:

- Text in the wrong language. If you do not want Chinese capability in your model, then a web crawl (or whatever source you use) will have raw Chinese text that you want to remove.
- Low-quality text and spam.

There are two ways to build a filter, and the choice varies from model to model.

- **Heuristic filters.** You define rules from your understanding of what you want to build: the language ID, the length (very short documents are removed), or block lists of websites. They are simple if-then-else filters.
- **A classifier.** Build a small model on high-quality text. It scores every document as high or low quality.

## Stage 2: de-duplication

De-duplication is a very important step. The same paragraphs may repeat across many similar websites. If you download from news websites, the same news appears on all of them.

The same happens in PDF documents and in books on a similar topic: a lot of material gets duplicated. De-duplication removes the repeated text.

Why? If the model sees the same text again and again, it will memorise it. It also assumes that text is an important pattern. And the compute is expensive. No new learning happens from the same text, so we do not want it.

## Stage 3: removing personal information

The next step is to remove personal information: emails, names, phone numbers, IDs, anything personal in the data.

## Stage 4: tokenising and packing

Finally we tokenise. Any tokenisation algorithm will do: you started with a raw corpus and you now generate the tokens. Then we perform packing, called data packing. This is where the input sequence length comes in.

Every document has a different length. Say one document has 100 tokens and another has 1,000. Suppose you feed one document at a time as one training example. The model can process 1,000 tokens at a time, but this document has just 100. You are wasting that processing.

Data packing packs different documents together instead of adding padding. Padding is the classical remedy: where there is extra space, you add padding. In packing you write one document, an end-of-document token, another document, an end-of-document token, and so on. That uses the input sequence length of the model fully during training.

For scale: GPT-2 used a window of 1,024 tokens, so a document of 100 tokens could be merged with several others in one pass. Today the sequence length is much larger: Llama 3 processed 4,096 tokens together at the start of its training. During training this is how packing is done. That is the high-level pre-training data pipeline.

:::note Correction
GPT-2's context window was 1,024 tokens, not 512 (BERT's was 512). Llama 3 405B was first pre-trained with sequences of 4,096 tokens, doubled to 8,192 after the first 252 million tokens, and the context window was extended to 128K in a later stage (Llama 3 paper, section 3.4). The [pre-training recipes](/docs/bits/llm-for-gen-ai/session-2/pre-training-recipes) chapter walks through the stages.
:::

## A reader would ask: is padding still there?

Yes, some padding remains. Take document 1 with 100 tokens, document 2 with 250 and document 3 with 750, and a model sequence length of 1,000. If you give one document at a time, then for document 1 about 900 tokens are wasted and you have to add 900 tokens of padding.

With packing you have document 1, then a special token that marks the end of the sentence or document, then document 2, then another end token, and so on. There can be padding at the end, but not extensively.

Sequence length and context window are the same thing. "Context window" is the term used more from the inference side, but whatever your sequence length is, that is your context window length.

## De-duplication in more depth, and assignment 1

There is a lot of theory behind de-duplication, and there are algorithms. You can de-duplicate at sentence level or at paragraph level. Those methods take more theory. If you want to try them, study them on your own and apply them in assignment 1.

In assignment 1 you pick up a raw PDF and pre-process it, performing a few pre-processing steps. There you can try. Many methods exist, not only for what should be de-duplicated but for how. This course does not go into that detail. The aim here is the data pre-processing pipeline: how to pre-process the data. The [MinHash block below](#find-near-duplicates-with-minhash) is a small working example you can start from.

## Data mixture and data curriculum

Now comes the data mixture, also called the data curriculum. Our data comes from many sources: web, books, scientific data, mathematical data, entertainment data and so on. So before pre-training, every model defines the data mixture: what proportion of each kind of data to use.

Picture four kinds of data. For each kind you define how much of the mixture it takes at each stage of pre-training. Say a yellow bar is a general source such as books. The last bar is very specialised, high-quality data, which is smaller in volume. In stage 1 you give the high-quality bar a low share. At the last stage you increase the share of high-quality data and reduce the share of the low-quality data, of which there is a lot. That is the data mixture.

Based on that, the data curriculum follows: how the mixture changes across the stages. Start with easy, general data, like the yellow bar. In the last stage, stage N, use more specialised data. Every organisation defines a data mixture and designs a data curriculum today, because pre-training happens in stages.

## Data annealing, the Llama 3 example

Take Llama 3 as a case study. Llama 3 has three stages of pre-training. In the final stage it uses data annealing: it reduces the learning rate to zero, and the final stage uses high-quality data that is generally upsampled.

What is upsampled? High-quality data is data that someone has pre-processed very rigorously and checked for quality, say maths and code data. There is very little of it, so we upsample it in various ways. We can generate synthetic examples of such data. So in the final stage Llama 3 uses annealing: the share of high-quality data is larger than the other shares, and the learning rate is lowered gradually to zero.

<Infographic
  src="/img/bits-llm/pre-training-data-annealing.svg"
  alt="Three stages of the Llama 3 recipe: initial pre-training, long context, annealing. Below, a learning-rate line that rises, decays slowly and then falls straight to zero, two bars showing the mix moving towards maths and code, and the reported gains for the 8B and 405B models"
  caption="Read the top row left to right, then the straight line to zero under stage 3. The bar lengths are schematic, not measured"
/>

:::note Correction
The three stages of the Llama 3 recipe are initial pre-training, long-context pre-training and annealing (Llama 3 paper, section 3.4). The paper describes the annealing stage as a linear drop of the learning rate to 0 on the final stretch of training, with the data mix upsampling very high-quality sources, and with checkpoints averaged to give the final model. It does not publish the exact annealing mix. The bars on the board are therefore a picture of the idea, not Llama 3's numbers.
:::

How does the learning rate relate to this? Remember that we are still talking about training: this is the third, final stage of pre-training. What happens when we have a lower learning rate? Every optimisation algorithm based on gradient descent has a learning rate. A small learning rate means small updates to the weights.

So when we reduce the learning rate gradually to zero, the updates become smaller. The final stage has very little data, but it is high-quality data. We do not want the model to memorise that data and forget everything it learned in the previous stages. So we reduce the learning rate gradually to zero (or make it minimal) during this stage. Hence the name: data annealing.

Llama 3 8B, a small model, improved on maths data sets in its evaluation. Llama 3 405B, a very large model, showed little effect. More detail is in the Llama 3 research paper.

:::note Correction
The paper gives the numbers: annealing improved the pre-trained 8B model on the GSM8K and MATH validation sets by 24.0% and 6.4%, while the improvement for the 405B model was negligible. The authors read this as the flagship model having strong in-context learning and reasoning, so it does not need in-domain samples to do well (Llama 3 paper, section 3.1.3). The paper also excludes the training sets of the common benchmarks from the annealing data.
:::

## A reader would ask: how is the proportion decided?

That is what the data curriculum is. You are the designer. You decide which capability you want in your model. Suppose you want coding capability: you will include more coding data. There is no rule of thumb for this. Your objective, your data proportions and the availability of data are what drive the decision.

## What annealing is for

Annealing means lowering the learning rate while training goes on. This is the final stage of training, where the data curriculum has changed: the proportion of maths and code data, which is high quality, has gone up. But the size of that data is very small compared with the original data source.

Suppose we continue training on a very small data set. The weights should not change very much. We want a stable final stage of training. So the learning rate is reduced, while the high-quality data is used. That is the intent of annealing.

## A reader would ask: where does the user's prompt come in?

It does not, here. Data mixture and data curriculum are decided before training starts. A user prompt arrives when you use the model. At this point training has not even started: you are designing it, you have decided to train the model, and you must first think about which data to take, what the mixture will be and what the curriculum will be. That belongs to pre-training.

## A reader would ask: is a smaller learning rate there to avoid destroying what was learned?

Yes. A smaller learning rate avoids destroying previously learned knowledge. That is a classical idea in training. Learning-rate schedules also exist: you can start with a low learning rate, increase it, then decrease it. The [domain adaptation](/docs/bits/llm-for-gen-ai/session-2/domain-adaptation) chapter returns to schedules.

## Before the data: how big is the model?

Now the question is: you want to build a language model. You must decide on its architecture, that is, how many parameters it should have, and on the size of its training data. These are the two design questions. The data mixture and the data curriculum come later. First you decide whether to build a 7 billion, 8 billion, 80 billion or 400 billion parameter model. There is a general rule for that, and it is the subject of the [scaling laws](/docs/bits/llm-for-gen-ai/session-2/scaling-laws) chapter.

## More from the course material

Everything below was in the course slides or the earlier chapter and was not part of the spoken walk-through above.

### Open corpora in the course table

| Corpus | Size | Note |
| --- | --- | --- |
| FineWeb | 15T tokens | Web text, usable for pre-training |
| RedPajama-V2 | 30T tokens | Web text |
| Dolma | 3T tokens | Used for OLMo |
| The Stack v2 | | Code |

These sizes come from the course slides and were not re-checked against the corpus pages.

### Why de-duplicate: three reasons

- Repeated text is memorised.
- It wastes compute on the same tokens, so no new learning happens.
- It prevents test-set contamination. If benchmark text is in the training data, benchmark scores are inflated.

The first two are the reasons above. The third is covered by the contamination check in the MinHash code block and by Q4 in the practice questions.

### A reader would ask: should an LLM find the personal information?

Usually not. The best tool is a heuristic, or a classic machine-learning classifier where there is ambiguity (is "9845012345" a phone number or a statistic?). An LLM judge is expensive. Llama used one for data quality because it was pre-training at enormous scale. Before you reach for a model, ask whether you really need one, and weigh the cost, the testing effort and the effort to get its prompt right. In the pipeline, "Alice" becomes "[Somebody]" and "abc@x.com" becomes "[EMAIL]". In "Alice is writing a paper. \#\$^&", the "\#\$^&" is removed by the filter.

### The cost of packing

Packing has a cost of its own. Inside a packed window, tokens of document 3 can attend to documents 1 and 2 unless the attention mask is reset at each end-of-document token. And document 3 is cut across two windows, so its last 102 tokens lose the context of its first 648.

### Garbage in, garbage out

This is data-centric AI. Much of the effort in pre-training goes into data quality, and most labs do not publish how they do it.

### Long context is also a curriculum

The context length can be raised in stages. The Llama 3 paper reports six stages for the 405B model, from an 8K window up to 128K, using about 800B training tokens (section 3.4.2).

:::note Added for this site
How Llama 3 itself prepares its web data, from the paper (section 3.1.1, version 3 of 23 November 2024): it removes domains that are likely to hold personal information or unsafe content, then de-duplicates in three rounds. URL-level keeps the newest version of each page. Document-level runs global MinHash across the dataset. Line-level removes lines that appear more than 6 times in each bucket of 30M documents. Heuristic filters and model-based quality classifiers follow. The final mix is roughly 50% general knowledge, 25% maths and reasoning, 17% code and 8% multilingual tokens.
:::

## Code you can run

All blocks run on CPU in a few seconds with Python 3.12, torch 2.15.0 and numpy 2.5.4. Each block is self-contained and seeded. They follow the order of the pipeline: packing, then near-duplicates, then annealing.

### Pack documents into context windows

This block reproduces the packing example (1,000-token windows; documents of 100, 250 and 750 tokens) and then repeats it for 2,000 documents of random length.

```python
import numpy as np

EOS, PAD = 0, -1
SEQ_LEN = 1000
rng = np.random.default_rng(0)
docs = [rng.integers(1, 50000, size=k) for k in (100, 250, 750)]


def one_doc_per_row(docs, seq_len):
    rows = []
    for doc in docs:
        row = np.full(seq_len, PAD)
        row[: len(doc)] = doc[:seq_len]
        rows.append(row)
    return np.stack(rows)


def pack(docs, seq_len):
    stream = np.concatenate([np.append(doc, EOS) for doc in docs])
    n_rows = -(-len(stream) // seq_len)
    padded = np.full(n_rows * seq_len, PAD)
    padded[: len(stream)] = stream
    return padded.reshape(n_rows, seq_len)


def report(name, rows):
    pad = int((rows == PAD).sum())
    print(f"{name:16} rows {rows.shape[0]}  slots {rows.size}  padding {pad}  "
          f"wasted {pad / rows.size:.1%}")
    return rows


plain = report("one doc per row", one_doc_per_row(docs, SEQ_LEN))
print("  padding in each row:", [int((r == PAD).sum()) for r in plain])
packed = report("packed with EOS", pack(docs, SEQ_LEN))
print("  EOS positions in row 0:", np.where(packed[0] == EOS)[0].tolist())
print("  row 1 starts with doc 3 tokens:", bool(np.array_equal(packed[1][:102], docs[2][-102:])))

lengths = rng.integers(50, 800, size=2000)
many = [rng.integers(1, 50000, size=k) for k in lengths]
report("2000 docs, plain", one_doc_per_row(many, SEQ_LEN))
report("2000 docs, packed", pack(many, SEQ_LEN))
```

```text
one doc per row  rows 3  slots 3000  padding 1900  wasted 63.3%
  padding in each row: [900, 750, 250]
packed with EOS  rows 2  slots 2000  padding 897  wasted 44.9%
  EOS positions in row 0: [100, 351]
  row 1 starts with doc 3 tokens: True
2000 docs, plain rows 2000  slots 2000000  padding 1137289  wasted 56.9%
2000 docs, packed rows 865  slots 865000  padding 289  wasted 0.0%
```

**Reading the output.** The first row wastes 900 slots, the number from the worked example, and the three rows waste 1,900 in all. Packing needs two rows and wastes 897, all at the end of row 1. The end-of-document tokens sit at positions 100 and 351, right after documents 1 and 2. With only three documents packing still wastes 44.9%, because the stream barely spills into a second row. With 2,000 documents it wastes 289 of 865,000 slots, under 0.1%, against 56.9% without packing.

**Line by line.**

- `-(-len(stream) // seq_len)` is ceiling division: the number of rows needed to hold the whole stream.
- `np.append(doc, EOS)` adds the end-of-document token, so the model can learn where one document stops and the next begins.

### Find near-duplicates with MinHash

Last, we compare documents by their sets of 3-word shingles (overlapping word triples), estimate the overlap with a 128-number MinHash signature, and check a benchmark question for 8-gram overlap with the training documents.

```python
import zlib
import numpy as np

docs = {
    "news_a": "the central bank raised interest rates by half a percent on tuesday to slow rising prices across the country",
    "news_b": "the central bank raised interest rates by half a percent on tuesday to slow rising prices across the nation",
    "news_c": "on tuesday the central bank lifted borrowing costs by fifty basis points in a bid to cool inflation nationwide",
    "recipe": "whisk two eggs with a cup of milk then fold in the flour and rest the batter for ten minutes before frying",
}
benchmark = "question: the central bank raised interest rates by half a percent on tuesday. why?"


def shingles(text, k=3):
    w = text.lower().replace(".", " ").replace("?", " ").replace(":", " ").split()
    return {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}


def jaccard(a, b):
    return len(a & b) / len(a | b)


P = (1 << 61) - 1
rng = np.random.default_rng(0)
A = rng.integers(1, P, size=128, dtype=np.uint64).astype(object)
B = rng.integers(0, P, size=128, dtype=np.uint64).astype(object)


def minhash(sh):
    h = np.array([zlib.crc32(s.encode()) for s in sh], dtype=object)
    return np.array([min((a * h + b) % P) for a, b in zip(A, B)], dtype=object)


sh = {k: shingles(v) for k, v in docs.items()}
sig = {k: minhash(v) for k, v in sh.items()}
names = list(docs)
print(f"{'pair':18} exact  minhash  flag(>=0.5)")
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        x, y = names[i], names[j]
        exact = jaccard(sh[x], sh[y])
        est = float(np.mean(sig[x] == sig[y]))
        print(f"{x + '/' + y:18} {exact:.3f}  {est:.3f}    {'DUPLICATE' if est >= 0.5 else '-'}")

bench = shingles(benchmark, k=8)
for k, v in docs.items():
    hits = bench & shingles(v, k=8)
    print(f"benchmark 8-gram overlap with {k}: {len(hits)}")
```

```text
pair               exact  minhash  flag(>=0.5)
news_a/news_b      0.889  0.930    DUPLICATE
news_a/news_c      0.030  0.062    -
news_a/recipe      0.000  0.000    -
news_b/news_c      0.030  0.062    -
news_b/recipe      0.000  0.000    -
news_c/recipe      0.000  0.000    -
benchmark 8-gram overlap with news_a: 5
benchmark 8-gram overlap with news_b: 5
benchmark 8-gram overlap with news_c: 0
benchmark 8-gram overlap with recipe: 0
```

**Reading the output.** "exact" is the Jaccard similarity: shared shingles divided by all distinct shingles. `news_a` and `news_b` differ only in their last word, so 16 of their 18 distinct shingles are shared, and $16 / 18 = 0.889$. MinHash estimates 0.930 from 128 numbers per document; the estimate is noisy but clearly above the 0.5 threshold, so the pair is flagged. `news_c` reports the same event in other words and scores 0.030: shingle methods catch copies, not paraphrases. The benchmark question shares five 8-word runs with each of the two copies, which is exactly what a contamination check looks for.

**Line by line.**

- `min((a * h + b) % P)` applies one random hash function to every shingle and keeps the smallest value. Two documents get the same minimum with probability equal to their Jaccard similarity, so the share of matching slots estimates it.
- `dtype=object` keeps the arithmetic in Python integers, so `a * h` does not overflow 64 bits before the modulo.

### Anneal the learning rate on a small, high-quality set

Last, we copy the Llama 3 idea at toy scale. A small network learns a "general" data source in stage 1. Then a final stage mixes in a tiny "special" source (the maths-and-code stand-in) with 50% of every batch, once with a constant learning rate and once with a rate that falls linearly to zero. We then score both models on held-out general and held-out special text.

```python
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

V = 24
g = torch.Generator().manual_seed(0)


def make_chain(seed, peak):
    gen = torch.Generator().manual_seed(seed)
    logits = torch.randn(V, V, generator=gen) * peak
    return torch.softmax(logits, dim=-1)


def sample(chain, n, gen):
    out = [int(torch.randint(0, V, (1,), generator=gen))]
    for _ in range(n):
        out.append(int(torch.multinomial(chain[out[-1]], 1, generator=gen)))
    return torch.tensor(out)


def pairs(seq):
    return seq[:-1], seq[1:]


general = make_chain(1, 2.0)
special = make_chain(2, 2.0)
X_gen, Y_gen = pairs(sample(general, 20000, g))
X_gen_test, Y_gen_test = pairs(sample(general, 5000, g))
X_sp, Y_sp = pairs(sample(special, 150, g))
X_sp_test, Y_sp_test = pairs(sample(special, 5000, g))


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, 16)
        self.mlp = nn.Sequential(nn.Linear(16, 64), nn.Tanh(), nn.Linear(64, V))

    def forward(self, x):
        return self.mlp(self.emb(x))


def loss_on(model, X, Y):
    with torch.no_grad():
        return F.cross_entropy(model(X), Y).item()


def train(model, steps, lr_at, share_special, seed):
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr_at(0))
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        n_sp = int(round(64 * share_special))
        i_sp = torch.randint(0, len(X_sp), (n_sp,), generator=gen)
        i_gen = torch.randint(0, len(X_gen), (64 - n_sp,), generator=gen)
        X = torch.cat([X_sp[i_sp], X_gen[i_gen]])
        Y = torch.cat([Y_sp[i_sp], Y_gen[i_gen]])
        loss = F.cross_entropy(model(X), Y)
        opt.zero_grad()
        loss.backward()
        opt.step()


torch.manual_seed(0)
base = TinyLM()
train(base, 1500, lambda s: 0.3, 0.0, 10)
entropy = lambda chain: float(-(chain * chain.log()).sum(1).mean())
print(f"entropy floor: general {entropy(general):.3f}  special {entropy(special):.3f}")
print(f"after stage 1: general test {loss_on(base, X_gen_test, Y_gen_test):.3f}  special test {loss_on(base, X_sp_test, Y_sp_test):.3f}")

STEPS = 400
peak = 0.3
schedules = {
    "constant lr 0.3": lambda s: peak,
    "linear to 0": lambda s: peak * (1 - s / STEPS),
}
for name, sched in schedules.items():
    model = copy.deepcopy(base)
    train(model, STEPS, sched, 0.5, 11)
    print(f"{name:16} general test {loss_on(model, X_gen_test, Y_gen_test):.3f}  "
          f"special train {loss_on(model, X_sp, Y_sp):.3f}  special test {loss_on(model, X_sp_test, Y_sp_test):.3f}")
```

```text
entropy floor: general 2.009  special 1.893
after stage 1: general test 2.088  special test 4.644
constant lr 0.3  general test 2.506  special train 1.758  special test 3.115
linear to 0      general test 2.477  special train 1.770  special test 3.034
```

**Reading the output.** The entropy floor is the best loss any model can reach on each source. After stage 1 the model is near that floor on the general source (2.088 against 2.009) and poor on the special one (4.644), which it has never seen. The final stage then teaches it the special source: both runs cut the special test loss from 4.644 to about 3.1. Both also forget some of the general source (2.088 rises to 2.506 and 2.477). The annealed run is better on both held-out scores, 2.477 against 2.506 and 3.034 against 3.115, so lowering the rate to zero helped.

The gain is small, and the special train loss (1.76 and 1.77) is below its entropy floor of 1.893. That means both runs partly memorised the 150 special pairs. So annealing softens the damage here. It does not remove it. This toy has one seed and one setting; the same direction held in a short sweep of other peak rates and mix shares (every run in the sweep, 0.3 and 0.6 peak, 50% and 80% special), but the size of the gap changed. Treat it as an illustration of the mechanism, not as a measurement of Llama 3.

**Line by line.**

- `train(base, 1500, lambda s: 0.3, 0.0, 10)` is stage 1: a constant rate and no special data at all.
- `lr_at(step)` is the whole schedule. `peak * (1 - s / STEPS)` is the straight line to zero used in the hand example, with `peak = 0.3`.
- `copy.deepcopy(base)` starts both final-stage runs from the same stage-1 weights, so only the schedule differs.
- `share_special` of 0.5 means half of every batch is the small special set. That is the upsampling: 150 pairs are repeated many times against 20,000 general pairs.


## Try it in the lab

Move the context window and the document lengths and watch the grey padding, because packing only ever leaves padding at the end of the stream, while one document per row pads every short document.

<BitsPackingLab />

**What each control does.**

- **context window** sets the sequence length of each row, from 256 to 2,048 tokens in steps of 8.
- **document 1 to document 4** set each document's length, from 0 to 1,500 tokens in steps of 10; 0 removes the document.

**Try it yourself.**

1. Leave the defaults: a 1,000-token window and documents of 100, 250 and 750. One document per row pads 900, 750 and 250 slots, 1,900 in all (63.3%). Packed, the stream of 1,103 tokens needs two rows and pads 897 (44.9%), the numbers the packing block printed.
2. Set the window to 2,048 and the documents to 300, 700, 1,000 and 1,500, the setting of practice question 3. Padding falls from 4,692 (57.3%) to 592 (14.5%). With more and longer documents, the one partly filled row at the end is a smaller share of the whole.
3. Go back to the default documents and set the window to 512. Unpacked padding drops to 674, but 238 tokens of document 3 no longer fit and are cut off. Packed keeps every token in three rows with 433 padding (28.2%), and document 3 now spans all three rows, so more of it loses its earlier context.

## Common mistakes

- **Padding each document to the window.** One document per row is the obvious way to batch. It wasted 56.9% of 2 million slots in the run above. Pack with end-of-document tokens instead, and reset attention at those tokens if documents must not see each other.
- **Trusting exact-match de-duplication.** Exact hashes are cheap and feel safe. They miss the copy that changed one word. Use n-gram or MinHash overlap, and remember that even those miss paraphrases (0.030 in the run above).
- **Treating more data as always better.** A bigger pile feels like a better model. Repeated text is memorised and costs compute for no new learning, so remove copies before you count tokens.
- **Annealing with the learning rate left high.** The final data is small and good, so it feels right to learn from it fast. A high rate lets the model overfit it and overwrite earlier knowledge. Lower the rate to zero, and check general held-out loss as well as the special one.
- **Choosing the mixture by feel and never testing it.** There is no rule of thumb, which makes any mix feel as good as another. Decide by your objective and the data you have, then compare mixes on held-out text for each skill you care about.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name the four stages of the pre-training data pipeline after the raw corpus, and give one thing each removes or does.</summary>

Filtering removes wrong-language text, spam and low-quality documents. De-duplication keeps one copy of repeated text. Removing personal information masks emails, names, phone numbers and IDs. Tokenising and packing turns text into tokens and fills each context window with documents joined by end-of-document tokens.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why does the model memorise text that appears on many sites, and why is that bad twice over?</summary>

It sees the same tokens again and again, so it learns that exact text. It is bad because the model may repeat it back, and because the compute spent on a repeat teaches nothing new.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> The context window is 2,048 tokens. You have four documents of 300, 700, 1,000 and 1,500 tokens. How much padding do you get with one document per row, and with packing (one end-of-document token after each document)?</summary>

One per row: four rows of 2,048 slots, 8,192 in all, holding 3,500 tokens, so 4,692 padding slots. Packed: the stream is $3{,}500 + 4 = 3{,}504$ tokens, which needs two rows (4,096 slots), so 592 padding slots. The lab reproduces both numbers.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A team reports that their new model scores far better on a public benchmark than on their own private test set of similar questions. What do you suspect, and how would you check?</summary>

Test-set contamination: benchmark questions or answers leaked into the training data, so the model memorised them. Check by computing long n-gram overlap (for example 8-grams or 13-grams) between every benchmark item and the training corpus, as the MinHash block does for one question, and re-score after removing the overlapping items.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> You want a model that is better at coding. What do you change, and in which part of the process?</summary>

You change the data mixture: include more coding data, in the proportions your objective and your available data allow. This is decided before training starts, as part of the curriculum. A user prompt plays no part, because prompts arrive only when the model is used.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Annealing lowers the learning rate to zero while upsampling maths and code. Why did it help Llama 3 8B noticeably but barely change the 405B model, and what would go wrong if the learning rate stayed high?</summary>

The paper reports gains of 24.0% on GSM8K and 6.4% on MATH for the 8B model and a negligible gain for the 405B model. The authors suggest the larger model already reasons well in context and does not need in-domain samples. With a high learning rate, the small high-quality set would cause large weight updates: the model would memorise it and overwrite earlier knowledge, which the low rate is there to prevent. The toy experiment shows the direction (general loss 2.506 constant against 2.477 annealed) but a small gap.

</details>

## Go deeper

- *The Llama 3 Herd of Models* (Meta, arXiv 2407.21783, version 3 of 23 November 2024), sections 3.1 (data), 3.1.3 (annealing data) and 3.4 (training recipe). Opened on 8 November 2026.
- Dan Jurafsky and James H. Martin, *Speech and Language Processing* (3rd edition draft, January 2026), chapters 7 and 8. Listed in the course material; not re-opened.
- Sebastian Raschka, *Build a Large Language Model (From Scratch)*, chapters 2 and 5. Listed in the course material; not re-opened.
- AWS Machine Learning Blog, "An introduction to preparing your own dataset for LLM training". Listed in the course material; not re-opened.
- Hugging Face, "The Smol Training Playbook" (HuggingFaceTB space). Listed in the course material; not re-opened.

## Check yourself

- [ ] I can name the data-pipeline stages and give one example of what each removes.
- [ ] I can say why repeated text is harmful and how MinHash finds near-copies, and what it cannot catch.
- [ ] I can compute the padding saved by packing for given document lengths and window size.
- [ ] I can tell data mixture from data curriculum.
- [ ] I can explain why annealing sets the learning rate to zero while the mix shifts to high-quality data.
- [ ] I can state what Llama 3 reported for annealing on the 8B and the 405B models.

## Where to go next

- Next: [Scaling laws](/docs/bits/llm-for-gen-ai/session-2/scaling-laws), which decides how big the model should be and how many of these tokens it should read.
- Related: [Pre-training recipes, costs and what comes out](/docs/bits/llm-for-gen-ai/session-2/pre-training-recipes), which follows Llama 3 and Qwen3 through their staged pipelines.
- Earlier: [Pre-training objectives](/docs/bits/llm-for-gen-ai/session-2/pre-training-objectives), the next-token objective that all of this data feeds.
