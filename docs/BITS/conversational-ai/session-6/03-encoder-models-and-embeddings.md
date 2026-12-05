---
id: bits-conv-s6-encoders-embeddings
title: "Encoder models and embeddings"
sidebar_label: "3 · Encoders and embeddings"
sidebar_position: 3
slug: /bits/conversational-ai/session-6/encoders-embeddings
description: "How an encoder such as BERT turns a sentence into one vector: tokens, static and position embeddings, twelve layers, CLS, mean and max pooling, contrastive training, the 2026 embedding models and the similarity measures that compare them."
tags: [bits, conversational-ai, embeddings, bert, retrieval]
---

import Infographic from '@site/src/components/Infographic';
import BitsPoolingLab from '@site/src/components/viz/BitsPoolingLab';

**In one line.** An encoder reads the whole sentence at once, gives every token a vector that depends on its neighbours, and a pooling step squeezes those vectors into the single vector that search compares.

:::tip Before you start
- You know what an embedding is: [Embeddings](/docs/bits/llm-for-gen-ai/session-1/embeddings).
- You know what a token is: [Tokenisation and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows).
- You have met self-attention: [Transformer architecture](/docs/bits/conversational-ai/session-2/transformer-architecture).
- The background page for the session is [Before you start](/docs/bits/conversational-ai/session-6/before-you-start).

Reading time: about 45 minutes, plus 10 minutes to run the code.

After this chapter you can:
- follow one sentence through the BERT embedding pipeline, step by step;
- compute mean and max pooling by hand, and say when each is used;
- compare two vectors with cosine, dot product and L2, and say which to trust.
:::

:::note Source and status
- This chapter follows the class meeting of 5 December 2026 (rows on encoders, the BERT pipeline, pooling, contrastive learning, the 2026 models and similarity) and the Session 6 deck, pages 4 to 15.
- The recording has no quiz in this part.
- Deck content that the class passed over quickly (the GPT comparison, the layer-by-layer table, the advantages and challenges of contrastive training, the model table) is kept in its place and written from the deck.
- The running experiments, the worked InfoNCE numbers, the lab, the paper pointers and the practice questions are added for this site, and each is marked.
- Every code block was run. The real-model blocks used `bert-base-uncased` and `all-MiniLM-L6-v2`, both downloaded from the Hugging Face hub on 5 December 2026. Both model cards state the Apache-2.0 licence.
- The lab uses toy 4-number vectors. It is not BERT output.
:::

## In 30 seconds

- A help-desk bot must find the right page for "How do I reset my VPN token?".
- It cannot compare words letter by letter, because the page may say "regenerate your VPN passcode".
- So both texts become lists of numbers (vectors), and close vectors mean close meaning.
- An encoder model such as BERT makes those vectors.
- Think of it as a reader who looks at the whole sentence first, then writes one summary line of numbers.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Encoder | A transformer that reads the whole input at once | BERT |
| Token | A piece of text the model reads | `machine` is one token |
| Token ID | The number of a token in the vocabulary | `machine` is 3698 |
| Static embedding | A fixed vector per token, found by table lookup | The same row for `bank` every time |
| Contextual embedding | A vector that changes with the sentence | `bank` in "river bank" differs from "bank account" |
| `[CLS]` | A special first token whose output can summarise the sentence | Token ID 101 |
| Pooling | Squeezing many token vectors into one vector | Mean of 6 vectors |
| Contrastive learning | Training that pulls similar texts together and pushes others apart | VPN token question and VPN passcode steps |
| Cosine similarity | The angle between two vectors, from -1 to 1 | 1 means same direction |

## Why the search needs more than embeddings

*This part opens the retrieval half of the course. It follows on from the memory chapters.*

- Meaning embeddings are good, but one more tool is needed.
- Why a semantic embedding can lose an exact code such as `ERR 4521`, and why the fix is hybrid search (semantic embedding plus TF-IDF), is explained in the [end of chapter 2](/docs/bits/conversational-ai/session-6/context-engineering#the-next-problem-exact-codes). This chapter builds the embedding half.

The plan for the retrieval chapters:

1. Encoder models, the BERT embedding pipeline, how such models are trained, and the 2026 embedding models.
2. Finding neighbours fast, because the answer is buried in 10 million documents and comparing the query with every one is slow. The approximate nearest-neighbour algorithms (three kinds) are in [Vector search](/docs/bits/conversational-ai/session-6/vector-search).
3. Catching exact words: the word-based (sparse) half of hybrid search, using TF-IDF. See [Sparse retrieval and hybrid search](/docs/bits/conversational-ai/session-6/bm25-hybrid).
4. Putting it all together into a RAG (retrieval-augmented generation) system, which is the topic of the next session.

## Big picture

```mermaid
flowchart LR
  T["Text<br/>Machine learning is fascinating"] --> K["1. Tokens and IDs<br/>6 tokens"]
  K --> E["2. Token vectors<br/>6 x 768, static"]
  E --> P["3. Add position<br/>6 x 768"]
  P --> L["4. Twelve layers<br/>6 x 768, contextual"]
  L --> O["5. Pooling<br/>1 x 768"]
  O --> S["Sentence vector"]
```

## What is an encoder model

- The core capability of an encoder: it attends to the entire input at once.
- Because of that it can build a semantic representation, that is, a vector for the meaning of a word or a whole sentence.
- It can also classify, for example sentiment or intent.
- It is used for embeddings for similarity search.

<Infographic src="/img/bits-conv/s6-encoders-bert-vs-gpt.png" alt="Two panels. Left, BERT 2018, trained by masked language modelling on the sentence 'The [MASK] brown fox [MASK] over the lazy dog' to predict 'quick' and 'jumps', about 15 percent of tokens masked and predicted from both sides. Right, GPT 2018, trained autoregressively, each token predicted from the left context only." caption="Where to look: 1. Top box: the core capability, reading the whole input at once. 2. Left panel: BERT predicts masked words from both sides. 3. Right panel: GPT predicts the next token from the left only, so it can generate text. Figure from the course deck (Devlin et al., 2019; Radford et al., 2018)." />

### BERT and masked language modelling

- One such encoder is **BERT** (2018).
- It is trained by **masked language modelling** (MLM).
- Give the model a sentence with a few random words hidden, and ask it to predict them.
- Example: "The quick brown fox jumps over the lazy dog". The words `quick` and `jumps` are masked, and the model is trained to predict `quick` and `jumps`.
- That is how it learns the contextual representation of words.
- About 15% of the tokens are masked and predicted from both sides. The model is not built to generate left to right.
- BERT-style models are **encoder-only** models.

### GPT is the other design

- GPT is a decoder-only model.
- It is trained autoregressively: each token is predicted from the left context only, so it can generate text.
- This chapter does not follow the decoder route. It follows the encoders.

:::note Added for this site
**From the paper (GPT).** Read from the supplied PDF of Radford et al., "Improving Language Understanding by Generative Pre-Training".
- Section 3.1, equation (1): the language-modelling objective sums log P of each token given the k tokens before it.
- Section 4.1, "Model specifications": a 12-layer decoder-only transformer with masked self-attention, 768-dimensional states and 12 attention heads.
- Section 3.2: fine-tuning adds one linear layer on the last block's output. The only extra parameters are that layer and the delimiter-token embeddings.
- The paper does not contain BERT's 15% masking. That figure here comes from the deck, and the BERT paper was not opened.
:::

## Why encoders for embeddings

- Encoders have **bidirectional self-attention**.
- Every word sees the words on both sides.
- Take a word with two meanings (a **polysemy**), such as `bank`.
- In "river bank", `bank` sees `river` on its left and moves towards water and shore.
- In "bank account", `bank` sees `account` on its right and moves towards money and deposit.
- So the vector for `bank` is different in the two sentences. That is a **contextual embedding**.
- That is why encoders are very good for embeddings: they understand the meaning of a word from both sides.

<Infographic src="/img/bits-conv/s6-encoders-bank-context.png" alt="Table titled 'Context changes meaning'. Row 'river bank': bank sees river on the left and words to the right, and moves towards water and shore. Row 'bank account': bank sees account on the right and words to the left, and moves towards money and deposit." caption="Where to look: 1. Yellow box: the three sentences that define bidirectional, contextual and polysemy. 2. Table, last column: the same word ends up near different neighbours. Figure from the course deck (Devlin et al., 2019; Jurafsky and Martin)." />

## The BERT embedding pipeline

The pipeline takes a sentence in and gives one sentence embedding out. It has five steps.

1. Tokenise and add the special tokens.
2. Look up a static vector for each token.
3. Add the position.
4. Run twelve transformer layers.
5. Pool into one vector.

Example sentence: `machine learning is fascinating`.

### Step 1: tokens and IDs

- BERT adds two special tokens, `[CLS]` and `[SEP]`.
- They go in front and at the end, to mark the sentence.
- Why `[CLS]`? It stands for classification. The classic BERT models were very good classifiers, and that is why the token is kept.
- `[SEP]` is the separator. It marks the end of a segment, or separates a sentence pair.
- The words between the two special tokens are what get converted into embeddings.
- The model has a vocabulary, and every token gets one ID from it.
- In the example: `machine` is 3698, `learning` is 4083, `is` is 2003, `fascinating` is 17160, `[CLS]` is 101 and `[SEP]` is 102.
- That gives six tokens.
- The uncased BERT model also lower-cases the text first.

:::note Correction
- The vocabulary of this BERT model has 30,522 tokens, not 10,000 or 20,000 as a round number.
- One word per token is a simplification. Real BERT splits rare words into pieces, as the first code block shows.
:::

<Infographic src="/img/bits-conv/s6-encoders-tokenisation.png" alt="Step 1, tokenisation. Six boxes: [CLS] ID 101 special, machine 3698, learning 4083, is 2003, fascinating 17160, and [SEP] ID 102 special. Below, the token ID list and the explanation of why CLS and SEP are added." caption="Where to look: 1. The six boxes: two purple special tokens and four green words. 2. Token IDs line: 6 tokens in the bert-base-uncased vocabulary. 3. Grey box: what CLS and SEP are for. Figure from the course deck (Devlin et al., 2019)." />

### Step 2: static token embeddings

- Each token ID indexes a learned table of 30,522 rows and 768 columns.
- The row for a token is its embedding vector, of dimension 768.
- Likewise, every word in the vocabulary has one embedding vector.
- The lookup returns the vector for `[CLS]`, `machine`, `learning`, `is`, `fascinating` and `[SEP]`.
- These are **static** vectors: the same token always maps to the same row, with no context yet.
- Static vectors can be found with several methods from earlier NLP courses: Word2Vec (the continuous bag of words, CBOW, and skip-gram with negative sampling, SGNS) and GloVe.

:::note Correction
The methods are called CBOW (continuous bag of words), GloVe, Word2Vec and SGNS (skip-gram with negative sampling).
:::

<Infographic src="/img/bits-conv/s6-encoders-token-embeddings.png" alt="Step 2, token embeddings. A lookup table of size 30,522 by 768 on the left lists IDs 101, 3698, 4083, 2003, 17160 and 102. On the right six rows show the first three values of each 768-number vector, for example machine [0.23, -0.15, 0.89 ...]. A note says these are static vectors with values illustrative." caption="Where to look: 1. Left: the table and the IDs that index it. 2. Right: one row per token, 768 numbers each. 3. Orange note: static means no context yet, and the shown numbers are only illustrative. Figure from the course deck (Devlin et al., 2019)." />

### Step 3: position embeddings

- Order matters. "Dog bites man" and "man bites dog" use the same words with different subject and object.
- So the model must know the position.
- A learned position vector of 768 numbers is added, element by element, to each token embedding.
- The input embedding is the token embedding plus the position embedding.
- Then the sum goes through layer normalisation, and is ready for the transformer layers.
- With six tokens there are six input embeddings.

$$
\text{input}_i = \text{token}_i + \text{position}_i \;(+\;\text{segment}_i)
$$

In words: each token vector gets a small learned offset that says where it sits in the sentence. The segment term says which sentence of a pair the token belongs to.

<Infographic src="/img/bits-conv/s6-encoders-position-embeddings.png" alt="Step 3, positional embeddings added. Six rows, one per token from CLS at position 0 to SEP at position 5. Each row shows the token embedding plus a position embedding equals an input embedding, for example machine [0.23, -0.15] plus [0.02, 0.03] equals [0.25, -0.12]." caption="Where to look: 1. Formula box at the top: token plus position. 2. Each row: first two numbers of the three vectors, added element by element. 3. Green bar: the result is six input embeddings, after LayerNorm. Figure from the course deck (Devlin et al., 2019)." />

### Step 4: twelve transformer layers

- The six input embeddings go into 12 transformer layers.
- Every layer has multi-head attention.
- Each layer updates every token vector by attending to all the others.
- The understanding grows layer by layer. Probing studies find, roughly:
  - the first layer picks up lexical features (surface form);
  - the second layer, part of speech;
  - then phrase structure, entity types and semantic roles;
  - the last layer gives the ready, contextual meaning of the word.
- Inside each layer, in order: self-attention, layer normalisation, a feed-forward network, then add and layer normalisation again.
- The output is six contextual vectors of 768 numbers each.
- Every word now has a **contextual vector**. For example `fascinating` now encodes that it follows "machine learning".

$$
\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V,\qquad d_k = 64
$$

In words: each token scores every other token, turns the scores into weights that sum to 1, and takes that weighted mix of their values. Here the key size is 64.

- Input: static vectors, from Word2Vec-style tables plus position.
- Output: contextual vectors.
- Both have dimension 768, so the shape does not change: 6 x 768 in, 6 x 768 out.

<Infographic src="/img/bits-conv/s6-encoders-twelve-layers.png" alt="Step 4, twelve transformer layers. A staircase of bars L1 surface and lexical features, L2 part of speech, L4 phrase structure, L6 entity types, L9 semantic roles and coreference, L12 task-ready contextual meaning. On the right, the four parts inside each layer: self-attention, add and LayerNorm, feed-forward network, add and LayerNorm. Bottom: the output is six contextual 768-number vectors." caption="Where to look: 1. Left staircase: deeper layers hold richer meaning (approximate, from probing studies). 2. Right box: the four parts repeated inside every layer. 3. Bottom bar: six vectors in, six vectors out. Figure from the course deck (Vaswani et al., 2017; Tenney et al., 2019)." />

### Reader question: is this the transformer encoder?

*Question.* Is the pipeline just the encoder side of the transformer, from tokenisation onward?

- Yes.
- BERT is the encoder-only model of the transformer.

### Step 5: pooling

- Now every token has a contextual vector: six vectors for `[CLS] machine learning is fascinating [SEP]`.
- But a search needs one vector for the whole sentence.
- The last stage is the **pooling strategy**. There are three:
  - **CLS pooling**: take the output vector of `[CLS]`. This is the default for BERT used on classification tasks. It is also used by BGE.
  - **Mean pooling**: average all the token vectors, per dimension, ignoring padding. This is used for sentence embeddings (Sentence-BERT, E5). Best for similarity, search and RAG.
  - **Max pooling**: take the maximum value per dimension across all tokens. Best for salient features, and less common.
- The final output is one 768-number vector for "Machine learning is fascinating".

$$
v_{\text{cls}} = h_{[\text{CLS}]},\qquad
v_{\text{mean},j} = \frac{1}{n}\sum_{i=1}^{n} h_{ij},\qquad
v_{\text{max},j} = \max_{i} h_{ij}
$$

In words: CLS copies one vector, mean averages each column, and max keeps the biggest number in each column.

<Infographic src="/img/bits-conv/s6-encoders-pooling.png" alt="Step 5, pooling strategy. Three boxes. CLS pooling v equals h of CLS, default in BERT, also used by BGE, best for classification, sentiment and NLI. Mean pooling v equals one over n times the sum of h i, average of all token vectors per dimension ignoring padding, used by Sentence-BERT and E5, best for semantic similarity, search and RAG. Max pooling takes the maximum value per dimension, best for salient features, less common." caption="Where to look: 1. Left box: CLS pooling uses one token. 2. Middle box: mean pooling uses all tokens and is the one for search. 3. Right box: max pooling keeps the largest value per dimension. Figure from the course deck (Devlin et al., 2019; Reimers and Gurevych, 2019)." />

### Worked example: pooling by hand

The sentence is "today is Saturday". Each word has a contextual vector of four numbers (small numbers, for the example).

| Token | dim 1 | dim 2 | dim 3 | dim 4 |
| --- | --- | --- | --- | --- |
| today | 0.2 | 0.1 | 0.3 | 0.4 |
| is | 0.1 | 0.2 | 0.4 | 0.1 |
| Saturday | 0.3 | 0.3 | 0.1 | 0.2 |

Mean pooling:

1. Add each column: 0.2 + 0.1 + 0.3 = 0.6, then 0.6, then 0.8, then 0.7.
2. Divide each sum by 3, the number of tokens.
3. The sentence embedding is [0.2, 0.2, 0.267, 0.233].

Max pooling:

1. Take the largest value in each column.
2. The result is [0.3, 0.3, 0.4, 0.4].

In words: the mean is the average of all token vectors per dimension, and max is the biggest value per dimension. Sentence embeddings generally use the average of all tokens, the mean pooling.

:::note Correction
- The sums 0.6, 0.6, 0.8 and 0.7 divide to 0.2, 0.2, 0.267 and 0.233. The last number was spoken as 0.21 but it is 0.233.
- The vector for `is` in the table is the one that matches the sums and the maxima.
:::

So the whole flow is:

1. A static embedding goes in.
2. It passes through the encoder, with bidirectional attention and all the transformer layers.
3. A contextual embedding comes out for each token.
4. Mean pooling on those token vectors gives the final sentence embedding.

## Contrastive learning

- How are sentence-embedding models trained? One common method is **contrastive learning**.
- The core objective: place similar items close together in embedding space and push dissimilar items apart.
- The model learns from (anchor, positive, negatives) examples.
- The **anchor** is the reference text.
- A **positive pair** should be close: "How do I reset my VPN token?" and "Steps to regenerate your VPN passcode".
- A **negative pair** should be far: "How do I reset my VPN token?" and "Cafeteria menu for Friday".
- From such pairs the data set is generated, and the model is trained with a loss function.
- The loss in the deck is InfoNCE.

$$
\mathcal{L} = -\log\frac{\exp\big(\text{sim}(a,p)/\tau\big)}{\exp\big(\text{sim}(a,p)/\tau\big)+\sum_{n}\exp\big(\text{sim}(a,n)/\tau\big)}
$$

Here $a$ is the anchor, $p$ the positive, $n$ a negative and $\tau$ the temperature.

In words: it is the chance that the anchor picks its positive out of all candidates, turned into a loss. When the positive is far ahead the loss is near 0.

- Advantages (from the deck):
  - paraphrases and synonyms land close together;
  - it scales well with large paired datasets;
  - in-batch negatives make training efficient;
  - weak labels suffice, such as question and answer pairs, or title and body pairs.
- Challenges:
  - it needs careful negative sampling;
  - hard-negative mining is tricky;
  - it is sensitive to batch size;
  - it is compute-heavy, because of the many comparisons.
- Models trained this way: SBERT, DPR, SimCSE, E5, GTE, BGE and Qwen3-Embedding.
- Contrastive learning is only one method. Other training algorithms exist for embedding models, for example RetroMAE.

:::note Correction
The method is spelled RetroMAE. It is named here only, and its paper was not opened.
:::

<Infographic src="/img/bits-conv/s6-encoders-contrastive.png" alt="Contrastive learning for embeddings. Core objective: place similar items close together and push dissimilar items apart. Positive pair, should be close: How do I reset my VPN token and Steps to regenerate your VPN passcode. Negative pair, should be far: the same question and Cafeteria menu for Friday. The InfoNCE loss formula. Two boxes list advantages and challenges. Models: SBERT, DPR, SimCSE, E5, GTE, BGE, Qwen3-Embedding." caption="Where to look: 1. Blue box: the positive and negative pair. 2. Yellow box: the InfoNCE loss. 3. Green and red boxes: what it does well and where it is hard. Figure from the course deck (van den Oord et al., 2018; Karpukhin et al., 2020)." />

:::note Added for this site
**Worked InfoNCE numbers.** Let the positive score 0.8, the two negatives 0.1 and 0.0, and the temperature $\tau = 1$.
1. The three exponentials are $e^{0.8} = 2.2255$, $e^{0.1} = 1.1052$ and $e^{0} = 1$.
2. Their sum is 4.3307, so the positive gets $2.2255 / 4.3307 = 0.5139$.
3. The loss is $-\log 0.5139 = 0.6657$.
With $\tau = 0.1$ the positive gets 0.9988 and the loss falls to 0.0012. A small temperature sharpens the gap. The code later in the chapter prints these numbers.
:::

:::note Added for this site
**From the paper (DPR).** Read from the supplied PDF of Karpukhin et al. (2020), "Dense Passage Retrieval for Open-Domain Question Answering".
- Section 3.1, "Encoders": two independent BERT networks (base, uncased), one for questions and one for passages. The output at the `[CLS]` token is the embedding, so d = 768 (page 3).
- Section 3.1, equation (1): similarity is the dot product of the two vectors. The paper notes cosine equals inner product for unit vectors.
- Section 3.2, equation (2): the loss is the negative log likelihood of the positive passage. It is the InfoNCE form with no temperature.
- Section 3.2, "In-batch negatives": with B questions in a batch, $S = QP^{\top}$ is a B by B score matrix. This reuses the computation, so the batch trains on B squared question and passage pairs, and each question has B minus 1 negatives (pages 3 and 4).
- Section 5, results: batch size 128 with one extra BM25 negative per question (page 5).
- Table 2 (page 5), top-20 accuracy on Natural Questions: BM25 59.1, DPR (single) 78.4. On SQuAD BM25 is higher: 68.8 against 63.2.
- Introduction (page 2): top-5 accuracy 65.2% for DPR against 42.9% for BM25. Figure 1 (page 5): 1,000 training examples are already enough to beat BM25.
:::

## The 2026 landscape of embedding models

Open-weight and API models, specifications as of November 2026 (from the deck):

| Model | Dimensions | Context | Notes | Provider |
| --- | --- | --- | --- | --- |
| Qwen3-Embedding (0.6B to 8B) | 1,024 to 4,096 | 32K | Open (Apache-2.0); strong multilingual MTEB | Alibaba |
| BGE-M3 | 1,024 | 8,192 | Open; dense, sparse and multi-vector | BAAI |
| jina-embeddings-v5-text-small | 1,024 | 32K | Open weights (CC BY-NC); compact | Jina AI |
| bge-large-en-v1.5 | 1,024 | 512 | Open; strong English baseline | BAAI |
| text-embedding-3-large | 3,072 | 8,191 | API; \$0.13 per 1M tokens | OpenAI |
| gemini-embedding-2 | 3,072 | 8,192 | API; text, image, audio, video, PDF (GA Apr 2026) | Google |
| embed-v4.0 | 1,536 | 128K | API; text and image inputs | Cohere |
| voyage-4 | 1,024 (256 to 2,048) | 32K | API; \$0.06 per 1M tokens | Voyage AI |

Selection guidance:

- Start with an open model for private data. The deck names BGE-M3 and Qwen3-Embedding-0.6B.
- Move to an API when the quality justifies the cost.
- Validate on your own data, not only on the MTEB benchmark (Muennighoff et al., 2023).

:::warning Not confirmed
The table is copied from the deck. The model cards and prices were not opened for this chapter, so check them before you choose a model.
:::

## Similarity: cosine, L2 and dot product

Once text is a vector, two vectors must be compared. Three measures are used: cosine similarity, Euclidean (L2) distance and the dot product.

**Cosine similarity**

$$
\cos(\theta) = \frac{A\cdot B}{\lVert A\rVert\,\lVert B\rVert}
$$

In words: the dot product, divided by both lengths, so only the angle matters.

- It measures the angle between the vectors.
- The range is -1 to +1.
- A high value means high similarity, and 1 means the same direction.
- It is not sensitive to magnitude.
- It is best for text and high-dimensional embeddings (topical match).

**Euclidean (L2) distance**

$$
d(A,B) = \sqrt{\sum_i (A_i - B_i)^2}
$$

In words: the straight-line distance between the two points.

- The range is 0 to infinity.
- A high value means low similarity. This is the reverse of cosine.
- It is highly sensitive to magnitude.
- It suits magnitude-aware data. On unit vectors it ranks the same way as cosine.

**Dot product**

- The range is minus infinity to plus infinity, so it is hard to scale.
- That is why cosine similarity is preferred. Dot product is also used sometimes.

**How are the dot product and cosine related?**

- When the vectors are normalised (scaled to length 1), the dot product becomes the cosine similarity.
- Normalising turns a dot product into a cosine, and that is the whole difference.

### Worked example

1. Take the query $(2, 4)$ and a stored vector $(1, 3)$.
2. The dot product is $2 \times 1 + 4 \times 3 = 14$.
3. The lengths are $\sqrt{2^2 + 4^2} = \sqrt{20}$ and $\sqrt{1^2 + 3^2} = \sqrt{10}$.
4. The cosine is $14 / \sqrt{200} = 0.9899$.

In words: the two vectors point almost the same way. The same arithmetic with 768 numbers each is what the later chapters repeat millions of times.

<Infographic src="/img/bits-conv/s6-encoders-cosine-l2.png" alt="Vector similarity. Left, cosine similarity with the formula cos theta equals A dot B over norm A times norm B and a sketch of the angle between two vectors a and b, range minus 1 to 1. Right, Euclidean distance with the formula and a sketch of the distance between the tips of a and b, range 0 to infinity. A table compares them: measures, sensitivity to magnitude, range, meaning of a high value, and best use." caption="Where to look: 1. Left sketch: cosine is the angle. 2. Right sketch: L2 is the gap between the tips. 3. Table: only L2 cares about length, and a high L2 means low similarity. Figure from the course deck (Jurafsky and Martin, vector semantics)." />

## Code you can run

:::note Added for this site
All code below was added for this site and run on 5 December 2026. Setup: Python 3.12.4, `torch` 2.15.0 (CPU), `transformers` 5.26.0, `numpy` 2.5.5, in a fresh virtual environment. The first run downloads `bert-base-uncased` (Apache-2.0) and `all-MiniLM-L6-v2` (Apache-2.0) from the Hugging Face hub. After that the blocks run offline.
:::

The blocks follow the pipeline. Each adds one stage and prints what it did.

### Stage 1: tokens and IDs

We start with the smallest piece: turn the sentence into token IDs and check them against the six numbers above.

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
sentence = "Machine learning is fascinating"
encoded = tokenizer(sentence)

ids = encoded["input_ids"]
tokens = tokenizer.convert_ids_to_tokens(ids)

print("vocabulary size:", len(tokenizer.get_vocab()))
for token, token_id in zip(tokens, ids):
    print(f"{token:>12}  {token_id}")
print("number of tokens:", len(ids))

rare = tokenizer.tokenize("Unbelievably fascinating")
print("pieces for 'Unbelievably fascinating':", rare)
```

```text
vocabulary size: 30522
       [CLS]  101
     machine  3698
    learning  4083
          is  2003
 fascinating  17160
       [SEP]  102
number of tokens: 6
pieces for 'Unbelievably fascinating': ['un', '##bel', '##ie', '##va', '##bly', 'fascinating']
```

**Reading the output.**
- The six IDs are the ones above, and the vocabulary size is 30,522.
- `[CLS]` is 101 and `[SEP]` is 102, as listed.
- The rare word `Unbelievably` splits into five word pieces. A `##` marks a piece that continues the previous one.
- So "one word, one token" holds for common words only.

**Line by line.**
- `tokenizer(sentence)["input_ids"]` adds `[CLS]` and `[SEP]` for us and lower-cases the text.
- `convert_ids_to_tokens` maps each ID back to its text so we can read it.

### Stage 2: the static lookup table

Next we look up one vector per ID in the 30,522 by 768 table.

```python
import torch
from transformers import AutoModel, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModel.from_pretrained("bert-base-uncased")
table = model.embeddings.word_embeddings.weight

ids = tokenizer("Machine learning is fascinating")["input_ids"]
tokens = tokenizer.convert_ids_to_tokens(ids)
vectors = table[torch.tensor(ids)]

print("table shape:", tuple(table.shape))
print("looked-up shape:", tuple(vectors.shape))
for token, vector in zip(tokens, vectors):
    first = ", ".join(f"{v:.3f}" for v in vector[:3].tolist())
    print(f"{token:>12}  [{first}, ...]")

again = table[torch.tensor(tokenizer.convert_tokens_to_ids("learning"))]
print("same row every time:", torch.equal(again, vectors[2]))
```

```text
table shape: (30522, 768)
looked-up shape: (6, 768)
       [CLS]  [0.014, -0.026, -0.024, ...]
     machine  [0.022, 0.013, -0.048, ...]
    learning  [-0.099, -0.039, -0.011, ...]
          is  [-0.036, -0.025, -0.026, ...]
 fascinating  [0.026, -0.009, -0.005, ...]
       [SEP]  [-0.015, -0.010, 0.006, ...]
same row every time: True
```

**Reading the output.**
- The table has 30,522 rows and 768 columns, and six lookups give a 6 by 768 result.
- The first three numbers of each row are small. The numbers on the deck figure are illustrative, these are the real ones.
- The last line is `True`: asking for `learning` again returns the identical row. That is what static means.

**Line by line.**
- `table[torch.tensor(ids)]` is the whole lookup. An embedding is indexing a table by row.

### Stage 3: add position and normalise

We add the position vector, and check that our sum matches what the model itself computes.

```python
import torch
from transformers import AutoModel, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModel.from_pretrained("bert-base-uncased").eval()
emb = model.embeddings

batch = tokenizer("Machine learning is fascinating", return_tensors="pt")
ids = batch["input_ids"]
positions = torch.arange(ids.shape[1]).unsqueeze(0)
segments = torch.zeros_like(ids)

with torch.no_grad():
    token_part = emb.word_embeddings(ids)
    position_part = emb.position_embeddings(positions)
    segment_part = emb.token_type_embeddings(segments)
    summed = token_part + position_part + segment_part
    normalised = emb.LayerNorm(summed)
    official = emb(input_ids=ids)

print("position table shape:", tuple(emb.position_embeddings.weight.shape))
print("sum shape:", tuple(summed.shape))
print("matches the model's own embedding output:", torch.allclose(normalised, official, atol=1e-5))
print("mean of one input vector before LayerNorm: %.4f" % summed[0, 1].mean())
print("mean and std after LayerNorm: %.4f %.4f" % (normalised[0, 1].mean(), normalised[0, 1].std(unbiased=False)))
```

```text
position table shape: (512, 768)
sum shape: (1, 6, 768)
matches the model's own embedding output: True
mean of one input vector before LayerNorm: -0.0187
mean and std after LayerNorm: -0.0028 0.6182
```

**Reading the output.**
- The position table has 512 rows, one for each position up to 512 tokens.
- Our hand-built sum, with layer normalisation, equals the model's own embedding output (`True`).
- After layer normalisation the mean is near 0 and the spread is 0.618, not 1, because the layer has learned a scale and shift.

**Line by line.**
- `segment_part` is the third term in the formula. For one sentence it is all zeros in the segment ID, and it still adds a learned vector.
- `torch.allclose(..., atol=1e-5)` allows tiny floating-point differences.

### Stage 4: twelve layers make the vectors contextual

Now we run the twelve layers and watch `bank` change with its neighbours.

```python
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModel.from_pretrained("bert-base-uncased").eval()

sentences = {
    "river": "He sat on the river bank",
    "money": "She opened a bank account",
    "loan": "The bank approved the loan",
}

def bank_vectors(text):
    batch = tokenizer(text, return_tensors="pt")
    position = batch["input_ids"][0].tolist().index(tokenizer.convert_tokens_to_ids("bank"))
    with torch.no_grad():
        states = model(**batch, output_hidden_states=True).hidden_states
    return len(states), [layer[0, position] for layer in states]

depth, river = bank_vectors(sentences["river"])
_, money = bank_vectors(sentences["money"])
_, loan = bank_vectors(sentences["loan"])
print("hidden states returned:", depth)

def cos(a, b):
    return F.cosine_similarity(a, b, dim=0).item()

print("layer  river-money  money-loan  river-loan")
for layer in (0, 1, 4, 8, 12):
    print(f"{layer:>5}  {cos(river[layer], money[layer]):>11.3f}  {cos(money[layer], loan[layer]):>10.3f}  {cos(river[layer], loan[layer]):>10.3f}")
```

```text
hidden states returned: 13
layer  river-money  money-loan  river-loan
    0        0.954       0.953       0.936
    1        0.692       0.870       0.725
    4        0.358       0.659       0.457
    8        0.311       0.674       0.329
   12        0.312       0.707       0.321
```

**Reading the output.**
- `hidden_states` returns 13 items: the input (index 0) and the output of each of the 12 layers.
- At layer 0 the three `bank` vectors are alike (cosine 0.954 for river against money). Only the position and the layer norm differ.
- By layer 12 the river `bank` and the money `bank` have a cosine of 0.312.
- The two money senses (account and loan) stay close at 0.707.
- A wrong result would be a cosine near 1 at layer 12 for the two senses. That would mean the layers had not used the context.

**Line by line.**
- `index("bank")` finds the position of the token in each sentence, so we compare the same word.
- `output_hidden_states=True` keeps every layer, not only the last.

### Stage 5: pooling, and the padding trap

Now we pool. Two sentences of different length are padded to the same length, so we also see why padding must be ignored.

```python
import torch
from transformers import AutoModel, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModel.from_pretrained("bert-base-uncased").eval()

texts = ["Machine learning is fascinating", "Machine learning is fascinating and useful in many fields of work"]
batch = tokenizer(texts, return_tensors="pt", padding=True)
with torch.no_grad():
    hidden = model(**batch).last_hidden_state
mask = batch["attention_mask"]

print("hidden shape:", tuple(hidden.shape))
print("attention mask row 0:", mask[0].tolist())

cls_vec = hidden[:, 0]
weights = mask.unsqueeze(-1).float()
mean_vec = (hidden * weights).sum(1) / weights.sum(1)
max_vec = hidden.masked_fill(weights == 0, float("-inf")).max(1).values
wrong_mean = hidden.mean(1)

print("pooled shape:", tuple(cls_vec.shape))
print("sentence 0, first three values")
for name, vec in [("cls", cls_vec), ("mean", mean_vec), ("max", max_vec), ("mean with padding", wrong_mean)]:
    print(f"  {name:<18}", [round(v, 3) for v in vec[0, :3].tolist()])
print("padded slots in row 0:", mask[0].tolist().count(0))
print("distance between right and wrong mean, row 0: %.3f" % (mean_vec[0] - wrong_mean[0]).norm())
print("distance between right and wrong mean, row 1: %.3f" % (mean_vec[1] - wrong_mean[1]).norm())
```

```text
hidden shape: (2, 13, 768)
attention mask row 0: [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
pooled shape: (2, 768)
sentence 0, first three values
  cls                [-0.041, 0.14, -0.217]
  mean               [-0.116, -0.068, -0.194]
  max                [0.745, 0.14, -0.086]
  mean with padding  [-0.089, -0.098, -0.053]
padded slots in row 0: 7
distance between right and wrong mean, row 0: 4.465
distance between right and wrong mean, row 1: 0.000
```

**Reading the output.**
- The hidden states are 2 sentences by 13 positions by 768 numbers. The pooled output is 2 by 768.
- Row 0 has 7 padded slots, shown by the zeros in the attention mask.
- Mean pooling that ignores padding and mean pooling that does not differ by 4.465 for the short sentence.
- For the longest sentence there is no padding, so the two means are the same (0.000).
- A sentence vector that changes with the length of its neighbour in the batch is a bug.

**Line by line.**
- `weights` is the attention mask as numbers. Multiplying by it zeroes the padded positions, and dividing by `weights.sum(1)` divides by the real token count.
- `masked_fill(weights == 0, float("-inf"))` stops padding from winning the max.

### Stage 6: does pooling alone give a good sentence vector?

Last we compare plain BERT with a model trained by contrastive learning, on the positive and negative pair from the deck.

```python
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

def load(name):
    return AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()

def embed(name, texts, how):
    tokenizer, model = load(name)
    batch = tokenizer(texts, return_tensors="pt", padding=True)
    with torch.no_grad():
        hidden = model(**batch).last_hidden_state
    if how == "cls":
        return hidden[:, 0]
    weights = batch["attention_mask"].unsqueeze(-1).float()
    return (hidden * weights).sum(1) / weights.sum(1)

texts = [
    "How do I reset my VPN token?",
    "Steps to regenerate your VPN passcode",
    "Cafeteria menu for Friday",
]
setups = [
    ("bert-base-uncased", "cls"),
    ("bert-base-uncased", "mean"),
    ("sentence-transformers/all-MiniLM-L6-v2", "mean"),
]
print(f"{'model':<42}{'pooling':<8}{'positive':>9}{'negative':>9}{'gap':>7}")
for name, how in setups:
    v = F.normalize(embed(name, texts, how), dim=1)
    positive = (v[0] @ v[1]).item()
    negative = (v[0] @ v[2]).item()
    print(f"{name:<42}{how:<8}{positive:>9.3f}{negative:>9.3f}{positive - negative:>7.3f}")
```

```text
model                                     pooling  positive negative    gap
bert-base-uncased                         cls         0.833    0.862 -0.029
bert-base-uncased                         mean        0.774    0.569  0.205
sentence-transformers/all-MiniLM-L6-v2    mean        0.635   -0.000  0.635
```

**Reading the output.**
- A good model scores the positive pair above the negative pair. The gap is positive.
- Plain BERT with CLS pooling does the opposite: the negative (0.862) scores above the positive (0.833), a gap of -0.029.
- Plain BERT with mean pooling is better (0.774 against 0.569).
- The contrastively trained `all-MiniLM-L6-v2` gives 0.635 for the positive and -0.000 for the negative. That is a clean separation.
- This is the surprise of the chapter. Reading the whole sentence is not enough. The vectors must also be trained so that distance means similarity.
- Only three sentences were tested, so this shows the direction, not a benchmark.

**Line by line.**
- `F.normalize(..., dim=1)` makes every vector length 1, so the dot product `v[0] @ v[1]` is the cosine.

### Stage 7: the InfoNCE loss by hand, then in a batch

First the numbers from the worked example. Then a batch of three questions, to see in-batch negatives.

```python
import numpy as np

def info_nce(positive, negatives, tau):
    scores = np.array([positive] + list(negatives)) / tau
    scores = scores - scores.max()
    probabilities = np.exp(scores) / np.exp(scores).sum()
    return probabilities[0], -np.log(probabilities[0])

print("easy negatives: positive 0.8, negatives 0.1 and 0.0")
for tau in (1.0, 0.5, 0.1):
    p, loss = info_nce(0.8, [0.1, 0.0], tau)
    print(f"  tau={tau:<4} p(positive)={p:.4f}  loss={loss:.4f}")

print("hard negative: positive 0.8, negatives 0.75 and 0.0")
for tau in (1.0, 0.5, 0.1):
    p, loss = info_nce(0.8, [0.75, 0.0], tau)
    print(f"  tau={tau:<4} p(positive)={p:.4f}  loss={loss:.4f}")
```

```text
easy negatives: positive 0.8, negatives 0.1 and 0.0
  tau=1.0  p(positive)=0.5139  loss=0.6657
  tau=0.5  p(positive)=0.6904  loss=0.3705
  tau=0.1  p(positive)=0.9988  loss=0.0012
hard negative: positive 0.8, negatives 0.75 and 0.0
  tau=1.0  p(positive)=0.4166  loss=0.8757
  tau=0.5  p(positive)=0.4747  loss=0.7451
  tau=0.1  p(positive)=0.6223  loss=0.4743
```

```python
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

name = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModel.from_pretrained(name).eval()

def embed(texts):
    batch = tokenizer(texts, return_tensors="pt", padding=True)
    with torch.no_grad():
        hidden = model(**batch).last_hidden_state
    weights = batch["attention_mask"].unsqueeze(-1).float()
    return F.normalize((hidden * weights).sum(1) / weights.sum(1), dim=1)

questions = ["How do I reset my VPN token?", "Where is the cafeteria menu for Friday?", "How do I book a meeting room?"]
passages = ["Steps to regenerate your VPN passcode", "Cafeteria menu for Friday", "Reserve a meeting room in the booking portal"]

scores = (embed(questions) @ embed(passages).T).numpy()
print("similarity matrix S = Q P^T, rows are questions")
print(np.round(scores, 3))

for tau in (1.0, 0.05):
    logits = torch.tensor(scores) / tau
    loss = F.cross_entropy(logits, torch.arange(3), reduction="none")
    print(f"tau={tau}: per-question loss", np.round(loss.numpy(), 4), "mean %.4f" % loss.mean())
print("pairs used from one batch of 3:", 3 * 3, "of which positives:", 3)
```

```text
similarity matrix S = Q P^T, rows are questions
[[ 0.635 -0.    -0.017]
 [ 0.024  0.921  0.244]
 [-0.018  0.256  0.736]]
tau=1.0: per-question loss [0.7181 0.6502 0.7369] mean 0.7017
tau=0.05: per-question loss [0.     0.     0.0001] mean 0.0000
pairs used from one batch of 3: 9 of which positives: 3
```

**Reading the output.**
- The easy case matches the hand arithmetic: at temperature 1 the positive gets 0.5139 and the loss is 0.6657.
- Lowering the temperature to 0.1 makes the loss 0.0012, so the model feels almost no pressure.
- A hard negative (score 0.75, close to the positive 0.8) keeps the loss high even at 0.1: 0.4743.
- That is why hard negatives are valuable and tricky.
- The batch matrix has the three true pairs on its diagonal (0.635, 0.921, 0.736). The other six cells are negatives for free.
- At temperature 1 the loss is about 0.70 per question. At 0.05 it is almost 0.

**Line by line.**
- `scores - scores.max()` avoids a huge exponential and does not change the result.
- `torch.arange(3)` says that question $i$ matches passage $i$, the diagonal.

### Stage 8: cosine, dot product and L2

Finally the three similarity measures, with the worked example above and the vectors of the practice notebook.

```python
import numpy as np

A = np.array([3.0, 4.0])
B = np.array([3.5, 4.5])
C = np.array([1.0, 0.0])

def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

def l2(a, b):
    return np.sqrt(((a - b) ** 2).sum())

print("pair      cosine     dot      L2")
for name, other in (("A,B", B), ("A,C", C)):
    print(f"{name:<8}{cosine(A, other):>8.4f}{A @ other:>9.4f}{l2(A, other):>9.4f}")

q = np.array([2.0, 4.0])
v = np.array([1.0, 3.0])
print("dot of [2, 4] and [1, 3]:", q @ v)
print("cosine of [2, 4] and [1, 3]: %.4f" % cosine(q, v))

unit = lambda v: v / np.linalg.norm(v)
An, Bn, Cn = unit(A), unit(B), unit(C)
print("dot of unit vectors A,B: %.4f  A,C: %.4f" % (An @ Bn, An @ Cn))
print("L2 squared of unit vectors A,B: %.4f  2(1-cos): %.4f" % (l2(An, Bn) ** 2, 2 * (1 - An @ Bn)))
print("L2 squared of unit vectors A,C: %.4f  2(1-cos): %.4f" % (l2(An, Cn) ** 2, 2 * (1 - An @ Cn)))

query = np.array([1.0, 1.0])
documents = {"short": np.array([1.0, 0.9]), "long": np.array([30.0, 5.0]), "other": np.array([0.0, 2.0])}
print("query [1, 1]")
for name, doc in documents.items():
    print(f"  {name:<6} cosine {cosine(query, doc):.4f}  dot {query @ doc:>6.2f}  L2 {l2(query, doc):>6.2f}")
```

```text
pair      cosine     dot      L2
A,B       0.9998  28.5000   0.7071
A,C       0.6000   3.0000   4.4721
dot of [2, 4] and [1, 3]: 14.0
cosine of [2, 4] and [1, 3]: 0.9899
dot of unit vectors A,B: 0.9998  A,C: 0.6000
L2 squared of unit vectors A,B: 0.0003  2(1-cos): 0.0003
L2 squared of unit vectors A,C: 0.8000  2(1-cos): 0.8000
query [1, 1]
  short  cosine 0.9986  dot   1.90  L2   0.10
  long   cosine 0.8137  dot  35.00  L2  29.27
  other  cosine 0.7071  dot   2.00  L2   1.41
```

**Reading the output.**
- The hand example is confirmed: dot product 14, cosine 0.9899.
- For A and B the cosine is 0.9998 and the L2 distance is 0.7071. For A and C they are 0.6000 and 4.4721.
- For unit vectors the dot product equals the cosine, and $\text{L2}^2 = 2(1-\cos)$. Both lines match to four decimals.
- With the query [1, 1], cosine picks `short` (0.9986) and so does L2. The dot product picks `long` (35.00), because `long` has a large magnitude.
- A wrong choice of measure changes the winner. Normalise first, or use cosine, when length carries no meaning.

**Line by line.**
- `unit = lambda v: v / np.linalg.norm(v)` is the normalisation step.

## Lab: pooling token vectors into a sentence vector

:::note Added for this site
The lab was added for this site. It uses toy 4-number vectors, so the numbers can be checked by hand. They are not BERT output.
:::

Press Step to feed the tokens of "today is saturday" into the pool one at a time, and watch the pooled row change.

<BitsPoolingLab />

**What each control does.**
- **Play, Step, Reset**: feed the tokens in one by one. The bottom row shows the pool after that many tokens.
- **pooling**: CLS copies the first row, mean averages each column, max keeps the biggest number per column.
- **include [CLS] and [SEP]**: whether the two special tokens join the mean or the max.
- **padding slots**: adds 0, 2 or 4 zero rows, like the padding in a batch.
- **ignore padding**: when on, padding is left out (the attention mask). When off, the zero rows count.
- **compare with**: the second sentence, whose pooled vector is compared with the first by cosine, dot product and L2.

**Try it yourself.**
1. Leave the defaults (mean, no special tokens, no padding). The pooled vector is [0.200, 0.200, 0.267, 0.233], the hand result. The cosine to "tomorrow is sunday" is 0.997. Switch **compare with** to "invoice is overdue" and it falls to 0.754. Similar sentences end close together.
2. Switch the pooling to max. The pooled vector becomes [0.300, 0.300, 0.400, 0.400], and the cosine to the invoice sentence rises from 0.754 to 0.820. Max keeps one extreme value per dimension, so unrelated sentences look more alike.
3. Back to mean, set **padding slots** to 2 and turn **ignore padding** off. The pooled vector shrinks to [0.120, 0.120, 0.160, 0.140]. The cosine to "tomorrow is sunday" stays 0.997, but the dot product drops from 0.220 to 0.079. Cosine hides the padding error, and the dot product does not.

## Common mistakes

1. **Using the raw CLS vector of plain BERT as a sentence embedding.**
   - It feels right because `[CLS]` is a summary token.
   - Without fine-tuning it is not trained for it (Stage 6 gave -0.029).
   - Use a model trained for sentence embeddings, with the pooling that model expects.
2. **Averaging padding in.**
   - It feels right because the batch is a neat rectangle.
   - The mean then depends on how long the other sentences are.
   - Multiply by the attention mask and divide by the real count.
3. **Comparing raw dot products of vectors with different lengths.**
   - It feels right because the dot product is cheaper.
   - A long vector wins whatever its direction (35.00 against 1.90 in Stage 8).
   - Normalise first, or use cosine.
4. **Trusting an embedding to keep an exact code.**
   - It feels right because the embedding "understands" the text.
   - Meaning is kept, exact strings may not be: see the [exact-codes section of chapter 2](/docs/bits/conversational-ai/session-6/context-engineering#the-next-problem-exact-codes).
   - Add a word-based search for exact terms (hybrid search).

## Practice questions

:::note Added for this site
The questions and answers below were written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Why does an encoder suit embeddings better than a decoder-only model?</summary>

- An encoder has bidirectional self-attention.
- Every word sees the words on both sides.
- So the vector for `bank` reflects `river` or `account`, wherever they stand.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> How many tokens does "machine learning is fascinating" have in BERT, and which are special?</summary>

- Six tokens: `[CLS]`, `machine`, `learning`, `is`, `fascinating`, `[SEP]`.
- `[CLS]` (ID 101) and `[SEP]` (ID 102) are the special ones.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Two token vectors are [0.2, 0.4] and [0.6, 0.0]. Give the mean and max pooled vectors.</summary>

- Mean: $(0.2 + 0.6)/2 = 0.4$ and $(0.4 + 0.0)/2 = 0.2$, so [0.4, 0.2].
- Max: 0.6 and 0.4, so [0.6, 0.4].

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A query [1, 1] has two candidates: [1, 0.9] and [30, 5]. Which wins by cosine, and which by dot product?</summary>

- Cosine: 0.9986 for [1, 0.9] against 0.8137 for [30, 5]. The first wins.
- Dot product: 1.9 against 35. The second wins.
- The second is long, so the dot product rewards its length, not its direction.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A sentence has 3 real tokens and 2 zero padding slots. What happens to the mean if the padding is counted?</summary>

- The sum is the same, but it is divided by 5, not 3.
- The mean shrinks to 3/5 = 0.6 of its true size.
- Its direction is the same, so cosine is unchanged. A dot product of two such vectors falls to $0.6 \times 0.6 = 0.36$ of the right value, as in the lab (0.079 against 0.220).

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Why did plain BERT with CLS pooling score the negative VPN pair above the positive one?</summary>

- BERT is trained to fill masked words, not to put similar sentences close.
- So the distance between its sentence vectors does not track meaning.
- Contrastive training adds that pressure, and `all-MiniLM-L6-v2` shows the result: 0.635 against -0.000.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Compute the InfoNCE loss for a positive of 0.8 and negatives of 0.1 and 0.0 at temperature 0.5.</summary>

- Scores divided by 0.5 are 1.6, 0.2 and 0.
- The exponentials are 4.953, 1.221 and 1, which add to 7.174.
- The positive gets $4.953 / 7.174 = 0.690$.
- The loss is $-\log 0.690 = 0.371$, matching the printed 0.3705.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> A training batch holds 128 question and passage pairs. How many negatives does each question get from in-batch negatives, and how many question and passage pairs are scored?</summary>

- Each question has 127 negatives, the other 127 passages.
- The score matrix is 128 by 128, so 16,384 pairs are scored.
- Only 128 of them are positives.
- The paper's main model used batch size 128, plus one extra BM25 negative per question.

</details>

## Go deeper

All opened on 5 December 2026.

- Karpukhin et al. (2020), Dense Passage Retrieval for Open-Domain Question Answering, from the supplied PDF. See the pointer list above.
- Radford et al. (2018), Improving Language Understanding by Generative Pre-Training, from the supplied PDF. See the pointer list above.
- Model card of `bert-base-uncased` on the Hugging Face hub: Apache-2.0, trained with masked language modelling.
- Model card of `sentence-transformers/all-MiniLM-L6-v2` on the Hugging Face hub: Apache-2.0.
- The Session 6 deck, pages 4 to 15, with the references printed on each page.

## Check yourself

- I can list the five steps of the BERT embedding pipeline and the shape after each.
- I can explain why `bank` gets different vectors in two sentences.
- I can compute mean and max pooling of three small vectors by hand.
- I can say why padding must be masked when pooling.
- I can explain contrastive learning with a positive pair and a negative pair.
- I can compute a cosine, a dot product and an L2 distance, and say when they disagree.

## Where to go next

- Next chapter: [Vector search: HNSW, IVF and PQ](/docs/bits/conversational-ai/session-6/vector-search), on finding the nearest vectors among millions without scanning them all.
- Related: [Sparse retrieval, BM25 and hybrid search](/docs/bits/conversational-ai/session-6/bm25-hybrid), for the exact words that embeddings lose.
- Related: [Embeddings (LLM course)](/docs/bits/llm-for-gen-ai/session-1/embeddings) for the cosine lab.
