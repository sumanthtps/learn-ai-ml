---
id: bits-conv-s7-cheatsheet
title: "Session 7 revision sheet: hybrid search, RAG and chunking"
sidebar_label: "99 · Revision sheet"
sidebar_position: 99
slug: /bits/conversational-ai/session-7/cheatsheet
description: "One page to revise product quantization, BM25, reciprocal rank fusion, vector databases, RAG and chunking: formulas, worked numbers, flows, traps and practice questions."
tags: [bits, conversational-ai, cheatsheet]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Find by meaning and by exact word, fuse the ranks, cut documents into sensible chunks, and let the model answer from what was found.

## The session on one page

<Infographic
  src="/img/bits-conv/s7-rag-offline-online.png"
  alt='The offline row: data, chunk, embed, vector database. The online row: query, embed with the same encoder, search top-k, rerank, language model prompt.'
  caption="Where to look: 1. offline builds the index once. 2. online runs on every question. 3. the same encoder must serve both rows."
/>

## 1. Product quantization

- Cut a vector into M **equal** sub-vectors. Replace each by the 1-byte ID of its nearest centroid (256 per codebook).
- 16 numbers of 4 bytes (64 bytes) with 4 codes: **4 bytes**, 16 times smaller.
- 128 numbers (512 bytes) with 4 codes: 4 bytes, **128 times** smaller.
- It is approximate. The code run gave 10 of the exact top 20 on random data.
- Analogy: name the nearest crayon instead of the exact colour.

## 2. Why embeddings miss a code

- Dense search returns the neighbourhood: `ERR-4052`, `ERR-3052` and `ERR-4521` are near each other.
- Exact codes, IDs, e-mails and names need keyword (sparse) search.

## 3. TF-IDF and BM25

- TF: count in the document. IDF: rarity across the collection. TF-IDF is their product.
- Three weaknesses: **saturation**, **document length**, **repetition wins**.
- BM25 score: sum over query terms of IDF × `f (k1 + 1) / (f + k1 (1 - b + b |D| / avgdl))`.
- IDF: `ln((N - df + 0.5) / (df + 0.5) + 1)`. The 0.5 smooths and the 1 keeps it positive.
- k1 between 1.2 and 2 controls saturation. **b** between 0 and 1 controls length: 0 none, 1 full, 0.75 usual.
- The ceiling of the term part is **k1 + 1**. With k1 = 1.5 it is 2.5.
- Analogies: pizza (the tenth slice adds almost nothing), a 1, 10 and 100 page book.
- BM25 does not understand meaning. It counts words.

### Worked numbers to remember

| Item | Value |
| --- | --- |
| IDF "machine", N = 1000, df = 300 | 1.203 |
| IDF "learning", df = 400 | 0.916 |
| Length factor, 12 of average 50, b = 0.75 | 0.43 |
| Term part, f = 2, k1 = 1.5 | 1.890 |
| Term part, f = 3, k1 = 1.5 | 2.058 |
| BM25 score | 4.16 (the slide says 4.159) |
| f = 3 in 1, 10, 100 pages, b = 0.75 | 2.083, 1.333, 0.290 |

<Infographic
  src="/img/bits-conv/s7-bm25-saturation.png"
  alt='Left, a curve of the BM25 term score rising to a ceiling of 2.5. Right, bars of the extra happiness of each pizza slice, falling fast.'
  caption="Where to look: 1. the curve flattens toward 2.5. 2. the bars show diminishing returns."
/>

## 4. Hybrid search and RRF

- Dense is strong on meaning and paraphrase. Sparse is strong on exact words, rare terms, codes and IDs.
- Cosine runs from -1 to 1. BM25 runs from 0 up with no limit. **Do not add the raw scores.**
- RRF: **score(d) = sum over lists of 1 / (k + rank)**, k = 60. A missing rank adds **nothing**, not 1/60.
- Fusion example, k = 60: A 0.032522, B 0.032266, C 0.031514, D 0.031258, E and F 0.015625.
- Agreement wins: a document high in both lists beats a document top in one.

<Infographic
  src="/img/bits-conv/s7-rrf-bars.png"
  alt='A table of ranks for six documents and horizontal bars of their RRF scores. A is highest and E and F are lowest.'
  caption="Where to look: 1. A is high in both lists. 2. E and F are in one list only."
/>

## 5. Vector databases

- A vector database stores the **vector**, the **chunk text** and the **metadata**.
- FAISS is a vectors-only library. Milvus, Qdrant, Weaviate, Elasticsearch and Pinecone offer hybrid search.
- A vector table has D0 to D383 columns for a 384-dimension model. The model decides the dimension.

## 6. RAG

- Problem 1: no recent knowledge (frozen at the cut-off). Problem 2: no private data. Hallucination: a confident wrong answer.
- Open-book exam analogy: find the passage, write the answer in your own words.
- Three steps: **retrieve, augment, generate**.
- Formula: **P(y | x) ≈ sum over top-k z of P(z | x) × P(y | x, z)**. Retriever DPR, generator reads query plus passage.
- Two memories: parametric (weights) and non-parametric (index).
- Benefits: grounding, freshness (update the index, not the weights), private data, attribution.
- RAG changes **what the model knows**. Fine-tuning changes **how it behaves**.
- RAG is a **framework**: indexer, retriever, generator, around a language model.
- Two phases: indexing (offline) and retrieval plus generation (online). The query and the database vectors must have the same dimension.

## 7. Chunking

| Method | Idea | Weakness |
| --- | --- | --- |
| Fixed size | Cut every N tokens | Cuts sentences and topics |
| Fixed with overlap | Repeat the last tokens | Mixed topics remain |
| Recursive | Paragraph, then sentence, then word | Mixes topics in one paragraph |
| Sentence | End on a sentence boundary | Sentences may be too short |
| Semantic | Cut where similarity drops | Costly, variable sizes |

- The 115-token demo: fixed 50 gives **50, 50, 15**. Fixed 36 gives 36, 36, 36, 7. Recursive 60 gives 40, 36, 39.
- Overlap is 10 to 20 per cent. **Stride = size - overlap.**
- **Chunks = ceil((N - size) / stride) + 1.**
- 512, 15 per cent: overlap 77, stride 435, N = 10,000 gives **23**.
- Retrieved tokens = chunk size × top-k: 5 × 128 = 640, 5 × 512 = 2,560.
- Sizes: factoid QA 128 to 256, general 512, summarisation 1,024 and more.

<Infographic
  src="/img/bits-conv/s7-chunk-fixed.png"
  alt='A strip of 115 tokens coloured by paragraph and rows of fixed-size chunks cutting across the paragraphs.'
  caption="Where to look: 1. the strip shows the topics. 2. fixed rows cut across them."
/>

## Exam

- Session 1 to Session 7. Five questions of 6 marks each.
- Know cosine, Euclidean distance, softmax and sigmoid. Heavy formulas are given.
- Numericals and case studies: chunk counts, BM25, RRF, stride.

## Likely questions

<details>
<summary><strong>Q1.</strong> Why does dense search return the wrong error code?</summary>

- Embeddings capture meaning, so near codes sit close together. Use BM25 or a hybrid search.

</details>

<details>
<summary><strong>Q2.</strong> What does b control in BM25?</summary>

- Length normalisation: 0 none, 1 full, 0.75 the usual value.

</details>

<details>
<summary><strong>Q3.</strong> What is the maximum of the BM25 term part with k1 = 1.2?</summary>

- k1 + 1 = 2.2.

</details>

<details>
<summary><strong>Q4.</strong> Why fuse ranks and not scores?</summary>

- BM25 and cosine use different scales. Ranks need no common scale.

</details>

<details>
<summary><strong>Q5.</strong> A document has dense rank 2 and no sparse rank. RRF with k = 60?</summary>

- 1/62 = 0.016129. The missing list adds nothing.

</details>

<details>
<summary><strong>Q6.</strong> Compute the BM25 term part for f = 1, length 50, average 50, k1 = 1.5, b = 0.75.</summary>

- The length factor is 1, so 1 × 2.5 / (1 + 1.5) = 1.0.

</details>

<details>
<summary><strong>Q7.</strong> Name the three RAG steps.</summary>

- Retrieve, augment, generate.

</details>

<details>
<summary><strong>Q8.</strong> RAG or fine-tuning for a policy that changes monthly?</summary>

- RAG: update the index, not the weights.

</details>

<details>
<summary><strong>Q9.</strong> A PQ vector of 128 float32 numbers is stored as 8 codes. How many times smaller?</summary>

- 512 / 8 = 64 times smaller.

</details>

<details>
<summary><strong>Q10.</strong> Why must the query vector and the stored vectors have the same dimension?</summary>

- Cosine similarity needs vectors of equal length, and the same encoder for both.

</details>

<details>
<summary><strong>Q11.</strong> A document of 5,000 tokens, chunk size 400, overlap 80. How many chunks?</summary>

- Stride 320. (5,000 - 400) / 320 = 14.375, round up to 15, plus 1 = 16.

</details>

<details>
<summary><strong>Q12.</strong> Which chunking fits a paragraph with several topics?</summary>

- Semantic chunking.

</details>

<details>
<summary><strong>Q13.</strong> Top-6 chunks of 512 tokens. Tokens in the prompt?</summary>

- 6 × 512 = 3,072.

</details>

<details>
<summary><strong>Q14.</strong> Why is RAG called a framework and not a model?</summary>

- It is an application with an indexer, a retriever and a generator around a language model.

</details>

## Go deeper

- Chapters: [Product quantization](/docs/bits/conversational-ai/session-7/product-quantization), [BM25 and hybrid search](/docs/bits/conversational-ai/session-7/bm25-hybrid), [Vector databases](/docs/bits/conversational-ai/session-7/vector-databases), [Why RAG](/docs/bits/conversational-ai/session-7/why-rag), [Chunking](/docs/bits/conversational-ai/session-7/chunking).
