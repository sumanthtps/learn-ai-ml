---
id: bits-conv-s7-pq-exact-code
title: "Product quantization, and why a semantic search misses an exact code"
sidebar_label: "1 · Product quantization"
sidebar_position: 1
slug: /bits/conversational-ai/session-7/product-quantization
description: "How product quantization turns a 128-number vector into 4 bytes, the question of unequal splits, and the exact-code problem that sends us from embeddings to keyword search."
tags: [bits, conversational-ai, retrieval, product-quantization]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Product quantization cuts each vector into equal pieces and stores one small ID per piece, so millions of vectors fit in memory, and a semantic search still cannot find an exact error code.

:::tip Before you start
- You should know what an embedding is: [Encoder models and embeddings](/docs/bits/conversational-ai/session-6/encoders-embeddings).
- You should know why a vector index is needed and what IVF and HNSW do: [Vector search with HNSW, IVF and PQ](/docs/bits/conversational-ai/session-6/vector-search).
- Reading time: about 25 minutes, plus 3 minutes to run the code. After this chapter you can:
  - compress a vector with product quantization and say how many bytes it takes;
  - say why the split into sub-vectors must be equal;
  - explain why a dense search returns the wrong error code.
:::

:::note Source and status
- Follows the class of 12 December 2026. It finished the embeddings session (Session 6 of the deck) before starting Session 7, and this chapter holds the first part of that.
- The product-quantization code was run with Python 3.9 and numpy. Every number in the prose is printed by it, or comes from the class.
- Product quantization was covered briefly, on purpose: the class said many new topics had been added, so the numerical problem on it was left out. The paper that defines it (2011) was shared on the course portal.
- The exam: the syllabus is Session 1 to Session 7, and a sample paper with solutions was promised for the next day.
:::

## In 30 seconds

- A vector database full of 1,024-number vectors is heavy. Product quantization makes each one tiny.
- Everyday example: describing a colour by naming the nearest crayon instead of writing its exact red, green and blue values.
- The word "product" means the vector is cut into pieces, and each piece gets its own crayon box.
- A semantic search finds meaning, so it blurs exact strings. `ERR-4521` lands next to `ERR-4512`.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Quantization | Replace a value from a large set with the nearest value from a small fixed set | A 4-byte float stored in 1 byte |
| Sub-vector | One equal piece of a vector | 16 numbers cut into 4 pieces of 4 numbers |
| Codebook | The small set of centroids one piece is matched against | 256 centroids per piece |
| Code | The ID of the nearest centroid | 109 fits in 1 byte |
| Exhaustive search | Compare the query with every stored vector | Also called a linear or brute-force search |
| Approximate nearest neighbour (ANN) | Search that trades a little accuracy for speed | HNSW, IVF, PQ |

## The plan for the class

- The class finishes the embedding session first: embedding models, then approximate nearest neighbour search, then hybrid search. After that it moves to Session 7.
- Session 7 is retrieval-augmented generation (RAG). Anyone who took the NLP applications course has met it, and it is covered in detail here.
- The exam covers Session 1 to Session 7. A sample question paper and its structure come in the next session, together with revision.
- A paper on product quantization was shared on the portal. It was published in 2011 and explains how the method works.

## Where the last class stopped

- The running example is a company help-desk assistant at a company called Acme.
- Priya is a new employee. She asks how to reset her VPN token after an error, error code 452.
- The answer is buried in 10 million documents. How does the bot find it in milliseconds?
- Last week covered what an embedding is, the encoder-only models, a numerical case on the embedding pipeline, and the contrastive training idea.
- When a query searches a vector database, the plain way is to check one vector after another.
  - That is a linear search, also called an exhaustive search or brute-force search.
  - It takes a long time, because it checks every single vector.
- To make it fast and cut the latency, approximate nearest neighbour algorithms are used.
- There are three strategies: graph based, partition based and compression based.
  - Graph based is the hierarchical navigable small world, HNSW.
  - Partition based is the inverted file index, IVF.
  - Compression based is product quantization, where last week ended.
- HNSW and IVF were covered in detail. Product quantization gets only a high-level view.

<Infographic
  src="/img/bits-conv/s7-pq-deck.png"
  alt="Product quantization: a 128-dimension vector is split into four 32-dimension sub-vectors, and each sub-vector is replaced by the 1-byte ID of its nearest centroid. 512 bytes become 4 bytes."
  caption="Where to look: 1. the original vector on the left. 2. the four sub-vectors. 3. the red box: 512 bytes become 4, which is 128 times smaller."
/>

## Product quantization, word by word

- The name has two parts: a product and a quantization.
- Quantization was met already.
  - A floating-point value stored in 4 bytes (32 bits) can be quantized to 2 bytes, to 1 byte, or even to half a byte.
  - Here the whole vector is compressed, in a different way.
- The vector dimension may be 1024, or 128, or small. To keep the arithmetic easy the class takes **16 dimensions**.
- A vector can be compressed into a tiny code. Then millions of vectors fit in a small amount of memory, and the search time drops sharply.
- **Quantization** means replacing a value from a large set of possible values with the nearest value from a small fixed set.
- **Product** means the work is done in separate pieces. The whole vector is not quantized as one block.

### Worked example, step by step

1. Take a vector of 16 numbers, each a 4-byte float: 64 bytes.
2. Split it into M equal sub-vectors. With M = 4, each has 4 numbers. The class draws it as 4D, 4D, 4D, 4D.
3. Replace each sub-vector with the **ID of its nearest centroid**. The ID is 1 byte, so a codebook holds up to 256 centroids.
4. The vector is now 4 IDs of 1 byte each: 4 bytes in all.
5. Compression: 64 bytes down to 4 bytes, 16 times smaller.
6. For the 128-dimension vector in the slide: four sub-vectors of 32 numbers. 512 bytes become 4 bytes, 128 times smaller.

<Infographic
  src="/img/bits-conv/s7-pq-split.png"
  alt='A row of 16 numbers cut into four coloured groups of four. Each group points to a box that says nearest of 256 centroids, then to a one byte code. The stored code is 4 bytes.'
  caption="Where to look: 1. the four colours show the four sub-vectors. 2. each box picks the nearest centroid. 3. the four single bytes at the bottom are the whole stored vector."
/>

:::note Correction
- The recording says each sub-vector is replaced by "a one bit ID". The ID is one **byte**: 8 bits, enough for 256 centroids. The slide says 1 byte and k = 256 per codebook.
- "32 bytes" for a float should be 32 bits, which is 4 bytes.
:::

- Behind each group there is a k-means algorithm.
  - Each group of sub-vectors is clustered, so each group has its own centroids.
  - When a query comes, it is compared with the centroids of each group, and the closest centroid is selected.
  - Which points sit around that cluster is found like IVF, which was covered in the last class. A similar method is used.

## Code you can run

The code builds 5,000 random 16-number vectors, learns the four codebooks, stores the codes and compares an approximate search with the exact one.

```python
import numpy as np

rng = np.random.default_rng(7)
dim, parts, k = 16, 4, 256
sub = dim // parts
data = rng.normal(size=(5000, dim)).astype(np.float32)

def kmeans(x, k, iters=12):
    centres = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(iters):
        d = ((x[:, None, :] - centres[None]) ** 2).sum(-1)
        labels = d.argmin(1)
        for j in range(k):
            members = x[labels == j]
            if len(members):
                centres[j] = members.mean(0)
    return centres

books = [kmeans(data[:, p * sub:(p + 1) * sub], k) for p in range(parts)]

def encode(v):
    return np.array([((v[p * sub:(p + 1) * sub] - books[p]) ** 2).sum(1).argmin() for p in range(parts)], dtype=np.uint8)

codes = np.stack([encode(v) for v in data])
print("one vector:", data[0].nbytes, "bytes ->", codes[0].nbytes, "bytes,", data[0].nbytes // codes[0].nbytes, "times smaller")
print("first vector codes:", codes[0].tolist())
print("128-d float32:", 128 * 4, "bytes; 4 codes:", 4, "bytes;", 128 * 4 // 4, "times smaller")
recon = np.hstack([books[p][codes[:, p]] for p in range(parts)])
print("mean squared error per vector:", round(float(((data - recon) ** 2).sum(1).mean()), 3), "against", round(float((data ** 2).sum(1).mean()), 3))
q = rng.normal(size=dim).astype(np.float32)
exact = ((data - q) ** 2).sum(1)
tables = [((books[p] - q[p * sub:(p + 1) * sub]) ** 2).sum(1) for p in range(parts)]
approx = sum(tables[p][codes[:, p]] for p in range(parts))
print("exact top 5:", exact.argsort()[:5].tolist())
print("pq top 5   :", approx.argsort()[:5].tolist())
print("overlap of top 20:", len(set(exact.argsort()[:20]) & set(approx.argsort()[:20])))
print("memory for 5000 vectors:", data.nbytes, "->", codes.nbytes + sum(b.nbytes for b in books), "bytes with codebooks")
```

Output:

```text
one vector: 64 bytes -> 4 bytes, 16 times smaller
first vector codes: [109, 30, 18, 204]
128-d float32: 512 bytes; 4 codes: 4 bytes; 128 times smaller
mean squared error per vector: 1.301 against 15.978
exact top 5: [2241, 2180, 498, 3374, 718]
pq top 5   : [3374, 4621, 498, 3396, 2172]
overlap of top 20: 10
memory for 5000 vectors: 320000 -> 36384 bytes with codebooks
```

**Reading the output.**

- 64 bytes become 4 bytes: the 16 times of the hand example. The 512 to 4 line is the slide's 128 times.
- The codes `[109, 30, 18, 204]` are the four centroid IDs. Each is below 256, so each fits in one byte.
- The squared error 1.301 is small against 15.978, the size of the original vector. The vector is blurred, not destroyed.
- The surprise: only 10 of the exact top 20 are found by the compressed search. Random data has no clusters, so it is the worst case for PQ. Real embeddings do better. This is why PQ is used with 90 to 95 per cent recall as the target, and usually with IVF.
- With the four codebooks counted, 320,000 bytes become 36,384. For millions of vectors the codebooks are a tiny share.

<Infographic
  src="/img/bits-conv/s7-pq-memory.png"
  alt='Three bars: 320,000 bytes for the original vectors, 20,000 bytes for the codes alone, 36,384 bytes for codes plus codebooks.'
  caption="Where to look: 1. the grey bar is the original memory. 2. the green bar is the codes alone. 3. the blue bar adds the four codebooks."
/>

**Line by line.**

- `sub = dim // parts` is the equal split. Every piece has the same length.
- `kmeans(...)` is run once per piece, so each piece has its own codebook.
- `tables` holds the distance from the query piece to every centroid. The approximate distance of a stored vector is the sum of four table lookups.

## Question: can the pieces be unequal?

- Could a 128-dimension vector be split into pieces of different sizes, some of 32 and some of 16?
- No. The vector is split into M equal parts. That is how the method is defined.
- The class has a complete worked problem on product quantization, with a slide, from earlier batches. It can be shared on request.
- It was cut short here because the course added many other topics. A paper is on the portal for those who want to go deeper.

## The next problem: the exact code

- Now the question: how does a query go and search the vector database, and retrieve the most relevant document?
- Take the sentence "Priya types, the code is ERR 4521". The user wants this exact keyword in the document.
- With a semantic embedding, each token or each sentence is vectorised, and the vector carries semantic meaning. The nearest points also come into the picture.
- So a semantic search lists the closest points. Error codes such as 4052 or 3052 are close, and each code has its own vector.
- That is the drawback of semantic search.
- Dense search returns generic VPN pages and misses the exact code. The answer needed is the document that relates to error code 4521.

<Infographic
  src="/img/bits-conv/s7-exact-code.png"
  alt='Meaning space with a dashed ring around the point ERR-4521 and its near neighbours ERR-4512, ERR-4052, ERR-3052 and ERR-4251. Two blue points, VPN guide and token reset, lie outside the ring.'
  caption="Where to look: 1. the red ring is what a dense search returns. 2. every code inside it looks alike to the model. 3. only the exact string match picks the one that holds 4521."
/>

- The fix is sparse retrieval, which matches the terms directly. The next chapter builds it: [BM25 and hybrid search](/docs/bits/conversational-ai/session-7/bm25-hybrid).

## Common mistakes

- **Splitting a vector into unequal pieces.** It feels flexible. Product quantization needs M equal sub-vectors, so one table of lookups works for every piece.
- **Reading "1 bit" for the code.** A code is one byte, and a codebook has 256 centroids. Half a byte would give only 16.
- **Expecting PQ to be exact.** It is an approximation. Keep the compressed vectors for the first filter and check the shortlist with the full vectors if recall matters.
- **Searching a code with embeddings alone.** Codes, IDs and names need exact matching. Add keyword search.

## Practice questions

:::note Added for this site
- The recording had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> A vector has 16 numbers of 4 bytes each. It is split into 4 sub-vectors and each is stored as a 1-byte code. How many bytes does it take, and how many times smaller is it?</summary>

- 16 numbers of 4 bytes is 64 bytes.
- The stored vector is 4 codes of 1 byte, which is 4 bytes.
- 64 / 4 = 16 times smaller.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What does the word "product" mean in product quantization?</summary>

- The vector is not quantized as a whole. It is cut into equal pieces, and each piece is quantized on its own.
- Each piece has its own k-means codebook.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A 128-number float32 vector is split into 8 sub-vectors with 256 centroids each. How many bytes does the code take, and how many times smaller is it than the original?</summary>

- The original is 128 × 4 = 512 bytes.
- 8 sub-vectors, 1 byte each, is 8 bytes.
- 512 / 8 = 64 times smaller.
- More pieces give a better approximation and a bigger code.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why can a dense search return `ERR-4052` when the user typed `ERR-4521`?</summary>

- The embedding captures meaning, not the exact characters. Error codes with similar tokens sit close together in the vector space.
- The search returns the nearest points, so near-miss codes come back.
- A keyword search matches the exact string 4521.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> In the code above, only 10 of the exact top 20 appear in the PQ top 20. Name one reason, and one way to raise the overlap.</summary>

- The data is random Gaussian noise, which has no cluster structure for the codebooks to capture.
- Raise the overlap with more sub-vectors, a larger codebook, or a re-check of the PQ shortlist with the exact vectors.

</details>

## Go deeper

- The product-quantization paper (2011) was shared on the course portal. It was not opened for these notes.
- Product quantization and IVF together are covered in [Vector search with HNSW, IVF and PQ](/docs/bits/conversational-ai/session-6/vector-search).

## Check yourself

- I can compress a vector with product quantization and state the byte count.
- I can say why the sub-vectors must be equal in size.
- I can explain why a semantic search misses an exact code.

## Where to go next

- Next: [BM25 and hybrid search with RRF](/docs/bits/conversational-ai/session-7/bm25-hybrid).
