---
id: bits-conv-s7-vector-databases
title: "Vector databases: what they are, what they store, and the enterprise pipeline"
sidebar_label: "3 · Vector databases"
sidebar_position: 3
slug: /bits/conversational-ai/session-7/vector-databases
description: "What a vector database is, the common products, what a stored record holds, the enterprise retrieval pipeline in outline, and what a real vector table looks like."
tags: [bits, conversational-ai, retrieval, vector-database]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** A vector database stores each chunk as a list of numbers next to its original text and its metadata, so it can find items close in meaning, not only items that match exactly.

:::tip Before you start
- You should know that an embedding is a list of numbers: [Encoder models and embeddings](/docs/bits/conversational-ai/session-6/encoders-embeddings).
- You should know how a keyword and a dense ranking are fused: [BM25 and hybrid search](/docs/bits/conversational-ai/session-7/bm25-hybrid).
- Reading time: about 20 minutes, plus 2 minutes to run the code. After this chapter you can:
  - say what a vector database stores for each chunk;
  - name the common products and what hybrid search each offers;
  - explain why the query vector and the stored vectors must have the same dimension.
:::

:::note Source and status
- Follows the class of 12 December 2026 and the embeddings deck. The class showed a real vector table in a spreadsheet; this chapter explains it and adds a small runnable store.
- The code was run with Python 3.9, standard library only. The "embedding" in the code is a hashed word count, a stand-in for a real model, so the similarity numbers teach the mechanics, not retrieval quality.
- The product list is from the deck (product documentation read in November 2026). It was not re-checked.
:::

## In 30 seconds

- A normal database answers "give me the row where the code is 4521". A vector database answers "give me the rows closest in meaning to this sentence".
- Everyday example: a library with two catalogues, one by exact title and one by "books like this one".
- Analogy: vector plus database. The vector is the list of numbers. The database is a place to store data in an organised way, so it can be found later.
- The pipeline in one line: chunk the documents, embed them, store them, and at question time embed the question and fetch the nearest chunks.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Vector | A list of numbers that stands for meaning | 0.1, 0.5, 0.6 and so on |
| Vector database | A database built to store and search vectors | FAISS, Milvus, Qdrant |
| Metadata | Extra facts stored with a chunk | Category, date, author, ID |
| Dimension | How many numbers are in one vector | 384 |
| Managed service | Hosted for you by a vendor | Pinecone |

## What is a vector database?

- A vector database is a special kind of database. It stores the data as vectors, and a vector is a list of numbers: 0.1, 0.5, 0.6 and so on.
- It helps find items that are **similar in meaning**, not just items that match exactly.
- So it is not for lexical (keyword) search. It is for semantic search.
- A normal database is good at finding exact matches, keyword matches. A vector database is good at finding items that are close in meaning.
- The name is two parts: a vector, and a database. A database is just a place to store and organise data so it can be found later.

## The common systems

- The famous ones: FAISS, Milvus, Qdrant, Weaviate, pgvector, Elasticsearch, Pinecone and Chroma.
- Most are open source. Pinecone is a managed service.
- FAISS is very popular because it has approximate nearest neighbour indexes, such as IVF, PQ and HNSW, which were covered in the last chapters.
- Milvus and Qdrant also offer HNSW and quantised indexes.
- FAISS is for vectors only. It has no keyword side.
- Milvus combines BM25 and dense search, including reciprocal rank fusion.
- Qdrant can do a hybrid search with reciprocal rank fusion too.
- Pinecone supports both sparse and dense.

<Infographic
  src="/img/bits-conv/s7-vectordb-landscape-deck.png"
  alt='A table of seven systems with their type, their approximate nearest neighbour indexes and whether they offer hybrid search. FAISS is a library with vectors only. Milvus, Qdrant, Weaviate, Elasticsearch and Pinecone offer hybrid search. A blue box gives advice on where to store vectors.'
  caption="Where to look: 1. the last column tells whether keyword and vector search come together. 2. FAISS is the only one that says no. 3. the blue box is the choice guide."
/>

## What the database stores

- It stores the **vector**.
- It stores the **original data**, the chunk text, next to the vector.
- It also stores the **metadata**: which category, the date, the author, the IDs, and so on. The metadata can be used to filter.

<Infographic
  src="/img/bits-conv/s7-vector-record.png"
  alt='A table with four coloured columns: id, chunk text, a vector of 384 numbers, and metadata. Three example rows show a chunk from an attention paper with its vector and its page.'
  caption="Where to look: 1. each row is one chunk. 2. the orange column is the vector, the only part used for the similarity score. 3. the green column is the metadata used to filter."
/>

## The enterprise retrieval pipeline

- The enterprise pipeline is the flow used in RAG, and it is explained again in the next chapter.
- First comes ingesting. The documents are chunked and stored in the database.
- Then the chunks are embedded and indexed.
- When a query comes in, a hybrid retrieval runs: dense plus BM25. It brings back a top K, for example 50 or 20.
- Reciprocal rank fusion merges the two lists, and the result is the list of top chunks.
- Once they are retrieved, there is one more step, called **re-ranking**. Its use is covered with RAG.
- Then the model generates the answer and cites the sources. That whole flow is RAG.

<Infographic
  src="/img/bits-conv/s7-enterprise-pipeline-deck.png"
  alt='Six boxes: ingest and chunk, embed and index, hybrid retrieve, re-rank, generate and cite, govern and evaluate. A blue box at the bottom says retrieval quality caps answer quality.'
  caption="Where to look: 1. the top row is the offline work. 2. boxes 3 and 4 run on every query. 3. the bottom line says a chunk that is not retrieved cannot be used."
/>

## A real vector table

- A vector table was extracted from a database built for a RAG project and saved in a spreadsheet.
- The paper "Attention Is All You Need" was cut into chunks with a chunking algorithm. It came to about 82 chunks. The class later says 81 pieces, so the exact count is not certain. The chunking algorithms come in the next chapters.
- Each row has the ID of the chunk, the text of that chunk, and the embedding of the chunk.
- The vector runs across columns D0, D1, D2 and on. There are **384** of them: that is the dimension of the vector.
- Each chunk is a paragraph. Every chunk has its own vector: the 37th chunk, the 38th chunk, and so on.
- The spreadsheet holds no metadata. Only the vector and the text are stored in it.
- The stop words are removed in the keyword index, as in the usual TF-IDF.

:::note Question: are the D columns hyper-parameters, and can I choose how many I need?
- The columns D0 to D383 are the dimensions. With a vector of 4 dimensions you would have D0 to D3.
- The number is not a hyper-parameter you set freely. It depends on the embedding model.
:::

## Code you can run

The code builds a four-chunk store with a toy embedding, runs a query, filters by metadata, and shows the dimension error.

```python
import math
import re
import zlib

DIM = 16

def embed(text, dim=DIM):
    v = [0.0] * dim
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        v[zlib.crc32(w.encode()) % dim] += 1.0
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]

def cosine(a, b):
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} against {len(b)}")
    return sum(x * y for x, y in zip(a, b))

chunks = [
    ("c1", "To reset your VPN token open the portal and choose regenerate token.", {"source": "it-help", "page": 3}),
    ("c2", "Error ERR 4521 means the VPN certificate has expired.", {"source": "it-help", "page": 7}),
    ("c3", "Annual leave can be carried forward up to ten days.", {"source": "hr-manual", "page": 12}),
    ("c4", "Expense claims must be filed within thirty days of travel.", {"source": "hr-manual", "page": 20}),
]
store = [{"id": i, "text": t, "vector": embed(t), "metadata": m} for i, t, m in chunks]
print("records:", len(store), "dimension of each vector:", len(store[0]["vector"]))
print("fields of one record:", sorted(store[0]))

query = "VPN token reset"
q = embed(query)
ranked = sorted(store, key=lambda r: -cosine(q, r["vector"]))
for r in ranked[:3]:
    print(r["id"], round(cosine(q, r["vector"]), 3), r["metadata"]["source"], "page", r["metadata"]["page"])

hr_only = [r for r in store if r["metadata"]["source"] == "hr-manual"]
best = max(hr_only, key=lambda r: cosine(embed("leave carry forward"), r["vector"]))
print("filtered to hr-manual:", best["id"], best["text"])

try:
    cosine(embed(query, dim=8), store[0]["vector"])
except ValueError as e:
    print("error:", e)
```

Output:

```text
records: 4 dimension of each vector: 16
fields of one record: ['id', 'metadata', 'text', 'vector']
c1 0.615 it-help page 3
c2 0.447 it-help page 7
c3 0.289 hr-manual page 12
filtered to hr-manual: c3 Annual leave can be carried forward up to ten days.
error: dimension mismatch: 8 against 16
```

<Infographic
  src="/img/bits-conv/s7-toy-store-query.png"
  alt='Two bar charts of the cosine between the query VPN token reset and four chunks. Left, no filter: c1 0.615, c2 0.447, c3 0.289, c4 0.272. Right, with the source filter set to hr-manual, c1 and c2 are greyed out as filtered out and only c3 and c4 remain.'
  caption="Where to look: 1. the left chart ranks all four chunks. 2. blue bars are IT help chunks and orange bars are HR chunks. 3. on the right the filter removes the blue chunks before any ranking, which is what metadata is for."
/>

**Reading the output.**

- Each record has four fields: the id, the text, the vector and the metadata, as in the picture.
- The query "VPN token reset" ranks the two VPN chunks first. The cosine scores 0.615 and 0.447 come from the toy embedding.
- The filter on `source` shows what metadata is for: search only the HR manual, then rank.
- The error is the rule of the next chapter: a query vector of 8 numbers cannot be compared with a stored vector of 16.

**Line by line.**

- `zlib.crc32(w.encode()) % dim` turns each word into one of 16 slots. It is a stand-in for a model.
- The vector is divided by its length, so the dot product equals the cosine.

## Common mistakes

- **Expecting a vector database to match exact strings.** It finds meaning. Use a keyword index for codes and names, or a system with hybrid search.
- **Storing vectors without the text.** The search returns IDs. Without the chunk text the answer cannot be built.
- **Skipping metadata.** Without a source, a date and a permission field, you cannot filter or cite.
- **Mixing embedding models.** Vectors from two models have different meanings and often different dimensions.

## Practice questions

:::note Added for this site
- The recording had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> What three things does a vector database store for each chunk?</summary>

- The vector, the original chunk text, and the metadata such as category, date, author and IDs.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which of FAISS, Milvus and Pinecone does keyword and vector search together?</summary>

- Milvus (BM25 plus dense with reciprocal rank fusion) and Pinecone (sparse and dense).
- FAISS is vectors only.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A spreadsheet of stored vectors has columns D0 to D383. What is 384, and who decides it?</summary>

- It is the dimension of the vector.
- The embedding model decides it. It is not a free setting.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A company has 10 million chunks of 384-number float32 vectors. How much memory do the vectors alone take?</summary>

- Each vector is 384 × 4 = 1,536 bytes.
- 10,000,000 × 1,536 = 15,360,000,000 bytes, about 15.4 GB.
- This is the pressure that product quantization and approximate indexes relieve.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Why is metadata filtering done before the nearest-neighbour search in an enterprise system?</summary>

- Users may see only some documents. Filtering by permission first keeps secrets out of the candidates.
- It also narrows the search to the right source or date, so fewer wrong chunks reach the model.

</details>

## Go deeper

- Where to store vectors, with a guide and a checklist: [Vector databases and the enterprise pipeline](/docs/bits/conversational-ai/session-6/vector-databases).

## Check yourself

- I can say what a vector database stores and why.
- I can name the products and which of them offers hybrid search.
- I can explain why a query vector needs the same dimension as the stored vectors.

## Where to go next

- Next: [Why RAG, and the RAG framework](/docs/bits/conversational-ai/session-7/why-rag).
