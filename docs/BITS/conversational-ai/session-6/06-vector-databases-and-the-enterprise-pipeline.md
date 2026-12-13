---
id: bits-conv-s6-vector-databases
title: "Vector databases and the enterprise retrieval pipeline"
sidebar_label: "6 · Vector databases and the pipeline"
sidebar_position: 6
slug: /bits/conversational-ai/session-6/vector-databases
description: "How to choose a store for vectors, the six steps of an enterprise retrieval pipeline from chunking to evaluation, and what the dense passage retrieval paper adds."
tags: [bits, conversational-ai, retrieval, vector-database, rag]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** A vector database is only one step of retrieval: a real pipeline chunks, indexes, fuses, filters, re-ranks, cites and measures, and its answers can never be better than what it retrieves.

:::tip Before you start
- You should know how hybrid search fuses dense and keyword results: see [Sparse retrieval, BM25 and hybrid search](/docs/bits/conversational-ai/session-6/bm25-hybrid).
- You should know the index types named in the landscape table: see [Vector search with HNSW, IVF and PQ](/docs/bits/conversational-ai/session-6/vector-search).
- You should know what an embedding is: see [Encoder models and embeddings](/docs/bits/conversational-ai/session-6/encoders-embeddings).
- Reading time about 35 minutes, plus 15 minutes for the code.
- After this chapter you can pick a store for a given situation. You can also list the six pipeline steps with their numbers, and compute Recall at k, MRR and nDCG for a small test set.
:::

:::note Source and status
- The recording of 5 December 2026 ended before this material. The class of 12 December 2026 covered it briefly, with a real vector table: see [Vector databases and what they store](/docs/bits/conversational-ai/session-7/vector-databases). The chapter follows deck pages 37 to 40 of "Session 6: Embeddings, Vector Databases and Retrieval". The class only announced that retrieval-augmented generation (RAG) comes in the next class.
- The landscape table is the deck's own, dated "product documentation (Nov 2026)" in the deck. I did not re-check any product claim in it. Treat it as a snapshot that dates fast.
- I ran the FAISS code with faiss-cpu 1.16.1. That run does confirm one table fact: a FAISS index takes only vectors and returns ids and scores.
- The other code ran with Python 3.12.4, numpy 2.5.5, rank-bm25 0.2.2, sentence-transformers 6.3.0 and torch 2.15.0. The two models are `all-mpnet-base-v2` and `cross-encoder/ms-marco-MiniLM-L-12-v2`, both Apache 2.0 on their cards (read on 5 December 2026).
- The Dense Passage Retrieval (DPR) paper and the original GPT paper were read from the supplied PDFs. Page and table numbers are as printed in them.
- The recording had no quiz. The code, the practice questions and the parts marked "Added for this site" are not from the deck.
:::

## In 30 seconds

- Priya asks the Acme assistant a question and wants a cited answer in seconds.
- A vector database is the shelf where the embeddings are kept so they can be found fast.
- A real system also splits documents, keeps a keyword index, hides what Priya may not see, re-orders a short list and checks its own accuracy.
- If the right passage is never retrieved, the language model cannot use it. Retrieval quality caps answer quality.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Vector database | A store built to find the nearest vectors fast | Qdrant, Milvus, pgvector |
| ANN index | An approximate nearest-neighbour index | HNSW, IVF, PQ |
| Chunk | A piece of a document sized for retrieval | 200 to 500 tokens with metadata |
| ACL (access control list) | Who may read which document | The HR team only |
| Re-ranker | A slower model that re-orders candidates | A cross-encoder |
| Recall at k | The share of questions whose right passage is in the top k | 11 of 12 gives 0.917 |
| MRR (mean reciprocal rank) | Average of 1 / rank of the first right passage | Ranks 1 and 2 give 0.75 |
| nDCG | A rank-weighted score, high when right items sit near the top | 1 / log2(rank + 1) for one right item |
| Faithfulness | Whether the answer stays inside the retrieved sources | A claim with no source fails |

## Where should Acme store its vectors?

<Infographic src="/img/bits-conv/s6-vdb-landscape.png" alt="Slide titled Vector Databases, 2026 Landscape. A table of seven systems with their type, ANN indexes and hybrid support. Below it a blue box titled Where should AcmeBot store its vectors lists three rules of thumb." caption="Where to look: 1. The four columns are system, type, index types and hybrid support. 2. FAISS is the only row with No in the last column. 3. The blue box gives the three rules for choosing." />

| System | Type | ANN indexes | Hybrid (BM25 plus vector) |
| --- | --- | --- | --- |
| FAISS | Library (Meta) | Flat, IVF, PQ, HNSW; GPU | No, vectors only |
| Milvus | Open-source database | HNSW, IVF-PQ, DiskANN; GPU | Yes, BM25 plus dense, RRF |
| Qdrant | Open-source database | HNSW plus quantisation | Yes, sparse plus dense, RRF |
| Weaviate | Open-source database | HNSW, flat | Yes, BM25 plus vector |
| pgvector | PostgreSQL extension | HNSW, IVFFlat | Via SQL full-text plus fusion |
| Elasticsearch and OpenSearch | Search engine | HNSW plus quantisation | Yes, BM25 plus kNN, RRF |
| Pinecone | Managed service | Proprietary | Yes, sparse-dense |

- Rules of thumb from the deck:
  - Already on PostgreSQL or Elasticsearch? Add vectors there first.
  - Billion-scale or GPU search: Milvus or FAISS. For zero operations work, a managed service.
  - For enterprise RAG, require hybrid search, metadata filters and access control.

```mermaid
flowchart TD
  S["Where do the vectors go?"] --> Q1{"Already on PostgreSQL<br/>or Elasticsearch?"}
  Q1 -->|"yes"| A1["Add vectors there first"]
  Q1 -->|"no"| Q2{"Billion vectors<br/>or GPU search?"}
  Q2 -->|"yes"| A2["Milvus or FAISS"]
  Q2 -->|"no"| Q3{"Want zero operations work?"}
  Q3 -->|"yes"| A3["A managed service"]
  Q3 -->|"no"| A4["An open-source database<br/>with hybrid, filters and access control"]
```

:::warning Not confirmed
The table's product facts, such as which store supports RRF, are the deck's claims dated November 2026. I did not check them against each product's documentation. Check the current documentation before you choose.
:::

### What a library does not give you

- The row for FAISS says "vectors only". The next block shows what that means in practice.
- It builds an exact index of 5,000 random unit vectors, searches it, then filters the hits by department.
- A department tag is the kind of permission rule an enterprise needs.

```python
import faiss
import numpy as np

rng = np.random.default_rng(7)
n, d = 5000, 32
vectors = rng.normal(size=(n, d)).astype("float32")
faiss.normalize_L2(vectors)
department = rng.choice(["hr", "it", "finance"], size=n, p=[0.1, 0.45, 0.45])
query = vectors[0:1] + 0.3 * rng.normal(size=(1, d)).astype("float32")
faiss.normalize_L2(query)

index = faiss.IndexFlatIP(d)
index.add(vectors)
scores, ids = index.search(query, 5)
print("ids returned:", ids[0].tolist())
print("scores      :", [round(float(x), 3) for x in scores[0]])
print("index knows nothing about text or departments:", type(index).__name__)

allowed = department == "hr"
print("allowed documents:", int(allowed.sum()), "of", n)

scores, ids = index.search(query, 5)
kept = [i for i in ids[0] if allowed[i]]
print("post-filter after top 5 keeps", len(kept), "hits")

scores, ids = index.search(query, 100)
kept = [i for i in ids[0] if allowed[i]][:5]
print("post-filter after top 100 keeps", len(kept), "hits")

selector = faiss.IDSelectorBatch(np.flatnonzero(allowed).astype("int64"))
params = faiss.SearchParameters()
params.sel = selector
scores, ids = index.search(query, 5, params=params)
print("pre-filter with an id selector returns", len(ids[0]), "hits, all allowed:", all(allowed[i] for i in ids[0]))
```

**Reading the output**

- The index returns only integer ids and scores: `[0, 2362, 2322, 1514, 2466]` with scores from 0.645 down to 0.546. It has no text and no department.
- Only 533 of the 5,000 vectors belong to HR. A user from HR may see only those.
- **Post-filtering** takes the top 5 first and then drops what is not allowed. It kept only 1 hit.
- Asking for the top 100 and then filtering recovered 5 hits. That works here, but the right size of the oversample depends on how rare the allowed set is.
- **Pre-filtering** with an id selector restricts the search itself and returned 5 allowed hits.
- Real stores offer pre-filtering as a metadata filter. The lesson: choose a store whose filter runs inside the search.

**Line by line**

- `faiss.normalize_L2` makes unit vectors, so the inner product equals cosine.
- `rng.choice(..., p=[0.1, 0.45, 0.45])` makes HR the rare group on purpose. A rare group is where post-filtering fails.
- `IDSelectorBatch` takes the allowed ids as 64-bit integers.

## The enterprise retrieval pipeline

<Infographic src="/img/bits-conv/s6-vdb-enterprise-pipeline.png" alt="Slide titled Enterprise Retrieval Pipeline. Six coloured boxes: 1 Ingest and chunk, 2 Embed and index, 3 Hybrid retrieve, 4 Re-rank, 5 Generate and cite, 6 Govern and evaluate. A blue box at the bottom says retrieval quality caps answer quality." caption="Where to look: 1. Read the boxes left to right, top to bottom, from 1 to 6. 2. Notice the numbers in boxes 1, 3 and 4. 3. The bottom box gives the rule that ties it together." />

```mermaid
flowchart LR
  A["1 Ingest and chunk<br/>200 to 500 tokens"] --> B["2 Embed and index<br/>ANN plus BM25"]
  B --> C["3 Hybrid retrieve<br/>top 50 to 100, RRF"]
  C --> D["4 Re-rank<br/>keep top 5 to 10"]
  D --> E["5 Generate and cite"]
  E --> F["6 Govern and evaluate"]
  F -.->|"refresh indexes"| B
```

1. **Ingest and chunk.** Connect wikis, PDFs and tickets. Parse, clean and split them into chunks of about 200 to 500 tokens, with metadata.
2. **Embed and index.** Encode the chunks. Build an ANN index (HNSW or IVF) plus a BM25 index, with ACL and date fields.
3. **Hybrid retrieve.** Take dense and BM25 candidates, about the top 50 to 100 from each. Fuse them with RRF, then apply permission and metadata filters.
4. **Re-rank.** A cross-encoder scores each query and chunk pair. Keep the top 5 to 10 for the language model.
5. **Generate and cite.** The language model answers from the retrieved chunks and cites its sources. This is RAG.
6. **Govern and evaluate.** Enforce access control, refresh indexes, and track Recall at k, nDCG, MRR and answer faithfulness.

- Back to Priya: she gets a cited answer in seconds.
- Retrieval quality caps answer quality: a chunk that is not retrieved cannot be used.

### Step 1: chunking

- A chunk is a window of text with a size and an overlap, plus metadata such as source, department and date.
- The deck sizes chunks in tokens. The next block uses words as a stand-in, so the numbers are the same shape but not the same unit.

```python
def chunk_words(text, size, overlap):
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if len(piece) <= overlap and chunks:
            break
        chunks.append(" ".join(piece))
    return chunks

text = " ".join(f"w{i}" for i in range(1, 1001))
meta = {"source": "vpn-handbook.pdf", "department": "it", "updated": "2026-11-20"}

chunks = chunk_words(text, size=300, overlap=50)
print("words in document:", len(text.split()))
print("chunks:", len(chunks))
for i, c in enumerate(chunks):
    n = len(c.split())
    first, last = c.split()[0], c.split()[-1]
    print(f"chunk {i}: {n} words, {first} .. {last}")

records = [{"id": f"{meta['source']}#{i}", "text": c, **meta} for i, c in enumerate(chunks)]
print(records[1]["id"], records[1]["department"], records[1]["updated"])
```

**Reading the output**

- A 1,000-word document with size 300 and overlap 50 gives 4 chunks of 300, 300, 300 and 250 words.
- Chunk 1 starts at `w251`, so it repeats the last 50 words of chunk 0. The overlap keeps a sentence that falls on the boundary whole in at least one chunk.
- Each record keeps its source, department and date. The id `vpn-handbook.pdf#1` lets an answer cite the exact chunk.
- A chunk that is too big blurs several topics into one vector. A chunk that is too small loses the context the answer needs.

**Line by line**

- `step = size - overlap` is how far the window moves each time.
- The `break` drops a tail made only of overlap, so the last chunk is not a pure repeat.

### Step 3 and 5: filter before you retrieve, then cite

- Hybrid retrieval must obey permissions, and the answer must cite what it used.
- The next block uses BM25 alone, to stay light. It filters by department, builds a prompt with numbered sources and refuses when nothing is found.

```python
import re
from rank_bm25 import BM25Okapi

chunks = [
    {"id": "it-vpn#0", "dept": "it", "text": "Error ERR-4521 means your VPN token has expired. Reset it in the security portal."},
    {"id": "it-vpn#1", "dept": "it", "text": "If the reset link fails, contact the service desk with your employee number."},
    {"id": "hr-pay#0", "dept": "hr", "text": "Salary bands for the grade ERR-4521 review are confidential to the HR team."},
    {"id": "fin-exp#0", "dept": "finance", "text": "Expense claims must be filed within 30 days of travel."},
    {"id": "fin-card#0", "dept": "finance", "text": "Corporate cards are issued after manager approval."},
    {"id": "it-lap#0", "dept": "it", "text": "Request a new laptop through the service desk form."},
    {"id": "hr-leave#0", "dept": "hr", "text": "Employees receive 24 days of paid leave each year."},
    {"id": "it-print#0", "dept": "it", "text": "Clear the printer queue and send the job again."},
]
words = lambda t: re.findall(r"[a-z0-9-]+", t.lower())
index = BM25Okapi([words(c["text"]) for c in chunks], k1=1.5, b=0.75)

def retrieve(query, groups, top_k=3):
    scores = index.get_scores(words(query))
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])
    allowed = [i for i in order if chunks[i]["dept"] in groups and scores[i] > 0]
    return [chunks[i] for i in allowed[:top_k]]

def build_prompt(query, hits):
    if not hits:
        return "No source found. Say you do not know."
    context = "\n".join(f"[{n}] ({h['id']}) {h['text']}" for n, h in enumerate(hits, start=1))
    return f"Answer from the sources and cite them as [n].\n{context}\nQuestion: {query}"

for groups in (["it", "finance"], ["finance"], ["hr", "it"]):
    hits = retrieve("ERR-4521 reset token", groups)
    print("groups", groups, "->", [h["id"] for h in hits])

print()
print(build_prompt("What does ERR-4521 mean?", retrieve("ERR-4521", ["it"])))
print(build_prompt("What does ERR-4521 mean?", retrieve("ERR-4521", ["finance"])))
```

**Reading the output**

- A user in IT and finance gets `it-vpn#0` and `it-vpn#1`. The HR chunk, which also mentions `ERR-4521`, is hidden from them.
- A user in finance only gets nothing, so the prompt tells the model to say it does not know.
- A user in HR and IT also sees `hr-pay#0`.
- The prompt for IT numbers each source as `[1]` with its chunk id, so the answer can cite it.
- Without a permitted source the right action is a refusal. A model that is not given the chunk would otherwise guess.

**Line by line**

- `scores[i] > 0` drops chunks with no match at all, so a zero score is never "retrieved".
- The department filter runs before the cut to `top_k`, so a hidden chunk does not use up a place.
- A corpus this small matters for BM25: in a corpus of four chunks, a code found in two of them gets an IDF of zero in this library, and then it matches nothing. The eight chunks avoid that.

### Step 6: measure retrieval

- Governance means measuring. Three numbers are named on the slide: Recall at k, nDCG and MRR.
- By hand, for one right passage: if it is ranked $r$, then reciprocal rank is $1/r$ and nDCG is $1/\log_2(r+1)$.
  - Rank 1 gives reciprocal rank $1$ and nDCG $1$.
  - Rank 2 gives $0.5$ and $1/\log_2 3 = 0.631$.
  - Rank 10 gives $0.1$ and $1/\log_2 11 = 0.289$.
- Recall at 3 is the share of questions whose right passage is in the top 3.

$$
\mathrm{MRR} = \frac{1}{Q} \sum_{q=1}^{Q} \frac{1}{r_q}
$$

In words: for each question take 1 over the rank of the right passage, then average over all questions.

- The next block builds a small Acme knowledge base of 14 passages and 12 questions with one right passage each.
- Four methods are compared: dense only, BM25 only, RRF, and RRF followed by the cross-encoder over the top 5.

```python
import math
import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

docs = [
    "Error ERR-4521: your VPN token has expired. Reset it in the security portal under Tokens.",
    "Error ERR-4512: the VPN gateway timed out. Check your network connection and try again.",
    "Error ERR-0001: the printer queue is full. Clear the queue and send the job again.",
    "To change your VPN passcode, open the security portal and choose regenerate.",
    "Connect to the office network from home with the VPN client and your passcode.",
    "Employees receive 24 days of paid leave each year. Apply through form HR-210.",
    "Parental leave policy: twelve weeks of paid leave, requested with form HR-305.",
    "Expense claims must be filed within 30 days of travel using form FIN-118.",
    "Corporate cards are issued by finance after manager approval. Lost cards must be reported the same day.",
    "Request a new laptop through the IT service desk. Replacement cycles run every four years.",
    "The cafeteria menu for Friday is posted on the intranet. Lunch is served from 12:00.",
    "Multi-factor authentication codes arrive by app. If the app is lost, contact the service desk.",
    "Reimbursement of travel costs is paid in the next payroll run after approval.",
    "New employees complete security training in their first week.",
]
queries = [
    ("ERR-4521", 0), ("ERR-0001", 2), ("form HR-305", 6), ("FIN-118", 7),
    ("my vpn passcode stopped working", 3), ("how many days off do I get in a year", 5),
    ("time off after a baby arrives", 6), ("I lost my company credit card", 8),
    ("how do I get my travel money back", 12), ("my authenticator app is gone", 11),
    ("when can I eat lunch", 10), ("what training do new joiners need", 13),
]
words = lambda t: re.findall(r"[a-z0-9-]+", t.lower())
bm25 = BM25Okapi([words(d) for d in docs], k1=1.5, b=0.75)
bi = SentenceTransformer("all-mpnet-base-v2")
E = bi.encode(docs, normalize_embeddings=True)
cross = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-12-v2")

def rankings(query):
    dense = np.argsort(-(E @ bi.encode(query, normalize_embeddings=True))).tolist()
    sparse = np.argsort(-bm25.get_scores(words(query))).tolist()
    fused = {}
    for ranking in (dense, sparse):
        for r, d in enumerate(ranking, start=1):
            fused[d] = fused.get(d, 0) + 1 / (60 + r)
    rrf = sorted(fused, key=fused.get, reverse=True)
    top = rrf[:5]
    scores = cross.predict([[query, docs[d]] for d in top])
    rerank = [top[i] for i in np.argsort(-scores)] + rrf[5:]
    return {"dense": dense, "bm25": sparse, "rrf": rrf, "rrf+rerank": rerank}

ranks = {name: [] for name in ["dense", "bm25", "rrf", "rrf+rerank"]}
for query, target in queries:
    for name, order in rankings(query).items():
        ranks[name].append(order.index(target) + 1)

print(f"{'method':12s} {'recall@3':>9s} {'MRR':>7s} {'nDCG@10':>8s}  ranks")
for name, rs in ranks.items():
    recall = np.mean([r <= 3 for r in rs])
    mrr = np.mean([1 / r for r in rs])
    ndcg = np.mean([1 / math.log2(r + 1) if r <= 10 else 0 for r in rs])
    print(f"{name:12s} {recall:9.3f} {mrr:7.3f} {ndcg:8.3f}  {rs}")
```

**Reading the output**

| Method | Recall at 3 | MRR | nDCG at 10 | Rank of the right passage, per query |
| --- | --- | --- | --- | --- |
| dense | 1.000 | 0.917 | 0.938 | 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 |
| bm25 | 0.917 | 0.842 | 0.879 | 1, 1, 1, 1, 1, 1, 10, 2, 2, 1, 1, 1 |
| rrf | 1.000 | 0.917 | 0.938 | 2, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1 |
| rrf+rerank | 1.000 | 1.000 | 1.000 | 1 in all 12 |

- Dense misses the first two exact codes: the right passage is second for `ERR-4521` and `ERR-0001`, behind another passage.
- BM25 gets all four code and form queries right, but it ranks "time off after a baby arrives" tenth, because no word matches.
- RRF fixes the code query `ERR-0001` but pushes the baby-leave query from first to second. It ends level with dense on MRR, 0.917 against 0.917.
- Hybrid did not beat dense here. On 14 passages the top 3 is over a fifth of the corpus, so every method finds the right file.
- The re-ranker, which sees each query with each passage, put the right one first in all 12.
- This is a toy: 12 questions, one right passage each, and I wrote both the passages and the questions. Measure on your own documents before you adopt a technique.

**Line by line**

- `order.index(target) + 1` turns a ranked list into the rank of the right passage. Every metric is computed from that one number.
- `rrf[:5]` hands only five candidates to the cross-encoder, the slowest part. The tail `rrf[5:]` stays in place behind them.
- `r <= 10` caps nDCG at 10: a rank worse than 10 counts as 0.

## Key takeaways

<Infographic src="/img/bits-conv/s6-vdb-takeaways.png" alt="Slide titled Key Takeaways. Five coloured boxes: encoder models, vector similarity, ANN algorithms, sparse retrieval and hybrid pipelines. A grey strip at the bottom lists the formulae for cosine, the BM25 TF part and RRF." caption="Where to look: 1. Boxes 1 and 2 are the dense side. 2. Box 3 is the speed side. 3. Boxes 4 and 5 are the keyword and fusion side. 4. The grey strip holds the three formulae." />

1. **Encoder models.** Bidirectional encoders plus pooling turn text into contextual embeddings. Contrastive training makes them search-ready.
2. **Vector similarity.** Cosine similarity, which equals the dot product on normalised vectors, measures semantic closeness.
3. **ANN algorithms.** HNSW (a graph), IVF (partitions) and PQ (compression) make search fast at scale.
4. **Sparse retrieval.** BM25 adds TF saturation and length normalisation to TF-IDF, for exact keyword matching.
5. **Hybrid pipelines.** Dense plus BM25, fused with RRF and then re-ranked, is a strong default for enterprise retrieval.

$$
\cos(A, B) = \frac{A \cdot B}{\lVert A \rVert \, \lVert B \rVert} \qquad \mathrm{TF}_{\mathrm{BM25}} = \frac{f\,(k_1 + 1)}{f + k_1 \cdot \mathrm{norm}} \qquad \mathrm{RRF} = \sum \frac{1}{k + \mathrm{rank}}
$$

In words: cosine compares directions, the BM25 TF part levels off as a word repeats, and RRF adds small rank-based scores from each list.

## From the papers

### Dense Passage Retrieval (Karpukhin et al., 2020)

- Read from the supplied PDF on 5 December 2026. Page numbers below are printed page numbers.
- **Setup, Section 3.1 (page 6771).** Two independent BERT networks, base and uncased, encode the question and the passage. The vector at the `[CLS]` token is the output, so $d = 768$. Similarity is the dot product of the two vectors.
- **Index, Section 3.1.** The passage vectors are indexed offline with FAISS. At run time the question is encoded and the top $k$ closest passages are returned.
- **Corpus, Section 4.1 (page 6772).** The English Wikipedia dump of 20 December 2018, split into 100-word passages. That gives 21,015,324 passages.
- **Speed, Section 5.4 (page 6775).** With a FAISS in-memory index, DPR processes 995.0 questions per second and returns 100 passages each. BM25 on Lucene processes 23.7 questions per second per CPU thread.
- **Cost of building, Section 5.4 (page 6775).** Embedding 21 million passages takes roughly 8.8 hours on 8 GPUs. Building the FAISS index takes 8.5 hours on one server. A Lucene inverted index takes about 30 minutes.
- **FAISS settings, footnote 10 (page 6775).** An HNSW index on CPU with 512 neighbours stored per node, a construction search depth of 200 and a search depth of 128.
- **Re-ranking, Section 6.1 (page 6775).** The reader's passage selection works as a re-ranker through cross-attention between the question and the passage. Cross-attention is not feasible for searching a large corpus, because it cannot be pre-computed. It works well on a small set of candidates.
- **End-to-end, Table 4 (page 6776).** On Natural Questions, exact-match accuracy is 32.6 with BM25 and 41.5 with DPR. BM25 plus DPR gives 39.0 in the single setting.
- **Negatives, Section 3.2 and Table 3 (pages 6771 and 6774).** The best model uses gold passages from the same batch and one BM25 negative passage per question.
- A BM25 negative is a passage with a high BM25 score that does not contain the answer.
- Table 2 and Appendix C are covered in the previous chapter.

### Improving Language Understanding by Generative Pre-Training (Radford et al., 2018)

- Read from the supplied PDF on 5 December 2026. The deck lists it in its references.
- The abstract (page 1) describes two stages: generative pre-training of a language model on a diverse corpus of unlabelled text, followed by discriminative fine-tuning on each specific task.
- It states that the approach improves on the state of the art in 9 of the 12 tasks studied.
- It gives absolute improvements of 8.9% on commonsense reasoning (Stories Cloze Test), 5.7% on question answering (RACE) and 1.5% on textual entailment (MultiNLI).
- This is the decoder-only line of models. The class contrasted it with the encoder-only BERT line that embedding models build on.

## The deck's references

- Textbooks: Jurafsky and Martin, Speech and Language Processing, 3rd edition draft (IR chapters). Siddiqui and Tiwary, Natural Language Processing and Information Retrieval, Oxford University Press, 2008.
- Dense retrieval and language models: Karpukhin et al. (2020), Vaswani et al. (2017), Radford et al. (2018), Devlin et al. (2019), Tenney, Das and Pavlick (2019), Reimers and Gurevych (2019), and van den Oord, Li and Vinyals (2018).
- Benchmarks: Muennighoff et al. (2023), Thakur et al. (2021), and Aumüller, Bernhardsson and Faithfull (2020).
- Indexes: Malkov and Yashunin (2018) for HNSW, Jégou, Douze and Schmid (2011) for product quantisation, and Johnson, Douze and Jégou (2019) for FAISS.
- Sparse retrieval and fusion: Robertson and Zaragoza (2009) for BM25 and Cormack, Clarke and Büttcher (2009) for RRF.
- Re-ranking and RAG: Nogueira and Cho (2019) for passage re-ranking with BERT, and Lewis et al. (2020) for retrieval-augmented generation.
- Only the two papers above were opened for these notes.

## Common mistakes

- **Choosing a store by its name.** A well-known name feels safe. Start from what you already run and from the three needs: hybrid, filters, access control.
- **Filtering after the search.** It feels like the same thing. With a rare allowed group, a top 5 can shrink to one hit. Use a filter inside the search.
- **Skipping evaluation because the answers look fine.** A fluent answer feels correct. Build a labelled set and track Recall at k and MRR, plus faithfulness of the answer.
- **Judging a method on a tiny corpus.** Fourteen passages make everything look good. The top 3 covers a fifth of the data. Test on a corpus the size of your real one.
- **Letting the re-ranker see everything.** It feels like more accuracy. A cross-encoder is slow. Give it only the top 5 to 100 candidates, not the whole corpus.

## Practice questions

:::note Added for this site
The recording had no quiz and the deck has none. These questions were written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Your company already runs PostgreSQL. What does the deck advise first?</summary>

- Add vectors there first, with pgvector.
- You avoid a new system to run, secure and back up.
- Move to a dedicated store only when scale or features demand it.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Name the six steps of the enterprise retrieval pipeline.</summary>

- Ingest and chunk, embed and index, hybrid retrieve, re-rank, generate and cite, govern and evaluate.
- Steps 1 and 2 happen ahead of time. Steps 3 to 5 happen on each question.
- Step 6 runs all the time.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A right passage is ranked 2 for one question and 1 for another. Compute MRR for the two questions.</summary>

- Reciprocal ranks are $1/2 = 0.5$ and $1/1 = 1$.
- MRR is $(0.5 + 1) / 2 = 0.75$.
- Recall at 3 is 1.0, because both are within the top 3.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A right passage is ranked 3. What are its reciprocal rank and its nDCG for one right item?</summary>

- Reciprocal rank is $1/3 = 0.333$.
- nDCG is $1/\log_2(3 + 1) = 1/2 = 0.5$.
- nDCG falls more slowly than reciprocal rank, so the two disagree about how bad rank 3 is.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> In the FAISS experiment, a top-5 search followed by a department filter kept 1 hit. Why, and what are two fixes?</summary>

- Only about 10 percent of the vectors were allowed, so most of the top 5 were hidden.
- Fix 1: ask for a larger top $k$ and filter afterwards.
- Fix 2: filter inside the search with an id selector or a store's metadata filter.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Why does the pipeline use both a fast retriever and a slow cross-encoder?</summary>

- A cross-encoder reads the query and passage together, so nothing can be pre-computed. Scoring a million passages is too slow.
- The fast retriever narrows a million to a hundred.
- The cross-encoder then spends its time on the hundred that matter.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> In the 12-question experiment, hybrid RRF did not beat dense search. Give two reasons not to drop hybrid search because of it.</summary>

- The set is tiny and written by the same person who wrote the passages.
- The two methods failed on different questions, so their errors are complementary. That is what hybrid search needs.
- Test with more exact-code questions and a corpus of realistic size.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> DPR reports 995.0 questions per second against 23.7 for BM25, yet building its index takes far longer. Which should a team with a changing document set worry about?</summary>

- Index build time: 8.8 hours of embedding plus 8.5 hours of indexing, against about 30 minutes for a Lucene inverted index.
- If documents change daily, rebuilding the whole dense index every time is costly.
- Plan incremental indexing and an index refresh schedule, which is part of step 6.

</details>

## Go deeper

- Karpukhin et al., "Dense Passage Retrieval for Open-Domain Question Answering", EMNLP 2020. Read from the supplied PDF on 5 December 2026.
- Radford et al., "Improving Language Understanding by Generative Pre-Training", 2018. Read from the supplied PDF on 5 December 2026.
- Model cards for `sentence-transformers/all-mpnet-base-v2` and `cross-encoder/ms-marco-MiniLM-L-12-v2`, read on 5 December 2026.
- The FAISS library, version 1.16.1, run locally on 5 December 2026.

## Check yourself

- I can choose a store for a company that already runs PostgreSQL, and for one with a billion vectors.
- I can list the six pipeline steps with the numbers for chunk size, candidates and kept chunks.
- I can explain why a filter must run inside the search.
- I can compute Recall at k, MRR and nDCG for a small labelled set.
- I can explain why a cross-encoder is used only on a short list.
- I can say why retrieval quality caps answer quality.

## Where to go next

- Previous chapter: [Sparse retrieval, BM25 and hybrid search](/docs/bits/conversational-ai/session-6/bm25-hybrid) builds the fusion step used here.
- Related: [Vector search with HNSW, IVF and PQ](/docs/bits/conversational-ai/session-6/vector-search) explains the ANN indexes named in the table.
- Next class: retrieval-augmented generation (RAG) puts this pipeline behind a language model. See [Why RAG, and the RAG framework](/docs/bits/conversational-ai/session-7/why-rag).
