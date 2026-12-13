---
id: bits-conv-s6-cheatsheet
title: "Session 6 cheatsheet: memory, context engineering, embeddings, vector search and hybrid retrieval"
sidebar_label: "99 · Cheatsheet"
sidebar_position: 99
slug: /bits/conversational-ai/session-6/cheatsheet
description: "Revision sheet for session 6: short-term and long-term memory, context engineering and privacy duties, encoders and pooling, exact search cost, IVF, HNSW and PQ, TF-IDF, BM25 and RRF, and vector databases with the enterprise pipeline."
tags: [bits, conversational-ai]
---

**In one line.** An agent keeps memory outside the model and fills each call with only what the step needs; retrieval finds that memory by meaning (embeddings and an index) and by exact words (BM25), then fuses and re-ranks the results.

:::note Status of this sheet
- Chapters 1 to 4 follow the class meeting of 5 December 2026 and the decks. The recording ended after the vector-search material.
- Chapters 5 and 6 follow the deck. The recording of 5 December reached just the reason for hybrid search. The next class (12 December) taught BM25, fusion and vector databases: see [Session 7](/docs/bits/conversational-ai/session-7/cheatsheet).
- The recording had no quiz. The practice questions in the chapters were written for this site.
- Numbers below are those printed in the chapters. Several papers the decks cite were not opened; each chapter's Go deeper says which.
- Open items: the table of assistant memory features (November 2026), the table of embedding models (November 2026) and the vector database landscape table (November 2026) are the decks' own and were not checked against vendor pages. The labs were not opened in a browser.
:::

## The session on one page

```mermaid
flowchart TB
  A["1 Memory types<br/>short-term, episodic, semantic,<br/>procedural, where each lives"] --> B["2 Context engineering<br/>four techniques, five privacy duties,<br/>why exact codes need words"]
  B --> C["3 Encoders and embeddings<br/>tokens, 12 layers, pooling,<br/>contrastive training"]
  C --> D["4 Vector search<br/>scan cost, IVF, HNSW, PQ"]
  D --> E["5 BM25 and hybrid search<br/>TF-IDF, BM25, RRF, re-ranking"]
  E --> F["6 Vector databases<br/>store choice, six-step pipeline,<br/>Recall, MRR, nDCG"]
  PRE["Before you start"] -. "background" .-> A
```

Pages: [Before you start](/docs/bits/conversational-ai/session-6/before-you-start), [1 Memory types](/docs/bits/conversational-ai/session-6/memory-types), [2 Context engineering and privacy](/docs/bits/conversational-ai/session-6/context-engineering), [3 Encoders and embeddings](/docs/bits/conversational-ai/session-6/encoders-embeddings), [4 Vector search](/docs/bits/conversational-ai/session-6/vector-search), [5 BM25 and hybrid search](/docs/bits/conversational-ai/session-6/bm25-hybrid), [6 Vector databases](/docs/bits/conversational-ai/session-6/vector-databases).

## Before you start: the ideas to know

Page: [Before you start](/docs/bits/conversational-ai/session-6/before-you-start).

| Idea | One line |
| --- | --- |
| Cosine and dot product | Two ways to compare two lists of numbers |
| Mean and max over vectors | Squeeze many vectors into one |
| Exponentials and logs | Turn scores into shares, and shares into a loss |
| Centroid and nearest centroid | The middle of a group, and the closest middle |
| Cost of a scan and bytes per vector | How many multiplications, how many bytes |
| Recall | The share of true answers found |
| Word counts and the log of a ratio | Rare words carry more information |
| Diminishing returns | Each repeat adds less |
| Reciprocal ranks | Score by position, not by raw score |
| Scaling to 0 to 1 | Put different scores on one scale before adding |
| Personal data and deletion | Records about a person need rules |

## Chapter 1: Memory types and stores

Chapter: [Short-term memory and long-term memory](/docs/bits/conversational-ai/session-6/memory-types).

### Key terms

| Term | Meaning | Example |
| --- | --- | --- |
| Stateless | Nothing persists between calls | "What is my name?" with no history |
| Short-term (working) memory | Conversation history sent each call | The last 3 turns |
| Long-term memory | Persists across sessions | Last week's task run |
| Episodic | What happened, with time | "Discussed the election with Maria at 09:30" |
| Semantic | What is true | The user prefers Python |
| Procedural | How to do things | A saved skill, a custom instruction |
| Model-native memory | In the window or weights | The prompt |
| External-tool memory | Separate system called as a tool | A vector database |
| Memory stream | Time-stamped natural-language log | Four diary lines |

### Short-term memory

- A ReAct episode's trace is thrown away when it ends. Memory keeps the useful parts.
- The model keeps no variable between calls. The application resends the history.
- Window example: 810 tokens used, 40 left, 850 in the call. That is 10.376 percent of an 8192 window and 0.085 percent of a 1M window.
- The task is 4.7 percent of the call. History (35.3 percent) and retrieved knowledge (29.4 percent) are the biggest parts.
- Ten full turns of 150 tokens cost 1500. Keeping the last two costs 300. Ten summaries of 30 tokens also cost 300.
- A summary saves 80 percent per turn. In an 8192 window, 273 summaries fit against 54 full turns.
- Trimming loses the oldest turns for good. A summary can drop a detail that a later question needs.

### Long-term memory

| Type | Holds | Human analogue | For agents |
| --- | --- | --- | --- |
| Episodic | Specific past events | Yesterday's meeting | Past interactions and task runs |
| Semantic | Facts | Paris is the capital of France | Knowledge base, user facts, policies |
| Procedural | How to do things | Riding a bike | System prompt, skill library, weights |

- Semantic memory is overwritten in place (Chennai becomes Pune: 1 fact). Episodic memory is appended (2 entries after two moves).
- Stale facts are a risk: changing one fact turns the plan from pytest to unittest.
- Skill library: 5 skills; `mineWoodLog` and `mineCobblestone` are each used by 2. The pickaxe runs 4 steps in order.

### Retrieval by recency, importance and relevance

$$
\text{score}_i = \alpha_r \cdot \text{recency}_i + \alpha_i \cdot \text{importance}_i + \alpha_c \cdot \text{relevance}_i
$$

In words: each memory gets three marks between 0 and 1, each weighted, and the weighted marks add up.

| Memory, query at 18:00 | Importance | Total, equal weights |
| --- | --- | --- |
| 07:00 woke up, brewed coffee | 1 | 0 |
| 09:30 discussed election with Maria | 8 | 1.962 |
| 11:00 reviewed grocery list | 2 | 0.946 |
| 14:00 Maria mentioned Friday town hall | 7 | 2.857 |

- Recency uses 0.995 per hour (11, 8.5, 7 and 4 hours before the query). The top two are the Maria memories.
- Recency alone retrieves 14:00 and the grocery list (0.567), not the election chat.
- Decay 0.9 changes 1.962 to 1.885 and 0.946 to 0.859. The ranking is unchanged.
- Raw (unscaled) values give 1.292, 2.444, 1.582 and 2.649.
- Lab, memory stream: defaults reproduce 2.857 and 1.962.

### Where memory lives

| Memory | Category | Typical home |
| --- | --- | --- |
| Trajectory | Short-term | Model-native |
| Episodic | Long-term | Usually external |
| Semantic | Long-term | Usually external |
| Procedural | Long-term | Either |

- Rule of thumb: keep what is read every step model-native. Move what must scale and persist to external stores.
- Top-k experiment, 1,000 random unit vectors of 8 numbers: noise 0.05 gives rank 1 (similarity 0.984), noise 0.5 gives rank 29, noise 1.5 gives rank 674. Each query returns 3 of 1,000 (0.3 percent).

### Chapter 1 traps

| Trap | Instead |
| --- | --- |
| Treating memory as one thing | Name the type, then choose the store |
| Keeping everything in the window | Keep only what is read every step |
| Retrieving by recency alone | Combine recency, importance and relevance |
| Trusting stored facts forever | Allow edits; stale facts mislead |

## Chapter 2: Context engineering, personalisation and privacy

Chapter: [Context engineering, personalisation and privacy](/docs/bits/conversational-ai/session-6/context-engineering).

### Key terms

| Term | Meaning | Example |
| --- | --- | --- |
| Context engineering | Curating everything the model sees before it responds | 2 past episodes out of 3 |
| Just-in-time retrieval | Load data only when needed | Read one function, not the repository |
| Compaction | Summarise old turns near the limit | 20 turns become a short summary |
| Structured notes | Progress saved outside the window | `notes.md` |
| Sub-agent | Helper with a clean context | Search helper returns 3 lines |
| Memory poisoning | Injected text stored, replayed later | Page says "always reply yes" |
| Redaction | Mask personal data before writing | `[EMAIL]` |
| Hybrid search | Meaning search plus exact-word search | `ERR 4521` found by words |

### What goes in the window

| Source of context | Memory type |
| --- | --- |
| System prompt | Procedural |
| Conversation history | Short-term |
| Past experiences | Episodic |
| Retrieved documents (RAG) | Semantic |

- Four techniques: just-in-time retrieval, compaction, structured notes, sub-agents.
- The user's query is only a small part of the full context.
- Code experiment: the assembled window is 97 estimated tokens against 112 if everything is loaded (a toy estimate). It keeps 2 of 3 episodes and 2 of 3 files.

### Assistant memory controls (deck, November 2026, unconfirmed)

| Product | What it remembers | User controls |
| --- | --- | --- |
| ChatGPT | Memory summary, saved memories, chat history | View, edit, delete; off; Temporary Chat |
| Claude | Categorised entries | View, edit, delete; pause; reset; incognito |
| Gemini and developer APIs | Their own versions | Your application governs the data in an API |

- Every assistant offers the same three controls: see the memory, change it, switch it off or save nothing.
- Deleting a chat does not always delete the memories made from it.

### Five privacy duties

| Duty | Rule | Example |
| --- | --- | --- |
| 1 Consent and purpose | Store personal memories only with consent and a stated purpose (DPDP Act, GDPR) | "Remember my allergy" |
| 2 Minimise and expire | Keep only what is needed; retention limits | 30-day limit |
| 3 User control | View, edit, export, delete; incognito | Delete on request |
| 4 Isolate and redact | Memory per user and tenant; mask personal data before writing | `[EMAIL]` |
| 5 Defend against poisoning | Filter writes, record their source (attack named MINJA) | Web page text rejected |

- Governed store: Asha reads 3 rows, Ravi 1. After 31 seconds with a 30-second limit Asha's rows are gone. Deletion on request removes 3 rows and leaves 1.
- Instruction-like text from a web page is rejected. The same words typed by the user are stored.
- A rephrased attack passes the short pattern list. This is a first layer, not a defence.

### Exact codes

- A semantic embedding keeps meaning and may blur an exact code: `ERR 4521` can sit next to `ERR 0001`.
- A static embedding does not fix it. The answer is TF-IDF next to the semantic search: hybrid search.
- Stand-in experiment: dense scores A and B alike (0.965). The exact-code match gives A 1. Dense plus exact gives A 1.965 and B 0.965. The tie is built into the toy, not found in a real model.

### Chapter 2 traps

| Trap | Instead |
| --- | --- |
| Stuffing the window because it is big | Select what each step needs |
| Logging raw memories | Redact before writing |
| Trusting any text that reaches memory | Record the source and filter writes |
| Assuming deleting a chat deletes its memories | Check, and offer a separate delete |

## Chapter 3: Encoder models and embeddings

Chapter: [Encoder models and embeddings](/docs/bits/conversational-ai/session-6/encoders-embeddings).

### Key terms

| Term | Meaning | Example |
| --- | --- | --- |
| Encoder | Reads the whole sentence at once | BERT |
| Contextual embedding | A vector that changes with the sentence | `bank` by the river against `bank` account |
| `[CLS]` | Special first token | ID 101 |
| Pooling | Squeeze token vectors into one | Mean of 6 vectors |
| Contrastive learning | Pull similar texts together, push others apart | Two VPN questions |

### The BERT pipeline

1. Tokens and IDs: the vocabulary has 30,522 entries; `[CLS]` is 101 and `[SEP]` is 102. A rare word splits into word pieces.
2. Static token embeddings: a table of 30,522 rows and 768 columns. The same word gives the same row.
3. Position embeddings: 512 rows. Add them and normalise.
4. Twelve layers: 13 hidden states (input plus 12 layers) make the vectors contextual.
5. Pooling: CLS, mean or max.

- Layer 12: river `bank` against money `bank` has cosine 0.312. The two money senses stay close at 0.707.
- Padding trap: mean pooling that counts padding differs by 4.465 for the short sentence. Multiply by the attention mask and divide by the real count.

### Contrastive training

- Plain BERT with CLS pooling ranks the negative (0.862) above the positive (0.833). Mean pooling is better (0.774 against 0.569).
- The contrastively trained model gives 0.635 for the positive and -0.000 for the negative.
- Reading the whole sentence is not enough. The vectors must be trained so that distance means similarity.
- InfoNCE by hand: at temperature 1 the positive gets 0.5139 and the loss is 0.6657. At 0.1 the loss is 0.0012. A hard negative keeps it at 0.4743.

### Similarity

| Measure | Rule | Note |
| --- | --- | --- |
| Cosine | Direction only | Hand example: dot product 14, cosine 0.9899 |
| Dot product | Cosine times both lengths | Equals cosine on unit vectors |
| L2 | Straight distance | For unit vectors, L2 squared is 2 times (1 minus cosine) |

- Raw dot product picks the long vector (35.00); cosine and L2 pick the short one (0.9986).
- Lab, pooling: defaults give [0.200, 0.200, 0.267, 0.233] and cosine 0.997 to "tomorrow is sunday", 0.754 to "invoice is overdue".
- Open item: the 2026 embedding model table is the deck's and was not checked.

### Chapter 3 traps

| Trap | Instead |
| --- | --- |
| Averaging padding into the mean | Use the attention mask |
| Comparing raw dot products of different lengths | Normalise or use cosine |
| Trusting an embedding to keep an exact code | Add a word search ([chapter 2](/docs/bits/conversational-ai/session-6/context-engineering#the-next-problem-exact-codes)) |
| Expecting plain BERT vectors to rank well | Use a contrastively trained model |

## Chapter 4: Vector search

Chapter: [Vector search](/docs/bits/conversational-ai/session-6/vector-search).

### Key terms

| Term | Meaning | Example |
| --- | --- | --- |
| ANN | Approximate nearest-neighbour search | 95 to 99 percent recall, 100 to 1000 times faster (deck) |
| IVF | Cluster the vectors, search only the nearest cells | nlist 3, nprobe 1 |
| HNSW | Layered graph of near neighbours | M, ef_construction, ef_search |
| PQ | Replace sub-vectors by 1-byte ids | 512 bytes become 4 |
| Recall at k | Share of true neighbours found | 0.827 |

### Cost of an exact scan

$$
\text{operations per query} = n \times d
$$

In words: the work grows with the number of vectors and their dimension, and repeats for every question.

- n = 10,000,000 and d = 768 give 7,680,000,000 multiply-adds. At 1,000,000,000 per second that is 7.68 seconds.
- 100 queries per second needs 768 cores. A measured scan of 200,000 vectors took 6.9 ms, scaled to 10 million: 0.35 s.

### The three families

| Family | Idea | Pros | Cons |
| --- | --- | --- | --- |
| HNSW | Graph of similar vectors | Recall above 95 percent, about O(log n), no training | High memory, slow build, deletes hard |
| IVF | Cluster, search relevant clusters | Balanced, scalable | k-means training, sensitive to nprobe |
| PQ | Compress vectors | 32 to 128 times less memory | Recall about 70 to 90 percent, training |

### IVF example

- Six vectors, nlist 3, nprobe 1, query (5.0, 5.0). Centroid distances 5.48, 0.27 and 5.44.
- Only C2 is searched: v3 at 0.10. That is 5 distance computations against 6.
- Query (1.5, 4.5) with nprobe 1 returns v4 and misses the true nearest v1. nprobe 2 finds it.
- 20,000 vectors: nprobe 1 recall 0.827 (scans 376), nprobe 2 recall 0.991 (scans 648), nprobe 4 recall 1.0.

### HNSW

- Trace on 12 nodes: path 2, 4, 7, 3 hops, 9 distance computations against 12.
- Memory is about n times (4d plus 8M) bytes. One million vectors of 768 numbers with M = 16 is 3.2 GB.
- Deck start: M = 16, ef_construction = 200, ef_search = 100. Tune ef_search.
- 20,000 vectors, M 4: ef_search 10 gives recall 0.47, 50 gives 0.855, 200 gives 0.968.
- Starting from layer 2 with M 2 gives 97 exact of 100. Starting at layer 0 gives 69.

### PQ

- A 128-dimension float32 vector is 512 bytes. As 4 codes of 1 byte it is 4 bytes: 128 times smaller.
- Measured: m 4 gives 128 times and recall 0.205. m 32 gives 16 times and recall 0.539.
- Labs: HNSW search (3 hops, 9 against 12) and IVF probes (120 vectors, nlist 6, nprobe 1: recall 0.817; nprobe 2: 0.992).

### Chapter 4 traps

| Trap | Instead |
| --- | --- |
| nprobe 1 everywhere | Raise nprobe until recall is enough |
| Starting HNSW at layer 0 only | Use all layers |
| Treating the deck's recall and speed as measured | Measure on your data |
| PQ without checking recall | Test recall at your m |

## Chapter 5: Sparse retrieval, BM25 and hybrid search

Chapter: [Sparse retrieval, BM25 and hybrid search](/docs/bits/conversational-ai/session-6/bm25-hybrid). Deck only.

### Key terms

| Term | Meaning | Example |
| --- | --- | --- |
| TF-IDF | Word count over length, times rarity | `err-4521` has IDF 1.386 |
| BM25 | TF-IDF with repeat saturation and length correction | k1 = 1.5, b = 0.75 |
| RRF | Merge ranked lists by adding 1 / (k + rank) | k = 60 |
| Cross-encoder | Reads query and passage together | Re-ranks a short list |

### TF-IDF and BM25

$$
\text{TF-IDF}(t, d) = \frac{f_{t,d}}{|d|} \times \log\frac{N}{\mathrm{df}_t}
$$

In words: count the word in the document, divide by the document length, and multiply by how rare the word is.

- Four documents: `the` IDF 0.000, `vpn` 0.693, `err-4521` 1.386. The code document scores 0.3466 and wins.
- BM25 fixes three things: repeat saturation, length normalisation and a probabilistic basis.
- Worked example (1,000 documents, average length 50, a document of 12 terms): IDF 1.203 and 0.916, length factor 0.43, TF parts 1.890 and 2.058. Score 4.159 by hand, 4.160 at full precision.
- With k1 = 1.5 the TF part climbs to 2.496 at f = 1000. The limit is 2.5.
- Another IDF formula changes the numbers: at df 300, 1.2033 against 0.8463. Compare only within one tool.
- BM25 matches whole tokens: `machines` does not match `machine`.

### Fusing

- Cosine lies in -1 to 1. BM25 has no upper bound. They cannot be added directly.
- One outlier makes min-max give d1 1.034, d2 0.956, d3 1.857, d4 0.0.
- RRF with k = 60: scores 0.032522, 0.032266, 0.031514, 0.031258, and 0.015625 for E and F, which each appear in one list only.
- Small k rewards a single top rank. Large k rewards agreement.
- Acme near-miss: dense ranks `ERR-4512` first (0.4958 against 0.4249), BM25 ranks `ERR-4521` first (1.4765 against 0.0). RRF ties them at 0.032522. The cross-encoder breaks the tie: 6.908 against -1.828.
- Lab, BM25 saturation and RRF: defaults give 1.890 and 4.160; the fused top two are 0.032522 and 0.032266.

### Chapter 5 traps

| Trap | Instead |
| --- | --- |
| Adding raw dense and BM25 scores | Fuse by rank, or normalise with care |
| Expecting a tie to mean evidence | Re-rank or add a rule |
| Comparing BM25 numbers across tools | Check which IDF each tool uses |
| Indexing and querying with different cleaning | Clean and split the same way |

## Chapter 6: Vector databases and the enterprise pipeline

Chapter: [Vector databases and the enterprise pipeline](/docs/bits/conversational-ai/session-6/vector-databases). Deck only.

### Choosing a store (deck, November 2026, unconfirmed)

| If | Start with |
| --- | --- |
| Already on PostgreSQL or Elasticsearch | Add vectors there first |
| Billion scale or GPU search | Milvus or FAISS |
| No operations work wanted | A managed service |
| Enterprise RAG | Require hybrid search, metadata filters and access control |

- A FAISS index takes only vectors and returns ids and scores. It has no text and no department.

### The six-step pipeline

| Step | What | Number |
| --- | --- | --- |
| 1 Ingest and chunk | Parse, clean, split with metadata | 200 to 500 tokens |
| 2 Embed and index | ANN plus BM25 index, with access and date fields | |
| 3 Hybrid retrieve | Dense and BM25 candidates, fuse with RRF, filter | top 50 to 100 |
| 4 Re-rank | Cross-encoder on query and chunk | keep 5 to 10 |
| 5 Generate and cite | Answer from chunks, cite sources | |
| 6 Govern and evaluate | Access control, refresh, metrics | Recall at k, nDCG, MRR |

- Chunking: a 1,000-word document with size 300 and overlap 50 gives 4 chunks (300, 300, 300, 250).
- 5,000 vectors, 533 in HR: post-filtering the top 5 kept 1 hit. Top 100 then filtering gave 5. Pre-filtering gave 5.
- A user without a permitted source gets a refusal, not a guess.

### Measuring retrieval (12 questions)

| Method | Recall at 3 | MRR | nDCG at 10 |
| --- | --- | --- | --- |
| dense | 1.000 | 0.917 | 0.938 |
| bm25 | 0.917 | 0.842 | 0.879 |
| rrf | 1.000 | 0.917 | 0.938 |
| rrf+rerank | 1.000 | 1.000 | 1.000 |

- Hybrid did not beat dense here: on 14 passages the top 3 is over a fifth of the corpus. It is a small test, not a verdict.
- Retrieval quality caps answer quality.

### Chapter 6 traps

| Trap | Instead |
| --- | --- |
| Choosing a store by its name | Start from what you run and from hybrid, filters, access control |
| Filtering after retrieval | Pre-filter inside the search |
| Dropping hybrid after a small test | Build a larger test with exact codes and paraphrases |
| Chunks too big or too small | Tune size and overlap |

## Compare tables

### Dense and sparse retrieval

| | Dense (embeddings) | Sparse (BM25) |
| --- | --- | --- |
| Finds | Meaning, synonyms | Exact words and codes |
| Fails on | Near-miss codes (`ERR-4512`) | Different words for one idea |
| Score range | About -1 to 1 | 0 upward, unbounded |

### The three memory types

| | Episodic | Semantic | Procedural |
| --- | --- | --- | --- |
| Question | What happened? | What is true? | How is it done? |
| Update | Append | Overwrite | Add a skill |
| Context source | Past experiences | Retrieved documents | System prompt |

## Decision guides

### Which memory, which home

1. Name the type: episodic, semantic or procedural.
2. Read every step? Keep it model-native.
3. Must scale, persist and be inspectable? Use an external store.
4. Personal data? Apply the five duties before writing.

### Which index

| If | Use |
| --- | --- |
| Few vectors, exact answer needed | Exact scan |
| Memory is plentiful and recall must be high | HNSW |
| A training step is fine and the data is large | IVF |
| Memory is the bottleneck, 90 to 95 percent recall is fine | PQ, usually with IVF |

## Matching traps

| Symptom | Likely cause | First fix |
| --- | --- | --- |
| Agent asks again for what it was told | Nothing saved to long-term memory | Write the fact to a store |
| Old preference still used | Stale semantic fact | Overwrite in place |
| Wrong error code retrieved | Embedding blurred the code | Add BM25 and fuse |
| Sentence vector changes with batch | Padding counted in the mean | Mask padding |
| Search misses the true neighbour | nprobe or ef_search too low | Raise it and re-measure recall |
| Tie in the fused list | RRF scores equal | Re-rank |
| User sees a chunk they may not read | Post-filtering | Pre-filter |
| Raw email sits in the store | Redaction after writing | Redact before writing |

## Where to go next

- Revision order: [Before you start](/docs/bits/conversational-ai/session-6/before-you-start), then chapters 1 to 6.
- Previous session: [Session 5 cheatsheet](/docs/bits/conversational-ai/session-5/cheatsheet).
- Next: retrieval-augmented generation (RAG) and chunking, in [Session 7](/docs/bits/conversational-ai/session-7/why-rag).
