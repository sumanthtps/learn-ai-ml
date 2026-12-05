---
id: bits-conv-s6-vector-search
title: "Vector search: exact cost, HNSW, IVF and product quantisation"
sidebar_label: "4 · Vector search"
sidebar_position: 4
slug: /bits/conversational-ai/session-6/vector-search
description: "Why exact nearest-neighbour search is too slow at ten million vectors, and how IVF partitions, HNSW layered graphs and product quantisation trade a little recall for a large speed-up."
tags: [bits, conversational-ai, embeddings, vector-search, hnsw, ivf]
---

import Infographic from '@site/src/components/Infographic';
import BitsHnswSearchLab from '@site/src/components/viz/BitsHnswSearchLab';
import BitsIvfProbeLab from '@site/src/components/viz/BitsIvfProbeLab';

**In one line.** Comparing a query with every stored vector costs too much at scale, so an index lets the query look at only the most promising candidates and accepts a small loss of recall.

:::tip Before you start
- You should know what an embedding is and how two embeddings are compared: see [Encoder models and embeddings](/docs/bits/conversational-ai/session-6/encoders-embeddings).
- You should know the cosine similarity formula: dot product divided by the product of the two lengths.
- You should know what a vector database is for: see [Short-term memory and long-term memory](/docs/bits/conversational-ai/session-6/memory-types).
- Reading time about 40 minutes, plus 15 minutes for the code and the two labs.
- After this chapter you can compute the cost of an exact scan, run the six-vector IVF example by hand, trace an HNSW search, and size a product-quantised index.
:::

:::note Source and status
- This chapter follows the class meeting of 5 December 2026 (the last part, on vector indexing) and pages 16 to 27 of the embeddings and vector databases deck.
- The class covered every page from 16 to 27: the cost of a linear scan, approximate nearest-neighbour search, the three index families, IVF with its numerical example, HNSW with its parameters, and product quantisation.
- Product quantisation was covered briefly in class. Its numerical examples were left out of the class on purpose. The page 27 figures are the deck's own.
- The class meeting had no quiz.
- The pictures are the deck's own pages, credited as the deck credits them (Johnson et al., 2019; Aumüller et al., 2020; Malkov and Yashunin, 2018; Jégou et al., 2011).
- Everything marked "Added for this site" is not from the class: the code, the two labs, the practice questions, and the measured numbers.
- All code was run with Python 3.12, numpy 2.5.5, scikit-learn 1.9.1, faiss-cpu 1.16.1 and hnswlib 0.8.0. The three papers the deck cites were not opened for these notes.
- The deck's figures for recall and speed (for example "95 to 99 percent recall" and "100 to 1000 times faster") are quoted as the deck gives them. They were not re-measured on the deck's data.
:::

## In 30 seconds

- A new employee asks the support bot how to reset a VPN token after an error.
- The answer is buried in ten million chunks of text, each stored as a list of 768 numbers.
- Comparing the question with all ten million lists takes billions of multiplications for every single question.
- An index is like a library's shelf labels: the librarian walks to the right shelf instead of reading every book.
- The price is that the right shelf is sometimes the wrong one, so the best match is occasionally missed.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Exact (linear) search | Compare the query with every stored vector | 10 million cosine computations per question |
| ANN (approximate nearest neighbour) | Search that checks few vectors and may miss the best | Look in 2 of 6 vectors |
| Recall | Share of the true nearest neighbours that the search returns | 9 of 10 true neighbours found: recall 0.9 |
| Centroid | The mean vector of a group | Mean of (1.0, 1.2) and (1.5, 0.8) is (1.25, 1.0) |
| nlist and nprobe (IVF) | Number of groups, and how many groups a query scans | nlist 3, nprobe 1 |
| Inverted list | The ids of the vectors in one group | C2 holds v3 and v4 |
| HNSW layer | A graph that holds only some of the vectors, used for long jumps | Layer 2 has 2 nodes, layer 0 has all 12 |
| M, ef_construction, ef_search | Links per node, build effort, query effort in HNSW | M 16, 200, 100 |
| Product quantisation (PQ) | Cut a vector into pieces and store a 1-byte code per piece | 512 bytes become 4 bytes |
| Codebook | The table of 256 typical piece values for one piece | One table per sub-vector |

## The big picture

<Infographic src="/img/bits-conv/s6-vsearch-three-strategies.png" alt="Three columns: graph-based with example HNSW, partition-based with example IVF, compression-based with example PQ, each with pros and cons" caption="Where to look: 1. Read the three headings left to right: graph, partition, compression. 2. Compare the pros (recall, balance, memory) with the cons (memory, training, recall). 3. The chapter follows the order IVF, HNSW, PQ." />

## The computational challenge

- **The situation.** A company's knowledge base has 10 million chunks. Each chunk is a 768-number embedding.
- **The task.** Return the top 10 chunks closest to the employee's question.
- **The cost of one comparison.** Two vectors of dimension d need d multiplications and about d additions, so d multiply-adds.
- **The cost of the whole scan.** Every stored vector is compared once.

<Infographic src="/img/bits-conv/s6-vsearch-linear-scan-cost.png" alt="Left: the problem of 10 million chunks of 768 numbers, a query vector matched against all encoded vectors drawn as red arrows; right: operations per query n times d equals 7,680,000,000 and 7.68 seconds at a billion operations per second" caption="Where to look: 1. Left: one query vector is matched to all the red arrows. 2. Right: n times d gives 7,680,000,000 multiply-adds. 3. Bottom right: 7.68 s per query, about 768 cores for 100 queries a second. Figure from the deck (Johnson et al., 2019)." />

Worked example, small numbers first.

1. A query is (2, 4) and a stored vector is (1, 3). The dimension is 2.
2. Dot product: 2 times 1 plus 4 times 3 = 14. That is 2 multiplications and 1 addition.
3. Lengths: the square root of (2 squared plus 4 squared) and the square root of (1 squared plus 3 squared). That is 4 more multiplications.
4. Divide the dot product by the product of the lengths. This is the cosine similarity.
5. Real embeddings have 384, 768 or 4,096 dimensions, so every step grows by that factor.
6. A stored database of 1,000 vectors of 384 numbers needs 1,000 of these comparisons for every question.

$$
\text{operations per query} = n \times d
$$

In words: the work of an exact search grows with the number of vectors and with the number of dimensions, and it repeats for every question.

- For n = 10,000,000 and d = 768, the total is 7,680,000,000 multiply-adds.
- At 1,000,000,000 operations per second on one core, one query takes 7.68 seconds.
- The cost is linear: ten times more documents means ten times more time.
- The question that follows: is there a way to reduce the search?

## What vector indexing is

- **Vector indexing** organises the vectors so that a query checks only the most promising candidates. It takes milliseconds instead of seconds.
- **The librarian analogy.** In a library, a librarian goes to the right shelf for a book. Without an index, you would have to check every table in the computer-science section.
- **The trade-off.** The deck quotes a small recall loss, typically 95 to 99 percent recall, for a search that is 100 to 1000 times faster.
- **ANN (approximate nearest-neighbour search)** has one core idea: shrink the search space for each query.
- It is slightly less exact than k-NN (the exact k nearest neighbours), but fast enough for real-time search, RAG and recommendation.

<Infographic src="/img/bits-conv/s6-vsearch-what-is-indexing-ann.png" alt="Three boxes: the definition of vector indexing, the librarian analogy, the trade-off of 95 to 99 percent recall for 100 to 1000 times faster; below, two arrow plots, kNN searches in this (all arrows dark) and ANN searches in this (only some arrows dark)" caption="Where to look: 1. Top three boxes: definition, analogy, trade-off. 2. Bottom left plot: k-NN looks at every arrow. 3. Bottom middle plot: ANN looks at only the dark ones. Figure from the deck (Johnson et al., 2019; Aumüller et al., 2020)." />

:::note Correction
- The deck's page 16 says the scan costs 7.68 seconds at 1,000,000,000 operations per second on one core. The words "per second, single core, two times per query" in the spoken version are a garble of that line.
- The deck marks the 1,000,000,000 operations per second as illustrative. The code below measures a real scan on this machine.
:::

## The three index families

- Under ANN there are three techniques.
  1. **Graph-based**, for example HNSW (hierarchical navigable small world).
  2. **Partition-based**, for example IVF (inverted file index).
  3. **Compression-based**, for example PQ (product quantisation).
- The class took the partition-based one first, so the chapter does too.

| Family | Idea | Pros | Cons |
| --- | --- | --- | --- |
| Graph (HNSW) | Nodes are vectors, edges join similar vectors | Recall above 95 percent, queries about O(log n), no training | High memory, slow build, deletes are hard |
| Partition (IVF) | Cluster the vectors, search only the relevant clusters | Balanced performance, works with compression, scalable | Needs k-means training, sensitive to nprobe |
| Compression (PQ) | Compress vectors, search the compressed form | 32 to 128 times less memory, billions of vectors | Lower recall, about 70 to 90 percent, needs training |

In words: HNSW buys speed with memory, IVF buys speed with a training step, and PQ buys memory with recall.

- **Reader question: is the embedding pipeline from the previous chapter the encoder side of the transformer?** Yes. It is the encoder-only model of the transformer: tokenisation, embeddings and the encoder layers. Nothing in this chapter changes it. This chapter only deals with searching the vectors it produces.

## IVF: partition the data

- IVF stands for **inverted file index**.
- Picture a set of vectors drawn as dots in two dimensions. Each dot is one vector (of some larger dimension in real life). The raw data set is unorganised.
- **The idea of a group mean.** Under ANN, find a cluster of vectors. The mean of all the vectors in the group becomes the group's representative vector.
- **Why this saves work.** A query is compared with the group representatives first. If it matches one group strongly, only that group's vectors are checked, not the others.

<Infographic src="/img/bits-conv/s6-vsearch-ivf-partition.png" alt="Top: a cloud of blue dots is partitioned into coloured cells; bottom: the same dots after k-means, coloured by cluster, with four large dots as centroids; right: three numbered steps run k-means, assign every vector to a centroid, build the inverted lists" caption="Where to look: 1. Left top: raw, unorganised vectors. 2. Left bottom: after k-means, one colour per cluster, big dots are centroids. 3. Right: the three build steps. Figure from the deck (Jégou et al., 2011; Johnson et al., 2019)." />

The build has three steps.

1. **Run k-means** on a representative sample of the data. k-means is an algorithm that groups vectors around a chosen number of centre points. The result is nlist centroids that define the cells (Voronoi cells: each cell holds the points closer to its centroid than to any other).
2. **Assign every vector to a centroid.** Each point goes to the nearest centroid, the one with the minimum Euclidean distance.
3. **Build the inverted lists.** For each centroid (C1, C2, C3, C4) store the ids of all vectors that belong to its cluster. Indexing is complete.

- In the class example there are four centroids, each with its own list of vectors.
- **nlist** is the number of k-means clusters, and so the number of inverted lists.

:::note Correction
- In the spoken version, "every centroid has N number of points, that is why nlist" suggests that nlist counts points per cluster. It does not.
- nlist is the number of clusters. The clusters have different sizes: in the code below one list has 160 vectors and the next has 124.
:::

## IVF: search

- A query vector arrives, for example (0.1, 0.5).
- **Step 1.** Compute the distance from the query to all nlist centroids only.
- **Step 2.** Select the nearest few cells. How many is set by **nprobe**, the number of clusters scanned per query.
  - nprobe = 3 searches the three nearest clusters.
  - nprobe = 2 searches the two nearest.
  - nprobe = 1 searches only the nearest one.
- **Step 3.** Scan the inverted lists of those cells only, with cosine or Euclidean distance.
- **Step 4.** Return the top k results, ranked by the similarity score.
- nprobe is a tunable parameter. Larger nprobe means better recall and a slower search.

<Infographic src="/img/bits-conv/s6-vsearch-ivf-search.png" alt="Left: a five-box flow from query vector, compare to centroids, select nprobe clusters, search inverted lists, return top-K; right: a query point with arrows to four centroids, then the same query with only one highlighted partition scanned; bottom: the definitions of nlist and nprobe" caption="Where to look: 1. Left column: the five search steps from top to bottom. 2. Right top: the query is compared with the four centroids. 3. Right bottom: only the chosen partition is scanned. 4. Bottom boxes: nlist, nprobe. Figure from the deck (Jégou et al., 2011; Johnson et al., 2019)." />

- **Rule of thumb for nlist** (deck): between 4 times the square root of n and 16 times the square root of n.
- **Reader question: does nlist grow with the number of documents?** Yes, roughly in proportion to the square root of n, as the rule of thumb says. A bigger collection needs more cells to keep each list short.

## IVF: the numerical example

- Setting: nlist = 3 clusters, nprobe = 1, 2D vectors.
- The class used Euclidean distance here, not cosine similarity. For an exam, use whichever distance the question gives.

Step 1: the data set and the learned centroids.

| ID | x1 | x2 | Cluster |
| --- | --- | --- | --- |
| v1 | 1.0 | 1.2 | C1 |
| v2 | 1.5 | 0.8 | C1 |
| v3 | 5.0 | 5.1 | C2 |
| v4 | 4.8 | 5.4 | C2 |
| v5 | 9.0 | 1.0 | C3 |
| v6 | 8.7 | 1.3 | C3 |

- A centroid is the mean of its members. C1 is the mean of (1.0, 1.2) and (1.5, 0.8): (1.25, 1.00). C2 is (4.90, 5.25). C3 is (8.85, 1.15).

Step 2: the query is q = (5.0, 5.0).

Step 3: Euclidean distances from the query to the three centroids.

| Centroid | Formula | Squared distance | Distance |
| --- | --- | --- | --- |
| C1 (1.25, 1.00) | (5 - 1.25)² + (5 - 1)² | 30.06 | 5.48 |
| C2 (4.90, 5.25) | (5 - 4.9)² + (5 - 5.25)² | 0.07 | 0.27 |
| C3 (8.85, 1.15) | (5 - 8.85)² + (5 - 1.15)² | 29.65 | 5.44 |

- In "5 - 1.25" the 5 is the query's first coordinate and 1.25 is the centroid's first coordinate. In "5 - 1" the second 5 is the query's second coordinate and 1 is the centroid's second coordinate.
- C2 is the smallest, 0.27. With nprobe = 1, only C2 is searched.

Step 4: search only C2. Compute the query's distance to the vectors in C2 only.

| Vector | Distance to q |
| --- | --- |
| v3 (5.0, 5.1) | 0.10 |
| v4 (4.8, 5.4) | 0.45 |

- Result: v3. The search scanned 2 of the 6 vectors.

<Infographic src="/img/bits-conv/s6-vsearch-ivf-numerical-example.png" alt="The IVF numerical example: a table of six vectors with their clusters, three learned centroids, the query q equals (5.0, 5.0), distances to the centroids 5.48, 0.27 and 5.44, and the search of C2 only with v3 at 0.10 and v4 at 0.45" caption="Where to look: 1. Left: the six vectors and the three centroids. 2. Top right: the query. 3. Middle right: C2 has the smallest distance, 0.27. 4. Bottom right: v3 at 0.10 wins after scanning two of six vectors. Figure from the deck (Jégou et al., 2011)." />

:::note Correction
- The spoken version says the work is "only for three vectors". Count it exactly: 3 centroid distances plus 2 vector distances is 5 distance computations, against 6 for a linear scan.
- With six vectors the saving is small. The point of the example is the method. The saving grows with n.
- The last row of the deck's step 4 table is partly hidden by the result bar on the slide. The distance 0.45 is recomputed in the code below.
:::

## IVF: the accuracy trade-off

- **What if nprobe = 1?** The speed is the best, but the search misses valid neighbours.
- **The problem.** The nearest vector may lie in an adjacent cluster. With nprobe = 1 that cluster is never scanned.
- Picture it: the query sits near the boundary between two cells. Its nearest centroid is C2, but the true nearest vector is a point in C4, just across the line.
- The algorithm only checks the vectors in the chosen cell. A closer vector in the next cell is omitted.
- **The fix.** Raise nprobe. The deck says that nprobe about 10 often gives above 90 percent recall.
- **At the other end.** If nprobe equals nlist, every list is scanned. The search becomes a normal linear search with exact recall.
- **Reader question: is nprobe = 1 the same as searching everything?** No. nprobe = nlist is the full search. nprobe = 1 is the fastest and has the lowest recall.

| nprobe | Speed | Recall | Name |
| --- | --- | --- | --- |
| 1 | highest | lowest | fastest |
| about 10 | middle | about 90 percent | balanced |
| nlist | lowest | exact | exact k-NN |

$$
\text{cost} \approx O\!\left(nlist \cdot d + nprobe \cdot \frac{n}{nlist} \cdot d\right)
$$

In words: the first term is the distances to all centroids, and the second is the vectors inside the probed cells (each cell holds about n divided by nlist vectors).

<Infographic src="/img/bits-conv/s6-vsearch-ivf-nprobe-tradeoff.png" alt="A blue query dot at the border of a yellow cell with a pink true neighbour just across the border in the next cell; three bars for nprobe 1, about 10 and nlist showing speed falling and recall rising; three boxes: the problem, the fix and why we accept it" caption="Where to look: 1. Top left: the blue query and the pink true neighbour on the wrong side of the boundary. 2. Bottom left: speed bars fall and recall bars rise as nprobe grows. 3. Right: problem, fix, and the cost formula. Figure from the deck (Jégou et al., 2011)." />

- **Summary of IVF.** Pros: balanced performance, works with compression, scalable. Cons: k-means has to be run first, and the recall is sensitive to nprobe.

## HNSW: the idea

- HNSW stands for hierarchical navigable small world. It builds a navigable graph: nodes are vectors, edges connect similar vectors.
- **The road-trip analogy.** Driving from Bangalore to Chennai, you know the destination address but not its location on the map.
  1. You leave the colony and join the highway.
  2. On the highway there are few points, with long gaps between the cities.
  3. Near Chennai you leave the highway for the city, then the area, then the colony, then the street.
  4. The map gets closer and closer.
- You do not search for the street from home. You take the highway first.
- HNSW is a layered graph, searched greedily from the top layer down. Greedy means: always move to the neighbour that is closest to the query, and stop when none is closer.
- **Layers.** The top layer has only the main points, like the highways. The next layer is like areas. The bottom layer, layer 0, has every vector, like streets. All of it is navigable.

:::note Correction
- The spoken version numbers the layers in a confusing order ("layer one is highway, layer 2 hierarchical"). In HNSW the highest-numbered layer is the sparsest. Layer 0 holds all the vectors.
- The deck's page 19 adds that the picture says "random" but the entry point is fixed: it is the top-layer node. Only the levels of the nodes are random.
:::

## HNSW: the search walk-through

- First the graph has to be built layer by layer. Then a search begins at the fixed entry point on the top layer.

**Step 1: the top layer.**

- The query arrives. Layer 2 has only two nodes, so the search computes the similarity with node 1 and node 2.
- The query is closer to node 2. There are no more nodes to try on this layer.
- It drops from node 2 to the layer below.

<Infographic src="/img/bits-conv/s6-vsearch-hnsw-walk-1.png" alt="Two copies of a three-layer stack: layer 2 with two nodes, layer 1 with five nodes, layer 0 with many nodes; a red square marks the query; the right copy shows the search beginning at entry point 1 on the highest layer" caption="Where to look: 1. Left stack: the goal is to find the closest point to the red square without checking all. 2. Right stack: the search starts at node 1 in the top layer. Figure from the deck (Malkov and Yashunin, 2018)." />

**Step 2: layer 1.**

- After finding the closest point (2) on layer 2, drop down to layer 1.
- Run a greedy search on layer 1. Node 2 has neighbours 3 and 4, and 4 is closer to the query. Move to node 4.
- No other node is closer, so this layer is finished. Drop to layer 0.

<Infographic src="/img/bits-conv/s6-vsearch-hnsw-walk-2.png" alt="Left: the three-layer stack with node 2 highlighted in layer 2 and the arrow dropping to layer 1; right: the greedy search in layer 1 moving from node 2 to node 4 which is closer to the red query square" caption="Where to look: 1. Left: closest point 2 found on layer 2, drop down. 2. Right: on layer 1 the search moves to node 4, which is closer. Figure from the deck (Malkov and Yashunin, 2018)." />

**Step 3: layer 0.**

- On the ground floor, layer 0, a final search shows that node 7 is closest. Node 7 is connected to node 4 by a graph edge.
- No more layers remain. The answer is node 7.

<Infographic src="/img/bits-conv/s6-vsearch-hnsw-walk-3.png" alt="The three-layer stack with the final search on layer 0 ending at node 7; below, brute force O of N compares a query with every point in a circle while HNSW O of log N passes through three layers" caption="Where to look: 1. Top: node 7 is the closest on layer 0. 2. Bottom left: brute force compares the query with everything, O(N). 3. Bottom right: HNSW uses the layers, O(log N). Figure from the deck (Malkov and Yashunin, 2018)." />

- The path was node 2 on layer 2, node 4 on layer 1, node 7 on layer 0.
- There are 12 nodes in the example. The search made 3 moves (hops).
- The claim: instead of computing the similarity with all N nodes, HNSW computes about log N of them.
- Check with numbers: log base 2 of 8 is 3, log base 2 of 1,000 is about 10, and for 10 million it is about 23.
- The complexity trade-off is drastically reduced: brute force is O(N) and HNSW is O(log N).

:::note Correction
- The three steps are three hops, not three distance computations. At each node the search also measures the distance to the node's neighbours. The code below counts both: 3 hops and 9 distance computations on this size of graph.
- With only 12 nodes the saving is small (9 against 12). The logarithm wins on large collections.
- Also, 12 nodes is not 8, so "log of 12 is 3" is only a rough match: log base 2 of 12 is about 3.6.
:::

- **Reader question: do more layers add overhead?** Yes. More layers mean more to build and store. That overhead is the cost of the fast search, and it is controlled by the tuning parameters in the next section.

## HNSW: parameters and memory

- **M, connections per node.** Every node can link to at most M other nodes. Typical values are 16 to 64.
  - M = 16: less memory and a faster build, but lower recall.
  - M = 64: more memory and better recall, but slower inserts and slower search.
  - Default: M = 16 for most cases.
- **ef_construction.** How many candidate nodes the build compares when linking a new node. Typical range 100 to 200.
  - Lower (100): faster build, a lower-quality index.
  - Higher (200 and above): slower build, better index quality, higher recall.
  - Default: 200.
- **ef_search.** How many candidates a query keeps while searching. Typical range 50 to 500.
  - If a query may compare only 3 nodes, it can miss the best one. A larger value looks at more.
  - ef = 50: fast, about 90 percent recall (the deck).
  - ef = 100: balanced.
  - ef = 500: slow, 99 percent recall (the deck).
  - Typical: 100 to 200.
- **Pro tip from the deck.** Start with M = 16, ef_construction = 200 and ef_search = 100. Then tune ef_search for latency against recall.
- **Memory.** About n times (4 d plus 8 M) bytes: the vector itself (4 bytes per number) plus the links.

$$
\text{memory} \approx n\,(4d + 8M)\ \text{bytes}
$$

In words: each vector costs 4 bytes per dimension plus about 8 bytes per link.

- For 1 million vectors of 768 numbers with M = 16 this is 3.2 GB (computed below).

<Infographic src="/img/bits-conv/s6-vsearch-hnsw-parameters.png" alt="Three cards: M connections per layer with 16 to 64 and default 16; ef_construction with 100 to 200 and default 200; ef_search with 50 to 500 and typical 100 to 200; below, a pro tip and the memory formula n times (4d plus 8M) bytes" caption="Where to look: 1. Three cards, one per parameter, each with lower and higher settings. 2. The boxes at the bottom give the default for each. 3. The footer line gives the memory formula and the 3.2 GB example. Figure from the deck (Malkov and Yashunin, 2018)." />

- **Summary of HNSW.** Pros: recall above 95 percent, queries about O(log n), no training. Cons: high memory, slow build, deletes are hard.

## Product quantisation

- PQ is another approximate nearest-neighbour method. It compresses the vectors.
- **Why it is needed.** Each number in a vector takes 4 bytes. A long vector takes a lot of space, and all those multiplications take time.
- **The method, with a small example.**
  1. Take a vector of 128 dimensions.
  2. Split it into M sub-vectors. Here M = 4, so four sub-vectors of 32 numbers each.
  3. Each sub-vector gets replaced by a 1-byte id (8 bits, so 256 possible ids). The id names the nearest of 256 typical sub-vector values.
  4. A **codebook** holds those 256 typical values (centroids, found by k-means) for each of the four positions.
- The vector is now stored as 4 ids of 1 byte each. Searching works on these ids.
- **Memory arithmetic from the deck.** A 128-dimension float32 vector is 128 times 4 = 512 bytes. As 4 codes it is 4 bytes. That is 128 times smaller.
- **Search.** Distances come from pre-computed lookup tables (ADC, asymmetric distance computation: the query stays uncompressed, the stored vector is a code). This enables billion-scale search in RAM.
- **When to use it.** When memory is the bottleneck and 90 to 95 percent recall is acceptable.
- **In practice.** Most systems use a hybrid, IVF with PQ (IVF-PQ): IVF narrows the candidates and PQ makes each one cheap to store and compare.
- The numerical examples for PQ were left out of the class. Only the idea and the arithmetic above are in scope.

<Infographic src="/img/bits-conv/s6-vsearch-pq-split.png" alt="A purple box original vector of 128 dimensions is split into four boxes Sub 1 to Sub 4, each of 32 dimensions; below, a note that each sub-vector is replaced by the one-byte id of its nearest centroid with k equals 256, and a box giving the memory 512 bytes to 4 bytes" caption="Where to look: 1. Left: one 128-dimension vector. 2. Middle: four 32-dimension sub-vectors. 3. Under the boxes: each one becomes a 1-byte id from a 256-entry codebook. 4. Bottom box: 512 bytes become 4 bytes. Figure from the deck (Jégou et al., 2011)." />

:::note Correction
- The spoken version says "the vector embedding is 40 dimensions" and gives a small example vector with four values. The deck's example is 128 dimensions split into four pieces of 32.
- A plain float32 number takes 4 bytes. That is the "4 bytes" in the spoken version.
:::

- **Summary of PQ.** Pros: 32 to 128 times less memory, billions of vectors. Cons: lower recall, about 70 to 90 percent, and it needs training.
- **What comes next in the course.** TF-IDF, then an improved version called BM25, then hybrid search, then RAG. The similarity-search notebook was shared for hands-on practice.

## Code you can run

All blocks are self-contained. The stages follow the order of the chapter: cost, IVF by hand, IVF at scale, HNSW, then PQ.

### Stage 1: the arithmetic of the formulas

First we turn the chapter's formulas into numbers, so every later claim has a printed value to compare with.

```python
import math

d = 768
for n in (1_000, 100_000, 10_000_000):
    print(f"n={n:>10,}  linear {n * d:>14,}  log2(n) {math.log2(n):6.2f}")

n, M = 1_000_000, 16
print("HNSW memory bytes:", n * (4 * d + 8 * M), "=", round(n * (4 * d + 8 * M) / 1e9, 2), "GB")

n = 10_000_000
print("nlist range:", round(4 * math.sqrt(n)), "to", round(16 * math.sqrt(n)))
for nlist in (12649, 50596):
    for nprobe in (1, 10):
        cost = nlist * d + nprobe * (n / nlist) * d
        print("nlist", nlist, "nprobe", nprobe, "multiply-adds", f"{cost:,.0f}", "share of linear", round(cost / (n * d), 4))
```

Reading the output:

```text
n=     1,000  linear        768,000  log2(n)   9.97
n=   100,000  linear     76,800,000  log2(n)  16.61
n=10,000,000  linear  7,680,000,000  log2(n)  23.25
HNSW memory bytes: 3200000000 = 3.2 GB
nlist range: 12649 to 50596
nlist 12649 nprobe 1 multiply-adds 10,321,595 share of linear 0.0013
nlist 12649 nprobe 10 multiply-adds 15,786,058 share of linear 0.0021
nlist 50596 nprobe 1 multiply-adds 39,009,519 share of linear 0.0051
nlist 50596 nprobe 10 multiply-adds 40,375,635 share of linear 0.0053
```

- The linear cost for 10 million vectors is 7,680,000,000, as in the deck. The logarithm of 10 million is only about 23.25.
- The 1-million-vector HNSW index needs 3,200,000,000 bytes, which is 3.2 GB, as in the deck.
- nlist from the rule of thumb is 12,649 to 50,596 for 10 million vectors.
- With nlist 12,649 and nprobe 1, IVF needs 10,321,595 multiply-adds, which is 0.13 percent of the linear scan.
- Surprise: with nlist 50,596 the cost is higher (39,009,519 for nprobe 1). The first term, comparing with all centroids, now dominates.
- nprobe barely matters at that size: nprobe 10 costs 40,375,635. The centroid scan is the bottleneck.

Line by line:

- `n * (4 * d + 8 * M)` is the deck's memory formula.
- `nlist * d + nprobe * (n / nlist) * d` is the deck's IVF cost: centroids plus the probed lists.

### Stage 2: measure one real linear scan

Now we time an actual exact scan, to see how far the illustrative 1,000,000,000 operations per second is from this machine.

```python
import time
import numpy as np

n, d = 10_000_000, 768
ops = n * d
print("multiply-adds per query:", f"{ops:,}")
print("seconds at 1e9 per second:", ops / 1e9)
print("cores for 100 queries per second:", round(100 * ops / 1e9))

rng = np.random.default_rng(0)
base = rng.standard_normal((200_000, d)).astype(np.float32)
query = rng.standard_normal(d).astype(np.float32)
best = 1e9
for _ in range(3):
    start = time.perf_counter()
    scores = base @ query
    top = np.argpartition(-scores, 10)[:10]
    best = min(best, time.perf_counter() - start)
print("measured scan of", base.shape[0], "vectors:", round(best * 1000, 1), "ms")
print("scaled to 10 million:", round(best * 50, 2), "s")
```

Reading the output:

```text
multiply-adds per query: 7,680,000,000
seconds at 1e9 per second: 7.68
cores for 100 queries per second: 768
measured scan of 200000 vectors: 6.9 ms
scaled to 10 million: 0.35 s
```

- The first three lines repeat the deck's numbers.
- One scan of 200,000 vectors took about 7 milliseconds on this machine, which scales to about 0.35 seconds for 10 million vectors.
- That is 20 times faster than the deck's illustrative 7.68 seconds. A modern processor uses vector instructions and several cores for the matrix product.
- The conclusion does not change: 0.35 seconds per query is still too slow for 100 queries per second on one machine without index. Times differ on every machine and from run to run.
- A wrong setup would show a first run far slower than the later runs. The first pass loads the 614 MB array into memory, so the code keeps the best of three.

Line by line:

- `base @ query` is the whole exact scan: one matrix-vector product gives all n dot products.
- `np.argpartition(-scores, 10)[:10]` picks the 10 best without sorting everything.
- The scale factor 50 is 10,000,000 divided by 200,000.

### Stage 3: IVF by hand, the six-vector example

Next we reproduce the deck's numbers exactly: the centroids, the distances to them, and the result.

```python
import numpy as np

vectors = {
    "v1": (1.0, 1.2), "v2": (1.5, 0.8),
    "v3": (5.0, 5.1), "v4": (4.8, 5.4),
    "v5": (9.0, 1.0), "v6": (8.7, 1.3),
}
cluster_of = {"v1": "C1", "v2": "C1", "v3": "C2", "v4": "C2", "v5": "C3", "v6": "C3"}

centroids = {}
for c in ["C1", "C2", "C3"]:
    members = np.array([vectors[v] for v in vectors if cluster_of[v] == c])
    centroids[c] = members.mean(axis=0)
    print(c, centroids[c])

q = np.array([5.0, 5.0])
d2 = {c: float(((q - m) ** 2).sum()) for c, m in centroids.items()}
for c in d2:
    print(c, "dist2", round(d2[c], 4), "dist", round(d2[c] ** 0.5, 2))

nprobe = 1
chosen = sorted(d2, key=d2.get)[:nprobe]
print("clusters searched:", chosen)

scanned = {v: float(np.linalg.norm(q - np.array(p))) for v, p in vectors.items() if cluster_of[v] in chosen}
for v, dist in scanned.items():
    print(v, round(dist, 2))
print("answer:", min(scanned, key=scanned.get))
print("distance computations:", len(centroids), "+", len(scanned), "=", len(centroids) + len(scanned), "against", len(vectors))
```

Reading the output:

```text
C1 [1.25 1.  ]
C2 [4.9  5.25]
C3 [8.85 1.15]
C1 dist2 30.0625 dist 5.48
C2 dist2 0.0725 dist 0.27
C3 dist2 29.645 dist 5.44
clusters searched: ['C2']
v3 0.1
v4 0.45
answer: v3
distance computations: 3 + 2 = 5 against 6
```

- The centroids equal the deck's: (1.25, 1.00), (4.90, 5.25) and (8.85, 1.15).
- The squared distances are 30.0625, 0.0725 and 29.645. The distances are 5.48, 0.27 and 5.44.
- Only C2 is searched. v3 is at 0.1 and v4 at 0.45. The answer is v3.
- The count is 3 + 2 = 5 distance computations against 6.

Line by line:

- `centroids[c] = members.mean(axis=0)` is the "centroid is the mean of its members" rule.
- `sorted(d2, key=d2.get)[:nprobe]` is the "pick the nprobe nearest cells" step.

### Stage 4: when the answer is next door

Now we add one idea: a query near a cell boundary, to see the miss and the repair by raising nprobe.

```python
import numpy as np

points = np.array([(1.0, 1.2), (1.5, 0.8), (5.0, 5.1), (4.8, 5.4), (9.0, 1.0), (8.7, 1.3)])
labels = np.array([0, 0, 1, 1, 2, 2])
centroids = np.array([(1.25, 1.0), (4.9, 5.25), (8.85, 1.15)])

def ivf(q, nprobe):
    order = np.argsort(((centroids - q) ** 2).sum(axis=1))[:nprobe]
    cand = np.where(np.isin(labels, order))[0]
    best = cand[np.argmin(((points[cand] - q) ** 2).sum(axis=1))]
    return best, len(cand), order

for q in ([5.0, 5.0], [1.5, 4.5]):
    q = np.array(q)
    exact = int(np.argmin(((points - q) ** 2).sum(axis=1)))
    print("query", q, "exact answer v%d" % (exact + 1), "distance", round(float(np.linalg.norm(points[exact] - q)), 2))
    print("centroid distances", np.round(np.sqrt(((centroids - q) ** 2).sum(axis=1)), 2))
    for nprobe in (1, 2, 3):
        best, scanned, order = ivf(q, nprobe)
        print("  nprobe", nprobe, "cells", (order + 1).tolist(), "scanned", scanned, "answer v%d" % (best + 1), "distance", round(float(np.linalg.norm(points[best] - q)), 2))
```

Reading the output:

```text
query [5. 5.] exact answer v3 distance 0.1
centroid distances [5.48 0.27 5.44]
  nprobe 1 cells [2] scanned 2 answer v3 distance 0.1
  nprobe 2 cells [2, 3] scanned 4 answer v3 distance 0.1
  nprobe 3 cells [2, 3, 1] scanned 6 answer v3 distance 0.1
query [1.5 4.5] exact answer v1 distance 3.34
centroid distances [3.51 3.48 8.08]
  nprobe 1 cells [2] scanned 2 answer v4 distance 3.42
  nprobe 2 cells [2, 1] scanned 4 answer v1 distance 3.34
  nprobe 3 cells [2, 1, 3] scanned 6 answer v1 distance 3.34
```

- Query (5, 5) is found correctly with every nprobe.
- Query (1.5, 4.5) is almost equally far from C2 (3.48) and C1 (3.51), so it sits near a boundary.
- With nprobe 1 only C2 is scanned. The answer is v4 at 3.42, but the true nearest is v1 at 3.34.
- With nprobe 2 the answer is v1, as exact search gives.
- The miss is small here because the example has only six points. The next stage shows a bigger effect.

Line by line:

- `np.isin(labels, order)` selects the members of the probed cells, which is the inverted-list lookup.
- `exact` is computed over all six vectors, so the miss is visible by comparing the two answers.

### Stage 5: IVF at scale, recall against nprobe

Here we build the index with k-means on 20,000 vectors and measure recall for each nprobe, on two kinds of data.

```python
import numpy as np
from sklearn.cluster import KMeans

d, n, nlist = 32, 20_000, 64

def make(kind):
    rng = np.random.default_rng(7)
    centres = rng.standard_normal((40, d)) * 3
    if kind == "clustered":
        base = centres[rng.integers(0, 40, n)] + rng.standard_normal((n, d))
        queries = centres[rng.integers(0, 40, 200)] + rng.standard_normal((200, d))
    else:
        base = rng.standard_normal((n, d))
        queries = rng.standard_normal((200, d))
    return base.astype(np.float32), queries.astype(np.float32)

def run(kind):
    base, queries = make(kind)
    km = KMeans(n_clusters=nlist, n_init=1, random_state=0).fit(base)
    lists = [np.where(km.labels_ == c)[0] for c in range(nlist)]
    truth = [set(np.argsort(((base - q) ** 2).sum(axis=1))[:10]) for q in queries]
    print(kind)
    for nprobe in [1, 2, 4, 8, 16, 64]:
        hits, scanned = 0, 0
        for q, t in zip(queries, truth):
            near = np.argsort(((km.cluster_centers_ - q) ** 2).sum(axis=1))[:nprobe]
            cand = np.concatenate([lists[c] for c in near])
            found = set(cand[np.argsort(((base[cand] - q) ** 2).sum(axis=1))[:10]])
            hits += len(found & t)
            scanned += len(cand)
        print("  nprobe", nprobe, "recall@10", round(hits / 2000, 3), "scanned", round(scanned / 200), "of", n)

run("clustered")
run("no structure")
```

Reading the output:

```text
clustered
  nprobe 1 recall@10 0.827 scanned 376 of 20000
  nprobe 2 recall@10 0.991 scanned 648 of 20000
  nprobe 4 recall@10 1.0 scanned 1255 of 20000
  nprobe 8 recall@10 1.0 scanned 2515 of 20000
  nprobe 16 recall@10 1.0 scanned 4987 of 20000
  nprobe 64 recall@10 1.0 scanned 20000 of 20000
no structure
  nprobe 1 recall@10 0.156 scanned 311 of 20000
  nprobe 2 recall@10 0.258 scanned 624 of 20000
  nprobe 4 recall@10 0.406 scanned 1252 of 20000
  nprobe 8 recall@10 0.6 scanned 2509 of 20000
  nprobe 16 recall@10 0.805 scanned 5010 of 20000
  nprobe 64 recall@10 1.0 scanned 20000 of 20000
```

- On clustered data, nprobe 1 gives recall 0.827 while scanning 376 of 20,000 vectors. nprobe 2 gives 0.991, and nprobe 4 gives 1.0.
- On data with no cluster structure, nprobe 1 gives only 0.156.
- Even at nprobe 16, about a quarter of the index (5,010 of 20,000 vectors), recall is 0.805. Full recall returns only at nprobe 64 = nlist, which is the linear scan.
- The deck says nprobe about 10 often gives above 90 percent recall. That is true for clustered data and false for this unstructured data. Test on your own embeddings.
- Real text embeddings are clustered, but how strongly depends on the model and the documents. This was not tested here.

Line by line:

- `KMeans(n_clusters=nlist, n_init=1, random_state=0)` learns the centroids once.
- `lists` is the inverted file: for each centroid, the ids of its vectors.
- `np.argsort(...)[:nprobe]` picks the nearest cells. `np.concatenate` joins their lists.
- `len(found & t)` counts the true top-10 vectors that the index found.

### Stage 6: the same index in a library

Now we check against faiss, a standard library with the same IVF design, to make sure the hand-made numbers are of the right size.

```python
import time
import faiss
import numpy as np

d, n, nlist = 32, 20_000, 64
rng = np.random.default_rng(7)
centres = rng.standard_normal((40, d)) * 3
base = (centres[rng.integers(0, 40, n)] + rng.standard_normal((n, d))).astype(np.float32)
queries = (centres[rng.integers(0, 40, 200)] + rng.standard_normal((200, d))).astype(np.float32)

flat = faiss.IndexFlatL2(d)
flat.add(base)
_, truth = flat.search(queries, 10)

quantizer = faiss.IndexFlatL2(d)
ivf = faiss.IndexIVFFlat(quantizer, d, nlist)
ivf.train(base)
ivf.add(base)
print("vectors per list:", ivf.invlists.list_size(0), ivf.invlists.list_size(1), "...")

for nprobe in [1, 2, 4, 16, 64]:
    ivf.nprobe = nprobe
    _, found = ivf.search(queries, 10)
    recall = np.mean([len(set(f) & set(t)) / 10 for f, t in zip(found, truth)])
    print("nprobe", nprobe, "recall@10", round(float(recall), 3))
```

Reading the output:

```text
vectors per list: 160 124 ...
nprobe 1 recall@10 0.814
nprobe 2 recall@10 0.968
nprobe 4 recall@10 1.0
nprobe 16 recall@10 1.0
nprobe 64 recall@10 1.0
```

- faiss gives recall 0.814 at nprobe 1 and 0.968 at nprobe 2, close to the 0.827 and 0.991 above.
- The numbers differ a little because faiss trains its own k-means.
- The first two lists hold 160 and 124 vectors, so list sizes differ, as the correction note says.

Line by line:

- `IndexIVFFlat(quantizer, d, nlist)` is IVF with uncompressed vectors. The quantizer is the index that finds the nearest centroids.
- `ivf.train(base)` runs the k-means step. `ivf.add(base)` fills the inverted lists.
- `ivf.nprobe` is set before each search.

### Stage 7: a tiny HNSW by hand

Now we build a three-layer graph on the 12 points, walk it, and count both hops and distance computations.

```python
import numpy as np

points = {
    1: (1.5, 6.5), 2: (8.5, 6.0), 3: (7.5, 2.0), 4: (6.0, 5.0),
    5: (3.0, 4.5), 6: (8.5, 0.8), 7: (5.2, 4.2), 8: (4.6, 5.2),
    9: (3.5, 2.0), 10: (1.5, 3.0), 11: (2.0, 8.5), 12: (9.0, 8.5),
}
layers = {2: [1, 2], 1: [1, 2, 3, 4, 5], 0: list(range(1, 13))}
M = 2

def dist(a, b):
    return float(np.hypot(points[a][0] - b[0], points[a][1] - b[1]))

def build(nodes, m):
    adj = {u: set() for u in nodes}
    for u in nodes:
        others = sorted((v for v in nodes if v != u), key=lambda v: dist(v, points[u]))
        for v in others[:m]:
            adj[u].add(v)
            adj[v].add(u)
    return adj

graph = {lv: build(nodes, M) for lv, nodes in layers.items()}

def search(q, entry=1):
    seen, cur, path = {}, entry, []
    for lv in (2, 1, 0):
        seen.setdefault(cur, dist(cur, q))
        while True:
            best = cur
            for v in sorted(graph[lv][cur]):
                seen.setdefault(v, dist(v, q))
                if seen[v] < seen[best]:
                    best = v
            if best == cur:
                break
            cur = best
            path.append((lv, cur))
        print("layer", lv, "ends at", cur)
    return cur, path, len(seen)

q = (5.0, 4.0)
found, path, computed = search(q)
true = min(points, key=lambda v: dist(v, q))
print("path", path)
print("answer", found, "true nearest", true, "distance computations", computed, "against linear", len(points))
```

Reading the output:

```text
layer 2 ends at 2
layer 1 ends at 4
layer 0 ends at 7
path [(2, 2), (1, 4), (0, 7)]
answer 7 true nearest 7 distance computations 9 against linear 12
```

- The search ends layer 2 at node 2, layer 1 at node 4 and layer 0 at node 7, the same path as the walk-through.
- There are 3 hops and 9 distance computations, against 12 for a linear scan.
- The answer, node 7, is the true nearest node.

Line by line:

- `build` links every node to its M nearest nodes inside that layer, in both directions.
- `seen` is a cache of distances. Its size is the number of distance computations.
- The `while True` loop is the greedy step: stay on a layer until no neighbour is closer.
- `layers[2]` and `layers[1]` are subsets of `layers[0]`, so the node reached on one layer is also a node on the next one down.

### Stage 8: when greedy search fails

Now we add a sweep over 100 query points and vary M and the start layer, to see what the layers and the links buy.

```python
import numpy as np

points = {
    1: (1.5, 6.5), 2: (8.5, 6.0), 3: (7.5, 2.0), 4: (6.0, 5.0),
    5: (3.0, 4.5), 6: (8.5, 0.8), 7: (5.2, 4.2), 8: (4.6, 5.2),
    9: (3.5, 2.0), 10: (1.5, 3.0), 11: (2.0, 8.5), 12: (9.0, 8.5),
}
layers = {2: [1, 2], 1: [1, 2, 3, 4, 5], 0: list(range(1, 13))}

def dist(a, b):
    return float(np.hypot(points[a][0] - b[0], points[a][1] - b[1]))

def build(nodes, m):
    adj = {u: set() for u in nodes}
    for u in nodes:
        others = sorted((v for v in nodes if v != u), key=lambda v: dist(v, points[u]))
        for v in others[:m]:
            adj[u].add(v)
            adj[v].add(u)
    return adj

def search(graph, q, top_layer):
    seen, cur, hops = {}, 1, 0
    for lv in range(top_layer, -1, -1):
        seen.setdefault(cur, dist(cur, q))
        while True:
            best = cur
            for v in sorted(graph[lv][cur]):
                seen.setdefault(v, dist(v, q))
                if seen[v] < seen[best]:
                    best = v
            if best == cur:
                break
            cur, hops = best, hops + 1
    return cur, hops, len(seen)

grid = [(x, y) for x in np.arange(0.5, 10, 1.0) for y in np.arange(0.5, 10, 1.0)]
for top in (2, 0):
    for m in (1, 2, 3, 4):
        graph = {lv: build(nodes, m) for lv, nodes in layers.items()}
        right = hops = comps = 0
        for q in grid:
            ans, h, c = search(graph, q, top)
            right += ans == min(points, key=lambda v: dist(v, q))
            hops += h
            comps += c
        print("start layer", top, "M", m, "exact", right, "of", len(grid), "mean hops", round(hops / len(grid), 2), "mean distance computations", round(comps / len(grid), 2))
```

Reading the output:

```text
start layer 2 M 1 exact 82 of 100 mean hops 1.67 mean distance computations 4.74
start layer 2 M 2 exact 97 of 100 mean hops 1.67 mean distance computations 6.49
start layer 2 M 3 exact 98 of 100 mean hops 1.7 mean distance computations 8.3
start layer 2 M 4 exact 100 of 100 mean hops 1.68 mean distance computations 9.12
start layer 0 M 1 exact 20 of 100 mean hops 0.32 mean distance computations 2.0
start layer 0 M 2 exact 69 of 100 mean hops 1.95 mean distance computations 6.17
start layer 0 M 3 exact 94 of 100 mean hops 1.72 mean distance computations 8.25
start layer 0 M 4 exact 89 of 100 mean hops 1.58 mean distance computations 8.95
```

- With all layers and M 2, the answer is exact for 97 of 100 queries. With M 4 it is exact for all 100.
- With M 1 each node has about one link, and greedy search gets stuck: exact only 82 times.
- Starting on layer 0 only, M 2 is exact for just 69 of 100 queries.
- Mean distance computations are 6.49 with the layers and 6.17 without, on 12 nodes. The layers do not save work at this size. They give a better starting point, and the saving shows at scale.
- Surprise: with layer 0 only, M 3 gives 94 and M 4 gives 89. More links did not always help a greedy walk that starts from a fixed node. Search quality is not monotone in M on a graph this small.

Line by line:

- `search(graph, q, top_layer)` with `top_layer = 0` skips the upper layers and starts on layer 0 at node 1.
- `grid` is 100 query points, one in each unit square.

### Stage 9: HNSW on 20,000 vectors

Now we use faiss to build a real HNSW graph and measure recall and the number of distance computations for several ef_search values.

```python
import faiss
import numpy as np

d, n = 32, 20_000
rng = np.random.default_rng(7)
centres = rng.standard_normal((40, d)) * 3
base = (centres[rng.integers(0, 40, n)] + rng.standard_normal((n, d))).astype(np.float32)
queries = (centres[rng.integers(0, 40, 200)] + rng.standard_normal((200, d))).astype(np.float32)

flat = faiss.IndexFlatL2(d)
flat.add(base)
_, truth = flat.search(queries, 10)

for M in (4, 16):
    index = faiss.IndexHNSWFlat(d, M)
    index.hnsw.efConstruction = 200
    index.add(base)
    print("M", M, "levels", index.hnsw.max_level)
    for ef in (10, 20, 50, 100, 200):
        index.hnsw.efSearch = ef
        faiss.cvar.hnsw_stats.reset()
        _, found = index.search(queries, 10)
        recall = np.mean([len(set(f) & set(t)) / 10 for f, t in zip(found, truth)])
        ndis = faiss.cvar.hnsw_stats.ndis / len(queries)
        print("  ef_search", ef, "recall@10", round(float(recall), 3), "distance computations per query", round(ndis), "against", n)
```

Reading the output:

```text
M 4 levels 7
  ef_search 10 recall@10 0.47 distance computations per query 111 against 20000
  ef_search 20 recall@10 0.63 distance computations per query 158 against 20000
  ef_search 50 recall@10 0.855 distance computations per query 274 against 20000
  ef_search 100 recall@10 0.921 distance computations per query 385 against 20000
  ef_search 200 recall@10 0.968 distance computations per query 516 against 20000
M 16 levels 3
  ef_search 10 recall@10 0.886 distance computations per query 241 against 20000
  ef_search 20 recall@10 0.97 distance computations per query 329 against 20000
  ef_search 50 recall@10 0.998 distance computations per query 475 against 20000
  ef_search 100 recall@10 1.0 distance computations per query 572 against 20000
  ef_search 200 recall@10 1.0 distance computations per query 648 against 20000
```

- With M 16, ef_search 10 gives recall 0.886 with 241 distance computations per query, against 20,000 for a linear scan.
- ef_search 50 gives 0.998 with 475 computations. ef_search 100 gives 1.0 with 572.
- With M 4 the same ef_search values give lower recall (0.47 at 10, 0.855 at 50), and 0.968 only at 200.
- The deck says ef 50 gives about 90 percent recall and ef 500 gives 99 percent. Here ef 50 gives 0.998 at M 16 and 0.855 at M 4, so the recall depends on M and on the data.
- A smaller graph with M 4 has 7 levels. M 16 has 3 levels.
- At 20,000 vectors the HNSW search computes about 35 times fewer distances than a linear scan (572 against 20,000). The deck's 100 to 1000 times applies to much larger collections. It was not measured here.

Line by line:

- `faiss.cvar.hnsw_stats.ndis` counts the distance computations. The code resets it before each search batch.
- `index.hnsw.efSearch` is ef_search. `efConstruction` is set before `add`.

### Stage 10: the same graph in hnswlib

One more check, with a second library, to see that the picture does not depend on one implementation.

```python
import hnswlib
import numpy as np

d, n = 32, 20_000
rng = np.random.default_rng(7)
centres = rng.standard_normal((40, d)) * 3
base = (centres[rng.integers(0, 40, n)] + rng.standard_normal((n, d))).astype(np.float32)
queries = (centres[rng.integers(0, 40, 200)] + rng.standard_normal((200, d))).astype(np.float32)
truth = [set(np.argsort(((base - q) ** 2).sum(axis=1))[:10]) for q in queries]

for M in (4, 16):
    index = hnswlib.Index(space="l2", dim=d)
    index.init_index(max_elements=n, ef_construction=200, M=M, random_seed=1)
    index.add_items(base, num_threads=1)
    for ef in (10, 50, 200):
        index.set_ef(ef)
        labels, _ = index.knn_query(queries, k=10)
        recall = np.mean([len(set(l) & t) / 10 for l, t in zip(labels, truth)])
        print("M", M, "ef_search", ef, "recall@10", round(float(recall), 3))
```

Reading the output:

```text
M 4 ef_search 10 recall@10 0.483
M 4 ef_search 50 recall@10 0.833
M 4 ef_search 200 recall@10 0.988
M 16 ef_search 10 recall@10 0.876
M 16 ef_search 50 recall@10 0.998
M 16 ef_search 200 recall@10 1.0
```

- hnswlib agrees: M 16 reaches 0.998 at ef 50, and M 4 needs ef 200 to get 0.988.
- The numbers differ in the third digit from faiss because the two libraries draw random levels differently.
- `num_threads=1` keeps the build deterministic. With several threads, the numbers may change slightly between runs.

Line by line:

- `init_index(max_elements=n, ef_construction=200, M=M, random_seed=1)` fixes the three build parameters from the deck and the random seed.
- `set_ef(ef)` is ef_search.

### Stage 11: product quantisation from scratch

Last, we build the codebooks ourselves, store each vector as m bytes, and search with lookup tables.

```python
import numpy as np
from sklearn.cluster import KMeans

d, n, k = 128, 5_000, 256
rng = np.random.default_rng(3)
centres = rng.standard_normal((50, d)) * 2
base = (centres[rng.integers(0, 50, n)] + rng.standard_normal((n, d))).astype(np.float32)
queries = (centres[rng.integers(0, 50, 100)] + rng.standard_normal((100, d))).astype(np.float32)
truths = [set(np.argsort(((base - q) ** 2).sum(axis=1))[:10]) for q in queries]
print("float32 bytes per vector:", d * 4)

for m in (4, 8, 16, 32):
    sub = d // m
    books, codes = [], np.zeros((n, m), dtype=np.uint8)
    for j in range(m):
        km = KMeans(n_clusters=k, n_init=1, random_state=0).fit(base[:, j * sub:(j + 1) * sub])
        books.append(km.cluster_centers_)
        codes[:, j] = km.labels_
    approx = np.hstack([books[j][codes[:, j]] for j in range(m)])
    err = ((base - approx) ** 2).sum(axis=1).mean()
    hits = 0
    for q, t in zip(queries, truths):
        table = np.stack([((books[j] - q[j * sub:(j + 1) * sub]) ** 2).sum(axis=1) for j in range(m)])
        score = table[np.arange(m), codes].sum(axis=1)
        hits += len(set(np.argsort(score)[:10]) & t)
    print("m", m, "bytes", m, "ratio", d * 4 // m, "x, error", round(float(err), 1), "recall@10", hits / 1000)
```

Reading the output:

```text
float32 bytes per vector: 512
m 4 bytes 4 ratio 128 x, error 110.7 recall@10 0.205
m 8 bytes 8 ratio 64 x, error 101.9 recall@10 0.25
m 16 bytes 16 ratio 32 x, error 83.6 recall@10 0.305
m 32 bytes 32 ratio 16 x, error 36.7 recall@10 0.539
```

- With m 4 the code is 4 bytes, 128 times smaller than the 512-byte float32 vector, as on the deck's page.
- Recall at 4 bytes is only 0.205 on this data. More bytes help: 8 bytes gives 0.25, 16 gives 0.305, 32 gives 0.539.
- The reconstruction error falls from 110.7 to 36.7 as m grows.
- The deck gives about 70 to 90 percent recall for PQ. This data does not reach it. The vectors are 50 clusters plus unit noise in 128 dimensions, and the noise inside a cluster is what PQ loses.
- So the deck's figure is not a promise. Measure recall for your own vectors, and combine PQ with IVF and a re-ranking step on the full vectors when recall matters. Re-ranking was not tested here.

Line by line:

- `KMeans(n_clusters=k)` per sub-vector is the codebook of 256 entries.
- `codes[:, j] = km.labels_` is the 1-byte id of each sub-vector.
- `table` holds the distance from the query piece to all 256 codebook entries. `table[np.arange(m), codes].sum(axis=1)` adds the looked-up distances: the lookup-table distance computation.

## Labs

### Lab: HNSW search

The lab draws the 12-node graph as three layers. The defaults reproduce Stage 7: 3 hops (2, 4, 7), 9 distance computations against 12, answer node 7.

<BitsHnswSearchLab />

What each control does:

- **M (links per node).** Each node links to its M nearest nodes in that layer. Rebuilds the graph.
- **start.** "Top layer, all layers" starts at the top, as HNSW does. "Layer 0 only" starts at node 1 on the bottom layer.
- **query x and query y.** Move the query diamond across the unit square.
- **Play, Step, Reset.** Walk through the search one standing node at a time.
- **Table view.** Exact answers over 100 grid queries for every M and both starts: it equals Stage 8.

Try it yourself:

1. Leave the defaults and press Play. Watch node 1, then node 2 on layer 2, node 4 on layer 1, node 7 on layer 0. The status line says 3 hops and 9 distance computations against 12.
2. Set start to "layer 0 only" with M 2 and the query at (5.0, 4.0). The walk is longer and the table says 69 exact answers of 100, against 97 with all layers. Layers give the walk a good starting point.
3. Set M to 1. The graph has few links and the search stops early: the table says 82 exact answers with all layers and 20 with layer 0 only. Raise M to 4 and the top-layer count becomes 100 of 100.

### Lab: IVF probes

The lab shows the six-vector example and a 120-vector data set with k-means cells you can change.

<BitsIvfProbeLab />

What each control does:

- **data.** The six-vector example from the deck, or 120 seeded vectors.
- **nlist.** Number of k-means cells (120-vector data only).
- **nprobe.** How many of the nearest cells are scanned.
- **k.** How many neighbours are wanted (120-vector data only).
- **query x and query y.** Place the query. The dotted lines go to the centroids.
- **Play, Step, Reset.** The five search steps in order.
- **Table view.** Recall, vectors scanned and share of the data for every nprobe, over 40 fixed queries.

Try it yourself:

1. Leave the defaults. The status line shows 5 distance computations against 6 and the answer v3. The query's centroid distances are 5.48, 0.27 and 5.44, as in the numerical example.
2. Move the query to (1.5, 4.5) with nprobe 1. The result is v4 and the true nearest, v1, is marked as missed. Set nprobe 2 and v1 appears.
3. Switch to 120 vectors with nlist 6, nprobe 1 and k 3. The table says recall 0.817 while scanning 20.5 of 120 vectors on average (17 percent). With nprobe 2 the recall is 0.992 at 39.0 vectors (33 percent). With nprobe 6 recall is 1.0 but nothing is saved.

## Common mistakes

- **Treating the index as exact.**
  - Why it feels right: the answer looks like a ranked list.
  - What to do: measure recall against an exact scan on a sample of real queries, as in Stages 5 and 9.
- **Setting nprobe once and forgetting it.**
  - Why it feels right: the default worked on the first test.
  - What to do: sweep nprobe (or ef_search) and read recall against vectors scanned. The right value depends on the data (0.156 against 0.827 at nprobe 1 above).
- **Choosing nlist by guesswork.**
  - Why it feels right: any number of clusters gives clusters.
  - What to do: start from 4 to 16 times the square root of n, and watch that the centroid scan does not dominate (Stage 1).
- **Believing the deck's recall figures for your data.**
  - Why it feels right: they are printed on a slide.
  - What to do: use them as a starting range. PQ gave 0.205 to 0.539 here, not 70 to 90 percent.
- **Using HNSW and forgetting its memory and deletes.**
  - Why it feels right: it has the best recall and needs no training.
  - What to do: compute n times (4d + 8M) bytes first, and plan for the fact that deleting nodes is hard.

:::note Added for this site
The practice questions below are not from the class.
:::

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> An exact scan has n = 2,000,000 vectors of d = 384. How many multiply-adds does one query need?</summary>

- The rule is n times d.
- 2,000,000 times 384 = 768,000,000.
- At 1,000,000,000 per second that is 0.768 seconds per query.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> In the six-vector IVF example, which centroid is nearest to q = (1.0, 1.0), and which vector is returned with nprobe = 1?</summary>

- Squared distance to C1 (1.25, 1.00): 0.0625 + 0 = 0.0625.
- To C2: 3.9 squared plus 4.25 squared = 33.27. To C3: 7.85 squared plus 0.15 squared is about 61.6.
- C1 is nearest. Its members are v1 and v2.
- v1 is at distance 0.2. v2 is at distance 0.54. The answer is v1.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> What is the difference between nlist and nprobe?</summary>

- nlist is the number of clusters, set when the index is built.
- nprobe is the number of clusters scanned for one query, set at query time.
- nprobe equal to nlist is a full linear scan.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> An index has n = 1,000,000 vectors and nlist = 4,000. What is nprobe = 8 worth in vectors scanned, and what share of the data is that?</summary>

- Each list holds about 1,000,000 divided by 4,000 = 250 vectors.
- Eight lists give about 2,000 vectors. Add the 4,000 centroid comparisons: 6,000 distance computations in all.
- That is 0.6 percent of the 1,000,000 of a linear scan.
- Real lists differ in size, so this is an average.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> HNSW with n = 5,000,000, d = 1,024 and M = 32. How much memory does the formula give?</summary>

- n times (4d + 8M) = 5,000,000 times (4,096 + 256).
- That is 5,000,000 times 4,352 = 21,760,000,000 bytes.
- About 21.8 GB. Most of it is the vectors, not the links.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> A 768-number float32 vector is product-quantised with m = 8 sub-vectors and one byte each. What are the sizes and the ratio?</summary>

- The original is 768 times 4 = 3,072 bytes.
- The code is 8 bytes.
- The ratio is 3,072 divided by 8 = 384 times smaller.
- Each sub-vector holds 768 divided by 8 = 96 numbers.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Why can IVF with a higher nlist cost more than IVF with a lower nlist even when nprobe stays the same?</summary>

- The query is first compared with all nlist centroids. That costs nlist times d.
- A larger nlist makes the lists shorter, so the second term shrinks.
- At some size the first term dominates. In Stage 1, nlist 50,596 costs more than nlist 12,649.
- The best nlist balances the two terms, which is why the rule of thumb uses the square root of n.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> A team measures recall 0.2 for a PQ index with 4 bytes per vector. List three things to try, and what each gives up.</summary>

- Use more bytes (larger m). Recall rose from 0.205 to 0.539 here, but memory grows 8 times.
- Combine PQ with IVF and re-rank the best candidates with the full vectors. This costs storage for the full vectors, or a second lookup.
- Check the data. If the vectors are mostly noise inside clusters, PQ loses a lot, and a different index may suit better.

</details>

## Go deeper

- The embeddings and vector databases deck, pages 16 to 27, read from the supplied PDF on 5 December 2026. It cites Johnson et al. (2019) for FAISS, Aumüller et al. (2020), Malkov and Yashunin (2018) for HNSW, and Jégou et al. (2011) for IVF and product quantisation. These three papers were not opened for these notes.
- The faiss-cpu 1.16.1 and hnswlib 0.8.0 packages were installed and run on 5 December 2026. Their documentation pages were not opened.

## Check yourself

- I can compute the cost of an exact scan as n times d and say why it is too slow for 10 million vectors.
- I can explain what an index trades away: a little recall for a large speed-up.
- I can build the inverted lists for a small data set and run an IVF query with a given nprobe.
- I can say why nprobe = 1 can miss the true nearest neighbour, and what raises recall.
- I can trace a greedy HNSW search through three layers and count hops and distance computations.
- I can say what M, ef_construction and ef_search each change.
- I can compute the memory of a product-quantised index and name its cost in recall.

## Where to go next

- Next chapter: [Sparse retrieval, BM25 and hybrid search](/docs/bits/conversational-ai/session-6/bm25-hybrid), which covers TF-IDF, BM25 and how to combine sparse and dense ranking.
- Related: [Encoder models and embeddings](/docs/bits/conversational-ai/session-6/encoders-embeddings), where the vectors that these indexes search come from.
- Related: [Vector databases and the enterprise pipeline](/docs/bits/conversational-ai/session-6/vector-databases), where the products that ship these indexes are compared.
