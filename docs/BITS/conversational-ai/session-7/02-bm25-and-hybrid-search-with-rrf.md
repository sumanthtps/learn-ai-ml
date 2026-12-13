---
id: bits-conv-s7-bm25-hybrid
title: "Sparse retrieval, BM25, and hybrid search with reciprocal rank fusion"
sidebar_label: "2 · BM25 and hybrid search"
sidebar_position: 2
slug: /bits/conversational-ai/session-7/bm25-hybrid
description: "TF-IDF and its three weaknesses, the BM25 fix with a worked score, why dense and sparse search are combined, and how reciprocal rank fusion merges two rankings."
tags: [bits, conversational-ai, retrieval, bm25, hybrid-search]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Keyword search finds exact strings, embeddings find meaning, and because their scores live on different scales, a hybrid search merges the two rankings by rank, not by score.

:::tip Before you start
- You should know what an embedding is and how cosine similarity compares two of them: [Encoder models and embeddings](/docs/bits/conversational-ai/session-6/encoders-embeddings).
- You should know why a semantic search misses an exact code: [Product quantization and the exact-code problem](/docs/bits/conversational-ai/session-7/product-quantization).
- Reading time: about 45 minutes, plus 5 minutes to run the code. After this chapter you can:
  - compute a BM25 score by hand with k1 = 1.5 and b = 0.75;
  - say what k1 and b control, with a pizza and a book analogy;
  - merge two ranked lists with reciprocal rank fusion and handle a missing rank correctly.
:::

:::note Source and status
- Follows the class of 12 December 2026. The numerical examples are the class's own: the BM25 score with 1,000 documents and the six-document fusion with k = 60.
- Deeper treatment with library code, the dense passage retrieval paper and the hybrid notebook: [Sparse retrieval, BM25 and hybrid search](/docs/bits/conversational-ai/session-6/bm25-hybrid). That chapter follows the slide deck; this one follows the class.
- The code in this chapter was run with Python 3.9, standard library only. The printed numbers match the prose.
- The hybrid code shared on the portal was announced for the end of the class but not opened in the recording.
- The recording says 0.003252 for the first fusion score. The right value is 0.032522, as the slide shows.
:::

## In 30 seconds

- A user types an error code. Keyword search finds it. Embeddings do not.
- Everyday example: the first slice of pizza makes you very happy, the second a little less, and the tenth adds almost nothing. BM25 treats a repeated word the same way.
- Analogy: two judges, one marking out of 10 and one out of 100. You cannot add their marks, but you can add their rankings.
- The result: most real systems run both searches and fuse the ranks.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| TF | How many times the term appears in a document | "cat" three times: TF is 3 |
| IDF | How rare the term is across all documents | "the" is everywhere, "cat" is rarer |
| BM25 | "Best match, version 25", an improved TF-IDF | A ranking function, not a model |
| k1 | How fast the repeat bonus flattens | Between 1.2 and 2 |
| b | How much document length counts | 0 means none, 1 means full |
| RRF | Reciprocal rank fusion: add 1 / (k + rank) over the lists | k = 60 |
| Hybrid search | Dense (vector) plus sparse (keyword) search together | Embeddings plus BM25 |

## Sparse retrieval: TF-IDF first

- Dense search returns generic VPN pages and misses the exact code. The code is what is needed.
- The fix is retrieval that matches the terms directly. That is **sparse retrieval**, and its base is TF-IDF: term frequency and inverse document frequency.
- **Term frequency** is the count of a term in a document. More count means a higher score.
  - Example: a document D where the term "cat" appears three times. The term frequency of "cat" in D is 3.
- Rare words should count more, and that is the **inverse document frequency**.
  - Search for "the cat". The word "the" appears almost everywhere, so it tells us little. "Cat" is what we care about.
  - Rare words carry more information than common words.
- TF-IDF is the product of the two: the TF of the term in the document, times the IDF, where IDF counts how many documents hold that keyword.
- TF-IDF has its own limitations, and BM25 comes from fixing them.

## BM25: three weaknesses, three fixes

- BM25 is the **best match**, version 25. It is an improved version of TF-IDF.
- It is purely a ranking function. It scores how relevant a document is to a query using three things:
  - how often the query terms appear in the document;
  - how rare those terms are in the whole collection;
  - how long the document is.
- It came from Stephen Robertson's work in the early 1990s, in the Okapi search system. The recording says "Wakapi", which is a mishearing of Okapi.
- TF-IDF has three weaknesses: **TF saturation**, **document length**, and a **probabilistic basis**. Each is taken in turn.

### Weakness 1: term frequency saturation

- If "cat" appears 3 times, the importance of cat is clear. If it appears 10 times, the importance is clear. At 100 times, a count of 100 makes no more sense than 10.
- Keep increasing the number and nothing new is learned. The score should saturate.
- If cat is mentioned once, the page is a little about cats. Five times, it clearly talks about cats. A hundred times: is it 20 times more about cats than the page with five? No.
- After some point, repetition tells us nothing new. Each new occurrence adds less weight.
- **Pizza analogy.** The first bite of a food you like makes you very happy. The second does too. By the tenth slice of pizza, almost no happiness comes from one more.
- BM25 uses this idea. The term-frequency score grows quickly at first, then flattens.
- A setting called **k1** controls how fast it flattens.

<Infographic
  src="/img/bits-conv/s7-bm25-saturation.png"
  alt='Left: a curve of the BM25 term score against the number of times a word appears. It rises steeply, reaches 1.67 at 3 occurrences, 2.17 at 10 and 2.46 at 100, and never passes the ceiling 2.5. Right: bars showing the extra happiness of each pizza slice, falling fast.'
  caption="Where to look: 1. the dashed red line is the ceiling k1 + 1 = 2.5. 2. the three orange dots show 3, 10 and 100 repeats. 3. the bars on the right are the pizza slices."
/>

### Weakness 2: document length

- Imagine documents of one page, 10 pages and 100 pages. Long documents naturally have more occurrences of a word.
- A 100-page book contains "cat" more times than a one-page article, even if the one-page article is the one that focuses on cats.
- BM25 controls document length with the parameter **b**, the length normalisation.
- If b is 0, document length is not taken into account. If b is 1, full normalisation is applied.
- The thumb rule is 0.75. The class says "0.5 or 0.75" and then settles on 0.75.

<Infographic
  src="/img/bits-conv/s7-bm25-length.png"
  alt='Left: three equal grey bars, each showing a raw count of 3 for documents of 1, 10 and 100 pages. Right: BM25 term parts. With b equal to 0 all three are 1.67. With b equal to 0.75 they are 2.08, 1.33 and 0.29.'
  caption="Where to look: 1. the left panel shows that raw counts cannot tell the documents apart. 2. the grey bars on the right ignore length. 3. the blue bars with b = 0.75 pull the 100-page book down to 0.29."
/>

### Weakness 3: repetition wins

- Without a fix, a spam page that writes "cat, cat, cat" a hundred times beats a genuine page about cats.
- BM25 is a probabilistic ranking formula, so this is handled by the same saturation and length ideas.
- BM25 does not understand meaning. It is only a keyword search, an improved TF-IDF.
- It looks at words and counts, not at what the words mean. Since it looks only at keywords, the error code 4521 is captured exactly. No semantics is involved.

## The BM25 formula

<Infographic
  src="/img/bits-conv/s7-bm25-formula-deck.png"
  alt='The full BM25 formula, the IDF formula with the plus 0.5 and plus 1 terms, and a table of k1 (default 1.2, range 1.2 to 2.0) and b (default 0.75, range 0 to 1).'
  caption="Where to look: 1. the top box is the score: a sum over query terms of IDF times a saturating term part. 2. the second line is the IDF. 3. the table gives the knobs."
/>

- The score has two parts for each query term: an IDF and a term-frequency part, summed over the query terms.
- The IDF uses a natural logarithm: `ln((N - df + 0.5) / (df + 0.5) + 1)`.
  - `N` is the number of documents. `df` is the number of documents that contain the query term.
  - The `+ 0.5` keeps it smooth. The `+ 1` keeps it positive.
- The length factor is `1 - b + b × |D| / avgdl`, where `|D|` is the document length and `avgdl` is the average length of all documents.
- The term-frequency part is `f (k1 + 1) / (f + k1 × length factor)`, where `f` is the count of the term in the document.
- k1 ranges between 1.2 and 2, and b between 0 and 1. The class fixes **k1 = 1.5 and b = 0.75** so that everyone gets the same answer. The origin of 1.2 and 0.75 was not discussed. For research you can vary them.

:::note Correction
- A question in the class describes the IDF as "log of N divided by the number of documents the term appears in". That is the plain TF-IDF IDF. The BM25 IDF is the version above, with the 0.5 and 1.
:::

### Worked example, step by step

The class numerical: 1,000 documents, an average length of 50, the query "machine learning". The document is "machine learning is a subset of AI, called machine learning and deep learning", 12 terms.

1. "Machine" appears in 300 documents. IDF = ln((1000 - 300 + 0.5) / (300 + 0.5) + 1) = ln(700.5 / 300.5 + 1) = ln(3.33) = **1.203**.
2. "Learning" appears in 400 documents. IDF = ln(600.5 / 400.5 + 1) = ln(2.50) = **0.916**.
3. The length factor is 1 - 0.75 + 0.75 × 12 / 50 = 0.25 + 0.18 = **0.43**.
4. "Machine" appears 2 times: TF part = 2 × 2.5 / (2 + 1.5 × 0.43) = 5.0 / 2.645 = **1.890**.
5. "Learning" appears 3 times: TF part = 3 × 2.5 / (3 + 0.645) = 7.5 / 3.645 = **2.058**.
6. Score = 1.203 × 1.890 + 0.916 × 2.058 = 2.274 + 1.885 = **4.159**. The slide adds the rounded parts; the code below prints 4.16.

<Infographic
  src="/img/bits-conv/s7-bm25-worked-deck.png"
  alt='The slide steps for the BM25 worked example: norm equals 0.43, the TF part for machine is 1.890, the TF part for learning is 2.058, and the final BM25 score is 4.159.'
  caption="Where to look: 1. the left box is the term part for machine. 2. the right box is the term part for learning. 3. the bottom box adds IDF times TF for both terms."
/>

## Code you can run

The first block reproduces the worked example, then prints the saturation curve and the effect of document length.

```python
import math

def idf(n, df):
    return math.log((n - df + 0.5) / (df + 0.5) + 1)

def tf_part(f, length, avg, k1=1.5, b=0.75):
    return f * (k1 + 1) / (f + k1 * (1 - b + b * length / avg))

n, avg, length = 1000, 50, 12
terms = {"machine": (300, 2), "learning": (400, 3)}
total = 0
for t, (df, f) in terms.items():
    i, p = idf(n, df), tf_part(f, length, avg)
    print(f"{t}: idf = {i:.3f}, tf part = {p:.3f}, product = {i * p:.3f}")
    total += i * p
print("BM25 score =", round(total, 3))
print("length norm 1 - b + b*12/50 =", 1 - 0.75 + 0.75 * 12 / 50)

print()
print("saturation, k1 = 1.5, b = 0, so the length term is 1")
for f in (1, 2, 3, 5, 10, 20, 100):
    print(f"f = {f:>3}: raw count {f:>3}, BM25 tf part {tf_part(f, 50, 50, b=0):.3f}")
print("ceiling k1 + 1 =", 1.5 + 1)

print()
print("length, f = 3 in documents of 1, 10 and 100 pages (50 words a page), average 250 words")
for pages in (1, 10, 100):
    print(f"{pages:>3} pages: b = 0 gives {tf_part(3, 50 * pages, 250, b=0):.3f}, b = 0.75 gives {tf_part(3, 50 * pages, 250, b=0.75):.3f}")
```

Output:

```text
machine: idf = 1.203, tf part = 1.890, product = 2.275
learning: idf = 0.916, tf part = 2.058, product = 1.885
BM25 score = 4.16
length norm 1 - b + b*12/50 = 0.43

saturation, k1 = 1.5, b = 0, so the length term is 1
f =   1: raw count   1, BM25 tf part 1.000
f =   2: raw count   2, BM25 tf part 1.429
f =   3: raw count   3, BM25 tf part 1.667
f =   5: raw count   5, BM25 tf part 1.923
f =  10: raw count  10, BM25 tf part 2.174
f =  20: raw count  20, BM25 tf part 2.326
f = 100: raw count 100, BM25 tf part 2.463
ceiling k1 + 1 = 2.5

length, f = 3 in documents of 1, 10 and 100 pages (50 words a page), average 250 words
  1 pages: b = 0 gives 1.667, b = 0.75 gives 2.083
 10 pages: b = 0 gives 1.667, b = 0.75 gives 1.333
100 pages: b = 0 gives 1.667, b = 0.75 gives 0.290
```

**Reading the output.**

- 1.203 and 0.916 are the two IDFs of the worked example. 1.890 and 2.058 are the two term parts. 4.16 is the score.
- A count of 100 scores 2.463, only a little above a count of 10 (2.174). The ceiling is k1 + 1 = 2.5, and no count can pass it.
- With b = 0.75, the same count of 3 scores 2.083 in a 1-page document and 0.290 in a 100-page one. With b = 0 all three score 1.667.
- A wrong run would show scores that keep rising with the count, which means the saturation term was left out.

**Line by line.**

- `math.log` is the natural logarithm, which the class stresses.
- `tf_part(..., b=0)` removes the length effect, so only saturation shows.

## Dense and sparse: complementary strengths

- Sparse search finds exact keywords: e-mail IDs, names, credit card numbers, codes. Keep using keyword search for those.
- Dense search finds related meaning, the embedding search.
- Most of the time embedding search in practice is a **hybrid search**: a combination of vector search and keyword search. Vector search is another name for dense search.

<Infographic
  src="/img/bits-conv/s7-dense-sparse-deck.png"
  alt='A table comparing dense and sparse retrieval on six aspects, ending with the hybrid solution: run both and fuse, dense finds reset my VPN token and BM25 catches the error code.'
  caption="Where to look: 1. each row is one capability. 2. green ticks mark strengths. 3. the green box at the bottom is the hybrid answer."
/>

- **Semantic understanding.** Dense is excellent. Sparse cannot do it.
- **Paraphrases and synonyms.** Dense handles them. Sparse misses them.
- **Exact keyword match.** Dense can miss it. Sparse is strong.
- **Rare and unique terms.** Dense has no count for them. Sparse gives them a high IDF boost.
- **Numbers, codes and IDs.** For exact retrieval dense does not help: it gets the related item, not the same keyword. Sparse is strong.
- **Out of domain.** Dense depends on training. Sparse needs no training at all.
- The hybrid answer: run both and combine. Dense finds "reset my VPN token". BM25 goes and retrieves the document that contains the code `ERR4521`.

## The scale problem, and the evaluator analogy

- Which metrics do you use in an embedding search? Cosine, dot product and Euclidean distance.
- The range of cosine similarity is **minus 1 to 1**. The dot product is not normalised, so it can be unbounded. Euclidean distance runs from 0 to infinity. In practice cosine is preferred.
- A BM25 score runs from 0 to some unbounded value.
- **Analogy.** Two evaluators mark the same papers. One gives scores out of 10, the other gives 49, 50, 82, 98 out of 100.
  - How do you combine the two evaluators? The scales differ, and the second evaluator's numbers dwarf the first's.
  - It is the same problem in a hybrid search: BM25 scores and cosine scores live on different scales.

<Infographic
  src="/img/bits-conv/s7-score-scales.png"
  alt='Two number lines for two evaluators, one marking 3, 5, 7, 9 and one marking 49, 50, 82, 98. Below, a short green bar for cosine from minus 1 to 1 and a long purple arrow for BM25 with no upper limit.'
  caption="Where to look: 1. the two evaluator lines use different ranges. 2. the green bar is cosine. 3. the purple arrow is BM25, which has no top."
/>

## Reciprocal rank fusion

- The answer is **reciprocal rank fusion**, RRF. It is a simple way to merge the ranked lists of several retrievers into one list.
- It is the standard way to combine BM25 and dense retrieval, often shortened to DPR for the dense side, in a hybrid search. It was introduced by Cormack and colleagues in 2009.
- BM25 is on a scale of 0 to plus infinity, and cosine on minus 1 to plus 1, so the raw scores cannot be added. Normalising them depends on the query.
- Min-max and z-score normalisation were tried. They did not suit well, so RRF was proposed.
- The formula is a sum over the lists: **1 / (k + rank of the document in that list)**. It uses ranks only, with no assumption about scores.
- k is a hyper-parameter. The value **60** is the rule of thumb, found empirically to work. You can use 60, 61 and so on.

<Infographic
  src="/img/bits-conv/s7-rrf-why-deck.png"
  alt='A slide: the problem that scores cannot be added, min-max normalisation marked as sensitive to outliers, z-score normalisation marked as assuming a normal distribution, and reciprocal rank fusion marked as using ranks only.'
  caption="Where to look: 1. the red box is the scale problem. 2. the orange and purple boxes are the two normalisations that fail. 3. the green box is RRF."
/>

### Worked example, step by step

Six documents, k = 60. The BM25 scores (4.519, 5.612, 3.122 and so on) and the cosine scores are first turned into ranks. Documents E and F were found by only one retriever.

1. Document A has dense rank 1 and sparse rank 2: 1/61 + 1/62 = 0.016393 + 0.016129 = **0.032522**.
2. Document B has dense rank 3 and sparse rank 1: 1/63 + 1/61 = **0.032266**.
3. Document C has ranks 2 and 5: 1/62 + 1/65 = **0.031514**.
4. Document D has ranks 5 and 3: 1/65 + 1/63 = **0.031258**.
5. Document E has dense rank 4 and no sparse rank. For a missing rank, **drop that term entirely**. Do not write rank 0.
6. If you wrote rank 0, you would add 1/60, and document E would get 1/64 + 1/60 = 0.032292, which is wrong. The right value is 1/64 = **0.015625**.
7. Document F has no dense rank and sparse rank 4: also **0.015625**.
8. The final order is A, B, C, D, then E and F tied.

<Infographic
  src="/img/bits-conv/s7-rrf-bars.png"
  alt='Left: a table of ranks for six documents in the dense and sparse lists. Right: horizontal bars of the RRF scores. A is 0.03252, B 0.03227, C 0.03151, D 0.03126, and E and F are 0.01562.'
  caption="Where to look: 1. the circles on the left are the ranks. 2. A is high in both lists, so its bar is longest. 3. E and F appear in one list only, so their bars are half as long."
/>

- Document A is more similar to the query than B, then C, D, E and F.
- The key point: agreement wins. A document that both retrievers like beats a document that only one likes.

## Code: reciprocal rank fusion

```python
def rrf(ranks, k=60):
    return sum(1 / (k + r) for r in ranks if r is not None)

docs = {"A": (1, 2), "B": (3, 1), "C": (2, 5), "D": (5, 3), "E": (4, None), "F": (None, 4)}
scores = {d: rrf(r) for d, r in docs.items()}
for d, s in sorted(scores.items(), key=lambda kv: -kv[1]):
    print(d, round(s, 6))
print("wrong way for E, rank 0 in sparse:", round(1 / 64 + 1 / 60, 6), "against right way", round(1 / 64, 6))
print("k = 60 versus k = 1, A and B:", round(rrf((1, 2), 1), 4), round(rrf((3, 1), 1), 4))

def hybrid_search(query, dense_fn, sparse_fn, k=60, top_n=10):
    lists = [dense_fn(query), sparse_fn(query)]
    fused = {}
    for ranked in lists:
        for position, doc in enumerate(ranked, start=1):
            fused[doc] = fused.get(doc, 0) + 1 / (k + position)
    return sorted(fused, key=fused.get, reverse=True)[:top_n]

dense = lambda q: ["ch7", "ch12", "ch31"]
sparse = lambda q: ["ch40", "ch12", "ch31"]
print(hybrid_search("form LTA-12 deadline", dense, sparse, top_n=3))
```

Output:

```text
A 0.032522
B 0.032266
C 0.031514
D 0.031258
E 0.015625
F 0.015625
wrong way for E, rank 0 in sparse: 0.032292 against right way 0.015625
k = 60 versus k = 1, A and B: 0.8333 0.75
['ch12', 'ch31', 'ch7']
```

**Reading the output.**

- The first six lines reproduce the slide and the class. A is first, then B, C, D, and the tie of E and F.
- The "wrong way" line shows why a missing rank must be skipped: E would jump to 0.032292, above C and D.
- With k = 1, A and B score 0.8333 and 0.75, far apart: one list dominates. With k = 60 they are within 0.0003. That is why a large k is used.
- The last line is the class's pseudo-code made to run. `ch12` is found by both retrievers, so it beats `ch7`, which only the dense side found.

**Line by line.**

- `if r is not None` is the rule for a missing rank.
- `enumerate(ranked, start=1)` makes the first item rank 1, not 0.

## Hybrid search pipeline

- The class shows the pseudo-code: a `hybrid_search` takes the query, k and the top 10. It does a dense vector search and a sparse search, then calls the fusion function, sorts and returns the top n.
- The next chapter looks at where those vectors live: [Vector databases and what they store](/docs/bits/conversational-ai/session-7/vector-databases).

## Common mistakes

- **Adding BM25 and cosine scores.** It feels natural. The scales differ, so fuse the ranks instead.
- **Writing rank 0 for a missing list.** It adds a large term by accident. Skip the term.
- **Thinking BM25 understands meaning.** It counts words. "Vacation" will not match "leave".
- **Setting b to 1 for everything.** Full length normalisation can punish a long document that really is the best answer. 0.75 is the common default.
- **Mixing up IDF formulas.** TF-IDF uses `log(N / df)`. BM25 uses the 0.5 and 1 version.

## Practice questions

:::note Added for this site
- The recording had no quiz. These questions are written for this site. The numerical ones follow the class's own examples.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Name the three weaknesses of TF-IDF that BM25 fixes.</summary>

- Term-frequency saturation: more repeats should add less.
- Document length: a long document should not win just by being long.
- The probabilistic basis: a page that repeats a word many times should not beat a genuine page.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What do k1 and b control, and what are their usual values?</summary>

- k1 controls how fast the term-frequency score flattens. It ranges between 1.2 and 2.
- b controls length normalisation: 0 for none, 1 for full. The usual value is 0.75.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Compute the BM25 term part for a word that appears 4 times in a document of 25 terms. The average length is 50, k1 = 1.5, b = 0.75.</summary>

- The length factor is 1 - 0.75 + 0.75 × 25 / 50 = 0.625.
- The term part is 4 × 2.5 / (4 + 1.5 × 0.625) = 10 / 4.9375 = 2.025.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A word appears in 100 of 1,000 documents. What is its BM25 IDF?</summary>

- ln((1000 - 100 + 0.5) / (100 + 0.5) + 1) = ln(900.5 / 100.5 + 1) = ln(9.960) = 2.299.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Document X has dense rank 2 and sparse rank 3. Document Y has dense rank 1 and no sparse rank. With k = 60, which is higher?</summary>

- X: 1/62 + 1/63 = 0.016129 + 0.015873 = 0.032002.
- Y: 1/61 = 0.016393.
- X is higher: both retrievers found it.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Why does a large k, such as 60, keep one list from dominating?</summary>

- With k = 60 the difference between rank 1 and rank 2 is 1/61 against 1/62, a tiny gap.
- With k = 1 it is 1/2 against 1/3. A document at the top of one list then outweighs a document that is good in both.
- The code shows 0.8333 against 0.75 for k = 1.

</details>

## Go deeper

- The class refers to the 2009 reciprocal rank fusion paper and to Robertson and Zaragoza's 2009 review of BM25. Neither was opened for these notes.
- Library code, the dense passage retrieval results and a hybrid notebook: [Sparse retrieval, BM25 and hybrid search](/docs/bits/conversational-ai/session-6/bm25-hybrid).

## Check yourself

- I can compute a BM25 score by hand.
- I can explain saturation with the pizza example and length with the book example.
- I can fuse two ranked lists with RRF and treat a missing rank correctly.

## Where to go next

- Next: [Vector databases and what they store](/docs/bits/conversational-ai/session-7/vector-databases).
