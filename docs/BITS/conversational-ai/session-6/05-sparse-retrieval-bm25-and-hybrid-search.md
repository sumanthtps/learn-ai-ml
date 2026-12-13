---
id: bits-conv-s6-bm25-hybrid
title: "Sparse retrieval, BM25 and hybrid search"
sidebar_label: "5 · BM25 and hybrid search"
sidebar_position: 5
slug: /bits/conversational-ai/session-6/bm25-hybrid
description: "Why exact codes and names defeat embeddings, how TF-IDF and BM25 score keywords, and how reciprocal rank fusion and a cross-encoder combine keyword and dense search."
tags: [bits, conversational-ai, retrieval, bm25, hybrid-search]
---

import Infographic from '@site/src/components/Infographic';
import BitsHybridFusionLab from '@site/src/components/viz/BitsHybridFusionLab';

**In one line.** Embeddings find meaning and keyword search finds exact strings, so a good retriever runs both, fuses the two rankings by rank and then re-ranks the short list.

:::tip Before you start
- You should know what an embedding is and how cosine similarity compares two of them: see [Encoder models and embeddings](/docs/bits/conversational-ai/session-6/encoders-embeddings).
- You should know why a vector index returns "nearest" results quickly: see [Vector search with HNSW, IVF and PQ](/docs/bits/conversational-ai/session-6/vector-search).
- You should know that retrieval feeds a language model with passages: see [Context engineering, personalisation and privacy](/docs/bits/conversational-ai/session-6/context-engineering).
- Reading time about 45 minutes, plus 15 minutes for the code and the lab.
- After this chapter you can compute a TF-IDF score and a BM25 score by hand. You can fuse two rankings with reciprocal rank fusion (RRF) and explain why a tie or a near-miss code can still go wrong. You can also say when a cross-encoder should re-rank the result.
:::

:::note Source and status
- The recording of 5 December 2026 reached only the reason for hybrid search and the plan for the next class. The BM25 and RRF material (deck pages 28 to 36) was taught in the class of 12 December 2026. The class's own examples (the pizza, the page lengths, the two evaluators and the six-document fusion) are in [BM25 and hybrid search with RRF](/docs/bits/conversational-ai/session-7/bm25-hybrid). This chapter keeps the library code, the dense passage retrieval paper and the hybrid notebook, and follows the slide deck "Session 6: Embeddings, Vector Databases and Retrieval".
- The motivating example, the closing plan and the hands-on notebook are from the class. The notebook was shared at the end and is explained here as a worked scenario.
- The code was run with Python 3.12.4, numpy 2.5.5, rank-bm25 0.2.2, sentence-transformers 6.3.0, torch 2.15.0 and transformers 5.26.0.
- The two models are `all-mpnet-base-v2` and `cross-encoder/ms-marco-MiniLM-L-12-v2`. Both model cards list the Apache 2.0 licence (cards read on 5 December 2026).
- The Dense Passage Retrieval paper was read from the supplied PDF. The page and table numbers below are as printed in it.
- The recording had no quiz. The practice questions, the lab and the parts marked "Added for this site" are not from the class or the deck.
- Not verified: the deck's BM25 default of 1.2 for Lucene, which is stated by the deck and which I did not look up.
:::

## In 30 seconds

- Priya types an error code, `ERR-4521`, into the company assistant.
- An embedding turns text into a point in meaning space. Two nearby codes, `ERR-4521` and `ERR-4512`, land very close together.
- Keyword search does not care about meaning. It counts exact words and gives a rare word a big weight.
- Hybrid search runs both and merges the two ranked lists, like asking a librarian and a search engine, then keeping the books both mention.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Sparse retrieval | Search by exact words, using a mostly empty vector of word counts | `err-4521` matches only documents containing `err-4521` |
| Dense retrieval | Search by embeddings, where every dimension carries some value | "reset my VPN token" matches "regenerate your VPN passcode" |
| TF (term frequency) | How often a word appears in one document | 2 occurrences in 8 words gives 0.25 |
| IDF (inverse document frequency) | How rare a word is across all documents | A word in every document has IDF 0 |
| BM25 | A better TF-IDF with a cap on repeats and a length correction | Ten repeats do not score ten times one |
| k1 and b | BM25 knobs: repeat saturation and length correction | k1 = 1.5, b = 0.75 |
| RRF (reciprocal rank fusion) | Merge ranked lists by adding 1 / (k + rank) | Rank 1 and rank 2 give 1/61 + 1/62 |
| Re-ranking | A slower model re-orders a short list | A cross-encoder scores each query and passage pair |
| Cross-encoder | One model that reads the query and passage together | Scores the pair (query, passage) with one number |

## Why embeddings alone are not enough

- Think of the assistant for a company called Acme. A new employee asks how to reset a VPN token after the error code `ERR-4521`.
- The assistant converts documents and the question into embeddings, and returns the close vectors.
- Why an embedding can blur an exact code, e-mail address or card number, why a static embedding does not fix it, and why the answer is TF-IDF next to the semantic search (hybrid search), is explained in [chapter 2](/docs/bits/conversational-ai/session-6/context-engineering#the-next-problem-exact-codes). This chapter builds the keyword half.
- Codes, e-mail IDs, names and card numbers must stay exact, so the keyword index stores them as written.

:::note Correction
The spoken name of the scoring method is garbled in the transcript ("VM 25"). It is BM25, the improved form of TF-IDF. The retrieval-augmented generation pipeline ("RAJ" in the transcript) is RAG.
:::

<Infographic src="/img/bits-conv/s6-bm25-tfidf-foundations.png" alt="Slide titled Sparse Retrieval: TF-IDF Foundations. Two boxes define term frequency, count of term t in document d divided by document length, and inverse document frequency, log of N over the number of documents containing t. A grey box gives TF-IDF as TF times IDF." caption="Where to look: 1. The blue banner states the problem: dense search misses the exact code ERR-4521. 2. The left box is TF, the right box is IDF. 3. The grey box multiplies them." />

## TF-IDF: score a word by how often and how rarely it appears

- **Term frequency** is a raw count. The common form divides by the document length, so a long document does not win just by being long.
- The idea: more occurrences means a more important word.
- **Inverse document frequency** is $\mathrm{IDF}(t) = \log(N / \mathrm{df}_t)$. Here $N$ is the number of documents and $\mathrm{df}_t$ is how many contain the word $t$.
- The idea: a rare word is informative. "Qdrant" gets a high IDF and "the" gets a low one.
- The combined score is the product of the two.

$$
\text{TF-IDF}(t, d) = \frac{f_{t,d}}{|d|} \times \log\frac{N}{\mathrm{df}_t}
$$

In words: count the word in the document, divide by the document length, and multiply by how rare the word is across the collection.

### Worked example, by hand

1. The collection has $N = 4$ short documents, each a few words.
2. The word "the" is in all 4 documents, so $\mathrm{IDF} = \ln(4/4) = 0$. It adds nothing.
3. The word "vpn" is in 2 documents, so $\mathrm{IDF} = \ln(4/2) = 0.693$.
4. The word `err-4521` is in 1 document, so $\mathrm{IDF} = \ln(4/1) = 1.386$.
5. A document of 8 words that contains `err-4521` once has a TF of $1/8 = 0.125$. Its contribution is $0.125 \times 1.386 = 0.1733$.

### Run it

- This block computes the numbers above for four small documents. It shows that the rare code earns the largest weight.

```python
import math

docs = [
    "reset your vpn token from the security portal",
    "vpn error err-4521 means the token has expired",
    "the cafeteria menu for friday is posted on the portal",
    "how to reset a password for the portal",
]
tokens = [d.split() for d in docs]
N = len(docs)

def df(term):
    return sum(term in t for t in tokens)

def tf(term, t):
    return t.count(term) / len(t)

def idf(term):
    return math.log(N / df(term))

for term in ["the", "vpn", "reset", "err-4521"]:
    print(f"{term:9s} df={df(term)} idf={idf(term):.3f}")

query = ["reset", "vpn", "token", "err-4521"]
for i, t in enumerate(tokens):
    score = sum(tf(q, t) * idf(q) for q in query)
    print(f"doc {i}: {len(t)} terms, tf-idf score {score:.4f}")
```

**Reading the output**

- `the` has df 4 and IDF 0.000: a word in every document carries no information.
- `vpn` and `reset` have IDF 0.693, and `err-4521` has IDF 1.386, the rarest word.
- Document 1, the one with the error code, scores 0.3466 and wins. Document 0 scores 0.2599.
- Document 2 scores exactly 0, because it shares no query word.
- A wrong value would show up as `the` with a high score. That would mean the IDF is not log of N over df.

**Line by line**

- `sum(term in t for t in tokens)` counts documents, not occurrences. That is the difference between df and a raw count.
- `math.log` is the natural logarithm. The deck leaves the base open, and the base only rescales every score.

## BM25: the three fixes to TF-IDF

<Infographic src="/img/bits-conv/s6-bm25-bm25-formula.png" alt="Slide titled BM25: Best Matching 25. A blue box lists three fixes: TF saturation, document-length normalisation and a probabilistic basis. A grey box gives the full BM25 formula and the IDF formula. A table gives k1 default 1.2 range 1.2 to 2.0, and b default 0.75 range 0 to 1." caption="Where to look: 1. The three fixes in the blue box. 2. The two formulas in the grey box. 3. The table of the two knobs, k1 and b, with default and range." />

- BM25 is a probabilistic ranking function. The name stands for "Best Matching 25".
- It fixes three weaknesses of TF-IDF.
  1. **TF saturation.** Each extra occurrence adds less than the last.
  2. **Document-length normalisation.** A long document is not favoured only for being long.
  3. **A probabilistic basis**, the probability ranking principle.
- The full formula, with $f(q_i, D)$ for the count of the query word $q_i$ in document $D$, $|D|$ for its length and $\mathrm{avgdl}$ for the average document length:

$$
\mathrm{score}(Q, D) = \sum_i \mathrm{IDF}(q_i) \cdot \frac{f(q_i, D)\,(k_1 + 1)}{f(q_i, D) + k_1\,\bigl(1 - b + b\,|D| / \mathrm{avgdl}\bigr)}
$$

$$
\mathrm{IDF}(q_i) = \ln\!\left(\frac{N - \mathrm{df}_i + 0.5}{\mathrm{df}_i + 0.5} + 1\right)
$$

In words: for every query word, multiply how rare it is by a repeat score that levels off, then add the words up.

- The IDF adds 0.5 to smooth the counts. The final +1 keeps it positive.
- The two knobs:

| Parameter | Default | Range | Effect |
| --- | --- | --- | --- |
| k1 | 1.2 (Lucene) | 1.2 to 2.0 | Controls TF saturation. Higher means more weight on term frequency |
| b | 0.75 | 0 to 1 | Length normalisation. 0 is none, 1 is full |

## Term saturation

<Infographic src="/img/bits-conv/s6-bm25-saturation.png" alt="Slide titled BM25 Term Saturation, Intuition. A sentence about cats and dogs is quoted. A line chart shows three curves rising from zero and flattening towards the value 1 as term frequency grows." caption="Where to look: 1. The red line states the rule: each extra occurrence adds less than the one before. 2. The three curves in the right box all flatten towards the dashed line. 3. The blue box at the bottom names the gain over TF-IDF." />

- Saturation means each extra occurrence of a word adds less weight than the previous one.
- Take the document "Cats and dogs are pet animals though I prefer dogs. Dogs obey our commands, can be trained easily, and play with us all the time."
- If "dogs" keeps repeating, each new occurrence adds less weight, and the curve flattens.
- The bound: as $f \to \infty$, the TF part tends to $k_1 + 1$.
- With $b = 0.75$, long documents are partly penalised.
- Gain over TF-IDF: in TF-IDF repetition keeps adding score. BM25 applies diminishing returns.

### Run it: see the ceiling and the length effect

- The next block prints the TF part for several $k_1$ values and then the effect of $b$ on a long and a short document.

```python
def tf_part(f, k1, b, ratio):
    return f * (k1 + 1) / (f + k1 * (1 - b + b * ratio))

freqs = [1, 2, 3, 5, 10, 20, 50, 1000]
print("f      " + "".join(f"{f:>8d}" for f in freqs))
for k1 in [0.9, 1.2, 1.5, 2.0]:
    row = [tf_part(f, k1, 0.75, 1.0) for f in freqs]
    print(f"k1={k1:<4}" + "".join(f"{v:8.3f}" for v in row) + f"   limit {k1 + 1:.1f}")

print()
print("effect of b at f=3, k1=1.5, by length ratio |D|/avgdl")
ratios = [0.25, 0.5, 1.0, 2.0, 4.0]
print("ratio  " + "".join(f"{r:>8.2f}" for r in ratios))
for b in [0.0, 0.4, 0.75, 1.0]:
    row = [tf_part(3, 1.5, b, r) for r in ratios]
    print(f"b={b:<5}" + "".join(f"{v:8.3f}" for v in row))
```

**Reading the output**

- At $f = 1$ in an average-length document, the TF part is exactly 1 for every $k_1$.
- For $k_1 = 1.5$ the row climbs 1.000, 1.429, 1.667, 1.923, 2.174, 2.326, 2.427 and reaches 2.496 at $f = 1000$. The limit is 2.5.
- The first extra occurrence adds 0.429. The jump from 20 to 50 occurrences adds only 0.101.
- With $b = 0$ the row is 1.667 for every length. Length is ignored.
- With $b = 0.75$ a short document (ratio 0.25) scores 2.051 and a document four times the average scores 0.952.

**Line by line**

- `ratio` is $|D| / \mathrm{avgdl}$, so 1.0 means an average-length document.
- `1 - b + b * ratio` is the length factor. At $b = 0$ it is always 1, which switches the correction off.

## BM25 worked example, step by step

<Infographic src="/img/bits-conv/s6-bm25-worked-idf.png" alt="Slide titled BM25 Worked Example, Step 1, IDF. The scenario has 1,000 documents with an average length of 50 terms and the query machine learning. Two boxes compute the IDF of machine as 1.203 and of learning as 0.916." caption="Where to look: 1. The scenario box states the corpus and the document of 12 terms. 2. The left box works out the IDF of machine. 3. The right box works out the IDF of learning." />

- Corpus: 1,000 documents with an average length of 50 terms. Query: "machine learning".
- Document D: "Machine learning is a subset of AI: machine learning and deep learning". It has 12 terms.
- **Step 1, IDF** (natural log).
  - "machine" appears in 300 documents: $\ln(700.5 / 300.5 + 1) = \ln(3.331) = 1.203$.
  - "learning" appears in 400 documents: $\ln(600.5 / 400.5 + 1) = \ln(2.499) = 0.916$.

<Infographic src="/img/bits-conv/s6-bm25-worked-tf-score.png" alt="Slide titled BM25 Worked Example, Steps 2 and 3. The length factor norm is 0.43. The TF part of machine, with f equal 2, is 1.890, and of learning, with f equal 3, is 2.058. The final BM25 score is 4.159." caption="Where to look: 1. The left box finds the length factor 0.43 and the TF part 1.890. 2. The right box gives 2.058. 3. The grey box adds the two products to 4.159." />

- **Step 2, the TF part** with $k_1 = 1.5$ and $b = 0.75$.
  - The length factor is $1 - 0.75 + 0.75 \times (12/50) = 0.25 + 0.18 = 0.43$.
  - "machine" occurs 2 times: $\dfrac{2 \times 2.5}{2 + 1.5 \times 0.43} = \dfrac{5.0}{2.645} = 1.890$.
  - "learning" occurs 3 times: $\dfrac{3 \times 2.5}{3 + 0.645} = \dfrac{7.5}{3.645} = 2.058$.
- **Step 3, combine.** $1.203 \times 1.890 + 0.916 \times 2.058 = 2.274 + 1.885 = 4.159$.

### Run it

- The next block reproduces the three steps. It also shows what happens to the last digit when you round before multiplying.

```python
import math

N = 1000
avgdl = 50
doc_len = 12
k1 = 1.5
b = 0.75

def idf(df):
    return math.log((N - df + 0.5) / (df + 0.5) + 1)

def tf_part(f):
    norm = 1 - b + b * doc_len / avgdl
    return f * (k1 + 1) / (f + k1 * norm)

idf_machine = idf(300)
idf_learning = idf(400)
print(f"idf(machine)  = {idf_machine:.3f}")
print(f"idf(learning) = {idf_learning:.3f}")
print(f"norm          = {1 - b + b * doc_len / avgdl:.2f}")
print(f"tf(machine)   = {tf_part(2):.3f}")
print(f"tf(learning)  = {tf_part(3):.3f}")
exact = idf_machine * tf_part(2) + idf_learning * tf_part(3)
rounded = round(idf_machine, 3) * round(tf_part(2), 3) + round(idf_learning, 3) * round(tf_part(3), 3)
print(f"BM25 from unrounded parts = {exact:.3f}")
print(f"BM25 from rounded parts   = {rounded:.3f}")
```

**Reading the output**

- Every part matches the worked example: 1.203, 0.916, 0.43, 1.890 and 2.058.
- Rounded parts give 4.159, the number worked by hand. Unrounded parts give 4.160.
- The difference is rounding in the last digit, not an error.

:::note Correction
The hand calculation reports 4.159 because it multiplies parts already rounded to three places. Carrying full precision gives 4.160. Both are the same score.
:::

**Line by line**

- `norm` is computed inside `tf_part` from the document length, so the same function serves any word in this document.

### A library uses a different IDF

- The `rank-bm25` package is the one the class notebook uses. Its class `BM25Okapi` takes $k_1 = 1.5$ and $b = 0.75$ by default.
- Its IDF is $\ln(N - \mathrm{df} + 0.5) - \ln(\mathrm{df} + 0.5)$, without the final +1. A negative value is replaced by 0.25 times the average IDF.
- The next block prints both IDFs for a corpus of 1,000 documents.

```python
import math

N = 1000
print(f"{'df':>5s} {'deck / Lucene idf':>18s} {'rank_bm25 idf':>14s}")
for df in [10, 300, 500, 600, 900]:
    deck = math.log((N - df + 0.5) / (df + 0.5) + 1)
    plain = math.log(N - df + 0.5) - math.log(df + 0.5)
    print(f"{df:5d} {deck:18.4f} {plain:14.4f}")
```

**Reading the output**

- For a rare word (df 10) the two agree: 4.5574 against 4.5468.
- For df 300 they differ: 1.2033 against 0.8463. Scores from the two formulas are not equal, so compare numbers only within one tool.
- At df 500, half the corpus, the library IDF is 0.0000. Past that it is negative: -0.4050 at df 600 and -2.1928 at df 900.
- The deck formula stays positive: 0.6931, 0.5110 and 0.1058.
- Moral: when you compare BM25 numbers, check which IDF the tool uses.

## Dense and sparse: complementary strengths

<Infographic src="/img/bits-conv/s6-bm25-dense-vs-sparse.png" alt="Slide titled Dense plus Sparse, Complementary Strengths. A table compares dense embeddings and sparse BM25 on semantic understanding, synonyms, exact keyword match, rare terms, numbers codes and IDs, and out-of-domain text. A green box says to run both and fuse." caption="Where to look: 1. Rows 1 and 2 are where dense wins. 2. Rows 3 to 5 are where BM25 wins. 3. The green box states the hybrid solution." />

| Aspect | Dense (embeddings) | Sparse (BM25) |
| --- | --- | --- |
| Semantic understanding | Excellent | None |
| Synonyms and paraphrases | Handled well | Missed, needs exact terms |
| Exact keyword match | Can miss | Strong |
| Rare or unique terms | Weak, rare in training data | A high IDF boosts them |
| Numbers, codes, IDs | Poorly represented | Strong |
| Out-of-domain text | Depends on training | Robust, needs no training |

- **Hybrid solution:** run both and fuse the results.
- Dense finds "reset my VPN token". BM25 catches "ERR-4521".

### From the paper: what DPR found

- The deck cites Karpukhin et al. (2020), "Dense Passage Retrieval for Open-Domain Question Answering". It was read from the supplied PDF.
- Table 2 (page 5, printed page 6773) gives top-20 accuracy on Natural Questions as 59.1 for BM25 and 78.4 for the single-dataset DPR. The BM25 plus DPR row is 76.6.
- In the same table SQuAD is the exception: BM25 scores 68.8 and single DPR scores 63.2. The paper says the annotators wrote questions after seeing the passage, so word overlap is high and BM25 gains a clear advantage.
- BM25 plus DPR is a linear combination of scores: $\mathrm{BM25}(q, p) + \lambda \cdot \mathrm{sim}(q, p)$ with $\lambda = 1.1$, chosen on the development set (page 5).
- Footnote 9 on that page says the BM25 settings were $b = 0.4$ and $k_1 = 0.9$, tuned on development sets.
- Those values sit outside the deck's "range" of 1.2 to 2.0. The deck's range is a guide, and a tuned system can leave it.
- Appendix C, Table 7 (printed page 6781) shows the two failure shapes. For "What is the body of water between England and Ireland?", BM25 returns a cycling passage and DPR returns the Irish Sea passage. For "Who plays Thoros of Myr in Game of Thrones?", BM25 returns the right passage and DPR does not.
- Section 5.3 sums it up: BM25 is sensitive to highly selective keywords and phrases, and DPR captures lexical variations or semantic relationships better.

## Fusing scores: why RRF

<Infographic src="/img/bits-conv/s6-bm25-why-rrf.png" alt="Slide titled Fusing Scores, Why RRF. A red box states that scores cannot simply be added: dense cosine is between minus 1 and 1, while BM25 is unbounded. Three boxes list min-max normalisation, z-score normalisation and reciprocal rank fusion with their weaknesses." caption="Where to look: 1. The red box is the problem. 2. The orange and purple boxes are the two normalisations and their flaws. 3. The green box is RRF, which uses ranks only." />

- **Problem:** the scores cannot simply be added. Dense cosine lies in $[-1, 1]$ and is often near 0 to 1. BM25 is unbounded, from 0 to infinity.
- **Min-max normalisation:** $s' = (s - \min) / (\max - \min)$. Weakness: sensitive to outliers.
- **Z-score normalisation:** $s' = (s - \mu) / \sigma$. Weakness: assumes a normal distribution.
- **Reciprocal rank fusion** uses ranks only, so it makes no assumption about scores:

$$
\mathrm{RRF}(d) = \sum_r \frac{1}{k + \mathrm{rank}_r(d)}
$$

In words: each list gives the document a small score that shrinks as its rank grows, and the scores from all lists add up.

- Why $k = 60$? Rank 1 against rank 2 gives $1/61$ against $1/62$, not $1/1$ against $1/2$, so no single list dominates.
- A smaller $k$ favours the top ranks.

### Run it: the outlier problem

- The next block fuses four documents by min-max, z-score and RRF. One BM25 score, 14.2, is an outlier.

```python
import numpy as np

dense = {"d1": 0.82, "d2": 0.80, "d3": 0.79, "d4": 0.61}
bm25 = {"d1": 2.9, "d2": 3.1, "d3": 14.2, "d4": 2.5}

def min_max(scores):
    lo, hi = min(scores.values()), max(scores.values())
    return {d: (v - lo) / (hi - lo) for d, v in scores.items()}

def z_score(scores):
    vals = np.array(list(scores.values()))
    return {d: (v - vals.mean()) / vals.std() for d, v in scores.items()}

def rrf(scores_list, k=60):
    total = {}
    for scores in scores_list:
        order = sorted(scores, key=scores.get, reverse=True)
        for rank, d in enumerate(order, start=1):
            total[d] = total.get(d, 0) + 1 / (k + rank)
    return total

for name, fn in [("min-max", lambda s: min_max(s)), ("z-score", lambda s: z_score(s))]:
    a, b = fn(dense), fn(bm25)
    fused = {d: float(a[d] + b[d]) for d in dense}
    print(name, {d: round(v, 3) for d, v in fused.items()})

print("rrf    ", {d: round(v, 5) for d, v in rrf([dense, bm25]).items()})
```

**Reading the output**

- Min-max gives d1 1.034, d2 0.956, d3 1.857 and d4 0.0. The single outlier turns the three other BM25 scores into 0.034, 0.051 and 0, and d3 wins by a wide margin.
- Z-score gives d3 2.145 and d4 -2.362. The outlier also pulls the mean and spread.
- RRF gives d1 0.03227, d2 0.03226, d3 0.03227 and d4 0.03125. d1 and d3 are a tie, and the size of 14.2 is ignored.
- Whether that is better depends on your data. RRF trades magnitude for robustness.

**Line by line**

- `sorted(scores, key=scores.get, reverse=True)` turns scores into an order. After that, only the rank is used.

## RRF worked example (k = 60)

<Infographic src="/img/bits-conv/s6-bm25-rrf-worked.png" alt="Slide titled RRF Worked Example with k equal 60. Six boxes list Docs A to F with their dense and sparse ranks and the RRF score. A table on the right shows the final ranking: A 0.03252, B 0.03227, C 0.03151, D 0.03126, and E and F tied at 0.01563." caption="Where to look: 1. Each left box shows one document and its two ranks. 2. The right table is the final order. 3. The green box explains why A wins and E and F drop." />

1. Doc A has dense rank 1 and sparse rank 2: $1/61 + 1/62 = 0.016393 + 0.016129 = 0.032522$.
2. Doc B has dense rank 3 and sparse rank 1: $1/63 + 1/61 = 0.015873 + 0.016393 = 0.032266$.
3. Doc C has dense rank 2 and sparse rank 5: $1/62 + 1/65 = 0.016129 + 0.015385 = 0.031514$.
4. Doc D has dense rank 5 and sparse rank 3: $1/65 + 1/63 = 0.015385 + 0.015873 = 0.031258$.
5. Doc E has dense rank 4 and no sparse rank: $1/64 + 0 = 0.015625$.
6. Doc F has no dense rank and sparse rank 4: $0 + 1/64 = 0.015625$.
7. Final order: A, B, C, D, then E and F tied at 0.01563.
- Key insight: Doc A ranks high in both lists, which is consensus, so it wins. Documents in only one list drop to the bottom.

### Run it, then break it

- The first half of the next block reproduces the table. The second half asks how $k$ changes who wins.
- A document X is first in one list only. A document Y is third in both.

```python
def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0) + 1 / (k + rank)
    return scores

dense = ["A", "C", "B", "E", "D"]
sparse = ["B", "A", "D", "F", "C"]
scores = rrf([dense, sparse])
for doc, s in sorted(scores.items(), key=lambda x: -x[1]):
    print(doc, f"{s:.6f}")

print()
dense = ["X", "P", "Y"]
sparse = ["Q", "R", "Y"]
for k in [0, 1, 2, 10, 60]:
    s = rrf([dense, sparse], k=k)
    winner = "tie" if abs(s["X"] - s["Y"]) < 1e-12 else max(s, key=s.get)
    print(f"k={k:<3} X={s['X']:.4f} Y={s['Y']:.4f} winner={winner}")
```

**Reading the output**

- The six scores equal the slide: 0.032522, 0.032266, 0.031514, 0.031258, and 0.015625 for both E and F.
- The ranking lists in the code are built so that A has ranks (1, 2), B (3, 1), C (2, 5), D (5, 3), E (4, none) and F (none, 4).
- At $k = 0$, X scores 1.0000 and Y scores 0.6667, so the lone first place wins.
- At $k = 1$ they tie at 0.5000. From $k = 2$ on, Y wins: 0.4000 against 0.3333, and at $k = 60$ 0.0317 against 0.0164.
- So for $k > 1$ in this setup, being third in both lists beats being first in one.
- A small $k$ rewards a single top rank. A large $k$ rewards agreement.

**Line by line**

- `scores.get(doc, 0)` starts a document at 0 the first time it appears in any list. A document missing from a list gets nothing from that list.
- The tie check uses a tolerance, because comparing floats with `==` is unreliable.

## Hands-on: the hybrid notebook

- The notebook shared with the class builds a hybrid search over five documents in four stages.
  1. **Dense retrieval:** a bi-encoder embeds the documents and the query. Both are normalised to length 1, so a dot product equals cosine similarity.
  2. **Sparse retrieval:** BM25 with `k1=1.5` and `b=0.75` over lower-cased, whitespace-split words.
  3. **Fusion:** RRF with $k = 60$ over the top 100 of each list. The top 20 go on.
  4. **Re-ranking:** a cross-encoder takes the top 20 fused candidates and re-scores each one against the query. It is slower and more accurate, and it does not retrieve new documents. It changes the order.
- Reranking example: scores 0.72, 0.95 and 0.41 for D7, D3 and D12 turn the order D7, D3, D12 into D3, D7, D12.
- The dense step is a dot product on normalised embeddings. The sparse step is BM25.
- A two-stage design is common. A fast, cheap retriever finds many candidates, and an expensive model decides the final few.

### Run it: the sparse leg first

- We first look at the sparse leg alone. The query is "How do machines learn from data?".
- The five documents are: ML is a subset of AI, deep learning, Python for data science, NLP, and computer vision.

```python
import numpy as np
from rank_bm25 import BM25Okapi

documents = [
    "Machine learning is a subset of artificial intelligence",
    "Deep learning uses neural networks with multiple layers",
    "Python is a popular programming language for data science",
    "Natural language processing enables computers to understand text",
    "Computer vision allows machines to interpret visual information",
]
tokenized = [d.lower().split() for d in documents]
bm25 = BM25Okapi(tokenized, k1=1.5, b=0.75)

query = "How do machines learn from data?"
tokens = query.lower().split()
scores = bm25.get_scores(tokens)
print("query tokens:", tokens)
print("scores:", np.round(scores, 4))
print("ranking:", np.argsort(-scores).tolist())

clean = [w.strip("?.,") for w in tokens]
scores = bm25.get_scores(clean)
print("after stripping punctuation:", np.round(scores, 4))
print("ranking:", np.argsort(-scores).tolist())
```

**Reading the output**

- The scores are `[0, 0, 0, 0, 1.1108]`. Only document 4, "Computer vision allows machines ...", matches, through the single word `machines`.
- Document 0, "Machine learning is a subset ...", scores 0. The words are `machine` and `learning`, and the query holds `machines` and `learn`. No stemming joins them.
- `data?` carries a question mark, so it matches nothing. After stripping punctuation, document 2 ("... data science") gets 1.0524.
- The ranking changes from `[4, 0, 1, 2, 3]` to `[4, 2, 0, 1, 3]`.
- The sparse leg, on this query, is almost blind. It favours the wrong document, and the zeros after the first hit are in arbitrary order.

:::warning
BM25 works on whole tokens. Without stemming or lemmatisation, "machines" and "machine" are different words, and punctuation glued to a word stops a match. Clean and split the text the same way for the index and the query.
:::

### Run it: dense, sparse, fusion and re-ranking together

- The next block is the full four-stage flow of the notebook, as plain functions.
- It runs the bi-encoder and the cross-encoder, so the first run downloads the two models.

```python
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

documents = [
    "Machine learning is a subset of artificial intelligence",
    "Deep learning uses neural networks with multiple layers",
    "Python is a popular programming language for data science",
    "Natural language processing enables computers to understand text",
    "Computer vision allows machines to interpret visual information",
]
query = "How do machines learn from data?"

bi_encoder = SentenceTransformer("all-mpnet-base-v2")
doc_embeddings = bi_encoder.encode(documents)
doc_embeddings = doc_embeddings / np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
q = bi_encoder.encode([query])[0]
q = q / np.linalg.norm(q)
dense_ranks = np.argsort(-np.dot(doc_embeddings, q))

bm25 = BM25Okapi([d.lower().split() for d in documents], k1=1.5, b=0.75)
sparse_ranks = np.argsort(-bm25.get_scores(query.lower().split()))

def reciprocal_rank_fusion(rank_list1, rank_list2, k=60):
    scores = np.zeros(len(documents))
    for ranking in (rank_list1, rank_list2):
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] += 1.0 / (k + rank)
    return scores

rrf_scores = reciprocal_rank_fusion(dense_ranks[:100], sparse_ranks[:100])
top = np.argsort(-rrf_scores)[:20]
print("dense ranking :", dense_ranks.tolist())
print("sparse ranking:", sparse_ranks.tolist())
print("rrf order     :", top.tolist(), np.round(rrf_scores[top], 6).tolist())

cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-12-v2")
rerank_scores = cross_encoder.predict([[query, documents[i]] for i in top])
order = np.argsort(-rerank_scores)[:3]
for place, j in enumerate(order, start=1):
    print(place, round(float(rerank_scores[j]), 4), documents[top[j]])
```

**Reading the output**

- Dense ranking is `[4, 0, 1, 3, 2]`. Sparse is `[4, 0, 1, 2, 3]`. Both put "Computer vision ..." first.
- RRF therefore ranks document 4 first with 0.032787, which is $1/61 + 1/61$. Document 0 follows with 0.032258, which is $1/62 + 1/62$.
- Documents 2 and 3 tie at 0.03101. Document 2 has dense rank 5 and sparse rank 4, document 3 has dense rank 4 and sparse rank 5, and each sums to $1/65 + 1/64$.
- The cross-encoder then puts "Machine learning is a subset of artificial intelligence" first with a raw score of 0.8134. "Computer vision ..." gets -4.2642 and "Natural language processing ..." gets -5.2855.
- These scores are raw model outputs, not probabilities. Only their order matters.
- This is the surprising result: both first-stage retrievers were fooled, fusion could not help, and the re-ranker fixed it.

**Line by line**

- `dense_ranks[:100]` keeps at most 100 candidates per list. With five documents it keeps all five.
- `normalize` by `np.linalg.norm` makes the dot product equal to cosine similarity, as in the deck's first demo.
- `cross_encoder.predict` takes a list of (query, passage) pairs. The model reads each pair together, so it cannot be pre-computed per document like an embedding.

## Hybrid search on the Acme example, and a tie

- Back to Priya and `ERR-4521`. The next block builds a tiny knowledge base of eight Acme passages with three near-identical error codes.
- It compares the two lists and RRF, then re-ranks the top three.

```python
import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

docs = [
    "Error ERR-4521: your VPN token has expired. Reset it in the security portal under Tokens.",
    "Error ERR-4512: the VPN gateway timed out. Check your network connection and try again.",
    "Error ERR-0001: the printer queue is full. Clear the queue and send the job again.",
    "How to reset your VPN passcode: open the security portal and choose regenerate.",
    "Steps to connect to the office network from home with the VPN client.",
    "The cafeteria menu for Friday is posted on the intranet.",
    "Expense claims must be filed within 30 days of travel.",
    "Request a new laptop through the IT service desk form.",
]
words = lambda t: re.findall(r"[a-z0-9-]+", t.lower())
bm25 = BM25Okapi([words(d) for d in docs], k1=1.5, b=0.75)
model = SentenceTransformer("all-mpnet-base-v2")
E = model.encode(docs, normalize_embeddings=True)
query = "ERR-4521"

dense_scores = E @ model.encode(query, normalize_embeddings=True)
sparse_scores = bm25.get_scores(words(query))
print("dense  doc0 %.4f doc1 %.4f" % (dense_scores[0], dense_scores[1]))
print("bm25   doc0 %.4f doc1 %.4f" % (sparse_scores[0], sparse_scores[1]))

fused = np.zeros(len(docs))
for scores in (dense_scores, sparse_scores):
    for rank, d in enumerate(np.argsort(-scores), start=1):
        fused[d] += 1 / (60 + rank)
print("rrf    doc0 %.6f doc1 %.6f equal=%s" % (fused[0], fused[1], bool(np.isclose(fused[0], fused[1]))))

top = np.argsort(-fused, kind="stable")[:3].tolist()
cross = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-12-v2")
rerank = cross.predict([[query, docs[d]] for d in top])
for d, s in sorted(zip(top, rerank), key=lambda x: -x[1]):
    print("rerank doc", d, round(float(s), 3))
```

**Reading the output**

- Dense scores 0.4249 for the right document (doc 0, `ERR-4521`) and 0.4958 for the near-miss `ERR-4512` (doc 1). The embedding ranks the wrong code first.
- BM25 scores 1.4765 for doc 0 and 0.0000 for doc 1, because `err-4512` is a different token. It ranks the right code first.
- The two documents swap places across the lists, ranks 1 and 2, so RRF gives both exactly $1/61 + 1/62 = 0.032522$. The printed `equal=True` confirms the tie.
- A tie is decided by sort order, not by evidence. With `kind="stable"` the earlier index wins here. Without it the order is not guaranteed.
- The re-ranker breaks the tie. Doc 0 scores 6.908, doc 1 scores -1.828 and doc 2 scores -2.444.
- On a single run with eight passages, this shows a pattern, not a measurement. The next chapter measures a larger set.

**Line by line**

- `re.findall(r"[a-z0-9-]+", ...)` keeps the hyphen, so `err-4521` stays one token. A plain whitespace split would also work on the query but would keep the colon on `ERR-4521:` in the document.
- `normalize_embeddings=True` returns unit vectors, so `E @ query_vector` is the cosine.
- `np.argsort(-fused, kind="stable")` fixes the tie-break to the lower document index.

:::note Added for this site
The eight Acme passages, the tie and the re-ranker run are original to this site. They illustrate the deck's point that dense and sparse retrieval fail in different places. They are not from the class notebook.
:::

## The lab: BM25 saturation and RRF side by side

<BitsHybridFusionLab />

**What each control does**

- **k1** sets the ceiling of the TF part, $k_1 + 1$, and how fast the curve flattens.
- **b** sets how strongly document length changes the curve. At 0 length is ignored.
- **length / average** is $|D| / \mathrm{avgdl}$. The deck example has $12 / 50 = 0.24$.
- **f** moves the orange marker along the curve to read the TF part for that many occurrences.
- **RRF k** is the constant in $1 / (k + \mathrm{rank})$.
- **dense list** and **sparse list** switch each ranking in or out of the fusion.
- **Play, Step and Reset** replay the fusion in three steps: dense terms, sparse terms, totals and places.

**Try it yourself**

1. Keep the defaults and read the marker. At $f = 2$ it shows 1.890, the TF part of "machine". The hint line shows the worked example score 4.160. Set $b = 0$: the marker drops to 1.429 and the dashed average-length curve coincides with the solid one, because length no longer matters.
2. Set $b = 1$ and the marker rises to 2.119, because a short document (ratio 0.24) is rewarded fully. Now set the length ratio to 4: with $b = 0.75$ the marker falls to 0.727. A long document gets a smaller TF part for the same count.
3. Return the defaults and switch off the sparse list. The dense order is A, C, B, E, D, with F last, because F is not in the dense list. Switch it back on and A wins with 0.032522. The top two are A and B, 0.032522 and 0.032266. Set RRF k to 1 and E and F tie at place 5.

## Common mistakes

- **Trusting the embedding for exact strings.** It feels right because embeddings seem smart. Codes and IDs need an exact-match leg. Use BM25 next to the dense search.
- **Adding raw scores from two retrievers.** It feels natural to sum numbers. A cosine and a BM25 score live on different scales. Fuse by rank, or normalise with care.
- **Tuning BM25 values blindly from a table.** A range in a slide feels like a rule. A published system tuned $k_1 = 0.9$ and $b = 0.4$ on its development set. Tune on your own data.
- **Ignoring tokenisation.** "machines" feels the same as "machine". To BM25 they are different words, and `data?` is not `data`. Normalise both index and query alike.
- **Stopping at fusion.** It feels finished because the list looks sorted. Ties and near-misses survive fusion. Add a re-ranker over the short list.

## Practice questions

:::note Added for this site
The recording had no quiz and the deck has none. These questions were written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> A word appears in every document of a collection of 4 documents. What is its IDF in the deck's TF-IDF, and why?</summary>

- $\mathrm{IDF} = \ln(4/4) = \ln 1 = 0$.
- A word in every document cannot tell one document from another.
- Its TF-IDF contribution is 0, whatever its count.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> In BM25, what happens to the TF part as the count $f$ grows without bound?</summary>

- It tends to $k_1 + 1$.
- With $k_1 = 1.5$ the limit is 2.5, and at $f = 1000$ it is already 2.496.
- That is saturation: extra repeats add almost nothing.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Compute the BM25 TF part for $f = 4$, $k_1 = 1.2$, $b = 0.75$ in a document with $|D| / \mathrm{avgdl} = 0.8$.</summary>

- The length factor is $1 - 0.75 + 0.75 \times 0.8 = 0.85$.
- The TF part is $\dfrac{4 \times 2.2}{4 + 1.2 \times 0.85} = \dfrac{8.8}{5.02} = 1.753$.
- Check by plugging in: the denominator is $4 + 1.02 = 5.02$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Doc P has dense rank 2 and sparse rank 4. Doc Q has dense rank 3 and sparse rank 3. With $k = 60$, which wins?</summary>

- P: $1/62 + 1/64 = 0.016129 + 0.015625 = 0.031754$.
- Q: $1/63 + 1/63 = 0.015873 + 0.015873 = 0.031746$.
- P wins by a hair, 0.031754 against 0.031746. The gap is under 0.00001, so a re-ranker should decide.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why does RRF avoid the outlier problem of min-max normalisation?</summary>

- RRF uses only the rank in each list, not the score.
- A BM25 score of 14.2 against 3.1 becomes just "rank 1 against rank 2".
- The cost: RRF also throws away how big the lead was.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Two documents have swapped ranks, 1 and 2, in the dense and sparse lists. What are their RRF scores, and how should the system choose?</summary>

- Both get $1/61 + 1/62 = 0.032522$, an exact tie.
- A tie is broken by sort order unless you say otherwise, which is arbitrary.
- Send the tied documents to a cross-encoder, or add a rule such as preferring an exact code match.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> You must keep an e-mail address and a credit card number intact in a chatbot's knowledge base. Describe a design.</summary>

- Keep the raw text in a keyword index, with exact tokens, next to the embeddings.
- Search both and fuse by rank. Fusion lets an exact match reach the top even if the embedding blurs it.
- Treat card numbers as sensitive data and mask them before storage: see [Context engineering, personalisation and privacy](/docs/bits/conversational-ai/session-6/context-engineering).

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Your hybrid system scores the same as dense search alone on 12 test queries. Does that prove hybrid search is useless?</summary>

- No. Twelve queries and a short list of documents are too few to separate methods.
- Look at which queries each method fails. Dense and BM25 fail in different places.
- Build a larger test set that includes exact codes and paraphrases before deciding.

</details>

## Go deeper

- Karpukhin et al., "Dense Passage Retrieval for Open-Domain Question Answering", EMNLP 2020: Table 2, Table 7 and Sections 5.1 and 5.3. Read from the supplied PDF on 5 December 2026.
- Model cards read on 5 December 2026: `sentence-transformers/all-mpnet-base-v2` and `cross-encoder/ms-marco-MiniLM-L-12-v2`, both Apache 2.0.
- The `rank-bm25` package source (version 0.2.2) for the IDF floor. Read on 5 December 2026 in the installed copy.
- The deck cites Robertson and Zaragoza (2009) for BM25 and Cormack, Clarke and Büttcher (2009) for RRF. I did not open those two papers.

## Check yourself

- I can compute a TF-IDF score for a query on a small corpus.
- I can compute the BM25 TF part and IDF with $k_1$, $b$ and a length ratio.
- I can explain saturation and name the limit $k_1 + 1$.
- I can fuse two ranked lists with RRF and say what $k$ does.
- I can explain why a tie in RRF needs a re-ranker.
- I can name two things that make BM25 miss a match: no stemming and attached punctuation.

## Where to go next

- Next chapter: [Vector databases and the enterprise pipeline](/docs/bits/conversational-ai/session-6/vector-databases) puts hybrid search into a six-step pipeline and compares the stores.
- Related: [Vector search with HNSW, IVF and PQ](/docs/bits/conversational-ai/session-6/vector-search) explains the dense half of the search.
- Next class: BM25 and hybrid search are taught properly, then retrieval-augmented generation (RAG). The similarity-search hands-on is discussed there.
