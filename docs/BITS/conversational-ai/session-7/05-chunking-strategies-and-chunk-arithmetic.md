---
id: bits-conv-s7-chunking
title: "Chunking: strategies, chunk size, overlap and the chunk count"
sidebar_label: "5 · Chunking"
sidebar_position: 5
slug: /bits/conversational-ai/session-7/chunking
description: "Why documents are cut into chunks, how fixed, overlapping, recursive, sentence and semantic chunking differ, how to compute stride and the number of chunks, and how to choose a chunk size."
tags: [bits, conversational-ai, rag, chunking]
---

import Infographic from '@site/src/components/Infographic';
import BitsChunkingLab from '@site/src/components/viz/BitsChunkingLab';
import BitsChunkCountLab from '@site/src/components/viz/BitsChunkCountLab';

**In one line.** A vector database cannot hold a whole manual as one vector, so you cut it into chunks, and the cutting rule, the size and the overlap decide what a retriever can find.

:::tip Before you start
- You should know the RAG pipeline: [Why RAG, and the RAG framework](/docs/bits/conversational-ai/session-7/why-rag).
- You should know that a vector holds one meaning: [Encoder models and embeddings](/docs/bits/conversational-ai/session-6/encoders-embeddings).
- Reading time: about 45 minutes, plus 3 minutes to run the code. After this chapter you can:
  - choose between fixed, overlapping, recursive, sentence and semantic chunking for a case;
  - compute the overlap, the stride and the number of chunks;
  - estimate the tokens a retrieval puts in the prompt.
:::

:::note Source and status
- Follows the class of 12 December 2026 and the Session 7 deck. The class demonstrated chunking in a small interactive tool on a three-paragraph document of 115 tokens. The tool is rebuilt here as a lab on a document written for this site, with the same sizes: 40, 36 and 39 tokens in the three paragraphs.
- The code was run with Python 3.9, standard library only. The lab was type-checked and its numbers were cross-checked against the Python output. The lab was not opened in a browser for these notes.
- The class stopped at chunk size and cost. Sparse against dense retrieval, re-ranking, grounding and the rest of RAG come in the next class and are not written here.
:::

## In 30 seconds

- A 10-page PDF cannot become one vector. You cut it into chunks.
- Everyday example: cutting a long recipe book into index cards. One card per dish is findable. One card for the whole book is not.
- Analogy: the cutting rule is a knife. A fixed knife cuts every 250 words, even through a sentence. A smarter knife cuts at paragraph ends.
- The result: small chunks are precise, big chunks carry context, and every retrieved token costs money.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Chunk | One piece of a document that gets its own vector | A paragraph of 250 words |
| Fixed-size chunking | Cut every N tokens or characters | 50 tokens each |
| Overlap | Tokens repeated at the start of the next chunk | 6 of 20 |
| Stride | Chunk size minus overlap | 512 minus 77 is 435 |
| Recursive chunking | Cut at paragraphs, then sentences, then words | Keeps a paragraph whole if it fits |
| Semantic chunking | Cut where the topic changes | By similarity between neighbours |

## Why we chunk documents

- To create a vector database from a document, we cut the document into pieces.
- Suppose the PDF is 10 pages long. All of its information cannot go into a single embedding.
- One sentence can become a single embedding. Even a single word, a file name, a sentence or a paragraph can. Ten pages cannot.
- So we chunk: we cut the document into pieces. Are we cutting a cake into 10 equal pieces? No. There are strategies.
- Three reasons:
  - **Keep topics findable.** One vector for a whole document averages many topics. It will not carry the detailed information of the document.
  - **Fit the embedding model.** Embedding models have an input limit. A chunk longer than the limit is silently cut. The deck's example is a model with a limit of 256 word pieces.
  - **Fit the language model window.** The window must hold the top-k chunks, plus the instructions and the query.
- A 200-page HR manual cannot be searched as one block.
- So a meaningful cut must be made. How to chunk is the next question, and many algorithms exist.

## Three ways to chunk

- **Fixed size.** Split by the count of tokens or characters.
- **Semantic.** Cut at the exact point where the topic changes. A similarity calculation decides.
- **Recursive.** Cut along the natural structure: the biggest natural boundary first.
- Each has pros and cons, and the choice depends on the document and the need.

## Fixed-size chunking

- Suppose a document has 750 words and the chunk size is 250 words. Then there are three chunks of 250.
- Now a document of 600 words with a chunk size of 250.
  - The first chunk is 250, the second is 250, and the third is the leftover 100.
  - There is no overlap here, so the last chunk is not padded to 250.
- The split is by token count or character count. A typical size is 512 tokens.

### The demonstration: three paragraphs

- The source text has three paragraphs. The first is about RAG itself. The second is about coffee brewing. The third is about chunking strategies.
- The whole text is 115 tokens. The class's tool says 832 characters; the text on this site has a different character count, but the same token sizes.
- Choose fixed size and a chunk size of 50 tokens.
  - The first 50 tokens form the first chunk. The next 50 form the second.
  - The leftover 15 tokens form the third. Three chunks: 50, 50 and 15.
- Now read the chunks. What is the disadvantage?
  - The first paragraph is about RAG. It fills most of chunk 1, and then the cut runs on into the coffee paragraph.
  - A half sentence about coffee brewing is added to the retrieval content, and the context is lost.
  - The second chunk is half of the coffee paragraph and half of the chunking paragraph.
  - Whether that chunk is useful for a question about coffee or a question about chunking is unclear. The context is mixed.
- With a chunk size of 36 there are four chunks: 36, 36, 36 and the leftover 7.
  - The last sentence of the retrieval paragraph, "retrieval accuracy and generation quality", gets into the coffee chunk.
  - If a query matches the retrieval chunk, the content it needs may be sitting in the coffee chunk.

<Infographic
  src="/img/bits-conv/s7-chunk-fixed.png"
  alt='A strip of 115 tokens coloured by paragraph: 40 for RAG, 36 for coffee, 39 for chunking. Below it three rows of chunks. Fixed size 50 gives 50, 50 and 15. Fixed size 36 gives 36, 36, 36 and 7. Size 20 with overlap 6 gives eight overlapping chunks.'
  caption="Where to look: 1. the top strip shows where the topics really change. 2. the fixed rows cut at counts, not at topic changes. 3. the staggered bottom rows repeat six tokens at each cut."
/>

## Fixed size with overlap

- Suppose the chunk size is 20 and the overlap is 6.
  - The first chunk has 20 tokens.
  - The second chunk starts from the previous six tokens, so those six tokens sit in chunk 1 and chunk 2.
  - The next six repeat in chunk 3, and so on.
- What is the use of overlap? Continuity.
- Fixed size cuts raw. If it cuts through a sentence, the continuity is lost.
- With overlap each chunk repeats the trailing tokens of the one before it. The repeated span gives the retriever context. The context is in both chunks.
- In the demonstration: the words "coffee brewing is a ritual for many" appear at the end of one chunk and at the start of the next.
- It does not fix everything. The meaning in a mixed chunk is still mixed.

## Recursive chunking

- The recursive method cuts by the hierarchy of the document. It tries the largest natural cut first.
- The order is: paragraph breaks first, then lines, then sentences, then words.
- It falls back to a smaller separator only when the piece still does not fit the target size.
- Example with a chunk limit of 50: it keeps the paragraph structure. A paragraph need not be exactly 50. It is flexible.
- **Limit 60.** Each paragraph stays whole: 40, 36 and 39 tokens. With fixed size, the first chunk of 60 would have mixed the RAG and coffee paragraphs.
- **Limit 100.** The first two paragraphs are 76 tokens together, which fit. The third paragraph is a separate chunk, because adding it would cross 100: 115 in all.
- **Limit 37.** The first paragraph is too big, so it is split by sentences. One sentence is one chunk, and it is not mixed with the next paragraph.
- **Limit 21.** Even smaller: the chunking falls back to the sentences, and then to the words only if a sentence will not fit.
- A chunk limit of 48 keeps the paragraph as one chunk. The limit is an upper bound, not an exact count.
- Recursive chunking keeps the natural structure intact. That is the key takeaway.

<Infographic
  src="/img/bits-conv/s7-chunk-recursive.png"
  alt='A strip of the three paragraphs and three rows of recursive chunks. With limit 100 there are two chunks of 76 and 39 tokens. With limit 60 there are three chunks of 40, 36 and 39. With limit 37 there are five chunks, 30, 10, 36, 25 and 14.'
  caption="Where to look: 1. at 100 the first two paragraphs share a chunk. 2. at 60 every paragraph is its own chunk. 3. at 37 two paragraphs are split, but only at sentence ends."
/>

### Questions from the room

- **What if a sentence has no full stop?** The method counts full stops. It tries to retain the context. With a very small chunk size it splits at lines, and it does not count a line strictly.
- **What if a paragraph is longer than the limit?** Take a paragraph of 800 characters and a limit of 500. The chunk will not go over the limit. It falls back to sentences, and then to words.
- **Is the limit in tokens or in characters?** It is your choice. You can chunk by characters or by tokens. The tool counts tokens; 832 is the total in characters.
- **What if one paragraph holds several topics?** Then recursive chunking mixes them, and you go for semantic chunking.
- **What if the limit is 5?** It is no use. The algorithm then splits down to words. Choose a meaningful size.
- **Which is the most popular?** Recursive is very popular. Choose semantic when one document holds several topics and you want to keep each topic tight.
- **How do I decide?** The choice of algorithm depends on the use case and the document. No one says to follow only fixed size, or fixed size with overlap, or recursive. Each is good for some use.
- These are algorithms you can write yourself. They are not models, so nothing needs training. Chunking is a few lines of Python.

<BitsChunkingLab />

**What each control does.**

- method: fixed size, fixed size with overlap, recursive or sentence based.
- chunk size: the limit in tokens, from 10 to 120.
- overlap: only for the overlap method. How many tokens repeat.
- the table button: lists each chunk with its first and last token and how many topics it holds.

**Try it yourself.**

1. Choose fixed size and set the chunk size to 50. You see chunks of 50, 50 and 15. Two of the three chunks mix topics.
2. Choose recursive and set the size to 60. You see 40, 36 and 39, and no chunk mixes topics. At size 100 the first two paragraphs merge into 76.
3. Choose fixed size with overlap, size 20, overlap 6. You get eight chunks, the last with 17 tokens. The stride is 14.

## Sentence-based and semantic chunking

- **Sentence-based.** Chunks always end on a sentence boundary. It is four or five lines of Python.
- **Semantic.** It is not on a count of tokens. It is on a similarity threshold.
  - It looks at how close the neighbouring sentences are, and groups sentences that share their vocabulary or meaning.
  - If the similarity of a sentence to the next one falls below the threshold, a new chunk starts. The class's example threshold is 0.7. In the tool, a lower value such as 0.12 groups more.
- The cost: it is compute-heavy, because it computes a similarity between every neighbouring pair. Chunk sizes vary, and the algorithm is complex.
- The use: if one paragraph contains different contexts and you want to chunk by context, use semantic chunking.
- The pros and cons in brief:

| Method | Pros | Cons | Use when |
| --- | --- | --- | --- |
| Fixed size | Simple, predictable | May cut a sentence | Uniform documents |
| Semantic | Preserves context | Variable sizes, complex, costly | Mixed content |
| Recursive | Respects structure | Depends on the format | Structured documents |

### Question: my data is rows in a SQL table

- A person has a few lakh rows in a table: an employee, a training, a date, a vendor. How is this chunked for RAG?
- Each row has one vector. If a row has a reasonable length, one row can be one chunk. It can be used as it is.

## Chunk size, overlap and cost

- The overlap is the chunk size times a ratio. Generally the overlap ranges from **10 to 20 per cent** of the chunk size.
- The **stride** is the chunk size minus the overlap. It is the same idea as the stride of a convolution layer in a deep network.

### Worked example, step by step

1. Chunk size 512 and overlap ratio 0.15. The overlap is 512 × 0.15 = 76.8, which the class rounds to **77** tokens.
2. The stride is 512 − 77 = **435**. (The recording says 535, then 435; 435 is right.)
3. Without overlap: 1,000 tokens with chunks of 200 give 1,000 / 200 = **5** chunks.
4. With overlap the count is **(N − chunk size) / stride + 1**, rounded up. N is the number of document tokens.
5. For N = 10,000: (10,000 − 512) / 435 = 21.81. Add 1 and round up: **23** chunks. The class writes it as 22 + 1.

<Infographic
  src="/img/bits-conv/s7-chunk-count.png"
  alt='A grey bar for a document of 10,000 tokens and three staggered rows of blue, orange and green chunk bars, each 512 tokens long and starting 435 tokens after the previous one. The text under it gives the count of 23.'
  caption="Where to look: 1. the grey bar is the whole document. 2. each coloured bar is one chunk of 512 tokens. 3. the gap between starts is the stride 435."
/>

<BitsChunkCountLab />

**What each control does.**

- document tokens N: the length of the document.
- chunk size and overlap %: set the overlap in tokens and the stride.
- top-k retrieved: how many chunks reach the prompt.

**Try it yourself.**

1. Keep the defaults: 10,000 tokens, 512, 15%. The line reads overlap 77, stride 435, 21.81 and 23 chunks.
2. Set overlap to 0%. The stride becomes 512 and the count falls to 20: (10,000 − 512) / 512 = 18.5, plus 1, rounded up.
3. Set chunk size to 128 and top-k to 5. The prompt gets 640 tokens. At 512 it is 2,560.

## How to choose a chunk size

- **Small chunks** suit factoid questions and answers: a product catalogue, an FAQ page, lists or definitions. Each answer is one or two lines.
- **Medium chunks**, around 500 words, suit explanations and procedures: a technical document, a policy handbook, a tutorial. Each answer is a paragraph or a topic.
- **Large chunks**, 1,024 tokens and more, suit summarisation, long reasoning and narrative: research papers, legal contracts.
- Small chunks are precise. Big chunks carry context.
- Every token also costs money. The chunks you retrieve go into the prompt, so they take the context window and raise the consumption.
- **Retrieved tokens = chunk size × top-k.** Top 5 chunks of 128 tokens is 640 tokens. Top 5 of 512 is 2,560.
- More tokens means a higher bill and a longer wait before the answer starts.
- These are rules of thumb. Tune them on your own data.

<Infographic
  src="/img/bits-conv/s7-chunk-size-quality-cost.png"
  alt='A table with three chunk sizes: 128 to 256 tokens precise but less context for factoid questions, 512 balanced for general use, 1,024 and more diluted but rich in context for summarisation. Two boxes give the overlap and stride formulas and the cost of retrieved tokens.'
  caption="Where to look: 1. the table maps size to use. 2. the blue box has the stride and chunk-count formulas with the 512 example. 3. the red box has the cost of retrieved tokens."
/>

## Code you can run

The code reproduces the chunk sizes of the demonstration, the recursive limits, and the chunk-count arithmetic.

```python
import math
import re

PARAS = [
    "Retrieval augmented generation, or RAG, finds the right passages first and then asks a language model to answer from them. The retrieved text is pasted into the prompt as evidence. Good answers depend on both retrieval accuracy and generation quality.",
    "Coffee brewing is a ritual for many people every morning. The water must be hot but never boiling. Freshly ground beans make the cup taste far better. A slow pour lets the grounds bloom evenly first.",
    "Chunking splits a long document into pieces small enough to embed. Choosing the right size, overlap and boundary rule decides what a retriever can find. A chunk that mixes several topics blurs its own vector, so cut with care.",
]
tokens = [w for p in PARAS for w in p.split()]
owner = [i for i, p in enumerate(PARAS) for _ in p.split()]

def fixed(n, size, overlap=0):
    stride, out, i = size - overlap, [], 0
    while i < n:
        out.append((i, min(i + size, n)))
        if i + size >= n:
            break
        i += stride
    return out

def recursive(size):
    pieces, pos = [], 0
    for p in PARAS:
        n = len(p.split())
        if n <= size:
            pieces.append((pos, pos + n))
        else:
            q = pos
            for s in re.split(r"(?<=[.!?])\s+", p):
                m = len(s.split())
                pieces += [(q + k, q + min(k + size, m)) for k in range(0, m, size)]
                q += m
        pos += n
    out, cur = [], None
    for a, b in pieces:
        if cur and b - cur[0] <= size:
            cur = (cur[0], b)
        else:
            if cur:
                out.append(cur)
            cur = (a, b)
    return out + [cur]

def count_chunks(n, size, overlap):
    return math.ceil((n - size) / (size - overlap)) + 1

lens = lambda chunks: [b - a for a, b in chunks]
print("tokens:", len(tokens), "paragraphs:", [owner.count(i) for i in range(3)])
print("fixed 50:", lens(fixed(len(tokens), 50)))
print("fixed 36:", lens(fixed(len(tokens), 36)))
print("size 20, overlap 6:", lens(fixed(len(tokens), 20, 6)))
mixed = [sum(len(set(owner[a:b])) > 1 for a, b in fixed(len(tokens), 50))]
print("fixed 50 chunks that mix topics:", mixed[0])
for size in (100, 60, 37):
    ch = recursive(size)
    print("recursive", size, lens(ch), "mixing topics:", sum(len(set(owner[a:b])) > 1 for a, b in ch))
overlap = round(512 * 0.15)
print("overlap", overlap, "stride", 512 - overlap, "chunks for 10,000 tokens:", count_chunks(10000, 512, overlap))
print("1000 tokens, size 200, no overlap:", count_chunks(1000, 200, 0))
print("top-5 tokens:", 5 * 128, 5 * 512)
```

Output:

```text
tokens: 115 paragraphs: [40, 36, 39]
fixed 50: [50, 50, 15]
fixed 36: [36, 36, 36, 7]
size 20, overlap 6: [20, 20, 20, 20, 20, 20, 20, 17]
fixed 50 chunks that mix topics: 2
recursive 100 [76, 39] mixing topics: 1
recursive 60 [40, 36, 39] mixing topics: 0
recursive 37 [30, 10, 36, 25, 14] mixing topics: 0
overlap 77 stride 435 chunks for 10,000 tokens: 23
1000 tokens, size 200, no overlap: 5
top-5 tokens: 640 2560
```

**Reading the output.**

- Fixed 50 gives 50, 50 and 15, as in the demonstration. Two of the three chunks mix topics. The size 36 run gives the four chunks of the class, the last with 7.
- Recursive at 60 gives 40, 36 and 39, one chunk per paragraph, with no mixing. At 100 the first two paragraphs merge into 76, and that chunk mixes two topics on purpose, because both fit.
- At 37, five chunks, none mixing: the paragraphs that do not fit are split at sentence ends.
- 512 × 0.15 rounds to 77, the stride is 435 and the count is 23. The slide and the class agree.
- A wrong count, for example 22, would come from dropping the "+ 1" or from rounding down.

**Line by line.**

- `fixed` moves a window by the stride. The `if i + size >= n` line stops after the window that reaches the end.
- `recursive` first builds pieces: a whole paragraph, or sentences if the paragraph is too long. Then it merges neighbouring pieces while they fit under the limit.
- `count_chunks` is the formula of the class, with `math.ceil`.

## Exam notes

- The syllabus is Session 1 to Session 7. The Session 7 slides were uploaded to the course portal already, and some topics remain to be covered.
- A sample question paper with solutions is being prepared and will be uploaded within a day or so. The old question papers are not shared, because the syllabus has changed and they would confuse.
- The structure: **five questions, each worth 6 marks**.
- Basic formulas must be known: cosine similarity, Euclidean distance, softmax, sigmoid. Long and heavy formulas will be given in the question. You need to know how to apply them.
- Expect **numericals and case studies**. The class says to come prepared: chunk counts, overlap and stride, and training calculations all appear in the numerical slides. They are simple calculations, like those in a deep-learning course.
- A scenario is given, and you give the answer; or a numerical is given, and you solve it.

:::warning Not verified
- The recording is unclear on one sentence about direct questions. It may mean that direct definition questions are not expected. Check the official paper structure when it is uploaded.
:::

## Common mistakes

- **Cutting by count and expecting meaning.** It feels simple, and it splits sentences and topics. Use recursive chunking for structured text, or add overlap.
- **Forgetting the plus one.** The number of chunks is (N − size) / stride + 1, rounded up.
- **Choosing a very large chunk to keep context.** Retrieval becomes imprecise and the prompt costs more. Match the size to the kind of answer.
- **Using overlap to fix everything.** Overlap keeps boundary sentences whole. A mixed-topic chunk stays mixed.
- **Embedding a chunk longer than the model's limit.** The extra text is silently cut.

## Practice questions

:::note Added for this site
- The recording had no quiz. These questions are written for this site. The numerical ones follow the class's examples.
:::

<details>
<summary><strong>Q1 (Easy).</strong> A document has 600 words and the chunk size is 250 words, with no overlap. List the chunk sizes.</summary>

- 250, 250 and 100.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why do we chunk documents? Give two reasons.</summary>

- One vector per document blurs its topics, so a chunk per topic is findable.
- The embedding model has an input limit, and the language model window must hold the top-k chunks plus the instructions and the query.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Chunk size 512, overlap 15 per cent. Compute the overlap, the stride and the number of chunks for a document of 10,000 tokens.</summary>

- Overlap 512 × 0.15 = 76.8, about 77.
- Stride 512 − 77 = 435.
- Chunks (10,000 − 512) / 435 + 1 = 21.81 + 1 = 22.81, so 23.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A paragraph holds three different topics. Which chunking do you pick, and why?</summary>

- Semantic chunking: it cuts where the similarity between neighbouring sentences drops, so each topic is its own chunk.
- Recursive chunking would keep the whole paragraph and mix the topics.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> You retrieve the top 8 chunks of 256 tokens each. How many tokens do they put in the prompt, and what is the effect of halving the chunk size?</summary>

- 8 × 256 = 2,048 tokens.
- Halving the size gives 1,024 tokens: a smaller bill and a shorter wait, but less context in each chunk.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Case study: an FAQ site where every answer is one or two lines, and a legal contract library. Choose the chunk size for each, and say why.</summary>

- FAQ: small chunks, around 128 to 256 tokens. Each answer is short and precision matters.
- Contracts: large chunks, 1,024 tokens or more. Clauses need surrounding context, and summarising needs long spans.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> With a document of 1,000 tokens, chunk size 200 and overlap 40, how many chunks are there, and how many tokens are stored in total?</summary>

- Stride 160. Chunks: (1,000 − 200) / 160 + 1 = 5 + 1 = 6.
- The windows start at 0, 160, 320, 480, 640 and 800, and the last ends at 1,000, so it is exactly full. Total stored: 6 × 200 = 1,200 tokens, 200 more than the document because of the overlap.

</details>

## Go deeper

- The chunk-size rules of thumb are from the class and the deck. They say to tune on your own data with a hit rate at k, which is the next class's evaluation topic.

## Check yourself

- I can say why a document is chunked.
- I can describe fixed, overlapping, recursive, sentence and semantic chunking.
- I can compute stride and the number of chunks.
- I can estimate the tokens a retrieval adds to the prompt.

## Where to go next

- Next: [The revision sheet for this session](/docs/bits/conversational-ai/session-7/cheatsheet).
- Related: [Vector databases and what they store](/docs/bits/conversational-ai/session-7/vector-databases).
