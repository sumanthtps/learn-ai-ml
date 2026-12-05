---
id: bits-llm-s6-kv-cache
title: "Two-phase inference and the KV cache"
sidebar_label: "2 · Prefill, decode, KV cache"
sidebar_position: 2
slug: /bits/llm-for-gen-ai/session-6/kv-cache
description: "Why LLM inference splits into a prefill phase and a decode phase, why decoding is sequential, how the key-value cache removes repeated work step by step, and how large the cache gets."
tags: [bits, llm]
---

import BitsKvCacheStepLab from '@site/src/components/viz/BitsKvCacheStepLab';
import Infographic from '@site/src/components/Infographic';

:::note Source and status
- This chapter follows class meeting 6 (5 Dec 2026) and the lecture slides "CS 6 LLM Optimization I" (slides 4 to 15 and 19).
- Everything said about the two phases, the attention walkthrough, the KV cache and its growth is here, in the order it came.
- The size formula and the three model sizes come from slides 19 and 20. The slide that held that calculation could not be shown in the meeting, so the numbers are recomputed here.
- The hand example with three tokens, the equivalence test and the timing run are written for this site.
- All code was run with numpy 2.5.5 on 5 Dec 2026.
- The lab `BitsKvCacheStepLab` was not opened in a browser. Its numbers were checked against the Python output below.
:::

**In one line.** The first token needs the whole prompt, so it is slow; every later token needs only one new query, and a KV cache lets that token reuse the keys and values already computed.

:::tip Before you start

- Queries, keys and values, and masked self-attention ([Attention and multi-head review](/docs/bits/llm-for-gen-ai/session-4/attention-and-multi-head-review)).
- Generation one token at a time ([Autoregressive generation and prompt templates](/docs/bits/llm-for-gen-ai/session-5/autoregressive-generation)).
- Bytes per number: fp32 is 4 bytes, fp16 is 2 bytes.

Reading time: about 40 minutes. After this chapter you can:

- name the two phases of inference, say which is compute-bound and which is memory-bandwidth-bound, and name the metric of each;
- count the key and value rows computed with and without a cache for a small prompt;
- compute the size of the cache for a model from its layers, KV heads, head size and length.

:::

## In 30 seconds

- Think of writing a long email while your colleague keeps reading it from the top after every word you type.
- Without notes, the colleague rereads everything each time. With notes, the colleague keeps a summary of what is already read, and reads only the new word.
- The notes are the KV cache. The cost is the notebook: it grows with every word.
- The first reply takes a while, because the whole prompt must be read once. Every reply after that is quick.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Prefill | Phase 1: the whole prompt is processed at once | `The dog bit the` in one pass |
| Decode | Phase 2: one new token per step | `man`, then `twice`, then `today` |
| Compute-bound | Speed is limited by arithmetic | Big matrix multiplications |
| Memory-bandwidth-bound | Speed is limited by moving data to the compute units | Weights read for every token |
| TTFT | Time to first token: the time until the first output token appears | The prefill wait |
| TPOT | Time per output token: the time of each later step | One decode step |
| KV cache | Stored keys and values of tokens already processed | `k1, v1` to `k4, v4` |
| Sequence length | Number of tokens so far, prompt plus generated | 7 |
| GiB | $2^{30}$ bytes, close to a gigabyte | 2.0 GiB = 2,147,483,648 bytes |

## Big picture

<Infographic src="/img/bits-llm/s6-kv-two-phase.png" alt="The prompt 'Is apple a fruit?' goes through LLM iteration 1 in the prompt or prefill phase, timed as time to first token. Then LLM iterations 2, 3 and 4 each take one token, Yes, it, is, then EOS, in the decode phase or token generation, timed as time per output token." caption="Where to look: 1. the bracket for the prefill phase on the left, one pass over all four prompt tokens; 2. the brackets over the decode iterations, one token each; 3. the two timing labels at the bottom. Figure credited on the slide to a Hugging Face blog post on inference." />

- Phase 1, prefill: the whole prompt in one pass. Its time is the time to first token.
- Phase 2, decode: one token per pass, each fed into the next. Each step's time is the time per output token.
- The KV cache is what lets every decode step skip the work already done.

## The idea in plain words

- Training can see all tokens, so it can parallelise over the whole sequence.
- Inference must generate token by token, so it cannot parallelise over the generation.
- Each new token needs the keys and values of all earlier tokens. Those do not change.
- So save them once, and read them on every later step.
- The price is memory: the saved keys and values grow with the length of the text.

## Worked example, step by step

Three tokens `The dog bit` are already processed. The keys and values have two numbers each, to keep the arithmetic short.

1. Keys: $k_1 = (1, 0)$, $k_2 = (0, 1)$, $k_3 = (1, 1)$. Values: $v_1 = (1, 2)$, $v_2 = (3, 4)$, $v_3 = (5, 6)$.
2. The newest query is $q_3 = (1, 1)$, for `bit`. Scale by $\sqrt{d_k} = \sqrt{2} = 1.4142$.
3. Scores: $q_3 \cdot k_1 / 1.4142 = 0.7071$, $q_3 \cdot k_2 / 1.4142 = 0.7071$, $q_3 \cdot k_3 / 1.4142 = 1.4142$.
4. Softmax: exponentials 2.028, 2.028, 4.113 with sum 8.170. Weights 0.2483, 0.2483, 0.5035.
5. Output: $0.2483 \cdot (1,2) + 0.2483 \cdot (3,4) + 0.5035 \cdot (5,6) = (3.5105, 4.5105)$.
6. Next token. A new token adds one key $k_4 = (0, 2)$ and one value $v_4 = (7, 8)$. The old three rows are read from the cache, not recomputed.

In words: each step computes one new row of keys and values, and reads every older row.

## Why inference efficiency matters

- Training is a one-time cost. Inference is repeated many times, each time a user asks.
- Reader question: why does inference efficiency matter so much? Inference happens in real time. A user sends a prompt and expects an answer at once.
- The reader of these notes is a user of an LLM, or a developer or company that builds a product on one.
  - Such a product uses the LLM again and again.
  - The companies that train models think about training optimisation. A product team thinks about inference.
- A model that cannot run on the hardware you have, or within your budget, is of no use.
- So in the last couple of years many techniques have been developed to optimise inference.
- This session first asks why to optimise, then looks at the techniques.
- What governs efficiency?
  - Training sees all tokens, so it can parallelise over the sequence in the matrix multiplications of the transformer.
  - Inference generates sequentially. It cannot parallelise over the generation, so it is harder to use the compute fully.

## The two phases of inference

- Example prompt: "Is apple a fruit?" The prompt may also be called a query or a question. The LLM then gives the answer.
- The whole process, prompt processing plus generation, has two phases: the prefill phase and the decode phase.

| Phase | What happens | Bound by |
| --- | --- | --- |
| Prefill | The entire prompt is processed at once | Compute; parallelisable across tokens |
| Decode | One new token is generated per step, using the attention keys and values of all previous tokens | Memory bandwidth; serial per request |

- The table repeats the slide next to the figure above.

### Prefill: the prompt phase

- Prefill is also called the prompt phase.
- Every input gets tokenised. The same tokenizer as in training is used at inference.
- The prompt tokens are all processed simultaneously, the way it happens in training.
- Reader question: how does "simultaneously" relate to training?
  - All the attention scores are calculated at the same time.
  - In training, attention is vectorised because all tokens are present: the data is self-supervised.
  - The same is true here: the whole prompt `Is apple a fruit?` is available.
- During this forward pass, self-attention is computed for each query in turn: first query, second query, and so on. Language modelling is causal, so each query looks only at the earlier tokens.
- Reader question: why compute attention at all? To learn the relationships between the tokens of the input, and so capture the context.
- So prefill is compute-bound.
  - Tokens can be parallelised.
  - It is still compute-bound, because so many matrix multiplications are done together.
- The prefill ends when the first token has come out of the LLM.
  - The time until then is the **time to first token (TTFT)**.
  - TTFT is one of the metrics for measuring an LLM's performance.

### Decode: the token generation phase

- The first token is generated. It goes in as input, and the second token is generated, and so on.
- This is the decode phase, or token generation phase.
- Reader question: can decode run in parallel? No. Generation happens one token at a time, so it cannot be parallelised.
- It is memory-bandwidth-bound.
  - Every token needs a full forward pass.
  - Take a model with 7 billion parameters: one forward pass uses all 7 billion of them.
  - GPT-3 has 175 billion parameters. Generating a single token uses all 175 billion.
  - What is memory bandwidth? The next chapter explains it ([Inference bottlenecks and GPU memory](/docs/bits/llm-for-gen-ai/session-6/bottlenecks)).
- What matters for now: decode is a sequential phase, and the matrix operations cannot be parallelised across tokens.
- The measure at the decode phase is the **time per output token (TPOT)**.

:::note Correction
- A forward pass in inference does not update the weights.
- All the computation reads the 7 billion (or 175 billion) parameters. Only training updates them.
:::

## Back to attention: what changes at each step

- The attention equation is softmax of $Q K^{T}$, with a scaling factor in the denominator.

$$
A = \mathrm{softmax}\!\left(\frac{Q K^{T}}{\sqrt{d_k}}\right), \qquad \text{output} = A V
$$

In words: score every query against every key, scale, turn the scores into weights with softmax, and take the weighted sum of the values.

- Example prompt: `The dog bit`. The next token to predict is `the`.
- The scaling factor is skipped here, to keep the picture clear.
- Next-token prediction happens after self-attention is computed through all the decoder layers.

<Infographic src="/img/bits-llm/s6-kv-last-row.svg" alt="The attention picture for the three tokens The, dog, bit. The query-key score grid has rows q1 to q3, the lower triangle holds q1·k1, q2·k1, q2·k2, q3·k1, q3·k2, q3·k3, and the last row is boxed. The attention weight grid has entries a11 to a33, with the last row boxed. The values v1, v2, v3 are marked identical to step 3 and read from the cache. The result predicts the." caption="Where to look: 1. the boxed last row of the score grid: only the newest query q3 against k1, k2, k3; 2. the boxed last row of attention weights; 3. the values v1 to v3 on the right, marked as read from the cache." />

- Walk through the three queries:
  1. Process the first query: only $q_1 \cdot k_1$.
  2. Process the second query, `dog`. One earlier token has key $k_1$. So compute $q_2 \cdot k_1$ and $q_2 \cdot k_2$.
  3. Process the third query, `bit`. Compute $q_3 \cdot k_1$, $q_3 \cdot k_2$ and $q_3 \cdot k_3$.
- The attention scores are then multiplied by all the values $v_1$, $v_2$, $v_3$. This gives the output, $A$ times $V$.
- This is the standard attention mechanism. In equation form, for generating the next token:
  - the current query $q_3$ (for `bit`) times $[k_1, k_2, k_3]^{T}$, with the scaling factor, times $[v_1, v_2, v_3]$.
- Reader question: what is the mask here? It is masked self-attention: the grey cells above the diagonal are not allowed.
- Key observation, from the walk through:
  - Reader question: are the earlier products such as $q_1 \cdot k_1$ used again? No. For the third query only the third row is needed.
  - To process `bit`, the requirement is $k_1$, $k_2$, $k_3$, the query $q_3$ and $v_1$, $v_2$, $v_3$.
  - The $k_1$ used here and the $k_1$ used earlier are the same. Likewise $k_2$ and $v_1$ and $v_2$.
- So in any step of next-token generation, **only the query changes.**
  - $k_3$ and $v_3$ must be newly generated, because the token `bit` is new.
  - Everything else was used in earlier steps and does not change.
- The keys and values of a token do not change from one prediction step to the next. They can be reused.
- Reusing means caching them. That is the **KV cache**.

## What the KV cache stores, and what it does not

- Cache the reusable values: $K$ and $V$.
- Reader question: do we need to cache $Q$? No.
  - When the query for the third token is processed, the earlier queries are not needed.
  - So there is no need to save them for later steps.
  - $q_1$ and $q_2$ are never used again, so $Q$ is not cached.
- $K_1$, $K_2$, $V_1$ and $V_2$ are cached, so they are not calculated again when the third query is processed.
- This is the basic idea of the KV cache.

### Why not just "keep them ready"?

- Reader question: when $k_1$, $k_2$, $k_3$ are ready, do we need to calculate them again each time? They are ready, but only if they are stored somewhere.
- How are they calculated? The input $X$ is multiplied by weight matrices: $K = X W_K$ and $Q = X W_Q$ (and $V = X W_V$).
  - The matrix products do not change.
  - Once $K_1$, $K_2$, $K_3$ are calculated, they stay the same.
  - But at every step they must be stored somewhere, or recomputed.
- There is no mechanism to store them by default. Without a cache nothing keeps the earlier results.
  - Say `bit` is processed and the next word `the` is predicted.
  - Now `the` is processed. Where do the earlier results come from? They must be stored somewhere.
- If they are not stored, the computation grows with the sequence length.
- Computation is an expensive resource inside the GPU, because the compute units are costly.
- A KV cache means this repeated calculation does not happen at every token prediction.
- To process a new token, reuse the past keys and values. Compute the new $k_3$ and $v_3$ for the new token, and store them for future steps.

### What a missing cache costs: the count

<Infographic src="/img/bits-llm/s6-kv-no-cache.svg" alt="Without a cache, each decoding step re-runs W_K and W_V over the whole sequence, at every layer. Step 1 computes k1,v1. Step 2 computes k1,v1 again and k2,v2. Step 3 computes three pairs, step 4 computes four. Red boxes are recomputed waste; orange boxes are the only new work. For n generated tokens it is 1+2+...+n, about n squared over 2 projections; with a cache it is n. Without a cache step t rebuilds a t by t score matrix; with one it needs a single 1 by t row." caption="Where to look: 1. the orange box at the end of each row: the only new work; 2. the red boxes: work done again; 3. the box on the right: n squared over 2 against n." />

- Without a cache, each decode step runs $W_K$ and $W_V$ over the whole sequence again, at every layer.
- With four tokens: 1 + 2 + 3 + 4 = 10 key-value pairs computed, against 4 with a cache.
- For $n$ generated tokens: $1 + 2 + \dots + n$ is about $n^2 / 2$ pairs without a cache, and $n$ with one.
- The score matrix: without a cache, step $t$ rebuilds a $t \times t$ score matrix. With a cache it needs one row of length $t$.

$$
\text{pairs without cache} = 1 + 2 + \dots + n = \frac{n(n+1)}{2} \qquad \text{pairs with cache} = n
$$

In words: the work without a cache grows with the square of the length, and with a cache it grows in a straight line.

- For the prefill of a prompt of $P$ tokens followed by $S$ decode steps, the counts are:
  - with a cache: $P + S$ pairs;
  - without a cache: $P + S \cdot P + S(S+1)/2$ pairs.
- Example, $P = 4$ and $S = 3$: $4 + 3 = 7$ with a cache, and $4 + 12 + 6 = 22$ without. The code below prints both.

## How the KV cache is built

- Take the prompt `The dog bit the`.
- **Prefill.** Each prompt token is processed. Its key and value are saved: $k_1 v_1$, $k_2 v_2$, and so on up to the fourth token.

<Infographic src="/img/bits-llm/s6-kv-build-prefill.svg" alt="Phase 1, prefill. The prompt The dog bit the goes into the LLM. The KV cache on the right holds four entries, one per prompt token: Token 1 The, Token 2 dog, Token 3 bit, Token 4 the. A label marks them as per attention layer." caption="Where to look: 1. the four stacked entries in the KV cache, one per prompt token; 2. the label 'per attention layer' on the left of the stack." />

- **First decode step.** The next word, `man`, is generated, and its key and value are stored when it is processed.
- Every predicted token becomes the next query. The keys and values of all earlier tokens are already there.
- So only the new token's query, key and value are calculated. Then the next token is predicted, and the new key and value are added to the cache.
- Next, `twice` is predicted and cached, and then `today`. The cache grows by one entry per step.

<Infographic src="/img/bits-llm/s6-kv-build-decode.svg" alt="Phase 2, decode. The prompt The dog bit the man twice goes into the LLM, which gives today. The KV cache holds seven entries. Tokens 1 to 4 from the prefill are in blue. Tokens 5 man, 6 twice and 7 today, added during decode, are in orange." caption="Where to look: 1. the blue entries at the bottom, built in prefill; 2. the orange entries above them, one added per decode step; 3. the word on the right of the LLM, the token being predicted." />

- In the prefill phase the KV cache is built for all the tokens of the prompt.
- In the decode phase, every new token generation adds to the KV cache.
- Summary from the slide:
  - The keys and values of the initial prompt and of every generated token are saved in the KV cache inside GPU memory, to avoid redundant calculation in future steps.
  - For the first output token, start with an empty KV cache and compute as many key and value sets as there are tokens in the prompt.
  - For every additional output token, one more set of key and value vectors is computed and added.
  - **Computation gets cheaper:** each key and value is computed once and then reused, so the work per step grows only linearly with the length.
  - **Memory grows linearly:** each new token appends to the cache. For long sequences and large LLMs, the cache can take a significant share of GPU memory.

## One KV cache per attention layer

<Infographic src="/img/bits-llm/s6-kv-per-layer.svg" alt="Three transformer blocks in a row, each with layer norm, attention, add, layer norm, feed forward and add. Beside the attention of each block is a box labelled KV cache. The input enters the first block and the output leaves the last." caption="Where to look: 1. the blue KV cache box next to the attention box in each of the three blocks; 2. the thick line that carries the activations from one block to the next." />

- There is a KV cache for each attention layer.
- If an LLM has 64 transformer layers, then every attention layer has its own cache.

## The problem: the cache grows

- Reader question: what problem does this create?
  - The first guess: the cache may explode with the vocabulary, because every key and value is cached.
  - It is not the vocabulary. It is related to the input prompt.
- The cache grows with the sequence length. As the sequence grows, the cache grows.
- Computational efficiency definitely improves, but the memory usage increases.
  - Each new token appends to the cache.
  - The maximum context length of a modern LLM is very large.
  - That much space has to be reserved for the cache, and the cache can also grow dynamically.
- When the input prompt grows, the memory requirement grows.
- And all of it has to fit inside GPU memory.
- To solve one problem, we run into another.
- Reader question: should we have a KV cache or not? Yes, we should, but with some compromise or solution on the memory side.
- Where it goes next: the inference bottleneck is essentially a KV cache problem.
  - The cache is essential. We do not want to repeat the computation of keys and values every time.
  - They must be stored somewhere, and that store is the cache.

## Is a KV cache needed in training?

- Reader question: do the keys and values need to be cached during training? No.
- In training, everything is computed together, in one iteration, over the whole input sequence. This is a vectorised operation.
  - There is no step where earlier keys and values must be repeated.
  - So there is nothing to store.
- In inference, the generation is sequential. The keys and values must be either stored or recomputed.
- So the KV cache problem is an inference problem. It does not arise in training.
- The cost of storing the cache is the memory problem that the next chapter takes up, together with the GPU memory it competes for.

## How big is the cache?

- The deck gives the formula for the cache size in bytes.

$$
\text{bytes} = \text{batch} \times \text{sequence length} \times 2 \times \text{layers} \times \text{KV heads} \times \text{head dimension} \times \text{bytes per value}
$$

In words: for each token, each layer and each KV head, store one key and one value vector, so the factor 2 stands for one K and one V.

- Batch size is the number of requests (users) handled at the same time.
- Slide values (fp16, so 2 bytes per value):

| | Llama 2 7B | Qwen3-8B | GPT-3 175B |
| --- | --- | --- | --- |
| Sequence length | 4,096 | 32,768 | 2,048 |
| Layers | 32 | 36 | 96 |
| KV heads | 32 | 8 | 96 |
| Head dimension | 128 | 128 | 128 |
| Bytes per token (computed) | 524,288 | 147,456 | 4,718,592 |
| Cache at batch 1 (computed) | 2.0 GiB | 4.5 GiB | 9.0 GiB |

- By hand for Llama 2 7B: $2 \times 32 \times 32 \times 128 \times 2 = 524{,}288$ bytes per token. Times 4,096 tokens gives $2{,}147{,}483{,}648$ bytes, which is 2.0 GiB.
- Slide notes:
  - GPT-3 has the shortest context of the three, yet by far the largest cache.
  - Qwen3-8B has an 8 times longer context, yet only 2.25 times more cache than Llama 2 7B at batch 1.
  - The reason is grouped-query attention, which cuts the KV heads from 32 to 8. It is covered in [MQA, GQA, MLA, quantisation and distillation](/docs/bits/llm-for-gen-ai/session-6/attention-variants-compression).
- For a 7 billion parameter model the weights take 14 GB and the cache 2 GB, so the total is about 16 GB. The total for each model is in the next chapter.

:::note Correction
- The deck writes the cache sizes as "GB", but they match $2^{30}$ bytes, which is a GiB.
- In decimal gigabytes (10 to the power 9) the three sizes are 2.15, 4.83 and 9.66.
- The difference is about 7 percent. For planning, either unit is fine, but do not mix them in one sum.
:::

## Code you can run

The first block reproduces the hand example: the output of one step, then one more step with a new key and value, to show that nothing old changes.

```python
import numpy as np

keys = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
values = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
query3 = np.array([1.0, 1.0])
scale = np.sqrt(2.0)


def attend(query, k, v):
    scores = k @ query / scale
    e = np.exp(scores - scores.max())
    weights = e / e.sum()
    return scores, weights, weights @ v


scores, weights, out = attend(query3, keys, values)
print("step 3 scores", scores.round(4), "weights", weights.round(4), "output", out.round(4))

new_key, new_value, query4 = np.array([0.0, 2.0]), np.array([7.0, 8.0]), np.array([2.0, 0.0])
cache_k = np.vstack([keys, new_key])
cache_v = np.vstack([values, new_value])
scores4, weights4, out4 = attend(query4, cache_k, cache_v)
print("step 4 scores", scores4.round(4), "weights", weights4.round(4), "output", out4.round(4))
print("rows read from the cache:", len(keys), "rows computed new:", 1)
print("old keys unchanged:", bool((cache_k[:3] == keys).all()), "old values unchanged:", bool((cache_v[:3] == values).all()))
print("score matrix without a cache:", len(cache_k), "x", len(cache_k), "| with a cache: 1 x", len(cache_k))
```

Expected output:

```text
step 3 scores [0.7071 0.7071 1.4142] weights [0.2483 0.2483 0.5035] output [3.5105 4.5105]
step 4 scores [1.4142 0.     1.4142 0.    ] weights [0.4022 0.0978 0.4022 0.0978] output [3.3911 4.3911]
rows read from the cache: 3 rows computed new: 1
old keys unchanged: True old values unchanged: True
score matrix without a cache: 4 x 4 | with a cache: 1 x 4
```

**Reading the output**

- Step 3 gives the hand numbers: scores 0.7071, 0.7071, 1.4142, weights 0.2483, 0.2483, 0.5035, output (3.5105, 4.5105).
- Step 4 uses the same three keys and values plus one new row. The old rows are identical, so a cache can hold them.
- The score "matrix" for the newest query is one row of 4 numbers. Without a cache the same step would build a 4 by 4 matrix.
- The weights always sum to 1: 0.4022 + 0.0978 + 0.4022 + 0.0978 = 1.

**Line by line**

- `scores.max()` is subtracted before the exponential. It keeps the numbers small and does not change the weights.
- `np.vstack` appends the new key and value as a new last row. That is the whole cache update.

The second block runs a toy single-head model two ways: recompute everything at each step, or use a cache. It counts the key and value rows and checks that the answers are the same.

```python
import numpy as np

rng = np.random.default_rng(0)
VOCAB, DIM = 40, 16
embed = rng.normal(size=(VOCAB, DIM))
wq, wk, wv = (rng.normal(size=(DIM, DIM)) / np.sqrt(DIM) for _ in range(3))
counts = {"kv_rows": 0, "score_entries": 0}


def softmax_rows(scores):
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def next_logits_no_cache(ids):
    x = embed[ids]
    q, k, v = x @ wq, x @ wk, x @ wv
    t = len(ids)
    counts["kv_rows"] += t
    counts["score_entries"] += t * t
    scores = q @ k.T / np.sqrt(DIM)
    scores[np.triu_indices(t, 1)] = -np.inf
    out = softmax_rows(scores) @ v
    return (x[-1] + out[-1]) @ embed.T


class CachedModel:
    def __init__(self):
        self.keys = np.empty((0, DIM))
        self.values = np.empty((0, DIM))

    def prefill(self, ids):
        x = embed[ids]
        q, self.keys, self.values = x @ wq, x @ wk, x @ wv
        t = len(ids)
        counts["kv_rows"] += t
        counts["score_entries"] += t * t
        scores = q @ self.keys.T / np.sqrt(DIM)
        scores[np.triu_indices(t, 1)] = -np.inf
        out = softmax_rows(scores) @ self.values
        return (x[-1] + out[-1]) @ embed.T

    def step(self, token):
        x = embed[token]
        q, k, v = x @ wq, x @ wk, x @ wv
        self.keys = np.vstack([self.keys, k])
        self.values = np.vstack([self.values, v])
        counts["kv_rows"] += 1
        counts["score_entries"] += len(self.keys)
        weights = softmax_rows(q @ self.keys.T / np.sqrt(DIM))
        return (x + weights @ self.values) @ embed.T


def generate(prompt, steps, cached):
    for key in counts:
        counts[key] = 0
    ids = list(prompt)
    model = CachedModel() if cached else None
    logits = model.prefill(ids) if cached else next_logits_no_cache(ids)
    history = [logits]
    for _ in range(steps):
        ids.append(int(np.argmax(logits)))
        logits = model.step(ids[-1]) if cached else next_logits_no_cache(ids)
        history.append(logits)
    return ids, np.array(history), dict(counts)


prompt = [3, 17, 8, 21]
for cached in (False, True):
    ids, history, used = generate(prompt, 3, cached)
    print("cache" if cached else "no cache", "ids", ids, used)
    if cached:
        gap = float(np.abs(history - reference).max())
        print("largest difference in logits between the two runs:", gap)
    else:
        reference = history
```

Expected output:

```text
no cache ids [3, 17, 8, 21, 21, 21, 21] {'kv_rows': 22, 'score_entries': 126}
cache ids [3, 17, 8, 21, 21, 21, 21] {'kv_rows': 7, 'score_entries': 34}
largest difference in logits between the two runs: 3.552713678800501e-15
```

**Reading the output**

- Both runs generate the same ids. The repeated `21` is a quirk of random toy weights, not a result about real models.
- The key and value rows are 22 without a cache and 7 with one. These are the hand counts: $4 + 12 + 6$ and $4 + 3$.
- The score entries are 126 and 34. Without a cache: $16 + 25 + 36 + 49$. With a cache: $16 + 5 + 6 + 7$.
- The logits differ by about $3.6 \times 10^{-15}$, which is rounding error. The cache changes the cost and not the answer.
- A wrong cache (for example one that forgot to append the new key) would show a large gap here, not a tiny one.

**Line by line**

- `scores[np.triu_indices(t, 1)] = -np.inf` is the causal mask. It sets every cell above the diagonal to minus infinity, so softmax gives it weight zero.
- `self.keys = np.vstack([self.keys, k])` is the cache update. The old rows are never touched.
- The cached `step` has no mask. The single query is the newest, and every cached key is from the past.

The third block times the two ways on a larger toy model. It shows where the cache helps: the later steps, not the first token.

```python
import time

import numpy as np

rng = np.random.default_rng(1)
VOCAB, DIM, PROMPT, STEPS = 200, 64, 128, 256
embed = rng.normal(size=(VOCAB, DIM))
wq, wk, wv = (rng.normal(size=(DIM, DIM)) / np.sqrt(DIM) for _ in range(3))


def attend(q, k, v, causal):
    scores = q @ k.T / np.sqrt(DIM)
    if causal:
        scores[np.triu_indices(len(q), 1)] = -np.inf
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return (e / e.sum(axis=-1, keepdims=True)) @ v


def run(cached):
    ids = list(rng.integers(0, VOCAB, size=PROMPT))
    start = time.perf_counter()
    x = embed[ids]
    keys, values = x @ wk, x @ wv
    out = attend(x @ wq, keys, values, True)
    token = int(np.argmax((x[-1] + out[-1]) @ embed.T))
    first_token_time = time.perf_counter() - start
    step_times = []
    for _ in range(STEPS):
        ids.append(token)
        begin = time.perf_counter()
        if cached:
            x_new = embed[token]
            keys = np.vstack([keys, x_new @ wk])
            values = np.vstack([values, x_new @ wv])
            out = attend((x_new @ wq)[None, :], keys, values, False)
            last = x_new + out[0]
        else:
            x = embed[ids]
            out = attend(x @ wq, x @ wk, x @ wv, True)
            last = x[-1] + out[-1]
        token = int(np.argmax(last @ embed.T))
        step_times.append(time.perf_counter() - begin)
    return first_token_time, np.array(step_times)


for cached in (False, True):
    run(cached)
    ttft, steps = run(cached)
    name = "with cache" if cached else "no cache  "
    print(name, "time to first token", round(ttft * 1000, 2), "ms;", "mean time per output token", round(float(steps.mean()) * 1000, 3), "ms;",
          "first 10 steps", round(float(steps[:10].mean()) * 1000, 3), "ms; last 10 steps", round(float(steps[-10:].mean()) * 1000, 3), "ms")

n = STEPS
print("projection rows without cache:", PROMPT + n * PROMPT + n * (n + 1) // 2, "with cache:", PROMPT + n)
```

Example output (the row counts are exact; the timings change on every machine and every run):

```text
no cache   time to first token 0.22 ms; mean time per output token 0.678 ms; first 10 steps 0.235 ms; last 10 steps 1.251 ms
with cache time to first token 0.21 ms; mean time per output token 0.027 ms; first 10 steps 0.026 ms; last 10 steps 0.028 ms
projection rows without cache: 65792 with cache: 384
```

**Reading the output**

- In this example output the time to first token is the same in both runs, about 0.2 ms. Prefill is the same work. The cache does not speed up the first token.
- Without a cache, the time per output token grew from 0.235 ms in the first ten steps to 1.251 ms in the last ten, about five times, as the sequence gets longer.
- With a cache, the time per token stayed near 0.027 ms from the first step to the last.
  - On average the cached run was about 25 times faster per token.
  - On a busy machine the numbers move, but the pattern holds: no-cache time grows with length, cached time stays flat.
- The row counts match the formulas: $128 + 256 \cdot 128 + 256 \cdot 257 / 2 = 65{,}792$ and $128 + 256 = 384$.
- This is a numpy run on a CPU with one head and one layer. On a GPU the cached step is limited by reading the weights and the cache, which is the next chapter.

**Line by line**

- `run(cached)` is called once before the timed run, so import and warm-up costs do not count.
- `(x_new @ wq)[None, :]` turns the single query into a matrix with one row, so the same `attend` function handles it.
- In the no-cache branch the whole sequence `ids` is projected again at every step. That is the waste in the slide.

The last block computes the size of the cache for the three models of the slide and for the effect of batch, data type and KV heads.

```python
GIB = 2 ** 30


def kv_bytes(batch, seq_len, layers, kv_heads, head_dim, dtype_bytes):
    return batch * seq_len * 2 * layers * kv_heads * head_dim * dtype_bytes


models = {
    "Llama 2 7B": dict(seq_len=4096, layers=32, kv_heads=32, head_dim=128),
    "Qwen3-8B": dict(seq_len=32768, layers=36, kv_heads=8, head_dim=128),
    "GPT-3 175B": dict(seq_len=2048, layers=96, kv_heads=96, head_dim=128),
}

for name, cfg in models.items():
    per_token = kv_bytes(1, 1, cfg["layers"], cfg["kv_heads"], cfg["head_dim"], 2)
    total = kv_bytes(1, cfg["seq_len"], cfg["layers"], cfg["kv_heads"], cfg["head_dim"], 2)
    print(name, "| bytes per token", per_token, "| KiB per token", round(per_token / 1024, 1),
          "| full context", cfg["seq_len"], "tokens =", round(total / GIB, 2), "GiB =", round(total / 1e9, 2), "GB")

llama = models["Llama 2 7B"]
qwen = models["Qwen3-8B"]
ratio = kv_bytes(1, qwen["seq_len"], qwen["layers"], qwen["kv_heads"], qwen["head_dim"], 2) / kv_bytes(1, llama["seq_len"], llama["layers"], llama["kv_heads"], llama["head_dim"], 2)
print("Qwen3-8B over Llama 2 7B at batch 1:", round(ratio, 3), "with a context", qwen["seq_len"] // llama["seq_len"], "times longer")
print("Qwen3-8B with 32 KV heads instead of 8:", round(kv_bytes(1, qwen["seq_len"], qwen["layers"], 32, qwen["head_dim"], 2) / GIB, 2), "GiB")

for batch in (1, 4, 16):
    print("Llama 2 7B, batch", batch, ":", round(kv_bytes(batch, llama["seq_len"], llama["layers"], llama["kv_heads"], llama["head_dim"], 2) / GIB, 2), "GiB")
for dtype_bytes, name in ((4, "fp32"), (2, "fp16"), (1, "int8")):
    print("Llama 2 7B", name, ":", round(kv_bytes(1, llama["seq_len"], llama["layers"], llama["kv_heads"], llama["head_dim"], dtype_bytes) / GIB, 2), "GiB")
```

Expected output:

```text
Llama 2 7B | bytes per token 524288 | KiB per token 512.0 | full context 4096 tokens = 2.0 GiB = 2.15 GB
Qwen3-8B | bytes per token 147456 | KiB per token 144.0 | full context 32768 tokens = 4.5 GiB = 4.83 GB
GPT-3 175B | bytes per token 4718592 | KiB per token 4608.0 | full context 2048 tokens = 9.0 GiB = 9.66 GB
Qwen3-8B over Llama 2 7B at batch 1: 2.25 with a context 8 times longer
Qwen3-8B with 32 KV heads instead of 8: 18.0 GiB
Llama 2 7B, batch 1 : 2.0 GiB
Llama 2 7B, batch 4 : 8.0 GiB
Llama 2 7B, batch 16 : 32.0 GiB
Llama 2 7B fp32 : 4.0 GiB
Llama 2 7B fp16 : 2.0 GiB
Llama 2 7B int8 : 1.0 GiB
```

**Reading the output**

- The three sizes are 2.0, 4.5 and 9.0 GiB, which are the numbers of the slide table (shown there as GB).
- The ratio is 2.25 although the context is 8 times longer. Qwen3-8B keeps 8 KV heads where Llama 2 7B keeps 32, and that factor 4 eats most of the factor 8.
- With 32 KV heads instead of 8, the same Qwen3-8B context would need 18.0 GiB, which is 4 times more.
- A batch of 16 requests multiplies the cache by 16: 32 GiB for a 7B model. This is the case where the cache, not the weights, fills the GPU.
- Halving the bytes per value halves the cache. int8 gives 1.0 GiB.

**Line by line**

- The factor `2` inside `kv_bytes` is one K and one V per head, per layer.
- `per_token` is the same function with a batch of 1 and a length of 1. The cache is linear in length, so the total is that times the length.
- The sizes assume one cache entry per KV head. A model that shares keys across heads changes only `kv_heads`.

## Lab

- The lab walks through decoding one step at a time. Each row of the grid is one step, and each column is one token.
- It shows what the cache saves, and how many bytes the cache holds for three real model sizes.
- An earlier lab, in [Quantization, KV cache and PagedAttention](/docs/bits/conversational-ai/session-5/quantization-and-kv-cache), shows memory growth and paged blocks. This one shows the computation, step by step.

<BitsKvCacheStepLab />

**What each control does**

- **Play, Step, Reset**: run through the prefill row and then the decode rows one at a time.
- **KV cache on**: switch between reading old rows from the cache (R) and recomputing them (W).
- **prompt tokens**: how many tokens the prompt has, 2 to 8 (default 4).
- **decode steps**: how many decode steps to show, 1 to 8 (default 3).
- **model size**: sets the bytes per token for the memory line (Llama 2 7B, Qwen3-8B, GPT-3 175B).
- **batch**: the number of requests that share the GPU, 1, 4 or 16.
- **show data**: a table of the numbers per step.

**Try it yourself**

1. Keep the defaults and press Step until the third decode row.
   - With the cache on, the running totals are 7 K,V rows and 34 score entries.
   - Switch the cache off: they become 22 and 126. These are the code block numbers.
2. Set the prompt to 8 and the decode steps to 8, then go to the last row.
   - With the cache: 16 rows and 164 scores.
   - Without: 108 rows and 1,356 scores. The no-cache work grows faster than the length.
3. Go back to 4 prompt tokens and 3 decode steps.
   - With Llama 2 7B the memory line shows 7 tokens at 524,288 bytes: 3.50 MiB.
   - Pick GPT-3 175B: 31.50 MiB. Pick Llama 2 7B and a batch of 16: 56.00 MiB.
   - The cache grows with tokens, with model size and with batch.

## Common mistakes

1. **Thinking the KV cache makes the first token faster.**
   - It feels right because the cache is called an optimisation.
   - Instead: prefill has no earlier keys and values to reuse. The cache speeds up every token after the first.
2. **Caching the queries as well.**
   - It feels right because "cache everything reused" sounds safe.
   - Instead: the query of an earlier token is never needed again. Only keys and values are read by later tokens.
3. **Assuming the cache is free.**
   - It feels right because it saves computation.
   - Instead: it grows by one entry per token in every layer, and it competes with the weights for GPU memory.
4. **Expecting a cache in training.**
   - It feels right because the same attention runs in training.
   - Instead: training computes the whole sequence at once, so there is no repeated work to save.
5. **Thinking the cache means each step reads fewer numbers.**
   - It feels right because less is computed.
   - Instead: each step still reads every cached key and value. The cache saves recomputation, not reading.

## Practice questions

:::note Added for this site
These questions are written for this site. They are not from the class.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Which phase is compute-bound and which is memory-bandwidth-bound? Name the metric of each.</summary>

- Prefill is compute-bound, and its metric is time to first token.
- Decode is memory-bandwidth-bound, and its metric is time per output token.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why is the query not cached?</summary>

- The new token is the only one whose query is needed, and old queries are never used again.
- Keys and values of old tokens are needed by every later token, so they are cached.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> A prompt has 4 tokens and 3 decode steps follow. How many key and value pairs are computed with a cache and without?</summary>

- With a cache: 4 + 3 = 7.
- Without a cache: 4 for the prefill, then 5, 6 and 7 for the three steps, which is 22.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> In the toy timing run, the time to first token was the same with and without the cache. Why?</summary>

- The prompt is processed once either way, with no earlier keys and values to reuse.
- The cache pays off from the second token on.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A model has 24 layers, 16 KV heads, head dimension 64 and stores fp16. How big is the cache for 2,000 tokens at batch 1?</summary>

- Bytes per token: $2 \times 24 \times 16 \times 64 \times 2 = 98{,}304$.
- Times 2,000 tokens gives 196,608,000 bytes.
- That is 187.5 MiB, because $196{,}608{,}000 / 2^{20} = 187.5$.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Llama 2 7B uses a 2.0 GiB cache at 4,096 tokens and batch 1. What is it at batch 8?</summary>

- The cache is linear in batch, so 8 times 2.0 is 16 GiB.
- That is more than the 14 GB of fp16 weights of the 7B model. At a large batch the cache can be the biggest item in memory.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Why can a training run skip the KV cache, and what does it do instead of caching?</summary>

- Training has the whole target sequence, so it computes all positions in one parallel pass with a causal mask.
- Every key and value is computed once in that pass, so no step repeats earlier work.
- Inference does not know the next token yet, so the work is split into steps, and the cache carries earlier work from step to step.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Qwen3-8B has an 8 times longer context than Llama 2 7B but only 2.25 times the cache. Use the formula to explain, and say what the cache would be with 32 KV heads.</summary>

- The ratio is length 8 times, layers 36 over 32 (1.125 times), KV heads 8 over 32 (0.25 times), the rest equal.
- $8 \times 1.125 \times 0.25 = 2.25$.
- With 32 KV heads, the heads factor becomes 1, so the cache is 4 times larger: 18.0 GiB.

</details>

## Go deeper

- Deck "CS 6 LLM Optimization I" (slides 4 to 15, 19 and 20), the source of the figures and the size formula.
- The Hugging Face blog post on inference, credited on the two-phase figure. Not opened for this chapter.
- Model configuration files of the models named in the table give layers and KV heads. They were not opened for this chapter. The values here are the deck's.

:::warning Not checked here
- The values for layers, KV heads and head size of the three models are taken from the deck. They were not checked against the model cards.
- The toy timings come from a CPU numpy run. They show the shape of the effect, not GPU speed.
:::

## Check yourself

- I can say what happens in prefill and in decode, and which metric belongs to each.
- I can explain why decoding cannot be run in parallel.
- I can show with a three-token example that only the last row of attention is new at each step.
- I can say why keys and values are cached but queries are not.
- I can count the key and value rows with and without a cache for a given prompt and number of steps.
- I can compute the size of the KV cache from layers, KV heads, head dimension, length, batch and bytes per value.

## Where to go next

- Next: [Inference bottlenecks and GPU memory](/docs/bits/llm-for-gen-ai/session-6/bottlenecks), where the cache competes with the weights for GPU memory.
- Related: [Decoding recap and temperature examples](/docs/bits/llm-for-gen-ai/session-6/decoding-recap), the sequential loop that the cache speeds up.
