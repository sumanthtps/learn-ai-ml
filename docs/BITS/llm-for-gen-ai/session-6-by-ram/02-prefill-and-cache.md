---
id: "bits-llm-ram-s6-cache"
title: "Inside the KV cache, one token at a time"
sidebar_label: "2 · The KV cache by hand"
sidebar_position: 2
slug: "/bits/llm-for-gen-ai/session-6-by-ram/prefill-and-cache"
description: "Calculate the query, key and value for The cat sat and follow the fox prompt through GPT-2."
tags: ["bits", "llm-inference"]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 6 · Prof. Prasad P. Ramanathan · 5 December 2026.

## “The dog bit”: which attention row produces the next prediction?

- Start with three positions: `The` is position 1, `dog` is position 2 and `bit` is position 3. We want the distribution of the word **after bit**. Which of the three positions is asking for information now? Position 3.
- Recall the roles. A **query** expresses what a position needs. Each **key** makes something about its position available for matching. Its corresponding **value** contains information that the position can contribute.
- The usual scaled attention operation is `softmax(QKᵀ/√dₖ)V`. In words: compare queries with keys, scale those comparisons by the square root of the key width, turn them into weights, and mix the values.
- Look specifically at the bottom row. The three comparisons are `q₃ · k₁`, `q₃ · k₂` and `q₃ · k₃`. In words: the query for `bit` asks about `The`, then `dog`, then `bit` itself. Keep the three scores separate.
- Divide each score by the same scale, then apply softmax **across this row**. Call the three attention weights `a₃₁,a₃₂,a₃₃`. In words: these are the shares that the third position assigns to the first, second and third values.
- The attention output at the third position is `a₃₁v₁ + a₃₂v₂ + a₃₃v₃`. In words: weight each value by its share and add the vectors. The remaining network and vocabulary head produce logits, one score per possible next token. Greedy decoding takes the highest-scoring token.

<Infographic src="/img/bits-llm/s6-kv-last-row.svg" alt="A triangular grid of query and key scores for The dog bit. The third row contains all three comparisons needed by bit." caption="Read across row three. Now look above it: q₁ and q₂ have already asked their questions." />

## What gets used again when the next token arrives?

- Look back at that last computation. Where did `k₁,v₁` come from? They were computed when the model processed `The`. Where did `k₂,v₂` come from? They were computed for `dog`. Both pairs are needed again when `bit` asks its question.
- Do we need the **old queries** for this new row? No. `q₁` was used to construct row 1, and `q₂` to construct row 2. All three entries in row 3 begin with **q₃**. Saving `q₁` would not help calculate any of them.
- The next token still needs new projections of its own. Compute its Q, K and V, keep the new K and V beside the earlier pairs, and use the new Q to read the available history.
- **Trace four positions without a cache.** On step one, project the first token. On step two, project the first and second. On step three, project all three. On step four, project all four. The first token’s projections have been paid for four times.
- **Trace the same four with a cache.** Step one still costs one new pair. Step two creates only the second pair, step three only the third, and step four only the fourth. The earlier rows are available to read every time.
- The uncached count is `1 + 2 + 3 + 4 = 10`. For `n` positions it is `n(n + 1)/2`. With caching the count is `1 + 1 + 1 + 1 = 4`, or `n` in general. In words: counting K,V projection rows across generation gives quadratic growth if we rebuild every prefix and linear growth if we append each row once.
- Be precise about **which work** has become one row per step. The newest query still has to compare itself with keys for the entire retained prefix. At step four it has four keys to read, even though only one pair was newly projected.

<Infographic src="/img/bits-llm/s6-kv-no-cache.svg" alt="Successive uncached steps rebuild prefixes of lengths one, two, three and four." caption="Count the appearances of the first K,V pair down the diagram. Then count how many different pairs there actually are." />

### Follow “The dog bit the man twice” through memory

- Prefill **“The dog bit the”**. All four prompt positions are known together. Each attention layer can compute its four K,V pairs and place them in its cache.
- Suppose the model chooses `man`. Append it to the input. When the model processes `man`, it adds that position’s K,V pair. The four prompt pairs stay where they are.
- Suppose the next prediction is `twice`. Processing `twice` extends the cache again. If the continuation is `today`, processing it adds another pair. Every step adds history that a later query may read.
- That history has to live somewhere. The cache grows in GPU memory as the generated sequence gets longer. A request that fitted comfortably at prefill can later run short of memory.

<Infographic src="/img/bits-llm/s6-kv-build-decode.svg" alt="Cache rows for the original prompt remain in place as man, twice and today extend the sequence." caption="Track the prompt rows across steps. The new word appends a row to the same layer’s cache." />

- **Why do we say the query changes?** Think of each new token asking, “Which earlier positions matter to me?” A word may need information about its subject, a noun, a verb or something a pronoun refers to. The earlier keys advertise features against which this new query can match. They need not learn new features merely because another word arrived.
- **If there are millions of requests, how much history can be kept?** Available device memory puts a limit on how many live sequences and how many positions can be held. A serving system accounts for the part of the pool used by each request.
- **What happens to a very long conversation?** Keeping only recent context makes older words unavailable to the next query. Evicting previously computed K,V rows is a different choice: if the original input tokens are retained, those rows can be recomputed.
- **Who handles compaction?** The serving system manages the allocation. Reserving one large region for every possible continuation wastes space when answers end early. Smaller blocks provide another way to manage growth. The block mapping comes later in this session.

## “The cat”: build the two caches by hand

- Each input embedding is multiplied by three learned weight matrices, **WQ**, **WK** and **WV**. The causal mask explains why the previous results survive. Token 1 could see only itself when it was processed. Appending token 2, token 3 or token 100 cannot give token 1 access to any of those later positions.
- Take the two-token prompt **“The cat”**. Use `The = [1,0]` and `cat = [0,1]`. These integers make the arithmetic visible. A real weight can just as easily be a fraction such as 0.332211 or 0.0928.
- Use row vectors. WQ has rows [1,0] and [0,1]. WK has rows [1,1] and [0,1]. WV has rows [2,0] and [1,1]. These three matrices stay fixed throughout the example.
- These toy matrices are a Gemini-generated arithmetic example. The integer entries make it possible to check every multiplication by hand. Follow the operations even when a displayed result looks plausible, especially the scaling before softmax.
- **First input, The.** Its embedding [1,0] selects the first row of each weight matrix.
  - Query: `1[1,0] + 0[0,1] = [1,0]`.
  - Key: `1[1,1] + 0[0,1] = [1,1]`.
  - Value: `1[2,0] + 0[1,1] = [2,0]`.
  - In words: put **[1,1]** in the first K-cache row and **[2,0]** in the first V-cache row.
- **Second input, cat.** Its embedding [0,1] selects the second row.
  - Query: `0[1,0] + 1[0,1] = [0,1]`.
  - Key: `0[1,1] + 1[0,1] = [0,1]`.
  - Value: `0[2,0] + 1[1,1] = [1,1]`.
  - In words: the K cache now contains **[1,1], [0,1]**. The V cache contains **[2,0], [1,1]**, in that same token order.
- This is still prefill. Both tokens came from the prompt. Suppose the model uses the resulting representation to pick `sat` as the next token.

## “Sat”: append one row, then read three

- The input is now “The cat sat”. Without caching, a straightforward full-prefix loop multiplies the embeddings for `The`, `cat` and `sat` by the projection matrices. The results for the first two are exactly the ones we just wrote down.
- With caching, take only the new embedding, `sat = [1,1]`. Multiply it by the same three weight matrices. An input of [1,1] adds their two rows.
  - Query: `[1,0] + [0,1] = [1,1]`.
  - Key: `[1,1] + [0,1] = [1,2]`.
  - Value: `[2,0] + [1,1] = [3,1]`.
  - In words: append [1,2] to K and [3,1] to V. Both caches now have three rows. The new query stays available for the current calculation.

<Infographic src="/img/bits-llm-ram-s6/cache.svg" alt="All three projections for The, cat and sat, distinguishing old cache rows from the appended row." caption="Cover the sat row to recover the prefill state. Uncover it and trace the last query against the three keys." />

- **Score each key.** With `q₃ = [1,1]`, the dot products are `1×1 + 1×1 = 2`, `1×0 + 1×1 = 1` and `1×1 + 1×2 = 3`. In words: three comparisons, one for each visible position.
- **Apply softmax.** Using the raw scores [2,1,3] gives weights about [0.245, 0.090, 0.665]. Weight the first value [2,0], the second [1,1] and the third [3,1]. The result rounds to **[2.58, 0.76]**, the pair used in the worked discussion.
- A vocabulary head could turn the resulting hidden state into a prediction such as `on`, continuing “The cat sat on …”. Those two output coordinates themselves are not a vocabulary word.

:::note Correction

- The earlier attention equation also specifies division by `√dₖ`. Here `dₖ = 2`. Dividing first gives scores [1.414, 0.707, 2.121] and weights [0.284, 0.140, 0.576].
- Now weight the three values. The first coordinate is approximately `0.568 + 0.140 + 1.728 = 2.436`. The second is `0 + 0.140 + 0.576 = 0.716`. In words: **[2.44, 0.72]** is the rounded scaled answer. **[2.58, 0.76]** uses unscaled scores. Reusing the cache changes neither calculation.

:::

- There are two distinct matrices growing together. “KV cache” is their collective name. At the next position we again compute one new pair, append it, and read the expanded history.
- That explains a trade. Recomputing all the old rows spends arithmetic. Saving them avoids repeated arithmetic, but now every later query must fetch those rows. For a large model the cache itself can occupy tens of gigabytes.
- This is why more techniques appear even after KV caching has solved its first problem. Grouped-query attention and latent attention can change how much state is kept. Paging changes how it occupies memory. The cache is stored in VRAM, and reading it across the high-bandwidth memory interface can become the limiting operation.
- **Is there just one pair of caches for the entire model?** Each attention layer produces its own K and V. A decoder with 16 or 32 attention layers therefore has a separate pair at every such layer. Carrying one layer’s vectors to the next as if they were interchangeable would give different attention scores.
- A compact way to check your reasoning on paper: when working on token 3, compute `q₃,k₃,v₃`; fetch `k₁,v₁` and `k₂,v₂`. Being able to explain that choice matters more than punching a long list of numbers into a calculator.

## Does the saving show up on a real model? The fox prompt

- Try the **GPT-2** example associated with *Transformers in Practice*. The small public checkpoint has **12 transformer blocks**. That makes it possible to inspect an actual autoregressive model layer by layer.
- Use the prompt **“The quick brown fox jumped over the”**. Run a forward pass. The last position produces a logit for every vocabulary token. Taking the largest logit, the greedy rule, gives **fence**.
- What if we look at the top ten instead of taking only the top one? **Fence**, **edge** and **railing** all make sense after “jumped over the”. The reproduced ranking continues with *wall, table, tree, top, counter, ground, side*. Inspecting that list does not yet sample from it.
- Choose the top word and append it. Now ask the same model for **30 new tokens**. Use greedy decoding on both runs so that a difference in word choice cannot explain a difference in speed.
  - In the **naive loop**, feed the complete growing prefix every time. The later passes have more positions to process than the early ones.
  - In the **cached loop**, process the same prompt once, retain its layer caches, then feed one new token at a time with the saved state.
- At the first prediction both approaches must read the original prompt. There is no prior cache to save work. The separation appears **after prefill**. With more generated tokens, the naive loop has more history to redo.
- Read the comparison in that order: check the first word, check that the full continuation agrees, then compare time for the later steps. 

:::note Added for this site

- The two runs reproduced all 30 token IDs exactly. One two-thread CPU run took **0.573 s** for the 29 post-prefill steps without the cache and **0.229 s** with it. 

:::

- The next question is why data movement can be the limit even after this saving.

## Where to go next

- Continue with [What fits on the GPU, and what has to move?](/docs/bits/llm-for-gen-ai/session-6-by-ram/gpu-memory).
