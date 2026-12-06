---
id: "bits-llm-ram-s6-reference"
title: "Session 6 revision sheet and runnable examples"
sidebar_label: "Revision sheet and practice"
sidebar_position: 99
slug: "/bits/llm-for-gen-ai/session-6-by-ram/cheatsheet"
description: "Revisit the worked numbers with the cache and draft labs, five runnable examples and six practice questions."
tags: ["bits", "llm-inference"]
---

import BitsKvCacheStepLab from '@site/src/components/viz/BitsKvCacheStepLab';
import BitsSpecDecodeLab from '@site/src/components/viz/BitsSpecDecodeLab';

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 6 · Prof. Prasad P. Ramanathan · 5 December 2026.

:::note Added for this site

- Use these exercises after the five chapters or jump straight to a number you want to check. The Python examples are independent reproductions. The draft and cache labs let you change one choice at a time.

:::

## Recall the worked numbers

- **One new query.** For the third position of **The dog bit**, compare its query with three keys and mix three values. The previous queries can be set aside. The previous keys and values are still needed.
- **One scale factor.** For **The cat sat**, scaling the scores gives **[2.436, 0.716]**. Leaving out the scale gives **[2.575, 0.755]**. Matching cached and uncached answers alone would miss that mistake.
- **Two memory budgets.** At two bytes per parameter, 7B weights plus a 2 GB cache need **16 GB**. A 175B model plus a 9 GB cache needs **359 GB** before other overheads.
- **Two draws.** With target **0.30** and draft **0.50**, the rejection threshold is **0.40**. The draw **0.25** rejects mat. A separate draw chooses floor with probability **6/7** or lawn with probability **1/7**.
- **One table lookup.** With four slots per block and table **[7, 1, 5]**, token index **8** occupies block **5**, offset **0**. Three slots are still free in that last block.

## Try the two labs

### Try the cache one step at a time

<BitsKvCacheStepLab />

**What each control does.** Prompt tokens sets the prefill length. Decode steps sets the number of later rows. Step, Play/Pause and Reset move through them. KV cache on changes which cells are reused. Model size sets the bytes per token. Batch counts independent sequences. Table view lists the same counts as the picture.

**Try it yourself.**

1. Leave the four-token prompt and default model at prefill. Four new rows occupy **2.00 MiB**. There is nothing to reuse yet.
2. Press Step once. The cached run adds one row and holds **2.50 MiB**. Turn the cache off at this step and all five rows are computed again.
3. At this same step set batch to four. The cache rises to **10.00 MiB** because four sequences need history. The weights remain shared.

### Try the rejection yourself

<BitsSpecDecodeLab />

**What each control does.** Drafted word changes position two. Draw **u** decides whether it is rejected. Draw **v** selects its replacement. Acceptance rate **alpha** and draft length **k** change the pass-count estimate. Step, Play/Pause and Reset move through the decision. Table view shows each position’s outcome.

**Try it yourself.**

1. Start at `mat`, u = 0.25 and v = 0.50. Step through rejection and replacement. You get **the floor** and the third draft token is discarded.
2. Change only u to **0.60**. The threshold is 0.40, so `mat` survives. The third position can now be checked because its prefix is still valid.
3. Restore u = **0.25** and change v to **0.90**. Rejection still happens, but the second draw lands beyond 6/7, so the word becomes **lawn**. This is why selecting the most likely replacement would fail.

## Code you can run

:::note Added for this site

These are independent reproductions. The numerical checks use NumPy 1.26.4. The GPT-2 check uses PyTorch 2.2.2 and Transformers 4.51.3. GPT-2’s public checkpoint is MIT-licensed. The first model run downloads its weights unless a local checkpoint directory is supplied.

:::

First compare the final query against the complete prefix and against the appended cache.

```python
import numpy as np

print("NumPy", np.__version__)
tokens = ["The", "cat", "sat"]
embeddings = np.array([[1, 0], [0, 1], [1, 1]])
wq = np.eye(2)
wk = np.array([[1, 1], [0, 1]])
wv = np.array([[2, 0], [1, 1]])


def project(rows):
    return rows @ wq, rows @ wk, rows @ wv


def attend(query, keys, values, scale):
    scores = query @ keys.T / scale
    numerators = np.exp(scores - scores.max())
    weights = numerators / numerators.sum()
    return scores, weights, weights @ values


prompt = embeddings[:2]
queries, old_keys, old_values = project(prompt)
for token, q, k, v in zip(tokens, queries, old_keys, old_values):
    print(token, "Q", q, "K", k, "V", v)

query, new_key, new_value = project(embeddings[2])
keys = np.vstack([old_keys, new_key])
values = np.vstack([old_values, new_value])
print("sat", "Q", query, "K", new_key, "V", new_value)

for scale in [np.sqrt(query.size), 1.0]:
    scores, weights, output = attend(query, keys, values, scale)
    print("scale", round(scale, 3), "scores", scores.round(3))
    print("weights", weights.round(3), "output", output.round(3))

all_queries, all_keys, all_values = project(embeddings)
assert np.array_equal(keys, all_keys)
assert np.array_equal(values, all_values)
cached = attend(query, keys, values, np.sqrt(query.size))[2]
full = attend(all_queries[-1], all_keys, all_values, np.sqrt(query.size))[2]
np.testing.assert_allclose(cached, full)
print("full vs cache maximum difference", np.max(np.abs(cached - full)))
```

**Reading the output.** `sat` adds K = [1,2] and V = [3,1]. Both scaled paths agree exactly in this run. Switching off scaling gives [2.575, 0.755] at three decimal places. A mismatch between cached and full paths would signal stale rows or a wrong projection.

**Line by line.**

- `np.vstack` appends a row for the new position and preserves the prefix order.
- Subtracting the largest score before exponentiating preserves softmax and keeps the intermediate numbers small.

Now repeat the fox prompt with the same model and choice rule on both paths.

```python
import os
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(2)
checkpoint = os.environ.get("GPT2_CHECKPOINT", "openai-community/gpt2")
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(checkpoint).eval()
prompt = "The quick brown fox jumped over the"
ids = tokenizer(prompt, return_tensors="pt").input_ids


@torch.inference_mode()
def generate(cached):
    prefix = ids.clone()
    previous = None
    times = []
    for step in range(30):
        inputs = prefix[:, -1:] if cached and step else prefix
        start = perf_counter()
        out = model(inputs, past_key_values=previous, use_cache=cached)
        logits = out.logits[0, -1]
        if step == 0:
            print("top ten", [tokenizer.decode(i) for i in logits.topk(10).indices.tolist()])
        next_id = logits.argmax().view(1, 1)
        times.append(perf_counter() - start)
        prefix = torch.cat((prefix, next_id), dim=1)
        previous = out.past_key_values
    return prefix, times


plain, plain_times = generate(False)
cached, cached_times = generate(True)
assert torch.equal(plain, cached)
print("blocks", model.config.n_layer, "prompt IDs", ids.shape[1])
print("greedy continuation", tokenizer.decode(cached[0, ids.shape[1]:]))
for name, times in [("full prefix", plain_times), ("cached", cached_times)]:
    print(name, "29 decode steps, seconds", round(sum(times[1:]), 3))
```

**Reading the output.** The 12-block checkpoint tokenised the prompt into seven IDs. Both loops produced the same 30 new IDs. The top ten, in order, were *fence, edge, railing, wall, table, tree, top, counter, ground, side*. One two-thread CPU run spent 0.573 seconds on the 29 post-prefill steps with the full prefix and 0.229 seconds with the cache. Other machines will give different times.

**Line by line.**

- `prefix[:, -1:]` sends one new input ID when the rest is already represented in the cache.
- `argmax` makes both choices deterministic. Comparing all IDs catches a wrong cache even if the first word is right.
- The timing excludes the first pass, when both paths have to process the prompt.

Finally, count projected rows and calculate the capacity examples without allocating a large model.

```python
from math import ceil

import numpy as np


def count_projections(prompt_tokens, steps):
    lengths = np.arange(prompt_tokens, prompt_tokens + steps + 1)
    cached_rows = prompt_tokens + steps
    return lengths.tolist(), int(lengths.sum()), cached_rows


for prompt, steps in [(1, 3), (2, 1), (4, 0), (4, 1), (4, 3)]:
    lengths, naive, cached = count_projections(prompt, steps)
    print("prefix lengths", lengths, "all rows", naive, "cached rows", cached)


def capacity(parameters_billion, bytes_per_weight, cache_gb, card_gb):
    weights_gb = parameters_billion * bytes_per_weight
    total_gb = weights_gb + cache_gb
    cards = ceil(total_gb / card_gb)
    return weights_gb, total_gb, cards


for parameters, assumed_cache, card in [(7, 2, 40), (175, 9, 80)]:
    weights, total, cards = capacity(parameters, 2, assumed_cache, card)
    print(parameters, "billion:", weights, "GB weights,", total, "GB total,", cards, "cards")

print("70B FP32 weights, GB", 70 * 4)
print("8B FP16 weights, GB", 8 * 2)


def cache_mib(tokens, sequences):
    layers = 32
    kv_heads = 32
    head_width = 128
    bytes_per_value = 2
    bytes_per_token = 2 * layers * kv_heads * head_width * bytes_per_value
    return tokens * sequences * bytes_per_token / 2**20


for length, batch in [(4, 1), (5, 1), (5, 4)]:
    print("length", length, "batch", batch, "cache MiB", cache_mib(length, batch))
```

**Reading the output.** Prefixes of length 1 through 4 cost 10 projected K,V rows if rebuilt and four if retained. For a four-token prompt and three additional steps, the corresponding counts are 22 and seven. The 175-billion example gives 359 GB and five cards.

**Line by line.**

- `ceil` rounds the card count upwards. A fraction of an additional card still needs capacity somewhere.
- The first factor of two in `bytes_per_token` counts keys and values. The final factor counts bytes per stored scalar. MiB divides bytes by 2²⁰.

:::note Added for this site

These two offline experiments use NumPy 1.26.4. The first fixes the two uniform draws so that you can reproduce both branches. The second labels cache positions with integers so you can check their order without a model or GPU.

:::

Run the four-word sampler and test whether it gives the target back over **all** possible draws.

```python
import numpy as np

vocabulary = np.array(["floor", "mat", "rug", "lawn"])
target = np.array([0.50, 0.30, 0.15, 0.05])
draft = np.array([0.20, 0.50, 0.30, 0.00])
np.testing.assert_allclose([target.sum(), draft.sum()], 1)


def replacement_distribution(p, q):
    surplus = np.maximum(p - q, 0)
    return surplus, surplus / surplus.sum()


surplus, replacement = replacement_distribution(target, draft)
print("surplus", surplus, "total", round(surplus.sum(), 2))
print("replacement", replacement.round(3))


def check(word, coin, replacement_draw):
    index = vocabulary.tolist().index(word)
    assert draft[index] > 0
    reject = max(0, 1 - target[index] / draft[index])
    if coin >= reject:
        return "keep", word
    picked = np.searchsorted(replacement.cumsum(), replacement_draw, side="right")
    return "replace", str(vocabulary[picked])


for word, u, v in [("mat", .25, .50), ("mat", .60, .50),
                   ("mat", .25, .90), ("floor", .25, .50)]:
    print(word, u, v, check(word, u, v))

kept_mass = np.minimum(target, draft)
rejection_mass = 1 - kept_mass.sum()
recovered = kept_mass + rejection_mass * replacement
np.testing.assert_allclose(recovered, target)
print("output distribution", recovered.round(2))

wrong = kept_mass.copy()
wrong[replacement.argmax()] += rejection_mass
print("always taking the largest replacement gives", wrong.round(2))
```

**Reading the output.** The positive surplus sums to 0.35. The replacement probabilities round to [0.857, 0, 0, 0.143]. The four checks replace with `floor`, keep `mat`, replace with `lawn` and keep `floor`, respectively. The exact output distribution equals [0.50, 0.30, 0.15, 0.05].

**Line by line.**

- `np.minimum` counts how much probability each draft token can keep before any replacement.
- `searchsorted` locates the second draw within the cumulative replacement probabilities.
- `wrong` deliberately puts every rejection on the most likely replacement. Its 0.55 for `floor` exposes the error.

Now write nine positions through the Alan Turing block table and read them back.

```python
from math import ceil

import numpy as np


def address(token, block_size, table):
    logical, offset = divmod(token, block_size)
    return table[logical], offset


def occupancy(length, block_size):
    allocated = ceil(length / block_size) * block_size
    return allocated, allocated - length


block_size = 4
logical_to_physical = [7, 1, 5]
physical = np.full((8, block_size), -1)
for token in range(9):
    block, offset = address(token, block_size, logical_to_physical)
    physical[block, offset] = token

for logical, block in enumerate(logical_to_physical):
    used = np.count_nonzero(physical[block] >= 0)
    print("logical", logical, "physical", block, "occupied", used)

restored = [int(physical[address(i, block_size, logical_to_physical)])
            for i in range(9)]
assert restored == list(range(9))
print("logical order", restored)
print("reserved and unused", occupancy(9, block_size))

larger_table = [127, 43, 891]
for first in (0, 16, 32):
    last = first + 15
    print(first, "through", last, "in physical block", address(first, 16, larger_table)[0])

for length in (8, 9, 12, 13):
    allocated, slack = occupancy(length, 4)
    assert 0 <= slack < 4
    print(length, "tokens use", allocated, "slots with", slack, "unused")
```

**Reading the output.** Blocks 7, 1 and 5 hold four, four and one values. Reading through the table returns 0 through 8 in order. Nine tokens reserve 12 slots and leave three unused. When the request reaches 12 tokens, slack falls to zero.

**Line by line.**

- `divmod` gives the logical block and its offset in one operation.
- The table maps only the block number. The offset is the same inside the physical block.
- `-1` marks an empty slot, so the token labelled zero is counted as occupied.

## Common mistakes

- **Counting tokens instead of projections.** Four output steps feels like four calculations. Trace how many old rows a full-prefix loop processes at each step.
- **Saving all earlier queries.** They look as expensive as keys to construct. For the next output, identify the one query that will actually be used.
- **Reading a cache budget as a model constant.** A model name fixes some dimensions. Context length, precision and concurrent requests still determine bytes.
- **Using the raw difference for the coin.** Subtracting 0.30 from 0.50 gives 0.20. The coin needs a probability *conditional on mat having been proposed*, so divide by 0.50 to get 0.40.
- **Keeping the suffix after a correction.** Its scores were computed together and look ready. Check which prefix each score assumed before accepting it.
- **Equating logical and physical order.** The tokens form a sentence, so contiguous addresses seem natural. Use the request’s table for each block boundary.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Which vector for “cat” will the query for “sat” compare itself with?</summary>

Its key [0,1]. After softmax, the resulting weight multiplies the value [1,1]. The old query for “cat” has already served its purpose.

</details>

<details>
<summary><strong>Q2 (Medium).</strong> Why can a faster arithmetic unit leave decode latency almost unchanged?</summary>

If it spends most of a step waiting for weights and KV rows, finishing the arithmetic earlier saves little. Identify which memory boundary those bytes cross.

</details>

<details>
<summary><strong>Q3 (Stretch).</strong> Can the cached and full-prefix versions agree while both give the wrong scaled-attention answer?</summary>

Yes. Both could omit √2 and return the same unscaled answer. Compare with the hand scores as well as comparing the two implementations.

</details>

<details>
<summary><strong>Q4 (Easy).</strong> If the target and draft give Paris different probabilities, can both choose Paris greedily?</summary>

Yes. Each only requires Paris to rank first in its own distribution. For random sampling you also need the ratio and, on rejection, the replacement distribution.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> How can lawn finish with probability 0.05 when the draft never proposes it?</summary>

Rejections have total probability 0.35 across draft candidates. Lawn gets one seventh of the replacement mass. Multiplying 0.35 by 1/7 gives 0.05.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Where does position 31 live in the 16-slot example? What changes at position 32?</summary>

31 divided by 16 gives logical block 1, offset 15, so use physical block 43. Position 32 starts logical block 2 and therefore lives at offset zero in physical block 891.

</details>

## Go deeper

- The cache update and the causal attention mask are illustrated in [How caching works](https://huggingface.co/docs/transformers/en/cache_explanation), consulted 6 December 2026.
- For the model and the course exercise, see the [GPT-2 model card](https://huggingface.co/openai-community/gpt2) and [Transformers in Practice](https://www.deeplearning.ai/courses/transformers-in-practice), consulted 6 December 2026.
- For the distribution guarantee, read [Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html), consulted 6 December 2026.
- For the distinction between logical and physical KV blocks, see [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180), consulted 6 December 2026.
- For the concrete drafter example, see [Google’s Gemma 4 multi-token prediction explanation](https://blog.google/innovation-and-ai/technology/developers-tools/multi-token-prediction-gemma-4/), consulted 6 December 2026.

## Check yourself

- I can derive the row appended for `sat` and explain why the old rows survive.
- I can distinguish time spent projecting, time spent reading memory and space needed to hold it.
- I can reproduce the fox prediction with and without a cache.
- I can work the `mat` coin and the `floor` replacement as two different draws.
- I can explain why one parallel verification pass can emit fewer tokens than the draft proposed.
- I can locate a cached token using a block table and account for the unused slots.

## Where to go next

- Continue with [attention variants and compression](/docs/bits/llm-for-gen-ai/session-6/attention-variants-compression).
