---
id: bits-llm-s6-paged-flash
title: "PagedAttention and FlashAttention"
sidebar_label: "5 · PagedAttention, Flash"
sidebar_position: 5
slug: /bits/llm-for-gen-ai/session-6/paged-flash
description: "Two memory fixes for attention: PagedAttention stores the KV cache in small blocks found through a block table, and FlashAttention computes exact attention block by block with an online softmax. Worked numbers, runnable demos and a lab."
tags: [bits, llm]
---

import BitsOnlineSoftmaxLab from '@site/src/components/viz/BitsOnlineSoftmaxLab';
import Infographic from '@site/src/components/Infographic';

:::note Source and status
- This chapter is built from the lecture slides only: CS 6 slides 47 to 53 (PagedAttention) and CS 7 slides 3 to 29 (FlashAttention and online softmax).
- The recording of the class of 5 Dec 2026 did not reach these slides. It names them in the plan for the session and in the closing summary table, and stops before PagedAttention.
- Everything below marked "from the slides" is the slide content, in slide order. Nothing in the recording adds to it.
- The worked numbers, the four code blocks, the lab and the practice questions are written for this site.
- All code was run with numpy 2.5.5.
- The lab `BitsOnlineSoftmaxLab` was type-checked but not opened in a browser for this chapter.
- Hardware and library support lists on the slides were not checked against current documentation. See the warning near the end of the FlashAttention part.
:::

**In one line.** PagedAttention fixes how the KV cache is stored (small blocks, found through a table), and FlashAttention fixes how attention is computed (block by block, never writing the big score table), and both give exactly the same answers as the plain versions.

:::tip Before you start

- What the KV cache is and why it grows with every token ([Prefill, decode and the KV cache](/docs/bits/llm-for-gen-ai/session-6/kv-cache)).
- Why decoding is limited by memory traffic more than by arithmetic ([Inference bottlenecks and GPU memory](/docs/bits/llm-for-gen-ai/session-6/bottlenecks)).
- What softmax does to a row of scores ([Attention numerical examples](/docs/bits/llm-for-gen-ai/session-5/attention-numerical-examples)).

Reading time: about 40 minutes. After this chapter you can:

- explain internal and external fragmentation of a KV cache and how a block table removes both;
- compute an online softmax by hand, block by block, and show it equals the ordinary softmax;
- say what FlashAttention saves, what it does not save, and when to switch it on.

:::

## In 30 seconds

- Think of a hotel. Reserving a whole floor for every guest "in case they bring friends" leaves most rooms empty. PagedAttention hands out single rooms as guests actually need them.
- A guest's rooms need not be next to each other. The front desk keeps a list of room numbers per guest: that list is the block table.
- Now think of a cook who must write every intermediate result on a huge whiteboard in another building, then walk there to read it back. FlashAttention keeps the work on the small desk next to the cook.
- Neither trick changes the answer. They only change where the numbers live.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Request | One inference call: one prompt the model is generating a reply for | A user asks a chatbot a question |
| Internal fragmentation | Reserved memory inside a request that is never used | 200 tokens used of 2048 reserved |
| External fragmentation | Free memory scattered in gaps too small for a new contiguous request | Gaps of 600, 400 and 300 tokens |
| Block | A fixed-size chunk of KV cache, for example 16 tokens | 70 tokens need 5 blocks |
| Block table | Per-request list that maps logical block numbers to physical block numbers | logical 0 to physical 1 |
| HBM (high-bandwidth memory, the GPU's main memory, also called VRAM) | Big, slower GPU memory | Holds weights and the KV cache |
| SRAM (small on-chip memory next to the compute units) | Tiny, very fast memory | Holds one tile of Q, K and V |
| Online softmax | Softmax computed block by block with running values | m, l and o |
| Tiling | Cutting a big computation into blocks that fit the fast memory | 3 blocks of 2 keys |

## Big picture

```mermaid
flowchart LR
  A["Serving many requests"] --> B["KV cache memory is wasted"]
  B --> C["PagedAttention: blocks and a block table"]
  D["Long sequence"] --> E["n by n score and weight tables in HBM"]
  E --> F["FlashAttention: tiles and online softmax"]
  C --> G["More requests fit, same answers"]
  F --> H["Less memory traffic, same answers"]
```

Where to look: 1. the left chain is about storage, the right chain is about computation; 2. both end in "same answers".

## The idea in plain words

- PagedAttention is a memory-management idea. The cache is cut into small fixed-size blocks, and a table says where each block lives.
- FlashAttention is a computation-order idea. The score table is never written out in full, because softmax is computed a block at a time.
- Both are exact. A model run with or without them produces the same output, up to rounding.
- They target different costs: PagedAttention targets wasted cache space at serving time; FlashAttention targets traffic between big slow memory and small fast memory.

## Worked example, step by step

Part 1, paging. One request has used 200 tokens. The block size is 16.

1. Reserving ahead: 2048 slots are held, 200 are used, so 2048 - 200 = 1848 slots are wasted.
2. Paged: 200 / 16 = 12.5, so 13 blocks are taken. That is 13 x 16 = 208 slots.
3. Wasted slots: 208 - 200 = 8. The waste is always inside the last block, so it is below one block.

Part 2, online softmax. One query meets six keys with scores 1, 2, 4, 0, 3, 1 and values 10, 20, 30, 40, 50, 60. Blocks hold two keys.

1. Block 1 has scores 1 and 2. Running maximum m = 2. Terms are e^(1-2) = 0.3679 and e^(2-2) = 1. So l = 1.3679 and o = 0.3679 x 10 + 1 x 20 = 23.6788.
2. Block 2 has scores 4 and 0. The maximum rises from 2 to 4, so everything kept so far is multiplied by e^(2-4) = 0.1353.
3. New terms are e^(4-4) = 1 and e^(0-4) = 0.0183. So l = 1.3679 x 0.1353 + 1.0183 = 1.2034 and o = 23.6788 x 0.1353 + (1 x 30 + 0.0183 x 40) = 33.9372.
4. Block 3 has scores 3 and 1. The maximum stays 4, so the correction is e^0 = 1. Terms are e^(-1) = 0.3679 and e^(-3) = 0.0498. So l = 1.6211 and o = 55.3184.
5. The answer is o / l = 55.3184 / 1.6211 = 34.1239. The ordinary softmax over all six scores gives the same 34.1239.

$$
m' = \max(m, m_{\text{block}}),\quad l' = l \, e^{m - m'} + \sum_j e^{s_j - m'},\quad o' = o \, e^{m - m'} + \sum_j e^{s_j - m'} v_j
$$

In words: when a bigger score appears, shrink everything collected so far by the same factor, then add the new block. Divide o by l at the end.

# Part 1. PagedAttention (CS 6 slides 47 to 53)

## What PagedAttention is, in short

- PagedAttention is the core memory-management technique introduced by vLLM and built into it. vLLM uses it to pack many more requests onto a GPU at once.
- It stores the KV cache in fixed-size, non-contiguous blocks instead of one large contiguous buffer.
- A block table maps logical token positions to physical GPU memory blocks.
- Attention still works over the full context, because the model gathers all needed KV blocks during decoding.
- Result: less fragmentation, less wasted memory, more concurrent requests and higher inference throughput.
- vLLM is a popular open-source library for fast, high-throughput LLM inference and serving. It was originally developed at UC Berkeley, and its headline innovation is PagedAttention.
- For a shorter earlier treatment with a cache-size lab, see [Quantisation, KV cache and PagedAttention](/docs/bits/conversational-ai/session-5/quantization-and-kv-cache).

## Why static KV cache management wastes memory

- A **request** is one inference call: a single user prompt that the model is actively generating a reply for.
- A serving system runs many requests at the same time, and each one holds its own KV cache.
- Nobody knows in advance how long a reply will be. A chatbot greeting may take 80 tokens, a long essay 1900.
- The static method reserves, for every request, one contiguous block sized for the maximum possible length (say 2048 tokens) up front.
- That can cause **internal fragmentation**. Example: a request used 200 of its 2048 reserved slots.
- Now suppose the free memory left over is scattered into gaps of 600, 400 and 300 tokens. That is 1300 tokens free in total.
- A new request needs 2048 contiguous tokens, and no single gap is big enough. This is **external fragmentation**.
- The slide sums it up: the method pre-allocates contiguous space up to each request's maximum length. Internal fragmentation comes from the unknown output length. External fragmentation comes from non-uniform per-request maximum lengths.

<Infographic src="/img/bits-llm/s6-paged-static-fragmentation.png" alt="One row of KV cache slots: three slots hold request A's prompt 'Artificial Intelligence is', two slots hold generated tokens 'the future', three slots are reserved for future use 'of technology end-of-sequence', a long run of reserved slots is marked as 2040 slots never used (internal fragmentation), then free gaps are marked external fragmentation, then request B starts with 'LLM is'." caption="Where to look: 1. the three colour shades from left to right, prompt, generated, reserved; 2. the long dark run labelled internal fragmentation; 3. the grey gap labelled external fragmentation before request B." />

The first code block puts numbers on this. Four requests of different real lengths are compared under reserve-ahead and under 16-token blocks, and the scattered-gap case is replayed.

```python
import math

RESERVED = 2048
BLOCK = 16
lengths = {"greeting": 80, "short answer": 200, "long essay": 1900, "code reply": 640}

print("static reservation: every request holds", RESERVED, "token slots")
static_waste = 0
for name, used in lengths.items():
    waste = RESERVED - used
    static_waste += waste
    print(" ", name.ljust(13), "used", str(used).rjust(4), "wasted", str(waste).rjust(4))
print("  total wasted slots:", static_waste, "of", RESERVED * len(lengths))

print("paged, blocks of", BLOCK, "tokens")
paged_waste = 0
for name, used in lengths.items():
    blocks = math.ceil(used / BLOCK)
    waste = blocks * BLOCK - used
    paged_waste += waste
    print(" ", name.ljust(13), "used", str(used).rjust(4), "blocks", str(blocks).rjust(3), "wasted", waste)
print("  total wasted slots:", paged_waste, "of", sum(math.ceil(u / BLOCK) * BLOCK for u in lengths.values()))

gaps = [600, 400, 300]
need = 1000
print("free gaps", gaps, "total", sum(gaps))
print("contiguous request of", need, "fits in one gap:", any(g >= need for g in gaps))
free_blocks = sum(g // BLOCK for g in gaps)
print("free blocks:", free_blocks, "request needs", math.ceil(need / BLOCK), "blocks, fits:", math.ceil(need / BLOCK) <= free_blocks)
```

Expected output:

```text
static reservation: every request holds 2048 token slots
  greeting      used   80 wasted 1968
  short answer  used  200 wasted 1848
  long essay    used 1900 wasted  148
  code reply    used  640 wasted 1408
  total wasted slots: 5372 of 8192
paged, blocks of 16 tokens
  greeting      used   80 blocks   5 wasted 0
  short answer  used  200 blocks  13 wasted 8
  long essay    used 1900 blocks 119 wasted 4
  code reply    used  640 blocks  40 wasted 0
  total wasted slots: 12 of 2832
free gaps [600, 400, 300] total 1300
contiguous request of 1000 fits in one gap: False
free blocks: 80 request needs 63 blocks, fits: True
```

**Reading the output**

- Reserve-ahead wastes 5372 of 8192 slots, about 66 percent. The short answer matches the hand number 1848.
- Paged wastes 12 slots in total, and each request wastes less than one block (at most 15 slots).
- The 1300 free tokens could never host a contiguous 1000-token request. In blocks they can: 80 free blocks against 63 needed.
- A wrong reading: paging does not create memory. A request needing more than 80 blocks still fails.

**Line by line**

- `math.ceil(used / BLOCK)` is the number of blocks, rounded up. The rounding is the only waste left.
- `g // BLOCK` counts whole blocks in each gap. A gap of 300 gives 18 blocks, with 12 slots too small to use.

## Blocks, a block table and the operating-system idea

- The idea is borrowed from how an operating system manages memory.
- In an operating system, processes see contiguous memory, but the system stores it in pages that can sit anywhere in physical memory.
- In vLLM, requests play the part of processes and KV blocks play the part of pages.
- The figure below is credited on the slide to a Towards AI article on PagedAttention.

<Infographic src="/img/bits-llm/s6-paged-os-analogy.png" alt="Two panels. Left, memory management in an operating system: process A and process B point to pages 0 to 4 of physical memory. Right, memory management in vLLM: request A and request B point to KV blocks 0 to 4 of the KV cache, in the same pattern." caption="Where to look: 1. left panel, processes and pages; 2. right panel, requests and KV blocks; 3. the same arrows in both, so a request's blocks need not be neighbours. Credited on the slide to a Towards AI article." />

- A worked picture from the same source: request A has the prompt "Alan Turing is a computer scientist" and the completion "and mathematician renowned".
- Its logical blocks hold four tokens each: block 0 is Alan, Turing, is, a. Block 1 is computer, scientist, and, mathematician. Block 2 holds only renowned.
- The block table has one row per logical block: physical block 7 (4 filled), physical block 1 (4 filled), physical block 5 (1 filled).
- Block 5 is "allocated on demand": it is taken only when the first token for it arrives.

<Infographic src="/img/bits-llm/s6-paged-block-table-example.png" alt="Request A with logical KV blocks 0 to 3 on the left, a block table in the middle listing physical block 7 with 4 filled, physical block 1 with 4 filled, physical block 5 with 1 filled, and physical KV blocks 0 to 7 on the right, where block 7 holds Alan Turing is a, block 1 holds computer scientist and mathematician, and block 5 holds renowned and is highlighted as allocated on demand." caption="Where to look: 1. the three rows of the block table; 2. the arrows from each row to a physical block on the right; 3. the dashed box on block 5 with the label allocated on demand. Credited on the slide to a Towards AI article." />

- Two requests can share one pool. The next picture shows request A and request B, each with its own block table, filling interleaved physical blocks.

<Infographic src="/img/bits-llm/s6-paged-two-requests.png" alt="Request A and request B each have a block table and logical KV blocks. In the centre, one set of physical KV blocks holds blocks from both requests: A's computer scientist and mathematician, B's Artificial Intelligence is the, A's renowned, B's future of technology, and A's Alan Turing is a." caption="Where to look: 1. the left logical blocks are request A, the right ones request B; 2. the middle column mixes both colours; 3. each request still sees its own blocks in order. Credited on the slide to a Towards AI article." />

The second code block builds such a table for 70 tokens. It stores keys and values in shuffled physical blocks, gathers them through the table and checks the attention output is the same as with one contiguous array.

```python
import numpy as np

rng = np.random.default_rng(3)
d, block, n_tokens, pool_blocks = 4, 16, 70, 12

K = rng.normal(size=(n_tokens, d))
V = rng.normal(size=(n_tokens, d))
q = rng.normal(size=d)

def attend(q, K, V):
    s = K @ q / np.sqrt(d)
    w = np.exp(s - s.max())
    w /= w.sum()
    return w @ V

needed = -(-n_tokens // block)
block_table = rng.permutation(pool_blocks)[:needed]
print("logical block -> physical block:", {i: int(b) for i, b in enumerate(block_table)})

pool_K = np.zeros((pool_blocks, block, d))
pool_V = np.zeros((pool_blocks, block, d))
for pos in range(n_tokens):
    phys = block_table[pos // block]
    pool_K[phys, pos % block] = K[pos]
    pool_V[phys, pos % block] = V[pos]

gathered_K = np.concatenate([pool_K[b] for b in block_table])[:n_tokens]
gathered_V = np.concatenate([pool_V[b] for b in block_table])[:n_tokens]

contiguous = attend(q, K, V)
paged = attend(q, gathered_K, gathered_V)
print("slots in the last block used:", n_tokens - (needed - 1) * block, "of", block)
print("contiguous output:", contiguous.round(4))
print("paged output     :", paged.round(4))
print("largest difference:", float(np.abs(contiguous - paged).max()))
```

Expected output:

```text
logical block -> physical block: {0: 1, 1: 8, 2: 7, 3: 0, 4: 11}
slots in the last block used: 6 of 16
contiguous output: [-0.4537  0.467  -0.0259  0.1959]
paged output     : [-0.4537  0.467  -0.0259  0.1959]
largest difference: 0.0
```

**Reading the output**

- 70 tokens need 5 blocks. The physical numbers 1, 8, 7, 0, 11 are in no particular order, and that is fine.
- The last block holds 6 tokens, so 10 slots stay empty. That is the whole waste.
- The two outputs match, with a largest difference of 0.0. Gathering through the table changes where numbers live, not what they are.
- A wrong table (two logical blocks pointing to one physical block) would give a different output. The table is what keeps the order.

**Line by line**

- `rng.permutation(pool_blocks)[:needed]` picks scattered physical blocks, as a busy server would.
- `pool_K[phys, pos % block]` writes token `pos` into its slot inside its block.
- `np.concatenate([pool_K[b] for b in block_table])` is the gather: read the blocks in logical order.

## The GPU memory pool and what happens under pressure

- The slide shows an 80 GB A100 example with a 13B model.
- Model weights take about 26 GB, and the CUDA workspace with activations about 4 GB.
- The KV cache block pool takes about 50 GB, pre-allocated at startup. Each block holds 16 tokens of K and V.
- Attention reads the pool at every step. The HBM bandwidth on the slide is about 2,000 GB/s.
- PagedAttention stores the KV cache as fixed-size blocks drawn from this shared pool, rather than assigning each request one contiguous region.
- This improves memory use and throughput for variable-length requests.
- Under memory pressure, requests may be preempted (paused and their blocks released).
- A preempted request's blocks can be copied to CPU memory over PCIe, which the slide gives as about 32 GB/s, about 60 times slower than HBM.
- In modern vLLM, recomputation is usually favoured over CPU swapping, because data movement is often the more expensive path. The alternative is to recompute from the prompt instead of swapping.

<Infographic src="/img/bits-llm/s6-paged-gpu-pool.png" alt="GPU VRAM for an 80 GB A100 and 13B model: model weights about 26 GB, CUDA workspace and activations about 4 GB, and a KV cache block pool of about 50 GB pre-allocated at startup with 16 tokens of K and V per block. Below, CPU RAM as a swap tier holds preempted request blocks, with PCIe at about 32 GB/s, 60 times slower than HBM, and recompute from the prompt as the alternative." caption="Where to look: 1. the three stacked boxes, weights, workspace, block pool, adding to 80 GB; 2. the filled squares in the pool, blocks in use; 3. the lower box, the swap tier, and the 60 times slower note. Slide figures, unchecked." />

:::warning Slide figures not confirmed
The 26 GB, 4 GB, 50 GB, 2,000 GB/s and 32 GB/s figures are from the slide. They were not checked against hardware documentation. The first three do add to 80 GB, and 26 GB equals 13 billion parameters at 2 bytes each.
:::

## The block table maps logical positions to physical blocks

- A per-request block table maps logical token positions to physical KV blocks.
- This lets the cache grow dynamically with minimal fragmentation.
- The slide example: request A has tokens 0 to 47, which look contiguous to the model.
- Its table is the ordered list of pointers to blocks 127, 43 and 891: tokens 0 to 15 live in block 127, tokens 16 to 31 in block 43, tokens 32 to 47 in block 891.
- In the physical pool the blocks are scattered, and any free block can be reused. Other requests own blocks such as 12, 205 and 33.

<Infographic src="/img/bits-llm/s6-paged-logical-physical.png" alt="Request A logical view: tokens 0 to 15, 16 to 31 and 32 to 47. Block table for request A: pointers to block 127, block 43 and block 891. Physical VRAM block pool: blocks 12, free, 43, free, 127, 205, free, 891 and 33. Blue marks request A's blocks, purple other requests, grey free." caption="Where to look: 1. top row, what the request sees; 2. middle row, the pointers; 3. bottom row, blue blocks 127, 43 and 891 scattered among purple and grey blocks." />

- The lookup is plain arithmetic. Token 40 is in logical block 40 // 16 = 2, slot 40 % 16 = 8, so it is slot 8 of physical block 891.

# Part 2. FlashAttention and online softmax (CS 7 slides 3 to 29)

## What this part covers

- The slide agenda has two parts: efficiency in LLM architectures (FlashAttention, GQA, MQA, MLA) and model compression (quantisation, distillation).
- This chapter takes FlashAttention. The next chapter takes the rest: [MQA, GQA, MLA, quantisation and distillation](/docs/bits/llm-for-gen-ai/session-6/attention-variants-compression).

## Quadratic attention in transformers

- Generating tokens for a sequence of length L needs roughly L squared computations, which gets costly as the sequence grows.
- In training, quadratic attention hurts compute, because each layer performs token-to-token interactions. It also hurts memory, because the backward pass needs the forward activations.
- In inference, quadratic attention makes long-prompt processing expensive.
- Even with a KV cache, next-token generation slows as the context grows, because each token must attend over more past tokens.
- The cost is O(L) per token and O(L squared) across L tokens.
- The slide takes the figure from a visual guide to Mamba and state space models by Maarten Grootendorst.

<Infographic src="/img/bits-llm/s6-flash-quadratic-tokens.jpg" alt="A sequence of six tokens, Hello, exclamation mark, My, name, is, Maarten, of length L, needing about L squared computations to produce the new token, a full stop, in position 7." caption="Where to look: 1. the six numbered tokens, length L; 2. the label L squared computations; 3. the new token at the right. Credited on the slide to a visual guide to Mamba by Maarten Grootendorst." />

## Standard softmax attention: pros and cons

Pros, from the slide:

- Direct global context: every token looks back at all earlier tokens without losing distant signals.
- Fast parallel training: it computes all sequence positions at once in one matrix pass.
- Top accuracy ceiling: it sets the quality benchmark that faster approximations try to match.

Cons, from the slide:

- Quadratic O(L squared) cost: doubling the sequence length quadruples the attention arithmetic and the score-matrix memory.
- Growing KV cache: stored keys and values expand linearly with every token, which strains VRAM.
- Long-context wall: it runs out of GPU memory past about 4K to 8K tokens without tiling like FlashAttention.
- Memory-bound decode: generating each new token stalls on reading the entire KV cache from HBM.

## Which method attacks which cost

- The slide sorts methods by the cost they attack. One cost is compute, O(n squared), which bounds training and prefill. The other is memory for the KV cache, which bounds decode and serving.
- Each method also has tags for the phases it helps: train, prefill, decode.
- FlashAttention: exact and IO-aware. Same maths, far faster. It cuts HBM input and output, not FLOPs (floating-point operations).
- MQA, then GQA, then MLA: shrink what gets cached. GQA is used in Llama 3.
- Sparse attention: approximate, attends to fewer tokens. Sliding window is the simple one; NSA and DSA are learned.
- PagedAttention: manages the cache at serving time (Part 1 of this chapter).
- Linear attention, KDA (Kimi Linear): attacks both costs, with linear compute and a fixed-size recurrent state in place of the growing cache.
- The slide ends with a caution: efficiency gains are well established, but claims that a method "beats full attention" on quality are still being independently verified.

<Infographic src="/img/bits-llm/s6-flash-which-cost.svg" alt="Which method attacks which cost. Left, compute O of n squared, bound in training and prefill: FlashAttention (exact, tags train and prefill) and sparse attention (approximate, tags train, prefill, decode). Right, memory for the KV cache, bound in decode and serving: MQA to GQA to MLA (tag decode) and PagedAttention (tag decode). Bottom: linear attention and KDA with all three tags." caption="Where to look: 1. the two top boxes, the two costs; 2. the filled tags under each method, the phases it helps; 3. FlashAttention has no Decode tag, PagedAttention only Decode." />

- Reading the tags: FlashAttention is filled for train and prefill. Sparse attention and linear attention are filled for all three phases. MQA, GQA, MLA and PagedAttention are filled for decode only.

## Memory traffic

- Picture the GPU as two places: the compute units (fast memory next to them) and the VRAM, which holds the LLM weights and the KV cache.
- Every number the compute units use must travel from VRAM, and every result that is stored must travel back.
- That travel is the memory traffic, and the next slides count it for standard attention.

## Attention data flow, step by step

- Standard attention is three matrix multiplications and one softmax: S = Q Kᵀ / √d, then A = softmax(S), then O = A V.
- Here Q (queries), K (keys) and V (values) are each n by d. S (scores) and A (weights) are each n by n. O (output) is n by d.

Steps, from the slides, in order:

1. Load Q and K from VRAM into the compute unit.
2. Calculate the attention score S.
3. Write S back to VRAM. S is huge: the sequence length squared (N squared).
4. Load S back into the compute unit to calculate the attention weights A by applying softmax.
5. Write A back to VRAM. A is also N squared.
6. Load A back into the compute unit to calculate the final output O.
7. Load V into the compute unit.
8. Compute O from A and V.
9. Write O back to VRAM.

- The bottleneck: memory bandwidth is wasted on reloading S and A, which are both huge.

<Infographic src="/img/bits-llm/s6-flash-s-written.svg" alt="Attention data flow, step 3: the compute units of the GPU each hold Q, K and the new score block s, and all of them write the score matrix S into VRAM. The caption on the slide says S is huge, sequence length squared." caption="Where to look: 1. the row of compute units at the top, each holding Q, K and s; 2. the orange lines that all end in the S box in VRAM; 3. the text below: S is N squared." />

<Infographic src="/img/bits-llm/s6-flash-bottleneck.svg" alt="Memory bottlenecks: the GPU with compute units above and VRAM below holding the LLM, the KV cache, Q, K, V, the large boxes S and A inside a red frame labelled N squared, and O. The text says memory bandwidth is wasted reloading S and A, which are both huge." caption="Where to look: 1. the red frame around S and A, both N squared; 2. the yellow bus with the double arrow between VRAM and the compute units, which carries them back and forth; 3. the small O at the right, the only result you wanted."/>

- The slides then redraw the same flow as a chain: Q and K go through a matrix product to S, S goes through softmax to A, A and V go to O, and every arrow passes through VRAM.
- The slide on what FlashAttention optimises states it plainly: the compute unit holds every intermediate (Q, K, S, A, V, O) with three matrix multiplications and one softmax. Each token is projected to Q, K and V (each n by d).
- S = Q Kᵀ / √d holds how strongly every query attends to every key (n by n).
- A = softmax(S) has rows that are probability distributions, each summing to 1 (n by n).
- O = A V is a weighted blend of the value vectors (n by d).
- Why this matters: S and A are n by n and grow quadratically with the sequence length. Writing them to memory is the cost FlashAttention removes.

<Infographic src="/img/bits-llm/s6-flash-qkv-stack.png" alt="A stack of cards each showing the chain Q, K, S, A, V, O, and below them the three blocks Q, K and V, each divided into thin columns with the first column highlighted." caption="Where to look: 1. the chain Q K S A V O on the top card; 2. the three blocks below, which are the inputs sliced into pieces." />

A hand count of the traffic, in numbers moved (elements, not bytes), for N = 12000 tokens and d = 128 as an assumption of this chapter:

1. Read Q, K, V: 3 x N x d = 4,608,000.
2. Write S, read S, write A, read A: 4 x N x N = 4 x 144,000,000 = 576,000,000.
3. Write O: N x d = 1,536,000.
4. Total: 582,144,000 elements. The two N-by-N tables are 99 percent of it.

## Softmax needs complete score rows

- The slide shows the lower-triangular score table s11, s21, s22, s31, s32, s33 and the weights a11 to a33.
- Example: attention from token 3 to token 1 is a31, which is e to the power s31 divided by the sum of e to the power of the scores of that query (s31, s32, s33).
- The challenge: traditional softmax needs all the scores of a query before it can normalise them. FlashAttention, however, works in smaller blocks, so the whole table is never in one place.
- The idea: online softmax lets FlashAttention compute the softmax step by step, as each key-value block is processed.

## Online softmax: computing attention incrementally

- Online softmax lets FlashAttention compute exact attention block by block, without storing the complete score table or probability table in GPU memory.
- Three running values are saved across blocks:

| Running value | Purpose |
| --- | --- |
| Current max score (m) | Used for numerical stability |
| Running sum of e to the score (l) | Accumulates the softmax denominator |
| Output so far (o) | Partial weighted sum of V, corrected at each step |

<Infographic src="/img/bits-llm/s6-flash-online-softmax-state.svg" alt="FlashAttention with online softmax: Q and K are in the compute unit, V and O beside them, with Q K V blocks in VRAM. The text says softmax needs complete score rows, shows the fraction e to the score over the sum of e to the scores per query, and a table of the three running values: current max score for numerical stability, running sum of e to the scores for the softmax denominator, output so far as a partial weighted sum of V corrected at each step." caption="Where to look: 1. the fraction at the top right, the denominator is the part that needs a whole row; 2. the table below, three running values; 3. the K and V blocks in VRAM that are shaded one slice at a time." />

Steps, from the slide:

1. Process the first key-value block. Calculate the attention scores between the query and the current key block.
2. Keep the three running values: the running maximum, the running normalisation sum and the running weighted value sum.
3. Process the next key-value block. Calculate its scores and update the three values.
4. If a new, larger maximum appears, adjust the earlier accumulated contributions to match it.
5. Repeat until every key-value block is done.
6. Produce the final output by dividing the running weighted value sum by the running normalisation sum.

The hand example earlier follows exactly these steps. The third code block repeats it and adds the case that makes the running maximum necessary.

```python
import numpy as np

s = np.array([1.0, 2.0, 4.0, 0.0, 3.0, 1.0])
v = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
block = 2

w = np.exp(s - s.max())
print("standard softmax result:", round(float((w / w.sum()) @ v), 4))

m, l, o = -np.inf, 0.0, 0.0
for start in range(0, len(s), block):
    sb, vb = s[start:start + block], v[start:start + block]
    m_new = max(m, float(sb.max()))
    c = 0.0 if m == -np.inf else float(np.exp(m - m_new))
    p = np.exp(sb - m_new)
    l = l * c + float(p.sum())
    o = o * c + float(p @ vb)
    m = m_new
    print("block", start // block + 1, "max", m, "correction", round(c, 4), "l", round(l, 4), "o", round(o, 4))
print("online result:", round(o / l, 4))

big = np.array([1000.0, 999.0, 998.0])
with np.errstate(over="ignore", invalid="ignore"):
    naive = np.exp(big) / np.exp(big).sum()
stable = np.exp(big - big.max()) / np.exp(big - big.max()).sum()
print("naive softmax on 1000, 999, 998:", naive)
print("subtract the max first          :", stable.round(4))
```

Expected output:

```text
standard softmax result: 34.1239
block 1 max 2.0 correction 0.0 l 1.3679 o 23.6788
block 2 max 4.0 correction 0.1353 l 1.2034 o 33.9372
block 3 max 4.0 correction 1.0 l 1.6211 o 55.3184
online result: 34.1239
naive softmax on 1000, 999, 998: [nan nan nan]
subtract the max first          : [0.6652 0.2447 0.09  ]
```

**Reading the output**

- The three rows match the hand numbers: l = 1.3679, 1.2034, 1.6211 and o = 23.6788, 33.9372, 55.3184.
- The correction is 0.1353 only in block 2, where the maximum rose from 2 to 4. In block 3 it is 1.0, so nothing changes.
- Online and standard results agree: 34.1239.
- The last two lines show why the maximum is tracked. e to the power 1000 overflows, so the naive softmax returns nan three times. Subtracting the maximum gives 0.6652, 0.2447 and 0.09.
- The printed `correction 0.0` for block 1 is a placeholder: there is nothing earlier to correct.

**Line by line**

- `c = 0.0 if m == -np.inf ...` avoids computing e to the power of minus infinity minus a number on the first block.
- `l = l * c + ...` and `o = o * c + ...` are the two lines that rescale the past. They must use the same `c`.
- `np.errstate(...)` only silences the overflow warning so the nan can be printed.

## FlashAttention: tiles in fast memory

- KV caching removed redundant computation. But even for a single token's attention, a lot of data still moves back and forth inside the GPU, because of the giant S and A tables.
- FlashAttention splits Q, K and V into blocks sized to fit in the fast SRAM.
- It computes the online softmax on those blocks.
- The full n by n S and A are never written to HBM.
- Same FLOPs, far less HBM traffic, so it is faster, and long sequences now fit.
- It is exact: mathematically identical to standard attention, with no approximation.

<Infographic src="/img/bits-llm/s6-flash-tiles.svg" alt="Flash attention summary: the compute units hold Q, K, S, A, V and O for one block while Q, K and V stay in VRAM as blocks. The text lists: split Q, K, V into blocks sized to fit in fast SRAM, compute online softmax, the full n by n S and A are never written to HBM, same FLOPs with far less HBM traffic, exact and mathematically identical to standard attention." caption="Where to look: 1. the card on the left holding Q K S A V O at once, one block at a time; 2. the sliced Q, K and V blocks below it in VRAM; 3. the five bullets on the right." />

<Infographic src="/img/bits-llm/s6-flash-sa-never-written.svg" alt="Flash attention: Q, K, V and O in VRAM, with the large S and A boxes crossed out by a red X and the label mathematically identical to standard attention." caption="Where to look: 1. the crossed-out S and A boxes, which are never written to HBM; 2. the small O box, the only output; 3. the label on the right." />

The fourth code block is a full tiled attention in numpy. Query blocks of 32 and key blocks of 64 run over 256 tokens, and the result is compared with standard attention. A simple traffic count follows.

```python
import numpy as np

rng = np.random.default_rng(11)
N, d, Br, Bc = 256, 16, 32, 64
Q, K, V = (rng.normal(size=(N, d)) for _ in range(3))

S = Q @ K.T / np.sqrt(d)
A = np.exp(S - S.max(axis=1, keepdims=True))
A /= A.sum(axis=1, keepdims=True)
standard = A @ V

out = np.zeros((N, d))
largest_tile = 0
rescales = 0
for i in range(0, N, Br):
    q = Q[i:i + Br]
    m = np.full(len(q), -np.inf)
    l = np.zeros(len(q))
    o = np.zeros((len(q), d))
    for j in range(0, N, Bc):
        tile = q @ K[j:j + Bc].T / np.sqrt(d)
        largest_tile = max(largest_tile, tile.size)
        m_new = np.maximum(m, tile.max(axis=1))
        rescales += int(np.sum((m_new > m) & np.isfinite(m)))
        c = np.exp(np.where(np.isinf(m), -np.inf, m - m_new))
        p = np.exp(tile - m_new[:, None])
        l = l * c + p.sum(axis=1)
        o = o * c[:, None] + p @ V[j:j + Bc]
        m = m_new
    out[i:i + Br] = o / l[:, None]

print("standard attention stores", S.size, "scores and", A.size, "weights")
print("tiled attention holds at most", largest_tile, "scores at once")
print("largest difference from standard:", float(np.abs(out - standard).max()))
print("running-max rises after the first block:", rescales, "of", N * (N // Bc - 1))

for n in (2000, 12000):
    print("N =", n, "scores:", f"{n * n:,}", "fp16 bytes per head:", f"{n * n * 2:,}")

def hbm_elements(N, d, Br):
    naive = 3 * N * d + 4 * N * N + N * d
    q_blocks = -(-N // Br)
    tiled = N * d + q_blocks * 2 * N * d + N * d
    return naive, tiled

for Br_ in (128, 1024, 12000):
    naive, tiled = hbm_elements(12000, 128, Br_)
    print("N 12000 d 128 Br", str(Br_).rjust(5), "naive", f"{naive:,}", "tiled", f"{tiled:,}", "ratio", round(naive / tiled, 2))
```

Expected output:

```text
standard attention stores 65536 scores and 65536 weights
tiled attention holds at most 2048 scores at once
largest difference from standard: 7.771561172376096e-16
running-max rises after the first block: 297 of 768
N = 2000 scores: 4,000,000 fp16 bytes per head: 8,000,000
N = 12000 scores: 144,000,000 fp16 bytes per head: 288,000,000
N 12000 d 128 Br   128 naive 582,144,000 tiled 291,840,000 ratio 1.99
N 12000 d 128 Br  1024 naive 582,144,000 tiled 39,936,000 ratio 14.58
N 12000 d 128 Br 12000 naive 582,144,000 tiled 6,144,000 ratio 94.75
```

**Reading the output**

- Standard attention stores 65,536 scores and 65,536 weights (256 by 256 each). The tiled version never holds more than 2048 scores (32 by 64).
- The largest difference is about 8e-16, which is rounding. The tiled result is exact, as the slide says.
- In 297 of 768 (row, later block) pairs the running maximum rose, so the correction mattered about two times in five.
- N = 2000 gives the slide's 4 million scores. N = 12000 gives 144 million, which is 288 MB per head in 16-bit numbers, for each layer.
- The surprise: with query blocks of 128 the toy count shows only a 1.99 times drop in traffic, not a dramatic one. Every query block re-reads all of K and V.
- With blocks of 1024 the drop is 14.58 times. With one block covering everything it is 94.75 times. The saving depends on how big a tile fast memory can hold.
- What this does not show: real kernels, real SRAM sizes and timing. The count is a simplified model written for this chapter, not a measurement of any GPU.

**Line by line**

- `rescales += ...` counts rows whose running maximum rose after their first block. The initial `-inf` is excluded by `np.isfinite(m)`.
- `p @ V[j:j + Bc]` adds the block's weighted values without ever forming the full weights.
- `hbm_elements` counts elements moved: tiled reads Q once, reads K and V once per query block, and writes O once. S and A never touch HBM.

## The lab

- The lab below runs the online softmax on one query with six keys.
- Each press of Step processes one block and updates m, l and o.

<BitsOnlineSoftmaxLab />

**What each control does**

- **Play, Step, Reset**: run the blocks one by one, advance one block, or go back to the start.
- **scores**: choose the score row. "hand example" is the six scores of the worked example.
- **block size**: keys per block (1, 2, 3 or 6). Six is one block, which is ordinary softmax.
- **show data**: a table with the block maximum, running maximum, correction, l and o for every block.

**Try it yourself**

1. Keep the hand example and block size 2. Press Step three times. The running maximum goes 2, 4, 4, l goes 1.3679, 1.2034, 1.6211, and the result is 34.1239, equal to the standard value. In block 2 the correction is 0.1353, because the maximum rose from 2 to 4.
2. Choose "maximum arrives last". Every block raises the maximum (1, 3, 5), so the correction is 0.1353 twice. The result is 54.3293. Now choose "maximum arrives first": the correction is 1.0 in later blocks and the result is 15.6707. The answer depends on the scores, but never on the block order or size.
3. Choose "huge scores" with block size 2. The page notes that plain exp overflows, yet the online result is 15.6707 and matches. Then set block size 6: one block, no corrections, same result.

## What FlashAttention is, and what it is not

What you get, from the slide:

- Exact output, with no approximation.
- Large memory-traffic savings and so higher throughput.
- Context that standard attention cannot hold (100K tokens and more) fits.

What it does not do:

- It does not remove the quadratic compute of exact attention.
- It does not shrink KV-cache growth during autoregressive decode.
- It does not run without hardware-specific kernels.
- It does not touch the model weights. It is a backend or kernel choice.
- The biggest practical win: it makes context windows of 100K tokens and more feasible at all. That is a VRAM-capacity limit, not just a speed one.

## Using FlashAttention in practice

- FlashAttention is a GPU kernel, not a change to the model. You almost never write it. Your job is to switch it on and confirm it is active, with two checks.

1. Does your GPU support it? From the slide, it needs NVIDIA Ampere or newer:
   - A100 is Ampere.
   - RTX 40-series and L40 are Ada.
   - H100 is Hopper (FA-3).
   - B200 is Blackwell (FA-4).
   - Older cards (V100, T4): no FlashAttention, so the framework falls back to standard attention.
2. Is your framework using it?
   - Training or fine-tuning: PyTorch `scaled_dot_product_attention` selects it automatically, or Hugging Face `attn_implementation="flash_attention_2"` with fp16 or bf16. Confirm: it raises an error if unsupported, so a clean load means it is on.
   - Serving: vLLM or TensorRT-LLM bundle it, on by default, with nothing to build. Confirm: the startup log names the attention backend it selected.
   - CPU only: no FlashAttention, since it is a CUDA kernel. Instead, run llama.cpp or llama-cpp-python with GGUF quantisation for the same memory win.

:::warning Not confirmed
The GPU list, the FA-3 and FA-4 labels and the framework behaviours above are from the slide. They were not checked against current library documentation, and they change between releases.
:::

## Sample question: accuracy is non-negotiable

- Scenario: a diagnostic AI for a rare disease reads a 2,000-token patient history. It must capture the exact relationship between every symptom mentioned, however far apart. Accuracy is the only metric that matters and hardware cost is irrelevant. Should it use standard softmax attention or an "efficient" variant?
- Answer: exact attention, either standard softmax or FlashAttention. Both give the identical result, and neither approximates.
- FlashAttention is exact: it only tiles the computation into SRAM. Here "efficient" does not mean "approximate".
- Avoid approximate variants. Sparse and sliding-window attention drop entries from the N by N table, and linear attention never forms it. Any of them can miss long-range symptom correlations.
- At N = 2,000 the full table is small, about 4 million scores (the code above printed 4,000,000). There is no accuracy-for-speed trade worth making.

## Sample question: out of memory on a long prompt

- Scenario: a single A100 runs a 12k-token prompt. Standard attention throws an out-of-memory error, and not from the KV cache. You cannot change the model's weights. How do you run the exact model without changing its output?
- Answer: FlashAttention. The output is the same, and attention memory drops from O(N squared) to O(N).
- The culprit is the intermediate N by N score table (about 12k by 12k), held in HBM and growing quadratically with the sequence length. The code above printed 144,000,000 scores.
- FlashAttention is IO-aware. It streams Q, K and V in blocks through fast SRAM (the slide says about 20 MB) with running softmax statistics, so the full table is never stored.
- Same FLOPs and exactly the same output: a kernel change, not a model change.
- It fixes the score table. KV-cache growth is a separate problem.

:::note Added for this site
The "about 20 MB" SRAM figure is the slide's. The toy traffic count above does not depend on it. Real kernels may use much smaller tiles than a total-SRAM figure suggests, and this was not checked.
:::

## Common mistakes

1. **Thinking PagedAttention makes the cache smaller.**
   - It feels right because the memory use drops.
   - Instead: the same tokens take the same space. The waste around them (reserved-but-unused slots and unusable gaps) goes away.
2. **Thinking FlashAttention is an approximation, like sparse or linear attention.**
   - It feels right because the word "efficient" usually means "cheaper but rougher".
   - Instead: it is exact. It reorders the work and keeps the S and A tables out of HBM.
3. **Expecting FlashAttention to shrink the KV cache or the arithmetic.**
   - It feels right because it is listed with the memory techniques.
   - Instead: the cache still grows with every token, and exact attention still does about N squared multiplications. Only the traffic falls.
4. **Dropping the correction factor in online softmax.**
   - It feels right because "just add the new block" sounds enough.
   - Instead: when the maximum rises, multiply the old l and o by e to the power (old max minus new max). Skipping it gives a wrong answer.
5. **Assuming it works on any GPU.**
   - It feels right because it is "just attention".
   - Instead: it needs a supporting kernel and card. Otherwise the framework quietly falls back to standard attention.

## Practice questions

:::note Added for this site
These questions are written for this site. They are not from the slides or the recording.
:::

<details>
<summary><strong>Q1 (Easy).</strong> A request has used 200 tokens. How many slots are wasted with 2048 reserved, and with 16-token blocks?</summary>

- Reserved: 2048 - 200 = 1848 slots.
- Blocks: 13 blocks of 16 is 208 slots, so 208 - 200 = 8 slots.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Name the two kinds of fragmentation and give one sentence for each.</summary>

- Internal: reserved space inside a request that it never uses.
- External: free memory split into gaps that are each too small for a new contiguous request.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> What does a block table store?</summary>

- One row per logical block of a request.
- Each row holds the physical block number, and in the slide example also how many slots of it are filled.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> With 16-token blocks and the table 127, 43, 891, where does token 40 live?</summary>

- Logical block 40 // 16 = 2.
- Slot 40 % 16 = 8.
- The table sends logical block 2 to physical block 891, so it is slot 8 of block 891.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Redo the online softmax with scores 3, 1 | 0, 2 and values 10, 20, 30, 40 in blocks of two. What is the result?</summary>

- Block 1: m = 3. Terms e^0 = 1 and e^(-2) = 0.1353. l = 1.1353 and o = 10 + 0.1353 x 20 = 12.7067.
- Block 2: the maximum stays 3, so the correction is 1. Terms e^(-3) = 0.0498 and e^(-1) = 0.3679. l = 1.5530 and o = 12.7067 + 0.0498 x 30 + 0.3679 x 40 = 28.9155.
- Result: 28.9155 / 1.5530 = 18.62.
- Check with plain softmax over all four scores: the same 18.62.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> A 12,000-token prompt runs out of memory in attention but the KV cache is small. Which fix, and why not PagedAttention?</summary>

- FlashAttention: the culprit is the 144 million entry score table.
- PagedAttention manages the KV cache across requests. It does not touch the score table.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> In the traffic count, why does a block of 128 queries give only a 2 times saving?</summary>

- Every query block re-reads all of K and V. With 94 query blocks that is 94 x 2 x 12000 x 128 elements.
- Bigger query blocks mean fewer re-reads. The saving therefore depends on how large a tile the fast memory holds.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Why must the running maximum be tracked, rather than computing exp of the raw scores block by block?</summary>

- exp of a score near 1000 overflows to infinity, and infinity divided by infinity gives nan.
- A block-wise maximum keeps every exponent at 0 or below. The correction factor keeps blocks consistent when the maximum later rises.

</details>

## Go deeper

- Kwon, Li, Zhuang, Sheng, Zheng, Yu, Gonzalez, Zhang and Stoica, "Efficient Memory Management for Large Language Model Serving with PagedAttention", arXiv:2309.06180 (12 Sep 2023), abstract opened 5 Dec 2026. It describes PagedAttention, inspired by operating-system paging, and the vLLM system built on it.
- Dao, Fu, Ermon, Rudra and Re, "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", arXiv:2205.14135 (27 May 2022), abstract opened 5 Dec 2026. It describes the tiling approach that cuts transfers between HBM and on-chip SRAM.
- Milakov and Gimelshein, "Online normalizer calculation for softmax", arXiv:1805.02867 (8 May 2018), abstract opened 5 Dec 2026. The source of the online-normaliser idea behind the running m and l.
- The slide also lists "Fast Transformer Decoding: One Write-Head is All You Need" and "Fast Inference from Transformers via Speculative Decoding". They belong to the neighbouring chapters and were not opened here.

## Check yourself

- I can explain internal and external fragmentation with the 2048-slot example.
- I can find which physical block and slot hold a given token from a block table.
- I can say why PagedAttention is exact and what it does not shrink.
- I can compute an online softmax by hand with a running maximum, sum and output.
- I can say what FlashAttention saves (HBM traffic, the n by n tables) and what it does not (arithmetic, KV cache growth).
- I can choose between exact attention and an approximate variant for a given task.

## Where to go next

- Next: [MQA, GQA, MLA, quantisation and distillation](/docs/bits/llm-for-gen-ai/session-6/attention-variants-compression), which shrink the cache itself and the model.
- Related: [Speculative decoding](/docs/bits/llm-for-gen-ai/session-6/speculative-decoding), the other serving technique of this session, and [Prefill, decode and the KV cache](/docs/bits/llm-for-gen-ai/session-6/kv-cache), where the cache that PagedAttention manages is built.
