---
id: "bits-llm-ram-s6-paging"
title: "PagedAttention, the final draft correction and revision questions"
sidebar_label: "5 · PagedAttention and revision"
sidebar_position: 5
slug: "/bits/llm-for-gen-ai/session-6-by-ram/paged-attention"
description: "Locate the Alan Turing cache blocks, follow the corrected word back to the draft and revisit the numerical revision questions."
tags: ["bits", "llm-inference"]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 6 · Prof. Prasad P. Ramanathan · 5 December 2026.

## When a short answer occupies the space for a long one

- Recall **paging** in an operating system. A process sees its memory in logical order even when the physical pages are scattered. Apply that idea to cache rows for generated tokens. The aim here is to waste less GPU memory while many requests are active.
- **vLLM** is the name of the open-source serving system in this example. A **VLM**, by contrast, is a vision-language model. The similar spelling can hide the subject of the example: vLLM manages memory for serving requests.
- There are two ways a contiguous allocation can waste space. Start with **“Artificial Intelligence is”**. Generate **“the future”**. Before the answer began, the engine did not know how long it would become, so imagine it had set aside room for roughly two thousand token positions.
- Continue the sentence with **“of technology”**. Now the model emits its end token. The request has finished far sooner than its allowance, but while it was active nobody else could use the rest of its reserved region. The wasted space *inside* that allocation is **internal fragmentation**.
- Now look **between** allocations. Suppose a request occupies **2,040** slots of a region and leaves a free gap of **eight**. The next request wants **2,048 consecutive** slots. Eight is too small. Even if other gaps elsewhere bring the total free space above 2,048, they cannot be joined into one uninterrupted run for this allocator.
- That second problem is **external fragmentation**. In the first case, the slots belong to the request and are going unused. In the second case, the slots are free but scattered in pieces the next request cannot use as a single region.

<Infographic src="/img/bits-llm-ram-s6/allocation.svg" alt="One unfinished allocation contains unused reserved slots, while a separate example has small free gaps between requests." caption="Ask who owns the empty slots. Empty space inside a reservation and a free hole between reservations cause different problems." />

## Give each request a list of blocks

- Go back to the operating-system analogy. Process **A** might use physical pages **1 and 4**. Process **B** might use pages **0 and 2**. Neither process needs its physical pages to be neighbours if a table records where its next logical page lives.
- Use the same layout for KV data. Give request A blocks 1 and 4, and B blocks 0 and 2. A lookup for A’s second logical block leads to physical block 4. A lookup for B’s second leads to physical block 2. Each request has its own ordering even though both draw from the same pool.
- The operating-system analogy explains the indirection. For this example all those physical blocks can stay **on the GPU**. Looking up a block in a table does not require sending it to the CPU or writing it to disk.

## Follow the Alan Turing request by hand

- Take request **A** with a prompt beginning **“Alan Turing is a computer scientist”**. Imagine the continuation mentioning a mathematician renowned in cryptography. The words must stay in order for attention. The KV rows for those positions need not sit side by side in physical memory.
- Start a **new example** with four token positions per block. Its request table is **[7, 1, 5]**. Read that list from left to right. Indexing starts at zero:
  - **Logical block 0 → physical block 7.** The first four positions occupy offsets 0, 1, 2 and 3 of physical block 7.
  - **Logical block 1 → physical block 1.** The next four positions fill that block. The two block numbers happen to match here. Nothing in the method requires them to match.
  - **Logical block 2 → physical block 5.** The ninth position uses offset 0. Its other three slots remain available for this request to grow into.
- Trace the boundary with a finger. Position **3** is at the end of block **7**. Position **4** is at the beginning of block **1**. Position **8** is at the beginning of block **5**. The logical sequence advances one step each time, even when the physical address jumps backward or forward.
- If this request ends after position 8, it holds **12 slots for 9 positions**, leaving **3** unused. A four-slot block can leave at most three unused slots in a nonempty last block. You did not have to reserve two thousand slots in advance. The example counts token positions; a word in the Turing sentence need not be a single model token.

<Infographic src="/img/bits-llm-ram-s6/paging.svg" alt="Three logical blocks point to physical blocks seven, one and five, with four, four and one occupied slots." caption="Locate the ninth token: skip two full four-slot blocks and read offset zero of physical block five." />

- Picture A’s blocks in yellow and B’s in green. The colours indicate ownership, not a special type of memory. The unassigned blocks stay in the shared pool and can serve either request. When a request ends, the engine can release its blocks for reuse.
- This is **PagedAttention**: keep a request’s KV cache in fixed-size physical blocks and use its table to read them in logical order during attention. What improves in this example is the use of available space. Attention still needs the past keys and values.

## The same lookup with sixteen positions per block

- Suppose A’s first **16** positions, numbered **0–15**, live in physical block **127**. The next sixteen, **16–31**, are in physical block **43**. The next, **32–47**, are in physical block **891**.
- To read token **31**, take the second entry in the table and use its last offset: block **43**, offset **15**. Advance to token **32**: take the third entry and its first offset, block **891**, offset **0**. The GPU can read both even though 43 and 891 are far apart.

:::note Correction

- With sixteen positions per block, the third range begins at **32**. Starting it at 30 would put positions 30 and 31 into two logical blocks.

:::

## One last check: what goes back to the draft?

- Return to speculative decoding. Suppose the intended phrase is **“Actions speak louder than words”** and the draft starts **“Actions speaker …”**. The target corrects that second token to **speak**.
- **Does the target send that correction back, or is it only an initial hint?** It sends the correction back. Keep **Actions**, insert **speak**, and let the draft continue from **Actions speak**. Discard its earlier continuation after **speaker**. Changing the word changes the prefix that every later guess depends on.

## Revision questions in their original order

- **When was the remaining material planned?** The 19 December 2026 class was moved to **Sunday 6 December, 8–10 pm**. The regular **Saturday 12 December** class remained on the schedule. The replacement was for the 19th.
- **Would the portion be complete by the 12th?** That was the plan. Session 7 on 6 December was intended to finish the taught material. Session 8 on the 12th was intended mainly for revision, with room for spillover and another look at numerical examples.
- **Which topics have numerical questions?** Look for the small worked examples throughout the classes. The KV-cache example here is one. An earlier set of worked numbers had also been circulated separately. Treat the numerical examples embedded in the presentations as candidates as well.
- Why use such small examples? Real vectors hide the idea under arithmetic. The course team used generative AI to help construct some examples so that the concept could be worked through by hand. Use the numbers to explain **why** a step follows, and check that the arithmetic agrees with the stated rule.
- **Do we have to memorise the normalised probability formula?** The example of an assessment question was to *give* the formula and ask which branch applies. For **mat**, can you decide which model proposed it, which probability is smaller, whether the draw rejects it, and what distribution supplies its replacement?
- **Is the separate CS4 numerical handout the whole scope?** No. CS1 also had embedded numericals. Whether CS2 had a particular one was left open. The separately circulated CS4 examples did not supersede the others. The KV-cache arithmetic and the target-minus-draft calculation here are both examples to practise.

## Where to go next

- Continue with [Session 6 revision sheet and runnable examples](/docs/bits/llm-for-gen-ai/session-6-by-ram/cheatsheet).
