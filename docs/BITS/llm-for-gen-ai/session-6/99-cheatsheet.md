---
id: bits-llm-s6-cheatsheet
title: "Session 6 cheatsheet: KV cache, GPU memory, speculative decoding, paging, flash, compression"
sidebar_label: "99 · Cheatsheet"
sidebar_position: 99
slug: /bits/llm-for-gen-ai/session-6/cheatsheet
description: "Revision sheet for session 6: decoding recap, prefill and decode, the KV cache, GPU memory and the memory wall, speculative decoding, PagedAttention, FlashAttention, MQA, GQA, MLA, quantisation and distillation, with formulas, numbers, flows, traps and likely questions."
tags: [bits, llm]
---

**In one line.** Session 6 explains why generating text is limited by memory traffic and memory space (the KV cache and the weights share one GPU memory), then walks through the fixes: speculative decoding, PagedAttention, FlashAttention, a smaller cache (MQA, GQA, MLA) and a smaller model (quantisation, distillation).

- Chapters 1 to 4 follow the class meeting of 5 Dec 2026 and the deck.
- Chapters 5 and 6 come from the lecture slides only. The recording did not reach them.
- No quiz was held for this session, and none is claimed here. The questions below are revision questions written for this site.
- Open items are listed in the section "Open items on the pages".

## The session on one page

```mermaid
flowchart LR
  P["0 Before you start<br/>bytes, bandwidth, blocks, rounding"] --> D["1 Decoding recap<br/>top-p steps, temperature"]
  D --> K["2 Prefill, decode, KV cache<br/>only the query is new"]
  K --> B["3 Bottlenecks<br/>weights + cache in VRAM, memory wall"]
  B --> S["4 Speculative decoding<br/>draft guesses, target checks"]
  B --> PF["5 PagedAttention, FlashAttention<br/>blocks, tiles, online softmax"]
  B --> C["6 MQA, GQA, MLA, quantisation, distillation<br/>smaller cache, smaller model"]
```

## Chapter 0: Before you start

**Point.** Background for the session, with tiny numbers. It is not class material and is not examined on its own.

- Bytes: FP32 is 4, FP16 is 2, INT8 is 1, INT4 is half a byte; memory (GB) $=$ billions of weights $\times$ bytes per number.
- A 7B model: 28, 14, 7 and 3.5 GB at FP32, FP16, INT8 and INT4. FP32 to INT4 saves 8 times.
- GB is $10^9$ bytes and GiB is $2^{30}$ bytes; 14 GB is 13.04 GiB.
- Time to move data $=$ bytes $/$ bandwidth: 14 GB at 2 TB/s is 7 ms, about 143 tokens per second.
- Keys and values of past tokens do not change. Four tokens without a store: $1 + 2 + 3 + 4 = 10$ sets; with a store 4. For 100 tokens: 5,050 against 100.
- Probability ratio: $p = 0.6$, $q = 0.3$ gives $\min(1, q/p) = 0.5$; $q = 0.9$ gives ratio 1.5, capped at 1.
- Blocks: 10 tokens in blocks of 4 need 3 blocks (12 slots, 16.7 per cent waste); reserving 2,048 slots wastes 99.5 per cent.
- Stable softmax: subtract the maximum; $(1000, 1001)$ becomes $(-1, 0)$ with shares $0.269, 0.731$.
- Rounding to INT8: weights $0.568, -0.0008, 0.12, -0.31, 0.9$ give integers $80, 0, 17, -44, 127$ (largest error 0.0018); at INT4 the largest error is 0.0537, 30 times worse.
- Teacher gives $(0.7, 0.2, 0.1)$ where a label gives $(1, 0, 0)$.

## Chapter 1: Decoding recap and temperature examples

**Point.** The model gives one probability per vocabulary token. A decoding rule picks from that list, and temperature reshapes the list first.

- In 30 seconds:
  - a class vote for the next word;
  - low temperature is one loud voice, high temperature is everyone at the same volume.
- Training uses teacher forcing (all positions in parallel); inference is sequential because the next token is not known yet.
- One forward pass gives one distribution over the vocabulary (50,000 probabilities inside it), not 50,000 distributions.
- Top-p steps:
  1. sort the probabilities from largest to smallest;
  2. pick the threshold $p$ (a hyperparameter);
  3. keep the top tokens until the sum is at least $p$ (greater than or equal to);
  4. rescale the window to sum to 1;
  5. sample one token.
- Window grows: 43 and 37 reach 80 with two tokens; 40, 30, 18, 8, 4 have running totals 40, 70, 88, so three tokens are kept.
- Temperature is a hyperparameter that changes the distribution, not a decoding algorithm. $T = 1$ changes nothing and is not greedy.
- A small $T$ makes logits larger in size ($2.0 / 0.5 = 4.0$), so gaps grow and the favourite gains.
- Worked example (`gold`, `silver`, `magic` at 0.75, 0.22, 0.03, logits $\ln p$):
  1. $T = 1.5$: powers $0.8255, 0.3644, 0.0965$, sum $1.2865$;
  2. shares $0.642, 0.283, 0.075$ (spoken as 0.64, 0.28, 0.07);
  3. gold to magic ratio falls from 25.0 to 8.55;
  4. at $T = 3$: $0.498, 0.331, 0.170$.
- Sharp $T$ makes top-p useless: at $T = 0.2$ the top word holds 0.906, so $p = 0.8$ and $p = 0.9$ both keep one token. At $T = 1.0$ they keep 3 and 4; at $T = 5.0$ they keep 6 and 7.
- Top-k with $k = 5$ on a sharp list behaves like greedy.
- Restrictive output (classifier, retrieval-grounded answers): low $T$. Creative output (stories, advertisements, game dialogue): flatter. Summaries need output that is not over-restrictive.
- Sentiment toy (logits 2.0, 1.0, 0.5): at $T = 0.2$ a sampled answer differs from greedy 0.007 of the time; at $T = 1.0$ it is 0.371; at $T = 3.0$ it is 0.57.
- Limits: the sentiment logits are invented; model-specific temperature guidance was not checked.

## Chapter 2: Prefill, decode and the KV cache

**Point.** The first token needs the whole prompt, so it is slow. Every later token needs one new query, and a KV cache lets it reuse the keys and values already computed.

- In 30 seconds:
  - a colleague who rereads the whole email after every word you type, or keeps notes;
  - the notes are the cache; their cost is the notebook that grows.
- Prefill: the whole prompt in one pass, compute-bound, metric TTFT (time to first token).
- Decode: one token per pass, sequential, memory-bandwidth-bound, metric TPOT (time per output token).
- A forward pass in inference does not update the weights.
- Training can parallelise over the sequence; inference cannot parallelise over generation.
- Only the query changes at each step; $k_3$ and $v_3$ are new only for the new token.
- Cache $K$ and $V$; do not cache $Q$ (old queries are never used again).
- Worked example (three tokens): scores $0.7071, 0.7071, 1.4142$; weights $0.2483, 0.2483, 0.5035$; output $(3.5105, 4.5105)$.
- Count: with 4 tokens, $1 + 2 + 3 + 4 = 10$ pairs without a cache, 4 with. For prompt $P$ and $S$ steps: with a cache $P + S$; without $P + S \cdot P + S(S+1)/2$ ($P = 4$, $S = 3$: 7 against 22).
- Score matrix without a cache at step $t$ is $t \times t$; with a cache one row of length $t$.
- One cache per attention layer. The cache grows with sequence length and batch, and it is an inference problem only (training has nothing to store).
- Size: $\text{bytes} = \text{batch} \times \text{seq} \times 2 \times \text{layers} \times \text{KV heads} \times \text{head dim} \times \text{bytes per value}$.
- Code results:
  - toy model, prompt 4 and 3 steps: 22 rows without a cache, 7 with; score entries 126 against 34; logits differ by $3.6 \times 10^{-15}$;
  - timing: time to first token is the same with and without a cache; without a cache the time per token grew from 0.235 ms to 1.251 ms, with a cache it stayed near 0.027 ms (timings vary by run);
  - rows: 65,792 without a cache, 384 with.
- Limits: the cache does not speed up the first token; timings are a CPU numpy run; layers and KV heads of the three models are the deck's values.

## Chapter 3: Inference bottlenecks and GPU memory

**Point.** Generating text waits on moving the weights and cache out of memory more than on arithmetic, and the same memory must hold both.

- In 30 seconds:
  - a chef with fast hands and a pantry down the corridor;
  - the pantry is small, and a pile of notes (the cache) competes with the ingredients.
- Rough GPU (illustrative, A100): 108 streaming multiprocessors, on-chip cache 40 MB at 19 TB/s, VRAM 80 GB at 2 TB/s, CPU RAM at 64 GB/s.
- CPU RAM is 31.25 times slower than VRAM and 296.9 times slower than the on-chip cache.
- Every token streams all the weights once; the on-chip cache is too small to hold them. That is the memory wall.
- Weights of a 70B model: 280 GB (FP32), 140 (FP16), 70 (INT8, barely fits, 10 GB left), 35 (INT4, 45 GB left).
- Training stores weights, gradients, optimiser states and activations (FP32 master weights, FP16 passes); inference stores weights, KV cache and temporary activations only.
- Time per token at least bytes $/$ bandwidth: 70B at FP16 70 ms, INT8 35 ms, INT4 17.5 ms; 500 tokens at INT8 is 17.5 s and 35 TB moved.
- Estimates (FP16, batch 1): Llama 2 7B 14.0 + 2.0 = about 16.0 GB (1 x A100 40 GB); Qwen3-8B 16.4 + 4.5 = about 20.9 GB; GPT-3 175B 350.0 + 9.0 = about 359.0 GB (5 x A100 80 GB).
- The 70B INT8 budget (illustrative shape: 80 layers, 8 KV heads, head size 128): 327,680 bytes per token; 10 GB holds 30,517 tokens at batch 1, 7,629 at batch 4, 1,907 at batch 16; an 8-bit cache gives 61,035 at batch 1.
- Three root causes: limited memory, memory bandwidth (the main one), computational cost (500 tokens are 500 passes).
- Families: model-level, attention, KV cache, generation (plus serving and redundancy, out of scope).
- Deck notes: quantisation attacks all three causes; a best stack combines quantisation, PagedAttention and continuous batching (the core of vLLM and TGI).
- Distributed inference needs library support (Ray is one); serving engines: vLLM (GPU), Ollama (small models on CPU machines).
- Code results:
  - batch timing on a 4096 by 4096 matrix: per-token speed-up about 1.7 to 1.8 times at batch 8, 7 to 8 at batch 32, 16 to 18 at batch 128 (varies by run); at batch 128 the arithmetic has started to matter;
  - the weights table: GPT-3 at INT4 is 87.5 GB and fits nowhere in the table.
- Limits: timing was a laptop CPU, not a GPU; hardware figures are illustrative; the data-centre news items were recalled from memory.

## Chapter 4: Speculative decoding

**Point.** A small draft model guesses K tokens; the large target model checks all of them in one forward pass. The text is what the target alone would have written.

- In 30 seconds:
  - a junior writer drafts five words, a senior editor ticks them all at once and fixes the first bad one;
  - a trainee driver on the straight road, an expert at the junction.
- Many next tokens are obvious ("actions speak louder than" gives `words`), so a small model gets them right.
- Draft (for example 1B) proposes K tokens one after another and saves its distribution $q$ at every position.
- The target gets prompt plus draft tokens and predicts a distribution $p$ at every position in one pass (like prefill, teacher forcing).
- Nothing in the LLM changes: it is a decoding algorithm. The slide says the typical saving is about 50 to 67 per cent of big-model passes.
- Rule, walking left to right on the drafted token $x$:
  1. $q(x) \le p(x)$: keep it, no coin;
  2. $q(x) > p(x)$: reject with probability $1 - p(x)/q(x)$ (draw $u$, reject if $u$ is below it);
  3. on the first rejection, draw a replacement from the adjusted distribution and stop; later draft tokens are discarded.
- Adjusted distribution: normalise $\max(0, p - q)$ over the vocabulary.
- Worked example (prompt "The cat sat on"):
  1. position 1: `the`, $p = 0.60$, $q = 0.50$, keep;
  2. position 2: `mat`, $p = 0.30$, $q = 0.50$, reject probability 0.40, $u = 0.25$ so reject;
  3. $\max(0, p - q)$: floor 0.30, mat 0, rug 0, lawn 0.05; $Z = 0.35$;
  4. adjusted: floor 0.857, lawn 0.143; the replacement is `floor`;
  5. emitted: `the`, `floor`.
- Tokens per pass: all kept gives K plus a bonus token (5 kept gives 6); a rejection gives the accepted tokens plus one replacement (2 accepted gives 3).
- The adjusted distribution is built once per round, at the first rejected position only.
- Only the drafted token is looked at in the target; the target's own top word does not matter.
- Draft and target need the same tokenizer and vocabulary (same family); a fine-tuned draft is a poor choice; use the same hyperparameters for both.
- Code results:
  - rule keeps the target's distribution: 0.499, 0.300, 0.150, 0.051 against 0.50, 0.30, 0.15, 0.05; accepted share 0.65 (equals the sum of $\min(p, q)$);
  - the "keep when the target also ranks it first" shortcut gives 0.92, 0.04, 0.04 instead of 0.6, 0.2, 0.2;
  - tokens per pass $(1 - \alpha^{k+1})/(1 - \alpha)$: $\alpha = 0.7$, $k = 5$ gives 2.94 and 170 target passes for 500 tokens; $\alpha = 0.8$, $k = 5$ gives 3.69 and 135.5 passes (73 per cent fewer);
  - time speed-up, $k = 5$, 1B draft against 70B target: 1.33, 1.84, 2.75, 4.37 for $\alpha$ 0.3, 0.5, 0.7, 0.9;
  - surprise: a 20B draft ($c = 0.286$) at $\alpha = 0.3$ and 0.5 gives 0.59 and 0.81, slower than plain decoding.
- Limits: the toy counts passes, not seconds; accept rates of real model pairs were not measured; the Gemma 4 drafter was not checked beyond the slide.

## Chapter 5: PagedAttention and FlashAttention

**Point.** PagedAttention fixes how the KV cache is stored (small blocks, found through a table). FlashAttention fixes how attention is computed (block by block, never writing the big score table). Both are exact.

- In 30 seconds:
  - a hotel handing out single rooms with a list per guest (block table);
  - a cook working at a small desk instead of walking to a whiteboard in another building.
- Static reservation: one contiguous region sized for the maximum length (say 2,048 tokens) for every request.
  - Internal fragmentation: reserved but unused (200 of 2,048 used wastes 1,848).
  - External fragmentation: free memory in gaps too small (gaps 600, 400, 300 total 1,300 cannot host a contiguous 1,000).
- Paged: fixed blocks of 16 tokens from a shared pool; waste only inside the last block (200 tokens: 13 blocks, 208 slots, 8 wasted).
- Block table: one row per logical block mapping to a physical block; blocks are allocated on demand and can sit anywhere. Token 40 with table 127, 43, 891: block $40 // 16 = 2$, slot $40 \% 16 = 8$, so slot 8 of block 891.
- PagedAttention is built into vLLM; the idea comes from operating-system paging (requests are processes, KV blocks are pages).
- Slide pool example (80 GB A100, 13B model): weights about 26 GB, workspace about 4 GB, block pool about 50 GB; preempted blocks to CPU at about 32 GB/s, about 60 times slower than HBM; recomputation is often preferred.
- Standard attention data flow: $S = QK^\top/\sqrt d$, $A = \text{softmax}(S)$, $O = AV$. $S$ and $A$ are $n \times n$ and are written to and read from VRAM; that wasted traffic is the bottleneck.
- Traffic count for $N = 12000$, $d = 128$: 582,144,000 elements, 99 per cent of it the two $N \times N$ tables.
- Online softmax keeps three running values: $m$ (maximum), $l$ (sum of exponentials), $o$ (output so far). When the maximum rises, multiply old $l$ and $o$ by $e^{m - m'}$.
- Worked example (scores 1, 2, 4, 0, 3, 1; values 10 to 60; blocks of 2):
  1. block 1: $m = 2$, $l = 1.3679$, $o = 23.6788$;
  2. block 2: correction $0.1353$, $l = 1.2034$, $o = 33.9372$;
  3. block 3: correction 1, $l = 1.6211$, $o = 55.3184$;
  4. result $55.3184 / 1.6211 = 34.1239$, equal to ordinary softmax.
- FlashAttention: tiles of Q, K, V in fast SRAM, online softmax, $S$ and $A$ never written to HBM; same FLOPs, far less HBM traffic; exact.
- It does not remove quadratic compute, does not shrink KV cache growth, needs a supporting kernel and card (slide: Ampere or newer), and is a backend choice, not a model change.
- Which method attacks which cost (slide): FlashAttention for compute (train, prefill); MQA, GQA, MLA and PagedAttention for KV memory (decode); sparse attention approximate; linear attention both.
- Code results:
  - reserve-ahead wastes 5,372 of 8,192 slots; paged wastes 12 of 2,832; 80 free blocks against 63 needed;
  - paged and contiguous outputs differ by 0.0;
  - tiled attention holds at most 2,048 scores at once against 65,536; largest difference $7.8 \times 10^{-16}$;
  - traffic ratio at $N = 12000$: 1.99 with 128-row blocks, 14.58 with 1,024, 94.75 with one block.
- Limits: GPU list, library behaviour and slide hardware figures were not checked; the traffic count is a simplified model, not a measurement.

## Chapter 6: MQA, GQA, MLA, quantisation and distillation

**Point.** Decoding is limited by memory, so make the cache smaller (MQA, GQA, MLA) or the model smaller (quantisation, distillation), and check accuracy each time.

- In 30 seconds:
  - a library assistant carrying a whole shelf of notes for every sentence;
  - thinner notes (smaller cache) or a shorter shelf (smaller model).
- Cache per token per layer $= 2 \cdot n_{kv} \cdot d_h$. MHA has $n_{kv} = n_{heads}$; GQA a few; MQA one.
- Toy (8 query heads, width 4): MHA 64, GQA with 2 KV heads 16, MQA 8.
- 64 heads of width 64: MHA 8,192, GQA with 4 KV heads 512 (16 times fewer), MQA 128 (64 times fewer). With 19 blocks and 128k tokens in FP16: 38.0 GiB against 2.375 GiB (assumes every block caches this way).
- MQA and GQA attention is exact for its own K and V; the capacity trade-off is fixed at training time. GQA output equals an MHA layer with tied K and V (difference 0.0).
- MLA: cache one small latent $c_t = W^{DKV} h_t$; rebuild $k = W^{UK} c$, $v = W^{UV} c$. Every head keeps its own K and V.
- At inference the up-projections are absorbed: $q^\top (W^{UK} c_j) = (W^{UK\,\top} q)^\top c_j$, and $W^O W^{UV}$ is precomputed.
- DeepSeek-V2 shape: MHA $2 \times 128 \times 128 = 32{,}768$ numbers per token per layer; MLA $512 + 64 = 576$ (the 64-wide key carries RoPE); ratio 56.9. Sarvam 105B picture: $20480 / 576 = 35.6$.
- Factorisation: a 6 by 8 matrix holds 48 numbers, a rank-2 pair holds 28; dense 5120-to-16384 map 83,886,080 against 11,010,048 (7.6 times fewer).
- Sarvam 30B stays with GQA (64 heads, 4 KV heads, head size 64); Sarvam 105B uses MLA.
- Symmetric (absmax): $s = (2^{b-1} - 1)/\alpha$, $x_q = \text{round}(s x)$, $\hat x = x_q / s$. With $\alpha = 10.8$: $s = 11.76$; $-1.95$ gives $-22.932$, code $-23$, back $-1.96$. Codes 64, 36, -89, 0, -23, -54, 127.
- Asymmetric (zero-point): $s = (2^b - 1)/(\alpha - \beta)$, $z = \text{round}(-s\beta) - 2^{b-1}$. With $\beta = -7.59$: $s = 13.86$, $z = -23$; $-1.95$ gives code $-50$, back $-1.948$. Codes 53, 20, -128, -23, -50, -86, 127; 0.0 is stored as $-23$ and returns exactly.
- Calibration (128 to 512 sequences) is needed for activations (dynamic); weight scales can be computed statically. Values outside the recorded range are clipped.
- PTQ: no retraining, good at 8 bits, loses accuracy at 2 or 3 bits. QAT: fake-quantisation during training, best low-bit accuracy, needs compute and full data.
- W4A16: weights 4-bit, activations FP16 or BF16, about 4 times less VRAM (7B: 14 to 3.5 GB; 70B: 140 to 35 GB); W8A8 speeds up matrix engines.
- Formats: GGUF (llama.cpp, CPU and Apple Silicon), NF4 (QLoRA), FP8 (H100 and H200). Deployment: bitsandbytes for prototyping, AWQ or GPTQ for production GPU serving, GGUF for local and edge.
- Distillation: teacher to student. Response distillation (teacher writes a dataset, fine-tune with cross-entropy, works with closed APIs). Logit distillation (match probabilities by KL, needs open logits). Self-distillation uses a student of the same size.
- KL: $\mathrm{KL}(p_T \,\Vert\, p_S) = \sum_i p_T(i) \log \frac{p_T(i)}{p_S(i)}$; teacher 0.43, 0.37, 0.15, 0.03, 0.02 against a uniform 0.2 student gives 0.41.
- Code results:
  - symmetric RMSE on 4,096 random weights: 0.0079 at 8 bits, 0.0328 at 6, 0.1440 at 4, 0.3329 at 3 (error roughly doubles per bit removed);
  - one-sided (ReLU) data at 4 bits: symmetric uses 8 of 16 levels; at 8 bits the error ratio is 1.98;
  - one outlier of 12: error 0.144 rises to 0.492; clipping to 2.4 gives 0.1866 (2.6 times better), clipping to 1.2 is too tight (0.3523);
  - logit student: KL 0.41, then 0.00069 at step 50, 0.0 at step 300; response student: 10 samples KL 0.11, 1,000 samples 0.0016, 100,000 samples 3e-05.
- Limits: slide claims about MLA adopters, distilled models and "negligible perplexity loss" were not checked; the lab was not opened in a browser.

## Open items on the pages

- Hardware figures (A100 on-chip cache 40 MB at 19 TB/s, VRAM 2 TB/s, CPU RAM 64 GB/s) are illustrative, not from a datasheet.
- Slide figures not confirmed: the 26, 4 and 50 GB pool, 2,000 GB/s, 32 GB/s, the FlashAttention GPU list and FA-3 and FA-4 labels and the "about 20 MB" SRAM.
- The 70B cache shape (80 layers, 8 KV heads, head size 128) is a choice made for the example, not from the source.
- Layers, KV heads and head size of Llama 2 7B, Qwen3-8B and GPT-3 are the deck's values, not checked against model cards.
- Slide and speech corrections made on the pages:
  - cache sizes are GiB (2.0, 4.5, 9.0), shown as GB on the slide (2.15, 4.83, 9.66 in decimal GB);
  - the 70B FP16 size is 140 GB and the 4-bit format is INT4; the 175B model needs five 80 GB cards (359 GB over 80 GB is 4.5);
  - the temperature chart percentages (95 per cent at $T = 0.2$) do not follow from the logits; the code gives 0.906 on the eight-word list;
  - the third probability of the three-word example is 0.03 (0.642, 0.283, 0.075), spoken as 0.27 or 0.027;
  - MLA "about 10 times" and "about 55 times" are configuration dependent (56.9 for DeepSeek-V2, 35.6 for the Sarvam 105B picture);
  - the slide says every head "keeps its own Q" as the MLA advantage, but in all variants every head has its own query; the point is that every head still gets its own K and V;
  - the symmetric slide line reads $-1.93$ and "bytes"; it is $-1.95$ and bits; the 3 by 3 picture shows $-7.54$, the arithmetic gives $-7.57$.
- Timing blocks are noisy and CPU-only: the batch timing in chapter 3 and the cache timing in chapter 2 change from run to run; only the shape carries over.
- Not confirmed: the data-centre news items (India, the ocean, space) in chapter 3, the Gemma 4 drafter (chapter 4), and the model-specific temperature recommendations (chapter 1).
- Not opened: the Gemma announcement, the Hugging Face inference post, model cards, vendor datasheets, and the other slide sources named in the chapters. Sources that were opened (dated 5 Dec 2026) are listed in each chapter's Go deeper.
- The labs for these chapters were type-checked and cross-checked against the Python numbers, but not opened in a browser.

## Formulas and numbers to remember

| Formula | In words | Example |
| --- | --- | --- |
| $\text{GB} = N_{\text{billions}} \times \text{bytes}$ | Weights memory | 70B: 280, 140, 70, 35 GB |
| $t \ge \text{bytes moved} / \text{bandwidth}$ | Speed limit per token | 70B INT8 at 2 TB/s: 35 ms |
| $\text{bytes} = b \cdot L \cdot 2 \cdot n_{layers} \cdot n_{kv} \cdot d_h \cdot w$ | KV cache size | Llama 2 7B: 524,288 per token, 2.0 GiB |
| $1 + 2 + \dots + n$ against $n$ | Pairs without and with a cache | 10 against 4 |
| $P + S$ against $P + SP + S(S+1)/2$ | Pairs with a prompt | 7 against 22 |
| $2 \cdot n_{kv} \cdot d_h$ | Cache per token per layer | 8,192, 512, 128 |
| $1 - p(x)/q(x)$ | Reject chance when $q > p$ | $1 - 0.30/0.50 = 0.40$ |
| $\max(0, p - q)$ normalised | Replacement distribution | floor 0.857, lawn 0.143 |
| $(1 - \alpha^{k+1})/(1 - \alpha)$ | Tokens per target pass | 2.94 at 0.7 and $k = 5$ |
| speed-up $=$ tokens per pass $/ (1 + ck)$ | Time gain with draft cost $c$ | 2.75 at $c = 1/70$, $\alpha = 0.7$ |
| $\lceil n / B \rceil$ blocks | Paged cache blocks | 200 tokens, $B = 16$: 13 |
| $m' = \max(m, m_b)$, $l' = l e^{m-m'} + \sum e^{s-m'}$ | Online softmax update | correction 0.1353 |
| $s = (2^{b-1} - 1)/\alpha$ | Symmetric scale | 11.76 |
| $s = (2^b - 1)/(\alpha - \beta)$, $z = \text{round}(-s\beta) - 2^{b-1}$ | Asymmetric scale and zero-point | 13.86, $-23$ |
| $p_i = e^{z_i/T} / \sum_j e^{z_j/T}$ | Temperature softmax | $T = 1.5$: 0.642, 0.283, 0.075 |
| $\mathrm{KL}(p_T \,\Vert\, p_S)$ | Distillation loss | 0.41 to 0 |

| Quantity | Value |
| --- | --- |
| 70B weights | 280 GB FP32, 140 FP16, 70 INT8, 35 INT4; 10 GB and 45 GB left on 80 GB at INT8 and INT4 |
| 70B per token at 2 TB/s | 70 ms FP16, 35 ms INT8, 17.5 ms INT4; 500 tokens 35 s, 17.5 s, 8.75 s |
| CPU RAM slowdown | 31.25 times against VRAM, 296.9 times against on-chip |
| Llama 2 7B cache | 524,288 bytes per token; 2.0 GiB at 4,096 tokens; 8.0 GiB at batch 4; 32.0 GiB at batch 16 |
| Qwen3-8B cache | 147,456 bytes per token; 4.5 GiB; 2.25 times Llama 2 7B with 8 times the context |
| GPT-3 175B cache | 4,718,592 bytes per token; 9.0 GiB; total 359.0 GB; five 80 GB cards |
| 70B INT8 budget | 327,680 bytes per token; 30,517 tokens at batch 1 |
| Spec decoding example | reject 0.40, $u = 0.25$, $Z = 0.35$, emits the, floor |
| Spec decoding at $\alpha = 0.7$, $k = 5$ | 2.94 tokens per pass, 170 passes for 500 tokens |
| Fragmentation | 5,372 of 8,192 wasted reserved; 12 of 2,832 paged |
| Online softmax | $l = 1.3679, 1.2034, 1.6211$; result 34.1239 |
| Tiled attention | 2,048 scores at once against 65,536; traffic ratio 1.99, 14.58, 94.75 |
| MLA | 32,768 against 576, ratio 56.9; Sarvam 105B 35.6 |
| Quantisation example | symmetric code $-23$ back $-1.96$; asymmetric code $-50$ back $-1.948$, $z = -23$ |
| Quantisation RMSE | 0.0079, 0.0328, 0.1440, 0.3329 at 8, 6, 4, 3 bits |

## Flows and diagrams

Two phases of inference:

```mermaid
flowchart LR
  A["Prompt"] --> B["Prefill<br/>all tokens in one pass, TTFT"]
  B --> C["First token"]
  C --> D["Decode step<br/>one query, read the cache, TPOT"]
  D --> E{"Stop?"}
  E -->|"no"| D
  E -->|"end token, limits"| F["Done"]
```

Decode step with a cache:

```mermaid
flowchart TD
  T["New token"] --> P["Compute q, k, v for this token only"]
  P --> AP["Append k and v to the cache"]
  AP --> SC["Score q against all cached keys: one row"]
  SC --> SM["Softmax, weighted sum of cached values"]
  SM --> N["Next token"]
```

Weights and cache share the memory:

```mermaid
flowchart TD
  V["GPU memory 80 GB"] --> W["Weights<br/>params times bytes"]
  V --> KV["KV cache<br/>grows with batch and length"]
  V --> AC["Temporary activations"]
  W --> F["What is left decides the longest input"]
  KV --> F
  AC --> F
```

Speculative decoding round:

```mermaid
flowchart LR
  A["Draft proposes K tokens, saves q"] --> B["Target: one pass, p at every position"]
  B --> C{"Next drafted token x"}
  C -->|"q at most p"| D["Keep"]
  C -->|"q above p"| E{"Coin: reject with 1 - p/q"}
  E -->|"keep"| D
  E -->|"reject"| R["Replacement from adjusted p, stop"]
  D --> C
  D -->|"all K kept"| BO["Bonus token from the target"]
  R --> A
  BO --> A
```

Paged cache lookup:

```mermaid
flowchart LR
  T["Token position 40"] --> L["Logical block 2, slot 8"]
  L --> BT["Block table: 127, 43, 891"]
  BT --> PB["Physical block 891, slot 8"]
```

Online softmax over blocks:

```mermaid
flowchart TD
  B1["Block of scores"] --> M["New maximum m'"]
  M --> RS["Rescale l and o by e to the (m - m')"]
  RS --> AD["Add this block to l and o"]
  AD --> NX{"More blocks?"}
  NX -->|"yes"| B1
  NX -->|"no"| OUT["Output o divided by l"]
```

MLA inside attention:

```mermaid
flowchart LR
  H["Hidden state h"] -->|"W DKV, compress"| C["Cached latent c, 512 numbers"]
  C -->|"W UK, W UV"| KV["K and V, training only"]
  Q["Query q"] -->|"W UK transposed"| QM["Modified query"]
  QM --> ATT["Attention against the cached latents"]
  C --> ATT
```

Quantisation round trip:

```mermaid
flowchart LR
  X["Float x"] --> S["Multiply by s"]
  S --> R["Round (and add z)"]
  R --> Q["Integer code"]
  Q --> D["Subtract z, divide by s"]
  D --> Y["Rebuilt value, error x minus y"]
```

## Compare and choose

Prefill against decode:

| | Prefill | Decode |
| --- | --- | --- |
| What happens | Whole prompt in one pass | One token per step |
| Bound by | Compute | Memory bandwidth |
| Parallel across tokens | Yes | No |
| Metric | TTFT | TPOT |
| KV cache | Built for all prompt tokens | One entry added per step |

Cache savers:

| | MHA | GQA | MQA | MLA |
| --- | --- | --- | --- | --- |
| K and V per token per layer | One per head | One per group | One shared | One small latent |
| Example (64 heads, width 64) | 8,192 | 512 | 128 | 576 at DeepSeek-V2 width |
| Own K and V per head | Yes | No, shared in group | No, shared by all | Yes, rebuilt from latent |
| Exact attention | Yes | Yes | Yes | Yes |
| Cost | Largest cache | Capacity lost at training | Most capacity lost | Extra compute, harder to build |

Techniques by family (chapter 3 table):

| Family | Techniques | Saves |
| --- | --- | --- |
| Model-level | Quantisation, pruning, distillation, weight sharing | VRAM, bandwidth, compute |
| Attention | FlashAttention, sliding window, sparse attention | VRAM, bandwidth, compute |
| KV cache | GQA, MQA, PagedAttention, quantised KV | VRAM, bandwidth |
| Generation | Speculative decoding, multi-token prediction | Bandwidth (trades compute) |

Reserve-ahead against paged:

| | Reserve ahead | Paged blocks |
| --- | --- | --- |
| Allocation | One contiguous region per request | Fixed blocks from a shared pool |
| Waste | Internal and external fragmentation | Inside the last block only |
| Lookup | None | Block table |
| Answers | Same | Same |

PagedAttention against FlashAttention:

| | PagedAttention | FlashAttention |
| --- | --- | --- |
| Fixes | Where the cache is stored | How attention is computed |
| Targets | Wasted cache space at serving time | Traffic between HBM and SRAM |
| Does not do | Make the same tokens smaller | Shrink the cache or the arithmetic |
| Exact | Yes | Yes |

Symmetric against asymmetric:

| | Symmetric (absmax) | Asymmetric (zero-point) |
| --- | --- | --- |
| Range | $-\alpha$ to $\alpha$ | $\beta$ to $\alpha$ |
| 0.0 | Stored as 0 | Stored as $z$ ($-23$) |
| Best for | Balanced weights | One-sided data (ReLU outputs) |
| Slide example mean absolute error | 0.0137 | 0.0138 |

PTQ against QAT:

| | PTQ | QAT |
| --- | --- | --- |
| Training | None, calibration data only | Fake quantisation during training or fine-tuning |
| 8 bits | Preserves accuracy well | Good |
| 2 or 3 bits | Can lose noticeable accuracy | Recovers the most |
| Cost | Fast and cheap | GPU compute, time, full data |

Response against logit distillation:

| | Response | Logit |
| --- | --- | --- |
| Student learns from | Teacher's written answers | Teacher's probabilities (KL) |
| Teacher access | Any, including closed APIs | Open logits |
| Samples needed | Many (KL 0.0016 at 1,000) | Few steps (KL 0.00069 at step 50) |
| Use | What most teams do | Research, new small base models |

Prompting, RAG, SFT and distillation (slide):

| Approach | Training cost | Latency | Use |
| --- | --- | --- | --- |
| Prompt engineering | Zero | Higher (longer prompt) | Prototyping, format control |
| RAG | Low | Highest | Private or changing facts |
| SFT | Medium to high | Lower | Tone, style, task behaviour |
| Distillation | High | Lowest, compact student | Compress a proven large model |

## Traps and common mistakes

- Believing the KV cache speeds up the first token: prefill has nothing to reuse.
- Caching the queries: old queries are never used again.
- Treating the cache as free: it grows by one entry per token per layer and shares VRAM with the weights.
- Expecting a cache in training: the whole sequence is computed in one pass.
- Thinking the cache means fewer numbers read: every step still reads every cached key and value.
- Counting only the weights when sizing a model.
- Believing a faster chip makes decoding proportionally faster while the memory link is the limit.
- Assuming an INT8 model that fits is ready to serve: check the room left for the cache (10 GB in the 70B example).
- Treating CPU RAM as extra VRAM: it is 31.25 times slower.
- Mixing GB and GiB in one sum.
- Reading $T = 1$ as greedy, or temperature as a decoding method.
- Raising $p$ on a sharp distribution and expecting variety: raise $T$ first.
- Reading top-p as "stay strictly below $p$": the token that reaches $p$ stays in.
- Using one $T$ for every task.
- Thinking draft tokens are accepted because they look good: each is checked with $p$ and $q$.
- Thinking speculative decoding changes the model or its output distribution.
- Rejecting when $q \le p$: then the chance is 0 and there is no coin.
- Drawing the replacement from $p$ instead of the adjusted distribution.
- Choosing any small model as a draft: tokenizer, vocabulary and accept rate matter.
- Expecting a speed-up from a costly draft with a low accept rate (0.59 and 0.81 in the table).
- Thinking PagedAttention makes the same tokens smaller: it removes waste around them.
- Thinking FlashAttention approximates attention, or that it shrinks the cache or the arithmetic.
- Dropping the correction factor in online softmax.
- Assuming FlashAttention runs on any GPU.
- Treating GQA or MQA as an approximation of MHA at inference time.
- Quoting one number for what MLA saves: compute it from the configuration (56.9, 35.6).
- Assuming 0.0 is stored as the integer 0 in asymmetric quantisation.
- Using the absolute maximum with an outlier or one-sided data.
- Mixing up quantisation (same parameters, fewer bits) and distillation (a different, smaller model).

## Likely questions

<details>
<summary><strong>Q1 (Easy).</strong> Which phase of inference is compute-bound and which is memory-bandwidth-bound, and what is each one's metric?</summary>

- Prefill is compute-bound, and its metric is time to first token (TTFT).
- Decode is memory-bandwidth-bound, and its metric is time per output token (TPOT).
- Decode is sequential, so it cannot be parallelised across tokens.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why are keys and values cached but not queries? How many pairs are computed for a 4-token prompt and 3 decode steps with and without a cache?</summary>

- Old queries are never used again; every later token needs the old keys and values.
- With a cache: $4 + 3 = 7$ pairs.
- Without: $4 + 5 + 6 + 7 = 22$ pairs.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A model has 24 layers, 16 KV heads, head dimension 64 and stores FP16. How big is the cache for 2,000 tokens at batch 1?</summary>

- Bytes per token: $2 \times 24 \times 16 \times 64 \times 2 = 98{,}304$.
- Times 2,000 tokens: 196,608,000 bytes, which is 187.5 MiB.
- Batch and length each scale it in a straight line.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A 70B model is stored in INT8 on an 80 GB card with 327,680 bytes of cache per token. How many tokens fit at batch 1 and batch 4?</summary>

- The weights take 70 GB, so 10 GB is left.
- Batch 1: 30,517 tokens. Batch 4: 7,629 tokens each.
- Weights in INT4 would leave 45 GB and allow 137,329 tokens at batch 1.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> At 2 TB/s, how long does one token take at least for a 70B model at INT4, and how much data does a 500-token answer move?</summary>

- 35 GB over 2 TB/s is 17.5 ms.
- 500 tokens take at least 8.75 s and move 17.5 TB.
- It is a lower bound: it counts only the weights.

</details>

<details>
<summary><strong>Q6 (Easy).</strong> Name the three root causes of inference cost and which one is the main one.</summary>

- Limited memory (weights, cache and activations all in VRAM).
- Memory bandwidth: the weights stream to the compute units for every token. This is the main one.
- Computational cost: 500 tokens are 500 forward passes.

</details>

<details>
<summary><strong>Q7 (Medium).</strong> Logits are $\ln p$ for 0.75, 0.22, 0.03. Compute the probabilities at $T = 1.5$ and say what moved.</summary>

- Powers: $0.75^{0.667} = 0.8255$, $0.22^{0.667} = 0.3644$, $0.03^{0.667} = 0.0965$; sum 1.2865.
- Shares: 0.642, 0.283, 0.075.
- The favourite fell from 0.75; the other two rose, because the total stays 1.

</details>

<details>
<summary><strong>Q8 (Medium).</strong> Why does raising $p$ from 0.8 to 0.9 change nothing at $T = 0.2$ on the eight-word list?</summary>

- At $T = 0.2$ the top word holds 0.906.
- That is already at least 0.9, so both windows hold one token.
- Raise $T$ first to widen the window.

</details>

<details>
<summary><strong>Q9 (Easy).</strong> Why can one target pass check five draft tokens?</summary>

- The target predicts a distribution at every input position in one pass.
- With the draft tokens appended to the prompt, each has a position.
- So the pass gives $p$ for all five at once, the same way prefill works.

</details>

<details>
<summary><strong>Q10 (Medium).</strong> A drafted token has $p = 0.30$ and $q = 0.50$, and $u = 0.25$. What happens, and what is the replacement distribution for floor 0.50/0.20, mat 0.30/0.50, rug 0.15/0.30, lawn 0.05/0.00?</summary>

- Reject probability $1 - 0.30/0.50 = 0.40$; $u = 0.25$ is below it, so reject.
- $\max(0, p - q)$ is 0.30, 0, 0, 0.05; $Z = 0.35$.
- Replacement chances: floor 0.857 and lawn 0.143. Later draft tokens are dropped.

</details>

<details>
<summary><strong>Q11 (Medium).</strong> With accept rate 0.8 and $k = 5$, how many target passes do 500 tokens need?</summary>

- Tokens per pass: $(1 - 0.8^6)/(1 - 0.8) = 3.69$.
- Passes: $500 / 3.69 = 135.5$, about 136.
- That is 73 per cent fewer than 500.

</details>

<details>
<summary><strong>Q12 (Stretch).</strong> Why can speculative decoding be slower than plain decoding?</summary>

- A round costs one target pass plus $k$ draft passes.
- With a low accept rate a round yields little more than one token.
- With a 20B draft ($c = 0.286$) and $\alpha = 0.5$ the speed-up is 0.81, below 1.

</details>

<details>
<summary><strong>Q13 (Easy).</strong> Name the two kinds of fragmentation. For a request that used 200 tokens, how many slots are wasted with 2,048 reserved and with 16-token blocks?</summary>

- Internal: reserved space inside a request that it never uses. External: free memory in gaps too small for a contiguous request.
- Reserved: $2048 - 200 = 1848$.
- Blocks: 13 blocks is 208 slots, so 8 wasted.

</details>

<details>
<summary><strong>Q14 (Medium).</strong> With 16-token blocks and the table 127, 43, 891, where does token 40 live?</summary>

- Logical block $40 // 16 = 2$.
- Slot $40 \% 16 = 8$.
- The table sends block 2 to physical block 891, so it is slot 8 of block 891.

</details>

<details>
<summary><strong>Q15 (Medium).</strong> In the online softmax with scores 1, 2 | 4, 0 | 3, 1 and values 10 to 60, why is the correction 0.1353 in block 2 and 1 in block 3?</summary>

- In block 2 the maximum rises from 2 to 4, so old $l$ and $o$ are multiplied by $e^{2-4} = 0.1353$.
- In block 3 the maximum stays 4, so the factor is $e^0 = 1$.
- The result is $55.3184 / 1.6211 = 34.1239$, equal to ordinary softmax.

</details>

<details>
<summary><strong>Q16 (Stretch).</strong> A single A100 runs a 12k-token prompt and runs out of memory in attention, not in the KV cache. Which fix, and why not PagedAttention?</summary>

- FlashAttention: the culprit is the $N \times N$ score table (144,000,000 entries), and tiles keep it out of HBM.
- The output is the same, since it is exact.
- PagedAttention manages the KV cache across requests and does not touch the score table.

</details>

<details>
<summary><strong>Q17 (Easy).</strong> A layer has 64 query heads of width 64. How many numbers does it cache per token for MHA, GQA with 4 KV heads and MQA? Is GQA an approximation?</summary>

- MHA $2 \times 64 \times 64 = 8{,}192$; GQA $2 \times 4 \times 64 = 512$ (16 times fewer); MQA 128 (64 times fewer).
- No. For a given GQA model attention is exact (difference 0.0 against MHA with tied K and V).
- The trade-off in capacity was made at training time.

</details>

<details>
<summary><strong>Q18 (Stretch).</strong> In MLA, why can the up-projection of K be dropped at inference, and why 576 numbers and not 512?</summary>

- The score is $q^\top W^{UK} c_j$; move the matrix to the query: $(W^{UK\,\top} q)^\top c_j$, computed once per query.
- K is never rebuilt, and $W^O W^{UV}$ is precomputed so V is not rebuilt either.
- The latent is 512 wide and a separate 64-wide key carries RoPE, so $512 + 64 = 576$; $32{,}768 / 576 = 56.9$.

</details>

<details>
<summary><strong>Q19 (Medium).</strong> Quantise $-1.95$ at 8 bits with the symmetric formula ($\alpha = 10.8$) and the asymmetric one ($\beta = -7.59$). Why does symmetric do badly on ReLU output?</summary>

- Symmetric: $s = 11.76$, $-22.932$ gives code $-23$, back $-1.96$.
- Asymmetric: $s = 13.86$, $z = -23$, $-50.03$ gives code $-50$, back $-1.948$.
- A ReLU output is never negative, so symmetric uses only 8 of 16 levels at 4 bits; the error ratio at 8 bits is 1.98.

</details>

<details>
<summary><strong>Q20 (Stretch).</strong> A team can only call a closed API for the teacher. Which distillation flavour can they use, and what does the code suggest about the cost?</summary>

- Response distillation: collect the teacher's answers and fine-tune the student with cross-entropy.
- The student sees only samples, so it needs many: KL 0.0016 at 1,000 samples and 3e-05 at 100,000.
- Logit distillation needs the teacher's probabilities, so it is not possible here.

</details>

## Code patterns

Weights memory and fit, from chapter 3.

```python
BYTES = {"FP32": 4, "FP16": 2, "INT8": 1, "INT4": 0.5}
gb = billions * BYTES["INT8"]
left = 80 - gb
```

KV cache size, from chapters 2 and 3.

```python
def kv_bytes(batch, seq, layers, kv_heads, head_dim, bytes_per_value=2):
    return batch * seq * 2 * layers * kv_heads * head_dim * bytes_per_value
```

Appending to the cache, from chapter 2.

```python
cache_k = np.vstack([cache_k, new_key])
cache_v = np.vstack([cache_v, new_value])
```

Softmax with temperature, from chapter 1.

```python
def softmax(z, t=1.0):
    scaled = np.asarray(z, dtype=float) / t
    e = np.exp(scaled - scaled.max())
    return e / e.sum()
```

Reject probability and adjusted distribution, from chapter 4.

```python
def reject_probability(p_x, q_x):
    if q_x <= p_x:
        return 0.0
    return 1 - p_x / q_x

diff = np.maximum(0, p - q)
adjusted = diff / diff.sum()
```

Tokens per pass, from chapter 4.

```python
def tokens_per_pass(alpha, k):
    return (1 - alpha ** (k + 1)) / (1 - alpha)
```

Blocks and block lookup, from chapter 5.

```python
blocks = math.ceil(used / BLOCK)
phys = block_table[pos // BLOCK]
slot = pos % BLOCK
```

Online softmax update, from chapter 5.

```python
m_new = max(m, float(sb.max()))
c = 0.0 if m == -np.inf else float(np.exp(m - m_new))
p = np.exp(sb - m_new)
l = l * c + float(p.sum())
o = o * c + float(p @ vb)
m = m_new
```

Symmetric and asymmetric quantisation, from chapter 6.

```python
s = (2 ** (bits - 1) - 1) / np.abs(x).max()
q = np.round(s * x).astype(int)
back = q / s

s = (2 ** bits - 1) / (x.max() - x.min())
z = int(np.round(-s * x.min())) - 2 ** (bits - 1)
q = np.round(s * x + z).astype(int)
back = (q - z) / s
```

KL divergence and the logit-distillation step, from chapter 6.

```python
def kl(p, q):
    return float(np.sum(p * np.log(p / q)))

student_logits -= 1.0 * (p - teacher)
```

## Read more

- [Before you start](/docs/bits/llm-for-gen-ai/session-6/before-you-start): bytes, bandwidth, keys and values, probability ratio, blocks, stable softmax, rounding, teacher and student.
- [Decoding recap and temperature examples](/docs/bits/llm-for-gen-ai/session-6/decoding-recap): top-p steps, temperature by hand, sharp against flat, which applications want which.
- [Prefill, decode and the KV cache](/docs/bits/llm-for-gen-ai/session-6/kv-cache): two phases, what changes at each step, cache size formula.
- [Inference bottlenecks and GPU memory](/docs/bits/llm-for-gen-ai/session-6/bottlenecks): the memory wall, 70B sizing, the three root causes, the map of techniques.
- [Speculative decoding](/docs/bits/llm-for-gen-ai/session-6/speculative-decoding): draft and target, the coin, the adjusted distribution, speed-up tables.
- [PagedAttention and FlashAttention](/docs/bits/llm-for-gen-ai/session-6/paged-flash): fragmentation, block tables, online softmax, tiles.
- [MQA, GQA, MLA, quantisation and distillation](/docs/bits/llm-for-gen-ai/session-6/attention-variants-compression): smaller cache, rounding to integers, teacher and student.
- Back to the previous session: [Session 5 cheatsheet](/docs/bits/llm-for-gen-ai/session-5/cheatsheet).
