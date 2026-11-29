---
id: bits-llm-s5-cheatsheet
title: "Session 5 cheatsheet: experts, RoPE, generation and decoding"
sidebar_label: "99 · Cheatsheet"
sidebar_position: 99
slug: /bits/llm-for-gen-ai/session-5/cheatsheet
description: "Revision sheet for session 5: mixture of experts, RoPE, autoregressive generation and chat templates, greedy, top-k and top-p decoding, temperature, and the attention worked examples, with the formulas, numbers, flows, traps and likely questions."
tags: [bits, llm]
---

**In one line.** Session 5 finishes the architecture (experts replace the feed-forward layer, RoPE rotates queries and keys), then shows how a finished model writes text: one token per forward pass, a decoding rule (greedy, top-k, top-p) and a temperature that reshapes the probabilities first.

- The attention worked examples (chapter 6) come from slides only. They were not discussed in a recording.
- No quiz was held for this session. The questions below are revision questions written for this site.
- Open items are listed in the section "Open items on the pages".

## The session on one page

```mermaid
flowchart LR
  P["0 Before you start<br/>rotation, softmax, sampling, top-k"] --> M["1 Mixture of experts<br/>router, top-k, total vs active"]
  M --> R["2 RoPE<br/>rotate q and k, gap only"]
  R --> G["3 Generation<br/>one token per pass, templates, stops"]
  G --> D["4 Decoding<br/>greedy, top-k, top-p"]
  D --> T["5 Temperature<br/>divide logits, then cut"]
  T --> A["6 Attention examples<br/>Cats eat fish, Red apple"]
```

## Chapter 0: Before you start

**Point.** Background for the session, with tiny numbers. It is not class material and is not examined on its own.

- Rotation: $(1, 0)$ turned by 30 degrees is $(0.866, 0.5)$; length never changes ($q = (1, 0.5)$ has length 1.118 before and after).
- Dot product: $(1,0)\cdot(0.866,0.5) = 0.866$; at right angles it is 0; after rotating by $a$ and $b$ only the gap $b - a$ matters (score 1.0612 at positions 3 and 2, 5 and 4, 7 and 6).
- Softmax of $(2, 1, 0)$: $(0.665, 0.245, 0.090)$; divide by $T = 2$ gives $(0.506, 0.307, 0.186)$; by $T = 0.5$ gives $(0.867, 0.117, 0.016)$.
- Running totals of the eight hero-and-chest words: $0.40, 0.65, 0.80, 0.90, 0.95, 0.98, 0.995, 1.00$; three words reach 80 per cent.
- Sampling: draw $u$ in 0 to 1; $u = 0.70$ lands in the range 0.65 to 0.80, so the word is treasure.
- Context window: 8 tokens with a 5-token prompt leaves room for 3.
- Top-2 of 8 with scores $0.5$ and $0.2$ kept: rescaled $0.714$ and $0.286$.

## Chapter 1: Mixture of experts

**Point.** An MoE layer swaps the one feed-forward network for many experts and a router, so capacity is huge while each token uses a few billion parameters. Memory follows total parameters, compute follows active parameters.

- In 30 seconds:
  - a hospital with hundreds of specialist doctors and a receptionist (the router);
  - each patient sees only two or three doctors;
  - all doctors must still be in the building (memory).
- Dense model: every token uses all feed-forward parameters; the feed-forward layer holds most of the weights.
- MoE layer: many feed-forward networks (experts) plus a router; only a few run per token; attention stays dense.
- Sparse MoE: a few experts per token (the common design). Dense MoE: all experts, weighted by probability.
- Router:
  - a simple linear layer then softmax, one probability per expert;
  - trained with the rest of the model;
  - one router per MoE layer, so routing is per token and per layer;
  - the expert output is multiplied by its probability; this weight is also how the router receives a learning signal.
- Top-1 picks one expert; top-2 adds two weighted outputs; top-k with k from 2 to 8 is the middle path.
- Worked example (gates 0.50, 0.30, 0.15, 0.05; expert outputs $(2,0)$, $(0,4)$, $(1,1)$, $(-3,3)$):
  1. top-1: $0.50 \times (2, 0) = (1.0, 0.0)$;
  2. top-2: $(1.0, 0.0) + (0.0, 1.2) = (1.0, 1.2)$;
  3. dense mixture of all four: $(1.0, 1.5)$;
  4. top-2 with gates rescaled to $0.625$ and $0.375$: $(1.25, 1.5)$ (a design choice).
- Expert specialisation:
  - labels such as punctuation or numbers are only a picture for intuition;
  - the split is not designed: tokens come to prefer certain experts during training;
  - the Mixtral paper is reported to find routing follows token and syntax patterns (not re-checked).
- Load balancing:
  - expert capacity caps tokens per expert; overflow goes to another expert or the token skips the layer;
  - an auxiliary loss is added to cross-entropy and penalises favouring a few experts;
  - without balancing, unused experts get no gradient and never train;
  - a Switch-style form is $N \sum_e f_e P_e$, equal to 1 when load is even (from the Switch Transformer paper, not opened).
- Shared expert: always active, holds common knowledge; routed experts learn different non-linear patterns; a design choice, not a requirement.
- Models:
  - DeepSeek-V3: 671B total, 37B active, 256 routed plus 1 shared, top-8, 61 layers, first 3 dense, width 7168, dense FFN 18432, expert FFN 2048, RoPE inside multi-head latent attention, no positional embedding layer;
  - Qwen3-Next-80B-A3B: 80B total, 3B active, 512 experts, 10 routed plus 1 shared;
  - Llama 4 Maverick: 128 experts, top-1, 17B active, about 400B total;
  - Mixtral 8x7B: 8 experts, top-2, 47B total, 13B active;
  - gpt-oss-120b: 117B total, 5.1B active, 128 experts with 4 active, MXFP4, fits within 80 GB.
- Costs: all experts in memory; training is complex and needs balancing; fine-tuning is harder; the KV cache is not shrunk by MoE.
- Code results:
  - routing simulation (16 experts, top-2, 1,024 tokens, capacity factor 1.25, so capacity 160): skew 0 gives balance 1.0019, busiest 1.10 times the average, 0.0 per cent dropped, 80.0 per cent capacity used; skew 0.5 gives 1.5836, 3.72 times, 28.5 per cent dropped, 57.2 per cent used; skew 1.0 gives 3.0397, 6.05 times, 50.5 per cent dropped;
  - capacity factor at skew 0.5: 1.00 drops 37.9, 1.25 drops 28.5, 2.00 drops 14.7, 3.00 drops 4.5 per cent (used 31.8 per cent at 3.00);
  - the surprise: 64 experts balance worse (1.7509, busiest 7.84 times, 33.3 per cent dropped); top-4 balances better than top-1 (busiest 2.74 against 4.45 times);
  - collapse toy (8 experts, top-2, even share 0.125, maximum 0.5): alpha 0 puts expert 0 above 0.4 at step 48 and at 0.5 from step 100; alpha 1.0 only delays it to step 98; alpha 5.0 ends at 0.224 for the busiest and 0.098 for the quietest; a toy, not a rule for real models;
  - one Mixtral expert: $(47 - 13)/(8 - 2) = 5.67$B, shared part $1.67$B, so "8 x 7B = 56B" is wrong;
  - active share: Mixtral 27.7, Llama 4 Maverick 4.2, DeepSeek-V3 5.5, gpt-oss-120b 4.4, Qwen3-Next 3.8 per cent;
  - weights at 16, 8, 4 bits: DeepSeek-V3 1342.0, 671.0, 335.5 GB; gpt-oss-120b 234.0, 117.0, 58.5 GB;
  - DeepSeek-V3 expert: $3 \times 7168 \times 2048 = 44.0$M per layer; 58 MoE layers give 2.55B per expert slot; 256 experts hold about 654B of 671B; 8 routed plus 1 shared account for 23.0B of the 37B active.
- Limits: the lab was not opened in a browser; the simulations are toys; routing choices of real models were not re-run.

## Chapter 2: Rotary position embedding (RoPE)

**Point.** RoPE rotates each query and key by an angle that grows with its position, so their dot product depends only on the gap between the two tokens. The value is never rotated.

- In 30 seconds:
  - "My daughter called her brother last night" and "Last night, my daughter called her brother" mean the same;
  - the pair "daughter called" sits at positions 2 and 3, then 4 and 5, but the gap is 1 both times;
  - absolute embeddings give different inputs, RoPE keeps the distance;
  - two clock hands turned by different amounts differ by the gap.
- Absolute position (sinusoidal or learned) is added to the token embedding before attention; RoPE adds nothing at the input.
- Rotation: $x' = x\cos\theta - y\sin\theta$, $y' = x\sin\theta + y\cos\theta$, matrix $R(\theta)$; length is kept.
- Property: $(R(a)x)^\top (R(b)y) = x^\top R(b - a)\, y$.
- Query at $m$, key at $n$: $\tilde q_m^\top \tilde k_n = q^\top R((n - m)\theta)\, k$.
- Worked example ($q = (1.0, 0.5)$, $k = (0.8, 0.6)$, $\theta = 0.5$, $m = 3$, $n = 2$):
  1. plain score $1.1$;
  2. dot $1.1$, cross term $q_x k_y - q_y k_x = 0.2$;
  3. gap angle $(n - m)\theta = -0.5$;
  4. score $= 1.1\cos(-0.5) - 0.2\sin(-0.5) = 0.9653 + 0.0959 = 1.0612$;
  5. move both up two places ($m = 5$, $n = 4$): still $1.0612$.
- Only $q$ and $k$ are rotated, after the projections; the value carries content and is left alone.
- Pairing for a 16-dimension token with two heads:
  - $W_Q$ and $W_K$ are $16 \times 16$; each head gets 8 features;
  - split a head into $A_0..A_3$ and $B_0..B_3$; pairs $(A_0, B_0)$ to $(A_3, B_3)$;
  - each pair has its own frequency $\theta_i$; the position $m$ is shared;
  - the paper pairs neighbours; the half-and-half split is a reordering with the same property.
- Frequencies (added): $\theta_i = 10000^{-2i/d}$; for a head of 8 features $1, 0.1, 0.01, 0.001$; at $m = 5$ the angles are $5, 0.5, 0.05, 0.005$.
- The key uses the same frequencies as the query; only the position differs. Different frequencies would break the merge into $R((n-m)\theta)$.
- The sign of the gap matters: gap $-1$ gives $1.061226$, gap $+1$ gives $0.869456$.
- Long context: no table to grow, so staged training (4K, 8K, 32K) is simple; angles never seen in training can still hurt, so models adjust frequencies and train further.
- NoPE layers: no position encoding in some layers (Llama 4 every 4th layer, SmolLM3); the causal mask already gives some order; iRoPE is Llama 4's RoPE variant.
- DeepSeek uses multi-head latent attention, where RoPE needed its own version.
- RoPE was proposed in the RoFormer paper in 2021.
- Code results:
  - score 1.061226 at (3,2), (5,4), (10,9) and (0,-1); gap 5 gives $-1.000952$ at (0,5) and (7,12); gap $-2$ gives $0.762627$; spread over ten pairs $1.8\times10^{-16}$; $m = n$ gives the plain $1.1$;
  - with $\theta = 1.0$ the score is $0.762627$, with $\theta = 0.1$ it is $1.114471$;
  - absolute against RoPE for a gap of 1: absolute $3.1668, 4.2798, 4.8009, -0.6287$; RoPE $4.7880$ every time (random weights, so the pattern matters, not the values);
  - two heads of 8: gap 1 gives $-1.834852$ at 2 and 3 and at 1000 and 1001; largest spread over 13 gaps and 58 starts is $6.22\times10^{-15}$;
  - the surprise: for random vectors the score does not fall steadily with distance ($-1.835, -0.577, -4.81, 0.146, -2.223, 2.928$ for gaps 1, 2, 5, 20, 100, 1000 from position 0);
  - the 16-feature query: length $3.41832$ before and after; pair 0 turns a lot, pair 3 by only 0.005 rad.
- Limits: the Llama 4, SmolLM3 and DeepSeek statements are class statements, not re-read; the lab was not opened in a browser.

## Chapter 3: Autoregressive generation, prompt templates and stopping

**Point.** An LLM writes one token per forward pass over the whole context, appends it and repeats until an end token, max new tokens or a full context stops it.

- In 30 seconds:
  - a person finishing your sentence out loud, one word at a time, hearing each word before the next;
  - the developer sets the limits because every token costs money.
- Training uses teacher forcing (true previous tokens, all positions in one parallel pass); inference is sequential because the next token does not exist yet.
- The same tokenizer as in training must be used at inference.
- Roles: system (standing instructions), user (the message), assistant (where the answer starts). Special tokens wrap them and vary from model to model, like XML tags.
- A thinking switch (such as `/no_think`) is model-dependent; check the model documentation.
- ChatML uses `<|im_start|>` and `<|im_end|>`; Llama 3.1 uses `<|begin_of_text|>`, `<|start_header_id|>`, `<|end_header_id|>` and `<|eot_id|>`; the template must match the model's training.
- The context window is the model's only input: system prompt, retrieved chunks, question and answer share it (2048 in the example, 40 used so far).
- One inference step: input tokens, compute probabilities, select a token (greedy: highest), then stop or continue; the selected token is appended and everything is processed again.
- Three stops:
  - the end token (`<|im_end|>` in ChatML, `<|eot_id|>` in Llama 3.1);
  - max new tokens (example: 14);
  - max context, which limits input plus output together.
- Room for output $=$ max context $-$ input length: input 41 with max 41 gives 0 tokens; input 40 gives 1; input 20 gives up to 21 (a ceiling, not a target).
- Worked example (prompt 40 tokens, reply 14 tokens including the end token): reads are $40, 41, \dots, 53$; extras $0 + 1 + \dots + 13 = 91$; total $14 \times 40 + 91 = 651$.
- Tokens processed without a cache: $P = k\,n + k(k-1)/2$.
- The model cannot tell input from generated tokens; the boundary lives in the template and the loop. Training never has this problem; the KV cache (later) is the fix.
- "Answer in 100 words" is a request in the prompt; max new tokens is the developer's real cap (example 500) in tokens.
- Nothing is trimmed from the start of the context; generation just stops at the limit; libraries may apply default limits, so check them.
- Code results:
  - ChatML string 121 characters, Llama 3.1 string 207 characters for the same two messages;
  - toy vocabulary 75 entries; at the last prompt position `There` gets $0.7597$ ($e^6/(e^6 + e^4 + 73) = 403.43/531.03$), next entry $0.1028$;
  - cases (input, max new, max context): 40, 14, 2048 gives 14 tokens, 651 processed, end token; 40, 8, 2048 gives 8 tokens, 348, max new tokens; 40, 14, 41 gives 1 token, 40 processed, context full; 41, 14, 41 gives 0; 20, 14, 41 gives 14 tokens, 371 processed; 50, 14, 60 gives 10 tokens, 545, context full; 40, 30, 2048 still gives 14;
  - one teacher-forcing pass scores 14 positions; the loop needs 14 passes; the predictions are identical (a property of the toy and the causal mask);
  - at an assumed 2 per million output tokens, 1000 replies of 14 tokens cost 0.028; at a 500-token cap, 1.0;
  - with a cache the same reply reads $40 + 13 = 53$ tokens, against 651 (a preview, counts tokens, not time).
- Limits: the loop is a scripted toy, not a real chat model; templates were not compared with a library's output; nothing was run against a live provider.

## Chapter 4: Decoding: greedy, random, top-k and top-p

**Point.** The model gives a probability for every token; the decoding rule turns that list into one token. Quality and diversity pull in opposite directions.

- In 30 seconds:
  - a ranked list of restaurants: the top one is safe, the whole list includes places you would never enter, a shortlist gives variety without disaster.
- Predicting is not generating: the language-modelling head only outputs the distribution; the decoding algorithm is added after it.
- High-probability words give accurate, coherent and repetitive text; middle-probability words give creative and less factual text.
- Greedy: always the highest probability, deterministic; locally best but possibly globally poor, no exploration.
- Pure random: the tail holds many odd words and together they are chosen too often.
- Top-k: keep the $k$ best, renormalise, sample; $k = 1$ is greedy, a huge $k$ is random; a large $k$ brings noise back.
- Top-p (nucleus): sort descending, keep the smallest set whose probabilities sum to at least $p$, renormalise, sample; $p = 1$ keeps everything.
- Top-p adapts: an unsure (flat) model keeps many tokens, a sure model keeps few; top-k keeps $k$ whatever the shape.
- Specific answer: lower $k$ or $p$; creative task: higher.
- Three pillars: greedy as baseline, top-p and top-k as the standard for chatbots, temperature as the production dial. Beam search was skipped in class (made for machine translation).
- Worked example (hero and chest):
  1. greedy gives `gold` (0.40) every time;
  2. top-3 keeps `gold`, `a`, `treasure`, sum $0.80$;
  3. renormalised $0.50, 0.3125, 0.1875$;
  4. top-p at 0.80: running total $0.40, 0.65, 0.80$, the same three words;
  5. `magic` can never appear.
- Code results:
  - equal-chance draw gives each word about 0.125 (`a dragon` as often as `gold`); proportional draw gives `gold` 0.397 and `a dragon` 0.005;
  - the five tail words hold 0.200; at least one in 10 proportional draws has probability $0.893$;
  - inside the $k = 3$ window the weighted draw gives $0.498, 0.308, 0.194$;
  - top-p $p = 0.70$: standard rule keeps three words (mass 0.80), the "stay below" reading keeps two (0.65);
  - flat list at $p = 0.8$ keeps 11 of 14 tokens; sharp list keeps 1 of 7;
  - 0.43 and 0.37 case at $p = 0.5$: the standard rule keeps 2 tokens (mass 0.8), the "stay below" reading keeps 1 (mass 0.43);
  - lab: top-p 0.90 keeps four words, $0.4444, 0.2778, 0.1667, 0.1111$.
- Limits: the chart for "Deep learning is very" was read from a spoken description (43 and 37 per cent); the other values are fillers.

## Chapter 5: Temperature and worked decoding examples

**Point.** Temperature divides the logits before softmax: below 1 sharpens, above 1 flattens. It is not a decoding method and works with any of them.

- In 30 seconds:
  - a volume knob on how sure the model sounds;
  - marking on a curve: low temperature rewards only the clear winner, high temperature bunches the marks.
- Formula: $p_i = e^{z_i / T} / \sum_j e^{z_j / T}$.
- $T = 1$ changes nothing; $T < 1$ sharper, more deterministic; $T > 1$ flatter, more varied and more drift.
- What changes is the gaps between logits, not "the logit values": $-2 / 2 = -1$ is larger. Greedy is unaffected because the largest logit stays largest.
- Worked example (logits $2, 1, 0$):
  1. $T = 1$: $e^2 = 7.389$, $e^1 = 2.718$, $e^0 = 1$, sum $11.107$; probabilities $0.665, 0.245, 0.090$;
  2. $T = 2$: exponentials $2.718, 1.649, 1$, sum $5.367$; $0.506, 0.307, 0.186$;
  3. $T = 0.5$: $54.6, 7.389, 1$, sum $63.0$; $0.867, 0.117, 0.016$;
  4. top-p 0.8 keeps 2 words at $T = 1$, 2 at $T = 2$, 1 at $T = 0.5$.
- For logits equal to $\ln p$: softmax at $T$ gives probabilities proportional to $p^{1/T}$.
- Normalisation is mandatory after any truncation: example 1 kept mass $0.40 + 0.25 + 0.17 = 0.82$, so `for` becomes $0.40/0.82 = 0.4878$ (others $0.3049$, $0.2073$).
- Order of operations: temperature first, then the cut, then renormalise, then sample. Top-k gives the same answer in either order; top-p does not.
- Code results:
  - logits $\ln p$ at $T = 0.5, 1, 1.5, 2$: `gold` $0.619, 0.400, 0.308, 0.261$; `magic` $0.003, 0.03, 0.055, 0.071$; gold to magic ratio $177.78, 13.33, 5.62, 3.65$;
  - top-k 3 at $T = 1.5$: $0.4442, 0.3247, 0.2310$ in either order;
  - top-p 0.8, temperature first: $T = 0.5$ keeps 2 ($0.7191, 0.2809$); $T = 1$ keeps 3; $T = 1.5$ keeps 4 ($0.3777, 0.2761, 0.1964, 0.1499$); cut first always keeps 3;
  - $T = 0$ is undefined; libraries usually switch to greedy or reject it.
- Limits: the further temperature examples on the slides were not covered in class and carry only titles.

## Chapter 6: Attention worked examples

**Point.** Attention is four small matrix steps (make Q, K, V; score; softmax; blend values), and two toy examples let you check each with a pencil.

- In 30 seconds:
  - three people at a table ("Cats", "eat", "fish") each score how well their question matches every label, then mix everyone's content;
  - "eat" ends up carrying 25 per cent Cats, 25 per cent itself, 50 per cent fish.
- Example 1: $N = 3$, $d_{model} = d_k = 2$; $X = [[1,0],[0,1],[1,1]]$.
  1. $W_Q$ is the identity, $W_K = [[1,1],[0,1]]$, $W_V = [[2,0],[0,3]]$;
  2. $Q = X$, $K = [[1,1],[0,1],[1,2]]$, $V = [[2,0],[0,3],[2,3]]$;
  3. $QK^\top = [[1,0,1],[1,1,2],[2,1,3]]$;
  4. divide by $\sqrt 2$: $[[0.71,0,0.71],[0.71,0.71,1.41],[1.41,0.71,2.12]]$;
  5. softmax per row: $[0.40, 0.20, 0.40]$, $[0.25, 0.25, 0.50]$, $[0.28, 0.14, 0.58]$;
  6. output rows $[1.60, 1.80]$, $[1.50, 2.25]$, $[1.72, 2.16]$; "eat" is $0.25[2,0] + 0.25[0,3] + 0.50[2,3] = [1.50, 2.25]$ against the generic $[0, 1]$.
- Example 2 (Red apple): $N = 2$, $d_{model} = 4$, $h = 2$, $d_k = 2$.
  1. project the full $X$ first; split $Q$, $K$, $V$ by columns afterwards (not the raw embeddings);
  2. head 1: scores $[[2,4],[4,2]]$, weights $[[0.20,0.80],[0.80,0.20]]$, output $[[0.20,2.40],[0.80,0.60]]$;
  3. head 2: scores $[[2,2],[6,0]]$, weights $[[0.50,0.50],[0.99,0.01]]$, output $[[2.50,3.50],[3.97,2.03]]$;
  4. concatenate to $Z$ ($2 \times 4$);
  5. multiply by $W_O$ ($4 \times 4$): $[[2.70, 5.90, 0.20, 6.00],[4.77, 2.63, 0.80, 6.00]]$; entry check $0.20 + 2.50 = 2.70$ mixes a head 1 and a head 2 number.
- Shapes stay $2 \times 4$ from input to output, so the residual add lines up.
- The head labels (modifier-noun, self-identity) are illustrative; head 2's second token puts 0.99 on the first token, not on itself.
- Rounding: exact exponentials $4.11$ and $8.34$, sums $5.06, 8.17, 14.48$; exact outputs "eat" $[1.5035, 2.2552]$, "fish" $[1.7199, 2.1480]$; multi-head exact $A_1$ first row $[0.1956, 0.8044]$, head outputs $[[0.20,2.41],[0.80,0.59]]$ and $[[2.50,3.50],[3.96,2.04]]$, final $[[2.70,5.91,0.20,6.00],[4.76,2.63,0.80,6.00]]$.
- Code results (added experiments):
  - without scaling the first row is $[0.422, 0.155, 0.422]$ against $[0.401, 0.198, 0.401]$ with it;
  - spread of random dot products: 2.056 at $d_k = 4$, 11.535 at $d_k = 128$; scaling brings it back to about 1;
  - causal matrix $[[1,0,0],[0.5,0.5,0],[0.284,0.14,0.576]]$; "Cats" output is its own value $[2, 0]$, "eat" $[1, 1.5]$, "fish" unchanged $[1.72, 2.148]$;
  - project then split equals per-head projection (prints `True`).
- Limits: toy matrices, random vectors for the spread test; no live model was run; the slides were not discussed in a recording.

## Open items on the pages

- Temperature example 5 (slides): `gold` 20 per cent and `magic` 15 per cent at $T = 1.5$ do not reproduce. Computing with logits equal to $\ln p$ over eight words gives 30.8 and 5.5 per cent. The quoted logits 2.5 and $-1.1$ give 97.3 and 2.7 per cent at $T = 1$ as a two-word softmax. The page marks those figures as not verified.
- Temperature slides after example 5 carry only titles, so no numbers can be quoted. The three-word example stands in for them.
- Top-p wording: three phrasings circulate. The standard definition (Holtzman et al., 2020) keeps the smallest set whose sum is at least $p$. At $p = 0.5$ with a top token of 0.43 the nucleus has two tokens, not one.
- Pure random sampling: described in the class as equal chance; real sampling is proportional to the probabilities. Both are run on the page.
- Speech-recognition slips are corrected on the pages: 671 billion (not 6671), Qwen3-Next with 512 experts, 10 routed and 1 shared, gpt-oss within 80 GB (not 180 GB).
- Unverified or not stated: the Llama 4 total capacity as spoken; the "8 billion" expert size (not a published figure); which models besides DeepSeek-V3 and Qwen3-Next use a shared expert; Kimi K2, GLM 4.5 and Qwen 3 MoE shared experts; the thinking-switch support of each model.
- Not opened: the Switch Transformer paper, Raschka's diagrams, the Hugging Face generation documentation, and the original Transformer paper.
- The labs for MoE, RoPE, generation and decoding were not opened in a browser for these chapters.
- The KV cache, serving engines and inference optimisation have no chapter yet (next class).

## Formulas and numbers to remember

| Formula | In words | Example |
| --- | --- | --- |
| $y = \sum_{e \in \text{top-}k} g_e \, E_e(x)$ | Gate-weighted sum of the chosen experts | top-2: $(1.0, 1.2)$ |
| $N \sum_e f_e P_e$ | Auxiliary balance term, 1 when even | $1.0019$ even, $1.5836$ at skew 0.5 |
| $E = (\text{total} - \text{active})/(\text{experts} - k)$ | Size of one expert | Mixtral $5.67$B |
| $x' = x\cos\theta - y\sin\theta$, $y' = x\sin\theta + y\cos\theta$ | Rotate a pair | length kept |
| $\tilde q_m^\top \tilde k_n = q^\top R((n-m)\theta)\, k$ | RoPE score depends on the gap | $1.0612$ at gap $-1$ |
| $\theta_i = 10000^{-2i/d}$ | RoPE pair frequencies | $1, 0.1, 0.01, 0.001$ |
| $P = k\,n + k(k-1)/2$ | Tokens read without a cache | $651$ for $n = 40$, $k = 14$ |
| room $=$ max context $-$ input | Space left for the answer | $41 - 40 = 1$ |
| $p_i = e^{z_i/T} / \sum_j e^{z_j/T}$ | Softmax with temperature | $(0.867, 0.117, 0.016)$ at $T = 0.5$ |
| $p_i \propto p^{1/T}$ when $z = \ln p$ | Temperature as a power | $13.33^{0.667} = 5.62$ |
| smallest set with sum $\ge p$ | Top-p window | $0.40 + 0.25 + 0.15 = 0.80$ |
| divide kept by kept mass | Renormalise after a cut | $0.40/0.82 = 0.4878$ |
| $\text{softmax}(QK^\top/\sqrt{d_k})\,V$ | Attention | "eat" $[1.50, 2.25]$ |

| Quantity | Value |
| --- | --- |
| Mixtral 8x7B | 47B total, 13B active (27.7 per cent), top-2 of 8 |
| DeepSeek-V3 | 671B total, 37B active (5.5 per cent), 256 routed plus 1 shared, top-8, 61 layers, first 3 dense, width 7168 |
| Llama 4 Maverick | about 400B total, 17B active (4.2 per cent), 128 experts, top-1 |
| gpt-oss-120b | 117B total, 5.1B active (4.4 per cent), 128 experts, 4 active, 58.5 GB at 4 bits |
| Qwen3-Next-80B-A3B | 80B total, 3B active, 512 experts, 10 routed plus 1 shared |
| Router run, skew 0.5 | busiest 3.72 times average, 28.5 per cent dropped, 57.2 per cent capacity used |
| RoPE, $\theta = 0.5$ | gap $-1$: $1.0612$; gap $+1$: $0.869456$; gap 5: $-1.000952$; gap $-2$: $0.762627$ |
| Generation, $n = 40$, $k = 14$ | 651 tokens read without a cache, 53 with one |
| Stop rule cases | 41 of 41 gives 0 tokens; 40 of 41 gives 1; 50 of 60 gives 10 |
| Hero and chest | `gold` 0.40, running total 0.40, 0.65, 0.80, 0.90, 0.95, 0.98, 0.995, 1.00 |
| Top-3 renormalised | $0.50, 0.3125, 0.1875$ |
| Tail of five words | mass 0.200; 0.893 chance of a tail word in 10 draws |
| Logits $2, 1, 0$ | $T = 1$: $(0.665, 0.245, 0.090)$; $T = 2$: $(0.506, 0.307, 0.186)$ |
| Hero and chest at $T = 1.5$ | `gold` 0.308, `magic` 0.055 |
| Attention example 1 | weights for "eat" $0.25, 0.25, 0.50$ |
| Attention example 2 | head 1 weights $0.20, 0.80$; head 2 first row $0.50, 0.50$ |

## Flows and diagrams

The MoE layer:

```mermaid
flowchart LR
  T["Token after attention"] --> R["Router<br/>softmax over experts"]
  R -->|"top-k"| E1["Expert A"]
  R -->|"top-k"| E2["Expert B"]
  R -. "not chosen" .-> E3["Expert C"]
  E1 -->|"times gate A"| S["Weighted sum"]
  E2 -->|"times gate B"| S
  S --> O["Output replaces the FFN output"]
```

Memory against compute:

```mermaid
flowchart TD
  M["MoE model"] --> TOT["Total parameters<br/>all experts resident"]
  M --> ACT["Active parameters<br/>router picks a few"]
  TOT --> MEM["Sets memory"]
  ACT --> CMP["Sets compute per token"]
```

RoPE inside attention:

```mermaid
flowchart TD
  T1["Token at m"] --> WQ["W_Q gives q"] --> RQ["Rotate by m times theta"]
  T2["Token at n"] --> WK["W_K gives k"] --> RK["Rotate by n times theta"]
  T2 --> WV["W_V gives v<br/>never rotated"]
  RQ --> SC["Score depends on n minus m"]
  RK --> SC
  SC --> SM["Softmax"] --> OUT["Weighted sum of v"]
  WV --> OUT
```

Pairing the features of one head:

```mermaid
flowchart TD
  X["Token embedding<br/>16 features"] --> Q["q: 16 features"]
  Q --> H0["Head 0: 8 features"]
  Q --> H1["Head 1: 8 features"]
  H0 --> A["A0 A1 A2 A3"]
  H0 --> B["B0 B1 B2 B3"]
  A --> PR["Pairs (A0,B0) to (A3,B3)"]
  B --> PR
  PR --> RT["Each pair rotated by m times its own theta"]
```

The generation loop:

```mermaid
flowchart LR
  A["1 Input tokens"] --> B["2 Probabilities<br/>one per vocabulary token"]
  B --> C["3 Select token"]
  C --> D{"4 Stop?"}
  D -->|"end token, max new tokens, context full"| E["Stop"]
  D -->|"none"| F["Append token"]
  F --> A
```

From messages to text:

```mermaid
flowchart LR
  M["Messages with roles"] --> TP["Chat template<br/>special tokens, model specific"]
  TP --> TK["Same tokenizer as training"]
  TK --> CTX["Context window<br/>input plus output"]
  CTX --> LOOP["Generation loop"]
```

From logits to the next token:

```mermaid
flowchart LR
  L["Logits"] --> T["Divide by T"]
  T --> S["Softmax"]
  S --> C["Cut: top-k or top-p"]
  C --> N["Renormalise"]
  N --> D["Sample one token"]
```

Top-p window:

```mermaid
flowchart TD
  P["Probabilities"] --> SO["Sort descending"]
  SO --> CU["Add one token at a time"]
  CU --> Q{"Total at least p?"}
  Q -->|"no"| CU
  Q -->|"yes, keep this token too"| W["Window"]
  W --> RN["Renormalise and sample"]
```

Multi-head attention with shapes (Red apple):

```mermaid
flowchart LR
  X["X<br/>2 by 4"] --> QKV["Q K V<br/>2 by 4"]
  QKV --> SP["Split columns<br/>2 heads, 2 by 2 each"]
  SP --> H["Attention per head"]
  H --> Z["Concatenate Z<br/>2 by 4"]
  Z --> WO["Times W_O<br/>2 by 4"]
```

## Compare and choose

Dense, dense MoE and sparse MoE:

| | Dense FFN | Dense MoE | Sparse MoE |
| --- | --- | --- | --- |
| Experts that run | One FFN | All, weighted | Top-k |
| Compute saving | None | None | Yes |
| Memory | Its own size | All experts | All experts |
| Typical use | Older models | Not used by LLMs | Current large models |

Memory against compute:

| Quantity | Driven by |
| --- | --- |
| Memory | Total parameters |
| Compute per token | Active parameters |
| KV cache | Attention, not shrunk by MoE |

Top-1, top-k and dense routing:

| Choice | Experts per token | Cost | Risk |
| --- | --- | --- | --- |
| Dense | All | Highest | None, but slow |
| Top-1 | One | Lowest | One expert may miss patterns |
| Top-k (2 to 8) | k | In between | Needs balancing |

Position schemes:

| | Absolute (sinusoidal or learned) | RoPE | NoPE layer |
| --- | --- | --- | --- |
| Where | Added to the embedding | Rotates q and k | None |
| Depends on | Position | Gap | Order from the causal mask |
| Table to resize | Yes (learned) | No | No |
| Seen in | Original Transformer, GPT-2, BERT | Llama 3, DeepSeek | Llama 4, SmolLM3 |

Limits and who sets them:

| | Who sets it | Units | Where |
| --- | --- | --- | --- |
| "Answer in 100 words" | End user | Words | In the prompt |
| Max new tokens | Developer | Tokens | Library or API call |
| Max context | Developer, bounded by the model | Input plus output tokens | Library |

Why generation stops:

| Reason | Trigger | Example |
| --- | --- | --- |
| End token | Model picks the end token | 14 tokens, 651 processed |
| Max new tokens | Count reaches the cap | 8 tokens, 348 processed |
| Context full | Input plus output hits max context | 50 of 60 gives 10 tokens |

Decoding methods:

| | Greedy | Pure random | Top-k | Top-p |
| --- | --- | --- | --- | --- |
| Window | One word | All words | The $k$ best | Smallest set with sum at least $p$ |
| Random | No | Yes | Yes, inside the window | Yes, inside the window |
| Adapts to shape | No | No | No | Yes |
| Weakness | Dull, locally best | Tail words | Fixed size | Needs the right wording of the rule |
| Good for | Specific answers | Not advised | Creative writing, chat | Chatbots, creative generation |

Order of temperature and cut:

| | Top-k 3 | Top-p 0.8 |
| --- | --- | --- |
| $T = 0.5$, temperature first | $0.6531, 0.2551, 0.0918$ | 2 words |
| $T = 0.5$, cut first | the same | 3 words |
| $T = 1.5$, temperature first | $0.4442, 0.3247, 0.2310$ | 4 words |
| $T = 1.5$, cut first | the same | 3 words |

Three readings of top-p ($p = 0.70$ on the hero list):

| Reading | Words kept | Mass |
| --- | --- | --- |
| At least $p$ (standard) | gold, a, treasure | 0.80 |
| Do not exceed $p$ | gold, a | 0.65 |
| Stay below $p$ | gold, a | 0.65 |

Attention examples:

| | Cats eat fish | Red apple |
| --- | --- | --- |
| Tokens, $d_{model}$ | 3, 2 | 2, 4 |
| Heads | 1 | 2 (width 2 each) |
| Attention | Full, no mask | Full, no mask |
| Final step | $A V$ | Concatenate, then $W_O$ |

## Traps and common mistakes

- Reading MoE as a smaller model: it is more capacity at lower compute; all experts stay in memory.
- Taking expert labels (punctuation, numbers) literally: only a picture for intuition.
- Calling the gate multiplication a skip connection: it is a weight and the router's learning signal.
- Leaving out load balancing: unused experts never train; weak balancing only delays collapse.
- Assuming the same experts in every layer: each layer has its own router and experts.
- Expecting more experts to balance better: 64 experts balanced worse than 16 in the toy run.
- Calling Mixtral 8 x 7B = 56B: attention is shared; the total is 47B.
- Rotating the value too: only q and k are rotated.
- Thinking RoPE adds a vector to the embedding: it rotates after the projections.
- One angle for every pair, or a different frequency set for the key: each pair has its own frequency, and q and k share them.
- Ignoring the sign of the gap: $+1$ and $-1$ give different scores.
- Reading NoPE as "cannot tell order": the causal mask gives some order.
- Believing the model writes the whole reply at once: every token is a pass over the whole context.
- Using the wrong chat template: ChatML on a Llama 3.1 model feels harmless but breaks the trained format.
- Treating max context as an output limit: it covers input plus output.
- Expecting "answer in 100 words" to be a cap: it is a request, not a limit.
- Calling greedy "the model's answer": it is one decoding rule.
- Reading top-p as "keep while the sum stays below p": the token that crosses $p$ stays in.
- Skipping renormalisation after a cut.
- Sampling a window with equal chances instead of in proportion.
- One $k$ or $p$ for every task.
- Treating temperature as a decoding method, or expecting it to change greedy output.
- Setting $T = 0$: division by zero; libraries switch to greedy or reject it.
- Applying the cut before temperature with top-p.
- Copying a printed example without recomputing it (temperature example 5 does not reproduce).
- Forgetting the transpose in $QK^\top$, or running softmax over the wrong axis.
- Slicing raw embeddings per head instead of projecting first and splitting after.
- Treating concatenated heads as the answer: $W_O$ mixes them.
- Trusting the second decimal of a rounded hand table.

## Likely questions

<details>
<summary><strong>Q1 (Easy).</strong> Which sub-layer does an MoE layer replace, and what do total and active parameters decide?</summary>

The feed-forward network is replaced by experts and a router; attention stays dense. Total parameters decide memory (all experts resident) and active parameters decide compute per token (671B and 37B for DeepSeek-V3).

</details>

<details>
<summary><strong>Q2 (Medium).</strong> Gates 0.5, 0.3, 0.15, 0.05 and expert outputs $(2,0)$, $(0,4)$, $(1,1)$, $(-3,3)$. What is the top-2 output, and with rescaled gates?</summary>

$0.5(2,0) + 0.3(0,4) = (1.0, 1.2)$. Rescaled gates are $0.625$ and $0.375$, giving $(1.25, 1.5)$.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Why does the router need a balance term, and what did the toy run show?</summary>

Only chosen experts get gradients, so a favoured expert gets better and is chosen more (collapse). With alpha 0 expert 0 reached the maximum share 0.5 from step 100; alpha 1.0 only delayed it to step 98; alpha 5.0 ended at 0.224 for the busiest and 0.098 for the quietest. It is a toy and not a rule for real models.

</details>

<details>
<summary><strong>Q4 (Stretch).</strong> With one 80 GB GPU, can you run DeepSeek-V3 because only 37B parameters are active?</summary>

No. Compute follows active parameters but memory follows total; even at 4 bits the weights are 335.5 GB. A quantised gpt-oss-120b needs about 58.5 GB at 4 bits.

</details>

<details>
<summary><strong>Q5 (Easy).</strong> Which vectors does RoPE rotate, and why not the value?</summary>

Only the query and the key. Position matters in the query and key interaction that forms the weights; the value carries the content that the weights mix.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> With $q = (1.0, 0.5)$, $k = (0.8, 0.6)$, $\theta = 0.5$, what is the score at $m = 5$, $n = 3$?</summary>

The gap is $-2$, so the gap angle is $-1.0$. Score $= 1.1\cos(-1) - 0.2\sin(-1) = 0.5943 + 0.1683 = 0.7626$ (code: $0.762627$).

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Why must the query and key use the same frequencies, and how does a NoPE layer know order?</summary>

$R(a)^\top R(b) = R(b - a)$ only when both use the same base angle; otherwise the result depends on both positions. A NoPE layer relies on the causal mask: a token at position 5 sees five keys and one at 50 sees fifty, which is position information.

</details>

<details>
<summary><strong>Q8 (Easy).</strong> Name the four steps of one inference step and the three ways generation stops.</summary>

Input tokens, compute probabilities, select a token, stop or continue. It stops on the end token, at max new tokens, or when the context is full.

</details>

<details>
<summary><strong>Q9 (Medium).</strong> Input 60 tokens, 5 new tokens generated, no cache. How many tokens are processed?</summary>

$5 \times 60 + 5 \times 4 / 2 = 300 + 10 = 310$.

</details>

<details>
<summary><strong>Q10 (Medium).</strong> Input 50, max context 60, reply needs 14 tokens. What happens?</summary>

Room for output is 10, so generation stops after 10 tokens with context full, before the end token. Tokens processed: $10 \times 50 + 45 = 545$.

</details>

<details>
<summary><strong>Q11 (Medium).</strong> A user writes "answer in 100 words" and the developer set max new tokens to 500. Who ends the reply?</summary>

Both limits apply and the earlier one wins. The model may follow the request and stop near 100 words; the developer's cap guarantees nothing goes past 500 tokens.

</details>

<details>
<summary><strong>Q12 (Easy).</strong> Top-3 on the hero list: which words, and what are the renormalised probabilities?</summary>

`gold`, `a`, `treasure`; kept mass $0.80$; probabilities $0.50, 0.3125, 0.1875$.

</details>

<details>
<summary><strong>Q13 (Medium).</strong> Two models use $p = 0.8$; one keeps 11 of 14 tokens, the other 1 of 7. What does that show?</summary>

The first is unsure (flat), so many tokens are needed to reach 0.8. The second is sure (one token holds 0.8). Top-p adapts to the shape; top-k does not.

</details>

<details>
<summary><strong>Q14 (Stretch).</strong> If the top token has probability 0.9 and $p = 0.5$, what does the standard rule keep, and the "stay below" reading?</summary>

The standard rule keeps one token because 0.9 is already at least 0.5. The "stay below" reading cannot add even the first token and returns an empty set.

</details>

<details>
<summary><strong>Q15 (Medium).</strong> Logits $2, 1, 0$ at $T = 2$: what are the probabilities, and does greedy change?</summary>

Logits become $1, 0.5, 0$; exponentials $2.718, 1.649, 1$; sum $5.367$; probabilities $0.506, 0.307, 0.186$. Greedy does not change: the largest logit stays largest.

</details>

<details>
<summary><strong>Q16 (Stretch).</strong> For which of top-k and top-p does the order of temperature and cut matter?</summary>

Top-p only. Temperature keeps the ranking, so top-k keeps the same words and the same renormalised values in either order. Top-p builds its window from running totals of probabilities that change with $T$, so the window size changes (2 words at $T = 0.5$, 4 at $T = 1.5$).

</details>

<details>
<summary><strong>Q17 (Stretch).</strong> Show why the 20 and 15 per cent figures of temperature example 5 cannot be right.</summary>

For logits $\ln p$, softmax at $T$ gives $p^{1/T}$. The gold to magic ratio is $(0.40/0.03)^{1/1.5} = 5.62$. The example's 20 against 15 is a ratio of 1.33. The code gives gold 30.8 and magic 5.5 per cent.

</details>

<details>
<summary><strong>Q18 (Easy).</strong> In Cats eat fish, what is $QK^\top$ and why is it $3 \times 3$?</summary>

$Q$ is $3 \times 2$ and $K^\top$ is $2 \times 3$, so the table is $3 \times 3$: $[[1,0,1],[1,1,2],[2,1,3]]$, one score per token pair.

</details>

<details>
<summary><strong>Q19 (Medium).</strong> Compute the new vector for "eat" from weights $0.25, 0.25, 0.50$ and values $[2,0]$, $[0,3]$, $[2,3]$.</summary>

$[0.50, 0] + [0, 0.75] + [1.00, 1.50] = [1.50, 2.25]$.

</details>

<details>
<summary><strong>Q20 (Stretch).</strong> In Red apple, why is the output of each head $2 \times 2$, and what does $W_O$ do?</summary>

Each head has $d_k = 4/2 = 2$ columns. Concatenation restores width 4, but columns 0 and 1 still hold only head 1's findings; $W_O$ makes each output column a sum over all four, so the heads mix. With an identity $W_O$ the output would equal $Z$.

</details>

## Code patterns

Gate-weighted top-k output, from chapter 1.

```python
order = np.argsort(-probs)
chosen = order[:k]
y = (probs[chosen, None] * outputs[chosen]).sum(axis=0)
```

Load count and balance term, from chapter 1.

```python
top = np.argsort(-logits, axis=1)[:, :k]
counts = np.bincount(top.ravel(), minlength=n_experts)
f = counts / (tokens * k)
aux = n_experts * float((f * p.mean(axis=0)).sum())
```

RoPE rotation of one pair, from chapter 2.

```python
def rotate(vec, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([vec[0] * c - vec[1] * s, vec[0] * s + vec[1] * c])

score = rotate(q, m * theta) @ rotate(k, n * theta)
```

RoPE over the two halves of a head, from chapter 2.

```python
freq = 10000.0 ** (-2 * np.arange(half) / d_head)
ang = pos * freq
out_a = A * np.cos(ang) - B * np.sin(ang)
out_b = A * np.sin(ang) + B * np.cos(ang)
```

The generation loop with the three stops, from chapter 3.

```python
while len(context) < max_context:
    p = softmax(logits_all(context)[-1])
    processed += len(context)
    passes += 1
    nxt = int(np.argmax(p))
    context.append(nxt)
    if VOCAB[nxt] == END:
        break
    if passes >= max_new:
        break
```

Top-k window and renormalisation, from chapter 4.

```python
idx = order[:k]
renorm = probs[idx] / probs[idx].sum()
```

Top-p with "at least", from chapter 4.

```python
for i in order:
    kept.append(i)
    total += percents[i]
    if total >= p:
        break
```

Softmax with temperature, from chapter 5.

```python
def softmax(z, t=1.0):
    z = z / t
    e = np.exp(z - z.max())
    return e / e.sum()
```

Temperature first, then top-p, from chapter 5.

```python
order = np.argsort(-p)
cum = np.cumsum(p[order])
n = int(np.searchsorted(cum, thr - 1e-12) + 1)
```

Attention for one head, from chapter 6.

```python
scores = Q @ K.T
scaled = scores / np.sqrt(d_k)
A = np.exp(scaled) / np.exp(scaled).sum(axis=1, keepdims=True)
out = A @ V
```

Splitting heads and mixing them, from chapter 6.

```python
s = slice(i * d_k, (i + 1) * d_k)
Z = np.concatenate(heads, axis=1)
out = Z @ W_O
```

## Read more

- [Before you start](/docs/bits/llm-for-gen-ai/session-5/before-you-start): rotation, dot product, softmax with a divisor, running totals, sampling, tokens, top-k routing.
- [Mixture of experts](/docs/bits/llm-for-gen-ai/session-5/mixture-of-experts): router, top-k, capacity, auxiliary loss, shared expert, total against active, the DeepSeek-V3 diagram, the routing lab.
- [RoPE](/docs/bits/llm-for-gen-ai/session-5/rope): rotation, the gap-only property, pairs and frequencies, NoPE layers, iRoPE.
- [Autoregressive generation](/docs/bits/llm-for-gen-ai/session-5/autoregressive-generation): teacher forcing, ChatML and Llama 3.1 templates, the four steps, three stops, cost per token.
- [Decoding](/docs/bits/llm-for-gen-ai/session-5/decoding): greedy, random, top-k, top-p, the correct top-p definition.
- [Temperature](/docs/bits/llm-for-gen-ai/session-5/temperature): dividing logits, order of operations, the example that does not reproduce.
- [Attention worked examples](/docs/bits/llm-for-gen-ai/session-5/attention-numerical-examples): Cats eat fish, Red apple, scaling, causal mask.
- Back to the previous session: [Session 4 cheatsheet](/docs/bits/llm-for-gen-ai/session-4/cheatsheet).
