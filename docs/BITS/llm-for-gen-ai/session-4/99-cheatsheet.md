---
id: bits-llm-s4-cheatsheet
title: "Session 4 cheatsheet: QLoRA, merging and the Transformer block"
sidebar_label: "99 · Cheatsheet"
sidebar_position: 99
slug: /bits/llm-for-gen-ai/session-4/cheatsheet
description: "Full revision sheet for session 4: QLoRA and model merging, the attention review with every matrix shape, layer norm and the feed-forward layer, RMSNorm and norm placement, activations and gated feed-forward layers. RoPE and mixture of experts moved to session 5."
tags: [bits, llm]
---

**In one line.** QLoRA keeps the frozen base in 4 bits and trains 16-bit LoRA matrices, merging averages fine-tuned weights, and the rest of the session walks through the modern Transformer block: attention shapes, RMSNorm with pre-norm and gated SiLU feed-forward layers. RoPE and mixture of experts follow in session 5.

Items marked **(slide-only)** come from the course slides and were not spoken in the recorded session. All of chapter 6 is slide-only.

## The session on one page

```mermaid
flowchart LR
  Q["1 QLoRA and merging<br/>NF4, double quant, paging, alpha merge"] --> A["2 Attention review<br/>Q K V, shapes, W_O"]
  A --> L["3 LayerNorm and FFN<br/>z-score, 4 d squared vs 8 d squared"]
  L --> R["4 RMSNorm and placement<br/>pre-norm, skip path"]
  R --> G["5 Activations and gated FFN<br/>GELU, SiLU, SwiGLU, 2/3 width"]
  G --> P["Session 5<br/>RoPE and MoE"]
```

## Chapter 1: QLoRA, quantisation and model merging

**Point.** QLoRA is LoRA on a frozen 4-bit base: memory shrinks, the trained part stays 16-bit. Merging averages the weights of models that share a base, so one model runs.

- In 30 seconds: a huge atlas photocopied at lower quality still lets you find your way (quantisation); QLoRA keeps that copy frozen and adds full-quality sticky notes (LoRA matrices); a desk that is full moves unused pages to a drawer (paged optimiser); two people annotated the same atlas and you blend their notes into one book (merging).
- Words: quantisation, data type, NF4, dequantisation, double quantisation, paged optimiser, unified memory, model merging, Model Soups, merge kit.
- Idea: LoRA shrinks what is trained, but the frozen base still sits in memory in 16 bits (65B model: 130 GB). QLoRA stores it in 4 bits (a quarter of the space) and keeps the small trainable part in 16 bits. Merging answers a different question: several fine-tunes of one base (chat, code, maths) cost several models of memory, and merging makes one.
- Recap: LoRA adds two trainable matrices, only they are fine-tuned; many variants exist, the idea stays; QLoRA is quantised LoRA; quantisation returns in detail in session 7.
- Quantisation and data types:
  - quantisation is old: reduce the numbers from higher to lower precision; for LLMs, reduce the precision of the parameters;
  - FP32 is floating point 32: 32 bits per number, some for the exponent and some for the mantissa; all training and weights used to be FP32;
  - as models grew, BF16 and FP16 became the popular ones for training and inference; NF4 is the QLoRA data type, 4 bits per number; INT8 is the next step down;
  - the number in each name is the precision in bits; the bit-level layout is not needed in detail.
  - Added: FP32 is 1 sign, 8 exponent, 23 mantissa bits; FP16 is 1, 5, 10; BF16 is 1, 8, 7 (FP32 range, coarser steps). BF16 is the default for LoRA matrices, FP16 the fallback on GPUs without BF16.
- QLoRA, in short:
  - same adapters as LoRA, sitting on a 4-bit quantised base; the base (Llama, Qwen, 0.5B up to 300 to 400B) is loaded in 4 bits;
  - the point is hardware: all weights must be on your system, and an 80 GB or 160 GB model makes memory the problem;
  - weights stored in 4 bits, compute in 16 bits: on the fly the 4-bit weights are dequantised to 16 bits, the forward pass runs, the intermediates are discarded;
  - a GPU smaller than the model's weights can still fine-tune it.
- Three ideas QLoRA introduced: a new data type and two techniques.
  - NF4 (4-bit NormalFloat): weights are roughly normally distributed, clustered near the mean; 4 bits give only 16 levels; place more levels near zero and fewer in the tails.
  - Double quantisation: reducing precision needs constants; weights are split into blocks of 64 with one constant per block; with billions of weights the constants are huge in number, so quantise the constants too. The QLoRA paper (Dettmers et al.) found about 3 GB saved.
  - Paged optimisers: the operating-system idea of virtual memory (pages on demand, secondary storage); here called unified memory (CPU RAM and GPU RAM combined); GPU RAM is small next to CPU RAM; paged attention, covered later, and serving engines use the same concept.
  - Added: the paged state is the optimiser state (Adam's running averages for each trainable weight); it moves to CPU RAM when GPU memory spikes, for example on a long sequence, which prevents an out-of-memory crash.
- End-to-end process, 11 steps:
  1. quantise the pre-trained base first and keep it frozen, in NF4;
  2. QLoRA is LoRA: pre-trained weights untouched plus LoRA matrices;
  3. load the pre-trained weights in 4 bits, not the 16 or 32 bits they were trained in;
  4. attach the LoRA matrices, initialised the LoRA way: B zeros, A normally distributed random numbers;
  5. keep the LoRA matrices in BF16 or FP16;
  6. training has a forward pass and a backward pass; the layer equation is output equals input times weights;
  7. in the forward pass, dequantise the 4-bit weights to 16 bits, compute, and do not store the dequantised copy;
  8. the output becomes the input of the next layer, a computational graph;
  9. the trick: store in 4 bits, compute in 16 bits, so the 4-bit copy stays in memory and the saving is large;
  10. backward pass is the standard LoRA mechanism: no gradient updates on the pre-trained path, only on the LoRA path;
  11. the pre-trained weights are never updated.
  - Correction: to pass the error to earlier layers the backward pass still multiplies by the frozen weights (dequantised again), but no gradient is computed for, and no update made to, the 4-bit weights.
- Questions about QLoRA, answered:
  - why 16 bits in the forward pass? 4 bits lose information, and calculations on lossy numbers give inaccurate output; dequantisation is an algorithm, not chopping off 4 leading or trailing bits (impossible in binary); going down and back both need an algorithm;
  - is memory the only advantage? Yes, and it is huge;
  - the assignment (option 1A or 1B) includes fine-tuning with ready libraries for LoRA and QLoRA; you only tune hyperparameters, and the second webinar covers fine-tuning and decoding;
  - are 16-bit pre-trained weights allocated during the forward pass? No: stored in 4 bits, converted per use, intermediates discarded, only temporary memory used;
  - why are LoRA weights not quantised? That is where learning is written, quantisation loses precision, and they are tiny so there is little memory to save; initialised in full precision (16 bits generally);
  - speed in inference? This is fine-tuning, not inference; a 4-bit model loses some information, experimentally not much, always a trade-off to test for your application;
  - is QLoRA for edge devices? No, it is for fine-tuning; edge devices only deploy; a quantised model deployed anywhere is inference, with no reduced computation; time is not the issue in fine-tuning, memory is;
  - how can there be a forward and backward pass if training is done? Fine-tuning is training with a supervised data set, starting from a checkpoint, not random; CPT uses self-supervised domain data; fine-tuning is controlled because you know the samples; there are three stages: pre-training, fine-tuning, inference.
- Model merging:
  - one slide, many algorithms; the library is MergeKit; the Hugging Face community has uploaded many merged models;
  - take versions of the same base (Llama 2 chat, a maths variant, Code Llama, all 7B), merge them into a model with chat, maths and code abilities;
  - combine the weights layer by layer, with different algorithms; the first was Model Soups, simple linear weight averaging;
  - example: weights 0.12 and 0.06 with coefficient 0.5 each give $0.12 \times 0.5 + 0.06 \times 0.5 = 0.09$; rather than a simple average, a weighted average with alpha for the first model;
  - advantage: one model with several basic capabilities instead of deploying several;
  - Added: the figure shows 0.08 where $0.5 \times 0.07 + 0.5 \times 0.10 = 0.085$ (truncated, not rounded); merging works best with the same architecture and often the same base checkpoint.
  - same shapes and layers needed for linear averaging; other algorithms can merge chosen layers, and research does layer-wise analysis;
  - needs memory to load the models (7B needs at least that much RAM, CPU RAM works), GPUs help through parallel processing; GPU basics return when inference starts;
  - merging versus ensembling: ensembling runs every model and combines answers (several times the compute); merging combines weights once, no learning, one model runs.
- Code results (hand quantiser, no bitsandbytes):
  - block $(0.10, -0.04, 0.02, -0.20)$: scale 0.2, scaled $(0.5, -0.2, 0.1, -1)$, spacing 0.1333, indices $(11, 6, 8, 0)$, restored $(0.0933, -0.04, 0.0133, -0.2)$, errors $(-0.0067, 0, -0.0067, 0)$;
  - 7B: 28.0, 14.0, 7.0, 3.5 GB; 65B: 260.0, 130.0, 65.0, 32.5 GB; scale overhead 0.5 then 0.127 bits; saved on 65B 3.03 GB; effective 4.127 bits; 65B at that rate 33.5 GB;
  - NF4-style levels against even grid (4096 blocks of 64): MSE $4.07\times10^{-6}$ to $3.36\times10^{-6}$ (about 17 percent), MAE $1.71\times10^{-3}$ to $1.45\times10^{-3}$; levels near zero $\pm0.042, \pm0.127$ against $\pm0.067, \pm0.2$; 68.2 percent of weights within one sigma; real NF4 is a fixed table with an exact zero; modest gain;
  - QLoRA layer: stored base uint8, LoRA bfloat16; B = 0 output equals the dequantised base; base quantisation error max 0.0462; gradient on A zero while B = 0, on B non-zero; base has no gradient; trainable 32 of 64 (toy); real size $2 \times 4096 \times 8 = 65{,}536$ against $16{,}777{,}216$, 0.39 percent;
  - merging toy: specialists 0.003 on own task, 10.223 and 10.669 on the other; same-base alpha 0.5 merge: A 2.615, B 2.785; different-init merge: A 3.899, B 3.093; alpha sweep 0.00 to 1.00: A 10.223, 5.809, 2.615, 0.646, 0.003; B 0.003, 0.693, 2.785, 6.227, 10.669; the merge is a compromise, not good at both;
  - SLERP (added, not class content): linear alpha 0.5 gives $[[0.09, 0.085],[0.09, 0.10]]$; angle 32.23 degrees; SLERP $[[0.0937, 0.0885],[0.0937, 0.1041]]$; norms m1 0.1841, m2 0.1965, linear 0.1828, SLERP 0.1903; orthogonal unit vectors: linear 0.7071, SLERP 1.0000; no claim that SLERP is better.
- Limits: QLoRA saves memory, not work (dequantise at every multiplication, step may be slower, not timed); if the 16-bit model fits, plain LoRA is simpler; the 48 GB single-GPU claim for 65B is from the paper, unverified here.

## Chapter 2: Attention and multi-head attention, a review

**Point.** Each token asks a question of earlier tokens (query), they advertise content (key), and the best matches lend their contribution (value). Several heads run in parallel and $W_O$ restores the size.

- In 30 seconds: reading "My name is Maarten", at "Maarten" you glance back; query is "what am I looking for", key is "what do I contain", value is "what do I contribute"; multi-head is several readers looking for different patterns who then pool notes.
- Words: query, key, value, $n$, $d$, $d_k$, $d_v$, $h$, masked attention, cross attention, $W_O$.
- Idea: a token vector becomes a context-aware vector, a blend of the values of the tokens it attended to; the weights come from query-key matches; shapes are bookkeeping so this runs for all tokens and heads in a few matrix multiplications.
- Worked token 3 ($d_k = 2$): $q_3 = (1,0)$, $k_1 = (1,1)$, $k_2 = (0,2)$, $k_3 = (2,0)$, $v_1 = (1,0)$, $v_2 = (0,1)$, $v_3 = (1,1)$.
  1. dots: $1, 0, 2$;
  2. divide by $\sqrt 2 = 1.4142$: $(0.7071, 0, 1.4142)$;
  3. exponentials $2.0281, 1, 4.1133$, sum $7.1414$; weights $(0.284, 0.140, 0.576)$;
  4. output $0.284 v_1 + 0.140 v_2 + 0.576 v_3 = (0.860, 0.716)$.
- Module map: input side (token embedding, position embedding), the Transformer, the language-modelling head, the pre-training objective, data pre-processing, standard network training, fine-tuning; inference starts next module; this module covers architecture: attention and Transformer review, then normalisation (LayerNorm, RMSNorm, placement), positional encoding (RoPE), advanced activations, mixture of experts.
- Merging versus ensembling (asked again here): same idea in ML language (average, max, mean over models); the difference is there is no learning in a merge, the learned parameters are merged.
- Where attention sits:
  - centre of the Transformer, popular compared with the RNN; introduced in 2017 by Vaswani et al.; the original was an encoder-decoder for machine translation; generative AI uses decoder-only models;
  - encoder: bidirectional self-attention; decoder: masked self-attention (previous tokens only; autoregressive, no peeking at the future of training data); masked positions get negative infinity before the softmax; the first word looks at nothing ahead, the second at the first only;
  - cross attention exists only in encoder-decoder models, extra to the self-attention in both halves, connecting them;
  - Correction: the mask is negative infinity added before the softmax so the weight is exactly 0; positive infinity would dominate.
- Original diagram: input embeddings plus position encoding, then $N$ encoder layers (bidirectional multi-head attention, feed-forward); a connection from the encoder to the decoder feeds cross attention; decoder has masked attention, then multi-head (cross) attention, then feed-forward; decoder-only has no cross attention.
- GPT-1 style decoder: token embedding plus position embedding, masked multi-head self-attention, layer norm, skip connection (attention sub-layer), then the feed-forward sub-layer, finally a text prediction head and a task classifier head (the language-modelling head).
- Self-attention steps: tokenise, each token becomes a vector $X$; from $X$ make query, key, value; dot product of query and key, scale (the attention score), softmax (attention weights), multiply by values (context vector).
- Token 3 as the example: process token 3 with $q_3$ against keys of tokens 1 to 3; each token provides its own query when processed, so $q_1$ and $q_2$ are not reused.
- Dimensions: $n$ sequence length, $d$ model dimension (embedding length), $h$ heads, $d_k$ and $d_v$ per head. From $X$ ($n \times d$): $W_Q, W_K$ are $d \times d_k$, $W_V$ is $d \times d_v$; the first dimension stays, $d$ shrinks to $d_k$ or $d_v$. Do not memorise: the middle sizes of a matrix product must match. Usually $d_k$ equals the query size; $d_v$ may differ.
- Scores: $Q K^\top$ is $(n \times d_k)(d_k \times n) = n \times n$; softmax keeps $n \times n$; times $V$ gives $n \times d_v$.
- Real configurations: original Transformer $d = 512$, 8 heads, $d_k = d_v = 64$; Llama 3 8B $d = 4096$, $h = 32$, $d_k = d_v = 128$. Correction: GPT-2 small is 768 with 12 heads (from memory of the paper, not re-checked), not 512.
- Multi-head: each head has its own $W_Q, W_K, W_V$ (512 by 64 in vanilla); heads may specialise (syntax, semantics); concatenate head outputs, multiply by $W_O$.
- Why $W_O$: restore the input dimension (the layer's input and output sizes match so it can stack); learnable so interaction between dimensions is kept instead of deleting or adding bits; learnable matrices of attention are $W_Q$, $W_K$, $W_V$, $W_O$. Correction: $W_O$ is a down projection only if $h\,d_v > d$; in vanilla it is square $512 \times 512$ and still mixes heads. Up and down projections also appear in LoRA and adapters.
- Shape table (vanilla, $n = 4$): $X$ $4 \times 512$; each $W^i$ $512 \times 64$; each $Q_i, K_i, V_i$ $4 \times 64$; head output $4 \times 64$; 8 heads concatenated $4 \times 512$; $W_O$ $512 \times 512$; output $4 \times 512$. Adding 8 heads would give $4 \times 64$, not the same as concatenation.
- Slide-only: self-attention gives an uncompressed view of the whole sequence with fast training, the matrix is created in one go so it parallelises; the dot product measures similarity and higher means more relevant; the $\sqrt{d_k}$ scale keeps scores from destabilising the softmax; $W_O$ mixes heads in every output dimension and restores $d_{model}$ for the residual add.
- Code results:
  - shapes printed as in the table; softmax row sums all 1;
  - token 3 by code matches: dots $(1, 0, 2)$, weights $(0.284, 0.14, 0.576)$, output $(0.86, 0.716)$;
  - causal mask: first row $(1, 0, 0, 0)$, row 2 $(0.332, 0.668, 0, 0)$, row 3 $(0.743, 0.059, 0.198, 0)$, row 4 $(0.328, 0.205, 0.315, 0.153)$; all rows sum to 1;
  - parameters per layer: original 1,048,576 = $4d^2$ (each of the four matrices 262,144); Llama-3-8B 67,108,864 = $4d^2$ (each 16,777,216); heads do not change the total (plain multi-head assumed; key and value sharing not checked);
  - scale test: standard deviation of $q \cdot k$ is 8.027 without scaling (about $\sqrt{64} = 8$) and 1.003 with; softmax of raw scores gives largest weight 1.0, scaled 0.647 (random vectors, not trained).
- Limits: the $n \times n$ table grows with the square of the length; very many heads shrink $d_k$ ($d = 512$ with 64 heads gives 8); head roles are a picture, not measured.

## Chapter 3: Layer normalisation and the feed-forward layer

**Point.** LayerNorm keeps each token's vector at a steady scale (z-score, then learnable $\gamma$ and $\beta$); the feed-forward layer is the two-layer network where learning happens, and it holds twice the weights of attention.

- In 30 seconds: compare a 90 decibel shout with a 10 decibel whisper by first matching volume; attention is the meeting where tokens exchange information, the feed-forward layer is each token thinking alone about what it heard.
- Words: hidden vector, z-score, layer normalisation, $\gamma$, $\beta$, feed-forward network (FFN), $d_{ff}$, non-linearity, residual (skip) connection.
- Idea: some numbers get huge and some tiny after layers, so the next layer is dominated; fix by putting all numbers on a common scale, per token, after each sublayer. Attention only mixes by weighted averages, so the FFN with its bend learns curved patterns.
- Worked normalisation of $a = (2, 4, 6, 8)$:
  1. mean $\mu = 5$;
  2. distances $-3, -1, 1, 3$;
  3. variance $(9 + 1 + 1 + 9)/4 = 5$;
  4. $\sigma = \sqrt 5 = 2.236$;
  5. normalised $(-1.342, -0.447, 0.447, 1.342)$;
  6. new mean 0, variance 1;
  7. with $\gamma = 2$, $\beta = 1$: $(-1.684, 0.106, 1.894, 3.684)$.
- Sizes ($d = 512$, $d_{ff} = 2048$): attention $4 \times 512^2 = 1{,}048{,}576$; FFN $2 \times 512 \times 2048 = 2{,}097{,}152$, twice as many.
- Why LayerNorm: wrong guesses to avoid: penalising large weights, overfitting, mapping output to 0 to 1 (the target is mean 0 and variance 1, not a range), and it is not a regulariser (learned weights should not be controlled). It normalises the output of masked self-attention, which is a token's context-aware hidden vector. Min-max maps to a fixed range; the z-score gives mean 0 and variance 1; the twist is that it runs across the feature dimension of one token.
- Formula: $\mu$ and $\sigma$ over the $d$ numbers of one token (not the sentence); $\epsilon$ inside the root avoids division by zero; then times $\gamma$ and plus $\beta$ (learnable vectors of $d$ entries each).
- Six-number picture: $(5.61, 14.32, 0, 34.88, 38.70, 11.29)$, mean 17.47, variance 207.91 in the figure (207.97 computed; rounded inputs); LayerNorm gives $(-0.82, -0.22, -1.21, 1.21, 1.47, -0.43)$, mean 0 and variance 1.
- Slide-only: keeps a stable scale across deep stacks; works per token so it does not depend on batch size or sequence length (an advantage over batch-style normalisation).
- Attention versus feed-forward: attention captures context for every token; FFN is the classical multi-layer perceptron with two layers; a hidden layer captures patterns, and the non-linearity captures non-linear patterns; without it attention only gives a context-aware representation.
- CNN comparison: convolutions extract feature vectors (edges, corners, textures; strictly features, not patterns), then a feed-forward network learns to predict, like engineered features in a table fed to a vanilla network; in a Transformer attention extracts the features and the FFN learns.
- Questions:
  - last layer of the FFN is a linear layer, no softmax; the vocabulary probabilities come later in the language-modelling head;
  - global average pooling belongs to the convolution side; replacing the FFN with it is not known to have been done and would be research.
- Sizes: $\text{FFN}(x) = \text{ReLU}(x W_1 + b_1) W_2 + b_2$; $W_1$ is $d \times d_{ff}$, $W_2$ is $d_{ff} \times d$; the output is $d$ so the residual add lines up; output layer has no non-linearity. In the original $d_{ff} = 2048 = 4d$.
- Parameters: attention $4d^2$; FFN $d \times 4d + 4d \times d = 8d^2$ (twice); the FFN dominates the weights, so it is the first target of quantisation and mixture of experts; $4d$ is the vanilla choice and varies.
- Slide-only: the FFN treats each token independently with the same weights at every position (checked in code).
- Examined: FFN holds most weights ($8d^2$ against $4d^2$), $W_1$ is $d \times d_{ff}$, $W_2$ is $d_{ff} \times d$, LayerNorm is for stable scale not regularisation.
- Four places modern LLMs improved: positional encoding (original: sinusoidal, sines and cosines added to the embedding; replaced by RoPE), normalisation (LayerNorm to RMSNorm and placement), attention, feed-forward (plain to gated, then MoE).
- Code results: hand example mean 5.0, variance 5.0, normalised $(-1.342, -0.447, 0.447, 1.342)$; six numbers mean 17.47, variance 207.97, normalised as above, after: mean 0.0, variance 1.0; with $\gamma = (2, 2, 2, 0.5, 0.5, 0.5)$ and $\beta = (1, 0, 0, 0, 0, -1)$: $(-0.64, -0.44, -2.42, 0.6, 0.74, -1.21)$; multiplying the vector by 10 gives the same result (difference 0.0); toy FFN shapes (5, 8), hidden (5, 32), output (5, 8); token by token equals all at once; swapping two tokens swaps two outputs; counts 1,048,576 and 2,097,152 (ratio 2.0) for $d = 512$; 67,108,864 and 134,217,728 (ratio 2.0) for $d = 4096$, $d_{ff} = 16384$; ratio is $2 d_{ff}/(4d)$ in general.

## Chapter 4: RMSNorm and where to place the normalisation

**Point.** Two independent changes: RMSNorm divides by the root mean square and skips the mean, and pre-norm moves the norm into the side branch so the skip path stays a clean gradient road.

- In 30 seconds: LayerNorm centres the numbers and squeezes their spread, and only the squeeze matters, so RMSNorm keeps only that; a skip connection is a motorway, and a norm on it is a toll booth in every layer, so move it to the side road.
- Words: RMS, RMSNorm, gain $g$, skip connection, sublayer, post-norm, pre-norm, vanishing gradient.
- Idea: one change is what the norm computes (less work), the other is where it sits (off the skip path); a model can combine them freely.
- Worked RMSNorm of $a = (3, 4)$, $g = 1$:
  1. squares 9 and 16;
  2. mean of squares $12.5$;
  3. RMS $\sqrt{12.5} = 3.536$;
  4. output $(0.849, 1.131)$;
  5. new RMS 1, mean 0.99, not centred.
- LayerNorm on $(3, 4)$: mean 3.5, variance 0.25, $\sigma = 0.5$, output $(-1, 1)$.
- Placement with one number ($x = 10$, sublayer adds 2): post-norm $\text{Norm}(10 + 2) = \text{Norm}(12)$ alters the 10; pre-norm $10 + \text{Sublayer}(\text{Norm}(10))$ passes the 10 intact.
- Problem with LayerNorm: two statistics ($\mu$, $\sigma^2$) and two parameters ($\gamma$, $\beta$); the RMS norm paper says one statistic suffices.
- RMSNorm: $\text{RMS}(a) = \sqrt{\frac{1}{n}\sum a_i^2 + \epsilon}$, output $a_i / \text{RMS}(a) \cdot g_i$; $n = d$; fewer trainable parameters (no $\beta$).
- Idea: control magnitude, do not force a zero mean; paper reports 7 to 64 percent faster than LayerNorm (fewer operations, no mean); no accuracy loss observed; almost all LLMs use it.
- Users (slide list): RMSNorm in Llama 1 to 3, Mistral, Qwen 2, 2.5 and 3, DeepSeek-V2 and V3, Gemma; LayerNorm in GPT-2 and BERT.
- Six-number picture: RMSNorm output $(0.25, 0.63, 0.00, 1.54, 1.71, 0.50)$, mean 0.77, variance 0.41; not mean 0 and variance 1.
- Skip connection: the line around the sublayer; forward pass carries original values on; backward pass gives the gradient a direct path so derivatives are not lost (vanishing gradient).
- Post-norm: sublayer, add the skip, then norm (add first, then norm); the original Transformer and BERT; the gradient must pass the norm, so no clean path.
- Pre-norm: normalise the input to the sublayer, keep the output; the carried input is not normalised; forward pass forwards the input to the deepest layer; backward path is clean; in post-norm all gradients are normalised, adding to the vanishing problem in deep stacks.
- Equations: post-norm $x \leftarrow \text{Norm}(x + \text{Sublayer}(x))$; pre-norm $x \leftarrow x + \text{Sublayer}(\text{Norm}(x))$.
- Three decoders: original (post-norm, norm after add); Llama 3 8B (RMSNorm, pre-norm before attention and before the FFN, plus a final RMSNorm); OLMo 2 7B (RMSNorm after each layer but inside the residual branch; extra $\gamma$ not drawn). Almost all current LLMs keep the norm inside the branch, so the skip stays direct forward and backward.
- Slide-only: Gemma 2 and 3 normalise before and after the sublayer, inside the branch: $x \leftarrow x + \text{Norm}(\text{Sublayer}(\text{Norm}(x)))$; some post-norm versions add a final norm.
- Correction: $x \leftarrow x + \text{Norm}(\text{Sublayer}(x))$ is the norm-inside-residual form (OLMo 2), not original post-norm $\text{Norm}(x + \text{Sublayer}(x))$.
- Questions on placement: the benefit of normalising input is a design choice found better by experiment; you do nothing yourself; input to the sublayer is controlled so output is controlled; it is feature scaling on the input, not the output.
- Slide-only table (post-norm against pre-norm):
  - used by: original and BERT; GPT-2, Llama, Qwen, DeepSeek, Mistral;
  - residual stream: re-normalised each layer; never normalised;
  - gradient to early layers: rescaled about $N$ times; arrives intact, a gradient highway;
  - training: needs warm-up, deep stacks diverge; stable without warm-up, higher learning rate tolerated (Xiong et al., 2020);
  - weakness: hard when deep; stream grows with depth, so a final norm before the language-modelling head (logit scale would otherwise depend on depth, like an uncontrolled temperature).
- Sample exam question: design a decoder-only LLM with over 100 layers, stable training, lower computation. Answer RMSNorm with pre-norm: RMSNorm drops mean and $\beta$, one reduction, comparable quality; pre-norm gives a clean identity skip, no warm-up, higher learning rate; add a final norm; optional hybrid placement (OLMo 2, Gemma 3); Llama 3, Qwen, DeepSeek, Mistral use it. Flagged to be discussed again in the last session.
- Code results: input mean 17.47, variance 207.97, RMS 22.65; LayerNorm $(-0.82, -0.22, -1.21, 1.21, 1.47, -0.43)$ mean 0, variance 1; RMSNorm $(0.25, 0.63, 0, 1.54, 1.71, 0.5)$ mean 0.77, variance 0.41, output RMS 1.0, signs preserved; hand example RMS 3.536, $(0.849, 1.131)$; $(300, 400, 0, -100)$ and the same divided by ten both give $(1.177, 1.569, 0, -0.392)$.
- Depth experiment (random tanh sublayers, width 64, mean of 20 seeds): gradient norm at the input, post-norm 11.6778, 23.1817, 43.3861 and pre-norm 10.2534, 9.9260, 11.6532 at 12, 48, 96 layers. The surprise: post-norm grew with depth, not vanished; pre-norm stayed near 10 to 12. An early version with the plain sum as loss printed 0.0000 because a normalised vector sums to zero, so use a random projection. At initialisation only; no trained model, no warm-up, no spread reported.

## Chapter 5: Activations and the gated feed-forward network

**Point.** Smooth GELU and SiLU replace ReLU, and a three-matrix gated layer lets a learned gate decide, per dimension, how much of the value passes; the width shrinks to two-thirds so parameters stay equal.

- In 30 seconds: ReLU is a tap with a sharp corner; GELU and SiLU round it; a gated layer has two taps in a row, the first decides how far the second opens for each pipe; a third matrix is paid for by narrower pipes.
- Words: activation function, ReLU, dying ReLU, GELU, SiLU or Swish, gate, GLU, SwiGLU, GeGLU, $d_{ff}$.
- Idea: without an activation two linear layers collapse into one; the activation lets the model learn curves; what changed is the function inside the Transformer and what surrounds it.
- Activations, point by point:
  - ReLU is $\max(0, x)$, sharp at 0; a negative input gives output 0 and gradient 0, and a unit negative on every example never updates (dying ReLU);
  - leaky ReLU keeps a small slope for negatives;
  - Transformers use GELU and Swish (SiLU); GELU is smoother but costlier;
  - GELU is $x\,\Phi(x)$, $\Phi$ the standard Gaussian CDF (a probability between 0 and 1);
  - GPT-2, GPT-3, Gemma and BERT use GELU (no dying problem, smooth gradients);
  - Swish or SiLU uses the sigmoid, slightly less smooth, faster and cheaper; Llama, Qwen, DeepSeek, Mistral, GPT-OSS and Sarvam use it, mostly an engineering choice;
  - formulas are for understanding only.
  - Correction: SiLU is $x \cdot \sigma(x)$; do not confuse it with SELU.
- Worked at $x = 1$: ReLU 1; SiLU $1/(1 + e^{-1}) = 1/1.3679 = 0.7311$; GELU $\Phi(1) = 0.8413$. At $x = -1$: ReLU 0, GELU $-0.1587$, SiLU $-0.2689$ (the small dip is the rounded corner).
- Recalled FFN: linear, activation, linear; original used ReLU; BERT moved to GELU (the idea is unchanged); today the gated FFN is used.
- Gated FFN:
  - known as a gated linear unit (GLU); SwiGLU uses Swish, GeGLU uses GELU, the only difference;
  - $V$ here is not the attention value; it is just another weight matrix;
  - $x$ goes through $W_1$ then the activation (the gate); also directly through $V$ (linear, no activation); the two are multiplied element by element; then $W_2$.
- What the gate is for: as in an RNN, a gate forgets or controls input; per dimension it controls how much of the ungated $V$ path passes; the original layer has one path with a fixed per-value filter; the gate has learnable parameters, so it is per-dimension feature selection built in; practically all LLMs use it today: SwiGLU in Llama, Qwen, Mistral, GPT-OSS, DeepSeek (every expert), GeGLU in Gemma.
- Worked gated pass: $x = (1, -2, 0.5)$, hidden width 4.
  1. $x W_1 = (0, -2.5, -0.5, 4.25)$;
  2. SiLU gate $(0, -0.1896, -0.1888, 4.1902)$;
  3. value $x V = (2.5, -1, -1.5, 0)$;
  4. product $(0, 0.1896, 0.2832, 0)$;
  5. output $(0.2832, 0.4728)$; the plain FFN gives $(1.9063, -2.4735)$.
- Three matrices: $W_1$, $V$, $W_2$; in code `gate_proj`, `up_proj`, `down_proj`; the count should not grow, so the hidden width shrinks (model-specific).
- Parameter count: plain $2 d\, d_{ff}$; gated $3 d\, d_{ff}'$; equal when $d_{ff}' = \tfrac{2}{3} d_{ff}$; only $d_{ff}$ can change because $d$ is shared by every layer and the residual stream; all three matrices are learnable. $d = 512$: $2{,}097{,}152$ against $3 \cdot 512 \cdot 1365 = 2{,}096{,}640$. Real models round to hardware-friendly widths.
- Is the plain SiLU not a gate too? No: same function, different job; in the plain layer the result controls nothing, in the gated layer the processed value controls the other path (as the same sigmoid in an RNN can be an activation or a gate). The width is split across paths; read a model configuration for exact sizes.
- Examined: gate path, value path, three matrices, narrower $d_{ff}$; no numerical questions on these topics; read sample papers, past papers and the session-8 revision slides before session 8.
- Why different heads learn different patterns: toy words king, queen, apple, orange with four dimensions (living thing, male, food, object); qualitative values only (king high, high, low, low; queen high, low, low, low; apple and orange low or mid, low, high, low); real embeddings have more dimensions (512 originally); split 512 into $64 \times 8$ so each head gets 64 numbers; with four heads, one dimension each, so head 1 learns living, head 2 gender, head 3 food, head 4 object; projection matrices are learned. Correction: real heads read learned mixtures, and no human labels them; the point is that different projections let heads attend to different patterns.
- Where the embeddings come from: layer 1 input is the token embedding, layer 2 input is layer 1's output; each layer transforms it, the multi-head layer divides it among heads; context comes after the whole sentence is read (the word bank).
- Head size: $d = 512$, $h = 8$ gives $d_k = 64$; four heads over 4 numbers gives 1 each.
- Remaining topics: MoE and RoPE.
- Code results: GELU at $-3, -1, -0.5, 0, 0.5, 1, 3$: $-0.0040, -0.1587, -0.1543, 0, 0.3457, 0.8413, 2.9960$; SiLU: $-0.1423, -0.2689, -0.1888, 0, 0.3112, 0.7311, 2.8577$; slopes at 0: ReLU 0 left and 1 right, GELU and SiLU 0.5 both; slopes at $-6, -3, -1$: ReLU 0; GELU $-0.00000, -0.01195, -0.08332$; SiLU $-0.01233, -0.08810, 0.07233$; smooth does not mean immune (GELU slope zero at $-6$).
- Parameter counts: $d = 512$: plain 2,097,152, gated 2,096,640 (gap 512, 0.0244 percent), gated with $d_{ff}$ kept 3,145,728 (1.50 times); $d = 4096$: plain 134,217,728, gated width 10,923 gives 134,221,824 (gap $-4{,}096$), kept 201,326,592 (1.50 times).
- Gated pass in code equals the hand steps.

## Chapter 6 moved to session 5

- RoPE and mixture of experts are taught in the next class meeting. See [Mixture of experts](/docs/bits/llm-for-gen-ai/session-5/mixture-of-experts) and [RoPE](/docs/bits/llm-for-gen-ai/session-5/rope).

## Formulas and numbers to remember

| Formula | In words | Example |
| --- | --- | --- |
| $\text{GB} = \text{params} \times \text{bits} / 8$ | Memory of weights | 7B at 4 bits: $3.5$ GB |
| $s = \max \lvert w \rvert$, then $w / s$ | Scale constant of a block | $0.20$ for the block $(0.10, -0.04, 0.02, -0.20)$ |
| level $k = -1 + k \cdot 2/15$ | 16 evenly spaced 4-bit levels | spacing $0.1333$ |
| $h = W_{\text{deq}}\, x + B A x$ | Quantised frozen path plus 16-bit correction | $0.28 + 0.02 = 0.30$ |
| $32/64 \to 8/64 + 32/(64 \cdot 256)$ | Scale overhead, double quantisation | $0.5 \to 0.127$ bits per weight |
| $W_{\text{merged}} = \alpha W_1 + (1-\alpha) W_2$ | Linear weight average | $0.12, 0.06$ give $0.09$ |
| $\text{Attention} = \text{softmax}(Q K^\top / \sqrt{d_k})\, V$ | Score, scale, weights, blend | token 3: $(0.860, 0.716)$ |
| $d_k = d / h$ | Head width | $512/8 = 64$; $4096/32 = 128$ |
| $Q K^\top$ is $(n \times d_k)(d_k \times n)$ | Score table | $n \times n$ |
| $\text{MultiHead} = (\text{head}_1 \oplus \dots \oplus \text{head}_h) W_O$ | Concatenate, then mix | $4 \times 512$ out |
| $4 d^2$ | Attention weights per layer | $1{,}048{,}576$ at $d = 512$ |
| $\bar x = (x - \mu) / \sqrt{\sigma^2 + \epsilon}$ | LayerNorm z-score per token | $(2,4,6,8)$ gives $(-1.342, \dots, 1.342)$ |
| $\gamma \bar x + \beta$ | Learnable stretch and shift | $\gamma = 2$, $\beta = 1$ |
| $\text{FFN} = \text{ReLU}(x W_1 + b_1) W_2 + b_2$ | Expand to $d_{ff}$, bend, project back | $512 \to 2048 \to 512$ |
| $8 d^2$ | FFN weights ($d_{ff} = 4d$) | $2{,}097{,}152$ at $d = 512$ |
| $\text{RMS}(a) = \sqrt{\overline{a^2} + \epsilon}$, output $a / \text{RMS} \cdot g$ | RMSNorm, no mean, no $\beta$ | $(3,4)$ gives $(0.849, 1.131)$ |
| post: $\text{Norm}(x + F(x))$; pre: $x + F(\text{Norm}(x))$ | Where the norm sits | pre-norm keeps the skip clean |
| $\text{GELU} = x\,\Phi(x)$, $\text{SiLU} = x\,\sigma(x)$ | Smooth activations | at 1: $0.8413$, $0.7311$ |
| $(\text{act}(x W_1) \odot x V) W_2$ | Gated FFN | output $(0.2832, 0.4728)$ |
| $d_{ff}' = \tfrac{2}{3} d_{ff}$ | Same parameters with three matrices | $1365$ for $2048$ |
| $\tilde q_m^\top \tilde k_n = q_m^\top R((n-m)\theta) k_n$ | RoPE depends on distance | $-0.841964$ at gap 1 |
| $S + 8E = 47$, $S + 2E = 13$ | Mixtral expert size | $E = 5.67$B, $S = 1.67$B |
| $n \sum_i f_i p_i$ | Auxiliary load-balance loss | $1.0372$ (1.0 when even) |

| Quantity | Value |
| --- | --- |
| 7B at FP32, BF16, INT8, 4 bits | 28, 14, 7, 3.5 GB |
| 65B at FP32, BF16, INT8, 4 bits | 260, 130, 65, 32.5 GB |
| Double quantisation | $0.5 \to 0.127$ bits, saves $3.03$ GB on 65B, effective $4.127$ bits, 65B at $33.5$ GB |
| NF4-style against even grid | MSE $4.07\times10^{-6} \to 3.36\times10^{-6}$ (about 17 percent) |
| Merge toy, alpha 0.5 | A $2.615$, B $2.785$ against $0.003$ for the specialist |
| Original Transformer | $d = 512$, 8 heads, $d_k = 64$, $d_{ff} = 2048$ |
| Llama 3 8B | $d = 4096$, 32 heads, $d_k = 128$ |
| Attention per layer | $1{,}048{,}576$ ($d = 512$); $67{,}108{,}864$ ($d = 4096$) |
| FFN per layer | $2{,}097{,}152$ ($d = 512$); $134{,}217{,}728$ ($d = 4096$, $d_{ff} = 16384$) |
| Scale of $q \cdot k$ ($d_k = 64$) | std $8.027$ raw, $1.003$ scaled; largest weight $1.0$ against $0.647$ |
| RMSNorm speed | 7 to 64 percent faster than LayerNorm (paper) |
| Gradient at input, 12 / 48 / 96 layers | post $11.68, 23.18, 43.39$; pre $10.25, 9.93, 11.65$ |
| Gated against plain | 2,096,640 against 2,097,152; with kept width 1.50 times |
| RoPE | gap 1: $-0.841964$; gap 5: $1.888884$; gap $-1$: $-2.024045$ |
| Mixtral 8x7B | 47B total, 13B active (27.7 percent) |
| DeepSeek-V3 | 671B total, 37B active (5.5 percent), 256 routed plus 1 shared, top-8 |
| Llama 4 Maverick / GPT-OSS-120B | 4.2 percent / 4.4 percent active; GPT-OSS at 4 bits 58.5 GB |
| Router run | loads up to 335 against capacity 312, 23 over, aux loss $1.0372$ |

## Flows and diagrams

The QLoRA layer, forward and backward:

```mermaid
flowchart LR
  X["Input x"] --> W4["W stored in 4-bit NF4<br/>frozen"]
  W4 -->|"dequantise to BF16<br/>use then discard"| H["Add: output h"]
  X --> A["A in BF16<br/>trainable"]
  A --> B["B in BF16<br/>starts at 0"]
  B --> H
  H --> L["Loss"]
  L -->|"gradient reaches only A and B"| A
```

Quantising one block:

```mermaid
flowchart TD
  W["Block of weights"] --> S["Scale = largest absolute value"]
  S --> D["Divide: values in minus 1 to 1"]
  D --> N["Snap to nearest of 16 levels"]
  N --> I["Store 4-bit index plus scale"]
  I --> R["Dequantise: level times scale"]
```

Merge or not:

```mermaid
flowchart TD
  Q["Merge these models?"] --> S{"Same shapes and layers?"}
  S -->|"no"| N["Linear averaging impossible<br/>other algorithms merge chosen layers"]
  S -->|"yes"| P{"Same base checkpoint?"}
  P -->|"yes"| G["Most likely to work<br/>result is a compromise"]
  P -->|"no"| R["Risky, test it"]
```

Fine-tuning stages:

```mermaid
flowchart LR
  P["Pre-training<br/>self-supervised, huge data"] --> F["Fine-tuning<br/>supervised labelled data"]
  P --> C["Continued pre-training<br/>self-supervised domain data"]
  F --> I["Inference"]
```

One attention head with shapes:

```mermaid
flowchart LR
  X["X<br/>n by d"] --> Q["Q K V<br/>n by d_k"]
  Q --> S["Scores<br/>n by n"]
  S --> W["Softmax rows sum to 1<br/>n by n"]
  W --> O["Weights times V<br/>n by d_v"]
  O --> C["Concatenate h heads<br/>n by h d_v"]
  C --> Y["Times W_O<br/>n by d"]
```

Encoder, decoder and cross attention:

```mermaid
flowchart LR
  subgraph Enc["Encoder, N layers"]
    E1["Bidirectional self-attention"] --> E2["Feed-forward"]
  end
  subgraph Dec["Decoder, N layers"]
    D1["Masked self-attention"] --> D2["Cross attention<br/>encoder-decoder only"]
    D2 --> D3["Feed-forward"]
  end
  Enc -->|"encoder output"| D2
```

The Transformer block, repeated:

```mermaid
flowchart TB
  T["Token vectors"] --> ATT["Attention sublayer<br/>mixes across tokens"]
  ATT --> AN1["Add and norm"]
  AN1 --> FF["Feed-forward sublayer<br/>per token, most weights"]
  FF --> AN2["Add and norm"]
  AN2 --> OUT["Same shape, richer content"]
```

LayerNorm against RMSNorm:

```mermaid
flowchart TB
  subgraph LN["LayerNorm"]
    L1["Token vector"] --> L2["Mean and variance"]
    L2 --> L3["Subtract mean, divide by std"]
    L3 --> L4["Times gamma, plus beta"]
  end
  subgraph RN["RMSNorm"]
    R1["Token vector"] --> R2["Mean of squares, root"]
    R2 --> R3["Divide by RMS"]
    R3 --> R4["Times g"]
  end
```

Post-norm against pre-norm:

```mermaid
flowchart TB
  subgraph POST["Post-norm"]
    P0["x"] --> P1["Sublayer"] --> P2["Add"] --> P3["Norm"] --> P4["Output"]
    P0 -->|"skip"| P2
  end
  subgraph PRE["Pre-norm"]
    Q0["x"] --> Q1["Norm"] --> Q2["Sublayer"] --> Q3["Add"] --> Q4["Output"]
    Q0 -->|"skip untouched"| Q3
  end
```

Plain against gated feed-forward:

```mermaid
flowchart TD
  X["x"] --> W1["x W1"]
  X --> V["x V, linear value path"]
  W1 --> ACT["SiLU or GELU<br/>the gate"]
  ACT --> M["Multiply element by element"]
  V --> M
  M --> W2["W2"]
  W2 --> O["Output"]
```

Activation family:

```mermaid
flowchart TD
  R["ReLU<br/>sharp corner, can die"] --> G["GELU<br/>x times Gaussian CDF<br/>BERT, GPT-2, GPT-3, Gemma"]
  R --> S["SiLU or Swish<br/>x times sigmoid, cheaper<br/>Llama, Qwen, DeepSeek, Mistral, GPT-OSS"]
```

RoPE in attention:

```mermaid
flowchart TD
  T1["token at m"] --> WQ["W_Q gives q"] --> RQ["rotate by m theta"]
  T2["token at n"] --> WK["W_K gives k"] --> RK["rotate by n theta"]
  T2 --> WV["W_V gives v<br/>never rotated"]
  RQ --> SC["score depends on n minus m"]
  RK --> SC
  SC --> SM["softmax"] --> OUT["weighted sum of v"]
  WV --> OUT
```

Mixture-of-experts layer with capacity:

```mermaid
flowchart TD
  T["Token after attention"] --> R["Router softmax<br/>per token and per layer"]
  R --> P["Pick top-k experts"]
  P --> F{"Expert at capacity?"}
  F -->|"no"| RUN["Expert runs, output times gate value"]
  F -->|"yes"| N["Next best expert"]
  N --> F2{"Also full?"}
  F2 -->|"no"| RUN
  F2 -->|"yes"| SKIP["Token overflow<br/>skips this layer's experts"]
  RUN --> SUM["Weighted sum, plus shared expert"]
```

## Compare and choose

Data types:

| Type | Bits | Use |
| --- | --- | --- |
| FP32 | 32 | Conventional training, early models |
| FP16, BF16 | 16 | Popular for training and inference; LoRA matrices (BF16 default) |
| INT8 | 8 | Quantising further |
| NF4 | 4 | QLoRA frozen base |

LoRA, QLoRA, merging and ensembling:

| | Trains | Base in memory | Result |
| --- | --- | --- | --- |
| LoRA | A and B | 16 bits | Adapter on a 16-bit base |
| QLoRA | A and B (BF16) | 4 bits NF4 | Same adapter, base a quarter of the size |
| Merging | Nothing | Several models loaded once | One model, one forward pass |
| Ensembling | Nothing | All models resident | Every model runs, several times the compute |

Original attention and decoder styles:

| | Encoder | Decoder | Encoder-decoder |
| --- | --- | --- | --- |
| Self-attention | Bidirectional | Masked | Both halves |
| Cross attention | No | No | Yes |
| Use today | Understanding | Generative AI | Original translation model |

Normalisation:

| | LayerNorm | RMSNorm |
| --- | --- | --- |
| Statistics | Mean and variance | Mean of squares only |
| Learnable | $\gamma$ and $\beta$ | $g$ only |
| Output | Mean 0, variance 1 | RMS 1, mean not 0 |
| Used by | GPT-2, BERT | Llama, Mistral, Qwen, DeepSeek, Gemma |

Placement:

| | Post-norm | Pre-norm | Norm inside branch after layer |
| --- | --- | --- | --- |
| Equation | $\text{Norm}(x + F(x))$ | $x + F(\text{Norm}(x))$ | $x + \text{Norm}(F(x))$ |
| Skip path | Crosses a norm | Clean | Clean |
| Example | Original, BERT | Llama 3 8B | OLMo 2 7B |

Activations:

| | ReLU | GELU | SiLU or Swish |
| --- | --- | --- | --- |
| Formula | $\max(0, x)$ | $x\,\Phi(x)$ | $x\,\sigma(x)$ |
| Corner at 0 | Sharp | Smooth | Smooth |
| Cost | Cheapest | Costlier | Cheaper than GELU |
| Used by | Original Transformer | BERT, GPT-2, GPT-3, Gemma | Llama, Qwen, DeepSeek, Mistral, GPT-OSS, Sarvam |

Plain against gated feed-forward:

| | Plain | Gated (SwiGLU or GeGLU) |
| --- | --- | --- |
| Matrices | $W_1$, $W_2$ | $W_1$ (gate), $V$ (value), $W_2$ |
| Paths | One | Two, multiplied element by element |
| Hidden width | $d_{ff}$ | $\tfrac{2}{3} d_{ff}$ for equal parameters |
| Parameters | $2 d\, d_{ff}$ | $3 d\, d_{ff}'$ |

Position encodings:

| | Sinusoidal | Learned absolute | RoPE | NoPE layer |
| --- | --- | --- | --- | --- |
| Where | Added to the embedding | Added to the embedding | Rotates q and k inside attention | None, from the causal mask |
| Depends on | Position | Position | Distance | Order only |
| Learned | No | Yes | No | No |
| Used by | Original Transformer | GPT-2, BERT | Llama, Qwen, Mistral, DeepSeek, Gemma | Llama 4 and SmolLM3 every 4th layer |

Dense against sparse MoE and memory against compute:

| | Dense FFN | Dense MoE | Sparse MoE |
| --- | --- | --- | --- |
| Experts that run | One FFN | All, weighted | Top-k |
| Compute saving | None | None | Yes |
| Used by LLMs | Older models | No | Yes |

| | Driven by |
| --- | --- |
| Memory | Total parameters (all experts resident) |
| Compute per token | Active parameters |
| KV cache | Attention, unchanged by MoE |
| Speed gain | Grows with batch size |

## Traps and common mistakes

- Thinking QLoRA trains a 4-bit model: only the frozen copy is 4-bit; A and B are BF16 and the forward pass runs on dequantised weights.
- Expecting QLoRA to be faster: it saves memory, adds a dequantise step; use it when the 16-bit model does not fit.
- Mixing fine-tuning memory savings with edge deployment: QLoRA is for fine-tuning; a quantised model on a phone is inference with its own trade-off.
- Counting 4 bits per weight: with an FP32 scale per 64 weights it is $4.5$ bits, about $4.127$ with double quantisation.
- Treating merging as an ensemble or merging unrelated checkpoints: a merge is one set of weights with a possible loss on each task; matching shapes only means the code runs.
- Memorising shapes instead of deriving them from the matrix-product rule.
- Adding heads instead of concatenating them: adding gives $n \times d_v$, concatenation $n \times h d_v$, then $W_O$.
- Saying only the encoder uses self-attention: encoder and decoder both do (bidirectional and masked); only an encoder-decoder adds cross attention.
- Masking after the softmax: rows no longer sum to 1; use negative infinity before it.
- Calling $W_O$ a plain reshape: it is learnable and mixes heads.
- Calling LayerNorm regularisation, or taking the mean over the sentence or batch instead of over one token's features.
- Saying attention already learns so the FFN is optional: the non-linear pattern learning and most weights are in the FFN.
- Putting softmax at the end of the FFN: the last operation is linear; softmax is in the language-modelling head.
- Taking $d_{ff} = 4d$ as a law: it is the original design.
- Treating RMSNorm as a renamed LayerNorm: no mean subtraction, no $\beta$, mean 0.77 in the example.
- Calling any norm inside the residual "pre-norm": location matters (OLMo 2 is after the layer, on the branch).
- Thinking pre-norm means you normalise model inputs: it is a layer design; and forgetting the final norm before the language-modelling head.
- Expecting RMSNorm to be a large overall speed-up: 7 to 64 percent applies to the norm step only.
- Reading $V$ in the gated layer as the attention value: it is another weight matrix (the up projection).
- Saying a gated layer has 50 percent more parameters: the width is cut to two-thirds.
- Calling a plain-layer SiLU a gate: a gate is defined by what it controls.
- Believing smooth activations remove dying units: GELU slope at $-6$ is zero to five decimals.
- Treating the king and queen head split as how real heads work: heads read learned mixtures.
- Thinking RoPE adds a vector to the embedding, or rotating the value: rotate only $q$ and $k$, inside attention.
- Believing expert names (numbers, verbs): routing follows token and syntax patterns.
- Reading 671B as the cost per token: memory follows total, compute follows the 37B active; MoE does not shrink the KV cache.

## Likely questions

<details>
<summary><strong>Q1 (Easy).</strong> How much memory do the weights of a 7B model need in BF16 and in 4 bits?</summary>

Parameters times bits divided by 8: $14$ GB in BF16 and $3.5$ GB in 4 bits, plus about $0.127$ bits per weight for the scale constants with double quantisation.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> In QLoRA, which parts are 4-bit and frozen, and which are trained?</summary>

The base weights are 4-bit NF4 and frozen. The LoRA matrices A and B are BF16 (FP16 without BF16 support) and are the only trained parts. Each forward pass dequantises the 4-bit weights to 16 bits, multiplies, and discards them.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> Why is dequantisation not just chopping bits?</summary>

Dropping leading or trailing bits of a binary number gives a meaningless value. Going to 4 bits needs an algorithm with a scale and levels, and going back needs the reverse algorithm.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> What do NF4, double quantisation and paged optimisers each fix?</summary>

NF4 places the 16 levels where normally distributed weights cluster (the printed run cut the mean squared error about 17 percent against an even grid). Double quantisation quantises the per-block constants, from $0.5$ to $0.127$ bits per weight, about $3$ GB on 65B. Paged optimisers move optimiser state to CPU RAM on a memory spike so training slows instead of crashing.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Merge weights 0.12 and 0.06 at alpha 0.5, and at alpha 0.75 for the first model.</summary>

Merged $= \alpha \cdot \text{first} + (1 - \alpha) \cdot \text{second}$. At $0.5$: $0.09$. At $0.75$: $0.09 + 0.015 = 0.105$.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> What did the merge experiment show, and when does merging work?</summary>

Specialists scored $0.003$ on their own task and above $10$ on the other. The 50-50 merge scored $2.615$ and $2.785$, a compromise. Merging suits models with identical shapes, best from one shared base checkpoint; linear averaging needs equal shapes.

</details>

<details>
<summary><strong>Q7 (Medium).</strong> Is QLoRA training, and how does it differ from continued pre-training?</summary>

Yes. It has a forward and a backward pass from a pre-trained checkpoint on a supervised labelled data set. Continued pre-training uses self-supervised domain data.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Why does merging cost nothing at inference but an ensemble does, and why is a paged optimiser still needed with a 4-bit base?</summary>

A merge is one set of weights with the shape of each source, so one forward pass. An ensemble runs every member. The optimiser state belongs to the trainable weights and sits beside activations, so a long sequence can still spike memory; paging avoids the crash.

</details>

<details>
<summary><strong>Q9 (Easy).</strong> What do query, key and value stand for, and what is the shape of $Q K^\top$ for 4 tokens and $d_k = 64$?</summary>

Query: what the current token looks for. Key: what each past token contains. Value: what it contributes. $Q$ is $4 \times 64$ and $K^\top$ is $64 \times 4$, so the scores are $4 \times 4$.

</details>

<details>
<summary><strong>Q10 (Medium).</strong> With $d = 4096$ and $h = 32$, give $d_k$ and the shapes of $W_Q^i$ and $W_O$.</summary>

$d_k = 128$, $W_Q^i$ is $4096 \times 128$, and the joined heads have width $4096$, so $W_O$ is $4096 \times 4096$.

</details>

<details>
<summary><strong>Q11 (Medium).</strong> Why is the mask negative infinity, and what is row 1 of a 4-token attention matrix?</summary>

$e^{-\infty} = 0$, so masked tokens get exactly zero weight and the row still sums to 1. Row 1 sees only token 1: $(1, 0, 0, 0)$.

</details>

<details>
<summary><strong>Q12 (Stretch).</strong> Why is $W_O$ learnable, and how many weights do the four attention matrices hold?</summary>

Dropping dimensions discards values and keeps no interaction between heads; a learnable matrix mixes all heads into every output dimension and restores $d$ for the residual add. With $h\, d_k = d$ the total is $4d^2$: $1{,}048{,}576$ at $d = 512$.

</details>

<details>
<summary><strong>Q13 (Easy).</strong> Normalise $(2, 4, 6, 8)$ with LayerNorm ($\gamma = 1$, $\beta = 0$).</summary>

Mean $5$, variance $5$, $\sigma = 2.236$, so $(-1.342, -0.447, 0.447, 1.342)$ with mean $0$ and variance $1$.

</details>

<details>
<summary><strong>Q14 (Medium).</strong> Give the shapes of $W_1$ and $W_2$ for $d = 512$, $d_{ff} = 2048$, and the attention and FFN weights for $d = 1024$ with $d_{ff} = 4d$.</summary>

$W_1$ is $512 \times 2048$, $W_2$ is $2048 \times 512$ (the output is $d$ so the residual add works). For $d = 1024$: attention $4d^2 = 4{,}194{,}304$, FFN $8d^2 = 8{,}388{,}608$.

</details>

<details>
<summary><strong>Q15 (Stretch).</strong> Does adding 10 to every number change the LayerNorm output?</summary>

No. The mean shifts by 10 and the distances from the mean are unchanged. LayerNorm is also unchanged by multiplying the whole vector by a positive constant (the run with $\times 10$ gave a difference of 0.0).

</details>

<details>
<summary><strong>Q16 (Easy).</strong> Compute RMSNorm of $(6, 8)$ and say what LayerNorm computes that RMSNorm does not.</summary>

RMS $= \sqrt{50} = 7.071$, output $(0.849, 1.131)$, the same as for $(3, 4)$. LayerNorm also subtracts the mean and adds $\beta$.

</details>

<details>
<summary><strong>Q17 (Medium).</strong> Why does the skip connection stay clean in pre-norm and not in post-norm, with one number?</summary>

With $x = 10$ and a sublayer adding $2$: post-norm gives $\text{Norm}(12)$, so the 10 is altered and its gradient crosses a norm every layer. Pre-norm gives $10 + \text{Sublayer}(\text{Norm}(10))$, so the 10 passes through by addition only.

</details>

<details>
<summary><strong>Q18 (Stretch).</strong> Sample question: more than 100 layers, stable training, lower computation. Which normalisation and why?</summary>

RMSNorm with pre-norm. RMSNorm needs one reduction and no $\beta$ at comparable quality. Pre-norm keeps a clean identity skip, trains without warm-up and tolerates higher learning rates. Add a final norm before the language-modelling head, optionally a hybrid placement (OLMo 2, Gemma 3). Llama 3, Qwen, DeepSeek and Mistral do this.

</details>

<details>
<summary><strong>Q19 (Stretch).</strong> In the depth run post-norm gradients grew instead of vanishing. Does that contradict the lecture?</summary>

Not directly. The point is that in post-norm the gradient crosses a norm at every layer, so it depends on depth (11.68, 23.18, 43.39), while pre-norm barely does (10.25, 9.93, 11.65). The word vanishing is not confirmed at random initialisation, and trained models were not tested.

</details>

<details>
<summary><strong>Q20 (Easy).</strong> Which function is $x \cdot \sigma(x)$, and why do many models prefer it to GELU?</summary>

SiLU (Swish). Nearly the same curve as GELU, but the sigmoid is cheaper and faster than the Gaussian CDF.

</details>

<details>
<summary><strong>Q21 (Medium).</strong> Name the three matrices of a gated FFN and the hidden width that keeps parameters equal for $d = 512$, $d_{ff} = 2048$.</summary>

$W_1$ (gate, with the activation), $V$ (linear value path), $W_2$ (output). Equal counts need $d_{ff}' = \tfrac{2}{3} \cdot 2048 \approx 1365$: $3 \cdot 512 \cdot 1365 = 2{,}096{,}640$ against $2{,}097{,}152$. Only $d_{ff}$ can change because $d$ is shared by every layer.

</details>

<details>
<summary><strong>Q22 (Stretch).</strong> Why is SiLU in a plain FFN not a gate but SiLU in SwiGLU is, and is GELU free of dying units?</summary>

A gate is defined by what it controls: in SwiGLU the activated numbers multiply the value path, in the plain layer they go straight to $W_2$. GELU is not free: its slope is $-0.01195$ at $-3$ but zero to five decimals at $-6$, so the problem is reduced, not removed.

</details>

<details>
<summary><strong>Q23 (Medium).</strong> Which vectors does RoPE rotate, and what offset is used for a query at position 3 and a key at position 2?</summary>

Query and key only, after their projections, in every layer and head; never the value. The offset is $n - m = -1$, so the score is $q^\top R(-\theta) k$.

</details>

<details>
<summary><strong>Q24 (Medium).</strong> What is token overflow and what limits it?</summary>

When an expert hits its capacity extra tokens go to the next expert; if that is also full the token goes through no expert and on to the next layer. The auxiliary loss pushes the router to spread tokens.

</details>

<details>
<summary><strong>Q25 (Stretch).</strong> Mixtral has 8 experts, uses 2, 47B total and 13B active. How big is one expert, and why must all 671B of DeepSeek-V3 sit in memory?</summary>

$6E = 34$, so $E = 5.67$B and the shared part is $1.67$B. Routing is per token and per layer, so across a batch nearly every expert is used and none can be fetched in time; memory follows total parameters while compute follows the 37B active.

</details>

<details>
<summary><strong>Q26 (Stretch).</strong> Why do different heads learn different patterns, given the same input?</summary>

Each head has its own learned projections, so it reads a different learned mixture of the vector. The king, queen, apple and orange split by named property is only a picture.

</details>

## Code patterns

The hand quantiser for one block, from chapter 1.

```python
block = np.array([0.10, -0.04, 0.02, -0.20])
scale = np.abs(block).max()
scaled = block / scale
levels = np.linspace(-1, 1, 16)
idx = np.abs(scaled[:, None] - levels).argmin(axis=1)
restored = levels[idx] * scale
```

The QLoRA layer, frozen quantised base and trainable BF16 adapters, from chapter 1.

```python
deq = (levels[W4.long()] * scale).to(torch.bfloat16)
A = torch.nn.Parameter((torch.randn(r, k) * 0.1).to(torch.bfloat16))
B = torch.nn.Parameter(torch.zeros(d, r, dtype=torch.bfloat16))

def forward(x):
    return x @ deq.T + (x @ A.T) @ B.T
```

Linear merge of two state dicts, from chapter 1.

```python
out.load_state_dict({k: alpha * s1[k] + (1 - alpha) * s2[k] for k in s1})
```

Attention for one token, from chapter 2.

```python
dots = K @ q3
scaled = dots / np.sqrt(dk)
exp = np.exp(scaled)
weights = exp / exp.sum()
out = weights @ V
```

The causal mask, from chapter 2.

```python
mask = np.triu(np.ones((n, n), dtype=bool), k=1)
masked = np.where(mask, -np.inf, scores)
```

LayerNorm and RMSNorm, from chapters 3 and 4.

```python
ln = (a - a.mean()) / np.sqrt(a.var() + eps)
out = gamma * ln + beta
rn = a / np.sqrt(np.mean(a ** 2) + eps)
```

Pre-norm and post-norm layer, from chapter 4.

```python
post = torch.nn.functional.layer_norm(h + torch.tanh(h @ W), (d,))
pre = h + torch.tanh(torch.nn.functional.layer_norm(h, (d,)) @ W)
```

Activations and the gated FFN, from chapter 5.

```python
def gelu(x):
    return x * 0.5 * (1 + erf(x / sqrt(2)))

def silu(z):
    return z / (1 + np.exp(-z))

out = (silu(x @ W) * (x @ V)) @ W2
dff_gated = round(dff * 2 / 3)
```

RoPE rotation of one pair, from chapter 6.

```python
def rotate(vec, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([vec[0] * c - vec[1] * s, vec[0] * s + vec[1] * c])

score = rotate(q, m * theta) @ rotate(k, n * theta)
```

Top-k routing and the load count, from chapter 6.

```python
probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
chosen = np.argsort(-probs, axis=1)[:, :top_k]
load = np.bincount(chosen.ravel(), minlength=n_experts)
aux = n_experts * float((load / load.sum() * probs.mean(axis=0)).sum())
```

## Read more

- [QLoRA and model merging](/docs/bits/llm-for-gen-ai/session-4/qlora-and-model-merging): NF4, double quantisation, paged optimisers, the 11-step process, linear merging and SLERP.
- [Attention and multi-head review](/docs/bits/llm-for-gen-ai/session-4/attention-and-multi-head-review): query, key, value, masked and cross attention, every matrix shape, $W_O$.
- [Layer norm and feed-forward](/docs/bits/llm-for-gen-ai/session-4/layer-norm-and-feed-forward): the z-score with $\gamma$ and $\beta$, the FFN, $4d^2$ against $8d^2$, the four places to improve.
- [RMSNorm and norm placement](/docs/bits/llm-for-gen-ai/session-4/rms-norm-and-norm-placement): RMSNorm, skip connections, post-norm against pre-norm, the sample question and the depth experiment.
- [Activations and gated FFN](/docs/bits/llm-for-gen-ai/session-4/activations-and-gated-ffn): GELU, SiLU, SwiGLU, the two-thirds width and why heads learn different patterns.
- Mixture of experts and RoPE moved to session 5: [mixture of experts](/docs/bits/llm-for-gen-ai/session-5/mixture-of-experts) and [RoPE](/docs/bits/llm-for-gen-ai/session-5/rope) in session 5.
- Back to the previous session: [Session 3 cheatsheet](/docs/bits/llm-for-gen-ai/session-3/cheatsheet).
