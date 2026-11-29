---
id: bits-llm-s2-cheatsheet
title: "Session 2 cheatsheet: LM head, pre-training, data, scaling laws and recipes"
sidebar_label: "Cheatsheet"
sidebar_position: 99
slug: /bits/llm-for-gen-ai/session-2/cheatsheet
description: "Full revision sheet for session 2: the LM head and context length, pre-training objectives, the data pipeline, scaling laws, domain adaptation, pre-training recipes and the questions chapter."
tags: [bits, cheatsheet]
---

**In one line.** Pre-training turns raw text into a base model by next-token prediction: the LM head scores the vocabulary, a data pipeline feeds clean packed tokens, scaling laws size the run, recipes stage it, and continued pre-training adapts it to a domain.

## The session on one page

```mermaid
flowchart LR
  H["1 LM head<br/>logits, softmax, context"] --> O["2 Objectives<br/>MLM, span, CLM, loss"]
  O --> D["3 Data pipeline<br/>filter, dedup, PII, pack, anneal"]
  D --> S["4 Scaling laws<br/>N, D, C = 6ND"]
  S --> A["5 Domain adaptation<br/>CPT, replay, re-warm"]
  A --> R["6 Recipes<br/>Llama 3, Qwen3, costs, base model"]
  R --> Q["7 Questions<br/>tokens, context, PII, exam"]
```

## Chapter 1: LM head, positional recap and context length

**Point.** The last hidden vector times the transposed embedding table gives one score per vocabulary token; softmax makes probabilities; all of it runs inside a fixed context length.

- In 30 seconds: final card compared with every drawer of the catalogue; closest match scores highest; softmax gives percentages; best is next word; tokens that fit at once are the context length.
- Words: hidden state ($1 \times d$), LM head (unembedding plus softmax), unembedding matrix ($d \times V$), logits, softmax, greedy decoding, weight tying, teacher forcing, context length.
- The idea: a $d$-vector is far too small for tens of thousands of tokens, so project it with a $d \times V$ matrix (the embedding table on its side); a row pointing the same way as $h$ scores high.
- Worked example (toy $6 \times 3$ table, $h = [1.0, 0.5, 0.0]$):
  - shapes $1 \times 3$ times $3 \times 6$ gives $1 \times 6$;
  - dog $1.0 \times 0.92 + 0.5 \times 1.58 + 0 \times 1.30 = 1.71$; brown $0.34 - 0.09 = 0.25$;
  - logits brown 0.25, dog 1.71, fox 1.18, jumps 0.085, lazy -0.995, over -3.23;
  - exp values 1.284, 5.529, 3.254, 1.089, 0.370, 0.040, sum 11.565;
  - dog $5.529 / 11.565 = 0.478$, over 0.003; probabilities 0.111, 0.478, 0.281, 0.094, 0.032, 0.003;
  - greedy picks dog.
- Recap, language modelling: probabilistic LM is old (n-grams, neural LMs, RNNs); now the transformer; the task is the probability of the next token.
- Recap, tokenization: most popular is byte-pair encoding and byte-level BPE; the vocabulary is built when the tokenizer is trained; every model ships its own tokenizer (build vocab, tokenize corpus, train, publish as open weights or API).
- Recap, embeddings: each dimension stands for a characteristic (illustrative; real dimensions are learned and unknown); same word at different positions has the same token embedding, so a positional embedding is added ("fox jumps over fox": same token embedding, different position embedding).
- The embedding matrix is a learnable parameter, like CNN filters becoming learnable.
- Positional embeddings recapped: original transformer sinusoidal; GPT-2 era learned positions; today RoPE (covered in module 3).
- LM head:
  - input is the last position of the last layer of $L$ layers; head on top makes it a language model;
  - output is a distribution over the vocabulary; greedy decoding takes the highest (decoding algorithms in modules 4 and 5);
  - unembedding makes scores; decoding chooses a token; they are not the same.
- Softmax and logits: output $1 \times \lvert V \rvert$; softmax keeps dimensions, so the input (logits) is $1 \times \lvert V \rvert$.
- $1 \times d$ to $1 \times V$: hidden layers keep size $1 \times d$ ($d$ = model or embedding dimension; Llama 4096, GPT-2 768); need a $d \times V$ projection.
  - $u = h E^T$, $y = \mathrm{softmax}(u)$. In words: one dot product per vocabulary row, then probabilities summing to 1.
- Weight tying: reuse the embedding table, transposed, as the output matrix; a token keeps one learned representation at input and output; fewer parameters.
  - Toy head: 18 parameters tied, 36 untied.
  - Warning: tied means one matrix, count once; whether a model ties is in its config (`tie_word_embeddings`); the chapter did not open any config.
- Training versus inference:
  - inference uses only the last position; training applies the head at every position in parallel ($n \times \lvert V \rvert$);
  - Llama 3 8B: $d = 4096$, vocabulary 128,256, table 525,336,576 parameters, about 525 million.
  - Unembedding needs no position encoding (hidden state already holds it). Last token only, because it predicts what comes next.
- Unrolled: training predicts "modelling", then "head", then ":" from growing prefixes; inference feeds each predicted token back; training uses teacher forcing (feedback connection not needed); decoder-only, every position predicts its next token, in parallel in training.
- Context length: maximum tokens processed together; example "tell me something about LLMs." is 6 tokens; generation appends tokens; GPT-2 a few hundred to a thousand tokens (read the model card).
- Course slides:
  - softmax $y$ uses: probability of a text by the chain rule; generation (greedy takes highest, sampling draws from $y$);
  - head has $d \times \lvert V \rvert$ parameters; 256,000 vocabulary at the same $d$ gives 1,048,576,000; untied Llama 3 8B sizes $2 \times 525{,}336{,}576 = 1{,}050{,}673{,}152$;
  - context budget: $8{,}192 - 7{,}000 = 1{,}192$ tokens left for the answer; versions of a family differ.
  - Added note: a learned position table with 8 rows has no row for position 8, one reason for a maximum context.
- Code results: tie True 18, False 36; training logits `(1, 4, 6)`; inference last row `(1, 6)`.
  - Tiny transformer, context 8, 200 steps: untrained repeats "the" (tied residual makes the input row score highest; loss 13.644 against $\ln 9 = 2.197$); trained loss 0.029; 2,496 parameters.
  - Surprise: from "the" it continues "lazy dog" (one-token context is ambiguous, greedy commits); from "fox" it recites correctly; a 9th token raises `IndexError`.
- Lab: temperature 0.5 gives dog 0.693, over 0.000; temperature 2.0 gives dog 0.329, over 0.028 (ranking unchanged); $h = [-1, 0, 0]$ makes over 0.738.

## Chapter 2: Landscape and pre-training objectives

**Point.** The text supplies its own labels; three Transformer shapes use three objectives; loss and perplexity measure progress.

- In 30 seconds: child learns by hearing; fill-in-the-blank workbook that writes itself.
- Words: pre-training, post-training, self-supervised, training token, MLM, CLM, teacher forcing, cross-entropy, perplexity, encoder-only / decoder-only / encoder-decoder.
- Idea: cover the next word, guess, uncover; to guess well the model learns grammar, facts, meaning; every position is a free exercise.
- Worked loss: probabilities 0.5, 0.25, 0.125 give 0.6931, 1.3863, 2.0794; mean 1.3863; perplexity 4.0 (geometric mean of 2, 4, 8).
- Worked masks ("the cat sat down", "le chat assis"): encoder 16 of 16; causal $1 + 2 + 3 + 4 = 10$ of 16; cross 12 of 12; causal softmax for "cat" 0.330 and 0.670, hidden pair exactly 0.
- Context length and map of models:
  - BERT 512, GPT-2 1,024 (correction; from original papers, not reopened);
  - phases: early foundation models, GPT-2 era, GPT-3 era, open models; list from October 2026; track via Hugging Face model cards.
- Questions at end of module 1:
  - context length is not configurable, input plus output fit in it;
  - LM head output $1 \times V$ for one token, $N \times V$ for N tokens (training parallel);
  - capabilities are fixed in training by the publisher, nothing decided at run time;
  - teacher forcing is taught in neural-network courses; LM head is just a named piece;
  - find max context on the model card.
- Building an LLM end to end: data preparation and sampling; attention; choice of attention; architecture (tokenizer, Transformer, LM head); pre-training (hidden size, layers, heads, attention type, tokenizer); training loop and evaluation; loading and saving weights.
  - Why "pre"-training: pre-training learns general language by next-token prediction (not yet useful); post-training fine-tunes into classifier, assistant, chatbot.
- Self-supervised: input "model", label "learns"; then "model learns", label "language"; labels are implicit in text; fine-tuning later needs generated labels; same model trained further (like transfer learning), no layers added.
  - Count training tokens, not rows or bytes; CSV counts rows, images count images.
- Objectives:
  - encoder-only (BERT): MLM, fill in blanks, about 15% hidden, blanks anywhere;
  - encoder-decoder (T5): span corruption (denoising), consecutive tokens blanked;
  - decoder-only: CLM, next-token prediction ("second law of robotics :" then append "a"); blank only at the end.
- Training versus inference: inference feeds back the model's output; training feeds true tokens (teacher forcing), so all positions compute in parallel; loss is cross-entropy per token, then averaged; final layer is still softmax.
  - Added note: parallel training works only because of the causal mask.
- Loss and perplexity: $L = -\frac{1}{T} \sum_{t} \log P(w_{t+1} \mid w_1, \dots, w_t)$, $\text{Perplexity} = \exp(L)$. In words: average surprise, then undo the log. Lower is better.
- Modern pipeline: pre-processing (filtering, synthetic data, mixing), pre-training in stages (long-context, continued, high-quality, distillation), post-training (SFT, RLHF, DPO; the last two after the mid-semester).
  - Traditional (text only, one stage) versus modern (books, web, maths, code, multimodal, synthetic; staged: general, then reasoning, then long context); core objective same.
- Landscape detail:
  - early (late 2010s): ELMo (LSTMs), BERT, T5 (11B, text-to-text); "pre-train once, fine-tune per task";
  - scaling and closed: GPT-2 (1.5B, zero-shot, staged release), Kaplan law, GPT-3 (175B, in-context learning, closed), PaLM (540B, undertrained), Chinchilla (70B, compute-optimal);
  - open: EleutherAI (The Pile, GPT-J), Meta OPT (175B), BLOOM, Llama, Qwen, DeepSeek, OLMo 2.
- Openness: closed (API only), open-weight (weights, architecture paper, no data), open-source (weights and data, rationale and failures missing).
- Recent models (October 2026, not independently verified): GPT-6, Gemini 4, Gemma 4, Claude Opus 5.5, Qwen3.x, DeepSeek V4.1, Mistral Large 4 (sparse MoE, public preview), Grok 4.7. MoE: only a few experts per token. Read the model card before relying on any.
- Three objectives side by side: BERT MLM (about 15%, both sides); T5 span corruption (sentinels `<X>`, `<Y>`); GPT, Llama, Qwen3, DeepSeek-V3 CLM. Modern LLMs use CLM because it trains generation directly.
- Encoder-only: bidirectional self-attention; strong at classification, NER, sentiment; weak at generation; "I went to the bank to fish" needs the right side.
- Decoder-only: causal masking, autoregression; strong at generation, dialogue, code; weak at bidirectional; a 9-token sentence gives 8 targets in one pass.
- Encoder-decoder: encoder once, decoder per token with cross-attention; strong at translation, summarising; weak: two stacks, latency. Span corruption versus MLM: one sentinel for a whole run, input shorter, several tokens per gap.
- Training tokens are not unique: vocabulary 9, tokens 14.
- Code results:
  - word pairs: 14 words give 13 pairs; Y is X shifted by one;
  - MLM hid 2 of 9 ("the", "lazy"); CLM 8 targets from 9; span corruption input 9 to 8 tokens, target 6;
  - masks counts 16, 10, 12; causal weights row 1 is 0.33, 0.67; future weight 0.0; matches `scaled_dot_product_attention`; without mask row 0 becomes `[100, -100]`;
  - `F.cross_entropy` 1.3863 (0.6021 would mean log base 10);
  - teacher forcing: uniform loss 2.0794 (perplexity 8), step 0 2.1089, step 100 0.0019 (1.002), masked pass equals 13 prefix runs (difference $0.0 \times 10^{0}$), hardest position "learns" (floor $\ln 2 = 0.693$);
  - inference five steps: "the model learns language from text .";
  - no mask: random-token floor 2.079; causal 2.083 both ways; no mask 0.146 in training, 4.409 with future hidden.
- Lab: causal "cat" row 0.330, 0.670; "down" 0.313, 0.154, 0.220, 0.313; bidirectional "cat" 0.174, 0.352, 0.352, 0.122; `triu` bug still counts 10 of 16 but "the" sees all and "down" sees only itself.

## Chapter 3: Pre-training data pipeline and annealing

**Point.** Raw corpus to clean, de-duplicated, packed tokens, then a mixture and curriculum ending in annealing.

- In 30 seconds: sort, remove copies, black out private details; last pages read slowly with small steps.
- Words: corpus, filtering, de-duplication, MinHash, packing, mixture, curriculum, annealing, upsampling.
- Worked packing (window 1,000; docs 100, 250, 750): one per row 3 rows, padding $900 + 750 + 250 = 1{,}900$ (63%); packed stream $101 + 251 + 751 = 1{,}103$, two rows, 897 padding.
- Worked annealing: $\text{lr}(s) = 0.3 \times (1 - s/4)$ gives 0.3, 0.225, 0.15, 0.075, 0; with gradient 2 the updates are 0.6, 0.45, 0.3, 0.15, 0.
- Corpora: BookCorpus, Project Gutenberg (older); FineWeb 15T, RedPajama-V2 30T, Dolma 3T (OLMo), The Stack v2 (code); sizes from slides, not rechecked.
- Raw corpus: web crawl, books, code, papers; check licences and privacy; use open data.
- Stage 1 filtering: wrong language, low quality, spam; heuristic filters (language ID, length, block lists) or a quality classifier.
- Stage 2 de-duplication: same story on many sites; reasons: memorisation, wasted compute, test-set contamination.
- Stage 3 personal information: emails, names, phone numbers, IDs; "Alice" becomes "[Somebody]", "abc@x.com" becomes "[EMAIL]"; use a heuristic or classic classifier; an LLM judge is expensive (Llama used one for quality at huge scale); ask whether you need a model.
- Stage 4 tokenise and pack: end-of-document token between documents; GPT-2 window 1,024; Llama 3 405B 4,096, doubled to 8,192 after 252M tokens, 128K later (correction: not GPT-2 512).
- Padding still exists, only at the end. Sequence length equals context window.
- De-duplication depth (sentence or paragraph level) is for assignment 1 (pre-process a raw PDF).
- Mixture and curriculum: mixture is the share of each source; curriculum is how it changes by stage; easy general first, specialised high-quality last; no rule of thumb, set by objective, data and capability (more coding data for coding); decided before training, prompts play no part.
- Annealing (Llama 3, three stages: initial, long-context, annealing):
  - learning rate falls linearly to 0 on the final stretch, very high-quality data upsampled (maths, code, synthetic), checkpoints averaged, exact mix not published;
  - 8B: +24.0% GSM8K, +6.4% MATH; 405B negligible; benchmark training sets excluded.
- Annealing's purpose: small high-quality set, so avoid memorising and forgetting; smaller rate avoids destroying earlier knowledge; schedules revisited in chapter 5.
- Model size comes first (scaling laws, chapter 4).
- More: long context is a curriculum (405B six stages, 8K to 128K, about 800B tokens); packing cost (document 3 attends to 1 and 2 unless attention reset; last 102 tokens lose first 648); garbage in, garbage out (data-centric AI).
- Llama 3 web data (note): remove personal or unsafe domains; de-duplicate URL level (newest), document level (global MinHash), line level (more than 6 times per 30M-document bucket); heuristic and model filters; mix 50% general, 25% maths and reasoning, 17% code, 8% multilingual.
- Code results:
  - plain 63.3% waste; packed 44.9% (897); EOS at 100 and 351; 2,000 docs plain 56.9% against packed 0.0% (289 of 865,000);
  - MinHash: news_a/news_b exact 0.889, estimate 0.930, flagged at 0.5; paraphrase news_c 0.030 (0.062); recipe 0.000; benchmark 8-gram overlap 5 with each copy, 0 with others;
  - anneal toy: floors 2.009 and 1.893; after stage 1 general 2.088, special 4.644; constant lr general 2.506, special 3.115; linear to 0 general 2.477, special 3.034; special train below floor (memorised); one seed, illustration only.
- Lab: window 2,048, docs 300, 700, 1,000, 1,500: padding 4,692 (57.3%) down to 592 (14.5%); window 512 with default docs: unpacked 674 padding but 238 tokens cut; packed 433 padding (28.2%).

## Chapter 4: Scaling laws

**Point.** Fit loss on cheap small models, then choose N and D for one expensive run.

- In 30 seconds: bridge budget; wider bridge or foundations; small test models; curve is an estimate.
- Words: $N$, $D$ (total not unique), $C$, FLOP, scaling law, power law (straight on log-log), $\alpha$ (0.05 to 0.1), tokens per parameter, compute-optimal, overtraining.
- Idea: Kaplan 2020 grow model much faster; Chinchilla 2022 grow equally, about 20 tokens per parameter; labs now overtrain small models.
- Worked: Chinchilla $C = 5.88 \times 10^{23}$; $C = 1.2 \times 10^{21}$ with $D = 20N$ gives $120 N^2$, $N = 3.16 \times 10^{9}$, $D = 63.2 \times 10^{9}$; ten times compute gives $3.16 \times$ each; Kaplan $10 \times N$ gives loss $\times 0.839$ (about 16% lower).
- Problem: bigger models and more data both buy capability but cost money; $C = 6ND$, 2 forward plus 4 backward; first scaling law Kaplan 2020, GPT-3 built on it. Dense versus MoE: use active parameters (DeepSeek-V3 37B of 671B).
- Solution: predict loss for different N, D, C by small experiments; test cheap, lock the recipe; predictions are estimates, not guarantees.
- Kaplan: $L(N) = (N_c/N)^{\alpha_N}$ and same for $D$, $C$; $\alpha_N = 0.076$, $N_c = 8.8 \times 10^{13}$, $\alpha_D = 0.095$, $\alpha_C = 0.050$; $L(N)$ at 100M, 1B, 10B, 100B is 2.830, 2.376, 1.994, 1.674 (factor 0.839).
- Counting parameters: $12 \times \text{layers} \times d^2$ (attention $4d^2$, feed-forward $8d^2$); GPT-3 96 layers, $d = 12{,}288$: 173,946,175,488 (173.9B, not 175B; embeddings, biases, norms left out; Kaplan counts non-embedding).
- GPT-3 under Kaplan: 175B on 300B tokens, 1.7 per parameter (consequence of choices, not a constant in the law). Model size matters most; depth versus width barely matters; parameters fixed first, then tokens.
- Chinchilla: Kaplan advice for $10 \times$ compute about $5 \times$ model, $2 \times$ data (exponents $N \propto C^{0.73}$, $D \propto C^{0.27}$ give 5.37 and 1.86; paper quotes 5.5 and 1.8); Kaplan path tokens per parameter 20, 6.93, 2.40, 0.83.
  - Chinchilla: both about $3.2 \times$ ($10^{0.5} = 3.1623$); exponents 0.46 to 0.54; "for every doubling of model size, double the tokens"; 20 is the ratio at its own size ($1.4\text{T} / 70\text{B}$).
  - Compute-optimal means cheapest route to a loss, not lowest loss.
  - Chinchilla 70B beat Gopher 280B (same compute roughly: $5.04 \times 10^{23}$ vs $5.88 \times 10^{23}$ by 6ND, ratio 1.17; paper Gopher $5.76 \times 10^{23}$), GPT-3, MT-NLG.
- What changed: 8B at 20 per parameter is 160B tokens; Llama 3 8B 15T, about 1,900 (1,875); test-time compute scaling (o1 2024, DeepSeek-R1 2025; thinking tokens); RL training compute.
- Same idea each time: small experiments, extrapolate, design.
- GPT-3-like dense 175B models are rarely used (bulky).
- Three ways to build a domain LLM: regular pre-training on D1, continued pre-training, retraining on D1 + D2 (less popular); detail in chapter 5.
- More: axes table; Meta used scaling laws to pick data mixtures. Overtraining: serving costs `2N` FLOPs per token; fitted formula says 8B needs 36.56T tokens to match 32B optimal; break-even after about 24T served tokens.
- Code results:
  - compute table: GPT-3 $3.15 \times 10^{23}$, Gopher $5.04 \times 10^{23}$, MT-NLG $8.59 \times 10^{23}$ (0.5 per parameter), Chinchilla $5.88 \times 10^{23}$, Llama 3 8B $7.20 \times 10^{23}$ (more than Chinchilla);
  - allocator: $1.2 \times 10^{21}$ gives 3.2B and 0.06T; GPT-3 ratio 240.1B on 0.41T; Llama 3 8B ratio 7.2B on 13.56T; Gopher budget $r = 20$ gives 69.3B and 1.39T (paper 67B and 1.5T);
  - power-law fit on json source (14,020 characters, vocabulary 83): $d = 8$ to $96$, losses 2.747, 2.420, 2.167, 1.839, 1.876; fit on 5 $L = 5.49 N^{-0.090}$ (R squared 0.962); fit on first 4 $L = 6.27 N^{-0.105}$ (0.995) predicts 1.707 for $d = 96$, measured 1.876 (data-limited; 2.65 positions per parameter, about 49 views per character; not tested whether undertrained or overfitting);
  - fitted formula $L = 1.69 + \dfrac{406.4}{N^{0.34}} + \dfrac{410.7}{D^{0.28}}$: Gopher 1.9933, Chinchilla 1.9366, best at 32B on 3.02T (93 per parameter) loss 1.9300; 16B needs 7.47T ($7.17 \times 10^{23}$ FLOPs); 8B needs 36.56T ($1.76 \times 10^{24}$); extra $1.17 \times 10^{24}$, saves $4.9 \times 10^{10}$ per served token.
  - Warning: one fitted formula, ignores memory and hardware, extrapolation far outside fitted range.
- Lab: 10x Kaplan 375.9B on 2.61T (6.93); 1000x 10,841.7B on 9.04T (0.83); Chinchilla 10x 221.4B on 4.43T.

## Chapter 5: Domain adaptation and continued pre-training

**Point.** Keep pre-training on domain text mixed with general text and re-warm the learning rate, or the model forgets.

- In 30 seconds: bank needs finance reader; cardiology-only doctor forgets general medicine.
- Words: domain, D1 and D2, CPT, domain pre-training from scratch, catastrophic forgetting, replay, warm-up (0 to $3 \times 10^{-4}$ over 100 steps), cosine decay, re-warm, LoRA / PEFT.
- Idea: D2 loss does not ask for D1 skill, so weights drift; brakes: replay, schedule, LoRA.
- Worked mix (FinLLaMA 52B finance, 18B general): total 70B; ratio 2.89; general share 25.7%; exact 3:1 would be 17.5B general; batch of 128 at 25% is 32 general, 96 finance.
- Worked schedule (peak $3 \times 10^{-4}$, 100 warm-up, 1,000 steps): step 49 is $1.5 \times 10^{-4}$; step 550 progress 0.5 gives $1.5 \times 10^{-4}$; last step nearly 0.
- Combine D1 and D2 and retrain from scratch (second way).
- BloombergGPT (2023): from scratch, 50B (50.6B), Chinchilla scaling for size, 363B finance and 345B general (51.27% and 48.73%, 709B total; saw 569B, about 80% of one epoch, 139,200 steps). FinLLaMA (2024): Llama 3 8B base, 52B finance, 18B general (FineWeb), about 3:1 chosen with DoReMi.
  - Correction: BloombergGPT is domain pre-training from scratch, strictly not CPT.
- Why general tokens: otherwise it memorises finance (overfitting) and forgets "who is the Prime Minister of India"; also in fine-tuning. "Token size" is total tokens, not unique.
- Weights: updates overwrite older weights; whole distribution may change.
- Mitigation: data mixing (FinLLaMA 25%), learning-rate schedule, LoRA / PEFT (next class).
- LR recap: warm up, decay, end near zero; for CPT re-warm and re-decay.
- CPT questions: vocabulary can be extended; trainable weights change (embedding matrix too); no layer is added; hallucination is a test-time matter but CPT can help a domain model; fine-tuning types come later; CPT does not freeze weights.
- More: three ways (regular, CPT low cost and common, from scratch very expensive and rare). Brakes table: LoRA forgets less learns less; schedule: higher peak learns faster, forgets more; replay most effective, about 5% often enough.
- LR recipe: warm-up avoids unstable first updates with fresh optimiser state; cosine decay; re-warm because end rate is 0.0003% of peak.
- Code results:
  - BloombergGPT 708B, 1.05 : 1, 14.2 tokens per parameter (569B over 50.6B is 11.2); FinLLaMA 70B, 2.89 : 1, 74.3% / 25.7%, 0.47% of a 15T run; Chinchilla for 50B would be 1,000B;
  - forgetting experiment: floors A 1.115, B 1.210, uniform 3.466 (see table below); flat high LR gives loss A 6.296, worse than uniform: confidently wrong;
  - 5% replay is 6 of 128 sequences; 25% is 32; low peak $3 \times 10^{-4}$ learned B worse (1.549) and did not protect A (1.419); plausible reason untested;
  - schedule: step 0 $3.00 \times 10^{-6}$, 49 $1.50 \times 10^{-4}$, 999 $9.14 \times 10^{-10}$, 1000 $6.00 \times 10^{-6}$, 1049 $3.00 \times 10^{-4}$, 1499 $3.66 \times 10^{-9}$; without re-warm 165,000 times lower than mean CPT rate $1.51 \times 10^{-4}$.
  - Warning: toy two-layer model; A and B share tokens 12 to 19 with opposite habits; LoRA not tested.
- Labs: 2% replay gives loss A 1.622; replay 0% low peak 2.649; flat with 5% replay A 1.361, B 1.288; CPT peak $10^{-4}$ mean $5.02 \times 10^{-5}$.

## Chapter 6: Pre-training recipes, costs and the base model

**Point.** All use next-token prediction; data, stages and efficiency differ; the output is a base model.

- In 30 seconds: four cooks, same oven; earlier models clean data for the big run.
- Words: recipe, synthetic data, model-as-judge filtering, annealing (Llama 3 final 40M tokens), distillation, active parameters, GPU-hours (2,048 for 57 days about 2.8M), emergent ability, base model, instruct model.
- Idea: pre-training is a production line; cost is active parameters times tokens.
- Worked compute: Llama 3.1 405B $6 \times 405 \times 10^{9} \times 15.6 \times 10^{12} = 3.79 \times 10^{25}$; DeepSeek-V3 $6 \times 37 \times 10^{9} \times 14.8 \times 10^{12} = 3.29 \times 10^{24}$; ratio 11.5; all 671B active gives $5.96 \times 10^{25}$ (18.1x).
- Worked mirage: 10-token answer, $p = 0.5$ gives 0.001, 0.9 gives 0.349, 0.98 gives 0.817.
- CPT does not freeze weights (fine-tuning differs).
- Recipe table (Llama 3.1 / Qwen3 / Gemma 2 / DeepSeek-V3):

| Step | Llama 3.1 | Qwen3 | Gemma 2 | DeepSeek-V3 |
| --- | --- | --- | --- | --- |
| Filtering | yes | yes | yes | yes |
| Synthetic data | yes | yes | no | post-training |
| Data mixing | yes | yes | yes | yes |
| Long-context stage | yes | yes | no | yes |
| High-quality final stage | yes | yes | no | dash (unknown) |
| Distillation | no | post-training | yes | post-training |
| Efficiency (MoE, MTP, FP8) | dash | dash | dash | yes |

  - A dash means the paper does not say, so unknown. Checklist adapted from S. Raschka. OLMo 2 publishes data, code and checkpoints.
  - Gemma 2 correction: teacher not named for released models (ablations 7B teacher); only 2B and 9B distilled, 27B not; tokens 13T, 8T, 2T.
- Llama 3 405B case: S1 15.6T tokens, 8K context, batch 4M to 8M to 16M (paper: 4M doubled to 16M after 2.87T tokens, sequences 4,096); S2 long context 128K using about 800B tokens in six stages; S3 anneal, LR linearly to 0 over final 40M tokens, maths and code up; annealing helped 8B, none on 405B.
- Model-as-judge: web data cleaned, de-duplicated, safety-filtered (heuristics); Llama 2 labels a sample high or low quality; train fastText (fast bag-of-words) and DistilRoBERTa classifiers; score whole corpus; minimal human involvement.
- Other companies may do the same, unknown unless disclosed; data-centric AI, garbage in garbage out.
- Qwen3: S1 general 30T tokens, 4K, 119 languages; S2 reasoning about 5T (STEM, code, synthetic); S3 long context 4K to 32K (hundreds of billions); total 36T (sum of stages); Qwen2.5 18T (up from 7T), 29 languages; Qwen2.5-VL reads PDFs, Qwen2.5 refines; Qwen2.5-Math and Coder write synthetic data; 30T+ tokens annotated for educational value, field, domain, safety; label-based mixing.
- More: DeepSeek-V3 671B MoE, 37B active, 14.8T tokens, multi-token prediction, FP8, about 2.8M H800-hours (FP8 and 2,048 GPUs and 57 days not confirmed in abstract).
- Llama choices: small batches early stable, large later efficient; annealing last data shapes weights; judge on a sample because too costly on trillions.
- Qwen3 long-context mix: 75% docs 16K to 32K, 25% 4K to 16K (not rechecked). Earlier models build the next generation's data.
- Costs table: Llama 3.1 405B dense, 15.6T, $3.8 \times 10^{25}$, up to 16K H100, about 30.8M H100-hours, BF16; DeepSeek-V3 671B MoE (37B active), 14.8T, $3.3 \times 10^{24}$, 2,048 H800, 2.8M, FP8 mixed. Why V3 efficient: 37B of 671B active, FP8.
- Parallelism: data (batches), tensor (matrix multiply), pipeline (layers), context (long sequence), expert (MoE experts); Llama 3 used tensor, context, pipeline, data on 16K GPUs; V3 pipeline, expert, data, no tensor.
- Emergent abilities (Wei 2022): absent in small, present in large, unpredictable; sharpness and unpredictability (Schaeffer 2023); counter: metrics and statistics; with 100 questions a 0.2% skill measures 0.
- Evolving capabilities: in-context learning (GPT-3, 2020, no weight updates); instruction following (instruction tuning); step-by-step reasoning (chain of thought; early gains near 60B to 100B, not universal; Qwen3-4B and 8B show training can substitute).
- Base model: continues text, not reliable at instructions, conversation or stopping; Hugging Face naming: Llama 3.1 `Meta-Llama-3.1-8B` is base, Qwen3 `Qwen3-8B-Base` is base and plain `Qwen3-8B` is post-trained (warning: read the model card).
- Code results:
  - judge pipeline: 300 labelled, accuracy 1.000; pool 20,000 kept 10,401 (52.0%); agreement 0.977; good 100.0%, spam 0.0%, code 76.4% (unseen domain); judge calls 1.5%;
  - costs: 342 and 326 TFLOP/s per GPU; 57 days; 78 days for Llama if all 16,384 ran; tokens per parameter 38.5, 400 (active), 22.1 (total);
  - mirage across nine sizes: per-token 0.500 to 0.980 (steps at least 0.057); exact 0.0010 to 0.8171; first step 0.0019, last 0.3955; measured on 100 clears 10% at $3 \times 10^{10}$.
  - Warning: synthetic word lists; fastText and DistilRoBERTa not run.
- Lab: answer length 1 curves coincide (0.0573, 0.0627); length 20 first step 0.0000, last 0.4899, $3 \times 10^{10}$ model 0.0108; log axis is smooth.

## Chapter 7: Questions and answers

**Point.** Token counts are totals; context is read-at-once; rules often beat models for PII.

- Tokens in scaling laws: unique tokens build the vocabulary; "15 trillion tokens" is total, repeats included.
- Context and training tokens: context window is how much the model processes at once (4000 example; Qwen3 reaches 32,000 later); stage one of the case study has 30T tokens at 4,096 context; stream is divided into batches whose sequences equal the context length; details are in the Qwen 3 and Llama 3 papers.
  - Added: 30T / 4096 is about 7.32 billion sequences per pass; steps are that divided by batch size.
  - Warning: a withdrawn Llama 4 paper claim not verified.
  - Correction: longer context is for capability (more documents in), not speed; longer windows cost more.
- Pre-reading for the next module (fine-tuning): references at the end of each slide deck.
- Removing PII: ten digits may be a phone number or a count; prefer a heuristic or classifier; a model judge is expensive and needs a tested prompt; ask whether a model is needed.
- What is examined: application questions; case studies and papers (Qwen stages) are not needed in detail; questions come from the slides and class discussion; sample questions are uploaded.
- Code results: digits-only flags 4 of 5; with a hint word 2 of 5; email caught by its own pattern; rule still misses a number with no hint word.

## Formulas and numbers to remember

| Formula | In words | Example |
| --- | --- | --- |
| $u = h E^T$, $y = \mathrm{softmax}(u)$ | Dot product per row, then probabilities | dog 0.478 |
| $L = -\frac{1}{T} \sum \log P$, $\exp(L)$ | Mean surprise, undo log | 1.3863 gives 4.0 |
| causal pairs $n(n + 1)/2$ | Lower triangle | $n = 4$: 10; $n = 6$: 21 (bidirectional 36) |
| $C = 6ND$ | 2 forward, 4 backward FLOPs per parameter per token | $6 \times 70 \times 10^{9} \times 1.4 \times 10^{12} = 5.88 \times 10^{23}$ |
| $12 \times \text{layers} \times d^2$ | Non-embedding parameters | 173,946,175,488 |
| $N = \sqrt{C/(6r)}$, $D = rN$ | Split at fixed tokens per parameter | 3.2B, 63B |
| $L(N) = (N_c/N)^{0.076}$ | $10 \times N$, loss $\times 0.839$ | 2.830 to 1.674 |
| warm-up $\text{peak} \times (\text{step} + 1) / \text{warmup}$ | Straight ramp | step 49: $1.5 \times 10^{-4}$ |
| cosine $\text{peak} \times 0.5 \times (1 + \cos(\pi \times \text{progress}))$ | Slide to zero | step 550: $1.5 \times 10^{-4}$ |
| exact match $p^k$ | All $k$ tokens right | $0.98^{10} = 0.817$ |
| serving `2N` FLOPs per token | Forward pass only | break-even about 24T tokens |

| Quantity | Value |
| --- | --- |
| Llama 3 8B table | $128{,}256 \times 4{,}096 = 525{,}336{,}576$ (untied 1,050,673,152) |
| Context of BERT / GPT-2 | 512 / 1,024 |
| Llama 3 405B | 15.6T at 8K; about 800B to 128K; anneal last 40M tokens |
| Qwen3 | 36T; 30T+ / about 5T / hundreds of billions; 4K to 32K; 119 languages |
| Gemma 2 | 13T, 8T, 2T |
| Llama 3.1 405B | $3.79 \times 10^{25}$ FLOPs, 30.8M H100-hours |
| DeepSeek-V3 | $3.29 \times 10^{24}$ FLOPs, 2.8M H800-hours, 57 days |
| Ratio | $11.5 \times$ (and $18.1 \times$ if all 671B active) |
| BloombergGPT | 50B, 363B + 345B, 1.05 : 1 |
| FinLLaMA | 52B + 18B, 2.89 : 1, 25.7% general |

| Model | N | D | Tokens per parameter |
| --- | --- | --- | --- |
| GPT-3 | 175B | 300B | 1.7 |
| Gopher | 280B | 300B | 1.1 |
| MT-NLG | 530B | 270B | 0.5 |
| Chinchilla | 70B | 1.4T | 20 |
| Llama 3 8B | 8B | 15T | 1,875 |

## Flows and diagrams

```mermaid
flowchart LR
  I["Inference<br/>predict token"] --> AP["Append to input"] --> I
  T["Training<br/>true tokens in"] --> M["Causal mask"] --> P["All positions<br/>predicted in parallel"]
```

```mermaid
flowchart LR
  R["Raw corpus"] --> F["Filter<br/>language, spam, quality"] --> DD["De-duplicate<br/>MinHash"] --> PI["Remove PII<br/>rules first"] --> TP["Tokenise<br/>and pack"] --> MX["Mix and stage"]
```

```mermaid
flowchart TD
  Q["Need a domain LLM"] --> W{"Open weights and<br/>small domain corpus?"}
  W -- "yes" --> C["Continued pre-training<br/>D2 plus replay, re-warm LR"]
  W -- "no, huge corpus and budget" --> S["From scratch on D1 and D2"]
  Q --> G["Regular pre-training<br/>D1 only: general model"]
```

```mermaid
flowchart LR
  W1["Warm-up"] --> D1["Cosine decay<br/>to about 0"] --> E["End of<br/>pre-training"] --> W2["Re-warm<br/>to the peak"] --> D2["Re-decay<br/>with replay"]
```

```mermaid
flowchart LR
  J["Strong model labels<br/>a small sample"] --> CL["Train cheap classifiers<br/>fastText, DistilRoBERTa"] --> SC["Score the whole corpus"] --> K["Keep high quality"]
```

```mermaid
flowchart LR
  L1["Llama S1<br/>15.6T, 8K"] --> L2["Llama S2<br/>about 800B, to 128K"] --> L3["Llama S3<br/>anneal, LR to 0"]
  Q1["Qwen S1<br/>30T+, 4K"] --> Q2["Qwen S2<br/>about 5T reasoning"] --> Q3["Qwen S3<br/>long context, 32K"]
```

## Compare and choose

| Family | Examples | Objective | Best at | Weak at |
| --- | --- | --- | --- | --- |
| Encoder-only | BERT, RoBERTa | MLM, bidirectional | Classification, NER, sentiment | Generation |
| Encoder-decoder | T5, BART | Span corruption, seq2seq | Translation, summarising | Two stacks, latency |
| Decoder-only | GPT, Llama, Qwen3 | CLM, causal mask | Generation, code | Bidirectional tasks |

| Mask (4 tokens) | Visible pairs |
| --- | --- |
| Bidirectional | 16 of 16 |
| Causal | 10 of 16 |
| Cross (3 by 4) | 12 of 12 |

| Openness | Examples | You get |
| --- | --- | --- |
| Closed | GPT, Gemini, Claude | API only |
| Open-weight | Llama, DeepSeek, Qwen | Weights, paper, no data |
| Open-source | OLMo | Weights and data |

| Traditional vs modern pre-training | Traditional | Modern |
| --- | --- | --- |
| Data | Text, simple pipeline | Books, web, maths, code, multimodal, synthetic |
| Stages | One | General, reasoning, long context |
| Objective | Next token | Next token |

| Scaling rule | 10x compute buys |
| --- | --- |
| Kaplan | 5.37x model, 1.86x data |
| Chinchilla | 3.16x each |

| Scaling axis | Spend more of | Example |
| --- | --- | --- |
| Pre-training (overtraining) | Tokens past 20 per parameter | Llama 3 8B |
| Test-time compute | Thinking tokens | o1, DeepSeek-R1 |
| RL training compute | RL steps on verifiable tasks | R1-Zero response length grew |

| Way to a domain model | Start | Cost | Example |
| --- | --- | --- | --- |
| Regular pre-training | Random, D1 | High | Foundation models |
| Continued pre-training | Open weights, D2 plus D1 | Low | FinLLaMA |
| From scratch D1 + D2 | Random | Very high | BloombergGPT |

| Brake on forgetting | How | Trade-off |
| --- | --- | --- |
| Replay | Mix general data in | Most effective; 5% often enough |
| LR schedule | Re-warm then decay | Higher peak learns faster, forgets more |
| LoRA / PEFT | Freeze base, adapters | Forgets less, learns less |

| Forgetting run (A old, B new) | Loss A | Loss B |
| --- | --- | --- |
| After pre-training on A | 1.151 | 7.932 |
| B only, flat high LR | 6.296 | 1.282 |
| B only, re-warm + cosine | 4.856 | 1.266 |
| B + 5% replay | 1.410 | 1.270 |
| B + 25% replay | 1.200 | 1.287 |
| B + 25% replay, low peak | 1.419 | 1.549 |

| Detecting personal data | Use |
| --- | --- |
| Rule or hint word | Cheap; digits 4 of 5 flagged, hint word 2 of 5 |
| Classifier | Ambiguous cases |
| Model as judge | Expensive; huge-scale pre-training |

| Parallelism | What is split |
| --- | --- |
| Data | Batches |
| Tensor | Matrix multiplies |
| Pipeline | Layers |
| Context | One long sequence |
| Expert | MoE experts |

| Base vs instruct | Base | Instruct |
| --- | --- | --- |
| "What is the capital of France?" | More quiz questions | "The capital of France is Paris." |
| Llama 3.1 | `Meta-Llama-3.1-8B` | `Meta-Llama-3.1-8B-Instruct` |
| Qwen3 | `Qwen3-8B-Base` | `Qwen3-8B` |

## Traps and common mistakes

- Counting a tied head twice → one matrix, 525,336,576 parameters.
- Unembedding equals decoding → unembedding gives logits, decoding chooses a token.
- Head runs at one position only → that is inference; training uses every position.
- Forgetting the answer uses context → budget prompt plus output.
- "Open" means open-source → open-weight publishes no data details.
- Unique tokens as dataset size → count every occurrence.
- Very low training loss as success → compare with $\ln V$; 0.146 in training, 4.409 in generation without a mask.
- Perplexity from base-2 loss → use `2 ** L`.
- Mask triangle wrong, or zero for hidden scores → minus infinity or `is_causal=True`; print row 0.
- One document per row → pack with end-of-document tokens (56.9% against 0.0%).
- Exact-match de-duplication only → MinHash; paraphrases still missed (0.030).
- More data always better → remove copies first.
- High learning rate at annealing → lower to zero, check general held-out loss.
- Mixture chosen by feel → compare mixes on held-out text per skill.
- "Compute-optimal" as best model → cheapest for a loss.
- Total parameters for MoE in `6ND` → active parameters.
- Extrapolating past the bend → check the largest small run sits on the line.
- 20 tokens per parameter as exact → rule of thumb (fitted formula preferred about 93).
- Calling every domain model "fine-tuned" → CPT is still pre-training.
- CPT on domain text only → keep at least about 5% general.
- CPT at the end-of-pre-training rate → re-warm, re-decay.
- Low learning rate instead of replay → learned worse, forgot more.
- From scratch because the domain matters → CPT unless hundreds of billions of tokens.
- Exact-match jump as new ability → check per-token accuracy or log-likelihood.
- Judge classifier sampled from some sources only → sample every source (code 76.4% kept).
- Dash in recipe table as "no" → unknown.
- Base model expected to chat → use instruct; choose by model card.
- Longer context for speed → it is for capability and costs more.

## Likely questions

<details>
<summary><strong>Q1.</strong> Shapes of the unembedding matrix and logits for $d = 4096$ and 128,256 tokens?</summary>

Matrix $4096 \times 128{,}256$, logits $1 \times 128{,}256$.

</details>

<details>
<summary><strong>Q2.</strong> Why does the unembedding matrix not need position encoding?</summary>

Position entered at the input, so the final hidden state already carries it.

</details>

<details>
<summary><strong>Q3.</strong> Why is pre-training self-supervised?</summary>

Labels are the next tokens of the text, written by no one; every token is an example.

</details>

<details>
<summary><strong>Q4.</strong> What does teacher forcing allow?</summary>

True tokens at every position, so all positions train in one parallel pass; the causal mask keeps it honest.

</details>

<details>
<summary><strong>Q5.</strong> True-token probabilities 0.8 and 0.2: L and perplexity?</summary>

0.2231 and 1.6094, $L = 0.9163$, perplexity 2.5.

</details>

<details>
<summary><strong>Q6.</strong> Pack docs 300, 700, 1,000, 1,500 into window 2,048: padding?</summary>

One per row 4,692; packed (3,504 tokens, two rows) 592.

</details>

<details>
<summary><strong>Q7.</strong> Why is test-set contamination checked with n-gram overlap?</summary>

Benchmark text in training inflates scores; 8-gram or 13-gram overlap against the corpus finds it.

</details>

<details>
<summary><strong>Q8.</strong> Compute for dense 70B on 2T tokens; and 7B on 2T?</summary>

`8.4e23`; `8.4e22` (286 tokens per parameter).

</details>

<details>
<summary><strong>Q9.</strong> A model has 32 layers and $d = 4{,}096$: non-embedding parameters?</summary>

$12 \times 32 \times 4{,}096^2 = 6{,}442{,}450{,}944$, about 6.4B.

</details>

<details>
<summary><strong>Q10.</strong> Why did Chinchilla 70B beat Gopher 280B?</summary>

Gopher read 1.1 tokens per parameter; Chinchilla a quarter of the parameters, about five times the tokens (loss 1.9366 against 1.9933).

</details>

<details>
<summary><strong>Q11.</strong> Why train a small model far past 20 tokens per parameter?</summary>

Training is paid once, serving costs `2N` per token; fewer parameters repay extra training after enough traffic.

</details>

<details>
<summary><strong>Q12.</strong> CPT starts at the end-of-pre-training learning rate: what happens?</summary>

Almost nothing is learned ($9.14 \times 10^{-10}$); re-warm, re-decay, add replay.

</details>

<details>
<summary><strong>Q13.</strong> FinLLaMA replay share?</summary>

$18 / 70 = 25.7$%, ratio $2.89 : 1$.

</details>

<details>
<summary><strong>Q14.</strong> Why is loss on A 6.296, worse than uniform 3.466?</summary>

The model is confidently wrong on shared tokens; cross-entropy punishes confident mistakes.

</details>

<details>
<summary><strong>Q15.</strong> Per-token accuracy 0.6, 0.8, 0.95 on 5-token answers: exact match?</summary>

0.078, 0.328, 0.774: a smooth skill looks like a sudden ability.

</details>

<details>
<summary><strong>Q16.</strong> Which is a base model, `Qwen3-8B` or `Meta-Llama-3.1-8B`?</summary>

The Llama one; for Qwen3 the base is `Qwen3-8B-Base`.

</details>

<details>
<summary><strong>Q17.</strong> Is "15T tokens" unique or total, and how does it relate to a 4K context?</summary>

Total, repeats included; divided into 4,096-token sequences and batches.

</details>

## Code patterns

```python
import torch.nn as nn

class TinyHead(nn.Module):
    def __init__(self, vocab_size, d, tie):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d)
        self.unembed = nn.Linear(d, vocab_size, bias=False)
        if tie:
            self.unembed.weight = self.embed.weight

    def forward(self, ids):
        return self.unembed(self.embed(ids))
```

```python
import numpy as np

EOS, PAD = 0, -1

def pack(docs, seq_len):
    stream = np.concatenate([np.append(doc, EOS) for doc in docs])
    n_rows = -(-len(stream) // seq_len)
    padded = np.full(n_rows * seq_len, PAD)
    padded[: len(stream)] = stream
    return padded.reshape(n_rows, seq_len)
```

```python
import math
import numpy as np

def allocate(C, r):
    N = math.sqrt(C / (6 * r))
    return N, r * N

def warmup_cosine(steps, peak, warmup, floor=0.0):
    t = np.arange(steps)
    warm = peak * (t + 1) / warmup
    progress = np.clip((t - warmup) / (steps - warmup), 0, 1)
    cosine = floor + (peak - floor) * 0.5 * (1 + np.cos(np.pi * progress))
    return np.where(t < warmup, warm, cosine)
```

```python
import torch

scores = scores.masked_fill(~causal, float("-inf"))
weights = torch.softmax(scores, dim=-1)
```

## Read more

- [LM head and context length](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length): logits, weight tying, training versus inference, context budget.
- [Pre-training objectives](/docs/bits/llm-for-gen-ai/session-2/pre-training-objectives): landscape, MLM, span corruption, CLM, teacher forcing, loss, perplexity.
- [Pre-training data](/docs/bits/llm-for-gen-ai/session-2/pre-training-data): filtering, de-duplication, PII, packing, mixture, annealing.
- [Scaling laws](/docs/bits/llm-for-gen-ai/session-2/scaling-laws): `6ND`, Kaplan, Chinchilla, overtraining.
- [Domain adaptation](/docs/bits/llm-for-gen-ai/session-2/domain-adaptation): CPT, BloombergGPT, FinLLaMA, replay, schedules.
- [Pre-training recipes](/docs/bits/llm-for-gen-ai/session-2/pre-training-recipes): Llama 3, Qwen3, costs, emergence, base models.
- [Questions and answers](/docs/bits/llm-for-gen-ai/session-2/questions): token counts, context, PII, what is examined.
