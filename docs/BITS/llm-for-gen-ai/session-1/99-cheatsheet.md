---
id: bits-llm-s1-cheatsheet
title: "Session 1 cheatsheet: language models, tokenization and embeddings"
sidebar_label: "Cheatsheet"
sidebar_position: 99
slug: /bits/llm-for-gen-ai/session-1/cheatsheet
description: "One-page revision sheet for session 1: next-token prediction, the chain rule, decoding, BPE and byte-level BPE, embedding tables and positional encoding."
tags: [bits, cheatsheet]
---

**In one line.** An LLM is a large next-token probability model: text is cut into tokens (BPE), each token ID picks a learned embedding row, a position signal is added, and the Transformer's head turns the result into next-token probabilities.

## The session on one page

```mermaid
flowchart LR
  A["Documents<br/>to corpus"] --> B["Tokenizer<br/>BPE or byte-level BPE"]
  B --> C["Token IDs"]
  C --> D["Embedding table E<br/>one row per ID"]
  D --> F["Add position<br/>sinusoidal, learned, RoPE"]
  F --> G["Transformer<br/>attention + FFN"]
  G --> H["LM head<br/>softmax over vocabulary"]
  H --> I["Decoding<br/>greedy or sampling"]
  I -->|"append token, repeat"| B
```

## Chapter 1: Introduction to LLMs and generative AI

### In 30 seconds and the idea in plain words

- Phone keyboard = tiny language model; an LLM is the same idea with a Transformer, billions of parameters, trillions of training tokens.
- Analogy: an improvising musician, one note at a time, shaped by everything played so far.
- "All of a sudden I notice three guys standing on the" → bet on "sidewalk" or "corner", not "banana".
- Model gives a probability for every next token; they add up to 1; multiply them to score a whole sentence.
- Pick the most likely token every time: same output. Draw by probability: output varies. Choosing from the probabilities is decoding; it turns a predictor into a generator.

### Worked example: bigram model and the chain rule

- Bigram = each word depends only on the word before. Four sentences, each with start `<s>` and end `</s>` markers.
- Counts: after `<s>`: all 2, i 1, three 1 ($P(\text{all}) = 0.5$). all gives of, of gives a, a gives sudden: 1.0 each.
- sudden gives i or the (0.5). notice gives three or the (0.5). guys gives standing or walk (0.5). the gives sidewalk 2, bus 2, corner 1 (0.4 for sidewalk).
- Product $0.5 \times 0.5 \times 0.5 \times 0.5 \times 0.4 = 0.025$.
- Scrambled sentence: `<s>` then "on" never occurs, factor 0, product 0.
- Code prints 0.025, 0.0 (scrambled) and 0.0 (sensible but unseen). Real models add log probabilities, because a product of thousands of small numbers underflows to 0.

### Language AI: text in, three kinds of output

- Course takes text input only; the fundamentals do not change for audio, video or multimodal input.
- Three families: generative modelling (text out, the focus), embeddings (a vector out), classification (a label out).
- Embedding = a list of numbers standing for a piece of text.
- Classification here works on unstructured text, not structured data (spam or not spam).
- 2019 to 2021: GPT models for text, BERT and variants for embeddings, BERT plus classification head for labels (classical Language AI).
- Today all NLP tasks can be solved with LLMs by changing the prompt. BERT embeddings (and OpenAI embeddings) are still used; BERT with a head is lightweight and still a good choice.
- Correction: BERT was not the first embedding model (Word2Vec, GloVe came earlier); it was the first widely used Transformer encoder for contextual embeddings.
- Designer chooses by budget, infrastructure and objective; no LLM everywhere. Analogy: ML used to calculate 2 + 2; simple heuristics were as good, the trend settled. Everything is tied to cost.
- Encoder-only models = the BERT family.

### Probabilistic language models

- A language model assigns probabilities to a sequence of tokens; a sentence is a sequence of words; "tokens" explained later.
- $P(W) = P(w_1, w_2, \dots, w_n)$; order matters (real sentence vs "On guys all I of notice sidewalk three are sudden standing there").
- Correct sequences get high probability, incorrect ones low.
- Chain rule: $P(w_1, \dots, w_n) = \prod_i P(w_i \mid w_1, \dots, w_{i-1})$. Predict the next token well and you can score any sentence.
- Context = all previous words ("I am teaching" gives "LLMs").

### How language models evolved

- n-gram (count last n - 1 words), neural LM (learned embeddings, feed-forward), RNN/LSTM (sequential memory), Transformer (attention: GPT, Llama, Qwen), hybrid (attention + Mamba, Jamba).
- Mamba is based on a state space model (SSM), no attention, mechanism similar to an RNN. Transformers have memory drawbacks in the agentic era, hence hybrids (covered in the agent module).
- Bigram failure: "the bus stops on the sidewalk" scores 0. Counts do not generalise to unseen combinations; embeddings let similar words be treated similarly.

### What is large in a large language model?

- Any architecture can do language modelling; today the Transformer.
- Transformer popular because of self-attention, which gives parallelisation (many tokens and inputs together), not memory savings.
- Self-supervised: the text supplies its own labels, every position is a training example whose answer is the next token.
- "Large" = parameters (billions), training data (trillions of tokens, not documents), context window (very large in 2025 and 2026). Not just "uses a Transformer".

### Conditional generation of text

- Sentiment with an LLM: decoder-only Transformer (no encoder) plus LM head. Context "The sentiment of the sentence 'I like Jackie Chan' is"; compare $P(\text{positive} \mid \text{context})$ with $P(\text{negative} \mid \text{context})$. The head scores every vocabulary token; no separate classifier.
- QA: context "Q: Who wrote the book 'The Origin of Species'? A:"; "A:" marks where the answer starts; answer generated word by word.
- Any such task is modelled by designing a prompt. Still ask: do I need an LLM, a small model or BERT?
- Failure shown: tiny model gives $P(\text{positive}) = 0.998$ for "i do not like jackie chan" (no negation in training data).

### Generative AI and decoding

- Inference, not training: training uses teacher forcing (true previous tokens).
- Final layer, softmax: classes are vocabulary tokens; distribution over the whole vocabulary, not only following words.
- Vocabulary = dictionary of unique tokens. Softmax by hand: scores $2, 1, 0$ give $0.665, 0.245, 0.090$.
- Correction: context = prompt words already given; vocabulary is not the corpus (corpus = training text).
- Vocabulary of about 50,000 words with synonyms: no reason to take only the top one; sample from the distribution, which makes the model generative.
- Decoding/sampling logic is added after the Transformer; sampling algorithms (such as temperature) belong to the inference module.
- Same idea extends to code, images, speech, audio (multimodal).

### Building blocks of an LLM

- Core: Transformer with attention. Input must be numbers (a vector); input is documents (PDF, text, email, web) turned into numbers step by step in the next chapters.

### More from the course material

- Sizes (as listed, not re-checked): Llama 3 about 15T tokens, Qwen3 about 36T; Llama 3 8B to 405B; DeepSeek-V3 671B total, about 37B active per token (mixture of experts); context 2K (GPT-3) to 128K and more (Llama 3.1, Qwen3).
- Autoregressive LM: predicts by a distribution over following words, generates by sampling; one token at a time (matters for inference speed). Generative AI = computational models generating text, code, speech, images, video, audio.
- Four building blocks: tokenization (BPE, byte-level BPE), token embeddings plus positional encoding, attention and Transformer, LM head. Pipeline: documents (PDFs, text, emails, web, handwritten notes, chat logs) to corpus (pre-processed documents) to tokenizer (tokens and IDs) to embeddings (+ position) to Transformer blocks to LM head (next-token probabilities). The first two are input pre-processing.
- Attention = talk between tokens; FFN = think per token; residual stream = each sub-layer adds to X, never replaces it (information from the embedding survives, deep stacks train well).

### Chapter 1 code and lab results

- Greedy gives the same sentence twice (the first training sentence; ties go to the word counted first: sidewalk over bus). Seeded sampling: 4 of 5 samples not in the corpus; "i notice three guys walk on the bus stops" is new but ungrammatical; bigram can loop (sample 3).
- Tiny sentiment model: vocabulary 28, 36 training prompts, final loss 0.0001; "like" $P(\text{positive}) = 1.000$, "hate" $P(\text{negative}) = 1.000$, negation 0.998 vs 0.002. Mean of embeddings throws word order away.
- Lab (temperature rescales counts as count to the power $1/T$): after "the" at $T = 1.0$: 0.400, 0.400, 0.200; $T = 0.5$: 0.444, 0.444, 0.111; $T = 0.1$: 0.500, 0.500, 0.000; $T = 3.0$: 0.358, 0.358, 0.284. After `<s>` at 0.1, "all" takes 0.998. Greedy never changes with temperature. At seed 1, 1,000 draws land 416, 395, 189. Controls: previous word (17 choices), temperature 0.1 to 3.0, decoding greedy or sampling, seed 1 to 20.

### Chapter 1 mistakes, practice and self-check (one line each)

- Mistakes: most probable is not right; 0 means unseen not impossible (needs smoothing); count tokens not documents; do not use an LLM just because it can; probabilities are belief not truth.
- Practice answers: $P(\text{sidewalk}) = 0.4$, $P(\text{corner}) = 0.2$; "three guys walk on the sidewalk" $= 0.25 \times 0.5 \times 0.4 = 0.05$; softmax of $2, 1, 0$ sampled third token about 90 of 1,000.
- Can-do list: chain rule, n-gram to hybrid, three meanings of large, task as prompt, greedy vs sampling and teacher forcing, four building blocks. Go deeper: Jurafsky and Martin (3rd edition draft, January 2026), Alammar and Grootendorst, Raschka. Next: tokenization.

## Chapter 2: Tokenization (BPE, byte-level BPE)

### In 30 seconds and the idea in plain words

- Text is cut into tokens, each gets a number. Common words are one token, rare words are split ("unhappiness" as un, happi, ness).
- Rule: find the two adjacent symbols that occur most often, glue them, repeat. Analogy: an office abbreviating its most common phrases; telegrams charged per symbol.
- Start with single characters; count pairs weighted by word frequency; merge winner; stop at a target vocabulary size. The ordered merge list is the tokenizer; a strange word becomes many small tokens.
- Weak point: a character never in the corpus becomes `[UNK]`. Fix: start from the 256 byte values.

### Worked example: BPE on hug 10, pug 5, pun 12, bun 4, hugs 5

- Start vocabulary b, g, h, n, p, s, u (7). Pairs: (u,g) 20, (p,u) 17, (u,n) 16, (h,u) 15. Merge ug. Recount: (u,n) 16, (h,ug) 15, (p,u) 12. Merge un. Then (h,ug) 15 beats (p,un) 12: merge hug. Result 10 symbols: b, g, h, n, p, s, u, ug, un, hug.
- Note: (p,u) 17 looks bigger than (u,n) 16 at step 1 but merging ug removes 5 of the 17; order ug, un, hug is correct BPE.
- Segment: bug gives b ug; hugs gives hug s; mug gives `[UNK]` ug.

### From documents to a corpus

- Documents pre-processed become a corpus; raw text is only a pile of sentences. Careful with handwriting and meaningless chat logs. Corpus is general NLP language; any model can use one.
- Simplest token = a word (NLTK does this).

### Where tokenization sits in the pipeline

- Popular algorithms: BPE and byte-level BPE. Tokens are still strings, not numbers; embedding follows. Two input steps, then Transformer, then LM head.
- Output is generated one token at a time (explains inference later).

### What is tokenization, and how is the vocabulary built?

- Steps: create corpus, tokenize with an algorithm, build vocabulary of unique tokens, give each an ID (50,000 tokens: IDs 0 to 49,999). This is "training the tokenizer".
- Works for any language or domain; vocabulary depends only on your domain corpus. Words outside the vocabulary always exist.

### Why not words as tokens? Subword models

- Table: common words (own entry both); variations "taaaaasty" (word: new entry; subword: taa## aaa## sty); misspelling "laern" (la## ern##); novel "Transformerify" (word: `[UNK]`; subword: Transformer## ify).
- Aim: keep semantic meaning. Notation: `##` continuation in WordPiece (BERT); byte-level BPE marks a leading space `Ġ` (`Ġtasty`).

### Types of tokens

- "unhappiness!": word 2, subword 4, character 12, byte (Apple 5 bytes, "क" 3 bytes).
- Word problems: OOV breaks the application; duplicates (apology, apologise, apologist) inflate vocabulary, embedding matrix and memory, hurt generalisation. word2vec uses word tokens.
- Characters: CANINE (research). Bytes: 256 values (0 to 255), UTF-8, "A" 65, "p" 112; ByT5.
- Correction: text is UTF-8 bytes; vocabulary 256 because of 256 byte values, not 256 characters.
- Subword is the popular method; real splits depend on the vocabulary; `cl100k_base` splits "unhappiness!" as un, h, appiness, !. Byte-level BPE used by Llama, Qwen, DeepSeek, gpt-oss.

### Subword algorithms and the two phases

- WordPiece (Schuster and Nakajima, 2012; BERT), BPE (Sennrich et al., 2016), Unigram LM (Kudo, 2018). Vocabulary built from data; frequent words get own tokens, rare are split.
- Correction: BPE became popular via GPT-2; BERT uses WordPiece (`##`).
- Token learner: once, at training; corpus in, vocabulary (about 50,000 up to about a million) plus merge rules out. Token segmenter: every input at inference, same algorithm. "hugs" is hug + s, e.g. IDs [12, 5] (illustrative).
- Same tokenizer at inference or IDs point at wrong rows. Each model card states vocabulary size and tokenizer; GPT vocabularies differ across versions.

### Byte-pair encoding, step by step

- Steps: pre-tokenize (whitespace or regex), word dictionary with counts, unique characters (7), merge most frequent pair, repeat until iterations or target size (30,000 or 50,000).
- Iteration table: 1 (7 chars), 2 (+ug), 3 (+un), 4 (+hug). Order matters: (u,g) counts, (g,u) never occurs.
- Correction: every step merges the most frequent adjacent pair of current symbols, whatever length; (h, ug) is a character plus a token.
- mug: "m" not in vocabulary, gives `[UNK]`; tiny corpus; real corpora solve most OOV but new languages or domains still bring unseen characters.
- Hyperparameters: minimum frequency (merge only if pair occurs at least that often, e.g. 2, 3, 5) and maximum vocabulary size (a ceiling). "pu" at 12: excluded by min frequency 15, but with min 5 it still never appears because after ug and un no adjacent p u remains (merges ug, un, hug, pun, pug, hugs).
- Min frequency on toy corpus: 16 gives ug and un (2 merges); 17 gives ug; 21 none. Frequencies are combined across all documents. No separate step removes meaningless tokens: filter in pre-processing; vocabulary is static and neither right nor wrong.

### Byte-level BPE

- Subtype using bytes as base: 256 symbols (0 to 255), handles characters unseen in training. "u" = byte 117, "g" = 103; merged "ug" gets next ID (256), later "hug" next. Marker `Ġ`. Saves space.
- Correction: `[UNK]` belongs to character or word vocabularies; byte-level vocabulary has no unknown token.

### Advantages and limitations of BPE

- Good: rare words handled (taaaasty into pieces), smaller vocabulary than word-level (apology, apologise, apologist share "apolog" plus pieces; heuristic), helps generalisation.
- Limits: fragmented tokens for some languages (frequency-only rules; complex morphology, South Indian languages, French), weaker semantic capture. Hindi 15 characters take 14 tokens in `cl100k_base` vs 5 for English translation.

### Which library: SentencePiece, Hugging Face, tiktoken

- SentencePiece (Google): BPE and Unigram; space as `▁` (`Tokenization matters` gives `▁Token`, `ization`, `▁matters`); needs no pre-tokenizer, suits Chinese, Japanese, Thai; core of T5, Gemma, Llama 1 and 2.
- Hugging Face `tokenizers`: train or extend; via `transformers` for open models; used throughout the course with PyTorch. `tiktoken`: OpenAI, counting only, downloads vocabulary not model. Claude and Gemini: count via API; proprietary tokenizers cannot be extended.
- With Hugging Face the model runs on your machine; with an API the server tokenizes.

### Tokenizing at inference, special tokens, lead-in to embeddings

- "The brown dog" IDs: the 7, brown 0, dog 1. IDs are passed on to embeddings, not to the transformer directly.
- Context tokens added: unknown, end-of-text; differ per model (Llama-style vs Mistral). Use the model's own tokenizer.
- Correction: special tokens are in the vocabulary and take IDs (`[UNK]` has ID 0 in the library run).
- Embedding recap: dimensions like animal, newborn, human, plural; cat high on animal, house low.

### More from the course material and code results

- Sources: BPE (Sennrich 2016), Unigram (Kudo 2018), WordPiece (Schuster and Nakajima 2012); SentencePiece language-agnostic; Hugging Face tokenizers for Llama 3, Qwen3, DeepSeek, gpt-oss, Gemma.
- Library vocabulary size 11 learns ug, un, hug; IDs: bug [1, 8], hugs [10, 6], mug [0, 8] (`[UNK]` is 0). min_frequency 0 gives 7 merges: ug, un, hug, pun, pug, hugs, bun (asked for 50, stopped at 7).
- Byte-level run: vocabulary 259; "A" is ID 32 not 65; "hug" is ID 258; hugs [258, 82]; mug [76, 256]; Hindi 3 bytes; "hug" plus emoji 8 bytes; decode returns the original.
- SentencePiece (vocabulary 80, 160 lines): BPE `▁Token`, `ization`, `▁m`, `att`, `ers`; Unigram stopped at 74; unseen "Z" gives ID 0; `byte_fallback` option exists, not tested.
- tiktoken: `cl100k_base` 100,277 tokens; "unhappiness!" 4 tokens; English 5; Hindi 14 tokens, 15 chars, 39 bytes; code 10 tokens; partial-character tokens print as �.
- Lab: merges applied 0 to 7, min frequency 0 to 25. Defaults (3 merges): 10 symbols; 7 merges: 14 symbols, no pairs left; min 16: stops at 2, "hugs" falls back to h ug s.

### Chapter 2 mistakes, practice and self-check (one line each)

- Mistakes: not recounting; using another model's tokenizer; byte-level IDs not equal to byte values; subword does not mean no `[UNK]`; estimating cost in words.
- Practice: "pugs" gives p, ug, s; learner vs segmenter; pun 20 gives (p,u) 25 then (pu,n) 20; byte-level "mug" is m, ug (2 tokens); Llama 3 via Hugging Face, GPT via `tiktoken`, Claude via API.
- Go deeper: Sennrich, Kudo, Schuster and Nakajima, byte-level subword paper, Hugging Face LLM course chapter 6 section 5; library versions `tokenizers` 0.23.3, `sentencepiece` 0.2.3, `tiktoken` 0.14.0. Next: embeddings.

## Chapter 3: Token embeddings and positional encoding

### In 30 seconds and the idea in plain words

- Network multiplies numbers; analogy: a library catalogue, ID = drawer number, drawer holds the token's card; a position stamp is added because cards say nothing about order.
- "fox jumps over dog" gives $[2, 3, 5, 1]$; IDs are labels, not meanings. Table E has one row per token; rows start random and training makes similar tokens similar. Attention has no built-in sense of order.

### Worked example (7 steps)

- Vocabulary sorted: brown 0, dog 1, fox 2, jumps 3, lazy 4, over 5, quick 6, the 7. "The brown dog" is $[7, 0, 1]$; `<|unk|>` 8, `<|endoftext|>` 9; "The brown cat" is $[7, 0, 8]$.
- Rows: fox $[1.28, -0.20, -0.16]$, jumps $[-0.40, 0.97, -1.15]$, over $[-2.84, -0.78, -1.41]$, dog $[0.92, 1.58, 1.30]$; $X$ is $4 \times 3$. One-hot fox $[0, 0, 1, 0, 0, 0]$ times E gives row 2.
- With $d = 4$: fox row $[0.4681, -0.1577, 1.4437, 0.2660]$; slot 0 adds $[0, 1, 0, 1]$ to give $[0.4681, 0.8423, 1.4437, 1.2660]$; slot 3 adds $[0.1411, -0.9900, 0.0300, 0.9996]$ to give $[0.6092, -1.1477, 1.4737, 1.2656]$.

### Tokens to token IDs; adding special context tokens

- IDs assigned once at tokenizer training and never change; tokenizer gives vocabulary, merges, IDs, not embeddings.
- Special tokens: unknown, end-of-text (between documents); differ per model (Llama vs Mistral); another tokenizer's IDs hit wrong rows; many unknown tokens give wrong output.
- Correction: unknown token belongs to character or word vocabularies; byte-level BPE (GPT, Llama, Qwen) needs none; rare text costs more tokens but is never unreadable.

### Token IDs to token embeddings; what an embedding is

- Tokenization alone gives strings and IDs, not useful numbers; next step is vectors carrying meaning.
- 2D space (animal, not animal): cat, dog, puppy cluster; apple, banana cluster. Embedding = vector of numbers capturing meaning, not random.
- Features like animal, newborn, human, plural are intuition; real dimensions are learned and unlabelled.

### Contextual and static embeddings

- Contextual changes with context ("bank" financial vs river); static is the same every time.

### From the tokenizer to the embedding layer; the matrix and the lookup

- No separate encoder here: an embedding layer owns the embedding matrix of size V x d. Every model publishes d; original BERT 768.
- Matrix random at first, trainable parameter, one row per token ID; toy: 6 tokens, $d = 3$. Rows numbered from 0 (row 2 is third). Embedding layer = lookup. After training each word has a meaningful vector.
- Table: 0 brown $[0.34, -0.18, -0.17]$, 1 dog $[0.92, 1.58, 1.30]$, 2 fox $[1.28, -0.20, -0.16]$, 3 jumps $[-0.40, 0.97, -1.15]$, 4 lazy $[-1.16, 0.33, -0.63]$, 5 over $[-2.84, -0.78, -1.41]$.

### The input is N by D

- $X = \text{OneHot}(\text{ids})\, E$; strictly the layer picks rows. $E$ is $V \times d$, $X$ is $n \times d$; 4 tokens, $d = 3$ gives $4 \times 3$. Real sequence length and $d$ are very large.

### Questions a reader would ask

- IDs are part of the tokenizer. Embedding carries some context after training. Correction: the input table is static; contextual vectors appear only after attention (hidden states).
- Embeddings are only vectors. Because E is a parameter updated in training, a bit of context is added (weaker than encoder-only). Dimension varies by model (BERT 768).

### Types of embeddings

- Document (doc2vec), sentence (sentence transformer), word, token. Token embeddings are the LLM input.

### Positional embeddings; token plus positional, not word embedding

- Token ID cannot be position (fixed by vocabulary; position varies); a plain index has disadvantages. Original Transformer: sinusoidal; GPT-2 and BERT: learned (same size as token vector, random start); today RoPE (module 3, mathematics-intensive).
- Input = token embedding plus positional embedding; there is no "word embedding". Next chapter: LM head.

### More from the course material

- E exists in full as weights, filled during model training (not tokenizer training); only the prompt's rows are looked up.
- Token ID as vector: one arbitrary number; ID 5 is not closer to 4 than to 0.
- word2vec (skip-gram, CBOW) static; BERT contextual; nobody uses word2vec as LLM input. Encoder sees left and right; decoder causal mask sees left only.
- API embeddings (OpenAI endpoints) are separate models; check language coverage (Hindi, Marathi, Thai). Different corpora give different outputs; the corpus is not trained, the model is.
- Attention sees a set, not a sequence: "fox jumps over dog" vs "dog jumps over fox" look alike; both foxes get the same row. $x_i = E[\text{id}_i] + p_i$, same length $d$.
- RoPE rotates query and key vectors in every attention layer, so scores depend on relative position. Learned table with 8 rows has no row 8: `IndexError`, one reason for a maximum context length.

### Chapter 3 code and lab results

- IDs: $[7, 0, 1]$, $[2, 3, 5, 1]$, $[7, 0, 8]$; joined documents $[2, 3, 5, 1, 9, 7, 4, 1]$.
- Cosines (hand-made vectors): cat-dog 0.991, cat-puppy 0.998, apple-banana 0.998, cat-apple 0.220, dog-banana 0.293.
- Lookup equals one-hot product (`True`); fresh table $6 \times 3 = 18$ trainable parameters; one-hot product wastes 60 multiplications by zero. Seed 0, $d = 4$: fox row $[0.4681, -0.1577, 1.4437, 0.2660]$; difference between foxes $[0.1411, -1.990, 0.030, -0.0004]$.
- Sinusoidal rows: pos 0 $[0, 1, 0, 1]$, pos 1 $[0.8415, 0.5403, 0.01, 1.0]$, pos 2 $[0.9093, -0.4161, 0.02, 0.9998]$, pos 3 $[0.1411, -0.99, 0.03, 0.9996]$. Without positions, fox's attention output is identical in "fox jumps over dog" and "dog jumps over fox"; with positions it differs.
- Lab: four slots, position none or sinusoidal. Defaults fox, jumps, over, fox show the step 7 numbers; position none gives identical rows; dog (ID 1) in slot 0 gives $[0.8487, 1.6920, -0.3160, -1.1152]$; slot 0 always adds 1 to dimensions 2 and 4.

### Chapter 3 mistakes, practice and self-check (one line each)

- Mistakes: embedding is a lookup not a multiplication; input embedding is not contextual; one model's tokenizer with another; ID as position; "token plus word embedding".
- Practice: "dog over fox" is $[1, 5, 2]$, $3 \times 3$; ID vs position; position 2 vector; $50\,000 \times 2048 = 102\,400\,000$; learned table 8 rows with 9 tokens raises `IndexError`.
- Go deeper: Jurafsky and Martin, Alammar and Grootendorst, Raschka, Hugging Face course. Next: Q and A; continues in session 2 (LM head).

## Chapter 4: Questions and answers

- Vocabulary building and model training: yes, the tokenizer is trained first (pre-processing), then the model.
- Meaningless single characters in the vocabulary: no filtering step; the characters let any rare word be spelled out (taaasty as t, a, a, asty at min frequency 2; tasty stays one token); whether a combination gets a token depends only on corpus frequency. Useful for misspellings in social media text.
- Correction: character vocabulary works only if every character was seen; unseen gives unknown; byte-level avoids it.
- Who designs the tokenizer: the model builder; application designers use the LLM; matters only if you train your own tokenizer and model.
- Token IDs to embeddings: IDs (e.g. 7, 8, 123, 94) assigned once at tokenizer training; use the same tokenizer as in model training. Diagram showing 50,000 embeddings beside the vocabulary misleads: the table exists as model weights, learned in training; only the prompt's rows are used.
- Two moments: training creates and learns the table; inference tokenizes and fetches rows, adds position, feeds the Transformer. Say token embeddings, not word embeddings. Example: 50 tokens, 10 dimensions gives a $50 \times 10$ table. Correction: dimensions are not named animal or noun; values are learned numbers.
- Token embedding is not BPE output: BPE trainer and segmenter give vocabulary, IDs (fox might be the 50th entry); the embedding layer creates embeddings. Hugging Face shows tokenization; OpenAI hides it. Same tokenizer must be used, otherwise unknown tokens.
- How words split into two or three subwords: the BPE algorithm decides, not you.
- Same corpus across LLMs: corpora differ but overlap; a model not trained on Hindi cannot answer in Hindi.
- Embeddings and corpus: a corpus is never trained, a model is; embeddings arise while training the model, not the tokenizer. OpenAI offers an embedding model via API.
- Does BPE only add tokens: no, it picks frequent character combinations (subwords); apologetic, apologise, apology share a stem.
- Embedding layer trained with the LLM; nobody uses word2vec now. OpenAI embeddings: corpus coverage must be checked; skip-gram is static, encoder models (BERT) give contextual; decoders capture context too. Follow the same input pre-processing as in training. Correction: an API embedding model is its own network and returns vectors from the end of its layers, not the input table. APIs (GPT-5) tokenize, embed and run for you; course uses open models; one assignment is continued pre-training of open weights (Llama).
- "bank": the input row is the same for both meanings; the difference appears after the transformer layers. Decoder causal masking cannot look ahead; encoders can.
- Misspelt words in the vocabulary: a vocabulary is static and created in advance; no right or wrong; a run of a's gets a token only if it occurred often enough.
- Course material and exam: slides on the portal before the next class; annotated slides uploaded for study but not in the exam; open-book with portal content.
- Unknown tokens: a rare real word below min frequency becomes UNK/OOV (one token); real text with many unknowns gives wrong output; frontier models have very large vocabularies. Correction: the common fix is byte-level tokenizers (256 bytes), no input out of vocabulary.
- Books: Hands-On LLMs (Alammar and Grootendorst), Speech and Language Processing (Jurafsky and Martin, January 2026 draft, online only), Raschka's Build a LLM From Scratch; follow Raschka's blog, Substack, papers. Hard copy not worth it.
- Code results: Block 1 min frequency 1, 2, 30 gives vocabulary sizes 40, 37, 32; tasty always one token (80 occurrences); taaasty 4 tokens and taaaaasty 6 tokens at min 2; accented "e" gives `[UNK]`. Block 2 (vocab_size 400, min 2): taaaasty 6 tokens, unseen accented word 6 tokens for 5 bytes, Hindi 10 tokens for 9 bytes, no `[UNK]`, exact round trip. Block 3: 200 x 6 table, 4 rows used, trainable, one step changes row 7, different seed gives different start.

## NLP primer (terms session 1 builds on)

### In 30 seconds, words and the idea

- Computer does arithmetic only: chop text, number the pieces, make each number a short vector. Library analogy: cards, catalogue numbers, shelf positions. Corpus = ten years of emails; pieces ("pass", "word") = tokens; embeddings place similar tokens near each other; cosine measures the angle; a language model guesses the next token and everything else is "write the right next tokens".

### Worked example

- fox ID 2, one-hot $[0, 0, 1, 0]$, times $E$ gives row 2 $[1.28, -0.20, -0.16]$.
- king $[0.9, 0.8, 0.1]$, queen $[0.85, 0.75, 0.2]$: dot $1.385$, lengths $1.208$ and $1.151$, cosine $0.996$. banana $[0.05, 0.1, 0.95]$: dot $0.220$, length $0.957$, cosine $0.190$.

### Part 1: Text to numbers

- Corpus: large text collection (web, books, code, papers, conversations), filtered and de-duplicated; Llama 3 about 15 trillion tokens; quality and coverage set model quality.
- Token: whole word, part, punctuation or byte; context length, price and speed are in tokens. Tokenization: split and map to IDs, byte-level BPE; "hug" bytes $[104, 117, 103]$ merge to one token (illustrative); cost differs for Hindi or code.
- Vocabulary (V): fixed, decided at tokenizer training; Llama 3 128,256, Qwen3 about 151,669, Gemma 3 262,144 (course material); sets embedding and output layer size; larger V means fewer tokens but more parameters.
- OOV: word-level gives `[UNK]` and loses meaning; subword splits; byte-level never `[UNK]`. Code: word-level "Transformerify" gives `[UNK]` ID 0; byte-level gives 6 pieces.
- One-hot: length $V$, single 1; meaningless, any two differ with cosine 0; one-hot times $E$ selects a row.
- Embedding: dense learned vector of length $d$; Llama 3 8B $d = 4096$, table about 525M parameters (525,336,576).
- Static (word2vec, GloVe; LLM input table) vs contextual (after attention; hidden states). Code: "bank" input cosine 1.0, after one untrained attention layer 0.999, distance 0.0966; training makes context-dependence meaningful.
- Cosine: ranges -1 to 1; king vs 3 x king 1.0; king vs -king -1.0; standard score for search and retrieval.
- Semantic similarity: closeness in meaning with no shared words ("How do I reset my password?" vs "I forgot my login details"); basis of RAG. Word overlap is only 2 of 9 words (0.222). Warning: the high similarity of that pair is the source's claim, not measured.

### Part 2: How language models work

- Language model: probability of next token given previous ($P(\text{sidewalk} \mid \text{standing on the})$ high, "banana" low). Autoregressive: append and repeat ("So long and thanks for" gives all, the, fish); one model pass per token, output streams word by word.
- Encoder-decoder (seq2seq): T5, BART, original Transformer; translation, summarisation. Encoder-only: BERT, RoBERTa; both directions, no generation; classification, NER, embeddings. Decoder-only: GPT, Llama 3, Qwen3, DeepSeek-V3; earlier tokens only; almost all modern LLMs.

### Part 3: What LLMs are used for

- NLU extracts meaning; NLG produces text; LLMs do NLU by generating the label. Text classification (sentiment, spam, billing or technical) by comparing $P(\text{positive})$ with $P(\text{negative})$.
- NER: [Charles Darwin] PERSON, [London] LOCATION, [1859] DATE; extraction with JSON output. POS tagging: "book" a flight is a VERB, a "book" is a NOUN.
- Machine translation ("Where is the station?" to Hindi), summarisation (limited by context window, check faithfulness), QA (RAG = QA over your documents to reduce hallucination).

### Primer code, lab, mistakes, practice

- Byte-level vocabulary 289 (256 + 33 merges), word-level 9, corpus 65 words; vocab_size is a ceiling.
- Lab: queen $0.996$ at $5.3$ degrees; banana $0.190$ at $79.0$ degrees; $3 \times$ king length $3.625$ cosine $1.000$; one-hot queen and banana 0.000 at 90 degrees; 60 degrees gives 0.500.
- Mistakes: words vs tokens; input embedding is static; cosine is not a probability; bigger vocabulary not free ($1000$ extra tokens at $d = 4096$ cost $4\,096\,000$ parameters); encoder-only not obsolete.
- Practice: "jumps" one-hot $[0, 0, 0, 1]$; cosine of $[1, 0, 1]$ and $[1, 1, 0]$ is $0.5$; doubling $V$ adds $525\,336\,576$ parameters; classification via BERT head or prompting.

## Key terms

| Term | Meaning in one line | Remember with |
| --- | --- | --- |
| Corpus | Collection of pre-processed training documents | not the vocabulary; a model is trained on it, it is not "trained" |
| Token | Unit a model reads and writes: word, subword, character or byte | "unhappiness!" is 4 subword tokens |
| Vocabulary | Fixed list of unique tokens, each with an ID | 50,000 tokens means IDs 0 to 49,999 |
| Token ID | Index of a token in the vocabulary | fixed once the tokenizer is trained |
| OOV / `[UNK]` | Input the vocabulary cannot represent | "mug" with no "m" in the vocabulary |
| Language model | Assigns probabilities to token sequences | real sentence 0.025, scrambled 0 |
| Chain rule | Sentence probability is a product of next-token probabilities | $0.5 \times 0.5 \times 0.5 \times 0.5 \times 0.4$ |
| Context | The tokens the model conditions on | "I am teaching" gives "LLMs" |
| Self-supervised | The text supplies its own label (the next token) | no human labels |
| Conditional generation | Any task as a prompt plus next-token prediction | compare $P(\text{positive})$ with $P(\text{negative})$ |
| Decoding | Turning next-token probabilities into text | greedy or sampling |
| Teacher forcing | Training feeds the true previous tokens, not its own guesses | own output is fed back only at inference |
| Autoregressive | One token at a time, each fed back in | "all", then "the", then "fish" |
| Softmax | Scores to probabilities over the whole vocabulary | scores 2, 1, 0 give 0.665, 0.245, 0.090 |
| Subword | Piece of a word that is a token | "Transformerify" gives Transformer + ify |
| BPE | Repeatedly merge the most frequent adjacent pair | u + g gives "ug" (20) |
| Merge rule | One learned "glue these two", applied in order | (h, ug) gives "hug" |
| Token learner / segmenter | Learner runs once (training); segmenter on every input | learner outputs vocabulary + merges |
| Min frequency | A pair merges only if it occurs at least this often | 16 keeps ug and un only |
| Byte-level BPE | BPE whose base symbols are the 256 byte values | no `[UNK]` possible |
| SentencePiece | Library working on raw text; space marked `▁` | `▁Token`, `ization`, `▁matters` |
| Embedding | Vector of learned numbers standing for a token | cat $[0.9, 0.1]$ on animal, not animal |
| Embedding table $E$ | Matrix with one row per vocabulary token, shape $V \times d$ | $6 \times 3$ in the toy example |
| $d$ | Numbers per token vector | 3 toy, 768 original BERT, 4096 Llama 3 8B |
| Static embedding | Same vector for a token everywhere | "bank" has one input row |
| Contextual embedding | Vector that changes with surrounding words | appears after attention, not at the input |
| One-hot vector | Length-V vector with a single 1 | one-hot times E is a row lookup |
| Cosine similarity | Angle-based closeness, ignores length | king and queen 0.996 (primer) |
| Positional encoding | Vector added to say where a token sits | slot 0 adds $[0, 1, 0, 1]$ |
| RoPE | Rotates queries and keys inside attention | Llama, Qwen, DeepSeek |

:::note Primer terms used here
The NLP primer defines corpus, token, vocabulary, OOV, one-hot, embedding, static versus contextual, cosine similarity, language model and autoregressive. Rows above that match are from the primer.
:::

## Formulas and numbers to remember

**Chain rule.**

$$
P(w_1, \dots, w_n) = \prod_{i=1}^{n} P(w_i \mid w_1, \dots, w_{i-1})
$$

In words: sentence probability is the first word's probability, times the second given the first, and so on. A bigram model keeps only the previous word.

Worked: $P(\text{all} \mid \text{start}) = 2/4 = 0.5$, $P(\text{i} \mid \text{sudden}) = 0.5$, $P(\text{three} \mid \text{notice}) = 0.5$, $P(\text{standing} \mid \text{guys}) = 0.5$, $P(\text{sidewalk} \mid \text{the}) = 2/5 = 0.4$, every other step $1.0$. Product $= 0.0625 \times 0.4 = 0.025$.

**Softmax.**

$$
\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

In words: exponentiate every score, divide by the total so they sum to 1. Worked: $e^2 = 7.389$, $e^1 = 2.718$, $e^0 = 1$, sum $11.107$, giving $0.665$, $0.245$, $0.090$.

**Embedding lookup.**

$$
X = \text{OneHot}(\text{ids})\, E \qquad x_i = E[\text{id}_i] + p_i
$$

In words: a one-hot row keeps exactly one row of $E$; position vector $p_i$ has the same length $d$ and is added. Shapes: $E$ is $V \times d$, $X$ is $n \times d$.

**Sinusoidal position.**

$$
PE(\text{pos}, 2i) = \sin\!\left(\frac{\text{pos}}{10000^{2i/d}}\right) \qquad PE(\text{pos}, 2i+1) = \cos\!\left(\frac{\text{pos}}{10000^{2i/d}}\right)
$$

In words: each pair of dimensions is a sine and cosine turning at its own speed. Worked, $d = 4$, position 1: $[\sin 1, \cos 1, \sin 0.01, \cos 0.01] = [0.8415, 0.5403, 0.01, 1.0]$.

**Cosine similarity.**

$$
\cos\theta = \frac{a \cdot b}{\lVert a \rVert\,\lVert b \rVert}
$$

In words: multiply matching entries and add, divide by the two lengths, so only direction counts. Worked (primer): king $[0.9, 0.8, 0.1]$, queen $[0.85, 0.75, 0.2]$: $1.385 / (1.208 \times 1.151) = 0.996$. $a = [1, 0, 1]$, $b = [1, 1, 0]$ gives $1 / 2 = 0.5$.

| Number | Value |
| --- | --- |
| Bigram counts after "the" | sidewalk 2, bus 2, corner 1 (0.4, 0.4, 0.2) |
| Toy BPE corpus | hug 10, pug 5, pun 12, bun 4, hugs 5 |
| Start vocabulary | b, g, h, n, p, s, u (7 symbols) |
| First-step pair counts | $(u, g)$ 20, $(p, u)$ 17, $(u, n)$ 16, $(h, u)$ 15 |
| Merge order | ug (20), un (16), hug (15), then pun (12) |
| Final toy vocabulary | 10 symbols after 3 merges |
| Min frequency 0, 16, 17, 21 | 7, 2, 1, 0 merges |
| Byte-level toy vocabulary | 256 bytes + 3 merges = 259; "ug" is ID 256 |
| Bytes of "Apple" | 65 112 112 108 101 |
| Bytes of Hindi "क" | 224 164 149 (3 bytes) |
| `cl100k_base` vocabulary | 100,277 tokens |
| English question vs Hindi translation | 5 tokens vs 14 tokens (15 characters) |
| Toy vocabulary IDs | brown 0, dog 1, fox 2, jumps 3, lazy 4, over 5, quick 6, the 7, unk 8, endoftext 9 |
| Llama 3 8B embedding table | $128\,256 \times 4096 = 525\,336\,576$ parameters |
| Table with $V = 50\,000$, $d = 2048$ | 102,400,000 parameters |
| Context window | 2K (GPT-3) up to 128K and more (Llama 3.1, Qwen3) |
| Training tokens (course material) | Llama 3 about 15T, Qwen3 about 36T |
| Parameters (course material) | Llama 3 8B to 405B; DeepSeek-V3 671B total, about 37B active |

## Flows and diagrams

**Chain rule and generation.**

```mermaid
flowchart LR
  A["Context so far"] --> B["Model gives P(next token)<br/>over the vocabulary"]
  B -->|"greedy"| C["Take the most probable"]
  B -->|"sampling"| D["Draw by probability"]
  C --> E["Append to context"]
  D --> E
  E --> A
```

**BPE: learner then segmenter.**

```mermaid
flowchart TD
  A["Pre-tokenize into words<br/>count each word"] --> B["Start vocabulary<br/>unique characters or 256 bytes"]
  B --> C["Count adjacent pairs<br/>weighted by word count"]
  C --> D{"Best pair count<br/>at least min frequency?"}
  D -->|"yes"| E["Merge pair, add token,<br/>rewrite all words"]
  E --> F{"Vocabulary size<br/>reached?"}
  F -->|"no"| C
  F -->|"yes"| G["Output vocabulary<br/>+ ordered merges"]
  D -->|"no"| G
  G --> H["Segmenter: replay merges<br/>in order on new text"]
```

**Text to model input.**

```mermaid
flowchart LR
  A["fox jumps over dog"] --> B["IDs<br/>2, 3, 5, 1"]
  B --> C["Rows of E<br/>X is 4 x 3"]
  C --> D["Add p_i<br/>same length d"]
  D --> E["Input to<br/>first Transformer block"]
```

**Which tokens an input can use.**

```mermaid
flowchart TD
  A["Character never seen"] --> B{"Base symbols?"}
  B -->|"characters or words"| C["UNK token"]
  B -->|"256 bytes"| D["Spelled as byte tokens<br/>decodes back exactly"]
```

**Tokenizer and embedding timeline.**

```mermaid
flowchart LR
  A["1 Train tokenizer<br/>vocabulary + IDs fixed"] --> B["2 Train model<br/>E starts random, learned"]
  B --> C["3 Inference<br/>same tokenizer, rows by ID"]
```

## Compare and choose

| Token type | "unhappiness!" | Count | Verdict |
| --- | --- | --- | --- |
| Word | unhappiness, ! | 2 | OOV and duplicate forms (apology, apologise) |
| Subword | un, happi, ness, ! | 4 | Popular; every modern LLM |
| Character | u, n, h, a, p, p, i, n, e, s, s, ! | 12 | Research models (CANINE) |
| Byte | "Apple" is 5, "क" is 3 | by bytes | Vocabulary of 256; ByT5 |

| Task | Library | Gives you |
| --- | --- | --- |
| Train or extend a tokenizer | Hugging Face `tokenizers` | custom BPE or Unigram, own vocabulary size |
| Open-model pipeline | Hugging Face via `transformers` | the model's own tokenizer, chat templates |
| OpenAI API models | `tiktoken` | exact counting; encode and decode only |
| Claude or Gemini | their own APIs | token counting; cannot extend |

| Position scheme | Used in | How |
| --- | --- | --- |
| Sinusoidal | original Transformer | fixed sine and cosine, added to inputs |
| Learned | GPT-2, BERT | trainable table, one row per position, added |
| RoPE | Llama, Qwen, DeepSeek | rotates queries and keys inside attention |

| Embedding kind | Example | Property |
| --- | --- | --- |
| Static | word2vec, GloVe, an LLM's input table | one vector per token |
| Contextual | BERT-style output, hidden states | changes with the sentence |

| Family (text in) | Output | Classical tool (2019 to 2021) |
| --- | --- | --- |
| Generative | text | GPT-style |
| Embeddings | vector | BERT-style encoder |
| Classification | label | BERT plus a classification head |

| Transformer family | Sees | Generates | Typical job |
| --- | --- | --- | --- |
| Encoder-decoder | whole input, then output | yes | translation, summarisation |
| Encoder-only | both directions | no | classification, NER, embeddings |
| Decoder-only | earlier tokens only | yes | chat, writing, code (this course) |

| Stage | Key idea |
| --- | --- |
| n-gram | count the last n - 1 words |
| Neural LM | learned embeddings |
| RNN / LSTM | sequential memory |
| Transformer | attention (GPT, Llama, Qwen) |
| Hybrid | attention + Mamba (Jamba) |

## Traps and common mistakes

- Treating "most probable" as "right" → greedy is deterministic and repetitive; choose the decoding method on purpose.
- Reading probability 0 as "impossible" → in a bigram model it means "unseen" ("the bus stops on the sidewalk" scores 0).
- Counting training data in documents → count tokens.
- Using an LLM for everything → a BERT-style classifier may be cheaper and good enough; decide by budget, infrastructure and objective.
- Trusting a confident probability → the tiny model gave $P(\text{positive}) = 0.998$ for "i do not like jackie chan".
- Confusing the softmax classes → they are the vocabulary tokens; the context is the prompt; the vocabulary is not the corpus.
- Not recounting after each merge → $(p, u)$ falls from 17 to 12 once "ug" exists, so "un" (16) merges before "pu".
- Using another model's tokenizer → IDs point at the wrong embedding rows and special tokens differ.
- Expecting byte-level IDs to equal byte values → "A" is byte 65 but ID 32 in the chapter's run; IDs are opaque.
- Assuming subword means no `[UNK]` → unseen characters still map to `[UNK]` unless the base is bytes.
- Thinking the vocabulary size is a target → it is a ceiling; training stopped at 7 merges although 50 was allowed.
- Calling the embedding layer a multiplication → in code it is an index; one-hot times E is only the equivalent maths.
- Thinking the input embedding is contextual → row k is the same in every sentence; context enters through attention.
- Using the token ID as position → the ID is fixed by the vocabulary; position is where the token sits in this input.
- Writing "token embedding plus word embedding" → it is token embedding plus positional embedding.
- Thinking embeddings are precomputed per word and stored beside the tokenizer → the table is model weights learned during model training; only the prompt's rows are used.
- Mixing up API embeddings and the input table → an embedding model behind an API is its own network, with vectors from the end of its layers.
- Estimating cost in words → English 5 tokens, Hindi translation 14 tokens.

## Likely questions

<details>
<summary><strong>Q1.</strong> Compute $P(\text{sidewalk} \mid \text{the})$ and $P(\text{corner} \mid \text{the})$ from the bigram corpus.</summary>

"the" is followed by sidewalk twice, bus twice and corner once. So $2/5 = 0.4$ and $1/5 = 0.2$. The three probabilities $(0.4, 0.4, 0.2)$ sum to 1.

</details>

<details>
<summary><strong>Q2.</strong> What does "large" mean in LLM?</summary>

Billions of parameters, trillions of training tokens, and a long context window (2K for GPT-3 to 128K and more). Not merely the use of a Transformer.

</details>

<details>
<summary><strong>Q3.</strong> Why did the Transformer become popular?</summary>

Self-attention allows parallelisation: many tokens and inputs are processed together. Memory use is not the reason.

</details>

<details>
<summary><strong>Q4.</strong> Write sentiment classification as next-token prediction.</summary>

Context: "The sentiment of the sentence 'I like Jackie Chan' is:". Compare $P(\text{positive} \mid \text{context})$ with $P(\text{negative} \mid \text{context})$. The LM head scores every vocabulary token; there is no separate classifier.

</details>

<details>
<summary><strong>Q5.</strong> Run BPE on hug 10, pug 5, pun 12, bun 4, hugs 5. What are the first three merges?</summary>

$(u, g) = 10 + 5 + 5 = 20$ gives "ug". Recount: $(u, n) = 12 + 4 = 16$ gives "un". Then $(h, ug) = 10 + 5 = 15$ gives "hug". Final vocabulary: b, g, h, n, p, s, u, ug, un, hug.

</details>

<details>
<summary><strong>Q6.</strong> Segment "bug", "hugs" and "mug" with these merges.</summary>

bug becomes b, ug. hugs becomes hug, s. mug becomes `[UNK]`, ug, because "m" is not in the vocabulary. With a byte base, mug is m, ug.

</details>

<details>
<summary><strong>Q7.</strong> Change pun to 20. Which pair merges first?</summary>

$(p, u) = 5 + 20 = 25$ beats $(u, n) = 24$, $(u, g) = 20$, $(h, u) = 15$. It becomes "pu". Then $(pu, n) = 20$ wins and becomes "pun".

</details>

<details>
<summary><strong>Q8.</strong> Why does byte-level BPE never produce an unknown token?</summary>

The vocabulary starts with all 256 byte values, and any text is a sequence of bytes. Rare text costs more tokens, but it is never lost and decodes back exactly.

</details>

<details>
<summary><strong>Q9.</strong> What happens with min frequency 16 on the toy corpus, and why does the trainer stop below the vocabulary limit?</summary>

Only ug (20) and un (16) qualify: 2 merges. At 17 only ug; at 21 none. With no limit, training stopped after 7 merges although 50 was allowed, because every word was already one token.

</details>

<details>
<summary><strong>Q10.</strong> Which tokenizer tool for Llama 3, GPT and Claude?</summary>

Llama 3: its Hugging Face tokenizer, locally. GPT: `tiktoken` (counts, cannot train). Claude: its token-counting API.

</details>

<details>
<summary><strong>Q11.</strong> Why can the token ID not serve as the position?</summary>

The ID is fixed by the vocabulary (fox is 2 everywhere). Position varies by input: in "fox jumps over fox" both foxes have ID 2 but slots 0 and 3. Without position, attention treats the input as a set.

</details>

<details>
<summary><strong>Q12.</strong> Position 2, $d = 4$: compute the sinusoidal vector.</summary>

First pair, speed 1: $\sin 2 = 0.9093$, $\cos 2 = -0.4161$. Second pair, speed $1/100$: $\sin 0.02 = 0.02$, $\cos 0.02 = 0.9998$. The second pair turns 100 times more slowly, so its cosine is near 1.

</details>

<details>
<summary><strong>Q13.</strong> A learned position table has 8 rows and the prompt has 9 tokens. What happens?</summary>

Row 8 does not exist, so lookup raises `IndexError`. A sinusoidal formula can produce any position, but the model was only trained on the positions it saw.

</details>

<details>
<summary><strong>Q14.</strong> Is the token embedding the output of BPE, and is it created with the tokenizer?</summary>

No. BPE gives tokens and IDs. The embedding table is created and learned with the model; the tokenizer fixes only its shape (the vocabulary size). The same ID 7 starts as a different vector with a different seed.

</details>

## Code patterns

Chain rule with a bigram model:

```python
from collections import Counter, defaultdict

pair_counts = defaultdict(Counter)
for line in corpus:
    words = ["<s>"] + line.split() + ["</s>"]
    for prev, nxt in zip(words, words[1:]):
        pair_counts[prev][nxt] += 1


def p_next(prev, nxt):
    total = sum(pair_counts[prev].values())
    return pair_counts[prev][nxt] / total if total else 0.0
```

One BPE step: count pairs weighted by word frequency, then rewrite every word:

```python
def count_pairs(words):
    pairs = Counter()
    for word, freq in words.items():
        for a, b in zip(word, word[1:]):
            pairs[(a, b)] += freq
    return pairs


def merge(words, pair):
    merged = {}
    for word, freq in words.items():
        out, i = [], 0
        while i < len(word):
            if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
                out.append(word[i] + word[i + 1])
                i += 2
            else:
                out.append(word[i])
                i += 1
        merged[tuple(out)] = freq
    return merged
```

Sinusoidal positions added to token rows:

```python
def sinusoidal(n_positions, d):
    pos = torch.arange(n_positions).unsqueeze(1).float()
    i = torch.arange(0, d, 2).float()
    angle = pos / (10000 ** (i / d))
    pe = torch.zeros(n_positions, d)
    pe[:, 0::2] = torch.sin(angle)
    pe[:, 1::2] = torch.cos(angle)
    return pe


x = emb(ids) + sinusoidal(4, 4)
```

## Heading coverage

- Chapter 1: every H2 and H3 (30 seconds, words, idea, worked example, Language AI, probabilistic models, evolution, large, conditional generation, decoding, building blocks, model sizes, autoregressive and teacher forcing, four blocks and pipeline, Transformer LLM, code, lab, mistakes, practice, go deeper, check yourself, next) is covered in Chapter 1 above.
- Chapter 2: every H2 and H3, including the "mug" and two-hyperparameter subsections, is covered in Chapter 2 above.
- Chapter 3: every H2 and H3 (tokens to IDs, special tokens, IDs to embeddings, embedding space, static and contextual, embedding layer, matrix and lookup, N by D, questions, types, positional, token plus positional, more from course material, are all embeddings stored, ID as vector, static in older models, positional in detail) is covered in Chapter 3 above.
- Chapter 4: every question heading is covered in Chapter 4 above, including books and sources.
- Primer: parts 1 to 3 and each H3 are covered in the NLP primer section above.

## Read more

- [Introduction to LLMs and generative AI](/docs/bits/llm-for-gen-ai/session-1/intro-to-llms): chain rule, "large", conditional generation, decoding, building blocks.
- [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization): BPE by hand, byte-level BPE, SentencePiece, which library.
- [Token embeddings and positional encoding](/docs/bits/llm-for-gen-ai/session-1/embeddings): lookup table, static versus contextual, position schemes.
- [Questions and answers](/docs/bits/llm-for-gen-ai/session-1/questions): order of tokenizer, IDs and embeddings; rare words; API embeddings.
- [NLP primer](/docs/bits/llm-for-gen-ai/nlp-primer): the terms this session builds on.
