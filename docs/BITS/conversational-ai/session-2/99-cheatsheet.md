---
id: bits-conv-s2-cheatsheet
title: "Session 2 cheatsheet: tokens, transformers, generation and prompt structure"
sidebar_label: "Cheatsheet"
sidebar_position: 99
slug: /bits/conversational-ai/session-2/cheatsheet
description: "One-page revision sheet for session 2: tokenization and context windows, transformer architecture, generation and limits, prompt engineering and the prompt structure framework."
tags: [bits, cheatsheet]
---

**In one line.** An LLM is a tokenizer, a stack of transformer blocks and a language-modelling head that writes one token at a time; you steer it with prompts: an instruction, a persona, a tone, a fallback and an output format, without changing a weight.

## The session on one page

```mermaid
flowchart LR
  T0["1 Tokens and windows<br/>BPE, IDs, cost, context"] --> A["2 Transformer<br/>attention, encoder, decoder"] --> B["3 Generation<br/>next token, sampling"]
  B --> C["3 Building and limits<br/>pretrain, fine-tune, cut-off"]
  C --> D["4 Prompting<br/>basic, instruction, structure, first idea of in-context learning"]
```

- Plan announced for the block: Part I understanding LLMs (transformer, architectures, generation, pretraining and fine-tuning, limits); Part II prompting strategies; Part III structured outputs and response control; Part IV conversation design patterns. This session covers Part I and the start of Part II. The tokenization and context-window chapter comes first.
- Where the rest is: [Reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts), [Response control and structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs) and [Conversational design patterns](/docs/bits/conversational-ai/session-3/conversational-design-patterns).

## Key terms

| Term | Meaning in one line | Remember with |
| --- | --- | --- |
| Three layers of an LLM | Tokenizer, stack of transformer blocks, language-modelling head | Text, token IDs, vectors, next-token probabilities |
| Self attention | Each token looks at the other tokens of its own sequence | "bank" looks at "boat" and "river" |
| Cross attention | Decoder query looks at encoder key and value | Hindi "aam" attends to English "mangoes" |
| Query, key, value | What I look for, what I offer, what I hand over | Self: all from one sequence |
| Multi-head attention | Several heads in parallel, concatenated, times the output matrix | 64 wide, 4 heads, 16 each |
| Positional encoding | Position information added to the static embedding | Token 3 differs from token 4 |
| Add and norm | Residual connection then layer normalisation after each sub-layer | After attention and after feed-forward |
| Feed-forward network | Two linear layers with ReLU on each position | Sits after attention |
| Causal mask | Hides future tokens; cells above the diagonal blocked | "I" sees only "I" |
| Autoregressive | One token at a time, output fed back | Even a comma is a token |
| Encoder, decoder | Encoder understands (bidirectional), decoder generates (unidirectional) | BERT, GPT, T5 |
| Vocabulary | The full set of tokens the model knows | About 50,000 (a round example) |
| Greedy decoding | Always take the top token | Same sentence every run |
| Sampling | Weighted random draw | $0.7 \times 0.8 \times 0.6 = 0.336$ |
| Foundation (base) model | After pretraining only; completes text | Not yet an assistant |
| Fine-tuning, alignment | More training into classifier or assistant, then alignment | Weights updated again, then frozen |
| Parameters | The learned weights | $Q$, $K$, $V$, output matrices, feed-forward |
| Knowledge cut-off | Nothing known after training data ends | Weather needs an API |
| Hallucination | Fluent, confident, wrong | Trained for likely tokens, not facts |
| Context window | Tokens seen at once, shared by system, user, assistant | 200-token toy window |
| Prompt engineering | Designing input to steer output, no weight change | Immediate, cheap, any LLM |
| Instruction prompt | Instruction plus data | "Classify ..." plus "This is a great movie" |
| Structure framework | Persona, style and tone, error handling, content, output format | Financial analyst |
| In-context learning | Show input and output examples instead of describing the task | "Actions speak louder than words" |
| Chat template | Special tokens wrapping each message | User and end markers |
| Temperature | Reshapes all probabilities | $T = 0.5$ lifts the leader to 0.682 |
| top_p (nucleus) | Smallest top set whose cumulative probability reaches $p$ | $0.543 + 0.364 = 0.907$ reaches 0.9 |

## Chapter 1: Tokenization and context windows

### Key terms (chapter 1)

| Term | Meaning in one line | Remember with |
| --- | --- | --- |
| Token | Unit an LLM processes (character, subword, word) | `ug`, `hug` |
| Vocabulary | Unique tokens a model knows | 7 base, 10 after 3 merges |
| Corpus | Documents used for training, with repeats | `hug` appears 10 times |
| BPE | Merge most frequent adjacent pair | `u` + `g` becomes `ug` |
| Token ID | Number per token in the vocabulary | `un` is 9 in the toy |
| Static embedding | One fixed vector per token | Row of 4 numbers for `g` |
| Context window | Tokens seen at once, hidden included | 128K, 200K, 1M |
| Unknown token | Placeholder for unseen symbol | `[UNK]` for `m` |
| Input and output tokens | Priced differently | GPT-4o \$2.50 and \$10 per 1M |

### The three layers of an LLM

- Layer 1 tokenization; layer 2 stack of (decoder-only) transformers, 12, 36, 72 or 96 deep; layer 3 language-modelling head that predicts the next token.
- Flow: tokenize, static embeddings, stack makes contextual embeddings, head predicts next token.
- Correction: layer count differs per model; GPT-5 figure of 96 unchecked, so 12 to 96 is only a range.

### What tokenization is

- Breaking text into subword units; NLTK used one token per word; units are character, word, subword (most popular).
- BPE (GPT), SentencePiece (multilingual: Telugu, Tamil, Kannada, English), WordPiece (BERT). Every model has its own algorithm.

| Text (GPT-4, cl100k) | Tokens | Count |
| --- | --- | --- |
| Hello World | Hello, World | 2 |
| artificial intelligence | artificial, intelligence | 2 (not always) |
| GPT-4 | G, PT, -, 4 | 4 |
| Book a flight to NYC | Book, a, flight, to, NYC | 5 |

### Why tokenization matters

- Cost (output dearer than input), context limit counted in tokens (200K tokens about 150K words), latency (more tokens, slower), quality (domain terms).
- Key insight: every token costs money, latency and context space.

### Tokenizer demo: the same text across models

- "Artificial Intelligence." is 4 tokens on GPT-3.5 and GPT-4 Turbo (space belongs to the token, full stop is its own); 3 on Qwen 2.5 ("Art", "ificial", "Intelligence") and Microsoft Phi.
- IDs differ across models even where splits look alike: each has its own vocabulary and algorithm.

### Byte-pair encoding: why it sits in the middle

- Goldilocks zone: character level gives long sequences with little meaning; word level gives a huge vocabulary that fails on unknown words.
- Toy corpus (Hugging Face course): hug 10, pug 5, pun 12, bun 4, hugs 5; base vocabulary b, g, h, n, p, s, u = 7.
- Algorithm: count adjacent pairs, merge the most frequent, repeat to the target size; affixes and whole words emerge. Training starts from the normalised, pre-tokenized corpus.

#### Steps 1 to 4

- Step 1 counts weighted by frequency: `ug` 20 (10 + 5 + 5), `pu` 17, `un` 16, `hu` 15, `bu` 4, `gs` 5. Highest is `ug`.
- Step 2: merge `u`+`g`; vocabulary 8; corpus (h, ug) 10, (p, ug) 5, (p, u, n) 12, (b, u, n) 4, (h, ug, s) 5.
- Step 3: `un` 16 beats `h`+`ug` 15; merge `u`+`n`; vocabulary 9.
- Step 4: merge `h`+`ug` to `hug`; vocabulary 10; corpus (hug) 10, (p, ug) 5, (p, un) 12, (b, un) 4, (hug, s) 5. Rules in order: (u,g), (u,n), (h,ug).
- New words: split into characters, apply rules in learned order. bug = `b`, `ug`; mug = UNK, `ug`; thug = UNK, `hug`; unhug = `un`, `hug`; hug stays one token.
- Correction: vocabulary is fixed after training; byte-level BPE (GPT) starts from 256 bytes so nothing is unknown. GPT vocabulary about 50,000, so thousands of merges.

### From token to number: IDs and static embeddings

- Token IDs fetch static embeddings from the embedding matrix: shape vocabulary size by dimension ($10 \times 4$ toy; $50\,000 \times 4\,096$ in practice; small BERT 768).
- One-hot ($1 \times 10$) times matrix ($10 \times 4$) gives the row ($1 \times 4$). Word2Vec (skip-gram, CBOW) and GloVe give the static vectors.
- Then add positional embedding, pass to a BERT-like model for contextual embeddings. Static means fixed.

```mermaid
flowchart LR
A["Token"] --> B["Token ID"]
B --> C["One-hot 1 by 10"]
C -->|"times matrix 10 by 4"| D["Static embedding 1 by 4"]
D --> E["+ positional embedding"]
E --> F["Transformer: contextual"]
```

### The context window

- What the model sees at one time, in tokens: user text, system tokens, hidden tokens, chat template, re-sent history; the output also needs room.
- Lost in the middle (Liu et al.): models miss mid-context facts; revisited with RAG in later sessions.

#### The three snapshots

| Year | Windows |
| --- | --- |
| Early | GPT-3.5 (2022) 4K; GPT-4 (2023) 8K and 32K; Claude 2.1 200K |
| 2024 | GPT-4 Turbo 128K (about 96K words); Claude 3.5 Sonnet 200K (about 150K); Gemini 1.5 Pro 1M (about 750K); emerging 2M+ (about 1.5M) |
| 2025 | GPT-5 400K; Claude Sonnet 4 1M (beta); GPT-4.1 and Gemini 2.5 Pro 1M; Llama 4 Scout 10M |
| 2026 | Small models 128K to 256K; Claude Opus 5.5 and Sonnet 5 1M; GPT-6.1 and Gemini 3.1 Pro about 1M to 1.05M; Llama 4 Scout 10M still largest |

- Challenge: lost in the middle (fix: RAG, memory); advertised is not effective, accuracy drops before the limit (RULER, 2024; fix: RAG, compaction, prompt caching).
- 2026: flagships plateau near 1M; the race is how well the window is used, cost and latency. Use large windows, RAG, memory and context engineering together. Sources dated October 2026; verify.
- Correction: the Gemini model with 1M is Gemini 1.5 Pro, "1.4" was a slip.

### Token economics: a worked example

- Prices per 1M (2025): GPT-4o \$2.50 in, \$10 out; GPT-4o mini \$0.15 in, \$0.60 out. Check the current list.
- Scenario: 10 turns; spoken 5K input and 1K output per turn; slide 5K to 10K input per conversation (system prompt and history re-sent) and 1K output.
- Slide result: GPT-4o about \$0.02 to \$0.04 per conversation; mini about \$0.001 to \$0.002; 10,000 conversations a day on GPT-4o about \$225 to \$350.
- Routing and prompt optimisation can cut cost 10 to 20 times (Module 4).
- Correction: per-turn reading gives \$0.225 per conversation; the slide treats 5K to 10K input as the whole conversation.

### Rule-based chatbots still dominate because of cost

- Bank assistant on a portal is rule-based (lists options, re-KYC fixed answer); AI bots cost; unclear how many instances and conversations.
- Shopping and enterprise assistants: unclear, observe which models run behind; enterprise customers get LLMs, not the open public.
- Ollama avoids per-token fees but you carry hardware and operations (added for this site).

### The BPE notebook

- No model needed; GPT family and RoBERTa use BPE. Counts `ug` 20, `un` 16, `hu` 15; merges `ug`, `un`, `hug`; vocabulary 7 to 8, 9, 10.
- BPE is greedy and frequency-driven, ignores morphology; `un` merges before `hug`.
- Hugging Face part: vocabulary learned (target 200, notebook reports 149), sample tokens and IDs: "The" 45, "quick" 72, "fox" 70, "e" 10, "a" 6, `b` 7. Not run here; quoted from the notebook.

#### Token IDs and a repeated ID

- IDs follow vocabulary order: special tokens, then characters alphabetical, then merges. Not random.
- A repeated ID (7 appears twice for `b`) is fine: IDs are per token, not position. Two tokens sharing an ID would be a mistake.

#### Corpus versus vocabulary

- Corpus has repeats (repetition gives context); vocabulary is unique tokens. Toy counts are corpus counts.
- Next: [Transformer architecture](/docs/bits/conversational-ai/session-2/transformer-architecture).

### More from the course material

- `tiktoken` demo (text to tokens, counting, cost, model comparison) was described on a slide, code not provided; counting and cost reproduced offline.
- Open problems: multi-step reasoning (process reward models, tree-of-thought); cross-session memory (MemGPT, Titans); factual accuracy (attribution, RLHF, verification agents); long-horizon agents, 100-step tasks drift (GAIA, SWE-bench); safety at scale (Constitutional AI, RLAIF, interpretability); compute and energy (Mamba, QLoRA, mixture-of-experts).
- Takeaways: chatbots answer, assistants assist, agents manage workflows; success needs data grounding (RAG, fine-tuning) and autonomy; domain products (SAP Joule, Salesforce Einstein, Dynamics 365 agents, ServiceNow AI Agents, Amazon Q Business).

### Demos 1 to 4 (results)

- Demo 1: base vocabulary size 7; pair counts as above; merges 20, 16, 15; final corpus `hug` 10, `p ug` 5, `p un` 12, `b un` 4, `hug s` 5.
- Demo 2: `smug` gives `s`, `[UNK]`, `ug`; `hugs` is `hug` + `s`; IDs from 1 so `un` 9, `hug` 10, `unhug` is `[9, 10]`; one-hot for `g` extracts g's row.
- Demo 3: GPT-4o \$0.0225 at 5K and \$0.035 at 10K, so \$225 to \$350 a day; mini \$0.00135 to \$0.0021 (\$13.50 to \$21 a day); per-turn reading \$0.225; output is 4 times input; mini about 16.7 times cheaper at 10K input. List prices only.
- Demo 4: 500,000-token document fits only 1M and 10M windows (GPT-5 at 400K does not); with 500 system, 300 user, 200 reply, 4,000 reserved: 247 turns fit 128K, 391 fit 200K (assumed sizes); re-sent history input per turn 800 to 2,800, total billed 800 to 9,000. Fit does not say how well the window is used.

## Chapter 2: Transformer architecture

### The three layers of an LLM

- Layer 1 tokenizer; layer 2 stack of transformer blocks; layer 3 language-modelling head.

```mermaid
flowchart LR
  T["Text"] --> L1["Tokenizer"]
  L1 -->|"token IDs"| L2["Transformer blocks"]
  L2 -->|"contextual vectors"| L3["LM head"]
  L3 --> P["Probability of each<br/>vocabulary token"]
```

### Encoder and decoder

- A transformer generally has an encoder and a decoder; using both is not essential.
- Encoder purpose: understanding. Decoder purpose: generating.
- Embedding model uses only the encoder. Generative model uses only the decoder.
- A language model is defined by predicting the next token in a sequence.
- GPT (Generative Pre-trained Transformer) models have only decoders. Google T5 has both.

### Inside the stack

- Token IDs pick vectors from the embedding matrix; the static vector plus positional encoding goes into the layers.
- Each layer: multi-head self attention, add and norm, feed-forward, add and norm. Layers are stacked many times.
- Original model stacked 6; modern models far more. Safe claim: dozens of layers against 6 in 2017. The layer count of GPT-5 is not published or verified here.
- Output: softmax gives a probability distribution over the vocabulary.

| Part | What it does |
| --- | --- |
| Embeddings + positional encoding | IDs become dense vectors plus position |
| Multi-head self attention | Each token attends to all, in parallel heads |
| Add and norm | Residual, then layer norm |
| Feed-forward | Two linear layers with ReLU per position |
| $N$ stacked layers | Encoder and decoder each stack $N$ blocks ($N = 6$ originally) |
| Linear + softmax | Decoder output to vocabulary probabilities |

```mermaid
flowchart TB
  A["Token IDs"] --> B["Embedding lookup"] --> C["Add positional encoding"]
  C --> D["Multi-head self attention"] --> E["Add and norm"]
  E --> F["Feed-forward"] --> G["Add and norm"]
  G -->|"repeat N times"| D
  G -->|"after last layer"| H["Linear + softmax"]
```

- Reading the original figure: left is the encoder block, right the decoder block; the arrow from encoder into the decoder's second attention is cross attention.

### Self attention and cross attention

- Self attention is in both encoder and decoder; a decoder-only model has self attention only.
- Encoder-decoder models (such as machine translation) also have cross attention.
- Self attention example: "The boat drifted to the bank of the river." "Bank" is ambiguous (institution or riverbank); the surrounding words settle it. Query, key and value are generated in both encoder and decoder.
- Cross attention example: translating "I love mangoes" into Hindi. Query from the decoder producing the Hindi word; key and value from the encoder that read the English. While generating "aam" in "Mujhe aam pasand hain", the decoder focuses on "mangoes".

| Mechanism | Used in | Query from | Key, value from |
| --- | --- | --- | --- |
| Self attention | Encoder and decoder | Same sequence | Same sequence |
| Cross attention | Decoder of encoder-decoder | Decoder states | Encoder output |

```mermaid
sequenceDiagram
  participant E as Encoder
  participant D as Decoder
  E->>E: Self attention over the English
  E-->>D: Encoder output (keys, values)
  D->>E: Query: which English word matters now?
  E-->>D: "mangoes"
  D->>D: Generate "aam"
```

### Multi-head attention

- Useful for understanding the context of a word; there are several heads (12, 24 and so on), each with its own query, key and value.
- Dimensions: width $64$, $4$ heads, $64 / 4 = 16$, so 4 query, 4 key, 4 value matrices; each head works on width $16$.
- Heads run in parallel with learned projections; one may capture syntax, one semantics, one subject-verb-object links.
- Head outputs are concatenated, then multiplied by the output matrix. Four matrices (query, key, value, output) hold learnable parameters, updated in training.
- Correction: each per-head matrix is $64 \times 16$, not $16 \times 16$; $4 \times 16$ concatenates back to $64$; the output matrix maps $64$ to $64$.

```mermaid
flowchart TB
  X["Input width 64"] --> H1["Head 1 width 16"]
  X --> H2["Head 2 width 16"]
  X --> H3["Head 3 width 16"]
  X --> H4["Head 4 width 16"]
  H1 --> C["Concatenate 4 x 16 = 64"]
  H2 --> C
  H3 --> C
  H4 --> C
  C --> O["Output matrix, width 64"]
```

### Seeing a transformer work: an interactive visualiser

- A website from researchers at the Georgia Institute of Technology (not Stanford); it explains each step and is worth opening.
- "Bank" has one token ID and a static embedding; contextual learning decides riverbank or financial bank.
- Model shown: GPT-2 small, decoder-only. "artificial intelligence is transforming the field" gives next word "of", then "medicine".
- Token embedding (static) is added to the position embedding. GPT-2 has 12 layers and 12 heads per layer.
- Inside one head: $Q$ dot $K^{T}$, divide by $\sqrt{d}$, add mask (generative model), softmax, multiply by V, multiply by output matrix.
- Response control at the end: temperature (1 or 2 changes distribution); top K ($K = 5$ lists 5 words; $K = 1$ gives the top word 100 per cent; $K = 7$ keeps seven); top P (cumulative probability stays within the value, for example 0.5).
- Generate button keeps adding the next word, running the whole transformer for each; chat tools hide this. Illustration accepts up to 12 words and a few example sentences only.
- Q: is conversational AI research saturated? No. Material draws on many recent papers; read publications, then form your own idea. Keep up with mailing lists (Stanford, deeplearning.ai) and Google Scholar alerts.
- Q: which earlier subjects? Loss and training topics, and the query, key, value, output matrices, are assumed from earlier courses; use the visualiser, then your deep-learning notes.

### Decoders are autoregressive and masked

- A decoder is always unidirectional (masks the future) and autoregressive (one token at a time, never a paragraph or table at once; even commas and full stops).
- Masked self attention is the base of autoregression. The encoder is always bidirectional.
- "I love cats": an encoder sees all tokens at once; in a decoder "I" sees only "I", "love" sees "I" and "love"; cells above the diagonal are blocked.
- Decoder output is next-token probabilities; best for generation, chat and code.

| | Encoder | Decoder |
| --- | --- | --- |
| Direction | Bidirectional | Unidirectional, causal mask |
| Processing | Parallel, all tokens | One token at a time |
| Attention | Self attention with positions | Masked self; cross in encoder-decoder |
| Output | Contextual embeddings | Next-token probabilities |
| Best for | Classification, NER, embeddings | Generation, chat, code |

### The three transformer architectures

- Most of this course uses decoder-only (GPT-4o, Claude and others). Use the architecture the task needs; encoder-decoder for everything wastes resources.

| | Encoder-only | Decoder-only | Encoder-decoder |
| --- | --- | --- | --- |
| Strength | Bidirectional context | Autoregressive generation | Encoder reads, decoder generates via cross attention |
| Uses | Sentiment, NER, extractive QA, classification, semantic search | Generation, chatbots, code, few-shot, instruction following, tool use | Translation, summarisation, text-to-text, generative QA, data-to-text |
| Models | BERT, RoBERTa, DeBERTa, DistilBERT | GPT-4o, Claude, Llama 3, Mistral, Gemini | T5, FLAN-T5, BART, mT5, PEGASUS |

### Choosing an architecture by task

| Task | Encoder-only | Decoder-only | Encoder-decoder |
| --- | --- | --- | --- |
| Sentiment analysis | Best | Possible | Overkill |
| Text generation | No | Best | Possible |
| Machine translation | No | Suboptimal | Best (cross attention aligns) |
| Named entity recognition | Best | Inefficient | Overkill |
| Conversational AI | No | Best | Less common |
| Summarisation | No | Modern | Traditional |
| Semantic search | Best | Possible | Overkill |
| Code generation | No | Best | Possible |

```mermaid
flowchart TB
  S["What does the task need?"] --> Q1["Generate new text?"]
  Q1 -->|"no: label, extract, embed"| ENC["Encoder-only"]
  Q1 -->|"yes: sequence to sequence"| ED["Encoder-decoder"]
  Q1 -->|"yes: chat, code, completion"| DEC["Decoder-only"]
```

### More from the course material and the three demos

- Add and norm is residual plus layer norm; feed-forward is two linear layers with ReLU. Sources: Vaswani 2017 (transformer), Devlin 2019 (BERT), Brown 2020 (GPT-3), Raffel 2020 (T5).
- Demo, self attention by hand (toy vectors I $(1, 0)$, love $(0, 1)$, cats $(1, 1)$, too $(0.5, 0.5)$, $Q = K = V$): row "I" scores $1, 0, 1, 0.5$; scaled by $1.414$ gives $0.707, 0, 0.707, 0.354$; exponentials $2.028, 1, 2.028, 1.425$ sum to $6.481$; weights $0.313, 0.154, 0.313, 0.220$; new vector $(0.736, 0.577)$. Every row sums to 1; "too" attends most to "cats" (0.322), new vector $(0.661, 0.661)$.
- Demo, causal mask: row "I" is (1, 0, 0, 0); "love" is (0.33, 0.67, 0, 0); above-diagonal is 0; last row 0.226, 0.226, 0.322, 0.226. Changing only the last token leaves the first three outputs unchanged (False) and changes the fourth (True).
- Demo, multi-head with random seeded weights: width 8, 2 heads of 4; token 0 weight rows 0.384, 0.126, 0.389, 0.101 against 0.348, 0.064, 0.311, 0.278; four $8 \times 8$ matrices give 256 parameters. Differences carry no meaning with random weights.

## Chapter 3: Generation, training and limits

### How an LLM generates a response

- Query "Why are flamingos pink?" is tokenised ("Why", "are", "flamingo", "s", "pink", "?"); no morphological analysis, the tokeniser just cuts text.
- Tokens go through the transformer stack and LM head, which gives a probability to every vocabulary token (50,000 tokens gives 50,000 probabilities); "from" has the highest and is the output.
- The chosen token is appended and the model runs again (autoregressive). Diagram source: Hands-On Large Language Models (Alammar, Grootendorst).

```mermaid
flowchart LR
  Q["Query"] --> TK["Tokenise"]
  TK --> M["Transformer stack + LM head"]
  M --> PR["Probability for every token"]
  PR --> SP["Sampling strategy picks one"]
  SP -->|"append to input"| TK
```

### Sampling strategies

- Greedy: highest-probability token (simplest). Random sampling: weighted draw. Top-k and top-p: restrict the pool first.
- Correction: greedy takes the single best token; top-k keeps the k best; top-p keeps the smallest set reaching p; both then sample from what is left; temperature reshapes probabilities before any of this.

### Building an LLM: three stages

- Stage 1: prepare data and implement the architecture (data preparation and sampling, attention). Stage 2: pretrain on unlabelled text, giving a foundation (base) model. Stage 3: fine-tune (post-training).
- Fine-tuning builds a classifier (labelled dataset) or a personal assistant (instruction dataset). Multimodal is possible; this course is text only.

```mermaid
flowchart LR
  S1["Stage 1 data + architecture"] --> S2["Stage 2 pretrain"]
  S2 --> FM["Foundation model"] --> S3["Stage 3 fine-tune"]
  S3 -->|"labelled classes"| CL["Classifier"]
  S3 -->|"instruction dataset"| PA["Assistant"]
```

### What pretraining updates

- Pretraining updates all parameters: $Q$, $K$, $V$ and output matrices and the feed-forward network. Then they are frozen. Fine-tuning updates them again, then frozen again.
- The model only knows its training data; it cannot reach, for example, your Excel environment.

### From pretraining to capabilities

- Data: crawled internet text, books, Wikipedia, research articles; trillions of words; curated, deduplicated, filtered before pretraining.
- Foundation models only complete text (text completion, few-shot). Fine-tuning on labelled data adds classification, summarisation, translation, assistant skills.
- Life of an LLM: pretraining, fine-tuning, alignment (reinforcement-style training, many algorithms). Added: usually RLHF or similar; only named in the lecture.

```mermaid
flowchart LR
  W["Web, books, Wikipedia, papers"] --> PP["Curate, deduplicate, filter"]
  PP --> PT["Pretraining"] --> FM["Foundation model"]
  LD["Labelled dataset"] --> FT["Fine-tuning"]
  FM --> FT --> AL["Alignment"] --> FIN["Frozen model"]
```

### Limitations of LLMs

#### ChatGPT then and now

- 2022: confident wrong answers, even simple maths; no outside world, no calculator (hallucination).
- Now far better thanks to training, augmentation, tools and APIs, and memory.

#### Hallucination, knowledge cut-off

- Hallucination: fluent, confident, wrong or unsupported answer. Knowledge cut-off: nothing after training data ends; weights frozen.

#### The scholar in a closed room

- A bright student in a closed room with no books, phone or laptop answers only from what he learned. That is the cut-off.
- Temperature today (Bangalore, Delhi) comes from a weather API, not the weights: give the scholar a phone or laptop. Mitigation: give it hands, meaning retrieval and tool calls.

```mermaid
sequenceDiagram
  participant U as User
  participant M as LLM frozen
  participant W as Weather API
  U->>M: Temperature today?
  M->>W: Tool call
  W-->>M: Current temperature
  M-->>U: Answer from tool result
```

#### Context window, inconsistent outputs, prompt injection, mitigations

- Context window: where the LLM sees data at once. Too small cannot hold detail; very large can still lose detail in the middle. Handled by memory management (later session).
- Inconsistent outputs: same prompt, different answers or formats; better now but wording changes.
- Prompt injection: protect the LLM from it; also control output so it does not answer every query.
- One mitigation per session across the course. Correction: hallucination is not caused by frozen weights; it comes from training for likely tokens, not for fact checks. Retrieval and tools reduce it, never remove it.

| Limitation | Meaning | Mitigation |
| --- | --- | --- |
| Hallucination | Fluent but false | Ground with RAG; validate |
| Knowledge cut-off | Nothing after training | Retrieval and tool calls |
| Context-window limits | Finite tokens; "lost in the middle" | Summarise history; retrieve chunks |
| Inconsistent outputs | Different answers or formats | Lower temperature; structured outputs; schema validation |
| Prompt injection | Malicious input overrides instructions | Separate instructions from data; filter inputs; least-privilege tools |

- Sources on slide: Ji 2023, Liu 2024, Greshake 2023; build figures from Raschka 2024.

### Part 2 begins: prompting strategies

- Prompting: the query or instructions steering the LLM to the desired output without changing weights. Weight updates happen only with training or fine-tuning.

```mermaid
flowchart LR
  D["Dataset"] --> U["Weights updated"]
  Q["Query"] --> F["Frozen model"] --> R["Response"]
```

### Demos (offline stand-ins, not a real model)

- Bigram demo: greedy always gives "why are flamingos pink ?"; sampled seeds 0 to 4 differ. Over 1000 samples the top sentence appears 329 times (hand value $0.7 \times 0.8 \times 0.6 = 0.336$); "why are birds pink from ?" 53 times ($0.3 \times 0.5 \times 0.4 = 0.06$, so about 60).
- Sampling demo with scores from 3.0, the 2.6, TV 0.8, bike 0.2: T 1.0 gives from 0.543, the 0.364, TV 0.060, bike 0.033; T 0.5 leader 0.682; T 2.0 leader 0.417, bike 0.103; top-k 2 gives 0.599 and 0.401; top-p 0.9 keeps the same two ($0.543 + 0.364 = 0.907$); 1000 draws give from 587, the 413.

## Chapter 4: Prompting techniques

### Prompt engineering

- Designing input to get the desired output. Why: immediate (no retraining), works with any LLM, low cost. Challenges: need to know how to prompt; needs experiments; may not transfer across tasks or models; bounded by model ability.
- Levers: clear instructions, context, output format, few-shot examples, step-by-step reasoning. No weight update.

### Basic prompting

- "The sky is" has no instruction; the model completes the text ("blue"). An LLM is a text-prediction machine. A prompt can be a few words, a question, statement or instruction.

### Instruction-based prompting

- Instruction ("classify the text into negative or positive") plus data ("This is a great movie"); output states the sentiment. Instruction = what to do; data = what to apply it to.

### Prompt structure framework

- A standard recipe: who to behave as, how to respond, what information to use, what to do when it cannot answer, what format. Goal: clarity, consistency, control; without it hallucination and unpredictable output.

| Part | What it sets |
| --- | --- |
| Priming (persona) | Role, for example research assistant, storyteller, summariser, experienced ML architect, Python coder |
| Style and tone | Language level; for a five-year-old use simple, soft, funny words |
| Error handling | Decline out-of-scope; "I do not have the information about that." |
| Content | Query, examples, data, static or dynamic |
| Output format | Paragraph, bullets, table, or JSON for another component |

- Financial analyst example: priming "financial analyst for quarterly earnings reports of technology companies"; plain, jargon-free, formal tone; decline unrelated requests; format "Summary: ..."; content "Summarise Apple's Q3 2024 earnings and its significance."

```mermaid
flowchart LR
  P["Priming"] --> F["Final prompt"]
  T["Style and tone"] --> F
  E["Error handling"] --> F
  O["Output format"] --> F
  C["Content"] --> F
  F --> L["LLM"]
```

### In-context learning (first idea)

- "Actions speak louder than words": show input and output pairs rather than describe the task. Zero-shot is the basic case; one-shot and few-shot continue in [Reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts).
- Q: a rule-based chatbot gives a general answer on "call drop": pattern matching has no fallback; a persona, fallback rule and format prompt handles out-of-pattern questions (not answered in the class; this is an addition).

### Hands-on notebook: prompting with Phi-3

- Needs a GPU; outputs quoted are saved notebook outputs, not re-run. Sampling is on, so runs differ.
- Loading: Phi-3-mini-4k-instruct, `return_full_text=False` (new text only), `max_new_tokens=500` (length cap), `do_sample=True` (variation).
- First prompt and chat template: joke about chickens; template wraps messages in the user marker, end marker, endoftext marker. `temperature=0.9, num_return_sequences=3` and `top_p=0.9, num_return_sequences=3` give three different jokes.
- Complex prompt: persona + instruction + context + data_format + audience + tone + data. With the placeholder `MY TEXT TO SUMMARIZE` the model asked for the text (good). Prompt is 631 characters and 100 words; context 21 words and format 20 words are longest; tone and data 7 each, the shortest.
- In-context learning: "Gigamuru" example then "screeg"; the model used the made-up verb correctly (one-shot).
- Chain prompting: step 1 name and slogan (ConvoBot Pro); step 2 sales pitch using the earlier answer in an f-string.
- Chain-of-thought and zero-shot chain-of-thought (cafeteria answer $23 - 20 = 3$, $3 + 6 = 9$) and the one-prompt tree-of-thought are explained in [Reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts).
- Output verification (see [Response control and structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs)): zero-shot RPG JSON gives chatty text and invented fields; format template (keys `description`, `name`, `armor`, `weapon`, "only use this format") gives exactly those four keys.

### Next

- Next: [Reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts).

## Formulas and numbers to remember

$$
\begin{aligned}
\text{weights} &= \operatorname{softmax}\!\left(QK^{T} / \sqrt{d}\right) \\
\text{output} &= \text{weights} \times V \\
\text{width}\ \text{per}\ \text{head} &= \text{model}\ \text{width} / \text{heads} \\
p(T) &= \operatorname{softmax}(\log p / T) \\
\text{nucleus} &= \text{smallest}\ \text{top}\ \text{set}\ \text{whose}\ \text{cumulative}\ \text{probability} \ge p\ \text{then}\ \text{divide}\ \text{by}\ \text{its}\ \text{total} \\
\text{turns}\ \text{that}\ \text{fit} &= \left\lfloor (\text{window} - \text{fixed}\ \text{part}) / (\text{tokens}\ \text{per}\ \text{turn}) \right\rfloor
\end{aligned}
$$

- In words: score every pair, scale, softmax, blend values; heads split the width and rejoin; temperature divides log-probabilities; top_p stops at the first running total reaching $p$ and renormalises; the window is a shared budget.
- Examples: weights $0.313, 0.154, 0.313, 0.220$; $64 / 4 = 16$; leader 0.682 at $T = 0.5$; `top_p` 0.9 keeps two tokens ($0.543 + 0.364 = 0.907$).

$$
\text{cost} = (\text{input}\ \text{tokens} / 1\,000\,000) \times \text{price}_\text{input} + (\text{output}\ \text{tokens} / 1\,000\,000) \times \text{price}_\text{output}
$$

In words: tokens are priced per million, input and output separately.

- Worked example: GPT-4o, 5,000 in and 1,000 out is $0.0125 + 0.01 = \char36 0.0225$; 10 turns is $\char36 0.225$.

$$
\text{embedding}\ \text{row} = \text{one-hot}\ (1 \times V) \cdot M\ (V \times d)
$$

In words: a one-hot product picks one row. Toy: $1 \times 10$ times $10 \times 4$ gives $1 \times 4$.

$$
\text{prompt}\ \text{tokens} + \text{reserved}\ \text{output} \le \text{window}
$$

In words: the answer uses the window too. A 500,000-token document does not fit GPT-5 at 400K.

$$
\text{words} \approx 0.75 \times \text{tokens}
$$

In words: 128K tokens is about 96K words.

| Number | Value |
| --- | --- |
| Original transformer layers | 6 |
| GPT-2 small | 12 layers, 12 heads |
| Flamingo scores | T 0.5: 0.682; T 1.0: 0.543; T 2.0: 0.417 |
| Top-k 2 | 0.599, 0.401 |
| Chain $0.7 \times 0.8 \times 0.6$ | 0.336 (329 of 1000) |
| Notebook prompt | 631 characters, 100 words |
| Context window demo | 247 turns fit 128K, 391 fit 200K (assumed sizes) |
| BPE toy | `ug` 20, `pu` 17, `un` 16, `hu` 15; vocabulary 7, 8, 9, 10 |
| Prices per 1M | GPT-4o \$2.50 and \$10; mini \$0.15 and \$0.60 |

## Compare and choose

| Tokenizer | Used by |
| --- | --- |
| BPE | GPT, RoBERTa |
| WordPiece | BERT |
| SentencePiece | Multilingual models |

| Choice | Pick |
| --- | --- |
| Understand text | Encoder |
| Generate text | Decoder |
| Translate | Encoder-decoder |

## Traps and common mistakes

- Thinking the model writes a whole answer at once → one token at a time.
- Using encoder-decoder for everything → pick by task.
- Thinking "bank" has one fixed meaning inside → attention makes it contextual.
- Mixing up where $Q$, $K$, $V$ come from → self: one sequence; cross: query decoder, key and value encoder.
- Letting a decoder see the future → the causal mask keeps training fair.
- Thinking the model looks facts up → frozen weights; add retrieval or tools.
- Expecting identical answers → sample less (low temperature or greedy).
- Treating a base model as an assistant → fine-tuning and alignment.
- Calling prompting training → no weights change.
- Assuming a bigger window solves memory → summarise, retrieve.
- Treating a prompt as a question only, or leaving out the fallback → add instruction, data, decline rule.
- Describing when an example would do → show examples in the same format wanted back.
- Leaving placeholder text in data → fill it before judging.
- Assuming the window holds only the chat → system and hidden prompts count; input and output priced separately.
- "Count words as tokens" → use the model's tokenizer.
- "Symbols join the vocabulary at run time" → fixed after training.
- "Repeated ID is an error" → IDs are per token.
- "Price only the latest message" → history is re-sent.
- "Bigger window is better use" → advertised is not effective.

## Likely questions

<details>
<summary><strong>Q1.</strong> Name the three layers of an LLM.</summary>

Tokenizer, transformer blocks, language-modelling head.

</details>

<details>
<summary><strong>Q2.</strong> Where do $Q$, $K$, $V$ come from in self and cross attention?</summary>

Self: one sequence. Cross: query from decoder, key and value from encoder.

</details>

<details>
<summary><strong>Q3.</strong> Why a causal mask?</summary>

The decoder must predict the next token without seeing it; future cells get minus infinity before softmax and weight 0.

</details>

<details>
<summary><strong>Q4.</strong> Width 64, 4 heads?</summary>

16 per head; concatenate to 64; multiply by the output matrix.

</details>

<details>
<summary><strong>Q5.</strong> Why can an LLM not give today's temperature?</summary>

Frozen weights; a tool such as a weather API supplies it.

</details>

<details>
<summary><strong>Q6.</strong> List limitations and mitigations.</summary>

Hallucination (RAG, validate), cut-off (tools), context limits (summarise, retrieve), inconsistency (low temperature, schema), prompt injection (separate instructions and data, filters, least privilege).

</details>

<details>
<summary><strong>Q7.</strong> top_p 0.8 on 0.45, 0.25, 0.15, 0.08, 0.05, 0.02?</summary>

Keeps three tokens (0.85 reached); first becomes 0.529.

</details>

<details>
<summary><strong>Q8.</strong> Five parts of the structure framework?</summary>

Priming, style and tone, error handling, content, output format.

</details>

<details>
<summary><strong>Q9.</strong> Why is `ug` first and how is "unhug" split?</summary>

`ug` is 20 against `pu` 17. Rules in order give `un` + `hug`.

</details>

<details>
<summary><strong>Q10.</strong> Cost of 10 GPT-4o turns at 5K in and 1K out?</summary>

\$0.0225 a turn, \$0.225 in all.

</details>

## Code patterns

```python
import math

probs = [0.45, 0.25, 0.15, 0.08, 0.05, 0.02]

def with_temperature(p, t):
    scaled = [math.exp(math.log(x) / t) for x in p]
    total = sum(scaled)
    return [s / total for s in scaled]

def nucleus(p, top_p):
    order = sorted(range(len(p)), key=lambda i: -p[i])
    kept, running = [], 0.0
    for i in order:
        kept.append(i)
        running += p[i]
        if running >= top_p:
            break
    mass = sum(p[i] for i in kept)
    return {i: p[i] / mass for i in kept}
```

```python
import numpy as np

def softmax(rows):
    shifted = rows - rows.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)

scaled = X @ X.T / np.sqrt(d)
mask = np.triu(np.ones((n, n), dtype=bool), k=1)
weights = softmax(np.where(mask, -np.inf, scaled))
```

BPE pair counting and merging (chapter 1).

```python
def get_pair_counts(word_freqs):
    counts = defaultdict(int)
    for word, freq in word_freqs.items():
        for i in range(len(word) - 1):
            counts[(word[i], word[i + 1])] += freq
    return counts


def merge_pair(pair, word_freqs):
    a, b = pair
    out = {}
    for word, freq in word_freqs.items():
        new, i = [], 0
        while i < len(word):
            if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                new.append(a + b)
                i += 2
            else:
                new.append(word[i])
                i += 1
        out[tuple(new)] = freq
    return out
```

## Read more

- [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows): BPE, token IDs and embeddings, windows, costs.
- [Transformer architecture](/docs/bits/conversational-ai/session-2/transformer-architecture): three layers, attention types, multi-head widths, causal mask, choosing an architecture.
- [Generation, training and limits](/docs/bits/conversational-ai/session-2/generation-training-and-limits): generation loop, sampling, build stages, limitations and mitigations.
- [Prompting techniques](/docs/bits/conversational-ai/session-2/prompting-techniques): prompt engineering, basic and instruction prompts, the structure framework, the first idea of in-context learning, the notebook.
- Next class meeting: [Reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts).
