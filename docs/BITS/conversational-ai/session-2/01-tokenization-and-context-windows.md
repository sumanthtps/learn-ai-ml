---
id: bits-conv-s1-tokenization
title: "NLP foundations: tokenization and context windows"
sidebar_label: "1 · Tokenization and context windows"
sidebar_position: 1
slug: /bits/conversational-ai/session-2/tokenization-and-context-windows
description: "Subword tokens, byte-pair encoding worked by hand, token IDs and embeddings, tokens as cost, and how context windows grew."
tags: [bits, conversational-ai]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** An LLM never sees words: it sees subword tokens, each with a numeric ID, and every token costs money, time and room in the context window.

:::tip Before you start
- Session 1 should be done, and [Before you start](/docs/bits/conversational-ai/session-2/before-you-start) covers the small background ideas used here. For a deeper treatment of the same topic, see the related notes on [tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization) and [embeddings](/docs/bits/llm-for-gen-ai/session-1/embeddings).
- Reading time: about 30 minutes, plus 10 minutes to run the four demos.
- After this chapter you can run byte-pair encoding (BPE) by hand on a small corpus, tokenize a new word with the learned rules, turn a token into an embedding row, estimate the cost of a conversation, and check whether a prompt fits a context window.
:::

## In brief

- **Three layers**: every LLM is a tokenization layer, a stack of transformer layers, and a language-modelling head that predicts the next token.
- **Token**: a subword piece, not a word. "Artificial intelligence" can be two tokens or four, depending on the model.
- **BPE**: start from characters, count adjacent pairs, merge the most frequent pair, repeat until the vocabulary is as large as you want.
- **Cost**: like paying a taxi by the kilometre, you pay per token, and output tokens cost more than input tokens.
- **Context window**: the number of tokens the model can see at once. It has grown from 4K to about 1M, but a big window does not mean the model uses all of it well.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Token | The unit an LLM processes: a character, a subword or a whole word | `ug`, `hug`, ` Intelligence` |
| Vocabulary | The collection of unique tokens a model knows | 7 characters at the start, 10 tokens after 3 merges |
| Corpus | The collection of documents used for training, with repeats | `hug` appears 10 times |
| BPE (byte-pair encoding) | Learn merges of the most frequent adjacent pair | `u` + `g` becomes `ug` |
| Token ID | The number given to each token in the vocabulary | `un` is 9 in the toy vocabulary |
| Static embedding | One fixed vector per token, looked up from a matrix | A row of 4 numbers for `g` |
| Context window | The tokens the model can see at one time, including hidden ones | 128K, 200K, 1M |
| Unknown token | A placeholder for a symbol not in the vocabulary | `[UNK]` for `m` |
| Input and output tokens | What you send and what the model generates, priced differently | \$2.50 and \$10 per 1M for GPT-4o |

## The three layers of an LLM

- **Where we are**: the NLP foundations start here.
- **High-level architecture**: when you look at any LLM, there are three layers.
- **Layer 1, tokenization**: the first layer is always a tokenization layer.
- **Layer 2, a stack of transformers**: in a GPT this is a stack of decoder-only transformer layers.
  - The stack can be 12, 36, 72 or 96 layers deep.
  - GPT-5 was quoted as having 96 layers.
- **Layer 3, the language-modelling head**: this is the third layer.
- **The flow**: you give an input, a sentence or a paragraph.
  - It gets tokenized.
  - The tokens, which are static embeddings, go into the stack of transformers.
  - The stack turns them into contextual embeddings.
  - Those go to the LLM head, which predicts the next token in the sequence.
- **So**: the basic LLM architecture is three layers.

```mermaid
flowchart LR
  T["Text input"] --> L1["Layer 1<br/>Tokenization"]
  L1 -->|"static embeddings"| L2["Layer 2<br/>Stack of transformers"]
  L2 -->|"contextual embeddings"| L3["Layer 3<br/>Language-modelling head"]
  L3 --> N["Next token"]
```

**Figure: the three layers.** Tokens go in, contextual meaning comes out of the stack, and the head picks the next token.

:::note Correction
The number of transformer layers differs from model to model, and the figure quoted for GPT-5 was not checked for this site. Treat 12 to 96 as an indicative range, not a fact about one model.
:::

## What tokenization is

- **The first layer is tokenization**: we should know exactly what it is.
- **Different kinds exist**: the most popular one is subword tokenization, and the algorithm we study is byte-pair encoding. We also meet the context window.
- **Every model has its own tokenization algorithm.**
- **Definition**: tokenization is breaking text into subword units.
- **Compare with NLTK**: with NLTK you did tokenization where every word was one token.
- **A reader would ask: is every word a token in the LLMs we use today?**
  - No. Breaking the text into words is also tokenization, but that is the conventional NLP way.
  - For LLMs we break words into subwords, and that is exactly what is called a token.
- **Units of tokenization**: character, word and subword. The most popular is subword.
- **Algorithms**:
  - BPE (byte-pair encoding) is used by the GPTs.
  - SentencePiece is used by multilingual models, for example when you mix Telugu, Tamil, Kannada and English.
  - WordPiece is the BERT algorithm.

<Infographic src="/img/bits-conv/s1-tokens-foundation.png" alt="Slide table of example texts with their tokens and counts, beside four reasons tokenization matters: cost, context window, latency and quality" caption="Left: the examples. Right: why it matters." />

- **Reading the figure**: the left table shows how text splits and how many tokens it makes, and the right panel lists cost, context window, latency and quality as the four reasons tokens matter.

| Text | Tokens | Count |
| --- | --- | --- |
| "Hello World" | Hello, World | 2 |
| "artificial intelligence" | artificial, intelligence | 2 |
| "GPT-4" | G, PT, -, 4 | 4 |
| "Book a flight to NYC" | Book, a, flight, to, NYC | 5 |

- **Hello world**: it splits into two words, so it is 2 tokens.
- **Artificial intelligence**: artificial is one token and intelligence is another. Actually, this is not always the case, as the tokenizer page shows below.
- **GPT-4**: G is one token, PT is another, the hyphen is one and four is one. You might wonder why one small word splits into 4 tokens.
- **Book a flight to NYC**: 5 tokens.
- **Slide note**: these splits are for the GPT-4 (cl100k) tokenizer.

## Why tokenization matters

- **Everything is a cost**: look at how much the input tokens cost and how much the output tokens cost.
- **Input and output are priced differently**: output tokens are more costly than input tokens.
- **Conversation economics**: API pricing is per token, so token counts decide the economics of a conversation.
- **Context window limits**: the limit is counted in tokens. All the proprietary models have windows of 2 million tokens and above in some cases.
  - **Rule of thumb**: 200K tokens is about 150K words.
- **Latency**: more tokens means a slower response, and more tokens in the window also raises latency.
- **Quality**: tokenization affects how domain-specific terms are understood.
- **Key insight**: every token costs money, latency and context space.

## Tokenizer demo: the same text across models

- **A visualisation**: a web tokenizer page shows how tokenization works across many models. You type a message and pick a model from the list at the top.
- **GPT-3.5 Turbo and GPT-4 Turbo**: "Artificial Intelligence." splits into four tokens.
  - The colours show the four tokens.
  - A space is part of a token: the token is the space plus "Intelligence".
  - The full stop at the end is its own token.
- **Qwen 2.5**: the same text gives three tokens. "Art" is one token, "ificial" is another and "Intelligence" is another. Every token has its own ID.
- **Microsoft Phi**: also three tokens, and the token IDs differ from the other models. The IDs shown for "Art" are different from those in the earlier models.
- **A reader would ask: the colouring did not change between models, are the IDs different?**
  - Yes. The IDs differ even where the splits look the same, because each model has its own vocabulary.
- **Conclusion**: every model has its own tokenization algorithm and its own vocabulary.
- **Vocabulary**: the collection of unique tokens, which in the older NLP sense was unique words.

## Byte-pair encoding: why it sits in the middle

- **Question from the room**: how does a text become 3 tokens in one model and 4 in another? That is exactly what BPE explains. The cost worked example for a customer-support chatbot comes later in this chapter.
- **BPE is a subword tokenizer**: it sits in the Goldilocks zone between the character level and the word level.
  - **Character level**: long sequences, little meaning in each token.
  - **Word level**: a huge vocabulary that fails on unknown words.
- **Every model has its own vocabulary**: we count the tokens in it. The number of tokens in the vocabulary is the vocabulary size.
- **The example**: this example comes from the Hugging Face course. It is a funny toy corpus of five words: hug, pug, pun, bun and hugs.
- **Frequencies in one document**:

| Word | Count |
| --- | --- |
| hug | 10 |
| pug | 5 |
| pun | 12 |
| bun | 4 |
| hugs | 5 |

- **Base vocabulary**: split the words into characters. The individual unique characters, arranged in alphabetical order, are the initial vocabulary: b, g, h, n, p, s, u.
- **Size**: the base vocabulary has 7 tokens, and each one is one token.
- **The algorithm in steps**:
  - **Count**: count adjacent symbol pairs in the corpus.
  - **Merge**: add the most frequent pair to the vocabulary, for example `e` + `r` becomes `er` on the slide.
  - **Repeat**: keep going until you reach the target vocabulary size.
  - **Result**: common affixes (un-, -ing) and whole words emerge.

```mermaid
flowchart TB
  S["Start: split every word<br/>into characters"] --> C["Count adjacent pairs<br/>weighted by word frequency"]
  C --> M["Merge the most frequent pair<br/>into one new token"]
  M --> V{"Vocabulary at<br/>target size?"}
  V -->|"no"| C
  V -->|"yes"| E["Stop: keep the merge rules in order"]
```

**Figure: the BPE training loop.** Count, merge, repeat.
- **Goal**: to increase the number of unique tokens in the vocabulary.
- **Setup note from the slide**: training starts from the unique words in the normalised, pre-tokenized corpus, and the base vocabulary is every symbol used to write them.

### Step 1: count the symbol pairs

- **Split each word into characters**:
  - hug becomes h, u, g (10 times);
  - pug becomes p, u, g (5 times);
  - pun becomes p, u, n (12 times);
  - bun becomes b, u, n (4 times);
  - hugs becomes h, u, g, s (5 times).
- **Count the adjacent pairs**, each pair weighted by its word's frequency:
  - `hu` is 10 from hug plus 5 from hugs, so 15.
  - `ug` is 10 from hug, 5 from pug and 5 from hugs, so 20.
  - `pu` is 5 from pug plus 12 from pun, so 17.
  - `un` is 12 from pun plus 4 from bun, so 16.
  - `bu` is 4.
  - `gs` is 5.
- **The most frequent pair is `ug`, at 20.** Merge it and add it to the vocabulary.

### Step 2: the first merge

- **Merge 1**: `u` + `g` becomes `ug` (20 occurrences).
- **Vocabulary**: it grows from 7 to 8 tokens, b, g, h, n, p, s, u, ug.
- **Corpus now**: (h, ug) 10, (p, ug) 5, (p, u, n) 12, (b, u, n) 4, (h, ug, s) 5.

### Step 3: the second merge

- **Recount**:
  - `h`, `ug` is 10 plus 5, so 15.
  - `u`, `n` is 12 plus 4, so 16.
  - So `un` is the most frequent.
- **Merge 2**: `u` + `n` becomes `un`. The vocabulary is now 9 tokens.
- **Corpus now**: (h, ug) 10, (p, ug) 5, (p, un) 12, (b, un) 4, (h, ug, s) 5.
- **The merging goes on thousands of times** in real training, and the vocabulary keeps growing. It stops somewhere, at the target size.

### Step 4: the third merge and new words

- **Merge 3**: `h` + `ug` becomes `hug`, the first three-letter token. The vocabulary is now 10 tokens.
- **Corpus now**: (hug) 10, (p, ug) 5, (p, un) 12, (b, un) 4, (hug, s) 5.
- **Learned rules, in order**: (u, g) to ug; (u, n) to un; (h, ug) to hug.

```mermaid
flowchart LR
  A["Characters<br/>h u g"] -->|"rule 1: u + g"| B["h ug"]
  B -->|"rule 3: h + ug"| C["hug"]
  D["Characters<br/>p u n"] -->|"rule 2: u + n"| E["p un"]
```

**Figure: the learned rules at work.** Rules apply in the order they were learned, which is why `hug` ends as one token.
- **Each token gets an ID**: for this corpus, with a vocabulary of 10 tokens, each token gets one ID.
- **Tokenizing new words**: split into characters, then apply the rules in the order learned.
  - **bug**: `b` and `ug`. Two tokens.
  - **mug**: `m` is not in the base vocabulary, so it becomes the unknown token, followed by `ug`.
  - **thug**: `t` is unknown. The rules apply in order: `u` + `g` gives `ug`, then `h` + `ug` gives `hug`. The result is the unknown token plus `hug`.
  - **Unseen symbols** go to a single token called the unknown token.
- **Quiz, and a reader would ask: how will "unhug" be tokenized?**
  - Looking at the vocabulary, there is a token `un` and a token `hug`.
  - So it is two tokens: `un` and `hug`.
- **A reader would ask: what happens when the word "hug" is given to the model, since hug is already in the vocabulary?** It stays a single token. It is not split into `h` and `ug`.

:::note Correction
In plain BPE the vocabulary is fixed once training ends. An unknown symbol does not "learn its way into" the vocabulary later; a new vocabulary needs retraining. Byte-level BPE, used by GPT models, starts from the 256 byte values, so nothing is ever unknown and `[UNK]` is not needed.
:::

- **Scale**: the toy example shows 3 merges. GPTs have a vocabulary of about 50,000 tokens, so many thousands of merges were needed to reach that on their corpus.

## From token to number: IDs and static embeddings

- **How a machine understands a token**: humans understand by seeing the word. A machine does not look word by word. In the end it needs numbers, and those are the token IDs.
- **Token IDs fetch the static embedding from the embedding matrix.**
- **Sizes**: with 50,000 tokens there is an embedding matrix with 50,000 rows. The vectors are large, such as 4,096 numbers, not 3 or 4 as in a toy example. Small BERT models use 768, and nowadays models use more.
- **The earlier algorithms**: Word2Vec in its two forms (skip-gram and continuous bag of words) and GloVe produce the static embedding for each token. The unit is now a token, not a word, so each token such as `b`, `g`, ..., `hug` gets one vector. Suppose the dimension is 4.
- **The look-up by one-hot encoding**:
  - There are 10 tokens, so the one-hot vector for `b` is 1 followed by nine 0s.
  - Multiplying the one-hot vector by the embedding matrix extracts that token's row.
- **A reader would ask: what is the shape of the matrix?**
  - Vocabulary size times dimension: $10 \times 4$ here.
  - The one-hot vector is $1 \times 10$, and multiplying gives the $1 \times 4$ static embedding.
- **Next step**: add the positional embedding, and give the result to a BERT-like model. It develops the contextual embedding, and we learn how BERT does that later.
- **Static means fixed**: the same token always gets the same row until context is added.

```mermaid
flowchart LR
  A["Token"] --> B["Token ID"]
  B --> C["One-hot vector<br/>1 by 10"]
  C -->|"times embedding matrix<br/>10 by 4"| D["Static embedding<br/>1 by 4"]
  D --> E["+ positional embedding"]
  E --> F["Transformer<br/>contextual embedding"]
```

**Figure: from token to vector.** Multiplying a one-hot vector by the matrix just picks one row.

## The context window

- **Hands-on**: the tokenizer page shown earlier is also a way to see the context window.
- **Definition**: the context window is what the LLM can see at one time, counted as tokens.
- **What counts**: the user's text, the system tokens, the hidden tokens and the whole template all count as tokens.
- **The trend**: some windows are crossing 100K, and the emerging models have 2 million plus. The slide figures are in the next section.
- **The problem**: as the window grows there is a problem called lost in the middle, from a paper by Liu et al.
- **Where it returns**: it is discussed with RAG, in sessions 6 and 7. The paper is in the reference slide for you to read meanwhile.

```mermaid
flowchart LR
  A["User text"] --> W["Context window<br/>counted in tokens"]
  B["System prompt and<br/>hidden tokens"] --> W
  C["Chat template<br/>tokens"] --> W
  H["History re-sent<br/>each turn"] --> W
  W --> O["Model output<br/>also needs room"]
```

**Figure: what fills the context window.** Everything the model sees, visible or hidden, counts against the same limit.

### The three snapshots

<Infographic src="/img/bits-conv/s1-tokens-windows-2024.png" alt="Bar chart of 2024 context windows: GPT-4 Turbo 128K, Claude 3.5 Sonnet 200K, Gemini 1.5 Pro 1M and emerging models 2M plus" caption="Bars use a log scale; read the label on each bar." />

- **Reading the figure**: each bar is a model, the label gives the window in tokens and in approximate words, and the right side says what it is used for.

| 2024 | Window | Words | Use |
| --- | --- | --- | --- |
| GPT-4 Turbo | 128K | about 96K | Standard production |
| Claude 3.5 Sonnet | 200K | about 150K | Extended conversations |
| Gemini 1.5 Pro | 1M | about 750K | Entire codebases |
| Emerging models | 2M+ | about 1.5M | Specialised use |

- **Where it started**: GPT-3.5 (2022) 4K, GPT-4 (2023) 8K and 32K, Claude 2.1 (late 2023) 200K.
- **Challenge**: lost in the middle, where models miss information placed mid-context. **Solution**: RAG and memory systems.

<Infographic src="/img/bits-conv/s1-tokens-windows-2025.png" alt="Bar chart of 2025 context windows from GPT-5 400K to Llama 4 Scout 10M" caption="Longest bar: Llama 4 Scout at 10M tokens." />

- **Reading the figure**: the bars are the same log scale as the 2024 slide, so a longer bar is a larger window.

| 2025 | Window | Use |
| --- | --- | --- |
| GPT-5 | 400K | Agentic, multi-step workflows |
| Claude Sonnet 4 | 1M (beta) | Large codebases, long agent runs |
| GPT-4.1 and Gemini 2.5 Pro | 1M | Full repos and document sets |
| Llama 4 Scout (open weights) | 10M | Largest advertised window |

- **Shift**: 1 million went from one vendor's feature in 2024 to an industry norm, now the standard across models. Claude's default stayed at 200K, with 1M in beta.
- **Challenge**: advertised is not effective, since accuracy drops well before the limit (RULER, 2024). **Solution**: context engineering with RAG, compaction and prompt caching.

<Infographic src="/img/bits-conv/s1-tokens-windows-2026.png" alt="Bar chart of 2026 context windows: small models 128K to 256K, flagships about 1M, Llama 4 Scout 10M" caption="Most flagships cluster at the 1M mark." />

- **Reading the figure**: flagships cluster at one bar length (1M); only one open model sits far above them.

| 2026 | Window | Use |
| --- | --- | --- |
| Small and efficient models | 128K to 256K | High-volume, low-cost tasks |
| Claude Opus 5.5 and Sonnet 5 | 1M | Whole codebases, long agent traces |
| GPT-6.1 and Gemini 3.1 Pro | about 1M to 1.05M | Document sets, video, multimodal |
| Llama 4 Scout (2025) | 10M | Still the largest advertised |

- **Plateau**: flagships cluster around 1M. The race has moved from how big to how well the window is used, and at what cost and latency.
- **Direction**: large windows, RAG, persistent memory and context engineering (what to load, summarise or drop) work together, not as substitutes.
- **Source**: vendor model documentation and public leaderboards (October 2026). Verify current figures.
- **In short**: 2024 crossed 100K, 1 million is now the standard across models, and the open problems below remain across LLMs.

:::note Correction
The window quoted for the Gemini model that reaches 1 million tokens is Gemini 1.5 Pro in the course material. The "1.4" heard in class is a slip.
:::

## Token economics: a worked example

- **With this we reach the end of session one.** Why we are so specific about tokens: everything is a cost.
- **Pricing**: every model has its own pricing, so refer to the current price list. There may be variations, so cross-verify.
- **List prices per 1M tokens (2025), as on the slide**:

| Model | Input | Output |
| --- | --- | --- |
| GPT-4o | \$2.50 | \$10 |
| GPT-4o mini | \$0.15 | \$0.60 |

- **Scenario**: a conversation system. One conversation takes about 10 turns.
- **Per turn, as spoken**: input tokens of about 5K and output tokens of about 1K.
- **Slide version**: input of about 5K to 10K tokens per conversation, because the system prompt and history are re-sent every turn, and output of about 1K.
- **Result on the slide**:
  - GPT-4o: about \$0.02 to \$0.04 per conversation.
  - GPT-4o mini: about \$0.001 to \$0.002 per conversation.
  - 10,000 conversations a day on GPT-4o: about \$225 to \$350 a day.
- **Key insight**: model routing and prompt optimisation can cut costs 10 to 20 times (Module 4).
- **Question**: how to optimise this and reduce the cost when building a chatbot on a proprietary LLM, with users running long queries and every token counted?
  - How to build in an optimised way is a big challenge in itself.

:::note Correction
The spoken per-turn figures and the slide's per-conversation figures are two readings of the same scenario. With 5K input and 1K output in each of 10 turns, GPT-4o costs about \$0.225 a conversation (see the first demo below). The slide's \$0.02 to \$0.04 treats 5K to 10K input as the total for the whole conversation. The code prints both.
:::

## Rule-based chatbots still dominate because of cost

- **Observation**: look at the bank's customer-service assistant on its portal. It is a popular, pioneering chatbot, but it is not an AI chatbot. It is a rule-based chatbot.
  - Ask about a credit card and it lists the options.
  - Choose one, for example re-KYC, and it fetches the fixed answer.
- **They have still not gone for an AI-based chatbot**, because that is not easy: everything is a cost.
- **A reader would ask: what about shopping and enterprise assistants, are they LLM-based?**
  - The shopping assistant, and an AI bot from an enterprise software vendor, were thought by some to be rule-based. The answer was left open: start observing which models are used behind such systems.
  - Inside an organisation, LLMs are used. They are given to enterprise customers, but not to the open public.
- **Why not open to the public**: how many instances and how many conversations there would be is a real challenge.
- **Task**: observe how these systems are built and which models run behind them. That answers many questions, and in the AI world many of these questions are still open.
- **A reader would ask: can we use Ollama?**
  - A local runtime for open models avoids per-token API fees, but you then carry the hardware and operations cost yourself.

:::note Added for this site
The Ollama answer above is an addition. The reply given in class was short, and the cost trade-off is stated here for clarity.
:::

## The BPE notebook

- **Why**: byte-pair encoding as experiential learning. No model is required, it is just an algorithm, so there is no model server to download.
- **Who uses it**: GPT-family models and RoBERTa use this algorithm.
- **Walk through**:
  - the base vocabulary,
  - how it counts adjacent pair frequencies,
  - how it merges, with a for loop that counts.
- **Counts**: `ug` occurred the most, 20 times; `un` is 16; `hu` is 15. Take the highest and add it.
  - Merge 1 adds `ug` to the vocabulary.
  - Merge 2 adds `un`.
  - Merge 3 adds `hug`.
  - The vocabulary starts at 7 and grows to 8, 9 and 10 after the first three merges.
- **As iterations continue, the vocabulary keeps growing.**
- **BPE is greedy and frequency-driven.** It does not know or care about English morphology.
  - With whole-word tokens, run, ran and runs, and all the verb and adjective forms, are separate words, with all the part-of-speech and grammar for each.
  - BPE ignores that and merges what is statistically common.
  - So `un` is merged before `hug`, even though `hug` looks more word-like.
- **A reader would ask: after the third merge, when "hug" is given to the LLM, is it split into h and ug?**
  - No, `hug` is already in the vocabulary and stays a single token.
- **Examples in the notebook**:
  - A word with an unlearned symbol goes to the unknown token.
  - bug is `b`, `ug`.
  - mug is the unknown token, `ug`.
  - thug is the unknown token plus `hug`.
- **The Hugging Face part**: the small tokenizer library is imported, a vocabulary of 149 is learned, and a sample sentence is tokenized.
- **Each word comes with a token ID**: "The" is one token, "quick" is another, "fox" another, "e" one, "s" one, "jump" a full word, "ing" one.
- **The IDs help**: they give the one-hot vector, which multiplied with the embedding matrix extracts the embedding of that token.

### Token IDs and a repeated ID

- **A reader would ask: are token IDs random?**
  - No. IDs follow the order of the vocabulary. Special tokens come first, then the characters in alphabetical order, then the merges. A model that changed this uses its own strategy.
  - In the output, "The" is 45, "quick" is 72, "fox" is 70, "e" is 10 and "a" is 6. Before "a" come five symbols that were given the lower numbers.
- **A reader would ask: token ID 7 repeats, how is that possible? IDs have to be unique.**
  - IDs are unique per token, not per position. The ID repeats when the same token appears again.
  - Here `b` is 7 and `b` occurs twice in the output, so 7 appears twice. The same holds for `a` (6) and `e` (10).
  - If two different tokens shared an ID that would be a mistake. A token always has the same ID as per the algorithm.
- **Unknown pieces**: a word with unlearned symbols is split into smaller tokens, and a symbol outside the base vocabulary goes to the unknown token.

### Corpus versus vocabulary

- **A reader would ask: the toy corpus repeats letters and words, but a vocabulary must be unique, how?**
  - The corpus is the collection of all documents used for an NLP task, so repeats are natural: in a story or paper words repeat, and the repetition gives the context. If the corpus had only unique words it would be meaningless.
  - The vocabulary is where the words, or tokens, are unique.
  - `hug` 10 times and the others in the toy example are counts in a corpus, not repeats in a vocabulary.
- **Next**: session two, LLM foundations: foundations of transformers, model architectures, capabilities and limitations, then prompting strategies, including very different kinds of prompting.

## More from the course material

- **Tiktoken hands-on** (slide): convert text to tokens with OpenAI's `tiktoken` library. Demo parts:
  - text to tokens: see how texts are split;
  - token counting: count tokens in a sample conversation;
  - cost analysis: estimate the cost of a conversation;
  - model comparison: compare tokenizers across models.

:::note Added for this site
The notebook for this class uses the Hugging Face tokenizers and GPT-2 only. The `tiktoken` demo is described on a slide but its code was not provided. The cost analysis and token counting parts are reproduced offline in the demos below.
:::

- **Open problems** (slide), each with active research:

<Infographic src="/img/bits-conv/s1-tokens-open-problems.png" alt="Six open problems in LLM research with the research directions for each" caption="Read each box: the problem first, then the active research." />

- **Reading the figure**: six boxes, each with a problem and the names of research directions that attack it.

| Problem | What is still failing | Active research |
| --- | --- | --- |
| Consistent multi-step reasoning | Novel logic outside the training data; chain-of-thought helps but does not solve it | Process reward models, tree-of-thought |
| Persistent cross-session memory | Each conversation starts blank; external memory is lossy, costly and fragile | MemGPT, Titans (Google, 2024) |
| Grounded factual accuracy | Plausible falsehoods; RAG reduces but does not eliminate them | Attribution, RLHF, verification agents |
| Reliable long-horizon agent execution | 100-step tasks drift, stall or compound errors | Agent benchmarks (GAIA, SWE-bench) |
| Safety and alignment at scale | More autonomy needs agents that follow intent without side effects | Constitutional AI, RLAIF, interpretability |
| Compute and energy efficiency | Frontier models need huge infrastructure | Mamba, QLoRA, mixture-of-experts |

- **Key takeaways** (slide):
  - Chatbots answer questions.
  - LLM-powered assistants assist users with tasks.
  - AI agents autonomously manage workflows and pursue goals.
  - Success depends on data grounding (RAG and fine-tuning) and autonomy (reasoning, planning and orchestration).
  - Domain-specific solutions include SAP Joule, Salesforce Einstein, Microsoft Dynamics 365 agents, ServiceNow AI Agents and Amazon Q Business.
  - These drive intelligent automation tailored to specific business needs.

## Code you can run

:::warning What could not be run here
The notebook's Hugging Face `tokenizers` training, its GPT-2 tokenizer and the `tiktoken` demo need `pip install` and, for GPT-2, a model download. This environment had no internet, so they were not run. The outputs quoted above for the 149-token vocabulary come from the notebook's saved output, not from a run for this site. The from-scratch BPE below is the same algorithm in plain Python and does run offline.
:::

The notebook's own Hugging Face code, for you to run with internet access:

```text
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = Whitespace()
trainer = BpeTrainer(vocab_size=200, special_tokens=["[UNK]", "[PAD]"])
tokenizer.train(["sample.txt"], trainer)
print("Learned vocabulary size:", tokenizer.get_vocab_size())
output = tokenizer.encode("The quick foxes are jumping unbelievably fast")
print("Tokens:", output.tokens)
print("Token IDs:", output.ids)
```

The notebook's saved output for the last two lines, for comparison:

```text
Tokens: ['The', 'quick', 'fox', 'e', 's', 'a', 're', 'jump', 'ing', 'u', 'n', 'b', 'el', 'i', 'e', 'v', 'a', 'b', 'l', 'y', 'f', 'as', 't']
Token IDs: [45, 72, 70, 10, 24, 6, 105, 136, 123, 26, 19, 7, 88, 14, 10, 27, 6, 7, 17, 30, 11, 81, 25]
```

### Demo 1: BPE from scratch

This block trains BPE on the toy corpus and prints the pair counts and three merges, which should match the hand count above.

```python
from collections import defaultdict

corpus_freqs = {"hug": 10, "pug": 5, "pun": 12, "bun": 4, "hugs": 5}
word_freqs = {tuple(w): f for w, f in corpus_freqs.items()}
base_vocab = sorted({s for w in word_freqs for s in w})
print("Base vocabulary:", base_vocab, "size", len(base_vocab))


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


def train_bpe(word_freqs, num_merges):
    word_freqs = dict(word_freqs)
    merges = []
    for step in range(num_merges):
        counts = get_pair_counts(word_freqs)
        if not counts:
            break
        best = max(counts, key=counts.get)
        word_freqs = merge_pair(best, word_freqs)
        merges.append(best)
        print(f"Merge rule {step + 1}: {best} -> '{''.join(best)}' (occurred {counts[best]} times)")
    return word_freqs, merges


print("Pair counts at the start:")
for pair, c in sorted(get_pair_counts(word_freqs).items(), key=lambda x: -x[1]):
    print(" ", pair, c)
final, merges = train_bpe(word_freqs, 3)
for w, f in final.items():
    print(" ".join(w).ljust(10), f)
print("Full vocabulary:", base_vocab + ["".join(p) for p in merges])
```

**Reading the output**
- **Base vocabulary**: 7 symbols, as counted by hand.
- **Pair counts**: `ug` 20, `pu` 17, `un` 16, `hu` 15, `gs` 5, `bu` 4. These equal the hand totals. A wrong merge function would show different totals.
- **Merges**: `ug` (20), then `un` (16), then `hug` (15). Note `un` beats `h`+`ug` (15) at step 2.
- **Final corpus**: `hug` 10, `p ug` 5, `p un` 12, `b un` 4, `hug s` 5.
- **Vocabulary**: 10 tokens.

**Line by line**
- `word_freqs = {tuple(w): f ...}` stores each word as a tuple of symbols, so a merge can replace two neighbouring symbols with one.
- `counts[(word[i], word[i + 1])] += freq` adds the word's frequency, not 1, to each pair. That is why `ug` is 20, not 3.
- `max(counts, key=counts.get)` picks the most frequent pair. On a tie it takes the first one found.
- In `merge_pair`, `i += 2` skips both symbols after a merge.

### Demo 2: tokenizing new words and looking up an embedding row

This block applies the learned rules to new words, gives each token an ID, and shows that a one-hot vector picks out one row of the embedding matrix.

```python
from collections import defaultdict

base_vocab = ["b", "g", "h", "n", "p", "s", "u"]
merges = [("u", "g"), ("u", "n"), ("h", "ug")]
UNK = "[UNK]"


def tokenize_word(word, merges, base_vocab):
    symbols = [ch if ch in base_vocab else UNK for ch in word]
    for a, b in merges:
        new, i = [], 0
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                new.append(a + b)
                i += 2
            else:
                new.append(symbols[i])
                i += 1
        symbols = new
    return symbols


for w in ["bug", "mug", "thug", "unhug", "hug", "hugs", "smug"]:
    print(f"{w!r:8s} -> {tokenize_word(w, merges, base_vocab)}")

vocab = base_vocab + ["ug", "un", "hug"]
ids = {tok: i + 1 for i, tok in enumerate(vocab)}
print(ids)
print([ids[t] for t in tokenize_word("unhug", merges, base_vocab)])

dim = 4
matrix = [[round((i * 7 + j * 3) % 10 / 10, 1) for j in range(dim)] for i in range(len(vocab))]
one_hot = [1 if t == "g" else 0 for t in vocab]
row = [sum(one_hot[i] * matrix[i][j] for i in range(len(vocab))) for j in range(dim)]
print("matrix shape:", len(matrix), "x", dim)
print("one-hot for 'g':", one_hot)
print("row picked out:", row, "equals row of g:", row == matrix[vocab.index("g")])
```

**Reading the output**
- **bug, mug, thug** match the worked examples: `b` + `ug`, then the unknown token + `ug`, then the unknown token + `hug`.
- **unhug** becomes `un` and `hug`, the quiz answer. **hug** stays one token and **hugs** is `hug` + `s`.
- **smug** gives `s`, `[UNK]`, `ug`: `m` is the only unknown symbol, since `s` is in the base vocabulary.
- **IDs**: here IDs start at 1 in vocabulary order, so `un` is 9 and `hug` is 10, and `unhug` is `[9, 10]`.
- **Matrix**: 10 rows by 4 columns. The one-hot vector for `g` has a single 1 in position 2, and the row it extracts equals the row for `g`.

**Line by line**
- `ch if ch in base_vocab else UNK` is the only place the unknown token is made.
- The `for a, b in merges` loop keeps the order in which the rules were learned, which matters: `ug` must exist before `h`+`ug` can fire.
- `matrix` holds made-up numbers, standing in for Word2Vec or GloVe rows, to show the look-up rather than to model meaning.
- `one_hot[i] * matrix[i][j]` summed over `i` is the matrix product done by hand.

### Demo 3: token-cost calculator

This block uses only the prices printed on the slide and the slide's token counts for the customer-support chatbot.

```python
PRICES = {"GPT-4o": (2.50, 10.00), "GPT-4o mini": (0.15, 0.60)}


def conversation_cost(model, input_tokens, output_tokens):
    price_in, price_out = PRICES[model]
    return input_tokens / 1_000_000 * price_in + output_tokens / 1_000_000 * price_out


for model in PRICES:
    for input_tokens in (5_000, 10_000):
        cost = conversation_cost(model, input_tokens, 1_000)
        daily = cost * 10_000
        print(f"{model:12s} in={input_tokens:>6,} out=1,000 -> ${cost:.5f} per conversation, ${daily:,.2f} per day for 10,000")

print()
per_turn = conversation_cost("GPT-4o", 5_000, 1_000)
print(f"Reading 'per turn': ${per_turn:.4f} a turn, ${per_turn * 10:.3f} for 10 turns")
print("Output is", PRICES["GPT-4o"][1] / PRICES["GPT-4o"][0], "times the input price per token")
print("Cheap/dear ratio:", round(conversation_cost("GPT-4o", 10_000, 1_000) / conversation_cost("GPT-4o mini", 10_000, 1_000), 1))
```

**Reading the output**
- **GPT-4o**: \$0.0225 a conversation at 5K input, \$0.035 at 10K, so \$225 to \$350 a day for 10,000 conversations. This equals the slide.
- **GPT-4o mini**: \$0.00135 to \$0.0021 a conversation, so \$13.50 to \$21 a day. The slide rounds this to \$0.001 to \$0.002.
- **Per-turn reading**: if 5K input and 1K output happen in every one of 10 turns, the conversation is \$0.225, ten times higher.
- **Output price**: 4 times the input price per token.
- **Mini against full model**: about 16.7 times cheaper at 10K input, which is why routing easy questions to a small model helps.
- **Not tested**: these are list prices only. Real bills depend on caching discounts and current price lists.

**Line by line**
- `input_tokens / 1_000_000 * price_in` converts tokens to millions of tokens before multiplying by the price per million.
- The conversation total uses the same function for both readings; only the token counts change.

### Demo 4: context-window fit check

This block checks whether a prompt fits each window from the slides, and shows why long chats get expensive because the history is re-sent.

```python
WINDOWS = {
    "GPT-4 Turbo (2024)": 128_000,
    "Claude 3.5 Sonnet (2024)": 200_000,
    "Gemini 1.5 Pro (2024)": 1_000_000,
    "GPT-5 (2025)": 400_000,
    "Llama 4 Scout (2025)": 10_000_000,
}
WORDS_PER_TOKEN = 0.75


def fits(prompt_tokens, reserved_output, window):
    return prompt_tokens + reserved_output <= window


def turns_that_fit(system, per_turn_user, per_turn_reply, reserved_output, window):
    turns, used = 0, system
    while used + per_turn_user + per_turn_reply + reserved_output <= window:
        used += per_turn_user + per_turn_reply
        turns += 1
    return turns


for name, size in WINDOWS.items():
    print(f"{name:26s} {size:>10,} tokens ~ {int(size * WORDS_PER_TOKEN):>9,} words")

print()
book_tokens = 500_000
for name, size in WINDOWS.items():
    print(f"{name:26s} fits a {book_tokens:,}-token document with 4,000 reserved for the answer: {fits(book_tokens, 4_000, size)}")

print()
for name, size in list(WINDOWS.items())[:2]:
    print(name, "chat turns:", turns_that_fit(500, 300, 200, 4_000, size))

history, billed = 500, 0
for turn in range(1, 6):
    history += 300
    billed += history
    history += 200
    print(f"turn {turn}: input sent this turn {history - 200:,}, total input billed so far {billed:,}")
```

**Reading the output**
- **Windows and words**: 128K tokens is about 96,000 words at 0.75 words a token, matching the slide.
- **A 500,000-token document** fits only the 1M and 10M windows. GPT-5 at 400K does not fit, even though it is a large window.
- **Chat turns**: with these assumed sizes (500 system tokens, 300 user and 200 reply tokens per turn, 4,000 reserved for the answer), 247 turns fit in 128K and 391 in 200K. The sizes are assumptions for the demo, not figures from the class.
- **Re-sent history**: the input sent each turn grows from 800 to 2,800 tokens in five turns, and the total input billed grows from 800 to 9,000. This is why the slide says the history is re-sent every turn.
- **Not shown**: how well the model uses a full window. Fit only says the text is accepted; accuracy can drop well before the limit.

**Line by line**
- `fits` adds the reserved output to the prompt, because the answer also uses the window.
- `turns_that_fit` stops one turn before the window overflows.
- The last loop adds the whole history again each turn, which is the quadratic growth of billed input.

## Common mistakes

- **Counting words as tokens**: it feels right because one word often looks like one token. "GPT-4" is four tokens and "unhug" is two. Count tokens with the model's own tokenizer.
- **Thinking a new symbol joins the vocabulary at run time**: it feels natural for a learning system. In fact the vocabulary is fixed after training; use byte-level BPE or retrain.
- **Reading a repeated token ID as an error**: IDs identify tokens, not positions. The same token gets the same ID wherever it occurs.
- **Pricing only the latest message**: it feels right because that is what the user typed. The whole history is re-sent every turn, so input grows each turn.
- **Assuming a bigger window means better use**: advertised is not effective. Keep the prompt short and use RAG or compaction.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> In the toy corpus, why is `ug` the first merge and not `pu`?</summary>

`ug` appears in hug (10), pug (5) and hugs (5), so 20. `pu` appears in pug (5) and pun (12), so 17. The highest count wins, so `ug` goes first.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> How is "unhug" tokenized after three merges?</summary>

Split into `u`, `n`, `h`, `u`, `g`. The rule `ug` applies, then `un`, then `h` + `ug` gives `hug`, so the result is `un` and `hug`. Demo 2 prints this.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A conversation has 10 turns with 5K input and 1K output tokens per turn on GPT-4o. What does it cost?</summary>

Per turn: $5\,000 / 1\,000\,000 \times \char36 2.50 = \char36 0.0125$, and $1\,000 / 1\,000\,000 \times \char36 10 = \char36 0.01$, so \$0.0225. Over 10 turns that is \$0.225.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why does the embedding matrix for a 50,000-token vocabulary with 4,096 dimensions have 50,000 rows?</summary>

Each token needs its own vector. The one-hot vector has length 50,000, so the matrix needs 50,000 rows, each 4,096 numbers long. The product is a $1 \times 4\,096$ row.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Why can a 400K-token window fail on a 350K-token prompt?</summary>

The reply also uses the window, and hidden system tokens and the chat template count too. With 350K of prompt plus a long reserved answer and hidden tokens it can overflow, and accuracy may fall well before the limit anyway.

</details>

## Check yourself

- I can split a corpus into characters, count adjacent pairs and name the first three merges.
- I can tokenize a new word with the learned rules, in order.
- I can explain why a token ID is not random and why it can repeat in a sentence.
- I can estimate the cost of a conversation from the prices per million tokens.
- I can say what lost in the middle means and why a large window is not the same as using it well.

## Where to go next

- Next chapter: [transformer architecture](/docs/bits/conversational-ai/session-2/transformer-architecture), the second layer of the stack.
- Related: the notes on [tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization) go deeper on vocabularies and special tokens.
