---
id: bits-conv-s2-transformer
title: "Transformer architecture: embeddings, attention and model types"
sidebar_label: "2 · Transformer architecture"
sidebar_position: 2
slug: /bits/conversational-ai/session-2/transformer-architecture
description: "The plan for the LLM foundations block, the three layers of an LLM, embeddings and positions, self and cross attention, multi-head attention, encoder and decoder, causal masking and the three model families."
tags: [bits, conversational-ai, transformer, attention]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** An LLM is a tokenizer, a stack of transformer blocks and a language-modelling head; attention lets each token look at the others, and whether a model can look forward (encoder) or only backward (decoder) decides what it is good for.

:::tip Before you start
- You should know what tokens and embeddings are: see [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows) and, for more on embeddings, [Embeddings](/docs/bits/llm-for-gen-ai/session-1/embeddings).
- You should have met the query, key and value matrices in a deep-learning course. They are not re-derived here.
- Reading time about 25 minutes, plus 5 minutes to run the three small numpy programs.
- After this chapter you can name the three layers of an LLM, say what self, cross and multi-head attention do, explain why a decoder uses a causal mask, and pick an architecture for a task.
:::

## In brief

- **An LLM has three layers**: a tokenizer, a stack of transformer blocks and a language-modelling head.
- **Attention is a way of looking around.** In "the boat drifted to the bank of the river", the word "river" tells the model that "bank" is a riverbank.
- **Self attention** takes query, key and value from one sequence. **Cross attention** takes the query from the decoder and key and value from the encoder.
- **Multi-head attention** runs several attention heads in parallel, so each head can pick up a different relationship.
- **Encoders understand, decoders generate.** A decoder cannot see future tokens, so it writes one token at a time, left to right.
- **Everyday example**: reading a sentence with a pencil in hand, you underline the words that explain the confusing one. Attention does that for every word at once.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Self attention | Each token looks at the other tokens of its own sequence | "bank" looks at "boat" and "river" |
| Cross attention | The decoder looks at the encoder's output | Generating Hindi "aam" while looking at English "mangoes" |
| Query, key, value | Three vectors per token: what I look for, what I offer, what I hand over | The query of "bank" matches the key of "river" |
| Multi-head attention | Several attention heads in parallel, outputs joined | 4 heads, each of width 16, for a vector of 64 |
| Causal mask | A mask that hides future tokens | When "I" is processed, "love" is blocked |
| Autoregressive | Generates one token at a time, left to right, feeding its output back in | "I", then "love", then "cats" |
| Encoder-only, decoder-only, encoder-decoder | The three transformer families | BERT, GPT, T5 |
| Positional encoding | Position information added to a token embedding | Token 3 gets a different position vector from token 4 |

## Plan of the LLM foundations block

The plan covers four parts. Parts I and the start of II are taught in this session; the rest follows in [session 3](/docs/bits/conversational-ai/session-3/before-you-start).

- **Part I, understanding LLMs**
  - Transformer foundations, model architectures, capabilities and limitations.
  - Transformer building blocks: self attention, cross attention, multi-head attention.
  - Encoder-only, decoder-only and encoder-decoder models.
  - How an LLM generates text: next-token prediction.
  - Building an LLM: pretraining and fine-tuning.
  - Capabilities and limitations of LLMs.
- **Part II, prompting strategies**
  - Prompt structure, in-context learning, chain of thought, tree of thought and automatic prompt engineering (APE). Prompt structure and the start of in-context learning are in [Prompting techniques](/docs/bits/conversational-ai/session-2/prompting-techniques); the rest is in [Reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts).
- **Part III, structured outputs and response control**
  - How to control the responses that an LLM generates.
  - The tuning parameters available: temperature and top P.
  - What structured outputs are.
  - Learning structured output is necessary because it is how an LLM connects with external systems through a JSON schema.
  - How to validate the output and how to do constrained generation.
  - Understanding structured output and response control is essential for building your own conversational AI systems. See [Response control and structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs).
- **Part IV, conversation design patterns**
  - What a turn is, and how the roles play between the system and the user.
  - What sits in the background when you build a conversation.
  - Which patterns exist, and how to handle errors and callback mechanisms.
  - How to capture the user intent. See [Conversational design patterns](/docs/bits/conversational-ai/session-3/conversational-design-patterns).
- **Wrap-up**: key takeaways and references.

## The three layers of an LLM

- **Layer 1**: the tokenizer.
- **Layer 2**: a stack of transformer blocks.
- **Layer 3**: the language-modelling head.
- This is the architecture of a large language model.

The three layers as one flow, from text in to a next-token probability out.

```mermaid
flowchart LR
  T["Text"] --> L1["Layer 1<br/>Tokenizer"]
  L1 -->|"token IDs"| L2["Layer 2<br/>Stack of transformer blocks"]
  L2 -->|"contextual vectors"| L3["Layer 3<br/>Language-modelling head"]
  L3 --> P["Probability of each<br/>vocabulary token"]
```

**Figure: the three layers of an LLM.**

## Encoder and decoder

- **Transformer architecture** generally comprises an encoder and a decoder.
  - It is not essential to use both when building a transformer.
- **The purpose of the encoder is understanding**; **the purpose of the decoder is generating**.
  - Taking text alone: encoders are very good at understanding the text, decoders are very good at generating it.
- **An embedding model uses only the encoder.**
- **A generative model uses only the decoder.**
  - A language model is defined by one capability: generating text in a sequence, that is, predicting the next token.
  - GPT (Generative Pre-trained Transformer) models have only decoders.
- **Some models have both.** Google T5 has an encoder and a decoder.
- **Always remember**: the capability of the encoder is understanding text, the capability of the decoder is generating text.

## Inside the stack

- **Embeddings**: the token IDs pick word vectors out of the embedding matrix.
  - The word vector (static embedding) is added to the positional encoding.
  - The sum goes into the layers of transformers.
- **Each transformer layer** has multi-head self attention, then add and norm, then a feed-forward network, then add and norm again.
- **Layers are stacked** many times.
  - GPT-5 is said to have 96 transformer layers.
  - The original model of Vaswani and colleagues stacked 6.
  - Modern models stack far more.
- **At the output** a softmax layer produces a probability distribution over the vocabulary.

:::note Correction
Vendors do not publish the layer count of every model. The figure of 96 for GPT-5 is the figure given in class and is not verified here. Treat "stacks of dozens of layers, against 6 in 2017" as the safe claim.
:::

<Infographic src="/img/bits-conv/s2-transformer-architecture.png" alt="Transformer encoder-decoder diagram from the original paper, encoder on the left and decoder on the right, each built from embeddings, position embeddings, multi-head attention, feed-forward and add and norm blocks, ending in linear and softmax" caption="Read bottom to top: embeddings plus position, attention, add and norm, feed-forward, and finally linear and softmax at the top right." />

- **Reading the figure**: left is the encoder block, repeated for the number of encoder blocks; right is the decoder block, repeated for the number of decoder blocks; the arrow from the encoder into the decoder's second attention is cross attention.

| Part | What it does |
| --- | --- |
| Embeddings + positional encoding | Token IDs become dense vectors plus position information |
| Multi-head self attention | Each token attends to every other token, in parallel heads |
| Add and norm | A residual connection, then layer normalisation, after each sub-layer |
| Feed-forward network | Two linear layers with ReLU, applied to each position |
| $N$ stacked layers | Encoder and decoder each stack $N$ identical blocks ($N = 6$ originally) |
| Linear + softmax | Projects the decoder output to a probability distribution over the vocabulary |

The same parts as a path through one layer and then up the stack.

```mermaid
flowchart TB
  A["Token IDs"] --> B["Embedding lookup<br/>(static word vector)"]
  B --> C["Add positional encoding"]
  C --> D["Multi-head self attention"]
  D --> E["Add and norm"]
  E --> F["Feed-forward network"]
  F --> G["Add and norm"]
  G -->|"repeat N times"| D
  G -->|"after the last layer"| H["Linear + softmax"]
  H --> I["Probability over the vocabulary"]
```

**Figure: one transformer layer, repeated N times, then the output layer.**

## Self attention and cross attention

- **Where each appears**
  - Self attention is in both architectures.
  - A decoder-only model has self attention.
  - An encoder-decoder model also has cross attention, as in a machine translation model.
- **Self attention helps the model look around the context.**
  - Example: "The boat drifted to the bank of the river."
  - "Bank" is a highly ambiguous word: a financial institution or a riverbank.
  - Here it means a riverbank. The model concludes this by looking at the surrounding words.
  - Self attention does this by generating query, key and value vectors.
  - Query, key and value are available in both encoder and decoder.
- **Cross attention is used when you have both an encoder and a decoder.**
  - Example: translating "I love mangoes" into Hindi.
  - The query comes from the decoder, which is producing the Hindi word.
  - The key and value come from the encoder, which has read the English.
  - In self attention, query, key and value come from the same sequence, either in the decoder or in the encoder.
  - Cross attention exists only in encoder-decoder architectures.

| Mechanism | Used in | Query from | Keys and values from |
| --- | --- | --- | --- |
| Self attention | Encoder and decoder | Same sequence | Same sequence |
| Cross attention | Decoder of encoder-decoder models | Decoder states | Encoder output |

- **Worked case, self attention**: while encoding "bank", the model attends to "boat" and "river", so "bank" means a riverbank.
- **Worked case, cross attention**: while generating the Hindi word "aam" in "Mujhe aam pasand hain", the decoder attends to the English input and focuses on "mangoes", the most relevant source word.

The translation example as an exchange between the encoder and the decoder.

```mermaid
sequenceDiagram
  participant E as Encoder
  participant D as Decoder
  E->>E: Self attention over "I love mangoes"
  E-->>D: Encoder output (keys and values)
  D->>D: Masked self attention over Hindi words so far
  D->>E: Query: which English word matters now?
  E-->>D: Most relevant source word: "mangoes"
  D->>D: Generate the Hindi word "aam"
```

**Figure: cross attention while translating.**

## Multi-head attention

- **Multi-head attention is useful for understanding the context of a word.**
- **There are several attention heads**: 12, 24 and so on.
- **Every head has its own query, key and value.** The size of the query, key and value matrices depends on the number of heads.
- **Worked example of the dimensions**
  - Suppose the vector dimension is $64$ and there are $4$ heads.
  - The matrix is split accordingly: $64 / 4 = 16$.
  - So there are 4 query matrices, 4 key matrices and 4 value matrices, one of each per head.
  - Each head works on vectors of width 16.
  - This is how the dimensions of multi-head attention are calculated.
- **Heads run in parallel**, each with its own learned Q, K and V projections.
- **Each head captures a different relationship.**
  - One head captures the syntax of the sentence.
  - One captures the semantics.
  - One captures the link between subject, verb and object.
  - All this grammatical study, and looking at the context of the words, is done by the attention heads.
- **The head outputs are concatenated**, and the result is multiplied by the output matrix.
- **There are four matrices**: query, key, value and output. All of them hold learnable parameters, as you learned in deep neural networks. They are updated while training the model. That is your model.

:::note Correction
Each head's projection takes the full 64-wide vector in and gives a 16-wide vector out, so each of the three per-head matrices is $64 \times 16$, not $16 \times 16$. Four heads of width 16 concatenate back to 64, and the output matrix maps 64 back to 64. The program below prints these shapes.
:::

<Infographic src="/img/bits-conv/s2-transformer-multihead.png" alt="Multi-head attention diagram: the query, key and value inputs are copied into several attention heads, the head outputs are concatenated and multiplied by the output matrix W O" caption="Read from the bottom: query, key and value are copied to every head; the heads are concatenated; the output matrix brings the width back to the model dimension." />

- **Reading the figure**: the three inputs at the bottom are the query, key and value sequences; the stacked boxes are the heads; "Concat" joins them; the trapezoid is the output matrix that returns the width to the embedding dimension.

The worked example (width 64, 4 heads) as a flow.

```mermaid
flowchart TB
  X["Input vectors<br/>width 64"] --> H1["Head 1<br/>own Q, K, V<br/>width 16"]
  X --> H2["Head 2<br/>width 16"]
  X --> H3["Head 3<br/>width 16"]
  X --> H4["Head 4<br/>width 16"]
  H1 --> C["Concatenate<br/>4 x 16 = 64"]
  H2 --> C
  H3 --> C
  H4 --> C
  C --> O["Multiply by output matrix<br/>width 64"]
```

**Figure: multi-head attention splits, attends in parallel, then joins.**

## Seeing a transformer work: an interactive visualiser

- **A good illustration of the transformer exists as a website.** It was built by researchers at the Georgia Institute of Technology (not Stanford). It is worth opening when you have time.
- **Why it helps**
  - Each time you study a transformer you get a doubt. The page explains what happens at every step.
  - It gives the basic understanding of each phase of the transformer architecture.
- **Bank has one token ID, but the output embedding is contextual.**
  - Initially "bank" has a single token and a static embedding.
  - During contextual learning, the model looks at the context and learns whether it is a riverbank or a financial bank.
- **The model shown is GPT-2 small, a decoder-only architecture**, with example sentences.
  - Given "artificial intelligence is transforming the field", it predicts the next word, "of", and then "medicine".
  - Expanding a token shows its token ID and its token embedding.
  - The token embedding is the static embedding. It is added to the position embedding, and the sum goes in.
  - GPT-2 has 12 transformer layers.
  - Inside a layer there are 12 heads, each with its own query, key and value.
- **Inside one head's attention** the page shows these steps:
  - the dot product of Q and K transpose;
  - division by the square root of d, to scale it;
  - addition of the mask, because it is a generative model;
  - a softmax;
  - multiplication by V;
  - multiplication by the output matrix.
- **Response control** appears at the end of the page.
  - Temperature: set it to 1 or 2 and the distribution changes.
  - Top K: with $K = 5$ only 5 words are listed; with $K = 1$ every other probability becomes 0 and the top word gets 100 per cent; with $K = 7$ seven words remain.
  - Top P: the cumulative probability of the kept words stays within the value, for example 0.5.
  - These parameters are covered in the next chapters.
- **The generate button** keeps adding the next word in the sequence. At the end of the day an LLM does exactly that.
  - Chat tools give the answer in one stretch, but in the background the model generates one word at a time, running the whole transformer for every word.
  - The page accepts up to 12 words, which is a limit of the illustration.

**A reader would ask: can I get the link to the visualiser and the exact settings used?**

- The link is shared with the course material.
- The page offers a few ready-made example sentences, and the demonstration uses those, so pick one from the examples.
- The tool is for visualising how a transformer works. It is not meant for arbitrary input.

**A reader would ask: is conversational AI research saturated, or can someone still build a research career in it?**

- It never gets saturated.
- The course material is not taken from one textbook, which is not possible in a growing field. It draws on many recent papers.
- Conversational AI is the study of how to build systems that understand and generate natural language, so there are endless research areas.
- Many publications already exist. To do your own research, first read the recent publications and see what is happening across the industry. Then come up with your own idea.
- Papers are shared in every class, and the last slide of each deck lists promising publications.
- To keep up:
  - Subscribe to the mailing lists of groups such as Stanford University and deeplearning.ai, which send recent publications.
  - In Google Scholar, set up alerts on topics so that matching new papers are recommended to you.
- It is easy to lose track through overwork, so automated alerts help. You have to read a lot of papers.

**A reader would ask: apart from NLP, which earlier subjects should I focus on, such as machine learning and deep neural networks?**

- Training topics such as loss are assumed to be known from earlier courses.
- The query, key, value and output matrices are assumed to be known from the deep neural networks course.
- Re-teaching them would use up the time. With 16 sessions the prescribed content cannot be completed unless you come prepared.
- Look at the visualiser to understand how multi-head attention works, and go back to your deep-learning material if a doubt remains.

## Decoders are autoregressive and masked

- **Encoders understand and decoders generate.**
- **A decoder is always unidirectional** because it masks the future tokens. It has to learn to predict what the future token will be.
- **A decoder is autoregressive**: it generates one token at a time.
  - Do not think it generates a paragraph at a time, or a complete summary or table at a time. It never does.
  - Even a comma or a full stop is generated one at a time.
  - It only looks as if it happens at once. It is one token at a time, left to right.
- **Masked self attention is the base of autoregression**, because the model cannot see future words.
- **Example with "I love cats"**
  - An encoder looks at all the tokens at once. Taking "love", it can see the previous token, the current token and the future token "cats".
  - A decoder's attention matrix is unidirectional. Some cells are blocked, because the model cannot see the future word.
  - "I" can see only "I". It does not know what the next word is.
  - The next word, "love", can see only the previous word, not "cats".
  - So the cells above the diagonal of the matrix are always blocked.
  - **The causal mask hides future tokens.**
- **The encoder is always bidirectional**, because it has to understand the whole context, so it looks at the entire sequence.
- **The decoder is always unidirectional**: it predicts this word without the future word being there.
- **A decoder uses masked self attention** and its output is the next-token probabilities. It is best for text generation, chat and code.

| | Encoder | Decoder |
| --- | --- | --- |
| Direction | Bidirectional: attends to the entire sequence | Unidirectional: a causal mask hides future tokens |
| Processing | Parallel: all tokens at once | Autoregressive: one token at a time, left to right |
| Attention | Self attention with positional encoding | Masked self attention; in encoder-decoder models, also cross attention to the encoder output |
| Output | Contextual embeddings | Next-token probabilities |
| Best for | Classification, NER, embeddings for semantic search | Text generation, chat, code |

## The three transformer architectures

- **There are three architectures.**
- **Most of what this course uses is decoder-only.** GPT-4o, Claude and other LLMs all use decoder-only architectures.
- **Use the architecture the task needs.** You can use an encoder-decoder model for any task, but using it where it is not necessary wastes resources.

| | Encoder-only | Decoder-only | Encoder-decoder |
| --- | --- | --- | --- |
| Strength | Bidirectional context for understanding | Autoregressive next-token generation | Encoder reads input; decoder generates via cross attention |
| Use cases | Sentiment analysis, named entity recognition, extractive QA, text classification (spam, intent), semantic search and embeddings | Text generation and completion, chatbots and assistants, code generation, in-context (few-shot) learning, instruction following, tool use | Machine translation, summarisation, text-to-text (paraphrase, style transfer), generative QA, data-to-text generation |
| Models | BERT, RoBERTa, DeBERTa, DistilBERT | GPT-4o, Claude, Llama 3, Mistral, Gemini | T5, FLAN-T5, BART, mT5, PEGASUS |

## Choosing an architecture by task

| Task | Encoder-only | Decoder-only | Encoder-decoder | Reasoning |
| --- | --- | --- | --- | --- |
| Sentiment analysis | Best | Possible | Overkill | Needs bidirectional context; no generation |
| Text generation | No | Best | Possible | Needs autoregressive generation |
| Machine translation | No | Suboptimal | Best | Cross attention aligns source and target |
| Named entity recognition | Best | Inefficient | Overkill | Token-level labels need bidirectional context |
| Conversational AI | No | Best | Less common | Decoder-only scales best for dialogue and instructions |
| Summarisation | No | Modern | Traditional | Both work; decoder-only now preferred |
| Semantic search | Best | Possible | Overkill | Encoders give strong dense embeddings |
| Code generation | No | Best | Possible | Long sequential generation suits decoders |

The table as a decision path.

```mermaid
flowchart TB
  S["What does the task need?"] --> Q1{"Generate new text?"}
  Q1 -->|"no: label, extract or embed"| ENC["Encoder-only<br/>BERT, RoBERTa"]
  Q1 -->|"yes"| Q2{"Map one sequence<br/>to another, such as translation?"}
  Q2 -->|"yes"| ED["Encoder-decoder<br/>T5, BART"]
  Q2 -->|"no: chat, code, completion"| DEC["Decoder-only<br/>GPT-4o, Claude, Llama 3"]
```

**Figure: choosing an architecture by task.**

## More from the course material

- **Slide-only detail**: add and norm means a residual connection followed by layer normalisation after each sub-layer; the feed-forward network is two linear layers with ReLU applied to each position.
- **Sources cited in the deck**: Vaswani et al. (2017) for the transformer, Devlin et al. (2019) for BERT, Brown et al. (2020) for GPT-3 and Raffel et al. (2020) for T5.

## Code you can run

:::note Added for this site
The class used a visualiser website. These three programs reproduce its core steps with numpy on a toy sentence, so you can check the arithmetic by hand. The vectors are hand-picked and tiny, queries, keys and values are the embeddings themselves, and there is no training. Run in the course Python with numpy only, offline.
:::

### Worked example by hand: self attention on four tokens

- **Setup**: tokens "I", "love", "cats", "too" with 2-wide vectors $\text{I} = (1, 0)$, $\text{love} = (0, 1)$, $\text{cats} = (1, 1)$, $\text{too} = (0.5, 0.5)$. Here $Q = K = V$ = the vectors, to keep the numbers readable.
- **Step 1, scores**: row "I" is the dot product of $(1, 0)$ with each vector: $1, 0, 1, 0.5$.
- **Step 2, scale** by the square root of the width, $\sqrt{2} = 1.414$: $0.707, 0, 0.707, 0.354$.
- **Step 3, softmax**: the exponentials are $2.028, 1, 2.028, 1.425$; they sum to $6.481$, so the weights are $0.313, 0.154, 0.313, 0.220$.
- **Step 4, mix the values**: the first coordinate is $0.313 + 0.313 + 0.220 \times 0.5 = 0.736$ and the second is $0.154 + 0.313 + 0.220 \times 0.5 = 0.577$. The new vector for "I" is $(0.736, 0.577)$.

The program below does this for all four rows.

```python
import numpy as np

tokens = ["I", "love", "cats", "too"]
X = np.array([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0],
    [0.5, 0.5],
])

d = X.shape[1]
scores = X @ X.T
scaled = scores / np.sqrt(d)

def softmax(rows):
    shifted = rows - rows.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)

weights = softmax(scaled)
out = weights @ X

np.set_printoptions(precision=3, suppress=True)
print("raw scores Q K^T")
print(scores)
print("scaled by sqrt(d) =", round(float(np.sqrt(d)), 3))
print(scaled)
print("attention weights (each row sums to 1)")
print(weights)
print("row sums:", weights.sum(axis=1))
for i, t in enumerate(tokens):
    best = tokens[int(weights[i].argmax())]
    print(f"{t:>5} attends most to {best:<5} -> new vector {out[i]}")
```

**Reading the output**

- **First row of weights** is 0.313, 0.154, 0.313, 0.220, exactly the hand numbers. "I" gives equal weight to itself and to "cats", because both share its first coordinate.
- **Every row sums to 1**, because softmax turns scores into proportions. A row that did not sum to 1 would mean the softmax was taken over the wrong axis.
- **The last row** shows "too" attending most to "cats" (0.322), with new vector (0.661, 0.661).
- **Each token ends up as a blend** of all four vectors. That blend is the contextual embedding.

**Line by line**

- `scores = X @ X.T` is every query dot every key at once, a $4 \times 4$ grid.
- `rows - rows.max(...)` stops the exponentials overflowing and does not change the result.
- `weights @ X` is the "multiply by V" step.

### The causal mask: a decoder cannot see future words

The same sentence, now with a decoder's mask: scores above the diagonal are set to minus infinity before the softmax, so they get weight 0.

```python
import numpy as np

tokens = ["I", "love", "cats", "too"]
X = np.array([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0],
    [0.5, 0.5],
])
n, d = X.shape

def softmax(rows):
    shifted = rows - rows.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)

scaled = X @ X.T / np.sqrt(d)
mask = np.triu(np.ones((n, n), dtype=bool), k=1)
masked = np.where(mask, -np.inf, scaled)
weights = softmax(masked)

np.set_printoptions(precision=3, suppress=True)
print("masked scores (-inf means blocked)")
print(masked)
print("causal attention weights")
print(weights)
print("sum of weights above the diagonal:", float(weights[mask].sum()))

changed = X.copy()
changed[3] = [9.0, -9.0]
w2 = softmax(np.where(mask, -np.inf, changed @ changed.T / np.sqrt(d)))
out_a = weights @ X
out_b = w2 @ changed
print("first three outputs change when only the LAST token changes?",
      not np.allclose(out_a[:3], out_b[:3]))
print("fourth output changes?", not np.allclose(out_a[3], out_b[3]))
```

**Reading the output**

- **Row "I"** is (1, 0, 0, 0): it sees only itself.
- **Row "love"** is (0.33, 0.67, 0, 0): by hand, the exponentials are 1 and 2.028, and $1 / 3.028 = 0.33$.
- **Everything above the diagonal is 0.0.** That is the blocked triangle.
- **The last row equals the unmasked last row** (0.226, 0.226, 0.322, 0.226), because the last token may see everyone before it.
- **Changing only the last token** leaves the first three outputs unchanged (False) and changes the fourth (True). This is why a decoder can generate left to right: earlier positions never depend on later ones.

**Line by line**

- `np.triu(..., k=1)` marks the cells strictly above the diagonal, the future.
- `np.where(mask, -np.inf, scaled)` blocks them before the softmax, because exp of minus infinity is 0.

### Multi-head attention: splitting the embedding width

This program uses random weights (seeded) to show the shapes and the splitting, not meaning. Eight dimensions are split into $2$ heads of $4$.

```python
import numpy as np

rng = np.random.default_rng(0)
n, d_model, heads = 4, 8, 2
d_head = d_model // heads
X = rng.normal(size=(n, d_model))
Wq, Wk, Wv, Wo = (rng.normal(size=(d_model, d_model)) * 0.5 for _ in range(4))

def softmax(rows):
    shifted = rows - rows.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)

Q, K, V = X @ Wq, X @ Wk, X @ Wv
head_outputs = []
for h in range(heads):
    sl = slice(h * d_head, (h + 1) * d_head)
    w = softmax(Q[:, sl] @ K[:, sl].T / np.sqrt(d_head))
    head_outputs.append(w @ V[:, sl])
    print(f"head {h}: Q slice shape {Q[:, sl].shape}, weights row 0 = {np.round(w[0], 3)}")

concat = np.concatenate(head_outputs, axis=1)
result = concat @ Wo
print("concatenated shape:", concat.shape)
print("after output matrix shape:", result.shape)
print("parameters in Wq, Wk, Wv, Wo:", 4 * d_model * d_model)

big_d, big_h = 64, 4
print("per-head projection for d=64, 4 heads:", big_d, "x", big_d // big_h)
print("per-head width:", big_d // big_h, "; four heads concatenated:", big_h * (big_d // big_h))
```

**Reading the output**

- **Each head sees a slice of width 4** (shape $4 \times 4$: four tokens, four dimensions).
- **The two heads give different weight rows** for token 0 (0.384, 0.126, 0.389, 0.101 against 0.348, 0.064, 0.311, 0.278). That is how heads can capture different relationships. With random weights the difference carries no meaning; trained weights are what make one head follow syntax and another follow subject and verb.
- **Concatenating** two heads of 4 gives back width 8, and the output matrix keeps it at 8.
- **The class example**: width $64$ and $4$ heads gives a per-head width of $16$, and four heads of $16$ concatenate back to $64$.
- **The projection matrices total 256 parameters** here (four 8 by 8 matrices).

**Line by line**

- `slice(h * d_head, (h + 1) * d_head)` cuts head h's share of the columns. This is a simple way to picture the split; real implementations learn a separate projection per head, which is mathematically the same arrangement.
- `np.concatenate(..., axis=1)` joins the heads side by side.

## Common mistakes

- **Thinking the model writes a whole answer at once.** Chat tools show the answer in one stretch, but the model produces one token at a time, even commas and full stops. Remember this when you meet latency and streaming.
- **Using an encoder-decoder model for everything.** It can do any task, but it wastes resources where an encoder-only or decoder-only model fits. Pick by task.
- **Believing "bank" has one fixed meaning in the model.** The token ID and static embedding are fixed, but attention produces a contextual embedding. Check the output of the layers, not just the input embedding.
- **Mixing up where Q, K and V come from.** In self attention all three come from one sequence. In cross attention the query comes from the decoder and key and value from the encoder.
- **Letting a decoder see the future.** If the causal mask is missing in training, the model cheats by reading the answer. The mask is what makes next-token prediction a fair task.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Which part of a transformer understands text, and which generates it?</summary>

The encoder understands and the decoder generates. Embedding models use only an encoder. GPT-style generative models use only a decoder.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> In "the boat drifted to the bank of the river", which words help the model decide what "bank" means?</summary>

"Boat" and "river", the surrounding words. Self attention weighs them, so "bank" gets a riverbank meaning rather than a financial one.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A vector has width 64 and there are 4 heads. What is the width per head, and what happens to the head outputs?</summary>

64 divided by 4 gives 16 per head. The four head outputs are concatenated back to width 64 and multiplied by the output matrix.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why does the attention matrix of a decoder have a blocked upper triangle for "I love cats"?</summary>

A decoder predicts the next token and so must not see it. "I" can see only itself, "love" can see "I" and "love", and "cats" can see all three. The cells above the diagonal are masked with minus infinity before the softmax.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> You must choose a model for sentiment analysis and another for English to Hindi translation. Which family for each, and why?</summary>

Sentiment analysis needs bidirectional context and no generation, so encoder-only is best. Translation needs an encoder to read the source and a decoder with cross attention to align source and target, so encoder-decoder is best. Decoder-only is possible for both, but suboptimal for translation.

</details>

## Check yourself

- I can name the three layers of an LLM.
- I can say what self attention and cross attention do and where the query, key and value come from in each.
- I can calculate the per-head width for a given vector size and number of heads.
- I can explain why a decoder uses a causal mask and generates one token at a time.
- I can pick encoder-only, decoder-only or encoder-decoder for a given task.

## Where to go next

- **Next chapter**: [Generation, training and limits](/docs/bits/conversational-ai/session-2/generation-training-and-limits).
- **Related**: [Embeddings](/docs/bits/llm-for-gen-ai/session-1/embeddings), which explains the static vectors that this chapter feeds into attention.
