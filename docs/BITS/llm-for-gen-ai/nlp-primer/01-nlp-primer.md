---
id: bits-llm-nlp-primer
title: "NLP primer for this course"
sidebar_label: "1 · NLP primer"
sidebar_position: 1
slug: /bits/llm-for-gen-ai/nlp-primer
description: "Every NLP term the LLM course relies on, from corpus and token to embeddings, cosine similarity, language models, Transformer families and NLP tasks, each with an example, why it matters for LLMs and runnable code."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';
import BitsCosineLab from '@site/src/components/viz/BitsCosineLab';

> **Source:** BITS AIMLCZG536, NLP primer (self-study)

**In one line.** Before a model can learn from text, the text must become numbers; this chapter names every step of that journey and every task the numbers are used for.

:::tip Before you start

- No NLP background is needed. That is the point of this chapter.
- You should be comfortable reading short Python and know what a vector and a dot product are.
- Reading time: about 35 minutes.

After this chapter you can:

- explain the path from a corpus to tokens, IDs and embedding vectors, and compute a cosine similarity by hand;
- say what a language model computes and why generation is autoregressive;
- match an NLP task (classification, NER, translation and so on) to the Transformer family and the LLM technique that handles it.

:::

## In 30 seconds

A computer cannot read words. It can only do arithmetic. So every language system first chops text into small pieces, gives each piece a number, and turns each number into a short list of numbers that captures meaning. Think of a library: books are cut into index cards (tokens), each card gets a catalogue number (an ID), and each catalogue number points to a shelf position close to cards about similar things (an embedding). A language model then predicts which card comes next, and everything else (translation, summaries, answering questions) is built on that one skill.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Corpus | The big pile of text a model learns from | about 15 trillion tokens for Llama 3 |
| Token | The unit a model reads and writes | "unhappiness!" as un, happi, ness, ! |
| Vocabulary | The fixed list of tokens a model knows, each with an ID | Llama 3 knows 128,256 tokens |
| Embedding | A short list of learned numbers standing for a token | "fox" as 1.28, −0.20, −0.16 |
| Cosine similarity | A score for how much two vectors point the same way | king and queen score high |
| Language model | A model that gives the probability of the next token | "sidewalk" is likely after "standing on the" |
| Autoregressive | Producing one token at a time, each fed back in | "all", then "the", then "fish" |
| NLU and NLG | Understanding text versus generating text | "Is this review positive?" versus "Write a reply" |

<Infographic
  src="/img/bits-llm/nlp-primer-text-to-numbers.svg"
  alt="The path from corpus to tokens, vocabulary IDs and embeddings, then to a language model that predicts the next token autoregressively, and finally to NLU and NLG tasks, with one example at each stage."
  caption="Start at Corpus in the top row and follow the arrows: each stage's output is the next stage's input."
/>

The chapter follows this flow from left to right in three parts: turning text into numbers, how language models work, and what LLMs are used for.

## The idea in plain words

Imagine you join a team that answers customer emails. On day one you are handed ten years of old emails: that pile is your corpus. You notice that people write "password", "passwd" and "pass word". You learn pieces ("pass", "word") so that you can read all three. Those pieces are tokens, and the list of pieces you know is your vocabulary.

Next you build intuition. "Reset my password" and "forgot my login" feel close, although they share few words. A model gets that intuition by giving every token a vector (an embedding) and placing tokens used in similar ways near each other. Closeness is measured by the angle between vectors, called cosine similarity.

Finally, a language model is a machine that has read the pile and can guess the next token. Once it can guess, it can write: guess a token, append it, guess again. Classifying, translating, summarising and answering questions all become "write the right next tokens".

## Worked example, step by step

Here are two calculations you will meet again and again: picking an embedding with a one-hot vector, and comparing two embeddings with cosine similarity.

1. Take the vocabulary `[brown, dog, fox, jumps]`. "fox" has ID 2 (counting from 0), so its one-hot vector is $[0, 0, 1, 0]$.
2. Take an embedding matrix $E$ with one row per token and $d = 3$ columns. Row 2 (fox) is $[1.28, -0.20, -0.16]$.
3. Multiply the one-hot vector by $E$. Every row is multiplied by 0 except row 2, which is multiplied by 1. The result is $[1.28, -0.20, -0.16]$, exactly row 2. In words: one-hot times $E$ is a row lookup.
4. Now compare two hand-made vectors on three dimensions (royal, person, fruit): king = $[0.9, 0.8, 0.1]$ and queen = $[0.85, 0.75, 0.2]$.
5. Dot product: $0.9 \times 0.85 + 0.8 \times 0.75 + 0.1 \times 0.2 = 0.765 + 0.600 + 0.020 = 1.385$.
6. Lengths: $\lVert \text{king} \rVert = \sqrt{0.81 + 0.64 + 0.01} = \sqrt{1.46} = 1.208$. $\lVert \text{queen} \rVert = \sqrt{0.7225 + 0.5625 + 0.04} = \sqrt{1.325} = 1.151$.
7. Cosine: $1.385 / (1.208 \times 1.151) = 1.385 / 1.391 = 0.996$. The two vectors point almost the same way.
8. Repeat for banana = $[0.05, 0.1, 0.95]$: dot $= 0.045 + 0.080 + 0.095 = 0.220$, $\lVert \text{banana} \rVert = 0.957$, cosine $= 0.220 / (1.208 \times 0.957) = 0.190$. Low.

$$
\cos\theta = \frac{a \cdot b}{\lVert a \rVert\,\lVert b \rVert}
$$

In words: multiply matching entries and add them up, then divide by the two lengths, so only the direction counts and not the size.

The code below reproduces 0.996 and 0.19.

<Infographic
  src="/img/bits-llm/nlp-primer-lookup-and-cosine.svg"
  alt="Left: the one-hot vector for fox selects row 2 of a four-row embedding matrix. Right: the dot products, lengths and cosines for king against queen (0.996) and king against banana (0.190)."
  caption="Read the left half top to bottom for the lookup, then compare the green and red cards on the right."
/>

## Part 1: Text to numbers

The primer groups its terms into three parts. The first is everything needed to turn text into numbers: corpus, token, tokenization, vocabulary, OOV, one-hot vector, embedding, static versus contextual embedding, cosine similarity and semantic similarity. The second is how language models work: language model, autoregressive, encoder-decoder (seq2seq), encoder-only and decoder-only. The third is what LLMs are used for: NLU versus NLG, text classification, NER, POS tagging, machine translation, summarization and question answering. Each term below comes with an example and with why it matters for LLMs.

### Text basics: corpus, token, tokenization

Before a model can learn from text, the text must be collected and cut into units.

**Corpus.** A corpus is a large collection of text used to train or study a model. Corpora for LLMs mix web pages, books, code, papers and conversations. They are filtered and de-duplicated before use.

- Example: Llama 3 pre-training used about 15 trillion tokens.
- Why it matters for LLMs: model quality is largely set by corpus quality and coverage. A model rarely knows what its corpus lacked.

**Token.** A token is the basic unit a model reads and writes. A token can be a whole word, part of a word, a punctuation mark or even a single byte. Models count everything in tokens, not words.

- Example: "unhappiness!" becomes un | happi | ness | ! (4 tokens).
- Why it matters for LLMs: context length, API price and speed are all measured in tokens.

**Tokenization.** Tokenization is the process of splitting text into tokens and mapping each to an integer ID. Modern LLMs use byte-level BPE (byte-pair encoding), which learns frequent pieces from the corpus.

- Example: "hug" starts as its three bytes $[104, 117, 103]$, and learned merges turn it into one token, $[257]$.
- Why it matters for LLMs: the same sentence can cost very different numbers of tokens on different models, especially for Hindi or code.

:::note
Both examples are illustrative. Real splits and IDs depend on the learned vocabulary. OpenAI's `cl100k_base` vocabulary, for instance, splits "unhappiness!" as un | h | appiness | ! (still 4 tokens), and the ID a merged token receives depends on the order of the merges. The [tokenization chapter](/docs/bits/llm-for-gen-ai/session-1/tokenization) runs both.
:::

### Vocabulary and OOV words

Every model has a fixed list of tokens it can read and produce.

**Vocabulary (|V|).** The vocabulary is the complete, fixed set of tokens a model knows, each with an integer ID. It is decided when the tokenizer is trained and cannot change afterwards without retraining. |V| is the vocabulary size.

- Example (as listed in the course material): Llama 3 has $\lvert V \rvert = 128\,256$, Qwen3 about 151,669 and Gemma 3 262,144.
- Why it matters for LLMs: |V| sets the size of the embedding table and of the output layer. A larger |V| means fewer tokens per sentence but more parameters.

**OOV (out-of-vocabulary).** An OOV word is one the model's vocabulary does not contain. Older word-level models replaced such words with a single `[UNK]` (unknown) token and lost their meaning entirely.

- Example: word-level, "Transformerify" becomes `[UNK]`; subword, it becomes Transformer | ify; byte-level, never `[UNK]`.
- Why it matters for LLMs: byte-level BPE removes OOV. Any new word, name or emoji is split into known pieces, just at a higher token cost.

The third code block below shows exactly this: a word-level tokenizer maps "Transformerify" to `[UNK]` with ID 0, while a byte-level BPE tokenizer trained on the same 15 lines splits it into 6 pieces.

### Representing tokens as vectors

Neural networks need numbers. There are two ways to turn a token ID into a vector.

**One-hot vector.** A one-hot vector has length |V| and is all zeros except a single 1 at the token's ID. It identifies a token but says nothing about meaning: every pair of words is equally different.

- Example: with the vocabulary `[brown, dog, fox, jumps]`, "fox" is $[0, 0, 1, 0]$.
- Why it matters for LLMs: it is too large ($\lvert V \rvert = 128\text{K}$) and meaningless on its own. It is only a conceptual step: one-hot $\times E$ selects a row of the embedding matrix.

"Equally different" is exact, not a figure of speech. Any two different one-hot vectors have a dot product of 0, so their cosine similarity is 0. The code prints this.

**Embedding.** An embedding is a short, dense vector of learned numbers (length d) that represents a token. The values start random and are trained so that tokens used in similar ways end up with similar vectors.

- Example: "fox" is $[1.28, -0.20, -0.16, \dots]$. Llama 3 8B uses $d = 4096$, so the table $E$ is $\lvert V \rvert \times d \approx 525\text{M}$ parameters.
- Why it matters for LLMs: embeddings are the model's input. Everything the Transformer does starts from these vectors.

The exact figure is $128\,256 \times 4096 = 525\,336\,576$ parameters, printed by the first code block.

### Static versus contextual embeddings

Does a word get the same vector everywhere, or one that depends on the sentence?

**Static embedding.** A static embedding is one fixed vector per word, whatever the sentence. Older models such as word2vec and GloVe learned these from which words appear near each other.

- Example: "bank" in "river bank" and "bank" in "bank loan" get the same vector.
- Why it matters for LLMs: a static embedding cannot separate the meanings of the same word. It is still the starting point: an LLM's input embedding table is static.

**Contextual embedding.** A contextual embedding is a vector that depends on the surrounding words. Each Transformer layer mixes in information from the other tokens through attention, so the same word ends up with different vectors in different sentences.

- Example: "bank" (river) becomes v1, "bank" (money) becomes v2, and v1 ≠ v2.
- Why it matters for LLMs: this is what makes LLMs understand context. The hidden states inside an LLM are contextual embeddings.

The second code block makes this concrete. The input vectors for "bank" in the two sentences are identical (cosine 1.0). After one attention layer they differ.

### Measuring similarity between texts

Once text is a vector, closeness in meaning becomes a geometry question.

**Cosine similarity.** Cosine similarity measures the angle between two vectors, ignoring their length: $\cos\theta = (a \cdot b) / (\lVert a \rVert \lVert b \rVert)$. It ranges from $-1$ (opposite) through $0$ (unrelated) to $1$ (same direction).

- Example: sim(king, queen) is high; sim(king, banana) is low.
- Why it matters for LLMs: it is the standard score for comparing embeddings in search and retrieval.

With the hand-made vectors of the worked example, king and queen score $0.996$ and king and banana $0.19$. Scaling a vector does not change the score: king against $3 \times$ king is $1.0$, and king against $-$king is $-1.0$.

**Semantic similarity.** Semantic similarity is how close two pieces of text are in meaning, even with no shared words. It is computed by embedding both texts and taking their cosine similarity.

- Example: "How do I reset my password?" and "I forgot my login details" have high similarity but few shared words.
- Why it matters for LLMs: it is the basis of RAG (retrieval-augmented generation). Find the documents most similar in meaning to the user's question, then give them to the LLM.

Counting shared words shows why embeddings are needed. Those two questions share only "i" and "my", a word overlap of 2 out of 9 distinct words (0.222). A keyword search would rank them as weakly related.

:::warning
The high semantic similarity of the password pair is the source's claim. It was not measured here, because no sentence-embedding model was available offline when this chapter was tested. Only the word-overlap figure of 0.222 was computed.
:::

## Part 2: How language models work

### Language models and autoregression

This is the core idea behind every LLM.

**Language model (LM).** A language model assigns probabilities to sequences of tokens. Equivalently, it gives a probability distribution over the next token given the previous ones.

- Example: P("sidewalk" | "…standing on the") is high; P("banana" | "…standing on the") is low.
- Why it matters for LLMs: an LLM is exactly this, at large scale: a next-token probability model trained on trillions of tokens.

**Autoregressive.** Autoregressive generation produces one token at a time. Each new token is appended to the input and used to predict the next one, so output is produced left to right.

- Example: "So long and thanks for" gives "all", then "the", then "fish". Each step sees the previous output.
- Why it matters for LLMs: it explains why output streams word by word and why long answers are slow: one model pass per generated token.

The [next chapter](/docs/bits/llm-for-gen-ai/session-1/intro-to-llms) builds a small language model from counts and shows both the probability of a whole sentence and token-by-token generation.

### Transformer architecture families

There are three ways to arrange the Transformer, each suited to different tasks.

**Encoder-decoder (seq2seq).** An encoder reads the whole input; a decoder then generates the output while looking back at the encoder. It is built for input-to-output transformations.

- Example: the original Transformer (2017), T5 and BART; English to Hindi translation.
- Why it matters for LLMs: strong for translation and summarization, but less common for today's chat LLMs.

**Encoder-only.** An encoder-only model reads the full text in both directions at once and produces contextual embeddings. It does not generate text.

- Example: BERT and RoBERTa, used for sentiment, NER and embedding models.
- Why it matters for LLMs: still used for classification and for the embedding models behind RAG search.

**Decoder-only.** A decoder-only model reads left to right and predicts the next token; each token can only see earlier tokens. It generates text autoregressively.

- Example: GPT, Llama 3, Qwen3 and DeepSeek-V3.
- Why it matters for LLMs: it is the design of almost all modern LLMs and the focus of this course.

| Family | Sees | Generates? | Typical models | Typical job |
| --- | --- | --- | --- | --- |
| Encoder-decoder | whole input, then output left to right | yes | Transformer (2017), T5, BART | translation, summarization |
| Encoder-only | whole text, both directions | no | BERT, RoBERTa | classification, NER, embeddings |
| Decoder-only | only earlier tokens | yes | GPT, Llama 3, Qwen3, DeepSeek-V3 | chat, writing, code |

The [pre-training objectives chapter](/docs/bits/llm-for-gen-ai/session-2/pre-training-objectives) treats the three families in more depth.

## Part 3: What LLMs are used for

### Understanding versus generating text

There are two broad families of NLP tasks.

**NLU versus NLG.** Natural Language Understanding (NLU) extracts meaning from text: labels, entities, intent. Natural Language Generation (NLG) produces new text: answers, summaries, code.

- Example: NLU asks "Is this review positive?"; NLG asks "Write a reply to this review."
- Why it matters for LLMs: LLMs are generators, but they handle NLU too by generating the answer, for example the word "positive".

**Text classification.** Text classification assigns a label from a fixed set to a whole piece of text. It is the most common NLU task in industry.

- Example: sentiment (positive or negative), email (spam or not spam), support ticket (billing or technical).
- Why it matters for LLMs: with LLMs it is done by prompting. Compare P("positive" | prompt) with P("negative" | prompt), with no task-specific model.

### Word-level labelling tasks

Some tasks label individual words or spans, not the whole text.

**NER (named entity recognition).** NER finds names of real-world things in text and labels their type: person, organisation, location, date, amount and so on.

- Example: [Charles Darwin]PERSON published in [London]LOCATION in [1859]DATE.
- Why it matters for LLMs: it is used to extract structured data from documents such as invoices, contracts and reports. LLMs do it with prompts plus structured (JSON) output.

**POS tagging (part of speech).** POS tagging labels each word with its grammatical role: noun, verb, adjective and so on. The same word can take different tags in different sentences.

- Example: The/DET fox/NOUN jumps/VERB. "book" a flight is a VERB; read a "book" is a NOUN.
- Why it matters for LLMs: it is a classic NLP building block. LLMs learn this grammar implicitly, but it helps to understand how text is analysed.

### Generation tasks

These are tasks where the output is new text.

**Machine translation.** Machine translation converts text from one language to another while keeping its meaning.

- Example: English "Where is the station?" becomes Hindi "स्टेशन कहाँ है?".
- Why it matters for LLMs: it once needed dedicated seq2seq models. General LLMs now do it, with quality depending on how much of each language was in the corpus.

**Summarization.** Summarization produces a shorter text that keeps the key points of a longer one.

- Example: a 10-page report becomes a 5-bullet summary.
- Why it matters for LLMs: it is a top enterprise use of LLMs. It is limited by the context window and must be checked for faithfulness to the source.

**Question answering (QA).** QA answers a question in natural language, from the model's own knowledge or from supplied documents.

- Example: Q: Who wrote "The Origin of Species"? A: Charles Darwin.
- Why it matters for LLMs: RAG systems are QA over your own documents, adding retrieved context to reduce hallucination (confident but false output).

## Code you can run

:::note Added for this site
The three blocks below are not part of the primer. They check its examples with real libraries: NumPy 2.5.4, PyTorch 2.15.0 (CPU) and Hugging Face `tokenizers` 0.23.3, run on 2026-11-07. Each block is self-contained, seeded and runs in a few seconds offline.
:::

First, we reproduce the worked example: one-hot times E, cosine similarity, the Llama 3 embedding-table size and the word overlap of the password pair.

```python
import numpy as np

vocab = ["brown", "dog", "fox", "jumps"]
one_hot = np.eye(len(vocab), dtype=int)
print("one-hot 'fox':", one_hot[vocab.index("fox")].tolist())

E = np.array([[0.34, -0.18, -0.17],
              [0.92, 1.58, 1.30],
              [1.28, -0.20, -0.16],
              [-0.40, 0.97, -1.15]])
fox = one_hot[vocab.index("fox")]
print("one-hot x E:", (fox @ E).tolist())
print("row 2 of E: ", E[2].tolist())


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


print("cosine of two different one-hots:", cosine(one_hot[1], one_hot[2]))

print("dimensions: royal, person, fruit")
king = np.array([0.9, 0.8, 0.1])
queen = np.array([0.85, 0.75, 0.2])
banana = np.array([0.05, 0.1, 0.95])
print("sim(king, queen)  =", round(cosine(king, queen), 3))
print("sim(king, banana) =", round(cosine(king, banana), 3))
print("sim(king, -king)  =", round(cosine(king, -king), 3))
print("sim(king, 3*king) =", round(cosine(king, 3 * king), 3))

V, d = 128_256, 4096
print(f"Llama 3 8B embedding table: {V:,} x {d:,} = {V * d:,} parameters")
print(f"one-hot vector for one token: {V:,} numbers, of which 1 is non-zero")
print(f"1,000 extra tokens at d = {d:,}: {1000 * d:,} more parameters in the table")

a = set("how do i reset my password".split())
b = set("i forgot my login details".split())
print("shared words:", sorted(a & b), "word overlap (Jaccard):", round(len(a & b) / len(a | b), 3))
```

```text
one-hot 'fox': [0, 0, 1, 0]
one-hot x E: [1.28, -0.2, -0.16]
row 2 of E:  [1.28, -0.2, -0.16]
cosine of two different one-hots: 0.0
dimensions: royal, person, fruit
sim(king, queen)  = 0.996
sim(king, banana) = 0.19
sim(king, -king)  = -1.0
sim(king, 3*king) = 1.0
Llama 3 8B embedding table: 128,256 x 4,096 = 525,336,576 parameters
one-hot vector for one token: 128,256 numbers, of which 1 is non-zero
1,000 extra tokens at d = 4,096: 4,096,000 more parameters in the table
shared words: ['i', 'my'] word overlap (Jaccard): 0.222
```

**Reading the output.** The one-hot product and row 2 of E are identical, which is the whole point: the multiplication is a lookup. The cosine of two different one-hots is 0.0, so one-hot vectors carry no notion of "similar". King and queen give 0.996 and king and banana 0.19, matching the hand calculation. Scaling by 3 gives 1.0 and flipping the sign gives −1.0: cosine sees only direction. If sim(king, 3 × king) printed anything other than 1.0, the function would be measuring length too, and it would be wrong.

**Line by line.**

- `np.eye(len(vocab), dtype=int)` builds every one-hot vector at once: row k of the identity matrix is the one-hot vector for ID k.
- `fox @ E` is the conceptual one-hot $\times E$. Real models skip it and index the row directly, because multiplying by $128\,256$ zeros is wasted work.
- `len(a & b) / len(a | b)` is the Jaccard overlap: shared words divided by all distinct words. It is a keyword measure, which is why it scores the password pair low.

Next, we check the static-versus-contextual claim with a real PyTorch embedding table and one attention layer. The weights are random (untrained) but seeded.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
vocab = ["the", "river", "bank", "loan", "was", "full"]
ids = {w: i for i, w in enumerate(vocab)}
d = 8
embedding = nn.Embedding(len(vocab), d)
attention = nn.MultiheadAttention(embed_dim=d, num_heads=1, batch_first=True)


def vectors(sentence):
    tokens = torch.tensor([[ids[w] for w in sentence.split()]])
    static = embedding(tokens)
    mixed, weights = attention(static, static, static)
    return static[0], mixed[0], weights[0]


s1, s2 = "the river bank was full", "the bank loan was full"
static1, mixed1, w1 = vectors(s1)
static2, mixed2, w2 = vectors(s2)
pos1, pos2 = s1.split().index("bank"), s2.split().index("bank")

cos = nn.functional.cosine_similarity
with torch.no_grad():
    print("input embedding of 'bank', same in both:",
          torch.equal(static1[pos1], static2[pos2]))
    print("cosine of the two input vectors:",
          round(cos(static1[pos1], static2[pos2], dim=0).item(), 3))
    print("cosine after one attention layer:",
          round(cos(mixed1[pos1], mixed2[pos2], dim=0).item(), 3))
    print("distance between them after attention:",
          round((mixed1[pos1] - mixed2[pos2]).norm().item(), 4))
    print("attention weights from 'bank' in sentence 1:",
          [round(x, 2) for x in w1[pos1].tolist()])
    print("attention weights from 'bank' in sentence 2:",
          [round(x, 2) for x in w2[pos2].tolist()])
```

```text
input embedding of 'bank', same in both: True
cosine of the two input vectors: 1.0
cosine after one attention layer: 0.999
distance between them after attention: 0.0966
attention weights from 'bank' in sentence 1: [0.21, 0.11, 0.24, 0.22, 0.21]
attention weights from 'bank' in sentence 2: [0.2, 0.23, 0.15, 0.21, 0.21]
```

**Reading the output.** The input vectors for "bank" are exactly equal (`True`, cosine 1.0): the embedding table is static. After one attention layer the two vectors are no longer equal (distance 0.0966), because "bank" mixed in "river" in one sentence and "loan" in the other. The attention weights show the mixing: each row sums to 1 and spreads over all five tokens.

The surprise is how small the change is. A cosine of 0.999 means the two "bank" vectors are still almost identical. The layer is untrained, so its weights are close to uniform (0.11 to 0.24) and it has not learned that "river" and "loan" should pull "bank" in different directions. Attention makes context-dependence possible; training is what makes it meaningful. A real LLM also stacks dozens of such layers, not one.

**Line by line.**

- `nn.Embedding(len(vocab), d)` is the table E with one row per token. Calling it with IDs is the row lookup from the first block.
- `attention(static, static, static)` passes the same vectors as query, key and value, which is self-attention: every token looks at every token in its own sentence.
- `torch.equal(...)` tests exact equality, not closeness, so `True` proves the input vectors are the same numbers.

Finally, we compare a word-level tokenizer with a byte-level BPE tokenizer on the OOV example, using Hugging Face `tokenizers`.

```python
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

corpus = ["the transformer reads text", "the model reads tokens", "a transformer is a model"] * 5

word_tok = Tokenizer(models.WordLevel(unk_token="[UNK]"))
word_tok.pre_tokenizer = pre_tokenizers.Whitespace()
word_tok.train_from_iterator(corpus, trainers.WordLevelTrainer(special_tokens=["[UNK]"], show_progress=False))

byte_tok = Tokenizer(models.BPE())
byte_tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
byte_tok.train_from_iterator(corpus, trainers.BpeTrainer(
    vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))

print("corpus size in words:", sum(len(line.split()) for line in corpus))
print("word-level |V|:", word_tok.get_vocab_size())
print("byte-level |V|:", byte_tok.get_vocab_size())
for text in ["the model reads text", "Transformerify"]:
    w = word_tok.encode(text)
    b = byte_tok.encode(text)
    print(f"{text!r}")
    print(f"   word-level: {w.tokens} ids {w.ids}")
    print(f"   byte-level: {b.tokens} ({len(b.ids)} tokens)")
print("UTF-8 bytes of 'hug':", list("hug".encode("utf-8")))
```

```text
corpus size in words: 65
word-level |V|: 9
byte-level |V|: 289
'the model reads text'
   word-level: ['the', 'model', 'reads', 'text'] ids [4, 2, 3, 7]
   byte-level: ['the', 'Ġmodel', 'Ġreads', 'Ġtext'] (4 tokens)
'Transformerify'
   word-level: ['[UNK]'] ids [0]
   byte-level: ['T', 'rans', 'former', 'i', 'f', 'y'] (6 tokens)
UTF-8 bytes of 'hug': [104, 117, 103]
```

**Reading the output.** On a familiar sentence both tokenizers produce 4 tokens. On "Transformerify" the word-level tokenizer returns a single `[UNK]` with ID 0: the word is gone. The byte-level tokenizer returns 6 known pieces, so nothing is lost, at a higher token cost. The byte-level vocabulary is 289: the 256 single bytes plus 33 merges learned from this tiny corpus. The `Ġ` in front of "model" marks a leading space. The bytes of "hug" are 104, 117 and 103, as in the primer.

The word-level vocabulary has only 9 entries because the corpus has only 8 distinct words plus `[UNK]`. That is the trade-off in miniature: a tiny vocabulary that fails on any new word, against a larger one that never fails.

**Line by line.**

- `models.WordLevel(unk_token="[UNK]")` is a pure lookup table of whole words. Anything not in it becomes the unknown token.
- `initial_alphabet=pre_tokenizers.ByteLevel.alphabet()` seeds the BPE vocabulary with all 256 bytes, so every possible input already has a token before any merge.
- `vocab_size=300` is a ceiling, not a promise. Training stopped at 289 because no pair was left to merge.

## Try it in the lab

Move the angle between two vectors and watch the cosine follow it, because cosine similarity measures direction and nothing else.

<BitsCosineLab />

**What each control does.**

- **representation** switches between the dense vectors of the worked example (royal, person, fruit) and one-hot vectors over the vocabulary [king, queen, banana].
- **compare king with** picks vector $b$: queen, banana, $3 \times$ king or $-$king, or "custom angle".
- **angle between a and b** sets the angle directly, from 0 to 180 degrees in steps of 0.5; moving it switches to "custom angle".

**Try it yourself.**

1. Leave the defaults (dense, queen). The cosine is $0.996 = 1.385 / (1.208 \times 1.151)$, the number the first code block printed, and the angle is only $5.3$ degrees. Pick banana: the cosine drops to 0.190 and the angle opens to 79.0 degrees, because banana's weight sits on the fruit dimension that king barely uses.
2. Pick $3 \times$ king. Vector $b$ becomes $[2.7, 2.4, 0.3]$ and its length $3.625$, three times king's $1.208$, yet the cosine is $1.000$ at $0$ degrees. Pick $-$king and it is $-1.000$ at $180$ degrees. Length is divided out; only the direction is left.
3. Switch the representation to one-hot. Queen and banana now both score 0.000 at 90 degrees, so one-hot vectors cannot say that queen is closer to king than banana is. Then drag the angle to 60 degrees: the cosine reads 0.500, the answer to practice question 3, whose two vectors are 60 degrees apart.

## Common mistakes

- **Counting words instead of tokens.** Words feel like the natural unit, and English text has roughly one token per word. Prices, context limits and speed are all in tokens, and Hindi or code can need several times more tokens than words. Count tokens with the model's own tokenizer.
- **Thinking the input embedding already knows the context.** Hidden states inside an LLM are contextual, so it is tempting to believe every vector is. The input table is static: "bank" gets the same row in every sentence, as the second code block shows. Context arrives only through attention layers.
- **Treating cosine similarity as a probability.** It runs from −1 to 1 and looks like a confidence. It is only an angle. A score of 0.8 means nothing on its own; compare it with the scores of other candidates on the same embedding model.
- **Assuming a bigger vocabulary is free.** Fewer tokens per sentence sounds like pure gain. Every extra token adds a row to the embedding table and a column to the output layer: at $d = 4096$, $1000$ extra tokens cost $4\,096\,000$ parameters in each.
- **Believing encoder-only models are obsolete.** Chat LLMs are decoder-only, so BERT-style models feel old. They remain the cheap, strong choice for classification and for the embedding models behind RAG search.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> With the vocabulary [brown, dog, fox, jumps], what is the one-hot vector for "jumps", and which row of E does it select?</summary>

"jumps" has ID 3, so its one-hot vector is $[0, 0, 0, 1]$. Multiplying it by $E$ keeps only row 3, $[-0.40, 0.97, -1.15]$ in the example table. In words: the position of the single 1 is the row you read.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A word-level model, a subword model and a byte-level model each see the new word "Transformerify". What does each produce?</summary>

The word-level model produces `[UNK]` and loses the word. The subword model splits it into known pieces such as Transformer | ify. The byte-level model can always fall back to bytes, so it never produces `[UNK]`; it may need more tokens.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Compute the cosine similarity of $a = [1, 0, 1]$ and $b = [1, 1, 0]$ by hand.</summary>

Dot product: $1 \times 1 + 0 \times 1 + 1 \times 0 = 1$. Lengths: $\sqrt{2}$ each. Cosine $= 1 / (\sqrt{2} \times \sqrt{2}) = 1 / 2 = 0.5$. The vectors share one of their two directions, so they are halfway between unrelated (0) and identical (1).

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A team wants to label support tickets as billing or technical. Which architecture family and which LLM technique fit?</summary>

This is text classification, an NLU task. An encoder-only model such as BERT with a classification head is the cheap specialist choice. With an LLM, prompt it and compare P("billing" | prompt) with P("technical" | prompt), with no task-specific model. Choose by budget and accuracy on your own tickets.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Llama 3 8B has $d = 4096$ and $\lvert V \rvert = 128\,256$. If the vocabulary were doubled, how many parameters would the input embedding table gain, and what would you hope to get back?</summary>

The table is $\lvert V \rvert \times d$. Doubling $\lvert V \rvert$ adds $128\,256 \times 4096 = 525\,336\,576$ parameters to it (and as many again to an untied output layer). In return you hope for fewer tokens per sentence, which means shorter sequences, cheaper inference per sentence and better coverage of other languages. Whether the trade pays off has to be measured.

</details>

## Go deeper

These are listed in the course material and were not re-opened for this chapter.

- Dan Jurafsky and James H. Martin, *Speech and Language Processing*, 3rd edition draft (January 2026), chapters 2, 7 and 8.
- Jay Alammar and Maarten Grootendorst, *Hands-On Large Language Models*, chapters 1 to 3.
- Sebastian Raschka, *Build a Large Language Model (From Scratch)*, chapters 1 and 2.
- Hugging Face LLM course, chapter 6, section 5 (byte-pair encoding): https://huggingface.co/learn/llm-course/en/chapter6/5

## Check yourself

- [ ] I can trace a sentence from corpus to tokens, IDs and embedding vectors, and name the object at each step.
- [ ] I can compute a cosine similarity by hand and say why scaling a vector does not change it.
- [ ] I can explain why the input embedding of "bank" is the same in every sentence and where the contextual version comes from.
- [ ] I can say what a language model computes and why generation takes one model pass per token.
- [ ] I can match a task (classification, NER, POS tagging, translation, summarization, QA) to an architecture family and an LLM technique.

## Where to go next

- Next: [Introduction to LLMs and generative AI](/docs/bits/llm-for-gen-ai/session-1/intro-to-llms), which turns the language-model definition into a working probability calculation.
- Related: [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization), which trains the BPE tokenizers this chapter only touched.
