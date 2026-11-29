---
id: bits-llm-embeddings
title: "Token embeddings and positional encoding"
sidebar_label: "3 · Embeddings"
sidebar_position: 3
slug: /bits/llm-for-gen-ai/session-1/embeddings
description: "How an LLM turns token IDs into vectors with an embedding table, what an embedding is, and how positional encodings (sinusoidal, learned, rotary) tell the model where each token sits."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';
import BitsEmbeddingLookupLab from '@site/src/components/viz/BitsEmbeddingLookupLab';

> **Source:** BITS AIMLCZG536, Module 1 (Introduction to LLMs)

**In one line.** A model reads numbers, not words: each token ID picks one learned row from an embedding table, and a position signal is added to that row so that word order counts.

:::tip Before you start

- You know that an LLM predicts the next token from the tokens before it ([Introduction to LLMs and Generative AI](/docs/bits/llm-for-gen-ai/session-1/intro-to-llms)).
- You know what a vocabulary, a token and a token ID are, and how BPE builds them ([Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization)).
- You can read a small matrix and multiply a row by a column ([NLP primer](/docs/bits/llm-for-gen-ai/nlp-primer)).

Reading time: about 25 minutes. After this chapter you can:

- turn a sentence into token IDs and then into an $n \times d$ input matrix by hand, and check it with PyTorch;
- say what an embedding is, why it is trained rather than fixed, and why the lookup table is called static;
- explain why the model needs position information, and compute a sinusoidal encoding for small $d$.

:::

## In 30 seconds

A neural network can only multiply numbers, so every token has to become a list of numbers first. Think of a library card catalogue: each token ID is a drawer number, and the drawer holds that token's card of numbers. The model opens one drawer per token, in order, and stacks the cards. Because the cards say nothing about where a word sits in the sentence, a position stamp is added to each one.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Token ID | The index of a token in the vocabulary | "fox" is ID 2 in a 6-word vocabulary |
| Special token | A helper token with its own ID that is not ordinary text | ID 9, the end-of-text token, marks where one document ends |
| Embedding | A vector of numbers that captures the meaning of a token | cat is $[0.9, 0.1]$ on the axes animal and not animal |
| Embedding table $E$ | A matrix with one learned row per vocabulary token, shape $\lvert V \rvert \times d$ | 6 tokens with 3 numbers each: a $6 \times 3$ table |
| $d$ (embedding dimension) | How many numbers describe each token | 3 in the toy example, 768 in the original BERT |
| Static embedding | A vector that is the same for a token wherever it appears | "bank" gets one row, river or money |
| Contextual embedding | A vector that changes with the surrounding words | "bank" after "river" differs from "bank" after "loan" |
| Positional encoding | Numbers added to say where a token sits | position 1 adds $[0.8415, 0.5403, 0.01, 1.0]$ when $d = 4$ |

<Infographic
  src="/img/bits-llm/embeddings-token-lookup.svg"
  alt="Text fox jumps over dog becomes token IDs [2, 3, 5, 1], the embedding layer looks up rows of E to build the 4 x 3 input X, and position vectors are added. A second panel shows cat, dog, puppy, apple and banana in a two-dimensional embedding space, with the cosine similarity of close and distant pairs."
  caption="Read the top row left to right for the pipeline. The bottom panel is the embedding space: similar words have similar rows, with cosine similarity close to 1."
/>

## The idea in plain words

Imagine giving a calculator the sentence "fox jumps over dog". It cannot do anything with letters. First the tokenizer replaces each token by its ID: $[2, 3, 5, 1]$. IDs are numbers, but they are labels, not meanings. ID 5 is not "bigger" than ID 2 in any useful sense.

So the model keeps a table $E$ with one row of numbers for each token in the vocabulary. To read a token, it takes the row whose number is the token's ID. The rows start as random numbers. Training nudges them until tokens used in similar ways have similar rows.

One problem remains. The rows say nothing about order, and attention, the part of the transformer that lets tokens exchange information, has no built-in sense of order. So a position signal is added to every row.

## Worked example, step by step

We use the vocabulary built from "The quick brown fox jumps over the lazy dog", lowercased and sorted alphabetically, and a 6-row slice of its embedding table with $d = 3$.

1. **Vocabulary and IDs.** The unique words sorted are brown, dog, fox, jumps, lazy, over, quick, the. They get IDs 0 to 7. So "The brown dog" becomes $[7, 0, 1]$.
2. **Special tokens.** Add `<|unk|>` as ID 8 and `<|endoftext|>` as ID 9. "The brown cat" becomes $[7, 0, 8]$, because "cat" is not in the vocabulary.
3. **Text to IDs for the embedding example.** "fox jumps over dog" becomes $[2, 3, 5, 1]$.
4. **Pick rows from $E$.** Row 2 (fox) is $[1.28, -0.20, -0.16]$. Row 3 (jumps) is $[-0.40, 0.97, -1.15]$. Row 5 (over) is $[-2.84, -0.78, -1.41]$. Row 1 (dog) is $[0.92, 1.58, 1.30]$.
5. **Stack them in input order.** The result $X$ has $n = 4$ rows and $d = 3$ columns, a $4 \times 3$ matrix.
6. **One-hot view.** The one-hot vector for fox is $[0, 0, 1, 0, 0, 0]$. Multiplying it by $E$ gives $0 \times \text{row}_0 + 0 \times \text{row}_1 + 1 \times \text{row}_2 + \dots$, which is row 2. So a lookup gives exactly what a one-hot multiplication gives, without the 15 multiplications by zero.
7. **Add position.** Position vectors need the same length as the token rows, so switch to a table with $d = 4$. In "fox jumps over fox" the fox row is $[0.4681, -0.1577, 1.4437, 0.2660]$ in both slot 0 and slot 3. Slot 0 adds $[0, 1, 0, 1]$ and gives $[0.4681, 0.8423, 1.4437, 1.2660]$. Slot 3 adds $[0.1411, -0.9900, 0.0300, 0.9996]$ and gives $[0.6092, -1.1477, 1.4737, 1.2656]$. Same word, different input rows.

In words: an ID selects a row, rows stack into the input, and a position vector added to each row makes the same word look different in different places.

The code section reproduces every one of these numbers.

<Infographic
  src="/img/bits-llm/embeddings-add-position.svg"
  alt="Tables for the four-number embedding rows of fox, jumps, over and fox, the sinusoidal position rows for slots 0 to 3, and the sums for the two fox slots: [0.4681, 0.8423, 1.4437, 1.2660] and [0.6092, -1.1477, 1.4737, 1.2656]"
  caption="Compare the two fox rows in the left table (identical) with the two sums at the bottom (different): the position vector is the only thing that changed."
/>

## Tokens to token IDs

This is where the previous step ends. Once the vocabulary is built, every token has a fixed ID. At inference time the tokenizer does not compute anything new. It looks each token up. With the vocabulary above, "The brown dog" is $[7, 0, 1]$: the = 7, brown = 0, dog = 1.

The IDs were assigned once, when the tokenizer was trained, and they never change afterwards. The tokenizer is trained before the model. It produces the vocabulary, the merge rules and the IDs. It does not produce embeddings. The IDs are indexes into the embedding table, which the model learns later.

## Adding special context tokens

A vocabulary also holds special tokens. Each has its own ID, and none is ordinary text. Two common ones are an unknown token, for text the vocabulary cannot represent, and an end-of-text token, placed between documents so the model knows where one ends and the next begins.

The exact special tokens differ from model to model: a Llama-style model and a Mistral-style model use different ones. That is why you always use a model with its own vocabulary and its own tokenizer. Feed a model IDs from another tokenizer and the IDs point at the wrong rows.

If many unknown tokens reach a model, its output will be wrong: the model cannot reason about text it was never able to read.

:::note Correction
An unknown token belongs to vocabularies whose base units are characters or words. Byte-level BPE, used by most recent GPT, Llama and Qwen models, starts from all 256 byte values, so every possible string can be written in known tokens and no unknown token is needed. Rare text still costs more tokens, but it is never unreadable.
:::

## Token IDs to token embeddings

A neural network needs numbers. Tokenization alone turns a sentence into token strings and IDs, which are still not useful numbers. The next step turns each ID into a vector, a list of numbers, and the vector should carry meaning rather than be arbitrary.

## What an embedding is: the embedding space

Take a two-dimensional embedding space, a simple X and Y. Every word is defined in just two dimensions: animal and not animal, and things like that. In such a space the words that are similar to each other, with a similar meaning, are clustered together. Cat, dog and puppy belong to the animal category, so they sit close together. Similarly, apple and banana belong to the fruit category. There is some similarity between them, so they are clustered together too.

This is the end goal of embedding creation, of the embedding algorithms: every word that gets an embedding lands near the words that mean something similar.

So what is an embedding? It is a vector of numbers. But these numbers are not arbitrary, random numbers. They capture the meaning of the words. That is the end of the embedding algorithm: the word gets a vector, and the vector holds its meaning.

Picture each dimension as a feature: "animal", "newborn", "human", "plural". Each word gets a score per feature. In a real model the dimensions are not labelled like this. The features are learned, and they rarely line up with words a person would choose.

## Contextual and static embeddings

An embedding that changes when the context changes is called a **contextual embedding**. If the context changes, the vector numbers change too. Take "bank": in one sentence it is a financial bank, in another a river bank. Depending on the corpus, each use generates a different contextual embedding.

The opposite is a **static embedding**. Irrespective of its meaning, "bank" gets the same embedding every time.

## From the tokenizer to the embedding layer

Now, how does this relate to the input of the transformer? After tokenization, the input has to be given to the transformer, so it has to be converted into embeddings. There is no separate encoder model that generates contextual embeddings here. There is a component called the **embedding layer**.

The pipeline is: a tokenizer gives token IDs, and the embedding layer takes the token IDs and generates the embeddings. This is what is used in practice. The example is very small: a text is converted into token IDs, which is the job of the tokenizer.

The embedding layer owns the **embedding matrix**. Its size is vocabulary size multiplied by embedding dimension, $\lvert V \rvert \times d$. Every model has its own embedding dimension. The original BERT has 768. Every model publishes its embedding dimension, and $d$ is a very important number. $\lvert V \rvert$ is the vocabulary size.

## The embedding matrix and the lookup

The embedding matrix is randomly initialised at first, so it holds random numbers. It has one row for each token ID. The toy example has a vocabulary of just six tokens, with $d = 3$.

Fox has token ID 2, so that row of the matrix is picked up. With $d = 3$, the three numbers in that row are the embedding for the word fox. Jumps has token ID 3, so row 3 is picked up, and that is the embedding for jumps. Rows are numbered from 0, so row 2 is the third row from the top. The numbers you see in the input are the same numbers that sit in the table.

In today's LLMs the embedding layer is nothing but a lookup in an embedding matrix.

While the model trains, this matrix starts random and is a trainable parameter. At the end of training it holds a meaningful embedding vector for every word, so that during inference the correct numbers come out.

| ID | token | dim 1 | dim 2 | dim 3 |
| --- | --- | --- | --- | --- |
| 0 | brown | 0.34 | -0.18 | -0.17 |
| 1 | dog | 0.92 | 1.58 | 1.30 |
| 2 | fox | 1.28 | -0.20 | -0.16 |
| 3 | jumps | -0.40 | 0.97 | -1.15 |
| 4 | lazy | -1.16 | 0.33 | -0.63 |
| 5 | over | -2.84 | -0.78 | -1.41 |

## The input is N by D

Think of the input as the token IDs multiplied by the embedding matrix. The result is the embedding for each input, so the input is now $n$ by $d$, while $E$ is vocabulary by $d$. Understand this from the matrix-multiplication side. Strictly, $X$ is not "X multiplied by E": the layer is generating $X$ from $E$ by picking rows. Mathematically, this equals multiplying a one-hot matrix by $E$:

$$
X = \text{OneHot}(\text{ids})\, E
$$

In words: a one-hot row has a single 1 at the token's ID, so the product keeps exactly that row of $E$ and nothing else. Libraries skip the multiplication and index the row directly. Understand the shapes from the matrix side: $E$ is vocabulary by $d$, and $X$ is $n$ by $d$.

There are four tokens in this example, and each token has three dimensions, so the input becomes a 4 by 3 matrix, which goes to the transformer. For each word there is a row of three numbers:

| token | dim 1 | dim 2 | dim 3 |
| --- | --- | --- | --- |
| fox | 1.28 | -0.20 | -0.16 |
| jumps | -0.40 | 0.97 | -1.15 |
| over | -2.84 | -0.78 | -1.41 |
| dog | 0.92 | 1.58 | 1.30 |

In reality the input length (the sequence length) is very large, and $d$ is also very large.

## Questions a reader would ask about embeddings

**Are token IDs part of the tokenizer?** Yes. The IDs are part of the tokenizer itself.

**Does the embedding carry context information?** After training, it carries some. The vectors are shaped by training on text, so the numbers capture something about how words are used.

:::note Correction
The input table is static. Row `k` is the same vector for token `k` in every sentence, so "bank" starts as one vector in both sentences. Contextual vectors appear only after attention, in the hidden states inside the transformer blocks. Training shapes the static rows, but they never see a particular sentence.
:::

**Is vector plus meaning the same as an embedding?** Embeddings are vectors, nothing else. The numbers in those vectors have somehow captured the meaning.

**How can the same table give "bank" a different sense in a river sentence?** Because it happens during training. Recall transformer training: every parameter gets updated. Here the embedding matrix $E$ is a parameter and gets updated, and that is how a bit of context is added. It is not as good as in encoder-only architectures, but a decoder can also create contextual embeddings in this way.

**What is the usual dimension?** The dimension varies from model to model, so check the model. The original BERT has 768 dimensions, and every other model has its own.

## Types of embeddings

There are different types of embeddings: document embeddings, sentence embeddings, word embeddings and token embeddings.

Token embeddings are used as the input to LLMs. There are different algorithms and ways to create a document embedding. For example, the doc2vec algorithm creates document embeddings. For sentence embeddings there is something called a sentence transformer, which is used to create them.

## Positional embeddings

A reader would ask: can the token IDs act as the positional embedding? The input path has two parts. To the token embedding we add a position embedding, and then the input embedding is created. The simple, naive form of position embedding is the one you have already learnt. Over time, the algorithm has evolved: the original transformer used sinusoidal encoding, not just an index.

If you used an index, you might think token IDs could serve as position. They cannot. A token ID points into the vocabulary: zero is some word, one is another word, and so on. That mapping is fixed. The order in which the tokens arrive differs from input to input, and position represents that order. In no case can the token ID serve as the positional embedding.

Nor can we simply use an index. Take the input "I am using an LLMs for inference": this is position one, this is position two, then three, four, five and so on. In a very naive, classical, theoretical form you can use this position as an embedding, but it has its own disadvantage.

The original transformer used sinusoidal encoding, with fixed sine and cosine functions, as you learnt in your DNN course. Then GPT-2 and BERT changed this: they used a learned position embedding. They created a position embedding vector whose size is equal to the size of the token embedding vector, and created it randomly. During training, along with the token embedding, the position embedding was learned too.

But that is also no longer in use. What is used today is the rotary position embedding, RoPE, and it is taught in detail in the third module. The older schemes need no repetition, because they are not in use, and sinusoidal encoding was already covered with the original transformer.

RoPE is a very mathematics-intensive algorithm, and it is explained in the third module in as simple a way as possible. That is all about position embedding.

## Token plus positional, not word embedding

A reader might think the input is token embedding plus word embedding. It is token embedding plus positional embedding. There is nothing called a word embedding in this path.

The next important topic is the language modelling head, which starts the next chapter ([Positional encoding, the language-modelling head and context length](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length)).

## More from the course material

The course slides add the following points to the lecture.

### Are all the embeddings computed and stored in advance?

A reader would ask this, because diagrams often draw tens of thousands of embedding vectors sitting next to the model. The matrix $E$ does exist in full: all $\lvert V \rvert$ rows are part of the model's learned weights. But nothing is computed per input and stored. For a prompt, only the rows of the tokens in that prompt are looked up. And the rows are filled in during model training, not during tokenizer training. Tokenizer training only yields the vocabulary and the token IDs.

### Why not use the token ID itself as the vector?

The ID is one arbitrary number. ID 5 is not closer in meaning to ID 4 than to ID 0. A learned row of $d$ numbers can place similar tokens close together. A single label cannot.

### Static and contextual embeddings, in older models

word2vec, with its skip-gram and CBOW training methods, produces static embeddings. BERT-style encoders produce contextual embeddings. Nobody uses word2vec today as the input layer of an LLM.

Why do encoder-only models give richer contextual vectors than decoder-only ones? An encoder sees the tokens to the left and to the right of each position. A decoder uses causal masking, so during training a position cannot look into the future. Its hidden states are still contextual, but only from the left.

Embedding services sold through an API, such as OpenAI's embedding endpoints, are separate models. You send text, and tokenization plus embedding happen on the server, so the pipeline is hidden. Check which languages such a model covers (Hindi, Marathi, Thai and so on) before you rely on it.

Different LLMs are trained on different corpora, so their outputs differ. A model never trained on Hindi cannot answer well in Hindi. The corpus is not trained; the model is trained on it.

### Positional encoding in detail

Attention looks at a set of vectors, not a sequence. Without help, "fox jumps over dog" and "dog jumps over fox" look the same to it, apart from which row is where. In "fox jumps over fox", both foxes get the identical row from $E$. The code below shows both effects.

The input to the first transformer block is the sum

$$
x_i = E[\text{id}_i] + p_i
$$

In words: the vector for the token at position $i$ is its embedding row plus a position vector for slot $i$. Adding requires equal sizes, so the position vector has the same length $d$ as the token embedding.

| Scheme | Used in | What it is |
| --- | --- | --- |
| Learned positional embeddings | GPT-2, BERT | A trainable lookup table with one vector per position, added to the token embeddings. Randomly initialised and learned along with the token embeddings. |
| Sinusoidal encodings | The original Transformer | Fixed sine and cosine functions at several frequencies, added to the token embeddings. Nothing is learned. |
| Rotary Positional Embeddings (RoPE) | Llama, Qwen, DeepSeek | Not added to the input. It rotates the query and key vectors inside every attention layer, so attention scores depend on relative position. |

The sinusoidal formula, for position $\text{pos}$ and dimension pair $i$, is

$$
PE(\text{pos}, 2i) = \sin\!\left(\frac{\text{pos}}{10000^{2i/d}}\right) \quad\text{and}\quad PE(\text{pos}, 2i+1) = \cos\!\left(\frac{\text{pos}}{10000^{2i/d}}\right)
$$

In words: each pair of dimensions is a sine and a cosine of the position, each pair turning at its own speed, so every position gets a unique pattern. For $d = 4$ and position 1, the first pair uses speed 1 and the second uses speed $1/100$. That gives $[\sin 1, \cos 1, \sin 0.01, \cos 0.01] = [0.8415, 0.5403, 0.01, 1.0]$.

RoPE acts on queries and keys inside attention rather than on the input, and it makes scores depend on how far apart two tokens are. Its derivation belongs to the third module.

:::note Added for this site
The learned-table scheme has a hard limit that the code below shows: a table with 8 position rows has no row for position 8. Feeding a 9th token raises an `IndexError`. This is one concrete reason a model has a maximum context length, which the next chapter covers.
:::

## Code you can run

All blocks ran on 2026-11-08 with Python 3, PyTorch (CPU) and Hugging Face `tokenizers`, from the scratchpad virtual environment. Each block is self-contained, seeded and offline.

First we build the toy vocabulary with the `tokenizers` library, add two special tokens and turn sentences into IDs.

```python
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.normalizers import Lowercase

corpus = "The quick brown fox jumps over the lazy dog"
words = sorted(set(corpus.lower().split()))
vocab = {w: i for i, w in enumerate(words)}
vocab["<|unk|>"] = len(vocab)
vocab["<|endoftext|>"] = len(vocab)
print("vocabulary:", vocab)

tok = Tokenizer(WordLevel(vocab, unk_token="<|unk|>"))
tok.normalizer = Lowercase()
tok.pre_tokenizer = Whitespace()

for text in ["The brown dog", "fox jumps over dog", "The brown cat"]:
    enc = tok.encode(text)
    print(f"{text!r:22} -> {enc.tokens} -> {enc.ids}")

doc_a = tok.encode("fox jumps over dog").ids
doc_b = tok.encode("the lazy dog").ids
eot = vocab["<|endoftext|>"]
stream = doc_a + [eot] + doc_b
print("two documents joined:", stream)
print("decoded:", tok.decode(stream, skip_special_tokens=False))
```

```text
vocabulary: {'brown': 0, 'dog': 1, 'fox': 2, 'jumps': 3, 'lazy': 4, 'over': 5, 'quick': 6, 'the': 7, '<|unk|>': 8, '<|endoftext|>': 9}
'The brown dog'        -> ['the', 'brown', 'dog'] -> [7, 0, 1]
'fox jumps over dog'   -> ['fox', 'jumps', 'over', 'dog'] -> [2, 3, 5, 1]
'The brown cat'        -> ['the', 'brown', '<|unk|>'] -> [7, 0, 8]
two documents joined: [2, 3, 5, 1, 9, 7, 4, 1]
decoded: fox jumps over dog <|endoftext|> the lazy dog
```

**Reading the output.** The eight words get IDs 0 to 7 in alphabetical order, so the = 7, brown = 0, dog = 1, as in the worked example. "cat" was never seen, so it becomes ID 8, the unknown token. The 9 in the joined stream is the end-of-text token sitting between the two documents. If "The" came out as `<|unk|>`, the lowercasing step would be missing.

**Line by line.**

- `WordLevel(vocab, unk_token="<|unk|>")` is a word-level model, chosen so the IDs match the hand example. Real LLMs use BPE models from the same library.
- `vocab["<|endoftext|>"] = len(vocab)` gives the special token the next free ID. Special tokens live in the same ID space as ordinary ones.
- `skip_special_tokens=False` keeps the end-of-text token visible when decoding; by default many decoders hide special tokens.

Next we place five words in a two-dimensional embedding space and measure which pairs sit close together. The five vectors are chosen by hand for illustration, not learned.

```python
import numpy as np

words = {
    "cat": [0.9, 0.1],
    "dog": [0.8, 0.2],
    "puppy": [0.95, 0.05],
    "apple": [0.1, 0.9],
    "banana": [0.05, 0.95],
}
dims = ["animal", "not animal"]
for w, v in words.items():
    print(f"{w:7}", dict(zip(dims, v)))

def cosine(a, b):
    a, b = np.array(a), np.array(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

pairs = [("cat", "dog"), ("cat", "puppy"), ("apple", "banana"), ("cat", "apple"), ("dog", "banana")]
for a, b in pairs:
    print(f"cosine({a}, {b}) = {cosine(words[a], words[b]):.3f}")
```

```text
cat     {'animal': 0.9, 'not animal': 0.1}
dog     {'animal': 0.8, 'not animal': 0.2}
puppy   {'animal': 0.95, 'not animal': 0.05}
apple   {'animal': 0.1, 'not animal': 0.9}
banana  {'animal': 0.05, 'not animal': 0.95}
cosine(cat, dog) = 0.991
cosine(cat, puppy) = 0.998
cosine(apple, banana) = 0.998
cosine(cat, apple) = 0.220
cosine(dog, banana) = 0.293
```

**Reading the output.** Cosine similarity is $1$ for vectors that point the same way and 0 for vectors at right angles. Cat, dog and puppy all score above 0.99 with each other, and so do apple and banana. An animal and a fruit score about 0.2 to 0.3. A real model learns tens or hundreds of such dimensions, and none of them has a label. If cat and apple scored 0.99, the two clusters would not be separated.

**Line by line.**

- `a @ b / (np.linalg.norm(a) * np.linalg.norm(b))` is the dot product divided by the two lengths, so only direction matters.
- The numbers in `words` are illustrations. They were typed by hand to make the clusters visible.

Now we load the $6 \times 3$ table into `nn.Embedding`, look up the four rows, and check the lookup against the one-hot multiplication.

```python
import torch
import torch.nn as nn

E_values = torch.tensor([
    [0.34, -0.18, -0.17],
    [0.92, 1.58, 1.30],
    [1.28, -0.20, -0.16],
    [-0.40, 0.97, -1.15],
    [-1.16, 0.33, -0.63],
    [-2.84, -0.78, -1.41],
])
vocab_size, d = E_values.shape
emb = nn.Embedding(vocab_size, d)
with torch.no_grad():
    emb.weight.copy_(E_values)

ids = torch.tensor([2, 3, 5, 1])
X_lookup = emb(ids)
print("E shape:", tuple(emb.weight.shape), " ids:", ids.tolist())
print("X by lookup (n x d):")
print(X_lookup.detach().numpy().round(2))

one_hot = nn.functional.one_hot(ids, num_classes=vocab_size).float()
print("one-hot shape:", tuple(one_hot.shape))
X_matmul = one_hot @ emb.weight
print("identical to one-hot @ E:", torch.equal(X_lookup, X_matmul))

fox_twice = emb(torch.tensor([2, 3, 5, 2]))
print("fox at position 0 == fox at position 3:", torch.equal(fox_twice[0], fox_twice[3]))

torch.manual_seed(0)
fresh = nn.Embedding(vocab_size, d)
print("fresh random row for fox:", fresh.weight[2].detach().numpy().round(4))
print("trainable:", fresh.weight.requires_grad, " parameters:", fresh.weight.numel())
```

```text
E shape: (6, 3)  ids: [2, 3, 5, 1]
X by lookup (n x d):
[[ 1.28 -0.2  -0.16]
 [-0.4   0.97 -1.15]
 [-2.84 -0.78 -1.41]
 [ 0.92  1.58  1.3 ]]
one-hot shape: (4, 6)
identical to one-hot @ E: True
fox at position 0 == fox at position 3: True
fresh random row for fox: [-0.3414  1.853   0.4681]
trainable: True  parameters: 18
```

**Reading the output.** The four rows of $X$ are the fox, jumps, over and dog rows of the table, in input order, so $X$ is $4 \times 3$. The lookup and the one-hot product agree exactly (`True`, not merely close). The two foxes in "fox jumps over fox" get the same vector: the table alone is static and blind to position. A fresh table starts with random values and has $6 \times 3 = 18$ trainable parameters. If the lookup row for fox were $[0.92, 1.58, 1.30]$, you would be counting IDs from 1 instead of 0.

**Line by line.**

- `emb.weight.copy_(E_values)` overwrites the random start with the toy values, inside `torch.no_grad()` so PyTorch does not record it as a training step.
- `one_hot @ emb.weight` is the $(4 \times 6) \times (6 \times 3)$ product. It wastes $4 \times 5 \times 3 = 60$ multiplications by zero, which is why real code indexes instead.
- `fresh.weight.requires_grad` is `True`: the table is an ordinary trainable parameter that gradient descent updates.

Next we add a sinusoidal position vector to each row, using a seeded table with `d = 4`, and see the two foxes become different. We also build a learned position table and show its hard limit.

```python
import torch
import torch.nn as nn

def sinusoidal(n_positions, d):
    pos = torch.arange(n_positions).unsqueeze(1).float()
    i = torch.arange(0, d, 2).float()
    angle = pos / (10000 ** (i / d))
    pe = torch.zeros(n_positions, d)
    pe[:, 0::2] = torch.sin(angle)
    pe[:, 1::2] = torch.cos(angle)
    return pe

torch.manual_seed(0)
emb = nn.Embedding(6, 4)
pe = sinusoidal(4, 4)
print("token table E (6 x 4):")
print(emb.weight.detach().numpy().round(4))

ids = torch.tensor([2, 3, 5, 2])
tok = emb(ids)
x = tok + pe
print("fox jumps over fox, token rows:")
print(tok.detach().numpy().round(4))
print("plus position, x_i = E[id_i] + p_i:")
print(x.detach().numpy().round(4))
print("same fox row twice before adding position:", torch.equal(tok[0], tok[3]))
print("same fox vector twice after adding position:", torch.equal(x[0], x[3]))
print("difference between the two foxes:", (x[3] - x[0]).detach().numpy().round(4))

learned = nn.Embedding(8, 4)
print("learned position table:", tuple(learned.weight.shape), "trainable:", learned.weight.requires_grad)
print("learned position row 0 at the start:", learned.weight[0].detach().numpy().round(4))
try:
    learned(torch.tensor([8]))
except IndexError as err:
    print("position 8 in a table of 8 rows:", type(err).__name__)
```

```text
token table E (6 x 4):
[[-1.1258 -1.1524 -0.2506 -0.4339]
 [ 0.8487  0.692  -0.316  -2.1152]
 [ 0.4681 -0.1577  1.4437  0.266 ]
 [ 0.1665  0.8744 -0.1435 -0.1116]
 [ 0.9318  1.259   2.005   0.0537]
 [ 0.6181 -0.4128 -0.8411 -2.316 ]]
fox jumps over fox, token rows:
[[ 0.4681 -0.1577  1.4437  0.266 ]
 [ 0.1665  0.8744 -0.1435 -0.1116]
 [ 0.6181 -0.4128 -0.8411 -2.316 ]
 [ 0.4681 -0.1577  1.4437  0.266 ]]
plus position, x_i = E[id_i] + p_i:
[[ 0.4681  0.8423  1.4437  1.266 ]
 [ 1.0079  1.4147 -0.1335  0.8883]
 [ 1.5274 -0.8289 -0.8211 -1.3162]
 [ 0.6092 -1.1477  1.4737  1.2656]]
same fox row twice before adding position: True
same fox vector twice after adding position: False
difference between the two foxes: [ 1.411e-01 -1.990e+00  3.000e-02 -4.000e-04]
learned position table: (8, 4) trainable: True
learned position row 0 at the start: [-0.2159 -0.7425  0.5627  0.2596]
position 8 in a table of 8 rows: IndexError
```

**Reading the output.** The token rows for the two foxes are identical: `True`. After the position vector is added, they differ: `False`, and the difference is the position vector for slot 3 minus the one for slot 0. These are the numbers from step 7 of the worked example. The learned table is an ordinary trainable table too, with random rows at the start. It has only 8 rows, so position 8 does not exist. If the sum used a position table with a different $d$, the addition would fail with a shape error.

**Line by line.**

- `angle = pos / (10000 ** (i / d))` builds a $4 \times 2$ grid of angles, one column per dimension pair. Broadcasting does the outer product.
- `pe[:, 0::2]` and `pe[:, 1::2]` write sines into even columns and cosines into odd ones, as in the formula.
- `x = tok + pe` adds one position row to each token row, slot by slot.
- `learned(torch.tensor([8]))` asks for the ninth row of an eight-row table, which does not exist.

Finally we check the sinusoidal values against the hand calculation, and show that a self-attention layer cannot tell word order apart without positions.

```python
import math
import torch
import torch.nn as nn

def sinusoidal(n_positions, d):
    pos = torch.arange(n_positions).unsqueeze(1).float()
    i = torch.arange(0, d, 2).float()
    angle = pos / (10000 ** (i / d))
    pe = torch.zeros(n_positions, d)
    pe[:, 0::2] = torch.sin(angle)
    pe[:, 1::2] = torch.cos(angle)
    return pe

pe = sinusoidal(4, 4)
print("sinusoidal PE, 4 positions x d=4:")
print(pe.numpy().round(4))
by_hand = [math.sin(1), math.cos(1), math.sin(1 / 100), math.cos(1 / 100)]
print("position 1 by hand:", [round(v, 4) for v in by_hand])
print("matches:", torch.allclose(pe[1], torch.tensor(by_hand)))

torch.manual_seed(0)
emb = nn.Embedding(6, 4)
attn = nn.MultiheadAttention(embed_dim=4, num_heads=1, batch_first=True)
attn.eval()

def run(ids, add_positions):
    x = emb(torch.tensor([ids]))
    if add_positions:
        x = x + pe[: len(ids)]
    out, _ = attn(x, x, x)
    return out[0]

fox_dog = [2, 3, 5, 1]
dog_fox = [1, 3, 5, 2]
with torch.no_grad():
    for flag in [False, True]:
        a = run(fox_dog, flag)
        b = run(dog_fox, flag)
        same = torch.allclose(a[0], b[3], atol=1e-6)
        print(f"positions={flag!s:5}  'fox' vector in both sentences equal: {same}")
    a = run([2, 3, 5, 2], True)
    print("fox jumps over fox, with positions, two fox outputs equal:",
          torch.allclose(a[0], a[3], atol=1e-6))
```

```text
sinusoidal PE, 4 positions x d=4:
[[ 0.      1.      0.      1.    ]
 [ 0.8415  0.5403  0.01    1.    ]
 [ 0.9093 -0.4161  0.02    0.9998]
 [ 0.1411 -0.99    0.03    0.9996]]
position 1 by hand: [0.8415, 0.5403, 0.01, 1.0]
matches: True
positions=False  'fox' vector in both sentences equal: True
positions=True   'fox' vector in both sentences equal: False
fox jumps over fox, with positions, two fox outputs equal: False
```

**Reading the output.** Row 1 of the table is exactly the hand calculation. The first pair of columns turns fast ($\sin 1$, $\sin 2$, $\sin 3$), the second pair turns 100 times slower ($0.01$, $0.02$, $0.03$), so no two positions share a pattern.

The key result is the middle pair of lines. Without positions, the attention output for "fox" is identical in "fox jumps over dog" and "dog jumps over fox": attention saw the same set of tokens and ignored their order. With positions added, the two differ, and the two foxes in "fox jumps over fox" also become distinguishable.

**Line by line.**

- `torch.allclose(a[0], b[3], ...)` compares fox at position 0 in one sentence with fox at position 3 in the other. Without positions they match because self-attention treats its input as a set: shuffling the inputs only shuffles the outputs.
- `attn(x, x, x)` is self-attention: queries, keys and values all come from the same rows.

## Try it in the lab

Pick a token for each of four slots and watch the input row change, because the input is the embedding row plus a position vector that depends only on the slot.

<BitsEmbeddingLookupLab />

**What each control does.**

- **slot 0 to slot 3** choose the token in each slot of the input, from the six toy tokens. Each choice picks one row of the $6 \times 4$ table by its ID.
- **position** switches between no position vector and the sinusoidal position vector added to each slot.

**Try it yourself.**

1. Leave the defaults: fox, jumps, over, fox with sinusoidal position. Slot 0 shows the input $[0.4681, 0.8423, 1.4437, 1.2660]$ and slot 3 shows $[0.6092, -1.1477, 1.4737, 1.2656]$, the step 7 numbers. The footer says the two input rows are different, because the position rows for slot 0 and slot 3 are different.
2. Set position to none. The two fox rows become $[0.4681, -0.1577, 1.4437, 0.2660]$ and the footer says identical. Without a position signal the model cannot tell the first fox from the last.
3. Keep position on and change slot 0 to dog (ID 1). The token row is $[0.8487, 0.6920, -0.3160, -2.1152]$. Slot 0 adds the position row $[0, 1, 0, 1]$, so the input is $[0.8487, 1.6920, -0.3160, -1.1152]$. Slot 0 always adds exactly 1 to dimensions 2 and 4, whatever the token.

## Common mistakes

- **Calling the embedding layer a multiplication.** It feels right because the maths writes `OneHot(ids) E`. In code it is an index: take row `k`. Think "lookup", and remember the one-hot form only as an equivalent way to write it.
- **Thinking the input embedding is contextual.** Trained embeddings look clever, so it is tempting to believe "bank" already differs by sentence at the input. It does not: row `k` is fixed. Context enters through attention, in the hidden states.
- **Using one model's tokenizer with another model.** Both produce integers, so it looks harmless. The special tokens and IDs differ, so the IDs index the wrong rows. Always load the tokenizer published with the model.
- **Using the token ID as the position.** Both are integers per token, so it feels like one number could do both jobs. The ID is fixed by the vocabulary, while position is where the token sits in this input. Add a separate position vector.
- **Writing "token embedding plus word embedding".** Words feel more natural than tokens. The input is token embedding plus positional embedding, and there is nothing called a word embedding on this path.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> With the $6 \times 3$ table in this chapter, what is the input matrix for "dog over fox"?</summary>

The IDs are dog = 1, over = 5, fox = 2, so $[1, 5, 2]$. Take rows 1, 5 and 2 in that order: $[0.92, 1.58, 1.30]$, $[-2.84, -0.78, -1.41]$, $[1.28, -0.20, -0.16]$. The result is a $3 \times 3$ matrix, because $n = 3$ and $d = 3$.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why can the token ID not be used as the position of a token?</summary>

The ID is fixed by the vocabulary: "fox" is ID 2 in every sentence. Position is where the token sits in this input, which changes from sentence to sentence. In "fox jumps over fox", both foxes have ID 2 but positions 0 and 3.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Compute the sinusoidal encoding for position 2 with $d = 4$, and say why the last value is so close to 1.</summary>

The first pair uses speed 1: $\sin 2 = 0.9093$, $\cos 2 = -0.4161$. The second pair uses speed $1/100$: $\sin 0.02 = 0.02$, $\cos 0.02 = 0.9998$. The second pair turns 100 times more slowly, so at position 2 its angle is only $0.02$ radians, and the cosine of a tiny angle is almost 1. These are the values printed in row 2 by the code.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A model has $d = 2048$ and a vocabulary of 50,000 tokens. How many parameters are in its embedding table?</summary>

The table has one row per token and $d$ numbers per row: $50\,000 \times 2048 = 102\,400\,000$ parameters. All of them are trainable.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> A model with learned position embeddings has a table of 8 position rows. A prompt arrives with 9 tokens. What happens, and how would sinusoidal encoding behave differently?</summary>

The ninth token asks for row 8 of an eight-row table, which does not exist, so the lookup raises an `IndexError` (the last line of the position code). A sinusoidal encoding is a formula, so it can produce a vector for any position. That does not mean the model handles long inputs well: it was only trained on the positions it saw. The limit is on what the model has learned, not on the formula.

</details>

## Go deeper

These are listed in the course material for this module. They were not re-opened for this page.

- Dan Jurafsky and James H. Martin, *Speech and Language Processing*, 3rd edition draft (January 2026), chapters 2, 7 and 8.
- Jay Alammar and Maarten Grootendorst, *Hands-On Large Language Models*, chapters 1 to 3.
- Sebastian Raschka, *Build a Large Language Model (From Scratch)*, chapters 1 and 2. Its token-ID and embedding examples follow the same steps as this chapter.
- Hugging Face LLM course, chapter 6, section 5 (huggingface.co/learn/llm-course/en/chapter6/5).

## Check yourself

- [ ] I can turn a sentence into token IDs and an $n \times d$ input matrix by hand.
- [ ] I can explain why a lookup and a one-hot multiplication give the same rows.
- [ ] I can say what an embedding is and why the input embedding is static while contextual vectors appear inside the transformer.
- [ ] I can explain why neither the token ID nor a plain index serves as position.
- [ ] I can compute a sinusoidal positional encoding for a small $d$ and name the three positional schemes.

## Where to go next

- Next: [Questions on tokenization and embeddings](/docs/bits/llm-for-gen-ai/session-1/questions) answers the questions that came up around tokens, IDs and embeddings.
- Continues in: [Positional encoding, the language-modelling head and context length](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length) recaps this chapter and then turns the final hidden state back into next-token probabilities.
- Related: [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization) explains how the vocabulary and IDs used here are built.
