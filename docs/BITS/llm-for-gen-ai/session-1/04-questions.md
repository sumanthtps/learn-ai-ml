---
id: bits-llm-s1-questions
title: "Questions and answers: vocabulary building, BPE and embeddings"
sidebar_label: "4 · Questions and answers"
sidebar_position: 4
slug: /bits/llm-for-gen-ai/session-1/questions
description: "Questions raised at the end of the first class on vocabulary building, rare words, merge rules and embedding models, with the answers."
tags: [bits, llm]
---

> **Source:** BITS AIMLCZG536, question-and-answer period at the end of the first class

**In one line.** The tokenizer is built first and fixes the token IDs; the embedding table is built later, with the model; and a rare or misspelt word never needs a vocabulary entry of its own, because it can always be spelled out from smaller pieces.

:::tip Before you start

- You know how BPE builds a vocabulary of subwords ([Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization)).
- You know that token IDs index a table of embedding vectors ([Token embeddings and positional encoding](/docs/bits/llm-for-gen-ai/session-1/embeddings)).
- You know the basic terms of the field ([NLP primer](/docs/bits/llm-for-gen-ai/nlp-primer)).

Reading time: about 25 minutes. After this chapter you can:

- say in what order the tokenizer, the token IDs and the embeddings come into existence;
- predict how a word with a rare or unseen character is split, and what happens when a character is missing from the vocabulary;
- say whether an API embedding model and a model's own embedding layer are the same thing.

:::

## Vocabulary building and model training

**Does the whole corpus have to be processed to build the vocabulary before model training starts?**

Yes, it has to be like that. Every model builder first trains the tokenizer, and then, based on that tokenizer, trains the model. Building the vocabulary is part of pre-processing, and model training begins only after it is done.

## Do meaningless single characters belong in the vocabulary?

**After a BPE vocabulary is built, is there a step, such as lemmatisation, that filters out single characters that look meaningless, like b, g, h, n, p, s and u?**

No such step is needed, and the characters are there for a reason. Let us take the tasty example, where the word is written with a stretch of repeated a letters. Perhaps in your corpus that many a letters in a row have not come: a run of a has appeared at most two times. Then what do you get? T is one token, a is another token, a is another token, and probably as or ty is part of your vocabulary. You can combine them, right? The rare word gets one, two, three, four, five tokens. The rare word is represented by five tokens, but the rare word itself is not part of your vocabulary, because the vocabulary was built like this. This is where every character in the vocabulary gets its meaning: any rare word can be spelled out from them.

Now suppose the run of a letters had appeared many times in your corpus. Then the combination was merged during training. During inference, when you tokenize this tasty, it is tokenized using that learned piece, for example t, then a, then a, then a, then a, and a piece such as sty, if that character combination came in your corpus. So the single characters are not meaningless: they are what make the rare cases possible. Whether a character combination gets its own token depends only on whether it occurred often enough in the corpus.

A worked picture is in [Block 1 below](#code-you-can-run): with a minimum merge frequency of 2, the spelling taaasty becomes t, a, a, asty, while tasty stays one token.

**Is this useful for rare words, for example when parsing social media text?**

Yes, you are very correct. That is why today you can write anything in a chatbot, and we write so fast that we misspell, yet it still understands. One of the reasons is the tokenization process. Obviously there are other things as well, not only tokenization.

:::note Correction
The answer above says a rare word is built from characters. With a character-level vocabulary this works only if every character was seen when the vocabulary was built. A character that never appeared maps to an unknown token. Byte-level vocabularies avoid this completely; see the next sections and the demo in Block 2.
:::

## Who designs the tokenizer?

**Besides social media text, where else would a character-level or byte-level tokenizer help?**

When you develop an application, you do not train your tokenizer. You use the LLM, and LLMs are going to be used in all kinds of applications, so the people who train them take care of this, right from designing the tokenizer. As an application designer, you do not have to worry about it. If an LLM used a tokenizer that was unsuitable for social media text, it would simply not be useful there, and that is the worry of the model builder. These questions matter if you are going to train your own tokenizer and your own model, which is the case discussed here.

## From token IDs to embeddings

**The tokens become token IDs, token IDs fetch word embeddings, and the embedding plus the positional vector goes into the transformer. Where do these tables come from?**

Start with the chain. You have tokens, and they get converted into token IDs. For each token ID there is an embedding, and an embedding is not just a number: it is a vector.

Where do the token IDs come from? Suppose the vocabulary has 50,000 tokens, with IDs from 1 to 50,000. When the input prompt is tokenized, you get IDs such as 7, 8, 123 and 94. These come from the vocabulary you built while training the tokenizer. The token ID is assigned to every vocabulary entry one time, when the tokenizer is trained, and every token has its own position in that vocabulary. When you use the model later, you must use the same tokenizer the model was trained with.

The embeddings are a separate matter. The embedding layer generates them. A diagram taken from a textbook shows 50,000 embeddings ready next to the vocabulary. It is a little misleading, because it suggests that embeddings are created in advance for each word and stored beside the tokenizer.

:::note Added for this site
The embedding table does exist as a matrix with one row per vocabulary entry. It is a set of weights inside the model, created with the model and learned during its training. Only the rows for the IDs in the prompt are used on a given forward pass. Block 3 below shows both facts.
:::

**Are the token embeddings already created, so that we only retrieve them by ID?**

Treat it in two moments. During training, the table is created and learned. During inference, whatever sentence you give as a prompt gets tokenized, you take the token IDs, and from those IDs you fetch the token embeddings for your sentence. Use the words token embeddings, not word embeddings. Say each token has 10 dimensions, such as whether it is an animal, a noun or a verb. With 50 tokens in the vocabulary the table is $50 \times 10$. That matrix already exists, and you retrieve the rows using the token IDs. The positional embedding is then added, and the result is given as input to the transformer for processing. Only the tokens in your input get processed by the transformer.

:::note Correction
The dimensions are not named ahead of time as animal, noun or verb. Those are only an intuition for what a dimension might capture. The values in each row are learned numbers without labels.
:::

**Is the token embedding the output we get from BPE?**

No. BPE only gives you tokens. Think of two parts: a BPE trainer and a BPE segmenter. The trainer gives you the vocabulary, and each vocabulary entry has a token ID, which is just an index: index one is one word, index two is another. BPE is a tokenizer, so its job ends there. For example, the word fox could be the 50th entry in that list, and it stays the 50th. During inference, BPE helps you pick up that ID. The embeddings are then created by the embedding layer. BPE gives only the tokenizing part.

**Is it the same with every library?**

It varies. When you use an open model through Hugging Face, you get the tokenization. When you use OpenAI, you do not see tokenization; you directly get the embedding. So the implementation varies with how a library wraps code around BPE and what it gives you as output. These are two different things.

**If BPE is the tokenizer, must the same tokenizer have been used during training to create the token embeddings?**

Yes. Otherwise there will be unknown tokens. If some rare token is not part of the vocabulary, an unknown token, also called an out-of-vocabulary token, will still be generated.

## How are words split into subwords?

**How do we decide whether a word is split into two subwords or three?**

That is what the BPE algorithm does. You do not decide. Different algorithms do it in different ways, and BPE does it in the way just explained. There are many algorithms and we cannot cover them all, so the popular one, BPE, was explained.

## Does every LLM use the same corpus?

**If every LLM is trained on its own corpus, why are the answers to the same search almost the same?**

Every LLM has a different corpus. You are asking common things in English, and all LLMs are now trained on almost the same kinds of things, so a lot of the corpus overlaps. That does not mean everything is the same. Try asking a model that is not trained on Hindi to answer in Hindi, and it will not give the same output.

## Embeddings and the corpus

**If the corpus is already available as embedding vectors, can different LLMs reuse them?**

The training runs are different, and embeddings are generated after, or rather during, training. A corpus is never trained; a model is trained. Embeddings are created while training the model, not while training the tokenizer. The tokenizer gives only the tokenized vocabulary. Some providers publish embeddings. For example, OpenAI offers an embedding model through its API. It is already trained on their corpus, and you can use those embeddings for your own application.

## Does BPE only add tokens?

**Is BPE just adding more tokens for the same words, so that we get a finer and more accurate result?**

In everyday language, yes. Technically, BPE is subword-based tokenization. We do not treat each word as one unit. We pick frequently occurring combinations of characters, which are called subwords. This also means rare words need no tokens of their own: apologetic, apologise and apology have the same semantic meaning, so they share the same stem. Try to understand it in the technical way, so that you can answer in a technical way whenever required.

## The embedding layer is trained with the model

**Does the embedding layer get trained while training the LLM itself, rather than using a static, pre-existing embedding such as word2vec?**

Yes. Nobody uses word2vec now.

**Are the OpenAI embeddings trained on the whole internet corpus on which the OpenAI models were trained?**

Yes, probably. What their corpus covers you have to check: for example, English only, or also Thai, Malay, Hindi or Marathi. Generally we deal with English text. For other languages, such as German, different embeddings are available. Every open-source model has its own embedding table, and when you tokenize, the libraries create those embeddings automatically. The first hands-on webinar makes that flow clearer.

OpenAI embeddings are used as the example because they are publicly available. The OpenAI models are not available, but you can use the OpenAI embeddings. They trained their model, created the embeddings while training, and then published them.

**Are these embeddings trained with skip-gram or continuous bag of words?**

No. They have not published the way they trained, but you can think of it as a contextual embedding. Skip-gram and similar algorithms are static. Encoder-based algorithms, such as BERT, give contextual embeddings. A decoder can also capture context while it is trained. The OpenAI embeddings could be encoder-only embeddings, or you can use a decoder model directly. They are already trained models, so the embedding layer is up to date.

**There are two kinds of embeddings: the embedding layer, and the output vectors after the transformer layers. Which one do we get from an API?**

That is covered in the remaining slides. What matters here is this: when you develop an application you can convert your input to embeddings with any model. When you use a model, you must follow the same input pre-processing as in training. That means converting the text into tokens, and then the tokens into token embeddings. With OpenAI you give text directly and the intermediate steps are cut down. That is what is meant by OpenAI embeddings.

:::note Correction
An embedding model behind an API is its own network, trained so that a whole text maps to one useful vector. It is not simply the first lookup table of a chat model. The vectors it returns come from the end of its transformer layers, and not from the input embedding layer. The input embedding layer is used inside the model and is never returned to you.
:::

**If we use an API, for example GPT-5, does the API do all these steps on the text we send?**

Yes. The API tokenizes the text, converts it into embeddings and runs the model, and that is why we do not see the clear picture. In this course the open-source models are used, where you see everything step by step. We will not do training from scratch, which we cannot do. One assignment is on continued pre-training: take open weights, for example a Llama model, and continue the training from there.

## Word bank and the token embedding

**For a word such as bank, which can mean a river bank or a financial bank, does the token embedding stay the same, and only the contextual embedding differ?**

Several concepts are mixed in this question. The embeddings have already captured those meanings, we can say. How every model was trained we do not know, and even the open models do not always release their details. But when we use them we are getting good results, and that is what we assume.

Theoretically, you get contextual embeddings from encoder-based models. Decoder models can capture context while training, but with limitations. In a decoder, causal masking means the model cannot look into the future during training, while an encoder-only model can look into the future, and so gives very rich contextual embeddings. Decoder-only models can give them too. So we assume the models create their embeddings in a decoder-based way. Not every model publishes those details, so for us the libraries give the embeddings. Theoretically, this is what happens. If you want to build anything from scratch, you need to know how to use Llama, Qwen or any other open model.

:::note Added for this site
To answer the question directly: the row fetched from the embedding table for the token bank is the same for both meanings. The difference appears only after the transformer layers, where the surrounding words change the vector. This is why the first lookup is called a static or token embedding, and the later vectors contextual.
:::

## Misspelt words inside the vocabulary

**If a misspelling such as tasty with extra a letters becomes part of the vocabulary, how does the model correct it and understand the real word?**

Nothing is wrong. A vocabulary is a vocabulary: it is created in advance and is static. If tasty with that spelling becomes part of the vocabulary, and the input comes again in future, it will be understood.

**But if the vocabulary has a wrong word, how does it interpret the correct one?**

Do not call it a wrong word. A subword structure is being followed, simple as that. If a letter a occurs four times in a row, does it get an individual token? That depends on whether four a letters occurred often enough in the corpus. There is nothing right and wrong here. Right and wrong is for us, when we look at the whole text.

## Course material and the examination

**Where are the slides, and what will be available in the examination?**

All the slides are uploaded on the course portal. The next deck is uploaded before the next class, maybe earlier. The annotated slides, with a lot of handwritten annotation, are also uploaded for study. In the examination you do not get the annotated slides. Whatever is on the portal is what you get in the examination, which is an open-book examination, and the slides are already there.

## Unknown tokens

**If the vocabulary is built with a minimum-frequency threshold, how does a rare real word get included?**

It is not included. There will be an unknown token, UNK. Every model has its own way to represent it: one may call it OOV, another UNK. In both cases it is one token.

**Real-world text has many unknown words. How do we decode that?**

That will be a problem. You will not get correct output. All the frontier models have a very large vocabulary size. As an exercise, search for the 2026 models and find their vocabulary size, if published. That is why these models are massive and why their vocabulary is very large. Nowadays we do not see gibberish; otherwise the model would start hallucinating and giving arbitrary answers. But yes, there will be a problem.

:::note Correction
A larger vocabulary reduces the problem, but the common fix is different. Byte-level tokenizers, such as the one in the GPT family, start from the 256 possible byte values. Any text can be spelled out in bytes, so no input is ever out of vocabulary. Block 2 below shows that a never-seen character is spelled as several byte tokens, and the text decodes back exactly.
:::

## Which books and sources to follow

**Which textbook or materials should we follow along with the slides?**

The handout lists the reference books. Two textbooks are followed first: Hands-on Large Language Models by Jay Alammar and Maarten Grootendorst, and the classic Speech and Language Processing by Jurafsky and Martin, a Stanford professor, in its January 2026 draft. New versions of that book keep coming, with an August version available and perhaps a 2027 version coming. Both are very good, but this area changes very fast. The other book is Build a Large Language Model (From Scratch) by Sebastian Raschka, for anyone who wants to understand something from the very beginning. That level is not taught here, because we cannot train a model here.

Follow Sebastian Raschka's blog and magazine as well. He summarises the current architectures, and otherwise you would have to go and read each paper. You can follow the blogs of Jurafsky and Martin too, which carry the latest information. Then follow the research papers, and Substack is a good place to follow. Look at the handout and the textbooks, and follow those authors and their websites, where you will keep seeing the latest versions or notebooks.

**Is a hard copy worth buying?**

No, it is not a good idea, because things are changing so fast. If you want to invest, it is up to you. The Jurafsky and Martin book is online only. The hard copy is not available, and they change it every year, sometimes with two versions a year.

## Code you can run

The demos below use `tokenizers` 0.23.3 and PyTorch 2.15.0. Both run offline in seconds.

### Block 1: a minimum frequency decides which spellings get a token

We train a small BPE vocabulary three times, changing only the minimum frequency a merge needs, then split four spellings.

```python
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

corpus = (
    ["the tasty pie was tasty and the pie was nice"] * 20
    + ["a tasty stew is tasty and a nice stew is hot"] * 20
    + ["she ate the pie and the stew"] * 20
    + ["taaasty"]
)

def build(min_frequency):
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(
        vocab_size=60, min_frequency=min_frequency, special_tokens=["[UNK]"]
    )
    tok.train_from_iterator(corpus, trainer)
    return tok

for mf in (1, 2, 30):
    tok = build(mf)
    print(f"min_frequency={mf}  vocabulary size={tok.get_vocab_size()}")
    for word in ["tasty", "taaasty", "taaaaasty", "tast\u00e9y"]:
        print(f"  {word:10s} -> {tok.encode(word).tokens}")
```

**Reading the output.** With a minimum frequency of 1, the single occurrence of taaasty is merged into one token, and taaaaasty is cut as taa, aa, asty. With a minimum of 2 (and also 30) the rare spelling falls back to single letters plus the learned piece asty, so taaasty costs 4 tokens and taaaaasty costs 6. The common word tasty stays one token in all three runs, since it appears 80 times. The fourth word has an e with an acute accent that never appeared in the corpus, and it becomes `[UNK]` in all three runs. The vocabulary shrinks from 40 to 37 to 32 entries.

**Line by line.**

- `Tokenizer(models.BPE(unk_token="[UNK]"))` is a character-level BPE. A character it has never seen can only map to the unknown token.
- `min_frequency` is the threshold on how often a pair must occur before it is merged. This is the hyperparameter of the question on unknown tokens.
- `vocab_size=60` is only a ceiling. Training stops earlier when no pair passes the threshold, so the sizes printed are 40, 37 and 32.

### Block 2: a byte-level tokenizer has no unknown token

We train the same kind of vocabulary on bytes, then encode text it never saw, including a Hindi word.

```python
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders

corpus = (
    ["the tasty pie was tasty and the pie was nice"] * 20
    + ["a tasty stew is tasty and a nice stew is hot"] * 20
    + ["she ate the pie and the stew"] * 20
)

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=400,
    min_frequency=2,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
)
tok.train_from_iterator(corpus, trainer)
print("vocabulary size:", tok.get_vocab_size())

for text in ["tasty", "taaaasty", "café", "तेज"]:
    enc = tok.encode(text)
    back = tok.decode(enc.ids)
    print(f"{text!r}: {len(enc.ids)} tokens for {len(text.encode())} bytes, unk={'[UNK]' in enc.tokens}, round trip ok={back.strip() == text}")
    print("   ", enc.tokens)
```

**Reading the output.** Tasty is one token. The rare spelling takes 6 tokens, and the unseen accented word takes 6 tokens for 5 bytes, while the Hindi word takes 10 tokens for 9 bytes. In every case the flag `unk` is `False` and the round trip is exact. The first token printed for most words is the space symbol, added by the prefix-space option. Text far from the training data is expensive, because it falls back to roughly one token per byte, but it is never lost.

**Line by line.**

- `ByteLevel.alphabet()` gives all 256 byte symbols as the starting vocabulary, which is why no input is out of vocabulary.
- `add_prefix_space=True` puts a space symbol before the first word, so the learned token for tasty is the one with the space attached.
- `back.strip() == text` removes that added leading space before comparing the decoded text.

### Block 3: the embedding table belongs to the model, not to the tokenizer

We create the table twice with different seeds, look up the IDs 7, 8, 123 and 94, and take one training step.

```python
import torch
from torch import nn

ids = torch.tensor([7, 8, 123, 94])
vocab_size, d = 200, 6

for seed in (0, 1):
    torch.manual_seed(seed)
    layer = nn.Embedding(vocab_size, d)
    print(f"seed {seed}: id 7 starts as", [round(x, 3) for x in layer(ids)[0].tolist()])

print("matrix shape:", tuple(layer.weight.shape))
print("rows used by this prompt:", layer(ids).shape[0], "of", vocab_size)
print("trainable:", layer.weight.requires_grad)

target = torch.zeros(d)
opt = torch.optim.SGD(layer.parameters(), lr=0.5)
before = layer.weight[7].detach().clone()
loss = ((layer(ids[:1])[0] - target) ** 2).sum()
loss.backward()
opt.step()
changed = (layer.weight[7] != before).any().item()
print("row 7 changed by one training step:", changed)
print("loss before step:", round(loss.item(), 4))
```

**Reading the output.** The same ID 7 starts as a different vector for each seed, so the numbers are not fixed by the tokenizer. The matrix has 200 rows of 6 numbers, a prompt of four tokens uses only 4 rows, and the weights are trainable. One gradient step changed row 7, so the rows are learned from the loss, which is why the embeddings come into being with the model.

**Line by line.**

- `nn.Embedding(vocab_size, d)` is the table. Its shape is fixed by the tokenizer's vocabulary size, but its values are not.
- `layer(ids)` selects rows by ID. No other row takes part.
- `loss.backward()` followed by `opt.step()` changes only the rows that were looked up.

## Check yourself

- I can say that the tokenizer is trained before the model, and that its IDs are fixed once the vocabulary is built.
- I can explain why a rare or misspelt word is split into smaller pieces instead of getting its own token.
- I can say what a minimum merge frequency does to a rare spelling, and what happens to a character that was never seen.
- I can say that the embedding table is created and learned with the model, and that BPE only gives IDs.
- I can say why an API embedding model is a different network from the input table of a chat model.

## Where to go next

- Next chapter in this track: [Pre-training: LM head and context length](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length).
- Related: [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization) for BPE by hand, and [Token embeddings and positional encoding](/docs/bits/llm-for-gen-ai/session-1/embeddings) for the table lookups.
