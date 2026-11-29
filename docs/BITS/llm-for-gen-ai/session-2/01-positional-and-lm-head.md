---
id: bits-llm-lm-head-and-context
title: "Positional encoding, the language-modelling head and context length"
sidebar_label: "1 · Positional encoding, LM head"
sidebar_position: 1
slug: /bits/llm-for-gen-ai/session-2/lm-head-and-context-length
description: "How a transformer turns its final hidden state back into next-token probabilities with the language-modelling head (unembedding plus softmax), why that head reuses the embedding matrix, and what context length limits."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';
import BitsLmHeadLab from '@site/src/components/viz/BitsLmHeadLab';

> **Source:** BITS AIMLCZG536, Module 1 (Introduction to LLMs)

**In one line.** At the far end of a transformer, the last hidden vector is multiplied by the transposed embedding table to give one score per vocabulary token, softmax turns the scores into probabilities, and the whole loop runs inside a fixed context length.

:::tip Before you start

- You know how token IDs become rows of an embedding table and how a position vector is added ([Token embeddings and positional encoding](/docs/bits/llm-for-gen-ai/session-1/embeddings)).
- You know that a language model predicts the next token from the tokens before it ([Introduction to LLMs and Generative AI](/docs/bits/llm-for-gen-ai/session-1/intro-to-llms)).
- You can multiply a $1 \times d$ row by a $d \times V$ matrix and know that the result is $1 \times V$.

Reading time: about 30 minutes. After this chapter you can:

- recap the language-modelling task and the three positional schemes in a few sentences;
- compute the logits, the probabilities and the parameter count of a language-modelling head, with and without weight tying;
- explain why only the last position is used at inference, why training uses every position, and what context length limits.

:::

## In 30 seconds

At the end of the transformer, every token has a hidden vector of $d$ numbers. To predict the next token, the model must produce one number per word in the vocabulary, tens of thousands of them. Think of a quiz show: the model holds up its final card and compares it with every drawer in the card catalogue it used at the start. The closer the match, the higher the score. Softmax turns the scores into percentages, and the best one is the next word. The number of tokens that fit in the quiz at once is the context length.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Hidden state | The vector a token has at the output of a transformer layer, size $1 \times d$ | $h = [1.0, 0.5, 0.0]$ |
| LM head | The unembedding layer plus softmax, placed on top of the final layer | turns $h$ into probabilities |
| Unembedding matrix | The $d \times \lvert V \rvert$ matrix that maps a hidden state to one score per token | $E$ transposed |
| Logits | Raw scores, one per vocabulary token, the input to softmax | `[0.25, 1.71, 1.18, ...]` |
| Softmax | Turns scores into positive numbers that sum to 1 | dog gets 0.478 |
| Greedy decoding | Pick the token with the highest probability | dog |
| Weight tying | Using the embedding table again as the output matrix | 18 parameters instead of 36 in the toy head |
| Teacher forcing | In training, feed the true next token instead of the predicted one | the right word goes in, whatever the model guessed |
| Context length | The most tokens the model can process at once | input plus output must fit inside it |

<Infographic
  src="/img/bits-llm/embeddings-pipeline.svg"
  alt="The path from text to next token: fox jumps over dog becomes IDs [2, 3, 5, 1], the IDs pick rows of E (6 x 3 in the toy, 128,256 x 4096 in Llama 3 8B), position is added, transformer blocks produce h, the LM head computes h E^T with the tied matrix, softmax gives probabilities, and the chosen token is appended to the input"
  caption="Follow the top row left to right, then the bottom row right to left; the dashed red arrow is generation looping back."
/>

## The idea in plain words

After many transformer layers, each position holds a hidden vector of $d$ numbers. The model is a language model, so it needs a probability for every token in the vocabulary. A vector of $d$ numbers is far too small for that, because the vocabulary has tens of thousands of tokens.

The fix is a projection: multiply the hidden vector by a $d \times V$ matrix and get $V$ scores. That matrix is the embedding table turned on its side. A token whose embedding row points the same way as the hidden vector gets a high score. Softmax then turns the scores into probabilities that sum to 1.

## Worked example, step by step

We reuse the 6-token, $d = 3$ table from the embeddings chapter, and a final hidden state $h = \begin{bmatrix} 1.0 & 0.5 & 0.0 \end{bmatrix}$.

1. **Shapes.** $h$ is $1 \times 3$. The unembedding matrix is $E^T$, which is $3 \times 6$. The product is $1 \times 6$: one score per token.
2. **Score for dog.** $1.0 \times 0.92 + 0.5 \times 1.58 + 0 \times 1.30 = 1.71$.
3. **Score for brown.** $1.0 \times 0.34 + 0.5 \times (-0.18) + 0 = 0.25$.
4. **All six scores.** brown 0.25, dog 1.71, fox 1.18, jumps 0.085, lazy -0.995, over -3.23.
5. **Exponentiate.** $e^{0.25} = 1.284$, $e^{1.71} = 5.529$, $e^{1.18} = 3.254$, $e^{0.085} = 1.089$, $e^{-0.995} = 0.370$, $e^{-3.23} = 0.040$. They add up to 11.565.
6. **Divide by the sum.** Dog gets $5.529 / 11.565 = 0.478$. Over gets $0.040 / 11.565 = 0.003$.
7. **Pick.** Greedy decoding takes the largest probability, dog.

In words: each score is a dot product of the final vector with one row of the table, and softmax turns the six scores into six probabilities that sum to 1.

<Infographic
  src="/img/bits-llm/embeddings-worked-example.svg"
  alt="The 6 x 3 embedding table, the 4 x 3 input X built from IDs [2, 3, 5, 1], the one-hot view of fox, and the LM head scores for h = [1.0, 0.5, 0.0]: logits 0.25, 1.71, 1.18, 0.085, -0.995, -3.23 and probabilities 0.111, 0.478, 0.281, 0.094, 0.032, 0.003"
  caption="Start with the ID arrow at the top, then drop to the LM head band: the same six rows that built X are scored against h."
/>

## Recap: language modelling, tokenization and embeddings

Before the new material, a recap. The discussion started with the probabilistic language model, which is a very old concept. It was implemented with n-gram models, then with neural networks, which we call a neural language model. Language modelling can also be implemented with RNNs, or any recurrent models. Today the same language-modelling task is implemented with the transformer architecture.

What is language modelling? Finding the probability of the next token. Basically, next-token prediction is the language-modelling task.

Then came the building blocks of LLMs. Tokenization has many algorithms, and the most popular today is byte-pair encoding, some variants of it, and byte-level byte-pair encoding. Then token embeddings and positional embeddings were covered. So we have tokens and an input, and we tokenize the input with one of the tokenization algorithms.

The same tokenizer also gives the output in the form of token IDs. While the tokenizer is trained, the vocabulary is built up. Every model comes with its own tokenizer: first the vocabulary is built with the tokenizer algorithm, then the same algorithm tokenizes the training corpus, then the model is trained, and then the model is published. We receive it through open channels (open-weight or open-source models) or as a hosted API.

Then come the embeddings. What are they? We want to convert tokens, which are characters of any language, into numbers. We do not want a single scalar per token. We want a vector of values in which every dimension can represent some characteristic of that token. The example used for this is only illustrative, to understand what the dimensions are. It is important to understand this notion: every dimension of an embedding stands for one characteristic of the token.

In reality we do not know what the dimensions mean, because they are trained automatically. We cannot visualise what each dimension holds, such as how much cat scores on an "animal" dimension. The picture is only for intuition.

Next is the embedding layer, which converts token IDs into embeddings, and those embeddings go to the transformer as its input. Look at the embeddings: the same word appearing in different positions has the same embedding value. That is how the embedding layer in decoder-only LLMs works. So a positional embedding is added to the token embedding, to bring in the position information of the text.

For example, take "fox jumps over fox". Fox comes in the first position and again in the fourth position. Both get the same token embedding, but the position embedding differs because the positions differ.

That is embedding. The token embeddings are not fixed. They are learned during training of the model, so the embedding matrix becomes a trainable parameter. Compare the convolutional neural network: with statistical image processing, the filter had fixed values for every task, but later, as neural networks evolved, filters became learnable parameters. Similarly, the embedding matrix that converts token IDs into token embeddings is a learnable parameter of the model. That is how the token embeddings are learned.

## Positional embeddings, recapped

The original transformer used a sinusoidal embedding, which comes from your DNN course. Then came the era of learned positional embeddings. GPT-2 and models of that era started to use learned positional embeddings instead of sinusoidal ones. Just as token embeddings are learned, the position embedding matrix is learned too.

Today the more popular scheme is the rotary position embedding, RoPE, and it is covered in the third module. The details of each scheme are in [Token embeddings and positional encoding](/docs/bits/llm-for-gen-ai/session-1/embeddings).

## The language-modelling head: unembedding plus softmax

Now to the language-modelling head, which is nothing but the unembedding layer plus a softmax layer.

Start from the output of a transformer block. A transformer block holds stacks of layers. We give it the input, and at every layer each input is transformed into a hidden state. The token embeddings of the tokens $w_1$ to $w_n$ go through $L$ layers of the transformer block, and then we get a final layer. Each position in that final layer is the hidden representation of that token.

What are we interested in for the language-modelling task? For predicting one token, we pick up the last token of the last layer, and on top of it we add the language-modelling head. Then this transformer-based architecture becomes a language model.

At a very high level, what output do we expect from the language-modelling head? The expected output is token probabilities. We have a vocabulary that was built earlier, and we want the head to output a probability for every token in the vocabulary, just for the prediction of one token, the next token. So indirectly we get a probability distribution over all the tokens in the vocabulary. That is the output of the head. From the token probabilities we get the next-token prediction: a token is predicted at the position where the head is attached, the last hidden representation of the last layer.

So from the hidden representation of the last token at the last layer, the language-modelling head gives the next predicted token. Any token of the vocabulary could be the next token. The head gives the token probabilities, which we call a probability distribution.

For the time being, remember this: we can pick up the highest-probability token, and that becomes the next predicted token. Picking the highest-probability token is called the greedy algorithm, or greedy decoding. Different decoding algorithms are covered in modules 4 and 5. For now, greedy decoding gives the next-token prediction.

A reader would ask: is unembedding the same as decoding? No. Unembedding is the matrix step that produces the scores. Decoding is the choice of a token from the probabilities. The unembedding step comes next.

## Softmax and the logits

How can we get this probability distribution? If the head has to output a probability distribution over all the tokens in the vocabulary, it needs a softmax layer. The final layer of the head is the softmax layer, which gives the probability distribution over all the words in the vocabulary.

What is the size of this output? We predict one token out of the whole vocabulary, so the output is $1 \times \lvert V \rvert$, where $\lvert V \rvert$ is the vocabulary size: one row, with a column for every word in the vocabulary.

What is the input to the softmax layer? It is called the **logit**, the standard classification term. Softmax does not change any dimension. If the output of the softmax layer must be $1 \times \lvert V \rvert$, then the input to the softmax must also have size $1 \times \lvert V \rvert$. So the logit we need is $1 \times \lvert V \rvert$.

## From $1 \times d$ to $1 \times V$: the unembedding matrix

Now look at the output of a transformer layer. Every token at that layer has size $1 \times d$. Why $1 \times d$? If you have studied the transformer you can relate to this. If not, the dimensions come back in the third module. $d$ is the embedding dimension, which can also be called the model dimension. Every token is represented with $d$ numbers.

That means the hidden transformer layers only change the hidden representation of every token and keep its size. If the input token has size $1 \times d$, which is the model dimension or embedding dimension, then the hidden representation at the end of the final layer is also $1 \times d$. But the logits we need are $1 \times V$, where $V$ is the vocabulary size, which is very large. The embedding dimension differs from model to model: Llama has 4096, GPT-2 has 768. So we need a projection matrix.

We generate the logits by multiplying the hidden representation of the final layer, for one token only (the $N$-th token), by the embedding matrix, or rather the **unembedding matrix**. That gives the logits. The logits go through the softmax, and we get the final prediction. These are the only two equations in the unembedding layer:

$$
u = h E^T, \qquad y = \mathrm{softmax}(u)
$$

In words: the logits $u$ (shape $1 \times \lvert V \rvert$) hold one score per vocabulary token, each score being the dot product of the final vector with that token's row; softmax turns the scores into probabilities $y$ that are positive and add up to 1.

The naming varies from model to model, but this is the popular form. We need a projection matrix, and this is a dimension-matching question from linear algebra. The input is $1 \times d$, and the output must be $1 \times V$. By the rule of matrix multiplication, the matrix must be $d \times V$. Multiplying $1 \times d$ by $d \times V$ gives $1 \times V$ in the final layer.

So essentially this is another matrix of learnable parameters. But the practice is not to increase the number of learnable parameters. Instead, we take the transpose of the embedding matrix.

## Reusing the embedding matrix: weight tying

In the embedding layer, the embedding matrix converts token IDs into token embeddings. The same matrix can be reused in the unembedding layer. Its job there is to convert an embedding into logits, and then logits into probabilities, hence the name unembedding layer. For that purpose we use $E^T$.

This is an up-projection: the $d$-dimensional input is projected to a $V$-dimensional output. We cannot simply scale up, because we need some rule for the scale-up. Here there is no rule: we multiply by a matrix and learn that matrix during training. But rather than having a separate matrix, we reuse the embedding matrix of the input layer, take its transpose and use it here.

The other advantage of using the same matrix is that we do not want a token's representation to change between the input and the output. Say one token appears at the input. We want the same learned representation for that token whether it is in the input embedding layer or in the output embedding layer.

That is the second reason for using the same embedding matrix. It is transposed only for dimension matching on the output side. That is all for the language-modelling head.

:::warning Count the matrix once
With weight tying, the embedding table and the head are one matrix, not two. Whether a released model ties them is set in its configuration file (in Hugging Face configs, the field `tie_word_embeddings`). This page did not open any model's configuration, so it does not claim which models tie.
:::

## Training versus inference, and the Llama 3 8B count

The diagram of the head shows inference only: just the last position, because we are predicting the next token. In training, the language-modelling head is generally applied at every position, so that next-token prediction can happen in parallel. This is like the way the attention values are calculated in parallel: the same thing can happen in parallel during training. What a single-position diagram shows is the inference case.

For an example of size, the Llama 3 8B model has $d = 4096$. $d$ is the embedding dimension, which can also be called the model dimension. The vocabulary of the Llama 3 8B model has about 128,000 tokens (exactly 128,256), so the table has $128{,}256 \times 4{,}096 = 525{,}336{,}576$ parameters. Only about 525 million parameters sit in this embedding and unembedding matrix. With tying, that is one matrix, counted once. The code below prints the number.

That is all about the language-modelling head. A reader would ask two follow-up questions.

**Does the unembedding matrix use position encoding?** No. The position is already embedded in the input. When the input is processed through the different layers, the hidden state already holds the position information, so it is not needed again.

**Why is only the last token used?** Because we perform the language-modelling objective, and the last token is the one that predicts what comes next. The next section shows it by unrolling an example.

## Next-token prediction unrolled: inference and teacher forcing

Going back to the basics: what is language modelling? We predict the probability of the next token. Take a sentence such as "language modelling head: unembedding layer". During training, we perform next-token prediction. Language is the first input word. The model predicts the next token, modelling. In the next step we already have "language modelling", and head is predicted. Then "language modelling head" is the input, and the colon is predicted. This continues: when we process the next token, all the previous tokens have already been processed.

Imagine this going into the transformer, a decoder stack of $L$ layers. The first token representation is language, the second is modelling. The sequence is unrolled, and at every position you can imagine the same head doing the same thing. At each step we need only the next token, because a token is predicted and then appended.

During inference, when the first token, language, is processed, modelling is the predicted token and it goes back in as input. Then head is predicted and goes in as input. Then the colon is predicted. Then unembedding is predicted, and it goes in as the next token, and layer is predicted. This is what happens during inference. The diagram shows only the last position because that is the position we are interested in, and you can imagine it happening token by token.

During training, we use something called **teacher forcing**. We already have the next token with us, so the connection that feeds the predicted token back is not required. Teacher forcing is covered again with the transformer, but it is worth reviewing what teacher forcing means in training and in testing. That also answers why we need only the last token for inference: at every position, we only predict the next token.

The input is a sequence of $N$ tokens, with positions from 1 to $N$. This is a decoder-only architecture. It is not like an RNN, because every position predicts the next token, and in training those predictions happen in parallel.

## Context length

An important piece of jargon you will read many times is **context length**. It will come up very often when you read about models. It represents the maximum number of tokens the model can process.

For example, take the input "tell me something about LLMs." Counting the full stop, six tokens are part of the input. Then the LLM generates one token at a time. Say two tokens have been generated so far, "LLMs are", and the next token is generated after that. Token-by-token generation happens. But how long can the LLM keep producing tokens?

It is as per its context length. That means the input sequence length that the transformer can process together. When you study the transformer, you might know this as the input sequence length.

The context length of GPT-2 was a few hundred to a thousand tokens. Read the exact value from the model card, which this page did not open.

## More from the course material

The course slides add the following points.

### What the softmax probabilities are used for

The softmax probabilities $y$ have two uses:

- to assign a probability to a given text, by multiplying the probability of each actual next token (the chain rule);
- to generate text, by choosing a token from $y$. Greedy decoding takes the highest probability; sampling draws from $y$.

### Training and inference shapes

During training the head produces logits at all $n$ positions in parallel, which is $n$ predictions with a shape of $n \times \lvert V \rvert$. During inference only the last position matters, giving one row of $\lvert V \rvert$ scores.

### The size of the head

The head has $d \times \lvert V \rvert$ parameters. A bigger vocabulary means a bigger head: a 256,000-token vocabulary with the same $d$ would need 1,048,576,000. Without tying, the embedding table and the head are two separate matrices of 525,336,576 each, 1,050,673,152 in total for Llama 3 8B's sizes.

### Budgeting the context

Because these models are autoregressive, the current context grows as new tokens are generated: each new token is appended and becomes input for the next step. So the prompt and the answer share one budget. With an 8,192-token context and a 7,000-token prompt, at most $8{,}192 - 7{,}000 = 1{,}192$ tokens are left for the answer. Read the context length from the model card for the exact model version you use, since versions of the same family differ.

:::note Added for this site
The learned position table of a model has one row per position, so a table with 8 rows has no row for position 8. This is one concrete reason a model has a maximum context length. The last code block shows it with a tiny model.
:::

## Code you can run

All blocks ran on 2026-11-08 with Python 3 and PyTorch (CPU), from the scratchpad virtual environment. Each block is self-contained, seeded and offline.

First the head: logits by hand, softmax, the shapes at training and inference time, and parameter counts with and without tying.

```python
import torch
import torch.nn as nn

E = torch.tensor([
    [0.34, -0.18, -0.17],
    [0.92, 1.58, 1.30],
    [1.28, -0.20, -0.16],
    [-0.40, 0.97, -1.15],
    [-1.16, 0.33, -0.63],
    [-2.84, -0.78, -1.41],
])
tokens = ["brown", "dog", "fox", "jumps", "lazy", "over"]
h_last = torch.tensor([1.0, 0.5, 0.0])
logits = h_last @ E.T
probs = torch.softmax(logits, dim=-1)
print("logits u:", logits.numpy().round(3))
print("exp(u):  ", torch.exp(logits).numpy().round(3), " sum:", round(torch.exp(logits).sum().item(), 3))
print("probs  y:", probs.numpy().round(3), " sum:", round(probs.sum().item(), 4))
print("most likely next token:", tokens[int(probs.argmax())])

class TinyHead(nn.Module):
    def __init__(self, vocab_size, d, tie):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d)
        self.unembed = nn.Linear(d, vocab_size, bias=False)
        if tie:
            self.unembed.weight = self.embed.weight

    def forward(self, ids):
        return self.unembed(self.embed(ids))

for tie in [True, False]:
    m = TinyHead(6, 3, tie)
    n_params = sum(p.numel() for p in m.parameters())
    print(f"tie={tie!s:5}  parameters: {n_params}")

m = TinyHead(6, 3, tie=True)
out = m(torch.tensor([[2, 3, 5, 1]]))
print("training logits shape (batch, n, |V|):", tuple(out.shape))
print("inference uses only the last row:", tuple(out[:, -1, :].shape))

V, d = 128256, 4096
print(f"Llama 3 8B head, tied:   {V * d:,}")
print(f"if counted twice:        {2 * V * d:,}")
print(f"bigger vocab 256,000:    {256000 * d:,}")
```

```text
logits u: [ 0.25   1.71   1.18   0.085 -0.995 -3.23 ]
exp(u):   [1.284 5.529 3.254 1.089 0.37  0.04 ]  sum: 11.565
probs  y: [0.111 0.478 0.281 0.094 0.032 0.003]  sum: 1.0
most likely next token: dog
tie=True   parameters: 18
tie=False  parameters: 36
training logits shape (batch, n, |V|): (1, 4, 6)
inference uses only the last row: (1, 6)
Llama 3 8B head, tied:   525,336,576
if counted twice:        1,050,673,152
bigger vocab 256,000:    1,048,576,000
```

**Reading the output.** The logits for brown (0.25) and dog (1.71) are the hand values from the worked example, and the exponentials add up to 11.565. Softmax gives dog 0.478 and over only 0.003, and the six probabilities sum to 1. Tying halves the toy head from 36 to 18 parameters, because the head and the table become one tensor. At training time there is a row of 6 logits for each of the 4 positions; at inference time only the last row is used. The Llama 3 8B table is 525,336,576 parameters, about 525 million. If the tied count printed 36, the two layers would hold separate copies.

**Line by line.**

- `h_last @ E.T` is the unembedding: a dot product of the final vector with every row of $E$ at once.
- `self.unembed.weight = self.embed.weight` is weight tying. `nn.Linear(d, V)` stores its weight as $V \times d$, the same shape as the embedding table, so the same tensor fits both.
- `sum(p.numel() for p in m.parameters())` counts each shared tensor once, because `parameters()` removes duplicates.

Finally, a greedy next-token loop on a tiny one-block transformer with a context length of 8, before and after 200 training steps on one repeated sentence.

```python
import torch
import torch.nn as nn

words = ["brown", "dog", "fox", "jumps", "lazy", "over", "quick", "the", "<|endoftext|>"]
stoi = {w: i for i, w in enumerate(words)}
sentence = "the quick brown fox jumps over the lazy dog <|endoftext|>".split()
data = torch.tensor([stoi[w] for w in sentence] * 20)
V, d, ctx = len(words), 16, 8

class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, d)
        self.pos = nn.Embedding(ctx, d)
        self.block = nn.TransformerEncoderLayer(d, nhead=2, dim_feedforward=32, dropout=0.0, batch_first=True)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, ids):
        n = ids.shape[1]
        x = self.tok(ids) + self.pos(torch.arange(n))
        mask = nn.Transformer.generate_square_subsequent_mask(n)
        return self.head(self.block(x, src_mask=mask, is_causal=True))

def greedy(model, prompt, steps):
    ids = [stoi[w] for w in prompt.split()]
    for _ in range(steps):
        window = torch.tensor([ids[-ctx:]])
        logits = model(window)[0, -1]
        ids.append(int(logits.argmax()))
    return " ".join(words[i] for i in ids)

torch.manual_seed(0)
model = TinyLM().eval()
print("untrained:", greedy(model, "the", 8))

opt = torch.optim.AdamW(model.parameters(), lr=0.01)
model.train()
for step in range(201):
    starts = torch.randint(0, len(data) - ctx - 1, (16,))
    x = torch.stack([data[s:s + ctx] for s in starts])
    y = torch.stack([data[s + 1:s + ctx + 1] for s in starts])
    loss = nn.functional.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 50 == 0:
        print(f"step {step:3d}  loss {loss.item():.3f}")
model.eval()
print("trained:  ", greedy(model, "the", 8))
print("trained:  ", greedy(model, "fox", 12))
print("parameters:", sum(p.numel() for p in model.parameters()))
try:
    model(torch.tensor([[stoi["the"]] * (ctx + 1)]))
except IndexError as err:
    print("9 tokens into a model with context 8:", type(err).__name__)
```

```text
untrained: the the the the the the the the the
step   0  loss 13.644
step  50  loss 0.212
step 100  loss 0.062
step 150  loss 0.057
step 200  loss 0.029
trained:   the lazy dog <|endoftext|> the quick brown fox jumps
trained:   fox jumps over the lazy dog <|endoftext|> the quick brown fox jumps over
parameters: 2496
9 tokens into a model with context 8: IndexError
```

**Reading the output.** The untrained model repeats "the" forever. That is not chance. With tied weights, the block's residual connection passes the input row almost unchanged to the head, and the row closest to a token's own row is itself, so the largest logit is the input token. Loss starts at 13.644, far above $\ln 9 = 2.197$ for a uniform guess, because random rows of size 16 give large dot products. After 200 steps the loss is 0.029 and the model recites the sentence.

The surprise is the first trained line. From the prompt "the", the model continues with "lazy dog", not "quick brown fox". In the sentence, "the" is followed once by "quick" and once by "lazy". A one-token context cannot tell them apart, and greedy decoding commits to one. Given "fox", the context is unambiguous and the model continues correctly, then wraps round through the end-of-text token. The last line is the context-length limit: the position table has 8 rows, so a 9th position fails.

**Line by line.**

- `self.head.weight = self.tok.weight` ties the head to the embedding table, as in the previous block.
- `generate_square_subsequent_mask(n)` is the causal mask, so each position sees only itself and earlier positions.
- `window = torch.tensor([ids[-ctx:]])` keeps only the last 8 tokens. This is how generation stays inside the context length; without it the 9th step would fail like the last line.
- `model(window)[0, -1]` takes the logits at the last position only, which is all inference needs.
- `y = ... data[s + 1:s + ctx + 1]` shifts the targets by one, so each of the 8 positions is trained to predict its next token in parallel. The true next token is the target at every position: that is teacher forcing.

## Try it in the lab

Move the hidden-state sliders and watch the probability bars shift, because every logit is the dot product of $h$ with one fixed row of the table.

<BitsLmHeadLab />

**What each control does.**

- **h dim 1, h dim 2, h dim 3** set the three numbers of the final hidden state $h$, each from -2.0 to 2.0.
- **temperature** divides every logit before softmax, from 0.2 to 3.0. It is an addition for this site; the chapter's code uses 1.0.
- **head weights** switches the parameter count between a head tied to $E$ and a separate matrix.

**Try it yourself.**

1. Leave the defaults, $h = [1.0, 0.5, 0.0]$, temperature 1.0, tied. The logits are 0.250 for brown and 1.710 for dog, and dog gets 0.478, the numbers printed by the head code block. The footer shows 18 parameters; switch to a separate matrix and it shows 36, as in the `tie=False` line.
2. Set temperature to 0.5. Dog rises to 0.693 and over drops to 0.000; at 2.0, dog falls to 0.329 and over rises to 0.028. The ranking never changes, because dividing all logits by the same positive number keeps their order, so greedy decoding still picks dog. Only sampling is affected.
3. Set $h$ to $[-1.0, 0.0, 0.0]$. Over becomes the most likely token with 0.738. Its row starts with -2.84, the most negative first value in the table, so with a negative first dimension its dot product is the largest (2.84). The head simply rewards rows that point the same way as $h$.

## Common mistakes

- **Counting a tied head twice.** Adding "embedding 525M" and "head 525M" feels like careful bookkeeping. With tying they are one matrix of 525,336,576 parameters. Check the configuration, then count once.
- **Treating unembedding and decoding as the same step.** Both happen at the end, so they blur together. Unembedding makes the logits and softmax makes the probabilities. Decoding is the separate choice of a token from those probabilities, and it can be greedy or sampled.
- **Believing the head only ever runs at one position.** The diagram shows one position, so it looks like the rule. That is inference. In training the head runs at every position at once, with the true next token as the target (teacher forcing).
- **Forgetting that the answer uses context too.** A prompt that fits feels safe. The generated tokens are appended to the same context, so a long prompt leaves little room for the answer. Budget prompt plus output against the context length from the model card.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> The final hidden state has shape $1 \times 4096$ and the vocabulary has 128,256 tokens. What are the shapes of the unembedding matrix and the logits?</summary>

The matrix must turn $1 \times 4096$ into $1 \times 128{,}256$, so by the rule of matrix multiplication it is $4096 \times 128{,}256$. The logits are $1 \times 128{,}256$, and softmax keeps that shape.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why does the unembedding matrix not need position encoding?</summary>

The position was added at the input, and the hidden state that reaches the head has passed through every layer, so it already carries the position information.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Using the toy table, compute the logit for fox when $h = [1.0, 0.5, 0.0]$.</summary>

Fox is row 2, $[1.28, -0.20, -0.16]$. The score is $1.0 \times 1.28 + 0.5 \times (-0.20) + 0 \times (-0.16) = 1.28 - 0.10 = 1.18$. This is the third value printed by the head code.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A model has $d = 2048$ and a vocabulary of 50,000 tokens. How many parameters are in its embedding table and its head, tied and untied?</summary>

One matrix is $50{,}000 \times 2048 = 102{,}400{,}000$ parameters. Tied, the table and the head share it, so the total is 102,400,000. Untied, there are two such matrices, 204,800,000 in total.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> The trained tiny model continues "the" with "lazy dog". Give two changes that would make it continue with "quick brown fox", and say which one is a decoding change.</summary>

First, give it more context: the prompt "jumps over the" or simply "`<|endoftext|>` the" makes the next word unambiguous, because only one continuation follows that context in the training text. Second, change the decoding: sampling from $y$ instead of taking the argmax would sometimes pick "quick", since both continuations appear once in the data. The second is a decoding change; the model is untouched. The model alone cannot do better from "the", because the training data really is ambiguous after that single token.

</details>

## Go deeper

These are listed in the course material for this module. They were not re-opened for this page.

- Dan Jurafsky and James H. Martin, *Speech and Language Processing*, 3rd edition draft (January 2026), chapters 2, 7 and 8.
- Jay Alammar and Maarten Grootendorst, *Hands-On Large Language Models*, chapters 1 to 3.
- Sebastian Raschka, *Build a Large Language Model (From Scratch)*, chapters 1 and 2.

## Check yourself

- [ ] I can recap language modelling, tokenization, token embeddings and the three positional schemes in a few sentences.
- [ ] I can compute logits and probabilities from a final hidden state and count head parameters with and without tying.
- [ ] I can explain why the unembedding matrix is $d \times V$ and why it is the transpose of the embedding matrix.
- [ ] I can say why inference uses the last position while training uses every position, and what teacher forcing is.
- [ ] I can budget a prompt and an answer against a model's context length.

## Where to go next

- Next: [Pre-training objectives](/docs/bits/llm-for-gen-ai/session-2/pre-training-objectives) covers the landscape of model families, teacher forcing in detail and the objectives used to train them.
- Related: [Token embeddings and positional encoding](/docs/bits/llm-for-gen-ai/session-1/embeddings) builds the table that this head reuses.
