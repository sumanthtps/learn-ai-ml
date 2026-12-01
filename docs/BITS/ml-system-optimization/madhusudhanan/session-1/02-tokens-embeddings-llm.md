---
id: bits-mlsom-s1-tokens-embeddings
title: "Tokens, Embeddings and Next-Word Prediction"
sidebar_label: "2 · Tokens and embeddings"
sidebar_position: 2
slug: /bits/mlso-madhusudhanan/session-1/tokens-embeddings-llm
description: "What a token is, why unseen words are split into sub-words, how a vector of numbers (an embedding) describes a token, how similarity is measured, and how a language model predicts the next word."
tags: [bits, ml-system-optimization]
---

**In one line.** A language model reads tokens, turns each into a vector of numbers (an embedding), and learns to predict the next token from trillions of examples.

:::note Source and status
- Class of Prof. Madhusudhanan B, 25 October 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Follows the recording from "what is a token" to the first model sizes and the reasoning examples. Deck: Ses-1 2.pptx, by Praveenkumar Gopagoni. No deck slide covers this part.
- Previous: [Why optimise ML systems](/docs/bits/mlso-madhusudhanan/session-1/why-optimise). Next: [Memory, small models and parallelism](/docs/bits/mlso-madhusudhanan/session-1/memory-small-models-parallelism).
- Code was run with Python 3.12 and the standard library only.
- The student vectors for Maria, the sub-word vocabulary and the king, queen vectors are toy values chosen for this site (marked). The model sizes of 300 MB and 800 MB are as quoted in class and were not checked.
:::

:::tip Before you start
- You should know what a chatbot does. General background.
- You should know the idea of distance between two points in a plane. General background.
- Reading time: about 25 minutes.
- After this chapter you can:
  - Explain why models use tokens and not whole words.
  - Build a small embedding vector and compare two with Euclidean distance and cosine similarity.
  - Explain why a language model is a next-token predictor and why attention was needed.
:::

## In 30 seconds

- Everyday example: a class register where each student is a row of numbers: roll number, gender code, age, education code, height, waist.
- Analogy: a postcode compresses a place into a code. A vector compresses a word into numbers, and nearby codes mean similar things.
- An unseen word is cut into smaller known pieces, like spelling an unfamiliar name from syllables.
- A language model predicts only the next token, again and again.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Token | A piece of text the model reads, a word or part of a word | `mad`, `##hus` |
| Vocabulary | The list of tokens the model knows | 32,000 once, about 250,000 now |
| Sub-word | A piece smaller than a word | `##hus` inside a name |
| Vector | A series of numerical values | $[0, 29, 47]$ |
| Embedding | The vector that stands for a token | 768 numbers per token |
| Euclidean distance | Straight-line distance between two vectors | Small for similar tokens |
| Cosine similarity | How close two vectors point, 1 when very close | 0.9978 for the class example |
| Next-token prediction | Guessing the most likely next token | "the cat sat on the" gives "mat" |
| Attention | A way to weigh each word against all others | Which "orange" is meant |

## What is a token

- Question put to the class: what is a token?
- Answer: the smallest chunk of a sentence or word.
- It is treated as a word, not a character, but see below: a token can be a piece of a word.
- Any large language model (LLM) that is built is based on a vocabulary.
- Historically the vocabulary was about 32,000 words.
- Now there are systems with about 250,000 words or tokens.
  - Why so many? A list for English alone would already be long.
  - The systems are multilingual, not English only.

:::note Correction
The recording is garbled where it gives the modern vocabulary size ("two 150,000"). The context (a multilingual list, larger than 32,000) fits a figure around 250,000, which is the figure the speaker repeats when asking "why 250,000". Treat it as an approximate size.
:::

## Why a token and not a word

- Question: why call it a token and not a word?
- A student answer: about one-fourth of a word. This is a good close answer.
- The vocabulary holds every word the machine can understand and was trained on.
- The vocabulary might grow, but a bigger challenge remains: a new name.
- Take a name such as Madhusudhanan.
  - Why should the machine remember a single name?
  - The vocabulary has words like I, me, if, but, orange, apple.
  - A very unique word has never been learned by the machine.
  - When it arrives, the machine tries to understand it and finds it is not in the vocabulary.
- The fix is to split the word into sub-words.
  - Maybe it splits into `MAD`, then a hash symbol, then `HUS`, and further.
  - `MAD` or `HUS` might be in the vocabulary as a character combination, as in "husband".
  - Each piece is called a token.
- A token is represented by a vector, as the next section shows.

### Worked example: splitting a name

1. Toy vocabulary (added for this site): `mad`, `hus`, `udh`, `an`, `md`, `han`, `ana`.
2. Start at the left. Take the longest piece in the vocabulary that matches: `mad`.
3. Continue from `hus`: matched. Mark it with `##` to say it continues a word.
4. Continue: `udh`, then `ana`, then the leftover `n` as a single character.
5. The name becomes `mad`, `##hus`, `##udh`, `##ana`, `##n`. Five known pieces, no unknown word.

- In words: if the whole word is unknown, the model falls back to smaller pieces it does know.
- **Failure case:** very rare names become many tokens, so they cost more tokens and more money.

## A vector is a series of numbers

- What is a vector? A series of numerical values.
- Take a class register with many names.
- A roll number alone is what you saw in school: one, two, three, four.
- Now change it. Give roll number 1, then a comma, then more values.
  - Roll number 1 is Neeraj. Gender: male, coded 0.
  - Age: 29.
  - Education: a bachelor's in computer science engineering, given a code 47.
  - Height and waist size 34 inches, comma separated.
- This becomes a vector. Roughly, this is how a token is embedded. It is called an embedding.
- Why? Models do not understand character values. They understand numerical values.
- Next student: Maria, roll number 2, female (coded 1), age 24, a computer science engineer, so the same education code 47.
- Now suppose there are 768 numerical values per student.
  - Height, weight, gender, colour preference, food preference and so on.
  - Would you be able to write an essay about the person from them?
  - The vector is not a paragraph. It is only numbers, and each number can be mapped to some component.
- Maria and Neeraj: both computer science engineers, one female and one male, of similar age, working in a specific company, liking similar movies.
- With 768 values to describe them, their vectors will be close.

## Measuring how close two vectors are

- Can I find a cosine similarity between Maria and Neeraj? Yes.
- I can also use the Euclidean distance.

$$
d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}
$$

- In words: subtract each coordinate, square the differences, add them up and take the square root.
- The distance shows how close the two are in education and in other parameters, food, likes and dislikes.
- For similar people the Euclidean distance is very small.
- The cosine similarity is 1 if the vectors are very close to each other.
- It can show how close two people are from a professional perspective and from a personal perspective.
- An embedding of a token lets me map between one token and another, so a relationship can be found.
  - King and queen: the Euclidean distance will be small.
  - King and male: small.
  - King and prince: might be small.

$$
\cos\theta=\frac{\mathbf a\cdot\mathbf b}{\lVert\mathbf a\rVert\,\lVert\mathbf b\rVert}
$$

- In words: multiply matching coordinates and add (the dot product), then divide by both lengths. It is 1 when the vectors point the same way.

### Worked example by hand

Use five numbers per person, without the roll number: gender code, age, education code, height in inches, waist in inches.

1. Neeraj: $[0,\ 29,\ 47,\ 68,\ 34]$. Maria (values chosen for this site): $[1,\ 24,\ 47,\ 63,\ 28]$.
2. Differences: $1,\ -5,\ 0,\ -5,\ -6$.
3. Squares: $1,\ 25,\ 0,\ 25,\ 36$. Sum: $87$.
4. Distance: $\sqrt{87}\approx9.327$.

- In words: the two are close but not identical. A distance of about 9 on numbers of this size is small.

## Code you can run: vectors, distance, sub-words and next-word counts

The block computes the hand example, a toy king, queen, prince comparison, the name split, and a counting model of "the cat sat on the mat".

```python
import math

names = ["gender", "age", "education", "height_in", "waist_in"]
neeraj = [0, 29, 47, 68, 34]
maria = [1, 24, 47, 63, 28]
print(names)

def euclid(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))

print("euclid(neeraj, maria):", round(euclid(neeraj, maria), 3))
print("cosine(neeraj, maria):", round(cosine(neeraj, maria), 4))

words = {"king": [1, 1, 0.9], "queen": [0, 1, 0.9], "prince": [1, 0.3, 0.9], "apple": [0.5, 0, 0.1]}
for w in ["queen", "prince", "apple"]:
    print("king vs", w, "euclid", round(euclid(words["king"], words[w]), 3), "cosine", round(cosine(words["king"], words[w]), 3))

vocab = {"mad", "hus", "udh", "an", "md", "han", "ana"}
def split(word, vocab):
    out, i = [], 0
    while i < len(word):
        for j in range(len(word), i, -1):
            piece = word[i:j]
            if piece in vocab or j - i == 1:
                out.append(piece if i == 0 else "##" + piece)
                i = j
                break
    return out
print(split("madhusudhanan", vocab))

corpus = "the cat sat on the mat . the cat sat on the mat . the cat sat on the sofa".split()
counts = {}
for a, b in zip(corpus, corpus[1:]):
    counts.setdefault(a, {}).setdefault(b, 0)
    counts[a][b] += 1
for w in ["cat", "on", "the"]:
    total = sum(counts[w].values())
    print(w, "->", {k: round(v / total, 3) for k, v in counts[w].items()})
```

Output:

```text
['gender', 'age', 'education', 'height_in', 'waist_in']
euclid(neeraj, maria): 9.327
cosine(neeraj, maria): 0.9978
king vs queen euclid 1.0 cosine 0.803
king vs prince euclid 0.7 cosine 0.913
king vs apple euclid 1.375 cosine 0.69
['mad', '##hus', '##udh', '##ana', '##n']
cat -> {'sat': 1.0}
on -> {'the': 1.0}
the -> {'cat': 0.5, 'mat': 0.333, 'sofa': 0.167}
```

**Reading the output**

- The distance is 9.327, matching the hand value $\sqrt{87}$.
- Cosine 0.9978 is very near 1: the two vectors point almost the same way. Cosine ignores size, which is why it stays high even though the distance is 9.
- King against prince is nearer (0.7) than king against queen (1.0) in these toy numbers, and apple is farthest (1.375). Toy numbers, not a trained model.
- The name splits into five pieces.
- After "the", the counts give "cat" 0.5, "mat" 0.333 and "sofa" 0.167. The most likely next token is "cat".

**Line by line**

- `zip(a, b)` pairs matching coordinates, the only way to compare vectors.
- `piece in vocab or j - i == 1` accepts a one-character piece, so no word is ever left unsplit.
- `"##" + piece` marks a piece that continues a word.
- `counts` is a table of "word after word" frequencies. Dividing by the row total gives probabilities.

## How the model learns: next-word prediction

- How does this become a reality? Training uses trillions of words and sentences, in sequence.
- The model learns what the next token will be.
- "The cat sat on the" has next token "mat", because a lot of content on the internet says "the cat sat on the mat".
- Other tokens are possible: the next token after "the cat" could be "fat", then "on", then "the", then "mat" (or a wrong guess such as "Mac").
- LLMs are "just stupid" in one sense: they only try to predict the next word.
- That is what all decoder models do. They give the probability that a token is the next word.
- So an LLM does only next-word prediction.

$$
P(\text{next token}\mid\text{tokens so far})
$$

- In words: given everything written so far, how likely is each possible next token?
- **Failure case:** the code above counts only one word back, so "on" always gives "the". It cannot hold context. That is the problem the next section describes.

## Why context needed attention

- Before 2018 there were several ways to represent the vector, such as GloVe and word2vec.
- They could not hold context.
- What is context? A simple example:
  - "I sat in an orange boat in the orange river, looking at the orange sunset, eating an orange orange."
  - The first orange is a colour. The last is a fruit.
  - A person understands this. How will a machine learn it?
- That is where "Attention is all you need" comes in, the paper by Vaswani.
- It helped understand the importance of a word with respect to other words, and the location of the word.
- That is where LLMs started.

## Early models and more data

- The earliest LLM was about 300 MB.
- BERT was perhaps 800 MB. BERT was an encoder-only model.
- T5 is an encoder-decoder model.
- GPT is a decoder-only model.

:::note Correction
The recording writes the last name as "GPTU". It means the GPT family. The sizes 300 MB and 800 MB are quoted from class and not checked here.
:::

- What happened next: more data, meaning all the data on the internet, fed as tokens.
- The machine started to recall.
  - Ask the capital of India: recall gives "New Delhi".
- The machine also started to reason.

### What reasoning means

- A simple reasoning problem: a state government increased its power energy generation by 10 percent in 2024.
- Today, as of 2026, ask an LLM: what is the impact of the additional energy generation on the quality of education?
- You give the data and the model collates it. It reasons across facts.
- That is what machines are now capable of.
- Recap of terms so far: what is a token, what is an embedding, what is reasoning.

## Common mistakes

- **Thinking a token is always a whole word.**
  - Why it feels right: the class said "a word".
  - Do instead: remember rare words split into sub-words.
- **Thinking an embedding is a paragraph about the thing.**
  - Why it feels right: 768 values seem enough to describe everything.
  - Do instead: it is only numbers, each mapped to some component, used for comparing.
- **Thinking an LLM looks up facts.**
  - Why it feels right: it recalls the capital of India.
  - Do instead: it predicts the next token from patterns it saw in training.
- **Using Euclidean distance on vectors of very different sizes.**
  - Why it feels right: smaller distance means closer.
  - Do instead: use cosine similarity when only direction matters.

## Practice questions

:::note Added for this site
The recording had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Why do models split unseen words into sub-words?</summary>

- The vocabulary cannot hold every word and every name.
- A rare word is rebuilt from known pieces, so nothing is left unknown.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What is an embedding?</summary>

- A vector of numbers that stands for a token.
- Models understand numbers, not characters.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Compute the Euclidean distance between $[0,29,47]$ and $[1,24,47]$.</summary>

1. Differences: $1,-5,0$.
2. Squares: $1,25,0$, sum $26$.
3. Distance: $\sqrt{26}\approx5.10$.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> In the corpus "the cat sat on the mat . the cat sat on the mat . the cat sat on the sofa", what is the probability that "mat" follows "the"?</summary>

- "the" appears six times in the corpus and is followed by cat (3), mat (2) and sofa (1).
- So "mat" has probability $2/6=0.333$.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Why can a count-based next-word model not tell the two meanings of "orange"?</summary>

- It looks only at the previous word, so it has no view of the other words in the sentence.
- Attention weighs every word against all others, and also their positions.

</details>

## Go deeper

- Vaswani et al., "Attention Is All You Need" (2017). Not opened for this chapter; read it for the attention idea.

## Check yourself

- I can say why a rare name becomes several tokens.
- I can compute a Euclidean distance and a cosine similarity for two small vectors.
- I can state that an LLM predicts the next token and say why attention was added.

## Where to go next

- Next: [Memory, small models and parallelism](/docs/bits/mlso-madhusudhanan/session-1/memory-small-models-parallelism).
- Related, other set: [Throughput and latency](/docs/bits/ml-system-optimization/session-1/throughput-and-latency).
