---
id: bits-mlsom-s1-why-optimise
title: "Why Optimise ML Systems: Cost per Token and Frugal Engineering"
sidebar_label: "1 · Why optimise"
sidebar_position: 1
slug: /bits/mlso-madhusudhanan/session-1/why-optimise
description: "Why machine learning system optimisation exists: the future is cost per token, GPUs are scarce, and an AI system that costs more than the people it replaces will not be adopted."
tags: [bits, ml-system-optimization]
---

**In one line.** Machine learning system optimisation is the work of making models run faster, cheaper and in less memory, because cost per token decides whether an AI system is adopted at all.

:::note Source and status
- Class of Prof. Madhusudhanan B, 25 October 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Follows the opening of the recording, up to the question "what is a token". Deck: Ses-1 2.pptx, by Praveenkumar Gopagoni. The class used no deck slides in this part.
- Previous: none. Next: [Tokens, embeddings and next-word prediction](/docs/bits/mlso-madhusudhanan/session-1/tokens-embeddings-llm).
- See also the same topic in the other set: [Session 1 prerequisites](/docs/bits/ml-system-optimization/session-1/before-you-start).
- The GPU counts and the per-token price are figures quoted in class. They were not checked against a source. Live prices and cluster sizes differ.
- Code was run with Python 3.12 and the standard library only. Every number below is printed by that block or quoted from the class.
:::

:::tip Before you start
- No prerequisite. General background: you have used a chatbot such as ChatGPT or Claude.
- Reading time: about 15 minutes.
- After this chapter you can:
  - Say what machine learning system optimisation is trying to improve.
  - Explain why cost per token matters more than model quality alone.
  - Work out whether an AI system saves money against the people it replaces.
:::

## In 30 seconds

- Everyday example: a shop hires a machine that does eight people's work, but the machine's bill is higher than their salaries. The shop will not buy it.
- Analogy: a car that wins races but burns a tank per kilometre. It is impressive and nobody can afford to drive it.
- Optimisation means the same answer for less compute, less memory, less power and less money.
- The future of AI is about cost per token, so small models and efficient systems play a critical role.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| ML system optimisation | Making ML run faster, cheaper and with a smaller memory footprint | One model answering in half the time |
| Token | The unit a language model reads and writes | A word or a piece of a word |
| Cost per token | Money spent for each token processed | About 12 dollars per million tokens |
| GPU | Graphics processor used to train and run models | 38,000 GPUs under the national mission |
| Frugal engineering | Doing the job with limited hardware and money | Using 58,000 GPUs where another lab uses 300,000 |
| Small language model | A language model with far fewer parameters | 30 billion against 3 trillion |
| Edge AI | AI that runs inside a device | A TV or a refrigerator with AI |

## Why join this course

- The opening question: what made you join "Machine Learning System Optimisation", and what is it?
- Answers given in the room:
  - Edge AI is the future. It is covered in this course.
  - Optimising an ML model means making it perform better with limited resources.
  - Tokens are limited, so use fewer tokens and still perform accurately and efficiently.
  - How do I make my models run faster, cheaper and with lower memory footprints?
- The last answer is the core of the course. It becomes the working definition below.

**Definition.**

- ML system optimisation: make models run faster, cheaper and with lower memory footprints.
- The three targets are time, money and memory.

## The question every engineer should ask

- ChatGPT and Claude are doing a phenomenal job today.
- Ask yourself: what is your role, and where will you be one year from now?
- Today's chatbots are not the best that will exist. The best is yet to come.
- Have you thought about what will happen then?
- The answer the course builds towards: the work moves towards optimisation, architecture and domain knowledge (see [Parallelism, cost and the engineer's role](/docs/bits/mlso-madhusudhanan/session-1/memory-small-models-parallelism)).

## The future is cost per token

- The future is all about cost per token.
- Small models play a critical role because they cut that cost.
- The course is taught from a practical perspective, on the challenges met in real work.
- It also covers the algorithms and the systems that carry them forward.

## How many GPUs does it take?

- Question: how many GPUs does a large lab use to train a frontier model?
- A model called Grok 4 was being trained with about 300,000 GPUs, as quoted in class. The speaker adds this figure is about nine months old.
- A guess of millions was too high.
- How many GPUs does India have?
  - Under the national AI mission: 38,000 GPUs.
  - Another 20,000 are being added.
  - That makes about 58,000, which the class rounds to 60,000 in the coming days.
- That is about five times fewer than the lab that has 300,000 for training.

### Worked example: the gap

1. Training cluster: 300,000 GPUs.
2. India now: 38,000. Added: 20,000. Total: $38{,}000+20{,}000=58{,}000$.
3. Ratio with 58,000: $300{,}000/58{,}000\approx5.17$.
4. Ratio with the rounded 60,000: $300{,}000/60{,}000=5$.

$$
\text{ratio}=\frac{\text{GPUs at the large lab}}{\text{GPUs available}}
$$

- In words: how many times more hardware the other side has.
- The biggest challenge follows: how do I optimise 38,000 or 58,000 GPUs?
- This is called frugal engineering: getting the result with limited hardware.

## What a million tokens costs

- Question: you build a model for your organisation with a retrieval-augmented system (RAG). How much does a million tokens cost?
- The cost is about 10 to 15 dollars per million tokens.
- Depends on the model, so on average it is about 12 dollars per million tokens.
- Everybody feels that is a cheap price.
- The next question shows why it is not cheap: what is a token? (see [Tokens, embeddings and next-word prediction](/docs/bits/mlso-madhusudhanan/session-1/tokens-embeddings-llm)).

### Worked example: scaling the bill

1. Price: 12 dollars per million tokens.
2. One million tokens: 12 dollars.
3. Fifty million tokens: $50\times12=600$ dollars.
4. Two billion tokens (2,000 million): $2000\times12=24{,}000$ dollars.

$$
\text{bill}=\text{tokens in millions}\times\text{price per million}
$$

- In words: the bill grows in a straight line with the number of tokens you push through.
- **Failure case:** a price per token that looks tiny stops being tiny when millions of users each send many tokens every day.

## Code you can run: the cost arithmetic

The block below computes the scaled bills, the HR saving against the model bill from [the next chapters](/docs/bits/mlso-madhusudhanan/session-1/memory-small-models-parallelism), and the GPU ratio.

```python
price_per_million = 12
for tokens in [1_000_000, 50_000_000, 2_000_000_000]:
    print(tokens, "tokens cost", price_per_million * tokens / 1_000_000, "dollars at 12 per million")
print("range 10 to 15 for 1 million tokens:", 10, 15)

hr_before, hr_after = 10, 2
salary_lakh = 1
saved = (hr_before - hr_after) * salary_lakh
llm_cost = 15
print("saved per month (lakh):", saved)
print("LLM cost per month (lakh):", llm_cost)
print("net per month (lakh):", saved - llm_cost)
print("adopt AI:", saved > llm_cost)

grok, india_now, india_added = 300_000, 38_000, 20_000
india_soon = india_now + india_added
print("India soon:", india_soon)
print("ratio to training cluster:", round(grok / india_soon, 2), "using 58000;", round(grok / 60_000, 2), "using 60000")
```

Output:

```text
1000000 tokens cost 12.0 dollars at 12 per million
50000000 tokens cost 600.0 dollars at 12 per million
2000000000 tokens cost 24000.0 dollars at 12 per million
range 10 to 15 for 1 million tokens: 10 15
saved per month (lakh): 8
LLM cost per month (lakh): 15
net per month (lakh): -7
adopt AI: False
India soon: 58000
ratio to training cluster: 5.17 using 58000; 5.0 using 60000
```

**Reading the output**

- 12 dollars per million becomes 600 dollars at 50 million tokens and 24,000 dollars at 2 billion.
- The HR line is the story from the later chapter: 8 lakh saved, 15 lakh spent, net loss 7 lakh, so "adopt AI" is False.
- The GPU ratio is 5.17 with 58,000 and exactly 5 with the rounded 60,000. The class's "five times" uses the rounded figure.

**Line by line**

- `price_per_million * tokens / 1_000_000` converts tokens into millions before pricing, so the result is a float such as 12.0.
- `saved > llm_cost` is the whole adoption rule. Both sides are in lakh per month.

## Common mistakes

- **Judging a model by quality only.**
  - Why it feels right: a better answer seems always worth more.
  - Do instead: compare quality against cost per token and the money the system saves.
- **Treating 12 dollars per million tokens as cheap.**
  - Why it feels right: the number is small.
  - Do instead: multiply by the real token volume of all users.
- **Assuming more GPUs is the only answer.**
  - Why it feels right: frontier labs use 300,000.
  - Do instead: optimise the 38,000 you have (frugal engineering).

## Practice questions

:::note Added for this site
The recording had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> State the working definition of ML system optimisation.</summary>

- Make models run faster, cheaper and with lower memory footprints.
- Time, money and memory are the three targets.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> How many times fewer GPUs does India have than a 300,000-GPU training cluster, using 60,000?</summary>

- $300{,}000/60{,}000=5$.
- So about five times fewer.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A system uses 3 billion tokens a month at 12 dollars per million. What is the bill?</summary>

1. 3 billion is 3,000 million tokens.
2. $3000\times12=36{,}000$ dollars.
3. Live prices differ, so treat 12 as an illustration.

</details>

<details>
<summary><strong>Q4 (Stretch).</strong> Why can a cheaper-per-token model still lose to a dearer one?</summary>

- Cost per token is not the total cost. Quality sets how many retries and corrections are needed.
- Compare cost per correct answer, not cost per token alone.

</details>

## Go deeper

- Deck 1 of the course (Ses-1 2.pptx), slides 3 to 8 give the course description and modules. They are summarised in [the course plan](/docs/bits/mlso-madhusudhanan/session-1/memory-small-models-parallelism).
- Prices and GPU counts: look up current figures before you rely on them. None was opened for this chapter.

## Check yourself

- I can define ML system optimisation in one sentence.
- I can compute a token bill from a price per million and a volume.
- I can say why frugal engineering matters when hardware is scarce.

## Where to go next

- Next: [Tokens, embeddings and next-word prediction](/docs/bits/mlso-madhusudhanan/session-1/tokens-embeddings-llm).
- Related, other set: [Time and space complexity](/docs/bits/ml-system-optimization/session-1/complexity).
