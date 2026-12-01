---
id: bits-conv-web1-prereqs
title: "Before you start: prompts, labelled data, scores, feedback and search loops"
sidebar_label: "Webinar 1 · Before you start"
sidebar_position: 1
slug: /bits/conversational-ai/webinar/web1/before-you-start
description: "Plain-language background for Webinar 1: instructions, labelled examples, train, validation and test sets, a 0 or 1 score, why feedback beats a bare score, search loops, best-on-at-least-one-example, and rate limits, each with a tiny worked example."
tags: [bits, conversational-ai, webinar]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** This page explains, in simple words, the small ideas that the three chapters of Webinar 1 take for granted, each with a tiny example you can check with a pencil.

:::note Source and status
- This page is added for this site. It is background, not webinar material.
- Webinar 1 of Conversational AI was held on 25 November 2026.
- The two code blocks were run with Python 3.12.4, pandas 3.1.2 and scikit-learn 1.9.1. They need no network and no key.
- The rate-limit numbers come from the lab notebook's saved error text.
:::

:::tip Before you start
- Reading time: about 25 minutes, plus 2 minutes to run the code.
- You should have met a prompt and an instruction: see [Prompting techniques](/docs/bits/conversational-ai/session-2/prompting-techniques).
- You should know what a fixed set of labels is: see [Structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs).
- After this page you can:
  - tell a training, a validation and a test set apart, and say why there are three;
  - turn a list of answers into a score, and say what one example is worth;
  - say why a hint such as "too high" beats a bare score;
  - say what it means to be best on at least one example;
  - read a rate-limit message by hand.
:::

## What the webinar builds on

```mermaid
flowchart LR
  P["Instruction"] --> C1["Chapter 1<br/>why optimise prompts"]
  M["Score on labelled data"] --> C1
  F["Feedback beats a score"] --> C1
  F --> C3["Chapter 3<br/>GEPA run"]
  D["Train, validation, test"] --> C2["Chapter 2<br/>DSPy baseline"]
  M --> C2
  L["Search loop"] --> C3
  PA["Best on at least one example"] --> C3
  R["Rate limits"] --> C2
  R --> C3
```

- Caption: each background idea points to the chapter that needs it.

| Prerequisite | One line | Used in |
| --- | --- | --- |
| Instruction | The sentence that tells a model what to do | [Chapter 1](/docs/bits/conversational-ai/webinar/web1/apo-foundations) |
| Labelled data and three sets | Questions with known answers, split three ways | [Chapter 2](/docs/bits/conversational-ai/webinar/web1/dspy-baseline) |
| A 0 or 1 score | Right is 1, wrong is 0, the mean is accuracy | [Chapter 2](/docs/bits/conversational-ai/webinar/web1/dspy-baseline) |
| Feedback beats a score | A hint says which way to move | [Chapter 3](/docs/bits/conversational-ai/webinar/web1/gepa) |
| Search loop | Try, score, keep the better | [Chapter 1](/docs/bits/conversational-ai/webinar/web1/apo-foundations) |
| Best on at least one example | Keep candidates that win somewhere | [Chapter 3](/docs/bits/conversational-ai/webinar/web1/gepa) |
| Rate limit | A cap on tokens per minute | [Chapter 2](/docs/bits/conversational-ai/webinar/web1/dspy-baseline) and [chapter 3](/docs/bits/conversational-ai/webinar/web1/gepa) |

## An instruction

**In simple words.**

- An **instruction** is the sentence that tells a language model what to do.
- Change the instruction and the same model behaves differently.

**A tiny example.**

1. Instruction A: "Classify the message."
2. Instruction B: "Classify the message as billing, account or general. Answer with the label only."
3. For "I forgot my password." model A may answer with a sentence. Model B answers `account`.

- In words: the instruction is the one thing that webinar 1 changes. The model, the data and the score stay fixed.

**Why the webinar needs it.** Every optimiser in the webinar edits this sentence and nothing else.

**Check yourself.**

<details>
<summary><strong>Q.</strong> Name two things an instruction can fix without changing the model.</summary>

- The set of allowed labels.
- The format of the answer, for example label only.

</details>

## Labelled data and three sets

**In simple words.**

- A **labelled example** is a question with the right answer attached.
- A **training set** is what the optimiser learns from. A **validation set** picks the winner. A **test set** is kept for the final mark.
- Three sets are needed because a winner chosen on the same data it learned from looks better than it is.

**A tiny example.** A school has 12 past questions, 4 per topic.

1. Half go to the test set: 6 questions.
2. The other 6 are split 60 to 40: 3 for training and 3 for validation.
3. A **stratified** split keeps the topics in equal shares. Each topic has 2 questions in the test set.

```mermaid
flowchart TB
  A["12 labelled questions"] --> B["Test set: 6<br/>kept back"]
  A --> C["Remaining: 6"]
  C --> D["Training set: 3<br/>the optimiser learns here"]
  C --> E["Validation set: 3<br/>picks the winner"]
```

- Caption: the 50, 25, then 60 to 40 split of the lab, shrunk to 12 questions.

- In words: learn on one part, choose on a second, and report on a third that nothing has touched.

```python
import pandas as pd
from sklearn.model_selection import train_test_split

rows = [("billing", f"b{i}") for i in range(4)] + [("account", f"a{i}") for i in range(4)] + [("general", f"g{i}") for i in range(4)]
frame = pd.DataFrame(rows, columns=["intent", "text"])
rest, test = train_test_split(frame, test_size=0.50, random_state=42, stratify=frame["intent"])
train, val = train_test_split(rest, test_size=0.40, random_state=42, stratify=rest["intent"])
print("sizes: train", len(train), "val", len(val), "test", len(test))
print("test intents:", sorted(test["intent"]))

gold = ["billing", "account", "general", "billing", "account"]
guess = ["billing", "account", "billing", "billing", "general"]
score = [int(g == p) for g, p in zip(gold, guess)]
print("per-example scores:", score)
print("accuracy:", sum(score) / len(score), "| one example is worth", 100 / len(score), "points")
print("on 25 examples, one example is worth", 100 / 25, "points")
```

**Reading the output.**

```text
sizes: train 3 val 3 test 6
test intents: ['account', 'account', 'billing', 'billing', 'general', 'general']
per-example scores: [1, 1, 0, 1, 0]
accuracy: 0.6 | one example is worth 20.0 points
on 25 examples, one example is worth 4.0 points
```

- The sizes are 3, 3 and 6, as in the hand example.
- The test set holds 2 messages of each intent, so the split is stratified.

**Line by line.**

- `stratify=frame["intent"]` keeps the share of each intent equal in both parts.
- `random_state=42` makes the split repeat on every run.

**Why the webinar needs it.** The lab splits 50 messages into 15, 10 and 25 in [chapter 2](/docs/bits/conversational-ai/webinar/web1/dspy-baseline).

**Check yourself.**

<details>
<summary><strong>Q.</strong> You have 40 examples and split 50 per cent to test, then 60 to 40 on the rest. How many go to each set?</summary>

- Test: 20.
- The rest is 20. Training is 60 per cent of 20, which is 12. Validation is 8.

</details>

## A score of 0 or 1

**In simple words.**

- A **metric** gives one answer a score. For a label task, right is 1 and wrong is 0.
- **Accuracy** is the mean of the scores.

**A tiny example.** Five answers: right, right, wrong, right, wrong.

1. The scores are 1, 1, 0, 1, 0.
2. The sum is 3, so accuracy is 3 / 5 = 0.6.
3. With 5 examples one example is worth 20 points. With 25 examples it is worth 4 points.

- In words: on a small test set one example moves the score a lot, so a gain of 4 points can be one lucky message.

- The code block above prints these numbers.

**Why the webinar needs it.** The lab's baseline is 17 of 25, which is 68 per cent. One message is 4 points of it.

**Check yourself.**

<details>
<summary><strong>Q.</strong> A program gets 17 of 25 right. After tuning it gets 18 of 25. How big is the change in points?</summary>

- 18 / 25 = 72 and 17 / 25 = 68, so the change is 4 points.
- That is one message.

</details>

## Feedback beats a bare score

**In simple words.**

- A **score** says how good an answer is. A **hint** says which way to move.
- A written hint lets a model fix the cause. A bare score forces it to guess.

**A tiny example.** Guess a hidden number from 1 to 100. The secret is 37.

1. With a score only ("closer" or "not closer"), you guess at random and keep the closest.
2. With a hint ("too low" or "too high"), you halve the range each time: 50, 25, 37.
3. The hint finds 37 in 3 tries. A hint never needs more than 7 tries for a range of 100, because 2 to the power 7 is 128.

```mermaid
sequenceDiagram
  autonumber
  participant G as Guesser
  participant J as Judge
  G->>J: guess 50
  J-->>G: too high
  G->>J: guess 25
  J-->>G: too low
  G->>J: guess 37
  J-->>G: correct
```

- Caption: with a hint, three guesses are enough.

```python
import random

SECRET = 37


def blind_search(seed):
    rng = random.Random(seed)
    best, tries = rng.randint(1, 100), 1
    while best != SECRET:
        guess = rng.randint(1, 100)
        tries += 1
        if abs(guess - SECRET) < abs(best - SECRET):
            best = guess
    return tries


def guided_search():
    low, high, tries = 1, 100, 0
    while True:
        guess = (low + high) // 2
        tries += 1
        if guess == SECRET:
            return tries
        if guess < SECRET:
            low = guess + 1
        else:
            high = guess - 1


blind = [blind_search(seed) for seed in range(20)]
print("score only, tries over 20 runs: mean", sum(blind) / len(blind), "min", min(blind), "max", max(blind))
print("score plus 'too low' or 'too high', tries:", guided_search())
```

**Reading the output.**

```text
score only, tries over 20 runs: mean 114.4 min 4 max 291
score plus 'too low' or 'too high', tries: 3
```

- With a score only, the mean over 20 runs is 114.4 tries. The best run took 4 and the worst took 291.
- With a hint it takes 3 tries.

**Line by line.**

- `blind_search` keeps the closest guess so far. That is all a score allows.
- `guided_search` halves `low` and `high` using the hint. This is a binary search.

**Why the webinar needs it.** GEPA gives its second model a sentence with each score for the same reason. See [chapter 3](/docs/bits/conversational-ai/webinar/web1/gepa).

**Check yourself.**

<details>
<summary><strong>Q.</strong> Why is "Predicted billing, correct intent general" a better comment than "wrong"?</summary>

- It names the message, the guess and the truth.
- A model reading it can see which labels were mixed up.

</details>

## A search loop

**In simple words.**

- A **search loop** tries a candidate, scores it, and keeps it if it beats the best so far.
- It stops when the budget of tries runs out.

**A tiny example.**

1. The current best instruction scores 0.60.
2. A new candidate scores 0.56. It is worse, so it is dropped.
3. The next candidate scores 0.64. It is better, so it becomes the best.
4. With a budget of 3 tries the loop ends with 0.64.

```mermaid
flowchart LR
  A["Best so far"] --> B["Propose a candidate"]
  B --> C["Score it"]
  C --> D{"better?"}
  D -- yes --> E["It becomes the best"]
  D -- no --> F["Drop it"]
  E --> G{"budget left?"}
  F --> G
  G -- yes --> B
  G -- no --> H["Return the best"]
```

- Caption: the loop behind OPRO and GEPA, with the budget check at the bottom.

- In words: the loop never keeps a worse prompt, so the score you report can only stay or go up on the data it was judged on.

**Why the webinar needs it.** [Chapter 1](/docs/bits/conversational-ai/webinar/web1/apo-foundations) builds this loop and [chapter 3](/docs/bits/conversational-ai/webinar/web1/gepa) runs GEPA's version of it.

**Check yourself.**

<details>
<summary><strong>Q.</strong> Scores of four candidates in order are 0.60, 0.58, 0.66, 0.62. Which one does the loop keep?</summary>

- The third, at 0.66. It is the highest score seen.

</details>

## Best on at least one example

**In simple words.**

- A candidate can have a lower mean and still be the only one that gets one example right.
- Keeping candidates that are best on at least one example keeps variety alive.

**A tiny example.** Four validation examples.

1. Candidate A scores 1, 1, 1, 0. Its mean is 0.75.
2. Candidate B scores 1, 0, 0, 1. Its mean is 0.5.
3. A is best on examples 1, 2 and 3. B is best on example 4, because only B gets it right.
4. Both stay. Dropping B would lose the only answer to example 4.

- In words: do not judge a candidate by its mean alone. Ask whether anything else solves what it solves.

**Why the webinar needs it.** This is the Pareto part of GEPA. See [chapter 3](/docs/bits/conversational-ai/webinar/web1/gepa).

**Check yourself.**

<details>
<summary><strong>Q.</strong> Candidate C scores 1, 0, 0, 0 and candidate A scores 1, 1, 1, 0. Is C worth keeping?</summary>

- No. A is right wherever C is right, so C solves nothing that A does not.
- C is dominated by A.

</details>

## A rate limit

**In simple words.**

- A **token** is a small piece of text. A provider counts the tokens you send and receive.
- A **rate limit** caps tokens per minute. A call that would pass the cap is refused.

**A tiny example.** The lab's saved error text says: limit 8,000 tokens per minute, used 7,687, requested 854.

1. Used plus requested is 7,687 + 854 = 8,541.
2. That is 541 above the 8,000 cap, so the call is refused.
3. The text says to try again in about 4 seconds, when part of the minute has passed.

- In words: with a cap, many small calls fit and a few big ones do not, and a refused call does not give you an answer.

**Why the webinar needs it.** A refused call scores zero in an evaluation. [Chapter 3](/docs/bits/conversational-ai/webinar/web1/gepa) shows how this can hide a good prompt.

**Check yourself.**

<details>
<summary><strong>Q.</strong> The cap is 8,000 tokens per minute and each call needs about 900. How many calls fit in one minute?</summary>

- 8,000 / 900 = 8.9, so 8 whole calls.

</details>

## Where to go next

- Next: [Why prompt optimisation](/docs/bits/conversational-ai/webinar/web1/apo-foundations), the concept talk.
- Then: [DSPy signature, baseline and metric](/docs/bits/conversational-ai/webinar/web1/dspy-baseline) and [GEPA, feedback and error analysis](/docs/bits/conversational-ai/webinar/web1/gepa).
- Back to the [webinars overview](/docs/bits/conversational-ai/webinar/overview).
