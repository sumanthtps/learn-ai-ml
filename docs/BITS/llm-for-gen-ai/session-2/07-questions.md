---
id: bits-llm-s2-questions
title: "Questions and answers: scaling laws, PII and what is examined"
sidebar_label: "7 · Questions and answers"
sidebar_position: 7
slug: /bits/llm-for-gen-ai/session-2/questions
description: "Questions raised at the end of the second class on tokens and context length, PII detection and how the examination is set, with the answers."
tags: [bits, llm]
---

> **Source:** BITS AIMLCZG536, question-and-answer period at the end of the second class

**In one line.** A training-token count is a total, not a count of distinct words; the context length is how many tokens the model reads at once, not how many it trains on; and a rule often beats a model for removing personal data.

:::tip Before you start

- You know the scaling-law numbers for tokens and parameters ([Scaling laws](/docs/bits/llm-for-gen-ai/session-2/scaling-laws)).
- You know what the context length is and how the training stages change it ([LM head and context length](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length), [Pre-training recipes](/docs/bits/llm-for-gen-ai/session-2/pre-training-recipes)).
- You know the stages of the pre-training data pipeline ([Pre-training data](/docs/bits/llm-for-gen-ai/session-2/pre-training-data)).

Reading time: about 15 minutes. After this chapter you can:

- say what the token count in a scaling-law table counts;
- relate the training tokens, the context length and the batches;
- choose between rules and a model as judge for removing personal data.

:::

## Tokens in the scaling laws

**When the scaling laws give a number of tokens, is it the total number of tokens processed, or the number of unique tokens?**

Unique tokens are used to build a vocabulary from the training tokens. In your text, the word the is one unique token, but in your text the can come many times. So when a model is said to be trained on 15 trillion tokens, they are not unique: it is the total number of tokens in the training text, repeats included.

## Context length and training tokens

**As the number of tokens increases, the context also increases. How does the context relate to the tokens?**

Context length, or context window, is the capability of your LLM to process the entire input at a time. Say the context length is 4000 tokens. In the case study, Qwen 3 reaches 32,000 in a later stage, but its training tokens are counted separately.

**So the context defines how many tokens the model holds at a time?**

Yes, at that time. Look at stage one in the case study: the input for training is 30 trillion tokens, but the context is 4096 tokens. That means that at one time during training, 4096 tokens get processed together, while the training tokens are far more than that. You divide the stream into batches, and the sequences in a batch match your context length. How you schedule your input data is a classical training question, the same as with images and datasets.

**So 30 trillion divided by 4K gives the number of context windows needed for training?**

You can say that, yes, but then there are batches and other training details. You need to understand how 30 trillion tokens are trained with a 4K context. Not everybody gives all the details, but you will find them in the experimental section of the papers. Qwen 3 and Llama 3 have papers.

:::note Added for this site
The division can be run: 30 trillion tokens divided by 4096 is about 7.32 billion sequences of 4096 tokens. This is the number of sequences in one pass over the data. A batch holds many of them, so the number of steps is that figure divided by the batch size.
:::

:::warning Not verified
It was said that a Llama 4 paper was once available and has since been withdrawn. This site did not check that. Use the Qwen 3 and Llama 3 papers for the details.
:::

**Is the use of the context length parallel processing, so that we get a faster response?**

Yes, correct, but the more important reason for increasing the context length is what you are using right now in ChatGPT or Claude: today you can input many documents. The idea is that the user can give more input, which the LLM can process. The more context, the better the answers come out. There are other issues with context, but they are not discussed here. That is the reason for the effort: to make the model more usable.

:::note Correction
Reading all the tokens of a window at the same time is a property of the transformer, and it helps speed. But the purpose of a longer context is capability, not speed. A longer window is more costly for the model, which is one of the issues with context mentioned above.
:::

## Pre-reading for the next module

The slides for the next topic, fine-tuning, follow the handout. At the end of every deck there are references, and these references form the pre-reading material.

## Removing PII in the data pipeline

**The pre-training data pipeline has filtering, deduplication, PII removal, and tokenize and pack. Filtering ended with the model as judge. How do we actually detect PII: with a regular expression, or with a model as judge? A number may be personal data, or it may be statistical data.**

You can use a model, but the best way in this case, where there is an ambiguity, is a heuristic. A number can be private data, or it can be an ordinary number such as a count. So I would suggest a heuristic-based filter. A model-based LLM filter can be used: Llama used one, because they were doing pre-training, and for pre-training it makes sense, since there is a lot of data and they did it in stages. But an LLM is expensive, and you do not want to use it every time. Why not write a rule-based method, or train any machine learning classifier, to identify and remove those numbers? Look at the cost perspective as well. Then, if you use a model, how well you write the prompt has to be tested. It lies in a clear understanding of the prompt and your definition: you define the constraints and things like that. But before you even use a model, ask: do you really need a model for that?

The demo below shows why digits alone are ambiguous, and how one hint word helps.

## What is examined

**The examination asks application questions, such as designing an LLM. How important are the case studies in the slides? How deep must we go into the research papers, for example the general, reasoning and long-context stages of Qwen?**

From the examination point of view, it is not needed. It is for your own knowledge. The case studies give a very high-level picture of how modern pre-training works: it does not work in a classical way, it works in a staged way. We cannot go into detail, because if we did, the entire course would go into that.

It is up to you. If you want, you can learn it. Generally the questions come from the slides and the discussions in class. Sample questions and sample papers are uploaded, so you will get an idea. Nothing will be asked from those research papers in detail, because that is not what was discussed in class. The area is very open, there is no book that has everything, and one cannot go into a single research paper of 200 pages with so many minor details. It is for you to explore if you are interested. The slides give the pointers.

## Code you can run

The demo uses only the Python standard library, so it runs anywhere and needs no download.

```python
import re

docs = [
    "Call me on 9876543210 after lunch.",
    "The survey has 9876543210 rows in total.",
    "Write to asha.rao@example.com for access.",
    "Order ids run from 1234567890 to 1234567999.",
    "Mobile: 9123456780.",
]

number = re.compile(r"\b\d{10}\b")
email = re.compile(r"\b[\w.]+@[\w.]+\.\w+\b")
hint = re.compile(r"(call|phone|mobile|whatsapp)\W{0,8}(\w+\W{0,3}){0,3}?\b\d{10}\b", re.I)

for text in docs:
    plain = bool(number.search(text))
    hinted = bool(hint.search(text))
    mail = bool(email.search(text))
    print(f"digits={plain!s:5} with_hint={hinted!s:5} email={mail!s:5} | {text}")

flag_plain = sum(bool(number.search(t)) for t in docs)
flag_hint = sum(bool(hint.search(t)) for t in docs)
print("flagged by digits only:", flag_plain, "of", len(docs))
print("flagged with a hint word:", flag_hint, "of", len(docs))
```

**Reading the output.** A run of ten digits is flagged in four of five lines when digits alone decide: a phone number, a row count, a range of order IDs and a mobile number. Only two of the five lines, the ones with a word such as call or mobile near the digits, are flagged when a hint word is required. The email line is caught by its own pattern. The cheap rule removes two false alarms here. It would still miss a phone number written without a hint word, so test any rule on a sample of your own data.

**Line by line.**

- `number` matches any run of exactly ten digits. It is the naive rule that confuses a count with a phone number.
- `hint` asks for a word such as call or mobile within a few words of the digits, which is the kind of context a rule can use.
- `email` has its own shape, which is unambiguous, so no hint is needed.

## Check yourself

- I can say why a stated training-token count is a total and not a count of distinct tokens.
- I can explain the difference between the context length and the number of training tokens, and say roughly how many sequences a token count gives.
- I can say why the main reason for a longer context is usability.
- I can choose between a rule, a classifier and a model as judge for removing personal data, and give the cost reason.
- I can say where examination questions come from.

## Where to go next

- Continue with the course map: [Course map](/docs/bits/llm-for-gen-ai/course-map).
- Related: [Pre-training data](/docs/bits/llm-for-gen-ai/session-2/pre-training-data) for the pipeline stages, including PII removal.
