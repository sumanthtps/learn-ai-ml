---
id: bits-api-s8-prereqs
title: "Before you start: the small ideas behind APIs for AI, language, images and sound"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/api-driven-cloud-architecture/session-8/before-you-start
description: "Plain background for session 8: a request and a response, a confidence score, splitting text into tokens, frequency in hertz, and the train, validation and test split, each with a small number you can check by hand."
tags: [bits, api, prerequisites, nlp]
---

**In one line.** Session 8 assumes five small ideas: a request gets a response, a model gives a score, text is cut into tokens, sound is a mix of frequencies, and data is split three ways.

:::tip Before you start
- You should know what an HTTP request is from the earlier REST sessions.
- Reading time about 15 minutes. After this page you can:
  - read a model score as a probability;
  - cut a sentence into tokens and count them;
  - say what a frequency of 440 Hz means;
  - split 1,000 examples into training, validation and test sets.
:::

## In 30 seconds

- You ask a service a question over HTTP and read its answer.
- A model answers with a label and a score between 0 and 1.
- Text is cut into small pieces before a model sees it.
- A musical note is a wave that repeats a fixed number of times a second.
- Data is split so a model is tested on examples it never learned from.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Request and response | You send a message, the service sends one back | Send an image, receive a label |
| Score | How strongly the model backs its answer, from 0 to 1 | 0.9999 is near certain, 0.5937 is nearly undecided |
| Token | A small piece of text | "playing" |
| Hertz (Hz) | Repeats per second | 440 Hz repeats 440 times a second |
| Frame | A short slice of a signal | 400 samples |
| Training, validation, test | Learn from, tune on, final exam | 700, 150, 150 |

## 1. A request and a response

A REST call is a message out and a message back. The request has an address (the endpoint), headers (extra information, such as what kind of client you are) and sometimes a body (your text or image). The response carries the result.

Example: send the text "I love this movie!" to a sentiment service. The response is a label (POSITIVE) and a score (0.9999).

An SDK is the same call wrapped in a function of your language, so you write `classify(text)` and the library builds the request.

## 2. A score is a probability

A score of 0.9999 means the model is almost sure. A score of 0.5 is a coin flip. For two labels, the scores add up to 1, so 0.5937 for POSITIVE means 0.4063 for NEGATIVE.

By hand: a model gives 0.5937 to POSITIVE. The gap to a coin flip is 0.5937 minus 0.5, which is 0.0937. That is small, so the answer is weak.

## 3. Tokens

A tokeniser cuts text into pieces. Cut "the weather is pleasant" at spaces and you get four tokens: the, weather, is, pleasant. If you then remove the stop words "the" and "is", two tokens remain: weather, pleasant.

A model may also cut a rare word into sub-word pieces, so one word can be several tokens.

## 4. Frequency and hertz

A wave that repeats 440 times a second is 440 Hz. One repeat takes 1 divided by 440, about 0.00227 seconds. A tone at 880 Hz repeats twice as fast and sounds an octave higher.

Speech is a mix of many frequencies that change from moment to moment. Speech recognition starts by measuring how strong each frequency is in every short slice of sound.

## 5. Training, validation and test

Take 1,000 labelled reviews. A common split is 700 for training, 150 for validation and 150 for test.

- Training changes the model's parameters.
- Validation helps you choose settings, such as which model or learning rate.
- Test is touched once, at the end, to report the final score on unseen examples.

If you tune on the test set, its score is no longer an honest estimate.

## Where to go next

Start with [AI and cognitive services](/docs/bits/api-driven-cloud-architecture/session-8/ai-and-cognitive-services).
