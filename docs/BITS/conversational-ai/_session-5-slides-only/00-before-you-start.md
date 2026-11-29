---
id: bits-conv-s5-prereqs
title: "Before you start: number formats, growth rates, latency and cost"
sidebar_label: "0 · Before you start"
sidebar_position: 0
slug: /bits/conversational-ai/session-5/before-you-start
description: "Plain-language background on bytes and number formats, growth rates, percentiles, break-even and safe retries, for the rest of the Lecture 3 slides."
tags: [bits, prerequisites]
---

**In one line.** This page explains, in simple words, the everyday ideas behind the rest of the Lecture 3 slides: how big a model is in memory, why doubling the text can quadruple the work, and how latency and cost are counted.

:::tip Before you start
Reading time: about 15 minutes. Session 4 should be done first: see [Before you start](/docs/bits/conversational-ai/session-4/before-you-start) and [Choosing models](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts).

After this page you can:
- estimate a model's memory from its parameter count and number format;
- say why doubling the text can quadruple the work;
- read an average, a P99 and a break-even point.
:::

:::note Source and status
This page supports the rest of the Lecture 3 slides. The class recording for it was not available, so statements the lecturer added in class are not included yet. The background is added for this site and is not class material.
:::

## What the second part builds on

```mermaid
flowchart LR
  A["Session 4 (class of 21 Nov)<br/>attention, mixture of experts,<br/>small models"] --> C1["Efficient models and<br/>quantization"]
  B["Bytes and number formats"] --> C1
  Q["Linear versus quadratic growth"] --> C1
  C1 --> C2["Serving, cost, reliability"]
  A --> C2
  P["Averages and percentiles"] --> C2
  BE["Break-even and discounts"] --> C2
  R["Retries and safe repeats"] --> C2
```

| Prerequisite | One line | Where it is taught |
| --- | --- | --- |
| Attention and next-token generation | Tokens look at earlier tokens; output is built one token at a time | [Session 2](/docs/bits/conversational-ai/session-2/transformer-architecture) and [Choosing models](/docs/bits/conversational-ai/session-4/choosing-models-and-mixture-of-experts) |
| Bytes and number formats | Fewer bits per number means less memory | General background |
| Linear versus quadratic growth | Some costs grow with the square of the size | General background |
| Averages and percentiles | A mean hides rare slow cases; P99 shows them | General background |
| Break-even and discounts | Where a fixed cost beats a per-use price | General background |
| Retries and safe repeats | Resending a request must not repeat its effect | General background |

### Bits, bytes and number formats

**In simple words.** A bit is a single 0 or 1. Eight bits make a byte. A model's weights are numbers, and each number takes a fixed count of bits to store. Fewer bits means less memory but a coarser number, like rounding prices to whole rupees.

**A tiny example.** A model with 7 billion weights:

| Format | Bytes per weight | Memory |
| --- | --- | --- |
| 32-bit | 4 | 28 GB |
| 16-bit | 2 | 14 GB |
| 8-bit | 1 | 7 GB |
| 4-bit | 0.5 | 3.5 GB |

In words: memory is the number of weights times the bytes per weight.

**Why this session needs it.** The floating point and quantization sections of [Efficient models and quantization](/docs/bits/conversational-ai/session-5/efficient-models-and-quantization) shrink models this way, and the GPU memory estimate in [Serving, cost and reliability](/docs/bits/conversational-ai/session-5/serving-cost-and-reliability) starts from it.

**Check yourself.**

<details>
<summary><strong>Q.</strong> How much memory do 10 billion weights need at 8 bits each?</summary>

10 billion bytes, which is 10 GB.

</details>


### Linear versus quadratic growth

**In simple words.** If work grows linearly, twice the input means twice the work. If it grows quadratically, twice the input means four times the work, because every item is paired with every other item. Handshakes in a room are the usual picture: double the guests and the handshakes roughly quadruple.

**A tiny example.** Attention compares each of $n$ tokens with all $n$ tokens, so the work is about $n \times n$. For 1,000 tokens that is 1,000,000 pairs. For 2,000 tokens it is 4,000,000 pairs, four times as many. A method that carries a fixed-size summary instead grows by 2 times.

**Why this session needs it.** The quadratic complexity and state space model sections of [Efficient models and quantization](/docs/bits/conversational-ai/session-5/efficient-models-and-quantization) turn on this difference.

**Check yourself.**

<details>
<summary><strong>Q.</strong> What happens to quadratic work when the input triples?</summary>

It grows nine times ($3 \times 3$).

</details>


### Averages and percentiles

**In simple words.** An average adds everything and divides by the count, so a few very slow cases can hide. A percentile sorts the results and reads off a position: P50 is the middle value, P99 is the value that 99 out of 100 requests stay under. Users who meet the slow tail notice it.

**A tiny example.** Take 100 requests, where 98 take 1 second and 2 take 10 seconds. The average is $(98 \times 1 + 2 \times 10) / 100 = 1.18$ seconds and P50 is 1 second, which looks fine. P99 is 10 seconds, so one request in fifty is painfully slow.

**Why this session needs it.** The latency section of [Serving, cost and reliability](/docs/bits/conversational-ai/session-5/serving-cost-and-reliability) reports P50 and P99 for streamed responses.

**Check yourself.**

<details>
<summary><strong>Q.</strong> Which number exposes the slow requests: average or P99?</summary>

P99, because the average is dragged only slightly.

</details>


### Break-even and discounts

**In simple words.** Break-even is the volume at which two ways of paying cost the same. A taxi charges per trip; your own car has a fixed monthly cost and cheap trips. Below the break-even point the taxi is cheaper, above it your car wins. A discount of 90% means you pay 10% of the price.

**A tiny example.** Round numbers, made up for illustration: an API charges \$2 per 1M tokens, and running your own server costs \$100 a month (extra running cost ignored). Break-even is $100 / 2 = 50$M tokens a month. At 80M tokens the API costs \$160 against \$100. A cached read at 90% off turns \$2.50 per 1M into \$0.25 per 1M.

**Why this session needs it.** The prompt caching, routing and self-hosting break-even sections of [Serving, cost and reliability](/docs/bits/conversational-ai/session-5/serving-cost-and-reliability) use these ideas.

**Check yourself.**

<details>
<summary><strong>Q.</strong> With the numbers above, what does 20M tokens a month cost on the API?</summary>

$20 \times \char36 2 = \char36 40$, which is cheaper than \$100 self-hosted.

</details>


### Retries and safe repeats

**In simple words.** Networks fail at random, so programs try again. A retry should wait a little longer each time (back-off), for example 1, 2 then 4 seconds. An action is idempotent when doing it twice has the same effect as doing it once. Think of a lift button: pressing it twice does not call two lifts.

**A tiny example.** A payment of 500 has the request ID `pay-881`. The first arrival charges the account, taking the balance from 1,000 to 500. A retry with the same ID finds the ID already used, charges nothing and returns the same receipt. The balance stays 500. Three retries with 1, 2 and 4 second waits add 7 seconds.

**Why this session needs it.** The reliability and case study sections of [Serving, cost and reliability](/docs/bits/conversational-ai/session-5/serving-cost-and-reliability) require safe repeats.

**Check yourself.**

<details>
<summary><strong>Q.</strong> Why is a blind retry of a card charge dangerous?</summary>

If the first attempt had succeeded, the card is charged twice.

</details>


## Words you will meet in this part

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Quantization | Storing weights in fewer bits | 70B in INT8 is 70 GB |
| KV cache | Saved keys and values of earlier tokens | 1.07 GB for Llama 2 7B at 2K context |
| Prefill, decode | Process the input at once; then one new token per step | A long prompt lengthens prefill |
| Circuit breaker | Stops calling a dependency that keeps failing | A dead payment tool is skipped |

## Quick self-test

<details>
<summary><strong>Q1.</strong> How much memory do 7 billion weights need at 4 bits each?</summary>

3.5 GB.

</details>

<details>
<summary><strong>Q2.</strong> Quadratic work: input goes from 500 to 1,000 tokens. How many times more work?</summary>

Four times.

</details>

<details>
<summary><strong>Q3.</strong> What is P99?</summary>

The latency that 99% of requests stay under.

</details>

<details>
<summary><strong>Q4.</strong> What does idempotent mean?</summary>

Doing it twice has the same effect as doing it once.

</details>

<details>
<summary><strong>Q5.</strong> What is the difference between prefill and decode?</summary>

Prefill processes all input tokens at once; decode produces one new token per step.

</details>

## Start here

- First chapter: [Efficient models and quantization](/docs/bits/conversational-ai/session-5/efficient-models-and-quantization).
- Revision sheet for this part of the session: [Session 5 cheatsheet](/docs/bits/conversational-ai/session-5/cheatsheet).
