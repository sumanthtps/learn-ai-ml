---
id: bits-conv-s5-token-economics
title: "Token economics and self-hosting"
sidebar_label: "3 · Token economics"
sidebar_position: 3
slug: /bits/conversational-ai/session-5/token-economics
description: "What input, output and cached tokens cost, how prompt caching cuts a repeated prompt by about 90 percent, what routing saves per month, when self-hosting beats an API, and how a system plans for failure."
tags: [bits, conversational-ai, cost, prompt-caching, self-hosting]
---

**In one line.** The bill for a language model is tokens times a price, so cap the output, cache the repeated prompt, route easy questions to a cheap model, and self-host only when volume, privacy or control justify the fixed cost.

:::note Source and status
This chapter follows class meeting 5 (28 November 2026), from the token price list to the question-and-answer on caching and where to find model details. All prices are an illustrative price list as given in class: live prices differ and change, so read the provider's pricing page before you plan. The code, the break-even sketch, the practice questions and the notes marked "Added for this site" are not from the class. The code was run with numpy 2.5.5.
:::

:::tip Before you start
- You should know what a token is and why input and output are counted separately: see [Context, memory and orchestration](/docs/bits/conversational-ai/session-4/context-memory-orchestration), which already covers why output tokens usually cost more than input tokens.
- You should know what a small model and a router are: see [Efficient models and model tiering](/docs/bits/conversational-ai/session-5/efficient-models).
- Reading time about 25 minutes, plus 5 minutes to run the code.
- After this chapter you can compute a request bill, the saving from prompt caching, the monthly cost of a routing setup, and a break-even volume for self-hosting, and you can list the reliability patterns of a production system.
:::

## In 30 seconds

Paying for a language model is like paying for a taxi by the kilometre. The words you send in cost one rate, the words it writes out cost a higher rate, and words it has seen a minute ago cost a very low rate.

So the cheap tricks are simple: write shorter answers, resend the same long prompt as cached text, and send easy questions to a small model. If your volume is huge, you may rent or buy your own servers instead, but then you also pay for the people who run them.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Input tokens | Tokens you send in the prompt | System prompt plus question |
| Output tokens | Tokens the model writes back | The answer |
| Cached input | Input tokens the provider has already processed and kept | A PDF you keep asking about |
| Prompt caching | The name for cached input in Anthropic's API, set with `cache_control` | Mark the PDF block as reusable |
| Model routing | Send each question to the cheapest model that can answer | Easy to small, hard to large |
| Self-hosting | Running the model on your own servers | A rented GPU box |
| Break-even | The volume at which two options cost the same | 5 billion tokens a month |
| Idempotent action | An action that can be repeated without a second effect | Charge the card once, even on a retry |

## The price list

An illustrative price list, per 1 million tokens, as given in class:

- **Input**: \$2 for 1 million tokens.
- **Output**: \$10 for 1 million tokens.
- **Cached input**: a third column, priced much lower than the input.

The prices were quoted for "GPT-6.1".

:::note Correction
The model name "GPT-6.1" is as heard in the recording and may be a version name. It was not confirmed against a vendor page today, and no vendor price list was opened. Treat \$2 and \$10 as an illustration. Because output costs 5 times input here (\$10 against \$2), a long answer costs more than a long question.
:::

:::warning Not confirmed
No live price was checked for this chapter. Do not budget from these numbers. Open the provider's pricing page and note the date.
:::

### Worked example: one call

A request of 2,000 input tokens and 250 output tokens at \$2 and \$10 per million:

1. Input: $2{,}000 \times 2 / 1{,}000{,}000 = \char36 0.004$.
2. Output: $250 \times 10 / 1{,}000{,}000 = \char36 0.0025$.
3. Total: \$0.0065.
4. Cap the answer at 50 tokens and the output part is \$0.0005, so the total is \$0.0045.

In words: bill = input tokens times the input price plus output tokens times the output price. The output part looks small, but it is paid at 5 times the rate.

## What cached input is

When you call a language model through an API, you send a prompt. The prompt usually includes:

- a system prompt, which holds the instructions,
- maybe a big chunk of reference documents,
- the conversation history,
- and finally the user's actual new question.

- In many real-world uses, such as chatbots, coding assistants and retrieval systems, a huge chunk of the prompt is identical request after request.
- The system instructions do not change.
- The reference document does not change.
- Only the last user message changes.

- Suppose you upload one document to a chat product and keep asking about it.
- The questions Q1, Q2, Q3 keep changing.
- The PDF and the system prompt stay the same.
- The model can automatically keep that stable part cached, so you do not send the same PDF again and again at full price.
- Without caching, every request pays the full price for the stable part.

- GPT models support cached input.
- Claude supports cached input.
- Gemini supports cached input.
- For the cached part, the token cost is very much reduced.

- **Prompt caching** lets you mark a chunk of your prompt as "this will probably repeat".
- The model saves the processed state of that chunk internally.
- That is why the cached input price is very low.

- Another name for cached input is prompt caching.
- Anthropic calls it prompt caching, and you configure it with `cache_control` in your API call.
- Generally the feature is called cached input.

:::note Correction
In the recording the sentence "Only Anthropic calls this prompt caching" is too strong: the name and the settings vary by provider and over time. Check the provider's documentation for the exact name, the minimum prompt size and how long a cache lives.
:::

```mermaid
flowchart TB
  REQ["Request:<br/>stable prefix, then new question"] --> CHK{"Is the prefix the same<br/>as one kept earlier?"}
  CHK -->|yes| HIT["Cached input:<br/>low price"]
  CHK -->|no| MISS["Normal input price<br/>(and written to the cache)"]
  HIT --> GEN["Process the new question<br/>and answer"]
  MISS --> GEN
```

**Figure: what happens to the stable part of a prompt.** Put the stable text first and the changing question last, so the prefix can match.

:::note Added for this site
"Put the stable text first" is our addition. Caches match on a prefix, so a changed word near the start of the prompt makes the whole prefix new. The class gave the idea of caching, not this rule. Confirm it in your provider's documentation.
:::

### Worked example: 100 requests on a 10,000-token document

Illustrate with a model that charges \$3 per 1 million input tokens.

1. Without caching: 10,000 tokens times 100 requests is 1,000,000 tokens. At \$3 per million that is \$3.00.
2. With caching, the first request writes the cache: 10,000 tokens at \$3.75 per million is \$0.0375.
3. The next 99 requests read the cache: 10,000 tokens at \$0.30 per million is \$0.003 each, so \$0.297 in all.
4. Together: \$0.0375 + \$0.297 = \$0.3345, about \$0.33.
5. Saving: \$3.00 against \$0.33 is almost 90%.

In words: the first request pays a little extra to write the cache, and every later one pays about a tenth. The cheap price needs the same prefix.

:::note Correction
In the recording, "0.2987" and "0.3" are rounded forms of \$0.297 and \$0.3345. The exact total is \$0.3345, which the class rounded to \$0.33.
:::

## Code you can run: the bill and the cache

We first compute one call, then the cached and uncached cost of 100 requests, and the request number from which caching pays.

```python
import numpy as np

IN_PRICE, OUT_PRICE = 2.0, 10.0
print("output costs", OUT_PRICE / IN_PRICE, "times input")

def bill(inp, out, cached=0, p_in=IN_PRICE, p_out=OUT_PRICE, p_cached=None):
    p_cached = p_in if p_cached is None else p_cached
    fresh = inp - cached
    return (fresh * p_in + cached * p_cached + out * p_out) / 1e6

print("one call, 2,000 in and 250 out: $%.6f" % bill(2000, 250))
print("same call, output capped at 50: $%.6f" % bill(2000, 50))

tokens, requests, price = 10_000, 100, 3.0
plain = tokens * requests * price / 1e6
write = tokens * (price * 1.25) / 1e6
reads = np.full(requests - 1, tokens * (price * 0.10) / 1e6)
cached_total = write + reads.sum()
print("without caching: $%.4f" % plain)
print("first request, cache write at $3.75 per 1M: $%.4f" % write)
print("99 cache reads at $0.30 per 1M: $%.4f" % reads.sum())
print("with caching: $%.4f, saving %.1f%%" % (cached_total, (1 - cached_total / plain) * 100))

running = np.cumsum(np.concatenate(([write], reads)))
no_cache_running = np.arange(1, requests + 1) * tokens * price / 1e6
cheaper = int(np.argmax(running < no_cache_running)) + 1
print("caching is cheaper from request number", cheaper)
print("two requests: cached $%.4f, plain $%.4f" % (running[1], no_cache_running[1]))
print("one request only: cached $%.4f, plain $%.4f" % (running[0], no_cache_running[0]))
```

**Reading the output**

- Output costs 5.0 times input. One call costs \$0.006500, and capping the answer at 50 tokens makes it \$0.004500.
- Without caching, 100 requests cost \$3.0000. With caching they cost \$0.3345: a write of \$0.0375 and reads of \$0.2970.
- The saving prints as 88.8%, which is the "almost 90%" of the hand example. The sum is 0.3345 out of 3.00, or 11.15%.
- Caching is cheaper from request 2. After two requests the cached bill is \$0.0405 against \$0.0600. For one request only, caching costs more (\$0.0375 against \$0.0300), because of the write surcharge.

**Line by line**

- `write` uses 1.25 times the price, which is \$3.75 per million. `reads` uses 0.10 times, which is \$0.30 per million.
- `np.cumsum` gives the running total after each request. `np.argmax(running < no_cache_running)` finds the first request where caching is cheaper in total.

## Routing: what a chat bot costs per month

- Suppose you build a chat bot with 80,000 turns per day.
- If every turn goes to the large model, that costs \$780 per day. If every turn goes to the small model, that costs \$78 per day.
- That is the permanent bill.

- If you use **model routing**, a simple question goes to the small model and a complex question goes to the large model.
- Several models can serve one task, and so we can create a suitable workflow so that the cost falls.
- The workflow architectures are in [Context, memory and orchestration](/docs/bits/conversational-ai/session-4/context-memory-orchestration).

:::note Correction
The recording says "80 turns per day", "\$7780" and "\$78 per month". The numbers that fit are 80,000 turns a day, \$780 per day for the large model and \$78 per day for the small model (\$2,340 per 30-day month). To get these totals the turns must average 2,000 input and 250 output tokens, at \$3 and \$15 per million for the large model and \$0.30 and \$1.50 for the small one. Those token counts and prices are our assumptions chosen to reproduce the totals, not figures from the recording.
:::

### Worked example: a 70/30 split

1. One large turn: $2{,}000 \times 3 / 10^6 + 250 \times 15 / 10^6 = 0.006 + 0.00375 = \char36 0.00975$.
2. One small turn: one tenth of that, \$0.000975.
3. 80,000 large turns: $80{,}000 \times 0.00975 = \char36 780$ per day.
4. With 70% small and 30% large: $56{,}000 \times 0.000975 + 24{,}000 \times 0.00975 = 54.60 + 234.00 = \char36 288.60$ per day.
5. Per 30 days: \$8,658, against \$23,400 for large only.

In words: the bill is the weighted average of the two prices, so the share you send to the cheap model decides the saving.

The code below prints these.

```python
def bill(inp, out, p_in, p_out):
    return (inp * p_in + out * p_out) / 1e6

turns = 80_000
large = bill(2000, 250, 3.0, 15.0)
small = bill(2000, 250, 0.30, 1.50)
print("per turn large $%.5f small $%.6f" % (large, small))
for name, share in (("large only", 0.0), ("small only", 1.0), ("70% small", 0.7)):
    day = turns * (share * small + (1 - share) * large)
    print("%-11s $%8.2f per day  $%9.2f per 30 days" % (name, day, day * 30))
```

**Reading the output**

- Per turn: \$0.00975 for large and \$0.000975 for small.
- Large only: \$780.00 per day, \$23,400.00 per 30 days. Small only: \$78.00 and \$2,340.00. The 70/30 mix: \$288.60 and \$8,658.00. All match the hand numbers.
- The mix saves 63.0% against large only. It is not simply the small model's cost, because the 30% of hard turns still go to the large model.

**Line by line**

- `bill` here is the short form of the earlier function, with no cached tokens, so the block runs on its own.

## Lab: the routing saving

The lab is the cascade lab from the previous chapter, used here as a bill. Costs are relative to the large model, so multiply by \$780 to get dollars per day.

import BitsModelTierLab from '@site/src/components/viz/BitsModelTierLab';

<BitsModelTierLab />

**What each control does**

- **easy share** and **sent to small**: the fraction of easy queries, and the fraction sent to the small model.
- **small costs 1/N of large**: here the small turn costs one tenth of a large turn, so set N to 10.
- **validator catch rate**: keep it at 0% for this chapter.

**Try it yourself**

1. Set easy share to 70%, sent to small to 70%, N to 10, validator to 0%. The cost per query is 0.370, a saving of 63.0%. Times \$780 that is \$288.60 per day.
2. Set both shares to 90%. The cost is 0.190, so \$148.20 per day and \$4,446 per 30 days. A better router pays off fast.
3. Set both shares to 50%. The cost is 0.550, so \$429 per day and \$12,870 per 30 days. A cautious router saves little.
4. Leave sent to small at 90% but set easy share to 50%. The cost stays 0.190 but answers right fall, because hard questions are answered by the small model. The bill does not show that.

## Self-hosting against a proprietary API

- An API is a proprietary model you pay for per token.
- Self-hosting means you run the model yourself.
- The comparison, as stated in class:

| Factor | API (proprietary) | Self-hosted |
| --- | --- | --- |
| Upfront cost | Nothing (\$0) | Rent: \$0. Buy: you must buy the servers to deploy on |
| Monthly cost for 1 billion tokens | Token cost | Server cost only |
| Maintenance | None: you maintain nothing | DevOps and on-call: you maintain it on your own |
| Data privacy | Data is sent to the vendor | Full control |
| Latency | Variable, on shared capacity | Depends on the GPU |
| Break-even point | Wins at most volumes | Wins only above a certain volume |

So self-hosting has drawbacks, but you have your own privacy.

### Worked example: a break-even sketch

If the API costs \$2 per million input tokens, then 1 billion input tokens cost \$2,000. Suppose a self-hosted setup costs \$10,000 a month all in, counting servers and people.

1. Break-even volume: \$10,000 divided by \$2,000 per billion is 5 billion tokens a month.
2. Below 5 billion, the API is cheaper. Above it, self-hosting is.
3. If the server is busy only half the time, the effective fixed cost doubles and break-even moves to 10 billion.

In words: break-even is the fixed monthly cost divided by the API price per token.

:::note Added for this site
The class gave the factors in the table, not a dollar figure for the server. The \$10,000 is our assumption to show the arithmetic, and the \$2 per million is the class's illustrative input price. Output tokens, GPU throughput and quality differences are ignored.
:::

```python
import numpy as np

API_PER_BILLION = 2.0 * 1000
print("API at $2 per 1M tokens = $%.0f per 1B tokens" % API_PER_BILLION)

fixed = np.array([5_000, 10_000, 20_000, 40_000], dtype=float)
breakeven = fixed / API_PER_BILLION
for f, b in zip(fixed, breakeven):
    print("fixed monthly cost $%6.0f -> break-even %.1fB tokens per month" % (f, b))

volumes = np.array([1, 2, 5, 10, 20], dtype=float)
FIXED = 10_000.0
print("volume  API cost  self-host  cheaper")
for v in volumes:
    api = v * API_PER_BILLION
    print("%4.0fB  $%7.0f  $%8.0f  %s" % (v, api, FIXED, "self-host" if FIXED < api else "API"))

print("API price halves to $1 per 1M:", FIXED / (API_PER_BILLION / 2) / 1, "B tokens to break even")
print("API price at 5% of $2 (small tier):", round(FIXED / (API_PER_BILLION * 0.05), 1), "B tokens to break even")

for u in np.array([1.0, 0.5, 0.25]):
    effective = FIXED / u
    print("server busy %.0f%% of the time: effective fixed cost $%.0f, break-even %.1fB" % (u * 100, effective, effective / API_PER_BILLION))
```

**Reading the output**

- Break-even is 2.5, 5.0, 10.0 and 20.0 billion tokens for fixed costs of \$5,000, \$10,000, \$20,000 and \$40,000.
- At \$10,000, the API wins at 1B, 2B and 5B (a tie at 5B) and self-hosting wins at 10B and 20B.
- If the API price halves, break-even doubles to 10.0 billion. If the model is a cheap small tier at 5% of the price, break-even is 100.0 billion tokens. Self-hosting rarely beats a cheap API.
- A half-idle server needs 10.0 billion tokens to break even, and a quarter-busy one needs 20.0 billion.

**Line by line**

- `FIXED / (API_PER_BILLION / 2)` is the break-even when the API price is halved. Dividing by 1 changes nothing and only keeps the unit "billions".

## Reliability: planning for failure

A production system plans for failure. We use these patterns:

- **Timeouts and retries.** Stop waiting after a limit, then try again.
- **Fallbacks.** Switch to another model or provider.
- **Escalate to a human.** Hand over with the full context when confidence is low.
- **Graceful degradation.** If a tool is down, answer from the knowledge base and say so.
- **Make actions idempotent.** Retries never double-charge: repeats are safe.
- **Stop calling a failing dependency, and recover gradually.** This is a circuit breaker.

These are designed in when building agentic systems, and they are taken up again in later chapters.

:::note Correction
The recording renders "fallbacks" as "callbacks", "idempotent" as "item potent", "safe repeats" as "save repeats" and "stop calling" as "start calling". "Escalate to full context" means passing the whole conversation to the human.
:::

## Questions and answers

**Does chain-of-thought text get cached too?**

Yes, it is kept as part of the context. Cached input tries to hold all the things that have happened in the context window, and that is optimised too.

**Is prompt caching a kind of KV caching?**

- No. Prompt caching and KV caching are different.
- KV caching happens inside the model, in the attention computation.
- Nowadays all models come with it.
- You dedicate a memory space for the KV cache.
- Prompt caching is the provider's billing feature described above.
- KV caching is covered in [Quantisation, KV cache and paged attention](/docs/bits/conversational-ai/session-5/quantization-and-kv-cache).

**What about P50 and P99?**

The percentile latencies P50 and P99 are discussed in more detail when the group next meets.

**How big is the cache for a single prompt, and how do models handle so many prompts?**

- The cache lives inside a session.
- Think of your own use: once the session ends, the cache is gone.
- Beyond the context window there can be no prompt cache, so optimise your prompts.
- Once a conversation crosses the limit, a new session starts.
- That limit is larger in the pro and max versions.

:::note Correction
The size "0.07" in the question was not identified from the recording, so it is not explained here.
:::

**Where can I find details of a model?**

- Frontier models do not disclose everything.
- For the GPT models, go to the OpenAI website.
- For Claude, go to the Claude website.
- For open models, many sites exist: Hugging Face gives details, and so does Ollama.
- No single source gives the whole picture.
- The figures in the course slides were taken from those sites in October 2026 and not updated after October.

## Common mistakes

- **Budgeting from list prices alone.** It feels exact. But the price list changes, and output costs more than input. Re-read the provider's page and model the output length.
- **Expecting a cache hit after changing the prompt.** The cache needs the same stable part. Put the stable text first, and keep the changing question last.
- **Forgetting the write surcharge.** A single request costs more with caching (\$0.0375 against \$0.0300 in the example). Cache only what repeats.
- **Choosing self-hosting for the token price.** The server and the people are fixed costs. Self-host for privacy, control or steady high volume.
- **Retrying a payment without an idempotent action.** A retry then charges twice. Give each action an identity so a repeat has no second effect.

## Practice questions

:::note Added for this site
The recording had no quiz. These questions are written for the site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> At \$2 input and \$10 output per million tokens, what does a call with 1,000 input and 1,000 output tokens cost?</summary>

- Input: $1{,}000 \times 2 / 10^6 = \char36 0.002$.
- Output: $1{,}000 \times 10 / 10^6 = \char36 0.01$.
- Total \$0.012.
- Most of it is output.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What part of a prompt is worth caching?</summary>

The part that repeats request after request: system instructions, reference documents and fixed examples. The user's new question changes, so it is not cached.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Prompt caching costs 1.25 times the price to write and 0.10 times to read. Is it worth it for 2 requests?</summary>

- Two plain requests cost $2 \times 1 = 2$ units.
- Cached: $1.25 + 0.10 = 1.35$ units.
- Yes, from the second request on.
- For a single request it costs 1.25 against 1, a loss.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A bot gets 80,000 turns a day. Large turns cost \$0.00975 and small ones \$0.000975. What does an 80/20 mix cost per day?</summary>

- Small: $64{,}000 \times 0.000975 = \char36 62.40$.
- Large: $16{,}000 \times 0.00975 = \char36 156.00$.
- Total \$218.40 per day, about 72% below \$780.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Self-hosting costs \$16,000 a month all in. The API costs \$4 per million tokens. What is the break-even volume?</summary>

- \$4 per million is \$4,000 per billion.
- $16{,}000 / 4{,}000 = 4$ billion tokens per month.
- Below that, the API is cheaper.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Name two reasons to self-host even below the break-even volume.</summary>

- Data privacy: the data must not leave your servers.
- Control: you need a custom model, or a latency you can predict on your own GPUs.
- The cost is then the price of that need.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Why must a retried action be idempotent?</summary>

- A timeout does not say whether the first attempt worked.
- If the retry runs the action again and the action is not idempotent, the customer is charged twice.
- An idempotent action has no second effect.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> How does KV caching differ from prompt caching?</summary>

KV caching keeps keys and values inside the model during generation, so it does not recompute attention for earlier tokens. Prompt caching is a provider feature that keeps the processed state of a repeated prompt prefix across requests, at a lower price.

</details>

## Go deeper

- Provider pricing and prompt caching documentation pages. None was opened for this chapter, so every price is the class's illustration.
- [Efficient models and model tiering](/docs/bits/conversational-ai/session-5/efficient-models), for the cascade behind routing.

## Check yourself

- I can compute the cost of a call from input tokens, output tokens and prices.
- I can compute the saving of prompt caching for repeated requests and say when it does not help.
- I can compute a monthly bill for a routing split.
- I can compute a self-hosting break-even and name the non-cost reasons to self-host.
- I can list the reliability patterns and say what idempotent means.

## Where to go next

- **Previous**: [Quantisation, KV cache and paged attention](/docs/bits/conversational-ai/session-5/quantization-and-kv-cache).
- **Next**: [Function calling and JSON schema](/docs/bits/conversational-ai/session-5/function-calling), where the model starts to use tools.
