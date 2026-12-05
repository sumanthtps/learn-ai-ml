---
id: bits-llm-s6-decoding-recap
title: "Decoding recap and temperature examples"
sidebar_label: "1 · Decoding recap"
sidebar_position: 1
slug: /bits/llm-for-gen-ai/session-6/decoding-recap
description: "A recap of how an LLM generates text at inference, the corrected steps of top-p sampling, and temperature worked with small numbers, with questions on how temperature and top-p interact and which applications need sharp or flat outputs."
tags: [bits, llm]
---

import BitsDecodingLab from '@site/src/components/viz/BitsDecodingLab';
import Infographic from '@site/src/components/Infographic';

:::note Source and status
- This chapter follows class meeting 6 (5 Dec 2026), the first part: the recap of session 5, the corrected top-p steps, the temperature questions and the toy temperature example.
- The statements are kept in the order they were made, and the audience questions are rewritten as reader questions.
- The pictures are the session 5 slide pictures, reused because session 6 repeats those slides.
- The three-word temperature example came from a slide that is not in the two decks of this session.
- Its spoken numbers were garbled, so they are recomputed here. See the Correction note in that section.
- The sentiment example numbers and the practice questions are written for this site.
- All code was run with numpy 2.5.5 on 5 Dec 2026.
- The lab `BitsDecodingLab` was built earlier for session 5. It was not opened in a browser for this chapter.
:::

**In one line.** An LLM gives one probability per vocabulary token. A decoding rule picks a token from that list, and temperature reshapes the list first.

:::tip Before you start

- How text is generated one token at a time ([Autoregressive generation and prompt templates](/docs/bits/llm-for-gen-ai/session-5/autoregressive-generation)).
- Greedy, top-k and top-p, with a window of allowed tokens ([Decoding: greedy, top-k, top-p](/docs/bits/llm-for-gen-ai/session-5/decoding)).
- Softmax, which turns scores into probabilities that add up to 1.

Reading time: about 35 minutes. After this chapter you can:

- state the steps of top-p sampling in the right order, and say when the window grows;
- compute softmax at a temperature by hand, and say which way each temperature moves the distribution;
- choose a sharp or a flat setting for a given application, and explain why a sharp setting can make top-p useless.

:::

## In 30 seconds

- A model does not write words. It scores every word in its vocabulary for the next position.
- A decoding rule turns that score list into one choice. Always taking the best is greedy.
- Top-p keeps a shortlist of the best words, then draws one at random from the shortlist.
- Temperature is a dial that sharpens or flattens the list before the rule runs.
- Think of a class vote for the next word. Low temperature is one loud voice. High temperature is everyone talking at the same volume.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Autoregressive | Each new token is fed back in to predict the one after it | `The dog bit` then `the` |
| Greedy decoding | Always take the highest-probability token | 0.75 beats 0.22 |
| Top-p (nucleus) | Keep the smallest top group whose probabilities add up to at least p | 0.43 + 0.37 = 0.80 |
| Window | The tokens still allowed after the cut | 2 tokens out of 50,000 |
| Logit | The raw score before softmax | `ln 0.75 = -0.288` |
| Temperature T | The number every logit is divided by before softmax | T = 1.5 |
| Sharper | One token holds more of the probability | 0.906 for one token |
| Flatter | The probabilities move closer to each other | 0.498, 0.331, 0.170 |
| Extractive and abstractive summary | Pick out existing keywords, or write new sentences | A list of keywords against a rewritten paragraph |

## Big picture

```mermaid
flowchart LR
  A["Prompt and tokens so far"] --> B["LLM forward pass"]
  B --> C["Logits: one score per vocabulary token"]
  C --> D["Divide by T, then softmax"]
  D --> E["Decoding rule: greedy, top-k, top-p, random"]
  E --> F["One next token"]
  F --> A
```

- Where to look: 1. the loop from the chosen token back to the prompt; 2. the two boxes in the middle, temperature then the rule.

## The idea in plain words

- Recap point: training and inference differ in what runs in parallel.
- Training sees the whole sentence, so all positions are computed together.
- Inference has no future tokens yet, so it runs one token at a time.
- Decoding is the only place where a choice is made.
- Temperature changes the list. The rule picks from the changed list.

## Worked example, step by step

A toy vocabulary has three words: `gold`, `silver`, `magic`. Their probabilities are 0.75, 0.22 and 0.03. The logits are the natural logarithms of these.

1. T = 1. Nothing changes. The probabilities stay 0.75, 0.22, 0.03.
2. T = 1.5. For logits equal to `ln p`, the numerator $e^{z/T}$ equals $p^{1/T}$, and $1/1.5 = 0.667$.
3. Compute the powers: $0.75^{0.667} = 0.8255$, $0.22^{0.667} = 0.3644$, $0.03^{0.667} = 0.0965$.
4. Add them: $0.8255 + 0.3644 + 0.0965 = 1.2865$.
5. Divide each by 1.2865: `gold` 0.642, `silver` 0.283, `magic` 0.075.
6. The favourite fell from 0.75 to 0.642. The last word rose from 0.03 to 0.075. The list is flatter.

In words: a bigger T pulls the probabilities towards each other, and every one still adds up to 1.

## Why a recap: the one-line summary of top-p was ambiguous

- Last session, top-p sampling was summarised in one line. That line caused confusion about the decoding algorithm.
- The correct steps were collected, and the slide was updated with them. The updated slides are on the course site.
- Takeaway: a one-line summary of a rule loses the order of its steps. Use the numbered steps below.

## Recap: how inference generates text

- Session 5 covered LLM inference, which is autoregressive text generation.
- During training, teacher forcing is used.
  - Teacher forcing means every position is given its true previous tokens.
  - So the next-token prediction for all positions can be computed in parallel inside the self-attention block.
- During inference, that parallel computation is not possible.
  - The next token is not known yet, so the generation step is sequential.
- In one forward pass, the last block of the LLM gives a probability for every token in the vocabulary.
  - With a 50,000-token vocabulary there are 50,000 probabilities, one distribution that adds up to 1.
- Picking the highest-probability token is the next-token prediction objective.
  - During training the model is scored on that highest-probability choice.
- A decoding block turns this architecture into a generative one.
  - It is the decoding algorithm block, not the decoder block of the transformer.
- So the choice is no longer fixed to the highest token. Greedy is one rule, and sampling from the distribution is the other family.
- Session 5 discussed greedy, top-p, top-k and sampling.

:::note Correction
- A forward pass gives one probability distribution over the vocabulary, not 50,000 distributions.
- The 50,000 is the number of probabilities inside that one distribution.
:::

<Infographic src="/img/bits-llm/s5-deck-34-decoding-overview.svg" alt="Decoding overview: the task of choosing a token from the model probabilities, the quality and diversity trade-off, the three pillars greedy, top-p and top-k, temperature, and a note on beam search, next to the flow of Deep Learning is very through the LLM and a decoding algorithm to powerful." caption="Where to look: 1. the flow on the right, prompt to LLM to decoder to token; 2. the three pillars on the left." />

## Top-p sampling: the corrected steps

- Where it is detailed: [Decoding: greedy, top-k, top-p](/docs/bits/llm-for-gen-ai/session-5/decoding). Only the order is fixed here.

```mermaid
flowchart TD
  A["1. Sort the probabilities from largest to smallest"] --> B["2. Pick the threshold p, a hyperparameter"]
  B --> C["3. The nucleus is the window of top tokens whose sum is greater than or equal to p"]
  C --> D["4. Rescale the window so it adds up to 1"]
  D --> E["5. Sample one token from the window"]
```

- Where to look: 1. step 1 comes before the threshold; 2. step 3 says greater than or equal to, not only greater than.
- Step 1: sort the probability distribution in descending order.
- Step 2: pick the threshold. It is a hyperparameter, a setting chosen before running the model.
- Step 3: the threshold defines a nucleus, which in simple words is a window.
  - Add the tokens from the top until the sum is greater than or equal to the threshold.
  - So the sum should equal the threshold or go past it.
- One line from the older summary was removed because it caused confusion.
- Steps 4 and 5 in the picture above repeat session 5, where rescaling and sampling were covered. They were not restated in the recap.

### Worked example: when the window grows

- Example from the slide: the first two probabilities are 43% and 37%.
  - Their sum is 80%, equal to the threshold of 80%. The window holds two tokens.
- Question: change them to 40% and 30%. What happens?
  - Their sum is 70%, below the 80% threshold.
  - The next token is added so that the sum crosses the threshold, so the window expands. The third token is included.
- Example numbers with a made-up tail: 40, 30, 18, 8, 4. The running totals are 40, 70, 88. Three tokens are kept.
- That is why the steps are written out: they remove doubt about how the window is chosen.
- Order matters. The tokens must be sorted first. Cumulative adding only makes sense from the largest down.

<Infographic src="/img/bits-llm/s5-deck-39-top-p.svg" alt="Top-p sampling with p = 0.8: powerful 43% plus scalable 37% make 80%, so the nucleus holds two tokens and scalable is picked. Below, a broad distribution keeps seven tokens and a narrow one keeps one." caption="Where to look: 1. the box with 43% + 37% = 80%; 2. the broad and narrow charts at the bottom; 3. the note that the same p keeps more tokens when the distribution is flat." />

## What is left for revision

- Simple question and answer items for the course are in the slides of session 8.
- The multi-head attention numerical problem is the one problem still open. See [Attention numerical examples](/docs/bits/llm-for-gen-ai/session-5/attention-numerical-examples).
  - Its slides are uploaded, and it is taken up in the last session.
- The temperature problem is straightforward: apply the temperature and see how the probability distribution itself changes.
- Both serve as revision material.

## Temperature: the recap

- Reader question: is temperature a decoding algorithm?
  - No. It is a hyperparameter that modifies the probability distribution.
  - It is used together with another decoding algorithm. It changes the distribution, and the decoder then picks from it.
- A standard softmax is applied to the logits to give a probability distribution. With temperature, the logits are divided by T first.

$$
p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}
$$

In words: divide every logit by T, then do the usual softmax. The T appears in the top and in every term of the bottom.

<Infographic src="/img/bits-llm/s5-temp-formula.png" alt="The temperature softmax formula P_i = e^(z_i / T) divided by the sum over j of e^(z_j / T), with labels for logits (raw predictions), temperature, and probabilities (normalised)." caption="Where to look: 1. the arrow at T in the numerator; 2. the same T in every term of the denominator." />

- T = 1: no change. The distribution stays as it is.
  - T = 1 is not greedy. The distribution is not changed, and greedy is a separate decoding rule that picks the top token afterwards.
  - After the distribution, what you pick, how many tokens you sample, and how you sample them are decoding questions.
- T below 1: the distribution becomes sharper.
- T above 1: the distribution is flattened out.
  - Compare T = 0.2 with T = 5 as a relative comparison. Any temperature above 1 tries to flatten the distribution.
- The modified distribution goes to the decoding algorithm. You can choose any decoding algorithm.
- In production, a temperature along with a suitable decoding algorithm is the standard.
  - It depends on the application.
  - Whether to raise k or raise p in top-k and top-p is entirely a hyperparameter choice.

:::note Correction
- A small T makes the logits larger in size, not smaller. For example, 2.0 divided by 0.5 is 4.0.
- Dividing a number by a number below 1 gives a bigger number. The gaps between logits grow, so the favourite takes more of the probability.
- A large T shrinks the gaps, and the distribution flattens.
:::

### How sharp or flat: the three charts

- Compare the three charts side by side: T = 0.2, T = 1 and T = 5.
- T = 1 is the unchanged distribution. The left chart is sharper, and the right chart is flatter.
- All of this is a relative comparison.
- A perfectly flat distribution has every token equal. That does not happen in reality, but the chart for a high T shows it for simplicity.

<Infographic src="/img/bits-llm/s5-temp-distributions.png" alt="Three bar charts for 'Deep learning is very': at T = 0.2 powerful has 95% and the rest 0.0%; at T = 1.0 powerful 43%, good 37%, complex 15%, useful 3%, hard 1%; at T = 5.0 every word has 20%." caption="Where to look: 1. left to right the bars go from one tall bar to equal bars; 2. the middle chart is the unchanged distribution." />

:::note Correction
- The percentages in this chart are for illustration. They do not follow from dividing the logits of the middle chart.
- With logits equal to the logarithm of 43, 37, 15, 3 and 1 percent, T = 0.2 gives about 0.67 for the top word, not 95%. The code below prints the same effect on the eight-word list: 0.906.
- Use the chart for its shape, not for its numbers.
:::

## Is there a valid range for temperature?

- Reader question: is the range from 0 to 1, or can it go above 1?
  - It can go above 1. Below 1 makes the distribution sharper. Above 1 makes it flatter.
  - There is no maximum value. A value above 1 is chosen when the application needs it.
- Reader question: what does a sharper distribution do to generative capability?
  - It becomes restrictive. The model picks the same few tokens.
- T = 1 changes nothing. Above 1, the distribution is flatter, and the output is more creative.
- Do not treat the number as universal. Hyperparameters have tried and tested values.
  - Proprietary models may publish guidelines for the temperature to use.
  - Look for them in the model card or the research paper.
  - A published guide can suggest different values for different tasks, such as generation tasks in a given model version.
  - There is no fixed range. It varies from model to model.

:::warning Not checked here
- No specific recommended value for any named model is quoted, because no model card or paper was opened for this chapter.
- Read the guide of the model you use.
:::

## Toy example: three words, T = 1 and T = 1.5

- The vocabulary has three words: `gold`, `silver` and `magic`.
- The logits are given as the natural logarithm of the probabilities.
- Task: find the probabilities at T = 1 and at T = 1.5.
- T = 1 should return the original probabilities.
  - The slide shows a different working. Any way of computing the softmax is fine.
  - The final probabilities are 0.75, 0.22 and about 0.03.
- With T = 1 the formula is the standard softmax: the exponential of each logit over the sum of all exponentials.
- Now change T to 1.5.
  - First compute all the numerator values, $e^{z/1.5}$.
  - Then find the normalisation constant for the denominator.
  - Then divide.
- The result is 0.64, 0.28 and 0.07.
- So the standard probabilities 0.75, 0.22 and 0.03 become 0.64, 0.28 and 0.07. The model is becoming more creative.
- The distribution is now flatter. Keep increasing T, and it gets flatter still.
- Then apply a decoding algorithm: greedy, random, top-k, anything.
- Best practice: experiment. For your application and the LLM you chose, find the best combination.

:::note Correction
- The third probability on the slide was spoken as 0.27 and could be 0.027 or 0.03. Both reproduce the T = 1.5 result.
- With 0.03 the result is 0.642, 0.283, 0.075. With 0.027 it is 0.645, 0.285, 0.070. Both round to 0.64, 0.28 and 0.07 as spoken.
- This chapter uses 0.03, so the three probabilities add up to 1.
:::

## Flatter means more equal

- Reader question: does flatter mean the probability values become more equal?
  - Yes. The differences between the probabilities shrink. The more flat, the smaller the gaps.
- The third chart above is the flatter one. The left chart is the sharper one.
- It is a relative comparison. A perfect flat is all equal, and that does not happen in reality.
- Reader question: does a flatter distribution not give much meaning?
  - It depends on the application. Whether flat or sharp is better is decided by what the application needs, as the next section shows.
  - In the example just computed, 0.75, 0.22, 0.03 became 0.64, 0.28, 0.07. The top fell by 0.11 and the last rose by 0.04.

## Which applications want sharp, which want flat

- The application decides.
  - Storytelling and story writing need creativity, so make the distribution flatter.
  - How much flatter is controlled with the T value.
  - All creative applications need a little flatter distribution rather than a sharper one.
- Reader question: can you give a real example where a flatter distribution is used? It follows below, after the decoding point of view.

### Why a sharp distribution makes top-p useless

- Take a sharp distribution at T = 0.2, with the top token at about 95% in the chart, and top-p with p = 0.8.
  - How many tokens are picked? Only one.
  - Raise p from 0.8 to 0.9. Still only one.
- Normally a larger nucleus range means more creative. Here it does not, because T is very restrictive and p stops working.
- Remember the combination: T and p, T and k, or T and random sampling. They act together.
- Reader question: does top-k with k = 5 have any effect on a sharp distribution?
  - Almost none. With one token at about 99%, the other four kept tokens share the last 1%.
  - So k = 5 behaves like greedy here.
- The chart numbers were noted as incorrect. A figure of 95% was used for the explanation instead.

## Applications that need restrictive output

- Example: sentiment classification, for example reviews or tweets.
  - A small language model is embedded in an application. The user gives a tweet or a review, and the model must say positive, negative or neutral.
  - Nothing else should come out.
  - So the output must be very restrictive. Creativity is not wanted.
- Two controls work together: prompt design and decoding parameters. Prompt design is covered later in the course.
- Reader question: what other reasons are there for wanting restrictive output?
  - When responses are grounded in an internal database, as in a retrieval-augmented generation (RAG) application.
  - RAG is another application that needs restrictive output.
- For a question answering application, choose the trade-off. The answer may be one word, one sentence, or a subjective answer.
  - The application decides how restrictive to be.

## Applications that need creative output

- Storytelling is only one example.
- Marketing: generating a catchy advertisement or a logo idea.
- Creating videos and photos. Those use vision-language models, but the decoding fundamentals do not change.
- Game development: dialogue management for characters.
- Summarisation also belongs here.

### Summarisation and temperature

- Reader question: can summarisation be controlled with temperature?
  - Yes. Every application can be controlled with temperature.
  - For summarisation, you do not want an overly restrictive output, otherwise the summary can be wrong.
- Reader question: if the summary must be extractive, based purely on the source text, is it restricted?
  - Extractive summarisation was the older approach in classical statistical NLP.
    - You define certain keywords and summarise based on them.
  - Statistical techniques usually cannot give abstractive summaries.
  - An LLM gives abstractive summarisation, and most summarisation today is abstractive.
  - To restrict to certain keywords, define those keywords in the prompt itself.

## Look ahead: what the next two sessions cover

- The next two sessions cover LLM optimisation.
- Inference is broken into two phases, called the two-phase inference process.
- Then KV caching and the inference bottleneck.
- Some GPU architecture fundamentals come with the bottleneck.
- Then speculative decoding. The webinar of the previous week covered it in practice.
- One assignment includes speculative decoding.
- Finally PagedAttention.
- Next: [Prefill, decode and the KV cache](/docs/bits/llm-for-gen-ai/session-6/kv-cache).

## Code you can run

The first block recomputes the toy example. It shows that for logits equal to `ln p` the temperature softmax is the power $p^{1/T}$, normalised.

```python
import numpy as np

words = ["gold", "silver", "magic"]
probs = np.array([0.75, 0.22, 0.03])
logits = np.log(probs)


def softmax(z, t=1.0):
    scaled = np.asarray(z, dtype=float) / t
    e = np.exp(scaled - scaled.max())
    return e / e.sum()


print("logits = ln(p):", logits.round(4))
for t in (1.0, 1.5, 3.0):
    numerators = np.exp(logits / t)
    p = numerators / numerators.sum()
    print("T =", t, "numerators", numerators.round(4), "sum", round(float(numerators.sum()), 4), "probabilities", p.round(3))

print("check: p ** (1/T) normalised at T = 1.5:", (probs ** (1 / 1.5) / (probs ** (1 / 1.5)).sum()).round(3))

alt = np.array([0.75, 0.22, 0.027])
print("with 0.027 instead of 0.03 at T=1.5:", softmax(np.log(alt), 1.5).round(3))

for t in (1.0, 1.5):
    p = softmax(logits, t)
    print("T =", t, "gold/silver ratio", round(float(p[0] / p[1]), 3), "gold/magic ratio", round(float(p[0] / p[2]), 3))
```

Expected output:

```text
logits = ln(p): [-0.2877 -1.5141 -3.5066]
T = 1.0 numerators [0.75 0.22 0.03] sum 1.0 probabilities [0.75 0.22 0.03]
T = 1.5 numerators [0.8255 0.3644 0.0965] sum 1.2865 probabilities [0.642 0.283 0.075]
T = 3.0 numerators [0.9086 0.6037 0.3107] sum 1.823 probabilities [0.498 0.331 0.17 ]
check: p ** (1/T) normalised at T = 1.5: [0.642 0.283 0.075]
with 0.027 instead of 0.03 at T=1.5: [0.645 0.285 0.07 ]
T = 1.0 gold/silver ratio 3.409 gold/magic ratio 25.0
T = 1.5 gold/silver ratio 2.265 gold/magic ratio 8.55
```

**Reading the output**

- At T = 1 the numerators are the original probabilities and they already sum to 1.
- At T = 1.5 the numerators are 0.8255, 0.3644 and 0.0965. The sum is 1.2865, the same as the hand arithmetic.
- The final shares 0.642, 0.283 and 0.075 match the spoken 0.64, 0.28 and 0.07.
- The gold-to-magic ratio falls from 25.0 to 8.55. That is the flattening in one number.
- At T = 3 the list is 0.498, 0.331 and 0.170. A wrong result would show a share above 0.75 for `gold` at a T above 1.

**Line by line**

- `scaled - scaled.max()` keeps the exponent from overflowing. It does not change the result.
- `probs ** (1 / 1.5)` is the shortcut: for logits equal to `ln p`, dividing by T and exponentiating is the same as raising p to the power 1/T.

The second block builds the top-p window from integer percentages, then shows how T = 0.2 makes the window shrink to one token whatever p is.

```python
import numpy as np


def softmax(z, t=1.0):
    scaled = np.asarray(z, dtype=float) / t
    e = np.exp(scaled - scaled.max())
    return e / e.sum()


def top_p_size(percent, threshold):
    order = sorted(percent, reverse=True)
    total = 0
    for count, value in enumerate(order, start=1):
        total += value
        if total >= threshold:
            return count, total
    return len(order), total


def top_p_window(p, threshold):
    order = np.argsort(-p)
    cumulative = np.cumsum(p[order])
    count = int(np.searchsorted(cumulative, threshold - 1e-12) + 1)
    return order[:count], cumulative[count - 1]


for label, percent in (("43 and 37", [43, 37, 15, 3, 2]), ("40 and 30", [40, 30, 18, 8, 4])):
    count, total = top_p_size(percent, 80)
    print(label, "-> threshold 80 keeps", count, "tokens, running total", total)

words = ["gold", "a", "treasure", "an", "nothing", "magic", "his", "a dragon"]
probs = np.array([0.40, 0.25, 0.15, 0.10, 0.05, 0.03, 0.015, 0.005])
logits = np.log(probs)

for t in (0.2, 1.0, 5.0):
    p = softmax(logits, t)
    print("T =", t, "top share", round(float(p.max()), 3), "smallest share", round(float(p.min()), 4))
    for threshold in (0.8, 0.9):
        idx, total = top_p_window(p, threshold)
        print("   top-p", threshold, "keeps", len(idx), [words[i] for i in idx], "mass", round(float(total), 3))

p = softmax(logits, 0.2)
print("share of gold at T = 0.2 is", round(float(p[0]), 4), "so p = 0.9 and p = 0.8 both stop at one token")
```

Expected output:

```text
43 and 37 -> threshold 80 keeps 2 tokens, running total 80
40 and 30 -> threshold 80 keeps 3 tokens, running total 88
T = 0.2 top share 0.906 smallest share 0.0
   top-p 0.8 keeps 1 ['gold'] mass 0.906
   top-p 0.9 keeps 1 ['gold'] mass 0.906
T = 1.0 top share 0.4 smallest share 0.005
   top-p 0.8 keeps 3 ['gold', 'a', 'treasure'] mass 0.8
   top-p 0.9 keeps 4 ['gold', 'a', 'treasure', 'an'] mass 0.9
T = 5.0 top share 0.176 smallest share 0.0733
   top-p 0.8 keeps 6 ['gold', 'a', 'treasure', 'an', 'nothing', 'magic'] mass 0.835
   top-p 0.9 keeps 7 ['gold', 'a', 'treasure', 'an', 'nothing', 'magic', 'his'] mass 0.927
share of gold at T = 0.2 is 0.906 so p = 0.9 and p = 0.8 both stop at one token
```

**Reading the output**

- The first two lines are the window growing: 43 + 37 reaches 80 with two tokens, and 40 + 30 reaches only 70, so a third token is added and the total is 88.
- At T = 0.2 the top share is 0.906. Both p = 0.8 and p = 0.9 stop at one token, because 0.906 is already past both thresholds. This is the "sharp T makes p useless" point.
- At T = 1.0 the same p values keep three and four tokens.
- At T = 5.0 the list is flat (top share 0.176), and p = 0.8 needs six tokens.
- A wrong order of operations would show up as the same window size at every T. Here it changes from 1 to 3 to 6.

**Line by line**

- `top_p_size` works in whole percentages, so `total >= threshold` has no floating-point surprises.
- `top_p_window` uses `threshold - 1e-12` so that a running total landing exactly on p still counts.
- `np.searchsorted(cumulative, ...)` finds the first running total that reaches p. The `+ 1` turns an index into a count.

The third block adds a sentiment example written for this site. It shows how often a sampled answer differs from greedy as T grows.

```python
import numpy as np

labels = ["positive", "negative", "neutral"]
logits = np.array([2.0, 1.0, 0.5])


def softmax(z, t=1.0):
    scaled = np.asarray(z, dtype=float) / t
    e = np.exp(scaled - scaled.max())
    return e / e.sum()


rng = np.random.default_rng(5)
runs = 2000
for t in (0.2, 1.0, 1.5, 3.0):
    p = softmax(logits, t)
    draws = rng.choice(3, size=runs, p=p)
    share = np.bincount(draws, minlength=3) / runs
    observed = {name: round(float(v), 3) for name, v in zip(labels, share)}
    print("T =", t, "probabilities", p.round(3), "observed", observed)
    print("   chance that one answer differs from greedy:", round(float(1 - p[0]), 3))
```

Expected output:

```text
T = 0.2 probabilities [0.993 0.007 0.001] observed {'positive': 0.991, 'negative': 0.009, 'neutral': 0.0}
   chance that one answer differs from greedy: 0.007
T = 1.0 probabilities [0.629 0.231 0.14 ] observed {'positive': 0.633, 'negative': 0.225, 'neutral': 0.142}
   chance that one answer differs from greedy: 0.371
T = 1.5 probabilities [0.532 0.273 0.196] observed {'positive': 0.539, 'negative': 0.268, 'neutral': 0.193}
   chance that one answer differs from greedy: 0.468
T = 3.0 probabilities [0.43  0.308 0.261] observed {'positive': 0.418, 'negative': 0.307, 'neutral': 0.274}
   chance that one answer differs from greedy: 0.57
```

**Reading the output**

- The three logits 2.0, 1.0 and 0.5 are made up for one review. They are not from a real model.
- At T = 0.2 a sampled answer is `positive` in 0.991 of 2000 runs. That is nearly greedy, which is what a label task wants.
- At T = 1.0 the answer differs from greedy 0.371 of the time. That is far too noisy for a classifier.
- At T = 3.0 the model says `positive` only 0.418 of the time, and a wrong label is more likely than not (0.57).
- The observed shares sit within 0.012 of the computed probabilities, which is the sampling noise of 2000 draws.

**Line by line**

- `rng.choice(3, size=runs, p=p)` draws in proportion to the probabilities.
- `np.bincount(draws, minlength=3) / runs` turns the draws into shares.

:::warning What this does not show
- The sentiment logits are invented for the demonstration. A real classifier has different gaps.
- Prompt design also controls the output, and was not tested here.
:::

## Lab

- The lab reuses the session 5 lab, which shows the eight-word list with a temperature slider and a window.
- It helps here because it shows T and p acting together, which is the point of this chapter.

<BitsDecodingLab />

**What each control does**

- **Method**: greedy, random, top-k or top-p.
- **k** and **p**: the cut for top-k and top-p.
- **Temperature**: the divisor of the logits, from 0.2 to 2.0 in steps of 0.1.
- **Sample** and **Draw 1000**: one seeded draw, or a thousand draws with counted frequencies.
- **Reset**: clears the draws.

**Try it yourself**

1. Pick top-p and set p to 0.80, T to 1.0. The window is `gold`, `a`, `treasure` (mass 0.80). Now move T to 0.2. The window collapses to `gold` alone, with mass 0.906.
2. Keep T at 0.2 and raise p to 0.90. The window is still `gold` alone, because 0.906 is past 0.90. Raise p to 0.95: now two words stay (mass 0.992). Sharp T makes p nearly useless.
3. Set T to 2.0 and p to 0.80. Five words stay (mass 0.849), against three at T = 1.0. A flatter list needs more words to reach the same p.

## Common mistakes

1. **Calling temperature a decoding method.**
   - It feels right because it sits in the same settings menu as top-p.
   - Instead: temperature changes the distribution, and the decoding method runs on the result.
2. **Thinking T = 1 means greedy.**
   - It feels right because "no change" sounds like "take the top".
   - Instead: T = 1 leaves the list as it is. Greedy is a separate rule that picks the top token.
3. **Raising p on a sharp distribution and expecting more variety.**
   - It feels right because a bigger nucleus usually means more creativity.
   - Instead: if T made one token hold more than p, the window stays at one token. Raise T first.
4. **Reading "sum exceeds the threshold" as "strictly greater than".**
   - It feels right because "exceeds" sounds like "more than".
   - Instead: the window needs a sum greater than or equal to p, so landing exactly on p is enough.
5. **Using one T for every task.**
   - It feels right because a default exists.
   - Instead: use a low T for labels and grounded answers, and a higher T for stories and slogans.

## Practice questions

:::note Added for this site
These questions are written for this site. They are not from the class.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Is temperature a decoding algorithm? Say why or why not.</summary>

- No. It divides the logits before softmax, so it changes the probability distribution.
- A decoding rule such as greedy, top-k or top-p then picks from the changed distribution.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What does T = 1 do, and is it the same as greedy?</summary>

- T = 1 does nothing: dividing by 1 leaves the logits alone.
- It is not greedy. Greedy is a rule that picks the top token. T = 1 only leaves the distribution unchanged.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> Top-p with p = 0.80 on probabilities 40, 30, 18, 8, 4. How many tokens are in the window?</summary>

- The running totals are 40, 70, 88.
- 70 is below 80, so the third token is added, and 88 is at least 80.
- Three tokens are kept.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Probabilities 0.5, 0.3 and 0.2. Compute them at T = 2.</summary>

- For logits equal to the log of the probabilities, each value becomes $p^{1/2}$: 0.7071, 0.5477 and 0.4472.
- The sum is 1.7020.
- The results are 0.415, 0.322 and 0.263. The list is flatter than 0.5, 0.3, 0.2.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why does raising p from 0.8 to 0.9 change nothing at T = 0.2 on the eight-word list?</summary>

- At T = 0.2 the top word holds 0.906 of the probability.
- That is already at least 0.9, so the window stops at one token for both p values.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> In the three-word example, the favourite fell from 0.75 to 0.642 when T went from 1 to 1.5. What rose, and why must something rise?</summary>

- `silver` rose from 0.22 to 0.283, and `magic` from 0.03 to 0.075.
- The three probabilities must still add up to 1, so what the favourite loses goes to the others.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Choose T and top-p settings for a review classifier and for an advertisement slogan writer, and justify each.</summary>

- Classifier: a low T, such as 0.2, with a small p or greedy. The output must be one of three labels, so variety is a cost.
- Slogan writer: T above 1 with a larger p. Variety is the point, and a flat list with a wide window offers it.
- In both, prompt design works with the decoding settings. The settings alone do not guarantee the format.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Why is zero a poor value for T, while any value above 1 is allowed?</summary>

- T = 0 divides by zero, which is undefined.
- Libraries usually treat T = 0 as greedy or reject it.
- A value above 1 only flattens the list, so there is no upper limit. Very large T approaches equal probabilities.

</details>

## Go deeper

- Holtzman, Buys, Du, Forbes and Choi, "The Curious Case of Neural Text Degeneration", arXiv:1904.09751 (v2, 14 February 2020), which defines the nucleus as the smallest set whose probabilities sum to at least p. Opened on 28 Nov 2026 for session 5, not reopened for this chapter.
- Model cards or papers for the model you use: they give the recommended temperature and top-p values. None were opened for this chapter.

## Check yourself

- I can list the five steps of top-p sampling in the right order.
- I can say when the top-p window grows from two tokens to three.
- I can compute softmax with a temperature for three logits by hand.
- I can say which way T below 1 and T above 1 move the distribution.
- I can explain why a very low T makes top-p and top-k nearly useless.
- I can choose a sharp or flat setting for a classifier, a RAG answer, a story and a summary.

## Where to go next

- Next: [Prefill, decode and the KV cache](/docs/bits/llm-for-gen-ai/session-6/kv-cache), where the sequential decoding loop is made faster.
- Related: [Temperature and worked examples](/docs/bits/llm-for-gen-ai/session-5/temperature), where temperature is first covered, with the order of operations against top-p.
