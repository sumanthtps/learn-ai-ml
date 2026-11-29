---
id: bits-llm-s5-decoding
title: "Decoding: greedy, random, top-k and top-p"
sidebar_label: "4 · Decoding"
sidebar_position: 4
slug: /bits/llm-for-gen-ai/session-5/decoding
description: "How a language model turns a list of next-token probabilities into one chosen token: greedy, pure random, top-k and top-p (nucleus) sampling, with worked numbers, the correct top-p definition and a lab."
tags: [bits, llm]
---

import BitsDecodingLab from '@site/src/components/viz/BitsDecodingLab';
import Infographic from '@site/src/components/Infographic';

:::note Source and status
- This chapter follows class meeting 5 (28 Nov 2026) and the lecture slides on decoding.
- Everything the class covered is here, in class order: greedy, pure random, top-k, top-p, the flatter and sharper distributions, and the top-p wording discussion.
- Beam search was skipped in class and is only named here.
- The practice questions, the code and the two Correction notes are written for this site.
- All code was run with numpy 2.5.5.
- The lab `BitsDecodingLab` is built by another author in parallel and was not opened in a browser for this chapter.
:::

**In one line.** A language model gives you a list of probabilities for the next token; a decoding method is the rule that turns that list into one chosen token, and the rule decides how safe or how creative the text is.

:::tip Before you start

- How the model produces one probability per vocabulary token at each step ([Autoregressive generation and prompt templates](/docs/bits/llm-for-gen-ai/session-5/autoregressive-generation)).
- What softmax does to raw scores, so that they become probabilities that sum to 1 ([The language-modelling head](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length)).
- Cumulative sums: running totals of a list.

Reading time: about 30 minutes. After this chapter you can:

- explain why a model that predicts probabilities still needs a separate rule to pick a token;
- compute by hand the window that greedy, top-k and top-p keep, and the renormalised probabilities inside it;
- state the correct definition of top-p and say what changes if it is read wrongly.

:::

## In 30 seconds

- Think of a word-guessing game where a friend gives you a ranked list of likely next words with a percentage each.
- You can always say the top word. That is safe and a little boring.
- You can pick any word from the whole list. Now you sometimes say something strange.
- Top-k and top-p are the middle road: cut the list down to the sensible words, then pick among them.
- A single analogy: it is like choosing a restaurant from a ranked list. The top one is safe, the whole list includes places you would never enter, and a shortlist gives variety without disaster.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Decoding | The task of choosing a token to generate, based on the model's probabilities | Pick `gold` from the list |
| Greedy | Always take the highest-probability token | `gold` at 0.40 |
| Sampling | Pick a token at random from some set of tokens | Roll a die with unequal faces |
| Top-k | Keep the k highest-probability tokens, then sample among them | k = 3 keeps `gold`, `a`, `treasure` |
| Top-p (nucleus) | Keep the smallest set of top tokens whose probabilities add up to at least p | p = 0.80 keeps the same three |
| Window | The set of tokens still allowed after the cut | Three tokens out of eight |
| Renormalise | Divide the kept probabilities by their sum so they add up to 1 again | 0.40 / 0.80 = 0.50 |
| Hyperparameter | A setting chosen at inference time, not learned | k, p and temperature |

## Big picture

```mermaid
flowchart LR
  A["Prompt and prior tokens"] --> B["LLM"]
  B --> C["Probability for every token"]
  C --> D{"Decoding rule"}
  D -->|"greedy"| E["Highest one"]
  D -->|"random"| F["Any token"]
  D -->|"top-k"| G["Sample from k best"]
  D -->|"top-p"| H["Sample from the nucleus"]
  E --> I["Next token"]
  F --> I
  G --> I
  H --> I
```

## The idea in plain words

- The model predicts. The decoding rule generates. These are two different jobs.
- The model's output is a full probability distribution over the vocabulary.
- The decoding rule is the part you choose when you run the model.
- Quality and diversity pull in opposite directions:
  - favour high-probability words: more accurate, coherent and factual, but boring and repetitive;
  - favour middle-probability words: more creative and diverse, but less factual and sometimes incoherent.

## Worked example, step by step

The prompt is "The hero opened the chest and found". The model gives eight next-word probabilities.

| Rank | Word | Probability | Running total |
| --- | --- | --- | --- |
| 1 | gold | 0.40 | 0.40 |
| 2 | a | 0.25 | 0.65 |
| 3 | treasure | 0.15 | 0.80 |
| 4 | an | 0.10 | 0.90 |
| 5 | nothing | 0.05 | 0.95 |
| 6 | magic | 0.03 | 0.98 |
| 7 | his | 0.015 | 0.995 |
| 8 | a dragon | 0.005 | 1.00 |

1. Greedy: take rank 1. The answer is `gold`, every time.
2. Top-k with k = 3: keep `gold`, `a`, `treasure`. Their sum is 0.40 + 0.25 + 0.15 = 0.80.
3. Renormalise: divide each by 0.80. That gives 0.50, 0.3125 and 0.1875, which sum to 1.
4. Top-p with p = 0.80: add from the top until the running total reaches 0.80. After three words it is exactly 0.80, so the window is the same three words.
5. Sample one word from the renormalised window. `magic` can never appear.

In words: cut the list, rescale what is left so it is a proper distribution again, then draw.

## Why decoding exists: predicting is not generating

- Next-token prediction is the training objective. The model is a transformer-based LLM, and language modelling means predicting the next token.
- Reader question: does language modelling always pick the highest-probability token? In the plain version of the idea, yes: always pick the highest probability as the next token. That is called **greedy selection**.
- Why restrict the model to the single highest probability?
  - There are many possible words, and many of them are similar words.
  - Why not the next highest probability, or the third highest?
  - The language-modelling head does not have that capability by itself. It only outputs the distribution.
- A generative model should be able to write a creative story. So what is appended after the language-modelling head is a **decoding algorithm**.
- The idea: rather than always choosing the highest-probability token, pick the next highest, or pick randomly among the tokens.
- Definition: decoding is the task of choosing a token to generate, based on the model's probabilities.
- The aim is to convert the predictive capability of the LLM into a generative capability. Generative means more creative, so the LLM must be allowed to be more creative.

## The decoding methods on offer

- Greedy: always pick the highest probability.
- Top-p or top-k sampling. Decoding is sometimes called **sampling**, because what the method does is sample.
- A third hyperparameter, called temperature. It gets its own chapter ([Temperature and worked examples](/docs/bits/llm-for-gen-ai/session-5/temperature)).
- Beam search was another algorithm.
  - It was introduced for machine translation.
  - Current chatbot-style LLMs do not need it, so it is skipped here.
  - It is coming back for agentic applications. For now there is no need to understand or remember it.
- Three pillars of modern LLM generation:
  - greedy search, the baseline for all decoding;
  - top-p and top-k sampling, the industry standard for open-ended generation and chatbots;
  - temperature, the universal dial used in production APIs to control creativity.

```mermaid
flowchart TD
  P["Prompt and prior tokens"] --> M["LLM"]
  M --> D["Entire probability distribution"]
  D --> A["Decoding algorithm of your choice"]
  A --> N["Next token, for example powerful"]
```

<Infographic src="/img/bits-llm/s5-deck-34-decoding-overview.svg" alt="Decoding overview: the task of choosing a token from the model probabilities, the quality and diversity trade-off, the three pillars greedy, top-p and top-k, temperature, and a note on beam search, next to the flow of Deep Learning is very through the LLM and a decoding algorithm to powerful." caption="Where to look: 1. the flow on the right, prompt to LLM to decoder to token; 2. the three pillars on the left; 3. the note on beam search below." />

## Greedy decoding and its limit

- The model produces the entire probability distribution. It passes through the decoding algorithm, and the chosen algorithm decides the next token.
- Example: after "Deep learning is very", the token `powerful` has the highest probability. Greedy decoding picks `powerful`.
- Greedy always picks the highest-probability token. The choice of the next token is deterministic given the model's raw predictions.
- Drawback 1: generated text is not necessarily globally optimal.
  - Each choice comes from a local interaction of attention. The highest probability at this step comes from that local view.
  - Seen against the global context, it may not be the best sentence.
- Drawback 2: the response may lack creativity. The model never explores less probable but potentially valuable options.

<Infographic src="/img/bits-llm/s5-dec-greedy.png" alt="Flow for greedy search: the prompt 'Deep Learning is very' goes into the LLM, which gives a next-token distribution of powerful 43%, scalable 37%, complex 15%, limited 3% and weak 1%; greedy search decoding picks the highest probability token, powerful." caption="Where to look: left to right, prompt, LLM, probability bars, decoder, chosen token; the tallest bar is the one picked. Figure credited on the original slide to a Medium article on decoding algorithms." />

## Pure random sampling and its tail problem

- Say this is the probability distribution. Rather than picking the highest, pick any token at random.
- Example: "Deep learning is very limited" gets picked at this inference step.
- Reader question: what is the drawback of pure random sampling? The sentence might not make sense.
- Reason: there are many tokens in the tail of the distribution that do not make sense.
  - Many odd, low-probability tokens sit in the tail.
  - Together they make up a large enough share of the distribution that they get chosen, and weird sentences result.

<Infographic src="/img/bits-llm/s5-deck-36-random-sampling.svg" alt="Random sampling: the LLM gives powerful 43%, scalable 37%, complex 15%, limited 3%, weak 1%, and random sampling picks limited. The problem is the many odd low-probability tokens in the tail." caption="Where to look: 1. the tail bars, limited and weak, which can still be picked; 2. the picked word limited on the right; 3. the problem text below." />

:::note Correction
- Pure random sampling is often described as "pick any token, with equal chance".
- Real sampling from a model draws **in proportion to the probabilities**: `gold` at 0.40 is drawn four times as often as `nothing` at 0.05.
- Both variants exist, and the code below runs both.
- The equal-chance version is the worse one: it gives `a dragon` the same chance as `gold`.
- The proportional version is still affected by the tail, because five tail words hold 0.20 of the mass between them.
- This is why a cut is needed.
:::

## Top-k sampling

- Pure random sampling over 50,000 vocabulary entries means working with 50,000 different probabilities. Instead, limit the window.
- Top-k with k = 3: create a window of the three highest probabilities, then choose randomly from it.
- After "Deep learning is very", `powerful`, `scalable` or `complex` may get picked.
  - All three are in the domain knowledge: "deep learning is very powerful", "very scalable", "very complex".
  - The three are the most probable sentences, and all three are valid.
- The window of the probability distribution is restricted, and random sampling happens inside it. That is top-k.
- k is a hyperparameter that you set during the inference step.
- Renormalise the scores of the k words so that they form a legitimate probability distribution.
- If k = 1, it becomes greedy. If k is very large, it becomes random.
- k is a knob for controlling creativity:
  - a small k limits the diversity;
  - a larger k such as 5 or 10 increases the diversity, which means more creativity;
  - noise also gets added when k grows, so a large k can bring the noise back.
- Hence it is called a hyperparameter. There is no fixed value of k.
- Good for unconditioned tasks: creative writing and chatbots.

<Infographic src="/img/bits-llm/s5-deck-37-top-k.svg" alt="Top-k sampling with k = 3: the box around powerful, scalable and complex marks the allowed tokens, and the sampler picks complex. Notes: a small k limits diversity, a large k brings noise back, k = 1 is greedy." caption="Where to look: 1. the blue box that holds the top three bars; 2. the picked token complex on the right; 3. the notes below about small and large k." />

## Top-p (nucleus) sampling

- A slight variation of top-k is top-p sampling. It is also known as **nucleus sampling**.
- It also defines a window and then samples randomly inside it. The difference is how the window is defined.
- Procedure:
  1. The model calculates probabilities for all possible next tokens.
  2. Sort the tokens by probability in descending order.
  3. Build the nucleus from the top of the list, up to a cumulative probability threshold p.
  4. Rescale the nucleus probabilities so that they sum to 1. Tokens outside the nucleus are discarded, which means they get probability 0.
  5. Sample the final token at random from this smaller distribution.
- p is a hyperparameter. Example: p = 0.8.
- Example from the distribution after "Deep learning is very": the top probabilities 43% and 37% add up to 80%, so those tokens form the window.
- Question: if p is 50%, what does the window become?
  - A first answer is: only one token (`powerful`) is in the window.
  - The answer depends on the exact wording of the rule. If `powerful` holds 0.43, one token is below 0.5, so the standard rule needs a second token. The next section settles it.
- By this cumulative calculation, the window follows the threshold that you set.
- If p = 1, all tokens are considered. That is random sampling, with a hundred percent of the mass.
- If p is lower, the method moves towards greedy. It is not called greedy, but it is more focused and less diverse, because only a few tokens get selected.
- If p is higher, it is more creative and more diverse, but less coherent.
- This is an important knob and depends on the application:
  - a very specific answer is needed: set a lower p;
  - a creative application: set a higher p.
- That is where application knowledge is useful.
- Top-p is more popular than top-k. It is the most popular, balanced method for modern chatbots and creative generation.

### A flatter and a sharper distribution under the same p

- Take two distributions, both with p = 0.8.
- Reader question: what differs between them? On one side the model is unsure and gives many tokens modest probabilities.
  - An unsure model gives a broader, flatter distribution.
  - So p automatically widens its window.
- On the other side one token has the highest probability, about 0.8. The model is very sure of the next token (for example the word `hot`).
  - p is still 0.8, but now it selects only the top token.
- So p captures that intuition. It is smart enough to be creative when needed and decisive when warranted.
- The value of p is not changed per token. For one token the model is sure, for another it is not, and p takes care of both. In the unsure case the window is large and random sampling happens inside it.
- When the model does not know the best word (probabilities spread thin at about 5 to 8 percent each), top-p casts a wide net. When the model is very sure (one token at 80 percent), top-p behaves effectively like greedy search.

<Infographic src="/img/bits-llm/s5-dec-top-p.png" alt="Two bar charts with the top-p boundary at p = 0.8. Left, broad distribution where the model is unsure: thought 0.08, knew 0.07, had 0.07, saw 0.06, did 0.06, said 0.05, wanted 0.05 are inside the boundary. Right, narrow distribution where the model is confident: only hot at 0.80 is inside." caption="Where to look: the boxed bars are the nucleus; left box holds seven tokens, right box holds one. Figure credited on the original slide to a Medium article on decoding algorithms." />

<Infographic src="/img/bits-llm/s5-deck-39-top-p.svg" alt="Top-p sampling with p = 0.8: powerful 43% plus scalable 37% make 80%, so the nucleus holds two tokens and scalable is picked. Below, a broad distribution keeps seven tokens and a narrow one keeps one." caption="Where to look: 1. the box with '43%+37%=80%'; 2. the broad and narrow charts at the bottom; 3. the note that the same p keeps more tokens when the distribution is flat." />

## The top-p wording: what "cumulative probability" must mean

- Three phrasings turn up for the same rule. They are not equivalent.

:::note Correction
- The standard definition (Holtzman et al., "The Curious Case of Neural Text Degeneration", ICLR 2020, section 3.1) is this.
- Sort the tokens by probability, largest first.
- The top-p set is the **smallest** set of top tokens whose probabilities **sum to at least p**.
- Then renormalise inside that set and sample.

$$
V^{(p)} = \text{smallest set such that } \sum_{x \in V^{(p)}} P(x \mid x_{1:i-1}) \ge p
$$

In words: keep adding tokens, biggest first, and stop at the first moment the total reaches p. The token that takes the total across p stays in the set.

- Two other readings are wrong and give different windows.
- "Keep while the sum stays below p" drops the token that takes the sum to p.
- "Do not let the sum exceed p" drops any token that overshoots p.
- The code below shows the difference.
- The wording "the cumulative probability exceeds the threshold", used about the stopping point, describes the standard rule when it is read as "stop once the sum has reached or passed p".
:::

- Why sorting matters: without a descending sort, many different combinations of tokens add up to less than p, so the set would not be defined. Cumulative means starting from the largest and adding downwards.
- The cumulative probability in the statistical sense is a running total. A cumulative table sorted ascending (0.1, 0.3, ...) is a different thing from the cumulative sum in the nucleus, which is sorted descending.
- Reader question: once the tokens within the threshold are chosen, how is the next token picked? Randomly, from the window.
- Reader question: is random sampling weighted by the probabilities? Real sampling is: see the Correction note above and the code below.

## Code you can run

The first block compares greedy, equal-chance random, proportional random and top-k on the eight-word distribution. Run it to see the tail problem in numbers.

```python
import numpy as np

words = ["gold", "a", "treasure", "an", "nothing", "magic", "his", "a dragon"]
probs = np.array([0.40, 0.25, 0.15, 0.10, 0.05, 0.03, 0.015, 0.005])
order = np.argsort(-probs)

print("greedy picks:", words[int(np.argmax(probs))])

rng = np.random.default_rng(7)
n = 10000
uniform = rng.integers(0, len(words), size=n)
weighted = rng.choice(len(words), size=n, p=probs)
print("uniform  over 8 words:", (np.bincount(uniform, minlength=8) / n).round(3))
print("weighted over 8 words:", (np.bincount(weighted, minlength=8) / n).round(3))

tail = probs[3:].sum()
print("mass of the 5 tail words:", round(float(tail), 3))
print("chance of a tail word within 10 weighted draws:", round(float(1 - (1 - tail) ** 10), 3))

def top_k_window(k):
    idx = order[:k]
    return idx, probs[idx] / probs[idx].sum()

for k in (1, 3, 8):
    idx, renorm = top_k_window(k)
    print("k =", k, [words[i] for i in idx], renorm.round(4))

idx, renorm = top_k_window(3)
inside_uniform = rng.choice(idx, size=n)
inside_weighted = rng.choice(idx, size=n, p=renorm)
print("inside the k=3 window, uniform :", (np.bincount(inside_uniform, minlength=8)[idx] / n).round(3))
print("inside the k=3 window, weighted:", (np.bincount(inside_weighted, minlength=8)[idx] / n).round(3))
```

Expected output:

```text
greedy picks: gold
uniform  over 8 words: [0.121 0.126 0.132 0.128 0.117 0.124 0.126 0.126]
weighted over 8 words: [0.397 0.242 0.156 0.098 0.056 0.032 0.013 0.005]
mass of the 5 tail words: 0.2
chance of a tail word within 10 weighted draws: 0.893
k = 1 ['gold'] [1.]
k = 3 ['gold', 'a', 'treasure'] [0.5    0.3125 0.1875]
k = 8 ['gold', 'a', 'treasure', 'an', 'nothing', 'magic', 'his', 'a dragon'] [0.4   0.25  0.15  0.1   0.05  0.03  0.015 0.005]
inside the k=3 window, uniform : [0.336 0.33  0.335]
inside the k=3 window, weighted: [0.498 0.308 0.194]
```

**Reading the output**

- Equal-chance random gives each of the eight words about 0.125, so `a dragon` appears as often as `gold`.
- Proportional random follows the table: `gold` near 0.40, `a dragon` near 0.005.
- The five tail words hold 0.20 of the mass. Ten proportional draws contain at least one of them with probability 0.893, which is why pure sampling produces odd words so often.
- k = 1 gives a window of one word with probability 1, which is greedy. k = 8 keeps everything with the original probabilities, which is pure random sampling.
- Inside the k = 3 window, the weighted draw gives 0.498, 0.308 and 0.194, close to the hand values 0.50, 0.3125 and 0.1875. The equal-chance draw gives about one third each.

**Line by line**

- `rng.choice(len(words), size=n, p=probs)` draws proportionally. Without `p=` it would draw with equal chance.
- `1 - (1 - tail) ** 10` is the chance of at least one tail word in ten independent draws.
- `probs[idx] / probs[idx].sum()` is the renormalisation step: divide by the kept mass (0.80 for k = 3).

The second block puts three readings of the top-p rule side by side on the same numbers, in whole thousandths so that no rounding error creeps in.

```python
def window(percents, p, rule):
    order = sorted(range(len(percents)), key=lambda i: -percents[i])
    kept, total = [], 0
    for i in order:
        if rule == "at_least":
            kept.append(i)
            total += percents[i]
            if total >= p:
                break
        else:
            limit_ok = total + percents[i] < p if rule == "stay_below" else total + percents[i] <= p
            if not limit_ok:
                break
            kept.append(i)
            total += percents[i]
    return kept, total

deck = {
    "example 2 (8 words)": ([400, 250, 150, 100, 50, 30, 15, 5], ["gold", "a", "treasure", "an", "nothing", "magic", "his", "a dragon"]),
    "example 1 (5 words)": ([400, 250, 170, 130, 50], ["for", "to", "with", "and", "by"]),
}
for title, (units, names) in deck.items():
    for p in (800, 700):
        for rule in ("at_least", "not_exceed", "stay_below"):
            kept, total = window(units, p, rule)
            print(title, "p =", p / 1000, rule.ljust(10), [names[i] for i in kept], total / 1000)

flat = [100, 90, 90, 80, 80, 80, 70, 70, 70, 60, 60, 50, 50, 50]
sharp = [800, 80, 50, 30, 20, 10, 10]
for name, dist in (("flat", flat), ("sharp", sharp)):
    for p in (500, 800, 1000):
        kept, total = window(dist, p, "at_least")
        print(name, "p =", p / 1000, "keeps", len(kept), "of", len(dist), "tokens, mass", total / 1000)

pair = [430, 370, 100, 50, 30, 20]
for p in (500, 800):
    for rule in ("at_least", "stay_below"):
        kept, total = window(pair, p, rule)
        print("0.43 and 0.37 case, p =", p / 1000, rule.ljust(10), "keeps", len(kept), "mass", total / 1000)
```

Expected output:

```text
example 2 (8 words) p = 0.8 at_least   ['gold', 'a', 'treasure'] 0.8
example 2 (8 words) p = 0.8 not_exceed ['gold', 'a', 'treasure'] 0.8
example 2 (8 words) p = 0.8 stay_below ['gold', 'a'] 0.65
example 2 (8 words) p = 0.7 at_least   ['gold', 'a', 'treasure'] 0.8
example 2 (8 words) p = 0.7 not_exceed ['gold', 'a'] 0.65
example 2 (8 words) p = 0.7 stay_below ['gold', 'a'] 0.65
example 1 (5 words) p = 0.8 at_least   ['for', 'to', 'with'] 0.82
example 1 (5 words) p = 0.8 not_exceed ['for', 'to'] 0.65
example 1 (5 words) p = 0.8 stay_below ['for', 'to'] 0.65
example 1 (5 words) p = 0.7 at_least   ['for', 'to', 'with'] 0.82
example 1 (5 words) p = 0.7 not_exceed ['for', 'to'] 0.65
example 1 (5 words) p = 0.7 stay_below ['for', 'to'] 0.65
flat p = 0.5 keeps 6 of 14 tokens, mass 0.52
flat p = 0.8 keeps 11 of 14 tokens, mass 0.85
flat p = 1.0 keeps 14 of 14 tokens, mass 1.0
sharp p = 0.5 keeps 1 of 7 tokens, mass 0.8
sharp p = 0.8 keeps 1 of 7 tokens, mass 0.8
sharp p = 1.0 keeps 7 of 7 tokens, mass 1.0
0.43 and 0.37 case, p = 0.5 at_least   keeps 2 mass 0.8
0.43 and 0.37 case, p = 0.5 stay_below keeps 1 mass 0.43
0.43 and 0.37 case, p = 0.8 at_least   keeps 2 mass 0.8
0.43 and 0.37 case, p = 0.8 stay_below keeps 1 mass 0.43
```

**Reading the output**

- Example 2 with p = 0.80: the running total is 0.40, 0.65, 0.80. The standard rule and the "do not exceed" rule both keep three words, because the third lands exactly on 0.80. The "stay below" rule keeps only two, since 0.80 is not below 0.80.
- Example 1 with p = 0.80: the running total is 0.40, 0.65, 0.82. The standard rule keeps three words and its stated mass is 0.82. The "do not exceed" rule would keep two, because 0.82 passes 0.80. A worked example whose nucleus holds 0.82 of the mass therefore uses the "at least" rule.
- At p = 0.70, example 2 separates the readings: the standard rule keeps three words (the third takes the total from 0.65 to 0.80, past 0.70) and the others keep two.
- Flat versus sharp, same code: at p = 0.8 the flat distribution keeps 11 of 14 tokens and the sharp one keeps 1 of 7.
- p = 1.0 keeps everything in both: that is random sampling.
- Only the standard rule keeps at least one token in every case. The "stay below" rule can return an empty set when the top token alone has probability at least p: with `sharp` and p = 0.5 it would start from 0.80 which is not below 0.5.
- The last four rows use the two top probabilities 0.43 and 0.37 as stated for the distribution after "Deep learning is very" (the other four values are filled in so that they sum to 1; they do not change the result). With p = 0.5, the first token alone has total 0.43, which is below 0.5, so the standard rule needs a second token: the nucleus has two tokens, not one. A one-token window at p = 0.5 would need the top probability to be at least 0.5.

**Line by line**

- The values are integers in thousandths, so `total >= p` has no floating-point surprises.
- `at_least` appends first and tests afterwards, so the token that crosses p is included. The other two rules test before appending.
- `window` returns the indices in descending order of probability, which is the order the nucleus is built in.

:::warning What the numbers above do not settle
The exact two probabilities of the chart for "Deep learning is very" were read from the spoken description (43 and 37 percent). The chart itself is not reproduced here, so the last four rows use those two values with filler values for the rest.
:::

## Lab

- The lab below shows the eight-word distribution as sorted bars.
- The kept window is shaded and its renormalised probabilities are written next to it.
- The logits are the natural logarithm of the probabilities (stated again in the next chapter).

<BitsDecodingLab />

**What each control does**

- **Method**: greedy, random, top-k or top-p.
- **k**: the number of words top-k keeps (1 to 8, default 3).
- **p**: the cumulative threshold for top-p (0.1 to 1.0, default 0.80).
- **Temperature**: left at 1.0 for this chapter. The next chapter uses it.
- **Sample**: draws one word with a seeded generator and animates it.
- **Draw 1000**: draws 1000 times and shows the empirical frequencies in a counter.
- **Reset**: clears the draws.

**Try it yourself**

1. Set the method to top-k and k to 3. The window is `gold`, `a`, `treasure` with renormalised probabilities 0.5, 0.3125 and 0.1875, which are 0.40, 0.25 and 0.15 divided by 0.80.
2. Set the method to top-p with p = 0.80 and note the same three words. Raise p to 0.90. `an` joins the window and the probabilities become 0.4444, 0.2778, 0.1667 and 0.1111 (each divided by 0.90).
3. Set the method to top-k and move k to 1. The window is `gold` with probability 1, which is greedy. Move k to 8: the window is all eight words with the original probabilities, which is pure random sampling.

## Common mistakes

1. **Thinking greedy is "the model's answer" and the other methods add noise.**
   - It feels right because language modelling is trained to predict the most probable token.
   - Instead: greedy is one decoding rule, and it can be locally best and globally poor.
2. **Reading top-p as "keep while the sum stays below p".**
   - It feels right because "threshold" sounds like a ceiling.
   - Instead: keep adding until the sum reaches at least p. The token that crosses p stays in.
3. **Forgetting to renormalise after the cut.**
   - It feels right because the kept probabilities look like they already describe the choice.
   - Instead: divide by the kept mass (0.80 for the three-word window) so that they sum to 1.
4. **Sampling the window with equal chances.**
   - It feels right because "random" sounds like equal.
   - Instead: draw in proportion to the renormalised probabilities.
5. **Choosing one value of k or p for every task.**
   - It feels right because a default exists.
   - Instead: use a lower value for specific answers and a higher value for creative tasks.

## Practice questions

:::note Added for this site
These questions are written for this site. They are not from the class.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Which word does greedy decoding pick in the hero and chest example, and how often?</summary>

`gold`, with probability 0.40, and every single time. Greedy has no randomness, so the same prompt always gives the same word.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What does top-k with k = 1 do, and what does k = 8 do on the eight-word list?</summary>

k = 1 keeps only `gold`, which is greedy. k = 8 keeps all eight words with their original probabilities, which is pure random sampling in proportion to the probabilities.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> Why does the top-3 window need renormalising, and what are the new probabilities?</summary>

The three kept words add up to 0.40 + 0.25 + 0.15 = 0.80, not 1. Dividing each by 0.80 gives 0.5, 0.3125 and 0.1875, which sum to 1 and can be sampled from.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> With p = 0.70 on the eight-word list, which words does top-p keep, and which words would the "stay below p" reading keep?</summary>

- The running total is 0.40, 0.65, 0.80.
- The standard rule stops at the first total that reaches 0.70, which is after `treasure`, so it keeps three words.
- The "stay below" reading keeps `gold` and `a` and stops, because adding `treasure` makes 0.80.
- The two readings give different windows.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Two models use the same p = 0.8. One keeps 11 of 14 tokens and the other keeps 1 of 7. What does this say about the models?</summary>

- The first model is unsure: its probability is spread over many tokens, so it takes many tokens to reach 0.8.
- The second is sure: one token already holds 0.8.
- The same p adapts to how sure the model is.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Five tail words hold a total of 0.20. What is the chance that ten proportional draws contain at least one of them?</summary>

- Each draw misses the tail with probability 0.80.
- Ten draws all miss with probability 0.80 to the power 10, about 0.107.
- So at least one tail word appears with probability 1 minus 0.107, which is 0.893.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> A top-p nucleus is built on a distribution whose top token has probability 0.9 and p = 0.5. How many tokens are kept, and what would the "stay below p" reading return?</summary>

- The standard rule keeps one token, because the first total (0.9) is already at least 0.5.
- The "stay below p" reading cannot add even the first token (0.9 is not below 0.5), so it returns an empty set and there is nothing to sample from.
- This is one practical reason the "at least" definition is the standard.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Why is pure sampling at equal chance a worse idea than sampling in proportion to the probabilities?</summary>

- Equal chance gives `a dragon` (0.005) the same chance as `gold` (0.40), about 0.126 against 0.121 in the run above.
- Proportional sampling at least favours the likely words.
- It still has a tail problem, since the tail holds 0.20 of the mass, so a cut such as top-k or top-p is still needed.

</details>

## Go deeper

- Holtzman, Buys, Du, Forbes and Choi, "The Curious Case of Neural Text Degeneration", arXiv:1904.09751 (v2, 14 February 2020, ICLR 2020), opened 28 Nov 2026. Section 3.1 defines the nucleus as the smallest set whose probabilities sum to at least p.
- Jurafsky and Martin, "Speech and Language Processing", third edition draft, chapters 7 and 8.6: listed as reading for this topic. Not opened for this chapter.

## Check yourself

- I can explain why a model that outputs probabilities still needs a decoding rule.
- I can name the weakness of greedy decoding and the weakness of pure random sampling.
- I can compute a top-k window and its renormalised probabilities by hand.
- I can compute a top-p window from a sorted list with a running total.
- I can state the top-p definition correctly and say what goes wrong with the "stay below" reading.
- I can explain why top-p adapts to a flatter or sharper distribution while top-k does not.

## Where to go next

- Next: [Temperature and worked examples](/docs/bits/llm-for-gen-ai/session-5/temperature), where the probabilities are reshaped before any of these methods runs.
- Related: [Autoregressive generation and prompt templates](/docs/bits/llm-for-gen-ai/session-5/autoregressive-generation), where the selection step sits inside the generation loop.
