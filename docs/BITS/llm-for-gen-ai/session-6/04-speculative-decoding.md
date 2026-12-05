---
id: bits-llm-s6-speculative-decoding
title: "Speculative decoding: draft model, target model, accept and reject"
sidebar_label: "4 · Speculative decoding"
sidebar_position: 4
slug: /bits/llm-for-gen-ai/session-6/speculative-decoding
description: "How a small draft model guesses several tokens and a large target model checks them all in one forward pass, with the accept and reject rule, the biased coin, the adjusted distribution for replacements, a full worked example, tested code and a lab."
tags: [bits, llm]
---

import BitsSpecDecodeLab from '@site/src/components/viz/BitsSpecDecodeLab';
import Infographic from '@site/src/components/Infographic';

:::note Source and status
- This chapter follows class meeting 6 (5 Dec 2026) and the slides "LLM Optimization I", slides 24 to 46.
- Everything the class covered on speculative decoding is here, in class order: the motivation, the two models, the saving, the one-pass verification, the accept rule, the biased coin, the adjusted distribution, the toy example and every question that was asked.
- The last part of the meeting (course plan) is in the final section.
- The code, the speed table, the lab and the practice questions are written for this site and are marked.
- The 50 to 67 per cent saving is the figure on the slide. It is not measured here.
- The Gemma 4 drafter is only named, as on the slide. Its model card was not opened for this chapter.
- Code was run with numpy 2.5.5 and Python 3.12.
- The lab `BitsSpecDecodeLab` was typechecked and its numbers cross-checked with the Python below. It was not opened in a browser.
:::

**In one line.** A small, fast draft model guesses the next few tokens, and the large target model checks all the guesses in one forward pass, so each costly pass can produce several tokens while the text stays what the target alone would have written.

:::tip Before you start

- Why generation is one token at a time and what a forward pass is ([Autoregressive generation and prompt templates](/docs/bits/llm-for-gen-ai/session-5/autoregressive-generation)).
- How a model turns a list of probabilities into a chosen token ([Decoding](/docs/bits/llm-for-gen-ai/session-5/decoding)).
- Why decoding waits on memory, not on arithmetic ([Inference bottlenecks and GPU memory](/docs/bits/llm-for-gen-ai/session-6/bottlenecks)).
- The two phases, prefill and decode ([Prefill, decode and the KV cache](/docs/bits/llm-for-gen-ai/session-6/kv-cache)).

Reading time: about 50 minutes. After this chapter you can:

- explain why checking five guesses costs about the same as making one token;
- run the accept or reject rule by hand, including the biased coin and the adjusted distribution;
- say what makes a good draft model and what breaks the speed-up.

:::

## In 30 seconds

- Think of a senior editor and a junior writer.
- The junior drafts the next five words quickly. The editor reads all five at once and ticks the good ones.
- Where the editor disagrees, the editor fixes that word, and the junior carries on from there.
- It is like a trainee driver with an expert beside them: the trainee drives the easy straight road, and the expert only steps in at the tricky junction.
- The text is the same text the editor would have written alone. Only the time changes.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Draft model | A small, cheap, less accurate model that guesses tokens | A 1B model |
| Target model | The large, accurate model whose output you actually want | A 70B model |
| Draft tokens | The K tokens the draft model proposes, one after another | K = 3: the, mat, ... |
| Verification | The target scores all draft tokens in a single forward pass | One pass, four positions checked |
| p(x) | The probability the target gives to token x | p(mat) = 0.30 |
| q(x) | The probability the draft gives to the same token x | q(mat) = 0.50 |
| Rejection sampling | Keep a draft token, or reject it with a chance that depends on p and q | Reject with chance 1 - p/q |
| Adjusted distribution | The distribution a replacement token is drawn from after a rejection | floor 0.857, lawn 0.143 |

## Big picture

<Infographic src="/img/bits-llm/s6-spec-draft-target.png" alt="A small draft model proposes draft tokens quickly, a large target model checks them all in one pass and keeps the ones it agrees with, then resamples the first one it rejects. A 1B parameter draft model is faster and less accurate, a 70B target model is slower and more accurate." caption="Where to look: 1. the small draft box on the left, which guesses; 2. the large target box, which checks; 3. the resample arrow for the first rejected token." />

```mermaid
flowchart LR
  P["Prompt"] --> D["Draft model<br/>K tokens, one by one"]
  D --> T["Target model<br/>one forward pass over all K"]
  T --> R{"Check each token<br/>left to right"}
  R -->|"keep"| E["Emit the token"]
  R -->|"first rejection"| X["Resample one replacement<br/>and stop"]
  E --> R
  X --> N["New prompt, draft again"]
  E -->|"all K kept"| B["Bonus token from the target<br/>then draft again"]
```

## The idea in plain words

- Many next tokens are obvious. A small model gets them right.
- The expensive part is moving the big model's weights for each token.
- So let the small model guess a few tokens, then pay for one big pass that checks all of them.
- The check keeps every guess the target agrees with, and fixes the first one it does not.
- Nothing inside the model changes. This is a decoding algorithm, like top-k or top-p.

## Worked example, step by step

The prompt is "The cat sat on". The draft proposes K = 3 tokens. The vocabulary at position 2 has four words.

| Word | Target p | Draft q | max(0, p - q) | Adjusted p' |
| --- | --- | --- | --- | --- |
| floor | 0.50 | 0.20 | 0.30 | 0.30 / 0.35 = 0.857 |
| mat | 0.30 | 0.50 | 0 | 0 |
| rug | 0.15 | 0.30 | 0 | 0 |
| lawn | 0.05 | 0.00 | 0.05 | 0.05 / 0.35 = 0.143 |

1. Position 1: the draft sampled `the`. The target gives p = 0.60 and the draft gave q = 0.50. Since q is at most p, keep `the`. No coin.
2. Position 2: the draft sampled `mat`. Now p = 0.30 and q = 0.50, so q is above p.
3. Reject probability: 1 - 0.30 / 0.50 = 1 - 0.60 = 0.40.
4. Draw u = 0.25 from 0 to 1. Since 0.25 is below 0.40, reject `mat`.
5. Adjusted distribution: the normaliser is 0.30 + 0 + 0 + 0.05 = 0.35. So floor gets 0.857 and lawn gets 0.143.
6. Draw again. The replacement is `floor`, with an 85.7 per cent chance.
7. Stop. The guess at position 3 is thrown away.
8. Result: "the" and "floor" came out of one target pass. The next round starts from "The cat sat on the floor".

In words: keep the guess if the target likes it at least as much; otherwise keep it with a chance equal to p / q; if it fails, pick a word the target wanted more than the draft offered.

## Why a smaller model can do most of the work

- Speculative decoding is a generation acceleration technique. It optimises the generation step.
- Example sentence: "actions speak louder than ...". What is the next token? By general knowledge the most appropriate next word is `words`.
- There are many such obvious next-token predictions.
- For them we do not need a larger LLM. We can get away with a smaller LLM. That is the basis of speculative decoding.
- Another example: in English documents, a comma is very often followed by `however`. Even a small model predicts that well.
- Reminder of the three problems: a memory bandwidth issue, a memory size issue and a compute issue. Speculative decoding helps in the decode phase.
- It helps by reducing the bandwidth requirement.
- It is a trick, not a heavy proven theory. The next sections show how the trick works.

## Two models: draft and target

- Speculative decoding uses two models.
  - The smaller one is the **draft model**.
  - The bigger one is the **target model**.
- Step 1: give the prompt to the draft model.
- Step 2: the draft predicts, say, 5 tokens in an autoregressive manner, one at a time.
- Step 3: those 5 tokens are passed to the target model for verification, in one step.
- The draft is small and cheap, so its accuracy is not great.
- That is why the target, the bigger model, checks whether the draft tokens are correct or not. It does so in one go, in one forward pass.
- If all of them are correct, one forward pass of the target generated 5 tokens instead of one.
- If only the first two are correct and the third is wrong, the target resamples the third token, and everything after it is not used.

:::note Correction
- A pass never ends with only the accepted tokens. It also ends with one more token from the target: a replacement after a rejection, or a bonus token when everything was kept.
- So 2 accepted out of 5 gives 3 tokens from that pass, not 2. All 5 accepted gives 6, as counted under "Normalisation, restart and the bonus token".
- The replacement is not a separate generation loop. It is drawn from the distribution the same pass already computed.
:::

- Summary of the first mechanism, at a very high level: the draft guesses cheaply, the target verifies in one pass, and only the verified tokens are kept.
- The draft could be a 1 billion or 2 billion parameter model. The target could be a 70 billion parameter model.

## What is saved

- Say we are generating 500 tokens.
- Without the trick we need 500 forward passes of the big model. That is compute heavy and takes time. We are targeting latency and compute.
- With the draft and target combination, the number of big-model passes drops. The slide says a typical reduction is about 50 to 67 per cent.
- Instead of paying a slow forward pass for every word, you get several tokens for the cost of one verification step.

<Infographic src="/img/bits-llm/s6-spec-passes-saved.png" alt="Target model only needs 500 big-model passes. With a draft model and speculative decoding there are fewer big-model passes, a typical reduction of about 50 to 67 per cent." caption="Where to look: 1. the long row for the target alone; 2. the shorter row with the draft; 3. the 50 to 67 per cent note." />

- Are we changing anything in the LLM to do this? No.
- This is generation acceleration. It is a decoding algorithm, like random sampling, top-k or top-p.
- The decoding block of the pipeline uses speculative decoding. The LLM is untouched.

:::note Added for this site
- The 50 to 67 per cent is the slide's figure. The tables further down show which acceptance rates give a saving in that range under a simple model.
- The paper that introduced the method reports 2x to 3x speed-ups on a T5-XXL translation setup. Source: Leviathan, Kalman and Matias, arXiv 2211.17192 (v1 30 Nov 2022, v2 18 May 2023), opened 5 Dec 2026.
:::

## Questions about the first overview

**Reader question: while the draft writes its few tokens, the target waits. Do we lose time?**

- Not if you look at the whole run. It is a continuous process, not an isolated step.
- Once it starts you save many forward passes. At the start it may be slow, but across 500 tokens you gain.
- There is more than speed. The target does not have to be brought to the compute unit every time.
- Five hundred tokens means bringing the big model to the compute unit 500 times. Here that happens far less often.

**Reader question: is the number of tokens the draft proposes a controllable parameter?**

- Yes. It depends on the model, the library you use and its support.
- You can also write your own loop: pick two models and add the logic.
- The number 5 was picked for the example.

**Reader question: how does the draft generate those tokens? Does it use greedy or sampling?**

- The draft generates the tokens in the normal sequential way, one after another.
- It is faster because a 1 billion parameter model consumes fewer resources.
- Once the 5 tokens exist, they go to the target for verification.

**Reader question: if a prediction is wrong, which model fixes it? The draft?**

- The target fixes it. The mechanism comes below, after the verification step is explained.

## One forward pass predicts every position

- Go back to what happens in a forward pass. A forward pass predicts every position.
- Take the input "the cat sat on".
  - The model sees `the` and predicts `cat`.
  - It sees `the cat` and predicts `sat`.
  - It sees `the cat sat` and predicts `on`.
  - It sees `the cat sat on` and predicts `the`.
- In normal generation we keep only the last prediction, because we only want the next token. The next token is appended and the loop repeats.
- The earlier predictions exist in the same pass. They could be right or wrong. We ignore them.
- That is the first thing to hold on to.

<Infographic src="/img/bits-llm/s6-spec-one-pass-all-positions.png" alt="One forward pass predicts every position: the input tokens The, cat, sat, on go through a single forward pass. At each position the model sees only the tokens up to it and predicts the next one: cat, sat, on, the." caption="Where to look: 1. the four input tokens; 2. the left-to-right visibility ('sees The', 'sees The cat'); 3. the four predictions on the right." />

## Saving the draft tokens and their distributions

- Before the target runs, we ask the draft for tokens in advance, one after another.
- Example: "The capital of France is". The draft generates `Paris`, appends it, generates a full stop, appends it, and so on. This is the classical sequential way.
- Now we have four tokens ahead (`Paris`, `.`, `Which`, `is`).
- We also keep the probability distribution at each step. That is how the draft picked its highest-probability token in the first place.
- So speculative decoding does not take only the tokens. For every position it also saves the draft's probability distribution.

<Infographic src="/img/bits-llm/s6-spec-save-draft-distributions.png" alt="The draft model reads the capital of France is and produces Paris, a full stop, Which, is. The draft tokens and their distributions are saved." caption="Where to look: 1. the prompt on the left; 2. the four draft tokens; 3. the note that tokens and distributions are both saved." />

## Passing the draft tokens to the target in one pass

- The draft tokens are appended to the original prompt. For the toy sentence: the prompt "the cat sat on" plus the draft tokens "on the mat".
- That whole sequence goes to the target model in a single forward pass.
- **Reader question: in that one pass, is the target predicting on, the and mat as well?** Yes. Every input position gets a prediction, because the whole sequence is the input.
- This is the same thing as the prefill phase. In prefill, everything is calculated, in parallel. The only difference from decoding is that parallelism.
- It is teacher forcing. It happens in training and in prefill. The model has the next input token ready (`cat`) and does not wait for its own output.
- During decode only one token goes in, because the next input is the model's own output.
- Normally the predictions at all earlier positions are thrown away. We care only about the fill-in-the-blank at the end.
- In speculative decoding we do not discard them. **We reuse them.**
- **Reader question: the prompt tokens ("the cat sat") also get predictions. Why are they not mentioned?** They do get predicted, but we are not interested in them. We are interested in the positions of the draft tokens, because they must be verified.
- **Reader question: the draft tokens are already an input to the target. Will the target still predict them?** Yes. It predicts the token at every position along with a probability distribution, from the input before it. That is what the prefill discussion showed.
- In the toy picture the prediction at a position can match the input token that follows. It is not guaranteed. The idea is that a prediction exists at every position.
- With draft tokens D1, D2 and so on:
  - The target predicts D1, together with its probability distribution.
  - D1 goes in as the next input, and D2 is predicted, again with a distribution.
  - And so on for each position.
- So now we hold two sets of distributions: the draft's, saved earlier, and the target's, produced in this pass.
- What remains is to compare them.

<Infographic src="/img/bits-llm/s6-spec-one-pass-draft-tokens.png" alt="Prompt followed by draft tokens d1, d2, d3, d4 enters the target model in a single forward pass. On the right the model already predicts the next token at every position: after the prompt, after d1, after d2, after d3, after d4." caption="Where to look: 1. prompt and draft tokens on the left; 2. the single forward pass box; 3. the five predictions on the right, one per position." />

## Comparing the two distributions: when the draft token is kept

- Setup: the prompt "The capital of France is" goes to the draft. The draft predicts `Paris`, `.`, `Which`, `is`.
- The target sees the prompt plus those four tokens as one input.
- In the position that predicts `Paris`, we have the target's distribution and the draft's distribution. So we can pick the probability each gave to `Paris`.
- Then compare:
  - if the target's probability of `Paris` is greater than or equal to the draft's, accept the token;
  - the target agrees at least as strongly as the draft did.
- The accepted token becomes the input to the next position.
- The slide shows this check running for all four positions in parallel.
- The payoff: passing 4 draft tokens verifies all 4 positions in parallel, for roughly the memory cost of one.

<Infographic src="/img/bits-llm/s6-spec-verify-parallel.png" alt="How do you verify tokens: the target model gives next-token probabilities for the prompt plus the draft tokens Paris, a full stop, Which, is. For every row there is a target bar chart and a draft bar chart, and the test of target probability against draft probability runs in parallel for all rows. Paris, the full stop and is are green; Which is red." caption="Where to look: 1. the five rows, one per position; 2. the pair of bar charts in each row, target on the left and draft on the right; 3. the words 'Runs in parallel'; 4. the red Which." />

**Reader question: the two models have different distributions. How can we compare their values?**

- We compare the probability each one gave to the same token.
- For `Paris` we take the target's probability of `Paris` and the draft's probability of `Paris`. We already have both.
- It is a simple comparison of two numbers, for example 0.7, 0.8 or 0.5.
- If the target's value is larger or equal, the token is verified. The trouble starts when it is smaller, which comes next.

**Reader question: what if the draft's probability for `Paris` is higher than the target's?**

- That can happen. That is the case that comes next. First comes the case where the target is larger.
- The full stop is checked the same way. Here the target's probability is again at least the draft's, so it is accepted too.

## The biased coin toss

- The problem comes at a position where the target's probability is **lower** than the draft's for the drafted token.
- The example: the `Which` position. The target gave `Which` less probability than the draft did.
- This is the same for any position and any token, not just `Which`.
- Then the question is whether to accept or reject. A **biased coin toss** decides.
- The target rejects the token with probability 1 - p / q, where p is the target's probability and q is the draft's.
- A biased coin is a coin that lands "reject" a chosen share of the time, not half and half.
- The whole picture only makes sense once the full example has been seen. Reading it slide by slide does not work.

<Infographic src="/img/bits-llm/s6-spec-biased-coin.png" alt="If p target of Paris is at least p draft of Paris the check is true. If it is false, a biased coin toss: reject with probability 1 minus p of x over q of x, where p of x is the target probability and q of x the draft probability." caption="Where to look: 1. the False branch; 2. the coin; 3. the formula for the reject probability." />

## Rejected tokens and the first rejection

- Because of this rejection probability, the mechanism is called **rejection sampling**.
- At the rejected position the target decides to reject the token (`Which` in the example). That word is not used.
- The target must resample another word there.
- After the first rejection, every later draft token is rejected as well, even if a later guess happens to be correct.
- The iteration then starts over.
- In the example: `Paris` is accepted, `.` is accepted, and the third draft token is not accepted. Its probability under the target is lower than under the draft.
- Whether it is actually rejected depends on the coin, with the rejection probability 1 - p / q.
- If rejected, the next token comes from a readjusted distribution built from the target's distribution. The numbers come in the example below.

<Infographic src="/img/bits-llm/s6-spec-rejected-tokens.png" alt="Rejected tokens: the target model is faded and the row Paris, full stop is shown with the target and draft bar charts. The drafted word Which in the next row is highlighted in red as the rejected token." caption="Where to look: 1. the highlighted Paris and full stop row, the accepted prefix; 2. the red Which below it; 3. the faded rows, which are no longer used." />

## The three steps

1. **Token speculation.** Ask the draft model to propose K tokens, one after another.
2. **Parallel verification.** Feed the prompt plus all K draft tokens through the target once. It gives its opinion on all K guesses at the same time, because it predicts a distribution at every position in a single pass.
3. **Rejection sampling.** Walk left to right. For each drafted token x compare the target probability p(x) with the draft probability q(x):
   - if q(x) is at most p(x), keep x. The target likes it at least as much as the draft did;
   - if q(x) is above p(x), the draft over-promised. Reject with probability 1 - p(x) / q(x). We are not rejecting with 100 per cent chance, only with this chance;
   - on the first rejection, resample a replacement from the adjusted distribution and stop. Discard every draft token after that point.

$$
P(\text{reject}) = \max\!\left(0,\; 1 - \frac{p(x)}{q(x)}\right), \qquad p'(x) = \frac{\max\bigl(0,\; p(x) - q(x)\bigr)}{\sum_{y} \max\bigl(0,\; p(y) - q(y)\bigr)}
$$

In words: reject a too-confident draft token with a chance equal to how far the target falls short of it; if rejected, draw the replacement only from words the target wanted more than the draft did.

- Here p is the target distribution. The adjusted distribution is built from it, as the example shows.

## Worked example: the cat sat on

- Prompt: "The cat sat on". Ask the draft to propose 3 tokens.
- Tiny vocabularies are used, so every number can be checked by hand.
- The accept or reject rule looks only at the one token the draft actually sampled at each position.

### Position 1

- The draft sampled `the`. We need only two numbers for that token: p(the) = 0.60 under the target and q(the) = 0.50 under the draft.
- The draft probability is below or equal to the target probability, so the rule says accept.
- No coin is needed. The target emits `the`. It counts as verified.

### Position 2

- Context: "The cat sat on the". The draft gave `mat`.
- The target gives `mat` 0.30 and the draft gave 0.50. The draft is higher.
- So we are in the reject branch. It does not mean the word is rejected; it means it is rejected with a probability.
- Reject probability = 1 - 0.30 / 0.50 = 1 - 0.60 = 0.40.
- We flip a coin biased to reject 40 per cent of the time and keep 60 per cent of the time.
- In an algorithm this is done by drawing a random number u uniformly between 0 and 1.
  - If u is below 0.40, reject.
  - Otherwise keep.
- In this run u = 0.25. Since 0.25 is below 0.40, reject `mat`.
- This process is the rejection step. After it comes the replacement sampling.

### The replacement: the adjusted distribution

<Infographic src="/img/bits-llm/s6-spec-adjusted-distribution.png" alt="Rejected tokens: after the rejection of Which, sample the next token from p prime of y, equal to max of 0 and the target probability of y minus the draft probability of y, divided by the sum of the same quantity over all tokens y prime in the vocabulary. p of x is the target probability and q of x the draft probability." caption="Where to look: 1. the highlighted row where Which was rejected; 2. the formula for p prime on the right, with the max in the numerator and the sum in the denominator; 3. the label Next Token." />

- What does the target do after a rejection?
- It must generate a replacement for this position. The positions before it stand. The positions after it are dropped.
- It uses the adjusted distribution: normalise max(0, p - q) over the whole vocabulary.
- The real vocabulary is perhaps 50,000 words. The toy vocabulary has four: floor, mat, rug and lawn.
- The target and draft give a probability to every word.
- Take max(0, p - q) word by word:
  - floor: 0.50 - 0.20 = 0.30, so 0.30;
  - mat: 0.30 - 0.50 = -0.20, so 0;
  - rug: 0.15 - 0.30 = -0.15, so 0;
  - lawn: 0.05 - 0.00 = 0.05, so 0.05.
- A distribution must sum to 1. After this max operation it no longer does. So normalise: add everything up and divide.
- The sum is 0.30 + 0.05 = 0.35.
- 0.30 / 0.35 = 0.857 and 0.05 / 0.35 = 0.143. Now the total is 1 again.
- Random sampling can now be done from this readjusted distribution: floor has an 85.7 per cent chance and lawn has a 14.3 per cent chance.
- The sampled word is `floor`. It is emitted. It is the correct replacement for `mat`.

<Infographic src="/img/bits-llm/s6-spec-example-adjusted-table.png" alt="Table over the four-word vocabulary. Floor: p 0.50, q 0.20, max of 0 and p minus q is 0.30, adjusted 0.30 over 0.35 is 0.857, 85.7 per cent chance. Mat: p 0.30, q 0.50, 0, no chance. Rug: p 0.15, q 0.30, 0, no chance. Lawn: p 0.05, q 0.00, 0.05, adjusted 0.143, 14.3 per cent chance. The normaliser Z is 0.35." caption="Where to look: 1. the p and q columns; 2. the max(0, p - q) column; 3. the last column, the replacement chance." />

### Position 3 and the result

- Position 3, context "The cat sat on the mat": it is not reached in this round.
- The draft had proposed a token there, but the rejection at position 2 discards everything after it.
- The draft's guess there is wasted work. That is why a good draft model, with a high acceptance rate, matters for speed.
- Result of the iteration: "The cat sat on" plus [the, floor], so 2 tokens, from one target forward pass and three cheap draft passes.
- The next iteration starts fresh from "The cat sat on the floor". The draft proposes another K tokens and the loop repeats.

### The summary table

<Infographic src="/img/bits-llm/s6-spec-example-summary.png" alt="Summary table of the example. Position 1: drafted the, q at most p, no coin, keep the. Position 2: drafted mat, q above p with reject probability 0.40, u 0.25 so reject, resample floor then stop. Position 3: never reached, discarded. Below: check only the drafted token; keep it free if q is at most p; otherwise keep it with probability p over q, else reject, resample from norm of max of 0 and p minus q, and stop." caption="Where to look: 1. the three rows of the table; 2. the Coin column; 3. the green box with the rule in one paragraph." />

| Position | Drafted | Branch | Coin? | Outcome |
| --- | --- | --- | --- | --- |
| 1 | the | q at most p | no | keep "the" |
| 2 | mat | q above p, reject 0.40 | u = 0.25, reject | resample "floor", then stop |
| 3 | none | none | none | never reached (discarded) |

- Check only the drafted token. If the target likes it as much as the draft did (q at most p), keep it for free.
- If the draft over-promised (q above p), keep it with probability p / q. Otherwise reject, resample from the leftover p' = norm(max(0, p - q)) and stop.
- The replacement can only be a token the target wanted more of than the draft offered.
- So the draft predicts and the target corrects. Where the draft was wrong (`mat`), the target replaced it with the rejection sampling just described.
- The new text "The cat sat on the floor" goes back to the draft, which proposes the next few tokens with the same process.

```mermaid
flowchart TD
  A["Prompt: The cat sat on"] --> B["Draft proposes the, mat, ..."]
  B --> C["Target: one pass, p at every position"]
  C --> D["Position 1: q 0.50 at most p 0.60, keep the"]
  D --> E["Position 2: q 0.50 above p 0.30, reject chance 0.40"]
  E --> F["u = 0.25 is below 0.40, reject mat"]
  F --> G["Adjusted: floor 0.857, lawn 0.143"]
  G --> H["Emit floor, drop the rest"]
  H --> I["New prompt: The cat sat on the floor"]
  I --> B
```

## Questions after the example

**Reader question: do the draft and target use the same vocabulary?**

- Yes.
- If the target keeps rejecting tokens, speculative decoding only adds overhead. So the technique is powerful only when the draft is accurate enough to get few rejections. That is the first requirement.
- The second requirement is that the tokenizer and the vocabulary are the same.
- That is why model publishers support it. They release a draft model that goes with each target.

## The Gemma drafter

- The example used on the slide is Google's Gemma drafter.
- The publisher proposed a draft model, a smaller model that is meant to be used with the main target models.
- The slide says Gemma 4 includes lightweight autoregressive drafter models that propose several likely next tokens while the larger model handles one verification step. The draft models have a multi-token prediction (MTP) head. This is the slide's wording; the slide credits an announcement from the Gemma account.
- They have also made some modification to the original speculative decoding mechanism. The slide gives a link to read more.
- So each model family names its own smaller model as the draft model, so that you can save on target-model passes.

<Infographic src="/img/bits-llm/s6-spec-gemma-drafter.png" alt="Gemma 4 drafter slide: Gemma 4 includes lightweight autoregressive drafter models that work with the main target models, proposing several likely next tokens while the larger model handles one verification step. The draft models have a multi-token prediction head." caption="Where to look: 1. the statement at the top; 2. the multi-token prediction head note; 3. the two pictures on the right. Credited on the slide to a post from the Gemma account." />

:::warning Not confirmed
Nothing about the Gemma 4 drafter beyond what is on the slide was checked for this chapter. The model card and the announcement were not opened.
:::

## When the target is less sure than the draft but agrees on the top token

**Reader question: suppose the draft gives 0.8, 0.1, 0.1 over three tokens, and for the same token the target gives 0.6, 0.2, 0.2. Both pick the same token as the best. Do we still reject with some probability, when it was not needed?**

- Yes, we still reject with some probability.
- For that token the target gave 0.6, which is lower than the draft's 0.8.
- Fair point: here both models rank that token first. How would the rule tell this case from one where the target's top word is different, for example with the numbers 0.4 and 0.3?
- It cannot, and it does not try. The algorithm does not look at which token is on top in the target's own distribution.
- The aim here is that the target must be at least as sure as the draft. If 0.6 is less than 0.8, the target is only 60 per cent sure and the draft is 80 per cent sure. That is all this rule targets.
- Whether the target also ranks the token first is not the objective.
- Case-by-case rules would be more complex. We cannot write an algorithm with one rule for one scenario and another rule for another.
- The standard speculative decoding, as first proposed, makes sure the target is at least as sure as the draft. If the target is less sure, run the rejection sampling.
- Some variant might handle the extra case. That is a more complex design.

:::note Added for this site
- The reason the plain rule is right is that it keeps the output distribution exactly the target's. The simulation below shows it with this very example.
- The rule "keep the token whenever the target also ranks it first" gives 0.92 / 0.04 / 0.04 instead of the target's 0.6 / 0.2 / 0.2.
- So the extra rejections are not waste. They pay for the exactness. The paper cited above states the guarantee of an identical output distribution.
:::

## Vocabulary sizes and the Gemma 4 case

**Reader question: both models give a distribution over all words, so both must have the same vocabulary size to compare?**

- Yes. Both should share it.
- Speculative decoding is an idea. To implement it you must choose a draft and a target, and you choose them from the same family.
- The example is that Gemma 4 publishes models and says to use its smaller model as the draft.
- Since it is from the same publisher, the tokenizer and the vocabulary length will be the same.

**Reader question: can the draft's vocabulary be a subset of the target's?**

- No. Then the comparison between the two distributions would differ in its values.
- Publishers generally do not change the vocabulary size across the model sizes of a family.
- If they change the tokenizer or vocabulary, it becomes a different version: Gemma 3 to Gemma 4, Qwen 2 to Qwen 3, and so on.
- The Gemma 4 family comes in five variants. The model card lists the different sizes and capabilities, with the tokenizer common to all.
- Speculative decoding is not magic. You have to choose the models carefully. It has become very popular.
- Only the basics are explained here. The Gemma 4 articles show how the publisher slightly changed both models to make it work, as every publisher does.

## The target looks only at the drafted token

**Reader question: if the draft gave Paris, do we look only at the probability of Paris in the target, even if the target's best word is London?**

- Yes. We look only at `Paris`, not at `London`.
- That is what the speculative decoding algorithm says.
- The target can have a different word on top, or the same word on top with a lower value. These scenarios arise only when the draft is not accurate.
- So the idea is to make the draft more accurate. The whole mechanism succeeds if the draft is more and more accurate.
- That is why model publishers offer these options and slightly change the mechanism. Reading the Gemma 4 case study shows what they changed to make it work.

## Can the draft model be a fine-tuned model?

**Reader question: could the draft be a small fine-tuned model?**

- It is an open choice.
- Follow-up question: if it is fine-tuned on a specific domain, it may give higher probabilities for tokens than the target. Should speculative decoding be used then?
- Probably not. If you fine-tune a smaller model, then at odd steps the target and the draft will not agree.
- So fine-tuning is not a good choice for a draft. The usual choice is the smaller model of the same family.
- The basic requirement is the same tokenizer and the same vocabulary, as in the publisher's own drafter version.
- Papers exist that try a fine-tuned small model as the draft. It has to be a trial and error thing.

## Same hyperparameters for draft and target

**Reader question: should hyperparameters such as temperature be the same for the draft and the target?**

- Yes, they should be the same. The purpose is the same, and the application is the same.
- This is also trial and error. There is no theoretical way to say it.
- Both models perform the same task. For one application you have one model, or the same application with two models in the draft and target combination.
- The hyperparameters are tuned to the application: whether you need more creativity or more diversity. The application is the same, so they should be the same.

## Partial acceptance: what is saved

**Reader question: the draft gave five tokens and the target rejected three. Will it predict the other two together or only one?**

- The two accepted tokens are done.
- If everything is correct, one forward pass gives 5 tokens instead of 1. Even when two are correct, we have 2 tokens instead of the usual one, so we saved a forward pass.
- The problem comes when only one token is accepted every time, or all are rejected. Then there is a problem with the choice of the drafter.

:::note Correction
- Counting the replacement, those two accepted tokens plus the replacement make 3 tokens from one target pass. See the earlier correction.
- The saving is the same idea: more than one token per big pass.
:::

## Normalisation, restart and the bonus token

**Reader question: is the normalisation done for every token the target generates?**

- Yes, in the sense that the rejection sampling is run, a token is rejected with the reject probability, and if it is rejected the redistribution is done.
- Then the corrected word is emitted and the loop restarts.

:::note Correction
- The adjusted distribution is built once per round, at the first rejected position only.
- Kept tokens need no redistribution. A round with no rejection uses none.
:::

- The corrected word pointer goes to the draft: the draft had "The cat sat on mat", and the draft is told "The cat sat on floor". Now it starts going ahead.

**Reader question: after `floor`, another token (a full stop) was also rejected. Do we repeat the process for it before going back to the draft?**

- No. It is rejected along with the rest. All later tokens are dropped.
- The entire corrected text goes back to the draft. The next iteration starts fresh from "The cat sat on the floor". The draft proposes another K tokens and the loop repeats.
- The mat was corrected to the floor by the target. For the remaining rejected tokens the target does not predict anything more in that round. The round ends and goes back to the draft with the corrected input.
- So the target's role in a rejected round is correcting the token the draft predicted.

**Reader question: when all 5 draft tokens are correct, how many tokens come out?**

- Six tokens, not five.
- Five were predicted by the draft and verified. The target is also autoregressive, so in the same forward pass it predicts the sixth token.
- That sixth token goes to the draft as part of the next input. Since all were correct, the target's own next prediction is picked up too.
- The bottom case differs. After a rejection the rest of the prompt is discarded, and what the target predicted after it is not picked up.
- These two cases are different.

## Course plan stated at the end

- The slides for the next topics are on the course site. From the current deck, paged attention remains, and then the next deck (session 7).
- A decision on which sections remain will be taken jointly.
- Whatever is completed up to session 7 goes into the mid-semester syllabus.
- Session 8: one hour for the topics that remain, one hour for revision. There will be no extra session.
- The part after the mid-semester is lighter, which leaves time.
- Recordings of every session are available for revision, and the revision will be based on problems and a sample paper.

## Code you can run

The first block reproduces the hand numbers of the worked example: the reject probability, the draw, the normaliser and the replacement.

```python
import numpy as np

vocab = ["floor", "mat", "rug", "lawn"]
p = np.array([0.50, 0.30, 0.15, 0.05])
q = np.array([0.20, 0.50, 0.30, 0.00])


def reject_probability(p_x, q_x):
    if q_x <= p_x:
        return 0.0
    return 1 - p_x / q_x


print("position 1, the: p = 0.60, q = 0.50, reject probability", reject_probability(0.60, 0.50))

r = reject_probability(p[1], q[1])
print("position 2, mat: p = 0.30, q = 0.50, reject probability", round(float(r), 2))

u = 0.25
print("u =", u, "so", "reject" if u < r else "keep")

diff = np.maximum(0, p - q)
z = diff.sum()
adjusted = diff / z
print("max(0, p - q) =", diff.round(2).tolist())
print("normaliser Z =", round(float(z), 2))
for word, a in zip(vocab, adjusted):
    print(word.ljust(6), "replacement chance", round(float(a), 3))

v = 0.50
cum = np.cumsum(adjusted)
pick = vocab[int(np.searchsorted(cum, v, side="right"))]
print("v =", v, "cumulative", cum.round(3).tolist(), "-> replacement", pick)
print("tokens emitted this pass:", ["the", pick])
```

Expected output:

```text
position 1, the: p = 0.60, q = 0.50, reject probability 0.0
position 2, mat: p = 0.30, q = 0.50, reject probability 0.4
u = 0.25 so reject
max(0, p - q) = [0.3, 0.0, 0.0, 0.05]
normaliser Z = 0.35
floor  replacement chance 0.857
mat    replacement chance 0.0
rug    replacement chance 0.0
lawn   replacement chance 0.143
v = 0.5 cumulative [0.857, 0.857, 0.857, 1.0] -> replacement floor
tokens emitted this pass: ['the', 'floor']
```

**Reading the output**

- The reject probability for `mat` is 0.4, as computed by hand, and u = 0.25 is below it, so the token is rejected.
- Z is 0.35 and the replacement chances are 0.857 for `floor` and 0.143 for `lawn`. `mat` and `rug` get 0, because the target wanted them less than the draft did.
- The second draw v = 0.50 falls inside the first cumulative band (up to 0.857), so the replacement is `floor`.
- A wrong value would show up as probabilities that do not sum to 1: forgetting to divide by Z would leave 0.30 and 0.05.

**Line by line**

- `if q_x <= p_x: return 0.0` is the keep branch. No coin is flipped there.
- `np.searchsorted(cum, v, side="right")` turns one uniform draw into a word by finding the first cumulative band that holds it.
- `diff / z` is the normalisation step that makes the leftover mass a proper distribution.

The second block checks the claim that the output follows the target, by drawing 400,000 times from the draft and applying the rule. It also runs the "keep when the target also ranks it first" shortcut for comparison, on the 0.8, 0.1, 0.1 question.

```python
import numpy as np

rng = np.random.default_rng(11)
n = 400000


def one_step(p, q, n, rng, rule):
    x = rng.choice(len(q), size=n, p=q)
    u = rng.random(n)
    residual = np.maximum(0, p - q)
    residual = residual / residual.sum()
    replacement = rng.choice(len(p), size=n, p=residual)
    if rule == "standard":
        reject = u < np.maximum(0, 1 - p[x] / q[x])
    else:
        reject = x != np.argmax(p)
        replacement = rng.choice(len(p), size=n, p=p)
    return np.where(reject, replacement, x), reject


cases = {
    "cat sat on the, 4 words": (np.array([0.50, 0.30, 0.15, 0.05]), np.array([0.20, 0.50, 0.30, 0.00])),
    "both agree on the top token": (np.array([0.6, 0.2, 0.2]), np.array([0.8, 0.1, 0.1])),
}
for name, (p, q) in cases.items():
    print(name)
    print("  target p:", p.tolist(), " draft q:", q.tolist())
    print("  expected accept chance, sum of min(p, q):", round(float(np.minimum(p, q).sum()), 3))
    for rule in ("standard", "top1"):
        out, reject = one_step(p, q, n, rng, rule)
        freq = np.bincount(out, minlength=len(p)) / n
        print("  rule", rule.ljust(8), "output", freq.round(3).tolist(), "accepted", round(float(1 - reject.mean()), 3))
```

Expected output:

```text
cat sat on the, 4 words
  target p: [0.5, 0.3, 0.15, 0.05]  draft q: [0.2, 0.5, 0.3, 0.0]
  expected accept chance, sum of min(p, q): 0.65
  rule standard output [0.499, 0.3, 0.15, 0.051] accepted 0.65
  rule top1     output [0.599, 0.241, 0.12, 0.04] accepted 0.2
both agree on the top token
  target p: [0.6, 0.2, 0.2]  draft q: [0.8, 0.1, 0.1]
  expected accept chance, sum of min(p, q): 0.8
  rule standard output [0.601, 0.199, 0.2] accepted 0.8
  rule top1     output [0.92, 0.04, 0.04] accepted 0.801
```

**Reading the output**

- With the standard rule the output frequencies match the target p: 0.499, 0.300, 0.150, 0.051 against 0.50, 0.30, 0.15, 0.05. The draft's own distribution does not show through.
- The share of accepted draft tokens is 0.65 and 0.80. Both equal the sum of min(p, q), which is the exact acceptance chance of this rule.
- The shortcut "keep whenever the drafted token is the target's top" gives 0.92, 0.04, 0.04 on the second case. The target wanted 0.6, 0.2, 0.2. It accepts about as often (0.801) but writes the wrong distribution.
- That answers the question about 0.8 / 0.1 / 0.1: the extra rejection of a token both models rank first is what keeps the output honest.

**Line by line**

- `x = rng.choice(len(q), size=n, p=q)` is the draft's guess, drawn in proportion to q.
- `reject = u < np.maximum(0, 1 - p[x] / q[x])` is the biased coin, vectorised over all draws.
- In the `top1` branch the replacement is drawn from p itself. It is a simple shortcut for the comparison, not part of the method.
- For `lawn`, q is 0, so the draft never proposes it. The division is safe because the draw has probability 0 there.

The third block runs the whole loop on a toy language model with K draft tokens, bonus tokens and restarts. It counts target passes and checks that the generated text has the target's statistics.

```python
import numpy as np

V = 6
base = np.random.default_rng(3)
target = base.dirichlet(np.full(V, 0.3), size=V)
noise = base.dirichlet(np.full(V, 0.3), size=V)


def make_draft(mix):
    return (1 - mix) * target + mix * noise


def residual(p, q):
    d = np.maximum(0, p - q)
    return d / d.sum()


def generate(draft, k, length, rng):
    out, last = [], 0
    passes = tested = accepted = 0
    while len(out) < length:
        proposal, prev = [], last
        for _ in range(k):
            x = rng.choice(V, p=draft[prev])
            proposal.append(x)
            prev = x
        passes += 1
        prev, emitted = last, []
        for x in proposal:
            p, q = target[prev], draft[prev]
            tested += 1
            if rng.random() < max(0.0, 1 - p[x] / q[x]):
                emitted.append(rng.choice(V, p=residual(p, q)))
                break
            accepted += 1
            emitted.append(x)
            prev = x
        else:
            emitted.append(rng.choice(V, p=target[prev]))
        out.extend(int(t) for t in emitted)
        last = out[-1]
    return out[:length], passes, accepted / tested


def bigram_error(seq):
    counts = np.zeros((V, V))
    for a, b in zip(seq[:-1], seq[1:]):
        counts[a, b] += 1
    weight = counts.sum(axis=1) / counts.sum()
    rows = counts / counts.sum(axis=1, keepdims=True)
    return float((weight * 0.5 * np.abs(rows - target).sum(axis=1)).sum())


rng = np.random.default_rng(5)
n = 60000
plain = [0]
for _ in range(n - 1):
    plain.append(int(rng.choice(V, p=target[plain[-1]])))
print("plain sampling from the target: passes", n, " average distance", round(bigram_error(plain), 4))
for mix in (0.1, 0.3, 0.6):
    for k in (2, 5):
        seq, passes, alpha = generate(make_draft(mix), k, n, rng)
        formula = (1 - alpha ** (k + 1)) / (1 - alpha)
        print("mix", mix, "k", k, "accept rate", round(alpha, 3), "tokens per pass", round(n / passes, 2), "formula", round(formula, 2), "passes", passes, "fewer passes", f"{100 * (1 - passes / n):.0f}%", "average distance", round(bigram_error(seq), 4))
```

Expected output:

```text
plain sampling from the target: passes 60000  average distance 0.006
mix 0.1 k 2 accept rate 0.936 tokens per pass 2.81 formula 2.81 passes 21348 fewer passes 64% average distance 0.0051
mix 0.1 k 5 accept rate 0.939 tokens per pass 5.15 formula 5.15 passes 11643 fewer passes 81% average distance 0.0036
mix 0.3 k 2 accept rate 0.814 tokens per pass 2.48 formula 2.48 passes 24216 fewer passes 60% average distance 0.0045
mix 0.3 k 5 accept rate 0.813 tokens per pass 3.8 formula 3.8 passes 15778 fewer passes 74% average distance 0.0046
mix 0.6 k 2 accept rate 0.622 tokens per pass 2.01 formula 2.01 passes 29848 fewer passes 50% average distance 0.0062
mix 0.6 k 5 accept rate 0.624 tokens per pass 2.5 formula 2.5 passes 23958 fewer passes 60% average distance 0.0034
```

**Reading the output**

- The toy target is a table: the next token depends on the previous one only. The draft is the target mixed with random noise. `mix` is how much noise.
- At mix 0.6 and k = 2 the accept rate is 0.622 and the number of target passes falls by 50 per cent. At mix 0.3 and k = 5 it falls by 74 per cent. The slide's range of 50 to 67 per cent sits in the middle of these runs.
- A cleaner draft (mix 0.1) and a longer draft (k = 5) give 5.15 tokens per pass, close to the maximum of 6.
- The "average distance" is how far the bigram frequencies of the generated text are from the target table. Plain sampling gives 0.006, speculative runs give 0.003 to 0.006. The text is statistically the target's.
- Tokens per pass equals (1 - a^(k+1)) / (1 - a) in every row, with a the measured accept rate. The formula is the paper's model of a constant accept rate per position, and here it matches to two decimals.

**Line by line**

- The `for ... else` block is the important detail. The `else` runs only when no rejection happened, and then the target adds the bonus token from its last row.
- `tested` counts positions that were actually checked. Positions after a rejection are never checked, so they do not count towards the accept rate.
- `last = out[-1]` restarts the next round from the corrected text, whether the last token was a replacement or a bonus.

:::warning What this toy does not show
- It has no real model, no GPU and no timing. It counts target passes, not seconds.
- The accept rates of real draft and target pairs were not measured here.
:::

The last block turns accept rate and draft cost into tokens per pass, target passes for 500 tokens and a time speed-up. It also shows how a poor draft makes things slower.

```python
tokens_wanted = 500


def tokens_per_pass(alpha, k):
    return (1 - alpha ** (k + 1)) / (1 - alpha)


def speedup(alpha, k, c):
    return tokens_per_pass(alpha, k) / (1 + c * k)


print("target passes for", tokens_wanted, "tokens, plain decoding:", tokens_wanted)
print("alpha  k  tokens/pass  target passes  fewer passes")
for k in (3, 5):
    for alpha in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9):
        t = tokens_per_pass(alpha, k)
        passes = tokens_wanted / t
        print(f"{alpha:.1f}   {k}   {t:5.2f}        {passes:6.1f}         {100 * (1 - passes / tokens_wanted):4.0f}%")

print()
print("speed-up in time, k = 5, draft cost c as a fraction of one target pass")
for label, c in (("1B draft, 70B target", 1 / 70), ("2B draft, 70B target", 2 / 70), ("20B draft, 70B target", 20 / 70)):
    row = [f"{speedup(a, 5, c):.2f}" for a in (0.3, 0.5, 0.7, 0.9)]
    print(label.ljust(22), "c =", f"{c:.3f}", "alpha 0.3, 0.5, 0.7, 0.9:", row)

print()
print("all five accepted gives", 5 + 1, "tokens; two accepted of five gives", 2 + 1, "tokens")
```

Expected output:

```text
target passes for 500 tokens, plain decoding: 500
alpha  k  tokens/pass  target passes  fewer passes
0.3   3    1.42         352.9           29%
0.5   3    1.88         266.7           47%
0.6   3    2.18         229.8           54%
0.7   3    2.53         197.4           61%
0.8   3    2.95         169.4           66%
0.9   3    3.44         145.4           71%
0.3   5    1.43         350.3           30%
0.5   5    1.97         254.0           49%
0.6   5    2.38         209.8           58%
0.7   5    2.94         170.0           66%
0.8   5    3.69         135.5           73%
0.9   5    4.69         106.7           79%

speed-up in time, k = 5, draft cost c as a fraction of one target pass
1B draft, 70B target   c = 0.014 alpha 0.3, 0.5, 0.7, 0.9: ['1.33', '1.84', '2.75', '4.37']
2B draft, 70B target   c = 0.029 alpha 0.3, 0.5, 0.7, 0.9: ['1.25', '1.72', '2.57', '4.10']
20B draft, 70B target  c = 0.286 alpha 0.3, 0.5, 0.7, 0.9: ['0.59', '0.81', '1.21', '1.93']

all five accepted gives 6 tokens; two accepted of five gives 3 tokens
```

**Reading the output**

- With k = 5, an accept rate of 0.5 gives 49 per cent fewer target passes and 0.7 gives 66 per cent. The slide's 50 to 67 per cent matches accept rates of about 0.5 to 0.7 in this model.
- The 500-token case: at a = 0.7 and k = 5 you need 170 target passes instead of 500.
- With a 1B draft against a 70B target and a = 0.7, the time speed-up is 2.75x. The 2x to 3x of the paper is in the same range, but that paper used other models.
- The surprise: with a 20B draft (c = 0.286) and a = 0.3 or 0.5 the speed-up is 0.59 and 0.81. The method is slower than not using it. A draft that costs a lot and is often wrong adds overhead, which is the risk named earlier: a draft that is often rejected only adds cost.
- Time speed-up assumes a draft pass costs the fraction c of a target pass. Here c is the ratio of parameters, which assumes both are memory-bound. That is an assumption of this table, not a measurement.

**Line by line**

- `1 + c * k` is the cost of one round: one target pass plus k draft passes at relative cost c.
- The model ignores that a verification pass over k + 1 positions costs slightly more than a one-token pass, so it is a little optimistic.

## Lab

- The lab walks one round of the "cat sat on" example, step by step.
- The first half is the check of the three drafted positions with the coin, and the replacement draw.
- The second half is the speed note: tokens per pass and target passes for 500 tokens at your chosen accept rate and k.
- Default settings reproduce this chapter: reject probability 0.40, replacement chances 0.857 and 0.143, and two emitted tokens.

<BitsSpecDecodeLab />

**What each control does**

- **Drafted word at position 2**: which word the draft sampled there (`floor`, `mat` or `rug`). `lawn` is disabled because the draft gives it probability 0.
- **u (coin)**: the uniform draw for the coin. Below the reject probability means reject.
- **v (replacement)**: the second uniform draw that picks the replacement from the adjusted distribution.
- **alpha**: the accept rate per position for the speed note.
- **k**: the number of draft tokens for the speed note.
- **Play, Step, Reset**: walk through the six phases of one round.

**Try it yourself**

1. Keep `mat` and u = 0.25. The reject probability is 0.40, u is below it, so `mat` is rejected and the pass emits `the, floor`. Move u to 0.45. Now u is not below 0.40, `mat` is kept, position 3 is checked and kept, and the pass emits `the, mat, on` plus a bonus token (4 tokens).
2. Pick `rug` and keep u = 0.25. The reject probability is 1 - 0.15 / 0.30 = 0.50. Move u to 0.55 to keep it. The adjusted distribution does not change, because it depends on the whole of p and q, not on the drafted word.
3. Set the drafted word to `floor`. Its q = 0.20 is below p = 0.50, so there is no coin and `u` does nothing. Then set alpha to 0.7 and k to 5 and read 2.94 tokens per pass and 170 target passes. Lower alpha to 0.3 and the passes go up to 350.

## Common mistakes

1. **Thinking the draft's tokens are "accepted because they look good".**
   - It feels right because the draft is usually correct.
   - Instead: every token is checked against the target, with p and q for that token.
2. **Thinking speculative decoding changes the model or its quality.**
   - It feels right because a smaller model is involved.
   - Instead: the LLM is untouched. The decoding step is changed, and the output follows the target's distribution.
3. **Rejecting with chance 1 - p / q whenever p is below q, and forgetting that q at most p is always kept.**
   - It feels right because the formula looks general.
   - Instead: when q is at most p the chance is 0. There is no coin.
4. **Drawing the replacement from the target's distribution p instead of the adjusted one.**
   - It feels right because the target is the better model.
   - Instead: use norm(max(0, p - q)). Drawing from p would double count the words the draft already covers.
5. **Choosing any small model as a draft.**
   - It feels right because small means fast.
   - Instead: use a model with the same tokenizer and vocabulary and a high accept rate, usually from the same family. A fine-tuned draft that disagrees with the target gives mostly rejections.

## Practice questions

:::note Added for this site
These questions are written for this site. They are not part of the lecture.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Why can one target pass check five draft tokens?</summary>

- The target predicts a distribution at every input position in one pass.
- With the five draft tokens appended to the prompt, each of them has a position.
- So the pass gives p for all five at once.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A drafted token has p = 0.40 and q = 0.30. Is a coin needed?</summary>

- No. q is at most p, so the token is kept.
- The reject probability is 0.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> How many tokens does one round emit when all 4 drafted tokens are kept?</summary>

- Five.
- Four kept tokens, plus a bonus token from the target.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A drafted token has p = 0.20 and q = 0.80. What is the reject probability, and what happens if u = 0.70?</summary>

- Reject probability: 1 - 0.20 / 0.80 = 0.75.
- u = 0.70 is below 0.75, so the token is rejected.
- A replacement is drawn from the adjusted distribution.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> With p = (0.6, 0.3, 0.1) and q = (0.2, 0.5, 0.3), compute the adjusted distribution.</summary>

- max(0, p - q) is (0.4, 0, 0).
- Z = 0.4, so p' = (1, 0, 0).
- Both other words were over-promised by the draft, so the replacement is always the first word.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> With an accept rate of 0.8 and k = 5, how many target passes do 500 tokens need?</summary>

- Tokens per pass: (1 - 0.8^6) / (1 - 0.8) = 3.69.
- Passes: 500 / 3.69 = 135.5, about 136.
- That is 73 per cent fewer than 500.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Why can speculative decoding be slower than normal decoding?</summary>

- Each round costs one target pass plus k draft passes.
- If the accept rate is low, a round yields little more than one token.
- With a costly draft (c = 0.286) and alpha = 0.5 the time speed-up in the table is 0.81, below 1.
- The overhead of drafting is then larger than the saving.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Why is "keep the draft token when the target also ranks it first" not allowed?</summary>

- It changes the output distribution.
- In the simulation the target wanted 0.6, 0.2, 0.2 and the shortcut produced 0.92, 0.04, 0.04.
- The p / q coin is what makes the output follow the target.

</details>

## Go deeper

- Leviathan, Kalman and Matias, "Fast Inference from Transformers via Speculative Decoding", arXiv:2211.17192 (v1 30 Nov 2022, v2 18 May 2023), opened 5 Dec 2026. Abstract: samples faster without changing the distribution, reports 2x to 3x on T5-XXL.
- Google Research blog, "Looking back at speculative decoding" (6 Dec 2024), opened 5 Dec 2026. Says the original guarantee is an identical output distribution and that the method rests on inference being limited by memory bandwidth.
- The slide deck also lists the Gemma drafter announcement. It was not opened.

## Check yourself

- I can explain why a small model can propose tokens that a large model then checks in one pass.
- I can say why a forward pass gives a prediction at every position, and why normal decoding throws most of them away.
- I can apply the keep rule, the reject probability and the coin by hand.
- I can compute the adjusted distribution max(0, p - q) and normalise it.
- I can count the tokens one round gives, with a rejection and without.
- I can say why the draft needs the same tokenizer and vocabulary, and why a fine-tuned draft is a poor choice.

## Where to go next

- Next: [PagedAttention and FlashAttention](/docs/bits/llm-for-gen-ai/session-6/paged-flash), the slides on how the KV cache and attention are laid out in memory.
- Related: [Prefill, decode and the KV cache](/docs/bits/llm-for-gen-ai/session-6/kv-cache), the phases that speculative decoding builds on.
- Related: [Inference bottlenecks and GPU memory](/docs/bits/llm-for-gen-ai/session-6/bottlenecks), where the memory bandwidth problem comes from.
