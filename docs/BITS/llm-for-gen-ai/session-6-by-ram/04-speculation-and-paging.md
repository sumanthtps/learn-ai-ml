---
id: "bits-llm-ram-s6-speculation"
title: "Speculative decoding, from a comma to a corrected word"
sidebar_label: "4 · Speculative decoding"
sidebar_position: 4
slug: "/bits/llm-for-gen-ai/session-6-by-ram/speculation-and-paging"
description: "Follow the target, draft, acceptance coin and replacement draw, then work through the questions about real deployments."
tags: ["bits", "llm-inference"]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 6 · Prof. Prasad P. Ramanathan · 5 December 2026.

## Does it take a 70-billion-parameter model to predict a comma?

- Start with **“However”** at the beginning of a sentence. A comma is a plausible next token. Should predicting that comma cost a separate pass through a 70-billion-parameter model?
- Picture using a **cannon to fight a housefly**. A small mosquito bat could handle that job. The difficult part in language is that we do not know ahead of time which tokens will be easy. Let a small model **try** several and a large model **check** the attempt.
- Call the small one the **draft model** and the large one the **target model**. Both see the prefix that has been agreed so far. The draft produces a few more tokens. Suppose the target agrees with the first two and corrects the third. Keep the first two, append the correction, and give that new three-token continuation back to the draft.
- Think of the earlier **500-token** output. The target alone would make a separate next-token decision for each token. If a cheap draft can supply likely continuations, can one expensive pass check more than one decision?

:::warning

- The figures **50–65%** and **up to 67%** were given as examples of possible savings. The transcript supplies no benchmark setup or definition of the measured cost. A deployment needs its own latency measurements.

:::

## How can a target check in parallel when generation is sequential?

- Follow the draft on **“The cat sat on the”**. Start with **The**, predict **cat**. With **The cat**, predict **sat**. With **The cat sat**, predict **on**. With **The cat sat on**, predict **the**. Each draft step needs the token from the previous step.
- Now give the target the prompt and that proposed stretch together. All those input token IDs are known. Like prefill, the target can evaluate multiple positions in a forward pass. Its causal mask still allows a position to see only the preceding prefix and itself.
- Try a different prompt: **“The capital of France is”**. Imagine the draft proposes **Paris**, **.**, **Which**, **is**. Keep the probability the draft assigned to its chosen token at each position. The target now computes its own probabilities:
  - After **The capital of France is**, how likely is **Paris**?
  - After **The capital of France is Paris**, how likely is the **full stop**?
  - After the full stop, how likely is **Which**?
  - With **Which** included in the prefix, how likely is **is**?
- The target has enough input to produce all four rows together. The last row is valid only for the prefix containing **Which**. If the third proposal is later rejected, the fourth answer no longer answers the right question.
- What does **“match”** mean? For a first intuition, imagine greedy decoding. The draft could give **Paris** a probability of **0.44** and the target only **0.30**, yet rank Paris first in both vocabularies. Equal rankings do not require equal probabilities. When *sampling*, an extra rule decides whether to accept the draft. Ranking alone does not decide it.
- Read the cost claim precisely. Four positions can reuse the target weights within one verification pass. That can bring the **weight traffic** closer to one pass than four separate passes. There is still arithmetic for each position, and the draft took time to generate them.

<Infographic src="/img/bits-llm-ram-s6/verification.svg" alt="Four proposed continuations after the capital of France, each verified using its own causal prefix in a single target pass." caption="Read each row with only the prefix on its left. All four rows are available before the accept-or-reject walk begins." />

## How the biased coin decides what to keep

- At one position, call the proposed token `x`. Let `p(x)` be its probability under the **target** and `q(x)` its probability under the **draft**, both given the same prefix. The token was sampled from the draft, so its draft probability is positive.
- If `p(x) ≥ q(x)`, **accept**. In words: the draft proposes this token no more often than the target wants it, so none of its proposals need to be removed.
- If `p(x) < q(x)`, the draft proposes it too often. Keep the fraction `p(x)/q(x)` and reject the fraction `1-p(x)/q(x)`. In words: thin out just the extra proposals. This is the **biased coin toss**.
- Return to **Paris . Which is**. Suppose Paris and the full stop pass. At **Which**, the target assigns less probability than the draft. Toss the coin. If it says keep, move forward. If it says reject, a new token must take that position.
- Where can the replacement come from? For **every word** at that position, calculate `max(0,p-q)`. In words: keep only the target probability that the draft undersupplied. Divide each positive amount by their sum so that the resulting shares add up to one. Draw a replacement from those shares.

## Work the three proposed tokens after “The cat sat on”

- Begin with **The cat sat on** as the prompt. The draft proposes three tokens through three little passes. The target scores all three positions in one large pass. Walk the positions in order.
- **Position 1, “the”.** The draft gives it **0.50**. The target assigns it a higher probability. We need only that comparison to keep the word immediately. The agreed prefix becomes **The cat sat on the**.
- **Position 2, “mat”.** Now the draft gives **mat** a probability of **0.50** and the target gives it **0.30**. The draft proposes mat on half of all draws, but the target wants it on only three tenths.
  - Divide: `0.30/0.50 = 0.60`. In words: keep **60% of the mat proposals**.
  - Subtract from one: `1-0.60 = 0.40`. In words: reject **40%** of the mat proposals.
  - Generate a uniform draw `u` between zero and one. Using the rejection convention here, reject when `u < 0.40` and keep when `u ≥ 0.40`. In words: a draw of **0.25** falls inside the rejection interval. This time **mat is rejected**.

<Infographic src="/img/bits-llm-ram-s6/draft.svg" alt="The draft proposes three tokens and the target accepts the, rejects mat and discards the dependent third proposal." caption="At the second position, compare the draw 0.25 with the rejection threshold 0.40." />

- **Which word replaces mat?** Keep the prefix **The cat sat on the** fixed. Read one vocabulary entry at a time:
  - **floor**: target 0.50 minus draft 0.20 gives **0.30**. Keep all of it.
  - **mat**: target 0.30 minus draft 0.50 gives **−0.20**. Clip it to **0**.
  - **rug**: target 0.15 minus draft 0.30 gives **−0.15**. Clip it to **0**.
  - **lawn**: target 0.05 minus draft 0 gives **0.05**. Although the draft never proposed lawn, the target still owes it some probability.
- The positive differences sum to **0.35**. Divide floor’s 0.30 by 0.35 to get **6/7**, about **85.7%**. Divide lawn’s 0.05 by 0.35 to get **1/7**, about **14.3%**. Mat and rug each receive zero replacement probability.

<Infographic src="/img/bits-llm-ram-s6/residual.svg" alt="Positive target-minus-draft differences for floor and lawn turn into replacement probabilities of six sevenths and one seventh." caption="Follow lawn from a draft probability of zero to a nonzero replacement probability." />

:::note Correction

- **Draw** from the replacement distribution. Floor has the largest share, so it is a likely replacement and is the outcome in this example. Always taking the largest share would prevent lawn from ever being emitted here. That would change the target’s distribution.

:::

- **Position 3.** Once **floor** replaces **mat**, the draft’s third token belongs to a different sentence. Discard it even though its target scores have already been computed. Giving it a second vote would mix up two different prefixes.
- The agreed text is now **The cat sat on the floor**. Two tokens, **the floor**, came out of **three draft passes and one target pass**. The next draft starts after **floor**.
- The saving depends on whether the cheap passes plus verification take less time than generating the accepted output with the target alone. The exact sampling rule preserves the target’s probability distribution. Two random runs can still produce different sentences.

## If the target still scores the tokens, what work have we saved?

- **Is the large model acting as a judge?** In the narrow sense of checking a proposed continuation, yes. It produces next-token probabilities under each prefix. It does not read the whole answer and give it an essay grade.
- **Is the target’s forward pass skipped?** No. Those probabilities have to come from somewhere. The target still runs. The saving is in the number of *separate* large passes. The question about random numbers comes back after the examples about serving.
- **If the main model still performs the probability calculations, what does adding a draft buy?** It supplies the missing input positions in advance. Without them, the main model must finish one decision before starting the next. With them, more computation can run together and reuse weights. A user can receive several verified tokens after one target call.
- **So the draft still runs one token at a time?** Yes. Imagine the exaggerated 500-token draft to see the dependency clearly. Suppose the first **35** pass. Correct token **36**, discard everything after it and start the small model again with the corrected token. In a later round there might be another correction at **300**. Only the accepted prefix survives each check.
- Even **20** calls to an illustrative **1B** model can be cheap relative to many individual passes through a **70B** model. Parameter counts alone do not give the end-to-end saving. If most proposals fail early, the drafting and discarded work can outweigh the saving.

## Which model drafts, and how much does it write?

- **Do real systems do this, and which small model would a large one use?** Think of a hypothetical Qwen-family **70B** target with a **7B** draft. A related model is a natural candidate because it may propose similar continuations. A family label alone does not guarantee compatible tokens or a good acceptance rate. There is no basis here for assuming every hosted model uses this scheme.
- **Ask “What is a democracy?” and suppose the answer is 100 lines. Does the draft write all 100 before the target gets a turn?** The engine can work in chunks of *tokens*. It can verify and release the first accepted chunk while the rest of the answer is still unwritten.
- **Every 50 tokens? Every 100?** Both numbers illustrate a possible checking interval. The actual interval for that service was unknown. Shorter drafts cost less to throw away. Longer ones give the target more positions it might approve together.
- **If the small model has the same weights as before, why would it generate anything different after position 35?** Its *input* has changed. Up to 35 the prefix stays. The target supplies the correction at 36. Now the draft predicts 37 after that correction. In the cat example, continuing after **floor** is a different problem from continuing after **mat**.
- **Is one small model involved or are several connected in parallel?** Trace this particular algorithm with **one** draft model generating sequentially. Several positions undergo verification in parallel inside the target. Those are two different meanings of parallelism.
- **Would a 3B draft go with a 30B or a 35B target? How do we calculate the ratio?** The algorithm specifies no parameter-count ratio. A team might first train a capable 70B target, then consider an existing 1B model when deploying it to reduce waiting time. Check the model card and serving configuration for the actual pairing.
- **Is it trial and error for the person asking the question?** It is a deployment decision. A stable, accurate smaller model already widely used in the family is a reasonable candidate. The serving team still has to measure how often the target accepts its tokens and whether users get answers faster.

## Can a random number throw away a useful word?

- **Suppose the difference between two probabilities is 0.2. A random generator could return any number from zero to one. Could that reject a perfectly useful word?** Yes, an individual proposal can be plausible and still be rejected. The aim is the right frequency over many draws.
- Keep the two calculations apart. For **mat**, the difference is **0.50 − 0.30 = 0.20**. The rejection threshold is **0.20 / 0.50 = 0.40**. Rejected probability mass is measured across *all* draws, while 40% is measured among the draws that specifically proposed mat.
- Of 100 draws in expectation, the draft proposes mat 50 times. Keep 60% of those 50 and you obtain **30** mats. If you kept every plausible mat, you would get 50 when the target asked for 30.
- **Is this the same as setting temperature to zero for a greedy answer, or near 0.9 for a more varied one?** Temperature changes the distribution you ask to sample from. The verification coin preserves the chosen target distribution while using a draft. Changing the coin independently would alter the result.

:::warning

- A code snippet was shared in chat during this discussion. The Word transcript contains the mention but none of the code. The runnable examples in the study material are separate reproductions.

:::

## Is a draft model a mixture of experts?

- A **mixture of experts (MoE)** has a router within a model. For a token, it chooses a subset of parameter groups called experts. As an intuition, maths, an essay and medicine may activate different groups. Real routers learn these choices rather than receiving those subject labels.
- Speculative decoding asks a different question: can one model propose tokens that another can verify together? The single draft in the example need not route between different experts.
- **Could the draft model itself contain a mixture of experts?** Yes. Routing describes how it performs its internal computation. Drafting describes the role its output plays in the two-model procedure.
- A related example is **Gemma 4** and its **multi-token prediction** mechanism. The connection is proposing future tokens for verification. A dedicated prediction head need not look like a separately deployed small language model. The next topic changes what is being optimised: where the growing KV cache can fit.

## Where to go next

- Continue with [PagedAttention, the final draft correction and revision questions](/docs/bits/llm-for-gen-ai/session-6-by-ram/paged-attention).
