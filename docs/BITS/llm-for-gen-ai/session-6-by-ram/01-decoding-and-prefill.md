---
id: "bits-llm-ram-s6-decoding"
title: "From the next token to the first memory bottleneck"
sidebar_label: "1 · Decoding and prefill"
sidebar_position: 1
slug: "/bits/llm-for-gen-ai/session-6-by-ram/decoding-and-prefill"
description: "Follow the token loop, the thesaurus example, the apple prompt and the four-lane bridge."
tags: ["bits", "llm-inference"]
---

import Infographic from '@site/src/components/Infographic';

> **Source:** *Large Language Models for Generative AI (S1-26_AIMLCZG536)* · Session 6 · Prof. Prasad P. Ramanathan · 5 December 2026.

## Give it a prompt. Where does the second answer token come from?

- Begin with the prompt. The large language model (LLM) has an input sequence and produces a distribution over the next token. So far it can choose **one** token.
- Put the token it chose back into the input. The input to the second iteration is now the original prompt *plus that first answer token*. That is how the model gets a different question to answer on the second iteration: what comes after this longer sequence?
- Append the second token too. The third iteration uses the prompt and **both** tokens generated so far. Continue in the same way until a stopping condition. This way of feeding earlier outputs back as inputs is **autoregressive generation**.
- There are two decisions hiding inside the phrase “the model produces a word”. First it produces scores across a vocabulary. Then a rule chooses which token to emit. That second part is **decoding**. When the rule draws a token at random according to probabilities, we call it **sampling**.

## Greedy decoding and the thesaurus example

- Suppose one word has the highest probability. The simplest rule is to choose that word. This is **greedy decoding**.
- Now suppose a thesaurus lists another word with almost exactly the same meaning. Both would make perfectly good continuations. If the first word has even a slightly higher score, a greedy decoder picks it every time it reaches that same decision.
- Why would anyone mind getting the most likely word? Think of successive conversations with a person. Repeatedly encountering the same phrasing can make an otherwise correct exchange feel dull. There is value in allowing an alternative phrasing to appear occasionally.
- If one software agent is exchanging predictable messages with another, variety for its own sake may have little value. The human-facing example has a different aim: keep the exchange natural while still favouring sensible words.
- It is possible to choose a lower-probability word occasionally. If that word sends the answer in the wrong direction, a human might correct it. The decoder needs a more precise policy than “choose something else once in a while”. That is where top-k and top-p come in.

## Keep a fixed number, or keep enough probability?

- **Top-k:** sort the candidate tokens by probability. Instead of allowing only the first, keep the top three. Those three do not become equally likely. Keep their relative weights, rescale them to sum to one, and draw **one** token.
- **Why draw one?** The next iteration needs a token it can append. A numerical average of three vocabulary entries would not give that next input.
- **Top-p:** change the rule for admitting candidates. Start at the top of the sorted list and accumulate probability until the running total reaches the chosen level, for example **75%** or **80%**. Keep the token that takes the sum across the threshold.
- If two tokens carry enough mass, stop after two. If the distribution is more spread out, it may take three. The number of candidates can change from one generation step to the next even though the threshold stays the same.
- **Does a 75% cutoff mean each word must itself have a 75% chance?** Look at the *sum so far*. Two plausible words together can clear the threshold even if neither could clear it on its own. Sample from that retained set.
- Greedy, top-k and top-p all end in the same place: a token is chosen and fed back. That raises a different question. Regardless of *which* word wins, why is producing one more word expensive?

- The question now is **inference optimisation**: first distinguish prefill from decode, then work through KV caching, the hardware bottleneck, speculative decoding and paged attention. Knowing how to sample a word tells us which word wins. It does not yet tell us what it cost to produce it.

## Why inference efficiency matters after training

- Training creates a set of model weights. For a particular trained checkpoint, that cost has already been paid. Every user request then invokes the model again. A small cost per answer token is paid repeatedly throughout deployment.
- There is a familiar way to use the hardware efficiently in training. Think of the neurons in one layer. For the first output, multiply the input values by the first neuron's weights, sum them, and add its bias. Repeat with the second neuron's weights, then the third's.
- Written as separate loops this looks like many small jobs. Stack the weight rows into a matrix **W**, collect the inputs into a vector **x**, and collect the biases into **b**. Then **y = Wx + b**. In words: each row computes one output, and a single matrix multiplication expresses the work for the whole layer.
- The advantage of this **MatMul** operation is that many pieces of known input can be processed together. Training has the target sequence in hand. A GPU can work on many positions and many neurons at once.
- Why not do the entire answer that way during inference? The second answer token depends on which first token was chosen. At the very start, the input for that second choice does not exist. Matrix operations still run inside the model, but no larger matrix removes that dependency between successive choices.

## “Is apple a fruit?” The prompt phase and the generation phase

- Type the whole question **“Is apple a fruit?”** All its input tokens are available before the model answers. Processing that known prefix is called **prefill**.
- Within a layer, the model can form the representations for these prompt positions together. A causal mask restricts what each position can attend to. Parallel processing does not entitle the first position to information from its future.
- The last prompt position produces a distribution for the first answer token. Select one. From this point onwards the model is extending its own answer: this is **decode**, also called the token-generation phase.
- Feed that first choice back, generate the second, feed it back, and continue until the model emits an end token or meets another stopping condition. For one sequence, successive choices have to occur in order.
- **Which phase can occupy many processors at once?** Prefill often has enough prompt rows ready to keep them busy. In that regime the amount of arithmetic limits speed: **compute-bound**.
- **What changes during decode?** One new position needs the query, key and value projections. Its query must use information about preceding positions. Weights and earlier state live in memory, so the machine must bring the values to where the arithmetic happens, use them, and write back the state it will need again.
- Take the next generation step and the same journey happens again. For a single sequence on a large model, there can be plenty of arithmetic capacity available and too little data reaching it per second. That is **memory-bandwidth-bound** decode.

<Infographic src="/img/bits-llm-ram-s6/phases.svg" alt="The entire apple question enters prefill. Decode then processes the selected word using the saved prompt." caption="Pause at the second arrow. At that instant the first answer token is known, but the one after it is still undecided." />

## The four-lane highway and the two-lane bridge

- When you hear “an A100 with 80 GB”, the number describes the amount of GPU memory. An advertised capacity such as “24 GB” also tells you an amount of storage. Neither figure tells you how quickly a processor can be fed.

:::note Correction

- For a real **H200**, the published device-memory capacity is **141 GB**. The 24 GB figure illustrates a capacity, but it is not the specification for that card. [NVIDIA H200 specifications](https://www.nvidia.com/en-us/data-center/h200/)

:::

- A GPU has a large store for the model and a much smaller, faster working area near its cores. Data that sits in device memory still needs to reach the chip before the cores can use it to calculate the next-token scores.
- Picture a four-lane road that narrows to a two-lane bridge. A queue forms **before** the bridge, even if the road is four lanes wide again on the other bank. The wide sections cannot make cars cross the narrow section any faster.
- Translate the analogy back to inference. The device may have room for the weights and enough arithmetic units to process them. Yet if the weights and saved rows arrive slowly, those arithmetic units wait. That memory path is the bridge.
- There are now two places to look for savings. Can we avoid doing a calculation that has already been done? And what must we still read even after we save its result? The first place to look is the attention calculation for **“The dog bit”**.

## Where to go next

- Continue with [Inside the KV cache, one token at a time](/docs/bits/llm-for-gen-ai/session-6-by-ram/prefill-and-cache).
