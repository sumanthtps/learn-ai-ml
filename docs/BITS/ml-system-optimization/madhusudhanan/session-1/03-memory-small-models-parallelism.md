---
id: bits-mlsom-s1-memory-parallelism
title: "Memory, Small Models and Parallelism: What the Course Optimises"
sidebar_label: "3 · Memory, small models, parallelism"
sidebar_position: 3
slug: /bits/mlso-madhusudhanan/session-1/memory-small-models-parallelism
description: "Why a three-trillion-parameter model needs terabytes of GPU memory, how small models and routers help, why random forest, boosting, neural networks and k-means parallelise differently, what the engineer's role becomes, and the plan of the course."
tags: [bits, ml-system-optimization]
---

import MlsomMemoryFitLab from '@site/src/components/viz/MlsomMemoryFitLab';

**In one line.** Big models do not fit on one GPU and cost too much to run, so the work is to shrink models, spread algorithms across processors and keep the cost per token below the value the system creates.

:::note Source and status
- Class of Prof. Madhusudhanan B, 25 October 2026; the recording is a numbered session of its own on this site (the lecturer's own count may differ).
- Follows the recording from "back to the primary question" to the end, then deck slides 3 to 8 (course description, objectives, outcomes, modules) from Ses-1 2.pptx, by Praveenkumar Gopagoni. The class did not open those slides.
- Previous: [Tokens, embeddings and next-word prediction](/docs/bits/mlso-madhusudhanan/session-1/tokens-embeddings-llm). Next: [Time and space complexity, throughput and latency](/docs/bits/mlso-madhusudhanan/session-1/complexity-throughput-latency).
- See also: [Throughput and latency in the other set](/docs/bits/ml-system-optimization/session-1/throughput-and-latency).
- Code run with Python 3.12 and scikit-learn. The model sizes (3 trillion parameters, 30 billion) and GPU memory figures are as quoted in class and were not checked against a source.
- Assignment, group size and tool logistics given in class are not reproduced.
:::

:::tip Before you start
- You should know tokens and embeddings: see [Tokens, embeddings and next-word prediction](/docs/bits/mlso-madhusudhanan/session-1/tokens-embeddings-llm).
- You should know what a decision tree and a random forest are. General background.
- Reading time: about 40 minutes.
- After this chapter you can:
  - Work out how many GPUs it takes just to load a model and to hold its cache.
  - Say which of random forest, boosting, a neural network and k-means parallelise easily and why.
  - List the layers of the course and what it will cover.
:::

## In 30 seconds

- Everyday example: a library too big for one room. You need many rooms, or a shorter library with the same facts.
- Analogy: a router is a receptionist who sends each question to the right specialist instead of asking everyone.
- Memory is the first wall: weights and the per-user cache must sit in GPU memory.
- The second wall is order: some jobs split into independent pieces, others must run step by step.
- Cost per token decides whether any of it is used.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Parameters | The numbers a model has learned | 3 trillion |
| Virtual RAM (VRAM) | Memory on the GPU itself | 80 GB on an H100 |
| KV cache | Stored keys and values of earlier tokens, for faster access | 2 GB per user |
| Router | Picks which small model should answer | Finance, automotive, agriculture |
| Mixture of experts | A large model that routes inside itself | Only some experts run |
| Embarrassingly parallel | Pieces so independent that splitting is trivial | 1000 trees in a forest |
| Boosting | Each model learns from the error of the one before | Sequential |
| Quantisation | Storing numbers with fewer bits | Course topic |
| Frugal engineering | Getting results with limited hardware | Small models |

## Edge AI and cost per token

- Today we talk of edge AI: the TV, the refrigerator and the microwave oven are AI enabled.
- Question: how do I ensure my cost per token is lower?
- Lower cost per token means lower power consumption.
- Lower power consumption automatically means lower water and other scarce resources used.
- Can I build a system that recalls and reasons very well in a small model?
- Today a frontier model is about 3 trillion parameters (as quoted in class).
- First question: can the same quality of reasoning and recall be had from a 30 billion parameter model?

## Is AI only LLM?

- Second question: when we say AI, are we limiting ourselves to LLM only?
- Three years back, "AI" meant predictive modelling.
- An LLM is a generative system: it generates tokens.
- Predictive models can classify, cluster and find association rules.
- Those models were small. With LLMs the models are growing a lot.
- Looking at the whole AI system, the first challenge is memory.

## The memory challenge

- A 3 trillion parameter model requires 3 terabytes of virtual RAM.
- What is virtual RAM? The memory in a GPU, equivalent to the RAM of a CPU.
- What do current GPUs offer?
  - The H100, a very popular GPU, has about 80 GB.
  - 96 GB: a workstation Blackwell-class card.
  - B200: about 180 GB.
  - 141 GB is also quoted in class for the H100 line; the part name was unclear in the recording.
- Assume 100 GB per GPU to keep the arithmetic simple.
- 3,000 GB divided by 100 GB gives the number of systems needed just to load the model.
- Other parts also need memory. For inferencing there is the KV cache.
  - The key-value cache stores previously generated tokens in memory for faster access.
  - It occupies memory for every user.
  - Assume 2 GB of memory per user. With 100,000 users the challenge is clear.

:::note Correction
The recording says the loading needs "about 300 systems". The division gives 30, not 300: $3000\text{ GB}/100\text{ GB}=30$. The class figure of 300 would only hold at 10 GB per GPU. Also, 3 trillion parameters equal 3 TB only at one byte per parameter (8-bit storage). At two bytes (16-bit) the weights are 6 TB. The 80 GB against 96 GB mix-up in the room is a naming slip: H100 80 GB, Blackwell workstation card 96 GB.
:::

### Worked example by hand

1. Weights: $3\times10^{12}$ parameters at 1 byte each is $3\times10^{12}$ bytes $=3$ TB $=3000$ GB.
2. GPUs of 100 GB: $3000/100=30$.
3. Cache: $100{,}000$ users $\times2$ GB $=200{,}000$ GB $=200$ TB.
4. GPUs for the cache: $200{,}000/100=2000$.

$$
\text{GPUs}=\left\lceil\frac{\text{memory needed}}{\text{memory per GPU}}\right\rceil
$$

- In words: divide what you must store by what one GPU holds, and round up.
- **Failure case:** counting only the weights. The cache for many users is far larger than the weights.

## Code you can run: memory arithmetic

The block reproduces the hand numbers for several GPU sizes and shows what a 30 billion parameter model needs.

```python
import math
params = 3e12
for name, bytes_per in [("8-bit", 1), ("16-bit", 2)]:
    tb = params * bytes_per / 1e12
    print(name, "weights:", tb, "TB")
weights_gb = 3000
for gpu_gb in [80, 100, 141, 180]:
    print("GPU", gpu_gb, "GB ->", math.ceil(weights_gb / gpu_gb), "GPUs just for weights")
print("class figure 300 would need", weights_gb / 300, "GB per GPU")

users, kv_gb = 100_000, 2
kv_total_gb = users * kv_gb
print("KV cache for", users, "users at", kv_gb, "GB each:", kv_total_gb, "GB =", kv_total_gb / 1000, "TB")
print("extra GPUs of 100 GB:", kv_total_gb / 100)
print("30B model, 8-bit:", 30e9 / 1e9, "GB; 100x smaller than 3 TB:", weights_gb / 30)

small = {"finance": 30, "automotive": 30, "agriculture": 30}
print("three 30B specialists loaded:", sum(small.values()), "GB; one 3000 GB model:", weights_gb)
```

Output:

```text
8-bit weights: 3.0 TB
16-bit weights: 6.0 TB
GPU 80 GB -> 38 GPUs just for weights
GPU 100 GB -> 30 GPUs just for weights
GPU 141 GB -> 22 GPUs just for weights
GPU 180 GB -> 17 GPUs just for weights
class figure 300 would need 10.0 GB per GPU
KV cache for 100000 users at 2 GB each: 200000 GB = 200.0 TB
extra GPUs of 100 GB: 2000.0
30B model, 8-bit: 30.0 GB; 100x smaller than 3 TB: 100.0
three 30B specialists loaded: 90 GB; one 3000 GB model: 3000
```

**Reading the output**

- 3 trillion parameters is 3.0 TB at one byte and 6.0 TB at two bytes.
- 100 GB GPUs give 30; the 80 GB H100 gives 38 (3000/80 rounds up from 37.5).
- The class figure of 300 would need 10 GB per GPU, which is why it is a slip.
- The cache for 100,000 users is 200 TB and needs 2000 GPUs of 100 GB. This is bigger than the weights.
- A 30 billion parameter model needs 30 GB at 8 bits, which is 100 times smaller than 3000 GB and fits on one GPU.
- Three 30 GB specialists need 90 GB in total, still on a single GPU of 100 GB.

**Line by line**

- `math.ceil` rounds up because a fraction of a GPU cannot be bought.
- `params * bytes_per / 1e12` converts bytes to terabytes.

## Lab: memory fit

<MlsomMemoryFitLab />

**What each control does**

- Play steps the number of users up by 5,000 per step, to 100,000.
- Parameters (billions) sets the model size. The default 3000 is the 3-trillion model.
- Bytes per parameter sets storage precision. 1 is 8-bit, 2 is 16-bit, 0.5 is 4-bit.
- GPU memory sets the size of one GPU.
- Cache per user sets the KV cache for each user.

**Try it yourself**

1. Keep the defaults and press Play to the end (100,000 users). Weights 3000 GB need 30 GPUs. The cache is 200,000 GB and needs 2000 GPUs. The cache bar dwarfs the weights bar, the same as the printed result.
2. Set parameters to 30. Weights fall to 30 GB and fit on 1 GPU. Shrinking the model removes the weights problem but not the cache problem: the cache is still 2000 GPUs of 100 GB.
3. Set parameters back to 3000, GPU memory to 80 and bytes per parameter to 2. Weights become 6000 GB and need 75 GPUs. Halving the precision would bring it back to 3000 GB and 38 GPUs.

## Small language models, routers and mixture of experts

- The future is small language models.
- Routers handle several small language models.
- What is a router? It holds multiple small models: a financial specialist, an automotive specialist, an agriculture specialist.
- Based on the question asked, it routes to the right model.
- The same concept exists inside large language models, called a mixture of experts.
- **But:** to have a mixture of experts, the entire model must still be loaded.
- Hence: optimise the hardware.
- Optimise the LLM or the neural network. A convolutional neural network, for example: instead of 100 layers, can 50 layers do?
- Can I optimise the cost? The energy? The water consumption? The model size?
- That is what machine learning system optimisation talks about.
- How can I make the model smaller? What are the techniques behind it? These are the questions the course tries to answer.

## Parallelism and its choke points

- The course also looks at parallelism and how to optimise it.
- Take an algorithm running on one CPU. Can it be parallelised across 100 CPUs?
- What are the choke points?
  - The impact on memory.
  - The impact on compute.
- Space complexity and time complexity are what the course will try to understand (see [Time and space complexity, throughput and latency](/docs/bits/mlso-madhusudhanan/session-1/complexity-throughput-latency)).

## A random forest at one million users

- Everyone knows random forest. How do you make it respond very quickly?
- Take a random forest in a recommender system. You look for a product on a shopping site and get recommendations.
- The challenge is not the recommendation itself. It is 1 million simultaneous users, written in class as 10,00,000.
- The forest must give a prediction for each user's current activity.
- How does a random forest work? It is an ensemble of decision-tree learners.
- Scaling to what extent?

## When the bill is higher than the saving

- A simple question: an AI system is built that removes the need for most HR staff.
- Ten HR people can be cut to two.
- The eight people's salaries were about one lakh per month each, so the saving is 8 lakh per month.
- If the AI model costs 15 lakh per month, will you adopt AI? No.
- That is the biggest challenge: about 70 percent of AI applications are going to die because the cost per token and the cost to operate are extremely high.
- No organisation will adopt AI at that price. Today there is hype: a product that is "AI enabled" sells.
- But if the cost to adopt is extremely high, people will not adopt it.

### Worked example

1. Saving: $(10-2)\times1=8$ lakh per month.
2. Cost: 15 lakh per month.
3. Net: $8-15=-7$ lakh per month.
4. A negative net means the system is not adopted.

$$
\text{net}=\text{saving}-\text{AI cost}
$$

- In words: an AI system is worth buying only when what it saves is more than what it costs to run.

## Which algorithms parallelise

- Random forest is an ensemble of decision trees, perhaps 1000 of them.
- Start with the first tree. Use a mechanism such as bagging (or boosting) over the data set, as seen in other courses. The second model runs, then the third.
- If the CPU thread handles one task at a time, it handles the first tree, then the second, then the third, and so on.
- Can this be parallelised? Yes.
- This is called embarrassingly parallel: the data set exists, there are 1000 trees, run them in parallel and vote.

- What happens in a boosting technique?
  - The error of the first model is the input to the second model.
  - So each model must wait for the one before it.
- What happens in a neural network?
  - The output of the first layer is the input to the second layer.
  - The output of the second layer is the input to the third.
  - How can this be parallelised?
- Take the k-means algorithm, which finds optimal centroids. Can it be parallelised?
- Running sequentially is fine for toy applications.
- What happens with 1 trillion records you want to cluster? That is an optimisation problem.

### Code you can run: what parallelises and what does not

The block fits a forest with one and four workers, counts the critical path for 1000 trees on 100 workers, and prints the error each boosted tree starts from.

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

X, y = make_classification(n_samples=600, n_features=10, random_state=0)
a = RandomForestClassifier(n_estimators=40, random_state=1, n_jobs=1).fit(X, y)
b = RandomForestClassifier(n_estimators=40, random_state=1, n_jobs=4).fit(X, y)
print("forest predictions identical for 1 and 4 workers:", bool((a.predict(X) == b.predict(X)).all()))

trees, workers = 1000, 100
rounds_parallel = -(-trees // workers)
print("forest critical path (tree-fits):", rounds_parallel, "of", trees, "-> speedup", trees / rounds_parallel)

gb = GradientBoostingClassifier(n_estimators=5, random_state=0).fit(X, y)
resid = []
f = np.zeros(len(y)) + np.log(y.mean() / (1 - y.mean()))
for tree in gb.estimators_[:, 0]:
    p = 1 / (1 + np.exp(-f))
    resid.append(round(float(np.abs(y - p).mean()), 4))
    f = f + gb.learning_rate * tree.predict(X)
print("mean error that each next tree starts from:", resid)
print("boosting critical path:", trees, "of", trees, "-> speedup", 1.0)

layers = 100
print("neural net layers in a chain:", layers, "-> layer-level speedup", 1.0)
```

Output:

```text
forest predictions identical for 1 and 4 workers: True
forest critical path (tree-fits): 10 of 1000 -> speedup 100.0
mean error that each next tree starts from: [0.5, 0.4577, 0.4198, 0.3859, 0.3554]
boosting critical path: 1000 of 1000 -> speedup 1.0
neural net layers in a chain: 100 -> layer-level speedup 1.0
```

**Reading the output**

- The forest gives identical predictions with 1 or 4 workers: trees are independent, so splitting them changes nothing about the result.
- 1000 trees on 100 workers take 10 rounds of tree fitting, a speedup of 100 (ideal, ignoring the voting step).
- In boosting each tree starts from the error left by the previous ones: 0.5, 0.4577, 0.4198, 0.3859, 0.3554. Tree 2 cannot start until tree 1 has finished.
- The tree-level critical path of boosting is the whole 1000, so the speedup there is 1.0.
- A chain of 100 layers has the same shape: layer $k$ needs layer $k-1$. Parallelism there comes from elsewhere (for example splitting the data), a topic of later sessions.
- This is a count of dependencies, not a timing. Real timings depend on the machine and are not measured here.

**Line by line**

- `n_jobs` is the scikit-learn setting for the number of parallel workers.
- `-(-trees // workers)` is ceiling division without importing `math`.
- The loop re-computes the running prediction `f` after each tree, to show the error that tree $k+1$ is trained on.

## What machine learning system optimisation covers

- It looks at hardware optimisation, algorithm optimisation and process optimisation.
- Even with a single CPU: how can I parallelise it and speed up the system?
- It tries to understand:
  - Parallelisation of existing algorithms.
  - Optimisation of GPUs.
  - Optimisation of CPUs.
  - Time and space complexity. For this the course starts with the basics (see [Time and space complexity, throughput and latency](/docs/bits/mlso-madhusudhanan/session-1/complexity-throughput-latency)).

## The role of the engineer

- Back to the first question: what is the role of an AI engineer or a software engineer when Claude or ChatGPT can generate all the code and all the test cases, and run them?
- Asynchronous and synchronous systems come up in the course too.
- How do I reduce my compute cost? AI replacing humans:
  - Coding: maybe 60 to 70 percent of the humans.
  - Testing: maybe 30 to 40 percent.
  - Design: 20 to 30 percent, or whatever it is.
  - On average, maybe 50 percent of the current humans. Tech support 50, 60 or 70 percent.
  - The speaker does not believe the claim that software will be replaced entirely.
- Then what is the role of a software engineer or any engineer? The emphasis will be optimisation.
- Another answer from the room: architecting is the most important component.
- Domain knowledge matters: what is the problem you are trying to solve?
- When ChatGPT can generate the code, why should a bank come to you to build an anomaly detection solution?
  - For anomaly detection, the data becomes the most important component.
  - The problem statement becomes extremely important.
- Data security is covered in the course.
- What if you have your own GPT in your organisation? A small language model can be your own.
- Optimisation of the algorithm, the hardware and the system is what the course is about.
- Guardrails are one more important thing: AI ethics, governance and security, including privacy.

## Course content in class

- Look at CPUs: the architecture of a CPU, what parallelisation is, how it can be achieved.
- Understand GPUs. How do I make an algorithm parallel?
- Course mix: algorithm optimisation, hardware optimisation, process optimisation, and techniques such as compression and quantisation.
- It is about 15 to 16 sessions.
- The course is more theory than practice, with examples of how the theory helps in real life.
- Optimisation saves cost. The objective is to save cost, or to make things faster.
- India is among the countries adopting small language models in a big way. Three years back, people laughed when the speaker spoke about small language models.
- Machine learning system optimisation closely works with frugal engineering.
  - Cost per token and sparse or inadequate infrastructure make us optimise the algorithms.
  - That is the future, and where the jobs are.

### The pyramid of AI jobs

- Bottom of the pyramid, where a lot of people have jobs: data annotation, data translation, validation and testing.
- Middle of the pyramid: AI engineers who must understand the domain.
  - A banker or a lawyer can build an LLM solution.
  - So the work that remains is to take that solution to enterprise grade.
- Example: government officers are trained in AI so they understand the domain problem and, as domain experts, can build solutions.
- Engineers then do the optimisation and the security.
- That is how the future will be: roles come down in number but become more specialised.
- The course covers CPU optimisation, GPU optimisation, memory optimisation and algorithm optimisation.

## Expectations of the course

- The course is fluid. It is going to make you think.
- It is an advanced topic. In 16 sessions you do not become a master.
- At the end you will know what to ask ChatGPT, and given a problem statement you will understand how it is to be solved.
- Amdahl's law will come up.
- For GPU architecture the question is where the choke point is: the processing unit, the memory, or the network.
- Those are the three major components: compute, memory and bandwidth.
- Textbooks are scarce: there are two or three standard ones. At least 50 percent of the course covers things not in the textbooks and comes from experience.
- A good subject for translational research, not pure research.
- Small language models and quantisation will be discussed.
- The speaker will share experiences of where things failed and where they succeeded.

## Course description and modules (deck)

- Course description: equip students with knowledge of ML system optimisation through computational performance, scalability on modern hardware architectures (multi-core CPUs, GPUs, clusters), and trade-offs between performance and model quality.

| No | Course objective |
| --- | --- |
| CO1 | Understand ML system optimisation: computational efficiency, memory utilisation and algorithmic performance trade-offs |
| CO2 | Examine how ML algorithms scale across multi-core CPUs, GPUs and distributed clusters, and evaluate performance on each |
| CO3 | Design and implement ML workflows that use parallelism (data and model parallelism) and distributed computing frameworks to improve throughput and efficiency |
| CO4 | Assess the balance between performance (speed, memory, scalability) and model quality (accuracy, convergence stability, generalisation) |

- Learning outcomes: students will be able to
  - LO1: design and implement parallel and distributed ML algorithms on modern platforms.
  - LO2: optimise ML models for deployment on resource-constrained devices.
  - LO3: evaluate system-level performance trade-offs in ML pipelines.

| Module | Name | Sub-topics |
| --- | --- | --- |
| M1 | Foundations | Performance metrics and complexity analysis (time and space complexity, throughput, latency, speedup and Amdahl's law). Parallelisation paradigms (data-level, task-level, algorithm-specific). Modern hardware (multi-core CPUs, GPGPUs, GPU and CPU clusters, TPUs, emerging CPU cores, energy and AI cores, memory and bus architecture, resource management) |
| M2 | Distributed ML algorithms | Parallel ML: CNN, gradient descent and SGD, k-means, kNN, decision trees and random forests. Distributed training: data, model and pipeline parallelism, gradient checkpointing, mixed precision |
| M3 | Scale-out systems | ML platforms: parameter server, Spark MLlib, distributed TensorFlow and PyTorch. Distributed deep learning: decentralised SGD, all-reduce, asynchronous parallelism, large neural networks |
| M4 | Constrained systems | Model optimisation: compression, pruning (structured and unstructured), quantisation (post-training and quantisation-aware). Edge deployment: TensorFlow Lite, ONNX Runtime, knowledge distillation. Trade-offs: accuracy against latency, size against throughput, energy. ML system optimisation from the perspective of generative AI |

## Common mistakes

- **Counting only weights when sizing GPUs.**
  - Why it feels right: the model file is the obvious large item.
  - Do instead: add the KV cache for every user.
- **Assuming every algorithm splits like a random forest.**
  - Why it feels right: "ensemble" sounds parallel.
  - Do instead: check whether one step needs another step's output (boosting, layers).
- **Treating 3 TB as the size of any 3-trillion-parameter model.**
  - Why it feels right: the class used it.
  - Do instead: multiply by the bytes per parameter.
- **Believing the cheapest model wins.**
  - Why it feels right: lower cost per token.
  - Do instead: compare the saving to the running cost (net per month).

## Practice questions

:::note Added for this site
The recording had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Why is a random forest called embarrassingly parallel?</summary>

- Each tree trains on its own data sample and needs nothing from another tree.
- Run the trees at once and vote.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why can boosting not run its trees in parallel?</summary>

- The error of the first model is the input to the second.
- Each model waits for the one before it.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> How many 80 GB GPUs hold 3,000 GB of weights?</summary>

1. $3000/80=37.5$.
2. Round up: 38 GPUs.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A model has 70 billion parameters at 2 bytes each. How much memory do the weights need?</summary>

- $70\times10^{9}\times2=140\times10^{9}$ bytes $=140$ GB.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> An AI tool cuts 6 staff costing 1.5 lakh each per month and costs 8 lakh per month. Adopt it?</summary>

1. Saving: $6\times1.5=9$ lakh.
2. Net: $9-8=1$ lakh per month, positive.
3. Adopt, but with a thin margin: a price rise of 12.5 percent ($1/8$) would remove the saving.

</details>

## Go deeper

- Deck 1 (Ses-1 2.pptx), slides 3 to 8, for the course map above.
- Current GPU memory sizes and prices: check the vendor pages before relying on them. None was opened for this chapter.

## Check yourself

- I can compute the GPUs needed for a given model size and precision.
- I can sort random forest, boosting, a neural network and k-means into easy and hard to parallelise.
- I can name the four modules of the course.

## Where to go next

- Next: [Time and space complexity, throughput and latency](/docs/bits/mlso-madhusudhanan/session-1/complexity-throughput-latency), from the slides.
- Related, other set: [Speedup, Amdahl's Law and efficiency](/docs/bits/ml-system-optimization/session-1/speedup-amdahl-efficiency).
