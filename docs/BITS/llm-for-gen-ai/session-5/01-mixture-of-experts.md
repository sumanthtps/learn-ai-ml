---
id: bits-llm-s5-moe
title: "Mixture of experts"
sidebar_label: "1 · Mixture of experts"
sidebar_position: 1
slug: /bits/llm-for-gen-ai/session-5/mixture-of-experts
description: "How a mixture-of-experts layer replaces one feed-forward network with many experts and a router, why only a few run per token, how load balancing keeps every expert trained, and why total parameters decide memory while active parameters decide compute."
tags: [bits, llm]
---

import MoeRoutingLab from '@site/src/components/viz/MoeRoutingLab';
import Infographic from '@site/src/components/Infographic';

:::note Source and status
This chapter follows class meeting 5 (28 Nov 2026) and the lecture slides, in the order of the class. Chapters 2 to 6 of this session continue with RoPE, inference, decoding and temperature.

- Model sizes were checked on 28 Nov 2026 against the model cards, the Mixtral paper and the gpt-oss announcement (listed under Go deeper). Anything not checked is marked.
- Beyond the class, I added the hand example, the load-collapse simulation, the lab exercises and the practice questions. Each is marked.
- The code was run (numpy 2.5.5). The lab was not opened in a browser for this chapter.
:::

**In one line.** A mixture-of-experts (MoE) layer replaces the one feed-forward network with many feed-forward networks and a router, so a model can hold hundreds of billions of parameters while each token uses only a few billion.

:::tip Before you start

- The two sub-layers of a transformer block and the feed-forward network ([Layer norm and feed-forward](/docs/bits/llm-for-gen-ai/session-4/layer-norm-and-feed-forward)).
- The gated feed-forward layer, SwiGLU ([Activations and gated FFN](/docs/bits/llm-for-gen-ai/session-4/activations-and-gated-ffn)).
- Softmax turns scores into probabilities that add up to 1.

Reading time: about 40 minutes. After this chapter you can:

- explain the difference between a dense and a sparse (MoE) layer, and what the router does;
- compute a top-1 and a top-2 weighted output by hand;
- say why load balancing is needed and what the auxiliary loss does;
- explain why a 671-billion-parameter model can run like a 37-billion one, and why it still needs the memory of 671 billion.

:::

## In 30 seconds

- Think of a hospital. A dense model is a hospital where every patient is seen by every doctor.
- An MoE model has many specialist doctors and a receptionist. The receptionist (the router) sends each patient to the two or three doctors who fit best.
- The hospital employs hundreds of doctors, so it has huge knowledge. Each patient costs only the time of a few.
- But all doctors must be in the building. That is the memory cost.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Dense model | Every token uses all feed-forward parameters | A 105B dense model uses 105B per token |
| Expert | One feed-forward network inside an MoE layer | 256 experts in one layer |
| Router (gate network) | A small network that scores each expert for each token | Linear layer, then softmax |
| Top-k routing | Keep only the k experts with the highest router probability | Top-2 keeps two of eight |
| Expert capacity | The most tokens one expert may take in a batch | 160 slots per expert |
| Auxiliary loss | An extra training penalty that punishes uneven expert use | Added to cross-entropy |
| Shared expert | An expert that every token always uses | 1 shared plus 8 routed |
| Total vs active parameters | All weights, against the weights used for one token | 671B total, 37B active |
| MXFP4 | A 4-bit floating-point format for storing weights | gpt-oss ships in it |

## Big picture

```mermaid
flowchart LR
  T["token vector<br/>after attention"] --> R["Router<br/>softmax over experts"]
  R -->|"top-k probabilities"| E1["Expert A"]
  R --> E2["Expert B"]
  R -. "not chosen" .-> E3["Expert C"]
  E1 -->|"x gate A"| S["Weighted sum"]
  E2 -->|"x gate B"| S
  S --> O["output vector<br/>(replaces the FFN output)"]
```

## The idea in plain words

- A dense layer is one feed-forward network used for every token.
- An MoE layer is many feed-forward networks (experts) plus a router.
- The router decides, per token and per layer, which few experts run.
- Their outputs are multiplied by the router probabilities and added.
- Training keeps the load spread over all experts with an extra loss.

## Worked example, step by step

- A router has scored four experts for one token.
- The probabilities are 0.50, 0.30, 0.15 and 0.05.
- Each expert returns a two-number vector: A gives (2, 0), B gives (0, 4), C gives (1, 1) and D gives (-3, 3).

1. **Top-1.** Keep expert A. Output = 0.50 x (2, 0) = (1.0, 0.0).
2. **Top-2.** Keep A and B. Output = 0.50 x (2, 0) + 0.30 x (0, 4) = (1.0, 0.0) + (0.0, 1.2) = (1.0, 1.2).
3. **Dense mixture (all four).** Output = (1.0, 0.0) + (0.0, 1.2) + 0.15 x (1, 1) + 0.05 x (-3, 3) = (1.0, 1.5).
4. **Work done.** Top-1 ran 1 of 4 experts, top-2 ran 2 of 4, the dense mixture ran 4 of 4.

In words: each chosen expert's answer is weighted by how strongly the router chose it, and the weighted answers are added.

:::note Added for this site
The numbers above are mine, not from the class. Some models rescale the kept gates so they add up to 1 again. With gates 0.50 and 0.30 that gives 0.625 and 0.375 and the top-2 output (1.25, 1.5). Whether to rescale is a design choice; the code below prints both.
:::

## Dense model and the MoE layer

- The other change in today's LLMs is the mixture-of-experts (MoE) variant. Not all LLMs are mixtures of experts, but many have an MoE version.
- A classical decoder is a **dense** model. Every token is processed by the transformer layers and uses all the feed-forward network parameters.
- The transformer layer has two sub-layers: attention and the feed-forward (MLP) network. Earlier parameter counts showed that the feed-forward network holds the most parameters.
- MoE aims to reduce the number of **active** parameters per token. That is the MoE layer.
- In a dense model the fully connected (feed-forward) network is used with all its parameters for every token.
- Example: for a 105-billion-parameter dense model, every token uses all 105 billion parameters. The majority of them sit in the feed-forward layers.
- The MoE layer replaces the one feed-forward network with **multiple feed-forward networks, called experts, and a router**. The router decides for each token where it is sent.
- So not every fully connected network is active for every token. Even when the model's capacity is very large, only a few experts run. That is how capacity becomes very large.
- Example: DeepSeek-V3 has 671 billion parameters. Per token only a few of its feed-forward (MLP) networks are active.
- That is a **sparse** model: for every token, not all parameters are active. Only a few experts are selected, and only their parameters take part in processing that token.
- That is the only difference between an LLM without MoE and an LLM with MoE layers.

<Infographic
  src="/img/bits-llm/s4-s32-1.png"
  alt="Left, a dense decoder block with layer norm, masked self-attention, add, layer norm, one feed-forward network and add. Right, a sparse decoder where the single feed-forward network is replaced by four feed-forward networks, each called an expert."
  caption="Compare the purple block at the bottom of each decoder: one network on the left, four experts on the right"
/>

- Each expert's feed-forward network could be a gated linear unit with Swish (SiLU). The design varies from LLM to LLM.

:::note Correction
The recording renders "671 billion" as "6671 billion". The figure is 671 billion (DeepSeek-V3 model card, checked 28 Nov 2026).
:::

## Why this idea: different experts, different patterns

- A feed-forward network captures non-linear patterns in the data. Attention captures context: the relationship between the current token and the past tokens.
- With separate experts, each expert can be trained to recognise certain patterns, hypothetically punctuation, verbs, conjunctions or numbers.
- If the token is about numbers, the expert trained on numbers is selected by the router. Each expert is a fully connected network.

<Infographic
  src="/img/bits-llm/s4-s33-1.png"
  alt="A sparse model reading the sentence What is 1 plus 1. Four expert groups are labelled Punctuation, Verbs, Conjunctions and Numbers. Only the Numbers group is activated and the answer is 2."
  caption="Neuron view: only the Numbers group lights up, the other three are not activated"
/>

<Infographic
  src="/img/bits-llm/s4-s33-2.png"
  alt="The same sparse model with the four experts drawn as small feed-forward networks. Only the Numbers expert is activated and the answer is 2."
  caption="Network view: four experts, each a feed-forward network, and only one runs. The labels are an illustration, not how real experts are assigned"
/>


:::note Correction
This picture is only an illustration for intuition. Experts are not designed or assigned by topic, and real experts do not specialise by human-readable labels. The Mixtral paper is reported to find that routing follows token and syntax patterns more than subject areas (not re-checked for this chapter). The next section says how the split really arises.
:::

- **Reader question: on what basis is the feed-forward network divided into many networks?**
  - It is not divided. The number of experts is a design choice: a model can have 256 experts.
  - During training, certain tokens come to prefer certain experts. That preference is what gets trained.
  - The topic labels (punctuation, numbers) are a hypothetical picture for understanding, not something a designer decides.

## Routing is per token and per layer

- Routing happens for each token and in each layer.
- Example: the question "What is 1 + 1?" and the next token to predict is "MoE". For that one token, a different set of experts is selected in each layer.
- So routing is **per token and per layer**. The experts of different layers are not related to each other.
- A transformer with 12 layers has an MoE layer in every decoder block. Each block has its own experts and its own router, trained along with the rest of the LLM.
- Reader question: is the 12-layer picture the whole model? Yes. The whole LLM has 12 decoder blocks, each a transformer block, and each has its own MoE layer with its own router.
- Small language models (SLMs) rarely have many experts. This remark was made in class and was not checked.

<Infographic
  src="/img/bits-llm/s4-s34-1.png"
  alt="Three passes of the prompt What is MoE. In each pass the token path goes through one expert in each of four layers. The chosen experts differ between passes."
  caption="Follow the purple boxes in each column: every pass takes a different path through the same experts"
/>

<Infographic
  src="/img/bits-llm/s4-s34-2.png"
  alt="The prompt What is 1 plus 1 passes through decoder blocks 1, 2, 3 up to 12. Each block has its own three experts and a different one is chosen in each block."
  caption="Each decoder block has its own experts: Expert 1, then 3, then 2, and so on down to block 12"
/>


```mermaid
flowchart TD
  subgraph L1["Layer 1"]
    R1["Router 1"] --> A1["Expert 3 chosen"]
  end
  subgraph L2["Layer 2"]
    R2["Router 2"] --> A2["Expert 7 chosen"]
  end
  subgraph L3["Layer 3"]
    R3["Router 3"] --> A3["Expert 1 chosen"]
  end
  L1 --> L2 --> L3
```

## The router

- The router is a **gate network**. It uses its own fully connected (feed-forward) network with **softmax** as the output layer.
- Question: what is the purpose of softmax here? It gives multi-class probabilities.
- The classes here are the experts. The router outputs, for each expert, the probability that the token should be processed by it.
- If the router chooses the expert with the highest probability, then that expert is selected and **its output is multiplied by its probability** before the final output is produced.
- One single feed-forward network is replaced by the MoE layer, and this is the architecture of the MoE layer.
- Reader question: why is the output multiplied by the probability?
  - It is not a skip connection. It is a multiplication of the fully connected network's output by the probability with which it was chosen.
  - The picture shows one expert. In practice several experts are selected, and each is weighted differently.
  - So the probability serves as the weight of that expert. This is the standard weighted-sum mechanism: it weights each expert's contribution to the token's processing.
- The router shown here is a very simple linear layer followed by softmax. Every LLM may use a slightly different router design. This is the standard one.

<Infographic
  src="/img/bits-llm/s4-s35-1.png"
  alt="An MoE layer. A router with a feed-forward network and a softmax gives probabilities 0.45, 0.19, 0.05 and 0.31 for four experts. Expert 1 is activated, the others are not, and its output is multiplied by 0.45."
  caption="Follow the dotted line: the chosen expert's output is scaled by its probability, 0.45"
/>

- The router is a fully connected network and it is **trained during training**, together with everything else.
  - Its objective is to select the appropriate experts for each token.
  - It is a complex design and not an easy network to train.

## Top-k routing

- Top-k routing is the common choice.
  - **Top-1:** choose one expert per token.
  - **Top-2:** choose two experts and combine their results in a weighted manner (weighted addition).
- That is why the expert's output is multiplied by its probability: the probability is the weight given to that expert.
- Reader question: how does the router choose the top 2 or top 8? The experts with the highest router probabilities are chosen.
- For one token with top-2 routing:
  1. Take the highest probability and multiply it by the output of the first expert.
  2. Take the second-highest probability and multiply it by the output of that expert.
  3. Add the two. The result is the processed (hidden) representation of the token.
- Reader question: if top-8 uses 8 experts, where is the gain? The trade-off:
  - Using only one expert may not capture all the patterns.
  - Using all 671 billion parameters for every token is the other extreme.
  - A few experts is a middle path. One expert may not capture the whole representation, so several are used, but not all 671 billion are needed.
- The idea is **not to reduce the parameter size**. The idea is to increase the representational capacity while reducing the parameters used for compute.

<Infographic
  src="/img/bits-llm/s4-s36-2.png"
  alt="Top-1 routing for two tokens, What and is. For What the router picks expert 1. For is it picks expert 2. Each chosen output is multiplied by its gate value."
  caption="Top-1: one expert per token, a different one for each token"
/>

<Infographic
  src="/img/bits-llm/s4-s36-1.png"
  alt="Top-2 routing for two tokens, What and is. For What the router picks experts 1 and 3. For is it picks experts 2 and 3. Each chosen output is multiplied by its gate value and the two are added."
  caption="Top-2: two experts per token, and expert 3 serves both tokens"
/>


| Choice | Experts used per token | Cost per token | Risk |
| --- | --- | --- | --- |
| Dense | all | highest | none, but slow |
| Top-1 | one | lowest | one expert may miss patterns |
| Top-k (2 to 8) | k | in between | needs balancing |

## How the router learns

- Reader question: the probability is multiplied into the output, so does it get corrected by itself in backpropagation? Not by itself. The probabilities are computed as the input times the router weights, passed through softmax.
- When the weights are corrected, the probabilities change automatically. The probability itself is not changed; the weights are.
- That is called **router learning**. At the end of training the router outputs the right probabilities, so the top-k experts chosen for a token are the right ones for it.
- Reader question: is multiplying by the probability pointless for top-1? One reading is that the multiplication lets the router learn through the output.
  - The design reason is more general: the model weights every expert's output by the value it carries for that token.
  - Even when one expert is chosen, it is not "fully the expert" for that token. Even with 8 experts, each contributes in a different way.
  - Weighting by probability is the original idea. The learning signal for the router is a direct benefit of it.

:::note Added for this site
In the first block below, the top-1 gate is 0.50, so the top-1 output is half the expert's raw output. The router receives gradient only through that multiplication, since choosing the top expert is a hard step with no gradient. This is the mechanism behind the router's learning. It is my explanation, not a statement from the class.
:::

## Expert capacity and load balancing

- During training the router may favour only a few experts. So **load balancing** is needed, by capping a limit.
- **Expert capacity:** if the first expert reaches its limit, the following tokens are processed by some other expert.
- If that one is also at its limit, it is even possible to skip the layer completely for that token.
- Different LLMs do load balancing in different ways.
- The aim is that one expert is not chosen again and again.

<Infographic
  src="/img/bits-llm/s4-s37-2.png"
  alt="Six tokens routed by a router with expert capacity 3. The first three go to expert 1, which is then full, so the last three go to expert 4."
  caption="Expert capacity = 3: once expert 1 has three tokens, the next tokens go to expert 4"
/>

<Infographic
  src="/img/bits-llm/s4-s37-1.png"
  alt="Six tokens routed by a router. Most go to expert 1 and expert 4. A seventh token, Summarize, finds experts 1 and 4 at capacity and is sent to the next layer."
  caption="The last token on the right is the overflow: both of its experts are full"
/>

- The mathematics is skipped in class. There is a reference link that explains the extra loss.
- The mechanism is an **auxiliary loss** added to the usual objective.
  - The usual objective for a transformer is the cross-entropy loss.
  - The auxiliary loss is added to it. It **adds a penalty when the router favours a few experts** and forwards all tokens to only those.
  - Training then also reduces the auxiliary loss, so the router learns to send tokens to the correct experts **and** to spread them across the experts.
- Reader question: what goes wrong if tokens are not spread?
  - Only the experts chosen in the forward pass have active parameters in the backward pass. Only those get optimised.
  - The other experts are never trained.
  - Spreading tokens means that, for some tokens or other, every expert's parameters are updated. That is the purpose of the auxiliary loss.

:::note Added for this site
A common form is the Switch-style balance term $N \sum_e f_e P_e$. Here $N$ is the number of experts, $f_e$ the share of token slots sent to expert $e$, and $P_e$ the mean router probability for $e$. It equals 1 when load is perfectly even and grows as load concentrates. In words: it is large when the experts that get many tokens are also the ones the router likes. The class gave no formula; this one is from the Switch Transformer paper and was not opened for this chapter.
:::

:::note Added for this site
DeepSeek-V3's model card says it uses an auxiliary-loss-free strategy for load balancing (checked 28 Nov 2026). The class describes the auxiliary-loss method, which is the classical one.
:::

## Dense MoE and sparse MoE

- Even within MoE there are dense and sparse designs.
- If for every token **all** experts are chosen and combined by their probabilities in a weighted sum, it is **dense MoE**.
- The more common design is **sparse MoE**: per token, only a few experts are selected.

<Infographic
  src="/img/bits-llm/s4-s38-1.png"
  alt="Two routers with three experts. On the left, dense MoE, all three experts run and are weighted. On the right, sparse MoE, expert 2 is greyed out and only experts 1 and 3 run."
  caption="Compare the middle expert: it runs on the left and sleeps on the right"
/>


## Total and active parameters in real models

- Example: **Qwen3-Next, 80 billion parameters.** It has 512 experts, 10 routed and 1 shared, and 3 billion active parameters.
- So the model has 80 billion parameters in total, and per token only 3 billion are active.
- Reader question: how does this help? It increases the representational capacity, so the model can serve diverse inputs and data.
- If every token had to be processed by all 671 billion parameters of DeepSeek-V3, the model would be very expensive computationally, and inference latency would be larger.
- DeepSeek-V3: 671 billion parameters in total, but **only 37 billion are active per inference step**. Per token only 37 billion parameters are computed, which gives the inference speed.
- It does this with **8 experts active per token** and **one shared expert**.

:::note Correction
The recording renders the Qwen3-Next expert count as "five and two". The Qwen3-Next-80B-A3B model card (checked 28 Nov 2026) says 512 experts, 10 activated per token and 1 shared expert, about 80B total and 3B active. The recording's "DeepSeek version three" is DeepSeek-V3, whose card says 671B total and 37B activated per token.
:::

### The shared expert

- Shared experts are **always active**.
- For every type of input there is some common knowledge that every token can share. That common knowledge should not have to be learned again by every expert, so one shared expert learns it.
- Example (only an example): for English text, the shared expert might learn common English grammar rules.
- **Routed experts** are small experts that learn different, non-linear patterns.
- DeepSeek-V3 has **256 routed experts plus 1 shared expert**, with top-8: per token the top 8 experts are selected.
- Model cards checked: DeepSeek-V3 `config.json` gives `n_routed_experts` 256, `n_shared_experts` 1, `num_experts_per_tok` 8.
- Models with a shared expert, as named in class: Kimi K2, Llama 4 and GLM 4.5. Models without one: Qwen 3, Mixtral and GPT-OSS.
- A shared expert is again a **design choice, not a requirement**.
- Llama 4 Maverick has 128 experts and chooses only the top one. Top-1 routing with one shared expert was common.
- Llama 4 is a big model and only 17 billion parameters are active.

:::note Correction
Confirmed on 28 Nov 2026: Llama 4 Maverick has 17B active, 128 experts and about 400B total (the card lists 402B in its size field); the card was not checked for the shared expert. Mixtral 8x7B has 8 experts, top-2, 47B total and 13B active (the Mixtral paper, arXiv 2401.04088). gpt-oss-120b has 117B total, 5.1B active, 128 experts with 4 active, and ships in MXFP4 (OpenAI announcement). Whether Kimi K2, GLM 4.5, Qwen 3 MoE and gpt-oss use a shared expert was not checked, and the Qwen3-Next card does list one shared expert, so "Qwen has no shared expert" holds at most for the earlier Qwen3 MoE models.
:::

:::warning Not confirmed
The spoken figure for the Llama 4 total capacity was not stated. The size of one expert, "8 billion" in the recording, is not a published figure. The code below computes one DeepSeek-V3 routed expert from the model's `config.json` instead.
:::

## Training and deployment: memory against compute

- During training, every token trains only a few experts. "Trained" means those parameters get updated in one pass of training.
- Training is done once by the model builders. But the model is then **used many times by many clients** and has to run on the client's hardware. The class returns to this in a later session.
- Mixtral has 47 billion parameters, so the whole model must sit in memory, but only 13 billion are active.
- To use DeepSeek-V3, the GPU memory must be enough to load the 671-billion-parameter model. But **compute is faster**, because each token uses only 37 billion.
- So the advantage is in **compute, not in memory** for MoE layers.
- The KV cache is explained in a later session.
- Very large models are trained and served in parallel. During inference each expert can be kept on one GPU. The serving engines handle this. The class does not go into detail.
- **Quantisation** (from QLoRA) reduces the precision of the weights.
- Example: the GPT-OSS open-weight model is released in the **MXFP4** format, a 4-bit floating-point precision. The 120-billion-parameter model then fits on a single 80 GB GPU. These tricks make such a model usable.

:::note Correction
The recording renders the GPU memory as "180 GB". The announcement for gpt-oss-120b says the model runs within 80 GB of memory (checked 28 Nov 2026).
:::

- MoE gives large capacity, but the model must fit in memory.
- Summary of advantages: capacity (representational capacity) grows with the total parameters, and the larger the model, the larger the capacity, but the compute requirement is lower.
- Disadvantages:
  - Training is very complex, because the architecture is complex.
  - Fine-tuning such a model is difficult.
- When 37 billion are active but the whole 671-billion model must be in memory, memory is still the bottleneck. There are pros and cons.
- Many models come in an MoE version and a non-MoE version. Knowing the architecture lets you decide, for your use case and infrastructure, which model to try.

| Benefit | Cost |
| --- | --- |
| Capacity grows with total parameters | All parameters must sit in memory |
| Compute follows the few active parameters | Training is complex and needs balancing |
| Different experts learn different patterns | Fine-tuning is harder |

## Reading the DeepSeek-V3 architecture

- The diagram of the DeepSeek-V3 architecture is a simplified redraw, as in Sebastian Raschka's blog posts, and not taken from the paper. The paper has the detailed architecture.
- By now almost every component of it has been covered.

<Infographic
  src="/img/bits-llm/s4-s39-1.png"
  alt="Architecture diagram of DeepSeek-V3 with 671 billion parameters: 61 blocks, RoPE inside attention, RMSNorm before each sub-layer, a router choosing among 256 routed experts plus one shared expert, and a SwiGLU expert with an intermediate width of 2048. Only 37 billion parameters are active per step."
  caption="Right half: the router, 256 feed-forward experts and the shared one. The first 3 blocks use a dense feed-forward layer"
/>


```mermaid
flowchart TD
  I["input tokens"] --> EMB["token embedding<br/>dimension 7168"]
  EMB --> B["61 transformer blocks"]
  B --> FN["final norm"]
  FN --> OUT["final output linear layer"]
  subgraph BLK["one block"]
    N1["RMS norm (pre-norm)"] --> ATT["multi-head latent attention<br/>RoPE inside"]
    ATT --> ADD1["skip connection"]
    ADD1 --> N2["RMS norm (pre-norm)"]
    N2 --> MOE["MoE layer<br/>router, 256 routed + 1 shared, top-8<br/>(first 3 blocks: dense FFN instead)"]
    MOE --> ADD2["skip connection"]
  end
```

- Input token, then a **token embedding layer** (classical). The embedding dimension varies from LLM to LLM; for DeepSeek-V3 it is **7168**.
- Then the transformer block, with **61** such layers.
- **The first three blocks use a dense fully connected network** with a larger hidden size instead of MoE. This is another design choice: not all layers have to be MoE layers. The remaining layers are MoE layers.
- Confirmed in the model's `config.json`: 61 hidden layers, `first_k_dense_replace` 3, hidden size 7168, dense feed-forward width 18432, expert feed-forward width 2048.
- **There is no positional embedding layer** between the token embedding and the transformer block. The model uses **RoPE**, a positional method built into the attention mechanism. The next chapter covers RoPE.
- The input RMS norm shows a **pre-norm** placement, and there is a skip connection.
- The attention is not classical self-attention. It is **multi-head latent attention**. There are many attention variants; a few are covered in sessions 6 and 7, so this block is left for later.
- Then the MoE layer, again with pre-norm, then a final norm and a final output linear layer.
- The MoE layer has 256 experts and a router. **Each expert is a gated feed-forward network.**
- The course does not take one LLM and walk through all of it. It covers the major components. With them, you can open any architecture and understand it: MoE, RoPE, RMS norm.
- LLMs are published at great speed, but the popular architectural components are the same. Now you can read an architecture and see what each component does and how.
- A summary table of open models with total parameters, active parameters and expert details is for general knowledge. The figures in it were not part of the class discussion.

## Total versus active, and which expert is chosen

- Reader question: what are total and active parameters?
  - **Total** is the capacity of the model.
  - **Active** varies from token to token. The **router decides**, and the router is trained during training.
- The router is a **separate network in each MoE layer**, and each router is trained.

## Code you can run

- The blocks use numpy 2.5.5 on CPU, with seeds and no downloads.
- They ran on 28 Nov 2026.
- Each takes under a second.

First, the worked example in code: the hand numbers, top-1, top-2, dense, and top-2 with the gates rescaled.

```python
import numpy as np

probs = np.array([0.50, 0.30, 0.15, 0.05])
outputs = np.array([[2.0, 0.0], [0.0, 4.0], [1.0, 1.0], [-3.0, 3.0]])

order = np.argsort(-probs)
for k in (1, 2):
    chosen = order[:k]
    y = (probs[chosen, None] * outputs[chosen]).sum(axis=0)
    print(f"top-{k}: experts {chosen.tolist()}, gates {probs[chosen].tolist()}, output {y.round(3).tolist()}")

dense = (probs[:, None] * outputs).sum(axis=0)
print("dense mixture, all 4 experts:", dense.round(3).tolist())

chosen = order[:2]
gates = probs[chosen] / probs[chosen].sum()
y = (gates[:, None] * outputs[chosen]).sum(axis=0)
print("top-2, gates renormalised:", gates.round(4).tolist(), y.round(3).tolist())
print("experts that ran per token: top-1 = 1 of 4, top-2 = 2 of 4, dense = 4 of 4")
```

Output:

```text
top-1: experts [0], gates [0.5], output [1.0, 0.0]
top-2: experts [0, 1], gates [0.5, 0.3], output [1.0, 1.2]
dense mixture, all 4 experts: [1.0, 1.5]
top-2, gates renormalised: [0.625, 0.375] [1.25, 1.5]
experts that ran per token: top-1 = 1 of 4, top-2 = 2 of 4, dense = 4 of 4
```

**Reading the output.**

- The values equal the hand numbers: (1.0, 0.0), (1.0, 1.2) and (1.0, 1.5).
- Top-2 is closer to the dense answer than top-1 is, at half the work of the dense mixture.
- Rescaled gates change the scale of the output, (1.25, 1.5), not the experts used.
- A wrong result would be a top-2 output equal to a top-1 output: it would mean the second expert was never added.

**Line by line.**

- `np.argsort(-probs)` lists experts from highest to lowest probability, so `order[:k]` is the top-k.
- `probs[chosen, None]` makes the gates a column so each multiplies its whole expert vector.

- Second, a seeded router over 1,024 tokens with 16 experts and top-2 routing.
- A "skew" gives some experts fixed favourites.
- This is the simulation the lab runs.

```python
import math
import numpy as np

def mulberry32(seed):
    state = [seed & 0xFFFFFFFF]
    def draw():
        state[0] = (state[0] + 0x6D2B79F5) & 0xFFFFFFFF
        t = state[0]
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0
    return draw

def simulate(n_experts, k, tokens, cf, skew, seed=7):
    draw = mulberry32(seed)
    def gauss():
        u1, u2 = max(draw(), 1e-12), draw()
        return math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
    bias = np.array([gauss() for _ in range(n_experts)])
    logits = np.array([[gauss() + skew * bias[e] for e in range(n_experts)] for _ in range(tokens)])
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    top = np.argsort(-logits, axis=1)[:, :k]
    counts = np.bincount(top.ravel(), minlength=n_experts)
    f = counts / (tokens * k)
    aux = n_experts * float((f * p.mean(axis=0)).sum())
    capacity = math.ceil(cf * tokens * k / n_experts)
    kept = np.minimum(counts, capacity)
    return aux, counts.max() / (tokens * k / n_experts), 1 - kept.sum() / (tokens * k), kept.sum() / (capacity * n_experts), capacity

print("skew  balance  busiest/avg  dropped  capacity used")
for skew in (0.0, 0.5, 1.0):
    a, b, dr, u, cap = simulate(16, 2, 1024, 1.25, skew)
    print(f"{skew:4.2f}  {a:7.4f}  {b:11.2f}  {dr:7.1%}  {u:13.1%}  (capacity {cap})")
print("skew 0.5, capacity factor sweep")
for cf in (1.0, 1.25, 2.0, 3.0):
    a, b, dr, u, cap = simulate(16, 2, 1024, cf, 0.5)
    print(f"cf {cf:4.2f}: dropped {dr:6.1%}, used {u:6.1%}")
print("skew 0.5, 64 experts")
a, b, dr, u, cap = simulate(64, 2, 1024, 1.25, 0.5)
print(f"balance {a:.4f} busiest {b:.2f} dropped {dr:.1%}")
print("top-1 and top-4 at skew 0.5, 16 experts")
for k in (1, 4):
    a, b, dr, u, cap = simulate(16, k, 1024, 1.25, 0.5)
    print(f"k {k}: balance {a:.4f} busiest {b:.2f} dropped {dr:.1%}")
```

Output:

```text
skew  balance  busiest/avg  dropped  capacity used
0.00   1.0019         1.10     0.0%          80.0%  (capacity 160)
0.50   1.5836         3.72    28.5%          57.2%  (capacity 160)
1.00   3.0397         6.05    50.5%          39.6%  (capacity 160)
skew 0.5, capacity factor sweep
cf 1.00: dropped  37.9%, used  62.1%
cf 1.25: dropped  28.5%, used  57.2%
cf 2.00: dropped  14.7%, used  42.7%
cf 3.00: dropped   4.5%, used  31.8%
skew 0.5, 64 experts
balance 1.7509 busiest 7.84 dropped 33.3%
top-1 and top-4 at skew 0.5, 16 experts
k 1: balance 1.6815 busiest 4.45 dropped 33.5%
k 4: balance 1.4468 busiest 2.74 dropped 22.3%
```

**Reading the output.**

- With no skew the router is nearly even. The balance term is 1.0019 (1.0 is perfect), the busiest expert has 1.10 times the average load and nothing is dropped.
- Capacity is 160 slots per expert (1.25 times an even share of 128). With an even router the experts use 80.0 per cent of it, which is exactly 1 / 1.25.
- With skew 0.5 the busiest expert gets 3.72 times its fair share. 28.5 per cent of token slots exceed capacity and are dropped, which is the "skip the layer" case of the class.
- Raising the capacity factor to 3.0 cuts drops to 4.5 per cent, but only 31.8 per cent of the reserved room is used. So more room costs wasted memory.
- Surprise: more experts made balance worse, not better (64 experts: busiest 7.84 times the average, 33.3 per cent dropped). With more experts each gets fewer tokens, so favourites matter more. Balancing matters more as the expert count grows.
- Top-4 balances better than top-1 at the same skew (busiest 2.74 against 4.45 times), because a token's second to fourth choices spread over more experts.

**Line by line.**

- `mulberry32` is a small seeded generator, so the numbers repeat exactly and match the lab.
- `skew * bias[e]` gives every expert a fixed advantage for every token, which is how a router develops favourites.
- `kept = np.minimum(counts, capacity)` is the capacity rule: whatever an expert receives beyond its room is dropped.
- `aux` is the balance term $N \sum_e f_e P_e$ from the note above.

Third, why the auxiliary loss is needed: a toy router that is rewarded for sending tokens to experts that are already good, with and without the balance term.

```python
import numpy as np

E, K, T, STEPS = 8, 2, 512, 400
LR, GROWTH = 0.5, 0.05

def run(alpha, seed=0):
    rng = np.random.default_rng(seed)
    bias = np.zeros(E)
    skill = np.ones(E)
    skill[0] = 1.1
    history = []
    for step in range(STEPS):
        logits = bias[None, :] + rng.standard_normal((T, E))
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        top = np.argsort(-logits, axis=1)[:, :K]
        f = np.bincount(top.ravel(), minlength=E) / (T * K)
        history.append(f)
        skill += GROWTH * f * E
        P = p.mean(axis=0)
        g_task = (P * skill) - P * (P * skill).sum()
        g_aux = E * P * (f - (f * P).sum())
        bias += LR * (g_task - alpha * g_aux)
    return np.array(history)

print("an even share is", 1 / E, "per expert; the most one expert can hold with top-2 is", 1 / K)
for alpha in (0.0, 1.0, 5.0):
    h = run(alpha)
    over = np.nonzero(h[:, 0] > 0.4)[0]
    first = int(over[0]) if len(over) else None
    print(f"alpha {alpha:3.1f}: expert 0 share at steps 0, 100, 200, 399 = {[round(float(h[i, 0]), 3) for i in (0, 100, 200, 399)]}, first step above 0.4: {first}")
    print(f"          quietest expert at step 399: {h[399].min():.3f}, all shares: {np.round(h[399], 3).tolist()}")
```

Output:

```text
an even share is 0.125 per expert; the most one expert can hold with top-2 is 0.5
alpha 0.0: expert 0 share at steps 0, 100, 200, 399 = [0.131, 0.5, 0.5, 0.5], first step above 0.4: 48
          quietest expert at step 399: 0.053, all shares: [0.5, 0.071, 0.075, 0.083, 0.067, 0.072, 0.078, 0.053]
alpha 1.0: expert 0 share at steps 0, 100, 200, 399 = [0.131, 0.43, 0.5, 0.5], first step above 0.4: 98
          quietest expert at step 399: 0.060, all shares: [0.5, 0.067, 0.077, 0.082, 0.066, 0.073, 0.074, 0.06]
alpha 5.0: expert 0 share at steps 0, 100, 200, 399 = [0.131, 0.136, 0.144, 0.224], first step above 0.4: None
          quietest expert at step 399: 0.098, all shares: [0.224, 0.108, 0.115, 0.124, 0.1, 0.109, 0.122, 0.098]
```

**Reading the output.**

- Without the balance term (`alpha` 0) expert 0 starts with a 10 per cent head start. By step 48 it holds more than 40 per cent of all slots and from step 100 it sits at 0.5, the most it can hold with top-2: it is in every token's top two.
- This is load collapse. The expert is picked because it is good, and it is good because it is picked. The other seven share the second slot and each gets about 7 per cent.
- A weak balance term (`alpha` 1.0) only delays it. Collapse starts at step 98 instead of 48 and ends in the same place.
- A strong one (`alpha` 5.0) holds the experts together: the busiest ends at 0.224 and the quietest at 0.098, against an even 0.125. It is still rising at the end, so the balance is not perfect.

:::warning What this does not show
This is a toy. The router has one bias per expert and no input, "skill" is a number that grows with use, and I chose the step size and `alpha` by trial. It shows the feedback loop and that the balance term breaks it. It does not show the right `alpha` for a real model, and in real models a large `alpha` can hurt quality, which is why newer designs look for other balancing methods.
:::

**Line by line.**

- `logits = bias + noise` makes each token's scores the shared expert bias plus its own random part.
- `skill += GROWTH * f * E` is the feedback: experts that receive more tokens become better.
- `g_task` is the gradient of the expected skill under the softmax. It pushes bias towards good experts.
- `g_aux` is the gradient of $N \sum_e f_e P_e$ with the shares $f$ held fixed. It pushes bias away from experts that are already busy.
- `bias += LR * (g_task - alpha * g_aux)` is one step: gain from skill, minus the penalty.

Fourth, active against total parameters, and the DeepSeek-V3 numbers from its `config.json`.

```python
total_b, active_b = 47.0, 13.0
experts, top_k = 8, 2

expert_b = (total_b - active_b) / (experts - top_k)
shared_b = total_b - experts * expert_b
print(f"one expert: ({total_b} - {active_b}) / ({experts} - {top_k}) = {expert_b:.2f} B")
print(f"shared part: {total_b} - {experts} x {expert_b:.2f} = {shared_b:.2f} B")
print(f"check active: {shared_b:.2f} + {top_k} x {expert_b:.2f} = {shared_b + top_k * expert_b:.2f} B")

designs = [("Mixtral 8x7B", 47, 13), ("Llama 4 Maverick", 400, 17), ("DeepSeek-V3", 671, 37),
           ("gpt-oss-120b", 117, 5.1), ("Qwen3-Next-80B-A3B", 80, 3)]
for name, t, a in designs:
    print(f"{name:<19} total {t:>4} B, active {a:>5} B, active share {a / t:5.1%}, compute saving {t / a:5.1f}x")

for name, params in [("DeepSeek-V3", 671e9), ("gpt-oss-120b", 117e9)]:
    for bits in (16, 8, 4):
        print(f"{name} weights at {bits:>2} bits: {params * bits / 8 / 1e9:7.1f} GB")

d_model, d_moe, layers, dense_layers, routed, shared, top = 7168, 2048, 61, 3, 256, 1, 8
one_expert = 3 * d_model * d_moe
moe_layers = layers - dense_layers
per_expert_all_layers = one_expert * moe_layers
print(f"one expert in one layer: 3 x {d_model} x {d_moe} = {one_expert / 1e6:.1f} M")
print(f"one expert slot across {moe_layers} MoE layers: {per_expert_all_layers / 1e9:.2f} B")
print(f"all {routed} routed experts: {routed * per_expert_all_layers / 1e9:.0f} B of 671 B")
print(f"experts used per token: {top} routed + {shared} shared = {(top + shared) * per_expert_all_layers / 1e9:.1f} B of the 37 B active")
```

Output:

```text
one expert: (47.0 - 13.0) / (8 - 2) = 5.67 B
shared part: 47.0 - 8 x 5.67 = 1.67 B
check active: 1.67 + 2 x 5.67 = 13.00 B
Mixtral 8x7B        total   47 B, active    13 B, active share 27.7%, compute saving   3.6x
Llama 4 Maverick    total  400 B, active    17 B, active share  4.2%, compute saving  23.5x
DeepSeek-V3         total  671 B, active    37 B, active share  5.5%, compute saving  18.1x
gpt-oss-120b        total  117 B, active   5.1 B, active share  4.4%, compute saving  22.9x
Qwen3-Next-80B-A3B  total   80 B, active     3 B, active share  3.8%, compute saving  26.7x
DeepSeek-V3 weights at 16 bits:  1342.0 GB
DeepSeek-V3 weights at  8 bits:   671.0 GB
DeepSeek-V3 weights at  4 bits:   335.5 GB
gpt-oss-120b weights at 16 bits:   234.0 GB
gpt-oss-120b weights at  8 bits:   117.0 GB
gpt-oss-120b weights at  4 bits:    58.5 GB
one expert in one layer: 3 x 7168 x 2048 = 44.0 M
one expert slot across 58 MoE layers: 2.55 B
all 256 routed experts: 654 B of 671 B
experts used per token: 8 routed + 1 shared = 23.0 B of the 37 B active
```

**Reading the output.**

- Mixtral's published 47B and 13B fix one expert at 5.67B and the shared part (attention, embeddings) at 1.67B. So "8 x 7B = 56B" is wrong: attention is shared.
- Active share runs from 27.7 per cent (Mixtral, Dec 2023 design) to under 6 per cent for the newer designs. "Compute saving" is total over active and is rough, since attention is dense.
- At 4 bits gpt-oss-120b needs 58.5 GB of weights, the only row below 80 GB. This is why MXFP4 matters. Real files are a little larger than the bit count suggests, and the table ignores the KV cache and other memory.
- DeepSeek-V3: 256 routed experts hold about 654B of the 671B. The 9 experts a token uses (8 routed plus 1 shared) account for about 23.0B of the 37B active. The rest is attention, the three dense layers, embeddings and the routers (not itemised).

**Line by line.**

- `(total_b - active_b) / (experts - top_k)` subtracts the two totals: only the 6 unused experts differ.
- `3 * d_model * d_moe` assumes the gated feed-forward layer has three matrices (SwiGLU), as in the earlier chapter. The class says only that each expert is a gated feed-forward network.
- `layers - dense_layers` is 58, because the first three blocks have a dense feed-forward layer.

## Try it yourself: the routing lab

The lab runs the second block's simulation with every setting exposed. Its defaults (16 experts, top 2, 1,024 tokens, capacity factor 1.25, skew 0.5) reproduce the printed row: balance term 1.5836, busiest expert 3.72 times the average, 28.5 per cent dropped, 57.2 per cent of capacity used.

<MoeRoutingLab />

**What each control does.**

- **experts** is the number of experts in the layer.
- **experts per token (top-k)** is how many experts each token uses.
- **tokens** is the number of tokens in the batch.
- **capacity factor** sets the room per expert, as a multiple of an even share.
- **router skew** gives experts fixed favourites. 0 is a router with no favourites.
- The dashed line is capacity, the dotted line is the even share, and the second colour marks slots an expert drops.

**Try it yourself.**

1. Set **router skew** to 0. The balance term falls to 1.0019, the busiest expert is 1.10 times the average, nothing is dropped and 80.0 per cent of capacity is used. Why: with no favourites the experts share the load, and a capacity of 1.25 times an even share is 80 per cent full.
2. Go back to skew 0.5 and move **capacity factor** to 3.00. Drops fall from 28.5 to 4.5 per cent, but capacity used falls from 57.2 to 31.8 per cent. Why: more room stops the drops but leaves most reserved slots empty, which wastes memory and compute.
3. Set **experts** to 64 with the other defaults. The balance term rises to 1.7509, the busiest expert to 7.84 times the average and 33.3 per cent of slots are dropped. Why: each expert gets fewer tokens, so favourites matter more.

## Common mistakes

1. **Thinking MoE makes the model smaller.** It feels right because fewer parameters run. The idea is more capacity at a lower compute cost, not a smaller model. All experts must still be in memory. Quote both numbers: 671B total and 37B active.
2. **Reading the expert labels literally.** "Punctuation expert" or "numbers expert" looks convincing. It is a picture for intuition. Real experts specialise by token and syntax patterns, which nobody assigns.
3. **Calling the probability multiplication a skip connection.** Both look like an extra path. The router probability is a weight on the expert's output and the only route by which the router receives a learning signal. A skip connection adds the input back.
4. **Believing the router needs no balancing.** A router left alone favours a few experts and the rest are never trained. Add a balance penalty, or a capacity limit, or both.
5. **Assuming the same experts are used in every layer.** Each layer has its own router and its own experts. Expert 3 in layer 1 has nothing to do with expert 3 in layer 2.

## Practice questions

:::note Added for this site
These questions were written for this site. They were not set in class, and the recording had no quiz.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Which sub-layer does an MoE layer replace, and which stays dense?</summary>

- The feed-forward network is replaced by many experts and a router.
- The attention sub-layer stays as it was.
- The feed-forward network is replaced because it holds most of the parameters.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A model has 80B total parameters and 3B active. What does each number decide?</summary>

The total (80B) is the capacity and decides how much memory is needed to hold the model. The active number (3B) is what one token uses, so it decides the compute and the speed per token.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A router gives four experts 0.5, 0.3, 0.15 and 0.05. Expert outputs are (2, 0), (0, 4), (1, 1) and (-3, 3). What is the top-2 output?</summary>

- Take the two largest probabilities, 0.5 and 0.3.
- The output is 0.5 x (2, 0) + 0.3 x (0, 4) = (1.0, 1.2).
- If the gates were rescaled to sum 1 (0.625 and 0.375) the output would be (1.25, 1.5).

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why does the router in each layer need its own training, and why is routing per token and per layer?</summary>

- Each layer sees a different representation of the token, so the best experts differ from layer to layer.
- The experts of different layers are unrelated networks, so every layer has its own router, trained with the rest of the model.
- Different tokens also need different experts.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> What happens to an expert that the router rarely chooses?</summary>

- Only experts chosen in the forward pass have active parameters in the backward pass, so only they are updated.
- A rarely chosen expert learns little, and the router has even less reason to choose it.
- The auxiliary loss penalises this and makes the router spread tokens.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> The collapse run had `alpha` 1.0 and the expert still took over, only later. What does that tell you about setting the balance weight?</summary>

- A weak balance term delays collapse but does not stop the feedback (the expert is chosen because it is good, and good because it is chosen).
- A strong one holds the load even, but in a real model too strong a term can trade away quality.
- So the weight must be tuned against the task loss.
- This is a toy result and not a rule for real models.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> You have one 80 GB GPU. Can you run DeepSeek-V3 if its compute is only 37B per token?</summary>

- No.
- Compute follows the active parameters, but memory follows the total.
- Even at 4 bits the weights are about 335 GB.
- You need several GPUs, or a smaller model such as a quantised gpt-oss-120b (about 58.5 GB at 4 bits).

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Why is "Mixtral = 8 x 7B = 56B" wrong, given 47B total?</summary>

- Only the feed-forward layers are repeated in each expert.
- Attention and embeddings are shared by all experts.
- With 47B total and 13B active, one expert is (47 - 13) / 6 = 5.67B and the shared part is 1.67B.

</details>

## Go deeper

Opened and read on 28 Nov 2026:

- DeepSeek-V3 model card and `config.json` (Hugging Face, deepseek-ai/DeepSeek-V3): 671B total, 37B active, 256 routed and 1 shared expert, 8 per token, 61 layers, first 3 dense.
- Qwen3-Next-80B-A3B-Instruct model card (Hugging Face, Qwen): about 80B total, 3B active, 512 experts, 10 activated, 1 shared.
- Llama 4 Maverick model card (Hugging Face, meta-llama): 17B active, 128 experts, about 400B total.
- Mixtral of Experts, arXiv 2401.04088: 8 experts, 2 per token, 47B total, 13B active.
- Introducing gpt-oss (OpenAI): 117B total, 5.1B active, 128 experts, 4 active, MXFP4, within 80 GB.

Named in class and not opened: Sebastian Raschka's architecture diagrams and blog, and the reference with the mathematics of the auxiliary loss.

## Check yourself

- I can say what a dense layer and an MoE layer replace and keep.
- I can compute a top-1 and a top-2 weighted output from router probabilities.
- I can explain why the router's probability is multiplied into the expert output.
- I can say what expert capacity and the auxiliary loss do, and what goes wrong without them.
- I can explain total against active parameters, and why MoE saves compute but not memory.
- I can read the DeepSeek-V3 block diagram: embedding, 61 blocks, three dense, RoPE inside attention, router with 256 routed and 1 shared expert.

## Where to go next

- Next: [RoPE, rotary position embedding](/docs/bits/llm-for-gen-ai/session-5/rope), which explains why the DeepSeek-V3 diagram has no positional embedding layer.
- Related: [Activations and gated FFN](/docs/bits/llm-for-gen-ai/session-4/activations-and-gated-ffn), whose gated layer is each expert here.
