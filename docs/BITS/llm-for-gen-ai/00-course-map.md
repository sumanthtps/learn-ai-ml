---
id: bits-llm-course-map
title: "Large Language Models for Generative AI: course map"
sidebar_label: "0 · Course map"
sidebar_position: 0
slug: /bits/llm-for-gen-ai/course-map
description: "The module plan, evaluation scheme and chapter index for the BITS course AIMLCZG536, Large Language Models for Generative AI."
tags: [bits, llm]
---

> **Source:** BITS AIMLCZG536, course handout

**In one line.** This course teaches how large language models are built, trained, used and judged, working on text so that the ideas transfer to audio, video and multimodal models.

:::tip Before you start

- You should know neural networks, attention and the Transformer from a first deep-learning course. Module 3 revisits them.
- Reading time: about 5 minutes.
- After this page you can name the eleven modules, say which chapter on this site covers which module, and describe how the course is assessed.

:::

## Why text only

The course takes text as its only input. The fundamentals are the same for audio, video and multimodal models, so it is simplest to learn them once on text.

Three families of application start from text:

| Family | Text in, what out | Typical tool |
| --- | --- | --- |
| Generative modelling | Text | A decoder-only LLM (the focus of this course) |
| Embeddings | A vector | A small BERT-style encoder |
| Classification | A label | A BERT-style encoder with a classification head |

Around 2019 to 2021 the split was clean. GPT-style models generated text, BERT-style models produced embeddings, and BERT with a classification head did classification. Today an LLM can do all three by changing the prompt.

That does not mean it should. A lightweight BERT-based model is often cheaper and good enough. The application designer chooses by budget, infrastructure and objective. Machine learning went through the same phase: people used it to compute `2 + 2` until they noticed that a simple rule was just as good.

## Staying informed and getting help

Feedback is welcome throughout the course and again at the end. If something is not going well, email the instructor.

Check the announcements on the course portal (Takshila). Emails go to the WLP email address, which is easy to miss, but a portal announcement always stays. Announcements are not spam: they carry the dates and details for assignments, webinars and similar events.

Dates and deadlines for the webinars and assignments are posted there, and the webinar calendar is centralised. They are posted about a week after registration closes, because students who register late do not receive earlier announcements by email.

## The handout

The course page holds the handout and the lecture slides, which are normally uploaded one day before each class. All sections follow the same set of slides.

The handout (version 1.1) also holds a small glossary of NLP jargon for students who have not taken an NLP course. Most of those terms are taught anyway; the glossary is here as the [NLP primer](/docs/bits/llm-for-gen-ai/nlp-primer).

Part B of the handout gives the session-wise breakdown of topics.

## Module plan

The first class covers the foundations of language models: what a probabilistic language model is, then the building blocks of an LLM (tokenization strategies, token embeddings, positional encoding and the language modelling head) and the architecture of an LLM at a high level. By the end you know what an LLM is and what its components are.

| Module | Topic | Chapters on this site |
| --- | --- | --- |
| 1 | Foundations: language models, tokenization, embeddings, the LM head, the landscape | [NLP primer](/docs/bits/llm-for-gen-ai/nlp-primer), [Intro to LLMs](/docs/bits/llm-for-gen-ai/session-1/intro-to-llms), [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization), [Embeddings](/docs/bits/llm-for-gen-ai/session-1/embeddings), [LM head and context length](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length), [Session 1 questions](/docs/bits/llm-for-gen-ai/session-1/questions) |
| 2 | Language model pre-training and fine-tuning (about 3 hours) | [Pre-training objectives](/docs/bits/llm-for-gen-ai/session-2/pre-training-objectives), [Pre-training data](/docs/bits/llm-for-gen-ai/session-2/pre-training-data), [Scaling laws](/docs/bits/llm-for-gen-ai/session-2/scaling-laws), [Domain adaptation](/docs/bits/llm-for-gen-ai/session-2/domain-adaptation), [Recipes, costs and the base model](/docs/bits/llm-for-gen-ai/session-2/pre-training-recipes), [Session 2 questions](/docs/bits/llm-for-gen-ai/session-2/questions), [Fine-tuning types](/docs/bits/llm-for-gen-ai/session-3/fine-tuning-types), [Instruction fine-tuning](/docs/bits/llm-for-gen-ai/session-3/instruction-fine-tuning), [PEFT and adapters](/docs/bits/llm-for-gen-ai/session-3/peft-and-adapters), [LoRA](/docs/bits/llm-for-gen-ai/session-3/lora), [QLoRA and model merging](/docs/bits/llm-for-gen-ai/session-4/qlora-and-model-merging) |
| 3 | LLM architecture, including how modern models differ from the vanilla Transformer (about 3 hours) | [Attention and multi-head review](/docs/bits/llm-for-gen-ai/session-4/attention-and-multi-head-review), [LayerNorm and the feed-forward layer](/docs/bits/llm-for-gen-ai/session-4/layer-norm-and-feed-forward), [RMSNorm and norm placement](/docs/bits/llm-for-gen-ai/session-4/rms-norm-and-norm-placement), [Activations and gated feed-forward layers](/docs/bits/llm-for-gen-ai/session-4/activations-and-gated-ffn), [Mixture of experts](/docs/bits/llm-for-gen-ai/session-5/mixture-of-experts), [RoPE](/docs/bits/llm-for-gen-ai/session-5/rope), [Attention worked examples](/docs/bits/llm-for-gen-ai/session-5/attention-numerical-examples) |
| 4 | LLM inference fundamentals: using LLMs, sampling algorithms | Session 6 so far: [Decoding recap and temperature examples](/docs/bits/llm-for-gen-ai/session-6/decoding-recap). The rest of the module is not written yet. |
| 5 | Inference bottlenecks and optimisation (about 4 hours) | Session 6 so far: [Before you start](/docs/bits/llm-for-gen-ai/session-6/before-you-start), [Prefill, decode and the KV cache](/docs/bits/llm-for-gen-ai/session-6/kv-cache), [Inference bottlenecks and GPU memory](/docs/bits/llm-for-gen-ai/session-6/bottlenecks), [Speculative decoding](/docs/bits/llm-for-gen-ai/session-6/speculative-decoding), [PagedAttention and FlashAttention](/docs/bits/llm-for-gen-ai/session-6/paged-flash), [MQA, GQA, MLA, quantisation and distillation](/docs/bits/llm-for-gen-ai/session-6/attention-variants-compression), [Session 6 cheatsheet](/docs/bits/llm-for-gen-ai/session-6/cheatsheet). The rest of the module is not written yet. Prof. Ramanathan's classes: [Session 6 by Ram](/docs/bits/llm-for-gen-ai/session-6-by-ram/before-you-start), [Session 7 by Ram: FlashAttention, MQA, GQA, MLA, quantisation, distillation](/docs/bits/llm-for-gen-ai/session-7-by-ram/before-you-start) (cheatsheet: [Session 7](/docs/bits/llm-for-gen-ai/session-7-by-ram/cheatsheet)), and [Session 8 by Ram: mid-semester revision](/docs/bits/llm-for-gen-ai/session-8-by-ram/before-you-start) (cheatsheet: [Session 8](/docs/bits/llm-for-gen-ai/session-8-by-ram/cheatsheet)). |
| 6 | Preference alignment: RLHF, PPO, DPO | Not written yet |
| 7 | Prompt engineering and reasoning, with many hands-on demos (about 4 hours) | Not written yet |
| 8 | Retrieval-augmented language models, seen from the LLM-design side | Not written yet |
| 9 | LLM agents, agent memory, hybrid attention and Mamba | Not written yet |
| 10 | Evaluation: model against system, metrics | Not written yet |
| 11 | Safety and security: attacks and defences | Not written yet |

### Why the modules are in this order

Pre-training and fine-tuning is module 2, earlier than you might expect, because Assignment 1 is based on continued pre-training and fine-tuning, and the webinars are based on the same module.

Module 3 reviews the classical attention mechanism and the Transformer, which were first taught in the Deep Neural Networks course of the first semester. Review attention and the Transformer from that course before module 3 starts, and come prepared with questions. The module then covers the architecture components that current LLMs use. The frontier models of 2024 to 2026 differ from the vanilla Transformer.

Sessions 5 and 6 cover inference so far: session 5 has the generation and decoding chapters, and session 6 has the KV cache, the bottlenecks and the optimisation techniques.

Module 4 matters because few people build an LLM from scratch: it needs massive resources. A large part of the content is therefore about how to use an LLM first, and then how to use it effectively. Module 4 is about using LLMs. Module 5 covers the inference bottlenecks and how to optimise an LLM.

Modules 1 to 5 are the mid-semester syllabus. From module 6, preference alignment covers RLHF techniques such as the PPO and DPO algorithms in detail. Module 7 is prompt engineering and reasoning.

Modules 8 and 9 were changed slightly to reduce the overlap with the Conversational AI course, so that each course teaches something new.

- **Module 8, retrieval-augmented language models.** It gives an overview of the RAG pipeline so that you can build one, but teaches it from the LLM perspective: how LLM designs change, what self-RAG is, and how industry implements self-correcting RAG in the application layer. It does not go into chunking strategies or retrieval mechanisms such as dense and sparse retrieval.
- **Module 9, LLM agents.** It introduces what an agent is and how an LLM becomes one, then agent memory: the contextual (memory) problem, and how LLM architectures evolved to meet the needs of agentic AI. It includes some application demos.

If many students have not taken the Conversational AI course, the previous content can be restored. Only the RAG and agent modules changed, and only their perspective, not their presence. Both come after the mid-semester anyway.

Module 10 is evaluation: the difference between model evaluation and system evaluation (a system is your generative AI application), then metrics, as in machine learning and deep learning. Module 11 is safety and security: popular attacks, defence mechanisms and safety aspects.

The mid-semester examination covers modules 1 to 5. Two sessions have no fixed topic. Session 8 and session 16 have no topics, because there are five sections and every faculty member teaches at a different speed. They are for catching up on anything left over, for revision, or for any advanced topic you ask for. Session 16 is an open discussion session, and topics can be prepared on request.

Module 8 deliberately leaves out chunking strategies and dense or sparse retrieval, which belong to the Conversational AI course. If you want those, see the [conversational AI notes](/docs/bits/conversational-ai/course-map).

## Webinars and hands-on work

The first half of the course is not heavy on mathematics, but it is heavy on architecture. There is not enough time in class for much hands-on work, so the two webinars act as the lab sessions. Please attend both. They cover some lab exercises, taught by the lab faculty, and together they cover the hands-on experience you need for Assignment 1. Some topics are covered in the webinars and some in class. The first webinar also teaches how to use the remote lab described below.

## How the course is assessed

| Component | Details | Weight |
| --- | --- | --- |
| Assignments | Two group assignments (15 and 20 marks) | 35% |
| Mid-semester examination | Closed book | 30% |
| End-semester examination | Open book | 35% |

There are no quizzes. BITS exam directives do not make quizzes compulsory, and the two assignments are meant to feel like a mini project. A mini project worth only 20 marks would undersell that experience, so the marks go to the assignments instead of quizzes. A student who takes the assignments seriously gets a lot of hands-on experience and good marks. All the hands-on skills the assignments need are covered in the webinars or in class, so they should not be daunting. Assignment 1 covers continued pre-training and fine-tuning, so it depends on module 2. The skills it needs, such as running tokenizers and continuing the pre-training of an open model, are taught in two webinars on a remote GPU cluster.

### How the assignments work

- You take one training corpus (one data set) and clean it. The same data set carries forward from Assignment 1 to Assignment 2.
- There are two problem statements for each assignment, four topics in all, so you can choose the one that fits your focus or your work.
- The lab faculty share a Google Form for forming groups and choosing a problem statement, together with the problem statements. Assignments are then assigned on the portal.
- If you give no preference, problem statements are assigned at random, balanced across groups.
- The assignments are group work. The group size is 4, the standard size. By the third semester you know your colleagues well, so decide whom to work with.
- No compute credits or tokens are given for any course, so none are offered here.

### The examinations

Questions in the open-book examination are application and design style: for example, design an LLM for a given need and justify the choices. They come from the core ideas in the course material. Detailed findings from individual research papers, such as the stage-by-stage numbers of a single model, are background reading and not examined.

## The remote GPU lab

The assignments and practice use the BITS remote lab, and you get GPUs. The lab front end is Prayog Shala and the back end is Kubeflow. A detailed manual explains how to access the Kubeflow-based lab. Other courses run on other back ends, such as AWS or RunPod. This course runs on hardware the institute procured on its Hyderabad campus.

The cluster has 23 GPU cards of several types: L40S cards, A800 cards and RTX 6000 cards. The course material quotes 80 GB of video memory (VRAM) for the A800, 40 GB for the L40S and 96 GB for the RTX 6000. These sizes were not checked against the manufacturers' data sheets, so confirm them in the lab manual before you plan a run. When you create a notebook server or a pod in Kubeflow, you choose your GPU. The first webinar demonstrates the lab from the beginning.

Follow the steps in the manual thoroughly and you should not hit any issues. Setup is a one-time effort of about half an hour.

You get to experiment with open-source models that fit these GPUs. The servers are shared, so use them responsibly. Do not rush for the GPU in the last three days before an assignment deadline: any resource slows down when everyone uses it at once.

:::tip Avoid Google Colab
Avoid Google Colab for the course work. Once you start using the remote lab, the reason becomes clear.
:::

## Reading

| Source | Why |
| --- | --- |
| Jurafsky and Martin, *Speech and Language Processing* (3rd edition draft, January 2026) | The reference text for language models. The draft keeps changing. |
| Alammar and Grootendorst, *Hands-On Large Language Models* | Pictures and code for chapters 1 to 3 of the book match module 1. |
| Raschka, *Build a Large Language Model (From Scratch)* | Code for data preparation and training. |
| Raschka's magazine and blog | Summaries of current architectures. The field moves fast, so read it online instead of buying a printed book. |

:::note Added for this site
The module list, weights and examination style above come from the course handout. Dates and deadlines are announced on the course portal and are not repeated here.
:::

## Where to go next

- Next: [NLP primer](/docs/bits/llm-for-gen-ai/nlp-primer)
- Related: [Intro to LLMs](/docs/bits/llm-for-gen-ai/session-1/intro-to-llms)
