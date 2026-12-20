---
id: bits-api-s8-cognitive
title: "AI and cognitive services: AI, ML and generative AI, use cases, three generations, pre-trained against fine-tuned models, and cloud cognitive services"
sidebar_label: "1 · AI and cognitive services"
sidebar_position: 1
slug: /bits/api-driven-cloud-architecture/session-8/ai-and-cognitive-services
description: "The session 8 deck in order, first part: AI, ML and generative AI, four business objectives, the three generations of machine learning, pre-trained against fine-tuned models, and cloud cognitive services consumed over REST or an SDK."
tags: [bits, api, cognitive-services, pre-trained, fine-tuning]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** You no longer have to train a model to use AI: cloud providers and model hubs sell trained models as APIs, and your job is the application logic around them.

:::tip Before you start
- [Generations and transfer learning](/docs/bits/api-driven-cloud-architecture/session-7/generations-transfer-transformers) from session 7, where the three generations were first drawn.
- Reading time about 35 minutes, plus 5 minutes for the code.
- After this chapter you can:
  - separate AI, machine learning, classification, prediction and generative AI;
  - say what changes between generation 1, 2 and 3, and what "pay per use" means;
  - choose between a pre-trained and a fine-tuned model;
  - explain what a cognitive service is and the two ways to call it (REST or SDK).
:::

:::note Source and status
- This chapter follows the class of 19 December 2026 (API Driven Cloud Native Solutions, contact session 8) and the deck "Lecture 8". **Headings are the slide titles, in deck order.**
- The code ran with Python 3.9, torch 2.2.2 and transformers 4.51.3. The models were downloaded at run time from the Hugging Face hub.
- No quiz was announced for this session. The practice questions are written for this site.
:::

## In 30 seconds

- A bank wants to read text off scanned invoices. In generation 1 it would collect and label thousands of invoices and train a model. Now it sends the image to a cloud service and gets the text back.
- Everyday example: you do not build a power station to switch on a lamp. You pay for the electricity you use.
- Analogy: a pre-trained model is a graduate with a general degree. A fine-tuned model is the same graduate after a short course in banking.
- Someone still had to train the model once. You avoid doing it yourself when a suitable one already exists.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Cognition | The mental process of gaining knowledge through thought, experience and the senses | Listening, seeing, understanding, remembering, deciding |
| Cognitive service | A ready-made AI capability behind a cloud API | Send an invoice image, get its text back |
| Pre-trained model | A model already trained on a very large, broad data set | Base BERT or base GPT |
| Fine-tuned model | A pre-trained model trained a little more on task data | BERT tuned on labelled banking complaints |
| Foundation model | A large pre-trained model that can be adapted to many tasks | The models behind generative AI |
| Inference | Using a trained model to predict on new data | Classify a new e-mail as spam |
| REST API | An interface used by sending HTTP requests and reading responses | A request body goes out, a response comes back |
| SDK | A language-specific library that wraps the API | A Python method call instead of a hand-built request |

## Contact session wise coverage

The deck opens with the coverage table for all sixteen sessions, in four groups. **This is session 8, the first of the cognitive AI group.**

<Infographic src="/img/bits-api/s8-coverage.png" alt="Table of contact sessions CS01 to CS16 with coverage, grouped as Basics, Data Science and ML, Cognitive AI and IoT" caption="CS08 starts the Cognitive AI group: NLP, computer vision and speech, then language models and RAG." />

| Session | Coverage | Group |
| --- | --- | --- |
| CS01 | API basics (OpenAPI, REST, gRPC, GraphQL) | Basics |
| CS02 | API basics and cloud native application | Basics |
| CS03 | Cloud native application | Basics |
| CS04 | Introduction to data science and machine learning, DataOps and MLOps | Data science and ML |
| CS05 | API driven cloud-native data pipeline | Data science and ML |
| CS06 | API-driven ML pipelines | Data science and ML |
| CS07 | Tools review, case study | Data science and ML |
| CS08 | Basic APIs for AI applications: NLP, CV, speech recognition | Cognitive AI |
| CS09 | Language models (LLMs) | Cognitive AI |
| CS10 and CS11 | RAG models | Cognitive AI |
| CS12 | Cloud native application deployment | Cognitive AI |
| CS13 | IoT and data analytics | IoT |
| CS14 | APIs for IoT and data analytics | IoT |
| CS15 | Serverless functions, case study | IoT |
| CS16 | Course review and discussion | |

## Agenda

1. AI and cognitive services. This is Part A: basic APIs for AI applications.
2. Hugging Face APIs.
3. Natural language processing APIs.
4. Computer vision APIs.
5. Speech recognition APIs.
6. Case study: API usage in AI applications.

These are different forms of human-like intelligence. NLP is for reading and understanding. Computer vision is for recognition. Speech recognition is for listening, and text to speech is for speaking. NLP also covers writing. Machine learning is for making predictions.

## AI and Cognitive Services

**Cognitive science** here means the part of AI that performs tasks tied to human cognition: recognising faces, understanding sentences, translating between languages, finding the emotion behind a piece of text, and turning speech into written words.

Rather than implementing each of these by hand, you reach them through **pre-built AI services**. That is the subject of this session.

## AI, ML and Generative AI

<Infographic src="/img/bits-api/s8-ai-ml-genai.png" alt="Nested definitions of artificial intelligence, machine learning, classification and predictive AI, and generative AI" caption="Read top to bottom: each box is a subset of the one above." />

- **Artificial intelligence** is a broad field: building machines that perform tasks tied to human intelligence. A plain AI system uses rule-based logic, such as if-then statements, or search algorithms. It does not learn from data.
- **Machine learning** is a subset of AI where machines learn patterns from data instead of relying on manually programmed rules. Think of a house price model or a spam detector. With thousands of e-mails labelled spam or not spam, the model can judge a new e-mail.
- **Classification AI** identifies the category an input belongs to. Is this image a cat or a fox? Is this review positive or negative? Is this transaction fraudulent or legitimate?
- **Predictive AI** uses historical data to predict unknown or future outcomes. Sales forecasting and demand forecasting are the examples.
- **Generative AI** generates new content (text, images, video, computer code) based on the patterns it learned in training.

This session focuses on generative AI, which is powered by large pre-trained models called **foundation models**. A foundation model is trained on a broad range of data sets and can be adapted to many downstream tasks. In short: generative AI creates new content, predictive AI predicts outcomes, and classification identifies categories.

## AI Use Cases

<Infographic src="/img/bits-api/s8-use-cases.png" alt="Grid of AI use cases grouped under four business objectives" caption="Four objectives: customer experience, human ingenuity, operations, new products." />

The deck groups use cases under four business objectives.

1. **Enhance customer experience.**
   - An AI-powered contact centre: support that handles queries automatically, through chatbots and virtual assistants that give conversational support.
   - Personalisation: an e-commerce site recommends products from your preferences. An online shopping platform recommends from your previous purchases.
   - Identity verification: checking a user's identity.
2. **Augment human ingenuity.** AI supports human capability: content generation, forecasting, code generation, report generation. Tools such as Copilot produce boilerplate or first-level code, which people then review and improve.
3. **Improve business operations.** AI automates and improves internal processes: document processing, fraud prevention, machine translation, visual inspection. A manufacturer can use computer vision to find defective products.
4. **New products and services.** Entirely new products that AI enables: an intelligent educational assistant, AI-powered robots, automated content creation platforms.

So AI is not restricted to prediction. It improves customer experience, employee productivity, operational efficiency and innovation.

## Three Generations of Machine Learning

| Generation | What it is | Effort for the developer | Algorithms |
| --- | --- | --- | --- |
| Gen 1: basic machine learning | Traditional ML | Collect and label data, choose an algorithm, train the model, measure performance | Linear regression, logistic regression, decision trees, random forest, SVM, naive Bayes |
| Gen 2: deep learning | Artificial neural networks with many layers that learn complex patterns. The emergence of big data and powerful GPUs made it practical | Re-train models with deep learning algorithms and measure performance | CNN, RNN, LSTM |
| Gen 3: transfer learning and transformers | Reuse existing pre-trained or fine-tuned models | Use APIs in applications on a pay-per-use basis. No model training required | BERT, GPT |

- In generation 1, take a detection model. You collect the data, label it, extract features, train a classifier and evaluate the accuracy. That is the whole ML life cycle.
- Generation 2 is mainly for complex tasks: image recognition, speech recognition, language processing.
- In generation 3, the models can be accessed through APIs or downloaded and run locally. Hugging Face provides sentiment analysis models you can use without training a new one. There are also cloud-hosted models, paid **per use**: you pay for the inference requests and the resources consumed.

:::note Correction
"Naive bias" in the recording is **naive Bayes**, a probability-based classifier from generation 1.
:::

**Generation 3 does not remove model training.** Someone has to train the model originally. The developer can avoid that step when a suitable pre-trained model already exists.

## Pre-Trained vs Fine-Tuned Models

The deck compares the two on six parameters.

| Parameter | Pre-trained model | Fine-tuned model |
| --- | --- | --- |
| Training data | Trained on large datasets, a large collection of text. It learns grammar, word relationships, contextual patterns and language structure | Trained on specific examples: a domain data set or a task data set |
| Purpose | General-purpose base model, general knowledge. The base versions of BERT and GPT are examples | Adapted for a specific task or domain |
| Efficiency | Computationally intensive and costly, on a large and broad data set | More efficient because it builds on the pre-trained model: shorter training time, lower cost, for specialised tasks |
| Performance | General | Can improve performance on a specific task and often outperform models trained from scratch, because it learns patterns specific to that task |
| Transfer learning | | Lets the model apply knowledge from one task to another, possibly unrelated, task |
| Interpretability | | Can make models more interpretable, which can help with debugging, by making the model's behaviour more relevant to the task |

Two examples from the class:

- A language model understands English, but you want to classify banking complaints. Instead of training another language model, **fine-tune** it with labelled complaints.
- A general language model reused for medical text classification is **transfer learning**. Fine-tuning is one technique for implementing transfer learning.

:::warning Interpretability is not guaranteed
Fine-tuning can improve interpretability and debugging, but it cannot guarantee that the model becomes more interpretable. It needs additional evaluation and other techniques.
:::

## Pre-Trained vs Fine-Tuned Models: the workflow diagram

<Infographic src="/img/bits-api/s8-pretrain-finetune.png" alt="Diagram of pretraining on a large text corpus, then supervised fine-tuning on task-specific labelled data to give a fine-tuned model" caption="Follow it from the bottom: corpus, self-supervised pre-training, pre-trained model, then supervised fine-tuning." />

The diagram shows the complete workflow, in six steps.

1. **Large text corpus.** A collection of text documents used for training. The model receives a huge amount of text.
2. **Self-supervised learning.** The model creates its targets from the data itself, with no human labelling every example. BERT learns by predicting masked words. GPT-style models learn by predicting the next token.
3. **Pre-trained language model.** After training, the model holds general knowledge of language patterns. This stage is very expensive: it needs large data sets, GPUs and time. In the diagram it is marked as highly resource intensive.
4. **Task-specific labelled data.** For sentiment, each product or service review is labelled positive, negative or neutral. Labelled data needed here is significantly lower than for pre-training.
5. **Supervised fine-tuning.** The pre-trained model gets additional training on those examples.
6. **Fine-tuned model.** For sentiment analysis, a model specialised for that task.

The point of the diagram: **fine-tuning needs far fewer resources than pre-training.**

## AI-based Cognitive Services

**Cognition** is the mental process of acquiring knowledge and understanding through thought, experience and the senses. Human cognitive abilities include listening, seeing, understanding, remembering and decision making.

**Cloud-based cognitive services** are a set of AI-powered APIs and tools from cloud platforms (Microsoft Azure, AWS, Google Cloud) that imitate some of these capabilities. They let developers add AI to applications without in-depth knowledge of AI or machine learning. They use cloud infrastructure to offer scalable, ready-to-use models and algorithms for tasks involving human-like cognitive abilities.

Example: a developer wants text from an invoice. Instead of building an OCR (optical character recognition) model, the developer sends the image to the cloud cognitive service. The service processes the image and returns the text. The models are ready to use, the architecture is scalable, and access is API based, so the developer focuses on the application logic and not on a complete AI system.

## Cognitive Services

Take Azure AI services as the example.

- A set of cloud-based APIs you can use in AI applications and data flows.
- They provide **pretrained models** ready to use. You provide no data and do no model training.
- The services are developed by the Microsoft AI and Research team and expose the latest deep learning algorithms.
- They are consumed over **HTTP REST interfaces**. A REST API lets an application talk to a service through HTTP requests: you send a request body and get a response.
- **SDKs** are available for many common application development frameworks. An SDK (software development kit) gives language-specific libraries that simplify the interaction with the API.

| | REST API | SDK |
| --- | --- | --- |
| How you call | HTTP requests built by hand, with endpoints and headers | A method call in your language, using its functions and classes |
| Language | Any | Specific to one programming language |
| Example | Construct the request and read the response | In Python, call the method directly |

Both routes reach the same cloud AI capabilities.

## Benefits

1. **Minimal development effort** for state-of-the-art AI services. You do not build complex AI algorithms from scratch.
2. **Predefined or custom algorithms.** Use the models directly, or customise or fine-tune where a service allows it, on top of pre-built libraries.
3. **Easy integration** into apps over HTTP REST. A web application, a mobile application or a data pipeline can all call the services.
4. **Accessibility.** Developers and data scientists of all skill levels, even with limited machine-learning experience, can add AI capabilities.

Together: faster development, managed infrastructure, and scalability.

## Types of Services

<Infographic src="/img/bits-api/s8-cognitive-types.png" alt="Table of Azure cognitive service types: Language, Speech, Computer Vision, Decision Services and Azure OpenAI Service" caption="Five types. Match each to the input it handles." />

| Service | What it does | Typical tasks |
| --- | --- | --- |
| Language | NLP features for understanding and analysing text | Sentiment analysis, language detection, entity recognition, translation |
| Speech | Spoken language | Speech to text, text to speech, speech translation, speaker recognition |
| Computer vision | Image and video recognition | Image recognition, face recognition, object detection |
| Decision services | NLP features that produce recommendations for informed, efficient decision making | Product recommendations |
| Azure OpenAI Service | REST API access to powerful OpenAI language models | Content generation, summarisation, question answering, text generation |

Cognitive services let AI capabilities be consumed as **reusable components**.

## Code you can run

The class used the Hugging Face `pipeline` call as its high-level API. Before the Hugging Face chapter, one run shows the generation 3 idea in practice: a **pre-trained, fine-tuned** model used with no training.

The block loads a sentiment model that was fine-tuned from a pre-trained DistilBERT, and classifies three sentences.

```python
from transformers import pipeline
import warnings
warnings.filterwarnings("ignore")

clf = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
for text in ["I love this movie!", "Worst experience ever.", "The film was fine, nothing special."]:
    r = clf(text)[0]
    print(f"{text!r:42} {r['label']:9} {r['score']:.4f}")

qa = pipeline("question-answering", model="distilbert/distilbert-base-uncased-distilled-squad")
context = "BITS Pilani was founded in Pilani, Rajasthan. The course API Driven Cloud Native Solutions has sixteen contact sessions."
for q in ["Where was BITS Pilani founded?", "How many contact sessions does the course have?"]:
    r = qa(question=q, context=context)
    print(f"{q:50} -> {r['answer']!r} score={r['score']:.4f} span={r['start']}:{r['end']}")
```

**Reading the output**

```text
'I love this movie!'                       POSITIVE  0.9999
'Worst experience ever.'                   NEGATIVE  0.9998
'The film was fine, nothing special.'      POSITIVE  0.5937
Where was BITS Pilani founded?                     -> 'Pilani, Rajasthan' score=0.7232 span=27:44
How many contact sessions does the course have?    -> 'sixteen' score=0.7977 span=95:102
```

- The first two sentences are strongly labelled (0.9999 and 0.9998). The third is the model hedging: POSITIVE at 0.5937 for "fine, nothing special". A score near 0.5 means the model is nearly undecided. Do not treat the label alone as a verdict.
- The question-answering lines show the same pattern with different models. The answer comes with a score and the character span `27:44` where it sits in the context.

**Line by line**

- `pipeline("sentiment-analysis", model=...)` downloads the model once, then runs it locally. No training happens.
- `clf(text)[0]` takes the first (only) result, a dictionary with `label` and `score`.
- The question-answering pipeline needs both the question and a context passage. It extracts the answer from the passage and does not invent one.

:::note Added for this site
The deck introduces these calls in the NLP chapter. They appear here so the generation 3 claim ("no model training required") is something you can run. The Hugging Face chapters explain the pipeline in full.
:::

## Common mistakes

- **"Generation 3 means nobody trains models."** It feels right because you never trained one. Someone did, at great cost. Say instead that you avoid training when a suitable pre-trained model exists.
- **"Fine-tuned means more interpretable."** It can help, but it is not guaranteed. Evaluate it.
- **"A confident label is a correct label."** The sentiment run shows a 0.5937 score. Look at the score.
- **"REST and SDK are different services."** They are two ways to call the same service.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Put linear regression, CNN and BERT into the three generations.</summary>

Linear regression is generation 1 (basic machine learning). CNN is generation 2 (deep learning). BERT is generation 3 (transfer learning and transformers).

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Give two differences between a pre-trained and a fine-tuned model.</summary>

A pre-trained model is trained on a large, broad data set, is general purpose, and is expensive to train. A fine-tuned model is trained on a small task or domain data set, is specialised, and trains faster and cheaper because it builds on the pre-trained one.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A team must read amounts from scanned invoices. Compare building an OCR model with calling a cognitive service.</summary>

Building needs labelled invoice images, training, GPUs and maintenance. Calling a cognitive service needs an HTTP request or SDK call: send the image, receive the text. The service has a ready model, scales on cloud infrastructure and is paid per use. The team writes only the application logic. Building is worth it only if the service cannot read their special invoice layout and customisation is not offered.

</details>

<details>
<summary><strong>Q4 (Stretch).</strong> Why does the deck say fine-tuning "builds on" pre-training and is more efficient? What does the diagram show about the data needed?</summary>

Pre-training is self-supervised on a huge unlabelled corpus and takes large compute. Fine-tuning starts from those learned weights, so it needs only a small set of labelled task examples and far less compute. The diagram marks the pre-training stage as highly resource intensive and the labelled data for fine-tuning as significantly lower.

</details>

## Go deeper

- The Azure architecture guide on cognitive services (technology choices), the source the deck cites. It was not re-opened for these notes.
- The AWS Innovate 2024 presentation the deck adapts for the AI, ML and generative AI figure and the use cases.

## Check yourself

- I can define AI, ML, classification, predictive and generative AI in one line each.
- I can name the three generations and one algorithm in each.
- I can say when to fine-tune and when to use a model as it is.
- I can name the five cognitive service types and call one by REST or by SDK.

## Where to go next

Next: [Hugging Face](/docs/bits/api-driven-cloud-architecture/session-8/hugging-face). Related: [generations and transfer learning](/docs/bits/api-driven-cloud-architecture/session-7/generations-transfer-transformers) from session 7.
