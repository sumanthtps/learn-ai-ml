---
id: bits-api-s8-hugging-face
title: "Hugging Face: the hub, tasks, models, datasets, model cards and choosing a model"
sidebar_label: "2 · Hugging Face"
sidebar_position: 2
slug: /bits/api-driven-cloud-architecture/session-8/hugging-face
description: "The session 8 deck in order, second part: Kaggle against Hugging Face, the hub, inference against training, tasks, models, datasets, the workflow, model cards and how to choose a model."
tags: [bits, api, hugging-face, models, datasets]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Hugging Face is a hub of ready-made models and datasets: pick a task, pick a model, and either use it as it is (inference) or train it a little more (fine-tuning).

:::tip Before you start
- [AI and cognitive services](/docs/bits/api-driven-cloud-architecture/session-8/ai-and-cognitive-services) for pre-trained and fine-tuned models.
- Reading time about 45 minutes, plus 5 minutes for the code.
- After this chapter you can:
  - say what the Hub hosts and why Hugging Face belongs to generation 3;
  - tell training from inference, and show that inference leaves the model unchanged;
  - name the common tasks, model families and data sets;
  - read a model card and choose a model with a checklist.
:::

:::note Source and status
- Source: the class of 19 December 2026 and the deck "Lecture 8". **Headings are the slide titles, in deck order.**
- The code ran with Python 3.9, torch 2.2.2 and transformers 4.51.3.
- Timings depend on the machine and vary between runs. The parameter counts do not.
- The model-card example and the AWS figure are read from the deck. The model card on the Hub was not re-opened.
:::

## In 30 seconds

- You want English to Hindi translation. You do not collect sentence pairs or train anything. You search the hub, find a model, and call it.
- Everyday example: a library. You borrow a book someone else wrote.
- Analogy: a task is the question, a model is the person who answers, a dataset is the textbook they studied from.
- Fact from the run: DistilBERT has 66.4 million parameters, BERT base 109.5 million. The smaller model took 22.3 ms for a batch of 16 and the larger 43.8 ms on this machine.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Hub | Open platform hosting code, models and datasets | The place you search for a model |
| Task | The problem you want to solve | Sentiment analysis |
| Model | A trained system that performs a task | Fine-tuned DistilBERT |
| Dataset | A collection of examples for training, fine-tuning or testing | IMDB movie reviews |
| Inference | Applying a trained model to new data; parameters stay unchanged | Classify one new review |
| Training | Learning from data; parameters are updated | Fine-tune on complaints |
| Model card | Documentation page for a model | Intended use, data, limits |
| Validation set | Data used to assess performance while choosing settings | Compare two learning rates |

## HuggingFace

Hugging Face is the second part of the session: a machine learning platform, or ecosystem, that gives access to pre-trained models, data sets, and libraries and tools for building AI applications. You reach it through the website.

## Kaggle vs HuggingFace

| | Kaggle | Hugging Face |
| --- | --- | --- |
| Known for | A popular **dataset** store, machine learning competitions, notebooks and experimentation | A popular **dataset and model** store |
| Generation | Generation 1 ML and generation 2 deep learning | Generation 3 transformers |
| Why | You mainly use its data sets to train and evaluate your own models | It mainly holds pre-trained and fine-tuned models and data sets, an extensive transformer ecosystem |

This is only a comparison. Kaggle can also host models, and Hugging Face also supports model training.

## HuggingFace: the Hub

The Hugging Face **Hub** is an open source platform for hosting and sharing machine learning resources.

- **Git-based code repositories**, with discussions and pull requests for projects. Git is a version control system that tracks changes to files. Users keep different versions, collaborate, discuss issues and submit pull requests.
- **Models**, also with Git-based version control. A model repository holds trained model weights, configuration files, the tokeniser and documentation.
- **Datasets**, mainly text, images and audio. These hold the examples used for training, fine-tuning and evaluating.

The Hub lets researchers and developers share work so that others can reuse it. A model built by researchers or an organisation can be reused. For English to Hindi translation, search the hub for an existing model, with no data set collection and no training.

## HuggingFace APIs

Hugging Face APIs are cloud-based cognitive services, particularly in NLP, computer vision and speech recognition. It provides pre-trained models and APIs to build intelligent applications without training from scratch, **for inferencing purposes**.

**Inference** means applying an already trained model to new data.

| | Training | Inference |
| --- | --- | --- |
| What happens | The model learns from data | The model makes a prediction |
| Parameters | Updated | Unchanged |
| Produces | A trained model | A prediction |
| Resources | Large computing resources | Fewer resources |

There are two common ways to consume a Hugging Face model:

1. **Download** the model and run it with the `transformers` library.
2. Use **hosted inference**: an inference service reached through an API.

### Code you can run: inference leaves the model alone, training does not

The block fingerprints every weight, runs inference, fingerprints again, then does one training step and fingerprints a third time. It then compares two model sizes.

```python
import torch, hashlib, time, warnings
warnings.filterwarnings("ignore")
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModel

name = "distilbert-base-uncased-finetuned-sst-2-english"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name)

def fingerprint(m):
    h = hashlib.md5()
    for p in m.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:10]

batch = tok(["I love this movie!", "Worst experience ever."], return_tensors="pt", padding=True)
before = fingerprint(model)
model.eval()
with torch.no_grad():
    logits = model(**batch).logits
print("after inference  :", fingerprint(model), "same as before:", fingerprint(model) == before)
print("predicted labels :", [model.config.id2label[i] for i in logits.argmax(-1).tolist()])

model.train()
opt = torch.optim.SGD(model.parameters(), lr=1e-3)
loss = model(**batch, labels=torch.tensor([0, 1])).loss
loss.backward()
opt.step()
print("after one update :", fingerprint(model), "same as before:", fingerprint(model) == before)

for n in ["distilbert-base-uncased", "bert-base-uncased"]:
    m = AutoModel.from_pretrained(n).eval()
    t = AutoTokenizer.from_pretrained(n)
    x = t(["The animal did not cross the road because it was tired."] * 16, return_tensors="pt")
    with torch.no_grad():
        m(**x)
        start = time.perf_counter()
        for _ in range(5):
            m(**x)
    per = (time.perf_counter() - start) / 5
    print(f"{n:26} parameters={sum(p.numel() for p in m.parameters()) / 1e6:6.1f}M  batch of 16: {per * 1000:6.1f} ms")
```

**Reading the output**

```text
after inference  : 2b5e8060f8 same as before: True
predicted labels : ['POSITIVE', 'NEGATIVE']
after one update : bed40e73ce same as before: False
distilbert-base-uncased    parameters=  66.4M  batch of 16:   22.3 ms
bert-base-uncased          parameters= 109.5M  batch of 16:   43.8 ms
```

- The fingerprint after inference equals the one before: `True`. Inference did not change a single parameter. After one gradient step it differs: `False`. Training updates parameters. The fingerprint text itself will differ on your machine; the `True` and `False` will not.
- DistilBERT has 66.4 million parameters and BERT base 109.5 million, so DistilBERT is about 61% of the size. The timings (22.3 ms and 43.8 ms for a batch of 16 on this machine) vary from run to run, so quote the ratio loosely, not the milliseconds.

<Infographic src="/img/bits-api/s8-distilbert-vs-bert.png" alt="Two bar charts: DistilBERT has 66.4 million parameters against 109.5 for BERT base, and runs a batch of 16 in 22.3 against 43.8 milliseconds" caption="Same task family, smaller model: fewer parameters and less time." />

**Line by line**

- `model.eval()` and `torch.no_grad()` put the model in inference mode and skip gradient tracking.
- `loss.backward()` and `opt.step()` are the two calls that make this training. Without them the weights cannot change.
- The learning rate `1e-3` and one step are arbitrary: the point is only that parameters moved.
- The block makes one SGD step on two sentences. It is not a useful fine-tune.

## HuggingFace Key Terminologies: Task

A **task** is the specific machine learning or AI problem you want to solve. Each task is a different type of problem, often tied to a particular application. "Use AI" names no task. "Identify whether customer reviews are positive or negative" names one: **sentiment analysis**.

Two common tasks:

- **Text classification** assigns a predefined category to a piece of text. A worst-experience complaint is negative sentiment. "I love this product" is positive. Sentiment analysis and spam detection both belong here.
- **Named entity recognition (NER)** identifies and categorises entities in text: a person, an organisation, a location. In a sentence, a person's name gets the entity type person, an organisation name gets organisation, a place gets location. It is useful in document processing, information extraction, search engines and chatbots.

**The distinction:** text classification labels the text **as a whole**. NER labels particular words or spans **inside** the text.

<Infographic src="/img/bits-api/s8-ner-highlight.png" alt="A sentence with the entities Ankita Karmakar as person, BITS as organisation, Pilani and Rajasthan as places highlighted" caption="NER marks spans inside the sentence. Compare with a single label for the whole sentence." />

### Common tasks

| Task | Input to output |
| --- | --- |
| Text generation | A prompt to autocompleted text or a paragraph (for example GPT models) |
| Machine translation | "Good morning" to Hindi |
| Question answering | A context and a question to an answer (SQuAD-style) |
| Summarisation | A long document to a short summary of its important points |
| Image classification | A photograph of a cat to the animal name |
| Speech recognition | An audio recording to written text |
| Object detection | A street photograph to the cars, trees, animals and people in it |

Hugging Face has an extensive list of pre-built models for each of these tasks.

## Models

A **model** is a computational system that performs the selected task. Its learned parameters recognise patterns or generate output. Models are either:

1. **Pre-trained**: already trained on large data sets for common tasks (language modelling, text classification, translation).
2. **Fine-tuned**: adapted from a pre-trained model to a more specific task using a smaller domain-specific data set.

For a sentiment task, a base BERT gives a general-purpose representation. That general BERT is then fine-tuned on sentiment-labelled reviews, and it is then suited to predict sentiment directly.

The task says **what problem** you solve. The model says **which algorithm** solves it. Several models can do the same task and still differ in **accuracy, speed, size, memory requirement and language support**.

### Common model types

Hugging Face is known for **transformer** models. A transformer is a neural network architecture that uses **attention** to learn the relationship between tokens. In "the animal did not cross the road because it was tired", attention helps the model learn that "it" refers to the animal.

| Model | What it is | Used for |
| --- | --- | --- |
| BERT (Bidirectional Encoder Representations from Transformers) | Uses information from both directions of a sentence. For "bank" (river bank or ordinary bank) the context on both sides decides | Text classification, NER, extractive question answering |
| GPT (Generative Pre-trained Transformer) | Predicts the next token from the preceding tokens | Text generation and completion, conversation, code generation |
| T5 (Text-To-Text Transfer Transformer) | Frames every task as text in, text out | Translation, summarisation and other text tasks |
| DistilBERT | A smaller, faster BERT: fewer computing requirements while retaining useful performance | When speed and cost matter |
| RoBERTa | A BERT variant trained differently | Optimised BERT tasks |
| XLNet | A language modelling approach that learns contextual relationships | Variants of BERT-type tasks |
| ALBERT | A parameter-efficient BERT that shares parameters | Efficiency |

There are more models than this. The list is only the popular ones.

## Dataset

A **dataset** is a collection of examples used to train, fine-tune or evaluate models. A sentiment data set contains positive, negative or neutral reviews. The Hub offers datasets across many tasks and domains, reachable through the Hugging Face **Datasets** library.

Data sets are divided into three subsets:

| Subset | Used for |
| --- | --- |
| Training | Updating the model parameters |
| Validation | Assessing performance, for example while choosing model settings during development |
| Test | Evaluating the final performance on unseen examples |

## Features of Dataset

**Pre-defined datasets**

| Data set | What it holds | Used for |
| --- | --- | --- |
| SQuAD (Stanford Question Answering Dataset) | Passages, questions and answers | Training and evaluating question answering models |
| GLUE (General Language Understanding Evaluation) | A collection of NLP benchmark tasks | Evaluating language understanding: text classification, sentence similarity and more |
| IMDB | Movie reviews | Binary sentiment classification |
| COCO (Common Objects in Context) | Images with annotations (people, vehicles and so on) | Image classification and object detection, in computer vision |
| LibriSpeech | Audio recordings with transcriptions | Automatic speech recognition |

**Custom datasets.** You can upload and share your own data sets for fine-tuning models. A bank, for instance, can build a data set of customer reviews labelled by issue type.

## How Tasks, Models, and Datasets interact

<Infographic src="/img/bits-api/s8-task-model-dataset.png" alt="Three boxes: task defines what to achieve, model is the algorithm that performs it, dataset provides the data to learn from or be tested on" caption="Customer review analysis: task sentiment analysis, model fine-tuned DistilBERT, dataset IMDB or your own labelled reviews." />

- **Tasks** define what you want to achieve, such as text classification or translation.
- **Models** are the pre-trained or fine-tuned algorithms that perform the tasks.
- **Datasets** provide the training or evaluation data for models to learn from or be tested against.

For a customer review analysis application: the task is sentiment analysis, the model is a fine-tuned BERT or DistilBERT, and the data set is labelled customer reviews (or the IMDB reviews).

## Example Workflow

1. **Task selection.** Decide the problem, for example sentiment analysis.
2. **Model selection.** Pick a suitable pre-trained or fine-tuned model from the Hub, such as BERT fine-tuned for sentiment analysis.
3. **Dataset selection** (optional). Use a data set such as IMDB movie reviews to fine-tune or test the model.
4. **Training or inference.**
   - **Fine-tune** if the existing model does not perform well on your specific domain: train on the selected data set, evaluate, deploy.
   - **Inference** if the existing model already meets your requirements: give new input and receive a prediction.

A general sentiment model may work well for movie reviews. For a medical or financial domain it needs adaptation, which means fine-tuning.

## HuggingFace Model Card

A **model card** is a documentation page for a model on the Hub. It gives transparency about the model's performance, intended use cases, limitations and the data it was trained on, so developers, researchers and users can use it effectively and responsibly. It lists the model name, architecture, intended use, supported languages, metrics, performance and limitations.

## Sample HuggingFace Model Card

The deck's example is the model named `nlptown/bert-base-multilingual-uncased-sentiment`. Read the name in parts:

| Part | Meaning |
| --- | --- |
| `nlptown` | The publisher |
| `bert-base` | The base BERT architecture |
| `multilingual` | Supports several languages |
| `uncased` | Does not preserve capitalisation: capital or not, the text is processed the same |
| `sentiment` | Fine-tuned for sentiment analysis |

- **Description.** Fine-tuned for sentiment analysis on **product reviews** in six languages: English, Dutch, German, French, Spanish and Italian.
- **Intended use.** Predicts the sentiment of a review as a number of stars from 1 to 5. One is most negative (worst), five is most positive (excellent).
- **Training data.** Fine-tuned on multiple datasets in English, Dutch, German and the other languages.
- The model can be tried in the **Inference Provider** on the Hub and integrated into an application.

## Question

How do you select the appropriate model from Hugging Face, since there are so many tasks, models and datasets?

One answer given by a participant: try the current latest or best-performing model, but it also depends on the compute and resources you have. The answer back: on a high level it depends on your problem. **There is no universal best model.**

## Answer

There is no single solution. Follow a systematic approach.

<Infographic src="/img/bits-api/s8-model-selection.png" alt="Six-step checklist for choosing a model: kind of problem, task, sub-task, model size, metrics, test on your data" caption="Steps 1 to 3 narrow the search, 4 and 5 compare candidates, 6 decides." />

1. **Select the kind of problem:** general purpose or specific. A chatbot needs a general-purpose language model, not a specialised one. A medical document classifier needs a specialised model.
2. **Select the task:** NLP, computer vision, speech recognition and so on.
3. **Select the sub-task:** text generation, translation, sentiment analysis, question answering. In computer vision: classification or object detection.
4. **Consider the type of language model:** large or small. A large model has higher capability but needs more memory and computation. A small model has faster inference, lower cost and is easy to deploy. Pick by your application requirement.
5. **Consider the performance metrics** if available for the sub-task: accuracy, F1, precision, recall.
6. **Test on various models before the final selection**, and use Inference Providers for a quick assessment. Compare accuracy, inference time, memory requirement, cost and output quality.

The best model is the one that satisfies all your application requirements. It may not be the largest.

## Some Models and Tasks - AWS

<Infographic src="/img/bits-api/s8-aws-models.png" alt="Chart of model providers and the tasks of their models: Meta, AI21 Labs, Cohere, Hugging Face, Stability AI, Lighton and Alexa" caption="Many providers, each with models for different tasks." />

The figure, adapted from the AWS Innovate 2024 presentation, shows different model providers and their capabilities.

| Provider | Models mentioned | Used for |
| --- | --- | --- |
| Meta | Llama, Llama Guard, Code Llama | Chat, question answering, summarisation |
| AI21 Labs | Jurassic-2 Ultra, Jamba, Jamba Instruct | Text classification and text generation |
| Cohere | Command, Command Light | Generation and summarisation |
| Hugging Face ecosystem | Falcon, Mistral, Dolly | Translation, summarisation |
| Stability AI | Stable Diffusion | Image generation |
| Alexa | Alexa TM | Translation |

The diagram shows the **diversity of the model ecosystem**: many providers offer models for specialised tasks. BERT-style models are mainly used for language understanding. Different models have different capabilities.

## Code you can run: a model that works on spans

The block runs named entity recognition on a sentence with two kinds of aggregation.

```python
from transformers import pipeline
import warnings
warnings.filterwarnings("ignore")
ner = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="first")
text = "Ankita Karmakar teaches at BITS Pilani in Rajasthan, and Sophia was built by Hanson Robotics."
for e in ner(text):
    print(f"{e['word']:18} {e['entity_group']:4} {e['score']:.3f}")
```

**Reading the output**

```text
Ankita Karmakar    PER  1.000
BITS               ORG  0.987
Pilani             LOC  0.610
Rajasthan          LOC  1.000
Sophia             PER  0.730
Hanson Robotics    ORG  0.996
```

The same model, run with the default grouping `simple`, gave this:

```text
An                 PER  1.000
##ki               PER  0.956
##ta Karmakar      PER  0.954
B                  ORG  0.987
##ITS              ORG  0.851
Pilani             LOC  0.735
Rajasthan          LOC  1.000
Sophia             PER  0.730
Hanson Robotics    ORG  0.996
```

- With `first`, "Ankita Karmakar" is one person at 1.000 and "Hanson Robotics" one organisation at 0.996.
- With `simple`, the name "Ankita" is broken into word pieces: "An", "##ki", "##ta Karmakar". The `##` marks a **word piece**, a sub-word fragment the model uses. Aggregation decides whether pieces are glued back into words. If your output has `##`, change the aggregation setting before blaming the model.
- **A surprise:** "BITS Pilani" came out as an organisation (BITS, 0.987) next to a location (Pilani, 0.610). A person reading it sees one institution. The model splits it and is unsure about Pilani. NER output needs checking against your data.

**Line by line**

- `aggregation_strategy` controls how word-piece predictions are merged into entities.
- `e['entity_group']` is the label: PER (person), ORG (organisation), LOC (location).

:::note Added for this site
The deck names NER but shows no code for it. The run above was added so the "labels inside the text" point can be seen.
:::

## Common mistakes

- **Choosing the biggest model.** It feels safe. It costs memory, time and money. Test candidates on your data, as step 6 says.
- **Fine-tuning when inference would do.** Fine-tune only when the model underperforms on your domain.
- **Mixing up task and model.** Sentiment analysis is a task. A fine-tuned DistilBERT is a model.
- **Judging a model by its name only.** Read the model card for intended use, data and limits.
- **Trusting the ner pipeline output blindly.** The run split "BITS Pilani".

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Which of Kaggle and Hugging Face fits generation 3, and why?</summary>

Hugging Face. It holds pre-trained and fine-tuned transformer models as well as data sets. Kaggle is mostly data sets and competitions, tied to generations 1 and 2, where you train your own model.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which data set goes with question answering, sentiment, speech recognition and object detection?</summary>

Question answering: SQuAD. Sentiment: IMDB. Speech recognition: LibriSpeech. Object detection: COCO.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Show with a test that inference does not change a model while training does.</summary>

Compute a fingerprint (hash) of all parameters, run the model in `eval` mode with `no_grad`, and compute it again: it matches. Then compute a loss, call `backward()` and an optimiser `step()`, and fingerprint again: it differs.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A text classification model and a NER model read "Priya joined Infosys in Mysuru". What does each return?</summary>

The classifier returns one label for the whole sentence (for example a topic or sentiment). The NER model returns labelled spans: Priya as a person, Infosys as an organisation, Mysuru as a location.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> You must pick a model for a chat assistant on a small server. Walk through the six steps.</summary>

1. General purpose. 2. NLP. 3. Text generation or conversational sub-task. 4. A smaller model, since memory is limited and latency matters. 5. Check published metrics for that sub-task. 6. Run two or three small candidates on your real prompts, comparing quality, response time, memory and cost, and keep the one that meets the requirements.

</details>

## Go deeper

- Hugging Face Hub documentation on models, datasets and model cards. Not re-opened for these notes.
- The AWS Innovate 2024 presentation behind the provider figure.

## Check yourself

- I can say what the Hub hosts.
- I can tell training from inference and show it with a test.
- I can name tasks, the seven model families above and five data sets.
- I can read a model name and a model card.
- I can apply the six-step checklist to pick a model.

## Where to go next

Next: [Natural language processing with transformers](/docs/bits/api-driven-cloud-architecture/session-8/nlp-and-transformers). Related: [cognitive services](/docs/bits/api-driven-cloud-architecture/session-8/ai-and-cognitive-services).
