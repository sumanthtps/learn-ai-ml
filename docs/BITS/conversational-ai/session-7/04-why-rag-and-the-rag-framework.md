---
id: bits-conv-s7-why-rag
title: "Why RAG? The open-book idea and the RAG framework"
sidebar_label: "4 · Why RAG"
sidebar_position: 4
slug: /bits/conversational-ai/session-7/why-rag
description: "Why a language model answers a recent or private question wrongly, how retrieval-augmented generation fixes it, what the framework contains, and how RAG differs from fine-tuning."
tags: [bits, conversational-ai, rag]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** A language model is a brilliant writer with a frozen, closed book, and retrieval-augmented generation gives it an open book: find the right text first, put it in the prompt, then let the model answer from it.

:::tip Before you start
- You should know what a vector database stores: [Vector databases](/docs/bits/conversational-ai/session-7/vector-databases).
- You should know what a context window is: [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows).
- Reading time: about 35 minutes, plus 2 minutes to run the code. After this chapter you can:
  - explain why a model fails on a recent or private question;
  - write the RAG steps and the formula with its two parts;
  - say when to choose RAG and when to fine-tune.
:::

:::note Source and status
- Follows the class of 12 December 2026 and the Session 7 deck, up to the pipeline. The class reached only about half of the deck's outline. Re-ranking, grounding, evaluation, advanced RAG and agentic RAG come in the next class and are not written here.
- The papers on self-RAG, adaptive RAG and corrective RAG were shared on the course portal. They were not opened for these notes.
- The code was run with Python 3.9, standard library only. The model in it is a stand-in function, not a real language model, and the probabilities in the last block are made-up teaching numbers.
- The cricket example follows the class's description of an example from a published book by Kimothi (2025) on RAG. The class's account of the model's reply was not checked against the original.
:::

## In 30 seconds

- You ask a chatbot who won the 2023 cricket World Cup. A model trained before that cannot know.
- Everyday example: an open-book exam. You go to your notes and textbook for the question, find the passage, and write the answer in your own words on the answer sheet.
- In RAG the language model is the one that writes the answer sheet. The retrieval part finds the passage.
- The result: answers that rest on real text, fresh facts without retraining, private documents, and a citation.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| RAG | Retrieval-augmented generation: retrieve, augment the prompt, generate | Fetch a policy paragraph, then answer from it |
| Hallucination | A confident answer that facts do not support | "India won the 2023 World Cup" |
| Parametric memory | What the model stores in its weights | Everything learned in training |
| Non-parametric memory | What is stored outside, in an index | A vector database |
| Grounding | Answers that rest on real text | An answer that quotes the retrieved chunk |
| Indexing | Preparing the vector database offline | Chunk, embed, store |

## The plan of the session

- The questions of the session: why RAG, what the limits of a language model are, and what the open-book idea is.
- The formal definition of the RAG framework, the pipeline, and the difference between fine-tuning and RAG.
- Different chunking strategies, with a dynamic illustration.
- Retrieval: sparse and dense (DPR), and rank fusion, then re-ranking and why it matters.
- Grounding, citations and evaluation, then advanced RAG, then agentic RAG.
- The class could finish only half of this outline. Another half hour follows next week, and then the revision.
- Papers on advanced RAG (self-RAG, adaptive RAG, corrective RAG) were shared on the portal last year. They are popular papers.

## The open-book picture

- RAG is like an **open-book exam**. You are given your study material and your textbook.
- When the question paper is handed out, you go and refer to the Xerox copies and books you brought, and find the answer.
- Then you rewrite that answer on your answer sheet. In RAG, the language model is the one that rewrites the answer, in its own words. The RAG framework does the finding.
- The fundamental step: given the query, find the right information. Then the information and the query go to the language model as one prompt. The model answers.
- The naive RAG framework is believed to give an accurate answer, but not always. It has limitations, and the advanced RAG concepts are how those limitations are reduced.

## A simple question: who won the 2023 World Cup?

- This example is taken from the Kimothi paper. Ask a chatbot: who won the 2023 Cricket World Cup?
- Today's proprietary chat models answer, even for a question in 2026, because they now have a tool to look it up.
- Earlier, a plain model replied that the 2023 Cricket World Cup had not occurred yet as of its last update in January 2022. Its training stopped then, so its knowledge was frozen.
- That is an honest reply. It says "I don't know", and it suggests checking the news. It is honest, not helpful.
- Ask again, and sometimes the model hallucinates: "The winner was India. They defeated England in the final." A fluent, confident answer that is not supported by the facts.
- Chat apps that browse the web bolt a search on top. The model itself still lacks the new facts.

<Infographic
  src="/img/bits-conv/s7-cutoff-timeline.png"
  alt='A timeline from 2020 to 2026. A blue bar shows what the model read, ending with a red line at January 2022 where training stops. An orange dot near the end of 2023 marks the Cricket World Cup. A grey arrow between them says there is nothing in the book about this.'
  caption="Where to look: 1. the blue bar is everything the model saw. 2. the red line is the training cut-off. 3. the orange dot is an event after the cut-off, so the model can only say it does not know or make something up."
/>

## Why a language model gets facts wrong

- The model is brilliant at writing, but with a **frozen, closed book**. It is a powerful model, no doubt.
- A language model knows only what it was fed during its training. Once training is over, the knowledge is frozen.
- Suppose the model was trained with data up to last year. Ask it about something that happened today: it has no idea. It says it does not know, or it makes up something that sounds right, as the two examples show.
- When a model makes up an answer that sounds confident but is wrong, that is a **hallucination**.
- There is one more problem. A model does not know your private data, any company data: the non-disclosure agreements, the policies, the tickets and the contracts.
  - A company has its own internal documents, product manuals and customer records. The model never read any of them, so it cannot answer questions about the company.
- The deck lists four reasons: it is built to predict the next token and is not a fact database, its weights freeze at a cut-off, it picks the most probable words and not verified facts, and it has no private data.

<Infographic
  src="/img/bits-conv/s7-rag-why-llm-wrong.png"
  alt='Four grey boxes: built to predict, knowledge cut-off, hallucination, no private data. A blue bar says context engineering decides everything the model sees, and RAG supplies the one thing it lacks, the right facts.'
  caption="Where to look: 1. the four boxes are the four causes. 2. the blue bar below is the remedy: put the right facts in the window."
/>

- So there are two big problems:
  - the model does not know **recent** information;
  - the model does not know **private** or company-specific information.
- How can the model be given the right information so that it answers correctly? That is RAG.
- In RAG you give your company documents, or your own document, make the queries on that document, and make the model answer from it.

## RAG by hand

- You have a document in a chatbot and you upload it completely, then you ask a question on it. That is RAG by hand.
- We all do it: upload a paper, a PPT, a newspaper, company material, and ask questions.
- For the cricket example: take a reliable source, for instance the Wikipedia page on the 2023 Cricket World Cup, cut and paste it into the prompt, and then ask. The model answers smartly: Australia won the 2023 Cricket World Cup.
- It answers correctly because the evidence is now in the **context window**.

## What is RAG

- RAG retrieves relevant information from an external source, adds it to the model's input, and generates the answer.
- There are five steps in the picture.
  1. The user asks a question.
  2. The system searches for relevant information. The question is converted to an embedding and used as a search query.
  3. The information relevant to the question is fetched, which is the retrieval. It is a dense search on the vector database.
  4. The prompt with the user question is augmented with the retrieved information.
  5. The language model responds with a contextual answer. It is a reasoning model, very good at generating natural language.
- The information was first cut into chunks and stored in the vector database.
- There are **two memories**.
  - The model is the **parametric memory**: all the information is stored in the model weights, its internal architecture.
  - The external index, the vector database, is the **non-parametric memory**.
- Three steps: **retrieve** the relevant passages from the database, **augment** the prompt with them, and **generate** a grounded answer.
- The augmentation is the improvement of the prompt: the user query plus the retrieved information.

<Infographic
  src="/img/bits-conv/s7-rag-what-is-rag.png"
  alt='A user sends a prompt to a retriever. The retriever searches an external source of information, which is the non-parametric memory, and fetches the relevant information. The prompt plus the information goes to the language model, the parametric memory, which sends a contextual response.'
  caption="Where to look: 1. steps 1 to 3 on the left are the retrieval. 2. step 4 is the augmentation, the arrow carrying prompt plus information. 3. step 5 on the right is the generation."
/>

### The formula

- RAG has two components: a retrieval stage and a generation stage.
- Given the query x, the retriever returns the top-k documents z. Suppose k is 5: the top five retrieved documents.
- The generator is given the query and the retrieved documents, and it generates the answer y.
- The formula marginalises over the retrieved documents: **P(y | x) ≈ the sum over the top-k passages z of P(z | x) × P(y | x, z)**.
  - In words: the chance of an answer is the sum, over the retrieved passages, of how likely that passage is for the query times how likely the answer is given the query and that passage.
- The retriever is the dense retriever, DPR, a name given by Karpukhin and colleagues in 2020. It scores each passage by its inner product with the query.
- The generator reads the query plus each passage.

<Infographic
  src="/img/bits-conv/s7-rag-inside-original.png"
  alt='A flow from the query x to a retriever (DPR) giving P(z given x), top-k passages z, a generator (BART) giving P(y given x and z), and the answer y. Below, the formula P(y given x) is approximately the sum of P(z given x) times P(y given x and z). Four boxes list grounding, freshness, private data and attribution.'
  caption="Where to look: 1. the dark blue box is the retriever. 2. the red box is the generator. 3. the yellow bar is the formula. 4. the four blue cards at the bottom are the benefits."
/>

### Worked example with made-up numbers

1. Suppose the retriever returns three passages with P(z | x) = 0.6, 0.3 and 0.1.
2. Given the first passage, the generator says "Australia" with 0.9 and "unknown" with 0.1.
3. Given the second, it says "India" with 0.1 and "unknown" with 0.9. Given the third, it says "unknown" with 1.0.
4. P(Australia) = 0.6 × 0.9 = **0.54**. P(India) = 0.3 × 0.1 = **0.03**. P(unknown) = 0.6 × 0.1 + 0.3 × 0.9 + 0.1 × 1.0 = **0.43**.
5. The three add up to 1.00. The passage with the highest retrieval probability pulls the answer most.

### The four benefits

- **Grounding.** The answers rest on real text that is given.
- **Freshness.** Update the index, not the weights. You do not touch the parameters or the internal architecture of the model. When a company policy changes, update the database.
- **Private data.** Use documents the model never saw. You can use it for internal purposes, with no need to upload non-disclosure documents to public sites.
- **Attribution.** You can point to the source, which is a citation.

## RAG or fine-tuning?

- In fine-tuning, the model's weights are revised. In RAG you do not touch the model architecture. No update of the weights is needed.
- In RAG you keep a reference book, your documents, separately.
- In fine-tuning you have a document, and you convert it into a supervised fine-tuning data set. Then the data set is used to fine-tune the model, and the weights are updated.
- So RAG is not much costly.
- The deck asks a decision question: is it a knowledge problem or a behaviour problem?

<Infographic
  src="/img/bits-conv/s7-rag-vs-finetuning.png"
  alt='Two panels. The top shows the offline and online flow of a RAG pipeline. Below it a table compares when to choose RAG against when to choose fine-tuning: knowledge, sources, goal, access control, and cost and risk. A blue box says they combine well.'
  caption="Where to look: 1. each row is a need. 2. the middle column lists when RAG wins. 3. the right column lists when fine-tuning wins. 4. the blue box says RAG decides what the model knows and fine-tuning decides how it behaves."
/>

### Question: the model can search outside too, so how does RAG fit?

- Modern models, given a query, can go beyond what they were trained on. If you also have RAG, the retriever fetches content from your own repository and sends it along with the query. The model may still go outside and search.
- Yes, both can be used. That belongs to the advanced RAG concepts, covered later.
- If the query is a general question, and the private document you uploaded does not contain the answer, you can let the model use its own knowledge.
- You can write the algorithm so that if the uploaded document has no answer, the system is allowed to search an external source and come back. That is how it is written for a RAG framework.
- That is what **corrective RAG** (CRAG) does. The paper was shared on the portal. There are many such advanced techniques, such as self-RAG, and the work will not stop here.

### Question: is RAG just uploading a PDF to a chat window?

- A chat application you use: upload a PDF, ask a query, and the system goes and reads the document and brings back the relevant answer.
- To keep it to the document, tell the model so in the prompt: use only the attached document, and do not give your own answer. A restricted prompt makes the application refer only to the PDF.
- Without that restriction a chat application today may go and fetch other answers: it has tools and its own trained knowledge.
- But RAG is not a simple task. RAG is a **framework**.
- You cannot just upload a document. You convert the document into a vector database, and keep it separately.
- Then you have the language model, and you build a framework around it. The ingestion phase converts the document into the vector database. Chunking and the rest happen there.
- So you are building an **application** with a language model, with components attached: the document, the database and a retriever.
- RAG is not a model at all. It is an application built around a language model, with a vector database, a user interface and other modules. We generally call it a RAG framework.
- When a query comes: it is converted into an embedding, the embedding goes to the retrieval stage, which fetches the answer from the database, and the result goes to the model.
- The chat application does all of this by itself when you upload a PDF. In a RAG framework you write the software.

## The RAG pipeline: two phases

- There are **two phases**.
  - **Phase 1: indexing.** Prepare the vector database. It is **offline**: for the given set of documents you convert them into embeddings and store them in the vector database, once. When the company documents change, you update the database. That is why it is called offline.
  - **Phase 2: online.** The vector database is ready and the framework is built. It has two steps: the **retrieval** step and the **generation** step.
- The framework has a language model, a retriever and a database.
- When the query comes, it is converted into an embedding. Take a dimension of 384. The embedding size of the query and the embedding size of the vector database must **match**. This database must also have a dimension of 384. Only then can cosine similarity be applied.
- The embedding goes and searches the vector database: cosine similarity with each vector. It retrieves the top k, for example the top 10 matches from the documents.
- After it retrieves, **re-ranking** is done. Re-ranking is different from RRF. It comes after the next 10 or 15 slides.
- The re-ranked top-k documents plus the query go as a prompt to the language model, and the model gives the answer.
- In short:
  - **Indexing** is preparing the vector database, the knowledge.
  - **Retrieval** is finding the information relevant to the query.
  - **Generation** is writing the final answer, done by the language model.
- So there is an indexer, a retriever and a generator: these three components build a RAG framework, an application built around a language model.
- The first question for the design is how to index: how the vector database is created. That needs chunking, which is the next chapter.

<Infographic
  src="/img/bits-conv/s7-rag-offline-online.png"
  alt='Two rows. The offline row: data, chunk, embed, vector database with vectors, chunk text and metadata. The online row: query, embed with the same encoder, search top-k, rerank, LLM prompt. Two notes say the online embedding must use the same model as the offline embedding.'
  caption="Where to look: 1. the top row runs when documents change. 2. the bottom row runs on every question. 3. the note says the same encoder must be used in both rows."
/>

<Infographic
  src="/img/bits-conv/s7-rag-five-choices.png"
  alt='Five numbered boxes: what to index, how to chunk, how to retrieve, how to rank, how to build the prompt. The first two are marked offline and the last three online.'
  caption="Where to look: 1. circles 1 and 2 are offline work. 2. circles 3 to 5 are online work. 3. each box is a design choice you must make."
/>

## Code you can run

The code builds the three situations of the cricket story: the closed-book model, RAG by hand and a small retrieval step, then the marginal probability of the worked example.

```python
import math
import re

passages = [
    "Australia won the 2023 Cricket World Cup.",
    "The company cafeteria opens at eight in the morning.",
    "Coffee is brewed by pouring hot water over ground beans.",
]

def words(t):
    return re.findall(r"[a-z0-9]+", t.lower())

def retrieve(query, k=1):
    q = set(words(query))
    df = {w: sum(w in set(words(p)) for p in passages) for w in q}
    def score(p):
        pw = words(p)
        return sum(pw.count(w) * math.log((len(passages) + 1) / (df[w] + 0.5)) for w in q)
    return sorted(passages, key=score, reverse=True)[:k]

def build_prompt(query, context):
    lines = ["Answer only from the context. If it is not there, say you do not know.", "Context:"]
    lines += ["- " + c for c in context]
    lines += ["Question: " + query]
    return "\n".join(lines)

def frozen_model(prompt):
    if "Context:" not in prompt:
        return "The 2023 Cricket World Cup has not happened yet as of my last update."
    context = prompt.split("Context:")[1].split("Question:")[0]
    return "Answer taken from the context: " + context.strip().splitlines()[0][2:]

question = "Who won the 2023 Cricket World Cup?"
print("1. closed book:", frozen_model(question))
hand = build_prompt(question, [passages[0]])
print("2. by hand, evidence pasted:", frozen_model(hand))
context = retrieve(question)
print("3. retrieved:", context[0])
print("   prompt length in words:", len(build_prompt(question, context).split()))
print("   answer:", frozen_model(build_prompt(question, context)))

p_z = [0.6, 0.3, 0.1]
p_y_given_z = {"Australia": [0.9, 0.0, 0.0], "India": [0.0, 0.1, 0.0], "unknown": [0.1, 0.9, 1.0]}
for y, probs in p_y_given_z.items():
    print(y, round(sum(a * b for a, b in zip(p_z, probs)), 3))
```

Output:

```text
1. closed book: The 2023 Cricket World Cup has not happened yet as of my last update.
2. by hand, evidence pasted: Answer taken from the context: Australia won the 2023 Cricket World Cup.
3. retrieved: Australia won the 2023 Cricket World Cup.
   prompt length in words: 32
   answer: Answer taken from the context: Australia won the 2023 Cricket World Cup.
Australia 0.54
India 0.03
unknown 0.43
```

**Reading the output.**

- Line 1 is the closed-book answer. Line 2 is RAG by hand: the evidence is in the prompt. Line 3 is the same, but the system found the passage itself.
- The prompt is 32 words. Every retrieved passage adds to this, which is why the context window and the cost matter.
- The last three lines are the marginal probabilities of the worked example: 0.54, 0.03 and 0.43. They add up to 1.
- The stand-in model only copies the context. A real model would also paraphrase it.

**Line by line.**

- `retrieve` scores each passage by the words it shares with the query, weighted by rarity. It is a small TF-IDF, not a model.
- The instruction "If it is not there, say you do not know" is the restricted prompt of the class discussion.

## Common mistakes

- **Thinking RAG is a model.** It feels like one because it answers. It is an application built around a model, a retriever and a vector database.
- **Thinking fine-tuning is the way to add new facts.** It changes behaviour, and facts go stale. For changing knowledge, update the index.
- **Embedding the query with a different model.** The vectors are then not comparable, and the dimensions may not match.
- **Trusting naive RAG blindly.** It is not always accurate. It can retrieve the wrong passage, and the model may still answer from its own memory unless the prompt restricts it.

## Practice questions

:::note Added for this site
- The recording had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Give the two big problems with a language model that RAG addresses.</summary>

- It does not know recent information, because its training data ends at a cut-off.
- It does not know private or company-specific information.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What are the three steps of RAG?</summary>

- Retrieve relevant passages, augment the prompt with them, generate a grounded answer.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Explain parametric and non-parametric memory.</summary>

- Parametric: the knowledge stored in the model weights.
- Non-parametric: the knowledge stored in an external index, the vector database, which can be updated without touching the weights.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A company's leave policy changes next month. Would you fine-tune or use RAG, and why?</summary>

- Use RAG: update the document in the index, and the next answer uses it.
- Fine-tuning would need a new supervised data set and a training run, and the policy changes often.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A query embedding has 768 numbers and the stored vectors have 384. What happens?</summary>

- Cosine similarity cannot be computed, because the vectors differ in length.
- The same encoder must be used for the query and the chunks.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> The retriever returns three passages with P(z | x) of 0.5, 0.3 and 0.2. The generator says "yes" with 0.8, 0.5 and 0.1 given each. What is P(yes)?</summary>

- 0.5 × 0.8 + 0.3 × 0.5 + 0.2 × 0.1 = 0.40 + 0.15 + 0.02 = 0.57.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Case study: a user uploads a PDF to a chat window and asks a question that the PDF does not answer. The assistant gives an answer from the web. How do you make the assistant stick to the PDF, and how would a corrective RAG design handle it?</summary>

- Restrict the prompt: use only the attached document, and say you do not know otherwise.
- A corrective design checks whether the retrieved text really answers the question. If it does not, it may deliberately search an external source and then answer.

</details>

## Go deeper

- Lewis et al. (2020) on retrieval-augmented generation and Karpukhin et al. (2020) on dense passage retrieval are the sources of the formula. Neither was opened for these notes.
- The RAG family in the next class: re-ranking, grounding, evaluation, self-RAG, corrective RAG and agentic RAG.

## Check yourself

- I can explain why a model answers a recent question badly.
- I can write the RAG formula and say what each factor means.
- I can say why RAG is a framework and not a model.
- I can choose between RAG and fine-tuning for a case.

## Where to go next

- Next: [Chunking strategies and chunk arithmetic](/docs/bits/conversational-ai/session-7/chunking).
