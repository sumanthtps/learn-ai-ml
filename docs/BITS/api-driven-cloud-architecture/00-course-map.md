---
id: bits-api-course-map
title: "API-driven Cloud Native Solutions: course map"
sidebar_label: "0 · Course map"
sidebar_position: 0
slug: /bits/api-driven-cloud-architecture/course-map
description: "The module plan, contact sessions, experiential learning and evaluation scheme for the BITS course S1-26_AIMLCZG549, API-driven Cloud Native Solutions."
tags: [bits, api]
---

**In one line.** This course teaches you to analyse, design, build and deploy cloud native applications around APIs, and this page tells you what each of the 16 contact sessions covers and how the marks are split.

:::tip Before you start
- No earlier chapter is needed. Basic Python helps from the first module onwards (the module list marks it as self-study).
- Reading time: about 12 minutes.
- After this chapter you can name the five units, say what each contact session covers, list the five labs and work out how the 100 marks are split.
:::

## In brief

- **Five-unit course**: it is a five unit course, so it goes deeper than a four unit one.
- **Theme**: API architecture, and how it is applied in AI, machine learning and data analytics.
- **Path**: API basics first, then machine learning with retrieval augmented generation, then the OpenAI-style APIs, IoT and data analytics APIs, serverless functions, large language models, and APIs for language, vision and speech.
- **Everyday picture**: an API is the counter at a restaurant. You order from the menu and never see the kitchen. The whole course is about building and joining such counters.
- **Practice**: weekday webinars show practical demos that sit outside the weekend contact sessions.
- **Marks**: two assignments and one quiz before the exams, one closed book exam in the middle, one open book exam at the end.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Contact session (CS) | One weekend class, numbered CS01 to CS16 | CS01 covers API basics |
| Module | A group of related sessions | Module 3 is data science and machine learning |
| Course objective (CO) | What you must be able to do at the end | CO1: explain APIs and design API versioning |
| Experiential learning (lab) | A practical demo run in a weekday webinar | Lab 1 builds an API-based data pipeline |
| EC | Evaluation component, a graded part of the course | EC-1 holds the quiz and the two assignments |
| Situated learning (SL) | Part of an assignment tied to your own workplace | Show how this course applies in your organisation |
| Cloud native | Applications built to run well in the cloud | Containers and serverless functions |
| PaaS | Platform as a service: a ready platform you build on | A managed machine learning platform |
| RAG | Retrieval augmented generation: a model answers using documents it fetches | A chatbot that answers from your manuals |

## Course description

- **Aim**: analyse, design, develop and deploy cloud native applications in innovative areas such as data science, artificial intelligence and machine learning (AI/ML), IoT (Internet of Things) and data analytics.
- **End-to-end build**: you build an end-to-end complex application, using well-known PaaS and APIs.
- **Industry practice**: you show compliance with relevant, industry-adopted best practices.
- **Deployment**: you deploy with modern strategies, and deploy the machine learning pipelines you build.
- **Progress**: you present milestones and outcomes in suitable forms, and the faculty reviews progress periodically.
- **First module**: the fundamentals of APIs, including RESTful and GraphQL APIs, and how to design, specify and implement API versioning.

## Why the units are ordered this way

- **Start with basics**: the first sessions are an introduction to APIs, which many readers already know in outline.
  - RESTful APIs and their standard structure.
  - The OpenAPI specification, which includes mocking and semantic versioning tools.
  - The differences between gRPC, GraphQL and REST APIs.
  - API versioning and semantic versioning.
- **Move to cloud native**: from the second session the course moves to cloud native applications.
  - You see what makes an application cloud native, and how that differs from cloud-enabled and cloud-based applications (on what basis they differ, and examples of each).
  - You get an overview of the cloud native ecosystem: the differences between DevOps and GitOps, and microservices.
- **Then lean on APIs**: from the fourth session onwards the course is more on the API side, with API-driven cloud native pipelines.
  - Data ingestion, processing, storage and integration.
  - In the sixth session, API-driven ML pipelines with MLflow and MLOps.
  - Then the different APIs: Hugging Face APIs, computer vision APIs, NLP APIs, speech recognition, and a case study of API use in AI applications.
  - Then language models: types of large language model (LLM) and small language model (SLM), and LLMOps, with LangChain as part of the practical approach beside the theory.
  - Sessions 10 and 11 are on RAG: document loading, splitting, vector stores, embeddings, developing a chatbot, RAG metrics, other tools and the APIs for LLMs.
  - After that come AI and cognitive services, and the containers topic: Docker, containers and Kubernetes.
- **Practicals**: the practical sessions are held in weekday webinars. Three to four webinars are planned, and the invitation arrives beforehand.
- **Tools you will touch**: AWS SageMaker, MLflow, Hugging Face APIs, AWS APIs, OpenAI APIs and LangChain with OpenAI APIs, the complete MLflow flow, and, early on, REST, GraphQL and gRPC.

## Course objectives

| No | Objective |
| --- | --- |
| CO1 | Explain the fundamentals of APIs, including RESTful and GraphQL APIs, and demonstrate how to design, specify and implement API versioning |
| CO2 | Identify the key components of the cloud native ecosystem such as DevOps, microservices, containers and serverless computing |
| CO3 | Apply APIs and relevant tools to execute end-to-end data science and machine learning projects |
| CO4 | Design AI assistants using APIs for use cases in natural language processing, speech recognition and computer vision, and construct generative AI assistants using the RAG approach based on suitable language models |
| CO5 | Develop and deploy end-to-end IoT and data analytics projects using APIs, serverless functions and containers |

- **Reading the objectives as outcomes**: by the end you understand the fundamentals of APIs and how to design and build RESTful and GraphQL APIs.
  - You can run end-to-end data science and machine learning projects with the relevant APIs and tools. Different APIs serve different jobs: one set for NLP, another for computer vision, another for speech recognition.
  - You can build generative AI assistants such as chatbots, and select a suitable language model.
- **Reading material**: there is no textbook. There are reference books and a couple of web resources in the handout.
  - Each session's course material ends with resources and shows where its content was taken from.

## Module structure

| Module | Description |
| --- | --- |
| 0 | Python programming (self-study) |
| 1 | API basics |
| 2 | Cloud native application |
| 3 | Data science and machine learning |
| 4 | AI and cognitive services: Part A basic APIs for AI applications, Part B language models, Part C cloud native application deployment |
| 5 | IoT and data analytics |

```mermaid
flowchart LR
    M0["Module 0<br/>Python (self-study)"] --> M1["Module 1<br/>API basics"]
    M1 --> M2["Module 2<br/>Cloud native application"]
    M2 --> M3["Module 3<br/>Data science and ML"]
    M3 --> M4["Module 4<br/>AI and cognitive services"]
    M4 --> M5["Module 5<br/>IoT and data analytics"]
    M4 --- PA["Part A: basic APIs for AI"]
    M4 --- PB["Part B: language models"]
    M4 --- PC["Part C: cloud native deployment"]
```

- **Module 4 has three parts**: basic APIs for AI applications, then language models, then cloud native application deployment.
- **Module 5** closes the course with IoT and data analytics.

## Contact session wise coverage

| Session | Coverage |
| --- | --- |
| CS01 | API basics (OpenAPI, REST, gRPC, GraphQL) |
| CS02 | API basics and cloud native application ([chapters](/docs/bits/api-driven-cloud-architecture/session-2/modern-application-requirements)) |
| CS03 | Cloud native application ([chapters](/docs/bits/api-driven-cloud-architecture/session-3/microservices-in-depth)) |
| CS04 | Introduction to data science and machine learning, and their lifecycles ([chapters](/docs/bits/api-driven-cloud-architecture/session-4/big-data-and-the-five-vs)) |
| CS05 | API-driven cloud native data pipeline ([chapters](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth): [DataOps in depth](/docs/bits/api-driven-cloud-architecture/session-5/dataops-in-depth), [Prefect orchestration](/docs/bits/api-driven-cloud-architecture/session-5/prefect-orchestration), [CI/CD for data pipelines](/docs/bits/api-driven-cloud-architecture/session-5/ci-cd-for-data-pipelines), [project walkthrough](/docs/bits/api-driven-cloud-architecture/session-5/pipeline-project-and-questions)) |
| CS06 | API-driven ML pipelines ([chapters](/docs/bits/api-driven-cloud-architecture/session-6/before-you-start): [before you start](/docs/bits/api-driven-cloud-architecture/session-6/before-you-start), [contracts to caching](/docs/bits/api-driven-cloud-architecture/session-6/contracts-batch-backfill), [observe, respond, recover](/docs/bits/api-driven-cloud-architecture/session-6/slo-lineage-execution), [running pipelines](/docs/bits/api-driven-cloud-architecture/session-6/running-pipelines), [release and readiness](/docs/bits/api-driven-cloud-architecture/session-6/release-and-readiness), [cheatsheet](/docs/bits/api-driven-cloud-architecture/session-6/cheatsheet)) |
| CS07 | Tools review, case study ([machine learning, SEMMA, MLOps, MLflow and SageMaker](/docs/bits/api-driven-cloud-architecture/session-7/before-you-start): [ML and bias-variance](/docs/bits/api-driven-cloud-architecture/session-7/ml-complexity-bias-variance), [generations and transfer learning](/docs/bits/api-driven-cloud-architecture/session-7/generations-transfer-transformers), [life cycle, metrics and SEMMA](/docs/bits/api-driven-cloud-architecture/session-7/life-cycle-metrics-semma), [MLOps, MLflow and SageMaker](/docs/bits/api-driven-cloud-architecture/session-7/mlops-mlflow-sagemaker), [revision sheet](/docs/bits/api-driven-cloud-architecture/session-7/cheatsheet)) |
| CS08 | Basic APIs for AI applications: NLP, computer vision, speech recognition ([before you start](/docs/bits/api-driven-cloud-architecture/session-8/before-you-start): [AI and cognitive services](/docs/bits/api-driven-cloud-architecture/session-8/ai-and-cognitive-services), [Hugging Face](/docs/bits/api-driven-cloud-architecture/session-8/hugging-face), [NLP and transformers](/docs/bits/api-driven-cloud-architecture/session-8/nlp-and-transformers), [vision, speech and Sophia](/docs/bits/api-driven-cloud-architecture/session-8/vision-speech-and-sophia), [revision sheet](/docs/bits/api-driven-cloud-architecture/session-8/cheatsheet)) |
| CS09 | Language models (LLMs) |
| CS10 | RAG models |
| CS11 | RAG models |
| CS12 | Cloud native application deployment |
| CS13 | IoT and data analytics |
| CS14 | APIs for IoT and data analytics |
| CS15 | Serverless functions, case study |
| CS16 | Course review and discussion |

- **Sessions 1 and 2** are more on the basics. Session 1 is the API basics: OpenAPI, REST, gRPC, GraphQL. Session 2 continues API basics and introduces cloud native applications.
- **From session 3** the course concentrates on this particular course's topics: cloud native applications, then data science and machine learning, then the API-driven cloud native data pipeline.
- **Later sessions** cover the basic APIs for AI applications (which API serves which use case), and LLMs.
- **Sessions 10 and 11** are on RAG models.

:::note Correction
Data science and machine learning start at CS04, not session 3, and the pipeline work starts at CS05, not "from the fourth session". CS03 is still cloud native application, CS04 introduces data science and machine learning, and CS05 is the API-driven data pipeline. Sessions 10 and 11 are the RAG sessions, not "AI and cognitive services", and containers and Kubernetes belong to CS12. Use the table above.
:::

**A reader would ask: does the course cover LangGraph or LangSmith, or are they part of the LangChain framework?**

- **LangChain** is the framework used here for the LLM workflow, and for RAG.
- **LangGraph** is more for multi-agent systems. That is a different topic, outside this course.
- **Scope**: the course concentrates on LangChain. If time permits LangGraph can be shown, but it is not part of the course.

## Experiential learning

- **Format**: the lab work is four to five lab sessions that show a demo of the things covered in the weekend sessions. They are held as weekday webinars.
- **Tools named for the labs**: Prefect, MLflow, AWS SageMaker, Hugging Face APIs, OpenAI APIs, LangChain and Amazon Bedrock, along with REST, GraphQL and gRPC.
  - The tool list in the handout is indicative only.

| Lab | Module | Session | Experiment | Tools (indicative) |
| --- | --- | --- | --- | --- |
| 1 | 3 | 5 | Design and develop an API-based data pipeline: ingestion, pre-processing, analysis, monitoring | Prefect, Airflow |
| 2 | 3 | 7 | Design and develop a machine learning pipeline: model development, training, deployment, monitoring | AWS SageMaker, MLflow |
| 3 | 4 | 8 | NLP tasks with cloud-based APIs: speech processing, language translation, text summarisation, text generation | Hugging Face APIs, AWS APIs or OpenAI APIs |
| 4 | 4 | 11 | A generative AI assistant (chatbot) using RAG, answering queries about an application | Flowise, LangChain, OpenAI APIs, Python code to invoke APIs |
| 5 | 5 | 14 or 15 | An API-based IoT and data analytics application | OpenRemote, ThingsBoard |

- **What the labs teach in words**: an API-based data pipeline (ingestion, pre-processing), a machine learning pipeline (development, training, deployment, monitoring), NLP tasks (pre-processing, speech processing, language translation, text summarisation, text generation), a generative AI assistant built with the RAG approach, and IoT and data analytics.

:::note Correction
Figures such as "three to four webinars" and "four to five lab sessions" vary between descriptions of the course. The course material lists five labs (Lab 1 to Lab 5). Amazon Bedrock is sometimes mentioned but is not in the tool list. Plan for five labs.
:::

## Assignments and quiz

- **Count**: two assignments and one quiz.
- **First assignment**: a group assignment.
- **Second assignment**: carries 15 marks in total.
  - Ten marks are for the group assignment.
  - Five marks are for situated learning (SL), which is newly introduced. It is specific to your workplace: since participants work in different domains and organisations, you show how this course applies to your workplace.
  - The five SL marks may be an individual task or still part of the group work.
- **Quiz**: only one quiz.

**A reader would ask: is the assignment a group assignment, and how do the 35 marks split?**

- The first assignment is a group assignment.
- Of the 35 marks, 25 are group work (15 plus 10), 5 are situated learning, and 5 are the quiz.
- Situated learning is the part that is specific to your workplace.

## Evaluation scheme

| Component | Name | Type | Weight | Duration |
| --- | --- | --- | --- | --- |
| EC-1 | Quiz I | Online | 5% | |
| EC-1 | Lab Assignment I (mini project I) | Online | 15% | |
| EC-1 | Lab Assignment II (mini project II) | Online | 15% | |
| EC-2 | Mid-term exam | Closed book | 30% | 2 hours |
| EC-3 | End semester (comprehensive) exam | Open book | 35% | 2.5 hours |

- **EC-1 is 35 marks** (some courses use 30 here, this one uses 35): quiz 5, first assignment 15, second assignment 15 (10 normal plus 5 situated learning).
- **EC-2 is 30 marks**, a closed book exam of 2 hours.
- **EC-3 is 35 marks**, an open book exam of 2.5 hours.
- **Timing**: one quiz and one assignment come before the mid-semester exam. The second assignment, with the situated learning part, comes after it.
- **Total**: 35 plus 30 plus 35 is 100.

:::note Correction
The quiz and both assignments belong to EC-1 (5% plus 15% plus 15% is 35%), not EC-2. The mid-term is EC-2 (30%) and the end semester exam is EC-3 (35%). The marks are 35, 30, 35; 15 and 15 for the assignments; 5 for the quiz; 2 hours closed book and 2.5 hours open book. The split of 15 for the first assignment and 15 for the second (10 plus 5 situated) is the same as 25 group, 5 situated and 5 quiz.
:::

## Course logistics

- All the sessions are conducted on MS Teams, online.
- EC-1 components (the assignments) are administered on the Taxila portal.
- All the course material (handout, presentations and so on) is uploaded on MS Teams.
- Announcements are made on the Taxila portal for:
  - when assignments are administered;
  - rescheduling or cancellation of a class, if any;
  - the syllabus for the mid-semester and comprehensive exams;
  - uploading the scheme and solution documents for the mid-semester and comprehensive exams.
- **Email**: write to the instructor with the course code or course name in the subject line. The address is in the course handout.

:::note Correction
The course material gives the course number as CC ZG506 / SE ZG506, with 5 units. This page's description carries a different code (S1-26_AIMLCZG549). The two were not reconciled here, so check the code against your own handout.
:::

## Common mistakes

- **Mistake**: adding 35 and 30 and 35 and thinking EC-1 is 30. It feels right because the second exam is 30. EC-1 is 35: 5 plus 15 plus 15.
- **Mistake**: treating the quiz as part of the mid-term. It is a separate online component worth 5 marks, held before the mid-semester exam.
- **Mistake**: expecting LangGraph or multi-agent systems. The course concentrates on LangChain; LangGraph is outside the syllabus.
- **Mistake**: waiting for the weekend class to see practicals. The labs are in weekday webinars, with an invitation sent beforehand.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Which exam is closed book, and how long is it?</summary>

The mid-term exam (EC-2, 30%) is closed book and lasts 2 hours. The end semester exam (EC-3, 35%) is open book and lasts 2.5 hours.

</details>

<details>
<summary><strong>Q2 (Medium).</strong> How are the 15 marks of the second assignment divided?</summary>

Ten marks are for the normal group assignment and five are for situated learning, which ties the course to your own workplace. With the first assignment (15) and the quiz (5), EC-1 totals 35.

</details>

<details>
<summary><strong>Q3 (Stretch).</strong> In which contact session does the course first leave pure API basics, and what changes?</summary>

CS02 is API basics plus cloud native application, so the shift begins there. CS03 is entirely cloud native application, and CS04 starts data science and machine learning.

</details>

## Check yourself

- I can list the five units and what Module 4 contains.
- I can say which contact session covers REST, gRPC and GraphQL, and which covers RAG.
- I can name the five labs and one tool for each.
- I can split the 100 marks across EC-1, EC-2 and EC-3 and say which exam is open book.

## Where to go next

- Next: [What is an API](/docs/bits/api-driven-cloud-architecture/session-1/api-basics), the first contact session.
- Related: [Serverless computing](/docs/bits/api-driven-cloud-architecture/session-2/serverless-computing), one of the later cloud native topics named in the objectives.
