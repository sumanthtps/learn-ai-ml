---
id: bits-api-s8-cheatsheet
title: "Session 8 revision sheet: APIs for AI, Hugging Face, NLP, vision, speech"
sidebar_label: "99 · Revision sheet"
sidebar_position: 99
slug: /bits/api-driven-cloud-architecture/session-8/cheatsheet
description: "One page to revise contact session 8: definitions, tables, the pipeline steps, numbers from the runs and likely exam questions."
tags: [bits, api, cheatsheet, revision]
---

**In one line.** Use trained models through APIs: pick the task, choose a model by a checklist, call it by REST or SDK, and chain services for a real product.

## The ladder

| Idea | Say it like this |
| --- | --- |
| AI, ML | AI mimics human intelligence with rules or search. ML learns patterns from data |
| Classification, predictive, generative | Identify a category, predict an outcome from history, create new content |
| Foundation model | Large pre-trained model adaptable to many tasks |
| Gen 1, 2, 3 | Basic ML (regression, trees, SVM, naive Bayes), deep learning (CNN, RNN, LSTM), transfer learning and transformers (BERT, GPT) |
| Pre-trained against fine-tuned | General, costly, broad data against specialised, cheaper, task data |
| Cognitive service | AI capability behind a cloud API. Called by REST or SDK |
| Service types | Language, speech, computer vision, decision, Azure OpenAI |

## Hugging Face

- Hub hosts Git-based repositories, models and datasets. Generation 3. Kaggle is data sets for generations 1 and 2.
- Inference: parameters unchanged, produces a prediction. Training: parameters updated, produces a model.
- Task is what, model is which algorithm, dataset is the data.
- Datasets: SQuAD (question answering), GLUE (benchmark tasks), IMDB (sentiment), COCO (vision), LibriSpeech (speech).
- Splits: training updates, validation tunes, test is the final check.
- Models: BERT (understanding), GPT (generation), T5 (text to text), DistilBERT (smaller BERT), RoBERTa, XLNet, ALBERT.
- Model selection: problem kind, task, sub-task, size, metrics, test on your data. No universal best model.
- Workflow: task, model, dataset (optional), then fine-tune or infer.

## NLP

- NLU understands (syntactic: stemming, lemmatisation, segmentation, POS; semantic: NER, word sense disambiguation). NLG generates (Markov chain, RNN, LSTM, transformer).
- Pipeline: normalise, tokenise, stop words, spell check, stem or lemma, context, NER, figures of speech.
- Tools: Stanford CoreNLP, NLTK, spaCy, Apache OpenNLP.
- Seven transformer uses: classification, summarisation, question answering, language modelling, entity recognition, translation, generation.
- Extractive against generative question answering. Extractive against abstractive summarisation.

## Vision and speech

- Vision: object detection, face recognition, feature extraction, classification, restoration, tracking, scene reconstruction, colourisation.
- ASR stages: feature extraction, acoustic model, language model, decoding. Challenges: accents, noise, pronunciation, overlapping speakers.
- Sophia: microphone, ASR, NLU, language model, text to speech, plus vision and actuators.

## Numbers from the runs

| Run | Result |
| --- | --- |
| Sentiment | "I love this movie!" POSITIVE 0.9999. "Worst experience ever." NEGATIVE 0.9998. "The film was fine, nothing special." POSITIVE 0.5937 |
| Question answering | "Pilani, Rajasthan" 0.7232. "sixteen" 0.7977 |
| Stem against lemma | studies: studi against study. better: better against good |
| Stop words | 10 tokens to 5 |
| Markov chain | P(pleasant given is) = 0.5 |
| Inference against training | Parameters unchanged after inference, changed after one step |
| DistilBERT against BERT base | 66.4 million against 109.5 million parameters |
| Image classification | pug 0.9969 |
| ASR on a synthetic tone | 38 frames, 201 bins, peaks 440 Hz and 880 Hz |

## Likely exam questions

1. Compare pre-trained and fine-tuned models on training data, purpose, efficiency and performance.
2. Draw the pre-training to fine-tuning workflow and say which stage is expensive.
3. Why is Hugging Face a generation 3 platform, and how does it differ from Kaggle?
4. Explain task, model and dataset with a sentiment example.
5. Describe a model selection approach for a chatbot and for a medical classifier.
6. Differentiate stemming and lemmatisation with examples.
7. List the eight pipeline steps of NLU.
8. Differentiate text classification and named entity recognition.
9. Explain the four stages of ASR.
10. Trace a child's story request through the Sophia robot.
11. REST API against SDK: when would you use each?
12. The paper is **scenario based**: given a business case, pick the service type, the model, and whether to fine-tune.

## Exam and logistics

- EC-2 covers contact sessions 1 to 8. The paper is scenario based. A sample paper is promised.
- Snippets of proto3, gRPC and REST endpoints can appear.
- Next week is the exam week, no class.

## Read the chapters

[Cognitive services](/docs/bits/api-driven-cloud-architecture/session-8/ai-and-cognitive-services), [Hugging Face](/docs/bits/api-driven-cloud-architecture/session-8/hugging-face), [NLP](/docs/bits/api-driven-cloud-architecture/session-8/nlp-and-transformers), [vision, speech and Sophia](/docs/bits/api-driven-cloud-architecture/session-8/vision-speech-and-sophia).
