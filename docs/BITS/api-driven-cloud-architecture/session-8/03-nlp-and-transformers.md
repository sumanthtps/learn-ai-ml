---
id: bits-api-s8-nlp
title: "Natural language processing: NLU, NLG, the NLP pipeline, applications of transformers and three practical tasks"
sidebar_label: "3 · NLP and transformers"
sidebar_position: 3
slug: /bits/api-driven-cloud-architecture/session-8/nlp-and-transformers
description: "The session 8 deck in order, third part: what NLP is, understanding against generating language, the eight-step NLU pipeline, NLP tools, seven transformer applications, and sentiment analysis, translation and question answering with code."
tags: [bits, api, nlp, transformers, nlu, nlg]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** NLP lets a machine understand human language (NLU), act on it, and answer in human language (NLG); transformers now do most of the work, and one `pipeline` call is enough to try them.

:::tip Before you start
- [Hugging Face](/docs/bits/api-driven-cloud-architecture/session-8/hugging-face) for tasks, models and the pipeline idea.
- Reading time about 50 minutes, plus 10 minutes for the code.
- After this chapter you can:
  - separate NLU from NLG and name the techniques under each;
  - run the first four pipeline steps and say what stemming does that lemmatization does not;
  - name seven transformer applications;
  - run sentiment analysis, translation and question answering in a few lines.
:::

:::note Source and status
- Source: the class of 19 December 2026 and the deck "Lecture 8". **Headings are the slide titles, in deck order.**
- The code ran with Python 3.9, nltk (installed for this chapter), torch 2.2.2 and transformers 4.51.3, plus `sentencepiece` and `sacremoses` for the translation model.
- Of the eight pipeline steps, steps 1 to 3 and 5 are run below. Spell check, conversational context and figures of speech are described only.
- The course Colab notebook linked in the deck was not opened. The code here follows the calls shown on the slides.
:::

## In 30 seconds

- You type "BITS Pilani" into a search box. The system must work out that this is an institution and that you want information about it. You tell a speaker "play me Kishore Kumar songs". It must turn speech into text, find the singer, and decide the action is "play".
- Everyday example: a spam filter reads the word "lottery" and files the e-mail in the spam folder.
- Analogy: NLU is the ear and the understanding, NLG is the mouth.
- From the run: stemming turns "studies" into "studi", which is not a word. Lemmatization turns it into "study".

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| NLP | Computer science, linguistics and AI combined so machines work with human language | A search box, a chatbot |
| NLU | Natural language understanding: meaning and intent | Intent: play music |
| NLG | Natural language generation: producing human-readable text | A reply sentence |
| Token | A piece of text: a word, sub-word or punctuation mark | "playing" |
| Stemming | Cutting suffixes by rule | playing to play |
| Lemmatization | Reducing a word to a real dictionary form | better to good |
| Stop word | A very frequent word with little information | the, is, in |
| NER | Labelling people, organisations, places, dates | Hyderabad is a place |

## NLP

**NLP** stands for natural language processing. It is a subfield of computer science, human language (linguistics) and artificial intelligence. It is the technology machines use to understand, analyse, manipulate and interpret human language.

<Infographic src="/img/bits-api/s8-nlp-venn.png" alt="Venn diagram: NLP sits where computer science, artificial intelligence and human language meet" caption="NLP is the overlap of three disciplines." />

Human language is hard because the same word can have several meanings, a sentence can be ambiguous, and context can change the meaning. NLP is meant to solve these problems so computers can understand, analyse and generate language. Chatbots, search engines, translators, grammar checkers and virtual assistants are all NLP.

## Basics of NLP

A user can give a machine two kinds of input: **text or speech**. The machine must first understand the human speech to act on it.

- The user types a message "BITS Pilani" in a Google search. The system identifies the words, recognises an institution name, and infers the user wants more information about it.
- The user tells Alexa "Play me Kishore Kumar songs". The system converts speech into text, understands the sentence, identifies the singer and determines the action: play the music.

In both examples the machine must understand the **syntax** (grammatical structure), **semantics** (meaning), **context** and **intent** of the statement to give a favourable reply.

## Components of NLP

<Infographic src="/img/bits-api/s8-nlu-nlg.png" alt="NLP splits into natural language understanding, which understands the human speech, and natural language generation, which processes and acts" caption="NLU takes language in; NLG sends language out." />

NLP has two major components.

- **NLU** (natural language understanding) understands human language and the intent. It focuses on what the user means: it extracts the meaning and identifies the intent and entities.
- **NLG** (natural language generation) produces meaningful human language. It focuses on a meaningful response in human-understandable language.

In a conversation system, NLU interprets the request and performs the required action. NLG communicates the result. NLU is more the input side and NLG the output side.

### Understand the text (NLU)

NLU needs the syntax, context, sentiment, semantics and intent from the text. It has two kinds of analysis:

| | Syntactic analysis | Semantic analysis |
| --- | --- | --- |
| About | The grammatical organisation of the text: its structure | The meaning |
| Techniques | Lemmatization, stemming, word segmentation, part of speech tagging | Named entity recognition (NER), word sense disambiguation |

Syntactic analysis focuses on the language. Semantic analysis focuses on meaning.

**Syntactic techniques**

- **Stemming** removes a prefix or suffix, using rules, to reduce words. "Playing" loses "ing" and the stem is "play". "Played" loses "ed" and the stem is "play". "Studies" gives "study" in the class example. The resulting stem **may not be a valid dictionary word**.
- **Lemmatization** reduces a word to a meaningful **dictionary-based form**. "Running" gives "run". "Studies" gives "study". "Better" means "good", so the lemma is "good". It uses linguistic information and needs grammatical context.
- **Word segmentation** divides text into meaningful words or units.
- **Part of speech (POS) tagging** identifies the grammatical category of each word: a name is a proper noun, then there are verbs, nouns and so on.

**Semantic techniques**

- **Named entity recognition** identifies named entities: people, organisations, locations, and also dates.
- **Word sense disambiguation (WSD)** identifies the correct meaning of a word from its context. A word with two meanings gets the right one from how it is used in the sentence.

### Code you can run: stemming, lemmatization and the first pipeline steps

The block shows the five words of the class, then runs normalisation, tokenisation, stop word removal and stemming or lemmatization on one sentence, then POS tags.

```python
import nltk
for pkg in ["punkt_tab", "stopwords", "wordnet", "averaged_perceptron_tagger_eng"]:
    nltk.download(pkg, quiet=True)
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import string

ps, wl = PorterStemmer(), WordNetLemmatizer()
print("word       stem     lemma")
for w, pos in [("playing", "v"), ("played", "v"), ("studies", "n"), ("running", "v"), ("better", "a")]:
    print(f"{w:10} {ps.stem(w):8} {wl.lemmatize(w, pos)}")

raw = "  The Weather IS pleasant, and the kids were PLAYING outside!!  "
step1 = " ".join(raw.lower().translate(str.maketrans("", "", string.punctuation)).split())
tokens = word_tokenize(step1)
stops = set(stopwords.words("english"))
kept = [t for t in tokens if t not in stops]
print("1 normalised  :", step1)
print("2 tokens      :", tokens)
print("3 no stopwords:", kept)
print("5 stems       :", [ps.stem(t) for t in kept])
print("5 lemmas      :", [wl.lemmatize(t, "v") for t in kept])
print("POS tags      :", nltk.pos_tag(word_tokenize("Sophia visited Hyderabad in December")))
```

**Reading the output**

```text
word       stem     lemma
playing    play     play
played     play     play
studies    studi    study
running    run      run
better     better   good
1 normalised  : the weather is pleasant and the kids were playing outside
2 tokens      : ['the', 'weather', 'is', 'pleasant', 'and', 'the', 'kids', 'were', 'playing', 'outside']
3 no stopwords: ['weather', 'pleasant', 'kids', 'playing', 'outside']
5 stems       : ['weather', 'pleasant', 'kid', 'play', 'outsid']
5 lemmas      : ['weather', 'pleasant', 'kid', 'play', 'outside']
POS tags      : [('Sophia', 'NNP'), ('visited', 'VBD'), ('Hyderabad', 'NNP'), ('in', 'IN'), ('December', 'NNP')]
```

- "playing" and "played" both give "play". "running" gives "run".
- **"studies" gives the stem "studi", not "study".** That is exactly the case where a stem is not a dictionary word. The lemmatizer returns "study". The same happens to "outside": stem "outsid", lemma "outside".
- "better" stays "better" under the stemmer and becomes "good" under the lemmatizer, because the lemmatizer was told it is an adjective (`"a"`).
- Stop word removal shrank ten tokens to five: `weather, pleasant, kids, playing, outside`.
- POS tags: "Sophia", "Hyderabad" and "December" are tagged NNP, a proper noun. "visited" is VBD, a past-tense verb.

:::note Correction
In the class example the stem of "studies" is given as "study". The Porter stemmer gives "studi". "Study" is the lemma. The difference is the point of the comparison.
:::

**Line by line**

- `wl.lemmatize(w, pos)` needs the part of speech: `v` verb, `n` noun, `a` adjective. Without it the lemmatizer assumes a noun and "better" would stay "better".
- `str.maketrans("", "", string.punctuation)` deletes every punctuation character in one pass.
- `nltk.pos_tag` needs a tokenised list, so the sentence is tokenised first.

## Components of NLP: NLG

**NLG** produces meaningful sentences in human-understandable text. Four model types are used for language generation.

| Model | How it generates |
| --- | --- |
| Markov chain | Predicts the next state from the current state. For "the weather is" it may predict "pleasant". It builds simple sequences, but has limited ability for long-range context. It works for small sentences |
| Recurrent neural network (RNN) | Processes sequential data by keeping a hidden state that holds information from earlier input and passes it from one step to the next |
| Long short-term memory (LSTM) | For long sequences. Gates and memory cells decide what to retain, what to forget and what to output |
| Transformer | Uses attention to capture relationships between tokens |

### Code you can run: a Markov chain

The block counts which word follows which in a small corpus, then samples a sentence.

```python
import random
from collections import defaultdict, Counter

corpus = ("the weather is pleasant . the weather is cold . the weather is pleasant today . "
          "the kids are playing . the kids are happy . the weather is nice .").split()
table = defaultdict(Counter)
for a, b in zip(corpus, corpus[1:]):
    table[a][b] += 1
print("after 'is':", dict(table["is"]))
total = sum(table["is"].values())
print("P(pleasant | is) =", round(table["is"]["pleasant"] / total, 3))
random.seed(3)
word, out = "the", ["the"]
for _ in range(7):
    choices = table[word]
    word = random.choices(list(choices), weights=choices.values())[0]
    out.append(word)
print(" ".join(out))
```

**Reading the output**

```text
after 'is': {'pleasant': 2, 'cold': 1, 'nice': 1}
P(pleasant | is) = 0.5
the weather is pleasant today . the weather
```

- After "is", the corpus has "pleasant" twice, "cold" once and "nice" once, so P(pleasant given is) is 2 out of 4, which is 0.5.
- The sampled text "the weather is pleasant today . the weather" is fluent for a few words. The chain only sees the current word, which is why it loses long-range context. "the weather" ends the output with no idea a sentence just finished.

**Line by line**

- `zip(corpus, corpus[1:])` pairs each word with the next.
- `random.choices(..., weights=...)` picks the next word in proportion to its count. The seed makes the result repeatable.

## Sample NLP Pipeline for NLU

<Infographic src="/img/bits-api/s8-nlp-pipeline.png" alt="Flow of eight NLU processing steps: normalization, tokenization, stop words removal, spell check, stemming or lemmatization, conversational context, named entity recognition, figures of speech determination" caption="Read left to right, then down. Each step cleans or enriches the text for the next." />

The pipeline has **eight** processing stages.

1. **Normalization.** Standardise the input: convert to lower case, remove punctuation, unnecessary spaces and special characters.
2. **Tokenization.** Divide the cleaned text into tokens: words, sub-words, or characters and punctuation.
3. **Stop words removal.** Remove frequently occurring words (the, is, in, to) that carry very limited information. What is left are the more informative words.
4. **Spell check.** Correct spelling errors, for example a doubled letter where one belongs.
5. **Stemming or lemmatization.** Convert words to a base form: "running" to "run".
6. **Conversational context.** Understand the relationship between the word and the sentence.
7. **Named entity recognition.** Find person, organisation, location and date names.
8. **Figures of speech determination.** Find idioms, metaphors and sarcasm, to reach the finally intended meaning.

:::note Correction
In the recording, the stop words step is described as leaving "some stop words" behind. It removes them, and what is left are the **content words**. The code above shows 10 tokens becoming 5.
:::

## Tools for NLU

| Tool | Notes |
| --- | --- |
| Stanford CoreNLP | Linguistic analysis: parsing, sentiment analysis, POS tagging. A Java-based toolkit that can be used from Python |
| NLTK (Natural Language Toolkit) | A Python library with NLP techniques |
| spaCy | A Python NLP library for practical, efficient language processing |
| Apache OpenNLP | An open source Java NLP library |

## Application of Transformers in NLP

Earlier NLP systems depended on manually designed features, linguistic rules and sequential neural networks. **Transformers** learn contextual representations with attention, and can be pre-trained on large data sets. That is why they are used widely across NLP tasks.

## Applications of Transformers in NLP

<Infographic src="/img/bits-api/s8-transformer-apps.png" alt="Transformers at the centre with seven applications around it: text classification, text summarization, entity recognition, text generation, translation, language modeling, question answering" caption="Seven applications of transformers in NLP." />

Seven major applications:

1. Text classification: assign a label to a text.
2. Text summarisation: reduce a document to a shorter form.
3. Question answering.
4. Language modelling.
5. Entity recognition.
6. Translation.
7. Text generation.

## Applications of Transformers (NLP): question answering and spam detection

<Infographic src="/img/bits-api/s8-qa-spam.png" alt="A virtual assistant answering a question, and an e-mail passing through a machine learning NLP model that sends it to spam or to the inbox" caption="Left: question answering. Right: spam detection routes mail to the spam folder or the inbox." />

- **Question answering** focuses on building systems that automatically answer questions asked by humans in natural language. Examples are virtual assistants (Alexa, Google Mini). There are two approaches:
  - **Extractive** question answering finds the answer directly in a given passage.
  - **Generative** question answering generates the response from the available context.
- **Spam detection** detects unwanted e-mails reaching a user's inbox. An NLP classification model analyses words such as "lottery", "congratulations" or "prize". Spam goes to the spam folder, otherwise to the inbox.

## Applications of Transformers (NLP): sentiment analysis

<Infographic src="/img/bits-api/s8-sentiment.png" alt="Four emoji faces showing different emotions with a description of sentiment analysis" caption="Sentiment analysis maps text to a mood: positive, negative or neutral." />

**Sentiment analysis**, also called **opinion mining**, combines NLP and statistics. It assigns values to the text (positive, negative or neutral) and identifies the mood or emotion of the context: happy, sad, angry, fear. If you love a product, the sentiment is positive.

:::note Correction
The slide lists the three values as "positive, negative, or natural". The third value is **neutral**.
:::

## Applications of Transformers (NLP): machine translation

<Infographic src="/img/bits-api/s8-translation.png" alt="A mental health chatbot sentence in English translated by a machine translation model into Kannada" caption="Source language in, target language out." />

**Machine translation** translates text or speech from one natural language to another. In the example, a chatbot giving health support has its English sentence passed through a machine translation model. The source language is English. The model processes the source context. The target language is Kannada (Hindi in other cases).

## Applications of Transformers (NLP): text generation

<Infographic src="/img/bits-api/s8-text-generation.png" alt="A box of generated text with the caption Written by Transformer" caption="Text generation: the model writes the text." />

**Text generation** creates text automatically from user data and context. ChatGPT is the example.

## Applications of Transformers (NLP): summarisation, paraphrasing and grammar checking

<Infographic src="/img/bits-api/s8-summarisation.png" alt="A stack of books on the left, an arrow, and a short summary page on the right" caption="Summarisation reduces long text to a short version." />

- **Text summarisation** gives a shorter version of a longer text. There are two major approaches: **extractive** (select sentences from the text) and **abstractive** (write new sentences). Summariser tools: Summarize Bot, Resoomer, SMMRY.
- **Text paraphrasing** rewrites text in different words while preserving the meaning. Tools: Quillbot, Spinbot, Grammarly, GoParaphrase.
- **GEC (grammatical error checking)** corrects sentences whose grammar is wrong. Grammarly is the example.

## Practical NLP with Transformers

Three tasks follow, using the Hugging Face `pipeline`, the **high-level API**.

### NLP Task 1: Sentiment Analysis

Under the Hugging Face category **text classification**. The deck's usage example:

```python
from transformers import pipeline
classifier = pipeline('sentiment-analysis', model='distilbert-base-uncased-finetuned-sst-2-english')
result = classifier("I love this movie!")
print(result)
```

That is the first call of the block in [AI and cognitive services](/docs/bits/api-driven-cloud-architecture/session-8/ai-and-cognitive-services). It printed `POSITIVE` at 0.9999 for "I love this movie!". The three sentences compared:

<Infographic src="/img/bits-api/s8-sentiment-confidence.png" alt="Horizontal bars showing the confidence of the sentiment label for three sentences: 0.9999 positive, 0.9998 negative, 0.5937 positive" caption="The dashed line is 0.5, the point of a coin-flip. The third sentence barely clears it." />

The class notebook can run on a T4 GPU runtime if needed. The pipeline also runs on a CPU.

### NLP Task 2: Language Translation

The model is `Helsinki-NLP/opus-mt-en-hi`. The way to find the code: read the model card, then choose "Use this model" and "Transformers" to view code.

```python
from transformers import pipeline
tr = pipeline("translation", model="Helsinki-NLP/opus-mt-en-hi")
```

```python
from transformers import pipeline
import warnings
warnings.filterwarnings("ignore")
tr = pipeline("translation", model="Helsinki-NLP/opus-mt-en-hi")
for t in ["Good morning", "How are you today?"]:
    print(t, "->", tr(t)[0]["translation_text"])
```

**Reading the output**

```text
Good morning -> सुप्रभात
How are you today? -> आज आप कैसे हैं?
```

"Good morning" became a single Hindi word, "सुप्रभात". "How are you today?" became "आज आप कैसे हैं?". Check the result with a Hindi reader before using it: the run shows the call works, not that the translation is the best one.

**Line by line**

- The `pipeline("translation", ...)` call picks the right pre- and post-processing for a translation model.
- This model needs two extra packages: `sentencepiece` and `sacremoses`. Without `sentencepiece` the call stops with a "tokenizer cannot be instantiated" error.

### NLP Task 3: Question Answering

The model is `distilbert/distilbert-base-uncased-distilled-squad`. The question answering run is in the first chapter's block: for the context "BITS Pilani was founded in Pilani, Rajasthan. The course API Driven Cloud Native Solutions has sixteen contact sessions." the answer to "Where was BITS Pilani founded?" was `Pilani, Rajasthan` (score 0.7232, characters 27 to 44), and to "How many contact sessions does the course have?" it was `sixteen` (score 0.7977).

This is **extractive** question answering: the answer is a span cut from the passage, which is why the output includes character positions. The model was distilled from BERT on SQuAD.

## Common mistakes

- **"Stemming and lemmatization are the same."** Both shrink words. A stem is cut by rules and can be a non-word ("studi"). A lemma is a dictionary form ("study", "good"). Use a lemmatizer when you need real words.
- **"Remove stop words always."** It feels like cleaning. For sentiment, "not" is often on a stop word list, and removing it flips the meaning. Check the list.
- **"NER and text classification are the same."** One labels spans, the other labels the whole text.
- **"A pipeline is only for the first four steps."** The deck's eight steps include spell check, context, NER and figures of speech, which this chapter did not run.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Which is NLU and which is NLG: a model that finds the intent of "play Kishore Kumar songs", a model that writes the reply?</summary>

Finding the intent is NLU. Writing the reply is NLG.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> List the eight steps of the NLU pipeline in order.</summary>

Normalisation, tokenisation, stop word removal, spell check, stemming or lemmatisation, conversational context, named entity recognition, figures of speech determination.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Give the stem and the lemma of "studies" and "better". Which is a valid word?</summary>

With the Porter stemmer and a WordNet lemmatiser: "studies" gives stem "studi" and lemma "study"; "better" gives stem "better" and lemma "good" (as an adjective). The lemmas are valid dictionary words. The stem "studi" is not.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why does a Markov chain lose long-range context, and which NLG model fixes it?</summary>

It predicts the next word from the current word only. RNNs keep a hidden state, LSTMs add gates and memory cells for long sequences, and transformers use attention to link any tokens.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> A sentiment model returns POSITIVE 0.59 for a review. What would you do?</summary>

Treat it as uncertain. Set a threshold (for example 0.8) and route lower scores to a person, test other models on labelled examples from your domain, and consider fine-tuning if your domain differs from the model's training data.

</details>

## Go deeper

- NLTK documentation (stemmers, lemmatisers, POS tagger). Not re-opened for these notes.
- Hugging Face `pipeline` documentation for the sentiment, translation and question answering tasks.

## Check yourself

- I can explain NLU and NLG, and name two techniques under each kind of NLU analysis.
- I can list the eight pipeline steps and run the first four.
- I can name the seven transformer applications and the two kinds of summarisation and question answering.
- I can call a Hugging Face pipeline for three tasks.

## Where to go next

Next: [Computer vision, speech recognition and the Sophia case study](/docs/bits/api-driven-cloud-architecture/session-8/vision-speech-and-sophia). Related: [Hugging Face](/docs/bits/api-driven-cloud-architecture/session-8/hugging-face).
