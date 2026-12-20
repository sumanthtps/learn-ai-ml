---
id: bits-api-s7-generations
title: "Generations of machine learning, transfer learning, transformer models and the types of machine learning"
sidebar_label: "2 · Generations and transfer learning"
sidebar_position: 2
slug: /bits/api-driven-cloud-architecture/session-7/generations-transfer-transformers
description: "The session 7 deck in order, second part: three generations of machine learning, the algorithms of each, transfer learning with a reader question on how it works, the four transformer models, and regression against classification."
tags: [bits, api, deep-learning, transfer-learning, transformers]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Machine learning moved from algorithms fed hand-made features, to neural networks that find their own features, to reusing a pre-trained model and fine-tuning it on a small task.

:::tip Before you start
- [Machine learning, complexity and bias-variance](/docs/bits/api-driven-cloud-architecture/session-7/ml-complexity-bias-variance) for what a model is and why data, model and code all change.
- Reading time about 50 minutes, plus 5 minutes for the code.
- After this chapter you can:
  - name the algorithms of each generation and what suits them;
  - explain transfer learning, pre-training, fine-tuning and the head;
  - choose regression or classification for a problem.
:::

:::note Source and status
- Follows the class of 12 December 2026 and the deck "Lecture 7", slide titles in deck order.
- The code ran with Python 3.9, scikit-learn 1.6.1 and numpy 1.26. It uses the digits data set bundled with scikit-learn.
- The model sizes and data-set sizes in the transformer table are the deck's figures. They were not checked against the model papers.
- There was no quiz. The practice questions are written for this site.
:::

## In 30 seconds

- Generation 1: you tell the algorithm what to look at (ear shape, nose size). Generation 2: the network works that out from pixels. Generation 3: you borrow a network that already learned from millions of images.
- Everyday example: hiring someone who already speaks the language, instead of teaching a child from birth.
- Analogy: transfer learning is the same engine in a new car body. Only the last part, the head, is replaced.
- Result in this chapter's code: borrowing is not automatic. A base trained on digits 0 to 4 did worse than a plain classifier on digits 5 to 9.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Feature engineering | Choosing the inputs that matter by hand | Ear shape, nose shape |
| Pre-training | Training on a large, general data set | Millions of images |
| Fine-tuning | Training a pre-trained model further on a small task | Cats and dogs only |
| Head | The last layer that gives the task's output | A new cat-or-dog layer |
| Transformer | A network architecture built on attention | BERT, GPT |
| Regression | Predicting a continuous value | A house price |
| Classification | Predicting a class label | Spam or not spam |

## Machine Learning Generations

- Machine learning has evolved. Starting with traditional machine learning, it progressed to deep learning and then to pre-trained models. There are **three generations**.

## Three Generations of ML

- **Generation 1: basic machine learning.** The traditional algorithms, with manually selected features.
- **Generation 2: deep learning.** Artificial neural networks that automatically learn features.
- **Generation 3: transfer learning and transformers.** The knowledge of pre-trained models is reused.

<Infographic
  src="/img/bits-api/s7-three-generations.png"
  alt='Three columns. Generation 1: a photo of a cat, you pick features such as ear shape, then an algorithm gives a label. Generation 2: raw pixels pass through layers for edges and colours, shapes and textures, ears eyes and face, then an output. Generation 3: pre-train on millions of images, get a pre-trained model, fine-tune on a few cats and dogs.'
  caption="Where to look: 1. in the left column a person chooses the features. 2. in the middle the layers learn them from pixels. 3. on the right the first two steps are borrowed and only the last is done on your data."
/>

## Gen 1. Basic Machine Learning

- With raw data, such as images of a cat and a dog, you extract features by **manual feature engineering**. You identify the important features and give them to a machine-learning algorithm.
- To tell cats from dogs, you identify the ear shape, the size and the nose shape yourself. The algorithm learns the pattern from those features and classifies new animals.
- The algorithms that classify:
  - **Naive Bayes.** A classification algorithm based on probability, P(A given B). It finds which class is most probable for the input features. In spam detection, an e-mail with words such as "lottery" and "winner" gets a probability of being spam and of not being spam. It is also used for sentiment analysis, and it is very efficient.
  - **Decision tree.** A tree-like structure of decisions. In loan approval: if the monthly salary is above some amount and the credit score is good, the answer is yes, otherwise no. It has a root node, internal nodes, branches and leaves, and uses information gain and Gini impurity. It is used for loan classification and fraud detection.
  - **Random forest.** An ensemble learning algorithm: it combines multiple models to get a more reliable prediction. A decision tree is a single tree. A random forest creates several trees using randomised samples and feature selection.
  - **Support vector machine (SVM).** It finds the best boundary that separates the classes. Of the many boundaries that could separate cats and dogs, it finds the one with the maximum margin. It uses kernel functions for non-linear problems, and suits image classification and pattern recognition.
  - **K-nearest neighbours (KNN).** It classifies a new data point by its K nearest neighbours, using Euclidean distance between the new point and the training points.
  - **Logistic regression.** Despite the name it is used for classification. It estimates the probability that an input belongs to a class.
- Strengths: traditional machine learning works well with **smaller, structured** data sets and needs fewer computing resources.
- Its performance depends on the **quality of the engineered features**.

### Worked example: naive Bayes by hand

1. Say 40% of e-mails are spam and 60% are not.
2. The word "lottery" appears in 30% of spam and 2% of other mail. "Winner" appears in 25% of spam and 3% of other mail.
3. Spam score: 0.4 × 0.30 × 0.25 = **0.03**. Not-spam score: 0.6 × 0.02 × 0.03 = **0.00036**.
4. P(spam | both words) = 0.03 / (0.03 + 0.00036) = **0.9881**.

```python
p_spam, p_ham = 0.4, 0.6
p_word = {"lottery": (0.30, 0.02), "winner": (0.25, 0.03)}
spam_score, ham_score = p_spam, p_ham
for word, (given_spam, given_ham) in p_word.items():
    spam_score *= given_spam
    ham_score *= given_ham
    print(f"after '{word}': spam {spam_score:.5f}, not spam {ham_score:.5f}")
print("P(spam | lottery, winner) =", round(spam_score / (spam_score + ham_score), 4))
```

Output:

```text
after 'lottery': spam 0.12000, not spam 0.01200
after 'winner': spam 0.03000, not spam 0.00036
P(spam | lottery, winner) = 0.9881
```

**Reading the output.**

- Each word multiplies the scores. The spam score falls from 0.12 to 0.03, but the not-spam score falls much faster.
- The final 0.9881 matches the hand calculation.
- The "naive" part is treating the words as independent. That is why the scores simply multiply.

## Gen 2. Deep Learning

- Deep learning is a subset of machine learning based on artificial neural networks (ANNs). The networks have many layers, hence "deep", and **automatically learn features** from the data.
- The cat and dog example: give thousands of images directly to the network. Do not specify the ear shape, the nose shape or the tail length. The network learns them progressively.
  - The **input layer** gets the raw pixels.
  - Hidden layers learn edges, then colours, then shapes and textures.
  - Deeper layers learn ears, eyes and the face.
  - The **output layer** gives the animal.
- It is automatic feature extraction.
- The architectures:
  - **CNN**, the convolutional neural network, for image processing and video analysis. A convolution layer has filters that detect edges and features. After it comes a pooling layer that reduces the dimensions, with an activation function, and finally a classification layer.
  - **RNN**, the recurrent neural network, for sequential data: natural language processing, speech and time series. It keeps a hidden state that carries information from previous inputs.
  - **LSTM**, long short-term memory, learns long-term relationships in sequential data. It has input, output and forget gates.
- Strengths: deep learning works well with **unstructured data** (images, video, audio, text) and learns features and patterns automatically.
- Costs: it often needs training from scratch on a very large data set, so it needs more computing power and longer training time.

:::note Correction
- The recording says an RNN "uses a feed-forward neural network". An RNN is a recurrent network: its hidden state loops back from one step to the next. A feed-forward network has no such loop.
:::

## Gen 3. Transfer Learning / Transformers

- This generation uses **pre-trained models** trained on large data sets, and fine-tunes them for specific tasks.
- Transfer learning and transformers let models learn effectively with **less data and less training time**.
- The deck's examples are ChatGPT-class models for natural language tasks such as sentiment analysis, language translation and text summarisation.
- Both transfer learning and transformers are grouped under generation 3 because they are very important in modern machine learning.
- Transfer learning is a **training technique**. A transformer is a **neural-network architecture**.
- The advantages: you reuse pre-trained models, so the task-specific training time, the computing requirement and the amount of labelled data all fall. The machine reuses previously learned knowledge for a new task.
- Summary of the three: basic machine learning uses traditional algorithms. Deep learning uses multi-layer ANNs to extract features from raw data. Transfer learning reuses the knowledge of a pre-trained model for new tasks, with less training time and data.

## Transfer Learning

- Transfer learning is a deep-learning technique. A model is first **pre-trained on a data-rich task** and then **fine-tuned on a downstream task**. It has become a powerful technique in natural language processing, and has led to a diversity of approaches, methodologies and practices.
- Start with a large data set, perhaps millions of images, and do pre-training. The result is a pre-trained model that understands shapes, edges and features.
- That knowledge is transferred to a smaller, task-specific data set, such as cats against dogs, and the model is fine-tuned. The result is a fine-tuned model.
- Take a neural network trained on millions of images of cars, trees, animals, buildings, flowers and vehicles.
  - It understands the basics: every image has edges, shapes, colours and textures.
  - You want to classify only cats and dogs.
  - Instead of training a completely new network, you reuse the pre-trained model and adapt it with a smaller data set of cats and dogs.
- Two concepts:
  - **Pre-training**: training a model on a large, general-purpose data set.
  - **Fine-tuning**: training a pre-trained model further on a specific task's data set, to adapt it to that task.
- The final result is a specialised trained model.

<Infographic
  src="/img/bits-api/s7-ml-transfer-learning-task1-task2.png"
  alt='Task 1: Data1 goes into Model1, then a Head, then Predictions1. A knowledge transfer arrow leads down to Task 2: Data2 goes into the same Model1, then a New Head, then Predictions2.'
  caption="Where to look: 1. Model1 is identical in both tasks. 2. the data changes from Data1 to Data2. 3. the head changes to a new head because the second task needs a different prediction."
/>

### Reading the diagram

- A model is developed for **task one**. It is reused for **task two**. Instead of training a completely new model for every problem, the knowledge of an existing trained model is reused and adapted to another task.
- The two tasks are connected by a process: **knowledge transfer**.
- Model1 is the same in both tasks, the original model reused.
- **Data changes.** Data1 is the original data set. It may hold millions of images of cats, trees, cars and dogs. The aim of task one is to identify which object is in an image.
- **The head changes.** The new task needs a different prediction, so the original head is replaced by a new head. Model1 is the main neural network that learned the important features from Data1.

### Question: how is the learning done with two tasks and one model?

- The learning reuses the **weights of the pre-trained model**, and then trains further with a new data set.
- First comes pre-training on a large data set. Then the pre-trained model is loaded. It reuses the learned weights and biases.
- The original head is replaced with a new head: a new task-specific output layer.
- You decide which weights to **freeze** and which to **unfreeze**. That is, you decide which weights will be updated.
- Then you train with the second data set.

### Question: which algorithm is used to learn the weights?

- A reader asks it this way. A model was built to understand car speed. Can the same model be used to understand a user's behaviour, such as how they accelerate and brake? These are two completely different data sets. Would the weights be frozen, a different head used, and the new data set trained? Which algorithm learns the weights?
- It is **not a single algorithm**. Transfer learning is a **training technique** that reuses the knowledge of a previously trained model. It is not itself an algorithm.
- In deep-learning-based transfer learning, ordinary training is used: backpropagation and gradient descent.
- The model depends on the problem. Image classification uses a CNN. Natural language processing uses BERT, GPT or T5. Sentiment analysis may use BERT. Time series may use an RNN or an LSTM.
- What happens in the actual learning:
  1. Load the pre-trained model. It reuses the existing weights.
  2. It generates a prediction: the **forward propagation**.
  3. The prediction error is calculated with a **loss function**.
  4. **Backpropagation** calculates the gradient from that loss.
  5. An **optimisation algorithm** updates the weights.
  6. Repeat until the training is complete.
- The reader says the follow-up was about something different and will search for it.

:::note Added for this site
- The car-speed example has a deeper answer: transfer works when the two tasks share structure. Edges in a photo help with another photo task. They do not help with a table of acceleration readings. For that, you would pre-train on similar sensor data.
:::

### Does borrowing always help? An experiment

The code below trains a small network on digits 0 to 4 (task one). It then freezes that network, keeps its hidden layer as features, and trains a new head for digits 5 to 9 (task two) from very few labelled examples. It compares the result with a plain classifier on the raw pixels.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

X, y = load_digits(return_X_y=True)
X = X / 16.0
t1, t2 = y < 5, y >= 5
base = MLPClassifier(hidden_layer_sizes=(32,), max_iter=300, random_state=0).fit(X[t1], y[t1])
feat = lambda d: np.maximum(0, d @ base.coefs_[0] + base.intercepts_[0])
X2, y2 = X[t2], y[t2]
print("task 1 accuracy", round(base.score(X[t1], y[t1]), 3))
print("per class | raw pixels head | frozen base + new head   (mean of 10 draws)")
for per_class in (1, 2, 5, 20):
    a, b = [], []
    for seed in range(10):
        order = np.random.default_rng(seed).permutation(len(y2))
        test, pool = order[:300], order[300:]
        tr = np.concatenate([pool[y2[pool] == c][:per_class] for c in range(5, 10)])
        a.append(LogisticRegression(max_iter=2000).fit(X2[tr], y2[tr]).score(X2[test], y2[test]))
        b.append(LogisticRegression(max_iter=2000).fit(feat(X2[tr]), y2[tr]).score(feat(X2[test]), y2[test]))
    print(f"{per_class:>9} | {np.mean(a):15.3f} | {np.mean(b):24.3f}")
```

Output:

```text
task 1 accuracy 1.0
per class | raw pixels head | frozen base + new head   (mean of 10 draws)
        1 |           0.734 |                    0.594
        2 |           0.855 |                    0.693
        5 |           0.910 |                    0.787
       20 |           0.952 |                    0.894
```

**Reading the output.**

- The base reaches accuracy 1.0 on its own task.
- On task two the plain classifier wins in every row: 0.734 against 0.594 with one example per class, and 0.952 against 0.894 with 20.
- The surprise: borrowing hurt. The base only ever saw digits 0 to 4, so its 32 hidden features keep what separates those five digits and throw away what separates 5 to 9.
- Real transfer learning works because the source data is huge and varied, and the source task is close to the target. A five-class base on 64 pixels is neither.
- Not tested: fine-tuning the base weights instead of freezing them, and a base trained on far more data.

<Infographic
  src="/img/bits-api/s7-transfer-result.png"
  alt='Grouped bars of accuracy on digits 5 to 9 for 1, 2, 5 and 20 labelled examples per class. The plain classifier on raw pixels scores 0.734, 0.855, 0.910 and 0.952. The frozen base plus a new head scores 0.594, 0.693, 0.787 and 0.894.'
  caption="Where to look: 1. blue is the plain classifier. 2. orange is the borrowed base. 3. blue is higher in every group."
/>

**Line by line.**

- `base.coefs_[0]` and `base.intercepts_[0]` are the learned first-layer weights. `np.maximum(0, ...)` applies the ReLU, so `feat` gives the hidden-layer features.
- The loop draws 10 different random splits and averages, so one lucky split cannot decide the table.

## Transformer Architectural Models

- A transformer is a type of deep-learning architecture. It uses an **attention mechanism** to learn the relationships between the different parts of the input.
- Four important transformer models are used in natural language processing and transfer learning: BERT, GPT, T5 and RoBERTa. They are used for question answering, text summarisation, language translation, code generation and sentiment analysis.
- A transformer has two components.
  - The **encoder**: the input text goes through self-attention, then a feed-forward network, and the result is a contextual representation.
  - The **decoder**: the previous tokens go through masked self-attention, then a feed-forward network.

| Model | Company | What the deck says | Typical use |
| --- | --- | --- | --- |
| BERT, Bidirectional Encoder Representations from Transformers | Google | Base: 12 encoders, 768 hidden units. Large: 24 encoders, 1024 hidden units. Pre-trained on unlabelled text from BookCorpus (800M words) and English Wikipedia (2,500M words). | Machine translation, question answering |
| GPT, Generative Pre-trained Transformer | OpenAI | GPT-2: 1.5B parameters, a data set of 8 million web pages. GPT-3: 570 GB of text from textbooks and Wikipedia. GPT-Neo: an open-source version of GPT-3. GPT 3.5, 4 and 4o: the deck says ChatGPT 4.0 is trained on 1.76 trillion parameters. | Text generation or word prediction, question answering, summarisation |
| T5, Text-to-Text Transfer Transformer | not stated | | Question answering, language translation |
| RoBERTa, Robustly Optimised BERT Pre-training Approach | Facebook | Trained on 360 GB of text | Multi-class text classification |

- **BERT.** Designed for understanding the meaning and context of text. It is **bidirectional**: it considers the context of words that come both before and after a word.
- **GPT.** It generates text by predicting the next token. It uses **autoregressive language modelling**, and that is how GPT learns.
- **T5.** A text-to-text model: translation, summarisation and similar problems are all framed as text in, text out.
- **RoBERTa.** A robustly optimised BERT, developed by Facebook. It uses the BERT encoder architecture.
- All of these models support the deep-learning libraries TensorFlow (Google) and PyTorch (Facebook).

:::warning Not verified
- The deck's sizes (such as 1.76 trillion parameters for ChatGPT 4.0) were not checked. Vendors do not publish all of them. Use them only as the deck's figures.
:::

## Machine Learning Types

- There are two types: **regression** and **classification**.
- **Regression** predicts continuous values. It maps the input or inputs to a continuous output variable. The algorithm is, for example, linear regression.
  - Based on the area of a house, the price increases. The model learns the relationship between area and price. As the area increases the price increases: a **linear** relationship between the input and the output.
  - There is also **non-linear** regression, where the relationship is not proportional and cannot be represented by a linear model.
- **Classification** predicts or classifies discrete values. It maps the input to a discrete output variable. It is **supervised** machine learning: there are labels, the possible outputs.
  - Examples: approved or rejected; positive, negative or neutral; spam or not spam.
  - **Binary** classification has exactly two classes, such as spam or not spam. **Multi-class** classification has more.
  - Logistic regression is the example algorithm. Linear regression predicts a continuous value. Logistic regression gives the **probability** of a class, and for the binary case it uses the sigmoid function.
- Datasets and models can be searched on Kaggle.

<Infographic
  src="/img/bits-api/s7-ml-regression-classification.png"
  alt='Two panels. Regression: predict continuous values, linear and non-linear regression, maps inputs to a continuous output variable, algorithm linear regression. Classification: predicts discrete values, binary or multi-class classifier, maps inputs to a discrete output variable, algorithm logistic regression.'
  caption="Where to look: 1. the left panel is regression and its output is a number. 2. the right panel is classification and its output is a label. 3. the bottom lines name an example algorithm for each."
/>

## Common mistakes

- **Treating transfer learning as an algorithm.** It is a training technique. The algorithms underneath are the usual ones: backpropagation and gradient descent.
- **Assuming borrowed features always help.** The code above shows a base that hurts. The source must be broad and close to the target.
- **Calling logistic regression a regression.** It predicts the probability of a class, so it is used for classification.
- **Hand-picking features for images in generation 2.** A network learns them. Hand-made features belong to generation 1.

## Practice questions

:::note Added for this site
- The recording had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> What is the difference between pre-training and fine-tuning?</summary>

- Pre-training trains on a large, general data set. Fine-tuning trains the pre-trained model further on a smaller, task-specific data set.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which generation does each belong to: SVM, CNN, BERT?</summary>

- SVM: generation 1. CNN: generation 2. BERT: generation 3 (a transformer used with transfer learning).

</details>

<details>
<summary><strong>Q3 (Medium).</strong> In transfer learning, what changes between task one and task two, and what stays the same?</summary>

- The model body stays the same (reused weights). The data changes, and the head is replaced with a new task-specific output layer.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Explain "freeze" and "unfreeze" the layers.</summary>

- Freezing a layer keeps its weights fixed. Unfreezing lets them be updated. You choose which weights train on the new data.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Spam is 40% of mail. A word appears in 20% of spam and 1% of other mail. Compute P(spam | word) by naive Bayes.</summary>

- Spam score: 0.4 × 0.20 = 0.08. Not-spam score: 0.6 × 0.01 = 0.006.
- 0.08 / (0.08 + 0.006) = 0.9302.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Case study: a bank wants to price houses and also to flag fraud. Choose regression or classification for each, and one algorithm.</summary>

- House prices: regression, for example linear regression.
- Fraud flag: classification, for example a decision tree or logistic regression.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> In the experiment above, the borrowed base lost. Give two ways to make transfer work better.</summary>

- Pre-train on far more, and more varied, data, and unfreeze some layers to fine-tune them instead of freezing everything.
- Choose a source task closer to the target.

</details>

## Go deeper

- The deck points to Kaggle for data sets and models. Its transformer table is the source of the model facts above, not re-checked.

## Check yourself

- I can name the algorithms of each of the three generations.
- I can explain pre-training, fine-tuning and the head, and what is frozen.
- I can choose regression or classification for a problem.

## Where to go next

- Next: [The machine-learning life cycle, evaluation metrics and SEMMA](/docs/bits/api-driven-cloud-architecture/session-7/life-cycle-metrics-semma).
