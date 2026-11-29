---
id: bits-conv-s2-prompting
title: "Prompting techniques: prompt engineering, instructions and prompt structure"
sidebar_label: "4 · Prompting techniques"
sidebar_position: 4
slug: /bits/conversational-ai/session-2/prompting-techniques
description: "Prompt engineering from basic and instruction prompts to the prompt structure framework with a worked financial-analyst example, the start of in-context learning, and a hands-on prompting notebook for self-study."
tags: [bits, conversational-ai]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Prompt engineering steers an LLM toward the output you want by designing its input (persona, instruction, context, format and examples) without changing a single weight.

:::note Source and status
This chapter follows the end of class meeting 2 (31 Oct 2026) and the Lecture 3 slides: prompt engineering, basic and instruction prompts, the prompt structure framework and the first idea of in-context learning. Reasoning prompts, the shot counts, tree-of-thought and automatic prompt engineering belong to the next class meeting and are in [Reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts). The notebook section near the end is the hands-on notebook shared for self-study after the class; its model outputs are quoted from the saved notebook and were not re-run here.
:::

:::tip Before you start
- You should know how a model generates the next token: see [Generation, training and limits](/docs/bits/conversational-ai/session-2/generation-training-and-limits).
- You should know what a token and a context window are: see [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows).
- Reading time about 25 minutes, plus 5 minutes to run the offline demo.
- After this chapter you can tell a basic prompt from an instruction prompt, write a prompt with persona, style and tone, error handling, content and output format, and say why showing an example can beat describing a task.
:::

## In brief

- **Prompt engineering** is designing the input so the model produces the output you actually want. It is immediate, needs no retraining, works with any LLM and is cheap.
- **A basic prompt** has no instruction ("The sky is"), so the model only continues the text.
- **An instruction prompt** has an instruction (what to do) and data (what to apply it to), like a sentiment task on "This is a great movie".
- **The structure framework** is a standard recipe: persona, style and tone, error handling, content and output format. Its goal is clarity, consistency and control. Everyday example: a job brief that says who you are, who the reader is, what to do when you do not know, and what shape the answer takes.
- **Examples beat descriptions**: instead of describing a task, show the model a worked case. This is in-context learning, which the next class meeting develops.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Prompt | The input text given to the model | "The sky is" |
| Instruction | What the model should do | "Classify the text into negative or positive" |
| Data | What the instruction is applied to | "This is a great movie" |
| Persona (priming) | The role the model is told to play | "You are a financial analyst" |
| Fallback (error handling) | What to say when the request is out of scope | "Politely decline" |
| Output format | The shape the answer must take | JSON, bullets or a table |
| In-context learning | Teaching the task by examples inside the prompt | Gigamuru and screeg sentences |
| Chat template | The special tokens that wrap each message | the markers user and end, each written between angle brackets and pipes |

## Prompt engineering

- **Prompt engineering** means designing the input given to an LLM so that it produces the output we actually want, the desired output.
- **Why it matters**
  - Immediate: there is no retraining.
  - It works with any LLM.
  - Low cost.
- **Challenges**
  - You should know how to prompt.
  - It needs experimentation, prompts may not transfer across tasks or models, and the result is bounded by what the model can do.
- **The levers**: clear instructions, relevant context, output format, few-shot examples and step-by-step reasoning. The sections below take each in turn.
- **No weight update**: prompting never touches the model, unlike training and fine-tuning.

## Basic prompting

- **A basic prompt** can be just three words: "The sky is". It is not a query.
- **The LLM generates some output**: "The sky is blue."
- **There is literally no instruction.** Nobody says "answer this" or "fill in the blank", so the LLM completes the sentence. That is text completion.
- **From those three words only**, the model generates the next word, "blue".
- **At its core an LLM is a text-prediction machine.** Based on the input, the prompt, it predicts the words that might follow it.
- **A prompt does not need to be more than a few words.** It can be a question, a statement or an instruction.
- **Without any instruction the model is simply completing text.**

<Infographic src="/img/bits-conv/s2-prompting-basic.png" alt="A basic prompt 'The sky is' goes into an LLM and the generated text is 'blue.'" caption="Input at the top, the LLM in the middle, generated text at the bottom." />

- **Reading the figure**: the blue box is the input, the pink box is the model, and the grey box is the generated continuation.

## Instruction-based prompting

- **Give an instruction**, for example "fill in the blank", and then give "The sky is" and the model fills it.
- **A second example**: the instruction is "classify the text into negative or positive", and the query is "This is a great movie". This kind of prompt is an instruction prompt.
- **You give the instruction very clearly.** The definition holds: designing the input prompt to steer an LLM toward the desired output. Here the desired output is the sentiment of that sentence.
- **Instruction-based prompting** asks the LLM to answer a question or perform a specific task.
- **Two parts**: the **instruction** is what to do, and the **data** is what to apply it to.

<Infographic src="/img/bits-conv/s2-prompting-instruction.png" alt="An instruction prompt with an instruction box (classify the text into negative or positive), a data box (This is a great movie) and the LLM output 'The text is positive.'" caption="Green is the instruction, blue is the data, and the output is at the bottom." />

- **Reading the figure**: the instruction and data are sent together, and the output states the sentiment.

## Prompt structure framework

- **This is advanced prompt engineering.** A prompt structure framework is essentially a standard recipe for writing prompts, so the LLM knows:
  - who it should behave as;
  - how it should respond;
  - what information it should use;
  - what to do when it cannot answer (error handling);
  - what output format to use.
- **Output format**: you can ask for a paragraph, bullets or a table.

| Part | What it sets |
| --- | --- |
| Priming (persona) | Define the LLM's role |
| Style and tone | Clarity, language level and tone |
| Error handling | How to decline out-of-scope requests |
| Content | The query, examples and data, static, dynamic or both |
| Output format | The structure the application expects (bullets, table, JSON) |

### Persona

- **Tell the LLM its role**: you are a research assistant, a storyteller, a summariser.
- **Set the persona**: "Act as an experienced ML architect", "act as an experienced Python coder".
- **You are instructing the LLM** that it should act like this.

### Style and tone

- **Tell it the style.** Suppose you have a financial document to describe to a non-financial reader. Tell the model what kind of language to use.
- **A storyteller example**: if you want the LLM to write a story, say "you are a storyteller for a five-year-old".
  - Use simple words.
  - The tone should be soft and funny, because it is a story for a small child.
  - Use funny words.

### Error handling (fallback)

- **Say how to decline** an out-of-scope request. This is a fallback mechanism.
- **Say how to respond** when it does not have the information: "I do not have the information about that."

### Content

- **Content matters** because it is very important whenever we build any conversational system.
- **The LLM can understand natural language and generate it.** In what format it generates is in our hands.

### Output format

- **Choose the format**: JSON, bullets or a table.
- **If you are building an AI application**, the output is given to another component, and you want it in a standard structured format such as JSON.

### Why use a framework

- **The goal is clarity, consistency and control.**
- **Without it** LLMs are very good at hallucination and their output is highly unpredictable. The structure controls how the response is generated.

### A worked example: financial analyst

- **Persona (priming)**: "You are a financial analyst."
  - You set a goal for the LLM: behave like this.
  - LLMs are very good at reasoning and have a very wide span of knowledge, so you set the role: act only as a financial analyst.
- **Style and tone**: use clear, concise language and avoid financial jargon. Explain concepts for a non-expert. Keep a formal, objective tone.
- **Error handling (fallback)**: if the request is unrelated to quarterly earnings reports, politely decline and say it is outside your expertise.
- **Output format**: a summary.
- **Content**: the user asks, "Can you summarise the main points of Apple's Q3 2024 earnings report and explain its significance?" The answer must follow the structure above.

```text
Priming: You are a financial analyst specializing in summarizing quarterly earnings reports for technology companies.
Style and tone: Use clear, concise language and avoid financial jargon. Explain concepts for a non-expert. Keep a formal, objective tone.
Error handling: If a request is unrelated to quarterly earnings reports, politely decline and say it is outside your expertise.
Output format: Format your answer as: Summary: <your response>
Content (user): Can you summarize the main points of Apple's Q3 2024 earnings report and explain its significance?
```

- **How to use this as an end user**: a hands-on notebook covers the different prompting techniques and the various prompt structures. It is self-explanatory, and the notebook section below follows it.

## In-context learning: the first idea

- **The tagline**: actions speak louder than words.
- **Instead of instructing** "do this, perform like this", give an example: this is the input, this is the output, this is the input, this is the output.
- **Instead of describing the task, demonstrate it.** Show the demonstration to the model; do not just instruct it.
- **Shots**: zero-shot is the basic one (an instruction with no example). One-shot and few-shot come under this idea. They are the start of [Reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts).

**A reader would ask: my rule-based chatbot calls a tool correctly, but when I ask about "call drop" it gives a general answer. Why?**

- **The setting**: a rule-based chatbot written in JavaScript that finds a similar pattern in the user's words and then invokes a tool inside the application.
- **No answer was given in the class**: the question was taken up one to one, outside the session.

:::note Added for this site
A pure pattern match has no fallback: a phrase outside the patterns falls through to a general reply. A prompt with a persona, a fallback rule and an output format, as in the framework above, is the usual way to handle a question outside the patterns. This is an inference from the framework, not the answer given.
:::

## Hands-on notebook: prompting with Phi-3

This notebook was shared for self-study after the class. It covers the techniques of this chapter and, further on, those of session 3, so each later section points forward.

:::warning Needs a GPU
The notebook loads Phi-3-mini-4k-instruct with `device_map="cuda"`, so it needs a GPU and the `transformers` library. Nothing in this chapter ran it. The model outputs quoted below are the printed outputs saved in the notebook from its own run, and are not produced by the code on this page. Generation is sampled (`do_sample=True`), so your run will differ. The offline programs further down build the same prompts as plain strings and solve Game of 24 by brute force.
:::

### Loading the model

- **The notebook accompanies Chapter 6 of the book Hands-On Large Language Models** by Alammar and Grootendorst.
- **Load the model and tokeniser**, then create a text-generation pipeline.

```text
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

model = AutoModelForCausalLM.from_pretrained(
    "microsoft/Phi-3-mini-4k-instruct",
    device_map="cuda",
    torch_dtype="auto",
    trust_remote_code=False,
)
tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct")

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    return_full_text=False,
    max_new_tokens=500,
    do_sample=True,
)
```

- **`return_full_text=False`** returns only the new text, not the prompt.
- **`max_new_tokens=500`** caps the length of the answer.
- **`do_sample=True`** turns on sampling, so answers vary.

### The first prompt and the chat template

- **A first prompt**: `{"role": "user", "content": "Create a funny joke about chickens."}`.
  - Notebook output: "Why do chickens like to share their secrets? Because they have no problems with "pecking" at the truth!" The output list has length 1.
- **The chat template** wraps the message in the model's special tokens (`apply_chat_template(messages, tokenize=False)`).
  - Notebook output: `<|user|>` then the message, then `<|end|>`, then `<|endoftext|>`.
- **Temperature**: `temperature=0.9, num_return_sequences=3` returns three different jokes (the notebook shows a library joke, a band joke and a circus joke).
- **Top-p**: `top_p=0.9, num_return_sequences=3` also returns three different jokes (a bank joke, a computer joke and a band joke).
- **Why it matters**: the same prompt produces different answers when sampling is on. The previous chapter explains temperature, top-k and top-p, and [Response control and structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs) develops them.

### The basic ingredients of a complex prompt

- **The prompt is built from named components** and added together:
  - **persona**: "You are an expert in Large Language models. You excel at breaking down complex papers into digestible summaries."
  - **instruction**: "Summarize the key findings of the paper provided."
  - **context**: "Your summary should extract the most crucial points that can help researchers quickly understand the most vital information of the paper."
  - **data format**: "Create a bullet-point summary that outlines the method. Follow this up with a concise paragraph that encapsulates the main results."
  - **audience**: "The summary is designed for busy researchers that quickly need to grasp the newest trends in Large Language Models."
  - **tone**: "The tone should be professional and clear."
  - **data**: "Text to summarize: " followed by the text.
- **The full prompt** is `persona + instruction + context + data_format + audience + tone + data`. Remove and add pieces to see the effect on the output.
- **The notebook also holds a long text** (a passage from an illustrated explanation of the transformer) that is meant to be summarised, but the run replaced the text with the placeholder `MY TEXT TO SUMMARIZE`.
- **Notebook output for the placeholder**: the model replied that it cannot generate a summary without the actual text and asked for it. A good result: given no data, it asked rather than invented a summary.
- **The assembled prompt and its template** are reproduced by the first offline program below.

```python
persona = "You are an expert in Large Language models. You excel at breaking down complex papers into digestible summaries.\n"
instruction = "Summarize the key findings of the paper provided.\n"
context = "Your summary should extract the most crucial points that can help researchers quickly understand the most vital information of the paper.\n"
data_format = "Create a bullet-point summary that outlines the method. Follow this up with a concise paragraph that encapsulates the main results.\n"
audience = "The summary is designed for busy researchers that quickly need to grasp the newest trends in Large Language Models.\n"
tone = "The tone should be professional and clear.\n"
text = "MY TEXT TO SUMMARIZE"
data = f"Text to summarize: {text}"

def chat_template(messages):
    out = ""
    for m in messages:
        out += f"<|{m['role']}|>\n{m['content']}<|end|>\n"
    return out + "<|endoftext|>"

query = persona + instruction + context + data_format + audience + tone + data
print(chat_template([{"role": "user", "content": query}]))
print("---")
print("characters:", len(query), "words:", len(query.split()))
for name, part in [("persona", persona), ("instruction", instruction), ("context", context), ("data_format", data_format), ("audience", audience), ("tone", tone), ("data", data)]:
    print(f"{name:12s}", len(part.split()), "words")
print("---")
one_shot = [
    {"role": "user", "content": "A 'Gigamuru' is a type of Japanese musical instrument. An example of a sentence that uses the word Gigamuru is:"},
    {"role": "assistant", "content": "I have a Gigamuru that my uncle gave me as a gift. I love to play it at home."},
    {"role": "user", "content": "To 'screeg' something is to swing a sword at it. An example of a sentence that uses the word screeg is:"},
]
print(chat_template(one_shot))
```

- **Reading the output**
  - The template output starts with `<|user|>`, the seven parts joined in order, then `<|end|>` and `<|endoftext|>`, which is the same layout the notebook printed.
  - The query is 631 characters and 100 words. The context line (21 words) and the format line (20 words) are the longest parts, the tone and data lines (7 words each) are the shortest.
  - In the one-shot prompt the roles alternate user, assistant, user, and the final message has no answer after it, so the model must write one.
- **Line by line**
  - `chat_template` writes each message as `<|role|>`, the content, then `<|end|>`, and closes with `<|endoftext|>`. This is a hand-written copy of the layout the notebook printed, not the library function.
  - The f-string for `data` keeps the placeholder text separate from the instructions, so the data can change while the instructions stay fixed.
  - The loop prints the word count of each component to show what each part costs in tokens, roughly.

### In-context learning: one example

- **The task**: use an invented word in a sentence. The first user message defines the word "Gigamuru" as a type of Japanese musical instrument and asks for a sentence using it.
- **The example answer** (an assistant message): "I have a Gigamuru that my uncle gave me as a gift. I love to play it at home."
- **The real question**: "To 'screeg' something is to swing a sword at it. An example of a sentence that uses the word screeg is:"
- **Notebook output**: "During the intense duel, the knight skillfully screeged his opponent's shield, forcing him to defend himself."
- **Reading it**: the model copied the pattern of the example and used the made-up verb correctly. That is one-shot learning.

### Chain prompting: break the problem up


- **Idea**: split a task into steps and feed the output of one prompt into the next.
- **Step 1**: "Create a name and slogan for a chatbot that leverages LLMs."
  - Notebook output: the name "ConvoBot Pro" and the slogan "Seamlessly Navigating Your Conversations with AI Expertise".
- **Step 2**: "Generate a very short sales pitch for the following product: `{product_description}`" (an f-string, so the earlier answer is pasted in).
  - Notebook output: a short pitch about effortless communication with ConvoBot Pro.

### Chain-of-thought: think before answering

:::note Covered in session 3
The next class meeting explains chain-of-thought in full. See [Reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts). The notebook output is quoted here so you can compare it later.
:::

- **Standard prompt** (commented out in the notebook): Roger has 5 tennis balls, buys 2 cans of 3, and the assistant answers just "11". Then the cafeteria question is asked (25 apples in that version).
- **Chain-of-thought prompt**: the example answer shows its working: "Roger started with 5 balls. 2 cans of 3 tennis balls each is 6 tennis balls. 5 + 6 = 11. The answer is 11." Then: "The cafeteria had 23 apples. If they used 20 to make lunch and bought 6 more, how many apples do they have?"
- **Notebook output**: "The cafeteria started with 23 apples. They used 20 apples to make lunch, leaving them with 23 - 20 = 3 apples. After buying 6 more apples, the cafeteria now has 3 + 6 = 9 apples. The answer is 9."
- **Check by hand**: $23 - 20 = 3$, then $3 + 6 = 9$. The notebook answer is right.

### Zero-shot chain-of-thought

- **No example is given.** Only add "Let's think step-by-step." to the question.
- **Notebook output**: a Step 1 ($23 - 20 = 3$) and a Step 2 ($3 + 6 = 9$), ending "The cafeteria now has 9 apples."

### Tree-of-thought in one prompt

Tree-of-thought is explained in [Reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts).

- **The prompt**: "Imagine three different experts are answering this question. All experts will write down 1 step of their thinking, then share it with the group. Then all experts will go on to the next step, etc. If any expert realises they're wrong at any point then they leave. The question is 'The cafeteria had 23 apples ... how many apples do they have?' Make sure to discuss the results."
- **Notebook output**: three experts each listed three steps (start with 23, subtract 20, add 6) and the answer was "all experts arrive at the same conclusion: 9 apples (23 - 20 + 6 = 9)".
- **Reading it**: the experts did not disagree, because the question is easy. A single prompt can only imitate a tree: it does not run a real search.

:::note Correction
The notebook cell for this prompt carries a comment that says "Zero-shot Chain-of-Thought", but the prompt is a tree-of-thought style prompt. The label here follows the prompt.
:::

### Output verification: examples fix the format

Output verification and structured outputs are the subject of [Response control and structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs). This part only shows that an example fixes the format.

- **Zero-shot**: "Create a character profile for an RPG game in JSON format."
  - Notebook output: a long JSON object (name Artemis, a Human Ranger of level 10, with stats, equipment, abilities and a background), wrapped in a code fence, followed by a paragraph of explanation.
  - **Reading it**: valid-looking JSON, but with extra chatty text around it and a format the program did not choose.
- **One-shot (a format template)**: the prompt shows the exact keys wanted: `description`, `name`, `armor` and `weapon`, and says "Make sure to only use this format".
  - Notebook output: a short JSON object with those four keys only (the character Lyra Shadowend with Leather Brigandine and Dual Daggers).
  - **Reading it**: showing the format gave exactly the structure and nothing else. This leads to structured outputs, covered in session 3.


## Common mistakes

- **Treating a prompt as a question only.** It feels right because we ask chatbots questions. A bare phrase is just text to complete; add an instruction and the data it applies to.
- **Describing the task when an example would do.** It feels right because instructions are easier to write. Models imitate examples closely, so show a worked case and keep its format identical to what you want back.
- **Leaving out the fallback.** It feels right to cover only the happy path. Without an error-handling line the model guesses at out-of-scope questions; say how to decline.
- **Leaving placeholder text in the data.** It feels right to test the template as is. The model asked for the text instead of summarising, so always fill the data part before judging a prompt.
- **Expecting the same answer every time.** It feels right because computers repeat themselves. With sampling on, the same prompt gives different answers, so judge a prompt over several runs.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> What are the two parts of an instruction prompt?</summary>

The instruction (what to do) and the data (what to apply it to). For example, "Classify the text into negative or positive" is the instruction and "This is a great movie" is the data.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Name the five parts of the prompt structure framework.</summary>

Priming (persona), style and tone, error handling (fallback), content, and output format.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Why does "The sky is" count as a prompt even though it has no instruction?</summary>

A prompt is any input given to the model. With no instruction the model simply completes the text, because at its core it predicts the words that may follow the input.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why does one example help with an invented word like "screeg"?</summary>

The model has never seen the word, but the example shows the pattern: a definition, then a sentence that uses the word. The model copies the pattern and applies it to the new definition. This is in-context learning, and no weight changes.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> Design a prompt for a bank assistant that answers only questions about card limits and replies in JSON.</summary>

Persona: a bank support assistant. Tone: clear and polite, no jargon. Error handling: if the question is not about card limits, decline politely and say it is outside your scope, still in JSON. Output format: a JSON object with fixed keys, shown as an example. Content: the customer's question. Test it with an in-scope and an out-of-scope question.

</details>

## Go deeper

- Alammar and Grootendorst, Hands-On Large Language Models, chapter 6 on prompt engineering: the notebook above accompanies it. This source was not re-opened for this edit.

## Check yourself

- I can tell a basic prompt from an instruction prompt.
- I can say what an LLM does with a prompt that has no instruction.
- I can write a prompt with persona, style and tone, fallback, content and output format.
- I can explain why prompting changes no weights, unlike training and fine-tuning.
- I can say why an example can teach a task better than a description.

## Where to go next

- Next: [Reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts), which continues in-context learning with zero-, one- and few-shot, chain-of-thought and tree-of-thought.
- Related: [Generation, training and limits](/docs/bits/conversational-ai/session-2/generation-training-and-limits) for sampling settings such as temperature and top-p.
