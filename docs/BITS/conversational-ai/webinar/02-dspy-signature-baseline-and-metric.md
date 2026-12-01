---
id: bits-conv-web1-dspy-baseline
title: "DSPy set-up: language models, data, signature and a baseline"
sidebar_label: "Webinar 1 · DSPy baseline"
sidebar_position: 3
slug: /bits/conversational-ai/webinar/web1/dspy-baseline
description: "Step by step, build the lab's starting point: two language models, a 50-message intent data set, a train, validation and test split, a DSPy signature, a baseline score and a metric."
tags: [bits, conversational-ai, webinar]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Before any optimiser runs, you need a task written down (a signature), data split three ways, a metric that scores one answer, and a baseline score to beat.

:::note Source and status
- Source: the Conversational AI webinar of 25 November 2026, its course slides (`Webinar 1.pdf`) and its lab notebook (`APO_GEPA_DSPy_Conversational_AI_Virtual_Lab`).
- This chapter covers the notebook's set-up half: cells 0 to 17 and the spoken explanation of DSPy and the baseline.
- Real in this chapter: DSPy 3.5.0, pandas, scikit-learn, the 50 messages and the split. These are the lab's own, and the split reproduces the lab's numbers.
- Stand-in in this chapter: there is no API key and no network here. The language model is a small keyword rule written for this page, plugged into DSPy through its test class `DummyLM`.
- Every accuracy printed here comes from that stand-in. It says nothing about the real models.
- The lab's own saved output is quoted only where marked, for example 17 of 25 (68.0%).
- The Groq calls (model list, the two real models) were not run here. Only the construction of the two `dspy.LM` objects was run, with a placeholder key and no call.
- The notes marked "Added for this site", the code stages and the practice questions are not from the webinar. The webinar had no quiz.
:::

:::tip Before you start
- You should know what a prompt, an instruction and an intent are: see [Prompting techniques](/docs/bits/conversational-ai/session-2/prompting-techniques).
- You should know why a fixed set of labels beats free text in a program: see [Structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs).
- Why prompts need tuning at all is in the previous chapter: [Why prompt optimisation](/docs/bits/conversational-ai/webinar/web1/apo-foundations).
- Reading time about 40 minutes, plus 10 minutes to run the code.
- After this chapter you can:
  - set up a task model and a reflection model in DSPy;
  - build a small labelled data set with a stratified train, validation and test split;
  - write a signature and run it;
  - score a program with a metric and read the baseline.
:::

## In 30 seconds

- Think of preparing a student for an exam.
- First you set the exam paper (the task), then you split past questions into practice, mock and final sets.
- Then you let the student sit the final once, with no tuning, to see the starting mark.
- That starting mark is the baseline.
- Any later improvement is judged against it.
- DSPy plays the same role for a language-model program: it holds the task, the data and the score.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Task LM | The model that does the real job, here labelling a message | Reads "I forgot my password." and answers `account` |
| Reflection LM | A model used only during optimisation, to read errors and propose better instructions | Used by GEPA in the next chapter |
| Intent | The reason behind a customer message, from a fixed list | `billing`, `technical`, `account`, `cancellation`, `general` |
| Stratified split | A split that keeps the label mix the same in every part | 10 messages per intent become 5, 3 and 2 per part |
| Signature | A contract: which fields go in and which come out | `text -> intent` |
| Module | The strategy for calling the model | `dspy.Predict` |
| Metric | A function that scores one prediction | 1 if the label matches, else 0 |
| Baseline | The score of the program before any optimisation | 22 of 25 in the stand-in run |
| `dspy.Example` | One data row with named fields, and a mark of which are inputs | `text` is the input, `intent` is the label |

## The big picture

- The lab has nine steps, and this chapter walks through them in the lab's order.
- Each step ends with something you can see on screen, so you know it worked.

```mermaid
flowchart LR
  K["1 Groq<br/>API key"] --> I["2 Install<br/>and import"]
  I --> L["3 Two LMs:<br/>task and reflection"]
  L --> D["4 50 labelled<br/>messages"]
  D --> S["5 Split into<br/>train, val, test"]
  S --> E["6 Make<br/>dspy.Example rows"]
  E --> F["7 Four DSPy<br/>building blocks"]
  F --> G["8 Signature<br/>and Predict"]
  G --> B["9 Metric and<br/>baseline score"]
```

*Caption: the set-up path, step 1 to step 9; the numbers match the step headings below, and steps 10 and 11 are extras.*

## What the session does and where this chapter sits

- The session is practical: the concept is shown, then it is run in a notebook.
- The agenda moves from a simple approach to an automated one.
  - OPRO is looked at briefly.
  - DSPy gives a programmatic way to build applications on language models.
  - GEPA is the main hands-on activity, where an optimiser examines the task and finds failures.
  - The approaches are then compared, and where each one is useful in daily industry work is discussed.
- The notebook and the course PDF are on the course portal, and keeping both open side by side helps.
- This chapter is the first half of the notebook: everything up to and including the baseline.
- The optimiser run and the error analysis are in [GEPA, feedback and error analysis](/docs/bits/conversational-ai/webinar/web1/gepa).

## Step 1. Get a Groq API key

- Why a key is needed:
  - GEPA repeatedly evaluates the program, examines the results and generates candidate instructions.
  - Each of those activities may call the model service.
  - So the key is created at the start and stored as a secret for the notebook.
- The notebook uses the Groq service for both models.

1. Open `console.groq.com` in a browser.
   - You should see a sign-in page.
2. Log in with your BITS ID.
   - You should land in the Groq console.
3. Create an API key and give it a name.
   - You should see the secret key once.
4. Copy the key and store it somewhere safe straight away.
   - The secret is shown one time and cannot be viewed again.
   - If you lose it, create a new key.
5. Put the key in the notebook's secrets, under the name `GROQ_API_KEY`.
   - The notebook first looks in the Colab secrets manager, then falls back to a hidden prompt.
   - You should see `Groq API key set.` and nothing else.

- The button names above are not confirmed: the console screens were not available while writing this chapter.
- Never paste a key into a chapter, a chat or a shared notebook output.

:::note Added for this site
- The Groq quickstart page, opened on 1 December 2026, says to create the key on the API Keys page of the console.
- It does not say that the key is shown only once, so that point is not confirmed by the page.
:::

## Step 2. Install the libraries and import DSPy

- The lab's first code cell installs everything, quietly:

```text
!pip -q install dspy datasets pandas==2.2.3 scikit-learn matplotlib python-dateutil==2.9.0.post0
```

- What each package is for:
  - `dspy`: the framework (the lab's saved output shows version 3.5.0).
  - `datasets`: a data-loading library that this notebook does not otherwise use.
  - `pandas`: the table that holds the 50 messages.
  - `scikit-learn`: the function that splits the data.
  - `matplotlib`: plotting, used later in the lab.
  - `python-dateutil`: pinned to a fixed version, probably to avoid a version clash in the notebook environment (my reading).
- The `!` means "run this line in the shell" in a notebook. The `-q` flag makes pip quiet.
- Needing a few minutes here is normal; nothing runs yet.

- The second code cell imports the libraries and prints the DSPy version.
- To check your own set-up offline, this chapter uses one virtual environment:

```bash
python3 -m venv v_B
v_B/bin/pip install dspy pandas scikit-learn matplotlib
```

- Versions used here: Python 3.12.4, DSPy 3.5.0, pandas 3.1.2, scikit-learn 1.9.1, matplotlib 3.11.2.
- You should see `DSPy version: 3.5.0`. A different version may print different log lines and tables.

## Step 3. Two language models, two roles

- The next section configures the models.
- The notebook first asks the Groq service which models are available, then picks from that list.
- The lab's own saved output of that listing was: `qwen/qwen3.8-27b`, `openai/gpt-oss-safeguard-20b`, `openai/gpt-oss-20b`, `whisper-large-v3-turbo`, two `meta-llama/llama-prompt-guard-2` models, `openai/gpt-oss-120b`, `whisper-large-v3`, two `canopylabs/orpheus` voices and `allam-2-7b`.
- A provider's list changes over time, so run the cell yourself and pick from what it prints.

:::note
- The notebook says to replace the example model names if your provider uses different or current ones.
- The two names used in the lab are examples, not a requirement.
:::

- Two roles are defined.
  - The task language model performs the real work: it receives a customer message and predicts the intent.
  - The reflection language model is used during optimisation: it examines the task, evaluates the feedback and proposes an improved instruction.
- Why two models and not one:
  - The model that classifies and the model that reasons about how to improve the instructions need not be the same.
  - You can use the same model for both, but this is not always recommended.
  - Using different models gives different instructions for the task, and verifies each role separately.
- The lab uses a small, cheap, fast model as the task model, because it is the one whose prompt is being optimised.
- It uses a stronger model as the reflection model, because that one has to reason.
- The model names are only examples. You can use other available ones and compare.

```mermaid
sequenceDiagram
  participant App as Your program
  participant T as Task LM (small)
  participant R as Reflection LM (strong)
  App->>T: customer message
  T-->>App: intent label
  Note over App,R: during optimisation only
  App->>R: failures and feedback text
  R-->>App: improved instruction
```

*Caption: the task LM answers every message; the reflection LM is called only when an optimiser needs a better instruction.*

### Stage 3a. Build the two models without calling them

- Goal: see how the lab's two model objects are created, with no network call.
- The key here is a placeholder. A real run reads it from the secret.

```python
import dspy

placeholder = "not-a-real-key"

task_lm = dspy.LM("groq/openai/gpt-oss-20b", api_key=placeholder, temperature=0.2)
reflection_lm = dspy.LM("groq/openai/gpt-oss-120b", api_key=placeholder, temperature=0.2)

dspy.configure(lm=task_lm)
print("DSPy configured. Task LM:", task_lm.model)
print("Reflection LM:", reflection_lm.model)
print("default LM is task LM:", dspy.settings.lm is task_lm)
print("temperatures:", task_lm.kwargs["temperature"], reflection_lm.kwargs["temperature"])
print("calls made so far:", len(task_lm.history), len(reflection_lm.history))
```

Reading the output:

```text
DSPy configured. Task LM: groq/openai/gpt-oss-20b
Reflection LM: groq/openai/gpt-oss-120b
default LM is task LM: True
temperatures: 0.2 0.2
calls made so far: 0 0
```

- The model name is `provider/model`: `groq` picks the service, the rest is the model id.
- `temperature=0.2` is low, so answers vary little between runs.
- `dspy.configure(lm=task_lm)` makes the task model the default for every program.
- Zero calls so far: building an `LM` object costs nothing.

Line by line:

- `dspy.LM("groq/openai/gpt-oss-20b", ...)` stores the settings only. It does not contact the service.
- `dspy.settings.lm is task_lm` checks that the default is the very same object.
- `task_lm.history` is the list of calls that model has made. It is empty until the first call.

### Stage 3b. Route a call to the other model

- Goal: show how a program uses the default model, and how the reflection model is used for one call without changing the default.
- Both models here are the offline stand-in (defined in step 7), so the call counts are real but the answers are rule-based.

```python
import dspy
from standin_lm import RuleLM

task_lm = RuleLM()
reflection_lm = RuleLM()
dspy.configure(lm=task_lm)

program = dspy.Predict("text -> intent")
program(text="I forgot my password.")
program(text="Do you offer a free trial?")
print("after two normal calls:", len(task_lm.history), len(reflection_lm.history))

with dspy.context(lm=reflection_lm):
    program(text="My account is locked.")
print("after one call inside the context:", len(task_lm.history), len(reflection_lm.history))

program(text="Is there a student discount?")
print("after one more normal call:", len(task_lm.history), len(reflection_lm.history))
print("default LM is still the task LM:", dspy.settings.lm is task_lm)
```

Reading the output:

```text
after two normal calls: 2 0
after one call inside the context: 2 1
after one more normal call: 3 1
default LM is still the task LM: True
```

- The first two calls went to the task model: counts 2 and 0.
- Inside `dspy.context(lm=reflection_lm)` the call went to the other model: counts 2 and 1.
- After the block, the default is the task model again: counts 3 and 1.
- This is the same switch GEPA relies on when it asks the reflection model for a new instruction.

Line by line:

- `with dspy.context(lm=...)` changes the model for the lines inside the block only.
- `lm.history` counts calls per model object, which proves who answered.
- A wrong value would be a count of 0 for the reflection model after the context block: that would mean the context was ignored.

## Step 4. The data set: 50 customer messages, 5 intents

- The task is to classify a customer message into one intent.
- It is more specific than sentiment analysis, summarisation or just asking a question.
- The five intents and what goes in each:
  - `billing`: charges, invoices, anything about money.
  - `technical`: the application or website, and how it fails or what happens inside the application.
  - `account`: login credentials and similar account matters.
  - `cancellation`: ending the subscription or the account.
  - `general`: everything else, such as hours or plans.
- Each customer message is assigned to exactly one intent.
- The data set is intentionally small, with 10 messages per intent.
  - GEPA usually takes a long time to run.
  - A small set keeps the run short, and every error can be read by eye.
- The messages were written to overlap on purpose.
  - "I was charged for the renewal but the app still says my plan expired." is billing, but it mentions the app.
  - "The app won't load after I updated my payment method." is technical, but it mentions payment.
  - "I can get into my account, but the payment page keeps rejecting my card." is billing, though it names the account.
  - These overlaps are where a short, vague instruction fails.

### Stage 4a. Save the data

- Goal: keep the 50 rows in one file that every later block imports.
- Save this as `intent_data.py` in your working folder. It prints nothing.

```python
DATA = [
    ("I was charged twice for my subscription.", "billing"),
    ("Why did you charge me an extra amount?", "billing"),
    ("My payment failed but money was deducted.", "billing"),
    ("I don't understand the charge on my credit card.", "billing"),
    ("I was billed for something I did not buy.", "billing"),
    ("I was charged for the renewal but the app still says my plan expired.", "billing"),
    ("I can get into my account, but the payment page keeps rejecting my card.", "billing"),
    ("I cancelled last week and you billed me again.", "billing"),
    ("The app is working now, but I still need to know why my money was deducted.", "billing"),
    ("I paid successfully, but I don't see the order confirmation.", "billing"),
    ("The application crashes whenever I open it.", "technical"),
    ("The website is showing an error.", "technical"),
    ("The mobile app is not working.", "technical"),
    ("I keep getting a server error.", "technical"),
    ("The screen freezes every time I try to use the app.", "technical"),
    ("The app won't load after I updated my payment method.", "technical"),
    ("My account page keeps timing out.", "technical"),
    ("Every time I try to view my invoices, the system crashes.", "technical"),
    ("The login page loads but then shows a 500 error.", "technical"),
    ("The app keeps asking me to re-enter my credentials.", "technical"),
    ("I forgot my password.", "account"),
    ("I cannot log into my account.", "account"),
    ("How can I change my email address?", "account"),
    ("I need to update my account details.", "account"),
    ("My account is locked.", "account"),
    ("I can't sign in after changing my email.", "account"),
    ("My password reset isn't working.", "account"),
    ("I need to recover my account after losing access.", "account"),
    ("How do I add a new payment method to my account?", "account"),
    ("My profile picture won't upload.", "account"),
    ("I want to cancel my subscription.", "cancellation"),
    ("Please terminate my account.", "cancellation"),
    ("How do I stop my subscription?", "cancellation"),
    ("I don't want to continue with the service.", "cancellation"),
    ("I want to close my subscription.", "cancellation"),
    ("I want to delete my account completely.", "cancellation"),
    ("How do I request a refund for my subscription?", "cancellation"),
    ("Can I pause my subscription instead of cancelling?", "cancellation"),
    ("I need to cancel but keep my data.", "cancellation"),
    ("What's the process to close my account?", "cancellation"),
    ("What are your business hours?", "general"),
    ("Where can I find your contact information?", "general"),
    ("Do you provide support on weekends?", "general"),
    ("Tell me more about your service.", "general"),
    ("Where can I learn about your plans?", "general"),
    ("How much does the premium plan cost?", "general"),
    ("Do you offer a free trial?", "general"),
    ("What payment methods do you accept?", "general"),
    ("Is there a student discount?", "general"),
    ("Do you have an API for developers?", "general"),
]
```

### Stage 4b. Check the shape

```python
import pandas as pd
from intent_data import DATA

df = pd.DataFrame(DATA, columns=["text", "intent"])
print(f"Dataset: {len(df)} examples across {df['intent'].nunique()} intents")
print(df["intent"].value_counts().to_string())

longest = df["text"].str.len().idxmax()
print("longest message:", df.loc[longest, "text"], f"({len(df.loc[longest, 'text'])} characters)")
print("mean length:", round(df["text"].str.len().mean(), 1), "characters")
```

Reading the output:

```text
Dataset: 50 examples across 5 intents
intent
billing         10
technical       10
account         10
cancellation    10
general         10
longest message: The app is working now, but I still need to know why my money was deducted. (75 characters)
mean length: 40.1 characters
```

- 50 rows, 5 intents, 10 per intent: the table is balanced, so a guess would be right about 20% of the time.
- The longest message is 75 characters and the mean is 40.1. These are short, so the whole prompt stays small.

Line by line:

- `df["intent"].nunique()` counts distinct labels, which should be 5.
- `idxmax()` returns the row label of the longest text, which is then looked up with `.loc`.

## Step 5. Train, validation and test splits

- The data is separated into three roles. The lab's cell prints what each is for:
  - training set (15): used for optimisation, that is, the examples GEPA learns from;
  - validation set (10): used for candidate selection, that is, to choose between candidate instructions;
  - test set (25): used for the final evaluation only.
- The split is done in two steps with `train_test_split`.

1. Split all 50 into 50% "temporary" and 50% test.
   - `random_state=42` fixes the shuffle so everyone gets the same split.
   - `stratify` on the intent keeps the intent mix the same in every part.
2. Split the temporary set 60% train and 40% validation, again with `random_state=42` and stratify.
3. Print the sizes to check.

- Worked example with numbers:
  - 50 × 0.50 = 25 test, so 25 are left as temporary.
  - 25 × 0.40 = 10 validation, so 25 − 10 = 15 train.
  - Per intent: 10 messages become 5 test and 5 temporary, then 3 train and 2 validation.
  - Shares: 15/50 = 30%, 10/50 = 20%, 25/50 = 50%.
- In words: split off the test set first, then split what is left; stratify so each intent appears in the same proportions everywhere.

```mermaid
flowchart TD
  A["50 messages<br/>10 per intent"] -->|"50%"| T["Test: 25<br/>5 per intent<br/>final score only"]
  A -->|"50%"| P["Temporary: 25"]
  P -->|"60%"| R["Train: 15<br/>3 per intent<br/>GEPA learns from these"]
  P -->|"40%"| V["Validation: 10<br/>2 per intent<br/>choose between candidates"]
```

*Caption: two splits make three sets; the test set is untouched until the final comparison.*

### Stage 5. Run the split

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from intent_data import DATA

df = pd.DataFrame(DATA, columns=["text", "intent"])

temp_df, test_df = train_test_split(
    df, test_size=0.50, random_state=42, stratify=df["intent"]
)
train_df, val_df = train_test_split(
    temp_df, test_size=0.40, random_state=42, stratify=temp_df["intent"]
)

print("Training examples:", len(train_df))
print("Validation examples:", len(val_df))
print("Test examples:", len(test_df))
print("Train / Val / Test = {:.1f}% / {:.1f}% / {:.1f}%".format(
    100 * len(train_df) / len(df), 100 * len(val_df) / len(df), 100 * len(test_df) / len(df)
))

table = pd.DataFrame({
    "train": train_df["intent"].value_counts(),
    "val": val_df["intent"].value_counts(),
    "test": test_df["intent"].value_counts(),
})
print(table.to_string())
overlap = set(train_df["text"]) & set(test_df["text"]) | set(val_df["text"]) & set(test_df["text"]) | set(train_df["text"]) & set(val_df["text"])
print("messages shared between splits:", len(overlap))
```

Reading the output:

```text
Training examples: 15
Validation examples: 10
Test examples: 25
Train / Val / Test = 30.0% / 20.0% / 50.0%
              train  val  test
intent                        
account           3    2     5
billing           3    2     5
cancellation      3    2     5
general           3    2     5
technical         3    2     5
messages shared between splits: 0
```

- The sizes 15, 10 and 25 and the shares 30%, 20% and 50% equal the hand arithmetic above and the lab's own saved output.
- The table shows 3, 2 and 5 per intent, so every intent has the same weight in every set.
- Zero shared messages: no message is in two sets. A non-zero count would mean the test score is inflated by leakage.

Line by line:

- `temp_df, test_df = train_test_split(...)` returns two parts, in that order.
- `stratify=df["intent"]` is the key argument. Without it a small test set can by chance miss an intent entirely.
- The overlap line builds a set of texts per split and intersects them pairwise.

:::note Added for this site
- The DSPy metrics page, opened on 1 December 2026, uses a different split in its own example: about 75%, 12.5% and 12.5%.
- The lab gives half of the data to the test set. My reading: with only 50 messages, a 25-message test set is less noisy than 6 would be. It is still noisy, as the experiment in step 9 shows.
- The test set exists to be used once, at the end. If you tune on it, its score stops being honest.
:::

## Step 6. Convert the rows into DSPy examples

- DSPy expects its own format, so the raw rows are converted.
- For "What's the process to close my account?":
  - the input is the customer's message;
  - the target is the correct intent, `cancellation`.
- The conversion tells DSPy explicitly which field is an input and which is the target the model should reach.

```text
dspy.Example(text=row["text"], intent=row["intent"]).with_inputs("text")
```

- `dspy.Example(...)` holds named fields.
- `.with_inputs("text")` marks `text` as the input. Everything else is a label.
- The same conversion is repeated for the training, validation and test sets.

### Stage 6. Convert and inspect

```python
import dspy
import pandas as pd
from sklearn.model_selection import train_test_split
from intent_data import DATA

df = pd.DataFrame(DATA, columns=["text", "intent"])
temp_df, test_df = train_test_split(df, test_size=0.50, random_state=42, stratify=df["intent"])
train_df, val_df = train_test_split(temp_df, test_size=0.40, random_state=42, stratify=temp_df["intent"])

def to_examples(frame):
    return [
        dspy.Example(text=row["text"], intent=row["intent"]).with_inputs("text")
        for _, row in frame.iterrows()
    ]

trainset, valset, testset = to_examples(train_df), to_examples(val_df), to_examples(test_df)
print(len(trainset), len(valset), len(testset))
print(trainset[0])

first = trainset[0]
print("inputs():", first.inputs())
print("labels():", first.labels())
print("text:", first.text, "| intent:", first.intent)
```

Reading the output:

```text
15 10 25
Example({'text': "What's the process to close my account?", 'intent': 'cancellation'}) (input_keys={'text'})
inputs(): Example({'text': "What's the process to close my account?"}) (input_keys={'text'})
labels(): Example({'intent': 'cancellation'}) (input_keys=None)
text: What's the process to close my account? | intent: cancellation
```

- 15, 10 and 25 examples again: the conversion lost nothing.
- The first training example is "What's the process to close my account?", with the label `cancellation`. This is the same first example as in the lab's own output, so the split matches.
- `inputs()` returns only what the program is allowed to see. `labels()` returns what only the metric may see.
- A wrong value would be an empty `inputs()`: the call to `with_inputs` was forgotten, and DSPy cannot tell what to pass to the program.

Line by line:

- `to_examples(frame)` is a helper so the same list comprehension is not written three times. The lab writes it three times.
- `row["text"]` works because `iterrows()` gives each row as a labelled series.
- `first.labels()` has `input_keys=None`: it is the complement of the inputs.

## Step 7. DSPy and its four building blocks

- DSPy is a framework that lets a language-model application be written as a program.
- Instead of hard-coding every prompt, you give it:
  - the task;
  - the input;
  - the components that are connected together.
- DSPy then helps put everything together.
- It provides different modules and different optimisers.
- Why that matters in practice:
  - Say you change the model. Can the same program be optimised again?
  - With DSPy it can: you re-optimise the same program for the new model.
  - That is much better than developing the prompt again from scratch.
- DSPy has four building blocks:
  - the signature;
  - the module;
  - the metric;
  - the optimiser.

<Infographic src="/img/bits-conv/web1-b-dspy-four-blocks.png" alt="Four cards: Signature (a typed description of inputs to outputs, for example ticket_text to category), Module (a strategy for how the LM is called: Predict, ChainOfThought, ReAct), Metric (scores a prediction against the expected output), Optimizer (learns better instructions or demos: BootstrapFewShot, MIPROv2, GEPA)." caption="Where to look first: the four cards are the four things you write or choose, in order; the lab uses a signature, Predict, an exact-match metric and GEPA." />

- Signature:
  - Think of it as a contract for the task you agreed to work on.
  - It tells the program what information is provided and what is expected back.
- Module:
  - It says how the language model performs the task.
  - Examples are `Predict`, `ChainOfThought` and `ReAct`.
- Metric:
  - It decides how an output is scored.
- Optimiser:
  - It can be bootstrap few-shot, MIPROv2, GEPA or others.
  - GEPA is the latest of these, as of 25 November 2026.
  - It uses examples and feedback to improve the instructions and the demonstrations inside the program.
  - That is the optimiser's whole job.

- These four are the parts that APO and GEPA act on, so they are repeated here on purpose.
- The signature is where the lab starts.

:::note Correction
- The notebook's first cell expands GEPA as "Generalized Error-driven Prompt Augmentation".
- The course material cites arXiv:2507.19457 and names it Genetic-Pareto reflective prompt evolution.
- That name is used in these notes. The paper was not opened here, so this is not checked.
:::

## Step 8. The signature, the first prediction and the prompt behind it

- In the lab, the signature tells DSPy what we are trying to achieve: which are the input fields, which are the output fields.
- We do not construct the optimised instruction by hand. DSPy does that after optimisation.
- A signature has input and output fields, in a specific format that DSPy follows.

```text
class IntentClassification(dspy.Signature):
    """Classify the customer message into the correct intent."""
    text = dspy.InputField(desc="Customer's message")
    intent = dspy.OutputField(desc="One of: billing, technical, account, cancellation, general")
```

- The class docstring is the task instruction.
- The input field is `text`, the customer's message.
- The output field is `intent`, described as one of the five labels.
- The program is made by wrapping the signature in the `Predict` module:

```text
program = dspy.Predict(IntentClassification)
prediction = program(text="I was charged two times for the same subscription.")
```

- Expected result: the message is about being charged twice, so it should go to `billing`, not `technical`, `account`, `cancellation` or `general`.
- This is the first prediction.

```mermaid
flowchart LR
  SIG["Signature<br/>docstring and fields"] --> AD["DSPy builds<br/>the prompt"]
  AD --> LM["Language model"]
  LM --> PARSE["DSPy reads<br/>the reply"]
  PARSE --> PRED["Prediction<br/>intent = billing"]
```

*Caption: you write the signature; DSPy writes the prompt, calls the model and parses the reply into fields.*

### Stage 8a. The smallest working program (3 lines of logic)

- Goal: run a DSPy program with no model at all, so the shape is clear.
- `DummyLM` is DSPy's own test model: it returns scripted answers.
- The one-line string `"text -> intent"` is the shortest possible signature.

```python
import dspy
from dspy.utils import DummyLM

dspy.configure(lm=DummyLM([{"intent": "billing"}]))
program = dspy.Predict("text -> intent")
prediction = program(text="I was charged two times for the same subscription.")
print(prediction)
print(prediction.intent)
```

Reading the output:

```text
Prediction(
    intent='billing'
)
billing
```

- The answer `billing` was scripted, so this proves the wiring, not any skill.
- The result is a `Prediction` object with a field called `intent`, so you read it as `prediction.intent`.

Line by line:

- `DummyLM([{"intent": "billing"}])` returns this dictionary for the first call, formatted as a model would.
- `"text -> intent"` means one input field named `text` and one output field named `intent`.

### Stage 8b. A stand-in model that reads the message

- Goal: replace the scripted answer with a model that really looks at the message, so scores can vary.
- This is the stand-in for the whole chapter. It is an ordered keyword rule: the first group that matches wins.
- It is deliberately simple and has no learning. It is not the lab's model.
- Save this as `standin_lm.py`.

```python
import re
from dspy.utils import DummyLM
from dspy.clients.engines.dummy_engine import DummyEngine
from dspy.lm15 import Message, Response, TextPart, Usage

RULES = [
    ("cancellation", ["cancel", "terminate", "close my", "delete my account", "stop my", "continue with"]),
    ("billing", ["charge", "billed", "payment", "paid", "money", "invoice", "card", "refund"]),
    ("technical", ["crash", "error", "app", "website", "freeze", "load", "timing out", "server"]),
    ("account", ["password", "log", "sign in", "account", "email", "locked", "profile"]),
]

def rule_intent(text):
    low = text.lower()
    for label, words in RULES:
        if any(w in low for w in words):
            return label
    return "general"

class RuleEngine(DummyEngine):
    def _complete_messages(self, messages):
        found = re.search(r"<text>\n(.*?)\n</text>", messages[-1]["content"], re.S)
        text = self.owner._format_answer_fields({"intent": rule_intent(found.group(1))})
        return Response(id=None, model="rule", message=Message.assistant([TextPart(text)]),
                        finish_reason="stop", usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0))

class RuleLM(DummyLM):
    def __init__(self):
        super().__init__([])
        self._engine_spec = RuleEngine(self)
```

- How it works, in four bullets:
  - `RULES` is checked in order: cancellation words first, then billing, technical and account; anything else is `general`.
  - `RuleEngine` takes the user message that DSPy built, pulls the text out of the `text` tags, applies the rules and returns the reply in DSPy's own format.
  - `RuleLM` is a `DummyLM` that uses this engine.
  - The engine ignores the system prompt, so changing the instruction does not change the stand-in's answers. A real model reacts to it.
- The text is found with `<text>`, because DSPy 3.5.0's default format wraps each field in its own tags.

```python
import dspy
from standin_lm import RuleLM

lm = RuleLM()
dspy.configure(lm=lm)
program = dspy.Predict("text -> intent")

for text in [
    "I was charged two times for the same subscription.",
    "The application crashes whenever I open it.",
    "What are your business hours?",
]:
    print(program(text=text).intent, "<-", text)

print("calls recorded:", len(lm.history))
print("last reply from the model:", repr(lm.history[-1]["outputs"][0]))
```

Reading the output:

```text
billing <- I was charged two times for the same subscription.
technical <- The application crashes whenever I open it.
general <- What are your business hours?
calls recorded: 3
last reply from the model: '<intent>\ngeneral\n</intent>'
```

- The three messages gave `billing`, `technical` and `general`, which is what a person would say.
- Three calls were recorded, and the last reply is `<intent>` then `general` then `</intent>`. That is the raw text a model would send back before DSPy parses it.

Line by line:

- `lm.history[-1]["outputs"][0]` is the raw reply of the latest call.
- `program(text=text)` passes the field by name, which is why the signature names matter.

### Stage 8c. The class-based signature, and the prompt DSPy writes

- Goal: use the lab's own signature class and look at the system message that DSPy builds from it.

```python
import dspy
from standin_lm import RuleLM


class IntentClassification(dspy.Signature):
    """Classify the customer message into the correct intent."""
    text = dspy.InputField(desc="Customer's message")
    intent = dspy.OutputField(
        desc="One of: billing, technical, account, cancellation, general"
    )


lm = RuleLM()
dspy.configure(lm=lm)
program = dspy.Predict(IntentClassification)
prediction = program(text="I was charged two times for the same subscription.")
print(prediction)

system_message = lm.history[-1]["messages"][0]["content"]
print(system_message)

print("input fields:", list(IntentClassification.input_fields))
print("output fields:", list(IntentClassification.output_fields))
print("instructions:", IntentClassification.instructions)
```

Reading the output:

```text
Prediction(
    intent='billing'
)
Your input fields are:
1. `text` (str): Customer's message
Your output fields are:
1. `intent` (str): One of: billing, technical, account, cancellation, general
Output format (replace placeholders):
<intent>
{intent}
</intent>
In adhering to this structure, your objective is: 
        Classify the customer message into the correct intent.
input fields: ['text']
output fields: ['intent']
instructions: Classify the customer message into the correct intent.
```

- Each field's description appears next to its name in the system message.
- The docstring appears as the objective: "Classify the customer message into the correct intent."
- `IntentClassification.instructions` returns that same docstring. That text is the instruction that an optimiser rewrites.

Line by line:

- `lm.history[-1]["messages"][0]` is the system message of the latest call.
- `input_fields` and `output_fields` list the field names in order.

### Stage 8d. The instruction is plain text you can replace

- Goal: show what "optimising the prompt" will actually change.

```python
import dspy
from standin_lm import RuleLM


class IntentClassification(dspy.Signature):
    """Classify the customer message into the correct intent."""
    text = dspy.InputField(desc="Customer's message")
    intent = dspy.OutputField(
        desc="One of: billing, technical, account, cancellation, general"
    )


lm = RuleLM()
dspy.configure(lm=lm)
program = dspy.Predict(IntentClassification)

print("instruction now:", program.signature.instructions)

program.signature = program.signature.with_instructions(
    "Pick billing for money problems, technical for crashes and errors."
)
program(text="My payment failed but money was deducted.")

system_message = lm.history[-1]["messages"][0]["content"]
print(system_message.splitlines()[-1].strip())
print("original class unchanged:", IntentClassification.instructions)

copy = program.deepcopy()
copy.signature = copy.signature.with_instructions("Classify the message.")
print("copy:", copy.signature.instructions)
print("program:", program.signature.instructions)
```

Reading the output:

```text
instruction now: Classify the customer message into the correct intent.
Pick billing for money problems, technical for crashes and errors.
original class unchanged: Classify the customer message into the correct intent.
copy: Classify the message.
program: Pick billing for money problems, technical for crashes and errors.
```

- After `with_instructions(...)` the last line of the system message is the new sentence.
- The class `IntentClassification` still holds the old instruction. `with_instructions` returns a new signature.
- A deep copy keeps its own instruction: editing the copy did not touch the original program.
- Optimisers work on copies this way. They try many instructions and keep the original untouched.

Line by line:

- `program.signature.with_instructions("...")` builds a new signature with new text and the same fields.
- `program.deepcopy()` copies the program, so an experiment cannot break the baseline.

:::note Added for this site
- The DSPy page on signatures, opened on 1 December 2026, says field names are read by the model, so descriptive names help. It calls naming the cheapest optimisation in DSPy.
- It also says to move to a class-based signature when a program has many fields or needs detailed instructions.
:::

- A module can also change how the model is called without changing the signature.
  - `dspy.ChainOfThought(IntentClassification)` adds a `reasoning` field before `intent` (checked here: its output fields are `reasoning` and `intent`).
  - The lab keeps `Predict`, the simplest module.

## Step 9. The baseline: metric first, then the test set

- One prediction does not prove that the whole program is reliable.
- We test it on a collection of examples, and that gives the baseline evaluation.
- Order matters: first the baseline, then the optimiser, then the improved program.
- Before optimisation we need a baseline that reports what is happening now.

### The metric

- The metric compares the model's label with the correct one.
- If the classification is correct it returns 1; if it is not, it returns 0.
- Numerical results are returned as zeros or ones, example by example.

```python
def intent_metric(example, prediction, trace=None):
    gold = example.intent.strip().lower()
    pred = str(prediction.intent).strip().lower()
    return int(gold == pred)
```

- `gold` is the correct label and `pred` is the model's label.
- Both are trimmed of spaces and put in lower case, so `Account ` and `account` count as the same.
- `int(gold == pred)` turns True and False into 1 and 0.
- `trace=None` is there because optimisers sometimes pass a trace; this metric ignores it.

### Stage 9a. Check the metric by hand

- Goal: see exactly which answers score 1.

```python
import dspy


def intent_metric(example, prediction, trace=None):
    gold = example.intent.strip().lower()
    pred = str(prediction.intent).strip().lower()
    return int(gold == pred)


example = dspy.Example(text="My account is locked.", intent="account").with_inputs("text")

for answer in ["account", "  Account\n", "billing", "account.", "the account team"]:
    prediction = dspy.Prediction(intent=answer)
    print(f"{answer!r:22} -> {intent_metric(example, prediction)}")
```

Reading the output:

```text
'account'              -> 1
'  Account\n'          -> 1
'billing'              -> 0
'account.'             -> 0
'the account team'     -> 0
```

- `account` and `  Account` followed by a newline both score 1: extra spaces and capitals are forgiven.
- `billing` scores 0: it is a different label.
- `account.` scores 0: the full stop breaks an exact match.
- `the account team` scores 0: a correct idea in a long answer still fails, because the metric is exact.
- This is the failure case: a strict metric can punish a right answer written in the wrong shape. The signature's field description ("One of: ...") exists to prevent that.

### Stage 9b. Score the test set, by hand and with `dspy.Evaluate`

- Goal: run all 25 test messages through the program and average the 0s and 1s.
- The hand loop and `dspy.Evaluate` must agree.

```python
import dspy
import pandas as pd
from sklearn.model_selection import train_test_split
from intent_data import DATA
from standin_lm import RuleLM

df = pd.DataFrame(DATA, columns=["text", "intent"])
temp_df, test_df = train_test_split(df, test_size=0.50, random_state=42, stratify=df["intent"])
testset = [
    dspy.Example(text=r["text"], intent=r["intent"]).with_inputs("text") for _, r in test_df.iterrows()
]

def intent_metric(example, prediction, trace=None):
    gold = example.intent.strip().lower()
    pred = str(prediction.intent).strip().lower()
    return int(gold == pred)

dspy.configure(lm=RuleLM())
program = dspy.Predict("text -> intent")

by_hand = [intent_metric(ex, program(**ex.inputs())) for ex in testset]
print("by hand:", sum(by_hand), "/", len(by_hand), f"({100 * sum(by_hand) / len(by_hand):.1f}%)")

evaluate = dspy.Evaluate(devset=testset, metric=intent_metric, num_threads=4,
                         display_table=False, display_progress=False)
baseline_result = evaluate(program)
print("Evaluate score:", baseline_result.score)

for example, prediction, score in baseline_result.results:
    if score == 0:
        print(f"{example.text!r}: predicted {prediction.intent}, gold {example.intent}")
```

Reading the output:

```text
by hand: 22 / 25 (88.0%)
Evaluate score: 88.0
'Every time I try to view my invoices, the system crashes.': predicted billing, gold technical
'I cancelled last week and you billed me again.': predicted cancellation, gold billing
"My profile picture won't upload.": predicted technical, gold account
```

- By hand: 22 of 25 correct, which is 22 / 25 = 0.88, so 88.0%.
- `Evaluate` gives the same 88.0. Two ways to compute one number is the point of the check.
- The three misses are all overlap cases built into the data: an invoice problem labelled technical, a billing message that mentions cancelling, and a profile picture upload labelled account.
- DSPy also logs `Average Metric: 22 / 25 (88.0%)` to the log stream, which is not shown in the output above.

```mermaid
flowchart LR
  EX["Test example<br/>text and intent"] --> PR["program(text)"]
  PR --> PD["Prediction"]
  PD --> M["metric:<br/>1 or 0"]
  EX --> M
  M --> AV["Average over 25<br/>= baseline score"]
```

*Caption: each test example gives a 0 or 1; the average is the baseline.*

Line by line:

- `ex.inputs()` returns an example with only the input fields. `**` unpacks it into `text=...`.
- `num_threads=4` runs four examples at once. With a real model that cuts waiting time, and it can also hit rate limits.
- `display_table=False` and `display_progress=False` keep the output short. The lab turns both on.
- `baseline_result.results` is a list of triples: the example, the prediction and the score. Looping over it and keeping the zeros is the first error analysis.

- What the baseline gives you:
  - the baseline score;
  - the number of test examples it was measured on.
- The lab's own saved output for its real model: `Average Metric: 17 / 25 (68.0%)` and `EvaluationResult(score=68.0, ...)`.
- This lab run was on 25 November 2026 with the Groq models named above.
- 17 / 25 = 0.68, so the lab's baseline is 68.0%.

## Step 10. How much does a 25-message test score mean?

- This is an experiment, not part of the lab.
- Goal: ask how much the baseline would move if the test set were different, with the model fixed.
- The stand-in never changes, so every change in the score comes from which 25 messages were drawn.

```python
import math
import pandas as pd
from sklearn.model_selection import train_test_split
from intent_data import DATA
from standin_lm import rule_intent

df = pd.DataFrame(DATA, columns=["text", "intent"])
df["predicted"] = df["text"].map(rule_intent)
df["correct"] = (df["predicted"] == df["intent"]).astype(int)

print("accuracy on all 50 messages:", df["correct"].mean())

scores = []
for seed in range(10):
    _, test_df = train_test_split(df, test_size=0.50, random_state=seed, stratify=df["intent"])
    scores.append(100 * test_df["correct"].mean())
    print("random_state", seed, "-> test accuracy", scores[-1])

print("lowest", min(scores), "highest", max(scores), "mean", sum(scores) / len(scores))

for p in (0.88, 0.68):
    standard_error = math.sqrt(p * (1 - p) / 25)
    print(f"p={p}: standard error {100 * standard_error:.1f} points, one example = {100 / 25:.0f} points")
```

Reading the output:

```text
accuracy on all 50 messages: 0.86
random_state 0 -> test accuracy 92.0
random_state 1 -> test accuracy 80.0
random_state 2 -> test accuracy 80.0
random_state 3 -> test accuracy 84.0
random_state 4 -> test accuracy 88.0
random_state 5 -> test accuracy 88.0
random_state 6 -> test accuracy 84.0
random_state 7 -> test accuracy 84.0
random_state 8 -> test accuracy 88.0
random_state 9 -> test accuracy 88.0
lowest 80.0 highest 92.0 mean 85.6
p=0.88: standard error 6.5 points, one example = 4 points
p=0.68: standard error 9.3 points, one example = 4 points
```

- On all 50 messages the stand-in is right 86% of the time, which is 43 of 50.
- Over ten different random splits, the test score runs from 80.0 to 92.0, with a mean of 85.6.
- The model did not change at all. A 12-point range comes from the split alone.
- One test example is worth 100 / 25 = 4 points, so 3 more correct messages is a 12-point jump.
- The standard error of an accuracy is the square root of p times (1 − p) divided by n, where p is the accuracy and n is the number of examples.
  - For p = 0.88 and n = 25 it is 6.5 points.
  - For the lab's p = 0.68 it is 9.3 points.
- In words: on 25 messages, a score is only known to within about plus or minus 9 points, so small gaps between two programs are not evidence.
- The conclusion for the next chapter: judge an optimiser by more than one number, and keep the test set for the end.

Line by line:

- `df["correct"]` is 1 where the rule's label equals the true label.
- `random_state=seed` is the only thing that changes in the loop.
- `math.sqrt(p * (1 - p) / 25)` is the formula above.

## Step 11. The whole set-up in one script

- This script is the lab's cells 11, 13, 14, 16 and 17 with the Groq key and model calls replaced by the stand-in.
- Cells 4 to 6 (key, model list, two models) are replaced by `task_lm = RuleLM()`, which is stage 3a and 8b.
- Left out: the key prompt, the model-list call and the reflection model, because the optimiser is not run here.

```python
import dspy
import pandas as pd
from sklearn.model_selection import train_test_split
from intent_data import DATA
from standin_lm import RuleLM

print("DSPy version:", dspy.__version__)

task_lm = RuleLM()
dspy.configure(lm=task_lm)

df = pd.DataFrame(DATA, columns=["text", "intent"])
temp_df, test_df = train_test_split(df, test_size=0.50, random_state=42, stratify=df["intent"])
train_df, val_df = train_test_split(temp_df, test_size=0.40, random_state=42, stratify=temp_df["intent"])

trainset = [dspy.Example(text=r["text"], intent=r["intent"]).with_inputs("text") for _, r in train_df.iterrows()]
valset = [dspy.Example(text=r["text"], intent=r["intent"]).with_inputs("text") for _, r in val_df.iterrows()]
testset = [dspy.Example(text=r["text"], intent=r["intent"]).with_inputs("text") for _, r in test_df.iterrows()]


class IntentClassification(dspy.Signature):
    """Classify the customer message into the correct intent."""
    text = dspy.InputField(desc="Customer's message")
    intent = dspy.OutputField(
        desc="One of: billing, technical, account, cancellation, general"
    )


program = dspy.Predict(IntentClassification)
print(program(text="I was charged two times for the same subscription."))


def intent_metric(example, prediction, trace=None):
    gold = example.intent.strip().lower()
    pred = str(prediction.intent).strip().lower()
    return int(gold == pred)


evaluate = dspy.Evaluate(
    devset=testset, metric=intent_metric, num_threads=4,
    display_table=True, display_progress=True,
)
baseline_result = evaluate(program)
print("Baseline result:", baseline_result)
```

Reading the output (shortened: the progress bar and the middle rows of the table are left out):

```text
DSPy version: 3.5.0
Prediction(
    intent='billing'
)

                                                 text example_intent  \
0                               My account is locked.        account   
1                  How can I change my email address?        account   
2   The app keeps asking me to re-enter my credent...      technical   
3                    Tell me more about your service.        general   
...
     pred_intent intent_metric  
0        account        ✔️ [1]  
...
7        billing        ✔️ [0]  
...
Baseline result: EvaluationResult(score=88.0, results=<list of 25 results>)
```

- The test rows come in the same order as in the lab's own table, which starts with "My account is locked." and "How can I change my email address?". That confirms the split is the lab's split.
- Row 7 shows a tick mark with `[0]`. In this DSPy version the tick is drawn even for a score of 0, so read the number in brackets, not the tick.
- The final score is 88.0 for the stand-in. The lab's own model scored 68.0 on the same 25 messages.
- The two numbers cannot be compared as quality: they come from different models.

## Common mistakes

- Mistake: judging a prompt from one good answer.
  - Why it feels right: the first answer, `billing`, looked correct.
  - Do instead: score a whole test set with a metric, as in stage 9b.
- Mistake: tuning on the test set.
  - Why it feels right: it is the set that gives the number you care about.
  - Do instead: use the validation set for choices and look at the test set once, at the end.
- Mistake: a split without `stratify`.
  - Why it feels right: a random split looks fair.
  - Do instead: stratify, so every intent appears in every set, as in stage 5.
- Mistake: forgetting `with_inputs`.
  - Why it feels right: the example already has a field called `text`.
  - Do instead: mark the inputs, so DSPy knows what to pass to the program and what to hide from it.
- Mistake: an exact-match metric with free-text answers.
  - Why it feels right: it is the simplest metric.
  - Do instead: constrain the output with the field description, and strip and lower-case before comparing, as in stage 9a.
- Mistake: pasting the API key into the notebook or a shared screen.
  - Why it feels right: it makes the cell run.
  - Do instead: use the secrets manager, and create a new key if one was exposed.

## Practice questions

:::note Added for this site
- The webinar had no quiz. These questions were written for this chapter.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Why are there two language models in the lab, and which one answers a customer message?</summary>

- The task model answers customer messages. It is the model whose prompt is optimised.
- The reflection model is used only during optimisation, to read errors and propose better instructions.
- Separate roles let you pick a cheap model for the job and a stronger one for reasoning.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Work out the sizes of the training, validation and test sets from 50 messages with the two splits in the lab.</summary>

- First split: 50 × 0.50 = 25 test and 25 temporary.
- Second split: 25 × 0.40 = 10 validation, which leaves 15 train.
- Sizes: 15, 10 and 25, which is 30%, 20% and 50%.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> What does `.with_inputs("text")` do, and what breaks if you leave it out?</summary>

- It marks `text` as an input field of the example.
- The other fields, here `intent`, are labels that only the metric sees.
- Without it DSPy cannot tell what to pass into the program.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A model answers `billing.` with a full stop. What does `intent_metric` return, and what would you change?</summary>

- It returns 0, because `billing.` is not equal to `billing` after trimming and lower-casing.
- A right answer is scored wrong.
- Fix the output side first: make the field description say "One of: ..." so the model returns a bare label.
- Optionally also strip punctuation in the metric, but then document that choice.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> One program scores 17 of 25 and another scores 19 of 25 on the same test set. Can you say the second is better?</summary>

- The gap is 2 messages, which is 8 points.
- The standard error at a score near 0.7 is about 9 points on 25 messages.
- So an 8-point gap is smaller than the noise, and this test set cannot separate the two programs.
- Use more test messages, or several splits, before you claim a difference.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Why does the lab check the baseline before running the optimiser?</summary>

- The optimiser's result has meaning only against a starting point.
- Without the baseline you cannot say whether an instruction improved anything.
- A single correct prediction does not show that the program is reliable, so the baseline uses a whole test set.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> The stand-in model ignores the instruction. What would you see if you changed the instruction and re-ran the baseline, and why does the lab need a real model for optimisation?</summary>

- The baseline would not change: same 22 of 25.
- The rule reads only the message text.
- A real model reads the instruction as part of the prompt, so a better instruction can change its answers.
- Optimisation works by changing that text, so it needs a model that responds to it.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> In stage 10, three more correct messages moved the score by 12 points. What would you change in the data set to make the test score steadier, and what does it cost?</summary>

- Add more messages per intent, so each message is worth fewer points: with 100 test messages one message is 1 point.
- The cost is writing and labelling more data, and a longer optimiser run if the training set also grows.
- Keep the stratified split, so the intent mix does not change.

</details>

## Go deeper

- DSPy documentation, "Expanding signatures" page, opened on 1 December 2026: inline string signatures, descriptive field names, class-based signatures for detailed instructions.
- DSPy documentation, "Metrics" page, opened on 1 December 2026: a metric is a function that scores one prediction, plus a worked train, validation and test split.
- Groq console quickstart, opened on 1 December 2026: API keys are created on the API Keys page.
- The course material cites the GEPA paper (arXiv:2507.19457) and the DSPy GEPA pages. They were not opened for this chapter.

## Check yourself

- I can explain the two roles of the task model and the reflection model.
- I can split 50 messages into train, validation and test sets with stratification, and say what each set is for.
- I can turn rows into `dspy.Example` objects and mark the input.
- I can write a signature, wrap it in `dspy.Predict` and read the prediction.
- I can explain that the instruction an optimiser rewrites is plain text on the signature.
- I can write an exact-match metric and compute a baseline score by hand and with `dspy.Evaluate`.
- I can say why a 25-message test score has a margin of error of several points.

## Where to go next

- Next: [GEPA, feedback and error analysis](/docs/bits/conversational-ai/webinar/web1/gepa) adds a feedback metric, runs GEPA and compares the result with this baseline.
- Related: [Why prompt optimisation](/docs/bits/conversational-ai/webinar/web1/apo-foundations) is the concept talk behind this notebook.
- Related class chapters: [Prompting techniques](/docs/bits/conversational-ai/session-2/prompting-techniques) and [Structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs).
