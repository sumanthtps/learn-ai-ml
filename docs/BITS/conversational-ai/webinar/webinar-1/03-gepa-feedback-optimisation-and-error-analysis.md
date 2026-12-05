---
id: bits-conv-web1-gepa
title: "GEPA in practice: the feedback metric, the optimisation run, the comparison and the error analysis"
sidebar_label: "Webinar 1 · GEPA run"
sidebar_position: 4
slug: /bits/conversational-ai/webinar/web1/gepa
description: "How the lab runs GEPA on a customer-intent classifier: the feedback metric, what one reflection step does, the budget, a run that left the score unchanged, and the error analysis that explains why."
tags: [bits, conversational-ai, webinar]
---

import Infographic from '@site/src/components/Infographic';
import BitsGepaLoopLab from '@site/src/components/viz/BitsGepaLoopLab';

**In one line.** GEPA improves a prompt by running it, reading written feedback on its mistakes, asking a second model to rewrite it, and keeping the rewrite only if it scores better.

:::note Source and status
- This chapter follows Webinar 1 of Conversational AI (S1-26_AIMLCZG521), held on 25 November 2026, together with its 19-page deck and its lab notebook.
- It covers the GEPA half of the lab: the run, the feedback metric, the budget, the comparison with the baseline, the error analysis, the exercise and the closing questions.
- The concept talk and slides are in [chapter 1](/docs/bits/conversational-ai/webinar/web1/apo-foundations). The set-up, the signature and the baseline are in [chapter 2](/docs/bits/conversational-ai/webinar/web1/dspy-baseline).
- No API key and no network model were available. The code here runs real DSPy 3.5.0 (the version in the lab's saved output) and the real `dspy.GEPA` optimiser, with gepa 0.1.4, Python 3.12.4, pandas 3.1.2 and scikit-learn 1.9.1.
- The language models are stand-ins: small keyword classes that read the prompt. Every accuracy printed in this chapter is the stand-in's, never a real model's.
- Numbers marked "the lab's saved output" are read from the notebook as it was run during the webinar.
- The webinar had no quiz. The practice questions are added for this site.
- Not verified: the lab's own run against a live provider.
:::

:::tip Before you start
- You should know what a prompt and an instruction are: see [Prompting techniques](/docs/bits/conversational-ai/session-2/prompting-techniques).
- You should know why a model's answer is wrapped in a fixed format: see [Structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs).
- You should have met the baseline of this lab: see [chapter 2](/docs/bits/conversational-ai/webinar/web1/dspy-baseline).
- Reading time: about 70 minutes, plus 5 minutes to run the code.
- After this chapter you can:
  - write a metric that returns a score and a sentence of feedback;
  - say what one GEPA step does, and work out its budget by hand;
  - read a run that did not improve, and explain why with a per-example comparison.
:::

## In 30 seconds

- Everyday example: you sit a practice test. Your teacher marks it and writes a comment on each wrong answer. You revise from the comments and sit the next test.
- Analogy: a coach who watches the match video and says what went wrong teaches more than a coach who only reads out the score.
- GEPA does this for a prompt. A first model answers questions. A second model reads the marks and comments, and writes a better prompt.
- A new prompt stays only if it scores better. The loop stops when the money (calls to the model) runs out.
- The lab's run ended with the same score as before. That is a normal result, and this chapter shows why.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Task LM | The model that does the job being tuned | Reads "I forgot my password" and answers `account` |
| Reflection LM | The model that reads mistakes and rewrites the prompt | Receives 3 wrong answers with comments, returns a new instruction |
| Metric | A function that scores one answer | 1 if the label matches, else 0 |
| Feedback metric | A metric that also returns a sentence | `score=0`, "Predicted billing, correct intent general" |
| Minibatch | A small handful of training examples used for one step | 3 messages |
| Candidate | One version of the instruction | The seed, or the seed plus 2 rules |
| Pareto frontier | Candidates that are best on at least one validation example | A prompt that alone solves example 6 |
| Metric call | One example scored once; the unit of GEPA's budget | Scoring 10 validation examples is 10 calls |
| Budget (`auto`) | How many metric calls GEPA may spend | `light` is 420 calls here |
| Baseline | The score before any optimising | 17 of 25 |

## The big picture

- The lab's second half starts from a baseline score and ends with a per-example comparison.
- Each box is one notebook step. The numbers match the numbered steps used below.

```mermaid
flowchart TB
  A["1. Baseline score<br/>(chapter 2)"] --> B["2. Feedback metric<br/>score + sentence"]
  B --> C["3. Build the optimiser<br/>GEPA with auto budget"]
  C --> D["4. compile: run the loop<br/>(minutes, many model calls)"]
  D --> E["5. Read the optimised program<br/>its instruction"]
  E --> F["6. Score again on the test set"]
  F --> G["7. Per-example comparison<br/>corrected and regressions"]
  G --> H["8. Confusion matrix"]
```

- Caption: the eight notebook steps from baseline to confusion matrix, in order.

## The idea in plain words

- The prompt is a piece of text. GEPA treats that text as the thing to improve.
- The score alone says "wrong". It does not say why. A written comment says why.
- A second model reads the comments and proposes new text. This is the "reflective" part.
- Several prompts are kept alive at once, because one prompt may solve a case the best prompt gets wrong. This is the "Pareto" part.
- New prompts come from old ones, step after step, like generations. This is the "genetic" part.

<Infographic src="/img/bits-conv/web1-a-gepa-loop.png" alt="Five numbered boxes in a row: Run, Generate, Reflect, Propose, Select, with a note that the loop repeats until the compute budget is exhausted." caption="The five stages of one GEPA run: read left to right, then loop until the budget is used." />

## Worked example, step by step

- This example uses 3 messages and one rule. The code below reproduces every number.

**One step by hand.**

1. The seed instruction is "Classify the customer message into the correct intent."
2. Take a minibatch of 3 training messages:
   - "What's the process to close my account?" (correct: `cancellation`)
   - "The app won't load after I updated my payment method." (correct: `technical`)
   - "Where can I find your contact information?" (correct: `general`)
3. The stand-in model answers `account`, `technical`, `general`. It counts the keywords "close" and "account" once each, and `account` wins ties.
4. Score: 2 right out of 3. The failure is the first message.
5. The comment for the failure says: predicted `account`, correct `cancellation`.
6. The reflection step writes one rule from the failed message: if it contains "process", answer `cancellation`.
7. The rewrite scores 3 out of 3 on the same minibatch. 3 is more than 2, so the rewrite is accepted.
8. An accepted rewrite is then scored on all 10 validation examples. Here it scores 9 of 10, the same as the seed.

- In words: a rewrite must beat its parent on the minibatch to get through, and only then pays for a full validation run.

**Why keep more than one candidate (a Pareto example by hand).**

1. Candidate A is right on validation examples 1, 2 and 3 and wrong on 4. Its row is `[1, 1, 1, 0]`.
2. Candidate B is right on examples 1 and 4 only. Its row is `[1, 0, 0, 1]`.
3. Mean scores: A is 0.75 and B is 0.5. A "keep the best average" rule would drop B.
4. The best score on each example is 1 for every example. A ties for best on examples 1, 2, 3, so its coverage is 3. B ties for best on 1 and 4, so its coverage is 2.
5. If the next parent is chosen with chance proportional to coverage, A is chosen with chance 3/5 = 0.6 and B with 2/5 = 0.4.

- In words: B is the only candidate that solves example 4, so it stays in the pool and is still picked 40 per cent of the time.

**The budget by hand.**

$$
N = \left\lfloor \max\!\big(2\,(2p)\log_2 c,\; 1.5\,c\big) \right\rfloor, \qquad
B = V + 5c + 35N + \left(\left\lfloor \tfrac{N+1}{5} \right\rfloor + 1\right)V
$$

- $p$ is the number of prompts being optimised, here 1.
- $c$ is the number of candidates for the chosen level: 6 for `light`, 12 for `medium`, 18 for `heavy`.
- $V$ is the number of validation examples, here 10.
- For `light`: $2 \cdot 2 \cdot \log_2 6 = 10.34$ and $1.5 \cdot 6 = 9$, so $N = 10$.
- Then $B = 10 + 30 + 350 + (\lfloor 11/5 \rfloor + 1) \cdot 10 = 10 + 30 + 350 + 30 = 420$ metric calls.
- 420 calls over 25 training and validation examples is 420 / 25 = 16.8 full passes.
- In words: the budget pays for one validation pass, five trial runs per candidate, N minibatch trials priced at 35 examples each, and a full validation pass every fifth trial.

## The loop the lab runs

- The loop is the same as in the earlier part of the webinar: start with an initial instruction.
- Evaluate it. Find the errors. Use an optimiser to help.
- The optimiser makes the evaluations happen again, and the prompt gets better.
- The cycle repeats until the prompt is good.
- This is what the lab did for the notebook's customer-intent task.

## Calling the optimiser through DSPy

- The optimiser is called through DSPy.
- It runs the base evaluations first.
- You first initialise the optimiser with the settings it needs.
- Then you call the optimisation with that optimiser. In the notebook this call is `optimizer.compile(program, trainset=..., valset=...)`.
- It processes the optimised program. This is the cell that takes a long time to run.
- The run's output is the way to follow it. The notebook cell prints the evaluation on the training and validation examples, again and again.

## Reading the run: what the output shows

- Each pass evaluates the program on examples and prints an average metric.
- The run loops until the budget is used. It does not stop when the score is good.
- At the end the notebook reports the baseline result and the optimised result, so you can compare them.
- The lab's saved output shows the run numbered its steps up to 74.
- The validation score stays at 80 per cent in the lab's saved output. The base program scored 0.8 on 10 of 10 validation examples.
- The optimised result is also 68 per cent. The prompt may change while the evaluation result stays the same.
- The optimiser explored different candidate instructions and checked each one against the predictions.
- After the run, the optimised program is the one to use in the rest of the lab.
- The lab then compares the baseline with the optimised program on the same evaluation.

**What the lab's saved log contains.**

- The run budget line: about 420 metric calls, which is 16.80 full passes over the train and validation examples.
- "Using 10 examples for tracking Pareto scores": the validation set.
- 74 numbered steps. The text of the saved log shows 20 proposed rewrites.
- 11 rewrites were accepted for a full validation run and 7 were rejected as not better than the parent.
- 54 steps were skipped because every example in the minibatch was already right. For those steps the log says no new candidate was proposed.
- The new programs' validation scores visible in the log are 0.6, 0.3, 0.7 and 0.8. The base program scored 0.8.
- The log also holds 34 error lines: 33 are rate-limit errors and 1 is an output that could not be parsed.
- The run took about 15 and a half minutes.

:::warning Failed calls score zero
- A call that fails (a rate limit, an unparseable reply) counts as a wrong answer.
- A good instruction can therefore look bad. The saved log shows errors inside full validation runs, so some low validation scores may be failed calls and not weak instructions.
- The saved log cannot separate the two. The code below shows how much failed calls can lower a score.
:::

## One step of the run, message by message

- The task LM does the task. The reflection LM writes the improvements. The metric judges them.
- It is not fine-tuning: no model weights change.
- The full account of the method, its three words and its reported results is in [chapter 1](/docs/bits/conversational-ai/webinar/web1/apo-foundations).
- The diagram shows what passes between the parts in one step.

```mermaid
sequenceDiagram
  autonumber
  participant G as GEPA
  participant T as Task LM
  participant M as Feedback metric
  participant R as Reflection LM
  G->>G: pick a parent from the pool and a minibatch
  G->>T: ask each message with the parent's instruction
  T-->>G: one label per message
  G->>M: compare labels with the truth
  M-->>G: score and sentence per message
  G->>R: current instruction + examples with feedback
  R-->>G: new instruction
  G->>T: ask the same minibatch with the new instruction
  G->>G: keep it only if it scores higher, then score it on the validation set
```

- Caption: one GEPA step, as nine messages between four parts.
- Steps 1 to 4 are the evaluation of the parent. Steps 5 and 6 are the reflection. Steps 7 and 8 are the test of the rewrite.

## Numerical against textual feedback

- The baseline metric returns a number: 0 or 1, as in the earlier step.
- With an optimiser in place, the optimiser takes all the performed tasks and then returns the result.
- The feedback metric also returns a sentence.
- When the answer is correct, the sentence says the classification was correct.
- When it is wrong, the sentence gives the original customer message, the predicted intent and the correct intent.
- You write that sentence in the metric. The optimiser does not invent it; it reads it and uses it.
- The reflection model receives correct examples too, so it can see what to keep.
- When the optimiser has worked, it gives back an improved instruction.

```mermaid
flowchart LR
  A["Answer from task LM"] --> B{"label equals truth?"}
  B -- yes --> C["score 1<br/>feedback: Correct, the message was classified as X"]
  B -- no --> D["score 0<br/>feedback: message, predicted, correct, what to improve"]
  C --> E["Reflection LM reads both kinds"]
  D --> E
```

- Caption: the metric's two branches, and the one reader of both.

## The optimiser's settings

- `auto="light"` sets a small optimisation budget, enough for this lab. `medium` and `heavy` give larger budgets.
- `reflection_lm` is the model that reasons about improvements.
- `num_threads` says how many evaluations run in parallel.
- `track_stats=True` keeps the optimisation statistics so you can read them afterwards.
- `add_format_failure_as_feedback=True` sends feedback when the output format fails. With `False`, no feedback is sent for that failure. DSPy's default is `False`.
- The run takes about 10 to 20 minutes.

## Where the other optimisers fit

- GEPA is not the right tool every time. When it is, and how OPRO and TextGrad compare, is in [chapter 1](/docs/bits/conversational-ai/webinar/web1/apo-foundations).

## The exercise

- The lab includes a scenario that you can run on your own data.
- You can change the lab's code and test what happens to the optimised program.
- One exercise is a new set of customer support categories. Add them and test.
- The notebook's student challenge uses five new intents: `refund`, `delivery`, `product_issue`, `payment`, `account`.
- Its requirements: at least 20 labelled examples; a split; a DSPy signature; a numerical metric; a feedback metric; GEPA with `auto="light"`; a comparison; at least 3 corrected errors; at least 1 regression if one occurs; an explanation of what changed.

:::warning The challenge as written breaks the lab's split
- With 20 examples and 5 intents, the lab's two-step stratified split fails at the second step. The code section shows the exact error and a fix.
:::

## Closing questions: why both scores were 68 per cent

- In the lab, the optimiser and the baseline both scored 68 per cent. How can you improve on that?
- Start with a weaker initial prompt.
- Increase the validation examples to 20 or 30.
- The result depends on the model. Try changing it, for example to a stronger reflection model.
- A paid plan removes the rate limit. The saved error text offers an upgrade to a paid tier.
- With a small test set and a small model, the lab showed rate limits and could not reach anything beyond 68 per cent.
- Try different settings and see.

```mermaid
flowchart TB
  A["Optimised score equals baseline"] --> B{"Is the seed already strong?"}
  B -- yes --> C["Start from a weaker seed"]
  B -- no --> D{"Did calls fail?"}
  D -- yes --> E["Remove the rate limit, rerun"]
  D -- no --> F{"Is the validation set tiny?"}
  F -- yes --> G["Use 20 to 30 validation examples"]
  F -- no --> H["Try a stronger reflection model"]
```

- Caption: what to try, in order, when a run does not move the score.

## What the notebook does after the run

- Cell order, from the notebook:
  1. Print the optimised program's instruction.
  2. Score it on the test set with the original metric.
  3. Print baseline and optimised scores and the change.
  4. Compare each test example before and after.
  5. List corrected examples: wrong before, right after.
  6. List regressions: right before, wrong after.
  7. Plot a confusion matrix of the optimised program.
- The lab's saved output:
  - baseline 68.0 and optimised 68.0, so a change of 0.0;
  - the corrected table is empty and the regressions table is empty;
  - the printed program shows the seed sentence, "Classify the customer message into the correct intent."
- The notebook's note says exact scores vary with model, provider, split, temperature, budget and library version. There is no single expected accuracy.

:::note Correction
- The notebook first tries `optimized_program.predict.signature.instructions` (commented out) and then prints the whole program.
- A `dspy.Predict` has no `.predict` attribute. The instruction is at `optimized_program.signature.instructions`. The code below uses it.
- The saved printout is the seed instruction because no rewrite beat the seed on the validation set. The saved log shows the base score at 0.8 and, among the later scores visible, none above 0.8.
:::

## Code you can run

:::warning What is real and what is a stand-in
- Real: `dspy.Example`, `dspy.Predict`, `dspy.Signature`, `dspy.Evaluate`, `dspy.GEPA`, the budget, the minibatches and the Pareto bookkeeping.
- Stand-in: both language models. The task LM is a keyword matcher that obeys `Rule:` lines in its instruction. The reflection LM writes one such rule per failed message.
- A stand-in cannot show what a real model would write or score. It shows how the machinery behaves.
:::

- The code builds up in stages. Each stage adds one idea.
- Save blocks marked "save as" under that file name. Later blocks import them.

```mermaid
flowchart LR
  S1["1 Feedback metric"] --> S2["2 Score a minibatch"]
  S2 --> S3["3 Reflect: rewrite"]
  S3 --> S4["4 One step: skip, reject, accept"]
  S4 --> S5["5 Pareto pool"]
  S5 --> S6["6 Full loop"]
  S6 --> S7["7 Real dspy.GEPA"]
  S7 --> S8["8 Compare, errors"]
```

- Caption: the eight code stages; stage 6 is what the lab below animates.

### Shared data: save as `gepa_data.py`

- This reproduces the lab's 50 messages and its 15, 10 and 25 split.

```python
import dspy
import pandas as pd
from sklearn.model_selection import train_test_split

ROWS = """
billing|I was charged twice for my subscription.
billing|Why did you charge me an extra amount?
billing|My payment failed but money was deducted.
billing|I don't understand the charge on my credit card.
billing|I was billed for something I did not buy.
billing|I was charged for the renewal but the app still says my plan expired.
billing|I can get into my account, but the payment page keeps rejecting my card.
billing|I cancelled last week and you billed me again.
billing|The app is working now, but I still need to know why my money was deducted.
billing|I paid successfully, but I don't see the order confirmation.
technical|The application crashes whenever I open it.
technical|The website is showing an error.
technical|The mobile app is not working.
technical|I keep getting a server error.
technical|The screen freezes every time I try to use the app.
technical|The app won't load after I updated my payment method.
technical|My account page keeps timing out.
technical|Every time I try to view my invoices, the system crashes.
technical|The login page loads but then shows a 500 error.
technical|The app keeps asking me to re-enter my credentials.
account|I forgot my password.
account|I cannot log into my account.
account|How can I change my email address?
account|I need to update my account details.
account|My account is locked.
account|I can't sign in after changing my email.
account|My password reset isn't working.
account|I need to recover my account after losing access.
account|How do I add a new payment method to my account?
account|My profile picture won't upload.
cancellation|I want to cancel my subscription.
cancellation|Please terminate my account.
cancellation|How do I stop my subscription?
cancellation|I don't want to continue with the service.
cancellation|I want to close my subscription.
cancellation|I want to delete my account completely.
cancellation|How do I request a refund for my subscription?
cancellation|Can I pause my subscription instead of cancelling?
cancellation|I need to cancel but keep my data.
cancellation|What's the process to close my account?
general|What are your business hours?
general|Where can I find your contact information?
general|Do you provide support on weekends?
general|Tell me more about your service.
general|Where can I learn about your plans?
general|How much does the premium plan cost?
general|Do you offer a free trial?
general|What payment methods do you accept?
general|Is there a student discount?
general|Do you have an API for developers?
"""

df = pd.DataFrame(
    [line.split('|', 1) for line in ROWS.strip().splitlines()],
    columns=['intent', 'text'],
)
temp_df, test_df = train_test_split(df, test_size=0.50, random_state=42, stratify=df['intent'])
train_df, val_df = train_test_split(temp_df, test_size=0.40, random_state=42, stratify=temp_df['intent'])

def to_examples(frame):
    return [
        dspy.Example(text=row['text'], intent=row['intent']).with_inputs('text')
        for _, row in frame.iterrows()
    ]

trainset, valset, testset = to_examples(train_df), to_examples(val_df), to_examples(test_df)

if __name__ == '__main__':
    print('rows', len(df), 'intents', df['intent'].nunique())
    print('train', len(trainset), 'val', len(valset), 'test', len(testset))
    print(trainset[0])
```

**Reading the output.**

```text
rows 50 intents 5
train 15 val 10 test 25
Example({'text': "What's the process to close my account?", 'intent': 'cancellation'}) (input_keys={'text'})
```

- The counts 15, 10 and 25 equal the lab's saved output.
- The first training example is the same message as the lab's saved sample.

**Line by line.**

- `ROWS` holds the lab's messages as `intent|text` lines.
- `stratify=` keeps the five intents in equal shares in every part.
- `.with_inputs('text')` marks `text` as the input and leaves `intent` as the hidden label.

### Shared stand-in models: save as `gepa_standin.py`

- This is the stand-in for both models, built on DSPy's test model `DummyLM`.

```python
import json
import re

from dspy.clients.engines.dummy_engine import DummyEngine
from dspy.lm15 import Message, Response, TextPart, Usage
from dspy.utils import DummyLM

KEYWORDS = {
    "billing": ["charge", "billed", "payment", "money", "deducted", "card", "paid", "invoice"],
    "technical": ["crash", "error", "app", "website", "screen", "freez", "load", "server", "timing"],
    "account": ["account", "password", "log into", "sign in", "email", "credentials", "profile"],
    "cancellation": ["cancel", "terminate", "stop", "close"],
}
PRIORITY = ["account", "billing", "technical", "cancellation"]
STOP = set("the a an i my me to of for is it do you your can how what when where why with and or on in at after this that not but still have has was are".split())
RULE = re.compile(r'Rule: if the message contains "([^"]+)" answer (\w+)\.')


def base_guess(text, known=PRIORITY):
    low = text.lower()
    hits = {k: sum(w in low for w in KEYWORDS[k]) for k in known}
    best = max(known, key=lambda k: (hits[k], -PRIORITY.index(k)))
    return best if hits[best] > 0 else "general"


def classify(instruction, text, known=PRIORITY):
    for word, intent in RULE.findall(instruction):
        if word in text.lower():
            return intent
    return base_guess(text, known)


def write_rules(current, failures):
    rules = []
    for text, gold in failures:
        words = [w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP and len(w) > 3]
        if words:
            rule = f'Rule: if the message contains "{max(words, key=len)}" answer {gold}.'
            if rule not in current and rule not in rules:
                rules.append(rule)
    return current + ("\n" + "\n".join(rules) if rules else "")


class StandInEngine(DummyEngine):
    def _complete_messages(self, messages):
        system, user = messages[0]["content"], messages[-1]["content"]
        if "<text>" in user:
            instruction = system.split("your objective is:")[-1]
            text = re.search(r"<text>\n(.*?)\n</text>", user, re.S).group(1)
            answer = {"intent": classify(instruction, text, self.owner.known)}
        else:
            current = re.search(r"current_instruction ## \]\]\n(.*?)\n\n\[\[ ## examples", user, re.S).group(1)
            items = json.loads(re.search(r"examples_with_feedback ## \]\]\n(.*?)\n\nRespond", user, re.S).group(1))
            failures = [
                (it["Inputs"]["text"], re.search(r"Correct intent: (\w+)", it["Feedback"]).group(1))
                for it in items
                if "Incorrect" in it["Feedback"]
            ]
            answer = {"new_instruction": write_rules(current, failures)}
        reply = self.owner._format_answer_fields(answer)
        return Response(id=None, model="stand-in", message=Message.assistant([TextPart(reply)]),
                        finish_reason="stop", usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0))


class StandInLM(DummyLM):
    def __init__(self, known=PRIORITY):
        super().__init__([])
        self.known = known
        self._engine_spec = StandInEngine(self)


if __name__ == "__main__":
    seed = "Classify the customer message into the correct intent."
    for message in ["I was charged twice for my subscription.", "What's the process to close my account?"]:
        print(message, "->", classify(seed, message))
    rewritten = write_rules(seed, [("What's the process to close my account?", "cancellation")])
    print(rewritten)
    print(classify(rewritten, "What's the process to close my account?"))
```

**Reading the output.**

```text
I was charged twice for my subscription. -> billing
What's the process to close my account? -> account
Classify the customer message into the correct intent.
Rule: if the message contains "process" answer cancellation.
cancellation
```

- The seed instruction sends "close my account" to `account`, which is wrong.
- After one rule is written, the same message goes to `cancellation`.

**Line by line.**

- `KEYWORDS` lists substrings per intent. `PRIORITY` breaks ties, with `account` first.
- `classify` obeys the first `Rule:` line that matches. Otherwise it counts keywords.
- `write_rules` takes the longest content word of each failed message as the trigger.
- In `StandInEngine`, a prompt that contains `<text>` is a task call. Anything else is a reflection call.
- The reflection branch reads the JSON of examples, keeps those marked "Incorrect", and returns `new_instruction`.
- `_format_answer_fields` writes the reply in the format DSPy will parse, so the real parsing code runs.
- `StandInLM(known)`: `known` lists the keyword groups the model knows. A shorter list is a weaker model.

### Stage 1: the feedback metric on one answer

- Smallest version: score one answer and write the comment. Save as `stage1_metric.py`.

```python
import dspy

from gepa_data import trainset


def intent_metric_with_feedback(example, prediction, trace=None, pred_name=None, pred_trace=None):
    gold = example.intent.strip().lower()
    pred = str(prediction.intent).strip().lower()
    score = int(gold == pred)
    if score == 1:
        feedback = f"Correct. The message '{example.text}' was correctly classified as '{gold}'."
    else:
        feedback = (
            f"Incorrect classification.\n"
            f"Customer message: {example.text}\n"
            f"Predicted intent: {pred}\n"
            f"Correct intent: {gold}\n"
            f"Improve the instructions so these intents are distinguished reliably."
        )
    return dspy.Prediction(score=score, feedback=feedback)


if __name__ == "__main__":
    example = trainset[1]
    print(example.text, "->", example.intent)
    for guess in ("technical", "billing"):
        result = intent_metric_with_feedback(example, dspy.Prediction(intent=guess))
        print("guess", guess, "score", result.score)
        print(result.feedback)
```

**Reading the output.**

```text
The app won't load after I updated my payment method. -> technical
guess technical score 1
Correct. The message 'The app won't load after I updated my payment method.' was correctly classified as 'technical'.
guess billing score 0
Incorrect classification.
Customer message: The app won't load after I updated my payment method.
Predicted intent: billing
Correct intent: technical
Improve the instructions so these intents are distinguished reliably.
```

- A right guess gives score 1 and a one-line confirmation.
- A wrong guess gives score 0 and a comment with the message, the guess and the truth. A comment without the correct label would give the reflection model little to learn from.

**Line by line.**

- `pred_name` and `pred_trace` are in the signature because GEPA passes them. A plain metric would not need them.
- `dspy.Prediction(score=..., feedback=...)` is the shape GEPA reads.

### Stage 2: score a minibatch

- Add a function that scores a few messages and keeps the failures. Save as `stage2_batch.py`.

```python
from gepa_data import train_df
from gepa_standin import PRIORITY, classify

SEED_TEXT = "Classify the customer message into the correct intent."
TRAIN = list(zip(train_df["text"], train_df["intent"]))


def score_batch(instruction, rows, known=PRIORITY):
    hits, failures = 0, []
    for text, gold in rows:
        guess = classify(instruction, text, known)
        if guess == gold:
            hits += 1
        else:
            failures.append((text, guess, gold))
    return hits, failures


if __name__ == "__main__":
    batch = TRAIN[0:3]
    hits, failures = score_batch(SEED_TEXT, batch)
    print("minibatch:", [text for text, _ in batch])
    print("seed instruction got", hits, "of", len(batch))
    for text, guess, gold in failures:
        print("  failed:", text, "| predicted", guess, "| correct", gold)
```

**Reading the output.**

```text
minibatch: ["What's the process to close my account?", "The app won't load after I updated my payment method.", 'Where can I find your contact information?']
seed instruction got 2 of 3
  failed: What's the process to close my account? | predicted account | correct cancellation
```

- This is steps 2 to 5 of the worked example: 2 of 3, and one failure.

### Stage 3: reflect and rewrite

- Add the rewrite. Save as `stage3_reflect.py`.

```python
from gepa_standin import write_rules
from stage2_batch import SEED_TEXT, TRAIN, score_batch


def reflect(instruction, failures):
    return write_rules(instruction, [(text, gold) for text, _, gold in failures])


if __name__ == "__main__":
    batch = TRAIN[0:3]
    before, failures = score_batch(SEED_TEXT, batch)
    child = reflect(SEED_TEXT, failures)
    after, _ = score_batch(child, batch)
    print("child instruction:")
    print(child)
    print("minibatch score:", before, "->", after)
    again = reflect(child, failures)
    print("same failure again, child unchanged:", again == child)
```

**Reading the output.**

```text
child instruction:
Classify the customer message into the correct intent.
Rule: if the message contains "process" answer cancellation.
minibatch score: 2 -> 3
same failure again, child unchanged: True
```

- The rule uses the word "process", and the minibatch goes from 2 to 3.
- Giving the same failure again changes nothing, because duplicate rules are skipped.

### Stage 4: one step, with three outcomes

- Add the decision. Save as `stage4_iteration.py`.

```python
from gepa_data import val_df
from stage2_batch import SEED_TEXT, TRAIN, score_batch
from stage3_reflect import reflect

VAL = list(zip(val_df["text"], val_df["intent"]))


def one_iteration(parent, batch):
    old, failures = score_batch(parent, batch)
    if old == len(batch):
        return "skip", None, old, None
    child = reflect(parent, failures)
    new, _ = score_batch(child, batch)
    if new <= old:
        return "reject", None, old, new
    return "accept", child, old, new


if __name__ == "__main__":
    decision, child, old, new = one_iteration(SEED_TEXT, TRAIN[0:3])
    print("decision:", decision, "| minibatch", old, "->", new)
    seed_val, _ = score_batch(SEED_TEXT, VAL)
    child_val, _ = score_batch(child, VAL)
    print("validation, seed:", seed_val, "of", len(VAL), "| child:", child_val, "of", len(VAL))
    decision, _, old, new = one_iteration(SEED_TEXT, TRAIN[3:6])
    print("next minibatch:", decision, "| parent scored", old)
```

**Reading the output.**

```text
decision: accept | minibatch 2 -> 3
validation, seed: 9 of 10 | child: 9 of 10
next minibatch: skip | parent scored 3
```

- The first step is accepted (2 to 3). Its validation score is 9 of 10, the same as the seed.
- The next minibatch is already perfect for the parent, so the step is skipped and no model call is spent on a rewrite.

```mermaid
flowchart TB
  A["Parent scores the minibatch"] --> B{"all right?"}
  B -- yes --> S["skip"]
  B -- no --> C["Reflect: write a rewrite"]
  C --> D["Rewrite scores the same minibatch"]
  D --> E{"more than the parent?"}
  E -- no --> R["reject"]
  E -- yes --> F["accept: score on validation set, add to pool"]
```

- Caption: the three outcomes of `one_iteration`: skip, reject, accept.

### Stage 5: the Pareto pool

- Add the choice of parent from the hand example. Save as `stage5_pareto.py`.

```python
def coverage(vals):
    best = [max(v[j] for v in vals) for j in range(len(vals[0]))]
    return [sum(v[j] == best[j] for j in range(len(best))) for v in vals]


def pick_parent(vals, state):
    state = (state * 1664525 + 1013904223) % 2**32
    weights = coverage(vals)
    target, run = state / 2**32 * sum(weights), 0
    for index, weight in enumerate(weights):
        run += weight
        if target < run:
            return index, state
    return len(weights) - 1, state


if __name__ == "__main__":
    vals = [[1, 1, 1, 0], [1, 0, 0, 1]]
    print("mean scores:", [sum(v) / len(v) for v in vals])
    weights = coverage(vals)
    print("coverage:", weights, "chance of parent:", [round(w / sum(weights), 2) for w in weights])
    state, picks = 1, []
    for _ in range(10):
        parent, state = pick_parent(vals, state)
        picks.append(parent)
    print("ten draws:", picks)
```

**Reading the output.**

```text
mean scores: [0.75, 0.5]
coverage: [3, 2] chance of parent: [0.6, 0.4]
ten draws: [0, 0, 0, 1, 0, 0, 1, 0, 0, 1]
```

- Means are 0.75 and 0.5. Coverage is 3 and 2, so the chances are 0.6 and 0.4.
- In ten draws, candidate 1 (B) was picked 3 times. It would never be picked under "best average only".

**Line by line.**

- The `state` update is a small seeded random generator, so the draws repeat on every run and in the lab.
- `coverage` counts, for each candidate, the validation examples where it ties for the best score.

### Stage 6: the full loop

- Join the stages into one file. This is what the lab animates. Save as `gepa_loop.py`.

```python
from gepa_data import test_df, train_df, val_df
from gepa_standin import PRIORITY, classify, write_rules

SEED_TEXT = "Classify the customer message into the correct intent."
TRAIN = list(zip(train_df["text"], train_df["intent"]))
VAL = list(zip(val_df["text"], val_df["intent"]))
TEST = list(zip(test_df["text"], test_df["intent"]))


def hit(instruction, row, known):
    return int(classify(instruction, row[0], known) == row[1])


def coverage(vals):
    best = [max(v[j] for v in vals) for j in range(len(vals[0]))]
    return [sum(v[j] == best[j] for j in range(len(best))) for v in vals]


def pick_parent(vals, state):
    state = (state * 1664525 + 1013904223) % 2**32
    weights = coverage(vals)
    target, run = state / 2**32 * sum(weights), 0
    for index, w in enumerate(weights):
        run += w
        if target < run:
            return index, state
    return len(weights) - 1, state


def run(known, budget=420, size=3, seed=1):
    pool = [SEED_TEXT]
    vals = [[hit(SEED_TEXT, r, known) for r in VAL]]
    calls, state, step, log = len(VAL), seed, 0, []
    while calls < budget:
        step += 1
        parent, state = pick_parent(vals, state)
        batch = [TRAIN[(size * (step - 1) + k) % len(TRAIN)] for k in range(size)]
        old = [hit(pool[parent], r, known) for r in batch]
        calls += size
        if sum(old) == size:
            log.append((step, parent, sum(old), None, "skip: batch perfect", None))
            continue
        failures = [(r[0], r[1]) for r, ok in zip(batch, old) if not ok]
        child = write_rules(pool[parent], failures)
        new = [hit(child, r, known) for r in batch]
        calls += size
        if sum(new) <= sum(old):
            log.append((step, parent, sum(old), sum(new), "reject", None))
            continue
        vals.append([hit(child, r, known) for r in VAL])
        pool.append(child)
        calls += len(VAL)
        log.append((step, parent, sum(old), sum(new), "accept", sum(vals[-1])))
    best = max(range(len(pool)), key=lambda i: (sum(vals[i]), -i))
    return pool, vals, best, log, calls


if __name__ == "__main__":
    for name, known in [("strong seed", PRIORITY), ("weak seed", ["billing", "technical"])]:
        pool, vals, best, log, calls = run(known)
        kinds = [entry[4].split(":")[0] for entry in log]
        test = lambda inst: sum(hit(inst, r, known) for r in TEST)
        print(name, "| steps", len(log), "| skip", kinds.count("skip"), "reject", kinds.count("reject"), "accept", kinds.count("accept"))
        print("  pool", len(pool), "| metric calls", calls, "| validation correct per candidate", [sum(v) for v in vals])
        print("  best candidate", best, "| validation", sum(vals[best]), "| test: seed", test(pool[0]), "best", test(pool[best]), "of", len(TEST))
        for entry in log[:6]:
            print("   ", entry)
```

**Reading the output.**

```text
strong seed | steps 79 | skip 60 reject 7 accept 12
  pool 13 | metric calls 424 | validation correct per candidate [9, 9, 8, 8, 9, 8, 8, 8, 8, 8, 9, 8, 8]
  best candidate 0 | validation 9 | test: seed 19 best 19 of 25
    (1, 0, 2, 3, 'accept', 9)
    (2, 0, 3, None, 'skip: batch perfect', None)
    (3, 1, 3, None, 'skip: batch perfect', None)
    (4, 1, 2, 3, 'accept', 8)
    (5, 0, 3, None, 'skip: batch perfect', None)
    (6, 1, 3, None, 'skip: batch perfect', None)
weak seed | steps 35 | skip 11 reject 0 accept 24
  pool 25 | metric calls 427 | validation correct per candidate [6, 6, 7, 9, 9, 6, 7, 7, 6, 7, 9, 9, 9, 7, 7, 9, 6, 7, 9, 6, 9, 6, 9, 8, 7]
  best candidate 3 | validation 9 | test: seed 14 best 16 of 25
    (1, 0, 2, 3, 'accept', 6)
    (2, 0, 2, 3, 'accept', 7)
    (3, 1, 1, 3, 'accept', 9)
    (4, 3, 1, 3, 'accept', 9)
    (5, 0, 2, 3, 'accept', 6)
    (6, 2, 2, 3, 'accept', 7)
```

- Strong seed: 79 steps. 60 skipped, 7 rejected, 12 accepted. The pool has 13 candidates.
- The best candidate is the seed itself (validation 9 of 10). Its test score is 19 of 25, the same as the seed.
- Weak seed: 35 steps, 24 accepted, a pool of 25. Validation rises from 6 to 9 of 10.
- The test score rises from 14 to 16 of 25, which is 56 per cent to 64 per cent.
- Metric calls end at 424 and 427, above the 420 budget, because the step that crosses the limit is finished.

**Line by line.**

- `coverage` and `pick_parent` are the stage 5 code.
- The batch is `TRAIN[(size * (step - 1) + k) % len(TRAIN)]`, so minibatches walk through the training set and wrap round.
- `calls` counts every example scored: the first validation pass, the batch for the parent, the batch for the rewrite, and the validation pass of each accepted candidate.
- `best` uses `(sum(vals[i]), -i)`: highest validation score, and the earliest candidate on a tie.

### Stage 7: the real `dspy.GEPA`

- Now the same job through the real optimiser, with the lab's settings. Save as `stage7_dspy_gepa.py`.

```python
import logging

import dspy

from gepa_data import testset, trainset, valset
from gepa_standin import PRIORITY, StandInLM
from stage1_metric import intent_metric_with_feedback

logging.getLogger("dspy").setLevel(logging.WARNING)


class IntentClassification(dspy.Signature):
    """Classify the customer message into the correct intent."""

    text = dspy.InputField(desc="Customer's message")
    intent = dspy.OutputField(desc="One of: billing, technical, account, cancellation, general")


def intent_metric(example, prediction, trace=None):
    return int(example.intent.strip().lower() == str(prediction.intent).strip().lower())


def run_gepa(known):
    task_lm = StandInLM(known)
    dspy.configure(lm=task_lm)
    program = dspy.Predict(IntentClassification)
    optimizer = dspy.GEPA(
        metric=intent_metric_with_feedback,
        auto="light",
        reflection_lm=StandInLM(),
        num_threads=2,
        track_stats=True,
        add_format_failure_as_feedback=True,
    )
    optimized = optimizer.compile(program, trainset=trainset, valset=valset)
    return program, optimized, optimizer


def evaluate(program, devset):
    runner = dspy.Evaluate(devset=devset, metric=intent_metric, num_threads=1, display_progress=False, display_table=0)
    return runner(program).score


if __name__ == "__main__":
    program, optimized, optimizer = run_gepa(PRIORITY)
    details = optimized.detailed_results
    print("metric call budget:", optimizer.max_metric_calls, "=", round(optimizer.max_metric_calls / 25, 2), "full evaluations of train+val")
    print("candidates found:", len(details.candidates), "| metric calls used:", details.total_metric_calls)
    print("validation score per candidate:", [round(s, 1) for s in details.val_aggregate_scores])
    print("best candidate index:", details.best_idx)
    print("parents:", details.parents)
    print("candidates that tie for best on each validation example:")
    for example_id, members in details.per_val_instance_best_candidates.items():
        print("  example", example_id, "->", sorted(members) if len(members) < 10 else "all")
    print("test score, baseline:", evaluate(program, testset))
    print("test score, optimised:", evaluate(optimized, testset))
    print("optimised instruction:", repr(optimized.signature.instructions))
```

**Reading the output.**

```text

metric call budget: 420 = 16.8 full evaluations of train+val
candidates found: 16 | metric calls used: 427
validation score per candidate: [0.9, 0.8, 0.9, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8]
best candidate index: 0
parents: [[None], [0], [0], [2], [2], [2], [2], [2], [2], [2], [2], [2], [2], [2], [2], [2]]
candidates that tie for best on each validation example:
  example 0 -> all
  example 1 -> all
  example 2 -> all
  example 3 -> all
  example 4 -> all
  example 5 -> all
  example 6 -> [0, 2]
  example 7 -> all
  example 8 -> all
  example 9 -> all
test score, baseline: 76.0
test score, optimised: 76.0
optimised instruction: 'Classify the customer message into the correct intent.'
```

- The budget is 420 calls, or 16.8 full passes. This is the same pair of numbers as in the lab's saved log.
- The run found 16 candidates and used 427 calls.
- Validation scores: the seed 0.9, candidate 2 also 0.9, the rest 0.8.
- The best index is 0, so the seed is returned. The first of the tied candidates wins.
- Candidates 1 and 2 have parent 0, and from candidate 3 on the parent is 2. Candidate 2 became the favourite parent.
- Only candidates 0 and 2 get validation example 6 right. That is the Pareto frontier for that example.
- Test score: baseline 76.0 and optimised 76.0. The printed instruction equals the seed.
- This has the same shape as the lab's saved result: no gain, and the seed instruction back.

**Line by line.**

- `logging.getLogger("dspy").setLevel(logging.WARNING)` hides the progress lines that the lab shows.
- `intent_metric` is the plain 0 or 1 metric for evaluation. `intent_metric_with_feedback` is the GEPA metric.
- `track_stats=True` makes `details` available on the returned program.
- `per_val_instance_best_candidates` maps each validation example to the candidates that score best on it.
- `optimized.signature.instructions` is the correct place for a `Predict` module's instruction.

### The budget formula, checked against the library

- Save as `extra_budget.py`.

```python
import math

import dspy

from gepa_standin import StandInLM

LEVELS = {"light": 6, "medium": 12, "heavy": 18}


def auto_budget(candidates, val_size, predictors=1, minibatch=35, every=5):
    trials = int(max(2 * (predictors * 2) * math.log2(candidates), 1.5 * candidates))
    total = val_size + candidates * 5 + trials * minibatch
    total += ((trials + 1) // every + 1) * val_size
    if trials < every:
        total += val_size
    return trials, total


if __name__ == "__main__":
    for level, candidates in LEVELS.items():
        trials, total = auto_budget(candidates, val_size=10)
        library = dspy.GEPA(metric=lambda *a: 0, auto=level, reflection_lm=StandInLM())
        print(level, "| candidates", candidates, "| trials", trials, "| my formula", total,
              "| library", library.auto_budget(1, candidates, 10), "| full evals", round(total / 25, 2))
```

**Reading the output.**

```text
light | candidates 6 | trials 10 | my formula 420 | library 420 | full evals 16.8
medium | candidates 12 | trials 18 | my formula 740 | library 740 | full evals 29.6
heavy | candidates 18 | trials 27 | my formula 1105 | library 1105 | full evals 44.2
```

- My formula and the library's `auto_budget` agree: 420, 740 and 1105.
- The formula prices each trial at 35 examples, but a GEPA step here uses 3. So the budget is an upper estimate, and the run spent its 420 calls in many more steps.

### What the reflection model is given

- Save as `extra_reflection_prompt.py`.

```python
import json
import logging

import dspy

from gepa_data import trainset, valset
from gepa_standin import StandInEngine, StandInLM
from stage1_metric import intent_metric_with_feedback
from stage7_dspy_gepa import IntentClassification

logging.getLogger("dspy").setLevel(logging.CRITICAL)
SEEN = []


class SpyEngine(StandInEngine):
    def _complete_messages(self, messages):
        SEEN.append(messages)
        return super()._complete_messages(messages)


class SpyLM(StandInLM):
    def __init__(self):
        super().__init__()
        self._engine_spec = SpyEngine(self)


if __name__ == "__main__":
    dspy.configure(lm=StandInLM())
    optimizer = dspy.GEPA(metric=intent_metric_with_feedback, max_metric_calls=40,
                          reflection_lm=SpyLM(), num_threads=1)
    optimizer.compile(dspy.Predict(IntentClassification), trainset=trainset, valset=valset)
    print("reflection calls made:", len(SEEN))
    system, user = SEEN[0][0]["content"], SEEN[0][-1]["content"]
    print("task description given to the reflection model starts:")
    print(system.split("your objective is:")[-1].strip()[:210])
    body = user.split("[[ ## examples_with_feedback ## ]]")[1].split("Respond with")[0]
    for item in json.loads(body):
        print("-", item["Inputs"]["text"], "| answered", item["Generated Outputs"]["intent"])
        print("   feedback:", item["Feedback"].splitlines()[-2:])
```

**Reading the output.**

```text

reflection calls made: 2
task description given to the reflection model starts:
I provided an assistant with instructions to perform a task for me. You are given those instructions, along with examples of different task inputs provided to the assistant, the assistant's response for each of
- What payment methods do you accept? | answered billing
   feedback: ['Correct intent: general', 'Improve the instructions so these intents are distinguished reliably.']
- I forgot my password. | answered account
   feedback: ["Correct. The message 'I forgot my password.' was correctly classified as 'account'."]
- I need to cancel but keep my data. | answered cancellation
   feedback: ["Correct. The message 'I need to cancel but keep my data.' was correctly classified as 'cancellation'."]
```

- The reflection model gets the current instruction and a list of examples.
- Each example has the input, the answer and the feedback.
- Right answers are in the list too, with the "Correct" sentence.

### Stage 8: baseline against optimised, with a weak seed

- With a weak starting model the optimiser has room to work. Save as `stage8_compare.py`.

```python
import logging

import pandas as pd
from sklearn.metrics import confusion_matrix

from gepa_data import testset
from stage7_dspy_gepa import evaluate, run_gepa

logging.getLogger("dspy").setLevel(logging.WARNING)
LABELS = ["billing", "technical", "account", "cancellation", "general"]


def compare(known):
    program, optimized, _ = run_gepa(known)
    rows = [
        {
            "text": e.text,
            "actual": e.intent,
            "before": str(program(text=e.text).intent),
            "after": str(optimized(text=e.text).intent),
        }
        for e in testset
    ]
    return pd.DataFrame(rows), program, optimized


if __name__ == "__main__":
    frame, program, optimized = compare(["billing", "technical"])
    print("test score, baseline:", evaluate(program, testset), "| optimised:", evaluate(optimized, testset))
    corrected = frame[(frame.before != frame.actual) & (frame.after == frame.actual)]
    regressions = frame[(frame.before == frame.actual) & (frame.after != frame.actual)]
    print("corrected:", len(corrected))
    print(corrected[["text", "actual"]].to_string(index=False))
    print("regressions:", len(regressions))
    print(regressions[["text", "actual", "after"]].to_string(index=False))
    matrix = confusion_matrix(frame["actual"], frame["after"], labels=LABELS)
    print(pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_string())
    print("optimised instruction:")
    print(optimized.signature.instructions)
```

**Reading the output.**

```text

test score, baseline: 56.0 | optimised: 56.0
corrected: 4
                                              text       actual
                             My account is locked.      account
Can I pause my subscription instead of cancelling? cancellation
                  My password reset isn't working.      account
              I need to update my account details.      account
regressions: 4
                                                                    text    actual        after
I can get into my account, but the payment page keeps rejecting my card.   billing      general
                          I cancelled last week and you billed me again.   billing cancellation
                               My payment failed but money was deducted.   billing      general
                                       My account page keeps timing out. technical      account
              billing  technical  account  cancellation  general
billing             2          0        0             1        2
technical           1          3        1             0        0
account             0          1        3             0        1
cancellation        0          0        2             1        2
general             0          0        0             0        5
optimised instruction:
Classify the customer message into the correct intent.
Rule: if the message contains "payment" answer general.
Rule: if the message contains "password" answer account.
Rule: if the message contains "cancel" answer cancellation.
Rule: if the message contains "changing" answer account.
Rule: if the message contains "process" answer cancellation.
Rule: if the message contains "account" answer account.
```

- Baseline 56.0 and optimised 56.0: no net change.
- But 4 examples were corrected and 4 regressed. The sum cancels out.
- The rule "payment means general" came from one message ("What payment methods do you accept?"). It broke two billing messages that contain "payment".
- The rule "account means account" fixed three account messages and broke "My account page keeps timing out", which is technical.
- The confusion matrix shows where the errors sit. Of 5 cancellation messages only 1 is right, and 2 go to `account` and 2 to `general`.

**Line by line.**

- `corrected` and `regressions` are the notebook's own two filters.
- `confusion_matrix(..., labels=LABELS)` fixes the row and column order.

### When calls fail

- Save as `extra_flaky.py`.

```python
import logging
import threading

import dspy

from gepa_data import testset
from gepa_standin import StandInLM
from stage7_dspy_gepa import IntentClassification, intent_metric

logging.getLogger("dspy").setLevel(logging.CRITICAL)


class FlakyLM(StandInLM):
    def __init__(self, every):
        super().__init__()
        self.every, self.calls, self.lock = every, 0, threading.Lock()

    def __call__(self, *args, **kwargs):
        with self.lock:
            self.calls += 1
            fail = self.calls % self.every == 0
        if fail:
            raise RuntimeError("rate limit reached")
        return super().__call__(*args, **kwargs)


if __name__ == "__main__":
    program = dspy.Predict(IntentClassification)
    for label, lm in [("no failures", StandInLM()), ("every 5th call fails", FlakyLM(5)), ("every 3rd call fails", FlakyLM(3))]:
        with dspy.context(lm=lm):
            runner = dspy.Evaluate(devset=testset, metric=intent_metric, num_threads=1,
                                   display_progress=False, display_table=0, max_errors=100)
            print(label, "->", runner(program).score)
```

**Reading the output.**

```text
no failures -> 76.0
every 5th call fails -> 60.0
every 3rd call fails -> 52.0
```

- The same program, on the same 25 messages, scores 76.0, 60.0 and 52.0 as the failure rate rises.
- Nothing about the prompt changed. Only the calls that failed.

**Line by line.**

- `FlakyLM` raises an error on every `every`-th call. The lock keeps the count right when threads call it.
- `max_errors=100` stops `dspy.Evaluate` from giving up early. A failed example scores zero.

### The student challenge: the split

- Save as `extra_challenge_split.py`.

```python
import pandas as pd
from sklearn.model_selection import train_test_split

INTENTS = ["refund", "delivery", "product_issue", "payment", "account"]
frame = pd.DataFrame({"intent": [i for i in INTENTS for _ in range(4)], "text": [f"{i} {k}" for i in INTENTS for k in range(4)]})
print("rows", len(frame), "per intent", frame["intent"].value_counts().unique())

temp, test = train_test_split(frame, test_size=0.50, random_state=42, stratify=frame["intent"])
print("first split: temp", len(temp), "test", len(test))

try:
    train, val = train_test_split(temp, test_size=0.40, random_state=42, stratify=temp["intent"])
except ValueError as error:
    print("stratified second split fails:", error)

train, val = train_test_split(temp, test_size=0.40, random_state=42)
print("without stratify: train", len(train), "val", len(val))
print("val intents:", sorted(val["intent"]))
```

**Reading the output.**

```text
rows 20 per intent [4]
first split: temp 10 test 10
stratified second split fails: The test_size = 4 should be greater or equal to the number of classes = 5
without stratify: train 6 val 4
val intents: ['account', 'payment', 'refund', 'refund']
```

- 20 examples with 4 per intent split 50/50 into 10 and 10. The second split would give a validation set of 4.
- Stratifying 4 examples over 5 intents is impossible, so scikit-learn raises an error.
- Without `stratify`, the split works but the validation set has no `delivery`, `product_issue` or a second `payment`. It is a thin check.
- A fix is to use all 20 for training and validation together (GEPA accepts no validation set and reuses the training set, with a warning), or to write at least 40 examples.

:::note Added for this site
- Everything in the code section is added for this site, including the stand-in models and the hand-built loop. The webinar material does not contain it.
:::

## Lab: the reflection loop with a Pareto pool

- The lab runs the stage 6 loop in the browser, one step at a time.
- Its defaults (strong seed, 420 calls, minibatch 3, seed 1) reproduce the printed numbers: 79 steps, 60 skips, 7 rejections, 12 acceptances, a pool of 13.
- The maths is the same as `gepa_loop.py`. It was checked on 54 settings against the Python output.

<BitsGepaLoopLab />

**What each control does**

- **Play, Step, Reset.** Play runs the steps on a timer, Step advances one, and Reset goes back to the start.
- **starting instruction.** Strong means the stand-in knows all four keyword groups. Weak knows billing and technical only.
- **budget (metric calls).** How many examples the loop may score before it stops.
- **minibatch size.** How many training messages one step uses.
- **random seed.** Changes which parent is drawn from the pool.
- **show data.** Shows one row per step with the decision and the calls used.

**Try it yourself**

1. Keep the defaults and press Play to the end.
   - You see 79 steps and a pool of 13. The best candidate is the seed, with 9 of 10 on validation, and the test score is 19 of 25 for both.
   - The seed already answers most messages, so there is little to fix. This is the shape of the lab's own result.
2. Change the starting instruction to Weak.
   - You see 35 steps and a pool of 25. Validation goes from 6 to 9 of 10, and the test score goes from 14 to 16 of 25.
   - The weak seed has real errors for the rewrites to fix.
3. Keep Weak and set the budget to 60.
   - The best candidate is again number 3, with 9 of 10 and 16 of 25 on the test. The run uses 74 calls, against 427 before: about 5.8 times fewer.
   - More budget did not help here, because the useful rules were found early.
4. Keep Weak and 420 calls. Set the minibatch size to 1, then 5.
   - Size 1 gives a test score of 14 of 25. Size 5 gives 15 of 25. Size 3 gave 16.
   - A minibatch of one chases single messages. A minibatch of five finds few failures to learn from.

## Common mistakes

1. **Reading "no change" as "GEPA is broken".**
   - Why it feels right: the whole point was a better score.
   - Instead: look at the seed's score, the size of the validation set and the failed calls. A strong seed on 10 validation examples leaves almost nothing to gain.
2. **Treating a low score as a bad prompt when calls failed.**
   - Why it feels right: the log shows a number and the number is low.
   - Instead: count the error lines. Failed calls score zero, so rerun without the rate limit.
3. **Judging by the validation score only.**
   - Why it feels right: the validation score picks the winner.
   - Instead: use the test set and the per-example comparison. The weak-seed loop raised validation from 6 to 9 of 10, yet its test score moved by only 2 of 25. The real-optimiser run moved it by 0.
4. **Writing feedback that only says "wrong".**
   - Why it feels right: the score already says wrong.
   - Instead: put the message, the guess and the correct label in the sentence, so the reflection model can see the pattern.
5. **Stratifying a tiny split.**
   - Why it feels right: the lab does it.
   - Instead: check the number of examples per class first. A class count above the split size makes scikit-learn stop.

## Practice questions

:::note Added for this site
- The webinar had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Why does GEPA use two models?</summary>

- The task LM does the job being tuned: it labels messages.
- The reflection LM reads the mistakes and rewrites the instruction.
- Using separate models lets a small cheap model do the task while a stronger model does the reasoning about improvements.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What does a feedback metric return that a plain metric does not?</summary>

- A plain metric returns a number, 0 or 1.
- A feedback metric returns the score and a sentence.
- For a wrong answer the sentence names the message, the guess and the correct label.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Work out the `light` budget for 10 validation examples.</summary>

1. $c = 6$, $p = 1$, $V = 10$.
2. $2 \cdot 2 \cdot \log_2 6 = 10.34$ and $1.5 \cdot 6 = 9$, so $N = 10$.
3. $B = 10 + 30 + 350 + (\lfloor 11/5 \rfloor + 1) \cdot 10 = 420$.
4. 420 calls over 25 examples is 16.8 full passes.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Candidates A = [1, 0, 1, 1] and B = [0, 1, 1, 0] are scored on 4 validation examples. Find each one's coverage and chance of being the next parent.</summary>

1. The best score on examples 1 to 4 is [1, 1, 1, 1].
2. A ties for best on examples 1, 3 and 4: coverage 3.
3. B ties for best on examples 2 and 3: coverage 2.
4. Chances are 3/5 = 0.6 and 2/5 = 0.4.
5. B has the lower mean (0.5 against 0.75) but is the only one right on example 2, so it stays.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A run ends with baseline 68.0, optimised 68.0, no corrected examples and no regressions. Name three possible reasons.</summary>

- The seed was already strong, and the best candidate was the seed.
- The validation set was too small (10 examples) to show a gain.
- Failed calls (rate limits) lowered the scores of good rewrites.
- A fourth: the reflection model was too weak to write a useful rewrite.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> A program scores 19 of 25. One in five calls fails. What score do you expect, and why is it a problem for GEPA?</summary>

- A failed call scores zero, so about one in five answers is lost.
- The code above gave 60.0 for one failure in five, down from 76.0.
- GEPA compares a rewrite with its parent by score, so a good rewrite can be rejected by bad luck with failed calls.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> The weak-seed run corrected 4 test messages and broke 4. What does that say about the rule "payment means general"?</summary>

- It came from one message about payment methods, which is a general question.
- Many billing messages contain "payment", so the rule broke them.
- A rule built from one example fits that example and may not fit others. A larger minibatch and a larger validation set would catch this earlier.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> You have 20 labelled examples over 5 intents. How do you split them for GEPA?</summary>

- The lab's second stratified split fails: a validation set of 4 cannot hold 5 classes.
- Option 1: split without `stratify` for the second step, and check the class counts by eye.
- Option 2: write more examples, so that each split holds every class.
- Option 3: pass no validation set. GEPA then reuses the training set and warns that it may overfit.

</details>

## Go deeper

- Agrawal et al., "GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning", arXiv 2507.19457, abstract page read on 1 December 2026.
- DSPy documentation, GEPA overview (dspy.ai/api/optimizers/GEPA/overview), read on 1 December 2026: the metric signature and the Pareto frontier.
- The `dspy.GEPA` source and docstring of the installed DSPy 3.5.0 package, read on 1 December 2026: the default settings and the `auto_budget` method.

## Check yourself

- I can write a metric that returns a score and a sentence.
- I can say what the task LM and the reflection LM each do.
- I can walk one GEPA step: parent, minibatch, feedback, rewrite, accept or reject.
- I can work out the `light` budget of 420 by hand.
- I can explain why a Pareto pool keeps a candidate with a lower average.
- I can explain why a run can end with the same score as the baseline.
- I can use the corrected and regression lists to explain a flat score.

## Where to go next

- Next: the [cheatsheet of this webinar](/docs/bits/conversational-ai/webinar/web1/cheatsheet), for a one-page review.
- Back: the webinar overview, [Conversational AI webinars](/docs/bits/conversational-ai/webinar/overview).
- Related: the reasoning behind written feedback in [Reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts).
