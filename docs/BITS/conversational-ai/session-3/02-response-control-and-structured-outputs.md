---
id: bits-conv-s3-structured-outputs
title: "Response control and structured outputs"
sidebar_label: "2 · Structured outputs"
sidebar_position: 2
slug: /bits/conversational-ai/session-3/structured-outputs
description: "Temperature and top-p with a cumulative-probability worked example, why programs need structured output, JSON schema contracts, the three layers of guide, validate and constrain, and the libraries Instructor, Outlines, Guidance and LMQL."
tags: [bits, conversational-ai, structured-output, sampling]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Sampling settings shape how random a reply is, and a schema plus validation, or constrained decoding, makes the reply safe for a program to use.

:::note Source and status
This chapter follows class meeting 3 (14 Nov 2026) and the Lecture 3 slides, from response control to the questions on temperature 0 and on who validates. Everything the class covered is here in the class order. Pieces marked `Added for this site` go beyond the class. All Python blocks were run for this site with numpy 2.5.5, pydantic 2.14.4 and jsonschema 4.26.0, and use a scripted stand-in for the model, so they show the mechanics and not the behaviour of a real model. The libraries Instructor, Outlines, Guidance and LMQL were not installed or run. The provider "strict" modes mentioned at the end were not tested against a live provider.
:::

:::tip Before you start
- You should know how a model picks the next token from a probability distribution: see [Generation, training and limits](/docs/bits/conversational-ai/session-2/generation-training-and-limits).
- You should know the prompt techniques from the previous chapter: see [In-context learning and reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts).
- Reading time about 55 minutes, plus 5 minutes to run the four code blocks.
- After this chapter you can pick temperature or top-p for a task, work out a top-p cut by hand from cumulative probabilities, write a JSON schema as a contract, build a validate-and-retry loop with business rules, explain constrained sampling and choose between Instructor and Outlines.
:::

## In 30 seconds

Think of a paper form against a web form. On paper, one person writes "Priya from Chennai", another writes "Arjun, lives in Pune", and a clerk has to read them all. A web form has a number box for age and a drop-down for city, so every answer has the same shape and goes straight into a database. A language model is like the person with the pen: fluent, and different every time. Structured output is the web form. Temperature and top-p decide how adventurous the writing is. A schema is the form. Validation is the clerk who rejects a bad form. Constrained sampling is the drop-down that makes a bad entry impossible.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Temperature | Randomness control: how often less probable tokens are chosen | 0 always picks the top token; 0.8 spreads the choice |
| Top-p (nucleus sampling) | Sample only from the smallest set of tokens whose cumulative probability reaches p | top-p 0.8 keeps the few tokens that together hold 80% |
| Cumulative probability | The running total of probabilities, from the most likely token down | 0.50, then 0.70, then 0.85 |
| JSON schema | A formal description of the shape a JSON document must have | `unit` must be "C" or "F" |
| Enumerator (enum) | A fixed list of allowed values | accept or deny |
| Validation | Checking output against the schema and the business rules before acting | Reject a reply with no `location` |
| Constrained sampling | Allowing only legal tokens at each decoding step | Only positive, neutral or negative can be produced |
| Business rule | A check that depends on the business, which a schema cannot express | Days of extension at most 30 |

## What this part covers

- **Response control:** the two sampling parameters, temperature and top-p, revisited.
- **Structured outputs:** why we need them, and JSON as the usual format.
- **JSON schema:** what it is, and what validation means.
- **Why prompt instructions alone cannot guarantee a format,** and what constrained sampling is.
- **How to validate** the output the model generates, and how to make sure constrained sampling works, using libraries.

## Response control: temperature

- **Why control the response at all.** For every chat model behind a chatbot or conversational system, given a query it generates a response, and we want to control that response.
- **Prompting is one way.** It is done from the user side or in a system prompt: "I want the answer like this."
- **Sampling parameters shape the output too.** The two popular ones are temperature and top-p.
- **Temperature controls randomness:** how often less probable tokens are chosen.
- **The scale runs from low to high.** The low end can be 0 or 0.2, and the high end can be 0.8, for example.
- **For stories,** set a high temperature, so randomness is high.
- **For a focused, deterministic answer** that repeats the same every time, set the randomness very, very low.
- **The model produces a probability for every token in its vocabulary.** If the vocabulary has 50,000 tokens, it produces 50,000 probabilities.
- **There is a mathematical formula behind temperature.** Its details are not needed here. With a low value such as 0.2 the formula shapes the probabilities so the same tokens come out every time. With a high value the output is diverse and creative, and the distribution varies.
- **Higher temperature flattens the distribution,** so less probable tokens are picked more often.

<Infographic src="/img/bits-conv/s2-structured-temperature.png" alt="Two bar charts of next-token probabilities for car, truck, ellipsis, elephant, with a temperature arrow from low to high" caption="Compare the bar lengths on the left (low temperature) with the right (high temperature)." />

At low temperature "car" and "truck" dominate and "elephant" is almost invisible. At high temperature the bars are close in length, so "elephant" has a real chance.

:::note Correction
The size of a vocabulary differs from model to model, so 50,000 is only a round example. Nothing in this chapter depends on it.
:::

:::note Added for this site
The formula behind temperature is the softmax with temperature. For token probabilities $p_i$ and temperature $T$, the new probability is

$$
p_i(T) = \frac{p_i^{1/T}}{\sum_j p_j^{1/T}}
$$

In words: raise every probability to the power $1/T$, then rescale so they add up to 1. A hand example with two tokens, 0.6 and 0.4, at $T = 0.5$: the power is 2, so the values become 0.36 and 0.16, which add to 0.52. Dividing gives 0.692 and 0.308. The leader grew from 0.6 to 0.692. At $T = 1$ nothing changes, and as $T$ rises towards infinity all tokens become equally likely. The ranking never changes, only the gaps.
:::

## Response control: top-p

- **Top-p is the second sampling parameter,** also called nucleus sampling.
- **The guideline: do not use temperature and top-p together.** Use either temperature or top-p.
- **When you become an expert** and want both, keep one constant and vary the other, watch the result, then hold that one constant and vary the first.
- **Temperature reshapes the whole distribution. Top-p cuts off the unlikely tail.** That unlikely tail is the important idea.
- **Top-p runs from low to high.** A higher top-p means a larger candidate pool. In the picture, the lighter and darker bars differ: the dark bars are the tokens that can be selected.
- **When top-p is high,** many next tokens are probable candidates. **When top-p is low,** only the top few are, and the rest are not. So a higher top-p increases the number of tokens that can be selected, and one of those is picked.

<Infographic src="/img/bits-conv/s2-structured-top-p.png" alt="Two bar charts of next-token probabilities with a top_p arrow from low to high; darker bars are the tokens that can be selected" caption="Count the dark bars: few on the left (low top-p), many on the right (high top-p)." />

### Worked example: the sky is ...

The task is to generate the next word after "The sky is". Write each token with its probability and a running total, the cumulative probability.

| Token | Probability | Cumulative |
| --- | --- | --- |
| blue | 0.50 | 0.50 |
| clear | 0.20 | 0.70 |
| cloudy | 0.15 | 0.85 |
| dark | 0.08 | 0.93 |
| and so on | smaller | rises towards 1 |

- **Without top-p, which means top-p equal to 1,** all tokens are available for selection. Even a word with a low probability can occasionally appear. It is not like greedy decoding, which always selects the highest probability. "The sky is dark" (0.08) is possible.
- **With top-p below 1, the nucleus comes into the picture.** It samples only from the smallest set of tokens whose cumulative probability is greater than or equal to p.

$$
S_p = \text{the smallest set of tokens with } \sum_{i \in S_p} p_i \ge p
$$

In words: add tokens from the most likely downwards until the running total reaches p, then stop and draw only from those.

- **Top-p equal to 0.7:** blue and clear, because 0.50 plus 0.20 is 0.70. The model picks either blue or clear.
- **Top-p equal to 0.8:** blue, clear and cloudy, because 0.70 is not enough and 0.85 is. Any one of these three can be picked.
- **Top-p equal to 0.9:** four tokens, because 0.85 is still below 0.9, and adding "dark" gives 0.93.
- **A high cumulative threshold means a large pool of tokens.** A lower one removes the other tokens.
- **A second small case.** Take three tokens with probabilities 0.5, 0.4 and a small rest. The running totals are 0.5 and 0.9. With p equal to 0.8, the first total is too small and the second is enough, so only two tokens are selected.
- **A very low top-p, such as 0.1,** can leave only the single top token, because its probability alone is already at least p. The model then has no liberty to choose.

### Code you can run: the cumulative cut

First we reproduce the sky table and the cuts at several top-p values, then draw 10,000 samples to see what the cut does to the choices. A fixed seed makes the draws repeatable.

```python
import numpy as np

tokens = ["blue", "clear", "cloudy", "dark", "other"]
probs = np.array([0.50, 0.20, 0.15, 0.08, 0.07])
cumulative = np.cumsum(probs)
for t, p, c in zip(tokens, probs, cumulative):
    print(f"{t:<7} p={p:.2f} cumulative={c:.2f}")


def nucleus(p, top_p):
    order = np.argsort(-p)
    cum = np.cumsum(p[order])
    size = int(np.searchsorted(cum, top_p - 1e-9) + 1)
    kept = order[:size]
    return kept, p[kept] / p[kept].sum()


print()
for top_p in (0.1, 0.7, 0.8, 0.9, 1.0):
    kept, renorm = nucleus(probs, top_p)
    names = [tokens[i] for i in kept]
    print(f"top_p={top_p}: keeps {len(kept)} {names} -> {np.round(renorm, 3).tolist()}")

rng = np.random.default_rng(0)
for top_p in (1.0, 0.7):
    kept, renorm = nucleus(probs, top_p)
    draws = rng.choice(kept, size=10000, p=renorm)
    counts = {tokens[i]: int((draws == i).sum()) for i in kept}
    print(f"10000 draws at top_p={top_p}:", counts)
```

**Reading the output.**

- The cumulative column reads 0.50, 0.70, 0.85, 0.93 and 1.00, as in the table by hand. The token "other" stands for all the remaining tokens together, 0.07.
- Top-p 0.1 keeps only `blue`. Top-p 0.7 keeps 2, 0.8 keeps 3 and 0.9 keeps 4. Top-p 1.0 keeps all 5.
- At top-p 0.8 the survivors are renormalised to 0.588, 0.235 and 0.176, so that they add to 1. The tail's probability is shared among the rest.
- With top-p 1.0 the 10,000 draws include `dark` 787 times and `other` 680 times. With top-p 0.7 they include neither: only `blue` (7105) and `clear` (2895).
- A wrong result would keep a token whose running total had already passed p.

**Line by line.**

- `np.searchsorted(cum, top_p - 1e-9)` finds the first position where the running total reaches p. The tiny subtraction stops a floating-point value such as 0.7000000000000001 from missing the cut at exactly 0.70.
- `p[kept] / p[kept].sum()` is the renormalising step. Sampling needs probabilities that add to 1.
- `rng.choice(kept, size=10000, p=renorm)` draws only from the survivors, which is why the cut tokens never appear.

### Questions at this point

**A reader would ask: temperature and top-p both control randomness, so why not set both?**

- Temperature does not limit which tokens are available. It does not say "choose only among these four tokens". It adds no constraint on the pool.
- Top-p gives a control with a constraint: select only within these two or three tokens.
- Both are randomness, and that can be confusing the first time. The practice is to tune one at a time, or the settings overlap and the result is hard to predict.
- Temperature reshapes the probability of every generated token. Top-p cuts off the unlikely tokens, and that cutting job is not something temperature does.
- For structured output, the usual approach is a low temperature, or a low top-p on its own, but not both. Change in small steps and compare the outputs on the same prompt.
- To see this, the GPT-2 transformer visualisation shared earlier has temperature and top-p controls. Set them and watch: temperature does not cut unlikely tokens, whereas top-p does.

### Code you can run: temperature and top-p on one distribution

Next we apply both settings to a six-token distribution, one after the other. This shows what each does and how they interact, which is why the advice is to tune one at a time.

```python
import numpy as np

tokens = ["mat", "sofa", "floor", "roof", "moon", "elephant"]
probs = np.array([0.45, 0.25, 0.15, 0.08, 0.05, 0.02])


def with_temperature(p, t):
    scaled = np.exp(np.log(p) / t)
    return scaled / scaled.sum()


def nucleus(p, top_p):
    order = np.argsort(-p)
    cum = np.cumsum(p[order])
    size = int(np.searchsorted(cum, top_p - 1e-9) + 1)
    kept = order[:size]
    return {tokens[i]: p[i] / p[kept].sum() for i in kept}


print("token  " + "".join(f"{t:>9}" for t in tokens))
for t in (0.2, 0.8, 1.0, 1.5):
    print(f"T={t:<4} " + "".join(f"{x:9.3f}" for x in with_temperature(probs, t)))

print()
for top_p in (0.5, 0.8, 0.95, 1.0):
    kept = nucleus(probs, top_p)
    print(f"top_p={top_p:<4} keeps {len(kept)}:", {k: round(float(v), 3) for k, v in kept.items()})

flat = with_temperature(probs, 1.5)
both = nucleus(flat, 0.8)
print()
print("T=1.5 then top_p=0.8 keeps", len(both), {k: round(float(v), 3) for k, v in both.items()})
print("top_p=0.8 alone keeps", len(nucleus(probs, 0.8)))
print("elephant at T=1.5:", round(float(flat[-1]), 3), "versus 0.02 originally")

two = np.array([0.6, 0.4])
print()
print("two tokens 0.6 and 0.4 at T=0.5:", np.round(with_temperature(two, 0.5), 3).tolist())
```

**Reading the output.**

- At $T = 0.2$ the token `mat` holds 0.946, so the choice is nearly deterministic. At $T = 1.0$ the row is the input, 0.450 for `mat`. At $T = 1.5$, `mat` falls to 0.353 and `elephant` rises from 0.020 to 0.044, more than double.
- At top-p 0.8, three tokens survive (`mat`, `sofa`, `floor`), and `mat` becomes 0.529, which is 0.45 divided by 0.85. At top-p 1.0 all six survive.
- The surprise: at $T = 1.5$ the flatter distribution needs four tokens to reach 0.8, so `roof` joins. Top-p 0.8 alone needed three. The same top-p keeps a different pool after a temperature change, which is exactly why mixing the two makes results hard to predict.
- The last line prints 0.692 and 0.308, the hand example above.
- A wrong value would be rows that do not add to 1, or a pool that is smaller after flattening.

**Line by line.**

- `np.log(p) / t` divides the log probability by temperature. A divisor below 1 stretches the gaps, and above 1 shrinks them. Exponentiating and rescaling is the formula given above.
- The top-p function is the same as in the sky block. It is repeated so that each block runs on its own.

### Choosing temperature and top-p

- **A simple thumb rule, not a mathematical rule.**
  - **Brainstorming:** temperature high, top-p high. High randomness over a large pool of tokens, so you get diverse, unexpected ideas.
  - **Email generation:** temperature low. A meaningful, deterministic email does not want high randomness.
  - **Translation:** temperature low as well.
  - **Creative writing:** temperature high, because imagination and creativity need a chance of looking at many possible tokens.
- **This is a guideline and not a rule.** It is one way of controlling the responses.

| Use case | Temperature | Top-p | Effect |
| --- | --- | --- | --- |
| Brainstorming | High | High | High randomness over a large token pool, so diverse, unexpected ideas |
| Email generation | Low | High | Picks highly probable tokens, so predictable, focused, conservative text |
| Creative writing | High | Low | Randomness within a small pool, so creative yet coherent |
| Translation | Low | High | Probable tokens from a wide pool, so coherent with varied vocabulary |

The table is from Alammar and Grootendorst (2024), as given in the course material.

:::note Correction
The advice above is to tune temperature or top-p, not both. The table sets both, so read it as a qualitative guide to the direction of each setting, not as a recipe to apply together. In practice, change one, test, and only then touch the other.
:::

## Why structured outputs: the form analogy

- **The next question is why we want a JSON schema.** A JSON schema is a formal contract for every system built on language models.
- **Think of a plain sheet of paper** and the request "write your details". Everyone writes in their own style: "I am Priya from Chennai." "Name is Arjun, lives in Pune." "Hi, call me Meena." A program cannot read these reliably.
- **LLMs are very good at natural language,** and every time you ask the same question they try to answer in different words and phrases. The meaning is the same and the wording is different. That is the nature of the model.
- **When we want to take the data to the next process,** we share a form instead, such as a Google Form. A form optimises the task and keeps it simple.
- **A form uses more than text boxes.** Sometimes it uses a drop-down. Not "Bangalore" in one entry and "Bengaluru" in another: a drop-down fixes the spelling. The age field takes only numerals, never characters.
- **The result is the same shape every time,** ready for a database or any application. This is why we prefer a form to free text.
- **The same requirement applies to LLMs.** When we integrate LLMs into real software (APIs, databases, automation pipelines), we need a machine-parsable output, not natural language. LLMs are very good at natural-language prose, and this is the fundamental challenge that structured output solves.
- **Free-form output has these problems:**
  - the format varies between calls;
  - values are hard to extract reliably;
  - there is no type safety, so one person types the age 22 in digits and another writes it in words;
  - it breaks downstream APIs;
  - it needs fragile regular-expression parsing.
- **An example: the temperature in Paris.** We want one specific structure: location Paris, temperature 22, unit C (centigrade) and condition partly cloudy.
- **Structured JSON output has these strengths:**
  - the same schema every time;
  - type safety: a number stays a number, not the string "22";
  - required fields are easy to check;
  - it plugs into databases, APIs and user interfaces;
  - no parsing ambiguity, because it is machine-parsable.

```json
{ "location": "Paris", "temperature": 22, "unit": "C", "condition": "partly_cloudy" }
```

- **JSON is the most used structured format.** Whenever an AI response has to be read and processed by another computer program, not by a human, we need a structured representation. We do not want free-form, highly non-deterministic output.

## JSON schema: a contract with the app

- **JSON** stands for JavaScript Object Notation. **JSON schema** is a vocabulary that lets you annotate and validate JSON documents.
- **For LLMs it acts as a formal specification** that the model must follow when generating the output.

```json
{
  "type": "object",
  "properties": {
    "location":    {"type": "string"},
    "temperature": {"type": "number"},
    "unit":        {"enum": ["C", "F"]},
    "condition":   {"type": "string"}
  },
  "required": ["location", "temperature", "unit"]
}
```

- **Reading the schema.**
  - The type is object, with properties.
  - `location` must be a string and `temperature` a number.
  - `unit` is an enumerator ("enum"), a fixed list of choices: here centigrade or Fahrenheit. Another example is a decision that must be accept or deny. When there is not one single answer, you can give an enumerated list.
  - `condition` is a string.
  - `location`, `temperature` and `unit` are required. `condition` is not required here.
- **What the schema enforces.**
  - **Types:** temperature must be a number.
  - **Enums:** unit must be centigrade or Fahrenheit.
  - **Required fields:** missing keys are rejected.
  - **Native support:** the OpenAI, Anthropic and Google APIs accept JSON schema.
  - **Reliability:** far less custom parsing code, and highly reliable output.
- **JSON schema comes back later in the course.** It is used in function calling, when the model connects to the real world: tools, databases, fetching data. A strict contract says that the details must be fetched through a JSON schema.

## Structured outputs: contracts between components

- **The example is a credit card support case.**

```json
{
  "action": "extend_due_date",
  "card_last4": "4417",
  "days": 7,
  "needs_confirmation": true,
  "confidence": 0.92
}
```

- **Reading the payload.**
  - `action` is a fixed value from a known list: extend the due date.
  - The card is identified by its last four digits.
  - The extension is for seven days.
  - `needs_confirmation` is true.
  - `confidence` is 0.92, the model's own confidence.
- **Two things are to be noted.** The model's own confidence cannot be trusted to proceed, and a confirmation is taken from the user as well. A model's confidence is not well calibrated, so a decision should not rest on it alone. A compulsory acceptance from the user is needed.
- **The rules for such contracts:**
  - ask the model for JSON that matches a schema;
  - validate the schema and the business rules before acting;
  - never let free text trigger an action directly;
  - version prompts and schemas like code.

<Infographic src="/img/bits-conv/s2-structured-contract-pipeline.png" alt="A prompt plus schema goes to the LLM, then a validate step for schema and rules, then act; on failure retry once with the error message, then escalate" caption="Read left to right: prompt and schema, model, validation, action. A failure goes back once with the error message, then escalates." />

```mermaid
flowchart LR
  P["Prompt<br/>+ JSON schema"] --> L["LLM"]
  L --> V{"Validate<br/>schema and<br/>business rules"}
  V -->|"both pass"| A["Act"]
  V -->|"fail"| R["Retry once<br/>with the error message"]
  R -->|"still fails"| E["Escalate"]
  R -->|"passes"| A
```

- **The flow.** The prompt and the schema go together to the LLM. The validation step checks the schema and the business rules, and only if both pass does the flow move on. If validation fails, retry once with the error message, otherwise escalate.

**A reader would ask: what are the schema and the business rules here, and what is a real example?**

- The schema check is automatic once the JSON schema exists. Business rules are extra checks on top, and they depend on the business.
- **Analogy: a cheque at a bank.** The banker checks that the signature is there, that the signature is genuine and that the account has the money. Those are business rules, and they differ from business to business.
- The validation covers the schema and also the business rules, and only then can the action be taken.
- **Another example:** a rule such as "age at least 21" is a business rule. A schema can say "number" but not "at least 21". The number 21 is whatever the business sets.
- If validation fails, retry once with the error message, and if it fails again, escalate. A hands-on later in the course shows this in code.

### Code you can run: schema, business rules and retry

First we check replies against the weather schema with the `jsonschema` library and feed each error into the next prompt, as the flow shows. Then we check the credit card payload with a `pydantic` model, and add a business rule that a schema cannot express. The model is a scripted stand-in.

```python
import json
from jsonschema import Draft202012Validator
from pydantic import BaseModel, Field, ValidationError
from typing import Literal

SCHEMA = {
    "type": "object",
    "properties": {
        "location": {"type": "string"},
        "temperature": {"type": "number"},
        "unit": {"enum": ["C", "F"]},
        "condition": {"type": "string"},
    },
    "required": ["location", "temperature", "unit"],
}
validator = Draft202012Validator(SCHEMA)


class Extension(BaseModel):
    action: Literal["extend_due_date"]
    card_last4: str = Field(pattern=r"^\d{4}$")
    days: int
    needs_confirmation: bool
    confidence: float


def business_rules(card):
    if not 1 <= card.days <= 30:
        return f"days must be between 1 and 30, got {card.days}"
    if not card.needs_confirmation:
        return "needs_confirmation must be true before acting"
    return None


replies = iter([
    "It is about 22 degrees in Paris.",
    '{"location": "Paris", "temperature": "twenty-two", "unit": "C"}',
    '{"location": "Paris", "temperature": 22, "unit": "C", "condition": "partly_cloudy"}',
])
prompt = "Weather in Paris as JSON."
for attempt in (1, 2, 3):
    reply = next(replies)
    try:
        data = json.loads(reply)
    except json.JSONDecodeError as err:
        error = f"not valid JSON: {err.msg}"
    else:
        problems = [e.message for e in validator.iter_errors(data)]
        error = "; ".join(problems) if problems else None
    print(f"attempt {attempt}: {reply}")
    if error is None:
        print("accepted:", data)
        break
    print("rejected:", error)
    prompt += f"\nYour last reply failed: {error}"

print()
for raw in (
    '{"action": "extend_due_date", "card_last4": "4417", "days": 7, "needs_confirmation": true, "confidence": 0.92}',
    '{"action": "extend_due_date", "card_last4": "4417", "days": 90, "needs_confirmation": true, "confidence": 0.92}',
    '{"action": "close_account", "card_last4": "44", "days": 7, "needs_confirmation": true, "confidence": 0.92}',
):
    try:
        card = Extension.model_validate_json(raw)
    except ValidationError as err:
        print("schema fail:", [e["loc"][0] for e in err.errors()])
        continue
    print("schema ok, business rule:", business_rules(card) or "pass")
```

**Reading the output.**

- Attempt 1 is plain prose and is rejected as "not valid JSON". This is the free-text failure from the form analogy.
- Attempt 2 is valid JSON with the wrong type: "twenty-two" is not a number. The error names the bad value, and it goes into the next prompt.
- Attempt 3 passes, and the number 22 is stored as a number.
- The first card payload passes the schema and the business rule. The second passes the schema, because 90 is an integer, but fails the business rule: days must be between 1 and 30. The third fails the schema in two places, `action` and `card_last4`.
- This is the whole point of two checks: the schema cannot say "at most 30", and the business rule cannot say "this must be a four-digit string".

**Line by line.**

- `Literal["extend_due_date"]` is the enumerator: only that value is allowed for `action`.
- `Field(pattern=r"^\d{4}$")` requires exactly four digits, the last four of the card.
- `validator.iter_errors(data)` lists every schema error, not only the first, so the retry message can name them all.
- `business_rules` returns a message or `None`, which keeps the rule separate from the schema.
- `replies` replays three scripted answers. It shows the loop, not how often a real model fails.

## Three layers: verify with prompting, validate, constrain

- **After the flow, the checking splits into three things:** output verification, output validation and constrained sampling.
- **Output verification.** A production application must verify and control what the LLM produces. If it does not, a single malformed answer can break whatever sits downstream, and the application breaks. This is a practical point.
- **A simple fix is to show examples of the desired output:** go for few-shot prompting.
- **The limitation:** prompts guide the model but cannot forbid invalid output. The model may still ignore the instructions.
- **So verification alone is not sufficient.** We add validation. If validation is also not sufficient, we go for constrained generation. Sometimes we use both.

<Infographic src="/img/bits-conv/s2-structured-three-layers.png" alt="Three boxes: 1 Guide with instructions and few-shot examples, 2 Validate with check the output and retry, 3 Constrain with only valid tokens while decoding" caption="Left to right the layers get stronger: a request, a check after the fact, a rule applied while the answer is produced." />

- **Layer 1: guide.** First we guide the model with instructions and a few-shot set of examples: "this is what my output should be, and this, and this". We cannot expect the model to obey every time and always follow the examples. LLMs are good at hallucinating too. So there must be checkpoints. How to control the LLM output is again a challenge.
- **Layer 2: validate.** After the model responds, we check the output, for example against a JSON schema. If it fails, we send it back to the LLM, which is a retry on failure. Each retry is one more LLM call, so tokens are consumed. It catches the mistake, but we pay for the failed attempts too.
- **Layer 3: constrain.** Allow only valid tokens while decoding. Decoding is where the probability distribution of the tokens is used, and during it we allow only tokens that keep the output valid. If the schema says the next field must be a number, a letter is blocked. The model cannot produce an invalid format, because those tokens are never available.
- **Two more examples follow:** one for validate and one for constrain.

:::note Added for this site
The three layers are not a pipeline that every request goes through in order. They show when each one acts: before the answer, after the answer and during the answer. The diagram is easy to misread as a flow, which is why this is worth saying.
:::

## Output validation

- **Picture a conversational bot built with an LLM.** It has been given a prompt, which could be few-shot or one-shot or anything else, and it has produced an answer. Two more steps are possible after the output: validate and constrain. Validate comes first.
- **Some process checks the answer.** It could be another LLM, an algorithm or plain rules. If the answer is correct, it goes out as the output.
- **If the answer does not match the schema,** the check ("check whether the following text adheres to the JSON format") fails, and the LLM is called again. That consumes tokens.
- **You can use an LLM, or you can give rules, an algorithm, to check** that the output follows the required format and rules. The output is fed back as a new prompt and checked against predefined guardrails. A failure triggers a retry.

<Infographic src="/img/bits-conv/s2-structured-validation-loop.png" alt="A prompt goes to an LLM; the answer goes to a check 'does the text adhere to the JSON format'; if not, it loops back through the LLM; if yes it is the output" caption="The answer returns to the model until the check passes; in practice the loop has a retry limit." />

```mermaid
flowchart TD
  P["Prompt"] --> M["LLM call"]
  M --> A["Answer"]
  A --> K{"Check:<br/>does it follow<br/>the format and rules?"}
  K -->|"yes"| O["Accept as output"]
  K -->|"no"| B["Build a new prompt<br/>with the failure"]
  B --> M
```

- **Tools for this:** Guardrails, Guidance and LMQL (the Language Model Query Language). These are open, third-party tools that check the schema of the output an LLM generates. They help to define the rules and run the check and retry loop, and then the output is produced.
- **A point to stress: the checker can be an LLM or ordinary rules.** Rules are much faster to check and cheaper. If you use an LLM, you redo the task again and again.
- **Validation catches the mistake after it happens,** and the model gets another chance. It is a safety net but not a guarantee.
- **Where it happens:** validation runs once the LLM has generated its output. With a hosted proprietary model, this is the layer you can reach.
- **Output verification (instructions and few-shot examples) is not sufficient on its own.** Use validation or constrained sampling, or sometimes both.

## Constrained sampling

- **The example:** the instruction prompt "classify the sentence into positive, neutral or negative: What a great movie." The expected answer is "positive".
- **The model does not always say "positive".** It might say "amazing" instead. Not every model obeys whatever it is told, and sometimes the answer is out of the box, like "amazing", which is not in the list.
- **Some models read the instruction very specifically** and answer "positive". Others overlook it and write "What a great movie", or "amazing". Even an LLM has this problem. In the picture, "amazing" has the highest probability.

<Infographic src="/img/bits-conv/s2-structured-constrained-sampling.png" alt="A prompt asking to classify what a great movie as positive, neutral or negative, and a bar chart of token probabilities where only positive, neutral and negative are highlighted as legal" caption="The dark bars on the right are the only tokens that can be sampled. Words such as amazing or awful are blocked." />

- **Constrained sampling applies a grammar or a rule set at each step,** and only legal tokens can be chosen.
- **Analogy: a drop-down box in a form.** A form has a drop-down with only three options: positive, neutral or negative. Constrained sampling is like that. The dark bars are the legal options, and we sample only from the legal options.
- **Even with a clear instruction the model may reply with something else,** such as "amazing", or a whole sentence. It looks at the probabilities and might give that answer.
- **We want every answer in the dark part:** positive, neutral or negative, never "horrible", "awful" or "amazing".
- **A grammar or a rule is applied at each step of decoding, so illegal tokens are removed.** "Illegal" means tokens that are not wanted for this task. Even though "amazing" has a high probability, it is blocked.
- **Another example.** Suppose the answer "the movie is okay" is more probable than "neutral". It is blocked as well.
- **It resembles top-p, but the cut is based on rules, not on probability.** Top-p removes the unlikely tokens. "Amazing" is not unlikely, it is a likely token. Constrained sampling removes invalid tokens even when they are very likely.
- **Sampling within the allowed set is still affected by temperature and top-p.** This ties back to temperature, and the code below shows it.

### Guide, validate and constrain compared

- **Guide** is prompting, and it happens before the LLM generates. The prompt says "reply with positive, negative or neutral". The model may still say "amazing". A prompt is a request, not a strict rule given to the model, so there is no guarantee.
- **Validate** happens after generation. Is the reply one of the three labels? "Amazing" fails, so go and retry. It is a safety net that costs an extra call.
- **Constrain** happens during decoding. Only positive, neutral or negative can be chosen. "Amazing" is blocked, and the answer is "positive". Invalid labels cannot appear.
- **Constraint guarantees the format only. Correctness still needs evaluation.**

| Layer | When it acts | What it gives | Cost |
| --- | --- | --- | --- |
| Guide | Before generation, in the prompt | A request, no guarantee | None extra |
| Validate | After generation | Catches mistakes, retry chance | An extra call per retry |
| Constrain | During decoding | Format guaranteed | Needs access to the token probabilities |

:::note Correction
Constraint is sometimes described as acting "before generation". More exactly, it acts at each decoding step, while the answer is being produced, by removing illegal tokens from the choices at that step. The prompt is what comes before generation.
:::

### Code you can run: constrained decoding on three labels

We repeat the classification example with a made-up next-token distribution, in which only three tokens are legal labels. We compare free sampling with constrained sampling, and then change the temperature inside the legal set.

```python
import numpy as np

vocab = ["amazing", "positive", "great", "neutral", "horrible", "negative", "awful", "movie"]
probs = np.array([0.30, 0.26, 0.14, 0.10, 0.08, 0.06, 0.04, 0.02])
legal = np.array([t in ("positive", "neutral", "negative") for t in vocab])


def with_temperature(p, t):
    scaled = np.exp(np.log(p) / t)
    return scaled / scaled.sum()


def constrain(p, mask):
    q = np.where(mask, p, 0.0)
    return q / q.sum()


print("free greedy pick:", vocab[int(np.argmax(probs))])
print("mass on legal tokens:", round(float(probs[legal].sum()), 2))
q = constrain(probs, legal)
print("constrained greedy pick:", vocab[int(np.argmax(q))])
for name, p in zip(vocab, q):
    if p > 0:
        print(f"  {name:<9}{p:.3f}")

rng = np.random.default_rng(1)
n = 10000
free = rng.choice(len(vocab), size=n, p=probs)
bad = int((~legal[free]).sum())
print("free sampling, illegal replies:", bad, "of", n)
for t in (0.3, 1.0, 3.0):
    shaped = constrain(with_temperature(probs, t), legal)
    draws = rng.choice(len(vocab), size=n, p=shaped)
    print(f"T={t}: illegal {int((~legal[draws]).sum())},",
          {vocab[i]: round(float(shaped[i]), 3) for i in range(len(vocab)) if legal[i]})
```

**Reading the output.**

- Free greedy decoding picks `amazing` (0.30), which is not a legal label. This is the failure described above.
- The three legal tokens hold only 0.42 of the probability. Dividing each by 0.42 gives `positive` 0.619, `neutral` 0.238 and `negative` 0.143, and the constrained greedy pick is `positive`.
- With free sampling, 5825 of 10,000 replies are illegal. That is about 58 per cent, the 1 minus 0.42 that sits on illegal tokens. With the constraint, the count is 0 at every temperature.
- Temperature still works inside the legal set: at $T = 0.3$ `positive` has 0.953, and at $T = 3.0$ the three labels are 0.427, 0.311 and 0.262.
- A limit worth knowing: constraint guarantees the format, not the truth. A wrong but legal label, such as "neutral" for a clearly happy sentence, still gets through.

**Line by line.**

- `np.where(mask, p, 0.0)` sets every illegal token to zero probability, and the division rescales the rest. This is the whole trick in miniature.
- Real tools do this over a full vocabulary at every step, with a grammar to decide which tokens are legal. This demo uses single-token labels to keep the idea visible; real labels may span several tokens.
- Applying temperature first and then the mask means the mask has the last word: no temperature can make an illegal token appear.

## Constrained generation libraries

- **A set of tools exists for validating and constraining LLM output,** and some combine both. The question is which one is used for what.
- **Instructor.** You define what the output should look like with a Pydantic class in Python: a set of fields and their types. Once the model replies, the output is checked by Pydantic. If it is wrong, the library automatically retries. This is mainly the **validate** layer.
- **Instructor suits API models** such as those of OpenAI and Anthropic, because you cannot get inside the model: you get only its output. You do not have the luxury of looking at what happens in the model, so only the validation strategy is possible. You cannot work with the constraint strategy there.
- **Outlines.** It works before generation, in the sense that it removes the disallowed tokens during decoding itself. This is the **constrain** layer. You can employ it on open-source models such as Llama and Mistral, because it needs direct access to the model's token probabilities.
- **So Outlines suits only local models.** You cannot deploy constrained sampling on OpenAI, Anthropic or any other proprietary model, because you cannot get inside a proprietary model.
- **Guidance.** A template that interleaves generation, constraints and code. For example, you are given a template: name is a string, age is a number only, as in JSON. It gives fine-grained control of the prompt and the output structure.
- **LMQL.** A query language with declarative constraints. It is a research tool.

```mermaid
flowchart TD
  Q{"Can you reach the<br/>model's token probabilities?"}
  Q -->|"no, API model such as OpenAI or Anthropic"| I["Validate after generation<br/>Instructor: Pydantic class and automatic retry"]
  Q -->|"yes, local model such as Llama or Mistral"| O["Constrain during decoding<br/>Outlines: remove disallowed tokens"]
  Q -->|"want template control"| G["Guidance<br/>template with generation and code"]
  Q -->|"research, complex constraints"| M["LMQL<br/>declarative query language"]
```

The choice of library follows from what you can reach inside the model.

| Library | Approach | Best use case | Status |
| --- | --- | --- | --- |
| Instructor | Pydantic models with automatic validation and retries | Typed outputs from API models (OpenAI, Anthropic) | Production-ready |
| Outlines | Regex, grammar or JSON-schema-guided token sampling | Local open models (Llama, Mistral) | Active |
| Guidance | Templates interleaving generation, constraints and code | Fine-grained control of prompt and output structure | Active |
| LMQL | Query language with declarative constraints | Research and complex constraints | Research tool |

The status column is the course material's own label and was not re-checked.

- **An analogy for all four.**
  - **Instructor** is marking an exam paper and asking the student to rewrite it if there is a mistake.
  - **Outlines** is giving a form with a drop-down list: choose only from this.
  - **Guidance** is a half-filled form. Some parts are already written and the model fills only certain blanks.
  - **LMQL** is a query language: it writes the rules of the form in a separate language.
- **The two most often used:** Instructor as the validation tool and Outlines as the constrained sampling library. A later hands-on shows how a Pydantic class is applied and how Outlines produces constrained sampling.

:::note Correction
The claim that Instructor is available only with OpenAI and Anthropic is too narrow. It is a validate-and-retry layer that wraps a model client, so the idea works wherever you can get the model's text back. What it cannot do, with any API model, is constrain decoding, because the token probabilities are not exposed. The Pydantic class in this layer does validation, not constrained sampling.
:::

:::note Added for this site
Several providers now offer a "strict" structured-output mode that takes a JSON schema and guarantees that the reply matches it. That is constrained decoding performed by the provider, on its own servers, where the token probabilities are reachable. The point stays the same: with a closed API you cannot touch the token probabilities yourself. So you have two choices. Validate the reply after generation, for example with Instructor, or use the provider's own strict mode, which constrains for you. Even in strict mode, the format is guaranteed and the content is not, so business rules still need checking. This was not tested against a live provider, and the exact options differ by provider, so read the current documentation of the one you use.
:::

## Recap of response control

- **You can control the response through prompting.**
- **You can control it by choosing the temperature and top-p.**
- **You can verify the output,** by a validation check or by constrained sampling, and so still control it.
- **You deploy constrained sampling through Python packages.**

**A reader would ask: if I set the temperature to 0, do I still need these layers?**

- Yes. Try it on a small open-source model that you deploy yourself.
- Temperature 0 insists that the model be very deterministic, but do not expect it to behave as you like. It never happens that way. That is why there is so much fine-tuning, alignment and more.
- Think of accuracy. If a model is 80 or 90 per cent accurate, what happens in the remaining 20 or 10 per cent? How the model behaves in that failure, we do not know. So we want control of the output.

**A reader would ask: where do the business rules live, and is that Instructor or Outlines?**

- Instructor validates after the model generates the answer. It can check the business rules and retry.
- Outlines works on tokens, before and during generation.
- With proprietary models such as GPT or Claude (Sonnet), you do not have the liberty or luxury to look at the model parameters. You cannot do anything before generating, so you go for validation, the Instructor style.
- If you want deterministic output, keep the temperature low.

:::warning Not run against a real model
The temperature 0 answer above is the general position. Nothing here was measured on a live model. A temperature of 0 reduces the variation between calls, but it does not make the output valid, and some providers still show small differences between runs.
:::

## Common mistakes

1. **Setting both temperature and top-p to extreme values.** It feels like double the control. The two overlap, and the result is hard to predict. Change one, test, then touch the other.
2. **Believing a prompt such as "reply with JSON only" is a guarantee.** It feels firm because the instruction is clear. A prompt is a request, so validate the reply or constrain the decoding.
3. **Trusting the model's confidence field.** A figure such as 0.92 looks precise, but a model's confidence is not well calibrated. Take a confirmation from the user before an irreversible action.
4. **Checking only the schema.** A reply with `days: 90` is valid JSON of the right type. Add the business rules in a separate check.
5. **Expecting temperature 0 to make outputs valid.** It makes them more repeatable, not more correct. The layers are still needed.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> What does temperature change, and what does top-p change?</summary>

Temperature reshapes the probabilities of all tokens: low values sharpen the distribution so the top token dominates, and high values flatten it so unlikely tokens are chosen more often. Top-p cuts the pool: it keeps only the smallest set of top tokens whose running total reaches p, and drops the unlikely tail.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Tokens have probabilities 0.50, 0.20, 0.15 and 0.08, with 0.07 spread over the rest. Which tokens does top-p 0.8 keep?</summary>

The running totals are 0.50, 0.70 and 0.85. The total first reaches 0.8 at the third token, so the first three tokens are kept. The code block printed the same: 3 tokens at top-p 0.8, renormalised to 0.588, 0.235 and 0.176.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Why is "age: twenty-two" a problem for a program, and what fixes it?</summary>

The program expects a number, and a string of words breaks the downstream code or forces fragile parsing. A JSON schema with `"type": "number"` for age states the contract, and validation rejects the reply, so a retry can ask for a number.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A reply passes the schema but has `days: 90` where the business allows at most 30. Which check catches it?</summary>

The business-rule check, not the schema. A schema can say that days is an integer, and cannot easily say "at most 30" in a way that depends on the business. The block printed the rule failing with "days must be between 1 and 30, got 90" while the schema check passed.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why is constrained sampling not the same as top-p?</summary>

Both remove tokens, but on different grounds. Top-p removes tokens by probability, the unlikely tail. Constrained sampling removes tokens by a rule, the illegal ones, even when they are very likely: "amazing" had the highest probability (0.30) and was still blocked.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> You call a closed hosted model and need guaranteed valid JSON. What are your options, and what does each not guarantee?</summary>

You cannot constrain decoding yourself because the token probabilities are not exposed, so Outlines is not an option. You can validate and retry, for example with Instructor, which catches a bad reply after it happens at the price of an extra call. Or you can use the provider's own strict structured-output mode, where the provider constrains decoding for you. Either way the format is covered and correctness is not, so you still check business rules and keep a retry limit and an escalation path.

</details>

## Go deeper

- Alammar and Grootendorst (2024), the chapter on output verification and constrained sampling, and Tunstall et al., the chapter on decoding controls. These are the references named in the course material and were not re-opened for this site.
- Willard and Louf (2023) on constrained generation, and Beurer-Kellner et al. (2023) on LMQL. They were not re-opened either.
- The previous chapter: [In-context learning and reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts).

## Check yourself

- I can say what temperature and top-p each change, and why to tune only one at a time.
- I can work out a top-p cut by hand from a column of cumulative probabilities.
- I can explain why free-form text breaks a program, using the paper form and the web form.
- I can write a JSON schema with types, an enum and required fields.
- I can name the three layers (guide, validate, constrain) and say when each acts.
- I can explain why Instructor suits closed API models and Outlines suits local models.
- I can say what a schema cannot check, and where the business rules go.

## Where to go next

Next is [Conversational design patterns](/docs/bits/conversational-ai/session-3/conversational-design-patterns): message roles, single-turn and multi-turn conversations, and the patterns for clarification, confirmation, fallback and uncertainty. To go back, see [In-context learning and reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts).
