---
id: bits-conv-web1-cheatsheet
title: "Webinar 1 cheatsheet: automatic prompt optimisation with DSPy and GEPA"
sidebar_label: "Webinar 1 · Cheatsheet"
sidebar_position: 99
slug: /bits/conversational-ai/webinar/web1/cheatsheet
description: "One-page revision sheet for Webinar 1: why hand-tuned prompts stop scaling, APO, OPRO, DSPy, GEPA, TextGrad, the lab's data and baseline, the feedback metric, the GEPA budget, the lab's flat result and why, with quick questions and answers."
tags: [bits, cheatsheet, conversational-ai, webinar]
---

**In one line.** Give a program labelled examples, a score and a loop; let a second model read written feedback on the mistakes and rewrite the instruction; keep a rewrite only when it scores better, and test the winner on data it never saw.

:::note Source and status
- This sheet summarises Webinar 1 of Conversational AI (25 November 2026), its deck and its lab notebook, through the four chapters of this webinar.
- The numbers marked "stand-in" come from small keyword models written for these pages, run with real DSPy 3.5.0. They are not accuracy figures of a real model.
- The numbers marked "lab" are read from the notebook's saved output.
- The webinar had no quiz. The questions at the end are added for this site.
:::

## The webinar on one page

```mermaid
flowchart TB
  A["Problem<br/>hand-tuned prompts are brittle,<br/>unscored, do not compose or transfer"] --> B["APO<br/>data + metric + search"]
  B --> C["OPRO<br/>an LLM proposes instructions<br/>from past scores"]
  B --> D["DSPy<br/>declare the task,<br/>optimisers write the prompt"]
  D --> E["GEPA<br/>reflect on failures,<br/>keep a Pareto pool"]
  B --> F["TextGrad<br/>feedback in words as a gradient"]
  E --> G["Lab<br/>baseline, feedback metric,<br/>run, compare, error analysis"]
```

- Caption: the problem, the shared idea (APO), the four optimisers, and the lab that ran GEPA.

Pages: [Before you start](/docs/bits/conversational-ai/webinar/web1/before-you-start), [1 Why optimise prompts](/docs/bits/conversational-ai/webinar/web1/apo-foundations), [2 DSPy baseline](/docs/bits/conversational-ai/webinar/web1/dspy-baseline), [3 GEPA run](/docs/bits/conversational-ai/webinar/web1/gepa).

## Before you start: ideas and numbers

Page: [Before you start](/docs/bits/conversational-ai/webinar/web1/before-you-start).

| Idea | One line | Number to remember |
| --- | --- | --- |
| Three sets | Learn on training, choose on validation, report on test | 12 questions give 3, 3 and 6 |
| Score of 0 or 1 | Accuracy is the mean | 3 right of 5 is 0.6; one example is 20 points |
| Hint beats score | A hint halves the range | 3 tries with a hint; 114.4 on average without |
| Search loop | Keep a candidate only if it beats the best | 0.60, 0.58, 0.66, 0.62 keeps 0.66 |
| Best on one example | A lower mean can still be needed | A = 1,1,1,0 and B = 1,0,0,1 both stay |
| Rate limit | Tokens per minute cap | 7,687 + 854 = 8,541 passes 8,000 |

## Chapter 1: why optimise prompts

Chapter: [Why prompt optimisation](/docs/bits/conversational-ai/webinar/web1/apo-foundations).

### The problem with manual prompting

- It is brittle across models: a prompt tuned for one model often drops on another, or on the next version of the same one.
- It has no feedback loop: tweaks follow feel, not data, a metric or repeatable evaluation.
- It does not compose: a pipeline of prompts has too many ways to tune jointly.
- It does not transfer: what worked in one project rarely carries over.

### The ideas in one table

| Approach | Core mechanism | Best suited for |
| --- | --- | --- |
| Manual prompting | Human iterative refinement | Simple tasks, early prototyping |
| OPRO | An LLM proposes new instructions from past candidates and scores | One instruction with a score |
| DSPy | A program (signature, module, metric) plus optimisers | Multi-stage LM applications |
| GEPA | Reflective evolutionary search with Pareto selection | Complex pipelines with meaningful feedback |
| TextGrad | Feedback in words, passed back like a gradient | Interconnected text components |

- APO needs three things: a training set (inputs and expected outputs), a metric, and a search procedure.
- DSPy's idea is "program, do not prompt": say what each step should do, and let an optimiser write the wording.
- GEPA stands for Genetic-Pareto reflective prompt evolution (arXiv 2507.19457).
- Four levels of effort: a person writes and tests; several alternatives are scored; each component gets its own task; failures guide the next change.

```mermaid
flowchart TD
  Q{"What are you<br/>optimising?"}
  Q -->|"one prompt"| A["Try OPRO"]
  Q -->|"a pipeline"| B["Consider DSPy"]
  Q -->|"a complex strategy"| C["Consider GEPA"]
  Q -->|"text feedback"| D["Explore TextGrad"]
```

- Caption: a first guess at which optimiser to try, not a verdict.

### Do not use GEPA when

| Situation | Better first step |
| --- | --- |
| Evaluation is slow | Optimise the evaluator or use fewer trials |
| The task is deterministic | Chain of thought and few-shot examples |
| The budget is tight | `BootstrapFewShot` first |
| You are still prototyping | Start simple, GEPA later |

## Chapter 2: the DSPy baseline

Chapter: [DSPy signature, baseline and metric](/docs/bits/conversational-ai/webinar/web1/dspy-baseline).

| Item | Value |
| --- | --- |
| Data set | 50 messages, 5 intents (billing, technical, account, cancellation, general), 10 each |
| Split | 50 per cent to test (25), then 60 to 40 of the rest: train 15, validation 10, test 25 |
| Task LM (lab) | `groq/openai/gpt-oss-20b`, temperature 0.2 |
| Reflection LM (lab) | `groq/openai/gpt-oss-120b`, temperature 0.2 |
| Baseline (lab) | 17 of 25, which is 68.0 |
| Baseline (stand-in) | 22 of 25, which is 88.0 |
| Noise on 25 examples | one message is 4 points; the standard error at 0.68 is about 9.3 points |

- The four DSPy building blocks: signature (inputs and outputs), module (how the model is called), metric (how an answer is scored), optimiser (learns better instructions).
- The data row is `dspy.Example(text=..., intent=...).with_inputs("text")`.
- The signature is a class whose docstring is the instruction, with an input field and an output field.
- The plain metric returns `int(gold == pred)` after `.strip().lower()`.

```text
program = dspy.Predict(IntentClassification)
evaluate = dspy.Evaluate(devset=testset, metric=intent_metric, num_threads=4)
baseline_result = evaluate(program)
```

- Caption: the lab's own baseline calls, shown as text because they need a key.

## Chapter 3: GEPA, feedback and error analysis

Chapter: [GEPA, feedback and error analysis](/docs/bits/conversational-ai/webinar/web1/gepa).

### The feedback metric

- It returns `dspy.Prediction(score=..., feedback=...)`.
- The sentence for a wrong answer holds the message, the predicted intent and the correct intent.
- The sentence for a right answer says the classification was correct, so the reflection model sees what to keep.

### The optimiser settings

| Setting | Meaning |
| --- | --- |
| `auto="light"` | A small budget; `medium` and `heavy` are larger |
| `reflection_lm` | The model that proposes improved instructions |
| `num_threads` | How many evaluations run in parallel |
| `track_stats=True` | Keep the statistics, including each candidate's scores |
| `add_format_failure_as_feedback=True` | Send feedback when the output format fails (DSPy's default is `False`) |

### One GEPA step

```mermaid
flowchart TB
  A["Pick a parent from the pool<br/>chance proportional to coverage"] --> B["Score it on a minibatch of 3"]
  B --> C{"all right?"}
  C -- yes --> S["Skip"]
  C -- no --> D["Reflection LM rewrites from the feedback"]
  D --> E["Score the rewrite on the same minibatch"]
  E --> F{"better than the parent?"}
  F -- no --> R["Reject"]
  F -- yes --> G["Score on the validation set, add to the pool"]
```

- Caption: skip, reject or accept, the three outcomes of every step.

$$
N = \left\lfloor \max\!\big(2\,(2p)\log_2 c,\; 1.5\,c\big) \right\rfloor, \qquad
B = V + 5c + 35N + \left(\left\lfloor \tfrac{N+1}{5} \right\rfloor + 1\right)V
$$

- In words: the budget pays for one validation pass, five trial runs per candidate, N minibatch trials priced at 35 examples, and a full validation pass every fifth trial.
- With $p = 1$ and $V = 10$: `light` ($c = 6$) is 420, `medium` ($c = 12$) is 740, `heavy` ($c = 18$) is 1105 metric calls. 420 is 16.8 full passes over 25 examples.

### Numbers to remember from the lab and the runs

| Run | Numbers |
| --- | --- |
| Lab, saved output | Base validation 0.8; about 74 steps; 20 proposals, 11 accepted, 7 rejected, 54 skipped as perfect; 34 error lines (33 rate limits, 1 parse failure); about 15.5 minutes |
| Lab, result | Baseline 68.0, optimised 68.0, change 0.0; no corrected examples and no regressions; the seed instruction came back |
| Stand-in, real `dspy.GEPA`, strong seed | 16 candidates, 427 calls, best index 0, test 76.0 and 76.0 |
| Stand-in, real `dspy.GEPA`, weak seed | Validation 0.6 to 0.8, test 56.0 and 56.0, with 4 corrected and 4 regressions |
| Hand-built loop, strong seed | 79 steps (60 skip, 7 reject, 12 accept), pool 13, test 19 and 19 of 25 |
| Hand-built loop, weak seed | 35 steps, pool 25, validation 6 to 9, test 14 to 16 of 25 |
| Failed calls | 76.0 with none, 60.0 if every 5th fails, 52.0 if every 3rd fails |

### Why a run can end flat

- The seed is already strong and the validation set is only 10 examples.
- Failed calls (rate limits) score zero and can sink good rewrites.
- A rule fitted to one minibatch fixes that message and breaks others.
- The tie goes to the earliest candidate, which is the seed.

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

### The notebook after the run, in order

1. Print the optimised program (use `optimized_program.signature.instructions` for a `Predict`).
2. Score it on the test set.
3. Print baseline, optimised and the change.
4. Compare each test example before and after.
5. List corrected examples and regressions.
6. Plot the confusion matrix.
7. The student challenge: 5 new intents, at least 20 examples, a feedback metric, GEPA with `auto="light"`.

- A trap: 20 examples over 5 intents cannot be split with `stratify` twice. A validation set of 4 cannot hold 5 classes.

## Quick questions and answers

:::note Added for this site
- These questions are written for this site. The webinar had no quiz.
:::

<details>
<summary><strong>Q1.</strong> What three things does automatic prompt optimisation need?</summary>

- A training set of inputs and expected outputs.
- A metric that scores a prediction.
- A search procedure that proposes and tests instructions.

</details>

<details>
<summary><strong>Q2.</strong> Why does manual prompt engineering not scale?</summary>

- It is brittle across models.
- It has no scored feedback loop.
- It does not compose across a pipeline.
- It does not transfer across projects.

</details>

<details>
<summary><strong>Q3.</strong> What does OPRO stand for, and what is its key idea?</summary>

- Optimisation by PROmpting.
- One LLM optimises the instructions that another LLM follows, using earlier instructions and their scores.

</details>

<details>
<summary><strong>Q4.</strong> What does "program, do not prompt" mean?</summary>

- You write what each step should do, as a signature.
- DSPy's optimisers find the wording and examples.

</details>

<details>
<summary><strong>Q5.</strong> Name the four DSPy building blocks.</summary>

- Signature, module, metric and optimiser.

</details>

<details>
<summary><strong>Q6.</strong> What do the letters of GEPA stand for?</summary>

- Genetic-Pareto reflective prompt evolution.
- The notebook's other expansion is not the paper's.

</details>

<details>
<summary><strong>Q7.</strong> Why are there two models in GEPA?</summary>

- The task LM does the job.
- The reflection LM reads mistakes and proposes better instructions.
- They need not be the same model.

</details>

<details>
<summary><strong>Q8.</strong> How is GEPA different from fine-tuning?</summary>

- No model weights change.
- Only the instruction text changes.

</details>

<details>
<summary><strong>Q9.</strong> What does the Pareto part keep?</summary>

- Candidates that are best on at least one validation example.
- A lower-mean candidate that solves something others miss stays.

</details>

<details>
<summary><strong>Q10.</strong> What is the difference between a metric and a feedback metric?</summary>

- A metric returns a number.
- A feedback metric returns a score and a sentence for the reflection model.

</details>

<details>
<summary><strong>Q11.</strong> What does `auto="light"` set?</summary>

- A small budget of metric calls. With 10 validation examples and one prompt it is 420.

</details>

<details>
<summary><strong>Q12.</strong> Work out the `light` budget.</summary>

- $c = 6$ gives $N = 10$.
- $B = 10 + 30 + 350 + 30 = 420$.

</details>

<details>
<summary><strong>Q13.</strong> What happens when every example in a minibatch is already right?</summary>

- The step is skipped and no rewrite is proposed.
- In the lab's saved log 54 steps were skipped this way.

</details>

<details>
<summary><strong>Q14.</strong> Why test a rewrite on a minibatch before the validation set?</summary>

- A minibatch costs 3 calls. The validation set costs 10 or more.
- Only rewrites that beat their parent pay for the full pass.

</details>

<details>
<summary><strong>Q15.</strong> What is a metric call?</summary>

- One example scored once. It is the unit of GEPA's budget.

</details>

<details>
<summary><strong>Q16.</strong> The lab ended at 68.0 for both baseline and optimised. Is that a failure?</summary>

- Not necessarily. The seed may already be strong, the validation set tiny, and calls may have failed.
- Check the corrected and regression lists before deciding.

</details>

<details>
<summary><strong>Q17.</strong> What does a failed call score?</summary>

- Zero, the same as a wrong answer.
- In the stand-in run, failing every 5th call dropped 76.0 to 60.0.

</details>

<details>
<summary><strong>Q18.</strong> Which tie rule returned the seed in the stand-in run?</summary>

- When validation scores tie, the earliest candidate is returned, and the seed is candidate 0.

</details>

<details>
<summary><strong>Q19.</strong> Where is the instruction of an optimised `dspy.Predict`?</summary>

- At `optimized_program.signature.instructions`.
- A `Predict` has no `.predict` attribute.

</details>

<details>
<summary><strong>Q20.</strong> What breaks when you split 20 examples over 5 intents with `stratify` twice?</summary>

- The second split asks for 4 validation examples over 5 classes.
- scikit-learn raises an error. Drop `stratify` on that step, or write more examples.

</details>

<details>
<summary><strong>Q21.</strong> Give four ideas for improving a flat result.</summary>

- Start from a weaker prompt.
- Use 20 to 30 validation examples.
- Use a stronger reflection model.
- Remove the rate limit with a paid plan.

</details>

<details>
<summary><strong>Q22.</strong> When should you not use GEPA?</summary>

- When evaluation is slow, the task is deterministic, the budget is tight, or you are still prototyping.

</details>

<details>
<summary><strong>Q23.</strong> The deck says GEPA is 10 to 20 per cent better. What does the paper's abstract say?</summary>

- GEPA beats the reinforcement-learning method GRPO by about 6 per cent on average and up to 20 per cent, with up to 35 times fewer rollouts.
- It beats MIPROv2 by over 10 per cent.

</details>

<details>
<summary><strong>Q24.</strong> One test message is worth how many points on 25 examples?</summary>

- 100 / 25 = 4 points.

</details>

## Where to go next

- Back to the [webinars overview](/docs/bits/conversational-ai/webinar/overview).
- Class chapters behind this webinar: [Prompting techniques](/docs/bits/conversational-ai/session-2/prompting-techniques), [Reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts) and [Structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs).
