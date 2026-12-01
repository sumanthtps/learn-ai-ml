---
id: bits-conv-web1-apo-foundations
title: "From Prompt Engineering to Automated LLM Optimization: DSPy, GEPA, OPRO and TextGrad"
sidebar_label: "Webinar 1 · Why optimise prompts"
sidebar_position: 2
slug: /bits/conversational-ai/webinar/web1/apo-foundations
description: "Why hand-tuned prompts stop scaling, and how automatic prompt optimisation (APO), OPRO, DSPy, GEPA and TextGrad replace guesswork with data, a metric and a loop."
tags: [bits, conversational-ai, webinar]
---

import Infographic from '@site/src/components/Infographic';
import BitsPromptSearchLab from '@site/src/components/viz/BitsPromptSearchLab';

**In one line.** Instead of rewriting a prompt by hand and hoping, you give a program some labelled examples and a score, and let a loop search for the instruction that scores best.

:::note Source and status
- Webinar 1 of the course, 25 November 2026, with its 19-page deck "From Prompt Engineering to Automated LLM Optimization".
- This chapter covers the ideas: the problem, APO, OPRO, DSPy, GEPA, TextGrad and the choice between them.
- The notebook part is in the next two chapters: [DSPy signature, baseline and metric](/docs/bits/conversational-ai/webinar/web1/dspy-baseline) and [GEPA, feedback and error analysis](/docs/bits/conversational-ai/webinar/web1/gepa).
- The sentiment-review search, the 16 reviews, the stand-in model, the code stages and the lab are added for this site. They are marked "Added for this site".
- All code was run with Python 3.12.4 and DSPy 3.5.0, with no network and no API key.
- DSPy is real in stage 7. The language model behind it is a small rule-based stand-in, not an LLM.
- The scores printed here come from that stand-in. They are not accuracy figures for any real model.
- GEPA itself was not run. Its loop is imitated in plain Python.
- The papers behind OPRO, GEPA and TextGrad were opened on 1 December 2026. Their figures are quoted from the abstracts and the method sections.
- The numbers 65%, 67% and 89% in the pictures are illustrations. The Dropbox and Shopify figures are reported by others. None of them is a result of this chapter.
:::

:::tip Before you start
- You should know what a prompt, an instruction and a few-shot example are: see [Prompting techniques](/docs/bits/conversational-ai/session-2/prompting-techniques).
- You should know what a structured output is, because the labels in the demo are a small fixed set: see [Structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs).
- Reading time about 35 minutes, plus 10 minutes to run the seven code stages.
- After this chapter you can:
  - name the three ingredients of automatic prompt optimisation;
  - explain the OPRO loop and the GEPA loop in your own words;
  - read a score table and say which candidate instruction to keep and why;
  - choose between manual prompting, OPRO, DSPy, GEPA and TextGrad for a task.
:::

## In 30 seconds

- Think of a teacher who corrects your essay, sees where marks were lost, and gives you a better outline for the next essay.
- Prompt optimisation is the same cycle with a machine: write, test, see the mistakes, rewrite, test again.
- A customer support bot has to sort a message into billing, account or technical. You can tune the prompt by hand for 10 messages. You cannot do it by hand for 1,000.
- The fix is to give the computer three things: examples with the right answers, a way to score an answer, and a search procedure.
- An analogy: the prompt is a recipe, the examples are tasters, the metric is their score, and the optimiser is a cook who keeps adjusting the recipe.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| APO (automatic prompt optimisation) | A system searches for a better prompt using data and a score | 9 candidate instructions are tried and the best is kept |
| Metric | A function that scores a prediction against the expected answer | 1 if the label matches, 0 if not |
| Optimiser | The procedure that proposes and tests new instructions | OPRO, GEPA and TextGrad are optimisers |
| OPRO | Optimisation by PROmpting: one LLM writes better instructions for another | The optimiser sees past instructions with scores |
| DSPy | A framework where you declare the task and let optimisers write the prompt | `ticket_text -> category` |
| Signature | A typed description of inputs and outputs | `review -> label` |
| GEPA | Genetic-Pareto reflective prompt evolution | A pool of instructions that grows by reflection |
| Reflection LM | A second model that reads failures and proposes the next instruction | It sees the message, the answer and the feedback text |
| Pareto frontier | The candidates that are best on at least one example and beaten by none | A candidate that alone gets review 10 right stays |
| Textual gradient | Feedback written in words that says what to change | "Prioritise the conclusions" |

## The idea in plain words

- Manual prompt engineering is: write a prompt, test, tweak the wording, repeat, using intuition.
- Automatic prompt optimisation changes who does the loop.
- The shift is from "How do I write a better prompt?" to "How can a system systematically find a better prompt?"
- Four levels of effort exist, from a person guessing to a system learning from its own failures.

<Infographic src="/img/bits-conv/web1-a-landscape.png" alt="Four boxes: manual prompt engineering, search-based, programmatic and feedback-guided optimisation, with a flow from manual human intuition to search, programmatic and feedback" caption="Read the bottom row first: manual, then search, then programmatic, then feedback-guided." />

- This is the big picture of the whole webinar. Chapters 2 and 3 build one cell of it each in code.

## Worked example, step by step


:::note Added for this site
The same example runs through the whole chapter, and the code stages reproduce these exact numbers.
:::

1. The task is to label a customer review as `positive`, `negative` or `mixed`.
2. The starting instruction is: "Classify the sentiment of this customer review as Positive or Negative."
3. Take three reviews.
   - Review 1, "Great battery life and a bright screen.", is `positive`. Two good cues, no bad ones.
   - Review 2, "The zip broke after two days.", is `negative`. One bad cue.
   - Review 3, "Love the camera, but the battery dies by noon.", is `mixed`. One good cue and one bad cue.
4. The baseline instruction offers only two labels, so it can never answer `mixed`.
   - Review 1: good 2, bad 0, so `positive`. Right.
   - Review 2: good 0, bad 1, so `negative`. Right.
   - Review 3: good 1, bad 1, a tie, so it picks `positive`. Wrong.
5. Score = right answers divided by all answers = 2 / 3 = 0.667.
6. Write the clause "Distinguish positive, negative and mixed sentiment." into the instruction. Review 3 now becomes `mixed`, so the score on these three rises to 3 / 3.
7. That is the whole idea. Everything below makes step 6 automatic, and checks that it does not break something else.

$$\text{score}(p) = \frac{1}{n}\sum_{i=1}^{n} \mathbf{1}\left[\hat{y}_i(p) = y_i\right]$$

- In words: score the instruction $p$ by the share of the $n$ examples where its answer $\hat{y}_i$ equals the expected answer $y_i$.

## The session plan

- The session is practical. Each concept is shown, then demonstrated, and the notebook comes at the end.
- The plan moves from a simple approach to automated optimisation.
  1. Manual prompting and why it breaks.
  2. APO and OPRO, briefly.
  3. DSPy, the programmatic way of building LLM applications.
  4. GEPA, the main practical activity of the lab, where an optimiser examines the task and identifies the failures.
  5. A comparison of the approaches and where each is useful in day-to-day industry work.
- Keep the course slides open next to the notebook. They explain each step of the lab.

### An API key for the lab

- The lab calls a hosted model, so it needs an API key from Groq.
- The secret is shown only once, so copy it straight away and keep it in the notebook's secrets, never in a shared cell.
- The numbered steps are in [step 1 of the next chapter](/docs/bits/conversational-ai/webinar/web1/dspy-baseline).

### Why a lab, and what GEPA does that one call cannot

- A single LLM call asks once and takes whatever comes back.
- GEPA repeatedly evaluates the program, examines the results, generates candidate instructions and evaluates those candidates.
- Each of these activities may call the API, which is why the key matters and why the run is slow.
- The notebook installs DSPy, loads the dataset and gets the DSPy components ready in its first few cells. That is chapter 2.

## Why manual prompt engineering does not scale

- Suppose you build a customer support chatbot. A message arrives: "I paid for the subscription and it is still not letting me access my account."
- The bot must classify the intent. The allowed intents are fixed, for example billing, account problem or a technical problem such as running out of tokens.
- To get an exact classification you write a prompt, test a few inputs, rectify the wording and test again.
- That works for one or two prompts. It does not work for 1,000 examples, because every change has to be checked against all of them.
- Five problems follow.

<Infographic src="/img/bits-conv/web1-a-problems.png" alt="Four cards: brittle across models, no systematic feedback loop, does not compose, does not transfer, with the quote that the permutations of wording are nearly infinite" caption="Four ways hand-tuning fails: across models, without feedback, across steps, across projects." />

1. **Brittle across models.** A prompt that works with one model may not work equally well with another. A prompt tuned for one LLM often gets worse on another, or on the next version of the same model.
2. **No systematic feedback loop.** You may want to improve a prompt from observations and feedback rather than from a measured data set. Tweaks that fix a few observations often fail on the whole data set. In short, tweaks are guided by "vibes", not by data, a metric or repeatable evaluation.
3. **Does not compose.** A multi-step pipeline needs several prompts that work together, and hand-tuning all of them jointly is combinatorial.
4. **Does not transfer.** An improvement in one project may not work in another, so the effort starts again each time. Insights rarely carry over cleanly to the next task or domain.
5. **Too many wordings.** The potential permutations of word choices and instructions are nearly infinite, even for one model.

- Instead of relying on intuition, the plan is to use examples, and to decide an evaluation metric with them. Then the prompt can be improved against data.

## What automatic prompt optimisation is

- Automatic prompt optimisation changes the approach used to design the prompt.
- Instead of asking "what should I write?", you supply an optimisation process and it returns the result.

Ingredients:

1. A **training data set** with both the input and the expected output.
2. A **metric** that says whether a prediction is correct.
3. An **optimisation procedure** that explores different instructions.

- The optimiser evaluates the results and looks for a better prompt using all of the above.
- The idea behind all of this is DSPy: you program, you do not prompt.

<Infographic src="/img/bits-conv/web1-a-apo-idea.png" alt="Left card: given a training set, a metric and a search procedure the optimiser finds the wording that maximises the metric; instructions to better version by an automated process. Right card: DSPy philosophy, program, do not prompt" caption="Left: three ingredients feed an automated process. Right: the philosophy that sits on top." />

- With DSPy you define the task and how the application should behave on each task.
- The framework then manages the LLM's instructions and their optimisation.
- GEPA is one of DSPy's newer optimisers, and it is the one used in the lab.

How the pieces connect:

```mermaid
flowchart LR
    D["Data set<br/>(inputs and expected outputs)"] --> T["Task<br/>(what the program does)"]
    T --> E["Evaluation<br/>(metric scores each answer)"]
    E --> O["Optimiser<br/>(DSPy optimiser, GEPA, ...)"]
    O -->|"improved instruction"| T
```

- Caption: data, task and evaluation feed the optimiser, and the improved instruction goes back into the task.
- The improved instruction comes out of this loop.
- You are not changing the prompt by hand. The optimiser does every step described so far.

## Four levels of prompt improvement

1. **Level 1.** A human writes the prompt and tests it.
2. **Level 2.** Several alternatives are available, and each change is evaluated.
3. **Level 3.** Each component of the program has a specific task, and an unstructured prompt becomes a structured component.
4. **Level 4.** Feedback from failures guides the optimisation, so the failures drive the next improvement.

- The steps are simple: the first is the prompt and its test, the second adds alternatives, the third adds structure, and the final one adds failure feedback.
- With the prompt, the test and the output ready, you go to the different optimisers, evaluate, add structured components at each phase, and then add feedback from failure.
- Today's lab goes from a manually defined task to an automated, feedback-driven optimisation process.
- In short, APO asks whether you have written a better prompt, and then loops until your prompt is better.

## OPRO: optimisation by prompting

- OPRO stands for Optimisation by PROmpting.
- The paper's idea is that a language model can be used as the optimiser, with the task described in words.
- At each step it proposes new candidates from earlier attempts and their scores, which are then scored and added to its context for the next round. This was read from the abstract (arXiv 2309.03409, 7 September 2023).
- OPRO's key idea: an LLM can optimise the instructions that another LLM follows.

<Infographic src="/img/bits-conv/web1-a-opro-cycle.png" alt="Flow from initial prompt to an LLM optimiser to a candidate prompt to an evaluator on a data set, with feedback returning to the optimiser, and a list of the six steps of the cycle" caption="Follow the arrows down, then the loop-back arrow: feedback returns to the optimiser." />

The cycle:

1. **Initial prompt.** Start with a baseline instruction.
2. **Evaluate.** Run it against a training or validation data set, on a few examples, and observe some mistakes.
3. **Analyse feedback.** Identify errors, weaknesses and patterns, and feed this to an optimiser. Several kinds of optimisers exist.
4. **Generate a candidate.** The optimiser, an LLM, proposes an improved prompt.
5. **Test again.** Measure the candidate. This is the advanced prompt from the initial one.
6. **Select and iterate.** Keep promising candidates and loop until it performs better. If it does, continue exploring.

- The meta-prompt, which is the prompt given to the optimiser, holds two things in the paper.
  - A plain-language description of the problem.
  - Past instructions with their scores, sorted in ascending order of score. The best one is last.
- Added for this site: stage 6 below builds this bookkeeping in plain Python.

### An exam as an analogy

- You are preparing for an exam. You write a test and check what the mistakes were.
- You understand which area lost marks, from your own checking or from the professor's feedback during correction.
- You revise those areas for the second evaluation component (EC-2) or a quiz, then take that exam, and get feedback again.
- In real life it stops at EC-2. OPRO is a continuous process: if the feedback is good it goes to the next step, otherwise it continues to improve.

```mermaid
stateDiagram-v2
    [*] --> TakeTest
    TakeTest --> CheckMistakes: marks come back
    CheckMistakes --> Revise: see where marks were lost
    Revise --> TakeTest: next exam or quiz
    TakeTest --> [*]: feedback is good, stop
```

- Caption: the exam cycle is the OPRO cycle: test, find the lost marks, revise, test again.

### OPRO in action: a sentiment prompt

- Take a simple sentiment task: classify the sentiment of this customer review as positive or negative.
- Ask what could go wrong with this prompt.
  1. Mixed sentiment: the review has both positive and negative parts.
  2. Ambiguous wording, or no relevant data in the instruction.
  3. The instruction does not say what to do with mixed reviews.
- You evaluate it on a set of reviews and get some accuracy. The evaluation shows the prompt struggles with mixed sentiment and lacks the relevant information.
- Instead of making the change by hand, you put an optimiser in place, and it gives the improved prompt.

<Infographic src="/img/bits-conv/web1-a-opro-example.png" alt="Three panels: baseline prompt with accuracy 65 percent, the optimiser listing weaknesses of mixed sentiment, ambiguous wording and irrelevant details, and the optimised prompt with accuracy 89 percent labelled illustrative" caption="Left to right: baseline, weaknesses found, rewritten instruction. The 65% and 89% are illustrative numbers." />

- What changed is the prompt. The model weights and the training data did not change.
- The optimised prompt reads: analyse the overall sentiment, consider the complete customer experience, distinguish positive, negative and mixed sentiment, ignore irrelevant details, and return only the required label.
- Look closely: each weakness in the middle panel became one clause in the right panel. Mixed sentiment became "distinguish ... mixed". Irrelevant details became "ignore irrelevant details". The output format became "return only the label".

:::warning No guaranteed gain
- The optimiser can help find a better prompt. It does not always add a real improvement.
- The gain depends on several factors.
  - The data set you provide, and how you train on it.
  - Which model you use.
  - The evaluation results you get, and how you react to them.
- A jump from the baseline to the optimised result is not assured. The 65% to 89% in the picture is an illustration, not a measured result.
:::

## DSPy: program, do not prompt

- DSPy is a framework that lets you build LLM applications as programs.
- Instead of hard-coding every prompt, you give it a task and an input, and you connect different components.
- DSPy puts all of it together for you. It provides several modules and several optimisers.
- The practical gain: if you change the model, you can optimise the same program again for the new model. That is much better than redoing prompt development from scratch.
- Three more points describe DSPy.
  1. DSPy was built at Stanford NLP and is widely used in production.
  2. It separates task definition (signatures and modules) from prompt phrasing (handled by optimisers).
  3. The same program can be re-optimised whenever you swap in a new or cheaper model.
- Reports of accuracy and cost wins at named companies are covered where GEPA's results are discussed.

### The four building blocks

- DSPy has four building blocks: a signature, a module, a metric and an optimiser.
- The signature is a contract for the task: what information goes in and what is expected back.
- The module is the strategy for how the language model performs it, such as `Predict`, `ChainOfThought` or `ReAct`.
- The metric says how an output is scored. The optimiser learns better instructions and demonstrations, and the examples are `BootstrapFewShot`, `MIPROv2` and `GEPA`.
- GEPA is the latest of these for the course. It uses the examples and the feedback you give it to improve instructions and demonstrations.
- You write the signature. You do not construct the optimised instruction by hand, and that is the main point.
- The four blocks are built one by one, with code, in the [next chapter](/docs/bits/conversational-ai/webinar/web1/dspy-baseline).

## GEPA: reflective prompt evolution

- GEPA is Genetic-Pareto reflective prompt evolution. The paper is Agrawal et al., 2025 (arXiv 2507.19457).

:::note Correction
- The letters stand for Genetic-Pareto, as in the paper's abstract and the DSPy documentation read on 1 December 2026.
- Other expansions of "GEPA" appear in circulation. They are not the paper's.
:::

<Infographic src="/img/bits-conv/web1-a-gepa-three-words.png" alt="Three cards: Genetic keeps a population of candidate prompts that evolve across generations, Pareto keeps non-dominated candidates across validation examples, Reflective uses a separate reflection LM that reads inputs, outputs and textual feedback" caption="G, P and R: a pool that evolves, a frontier that keeps variety, a second model that explains failures." />

Three words:

1. **Genetic.** A population of candidate prompts that evolves across generations, like mutation plus selection.
2. **Pareto.** The validation examples are kept, and candidates are kept if they are non-dominated across those examples. It does not collapse to one average score, so diverse useful strategies survive.
3. **Reflective.** A separate reflection LM reads the inputs, the outputs and the textual feedback, and proposes the next improved instruction. It is not a random mutation.

- The first stage is reflection alone: it takes the steps it needs and produces the improved instruction.

### How a GEPA run goes

- A run starts from the original task definition, evaluates it, and uses the reflection model on the failures and feedback.
- The feedback is compared in a selection process, and the cycle repeats until the optimisation budget is exhausted.
- The loop has five steps.

<Infographic src="/img/bits-conv/web1-a-gepa-loop.png" alt="Five numbered boxes: Run, Generate, Reflect, Propose, Select, with a note that it repeats until the compute budget is exhausted and the best candidate on the validation set is returned, and a key idea that the learning signal is natural language text" caption="Five steps, then a loop-back line: repeat until the budget is gone, then return the best candidate on the validation set." />

1. **Run.** Start with a single seed prompt, run the evaluations and reflect on cases.
2. **Generate.** Generate different mutations to create new candidates.
3. **Reflect.** Run the evaluations against each candidate.
4. **Propose.** Compare the candidate scores and determine the Pareto candidates.
5. **Select.** Add the new candidate to the pool. The Pareto comparison keeps the best and prunes the others.

- It repeats until the compute budget (the `auto` level) is exhausted. Then the best-scoring candidate on the validation set is returned.
- The learning signal is natural-language text, not a gradient.
- GEPA needs no GPU and no backpropagation for itself, and works on any DSPy program: a single call, a RAG pipeline or a multi-hop agent.

:::note Correction
- "No GPU" means GEPA's own search needs no gradient step and no training hardware.
- The task model and the reflection model still run somewhere, as a hosted API or a local server, and they cost calls.
:::

- It is not a fine-tuning process on the data. The task LM does the task, the reflection LM produces the improvement, and the feedback mechanism supports the evaluation.
- In the lab's own run, GEPA went on for about 74 iterations while the validation score stayed at 80%. Chapter 3 reads that run.

The loop as a sequence, following the algorithm in the paper (Algorithm 1):

```mermaid
sequenceDiagram
    participant P as Candidate pool
    participant T as Task LM
    participant R as Reflection LM
    P->>P: pick a candidate from the Pareto frontier
    P->>T: run it on a small minibatch
    T-->>R: inputs, outputs, score and feedback text
    R-->>P: rewritten instruction
    P->>P: score on the minibatch, keep it only if better
    P->>P: if kept, score it on the validation set
    Note over P: repeat until the budget is exhausted
```

- Caption: one GEPA iteration in six moves; the minibatch check keeps cheap bad ideas away from the full validation set.
- The paper's details, read on 1 December 2026:
  - Candidates come from reflective mutation or from a merge of two candidates.
  - A mutation is tried on a minibatch first. Only if it beats its parent is it scored on the full validation set.
  - At the end the candidate with the best average on the validation set is returned.
  - The feedback function returns a score and text, for example compiler errors or failed rubric lines.

### The anatomy of an optimised prompt

<Infographic src="/img/bits-conv/web1-a-gepa-anatomy.png" alt="Four boxes left to right: seed prompt Classify this ticket with score 65 percent, mutation Be careful with score 67 percent, reflection naming slang and typos as the failure pattern, optimised prompt that pays attention to informal slang and typos with score 89 percent" caption="Conceptual, not measured: a blind mutation gains 2 points, a reflection on the failures gains 22." />

1. **Seed prompt.** "Classify this ticket." Score 65%.
2. **Mutation.** "Classify this ticket. Be careful." Score 67%.
3. **Reflection.** The failure pattern is detected: users often use slang and typos. The fix is to add guidance for informal language.
4. **Optimised prompt.** "Classify this ticket. Pay special attention to informal slang and typos, as users often vent frustration." Score 89%.

- This is a conceptual illustration of feedback-guided optimisation, not a measured run. The cycle is evaluate, reflect, mutate, re-evaluate. Failure evidence guides the next mutation.
- The lesson of the contrast between steps 2 and 3 is that a vague nudge ("be careful") changes little, and a clause aimed at a named failure changes a lot.
- Added for this site: stage 3 of the code shows the same thing with measured numbers. The "Be careful" candidate scores exactly the same as the baseline.

### What a score table looks like when averages mislead


:::note Added for this site
A candidate with the best average can still miss examples that a weaker candidate gets right.
:::

- That is the reason for the Pareto part. Stage 5 shows it with 9 candidates: the best average candidate misses two reviews that two lower-scoring candidates answer correctly. All three stay in the pool.

### Reported results

- The reports say GEPA performs better than reinforcement-learning baselines, with fewer rollouts (a rollout is one run of the program on one example).
- The usual summary: up to about 10 to 20% higher task performance with far fewer rollouts.

:::note Correction
- The paper's abstract is more exact. Across six tasks GEPA beat GRPO (a reinforcement-learning method) by 6% on average and by up to 20%, using up to 35 times fewer rollouts.
- It beat MIPROv2, an earlier DSPy optimiser, by over 10%, for example +12% on AIME-2025.
:::

- Two production cases are often cited.
  - **Dropbox.** Moved a task to a smaller model and doubled the program's accuracy, using DSPy with prompt optimisers.
  - **Shopify.** Moved a GPT-5 single-prompt task to a small model and optimised it with GEPA, about 75 times cheaper and about 2 times more reliable.
- These figures are as reported by the paper authors and by DSPy's own documentation and case studies. Exact numbers vary by task and model.

:::note Correction
- The DSPy documentation page read on 1 December 2026 states the Shopify figures as above: about 75 times cheaper and about 2 times more reliable.
- The Dropbox post of 17 March 2026 reports something different from "doubled accuracy". It moved a relevance judge from the o3 model to the open-weight gpt-oss-120b, and the error against human ratings (NMSE) fell by 45%, from 8.83 to 4.86.
- The same post says adapting the judge to a new model took 1 to 2 days instead of 1 to 2 weeks.
:::

### Why use GEPA

- Prompt optimisation matters when accuracy is a major concern.
- It also matters for three practical questions.
  1. Can a smaller model do the job?
  2. Where can cost be reduced?
  3. How can the application or prompt become more reliable and perform well?
- For all of these you put GEPA in place, and it gives you the improved instructions.

## TextGrad: textual gradients

- Everything so far improved a prompt using evaluation and reflective optimisation.
- TextGrad is a different idea. It uses textual feedback in place of the numerical gradient.
- A numerical gradient updates a parameter, such as a weight. A textual gradient is feedback in words saying what should change.
- The paper (arXiv 2406.07496, 11 June 2024) passes natural-language feedback from LLMs backward through a system, with an interface like PyTorch.

<Infographic src="/img/bits-conv/web1-a-textgrad.png" alt="Left: a table comparing the traditional gradient, numerical, from differentiation, updating parameters, with the textual gradient, natural-language feedback from critique, refining text. Below: a summarise-this-document example. Right: flow from prompt to evaluation to textual feedback to improved text component" caption="Table first for the contrast, then the example from top to bottom, then the flow on the right." />

| Traditional gradient | Textual gradient |
| --- | --- |
| Numerical values | Natural-language feedback |
| Calculated using differentiation | Generated from an evaluation or critique |
| Updates model parameters | Refines textual components |
| Mathematical optimisation | Feedback-guided text optimisation |

Example:

1. Original instruction: "Summarize this document."
2. An evaluator says the summary omits the important conclusions, includes excessive background and fails to identify the main findings.
3. The textual gradient, the feedback turned into a change request: prioritise the conclusions and key findings, reduce background detail, identify the main contribution.
4. Updated instruction: "Summarize the document in five bullet points. Prioritize the conclusions, key findings, and main contribution. Avoid unnecessary background details."

- This is like GEPA, because feedback improves a component.
- TextGrad has its own framework and optimisation technique, and it does not assume what GEPA assumes.
- The flow: prompt or text component, then evaluation (a quality score plus a critique), then textual feedback (what should change and why), then the improved text component.


:::note Added for this site
The paper's analogy to ordinary gradient descent is exact in form.
:::

$$\theta_{\text{new}} = \theta - \frac{\partial L}{\partial \theta} \qquad\longleftrightarrow\qquad \text{Prompt}_{\text{new}} = \text{TGD.step}\!\left(\text{Prompt},\ \frac{\partial \text{Evaluation}}{\partial \text{Prompt}}\right)$$

- In words: ordinary descent subtracts a number from a number. TextGrad's update step asks an LLM to rewrite the prompt so it addresses the criticisms.

```mermaid
flowchart LR
    X["Prompt<br/>(a variable written in words)"] --> L["Loss<br/>(a rating or critique in words)"]
    L -->|"backward"| G["Textual gradient<br/>(what to change and why)"]
    G -->|"TGD step: an LLM rewrites"| X2["Updated prompt"]
```

- Caption: the same four parts as training a network, with words in place of numbers.

## When not to use GEPA

- GEPA is powerful but optimisation has a cost.
- Do not reach for it in four situations.

<Infographic src="/img/bits-conv/web1-a-when-not-gepa.png" alt="Table with columns avoid GEPA when, why, and better alternative: evaluation is slow, task is deterministic, budget is tight, you are still prototyping" caption="Read each row left to right: the condition, the reason, and what to use first." />

| Avoid GEPA when | Why | Better alternative |
| --- | --- | --- |
| Evaluation is slow | GEPA needs many evaluation cycles | Optimise your evaluator, or use fewer trials |
| The task is deterministic | Maths and exact-code tasks have clear solutions | Chain of thought plus few-shot examples |
| The budget is tight | Several generations raise LLM cost | `BootstrapFewShot` first |
| You are still prototyping | Early prompts change often | Start simple, GEPA later |

- Use GEPA when the task is open-ended, the evaluator is reliable and the optimisation cost is justified.
- For a deterministic task, a simpler technique works, so a complex LLM optimiser gives little. Try chain of thought and few-shot examples and test them.
- See [Reasoning prompts](/docs/bits/conversational-ai/session-3/reasoning-prompts) for those two techniques.
- Added for this site: the same slow-evaluation point appears in the numbers. Stage 6 needs 4 evaluations where the full list needed 9. With 1,000 examples and a paid model, that gap is the bill.

## Choosing a technique

<Infographic src="/img/bits-conv/web1-a-choose.png" alt="Table of five approaches with core mechanism and best suited for, and four boxes asking what are you optimising: one prompt try OPRO, pipeline consider DSPy, complex strategy consider GEPA, text feedback explore TextGrad" caption="Left: the five approaches side by side. Right: a quick question, what are you optimising?" />

| Approach | Core mechanism | Best suited for |
| --- | --- | --- |
| Manual prompting | Human iterative refinement | Simple tasks, early prototyping |
| OPRO | LLM-driven iterative prompt optimisation using previous candidates and scores | Optimising instructions with an evaluation signal |
| DSPy | A programmatic LM pipeline plus optimisers | Structured, multi-stage LM applications |
| GEPA | Reflective evolutionary search and Pareto selection | Complex pipelines with meaningful feedback |
| TextGrad | Textual feedback or gradient-based optimisation | Optimising interconnected textual components |

```mermaid
flowchart TD
    Q{"What are you<br/>optimising?"}
    Q -->|"one prompt"| A["Try OPRO"]
    Q -->|"a pipeline"| B["Consider DSPy"]
    Q -->|"a complex strategy"| C["Consider GEPA"]
    Q -->|"text feedback"| D["Explore TextGrad"]
```

- Caption: the four-way question as a flow; each answer is a starting point, not a verdict.
- There is no universally best optimiser. The choice depends on the task, the evaluation signal, the search space, the cost and the complexity.
- Weigh these points.
  - If you only have a single instruction, OPRO can be considered.
  - If the program has structure, DSPy helps.
  - If you want meaningful feedback on a complex task, use GEPA.
  - If you just want the optimised text component driven by feedback, use TextGrad.
- A worked case: you are building a customer chatbot that only handles invoices.
  - Look at the complexity of the task, the quality you need and the data you have.
  - Those three answers decide which technique to try first.

## Code you can run


:::note Added for this site
The goal is to build a tiny prompt search from nothing, one idea at a time, and to finish with real DSPy.
:::

- The "model" in stages 1 to 6 is a stand-in function `stand_in`. It does not understand English.
  - Each review carries four cue counts: good cues, bad cues, good cues inside a sentence about delivery or packaging, and bad cues inside such a sentence.
  - The function looks for the key words `mixed`, `irrelevant` and `only the label` in the instruction text and changes its behaviour accordingly.
- So it really reads the instruction, which is what the search needs, but its skills are fixed in advance. It shows the search loop, not what an LLM can do.
- The data is 16 hand-written reviews. The first 10 act as training data and the last 6 as validation data.
- Every block is self-contained and has no comments. Every explanation is in the text around it.

### Stage 1: the smallest working version

We start with three reviews and the baseline instruction, to reproduce the hand count of 2 out of 3.

```python
reviews = [
    ("Great battery life and a bright screen.", "positive", 2, 0),
    ("The zip broke after two days.", "negative", 0, 1),
    ("Love the camera, but the battery dies by noon.", "mixed", 1, 1),
]


def stand_in(instruction, review):
    text, gold, good, bad = review
    if good >= bad:
        return "positive"
    return "negative"


instruction = "Classify the sentiment of this customer review as Positive or Negative."
hits = 0
for review in reviews:
    answer = stand_in(instruction, review)
    hits += answer == review[1]
    print(f"{review[1]:9} -> {answer:9} {'ok' if answer == review[1] else 'wrong'}")
print(f"score = {hits}/{len(reviews)} = {hits / len(reviews):.3f}")
```

Printed output:

```text
positive  -> positive  ok
negative  -> negative  ok
mixed     -> positive  wrong
score = 2/3 = 0.667
```

Reading the output:

- The first two reviews are right, the third is wrong, and the score is 2/3 = 0.667, as in the worked example.
- A wrong value would show up as a `mixed` review answered `mixed`. The baseline cannot do that.

Line by line:

- `stand_in(instruction, review)` takes the instruction even though stage 1 ignores it. That slot is where later stages plug in.
- `good >= bad` breaks ties in favour of `positive`. This is why review 3 fails.
- `hits += answer == review[1]` adds 1 for a correct answer and 0 otherwise, because a boolean adds as an integer.

### Stage 2: all 16 reviews and the three kinds of failure

Next we load all 16 reviews and make the stand-in read the instruction. We want to see how the baseline fails, because the failures decide what to add.

```python
REVIEWS = [
    ("Great battery life and a bright screen.", "positive", 2, 0, 0, 0),
    ("The zip broke after two days.", "negative", 0, 1, 0, 0),
    ("Love the camera, but the battery dies by noon.", "mixed", 1, 1, 0, 0),
    ("Fast delivery, and the blender works perfectly.", "positive", 1, 0, 1, 0),
    ("Terrible fit, although the courier was friendly.", "negative", 0, 1, 1, 0),
    ("The box arrived crushed, but the headphones sound superb.", "positive", 1, 0, 0, 1),
    ("Comfortable and sturdy, though the strap is stiff.", "mixed", 2, 1, 0, 0),
    ("Works as described, it is fine and does the job without any problems at all.", "positive", 1, 0, 0, 0),
    ("Awful sound and it overheats while charging every single time I use it.", "negative", 0, 2, 0, 0),
    ("Shipping was slow and the vacuum arrived broken and dead.", "negative", 0, 0, 0, 3),
    ("Lovely lamp, quick delivery.", "positive", 1, 0, 1, 0),
    ("Poor stitching, though shipping was quick.", "negative", 0, 1, 1, 0),
    ("Great price but the zip failed within a week.", "mixed", 1, 1, 0, 0),
    ("Loud and slow, a waste of money.", "negative", 0, 2, 0, 0),
    ("Packaging was ugly, but the keyboard is a joy to type on.", "positive", 1, 0, 0, 1),
    ("The courier left it outside and now the speaker will not power on at all.", "negative", 0, 0, 0, 2),
]


def stand_in(instruction, review):
    text, gold, good, bad, off_good, off_bad = review
    rules = instruction.lower()
    if "irrelevant" in rules:
        off_good = off_bad = 0
    good += off_good
    bad += off_bad
    if "mixed" in rules and good > 0 and bad > 0:
        label = "mixed"
    else:
        label = "positive" if good >= bad else "negative"
    if "only the label" not in rules and len(text.split()) >= 10:
        return f"The sentiment is {label}."
    return label


def score(instruction, data):
    return sum(stand_in(instruction, r).strip().lower() == r[1] for r in data)


BASE = "Classify the sentiment of this customer review as Positive or Negative."
MIXED = " Distinguish positive, negative and mixed sentiment."
IRRELEVANT = " Ignore irrelevant details."
LABEL = " Return only the label."


for index, review in enumerate(REVIEWS, start=1):
    answer = stand_in(BASE, review)
    verdict = "ok" if answer.strip().lower() == review[1] else "WRONG"
    print(f"{index:2} {review[1]:9} -> {answer:28} {verdict}")
print(f"baseline score = {score(BASE, REVIEWS)}/{len(REVIEWS)}")
```

Printed output:

```text
 1 positive  -> positive                     ok
 2 negative  -> negative                     ok
 3 mixed     -> positive                     WRONG
 4 positive  -> positive                     ok
 5 negative  -> positive                     WRONG
 6 positive  -> positive                     ok
 7 mixed     -> positive                     WRONG
 8 positive  -> The sentiment is positive.   WRONG
 9 negative  -> The sentiment is negative.   WRONG
10 negative  -> The sentiment is negative.   WRONG
11 positive  -> positive                     ok
12 negative  -> positive                     WRONG
13 mixed     -> positive                     WRONG
14 negative  -> negative                     ok
15 positive  -> The sentiment is positive.   WRONG
16 negative  -> The sentiment is negative.   WRONG
baseline score = 6/16
```

Reading the output:

- The baseline scores 6/16. Ten reviews are wrong.
- Three wrong answers are `mixed` reviews (3, 7, 13): the baseline has no `mixed` label.
- Five are right in content but wrong in form (8, 9, 10, 15, 16): the answer comes as a sentence, "The sentiment is positive.", so an exact match fails.
- Two are fooled by a cue in a sentence about delivery (5 and 12): a friendly courier cancels a bad fit.
- Three failure kinds, three clauses to try: `mixed`, `only the label`, `irrelevant`.

Line by line:

- `REVIEWS` rows are `(text, gold, good, bad, off_good, off_bad)`. The last two columns are cues in a delivery or packaging sentence.
- `stand_in` reads the instruction in lower case and checks three key words. Without `irrelevant`, the off-topic cues count as if they were about the product.
- `len(text.split()) >= 10` is the format failure: long reviews get a wordy answer unless the instruction says `only the label`.
- `score` compares after `.strip().lower()`, the same clean-up as an exact-match metric.

### Stage 3: try candidates and keep the best

Now we turn the three failure fixes into nine candidate instructions and keep the best-scoring one. Each line also shows which reviews were gained and which were lost compared with the baseline.

```python
REVIEWS = [
    ("Great battery life and a bright screen.", "positive", 2, 0, 0, 0),
    ("The zip broke after two days.", "negative", 0, 1, 0, 0),
    ("Love the camera, but the battery dies by noon.", "mixed", 1, 1, 0, 0),
    ("Fast delivery, and the blender works perfectly.", "positive", 1, 0, 1, 0),
    ("Terrible fit, although the courier was friendly.", "negative", 0, 1, 1, 0),
    ("The box arrived crushed, but the headphones sound superb.", "positive", 1, 0, 0, 1),
    ("Comfortable and sturdy, though the strap is stiff.", "mixed", 2, 1, 0, 0),
    ("Works as described, it is fine and does the job without any problems at all.", "positive", 1, 0, 0, 0),
    ("Awful sound and it overheats while charging every single time I use it.", "negative", 0, 2, 0, 0),
    ("Shipping was slow and the vacuum arrived broken and dead.", "negative", 0, 0, 0, 3),
    ("Lovely lamp, quick delivery.", "positive", 1, 0, 1, 0),
    ("Poor stitching, though shipping was quick.", "negative", 0, 1, 1, 0),
    ("Great price but the zip failed within a week.", "mixed", 1, 1, 0, 0),
    ("Loud and slow, a waste of money.", "negative", 0, 2, 0, 0),
    ("Packaging was ugly, but the keyboard is a joy to type on.", "positive", 1, 0, 0, 1),
    ("The courier left it outside and now the speaker will not power on at all.", "negative", 0, 0, 0, 2),
]


def stand_in(instruction, review):
    text, gold, good, bad, off_good, off_bad = review
    rules = instruction.lower()
    if "irrelevant" in rules:
        off_good = off_bad = 0
    good += off_good
    bad += off_bad
    if "mixed" in rules and good > 0 and bad > 0:
        label = "mixed"
    else:
        label = "positive" if good >= bad else "negative"
    if "only the label" not in rules and len(text.split()) >= 10:
        return f"The sentiment is {label}."
    return label


def score(instruction, data):
    return sum(stand_in(instruction, r).strip().lower() == r[1] for r in data)


BASE = "Classify the sentiment of this customer review as Positive or Negative."
MIXED = " Distinguish positive, negative and mixed sentiment."
IRRELEVANT = " Ignore irrelevant details."
LABEL = " Return only the label."


CANDIDATES = [
    BASE,
    BASE + " Be careful.",
    BASE + MIXED,
    BASE + IRRELEVANT,
    BASE + LABEL,
    BASE + MIXED + IRRELEVANT,
    BASE + MIXED + LABEL,
    BASE + IRRELEVANT + LABEL,
    BASE + MIXED + IRRELEVANT + LABEL,
]


def right(instruction):
    return {i + 1 for i, r in enumerate(REVIEWS) if stand_in(instruction, r).strip().lower() == r[1]}


baseline_right = right(BASE)
best_index, best_score = 0, -1
for index, instruction in enumerate(CANDIDATES):
    now = right(instruction)
    marker = ""
    if len(now) > best_score:
        best_index, best_score = index, len(now)
        marker = "  <- new best"
    print(f"candidate {index}: {len(now):2}/16  gained {sorted(now - baseline_right)}  lost {sorted(baseline_right - now)}{marker}")
print("kept candidate", best_index, "with", best_score, "/ 16")
print(CANDIDATES[best_index])
```

Printed output:

```text
candidate 0:  6/16  gained []  lost []  <- new best
candidate 1:  6/16  gained []  lost []
candidate 2:  8/16  gained [3, 7, 13]  lost [6]  <- new best
candidate 3:  8/16  gained [5, 12]  lost []
candidate 4: 11/16  gained [8, 9, 10, 15, 16]  lost []  <- new best
candidate 5: 11/16  gained [3, 5, 7, 12, 13]  lost []
candidate 6: 12/16  gained [3, 7, 8, 9, 10, 13, 16]  lost [6]  <- new best
candidate 7: 11/16  gained [5, 8, 9, 12, 15]  lost []
candidate 8: 14/16  gained [3, 5, 7, 8, 9, 12, 13, 15]  lost []  <- new best
kept candidate 8 with 14 / 16
Classify the sentiment of this customer review as Positive or Negative. Distinguish positive, negative and mixed sentiment. Ignore irrelevant details. Return only the label.
```

Reading the output:

- "Be careful." (candidate 1) gained nothing and lost nothing. Its 6/16 equals the baseline. A vague nudge is not a fix.
- The `mixed` clause (candidate 2) gained 3 reviews but lost review 6, "The box arrived crushed, but the headphones sound superb."
  - That review is positive. The crushed box is a delivery cue, but without the `irrelevant` clause the stand-in counts it, and the review now looks mixed.
  - Net gain is 2, so 8/16.
- `only the label` alone (candidate 4) is the largest single jump: 5 reviews, to 11/16.
- Combining `mixed` and `irrelevant` (candidate 5) gains 5 and loses none. The `irrelevant` clause removes the risk that `mixed` created.
- The full instruction (candidate 8) scores 14/16 and is kept. It gained 8 reviews and lost none.
- Two reviews are still wrong with candidate 8, reviews 10 and 16. Stage 5 explains why.

Line by line:

- `right(instruction)` returns the set of review numbers answered correctly. Sets make "gained" and "lost" a subtraction.
- `len(now) > best_score` is a strict "greater than", so with a tie the earlier candidate stays. The lab breaks ties differently, by the shorter instruction.
- `marker` is only printing; the logic is `best_index, best_score`.

### Stage 4: do not choose on the data you report on

Next we score on the first 10 reviews (training) and report on the last 6 (validation). Choosing and reporting on the same reviews flatters the winner.

```python
REVIEWS = [
    ("Great battery life and a bright screen.", "positive", 2, 0, 0, 0),
    ("The zip broke after two days.", "negative", 0, 1, 0, 0),
    ("Love the camera, but the battery dies by noon.", "mixed", 1, 1, 0, 0),
    ("Fast delivery, and the blender works perfectly.", "positive", 1, 0, 1, 0),
    ("Terrible fit, although the courier was friendly.", "negative", 0, 1, 1, 0),
    ("The box arrived crushed, but the headphones sound superb.", "positive", 1, 0, 0, 1),
    ("Comfortable and sturdy, though the strap is stiff.", "mixed", 2, 1, 0, 0),
    ("Works as described, it is fine and does the job without any problems at all.", "positive", 1, 0, 0, 0),
    ("Awful sound and it overheats while charging every single time I use it.", "negative", 0, 2, 0, 0),
    ("Shipping was slow and the vacuum arrived broken and dead.", "negative", 0, 0, 0, 3),
    ("Lovely lamp, quick delivery.", "positive", 1, 0, 1, 0),
    ("Poor stitching, though shipping was quick.", "negative", 0, 1, 1, 0),
    ("Great price but the zip failed within a week.", "mixed", 1, 1, 0, 0),
    ("Loud and slow, a waste of money.", "negative", 0, 2, 0, 0),
    ("Packaging was ugly, but the keyboard is a joy to type on.", "positive", 1, 0, 0, 1),
    ("The courier left it outside and now the speaker will not power on at all.", "negative", 0, 0, 0, 2),
]


def stand_in(instruction, review):
    text, gold, good, bad, off_good, off_bad = review
    rules = instruction.lower()
    if "irrelevant" in rules:
        off_good = off_bad = 0
    good += off_good
    bad += off_bad
    if "mixed" in rules and good > 0 and bad > 0:
        label = "mixed"
    else:
        label = "positive" if good >= bad else "negative"
    if "only the label" not in rules and len(text.split()) >= 10:
        return f"The sentiment is {label}."
    return label


def score(instruction, data):
    return sum(stand_in(instruction, r).strip().lower() == r[1] for r in data)


BASE = "Classify the sentiment of this customer review as Positive or Negative."
MIXED = " Distinguish positive, negative and mixed sentiment."
IRRELEVANT = " Ignore irrelevant details."
LABEL = " Return only the label."


CANDIDATES = [
    BASE,
    BASE + " Be careful.",
    BASE + MIXED,
    BASE + IRRELEVANT,
    BASE + LABEL,
    BASE + MIXED + IRRELEVANT,
    BASE + MIXED + LABEL,
    BASE + IRRELEVANT + LABEL,
    BASE + MIXED + IRRELEVANT + LABEL,
]
train, val = REVIEWS[:10], REVIEWS[10:]

rows = []
for index, instruction in enumerate(CANDIDATES):
    rows.append((score(instruction, train), score(instruction, val), index))
    print(f"candidate {index}: train {rows[-1][0]:2}/10  val {rows[-1][1]}/6  words {len(instruction.split()):2}")

top_train = max(row[0] for row in rows)
tied = [row for row in rows if row[0] == top_train]
print("top train score:", top_train, "reached by candidates", [row[2] for row in tied])
winner = min(tied, key=lambda row: (len(CANDIDATES[row[2]]), row[2]))
print("tie broken by the shorter instruction -> candidate", winner[2], "val", winner[1], "/ 6")
```

Printed output:

```text
candidate 0: train  4/10  val 2/6  words 11
candidate 1: train  4/10  val 2/6  words 13
candidate 2: train  5/10  val 3/6  words 17
candidate 3: train  5/10  val 3/6  words 14
candidate 4: train  7/10  val 4/6  words 15
candidate 5: train  7/10  val 4/6  words 20
candidate 6: train  8/10  val 4/6  words 21
candidate 7: train  7/10  val 4/6  words 18
candidate 8: train  9/10  val 5/6  words 24
top train score: 9 reached by candidates [8]
tie broken by the shorter instruction -> candidate 8 val 5 / 6
```

Reading the output:

- The baseline is 4/10 on training and 2/6 on validation.
- Candidate 8 is 9/10 on training and 5/6 on validation. Here the winner on training also does well on held-out reviews.
- With 6 validation reviews, one review is 16.7 points. These numbers are for the idea only; they are far too few to trust.
- Only candidate 8 reaches 9, so no tie is broken here.
- The tie rule appears in the lab: when two candidates have the same score, the shorter instruction wins.

Line by line:

- `rows.append((train, val, index))` stores a tuple so that `max` and `min` can work on it.
- `min(tied, key=...)` sorts ties by instruction length, then by index, so the result is stable.
- This block names a tie rule even though no tie occurs at the top. The lab (below) shows ties.

### Stage 5: per-example scores and the Pareto frontier

Next we keep each candidate's result on every review, not only the total. This is the GEPA idea of Pareto selection, run on the same 16 reviews.

```python
REVIEWS = [
    ("Great battery life and a bright screen.", "positive", 2, 0, 0, 0),
    ("The zip broke after two days.", "negative", 0, 1, 0, 0),
    ("Love the camera, but the battery dies by noon.", "mixed", 1, 1, 0, 0),
    ("Fast delivery, and the blender works perfectly.", "positive", 1, 0, 1, 0),
    ("Terrible fit, although the courier was friendly.", "negative", 0, 1, 1, 0),
    ("The box arrived crushed, but the headphones sound superb.", "positive", 1, 0, 0, 1),
    ("Comfortable and sturdy, though the strap is stiff.", "mixed", 2, 1, 0, 0),
    ("Works as described, it is fine and does the job without any problems at all.", "positive", 1, 0, 0, 0),
    ("Awful sound and it overheats while charging every single time I use it.", "negative", 0, 2, 0, 0),
    ("Shipping was slow and the vacuum arrived broken and dead.", "negative", 0, 0, 0, 3),
    ("Lovely lamp, quick delivery.", "positive", 1, 0, 1, 0),
    ("Poor stitching, though shipping was quick.", "negative", 0, 1, 1, 0),
    ("Great price but the zip failed within a week.", "mixed", 1, 1, 0, 0),
    ("Loud and slow, a waste of money.", "negative", 0, 2, 0, 0),
    ("Packaging was ugly, but the keyboard is a joy to type on.", "positive", 1, 0, 0, 1),
    ("The courier left it outside and now the speaker will not power on at all.", "negative", 0, 0, 0, 2),
]


def stand_in(instruction, review):
    text, gold, good, bad, off_good, off_bad = review
    rules = instruction.lower()
    if "irrelevant" in rules:
        off_good = off_bad = 0
    good += off_good
    bad += off_bad
    if "mixed" in rules and good > 0 and bad > 0:
        label = "mixed"
    else:
        label = "positive" if good >= bad else "negative"
    if "only the label" not in rules and len(text.split()) >= 10:
        return f"The sentiment is {label}."
    return label


def score(instruction, data):
    return sum(stand_in(instruction, r).strip().lower() == r[1] for r in data)


BASE = "Classify the sentiment of this customer review as Positive or Negative."
MIXED = " Distinguish positive, negative and mixed sentiment."
IRRELEVANT = " Ignore irrelevant details."
LABEL = " Return only the label."


CANDIDATES = [
    BASE,
    BASE + " Be careful.",
    BASE + MIXED,
    BASE + IRRELEVANT,
    BASE + LABEL,
    BASE + MIXED + IRRELEVANT,
    BASE + MIXED + LABEL,
    BASE + IRRELEVANT + LABEL,
    BASE + MIXED + IRRELEVANT + LABEL,
]

matrix = [
    [int(stand_in(c, r).strip().lower() == r[1]) for r in REVIEWS] for c in CANDIDATES
]
for index, row in enumerate(matrix):
    print(f"candidate {index}: {''.join(str(v) for v in row)}  total {sum(row)}")

best_on = []
for k in range(len(REVIEWS)):
    top = max(row[k] for row in matrix)
    best_on.append({i for i, row in enumerate(matrix) if row[k] == top})

alive = set().union(*best_on)
changed = True
while changed:
    changed = False
    for i in sorted(alive):
        mine = {k for k in range(len(REVIEWS)) if i in best_on[k]}
        for j in alive - {i}:
            theirs = {k for k in range(len(REVIEWS)) if j in best_on[k]}
            if mine < theirs or (mine == theirs and j < i):
                alive.discard(i)
                changed = True
                break
        if changed:
            break

frequency = {i: sum(i in best_on[k] for k in range(len(REVIEWS))) for i in sorted(alive)}
total = sum(frequency.values())
print("kept on the front:", sorted(alive))
for i, f in frequency.items():
    print(f"candidate {i}: best on {f} reviews, chosen to mutate with probability {f}/{total} = {f / total:.3f}")
```

Printed output:

```text
candidate 0: 1101010000100100  total 6
candidate 1: 1101010000100100  total 6
candidate 2: 1111001000101100  total 8
candidate 3: 1101110000110100  total 8
candidate 4: 1101010111100111  total 11
candidate 5: 1111111000111100  total 11
candidate 6: 1111001111101101  total 12
candidate 7: 1101110110110110  total 11
candidate 8: 1111111110111110  total 14
kept on the front: [4, 6, 8]
candidate 4: best on 11 reviews, chosen to mutate with probability 11/37 = 0.297
candidate 6: best on 12 reviews, chosen to mutate with probability 12/37 = 0.324
candidate 8: best on 14 reviews, chosen to mutate with probability 14/37 = 0.378
```

Reading the output:

- Each row is a candidate. Each digit is one review: 1 for right, 0 for wrong.
- Candidate 8 has the best total, 14. But its row has two zeros at reviews 10 and 16.
- Candidates 4 and 6 get those two right. They are not dominated, because each is best on a review that candidate 8 misses.
- So the front keeps 4, 6 and 8, and drops 0, 1, 2, 3, 5 and 7.
- Why do 4 and 6 get review 10 right? Review 10 is "Shipping was slow and the vacuum arrived broken and dead." Its only bad cues sit in a sentence about delivery. The `irrelevant` clause throws those cues away, so candidate 8 sees no cue at all and guesses `positive`.
- This is a real trade-off in the data: ignoring irrelevant details helps on reviews 5 and 12 and hurts on reviews 10 and 16.
- The sampling weights follow the paper's rule: a candidate is chosen to mutate in proportion to the number of reviews it is best on. Here that is 11, 12 and 14 out of 37, or 0.297, 0.324 and 0.378.

Line by line:

- `best_on[k]` is the set of candidates that achieve the top score on review `k`. Ties all count.
- The `while changed` loop removes a candidate whose best-on set is strictly inside another candidate's set. This is my reading of "dominated" in the paper's Algorithm 2, which does not spell out the test.
- `frequency` counts how many reviews a surviving candidate is best on.

### Stage 6: an OPRO-style loop with a meta-prompt

Now we replace "try every candidate" with a loop. A stand-in optimiser looks at the failures of the best instruction so far and adds the clause that would fix the most of them. The history of instructions and scores is printed worst to best, as in an OPRO meta-prompt.

```python
REVIEWS = [
    ("Great battery life and a bright screen.", "positive", 2, 0, 0, 0),
    ("The zip broke after two days.", "negative", 0, 1, 0, 0),
    ("Love the camera, but the battery dies by noon.", "mixed", 1, 1, 0, 0),
    ("Fast delivery, and the blender works perfectly.", "positive", 1, 0, 1, 0),
    ("Terrible fit, although the courier was friendly.", "negative", 0, 1, 1, 0),
    ("The box arrived crushed, but the headphones sound superb.", "positive", 1, 0, 0, 1),
    ("Comfortable and sturdy, though the strap is stiff.", "mixed", 2, 1, 0, 0),
    ("Works as described, it is fine and does the job without any problems at all.", "positive", 1, 0, 0, 0),
    ("Awful sound and it overheats while charging every single time I use it.", "negative", 0, 2, 0, 0),
    ("Shipping was slow and the vacuum arrived broken and dead.", "negative", 0, 0, 0, 3),
    ("Lovely lamp, quick delivery.", "positive", 1, 0, 1, 0),
    ("Poor stitching, though shipping was quick.", "negative", 0, 1, 1, 0),
    ("Great price but the zip failed within a week.", "mixed", 1, 1, 0, 0),
    ("Loud and slow, a waste of money.", "negative", 0, 2, 0, 0),
    ("Packaging was ugly, but the keyboard is a joy to type on.", "positive", 1, 0, 0, 1),
    ("The courier left it outside and now the speaker will not power on at all.", "negative", 0, 0, 0, 2),
]


def stand_in(instruction, review):
    text, gold, good, bad, off_good, off_bad = review
    rules = instruction.lower()
    if "irrelevant" in rules:
        off_good = off_bad = 0
    good += off_good
    bad += off_bad
    if "mixed" in rules and good > 0 and bad > 0:
        label = "mixed"
    else:
        label = "positive" if good >= bad else "negative"
    if "only the label" not in rules and len(text.split()) >= 10:
        return f"The sentiment is {label}."
    return label


def score(instruction, data):
    return sum(stand_in(instruction, r).strip().lower() == r[1] for r in data)


BASE = "Classify the sentiment of this customer review as Positive or Negative."
MIXED = " Distinguish positive, negative and mixed sentiment."
IRRELEVANT = " Ignore irrelevant details."
LABEL = " Return only the label."


CLAUSES = {"label": LABEL, "mixed": MIXED, "irrelevant": IRRELEVANT}
train, val = REVIEWS[:10], REVIEWS[10:]


def failure_causes(instruction, review):
    text, gold, good, bad, off_good, off_bad = review
    answer = stand_in(instruction, review)
    if answer.strip().lower() == gold:
        return []
    causes = []
    if answer.startswith("The sentiment is"):
        causes.append("label")
    if gold == "mixed":
        causes.append("mixed")
    if off_good + off_bad > 0:
        causes.append("irrelevant")
    return causes


def propose(instruction, data):
    counts = {name: 0 for name in CLAUSES}
    for review in data:
        for cause in failure_causes(instruction, review):
            counts[cause] += 1
    open_causes = [(n, name) for name, n in counts.items() if n and CLAUSES[name] not in instruction]
    if not open_causes:
        return None
    return instruction + CLAUSES[max(open_causes)[1]]


history = [(score(BASE, train), BASE)]
for round_number in range(1, 6):
    best_value, best_text = max(history, key=lambda h: (h[0], -len(h[1])))
    candidate = propose(best_text, train)
    if candidate is None:
        print("round", round_number, "- the stand-in optimiser has no new idea; stop")
        break
    history.append((score(candidate, train), candidate))
    print(f"round {round_number}: best so far {best_value}/10 -> tried {history[-1][0]}/10 with +{candidate[len(best_text):].strip()}")

print("\nmeta-prompt tail, worst to best:")
for value, text in sorted(history)[-3:]:
    print(f"  score {value / len(train) * 100:3.0f}: {text[len(BASE):].strip() or '(baseline)'}")
final = max(history, key=lambda h: h[0])[1]
print("\nfinal instruction scores", score(final, train), "/10 on train and", score(final, val), "/6 on val")
```

Printed output:

```text
round 1: best so far 4/10 -> tried 7/10 with +Return only the label.
round 2: best so far 7/10 -> tried 8/10 with +Distinguish positive, negative and mixed sentiment.
round 3: best so far 8/10 -> tried 9/10 with +Ignore irrelevant details.
round 4 - the stand-in optimiser has no new idea; stop

meta-prompt tail, worst to best:
  score  70: Return only the label.
  score  80: Return only the label. Distinguish positive, negative and mixed sentiment.
  score  90: Return only the label. Distinguish positive, negative and mixed sentiment. Ignore irrelevant details.

final instruction scores 9 /10 on train and 5 /6 on val
```

Reading the output:

- The loop started at 4/10 and reached 9/10 in three rounds, with four evaluations in all: the baseline and three candidates.
- Stage 3 evaluated 9 candidates for the same result. A loop that reads failures saves evaluations.
- The tail of the history shows 70, 80, 90 in ascending order. The best instruction is last, which is the order the paper uses.
- Round 4 stops because no failure cause is left that is not already addressed.
- The final instruction has the same three clauses as candidate 8 from stage 3, in a different order. It scores 9/10 on training and 5/6 on validation, the same as candidate 8.

```mermaid
flowchart LR
    S0["Baseline<br/>4/10"] -->|"+ only the label"| S1["7/10"]
    S1 -->|"+ mixed"| S2["8/10"]
    S2 -->|"+ irrelevant"| S3["9/10"]
    S3 -->|"no new idea"| E["Stop"]
```

- Caption: the three rounds of stage 6, each adding the clause for the most common open failure.

Line by line:

- `failure_causes` labels each wrong answer with the clause that would fix it. This plays the part of the optimiser LLM reading the errors.
- `propose` counts the causes and adds the most frequent clause that is not already in the instruction. A real optimiser writes new text; this one only picks from three clauses.
- `max(history, key=(score, -len))` keeps the best score, and with a tie the shorter text.
- `sorted(history)[-3:]` prints the three best entries in ascending order of score.

### Stage 7: the same search with real DSPy objects

Finally we run a real DSPy program. The signature, `dspy.Predict`, `with_instructions` and `dspy.Evaluate` are DSPy's own. The model behind them is the stand-in, wrapped as a DSPy language model.

```python
REVIEWS = [
    ("Great battery life and a bright screen.", "positive", 2, 0, 0, 0),
    ("The zip broke after two days.", "negative", 0, 1, 0, 0),
    ("Love the camera, but the battery dies by noon.", "mixed", 1, 1, 0, 0),
    ("Fast delivery, and the blender works perfectly.", "positive", 1, 0, 1, 0),
    ("Terrible fit, although the courier was friendly.", "negative", 0, 1, 1, 0),
    ("The box arrived crushed, but the headphones sound superb.", "positive", 1, 0, 0, 1),
    ("Comfortable and sturdy, though the strap is stiff.", "mixed", 2, 1, 0, 0),
    ("Works as described, it is fine and does the job without any problems at all.", "positive", 1, 0, 0, 0),
    ("Awful sound and it overheats while charging every single time I use it.", "negative", 0, 2, 0, 0),
    ("Shipping was slow and the vacuum arrived broken and dead.", "negative", 0, 0, 0, 3),
    ("Lovely lamp, quick delivery.", "positive", 1, 0, 1, 0),
    ("Poor stitching, though shipping was quick.", "negative", 0, 1, 1, 0),
    ("Great price but the zip failed within a week.", "mixed", 1, 1, 0, 0),
    ("Loud and slow, a waste of money.", "negative", 0, 2, 0, 0),
    ("Packaging was ugly, but the keyboard is a joy to type on.", "positive", 1, 0, 0, 1),
    ("The courier left it outside and now the speaker will not power on at all.", "negative", 0, 0, 0, 2),
]


def stand_in(instruction, review):
    text, gold, good, bad, off_good, off_bad = review
    rules = instruction.lower()
    if "irrelevant" in rules:
        off_good = off_bad = 0
    good += off_good
    bad += off_bad
    if "mixed" in rules and good > 0 and bad > 0:
        label = "mixed"
    else:
        label = "positive" if good >= bad else "negative"
    if "only the label" not in rules and len(text.split()) >= 10:
        return f"The sentiment is {label}."
    return label


def score(instruction, data):
    return sum(stand_in(instruction, r).strip().lower() == r[1] for r in data)


BASE = "Classify the sentiment of this customer review as Positive or Negative."
MIXED = " Distinguish positive, negative and mixed sentiment."
IRRELEVANT = " Ignore irrelevant details."
LABEL = " Return only the label."


import re

import dspy
from dspy.clients.engines.dummy_engine import DummyEngine
from dspy.lm15 import Message, Response, TextPart, Usage
from dspy.utils import DummyLM

BY_TEXT = {r[0]: r for r in REVIEWS}


class RuleEngine(DummyEngine):
    def _complete_messages(self, messages):
        instruction = messages[0]["content"].split("your objective is:")[1].strip()
        review_text = re.search(r"<review>\n(.*?)\n</review>", messages[-1]["content"], re.S).group(1)
        answer = stand_in(instruction, BY_TEXT[review_text])
        text = self.owner._format_answer_fields({"label": answer})
        return Response(id=None, model="stand-in", message=Message.assistant([TextPart(text)]),
                        finish_reason="stop", usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0))


class StandInLM(DummyLM):
    def __init__(self):
        super().__init__([])
        self._engine_spec = RuleEngine(self)

    def copy(self, **kwargs):
        clone = super().copy(**kwargs)
        clone._engine_spec = RuleEngine(clone)
        return clone


class SentimentSignature(dspy.Signature):
    """Classify the sentiment of this customer review as Positive or Negative."""

    review: str = dspy.InputField(desc="customer review")
    label: str = dspy.OutputField(desc="positive | negative | mixed")


dspy.configure(lm=StandInLM())
baseline = dspy.Predict(SentimentSignature)
optimised = baseline.deepcopy()
optimised.signature = optimised.signature.with_instructions(BASE + MIXED + IRRELEVANT + LABEL)


def exact_match(example, prediction, trace=None):
    return int(prediction.label.strip().lower() == example.label)


def make(rows):
    return [dspy.Example(review=r[0], label=r[1]).with_inputs("review") for r in rows]


for name, rows in (("train", REVIEWS[:10]), ("val", REVIEWS[10:])):
    evaluate = dspy.Evaluate(devset=make(rows), metric=exact_match, num_threads=1, display_progress=False, display_table=0)
    print(f"{name:5} baseline {evaluate(baseline).score:5.1f}   optimised {evaluate(optimised).score:5.1f}")

optimised(review=REVIEWS[9][0])
print(dspy.settings.lm.history[-1]["messages"][0]["content"].split("your objective is:")[1].strip())
```

Printed output:

```text
train baseline  40.0   optimised  90.0
val   baseline  33.3   optimised  83.3
Classify the sentiment of this customer review as Positive or Negative. Distinguish positive, negative and mixed sentiment. Ignore irrelevant details. Return only the label.
```

Reading the output:

- On training, the baseline program scores 40.0 and the optimised program 90.0.
- On validation, 33.3 against 83.3. These match stage 4 (4/10, 9/10, 2/6, 5/6) exactly, because the same stand-in answers.
- The last line is the instruction that DSPy placed in the system message. It is the baseline instruction with the three clauses.
- DSPy writes its progress lines such as `Average Metric` to the log, which this block does not print.

Line by line:

- The class docstring of `SentimentSignature` is the instruction. DSPy reads it as the task description.
- `dspy.Predict(SentimentSignature)` is the simplest module: one call, no reasoning step.
- `optimised.signature.with_instructions(...)` replaces the instruction and keeps everything else. That one line is what an optimiser does to a program: only the text changes.
- `RuleEngine` and `StandInLM` are plumbing. They hand the instruction in DSPy's system message and the review text to `stand_in`, and return the answer in DSPy's output format. A real run replaces them with `dspy.LM(...)`.
- `exact_match` is the metric: 1 if the label matches, 0 otherwise.
- `dspy.Evaluate(...)` runs the metric over a list of examples and returns a score in percent.
- Left out here: a real LM needs an API key and network. The notebook's own cells for that are in the [next chapter](/docs/bits/conversational-ai/webinar/web1/dspy-baseline).

## Lab: search over candidate instructions

<BitsPromptSearchLab />

What each control does:

- **score on.** Chooses which reviews score the candidates: the 10 training reviews, the 6 validation reviews or all 16.
- **candidates tried.** Sets how many of the 9 candidates the search is allowed to try, in the order of stage 3. This is the budget.
- **Play, Step, Reset.** Play and Step replay the search one candidate at a time and show the best so far. Reset shows the full result.
- **Bars.** The wide bar is the score on the chosen set. The thin bar under it is the score on the other set. The green bar is the kept candidate.
- **show data.** Gives the same numbers as a table.
- The defaults (training, 9 candidates) keep candidate 8 with 9/10 and show 5/6 on validation. That is stage 4 exactly.

Try it yourself:

1. Set **candidates tried** to 2 and score on training.
   - You see candidates 0 and 1 both at 4/10. The kept one is the baseline, because the tie goes to the shorter instruction.
   - Why: "Be careful." changes no answer, as stage 3 showed.
2. Set **candidates tried** to 4, then to 6, on training.
   - At 4 the kept candidate is 3, "+ irrelevant", with 5/10. It ties with candidate 2 and wins on length, 14 words against 17. It scores 3/6 on validation.
   - At 6 the kept candidate is 4, "+ label only", with 7/10. It ties with candidate 5 at 7/10 and wins on length, 15 words against 20. It scores 4/6 on validation.
   - Why: a clause that fixes a named failure moves the score, and longer is not better.
3. Set **score on** to validation with 9 candidates, then to all 16 with 7 and then 9.
   - On validation, candidate 8 is kept at 5/6 and scores 9/10 on training.
   - On all 16 with 7 candidates, candidate 6 is kept at 12/16. With 9 it is candidate 8 at 14/16.
   - Why: the last two candidates add `irrelevant`. It repairs reviews 5, 6, 12 and 15 and breaks reviews 10 and 16.

## Common mistakes

1. **Scoring on the data you tuned on.**
   - Why it feels right: the number goes up, so the prompt must be good.
   - Instead: keep a validation set for choosing and a test set for the final number. Stage 4 shows the split.
2. **Judging a candidate by its average only.**
   - Why it feels right: one number is easy to compare.
   - Instead: look at which examples got worse. Stage 3 shows a clause that fixed 3 reviews and broke 1.
3. **Expecting a gain every time.**
   - Why it feels right: the illustrated example goes from 65% to 89%.
   - Instead: treat that as an illustration. The gain depends on the data, the model, the metric and your reaction to the results.
4. **Adding vague words.**
   - Why it feels right: "be careful" sounds like it should help.
   - Instead: write a clause for a failure you can name. In stage 3 "be careful" changed nothing.
5. **Using GEPA on a task with a slow evaluator or a clear solution.**
   - Why it feels right: it is the newest and strongest tool.
   - Instead: use the "when not to use" table. Start with chain of thought and few-shot examples, or `BootstrapFewShot`.

## Practice questions

:::note Added for this site
The webinar had no quiz. These questions are written for the site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Name the three ingredients of automatic prompt optimisation.</summary>

- A training data set with inputs and expected outputs.
- A metric that scores a prediction.
- An optimisation procedure that explores different instructions.
- Without a metric the loop cannot tell a better prompt from a worse one.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> In the hand example, the baseline answers reviews 1 to 3. What is the score and which review is wrong?</summary>

- Review 1 and review 2 are right, review 3 is wrong.
- The score is 2/3 = 0.667.
- Review 3 is `mixed`, but the baseline has only two labels and breaks a tie towards `positive`.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> In stage 3, "Be careful." scored exactly 6/16, the same as the baseline. What does that say about the illustrated step from 65% to 67%?</summary>

- A clause that names no failure does not change any answer in this stand-in.
- The illustration shows a 2-point gain from "Be careful" and a 22-point gain from the reflection step.
- Both point the same way: text aimed at an observed failure matters more than a general nudge.
- A real LLM is noisier than the stand-in, so a small real gain from "be careful" is possible. This stand-in cannot show it.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Why does the lab use a separate reflection LM instead of the task LM?</summary>

- The model that does the classification and the model that reasons about how to improve the instruction need not be the same.
- Using the same model is allowed, but using two lets the reflection model be a stronger or different one.
- The reflection model is called only when an instruction is rewritten, so it is called far less often than the task model.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Candidate 8 has the best total on 16 reviews. Why does the Pareto step also keep candidates 4 and 6?</summary>

- Candidate 8 misses reviews 10 and 16. Candidates 4 and 6 answer both.
- Neither 4 nor 6 is beaten on every review, so neither is dominated.
- A later mutation of 4 or 6 may keep their strength and add 8's. Dropping them would lose that route.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> The `mixed` clause alone lost review 6. Explain why, and which other clause repairs it.</summary>

- Review 6 has one good product cue and one bad cue about a crushed box.
- With `mixed` allowed, one cue of each side reads as `mixed`, and the gold label is `positive`.
- The `irrelevant` clause drops the crushed-box cue. Candidate 5 (`mixed` plus `irrelevant`) gained 5 reviews and lost none.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> OPRO lists past instructions in ascending order of score. Give one reason that order could help the optimiser LLM.</summary>

- The best instruction is then closest to the end of the prompt, where a model may weigh it most. This is a plausible reason, not a measured one.
- The paper's stated reason is that the trajectory helps the LLM see what the high scorers have in common, and build on them.
- It also keeps the prompt short, because only the best instructions are kept.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> You have 1,000 examples, a paid model and 20 seconds per evaluation. Compare the cost of stage 3's method and stage 6's method.</summary>

- Stage 3 tries all 9 candidates: 9 evaluations. Stage 6 needs 4.
- Over 1,000 examples that is 9,000 model calls against 4,000, so 5,000 fewer calls for the same final instruction here.
- A slow evaluator multiplies the gap. This is why the advice is to optimise the evaluator or use fewer trials when evaluation is slow.
- The real saving depends on how many candidates a real optimiser tries, so measure it.

</details>

## Go deeper

All opened on 1 December 2026.

- Agrawal et al., "GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning", arXiv 2507.19457 (submitted 25 July 2025, revised 14 February 2026; ICLR 2026). Algorithm 1 and 2 are the loop and the Pareto selection used above.
- Yang et al., "Large Language Models as Optimizers", arXiv 2309.03409 (7 September 2023). The meta-prompt design and the ascending-score trajectory are in section 2.
- Yuksekgonul et al., "TextGrad: Automatic Differentiation via Text", arXiv 2406.07496 (11 June 2024). The Textual Gradient Descent step is the analogue of the gradient update.
- DSPy documentation, "GEPA overview" and "GEPA getting started" on dspy.ai. They describe the metric with feedback, the reflection LM and the Pareto frontier.
- Dropbox Engineering, post on optimising the Dash relevance judge with DSPy (17 March 2026).
- Not opened: the other references on the course slides.

## Check yourself

- I can say why hand-tuning a prompt does not scale beyond a few examples.
- I can name the three ingredients of APO and explain each in one sentence.
- I can describe the OPRO loop and the GEPA loop, and say what each does with failures.
- I can read a score table, tell gains from regressions, and say which candidate to keep.
- I can say why a Pareto frontier keeps a candidate that is not the best on average.
- I can pick a technique for a task and say when not to use GEPA.

## Where to go next

- Next: [DSPy signature, baseline and metric](/docs/bits/conversational-ai/webinar/web1/dspy-baseline), where the notebook sets up the models, the data and the baseline score.
- Then: [GEPA, feedback and error analysis](/docs/bits/conversational-ai/webinar/web1/gepa), the optimiser run and its comparison.
- Related: [Prompting techniques](/docs/bits/conversational-ai/session-2/prompting-techniques) for the hand-written side, and [Structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs) for fixed label sets.
- Back to the [webinars overview](/docs/bits/conversational-ai/webinar/overview).
