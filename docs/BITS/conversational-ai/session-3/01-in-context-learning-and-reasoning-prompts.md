---
id: bits-conv-s3-reasoning-prompts
title: "In-context learning and reasoning prompts"
sidebar_label: "1 · Reasoning prompts"
sidebar_position: 1
slug: /bits/conversational-ai/session-3/reasoning-prompts
description: "Zero-, one- and few-shot prompts, chain-of-thought, zero-shot chain-of-thought, tree-of-thought with the Game of 24, automatic prompt engineering and how to choose a technique."
tags: [bits, conversational-ai, prompting]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Showing the model examples, and making it reason step by step or along several paths, lets one frozen model solve harder tasks, at a cost in tokens that you choose on purpose.

:::note Source and status
This chapter follows class meeting 3 (14 Nov 2026) and the Lecture 3 slides, from the recap of prompt structure to the table for choosing a technique. Everything the class covered is here in the class order. Pieces marked `Added for this site` go beyond the class. Every Python block was run for this site with Python 3 and numpy 2.5.5. The figures quoted from papers (74 per cent, 18 to 57 per cent, 24 of 24 tasks) are repeated from the course material and were not re-checked against the papers.
:::

:::tip Before you start
- You should know what a prompt is and how a model picks the next token: see [Prompting techniques](/docs/bits/conversational-ai/session-2/prompting-techniques) and [Generation, training and limits](/docs/bits/conversational-ai/session-2/generation-training-and-limits).
- You should know that everything in a prompt costs tokens: see [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows).
- Reading time about 50 minutes, plus 5 minutes to run the five code blocks.
- After this chapter you can write zero-, one- and few-shot prompts, add step-by-step reasoning, explain tree-of-thought with the Game of 24 by hand, explain automatic prompt engineering, and pick a technique for a task by cost and complexity.
:::

## In 30 seconds

Imagine a new colleague. You can tell them what to do, or you can show them one finished example, or three. The more you show, the less they guess. For a hard sum, you also ask them to write their working, because people who skip the working make slips. That is in-context learning and chain-of-thought. For a puzzle with many possible routes, you ask them to try several routes and drop the dead ends: that is tree-of-thought. Every example and every written step costs tokens, so you spend them only where the task needs them.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| In-context learning | Teaching the model inside the prompt, with no weight change | Three labelled reviews before the real one |
| Zero-shot, one-shot, few-shot | A prompt with no, one, or several worked examples | Classify "I think the food was OK" with 0, 1 or 3 examples |
| Chain-of-thought (CoT) | Asking for the intermediate steps before the answer | "23 - 20 = 3, then 3 + 6 = 9" |
| Tree-of-thought (ToT) | Exploring several reasoning paths, rating and pruning them | Three approaches to a scheduling problem |
| Pruning | Dropping a branch that cannot lead to a solution | {10, 13, 13} cannot make 24 |
| BFS and DFS | Breadth-first search (a whole level first) and depth-first search (one branch to the end) | Try every first move, or follow one move to the end |
| APE | Automatic prompt engineer: a model writes and scores candidate prompts | 10 to 50 candidates, best accuracy wins |
| Meta-prompt | A prompt that tells one model how to write prompts for another | "You are an expert prompt engineer ..." |

## Where this chapter sits

The model foundations part covers the transformer, what pre-training does, why fine-tuning is needed and the limits of models. Prompt engineering then starts with the basic prompt, the instruction prompt and the structure framework. What remains of that part is:

- in-context learning in full (zero-, one- and few-shot);
- chain-of-thought, tree-of-thought and the automatic prompt engineer;
- response control and structured outputs, in the [next chapter](/docs/bits/conversational-ai/session-3/structured-outputs);
- conversational design patterns, in a [later chapter](/docs/bits/conversational-ai/session-3/conversational-design-patterns).

## Recap: basic and instruction prompts

- **A basic prompt has no instruction.** "The sky is" is a query, and the query itself is the prompt.
- **The model completes it.** An LLM is built to predict the next word in the sequence, so "The sky is" becomes "The sky is blue."
- **An instruction prompt** says, for example, "classify the text into negative or positive". We want the sentiment of a paragraph or a sentence, so there is an instruction and there is data. That is instruction-based prompting.

## Recap: the prompt structure framework

- **You rarely see the framework**, because it works behind the screen. When you build a chatbot on an LLM, you define how the model should act.
- **What you can set**
  - A persona ("you are a researcher").
  - The style and tone: a funny text, a text for a kid, a text for a doctor.
  - The language level and the clarity.
  - The fallback: what to do when the model does not know the answer.
- **System prompt or user prompt.** In the instruction example the user gives both the instruction and the data. That is the user prompt, and the user can set these things there. When you talk to an existing chatbot, the system side can set them in the background too. Even in Claude, ChatGPT or Gemini you can give the chatbot a persona. Error handling is generally set on the system side.

### The financial analyst example

- **Priming (persona):** "You are a financial analyst specializing in summarizing quarterly earnings reports for technology companies." This could be a system prompt.
- **Style and tone:** the analyst's report goes to non-financial people in the other parts of the organisation. So use clear, concise language, avoid financial jargon, explain concepts to a non-expert and keep a formal, objective tone. Style and tone can also sit in a user prompt, as when you ask ChatGPT for a story for a five-year-old.
- **Error handling:** if a request is unrelated to quarterly earnings reports, tell the model how to answer: politely decline and say it is outside your expertise.
- **Output format:** bullets, a paragraph or point by point. Here: "Format your answer as: Summary: your response."
- **Content:** the user asks, "Can you summarize the main points of Apple's Q3 earnings report and explain its significance?"

```mermaid
flowchart LR
    P["Priming<br/>financial analyst"] --> F["Final prompt"]
    T["Style and tone<br/>plain, formal"] --> F
    E["Error handling<br/>decline politely"] --> F
    O["Output format<br/>Summary: ..."] --> F
    C["Content<br/>user question"] --> F
    F --> L["LLM"]
    L --> R["Summary for a<br/>non-expert reader"]
```

The five parts are joined into one prompt. The first teaching of this framework is in [Prompting techniques](/docs/bits/conversational-ai/session-2/prompting-techniques).

## In-context learning

- **Why "in context".** The model has a context window, and we specify the instructions inside it. Whether the prompt is zero-shot, one-shot or few-shot, the examples sit in the context window. Nothing in the model changes.
- **The phrase to remember: actions speak louder than words.** Rather than only instructing, give an example.
- **Zero-shot.** The instruction is "Classify the text into neutral, negative or positive." The data is "I think the food was OK." We instruct the model to give the answer, and we constrain it to one of three labels. A zero-shot prompt is the same thing as instruction-based prompting.
- **Few-shot.** Add a couple of examples first, like a model question paper with solutions: this is a query and this should be the answer, another query and its answer, and so on. Then give the real query, "I think the food was OK", and the model predicts the sentiment.
- **One-shot.** If you give only one example, it is a one-shot prompt. Prompting with more than one example is few-shot.
- **The purpose** of all this is to help the model understand the task and answer it.

<Infographic src="/img/bits-conv/s2-prompting-shots.png" alt="Zero-shot, one-shot and few-shot prompts for classifying the sentiment of 'I think the food was okay.'" caption="Left column: zero-shot above, one-shot below. Right column: few-shot with three labelled examples. All three end with the same unlabelled text." />

### Code you can run: build the three prompts

We build the three prompts for the sentiment task from one function, so that the only difference between them is the number of examples. We also count words, as a rough stand-in for tokens, because every example costs context.

```python
instruction = "Classify the text into neutral, negative or positive."
query = "Text: I think the food was OK.\nSentiment:"
examples = [
    ("It was alright.", "neutral"),
    ("It was great.", "positive"),
    ("It was horrible.", "negative"),
]


def build(shots):
    parts = [instruction]
    for text, label in shots:
        parts.append(f"Text: {text}\nSentiment: {label}")
    parts.append(query)
    return "\n\n".join(parts)


for name, shots in [("zero-shot", []), ("one-shot", examples[:1]), ("few-shot", examples)]:
    prompt = build(shots)
    print(f"{name}: {len(shots)} examples, {len(prompt.split())} words")
print()
print(build(examples))
```

**Reading the output.** The prompts hold 16, 22 and 34 words. Each labelled example adds six words here, and real examples are longer, so the cost grows with every example you add. The printed few-shot prompt ends with `Sentiment:` and nothing after it, which is the slot the model fills. A wrong version would put the label for the real text in the prompt, which gives the answer away.

**Line by line.**

- `build(shots)` takes any list of examples, so zero-shot is just an empty list.
- `"\n\n".join(parts)` separates the instruction, each example and the query with a blank line, so the model sees clear blocks.
- `prompt.split()` counts words, not tokens. Real tokenisers split differently, so treat it as a rough size only.

:::note Correction
"Zero-shot prompting" and "instruction-based prompting" are two names for the same thing: an instruction with no examples.
:::

## Reasoning prompts: why chain-of-thought

- **The next aim is to make the LLM a reasoning model.** A reasoning model understands, interprets and thinks, so it produces reasons before answering, before it generates the response.
- **Making the model think first is called chain-of-thought prompting.** There is a base for it in the ReAct framework, and ReAct is a base for AI agents.
- **The idiom: think before you speak.** Do not give the answer directly.
- **Reasoning is a core component of human intelligence.** It is often compared to the emergent behaviour of LLMs, which often resembles reasoning.
- **Chain-of-thought improves performance on tasks whose answer needs several reasoning steps.** Examples are arithmetic, logic, symbolic reasoning and common-sense reasoning.
- **In simple terms:** instead of asking the model only for the final answer, we encourage it to work through the problem step by step. In maths, teachers give step marks. We want the model to work step by step, not to give the answer directly.
- **Technically,** CoT prompting gives the model a sequence of intermediate reasoning steps. This helps it break a complex problem into smaller operations. A model that jumps straight to the answer misses steps, and the steps reduce that kind of error.

:::note Correction
The technique is called chain-of-thought prompting, not "chain of prompting". It is about reasoning steps inside one answer, not about chaining separate prompts.
:::

### Standard prompting against chain-of-thought prompting

- **Standard prompting.** The example is: "Roger has five tennis balls. He buys two more cans of tennis balls. Each can has three tennis balls. How many tennis balls does he have now?" The example answer is "The answer is 11."
- **This is one-shot prompting.** We give one model question and answer, with plain instruction prompting, and we make the model answer directly.
- **The new question needs step-by-step reasoning:** "The cafeteria had 23 apples. If they used 20 to make lunch and bought 6 more, how many apples do they have?" The model's output was 27, which is wrong.
- **The right working.** The cafeteria had 23 and used 20, so 23 minus 20 is 3. Then it bought 6 more, so add 6 and you get 9. Step 1 is 23 minus 20, giving 3. Step 2 is adding 6, giving 9.
- **The CoT prompt gives the steps inside the example.** Roger had 5 balls. Two cans of three tennis balls each is 6. The original was 5, and 5 plus 6 is 11. So the answer is 11.
- **We insist that the model shows the step procedure before the answer.** Now the model works through the cafeteria question the same way. We are pulling out the reasoning capability of the model.

<Infographic src="/img/bits-conv/s2-prompting-cot.png" alt="Standard prompting gives the answer 27, which is wrong; chain-of-thought prompting shows the working and gives 9" caption="Left: the standard prompt and its wrong answer 27. Right: the same question with a worked example, answered correctly as 9." />

```mermaid
flowchart LR
    subgraph STD["Standard prompting"]
        direction LR
        Q1["Example:<br/>question and answer 11"] --> M1["LLM"]
        M1 --> W["Answer 27<br/>(wrong)"]
    end
    subgraph COT["Chain-of-thought prompting"]
        direction LR
        Q2["Example: question,<br/>steps and answer 11"] --> M2["LLM"]
        M2 --> S1["23 - 20 = 3"]
        S1 --> S2["3 + 6 = 9"]
        S2 --> R["Answer 9<br/>(right)"]
    end
```

The same cafeteria question, with and without worked steps in the example.

### Code you can run: the two worked examples

First we check the arithmetic of both examples, so that the steps in the prompt are right before a model ever sees them.

```python
roger_start, cans, per_can = 5, 2, 3
bought = cans * per_can
print("Roger: 2 cans of 3 =", bought, "| 5 +", bought, "=", roger_start + bought)

apples, used, bought_more = 23, 20, 6
step1 = apples - used
step2 = step1 + bought_more
print("Cafeteria step 1: 23 - 20 =", step1)
print("Cafeteria step 2:", step1, "+ 6 =", step2)
print("model answer 27 equals the correct", step2, "?", 27 == step2)
```

**Reading the output.** Roger ends with 11, matching the example answer. The cafeteria ends with 9, so the model answer 27 is wrong, and it is wrong by 18. A model that skips the steps has no place to catch that.

**Line by line.** `step2` reuses `step1`, which is exactly what a chain does: each step feeds the next.

## Where chain-of-thought came from, and zero-shot chain-of-thought

- **It is very popular.** It was developed by Wei et al. in 2022, and there is an amplified version called zero-shot chain-of-thought.
- **The standard CoT prompt above is one-shot:** one question with one reasoning example, then the real question.
- **What that showed:** LLMs are already good reasoning models, and this paper demonstrated it.
- **Zero-shot CoT** comes next. We give the question, with no model question-and-answer pair at all. No examples are needed. We only add one statement: "Let's think step by step."
- **It primes the model** to write out its reasoning before the answer. This is also a paper (Kojima et al., 2022).
- **The claim:** they showed empirically that there is no need to go to few-shot or one-shot chain-of-thought, because zero-shot chain-of-thought already works well once you insist that the model thinks step by step.

:::note Correction
The paper showed that adding "Let's think step by step" to a plain zero-shot prompt improves reasoning a great deal, with no examples. It did not show that zero-shot CoT always beats few-shot CoT. Worked examples often still help, so test both on your task.
:::

<Infographic src="/img/bits-conv/s2-prompting-zero-shot-cot.png" alt="Zero-shot chain-of-thought: the question, then 'Let's think step-by-step', then a reasoning process ending in the answer 9" caption="Top to bottom: the instruction, the priming phrase, then the reasoning and the answer 9." />

```mermaid
flowchart LR
    Q["Question"] --> P["Add<br/>Let's think step by step"]
    P --> M["LLM"]
    M --> R["Writes its reasoning<br/>step by step"]
    R --> A["Final answer"]
```

Zero-shot CoT: one added sentence, no examples.

## Tree-of-thought: the idea

- **The next technique after chain-of-thought is tree-of-thought.** It extends CoT and is designed for complex problems where there may be several possible ways to reach a solution.
- **The question may be explored in multiple ways.** In the standard diagram there are only two branches at the first level. Dark and light green mark the thoughts that have been rated, so the feasible solution path stands out. Each node again has two branches, and it keeps going. So the answer is explored in different ways, with different approaches.
- **What the LLM does:**
  - it explores multiple reasoning paths;
  - it evaluates the intermediate thoughts, which are rated;
  - it prunes the weaker ones: a branch that does not lead to a result is dropped.
- **The search strategy** can be breadth-first search or depth-first search, as in algorithms courses.

:::note Added for this site
Breadth-first search expands every node at one level before moving down. Depth-first search follows one branch as far as it goes before backing up. For a tree with a rating at each node, you can also keep only the best few nodes per level.
:::

### Questions at this point

**A reader would ask: in the standard prompt we never gave steps, so what separates zero-shot, one-shot and CoT?**

- In the standard prompt we gave one question with its answer, and in the new question we did not insist on step by step. That is why the answer went wrong.
- In the CoT prompt we insist: get the answer through steps, do not give a direct answer.
- Zero-shot means only the instruction and then the data, and we ask the model to answer.
- One-shot means one example set, a text and its sentiment, followed by the query.
- In chain-of-thought prompting there is no need for one complete query and answer set. You only insist on one added line: "Let's think step by step."
- CoT can sit in the user prompt as well as the system prompt.

**A reader would ask: if the model makes a mistake in an intermediate step, does it affect the answer?**

- Yes, it does. A wrong step carries into every later step, so you have to keep control of it, for example by checking the steps.

**A reader would ask: in which situation do I use zero-shot, and when one-shot or few-shot?**

- It depends on the requirements. Everything is a token: the system prompt, the user prompt and every example you add.
- If the questions are simple and you do not want to spend tokens, go for zero-shot.
- If the questions are complicated, you need a particular type of answer and you can afford the time, there is no other approach, so go for few-shot prompting.
- So it is not one decision. Check whether you have the luxury of spending the tokens, and look at cost first. With an open-source model you run yourself, one-shot or few-shot is also fine.
- In short, depending on the complexity of the question, choose the kind of prompting on purpose.

### Chain against tree

- **CoT follows one road, one single chain.**
- **Tree-of-thought is a junction.** You arrive and there are several possible roads. You explore them one by one, compare them and choose the best.
- **A scheduling example.** An LLM is asked to solve a difficult scheduling problem. Instead of one reasoning path, a ToT can explore approach A (prioritise constraints), approach B (prioritise deadlines) and approach C (optimise overall cost). It evaluates the partial solutions, rejects the weak paths and keeps developing the promising one.
- **Technically,** ToT represents problem solving as a tree of intermediate states, or thoughts. Each node is a possible reasoning step, and different branches are alternate solutions. The model generates several candidate thoughts, evaluates their quality or how likely they are to lead to a solution, and searches the tree with breadth-first or depth-first search.
- **A single-prompt ToT-style example.** "I'm trying to solve [problem]. Before giving a final answer, explore at least three different approaches. For each, explain it briefly and evaluate its pros, cons and likelihood of success. Then recommend the best solution." You are asking the model to explore all the ways and then pick the best one.

```mermaid
flowchart TB
    subgraph CHAIN["Chain-of-thought: one road"]
        direction LR
        C0["Question"] --> C1["Step 1"] --> C2["Step 2"] --> C3["Answer"]
    end
    subgraph TREE["Tree-of-thought: several roads"]
        direction TB
        T0["Problem"] --> TA["Approach A<br/>constraints"]
        T0 --> TB1["Approach B<br/>deadlines"]
        T0 --> TC["Approach C<br/>overall cost"]
        TA --> TX["Rejected"]
        TC --> TX2["Rejected"]
        TB1 --> TS["Promising:<br/>keep developing"]
    end
```

One road against a junction with several roads. Which approach wins depends on the scheduling problem; the picture shows only the shape.

## Tree-of-thought example: the Game of 24

- **The example comes from the author of the ToT paper (Yao et al.)**, in his own paper, and is called the Game of 24.
- **The problem.** Given the four numbers 4, 9, 10 and 13, use each number only once, with the operators plus, minus, multiplication and division, to get 24.
- **The constraints.** Each number is used only once, and only these operators are allowed. The numbers do not have to be used in the given order: any order is fine.
- **The tree generates thoughts, here three first ones.**
  - **Thought A:** 13 minus 9 is 4. The set started as 4, 9, 10, 13. The numbers 13 and 9 were used, so the leftovers are 4 and 10, and the new 4 joins them. The remaining set is `{4, 4, 10}`.
  - **Thought B:** 10 minus 4 is 6. The remaining numbers are 9 and 13, plus the new 6: `{6, 9, 13}`.
  - **Thought C:** 4 plus 9 is 13. The leftovers are 10 and 13, plus the new 13: `{10, 13, 13}`. From these numbers there is no promising solution, so C does not lead to a solution path and can be pruned.
- **Evaluate the rest.**
  - **A:** with `{4, 4, 10}`, 10 minus 4 is 6, and 6 times 4 is 24. A sure solution.
  - **B:** with `{6, 9, 13}`, 13 minus 9 is 4, and 6 times 4 is 24. Also sure.
  - **C:** no combination of 10, 13 and 13 reaches 24. Impossible. Discard C: that is pruning.
- **Expand the promising branch,** B, with new thoughts. It could equally be A. Each partial calculation becomes a node: B1, B2, B3 (and A1, A2 under A). A solution with 4 and 4 was found. This is how tree-of-thought makes the model work in different directions to reach a promising solution.
- **Expanding B,** `{6, 9, 13}`:
  - **B1:** $13 - 9 = 4$, leaving $\{6, 4\}$, and $6 \times 4 = 24$. It works.
  - **B2:** $13 + 9 = 22$, leaving $\{6, 22\}$. Neither 28, 16, 132 nor 3.67 is 24.
  - **B3:** $9 - 6 = 3$, leaving $\{3, 13\}$. Neither 16, 10, 39 nor 4.33 is 24.
- **The solution:** $(10 - 4) \times (13 - 9) = 6 \times 4 = 24$.
- **Even inside B1 there are many paths.** How the model picks the numbers (6, 9 and 13), and which operator it chooses (plus, minus, multiplication or division), also matters. We cannot imagine all the combinations by hand, and only the solution path is drawn.
- **The loop to remember:** ToT generates, evaluates, prunes and expands.

```mermaid
flowchart TB
    R["Start<br/>4, 9, 10, 13"] --> A["A: 13 - 9 = 4<br/>left 4, 4, 10<br/>sure"]
    R --> B["B: 10 - 4 = 6<br/>left 6, 9, 13<br/>sure"]
    R --> C["C: 4 + 9 = 13<br/>left 10, 13, 13<br/>impossible"]
    C --> X["Pruned"]
    B --> B1["B1: 13 - 9 = 4<br/>left 6, 4<br/>6 x 4 = 24"]
    B --> B2["B2: 13 + 9 = 22<br/>left 6, 22<br/>fails"]
    B --> B3["B3: 9 - 6 = 3<br/>left 3, 13<br/>fails"]
    B1 --> S["Solution<br/>(10 - 4) x (13 - 9) = 24"]
```

The Game of 24 search tree. C is pruned, B2 and B3 are dead ends, and B1 is the path to 24.

```mermaid
flowchart LR
    G["Generate<br/>candidate thoughts"] --> E["Evaluate<br/>each thought"]
    E --> P["Prune<br/>weak ones"]
    P --> X["Expand<br/>the promising one"]
    X --> G
```

The ToT loop, repeated until a solution is found.

- **The reported result.** With GPT-4, the authors found that ToT solved 74% of the Game of 24 puzzles.

:::warning Not re-checked
The 74% figure is the one quoted in the course material from the ToT paper. It was not re-checked against the paper for this site, and the code below does not reproduce it. A brute-force solver always finds a solution. The point of ToT is to find one with few model calls.
:::

### Code you can run: check each step of the tree by hand

First we check the claims about thoughts A, B and C, and about the expansions B1, B2 and B3, with an exhaustive solver. `Fraction` keeps division exact, so 24 is never missed through rounding.

```python
from fractions import Fraction


def reachable(numbers, target=24):
    items = tuple(Fraction(n) for n in numbers)
    def go(items):
        if len(items) == 1:
            return items[0] == target
        for i in range(len(items)):
            for j in range(len(items)):
                if i == j:
                    continue
                a, b = items[i], items[j]
                rest = [items[k] for k in range(len(items)) if k not in (i, j)]
                options = [a + b, a - b, a * b]
                if b != 0:
                    options.append(a / b)
                if any(go(tuple(rest + [v])) for v in options):
                    return True
        return False
    return go(items)


start = [4, 9, 10, 13]
thoughts = {
    "A: 13 - 9 = 4": [4, 4, 10],
    "B: 10 - 4 = 6": [6, 9, 13],
    "C: 4 + 9 = 13": [10, 13, 13],
}
print("start", start, "can reach 24:", reachable(start))
for name, left in thoughts.items():
    print(f"{name:<14} left {left}  can reach 24: {reachable(left)}")

print("A next: 10 - 4 =", 10 - 4, "then 6 * 4 =", (10 - 4) * 4)
print("B next: 13 - 9 =", 13 - 9, "then 6 * 4 =", 6 * (13 - 9))
print("B1 {6, 4}:", reachable([6, 4]), "| B2 13+9=22 {6, 22}:", reachable([6, 22]), "| B3 9-6=3 {3, 13}:", reachable([3, 13]))
print("final: (10 - 4) * (13 - 9) =", (10 - 4) * (13 - 9))
```

**Reading the output.**

- The start can reach 24 (`True`).
- A leaves `{4, 4, 10}` and B leaves `{6, 9, 13}`; both can reach 24. C leaves `{10, 13, 13}` and cannot (`False`), so pruning C is correct.
- A continues with 10 minus 4 equals 6 and 6 times 4 equals 24. B continues with 13 minus 9 equals 4 and 6 times 4 equals 24.
- For the expansions of B, `{6, 4}` is `True`, while `{6, 22}` and `{3, 13}` are `False`. So B1 is the path, and B2 and B3 are dead ends.
- The final expression gives 24.
- A wrong value would be `True` for C, which would mean that the pruning was a mistake.

**Line by line.**

- `go` takes any ordered pair of remaining numbers, combines them with each of the four operators and recurses on the shorter list. That is the same generate-and-evaluate loop as ToT, but exhaustive instead of guided by a model.
- `if b != 0` skips division by zero.
- `any(...)` stops at the first route that reaches the target.

### Code you can run: how many thoughts are there to prune

The remark that "we cannot imagine all the combinations" can be counted. This block generates every first thought, keeps only those from which 24 is still reachable, and counts every complete calculation path.

```python
from fractions import Fraction


def moves(items):
    out = []
    for i in range(len(items)):
        for j in range(len(items)):
            if i == j:
                continue
            a, b = items[i], items[j]
            rest = [items[k] for k in range(len(items)) if k not in (i, j)]
            for sym, v in (("+", a + b), ("-", a - b), ("*", a * b), ("/", a / b if b else None)):
                if v is not None:
                    out.append((f"{a} {sym} {b} = {v}", rest + [v]))
    return out


def can_reach(items, target=24):
    if len(items) == 1:
        return items[0] == target
    return any(can_reach(r, target) for _, r in moves(items))


start = [Fraction(n) for n in (4, 9, 10, 13)]
level1 = moves(start)
alive = [(m, r) for m, r in level1 if can_reach(r)]
print("first thoughts generated:", len(level1))
print("thoughts kept after evaluation:", len(alive))
print("thoughts pruned:", len(level1) - len(alive))

leaves = 0
def count(items):
    global leaves
    if len(items) == 1:
        leaves += 1
        return
    for _, r in moves(items):
        count(r)
count(start)
print("complete calculation paths:", leaves)
for m, r in alive:
    print("  kept:", m, "| left", [str(x) for x in r])
```

**Reading the output.**

- There are 48 first thoughts: 12 ordered pairs of numbers times 4 operators.
- Only 8 of them keep 24 reachable, so 40 are pruned at once. The kept list includes `13 - 9 = 4` (thought A) and `10 - 4 = 6` (thought B). It does not include `4 + 9 = 13` (thought C).
- There are 9204 complete calculation paths. A model with good judgement prunes most of them without trying them all.
- A wrong value would be a kept list that holds a thought whose leftover numbers cannot make 24.

**Surprise.** Five out of six first thoughts are dead ends. Tree-of-thought pays off because the evaluation step throws away most of the tree early, and a good rating of thoughts is the whole skill.

**Line by line.**

- `moves` returns each new thought together with the numbers left. `a - b` and `b - a` are different thoughts, which is why 12 ordered pairs, not 6 pairs, give 48.
- The count is 9204 and not the full product 9216 because division by zero is skipped in later steps.
- `global leaves` is a plain counter, kept simple on purpose.

:::note Added for this site
Because subtraction and division are not symmetric, `10 - 9 = 1` and `9 - 10 = -1` count as two first thoughts. Some of the eight kept thoughts are the same idea with a different sign or order, such as `9 + 10` and `10 + 9`.
:::

### When tree-of-thought pays off

- **It is very good for puzzles, planning and mathematical problems.** Match the technique to the problem.
- **For a very simple problem, go for a zero-shot prompt.**
- **Use ToT whenever you have logical reasoning, mathematics or decision making** and you want to find alternative solutions and see which is better, rather than blindly following the first reasoning path.
- **These are value-based approaches:** the model rates each partial result. They suit puzzles and operational-research style problems with many paths, where you want the model to think in many alternative directions: what happens if I go this way, what happens if I go that way, compare the solutions and select the best approach.
- **Do not decide on tokens alone.** Counted in tokens, zero-shot is the cheapest, and that is true. But the kind of problem you want to solve also matters a great deal.

## Automatic prompt engineer (APE)

- **The idea is from Zhou et al. (2023).** Rather than humans writing the prompts, make the LLM write the prompt itself.
- **Such tools exist now.** There are prompt-writing LLMs where you describe the task in words and they generate a prompt.
- **Why:** instead of humans spending time to find the perfect wording, we ask an LLM to act as a prompt engineer. It writes and scores candidate prompts, and the best one is selected automatically.
- **The steps**
  - **Instruction generation.** A language model is given a task and a few examples. It generates several candidate prompts or instructions.
  - **Prompt evaluation.** Who decides which prompt is good? The candidates are run through a target model, and the outputs are scored with performance metrics.
  - **Selection.** The best-performing prompt is selected for use.
- **The pipeline in detail.** Give the APE LLM input and output demonstrations. Generate N candidate instructions, where N may range from 10 to 50. Run each candidate on a validation set with the target LLM. Score each one by accuracy. Deploy the highest-scoring prompt.

<Infographic src="/img/bits-conv/s2-prompting-ape.png" alt="The APE pipeline: instruction generation, prompt evaluation and selection" caption="Follow the three blue boxes top to bottom: generate candidates, test them on a target model, keep the best." />

```mermaid
flowchart LR
    D["Input and output<br/>demonstrations"] --> G["APE LLM generates<br/>N candidate instructions<br/>(N = 10 to 50)"]
    G --> R["Run each candidate on a<br/>validation set with the target LLM"]
    R --> S["Score each one<br/>(for example accuracy)"]
    S --> B["Deploy the<br/>highest-scoring prompt"]
```

### Guidelines for the APE meta-prompt

- **What it is:** guidelines for writing an effective meta-prompt for an automatic prompt engineer. In other words, you instruct one LLM to design the best possible prompt for another LLM.
- **Define the persona:** "You are an expert prompt engineer."
- **Describe the task** with 5 to 10 high-quality demonstrations.
- **State the criteria:** clarity, specificity and the correct output format.
- **Ask for diverse candidates:** "Generate 10 distinct prompt instructions."
- **Iterate:** "Refine your best candidate using these failure cases."
- **The key result.** APE prompts matched or beat human-written prompts on 24 of 24 Instruction Induction tasks. It is an empirical result published in the paper (Zhou et al., 2023), repeated here from the course material and not re-checked.

```mermaid
flowchart LR
    M["Meta-prompt<br/>role, 5 to 10 demos,<br/>criteria, 10 candidates"] --> A["APE LLM"]
    A --> C["Candidate prompts"]
    C --> T["Score on<br/>failure cases"]
    T -->|"refine best candidate"| M
    T -->|"good enough"| O["Optimised prompt"]
```

The meta-prompt loop. The iterate guideline turns one pass into a loop.

## Choosing the right prompting technique

When to choose which prompt is the question that comes up again and again. This table is the answer.

| Technique | Best for | Cost | Evidence of gain (course material) | Example uses |
| --- | --- | --- | --- | --- |
| Zero-shot | Simple, familiar tasks | Low | Baseline | Frequently asked questions, translation |
| Few-shot | Domain formats and labels | Low | Grows with model size | Review sentiment, entity extraction |
| Chain-of-thought | Multi-step reasoning | Medium | GSM8K: 18% to 57% (PaLM 540B) | Maths word problems, debugging |
| Tree-of-thought | Search and planning | High (many LLM calls) | Game of 24: 4% to 74% (GPT-4) | Puzzles, planning, crosswords |
| APE | Unclear best wording | Medium | At least as good as human prompts on 24 of 24 tasks | Optimising production prompts |

- **Zero-shot:** simple, familiar tasks. Cost is low, the evidence of gain is the baseline, and it is used for frequently asked questions and translation.
- **Few-shot:** for domain formats. Cost is also low. It is used for review sentiment and entity extraction.
- **Chain-of-thought:** best for multi-step reasoning. Cost is medium. It is used for maths word problems and debugging. The empirical gain is an increase from 18% to 57%.
- **Tree-of-thought:** cost is high, because you need many LLM calls. It was found useful on the Game of 24. It is used for puzzles, planning and crosswords.
- **APE:** for when you are not clear about the wording and do not know how to instruct the prompt. Cost is medium and the comparison evidence of gain is proven. It is used to optimise production prompts.
- **The takeaway: no technique is always best.** Match it to task complexity, cost and latency. There is no straightforward choice that fits every case; you choose what fits the problem and your budget.

:::warning Not re-checked
The percentages in the table (18% to 57%, 4% to 74%, 24 of 24) come from the course material and its cited papers (Wei et al., 2022; Yao et al., 2023; Zhou et al., 2023). They were not re-checked here. The "Cost" column is a rule of thumb.
:::

```mermaid
flowchart TB
    S["New task"] --> Q1{"Simple and familiar?"}
    Q1 -->|yes| Z["Zero-shot<br/>cheapest in tokens"]
    Q1 -->|no| Q2{"Wording unclear?"}
    Q2 -->|yes| AP["APE<br/>let an LLM write the prompt"]
    Q2 -->|no| Q3{"Needs a domain format<br/>or labels?"}
    Q3 -->|yes| FS["Few-shot<br/>show examples"]
    Q3 -->|no| Q4{"Multi-step reasoning?"}
    Q4 -->|yes| CT["Chain-of-thought"]
    Q4 -->|"several paths to compare"| TT["Tree-of-thought<br/>many calls"]
```

:::note Added for this site
This decision path follows the table as a rule of thumb. It is not a rule from a source, and real tasks often combine two techniques, such as few-shot examples that also show the reasoning.
:::

### Questions on cost and control

**A reader would ask: chain-of-thought and tree-of-thought make the output tokens higher than the input tokens. Can I control that?**

- Yes, through the prompt. You can ask for a short working, or for a fixed number of steps.
- For ToT in particular, you have to tell the model what to do: think in alternative paths, then find and explore them.

**A reader would ask: do the hosted models not do this on their own?**

- The stronger hosted models consider it automatically. Claude, ChatGPT and Google Gemini have their own prompting strategies, which are not disclosed.
- Here the question is how to build your own conversational system, one you deploy. In that case you apply the techniques yourself.
- For few-shot you have to give the examples: here is one question and an answer, so for a question like this I want an answer like this. Then the model produces one for the new question.
- Entity extraction is a typical few-shot task: you give a set of examples of the details to pull out of a request, such as the skill a user mentions and what the user wants. A Python example for entity extraction is not part of this chapter.

:::note Added for this site
A hands-on notebook for these prompts was shared with the course. It is not reproduced here, and nothing in this chapter was run against a live model. The code blocks above check the arithmetic and counts, not model behaviour.
:::

## Common mistakes

1. **Using few-shot examples that are all the same label.** It feels safe to show one easy case. The model then copies the label. Show each label at least once, as the three-label sentiment prompt does.
2. **Adding "think step by step" and trusting the steps.** It feels right because the answer looks reasoned. A wrong early step carries through, so check the steps for anything that matters.
3. **Reaching for tree-of-thought on a simple question.** It feels thorough. It multiplies the calls, and for a familiar task zero-shot is as good and far cheaper.
4. **Treating the paper numbers as your numbers.** The 74% and 18 to 57% figures come from specific models and tasks. Measure on your own data before you rely on a technique.
5. **Choosing by tokens alone.** Zero-shot is the cheapest, but a hard task may need steps or branches. Match the technique to the problem and the budget.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Classify "I think the food was OK" with a zero-shot prompt and a one-shot prompt. What differs?</summary>

The zero-shot prompt holds only the instruction and the text. The one-shot prompt adds one labelled example before the text, for instance "It was alright." with the label neutral. The task and the query are identical. The only change is one example in the context window, and no weight changes.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A model answers 27 to "23 apples, 20 used, 6 bought". What is the right answer, and which prompt change helps?</summary>

The right answer is 9, because 23 minus 20 is 3 and 3 plus 6 is 9. A chain-of-thought prompt helps: show a worked example with steps, or add "Let's think step by step", so the model writes the steps before the answer.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Why is zero-shot chain-of-thought attractive, and what does it not prove?</summary>

It needs no examples, only one added sentence, so it costs few tokens and no effort to write. The paper showed a large gain on reasoning tasks. It did not show that zero-shot CoT always beats few-shot CoT, so for a task that matters you test both.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> In the Game of 24, thought C is `4 + 9 = 13` with `{10, 13, 13}` left. Why can it be pruned?</summary>

No way of combining 10, 13 and 13 with plus, minus, times and divide gives 24. The exhaustive check prints `False` for this set. A tree search that rates this thought as "impossible" drops it and saves every later call on that branch.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Of the 48 first thoughts in the Game of 24, how many keep 24 reachable, and what does that say about tree search?</summary>

Eight keep 24 reachable, and 40 are dead ends. Most of the tree is useless, so a good evaluation step that prunes early is what makes tree-of-thought efficient. A poor rating that keeps bad branches, or drops good ones, wastes calls or loses the answer.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> You must pick a technique for three tasks: translating a sentence, debugging a function and planning a conference timetable with many clashes. Choose and justify.</summary>

Translation is simple and familiar, so zero-shot, which is low cost. Debugging is multi-step reasoning, so chain-of-thought at medium cost. The timetable has many constraints and several routes to compare, so tree-of-thought, accepting its high cost in LLM calls, or a single prompt that asks for three approaches and a recommendation if the budget is small. The reasoning is to match complexity, cost and latency, not to use the strongest technique everywhere.

</details>

## Go deeper

- Wei et al. (2022), chain-of-thought prompting; Kojima et al. (2022), zero-shot chain-of-thought; Yao et al. (2023), tree-of-thought; Zhou et al. (2023), automatic prompt engineer. These are the papers named in the course material. They were not re-opened for this site.
- The earlier teaching of the prompt structure framework: [Prompting techniques](/docs/bits/conversational-ai/session-2/prompting-techniques).

## Check yourself

- I can build a zero-, one- and few-shot prompt for a classification task.
- I can explain why a CoT example contains the working, and what goes wrong without it.
- I can say what "Let's think step by step" does and what it does not prove.
- I can describe tree-of-thought as generate, evaluate, prune and expand, and follow the Game of 24 steps by hand.
- I can say what APE does and list the guidelines of a meta-prompt.
- I can choose a technique for a task using cost, complexity and latency.

## Where to go next

Next is [Response control and structured outputs](/docs/bits/conversational-ai/session-3/structured-outputs): temperature and top-p, JSON schema, validation and constrained sampling. After that, [Conversational design patterns](/docs/bits/conversational-ai/session-3/conversational-design-patterns). To revisit the basics first, see [Prompting techniques](/docs/bits/conversational-ai/session-2/prompting-techniques).
