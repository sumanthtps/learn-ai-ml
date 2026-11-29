---
id: bits-conv-s5-memory-types
title: "Memory types and stores"
sidebar_label: "6 · Memory types and stores (slides)"
sidebar_position: 6
slug: /bits/conversational-ai/session-5/memory-types
description: "Why an agent needs memory after a ReAct episode ends, the split into short-term and long-term memory, episodic, semantic and procedural memory with worked examples, and where each kind of memory lives."
tags: [bits, conversational-ai, memory, agents]
---

import Infographic from '@site/src/components/Infographic';
import BitsMemoryRecallLab from '@site/src/components/viz/BitsMemoryRecallLab';

**In one line.** A language model forgets everything between calls, so an agent keeps short-term memory in the context window and long-term memory (what happened, what is true, how to do things) in stores that it reads and writes.

:::note Source and status
This chapter follows the memory-mechanisms slide deck for session 5 (pages 1 to 18). The deck has not been presented in a recorded class meeting, so nothing here follows a lecture, and the class of 28 November 2026 did not teach it. The pictures are the deck's own. The code blocks, the lab, the practice questions and every part marked "Added for this site" are not from the deck. The code was run with Python and numpy 2.5.5. The papers the deck cites were not read for these notes, except that the abstract page of the generative-agents paper was opened on 28 November 2026. The two Voyager code listings are not run, because they need a game server.
:::

:::tip Before you start
- You should know what a context window is: see [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows).
- You should know the ReAct loop: see [ReAct and production agents](/docs/bits/conversational-ai/session-5/react-agents).
- You should know why the application, not the model, keeps state: see [Context, memory and orchestration](/docs/bits/conversational-ai/session-4/context-memory-orchestration).
- Reading time about 30 minutes, plus 10 minutes for the code and the lab.
- After this chapter you can name the memory types of an agent and say which one a given fact belongs to. You can also score a memory stream by recency, importance and relevance by hand, and choose where each kind of memory should live.
:::

## In 30 seconds

- A model is like a very clever colleague who loses their memory after every conversation.
- Give that colleague a notebook and the desk as a whole remembers.
- Short-term memory is the page on the desk: the conversation so far.
- Long-term memory is the filing cabinet. It holds diary entries (episodic), reference books (semantic) and recipes (procedural).
- Real systems keep the page in the model's window and the cabinet outside it.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Stateless | Nothing persists between calls | A model asked "what is my name?" with no history |
| Short-term (working) memory | The conversation history sent with every call | The last 3 turns |
| Long-term memory | Memory that persists across sessions | Last week's task run |
| Episodic memory | What happened, in order, with time stamps | "Discussed the election with Maria at 09:30" |
| Semantic memory | What is true, whenever it was learned | `project.test_framework` is `pytest` |
| Procedural memory | How to do things | A saved skill such as `mineWoodLog` |
| Model-native memory | Memory inside the context window or the weights | The prompt itself |
| External-tool memory | Memory in a separate system the model calls as a tool | A vector database |
| Memory stream | A time-stamped log of observations in natural language | Four diary lines for one day |

## The idea in plain words

- A **ReAct episode** is one run of Thought, Action, Observation, repeated until the task is solved.
- When the episode ends, its trace is thrown away. The next task starts from zero.
- **Memory** keeps the useful parts of a finished episode, so later episodes can recall them.
- Two questions follow, and the chapter answers both. What kinds of memory are there? Where does each kind live?

## Worked example, step by step

- A character has lived one day.
- Four things were written into its memory stream, each with an importance from 1 to 10.
- At 18:00 someone asks: "What should I do this week?"

1. The four lines are: 07:00 woke up and brewed coffee (importance 1), 09:30 discussed the election with Maria (8), 11:00 reviewed the grocery list (2), 14:00 Maria mentioned a Friday town hall (7).
2. Recency: the more recent, the higher. The hours before the query are 11, 8.5, 7 and 4. Use a decay of 0.995 per hour, so the raw values are $0.995^{11} = 0.9464$, $0.9583$, $0.9655$ and $0.9801$.
3. Scale each of the three scores to run from 0 (the lowest in the stream) to 1 (the highest). For the 09:30 line, recency becomes $(0.9583 - 0.9464) / (0.9801 - 0.9464) = 0.353$.
4. Importance scaled the same way: $(8 - 1) / (8 - 1) = 1$ for 09:30, and $(7 - 1) / 7 = 0.857$ for 14:00.
5. Relevance: how close the memory is to the query, as the cosine of two vectors. With the toy vectors used below, the 14:00 line scores 0.9692 and the coffee line 0.2456. After scaling they become 1 and 0.
6. Add the three scaled scores. The 14:00 line gets $1 + 0.857 + 1 = 2.857$. The 09:30 line gets $0.353 + 1 + 0.609 = 1.962$. The grocery list gets 0.946 and the coffee line 0.
7. Take the top two: the two Maria memories. The coffee and the groceries are left out.

$$
\text{score}_i = \alpha_r \cdot \text{recency}_i + \alpha_i \cdot \text{importance}_i + \alpha_c \cdot \text{relevance}_i
$$

In words: each memory gets three marks between 0 and 1, each mark has a weight, and the weighted marks add up. The query retrieves the memories with the highest totals.

:::note Added for this site
The decay of 0.995 per hour, the scaling to 0 and 1, and cosine similarity for relevance follow a web-search summary of the generative-agents paper (arXiv 2304.03442), read on 28 November 2026, not the paper itself. The same summary reports weights of 1 in the paper's released code, and I did not confirm that. The topic vectors that stand in for an embedding model are invented for this page.
:::

## From ReAct to memory

<Infographic src="/img/bits-conv/s5-memory-augmented-llm.png" alt="A box labelled Large Language Model with two-way arrows to Tools, for example a calculator, and Memory, for example conversational memory" caption="Look at the two dotted arrows: tools and memory both sit outside the model and connect to it both ways." />

Session 4 introduced the ReAct loop. Today the agent gets a memory.

```mermaid
flowchart LR
  T["Thought"] --> A["Action"] --> O["Observation"]
  O -->|"repeats until the task is solved"| T
  O --> E["Episode ends"]
  E --> G["Gap: the trace is discarded,<br/>the next task starts from zero"]
  E --> M["Memory keeps the useful parts<br/>for future episodes"]
```

- **The gap.** When the episode ends, its Thought, Action, Observation trace is discarded.
- **Memory fills the gap.** It keeps the useful parts of a finished episode so that future episodes can recall them.

## The augmented LLM

- LLMs are stateless: nothing persists between calls.
- A locally run LLM cannot recall your name unless you give it memory.
- ChatGPT, Claude and Gemini feel stateful because memory and tools are wrapped around the model.
- Memory is a key component that turns an LLM into an agent.

In words: the model is the reasoning core, and the feeling of continuity comes from the code around it.

## Agent architecture: LLM, memory and tools

<Infographic src="/img/bits-conv/s5-memory-agent-architecture.png" alt="A cartoon of an AI agent: a tall box holding an LLM with Reasoning (planning, reflection) and Prompt (task, role), with arrows to a Memory box (short term, long term) and a Tools box (vector search, web search, API)" caption="Read the left box as the model and the two right boxes as what is attached to it: memory and tools." />

- An agent uses an LLM to reason and decide, tools to act, and memory to learn from past actions.
- Agent = LLM (the reasoning core) plus three modules:
  - **Reasoning** plans and reflects step by step.
  - **Memory**: short-term tracks this interaction, long-term keeps past knowledge.
  - **Tools**: search, APIs and databases for live data and actions.
- The loop is: query, reason, act, observe, answer.

## Types of memory

<Infographic src="/img/bits-conv/s5-memory-short-vs-long.png" alt="Two panels feeding an LLM agent: short-term memory is one list of recent questions, tool calls and answers; long-term memory is many sessions stored as vectors in a database" caption="Compare the two panels: the left list is the window the model reads every call, the right database is searched only when needed." />

- **Short-term memory** is working memory: the conversation history sent with every call. It is limited by the context window.
- **Long-term memory** persists across sessions: what happened (episodic), what is true (semantic) and how to do things (procedural).
- **Key design choice.** Keep in short-term memory only what the model needs every step. Fetch the rest from long-term memory when needed.

## Short-term memory and context windows

Short-term (working) memory is the conversation history sent with every call.

- **The challenge.** The window is finite. Even 1M-token windows fill up, cost more per call, and recall drops as the context grows. This drop is called "lost in the middle".
- **The solutions** are three.
  1. **Trimming** drops the oldest turns.
  2. **Summarisation** replaces old turns with a rolling summary.
  3. **Compaction**: APIs now summarise or clear old context automatically.

<Infographic src="/img/bits-conv/s5-memory-trimming-window.png" alt="Four conversation turns; turns 1 and 2 are struck through, turns 3 and 4 go to the LLM, with the note only keep the last 2 conversation turns" caption="Trimming: the two struck-through turns are gone, and only turns 3 and 4 reach the model." />

<Infographic src="/img/bits-conv/s5-memory-rolling-summary.png" alt="Turn 1 through turn n each pass through an LLM to give summary 1 through summary n, which combine into one full summary" caption="Summarisation: each turn is folded into a running summary, so the prompt carries the summary instead of every turn." />

**Recap.** The strategies for carrying history (full buffer, windowed buffer, rolling summary) and their tokens sent per turn are taught in [Context, memory and orchestration](/docs/bits/conversational-ai/session-4/context-memory-orchestration). The user profile and task state that sit beside them are in [State and the turn loop](/docs/bits/conversational-ai/session-4/state-and-the-turn-loop).

- In words: trimming caps the cost but forgets the oldest turns for good.
- A summary also caps the cost and can keep the gist, but it can drop a detail.
- What this chapter adds is the long-term side: what to keep outside the window.

## Long-term memory

- **Common approach.** Embed past interactions, store them in a vector database, and retrieve the most relevant ones when needed. An **embedding** is a list of numbers that places a text in space so that similar texts sit close together.
- **Episodic memory** holds specific past events, for example your last birthday. For agents: past interactions and task runs.
- **Semantic memory** holds facts about the world, for example the capital of France. For agents: a knowledge base such as Wikipedia or a codebase.
- **Procedural memory** holds how to do things, for example writing Python. For agents: the system prompt, a skill library or model weights.

<Infographic src="/img/bits-conv/s5-memory-vector-database.png" alt="Conversation 1, 2 and 3 each pass through an embedding model and become rows of numbers, which are stored together in a vector database" caption="Follow one row: a conversation goes through the embedding model, becomes a row of numbers, and joins the vector database." />

<Infographic src="/img/bits-conv/s5-memory-four-types-in-one-agent.png" alt="A query goes through an LLM, a load from semantic memory and a store to episodic memory, with procedural memory under the LLM and working memory holding chat history, then an answer" caption="Find the four boxes: semantic memory is loaded into the call, episodic memory is stored from it, procedural memory sits under the model and working memory holds the chat history." />

## Episodic memory: stores experience

- Episodic memory records what happened to the agent: events, observations and dialogue turns, in order. The agent recalls past experience instead of starting fresh.
- The human analogue: "I remember yesterday's meeting". It is personal and time-stamped.
- **The mechanism.** Log experiences as they happen. Periodically reflect to extract insights and store them back.
- The reference is the generative-agents work (Park et al., 2023), which has three parts.
  - **Memory stream.** Each character logs time-stamped observations in natural language.
  - **Retrieval.** Memories are scored by recency, importance and relevance.
  - **Reflection.** The agent periodically turns memories into higher-level insights that guide its plans.

## A memory stream in action

The worked example above is this scene. A character's memory stream for one day has four lines, then a query arrives at 6 PM.

- 07:00 Woke up and brewed coffee (importance 1)
- 09:30 Discussed the election with Maria (importance 8)
- 11:00 Reviewed the grocery list (importance 2)
- 14:00 Maria mentioned a Friday town hall (importance 7)
- 18:00 Query: "What should I do this week?"

**Retrieval** (recency plus importance plus relevance) surfaces the two Maria memories, not the coffee or the groceries.

**Reflection.** The agent turns the retrieved memories into an insight: "I should attend Maria's town hall on Friday and offer to help with her campaign." The reflection is written back to the stream, so future queries can retrieve it directly.

:::note Added for this site
The importance values and the 6 PM query are the example's own. The recency decay, the scaling and the toy topic vectors are added so the scores can be computed. Only the ranking claim, that both Maria memories are retrieved, is the example's. Reflection is not run here, because it needs a language model to write the insight.
:::

## Semantic memory: stores knowledge

- Semantic memory holds facts that stay true regardless of when they were learned: about the world, the user and key entities. It is "what I know", not "what I lived through".
- The human analogue: "Paris is the capital of France". It is general, context-free knowledge.
- **In practice** it is a searchable notebook of facts. How the lookup works (embeddings, retrieval) is covered in later sessions on retrieval.
- It typically holds four kinds of thing:
  1. User preferences, profile and goals.
  2. Domain facts and entity relationships.
  3. Definitions, policies and reference documents.
  4. Prior research outputs that remain valid.

## Looking up facts mid-task

**Request.** "Write a test for `normalize_scores()`." No other instructions are given.

The agent's semantic memory is a file of facts, `semantic_memory.json`:

```json
{
  "user.name": "Asha Rao",
  "user.role": "ML Engineer",
  "user.pref.language": "Python",
  "project.repo": "ml-pipeline",
  "project.test_framework": "pytest",
  "project.style_guide": "PEP8 + type hints"
}
```

1. **Retrieve facts:** pytest, and PEP 8 with type hints.
2. **Apply them silently:** the agent writes a pytest test with type hints, unprompted.

```text
import pytest

def test_normalize_scores() -> None:
    result = normalize_scores([10, 20, 30])
    assert result == [0.0, 0.5, 1.0]
```

Without semantic memory, the agent would have to ask the user for these conventions or guess.

## Procedural memory: stores skills

- Procedural memory holds how to do things: skills, routines and procedures the agent can execute.
- The human analogue: "I know how to ride a bike". The skill is used without conscious recall.
- **In practice,** for language agents it is an external library of tested code, prompts or workflows, not only model weights.
- The reference is Voyager (Wang et al., 2023).
  - **Skill library.** A Minecraft agent writes JavaScript for new behaviours and saves working programs as named skills.
  - **Composition.** Simple skills ("mine wood") combine into complex ones ("craft a stone pickaxe").
  - **Result.** The library grows, so the agent tackles harder tasks without retraining.

:::tip
A `skills.md` file is the same idea in everyday tools: a repeated procedure saved as a script in a file and loaded when needed. How to create one is taught in [Function calling and JSON schema](/docs/bits/conversational-ai/session-5/function-calling).
:::

## Composing skills, Voyager-style

The two listings are illustrative code in the style of Voyager, not taken from its code base. A base skill:

```js
async function mineWoodLog(bot) {
  const tree = bot.findNearest("oak_log");
  await bot.pathfinder.goto(tree);
  await bot.dig(tree);
}
```

A composed skill:

```js
async function craftStonePickaxe(bot) {
  await mineWoodLog(bot);
  await craftPlanksAndSticks(bot);
  await mineCobblestone(bot);
  await craftItem(bot, "stone_pickaxe");
}
```

- `craftStonePickaxe()` reuses `mineWoodLog()` instead of relearning how to get wood. Each new skill can call earlier ones.
- Early on there are a few basic skills. Mid-game, skills combine. Late in the game, complex tasks are done by reuse.
- The skill code is the memory, and composing it is reuse.

## Where does agent memory live?

Each memory type (short-term trajectory, episodic, semantic, procedural) can be built in two ways.

- **Model-native memory** lives inside the model's context window or weights, with no external system. Examples: the prompt itself, long-context models, facts fine-tuned into weights.
- **External-tool memory** lives in a separate system that the model calls as a tool: a vector database, a key-value store or a file system. Examples: vector databases (FAISS, Pinecone), retrieval APIs, MemGPT archival storage, the Claude memory tool.
- Context windows are finite and costly, so long-term memory is pushed outside the model into external stores.

## A hybrid memory architecture

Each memory type has a natural home. Research agents and today's assistants combine both.

| Memory | Category | Typical home | Why |
| --- | --- | --- | --- |
| Trajectory | Short-term | Model-native | The context window is the working memory; no external call is needed. |
| Episodic | Long-term | Usually external | A vector database stores raw experiences; the agent retrieves the top-k by similarity. |
| Semantic | Long-term | Usually external | Facts and reflections are stored externally; reflections are distilled from episodes. |
| Procedural | Long-term | Either | An external skill library (Voyager) or fine-tuned weights. |

**Rule of thumb.** Keep what is read every step (the trajectory) model-native. Move what must scale, persist and stay inspectable to external stores.

## Code you can run

All four blocks use Python with numpy or the standard library, are deterministic and need no model or network. They stand in for the numbers above.

### Retrieval from a memory stream

We score the four lines of the stream with the worked example's recipe: scale each of the three scores to 0 to 1, then add. We also turn each weight on alone, to see what each one does.

```python
import numpy as np

stream = [
    ("07:00", "Woke up and brewed coffee", 11.0, 1, [0.0, 0.1, 0.9, 0.2]),
    ("09:30", "Discussed the election with Maria", 8.5, 8, [0.9, 0.3, 0.0, 0.0]),
    ("11:00", "Reviewed the grocery list", 7.0, 2, [0.0, 0.2, 0.5, 0.8]),
    ("14:00", "Maria mentioned a Friday town hall", 4.0, 7, [0.5, 0.9, 0.0, 0.0]),
]
query = np.array([0.4, 0.8, 0.1, 0.2])

hours = np.array([m[2] for m in stream])
importance = np.array([m[3] for m in stream], dtype=float)
vectors = np.array([m[4] for m in stream])

def min_max(x):
    span = x.max() - x.min()
    return np.zeros_like(x) if span == 0 else (x - x.min()) / span

def cosine(M, q):
    return M @ q / (np.linalg.norm(M, axis=1) * np.linalg.norm(q))

def retrieve(w, decay=0.995, k=2):
    recency = min_max(decay ** hours)
    imp = min_max(importance)
    rel = min_max(cosine(vectors, query))
    score = w[0] * recency + w[1] * imp + w[2] * rel
    order = np.argsort(-score, kind="stable")[:k]
    return recency, imp, rel, score, order

recency, imp, rel, score, order = retrieve((1, 1, 1))
print("raw recency 0.995^h :", np.round(0.995 ** hours, 4))
print("raw relevance       :", np.round(cosine(vectors, query), 4))
print("recency  (min-max)  :", np.round(recency, 3))
print("importance (min-max):", np.round(imp, 3))
print("relevance (min-max) :", np.round(rel, 3))
print("score, weights 1 1 1:", np.round(score, 3))
print("retrieved:", [stream[i][1] for i in order])

for name, w in [("recency only", (1, 0, 0)), ("importance only", (0, 1, 0)),
                ("relevance only", (0, 0, 1)), ("equal weights", (1, 1, 1))]:
    *_, score, order = retrieve(w)
    print(f"{name:16s}", [stream[i][0] for i in order], np.round(score, 3))

*_, score, order = retrieve((1, 1, 1), decay=0.9)
print("decay 0.9, equal   ", [stream[i][0] for i in order], np.round(score, 3))
```

**Reading the output**

- The raw recency values are 0.9464, 0.9583, 0.9655 and 0.9801, the hand numbers. They differ by only 0.034 from oldest to newest, which is why the scaling step matters.
- The raw relevance of the 14:00 line is 0.9692 and of the coffee line 0.2456. After scaling, the scores are 0, 0.609, 0.236 and 1.
- With equal weights the totals are 0, 1.962, 0.946 and 2.857. The two Maria lines win, as in the example.
- **The surprise.** Recency alone retrieves 14:00 and 11:00, the grocery list (0.567), not the election chat. Importance alone retrieves 09:30 and 14:00. Only the sum reliably finds both Maria memories. No single mark is enough.
- A decay of 0.9 changes the 09:30 total from 1.962 to 1.885 and the grocery total from 0.946 to 0.859. The ranking does not change.

**Line by line**

- `min_max` returns zeros when every value is equal, to avoid dividing by zero.
- `kind="stable"` makes ties go to the earlier memory, so the output is the same on every run.
- `*_, score, order = retrieve(w)` throws away the first three returned arrays and keeps the last two.

:::note
Scaling to 0 and 1 gives the lowest memory a score of 0 on every mark, so the coffee line always scores 0 here. That is a side effect of scaling four items, not a statement that the coffee memory is worthless. The lab below lets you switch scaling off.
:::

### Semantic memory as a key-value file

We load the six facts and use two of them to decide how to write a test, then change one fact and see the plan change.

```python
import json

semantic_memory = json.loads("""
{
  "user.name": "Asha Rao",
  "user.role": "ML Engineer",
  "user.pref.language": "Python",
  "project.repo": "ml-pipeline",
  "project.test_framework": "pytest",
  "project.style_guide": "PEP8 + type hints"
}
""")

def recall(prefix):
    return {k: v for k, v in semantic_memory.items() if k.startswith(prefix)}

def plan_test(function_name):
    project = recall("project.")
    framework = project["project.test_framework"]
    style = project["project.style_guide"]
    hints = "type hints" in style
    header = "import pytest" if framework == "pytest" else "import unittest"
    signature = f"def test_{function_name}() -> None:" if hints else f"def test_{function_name}():"
    return header, signature

print("keys stored:", len(semantic_memory))
print("project facts:", recall("project."))
header, signature = plan_test("normalize_scores")
print(header)
print(signature)

semantic_memory["project.test_framework"] = "unittest"
header, signature = plan_test("normalize_scores")
print("after the fact changes:", header)

empty = {}
missing = [k for k in ("project.test_framework", "project.style_guide") if k not in empty]
print("without memory the agent must ask about:", missing)
```

**Reading the output**

- Six keys are stored, and three begin with `project.`.
- The plan is `import pytest` and a function with `-> None`, the deck's generated test.
- After one fact is overwritten, the header changes to `import unittest`. Memory is a table that can be edited, which is why a stale fact is a real risk.
- With an empty memory, two questions must be asked of the user.

**Line by line**

- `recall("project.")` is a prefix lookup. A real store would use embeddings to find facts, which later sessions cover.
- `"type hints" in style` treats the style guide as free text. A stricter store would keep it as separate fields.

### A skill library that composes

We register five skills and let the pickaxe call three of them. Then we count which base skills are reused.

```python
library = {}

def skill(name, uses=()):
    def register(fn):
        library[name] = {"fn": fn, "uses": tuple(uses)}
        return fn
    return register

@skill("mineWoodLog")
def mine_wood_log(log):
    log.append("find oak_log, walk to it, dig it")

@skill("craftPlanksAndSticks")
def craft_planks_and_sticks(log):
    log.append("craft planks and sticks")

@skill("mineCobblestone")
def mine_cobblestone(log):
    log.append("mine cobblestone")

@skill("craftStonePickaxe", uses=("mineWoodLog", "craftPlanksAndSticks", "mineCobblestone"))
def craft_stone_pickaxe(log):
    for dep in library["craftStonePickaxe"]["uses"]:
        library[dep]["fn"](log)
    log.append("craft stone_pickaxe")

@skill("craftStoneSword", uses=("mineWoodLog", "mineCobblestone"))
def craft_stone_sword(log):
    for dep in library["craftStoneSword"]["uses"]:
        library[dep]["fn"](log)
    log.append("craft stone_sword")

def reach(name):
    seen, stack = set(), [name]
    while stack:
        n = stack.pop()
        if n not in seen:
            seen.add(n)
            stack.extend(library[n]["uses"])
    return seen

log = []
library["craftStonePickaxe"]["fn"](log)
for step in log:
    print("-", step)
print("skills in library:", len(library))
for name in library:
    users = [k for k, v in library.items() if name in v["uses"]]
    print(f"{name:22s} calls {len(library[name]['uses'])} skills, called by {len(users)}")
print("craftStonePickaxe reaches", sorted(reach("craftStonePickaxe")))
```

**Reading the output**

- Running the pickaxe prints four steps in order: wood, planks, cobblestone, craft. Each is a saved skill, not new code.
- The library has 5 skills. `mineWoodLog` and `mineCobblestone` are each called by 2 skills, so the second composed skill cost almost nothing to add.
- The pickaxe reaches 4 skills in total, itself included.
- A wrong value would be a skill that shows 0 callers although a composed skill uses it, which means the `uses` list and the function body disagree.

**Line by line**

- `skill(...)` is a decorator that records the function and the names it uses. Keeping the `uses` list as data makes the library inspectable.
- The loop over `uses` is composition: the composed skill runs its parts in order.

### Where a memory lives: top-k retrieval from an external store

We build a store of 1,000 random unit vectors, then recall one of them from a noisy query. This shows how external memory is read (by similarity, top 3) and when it fails.

```python
import numpy as np

memory_types = [
    ("trajectory", "short-term", "model-native"),
    ("episodic", "long-term", "external"),
    ("semantic", "long-term", "external"),
    ("procedural", "long-term", "either"),
]
for name, kind, home in memory_types:
    print(f"{name:11s} {kind:10s} {home}")

rng = np.random.default_rng(7)
dim = 8
store = rng.normal(size=(1000, dim))
store /= np.linalg.norm(store, axis=1, keepdims=True)

def recall(noise, target=123, k=3):
    q = store[target] + noise * rng.normal(size=dim)
    q /= np.linalg.norm(q)
    sims = store @ q
    order = np.argsort(-sims)
    rank = int(np.where(order == target)[0][0]) + 1
    return order[:k].tolist(), np.round(sims[order[:k]], 3).tolist(), rank

for noise in (0.05, 0.5, 1.5):
    ids, sims, rank = recall(noise)
    print(f"query noise {noise}: top-3 ids {ids} similarity {sims} rank of true memory {rank}")

hits = sum(recall(1.0, target=t)[2] <= 3 for t in range(200))
print("true memory inside top 3 at noise 1.0:", hits, "of 200")
print("fraction of the store returned per query:", 3 / len(store))
```

**Reading the output**

- The first four lines are the table from the slide: only the trajectory is model-native.
- With a nearly clean query (noise 0.05) the true memory ranks first, at similarity 0.984.
- At noise 0.5 it drops to rank 29, and at 1.5 to rank 674. At noise 1.0 the true memory lands in the top 3 in only 4 of 200 trials.
- Each query returns 3 of 1,000 memories, 0.3 percent of the store. That is the point of external memory: the window gets only what matches. A wrong value would be a full-store read, which defeats the purpose.
- These are random 8-number vectors. Real embeddings have hundreds of numbers, and their failures look different. The block only shows that retrieval quality depends on the query.

**Line by line**

- `store /= np.linalg.norm(...)` makes every row length 1, so a dot product is a cosine.
- `np.argsort(-sims)` sorts from the most to the least similar.
- `rng` is called inside `recall`, so the noise differs per call but is repeatable for a fixed seed.

## Lab: score a memory stream

- Press Play to score the four memories one by one.
- The bar for each memory is split into three coloured parts, one for each mark, multiplied by its weight.
- The two longest bars are outlined, and they are the retrieved memories.
- The default settings reproduce the printed 2.857 and 1.962.

<BitsMemoryRecallLab />

**What each control does.**

- **Play, Step, Reset** reveal the memories in time order, one per step, then show the ranking. Reset shows everything.
- **recency weight, importance weight, relevance weight** set $\alpha_r$, $\alpha_i$ and $\alpha_c$ from 0 to 2.
- **decay per hour** sets the base of the recency mark, from 0.800 to 0.999. A lower value forgets faster.
- **scaling** switches between the 0 to 1 scaling of the worked example and raw values (importance divided by 10, recency and relevance as computed).

**Try it yourself.**

1. Leave the defaults. The 14:00 memory scores 2.857 and 09:30 scores 1.962. Drag decay to 0.900. The scores fall to 2.857 and 1.885, and the grocery list falls from 0.946 to 0.859. The ranking does not change, because recency is only one of three marks and the 14:00 line still wins on all of them.
2. Set the importance weight and the relevance weight to 0, so only recency counts. The two retrieved memories are 14:00 (1.000) and 11:00, the grocery list (0.567). Recency alone pulls in the groceries and drops the election chat.
3. Return to the defaults and switch scaling to raw values. The coffee line, which was 0, now scores 1.292, and the others score 2.444, 1.582 and 2.649. The two Maria lines still win, but the gap to the third memory is smaller than before. Scaling decides how big the gaps look, not who wins here.

## Common mistakes

- **Treating memory as one thing.** It feels simpler. A diary entry, a fact and a recipe are read in different ways. Name the type first, then choose the store.
- **Keeping everything in the window.** It needs no extra system. The window is finite, costs more per call and recall drops as it fills. Keep only what is read every step there, and move the rest to long-term stores.
- **Retrieving by recency alone.** Recent memories feel relevant. In the example, recency alone retrieves the grocery list over the election chat. Combine recency, importance and relevance.
- **Trusting stored facts forever.** A saved fact reads like the truth. The semantic-memory demo shows one overwritten key changing the plan. Store when a fact was written and allow it to be edited.
- **Storing reflections without checking them.** A reflection is written back and retrieved later as if it were an observation. Keep its source, so you can tell a lived event from an inferred insight.

## Practice questions

:::note Added for this site
The recording of the class had no quiz, and the deck has none. These questions were written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> A model is asked "What is my name?" with no history and no memory. Why can it not answer?</summary>

- An LLM is stateless: nothing persists between calls.
- Only the text sent in the current call is visible, and the name is not in it.
- Memory has to be supplied by the application around the model.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Put each into short-term or long-term memory: the last three turns, last week's support ticket, the company's refund policy.</summary>

- The last three turns are short-term (working) memory.
- Last week's ticket is long-term, episodic.
- The refund policy is long-term, semantic.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Which of episodic, semantic and procedural memory holds each of these? (a) "the user prefers pytest", (b) "on Tuesday the deploy failed because of a missing key", (c) a saved routine that adds an endpoint with tests.</summary>

- (a) is semantic, a fact that stays true.
- (b) is episodic, an event with a time.
- (c) is procedural, a skill the agent can run.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A memory has recency 0.5, importance 0.8 and relevance 0.2 after scaling. What is its score with weights 1, 1 and 1, and with weights 0, 1 and 2?</summary>

- With equal weights the score is $0.5 + 0.8 + 0.2 = 1.5$.
- With weights 0, 1 and 2 it is $0 \times 0.5 + 1 \times 0.8 + 2 \times 0.2 = 1.2$.
- Changing the weights changes which memories rank first, so the weights are a design choice to tune.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Five hours before a query a memory has recency $0.995^{5}$. Without scaling, how different is it from a memory 1 hour old, and why do systems scale first?</summary>

- $0.995^{5} = 0.9752$ and $0.995^{1} = 0.9950$, a gap of only 0.020.
- Importance on a 1 to 10 scale would swamp that gap.
- Scaling each mark to 0 to 1 puts the three marks on the same footing, so the weights mean what you intend.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Why is the trajectory model-native, while episodic memory is usually external?</summary>

- The trajectory is read at every step, so keeping it in the context window needs no extra call.
- Episodic memory grows with every task and must persist across sessions.
- The window is finite and costly, so it is stored externally and only the top matches are loaded.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> A skill library has `mineWoodLog` and `mineCobblestone`. A new skill `craftStoneSword` uses both. What does the library gain, and what could go wrong?</summary>

- The sword costs only the new crafting steps, because wood and cobblestone are reused.
- The library grows without retraining the model.
- A bug in `mineWoodLog` now breaks every skill that calls it, so reused skills need tests.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> In the top-k experiment the true memory fell to rank 674 at noise 1.5. What does that suggest for an agent that builds its recall query from a vague user message?</summary>

- Retrieval quality depends on the query.
- A vague message may not land near the stored memory, and the agent then gets confident-looking but wrong memories.
- Rewrite the query from the task first, and keep the number of retrieved memories small enough to inspect.

</details>

## Go deeper

The deck cites these. None of them was opened for these notes except where stated.

- Park et al. (2023), Generative agents: interactive simulacra of human behavior, arXiv 2304.03442. The abstract page was opened on 28 November 2026. The scoring details above come from a web-search summary and are not confirmed.
- Sumers et al. (2024), Cognitive architectures for language agents (CoALA), for the memory taxonomy.
- Wang et al. (2023), Voyager, arXiv 2305.16291, for the skill library.
- Packer et al. (2023), MemGPT, arXiv 2310.08560, and Zhong et al. (2024), MemoryBank, for external memory.
- Liu et al. (2024), Lost in the middle, for the drop in recall as context grows.
- Course readings (R2): Liu et al. (2024), the RAISE memory-enhanced agent (arXiv 2401.02777), and Du (2026), a survey of memory for autonomous LLM agents (arXiv 2603.07670).

## Check yourself

- I can say why an LLM is stateless and what turns it into an agent.
- I can name short-term, episodic, semantic and procedural memory and give an example of each.
- I can score a small memory stream by recency, importance and relevance by hand.
- I can say what trimming, summarisation and compaction each keep and lose.
- I can say which memory types live in the model and which live in external stores, and why.

## Where to go next

- **Next chapter**: [Context engineering and privacy](/docs/bits/conversational-ai/session-5/context-engineering), which decides which memory enters each call and how to govern what is stored.
- **Related**: [Context, memory and orchestration](/docs/bits/conversational-ai/session-4/context-memory-orchestration), which compares a buffer, a window and a summary by tokens per turn.
