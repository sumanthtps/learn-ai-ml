---
id: bits-conv-s4-state-loop
title: "State in detail and the per-turn loop"
sidebar_label: "2 · State and the turn loop"
sidebar_position: 2
slug: /bits/conversational-ai/session-4/state-and-the-turn-loop
description: "The six steps every turn runs, and the four kinds of conversation state in detail: dialogue history and how to shrink it, task state as a form, the user profile with privacy by design, and runtime metadata with trace spans."
tags: [bits, conversational-ai]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Every turn runs the same six steps (receive, load, build the prompt, generate, update, log), and those steps are what create and maintain the four records of conversation state.

:::note Source and status
This chapter follows the class meeting of 21 November 2026 and the Lecture 3 slides, from the questions after the three-turn worked example to the end of the state topic. It continues [Why architecture matters](/docs/bits/conversational-ai/session-4/architecture-and-conversation-state). Three code blocks were run with Python 3.12, numpy 2.5.5 and scikit-learn 1.9.1 (the standard library only for the other two). The model is a scripted stand-in. The millisecond split of the 820 ms trace in the third block is an illustration: only the 820 ms total comes from the example. Behaviour of real chat products is described as reported in class and was not re-tested.
:::

:::tip Before you start
- You should know the four kinds of conversation state and the conversation manager: see [Why architecture matters](/docs/bits/conversational-ai/session-4/architecture-and-conversation-state).
- You should know what a token and a context window are: see [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows).
- Reading time about 35 minutes, plus 5 minutes to run the code.
- After this chapter you can list the six steps of a turn and say what each reads and writes, write a message list with roles, shrink a long history three ways, model a task as a form with slots, load a profile selectively and with consent, and read a trace of spans.
:::

## In 30 seconds

Think of a hospital reception desk. When you arrive, the receptionist notes the time and gives your visit a number. She pulls your file, reads it, briefs the doctor, the doctor treats you, and she writes up the visit and logs how long it took. Every visit follows the same six steps. A chatbot turn works the same way: receive, load, build the prompt, generate, update, log. The file has four sections that are kept differently: what was said, where the job stands, who you are, and how the visit went.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Session id | Names the conversation, the same for every turn | `s-81f2` |
| Trace id | Names one turn, new every turn | `t-5c9a` |
| Role | Who a message comes from: system, user, assistant or tool | `{"role": "user", ...}` |
| Reference resolution | Working out what a word like "he" or "that exam" points to | "he" means Ram |
| Intent | The action the user wants done | register a makeup exam |
| Pruning | Dropping the oldest turns to fit the window | Keep the last 6 turns |
| Pending confirmation | The system has asked "shall I go ahead?" and waits | `true` |
| Privacy by design | Collecting and showing as little personal data as possible | Consent flag checked first |
| Span | One timed step inside a trace | `llm.chat`, 550 ms |
| Observability | Being able to see what the system did from its records | Trace of one turn |

## The big picture

<Infographic src="/img/bits-conv/s4-state-per-turn-loop.png" alt="Six boxes in a row: 1 Receive (message and session id, create trace id), 2 Load (history, task state, profile), 3 Build prompt (system, profile, recent history and task), 4 Generate (call the model and tools), 5 Update (append the turn, update slots and step), 6 Log (model version, tokens, latency). Below them an example for the course assistant at turn 3." caption="Read the six boxes left to right. The blue pair gets ready, the yellow pair calls the model, the green pair saves; the box underneath replays turn 3 of the course assistant through them." />

## Questions after the worked example

**Q. How long does the conversation history stay? What is the retention?**

The dialogue history is short-term memory: once you close the session, it goes. Every proprietary product has its own time to live. In a chat product the new-chat button starts a fresh conversation, and the existing conversation is no longer in the context.

Take an example. Yesterday you opened a chat product with personalisation switched off and had a conversation, session one. That conversation sat in the context window of that session only. Today you open session two. With personalisation off nothing from session one is used, and the model does not remember it. To carry anything across, memory must be enabled, and then what is kept is stored in memory. There are three different kinds of long-term memory, discussed later.

Memory does not store every sentence word for word. There are many optimisation techniques: the product summarises the content and remembers the main entities, the nouns, places, names and organisations. The techniques for keeping the main content are covered in the later chapters on memory management.

**Q. So the cache holds everything, and if the user wants something stored, it moves to the database?**

The user does not make that choice by typing it in the chat. It is controlled in the settings, which is what the two documentation pages of the previous chapter explain. You do not need to keep all your personal information. Remove any content that is not required.

:::note Correction
What gets stored is governed by the personalisation and memory settings, and by the product's own rules for what to summarise, not by a sentence typed in the chat.
:::

**Q. How is task state acquired from an ongoing conversation? In the example the intent was identified: is it extracted from the chat?**

Yes. In earlier NLP courses, intent extraction and named entity extraction were done by separate machine-learning algorithms. Here the language model does both on its own. It is trained so that it classifies the intent and recognises the entities without a separate model. Nothing separate runs in the background.

- The **intent** is the action the system must take: here, register for a makeup exam.
- The **slots** are the entities: the course name, the exam name and the reason. These are nouns.

In the example chat the model takes the information from "mid-sem", "makeup exam" and the course code, which are the nouns of the request.

:::note Correction
Intent is the action the user wants done (a verb, such as "register a makeup exam"). The slots are the nouns. A remark in class swaps the two words.
:::

**Q. On every turn, does the conversation manager act as an orchestrator and trigger each state? And is there any logic to keep personal data out?**

Yes, the conversation manager orchestrates each state on every turn. On personal data:

- Product settings give some control, so explore the personalisation options. The basic things are stored anyway.
- Personal information, such as an email address, is personally identifiable information (PII). There are security mechanisms called **guardrails** that keep it from being saved or shown.
- One reported experience: a product that handled medical data was built on Claude models, and the models filtered out personal names by default and kept to the medical record. Guardrails of this kind are built in by default in some models. Test this on your own data and do not treat it as a guarantee.
- Be very careful when you upload any personal document. Filter it first.
- Even with personalisation on, the contents can be restricted. In a chat product such as ChatGPT or Claude you can only use the options the settings offer. When you build your own system there are many more ways to do this.
- How to build a safe system and filter personal information, and much else, comes in the later security and guardrails chapters.

## The six steps of every turn

None of the four records is made by hand. The application creates and updates them by running the same six steps on every turn.

**The two blue steps get ready.**

1. **Receive.** The message arrives with a **session id** and the system creates a **trace id**. The session id says which conversation this is: one session id for the whole session. The trace id is new for every turn. The user message is whatever the user typed. The session id is held in the metadata.
2. **Load.** The system loads the history, the task state and the profile. The application is built so that all of the information goes and sits in these boxes: the history box has the conversation history, the task box names the job (the intent) and its slots, and the profile box is the permanent profile kept in memory.

**The two yellow steps call the model.**

3. **Build the prompt.** The prompt is built from the system prompt, the profile, the recent history and the task.
   - **The profile.** Suppose personalisation is on and you ask Claude to write a code for something. If your profile says Python, it automatically writes Python. If you say "write a code in Java", it writes Java. Without being told, it looks at your profile and history and uses Python. This is what the stored profile buys.
   - **Why only the recent history?** This is pruning, one way to manage the context. Imagine 40 turns of conversation. The old ones are deleted and only the new ones are kept.
4. **Generate.** The model is called, and it may call tools, to produce the answer.

**The two green steps save.**

5. **Update.** This updates the memory state of the AI system, not the model. The model remembers nothing. The system appends the turn, appends the slots and the step.
6. **Log.** Everything is logged per turn: the model, the version, the number of tokens and the latency.

If you converse with a chat product in one session, each exchange is one turn, and each turn runs these six steps.

**The course assistant at turn 3**, step by step:

1. **Receive.** The user says "Yes, the mid-sem one." Session `s-81f2`, trace `t-5c9a`.
2. **Load.** The history says the user wants a makeup exam. The task step is `collect_exam`. The profile language is English.
3. **Build the prompt.** The system prompt, plus the last six turns, plus the task state as a JSON file.
4. **Generate.** The model fills `exam = mid-sem` and asks for the reason.
5. **Update.** `slots.exam = "mid-sem"` and `step = collect_reason`.
6. **Log.** Model, 1,240 input tokens, 58 output tokens, 820 ms.

Almost every conversational AI system runs this loop. It is predefined and runs in the background. The loop loads four kinds of state, and the next sections take them one by one.

## Dialogue history

<Infographic src="/img/bits-conv/s4-state-dialogue-history.png" alt="Left: three bullets on dialogue history, what, why and where. Right: a message list with four entries having roles system, user, assistant and tool. Below: three boxes for ways to shrink a history that grows, sliding window, summarise and retrieve. A note says cache entries expire with a TTL and the database copy supports resume and review." caption="Read the message list on the right from top to bottom: that order is the order of the conversation. The three boxes under it are the three ways to cope when the list outgrows the window." />

The history is the **ordered transcript**: user turns, assistant replies, and tool calls and their results.

It is stored as a message list. Each message has a **role** and a **content**:

- Role `system`: the content sets the persona of the AI system, for example "You are a course assistant."
- Role `user`: the content is the user's query, "I missed the mid-sem."
- Role `assistant`: the reply, "Want a makeup exam?"
- Role `tool`: when the assistant needs to check the exam calendar, it has to access a calendar, for example a Google Calendar. That access is a tool. Tools are covered in a later chapter, so do not be confused about what the `tool` role is for now. The tool message carries a name, `exam_calendar`, and a result, here a makeup date.

The order of the transcript is: user turns, assistant replies, tool calls and results.

### Why keep the history: it resolves references

Take the sentence "Ram went to Bangalore. He ..." Whom does "he" refer to? Ram. In natural language processing this is reference resolution, part of discourse processing. The model does the same with "that exam": from the history it knows that the exam is the mid-sem, so the reference is resolved. This keeps the answer consistent, and it is why a message list is stored in order.

### Where it lives

The history is held in a **cache** for the active session first. That is the short-term memory, and it is fast. A **database** holds the durable transcript, and a database counts as long-term memory.

### What to do when the history grows

The history grows every day and every turn. A model today may have a context window of 2 million tokens, which is quite big. But imagine a window of only 1,000 tokens. You open a session. The system tokens, the user's tokens and the assistant's output tokens from turn 1, turn 2, turn 3, turn 4 and turn 5 all pile up, and then the window is consumed. There are many optimisation techniques for this, and three are shown here:

- **Sliding window.** Keep only the last k turns. The oldest turns are deleted, and the window stays open for new ones.
- **Summarise.** Rather than deleting abruptly, replace the older turns with a running summary. If the old turns took 750 tokens, they might be summarised into something like 100 tokens, or even 10.
- **Retrieve.** Embed the past turns and fetch only the relevant ones, using the retrieval-augmented generation idea.

These are covered in more depth in the chapters on memory management and context engineering.

## Task state: tracking the user's goal

<Infographic src="/img/bits-conv/s4-state-task-state.png" alt="Left: two bullets, classic dialogue state tracking is intent plus slots plus the current step, and explicit state makes the flow reliable, resumable and testable. Below them a JSON task state with intent register makeup exam, step confirm, slots course exam and reason, pending confirmation true and an expiry time. Right: a flow of four boxes, collect slots, confirm, execute, done, with a loop back for slot missing and a path back for no." caption="Read the flow top to bottom: slots are collected until none is missing, the user confirms, the registration is called, and the task is done. A no from the user sends it back to the start." />

The second kind of state is the **task state**.

- It is classic **dialogue state tracking**: the intent, the slots and the current step.
- The intent comes from intent classification, and the slots are the entities from named entity recognition, as in the NLP course. Here both are done by the model.
- **Collect the slots** means asking for the missing fields. To book a flight you must know what, when, where, the time and the date. To send an email to someone you need the name of the person and the mail id of the person. These are the nouns.
- **The state is explicit, not inferred from the history.** That makes the flow reliable, resumable and testable.

In the example the user says "I missed my mid-sem", so the intent is to register for the makeup exam. The task state holds:

- `intent`: `register_makeup_exam`
- `step`: `confirm` (the assistant wants confirmation)
- `slots`: the course name, the exam and the reason
- `pending_confirmation`: `true`
- `expires_at`: a short time ahead. The task expires if the user goes away.

### A paper form

The history is a transcript. If you ask what is still missing for the registration, would you reread the whole transcript or look at a form? Look at a form.

Think back to school or college, when you registered for an exam. You were given a sheet and filled in the name of the student, the registration number, the exam and the semester and year. The task state is like filling in that form. Here it is a makeup exam request drawn as a paper form:

- The title is the intent.
- The slots are the fields: course number, exam, reason. One field is still blank, because it is not yet filled, and the others are filled.
- The step is the progress: where you are in filling it in.
- When the form is confirmed, the system goes ahead and does the work in the background.

## User profile: long-lived memory

<Infographic src="/img/bits-conv/s4-state-user-profile.png" alt="Left: three bullets on the user profile, what, why and load selectively. Right: an example profile record with a user id, tier M.Tech WILP, language en-IN, a preference for concise answers and consent flags for store history true, personalise true and analytics false. Below: four cards titled privacy by design: consent first, minimize, erase on request and never in logs." caption="Read the consent flags in the record on the right: they decide what the system may do, and the four cards under it are the rules that follow." />

The third kind of state, the **user profile**, holds facts about the person that outlast any single conversation. It is personal data kept for a long time. It is long-lived memory.

- **What:** stable facts and preferences that persist across sessions. This is what the personalisation button switches on.
- **Why:** personalisation (language, level) and access control (tier, permissions).
- **Load selectively.** A profile may hold dozens of fields, but only the fields relevant to this turn go into the prompt. Fewer tokens means lower cost, so this is a good optimisation. Personal data that is not needed is never sent to the model, and the personal data that a task needs is sent.

An example record holds a user id (the student), the cohort, the preferred language, a preference (answer style: concise) and consent flags: store history true, personalise true, analytics false. Analytics false means "I do not consent to my data being used for analytics". The record shows privacy by design.

### Privacy by design

1. **Consent first.** Check the flag before storing or using data, and use it only for purposes the user agreed to.
2. **Minimise.** Keep only the fields the assistant needs. Do not collect a field unless the assistant needs it.
3. **Erase on request.** Support deletion of the profile and the history.
4. **Never in logs.** Mask personal data in the traces.

How far to go with privacy is a design choice, and you make it.

## Runtime metadata: observability

<Infographic src="/img/bits-conv/s4-state-runtime-metadata.png" alt="Left: three bullets on runtime metadata, what, why and standard. Right: a table of attributes and example values: trace id, model, prompt version, input tokens 1240, output tokens 58 and latency 820 ms. Below: a waterfall of one trace, a long top bar for the whole turn of 820 ms and shorter bars for load state, retrieve docs, llm chat with a tool call exam calendar inside it, and save state plus log." caption="Read the waterfall top to bottom on a time axis from 0 to 820 ms: the top bar is the whole turn, the longest inner bar is the model call, and the tool call sits inside it." />

The fourth kind of state, the runtime metadata, serves engineers and auditors, not the user. It is for observability and debugging.

- **What:** operational data about each turn, not conversation content. You will find nothing in it about the user's intent, personalisation or private data.
- **Why:** to debug failures, track cost and latency, reproduce answers and satisfy audits.
- **Standard:** OpenTelemetry, an open-source observability standard, names the attributes. Its generative-AI conventions are still in Development status. The hands-on session uses it.

Every turn has a trace id. For that turn the record holds the model, the prompt version, the number of input tokens and output tokens and the latency.

| Attribute | Example value |
| --- | --- |
| `trace_id` | `t-5c9a...` |
| `gen_ai.request.model` | a model name |
| `prompt_version` | `course-assist v12` |
| `gen_ai.usage.input_tokens` | 1240 |
| `gen_ai.usage.output_tokens` | 58 |
| `latency_ms` | 820 |

### One trace per turn, one span per step

One turn took 820 ms. The top bar is the complete span. Under it, one bar per step of the loop: loading the state, retrieving documents, the model chat, and the update. The time for each step is recorded:

- `load_state` is a short span.
- `retrieve_docs` retrieves information, such as the user's personalisation.
- `llm.chat` is the longest. It takes time to understand and generate the content, and since the course assistant must check the exam calendar, the `exam_calendar` tool call sits inside the model chat span.
- `save_state` plus the log is the final span: the update, which writes to the different data stores.

Together the spans make 820 ms.

## The state after turn 3, and a restart

After turn 3 the user said "I missed my mid-sem", the assistant asked about a makeup exam, the user said yes, the assistant asked which exam, and the user said the mid-sem one. Putting the four kinds together for this one short conversation:

- **Dialogue history:** six messages, copied to the database transcript.
- **Task state:** the intent and the entities, held in the database.
- **User profile:** the personalisation, unchanged.
- **Runtime metadata:** the audit logs.

If the server restarts now, any server can reload these four records and ask for the reason. This is how any conversational AI system stores these things. The picture of the four records is in [Why architecture matters](/docs/bits/conversational-ai/session-4/architecture-and-conversation-state).

## Code you can run

### One turn through the six steps

We replay turn 3 from the state after turn 2, so the printed state can be checked against the example.

```python
import json

STORE = {
    "history": {"s-81f2": [
        {"role": "user", "content": "I missed my mid-sem."},
        {"role": "assistant", "content": "Would you like a makeup exam?"},
        {"role": "user", "content": "Yes, for AIMLCZG521."},
        {"role": "assistant", "content": "Which exam: mid-sem or comprehensive?"},
    ]},
    "task": {"s-81f2": {"intent": "register_makeup_exam", "step": "collect_exam",
                        "slots": {"course": "AIMLCZG521"}}},
    "profile": {"u-2291": {"tier": "M.Tech WILP", "language": "en-IN"}},
    "logs": [],
}
SYSTEM = "You are a course assistant."


def stub_llm(messages):
    return {"text": "Thanks. What is the reason for the makeup request?",
            "input_tokens": 1240, "output_tokens": 58, "latency_ms": 820}


def handle_turn(session_id, user_id, text, trace_id):
    history = STORE["history"][session_id]
    task = STORE["task"][session_id]
    profile = STORE["profile"][user_id]
    prompt = [{"role": "system", "content": SYSTEM + " Language: " + profile["language"]}]
    prompt += history[-6:]
    prompt.append({"role": "user", "content": text})
    prompt.append({"role": "system", "content": "Task state: " + json.dumps(task)})
    result = stub_llm(prompt)
    history.append({"role": "user", "content": text})
    history.append({"role": "assistant", "content": result["text"]})
    if task["step"] == "collect_exam" and "mid-sem" in text.lower():
        task["slots"]["exam"] = "mid-sem"
        task["step"] = "collect_reason"
    STORE["logs"].append({"trace_id": trace_id, "session": session_id,
                          "input_tokens": result["input_tokens"],
                          "output_tokens": result["output_tokens"],
                          "latency_ms": result["latency_ms"]})
    return result["text"], len(prompt)


reply, n_messages = handle_turn("s-81f2", "u-2291", "Yes, the mid-sem one.", "t-5c9a")
print("messages in prompt:", n_messages)
print("reply:", reply)
print("history length:", len(STORE["history"]["s-81f2"]))
print("task:", json.dumps(STORE["task"]["s-81f2"]))
print("log:", json.dumps(STORE["logs"][-1]))
```

**Reading the output.**

- `messages in prompt: 7`: one system message, the 4 earlier history messages, the new user message and the task-state message.
- `history length: 6`: 3 user and 3 assistant messages, as in the worked example.
- The task now shows `"exam": "mid-sem"` and `"step": "collect_reason"`, the update of step 5.
- The log holds 1,240 input tokens, 58 output tokens and 820 ms. A missing log would mean step 6 was skipped and the cost of that turn could not be audited.

**Line by line.**

- `history[-6:]` is the sliding window: only the last 6 messages enter the prompt. The history has 4 here, so all are sent.
- The task state is sent with `json.dumps`, so the model sees explicit state and need not infer it from the history.
- The state is updated after the call, so a failed call leaves the stores unchanged.

### Three ways to shrink a history

We build a 35-turn history in which the course code appears early. The later turns are about lab schedules. Then we test which strategy still holds the course code for a question about it.

```python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

early = [
    "I want a makeup exam for the mid-sem.",
    "Noted. Which course code is it?",
    "My course code is AIMLCZG521.",
    "Thanks. What is the reason you missed it?",
    "I was in hospital on the exam day.",
]
later = []
for week in range(1, 16):
    later.append("Is the lab for week " + str(week) + " on Saturday?")
    later.append("Yes, the week " + str(week) + " lab is on Saturday morning.")
texts = early + later
turns = [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(texts)]
question = "Which course code did I give for the makeup exam?"


def words(messages):
    return sum(len(m["content"].split()) for m in messages)


def has_code(messages):
    return any("AIMLCZG521" in m["content"] for m in messages)


print("turns:", len(turns), "| words:", words(turns))

window = turns[-6:]
print("sliding window, last 6 turns:", words(window), "words | keeps the course code:", has_code(window))

summary = [{"role": "system", "content": "Summary: the student wants a makeup exam for the mid-sem of AIMLCZG521 after a hospital stay."}]
print("summary plus last 6 turns:", words(summary + window), "words | keeps the course code:", has_code(summary + window))

vec = TfidfVectorizer().fit([t["content"] for t in turns] + [question])
matrix = vec.transform([t["content"] for t in turns])
scores = (matrix @ vec.transform([question]).T).toarray().ravel()
for k in (2, 3):
    best = sorted(int(i) for i in np.argsort(-scores)[:k])
    retrieved = [turns[i] for i in best]
    print("top", k, "turn numbers:", best, "| keeps the course code:", has_code(retrieved + window),
          "|", words(retrieved + window), "words")
print("scores of turns 0 to 3:", [round(float(x), 3) for x in scores[:4]])
```

**Reading the output.**

- The full history is 35 turns and 290 words. The last 6 turns are 51 words, but they do not hold the course code. The sliding window is cheap and it lost the one fact the question needs.
- The summary plus the last 6 turns is 67 words and keeps the code, because the summary was written to keep it.
- Retrieval with the top 2 turns (numbers 0 and 1) costs 65 words and misses the code. The top 3 (0, 1 and 2) costs 70 words and finds it. The scores explain why: turn 1 scores 0.442 and turn 0 scores 0.33, both above turn 2 at 0.301. Turn 1 shares the words "course code" with the question, but it only asks for the code. The turn with the answer ranks third.

**Line by line.**

- `matrix @ vec.transform([question]).T` takes the dot product of each turn with the question. The vectors are normalised, so each score is a cosine similarity.
- The summary is written by hand here. A real system asks the model to write it, and the summary can drop a fact just as the window did.

This is a small, scripted case. It shows that no strategy is free: a window loses old facts, a summary depends on what was kept, and retrieval depends on a good ranking and on the choice of k. Test the strategy on your own questions.

### A task form, a selective profile, masked logs and spans

We model the task as a form, load only the profile fields a turn needs, mask personal data before it reaches a trace, and print a span table whose total is 820 ms.

```python
import json
import re

REQUIRED = ["course", "exam", "reason"]
task = {"intent": "register_makeup_exam", "step": "collect_reason",
        "slots": {"course": "AIMLCZG521", "exam": "mid-sem"},
        "pending_confirmation": False, "expires_at": 1800}


def form(task):
    for name in REQUIRED:
        value = task["slots"].get(name, "")
        print(("  " + name + ":").ljust(10), value if value else "[blank]")
    print("  step:", task["step"])


print("form after turn 3:")
form(task)
task["slots"]["reason"] = "medical"
task["step"] = "confirm"
task["pending_confirmation"] = True
print("form after turn 4:")
form(task)
print("expired at t=2000?", 2000 > task["expires_at"])

profile = {"user_id": "u-2291", "tier": "M.Tech WILP", "language": "en-IN",
           "preferences": {"answer_style": "concise"},
           "consent": {"store_history": True, "personalize": True, "analytics": False}}


def profile_for_prompt(profile, needed):
    if not profile["consent"]["personalize"]:
        return {}
    return {k: profile[k] for k in needed if k in profile}


print("sent to model:", json.dumps(profile_for_prompt(profile, ["language"])))
print("fields held but not sent:", sorted(set(profile) - {"language"}))
profile["consent"]["personalize"] = False
print("personalisation off, sent:", profile_for_prompt(profile, ["language"]))


def mask(text):
    text = re.sub(r"[\w.]+@[\w.]+", "<email>", text)
    return re.sub(r"\b\d{10}\b", "<phone>", text)


raw = "Mail asha.k@example.com or call 9876543210 about the makeup exam"
print("raw:   ", raw)
print("masked:", mask(raw))

spans = [("load_state", 0, 60), ("retrieve_docs", 60, 190), ("llm.chat", 190, 740), ("save_state + log", 740, 820)]
for name, start, end in spans:
    print(name.ljust(18), str(end - start).rjust(4), "ms")
print("turn total:", spans[-1][2] - spans[0][1], "ms")
```

**Reading the output.**

- After turn 3 the form has `reason: [blank]` and the step `collect_reason`. After the reason is given, it reads `medical` and the step is `confirm`. The form answers "what is still missing?" in three lines, without reading the transcript.
- A check at time 2000 against `expires_at` of 1800 prints `True`: the task has expired.
- The model is sent only `{"language": "en-IN"}`. Four fields (`consent`, `preferences`, `tier`, `user_id`) were held and not sent. With personalisation off, nothing is sent: `{}`.
- The mask turns the email into `<email>` and the phone number into `<phone>`, so the trace keeps the shape of the message without the personal data.
- The spans total 820 ms. The split (60, 130, 550 and 80 ms) is an illustration. Only the 820 ms is from the example.

**Line by line.**

- `profile_for_prompt` checks the consent flag first and only then picks fields. Consent first and load selectively are two lines of code.
- The regular expression for a phone number matches exactly ten digits. Real systems need a proper PII detector, since phone formats and names vary. This is a sketch.

## Common mistakes

- **Inferring the task state from the transcript each turn.** It feels simpler, because the history is already there. It makes the flow hard to test and resume. Keep an explicit task record with intent, slots and step.
- **Sending the whole profile on every call.** It feels safe to send everything. It wastes tokens and exposes personal data the task does not need. Load only the fields this turn needs, after checking consent.
- **Pruning by a fixed window and trusting it.** It feels tidy. The second code block shows a window losing the one fact the question needed. Combine a window with a summary or retrieval, and test it.
- **Putting message text in the trace.** It feels useful for debugging. Traces live for the audit period and many people read them. Keep operational data in the trace and mask personal data.
- **Mixing up session id and trace id.** Both look like random strings. The session id is the same for every turn of a conversation, and the trace id is new for every turn. Using one for the other makes either history or debugging impossible.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Name the six steps of a turn and say which two get ready, which two call the model and which two save.</summary>

Receive and load get ready. Build the prompt and generate call the model. Update and log save. The session id and trace id are set at receive; history, task state and profile are read at load; update appends the turn and the slots and step; log writes the model, tokens and latency.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> What are the four message roles, and what does each carry?</summary>

`system` carries the instructions and persona. `user` carries what the user said. `assistant` carries the model's reply. `tool` carries the result of a tool call, such as the exam calendar.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> In "Ram went to Bangalore. He took a train", what resolves "he", and which kind of state supports it in a chat?</summary>

Reference resolution links "he" to Ram. In a chat it is the dialogue history, kept as an ordered message list, that lets the model resolve "that exam" or "he" to the earlier turn.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A student asks for their profile to be erased but wants the pending registration to go ahead. Which records change, and which do not?</summary>

The user profile is erased, and the history too if requested. The task state stays so the registration can finish. The audit trace stays for the audit period, but it must already hold no personal data, because personal data is masked before it is logged.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> The retrieval strategy with the top 2 turns missed the course code in the code block, and the top 3 found it. What does that teach about retrieval for history, and how would you choose k?</summary>

Retrieval ranks turns by similarity to the question, and the turn holding the answer is not always the most similar turn. Here two turns that talk about the code ranked above the turn that states it. Choose k by testing on real questions from your own conversations and measuring how often the needed turn is in the top k, and weigh each extra turn against its token cost.

</details>

## Go deeper

- OpenTelemetry generative-AI semantic conventions, for the attribute names (Development status at the time of the class). Not re-opened for this chapter.
- The conversation-state guide of a model API and the memory page of a chat product, as in the previous chapter. Not re-opened.
- Packer et al. (2023), Government of India (2023) and European Union (2016), cited for the user profile and privacy by design.
- Kleppmann (2017), cited for the trace spans.

## Check yourself

- I can list the six steps of a turn and say what each reads and writes.
- I can tell a session id from a trace id.
- I can write a message list with the four roles.
- I can name three ways to shrink a history and say how each can fail.
- I can model a task as intent, slots, step, pending confirmation and expiry.
- I can load only the profile fields a turn needs, after checking consent.
- I can say what goes in runtime metadata and what must stay out of it.

## Where to go next

- **Next chapter**: [Context, memory and orchestration](/docs/bits/conversational-ai/session-4/context-memory-orchestration), which assembles the context for each call within a token budget and chooses between a workflow, a router and an agent loop.
- **Related**: [Why architecture matters](/docs/bits/conversational-ai/session-4/architecture-and-conversation-state), the first half of this topic. Classes after this one have no recording yet.
