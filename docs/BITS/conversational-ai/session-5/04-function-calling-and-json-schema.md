---
id: bits-conv-s5-function-calling
title: "Function calling and JSON Schema"
sidebar_label: "4 · Function calling"
sidebar_position: 4
slug: /bits/conversational-ai/session-5/function-calling
description: "Why a model needs tools, JSON Schema as the contract, who calls the function, how to define tools well, parallel against sequential calls, and the home-loan EMI example."
tags: [bits, conversational-ai]
---

import Infographic from '@site/src/components/Infographic';
import BitsToolCallLab from '@site/src/components/viz/BitsToolCallLab';

**In one line.** A language model cannot run code, so it writes a structured request ("call this function with these arguments"), the application checks and runs it, and the model turns the result into an answer: the model decides, the application executes.

:::note Source and status
- This chapter follows class meeting 5 (28 November 2026), from the answer about where model details come from to the end of the function-calling topic and its questions.
- The recording had no quiz.
- The code blocks, the lab, the practice questions and the notes marked "Added for this site" are not from the class.
- The code was run with Python 3.12, numpy 2.5.5, jsonschema 4.26.0 and Pydantic 2.14.4, and needs no model and no network.
- The model in the demos is a scripted stand-in, so the demos prove what the application does, not what a real model chooses.
- The class notebook was not run here.
- The provider names in the table were stated in class; only Anthropic's use of "tool use (also called function calling)" was checked, on its documentation page, on 28 November 2026.
- Prices and model versions were not part of this topic.
:::

:::tip Before you start
- You should know why free-form text is hard to use in programs and how a JSON Schema constrains a reply: see [Structured outputs and design](/docs/bits/conversational-ai/session-3/structured-outputs).
- You should know that the application, not the model, keeps state and builds the prompt each turn: see [Architecture and conversation state](/docs/bits/conversational-ai/session-4/architecture-and-conversation-state).
- You should know what a token is and why output costs money: see [Token economics](/docs/bits/conversational-ai/session-5/token-economics).
- Reading time about 35 minutes, plus 5 minutes to run the five code blocks.
- After this chapter you can write a JSON Schema for a reply, say which steps of a tool call the model does and which the application does, write a tool definition a model can use, and decide between parallel and sequential calls.
:::

## In 30 seconds

- Think of a clerk who has read every book but has no phone, no calculator and no access to your account.
- Ask the clerk for today's weather and the clerk can only guess.
- Give the clerk a menu of services ("weather", "EMI calculator"), and the clerk can say "please call the EMI service with these three numbers".
- You, the manager, make the call and read the answer back.
- The clerk then writes a friendly reply.

- That is function calling.
- The clerk is the model, the menu is the list of tool definitions, and you are the application.
- The model never presses the button itself.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Stateless model | A model that keeps no memory and has no outside knowledge between calls | It cannot know today's weather |
| JSON | A text format for labelled data that programs read reliably | `{"temperature": 22}` |
| JSON Schema | A written contract for the shape of a JSON document | `temperature` must be a number |
| Function calling | The model answers with a structured request (tool name and JSON arguments) instead of prose | `calculate_emi` with three numbers |
| Tool | A function the application offers to the model, with a name, a description and an input schema | `calculate_emi` |
| Tool definition | The text the model reads about a tool: name, description, parameters | See the EMI example below |
| Parallel calling | Several independent tool requests sent together | Weather and stock price at once |
| Sequential calling | Requests that must run in order because one needs the other's output | Find the order, then e-mail it |
| Pydantic | A Python library that checks data against a declared shape | Rejects `"40 lakh"` for a number |
| Constrained generation | Forcing the model's output into a fixed format while it writes | Libraries such as Instructor, Outlines, Guidance, LMQL |

## The big picture

```mermaid
flowchart LR
  U["User asks:<br/>EMI for 40 lakh?"] --> A["Application<br/>holds the tools"]
  A -->|"1 prompt + tool definitions"| M["Model"]
  M -->|"2 request: tool name + JSON arguments"| A
  A -->|"3 validate and run the function"| F["Function, API or database"]
  F -->|"result"| A
  A -->|"4 send result back"| M
  M -->|"5 final answer in words"| A
  A --> U
```

**Figure: the model decides which function and writes the arguments. Only the application touches the function.**

## Where to find the details of a model

**Question.** Where can a reader find the facts about each model, such as size and context window?

- Closed (frontier) models do not disclose everything.
  - For the OpenAI models, use the OpenAI website.
  - For Claude, use the Claude website.
  - For Gemini, use Google's.
- For open models, many websites carry details. Hugging Face lists open models, and Ollama lists the open models it can run.
- No single source gives the whole picture.
- The comparison tables in these notes were taken from each provider's website.
  - They were prepared in October, and what the providers published in October is what was used.
  - Nothing was updated after October.

:::note Correction
The recording has "go to cloud website" for Claude. The product name is Claude.
:::

## What comes next: tool integration and function calling

- The next topic is tool integration and function calling.
- It belongs to the course's Lecture 4 content. The class meeting numbers on this site differ from the course's lecture numbers.

## Why a model needs tools

Start with two facts about every language model.

- A plain language model is **stateless**: it does not remember earlier calls.
- It has **no external knowledge**: it knows only what was in its training data.
- Memory can be added later, as short-term and long-term memory. These are extra components added around the model.
- External knowledge arrives through **tools**. A tool is the way to give the model access to the external world.

### A weather question

1. Ask the model: "What is the current weather in Bangalore?"
2. Without help it says it does not know the current weather.
3. Now connect the model to a weather API (any weather portal or app). It can fetch the result and give a response.
4. That means the application must give the model access to go and get connected with the weather app.
5. A weather app is software. So the model has to connect with outside software.

In words: a model alone only talks. A model with tools can reach live data.

### Why the model must speak a standard format

- When the model connects to outside software, the data must be exchanged in a standard format.
- A language model understands and writes natural language.
  - Ask ChatGPT, Claude or any model the same question again and you get the same answer in different words.
  - The sequence of words is never exactly the same.
- That is a strength for people: the model writes natural replies, better than a human would, in a new phrasing each time.
- Other software and other APIs cannot read natural language. They need a rigid, standard format.
- So the model is restricted to produce **JSON** (JavaScript Object Notation). JSON is a formal contract between the model and the software.

### The plan for this topic

1. JSON Schema first. It is a must before function calling.
2. Then function calling itself.
3. Then how to write very good tool definitions.
4. Then parallel and sequential function calling.
5. Constrained generation, which was covered in the second class meeting (how to control responses), is revisited.
6. After this part A comes ReAct, the framework that is the base of any AI agent: see [ReAct and production agents](/docs/bits/conversational-ai/session-5/react-agents).

## The structured output problem

**Why do we want a structured output?**

- When a model is integrated into real software (APIs, databases, automation pipelines), the software needs machine-readable output, not natural language.
- A chat product may write "22" or "twenty-two", and it is free to do either. That is a basic quality of a language model.
- A machine is strict. When you write a function or call another API, a number must be a number and a string must be a string.

For the weather reply the machine wants this exact structure:

- `location` is a string.
- `temperature` is 22 degrees, as a number.
- `unit` is Celsius, nothing else.
- `condition` is "partly cloudy", as a string.

**Rule.** Whenever the model's reply is read and processed by a program rather than a person, use JSON.

- A person can read paragraphs. Software connected to the model cannot read large paragraphs or free formats.
- JSON gives a rigid, predictable blueprint that software can parse with 100% reliability, because the structure is always the same.
- Numbers are always numbers, not strings. A number never arrives as ten characters of text.
- With this structure, validation is easy and parsing is easy. The reply plugs into databases, APIs and user interfaces with no parsing ambiguity.

In words: free text is for people, JSON is for programs.

<Infographic src="/img/bits-conv/s5-tool-structured-output-problem.png" alt="Two panels: the problem with free-form model output (format varies, no type safety, brittle regex) and the structured JSON solution with a location, temperature, unit and condition object" caption="Where to look: 1. Left panel: five ways free text breaks automation. 2. Right panel: five gains from structured JSON. 3. The red JSON object at the bottom right is the weather reply the program wants. Figure from the course deck." />


:::note Correction
- The recording says JSON "parses with 100% reliability".
- Parsing a well-formed JSON text is exact.
- Whether the model writes well-formed JSON with the right fields is a separate matter, and that is why validation is still needed (see the round trip below).
:::

## JSON Schema: the contract between the model and the application

- JSON Schema is the structured-output format accepted by all the main models. It is a vocabulary that lets you annotate and validate JSON documents.
- **Why the word contract?** In software engineering a contract defines preconditions (which inputs are accepted), postconditions (which outputs are generated) and invariants (the rules that always hold). A JSON Schema does exactly this for model outputs.

### The weather schema

Here is the weather example, in the words of the contract.

- `location`: type string.
- `temperature`: type number only.
- `unit`: restricted to an enumerated list, either Celsius or Fahrenheit.
- `condition`: type string.
- `required`: `location`, `temperature` and `unit` are mandatory. `condition` is optional.

- What the schema ensures is **type safety**.
- Numbers are always numbers.
- The enumeration restricts the unit to the two allowed values.

Worked example, six replies against that schema (Code block 1 prints them):

1. A reply with all four fields passes.
2. A reply without `condition` passes, because it is optional.
3. `temperature` as the text `"22"` fails: it must be a number.
4. `unit` as `kelvin` fails: it is not in the list.
5. A reply without `temperature` fails: a required field is missing.
6. `temperature` 2200 passes, because 2200 is a number. The schema checks shape, not truth.

In words: the schema guarantees the shape of the reply, and never that the values make sense.

<Infographic src="/img/bits-conv/s5-tool-json-schema-contract.png" alt="The weather schema with location, temperature, unit as an enum of 'celsius' and 'fahrenheit', condition and the required list, beside four schema enforcement benefits" caption="Where to look: 1. Left box: the weather schema, with the enum and the required list. 2. Right box: type safety, validation, native support and reliability. 3. Last line: schema-valid output still needs business-rule checks. Figure from the course deck." />


- OpenAI, Anthropic and Google enforce this schema natively. Native support gives a lot of reliability.
- The JSON Schema is an application contract. Models are very good at generating and understanding it.
- In the second class meeting, the same idea appeared as constrained output control. You can do it with a JSON Schema too.

## What function calling is

Start from ordinary programming. Every programmer knows functions in C, Java or Python.

1. In C you write `void main`, declare `int a, b`, and call a function `add` with the parameters `a` and `b`.
2. Then you write the function definition: `void add` receives the two integers, adds them and prints the result.
3. The first part is the **function call**. The second is the **function definition**.

**Question.** Then why is there a special name, "function calling", for models? Who is calling the function?

- In C, the program flow calls the function. You declare "get the value of A, get the value of B", and during the flow `add` is called.
- With a model, the model chooses to call the function. That is why it is a different idea.

:::note Correction
- In class, a question about instruction fine-tuning against an "LLM app contract via Pydantic" was not answered and was left for the break.
- It is not a function-calling question.
- Pydantic's role in function calling is explained below, where the application validates the arguments.
:::

<Infographic src="/img/bits-conv/s5-tool-timeline.png" alt="A timeline of function calling from 2023 Q2 to 2025-26: OpenAI function calling, parallel calls and Gemini, Anthropic tool use, strict structured outputs, the Model Context Protocol and its move to the Linux Foundation" caption="Where to look: 1. Left box: what function calling is, in three lines. 2. Right column, top to bottom: the dated milestones. 3. Dates are as the deck lists them and were not checked against vendor pages." />

### The full round trip

A round trip has numbered steps. Follow numbers 1, 2, 3 and 4 in the figure.

- Take the application you use: the ChatGPT screen is an application. This application is built on top of a model.
- Suppose you build a weather chatbot. In the application you stack all the outside APIs: weather API one, two and three, and other portals.
- The user asks: "What is the weather in Bangalore today?" The question goes to the application, as it does when you type into the chat section of ChatGPT.
- The application sends the prompt together with the **function declarations**.
  - The application turns the user's prompt into slots: what the question is, what the intent is, what the user wants to find.
  - That detail goes in the declaration.
- The application has, say, ten functions already. The model decides which one to call, based on the question.
- **The model does not run anything.** It chooses the function and writes the arguments as JSON.
- The application validates the arguments and executes the function. The function connects with an API, with code or with a database, and gets the result.
- The result goes back to the model (step 3 in the picture).
  - The model is very good at writing natural responses.
  - It writes the answer, and the final answer goes to the user.

The steps, written plainly:

1. The application sends the prompt plus the function declarations.
2. The model picks the function and returns its name and the JSON arguments. It runs nothing.
3. The application validates the arguments, runs the function or the API, and sends the result back.
4. The model uses the result to write the final answer.
5. The application returns the answer to the user.

<Infographic src="/img/bits-conv/s5-tool-round-trip.png" alt="Swim-lane diagram with User, Application and Model columns: numbered arrows 1 to 4 carry the prompt plus function declarations, the function name plus JSON arguments, the API result and the final answer" caption="Where to look: 1. Follow the numbered blue circles 1 to 4. 2. Arrow 2 returns only a name and arguments: the model runs nothing. 3. The application box validates and runs the function. 4. Right panel: who does what. Figure adapted from the Gemini function-calling guide, as the deck credits it." />


```mermaid
sequenceDiagram
  participant U as User
  participant A as Application
  participant M as Model
  participant T as Function or API
  U->>A: What is the weather in Bangalore today?
  A->>M: prompt plus function declarations
  M-->>A: get_weather with city Bangalore
  Note over A: validate the arguments
  A->>T: run the function
  T-->>A: result as JSON
  A->>M: result
  M-->>A: final answer in words
  A-->>U: final answer
```

**Figure: the model decides and the application executes.**

**The key idea: the model decides, and the application executes.**

- Steps one to four together are called **tool calling**. A tool can be an API, a database or code.
- The function-calling flow has five steps.
  - The developer's application receives the prompt and sends it to the model.
  - The model decides which function to call.
  - The application, which sits between the user and the model, executes the function and gives the result to the model.
  - The model frames the answer and gives the final response.

<Infographic src="/img/bits-conv/s5-tool-five-steps.png" alt="A five-step sequence between Developer and Model for 'What's the weather in Paris?': tool definitions plus messages, tool call get_weather('paris'), execute function code returning a temperature of 14, results sent back, final response 'It's currently 14 degrees C in Paris'" caption="Where to look: 1. Steps 1, 2, 4 and 5 cross between developer and model. 2. Step 3 stays on the developer side: the function runs there. 3. Right column: the same five steps in words. Figure and flow from the OpenAI function-calling guide, as the deck credits it." />


Code block 4 reproduces this flow in plain Python, with a stand-in for the model.

:::note Correction
The recording gives "four" numbered arrows and "five" steps for the same flow. Both are right: the picture numbers four arrows between application, model and function, and the flow also counts the user's question and the final reply.
:::

## Tool definition best practices

In real production you must name the functions well, because the model chooses which function to execute.

- In C or Java you could write `F1` instead of `add`. In school, programmers write `fun1`, `fun2` and so on.
- In production they insist on meaningful names, so that a reader understands what the function is for. That is for the human reader, not for the compiler.
- A model acts like a human reader here.
  - It understands and writes natural language.
  - There are no deterministic steps like in a C program: the model chooses a function each time a user query arrives.

The rules:

1. **Use clear, descriptive names.** Good: `search_customer_by_email`. Bad: `do_thing`, `process_data`.
2. **Do not skip the parameter descriptions.** Do not make the model guess anything. Give a clear description in triple quotes, with the expected format and examples.
3. **Use enums** wherever the values come from a fixed list.
4. **Mark required and optional parameters.** In the weather example `location`, `temperature` and `unit` are required and `condition` is optional.
5. **Add validation ranges** for numeric inputs.
6. **Keep the number of functions small.** If an application has 100 function definitions, the model can still call the right one when names and descriptions are good.
   - If they are poor, it will call the wrong function.
   - A model can technically hold many functions, but fewer than 20 is the advice.

<Infographic src="/img/bits-conv/s5-tool-definition-dos-donts.png" alt="Two columns: tool definition dos (clear names, parameter descriptions, enums, required fields, validation ranges) and don'ts (vague names, no descriptions, free text for fixed values, no required marks, dozens of tools), with a critical insight line about descriptions" caption="Where to look: 1. Green column: five rules to follow. 2. Red column: the matching mistakes. 3. Bottom line: detailed descriptions matter most; ask whether a person could call the function from the schema alone." />

:::note Correction
- The recording's figure for how many functions a model can technically hold is unclear in the transcript, so no number is given here.
- The advice of fewer than 20 is clear.
- Code block 3 shows one reason: every tool definition is text that is sent in every prompt.
:::

Worked example: Code block 3 prints a good definition for `calculate_emi` at 631 characters and a poor one for `calc` at 243 characters with 0 parameter descriptions. Twenty definitions like the good one are 12,620 characters in every prompt.

In words: a good definition costs more text, so spend it where it helps and keep the list short.

### What each provider calls it

| Provider | Name used | Schema |
| --- | --- | --- |
| OpenAI | function calling | strict JSON Schema |
| Claude (Anthropic) | tool use, also called function calling | strict JSON Schema |
| Gemini | function calling | strict JSON Schema |
| Open models | tool call parsers | grammar-based |

- Because the schemas are JSON schemas, the proprietary models enforce them strictly. In open models the schema is grammar-based.
- All of them can call functions in parallel.

:::warning Not confirmed
Only the Claude row was checked against a vendor page (Anthropic's tool-use overview, 28 November 2026, which says tool use is also called function calling and that the application runs client tools). The other rows are as stated in class.
:::

<Infographic src="/img/bits-conv/s5-tool-provider-table.png" alt="A provider comparison table with feature name, maximum tools, parallel calls and strict schema for OpenAI, Claude, Gemini and open models run with vLLM" caption="Where to look: 1. One row per provider. 2. Parallel column: all three hosted providers say yes. 3. Strict schema column: the open-model row relies on grammars (XGrammar). Deck figures dated October 2026, not checked here; the deck says limits change often." />


## Parallel function calling

- When the model needs several independent tools, it can request them at the same time instead of one after another.
- Example: "Tell me today's weather and the current stock price of Apple."
  - These are two independent questions.
  - The model needs two tools, a weather API and a stock-price API.
  - Neither depends on the other, so the system can run them simultaneously.
- **Sequential** calling is for dependent operations.
  - Example: "Find my order and then send the order details to my e-mail."
  - Step one finds the order.
  - Step two needs the order number from step one, then sends the details.
  - Tool 2 needs the output of tool 1, so the operations must happen in order.
  - Searching a database and sending the results by e-mail is the same pattern.
- Parallel calling is for independent actions.

### Sequential against parallel timing

Take the query "check my calendar and get the weather". Suppose the calendar call takes 500 milliseconds and the weather call takes 800 milliseconds.

1. Sequential: wait 500 ms for the calendar, then 800 ms for the weather. Total $500 + 800 = 1300$ ms.
2. Parallel: start both together.
   - The slower one decides the end.
   - Total $\max(500, 800) = 800$ ms.
3. Saved: $1300 - 800 = 500$ ms.

$$
T_{\text{sequential}} = \sum_i t_i, \qquad T_{\text{parallel}} = \max_i t_i
$$

In words: one after another you add the times, together you wait only for the slowest.

- The application developer has to decide whether execution is parallel or sequential.

<Infographic src="/img/bits-conv/s5-tool-sequential-vs-parallel-timing.png" alt="Two stacked flows for the query 'check my calendar and get the weather': sequential totals about 1,300 ms, parallel totals about 800 ms and is about 38 percent faster" caption="Where to look: 1. Left: calendar 500 ms then weather 800 ms, added up to about 1,300 ms. 2. Right: both start together, so the wait is the slower call, 800 ms. 3. Footnote: parallel works only when the calls are independent." />


:::note Correction
- The recording's total for the sequential case reads "300", which is a speech slip.
- The sum is 1300 ms.
- The class gave the parallel total as 800 ms.
:::

Code block 5 reproduces these numbers.

## Constrained generation libraries

- The libraries seen in the second class meeting are Instructor, Outlines, Guidance and LMQL. Use them when you want a model to produce a structured answer.
- Example: the location is Paris, the temperature is 22, the unit is Celsius. The model must not randomly change the format.
- We do not want "Today the temperature in Paris is 22 degrees centigrade", and we do not want any natural-language reply. We want the reply always to be the structured object.
- In that case, take the help of the constrained-generation libraries.

<Infographic src="/img/bits-conv/s5-tool-constrained-libraries.png" alt="A table of four constrained-generation libraries, Instructor, Outlines, Guidance and LMQL, with approach, best use case and 2026 status" caption="Where to look: 1. One row per library. 2. Approach column: what each one does. 3. Last column: only LMQL is marked research-only. Statuses are the deck's own and were not checked here." />

:::note Correction
The recording is garbled here ("duty scenario, larger pedantic"). The sense is that Instructor works with Pydantic models, which is the same validation library used in the code below.
:::

## Native support, and how the model knows which tool to call

- OpenAI, Anthropic and Gemini have native function calling. Other models rely on the libraries above.
- **Question.** How does a model know which tools to call?
- The model reads the description of each function in the tool definitions. It reads the user query and chooses the function whose description fits.
- **What if the description is not good?** Then the model may call some other function at random, hallucinate, or answer on its own.

<Infographic src="/img/bits-conv/s5-tool-decision-matrix.png" alt="A decision matrix mapping six scenarios, such as hosted APIs, Pydantic-heavy code, self-hosted open models and prototyping, to a recommended approach and the reason" caption="Where to look: 1. Read each row from scenario to approach to reason. 2. Hosted APIs point to native function calling. 3. Self-hosted open models point to Outlines. Figure from the course deck." />

<Infographic src="/img/bits-conv/s5-tool-overhead-tradeoffs.png" alt="Three cards comparing the overhead of native function calling, local constrained generation and the Instructor wrapper, with a general principle to start native and add a library only for a specific need" caption="Where to look: 1. Green card: native calling adds no extra calls. 2. Orange card: constrained generation masks tokens and needs self-hosting. 3. Blue card: each failed validation in Instructor costs another full model call. 4. Bottom box: the general principle." />


## The home-loan EMI example

The hands-on part follows one story.

- Riya is a software engineer and a student.
  - She is buying her first house.
  - Her bank manager says: 40 lakh rupees (1 lakh is 100,000), 8.5% interest, 20 years.
- Riya wants to know what her EMI (equated monthly instalment) will be and whether she can afford it.

### The problem: a model cannot do everything

- A language model is a text predictor.
  - It was trained on a large, fixed snapshot of text.
  - Given some input text, it predicts the most likely next words.
- That makes it excellent with language. It also leaves gaps that no amount of clever prompting can close.
- **No live data.** Knowledge is frozen at the training cutoff. "What is the weather in Bangalore right now?" or "What is today's home-loan rate?" cannot be answered, because the model has only its frozen training data.
- **No reliable exact calculation.** It predicts digits as tokens and does not run arithmetic. "What is the EMI on 40 lakh at 8.5% for 20 years?"
- **No private data.** It has never seen your systems. "What is my outstanding loan balance?"
- A bigger model does not remove these gaps. They are closed by letting the model ask your code to do what it cannot do itself.

:::note Added for this site
The course material counts a fourth gap: a model has no actions in the world, because its only output is text. For example, "Submit my loan application" needs a tool.
:::

### Text-only against tool-using

- **Text-only model:** the model answers from memory, from whatever was in its training data. It is stale, or it makes things up (hallucinates).
- **Tool-using model:** the model is told which tools exist. When it needs one, it asks for it, and your application runs the real code.
- In the text-only case the user talks directly to the model.
- In the tool case the user talks to the application: your chatbot, your ChatGPT or your Claude chat screen. The application talks to the model.
- Example: the model writes "please call `get_weather` with city Bangalore".
  - The application runs `get_weather`, gets the result in JSON, and returns it to the model.
  - The model rewrites that JSON as a sentence: "It is 24 degrees centigrade and raining in Bangalore."

### How the model knows which function: the description

The application has a function `calculate_emi`.

- To calculate an EMI it needs three inputs: the principal amount (a float), the annual rate (a float) and the number of years (an int).
- Inside triple quotes goes what the function does. This description is very important: it is how the model chooses which function to use and tells the application to use it.
- The description says clearly: "Calculate the monthly EMI for a home loan. Use this whenever the user wants an EMI, a monthly payment or the total interest on a loan." Then it lists the arguments: the principal amount, the annual rate and the years.
- The description is mandatory. Without it the model may call the wrong function, say "I don't know", or hallucinate.

**Question.** Does the model use semantic matching to understand the descriptions?

- It reads the user prompt and understands what the prompt asks.
  - Then it reads the description of each function.
  - With ten functions in the application, it reads all ten descriptions and chooses.
- How this works inside the model was not covered.

### Who decides

1. The developer writes a set of functions in the application. The developer does not know what the user will ask.
2. Based on the user prompt, the model decides which function the application has to execute.
3. If the user query needs no function, the model answers on its own.
4. So the description is very, very important.

### The chatbot that cannot count

- Ask a model directly: "What is the monthly EMI for a 40,00,000 home loan at 8.5% annual interest for 20 years? Reply with just the EMI amount."
- It understands the English perfectly, but it cannot do the maths. Run it and you will get a wrong answer.
- The right answer is the one the function calculates.

Worked example by hand, the same numbers the function uses:

1. Monthly rate: $r = 8.5 / 12 / 100 = 0.00708333$.
2. Number of instalments: $n = 20 \times 12 = 240$.
3. Growth factor: $(1 + r)^{n} = 5.441243$.
4. Top of the fraction: $4\,000\,000 \times 0.00708333 \times 5.441243 = 154\,168.54$.
5. Bottom of the fraction: $5.441243 - 1 = 4.441243$.
6. EMI: $154\,168.54 / 4.441243 = 34\,712.93$.

$$
\text{EMI} = P \times \frac{r\,(1+r)^{n}}{(1+r)^{n} - 1}
$$

In words: the monthly payment is the loan amount times a factor that depends only on the monthly rate and the number of instalments.

Code block 1 reproduces these steps.

:::note Correction
- The recording's closing answer reads "your EMI is 34,000".
- That is a rounded illustration.
- The exact value is 34,712.93 rupees a month.
:::

### The key idea: the model does not execute the function

Given the user question and the tool definitions, the model does two things:

1. It chooses the suitable tool, or decides that none is needed.
2. It writes a structured argument for the tool, as JSON.

Its output is just that. Running the code is someone else's job: the application's job.

**Weather with a function that does not exist.**

- Write the tool definition by hand: the function is `get_current_weather`, the description is the current weather for a city, and the parameters are an object with `city` and `unit`.
- There is no Python function behind it anywhere.
- The model happily calls `get_current_weather`, even though no such function exists.
  - It no longer refuses or invents a temperature.
  - It asks for the data it needs.
- So the model works only from the definition it was given.

Code block 4 shows this: with no tool offered the scripted model refuses, with only the weather definition it writes a call, and the function does not exist.

| Function calling is | Function calling is not |
| --- | --- |
| The model choosing a tool from the definitions it was given | The model running Python, calling an API or touching a database. The model never does that |
| The model writing arguments as structured JSON | A guarantee that the arguments are valid. The application's wrapper must check and validate them |
| A request: "please call X with these inputs" | The result. At this point the model does not know the answer yet |

In words: function calling is the model's ability to answer with a structured request instead of free text.

### The EMI round trip

- The user, the application and the model take part. The user asks for the EMI of a 40 lakh loan in natural language.
- The question plus the JSON tool definitions go to the model. The model decides to call `calculate_emi` with the principal 4,000,000, the rate 8.5 and the years 20.
- The Python code in the application executes the function.
  - The result goes back to the model.
  - The model writes the answer: "Your EMI is ..."
- **Pydantic is the validator.** It sits in the application, the app, not in the model.

Code block 4 puts a Pydantic validator and an allow-list in the application and shows five bad requests being stopped before the function runs.

### Procedural memory: skills.md

Concept: `skills.md` is a **procedural memory**.

- A skill is a procedure for a repeated task. When you want to do the task again, you store the script in a skills file, `skills.md`.
- It is a long-term memory, specifically procedural memory.
- How the file is created was left for a later topic.

### Does a microservice evaluate which function to use?

**Question.** Is there a microservice running to evaluate which function to use?

- No. The choice is made purely by the model.
- The model connects with the required app or database only through the application. It does not connect directly with any external API or database.
- A microservice running in the background is connected to the application only, not to the model.

The notebook code is for the reader to run later. After this topic comes ReAct: see [ReAct and production agents](/docs/bits/conversational-ai/session-5/react-agents).

## Code you can run

- Every block is self-contained and uses no comments.
- The model in blocks 4 and 5 is a stand-in function that returns exactly the text a model would write for this question.
- What that proves: the application-side mechanics, validation and counting.
- What it does not prove: that a real model picks the right tool or writes good arguments.
- Run them with `python block.py`; blocks 1 and 3 need only the standard library, block 2 needs `jsonschema` and `pydantic`, block 4 needs `pydantic`.

### Block 1: the EMI function, by hand and by loop

We compute the EMI as in the worked example, check it by paying the loan month by month, and show what happens when the function is given a sentence.

```python
def calculate_emi(principal: float, annual_rate: float, years: int) -> dict:
    r = annual_rate / 12 / 100
    n = years * 12
    if r == 0:
        emi = principal / n
    else:
        emi = principal * r * (1 + r) ** n / ((1 + r) ** n - 1)
    return {
        "emi": round(emi, 2),
        "total_payment": round(emi * n, 2),
        "total_interest": round(emi * n - principal, 2),
    }


r = 8.5 / 12 / 100
n = 20 * 12
growth = (1 + r) ** n
top = 4_000_000 * r * growth
bottom = growth - 1
print(f"r = {r:.8f}  n = {n}  growth = {growth:.6f}")
print(f"top = {top:,.2f}  bottom = {bottom:.6f}  emi = {top / bottom:,.2f}")

for _ in range(3):
    print(calculate_emi(4_000_000, 8.5, 20))

balance = 4_000_000.0
emi = calculate_emi(4_000_000, 8.5, 20)["emi"]
for month in range(n):
    balance = balance * (1 + r) - emi
print(f"balance after {n} payments of {emi}: {balance:.2f}")

print("0% interest:", calculate_emi(1_000_000, 0, 10))

try:
    calculate_emi("EMI for 40 lakh at 8.5% for 20 years?")
except TypeError as error:
    print("TypeError:", error)
```

**Reading the output**

- `r = 0.00708333`, `n = 240` and `growth = 5.441243` are the hand numbers. `top = 154,168.54` divided by `bottom = 4.441243` gives 34,712.93.
- Three calls print the same dictionary: `emi` 34712.93, `total_payment` 8331103.04, `total_interest` 4331103.04. A function is deterministic and exact.
- The balance after 240 payments is -0.42.
  - The EMI is rounded to the paisa, so the last payment overshoots by under one rupee.
  - A balance in the thousands would mean a wrong formula.
- The 0% case gives 8333.33 and interest 0.0. Without the `if r == 0` branch the formula would divide by zero.
- A sentence given to the function raises `TypeError: calculate_emi() missing 2 required positional arguments`.
  - A function cannot read English.
  - That is why the model must write structured arguments.

**Line by line**

- `r = annual_rate / 12 / 100` turns percent per year into a fraction per month.
- `balance = balance * (1 + r) - emi` adds a month of interest and takes off one payment. It is an independent check, not a copy of the formula.

### Block 2: a JSON Schema for the weather reply

This block checks six replies against the schema, then repeats two with Pydantic in strict mode.

```python
import json

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, ValidationError
from typing import Literal

schema = {
    "type": "object",
    "properties": {
        "location": {"type": "string"},
        "temperature": {"type": "number"},
        "unit": {"enum": ["celsius", "fahrenheit"]},
        "condition": {"type": "string"},
    },
    "required": ["location", "temperature", "unit"],
}
validator = Draft202012Validator(schema)

cases = {
    "valid": {"location": "Paris", "temperature": 22, "unit": "celsius", "condition": "partly cloudy"},
    "optional field left out": {"location": "Paris", "temperature": 22, "unit": "celsius"},
    "temperature as text": {"location": "Paris", "temperature": "22", "unit": "celsius"},
    "unit outside the enum": {"location": "Paris", "temperature": 22, "unit": "kelvin"},
    "required field missing": {"location": "Paris", "unit": "celsius"},
    "valid but absurd": {"location": "Paris", "temperature": 2200, "unit": "celsius"},
}

for label, doc in cases.items():
    errors = [e.message for e in validator.iter_errors(doc)]
    print(f"{label:24} {'accepted' if not errors else 'rejected: ' + errors[0]}")


class Weather(BaseModel):
    model_config = ConfigDict(strict=True)
    location: str
    temperature: float
    unit: Literal["celsius", "fahrenheit"]
    condition: str | None = None


for label in ("valid", "temperature as text"):
    try:
        item = Weather.model_validate(cases[label])
        print(f"pydantic strict, {label}: temperature={item.temperature!r}")
    except ValidationError as error:
        print(f"pydantic strict, {label}: {error.errors()[0]['msg']}")
print("business rule still needed:", cases["valid but absurd"]["temperature"] > 60)
```

**Reading the output**

- The first two documents pass. The optional `condition` can be left out.
- `'22' is not of type 'number'`: a number sent as text is rejected.
  - `'kelvin' is not one of ['celsius', 'fahrenheit']`: the enum works.
  - `'temperature' is a required property`: a missing required field is caught.
- The absurd 2200 degrees is accepted, and the last line prints `True` for the business-rule check. Schema-valid is not the same as true.
- Pydantic in strict mode turns the valid temperature 22 into 22.0, a float, and rejects `"22"` with "Input should be a valid number". Strict mode does not convert text to numbers quietly.

**Line by line**

- `"unit": {"enum": [...]}` is the enumerated list of the contract. `"required"` lists the three mandatory fields.
- `validator.iter_errors(doc)` yields every problem, so one reply can show several errors. The block prints only the first.
- `ConfigDict(strict=True)` makes the model refuse automatic conversions.

### Block 3: a tool definition from type hints and a docstring

This block builds a tool definition from a function with the standard library only, and compares a good and a poor one.

```python
import inspect
import json
import re

JSON_TYPES = {float: "number", int: "integer", str: "string"}


def calculate_emi(principal: float, annual_rate: float, years: int) -> dict:
    """
    Calculate the monthly EMI for a home loan.
    Use this whenever the user wants an EMI, a monthly payment, or the total interest on a loan.

    Args:
        principal: Loan amount in rupees as a plain number, e.g. 4000000 for 40 lakh.
        annual_rate: Annual interest rate in percent, e.g. 8.5 for 8.5% per year.
        years: Loan tenure in whole years, e.g. 20.
    """
    return {}


def calc(a: float, b: float, c: int) -> dict:
    """Compute loan thing."""
    return {}


def make_card(func):
    doc = inspect.getdoc(func)
    description, _, args_block = doc.partition("Args:")
    arg_docs = dict(re.findall(r"^\s*(\w+):\s*(.+)$", args_block, flags=re.M))
    properties, required = {}, []
    for name, param in inspect.signature(func).parameters.items():
        properties[name] = {"type": JSON_TYPES[param.annotation]}
        if name in arg_docs:
            properties[name]["description"] = arg_docs[name]
        if param.default is inspect.Parameter.empty:
            required.append(name)
    return {"type": "function", "function": {
        "name": func.__name__,
        "description": " ".join(description.split()),
        "parameters": {"type": "object", "properties": properties, "required": required},
    }}


good, bad = make_card(calculate_emi), make_card(calc)
print(json.dumps(good["function"]["parameters"]["required"]))
print("description:", good["function"]["description"])
print("body in the contract?", "principal * r" in json.dumps(good))
for label, card in (("good", good), ("bad", bad)):
    params = card["function"]["parameters"]["properties"]
    described = sum("description" in p for p in params.values())
    print(f"{label}: {len(json.dumps(card))} characters, {described} parameter descriptions")
for count in (1, 10, 20, 100):
    print(f"{count:>3} tools like the good one: {count * len(json.dumps(good)):,} characters in every prompt")
```

**Reading the output**

- `required` lists all three parameters, because none has a default value.
- The description is the first paragraph of the docstring, on one line.
- `body in the contract? False`: the model never sees the code of the function, only the definition.
- The good definition is 631 characters with 3 parameter descriptions.
  - The poor one for `calc(a, b, c)` is 243 characters with none.
  - A model would have to guess that `a` is rupees, `b` a percent and `c` years.
  - This block measures how little the poor definition says.
  - It does not show how a model reacts, because no model was run.
- Twenty tools of this size are 12,620 characters in every prompt, a hundred are 63,100. These are characters, not tokens.

**Line by line**

- `inspect.getdoc` returns the cleaned docstring. `partition("Args:")` splits the description from the parameter lines.
- `JSON_TYPES` maps Python types to JSON Schema types: `float` to `number`, `int` to `integer`.
- `inspect.Parameter.empty` marks a parameter without a default, which is what `required` means.

### Block 4: the round trip with an allow-list and a validator

This block runs the five steps with a spy counter, a Pydantic validator and an allow-list, then throws bad requests at it.

```python
import functools
import json
from collections import Counter

from pydantic import BaseModel, ConfigDict, Field, ValidationError

RUN_COUNT = Counter()


def spy(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        RUN_COUNT[func.__name__] += 1
        return func(*args, **kwargs)
    return wrapper


@spy
def calculate_emi(principal: float, annual_rate: float, years: int) -> dict:
    r, n = annual_rate / 1200, years * 12
    emi = principal / n if r == 0 else principal * r * (1 + r) ** n / ((1 + r) ** n - 1)
    return {"emi": round(emi, 2), "total_payment": round(emi * n, 2)}


class EMIArgs(BaseModel):
    model_config = ConfigDict(strict=True)
    principal: float = Field(gt=0, le=100_000_000)
    annual_rate: float = Field(ge=0, lt=30)
    years: int = Field(ge=1, le=40)


TOOLS = {"calculate_emi": (calculate_emi, EMIArgs)}


def run_tool(name, arguments):
    if name not in TOOLS:
        return {"error": f"unknown tool {name!r}; allowed: {list(TOOLS)}"}
    func, schema = TOOLS[name]
    try:
        valid = schema(**arguments)
    except ValidationError as error:
        first = error.errors()[0]
        return {"error": f"{first['loc'][0]}: {first['msg']}"}
    return func(**valid.model_dump())


def scripted_model(messages, tools):
    if messages[-1]["role"] == "tool":
        result = json.loads(messages[-1]["content"])
        return f"Your EMI is Rs {result['emi']:,.2f} a month."
    question = messages[-1]["content"].lower()
    if "emi" in question and "calculate_emi" in tools:
        return json.dumps({"name": "calculate_emi", "arguments": {"principal": 4000000, "annual_rate": 8.5, "years": 20}})
    if "weather" in question and "get_current_weather" in tools:
        return json.dumps({"name": "get_current_weather", "arguments": {"city": "Bengaluru", "unit": "celsius"}})
    return "I do not have access to real-time data."


messages = [{"role": "user", "content": "EMI for 40 lakh at 8.5% for 20 years?"}]
raw = scripted_model(messages, ["calculate_emi"])
print("step 2, model output:", raw)
print("function runs so far:", RUN_COUNT["calculate_emi"])
call = json.loads(raw)
result = run_tool(call["name"], call["arguments"])
print("step 3, app runs it:", result, "| runs:", RUN_COUNT["calculate_emi"])
messages += [{"role": "assistant", "content": raw}, {"role": "tool", "content": json.dumps(result)}]
print("step 5, final answer:", scripted_model(messages, ["calculate_emi"]))
print("roles:", [m["role"] for m in messages])

weather = [{"role": "user", "content": "What is the weather in Bengaluru right now?"}]
print("no tools offered   :", scripted_model(weather, []))
print("weather card only  :", scripted_model(weather, ["get_current_weather"]))
print("function exists?   :", "get_current_weather" in globals())

bad_calls = [
    ("calculate_emi", {"principal": 4000000, "annual_rate": 8.5}),
    ("calculate_emi", {"principal": "40 lakh", "annual_rate": 8.5, "years": 20}),
    ("calculate_emi", {"principal": 4000000, "annual_rate": 8.5, "years": 20.5}),
    ("calculate_emi", {"principal": 4000000, "annual_rate": 85, "years": 20}),
    ("get_current_weather", {"city": "Bengaluru"}),
]
for name, arguments in bad_calls:
    print("rejected:", run_tool(name, arguments))
print("runs after five bad calls:", RUN_COUNT["calculate_emi"])
```

**Reading the output**

- The raw model output is a string holding a request, and the function has run 0 times.
  - The model wrote a call.
  - It did not make one.
- The arguments are numbers: 4000000, 8.5 and 20.
- With no tool offered, the stand-in refuses ("I do not have access to real-time data").
  - With only the weather definition it writes a call to `get_current_weather`.
  - `function exists?` prints `False`.
  - The model worked from the definition alone.
- After the application runs the tool the counter is 1, and the answer reads "Your EMI is Rs 34,712.93 a month." The history has 3 messages when it goes back to the model: `user`, `assistant`, `tool`.
- Five bad requests are rejected: `years: Field required`, `principal: Input should be a valid number`, `years: Input should be a valid integer`, `annual_rate: Input should be less than 30` and `unknown tool 'get_current_weather'`. The counter stays at 1.
- The request with `annual_rate` 85 is the right shape and is still refused. That is a range rule, not a type rule.

**Line by line**

- `spy` counts every real execution. Rejected calls never reach the wrapper.
- `TOOLS` is an allow-list: the only functions the application will run, each paired with its Pydantic argument model.
- `run_tool` never raises. It returns `{"error": ...}` so that the model can read the problem and try again.
- `model_dump()` passes only validated values to the function.

### Block 5: parallel against sequential timing

This block adds the times by hand and then runs two sleeping tools one after another and together.

```python
import time
from concurrent.futures import ThreadPoolExecutor

CALENDAR_MS, WEATHER_MS = 500, 800


def sequential_ms(*durations):
    return sum(durations)


def parallel_ms(*durations):
    return max(durations)


print("sequential:", sequential_ms(CALENDAR_MS, WEATHER_MS), "ms")
print("parallel  :", parallel_ms(CALENDAR_MS, WEATHER_MS), "ms")
print("saved     :", sequential_ms(CALENDAR_MS, WEATHER_MS) - parallel_ms(CALENDAR_MS, WEATHER_MS), "ms")
print("with three independent tools of 500, 800, 300 ms:",
      sequential_ms(500, 800, 300), "against", parallel_ms(500, 800, 300))


def tool(milliseconds):
    time.sleep(milliseconds / 10000)
    return milliseconds


start = time.perf_counter()
for ms in (CALENDAR_MS, WEATHER_MS):
    tool(ms)
one_after_another = time.perf_counter() - start

start = time.perf_counter()
with ThreadPoolExecutor() as pool:
    list(pool.map(tool, (CALENDAR_MS, WEATHER_MS)))
together = time.perf_counter() - start

print("one after another took at least 0.13 s:", one_after_another >= 0.13)
print("together took under 0.13 s:", together < 0.13)
print("together is faster:", together < one_after_another)

def dependent_chain(find_order_ms, email_ms):
    return find_order_ms + email_ms

print("find the order (400 ms) then e-mail it (600 ms):", dependent_chain(400, 600), "ms, no parallel option")
```

**Reading the output**

- Sequential 1300 ms, parallel 800 ms, saved 500 ms: the hand numbers. The saving equals the shorter call.
- Three independent tools of 500, 800 and 300 ms: 1600 ms one by one against 800 ms together.
- The scaled run uses real sleeps of 0.05 s and 0.08 s.
  - One after another takes at least 0.13 s, and together takes under 0.13 s.
  - The checks print `True`.
  - Raw timings are not printed, because they change from run to run.
- The dependent chain, find the order (400 ms) then e-mail it (600 ms), is 1000 ms, and there is no parallel option: the second step needs the first step's output.

**Line by line**

- `ThreadPoolExecutor().map` starts both tools together and waits for both.
- `tool(milliseconds)` sleeps for the number of milliseconds divided by 10,000, so 500 ms becomes 0.05 s.

## Lab: follow one call and time two tools

The lab animates the five steps of the round trip and the timing of two tools. Its defaults reproduce numbers printed above: the valid request ends with Rs 34,712.93 and 1 run, and 500 ms plus 800 ms is 1300 ms, or 800 ms together.

<BitsToolCallLab />

**What each control does**

- **Play, Step, Reset** walk the five steps one at a time. The arrow of the current step is drawn bold.
- **request** picks what the model writes: a valid call, a missing required field, a wrong type, a non-whole number of years, a rate out of range, or a tool that is not on the list.
- **calendar tool and weather tool** set the time of each tool in milliseconds.
- **second tool needs the first tool's output** turns the two tools into a dependent chain.
- **show data** lists every request with its verdict and both timings.

**Try it yourself**

1. Keep the request on "valid call" and press Play until step 5.
   - Step 3 shows "calculate_emi ran", the counter says 1 run, and step 5 shows "Your EMI is Rs 34,712.93 a month."
   - This is the hand number.
   - The model wrote text and the application ran the code.
2. Choose "missing required field" and press Play to step 3.
   - The box turns red with `years: Field required`, the run counter stays 0, and steps 4 and 5 send the error back so the model can retry.
   - Now choose "rate out of range": the shape is right, but `annual_rate: Input should be less than 30` stops it.
3. Leave the tools at 500 ms and 800 ms: one after another is 1300 ms, together 800 ms, saved 500 ms.
   - Set the weather tool to 300 ms: now 800 ms against 500 ms, saved 300 ms, which is the shorter call.
   - Tick the dependent box: together becomes 800 ms and the saving is 0, because the second tool cannot start before the first ends.

## Common mistakes

1. **"The model called the function."** It feels true because the answer arrives with a correct number.
   - The model wrote a request, and the application ran the code.
   - Treat every request as untrusted input: validate it and run it only if the name is on the allow-list.
2. **Trusting a valid shape.** A value can pass the schema and break a rule, such as a rate of 85 or 2200 degrees. Add range limits and check business rules after the schema.
3. **Skipping descriptions or using vague names.** A name like `do_thing` and no parameter descriptions make the model guess. Write the description for the model, with formats and examples.
4. **Offering too many tools.** Every definition is sent in every prompt and makes the choice harder. Keep the list under about 20.
5. **Calling dependent steps in parallel.** "Find my order, then e-mail it" cannot start the e-mail before the order is found. Use parallel only for independent calls.

## Practice questions

:::note Added for this site
The recording had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> In the five steps of function calling, which does the model do and which does the application do?</summary>

- The model does step 2 (choose the function and write the JSON arguments) and step 4 (write the final answer).
- The application does step 1 (send the prompt and declarations), step 3 (validate, run, send the result back) and step 5 (return the answer to the user).
- The model decides and the application executes.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why must a model that talks to other software produce JSON?</summary>

- Other software cannot read natural language, and a model phrases the same answer differently every time.
- JSON has a fixed structure, so numbers stay numbers and fields keep their names.
- The program can validate and parse it with no ambiguity.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> For the weather schema, which fields are required and what restricts the unit?</summary>

`location`, `temperature` and `unit` are required, and `condition` is optional. The unit is an enumerated list that allows only Celsius or Fahrenheit.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A reply has `"temperature": "22"`. Is it valid against the schema?</summary>

- No. The schema says number, and text is not a number.
- The block printed `'22' is not of type 'number'`.
- Pydantic in strict mode rejects it too, while its default mode might convert it quietly.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A calendar call takes 700 ms and a weather call 400 ms. What are the sequential and parallel times, and what is saved?</summary>

- Sequential is $700 + 400 = 1100$ ms.
- Parallel is $\max(700, 400) = 700$ ms.
- The saving is 400 ms, the shorter call.
- This holds only if the weather call does not need the calendar result.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> The model writes a call to a tool called `delete_customer` that is not in the registry. What should happen?</summary>

- The application must not run it.
- `run_tool` checks the name against the allow-list and returns an error, as for `get_current_weather` in block 4.
- The error goes back to the model as the result.
- The model only ever requests, so a function the developer never exposed stays out of reach.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Why is "parses with 100% reliability" not the same as "the reply is correct"?</summary>

- Well-formed JSON parses exactly.
- The model can still write a wrong field name, a wrong type, a value out of range or a plausible but false number.
- Validation against the schema catches shape errors, range rules catch some value errors, and truth needs a source such as a tool result.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> The model can hold 100 tools. Why still keep fewer than 20?</summary>

- Each definition is text sent in every prompt: block 3 printed 12,620 characters for twenty and 63,100 for a hundred.
- More tools also give the model more near-matches to choose between, so wrong choices become likelier unless the names and descriptions are very clear.
- Fewer tools means a shorter prompt and an easier choice.

</details>

## Go deeper

- Anthropic, "Tool use with Claude" overview, opened on 28 November 2026: it says tool use is also called function calling, and that the application runs client tools.
- JSON Schema specification: the vocabulary for annotating and validating JSON documents. Not opened for these notes.
- Pydantic documentation, strict mode and field constraints. Not opened for these notes.
- Yao and colleagues, the ReAct paper, for the next chapter.

## Check yourself

- I can say why a model needs tools, and name three gaps a text-only model has.
- I can write a JSON Schema with types, an enum and required fields.
- I can say which steps of a tool call the model does and which the application does.
- I can write a tool definition with a clear name, a description, parameter descriptions and required fields.
- I can decide when calls should run in parallel and when in sequence, and compute both times.
- I can explain why the application, not the model, must validate arguments.

## Where to go next

- Next chapter: [ReAct and production agents](/docs/bits/conversational-ai/session-5/react-agents), where the request-and-result round trip becomes a loop.
- Related: [Structured outputs and design](/docs/bits/conversational-ai/session-3/structured-outputs), where the schema and validation loop were first built.
