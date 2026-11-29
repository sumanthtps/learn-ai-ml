---
id: bits-llm-s5-generation
title: "Autoregressive generation, prompt templates and stopping"
sidebar_label: "3 · Autoregressive generation"
sidebar_position: 3
slug: /bits/llm-for-gen-ai/session-5/autoregressive-generation
description: "How an LLM writes an answer one token at a time: teacher forcing versus inference, special tokens and chat templates (ChatML and Llama 3.1), the context window, the four steps of one inference step, the three ways generation stops, and why every step reprocesses the whole input."
tags: [bits, llm]
---

import Infographic from '@site/src/components/Infographic';

:::note Source and status
- This chapter follows class meeting 5 (28 Nov 2026) and the lecture slides on LLM inference fundamentals.
- Practice questions, the worked example, the cost arithmetic and the toy code are added for this site and marked as such.
- The toy generation loop uses a scripted model, not a real LLM, so it shows the loop and the counts, not real text quality.
- Nothing was run against a real chat model or a real serving library.
:::

**In one line.** An LLM writes its answer one token at a time: it reads the whole context, picks one next token, appends it, and repeats until an end token, a token budget or the context limit stops it.

:::tip Before you start

- Tokens and tokenizers ([Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization)).
- The language-modelling head, which turns the last hidden vector into one probability per vocabulary token ([Positional encoding and the LM head](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length)).
- Teacher forcing and the autoregressive idea ([Intro to LLMs](/docs/bits/llm-for-gen-ai/session-1/intro-to-llms)).
- Instruction tuning, which is where chat templates are learned ([Instruction fine-tuning](/docs/bits/llm-for-gen-ai/session-3/instruction-fine-tuning)).

Reading time: about 40 minutes. After this chapter you can:

- list the four steps of one inference step and say what each one does;
- write a short conversation in ChatML and in the Llama 3.1 format;
- predict, from three numbers (input length, max new tokens, max context), how many tokens are generated, why generation stopped, and how many tokens the model processed without a cache.

:::

## In 30 seconds

- Think of a person finishing your sentence out loud. They say one word, hear it, then say the next word that fits everything said so far.
- An LLM does the same. It reads your whole prompt, says one token, adds that token to the prompt, and reads everything again.
- It stops when it says a special "I am done" token, or when you told it to stop after N tokens, or when the context window is full.
- Every token costs money and time, so the developer sets the limits, not the user.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Autoregressive generation | Each new token is predicted from all earlier tokens, including the model's own | Predict `There`, append, predict `’s` |
| Teacher forcing | During training the true previous tokens are fed in, not the model's guesses | Score all 14 positions in one pass |
| Special token | A reserved token that marks structure, not language | `<\|im_start\|>`, `<\|eot_id\|>` |
| Role | Who a message belongs to: system, user or assistant | `system` = standing instructions |
| Chat template | The model-specific text format that wraps roles and messages in special tokens | ChatML, Llama 3.1 |
| Context window | The maximum number of tokens the model can read at once; its only input | 2048 |
| Inference step | One forward pass that produces one new token | 40 tokens in, 1 token out |
| Greedy selection | Pick the token with the highest probability | `There` with 0.76 |
| End token | The special token that tells generation to stop | `<\|im_end\|>` |
| Max new tokens | A developer limit on how many tokens may be generated | 14 |
| Max context | A developer limit on input plus output together | 41 |

## Big picture

```mermaid
flowchart LR
  A["1. Input tokens<br/>system + user + assistant marker"] --> B["2. Compute probabilities<br/>one per vocabulary token"]
  B --> C["3. Select token<br/>greedy: highest probability"]
  C --> D{"4. Stop or continue?"}
  D -- "end token, max new tokens<br/>or context full" --> E["Stop"]
  D -- "none of the three" --> F["Append token to input"]
  F --> A
```

## The idea in plain words

- Training and inference are different jobs.
  - In training the model is shown the correct previous tokens and asked to predict the next token at every position. That is teacher forcing.
  - In inference there is no teacher. The model's own last token is appended and fed back in. That is autoregressive generation.
- Everything the model knows about the task must be inside the context window, as tokens.
  - The system instruction, the user message, retrieved documents and the answer so far all share one budget.
- Everything else in this chapter is a consequence of one fact: tokens are produced one at a time, and each step needs the whole sequence.

## Worked example, step by step

*Added for this site.* A small example with the numbers used in the code and the lab.

The prompt is 40 tokens long. The reply is 13 tokens plus an end token, so 14 tokens in all.

1. Step 1. The model reads 40 tokens and produces the first reply token. Tokens read so far: 40.
2. Step 2. The input is now 41 tokens (40 plus the first reply token). The model reads all 41. Running total: 40 + 41 = 81.
3. Step 3. The input is 42 tokens. Running total: 81 + 42 = 123.
4. Continue to step 14, where the input is 40 + 13 = 53 tokens.
5. The reads are 40, 41, 42, ..., 53. That is 14 reads of 40 plus the extras 0, 1, 2, ..., 13.
6. Extras: 0 + 1 + ... + 13 = 91. Reads: 14 × 40 + 91 = 560 + 91 = 651.

With $n$ input tokens and $k$ generated tokens, the number of tokens read without any reuse is:

$$P = k\,n + \frac{k(k-1)}{2}$$

In words: every step re-reads the whole prompt ($k$ times $n$), plus the answer so far, which grows by one token each step and adds up to $0 + 1 + \dots + (k-1)$.

Check with $n = 40$, $k = 14$: $14 \times 40 + 14 \times 13 / 2 = 560 + 91 = 651$.

## From training to inference: teacher forcing and the loop

The architecture part keeps the attention block: self-attention and cross-attention are known, and self-attention is what all the decoder blocks use.

- Cross-attention is the encoder-decoder attention.
- Self-attention is what the decoder blocks use.
- There are changes to self-attention too, such as multi-head latent attention. Other attention mechanisms come later.
- Before that, the course needs LLM inference.

The course so far:

- LLM training;
- LLM building blocks;
- LLM fine-tuning;
- transformer architectures and what current LLMs have in their components.

The companies that built LLMs made them available. To develop an application you will use an LLM and deploy it for your application.

- The course does not go deep into deployment.
- You do need the basics of how to use an LLM. That is called **LLM inference**.
- Inference is a little different from training. Knowing it explains how an LLM generates what it generates.

The way it generates is called **autoregressive response generation**.

- During training the model uses **teacher forcing**, covered before.
- Teacher forcing does not happen when you use the LLM. Inference is autoregressive.

:::note Correction
The recording's speech recognition writes "MLM" for LLM throughout. This chapter writes LLM.
:::

### The loop on "Fix this code for me"

Take the input "Fix this code for me" followed by some code.

1. The input goes to the LLM.
2. The LLM starts generating the answer: "There is a missing ..." and so on.
3. The output comes out token by token. That is **autoregressive generation**.
4. Which tokens appear depends on which tokenization algorithm is used, so different tokenizers give different tokens.

What is autoregressive here?

- When the first token (`There`) is generated, it is **appended to the input** and processed by the LLM again.
- The second token (`’s`) is generated, and it depends on the token generated before it.
- The second token is appended too.
- The next token is generated, and so on.

In words: the new token always depends on all the past tokens, including the ones the model itself produced.

<Infographic src="/img/bits-llm/s5-deck-04-prompt-to-response.svg" alt="Left to right: the user message 'Fix this code for me', an arrow into a box labelled LLM, an arrow to the reply 'There’s a missing…'." caption="Where to look: 1. the prompt on the left; 2. the LLM box in the middle; 3. the reply on the right, which is produced one token at a time." />

### The same example as a pipeline

- The input tokens are what you wrote in the prompt: "Fix this for me" plus the code. That goes to the LLM as input.
- The input is tokenized. **The same tokenizer used in training must be used at inference.**
- What actually goes to the LLM is called the **prompt**. Certain special tokens are added around your text.

<Infographic src="/img/bits-llm/s5-gen-input-tokens.jpg" alt="The example input split into tokens: Fix, this, for, me, a colon with a line break, def, greet, the opening bracket and name, and the error message SyntaxError: expected a colon." caption="Where to look: each box is one token; the line-break marks inside tokens; the error message is part of the input." />

## Special tokens, roles and the thinking switch

The prompt carries the user's real input, with special tokens added before and after.

- `system`: a system instruction. It makes the LLM behave in a certain way, for example "You are a helpful assistant".
- `user`: the actual user message.
- `assistant`: the start of the model's answer region.

The structure of the example prompt, token by token, is:

| Part | What it holds |
| --- | --- |
| Start token, then `system` | Opens the system message |
| `You are a helpful assistant` | The system prompt: it defines the LLM's role |
| End token | Closes the system message |
| Start token, then `user` | Opens the user message |
| A switch such as `/no_think` | Turns the thinking mode off (see the note below) |
| The user's text: the code and its error message | The actual user input |
| End token | Closes the user message |
| Start token, then `assistant` | The answer region begins here |

Points to hold on to:

- More on roles comes in prompt engineering, after the mid-semester.
- The point here: the user's input gets **prepended and appended with special tokens**. There is a start token and an end token.
- The system role, user role and assistant role are additional tokens in the user's prompt.
- The **system prompt** defines the LLM's role.
- There are also special tokens that switch **thinking mode** off or on. In the example the "no think" switch sits at the start of the user message.
- Everything in the markup is a special token, and **it varies from LLM to LLM**.

- The analogy: this is like an XML or HTML file, with start tags and end tags.
- These tags are model-dependent, and you do not write them by hand.
- High-level libraries convert the user message into them.

<Infographic src="/img/bits-llm/s5-gen-chatml-tokens.jpg" alt="The example prompt wrapped in ChatML tokens: im_start, system with the pink system prompt 'You are a helpful assistant', im_end, im_start, user, the user's code and error, im_end, then im_start and assistant." caption="Where to look: pink boxes are the system prompt; the first im_start/im_end pair is the system message, the second is the user message; the prompt ends on the assistant marker." />

:::note Correction
The thinking switch is model-dependent. The text `/no_think` appears in the example prompt, but which models understand it was not confirmed, so check your model's own documentation before relying on it.
:::

## Chat prompt templates

The conversion from messages to special-token text is a **chat prompt template**.

<Infographic src="/img/bits-llm/s5-deck-17-chat-templates.svg" alt="Chat prompt template notes with two examples of the question 'What is AI?': ChatML style with im_start and im_end markers, and Llama 3.1 style with start_header_id and end_header_id markers and eot_id." caption="Where to look: 1. the notes on the left; 2. the ChatML block, one im_start/im_end pair per role; 3. the Llama 3.1 block, with header markers and eot_id." />

- The roles are system, user and assistant. They are generally common to all chat models and agreed upon.
- The model understands what is system, what is user and what is assistant.
- The roles say who a message belongs to, **not** the exact token format used inside.
- The exact template and special tokens change across model families.
- The correct chat template must match the model's training format.

Two formats to know:

| Format | Where it comes from | Special tokens |
| --- | --- | --- |
| ChatML (Chat Markup Language) | The OpenAI family's chat formatting convention. Other open models can adopt it during training | `<\|im_start\|>`, `<\|im_end\|>` |
| Llama 3.1 style | Meta's convention for Llama instruct models | `<\|begin_of_text\|>`, `<\|start_header_id\|>`, `<\|end_header_id\|>`, `<\|eot_id\|>` |

- A model that adopts ChatML builds its training examples in that format, so the format is part of what it learned.
- Other frameworks and model stacks can adopt or emulate ChatML-style or Llama-style templates.
- Different models may also expect different newline patterns, start and end tokens, stop tokens, or even several named templates for different uses.

**ChatML style**

```text
<|im_start|>system
You are a helpful assistant.
<|im_end|>
<|im_start|>user
What is AI?
<|im_end|>
<|im_start|>assistant
```

**Llama 3.1 style**

```text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are a helpful assistant.<|eot_id|>
<|start_header_id|>user<|end_header_id|>
What is AI?<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
```

:::note Correction
- The recording's speech recognition writes "chart ML" and "chart templates".
- The correct names are ChatML and chat templates.
- It also garbles the Llama 3.1 token names; the names above are the ones in the template.
:::

## The context window is the model's only input

Back to the example: a system prompt, then the actual input.

- The place where all this is written is the **context window**.
- Every LLM defines its own context window. In the example it is **2048** tokens.
- So far the example has used only **40 tokens** of that length (40 of 2048).

The point to remember: **the tokens in the context window are the model's only input.**

<Infographic src="/img/bits-llm/s5-gen-context-window.jpg" alt="The context window filled with Template tokens, a System Prompt token, the user's code and error message, a Template token, and the start of the assistant's answer ending in the end-of-text token." caption="Where to look: grey boxes are template tokens; the pink box is the system prompt; the blue boxes at the bottom are the answer, ending in the end-of-text token." />

- If you build a RAG (retrieval-augmented generation) system, you extract document chunks and put them into the context window.
- Everything must fit in the 2048 tokens of the example: the system prompt, the chunks, the question and the answer.

## One inference step

The prompt passes through the LLM. The LLM's output layer is the language-modelling head, and it produces **probabilities**.

1. **Step 1: input tokens.** The whole prompt: the system prompt and the actual message. This is the first time it goes to the LLM.
2. **Step 2: compute probabilities.** The LLM processes it (the forward pass) and the output gives one probability for each possible next token.
3. **Step 3: select token.** The token with the highest probability is selected. This is **greedy selection**. In the example the word `There` has the highest probability, so it is the output.
4. **Append.** The selected token is appended to the input.

<Infographic src="/img/bits-llm/s5-deck-19-compute-probabilities.svg" alt="Steps 1 and 2 of one inference step: the context window of template, system prompt and user tokens flows to the next-token probabilities, with The at 47.3%, You 8.2%, There 5.3%." caption="Where to look: 1. the context window on the left is the only input; 2. the arrow from step 1 to step 2; 3. the bars on the right, one probability per candidate token." />

<Infographic src="/img/bits-llm/s5-gen-probabilities.jpg" alt="Bar chart of next-token probabilities for the example: The 47.3%, You 8.2%, There 5.3%, Syntax 3.0%, I 3.0%, It 2.7%, Make 2.5%, This 2.2%, Please 2.2%, Your 2.1%." caption="Where to look: the longest bar is the token greedy selection picks. This picture comes from a real model and shows 'The' on top; the text above uses 'There' as the story token." />

<Infographic src="/img/bits-llm/s5-deck-20-greedy-selection.svg" alt="Step 3 of one inference step: the top bar, The at 47.3%, is boxed and labelled Greedy selection." caption="Where to look: 1. the boxed top bar; 2. the red 'Greedy selection' label; 3. step 3 highlighted in the strip at the top." />

The definition to keep: **one inference step** is a whole forward pass, over everything you gave as input, ending with one generated token.

- Once the first token is generated, the first inference step is complete.
- That token becomes input and is appended. The next inference step starts.
- The input is now the previous input plus `There`. **Everything is processed again.**
- The probabilities are computed again and the highest one is picked. Here that is `’s`.
- It is appended, and the next token is predicted the same way.

<Infographic src="/img/bits-llm/s5-deck-24-repeat-loop.svg" alt="The loop repeats: the context window now ends with the generated token The, and the next-token probabilities are error 23.9%, syntax 16.4%, code 11.3%, issue 8.3%, line 8.3%." caption="Where to look: 1. the new token at the end of the context window; 2. step 2 highlighted again; 3. the new bars, which differ from the first step because the input changed." />

:::note Added for this site
- In a real model the "probability for each token" is the softmax of the head's scores, as in [the LM head chapter](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length).
- Greedy selection is only the simplest rule.
- The next chapter covers the others: [decoding with top-k and top-p](/docs/bits/llm-for-gen-ai/session-5/decoding).
:::

## Step 4: stop or continue?

When does the loop stop? At every token generation, the selected token is compared with the **end token**.

- The end token is the model-specific token marking the end of the answer (`<|im_end|>` in ChatML, `<|eot_id|>` in the Llama 3.1 template).
- The model predicts an ordinary token such as `a`. Compare it with the end token. They are not the same, so generation continues.
- In this way the entire output is generated.

<Infographic src="/img/bits-llm/s5-deck-27-stop-or-continue.svg" alt="Step 4 stop or continue: the chosen token a is compared with the end token and the two are not equal, so generation continues." caption="Where to look: 1. the diamond for step 4; 2. the comparison a against the end token on the right; 3. the red cross, which means not equal." />

<Infographic src="/img/bits-llm/s5-gen-continue-token.jpg" alt="Bar chart of next-token probabilities at a later step: ' a' 33.0%, ' the' 17.7%, ' missing' 13.8%, ' an' 12.2%, ' incorrect' 5.7%, then small bars." caption="Where to look: the top token is an ordinary word, not the end token, so generation continues." />
- In a later step the model predicts the special end token as the highest-probability token. Compare it with the end token. They are the same, so generation stops.

<Infographic src="/img/bits-llm/s5-deck-28-stop-end-token.svg" alt="Step 4 when the chosen token is the end token: it is compared with the end token, they are equal, and generation stops. The end token has 100.0% probability." caption="Where to look: 1. the 100.0% bar at the top; 2. the two end tokens joined by double equals; 3. the red Stop label." />

<Infographic src="/img/bits-llm/s5-gen-stop-end-token.jpg" alt="Bar chart of next-token probabilities where the end-of-text token has 100.0% and every other token has 0.0%." caption="Where to look: one bar at 100% on the end-of-text token; every other row is 0.0%." />

Where this fits:

- Every time you use ChatGPT or Claude you give an input and see an output.
- How the output is generated token by token must be clear in your mind. The next two sessions rely on it.
- The end token is **one of the stopping criteria**. There are two more, and they are controlled by the application designer.

### Stop 2: max new tokens

- It is a hyperparameter you set when you use an LLM.
- Every token is expensive, so you set a maximum.
- Example: you want only **14** new tokens. Thirteen are already generated. When the 14th token is generated, generation stops.

<Infographic src="/img/bits-llm/s5-deck-32-stop-max-new-tokens.svg" alt="Stop on max new tokens: the output count is 13 tokens, the 14th token end is chosen, the maximum of 14 new tokens is reached and generation stops." caption="Where to look: 1. 'Output count: 13 tokens' under the context window; 2. 'Max New Tokens: 14' on the right; 3. the Stop label pointing at the last token." />

<Infographic src="/img/bits-llm/s5-gen-stop-max-tokens.jpg" alt="Bar chart of next-token probabilities: end 89.5%, beginning 3.2%, start 2.1%, bottom 1.4%, top 0.9%, final 0.8%, conclusion 0.7%, very 0.5%." caption="Where to look: the 14th token is chosen and the limit is reached, so generation stops here. The same chart serves the max-context stop below." />

### Stop 3: max context

- An LLM today can handle very long contexts, so without a limit it would keep generating even when you wanted only a few tokens.
- The max context hyperparameter **limits the context itself**.
- What does it limit: the input, the output or both? **Both.** Input and output share it.

<Infographic src="/img/bits-llm/s5-deck-33-stop-max-context.svg" alt="Stop on max context: the context window shows size 40 of 41, the next token fills the window to 41 tokens, the maximum, and generation stops." caption="Where to look: 1. 'Size: 40/41' above the context window; 2. 'Max Context: 41 tokens' on the right; 3. the Stop label." />

:::note Correction
- The recording's speech recognition writes "mixed context" for max context.
- It also says an LLM could generate a trillion tokens without a limit.
- In practice generation is bounded by the model's own context window, which is the point made in the question below.
- Do not rely on a trillion-token figure.
:::

### The 41 and 40 example

- Set the max context to **41** tokens, with an input of 40 tokens.
- Then **only one** token can be generated, so you get no useful answer.
- When you design with an LLM, if you limit the context to a few tokens, you must also limit the input so that you leave a generation space big enough for an accurate answer.

The rule, with the numbers from above:

$$\text{room for output} = \text{max context} - \text{input length}$$

In words: whatever the input takes, the output can only use what is left.

- Input 41 with max context 41: **nothing** is generated.
- Input 40 with max context 41: **one** token.
- Input 20 with max context 41: up to **21** tokens can be generated. That is a ceiling. Generation can still stop earlier at the end token.

## Why limits matter: cost per token

Every token generated costs.

- When you use an API from OpenAI, Anthropic or similar providers, **you pay per token**.
- With open-weight models the cost works differently, and that comes later. For now: when you are paying, you pay by token.
- Whatever the application, whatever output it needs, you do not want endless tokens generated.
- **Disadvantage 1:** you pay for every token to the API provider.
- **Disadvantage 2:** you do not want to annoy users with garbage output.
- There are several more reasons to care about the number of tokens you set when you design a prompt or an application.

That is inference, whether one step or many.

### What if the context window fills up while the model still has more to say?

Reader question: "What happens if the context window gets filled but the model is still generating?"

- **It cannot generate.** The model's maximum context window might be 100 tokens. It stops generating at token 100, even if you set no limit and want everything.
- When you set a limit, it will **not generate beyond that limit**.
- The context is **not trimmed from the start** as generation goes on. The limit is set before, and generation stops there.
- With the full 41 tokens as input, nothing is generated. With only 20 tokens as input, up to another 21 tokens can be generated.
- You do not write this in code. High-level libraries such as the Hugging Face library give you this control. You change a value and it applies.
- If you set nothing, the library may apply a **default value**. Check the defaults of the library you use, Hugging Face or an API client.

Related remark: the token limits you see when using a hosted LLM happen for this reason, and every company has a token budget. So the parameter is very important and you must set it.

### The developer's limit versus a user's request

Reader question: "If my prompt says 'generate only 100 words', who is controlling the length?"

- A user of Claude or ChatGPT can write "generate only 100 words". The LLM may well follow it.
- The **application developer** has a different control: the maximum number of generated tokens.
- Example: the developer caps it at **500** tokens. A user who asks for 100 words is billed for about 100 words, but the developer never lets any reply go beyond 500 tokens. Beyond that the developer would lose users.
- If you use open models through a library such as Hugging Face, the control is in the library itself. With some APIs the control may not be there, and you then write the limit in the prompt. It depends on the library.
- A non-technical user does not know what tokens are. They write words or sentences, for example "answer in three sentences".
- The designer decides how much freedom to give, for example up to 500 tokens, even when the model could produce 10,000. The cap protects every user's bill and the budget.

| | Who sets it | In what units | Where |
| --- | --- | --- | --- |
| "Answer in 100 words" | The end user | Words or sentences | In the prompt |
| Max new tokens | The application developer | Tokens | In the library or API call |
| Max context | The application developer | Tokens, input plus output | In the library, bounded by the model |

## Why the whole input is processed again at every step

Reader question: "Is the original input plus the output token passed in again at every step?"

- **Yes, every time.** The original input and everything generated so far go in together at every step.
- This is a drawback: the same tokens are processed again and again. It is the reason for the KV cache, covered later, when the course reaches optimisation.
- For now, if there is no other mechanism, every inference step processes the whole input.

Reader question: "How does the model tell the original input from the generated output tokens?"

- **Without a cache, it does not.** Nothing in the architecture marks the boundary between input tokens and generated tokens.
- During training nobody needs that boundary, because training runs in **parallel** over all positions at once.
- At inference, generation is **sequential**. One token is generated at a time, and for every new token the whole input is processed.
- So the problem appears **only at inference**. Training never has it.
- A mechanism has to be added for inference. Every serving engine today implements a KV cache. How it works comes later.

## Many questions, many users and the budget

Reader question: "I send 150 requests in a project. Is the dollar cost on the dashboard related to this token mechanism?"

- **Yes, it is the same thing.** One query or 150 queries: in one step of one LLM call, what happens is what this chapter describes.
- With an API, billing may be per LLM call or per token processed. That differs by provider.
- Whether you use open weights or an API, this is what happens inside. Everything you send goes into the context.
- Ten questions, one user's question or a hundred users' questions all go into one prompt. As long as the context window can hold it, all the queries can go into one prompt.
- Serving **many users** is a deployment topic. The tool for it is a **serving engine**, which an application uses to serve 100 users. That comes later, with a lot more.
- The budget question needs the whole picture. By the end of a few sessions you will understand how to control your budget. People started using LLMs without knowing how they work and how to optimise them.

## Code you can run

- All blocks use the numpy library only.
- The toy model is scripted: it always puts most of its probability on the next word of a fixed reply, so you can follow the loop.
- It is not a language model.
- Run the blocks with `numpy` installed.

### Chat templates

We first build both formats from one list of messages, so the difference is visible character by character.

```python
def chatml(messages, add_generation_prompt=True):
    out = ""
    for m in messages:
        out += "<|im_start|>" + m["role"] + "\n" + m["content"] + "\n<|im_end|>\n"
    if add_generation_prompt:
        out += "<|im_start|>assistant\n"
    return out


def llama31(messages, add_generation_prompt=True):
    out = "<|begin_of_text|>"
    for m in messages:
        out += "<|start_header_id|>" + m["role"] + "<|end_header_id|>\n"
        out += m["content"] + "<|eot_id|>\n"
    if add_generation_prompt:
        out += "<|start_header_id|>assistant<|end_header_id|>"
    return out


messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is AI?"},
]

print(chatml(messages))
print("-" * 40)
print(llama31(messages))
print("-" * 40)
print("same messages, different strings:", chatml(messages) != llama31(messages))
print("characters:", len(chatml(messages)), len(llama31(messages)))
```

**Reading the output.**

- The two printed blocks are the two templates above, character for character.
- The same two messages give strings of 121 and 207 characters.
- A model trained on one format sees the other as unfamiliar text, so the template must match the model.

**Line by line.**

- `add_generation_prompt` appends the opening of the assistant turn and stops there. That open slot is where the model writes.
- Each message ends with its own end token (`<|im_end|>` or `<|eot_id|>`), which is also what the model later learns to emit to say it is done.

:::note Added for this site
- Real templates differ in details such as newlines and extra tokens.
- The two functions above reproduce the layouts shown in this chapter, not any library's exact output.
- Prefer your model's own template function over hand-written strings.
- This was not checked against a library today.
:::

### One inference step and greedy selection

Now the toy model and three steps of the loop, to see the probability row, the greedy pick and the context growing.

```python
import numpy as np

REPLY = ["There", "’s", " a", " missing", " colon", " after", " the",
         " function", " name", ".", " Add", " one", "."]
END = "<|im_end|>"
VOCAB = list(dict.fromkeys(["<|im_start|>", "assistant", END]
                           + ["w%d" % i for i in range(60)] + REPLY))
ID = {t: i for i, t in enumerate(VOCAB)}
TARGET = [ID[t] for t in REPLY] + [ID[END]]


def make_prompt(n):
    return [ID["w%d" % i] for i in range(n - 2)] + [ID["<|im_start|>"], ID["assistant"]]


def logits_all(ids):
    ids = np.asarray(ids)
    a = int(np.where(ids == ID["assistant"])[0][-1])
    out = np.zeros((len(ids), len(VOCAB)))
    for t in range(a, len(ids)):
        tgt = TARGET[min(t - a, len(TARGET) - 1)]
        out[t, tgt] = 6.0
        out[t, (tgt + 1) % len(VOCAB)] = 4.0
    return out


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


prompt = make_prompt(40)
print("vocabulary size:", len(VOCAB))
probs = softmax(logits_all(prompt)[-1])
top = np.argsort(-probs)[:2]
print("context tokens:", len(prompt))
for i in top:
    print(repr(VOCAB[i]), round(float(probs[i]), 4))
print("greedy pick:", repr(VOCAB[int(np.argmax(probs))]))

context = list(prompt)
for step in range(1, 4):
    p = softmax(logits_all(context)[-1])
    nxt = int(np.argmax(p))
    context.append(nxt)
    print("step", step, "| input length", len(context) - 1, "| picked", repr(VOCAB[nxt]),
          "| p =", round(float(p[nxt]), 4))
print("context now:", len(context), "tokens")
```

**Reading the output.**

- The vocabulary has 75 entries.
- At the last prompt position the model gives `There` a probability of 0.7597 and the next entry 0.1028.
- By hand: one score of 6, one of 4 and 73 scores of 0 give $e^6 / (e^6 + e^4 + 73) = 403.43 / 531.03 = 0.7597$.
- Greedy takes `There`.
- The input grows 40, 41, 42 and each step picks the scripted next word.
- A probability far below 0.76 would mean the toy script was broken.

**Line by line.**

- `logits_all` returns one score row per position. Only the last row is used to pick the next token.
- `np.where(ids == ID["assistant"])[0][-1]` finds the assistant marker. The reply position is counted from it, which is how the scripted model knows which word comes next.
- `softmax` subtracts the maximum before `exp` so large scores do not overflow.

### The whole loop, three stopping rules and the counters

This block runs the full loop and reports how many tokens were generated, the forward passes, the tokens processed without a cache and why generation stopped.

```python
import numpy as np

REPLY = ["There", "’s", " a", " missing", " colon", " after", " the",
         " function", " name", ".", " Add", " one", "."]
END = "<|im_end|>"
VOCAB = list(dict.fromkeys(["<|im_start|>", "assistant", END]
                           + ["w%d" % i for i in range(60)] + REPLY))
ID = {t: i for i, t in enumerate(VOCAB)}
TARGET = [ID[t] for t in REPLY] + [ID[END]]


def make_prompt(n):
    return [ID["w%d" % i] for i in range(n - 2)] + [ID["<|im_start|>"], ID["assistant"]]


def logits_all(ids):
    ids = np.asarray(ids)
    a = int(np.where(ids == ID["assistant"])[0][-1])
    out = np.zeros((len(ids), len(VOCAB)))
    for t in range(a, len(ids)):
        tgt = TARGET[min(t - a, len(TARGET) - 1)]
        out[t, tgt] = 6.0
        out[t, (tgt + 1) % len(VOCAB)] = 4.0
    return out


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def generate(prompt_len, max_new=14, max_context=2048):
    context = make_prompt(prompt_len)
    passes = 0
    processed = 0
    reason = "context full"
    while len(context) < max_context:
        p = softmax(logits_all(context)[-1])
        processed += len(context)
        passes += 1
        nxt = int(np.argmax(p))
        context.append(nxt)
        if VOCAB[nxt] == END:
            reason = "end token"
            break
        if passes >= max_new:
            reason = "max new tokens"
            break
    return context[prompt_len:], passes, processed, reason


cases = [(40, 14, 2048), (40, 8, 2048), (40, 14, 41), (41, 14, 41),
         (20, 14, 41), (50, 14, 60), (40, 30, 2048)]
print("input  max_new  max_ctx  generated  passes  processed  reason")
for n, mn, mc in cases:
    out, passes, processed, reason = generate(n, mn, mc)
    print(f"{n:5d}  {mn:7d}  {mc:7d}  {len(out):9d}  {passes:6d}  {processed:9d}  {reason}")
reply = generate(40)[0]
print("".join(VOCAB[i] for i in reply[:-1]), "| last token:", VOCAB[reply[-1]])
print("hand count:", 14 * 40 + sum(range(14)))
```

**Reading the output.**

- Row 1 (defaults): 14 tokens, 14 forward passes, **651** tokens processed, stopped by the end token. It matches the hand count 14 × 40 + 91 = 651.
- Row 2: max new tokens 8 stops after 8 tokens with 348 processed (8 × 40 + 28), before the end token appears.
- Row 3: input 40 with max context 41 gives exactly **1** token and 1 pass, processed 40, reason context full. That is the "40 of 41" case.
- Row 4: input 41 with max context 41 gives **0** tokens. The loop never runs.
- Row 5: input 20 with max context 41 leaves room for 21, but the reply ends by itself after 14 (371 processed). Room is a ceiling, not a target.
- Row 6: input 50 with max context 60 gives 10 tokens, 545 processed, context full. The answer would have been cut off mid-sentence.
- Row 7: max new 30 changes nothing, because the end token came first at 14.
- The reply printed is "There’s a missing colon after the function name. Add one." and the last token is the end token.

**Line by line.**

- `while len(context) < max_context` is the max context rule. When the context is already full the loop body never starts.
- The end-token check comes first, then the max-new check. If both would trigger on the same step, the reason shown is the end token.
- `processed += len(context)` adds the whole context length every step. That is the cost of having no cache.

### Training in parallel versus inference in a loop

The last block shows why training does not need the loop, and prices the output. The price is an assumption, not a real list price.

```python
import numpy as np

REPLY = ["There", "’s", " a", " missing", " colon", " after", " the",
         " function", " name", ".", " Add", " one", "."]
END = "<|im_end|>"
VOCAB = list(dict.fromkeys(["<|im_start|>", "assistant", END]
                           + ["w%d" % i for i in range(60)] + REPLY))
ID = {t: i for i, t in enumerate(VOCAB)}
TARGET = [ID[t] for t in REPLY] + [ID[END]]


def make_prompt(n):
    return [ID["w%d" % i] for i in range(n - 2)] + [ID["<|im_start|>"], ID["assistant"]]


def logits_all(ids):
    ids = np.asarray(ids)
    a = int(np.where(ids == ID["assistant"])[0][-1])
    out = np.zeros((len(ids), len(VOCAB)))
    for t in range(a, len(ids)):
        tgt = TARGET[min(t - a, len(TARGET) - 1)]
        out[t, tgt] = 6.0
        out[t, (tgt + 1) % len(VOCAB)] = 4.0
    return out


prompt = make_prompt(40)
full = prompt + TARGET[:-1]
rows = logits_all(full)
parallel = [int(np.argmax(rows[t])) for t in range(len(prompt) - 1, len(full))]

context = list(prompt)
looped = []
for _ in range(14):
    nxt = int(np.argmax(logits_all(context)[-1]))
    looped.append(nxt)
    context.append(nxt)

print("positions scored in one training pass:", len(parallel))
print("sequential passes at inference:", len(looped))
print("identical predictions:", parallel == looped)

price_per_million = 2.0
requests = 1000
typical = requests * len(looped)
worst = requests * 500
print("output tokens for 1000 typical replies:", typical, "| cost:", typical * price_per_million / 1e6)
print("output tokens if every reply hit a cap of 500:", worst, "| cost:", worst * price_per_million / 1e6)
no_cache = 14 * 40 + sum(range(14))
print("tokens processed without a cache:", no_cache, "| with a cache (preview):", 40 + 13)
```

**Reading the output.**

- One teacher-forcing pass over the true 53-token sequence scores 14 positions at once. The inference loop needs 14 separate passes. Both give the same 14 predictions, so the loop is the same computation made sequential because the future tokens do not exist yet.
- The toy is causal by construction (each row looks only at tokens up to its position), so "identical" is a property of the toy and of the causal mask in a real Transformer, not a measured fact about a real model.
- At an assumed 2 per million output tokens, 1000 replies of 14 tokens cost 0.028. If every reply hit a 500-token cap the same 1000 requests would cost 1.0. That is the reason for a developer cap.
- The last line previews a cache: 40 tokens read once plus 13 single new tokens is 53, against 651 without one. The cache itself is a later topic. This number counts tokens read, not time.

**Line by line.**

- `full = prompt + TARGET[:-1]` is the teacher-forced input: the prompt followed by the true reply tokens, minus the last.
- `range(len(prompt) - 1, len(full))` selects the rows that predict reply tokens. The row at the last prompt token predicts the first reply token.

## Lab: step through generation

`BitsGenerationLab` is a scripted toy model with a fixed 13-token reply followed by the end token, so it is not a real LLM. It reproduces the numbers in the code above.

import BitsGenerationLab from '@site/src/components/viz/BitsGenerationLab';

<BitsGenerationLab />

**What each control does**

- **Input length** (5 to 60, default 40): how many tokens are in the prompt.
- **Max new tokens** (1 to 30, default 14): the developer's cap on generated tokens.
- **Max context** (41, 60, 2048; default 2048): the limit on input plus output.
- **Step**: runs one inference step (input, probabilities, select, stop?).
- **Play**: runs the steps one after another.
- **Reset**: goes back to an empty answer.
- **Counters**: forward passes, and tokens processed without any cache.

**Try it yourself**

1. Keep the defaults and press Play. It stops by the end token after **14** forward passes, with **651** tokens processed. This matches the third code block.
2. Set Max new tokens to **8**. It stops after 8 tokens, reason max new tokens, with 348 tokens processed (8 × 40 + 28). The reply is cut off before "Add one."
3. Set Max context to **41** with Input length 40. Exactly **1** token is generated and the reason is context full. Now set Input length to **20** with Max context 2048: tokens processed fall from 651 to **371** (14 × 20 + 91), because a shorter prompt is re-read 14 times.

## Common mistakes

- **Believing the model writes the whole reply in one go.** It feels right because the answer appears fast. Every token is a separate forward pass over the whole context.
- **Mixing up templates.** Using a ChatML string on a Llama 3.1 model feels harmless because the roles read the same. The model was trained on its own special tokens, so use the template that matches the model.
- **Treating max context as an output limit.** It limits input plus output. With input 40 and max context 41 you get one token. Leave room for the answer.
- **Expecting "answer in 100 words" to be a limit.** It is a request in the prompt that the model may or may not follow. Set max new tokens as the real cap, and remember tokens are not words.
- **Assuming the model knows where your prompt ended.** Without extra machinery it does not. The boundary exists only in the template and in the code that loops.

## Practice questions

:::note Added for this site
The questions below were written for this site. The numbers were computed with the code above.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Name the four steps of one inference step in order.</summary>

- Input tokens, compute probabilities, select a token, then stop or continue.
- Selecting is greedy in this chapter.
- If the loop continues, the selected token is appended and the four steps run again on the longer input.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> A prompt has 40 tokens and max context is 41. How many tokens can be generated?</summary>

- One.
- Room for output is max context minus input: 41 − 40 = 1.
- With an input of 41 the room is 0 and nothing is generated.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> Which part of a chat prompt defines the LLM's role, and which marks where the model's answer begins?</summary>

The system prompt defines the role, for example "You are a helpful assistant". The assistant marker at the end of the prompt (the open assistant header) is where the model's answer region starts.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Input 60 tokens, max new tokens 5, and the reply is long enough to reach the cap. How many tokens does the model process without a cache?</summary>

- $P = k\,n + k(k-1)/2 = 5 \times 60 + 5 \times 4 / 2 = 300 + 10 = 310$.
- The reads are 60, 61, 62, 63, 64.
- Their sum is 310.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> A user writes "answer in 100 words" and the developer set max new tokens to 500. Who decides when the reply ends, and what does the user pay for?</summary>

- Both limits apply and the earlier one wins.
- The model may follow the request and end near 100 words, so the user is billed for about that.
- The developer's cap guarantees no reply exceeds 500 tokens, even if the model ignores the request.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Why does training not need the one-token-at-a-time loop, while inference does?</summary>

- In training the true reply is already known.
- With teacher forcing the model scores every position in one parallel pass.
- At inference the next token does not exist until the model produces it, so the passes must be sequential.
- The toy code shows 14 predictions from one pass and the same 14 from 14 passes.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Without a cache, the model cannot tell input tokens from generated ones. Why does that not matter during training, and where is the boundary kept at inference?</summary>

- In training the whole sequence is processed in parallel and the loss is computed at every position, so no boundary is needed.
- At inference the boundary lives outside the model, in the template and in the generation loop that appends tokens.
- The model only sees one token sequence.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Input 50, max context 60, the reply needs 14 tokens. What happens, and how many tokens are processed without a cache?</summary>

- Room for output is 10, so generation stops after 10 tokens with the reason context full.
- The reply is cut off before its end token.
- Processed tokens: 10 × 50 + 10 × 9 / 2 = 500 + 45 = 545, which the code prints.

</details>

## Go deeper

- Chat templates and special tokens for ChatML and Llama 3.1: the layouts in this chapter are the ones shown in the lecture slides. They were not compared with a library's template output today.
- The Hugging Face documentation on text generation and `max_new_tokens`: not opened for this chapter. Open it for the exact parameter names and defaults before you rely on them.

## Check yourself

- I can explain the difference between teacher forcing in training and autoregressive generation at inference.
- I can name the four steps of one inference step.
- I can write the same short conversation in ChatML and in the Llama 3.1 format.
- I can say why the context window is the model's only input, and what that means for retrieved chunks.
- I can predict why generation stops: end token, max new tokens or context full.
- I can compute tokens processed without a cache with $k\,n + k(k-1)/2$.
- I can explain why a user's "100 words" and a developer's token cap are different controls.

## Where to go next

- Next: [Decoding with greedy, top-k and top-p](/docs/bits/llm-for-gen-ai/session-5/decoding), which replaces the "pick the highest" step.
- Related: [Rotary position embedding](/docs/bits/llm-for-gen-ai/session-5/rope), another piece of what one forward pass does to the tokens.
- Later, with no recording yet: the KV cache and serving engines.
