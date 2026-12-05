---
id: bits-llm-web1-tokenizers-data
title: "First model load, tokenizer comparison and pre-training data preparation"
sidebar_label: "Webinar 1 · Tokenizers and data"
sidebar_position: 4
slug: /bits/llm-for-gen-ai/webinar/web1/tokenizers-data
description: "Run the first three lab notebooks step by step: authenticate and load GPT-2, compare six tokenizers on ten texts, and clean a pre-training corpus down to a parquet file, with every cell built up in small runnable stages."
tags: [bits, llm, webinar]
---

import BitsTokenizerCompareLab from '@site/src/components/viz/BitsTokenizerCompareLab';

:::note Source and status
- Follows the lab webinar held on 18 November 2026 (2 h 10 m), from the first notebook to the end of the data-preparation notebook.
- The notebooks used are `notebook_0_huggingface_auth`, `notebook_1_tokenizer_comparison` and `notebook_2_data_preparation` from the lab bundle.
- Set-up of the lab portal, storage, GPU and `labkit.py` is in the earlier chapters of this webinar.
- Packing, model design and the pre-training loop (notebooks 3 to 5) are in the next chapter.
- Everything below was run on a laptop with no GPU: Python 3.12, `transformers` 5.24.1, `tokenizers` 0.23.3, `tiktoken` 0.14.0, `datasets` 5.2.0, `torch` 2.15.0, `accelerate` 1.16.0, `pandas` 3.1.2, `pyarrow` 26.0.1, `protobuf` 7.36.2.
- The lab runs on a Kubeflow server with its own library versions, so the lab's saved outputs are quoted as "the lab's own output" and compared with mine.
- No Hugging Face token was used.
- The model load, the guard on the token and the generation were run here; the login call itself was not.
- Licences read from the cards on 1 December 2026: GPT-2 is MIT, `t5-small` is Apache-2.0, WikiText is CC BY-SA, Alpaca-GPT4 data is CC BY 4.0.
- The Llama 2 tokenizer is a mirror of Meta's tokenizer files under Meta's custom licence; only the tokenizer files were downloaded.
- Not run: the 2.6 GB model download in notebook 2, the full 1.8 million row corpus, and anything on the Kubeflow GPU.
:::

**In one line.** Before any training, three things must work: your key lets you load a model, you know how a tokenizer turns text into numbers, and your raw text has been cleaned into one parquet file.

:::tip Before you start
- You have the lab running and the three helper files uploaded: [Environment set-up and labkit](/docs/bits/llm-for-gen-ai/webinar/web1/environment-labkit).
- You know what a token and a vocabulary are: [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization).
- You know why pre-training uses raw text: [Pre-training data pipeline](/docs/bits/llm-for-gen-ai/session-2/pre-training-data).
- Reading time: about 60 minutes, plus about 30 minutes to run the code.

After this chapter you can:
- authenticate with the key kept in an environment variable and load GPT-2 on the CPU;
- compare tokenizers by token count, fertility and round trip, and say when a low count is bad news;
- run four cleaning filters on a corpus, read the row count after each one, and save and reload the result as parquet.
:::

## In 30 seconds

- A notebook is a recipe: run its cells top to bottom and read what each one prints.
- Everyday example: a library lends a book only to members. Your token is the membership card, and GPT-2 is the book.
- Analogy: a tokenizer is a shop that breaks a bar of chocolate into squares. A different shop cuts squares of a different size, so the same bar becomes a different number of squares.
- Cleaning data is like picking stones out of rice before cooking. Most rows in a raw text dump are headings and blank lines, and they go first.
- The three notebooks are connected: notebook 2 writes the file that notebook 3 reads.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Access token | A secret string that proves who you are to the Hugging Face Hub | `HF_TOKEN` in an environment variable |
| Environment variable | A named value kept by the shell, outside the notebook | `os.environ.get("HF_TOKEN")` |
| Token (text unit) | One piece of text that the model sees as one number | `C`, `af`, `é` |
| Fertility | Tokens per word for a given text and tokenizer | 12 tokens for 6 words is 2.0 |
| Round trip | Encode a text, decode it, and get the same text back | `decode(encode(t)) == t` |
| Pre-training data | Raw unlabelled text the model learns to continue | a Wikipedia paragraph |
| Fine-tuning data | Instruction and answer pairs | "Give three tips" and the tips |
| Parquet | A compact column-based file format | `preprocessed_dataset.parquet` |

```mermaid
flowchart LR
  A["Notebook 0<br/>key in an environment variable<br/>load GPT-2 on CPU"] --> B["Notebook 1<br/>six tokenizers<br/>ten texts"]
  B --> C["Notebook 2<br/>download text<br/>four cleaning filters"]
  C --> D["preprocessed_dataset.parquet<br/>4,418 rows in the lab"]
  D --> E["Notebook 3<br/>next chapter"]
```

*Caption: the first three notebooks and what each one hands on.*

## Notebook 0: authenticate and load a first model

### What the notebook is for

- The notebook shows three ways to give your Hugging Face key to Python.
- The key is created on the Hugging Face website; the steps are in the previous chapter.
- The key is confidential: copy it once, and keep it on the server, never in a notebook that you share.
- A model is then loaded to prove that everything works.
- The model is GPT-2, and it can be changed to any other model.
- This webinar only sets up the environment, and later sessions have many experiments.

### Steps: run notebook 0

1. Upload `notebook_0_huggingface_auth.ipynb` to the data folder, as you did for the three helper files, and double-click it.
   - You should see the notebook open with a title and a table of three methods.
   - If it does not open, check that the file is inside the persistent data folder and not in your home folder.
2. Choose the kernel: **Kernel**, then **Change kernel**, then **Python (LLM venv)**.
   - You should see the kernel name in the top right of the notebook.
   - If the name is missing, the set-up script has not finished registering it; go back to the previous chapter.
3. Run the first code cell, the one that installs packages.
   - While a cell runs, a star appears in its brackets.
   - You should see `✅ All packages installed`. If you see it, the set-up is done and the rest is only executing notebooks.
   - If a package fails to install, read the red text and try again once; the install cell does not stop for errors.
4. Open a terminal in the lab and run the command that stores your key.
   - The command appends an `export HF_TOKEN=...` line to `~/.bashrc`, so the key stays in the server environment.
   - Replace only the words between the double quotes with your own key.
   - You should see no output. If you see an error about quotes, you probably removed a quote mark with the placeholder.
5. Return to the notebook and run the cell that reads the key back into Python.
   - You should see no output; the cell only sets `os.environ["HF_TOKEN"]`.
6. Run the model cell.
   - You should see a line that the key is set and is the active token, then `✅ Authenticated with Hugging Face Hub`.
   - Download bars follow for the model files, and finally `✅ Model loaded: gpt2` and `Device: cpu`.
   - If you see `HF_TOKEN environment variable is not set`, the terminal step did not reach the notebook; see the guard below.
7. Run the generation cell.
   - You should see `Prompt`, then `Generated:` followed by a continuation of the sentence.
   - The text is different on every run, because the cell samples.
8. Read the two optional cells, Method 2 and Method 3, and do not run Method 3.

```mermaid
sequenceDiagram
  participant You
  participant Terminal
  participant Bashrc as ~/.bashrc
  participant Notebook
  participant Hub as Hugging Face Hub
  You->>Terminal: run the export command with your key
  Terminal->>Bashrc: append the HF_TOKEN line
  You->>Notebook: run the cell that reads the key
  Notebook->>Bashrc: source it and echo the value
  Bashrc-->>Notebook: the key
  Notebook->>Hub: login and download gpt2
  Hub-->>Notebook: model files
  Notebook-->>You: Model loaded, Device cpu
```

*Caption: where the key travels in Method 1, from the terminal to the Hub, without ever being written in the notebook.*

### The three ways to give the key

- Method 1, environment variable: recommended for Kubeflow.
  - Use it in projects anywhere across an organisation.
  - It is the safest of the three.
- Method 2, typing it when asked (`getpass`): a hidden prompt appears and the key is not stored in the notebook.
- Method 3, writing the key in the cell: not recommended, insecure, shown for awareness only.
  - Do not do it, unless you are doing an isolated test.
  - If a key is ever exposed, revoke it on the tokens page and make a new one.

```mermaid
flowchart TD
  Q{"Can you edit ~/.bashrc<br/>in the lab terminal?"} -->|yes| M1["Method 1<br/>environment variable<br/>recommended"]
  Q -->|no| Q2{"Is it a one-off run?"}
  Q2 -->|yes| M2["Method 2<br/>getpass prompt<br/>key not stored"]
  Q2 -->|no| M1
  M3["Method 3<br/>key typed in the cell<br/>never, awareness only"]
```

*Caption: choose Method 1 whenever you can, Method 2 for a one-off run, and Method 3 never.*

### Corrections and facts about the lab

:::note Correction
- The model cell forces `device_map="cpu"`, so GPT-2 loads on the CPU for everyone, with or without a GPU.
- The lab's own output also prints `Device: cpu`.
:::

- Whether the key is a read token or a fine-grained token does not matter for these notebooks: a read-only or fine-grained token is fine.
- Hugging Face describes the roles like this (opened 1 December 2026):
  - `read` can only read repositories you can read.
  - `write` can also change them.
  - `fine-grained` limits a token to chosen resources.
- Create one token per use, so that you can revoke one without breaking the others.

### Notebook 0 in code, built up in stages

The notebook's cells are small, so they are built up here in four stages. Each stage was run on a laptop with no GPU.

#### Stage 1: load the tokenizer and the model

First we load GPT-2 and print where it lives and how big it is. The aim is to see the minimum that "loading a model" means.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32, device_map="cpu")
print(f"Model loaded: {model_name}")
print(f"Device: {next(model.parameters()).device}")
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"float32 weights: {sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6:.1f} MB")
```

```text
Model loaded: gpt2
Device: cpu
Parameters: 124,439,808
float32 weights: 497.8 MB
```

**Reading the output**
- GPT-2 has 124,439,808 weights.
- Each float32 weight takes 4 bytes, and 124,439,808 times 4 is 497,759,232 bytes, which prints as 497.8 MB.
- The file on the Hub is 548,105,171 bytes, a little larger because it also stores extra tensors, so the download bar reads about 548 MB.
- A wrong value would be `Device: cuda:0` with no GPU, which cannot happen here because the code forces `cpu`.

**Line by line**
- `AutoTokenizer.from_pretrained(model_name)` downloads the small tokenizer files and caches them.
- `torch_dtype=torch.float32` keeps full precision; the notebook's own markdown says half precision is for GPUs and fails on CPUs.
- `device_map="cpu"` needs the `accelerate` package. Without it, version 5.24.1 raises `ValueError: Using a device_map ... requires accelerate`, which is why the install cell lists `accelerate`.
- `next(model.parameters()).device` asks the first weight tensor where it lives.
- Newer `transformers` warns that `torch_dtype` is deprecated in favour of `dtype`; the lab's pinned version does not.

#### Stage 2: read the key from the environment and stop if it is missing

Next we add the guard that the notebook uses, so a missing key fails early with a clear message.

```python
import os

HF_TOKEN = os.environ.get("HF_TOKEN", "")

if not HF_TOKEN:
    raise ValueError(
        "HF_TOKEN environment variable is not set.\n"
        "Run this in your terminal before launching Jupyter:\n"
        "  export HF_TOKEN=your_token_here"
    )

print("token present, length:", len(HF_TOKEN))
```

The block was run twice, first with the variable removed and then with a placeholder text of 17 characters (not a real key).

```text
ValueError: HF_TOKEN environment variable is not set.
Run this in your terminal before launching Jupyter:
  export HF_TOKEN=your_token_here
token present, length: 17
```

**Reading the output**
- The first run stops with `ValueError` and prints the three-line help text.
- The second run passes the guard and prints only the length, never the key itself.
- Printing the length is a safe check; printing the key would leak it into the saved notebook.

**Line by line**
- `os.environ.get("HF_TOKEN", "")` returns an empty string when the variable is missing, so `not HF_TOKEN` is true in both the empty and the missing case.
- The notebook's earlier cell copies the value in with `source ~/.bashrc && echo $HF_TOKEN`, because a notebook server started before the terminal step does not see the new line.

#### Stage 3: generate a continuation

Now we use the model once, to see that the whole chain works. The seed makes the sampled text repeatable.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2", torch_dtype=torch.float32, device_map="cpu")

input_text = "Machine learning is revolutionizing"
inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
print("prompt tokens:", inputs["input_ids"].shape[1])

torch.manual_seed(0)
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_length=50,
        num_return_sequences=1,
        temperature=0.7,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )

print("total tokens:", outputs.shape[1])
print("new tokens  :", outputs.shape[1] - inputs["input_ids"].shape[1])
print("Prompt   :", input_text)
print("Generated:", tokenizer.decode(outputs[0], skip_special_tokens=True))
```

```text
prompt tokens: 5
total tokens: 50
new tokens  : 45
Prompt   : Machine learning is revolutionizing
Generated: Machine learning is revolutionizing the way we think about information and is enabling us to make the most effective decisions for the future.

Here are some of the most important points of the paper:

• The algorithm algorithm that we use to create
```

**Reading the output**
- The prompt "Machine learning is revolutionizing" is 5 tokens, not 4, because the tokenizer splits "revolutionizing" into two pieces.
- `max_length=50` counts the prompt too, so the model wrote 45 new tokens.
- The text is nonsense after a while ("The algorithm algorithm"). GPT-2 is a 124-million-parameter model, and the lab only checks that the call works.
- The lab's own output for this cell reads "Machine learning is revolutionizing how we use our brain." followed by other text; it differs because the cell samples.

**Line by line**
- `return_tensors="pt"` returns PyTorch tensors, which `generate` expects.
- `.to(model.device)` moves the tensors to the same place as the model.
- `torch.no_grad()` switches off gradient tracking, which saves memory when you only read the model.
- `do_sample=True` with `temperature=0.7` picks the next token at random from a sharpened distribution.
- `pad_token_id=tokenizer.eos_token_id` is needed because GPT-2 has no padding token and would otherwise print a warning.

#### Stage 4: the notebook's cell as a whole, and a check on repeatability

Last, we put it together as one script, without the login call, and ask whether the sampled text can be repeated.

```python
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HF_TOKEN = os.environ.get("HF_TOKEN", "") or None
print("token supplied:", HF_TOKEN is not None)

model_name = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name, token=HF_TOKEN)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    token=HF_TOKEN,
    torch_dtype=torch.float32,
    device_map="cpu",
)
print(f"Model loaded: {model_name}   Device: {next(model.parameters()).device}")

input_text = "Machine learning is revolutionizing"
inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

def generate(**settings):
    with torch.no_grad():
        out = model.generate(**inputs, max_length=50, num_return_sequences=1,
                             pad_token_id=tokenizer.eos_token_id, **settings)
    return tokenizer.decode(out[0], skip_special_tokens=True)

torch.manual_seed(0)
first = generate(temperature=0.7, do_sample=True)
torch.manual_seed(0)
second = generate(temperature=0.7, do_sample=True)
torch.manual_seed(1)
third = generate(temperature=0.7, do_sample=True)
greedy = generate(do_sample=False)

print("same seed, same text :", first == second)
print("other seed, same text:", first == third)
print("greedy:", greedy[len(input_text):].replace("\n", " ")[:120])
print("greedy again equal   :", greedy == generate(do_sample=False))
```

```text
token supplied: False
Model loaded: gpt2   Device: cpu
same seed, same text : True
other seed, same text: False
greedy:  the way we think about the world.  The world is changing, and we need to change it.  We need to change the way we think
greedy again equal   : True
```

**Reading the output**
- The same seed gives the same text, and another seed gives different text, so the randomness is the sampling and nothing else.
- Greedy decoding (no sampling) always picks the most likely token and gives the same text every time, but it starts to repeat itself ("we need to change").
- `token supplied: False` is fine here, because GPT-2 is a public model; the key matters for gated and private models.
- This stage left out the `login(token=...)` call, because there was no key to give it.

**Line by line**
- `or None` turns an empty string into `None`, so the `token=` argument is skipped when there is no key.
- `**settings` passes the sampling choices to `generate`, so the four calls differ only in those settings.

## Notebook 1: compare tokenizers

### What the notebook is for

- The notebook is about tokenization: tokenizers and their comparison.
- Upload `notebook_1_tokenizer_comparison.ipynb` to the same data folder, and do not change any other settings.
- The tokenizer terms come from the course, so the aim here is to execute the notebook, not to explain each tokenizer.
- The aim is to be familiar with the set-up, and to have the confidence to follow the same procedure whenever a notebook is handed over.
- Everything about tokenization can be tried in this notebook.
- The final takeaway: load tokenizers that belong to specific models, and see how efficient each one is.

### Steps: run notebook 1

1. Upload the notebook and open it; choose the kernel **Python (LLM venv)**.
   - You should see the notebook title and the "Why Tokenizers Matter" text.
2. Run the first code cell, the bootstrap that imports `labkit` and calls `labkit.setup()`.
   - You should see one line like `env=kubeflow  device=cuda  dtype=bfloat16  gpu=...`, then the persistent root and the Hugging Face cache folder.
   - If you see `ModuleNotFoundError: No module named 'labkit'`, the helper file is not in the same folder as the notebook.
3. Run the cell that makes sure `tiktoken` is installed.
   - You should see `deps: all present (no install needed)` after the set-up, or an installing line the first time.
4. Run the imports cell, then the cell that holds the ten example texts.
   - You should see `✅ Imports complete` and then the list of ten texts.
5. Run the cell that loads the six tokenizers.
   - Configuration files for the tokenizers load, which takes some time, with download bars.
   - You should see `✅ Tokenizers loaded:` followed by six names.
   - If the output area looks empty for a moment, wait; it fills in when the download ends.
6. Run the helper-function cell, then the single text walkthrough for "Café 🚀".
   - You should see a table with six rows, one per tokenizer.
7. Run the ten-text comparison, the average ranking, the bar chart and the metadata table.
   - The ranking and the bar chart compare the efficiency of the tokenizers of different models.
   - The metadata table shows vocabulary size and special tokens, which you do not need to worry about yet.
8. Optional: edit the last cell, `compare_any_text(...)`, with your own sentence and run it again.

```mermaid
flowchart LR
  T["Text<br/>Café 🚀"] --> TK["Tokenizer<br/>one of six"]
  TK --> P["Pieces<br/>C, af, é, ..."]
  P --> I["Token ids<br/>34, 2642, 978, ..."]
  I --> M["Model<br/>reads only numbers"]
  I -->|decode| T2["Text again<br/>round trip?"]
```

*Caption: a tokenizer turns text into pieces and numbers, and decoding should return the same text.*

:::warning What the lab's saved output shows about the GPU
- The lab's own output for the bootstrap cell ends with a warning that the GPU architecture (`sm_120`) is newer than the architectures in the installed PyTorch build.
- The notebooks in this chapter do not need the GPU, so nothing here breaks.
- The cause was not checked here. The webinar says that in notebooks 4 and 5 some code changes depending on the resources.
:::

### Notebook 1 in code, built up in stages

#### Stage 0: the bootstrap cell

The first cell of the notebook calls the helper file. It is plumbing, so it is only run here to show what it prints.

```python
import labkit

L = labkit.setup()
labkit.ensure({"tiktoken": "tiktoken"})
print("device:", L.DEVICE, " dtype:", L.DTYPE, " is_gpu:", L.IS_GPU)
print("work dir:", L.WORK_DIR)
```

Run on a laptop, with the helper file on the path and a temporary home folder:

```text
env=local  device=mps  dtype=float16  gpu=none
persistent root : <home>/lab-data
HF cache        : <home>/lab-data/hf-cache
deps: all present (no install needed)
device: mps  dtype: float16  is_gpu: False
work dir: <home>/lab-data/lab-work
```

**Reading the output**
- On the lab server it decides `env=kubeflow` and uses the persistent volume; here no cloud is detected, so it says `env=local`.
- `device=mps` is this laptop's own accelerator; on the lab the lab's output shows `device=cuda  dtype=bfloat16`.
- The cache path is where model and tokenizer files will be stored; on the lab it is under the persistent volume, so a restart does not lose them.

**Line by line**
- `labkit.setup()` sets `HF_HOME` before anything from Hugging Face is imported, which is why it is the first cell.
- `labkit.ensure({...})` installs a package only if it is missing, and never upgrades one.
- The bootstrap text in the notebook also checks for Colab; that part is left out here.

:::note Correction
- The helper checks for Colab with `importlib.util.find_spec("google.colab")`.
- On a machine where no package called `google` is installed, that call raises `ModuleNotFoundError` instead of returning `None`; it did so here until `protobuf` was installed.
- On the lab server this does not happen.
:::

#### Stage 1: one tokenizer, one text

We begin with the smallest version: one tokenizer from `tiktoken` and the text "Café 🚀". The aim is to see the three things every tokenizer gives: ids, pieces and a round trip.

```python
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")
text = "Café 🚀"
ids = enc.encode(text)
print(ids)
print([enc.decode([i]) for i in ids])
print(enc.decode(ids) == text)
```

```text
[34, 2642, 978, 11410, 248, 222]
['C', 'af', 'é', ' �', '�', '�']
True
```

**Reading the output**
- The text became six ids, so it costs six tokens.
- The rocket emoji is made of 4 bytes, and the tokenizer split those bytes across the last three pieces, which is why they print as `�`: a single piece is not a whole character.
- The round trip is `True`, so nothing was lost.

**Line by line**
- `enc.decode([i])` decodes one id at a time, which shows the piece behind each number.

#### Stage 2: a second tokenizer, and one view function for both

Now we add a Hugging Face tokenizer and write a view function for each, which return the same fields. That makes the two libraries comparable.

```python
import tiktoken
from transformers import AutoTokenizer

def tiktoken_view(enc, text):
    ids = enc.encode(text)
    pieces = [enc.decode([i]) for i in ids]
    decoded = enc.decode(ids)
    return {"pieces": pieces, "ids": ids, "decoded": decoded,
            "token_count": len(ids), "roundtrip_match": decoded == text}

def hf_view(tok, text):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    pieces = tok.convert_ids_to_tokens(ids)
    decoded = tok.decode(ids, skip_special_tokens=True)
    return {"pieces": pieces, "ids": ids, "decoded": decoded,
            "token_count": len(ids), "roundtrip_match": decoded == text}

text = "Café 🚀"
print("tiktoken:cl100k_base", tiktoken_view(tiktoken.get_encoding("cl100k_base"), text))
print("hf:gpt2", hf_view(AutoTokenizer.from_pretrained("gpt2"), text))
```

```text
tiktoken:cl100k_base {'pieces': ['C', 'af', 'é', ' �', '�', '�'], 'ids': [34, 2642, 978, 11410, 248, 222], 'decoded': 'Café 🚀', 'token_count': 6, 'roundtrip_match': True}
hf:gpt2 {'pieces': ['C', 'af', 'Ã©', 'ĠðŁ', 'ļ', 'Ģ'], 'ids': [34, 1878, 2634, 12520, 248, 222], 'decoded': 'Café 🚀', 'token_count': 6, 'roundtrip_match': True}
```

**Reading the output**
- Both give six tokens, but the ids differ: the same piece "af" is 2642 in one and 1878 in the other, so ids from one tokenizer mean nothing to a model trained with another.
- GPT-2 shows `Ã©` for "é" and `Ġ` for a space: it works on bytes and prints each byte as a visible character.

**Line by line**
- `add_special_tokens=False` stops the tokenizer from adding start or end markers, so the counts are the text alone.
- `convert_ids_to_tokens` gives the stored piece, while `decode([i])` would give readable text; the two are shown on purpose.

#### Stage 3: all six tokenizers on one text

We now load all six and collect the results in one table. This is the first cell of the notebook that makes a comparison.

```python
import pandas as pd
import tiktoken
from transformers import AutoTokenizer

encodings = {
    "tiktoken:r50k_base": tiktoken.get_encoding("r50k_base"),
    "tiktoken:cl100k_base": tiktoken.get_encoding("cl100k_base"),
    "tiktoken:o200k_base": tiktoken.get_encoding("o200k_base"),
}
hf_tokenizers = {
    "hf:gpt2": AutoTokenizer.from_pretrained("gpt2"),
    "hf:llama": AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-chat-hf"),
    "hf:t5-small": AutoTokenizer.from_pretrained("t5-small"),
}

def view(ids, pieces, decoded, text):
    return {"pieces": pieces, "ids": ids, "token_count": len(ids),
            "roundtrip_match": decoded == text}

def tiktoken_view(enc, text):
    ids = enc.encode(text)
    return view(ids, [enc.decode([i]) for i in ids], enc.decode(ids), text)

def hf_view(tok, text):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return view(ids, tok.convert_ids_to_tokens(ids),
                tok.decode(ids, skip_special_tokens=True), text)

def inspect_text(text):
    rows = [{"tool": n, "text": text, **tiktoken_view(e, text)} for n, e in encodings.items()]
    rows += [{"tool": n, "text": text, **hf_view(t, text)} for n, t in hf_tokenizers.items()]
    return pd.DataFrame(rows)

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 60)
df = inspect_text("Café 🚀")
print(df[["tool", "token_count", "roundtrip_match"]].to_string(index=False))
print(df[["tool", "pieces"]].to_string(index=False))
print(df[["tool", "ids"]].to_string(index=False))
```

```text
                tool  token_count  roundtrip_match
  tiktoken:r50k_base            6             True
tiktoken:cl100k_base            6             True
 tiktoken:o200k_base            4             True
             hf:gpt2            6             True
            hf:llama            7             True
         hf:t5-small            3            False
                tool                                       pieces
  tiktoken:r50k_base                         [C, af, é,  �, �, �]
tiktoken:cl100k_base                         [C, af, é,  �, �, �]
 tiktoken:o200k_base                              [C, afé,  �, �]
             hf:gpt2                       [C, af, Ã©, ĠðŁ, ļ, Ģ]
            hf:llama [▁C, afé, ▁, <0xF0>, <0x9F>, <0x9A>, <0x80>]
         hf:t5-small                            [▁Café, ▁, <unk>]
                tool                                     ids
  tiktoken:r50k_base       [34, 1878, 2634, 12520, 248, 222]
tiktoken:cl100k_base        [34, 2642, 978, 11410, 248, 222]
 tiktoken:o200k_base               [34, 103112, 169883, 222]
             hf:gpt2       [34, 1878, 2634, 12520, 248, 222]
            hf:llama [315, 28059, 29871, 243, 162, 157, 131]
         hf:t5-small                           [18131, 3, 2]
```

**Reading the output**
- The token counts are 6, 6, 4, 6, 7 and 3, and the ids and pieces equal those the lab printed in its own saved output.
- `o200k_base` needs only 4 tokens, because its larger vocabulary has a single piece for "afé".
- Llama writes the emoji as four byte tokens (`<0xF0>` and so on), and a leading `▁` marks the start of a word.
- `t5-small` gives only 3 tokens and `roundtrip_match` is `False`: the rocket became `<unk>`, which means "unknown".

**Line by line**
- The `view` helper holds the shared fields, so the two view functions differ only in how they get ids and pieces.
- `**tiktoken_view(e, text)` unpacks the dictionary into the row, next to `tool` and `text`.
- The pieces of GPT-2 look strange because that tokenizer maps every byte to a printable character.

#### Stage 4: ten texts and the ranking

Next, we count tokens for the ten example texts and average them. This reproduces the lab's efficiency ranking.

```python
import pandas as pd
import tiktoken
from transformers import AutoTokenizer

examples = [
    "Hello world",
    "Café 🚀",
    "def add(x, y): return x + y",
    "नमस्ते world",
    "The cat sat on the mat.",
    "Email me at demo@example.com by 10:30 AM.",
    "GPU-memory-efficient attention is important for long-context models.",
    "🙂🙂🙂 emoji-rich text with symbols ©™✓",
    "Multiple     spaces and new lines\ttoo.",
    "Translate this sentence from English to Hindi: The weather is pleasant today.",
]

def count_tiktoken(enc):
    return lambda text: len(enc.encode(text))

def count_hf(tok):
    return lambda text: len(tok(text, add_special_tokens=False)["input_ids"])

counters = {
    "tiktoken:r50k_base": count_tiktoken(tiktoken.get_encoding("r50k_base")),
    "tiktoken:cl100k_base": count_tiktoken(tiktoken.get_encoding("cl100k_base")),
    "tiktoken:o200k_base": count_tiktoken(tiktoken.get_encoding("o200k_base")),
    "hf:gpt2": count_hf(AutoTokenizer.from_pretrained("gpt2")),
    "hf:llama": count_hf(AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-chat-hf")),
    "hf:t5-small": count_hf(AutoTokenizer.from_pretrained("t5-small")),
}

table = pd.DataFrame({name: [fn(t) for t in examples] for name, fn in counters.items()},
                     index=[f"[{i}]" for i in range(len(examples))])
pd.set_option("display.width", 200)
print(table.to_string())
print()
print(table.mean().sort_values().round(1).to_string())
print()
print("characters per example:", [len(t) for t in examples])
```

```text
     tiktoken:r50k_base  tiktoken:cl100k_base  tiktoken:o200k_base  hf:gpt2  hf:llama  hf:t5-small
[0]                   2                     2                    2        2         2            2
[1]                   6                     6                    4        6         7            3
[2]                  11                    10                   10       11        11           16
[3]                  13                     7                    5       13         8            3
[4]                   7                     7                    7        7         7            9
[5]                  14                    13                   13       14        17           14
[6]                  14                    11                   11       14        14           17
[7]                  16                    15                   11       16        25           15
[8]                  12                     9                    9       12        10            7
[9]                  15                    14                   14       15        16           15

tiktoken:o200k_base      8.6
tiktoken:cl100k_base     9.4
hf:t5-small             10.1
tiktoken:r50k_base      11.0
hf:gpt2                 11.0
hf:llama                11.7

characters per example: [11, 6, 27, 12, 23, 41, 68, 36, 38, 77]
```

**Reading the output**
- The averages 8.6, 9.4, 10.1, 11.0, 11.0 and 11.7 equal the lab's saved ranking to the last digit.
- The Hindi text (row 3) costs 13 tokens in the two oldest byte tokenizers and 5 in `o200k_base`.
- Code (row 2) costs 16 tokens in `t5-small` against 10 in `cl100k_base`: `t5-small` splits `y` and `x` apart from their spaces.
- Row 8, many spaces and a tab, costs 12 tokens in GPT-2 and only 7 in `t5-small`, which throws the extra spaces away.

**Line by line**
- `lambda text: len(...)` closes over the encoder, so each entry of `counters` is a function from text to count.
- `table.mean().sort_values()` averages each column, and the lowest number comes first.

:::note Surprise: a low count is not always a good count
- `hf:t5-small` ranks third in the ranking above, ahead of `r50k_base` and GPT-2.
- The cause is in rows 1, 3 and 7: its tokens for the rocket, the Hindi word and the emoji are all `<unk>`.
- For "नमस्ते world" it returns `['▁', '<unk>', '▁world']`, 3 tokens, and decoding gives back only " world".
- The same happens with the "™" and "✓" symbols: they come back as "TM" or are lost.
- A tokenizer that drops what it cannot read looks cheap and is wrong. Always read the round-trip column next to the count.
:::

:::note Correction
- In the notebook's table, `t5-small` is listed as WordPiece with `##` marks, with a vocabulary of 30,522, and `r50k_base` as 50,000.
- The printed pieces start with `▁` and the files include `spiece.model`, so it is a SentencePiece tokenizer.
- The printed vocabulary sizes are 32,100 for `t5-small` and 50,257 for `r50k_base`.
- The notebook's key takeaways say that `roundtrip_match=False` comes from Unicode normalisation.
- For `t5-small` here, the text was lost because of `<unk>`, which is more than normalisation.
:::

#### Stage 5: vocabulary, limits and your own text

Finally the metadata table and the reusable last cell: what each tokenizer is called, how big its vocabulary is, and how it splits a sentence of your own.

```python
import pandas as pd
import tiktoken
from transformers import AutoTokenizer

encodings = {n: tiktoken.get_encoding(n) for n in ["r50k_base", "cl100k_base", "o200k_base"]}
hf_tokenizers = {
    "hf:gpt2": AutoTokenizer.from_pretrained("gpt2"),
    "hf:llama": AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-chat-hf"),
    "hf:t5-small": AutoTokenizer.from_pretrained("t5-small"),
}

def safe_vocab_size(tok):
    try:
        return tok.vocab_size
    except Exception:
        return len(tok.get_vocab()) if hasattr(tok, "get_vocab") else None

rows = []
for name, tok in hf_tokenizers.items():
    rows.append({"tool": name, "class": tok.__class__.__name__,
                 "vocab_size": safe_vocab_size(tok),
                 "model_max_length": tok.model_max_length,
                 "special": tok.all_special_tokens[:3]})
for name, enc in encodings.items():
    rows.append({"tool": "tiktoken:" + name, "class": enc.__class__.__name__,
                 "vocab_size": enc.n_vocab, "model_max_length": None, "special": "encoding-defined"})
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).to_string(index=False))

text = "Large language models require careful token budgeting for long-context prompting."
print()
for name, enc in encodings.items():
    ids = enc.encode(text)
    print(f"{'tiktoken:' + name:22s}{len(ids):3d}", [enc.decode([i]) for i in ids])
for name, tok in hf_tokenizers.items():
    ids = tok(text, add_special_tokens=False)["input_ids"]
    print(f"{name:22s}{len(ids):3d}", tok.convert_ids_to_tokens(ids))
```

```text
                tool          class  vocab_size                model_max_length              special
             hf:gpt2  GPT2Tokenizer       50257                            1024      [<|endoftext|>]
            hf:llama LlamaTokenizer       32000 1000000000000000019884624838656   [<s>, </s>, <unk>]
         hf:t5-small    T5Tokenizer       32100                             512 [</s>, <unk>, <pad>]
  tiktoken:r50k_base       Encoding       50257                            None     encoding-defined
tiktoken:cl100k_base       Encoding      100277                            None     encoding-defined
 tiktoken:o200k_base       Encoding      200019                            None     encoding-defined

tiktoken:r50k_base     14 ['Large', ' language', ' models', ' require', ' careful', ' token', ' budget', 'ing', ' for', ' long', '-', 'context', ' prompting', '.']
tiktoken:cl100k_base   13 ['Large', ' language', ' models', ' require', ' careful', ' token', ' budget', 'ing', ' for', ' long', '-context', ' prompting', '.']
tiktoken:o200k_base    12 ['Large', ' language', ' models', ' require', ' careful', ' token', ' budgeting', ' for', ' long', '-context', ' prompting', '.']
hf:gpt2                14 ['Large', 'Ġlanguage', 'Ġmodels', 'Ġrequire', 'Ġcareful', 'Ġtoken', 'Ġbudget', 'ing', 'Ġfor', 'Ġlong', '-', 'context', 'Ġprompting', '.']
hf:llama               16 ['▁Lar', 'ge', '▁language', '▁models', '▁require', '▁careful', '▁token', '▁budget', 'ing', '▁for', '▁long', '-', 'context', '▁prompt', 'ing', '.']
hf:t5-small            16 ['▁Large', '▁language', '▁models', '▁require', '▁careful', '▁token', '▁budget', 'ing', '▁for', '▁long', '-', 'con', 'text', '▁prompt', 'ing', '.']
```

**Reading the output**
- The counts 14, 13, 12, 14, 16 and 16 equal the lab's own output for this sentence.
- Only `o200k_base` has a single piece for ` budgeting`; the others split it into ` budget` and `ing`.
- `o200k_base` and `cl100k_base` keep `-context` as one piece, so a bigger vocabulary absorbs frequent patterns.
- The six tokenizers need between 12 and 16 tokens for this sentence.
- A fixed budget of tokens therefore holds about a quarter fewer words in the worst tokenizer (16) than in the best (12).
- The Llama limit prints as 1000000000000000019884624838656, a placeholder that means "not set".

**Line by line**
- `safe_vocab_size` falls back to `len(tok.get_vocab())` when `vocab_size` is not available.
- `all_special_tokens[:3]` is shortened here to keep the table narrow; the lab prints them all.
- The notebook also saves a bar chart of the averages with `matplotlib`; it is left out here and the averages above are the same numbers.

### Fertility: why the language matters

The notebook's ten texts hide a bigger effect. Fertility is the number of tokens per word, and it depends on the language.

- Worked example by hand for the toy sentence "the cat sat on the mat":
  1. It has 6 words and 22 characters.
  2. A tokenizer with one token per character gives 22 tokens, so fertility is 22 divided by 6, which is 3.67.
  3. A tokenizer with one token per word gives 6 tokens, so fertility is 1.00.
- In words: fertility says how many pieces a tokenizer needs to write one word.
- Cost, speed and context length all grow with the token count, so high fertility means paying more for the same meaning.

#### The same sentence in English and Hindi, in the real tokenizers

We now count tokens per word for one English and one Hindi sentence in the six real tokenizers. The Hindi sentence is an addition, because the notebook has no pure Hindi example.

```python
import tiktoken
from transformers import AutoTokenizer

texts = {
    "English": "The weather is pleasant today.",
    "Hindi": "आज मौसम सुहावना है।",
}

def tiktoken_ids(name):
    enc = tiktoken.get_encoding(name)
    return lambda t: (enc.encode(t), enc.decode)

def hf_ids(name):
    tok = AutoTokenizer.from_pretrained(name)
    return lambda t: (tok(t, add_special_tokens=False)["input_ids"],
                      lambda ids: tok.decode(ids, skip_special_tokens=True))

tokenizers = {
    "r50k_base": tiktoken_ids("r50k_base"),
    "cl100k_base": tiktoken_ids("cl100k_base"),
    "o200k_base": tiktoken_ids("o200k_base"),
    "gpt2": hf_ids("gpt2"),
    "llama-2": hf_ids("NousResearch/Llama-2-7b-chat-hf"),
    "t5-small": hf_ids("t5-small"),
}

for lang, text in texts.items():
    words = len(text.split())
    print(f"{lang}: {len(text)} characters, {words} words")
    for name, run in tokenizers.items():
        ids, decode = run(text)
        print(f"  {name:12s} tokens={len(ids):3d} fertility={len(ids) / words:5.2f} "
              f"lossless={decode(ids) == text}")
```

```text
English: 30 characters, 5 words
  r50k_base    tokens=  6 fertility= 1.20 lossless=True
  cl100k_base  tokens=  6 fertility= 1.20 lossless=True
  o200k_base   tokens=  6 fertility= 1.20 lossless=True
  gpt2         tokens=  6 fertility= 1.20 lossless=True
  llama-2      tokens=  6 fertility= 1.20 lossless=True
  t5-small     tokens=  6 fertility= 1.20 lossless=True
Hindi: 19 characters, 4 words
  r50k_base    tokens= 30 fertility= 7.50 lossless=True
  cl100k_base  tokens= 21 fertility= 5.25 lossless=True
  o200k_base   tokens=  8 fertility= 2.00 lossless=True
  gpt2         tokens= 30 fertility= 7.50 lossless=True
  llama-2      tokens= 22 fertility= 5.50 lossless=True
  t5-small     tokens=  8 fertility= 2.00 lossless=False
```

**Reading the output**
- In English every tokenizer needs 6 tokens, fertility 1.20 (the full stop is a token).
- In Hindi, GPT-2 needs 30 tokens for 4 words, fertility 7.50, which is 6.25 times its English fertility.
- `o200k_base` needs only 8 tokens, fertility 2.00, so a bigger and more multilingual vocabulary pays off.
- `t5-small` also shows 8 tokens, but it is `lossless=False`: the cheap count is the lost text again.

**Line by line**
- The lambdas return the ids and the decode function together, so one loop works for both libraries.
- Fertility uses `text.split()`, a crude word count that does not know about punctuation attached to words.

### Your own tokenizers: characters, words and a small BPE

:::note Added for this site
- This section is not in the notebook. It builds three tiny tokenizers so you can see why the numbers in the comparison move.
:::

Real tokenizers are trained on terabytes. The code and the lab below train three tiny ones on an 8-sentence corpus.

#### Stage 1: characters and words, the two extremes

First the two simplest tokenizers: one token per character and one token per known word. Both treat anything not seen in training as `[UNK]`.

```python
corpus = [
    "the cat sat on the mat",
    "the cat ate the rat",
    "a model reads tokens",
    "models read token ids",
    "the tokenizer splits the text into tokens",
    "tokenizers split text into pieces",
    "the model splits long words into pieces",
    "a cat reads the text",
]

chars = set("".join(corpus))
vocab = {w for line in corpus for w in line.split()}
print("distinct characters:", len(chars), " distinct words:", len(vocab))

def char_tokens(text):
    return [c if c in chars else "[UNK]" for c in text]

def word_tokens(text):
    return [w if w in vocab else "[UNK]" for w in text.split()]

for text in ["the cat sat on the mat", "the tokenizer splits rare words"]:
    n_words = len(text.split())
    for name, tokens in [("characters", char_tokens(text)), ("words", word_tokens(text))]:
        print(f"{name:11s} tokens={len(tokens):3d} fertility={len(tokens) / n_words:5.2f} unknown={tokens.count('[UNK]')}")
    print("  words:", word_tokens(text))
```

```text
distinct characters: 20  distinct words: 24
characters  tokens= 22 fertility= 3.67 unknown=0
words       tokens=  6 fertility= 1.00 unknown=0
  words: ['the', 'cat', 'sat', 'on', 'the', 'mat']
characters  tokens= 31 fertility= 6.20 unknown=0
words       tokens=  5 fertility= 1.00 unknown=1
  words: ['the', 'tokenizer', 'splits', '[UNK]', 'words']
```

**Reading the output**
- The first sentence matches the hand arithmetic: 22 characters give 22 tokens and fertility 3.67.
- The word tokenizer is perfect on words it has seen, but "rare" was never in the corpus, so it becomes `[UNK]` and the meaning is lost.
- The character tokenizer never fails on these letters, but it needs 31 tokens for 5 words, fertility 6.20.
- Each extreme has a failure: characters are long, words are brittle.

**Line by line**
- `{w for line in corpus for w in line.split()}` is a set of every distinct word.
- Both functions return `[UNK]` for anything outside the training data.

#### Stage 2: learn the first three BPE merges by hand and in code

Byte-pair encoding sits between the extremes: it starts from characters and glues the most frequent neighbours. We learn the first three merges and count the pairs.

- Worked example by hand, with the corpus above and a `▁` mark at the start of each word:
  1. Count how often each word occurs, then count each neighbouring pair, weighted by the word's count.
  2. The pair (`▁`, `t`) appears in 16 places: "the" 8, "text" 3, "tokens" 2, and "token", "tokenizer" and "tokenizers" once each.
  3. That is the highest count, so merge it into `▁t`. Next, (`▁t`, `h`) occurs 8 times (only in "the"), and then (`▁th`, `e`) 8 times.
- In words: BPE merges whatever pair is most frequent, and the counts are redone after every merge.

```python
from collections import Counter

corpus = [
    "the cat sat on the mat",
    "the cat ate the rat",
    "a model reads tokens",
    "models read token ids",
    "the tokenizer splits the text into tokens",
    "tokenizers split text into pieces",
    "the model splits long words into pieces",
    "a cat reads the text",
]
MARK = "▁"

def merge_word(symbols, a, b):
    out, i = [], 0
    while i < len(symbols):
        if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out

words = [([MARK] + list(w), n) for w, n in Counter(w for line in corpus for w in line.split()).items()]
print("the word 'tokens' starts as:", [s for s, n in words if "".join(s[1:]) == "tokens"][0])

for step in range(1, 4):
    counts, order = Counter(), []
    for symbols, n in words:
        for pair in zip(symbols, symbols[1:]):
            if pair not in counts:
                order.append(pair)
            counts[pair] += n
    best = max(order, key=lambda p: (counts[p], -order.index(p)))
    print(f"merge {step}: {best[0]} + {best[1]} -> {best[0] + best[1]}   (seen {counts[best]} times)")
    words = [(merge_word(s, *best), n) for s, n in words]
print("the word 'tokens' is now:", [s for s, n in words if "".join(s).replace(MARK, "") == "tokens"][0])
```

```text
the word 'tokens' starts as: ['▁', 't', 'o', 'k', 'e', 'n', 's']
merge 1: ▁ + t -> ▁t   (seen 16 times)
merge 2: ▁t + h -> ▁th   (seen 8 times)
merge 3: ▁th + e -> ▁the   (seen 8 times)
the word 'tokens' is now: ['▁t', 'o', 'k', 'e', 'n', 's']
```

**Reading the output**
- The first merge is seen 16 times, exactly the hand count; the next two are seen 8 times.
- After merge 3, "the" is a single piece `▁the`, while "tokens" only gained `▁t`.
- Note that a wrong count would show up as a different `seen` number, so the hand count is a real check.

**Line by line**
- `counts[pair] += n` adds the word's frequency, not 1: a pair in a common word counts more.
- `max(order, key=(count, -index))` breaks ties by taking the pair seen first, so the result is repeatable.
- `merge_word` replaces every adjacent copy of the chosen pair within one word.

#### Stage 3: the full toy tokenizers, and a check against a library

Finally, we put the three tokenizers together, measure four sentences at 0, 10, 20 and 40 merges, and compare the BPE with the Hugging Face `tokenizers` library trained on the same text.

```python
from collections import Counter
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

corpus = [
    "the cat sat on the mat",
    "the cat ate the rat",
    "a model reads tokens",
    "models read token ids",
    "the tokenizer splits the text into tokens",
    "tokenizers split text into pieces",
    "the model splits long words into pieces",
    "a cat reads the text",
]
sentences = [
    "the cat sat on the mat",
    "the tokenizer splits rare words",
    "the model reads unseen tokenization",
    "नमस्ते world",
]
MARK = "▁"
chars = set("".join(corpus)) | {MARK}
vocab = {w for line in corpus for w in line.split()}

def merge_word(symbols, a, b):
    out, i = [], 0
    while i < len(symbols):
        if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out

def train_bpe(merges):
    words = [([MARK] + list(w), n) for w, n in Counter(w for l in corpus for w in l.split()).items()]
    rules = []
    for _ in range(merges):
        counts, order = Counter(), []
        for symbols, n in words:
            for pair in zip(symbols, symbols[1:]):
                if pair not in counts:
                    order.append(pair)
                counts[pair] += n
        best = max(order, key=lambda p: (counts[p], -order.index(p)))
        rules.append(best)
        words = [(merge_word(s, *best), n) for s, n in words]
    return rules

def bpe_tokens(text, rules):
    out = []
    for w in text.split():
        symbols = [c if c in chars else "[UNK]" for c in [MARK] + list(w)]
        for a, b in rules:
            symbols = merge_word(symbols, a, b)
        out += symbols
    return out

def char_tokens(text):
    return [c if c in chars else "[UNK]" for c in text.replace(" ", MARK)]

def word_tokens(text):
    return [w if w in vocab else "[UNK]" for w in text.split()]

rules = {m: train_bpe(m) for m in (0, 10, 20, 40)}
print("vocabulary: characters", len(chars) + 1, " words", len(vocab) + 1,
      " bpe", [len(chars) + 1 + len(rules[m]) for m in rules])
print(f"{'sentence':38s}{'chars':>6s}{'words':>6s}   bpe tokens at 0/10/20/40 merges   fertility")
for text in sentences:
    n_words = len(text.split())
    counts = [len(bpe_tokens(text, rules[m])) for m in rules]
    print(f"{text:38s}{len(char_tokens(text)):6d}{len(word_tokens(text)):6d}   {counts}   {[round(c / n_words, 2) for c in counts]}")

tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(replacement=MARK, prepend_scheme="always")
tokenizer.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=62, special_tokens=["[UNK]"], show_progress=False))
print("\nlibrary against the code above, 40 merges (vocabulary 62)")
for text in sentences:
    library, mine = tokenizer.encode(text).tokens, bpe_tokens(text, rules[40])
    print(f"{text!r}: library {len(library)} tokens, mine {len(mine)} tokens, same pieces {library == mine}")
```

```text
vocabulary: characters 22  words 25  bpe [22, 32, 42, 62]
sentence                               chars words   bpe tokens at 0/10/20/40 merges   fertility
the cat sat on the mat                    22     6   [23, 12, 10, 9]   [3.83, 2.0, 1.67, 1.5]
the tokenizer splits rare words           31     5   [32, 23, 21, 12]   [6.4, 4.6, 4.2, 2.4]
the model reads unseen tokenization       35     5   [36, 26, 19, 14]   [7.2, 5.2, 3.8, 2.8]
नमस्ते world                              12     2   [13, 13, 13, 13]   [6.5, 6.5, 6.5, 6.5]

library against the code above, 40 merges (vocabulary 62)
'the cat sat on the mat': library 9 tokens, mine 9 tokens, same pieces True
'the tokenizer splits rare words': library 15 tokens, mine 12 tokens, same pieces False
'the model reads unseen tokenization': library 15 tokens, mine 14 tokens, same pieces False
'नमस्ते world': library 13 tokens, mine 13 tokens, same pieces True
```

**Reading the output**
- With 0 merges the BPE tokenizer is almost the character tokenizer: one extra `▁` per word, so 32 tokens against 31 for the second sentence.
- As merges grow, the count falls towards the word count: 32, 23, 21, 12 for "the tokenizer splits rare words", fertility 6.4 down to 2.4.
- Unlike the word tokenizer, it never gives up on "rare": it writes `▁r a r e` out of known letters, so only unknown letters become `[UNK]`.
- The Hindi sentence stays at 13 tokens however many merges you learn, because its letters never occurred in the corpus. Merges cannot help with characters that the tokenizer has never seen.
- The vocabulary grows with each merge, from 22 at 0 merges to 62 at 40, which is the trade: fewer tokens, but a larger table to store.
- The library gives the same pieces on two sentences and different ones on two others (15 against 12 tokens for the second). When several pairs tie in count, which one is merged first decides the later merges, and the library and this code break ties differently.
- Two correct BPE trainers on the same text can therefore give different tokenizers. This is why you never mix the ids of one tokenizer with the model of another.

**Line by line**
- `chars = ... | {MARK}` is the base alphabet: the letters of the corpus plus the word-start mark.
- `+ 1` in the vocabulary sizes counts the `[UNK]` token.
- `Metaspace(replacement=MARK, prepend_scheme="always")` makes the library mark each word start with `▁`, as the code above does.
- `vocab_size=62` is 22 base symbols plus 40 merges, so both trainers learn about the same number of merges.

### The lab: one sentence, three tokenizers

<BitsTokenizerCompareLab />

*Caption: the same sentence as characters, words and a BPE with a slider for the number of merges.*

**What each control does**
- **Play, Step, Reset**: sweep the number of BPE merges from 0 to 40, one at each tick.
- **BPE merges**: the number of merges the BPE tokenizer has learned; the character and word rows do not change.
- **sentence**: one of four preset sentences. The default is "the tokenizer splits rare words".
- **or type your own**: any sentence of up to 60 characters; it overrides the preset. Words unseen in the corpus become `[UNK]` in the word row.
- **show data**: a table with the token count, fertility, characters per token, unknown count and vocabulary size, and the BPE counts at 0, 5, 10, 20, 30 and 40 merges.

**Try it yourself**
1. Keep the default sentence and press Reset, so merges are 0.
   - The characters row shows 31 tokens (fertility 6.20), the words row 5 tokens with 1 `[UNK]`, and BPE 32 tokens.
   - Drag the slider to 10: BPE falls to 23 tokens, fertility 4.60. At 40: 12 tokens, fertility 2.40.
   - Why: each merge glues a frequent pair, so the common words `▁the` and `▁token` become one piece each.
2. With the same sentence, compare 15 merges with 20.
   - Both give 21 tokens. The merges learned between them involve other words, so this sentence does not change; at 30 merges it drops to 17.
   - Why: a merge only helps a sentence that contains the pair, and the corpus decides which pairs come early.
3. Pick the fourth sentence (Hindi followed by "world") and move the slider anywhere.
   - BPE stays at 13 tokens with 6 `[UNK]`, the characters row has 12 tokens with 6 `[UNK]`, and the words row has 2 tokens, both `[UNK]`.
   - Why: the Devanagari letters never occurred in the corpus, so no row can write them. This is the failure behind the `<unk>` in `t5-small`.

The lab's maths, in `bitsTokenizerMath.ts`, was checked against the Python above: all 492 combinations (4 sentences, 41 merge counts, 3 tokenizers) gave identical tokens.

## Notebook 2: pre-training data preparation

### What the notebook is for

- The notebook is about pre-training: a model needs a data set first, and this notebook is all about preparing it.
- It is numbered 2 in the lab and is the third notebook of the sequence, counting from notebook 0.
- Download the notebook and keep it; it takes some time to run, so it can also be run later.
- The notebook sources text from different places, so downloading takes some time.
- Once the set-up is working, loading large language models in this environment is easy; that is the advantage of the whole set-up.
- In notebooks 4 and 5, some of the code is changed to fit the resources.

:::note Correction
- This notebook is the third in the sequence, but its number is 2, because the numbering starts at 0.
:::

### Steps: run notebook 2

1. Upload the notebook, open it and choose the kernel **Python (LLM venv)**.
   - You should see the title "Pretraining Dataset Preparation" and four learning objectives.
2. Run the set-up cell (`labkit.setup()` and `labkit.ensure(...)` for `datasets` and `langdetect`).
   - You should see the `env=` line and `deps: all present (no install needed)`.
3. Run the WikiText cell.
   - It downloads from the Hugging Face Hub and prints the number of rows, `num_rows: 1801350`.
   - Downloads take a while; wait for the progress bar to finish.
4. Run the preview cell.
   - You should see about 500 characters of an article that begins "Senjō no Valkyria 3".
5. Run the cell that keeps the text column and 10,000 samples.
   - You should see `Working with 10,000 samples`.
6. Run the Alpaca cell, then the side-by-side cell.
   - You should see a data set of 52,002 rows with the columns `instruction`, `input` and `output`, and one pre-training sample next to one fine-tuning sample.
   - If a data set takes long to load, wait; the webinar says loading data sets takes time, here and in assignments.
7. Skip or run the model cell, then run the code-files cell.
   - You should see five file names fetched and listed.
8. Run the combine cell: `Combined dataset: 10,005 rows`.
9. Run the four filters in order and read the row count after each.
   - You should see 4,422, then 4,421, then 4,419 and finally 4,418 rows.
10. Run the save cell and the reload cell.
    - You should see `✅ Saved to: ./data/preprocessed_dataset.parquet` and `✅ Verified: 4,418 rows reloaded`.
11. For your assignments, create your own notebook in the environment rather than uploading one.
    - Use **File**, then **New**, then **Notebook**; the notebook is created with the **Python (LLM venv)** kernel.
    - The shared notebooks only make the first run comfortable.
    - If you understand the concept, you can write the code in a cell yourself; a copied cell is a reference example.

```mermaid
flowchart TD
  A["Wikipedia text<br/>10,000 rows"] --> C["Combine<br/>10,005 rows"]
  B["5 code files"] --> C
  C --> F1["Length filter<br/>under 50 characters out"]
  F1 --> F2["Repetition filter<br/>repeated paragraphs out"]
  F2 --> F3["Deduplication<br/>exact copies out"]
  F3 --> F4["Language filter<br/>mostly non-ASCII out"]
  F4 --> P["Parquet file<br/>4,418 rows in the lab"]
```

*Caption: the cleaning pipeline in the order the notebook runs it.*

### Pre-training data against fine-tuning data

- Pre-training data is raw, unstructured text: no labels are needed.
- Fine-tuning data is structured pairs of an instruction and a response.
- Pre-training gives broad knowledge of the world, and fine-tuning aligns behaviour.
- A model that was never pre-trained cannot be fine-tuned.
- The notebook loads Alpaca-GPT4 for the fine-tuning side of the comparison.

### Notebook 2 in code, built up in stages

The lab downloads the whole corpus and fetches code files from the web. Here the first 10,000 rows come from the first of the two stored files of the train split (157 MB), and five files from the Python standard library stand in for the fetched code files.

#### Stage 1: load the text and look at both kinds of data

We load 10,000 rows of WikiText-103 and 100 rows of the instruction data, and look at one sample of each.

```python
import datasets

first_shard = "wikitext-103-raw-v1/train-00000-of-00002.parquet"
pretraining_dataset = datasets.load_dataset("Salesforce/wikitext", data_files={"train": first_shard},
                                            split="train[:10000]")
print(pretraining_dataset)

sample = next(x for x in pretraining_dataset if len(x["text"]) > 100)
print(sample["text"][:300])

instruction_dataset = datasets.load_dataset("c-s-ale/alpaca-gpt4-data", split="train[:100]")
print(instruction_dataset)
print("Instruction:", instruction_dataset[0]["instruction"])
print("Input      :", repr(instruction_dataset[0]["input"]))
print("Output     :", instruction_dataset[0]["output"][:120])
```

```text
Dataset({
    features: ['text'],
    num_rows: 10000
})
 Senjō no Valkyria 3 : Unrecorded Chronicles ( Japanese : 戦場のヴァルキュリア3 , lit . Valkyria of the Battlefield 3 ) , commonly referred to as Valkyria Chronicles III outside Japan , is a tactical role @-@ playing video game developed by Sega and Media.Vision for the PlayStation Portable . Released in Janu
Dataset({
    features: ['instruction', 'input', 'output'],
    num_rows: 100
})
Instruction: Give three tips for staying healthy.
Input      : ''
Output     : 1. Eat a balanced and nutritious diet: Make sure your meals are inclusive of a variety of fruits and vegetables, lean pr
```

**Reading the output**
- The pre-training rows have one column, `text`, and the lab's full train split has 1,801,350 rows (the lab's own output, and the dataset card).
- The text has spaces around punctuation and `@-@` for hyphens: WikiText is already split into tokens in this way.
- The fine-tuning data has three columns: an instruction, an optional input (empty here) and the output.

**Line by line**
- `data_files={"train": first_shard}` loads one of the two stored files, so only 157 MB downloads.
- `split="train[:10000]"` takes the first 10,000 rows, which is what the notebook's `select(range(10_000))` does.
- `next(x for x in ... if len(...) > 100)` finds the first row longer than 100 characters, skipping blank lines.

:::note Correction
- The notebook's cell under the heading about code from the web downloads `facebook/opt-1.3b` (about 2.6 GB), and then loads it.
- It does not build the data set, and no later cell of this notebook uses it: the code files are fetched in the cell after it.
- It can be skipped, which saves the download and the disk space; the cell was not run here.
:::

#### Stage 2: add code files, combine, and look at what is in the raw text

Next, we add five code files and combine them with the text. Before cleaning, we count what is in the 10,005 rows.

```python
import os
import sysconfig
import datasets

first_shard = "wikitext-103-raw-v1/train-00000-of-00002.parquet"
pretraining_dataset = datasets.load_dataset("Salesforce/wikitext", data_files={"train": first_shard},
                                            split="train[:10000]")

stdlib = sysconfig.get_paths()["stdlib"]
names = ["bisect.py", "heapq.py", "fractions.py", "textwrap.py", "this.py"]
code_dataset = datasets.Dataset.from_list([
    {"text": open(os.path.join(stdlib, n), errors="ignore").read()} for n in names
])
print(code_dataset)

dataset = datasets.concatenate_datasets([pretraining_dataset, code_dataset])
print(f"Combined dataset: {dataset.num_rows:,} rows")

texts = dataset["text"]
print("empty rows       :", sum(1 for t in texts if not t.strip()))
print("heading-like rows:", sum(1 for t in texts if t.strip().startswith("=") and len(t.strip()) < 50))
print("under 50 chars   :", sum(1 for t in texts if len(t.strip()) < 50))
```

```text
Dataset({
    features: ['text'],
    num_rows: 5
})
Combined dataset: 10,005 rows
empty rows       : 3480
heading-like rows: 1623
under 50 chars   : 5583
```

**Reading the output**
- The combined data has 10,005 rows, equal to the lab's output.
- More than half of the rows (5,583 of 10,005) are shorter than 50 characters: 3,480 blank lines and 1,623 article headings such as `= Valkyria Chronicles III =`.
- The remaining 480 short rows are other short fragments.

**Line by line**
- `concatenate_datasets` stacks datasets with the same columns, so both must have only `text`.
- `errors="ignore"` skips bytes that cannot be decoded, instead of stopping.
- In the lab the five files are fetched from public code repositories at run time; here they come from the standard library, so the numbers after the first filter equal the lab and the later ones may differ by one row.

#### Stage 3: the length filter

The first filter is the simplest: drop any document shorter than 50 characters. We also print three examples of what it removes.

```python
import os
import sysconfig
import datasets

first_shard = "wikitext-103-raw-v1/train-00000-of-00002.parquet"
pretraining_dataset = datasets.load_dataset("Salesforce/wikitext", data_files={"train": first_shard},
                                            split="train[:10000]")
stdlib = sysconfig.get_paths()["stdlib"]
names = ["bisect.py", "heapq.py", "fractions.py", "textwrap.py", "this.py"]
code_dataset = datasets.Dataset.from_list([
    {"text": open(os.path.join(stdlib, n), errors="ignore").read()} for n in names
])
dataset = datasets.concatenate_datasets([pretraining_dataset, code_dataset])

def paragraph_length_filter(x):
    return len(x["text"].strip()) >= 50

removed = [t for t in dataset["text"] if len(t.strip()) < 50]
print("removed examples:", [t.strip() for t in removed if t.strip()][:3])
dataset = dataset.filter(paragraph_length_filter, load_from_cache_file=False)
print(f"After length filter: {dataset.num_rows:,} rows")
print("removed:", 10_005 - dataset.num_rows)
```

```text
removed examples: ['= Valkyria Chronicles III =', '= = Gameplay = =', '= = Plot = =']
After length filter: 4,422 rows
removed: 5583
```

**Reading the output**
- The filter keeps 4,422 rows, and so does the lab's output, which is a check that the first 10,000 rows are the same.
- The filter removed 5,583 rows, about 56 percent: the blank lines and headings.
- WikiText is one paragraph per row, so after this step every row is a real paragraph or a code file.

**Line by line**
- `.strip()` removes the surrounding whitespace first, so a row of only spaces counts as empty.
- `load_from_cache_file=False` forces the filter to run again, instead of reusing an older result.

#### Stage 4: all four filters in a row

Now the full pipeline: length, repetition, deduplication and language. We print the row count after each step, like the notebook does.

```python
import os
import re
import sysconfig
import datasets

first_shard = "wikitext-103-raw-v1/train-00000-of-00002.parquet"
pretraining_dataset = datasets.load_dataset("Salesforce/wikitext", data_files={"train": first_shard},
                                            split="train[:10000]")
stdlib = sysconfig.get_paths()["stdlib"]
names = ["bisect.py", "heapq.py", "fractions.py", "textwrap.py", "this.py"]
code_dataset = datasets.Dataset.from_list([
    {"text": open(os.path.join(stdlib, n), errors="ignore").read()} for n in names
])
dataset = datasets.concatenate_datasets([pretraining_dataset, code_dataset])
counts = [("combined", dataset.num_rows)]

def paragraph_length_filter(x):
    return len(x["text"].strip()) >= 50

def find_duplicates(paragraphs):
    unique_p, dup_chars, dup_count = set(), 0, 0
    for p in paragraphs:
        if p in unique_p:
            dup_chars += len(p)
            dup_count += 1
        else:
            unique_p.add(p)
    return dup_count, dup_chars

def paragraph_repetition_filter(x):
    text = x["text"]
    paragraphs = re.compile(r"\n{2,}").split(text.strip())
    if len(paragraphs) == 0:
        return False
    dup_paragraphs, dup_chars = find_duplicates(paragraphs)
    if dup_paragraphs / len(paragraphs) > 0.3:
        return False
    if dup_chars / len(text) > 0.2:
        return False
    return True

def deduplication(ds):
    seen = set()
    def is_unique(x):
        if x["text"] in seen:
            return False
        seen.add(x["text"])
        return True
    return ds.filter(is_unique, load_from_cache_file=False, num_proc=1)

def english_language_filter(x):
    text = x["text"].strip()
    if len(text) < 100:
        return True
    ascii_count = sum(1 for c in text if ord(c) < 128)
    return (ascii_count / len(text)) > 0.9

dataset = dataset.filter(paragraph_length_filter, load_from_cache_file=False)
counts.append(("length", dataset.num_rows))
dataset = dataset.filter(paragraph_repetition_filter, load_from_cache_file=False)
counts.append(("repetition", dataset.num_rows))
dataset = deduplication(dataset)
counts.append(("deduplication", dataset.num_rows))
dataset = dataset.filter(english_language_filter, load_from_cache_file=False, num_proc=1)
counts.append(("language", dataset.num_rows))

previous = None
for name, n in counts:
    print(f"{name:14s}{n:7,d}" + ("" if previous is None else f"   removed {previous - n:,}"))
    previous = n
print(dataset)
```

```text
combined       10,005
length          4,422   removed 5,583
repetition      4,422   removed 0
deduplication   4,420   removed 2
language        4,419   removed 1
Dataset({
    features: ['text'],
    num_rows: 4419
})
```

**Reading the output**
- The lab's own counts are 10,005, 4,422, 4,421, 4,419 and 4,418, so the length step is identical.
- Here the repetition filter removes 0 rows, the lab's removes 1, and every later count is one lower in the lab, which is the same single row.
- Every WikiText row is one paragraph (the next stage shows 0 multi-paragraph rows), so the lab's removed row must be one of its five fetched code files. The five files here all passed.
- Deduplication removed 2 rows: they are copies of one boilerplate paragraph that begins "Note : Flags indicate national team", which occurs three times among the first 10,000 rows.
- The language filter removed 1 row, a 276-character biography with Thai script, where 88.8 percent of the characters are ASCII, just under the 90 percent line.

**Line by line**
- The helper `find_duplicates` counts paragraphs seen before, and the characters in them.
- A document is dropped if more than 30 percent of its paragraphs are repeats, or if more than 20 percent of its characters are in repeats.
- `deduplication` keeps a set of texts seen so far; `num_proc=1` is needed, because with several processes each would have its own set and miss duplicates.
- The language filter keeps anything under 100 characters, because it is too short to judge.
- The ASCII ratio is a crude test for English.
- It keeps English text with a few foreign names and drops text mostly in another script.
- It would also drop any text in which more than 10 percent of the characters are accented or non-Latin.

#### Stage 5: save as parquet, reload, and check the file

We save the cleaned text and reload it. We also write the same text as a CSV to see why the lab uses parquet.

```python
import os
import re
import tempfile
import datasets

first_shard = "wikitext-103-raw-v1/train-00000-of-00002.parquet"
dataset = datasets.load_dataset("Salesforce/wikitext", data_files={"train": first_shard},
                                split="train[:10000]")
dataset = dataset.filter(lambda x: len(x["text"].strip()) >= 50, load_from_cache_file=False)

data_dir = tempfile.mkdtemp()
file_path = os.path.join(data_dir, "preprocessed_dataset.parquet")
dataset.to_parquet(file_path)
print("saved rows:", dataset.num_rows, " parquet bytes:", os.path.getsize(file_path))

csv_path = os.path.join(data_dir, "preprocessed_dataset.csv")
dataset.to_csv(csv_path)
print("csv bytes   :", os.path.getsize(csv_path))

dataset_check = datasets.Dataset.from_parquet(file_path)
print("reloaded rows:", dataset_check.num_rows, dataset_check.column_names)
print("identical text:", dataset_check["text"] == dataset["text"])

paragraph_split = re.compile(r"\n{2,}")
multi = sum(1 for t in dataset["text"] if len(paragraph_split.split(t.strip())) > 1)
print("wiki rows with more than one paragraph:", multi)
```

```text
saved rows: 4417  parquet bytes: 1657246
csv bytes   : 2904328
reloaded rows: 4417 ['text']
identical text: True
wiki rows with more than one paragraph: 0
```

**Reading the output**
- The 4,417 Wikipedia rows (without the five code files) take 1,657,246 bytes as parquet and 2,904,328 bytes as CSV, so parquet is about 43 percent smaller.
- The reloaded data has the same rows, the same column and identical text.
- 0 of the Wikipedia rows hold more than one paragraph, which explains why the repetition filter did nothing to them.
- In the lab, the file is saved under `./data/` on the persistent volume, so it survives a restart and notebook 3 can read it.

**Line by line**
- `tempfile.mkdtemp()` makes a throwaway folder here; the lab writes to `./data` on its volume.
- `dataset.to_parquet` and `Dataset.from_parquet` are a matched pair, and the equality check compares every row.

#### Stage 6: how the repetition filter breaks

The repetition filter did nothing on this corpus, so we test it on made-up documents. This is the failure case.

```python
import re

def find_duplicates(paragraphs):
    unique_p, dup_chars, dup_count = set(), 0, 0
    for p in paragraphs:
        if p in unique_p:
            dup_chars += len(p)
            dup_count += 1
        else:
            unique_p.add(p)
    return dup_count, dup_chars

def keep(text):
    paragraphs = re.compile(r"\n{2,}").split(text.strip())
    dup_paragraphs, dup_chars = find_duplicates(paragraphs)
    return dup_paragraphs / len(paragraphs) <= 0.3 and dup_chars / len(text) <= 0.2

spam = "Buy now and save big today.\n\n" * 5 + "Last chance to order this item."
one_repeat_in_four = "Alpha paragraph.\n\nBeta paragraph.\n\nGamma paragraph.\n\nAlpha paragraph."
one_long_paragraph = "the same words again and again " * 20

for name, doc in [("spam", spam), ("one repeat in four", one_repeat_in_four),
                  ("one long looping paragraph", one_long_paragraph)]:
    paragraphs = re.compile(r"\n{2,}").split(doc.strip())
    dups, chars = find_duplicates(paragraphs)
    print(f"{name:28s} paragraphs={len(paragraphs)} dup={dups} dup_chars={chars} keep={keep(doc)}")
```

```text
spam                         paragraphs=6 dup=4 dup_chars=108 keep=False
one repeat in four           paragraphs=4 dup=1 dup_chars=16 keep=False
one long looping paragraph   paragraphs=1 dup=0 dup_chars=0 keep=True
```

**Reading the output**
- The spam document has 6 paragraphs, 4 of them repeats, so it is removed by the first rule (4 of 6 is above 0.3).
- "One repeat in four" has a repeat ratio of 0.25, under 0.30, but the repeated characters are 16 of 69, which is about 0.23 and above 0.20, so the second rule removes it.
- A single long paragraph that loops is kept: the filter splits on blank lines, so it cannot see repetition inside a paragraph.
- That is the situation of WikiText, where every row is one paragraph, and a looping row would pass.

**Line by line**
- The two thresholds, 0.3 and 0.2, are the notebook's; they are choices, not laws.
- To catch repetition inside a paragraph, you would split on sentences instead, which this notebook does not do.

:::note Added for this site
- The two checks above (the multi-paragraph count and the made-up documents) are not in the notebook. They explain why the repetition filter removes nothing from WikiText.
:::

## Common mistakes

- **Mistake: running a cell that holds your key and sharing the notebook.**
  - Why it feels right: it is the quickest way to make the cell work.
  - Instead: keep the key in the environment variable, print only its length, and revoke it if it ever leaks.
- **Mistake: choosing the tokenizer with the lowest token count.**
  - Why it feels right: fewer tokens means lower cost and a longer effective context.
  - Instead: read the round-trip column too. `t5-small` was cheap because it turned the rocket and the Hindi word into `<unk>`.
- **Mistake: using the ids of one tokenizer with the model of another.**
  - Why it feels right: both are numbers for the same text.
  - Instead: always load the tokenizer that belongs to the model. "af" is 1878 in GPT-2 and 2642 in `cl100k_base`.
- **Mistake: trusting a filter because it ran without an error.**
  - Why it feels right: the cell printed a row count.
  - Instead: read the count before and after each filter. The repetition filter changed nothing here, and the reason is the shape of the data.
- **Mistake: running every cell of a notebook blindly, including a 2.6 GB download.**
  - Why it feels right: the notebook was shared to be run top to bottom.
  - Instead: read each cell first. The model download in notebook 2 can be skipped.

## Practice questions

:::note Added for this site
- There is no quiz for this webinar. These questions are written for the site, and the answers use numbers from the runs above.
:::

<details>
<summary><strong>Q1 (Easy).</strong> Why is the key kept in an environment variable and not typed into a notebook cell?</summary>

- A notebook is saved with its cells, and often shared.
- A key typed in a cell is saved and shared with it.
- An environment variable lives on the server, outside the notebook.
- If a key is ever exposed, revoke it and make a new one.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> The prompt "Machine learning is revolutionizing" is 5 tokens and `max_length=50`. How many new tokens are generated?</summary>

- `max_length` counts the prompt and the new tokens together.
- 50 minus 5 is 45 new tokens, which is what the run printed.
- To ask for 50 new tokens, use `max_new_tokens=50`.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> What is the fertility of a tokenizer that writes "the cat sat on the mat" as 12 tokens?</summary>

- The sentence has 6 words.
- 12 divided by 6 is 2.0.
- In words: each word costs two tokens on average.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> `t5-small` has the third-lowest average token count of six. Should you pick it for a multilingual project?</summary>

- No. Its low count partly comes from `<unk>` tokens: the Hindi word and the emoji were replaced.
- Decoding returned " world" for "नमस्ते world", so the text was lost.
- Check `roundtrip_match` and compare token counts only among tokenizers that are lossless.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> In the toy BPE, the Hindi sentence stays at 13 tokens however many merges you learn. Why, and what would fix it?</summary>

- A merge only joins symbols that exist in the vocabulary. The Devanagari letters never occurred in the 8 training sentences, so each one became `[UNK]`.
- More merges cannot help with unseen characters.
- Training on a corpus that includes the script, or starting from bytes, as GPT-2 does, would fix it: a byte-level tokenizer has no unknown input.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> The length filter removed 5,583 of 10,005 rows. What were they, and is that a worry?</summary>

- They were blank lines (3,480) and short headings such as `= = Plot = =` (1,623), plus about 480 other short fragments.
- This is not a worry: those rows teach the model nothing, and dropping them is the point of the filter.
- It is a reminder that raw dumps contain structure that is not text.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Why does `deduplication` need `num_proc=1`?</summary>

- The function remembers every text it has seen in a set.
- With several worker processes, each would get its own copy of the set, so a text seen in one worker would look new to another.
- Duplicates would survive. One process keeps one set.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Design a repetition test that would catch the "one long looping paragraph", and say what it might wrongly remove.</summary>

- Split the document into sentences, or into windows of a fixed number of words, and count repeats among those instead of among paragraphs.
- Remove the document if the share of repeated windows is above a threshold, such as 0.2.
- It might wrongly remove legal text or song-like text that repeats on purpose, so measure it on a sample before using it.

</details>

## Go deeper

Sources opened on 1 December 2026:

- Hugging Face, "User access tokens": the roles `read`, `write` and `fine-grained`, one token per use, and revoking a leaked token. https://huggingface.co/docs/hub/security-tokens
- Hugging Face, "Tokenizers quicktour": training a BPE tokenizer with a pre-tokenizer and an unknown token. https://huggingface.co/docs/tokenizers/quicktour
- Hugging Face dataset card for WikiText: sizes, splits, licence and format (headings, spaced punctuation, `@-@`). https://huggingface.co/datasets/Salesforce/wikitext
- Model and dataset cards read through the Hub on the same date: GPT-2 (MIT), `t5-small` (Apache-2.0), Alpaca-GPT4 data (CC BY 4.0).
- Class notes: [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization), [Token embeddings](/docs/bits/llm-for-gen-ai/session-1/embeddings), [Pre-training data pipeline](/docs/bits/llm-for-gen-ai/session-2/pre-training-data), [Instruction fine-tuning](/docs/bits/llm-for-gen-ai/session-3/instruction-fine-tuning).

## Check yourself

- I can store a Hugging Face key in an environment variable and check that Python sees it without printing it.
- I can load GPT-2 on the CPU and explain what `max_length` counts.
- I can explain why `device_map="cpu"` needs `accelerate`.
- I can tell a token count from fertility, and compute fertility by hand.
- I can read a round-trip result and say when a low token count is not a good sign.
- I can explain why the same Hindi sentence costs more tokens in an older tokenizer.
- I can name the four cleaning filters, in order, and say what each removes.
- I can explain why the repetition filter does nothing on one-paragraph rows.
- I can save a cleaned data set to parquet and reload it.
- I can start my own notebook in the lab with the right kernel.

## Where to go next

- Next chapter: [Packing, model design and the pre-training loop](/docs/bits/llm-for-gen-ai/webinar/web1/packing-model-pretraining). It reads the parquet file written here.
- Previous chapter: [Environment set-up and labkit](/docs/bits/llm-for-gen-ai/webinar/web1/environment-labkit).
- Related class chapters: [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization) and [Pre-training data pipeline](/docs/bits/llm-for-gen-ai/session-2/pre-training-data).
- Webinar overview: [Webinars](/docs/bits/llm-for-gen-ai/webinar/overview).
