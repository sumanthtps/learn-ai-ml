---
id: bits-llm-web1-packing-model-pretraining
title: "Packing the data, preparing the model and running the pre-training loop"
sidebar_label: "Webinar 1 · Packing and pre-training"
sidebar_position: 5
slug: /bits/llm-for-gen-ai/webinar/web1/packing-model-pretraining
description: "Notebooks 3, 4 and 5 of the lab, built up in small runnable stages: pack tokens into fixed blocks, design and prune a Llama-style model, then run a 30-step next-token training loop and read its loss."
tags: [bits, llm, webinar]
---

import BitsPackingLossLab from '@site/src/components/viz/BitsPackingLossLab';

**In one line.** Turn cleaned text into fixed-length blocks of token ids, build a model of the right shape, and train it to predict the next token.

:::note Source and status
- This chapter follows the second half of the first webinar of Large Language Models for Generative AI (S1-26_AIMLCZG536), held on 18 November 2026.
- It covers the data-packing notebook, the model-design notebook, the pre-training-loop notebook and the closing questions.
- The files discussed are the lab's six notebooks and `labkit.py`.
- Every code block here was run on a laptop CPU with Python 3.12.4, torch 2.15.0, transformers 4.46.3, datasets 5.0.1 and numpy 2.5.5. The lab itself ran on a GPU with datasets 3.1.0.
- The lab's tokenizer and model shape come from `HuggingFaceTB/SmolLM2-360M`, licence Apache-2.0, read from its model card on 1 December 2026.
- The text comes from WikiText-2 (`Salesforce/wikitext`, licences CC-BY-SA-3.0 and GFDL, read from the dataset card on 1 December 2026). It was downloaded at run time and is not redistributed here.
- The lab used WikiText-103. WikiText-2 gives the same first documents, so the shard has the same counts as the lab's saved output (442 documents, 69,185 tokens, 2,162 blocks).
- The SmolLM2 weights (about 724 MB) were not downloaded. Parameter counts and the pruning code are run on the real architecture with random weights.
- Anything labelled "the lab's own output" is read from the saved cells of the lab notebooks, not run here.
- Not run here: the GPU, the bfloat16 path and the Kubeflow volumes.
- The webinar had no quiz. The practice questions are added for this site.
:::

:::tip Before you start
- You should know what a token and a tokeniser are: see [Tokenization](/docs/bits/llm-for-gen-ai/session-1/tokenization).
- You should know what pre-training data looks like: see [The pre-training data pipeline](/docs/bits/llm-for-gen-ai/session-2/pre-training-data).
- You should know what next-token training means: see [Pre-training objectives](/docs/bits/llm-for-gen-ai/session-2/pre-training-objectives).
- The lab must already be running: see [Before you start](/docs/bits/llm-for-gen-ai/webinar/web1/before-you-start).
- Reading time: about 60 minutes, plus 10 minutes to run the code.
- After this chapter you can:
  - pack a token stream into blocks and say how many tokens padding would waste;
  - build a model config, count its parameters by hand and prune layers;
  - run a short training loop and read its loss and learning-rate log.
:::

## In 30 seconds

- Everyday example: you have a pile of notes of different lengths and a filing box that holds exactly 32 words per card.
- You write the notes one after another and cut a card every 32 words. No card is empty.
- Analogy: a loaf of bread sliced into equal slices, instead of one slice per loaf with the crumbs left over.
- The model then learns one thing: given the words so far, guess the next word.
- The guess is scored by the cross-entropy loss. A low loss means the model gave the real next word a high probability.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Block (`max_seq_length`) | Number of tokens in each training row | 32 in the lab |
| Packing | Join all documents into one stream, then cut equal blocks | 37 tokens, block 8: 4 blocks |
| BOS and EOS | Special ids that mark the start and end of a document | id 0 for SmolLM2 |
| Shard | One equal piece of a dataset | 1 of 10 pieces |
| Parquet | A column file format that stores a table compactly | `packaged_pretrain_dataset.parquet` |
| Config | The blueprint of a model: layers, widths, heads | `LlamaConfig` |
| Depth pruning | Remove whole layers to make a smaller model | 32 layers to 30 |
| Warm-up | Learning rate climbs from 0 to its peak over the first steps | 10 steps to 5e-5 |
| Cross-entropy | Loss equal to minus the log of the probability given to the right token | 0.5 gives 0.69 |
| Checkpoint | Files saved so training can stop and resume | weights plus optimiser state |

## The three notebooks, in order

- Notebook 3 packs the data. Its input is the cleaned table from notebook 2 and its output is a packed parquet file.
- Notebook 4 prepares the model. It compares three ways to start a model and saves one.
- Notebook 5 trains the saved model on the packed file for 30 steps, plots the loss and saves the result.
- The notebooks are connected. The output of each one is the input of the next.

```mermaid
flowchart LR
    N2["Notebook 2<br/>preprocessed_dataset.parquet"] --> N3["Notebook 3<br/>tokenise and pack"]
    N3 --> P["packaged_pretrain_dataset.parquet<br/>2,162 rows of 32 ids"]
    N4["Notebook 4<br/>config, three starts, prune"] --> M["SmolLM2-26L-pruned-init<br/>folder"]
    P --> N5["Notebook 5<br/>Trainer, 30 steps"]
    M --> N5
    N5 --> O["trained model<br/>and loss curve"]
```

- The picture shows which file each notebook reads and which it writes.
- Notebooks 3 and 4 do not depend on each other. Notebook 5 needs both outputs.

## Data packing for pre-training

### What the notebook does

- The notebook before this one prepared the datasets. This one packs them for pre-training.
- The code was tested with the lab's configuration (the RTX 6000 GPU and the pinned library versions).
- It loads the cleaned dataset that the previous notebook saved.
- It sets up the lab helper and the Hugging Face cache, exactly as the earlier notebooks did.
- It converts the text into numerical token ids.
- It reports that the input file was found in the data directory.
- It uses the SmolLM2 tokenizer, a byte-pair-encoding (BPE) tokeniser. In the recording it is spoken as "small LM 2".
- It adds BOS and EOS markers so that the model can see where one document ends and the next begins.
- It then joins everything into one stream and cuts it into equal blocks. This is the part about variable lengths: documents have different lengths, blocks do not.
- It reports 4,418 cleaned documents loaded.
- It saves the result as a parquet file, which the next notebook uses.
- Loading the tokeniser and the model configuration takes a little time. Wait for the cell to finish.

:::note Correction
- The tokeniser is SmolLM2 and the file written is `packaged_pretrain_dataset.parquet`. The recording's "small LM 2" and "data packaging" are the same names, mis-heard.
- The kernel to choose is the one registered by `setup_env.sh`, called "Python (LLM venv)". The recording hears it as "Python MLM VNV".
:::

### Steps to run it

1. Download `notebook_3_data_packing.ipynb` from the chat or the course portal.
   - You should see: a file in your Downloads folder.
2. In the notebook server's file browser, open the folder that holds `labkit.py`. Click Upload and choose the notebook.
   - You should see: the notebook listed beside `labkit.py`.
   - If `labkit.py` is elsewhere: `import labkit` fails with `ModuleNotFoundError`. Move the notebook to that folder.
3. Double-click the notebook to open it. Choose Kernel, then Change Kernel, then "Python (LLM venv)".
   - You should see: the kernel name at the top right of the notebook.
   - If the name is missing: wait a minute, then re-run `setup_env.sh` from the terminal.
4. Run the first code cell. It calls `labkit.setup()` and `labkit.ensure(...)`.
   - You should see: a line starting `env=kubeflow device=cuda dtype=bfloat16 gpu=...`, then `deps: all present (no install needed)`.
5. Run the cell that looks for `./data/preprocessed_dataset.parquet`.
   - You should see: `Input file found`.
   - If it raises `FileNotFoundError`: run notebook 2 first. It is the notebook that writes that file.
6. Run the remaining cells in order. The tokeniser files download once.
   - You should see: the dataset size, the shard size, the tokeniser line, the packed shape and the saved path.
7. Run the last cell. It reloads the parquet file to check it.
   - You should see: the same number of rows that you saved.

```mermaid
flowchart TD
    A["1 Download the notebook"] --> B["2 Upload beside labkit.py"]
    B --> C["3 Choose the kernel"]
    C --> D["4 Run setup cell"]
    D --> E{"5 Input file found?"}
    E -- "no" --> F["Run notebook 2 first"]
    E -- "yes" --> G["6 Run the other cells"]
    G --> H["7 Reload and verify the parquet"]
```

- Each box carries the number of the step above it.

### Worked example by hand

- Take five documents of 3, 9, 4, 6 and 5 tokens, and a block of 8 tokens.
- Each document gets one BOS and one EOS, so the lengths become 5, 11, 6, 8 and 7.

1. The stream has $5 + 11 + 6 + 8 + 7 = 37$ tokens.
2. Whole blocks: $\lfloor 37 / 8 \rfloor = 4$.
3. Left over: $37 - 4 \times 8 = 5$ tokens, which are dropped.
4. Packed slots: $4 \times 8 = 32$. Padding: 0.
5. One document per row with a block of 8: 5 rows, 40 slots.
6. Padding in that layout: $3 + 0 + 2 + 0 + 1 = 6$. Cut off: the 11-token document loses 3.

- In words: packing wastes at most one block of tail tokens, while one document per row wastes the gap between each document and the block.

### Incremental code, stage 1: the stream and the block count

- The smallest version builds the five toy documents, joins them and counts blocks.

```python
import numpy as np

lengths = [3, 9, 4, 6, 5]
docs, nxt = [], 1
for n in lengths:
    docs.append(list(range(nxt, nxt + n)))
    nxt += n
BOS = EOS = 0
block = 8

stream = np.concatenate([[BOS] + d + [EOS] for d in docs])
print("stream length :", len(stream))
print("whole blocks  :", len(stream) // block)
print("left over     :", len(stream) % block)
```

**Reading the output.**

```text
stream length : 37
whole blocks  : 4
left over     : 5
```

- 37, 4 and 5 are the numbers from steps 1 to 3 above.
- A left-over of 8 or more would mean a wrong block count.

**Line by line.**

- `[BOS] + d + [EOS]` wraps each document in markers before joining.
- `np.concatenate` makes one flat array out of the list of lists.
- `len(stream) % block` is the remainder, the tokens that do not fill a block.

### Incremental code, stage 2: reshape, and compare with one document per row

- This stage adds the reshape that makes the blocks, and the one-document-per-row layout for comparison.

```python
import numpy as np

lengths = [3, 9, 4, 6, 5]
docs, nxt = [], 1
for n in lengths:
    docs.append(list(range(nxt, nxt + n)))
    nxt += n
BOS = EOS = 0
block = 8

stream = np.concatenate([[BOS] + d + [EOS] for d in docs])
usable = len(stream) - len(stream) % block
packed = stream[:usable].reshape(-1, block)
print(packed)
print("packed rows:", len(packed), " slots:", packed.size, " padding: 0", " dropped:", len(stream) - usable)

rows = []
for d in docs:
    ids = ([BOS] + d + [EOS])[:block]
    rows.append(ids + [-1] * (block - len(ids)))
rows = np.array(rows)
print(rows)
pad = int((rows == -1).sum())
cut = sum(max(0, n + 2 - block) for n in lengths)
print("one-per-row rows:", len(rows), " slots:", rows.size, " padding:", pad, " cut off:", cut)
```

**Reading the output.**

```text
[[ 0  1  2  3  0  0  4  5]
 [ 6  7  8  9 10 11 12  0]
 [ 0 13 14 15 16  0  0 17]
 [18 19 20 21 22  0  0 23]]
packed rows: 4  slots: 32  padding: 0  dropped: 5
[[ 0  1  2  3  0 -1 -1 -1]
 [ 0  4  5  6  7  8  9 10]
 [ 0 13 14 15 16  0 -1 -1]
 [ 0 17 18 19 20 21 22  0]
 [ 0 23 24 25 26 27  0 -1]]
one-per-row rows: 5  slots: 40  padding: 6  cut off: 3
```

- Each `0 0` pair inside a packed row is an EOS followed by a BOS: a document boundary.
- The second one-per-row row ends at 10 because the 11-token document was cut. The ids 11 and 12 are lost.
- A `-1` marks padding in this toy only. In the lab, padding uses id 0.

**Line by line.**

- `stream[:usable]` drops the tail so the length divides by the block.
- `reshape(-1, block)` lets numpy work out the number of rows.
- `[:block]` cuts a long document, and `[-1] * (block - len(ids))` pads a short one.

### Incremental code, stage 3: the real tokeniser and the BOS/EOS wrapper

- This stage swaps the toy ids for the lab's SmolLM2 tokeniser and the lab's `tokenization` function.

```python
import datasets
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M")
print("vocab:", tokenizer.vocab_size, " bos:", tokenizer.bos_token_id, " eos:", tokenizer.eos_token_id)

text = "I'm a short sentence"
tokens = tokenizer.tokenize(text)
print(tokens)
print(tokenizer.convert_tokens_to_ids(tokens))

def tokenization(example):
    tokens = tokenizer.tokenize(example["text"])
    token_ids = tokenizer.convert_tokens_to_ids(tokens)
    token_ids = [tokenizer.bos_token_id] + token_ids + [tokenizer.eos_token_id]
    example["input_ids"] = token_ids
    example["num_tokens"] = len(token_ids)
    return example

demo = datasets.Dataset.from_dict({"text": ["The cat sat.", "Dogs bark loudly at night."]})
demo = demo.map(tokenization, load_from_cache_file=False)
for row in demo:
    print(row["num_tokens"], row["input_ids"])
```

**Reading the output.**

```text
vocab: 49152  bos: 0  eos: 0
['I', "'m", 'Ġa', 'Ġshort', 'Ġsentence']
[57, 5248, 253, 1890, 6330]
6 [0, 504, 2644, 2643, 30, 0]
8 [0, 40833, 13113, 33353, 418, 3163, 30, 0]
```

- The vocabulary has 49,152 entries. BOS and EOS are the same id, 0.
- The ids for "I'm a short sentence" are the same as in the lab's saved output.
- `Ġ` stands for a leading space inside a token.
- A harmless message about `TOKENIZERS_PARALLELISM` may appear after `map`. The lab helper sets that variable to false.

**Line by line.**

- `tokenizer.tokenize` returns token strings and `convert_tokens_to_ids` turns them into numbers.
- `[tokenizer.bos_token_id] + token_ids + [tokenizer.eos_token_id]` is the wrapper that marks the document boundaries.
- `num_tokens` is stored so that the total can be summed later.
- `map(..., load_from_cache_file=False)` forces a fresh run instead of reusing an old cache.

### Incremental code, stage 4: shard, tokenise, pack

- This stage is the lab's own sequence: load, shard, tokenise, join, trim, reshape.

```python
import datasets
import numpy as np
from transformers import AutoTokenizer

raw = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
raw = raw.select_columns(["text"]).select(range(10_000))
dataset = raw.filter(lambda x: len(x["text"].strip()) >= 50, load_from_cache_file=False)
print("cleaned documents:", dataset.num_rows)

dataset = dataset.shard(num_shards=10, index=0)
print("shard 0 rows:", dataset.num_rows)

tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M")

def tokenization(example):
    ids = tokenizer.convert_tokens_to_ids(tokenizer.tokenize(example["text"]))
    ids = [tokenizer.bos_token_id] + ids + [tokenizer.eos_token_id]
    example["input_ids"] = ids
    example["num_tokens"] = len(ids)
    return example

dataset = dataset.map(tokenization, load_from_cache_file=False)
print("total tokens:", int(np.sum(dataset["num_tokens"])))

input_ids = np.concatenate(dataset["input_ids"])
max_seq_length = 32
total_length = len(input_ids) - len(input_ids) % max_seq_length
print("stream:", len(input_ids), " trimmed:", total_length, " dropped:", len(input_ids) - total_length)

packed = input_ids[:total_length].reshape(-1, max_seq_length).astype(np.int32)
print("packed shape:", packed.shape)
print(packed[0])
print(tokenizer.decode(packed[0].tolist()))
```

**Reading the output.**

```text
cleaned documents: 4417
shard 0 rows: 442
total tokens: 69185
stream: 69185  trimmed: 69184  dropped: 1
packed shape: (2162, 32)
[    0  6014    90 15037   787   717  1727   105  5484   216    35  1577
   810 42228 34471   365  4931  1577 17097   226   116   176   250   129
 26453 11100   129 10391   111 11100   121 10391]
<|endoftext|> Senjō no Valkyria 3 : Unrecorded Chronicles ( Japanese : 戦場のヴァル�
```

- The shard, the token total, the dropped token, the shape and the first block all equal the lab's own saved output: 442, 69,185, 1, `(2162, 32)` and the same ids.
- The lab's saved text reports 4,418 cleaned documents loaded. This run, with only the length filter, gives 4,417.
- The lab's length filter output (4,422) included 5 code files, which leaves 4,417 text documents. The one-document gap was not traced.
- The decoded block starts with `<|endoftext|>`, the BOS token. The last character is cut because the block ends in the middle of a multi-byte character.
- A block count of 2,162 is $\lfloor 69185 / 32 \rfloor$. Check: $2162 \times 32 = 69184$.

**Line by line.**

- `select(range(10_000))` takes the first 10,000 rows only, to keep the demo fast.
- `shard(num_shards=10, index=0)` keeps every row of piece 0 of 10. Sharding lets several workers each take their own piece.
- `astype(np.int32)` halves the memory per id compared with 64-bit.
- The lab also loads its input from a parquet file with `datasets.load_dataset("parquet", ...)`. Here the same cleaned rows come straight from the source to avoid a dependency on the previous notebook.

### Incremental code, stage 5: save, reload and look at the boundaries

- The last stage writes the parquet file the next notebook reads, and checks how often a block spans two documents.

```python
import os

import datasets
import numpy as np
from transformers import AutoTokenizer

raw = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
raw = raw.select_columns(["text"]).select(range(10_000))
raw = raw.filter(lambda x: len(x["text"].strip()) >= 50, load_from_cache_file=False)
shard = raw.shard(num_shards=10, index=0)
tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M")

streams = [[0] + tokenizer.convert_tokens_to_ids(tokenizer.tokenize(t)) + [0] for t in shard["text"]]
stream = np.concatenate(streams)
block = 32
packed = stream[: len(stream) - len(stream) % block].reshape(-1, block).astype(np.int32)

data_dir = "./data"
os.makedirs(data_dir, exist_ok=True)
path = os.path.join(data_dir, "packaged_pretrain_dataset.parquet")
datasets.Dataset.from_dict({"input_ids": packed.tolist()}).to_parquet(path)
verify = datasets.load_dataset("parquet", data_files=path, split="train")
print("saved rows:", verify.num_rows, " length:", len(verify[0]["input_ids"]), " file KB:", round(os.path.getsize(path) / 1024, 1))

markers = (packed == 0).sum(axis=1)
print("sequences with no marker      :", int((markers == 0).sum()))
print("sequences with 2 or more marks:", int((markers >= 2).sum()))
print("share crossing a boundary     : %.1f%%" % (100 * (markers >= 1).mean()))
```

**Reading the output.**

```text
saved rows: 2162  length: 32  file KB: 279.8
sequences with no marker      : 1723
sequences with 2 or more marks: 416
share crossing a boundary     : 20.3%
```

- The reloaded file has 2,162 rows of 32 ids, as the lab's verify cell reports.
- 1,723 blocks sit inside one document. 439 blocks (20.3%) contain at least one marker, so they cross a boundary.
- An EOS followed by a BOS makes a pair, which is why 416 blocks show two or more markers.
- This block writes `./data/packaged_pretrain_dataset.parquet`. The training blocks later in this chapter read that file, so run this block first.

**Line by line.**

- `datasets.Dataset.from_dict({"input_ids": ...})` builds a one-column table from a list of lists.
- `to_parquet(path)` writes it. Reloading with `load_dataset("parquet", ...)` is the verify step.
- `(packed == 0).sum(axis=1)` counts marker ids per block. It assumes id 0 appears only as a marker, which holds for this text.

:::note Added for this site
- A packed block that spans two documents lets attention read across the boundary. The lab does not mask it.
- The markers tell the model where a document ends, but the model can still attend to the previous document. Many pre-training recipes accept this. Some add a mask to stop it.
:::

### How much padding would the other layout waste

- Packing wins most when the block is much larger than the typical document.
- This block prints both layouts on the real 442-document shard for four block sizes.

```python
import datasets
import numpy as np
from transformers import AutoTokenizer

raw = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
raw = raw.select_columns(["text"]).select(range(10_000))
raw = raw.filter(lambda x: len(x["text"].strip()) >= 50, load_from_cache_file=False)
shard = raw.shard(num_shards=10, index=0)

tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M")
lengths = np.array([len(tokenizer.tokenize(t)) + 2 for t in shard["text"]])
print("documents:", len(lengths), " tokens:", lengths.sum())
print("shortest, median, longest:", lengths.min(), int(np.median(lengths)), lengths.max())

print(f"{'block':>6} {'rows':>6} {'slots':>8} {'padding':>8} {'cut off':>8} {'packed rows':>12} {'dropped':>8}")
for block in [32, 128, 512, 2048]:
    pad = int(np.maximum(block - lengths, 0).sum())
    cut = int(np.maximum(lengths - block, 0).sum())
    rows = len(lengths)
    packed_rows = int(lengths.sum()) // block
    dropped = int(lengths.sum()) % block
    print(f"{block:>6} {rows:>6} {rows * block:>8} {pad:>8} {cut:>8} {packed_rows:>12} {dropped:>8}")
```

**Reading the output.**

```text
documents: 442  tokens: 69185
shortest, median, longest: 14 145 522
 block   rows    slots  padding  cut off  packed rows  dropped
    32    442    14144      476    55517         2162        1
   128    442    56576    10901    23510          540       65
   512    442   226304   157129       10          135       65
  2048    442   905216   836031        0           33     1601
```

- The median document is 145 tokens. A block of 32 is much shorter, so one document per row throws away 55,517 of 69,185 tokens (80.2%).
- At block 512 almost nothing is cut (10 tokens), but 157,129 of 226,304 slots are padding (69.4%).
- At block 2048 padding is 836,031 of 905,216 slots (92.4%). Packing needs 33 rows and wastes 1,601 tail tokens.
- The notebook says the naive layout wastes compute on padding. That holds when the block is larger than the documents. With a block of 32 the cost is cut-off text, not padding.

**Line by line.**

- `+ 2` adds the BOS and EOS to each document length.
- `np.maximum(block - lengths, 0)` is the padding of each row, and `np.maximum(lengths - block, 0)` the cut-off tokens.
- `lengths.sum() // block` and `% block` are the packed row count and the dropped tail.

:::warning Failure case
- Block 2048 packs a 69,185-token shard into only 33 rows.
- A corpus this small cannot fill many long blocks. The dropped tail is 1,601 tokens, 2.3% of the data.
- Packing helps most on large corpora, where the dropped tail is a tiny share.
:::

### Try the packing in the lab

- The lab below holds the 442 real document lengths. The top panel is the packing panel.
- Choose a block size to see both layouts side by side.

<BitsPackingLossLab />

**What each control does.**

- Block size: the number of tokens per row. The default is 32, the lab's value.
- Steps, warm-up, peak step size and batch tokens: set the toy training run in the bottom panel (explained in the loop section below).
- Play, Step and Reset: run the toy training step by step.
- Show data: lists the packing numbers for all block sizes and every training step.

**Try it yourself.**

1. Leave the block at 32. Read: one per row has 442 rows, 14,144 slots, padding 476 (3.4%) and cut off 55,517 (80.2% of the tokens). Packed has 2,162 rows and a dropped tail of 1. Packing keeps every token.
2. Set the block to 512. Padding is 157,129 slots, 69.4% of the 226,304. Cut off falls to 10. Packed has 135 rows and drops 65 tokens. The layout choice now costs compute, not text.
3. Set the block to 2048. Padding is 836,031 of 905,216 slots. Packed has 33 rows and drops 1,601 tokens. A larger block makes the dropped tail grow, so it matters that the corpus is large.

## Preparing the model for pre-training

### What the notebook does

- The first notebook of this pair worked with data. This one prepares a transformer model for pre-training.
- It explores three approaches:
  - random weight initialisation;
  - continued pre-training, which uses the weights that an existing model already has;
  - depth pruning, which reduces the model size.
- It compares parameter counts.
- It prints the model type, the hidden layers, the attention heads and the rest of the architecture. These prints are sanity checks added before the actual work starts.
- It also compares inference of the random model and the pre-trained model.
- It saves a model that the last notebook uses.

:::note Correction
- The recording calls depth pruning "the third notebook". It is the third approach inside the fourth notebook.
- The recording says "Llama 7B has 32 hidden layers, but the demo uses 12" and "hidden size 960 against 4096". Both are right for the config the notebook builds first.
:::

### Steps to run it

1. Upload `notebook_4_model_design.ipynb` into the folder that holds `labkit.py`, and open it with the "Python (LLM venv)" kernel.
   - You should see: the kernel name at the top right.
2. Run the cell that prints versions. It imports torch, transformers, accelerate, peft, trl and others.
   - You should see: a line for each package. The lab's saved output shows transformers 4.46.3 and PyTorch 2.7.1 with CUDA 12.8.
   - If an import fails: the venv kernel is not selected, or `setup_env.sh` has not finished.
3. Run the cells that import `labkit` and call `labkit.setup()`.
   - You should see: `env=kubeflow device=cuda dtype=bfloat16 ...`.
4. Run the config cells, the three strategies and the save cell in order.
   - You should see: parameter counts of 208,920,000 for the random model and 361,821,120 for the pre-trained one.
5. Run the cells that clear memory (`del model, outputs` and `gc.collect()`) after each strategy.
   - You should see: `Memory cleared.` Skipping them can fill the GPU on a shared machine.
6. Run the save cell and note the folder it prints.
   - You should see: `config.json`, `model.safetensors`, `tokenizer.json` and the other files.
   - If notebook 5 later cannot find the folder: see the path table in the next section.

```mermaid
flowchart TD
    A["1 Upload and open<br/>the notebook"] --> B["2 Print library versions"]
    B --> C["3 labkit.setup"]
    C --> D["4 Build config, run<br/>the three strategies"]
    D --> E["5 Clear memory after each"]
    E --> F["6 Save the model folder"]
```

### Config versus weights

- The config is the blueprint: number of layers, widths and heads.
- The weights are the learned numbers that fill the blueprint.
- You define the config first. The weights come later, either random or from a trained checkpoint.
- `LlamaConfig` describes the same architecture family as Llama, Mistral, Qwen and SmolLM2.

### Incremental code, stage 1: the default config and the demo changes

- The smallest version prints the default config values and then the changed ones.

```python
from transformers import LlamaConfig

config = LlamaConfig()
print(config.num_hidden_layers, config.hidden_size, config.intermediate_size, config.num_attention_heads, config.vocab_size, config.head_dim)

config.num_hidden_layers = 12
config.hidden_size = 960
config.intermediate_size = 2560
config.num_attention_heads = 15
config.num_key_value_heads = 5
config.use_cache = False
print(config.num_hidden_layers, config.hidden_size, config.intermediate_size, config.num_attention_heads, config.num_key_value_heads, config.vocab_size, config.head_dim)
```

**Reading the output.**

```text
32 4096 11008 32 32000 128
12 960 2560 15 5 32000 128
```

- The first line is the Llama-7B scale: 32 layers, width 4096, feed-forward width 11,008, 32 heads, vocabulary 32,000.
- The second line is the demo: 12 layers, width 960, feed-forward 2,560, 15 heads, 5 key-value heads.
- The last number on both lines is `head_dim`, 128. It did not change when the width changed. Keep that in mind for stage 2.

**Line by line.**

- `num_key_value_heads = 5` means the 15 query heads share 5 key-value heads. This is grouped-query attention, which shrinks the key-value memory. See [Attention and multi-head review](/docs/bits/llm-for-gen-ai/session-4/attention-and-multi-head-review).
- `use_cache = False` is required when gradient checkpointing is used in training.

### Incremental code, stage 2: count the parameters by hand

- The notebook prints a parameter count after every architectural change. This stage computes it by hand first, then builds the model and checks.

```python
import torch
from transformers import LlamaConfig, LlamaForCausalLM

config = LlamaConfig()
config.num_hidden_layers = 12
config.hidden_size = 960
config.intermediate_size = 2560
config.num_attention_heads = 15
config.num_key_value_heads = 5

def by_hand(c, head_dim):
    q = c.hidden_size * c.num_attention_heads * head_dim
    kv = 2 * c.hidden_size * c.num_key_value_heads * head_dim
    o = c.num_attention_heads * head_dim * c.hidden_size
    mlp = 3 * c.hidden_size * c.intermediate_size
    norms = 2 * c.hidden_size
    per_layer = q + kv + o + mlp + norms
    embed = c.vocab_size * c.hidden_size
    head = 0 if c.tie_word_embeddings else embed
    return per_layer, c.num_hidden_layers * per_layer + embed + head + c.hidden_size

for hd in (128, 64):
    per_layer, total = by_hand(config, hd)
    print(f"head_dim {hd}: per layer {per_layer:,}  total {total:,}")

torch.manual_seed(42)
model = LlamaForCausalLM(config)
n = sum(p.numel() for p in model.parameters())
print("built model parameters:", f"{n:,}", "~%dM" % round(n / 1e6))
print("q_proj weight shape:", tuple(model.model.layers[0].self_attn.q_proj.weight.shape))
print("head_dim stored in config:", config.head_dim)
```

**Reading the output.**

```text
head_dim 128: per layer 12,289,920  total 208,920,000
head_dim 64: per layer 9,832,320  total 179,428,800
built model parameters: 208,920,000 ~209M
q_proj weight shape: (1920, 960)
head_dim stored in config: 128
```

- The built model has 208,920,000 parameters, the same count as the lab's saved output (about 209M).
- Only the `head_dim = 128` arithmetic gives that number. With 64, the total would be 179,428,800.
- The query projection has shape `(1920, 960)`: 15 heads times 128, not 15 times 64 = 960.

:::note Correction
- In this transformers version, `head_dim` is computed once when `LlamaConfig()` is created, as the width divided by the head count. Setting `hidden_size` and `num_attention_heads` afterwards does not recompute it.
- So the demo model keeps 128 per head and is not the SmolLM2-360M shape, which has `head_dim` 64.
- To get the SmolLM2 shape, pass all values to the constructor, or set `config.head_dim = 64` as well.
:::

**Line by line.**

- `q`, `kv`, `o`: the query projection is width by heads times head size. Keys and values use the key-value heads. The output projection maps back to the width.
- `mlp = 3 * ...`: the gated feed-forward has three matrices (gate, up, down).
- `norms = 2 * hidden_size`: two RMSNorm weight vectors per layer.
- `head = 0 if tie_word_embeddings`: the output head reuses the embedding table when tied. The default config is untied, so the head counts again.
- `sum(p.numel() for p in model.parameters())` is the same helper as the lab's `print_nparams`.

### Strategy 1: random initialisation

- All weights come from a truncated normal distribution with mean 0 and standard deviation 0.02.
- Use this when you train a brand-new model from scratch with massive data and compute.
- Inference on a randomly initialised model produces gibberish. This shows why pre-training on large corpora is needed.

### Incremental code, stage 3: random weights and gibberish

- This stage builds the random model, looks at its first weights and generates text from it.

```python
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

config = LlamaConfig()
config.num_hidden_layers = 12
config.hidden_size = 960
config.intermediate_size = 2560
config.num_attention_heads = 15
config.num_key_value_heads = 5
config.use_cache = False

torch.manual_seed(42)
model = LlamaForCausalLM(config)
tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M")

weights = model.model.layers[0].self_attn.q_proj.weight.data.view(-1)
print("first 5 q_proj weights:", [round(float(v), 4) for v in weights[:5]])
print("std of all q_proj weights: %.4f" % float(weights.std()))

prompt = "Large language models are trained on"
inputs = tokenizer(prompt, return_tensors="pt")
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=24, do_sample=False, use_cache=True, pad_token_id=0)
print(tokenizer.decode(out[0], skip_special_tokens=True))

big = torch.tensor([[40000]])
try:
    model(input_ids=big)
except IndexError as e:
    print("token id 40000 with vocab_size 32000 ->", type(e).__name__, str(e)[:40])
```

**Reading the output.**

```text
first 5 q_proj weights: [0.0181, -0.047, 0.0078, 0.0285, 0.0124]
std of all q_proj weights: 0.0200
Large language models are trained on airplane airplane airplaneSyn airplaneurableSynSynurableurableurableLAN singersLANLANLANLANLANLAN issueLAN issue singers issue
token id 40000 with vocab_size 32000 -> IndexError index out of range in self
```

- The weights are small numbers around 0.02, as expected (standard deviation 0.0200).
- The text is gibberish, as expected. Greedy decoding repeats the same few tokens.
- The lab's own saved output shows the same kind of text: repeated tokens such as "persists" and "coughing".
- The last line is a trap. The default config has a vocabulary of 32,000, but the SmolLM2 tokeniser uses ids up to 49,151. An id above 31,999 raises an index error in the embedding.

:::warning Failure case
- A config with `vocab_size` 32,000 cannot train on blocks made with the 49,152-entry tokeniser.
- The lab avoids this because the model that notebook 5 trains is the SmolLM2 one (vocabulary 49,152).
- Always set `vocab_size` to the tokeniser's size when you build a config yourself.
:::

**Line by line.**

- `torch.manual_seed(42)` makes the random weights repeatable.
- `.view(-1)` flattens the weight matrix so the first few numbers can be printed.
- `do_sample=False` is greedy decoding: always take the most likely token.
- `pad_token_id=0` avoids a warning, because the tokeniser has no separate pad token.

### Strategy 2: continued pre-training

- This approach loads an already pre-trained model and continues training on new domain data.
- It is the most compute-efficient start, because the weights already hold what the model learned.
- Real examples: Code Llama is Llama 2 continued on code. BioMedLM is GPT-2 continued on PubMed.
- The reference model is `HuggingFaceTB/SmolLM2-360M`: 360 million parameters, a Llama architecture, fully open source.
- It was pre-trained on web text (FineWeb-Edu) and code (The Stack), as the notebook states.
- The lab's saved output shows 361,821,120 parameters, 32 layers, and coherent text. The text is about "large corpora of text" and repeats itself after a few sentences, which is what greedy decoding does.
- See [Domain adaptation and continued pre-training](/docs/bits/llm-for-gen-ai/session-2/domain-adaptation) for the idea.

### Incremental code, stage 4: the SmolLM2 shape and its parameter count

- The weights were not downloaded here. This stage builds the real architecture from its config (random weights) and checks the count.

```python
import torch
from transformers import AutoConfig, LlamaForCausalLM

config = AutoConfig.from_pretrained("HuggingFaceTB/SmolLM2-360M")
print("layers", config.num_hidden_layers, "hidden", config.hidden_size, "heads", config.num_attention_heads,
      "kv heads", config.num_key_value_heads, "head_dim", config.head_dim, "ffn", config.intermediate_size,
      "vocab", config.vocab_size, "tied", config.tie_word_embeddings)

per_layer = (960 * 960 + 2 * 960 * 320 + 960 * 960 + 3 * 960 * 2560 + 2 * 960)
embed = config.vocab_size * config.hidden_size
by_hand = 32 * per_layer + embed + 960
print("per layer:", f"{per_layer:,}", " embedding:", f"{embed:,}", " total by hand:", f"{by_hand:,}")

torch.set_default_dtype(torch.bfloat16)
model = LlamaForCausalLM(config)
torch.set_default_dtype(torch.float32)
n = sum(p.numel() for p in model.parameters())
print("built:", f"{n:,}", "bytes in bf16:", f"{2 * n:,}", " MiB: %.2f" % (2 * n / 2**20))
```

**Reading the output.**

```text
layers 32 hidden 960 heads 15 kv heads 5 head_dim 64 ffn 2560 vocab 49152 tied True
per layer: 9,832,320  embedding: 47,185,920  total by hand: 361,821,120
built: 361,821,120 bytes in bf16: 723,642,240  MiB: 690.12
```

- The real shape is 32 layers, width 960, 15 heads, 5 key-value heads, `head_dim` 64, vocabulary 49,152, tied embeddings.
- Hand count: $32 \times 9{,}832{,}320 + 47{,}185{,}920 + 960 = 361{,}821{,}120$. It equals the lab's printed count.
- In bfloat16 each parameter takes 2 bytes. The weights file is about 690 MiB, which matches the 690.15 MB in the lab's file listing and the 690.2 MB in the recording.

**Line by line.**

- `AutoConfig.from_pretrained` downloads only the 689-byte `config.json`, not the weights.
- `torch.set_default_dtype(torch.bfloat16)` makes new tensors bfloat16. The lab does the same around its model build, then restores the old default in a `finally` block.
- The hand formula has `2 * 960 * 320` for keys and values: 5 heads times 64 is 320.

### Strategy 3: downscaling by depth pruning

- Depth pruning makes a smaller model by removing the middle layers of a pre-trained model.
- The two innermost middle layers are removed.
- The reasons given for the middle:
  - bottom layers learn low-level syntax and token patterns;
  - top layers learn high-level reasoning and task behaviour;
  - middle layers are the most redundant, so they are the safest to remove.
- Before downscaling: 362 million parameters and 32 layers. After: 342 million parameters, with two middle layers removed.
- The code keeps the bottom layers and the top layers, and drops what lies between them.

:::note Correction
- The notebook's markdown says "30 layers to 26 layers" and names the saved folder `SmolLM2-26L-pruned-init`.
- The code, and the lab's printed output, remove 2 layers from 32 and leave 30. The folder name carries a layer count that the code does not produce.
:::

### Incremental code, stage 5: the pruning cell on the real architecture

- This stage runs the lab's pruning code on the SmolLM2 architecture with random weights, and saves the result.

```python
import os
import tempfile

import torch
from transformers import AutoConfig, LlamaForCausalLM

def print_nparams(model):
    n = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {n:,} (~{n/1e6:.0f}M)")

config = AutoConfig.from_pretrained("HuggingFaceTB/SmolLM2-360M")
torch.manual_seed(0)
torch.set_default_dtype(torch.bfloat16)
model = LlamaForCausalLM(config)
torch.set_default_dtype(torch.float32)

print("Before downscaling:")
print_nparams(model)
print("Number of layers:", len(model.model.layers))

total_layers = len(model.model.layers)
keep_bottom = total_layers // 2 - 1
keep_top = total_layers // 2 - 1
layers = model.model.layers
model.model.layers = layers[:keep_bottom] + layers[-keep_top:]
model.config = AutoConfig.from_pretrained("HuggingFaceTB/SmolLM2-360M", num_hidden_layers=len(model.model.layers))

print("After downscaling:")
print_nparams(model)
print(f"Layers remaining: {len(model.model.layers)} (removed {total_layers - len(model.model.layers)} middle layers)")
print("kept indices:", list(range(keep_bottom)) + list(range(total_layers - keep_top, total_layers)))
print("layer_idx stored inside the kept layers:", [l.self_attn.layer_idx for l in model.model.layers][12:18])

path = tempfile.mkdtemp()
model.save_pretrained(path)
size = os.path.getsize(os.path.join(path, "model.safetensors"))
print("saved model.safetensors KB: %.1f" % (size / 1024))
print("2 bytes x parameters in KB: %.1f" % (2 * sum(p.numel() for p in model.parameters()) / 1024))
print("saved config layers:", AutoConfig.from_pretrained(path).num_hidden_layers)
```

**Reading the output.**

```text
Before downscaling:
Total parameters: 361,821,120 (~362M)
Number of layers: 32
After downscaling:
Total parameters: 342,156,480 (~342M)
Layers remaining: 30 (removed 2 middle layers)
kept indices: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
layer_idx stored inside the kept layers: [12, 13, 14, 17, 18, 19]
saved model.safetensors KB: 668304.3
2 bytes x parameters in KB: 668274.4
saved config layers: 30
```

- 361,821,120 before and 342,156,480 after: both equal the lab's printed numbers.
- The difference is $2 \times 9{,}832{,}320 = 19{,}664{,}640$, two layers. Layers 15 and 16 are the ones removed.
- The saved file is about 668,304 KB, which is 2 bytes per parameter plus a small header.
- `layer_idx` inside the kept layers still shows the old positions (17, 18, 19 after 14). The layers are not renumbered.

:::warning Check the saved file size
- The lab's saved listing for notebook 4 shows `model.safetensors` of 706,713.8 KB. That is $361{,}821{,}120 \times 2 / 1024$, the size of the unpruned model.
- A correctly pruned save is near 668,304 KB, as measured above.
- Notebook 5's saved output also loads 32 layers and 361,821,120 parameters, and runs on a different GPU (L40S, torch 2.5.1) than notebook 4's (RTX PRO 6000, torch 2.7.1).
- So the saved cells come from different runs. After saving, check the size and layer count of your own folder.
:::

**Line by line.**

- `total_layers // 2 - 1` is 15: keep 15 layers at the bottom and 15 at the top.
- `layers[:15] + layers[-15:]` joins two slices of the layer list. Layers 15 and 16 fall in between and are dropped.
- Setting `model.config` to a config with 30 layers makes `save_pretrained` write the right number in `config.json`.
- `AutoConfig.from_pretrained(path).num_hidden_layers` reads the saved config back as a check.

### Incremental code, stage 6: does the pruned stack still generate

- The lab calls the pruned model with `use_cache=False`. This stage checks, on a tiny stack, whether the cache setting matters in this version.

```python
import torch
from transformers import AutoConfig, AutoTokenizer, LlamaForCausalLM

config = AutoConfig.from_pretrained("HuggingFaceTB/SmolLM2-360M", num_hidden_layers=6, hidden_size=96,
                                    intermediate_size=256, num_attention_heads=3, num_key_value_heads=1, head_dim=32)
torch.manual_seed(0)
model = LlamaForCausalLM(config).eval()
layers = model.model.layers
model.model.layers = layers[:2] + layers[-2:]
model.config.num_hidden_layers = len(model.model.layers)
print("layers now:", len(model.model.layers), " layer_idx inside:", [l.self_attn.layer_idx for l in model.model.layers])

tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M")
inputs = tok("Large language models are trained on", return_tensors="pt")
for flag in (False, True):
    try:
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=8, do_sample=False, use_cache=flag, pad_token_id=0)
        print("use_cache", flag, "->", out[0].tolist()[-8:])
    except Exception as e:
        print("use_cache", flag, "->", type(e).__name__, str(e)[:70])
```

**Reading the output.**

```text
layers now: 4  layer_idx inside: [0, 1, 4, 5]
use_cache False -> [44882, 44882, 44882, 44882, 44882, 44882, 44882, 44882]
use_cache True -> [44882, 44882, 44882, 44882, 44882, 44882, 44882, 44882]
```

- Both settings produced the same ids here, so on this version, with this tiny random stack, the cache did not break.
- This does not show that it is safe on every version or with trained weights. It only shows that no error appeared here.
- Keep `use_cache=False` when you follow the lab, because training with gradient checkpointing needs it anyway.

**Line by line.**

- The `try` and `except` print the error type if generation fails, so a failure would have been visible.
- `head_dim=32` is passed to the constructor so that the tiny config is consistent (96 divided by 3 heads).

### Saving the model, and clearing memory

- The save cell writes the model files and the tokeniser files into a folder inside the data volume.
- The saved files are `config.json`, `generation_config.json`, `merges.txt`, `model.safetensors`, `special_tokens_map.json`, `tokenizer.json`, `tokenizer_config.json` and `vocab.json`.
- The lab's saved listing gives `model.safetensors` as the large file and the tokeniser files as a few hundred KB to 3.4 MB.
- After each strategy the notebook deletes the model and calls garbage collection, which frees GPU memory for the next strategy. These cells are not extra: skipping them can run out of memory.
- The last cells of the notebook only check the GPU, the memory limit of the container and the existence of the persistent folder. They are sanity checks, not part of the training.
- The lab's saved container limit is 8,589,934,592 bytes, 8 GiB, which equals the 8 GiB maximum memory chosen at server creation.

:::note Added for this site
- Where the files go, per the notebooks themselves:

| Notebook | Writes | Reads |
| --- | --- | --- |
| 3 | `./data/packaged_pretrain_dataset.parquet` | `./data/preprocessed_dataset.parquet` |
| 4 | `<WORK_DIR>/data/SmolLM2-26L-pruned-init` (WORK_DIR is `/home/jovyan/data/lab-work`) | nothing local |
| 5 | training output and `SmolLM2-26L-pretrained` | the folder from notebook 4 and the parquet from notebook 3 |

- `./data` means "the data folder beside the running notebook". `WORK_DIR` is on the persistent volume.
- The two paths differ, so notebook 5 must be told where each file really is. The next section shows how.
:::

## The pre-training loop

### What the notebook does

- The earlier notebooks showed how to prepare the data, how to save it as a parquet file, and how to deal with models: how to load and save a model file.
- This notebook loads the trained model. All the notebooks are connected, so each continues the last.
- It is continued pre-training of the small LM that was prepared, using the packed dataset from notebook 3 and the model checkpoint from notebook 4.
- The model folder and the data can be opened in the file browser. Inside the model folder are `config.json`, the weights and the other files.
- The recording shows a file of 1.3 GB in the training folder and a model tensor file of 690.2 MB.
- This is the pre-training loop. It takes the prepared small model and trains it further on the packed dataset.
- The packed file is a parquet file, so it cannot be read as text in the browser.
- The notebook configures the Hugging Face `Trainer` for next-token prediction.
- It loads the model first (the one saved in the previous notebook) and then the packed dataset.
- It sets the training arguments. These are batch size, learning rate and the optimiser.
- The model learns through causal language modelling: it predicts the next token from the previous tokens.
- It uses the cross-entropy loss to measure how far the prediction is from the real next token.
- It records the loss with a logging callback and plots the loss curve.
- It runs the training loop for 30 steps over 2,162 sequences, prints the losses and the epoch value, lists the step and loss values, and plots them.
- It saves the model again.

### Steps to run it

1. Upload `notebook_5_pretraining_loop.ipynb` beside `labkit.py` and open it with the "Python (LLM venv)" kernel.
   - You should see: the kernel name at the top right.
2. Run the setup cell. It calls `labkit.setup()` and `labkit.ensure({...})` for transformers and datasets.
   - You should see: `env=kubeflow ...` and `deps: all present`.
3. Find where your two input files really are. In a terminal, run `find /home/jovyan/data -name "SmolLM2-26L-pruned-init" -o -name "packaged_pretrain_dataset.parquet"`.
   - You should see: one folder path and one file path.
   - If nothing appears: run notebook 3 and notebook 4 first.
4. In the notebook, set `model_path` and `packed_path` to the two paths from step 3. Use one variable for each and delete the cells that test other hard-coded paths.
   - You should see: `Directory exists: True` and `File exists: True`.
   - If a cell prints `NOT FOUND` for a path that is not yours: ignore it or delete that cell. It checks the author's own volume.
5. Run the cell that loads the model with `device_map="cuda"`.
   - You should see: the model type, the layer count, the hidden size, the parameter count and `cuda:0`.
6. Run the dataset class cell, the arguments cell and the cell that builds `train_dataset`.
   - You should see: `Total packed sequences : 2,162` and a sample shape of `torch.Size([32])`.
7. Run the callback cell, then `trainer.train()`.
   - You should see: a log line every 3 steps, each with `loss`, `grad_norm`, `learning_rate` and `epoch`, and 10 lines in all.
8. Run the plot cell, then the save cell.
   - You should see: a saved PNG of the curve and a trained-model folder.

:::note Correction
- The recording says the path error in the notebook can be ignored and that the cell can be deleted. The cells in question test paths on the author's own volume (for example `data1`), so they do not apply to another volume.
- Delete or edit them and point the later cells at the paths that exist for you.
:::

```mermaid
flowchart TD
    A["1 Upload and open<br/>the notebook"] --> B["2 labkit setup"]
    B --> C["3 find the two inputs"]
    C --> D["4 Set model_path and packed_path"]
    D --> E["5 Load the model"]
    E --> F["6 Dataset and arguments"]
    F --> G["7 trainer.train<br/>30 steps"]
    G --> H["8 Plot and save"]
```

### Next-token loss by hand

- A language model gives a probability to every word in its vocabulary. The loss is minus the natural log of the probability it gave to the real next word.

1. Take a vocabulary of four words: the, cat, sat, mat. The model's scores (logits) are 2, 1, 0 and -1.
2. Softmax turns scores into probabilities: 0.6439, 0.2369, 0.0871, 0.0321. They add up to 1.
3. If the real next word is "sat", the loss is $-\ln 0.0871 = 2.4402$.
4. If it is "the", the loss is $-\ln 0.6439 = 0.4402$.

- In words: the loss is small when the model was confident and right, and large when it gave the real word little probability.

```python
import math

import torch
import torch.nn.functional as F

vocab = 4
tokens = ["the", "cat", "sat", "mat"]
logits = torch.tensor([2.0, 1.0, 0.0, -1.0])
probs = F.softmax(logits, dim=0)
print("probabilities:", [round(float(p), 4) for p in probs])
for i, t in enumerate(tokens):
    print(f"loss if the next token is {t!r}: {-math.log(float(probs[i])):.4f}")
print("cross_entropy for 'sat':", round(float(F.cross_entropy(logits[None], torch.tensor([2]))), 4))
print("uniform guess over 4 tokens: ln 4 = %.4f" % math.log(4))
print("uniform guess over 49,152 tokens: ln 49152 = %.4f" % math.log(49152))
print("uniform guess over 32,000 tokens: ln 32000 = %.4f" % math.log(32000))
```

**Reading the output.**

```text
probabilities: [0.6439, 0.2369, 0.0871, 0.0321]
loss if the next token is 'the': 0.4402
loss if the next token is 'cat': 1.4402
loss if the next token is 'sat': 2.4402
loss if the next token is 'mat': 3.4402
cross_entropy for 'sat': 2.4402
uniform guess over 4 tokens: ln 4 = 1.3863
uniform guess over 49,152 tokens: ln 49152 = 10.8027
uniform guess over 32,000 tokens: ln 32000 = 10.3735
```

- Each step down in score adds exactly 1.0 to the loss, because the scores differ by 1 and the log undoes the exponential.
- A model that guesses uniformly over 49,152 words has loss $\ln 49152 = 10.8027$. This is the value the notebook quotes as about 10.8 for a random model.
- `F.cross_entropy` equals the hand formula (2.4402).

**Line by line.**

- `F.softmax(logits, dim=0)` turns the four scores into probabilities.
- `F.cross_entropy(logits[None], torch.tensor([2]))` expects a batch, so `logits[None]` adds a batch axis.

### Why input_ids and labels are the same tensor

- The dataset returns the same tensor for `input_ids` and `labels`.
- The label of each token is the next token. The model shifts the labels internally by one place.

```text
Token stream : [BOS]  The  cat  sat  on  the  mat  [EOS]
Input        : [BOS]  The  cat  sat  on  the  mat
Labels       :  The   cat  sat  on  the  mat  [EOS]
```

- With a block of 32 tokens, 31 positions are scored: the last token has no next token inside the block.

### Incremental code, stage 1: the shift, checked against the model's own loss

- This stage reads two packed rows, builds a tiny Llama, and compares the model's loss with a hand-written shifted loss.
- It reads the file written by the saving block in the packing section.

```python
import datasets
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

rows = datasets.load_dataset("parquet", data_files="./data/packaged_pretrain_dataset.parquet", split="train")
input_ids = torch.LongTensor(rows[:2]["input_ids"])
print("batch shape:", tuple(input_ids.shape))

config = LlamaConfig(vocab_size=49152, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
torch.manual_seed(42)
model = LlamaForCausalLM(config)
print("tiny model parameters:", f"{sum(p.numel() for p in model.parameters()):,}")

out = model(input_ids=input_ids, labels=input_ids)
print("loss from the model, labels = input_ids: %.4f" % out.loss.item())

logits = out.logits[:, :-1, :]
targets = input_ids[:, 1:]
manual = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
print("loss by hand, logits[:-1] against ids[1:]: %.4f" % manual.item())

unshifted = F.cross_entropy(out.logits.reshape(-1, out.logits.size(-1)), input_ids.reshape(-1))
print("loss with no shift (wrong): %.4f" % unshifted.item())
print("positions scored per sequence:", targets.shape[1], "of", input_ids.shape[1])
```

**Reading the output.**

```text
batch shape: (2, 32)
tiny model parameters: 3,219,776
loss from the model, labels = input_ids: 10.8267
loss by hand, logits[:-1] against ids[1:]: 10.8267
loss with no shift (wrong): 9.9015
positions scored per sequence: 31 of 32
```

- The model's loss and the hand-shifted loss are identical, 10.8267. So passing the same tensor as labels is correct.
- The untrained tiny model is near $\ln 49152 = 10.80$, as the theory says.
- Scoring each position against its own token (no shift) gives 9.9015. That number is lower, but it answers a different question, so it is the wrong objective.

**Line by line.**

- `logits[:, :-1, :]` drops the last position, which has no next token.
- `input_ids[:, 1:]` drops the first token, so position $i$ is scored against token $i+1$.
- `tie_word_embeddings=True` shares the embedding table with the output head, as SmolLM2 does.

### The dataset class

- The notebook wraps the parquet file in a PyTorch `Dataset`.
- Each item is a pair of tensors: `input_ids` and `labels`.
- If an item is longer than `max_seq_length` it is cut. If shorter, it is padded with id 0. Packed rows are all exactly 32, so neither happens.
- A check cell prints the lengths of the first 20 rows. The lab's saved output shows a minimum and maximum of 32.

### Training arguments

| Argument | Lab value | What it does |
| --- | --- | --- |
| `max_steps` | 30 | Number of updates. Real runs use millions of steps |
| `per_device_train_batch_size` | 2 | Rows per step |
| `learning_rate` | 5e-5 | The peak step size |
| `warmup_steps` | 10 | The rate climbs from 0 to the peak over 10 steps |
| `lr_scheduler_type` | linear | After warm-up the rate falls in a straight line to 0 |
| `weight_decay` | 0.01 | A small pull of weights towards zero, to keep them small |
| `gradient_checkpointing` | True | Recompute activations in the backward pass to save memory |
| `bf16` | True on GPU | Use bfloat16. Set False on CPU |
| `logging_steps` | 3 | Log every 3 steps |

### Learning rate by hand

- The rate for step $s$ with warm-up $w = 10$, peak $p = 5 \times 10^{-5}$ and $T = 30$ total steps is:

$$
\text{lr}(s) = \begin{cases} p \cdot s / w & s < w \\ p \cdot (T - s)/(T - w) & s \ge w \end{cases}
$$

- In words: climb in a straight line to the peak, then fall in a straight line to zero at the last step.

1. Step 3: $5 \times 10^{-5} \times 3/10 = 1.5 \times 10^{-5}$.
2. Step 9: $5 \times 10^{-5} \times 9/10 = 4.5 \times 10^{-5}$.
3. Step 12: $5 \times 10^{-5} \times 18/20 = 4.5 \times 10^{-5}$.
4. Step 15: $5 \times 10^{-5} \times 15/20 = 3.75 \times 10^{-5}$.
5. Step 30: $0$.

- These match the lab's logged rates: 1.5e-05, 3e-05, 4.5e-05, 4.5e-05, 3.75e-05 and so on down to 0.

```python
import torch
from transformers import get_scheduler

peak, warmup, max_steps = 5e-5, 10, 30

def lr_at(step):
    if step < warmup:
        return peak * step / warmup
    return peak * (max_steps - step) / (max_steps - warmup)

print("by hand:", [f"{lr_at(s):.2e}" for s in range(0, 31, 3)])

param = torch.nn.Parameter(torch.zeros(1))
optimizer = torch.optim.AdamW([param], lr=peak)
scheduler = get_scheduler("linear", optimizer, num_warmup_steps=warmup, num_training_steps=max_steps)
seen = {}
for step in range(1, max_steps + 1):
    optimizer.step()
    scheduler.step()
    seen[step] = optimizer.param_groups[0]["lr"]
print("scheduler at logged steps:", {s: f"{seen[s]:.2e}" for s in range(3, 31, 3)})

lab = [1.5e-5, 3e-5, 4.5e-5, 4.5e-5, 3.75e-5, 3e-5, 2.25e-5, 1.5e-5, 7.5e-6, 0.0]
mine = [seen[s] for s in range(3, 31, 3)]
print("matches the lab log:", all(abs(a - b) < 1e-12 for a, b in zip(lab, mine)))
print("mean lr over the run: %.3e" % (sum(lr_at(s) for s in range(30)) / 30))
```

**Reading the output.**

```text
by hand: ['0.00e+00', '1.50e-05', '3.00e-05', '4.50e-05', '4.50e-05', '3.75e-05', '3.00e-05', '2.25e-05', '1.50e-05', '7.50e-06', '0.00e+00']
scheduler at logged steps: {3: '1.50e-05', 6: '3.00e-05', 9: '4.50e-05', 12: '4.50e-05', 15: '3.75e-05', 18: '3.00e-05', 21: '2.25e-05', 24: '1.50e-05', 27: '7.50e-06', 30: '0.00e+00'}
matches the lab log: True
mean lr over the run: 2.500e-05
```

- The by-hand formula and Hugging Face's linear scheduler agree, and both reproduce the ten learning rates in the lab's saved log.
- The run's mean rate is 2.5e-05, half the peak. A short warm-up and decay costs half of the peak step size on average.

**Line by line.**

- `get_scheduler("linear", ...)` is what the Trainer builds when `lr_scheduler_type="linear"`.
- `optimizer.step()` comes before `scheduler.step()`. The order is the usual one in a training loop.
- The logged step $s$ shows the rate after $s$ scheduler steps.

### Incremental code, stage 2: the lab's training cell, almost line for line

- This stage is the lab's dataset class, arguments, callback and Trainer on a tiny model, so that it runs on a CPU.
- It reads the packed file written earlier. The model is a 2-layer Llama with 3,219,776 parameters instead of the 362M one.

```python
import os
from dataclasses import dataclass, field

import datasets
import torch
import torch.nn.functional as F
import transformers
from torch.utils.data import Dataset
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainerCallback

class CustomDataset(Dataset):
    def __init__(self, args, split="train"):
        self.max_seq_length = args.max_seq_length
        self.dataset = datasets.load_dataset("parquet", data_files=args.dataset_name, split=split)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        input_ids = torch.LongTensor(self.dataset[idx]["input_ids"])
        input_ids = input_ids[: self.max_seq_length]
        pad_length = self.max_seq_length - len(input_ids)
        if pad_length > 0:
            input_ids = F.pad(input_ids, (0, pad_length), value=0)
        return {"input_ids": input_ids, "labels": input_ids.clone()}

@dataclass
class CustomArguments(transformers.TrainingArguments):
    dataset_name: str = field(default="./data/packaged_pretrain_dataset.parquet")
    max_seq_length: int = field(default=32)
    seed: int = field(default=42)
    optim: str = field(default="adamw_torch")
    max_steps: int = field(default=30)
    per_device_train_batch_size: int = field(default=2)
    learning_rate: float = field(default=5e-5)
    weight_decay: float = field(default=0.01)
    warmup_steps: int = field(default=10)
    lr_scheduler_type: str = field(default="linear")
    gradient_checkpointing: bool = field(default=True)
    bf16: bool = field(default=False)
    logging_steps: int = field(default=3)
    report_to: str = field(default="none")
    save_strategy: str = field(default="no")

class LossLoggingCallback(TrainerCallback):
    def __init__(self):
        self.logs = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and "loss" in logs:
            self.logs.append({"step": state.global_step, **logs})

config = LlamaConfig(vocab_size=49152, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True, use_cache=False)
torch.manual_seed(42)
model = LlamaForCausalLM(config)

args = CustomArguments(output_dir="./data/training_output")
train_dataset = CustomDataset(args=args)
callback = LossLoggingCallback()
trainer = Trainer(model=model, args=args, train_dataset=train_dataset, callbacks=[callback])
trainer.train()

print(f"{'step':<6}{'loss':<9}{'learning_rate':<15}{'grad_norm':<10}")
for log in callback.logs:
    print(f"{log['step']:<6}{log['loss']:<9.4f}{log['learning_rate']:<15.3e}{log['grad_norm']:<10.3f}")
```

**Reading the output.**

```text
step  loss     learning_rate  grad_norm 
3     10.4825  1.500e-05      2.235     
6     10.4741  3.000e-05      1.904     
9     10.4485  4.500e-05      2.083     
12    10.4686  4.500e-05      1.792     
15    10.4712  3.750e-05      1.831     
18    10.4817  3.000e-05      2.042     
21    10.4693  2.250e-05      1.772     
24    10.4575  1.500e-05      1.985     
27    10.4576  7.500e-06      2.194     
30    10.4541  0.000e+00      1.948     
```

- The learning rates equal the lab's saved log, because the schedule is the same.
- The loss stays near 10.46, a little under $\ln 49152 = 10.80$. With a random model and 30 steps at 5e-5 the weights hardly move.
- `grad_norm` is the size of the gradient. It stays near 2, so the updates are small but not zero.
- This is a different situation from the lab's run. The lab loaded a model that was already pre-trained, so its loss started near 3.6 to 4.7, not 10.8.

:::note Correction
- The lab's loss callback appended each log dict and then plotted a `step` that the log dict does not contain. The Trainer's log has the keys `loss`, `grad_norm`, `learning_rate` and `epoch`, with no `step`.
- That is why the lab's table prints epoch fractions such as 0.0027752 under "Step", and why its list holds 30 entries: the same callback object was reused over three training runs.
- Store `state.global_step` in the callback, as the block above does, and create a new callback for each run.
:::

**Line by line.**

- `labels = input_ids.clone()` gives the labels their own copy of the ids. The model shifts them internally.
- `class CustomArguments(transformers.TrainingArguments)` with `@dataclass` adds the lab's own fields (`dataset_name`, `max_seq_length`) to the standard arguments.
- `bf16=False` is the CPU-safe value. The lab sets True on a GPU.
- `save_strategy="no"` keeps this run from writing checkpoints.
- `on_log` runs every `logging_steps`. The last log, with the run totals, has no `loss`, so the `"loss" in logs` test filters it out.
- `gradient_checkpointing=True` with `use_cache=False` in the config is the pair the lab uses.

### The lab's own output for 30 steps

- The lab's last run, from its saved notebook, logged the following (the lab's own output):

| Step | Loss | Learning rate |
| --- | --- | --- |
| 3 | 3.6135 | 1.5e-05 |
| 6 | 3.9388 | 3e-05 |
| 9 | 4.1134 | 4.5e-05 |
| 12 | 3.9217 | 4.5e-05 |
| 15 | 3.9593 | 3.75e-05 |
| 18 | 3.7694 | 3e-05 |
| 21 | 4.4314 | 2.25e-05 |
| 24 | 4.5365 | 1.5e-05 |
| 27 | 3.9916 | 7.5e-06 |
| 30 | 4.7327 | 0 |

- The run took 26.02 seconds and reported a mean training loss of 4.1008.
- The loss does not fall. It goes from 3.61 to 4.73 over the 30 steps.
- The run covered $30 \times 2 = 60$ rows, which is $60 / 2162 = 0.0278$ of an epoch, equal to the lab's `epoch` value 0.02775.
- It saw $60 \times 32 = 1{,}920$ tokens out of 69,184.

:::note Correction
- The notebook says a decreasing curve confirms learning. In this run the curve rises, and that is not a sign of failure.
- Each logged loss comes from a batch of only 2 rows (64 tokens), so it is noisy. The next section measures that noise.
- A model that was already pre-trained starts with a low loss, so 30 steps at 5e-5 have little to improve.
:::

### Why 30 steps cannot show a trend

- The loss of a model on a batch of $n$ rows varies from batch to batch.
- This block trains a tiny model for 150 steps, then measures the loss of the same fixed model on 100 random batches for four batch sizes.

```python
import datasets
import torch
from transformers import LlamaConfig, LlamaForCausalLM, get_scheduler

rows = datasets.load_dataset("parquet", data_files="./data/packaged_pretrain_dataset.parquet", split="train")
data = torch.LongTensor(rows["input_ids"])

config = LlamaConfig(vocab_size=49152, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
torch.manual_seed(42)
model = LlamaForCausalLM(config)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
scheduler = get_scheduler("linear", optimizer, num_warmup_steps=30, num_training_steps=150)
gen = torch.Generator().manual_seed(0)
for step in range(150):
    ids = data[torch.randint(0, data.size(0), (32,), generator=gen)]
    model(input_ids=ids, labels=ids).loss.backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()

model.eval()
probe = torch.Generator().manual_seed(1)
print(f"{'batch':>6} {'mean loss':>10} {'std of batch loss':>18}")
for batch in (2, 8, 32, 128):
    vals = []
    with torch.no_grad():
        for _ in range(100):
            ids = data[torch.randint(0, data.size(0), (batch,), generator=probe)]
            vals.append(model(input_ids=ids, labels=ids).loss.item())
    t = torch.tensor(vals)
    print(f"{batch:>6} {t.mean():>10.3f} {t.std():>18.3f}")
```

**Reading the output.**

```text
 batch  mean loss  std of batch loss
     2      5.861              0.697
     8      5.904              0.368
    32      5.864              0.153
   128      5.880              0.078
```

- The mean loss is about 5.88 for every batch size, so the model is the same.
- The spread falls from 0.697 at 2 rows to 0.078 at 128 rows. Each four-fold increase in rows roughly halves it.
- At batch size 2 the spread (0.70) is larger than the whole rise in the lab's log (3.61 to 4.73 is 1.12, about 1.6 spreads). A 30-step log cannot separate a trend from noise.

**Line by line.**

- `torch.Generator().manual_seed(...)` gives the batches their own repeatable random stream.
- `model.eval()` and `torch.no_grad()` switch off training behaviour and gradients while measuring.

### Incremental code, stage 3: a run long enough to see learning

- This stage uses a larger step size (3e-3), a batch of 32 and 300 steps, with the same linear schedule. It prints text before and after.

```python
import datasets
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, get_scheduler

rows = datasets.load_dataset("parquet", data_files="./data/packaged_pretrain_dataset.parquet", split="train")
data = torch.LongTensor(rows["input_ids"])
print("packed data:", tuple(data.shape))

config = LlamaConfig(vocab_size=49152, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
torch.manual_seed(42)
model = LlamaForCausalLM(config)
tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M")
prompt = tokenizer("The game was released in", return_tensors="pt")

def sample():
    with torch.no_grad():
        out = model.generate(**prompt, max_new_tokens=12, do_sample=False, pad_token_id=0)
    return tokenizer.decode(out[0], skip_special_tokens=True)

print("before:", sample())

steps, warmup, peak, batch = 300, 30, 3e-3, 32
optimizer = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=0.01)
scheduler = get_scheduler("linear", optimizer, num_warmup_steps=warmup, num_training_steps=steps)
gen = torch.Generator().manual_seed(0)
losses = []
for step in range(1, steps + 1):
    idx = torch.randint(0, data.size(0), (batch,), generator=gen)
    batch_ids = data[idx]
    loss = model(input_ids=batch_ids, labels=batch_ids).loss
    loss.backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()
    losses.append(loss.item())
    if step in (1, 10, 30, 60, 100, 150, 200, 250, 300):
        print(f"step {step:>3}  lr {optimizer.param_groups[0]['lr']:.2e}  loss {loss.item():.3f}")

print("mean of first 10 losses: %.3f" % (sum(losses[:10]) / 10))
print("mean of last 10 losses : %.3f" % (sum(losses[-10:]) / 10))
print("after :", sample())
```

**Reading the output.**

```text
packed data: (2162, 32)
before: The game was released inceansceansceansceansceansceansceansceansceansceansceansceans
step   1  lr 1.00e-04  loss 10.808
step  10  lr 1.00e-03  loss 10.321
step  30  lr 3.00e-03  loss 7.258
step  60  lr 2.67e-03  loss 6.640
step 100  lr 2.22e-03  loss 5.990
step 150  lr 1.67e-03  loss 5.979
step 200  lr 1.11e-03  loss 5.404
step 250  lr 5.56e-04  loss 4.758
step 300  lr 0.00e+00  loss 5.165
mean of first 10 losses: 10.668
mean of last 10 losses : 4.935
after : The game was released in the 1900 , and 199
```

- The loss starts at 10.808, almost exactly $\ln 49152 = 10.80$, and the model repeats one token.
- It falls to about 4.9 over 300 steps (the means of the first and last 10 steps: 10.668 and 4.935).
- The text afterwards is a plausible start of a sentence ("in the 1900 , and 199"). It is a tiny model trained for seconds on 69,000 tokens, so do not expect more.
- The curve is not monotone: step 300 (5.165) is above step 250 (4.758). That is batch noise, as the previous section measured.
- The rate rises to 3e-3 by step 30 and falls to 0 at step 300, the same warm-up and decay shape as the lab.

**Line by line.**

- `torch.randint(0, data.size(0), (batch,), generator=gen)` picks 32 random rows each step.
- `optimizer.zero_grad()` clears the gradients so that the next step starts fresh.
- The logged `lr` is read after `scheduler.step()`, so step 1 shows $3 \times 10^{-3} / 30 = 10^{-4}$.

```mermaid
flowchart TD
    A["Packed rows<br/>2,162 x 32 ids"] --> B["Pick a batch"]
    B --> C["Model predicts the<br/>next token at 31 positions"]
    C --> D["Cross-entropy loss"]
    D --> E["Backward pass<br/>gradients"]
    E --> F["AdamW update<br/>with the scheduled lr"]
    F --> G{"Step 30?"}
    G -- "no" --> B
    G -- "yes" --> H["Save the model"]
```

- The picture is one training step, repeated 30 times in the lab.

### Training the toy loop in the lab

- The lab's bottom panel trains a small model on a made-up next-token distribution.
- It is not the 362M model. It uses a 40-word vocabulary where word $i$ has probability proportional to $1/(i+1)$.
- The model is a table of 40 scores. Each step it samples a batch of tokens, compares its probabilities with the batch counts and moves the scores.
- The same warm-up and linear decay as the notebook set the step size. The step size is in toy units, unrelated to 5e-5.
- The dotted line is the start loss $\ln 40 = 3.689$. The dashed line is the entropy of the distribution, 3.038, the lowest loss any model can reach on average.

**What each control does.**

- Steps: the length of the run (the lab's notebook uses 30).
- Warm-up: the number of steps over which the step size climbs from 0.
- Peak step size: the largest step size, reached at the end of warm-up.
- Batch tokens: how many tokens are sampled each step. A small batch gives a noisy batch loss.
- Play, Step, Reset: move through the steps. The ring marks the current step.

**Try it yourself.**

1. Leave the defaults (30 steps, warm-up 10, peak 6, batch 64) and press Play. The true loss falls from 3.689 to 3.053 at the last step, close to the floor 3.038. The orange dots (batch loss) end at 2.876, below the floor, because a batch of 64 happens to contain more of the common words.
2. Set the batch to 4, then to 512. The true loss at the end is 3.234 with 4 tokens and 3.043 with 512. A tiny batch makes the path rough and ends further from the floor.
3. Set the peak to 60. The true loss rises to 14.715 near the peak before it recovers to 3.558, much worse than 3.053. A step size that is too large wastes the run.
4. Set the peak to 40 and compare warm-up 0 and warm-up 10. The highest true loss is 11.563 with no warm-up and 7.685 with 10 steps. Warm-up lowers the spike. The final loss, however, is 3.059 without warm-up and 3.152 with it, so warm-up is protection, not a speed-up.

## Saving the trained model

- After training, the model is saved again.
- The lab's saved listing gives `config.json`, `generation_config.json`, `model.safetensors` (706,713.8 KB) and `training_args.bin`.
- The weights file is about two bytes per parameter, as the arithmetic above shows.
- A full checkpoint with optimiser state is larger. The next block measures how much, on a small model.

```python
import os
import tempfile

import datasets
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments

rows = datasets.load_dataset("parquet", data_files="./data/packaged_pretrain_dataset.parquet", split="train")

class Rows(torch.utils.data.Dataset):
    def __len__(self):
        return len(rows)

    def __getitem__(self, i):
        ids = torch.LongTensor(rows[i]["input_ids"])
        return {"input_ids": ids, "labels": ids.clone()}

config = LlamaConfig(vocab_size=49152, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
torch.manual_seed(42)
model = LlamaForCausalLM(config)
out = tempfile.mkdtemp()
args = TrainingArguments(output_dir=out, max_steps=10, per_device_train_batch_size=2, save_steps=10,
                         logging_steps=10, report_to="none", learning_rate=5e-5)
Trainer(model=model, args=args, train_dataset=Rows()).train()

n = sum(p.numel() for p in model.parameters())
folder = os.path.join(out, "checkpoint-10")
print("parameters:", f"{n:,}", " fp32 bytes:", f"{4 * n:,}")
for f in sorted(os.listdir(folder)):
    size = os.path.getsize(os.path.join(folder, f))
    print(f"{f:<24}{size:>12,} bytes  {size / (4 * n):.2f} x weights")
```

**Reading the output.**

```text
parameters: 6,587,008  fp32 bytes: 26,348,032
config.json                      669 bytes  0.00 x weights
generation_config.json           111 bytes  0.00 x weights
model.safetensors         26,350,208 bytes  1.00 x weights
optimizer.pt              52,713,203 bytes  2.00 x weights
rng_state.pth                 14,455 bytes  0.00 x weights
scheduler.pt                   1,465 bytes  0.00 x weights
trainer_state.json               905 bytes  0.00 x weights
training_args.bin              5,777 bytes  0.00 x weights
```

- The optimiser file is exactly twice the weights file. AdamW keeps two extra numbers per weight (a running mean and a running mean of squares).
- For the 362M model in bfloat16 that is about $2 \times 690$ MiB, near 1.35 GiB. The 1.3 GB item next to the 690.2 MB weights file in the recording is of that size.
- The recording does not say which file the 1.3 GB item is, so this match is an inference, not a verified fact.
- A resumable checkpoint is therefore about three times the size of the weights. The shared volume holds 15 GB, so delete old checkpoints.

:::tip
- The lab helper `labkit.training_dir(name)` makes a training folder on the persistent volume. Use it with `save_total_limit=1` so that old checkpoints are removed.
- `labkit.disk_report()` prints how much of the 15 GB budget is used, and `labkit.cleanup()` frees the training output.
:::

**Line by line.**

- `save_steps=10` writes a checkpoint folder when step 10 is reached.
- `4 * n` is the fp32 size: 4 bytes per parameter.

## What this notebook set is for

- The main objective is to understand how a pre-trained language model is trained further on a prepared dataset.
- The model's weights are updated by the new data, so it moves slightly towards that data.
- The recording calls this fine-tuning, and says fine-tuning and these terms come in the coursework and the upcoming webinars, so there is no need to worry about them now.
- The point of the walk-through is confidence: every experiment discussed in the live sessions can be run in this environment.
- The notebooks of the webinar were walked through so that the environment feels familiar.

:::note Correction
- Training a pre-trained model further on raw text with the same next-token objective is continued pre-training, not instruction fine-tuning.
- Fine-tuning in the course sense uses labelled instruction and response pairs. See [Fine-tuning types](/docs/bits/llm-for-gen-ai/session-3/fine-tuning-types) and [Domain adaptation](/docs/bits/llm-for-gen-ai/session-2/domain-adaptation).
- Both update the weights, which is the idea the recording is pointing at.
:::

## The end of the session

- Notebook 3 onwards is specific to data-set creation. It uses pre-trained model weights and does domain-specific tuning.
- These notebooks only show what can be done in this environment.
- There is no need to wait for a later webinar. In the live sessions the professor walks through the topics related to these concepts.
- This is the overall intention behind the notebooks.
- Running experiments on large language models needs infrastructure. This virtual lab provides it, which is why using it is pushed.

### Stopping the server

1. Go back to the Kubeflow notebooks page.
   - You should see: your server in the list, with a connect button and a status.
2. Stop the server. You may also delete it.
   - You should see: the status change to stopped.
   - Stopping frees the GPU for others. The data volume keeps your files.
3. Close the session page.

```mermaid
sequenceDiagram
    participant U as You
    participant K as Kubeflow notebooks page
    participant V as Data volume
    U->>K: Stop the notebook server
    K-->>U: Status becomes stopped
    Note over V: Files stay on the volume
    U->>K: Book a slot later and start again
    K->>V: Mount the same volume
    V-->>U: Notebooks, venv and data are still there
```

### Questions at the end

**Can I book the slot again later, and do I need to worry about slots?**
- You do not need to worry. Book a slot and use it.
- If no slot is free, more open later. Keep trying.

**Can I use the same volume again?**
- Yes. Use the same volume for the next slot.
- Creating a second volume can be refused, because the storage is shared with others. Respect that. If you need a clean volume, delete the old one first.

**Do I run assignments in this environment?**
- Yes. Assignments must run in this lab. It is mandatory, and only then do you get the resources.
- Without it you cannot explore many things.

**Where do I ask further questions?**
- Use the forum, or post to the group.

**Dropped from the recording.** Thanks, farewells and the remark that the session was extended to give more confidence. They teach nothing about the subject.

## Common mistakes

- **Mistake:** training on a config with `vocab_size` smaller than the tokeniser.
  - **Why it feels right:** the default `LlamaConfig` works for any text you type quickly.
  - **Do instead:** set `vocab_size` to the tokeniser's size (49,152 here).
- **Mistake:** trusting a hand-edited config to describe the model you wanted.
  - **Why it feels right:** the printed config shows your new numbers.
  - **Do instead:** print the parameter count and compare it with a hand count. Here 208,920,000 shows `head_dim` 128, not 64.
- **Mistake:** reading a 30-step loss log as a trend.
  - **Why it feels right:** the notebook says a falling curve means learning.
  - **Do instead:** use bigger batches and more steps, or average many batches, before judging.
- **Mistake:** assuming the saved folder holds what the markdown says.
  - **Why it feels right:** the folder is named 26L and the markdown says 26 layers.
  - **Do instead:** open the saved `config.json` and compare the file size with 2 bytes times the parameter count.
- **Mistake:** one callback object reused across several training runs.
  - **Why it feels right:** the cell that makes it runs only once.
  - **Do instead:** create a fresh callback for each `Trainer`.

## Practice questions

:::note Added for this site
- The webinar had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> A stream has 70 tokens and the block is 16. How many blocks and how many tokens are dropped?</summary>

- $\lfloor 70/16 \rfloor = 4$ blocks. They hold 64 tokens.
- $70 - 64 = 6$ tokens are dropped.
- The dropped tail is always smaller than one block.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Why does each document get a BOS and an EOS before packing?</summary>

- After packing, one block can hold the end of one document and the start of the next.
- The markers tell the model where a document ends and the next begins.
- Without them the model would see unrelated text glued into one stream.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A model gives the real next token probability 0.05. What is the loss, and how does it compare with a uniform guess over 100 tokens?</summary>

- Loss $= -\ln 0.05 = 3.00$ (to two places).
- A uniform guess over 100 tokens has loss $\ln 100 = 4.61$.
- So the model is better than a blind guess, but it still gave the true token a low probability.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> With warm-up 10, peak 5e-5 and 30 steps, what is the learning rate at step 20?</summary>

- Step 20 is after warm-up, so use the falling part: $5 \times 10^{-5} \times (30 - 20)/(30 - 10)$.
- That is $5 \times 10^{-5} \times 0.5 = 2.5 \times 10^{-5}$.
- It is half of the peak, because step 20 is halfway down the decay.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Prune a 32-layer model to 30 layers with the lab's code. Which layers go, and how many parameters drop, if each layer has 9,832,320?</summary>

- `keep_bottom` and `keep_top` are both $32/2 - 1 = 15$.
- It keeps layers 0 to 14 and 17 to 31. Layers 15 and 16 are removed.
- Parameters drop by $2 \times 9{,}832{,}320 = 19{,}664{,}640$, from 361,821,120 to 342,156,480.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> A checkpoint folder contains a 690 MiB weights file and a 1.3 GB item. What could the large item be, and what should you check before trusting that?</summary>

- AdamW keeps two numbers per weight, so an optimiser file is about twice the weights file: near 1.35 GiB here.
- That fits, but it is only a guess from size.
- Check the file name and open the folder listing. The weights file is `model.safetensors` and the optimiser state is `optimizer.pt`.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> At block 128 the 442-document shard has 10,901 padding slots and 23,510 cut-off tokens in the one-per-row layout. Is packing still better? Argue both sides.</summary>

- For packing: it keeps all 69,185 tokens and has no padding. It needs 540 rows against 442.
- Against: it drops 65 tail tokens and lets blocks cross document boundaries.
- One per row at 128 loses 23,510 tokens (34%) and wastes 10,901 slots, so for training on this shard, packing is clearly better.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> Your loss log over 30 steps with a batch of 2 rows goes up. Give two reasons it may not mean training failed, and one experiment to check.</summary>

- The batch loss is noisy. The measured spread at batch 2 was 0.70, larger than the changes in the log.
- The learning rate is tiny for 30 steps, so the weights hardly move, especially for a model that is already pre-trained.
- Check: freeze the model and measure the loss on 100 random batches before and after training. Compare the means, not single batches.

</details>

## Go deeper

- The SmolLM2-360M model card, read on 1 December 2026: licence Apache-2.0, a 360M-parameter Llama-style model.
- The WikiText dataset card, read on 1 December 2026: licences CC-BY-SA-3.0 and GFDL.
- The Hugging Face `transformers` documentation for `LlamaConfig` and `Trainer`, version 4.46.3.
- Class chapters: [The pre-training data pipeline](/docs/bits/llm-for-gen-ai/session-2/pre-training-data), [Pre-training objectives](/docs/bits/llm-for-gen-ai/session-2/pre-training-objectives), [Pre-training recipes](/docs/bits/llm-for-gen-ai/session-2/pre-training-recipes), [Scaling laws](/docs/bits/llm-for-gen-ai/session-2/scaling-laws).

## Check yourself

- I can pack a token stream into blocks and compute the dropped tail.
- I can say when one document per row wastes padding and when it cuts text.
- I can count the parameters of a Llama-style config by hand and match the printed count.
- I can say why `head_dim` can stay at 128 after I change the width.
- I can prune the middle layers and check the saved file size.
- I can compute a cross-entropy loss and the uniform-guess loss for a vocabulary.
- I can compute the learning rate at any step for a warm-up and linear decay.
- I can explain why a 30-step loss log is noise.

## Where to go next

- Back to the webinar overview: [Webinars overview](/docs/bits/llm-for-gen-ai/webinar/overview).
- Previous in this webinar: [First model load, tokenisers and data preparation](/docs/bits/llm-for-gen-ai/webinar/web1/tokenizers-data).
- Related class chapters: [Pre-training data](/docs/bits/llm-for-gen-ai/session-2/pre-training-data) and [Fine-tuning types](/docs/bits/llm-for-gen-ai/session-3/fine-tuning-types).
- A quick reference for the whole webinar: [Cheatsheet](/docs/bits/llm-for-gen-ai/webinar/web1/cheatsheet).
