---
id: bits-conv-s5-quantization-kv
title: "Quantisation, KV cache and paged attention"
sidebar_label: "2 · Quantisation and KV cache"
sidebar_position: 2
slug: /bits/conversational-ai/session-5/quantization-and-kv-cache
description: "How storing weights in fewer bits shrinks a model, how the KV cache removes repeated work but fills GPU memory, how to estimate whether a model fits, and how FlashAttention, PagedAttention and offloading save memory."
tags: [bits, conversational-ai, quantization, kv-cache, gpu-memory]
---

import Infographic from '@site/src/components/Infographic';
import BitsQuantLab from '@site/src/components/viz/BitsQuantLab';
import BitsKvCacheLab from '@site/src/components/viz/BitsKvCacheLab';

**In one line.** A served model needs memory for its weights, its KV cache and its activations, and quantisation, FlashAttention and PagedAttention are the three main ways to make all of it fit.

:::note Source and status
This chapter follows class meeting 5 (28 November 2026): the part from floating point formats to the anatomy of a streamed response. The earlier part (quadratic attention, small models, tiering) is in [Efficient models and tiering](/docs/bits/conversational-ai/session-5/efficient-models); the later part (token prices, prompt caching) is in [Token economics](/docs/bits/conversational-ai/session-5/token-economics).
- The four code programs, the two labs, the practice questions and the notes marked "Added for this site" are not from the class. All four programs were run with Python 3.12, numpy 2.5.5 and the standard library.
- Model sizes, byte counts and the voice-assistant latencies are the class's illustrative numbers. No real model was loaded and no real GPU was used.
- The class's diagrams were not available as images, so the flows here are redrawn.
- Quality loss after quantisation was not measured here. The programs measure rounding error on random weights, not the accuracy of a model.
:::

:::tip Before you start
- You should know what a token and a context window are: see [Tokenization and context windows](/docs/bits/conversational-ai/session-2/tokenization-and-context-windows).
- You should know the query, key and value steps of attention: see [Transformer architecture](/docs/bits/conversational-ai/session-2/transformer-architecture).
- You should know bytes and bits: see [Before you start](/docs/bits/conversational-ai/session-5/before-you-start).
- Reading time about 30 minutes, plus 10 minutes to run the four programs and play with the two labs.
- After this chapter you can compute the memory of a model at any bit width, explain why the KV cache exists, compute its size with the formula, check whether a model fits a GPU, and say what FlashAttention, PagedAttention and offloading each save.
:::

## In 30 seconds

- A model is a very long list of numbers (weights). Storing each number takes bytes, so the list sets the memory bill.
- Storing each weight in fewer bits makes the file smaller, a little less exact, and usually good enough for answering questions.
- While the model writes, it also keeps a notebook (the KV cache) of what it already worked out, so it does not redo that work. The notebook grows with every token and every user.
- Everyday picture: a library. Quantisation prints the books in smaller type. The KV cache is the bookmarks you leave so you never re-read from page one. PagedAttention is shelving the bookmarks in small boxes instead of reserving a whole shelf for each reader.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Precision | How many digits of a number are kept | 0.568123 against 0.568 |
| FP32, FP16, BF16 | Floating point formats of 32 and 16 bits | FP32 takes 4 bytes per weight |
| Quantisation | Storing weights in fewer bits | 70B weights in 4 bits take 35 GB |
| Scale (scalar) | The number that maps small integers back to real weights | integer 48 times scale 0.0118 is about 0.57 |
| KV cache | Stored keys and values of earlier tokens, reused for each new token | token 3 reuses the keys of tokens 1 and 2 |
| Activations | Temporary results of one forward pass | 10 to 20% of the weights, as a rule of thumb |
| FlashAttention | Attention computed in small tiles, so the full table is never stored | reading a book a few pages at a time |
| PagedAttention | The KV cache split into small blocks, like operating system memory pages | used in vLLM |
| Offloading | Moving data from GPU memory to CPU RAM or an SSD | GPU, then CPU RAM, then NVMe |
| Time to first token (TTFT) | Wait from sending the prompt to the first streamed token | 600 ms for the LLM step in the voice example |

## The idea in plain words

- A weight is a decimal number. A model has billions of them.
- Each decimal number is stored in a fixed number of bits. More bits keep more digits.
- The memory for the weights is the number of weights times the bytes per weight.
- The KV cache is extra memory. Its size is set by the context length, the batch of users and the model shape.
- GPU memory has to hold weights, KV cache and activations together.

```mermaid
flowchart LR
  W["Weights<br/>parameters x bytes each<br/>fixed"] --> T["GPU memory needed"]
  K["KV cache<br/>grows with tokens and users"] --> T
  A["Activations<br/>10 to 20% of weights"] --> T
  T --> F{"Fits the GPU?"}
  F -->|"no"| Q["Quantise the weights"]
  F -->|"no"| P["Page or offload the cache"]
  F -->|"yes"| OK["Serve"]
```

**Figure: the three parts that add up to the memory a served model needs, and the levers the chapter covers when they do not fit.**

## Worked example, step by step

A 7 billion parameter model, once at 4 bytes per weight and once at half a byte, and one KV cache.

1. Weights at 4 bytes: $7 \times 10^9 \times 4 = 28 \times 10^9$ bytes, which is 28 GB.
2. Weights at 2 bytes: 14 GB. At 1 byte: 7 GB. At half a byte (4 bits): 3.5 GB.
3. KV cache for 32 layers, 32 heads of size 128, 2,048 tokens, batch 1, 2 bytes: $2 \times 32 \times 32 \times 128 \times 2048 \times 1 \times 2$.
4. Step by step: $2 \times 32 = 64$, then $64 \times 32 = 2\,048$, then $2\,048 \times 128 = 262\,144$, then $262\,144 \times 2\,048 = 536\,870\,912$, then $\times 2$ bytes $= 1\,073\,741\,824$ bytes, about 1.07 GB.
5. Activations: 10 to 20% of 14 GB, which is 1.4 to 2.8 GB.
6. In words: weights at 2 bytes plus a 4K-token cache plus activations come to about 17 to 18 GB, which does not fit a 16 GB card and fits a 24 GB one.

The programs below reproduce each of these numbers.

## Why a floating point number needs bytes

- A floating point value is a number with a decimal point, such as 0.568123.
- A deep neural network has weights, and weights are the parameters of the model. The weights are such numbers, positive or negative.
- To store a weight with high precision, keep many digits. 0.568123 is high precision.
- To round it roughly gives 0.568 (or 0.57): the precision is lower.
- High precision values are stored in the IEEE standard for floating point numbers.
- The IEEE standard says one floating point value takes 4 bytes, which is 32 bits.
- Take a 7 billion parameter model. Each parameter takes 4 bytes, so $7\text{B} \times 4 = 28$ GB.
- In words: 28 GB of memory only to store a 7 billion parameter model, when every parameter has 4 bytes for high precision.

:::note Correction
The class's first mention of this size is spoken as 22 GB. The arithmetic above gives 28 GB.
:::

## A visual guide to quantisation

- The problem with large language models is that all the weights must be stored.
- The weights are floating point numbers, such as 1.56 or, after normalisation, values like minus 0.0008. These numbers make up the neural network.
- Question: how is each such number stored under the IEEE standard? Answer: there are several widths.
  - 32 bits: single precision.
  - 64 bits: double precision.
  - 16 bits: half precision.
- A 16-bit number is 2 bytes. Its layout:
  - The first (most significant) bit is the sign bit. A weight is positive or negative.
  - The next 5 bits are the exponent.
  - The last 10 bits are the mantissa (the fraction).
- A 32-bit number has the same three parts: 1 sign bit, 8 exponent bits and 23 mantissa bits. This is full precision.
- In words: sign says plus or minus, exponent says how big, mantissa says the digits.
- All large language models are trained in 32-bit floating point, and nowadays 16-bit (2 bytes) is also used for training.
- At inference time the model does not need that precision. The model is shrunk by quantising the precision: one byte, or half a byte, per weight. This is one of the optimisation techniques.
- The value ranges differ by format:
  - FP32 covers about minus 3.4 times ten to the power 38 to plus 3.4 times ten to the power 38.
  - BF16 (brain floating point) was introduced by Google to store parameters in two bytes. FP16 also takes two bytes, but its representation is different from BF16.
  - NVIDIA hardware now uses one byte (FP8) to store a weight.
- Going to fewer bits trades precision against storage space, and that trade-off is accepted.
- The reduction uses scalars: a scale factor maps the small stored numbers back to the original range.

### The same model at each width

- Take a 70 billion parameter model.
  - Stored at 64 bits (8 bytes) per parameter: 560 GB.
  - Stored at 32 bits (4 bytes): 280 GB.
  - Stored at 16 bits (2 bytes): 140 GB.
- The calculation is parameters times bytes per parameter.
- When a model is loaded for inference, it is now advised to store it at a lower precision. Higher precision is needed only during training.
- Quantisation reduces the precision of the model parameters from more bits to fewer bits.
- The popular formats are FP16, BF16 (developed by Google), FP8 (one byte) and, below that, 4-bit. These are very popular now.

:::note Correction
In the class the 70 billion size is spoken as "17 billion" for the 16-bit case, and "7 million" appears where 7 billion is meant. BF16 is "brain float 16", and the 4-bit format in the later examples is spoken as "N4"; the commonly used 4-bit format for fine-tuning is NF4 (the sources opened for this chapter were not checked for it, so treat the name as the class's).
:::

### Lower precision needs less space

- The same 7 billion parameter model:

| Bytes per weight | Format | Memory |
| --- | --- | --- |
| 4 | FP32 | 28 GB |
| 2 | FP16 or BF16 | 14 GB |
| 1 | FP8 or INT8 | 7 GB |
| half (4 bits) | 4-bit | 3.5 GB |

- When to use which format:
  - Training a model: FP32 (4 bytes).
  - Inference on NVIDIA architectures such as A100 and H100: lower precision. The H100 and the generation after it have a transformer engine that can use one byte.
  - Production inference: generally one byte.
  - QLoRA (fine-tuning on a quantised model): generally 4-bit.
  - Mobile devices: generally four bits, half a byte.
- In words: quantisation makes a model very efficient.
- The summary of precision: FP32 stores the high precision values of the weights; BF16 is brain float by Google; FP16 is the other 16-bit standard; FP8 is used by the Hopper generation (the H100) and later GPUs, with one byte, and is used at inference.

:::note Correction
The class names the generation after Hopper with a garbled model number ("B22"); it is probably Blackwell (B200), which was not checked here. QLoRA is spoken as "Q Laura".
:::

### Computing the memory, the bit layouts and the ranges

We print the memory table for 7B and 70B models, look at the bits of one number in three formats, and see what the range of each format means.

```python
import struct

import numpy as np

x = 0.568123
print("value:", x)
print("rounded to 3 places:", round(x, 3), " to 2 places:", round(x, 2))

formats = [("FP64", 64), ("FP32", 32), ("FP16 or BF16", 16), ("FP8 or INT8", 8), ("4-bit", 4)]
print(f"\n{'format':<13}{'bytes':>6}{'7B GB':>8}{'70B GB':>8}")
for name, bits in formats:
    nbytes = bits / 8
    print(f"{name:<13}{nbytes:>6.1f}{7e9 * nbytes / 1e9:>8.1f}{70e9 * nbytes / 1e9:>8.1f}")

def bit_string(value, fmt, width):
    raw = struct.pack(fmt, value)
    return format(int.from_bytes(raw, "big"), f"0{width}b")

b32 = bit_string(x, ">f", 32)
b16 = bit_string(x, ">e", 16)
print("\nFP32 sign|exponent|mantissa:", b32[0], b32[1:9], b32[9:])
print("FP16 sign|exponent|mantissa:", b16[0], b16[1:6], b16[6:])
bf = b32[:16]
print("BF16 sign|exponent|mantissa:", bf[0], bf[1:9], bf[9:])

print("\nlargest FP32:", np.finfo(np.float32).max)
print("largest FP16:", np.finfo(np.float16).max)
print("largest BF16:", (2 - 2.0 ** -7) * 2.0 ** 127)
with np.errstate(over="ignore"):
    print("300000 as FP16:", np.float16(300000.0))
print("300000 as FP32:", np.float32(300000.0))
```

```text
value: 0.568123
rounded to 3 places: 0.568  to 2 places: 0.57

format        bytes   7B GB  70B GB
FP64            8.0    56.0   560.0
FP32            4.0    28.0   280.0
FP16 or BF16    2.0    14.0   140.0
FP8 or INT8     1.0     7.0    70.0
4-bit           0.5     3.5    35.0

FP32 sign|exponent|mantissa: 0 01111110 00100010111000010000010
FP16 sign|exponent|mantissa: 0 01110 0010001100
BF16 sign|exponent|mantissa: 0 01111110 0010001

largest FP32: 3.4028235e+38
largest FP16: 6.55e+04
largest BF16: 3.3895313892515355e+38
300000 as FP16: inf
300000 as FP32: 300000.0
```

**Reading the output**

- The table matches the hand numbers: 28 GB and 280 GB at 4 bytes, 14 and 140 at 2 bytes, 7 and 70 at 1 byte, 3.5 and 35 at half a byte. At 8 bytes (64 bits) the 70B model is 560 GB.
- FP32 splits 1 + 8 + 23 bits, FP16 splits 1 + 5 + 10, and BF16 splits 1 + 8 + 7: BF16 is FP32 with the last 16 bits of the mantissa cut off. That is why BF16 keeps FP32's range.
- The largest FP32 value is about 3.4e38, as in the range quoted above. BF16 reaches about 3.39e38. FP16 stops at 65,504 (printed as 6.55e+04).
- 300,000 is fine in FP32, but becomes `inf` (infinity) in FP16. Same two bytes, different range.
- A wrong width would show up as a wrong table row: for example, 70B at 2 bytes printing 70.

**Line by line**

- `struct.pack(">e", x)` packs the value as a 16-bit float, `">f"` as a 32-bit float. `bit_string` turns the bytes into a string of 0 and 1.
- `b32[:16]` for BF16 keeps the top 16 bits of the FP32 pattern. Truncating is only for showing the layout; real conversion rounds.
- `np.errstate(over="ignore")` silences the overflow warning we expect, so the output shows only `inf`.

## Rounding a weight to fewer bits

Before the lab, the arithmetic by hand, with one scale for a short list.

1. Weights: 0.568123, minus 0.0008, 0.12, minus 0.31, 0.044, 0.9, minus 0.67, 0.0215.
2. For 4-bit integers the largest integer is 7, so the scale is the largest weight divided by 7: $0.9 / 7 = 0.1286$.
3. Each weight becomes an integer: $0.568123 / 0.1286 = 4.42$, which rounds to 4. Minus 0.0008 divided by 0.1286 rounds to 0.
4. To read a weight back, multiply the integer by the scale: $4 \times 0.1286 = 0.5143$.
5. The weight 0.568123 became 0.5143. The small weights (0.0008, 0.044, 0.0215) all became 0.
6. In words: a scale stretches a few integers over the real range; weights smaller than half a step vanish.

$$ w \approx s \cdot q, \qquad s = \frac{\max |w|}{q_{\max}}, \qquad q = \operatorname{round}(w / s) $$

In words: store the small integer $q$ and one real number $s$; the weight is their product.

<BitsQuantLab />

**What each control does**

- **Play, Step, Reset**: move through the bit widths 16, 8, 6, 4, 3 and 2.
- **bits per weight**: the same step, chosen by hand. 16 means a 16-bit float; the others are integers with one scale.
- **outlier weight of 6**: replaces the 0.9 weight by 6, one weight far larger than the rest.
- **scale shared by**: one scale for all 8 weights, or one scale for each group of 4.

**Try it yourself**

1. Start at 16 bits with the outlier off. The error is 0.000060, and the 7B model needs 14.00 GB and the 70B model 140.0 GB. Step to 8 bits: the error rises to 0.001153 and the memory halves to 7.00 GB and 70.0 GB. Step to 4 bits: 0.026089 and 3.50 GB and 35.0 GB. Memory halves at each step, and the error grows much faster.
2. At 4 bits, tick the outlier. The error jumps from 0.026089 to 0.121558. The scale is now 6 divided by 7, about 0.857, so every ordinary weight is smaller than half a step and rounds to 0 or to a coarse value.
3. Keep the outlier and the 4 bits, and change the scale to groups of 4. The error falls to 0.038366. The outlier now spoils only its own group of four. Quantisation schemes that share a scale among a small group of weights do this for the same reason.

### Rounding error on a weight vector, and why one outlier hurts

We round 4,096 random weights to FP16, BF16, INT8 and INT4, measure the average error, then add one very large weight and measure again.

```python
import numpy as np

rng = np.random.default_rng(0)
w = rng.normal(0.0, 0.02, 4096).astype(np.float32)

def to_bf16(a):
    bits = a.view(np.uint32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return rounded.astype(np.uint32).view(np.float32)

def int_round(a, bits, group=None):
    qmax = 2 ** (bits - 1) - 1
    if group is None:
        scale = np.abs(a).max() / qmax
        q = np.clip(np.round(a / scale), -qmax, qmax)
        return q * scale, scale
    g = a.reshape(-1, group)
    scale = np.abs(g).max(axis=1, keepdims=True) / qmax
    q = np.clip(np.round(g / scale), -qmax, qmax)
    return (q * scale).reshape(-1), scale

def report(name, approx, note=""):
    err = np.abs(w - approx)
    print(f"{name:<22} mean error {err.mean():.6f}  max error {err.max():.6f}  {note}")

print("weights: mean", round(float(w.mean()), 5), " largest magnitude", round(float(np.abs(w).max()), 4))
report("FP16", w.astype(np.float16).astype(np.float32))
report("BF16", to_bf16(w))
d8, s8 = int_round(w, 8)
report("INT8, one scale", d8, f"scale {s8:.6f}")
d4, s4 = int_round(w, 4)
report("INT4, one scale", d4, f"scale {s4:.6f}")
d4g, _ = int_round(w, 4, group=64)
report("INT4, scale per 64", d4g)

w[7] = 1.5
print("\none outlier weight of 1.5 added")
d8, s8 = int_round(w, 8)
report("INT8, one scale", d8, f"scale {s8:.6f}")
d4, s4 = int_round(w, 4)
report("INT4, one scale", d4, f"scale {s4:.6f}")
d4g, _ = int_round(w, 4, group=64)
report("INT4, scale per 64", d4g)

q = np.round(np.array([0.568123, -0.0008, 0.12]) / s8)
print("\nstored INT8 integers:", q.astype(int).tolist(), " rebuilt:", np.round(q * s8, 4).tolist())
```

```text
weights: mean -0.00032  largest magnitude 0.078
FP16                   mean error 0.000003  max error 0.000019  
BF16                   mean error 0.000023  max error 0.000238  
INT8, one scale        mean error 0.000154  max error 0.000307  scale 0.000614
INT4, one scale        mean error 0.002806  max error 0.005570  scale 0.011141
INT4, scale per 64     mean error 0.001793  max error 0.005557  

one outlier weight of 1.5 added
INT8, one scale        mean error 0.002954  max error 0.005902  scale 0.011811
INT4, one scale        mean error 0.016030  max error 0.077988  scale 0.214286
INT4, scale per 64     mean error 0.001998  max error 0.046501  

stored INT8 integers: [48, 0, 10]  rebuilt: [0.5669, -0.0, 0.1181]
```

**Reading the output**

- The two 16-bit floats are far more exact than the integers. FP16 has mean error 0.000003 and BF16 0.000023: FP16 keeps 10 mantissa bits, BF16 only 7. BF16 gives up precision to keep a wider range.
- INT8 with one scale has mean error 0.000154 and INT4 0.002806. Fewer bits, fewer levels, larger error.
- A scale for each 64 weights improves INT4 slightly, from 0.002806 to 0.001793.
- The surprise is the second block. One weight of 1.5 among weights of size about 0.02 raises the INT4 error from 0.002806 to 0.016030, because the single scale is now 0.214286 instead of 0.011141 and almost every weight rounds to 0. A scale for each 64 weights keeps the error at 0.001998, because only the group holding the outlier suffers (its max error is 0.046501).
- The last line shows the idea of INT8 storage: 0.568123 is stored as the integer 48 and rebuilt as 0.5669.
- What this does not show: how much a real model's answers get worse. Rounding error on random weights is not accuracy.

**Line by line**

- `to_bf16` adds 0x7FFF plus the lowest kept bit and clears the low 16 bits, which is round to nearest even on the FP32 bit pattern.
- `int_round` with `group=None` uses one scale for the whole vector. With a group size it reshapes the vector into rows and finds one scale per row.
- `np.clip(..., -qmax, qmax)` keeps integers inside the symmetric range, for example minus 7 to 7 for 4 bits.

## KV cache

- To start, the formula of attention again: softmax of the query times the transposed keys, divided by the square root of the key size, then times the values.
- For every token the model calculates a key vector, a value vector and a query vector.
- Example: the tokens "The cat is". To predict what comes next, the word "The" has a key, a value and a query vector. The word "cat" has its own three. The word "is" has its own three.
- The query vector of the newest word looks at the keys of the words around it and takes the values of those words.
- When the next word arrives, say "running" in "The cat is running", its query looks at the keys and values of "is", "cat" and "The".
- The key and value of an old word do not change once computed. Only the query changes with each new word.

**Without a KV cache**

- Token 1, "The": compute $Q_1, K_1, V_1$.
- Token 2, "cat": compute $Q_1, K_1, V_1$ again and $Q_2, K_2, V_2$.
- Token 3, "is": compute all three vectors again for tokens 1 and 2 and the new three for token 3.
- At token $n$ everything is recomputed for tokens 1 to $n - 1$.

**Why recomputing is expensive**

- To get a key again, multiply the token vector $x$ by the key weight matrix $W_K$. The value needs $W_V$ in the same way.
- Every such multiplication is a matrix multiplication, which is one of the most intense computations. The cost of multiplying two square $n \times n$ matrices is of order $n^3$.
- So instead of computing the same keys and values again and again, compute them once when the token first appears, and store them in a place of their own.
- In words: a cache is a small store of results that you would otherwise recompute.

**With a KV cache**

- Token 1: compute $K_1, V_1$ and store them.
- Token 2: reuse $K_1, V_1$, compute and store $K_2, V_2$.
- Token 3: reuse $K_1, K_2, V_1, V_2$, compute and store $K_3, V_3$.
- Only the new key and value are calculated, not the old ones. Without the cache the work grows with every step; with it, each step adds a fixed amount.

```mermaid
flowchart LR
  subgraph N["Without KV cache"]
    direction TB
    N1["Token 1<br/>compute K1 V1"] --> N2["Token 2<br/>recompute K1 V1<br/>compute K2 V2"]
    N2 --> N3["Token 3<br/>recompute K1 K2 V1 V2<br/>compute K3 V3"]
  end
  subgraph C["With KV cache"]
    direction TB
    C1["Token 1<br/>compute K1 V1<br/>store"] --> C2["Token 2<br/>read K1 V1<br/>compute K2 V2, store"]
    C2 --> C3["Token 3<br/>read K1 K2 V1 V2<br/>compute K3 V3, store"]
  end
```

**Figure: the same three tokens. In the left column each box redoes earlier work, in the right column each box adds one new pair.**

### The KV cache is the hidden memory consumer

- The cache needs a place to live. That is an overhead, a hidden memory consumer.
- The class's view is that this storage overhead is small compared with the computation it saves.

:::note Correction
The overhead is not always small. The programs below show a cache of 17.18 GB for 16 users at 2,048 tokens each, which is more than the 14 GB of a 7B model's weights. The cache saves computation but can dominate memory at long contexts and large batches. That is exactly why the rest of the chapter exists.
:::

The memory of the KV cache:

$$ M_{KV} = 2 \times L \times H \times d \times n \times b \times B $$

In words: two tensors (keys and values) per layer, each holding one vector per head per token, for every token of every user, at the stored width.

- The 2: one for the key, the other for the value vector.
- $L$: the number of layers. The transformer has many layers, for example 32.
- $H$: the number of attention heads in each layer, for example 32. Every head has its own computation $\operatorname{softmax}(QK^{T}/\sqrt{d})\,V$.
- $d$: the dimension of each head, for example 128.
- $n$: the sequence length (the number of tokens, the context length).
- $b$: the batch size, how many sequences are served at once.
- $B$: the bytes per element, 2 for a 2-byte precision.

- **Example, a 2K context**: $2 \times 32 \times 32 \times 128 \times 2048 \times 1 \times 2$.
- The sequence length is 2,048, the batch size is 1 and each element has 2 bytes.
- The KV cache alone is almost 1 GB (exactly 1,073,741,824 bytes).

:::note Correction
The head dimension is 128, not 120, as the product above shows.
:::

### Counting the work and sizing the cache

We count the key and value computations for $n$ tokens with and without a cache, apply the formula to the 2K example, and vary the context and the batch.

```python
def projections_naive(n):
    return sum(range(1, n + 1))

def projections_cached(n):
    return n

for n in (1, 2, 3, 10, 100, 1000):
    print(f"n={n:>5}  without cache {projections_naive(n):>7}  with cache {projections_cached(n):>5}")

def kv_bytes(layers, heads, d_head, seq_len, batch, bytes_per):
    return 2 * layers * heads * d_head * seq_len * batch * bytes_per

cache = kv_bytes(32, 32, 128, 2048, 1, 2)
print("\nKV cache, 32 layers, 32 heads, 128 per head, 2048 tokens, batch 1, 2 bytes:")
print(f"{cache:,} bytes = {cache / 1e9:.2f} GB")
for seq in (1024, 2048, 4096, 8192):
    print(f"  {seq:>5} tokens -> {kv_bytes(32, 32, 128, seq, 1, 2) / 1e9:.2f} GB")
for batch in (1, 4, 16):
    print(f"  batch {batch:>2} at 2048 tokens -> {kv_bytes(32, 32, 128, 2048, batch, 2) / 1e9:.2f} GB")

def gpu_total(params_b, bytes_per, kv_gb, act_low=0.10, act_high=0.20):
    weights = params_b * bytes_per
    return weights, weights * act_low, weights * act_high, weights + kv_gb

w7, a7lo, a7hi, _ = gpu_total(7, 2, 0)
print("\n7B at 2 bytes: weights", w7, "GB; activations", round(a7lo, 1), "to", round(a7hi, 1), "GB")
kv4k = kv_bytes(32, 32, 128, 4096, 1, 2) / 1e9
print("KV cache at 4096 tokens:", round(kv4k, 2), "GB")
print("total:", round(w7 + kv4k + a7lo, 1), "to", round(w7 + kv4k + a7hi, 1), "GB")
w70 = 70 * 0.5
print("\n70B at 4 bits: weights", w70, "GB")
print("70B at 4 bits with 7B-shaped cache at 2048 tokens:", round(w70 + cache / 1e9, 1), "GB before activations")
```

```text
n=    1  without cache       1  with cache     1
n=    2  without cache       3  with cache     2
n=    3  without cache       6  with cache     3
n=   10  without cache      55  with cache    10
n=  100  without cache    5050  with cache   100
n= 1000  without cache  500500  with cache  1000

KV cache, 32 layers, 32 heads, 128 per head, 2048 tokens, batch 1, 2 bytes:
1,073,741,824 bytes = 1.07 GB
   1024 tokens -> 0.54 GB
   2048 tokens -> 1.07 GB
   4096 tokens -> 2.15 GB
   8192 tokens -> 4.29 GB
  batch  1 at 2048 tokens -> 1.07 GB
  batch  4 at 2048 tokens -> 4.29 GB
  batch 16 at 2048 tokens -> 17.18 GB

7B at 2 bytes: weights 14 GB; activations 1.4 to 2.8 GB
KV cache at 4096 tokens: 2.15 GB
total: 17.5 to 18.9 GB

70B at 4 bits: weights 35.0 GB
70B at 4 bits with 7B-shaped cache at 2048 tokens: 36.1 GB before activations
```

**Reading the output**

- Without a cache, step $k$ redoes $k$ pairs, so $n$ tokens cost $1 + 2 + \dots + n = n(n+1)/2$. At 100 tokens that is 5,050 against 100. At 1,000 tokens it is 500,500 against 1,000.
- The 2K example prints 1,073,741,824 bytes, which is 1.07 GB (exactly 1 GiB), the "almost 1 GB" above.
- The cache is linear in tokens: 0.54, 1.07, 2.15 and 4.29 GB at 1,024, 2,048, 4,096 and 8,192 tokens. Doubling the context doubles it.
- It is also linear in users: batch 4 is 4.29 GB and batch 16 is 17.18 GB.
- A wrong value looks like half of these: forgetting the leading 2 (keys and values) halves everything.

**Line by line**

- `projections_naive` sums 1 to n because step $k$ recomputes $k$ pairs. `projections_cached` is n.
- `kv_bytes(32, 32, 128, 2048, 1, 2)` passes layers, heads, head size, tokens, batch, bytes in the order of the formula.

<BitsKvCacheLab />

**What each control does**

- **Play, Step, Reset and tokens**: add tokens 64 at a time, up to 2,048.
- **layers, heads, batch, bytes per value**: the terms of the formula (head size stays 128).
- **block size**: tokens per block of the paged cache, used in the squares below the chart and in the waste lines.

**Try it yourself**

1. With the defaults (32 layers, 32 heads, batch 1, 2 bytes) move to 2,048 tokens. The cache is 1.074 GB. Move back to 1,024 tokens: 0.537 GB. Halving the tokens halves the cache.
2. At 2,048 tokens set the batch to 16. The cache becomes 17.180 GB. Sixteen users at the same time cost sixteen caches. Then set the heads to 8 and it falls to 4.295 GB: fewer key-value heads shrink the cache in the same proportion.
3. Set the bytes per value to 4 at batch 1: 2.147 GB, double the 2-byte value. Storing the cache in fewer bytes is the same idea as quantising the weights.

## GPU memory estimation

- Three components decide whether a model fits a GPU:

$$ M_{\text{total}} = M_{\text{weights}} + M_{KV} + M_{\text{activation}} $$

In words: total memory is the weights, plus the cache, plus the working space of one forward pass.

- **Weights**: the number of parameters times the precision in bytes.
  - A 7 billion parameter model at 2 bytes: $7 \times 2 = 14$ GB.
  - A 70 billion parameter model at 4 bits (half a byte): $70 \times 0.5 = 35$ GB. This is the space for the model alone.
- **KV cache**: the overhead that saves computation. Substitute the formula above.
- **Activations**: the weights are activated in a forward pass, and a backward pass and an optimiser follow in training. As a rule of thumb, the memory for activations is 10 to 20% of the weights.
- **Example**: 14 GB of weights, a cache of about 2 GB (at 4K tokens) and 1 to 2 GB of activations give a total of about 17 to 18 GB.
- The class gives a hands-on memory calculation with all the numbers filled in.
- You will not need to memorise the formula for the mid-semester exam; the formula will be given. You should know how to apply it and calculate.

:::note Correction
The class says "7 GB" in one place for the weights term in the example; for a 7 billion parameter model at 2 bytes the weights are 14 GB, which the 17 to 18 GB total needs.
:::

### Does it fit? A small calculator

We repeat the 7B example, and then ask the same question for a larger context and batch.

- The same program (output of the previous block) already gave the 7B numbers: weights 14 GB, activations 1.4 to 2.8 GB, a cache of 2.15 GB at 4,096 tokens, a total of 17.5 to 18.9 GB, which is the class's 17 to 18 GB.
- The 70B model at 4 bits needs 35.0 GB for the weights, and 36.1 GB with a cache the size of the 7B example's 2K cache (the 70B has a bigger cache of its own, which this program does not model).

- The same arithmetic at batch 4 and 4,096 tokens: the cache is 8.59 GB, and the 7B total becomes 24.0 to 25.4 GB. It stops fitting a 24 GB card at the top of the activation range. This is our own calculation with the class's rule of thumb; real activation memory depends on the serving software.

## Memory-efficient inference at scale

- This part is not in the syllabus. It is about advanced techniques in production deployment in 2026.
- The memory-efficient techniques: FlashAttention, PagedAttention (as used in vLLM), and CPU or NVMe offloading. Anyone who takes the course on large language models for generative AI studies them in detail.
- Reader question: is the model stored on my laptop or in the cloud?
  - A small language model can be downloaded and used on a laptop or system.
  - A very large model cannot run on a laptop; it needs a cloud or a very large infrastructure.
- Reader question: where is the KV cache stored?
  - The KV cache lives where the model runs. If you download the model and use it, it is in your system. If the model is served somewhere, the cache is there too, in the memory of that machine.
- The point of these techniques is how large language models run efficiently in production without running out of GPU memory.
- When a model is large and the context is very long, the main problem is often not the computation but the memory usage.

### FlashAttention

- FlashAttention makes the attention computation memory efficient and makes the cache memory efficient.
- Plain attention needs a large amount of GPU memory.
- FlashAttention 3 divides the attention computation into small blocks, or tiles, so the GPU can process them without storing everything at once.
- Analogy: reading a large chapter of a book a few pages at a time, instead of photocopying the entire chapter.

### PagedAttention

- PagedAttention is used a lot in vLLM.
- During generation the model maintains KV cache blocks. The KV cache can become very large when many users are generating text at the same time.
- Traditional approaches reserve large continuous chunks of GPU memory for each sequence, which wastes memory.
- PagedAttention is taken from the operating system. It divides the KV cache into small blocks, in the way an operating system divides memory into pages.

:::note Correction
The class says "page retention" and "VNLM" in the speech; the technique is PagedAttention and the serving system is vLLM.
:::

### CPU and NVMe offloading

- NVMe is non-volatile memory express, a high-speed technology for access to SSD storage.
- Sometimes the whole model, or its KV cache, cannot fit in GPU memory. Then some data is removed from the GPU and moved to CPU RAM.
- If even more storage is needed, data can be moved to NVMe.
- The storage hierarchy is GPU memory, then CPU RAM, then an NVMe SSD. That is what offloading is.

```mermaid
flowchart LR
  G["GPU memory<br/>fastest, smallest"] -->|"spill"| C["CPU RAM"]
  C -->|"spill more"| N["NVMe SSD<br/>slowest, largest"]
```

**Figure: data moves outward when the faster level is full.**

### Paged blocks against reserving ahead, and the anatomy of a streamed response

We give 12 requests random lengths, reserve 2,048 slots for each, and compare with allocating blocks of 16 tokens on demand. Then we add up the latency steps of a voice assistant and compare a mean with percentiles.

```python
import math

import numpy as np

rng = np.random.default_rng(3)
lengths = rng.integers(100, 1900, size=12)
max_len = 2048
block = 16

contiguous = len(lengths) * max_len
paged = sum(math.ceil(n / block) * block for n in lengths)
used = int(lengths.sum())
print("sequence lengths:", lengths.tolist())
print("tokens actually stored:", used)
print(f"reserved up front for {max_len} each: {contiguous} slots, wasted {1 - used / contiguous:.1%}")
print(f"paged in blocks of {block}: {paged} slots, wasted {1 - used / paged:.1%}")

per_token = 2 * 32 * 32 * 128 * 2
print("\nbytes per token of KV cache:", per_token)
print(f"one block of {block} tokens: {per_token * block / 1e6:.2f} MB")
print(f"memory reserved: {contiguous * per_token / 1e9:.2f} GB; paged: {paged * per_token / 1e9:.2f} GB")

stages = [("speech recognition", 300), ("retrieval", 150), ("LLM first token", 600),
          ("first audio", 200), ("network streaming", 100)]
running = 0
for name, ms in stages:
    running += ms
    print(f"{name:<20}{ms:>5} ms  running total {running:>5} ms")

latencies = np.concatenate([rng.normal(1350, 80, 980), rng.normal(4200, 300, 20)])
print("\nmean:", round(float(latencies.mean())), "ms")
print("P50:", round(float(np.percentile(latencies, 50))), "ms")
print("P99:", round(float(np.percentile(latencies, 99))), "ms")
```

```text
sequence lengths: [1560, 254, 422, 526, 426, 1542, 1664, 1147, 170, 269, 697, 879]
tokens actually stored: 9556
reserved up front for 2048 each: 24576 slots, wasted 61.1%
paged in blocks of 16: 9616 slots, wasted 0.6%

bytes per token of KV cache: 524288
one block of 16 tokens: 8.39 MB
memory reserved: 12.88 GB; paged: 5.04 GB
speech recognition    300 ms  running total   300 ms
retrieval             150 ms  running total   450 ms
LLM first token       600 ms  running total  1050 ms
first audio           200 ms  running total  1250 ms
network streaming     100 ms  running total  1350 ms

mean: 1409 ms
P50: 1356 ms
P99: 4110 ms
```

**Reading the output**

- The 12 sequences hold 9,556 tokens. Reserving 2,048 slots each takes 24,576 slots and wastes 61.1%. Blocks of 16 take 9,616 slots and waste 0.6%: only the last block of each sequence is partly empty.
- A token of KV cache for the 7B-shaped model is 524,288 bytes, so one 16-token block is 8.39 MB. Reserved ahead, the 12 requests hold 12.88 GB; paged, 5.04 GB.
- The five voice assistant steps add up to 1,350 ms, with the LLM first token step the largest at 600 ms. The percentile line is described in the next section.
- The class's numbers for waste are not measured here. Ours come from random lengths with a fixed seed, so they show the mechanism, not a benchmark.

**Line by line**

- `math.ceil(n / block) * block` is the slots a request takes when memory is handed out in whole blocks.
- `np.percentile(latencies, 99)` is the P99, the value that 99% of requests stay under.

## Latency of a streamed response

- Time to first token (TTFT): how long it takes before the first token of the response appears.
- Longer prompts mean a longer prefill. In prefill, all input tokens are processed in parallel.
- Report P50 and P99, not only the average.
  - P50 is the value that half of the requests stay under. P99 is the value 99% stay under.
  - In the program above, 20 of 1,000 requests are slow: the mean is 1,409 ms and P50 is 1,356 ms, but P99 is 4,110 ms. The average hides the slow ones.
- After prefill, decode produces 1 token per step, and the cached keys and values are reused. This is where KV cache management matters.
- Example, a voice assistant, step by step:
  - Speech recognition: 300 ms.
  - Retrieval of the content: 150 ms.
  - The LLM first token: 600 ms.
  - Text to voice, first audio: 200 ms.
  - Network streaming of the words as tokens: 100 ms.
  - Total: $300 + 150 + 600 + 200 + 100 = 1350$ ms.
- This is the anatomy of a streamed response. It is a toy example, not a definite one: it shows what contributes to the time before the first sound.

```mermaid
flowchart LR
  A["Speech recognition<br/>300 ms"] --> B["Retrieval<br/>150 ms"] --> C["LLM first token<br/>600 ms"] --> D["First audio<br/>200 ms"] --> E["Network streaming<br/>100 ms"]
```

**Figure: five steps add to 1,350 ms before the user hears the first word.**

:::note Correction
The spoken total in the class runs two numbers together ("1300 ... 350"); the sum is 1,350 ms.
:::

## Common mistakes

- **Thinking fewer bits always lose a lot of quality.** It feels right because the numbers are rougher. The class keeps high precision for training and lower precision for inference. Measure on your task before you choose, because the programs here measure rounding error, not accuracy.
- **One scale for everything.** It feels simplest. One outlier weight then stretches the scale so that ordinary weights round to 0 (the INT4 error went from 0.002806 to 0.016030 above). Share a scale among a small group.
- **Sizing a GPU from the weights alone.** The weights fit, so it feels done. The cache grows with tokens and users, and activations add 10 to 20%. Add all three.
- **Treating the KV cache as free.** It feels free because it saves computation. At 16 users and 2,048 tokens it is 17.18 GB, more than the 14 GB of weights. Include it in the plan.
- **Reserving the maximum length for every request.** It is easy to implement. It wasted 61.1% of slots above. Allocate in blocks.

## Practice questions

:::note Added for this site
The class had no quiz. These questions are written for this site.
:::

<details>
<summary><strong>Q1 (Easy).</strong> How much memory do the weights of a 13 billion parameter model need at 4 bytes, 2 bytes, 1 byte and half a byte?</summary>

Multiply 13 billion by the bytes: 52 GB, 26 GB, 13 GB and 6.5 GB. Memory is parameters times bytes per parameter, so halving the bytes halves the memory.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Which of query, key and value is stored in the KV cache, and why not the others?</summary>

- Keys and values are stored.
- The key and value of an earlier token do not change once computed.
- The query of the newest token is used once, to look at the cache, and is different for every new token, so there is nothing to reuse.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> A model has 24 layers, 16 heads of size 64, and stores the cache in 2 bytes. How large is the cache for 4,096 tokens and a batch of 2?</summary>

$2 \times 24 \times 16 \times 64 \times 4096 \times 2 \times 2 = 805\,306\,368$ bytes, about 0.81 GB. We computed it with the formula: two for keys and values, then layers, heads, head size, tokens, batch, bytes.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> A 7B model at 2 bytes runs on a 24 GB card with a cache of 4,096 tokens (32 layers, 32 heads of 128, 2 bytes). Does it fit at batch 1 and at batch 4, with activations at 10 to 20% of the weights?</summary>

- Weights are 14 GB.
- The cache is 2.15 GB at batch 1 and 8.59 GB at batch 4.
- Activations are 1.4 to 2.8 GB.
- Batch 1 totals 17.5 to 18.9 GB and fits.
- Batch 4 totals 24.0 to 25.4 GB and does not safely fit.
- The fix is to quantise the weights, store the cache in fewer bytes, or serve fewer users per card.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> In the voice assistant, a faster model brings the LLM first token step from 600 ms to 400 ms. What is the new total, and what does it say about where to look first?</summary>

$300 + 150 + 400 + 200 + 100 = 1150$ ms, down from 1,350 ms. The LLM step is the biggest single part, so it is the first place to look, but the other four steps still make 750 ms, so the model alone cannot fix the delay.

</details>

<details>
<summary><strong>Q6 (Stretch).</strong> Why does one very large weight make 4-bit quantisation worse for all the weights, and what lowers the damage?</summary>

- The scale is the largest weight divided by the largest integer (7 for 4 bits).
- A huge weight makes the scale huge, so ordinary small weights fall below half a step and round to 0.
- Above, one weight of 1.5 raised the INT4 error from 0.002806 to 0.016030.
- Giving each group of 64 weights its own scale limits the harm to one group and kept the error at 0.001998.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Twelve requests hold 9,556 tokens in total. How many slots does it take to reserve 2,048 per request, and how many with blocks of 16 (9,616 slots)? What waste does each give?</summary>

- Reserving takes $12 \times 2048 = 24\,576$ slots, and the waste is $1 - 9556/24576 = 61.1\%$.
- Blocks of 16 take 9,616 slots, waste $1 - 9556/9616 = 0.6\%$.
- The only loss is the unfilled end of each sequence's last block, at most 15 slots per request.
- A larger block wastes more at the end of each sequence but has fewer blocks to manage.

</details>

## Go deeper

- The class names FlashAttention 3, PagedAttention in vLLM and NVMe offloading as the next topics. They are not opened here.
- Programs for this chapter: floating point layouts and ranges, rounding with a scale, KV cache sizing, paged blocks against reserved space. All run offline.
- The class mentions a visual guide to quantisation and the course on large language models for generative AI as further reading. They were not opened for these notes.
- No outside source was opened for this chapter, so no source date applies.

## Check yourself

- I can compute the memory of a model from its parameter count and the bytes per weight.
- I can name the three parts of a floating point number and say what BF16 changes against FP16.
- I can quantise a short list of weights to 4-bit integers with a scale, by hand.
- I can say why only keys and values are cached, and write the KV cache formula.
- I can check whether a model fits a GPU using weights, cache and activations.
- I can explain what FlashAttention, PagedAttention and offloading each save, and what P50 and P99 add to an average.

## Where to go next

- **Next**: [Token economics and self-hosting](/docs/bits/conversational-ai/session-5/token-economics), for input, output and cached input prices, prompt caching, and API against self-hosting.
- **Related**: [Efficient models and tiering](/docs/bits/conversational-ai/session-5/efficient-models), for the quadratic cost of attention and the small-model cascade that this chapter's memory arithmetic supports.
