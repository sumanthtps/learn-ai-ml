---
id: bits-llm-s5-temperature
title: "Temperature and worked decoding examples"
sidebar_label: "5 · Temperature and examples"
sidebar_position: 5
slug: /bits/llm-for-gen-ai/session-5/temperature
description: "How temperature divides the logits inside softmax to sharpen or flatten the next-token distribution, how it combines with greedy, top-k and top-p, and the numerical examples checked by code."
tags: [bits, llm]
---

import BitsDecodingLab from '@site/src/components/viz/BitsDecodingLab';
import Infographic from '@site/src/components/Infographic';

:::note Source and status
- This chapter follows class meeting 5 (28 Nov 2026) and the lecture slides.
- The class covered temperature as a divisor of the logits and the hero and chest example for greedy, top-k and top-p.
- The temperature numerical examples on the slides were left for the next class, so they are marked "from the slides, not yet covered in class".
- The temperature example with three words is written for this site.
- All code was run with numpy 2.5.5.
- The lab `BitsDecodingLab` was built by another author in parallel and was not opened in a browser for this chapter.
:::

**In one line.** Temperature divides the model's raw scores before softmax, so a low value sharpens the distribution (more predictable text) and a high value flattens it (more varied text), and it works with any decoding method.

:::tip Before you start

- How softmax turns raw scores (logits) into probabilities ([The language-modelling head](/docs/bits/llm-for-gen-ai/session-2/lm-head-and-context-length)).
- Greedy, top-k and top-p, and what a window is ([Decoding: greedy, random, top-k and top-p](/docs/bits/llm-for-gen-ai/session-5/decoding)).

Reading time: about 30 minutes. After this chapter you can:

- compute softmax with a temperature by hand for a small list of logits;
- say what T = 1, T below 1 and T above 1 do, and when the order of operations matters;
- check a worked example against code and spot a number that does not reproduce.

:::

## In 30 seconds

- Think of a volume knob on how sure the model sounds.
- Turn the temperature down: the favourite gets even more of the probability, and the answer is nearly the same every time.
- Turn it up: the favourite loses some probability to the others, and the answers vary more.
- It is like a teacher marking on a curve. A low temperature rewards only the clear winner, and a high temperature makes the marks bunch together.
- It is not a decoding method. It only reshapes the list before a decoding method runs.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Logit | A raw score before softmax; it can be negative | 2.0 for `sunny` |
| Softmax | Turns scores into probabilities that add up to 1 | 0.665, 0.245, 0.090 |
| Temperature (T) | The number every logit is divided by before softmax | T = 0.5 or T = 1.5 |
| Sharper | One token holds more of the probability | 0.867 for the favourite |
| Flatter | The probabilities move closer to each other | 0.506 for the favourite |
| Renormalise | Divide the kept probabilities by their sum | 0.40 / 0.82 = 0.488 |
| Hyperparameter | A setting chosen when running the model | T, k, p |

## Big picture

```mermaid
flowchart LR
  A["Logits from the model"] --> B["Divide by T"]
  B --> C["Softmax"]
  C --> D["Cut: top-k or top-p"]
  D --> E["Renormalise"]
  E --> F["Sample one token"]
```

## The idea in plain words

- A decoding method chooses a token from a probability list.
- Temperature changes the list itself, before any decoding method looks at it.
- Softmax gives the probability of token $i$ from its logit $z_i$:

$$
p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}
$$

In words: divide every logit by T, then do the usual softmax.

- Temperature is not a decoding algorithm. It is a way of controlling the diversity through any decoding algorithm.
- It is a hyperparameter that modifies the probability distribution before a decoding strategy is applied.

## Worked example, step by step

- Three words follow "The weather today is".
- The model's logits are 2, 1 and 0.
- This example is written for this site.

:::note Added for this site
The three-word example below is not from the class. It is small enough to compute with a pencil.
:::

1. T = 1. Exponentiate: $e^2 = 7.389$, $e^1 = 2.718$, $e^0 = 1$. The sum is 11.107.
2. Divide: `sunny` 0.665, `cloudy` 0.245, `rainy` 0.090.
3. T = 2. Divide the logits by 2: 1, 0.5, 0. Exponentiate: 2.718, 1.649, 1. The sum is 5.367. The probabilities are 0.506, 0.307 and 0.186. The list is flatter.
4. T = 0.5. Divide the logits by 0.5: 4, 2, 0. Exponentiate: 54.6, 7.389, 1. The sum is 63.0. The probabilities are 0.867, 0.117 and 0.016. The list is sharper.
5. Apply top-p with p = 0.8. At T = 1 the running total is 0.665, 0.910, so two words stay. At T = 2 it is 0.506, 0.813, so two words stay. At T = 0.5 it is 0.867, so one word stays.

In words: the same logits give a near-certain favourite at a low temperature and a spread-out list at a high one.

## Temperature, step by step

- It is not a decoding algorithm. You can use temperature with any decoding algorithm. Greedy, top-k and top-p are the ones covered here, but research keeps producing new ones, and temperature works with those too.
- Where the probabilities come from: the final logits are generated, a softmax is applied, and probabilities result.
- Temperature divides the logits by T. In the softmax equation, the numerator is $e^{z/T}$ and each term in the denominator is also $e^{z/T}$. So the logits are modified, and then any decoding strategy is applied.
- That is the temperature value: it changes the probability distribution itself.

<Infographic src="/img/bits-llm/s5-temp-softmax-figure.png" alt="Two panels. (a) Logits u go through softmax to give probabilities y, each exp of a logit divided by Z. (b) The same logits go through softmax with temperature, each exp of the logit divided by tau, over Z computed with the same division." caption="Where to look: compare the two panels; the only change is the division by the temperature inside every exponential, including the sum Z." />

<Infographic src="/img/bits-llm/s5-temp-formula.png" alt="The temperature softmax formula P_i = e^(z_i / T) divided by the sum over j of e^(z_j / T), with labels for logits (raw predictions), temperature, and probabilities (normalised)." caption="Where to look: the arrow points at T in the numerator; the same T appears in every term of the denominator." />
- **T = 1.** Dividing by 1 changes nothing. The original distribution is unchanged.
- **T below 1** (a small number, less than one). Dividing makes the logits larger in size, so the distribution becomes sharper.
  - Sharper means the model becomes more confident.
  - The output is more deterministic and focused, similar to greedy search at low temperatures.
  - Low-temperature sampling gives minimal creativity.
- **T above 1.** Dividing makes the logits smaller in size, and the softmax probabilities become flatter.
  - Flatter means more creative or more varied output, more randomness, and potentially less coherent text.
  - High-temperature sampling gives high diversity, surprising word choices and more off-topic drift.
  - It flattens the word probability distribution instead of making it greedy.

<Infographic src="/img/bits-llm/s5-temp-distributions.png" alt="Three bar charts for 'Deep learning is very': at T = 0.2 powerful has 95% and the rest 0.0%; at T = 1.0 powerful 43%, good 37%, complex 15%, useful 3%, hard 1%; at T = 5.0 every word has 20%." caption="Where to look: left to right the bars go from one tall bar to equal bars; the middle chart is the unchanged distribution. Figure credited on the original slide to a Medium article on decoding algorithms." />

- So the knob works like this:
  - to be more creative, increase the temperature;
  - to be very restrictive, decrease the temperature.
- In combination with top-k, top-p, random or greedy, it controls how the output is generated.
- These four or five techniques make up decoding. One more decoding method, speculative decoding, comes later in the course.

:::note Correction
- It is tempting to say that a larger T "decreases the logit value".
- That holds for positive logits (2 becomes 1 when T = 2) but not for negative ones: -2 divided by 2 is -1, which is larger.
- What T changes is the **gaps** between logits: every gap shrinks when T is above 1 and grows when T is below 1.
- The probabilities depend only on the gaps.
- Greedy decoding is not affected by T at all, because the largest logit stays the largest.
:::

## Numerical examples

The hero and chest example gives the probability list after "The hero opened the chest and found": `gold` 40%, `a` 25%, `treasure` 15%, `an` 10%, `nothing` 5%, `magic` 3%, `his` 1.5%, `a dragon` 0.5%. The logits used in the lab and in the code are the natural logarithm of these probabilities.

**Example 1: renormalising after a cut (from the slides).** A distribution after "I took my dog...":

| Token | Original | Top-k = 3 kept | Renormalised | Top-p = 0.8 kept | Renormalised |
| --- | --- | --- | --- | --- | --- |
| for | 0.40 | 0.40 | 0.40 / 0.82 | 0.40 | 0.40 / 0.82 |
| to | 0.25 | 0.25 | 0.25 / 0.82 | 0.25 | 0.25 / 0.82 |
| with | 0.17 | 0.17 | 0.17 / 0.82 | 0.17 | 0.17 / 0.82 |
| and | 0.13 | | | | |
| by | 0.05 | | | | |

- Completions: "for a walk", "to the vet", "with me", "and my cat on vacation", "by the collar".
- The kept mass is 0.40 + 0.25 + 0.17 = 0.82, so each kept probability is divided by 0.82.
- Normalisation is mandatory any time you truncate a distribution, to keep the maths valid for sampling.
- Top-p with p = 0.8 keeps the same three words here, because the running total reaches 0.82, which is at least 0.8.

**Example 2: the hero and chest example (covered in class).**

1. Greedy search always picks the single word with the highest probability. No randomness. It picks `gold`, and the output is "The hero opened the chest and found gold."
2. Pure random sampling is the second method of the same example. It has no worked output in the material; chapter 4 runs it.
3. Top-k sampling with k = 3 keeps `gold` (40%), `a` (25%) and `treasure` (15%) as the window, and then samples randomly from them. It might pick `gold`, `a` or `treasure`. It will never pick `magic`.
4. Top-p (nucleus) sampling with p = 0.80 keeps the smallest set of words whose probabilities add up to at least 80%. Here 40 + 25 + 15 = 80%, so again these three words are the window, and anything may be picked from it.

**Example 5: sampling with high temperature (from the slides, not yet covered in class).**

- Temperature is a modifier used with top-k or top-p. A high T "flattens" the probabilities, making everything more equal.
- Original probabilities: `gold` 40% and `magic` 3%. The example gives logits 2.5 for `gold` and -1.1 for `magic`.
- At T = 1: the logits stay at 2.5 and -1.1, giving 40% and 3%.
- At T = 1.5: the logits become 2.5 / 1.5 = 1.67 and -1.1 / 1.5 = -0.73. It gives `gold` 20% (down from 40%) and `magic` 15% (up from 3%).

**Four further temperature examples (from the slides, not yet covered in class).** They carry only their titles in the extracted text, so no numbers can be quoted from them. The three-word worked example above stands in for them.

:::warning The temperature figures in example 5 do not reproduce
- I computed example 5 with the logits equal to ln of the original probabilities, over all eight words, and got different numbers from the example.
- At T = 1.5 `gold` falls from 40% to **30.8%** (not 20%) and `magic` rises from 3% to **5.5%** (not 15%).
- The direction is right (gold down, magic up) but the size is not.
- The two quoted logits 2.5 and -1.1 also do not give 40% and 3% on their own: as a two-word softmax they give 97.3% and 2.7% at T = 1.
- Treat the 20% and 15% as not verified.
- The code below prints every number used here.
:::

## Code you can run

The first block checks examples 1 and 5. It computes the temperature at four values with logits equal to the natural logarithm of the probabilities, then tests the two quoted logits.

```python
import numpy as np

words = ["gold", "a", "treasure", "an", "nothing", "magic", "his", "a dragon"]
probs = np.array([0.40, 0.25, 0.15, 0.10, 0.05, 0.03, 0.015, 0.005])
logits = np.log(probs)

def softmax(z, t=1.0):
    z = z / t
    e = np.exp(z - z.max())
    return e / e.sum()

print("logits are ln(p):", logits.round(3))
for t in (0.5, 1.0, 1.5, 2.0):
    p = softmax(logits, t)
    print("T =", t, "gold", round(float(p[0]), 3), "magic", round(float(p[5]), 3), "ratio", round(float(p[0] / p[5]), 2))

example1 = np.array([0.40, 0.25, 0.17, 0.13, 0.05])
kept = example1[:3]
print("example 1: kept mass", round(float(kept.sum()), 2), "renormalised", (kept / kept.sum()).round(4))

pair = np.array([2.5, -1.1])
print("example 5 logits 2.5 and -1.1 as a two-word softmax, T=1  :", softmax(pair, 1.0).round(4))
print("example 5 logits 2.5 and -1.1 as a two-word softmax, T=1.5:", softmax(pair, 1.5).round(4))
print("example 5 logits: gold/magic ratio at T=1 and T=1.5:", round(float(np.exp(3.6)), 1), round(float(np.exp(3.6 / 1.5)), 1))
print("example 5 percentages: ratio 40/3 and 20/15:", round(40 / 3, 2), round(20 / 15, 2))
print("magic at T=1.5 over all 8 words:", round(float(softmax(logits, 1.5)[5]), 4))
print("gold at T=1.5 over all 8 words :", round(float(softmax(logits, 1.5)[0]), 4))
print("sum of all probabilities at T=1.5:", round(float(softmax(logits, 1.5).sum()), 4))
```

Expected output:

```text
logits are ln(p): [-0.916 -1.386 -1.897 -2.303 -2.996 -3.507 -4.2   -5.298]
T = 0.5 gold 0.619 magic 0.003 ratio 177.78
T = 1.0 gold 0.4 magic 0.03 ratio 13.33
T = 1.5 gold 0.308 magic 0.055 ratio 5.62
T = 2.0 gold 0.261 magic 0.071 ratio 3.65
example 1: kept mass 0.82 renormalised [0.4878 0.3049 0.2073]
example 5 logits 2.5 and -1.1 as a two-word softmax, T=1  : [0.9734 0.0266]
example 5 logits 2.5 and -1.1 as a two-word softmax, T=1.5: [0.9168 0.0832]
example 5 logits: gold/magic ratio at T=1 and T=1.5: 36.6 11.0
example 5 percentages: ratio 40/3 and 20/15: 13.33 1.33
magic at T=1.5 over all 8 words: 0.0549
gold at T=1.5 over all 8 words : 0.3085
sum of all probabilities at T=1.5: 1.0
```

**Reading the output**

- At T = 1 the softmax of ln(p) gives back the original probabilities: `gold` 0.4 and `magic` 0.03. That is the check that ln(p) is a valid choice of logits.
- At T = 1.5 `gold` is 0.308 and `magic` is 0.055. The ratio of gold to magic falls from 13.33 to 5.62.
- At T = 0.5 the favourite takes 0.619 and `magic` almost vanishes (0.003). At T = 2.0 the list is flatter still (0.261 and 0.071).
- Example 1: the kept mass is 0.82 and the renormalised values are 0.4878, 0.3049 and 0.2073. Rounded to three places they are 0.488, 0.305 and 0.207, which sum to 1. The example shows 0.487, 0.304 and 0.207, which is truncation rather than rounding, and the sum is 0.998.
- The example's percentages would need `gold` to be only 1.33 times as likely as `magic` at T = 1.5. No division of logits by 1.5 produces that from a starting ratio of 13.33 (you get 5.62) or from its own logit gap (ratio 11.0).
- Why: for logits equal to ln(p), softmax at T gives probabilities proportional to $p^{1/T}$. At T = 1.5 that is $p^{0.667}$, so the ratio becomes $13.33^{0.667} = 5.62$.

**Line by line**

- `z - z.max()` inside `softmax` keeps the exponent from overflowing; it does not change the result.
- `softmax(pair, 1.5)` treats the two quoted logits as if they were the only two words. That is a test, not the real example, which has eight words.
- `np.exp(3.6)` is the ratio $e^{2.5 - (-1.1)}$ between the two example 5 logits.

The second block shows the order of operations. It repeats the three-word example and tests whether the temperature goes before or after the cut.

```python
import numpy as np

def softmax(z, t=1.0):
    z = np.asarray(z, dtype=float) / t
    e = np.exp(z - z.max())
    return e / e.sum()

def top_p(p, thr):
    order = np.argsort(-p)
    cum = np.cumsum(p[order])
    n = int(np.searchsorted(cum, thr - 1e-12) + 1)
    out = np.zeros_like(p)
    out[order[:n]] = p[order[:n]]
    return out / out.sum()

def top_k(p, k):
    out = np.zeros_like(p)
    idx = np.argsort(-p)[:k]
    out[idx] = p[idx]
    return out / out.sum()

words = ["sunny", "cloudy", "rainy"]
logits = [2.0, 1.0, 0.0]
for t in (0.5, 1.0, 2.0):
    p = softmax(logits, t)
    print("T =", t, dict(zip(words, [round(float(x), 3) for x in p])), "top-p 0.8 keeps", int((top_p(p, 0.8) > 0).sum()))

lp = np.log(np.array([0.40, 0.25, 0.15, 0.10, 0.05, 0.03, 0.015, 0.005]))
for t in (0.5, 1.0, 1.5):
    after = top_k(softmax(lp, t), 3)[:3]
    kept_first = softmax(lp[:3], t)
    print("T =", t, "T then top-k 3:", after.round(4), "top-k 3 then T:", kept_first.round(4))

for t in (0.5, 1.0, 1.5):
    t_first = top_p(softmax(lp, t), 0.8)
    p_first = softmax(lp[:3], t)
    print("T =", t, "T then top-p 0.8 keeps", int((t_first > 0).sum()), t_first[:4].round(4),
          "| top-p 0.8 then T keeps 3", p_first.round(4))
for p_thr in (0.8, 0.9):
    print("top-p", p_thr, "at T=1:", top_p(softmax(lp, 1.0), p_thr)[:5].round(4))
```

Expected output:

```text
T = 0.5 {'sunny': 0.867, 'cloudy': 0.117, 'rainy': 0.016} top-p 0.8 keeps 1
T = 1.0 {'sunny': 0.665, 'cloudy': 0.245, 'rainy': 0.09} top-p 0.8 keeps 2
T = 2.0 {'sunny': 0.506, 'cloudy': 0.307, 'rainy': 0.186} top-p 0.8 keeps 2
T = 0.5 T then top-k 3: [0.6531 0.2551 0.0918] top-k 3 then T: [0.6531 0.2551 0.0918]
T = 1.0 T then top-k 3: [0.5    0.3125 0.1875] top-k 3 then T: [0.5    0.3125 0.1875]
T = 1.5 T then top-k 3: [0.4442 0.3247 0.231 ] top-k 3 then T: [0.4442 0.3247 0.231 ]
T = 0.5 T then top-p 0.8 keeps 2 [0.7191 0.2809 0.     0.    ] | top-p 0.8 then T keeps 3 [0.6531 0.2551 0.0918]
T = 1.0 T then top-p 0.8 keeps 3 [0.5    0.3125 0.1875 0.    ] | top-p 0.8 then T keeps 3 [0.5    0.3125 0.1875]
T = 1.5 T then top-p 0.8 keeps 4 [0.3777 0.2761 0.1964 0.1499] | top-p 0.8 then T keeps 3 [0.4442 0.3247 0.231 ]
top-p 0.8 at T=1: [0.5    0.3125 0.1875 0.     0.    ]
top-p 0.9 at T=1: [0.4444 0.2778 0.1667 0.1111 0.    ]
```

**Reading the output**

- The first three rows match the hand numbers of the worked example: 0.665, 0.245, 0.090 at T = 1; 0.506, 0.307, 0.186 at T = 2; 0.867, 0.117, 0.016 at T = 0.5.
- Top-k gives the same answer in either order. Temperature does not change which tokens rank highest, so the top three are the same words, and the renormalised softmax over their logits equals the softmax over all words followed by the cut and rescale.
- Top-p does not. At T = 1.5 the temperature-first order keeps four words (running total reaches 0.8 only at the fourth), at T = 0.5 it keeps two. The cut-first order always keeps the three words picked at T = 1.
- The usual order is temperature first, then the cut, then renormalise, then sample. That is the order the lab uses.
- A wrong order gives a wrong window: top-p with p = 0.8 at T = 0.5 should keep `gold` and `a` (0.7191 and 0.2809), and cut-first would hand back three words.

**Line by line**

- `softmax(lp[:3], t)` is "cut first, then temperature": a softmax over only the three kept logits, which also renormalises.
- `thr - 1e-12` guards against floating-point rounding when a running total lands exactly on p.
- `top_p(p, thr)` returns zeros for dropped words and renormalised values for the kept ones, in the original word order.

## Lab

- The same lab as chapter 4.
- Now use the Temperature slider.
- The bars are redrawn after the division by T, then the cut, then the renormalisation.

<BitsDecodingLab />

**What each control does**

- **Method**: greedy, random, top-k or top-p.
- **k** and **p**: the cut for top-k and top-p.
- **Temperature**: the divisor for the logits (0.2 to 2.0, default 1.0). The logits are ln of the probabilities.
- **Sample**: draws one word with a seeded generator and animates it.
- **Draw 1000**: draws 1000 times and shows the frequencies. Expect them to be near the displayed probabilities, not exactly equal.
- **Reset**: clears the draws.

**Try it yourself**

1. Set the method to random and Temperature to 1.5. `gold` shows 0.308 and `magic` shows 0.055, against 0.40 and 0.03 at T = 1. These are the numbers from the code, not the 20% and 15% of example 5.
2. Set the method to top-p with p = 0.80. At T = 0.5 the window is two words, `gold` 0.7191 and `a` 0.2809. At T = 1.5 the window is four words: 0.3777, 0.2761, 0.1964 and 0.1499. The window grows with T because a flatter list needs more words to reach 0.80.
3. Set the method to top-k with k = 3. At T = 1 the window shows 0.5, 0.3125 and 0.1875. At T = 1.5 it shows 0.4442, 0.3247 and 0.2310. The same three words stay, but their shares move closer together. Then pick greedy and move T: the answer stays `gold`.

## Common mistakes

1. **Treating temperature as a decoding method.**
   - It feels right because it appears in the same menu as top-k and top-p.
   - Instead: it reshapes the distribution first, and any decoding method then runs on the result.
2. **Setting T = 0 and expecting a normal result.**
   - It feels right because "zero creativity" sounds like a valid setting.
   - Instead: dividing by 0 is undefined. Libraries usually switch to greedy at T = 0, or reject it. In the lab the smallest value is 0.2.
3. **Expecting temperature to change greedy output.**
   - It feels right because T "makes the model more or less random".
   - Instead: greedy takes the largest logit, and dividing every logit by the same positive number keeps the largest one largest.
4. **Cutting first and applying temperature afterwards.**
   - It feels right when a cut is seen as "the real decoding".
   - Instead: with top-k the order does not matter, but with top-p it does. Apply temperature before the cut.
5. **Copying a worked example without checking it.**
   - It feels right because the example is printed in a trusted deck.
   - Instead: recompute it. Example 5 above does not reproduce.

## Practice questions

:::note Added for this site
These questions are written for this site. They are not from the class.
:::

<details>
<summary><strong>Q1 (Easy).</strong> What does T = 1 do to the distribution?</summary>

Nothing. Dividing every logit by 1 leaves the logits, and therefore the probabilities, unchanged.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Does a higher temperature make output more or less varied, and why?</summary>

More varied. Dividing by a number above 1 shrinks the gaps between logits, so the probabilities move closer together and less likely words get picked more often.

</details>

<details>
<summary><strong>Q3 (Easy).</strong> In example 1 the top three words hold 0.82 of the probability. What is the renormalised probability of `for`?</summary>

0.40 / 0.82 = 0.4878, which is 0.488 to three places.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> With logits 2, 1, 0 and T = 2, what are the three probabilities?</summary>

- The logits become 1, 0.5, 0.
- Their exponentials are 2.718, 1.649 and 1, and the sum is 5.367.
- The probabilities are 0.506, 0.307 and 0.186.

</details>

<details>
<summary><strong>Q5 (Medium).</strong> Why does temperature not change what greedy decoding picks?</summary>

Greedy picks the largest logit. Dividing all logits by the same positive T keeps their order, so the largest stays the largest.

</details>

<details>
<summary><strong>Q6 (Medium).</strong> Top-p with p = 0.8 is applied to the hero and chest distribution at T = 0.5 and at T = 1.5. How many words stay at each, and why do they differ?</summary>

- Two words stay at T = 0.5 (0.7191 and 0.2809) and four stay at T = 1.5.
- A low temperature gives the favourite most of the mass, so the running total reaches 0.8 sooner.
- A high temperature spreads the mass, so more words are needed.

</details>

<details>
<summary><strong>Q7 (Stretch).</strong> Show that, for logits equal to ln(p), softmax at temperature T gives probabilities proportional to p raised to the power 1 / T. Use it to check gold against magic at T = 1.5.</summary>

- $e^{\ln(p)/T} = p^{1/T}$, so each probability is $p_i^{1/T}$ divided by the sum of those.
- The ratio of two words is the ratio of the original probabilities raised to 1 / T.
- For gold and magic that is $(0.40 / 0.03)^{1/1.5} = 13.33^{0.667} = 5.62$, matching the code.
- The example's 20% against 15% is a ratio of 1.33 and cannot come from this rule.

</details>

<details>
<summary><strong>Q8 (Stretch).</strong> For which of top-k and top-p does the order "temperature then cut" differ from "cut then temperature", and why?</summary>

- Top-p only.
- Temperature does not change the ranking, so top-k keeps the same words in both orders, and the renormalised softmax over their logits is the same.
- Top-p picks its window by a running total of probabilities, and the probabilities themselves change with T, so the window can change size.

</details>

## Go deeper

- Holtzman, Buys, Du, Forbes and Choi, "The Curious Case of Neural Text Degeneration", arXiv:1904.09751 (v2, 14 February 2020), opened 28 Nov 2026. The paper that introduced nucleus sampling and compares it with temperature-based sampling.
- Jurafsky and Martin, "Speech and Language Processing", third edition draft, chapters 7 and 8.6: listed as reading for this topic. Not opened for this chapter.
- Fast Transformer Decoding: One Write-Head is All You Need: listed as a reference for the next topic on efficient inference. Not opened for this chapter.

## Check yourself

- I can write the softmax with a temperature and compute it by hand for three logits.
- I can say what T = 1, T below 1 and T above 1 do to the distribution.
- I can explain why temperature works with greedy, top-k and top-p, and why greedy is unaffected by it.
- I can renormalise a truncated distribution by dividing by the kept mass.
- I can say in which order to apply temperature and the cut, and name the method where the order matters.
- I can recompute a worked example in code and report honestly when a number does not match.

## Where to go next

- Next: the next class covers the KV cache, serving and inference optimisation. There is no recording or chapter for it yet.
- Related: [Decoding: greedy, random, top-k and top-p](/docs/bits/llm-for-gen-ai/session-5/decoding), where the cut itself is built.
- Related: [Autoregressive generation and prompt templates](/docs/bits/llm-for-gen-ai/session-5/autoregressive-generation), where these choices repeat once per generated token.
