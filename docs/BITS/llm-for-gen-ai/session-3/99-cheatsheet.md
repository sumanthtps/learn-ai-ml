---
id: bits-llm-s3-cheatsheet
title: "Session 3 cheatsheet: fine-tuning, instruction data, PEFT and LoRA"
sidebar_label: "Cheatsheet"
sidebar_position: 99
slug: /bits/llm-for-gen-ai/session-3/cheatsheet
description: "Full revision sheet for session 3: the types of fine-tuning and in-context learning, instruction data, PEFT and adapters, and LoRA. QLoRA, quantisation and model merging continue in session 4."
tags: [bits, cheatsheet]
---

**In one line.** A base model only continues text; fine-tuning changes its weights so it follows instructions, PEFT and LoRA make that cheap by training a small part. QLoRA, quantisation and model merging continue in [session 4](/docs/bits/llm-for-gen-ai/session-4/qlora-and-model-merging).

## The session on one page

```mermaid
flowchart LR
  T["1 Types<br/>CPT, full, PEFT, SFT, IFT, ICL"] --> I["2 Instruction data<br/>JSONL, templates, loss mask"]
  I --> P["3 PEFT and adapters<br/>addition, selective, reparam"]
  P --> L["4 LoRA<br/>h = Wx + scale x BAx"]
```

## Chapter 1: Types of fine-tuning and in-context learning

**Point.** Pre-training gives a base model that continues text; fine-tuning changes weights so it answers; in-context learning gets part of the way with examples in the prompt and no weight change.

- In 30 seconds: an employee who read every book but never got a task reads "What is the capital of France?" as a quiz line and continues with "What is the capital of Germany?"; training on solved tasks is fine-tuning; two or three solved examples in the prompt is in-context learning (works for that request, must be shown again next time).
- Words: base model, instruct model, continued pre-training (CPT), full fine-tuning, PEFT, SFT, IFT, in-context learning (ICL), zero-shot, one-shot, few-shot.
- Base examples: Meta-Llama-3.1-8B, Qwen3-8B-Base, GPT-2. Instruct example: Meta-Llama-3.1-8B-Instruct.
- Why a base model continues instead of answering:
  - it is not trained to answer;
  - it predicts the next token, and in its text a question is followed by similar questions;
  - "mimic" is loose; the precise reason is the objective, next-token prediction only;
  - expected "The capital of France is Paris."; observed "What is the capital of Germany? What is the capital of Italy?";
  - try an older model (GPT-2 or a base Llama 3.1 8B), because recent recipes changed; wherever a model is labelled base, the behaviour shows.
- A pre-trained model on its own is not very useful; the important step after pre-training is fine-tuning; in between sits SFT or IFT; then task-specific fine-tuning for a downstream task.
- Pipeline: pre-training data, architecture design (layers, attention mechanism, number of heads, fully connected layer), training on the pre-training data, pre-trained model, fine-tuning data (generally supervised), fine-tuned language model. The picture stack: random initialised, pre-trained, instruction tuned, aligned.
- Roadmap of the module: fine-tuning and instruction fine-tuning; PEFT; LoRA and QLoRA (the two popular ones in production, though papers show many variants); model merging.
- Worked toy (last three tokens, five web-like lines):
  - base: after "of france ?" the next token is "what" twice, $P(\text{what}) = 2 / 2 = 1.0$;
  - fine-tune on three solved pairs repeated 20 times (60 sequences): "the" follows 20 times;
  - counts "what" 2, "the" 20, total 22; $P(\text{the}) = 20 / 22 = 0.909$, $P(\text{what}) = 2 / 22 = 0.091$;
  - fine-tuning does not add knowledge of France; it changes which continuation is most likely;
  - the sampled answer began right but wrote "japan is tokyo" (a three-word memory cannot tell France from Japan): fine-tuning moved the probability, it did not make the toy correct.
- Fine-tuning map (first three: which weights change; last three: what the data looks like):
  - continued pre-training: all weights, new unlabelled text, same objective (MLM or CLM), still pre-training, no supervised data; example BioBERT (BERT checkpoints, raw biology documents); needs no labelling; one assignment and the first lab session use Hugging Face libraries for it;
  - full fine-tuning: update all weights; in most literature fine-tuning means SFT though it can be unsupervised; example Qwen/Qwen2.5-0.5B; even in CPT all parameters are updated;
  - PEFT: only a few parameters updated; the Llama family has many adaptations; chapters 3 and 4;
  - SFT: training on labelled input and output examples; all fine-tuning today is supervised; example Llama 2-Chat (chat application on the Llama 2 base with supervised conversational data);
  - IFT: instruction dataset that trains the model to follow instructions; Jurafsky and Martin define IFT as SFT; today all SFT is at least IFT; example Llama 3.1 Instruct; run Llama 3.1 and Llama 3.1 Instruct on the same prompts and compare (useful for the assignment inference tasks);
  - MLM fine-tuning: less popular, adapts BERT-style encoder models to a new domain (example DistilBERT), pre-training objective still masked language modelling; still supervised when the task data are labelled.
- Correction: CPT is self-supervised, not unsupervised; the text supplies its own targets; "without labels" means no human annotated it.
- Questions:
  - IFT does not extend the context length; its objective is following instructions; context length is a pre-training matter (long-context stage);
  - CPT is self-supervised.
- In-context learning:
  - introduced briefly earlier; few-shot learning arrived because of it; GPT-3 was the first model to show a language model doing tasks beyond what it was trained on;
  - zero-shot: task description, then the word to translate; one-shot: one example pair; few-shot: a few examples;
  - with an instruction-following model, write the instruction and a few examples and it produces the output by ICL;
  - not fine-tuning: no parameter changes (how you talk to Gemini or ChatGPT with a few examples);
  - limit: examples are part of the context and forgotten on the next call, so they are written again and use input context again; in agentic systems with many LLM calls they go in every call; "examples use context on every call and nothing persists in the weights" is the case for fine-tuning.
- GPT-3 chart: 175B (blue), 13B, 1.3B; x axis number of examples in context; solid line natural-language prompt, dashed no prompt; accuracy grows with examples; with many examples the lines meet; a model reaches much higher accuracy on an untrained task with a few examples in the prompt.
  - Correction (read by eye, approximate): 175B starts near 8 per cent with a prompt and no examples, about 46 per cent with one example and a prompt (about 26 per cent without), near 65 per cent with many; 13B ends near 25 per cent; 1.3B near 4 per cent; task not named; model size matters more than the prompt.
- Parameter counts (GPT-2 style, 4 layers, width 128, vocabulary 1000):
  - LoRA r = 4 on the attention input matrix (128 to 384): $128 \times 4 = 512$ and $4 \times 384 = 1\,536$, 2,048 per layer, 4 layers 8,192;
  - final layer norm weight and bias 128 each = 256;
  - full fine-tuning and CPT 937,728 (100.0%); final norm only 256 (0.027%); LoRA $r = 4$ trains 8,192 of 945,920 (0.87%).
- ICL cost (words, a stand-in for tokens): zero-shot 6 words per call, 6,000 over 1,000 calls; one-shot 12, 12,000; few-shot (3) 21, 21,000; parameters changed 0.

## Chapter 2: Instruction fine-tuning

**Point.** Train on many (instruction, input, output) records so a question is followed by an answer; the real work is building the dataset, and the loss is scored on the response only.

- In 30 seconds: a call-centre trainee learns from solved cases, not more manuals; each case has an instruction, sometimes an input, and the correct output; datasets are written by hand, converted from old datasets, or written by a stronger model and then checked.
- Words: instruction, input (may be empty), output, schema, JSONL, chat or instruction template, template conversion, synthetic data, seed task, loss mask.
- Why: ask a base model "What is 1 + 1?"; expected 2, observed more quiz lines (next-token prediction); desired behaviour is instruction following; create a fine-tuning dataset of instructions and outputs.
- Record parts: instruction (task), input (material, may be empty), output (wanted answer). After enough records the model handles unseen instructions that look like the training ones.
- Two records from one dataset: question answering (instruction "What are large language models?", output an answer, no input); sentiment analysis (instruction "Rate this review", input "This was a horrible place to eat!", output "This is a negative review.").
- Every task needs its own instruction data; sentiment analysis is classification, not generation, but a generative model can do classical NLP tasks; other choices are classical ML, deep learning, an encoder model, or a fine-tuned LLM, decided by what fits your use case.
- Are ChatGPT and Gemini tuned on every task? They do many things and answer quality varies with the model type; providers publish capabilities, not training tasks; OpenAI, Anthropic and Google do not publish training details because they sell a service; for how models are trained, read the Llama 3 and Qwen3 technical reports.
  - Added note: closed weights cannot be fine-tuned by you; some providers offer hosted fine-tuning with their own rules.
- Four ways to build the dataset:
  - human authoring (slow): Databricks Dolly-15K, 15,000 examples;
  - template conversion (script over existing labelled data): FLAN, from NLP datasets such as SQuAD;
  - synthetic generation (stronger teacher such as Llama 3.1 405B or GPT-4 writes instructions, answers or both): Alpaca, 52K examples from text-davinci-003, publicly available;
  - hybrid (small gold set, synthetic expansion, validation and filtering): Self-Instruct, 175 seed tasks to 52K; both a paper and a dataset.
  - once an LLM creates data you must filter or validate it.
- Storage: IFT data is commonly JSONL, one record per line, loaded with `load_dataset("json", ...)`; JSON and JSONL both exist, JSONL is more popular; many Hugging Face datasets come that way; the assignment is to pick a raw dataset and pre-process it.
- SQuAD 2.0 conversion (context, question, answer; raw data):
  1. one common instruction: "Answer the question using only the information in the context. If the answer is not present, say 'The answer is not present in the provided context.'";
  2. context and question go in the input;
  3. output is the actual answer; for an unanswerable question the fixed "not present" sentence;
  4. add task type and source dataset as two more fields; any NLP dataset can be converted this way.
  - raw record: context "The Eiffel Tower is located in Paris, France. It was constructed between 1887 and 1889. It stands 330 metres tall.", question "When was the Eiffel Tower built?", answer "between 1887 and 1889".
  - stored record: standard JSON, model-agnostic, never changes; rendering is model-specific (Mistral Instruct uses start and end tags, not JSON).
  - Warning: Mistral tags follow the course slide; exact tags and spaces differ between versions; the tokeniser's chat template on the model card is the reference.
- Self-Instruct (semi-automated, instructional signals from the model itself, base model GPT-3):
  - given 175 seed tasks, each one instruction and one instance;
  - objective: generate new instructions, examples for each, and classify whether the instruction is a classification task;
  - step 1 instruction generation (LLM call), e.g. "Give me a quote from a famous person on this topic.";
  - step 2 task identification: classification or not (the quote task is not);
  - step 3 instance generation: non-classification is input-first (instruction, then input "the importance of being honest", then the generated quote); classification (e.g. "Find out if the given text is in favour of or against abortion") is output-first: class label first, then a fitting input; instruction, input, output come from multiple LLM calls;
  - step 4 filtering; good ones return to the task pool;
  - automated; the pool was created by humans, the LLM creates more synthetic data; validation by script or pipeline is a separate topic.
  - Correction: the talk calls step 2 a simple ML classifier; the picture marks it with an LM icon, so it may be the language model with a few examples; the paper was not opened.
- How does zero-shot help if nothing is trained? Not training; it works because the model was trained to follow instructions; an instruction is often enough, one or two examples can help; an emergent capability, unpredictable, found by experiment; not always good; try zero-shot, one-shot, two-shot (more in the prompting module).
- Why does a base model generate new questions?
  - next-token prediction; the corpus has questions followed by questions; a probability, not a fixed outcome; use an older model such as GPT-2 to see it; recent models mostly publish extended pre-trained or fine-tuned versions unless "base" and "instruct" are separate variants;
  - not because of too little data;
  - pre-training turns raw data into tokens and keeps no "this is a question, this is the answer" boundary; a Q and A dataset is also running text.
- IFT is one type of SFT (Jurafsky and Martin); "nowadays SFT is IFT"; published models are generally instruction-tuned.
- Data annealing is not post-training: a stage of pre-training, generally third and last (Llama 3); can be borrowed in fine-tuning for the data mixture but generally not used, as fine-tuning data is already labelled.
- Several rounds are allowed: first outputs of a bigger model, then a very small golden dataset; Llama 3 used an LLM as a judge for filtering; synthetic data creation can be borrowed.
- Ideal data size: no rule of thumb; not very small compared with the base model; watch overfitting; that is why nobody does full fine-tuning nowadays, it is always PEFT.
- Why this leads to PEFT: annotation was expensive, now a powerful LLM writes synthetic data cheaply; the problem is infrastructure: full fine-tuning updates the whole model over several epochs (3, 5 or 8 billion up to GPT-3 with 175 billion parameters), so you must invest in GPUs.
- Worked loss mask ("2+2", "4"):
  - prompt `Q:2+2`, newline, `A:` is 8 characters; answer `4` plus a full stop is 2; sequence 10 tokens;
  - 8 prompt tokens marked ignore, 2 answer tokens are targets; loss averages over 2, not 10;
  - why: the model should learn to produce answers, not questions.
- Dataset growth: $52\,000 / 175 = 297.1$, each seed fed about 297 final examples; Alpaca's 52K from one stronger model with no human-authored records.
- Code results:
  - one JSONL line 478 characters, 0 newlines inside; round trip equal; Mistral template 389 characters, Alpaca-style 411; keys `input, instruction, output, source_dataset, task_type`;
  - conversion: 3 records, 3 lines; unanswerable 1 of 3; instruction identical in all; answers read "Between 1887 and 1889." (script only capitalises the span);
  - training: 10 tokens, 2 scored; loss before 2.996, answer `'::::'`; after 200 passes loss 0.006, "2+2" gives `'4.42'` (no stop token trained), held-out "7+1" gives `'2...'` (correct '8.'), held-out loss 7.642: six pairs were memorised, a tiny dataset overfits.

## Chapter 3: Parameter-efficient fine-tuning and adapters

**Point.** Freeze the big model and train a small set of extra or chosen parameters; the bottleneck adapter shows how.

- In 30 seconds: a restaurant's huge recipe book; do not reprint it for every customer, clip a small card in the right pages; one card per customer is cheap to store and train; the adapter is a tiny two-layer network clipped into every transformer block.
- Words: PEFT, addition, selective tuning, reparameterisation, adapter, bottleneck, frozen, residual (skip) connection, open-weight model.
- Why full fine-tuning is infeasible:
  - a fine-tuned model is the same size as the original; Llama 3 405B means fine-tuning 405 billion parameters;
  - "GPUs don't grow on trees": infeasible on consumer hardware as models grow;
  - second cost: storing and deploying a separate fine-tuned model per downstream task, each as big as the pre-trained model;
  - two bills: training (weights, gradients, optimiser state in GPU memory) and serving (ten tasks, ten full copies);
  - PEFT: keep pre-trained weights frozen, train a small set, store as a small file next to one shared copy.
- PEFT adapts a large pre-trained model by tuning only a small subset of parameters; common and popular ones are the focus.
- Three families (picture: blue frozen, orange trained):
  - addition: add trainable modules (prompt tuning, prefix tuning, adapters); only a few added parameters are fine-tuned;
  - selective tuning: pick a few existing parameters (layer freezing, BitFit = train only bias terms, diff pruning = learn a sparse difference from pre-trained weights);
  - reparameterisation: learn efficient update forms (LoRA).
- Overall picture: unlabelled corpus, pre-training, pre-trained model; conventional fine-tuning takes a smaller target dataset and gives a full-size fine-tuned model; PEFT takes a smaller supervised dataset and updates only a small set of new parameters; many techniques, even LoRA has many variants; the basic concept is covered.
- Must PEFT always add parameters? No; selective tuning trains existing parameters; LoRA does it very differently.
- Can any model be fine-tuned? No; closed models cannot, only open-weight models whose weights are released; a hosted frontier model is a service you call.
- Adapter inside a transformer block:
  - regular block: multi-head self-attention, fully connected layer, skip connection, layer norm, more fully connected layers, skip connection, layer norm;
  - adapters are added into this block; only adapters are trained;
  - an adapter sits after the fully connected layer in each of the two sublayers, inside the skip connection; many adapter architectures are possible;
  - the transformer's own fully connected layer is untouched; the adapter is an additional module with its own layers.
- Bottleneck adapter:
  - also called a bottleneck layer; a smaller set of parameters learns the fine-tuning patterns;
  - down projection (fully connected), nonlinear activation (e.g. ReLU, any works), up projection; in effect an MLP (one hidden layer);
  - input 1,024 nodes, bottleneck 24, back to 1,024; matrices $1024 \times 24$ and $24 \times 1024$;
  - 49,152 updated against 1,048,576 without the adapter;
  - residual connection (standard skip connection); LoRA uses this adapter concept, hence "LoRA adapters"; LoRA-based fine-tuning performs on par with full fine-tuning (course claim, not tested);
  - adapter does not change any parameter of the traditional transformer (frozen); only the red part is fine-tuned.
  - 24 is an example; the width is a design choice that depends on model and task; wider means more parameters and room, narrower fewer.
  - The activation is applied in the middle, but the bottleneck is the narrow layer of 24 nodes; neural-network language: MLP; matrix language: down then up projection.
  - Correction: "40,29,152" and "104 into 1024" are speech-recognition errors for 49,152 and $1024 \times 1024$; biases add $24 + 1024 = 1048$, giving 50,200.
  - Added note: the up projection can start at zero so the block starts as an exact copy of the pre-trained model.
- Worked count (1,024 by 1,024 layer, bottleneck 24):
  1. layer $1024 \times 1024 = 1\,048\,576$;
  2. down $1024 \times 24 = 24\,576$;
  3. ReLU, no parameters;
  4. up $24 \times 1024 = 24\,576$;
  5. total 49,152;
  6. $49\,152 / 1\,048\,576 = 0.0469$, about 4.7%, or 21.3 times fewer.
- Worked residual: $x = (1, 2, 3, 4)$, adapter gives $(2, -2, 1, 0)$, output $= (3, 0, 4, 4)$; if the adapter is all zeros the output is $(1, 2, 3, 4)$.
- Code results:
  - width table (parameters, share of one layer): $m = 4$: 8,192, 0.78%; $m = 8$: 16,384, 1.56%; $m = 24$: 49,152, 4.69%; $m = 64$: 131,072, 12.50%; $m = 256$: 524,288, 50.00%; $m = 512$: 1,048,576, 100.00% (no saving);
  - with biases 50,200; zero up projection gives output equal to input (True);
  - small transformer, 4 blocks, 2 adapters each, $d = 64$, $m = 8$: 8,768 trainable of 208,704 (4.20%); each adapter $64 \times 8 + 8 + 8 \times 64 + 64 = 1\,096$; loss 2.0469 to 1.4489; frozen backbone unchanged True; mean output change 0.8576;
  - family counts on GPT-2 style model (136,192 parameters): biases only 1,472 (1.08%); last block only 49,984 (36.70%); LoRA $r = 4$ on `c_attn` 2,048 of 138,240 (1.48%); addition (2 adapters per block, $m = 8$) $2 \times 2 \times (2 \times 64 \times 8 + 8 + 64) = 4\,384$, total 140,576 (3.12%).
  - Warning: nothing was trained on a real task; parameter count is not quality.

## Chapter 4: LoRA

**Point.** Freeze $W$ and learn its change as two thin matrices $B$ and $A$; a $4096 \times 4096$ update of 16,777,216 numbers becomes 65,536 at rank 8.

- In 30 seconds: to brighten a class photo you do not repaint every pixel, "add a little light, more at the top" describes the change; the change a model needs for one task is simpler than the model, so two thin matrices describe it; swap them and the same model does another task.
- Words: LoRA, weight update $\Delta W$, rank, $r$, $\alpha$ (alpha), frozen, reparameterisation, multi-tenant serving, PCA and SVD.
- Regular fine-tuning, mathematically:
  - forward pass with pre-trained weights $W$ gives $h = Wx$;
  - gradient descent: $\Delta W = \alpha(-\nabla L_W)$ (learning rate times the negative partial derivative of the loss), $W' = W + \Delta W$; the notation only simplifies writing;
  - next forward pass uses $W'$: $h = (W + \Delta W)x = Wx + \Delta W x$;
  - two paths: the input to pre-trained weights gives $Wx$, the same input to the update gives $\Delta W x$;
  - problem: $W$ is huge (e.g. $4096 \times 4096$) and $\Delta W$ has the same size; training $W$ directly is full fine-tuning; $W$ fixed, $\Delta W$ changes every iteration.
  - Added note: $\Delta W$ is the sum of all steps so far, so the split is exact; the approximation begins when $\Delta W$ is restricted to low rank.
- Low rank:
  - matrix rows (10, 20, 30), (20, 40, 60), (5, 10, 15): rows 2 and 3 are multiples of row 1; rank is the number of independent rows, here 1; nine numbers, one unique row;
  - related to PCA and SVD (approximate a high-dimensional matrix by a low-dimensional one);
  - experiments showed adaptation weights lie largely in a low-dimensional subspace (a theoretical assumption, tested, held); LoRA was developed on it;
  - it makes sense: pre-trained weights already hold general knowledge and a small fine-tuning dataset drives the update, so it happens in a low-dimensional space.
- The decomposition:
  - $W$ is $d \times k$; $\Delta W = BA$ with $B$ ($d \times r$) and $A$ ($r \times k$); $BA$ is $d \times k$, the full shape;
  - $B$ initialised with zeros, $A$ with normally distributed random numbers;
  - $A$ is the down projection ($k$ to $r$), $B$ the up projection ($r$ to $d$);
  - $r$ is a hyperparameter (the LoRA rank, say 8); the two matrices are the LoRA adapter, $A$ and $B$ the LoRA weights;
  - $h = Wx + \Delta W x$ with $\Delta W = BA$.
  - Correction: the whiteboard 99.88% matrix size is not recoverable; reduction for a square matrix is $1 - 2r / d$; at $d = 4096$, $r = 8$ it is 99.61%; 99.88% needs a side near 13,300.
- A step:
  - create $A$ random and $B$ zero; the LoRA path is zero at the start, so the model equals the pre-trained model;
  - you say which layers get an adapter;
  - compute $Wx + BAx$, with two constants $r$ and $\alpha$ (both hyperparameters; $\alpha$ is how much importance the updated weights get);
  - backward pass: gradients run through both paths, only $A$ and $B$ are optimised, $W$ frozen.
- Multi-tenant serving: per layer or per task; N tasks means N fine-tuned models or one base and N adapters ($B_1 A_1$, $B_2 A_2$); very popular; many adapters are published.
- Are we adding or removing parameters? Adding: $A$ and $B$ are new, the frozen weights stay; the model is not shrinking; compare against what you train, not the model size; "reparameterisation" because one equation is rewritten as two paths; the model grows a little but frozen weights are neither trained nor updated.
- PCA reasoning is an intuition not a proof (keep top eigenvectors, i.e. main directions); training is empirical, learned by backpropagation, shown to match.
- Do $A$ and $B$ learn at the same time? Both are in the optimiser from step 1.
  - Correction: at the very first step only $B$ gets a non-zero gradient (the gradient of $A$ is proportional to $B$, which is zero); $A$ moves from step 2: $B$ 2.2865 and $A$ 0.0000 at step 1, $A$ 2.5562 at step 2.
- Why $\alpha$ when there is a learning rate? The learning rate scales each optimiser step; $\alpha$ scales the LoRA path in the forward pass (found empirically in the paper); dividing by $r$ is a convenience so changing the rank keeps a controlled experiment; scale below one lowers the importance of the second term, above one raises it (acts like a regulariser on how much fine-tuned weights affect the output).
  - Correction: scale is $\alpha / r$ applied to $BAx$, below one when $\alpha$ is smaller than $r$, above one when larger.
- Adapter hub: open a model card (e.g. Llama 3 8B), see the published adapters (community driven), filters show how they were created; search before training; hands-on is a later lab session.
- Worked example ($W = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$, $x = (1, 1)$):
  1. $Wx = (3, 7)$;
  2. $\Delta W = \begin{bmatrix} 0.1 & 0 \\ 0 & -0.2 \end{bmatrix}$, $W + \Delta W = \begin{bmatrix} 1.1 & 2 \\ 3 & 3.8 \end{bmatrix}$;
  3. $(W + \Delta W)x = (3.1, 6.8)$;
  4. $Wx = (3, 7)$ plus $\Delta W x = (0.1, -0.2)$ gives $(3.1, 6.8)$, same answer.
- Worked low rank: column $(1, 2, 0.5)$ times row $(10, 20, 30)$ is $3 + 3 = 6$ numbers instead of 9; check $x = (1, 0, 2)$: full gives $(70, 140, 35)$, factored computes row times $x = 70$, then times column gives $(70, 140, 35)$.
- Worked size: $4096 \times 4096 = 16\,777\,216$; $r = 8$ gives $B$ $32\,768$ + $A$ $32\,768$ $= 65\,536$; $65\,536 / 16\,777\,216 = 0.39\%$, reduction 99.61%.
- Worked scale: $r = 2$, $\alpha = 4$, $\alpha / r = 2$; output $= Wx + 2 \times BAx$; $B$ zero gives exactly $Wx$.
- Code results:
  - rank 1; row ratios 2 and 0.5; factored 6 against 9; singular values 85.7321, 0, 0; with small noise rank 3 but singular values 85.8825, 0.9024, 0.0253; best rank-1 approximation keeps all but 1.05% (close to low rank is enough); a $64 \times 64$ matrix from $64 \times 3$ times $3 \times 64$ has rank 3, 384 numbers against 4,096;
  - rank table for $4096 \times 4096$ (parameters, share, reduction): $r = 1$: 8,192, 0.049%, 99.951%; $r = 2$: 16,384, 0.098%, 99.902%; $r = 4$: 32,768, 0.195%, 99.805%; $r = 8$: 65,536, 0.391%, 99.609%; $r = 16$: 131,072, 0.781%, 99.219%; $r = 32$: 262,144, 1.562%, 98.438%; $r = 64$: 524,288, 3.125%, 96.875%; $r = 256$: 2,097,152, 12.500%, 87.500%; $r = 2048$: 16,777,216, 100.000%, 0.000%;
  - 32 layers, adapters on two matrices per layer, $r = 8$: 4,194,304 parameters, 8.4 MB at 16 bits; fully fine-tuning the same matrices 1,073,741,824;
  - reduction at $r = 8$: $d = 1024$ 98.44%, 4096 99.61%, 8192 99.80%, 12288 99.87%; break-even rank $d / 2 = 2048$;
  - from scratch ($d = k = 6$, $r = 2$, $\alpha = 4$): $B = 0$ output equals frozen exactly; step 1 gradient norm $B$ 2.2865, $A$ 0.0000; loss 17.2539 to 16.9935 after one step; step 2 $A$ 2.5562; merged weight gives same output; rank of $BA$ is 1 after one step (at most $r$, not always $r$);
  - alpha table (scale, distance from frozen output): 0 (0.0) 0.0000; 2 (1.0) 0.0157; 4 (2.0) 0.0315; 8 (4.0) 0.0629; 16 (8.0) 0.1259 (linear in $\alpha$);
  - peft on tiny Llama ($r = 8$, $\alpha = 16$, `q_proj` and `v_proj`): total 124,736, trainable 4,096 (3.28%) $= 2 \text{ layers} \times 2 \text{ matrices} \times (8 \times 64 + 64 \times 8)$; fresh adapter max difference 0.0; losses task_a 5.725 to 5.056, task_b 5.721 to 5.030; disabling adapters returns base logits; adapter file about 16.0 KiB against 503.2 KiB model; merged reproduces task_a logits to 2.7e-07.
  - Warning: random tiny models, no real task quality; attention layers as targets are a common default, not a rule from the slides.

## Formulas and numbers to remember

| Formula | In words | Example |
| --- | --- | --- |
| $P(\text{token}) = \text{count} / \text{total}$ | Share of continuations in the data | $20 / 22 = 0.909$ |
| loss over answer tokens only (mask `-100`) | Prompt tokens ignored | 2 of 10 scored |
| $\text{adapter} = 2 \times d \times m$ | Down plus up projection | $2 \times 1024 \times 24 = 49\,152$ |
| $\text{output} = \text{input} + \text{adapter}(\text{input})$ | Residual keeps the frozen path | $(1, 2, 3, 4) + (2, -2, 1, 0) = (3, 0, 4, 4)$ |
| $h = Wx + (\alpha / r)\, B A x$ | Frozen path plus scaled thin correction | $r = 2$, $\alpha = 4$: scale 2 |
| $\Delta W = BA$, $B$ is $d \times r$, $A$ is $r \times k$ | Thin product has the full shape | $4096 \times 4096$ gives $d \times k$ |
| $P_{LoRA} = 2 \times d \times r$ (square) | $B$ plus $A$ | $2 \times 4096 \times 8 = 65\,536$ |
| $\text{reduction} = 1 - 2r / d$ | Saving fades as $r$ grows | 99.61% at $d = 4096$, $r = 8$ |
| break-even rank $d / 2$ | Thin pair as big as $W$ | 2048 for $d = 4096$ |
| $W_{merged} = W + (\alpha / r)\, B A$ | Fold the adapter in | same output, no overhead |

| Quantity | Value |
| --- | --- |
| Self-Instruct | 175 seeds to 52,000, about 297 per seed |
| Alpaca / Dolly | 52K from text-davinci-003 / 15,000 by hand |
| Adapter 1,024 to 24 to 1,024 | 49,152 against 1,048,576 (4.69%, 21.3 times fewer), with biases 50,200 |
| LoRA $4096 \times 4096$ | 16,777,216 full; $r = 8$: 65,536 (0.391%); $r = 16$: 131,072 (0.781%) |
| Whiteboard 99.88% | needs a side near 13,300 |
| 32 layers, two matrices, $r = 8$ | 4,194,304 parameters, 8.4 MB at 16 bits, against 1,073,741,824 |
| GPT-2 toy (937,728 weights) | LoRA $r = 4$: 8,192; final norm: 256 |
| Tiny Llama LoRA | 4,096 of 124,736 (3.28%); adapter 16.0 KiB against 503.2 KiB |

| Prompt (words per call) | One call | 1,000 calls |
| --- | --- | --- |
| Zero-shot | 6 | 6,000 |
| One-shot | 12 | 12,000 |
| Few-shot (3) | 21 | 21,000 |

## Flows and diagrams

```mermaid
flowchart LR
  PT["Pre-training<br/>next-token prediction"] --> B["Base model<br/>continues text"]
  B --> S["SFT or IFT<br/>instruction records"]
  S --> I["Instruct model"]
  I --> T["Task-specific<br/>fine-tuning"]
```

```mermaid
flowchart TD
  N["Need a model behaviour"] --> Q{"Needed on<br/>every call?"}
  Q -->|"no, a few calls"| ICL["Few-shot prompt<br/>no training"]
  Q -->|"yes, many calls"| FT["Fine-tune<br/>behaviour in the weights"]
  ICL --> L["Cost: examples resent each call"]
  FT --> C["Cost: data and GPUs once"]
```

```mermaid
flowchart LR
  R["Raw record<br/>context, question, answer"] --> S["Script"]
  S --> J["Stored JSON<br/>model-agnostic"]
  J --> T["Template rendering<br/>model-specific"]
  T --> M["Training string<br/>loss on response only"]
```

```mermaid
flowchart TD
  S["175 seed tasks"] --> P["Task pool"]
  P --> G1["1 Generate instruction"]
  G1 --> G2{"2 Classification<br/>task?"}
  G2 -->|"yes"| O["3 Output-first<br/>label, then input"]
  G2 -->|"no"| I["3 Input-first<br/>input, then output"]
  O --> F["4 Filter"]
  I --> F
  F --> P
```

```mermaid
flowchart TB
  X["Input"] --> MH["Self-attention<br/>frozen"]
  MH --> FC1["Fully connected<br/>frozen"]
  FC1 --> AD1["Adapter<br/>trained"]
  AD1 --> ADD1["Add skip"]
  X --> ADD1
  ADD1 --> LN1["Layer norm"]
  LN1 --> FC2["Fully connected<br/>frozen"]
  FC2 --> AD2["Adapter<br/>trained"]
  AD2 --> ADD2["Add skip"]
  LN1 --> ADD2
  ADD2 --> LN2["Layer norm"]
```

```mermaid
flowchart LR
  X["Input x"] --> W["Frozen W<br/>d x k"]
  X --> A["A (r x k)<br/>trained, random start"]
  A --> B["B (d x r)<br/>trained, zero start"]
  B --> SC["Scale by alpha / r"]
  W --> H["Add: output h"]
  SC --> H
```

## Compare and choose

| Term | What changes | Data | Example |
| --- | --- | --- | --- |
| Continued pre-training | All weights | Unlabelled text, same objective | BioBERT |
| Full fine-tuning | All weights | Usually labelled | Qwen/Qwen2.5-0.5B |
| PEFT | A small part of the weights | Usually labelled | Llama-family adaptations |
| SFT | Depends on the method | Labelled input and output | Llama 2-Chat |
| IFT (a type of SFT) | Depends on the method | Instruction and response | Llama 3.1 Instruct |
| MLM fine-tuning (a type of SFT) | Depends on the method | Domain data for BERT-style models | DistilBERT |

| Base vs instruct | Base | Instruct |
| --- | --- | --- |
| "What is the capital of France?" | More quiz questions | "The capital of France is Paris." |
| Llama 3.1 | `Meta-Llama-3.1-8B` | `Meta-Llama-3.1-8B-Instruct` |
| Qwen3 | `Qwen3-8B-Base` | read the model card |

| In-context learning vs fine-tuning | In-context learning | Fine-tuning |
| --- | --- | --- |
| Weights | Unchanged | Changed |
| Examples | Resent on every call | Learned once |
| Best when | A few calls, behaviour changes often | Many calls (agent loops) |
| Cost | Context and money each call | Data and GPUs once |

| Way to build instruction data | What happens | Example |
| --- | --- | --- |
| Human authoring | Annotators write pairs | Dolly-15K (15,000) |
| Template conversion | Script rewrites labelled NLP data | FLAN, SQuAD |
| Synthetic generation | Stronger LLM writes it | Alpaca (52K, text-davinci-003) |
| Hybrid pipeline | Gold seeds, synthetic expansion, filter | Self-Instruct (175 to 52K) |

| Self-Instruct step 3 | Order | Used when |
| --- | --- | --- |
| Input-first | Input, then output | Non-classification (quote task) |
| Output-first | Class label, then input | Classification (abortion for or against) |

| PEFT family | What is trained | Techniques | Trainable on the GPT-2 toy |
| --- | --- | --- | --- |
| Addition | New modules | Adapters, prompt tuning, prefix tuning | 4,384 (3.12%) |
| Selective tuning | Chosen existing weights | Layer freezing, BitFit, diff pruning | biases 1,472 (1.08%); last block 49,984 (36.70%) |
| Reparameterisation | Smaller form of the update | LoRA | 2,048 (1.48%) |

| LoRA rank ($4096 \times 4096$) | Parameters | Reduction |
| --- | --- | --- |
| 1 | 8,192 | 99.951% |
| 8 | 65,536 | 99.609% |
| 64 | 524,288 | 96.875% |
| 256 | 2,097,152 | 87.500% |
| 2048 | 16,777,216 | 0.000% |

| Adapter width $m$ ($d = 1024$) | Parameters | Share of layer |
| --- | --- | --- |
| 4 | 8,192 | 0.78% |
| 24 | 49,152 | 4.69% |
| 256 | 524,288 | 50.00% |
| 512 | 1,048,576 | 100.00% |

| Alpha ($r = 2$) | Scale | Distance from frozen output |
| --- | --- | --- |
| 0 | 0.0 | 0.0000 |
| 2 | 1.0 | 0.0157 |
| 4 | 2.0 | 0.0315 |
| 8 | 4.0 | 0.0629 |
| 16 | 8.0 | 0.1259 |

| Alpha vs learning rate | Alpha | Learning rate |
| --- | --- | --- |
| Scales | LoRA path in the forward pass (with $1 / r$) | Each optimiser step |
| Effect | How much the update shows in the output | Step size of training |

## Traps and common mistakes

- Judging a base model by its answers → by its objective the reply is right; compare base and instruct versions and use the Instruct one to answer.
- Calling continued pre-training "supervised" → self-supervised, no human labels, same objective as pre-training.
- Treating PEFT as a different goal from fine-tuning → fewer weights changed, same SFT or IFT data and objective; the choice is about GPUs and storage.
- Using in-context learning as if it were remembered → nothing is stored; examples travel with every call.
- Picking a model by its name → families label base and instruct differently; read the model card.
- Expecting instruction fine-tuning to extend context → context length is a pre-training matter.
- Scoring the prompt as well as the answer → mask the prompt (`-100`) so only the response counts.
- Storing the rendered template as the data → store the model-agnostic record, render at training time.
- Trusting synthetic data without filtering → it repeats and errs; filter as in Self-Instruct step 4.
- A dataset of only answerable questions → include unanswerable records (SQuAD 2.0) so the model learns to say "not present".
- Expecting a few hundred records to generalise → held-out loss 7.642 showed memorisation; add varied data or train fewer weights.
- "PEFT means adding parameters" → selective tuning adds nothing; ask which numbers are trained.
- "A smaller bottleneck is always better" → less room to learn; treat the width as a setting to test.
- "The frozen model has fewer parameters" → total size does not shrink; the saving is in what you train and store per task.
- "Closed models can be adapted with enough data" → without weights you cannot train; only open-weight models.
- Dropping the residual connection → with the skip and a zero start the block begins as the original; without it a fresh adapter damages the output.
- "LoRA makes the model smaller" → saving is training memory and per-task file size, not the base.
- "A higher rank is always better" → $r = 2048$ on 4096 costs as much as full fine-tuning; start small.
- "Alpha is another learning rate" → $\alpha / r$ scales the LoRA output; change one at a time.
- "B starts at zero so nothing can be learned" → B gets a gradient at step 1, A at step 2.
- Setting both A and B to zero → neither gets a gradient, since each gradient is multiplied by the other.
- "Each task needs its own model copy" → one frozen base with small A and B per task, or one merged copy.

## Likely questions

<details>
<summary><strong>Q1.</strong> Why does a base model answer "What is the capital of France?" with more questions?</summary>

Its objective is next-token prediction, and in its training text a question is often followed by similar questions. It was never shown that a question should be followed by an answer.

</details>

<details>
<summary><strong>Q2.</strong> Which of continued pre-training, full fine-tuning and PEFT update all weights?</summary>

Continued pre-training and full fine-tuning update all of them. PEFT updates only a small part.

</details>

<details>
<summary><strong>Q3.</strong> An agent calls an LLM 50,000 times a day with a 20-example prompt. Fine-tune or few-shot?</summary>

Fine-tune: the examples are resent on every call because nothing persists in the weights. Few-shot is better when the behaviour is needed on only a few calls or changes often.

</details>

<details>
<summary><strong>Q4.</strong> Toy model: $P(\text{the})$ after fine-tuning is 0.909. What if the three pairs were repeated only twice each?</summary>

"the" follows 2 times and "what" 2 times, so $P(\text{the}) = 2 / 4 = 0.5$. Too little instruction data leaves the base behaviour as likely as the new one.

</details>

<details>
<summary><strong>Q5.</strong> Match Dolly-15K, FLAN, Alpaca and Self-Instruct to how they were built.</summary>

Dolly-15K: human authoring. FLAN: template conversion of NLP datasets. Alpaca: synthetic generation from a stronger model. Self-Instruct: hybrid, gold seeds expanded by a model and filtered.

</details>

<details>
<summary><strong>Q6.</strong> A sequence has 30 prompt tokens and 12 answer tokens. Over how many tokens does the loss average?</summary>

Twelve. The prompt tokens are masked with the ignore value, so the model learns to produce answers, not to reproduce the prompt.

</details>

<details>
<summary><strong>Q7.</strong> Why is one JSONL record always one line?</summary>

JSON writes a line break inside a string as backslash and n, so a serialised record holds zero real newlines and the file can be read line by line.

</details>

<details>
<summary><strong>Q8.</strong> Training loss is near zero on 5,000 hand-written records but new questions go badly. Why, and what are two fixes?</summary>

The model memorised the records (held-out loss was high). Add more varied data (for instance filtered synthetic records) or train fewer weights with PEFT; early stopping also helps.

</details>

<details>
<summary><strong>Q9.</strong> Name the three PEFT families and one technique in each.</summary>

Addition (adapters, prompt tuning, prefix tuning), selective tuning (layer freezing, BitFit, diff pruning), reparameterisation (LoRA).

</details>

<details>
<summary><strong>Q10.</strong> An adapter has a bottleneck of 24 between 1,024 and 1,024. How many weights, ignoring biases?</summary>

$1024 \times 24 + 24 \times 1024 = 24\,576 + 24\,576 = 49\,152$, which is 4.69% of 1,048,576.

</details>

<details>
<summary><strong>Q11.</strong> For which width does a 1,024-wide adapter save nothing?</summary>

When $2 \times 1024 \times m = 1024 \times 1024$, so $m = 512$ (the table printed 100.00%). Any width below 512 saves something.

</details>

<details>
<summary><strong>Q12.</strong> Which original transformer parameters change while an adapter is trained?</summary>

None. The backbone is frozen; only the adapter parameters are updated (the check printed `True` for every frozen tensor unchanged).

</details>

<details>
<summary><strong>Q13.</strong> Rank and factored size of the matrix (10, 20, 30), (20, 40, 60), (5, 10, 15)?</summary>

Rank 1, since rows 2 and 3 are $2$ and $0.5$ times row 1. Column $(1, 2, 0.5)$ times row $(10, 20, 30)$ is $3 + 3 = 6$ numbers instead of 9.

</details>

<details>
<summary><strong>Q14.</strong> In $h = Wx + (\alpha / r)\, B A x$, which matrices are trained?</summary>

Only A and B. W is frozen; the backward pass runs through both paths but only A and B are updated.

</details>

<details>
<summary><strong>Q15.</strong> Trainable parameters and reduction for a $4096 \times 4096$ matrix at $r = 16$?</summary>

$B$ $4096 \times 16 = 65\,536$ plus $A$ $16 \times 4096 = 65\,536$, so 131,072: 0.781% of 16,777,216, a reduction of 99.22%.

</details>

<details>
<summary><strong>Q16.</strong> Why is B zero and A random, not the reverse?</summary>

With $B = 0$ the product is zero, so the model starts as the pre-trained model. A random $A$ keeps the gradient of $B$ non-zero. If both were zero neither would get a gradient, since each gradient is multiplied by the other.

</details>

<details>
<summary><strong>Q17.</strong> With $r = 8$ and $\alpha = 16$, what is the scale, and what if $\alpha$ becomes 8?</summary>

$\alpha / r = 2$. With $\alpha = 8$ it is 1, so the LoRA path contributes half as much for the same $A$ and $B$.

</details>

<details>
<summary><strong>Q18.</strong> 50 customers each need a fine-tune of a 7B model. Full fine-tuning against LoRA?</summary>

Full: 50 copies, 50 times the base size, each needing its own GPU memory. LoRA: one frozen base plus 50 small adapter files (0.39% of a matrix at $r = 8$), picked per request or merged for a heavy-traffic customer. Test quality on your own data.

</details>

## Code patterns

The loss mask for instruction records, from chapter 2.

```python
def encode(q, a):
    prompt = f"Q:{q}\nA:"
    ids_p = [stoi[c] for c in prompt]
    ids_a = [stoi[c] for c in a + "."]
    ids = torch.tensor([ids_p + ids_a])
    labels = torch.tensor([[-100] * len(ids_p) + ids_a])
    return ids, labels
```

The bottleneck adapter with a zero start, from chapter 3.

```python
class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(d, m)
        self.up = nn.Linear(m, d)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(torch.relu(self.down(x)))
```

The LoRA layer from scratch, from chapter 4.

```python
d, k, r, alpha = 6, 6, 2, 4
W = torch.randn(d, k)
A = (0.1 * torch.randn(r, k)).requires_grad_()
B = torch.zeros(d, r, requires_grad=True)
scale = alpha / r

h = W @ x + scale * (B @ (A @ x))
merged = W + scale * (B @ A)
```

The peft configuration and adapter switching, from chapter 4.

```python
cfg_a = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], init_lora_weights=True)
model = get_peft_model(base, cfg_a, adapter_name="task_a")
model.add_adapter("task_b", cfg_a)
model.set_adapter("task_a")
with model.disable_adapter():
    lbase = model(ids).logits
merged = model.merge_and_unload()
```

## Read more

- [Types of fine-tuning](/docs/bits/llm-for-gen-ai/session-3/fine-tuning-types): why a base model continues text, the six fine-tuning terms, zero-shot, one-shot and few-shot prompting.
- [Instruction fine-tuning](/docs/bits/llm-for-gen-ai/session-3/instruction-fine-tuning): instruction records, JSONL and templates, SQuAD conversion, Self-Instruct, the loss mask.
- [PEFT and adapters](/docs/bits/llm-for-gen-ai/session-3/peft-and-adapters): why full fine-tuning does not scale, the three PEFT families, the bottleneck adapter.
- [LoRA](/docs/bits/llm-for-gen-ai/session-3/lora): low rank, B A decomposition, rank and alpha, multi-tenant adapters, merging into W.
- Next session: [QLoRA and model merging](/docs/bits/llm-for-gen-ai/session-4/qlora-and-model-merging) (quantisation, NF4, double quantisation, paged optimisers, linear averaging and SLERP).
