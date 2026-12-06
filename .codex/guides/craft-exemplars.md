# Craft exemplars

Model material for the voice and depth `.codex/AGENTS.md` section 4 asks for. Read it before writing the first chapter of a session. `AGENTS.md` keeps the rules; this file shows them done well.

## Style, with before and after

| Thin | Taught |
| --- | --- |
| "ARIMA models autocorrelation with an integrated moving-average structure." | "Imagine forecasting tomorrow's sales. Today's sales tell you a lot, and last week's tell you a bit. ARIMA writes that as a weighted sum of the last p values and the last q forecast errors. With p = 1 and a weight of 0.8, tomorrow = 0.8 x today. In words: each value leans on the one before it." |
| "Use cross-validation to evaluate." | "Random splits leak the future into the past on a time series. We split by time instead, and on this data the random split scored 0.97 R squared against 0.71 for the honest split. Same model, same data." |
| "Quantisation reduces model size." | "Weights stored as 32-bit floats take 4 bytes each. As 8-bit integers they take 1. A 7B model goes from 28 GB to 7 GB. We measured speed too: on this CPU int8 was 1.3x slower, because the matrix routine was not optimised for it." |
| Seven fragment bullets. | One idea per paragraph, at most four sentences. Bullets for steps and parameters only. |

## Exemplars to copy

**Open with a person, not a definition.** "Imagine a new colleague who has read your company handbook. You ask a question. A good colleague finds the right page, tells you the answer and shows you the page. A bad colleague guesses and sounds sure."

**Do the arithmetic by hand before the code.** "Chunk A is 1st in the meaning list and 3rd in the word list; B is 2nd and 1st. With weights 0.6 and 0.4 and k = 60, A scores 0.6/61 + 0.4/63 = 0.016185 and B scores 0.6/62 + 0.4/61 = 0.016235. B wins by a hair. In words: each list gives a chunk a small score that shrinks with rank, and the scores add up."

**Read the output, including a disappointing result.** "Hybrid retrieval did not beat keyword search here (recall 0.88 against 0.92). On 17 chunks the top 5 is almost a third of everything, so every method finds the right file. This is a useful result, not a failed one. Measure it on your documents before you adopt a technique."

**Name the failure with its cause.** "The system refused question 21 although the right file was retrieved. That is a generation failure, not a retrieval failure: the report says 'down' and the question says 'unavailable'. Good recall with a bad answer points at the prompt or the model, not the retriever."

**Line by line, only for non-obvious lines.** "`ids=[chunk.metadata["citation"] ...]` is the key detail. Giving Chroma an id means adding the same chunk twice replaces it. Without ids, every ingestion duplicates the library."

**A lab with exact experiments.** "Set the chunk size to 200 and the overlap to 0. You now get 10 chunks of about 136 characters. Small chunks are precise, but one this small often cuts an answer in half."

**A warning that says what was not verified.** "All 75 tests were run. The real-model path was written against the documentation but not run against a live provider. Run it with a real key before you trust it."
