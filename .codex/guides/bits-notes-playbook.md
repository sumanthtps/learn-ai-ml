# Playbook: BITS notes from a class recording, decks and extras

This is the method behind the notes in `docs/BITS/`. Follow it in order. `AGENTS.md` and `.codex/guides/notes-voice.md` win where they disagree. Models to imitate: `docs/BITS/ml-system-optimization/madhusudhanan/session-5/` (a fast, example-heavy class) and the API and Conversational AI sessions.

The owner has had to ask for the same fixes again and again. Each rule below exists because a pass failed on it:

| What the owner said | What went wrong | The rule that fixes it |
| --- | --- | --- |
| "You missed a lot from his examples." | Notes were organised around the deck. The speaker's stories, numbers and analogies were folded into summary bullets or dropped. | Step 3, the example inventory. Notes follow the recording, not the deck. |
| "The wording is not the same as he explained." | Statements were paraphrased into textbook prose. | Step 4: keep the speaker's own phrase for every definition, analogy and memorable line. |
| "Check the PPT content too." | Slides the speaker did not announce, tables he pointed at and "extra" slides were skipped. | Step 5, the deck audit, run as a tool, not by eye. |
| "Add images, diagrams, infographics, visually intuitive, not just block diagrams." | Pages had boxes and arrows only. | Step 7: pictures must show the idea (shapes, numbers, motion), not only name it. |
| "I want to read it easily." | Long paragraphs, deck-order headings in the wrong places. | Step 4: bullets, one idea each, speaker's order. |
| "Slide numbers still show." | Source lines and tables kept slide numbers. | Never print a slide number, a timestamp or a row number in a page. |

---

## Step 1. Triage the inputs before anything else

The owner hands over files without saying which is which. Work it out and say it in the first message.

1. Extract everything into a working folder outside the repo (`/tmp/...` or the session scratchpad). Never put transcripts, frames or decks in `docs/` or `static/`.
   - Transcript: `python3 scripts/bits-notes/extract_sources.py "Class.docx" work/tr.txt`. If the `.docx` is one huge paragraph, split it on newlines with python-docx and number the lines yourself.
   - Deck: `python3 scripts/bits-notes/extract_sources.py "Deck.pptx" work/deck.txt` (or python-pptx, walking group shapes).
2. For every transcript, read the header: course code, date, length. For every deck, read the first slides and the title list (`awk '/^=== SLIDE/{getline t; print $3, t}'`).
3. Match transcript to deck by topic words, not by file name. Say what you found: "The 12 Dec class teaches the SVM and gradient descent deck." File names lie: a deck called "session 7" turned out to be a different course (middleware). A wrong-course deck is not used; say so and ask nothing, move on.
4. Match the class to a site session number: the folder numbering follows the order of class dates, not the course's deck numbering. See the memory file `mlso-madhusudhanan-sessions` and the existing folders.
5. Decide what is carry-over. A class often starts by recapping the previous one. Write the recap where it is spoken (it is part of this recording), but if a statement is already taught in an earlier session, keep one full copy there and write a short one here with a link.

## Step 2. Read the whole recording, then plan

1. Read the entire transcript, in pieces of about 250 rows, before writing a line. A two-hour class is about 11 000 words; that is fine to read in full.
2. Note topic changes with row numbers. Typical shape of a class: logistics, recap, 3 to 6 topics, questions, exam talk.
3. Cut into 3 to 6 chapters, each 30 to 60 minutes of reading. Name a chapter by its idea, never a time or a speaker.
4. Write the plan to a working file: chapter, transcript rows, deck slides, one lab or picture idea. Check every row range is used once, or dropped on purpose.
5. Decide numbers, not adjectives: "4 chapters, 5 labs, 14 pictures", then deliver them.

## Step 3. The example inventory (the step that was skipped before)

Before writing a chapter, go through its rows and list every item below. A page is not finished until each item is on it.

- **Examples and stories**: the online store feedback poll, the exit poll, the delivery hubs, the shared proposal document, the 300 applicants and 5 posts, the air-conditioner failure and the table fans. If the speaker spent a minute on it, it gets its own heading or bullet group with its own numbers.
- **Analogies**: keep the speaker's analogy first, as he said it. Add yours after, marked `:::note Added for this site`.
- **Numbers**: every figure, with its unit and what it counts. Re-compute each in Python. If the speaker is wrong, give the right number and one neutral `:::note Correction`.
- **Questions from the room**: turn each into a heading phrased as a reader question, with the answer as bullets.
- **Asides**: prices, hardware advice, exam hints, research the speaker did. These carry the voice of the class. Keep them as short bullets.
- **Instructions to the class**: "work this example yourself", "this is an exam question". Keep them as a labelled exercise or an `Exam note` bullet.

Logistics (assignments, uploads, breaks, "can you hear me") may be dropped, but exam format and marking advice stay.

## Step 4. Write in the speaker's order and the speaker's words

For every statement of the recording, in order:

1. One bullet that renders it as the speaker said it. Keep his key phrase in quotes or very close wording. Fix only speech-recognition garbage ("Andal's law" is Amdahl's law; "perfect" is Prefect) and note the fix once in a `:::note Correction`.
2. After it, the explanation bullets. Never instead of it.
3. For a rule or formula: a small worked example with numbers first, then the formula, then `- In words: ...`.
4. If the speaker repeats a point at a later time, write it once, where it first appears, and move on.

Layout rules that make it readable:
- Bullets, one idea each, at most two short sentences. No paragraph, anywhere, including corrections and answers.
- Headings name the idea ("Why efficiency falls with more nodes"), in the order spoken. A reader scrolling the headings should replay the lecture.
- Never write "the lecturer says", "in the class", "on the slide", "as shown", a slide number, a timestamp or a row number.
- British spelling, no em dashes, no code comments, no github links, block-form `<details>`.

## Step 5. Audit against the deck, with the tools

Run these after drafting each chapter. They are blunt on purpose: they flag, you decide.

```bash
python3 scripts/bits-notes/coverage_check.py work/tr.txt docs/BITS/<course>/<who>/session-N/*.md --threshold 0.25
python3 scripts/bits-notes/deck_audit.py work/deck.txt docs/BITS/<course>/<who>/session-N/*.md --slides 4-30
```

- `coverage_check.py` lists transcript rows whose content words do not appear together in the notes. Read every flagged row. Either the notes cover it in other words (fine, tick it), or they miss it (add it).
- `deck_audit.py` lists slide lines the notes do not echo. Slides the speaker skipped but the topic needs stay in, labelled `:::note From the slides`. Slides about something the class never touched stay out. Reference lines and links are ignored.
- Finish with a manual walk: transcript beside the page, block by block. In the report give: rows judged, rows flagged, rows fixed, rows dropped with the reason.

## Step 6. Numbers and code

- Every number is printed by code you ran, computed by hand with the steps shown, or read from a source you opened that day. Otherwise `:::warning` that it is not confirmed.
- Code is built in stages: stage 1 reproduces one hand number, each later stage adds one idea. Fixed seeds, under a minute, standard library plus numpy, pandas or scikit-learn. No comments in code; the explanation is in the prose around it.
- After each block: **Reading the output** (what each number means, what a wrong value looks like) and **Line by line** (only the non-obvious lines).
- Run each block from a clean folder with `.lecture-import/venv-llm/bin/python`, compare with the prose, record library versions.
- If a tool cannot run here (GPUs, cloud), write a small stand-in, say so, and do not invent output.

## Step 7. Pictures that teach (the owner wants more than block diagrams)

Every chapter has at least 4 pictures and at least one moving lab. A picture earns its place only if a reader learns something by looking at it that the words do not give.

Pick the form by the idea:

| Idea | Form | Example |
| --- | --- | --- |
| A quantity changes with a setting | A plot with the real numbers, the sweet spot marked | Time against message size, with the 100 KB crossover |
| Something is split or tiled | A grid drawn to scale, cells coloured by owner | A kernel matrix cut into tiles, the mirrored half greyed |
| A procedure runs step by step | Frames in a row, or a lab with Play and Step | K-means, two assignments and two moves |
| A comparison with trade-offs | A table with a bar in every row | Memory per method as bars on a log axis |
| A story the speaker told | A small scene or flow with his numbers on it | 300 applicants, a quick test, 50 left |
| A decision | A decision diagram with a number at every branch | Cascade or random features |

How to make them:
- Deck figure that is a real picture or a clean diagram: crop it (PDF: `crop_pdf_page.py`; PPTX: unzip `ppt/media`, or render the slide). Open every PNG and look.
- Everything else: draw it yourself. Use `scripts/infographics/board.py` for board layouts, and matplotlib for data plots (write the script to `scripts/infographics/bits_<course>_<session>.py`, seeded, output to `static/img/<course>/`). Draw from the numbers you computed, never by eye.
- Labs: `src/components/viz/<Name>Lab.tsx` on `VizPanel`, maths in a separate `.ts` file checked against Python, Play/Step/Reset, a table view, keyboard operable. Create the file before any page imports it. See `BitsKvHeadsLab.tsx` and `MlsoStrongScalingLab.tsx`.
- Each picture: `alt` with single quotes inside, and a `caption` as "Where to look: 1. ... 2. ... 3. ...".
- Render every picture and look at it at full size and at phone width. Fix clipped text.
- Mermaid only for small flows that no data would improve.

## Step 8. The page skeleton

`**In one line.**`, then `:::tip Before you start`, `:::note Source and status` (the class date and the deck, what was run, what was not; no slide numbers), `## In 30 seconds`, `## Words you will meet`, one picture of the whole chapter, the class content in spoken order, `## Code you can run`, lab with **What each control does** and **Try it yourself** (3 experiments, results computed first), `## Common mistakes`, `## Practice questions` (6 to 8, Easy, Medium, Stretch, block-form `<details>`, at least two taken from the exam hints the speaker gave), `## Go deeper`, `## Check yourself`, `## Where to go next`.

Session extras: `00-before-you-start.md` (background with tiny numbers), `99-cheatsheet.md` (one picture, formulas, numbers, flows, traps, ~20 questions), `_category_.json`, the course map entry, and `memory` notes if the owner gave a new rule.

Frontmatter: `id` and `slug` unique across the site; `sidebar_position` equals the file number; the title names the idea.

## Step 9. Checks, in this order

```bash
node scripts/bits-notes/check_mdx.mjs docs/BITS/<course>/<who>/session-N/*.md
python3 scripts/bits-notes/check_links.py docs/BITS
python3 scripts/bits-notes/coverage_check.py ...
python3 scripts/bits-notes/deck_audit.py ...
npx tsc --noEmit
```

Then open each page that has a lab in the dev server (`docs-dev`, port 3000, started with `preview_start`), operate one control per lab, check the console and images, and look at 390 px width. If the dev server serves an old page, touch the file or restart; stale caches have fooled us twice.

`check_links.py` may flag links into the Session 6 Ram pages because of quoted slugs: a known false alarm. Everything else it reports is real.

## Step 10. Report

Chapters and files; rows judged, flagged and fixed; the example inventory (each story and where it landed); key printed numbers; the surprising result; corrections made; decks used and decks rejected, with the reason; what was not verified (browser, build, GPU); the one question you are unsure about.

## Mistakes we already paid for

| Mistake | Fix |
| --- | --- |
| Organising by the deck | Organise by the recording; the deck supplies figures and numbers |
| Summarising a story into one bullet | Keep its scene, its numbers and its point |
| Dropping a recap because "it was taught before" | Keep it, short, with a link to the full copy |
| Trusting a spoken or slide number | Recompute; add a neutral correction |
| Using the wrong deck | Check the title slide and course code first |
| A picture of boxes only | Draw the numbers: a plot, a tiled grid, a lab |
| Importing a lab that does not exist | Create the lab file first |
| Double quotes inside `alt="..."` | Use single quotes inside |
| `{x}` or `<b` in prose | Put it in backticks |
| Semicolon inside a Mermaid sequence message | Use a comma |
| A stale dev server showing old pages | Touch the file or restart the server |
| Stating how you checked the source on the page | Keep process notes in the report, not in the notes |
