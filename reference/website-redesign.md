# Website redesign inventory

Library, Learning path and Study desk are the three main destinations. Resources groups the specialist tracks and AI updates. The homepage resumes the last chapter, and the desk keeps the queue, notebook, recall cards, activity and backups together in the browser. Reading times use the duration given in the chapter introduction when available. The fallback counts prose at 220 words per minute and excludes fenced code. The reader, library filters and session planner share that value.

## 50 new features

| # | Where | What a learner can do |
| --- | --- | --- |
| 1 | Homepage experiment | Adjust kernel bandwidth and watch a density estimate change. |
| 2 | Homepage experiment | Compare a single cluster, two clusters and a sample with an outlier. |
| 3 | Homepage experiment | Overlay the original sample positions on the fitted curve. |
| 4 | Homepage experiment | Inspect the peak density measured on the displayed grid. |
| 5 | Homepage experiment | Download the active curve as a 101-point CSV. |
| 6 | Homepage collections | Switch the subject index between Foundations, Practice and Engineering. |
| 7 | Homepage index | Enter the complete lab or project catalogue directly from its live count. |
| 8 | Explore | Restrict a search to a learning-path stage. |
| 9 | Explore | Filter actual chapter content by lab, Python, diagram, practice or project format. |
| 10 | Explore | Find notes that fit a reading-time budget. |
| 11 | Explore | Select a result tag to find other notes with that exact tag. |
| 12 | Explore | Browse only completed notes. |
| 13 | Explore | Search within the personal reading queue. |
| 14 | Explore | Find chapters that contain a personal annotation. |
| 15 | Explore | Share a link to a filtered, sorted results page. Personal filters use the recipient’s own local data. |
| 16 | Explore | Switch to compact results for scanning titles. |
| 17 | Explore | Sort by reading time. |
| 18 | Explore | Jump directly to a numbered results page. |
| 19 | Explore | Mark a note read or unread without opening the chapter. |
| 20 | Reading queue | Collect chapters from either the reader or the catalogue. |
| 21 | Reading queue | Change the reading order of saved chapters. |
| 22 | Session planner | Assemble an unread session from the queue within a chosen time budget. |
| 23 | Chapter footer | Continue to the next unread queued chapter. |
| 24 | Chapter tools | Write and edit a private annotation alongside a chapter. |
| 25 | Notebook | Search annotations across chapters by title or note text. |
| 26 | Notebook | Export matching notebook entries as Markdown. |
| 27 | Chapter tools | Create a question-and-answer recall card linked to its source. |
| 28 | Recall cards | Test recall with a concealed answer and reveal it on demand. |
| 29 | Recall cards | Schedule remembered cards at progressively longer intervals. |
| 30 | Recall cards | Return a difficult card to review after one minute. |
| 31 | Recall cards | Inspect the deck and remove an unwanted card. |
| 32 | Recall cards | See when the next card becomes due after finishing a review. |
| 33 | Activity | Set a daily target and track progress towards it. |
| 34 | Activity | Inspect daily completions across the last seven local calendar days. |
| 35 | Activity | Track consecutive reading days. |
| 36 | Activity | See completed collections ranked by number of finished chapters. |
| 37 | Focus timer | Start a timed study session of 5, 15, 25 or 45 minutes. |
| 38 | Focus timer | Pause a session and resume the remaining time after navigation or reload. |
| 39 | Desk backup | Download the queue, notebook, recall deck and goal as JSON. |
| 40 | Desk backup | Merge a validated backup into another desk while preserving local note edits and review dates on ID conflicts. |
| 41 | Chapter tools | Reveal or hide recognised practice answers as a group. |
| 42 | Chapter footer | Discover related unread notes ranked by shared tags. |
| 43 | Chapter tools | Open the print dialog from the chapter. |
| 44 | Learning path | Open a catalogue of unread notes for a specific stage. |
| 45 | Learning path | Open a stage-specific lab catalogue. |
| 46 | LLM roadmap | Filter units and their resource library by resource type. |
| 47 | LLM roadmap | Estimate the remaining study hours for the current selection. |
| 48 | LLM roadmap | Export the filtered plan and resource checklist as Markdown. |
| 49 | Keyboard navigation | Open the study desk with G then D, or the due deck with G then F. |
| 50 | Study desk activity | See the most recently completed chapters when publication dates are unavailable. |

## 50 improvements to existing features

| # | Existing surface | Change |
| --- | --- | --- |
| 1 | Homepage hero | Replaced the long promotional introduction with a single learning task. |
| 2 | Homepage illustration | Replaced the mock training metrics with measurements calculated from the displayed data. |
| 3 | Homepage controls | Gave the primary path and secondary library entry distinct visual weight. |
| 4 | Homepage typography | Paired a large sans-serif heading with a contrasting serif emphasis. |
| 5 | Homepage motion | Removed the continuously floating example cards. |
| 6 | Homepage on phones | Stack the experiment beneath the introduction and keep its controls available. |
| 7 | Homepage collection counts | Derive every displayed collection size from the published index. |
| 8 | Homepage collection copy | Removed the stale count of six collections that accompanied seven cards. |
| 9 | Homepage collection cards | Gave each card a task description and made its full surface selectable. |
| 10 | Learning-path preview | Kept stage numbers and destinations, shortened the presentation and grouped milestones under one path link. |
| 11 | Explore course order | Sort by sidebar order instead of lexicographic URL order. |
| 12 | Explore title order | Support reverse as well as ascending alphabetical order. |
| 13 | Explore search | Match query terms across separate parts of a title, description and tags. |
| 14 | Explore search | Fold accents as well as case when matching text. |
| 15 | Explore topic search | Include the human-readable collection name in indexed text. |
| 16 | Topic classification | Give BITS courses their own collection instead of assigning them to Start here. |
| 17 | Topic classification | Match complete directory segments so similarly prefixed directories stay distinct. |
| 18 | Catalogue indexing | Exclude draft and unlisted chapters from discovery. |
| 19 | Tag search | Index every chapter tag, including tags beyond the old six-tag limit. |
| 20 | Explore performance | Render at most 24 result rows at a time. |
| 21 | Results feedback | Announce the visible range and total after a search or page change. |
| 22 | Filter changes | Return to page one when a filter changes. |
| 23 | Search recovery | Show individually removable active filters alongside the full reset. |
| 24 | Empty search | Offer a direct return to the full catalogue and restore search focus. |
| 25 | Update sorting | Offer date sorting only when the index contains update dates. |
| 26 | Reading progress | Count completions against indexed chapters so stale entries cannot inflate the percentage. |
| 27 | Study desk reading progress | Use the same indexed denominator and expose progress-bar values to assistive technology. |
| 28 | Study desk activity | Collapse the long per-collection breakdown until requested. |
| 29 | Shelf progress rows | Make each collection name open its filtered catalogue. |
| 30 | Resume reading | Check that the remembered chapter still exists before offering its link. |
| 31 | Last-opened time | Refresh the visit time when the same chapter is revisited. |
| 32 | Stored reading status | Discard malformed timestamps and invalid stored map shapes. |
| 33 | Blocked storage | Preserve read/unread changes in memory when persistence fails. |
| 34 | Reading duration | Use one duration in the reader, catalogue and planner, with the basis available on the time label. |
| 35 | Mobile reader | Expose text size, reading width and hover controls on narrow screens. |
| 36 | Mobile reader | Enlarge typography controls and wrap toolbar actions. |
| 37 | Chapter links | Preserve the active section fragment when copying a chapter link. |
| 38 | Clipboard feedback | Show an actionable fallback when copying is unavailable. |
| 39 | Print layout | Remove reader actions and floating shortcut chrome from printed chapters. |
| 40 | Reading progress bar | Measure the article separately from site navigation and the footer. |
| 41 | Reading progress bar | Recalculate on route changes and layout resizing as content loads. |
| 42 | Figures | Prevent a second lightbox from opening on an infographic’s existing enlarge button. |
| 43 | Standalone image viewer | Use a modal dialog with an explicit keyboard-focusable close button. |
| 44 | Shortcut help | Contain keyboard focus and restore it to the opening control on close. |
| 45 | Global shortcuts | Ignore repeated keys, handled events and shortcuts behind modal dialogs. |
| 46 | Shortcut navigation | Respect the deployment base path when opening internal destinations. |
| 47 | Theme picker | Support arrow keys, Home and End, with focus on the active choice. |
| 48 | Reading preferences | Synchronise controls across tabs and validate stored typography values. |
| 49 | Roadmap progress | Count completion against current resources so removed links cannot inflate the total. |
| 50 | Roadmap recovery | Clear all active filters in one action and disable bulk expansion when no units match. |

## Verification

- The isolated Docusaurus production build indexed 940 notes in 28 collections. It found 227 notes with interactive labs and 35 project notes. A chapter can match several formats.
- Explore initially renders 24 of those 940 results. The previous implementation rendered one row per indexed note.
- TypeScript passed. All 37 Node tests passed, including regressions for reading time, backup validation, merge conflicts, prefixed paths, course order, search normalisation and indexed chapter facts.
- Chromium exercised the experiment and CSV download, filtered catalogue pagination, saving a chapter, note persistence, recall grading, the daily goal, timer restoration, backup download and merge, roadmap export, keyboard navigation, theme selection and figure enlargement.
- The browser checks inspected five routes at 390 px and the homepage at 1410 px. They also checked a dark theme, horizontal overflow, page exceptions and React hydration errors.
- Edge-case checks passed for cross-tab queue changes, invalid imports, stale progress, empty searches, blocked storage writes and mobile menu operation. The theme and search controls occupied separate tap targets at 390 px.
- All 940 generated chapter headers matched the catalogue duration. Of those, 259 use the chapter’s own time and 681 use a prose estimate. All 3,821 distinct local destination paths referenced by those pages existed in the production build. This check covers paths and excludes section fragments.
- Chromium and WebKit verified that Orchestration and Recovery showed 40 minutes across the reader, library and queue. A 30-minute budget excluded it, and a 45-minute session included it. Bulk reveal and hide worked on all seven practice answers in that chapter.
- Both browsers exercised creating notes and recall cards directly from the desk, editing a note while its search match changed, immediate recall review, full-text search, API settings and mobile navigation between a chapter and the desk.
- The tests used isolated browser profiles and local assets. Live AI calls, third-party destinations, physical devices and individual operation of every lab remain unverified. The installed Firefox build exited before it could initialise a test profile.
