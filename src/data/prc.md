### 1. Scope and PR hygiene

- [ ]  Every changed file belongs to this tag. Revert unrelated edits: import reorders, lint autofixes of old errors, ternary rewrites, other steps (#1370, #1396, #1408).
- [ ]  Remove unwanted comments. Keep a comment only if it explains something non-obvious, in at most 2 lines (#1397, #1396, #1405).
- [ ]  No test data, media or generated files committed unless needed (for example a .mjpeg file, #1396; next-env.d.ts, #1430).
- [ ]  No branch pins or temporary changes left in Jenkins groovy or library references. Revert before merge (#1374, #1425).
- [ ]  New users go into qa_users.json and also into the automation_testing repo (#1380, #1395).
- [ ]  Do not change shared steps, helpers or locators used by other features without checking every caller and rerunning their tags (#1432, #1448 CommonHelper, Settings, hrw-settings).
- [ ]  If a shared step is narrowed or changed, list the other tags that use it and rerun them.

### 2. Lint, format and types

- [ ]  Run `yarn run lint`, Prettier and the type check locally. Fix trailing whitespace, extra blank lines, duplicate imports and over-long lines (#1396, #1448).
- [ ]  Unused parameters: log them (for example Log.the) or remove them instead of leaving a lint error (#1380).
- [ ]  Typecheck traps: `Page.current().url().href` is not valid on a Serenity Question; use `Page.whichUrl(...)` (#1408). A Question must be answered before reading a property (#1405). Do not use `(x as unknown).prop` (#1430).
- [ ]  Generated files (next-env.d.ts) are excluded in the ESLint config, not edited (#1430).
- [ ]  Do not write `notes<Record<string, number>>()` when the value is a number; follow the repo's `notes()` convention (#1408).

### 3. Serenity and Screenplay, never raw Playwright

- [ ]  No `page.locator()`, `waitForTimeout`, `while` polling loops or canvas reads in page objects or steps. Use `PageElement` + `Wait.upTo(...).until(...)` + `Click.on(...)`. If raw access is unavoidable, wrap it in a custom Interaction, Question or Task so it shows in the report (#1385, #1448, #1460).
- [ ]  Use existing iframe patterns (`Switch.to(PageElement)`, as in MarketoPricingPage.ts) (#1448).
- [ ]  Use `Check.whether(...)` for conditionals, not try/catch or polling for 20 seconds (#1424).
- [ ]  Do not pile on `bringPageToFront()` before every click; `I switch to {actor}` handles actor focus (#1424).
- [ ]  Use `Duration.ofSeconds(...)` or the configured timeouts, not bare numbers such as 60, 30, 20_000 (#1424). Do not set 2-minute timeouts without a reason (#1414).

### 4. Reuse before adding

- [ ]  Search for an existing step, page object or helper before creating one (common.steps.ts, CommonHelper, FreeTrial.ts, PairCodingQuestion.admitCandidateButton). Reviewers asked "why not the existing step?" repeatedly (#1424, #1396, #1408).
- [ ]  Reuse a common locator in common-files when one exists (for example `CommonHelper.buttonWithText`) (#1396).
- [ ]  Merge repeated locators into one parameterised locator (`button(text)`) (#1396). Do not export unused page elements (#1448).
- [ ]  Put selector strings in one exported constant instead of repeating them inline (#1448).
- [ ]  Combine near-duplicate steps into one parameterised step (for example the tab-switching steps, #1385; the terminal-version check, #1400; pass and fail counts, #1390).

### 5. Page-object structure and step definitions

- [ ]  Follow the existing pattern: locators in a `<Name>Page` class and the related Tasks in an exported `<Name>` object (see LoginPage and Login). No `Record<string, string>` selector maps with runtime lookup (#1424).
- [ ]  Keep step definitions thin. Move the logic into the page file (#1414, #1417, #1424).
- [ ]  Use `Given/When/Then` correctly: an action is a `When`, not a `Then` (#1390).
- [ ]  Add a short `Log.the(...)` in assertion steps (#1400).
- [ ]  Do not call a helper with a side effect hidden in its name. Split it out or document it (#1408 openCameraSettingsIfNotAlreadyOpen).
- [ ]  Do not keep state in module-level arrays or variables; it leaks across scenarios in a worker. Use `notes()` with a key in Constants.ts (#1443).

### 6. Locators

- [ ]  Prefer stable `data-testid`, `aria-label` or role attributes. Avoid Tailwind utility classes, copy text and generic class names (`bg-muted`, `fixed`) (#1405, #1424, #1396, #1414).
- [ ]  A selector must not match several elements (such as multiple canvas layers); scope it to the right container (#1385, #1448).
- [ ]  Text matching: use an exact `normalize-space(...)` match, not `contains`, unless a partial match is intended. A substring can pick the wrong card (for example "Pro" and "Proctoring") (#1448).
- [ ]  Never interpolate data (a name, prompt or apostrophe) straight into XPath. Find the row with `PageElements.where(Text, includes(...))` or escape the string (#1405, #1408).
- [ ]  Confirm the app really uses the label you target (`Delete question` vs `Remove`) (#1408).
- [ ]  Scope a locator to its container (for example the cookie banner), so it cannot match other buttons (#1448).

### 7. Waits and assertions

- [ ]  Wait for a definite signal, such as a heading, a CTA or an app-specific element. Do not depend on animation timing or on "any body child" (#1385, #1424).
- [ ]  Positive anchor first, then the absence check. `not(isPresent())` right after a navigation can pass before anything has rendered (#1405, #1448).
- [ ]  After clicking Next in a carousel, wait for the content to change before reading it. Stop when the first value repeats, so a wrapping carousel cannot loop 50 times (#1396).
- [ ]  Verify real output (terminal text or a completion marker), not canvas snapshots or "something changed" (#1385).
- [ ]  A check must prove what it says: tie a result to its prompt or row, not just "a Copy button exists" (#1405).
- [ ]  Do not add an instant `Check.whether(isPresent())` for elements that appear late; wait up to a short, stated time first (#1448).
- [ ]  Never let a catch swallow real errors into a timeout. Log or rethrow (#1405). In a `finally`, wrap logging so it cannot mask the result (#1405).
- [ ]  Do not read a wait target before its state exists. If the page may not expose a property, make the default explicit rather than waiting 60 seconds (#1408).

### 8. Robustness of the flow

- [ ]  A permission or init-script change must be set up so the step order cannot break it (reload inside the Interaction, not in a later feature step) (#1424).
- [ ]  Downloads use a `.part` file and a rename on success, so a killed run never leaves a truncated file (#1396).
- [ ]  Decide from data (for example companyConfig) rather than probing the UI for 20 seconds (#1424).
- [ ]  Do not fire-and-forget in `forEach(async ...)`. Await in a loop, because assertions inside it can never fail (#1430, #1448). After this fix, rerun the scenarios that passed vacuously.
- [ ]  Select the country first, then wait for the dependent state field. Optional UI (a link, a banner) must be handled, not removed (#1448).
- [ ]  Shared steps must keep working for every plan or account: for a special case (a Starter restriction), use a dedicated step or a condition (#1448).
- [ ]  If a route changes, confirm no other flow still lands on the old one, or accept both (#1448).

### 9. Reporting, evidence and privacy

- [ ]  The reporting identity is the unique last tag (`step.tags.at(-1)`). Do not write per-tag files for generic tags such as @regression (#1448).
- [ ]  Add a log line to a catch fallback instead of silently writing a non-value (for example an actor name used as an email in a report) (#1424).
- [ ]  Anything that snapshots or uploads must be throttled, time-boxed, cancellable and switchable by an env var. It must not slow every step (#1448).
- [ ]  Screenshots and DOM text can contain personal data or tokens. Use a default-off allow-list and mask sensitive regions (#1448).
- [ ]  Name fields for what they hold (`snapshotStep` is not `lastPassedStep`) (#1448).
- [ ]  Anything new that nothing runs (a spec file, a script) must be wired to a script and CI, or dropped (#1448).

### 10. Config, scripts and defaults

- [ ]  Script paths keep the `common-files/` prefix the aggregated repo uses. Show an aggregated-repo dry run for any path change (#1448).
- [ ]  Defaults must match production (model name, queue handling). Do not change shared post-execution behaviour (`triggerPostExecution`) as part of an unrelated fix (#1425, #1448).
- [ ]  An allow-list that treats a POST as a read must be verified against recorded traffic. Names such as `config` or `me` can be writes (#1425).
- [ ]  Code embedded with `.toString()` into the page (`addInitScript`, `page.evaluate`) cannot use module-scope helpers. Keep them inside the function (#1430).
- [ ]  Keep the shared and pair repos in step: update both repos for a step change and check both (#1370).

### 11. Before opening or updating a PR

- [ ]  Dry run: no undefined or ambiguous steps.
- [ ]  Rerun the changed tag, and the other tags that use any shared step, locator or helper you changed. Say which tags were rerun.
- [ ]  For a narrowed shared step, name the other caller and show its rerun result (#1432).
- [ ]  State known limits in the PR body: a behaviour change, an assumption (label wording), a part not automated.
- [ ]  Reply to every review comment with what changed and the commit that has it. For a decision not to change, say why. Reviewers re-check against the head commit (#1408, #1448).
- [ ]  For a sensitive area, ask for a reviewer who owns it. A blocker is something that breaks at runtime, regresses another suite or leaks data.
